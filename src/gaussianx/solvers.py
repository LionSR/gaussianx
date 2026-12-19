"""Root-finding, fixed-point and one-dimensional minimization solvers for JAX functions."""

from dataclasses import dataclass
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
from jax import Array

from . import dynamics
from ._compat import replace
from .geometry.tangent import real_chart


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SolveResult:
    """Result of a compiled iterative solver: fixed points and minimizers alike.

    No compiled solver raises. Read `converged`, or call `checked` on the host.

    Attributes
    ----------
    value : PyTree
        Final iterate, e.g. a variational state.
    residual : Array
        Final stationarity residual (e.g. `max |grad_R|` or `max |fn(x) - x|`).
    steps : Array
        Number of accepted iterations.
    converged : Array
        Boolean convergence flag.
    objective : Array, optional
        Scalar objective (energy or free energy) at `value`; `None` for a fixed point.
    aux : Any, optional
        Solver diagnostics.
    """

    value: Any
    residual: Array
    steps: Array
    converged: Array
    objective: Array | None = None
    aux: Any = None

    def checked(self) -> "SolveResult":
        """Return this result with Python `residual` and `steps`, or raise `RuntimeError` if it did not converge.

        The message quotes the residual and every scalar entry of a dictionary `aux`.
        A batched result raises unless every entry converged.
        """
        residual, steps, converged = (
            v.tolist()
            for v in jax.device_get((self.residual, self.steps, self.converged))
        )
        if not np.all(converged):
            aux = self.aux if isinstance(self.aux, dict) else {}
            scalars = {k: v for k, v in aux.items() if jnp.ndim(v) == 0}
            detail = {"residual": residual, **jax.device_get(scalars)}
            raise RuntimeError(
                f"Not converged after {steps} steps: "
                + ", ".join(f"{k}={v}" for k, v in detail.items())
            )
        return replace(self, residual=residual, steps=steps, converged=converged)

    def to_minimum(self) -> "Minimum":
        """Convert to legacy `Minimum(x, value, gradient, steps, converged)` NamedTuple."""
        return Minimum(
            x=self.value,
            value=self.objective,
            gradient=self.residual,
            steps=self.steps,
            converged=self.converged,
        )


class Minimum(NamedTuple):
    """Legacy optimization result container `(x, value, gradient, steps, converged)`."""

    x: object  # PyTree of the end point
    value: Array
    gradient: Array  # largest absolute component at x
    steps: Array  # accepted line searches
    converged: Array  # gradient <= gtol

    def checked(self) -> "Minimum":
        """Return this result, or raise `RuntimeError` if it did not converge; see `SolveResult.checked`."""
        self.to_result().checked()
        return self

    def to_result(self, aux: Any = None) -> SolveResult:
        """Convert to unified `SolveResult`."""
        return SolveResult(
            value=self.x,
            objective=self.value,
            residual=self.gradient,
            steps=self.steps,
            converged=self.converged,
            aux=aux,
        )


class _SearchedNewton(optx.AbstractRootFinder):
    """Backtracked Newton root finder reducing |fun|² at each line search.

    On a square system, Gauss–Newton coincides with Newton's method while
    enabling Optimistix's line search (which is defined on least-squares
    solvers). Posing it as an `AbstractRootFinder` ensures that the implicit
    adjoint solves with the Jacobian directly instead of its normal-equations
    square. Termination checks the residual norm directly: at a singular root
    such as a branch bifurcation, the step shrinks only as the square root of
    the residual and GMRES may not converge, yet its last iterate remains a
    usable search direction.
    """

    steps: optx.GaussNewton
    rtol = property(lambda self: self.steps.rtol)
    atol = property(lambda self: self.steps.atol)
    norm = property(lambda self: self.steps.norm)

    def __init__(self, atol, linear_solver):
        steps = optx.GaussNewton(0.0, atol, optx.max_norm, linear_solver=linear_solver)
        self.steps = eqx.tree_at(lambda s: s.search, steps, optx.BacktrackingArmijo())

    def init(self, *args):
        return self.steps.init(*args)

    def step(self, *args):
        return self.steps.step(*args)

    def terminate(self, fn, y, args, options, state, tags):
        small = self.norm(state.f_info.residual) <= self.atol
        return ~state.first_step & small, optx.RESULTS.successful

    def postprocess(self, *args):
        return self.steps.postprocess(*args)


@jax.jit(static_argnums=0, static_argnames=("max_steps", "restart"))
def newton(fun, x0, *args, atol: float, max_steps: int, restart: int = 30):
    r"""Solve `fun(x, *args) = 0` on a real or complex PyTree using compiled Newton–GMRES.

    Returns `(x, steps, residual)`, where `residual` is the largest real or
    imaginary component of `fun(x)` in absolute value. Complex leaves are solved
    in their real and imaginary parts, so `fun` need not be holomorphic.
    The Jacobian acts through exact forward derivatives of `fun` (which must map
    the PyTree of `x` to the same structure) without forming an explicit matrix.
    Each step backtracks until $\|\mathrm{fun}\|^2$ decreases, and iteration stops when
    `residual <= atol`.

    Directly JIT-compiled and composable with outer `jax.jit`, `jax.vmap`, and
    `jax.grad` (including traced `atol`, with the implicit adjoint reusing the
    same matrix-free GMRES solve). It does not raise on non-convergence; compare
    the returned residual against `atol`. Because Newton's method finds arbitrary
    roots (including saddle
    points or unintended branches), verify unscaled stationarity and branch
    selection separately when solving rescaled or preconditioned equations.
    """
    # At most ten restart cycles: an inexact step is still searched and corrected.
    gmres = lx.GMRES(rtol=1e-9, atol=atol / 10, restart=restart, max_steps=10)
    y0, restore = real_chart(x0)

    def residual(y, args):
        return real_chart(fun(restore(y), *args))[0]

    found = optx.root_find(
        residual,
        _SearchedNewton(atol, gmres),
        y0,
        args,
        max_steps=max_steps,
        adjoint=optx.ImplicitAdjoint(linear_solver=gmres),
        throw=False,
    )
    return (
        restore(found.value),
        found.stats["num_steps"],
        dynamics.max_abs(residual(found.value, args)),
    )


_newton = newton


def root(fun, x0, *args, atol: float, max_steps: int):
    """Run JIT-compiled `newton` on the host, returning `(x, steps)` or raising `RuntimeError` if the residual exceeds `atol`.

    Pass a stable callable for `fun` so that repeated calls reuse one compilation.
    """
    if atol < 1e-6 and not jax.config.jax_enable_x64:
        import warnings

        warnings.warn(
            f"solvers.root called with atol={atol:.1e} in float32; enable x64 for tight tolerances.",
            RuntimeWarning,
            stacklevel=2,
        )
    x, steps, residual = _newton(fun, x0, *args, atol=atol, max_steps=max_steps)
    if not residual <= atol:
        raise RuntimeError(f"Newton: residual={residual:.3g} after {steps} steps")
    return x, int(steps)


def bracketed(
    fun, lower, upper, *args, xtol: float, max_steps: int = 100, has_aux: bool = False
):
    r"""Find a bracketed root of a scalar `fun(x, *args)` in `[lower, upper]` using Chandrupatla's method.

    Returns `(x, evaluations, fun(x))`, followed by the auxiliary output at `x`
    when `has_aux=True` and `fun` returns `(value, aux)`. The endpoints must
    have values of opposite sign; on convergence, the root is enclosed in an
    interval of width at most $\mathrm{xtol} + 4\varepsilon |x|$, and `x` is the
    endpoint of smaller $|\mathrm{fun}|$. Inverse quadratic interpolation is
    used where safe and bisection elsewhere, requiring about as many
    evaluations as Brent's method on smooth functions (roughly one fifth as many
    as pure bisection).

    This function is pure, compatible with `jax.jit` and `jax.vmap`, and
    differentiable in `args` by the implicit function theorem (only `x` carries
    a derivative). It does not raise on failure: `x` is `NaN` if the endpoints
    do not enclose a sign change, if an evaluation yields `NaN`, or if
    `max_steps` evaluations do not resolve the root.
    """

    def evaluate(x):
        out = fun(x, *args)
        return out if has_aux else (out, None)

    def width(a, b):
        return jnp.abs(b - a), xtol + 4 * jnp.finfo(a.dtype).eps * jnp.abs(a)

    def running(carry):
        (a, fa, _), (b, fb, _), _, _, n = carry
        size, small = width(a, b)
        return (n < max_steps) & (fa * fb < 0) & (size > small)

    def advance(carry):
        first, second, (c, fc), t, n = carry
        (a, fa, _), (b, fb, _) = first, second
        x = a + t * (b - a)
        fx, aux = evaluate(x)
        # Keep the root between the new point a and b; c is the point left out.
        same = jnp.sign(fx) == jnp.sign(fa)
        c, fc = jnp.where(same, a, b), jnp.where(same, fa, fb)
        b, fb, _ = second = jax.tree.map(
            lambda p, q: jnp.where(same, p, q), second, first
        )
        a, fa = x, fx
        xi, phi = (a - b) / (c - b), (fa - fb) / (fc - fb)
        interpolate = (phi**2 < xi) & ((1 - phi) ** 2 < 1 - xi)
        t = jnp.where(
            interpolate,
            fa / (fb - fa) * fc / (fb - fc)
            + (c - a) / (b - a) * fa / (fc - fa) * fb / (fc - fb),
            0.5,
        )
        size, small = width(a, b)
        edge = small / (2 * size)
        return (a, fa, aux), second, (c, fc), jnp.clip(t, edge, 1 - edge), n + 1

    dtype = jnp.result_type(lower, upper, float)
    ends = jax.lax.stop_gradient((jnp.asarray(lower, dtype), jnp.asarray(upper, dtype)))

    def search(*_):
        first, second = ((x, *evaluate(x)) for x in ends)
        first, second, _, _, n = jax.lax.while_loop(
            running, advance, (first, second, first[:2], 0.5, 2)
        )
        (a, fa, _), (b, fb, _) = first, second
        size, small = width(a, b)
        best = jnp.abs(fa) <= jnp.abs(fb)
        x, value, aux = jax.tree.map(lambda p, q: jnp.where(best, p, q), first, second)
        found = (fa * fb <= 0) & ((size <= small) | (value == 0))
        return jnp.where(found, x, jnp.nan), (n, value, aux)

    x, (n, value, aux) = jax.lax.custom_root(
        lambda x: evaluate(x)[0],
        ends[0],
        search,
        lambda slope, y: y / slope(jnp.ones_like(y)),
        has_aux=True,
    )
    return (x, n, value, aux) if has_aux else (x, n, value)


_bracketed = jax.jit(
    bracketed, static_argnums=0, static_argnames=("max_steps", "has_aux")
)


def zero(
    fun, lower, upper, *args, xtol: float, max_steps: int = 100, has_aux: bool = False
):
    """Run JIT-compiled `bracketed` on the host, returning its outputs or raising `RuntimeError` if no root is resolved.

    Pass a stable callable for `fun` so that repeated calls reuse one compilation.
    """
    x, n, value, *aux = _bracketed(
        fun, lower, upper, *args, xtol=xtol, max_steps=max_steps, has_aux=has_aux
    )
    if not jnp.isfinite(x):
        raise RuntimeError(
            f"No root resolved in [{lower}, {upper}] by {n} evaluations: "
            f"last value {value}"
        )
    return float(x), int(n), float(value), *aux


def host(fun, like=0.0):
    """Wrap a non-traceable scalar Python function as a JAX `pure_callback`.

    Use this for host-side routines that raise exceptions, maintain caches, or
    step adaptively in Python. `fun` receives a Python `float` and returns a
    PyTree of floats matching the structure and dtypes of `like`. An exception
    raised inside `fun` aborts the compiled search with a `RuntimeError` quoting
    the original error. The surrounding search still compiles, but the wrapped
    callback is not differentiable.
    """
    shapes = jax.tree.map(lambda v: jax.ShapeDtypeStruct((), jnp.result_type(v)), like)

    def call(x):
        return jax.tree.map(
            lambda v, shape: np.asarray(v, shape.dtype), fun(float(x)), shapes
        )

    return lambda x: jax.pure_callback(call, shapes, x, vmap_method="sequential")


def minimum(fun, lower, upper, *args, xtol: float, max_steps: int = 100):
    """Minimize a unimodal scalar `fun(x, *args)` on `[lower, upper]` using golden-section search.

    Returns `(x, evaluations, fun(x))` at the lowest point evaluated. Iteration
    stops when successive points and their function values both differ by less
    than `xtol`. Each step contracts the interval by the golden ratio regardless
    of smoothness, requiring roughly three times as many evaluations as a
    parabolic search without needing derivatives.

    This function is pure and does not raise on failure: `x` is `NaN` if
    `max_steps` iterations do not resolve the minimum.
    """

    # Optimistix 0.1 places the first interior point as if lower were zero.
    def shifted(s, _):
        return fun(lower + s, *args)

    found = optx.minimise(
        shifted,
        optx.GoldenSearch(rtol=0.0, atol=xtol),
        jnp.zeros_like(upper - lower, dtype=float),
        options={"lower": 0.0, "upper": upper - lower},
        max_steps=max_steps,
        throw=False,
    )
    x = jnp.where(
        found.result == optx.RESULTS.successful, lower + found.state.middle, jnp.nan
    )
    return x, found.stats["num_steps"] + 1, found.state.f_middle


def expand_bracket(
    f,
    a,
    b,
    *args,
    factor: float = 2.0,
    max_expansions: int = 40,
    direction: str = "both",
):
    r"""Pure-JAX geometric bracket expansion for a scalar root of `f(x, *args)`.

    Starts from `[min(a, b), max(a, b)]` and expands outward by `factor * width`
    until `f(lo, *args) * f(hi, *args) <= 0` or `max_expansions` steps elapse.
    Composable with `jax.jit` and `jax.vmap`.

    Parameters
    ----------
    f : callable
        Scalar function `f(x, *args)`.
    a, b : float or Array
        Initial bracket endpoints.
    *args
        Extra positional arguments forwarded to `f`.
    factor : float, optional
        Geometric expansion factor applied to the bracket width (default `2.0`).
    max_expansions : int, optional
        Maximum number of expansion steps (default `40`).
    direction : {'both', 'right', 'left'}, optional
        `'both'` (default) expands the endpoint with smaller `|f|`; `'right'`
        expands only `hi`; `'left'` expands only `lo`.

    Returns
    -------
    tuple[Array, Array, Array]
        `(lo, hi, found)` where `found` is `True` iff finite values at `lo` and `hi`
        enclose a sign change or exact root (`f(lo) * f(hi) <= 0`).
    """
    if direction not in ("both", "right", "left"):
        raise ValueError(
            f"Unknown expansion direction {direction!r}; expected 'both', 'right', or 'left'."
        )
    dtype = jnp.result_type(a, b, float)
    a_arr = jnp.asarray(a, dtype=dtype)
    b_arr = jnp.asarray(b, dtype=dtype)
    lo0 = jnp.minimum(a_arr, b_arr)
    hi0 = jnp.maximum(a_arr, b_arr)
    fa0 = jnp.asarray(f(lo0, *args), dtype=dtype)
    fb0 = jnp.asarray(f(hi0, *args), dtype=dtype)
    fac = jnp.asarray(factor, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    max_i = jnp.asarray(max_expansions, dtype=jnp.int32)

    def cond(carry):
        _, _, fa, fb, i = carry
        return (i < max_i) & (fa * fb > 0) & jnp.isfinite(fa) & jnp.isfinite(fb)

    def body(carry):
        lo, hi, fa, fb, i = carry
        width = jnp.maximum(hi - lo, one)
        if direction == "left":
            lo_new = lo - fac * width
            return lo_new, hi, jnp.asarray(f(lo_new, *args), dtype=dtype), fb, i + one_i
        if direction == "right":
            hi_new = hi + fac * width
            return lo, hi_new, fa, jnp.asarray(f(hi_new, *args), dtype=dtype), i + one_i

        def _expand_left(st):
            l_cur, h_cur, _, fb_cur, w = st
            l_new = l_cur - fac * w
            return l_new, h_cur, jnp.asarray(f(l_new, *args), dtype=dtype), fb_cur

        def _expand_right(st):
            l_cur, h_cur, fa_cur, _, w = st
            h_new = h_cur + fac * w
            return l_cur, h_new, fa_cur, jnp.asarray(f(h_new, *args), dtype=dtype)

        lo_n, hi_n, fa_n, fb_n = jax.lax.cond(
            jnp.abs(fa) < jnp.abs(fb),
            _expand_left,
            _expand_right,
            (lo, hi, fa, fb, width),
        )
        return lo_n, hi_n, fa_n, fb_n, i + one_i

    lo_f, hi_f, fa_f, fb_f, _ = jax.lax.while_loop(cond, body, (lo0, hi0, fa0, fb0, zero_i))
    found = (fa_f * fb_f <= 0) & jnp.isfinite(fa_f) & jnp.isfinite(fb_f)
    return lo_f, hi_f, found


def bisect(
    fun,
    lower,
    upper,
    *args,
    xtol: float = 0.0,
    max_steps: int | None = None,
    f_lower=None,
    f_upper=None,
):
    r"""Find a bracketed root of a scalar `fun(x, *args)` in `[lower, upper]` by bisection.

    Returns `(x, evaluations, fun(x))`, resolving `[lower, upper]` down to width `<= xtol`
    (or exact 1-ULP floating-point spacing when `xtol == 0.0`). Handles both increasing
    and decreasing functions without sign-product underflow, accepts optional pre-evaluated
    endpoint values `f_lower` / `f_upper` to avoid redundant callback evaluations, and
    returns the endpoint of smaller `|fun|` (or `NaN` if the endpoints do not enclose a
    sign change or `max_steps` is exhausted before resolution).

    Pure JAX: compatible with `jax.jit`, `jax.vmap`, and implicit differentiation via
    `jax.lax.custom_root`.
    """
    dtype = jnp.result_type(lower, upper, float)
    a0 = jax.lax.stop_gradient(jnp.asarray(lower, dtype=dtype))
    b0 = jax.lax.stop_gradient(jnp.asarray(upper, dtype=dtype))
    swap = a0 > b0
    lo0 = jnp.where(swap, b0, a0)
    hi0 = jnp.where(swap, a0, b0)
    xtol_arr = jnp.asarray(xtol, dtype=dtype)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    cap_steps = max_steps is not None
    max_i = jnp.asarray(0 if max_steps is None else max_steps, dtype=jnp.int32)

    def search(*_):
        if f_lower is None:
            fa_raw = jnp.asarray(fun(a0, *args), dtype=dtype)
            n_init_a = 1
        else:
            fa_raw = jnp.asarray(f_lower, dtype=dtype)
            n_init_a = 0
        if f_upper is None:
            fb_raw = jnp.asarray(fun(b0, *args), dtype=dtype)
            n_init_b = 1
        else:
            fb_raw = jnp.asarray(f_upper, dtype=dtype)
            n_init_b = 0
        left0 = jnp.where(swap, fb_raw, fa_raw)
        right0 = jnp.where(swap, fa_raw, fb_raw)
        n0 = jnp.asarray(n_init_a + n_init_b, dtype=jnp.int32)

        def unresolved(carry):
            lo, hi, left, right, n = carry
            mid = lo / 2 + hi / 2
            opp_sign = ((left < 0) & (right > 0)) | ((left > 0) & (right < 0))
            within_budget = (n < max_i) if cap_steps else True
            return (
                within_budget
                & opp_sign
                & jnp.isfinite(left)
                & jnp.isfinite(right)
                & (lo < mid)
                & (mid < hi)
                & ((hi - lo) > xtol_arr)
            )

        def step(carry):
            lo, hi, left, right, n = carry
            mid = lo / 2 + hi / 2
            value = jnp.asarray(fun(mid, *args), dtype=dtype)
            same_as_lo = ((value < 0) & (left < 0)) | ((value > 0) & (left > 0))
            lo_n = jnp.where(same_as_lo, mid, lo)
            hi_n = jnp.where(same_as_lo, hi, mid)
            left_n = jnp.where(same_as_lo, value, left)
            right_n = jnp.where(same_as_lo, right, value)
            return lo_n, hi_n, left_n, right_n, n + one_i

        lo, hi, left, right, n = jax.lax.while_loop(
            unresolved, step, (lo0, hi0, left0, right0, n0)
        )
        mid = lo / 2 + hi / 2
        best_lo = jnp.abs(left) <= jnp.abs(right)
        x = jnp.where(best_lo, lo, hi)
        val = jnp.where(best_lo, left, right)
        bracketed_ok = (
            (((left <= 0) & (right >= 0)) | ((left >= 0) & (right <= 0)))
            & jnp.isfinite(left)
            & jnp.isfinite(right)
        )
        resolved = ((hi - lo) <= xtol_arr) | (~((lo < mid) & (mid < hi))) | (val == 0)
        return jnp.where(bracketed_ok & resolved, x, jnp.nan), (n, val)

    x, (n, val) = jax.lax.custom_root(
        lambda x: jnp.asarray(fun(x, *args), dtype=dtype),
        lo0,
        search,
        lambda slope, y: y / slope(jnp.ones_like(y)),
        has_aux=True,
    )
    return x, n, val


def scan_roots(fun, grid, *args, max_roots: int, xtol: float = 0.0, max_steps: int | None = None) -> Array:
    """Roots of a scalar `fun(x, *args)` at the sign changes between neighboring points of the 1D `grid`.

    Returns the first `max_roots` roots in grid order, each refined by `bisect`, with `NaN`
    in unused entries. Two roots between neighboring points are missed, and a pole with a
    sign change is returned like a root. Pure JAX; `max_roots` is static.
    """
    values = jax.vmap(lambda x: fun(x, *args))(grid)
    sign = jnp.sign(values)
    change = (sign[:-1] == 0) | (sign[:-1] * sign[1:] < 0)
    change = change.at[-1].set(change[-1] | (sign[-1] == 0))
    left = jnp.nonzero(change, size=max_roots, fill_value=0)[0]

    def refine(i):
        return bisect(
            fun, grid[i], grid[i + 1], *args,
            xtol=xtol, max_steps=max_steps, f_lower=values[i], f_upper=values[i + 1],
        )[0]

    return jnp.where(jnp.arange(max_roots) < jnp.sum(change), jax.vmap(refine)(left), jnp.nan)


def damped_iteration(
    correction, x0, *args, mixing: float, tol: float, max_steps: int
) -> SolveResult:
    r"""Iterate $x \leftarrow x + \alpha\,\mathrm{step}(x)$ on a PyTree until the residual falls to `tol`.

    `correction(x, *args)` returns `(step, residual, aux)`. The scalar `residual`
    decides convergence and may differ from the size of the step, as it must
    when the step is preconditioned or constraints have their own tolerances.
    `aux` holds diagnostics of the current iterate. For a plain self-consistent
    map use `fixed_point`.

    `mixing` is the factor $\alpha$. The returned `residual` and `aux` belong to
    the returned `value`, whose correction is always evaluated: with
    `max_steps=0` this checks `x0`. A NaN residual ends the iteration
    unconverged. Pure JAX; `mixing`, `tol` and `max_steps` may be traced.
    """

    def running(carry):
        _, i, _, residual, _ = carry
        return (i < max_steps) & (residual > tol)

    def advance(carry):
        x, i, step, _, _ = carry
        x = jax.tree.map(lambda a, b: a + mixing * b, x, step)
        return x, i + 1, *correction(x, *args)

    x, steps, _, residual, aux = jax.lax.while_loop(
        running, advance, (x0, 0, *correction(x0, *args))
    )
    return SolveResult(x, residual, steps, residual <= tol, aux=aux)


def fixed_point(
    fn,
    x0,
    *args,
    mixing: float = 1.0,
    tol: float = 1e-10,
    max_steps: int = 200,
) -> SolveResult:
    r"""Solve $x = \mathrm{fn}(x, *\mathrm{args})$ on a PyTree by damped iteration.

    Iterates $x \leftarrow (1 - \alpha) x + \alpha\,\mathrm{fn}(x)$ with
    $\alpha$ = `mixing` until $\max|\mathrm{fn}(x) - x| \le \mathrm{tol}$, as
    `damped_iteration` with that step and residual. To differentiate the
    solution, apply `observable.response.implicit_jvp` to $\mathrm{fn}(x) - x$.
    """

    def correction(x, *args):
        step = jax.tree.map(jnp.subtract, fn(x, *args), x)
        return step, dynamics.max_abs(step), None

    return damped_iteration(
        correction, x0, *args, mixing=mixing, tol=tol, max_steps=max_steps
    )


def start_sensitivity(solve, start, *, rtol: float = 1e-12, seed: int = 0):
    """Rerun `solve(start)` from a slightly moved start and return how far each output moves.

    Every real or complex leaf of the PyTree `start` gets Gaussian noise of size
    `rtol` times its largest entry (`rtol` itself for a zero leaf), but at least
    four units of rounding; integer leaves stay as they are. The result has the
    structure of the output of `solve`, with the largest absolute change of each
    array leaf. `solve` is any Python callable, called twice on the host.

    A converged, unique solution moves by about the solver tolerance. A large
    change marks an unconverged run or a choice between degenerate solutions, so
    compare the energy and the order parameter separately.
    """
    leaves, treedef = jax.tree.flatten(start)
    keys = jax.random.split(jax.random.key(seed), max(len(leaves), 1))

    def move(leaf, key):
        leaf = jnp.asarray(leaf)
        if not jnp.issubdtype(leaf.dtype, jnp.inexact):
            return leaf
        size = jnp.max(jnp.abs(leaf), initial=0)
        step = max(rtol, 4 * float(jnp.finfo(leaf.dtype).eps)) * jnp.where(size > 0, size, 1)
        return leaf + step * jax.random.normal(key, leaf.shape, leaf.dtype)

    moved = jax.tree.unflatten(treedef, map(move, leaves, keys))

    def change(a, b):
        return float(np.max(np.abs(1.0 * np.asarray(a) - 1.0 * np.asarray(b)), initial=0))

    return jax.tree.map(change, solve(start), solve(moved))


def least_squares(
    fn,
    x0,
    *args,
    rtol: float = 1e-8,
    atol: float = 1e-8,
    max_steps: int = 128,
):
    r"""Nonlinear least-squares solver minimizing $\frac{1}{2}\|\mathrm{fn}(x, *\mathrm{args})\|_2^2$ via Levenberg–Marquardt.

    Wraps `optimistix.least_squares(..., optx.LevenbergMarquardt(rtol=rtol, atol=atol))`.
    Pure JAX: composable with `jax.jit`, `jax.vmap`, and `jax.grad`.

    Returns
    -------
    tuple[PyTree, Array, Array]
        `(x, steps, residual_l2)` where `residual_l2` is $\|\mathrm{fn}(x, *\mathrm{args})\|_2$.
    """
    found = optx.least_squares(
        lambda x, a: fn(x, *a),
        optx.LevenbergMarquardt(rtol=rtol, atol=atol),
        x0,
        args,
        max_steps=max_steps,
        throw=False,
    )
    r = fn(found.value, *args)
    r_l2 = jnp.sqrt(
        sum(jnp.sum(jnp.abs(leaf) ** 2) for leaf in jax.tree.leaves(r))
    )
    return found.value, found.stats["num_steps"], r_l2
