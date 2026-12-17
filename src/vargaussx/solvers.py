"""Roots and scalar minima of real JAX functions; not time integrators."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx

from . import dynamics


class _SearchedNewton(optx.AbstractRootFinder):
    """Newton steps, each backtracked until |fun|² decreases.

    Gauss–Newton on a square system is Newton, and Optimistix searches only
    its least-squares solvers; posed as a root finder, the implicit adjoint
    solves with the Jacobian and not with its square. Stop on the residual,
    not on the last step: at a singular root, such as a bifurcation of a
    branch, the step shrinks only as its square root and GMRES does not
    converge, but its last iterate is still searched as a step.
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


def newton(fun, x0, *args, atol: float, max_steps: int, restart: int = 30):
    r"""Newton–GMRES for `fun(x, *args) = 0` on a real floating-point PyTree.

    Return `(x, steps, max |fun(x)|)`. The Jacobian acts through exact forward
    derivatives of `fun`, which must map the tree of `x` to itself; no matrix is formed.
    Each step backtracks until $\|\mathrm{fun}\|^2$ decreases, and the search stops when
    $\max|\mathrm{fun}| \le \mathrm{atol}$. Pure: usable under `jit`, `vmap`, and
    `grad`, where the implicit adjoint reuses the same matrix-free solve. Nothing raises:
    compare the returned residual with `atol`.

    This is not a minimizer. Verify unscaled stationarity and the desired branch
    separately when solving rescaled or preconditioned equations.
    """
    # At most ten restart cycles: an inexact step is still searched and corrected.
    gmres = lx.GMRES(rtol=1e-9, atol=atol / 10, restart=restart, max_steps=10)
    found = optx.root_find(
        lambda x, args: fun(x, *args),
        _SearchedNewton(atol, gmres),
        x0,
        args,
        max_steps=max_steps,
        adjoint=optx.ImplicitAdjoint(linear_solver=gmres),
        throw=False,
    )
    return (
        found.value,
        found.stats["num_steps"],
        dynamics.max_abs(fun(found.value, *args)),
    )


_newton = jax.jit(newton, static_argnums=0, static_argnames=("max_steps", "restart"))


def root(fun, x0, *args, atol: float, max_steps: int):
    """Compiled newton on the host: return (x, steps) or raise above atol.

    Pass a stable callable, so that repeated calls reuse one compilation.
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
    r"""Chandrupatla's root of a scalar `fun(x, *args)` between `lower` and `upper`.

    Return `(x, evaluations, fun(x))`, followed by the auxiliary output at `x` when
    `fun` returns `(value, aux)`. The endpoints must have values of opposite sign; the
    root is then enclosed in an interval no longer than $\mathrm{xtol} + 4\varepsilon |x|$
    and `x` is its endpoint of smaller $|\mathrm{fun}|$. Inverse quadratic interpolation
    is taken where safe and bisection elsewhere: a smooth function costs about as many
    evaluations as Brent's method, a fifth of those of bisection.

    Pure: usable under `jit` and `vmap`, and differentiable in `args` by the implicit
    function theorem (`x` only; the other outputs carry no derivative). Nothing raises:
    `x` is `NaN` if the endpoints do not enclose a sign change, if a value is `NaN`, or
    if `max_steps` evaluations do not resolve the root.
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
    """Compiled bracketed on the host: return its outputs or raise without a root.

    Pass a stable callable, so that repeated calls reuse one compilation.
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
    """Make a host function of one scalar traceable, as a callback.

    For an inner routine that cannot be traced: it raises, caches or steps
    adaptively in Python. fun receives a float and returns a PyTree of
    floats with the structure of `like`. An exception in it ends the compiled
    search as a RuntimeError that quotes the original one. The search around
    it still compiles, but nothing is differentiable.
    """
    shapes = jax.tree.map(lambda v: jax.ShapeDtypeStruct((), jnp.result_type(v)), like)

    def call(x):
        return jax.tree.map(
            lambda v, shape: np.asarray(v, shape.dtype), fun(float(x)), shapes
        )

    return lambda x: jax.pure_callback(call, shapes, x, vmap_method="sequential")


def minimum(fun, lower, upper, *args, xtol: float, max_steps: int = 100):
    """Golden-section minimum of a scalar fun(x, *args) between lower and upper.

    Return (x, evaluations, fun(x)) at the lowest point evaluated, for a
    function with one minimum in the interval. Stop when successive points
    and their values both differ by less than xtol. Each step shortens the
    interval by the golden ratio only, whatever the smoothness: about three
    times the evaluations of a parabolic search. Pure, with no derivatives.
    Nothing raises: x is NaN if max_steps do not resolve the minimum.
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
