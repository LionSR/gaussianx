"""Small JAX operations, retraction-aware PyTree steppers and trajectory recorders (Layer 0).

`record_steps` is the one time loop: it turns any one-step map into a sampled trajectory,
so a model supplies a step and an observable and never writes its own loop. Variational
states evolving under a Hamiltonian use `gaussianx.driver`, which is built on the same
recorder and the integrators in `STEPPERS`.

For adaptive or stiff Euclidean ODEs that do not require per-step manifold
retractions, use `diffeqsolve` (backed by Diffrax, from the `solvers` extra).
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .geometry.phase import needs_retraction
from .results import SolveResult


def singlet_covariance(q: Array) -> tuple[Array, Array]:
    r"""Return $|q|$ and $r$ in $\Omega_f = 2 q \cdot \sigma$, $\Gamma_f = \frac{1}{2}(I + r \cdot \sigma)$ with a leading $(x, z)$ axis."""
    s2 = jnp.sum(q * q, axis=0)
    small = s2 < 1e-6
    # Mask before sqrt: the singular derivative would leak into the pullback.
    safe_s2 = jnp.where(small, 1.0, s2)
    safe = jnp.sqrt(safe_s2)
    taylor = 1.0 - s2 / 3.0 + (2.0 / 15.0) * s2 * s2
    scale = jnp.where(small, taylor, jnp.tanh(safe) / safe)
    return jnp.where(s2 == 0, 0.0, jnp.sqrt(jnp.where(s2 == 0, 1.0, s2))), scale * q


def singlet_rhs(q: Array, s: Array, Delta: Array, xi: Array, T: Array) -> Array:
    r"""SM45 free-energy flow in real logit coordinates with $s = |q|$ and $\mathcal{H}_f = \Delta \sigma_x + \xi \sigma_z$."""
    # Extra transverse mobility (2s coth(2s) - 1) / s², times q_perp q_perp^T.
    # Maclaurin: 4/3 - 16/45 s² + 128/945 s⁴ - 256/4725 s⁶ + O(s⁸).
    small = jnp.abs(s) < 1e-3
    a = jnp.where(small, 1.0, s)
    s2 = s * s
    taylor = (4.0 / 3.0) - (16.0 / 45.0) * s2 + (128.0 / 945.0) * s2 * s2
    transverse = jnp.where(small, taylor, (2 * a / jnp.tanh(2 * a) - 1) / a**2)
    cross = transverse * (Delta * q[1] - xi * q[0])
    return jnp.stack([Delta + cross * q[1], xi - cross * q[0]]) - 2 * T * q


def _advance_from(state, k, h):
    if getattr(state, "needs_retraction", False) and getattr(
        state, "_retract_ode_stages", True
    ):
        retract_step = getattr(state, "retract_step", None)
        if retract_step is not None and not getattr(
            retract_step, "_is_default_retract_step", False
        ):
            return retract_step(k, h)
    return jax.tree.map(lambda y, dy: y + h * dy, state, k)


def heun_step_t(rhs, state, t, dt, *args, k1=None):
    """Fixed 2nd-order explicit Heun step for non-autonomous `rhs(state, t, *args)`."""
    if k1 is None:
        k1 = rhs(state, t, *args)
    k2 = rhs(_advance_from(state, k1, dt), t + dt, *args)
    return _advance_from(
        state,
        jax.tree.map(lambda a, b: 0.5 * (a + b), k1, k2),
        dt,
    )


def heun_step(rhs, state, dt, *args, k1=None):
    """Fixed 2nd-order explicit Heun step on an array PyTree; JIT the outer loop."""
    return heun_step_t(lambda y, _t, *a: rhs(y, *a), state, 0.0, dt, *args, k1=k1)


# Stage s evaluates at state + a dt k_{s-1} and time t + c dt; rows (a, b, c) with weight b.
_RK4_STAGES = (
    (0.0, 1.0 / 6.0, 0.0),
    (0.5, 1.0 / 3.0, 0.5),
    (0.5, 1.0 / 3.0, 0.5),
    (1.0, 1.0 / 6.0, 1.0),
)


def rk4_step_t(rhs, state, t, dt, *args, k1=None, scan_stages: bool = False):
    """Fixed 4th-order explicit Runge–Kutta step for non-autonomous `rhs(state, t, *args)`.

    With `scan_stages=True` the stages run in a `lax.scan`, so `rhs` is traced once
    instead of four times (twice when `k1` is given). That shortens compilation when
    `rhs` is large; the result agrees with the unrolled step to rounding.
    """
    half_dt = 0.5 * dt
    if scan_stages:

        def stage(carry, coef):
            k, acc = carry
            a, b, c = coef
            k = rhs(_advance_from(state, k, a * dt), t + c * dt, *args)
            return (k, jax.tree.map(lambda u, v: u + b * v, acc, k)), None

        stages = _RK4_STAGES
        if k1 is None:
            shape = jax.eval_shape(lambda: rhs(state, t, *args))
            k1 = acc = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), shape)
        else:
            acc = jax.tree.map(lambda v: v / 6, k1)
            stages = stages[1:]
        coefs = tuple(jnp.asarray(c) for c in zip(*stages, strict=True))
        (_, acc), _ = jax.lax.scan(stage, (k1, acc), coefs)
        return _advance_from(state, acc, dt)
    if k1 is None:
        k1 = rhs(state, t, *args)
    t_mid = t + half_dt
    k2 = rhs(_advance_from(state, k1, half_dt), t_mid, *args)
    k3 = rhs(_advance_from(state, k2, half_dt), t_mid, *args)
    k4 = rhs(_advance_from(state, k3, dt), t + dt, *args)
    return _advance_from(
        state,
        jax.tree.map(lambda a, b, c, d: a + 2 * b + 2 * c + d, k1, k2, k3, k4),
        dt / 6,
    )


def rk4_step(rhs, state, dt, *args, k1=None, scan_stages: bool = False):
    """Fixed 4th-order explicit Runge–Kutta step on an array PyTree; JIT the outer loop."""
    return rk4_step_t(
        lambda y, _t, *a: rhs(y, *a), state, 0.0, dt, *args, k1=k1, scan_stages=scan_stages
    )


def _solve_stages(update, k, tol, max_iter):
    """Solve the stage equations `k = update(k)` by fixed-point iteration.

    Stops once `k` moves by at most `tol` or after `max_iter` passes, then makes one more.
    That last pass drives the truncation below float64 rounding, so long-time symplectic
    energy conservation holds to ~1e-15 without secular drift. Every pass runs in one
    loop body: `update` is compiled once.
    """

    def body(carry):
        k, i, err, _ = carry
        last = ~((i < max_iter) & (err > tol))
        k_new = update(k)
        return k_new, i + 1, max_abs(jax.tree.map(jnp.subtract, k_new, k)), last

    start = k, 0, jnp.full_like(max_abs(k), jnp.inf), False
    return jax.lax.while_loop(lambda carry: ~carry[3], body, start)[0]


def fixed_point_step(update, state, *, fixed_iters: int | None = None, tol=1e-12, max_iter=12):
    r"""Solve an implicit one-step map $y' = \mathrm{update}(y')$ by fixed-point iteration from `state`.

    For a Cayley implicit midpoint step of $i \dot X = H[X] X$, `update` maps a guess
    $X'$ to $\mathrm{cay}(H[X, X'])\,X$ with the Hamiltonian at the averaged density.
    An integer `fixed_iters` applies `update` exactly that many times (reverse-AD friendly);
    otherwise iterates in a `lax.while_loop` until the guess moves by at most `tol` or
    `max_iter` passes, followed by one polish pass.
    """
    if fixed_iters is not None:
        return jax.lax.fori_loop(0, fixed_iters, lambda _, y: update(y), state)
    return _solve_stages(update, state, tol, max_iter)


def midpoint_step_t(
    rhs,
    y,
    t,
    dt,
    *args,
    k1=None,
    tol: float = 1e-12,
    max_iter: int = 12,
    fixed_iters: int | None = None,
):
    """2nd-order symplectic implicit midpoint step for non-autonomous `rhs(y, t, *args)`.

    Solves `k = rhs(at(k, dt / 2), t + dt / 2, *args)` and returns `at(k, dt)`.
    By default iterates via `lax.while_loop` to `tol` with one final fixed-point polish
    pass; an integer `fixed_iters` runs `fixed_iters + 1` passes in a `lax.fori_loop`
    instead (reverse-AD friendly).
    """
    half_dt = 0.5 * dt
    t_mid = t + half_dt

    def update(k):
        return rhs(_advance_from(y, k, half_dt), t_mid, *args)

    k = rhs(y, t, *args) if k1 is None else k1
    passes = None if fixed_iters is None else fixed_iters + 1
    k = fixed_point_step(update, k, fixed_iters=passes, tol=tol, max_iter=max_iter)
    return _advance_from(y, k, dt)


def midpoint_step(rhs, state, dt, *args, k1=None, tol=1e-12, max_iter=12):
    """2nd-order symplectic implicit midpoint step via fixed-point iteration in `lax.while_loop`.

    Solves `k = rhs(at(k, dt / 2), *args)` and returns `at(k, dt)`, where `at` uses
    `state.retract_step(k, h)` on stage-retracting manifolds and `state + h * k` on vector PyTrees.
    Preserves quadratic invariants (e.g. harmonic energies and symplectic/projector purities)
    to solver tolerance. Fully `jit` and `vmap` compatible.
    """
    return midpoint_step_t(
        lambda y, _t, *a: rhs(y, *a),
        state,
        0.0,
        dt,
        *args,
        k1=k1,
        tol=tol,
        max_iter=max_iter,
        fixed_iters=None,
    )


class GL4Coeffs(NamedTuple):
    """Butcher tableau coefficients for the 2-stage 4th-order Gauss–Legendre RK method."""

    a11: float
    a12: float
    a21: float
    a22: float
    c1: float
    c2: float


_GL4_S3_6 = math.sqrt(3.0) / 6.0
_GL4_A11 = 0.25
_GL4_A12 = 0.25 - _GL4_S3_6
_GL4_A21 = 0.25 + _GL4_S3_6
_GL4_A22 = 0.25
_GL4_C1 = 0.5 - _GL4_S3_6
_GL4_C2 = 0.5 + _GL4_S3_6

GL4_COEFFS = GL4Coeffs(
    a11=_GL4_A11,
    a12=_GL4_A12,
    a21=_GL4_A21,
    a22=_GL4_A22,
    c1=_GL4_C1,
    c2=_GL4_C2,
)


def cf4_step(state, first, second, dt, step_pair):
    r"""Fourth-order commutator-free Magnus step using two exponentials.

    Parameters
    ----------
    state
        Initial state at time $t$.
    first, second
        Hamiltonians $H_1,H_2$ at the two Gauss–Legendre nodes
        $t+(1/2\mp\sqrt{3}/6)\,\mathrm{d}t$, in chronological order.
    dt
        Full step length $\mathrm{d}t$.
    step_pair
        Callable `step_pair(y, a, H1, b, H2, dt)` that applies
        $\exp[-i\,\mathrm{d}t\,(a H_1+b H_2)]$ to $y$. It can combine
        couplings before constructing an operator or applying a matrix.
        Each pair of coefficients sums to $1/2$.

    Returns
    -------
    state
        State at $t+\mathrm{d}t$. For exact exponential actions and a smooth
        Hamiltonian the local error is $O(\mathrm{d}t^5)$.
    """
    gl4 = GL4_COEFFS
    half = step_pair(state, gl4.a21, first, gl4.a12, second, dt)
    return step_pair(half, gl4.a12, first, gl4.a21, second, dt)


def gl4_step_t(
    rhs, state, t, dt, *args, k1=None, tol=1e-12, max_iter=12, fixed_iters=None
):
    r"""4th-order symplectic 2-stage Gauss–Legendre RK step for non-autonomous `rhs(state, t, *args)`.

    Solves the coupled Gauss–Legendre stage equations at $t_{1,2} = t + c_{1,2}\Delta t$:

    $$
    K_1 = \mathrm{rhs}\!\big(\mathrm{at}(a_{11} K_1 + a_{12} K_2, \Delta t),\, t_1\big),
    \qquad
    K_2 = \mathrm{rhs}\!\big(\mathrm{at}(a_{21} K_1 + a_{22} K_2, \Delta t),\, t_2\big),
    $$

    initialized from explicit predictors at $c_{1,2} = \frac{1}{2} \mp \frac{\sqrt{3}}{6}$,
    and returns $\mathrm{at}\!\big(\frac{1}{2}(K_1 + K_2), \Delta t\big)$. When
    `fixed_iters` is an integer, runs a fixed-count `lax.fori_loop` (reverse-AD friendly);
    otherwise iterates via `lax.while_loop` to `tol` with one final polish pass.
    """
    t1 = t + _GL4_C1 * dt
    t2 = t + _GL4_C2 * dt
    k0 = rhs(state, t, *args) if k1 is None else k1
    K1_0 = rhs(_advance_from(state, k0, _GL4_C1 * dt), t1, *args)
    K2_0 = rhs(_advance_from(state, k0, _GL4_C2 * dt), t2, *args)

    def update(stages):
        K1, K2 = stages
        d1 = jax.tree.map(lambda u, v: _GL4_A11 * u + _GL4_A12 * v, K1, K2)
        d2 = jax.tree.map(lambda u, v: _GL4_A21 * u + _GL4_A22 * v, K1, K2)
        return (
            rhs(_advance_from(state, d1, dt), t1, *args),
            rhs(_advance_from(state, d2, dt), t2, *args),
        )

    K1, K2 = fixed_point_step(
        update, (K1_0, K2_0), fixed_iters=fixed_iters, tol=tol, max_iter=max_iter
    )

    return _advance_from(
        state,
        jax.tree.map(lambda u, v: 0.5 * (u + v), K1, K2),
        dt,
    )


def gl4_step(rhs, state, dt, *args, k1=None, tol=1e-12, max_iter=12):
    r"""4th-order symplectic 2-stage Gauss–Legendre RK step via `lax.while_loop`."""
    return gl4_step_t(
        lambda y, _t, *a: rhs(y, *a),
        state,
        0.0,
        dt,
        *args,
        k1=k1,
        tol=tol,
        max_iter=max_iter,
    )


STEPPERS = {
    "heun": heun_step_t,
    "rk4": rk4_step_t,
    "midpoint": midpoint_step_t,
    "gl4": gl4_step_t,
}
"""Non-autonomous integrators `stepper(rhs, y, t, dt, *args, k1=None)` by name."""


_YOSHIDA4_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))


def yoshida4_weights(dt: float | Array = 1.0) -> tuple[float | Array, float | Array, float | Array]:
    r"""Fourth-order Yoshida symmetric splitting substeps $(w_1\,\mathrm{d}t,\, w_0\,\mathrm{d}t,\, w_1\,\mathrm{d}t)$.

    Composing a time-reversible second-order step $S_2(h)$ as
    $S_4(\mathrm{d}t) = S_2(w_1\,\mathrm{d}t)\,S_2(w_0\,\mathrm{d}t)\,S_2(w_1\,\mathrm{d}t)$
    with

    $$
    w_1 = \frac{1}{2 - 2^{1/3}}, \qquad w_0 = 1 - 2 w_1 = -\frac{2^{1/3}}{2 - 2^{1/3}}
    $$

    cancels the $O(\mathrm{d}t^3)$ error ($2 w_1 + w_0 = 1$, $2 w_1^3 + w_0^3 = 0$) while
    preserving time reversibility and unitarity or symplecticity. Accepts either a Python
    float or a traced JAX scalar `dt`.
    """
    w1 = _YOSHIDA4_W1 * dt
    w0 = dt - 2.0 * w1
    return w1, w0, w1


def stepper(integrator: str):
    """Return the integrator registered in `STEPPERS` as `integrator`, or raise `ValueError`."""
    try:
        return STEPPERS[integrator]
    except KeyError:
        raise ValueError(
            f"Unknown integrator {integrator!r}; expected one of {tuple(STEPPERS)}."
        ) from None


def step(integrator: str, rhs, state, t, dt, *args, k1=None):
    """One step of `rhs(state, t, *args)` with a named integrator, then `state.retract()` if the state requires it."""
    z = stepper(integrator)(rhs, state, t, dt, *args, k1=k1)
    return z.retract() if needs_retraction(z) else z


def record_path(advance, state, xs, observe, *, length=None):
    """Scan `state = advance(state, x)` over output intervals and record `observe(state)`.

    `xs` has one entry per output interval along its leading axis, or is `None` with
    `length` intervals. Returns `(last, samples)`, where every leaf of `samples` has the
    initial sample first and `n_out + 1` entries. Only the observations are stored. An
    observable that needs the time keeps it in the state, as in `(y, t)`.

    JAX caches compiled code by function identity: call this inside a jitted function that
    receives the arrays as arguments, so that repeated calls reuse one executable.
    """

    def interval(y, x):
        y = advance(y, x)
        return y, observe(y)

    first = observe(state)
    last, rest = jax.lax.scan(interval, state, xs, length=length)
    samples = jax.tree.map(
        lambda a, b: jnp.concatenate((jnp.asarray(a)[None], b)), first, rest
    )
    return last, samples


def record_steps(step, state, xs, observe, *, counts=None, tail=None):
    """Record a trajectory of the one-step map `step(state, x)`, sampled between groups of steps.

    Leaves of `xs` have shape `(n_out, n_sub, ...)` and hold the input of each elementary
    step: its index, time, step size, noise increment or drive value. With `counts` of shape
    `(n_out,)`, interval `i` applies only its first `counts[i]` steps, which allows
    non-uniform output times and a traced number of steps; this form is not
    reverse-differentiable, and with it `xs` may be `None` for steps that take no input
    (they receive `None`). `tail`, with leaves of shape `(n_tail, ...)`, holds steps applied
    after the last sample: they enter the final state but are not observed. Returns
    `(last, samples)` as in `record_path`.

    For a scheme `step(y, t, dt)` sampled at arbitrary increasing `times`:

        xs, counts = substeps(times, max_dt)
        last, samples = record_steps(
            lambda y, x: step(y, *x), y0, xs, observe, counts=counts
        )

    For `n_steps` equal steps sampled every `stride` steps, `strided(n_steps, stride)`
    gives the step indices `(xs, tail)`.
    """

    def scan_all(y, sub):
        return jax.lax.scan(lambda z, x: (step(z, x), None), y, sub)[0]

    def scan_counted(y, interval):
        sub, count = interval
        return jax.lax.fori_loop(
            0, count, lambda j, z: step(z, jax.tree.map(lambda a: a[j], sub)), y
        )

    if counts is None:
        last, samples = record_path(scan_all, state, xs, observe)
    else:
        xs = jax.tree.map(jnp.asarray, xs)
        last, samples = record_path(scan_counted, state, (xs, jnp.asarray(counts)), observe)
    if tail is not None:
        last = scan_all(last, tail)
    return last, samples


def strided(n_steps: int, stride: int = 1) -> tuple[Array, Array]:
    """Step indices `(xs, tail)` for `record_steps`: samples after every `stride` steps, then the remainder.

    `xs` has shape `(n_steps // stride, stride)` and holds indices `0, …, n - 1` with
    `n = n_steps - n_steps % stride`; `tail` holds `n, …, n_steps - 1`.
    """
    if stride < 1 or n_steps < 0:
        raise ValueError(f"Need n_steps >= 0 and stride >= 1, got {n_steps} and {stride}.")
    n = n_steps - n_steps % stride
    return jnp.arange(n).reshape(-1, stride), jnp.arange(n, n_steps)


def substeps(times, max_dt: float):
    """Split the intervals between `times` into equal steps no longer than `max_dt`.

    `times` is concrete and non-decreasing, and starts with the time of the initial state.
    Returns `((t, dt), counts)` in NumPy for `record_steps`: step start times and sizes of
    shape `(n_out, max(counts))`, and the number of steps in each interval.
    """
    times = np.asarray(times, dtype=np.float64)
    spans = np.diff(times)
    if times.ndim != 1 or times.size == 0 or not np.all(spans >= 0.0):
        raise ValueError("times must be a non-empty, non-decreasing 1D array.")
    if not max_dt > 0.0:
        raise ValueError(f"max_dt must be positive, got {max_dt}.")
    counts = np.maximum(np.ceil(spans / max_dt), spans > 0.0).astype(np.int32)
    n_sub = max(1, counts.max(initial=1))
    dt = np.repeat((spans / np.maximum(counts, 1))[:, None], n_sub, axis=1)
    return (times[:-1, None] + dt * np.arange(n_sub), dt), counts


def diffeqsolve(rhs, y0, t0, t1, dt0, *args, solver="tsit5", ts=None, rtol=None, atol=None, **options):
    r"""Integrate $\dot y = \mathrm{rhs}(y, t, *\mathrm{args})$ from `t0` to `t1` with Diffrax; return its `Solution`.

    `solver` is a Diffrax solver or the snake-case name of one (`"tsit5"`, `"dopri5"`,
    `"implicit_euler"`, …). `ts` saves the solution at those times in place of a `saveat`
    option, and `rtol` with `atol` select an adaptive `PIDController`; other keyword arguments, such as `saveat` or `max_steps`, go to
    `diffrax.diffeqsolve`. `args` reach Diffrax unchanged, so a `SaveAt(fn=...)` receives
    them. The state moves in ambient coordinates without retraction, so a chart that
    needs a retraction after each step must use `record_steps` instead. Requires the
    `solvers` extra.
    """
    try:
        import diffrax
    except ImportError as exc:
        raise ImportError(
            "diffeqsolve requires Diffrax; install with `pip install 'gaussianx[solvers]'`."
        ) from exc

    if isinstance(solver, str):
        solver = getattr(diffrax, "".join(w.capitalize() for w in solver.split("_")))()
    if ts is not None:
        if "saveat" in options:
            raise ValueError("Pass either ts or saveat, not both.")
        options["saveat"] = diffrax.SaveAt(ts=ts)
    if (rtol is None) != (atol is None):
        raise ValueError("Pass rtol and atol together.")
    if rtol is not None:
        options["stepsize_controller"] = diffrax.PIDController(rtol=rtol, atol=atol)
    return diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, a: rhs(y, t, *a)),
        solver,
        t0=t0,
        t1=t1,
        dt0=dt0,
        y0=y0,
        args=args,
        **options,
    )


def max_abs(tree) -> Array:
    """Infinity norm by leaf; an empty spin sector contributes zero."""
    return jax.tree.reduce(
        jnp.maximum, jax.tree.map(lambda x: jnp.max(jnp.abs(x), initial=0), tree)
    )


def pade_poles(order: int) -> Array:
    r"""Coefficients $c_j$ of the diagonal Padé approximant $e^{-iz} \approx \prod_{j=1}^{p} \frac{1 - i c_j^* z}{1 + i c_j z}$.

    Every factor has unit modulus for real $z$ and $\mathrm{Re}\,c_j > 0$. The
    product agrees with $e^{-iz}$ through order $z^{2p}$, with leading error
    $\frac{(p!)^2}{(2p)!\,(2p+1)!} z^{2p+1}$.
    """
    p = int(order)
    if p < 1:
        raise ValueError(f"Padé order must be positive, got {order}.")
    # Numerator of the (p, p) approximant to exp(x), highest degree first.
    numerator = [
        math.comb(p, k) * math.factorial(2 * p - k) / math.factorial(2 * p)
        for k in range(p, -1, -1)
    ]
    return jnp.asarray(-1.0 / np.roots(numerator))


def tridiagonal_pade_evolve(
    diag: Array, offdiag: Array, psi: Array, dt: Array, n_steps: Array, poles: Array
) -> Array:
    r"""Apply $e^{-i\,n\,\mathrm{d}t\,H}$ for a real symmetric tridiagonal $H$ in $O(n \dim H)$ time.

    Each step multiplies the columns of `psi`, of shape `(dim, n_states)`, by the
    unitary factors of :func:`pade_poles`, written as
    $\frac{1 - i c^* z}{1 + i c z} = \left(1 + \frac{c^*}{c}\right)\frac{1}{1 + i c z} - \frac{c^*}{c}$
    so that one tridiagonal solve per pole suffices. The norm is conserved for
    any step. Accuracy requires $\lvert E - E_0\rvert\,\mathrm{d}t \lesssim 1$
    over the energies $E$ carried by the state, so subtract a typical energy
    $E_0$ from `diag` first. `dt` and `n_steps` may be traced.
    """
    lower, upper = jnp.pad(offdiag, (1, 0)), jnp.pad(offdiag, (0, 1))

    def step(_, state):
        for c in poles:
            a = 1j * c * dt
            ratio = jnp.conj(c) / c
            solved = jax.lax.linalg.tridiagonal_solve(
                a * lower, 1 + a * diag, a * upper, state
            )
            state = (1 + ratio) * solved - ratio * state
        return state

    return jax.lax.fori_loop(0, n_steps, step, psi)


def evolve_until_stationary(
    advance,
    state0,
    observe,
    *,
    step_dt: float = 1.0,
    t_init: float = 0.0,
    tol: float = 1e-5,
    max_time: float = 60.0,
) -> SolveResult:
    r"""Advance a state with `advance(state, dt)` until `observe(state)` settles within `tol`.

    Designed for host-side open-system or external master-equation propagators (such as
    QuTiP `mesolve` when direct steady-state solves exceed memory or time limits) where
    each call advances a Python state object over one time interval. After an optional
    initial burn-in `t_init`, takes intervals of at most `step_dt` until the observable
    change per `step_dt` interval satisfies
    $(\mathrm{step\_dt}/\mathrm{d}t)\max\lvert \mathrm{observe}(s_k) - \mathrm{observe}(s_{k-1})\rvert < \mathrm{tol}$
    or the elapsed time reaches `max_time`.

    Returns a :class:`~gaussianx.results.SolveResult` with `value = (state, obs)`,
    `residual` equal to the final scaled observable change, `steps` equal to the number of
    post-burn-in intervals, `converged = (residual < tol)`, `objective = None`, and
    `aux = {"time": elapsed}`.
    """
    step_dt = float(step_dt)
    t_init = float(t_init)
    tol = float(tol)
    max_time = float(max_time)
    if step_dt <= 0.0:
        raise ValueError(f"step_dt must be positive, got {step_dt}.")
    if t_init < 0.0:
        raise ValueError(f"t_init must be non-negative, got {t_init}.")
    if max_time <= t_init:
        raise ValueError(f"max_time ({max_time}) must exceed t_init ({t_init}).")
    if tol <= 0.0:
        raise ValueError(f"tol must be positive, got {tol}.")

    state = advance(state0, t_init) if t_init > 0.0 else state0
    t = t_init
    obs = observe(state)
    steps = 0
    change = math.inf
    while t < max_time:
        dt = min(step_dt, max_time - t)
        if dt <= 0.0:
            break
        state = advance(state, dt)
        t += dt
        steps += 1
        new = observe(state)
        diff_leaves = jax.tree.leaves(
            jax.tree.map(lambda a, b: np.abs(np.asarray(a) - np.asarray(b)), new, obs)
        )
        if not all(bool(np.all(np.isfinite(np.asarray(x)))) for x in jax.tree.leaves(new)):
            raw_change = math.nan
        elif diff_leaves:
            leaf_max = np.asarray([float(np.max(d)) if d.size else 0.0 for d in diff_leaves], dtype=np.float64)
            raw_change = float(np.max(leaf_max))
        else:
            raw_change = 0.0
        change = raw_change * (step_dt / dt)
        obs = new
        if change < tol:
            break
    return SolveResult(
        value=(state, obs),
        residual=change,
        steps=steps,
        converged=bool(change < tol and math.isfinite(change)),
        objective=None,
        aux={"time": t},
    )


__all__ = [
    "GL4Coeffs",
    "GL4_COEFFS",
    "STEPPERS",
    "diffeqsolve",
    "evolve_until_stationary",
    "fixed_point_step",
    "gl4_step",
    "gl4_step_t",
    "heun_step",
    "heun_step_t",
    "max_abs",
    "midpoint_step",
    "midpoint_step_t",
    "pade_poles",
    "record_path",
    "record_steps",
    "rk4_step",
    "rk4_step_t",
    "singlet_covariance",
    "singlet_rhs",
    "step",
    "stepper",
    "strided",
    "substeps",
    "tridiagonal_pade_evolve",
    "yoshida4_weights",
]
