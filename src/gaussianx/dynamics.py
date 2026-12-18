"""Small JAX operations, retraction-aware PyTree steppers and trajectory recorders (Layer 0).

`record_steps` turns any one-step map into a sampled trajectory, so a model supplies a step
and an observable and never writes its own time loop. Variational states evolving under a
Hamiltonian use `gaussianx.driver`, which is built on the same recorder.

For adaptive or stiff Euclidean ODEs that do not require per-step manifold
retractions, use `gaussianx.driver._Driver.diffeqsolve` (backed by Diffrax).
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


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


def rk4_step_t(rhs, state, t, dt, *args, k1=None):
    """Fixed 4th-order explicit Runge–Kutta step for non-autonomous `rhs(state, t, *args)`."""
    half_dt = 0.5 * dt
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


def rk4_step(rhs, state, dt, *args, k1=None):
    """Fixed 4th-order explicit Runge–Kutta step on an array PyTree; JIT the outer loop."""
    return rk4_step_t(lambda y, _t, *a: rhs(y, *a), state, 0.0, dt, *args, k1=k1)


def midpoint_step_t(
    rhs,
    y,
    t,
    dt,
    *args,
    k1=None,
    tol: float = 1e-12,
    max_iter: int = 12,
    fixed_iters: int | None = 8,
):
    """2nd-order symplectic implicit midpoint step for non-autonomous `rhs(y, t, *args)`.

    Solves `k = rhs(at(k, dt / 2), t + dt / 2, *args)` and returns `at(k, dt)`.
    When `fixed_iters` is an integer (default `8`), runs a fixed-count `lax.fori_loop`
    (reverse-AD friendly); when `fixed_iters is None`, iterates via `lax.while_loop` to
    `tol` with one final fixed-point polish pass.
    """
    half_dt = 0.5 * dt
    t_mid = t + half_dt
    k0 = rhs(y, t, *args) if k1 is None else k1
    k_first = rhs(_advance_from(y, k0, half_dt), t_mid, *args)

    if fixed_iters is not None:
        k_sol = jax.lax.fori_loop(
            0,
            fixed_iters,
            lambda _, k: rhs(_advance_from(y, k, half_dt), t_mid, *args),
            k_first,
        )
    else:
        err0 = max_abs(jax.tree.map(lambda a, b: a - b, k_first, k0))

        def cond(carry):
            _, i, err = carry
            return (i < max_iter) & (err > tol)

        def body(carry):
            k, i, _ = carry
            k_new = rhs(_advance_from(y, k, half_dt), t_mid, *args)
            err = max_abs(jax.tree.map(lambda a, b: a - b, k_new, k))
            return k_new, i + 1, err

        k_sol, _, _ = jax.lax.while_loop(cond, body, (k_first, 1, err0))
        # One final fixed-point polish drives iteration truncation below float64 rounding
        # so long-time symplectic energy conservation holds to ~1e-15 without secular drift.
        k_sol = rhs(_advance_from(y, k_sol, half_dt), t_mid, *args)

    return _advance_from(y, k_sol, dt)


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

    def eval_stages(K1, K2):
        d1 = jax.tree.map(lambda u, v: _GL4_A11 * u + _GL4_A12 * v, K1, K2)
        d2 = jax.tree.map(lambda u, v: _GL4_A21 * u + _GL4_A22 * v, K1, K2)
        return (
            rhs(_advance_from(state, d1, dt), t1, *args),
            rhs(_advance_from(state, d2, dt), t2, *args),
        )

    if fixed_iters is not None:
        K1_sol, K2_sol = jax.lax.fori_loop(
            0, fixed_iters, lambda _, pair: eval_stages(pair[0], pair[1]), (K1_0, K2_0)
        )
    else:
        K1_1, K2_1 = eval_stages(K1_0, K2_0)
        err0 = jnp.maximum(
            max_abs(jax.tree.map(lambda a, b: a - b, K1_1, K1_0)),
            max_abs(jax.tree.map(lambda a, b: a - b, K2_1, K2_0)),
        )

        def cond(carry):
            _, _, i, err = carry
            return (i < max_iter) & (err > tol)

        def body(carry):
            K1, K2, i, _ = carry
            K1_new, K2_new = eval_stages(K1, K2)
            err = jnp.maximum(
                max_abs(jax.tree.map(lambda a, b: a - b, K1_new, K1)),
                max_abs(jax.tree.map(lambda a, b: a - b, K2_new, K2)),
            )
            return K1_new, K2_new, i + 1, err

        K1_sol, K2_sol, _, _ = jax.lax.while_loop(cond, body, (K1_1, K2_1, 1, err0))
        K1_sol, K2_sol = eval_stages(K1_sol, K2_sol)

    return _advance_from(
        state,
        jax.tree.map(lambda u, v: 0.5 * (u + v), K1_sol, K2_sol),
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


def record_steps(step, state, xs, observe, *, counts=None):
    """Record a trajectory of the one-step map `step(state, x)`, sampled between groups of steps.

    Leaves of `xs` have shape `(n_out, n_sub, ...)` and hold the input of each elementary
    step: its time, step size, noise increment or drive value. With `counts` of shape
    `(n_out,)`, interval `i` applies only its first `counts[i]` steps, which allows
    non-uniform output times; this form is not reverse-differentiable. Returns
    `(last, samples)` as in `record_path`.

    For a scheme `step(y, t, dt)` sampled at arbitrary increasing `times`:

        xs, counts = substeps(times, max_dt)
        last, samples = record_steps(
            lambda y, x: step(y, *x), y0, xs, observe, counts=counts
        )
    """

    def scan_all(y, sub):
        return jax.lax.scan(lambda z, x: (step(z, x), None), y, sub)[0]

    def scan_counted(y, interval):
        sub, count = interval
        return jax.lax.fori_loop(
            0, count, lambda j, z: step(z, jax.tree.map(lambda a: a[j], sub)), y
        )

    if counts is None:
        return record_path(scan_all, state, xs, observe)
    xs = jax.tree.map(jnp.asarray, xs)
    return record_path(scan_counted, state, (xs, jnp.asarray(counts)), observe)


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


def max_abs(tree) -> Array:
    """Infinity norm by leaf; an empty spin sector contributes zero."""
    return jax.tree.reduce(
        jnp.maximum, jax.tree.map(lambda x: jnp.max(jnp.abs(x), initial=0), tree)
    )


def fixed_point(correction, state, mixing, tol, max_steps, *args):
    """Run damped fixed-point iteration on a PyTree (intended to be JIT-compiled with its caller).

    `correction(state, *args)` returns `(step, residual, aux)`, where `residual`
    is a scalar convergence criterion (which may differ from the step norm) and
    `aux` is a diagnostic payload. The intermediate `step` buffer is discarded
    when the loop terminates and is omitted from the returned tuple.
    """

    def running(carry):
        _, i, _, residual, _ = carry
        return (i < max_steps) & (residual > tol)

    def advance(carry):
        y, i, step, _, _ = carry
        y = jax.tree.map(lambda a, b: a + mixing * b, y, step)
        return y, i + 1, *correction(y, *args)

    initial = (state, 0, *correction(state, *args))
    state, steps, _, residual, aux = jax.lax.while_loop(running, advance, initial)
    return state, steps, residual, aux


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
