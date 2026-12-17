"""Compiled autonomous and non-autonomous evolution kernels, independent of the variational chart."""

import jax
import jax.numpy as jnp

from ..dynamics import (
    gl4_step,
    gl4_step_t,
    max_abs,
    midpoint_step,
    midpoint_step_t,
    rk4_step,
    rk4_step_t,
)
from ..geometry.phase import needs_retraction as _needs_retraction

_STEPPERS = {
    "rk4": rk4_step,
    "midpoint": midpoint_step,
    "gl4": gl4_step,
}
_VALID_INTEGRATORS = tuple(_STEPPERS)

_STEPPERS_T = {
    "rk4": rk4_step_t,
    "midpoint": midpoint_step_t,
    "gl4": gl4_step_t,
}
_VALID_INTEGRATORS_T = tuple(_STEPPERS_T)


def _validate_integrator(integrator: str) -> str:
    if integrator not in _STEPPERS:
        raise ValueError(
            f"Unknown integrator {integrator!r}; expected one of {_VALID_INTEGRATORS}."
        )
    return integrator


def _validate_integrator_t(integrator: str) -> str:
    if integrator not in _STEPPERS_T:
        raise ValueError(
            f"Unknown non-autonomous integrator {integrator!r}; expected one of {_VALID_INTEGRATORS_T}."
        )
    return integrator


def _resolve_retract_fn(state, retract_fn):
    if retract_fn is not None:
        return retract_fn
    return (lambda x: x.retract()) if hasattr(state, "retract") else None


def _step(rhs, state, dt, args, *, velocity=None, integrator: str = "rk4"):
    stepper = _STEPPERS[integrator]
    z = stepper(rhs, state, dt, *args, k1=velocity)
    return z.retract() if _needs_retraction(z) else z


def _step_t(rhs, state, t, dt, args, *, integrator: str = "rk4"):
    stepper = _STEPPERS_T[integrator]
    z = stepper(rhs, state, t, dt, *args)
    return z.retract() if _needs_retraction(z) else z


def _integrate(
    state,
    rhs,
    H,
    dt,
    n_iter,
    *args,
    integrator: str = "rk4",
    retract_every: int = 0,
    retract_fn=None,
):
    """Integrate an autonomous flow for `n_iter` steps with optional periodic retraction every `retract_every` steps."""
    ret_fn = _resolve_retract_fn(state, retract_fn)
    use_periodic = retract_every > 0 and ret_fn is not None

    def body(i, y):
        y = _step(rhs, y, dt, (H, *args), integrator=integrator)
        if use_periodic:
            y = jax.lax.cond(((i + 1) % retract_every) == 0, ret_fn, lambda x: x, y)
        return y

    return jax.lax.fori_loop(0, n_iter, body, state)


def _integrate_t(
    state,
    rhs,
    H,
    t0,
    dt,
    n_iter,
    *args,
    integrator: str = "rk4",
    retract_every: int = 0,
    retract_fn=None,
):
    """Integrate a non-autonomous flow `rhs(state, t, H, *args)` for `n_iter` steps from `t0`."""
    ret_fn = _resolve_retract_fn(state, retract_fn)
    use_periodic = retract_every > 0 and ret_fn is not None
    rdtype = jnp.result_type(dt, t0)
    dt_f = jnp.asarray(dt, dtype=rdtype)
    t0_f = jnp.asarray(t0, dtype=rdtype)

    def body(i, y):
        y = _step_t(rhs, y, t0_f + i * dt_f, dt_f, (H, *args), integrator=integrator)
        if use_periodic:
            y = jax.lax.cond(((i + 1) % retract_every) == 0, ret_fn, lambda x: x, y)
        return y

    return jax.lax.fori_loop(0, n_iter, body, state)


@jax.jit(static_argnames=("rhs", "observe", "count", "integrator", "retract_every", "retract_fn"))
def _sample_path(
    state,
    rhs,
    H,
    dt,
    count,
    stride,
    observe,
    *args,
    integrator: str = "rk4",
    retract_every: int = 0,
    retract_fn=None,
):
    """Compiled autonomous trajectory scan; `retract_every` retracts every `retract_every` macro-steps (`stride` steps each)."""
    # The first sample is at t=0. Only the current state and the values
    # returned by observe need to survive the scan, not all covariances.
    ret_fn = _resolve_retract_fn(state, retract_fn)
    use_periodic = retract_every > 0 and ret_fn is not None

    def record(y, idx):
        y = _integrate(y, rhs, H, dt, stride, *args, integrator=integrator)
        if use_periodic:
            y = jax.lax.cond(((idx + 1) % retract_every) == 0, ret_fn, lambda x: x, y)
        return y, observe(y, H, state)

    first = observe(state, H, state)
    xs = jnp.arange(count, dtype=jnp.int32) if use_periodic else None
    last, samples = jax.lax.scan(record, state, xs, length=count)
    series = jax.tree.map(
        lambda a, b: jnp.concatenate((jnp.asarray(a)[None], b)), first, samples
    )
    return last, series


@jax.jit(static_argnames=("rhs", "observe", "count", "integrator", "retract_every", "retract_fn"))
def _sample_path_t(
    state,
    rhs,
    H,
    t0,
    dt,
    count,
    stride,
    observe,
    *args,
    integrator: str = "rk4",
    retract_every: int = 0,
    retract_fn=None,
):
    """Compiled non-autonomous trajectory scan for `rhs(state, t, H, *args)`.

    `retract_every` applies `retract_fn` (or `state.retract()`) every `retract_every`
    macro-steps (`retract_every * stride` elementary steps); `0` disables periodic retraction.
    """
    ret_fn = _resolve_retract_fn(state, retract_fn)
    use_periodic = retract_every > 0 and ret_fn is not None
    rdtype = jnp.result_type(dt, t0)
    dt_f = jnp.asarray(dt, dtype=rdtype)
    t0_f = jnp.asarray(t0, dtype=rdtype)

    def record(y, idx):
        t_start = t0_f + idx * (stride * dt_f)
        y = jax.lax.fori_loop(
            0,
            stride,
            lambda i, cur: _step_t(
                rhs, cur, t_start + i * dt_f, dt_f, (H, *args), integrator=integrator
            ),
            y,
        )
        if use_periodic:
            y = jax.lax.cond(((idx + 1) % retract_every) == 0, ret_fn, lambda x: x, y)
        t_end = t0_f + (idx + 1) * (stride * dt_f)
        return y, observe(y, t_end, H, state)

    first = observe(state, t0_f, H, state)
    last, samples = jax.lax.scan(record, state, jnp.arange(count, dtype=jnp.int32))
    series = jax.tree.map(
        lambda a, b: jnp.concatenate((jnp.asarray(a)[None], b)), first, samples
    )
    return last, series


@jax.jit(static_argnames=("rhs", "integrator", "retract_every", "retract_fn"))
def _stationary(
    state,
    rhs,
    H,
    dt,
    tol,
    max_steps,
    *args,
    integrator: str = "rk4",
    retract_every: int = 0,
    retract_fn=None,
):
    """Compiled imaginary-time / free-energy relaxation; `retract_every` retracts every `retract_every` steps."""
    ret_fn = _resolve_retract_fn(state, retract_fn)
    use_periodic = retract_every > 0 and ret_fn is not None

    def running(carry):
        _, i, v = carry
        return (i < max_steps) & (max_abs(v) > tol)

    def advance(carry):
        y, i, v = carry
        y = _step(rhs, y, dt, (H, *args), velocity=v, integrator=integrator)
        next_i = i + 1
        if use_periodic:
            y = jax.lax.cond((next_i % retract_every) == 0, ret_fn, lambda x: x, y)
        return y, next_i, rhs(y, H, *args)

    init = (state, 0, rhs(state, H, *args))
    state, i, velocity = jax.lax.while_loop(running, advance, init)
    if use_periodic:
        state = ret_fn(state)
    return state, i, max_abs(velocity)


# Only the unbound tangent method / hashable RHS descriptor and integrator options are static.
# A bound method would capture the initial state, embedding arrays in the executable and defeating reuse.
_run = jax.jit(
    _integrate, static_argnames=("rhs", "integrator", "retract_every", "retract_fn")
)
_run_donating = jax.jit(
    _integrate,
    static_argnames=("rhs", "integrator", "retract_every", "retract_fn"),
    donate_argnums=0,
)
_run_t = jax.jit(
    _integrate_t, static_argnames=("rhs", "integrator", "retract_every", "retract_fn")
)
_run_t_donating = jax.jit(
    _integrate_t,
    static_argnames=("rhs", "integrator", "retract_every", "retract_fn"),
    donate_argnums=0,
)
