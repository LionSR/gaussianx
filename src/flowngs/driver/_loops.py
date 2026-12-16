"""Compiled autonomous evolution kernels, independent of the variational chart."""

import jax
import jax.numpy as jnp

from ..dynamics import max_abs, rk4_step


def _needs_retraction(state) -> bool:
    return bool(getattr(state, "needs_retraction", hasattr(state, "retract")))


def _step(rhs, state, dt, args, *, velocity=None):
    z = rk4_step(rhs, state, dt, *args, k1=velocity)
    return z.retract() if _needs_retraction(z) else z


def _integrate(state, rhs, H, dt, n_iter, *args):
    return jax.lax.fori_loop(
        0, n_iter, lambda _, y: _step(rhs, y, dt, (H, *args)), state
    )


@jax.jit(static_argnames=("rhs", "observe", "count"))
def _sample_path(state, rhs, H, dt, count, stride, observe, *args):
    # The first sample is at t=0. Only the current state and the values
    # returned by observe need to survive the scan, not all covariances.
    def record(y, _):
        y = _integrate(y, rhs, H, dt, stride, *args)
        return y, observe(y, H, state)

    first = observe(state, H, state)
    last, samples = jax.lax.scan(record, state, length=count)
    series = jax.tree.map(
        lambda a, b: jnp.concatenate((jnp.asarray(a)[None], b)), first, samples
    )
    return last, series


@jax.jit(static_argnames="rhs")
def _stationary(state, rhs, H, dt, tol, max_steps, *args):
    def running(carry):
        _, i, v = carry
        return (i < max_steps) & (max_abs(v) > tol)

    def advance(carry):
        y, i, v = carry
        y = _step(rhs, y, dt, (H, *args), velocity=v)
        return y, i + 1, rhs(y, H, *args)

    init = (state, 0, rhs(state, H, *args))
    state, i, velocity = jax.lax.while_loop(running, advance, init)
    return state, i, max_abs(velocity)


# Only the unbound tangent method is static. A bound method would capture
# the initial state, embedding arrays in the executable and defeating reuse.
_run = jax.jit(_integrate, static_argnames="rhs")
_run_donating = jax.jit(_integrate, static_argnames="rhs", donate_argnums=0)
