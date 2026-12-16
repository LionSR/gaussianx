"""Small JAX operations shared by the reduced SM45 and Holstein flows."""

import jax
import jax.numpy as jnp
from jax import Array


def singlet_covariance(q: Array) -> tuple[Array, Array]:
    """Return |q| and r in Ω_f=2q·σ, Γ_f=(I+r·σ)/2, with a leading (x,z) axis."""
    s2 = jnp.sum(q * q, axis=0)
    small = s2 < 1e-6
    # Mask before sqrt: the singular derivative would leak into the pullback.
    safe_s2 = jnp.where(small, 1.0, s2)
    safe = jnp.sqrt(safe_s2)
    taylor = 1.0 - s2 / 3.0 + (2.0 / 15.0) * s2 * s2
    scale = jnp.where(small, taylor, jnp.tanh(safe) / safe)
    return jnp.where(s2 == 0, 0.0, jnp.sqrt(jnp.where(s2 == 0, 1.0, s2))), scale * q


def singlet_rhs(q: Array, s: Array, Delta: Array, xi: Array, T: Array) -> Array:
    """SM45 in real logit coordinates. s=|q|; H_f=Delta σ_x + xi σ_z."""
    # Extra transverse mobility (2s coth(2s) - 1) / s², times q_perp q_perp^T.
    # Maclaurin: 4/3 - 16/45 s² + 128/945 s⁴ - 256/4725 s⁶ + O(s⁸).
    small = jnp.abs(s) < 1e-3
    a = jnp.where(small, 1.0, s)
    s2 = s * s
    taylor = (4.0 / 3.0) - (16.0 / 45.0) * s2 + (128.0 / 945.0) * s2 * s2
    transverse = jnp.where(small, taylor, (2 * a / jnp.tanh(2 * a) - 1) / a**2)
    cross = transverse * (Delta * q[1] - xi * q[0])
    return jnp.stack([Delta + cross * q[1], xi - cross * q[0]]) - 2 * T * q


def rk4_step(rhs, state, dt, *args, k1=None):
    """Fixed step of an autonomous flow on an array PyTree; JIT the outer loop."""
    use_retract = hasattr(state, "retract_step")

    def at(k, h):
        if use_retract:
            return state.retract_step(k, h)
        return jax.tree.map(lambda y, dy: y + h * dy, state, k)

    if k1 is None:
        k1 = rhs(state, *args)
    k2 = rhs(at(k1, dt / 2), *args)
    k3 = rhs(at(k2, dt / 2), *args)
    k4 = rhs(at(k3, dt), *args)
    return at(
        jax.tree.map(lambda a, b, c, d: a + 2 * b + 2 * c + d, k1, k2, k3, k4), dt / 6
    )


def max_abs(tree) -> Array:
    """Infinity norm by leaf; an empty spin sector contributes zero."""
    return jax.tree.reduce(
        jnp.maximum, jax.tree.map(lambda x: jnp.max(jnp.abs(x), initial=0), tree)
    )


def fixed_point(correction, state, mixing, tol, max_steps, *args):
    """Damped iteration on a PyTree. JIT together with the caller.

    correction(state, *args) returns a step, a scalar convergence residual
    (which may differ from the step norm) and a diagnostic. Keep the step
    inside the loop, not in the returned device buffers.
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
