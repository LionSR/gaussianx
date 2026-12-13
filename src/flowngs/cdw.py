"""Folded checkerboard Holstein solution at μ=−2g²/ω_b (1707.05902, 139–143).

No pairing. Even bipartite axes, real even hopping between opposite sublattices.
All fields in FFT order, retaining the full zone. For less symmetry, see sublattice.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from . import bosons, fermions
from .holstein import Model


class State(NamedTuple):
    """One-spin field ξ_k σ_z + b_k σ_x in (k,k+Q), and phonon fields."""

    xi: Array
    b: Array
    K_p: Array
    lam: Array


def _fft(a):
    return jnp.fft.fftn(a).real


def _ifft(a):
    return jnp.fft.ifftn(a).real


def _reference(state, model, T):
    xi, b, K_p, lam = state
    hopping, omega_b, g = model
    E = jnp.hypot(xi, b)
    beta = 1 / jnp.where(T == 0, 1.0, T)
    factor = jnp.where(T == 0, 1.0, jnp.tanh(beta * E / 2)) / jnp.where(E == 0, 1.0, E)
    z, y = _ifft(xi * factor), _ifft(b * factor)
    # 2ρ_ij = δ_ij − z_(i−j) − (−1)^i y_(i−j); z and y have disjoint support.
    D = (1 - _fft(z**2 + y**2)) / 2
    scale = jnp.sqrt(K_p / omega_b)
    D_b = beta * omega_b * scale
    nu = jnp.where(T == 0, 1.0, bosons.thermal_variance(D_b))
    X, P = nu * scale, nu / scale
    kernel = _ifft(P * lam**2)
    dressed = hopping * jnp.exp(kernel - kernel.ravel()[0])
    return z, y, D, X, P, dressed, (omega_b * lam - 2 * g) * lam, E, D_b


def observables(state: State, model: Model, T: float) -> dict[str, Array]:
    """Per site, no μ term. Physical displacement is displacement + (−1)^i d_s."""
    omega_b, g = model.omega_b, model.g
    z, y, D, X, P, dressed, V_half, E, D_b = _reference(state, model, T)
    rho_s = -y.ravel()[0] / 2
    energy = (
        -jnp.sum(dressed * z)
        + jnp.mean(V_half * D)
        - g**2 / omega_b * (1 + 4 * rho_s**2)
        + omega_b / 4 * jnp.mean(X + P - 2)
    )
    S = jnp.mean(
        2 * fermions.mode_entropy(E / jnp.where(T == 0, 1.0, T))
        + bosons.mode_entropy(D_b)
    )
    S = jnp.where(T == 0, 0.0, S)
    return {
        "energy": energy,
        "entropy": S,
        "free_energy": energy - T * S,
        "rho_s": rho_s,
        "displacement": -2 * g / omega_b,
        "d_s": -4 * g / omega_b * rho_s,
        "doublon": 0.25 + rho_s**2,
    }


def _target(state, model, T):
    omega_b, g = model.omega_b, model.g
    z, y, D, _, P, dressed, V_half, E, _ = _reference(state, model, T)
    v = _ifft(V_half)
    xi = _fft(dressed + v * z)
    b = _fft(v * y) + 2 * g**2 / omega_b * y.ravel()[0]
    weights = dressed * z
    L = jnp.sum(weights) - _fft(weights)
    K_p = omega_b + 4 * state.lam**2 * L
    # Keep λ_0=g/ω_b also for a pure fixed-number state (D_0=0).
    denom = omega_b * D + P * L
    lam = g * D / jnp.where(denom == 0, 1.0, denom)
    lam = lam.at[(0,) * D.ndim].set(g / omega_b)
    return State(xi, b, K_p, lam), E.min()


@jax.jit
def _iterate(model, T, staggered, mixing, tol, max_steps):
    hopping, omega_b, g = model
    ones = jnp.ones_like(hopping)
    seed = State(_fft(hopping), -staggered * ones, omega_b * ones, g / omega_b * ones)

    def evaluate(state, i):
        target, gap = _target(state, model, T)
        diff = jax.tree.map(jnp.subtract, target, state)
        return state, i, diff, jnp.max(jnp.abs(jnp.stack(diff))), gap

    def update(carry):
        state, i, diff, _, _ = carry
        return evaluate(jax.tree.map(lambda a, d: a + mixing * d, state, diff), i + 1)

    def running(carry):
        return (carry[1] < max_steps) & (carry[3] > tol)

    return jax.lax.while_loop(running, update, evaluate(seed, 0))


def solve(
    model: Model,
    T: float,
    *,
    staggered: float = 1.0,
    mixing: float = 0.6,
    tol: float | None = None,
    max_steps: int = 2000,
) -> tuple[State, int, float]:
    """Return state, iterations, max field change. Check ρ_s for loss of order."""
    if tol is None:
        tol = 1e-10 if model.hopping.dtype == jnp.float64 else 1e-5
    if not (T >= 0 and 0 < mixing <= 1 and tol > 0):
        raise ValueError("Require T ≥ 0, mixing in (0,1] and tol > 0.")
    state, steps, _, residual, gap = _iterate(
        model, T, staggered, mixing, tol, max_steps
    )
    if not float(residual) <= tol or (T == 0 and float(gap) <= tol):
        raise RuntimeError(
            f"Unresolved CDW after {steps} steps: residual={float(residual):.3g}, gap={float(gap):.3g}"
        )
    return state, int(steps), float(residual)
