r"""Folded checkerboard Holstein solution at $\mu = -2g^2/\omega_b$ (`1707.05902`, Eqs. 139–143).

No pairing. Even bipartite axes, real even hopping between opposite sublattices.
All fields in FFT order, retaining the full zone. For less symmetry, see `sublattice`.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from ... import dynamics
from ..._state import VariationalState
from ...gaussian import bosons, fermions
from ._displacement import _stationary_displacement
from .model import Model


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class State(VariationalState):
    r"""One-spin field $\xi_{\mathbf{k}} \sigma_z + b_{\mathbf{k}} \sigma_x$ in $(\mathbf{k}, \mathbf{k} + \mathbf{Q})$, and phonon fields."""

    xi: Array
    b: Array
    K_p: Array
    lam: Array


def _fft(a):
    return jnp.fft.fftn(a).real


def _ifft(a):
    return jnp.fft.ifftn(a).real


def _reference(state, model, T):
    xi, b, K_p, lam = state.xi, state.b, state.K_p, state.lam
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
    r"""Per site, no $\mu$ term. Physical displacement is $\text{displacement} + (-1)^i d_s$.

    `N_pi` is the static charge structure factor
    $\frac{1}{N} \sum_{ij} (-1)^{i-j} \langle n_i n_j \rangle$, disconnected part included.
    """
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
        "N_pi": 4 * z.size * rho_s**2 + (1 + jnp.sum(z**2 - y**2)) / 2,
    }


def _correction(state, model, T):
    omega_b, g = model.omega_b, model.g
    z, y, D, _, P, dressed, V_half, E, _ = _reference(state, model, T)
    v = _ifft(V_half)
    xi = _fft(dressed + v * z)
    b = _fft(v * y) + 2 * g**2 / omega_b * y.ravel()[0]
    weights = dressed * z
    L = jnp.sum(weights) - _fft(weights)
    K_p = omega_b + 4 * state.lam**2 * L
    lam = _stationary_displacement(model, D, P, L)
    diff = jax.tree.map(jnp.subtract, State(xi, b, K_p, lam), state)
    return diff, dynamics.max_abs(diff), E.min()


@jax.jit
def _iterate(model, T, staggered, mixing, tol, max_steps):
    hopping, omega_b, g = model
    ones = jnp.ones_like(hopping)
    seed = State(_fft(hopping), -staggered * ones, omega_b * ones, g / omega_b * ones)

    return dynamics.fixed_point(_correction, seed, mixing, tol, max_steps, model, T)


def solve(
    model: Model,
    T: float,
    *,
    staggered: float = 1.0,
    mixing: float = 0.6,
    tol: float | None = None,
    max_steps: int = 2000,
) -> tuple[State, int, float]:
    r"""Return state, iterations, max field change. Check $\rho_s$ for loss of order."""
    if tol is None:
        tol = 1e-10 if model.hopping.dtype == jnp.float64 else 1e-5
    if not (T >= 0 and 0 < mixing <= 1 and tol > 0):
        raise ValueError("Require T ≥ 0, mixing in (0,1] and tol > 0.")
    state, steps, residual, gap = _iterate(model, T, staggered, mixing, tol, max_steps)
    steps, residual, gap = jax.device_get((steps, residual, gap))
    if not residual <= tol or (T == 0 and gap <= tol):
        raise RuntimeError(
            f"Unresolved CDW after {steps} steps: residual={residual:.3g}, gap={gap:.3g}"
        )
    return state, int(steps), float(residual)
