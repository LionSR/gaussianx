"""Finite-temperature stationarity at fixed mean density per spin, 0 < ν < 1.

One-site homogeneous real singlets, not the staggered ansatz. This is a
fixed-point solver for the stationary equations, not a time integrator.
"""

import jax
import jax.numpy as jnp
from jax import Array

from . import holstein as h


def _chemical_potential(Delta, xi, T, filling):
    """Monotone frozen-field number equation: mean z = 1 − 2ν."""

    def bisect(_, bracket):
        lo, hi = bracket
        mu = (lo + hi) / 2
        d = xi - mu
        E = jnp.hypot(d, Delta)
        z = d * jnp.tanh(E / (2 * T)) / jnp.where(E == 0, 1.0, E)
        low = jnp.mean(z) > 1 - 2 * filling
        return jnp.where(low, mu, lo), jnp.where(low, hi, mu)

    # Bound the extreme occupations even for a nonzero pairing field.
    a = jnp.minimum(filling, 1 - filling)
    width = T * jnp.log(2 / a) + jnp.max(jnp.abs(Delta)) / jnp.sqrt(a)
    bounds = (jnp.min(xi) - width, jnp.max(xi) + width)
    lo, hi = jax.lax.fori_loop(0, 48, bisect, bounds)
    return (lo + hi) / 2


def _stationary(state, model, T, filling):
    _, r, _, _, _, P = h._reference(state)
    hopping, omega_b, g = model
    lam = state.lam
    # h._energy contains the half-filled constant −N g²/ω. Its omitted
    # density derivative is a uniform Hartree shift, restored in μ below.
    (_, D), (grad_r, grad_p, _) = h._fields(r, P, lam, model)
    Delta, xi = -grad_r
    mu_eff = _chemical_potential(Delta, xi, T, filling)
    q = jnp.stack([Delta, xi - mu_eff]) / (2 * T)
    Omega_p = 4 * grad_p
    squeeze = jnp.log(Omega_p / omega_b) / 2
    D_b = jnp.sqrt(omega_b * Omega_p) / T
    # K_q = ∂E_kin/∂(P_q λ_q²); evaluating it directly also works at λ_q=0.
    L = jnp.fft.ifftn(P * lam**2).real
    Z = jnp.exp(L - L.ravel()[0])
    bond = hopping * Z * jnp.fft.ifftn(r[1]).real
    K = jnp.sum(bond) - jnp.fft.fftn(bond).real
    K = K.at[(0,) * K.ndim].set(0.0)
    target = g / (omega_b + P * K / jnp.where(D > 0, D, 1.0))
    return h.State(q, squeeze, target, D_b), mu_eff - 4 * g**2 * filling / omega_b


@jax.jit
def _solve(state, model, T, filling, mixing, tol, max_steps):
    def evaluate(state, step):
        new, mu = _stationary(state, model, T, filling)
        change = jax.tree.map(jnp.subtract, new, state)
        return state, change, step, mu, h._residual(change)

    def update(carry):
        state, delta, step, _, _ = carry
        state = jax.tree.map(lambda y, dy: y + mixing * dy, state, delta)
        return evaluate(state, step + 1)

    def running(carry):
        return (carry[2] < max_steps) & (carry[-1] > tol)

    state, _, steps, mu, residual = jax.lax.while_loop(
        running, update, evaluate(state, 0)
    )
    return state, mu, steps, residual


def solve(
    model: h.Model,
    T: float,
    filling: float,
    *,
    pairing: float = 0.5,
    mixing: float = 0.6,
    tol: float = 1e-8,
    max_steps: int = 10_000,
) -> tuple[h.State, Array, int, float]:
    """Return state, physical μ, steps and maximum fixed-point residual.

    Use x64 for the default tolerance. An exactly normal seed stays normal;
    to compare branches, also supply a symmetry-breaking seed. The chemical
    potential is per particle and conjugate to 2ν, not ν.
    """
    if not (0 < filling < 1 and T > 0 and 0 < mixing <= 1):
        raise ValueError("Require 0 < filling < 1, T > 0 and 0 < mixing ≤ 1.")
    state = h.initial_state(model, T, pairing)
    state, mu, steps, residual = _solve(
        state, model, T, filling, mixing, tol, max_steps
    )
    if not float(residual) <= tol:
        raise RuntimeError(
            f"No stationary point after {steps} steps: residual={float(residual):.3g}."
        )
    return state, mu, int(steps), float(residual)


def observables(state: h.State, model: h.Model, T: float) -> dict[str, Array]:
    """Per-site physical observables, shifted f_s and uniform gap diagnostics."""
    data = h.observables(state, model, T)
    _, r, _, _, _, _ = h._reference(state)
    n = 1 - jnp.mean(r[1])
    omega_b, g = model.omega_b, model.g
    V_nn = 2 * jnp.mean((omega_b * state.lam - 2 * g) * state.lam)
    data["filling"] = n / 2
    data["f_s"] = data["free_energy"] + 2 * g**2 * n / omega_b
    data["Delta_dressed"] = V_nn * data["pair"]
    data["Delta_0"] = -V_nn * jnp.mean(r[0]) / 2
    return data
