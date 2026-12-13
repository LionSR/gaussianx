"""Fermion covariances in blocked order; see NOTATION.md and 1707.05902, Eq. 29."""

import jax.numpy as jnp
from jax import Array, nn


def nambu_covariance(Gamma_m: Array) -> Array:
    """Return Γ_f = ⟨C C†⟩ from Γ_m, shape (..., 2N, 2N), without dense basis products."""
    # W_m has only two nonzero entries in each row. Apply W_m† and W_m
    # by combining blocks, keeping the basis conversion quadratic in N.
    a1, a2 = jnp.split(Gamma_m, 2, axis=-2)
    left = jnp.concatenate((a1 + 1j * a2, a1 - 1j * a2), axis=-2)
    x, y = jnp.split(left, 2, axis=-1)
    rotated = jnp.concatenate((x - 1j * y, x + 1j * y), axis=-1)
    return 0.5 * jnp.eye(Gamma_m.shape[-1], dtype=Gamma_m.dtype) - 0.25j * rotated


def bipartite_ground_state(M: Array) -> Array:
    """Return Γ_m for H = i a₁ᵀ M a₂ with real nonsingular square M.

    M has shape (..., N, N). The polar factor fixes the off-diagonal block;
    at an exact zero mode a ground-state sector must be specified separately.
    """
    u, _, vh = jnp.linalg.svd(M, full_matrices=False)
    cross = -(u @ vh)
    zero = jnp.zeros_like(cross)
    return jnp.block([[zero, cross], [-cross.mT, zero]])


def mode_entropy(E_f: Array) -> Array:
    """Entropy in nats per independent mode, for finite dimensionless Ω_f energies."""
    return nn.softplus(-E_f) + E_f * nn.sigmoid(-E_f)
