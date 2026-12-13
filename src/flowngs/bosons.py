"""Boson quadratures with [x,p] = 2i and unit vacuum variance."""

import jax.numpy as jnp
from jax import Array


def thermal_variance(D_b: Array) -> Array:
    """Normal-mode variances coth(D_b/2) for positive Ω_b energies (SM8)."""
    return 1 / jnp.tanh(D_b / 2)


def momentum_dressing(Gamma_b_p: Array, w: Array) -> Array:
    """⟨exp(−i pᵀw)⟩ for a Gaussian with zero mean momentum (SM36).

    The final axis of w runs over modes. Use column differences of λ for
    hopping and column sums for pairing. Leading batch axes broadcast.
    """
    return jnp.exp(-0.5 * jnp.einsum("...i,...ij,...j->...", w, Gamma_b_p, w))
