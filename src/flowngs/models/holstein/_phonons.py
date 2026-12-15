"""Thermal phonon modes shared by the dense and Bloch Holstein charts."""

import jax.numpy as jnp

from ...gaussian import bosons


def _modes(K_p, omega, beta, T):
    """Eigenvectors of K_p, mode scales √(k/ω), thermal variances and βΩ."""
    k, O = jnp.linalg.eigh(K_p)
    scale = jnp.sqrt(k / omega)
    D_b = beta * omega * scale
    return O, scale, jnp.where(T == 0, 1.0, bosons.thermal_variance(D_b)), D_b


def _spectral(O, values):
    return (O * values[..., None, :]) @ O.mT
