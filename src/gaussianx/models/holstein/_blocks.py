"""Spectral functions of real symmetric blocks, shared by the Holstein charts."""

import jax.numpy as jnp

from ...gaussian import bosons
from ...geometry.tangent import _eigh_fast as _eigh
from ...geometry.tangent import symmetric_function as _function


def _symmetric(A):
    return (A + A.mT) / 2


def _occupation(e, beta, T):
    """Centered Fermi function tanh(βe/2) of a BdG level, a sign at T = 0."""
    return jnp.where(T == 0, jnp.sign(e), jnp.tanh(beta * e / 2))


def _modes(k, omega, beta, T):
    """Mode scales √(k/ω), thermal variances and βΩ from the eigenvalues of K_p."""
    scale = jnp.sqrt(k / omega)
    D_b = beta * omega * scale
    return scale, jnp.where(T == 0, 1.0, bosons.thermal_variance(D_b)), D_b


def _variances(k, beta, omega, T):
    """Position and momentum variances of a mode, as functions of K_p."""
    scale, nu, _ = _modes(k, omega, beta, T)
    return nu * scale, nu / scale


__all__ = ["_eigh", "_function", "_modes", "_occupation", "_symmetric", "_variances"]
