"""Supported Lang–Firsov field updates for uniform and site-resolved equations."""

import jax.numpy as jnp

from ._phonons import _eigh


def _displacement_step(gradient, metric, omega):
    """Right preconditioner on the supported density directions of ωD + L.

    This is only an iteration step (frozen hopping, P≈I). Number-null
    components do not move. The unprojected gradient, not this step,
    determines stationarity. Works on dense real or batched Bloch blocks.
    """
    d, U = _eigh(metric)
    support = d > jnp.finfo(d.dtype).eps ** 0.75 * omega
    inv = 0.5 / jnp.where(support, d, jnp.inf)
    return -((gradient @ U) * inv[..., None, :]) @ U.mT


def _stationary_displacement(model, D, P, L):
    """Solve (ω_b D + P L) λ = g D with the uniform mode fixed analytically."""
    # L_0 = 0 by translation symmetry. Set the q=0 equation to ω_b λ_0 = g
    # even if D_0 vanishes. No regularization on other modes.
    origin = (0,) * D.ndim
    D = D.at[origin].set(1.0)
    L = L.at[origin].set(0.0)
    return model.g * D / (model.omega_b * D + P * L)
