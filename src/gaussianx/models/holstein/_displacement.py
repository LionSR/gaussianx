"""Supported Lang–Firsov field updates for uniform and site-resolved equations."""

import jax.numpy as jnp

from ...geometry.tangent import symmetric_function


def _displacement_step(gradient, metric, omega):
    """Right preconditioner on the supported density directions of ωD + L.

    Computes an iteration step (at frozen hopping and P≈I) that leaves
    number-null components unchanged; stationarity must be checked against
    the unprojected gradient. Works on dense real or batched Bloch blocks.
    """
    return -gradient @ symmetric_function(_supported_inverse, metric, omega)[1]


def _supported_inverse(d, omega):
    support = d > jnp.finfo(d.dtype).eps ** 0.75 * omega
    return 0.5 / jnp.where(support, d, jnp.inf)


def _stationary_displacement(model, D, P, L):
    """Solve (ω_b D + P L) λ = g D with the uniform mode fixed analytically."""
    # L_0 = 0 by translation symmetry. Set the q=0 equation to ω_b λ_0 = g
    # even if D_0 vanishes. No regularization on other modes.
    origin = (0,) * D.ndim
    D = D.at[origin].set(1.0)
    L = L.at[origin].set(0.0)
    return model.g * D / (model.omega_b * D + P * L)
