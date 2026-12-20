r"""Retractions of a skew-symmetric fiducial covariance onto the pure and mixed Gaussian sets."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from ...geometry.tangent import symmetric_function


def _polar_retract_pure_cm(M: Array) -> Array:
    r"""Degeneracy-safe Daleckii–Krein polar projection of skew-symmetric $M$ onto $M^{\mathsf{T}} = -M, M^2 = -I$."""
    S = 0.5 * (M - M.mT)
    # P = -S^2 = S^T S is symmetric positive definite for nonsingular skew S.
    P = -S @ S
    P = 0.5 * (P + P.mT)
    eps = jnp.asarray(1e-30, dtype=S.dtype)
    P_safe = P + eps * jnp.eye(S.shape[-1], dtype=S.dtype)
    inv_sqrt_P = symmetric_function(jax.lax.rsqrt, P_safe)[1]
    M_pure = S @ inv_sqrt_P
    return 0.5 * (M_pure - M_pure.mT)


def _ball_retract_mixed_cm(M: Array) -> Array:
    r"""Idempotent projection of skew-symmetric $M$ onto the physical mixed Gaussian ball $M M^{\mathsf{T}} \le I$."""
    S = 0.5 * (M - M.mT)
    P = -S @ S
    P = 0.5 * (P + P.mT)
    # The squared singular values of a real skew matrix occur in pairs.
    # Differentiate the spectral function without differentiating eigenvectors.
    def weight(x):
        # At a unit pair use the derivative from the interior. Roundoff in
        # the eigensolver must not set the inward derivative to zero.
        w = jax.lax.rsqrt(jnp.maximum(x, 1.0)) - 1
        near = x <= 1 + 8 * S.shape[-1] * jnp.finfo(x.dtype).eps
        return jnp.where(near, jax.lax.stop_gradient(w), w)

    # Apply only the correction so that interior points are unchanged to the bit.
    M_mix = S + S @ symmetric_function(weight, P)[1]
    return 0.5 * (M_mix - M_mix.mT)
