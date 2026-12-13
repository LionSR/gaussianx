"""Signed overlaps ⟨bra|ket⟩ in two pure fermionic Gaussian phase charts.

A covariance fixes a ray, not its phase. No phase is inferred from Γ_f or Γ_m.
For additional ket phases θ₁, θ₂ multiply the result by exp(i(θ₂ − θ₁)).
Leading batch axes broadcast. As with JAX det, derivatives at singular
cross matrices are not guaranteed.
"""

import jax.numpy as jnp
from jax import Array


def slater_overlap(X: Array, Y: Array) -> Array:
    """Return ⟨X|Y⟩ for ordered orbital columns, shape (..., modes, occupied).

    |X⟩ = d₁† … dₙ† |0⟩ with dⱼ† = Σᵢ Xᵢⱼ cᵢ†. Different particle counts
    give zero. Orthonormal columns give normalized states; no rephasing or
    normalization is applied. Replacing Y by YU multiplies ⟨X|Y⟩ by det U.
    """
    if X.shape[-2] != Y.shape[-2]:
        raise ValueError("Slater frames must use the same mode space")
    if X.shape[-1] != Y.shape[-1]:
        batch = jnp.broadcast_shapes(X.shape[:-2], Y.shape[:-2])
        return jnp.zeros(batch, dtype=jnp.result_type(X, Y))
    return jnp.linalg.det(X.conj().mT @ Y)


def _pair_frame(F: Array) -> Array:
    # Normalize the columns of [F; I] by QR, retaining the phase of det R
    # so the identity minor (vacuum amplitude) stays positive.
    n = F.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n, dtype=F.dtype), (*F.shape[:-2], n, n))
    Q, R = jnp.linalg.qr(jnp.concatenate((F, eye), axis=-2))
    d = jnp.linalg.diagonal(R)
    return Q * (d / jnp.abs(d))[..., None, :]


def bipartite_thouless_overlap(F: Array, G: Array) -> Array:
    """Return ⟨F|G⟩ for normalized pair states with positive vacuum amplitude.

    |F⟩ ∝ exp(Σᵢⱼ Fᵢⱼ c†↓ᵢ c†↑ⱼ)|0⟩. Pass the finite cross block F of shape
    (..., N_down, N_up), not a full skew matrix. Both states must pair
    across the same two disjoint blocks.

    By Cauchy–Binet the unnormalized overlap is det(I + F†G): the signs of
    reordering paired creators cancel between matching minors. This is the
    Slater overlap of [F; I] and [G; I] before column orthonormalization.
    """
    if F.shape[-2:] != G.shape[-2:]:
        raise ValueError("Thouless pair blocks must have matching mode dimensions")
    return slater_overlap(_pair_frame(F), _pair_frame(G))
