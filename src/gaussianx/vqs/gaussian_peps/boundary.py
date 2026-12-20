r"""Cylinder boundary algebra of a GfPEPS (`1405.0447`).

Holds the single-column boundary covariance, the concatenation of two columns,
the symmetrized boundary covariance, and the boundary Hamiltonian spectrum.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from .bloch import _regularized_schur


def boundary_column_cm(D: Array, ky: Array | float, *, reg: float = 1e-12) -> Array:
    r"""Single-column virtual boundary covariance $\hat D_1(k_y)$ (`1405.0447` Eq. 37).

    For the virtual block $D = \bigl(\begin{smallmatrix} H & K \\ -K^{\mathsf{T}} & V \end{smallmatrix}\bigr)$
    in $(L, R, U, D)$ ordering with $\chi$ Majorana modes per bond, evaluates
    $\hat D_1(k_y) = H + K (V + \hat\omega(k_y)^{-1})^{-1} K^{\mathsf{T}}$ with
    $\hat\omega(k_y)^{-1} = -\hat\omega(k_y)$.
    """
    D_arr = jnp.asarray(D)
    ky_arr = jnp.asarray(ky)
    cdtype = jnp.promote_types(jnp.result_type(D_arr, ky_arr), jnp.complex64)
    chi = D_arr.shape[-1] // 4
    H = D_arr[: 2 * chi, : 2 * chi].astype(cdtype)
    K = D_arr[: 2 * chi, 2 * chi :].astype(cdtype)
    V = D_arr[2 * chi :, 2 * chi :].astype(cdtype)

    ey = jnp.exp(1.0j * ky_arr.astype(cdtype))
    batch_shape = ky_arr.shape
    I_c = jnp.eye(chi, dtype=cdtype)
    Z0 = jnp.zeros(batch_shape + (chi, chi), dtype=cdtype)
    w_inv = jnp.concatenate(
        [
            jnp.concatenate([Z0, -ey[..., None, None] * I_c], axis=-1),
            jnp.concatenate([ey.conj()[..., None, None] * I_c, Z0], axis=-1),
        ],
        axis=-2,
    )
    return _regularized_schur(H, K, V + w_inv, reg)


def concat_boundary_columns(D_a: Array, D_b: Array, *, reg: float = 1e-12) -> Array:
    r"""Concatenate two virtual cylinder blocks $\hat D_a$ and $\hat D_b$ (`1405.0447` Eq. 39)."""
    chi = D_a.shape[-1] // 2
    batch_shape = D_a.shape[:-2]
    cdtype = jnp.result_type(D_a, D_b)
    Ra = D_a[..., :chi, :chi]
    Sa = D_a[..., :chi, chi:]
    Ta = D_a[..., chi:, chi:]
    Rb = D_b[..., :chi, :chi]
    Sb = D_b[..., :chi, chi:]
    Tb = D_b[..., chi:, chi:]

    I_c = jnp.broadcast_to(jnp.eye(chi, dtype=cdtype), batch_shape + (chi, chi))
    Z0 = jnp.zeros(batch_shape + (chi, chi), dtype=cdtype)
    M_mid = jnp.concatenate(
        [
            jnp.concatenate([Ta, I_c], axis=-1),
            jnp.concatenate([-I_c, Rb], axis=-1),
        ],
        axis=-2,
    )
    left = jnp.concatenate(
        [
            jnp.concatenate([-Sa, Z0], axis=-1),
            jnp.concatenate([Z0, Sb.conj().mT], axis=-1),
        ],
        axis=-2,
    )
    base = jnp.concatenate(
        [
            jnp.concatenate([Ra, Z0], axis=-1),
            jnp.concatenate([Z0, Tb], axis=-1),
        ],
        axis=-2,
    )
    return _regularized_schur(base, left, M_mid, reg)


def symmetrized_boundary_cm(D_N: Array, *, reg: float = 1e-12) -> Array:
    r"""Compute the symmetrized boundary covariance $\hat\Sigma_N$ from $\hat D_N$ (`1405.0447` Eq. 35).

    Uses $(G + \bar G^{-1})^{-1} = \bar G (G \bar G + I)^{-1}$ so $\bar G$ never needs
    to be inverted even at singular/decoupled momenta.
    """
    chi = D_N.shape[-1] // 2
    batch_shape = D_N.shape[:-2]
    cdtype = D_N.dtype
    I_c = jnp.eye(chi, dtype=cdtype)
    Z0 = jnp.zeros((chi, chi), dtype=cdtype)
    P = jnp.concatenate(
        [jnp.concatenate([Z0, I_c], axis=-1), jnp.concatenate([I_c, Z0], axis=-1)],
        axis=-2,
    )
    G = 0.5 * (D_N - D_N.conj().mT)
    Gb = jnp.einsum("ij,...jk,kl->...il", P, G, P)

    # I + G^2 = I - (i G)^2 >= 0 on physical CMs; clamp roundoff undershoots cleanly.
    H_G = 1.0j * G
    H_G = 0.5 * (H_G + H_G.conj().mT)
    evals, evecs = jnp.linalg.eigh(H_G)
    sq_vals = jnp.sqrt(jnp.maximum(0.0, 1.0 - evals * evals))
    sq = (evecs * sq_vals[..., None, :]) @ evecs.conj().mT

    I_2c = jnp.broadcast_to(jnp.eye(2 * chi, dtype=cdtype), batch_shape + (2 * chi, 2 * chi))
    A_sys = G @ Gb + I_2c
    if reg > 0.0:
        eps_sq = jnp.asarray(reg * reg, dtype=G.real.dtype)
        Ah = A_sys.conj().mT
        mid = Gb @ jnp.linalg.solve(Ah @ A_sys + eps_sq * I_2c, Ah @ sq)
    else:
        mid = Gb @ jnp.linalg.solve(A_sys, sq)
    Sig = -G + sq @ mid
    return 0.5 * (Sig - Sig.conj().mT)


def boundary_hamiltonian_spectrum(Sigma_block: Array, *, clip: float = 1.0 - 1e-12) -> Array:
    r"""Single-particle entanglement/boundary Hamiltonian spectrum $\mathrm{spec}(-i \hat H^{\mathrm{b}})$ (`1405.0447` Eq. A18).

    For an anti-Hermitian boundary covariance block $\hat\Sigma$, returns the real
    eigenvalues of $-i \hat H^{\mathrm{b}} = -2i \arctan(\hat\Sigma) = \ln((I - i\hat\Sigma)(I + i\hat\Sigma)^{-1})$.
    """
    H_sig = -1.0j * Sigma_block
    H_sig = 0.5 * (H_sig + H_sig.conj().mT)
    ev = jnp.linalg.eigvalsh(H_sig)
    ev_c = jnp.clip(ev, -clip, clip)
    return jnp.log((1.0 + ev_c) / (1.0 - ev_c))
