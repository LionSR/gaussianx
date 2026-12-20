r"""Momentum-space kernels of a GfPEPS.

Holds the virtual-bond covariance at a Bloch momentum, the regularized Schur
complement, the maps of Dirac and BdG Bloch Hamiltonians to the Majorana basis,
and the Fukui–Hatsugai–Suzuki Chern number of a Bloch covariance grid.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ...geometry.phase import plaquette_chern_number


def virtual_bond_covariance_k(
    kx: Array | float,
    ky: Array | float | None = None,
    *,
    chi: int = 1,
    dim: int = 2,
) -> Array:
    r"""Momentum-space maximally entangled virtual bond covariance $G_{\mathrm{in}}(\mathbf{k})$ (`1308.0316` Eq. 1).

    For `dim == 2` and bond multiplicity $\chi$, returns shape `(..., 4*chi, 4*chi)` in
    $(L, R, U, D)$ ordering:

    $$
    G_{\mathrm{in}}(k_x, k_y) =
    \begin{pmatrix} 0 & e^{i k_x} I_\chi \\ -e^{-i k_x} I_\chi & 0 \end{pmatrix}
    \oplus
    \begin{pmatrix} 0 & e^{i k_y} I_\chi \\ -e^{-i k_y} I_\chi & 0 \end{pmatrix}.
    $$

    For `dim == 1`, returns shape `(..., 2*chi, 2*chi)` in $(L, R)$ ordering.
    """
    kx_arr = jnp.asarray(kx)
    cdtype = jnp.promote_types(kx_arr.dtype, jnp.complex64)
    if dim == 1:
        batch_shape = kx_arr.shape
        ex = jnp.exp(1j * kx_arr.astype(cdtype))
        I_c = jnp.eye(chi, dtype=cdtype)
        Z0 = jnp.zeros(batch_shape + (chi, chi), dtype=cdtype)
        top = jnp.concatenate([Z0, ex[..., None, None] * I_c], axis=-1)
        bot = jnp.concatenate([-ex.conj()[..., None, None] * I_c, Z0], axis=-1)
        return jnp.concatenate([top, bot], axis=-2)

    if dim != 2:
        raise ValueError(f"dim must be 1 or 2, got {dim}.")
    if ky is None:
        raise ValueError("ky is required when dim == 2.")
    kx_b, ky_b = jnp.broadcast_arrays(kx_arr, jnp.asarray(ky))
    cdtype = jnp.promote_types(jnp.result_type(kx_b, ky_b), jnp.complex64)
    batch_shape = kx_b.shape
    ex = jnp.exp(1j * kx_b.astype(cdtype))
    ey = jnp.exp(1j * ky_b.astype(cdtype))
    I_c = jnp.eye(chi, dtype=cdtype)
    Z0 = jnp.zeros(batch_shape + (chi, chi), dtype=cdtype)
    r0 = jnp.concatenate([Z0, ex[..., None, None] * I_c, Z0, Z0], axis=-1)
    r1 = jnp.concatenate([-ex.conj()[..., None, None] * I_c, Z0, Z0, Z0], axis=-1)
    r2 = jnp.concatenate([Z0, Z0, Z0, ey[..., None, None] * I_c], axis=-1)
    r3 = jnp.concatenate([Z0, Z0, -ey.conj()[..., None, None] * I_c, Z0], axis=-1)
    return jnp.concatenate([r0, r1, r2, r3], axis=-2)


def _regularized_schur(A: Array, B: Array, Z: Array, reg: float) -> Array:
    r"""Evaluate the regularized Schur complement for $Z^\dagger=-Z$.

    The anti-Hermitian part of $(Z+\epsilon I)^{-1}$ is precisely
    $(Z^\dagger Z+\epsilon^2 I)^{-1}Z^\dagger$. Taking this part after
    contraction with $B$ and $B^\dagger$ avoids squaring the condition
    number when a virtual bond is close to a pole.
    """
    shifted = Z + reg * jnp.eye(Z.shape[-1], dtype=Z.dtype)
    rhs = jnp.broadcast_to(B.conj().mT, Z.shape[:-1] + (B.shape[-2],))
    out = A + B @ jnp.linalg.solve(shifted, rhs)
    return 0.5 * (out - out.conj().mT)


def dirac_to_majorana_hamiltonian_k(h_k: Array) -> Array:
    r"""Convert a number-conserving Bloch Hamiltonian $h(\mathbf{k}) \in \mathbb{C}^{f\times f}$ to its Majorana-basis matrix $M(\mathbf{k}) \in \mathbb{C}^{2f\times 2f}$.

    For $H = \sum_{\mathbf{k}} a_{\mathbf{k}}^\dagger h(\mathbf{k}) a_{\mathbf{k}}$ with
    $a_{\mathbf{k}, j} = \frac{1}{2}(d_{\mathbf{k}, 2j-1} - i d_{\mathbf{k}, 2j})$, returns
    $M(\mathbf{k}) = \frac{1}{4} U^\dagger h(\mathbf{k}) U$ so that

    $$
    \frac{\langle H \rangle}{N_{\mathrm{sites}}}
    = \frac{1}{N_{\mathrm{sites}}} \sum_{\mathbf{k}}
      \mathrm{Re}\!\left[\mathrm{tr}\,M(\mathbf{k}) + i\,\mathrm{tr}\!\left(M(\mathbf{k})\,G_{\mathrm{out}}(\mathbf{k})\right)\right].
    $$
    """
    h_arr = jnp.asarray(h_k)
    cdtype = jnp.promote_types(h_arr.dtype, jnp.complex64)
    h_c = h_arr.astype(cdtype)
    f = h_c.shape[-1]
    U = jnp.kron(jnp.eye(f, dtype=cdtype), jnp.array([[1.0, -1.0j]], dtype=cdtype))
    return 0.25 * jnp.einsum("ai,...ab,bj->...ij", U.conj(), h_c, U)


def bdg_to_majorana_hamiltonian_k(H_bdg_k: Array) -> Array:
    r"""Convert a general BdG Bloch Hamiltonian $H_{\mathrm{BdG}}(\mathbf{k}) \in \mathbb{C}^{2f\times 2f}$ to its Majorana-basis matrix $M(\mathbf{k})$.

    For $H = \frac{1}{2}\sum_{\mathbf{k}} \Psi_{\mathbf{k}}^\dagger H_{\mathrm{BdG}}(\mathbf{k}) \Psi_{\mathbf{k}}$
    with $\Psi_{\mathbf{k}} = (a_{\mathbf{k}}, a_{-\mathbf{k}}^\dagger)^{\mathsf{T}}$, returns
    $M(\mathbf{k}) = \frac{1}{8} W^\dagger H_{\mathrm{BdG}}(\mathbf{k}) W$ so that
    $\langle H \rangle / N_{\mathrm{sites}} = \frac{1}{N}\sum_{\mathbf{k}} \mathrm{Re}[\mathrm{tr}\,M(\mathbf{k}) + i\,\mathrm{tr}(M(\mathbf{k}) G_{\mathrm{out}}(\mathbf{k}))]$.
    """
    H_arr = jnp.asarray(H_bdg_k)
    cdtype = jnp.promote_types(H_arr.dtype, jnp.complex64)
    H_c = H_arr.astype(cdtype)
    n2 = H_c.shape[-1]
    if n2 % 2 != 0:
        raise ValueError(f"BdG Hamiltonian dimension must be even, got {n2}.")
    f = n2 // 2
    U = jnp.kron(jnp.eye(f, dtype=cdtype), jnp.array([[1.0, -1.0j]], dtype=cdtype))
    W = jnp.concatenate([U, U.conj()], axis=0)
    return 0.125 * jnp.einsum("ai,...ab,bj->...ij", W.conj(), H_c, W)


def fhs_chern_number(G_grid: Array, *, particle_conserving: bool = False) -> Array:
    r"""Fukui–Hatsugai–Suzuki gauge-invariant plaquette Chern number on a 2D Bloch covariance grid.

    Computes the Chern number of the occupied subspace of the Hermitian flat-band
    parent operator $H_{\mathrm{fb}}(\mathbf{k}) = -i G_{\mathrm{out}}(\mathbf{k})$
    (projector $P(\mathbf{k}) = \frac{1}{2}(I + i G_{\mathrm{out}}(\mathbf{k}))$)
    using the exact sign convention of `1308.0316` Eq. (13) and `1405.0447` Eq. (24):
    $C = -\frac{1}{2\pi}\sum_{\Box} \arg(L_1 L_2 L_3 L_4)$.

    Parameters
    ----------
    G_grid : Array
        Bloch Majorana covariance grid of shape `(nkx, nky, 2*f, 2*f)`.
    particle_conserving : bool, optional
        If `True`, divide the Majorana BdG Chern number by 2 to return the fermionic
        Chern insulator invariant (since a particle-number-conserving state consists
        of two identical Majorana copies with equal chirality).
    """
    H_k = -1.0j * jnp.asarray(G_grid)
    H_k = 0.5 * (H_k + H_k.conj().mT)
    _, vecs = jnp.linalg.eigh(H_k)
    chern = plaquette_chern_number(vecs[..., :, : H_k.shape[-1] // 2])
    return 0.5 * chern if particle_conserving else chern
