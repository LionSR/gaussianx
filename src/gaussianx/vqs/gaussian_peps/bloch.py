r"""Momentum-space kernels of a GfPEPS.

Holds the momenta of a ring or torus, the covariance of the virtual bonds, the regularized Schur
complement, the maps of Dirac and BdG Bloch Hamiltonians to the Majorana basis, and the energy,
entropy and Chern number of a Bloch covariance $G(\mathbf{k})$.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
import numpy as np

from ...gaussian import fermions
from ...geometry.phase import plaquette_chern_number


def boundary_signs(bc: str | tuple[str, ...], dim: int) -> np.ndarray:
    """Sign of a hop across the boundary: 1 for `"PBC"`, -1 for `"APBC"`, given once or for each of `dim` directions."""
    names = (bc,) * dim if isinstance(bc, str) else tuple(bc)
    if len(names) != dim or not set(names) <= {"PBC", "APBC"}:
        raise ValueError(f"Expected 'PBC' or 'APBC' for each of {dim} directions, got {bc!r}.")
    return np.array([1 if name == "PBC" else -1 for name in names])


def bloch_momenta(*lengths: int, bc: str | tuple[str, ...] = "PBC") -> tuple[Array, ...]:
    r"""Momenta of a ring or torus, one array of shape `lengths` per direction.

    They are $2\pi n / L$ in a periodic direction (`"PBC"`) and $2\pi (n + 1/2) / L$ in an antiperiodic one
    (`"APBC"`). `bc` is one name or one per direction.
    """
    shifts = (1 - boundary_signs(bc, len(lengths))) / 4
    axes = [2.0 * jnp.pi * (jnp.arange(length) + shift) / length for length, shift in zip(lengths, shifts)]
    return tuple(jnp.meshgrid(*axes, indexing="ij"))


def virtual_links(dim: int, chi: int) -> np.ndarray:
    r"""Pairing of leg $L$ ($U$) of a site with leg $R$ ($D$) of its neighbor in direction $x$ ($y$).

    Returns one matrix of size $2 d \chi$ in $(L, R, U, D)$ order per direction.
    """
    leg = np.kron([[0.0, 1.0], [0.0, 0.0]], np.eye(chi))
    return np.stack([np.kron(np.diag(np.arange(dim) == axis), leg) for axis in range(dim)])


def virtual_bond_covariance_k(*momenta: Array | float, chi: int = 1) -> Array:
    r"""Momentum-space maximally entangled virtual bond covariance $G_{\mathrm{in}}(\mathbf{k})$ (`1308.0316` Eq. 1).

    In two dimensions, with bond multiplicity $\chi$ and $(L, R, U, D)$ ordering,

    $$
    G_{\mathrm{in}}(k_x, k_y) =
    \begin{pmatrix} 0 & e^{i k_x} I_\chi \\ -e^{-i k_x} I_\chi & 0 \end{pmatrix}
    \oplus
    \begin{pmatrix} 0 & e^{i k_y} I_\chi \\ -e^{-i k_y} I_\chi & 0 \end{pmatrix}.
    $$

    One momentum gives the first block alone, with shape `(..., 2*chi, 2*chi)`.
    """
    total = 0.0
    for k, link in zip(momenta, virtual_links(len(momenta), chi)):
        phase = jnp.exp(1j * jnp.asarray(k))[..., None, None]
        link = link.astype(phase.dtype)
        total = total + phase * link - phase.conj() * link.T
    return total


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
    r"""Convert a number-conserving $f \times f$ Bloch Hamiltonian $h(\mathbf{k})$ to its Majorana-basis matrix.

    For $H = \sum_{\mathbf{k}} a_{\mathbf{k}}^\dagger h(\mathbf{k}) a_{\mathbf{k}}$ with
    $a_{\mathbf{k}, j} = \frac{1}{2}(d_{\mathbf{k}, 2j-1} - i d_{\mathbf{k}, 2j})$, returns
    $M(\mathbf{k}) = \frac{1}{4} U^\dagger h(\mathbf{k}) U$, whose energy is :func:`bloch_energy`.
    """
    U = jnp.kron(jnp.eye(h_k.shape[-1]), jnp.array([[1.0, -1.0j]]))
    return 0.25 * U.conj().T @ h_k @ U


def bdg_to_majorana_hamiltonian_k(H_bdg_k: Array) -> Array:
    r"""Convert a $2f \times 2f$ BdG Bloch Hamiltonian $H_{\mathrm{BdG}}(\mathbf{k})$ to its Majorana-basis matrix.

    For $H = \frac{1}{2}\sum_{\mathbf{k}} \Psi_{\mathbf{k}}^\dagger H_{\mathrm{BdG}}(\mathbf{k}) \Psi_{\mathbf{k}}$
    with $\Psi_{\mathbf{k}} = (a_{\mathbf{k}}, a_{-\mathbf{k}}^\dagger)^{\mathsf{T}}$, returns
    $M(\mathbf{k}) = \frac{1}{8} W^\dagger H_{\mathrm{BdG}}(\mathbf{k}) W$, whose energy is :func:`bloch_energy`.
    """
    U = jnp.kron(jnp.eye(H_bdg_k.shape[-1] // 2), jnp.array([[1.0, -1.0j]]))
    W = jnp.concatenate([U, U.conj()])
    return 0.125 * W.conj().T @ H_bdg_k @ W


def bloch_energy(h_maj_k: Array, G_k: Array) -> Array:
    r"""Energy per site of a Majorana-basis Bloch Hamiltonian $M(\mathbf{k})$ in a state of covariance $G(\mathbf{k})$,

    $$
    \frac{\langle H \rangle}{N_{\mathrm{sites}}}
    = \frac{1}{N_{\mathrm{sites}}} \sum_{\mathbf{k}}
      \mathrm{Re}\left[\mathrm{tr}\,M(\mathbf{k}) + i\,\mathrm{tr}\left(M(\mathbf{k})\,G(\mathbf{k})\right)\right].
    $$
    """
    constant = jnp.trace(h_maj_k, axis1=-2, axis2=-1)
    return jnp.mean(jnp.real(constant + 1.0j * jnp.einsum("...ij,...ji->...", h_maj_k, G_k)))


def bloch_entropy(G_k: Array) -> Array:
    r"""Von Neumann entropy per site, in nats, from $G(\mathbf{k})$ on a grid closed under inversion."""
    return jnp.mean(fermions.entropy(0.5 * (jnp.eye(G_k.shape[-1]) - 1.0j * G_k)))


def fhs_chern_number(G_grid: Array, *, particle_conserving: bool = False, thermal: bool = False) -> Array:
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
    thermal : bool, optional
        If `True`, weight the Berry curvature of a mixed state by the mean
        $\nu(\mathbf{k}) = -\frac{1}{f}\sum_{n=1}^{f} \lambda_n(\mathbf{k}) \in [0, 1]$ of its lower $f$
        eigenvalues, which gives the Hall conductivity $-\sigma_{xy} / (2\pi)$ (`1308.0316` SM Eq. 27).
    """
    bands, vecs = jnp.linalg.eigh(-1.0j * G_grid)
    f = bands.shape[-1] // 2
    chern = plaquette_chern_number(vecs[..., :f], -jnp.mean(bands[..., :f], axis=-1) if thermal else None)
    return 0.5 * chern if particle_conserving else chern
