r"""Ground states of impurity models as superpositions of few Gaussian states (Bravyi and Gosset, `arXiv:1609.00735`).

The ground state of a few interacting modes coupled to free fermions excites only few modes of
this bath, and is close to a superposition of few Gaussian states. This module provides

- `zolotarev_sqrt`, the rational approximation of the square root in the proof, with its error bound,
  and the earlier approximation `newman_sqrt`,
- the Majorana chain with a two-mode impurity of Sec. 5.4 and its free ground state, the first
  branch of a `GaussianSum`,
- an Anderson chain, and the ground-state energy of an impurity model with few orbitals of the bath.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import block_diag
from jax.typing import ArrayLike

from .. import fock, operator, vqs
from ..lattice import open_chain_hopping
from ..observable.non_gaussianity import BathNaturalOrbitals


def zolotarev_sqrt(x: ArrayLike, omega: float, degree: int, *, m: float | None = None) -> np.ndarray:
    r"""Zolotarev's approximation of $\sqrt{x}$ on $[\omega, 1]$ by $x$ times a ratio of polynomials of degree $d$.

    $$
    \sqrt{x} \approx M x \prod_{j=1}^{d} \frac{x + \lambda_{2j}}{x + \lambda_{2j-1}}, \qquad
    \lambda_j = \omega\, \frac{\mathrm{sn}^2(u_j | m)}{\mathrm{cn}^2(u_j | m)}, \qquad
    u_j = \frac{j K(m)}{2d + 1}.
    $$

    With the elliptic parameter $m = 1 - \omega$, the default, this is the optimal approximation
    (`arXiv:1609.00735`, Eqs. (67) and (68)). The factor $M$ gives the relative errors at $x = \omega$
    and $x = 1$ the same magnitude.
    """
    from scipy.special import ellipj, ellipk

    m = 1.0 - omega if m is None else m
    sn, cn, _, _ = ellipj(np.arange(1, 2 * degree + 1) * ellipk(m) / (2 * degree + 1), m)
    roots = omega * (sn / cn) ** 2

    def ratio(x: ArrayLike) -> np.ndarray:
        x = np.asarray(x)
        return x * np.prod((x[..., None] + roots[1::2]) / (x[..., None] + roots[::2]), axis=-1)

    return 2.0 * ratio(x) / (ratio(1.0) + ratio(omega) / math.sqrt(omega))


def zolotarev_error_bound(omega: ArrayLike, degree: int) -> np.ndarray:
    r"""Bound $2 \exp[-d \pi^2 / \ln(256 / \omega)]$ on the relative error of `zolotarev_sqrt` (`arXiv:1609.00735`, proof of Lemma 2).

    The error itself is close to $4 \exp[-(2d + 1) \pi^2 / \ln(16 / \omega)]$ for small $\omega$.
    """
    return 2.0 * np.exp(-degree * math.pi**2 / np.log(256.0 / np.asarray(omega)))


def newman_sqrt(x: ArrayLike, degree: int) -> np.ndarray:
    r"""Newman's approximation of $\sqrt{x}$ on $[0, 1]$ by a ratio of polynomials of degree $d$.

    $$
    \sqrt{x} \approx y\, \frac{p(y) - p(-y)}{p(y) + p(-y)}, \qquad y = \sqrt{x}, \qquad
    p(y) = \prod_{k=1}^{n-1} (y + e^{-k/\sqrt{n}}), \qquad n = 2d + 1.
    $$

    Its absolute error is below $3 e^{-\sqrt{n}}$ and thus decreases more slowly with the degree than
    that of `zolotarev_sqrt`, which holds for $x \ge \omega$ only.
    """
    n = 2 * degree + 1
    y = np.sqrt(x)
    nodes = np.exp(-np.arange(1, n) / math.sqrt(n))
    plus, minus = np.prod(y[..., None] + nodes, axis=-1), np.prod(nodes - y[..., None], axis=-1)
    return y * (plus - minus) / (plus + minus)


def _majorana_chain(n_modes: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Hopping $h$ and pairing $D$ of the ring $H_0 = i \sum_j c_j c_{j+1}$ in terms of $a_r$ and $a_r^\dagger$."""
    if n_modes < 2:
        raise ValueError(f"The chain needs at least two modes, got {n_modes}.")
    right = np.roll(np.eye(n_modes), 1, axis=1)  # from r to r + 1
    return 2.0 * np.eye(n_modes) - right - right.T, right.T - right


def critical_majorana_impurity_hamiltonian(n_modes: int, U: float) -> operator.OperatorSum:
    r"""Critical ring of $2n$ Majorana modes with an interacting pair of fermionic modes (`arXiv:1609.00735`, Sec. 5.4).

    $$
    H = i \sum_{j=1}^{2n} c_j c_{j+1} + U a_0^\dagger a_0 a_1^\dagger a_1, \qquad
    c_{2r+1} = a_r + a_r^\dagger, \qquad c_{2r+2} = -i (a_r - a_r^\dagger), \qquad c_{2n+1} = c_1.
    $$
    """
    h, D = _majorana_chain(n_modes)
    W = np.zeros_like(h)
    W[0, 1] = W[1, 0] = U
    return (
        operator.fermion_quadratic_word(jnp.asarray(h))
        + operator.fermion_quadratic_word(jnp.asarray(D), kind="fermion_pairing")
        + operator.fermion_density_density_word(jnp.asarray(W))
        - float(n_modes)
    )


def critical_majorana_free_hfb_ket(n_modes: int) -> vqs.HFBKet:
    r"""Ground state of even parity of `critical_majorana_impurity_hamiltonian` at $U = 0$."""
    h, D = _majorana_chain(n_modes)
    # The ring has a mode of zero energy. The shift leaves it empty, which gives the state of even parity.
    # NumPy keeps the shift, which JAX would round away in single precision.
    h = h + 1e-12 * np.eye(n_modes)
    _, W = np.linalg.eigh(np.block([[h, D], [D.T, -h]]))
    U, V = np.split(W[:, n_modes:], 2)
    return vqs.HFBKet(U=jnp.asarray(U), V=jnp.asarray(V)).retract()


def siam_chain_hamiltonian(
    n_sites: int, U: float, *, V: float, t: float = 1.0
) -> tuple[Array, Array, operator.OperatorSum]:
    r"""Anderson impurity with particle–hole symmetry at the end of an open chain, all spin-down modes first.

    Site 0 has the energy $-U/2$ and the repulsion $U n_{0\downarrow} n_{0\uparrow}$. The hopping is
    $-V$ on the first bond and $-t$ on the others.

    Returns
    -------
    h, W : Array
        Real symmetric matrices of shape `(2 * n_sites, 2 * n_sites)`.
    H : OperatorSum
        $\sum_{ij} h_{ij} c_i^\dagger c_j + \frac{1}{2} \sum_{ij} W_{ij} n_i n_j$.
    """
    h = open_chain_hopping(n_sites, t).at[0, 0].set(-0.5 * U)
    h = h.at[0, 1].set(-V).at[1, 0].set(-V)
    h = block_diag(h, h)
    W = jnp.zeros_like(h).at[0, n_sites].set(U).at[n_sites, 0].set(U)
    return h, W, operator.fermion_quadratic_word(h) + operator.fermion_density_density_word(W)


def compressed_impurity_fock_energy(
    h: Array, W: Array, orbitals: BathNaturalOrbitals, n_active: int, *, n_particles: int
) -> Array:
    r"""Ground-state energy of an impurity model in which only `n_active` orbitals of the bath can be excited.

    The Hamiltonian is $\sum_{ij} h_{ij} c_i^\dagger c_j + \frac{1}{2} \sum_{ij} W_{ij} n_i n_j$, where
    $W$ connects modes of the impurity only. Each of the other orbitals is filled if its occupation
    exceeds $1/2$ and empty otherwise, and the exact ground state of the remaining particles gives an
    upper bound on the energy of `n_particles` particles.

    Keep or freeze orbitals of equal $\sigma_k$ together, because a part of such a group depends on
    the basis that the eigensolver returns for it. Keep those with $\nu_k = 1/2$, for which rounding
    decides between filled and empty.
    """
    R = orbitals.rotation  # b = R^T c, and the impurity modes stay as they are
    n_kept = R.shape[0] - orbitals.occupations.size + n_active
    h, W = R.T @ h @ R.conj(), (R.T @ W @ R.conj()).real
    filled = orbitals.occupations[n_active:] > 0.5
    H = (
        operator.fermion_quadratic_word(h[:n_kept, :n_kept])
        + operator.fermion_density_density_word(W[:n_kept, :n_kept])
        + jnp.sum(jnp.where(filled, jnp.diagonal(h)[n_kept:].real, 0.0))
    )
    space = fock.FermionFock(n_kept, n_particles=n_particles - int(jnp.sum(filled)))
    return fock.ground_state(fock.compile_operator(H, space))[0]


__all__ = [
    "compressed_impurity_fock_energy",
    "critical_majorana_free_hfb_ket",
    "critical_majorana_impurity_hamiltonian",
    "newman_sqrt",
    "siam_chain_hamiltonian",
    "zolotarev_error_bound",
    "zolotarev_sqrt",
]
