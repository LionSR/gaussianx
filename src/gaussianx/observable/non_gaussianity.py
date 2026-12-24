r"""Distance of an exact fermionic state from the Gaussian states, and the bath modes that an impurity entangles.

A state $\rho$ in Fock space and the Gaussian state $\rho_G$ with the same covariance $\Gamma_f$
agree in all one-body averages. Among all Gaussian states, $\rho_G$ is the closest one to $\rho$ in
relative entropy, at the distance

$$
S(\rho\|\rho_G) = S(\rho_G) - S(\rho) \ge 0.
$$

`fock_non_gaussianity_diagnostics` returns this distance and the connected four-point function,
which vanishes for a Gaussian state (`arXiv:2004.07797`).

In the ground state of an impurity coupled to free fermions, most modes of the bath are almost
exactly filled or empty after a rotation (Bravyi and Gosset, `arXiv:1609.00735`).
`bath_natural_orbitals` finds this rotation, and `majorana_bath_excitation_spectrum` the
corresponding spectrum of a paired state.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import block_diag
from jax.scipy.special import xlogy

from ..fock.spaces import FermionFock
from ..gaussian import fermions
from ..gaussian.metaplectic import complement_sites, restrict_covariance
from ..geometry.tangent import eigh


def wick_four_point_cumulant(two_pt: Array, four_pt: Array, anomalous: Array | None = None) -> Array:
    r"""Connected part of the four-point function $Q_{ijkl} = \langle c_i^\dagger c_j^\dagger c_k c_l \rangle$.

    With $C_{ij} = \langle c_i^\dagger c_j \rangle$ and $F_{ij} = \langle c_i c_j \rangle$, `anomalous`,
    which is omitted for states of fixed particle number, this is

    $$
    \mathcal{G}_{ijkl} = Q_{ijkl} - \left(C_{il} C_{jk} - C_{ik} C_{jl} + F_{ji}^* F_{kl}\right).
    $$

    It vanishes for every pure or mixed Gaussian state. Batch axes precede the mode axes.
    """
    direct = jnp.einsum("...il,...jk->...ijkl", two_pt, two_pt)
    connected = four_pt - direct + direct.swapaxes(-1, -2)
    if anomalous is None:
        return connected
    return connected - jnp.einsum("...ji,...kl->...ijkl", anomalous.conj(), anomalous)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FockNonGaussianityDiagnostics:
    r"""Correlations and entropies of a state $\rho$ and of the Gaussian state $\rho_G$ with its covariance.

    Attributes
    ----------
    Gamma_f : Array
        Common covariance $\langle C C^\dagger \rangle$ of $\rho$ and $\rho_G$, $C = (c, c^\dagger)^{\mathsf T}$, of shape `(2 * N, 2 * N)`.
    state_entropy : Array
        Von Neumann entropy $S(\rho)$ in nats.
    four_pt : Array or None
        $Q_{ijkl} = \langle c_i^\dagger c_j^\dagger c_k c_l \rangle$, of shape `(N, N, N, N)`.
    cumulant : Array or None
        Connected part of `four_pt`, see `wick_four_point_cumulant`.
    """

    Gamma_f: Array
    state_entropy: Array
    four_pt: Array | None = None
    cumulant: Array | None = None

    @property
    def two_pt(self) -> Array:
        r"""$C_{ij} = \langle c_i^\dagger c_j \rangle$."""
        n = self.Gamma_f.shape[-1] // 2
        return self.Gamma_f[n:, n:]

    @property
    def relative_entropy(self) -> Array:
        r"""$S(\rho\|\rho_G) = S(\rho_G) - S(\rho)$ in nats."""
        return fermions.entropy(self.Gamma_f) - self.state_entropy


def fock_non_gaussianity_diagnostics(
    state: Array, space: FermionFock, *, compute_four_point: bool = True
) -> FockNonGaussianityDiagnostics:
    r"""Covariance, entropy and connected four-point function of a ket `(D,)` or a density matrix `(D, D)`.

    Every sector of `space` is treated in the full space of $2^N$ states. The four-point function
    takes $O(N^4\,2^N)$ operations for a ket and $D$ times as many for a density matrix, and can be
    left out.
    """
    if state.ndim == 1:
        p, kets = jnp.ones(1, dtype=state.real.dtype), state[None] / jnp.linalg.norm(state)
    else:
        p, vectors = jnp.linalg.eigh(state)
        p, kets = jnp.maximum(p, 0.0), vectors.T
        p = p / jnp.sum(p)
    A = space.to_full(jnp.sqrt(p)[:, None] * kets)  # rho = A^T A^*

    n, full = space.n_modes, FermionFock(space.n_modes)
    lowered = jnp.stack([full.apply_c(A, m) for m in range(n)])
    raised = jnp.stack([full.apply_cd(A, m) for m in range(n)])
    # Gamma_ab = <C_a C_b^dagger> is the overlap of C_a^dagger|psi> and C_b^dagger|psi>.
    X = jnp.concatenate((raised, lowered)).reshape(2 * n, -1)
    Gamma_f = X.conj() @ X.T
    entropy = -jnp.sum(xlogy(p, p))
    if not compute_four_point:
        return FockNonGaussianityDiagnostics(Gamma_f, entropy)

    pairs = jnp.stack([full.apply_c(lowered, m) for m in range(n)]).reshape(n * n, -1)  # c_k c_l|psi>
    four_pt = (pairs.conj() @ pairs.T).reshape((n,) * 4).swapaxes(0, 1)
    cumulant = wick_four_point_cumulant(Gamma_f[n:, n:], four_pt, Gamma_f[:n, n:])
    return FockNonGaussianityDiagnostics(Gamma_f, entropy, four_pt, cumulant)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BathNaturalOrbitals:
    r"""Orbitals of a bath in the order of their entanglement with the impurity.

    Attributes
    ----------
    rotation : Array
        Unitary matrix $R$ of shape `(N, N)`. Column $k$ holds the mode $b_k = \sum_i R_{ik} c_i$. The
        first columns are the impurity modes and the others the natural orbitals of the bath, which
        diagonalize its one-body density matrix.
    occupations : Array
        Occupations $\nu_k$ of the bath orbitals, in the order of decreasing `excitation_spectrum`.
    """

    rotation: Array
    occupations: Array

    @property
    def excitation_spectrum(self) -> Array:
        r"""$\sigma_k = \min(\nu_k, 1 - \nu_k)$, which is small for an almost empty or filled orbital."""
        return jnp.minimum(self.occupations, 1.0 - self.occupations)

    def truncation_bound(self, n_active: int) -> Array:
        r"""Bound $\sum_{k \ge n} \sqrt{\sigma_k}$ on the distance of a pure state from its part with frozen orbitals.

        This part is the projection on the states in which every orbital except the first
        $n$ = `n_active` is filled, if $\nu_k > 1/2$, or empty (`arXiv:1609.00735`, proof of Corollary 1).
        """
        return jnp.sum(jnp.sqrt(self.excitation_spectrum[n_active:]))


def bath_natural_orbitals(C: Array, impurity_indices: Sequence[int]) -> BathNaturalOrbitals:
    r"""Natural orbitals of all modes except `impurity_indices`, from $C_{ij} = \langle c_i^\dagger c_j \rangle$.

    For the ground state of an impurity model, the spectrum $\sigma_k = \min(\nu_k, 1 - \nu_k)$
    falls off exponentially with $k$ (`arXiv:1609.00735`, Theorem 2), so that few orbitals of the
    bath have to be kept.
    """
    n, impurity = C.shape[-1], tuple(impurity_indices)
    bath = complement_sites(n, impurity)
    nu, V = eigh(C[jnp.ix_(jnp.array(bath), jnp.array(bath))])
    nu = jnp.clip(nu, 0.0, 1.0)
    order = jnp.argsort(jnp.minimum(nu, 1.0 - nu), descending=True)
    site_order = jnp.eye(n, dtype=C.dtype)[:, jnp.array(impurity + bath)]
    return BathNaturalOrbitals(site_order @ block_diag(jnp.eye(len(impurity)), V[:, order]), nu[order])


def majorana_bath_excitation_spectrum(Gamma_f: Array, impurity_indices: Sequence[int] = ()) -> Array:
    r"""Spectrum $\sigma_k = (1 - s_k)/2$ of all modes except `impurity_indices`, in decreasing order.

    The numbers $\pm i s_k$ are the eigenvalues of the Majorana covariance of these modes
    (`arXiv:1609.00735`, Sec. 5.4), and $\sigma_k$ and $1 - \sigma_k$ those of their block of
    $\Gamma_f$. Without pairing, these are the numbers of `BathNaturalOrbitals.excitation_spectrum`.
    """
    bath = complement_sites(Gamma_f.shape[-1] // 2, impurity_indices)
    p = jnp.linalg.eigvalsh(restrict_covariance(Gamma_f, bath))
    return jnp.maximum(p[: len(bath)], 0.0)[::-1]


__all__ = [
    "BathNaturalOrbitals",
    "FockNonGaussianityDiagnostics",
    "bath_natural_orbitals",
    "fock_non_gaussianity_diagnostics",
    "majorana_bath_excitation_spectrum",
    "wick_four_point_cumulant",
]
