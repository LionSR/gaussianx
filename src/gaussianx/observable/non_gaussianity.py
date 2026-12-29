r"""Distance of an exact fermionic state from the Gaussian states.

A state $\rho$ in Fock space and the Gaussian state $\rho_G$ with the same covariance $\Gamma_f$
agree in all one-body averages. Among all Gaussian states, $\rho_G$ is the closest one to $\rho$ in
relative entropy, at the distance

$$
S(\rho\|\rho_G) = S(\rho_G) - S(\rho) \ge 0.
$$

`fock_non_gaussianity_diagnostics` returns this distance and the connected four-point function,
which vanishes for a Gaussian state (`arXiv:2004.07797`).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import xlogy

from ..fock.spaces import FermionFock
from ..gaussian import fermions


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
    four_pt : Array
        $Q_{ijkl} = \langle c_i^\dagger c_j^\dagger c_k c_l \rangle$, of shape `(N, N, N, N)`.
    cumulant : Array
        Connected part of `four_pt`, see `wick_four_point_cumulant`.
    """

    Gamma_f: Array
    state_entropy: Array
    four_pt: Array
    cumulant: Array

    @property
    def two_pt(self) -> Array:
        r"""$C_{ij} = \langle c_i^\dagger c_j \rangle$."""
        n = self.Gamma_f.shape[-1] // 2
        return self.Gamma_f[n:, n:]

    @property
    def relative_entropy(self) -> Array:
        r"""$S(\rho\|\rho_G) = S(\rho_G) - S(\rho)$ in nats."""
        return fermions.entropy(self.Gamma_f) - self.state_entropy


def fock_non_gaussianity_diagnostics(state: Array, space: FermionFock) -> FockNonGaussianityDiagnostics:
    r"""Covariance, entropy and connected four-point function of a ket `(D,)` or a density matrix `(D, D)`.

    Every sector of `space` is treated in the full space of $2^N$ states. The four-point function
    takes $O(N^4\,2^N)$ operations for a ket and $D$ times as many for a density matrix.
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
    pairs = jnp.stack([full.apply_c(lowered, m) for m in range(n)]).reshape(n * n, -1)  # c_k c_l|psi>
    four_pt = (pairs.conj() @ pairs.T).reshape((n,) * 4).swapaxes(0, 1)
    cumulant = wick_four_point_cumulant(Gamma_f[n:, n:], four_pt, Gamma_f[:n, n:])
    return FockNonGaussianityDiagnostics(Gamma_f, entropy, four_pt, cumulant)


__all__ = [
    "FockNonGaussianityDiagnostics",
    "fock_non_gaussianity_diagnostics",
    "wick_four_point_cumulant",
]
