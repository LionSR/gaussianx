r"""Basis-independent fermionic pairing measures and witnesses (Kraus–Wolf–Cirac–Giedke `0810.4772`, `1005.5284`, `1305.4577`).

Provides model-independent Layer-3 pairing diagnostics usable across any
fermionic Gaussian (`FermionGaussian`) or quartet non-Gaussian (`QuartetGaussian`)
variational state in `gaussianx`.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import fermions
from ..geometry.manifolds import UnitaryGroupManifold
from ..minimizers import ManifoldProblem, minimize
from ..vqs.gaussian import FermionGaussian
from ..vqs.quartet import QuartetGaussian


def gaussian_pairing(state: FermionGaussian) -> Array:
    r"""Basis-independent pairing $P = \frac{2}{M}\sum_{kl} |\langle a^\dagger_k a^\dagger_l\rangle|^2$ (`0810.4772`, `1005.5284` Eq. 28).

    Here $M$ is the total number of spin-orbital modes; $P > 0$ signals a paired phase
    and $P = 0$ characterizes a normal (unpaired) state.
    """
    F = state.pairing_matrix
    return (2.0 / float(state.n_modes)) * jnp.sum(jnp.abs(F) ** 2)


def gaussian_pairing_per_particle(state: FermionGaussian) -> Array:
    r"""Pairing per particle $P_{\mathrm{pp}} = 2\|F\|_F^2/\langle N\rangle$.

    Here $F_{kl}=\langle c_k c_l\rangle$ and the norm sums over both
    orders of each pair. The denominator is floored at $10^{-12}$, so
    the vacuum gives zero. The normalization of
    `gaussian_pairing` instead uses the number of modes $M$.
    On a half-filled spinful lattice $M=2\langle N\rangle$.
    The trapped comparisons of arXiv:1005.5284 use
    $P_{\mathrm{pp}}/2=\|F\|_F^2/\langle N\rangle$, which agrees with
    Eq. (28) at that filling.
    """
    F = state.pairing_matrix
    n_tot = jnp.real(jnp.trace(state.density_matrix))
    return (2.0 / jnp.maximum(n_tot, 1.0e-12)) * jnp.sum(jnp.abs(F) ** 2)


def pair_wavefunction_momentum(
    state: FermionGaussian, shape: tuple[int, int], *, thouless: bool = False
) -> Array:
    r"""Squared pair amplitudes on the two-particle momentum grid.

    By default return $|\langle a_{\mathbf{k}_1\downarrow}
    a_{\mathbf{k}_2\uparrow}\rangle|^2$. For the wave function in
    Fig. 20 of arXiv:1005.5284 use the Thouless matrix instead, setting
    `thouless=True`. This requires a pure input with nonzero
    vacuum overlap. A trapped state can have weight away from
    $\mathbf{k}_1+\mathbf{k}_2=0$.
    """
    lx, ly = shape
    n_sites = lx * ly
    amplitude = state.thouless_matrix() if thouless else state.pairing_matrix
    F_du = amplitude[..., :n_sites, n_sites:].reshape((*amplitude.shape[:-2], lx, ly, lx, ly))
    phi_k = jnp.fft.fft2(F_du, axes=(-4, -3))
    phi_k = jnp.fft.fft2(phi_k, axes=(-2, -1)) / float(n_sites)
    return jnp.abs(phi_k) ** 2


class GeminalPairingResult(NamedTuple):
    r"""A product of geminals, a maximizing basis and its pairing measure."""

    state: QuartetGaussian
    U_passive: Array
    M_value: Array


def geminal_pairing(state: QuartetGaussian, occupied: Array) -> GeminalPairingResult:
    r"""Evaluate the maximum in Eq. (85) of arXiv:1305.4577v2 on a product of geminals.

    The calculation applies to the fitted state returned by
    `QuartetGaussian.geminal_product`. Compare this state with the input
    before using the value for a numerical solution.

    For $N>0$ occupied quartets the answer is
    $1+\sum_j |\sin(2\beta_j)|/N$. Indeed, dephasing the two alternatives
    in every geminal gives a mixture of Slater determinants. In any paired
    basis their contribution to the entrywise absolute sum is at most $N$.
    For a determinant, each matrix element is the determinant of a
    $2\times2$ block of the one-body projector. Bound its modulus by half
    the squared Frobenius norm of the block and sum over all blocks.

    Each remaining coherence exchanges both particles within a single
    quartet. The projection of a normalized Slater pair $x\wedge y$ onto
    the chosen pairs has coefficient 1-norm at most one by Cauchy–Schwarz
    applied to the two lists of block norms of $x$ and $y$. Thus the two
    cross terms contribute at most $2|\cos\beta_j \sin\beta_j|$. Pairing
    the orbitals within each geminal and choosing their phases attains both
    bounds. The vacuum has no normalization and gives NaN.
    """
    occupied = jnp.asarray(occupied, dtype=bool)
    fitted, orbitals = state.geminal_product(occupied)
    n = occupied.sum()
    t = jnp.sin(2 * fitted.beta)
    value = 1 + jnp.sum(abs(t)) / jnp.where(n > 0, n, jnp.nan)
    even = jnp.arange(0, state.n_modes, 2)
    order = jnp.concatenate([even, even + 1])
    phase = jnp.ones(state.n_modes, dtype=t.dtype)
    phase = phase.at[2::4].set(jnp.where(t > 0, -1.0, 1.0))
    basis = phase[order, None] * orbitals.conj().T[order]
    return GeminalPairingResult(fitted, basis, value)


class PairingWitnessResult(NamedTuple):
    """Basis-optimized Kraus–Wolf–Cirac–Giedke pairing witness (`0810.4772`, `1305.4577` App. D)."""

    M_value: Array
    condensate: Array
    n_pairs: Array
    U_passive: Array
    steps: Array
    converged: Array


@jax.jit
def pairing_witness(
    state: QuartetGaussian | FermionGaussian,
    *,
    init_U: Array | None = None,
    tol: float = 1.0e-7,
    max_steps: int = 300,
    key: Array | None = None,
) -> PairingWitnessResult:
    r"""Maximize the coherent pair condensate over passive changes of basis.

    At fixed $2N$ particles the returned value is a lower bound for
    Eq. (85) of arXiv:1305.4577v2. The triangle inequality bounds the
    coherent sum divided by $N$ by the entrywise absolute sum in that
    equation, and a local optimization need not attain the maximum.
    Use the quartet state's pair density matrix to evaluate the absolute
    sum at the returned basis. With fluctuating particle number the
    denominator is the mean number of pairs.
    """
    q_state = (
        QuartetGaussian.from_gaussian(state)
        if isinstance(state, FermionGaussian)
        else state
    )
    m_modes = q_state.n_modes
    n_pairs = 0.5 * q_state.n_particles()

    if init_U is None:
        if key is None:
            U0 = jnp.eye(m_modes, dtype=jnp.complex128)
        else:
            U0 = fermions.small_unitary_rotation(
                m_modes, key, jnp.complex128, scale=0.35
            )
    else:
        U0 = jnp.asarray(init_U, dtype=jnp.complex128)

    def _neg_condensate(U: Array) -> Array:
        return -q_state.expect_pair_condensate(U)

    problem = ManifoldProblem.from_manifold(UnitaryGroupManifold(), _neg_condensate)
    sol = minimize(problem, U0, tol=tol, max_steps=max_steps)
    U_fin = sol.value
    cond = q_state.expect_pair_condensate(U_fin)
    return PairingWitnessResult(
        M_value=cond / jnp.maximum(n_pairs, 1.0e-12),
        condensate=cond,
        n_pairs=n_pairs,
        U_passive=U_fin,
        steps=sol.steps,
        converged=sol.converged,
    )


__all__ = [
    "GeminalPairingResult",
    "PairingWitnessResult",
    "gaussian_pairing",
    "gaussian_pairing_per_particle",
    "geminal_pairing",
    "pair_wavefunction_momentum",
    "pairing_witness",
]
