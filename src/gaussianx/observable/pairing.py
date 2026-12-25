r"""Pairing measures and pair correlations of fermions.

- Basis-independent measures and witnesses for `FermionGaussian` and `QuartetGaussian` states
  (Kraus–Wolf–Cirac–Giedke `0810.4772`, `1005.5284`, `1305.4577`).
- Correlations between singlet pairs on sites and bonds of a lattice, from the `PairCorrelations`
  of a `MatterBackend`: their dressing by phonons and their projection onto pairing symmetries
  (`1910.01792`, `2101.03495`, `2607.08176`).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian import fermions
from ..geometry.manifolds import UnitaryGroupManifold
from ..lattice import PeriodicLattice
from ..minimizers import ManifoldProblem, minimize
from ..transformations.displacement import WeylLangFirsov
from ..vqs.gaussian import BosonGaussian, FermionGaussian
from ..vqs.matter_backend import PairCorrelations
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


def dressed_pair_correlations(
    weyl: WeylLangFirsov,
    bosons: BosonGaussian,
    pairs: PairCorrelations,
    *,
    bonds: Sequence[tuple[int, int]] | Array | None = None,
) -> PairCorrelations:
    r"""Pair correlations of the state $U (|\psi_e\rangle \otimes |\Delta_R, \Gamma_b\rangle)$ with $U$ given by `weyl`.

    `pairs` are the correlations of $|\psi_e\rangle$; those of bond pairs, `pairs.P_bond`, need their `bonds`. A pair
    on the sites $i$ and $j$ displaces the phonons by the sum of the columns $i$ and $j$ of $W$, so its transfer
    has the Franck–Condon factor of a particle with these displacements (`2607.08176`, Eq. (B14)). This is exact
    if the symplectic area $W_x^T W_p - W_p^T W_x$ vanishes, as for $W_p = 0$ and for matrices that commute.
    """

    def dress(i, j):
        pair = WeylLangFirsov(weyl.W_x[:, i] + weyl.W_x[:, j], weyl.W_p[:, i] + weyl.W_p[:, j])
        return pair.hopping_dressing(bosons.Delta_R, bosons.Gamma_b)

    sites = np.arange(weyl.W_x.shape[1])
    P_s_ij = dress(sites, sites) * pairs.P_s_ij
    if pairs.P_bond.size == 0:
        return PairCorrelations(P_s_ij, pairs.P_bond)
    if bonds is None:
        raise ValueError("Dressing the correlations of bond pairs needs their `bonds`.")
    return PairCorrelations(P_s_ij, dress(*np.asarray(bonds).reshape(-1, 2).T) * pairs.P_bond)


@lru_cache(maxsize=16)
def bond_form_factor(lattice: PeriodicLattice, symmetry: str = "d") -> np.ndarray:
    r"""Matrix `(N, 2*N)` from singlets on the `positive_bonds` of a square lattice to pairs centered on its sites.

    Each of the four bonds at site $i$ enters with weight $\pm\tfrac{1}{2}$: the $y$ bonds
    carry the sign $-1$ for `symmetry="d"` ($d_{x^2-y^2}$) and $+1$ for
    `symmetry="extended_s"`. Contract it on both sides with `PairCorrelations.P_bond`.
    """
    if symmetry not in ("d", "extended_s"):
        raise ValueError(f"symmetry must be 'd' or 'extended_s', got {symmetry!r}.")
    N = lattice.n_sites
    sites = np.arange(N)
    form = np.zeros((N, 2 * N))
    for axis, weight in enumerate((0.5, -0.5 if symmetry == "d" else 0.5)):
        for start in (sites, lattice.neg_neighbors[:, axis]):
            np.add.at(form, (sites, axis * N + start), weight)
    form.setflags(write=False)  # the cached array is shared between callers
    return form


def positive_bonds(lattice: PeriodicLattice) -> list[tuple[int, int]]:
    """Bonds from every site to its neighbors in the positive directions, ordered by direction and then by site."""
    return [(i, int(j)) for ends in lattice.pos_neighbors.T for i, j in enumerate(ends)]


def cooper_channel_bonds(
    channel: str,
    *,
    n_sites: int | None = None,
    shape: tuple[int, int] | None = None,
    pbc_x: bool = False,
    pbc_y: bool = True,
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...], Array]:
    r"""Reference sites, singlet bonds and form factors $M_c$ of a pairing channel (`2607.08176`, Eqs. (11)–(12d)).

    `channel` is `'s*'` (extended $s$), `'d_x2y2'` or `'d_plaquette'`. A chain is given by `n_sites`
    and has only the extended $s$ channel, with the bond to the next site. A cylinder or ladder is given by
    `shape` $= (L_x, L_y)$, with site $x L_y + y$; a reference site needs both of its bonds inside the lattice.
    """
    if channel not in ("s*", "d_x2y2", "d_plaquette"):
        raise ValueError(f"Unknown Cooper channel {channel!r}; expected 's*', 'd_x2y2', or 'd_plaquette'.")
    if shape is None and n_sites is None:
        raise ValueError("Provide either `n_sites` or 2D `shape=(Lx, Ly)`.")
    if shape is None and channel != "s*":
        raise ValueError(f"channel={channel!r} requires 2D `shape=(Lx, Ly)`.")
    if channel == "d_plaquette" and shape[1] < 3:
        raise ValueError(f"channel='d_plaquette' requires Ly >= 3, got shape={shape}.")

    terms: dict[int, list[tuple[int, int, float]]] = {}  # bonds (u, v) and their weights for each reference site
    if shape is None:
        for i in range(n_sites if pbc_x and n_sites > 2 else n_sites - 1):
            terms[i] = [(i, (i + 1) % n_sites, 1.0)]
    else:
        Lx, Ly = shape

        def site(x: int, y: int) -> int | None:
            inside = (x < Lx or (pbc_x and Lx > 1)) and (y < Ly or (pbc_y and Ly > 1))
            return (x % Lx) * Ly + y % Ly if inside else None

        for x, y in np.ndindex(Lx, Ly):
            i, up = site(x, y), site(x, y + 1)
            other = site(x, y + 2) if channel == "d_plaquette" else site(x + 1, y)
            if up is None or other is None:
                continue
            start = up if channel == "d_plaquette" else i
            terms[i] = [(i, up, 1.0), (start, other, 1.0 if channel == "s*" else -1.0)]

    column: dict[tuple[int, int], int] = {}
    entries = [
        (row, column.setdefault((min(u, v), max(u, v)), len(column)), weight)
        for row, bonds in enumerate(terms.values())
        for u, v, weight in bonds
    ]
    form = np.zeros((len(terms), len(column)))
    for row, col, weight in entries:
        form[row, col] += weight
    return tuple(terms), tuple(column), jnp.asarray(form)


def cooper_channel_correlations(
    pairs: PairCorrelations,
    bonds: Sequence[tuple[int, int]] | Array,
    channel: str,
    *,
    shape: tuple[int, int] | None = None,
    pbc_x: bool = False,
    pbc_y: bool = True,
) -> Array:
    r"""Correlations $M_c P M_c^{\mathsf{T}}$ between the reference sites of a channel, for bare or dressed `pairs`.

    The rows of $P$ (`pairs.P_bond`) follow `bonds`, which must contain every bond of the
    channel in either direction. On-site $s$-wave correlations are `pairs.P_s_ij`.
    """
    _, needed, form = cooper_channel_bonds(
        channel, n_sites=pairs.P_s_ij.shape[0], shape=shape, pbc_x=pbc_x, pbc_y=pbc_y
    )
    if pairs.P_bond.shape != (len(bonds), len(bonds)):
        raise ValueError(f"`pairs.P_bond` has shape {pairs.P_bond.shape}, but there are {len(bonds)} bonds.")
    rows = {(min(bond), max(bond)): row for row, bond in enumerate(np.asarray(bonds).tolist())}
    missing = [bond for bond in needed if bond not in rows]
    if missing:
        raise ValueError(f"channel={channel!r} needs the bonds {missing[:4]}, which `bonds` does not contain.")
    picked = np.array([rows[bond] for bond in needed])
    return form @ pairs.P_bond[picked[:, None], picked] @ form.T


__all__ = [
    "GeminalPairingResult",
    "PairingWitnessResult",
    "bond_form_factor",
    "cooper_channel_bonds",
    "cooper_channel_correlations",
    "dressed_pair_correlations",
    "gaussian_pairing",
    "gaussian_pairing_per_particle",
    "geminal_pairing",
    "pair_wavefunction_momentum",
    "pairing_witness",
    "positive_bonds",
]
