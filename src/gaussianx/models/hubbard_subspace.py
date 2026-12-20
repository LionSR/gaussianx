r"""Finite-cell Hubbard thermal traces in trajectory-generated Slater subspaces.

For each Fock determinant $|x\rangle$, evolve its orbitals by the time-dependent
variational principle. Project the *interacting* Hamiltonian onto the span
$V_x$ of these snapshots. The term in the thermal trace is the squared norm
of $\exp[-\beta H_{V_x}/2]|x\rangle$, as in Cruz, Cirac and Wild
([arXiv:2611.19313](https://arxiv.org/abs/2611.19313), Eqs. 9 and 14).
The projection is variational. `transition_term` contracts the Slater
determinants directly, using polynomial storage per seed. As an independent
check on small cells `projected_trace` lifts the determinants into a
fixed spin sector. This lift has exponential cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from itertools import combinations, pairwise
from math import comb
from typing import Literal, NamedTuple

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from .. import driver, fock
from ..gaussian import fermions
from ..gaussian.fock_slater import relabel_fock_sign
from ..geometry import safe_svd
from ..lattice import PeriodicLattice, translation_perms
from ..observable.microscope import SpinProductPolynomials, SpinProductRows, SpinScalar
from ..observable.thermal import (
    ScaledTrace, Trace, host_trace, linear_amplitudes, log_boltzmann, scaled_filter_amplitudes, square_filter,
    trajectory_basis,
    weighted_trace,
)
from ..operator.contraction import spin_projected_fock_rows, spin_projected_matrices
from ..operator.hubbard import Hubbard
from ..operator.terms import fermion_spin_exchange_word
from ..vqs import SpinSectorSpace, SpinSlater, project_symmetry
from .hubbard_thermal import FockOrbits, Neighborhood, spin_multiplets


@dataclass(frozen=True)
class SnapshotGrid:
    r"""Numbers of positive-time snapshots for nonorthogonal projection.

    Real and imaginary prefixes have spacings `real_dt` and `imag_dt`,
    respectively. Both contain the same initial determinant, counted once.
    For `exchange=True` also include snapshots at the times specified
    by `exchange_steps` from each seed obtained by interchanging two
    opposite singly occupied spins along a hopping bond. With `transport=True`, also interchange
    a singly occupied site and a neighbouring hole or doublon. The extra
    determinants may be dependent. `two_hops` lets the hole or doublon
    move along two successive bonds. `double_exchange` interchanges the
    occupations across two disjoint bonds simultaneously.
    """

    real: int
    imag: int = 0
    exchange: bool = False
    transport: bool = False
    two_hops: bool = False
    double_exchange: bool = False

    def __post_init__(self):
        if (self.two_hops or self.double_exchange) and not self.transport:
            raise ValueError("Two-step paths extend the transport grid.")
        if self.transport and not self.exchange:
            raise ValueError("Transport augments the spin-exchange grid.")
        if self.real < 0 or self.imag < 0:
            raise ValueError("Snapshot counts must be nonnegative.")


class TwoStepMoves(NamedTuple):
    r"""Directed length-two paths without backtracking and pairs of disjoint bonds."""

    paths: Array
    disjoint: Array

    @classmethod
    def from_bonds(cls, bonds: Array):
        r"""Enumerate moves from a list of distinct undirected hopping bonds."""
        bonds = np.asarray(bonds)
        if bonds.ndim != 2 or bonds.shape[1] != 2 or np.any(bonds[:, 0] == bonds[:, 1]):
            raise ValueError("Provide pairs of distinct sites.")
        edges = {tuple(sorted(pair)) for pair in bonds}
        if len(edges) != len(bonds):
            raise ValueError("List every undirected bond once.")
        paths, disjoint = [], []
        for a, b in combinations(bonds, 2):
            common = set(a) & set(b)
            if not common:
                disjoint.append((a, b))
            else:
                i, = set(a) - common
                j, = common
                k, = set(b) - common
                paths.extend(((i, j, k), (k, j, i)))
        return cls(jnp.asarray(paths, dtype=jnp.int32).reshape(-1, 3),
                   jnp.asarray(disjoint, dtype=jnp.int32).reshape(-1, 2, 2))


class Projection(NamedTuple):
    r"""Per-temperature trace, subspace dimensions and numerical checks.

    The trace includes an extra penultimate column for total energy
    and a last column for the weighted mean of $\|(1-\Pi_x)H\psi_x\|^2$,
    where $\psi_x$ is the normalized projected thermal ket. A nonzero
    value diagnoses coupling to omitted states. It is not an error bound.
    `norm_error` is the maximum absolute normalization error after lifting.
    """

    trace: Trace
    rank_min: Array
    rank_max: Array
    rank_mean: Array
    size_mean: Array
    norm_error: Array

    @classmethod
    def diagnostic_names(cls) -> tuple[str, ...]:
        """Names of the per-grid rank, size and norm diagnostics."""
        return cls._fields[1:]


class SpinAverage(NamedTuple):
    r"""Microscope moments averaged over one global spin rotation.

    Set $X_{ij}=4\mathbf S_i\cdot\mathbf S_j$. Integrating two or four
    components of a unit vector over the sphere replaces $m_i m_j$ by
    $X_{ij}/3$ and, for four distinct sites, the four-spin product by

    $$
    (X_{ij}X_{kl}+X_{ik}X_{jl}+X_{il}X_{jk})/15.
    $$

    Charge projectors are invariant. The average changes the measurement
    on a broken-symmetry approximation. In the zero-field Gibbs ensemble
    with all spin populations, it leaves every moment unchanged.
    """

    bra: Array
    ket: Array
    coefficients: Array

    @classmethod
    def create(cls, space: SpinSectorSpace, lattice: PeriodicLattice, sites: Neighborhood):
        r"""Compile a common list of nonzero matrix elements for all spin moments.

        All operators are real symmetric. Only the upper triangle is
        needed, with weight two off the diagonal. Combining equal pairs of
        Fock labels allows all temperatures to reuse the same sparse data.
        """
        from scipy import sparse

        L, D = space.n_sites, space.dim
        if lattice.n_sites != L or lattice.dim != 2:
            raise ValueError("A two-dimensional lattice matching the spin sector is required.")
        sites.require_quartets()
        # Each X_ij has at most one off-diagonal entry per row. Applying
        # the compiled operator to v_s = 1 + i s records both its coefficient
        # and its source label, without storing a dense operator matrix.
        down, up = np.broadcast_arrays(np.asarray(space.occ_dn)[:, None], np.asarray(space.occ_up)[None])
        spin = (up - down).reshape(D, L)
        hole = ((1 - down) * (1 - up)).reshape(D, L)
        probe = 1 + 1j * jnp.arange(D)
        host_probe = np.asarray(probe)
        X = {}
        for i, j in zip(*np.triu_indices(L), strict=True):
            J = np.zeros((L, L))
            J[i, j] += 4
            J[j, i] += 4
            word = fermion_spin_exchange_word(J)
            operator = fock.compile_operator(word, space, mode="matvec")
            diag = (3 if i == j else 1) * spin[:, i] * spin[:, j]
            flip = np.asarray(operator.matvec(probe)) - diag * host_probe
            row = np.flatnonzero(flip.real)
            if np.any(np.abs(flip.real[row]) != 2):
                raise ArithmeticError("The exchange coefficient must be zero or have magnitude two.")
            col = (flip.imag[row] / flip.real[row]).astype(int)
            X[i, j] = X[j, i] = sparse.diags_array(diag, format="csr") + sparse.csr_array(
                (flip.real[row], (row, col)), shape=(D, D)
            )

        def bond(neighbors):
            return sum(X[i, j] for i, row in enumerate(neighbors) for j in row) / (3 * neighbors.size)

        def conditional(left, right):
            return sum(
                X[j, k].multiply(hole[:, i, None])
                for i, (a, b) in enumerate(zip(left, right, strict=True))
                for j, k in zip(a, b, strict=True)
            ) / (3 * left.size)

        def four(indices):
            return [
                (X[i, j] @ X[k, l] + X[i, k] @ X[j, l] + X[i, l] @ X[j, k]) / 15
                for i, j, k, l in indices
            ]

        bonds = np.asarray(sites.bonds)
        sq = np.asarray(sites.squares)
        rh = np.asarray(sites.diamonds)
        eta = np.asarray(sites.signs)
        other = np.roll(rh, -1, axis=1)
        corners = _corners(lattice)
        diamond = four(rh)
        matrices = [
            *(bond(neighbors) for neighbors in bonds),
            sum(X[i, i] for i in range(L)) / (3 * L),
            sum(eta[i] * eta[j] * x for (i, j), x in X.items()) / (3 * L),
            sum(four(sq)) / L, sum(diamond) / L,
            sparse.diags_array(hole.mean(axis=1)),
            (conditional(corners, rh) + conditional(corners, other)) / 2,
            conditional(rh, other), conditional(rh, np.roll(rh, -2, axis=1)),
            sum(op.multiply(hole[:, i, None]) for i, op in enumerate(diamond)) / L,
        ]
        terms = [sparse.triu(a, format="coo") for a in matrices]
        labels = [a.row.astype(np.int64) * D + a.col for a in terms]
        packed = np.unique(np.concatenate(labels))
        coeff = np.zeros((len(packed), len(terms)))
        for j, (a, idx) in enumerate(zip(terms, labels, strict=True)):
            coeff[np.searchsorted(packed, idx), j] = a.data * np.where(a.row == a.col, 1, 2)
        return cls(jnp.asarray(packed // D, dtype=jnp.int32), jnp.asarray(packed % D, dtype=jnp.int32),
                   jnp.asarray(coeff))

    def moments(self, psi: Array, bra: Array | None = None) -> Array:
        r"""Rotated observables in the order of `occupation_observables`.

        For a distinct bra return $\mathrm{Re}\langle b|A|\psi\rangle$.
        The stored upper triangle counts off-diagonal entries twice,
        so average the two possible orders of each index pair.
        """
        i, j = self.bra, self.ket
        if bra is None:
            products = psi[i].conj() * psi[j]
        else:
            products = (bra[i].conj() * psi[j] + bra[j].conj() * psi[i]) / 2
        return products.real @ self.coefficients

    def trace(self, matrix: Array) -> Array:
        r"""Evaluate the same moments against a Hermitian magnetic-sector operator."""
        return matrix[self.bra, self.ket].real @ self.coefficients


def diamond_witnesses(single, c11, c20, diamond, charge_edge, charge_opposite, charge_four):
    r"""Two nonnegative combinations of spin-averaged microscope moments.

    The first applies to four distinct spinful sites with magnetization
    $m_i=2S_i^z$. Use the mean single occupancy, the mean edge and opposite
    correlations, and the raw four-spin product on the diamond. In a
    spin-invariant state the combination
    $2\langle m_i^2\rangle+C_{20}+5\langle\prod m_i\rangle-10C_{11}$
    is nonnegative. One can equivalently average all operators over one
    common spin rotation.

    The second bound applies to the tilted eight-site square, with
    a trace at exactly eight particles. If particle number fluctuates,
    add $\langle |N-8|\rangle/8$ to the second output. Average over centers and
    multiply each of the last three moments by the empty-center projector
    before averaging. A diamond then consists of one entire sublattice.
    No input uses connected or conditional correlations.
    """
    spin = 2*single + c20 + 5*diamond - 10*c11
    hole = (single - 2*(2*c11 + c20) + 5*diamond
            + 4*(2*charge_edge + charge_opposite - charge_four))
    return spin, hole


def _overlap(transition):
    return transition.overlap


class SpinProjectors(NamedTuple):
    r"""Total-spin projectors on the smallest nonnegative magnetic sector.

    At fixed $M=0$ or $1/2$ each spin multiplet occurs once. A spin
    rotation preserves the charge on every site, so the matrix of
    $P^S_{MM}$ is block diagonal. Use `spin_projected_matrices` on
    one block of each size in the existing Fock basis. The remaining
    blocks have identical matrices after ordering the single spins.
    """

    spins: Array
    indices: tuple[Array, ...]
    blocks: tuple[Array, ...]
    order: Array

    @classmethod
    def create(cls, space: SpinSectorSpace):
        r"""Compile all spins allowed by the particle number, including the maximal spin."""
        L, d, u = space.n_sites, space.n_dn, space.n_up
        if u - d not in (0, 1):
            raise ValueError("Use the sector with spin projection zero or one half.")
        spins = tuple(s / 2 for s in range(u - d, min(d + u, 2 * L - d - u) + 1, 2))
        charge = (np.asarray(space.occ_dn)[:, None] + np.asarray(space.occ_up)[None]).reshape(-1, L)
        _, labels, sizes = np.unique(charge, axis=0, return_inverse=True, return_counts=True)
        # Within each charge pattern, order by the down-spin assignments
        # to singles. The fixed doublons leave this order unchanged. Moving
        # a doubly occupied site past a single transposes one pair of
        # equal-spin orbitals for either orientation of that single. Hence
        # this motion gives the same sign on the bra and ket.
        down_key = np.asarray(space.occ_dn, dtype=int) @ (1 << np.arange(L)[::-1])
        order = np.lexsort((np.repeat(down_key, space.shape[1]), labels.ravel()))
        offsets = sizes.cumsum() - sizes
        indices = tuple(order[offsets[sizes == k, None] + np.arange(k)] for k in np.unique(sizes))

        def frames(occupations, count):
            columns = np.nonzero(np.asarray(occupations))[1].reshape(len(occupations), count)
            return np.eye(L)[columns].swapaxes(-2, -1)

        down, up = frames(space.occ_dn, d), frames(space.occ_up, u)
        blocks = []
        for ids in indices:
            i, j = np.divmod(ids[0], len(up))
            states = SpinSlater(jnp.asarray(down[i]), jnp.asarray(up[j]))
            projected = spin_projected_matrices(states, _overlap, spins=spins, chunk_size=1024)
            blocks.append(projected[:, None])
        restore = np.argsort(np.concatenate([g.ravel() for g in indices]))
        return cls(jnp.asarray(spins), tuple(map(jnp.asarray, indices)), tuple(blocks), jnp.asarray(restore))

    def apply(self, vectors: Array) -> Array:
        r"""Return all $P^S_{MM} V$ for a matrix of kets $V$ in Fock order."""
        parts = [
            (block @ vectors[ids]).reshape(self.spins.size, -1, vectors.shape[-1])
            for block, ids in zip(self.blocks, self.indices, strict=True)
        ]
        return jnp.concatenate(parts, axis=1)[:, self.order]

    def traces(self, rho: Array) -> Array:
        r"""Evaluate $\mathrm{tr}(P_S\rho)$ in each spin sector using its charge blocks."""
        return sum(
            jnp.einsum("sij,aji->s", p[:, 0], rho[ids[:, :, None], ids[:, None, :]])
            for p, ids in zip(self.blocks, self.indices, strict=True)
        )

    def weight_multiplets(self, rho: Array, *, inverse: bool = False) -> Array:
        r"""Left multiply by $\sum_S(2S+1)P_S$ or its inverse at minimal magnetization."""
        weights = 2*self.spins+1
        if inverse:
            weights = 1/weights
        parts = [
            (jnp.einsum("s,sij->ij", weights, p[:, 0]) @ rho[ids]).reshape(-1, rho.shape[-1])
            for p, ids in zip(self.blocks, self.indices, strict=True)
        ]
        return jnp.concatenate(parts, axis=0)[self.order]


def _unweight(projectors, matrix):
    return projectors.weight_multiplets(matrix, inverse=True)


class SpinMixture(NamedTuple):
    r"""A rotationally invariant ensemble stored in the space of multiplets.

    For spin $S$ write $d_S=2S+1$. The physical density matrix is the
    direct sum of $\rho_S\otimes I_{d_S}/d_S$. Store the direct sum of
    $\rho_S$ in the magnetic space $M=0$ or $1/2$. This matrix already
    accounts for every orientation in expectation values of spin scalars.
    """

    log_z: Array
    rho: Array
    spins: Array
    probabilities: Array

    @classmethod
    def from_filter(cls, matrix: Array, projectors: SpinProjectors, log_scale: Array = 0., *,
                    squarings: int = 1):
        r"""Square a spin-resolved thermal amplitude, retaining each multiplicity once.

        For example, form a Hermitian amplitude with
        `FilteredKets.symmetrized_operator` for two sets of kets propagated
        for times $0$ and $\beta/2^s$. Pass its trace-one matrix and log
        trace as `matrix` and `log_scale`. With `squarings` $=s$ this
        gives the Gibbs state for exact propagation. The matrix must
        include the factors $2S+1$ and commute with total spin.
        """
        scale, rho = square_filter(
            matrix, log_scale, squarings=squarings,
            unweight=jax.tree_util.Partial(_unweight, projectors),
        )
        return cls(scale, rho, projectors.spins, projectors.traces(rho).real)

    @classmethod
    def gibbs(cls, matrix: Array, projectors: SpinProjectors, beta: Array, *, sectors=()):
        r"""Exact canonical Gibbs state of a spin scalar in the least polarized magnetic sector.

        For a translation-invariant problem one may supply `translation_sectors`
        to reduce the matrices passed to `fock.eigh`. The sectors must be a
        complete orthogonal decomposition commuting with the input matrix.
        """
        def origin(energy):
            return jnp.where(beta < 0, energy[-1], energy[0])

        def weighted(energy, vectors):
            return (vectors * jnp.exp(-beta * (energy - shift))) @ vectors.conj().T

        if sectors:
            spectra = [fock.eigh(block) for block in _blocks(matrix, sectors)]
            edges = jnp.stack([origin(energy) for energy, _ in spectra])
            shift = jnp.where(beta < 0, edges.max(), edges.min())
            rho = sum(_transform(weighted(*pair), s.embed)
                      for s, pair in zip(sectors, spectra, strict=True))
        else:
            energy, vectors = fock.eigh(matrix)
            shift = origin(energy)
            rho = weighted(energy, vectors)
        rho = projectors.weight_multiplets(rho)
        z = jnp.trace(rho).real
        rho = rho / z
        return cls(jnp.log(z) - beta * shift, rho, projectors.spins, projectors.traces(rho).real)

    def entropy(self, *, sectors=()):
        r"""Von Neumann entropy in nats, including spin degeneracies and all optional sectors."""
        entropy = self.probabilities @ jnp.log(2*self.spins + 1)
        if not sectors:
            return fock.vn_entropy(self.rho) + entropy
        for block in _blocks(self.rho, sectors):
            # The eigenvalues of each block already carry its full probability.
            # Normalizing a nearly empty block would amplify roundoff in its null space.
            entropy += fermions.entropy(block)
        return entropy

    def trace_distance(self, other: SpinMixture, *, sectors=()):
        r"""Half the trace norm of the physical difference for two mixtures in the same sector."""
        return trace_norm(self.rho - other.rho, sectors=sectors) / 2


def trace_norm(matrix: Array, *, sectors=()) -> Array:
    r"""Trace norm of a Hermitian matrix with optional commuting symmetry sectors.

    The space-of-multiplets convention of `SpinMixture` includes the
    degeneracies in the trace and preserves this norm. For a trace-one
    Hermitian operator $B$, $(\|B\|_1-1)/2$ is the sum of magnitudes of
    the negative eigenvalues.
    """
    matrices = _blocks(matrix, sectors) if sectors else (matrix,)
    return sum(jnp.abs(jnp.linalg.eigvalsh(block)).sum() for block in matrices)


def charge_squares(
    space: SpinSectorSpace, matrix: Array, reference: Array, other: Array, *, U: float,
) -> Array:
    r"""Four positive Hubbard observables testing the sign of a thermal functional.

    Return one row for `reference` and one for `other`, both trace-one
    operators in the same magnetic sector. Write $D$ for the number of
    doublons. The first three entries are expectations of
    $(H+aD-\langle H+aD\rangle_\mathrm{ref})^2$ for $a=0,1,-1$
    in hopping units. The last is the mean square of $Q H P+U Q$,
    where $P$ projects onto minimal doublon number and $Q$ onto one
    more doublon. A negative value excludes a positive density matrix.
    All squares use the physical Hamiltonian in the full magnetic space.
    """
    if any(m.shape != (space.dim, space.dim) for m in (matrix, reference, other)):
        raise ValueError("Both operators and the Hamiltonian must use the same magnetic basis.")
    D = np.asarray(space.occ_dn @ space.occ_up.T).reshape(-1)
    p = np.flatnonzero(D == D.min())
    q = np.flatnonzero(D == D.min()+1)
    R = matrix[np.ix_(q, p)]
    hop = R.conj().T @ R
    centered = matrix - jnp.eye(space.dim) * fock.expect(matrix, reference).real
    shifted = D - jnp.diag(reference).real @ D
    squared = centered.conj().T @ centered

    def values(state):
        diag = jnp.diag(state).real
        h2 = fock.expect(squared, state).real
        d2 = diag @ (shifted**2)
        cross = 2 * jnp.einsum("ij,ji,j->", state, centered, shifted).real
        first = jnp.einsum("ij,ji->", hop, state[np.ix_(p, p)]).real
        first += 2 * U * jnp.einsum("ij,ji->", R, state[np.ix_(p, q)]).real + U**2 * diag[q].sum()
        return jnp.stack((h2, h2+d2+cross, h2+d2-cross, first))

    return jnp.stack((values(reference), values(other)))


def _transform(matrix, action):
    r"""Conjugate a dense matrix by `SymmetrySector.project` or its adjoint."""
    left = jax.vmap(action, in_axes=1, out_axes=1)(matrix)
    return jax.vmap(action)(left.conj()).conj()


def _blocks(matrix, sectors):
    if sum(s.dim for s in sectors) != matrix.shape[0]:
        raise ValueError("The symmetry sectors must span the magnetic space.")
    for sector in sectors:
        yield _transform(matrix, sector.project)


def orbit_action(space: SpinSectorSpace, orbits: FockOrbits) -> tuple[Array, Array]:
    r"""Lift each site permutation to a signed permutation of a spinful Fock basis.

    For a pair of rows $p,s$ in the two returned arrays, the group action
    sends $|i\rangle$ to $s_i |p_i\rangle$. Its adjoint therefore acts on
    a ket as `s * psi[p]`. Each array has shape $(|G|, \dim \mathcal H)$.
    """
    if space.n_sites != orbits.n_sites:
        raise ValueError("The spin sector and group must act on the same number of sites.")

    def action(occ, count):
        occ = np.asarray(occ, dtype=int)
        bits = occ @ (1 << np.arange(space.n_sites))
        order = np.argsort(bits)
        images = order[np.searchsorted(bits, orbits.images[:, bits], sorter=order)]
        indices = np.nonzero(occ)[1].reshape(len(occ), count)
        signs = jax.vmap(relabel_fock_sign, in_axes=(None, 0))(indices, orbits.permutations)
        return images, signs

    down, a = action(space.occ_dn, space.n_dn)
    up, b = action(space.occ_up, space.n_up)
    shape = (len(orbits.permutations), space.dim)
    images = (down[:, :, None] * space.shape[1] + up[:, None]).reshape(shape)
    return jnp.asarray(images, dtype=jnp.int32), (a[:, :, None] * b[:, None]).reshape(shape)


def translation_sectors(space: SpinSectorSpace, lattice: PeriodicLattice, orbits: FockOrbits):
    r"""Split a magnetic space by one lattice translation for dense entropy calculations.

    All eigenvalues of translation by the first lattice vector are
    included. This single generator need not generate all translations.
    Pass these sectors only for matrices commuting with the generator.
    """
    step = (1,) + (0,) * (lattice.dim - 1)
    translation = np.asarray(lattice.translate(step))
    indices = np.flatnonzero(np.all(orbits.permutations == translation, axis=1))
    if not len(indices):
        raise ValueError("The first translation must preserve the Hamiltonian.")
    order = lattice.translation_order(step)
    images, signs = orbit_action(space, orbits)
    p, phase = np.asarray(images[indices[0]]), np.asarray(signs[indices[0]])
    sectors = []
    for k in range(order):
        eigenvalue = np.real_if_close(np.exp(2j*np.pi*k/order)).item()
        try:
            sector = fock.SymmetrySector.from_permutation(space, p, eigenvalue, phases=phase)
        except ValueError as exc:
            if "symmetry sector is empty" not in str(exc):
                raise
        else:
            sectors.append(sector)
    if sum(s.dim for s in sectors) != space.dim:
        raise ArithmeticError("Translation sectors do not exhaust the magnetic space.")
    return tuple(sectors)


@jax.jit
def _average_permutations(matrix, images, signs):
    r"""Average the conjugates of a matrix under signed basis permutations."""
    def add(i, acc):
        p, s = images[i], signs[i]
        return acc + s[:, None] * matrix[p[:, None], p[None, :]] * s[None, :]

    return jax.lax.fori_loop(0, len(images), add, jnp.zeros_like(matrix)) / len(images)


class FilteredKets(NamedTuple):
    r"""Log weights and normalized kets for one spin-resolved grid at one temperature.

    Both arrays start with a seed and symmetry-block index. The vectors
    have a trailing Fock index. The weights include orbit and multiplet
    factors. The log mass of each block is `log_scale + log_weights`.
    The common scale cancels from normalized observables. Empty
    blocks have zero vectors and log weight $-\infty$.
    """

    log_weights: Array
    vectors: Array
    log_scale: Array = 0.

    def mixture(self, space: SpinSectorSpace, projectors: SpinProjectors, orbits: FockOrbits):
        r"""Restore all symmetry images in the density matrix before computing its entropy.

        For a representative $x$, summing the projectors onto its images
        is equivalent to multiplying the group average by its orbit size.
        This last factor already enters `log_weights`. Supply the same
        `FockOrbits` that produced the masks and multiplicities.
        """
        if self.vectors.shape != (*self.log_weights.shape, space.dim) or orbits.n_sites != space.n_sites:
            raise ValueError("The spin sector, group and filtered kets must use the same space.")
        log_z = self.log_scale + jax.scipy.special.logsumexp(self.log_weights)
        # A common energy offset can make log_z round to the largest
        # log weight. Normalize before putting the offset back.
        weights = jax.nn.softmax(self.log_weights, axis=None)
        probabilities = weights.reshape(-1, projectors.spins.size).sum(axis=0)
        v = (self.vectors * jnp.sqrt(weights[..., None])).reshape(-1, space.dim)
        rho = _average_permutations(v.T @ v.conj(), *orbit_action(space, orbits))
        return SpinMixture(log_z, rho, projectors.spins, probabilities)

    def symmetrized_operator(self, other: FilteredKets, space: SpinSectorSpace, orbits: FockOrbits):
        r"""Return the log mass and Hermitian, trace-one operator of a two-sided filter.

        For unnormalized filtered kets $u_x,v_x$ with a common seed and
        phase convention, form
        $B=\sum_x (|u_x\rangle\langle v_x|+|v_x\rangle\langle u_x|)/2$,
        including all orbit and spin multiplicities. Return
        $(\log\mathrm{tr} B,B/\mathrm{tr} B)$ for positive total mass.
        Identical inputs recover the density matrix in `mixture`.
        Gibbs filters at inverse temperatures $0$ and $2\beta$ in the
        same spaces give the symmetrized trace at $\beta$. The operator
        can have negative eigenvalues for seed-dependent projections.
        """
        if (self.vectors.shape != other.vectors.shape
                or self.log_weights.shape != other.log_weights.shape
                or self.vectors.shape != (*self.log_weights.shape, space.dim)
                or orbits.n_sites != space.n_sites):
            raise ValueError("Both inputs require the same seeds, blocks, group and magnetic sector.")
        logs = self.log_weights / 2 + other.log_weights / 2
        shift = jax.lax.stop_gradient(jnp.max(logs))
        scale = jnp.exp((logs - shift) / 2)[..., None]
        u = (self.vectors * scale).reshape(-1, space.dim)
        v = (other.vectors * scale).reshape(-1, space.dim)
        matrix = u.T @ v.conj()
        mass = jnp.trace(matrix).real
        hermitian = (matrix + matrix.conj().T) / (2 * mass)
        origin = self.log_scale / 2 + other.log_scale / 2
        log_z = origin + (shift + jnp.log(mass))
        return log_z, _average_permutations(hermitian, *orbit_action(space, orbits))


class MomentumProjectors(NamedTuple):
    r"""All translation characters on a periodic cell, with the normalization of a projector."""

    permutations: Array
    characters: Array

    @classmethod
    def create(cls, lattice: PeriodicLattice):
        r"""Use the same translations and character phases as `vqs.project_translation`."""
        return cls(jnp.asarray(translation_perms(lattice)),
                   lattice.F_qr.conj() / np.sqrt(lattice.n_sites))

    def apply(self, states: SpinSlater, space: SpinSectorSpace) -> Array:
        r"""Lift each translate once, then sum the images with every momentum character."""
        def lift(state):
            images = project_symmetry(state, self.permutations).transformed
            return jax.vmap(lambda s: fock.state_vector(s, space))(images)

        return jnp.einsum("kt,btd->kdb", self.characters, jax.vmap(lift)(states))


def _corners(lattice):
    return np.stack(
        [lattice.translate(d) for d in ((1, 1), (-1, 1), (-1, -1), (1, -1))], axis=1
    )


def microscope_rows(lattice: PeriodicLattice, sites: Neighborhood) -> SpinProductRows:
    r"""Four-spin and charge rows for the one-sided thermal estimator.

    The output order is `square, diamond, charge, charge_nn, charge_edge,
    charge_opposite, charge_four` as in `occupation_observables`. Each
    entry is averaged over translations and over one common spin rotation.
    """
    return SpinProductRows.create(lattice.n_sites, _microscope_words(lattice, sites))


def microscope_polynomials(
    lattice: PeriodicLattice, sites: Neighborhood, *, doublon: bool | Literal["both"] = False,
) -> SpinProductPolynomials:
    r"""The seven `microscope_rows` observables for arbitrary Slater bra and ket.

    With `doublon="both"` also append the same seven observables with
    the central hole replaced by a doublon.
    """
    return SpinProductPolynomials.create(lattice.n_sites, _microscope_words(lattice, sites),
                                         doublon=doublon)


def _microscope_words(lattice, sites):
    L = lattice.n_sites
    sq, rh, corners = np.asarray(sites.squares), np.asarray(sites.diamonds), _corners(lattice)
    if lattice.dim != 2 or rh.shape != (L, 4):
        raise ValueError("Use a two-dimensional lattice with its matching neighborhoods.")
    edge = np.roll(rh, -1, axis=1)

    def bonds(left, right, weight=1.):
        return [(weight/(4*L), i, (a, b))
                for i in range(L) for a, b in zip(left[i], right[i], strict=True)]

    return (
        [(1/L, None, row) for row in sq],
        [(1/L, None, row) for row in rh],
        [(1/L, i, ()) for i in range(L)],
        bonds(corners, rh, .5) + bonds(corners, edge, .5),
        bonds(rh, edge),
        bonds(rh, np.roll(rh, -2, axis=1)),
        [(1/L, i, row) for i, row in enumerate(rh)],
    )


def occupation_observables(
    space: SpinSectorSpace, lattice: PeriodicLattice, sites: Neighborhood
) -> dict[str, Array]:
    r"""Diagonal microscope observables on all occupations of a spin sector.

    Each entry is one vector of length `space.dim`, in `fock.state_vector`
    order. `bonds` has one column for each displacement in `sites`. Spin
    is measured as $2S^z$. `safm` includes the on-site moment. Joint
    moments with `charge` select an empty central site. `charge_nn` uses
    the two bonds from each diamond vertex to the adjacent plaquette corners.
    Connected correlations require pooling the traces over spins first.
    """
    if lattice.n_sites != space.n_sites or lattice.dim != 2:
        raise ValueError("A two-dimensional lattice matching the spin sector is required.")
    down, up = np.broadcast_arrays(np.asarray(space.occ_dn)[:, None], np.asarray(space.occ_up)[None])
    m = (up - down).reshape(space.dim, space.n_sites)
    hole = ((1 - down) * (1 - up)).reshape(m.shape)
    sq, rh = np.asarray(sites.squares), np.asarray(sites.diamonds)
    spin = m[:, rh]
    edge = (spin * np.roll(spin, -1, axis=-1)).mean(axis=-1)
    opposite = (spin * np.roll(spin, -2, axis=-1)).mean(axis=-1)
    corners = _corners(lattice)
    nearest = (m[:, corners] * (spin + np.roll(spin, -1, axis=-1))).mean(axis=-1) / 2
    four = spin.prod(axis=-1)
    return {
        "bonds": jnp.asarray((m[:, None, :, None] * m[:, np.asarray(sites.bonds)]).mean(axis=(-2, -1))),
        "single": jnp.asarray((m**2).mean(axis=1)),
        "safm": jnp.asarray((m @ np.asarray(sites.signs)) ** 2 / space.n_sites),
        "square": jnp.asarray(m[:, sq].prod(axis=-1).mean(axis=1)),
        "diamond": jnp.asarray(four.mean(axis=1)),
        "charge": jnp.asarray(hole.mean(axis=1)),
        "charge_nn": jnp.asarray((hole * nearest).mean(axis=1)),
        "charge_edge": jnp.asarray((hole * edge).mean(axis=1)),
        "charge_opposite": jnp.asarray((hole * opposite).mean(axis=1)),
        "charge_four": jnp.asarray((hole * four).mean(axis=1)),
    }


def exchange_permutations(
    occupations: Array, bonds: Array, moves: TwoStepMoves | None = None,
) -> tuple[Array, Array]:
    r"""Site permutations for Slater determinants neighbouring a Fock seed.

    Give binary `occupations` of shape $(2,L)$ in down, up order and
    distinct undirected `bonds` of shape $(B,2)$. Return `(perms, kinds)`.
    Row `p` acts on the orbital matrices as `down[p]` and `up[p]`.
    Kind zero is inactive. Kind one interchanges opposite singles and
    kind two interchanges a single with a hole or doublon. With `moves`
    from `TwoStepMoves.from_bonds`, kind three moves a hole or doublon
    along two bonds, while kind four interchanges occupations along two
    disjoint bonds. The output shape is independent of the occupations.
    """
    occupations = jnp.asarray(occupations, dtype=jnp.int32)
    bonds = jnp.asarray(bonds, dtype=jnp.int32)
    if occupations.ndim != 2 or occupations.shape[0] != 2 or bonds.ndim != 2 or bonds.shape[1] != 2:
        raise ValueError("Provide occupations of shape (2,L) and a bond list of shape (B,2).")
    labels = jnp.arange(occupations.shape[1], dtype=jnp.int32)
    spin = occupations[1] - occupations[0]

    def exchange(bond):
        i, j = bond
        use = jnp.where(spin[i] * spin[j] == -1, 1, jnp.where(spin[i] != spin[j], 2, 0))
        return labels.at[bond].set(bond[::-1]), use

    permutations, active = jax.vmap(exchange)(bonds)
    if moves is None:
        return permutations, active

    def path(sites):
        i, j, k = spin[sites]
        use = (i == 0) & (j != 0) & (k != 0)
        return labels.at[sites].set(jnp.roll(sites, -1)), jnp.where(use, 3, 0)

    def double(pair):
        use = jnp.all(spin[pair[:, 0]] != spin[pair[:, 1]])
        return labels.at[pair].set(pair[:, ::-1]), jnp.where(use, 4, 0)

    for move, sites in ((path, moves.paths), (double, moves.disjoint)):
        if not sites.shape[0]:
            continue
        perms, kinds = jax.vmap(move)(sites)
        # Keep each final occupation once per family. Sorting packed
        # labels avoids a quadratic table of comparisons among paths.
        packed = jnp.packbits(occupations[:, perms], axis=-1)
        keys = jnp.vstack((kinds, packed.transpose(0, 2, 1).reshape(-1, len(perms))))
        order = jnp.lexsort(keys)
        equal = jnp.all(keys[:, order[1:]] == keys[:, order[:-1]], axis=0)
        kinds = kinds.at[order[1:]].set(jnp.where(equal, 0, kinds[order[1:]]))
        permutations = jnp.concatenate((permutations, perms))
        active = jnp.concatenate((active, kinds))
    return permutations, active


def _exchange_capacity(L: int, down: int, up: int) -> int:
    r"""Bound active one- and two-bond moves using the complete graph at fixed filling."""
    counts = []
    for doubles in range(max(0, down+up-L), min(down, up)+1):
        # A flip or transport exchanges sites in different classes
        # (down only, up only, or spin zero). In the complete graph
        # the allowed moves therefore form a complete tripartite graph.
        a, b = down-doubles, up-doubles
        singles = a + b
        c = L - singles
        edges = a*b + c*singles
        paths = c*singles*(singles-1)
        # Subtract every pair of edges meeting at a site. Each such pair
        # has exactly one common vertex and is subtracted exactly once.
        incident = sum(n*comb(L-n, 2) for n in (a, b, c))
        counts.append(edges + paths + comb(edges, 2) - incident)
    return max(counts)


def snapshot_branches(
    H: Hubbard, occupations: Array, down: int, up: int, exchange_bonds: Array,
    real: int, imag: int, real_dt: float, imag_dt: float, substeps: int,
    exchange_steps: int | tuple[int, ...],
    moves: TwoStepMoves | None = None,
):
    r"""Build a trajectory basis together with neighbouring determinants.

    The seed specified by two occupation rows comes first, followed by
    the positive real- and imaginary-time snapshots. Each additional
    branch starts from a permutation of this seed. Retain the imaginary-time
    snapshot at `exchange_steps * imag_dt`. If `exchange_steps` is a tuple,
    retain one snapshot at each specified multiple of `imag_dt`, in
    branch-major order. Zero includes the unevolved exchanged determinant.
    The second return value labels these extra branches as in
    `exchange_permutations`. Exclude inactive branches before projection.
    """
    initial = SpinSlater.from_occupations(occupations, down, up, dtype=H.hopping.dtype)
    stack = trajectory_basis(
        H, initial, real=real, imag=imag, real_dt=real_dt, imag_dt=imag_dt, substeps=substeps
    )
    active = jnp.zeros((0,), dtype=jnp.int32)
    if exchange_bonds.shape[0]:
        permutations, active = exchange_permutations(occupations, exchange_bonds, moves)
        if moves is not None:
            capacity = _exchange_capacity(occupations.shape[-1], down, up)
            if capacity < active.size:
                # Preserve the order of every active move. Pad only up
                # to the sector bound before evolution and projection.
                idx = jnp.nonzero(active, size=capacity, fill_value=0)[0]
                permutations = permutations[idx]
                active = jnp.where(jnp.arange(capacity) < jnp.count_nonzero(active), active[idx], 0)
                if capacity == 0:
                    return stack, active
        steps = exchange_steps if isinstance(exchange_steps, tuple) else (exchange_steps,)
        if not steps or steps[0] < 0 or any(a >= b for a, b in pairwise(steps)):
            raise ValueError("Exchange snapshots require increasing nonnegative step numbers.")

        def evolve(perm):
            exchanged = jax.tree.map(lambda a: a[perm], initial)
            if len(steps) == 1:
                it = driver.ImaginaryTime(H, exchanged, dt=imag_dt / substeps)
                return it.run(steps[0] * substeps)
            trajectory = trajectory_basis(
                H, exchanged, real=0, imag=steps[-1], imag_dt=imag_dt, substeps=substeps,
            )
            return jax.tree.map(lambda a: a[jnp.asarray(steps)], trajectory)

        extra = jax.vmap(evolve)(permutations)
        if len(steps) > 1:
            active = jnp.repeat(active, len(steps))
            extra = jax.tree.map(lambda a: a.reshape(active.size, *a.shape[2:]), extra)
        stack = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), stack, extra)
    return stack, active


def _snapshot_vectors(
    H: Hubbard, space: SpinSectorSpace, pair: Array, exchange_bonds: Array,
    real: int, imag: int, real_dt: float, imag_dt: float, substeps: int,
    exchange_steps: int | tuple[int, ...],
    moves: TwoStepMoves | None, momenta: MomentumProjectors | None, tangent: bool,
):
    occupations = (pair[:, None] >> jnp.arange(space.n_sites)) & 1
    stack, active = snapshot_branches(
        H, occupations, space.n_dn, space.n_up, exchange_bonds,
        real, imag, real_dt, imag_dt, substeps, exchange_steps, moves,
    )
    # A column phase cancels from the orthogonal projection. It is nevertheless
    # essential to keep the signs of the occupation amplitudes within a column.
    def lift(states):
        if momenta is not None:
            return momenta.apply(states, space)
        return jax.vmap(lambda s: fock.state_vector(s, space))(states).T

    vectors = lift(stack)
    if tangent:
        seed = jax.tree.map(lambda a: a[0], stack)

        def first(state):
            return lift(jax.tree.map(lambda a: a[None], state))

        _, velocity = jax.jvp(first, (seed,), (seed.imaginary_time_rhs(H),))
        vectors = jnp.concatenate((vectors[..., :1], velocity, vectors[..., 1:]), axis=-1)
    return vectors, active


@partial(jax.jit, static_argnames=("down", "up", "grids", "real_dt", "imag_dt", "substeps",
                                  "exchange_steps", "rtol", "chunk_size", "evaluate_spectrum"))
def transition_term(
    H: Hubbard, occupations: Array, translations: Array, betas: Array, *, down: int, up: int,
    grids: tuple[SnapshotGrid, ...], exchange_bonds: Array | None = None,
    characters: Array | None = None,
    linear_rows: SpinProductRows | None = None,
    extra: SpinScalar | None = None,
    real_dt: float = .05, imag_dt: float = .1, substeps: int = 4, exchange_steps: int | tuple[int, ...] = 5,
    rtol: float = 1e-10, chunk_size: int | None = None, evaluate_spectrum=None,
) -> tuple[Trace, Array, Array]:
    r"""Contract one spin-resolved Eq. (14) contribution without a Fock-space lift.

    Use a seed with $M=S_z=0$ or $1/2$. For each total spin $S$ form
    the pencil in the span of $P^S_{MM}$ applied to the trial states.
    Each multiplet has degeneracy $2S+1$. The returned `Trace` has leading
    axes `(grids, temperatures)`. Its moments give the translational
    average of $\frac43\mathbf S_i\cdot\mathbf S_{i+d}$ in lattice site
    order, followed by total energy. Also return the ranks in each spin
    block and the maximum error in the spin Casimir matrix identity.

    Supply `lattice.translation_perms(lattice)` and, for exchange or transport,
    the unique undirected hopping bonds. All grids reuse the longest
    trajectories and their projected matrix elements. The work per seed
    is polynomial in the number of sites and branches. A complete sum
    over all initial occupations still grows exponentially.

    To replace the Gibbs sandwich, pass `evaluate_spectrum` as in
    `SpinMultiplets.seed_term` and supply its parameters as `betas`.
    For a translation-invariant Hamiltonian pass all the normalized
    `MomentumProjectors.characters` to resolve spin and momentum jointly.
    For one-sided filtering, supply `linear_rows`, e.g. from
    `microscope_rows`. This replaces the sandwich by the real
    one-sided expectation for all moments and appends the specified
    extra observables after the total energy. To evaluate the same
    quantities with the positive sandwich, use `extra` from
    `microscope_polynomials` and leave `linear_rows` empty.
    """
    if up-down not in (0, 1) or not grids or substeps < 1:
        raise ValueError("Choose M=0 or 1/2, a nonempty family of grids and positive substeps.")
    if any(g.two_hops or g.double_exchange for g in grids):
        raise ValueError("The direct contraction supports single-bond rearrangements.")
    if any(g.exchange for g in grids):
        if exchange_bonds is None or exchange_bonds.ndim != 2 or exchange_bonds.shape[1] != 2:
            raise ValueError("Supply the undirected bonds for exchange and transport.")
    else:
        exchange_bonds = jnp.empty((0, 2), dtype=jnp.int32)
    L = H.hopping.shape[-1]
    spins = tuple(j / 2 for j in range(up-down, min(up+down, 2*L-up-down)+1, 2))
    real, imag = max(g.real for g in grids), max(g.imag for g in grids)
    stack, active = snapshot_branches(H, occupations, down, up, exchange_bonds, real, imag,
                                      real_dt, imag_dt, substeps, exchange_steps)
    if characters is not None and characters.shape != (L, L):
        raise ValueError("A complete trace requires all translation characters.")
    singles = jnp.count_nonzero(occupations[0] != occupations[1])

    def selection(g):
        return jnp.concatenate((
            jnp.arange(real+1) <= g.real, jnp.arange(imag) < g.imag,
            ((active == 1) & g.exchange) | ((active == 2) & g.transport),
        ))

    selected = jnp.stack([selection(g) for g in grids])
    matrix = spin_multiplets(H, stack, translations, spins=spins, chunk_size=chunk_size,
                            characters=characters, active=jnp.any(selected, axis=0), extra=extra)
    present = 2*matrix.spins <= singles
    rows = None
    if linear_rows is not None:
        indices, coefficients = linear_rows.rows(occupations, down, up)
        rows = spin_projected_fock_rows(
            stack, indices, coefficients, spins=spins, active=jnp.any(selected, axis=0),
            permutations=None if characters is None else translations, characters=characters,
        )
        rows = rows.reshape((len(matrix.spins), *rows.shape[-2:]))

    def evaluate(mask):
        keep = present[:, None] & mask[None, :]
        block = matrix.masked(keep)
        # Excluded kets have zero Gram columns. Their coefficients are
        # undetermined in the null space, so their observable columns
        # must vanish as well, even for one-sided matrix elements.
        restricted = None if rows is None else jnp.where(keep[:, None, :], rows, 0)
        return block.seed_term(betas, rtol=rtol, atol=rtol, evaluate_spectrum=evaluate_spectrum,
                               linear_rows=restricted)

    trace, ranks = jax.lax.map(evaluate, selected)
    return trace, ranks, matrix.casimir_error()


@partial(jax.jit, static_argnames=("particles", "grids", "real_dt", "imag_dt", "substeps",
                                  "exchange_steps", "rtol", "chunk_size", "evaluate_spectrum", "scaled"))
def transition_trace(
    H: Hubbard, masks: Array, multiplicities: Array, translations: Array, betas: Array, *,
    particles: int, grids: tuple[SnapshotGrid, ...], exchange_bonds: Array | None = None,
    characters: Array | None = None,
    linear_rows: SpinProductRows | None = None,
    extra: SpinScalar | None = None,
    real_dt: float = .05, imag_dt: float = .1, substeps: int = 4, exchange_steps: int | tuple[int, ...] = 5,
    rtol: float = 1e-10, chunk_size: int | None = None, evaluate_spectrum=None, scaled: bool = False,
) -> tuple[Trace | ScaledTrace, Array, Array]:
    r"""Stream the terms of a spin-resolved trace at fixed particle number.

    Pass one pair of bit masks or two rows of binary occupations per
    representative, in down and up order, for the least polarized spin
    populations. The latter representation also works on lattices larger
    than the integer word size. The weights are occupation multiplicities
    or importance factors, without a spin factor. Trailing zero weights allow
    padding to a common shape across batches. Return the `Trace`, mean
    total rank across seeds weighted by multiplicity, and the maximum
    spin sum rule error. See `transition_term` for the order of moments
    and the optional extra observables `extra` or `linear_rows`.
    With `scaled=True` return a `ScaledTrace` for further summation.
    """
    shape = (multiplicities.size, 2)
    if (masks.shape not in (shape, (*shape, H.hopping.shape[0])) or multiplicities.ndim != 1
            or not masks.shape[0] or betas.ndim != 1):
        raise ValueError("Provide occupations, multiplicities and a vector of inverse temperatures.")
    if masks.ndim == 2 and H.hopping.shape[0] > 8 * masks.dtype.itemsize:
        raise ValueError("Supply two occupation rows when a mask cannot represent all sites.")
    down = particles//2
    labels = jnp.arange(H.hopping.shape[0])

    def evaluate(i):
        occupations = masks[i] if masks.ndim == 3 else (masks[i, :, None] >> labels) & 1
        term, ranks, check = transition_term(
            H, occupations, translations, betas, down=down, up=particles-down,
            grids=grids, exchange_bonds=exchange_bonds, real_dt=real_dt, imag_dt=imag_dt,
            substeps=substeps, exchange_steps=exchange_steps, rtol=rtol, chunk_size=chunk_size,
            evaluate_spectrum=evaluate_spectrum, characters=characters, linear_rows=linear_rows, extra=extra,
        )
        w = multiplicities[i].astype(term.log_z.dtype)
        return ScaledTrace.from_trace(term, w), ranks.sum(axis=1)*w, check

    def combine(i, previous):
        old, counts, check = previous
        term, ranks, error = evaluate(i)
        return old.add(term), counts + ranks, jnp.maximum(check, error)

    size = jnp.count_nonzero(multiplicities)
    tr, ranks, error = jax.lax.fori_loop(1, size, combine, evaluate(0))
    return tr if scaled else tr.normalize(), ranks / multiplicities.sum(), error


def transition_batches(
    H: Hubbard, masks, multiplicities, translations: Array, betas: Array, *, batch_size: int,
    **kwargs,
) -> tuple[Trace, Array, Array]:
    r"""Evaluate `transition_trace` on successive batches of host occupations.

    The arguments and return values agree with `transition_trace`. Use
    strictly positive multiplicities without padding. `batch_size` sets
    the number of seeds per transfer and `chunk_size` the number of
    simultaneous matrix elements within a seed. Ranks are averaged
    with the original multiplicities, independently of temperature.
    """
    def evaluate(samples, weights, count):
        trace, rank, error = transition_trace(H, samples, weights, translations, betas, scaled=True, **kwargs)
        return trace, (rank * weights.sum(), error)

    def combine(a, b):
        return a[0] + b[0], jnp.maximum(a[1], b[1])

    tr, (ranks, error) = host_trace(
        evaluate, masks, multiplicities, batch_size=batch_size, combine_aux=combine,
    )
    return tr, ranks / np.sum(multiplicities), error


def _orthonormal_columns(columns: Array, rtol: float):
    """Keep the normalized initial vector exactly, then truncate its orthogonal complement."""
    x = columns[:, :1]
    if columns.shape[1] == 1:
        return x, jnp.ones((1,), dtype=bool)
    residual = columns[:, 1:] - x @ (x.conj().T @ columns[:, 1:])
    U, s, _ = safe_svd(residual)
    keep = s**2 > rtol * jnp.maximum(s[0] ** 2, 1)
    return jnp.column_stack((x, U * keep[None, :])), jnp.append(True, keep)


def _include_tangent(basis: Array, keep: Array, velocity: Array):
    r"""Add an independent component of the initial TDVP velocity after truncation."""
    # A sufficiently dense time grid may already contain the tangent to
    # high precision. Reorthogonalize before normalizing the remainder.
    residual = velocity - basis @ (basis.conj().T @ velocity)
    residual -= basis @ (basis.conj().T @ residual)
    norm = jnp.linalg.norm(residual)
    threshold = jnp.sqrt(jnp.finfo(norm.dtype).eps) * jnp.maximum(1, jnp.linalg.norm(velocity))
    use = norm > threshold
    column = residual / jnp.where(use, norm, 1)
    return jnp.column_stack((basis, jnp.where(use, column, 0))), jnp.append(keep, use)


def _filtered_kets(basis: Array, H: Array, keep: Array, betas: Array, log_filter, form):
    r"""Eq. (14) at many inverse temperatures, with column 0 equal to the initial ket."""
    reduced = basis.conj().T @ H @ basis
    # Padded columns are zero and decoupled. Place them above the spectrum.
    ceiling = 1 + jnp.linalg.norm(reduced)
    E, C = fock.eigh(reduced + jnp.diag(ceiling * ~keep))
    active = jnp.arange(E.size) < keep.sum()
    log_weights = jnp.where(active, log_filter(jnp.where(active, E, E[0]), betas), -jnp.inf)
    scale, logs, spectral = scaled_filter_amplitudes(C[0].conj(), log_weights)
    coeffs = spectral.T
    energy = E @ (jnp.abs(coeffs) ** 2)
    projected = C @ coeffs
    if form == "symmetrized":
        _, coefficients = linear_amplitudes(C[0].conj(), log_weights)
        linear = basis @ (C @ coefficients.T)
    else:
        linear = ()
    return scale, logs, basis @ projected, basis @ (reduced @ projected), energy, linear


def _center_blocks(scales, logs, axis=None):
    r"""Express all nonempty spin or seed blocks in a common unit."""
    maximum = jnp.max(jnp.where(jnp.isneginf(logs), -jnp.inf, scales), axis=axis)
    shift = jax.lax.stop_gradient(jnp.where(jnp.isneginf(maximum), 0., maximum))
    return shift, (scales - shift) + logs


@partial(jax.jit, static_argnames=(
    "space", "grids", "real_dt", "imag_dt", "substeps", "exchange_steps", "batch_size", "log_filter",
    "retain_kets", "form", "energy_squares", "tangent",
))
def projected_trace(
    H: Hubbard, space: SpinSectorSpace, masks: Array, multiplicities: Array,
    betas: Array, observables: Array, *, grids: tuple[SnapshotGrid, ...],
    exchange_bonds: Array | None = None, spin_average: SpinAverage | None = None,
    spin_projectors: SpinProjectors | None = None,
    momenta: MomentumProjectors | None = None,
    moves: TwoStepMoves | None = None,
    real_dt: float = 0.05, imag_dt: float = 0.1, substeps: int = 4,
    exchange_steps: int | tuple[int, ...] = 5, rtol: float = 1e-10,
    batch_size: int = 1, log_filter=log_boltzmann, retain_kets: bool = False,
    form: Literal["sandwich", "symmetrized"] = "sandwich",
    energy_squares: bool = False, tangent: bool = False,
) -> Projection | FilteredKets:
    r"""Canonical trace restricted to one spin sector using individual projected Hamiltonians.

    `masks` and `multiplicities` are the output of `FockOrbits.sector` for
    the fixed spin sector. Each column of `observables` is the diagonal
    of a space-group invariant observable. `exchange_bonds` has shape
    $(B,2)$ with each unoriented bond listed once. Supply `moves` from
    `TwoStepMoves.from_bonds` for two-bond extensions. The integer or tuple
    `exchange_steps` selects the branch times as in `snapshot_branches`. Every grid reuses
    prefixes of the longest trajectories, with `substeps` Runge–Kutta
    steps per snapshot interval. `rtol` is the relative Gram eigenvalue
    cutoff on the complement of the initial ket, with an absolute floor
    also equal to `rtol`. If supplied, `spin_average` appends the rotated
    microscope moments before the energy and leakage columns.
    The trace has shape `(grids, temperatures, ...)`. For a positive
    spectral filter in place of Boltzmann weights, set `log_filter` to a
    function of the energies and the second input vector, with the energy
    axis last. For instance, for `CosineFilter.log_weights`, pass the
    desired energy centres as `betas`.

    With `form="symmetrized"` evaluate the real part of
    $\langle x|A f(H_{V_x})|x\rangle$ instead of the default
    $\langle x|\sqrt{f(H_{V_x})} A \sqrt{f(H_{V_x})}|x\rangle$.
    The seed, weight and projected energy are the same in both forms.
    A seed-dependent span can change the other observables. The
    symmetrized functional need not be positive. Normalization and
    leakage diagnostics in both forms refer to the square-root ket.

    With `energy_squares=True` append the second moments
    $\|\Pi_x H\psi_x\|^2$ and $\|H\psi_x\|^2$ immediately before the
    energy and leakage columns. Here $\Pi_x$ projects onto the retained
    space and $\psi_x$ is the normalized square-root ket. For
    `form="symmetrized"` also append $\mathrm{Re}\langle Hx|Hz\rangle$
    in third position, where $z=f(H_{V_x})x/\langle x|f(H_{V_x})|x\rangle$.
    In a canonical trace subtract the square of the mean total energy
    after pooling the seeds. Only the first resulting variance equals
    $\partial_\beta^2\log Z$ for a Boltzmann filter on fixed spans.

    `tangent=True` includes the imaginary-time Slater tangent at the
    occupation seed. The interaction acts diagonally there. Consequently
    $\dot x=-(H-\langle H\rangle_x)x$, and including it makes the
    symmetrized second moment agree with the compressed one. In each
    occupied symmetry block append its orthogonal remainder after
    singular-value truncation when the norm exceeds
    $\sqrt{\epsilon_{\rm mach}}\max(1,\|\dot x_{\rm block}\|)$.

    With `spin_projectors`, use only the sector $M=0$ or $1/2$. Both
    the Hamiltonian and observables must be spin scalars. To measure
    spin components, supply zero diagonal columns and use `spin_average`.
    The seed $x$ then contributes a trace term for each spin $S$ in
    $P^S_{MM}V_x$ with initial mass $(2S+1)\|P^S_{MM}x\|^2$. The
    rank and number of columns sum over its occupied spin blocks, and
    the means use multiplicities in the chosen magnetic sector.
    If `momenta` is supplied, resolve each such block once more with
    the lattice momentum projectors. All measured operators must then
    commute with translations. The momentum sum requires no extra
    degeneracy factor.

    For one spin-resolved grid and one filter parameter, `retain_kets=True`
    returns `FilteredKets` instead. Their `mixture` method reconstructs the
    positive density matrix in the space of spin multiplets. Its storage
    grows quadratically with the dimension of the magnetic sector.
    """
    if betas.ndim != 1 or not betas.size or batch_size < 1:
        raise ValueError("Provide a nonempty parameter vector and positive batch size.")
    if masks.shape != (multiplicities.size, 2) or multiplicities.ndim != 1:
        raise ValueError("Each occupation pair requires one multiplicity.")
    if not grids or not masks.shape[0] or observables.ndim != 2 or observables.shape[0] != space.dim:
        raise ValueError("Provide grids, Fock representatives and the observable diagonals.")
    if any(grid.exchange for grid in grids):
        if exchange_bonds is None or exchange_bonds.ndim != 2 or exchange_bonds.shape[1] != 2:
            raise ValueError("Exchange requires an array of hopping bonds.")
    else:
        exchange_bonds = jnp.empty((0, 2), dtype=jnp.int32)
    if any(g.two_hops or g.double_exchange for g in grids) and moves is None:
        raise ValueError("Provide two-step moves for the requested subspace.")
    if spin_projectors is not None and (
        space.n_up - space.n_dn not in (0, 1) or spin_projectors.order.size != space.dim
    ):
        raise ValueError("Spin projectors require the matching M=0 or M=1/2 space.")
    if momenta is not None and (spin_projectors is None or momenta.characters.shape[0] != space.n_sites):
        raise ValueError("Supply the spin resolution and all momenta of the same cell.")
    if retain_kets and energy_squares:
        raise ValueError("Request the filtered kets or the second moments separately.")
    if retain_kets and (spin_projectors is None or len(grids) != 1 or betas.size != 1):
        raise ValueError("Retain kets for one grid, one filter parameter and resolved spin.")
    if form not in ("sandwich", "symmetrized") or (retain_kets and form != "sandwich"):
        raise ValueError("Use sandwich or symmetrized moments. Retained kets require the sandwich form.")
    real = max(g.real for g in grids)
    imag = max(g.imag for g in grids)
    operator = fock.compile_operator(H, space, mode="matvec")

    def filter_span(V, active):
        # Factor once for all nested subspaces. Only the small R factor
        # and the associated Hamiltonian need to be projected per grid.
        if active.size:
            use = active > 0 if any(g.transport for g in grids) else active == 1
            V = V.at[:, -active.size:].multiply(use[None])
        Q, R = jnp.linalg.qr(V, mode="reduced")
        HQ = jax.lax.map(operator.matvec, Q.T, batch_size=min(Q.shape[1], 4)).T

        h = Q.conj().T @ HQ
        if tangent:
            velocity = R[:, 1]
            R = jnp.column_stack((R[:, :1], R[:, 2:]))

        def evaluate(grid):
            parts = [R[:, :grid.real + 1], R[:, 1 + real:1 + real + grid.imag]]
            size = 1 + grid.real + grid.imag
            if grid.exchange:
                use = (
                    (active == 1) | ((active == 2) & grid.transport)
                    | ((active == 3) & grid.two_hops) | ((active == 4) & grid.double_exchange)
                )
                parts.append(R[:, 1 + real + imag:] * use[None])
                size += use.sum()
            U, keep = _orthonormal_columns(jnp.column_stack(parts), rtol)
            if tangent:
                U, keep = _include_tangent(U, keep, velocity)
                size += 1
            return (*_filtered_kets(U, h, keep, betas, log_filter, form), keep.sum(), jnp.asarray(size))

        scale, logs, a, b, energy, linear, rank, size = jax.tree.map(
            lambda *xs: jnp.stack(xs), *(evaluate(g) for g in grids)
        )
        # Lift the filtered kets only once. Q is a tall matrix in a large sector.
        psi = Q @ a
        if retain_kets:
            return scale[0, 0], logs[0, 0], psi[0, :, 0]
        probability = jnp.abs(psi) ** 2
        action = HQ @ a
        leakage = (jnp.abs(action - Q @ b) ** 2).sum(axis=1)
        if form == "symmetrized":
            bra = V[:, 0]
            psi = Q @ linear
            products = (bra.conj()[None, :, None] * psi).real
            # Evaluate the one-sided energy independently of the spectral
            # first moment so the two traces can be checked against each other.
            energy = jnp.einsum("d,db,gbt->gt", bra.conj(), HQ, linear).real
        else:
            bra = None
            products = probability
        moments = products.swapaxes(1, 2) @ observables
        if spin_average is not None:
            flat = psi.swapaxes(1, 2).reshape(-1, space.dim)
            rotated = jax.lax.map(
                lambda v: spin_average.moments(v, bra), flat, batch_size=min(8, flat.shape[0])
            )
            moments = jnp.concatenate((moments, rotated.reshape(*energy.shape, -1)), axis=-1)
        if energy_squares:
            squares = [(jnp.abs(b)**2).sum(axis=1), (jnp.abs(action)**2).sum(axis=1)]
            if form == "symmetrized":
                # Apply the full H to the seed and the filtered ket.
                # Squaring Q†HQ would omit paths that leave the span.
                initial = HQ @ R[:, 0]
                squares.append(jnp.einsum("d,gdt->gt", initial.conj(), HQ @ linear).real)
            moments = jnp.concatenate((moments, jnp.stack(squares, axis=-1)), axis=-1)
        values = jnp.concatenate((moments, energy[..., None], leakage[..., None]), axis=-1)
        error = jnp.max(jnp.abs(probability.sum(axis=1) - jnp.isfinite(logs)), axis=-1)
        return scale, logs, values, rank, size, error

    def sample(pair):
        V, active = _snapshot_vectors(
            H, space, pair, exchange_bonds, real, imag, real_dt, imag_dt, substeps, exchange_steps,
            moves, momenta, tangent,
        )
        if spin_projectors is None:
            return filter_span(V, active)
        spin = spin_projectors.spins
        if momenta is None:
            blocks = spin_projectors.apply(V)
            initial = V[:, 0]
        else:
            blocks = jax.vmap(spin_projectors.apply)(V).reshape(-1, space.dim, V.shape[-1])
            spin = jnp.tile(spin, V.shape[0])
            initial = V[:, :, 0].sum(axis=0)
        # A Fock seed with k singles has support in all spins from M to k/2.
        # Select these exactly, avoiding roundoff from zero quadrature integrals.
        present = 2 * spin <= jnp.bitwise_count(pair[0] ^ pair[1])
        first = blocks[:, :, 0]
        weight = (jnp.abs(first)**2).sum(axis=1)
        if momenta is not None:
            # A translation stabilizer can annihilate the initial determinant.
            present &= weight > jnp.finfo(weight.dtype).eps
        mass = jnp.where(present, (2 * spin + 1) * weight, 0)
        normalized = first / jnp.sqrt(jnp.where(present, weight, 1))[:, None]
        blocks = blocks.at[:, :, 0].set(jnp.where(present[:, None], normalized, initial[None]))
        # A seed with doublons can have many empty high-spin blocks.
        # Avoid their QR, Hamiltonian action and eigendecomposition.
        signature = jax.eval_shape(lambda v: filter_span(v, active), blocks[0])
        empty = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), signature)

        def filter_spin(inputs):
            use, vectors = inputs
            return jax.lax.cond(use, lambda v: filter_span(v, active), lambda _: empty, vectors)

        output = jax.lax.map(filter_spin, (present, blocks))
        if retain_kets:
            scales, logs, vectors = output
            return scales, logs + jnp.log(mass), vectors
        scales, logs, values, rank, size, error = output
        origin, relative = _center_blocks(scales, logs + jnp.log(mass)[:, None, None], axis=0)
        trace = weighted_trace(relative, values)
        return (origin, trace.log_z, trace.moments, present @ rank, present @ size,
                jnp.max(jnp.where(present[:, None], error, 0), axis=0))

    batch = None if batch_size == 1 else batch_size
    result = jax.lax.map(sample, masks, batch_size=batch)
    if retain_kets:
        scales, logs, vectors = result
        origin, relative = _center_blocks(scales, logs + jnp.log(multiplicities.astype(logs.dtype))[:, None])
        return FilteredKets(relative, vectors, origin)
    scales, logs, moments, rank, size, error = result
    mult = multiplicities.astype(logs.dtype)
    trace = weighted_trace(scales, moments, log_measure=logs + jnp.log(mult)[:, None, None])
    return Projection(
        trace, rank.min(axis=0), rank.max(axis=0),
        mult @ rank / mult.sum(), mult @ size / mult.sum(), error.max(axis=0),
    )


@partial(jax.jit, static_argnames=("space",))
def exact_levels(H: Hubbard, space: SpinSectorSpace, observables: Array):
    r"""Energies and diagonal moments in every eigenstate of a small magnetic sector.

    The input observables are diagonal in Fock space. Each column gives
    one observable and each output row corresponds to one eigenstate.
    """
    energy, vectors = fock.eigh(fock.compile_operator(H, space, mode="dense"))
    return energy, (jnp.abs(vectors)**2).T @ observables


@partial(jax.jit, static_argnames=("space", "log_filter"))
def exact_trace(
    H: Hubbard, space: SpinSectorSpace, betas: Array, observables: Array, *, log_filter=log_boltzmann,
) -> Trace:
    r"""Full Gibbs trace in a small spin sector by `fock.eigh`.

    Each column of `observables` is an occupation-basis diagonal. The last
    returned column gives total energy. Storage scales as the square of
    the spin-sector dimension. The contract for `log_filter` is the same
    as for `projected_trace`.
    """
    E, moments = exact_levels(H, space, observables)
    values = jnp.column_stack((moments, E))
    return weighted_trace(log_filter(E, betas).T, values[:, None, :])


__all__ = [
    "Projection", "SnapshotGrid", "SpinAverage", "SpinProjectors", "MomentumProjectors", "TwoStepMoves",
    "FilteredKets", "SpinMixture", "translation_sectors", "trace_norm", "charge_squares",
    "exchange_permutations", "microscope_rows", "microscope_polynomials", "snapshot_branches",
    "transition_term", "transition_trace", "transition_batches",
    "occupation_observables", "diamond_witnesses", "projected_trace", "exact_levels", "exact_trace",
]
