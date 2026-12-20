r"""Noncollinear Slater resolutions of the canonical Hubbard trace.

At site $i$, choose an orthonormal pair $\chi_i,\chi_i^\perp$ in spin space.
Together with the vacuum and doublon they give a local Fock basis. Taking
all products with $N$ fermions resolves the canonical identity irrespective
of these choices. Replacing the exact evolution by imaginary-time Slater
TDVP, as in Eq. (13) of [Cruz, Cirac and Wild](https://arxiv.org/abs/2611.19313),
introduces a dependence on the local axes. We average over a common spin
rotation by measuring $\frac43\langle\mathbf S_i\cdot\mathbf S_j\rangle$.

The projector is $P_{ab}=\langle c_b^\dagger c_a\rangle$, with all down
orbitals preceding the up orbitals. Energies are total, without a shift.
"""

from functools import lru_cache
from math import comb, perm

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian.fermions import slater_norm_path
from ..observable import microscope
from ..observable.thermal import ScaledTrace, Trace, stream_trace
from ..operator.hubbard import Hubbard
from .hubbard_thermal import FockOrbits, Neighborhood


def _permutations(orbits, H):
    hop = np.asarray(H.hopping)
    if hop.shape != (orbits.n_sites, orbits.n_sites) or np.any(hop.imag):
        raise ValueError("Pairing time-reversed seeds requires real hopping.")
    perms = orbits.permutations
    interaction = np.broadcast_to(np.asarray(H.U), (orbits.n_sites,))
    if np.any(hop[perms[:, :, None], perms[:, None, :]] != hop) or np.any(
        interaction[perms] != interaction
    ):
        raise ValueError("The Hamiltonian breaks the proposed orbit symmetry.")
    return perms


def check_resolution(spinors: Array, orbits: FockOrbits, H: Hubbard) -> None:
    r"""Check that the chosen axes allow the canonical orbit reduction.

    For real hopping an orthogonal transformation of all Bloch vectors
    preserves the flow and scalar observables. A proper rotation acts by
    a common spin unitary. A reflection also uses time reversal, which
    interchanges the two local occupations at every site. Equal Gram
    matrices certify existence of the orthogonal transformation. Use the
    orbits of the given Hamiltonian and average over symmetry-equivalent
    bonds. This host-side check precedes the compiled trace.
    """
    chi = np.asarray(spinors) * 1.0
    if chi.shape != (orbits.n_sites, 2):
        raise ValueError("Provide one two-component spinor per lattice site.")
    overlap = np.abs(chi @ chi.conj().T) ** 2
    tol = 32 * np.finfo(overlap.dtype).eps
    if not np.allclose(overlap.diagonal(), 1, atol=tol, rtol=0):
        raise ValueError("The spinors must have unit norm.")
    perms = _permutations(orbits, H)
    transformed = overlap[perms[:, :, None], perms[:, None, :]]
    if not np.allclose(transformed, overlap, atol=tol, rtol=0):
        raise ValueError("The local spin axes break the proposed orbit symmetry.")


def local_frame(q: int) -> np.ndarray:
    r"""Unit spinors with equal weights $2/q$ resolving the local one-particle space.

    The Bloch vectors form an antipodal pair, a planar trine, a regular
    tetrahedron, or the vertices of a regular octahedron. For the last
    choice consecutive pairs are antipodal.
    """
    if q == 2:
        return np.eye(2)
    if q == 3:
        angles = np.arange(3) * np.pi / 3
        return np.column_stack((np.cos(angles), np.sin(angles)))
    if q == 4:
        roots = np.exp(2j * np.pi * np.arange(3) / 3)
        return np.vstack(
            ([1, 0], np.column_stack((np.ones(3) / np.sqrt(3), roots * np.sqrt(2 / 3))))
        )
    if q == 6:
        transverse = np.column_stack((np.ones(4), [1, -1, 1j, -1j]))
        return np.vstack((np.eye(2), transverse / np.sqrt(2)))
    raise ValueError("Choose 2, 3, 4 or 6 spin directions.")


@lru_cache(maxsize=32)
def _spin_labels(m, q):
    """Represent assignments up to permutations of directions or signed axes."""
    signs = 2 if q == 6 else 1
    labels = np.zeros((1, m), dtype=np.int8)
    used = np.zeros(1, dtype=int)
    for i in range(m):
        # A new axis must be the first unused one, with positive sign.
        rows, choices = np.nonzero(np.arange(q) <= signs * used[:, None])
        labels = labels[rows]
        labels[:, i] = choices
        used = np.maximum(used[rows], choices // signs + 1)
    sizes = np.array([perm(q // signs, k) * signs**k for k in range(q // signs + 1)])
    return labels, sizes[used]


def _label_orbits(m, q, permutations):
    """Reduce spin assignments by the subgroup stabilizing each set of charges."""
    labels, sizes = _spin_labels(m, q)
    if len(permutations) == 1 or m < 2:
        return labels, sizes
    i, j = np.triu_indices(m, 1)
    width = 2 if q == 6 else 1
    shifts = np.arange(len(i), dtype=np.uint64) * width

    def gram_code(order):
        # The pairwise scalar products characterize the orbit of the spin labels.
        a, b = labels[:, order[i]], labels[:, order[j]]
        relation = (a == b).astype(np.uint8)
        if q == 6:
            relation += a // 2 == b // 2
        return relation @ (np.uint64(1) << shifts)

    code = gram_code(np.arange(m))
    keep, fixed = np.ones(len(labels), dtype=bool), np.zeros(len(labels), dtype=int)
    for order in permutations:
        image = gram_code(order)
        keep &= code <= image
        fixed += code == image
    return labels[keep], sizes[keep] * (len(permutations) // fixed[keep])


def independent_resolution(
    H: Hubbard,
    orbits: FockOrbits,
    particles: int,
    q: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Orbit representatives for independent spin directions at singly occupied sites.

    Each assignment on $m$ singly occupied sites has measure $(2/q)^m$.
    The vacuum and doublon have unit measure. First reduce the disjoint
    masks for singles and doublons by spatial symmetry, then reduce the
    directions from `local_frame` by common spin transformations and the
    remaining site symmetries. The observables must respect both groups.
    The compact code for the Gram matrix uses one bit per pair of singles
    for $q=2,3,4$ and two bits for $q=6$.

    Return masks with shape $(B,2)$, positive weights including multiplicity
    and spinors with shape $(B,L,2)$, for input to `batched_trace`. Each
    single occupies its first spinor. The two masks label local occupations,
    irrespective of the projections of the physical spins on a common axis.
    """
    frame = local_frame(q)
    L = orbits.n_sites
    if not 0 <= particles <= 2 * L:
        raise ValueError("Invalid particle number.")
    if comb(min(particles, 2 * L - particles), 2) * (2 if q == 6 else 1) > 64:
        raise ValueError("The spin Gram matrix needs more than 64 bits.")
    perms = _permutations(orbits, H)
    masks, weights, spinors = [], [], []
    for d in range(max(0, particles - L), particles // 2 + 1):
        m = particles - 2 * d
        pairs, sizes = orbits.sector(m, d)
        total = 0
        for (one, two), size in zip(pairs, sizes, strict=True):
            if one & two:
                continue
            stabilizer = (orbits.images[:, one] == one) & (orbits.images[:, two] == two)
            sites = np.flatnonzero((one >> np.arange(L)) & 1)
            order = np.searchsorted(sites, perms[stabilizer][:, sites])
            labels, multiplicity = _label_orbits(m, q, order)
            assignment = np.zeros((len(labels), L), dtype=int)
            assignment[:, sites] = labels
            spinors.append(frame[assignment])
            masks.append(np.tile([one | two, two], (len(labels), 1)))
            weights.append(size * multiplicity * (2 / q) ** m)
            total += int(size) * int(multiplicity.sum())
        if total != comb(L, m) * comb(L - m, d) * q**m:
            raise ArithmeticError("Incomplete independent spin resolution.")
    return np.concatenate(masks), np.concatenate(weights), np.concatenate(spinors)


def seed_projector(occupations: Array, spinors: Array) -> Array:
    r"""Return the full projector of a product of local Slater determinants.

    For occupations $(a_i,b_i)$ in a binary array of shape $(2,L)$ and
    unit spinors of shape $(L,2)$ the local block is
    $b_i I_2+(a_i-b_i)\chi_i\chi_i^\dagger$. A double occupation gives
    $I_2$ regardless of the spin axis. The result has shape $(2L,2L)$.
    """
    spinors = jnp.asarray(spinors, dtype=jnp.result_type(spinors, 1.0))
    if spinors.ndim != 2 or spinors.shape[1] != 2 or occupations.shape != spinors.T.shape:
        raise ValueError("Expected (2,L) occupations and (L,2) spinors.")
    down, up = jnp.asarray(occupations, dtype=spinors.real.dtype)
    a, b = spinors.T
    occupation = up + (down - up) * (a * a.conj()).real
    coherence = (down - up) * a * b.conj()
    d, u = jnp.diag(occupation), jnp.diag(down + up - occupation)
    du = jnp.diag(coherence)
    return jnp.block([[d, du], [du.conj(), u]])


def _blocks(P: Array):
    if P.ndim != 2 or P.shape[0] != P.shape[1] or P.shape[0] % 2:
        raise ValueError("Expected a square spin-orbital projector on 2L modes.")
    L = P.shape[0] // 2
    return jnp.stack((P[:L, :L], P[L:, L:])), P[:L, L:]


def energy_and_field(H: Hubbard, P: Array) -> tuple[Array, Array]:
    r"""Total energy and Hermitian field for a Slater projector with spin coherence.

    The interaction is $\sum_i U_i\det P_{ii}$, with $P_{ii}$ the two by
    two block at site $i$. Relative to separate spin blocks the energy
    correction is $-\sum_i U_i |P_{i\downarrow,i\uparrow}|^2$.
    """
    diagonal, off = _blocks(P)
    energy, (down, up) = H.projector_energy_and_field(diagonal)
    coherence = jnp.diag(off)
    exchange = -H.U * coherence
    h = jnp.block([[down, jnp.diag(exchange)], [jnp.diag(exchange.conj()), up]])
    return energy + jnp.vdot(coherence, exchange).real, h


def spin_correlations(P: Array) -> Array:
    r"""Return $\frac43\langle\mathbf S_i\cdot\mathbf S_j\rangle$ for all site pairs.

    Put $B_{ij}=P_{i\downarrow,j\uparrow}$. Wick contraction adds
    $(4\,\mathrm{Re}\,B_{ii}B_{jj}^*+|B_{ij}|^2+|B_{ji}|^2)/3$ to the
    result for the spin-diagonal blocks. The diagonal is the probability
    of single occupation. Average this raw moment before subtracting any
    disconnected piece.
    """
    diagonal, off = _blocks(P)
    indices = jnp.arange(off.shape[0])
    base = microscope.spin_pair(diagonal, indices[:, None], indices, isotropic=True)
    b = jnp.diag(off)
    direct = (b[:, None] * b.conj()).real
    exchange = (off * off.conj()).real
    return base + (4 * direct + exchange + exchange.T) / 3


def slater_moments(H: Hubbard, P: Array, sites: Neighborhood, particles: Array) -> Array:
    r"""Rotationally averaged bond and staggered moments of one noncollinear Slater state.

    The entries are the correlations for `sites.bonds`, single occupancy,
    the staggered peak including the origin, total energy, the squared
    Frobenius defect $\|P^2-P\|_F^2$ and squared error in particle number
    relative to `particles`.
    """
    ids = jnp.arange(H.hopping.shape[0])
    corr = spin_correlations(P)
    bonds = corr[ids[:, None], sites.bonds].mean(axis=(-2, -1))
    peak = sites.signs @ corr @ sites.signs / ids.size
    energy, _ = energy_and_field(H, P)
    defect = P @ P - P
    diagnostics = jnp.stack(
        (
            jnp.diag(corr).mean(),
            peak,
            energy,
            jnp.vdot(defect, defect).real,
            (jnp.trace(P).real - particles) ** 2,
        )
    )
    return jnp.concatenate((bonds, diagnostics))


@jax.jit
def batched_trace(
    H: Hubbard,
    spinors: Array,
    masks: Array,
    multiplicities: Array,
    steps: Array,
    sites: Neighborhood,
    batches: Array,
    *,
    counts=None,
) -> Trace:
    r"""Canonical trace in local spin frames with imaginary-time Slater TDVP.

    Each seed is the pair of occupation masks for $\chi_i,\chi_i^\perp$.
    Either use common spinors of shape $(L,2)$ or supply a separate frame
    per seed with shape `(capacity, batch_size, L, 2)`.
    The input shapes are `(capacity, batch_size, 2)` for masks and
    `(capacity, batch_size)` for multiplicities. Zero multiplicities pad
    the final active batch. When using `FockOrbits.canonical`, call
    `check_resolution` first. The times are successive $\beta/2$ values
    specified via `dynamics.substeps`, excluding the initial time.

    The columns are the rotation-averaged correlations of `sites.bonds`,
    the single-occupation probability, the staggered structure factor
    per site, the total energy, and the mean squared Frobenius defect
    $\|P^2-P\|_F^2$ and squared particle-number error.
    """
    ids = jnp.arange(H.hopping.shape[0])
    axes = jnp.asarray(spinors, dtype=jnp.result_type(H.hopping, spinors))
    if multiplicities.ndim != 2 or masks.shape != (*multiplicities.shape, 2):
        raise ValueError("Provide two masks and one multiplicity per seed in each batch.")
    if axes.shape not in ((ids.size, 2), (*multiplicities.shape, ids.size, 2)):
        raise ValueError("Provide one spin frame for all seeds or a frame per seed.")

    def field(p):
        return energy_and_field(H, p)

    def term(seed):
        pair, chi = (seed, axes) if axes.ndim == 2 else seed
        occ = (pair[:, None] >> ids) & 1
        P = seed_projector(occ, chi)

        def observe(p):
            return slater_moments(H, p, sites, occ.sum())

        _, (logs, values) = slater_norm_path(field, P, steps, observe=observe, counts=counts)
        return logs[1:], values[1:]

    def evaluate(batch):
        pairs, sizes = batch
        return ScaledTrace.from_seeds(term, pairs, sizes.astype(axes.real.dtype))

    seeds = masks if axes.ndim == 2 else (masks, axes)
    return stream_trace(evaluate, (seeds, multiplicities), batches)
