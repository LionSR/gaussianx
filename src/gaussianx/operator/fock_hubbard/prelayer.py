r"""Exact pre-layer pullback contractions for `SpinSymmetricControlLayer`.

Holds the evaluators of $\mathrm{Tr}(\rho_0 U^\dagger O U)$ that sum over the
occupations of the control sites: the Hubbard energy
(`prelayer_hubbard_expectation`), the post-layer one-body density matrices
(`prelayer_one_body_density`), density covariances
(`prelayer_density_correlations`) and total spin (`total_spin_squared`).

The layer rotates the orbitals of each spin by a matrix $R_\sigma$ that depends on the
occupations of the control sites. For given occupations before and after $O$, the trace
factorizes into one trace for each spin, which `conditional` evaluates. The tables of one
spin species have the occupation of its own control sites on the first axis and that of the
other species on the second, so that both spins use the same code.
"""

import itertools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...transformations.fock_unitary import SpinSymmetricControlLayer
from ...vqs.composite import NonGaussian
from ...vqs.slater import CanonicalSpinSlater, SpinSlater
from ..hubbard import Hubbard
from .conditional import _conditional_density, _conditional_trace, _spin_references, _SpinReference
from .sampling import unwrap_fock_state


class PrelayerHubbardBreakdown(NamedTuple):
    r"""Term-by-term Hubbard expectation in the pre-layer frame $\mathrm{Tr}(\rho_0 U^\dagger H U)$."""

    total: Array
    onsite_control: Array
    target_hops_and_onsite: Array
    control_control_hops: Array
    control_target_hops: Array
    doublons_control: Array
    doublons_target: Array


class _Species(NamedTuple):
    """One spin species for the `C` occupations of its own control sites and those of the other species."""

    reference: _SpinReference
    rotation: Array  # (C, C, L, L)
    phase: Array | None  # (C, C)
    probability: Array  # (C,)
    density: Array  # (C, C, m, m), unnormalized, on the m free sites after the rotation


class _Tables(NamedTuple):
    """Occupations `(C, |A|)` of the control sites by increasing particle number, site indices, and the tables of both spins."""

    occupations: np.ndarray
    control: np.ndarray
    free: np.ndarray
    down: _Species
    up: _Species


def _filled_sites(control: np.ndarray, occupations: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rows of `occupations` with the same particle number `k`, and the sites `(rows, k)` that they fill.

    The rows must be ordered by particle number, so that results for the groups can be
    concatenated.
    """
    counts = occupations.sum(axis=1)
    groups = [(np.flatnonzero(counts == k), k) for k in np.unique(counts)]
    return [(rows, control[np.nonzero(occupations[rows])[1]].reshape(len(rows), k)) for rows, k in groups]


def _control_tables(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater, max_exact_control_sites: int
) -> tuple[SpinSymmetricControlLayer, _Tables]:
    """The layer of `state`, and its tables for every occupation of the control sites."""
    ref, U, _, _, _ = unwrap_fock_state(state, allowed=(SpinSymmetricControlLayer,))
    if U.n_control > max_exact_control_sites:
        raise ValueError(
            f"Exact pre-layer enumeration scales as 4^|A|; got |A|={U.n_control} > "
            f"max_exact_control_sites={max_exact_control_sites}. Use sample_joint + "
            "local_energy for large control blocks or raise max_exact_control_sites explicitly."
        )
    control, free = (np.asarray(s, dtype=np.int32) for s in (U.control_sites, U.non_control_sites))
    occupations = np.asarray(sorted(itertools.product((0, 1), repeat=len(control)), key=sum), dtype=np.int32)
    grid = np.broadcast_arrays(occupations[:, None], occupations[None])
    R_dn, R_up = U.spin_rotation_matrices_from_control(*grid)
    phase = U.phase_from_control(*grid) if U.has_phase else None

    def species(reference: _SpinReference, R: Array, chi: Array | None) -> _Species:
        densities = jax.vmap(_conditional_density, (None, 0))
        tables = [densities(reference, filled) for _, filled in _filled_sites(control, occupations)]
        probability, G = (jnp.concatenate(x) for x in zip(*tables, strict=True))
        R_free = R[..., free[:, None], free]
        density = jnp.einsum("cdij,cjk,cdlk->cdil", R_free, G, R_free.conj())
        return _Species(reference, R, chi, probability, density)

    down, up = _spin_references(ref, jnp.asarray(free))
    return U, _Tables(
        occupations,
        control,
        free,
        species(down, R_dn, phase),
        species(up, R_up.swapaxes(0, 1), None if phase is None else phase.T),
    )


def _control_bonds(t: _Tables, connected: np.ndarray | None = None) -> list[tuple[int, np.ndarray]]:
    """Bonds `(i, targets)` of every control site `i`, restricted to the pairs marked in `connected`.

    `targets` is one later control site, or all free sites: these change the occupations of the
    control sites in the same way.
    """
    groups = [
        (int(i), sites)
        for n, i in enumerate(t.control)
        for sites in (*t.control[n + 1 :, None], t.free)
    ]
    if connected is not None:
        groups = [(i, sites[connected[i, sites]]) for i, sites in groups]
    return [(i, sites) for i, sites in groups if len(sites)]


def _transitions(t: _Tables, i: int, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Occupations `(bra, ket)` that $c_i^\dagger c_j$ connects for a control site `i`, and the occupations of the control sites without `i` and `j`."""
    at_i, at_j = t.control == i, t.control == j
    ket = np.flatnonzero(np.all(t.occupations[:, at_i] == 0, axis=1) & np.all(t.occupations[:, at_j] == 1, axis=1))
    common = t.occupations[ket] * ~at_j
    bra = np.argmax(np.all(t.occupations == (common + at_i)[:, None], axis=-1), axis=1)
    return bra, ket, common


def _hop_traces(t: _Tables, own: _Species, i: int, targets: np.ndarray, flip: bool = False) -> Array:
    r"""Traces of $c_i^\dagger c_j$ over one spin species, for a control site `i`.

    The axes are the transitions `(bra, ket)` of the own control sites, the occupations of the
    other species, and the sites `j` in `targets`. The other species keeps its occupation or,
    if `flip`, makes one of the inverse transitions `(ket, bra)`.
    """
    bra, ket, common = _transitions(t, i, targets[0])
    every = np.arange(len(t.occupations))
    other_bra, other_ket = (ket, bra) if flip else (every, every)
    created = jnp.eye(own.rotation.shape[-1], dtype=own.rotation.dtype)[None, i]
    traces = []
    for rows, filled in _filled_sites(t.control, common):
        R_bra = own.rotation[bra[rows, None], other_bra]
        R_ket = own.rotation[ket[rows, None], other_ket]
        overlap = (R_bra.conj().mT @ R_ket)[:, :, None]
        destroyed = R_ket[:, :, targets, None]
        traces.append(_conditional_trace(own.reference, overlap, filled[:, None, None], created, destroyed))
    return jnp.concatenate(traces)


def _control_hops(t: _Tables, own: _Species, other: _Species, i: int, targets: np.ndarray) -> Array:
    r"""$\langle U^\dagger c_i^\dagger c_j U \rangle$ of one spin species for a control site `i` and every `j` in `targets`."""
    bra, ket, _ = _transitions(t, i, targets[0])
    # The other species keeps its occupation, but the rotation of its orbitals changes.
    overlap = other.rotation[:, bra].conj().mT @ other.rotation[:, ket]
    weight = jnp.concatenate([
        _conditional_trace(other.reference, overlap[rows], filled[:, None])
        for rows, filled in _filled_sites(t.control, t.occupations)
    ])
    if own.phase is not None:
        weight = weight * jnp.exp(1j * (own.phase[ket] - own.phase[bra])).T
    return jnp.einsum("dx,xdj->j", weight, _hop_traces(t, own, i, targets))


def _density_matrices(t: _Tables, bonds: list[tuple[int, np.ndarray]]) -> tuple[Array, Array]:
    """Density matrices of both spins after the layer, with the elements of `bonds` for the control sites."""
    n_sites = t.down.rotation.shape[-1]
    dtype = jnp.result_type(t.down.density, t.up.density, *([] if t.down.phase is None else [jnp.complex64]))
    matrices = []
    for own, other in ((t.down, t.up), (t.up, t.down)):
        P = jnp.zeros((n_sites, n_sites), dtype=dtype)
        P = P.at[t.control, t.control].add(own.probability @ t.occupations)
        P = P.at[t.free[:, None], t.free].add(jnp.einsum("d,cdij->ij", other.probability, own.density))
        for i, targets in bonds:
            row = _control_hops(t, own, other, i, targets)
            P = P.at[targets, i].add(row).at[i, targets].add(row.conj())
        matrices.append(P)
    return matrices[0], matrices[1]


def _densities(t: _Tables, own: _Species) -> Array:
    """Unnormalized densities `(C, C, L)` of one spin species on all sites after the layer."""
    n = jnp.zeros(own.rotation.shape[:3], dtype=own.probability.dtype)
    n = n.at[..., t.control].set((own.probability[:, None] * t.occupations)[:, None])
    return n.at[..., t.free].set(jnp.diagonal(own.density, axis1=-2, axis2=-1).real)


def prelayer_hubbard_expectation(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    return_breakdown: bool = False,
    edges: Array | None = None,
    max_exact_control_sites: int = 6,
) -> Array | PrelayerHubbardBreakdown:
    r"""Exact pre-layer Hubbard energy $\mathrm{Tr}(\rho_0 U_{\mathrm{sym}}^\dagger H U_{\mathrm{sym}})$ without dense Fock space.

    Evaluates transformed target/spectator hops, control-changing hops (carrying
    exact control-change overlap unitaries $R_\sigma(n_A')^\dagger R_\sigma(n_A)$
    and control phase differences $e^{i(\chi - \chi')}$), and transformed control
    & target doublons directly in the pre-layer frame for both `SpinSlater` and
    `CanonicalSpinSlater`. Scales as $O(4^{|A|} \mathrm{poly}(L))$ with
    zero dense Fock allocation on the target block $B$.

    Only the nonzero hops of the control sites are evaluated. Inside a compiled function
    the hopping matrix is not known, and `edges` of shape `(E, 2)` lists them.
    """
    layer, t = _control_tables(state, max_exact_control_sites)
    sites = np.arange(layer.n_sites)
    h = jnp.asarray(H.hopping)
    if h.shape != (len(sites), len(sites)):
        raise ValueError(f"Hubbard hopping shape {h.shape} does not match state site count {len(sites)}.")

    connected = None
    if isinstance(edges, jax.core.Tracer):
        raise ValueError("edges must be a concrete static array for prelayer_hubbard_expectation.")
    if edges is not None:
        pairs = np.asarray(edges, dtype=np.int32)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError(f"edges must have shape (E, 2), got {pairs.shape}.")
        connected = np.zeros(h.shape, dtype=bool)
        connected[pairs, pairs[:, ::-1]] = True
    elif not isinstance(H.hopping, jax.core.Tracer):
        connected = np.asarray(H.hopping) != 0

    P_dn, P_up = _density_matrices(t, _control_bonds(t, connected))
    hops = (h * (P_dn + P_up).T).real
    doublons = jnp.asarray(H.U) * jnp.einsum("cdi,dci->i", _densities(t, t.down), _densities(t, t.up))
    total = jnp.sum(hops) + jnp.sum(doublons)
    if not return_breakdown:
        return total
    control, target = np.isin(sites, layer.control_sites), np.isin(sites, layer.target_sites)
    inside, diagonal = np.add.outer(control.astype(int), control), np.eye(len(sites), dtype=bool)
    return PrelayerHubbardBreakdown(
        total=total,
        onsite_control=jnp.sum(hops, where=(inside == 2) & diagonal),
        target_hops_and_onsite=jnp.sum(hops, where=inside == 0),
        control_control_hops=jnp.sum(hops, where=(inside == 2) & ~diagonal),
        control_target_hops=jnp.sum(hops, where=inside == 1),
        doublons_control=jnp.sum(doublons, where=~target),
        doublons_target=jnp.sum(doublons, where=target),
    )


def prelayer_one_body_density(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    max_exact_control_sites: int = 6,
) -> tuple[Array, Array]:
    r"""Exact post-layer one-body density matrices `(P_dn, P_up)` evaluated in the pre-layer frame.

    Follows the `SpinSlater` / `CanonicalSpinSlater` convention
    $P_{\sigma, ji} = \langle c_{i\sigma}^\dagger c_{j\sigma} \rangle_{U \rho_0 U^\dagger}$.
    """
    _, t = _control_tables(state, max_exact_control_sites)
    return _density_matrices(t, _control_bonds(t))


def _pair_densities(t: _Tables, own: _Species) -> Array:
    r"""Unnormalized $\langle n_i n_j \rangle$ `(C, C, m, m)` of one spin species on the free sites after the layer."""
    n = jnp.diagonal(own.density, axis1=-2, axis2=-1).real
    if own.reference.x is not None:
        a, b = np.triu_indices(len(t.free), k=1)
        eye = jnp.eye(own.rotation.shape[-1], dtype=own.rotation.dtype)
        traces = []
        for n_own, R in zip(t.occupations, own.rotation, strict=True):
            # Batches of several own occupations would need gigabytes for six control sites.
            modes = jnp.stack((R[:, t.free[a]], R[:, t.free[b]]), axis=-2)
            traces.append(_conditional_trace(own.reference, eye, t.control[n_own == 1], modes, modes).real)
        pairs = jnp.zeros_like(own.density.real).at[..., a, b].set(jnp.stack(traces))
        pairs = pairs + pairs.mT
    else:
        # A Slater determinant with given occupations of some sites is a Slater determinant again.
        p = own.probability[:, None, None, None]
        possible = p > (1e-30 if p.dtype == jnp.float64 else 1e-12)
        wick = n[..., :, None] * n[..., None, :] - (own.density * own.density.conj()).real
        pairs = jnp.where(possible, wick / jnp.where(possible, p, 1.0), 0.0)
    return jnp.where(np.eye(len(t.free), dtype=bool), n[..., None], pairs)


def prelayer_density_correlations(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    max_exact_control_sites: int = 6,
) -> tuple[Array, Array, Array]:
    r"""Exact post-layer density covariances `(cov_dn, cov_up, cov_dn_up)` in the pre-layer frame.

    Returns three `(L, L)` real arrays:

    - `cov_dn[i, j]` $= \mathrm{Cov}(n_{i\downarrow}, n_{j\downarrow})$,
    - `cov_up[i, j]` $= \mathrm{Cov}(n_{i\uparrow}, n_{j\uparrow})$,
    - `cov_dn_up[i, j]` $= \mathrm{Cov}(n_{i\downarrow}, n_{j\uparrow})$,

    computed without constructing any dense Fock space on the target block $B$.
    """
    _, t = _control_tables(state, max_exact_control_sites)
    densities, means, covariances = [], [], []
    for own, other in ((t.down, t.up), (t.up, t.down)):
        n = _densities(t, own)
        mean = jnp.einsum("d,cdi->i", other.probability, n)
        of_control = jnp.einsum("d,ca,cdi->ai", other.probability, t.occupations, n)
        of_free = jnp.einsum("d,cdij->ij", other.probability, _pair_densities(t, own))
        pairs = jnp.zeros((len(mean), len(mean)), dtype=mean.dtype)
        pairs = pairs.at[t.control].set(of_control).at[:, t.control].set(of_control.T)
        pairs = pairs.at[t.free[:, None], t.free].set(of_free)
        densities.append(n)
        means.append(mean)
        covariances.append(pairs - jnp.outer(mean, mean))
    opposite = jnp.einsum("cdi,dcj->ij", *densities) - jnp.outer(*means)
    return covariances[0], covariances[1], opposite


def total_spin_squared(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    max_exact_control_sites: int = 6,
) -> Array:
    r"""Exact total spin squared $\langle S^2 \rangle$ evaluated in the pre-layer frame.

    Evaluates

    $$
    \langle S^2 \rangle
    = \frac{(N_\uparrow - N_\downarrow)^2}{4}
    + \frac{N_\uparrow + N_\downarrow}{2}
    - \sum_{i, j = 0}^{L - 1} \bigl\langle U^\dagger (c_{i\downarrow}^\dagger c_{j\downarrow})(c_{j\uparrow}^\dagger c_{i\uparrow}) U \bigr\rangle_{\rho_0}
    $$

    directly without short-circuiting on symmetry assumptions, so it independently
    verifies exact $SU(2)$ singlet invariance ($\langle S^2 \rangle = 0$) in
    `'charge'` mode and measures exact spin-symmetry breaking in `'opposite_spin'`
    mode, on both small and large lattices.
    """
    _, t = _control_tables(state, max_exact_control_sites)
    down, up = t.down, t.up
    exchange = jnp.einsum("cdij,dcji->", down.density, up.density).real
    exchange += jnp.sum((down.probability @ t.occupations) * (up.probability @ t.occupations))
    for i, targets in _control_bonds(t):
        # The down spins fill site i, from `ket` to `bra`, while the up spins empty it.
        bra, ket, _ = _transitions(t, i, targets[0])
        flips = [_hop_traces(t, own, i, targets, flip=True) for own in (down, up)]
        phase = 1.0
        if down.phase is not None:
            phase = jnp.exp(1j * (down.phase[ket[:, None], bra] - down.phase[bra[:, None], ket]))[..., None]
        exchange += 2.0 * jnp.sum((phase * flips[0] * flips[1].swapaxes(0, 1).conj()).real)
    n_dn, n_up = down.reference.n, up.reference.n
    return 0.25 * (n_up - n_dn) ** 2 + 0.5 * (n_up + n_dn) - exchange
