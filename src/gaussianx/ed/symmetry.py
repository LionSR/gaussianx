r"""Symmetry sectors of the effective Hubbard Hamiltonian on a chain or square lattice.

A symmetry carrying $k$ to $k'$ intertwines the two Hamiltonians. Thus it suffices
to solve at one momentum per star, with the star size as a multiplicity. At fixed
$k$ only its little group acts. In $C_{4v}$ all scalar characters have $r^2=+1$
for the quarter turn $r$. The conditions $r^2=-1$ and $s=+1$ for a mirror $s$
select one real row of $E$. Since $srs=r^{-1}$, the quarter turn carries this
row to the other mirror parity, with the same spectrum.

NetKet supplies the characters and the signed fermion traces. Before omitting
any sector by a ground-state theorem, check that the block dimensions satisfy
$\sum_b m_b d_b = \binom{L}{N_\downarrow}\binom{L}{N_\uparrow}$.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import replace
from functools import cache
from math import comb, prod

import numpy as np

from ..lattice import PeriodicLattice
from ..vqs.gaussian_sum import space_group_perms, translation_perms
from ..vqs.matter_backend import EffectiveHubbardHamiltonian
from ._common import canonicalize_fermion
from .netket_bridge import _require_netket, build_netket_hilbert
from .quspin_bridge import _ground_state_is_singlet
from .sectors import SymmetrySector, _generators, _mode_map, _signed_order, _spin_sectors


def _lattice_maps(lattice: PeriodicLattice, full_group: bool) -> np.ndarray:
    """Return space-group preimages in gaussianx site order, with translations first."""
    nk = _require_netket()
    extent = np.array([_signed_order(p) for p in lattice.pos_neighbors.T])
    if np.prod(extent) == lattice.n_sites:
        # Only the permutations are used. Short periodic axes can give the same
        # permutation more than once, irrespective of how bonds are counted.
        active = extent > 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", nk.errors.InitializePeriodicLatticeOnSmallLatticeWarning)
            grid = nk.graph.Grid(extent[active])
        ids = grid.id_from_position(lattice.coords[:, active])
        space = grid.space_group()
        shifts = np.argsort(ids)[space.translation_group().to_array()[:, ids]]
        if full_group:
            maps = np.argsort(ids)[space.to_array()[:, ids]]
    else:
        # Lattice.extent describes independent periods along the primitive axes.
        # Tilted cells instead have relations between the two primitive shifts.
        shifts = np.asarray(translation_perms(lattice))
        if full_group:
            # On very small quotients a bond permutation need not act linearly on
            # translations. A spatial isometry takes each primitive step to a step.
            steps = {tuple(p) for p in lattice.neighbors.T}
            maps = [
                p
                for p in np.asarray(space_group_perms(lattice))
                if all(tuple(p[step][np.argsort(p)]) in steps for step in lattice.pos_neighbors.T)
            ]
    # The row for translation by a sends site a to the origin.
    shifts = shifts[np.argsort(np.argmin(shifts, axis=1))]
    # Prefer inversion and one mirror to two mirrors at a C2v point.
    inversion = shifts[:, 0]
    if full_group:
        candidates = np.concatenate((shifts, inversion[None, :], maps))
    else:
        candidates = np.concatenate((shifts, inversion[shifts]))
    return _group(candidates).remove_duplicates().to_array()


def _invariant_maps(H, lattice, n_particles, full_group, atol):
    """Test the canonical coefficients, including both orientations of complex hopping."""
    n = lattice.n_sites
    canon = canonicalize_fermion(H, n_sites=n, spinful=True, tol=0.0)
    couplings = np.zeros((2, 2 * n, 2 * n), complex)
    hopping, density = couplings
    for i, j, v in canon.one_body:
        hopping[i, j] = v
    for i, j, v in canon.density_density:
        density[i, j] = density[j, i] = v

    def change(site_map):
        p = _mode_map(site_map, n)
        return np.max(np.abs(couplings[:, p[:, None], p] - couplings))

    if not np.isfinite(couplings).all():
        raise ValueError("Nonfinite coupling in the effective Hamiltonian.")
    maps = _lattice_maps(lattice, full_group)
    changes = np.array([change(p) for p in maps])
    if n_particles[0] == n_particles[1]:
        # A global spin exchange commutes with every spatial permutation.
        flip_change = change(-1 - np.arange(n))
        if flip_change > atol:
            raise ValueError("The effective Hubbard Hamiltonian must be invariant under spin exchange.")
        changes = np.maximum(changes, flip_change)
    keep = changes <= atol
    defect = float(changes[keep].max())
    logging.getLogger(__name__).info(
        "Retained %d of %d site maps. Maximum coupling change %.3g (%.3g over all candidates).",
        keep.sum(),
        len(maps),
        defect,
        changes.max(),
    )
    return maps[keep], np.flatnonzero(keep[:n]), defect


def _group(maps):
    from netket.utils.group import Permutation, PermutationGroup

    return PermutationGroup([Permutation(inverse_permutation_array=p) for p in maps], degree=maps.shape[1])


def _stars(lattice, maps, translations):
    """Act by conjugation on the characters of the surviving translations."""
    n = lattice.n_sites
    phases = lattice.q_grid @ lattice.coords[translations].T
    # All phases are N-th roots of unity. Several k can restrict to the same character.
    weights = np.rint(n * phases / (2 * np.pi)).astype(int) % n
    representatives = {}
    for k, row in enumerate(weights):
        representatives.setdefault(tuple(row), k)

    # NetKet's conjugacy_table[i,j] indexes g_j^{-1} g_i g_j. The translation
    # subgroup occupies the first columns and is normal even after symmetry breaking.
    if len(maps) == 1:
        conjugates = np.zeros((1, 1), dtype=int)
    else:
        try:
            conjugates = _group(maps).conjugacy_table[: len(translations)].T
        except RuntimeError as exc:
            raise ValueError("The maps within tolerance do not form a group. Reduce atol.") from exc
    seen = set()
    for k in representatives.values():
        if k in seen:
            continue
        images = weights[k, conjugates]
        star = tuple(sorted({representatives[tuple(row)] for row in images}))
        seen.update(star)
        little = maps[np.all(images == weights[k], axis=1)]
        yield star if len(translations) > 1 else (), little, np.exp(-1j * phases[k])


def _real_row(maps, chi):
    r"""The elements with $|\chi(g)|=2$ act by scalars. Adjoin a mirror with sign +1."""
    scalar = np.isclose(np.abs(chi), 2)
    # For E the scalar subgroup consists of the translations and their products
    # with the half turn. Its character is chi/2, in particular -1 on the half turn.
    # A translated mirror can survive even if the mirror through the origin does not.
    mirrors = [p for p in maps[~scalar] if np.array_equal(p[p], maps[0])]
    if not mirrors or 4 * scalar.sum() != len(maps):
        raise ValueError("This little group has no real mirror row of the required dimension.")
    mirror = min(mirrors, key=lambda p: p[0] != 0)
    return maps[scalar], chi[scalar] / 2, (tuple(mirror.tolist()), 0)


def _point_label(lattice, p, order, q, i):
    """Distinguish inversion from a mirror fixing a generic momentum."""

    def inverts(g):
        return np.array_equal(g[lattice.pos_neighbors], lattice.neg_neighbors[g])

    if order == 2:
        return f" {'p' if inverts(p) else 's'}={'+-'[q]}"
    if order == 4 and inverts(p[p]):
        return f" r={('+', '-i', '-', '+i')[q]}"
    return f" g{i}={q}/{order}"


def _little_rows(lattice, maps, momentum):
    """Restrict NetKet's little-group characters to the chosen translation character."""
    m = len(momentum)
    if len(maps) == m:
        characters = [momentum]
    else:
        table = _group(maps).character_table()
        characters = table[np.all(np.isclose(table[:, :m], table[:, :1] * momentum), axis=1)]
    generators = _generators(maps, m)
    for chi in characters:
        dim = round(chi[0].real)
        group, gens = maps, generators
        if dim == 2:
            group, chi, mirror = _real_row(maps, chi)
            gens = _generators(group, m)
        blocks = []
        label = ""
        for i, order in gens:
            p = group[i]
            q = round(-order * np.angle(chi[i]) / (2 * np.pi)) % order
            blocks.append((tuple(p.tolist()), q))
            if i >= m and dim == 1:
                label += _point_label(lattice, p, order, q, i)
        if dim == 2:
            blocks.append(mirror)
            label = " E"
        yield tuple(blocks), label, dim


def _dimensions(sectors, n_sites, n_particles):
    """Evaluate the trace of each character projector once per signed permutation."""
    from netket.operator.permutation import PermutationOperatorFermion
    from netket.utils.group import Permutation

    hilbert = build_netket_hilbert(kind="fermion", n_sites=n_sites, n_particles=n_particles)

    @cache
    def trace(p):
        # NetKet cannot infer compatibility with an empty or full spin species.
        # These maps preserve the species or exchange two equally populated ones.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The Hilbert space contains a spin sector that is")
            return PermutationOperatorFermion(hilbert, Permutation(permutation_array=p)).trace()

    for sector in sectors:
        character = sector._character(n_sites)
        value = sum(chi.conjugate() * trace(p) for p, chi in character.items()) / len(character)
        dimension = round(value.real)
        if dimension < 0 or abs(value - dimension) > 1e-6:
            raise ValueError(f"Invalid projector trace {value} in {sector.name!r}.")
        if dimension:
            yield replace(sector, dimension=dimension)


def plan(
    H_eff: EffectiveHubbardHamiltonian,
    *,
    n_particles: tuple[int, int],
    lattice: PeriodicLattice,
    full_group: bool = False,
    unique_ground: bool = False,
    atol: float = 1e-12,
) -> tuple[SymmetrySector, ...]:
    r"""List nonempty QuSpin blocks for the current effective Hubbard couplings.

    Parameters
    ----------
    H_eff : EffectiveHubbardHamiltonian
        Spin-independent hopping, fields and density couplings.
    n_particles : tuple[int, int]
        Fixed $(N_\downarrow,N_\uparrow)$, in this order.
    lattice : PeriodicLattice
        Chain or periodic square lattice, including tilted supercells.
    full_group : bool
        Use all surviving geometric symmetries. The default tests translations,
        inversion and spin exchange only.
    unique_ground : bool
        A unique ground state spans a one-dimensional representation. Keep only
        even-spin blocks of multiplicity one. Raises unless the backend can prove
        uniqueness at half filling by its singlet criterion.
    atol : float
        Maximum absolute change of a canonical coefficient under an accepted map.

    Returns
    -------
    tuple[SymmetrySector, ...]
        Pass as `sectors` to `QuSpinEDBackend`. Recompute when the couplings change.
        Each sector carries the maximum coupling change over all retained symmetries.
    """
    n = lattice.n_sites
    if lattice.dim not in (1, 2):
        raise ValueError("Expected a chain or a two-dimensional square lattice.")
    if not isinstance(H_eff, EffectiveHubbardHamiltonian):
        raise TypeError("plan requires an EffectiveHubbardHamiltonian.")
    if (
        not isinstance(n_particles, tuple)
        or len(n_particles) != 2
        or any(not isinstance(x, (int, np.integer)) or not 0 <= x <= n for x in n_particles)
    ):
        raise ValueError(f"Invalid spin populations {n_particles} for {n} sites.")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative.")
    maps, translations, defect = _invariant_maps(H_eff, lattice, n_particles, full_group, atol)
    if unique_ground and not _ground_state_is_singlet(H_eff, *n_particles):
        raise ValueError("The sufficient conditions for a unique singlet ground state are not satisfied.")
    sectors = (
        sector
        for star, little, momentum in _stars(lattice, maps, translations)
        for blocks, label, rows in _little_rows(lattice, little, momentum)
        for sector in _spin_sectors(lattice, *n_particles, star, blocks, label, rows)
    )
    result = tuple(_dimensions(sectors, n, n_particles))
    dim = sum(s.dimension * s.multiplicity for s in result)
    expected = prod(comb(n, x) for x in n_particles)
    if dim != expected:
        raise ValueError(f"Weighted block dimensions add up to {dim}, expected {expected}.")
    return tuple(
        replace(s, max_coupling_change=defect, requires_singlet=unique_ground)
        for s in result
        if not unique_ground or (s.multiplicity == 1 and s.spin_parity != 1)
    )


__all__ = ["plan"]
