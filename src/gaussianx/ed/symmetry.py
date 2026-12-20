r"""Symmetry sectors of the effective Hubbard Hamiltonian on a chain or square lattice.

A symmetry carrying $k$ to $k'$ intertwines the two Hamiltonians. Thus it suffices
to solve at one momentum per star, with the star size as a multiplicity. At fixed
$k$ only its little group acts. In $C_{4v}$ all scalar characters have $r^2=+1$
for the quarter turn $r$. The conditions $r^2=-1$ and $s=+1$ for a mirror $s$
select one real row of $E$. Since $srs=r^{-1}$, the quarter turn carries this
row to the other mirror parity, with the same spectrum.

NetKet supplies the space groups of regular grids, the characters and the signed
fermion traces. Before omitting any sector by a ground-state theorem, check that
the block dimensions satisfy
$\sum_b m_b d_b = \binom{L}{N_\downarrow}\binom{L}{N_\uparrow}$.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import replace
from functools import cache
from math import comb, prod

import numpy as np

from ..lattice import PeriodicLattice, space_group_perms, translation_perms
from ..vqs.matter_backend import EffectiveHubbardHamiltonian
from .sectors import (
    SymmetrySector,
    _generators,
    _ground_state_is_singlet,
    _sector_couplings,
    _signed_order,
    _spin_sectors,
)


def _require_netket():
    """Import `netket`, which `plan` uses for group tables, or raise an install instruction."""
    try:
        import netket as nk
    except ImportError as exc:
        raise ImportError(
            "netket is required for gaussianx.ed.plan; install the optional 'quspin' extra "
            "(`uv pip install -e '.[quspin]'`), which includes it."
        ) from exc
    return nk


def _lattice_maps(lattice: PeriodicLattice) -> np.ndarray:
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
        shifts = np.argsort(ids)[grid.translation_group().to_array()[:, ids]]
    else:
        # Lattice.extent describes independent periods along the primitive axes.
        # Tilted cells instead have relations between the two primitive shifts.
        grid = None
        shifts = np.asarray(translation_perms(lattice))
    # The row for translation by a sends site a to the origin.
    shifts = shifts[np.argsort(np.argmin(shifts, axis=1))]
    inversion = shifts[:, 0]
    if grid is not None:
        maps = np.argsort(ids)[grid.space_group().to_array()[:, ids]]
    else:
        # On very small quotients a bond permutation need not act linearly on
        # translations. A spatial isometry takes each primitive step to a step.
        steps = {tuple(p) for p in lattice.neighbors.T}
        maps = [
            p
            for p in np.asarray(space_group_perms(lattice))
            if all(tuple(p[step][np.argsort(p)]) in steps for step in lattice.pos_neighbors.T)
        ]
    # Prefer inversion and one mirror to two mirrors at a C2v point.
    candidates = np.concatenate((shifts, inversion[None, :], maps))
    return _group(candidates).remove_duplicates().to_array()


def _invariant_maps(H, maps, rtol):
    """Test the canonical coefficients, including both orientations of complex hopping."""
    n = maps.shape[1]
    # Use the modulus of the complex hopping both for the scale and for the change.
    real, imag, V, U, h = _sector_couplings(H, n)
    couplings = np.stack((real + 1j * imag, V, U, h))
    if not np.isfinite(couplings).all():
        raise ValueError("Nonfinite coupling in the effective Hamiltonian.")
    scale = np.max(np.abs(couplings))
    changes = np.array([np.max(np.abs(couplings[:, p[:, None], p] - couplings)) for p in maps])
    relative = changes / scale if scale else changes
    keep = relative <= rtol
    defect = float(changes[keep].max())
    logging.getLogger(__name__).info(
        "Retained %d of %d site maps. Maximum coupling change %.3g (%.3g over all candidates).",
        keep.sum(),
        len(maps),
        defect,
        changes.max(),
    )
    return maps[keep], np.flatnonzero(keep[:n]), defect, relative[:n]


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
            raise ValueError("The maps within tolerance do not form a group. Reduce rtol.") from exc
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

    # NetKet orders the spin -1/2 orbitals first, as gaussianx does.
    hilbert = _require_netket().hilbert.SpinOrbitalFermions(n_sites, s=0.5, n_fermions_per_spin=n_particles)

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
    unique_ground: bool = False,
    rtol: float = 1e-12,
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
    unique_ground : bool
        A unique ground state spans a one-dimensional representation. Keep only
        even-spin blocks of multiplicity one. This requires the unique-singlet
        criterion at half filling. Leave this option off for `lowest_levels`.
    rtol : float
        A map is retained if no canonical coefficient changes by more than
        `rtol` times the largest coefficient magnitude. If any translations
        are lost, one warning gives the shift with the largest relative change.

    Returns
    -------
    tuple[SymmetrySector, ...]
        Pass as `sectors` to `QuSpinEDBackend`. Recompute when the couplings change.
        Each sector carries the maximum absolute coupling change over all retained symmetries.

    Notes
    -----
    For a Peierls drive, plan at the same incommensurate field as
    `evolve_td_ngsed`, even if the pulse starts at zero. For uniform hopping
    and on-site interactions one can use

    ```python
    import jax
    from gaussianx.ed import plan
    from gaussianx.models.ngsed import peierls_test_field
    from gaussianx.vqs import EffectiveHubbardHamiltonian

    with jax.enable_x64():
        hopping = lattice.hopping_matrix(A_vec=peierls_test_field(lattice))
        H = EffectiveHubbardHamiltonian.from_hopping(hopping, U=U)
        sectors = plan(H, lattice=lattice, n_particles=(n_dn, n_up))
    ```

    For dressed couplings, pass the same `A_vec` to
    `EffectiveHubbardHamiltonian.from_ngsed_params`. Use the resulting sectors
    for both the initial ground state and the subsequent evolution.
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
    if not np.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative.")
    maps, translations, defect, relative = _invariant_maps(H_eff, _lattice_maps(lattice), rtol)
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
    if len(translations) < n:
        i = relative.argmax()
        warnings.warn(
            f"Lost {n - len(translations)} of {n} translations. Translation by {lattice.coords[i].tolist()} "
            f"gives the largest relative coupling change ({relative[i]:.3g}, rtol={rtol:g}). "
            "If the Hamiltonian should be uniform, check that its sites are numbered as in `lattice`.",
            stacklevel=2,
        )
    return tuple(
        replace(s, max_coupling_change=defect, requires_singlet=unique_ground)
        for s in result
        if not unique_ground or (s.multiplicity == 1 and s.spin_parity != 1)
    )


__all__ = ["plan"]
