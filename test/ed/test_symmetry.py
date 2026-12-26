r"""Compare symmetry-resolved Hubbard spectra with the fixed-population Fock space."""

from dataclasses import replace
from math import comb

import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.ed import QuSpinEDBackend, SectorState, SymmetrySector, has_quspin, plan
from gaussianx.lattice import PeriodicLattice, translation_perms
from gaussianx.vqs.matter_backend import EffectiveHubbardHamiltonian

pytestmark = pytest.mark.skipif(not has_quspin(), reason="requires the quspin extra")


def _hubbard(lattice):
    return EffectiveHubbardHamiltonian.from_hopping(lattice.hopping_matrix(), U=4.0)


def _spectrum(backend, sector, H):
    from scipy.linalg import eigvalsh

    ops = backend.sector_operators(sector)
    assert ops.dimension == sector.dimension
    return eigvalsh(ops.matrix(H).toarray()) + float(H.const_shift)


def _scan(lattice, H, counts):
    """Include odd-spin sectors even when the solver knows the minimum is a singlet."""
    n = lattice.n_sites
    sectors = plan(H, lattice=lattice, n_particles=counts)
    backend = QuSpinEDBackend(n, *counts, sectors=sectors)
    spectra = [_spectrum(backend, s, H) for s in sectors]
    assert sum(s.dimension * s.multiplicity for s in sectors) == comb(n, counts[0]) * comb(n, counts[1])
    union = np.concatenate([np.repeat(e, s.multiplicity) for s, e in zip(sectors, spectra, strict=True)])
    return backend, np.sort(union)


def _exact(H, counts):
    space = fock.FermionFock(2 * H.n_sites, counts)
    return np.linalg.eigvalsh(np.asarray(fock.to_dense(H, space)))


def test_nonzero_ground_momentum_and_real_E_row():
    lattice = PeriodicLattice.square(3, 3)
    H = _hubbard(lattice)
    counts = (1, 2)
    backend, spectrum = _scan(lattice, H, counts)
    np.testing.assert_allclose(spectrum, _exact(H, counts), atol=1e-11, rtol=0)
    assert len(backend.sectors) == 9
    state, moments = backend.solve_ground(H)
    np.testing.assert_allclose(moments.energy, -8.40724437390322, atol=1e-12, rtol=0)
    assert state.degenerate and state.sector.multiplicity == 4
    np.testing.assert_allclose(backend.lowest_levels(H), spectrum[:2], atol=1e-12, rtol=0)
    assert " s=" in state.sector.name and " p=" not in state.sector.name
    star = lattice.q_grid[list(state.sector.star)] / (2 * np.pi / 3)
    assert {tuple(k) for k in star.round(12).tolist()} == {(-1, 0), (0, -1), (0, 1), (1, 0)}
    assert np.count_nonzero(np.isclose(spectrum, spectrum[0], atol=1e-11, rtol=0)) == 4

    (row,) = (s for s in backend.sectors if s.name.endswith(" E"))
    assert row.is_real and row.dimension == 10 and row.multiplicity == 2
    (half, q), (mirror, m) = row.blocks[-2:]
    np.testing.assert_array_equal(half, np.asarray(translation_perms(lattice))[:, 0])
    assert (q, m) == (1, 0)
    other = replace(row, blocks=(*row.blocks[:-1], (mirror, 1)))
    np.testing.assert_allclose(_spectrum(backend, row, H), _spectrum(backend, other, H), atol=1e-12)


@pytest.mark.parametrize("field, counts", [(0.0, (1, 2)), (0.3, (2, 2))])
def test_moments_in_every_sector(field, counts):
    """The matrices of a sector give the moments of the full space, also for a momentum with complex phases."""
    lattice = PeriodicLattice.chain(6)
    H = replace(_hubbard(lattice), t_mat=lattice.hopping_matrix(A_vec=jnp.array([field])))
    backend = QuSpinEDBackend(6, *counts, sectors=plan(H, lattice=lattice, n_particles=counts))
    bonds = np.asarray(H.t_mat) != 0
    for sector in backend.sectors:
        _, psi = backend.sector_operators(sector).ground(H, tol=1e-12, config=backend.config)
        full = backend.moments(SectorState(psi=psi, sector=sector))
        for amplitudes in (psi, jnp.asarray(psi)):
            found = backend.moments(SectorState(psi=amplitudes, sector=sector), H)
            for name in ("one_rdm_dn", "one_rdm_up"):
                a, b = (np.asarray(getattr(m, name))[bonds] for m in (found, full))
                np.testing.assert_allclose(a, b, atol=1e-12, err_msg=f"{sector.name} {name}")
            for name in ("density", "nn_dd", "nn_uu", "nn_du"):
                a, b = (getattr(m, name) for m in (found, full))
                np.testing.assert_allclose(a, b, atol=1e-12, err_msg=f"{sector.name} {name}")


def test_ground_state_without_hopping():
    """Two electrons of each spin on three sites doubly occupy one site."""
    H = EffectiveHubbardHamiltonian.from_hopping(jnp.zeros((3, 3)), U=4.0)
    _, moments = QuSpinEDBackend(3, 2, 2).solve_ground(H)
    np.testing.assert_allclose(moments.energy, 4.0, atol=1e-12)
    np.testing.assert_allclose(moments.density.sum(), 4.0, atol=1e-12)


def test_a_start_with_another_symmetry_does_not_hide_the_ground_state():
    """Under a quarter turn, the ground state of six electrons on 3 × 3 sites is even for U = -6 and odd for U = 6."""
    lattice, counts = PeriodicLattice.square(3, 3), (3, 3)
    attractive, repulsive = (replace(_hubbard(lattice), U=U) for U in (-6.0, 6.0))
    backend = QuSpinEDBackend(9, *counts)
    state, _ = backend.solve_ground(attractive)
    _, found = backend.solve_ground(repulsive, init_state=state)
    sectors = plan(repulsive, lattice=lattice, n_particles=counts)
    _, resolved = QuSpinEDBackend(9, *counts, sectors=sectors).solve_ground(repulsive)
    np.testing.assert_allclose(found.energy, resolved.energy, atol=1e-10, rtol=0)


def test_lowest_levels_include_the_triplet_above_a_singlet():
    """The singlet criterion applies to the ground state alone."""
    lattice = PeriodicLattice.chain(4)
    H = _hubbard(lattice)
    counts = (2, 2)
    sectors = plan(H, lattice=lattice, n_particles=counts)
    backend = QuSpinEDBackend(lattice.n_sites, *counts, sectors=sectors)
    state, _ = backend.solve_ground(H)
    assert all(e.sector.spin_parity == 0 for e in state.energies)
    full = QuSpinEDBackend(lattice.n_sites, *counts)
    levels = backend.lowest_levels(H)
    np.testing.assert_allclose(levels, full.lowest_levels(H), atol=1e-12, rtol=0)
    # With four electrons the only odd total spin is S = 1.
    triplet = min(_spectrum(backend, s, H)[0] for s in sectors if s.spin_parity == 1)
    assert levels[0] < levels[1]
    np.testing.assert_allclose(levels[1], triplet, atol=1e-12, rtol=0)


@pytest.mark.slow
def test_six_stars_on_four_by_four_at_low_filling():
    lattice = PeriodicLattice.square(4, 4)
    H = _hubbard(lattice)
    full, spectrum = _scan(lattice, H, (1, 1))
    stars = {s.star for s in full.sectors}
    assert sorted(map(len, stars)) == [1, 1, 2, 4, 4, 4]
    assert sorted(i for star in stars for i in star) == list(range(16))
    assert {s.star[0] for s in full.sectors if s.multiplicity == 1} == {lattice.q_idx_zero, lattice.q_idx_pi}
    np.testing.assert_allclose(spectrum, _exact(H, (1, 1)), atol=1e-11, rtol=0)


def test_unique_ground_reduction_on_tilted_square():
    lattice = PeriodicLattice.tilted_8()
    H = _hubbard(lattice)
    counts = (4, 4)
    complete, spectrum = _scan(lattice, H, counts)
    assert len(spectrum) == 4900 and spectrum[1] > spectrum[0] + 1e-3
    kept = plan(H, lattice=lattice, n_particles=counts, unique_ground=True)
    assert len(complete.sectors) == 32 and len(kept) == 8
    assert {s.star[0] for s in kept} == {lattice.q_idx_zero, lattice.q_idx_pi}
    assert all(s.multiplicity == 1 and s.spin_parity == 0 for s in kept)
    backend = QuSpinEDBackend(8, *counts, sectors=kept)
    state, moments = backend.solve_ground(H)
    assert not state.degenerate
    np.testing.assert_allclose(moments.energy, spectrum[0], atol=1e-11, rtol=0)
    with pytest.raises(ValueError, match="unique singlet"):
        backend.solve_ground(replace(H, U=jnp.asarray(0.0)))


def test_unique_ground_requires_the_singlet_hypotheses():
    lattice = PeriodicLattice.chain(6)
    H = _hubbard(lattice)
    # The double cover also has two components for two disconnected triangles.
    triangles = jnp.kron(jnp.eye(2), PeriodicLattice.chain(3).hopping_matrix())
    star = jnp.zeros((6, 6)).at[0, 1:].set(-1.0)
    for op, counts in [
        (H, (2, 2)),
        (replace(H, t_mat=triangles), (3, 3)),
        (replace(H, t_mat=star + star.T), (3, 3)),
        (replace(H, t_mat=lattice.hopping_matrix(A_vec=0.1)), (3, 3)),
        (replace(H, U=jnp.asarray(0.0)), (3, 3)),
        (replace(H, h_n=jnp.arange(6.0)), (3, 3)),
    ]:
        with pytest.raises(ValueError, match="unique singlet"):
            plan(op, lattice=lattice, n_particles=counts, unique_ground=True)


def test_quarter_turn_without_a_mirror():
    # The tilted cell is invariant under a quarter turn but not an axial reflection.
    lattice = PeriodicLattice.from_supercell((2, 1), (-1, 2))
    H = _hubbard(lattice)
    counts = (1, 2)
    backend, spectrum = _scan(lattice, H, counts)
    complex_rows = [s for s in backend.sectors if s.star == (0,) and not s.is_real]
    assert {s.blocks[-1][1] for s in complex_rows} == {1, 3}
    assert all(s.multiplicity == 1 for s in complex_rows)
    np.testing.assert_allclose(spectrum, _exact(H, counts), atol=1e-11, rtol=0)


def test_point_symmetries_of_the_current_couplings():
    lattice = PeriodicLattice.square(3, 3)
    H = _hubbard(lattice)
    counts = (1, 2)
    # Unequal density interactions along the two axes split the axial star.
    V = lattice.hopping_matrix(t=jnp.array([-0.25, -0.25, -0.125, -0.125]))
    anisotropic = replace(H, V_nn=V)
    backend, spectrum = _scan(lattice, anisotropic, counts)
    assert sorted(map(len, {s.star for s in backend.sectors})) == [1, 2, 2, 4]
    np.testing.assert_allclose(spectrum, _exact(anisotropic, counts), atol=1e-11, rtol=0)

    # A single impurity leaves a C4v about its own site, but no momentum.
    impurity = replace(H, h_n=jnp.eye(9)[2])
    with pytest.warns(UserWarning, match="translation"):
        backend, spectrum = _scan(lattice, impurity, counts)
    assert len(backend.sectors) == 5
    assert all(not s.star and all(p[2] == 2 for p, _ in s.blocks) for s in backend.sectors)
    np.testing.assert_allclose(spectrum, _exact(impurity, counts), atol=1e-11, rtol=0)


def test_canonical_couplings_and_partial_translations():
    lattice = PeriodicLattice.chain(6)
    H = _hubbard(lattice)
    # Diagonal V contributes V_ii to U_i and V_ii / 2 to the one-body field.
    a = jnp.arange(6.0)
    H = replace(H, t_mat=H.t_mat + jnp.diag(a), V_nn=jnp.diag(a), h_n=-1.5 * a, U=4.0 - a)
    counts = (1, 2)
    homogeneous, spectrum = _scan(lattice, H, counts)
    assert homogeneous.sectors == plan(_hubbard(lattice), lattice=lattice, n_particles=counts)
    np.testing.assert_allclose(spectrum, _exact(H, counts), atol=1e-11, rtol=0)

    staggered = replace(H, h_n=H.h_n + a % 2, const_shift=jnp.asarray(0.7))
    with pytest.warns(UserWarning, match=r"3 of 6 translations.*by \[1\].*0\.25") as caught:
        partial, spectrum = _scan(lattice, staggered, counts)
    assert sum("translations" in str(warning.message) for warning in caught) == 1
    assert sum(len(star) for star in {s.star for s in partial.sectors}) == 3
    np.testing.assert_allclose(spectrum, _exact(staggered, counts), atol=1e-11, rtol=0)

    perturbed = replace(H, h_n=H.h_n.at[0].add(1e-13))
    sectors = plan(perturbed, lattice=lattice, n_particles=counts)
    assert all(s.max_coupling_change == pytest.approx(1e-13, abs=1e-16) for s in sectors)


def test_roundoff_in_dressed_couplings_preserves_translations():
    lattice = PeriodicLattice.chain(4)
    H = EffectiveHubbardHamiltonian.from_hopping(0.8 * lattice.hopping_matrix())
    H = replace(H, V_nn=(-1e3 * jnp.eye(4)).at[0, 0].add(1e-11))
    sectors = plan(H, lattice=lattice, n_particles=(1, 1))
    assert {k for s in sectors for k in s.star} == set(range(4))
    assert sectors[0].max_coupling_change > 1e-12


def test_glide_already_generates_the_surviving_translation():
    lattice = PeriodicLattice.hypercube((4, 4))
    x, y = lattice.coords.T
    # The field allows (x,y) -> (x+1,-y), whose square translates by two.
    # The phase along x rules out a separate reflection reversing that axis.
    H = replace(
        _hubbard(lattice),
        t_mat=lattice.hopping_matrix(A_vec=jnp.array([0.2, 0.0])),
        h_n=jnp.asarray((-1) ** x * y % 4, dtype=float),
    )
    with pytest.warns(UserWarning, match="translation"):
        backend, spectrum = _scan(lattice, H, (1, 1))
    assert all(len(s.blocks) == 2 and s.flips_spin for s in backend.sectors)
    assert {s.blocks[0][1] for s in backend.sectors} == set(range(4))
    np.testing.assert_allclose(spectrum, _exact(H, (1, 1)), atol=1e-11, rtol=0)


def test_tolerance_cannot_admit_an_incomplete_group():
    lattice = PeriodicLattice.chain(4)
    # With U = 4 the tolerance is 1. The shift by one passes, but its square fails.
    H = replace(_hubbard(lattice), h_n=jnp.array([0.0, 0.75, 1.5, 0.75]))
    with pytest.raises(ValueError, match="do not form a group"):
        plan(H, lattice=lattice, n_particles=(1, 1), rtol=0.25)


def test_twist_distinguishes_opposite_momenta():
    lattice = PeriodicLattice.chain(5)
    A = 0.3
    H = replace(_hubbard(lattice), t_mat=lattice.hopping_matrix(A_vec=A))
    backend, _ = _scan(lattice, H, (0, 1))
    assert len(backend.sectors) == 5
    for s in backend.sectors:
        (k,) = s.star
        expected = -2 * np.cos(lattice.q_grid[k, 0] - A)
        np.testing.assert_allclose(_spectrum(backend, s, H), expected, atol=1e-12, rtol=0)


def test_validate_ordered_products_and_characters():
    shift = (1, 2, 0)
    reflection = (0, 2, 1)
    backend = QuSpinEDBackend(3, 1, 2)
    for blocks, error in [
        (((shift, 0), (shift, 0)), "exactly once"),
        (((reflection, 0), ((1, 0, 2), 0)), "cover the group"),
        (((shift, 1), (reflection, 0)), "Inconsistent characters"),
        ((((-1, -2, -3), 0),), "equal spin populations"),
    ]:
        with pytest.raises(ValueError, match=error):
            backend.sector_operators(SymmetrySector(blocks=blocks))
