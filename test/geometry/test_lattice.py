"""Finite crystals, reciprocal boundary conditions and hopping."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from gaussianx.lattice import (
    Lattice,
    PeriodicLattice,
    dispersion_cubic,
    power_law_coupling,
    rectangular_hopping,
    translation_perms,
)
from gaussianx.models import ions
from gaussianx.operator import Hubbard
from gaussianx.vqs import SpinSlater

TRIANGULAR = np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])


def test_flux_through_each_open_plaquette():
    # Landau gauge on a three-by-four sample. Each y bond depends on its source x.
    lat = Lattice.from_unit_cell(
        np.eye(2), (3, 4), pbc=False, bonds=[(0, 0, (1, 0)), (0, 0, (0, 1))]
    )
    flux = 0.41
    phase = np.exp(1j * flux * lat.cells[:, 0])
    amplitudes = np.column_stack((np.ones(lat.n_cells), phase))
    h = np.asarray(lat.hopping_matrix(amplitudes))
    for x, y in np.ndindex(2, 3):
        a = 4 * x + y
        loop = [a, a + 4, a + 5, a + 1]
        assert_allclose(
            h[np.roll(loop, -1), loop].prod(), np.exp(1j * flux), rtol=0, atol=1e-15
        )
    assert_allclose(lat.apply_hopping(phase, amplitudes), h @ phase, rtol=0, atol=1e-15)


def _check_fourier_blocks(lat, t, A):
    # Project the real-space operator onto independent plane waves on each
    # sublattice. Sorting eigenvalues would hide k -> -k and basis phase errors.
    waves = np.exp(-1j * lat.momenta @ lat.positions.T) / np.sqrt(lat.n_cells)
    transform = np.zeros((lat.n_sites, lat.n_sites), dtype=complex)
    for b in range(lat.n_basis):
        sub = slice(b, None, lat.n_basis)
        transform[sub, sub] = waves[:, sub]
    assert_allclose(lat.F_qr, transform, atol=1e-14)
    assert_allclose(transform @ transform.conj().T, np.eye(lat.n_sites), atol=1e-14)
    real = np.asarray(lat.hopping_matrix(t=t, A_vec=A))
    assert_allclose(real, real.conj().T, atol=1e-14)
    blocks = lat.bloch_hopping(lat.momenta, t, A)
    expected = np.einsum("ij,iab->iajb", np.eye(lat.n_cells), blocks).reshape(
        real.shape
    )
    assert_allclose(transform @ real @ transform.conj().T, expected, rtol=0, atol=3e-14)
    assert_allclose(
        np.sort(lat.dispersion(t, A_vec=A).ravel()),
        np.linalg.eigvalsh(real),
        atol=3e-14,
    )


def test_triangular_shell_and_analytic_dispersion():
    lat = Lattice.from_unit_cell(TRIANGULAR, (3, 3))
    explicit = Lattice.from_unit_cell(
        TRIANGULAR,
        bonds=[(0, 0, (1, 0)), (0, 0, (0, 1)), (0, 0, (-1, 1))],
        supercell=(3, 3),
    )
    assert_array_equal(lat.hopping_matrix(), explicit.hopping_matrix())
    assert_allclose(
        lat.primitive_vectors @ lat.reciprocal_vectors.T,
        2 * np.pi * np.eye(2),
        atol=2e-15,
    )
    qx, qy = lat.q_grid.T
    t, mu = 1.2, 0.4
    reference = -2 * t * (np.cos(qx) + np.cos(qy) + np.cos(qx - qy)) - mu
    assert_allclose(lat.dispersion(t, mu)[:, 0], reference, atol=2e-14)
    assert_array_equal(lat.adjacency_matrix().sum(axis=1), 6)


def test_honeycomb_dirac_points_and_translation_permutations():
    lat = Lattice.from_unit_cell(
        TRIANGULAR,
        basis=[[0, 0], [1 / 3, 1 / 3]],
        bonds=[(0, 1, (0, 0)), (0, 1, (-1, 0)), (0, 1, (0, -1))],
        supercell=(3, 3),
    )
    qx, qy = lat.q_grid.T
    energy = np.abs(1 + np.exp(1j * qx) + np.exp(1j * qy))
    assert_allclose(lat.dispersion(), np.column_stack((-energy, energy)), atol=3e-15)
    assert np.count_nonzero(energy < 1e-14) == 2

    hopping = np.asarray(lat.hopping_matrix())
    signs = lat.sublattice_signs()
    assert_array_equal(signs[:, None] * hopping * signs, -hopping)
    perms = np.asarray(translation_perms(lat))
    for delta, perm in zip(lat.cells, perms, strict=True):
        assert_array_equal(lat.translate(tuple(delta))[perm], np.arange(18))
        assert_array_equal(hopping[perm][:, perm], hopping)


@pytest.mark.parametrize("periods", [[[2, 1], [0, 2]], [[2, 2], [2, -2]]])
def test_tilted_cell_with_complex_hopping_and_basis_phases(periods):
    lat = Lattice.from_unit_cell(
        TRIANGULAR,
        basis=[[0, 0], [0.2, 0.3]],
        bonds=[(0, 1, (0, 0)), (1, 0, (1, 0)), (0, 1, (0, -1)), (0, 0, (-1, 1))],
        supercell=periods,
    )
    assert_allclose(np.exp(1j * (lat.supercell @ lat.q_grid.T)), 1, atol=2e-15)
    assert_allclose(
        np.exp(1j * (lat.q_grid[lat.q_neg_idx] + lat.q_grid)), 1, atol=2e-15
    )
    for period in periods:
        assert_array_equal(lat.translate(period), np.arange(lat.n_sites))
    _check_fourier_blocks(lat, [0.7, 1.1 + 0.4j, 1.4, -0.5j], np.array([0.2, -0.3]))


def test_long_thin_crystal_and_cylinder():
    shape = (200, 2, 2)
    torus = Lattice.rectangular(shape)
    assert_allclose(
        torus.dispersion()[:, 0],
        dispersion_cubic(shape, double_bonds=False),
        atol=5e-15,
    )
    cylinder = Lattice.rectangular(shape, pbc=(False, True, True))
    assert cylinder.q_grid is None and cylinder.F_qr is None
    with pytest.raises(ValueError, match="periodic boundaries"):
        cylinder.dispersion()
    assert len(cylinder.edges()) == 199 * 4 + 200 * 4


@pytest.mark.parametrize("width", [1, 2, 4])
def test_cylinder_matches_rectangular_hopping(width):
    shape = (3, width)
    lat = Lattice.rectangular(shape, pbc=(False, True))
    reference = rectangular_hopping(shape, pbc=(False, True))
    assert_array_equal(lat.hopping_matrix(), reference)
    assert_array_equal(lat.adjacency_matrix(), -reference)
    assert_array_equal(lat.positions, np.indices(shape).reshape(2, -1).T)
    assert lat.edges().shape == (np.count_nonzero(reference) // 2, 2)


def test_square_hubbard_dresses_both_diagonals_across_the_seam():
    x, y = 0.13, 0.27
    H = Hubbard.square((3, 4), U=4.0, t_prime=-0.25, pbc=(False, True), A_vec=[x, y])
    column = np.zeros(12, dtype=complex)
    # From (0,0), only +x is available. Both signs of y are periodic.
    column[[1, 3, 4]] = -np.exp(1j * np.array([y, -y, x]))
    column[[5, 7]] = 0.25 * np.exp(1j * np.array([x + y, x - y]))
    assert_allclose(H.hopping[:, 0], column, rtol=0, atol=2e-15)


def test_open_and_periodic_short_links_have_different_phases():
    open_pair = Lattice.rectangular((2,), pbc=False)
    ring = Lattice.rectangular((2,))
    paths = Lattice.from_unit_cell([[1]], supercell=(2,), bonds=[(0, 0, (1,))])
    A = np.array([np.pi / 2])
    assert_allclose(open_pair.hopping_matrix(A_vec=A), [[0, 1j], [-1j, 0]], atol=1e-15)
    assert_allclose(ring.hopping_matrix(A_vec=A), 0, atol=1e-15)
    for lat, multiplicity in ((ring, 1), (paths, 2)):
        assert_array_equal(
            lat.hopping_matrix(), [[0, -multiplicity], [-multiplicity, 0]]
        )
        assert_allclose(lat.dispersion(A_vec=A), 0, atol=5e-16)
        _check_fourier_blocks(lat, 1 + 0.2j, [0.31])


def test_wrapped_aliases_keep_shortest_shell_across_the_seam():
    ring = Lattice.rectangular((5,), shells=5)
    i = np.arange(5)
    distance = np.abs(i[:, None] - i)
    distance = np.minimum(distance, 5 - distance)
    t = (0.7, 0.2, 8.0, 9.0, 10.0)
    assert_array_equal(ring.hopping_matrix(t), -np.array([0, 0.7, 0.2])[distance])
    for shell in range(1, 6):
        src, dst = np.nonzero(np.triu(distance == shell, 1))
        assert_array_equal(ring.edges(shell=shell), np.column_stack((src, dst)))
    _check_fourier_blocks(ring, t, [0.3])


def test_skew_lattice_and_shifted_basis_shells():
    lat = Lattice.from_unit_cell([[1, 0], [2, 0.1]], (7, 5), shells=2)
    assert_allclose(np.linalg.norm(lat.bond_vectors, axis=1), [0.1, 0.2], atol=1e-15)
    for order in (1, 2):
        # (2,-1) cancels the long horizontal component of the second vector.
        targets = np.ravel_multi_index(
            (lat.cells + order * np.array([2, -1])).T, (7, 5), mode="wrap"
        )
        expected = {tuple(sorted(pair)) for pair in enumerate(targets)}
        assert set(map(tuple, lat.edges(shell=order))) == expected
    # The nearest B is three cells away in this choice of home-cell coordinates.
    chain = Lattice.from_unit_cell([[2.0]], (6,), basis=[[0.0], [3.125]])
    assert_array_equal(chain.bond_offsets, [[-3]])
    assert_allclose(chain.bond_vectors, [[0.25]])


def test_kagome_sites():
    basis = np.array([[0, 0], [0.5, 0], [0, 0.5]])
    lat = Lattice.from_unit_cell(TRIANGULAR, (3, 3), basis=basis)
    assert not lat.is_bipartite
    with pytest.raises(ValueError):
        lat.sublattice_signs()
    assert_array_equal(lat.adjacency_matrix().sum(axis=1), np.full(27, 4))
    ids = np.array([[0, 1, 2], [9, 10, 11]])
    points = basis @ TRIANGULAR + np.array([[0.0, 0.0], TRIANGULAR[0]])[:, None, :]
    assert_array_equal(lat.position_index(points), ids)
    assert_allclose(lat.positions[ids], points, atol=2e-15)
    assert_array_equal(lat.site_index([[[0, 0]], [[1, 0]]], np.arange(3)), ids)
    assert lat.site_index([1, 0], 1) == lat.position_index(points[1, 1]) == 10
    with pytest.raises(ValueError):
        lat.position_index(points[0, 0] + 3 * TRIANGULAR[0])
    with pytest.raises(ValueError):
        lat.position_index(points[0].mean(axis=0), atol=0.6)


def test_open_chain_with_two_sites_per_cell():
    lat = Lattice.from_unit_cell(
        [[2.0]],
        (3,),
        pbc=False,
        basis=[[0.0], [0.25]],
        bonds=[(0, 1, (0,)), (1, 0, (1,)), (0, 0, (1,))],
    )
    assert_array_equal(lat.bond_vectors[:, 0], [0.5, 1.5, 2.0])
    h = np.zeros((6, 6))
    h[[0, 2, 4], [1, 3, 5]] = -1.2
    h[[1, 3, 0, 2], [2, 4, 2, 4]] = 0.3
    assert_array_equal(lat.hopping_matrix((1.2, -0.3, -0.3)), h + h.T)


def test_two_leg_cylinder_respects_reflection():
    # The paths (+1, +1) and (+1, -1) have the same endpoints. Reflection
    # exchanges them and leaves both site indices fixed on a two-leg cylinder.
    x, y = 0.23, 0.49

    def hopping(phase):
        return Hubbard.square(
            (3, 2), U=3.0, t_prime=-0.25, pbc=(False, True), A_vec=[x, phase]
        ).hopping

    matrix = hopping(y)
    assert_allclose(matrix[3, 0], 0.25 * np.exp(1j * x) * np.cos(y), atol=1e-15)
    assert_allclose(matrix, hopping(-y), rtol=0, atol=1e-15)


def test_hopping_on_orbitals_and_its_flux_response():
    lat = Lattice.rectangular((4, 2), pbc=(False, True), shells=2)
    x = jnp.arange(48.0).reshape(2, 8, 3) / 48
    t = jnp.array([1.0, -0.3])
    A = jnp.array([0.11, 0.37])
    dA = jnp.array([-0.5, 0.4])
    apply = jax.jit(lat.apply_hopping)
    H, dH = jax.jvp(lambda a: lat.hopping_matrix(t, a), (A,), (dA,))
    y, dy = jax.jvp(lambda a: apply(x, t, a), (A,), (dA,))
    assert_allclose(y, H @ x, rtol=0, atol=2e-15)
    assert_allclose(dy, dH @ x, rtol=0, atol=2e-15)
    v = x[0, :, 0] + 1j * x[1, :, 2]
    assert_allclose(apply(v, t, A), H @ v, rtol=0, atol=2e-15)


def test_shortest_paths_on_a_tilted_square():
    # Modulo (1, 1), a step right and a step down reach the same site.
    lat = Lattice.from_unit_cell(np.eye(2), [[1, 1], [0, 5]], shells=2)
    x, y = 0.15, -0.37
    t = (1.0, -0.4)
    h = lat.hopping_matrix(t, [x, y])
    origin = lat.site_index([0, 0])
    assert_allclose(
        h[lat.site_index([0, 4]), origin],
        -(np.exp(1j * x) + np.exp(-1j * y)) / 2,
        atol=1e-15,
    )
    assert_allclose(
        h[lat.site_index([0, 3]), origin], 0.4 * np.exp(1j * (x - y)), atol=1e-15
    )
    _check_fourier_blocks(lat, t, [x, y])


def test_hubbard_energy_and_flux_derivative_on_a_ring():
    n = 7
    lattice = Lattice.rectangular((n,), shells=2)
    k = 2 * np.pi / n
    down = jnp.exp(1j * k * jnp.arange(n))[:, None] / jnp.sqrt(n)
    up = jnp.eye(n)[:, :1]
    psi = SpinSlater(down=down, up=up)

    def energy(A, t):
        H = Hubbard.from_lattice(lattice, U=4.0, t=t, A_vec=jnp.array([A]))
        return psi.expect(H)

    t = jnp.array([0.9, -0.23])
    A = jnp.array([0.0, 0.31, -0.4])
    values, slopes = jax.jit(jax.vmap(jax.value_and_grad(energy), in_axes=(0, None)))(
        A, t
    )
    # The localized spin-up electron contributes U/N and no kinetic energy.
    angles = (k - np.asarray(A)[:, None]) * np.arange(1, 3)
    assert_allclose(values, 4 / n - 2 * np.cos(angles) @ t, atol=2e-15)
    assert_allclose(slopes, -2 * np.sin(angles) @ (np.arange(1, 3) * t), atol=2e-15)


@pytest.mark.parametrize(
    "name, shape",
    [("dimer", ()), ("chain", (4,)), ("square", (2, 2)), ("tilted_8", ()), ("tilted_10", ()), ("square", (4, 4))],
)
def test_plane_waves_diagonalize_the_hopping_of_a_cluster(name, shape):
    """The energies are -2 (cos q_x + cos q_y), and -cos q on a dimer, which has a single bond."""
    cluster = getattr(PeriodicLattice, name)(*shape)
    waves = np.asarray(cluster.F_qr)
    energies = -np.cos(cluster.q_grid).sum(axis=1) * (1.0 if cluster.is_dimer else 2.0)
    assert_allclose(waves @ waves.conj().T, np.eye(cluster.n_sites), atol=1e-14)
    assert_allclose(waves @ cluster.hopping_matrix() @ waves.conj().T, np.diag(energies), atol=1e-13)


def test_momenta_of_the_tilted_cluster_with_eight_sites():
    cluster = PeriodicLattice.tilted_8()
    quarter_turns = {tuple(q) for q in np.round(cluster.q_grid / (np.pi / 2)).astype(int).tolist()}
    assert quarter_turns == {(0, 0), (2, 2), (2, 0), (0, 2), (1, 1), (-1, -1), (1, -1), (-1, 1)}
    equivalent = cluster.q_grid + 2.0 * np.pi * np.array([1.0, -2.0])
    assert [cluster.momentum_index(q) for q in equivalent] == list(range(8))


def test_correlation_length_of_a_lorentzian_peak():
    """The length follows from the peak at Q and its neighbors on the momentum grid, also across the zone boundary."""
    cluster = PeriodicLattice.square(6, 4)
    peak = cluster.q_idx_pi
    distance = 2.0 * np.pi / 6
    neighbors = [cluster.momentum_index(cluster.q_grid[peak] + step) for step in ([distance, 0.0], [-distance, 0.0])]
    structure = np.zeros(cluster.n_sites)
    structure[peak], structure[neighbors] = 3.0, 3.0 / (1.0 + (1.7 * distance) ** 2)
    assert_allclose(cluster.correlation_length(jnp.asarray(structure), peak), 1.7, rtol=1e-13)
    assert cluster.correlation_length(jnp.ones(cluster.n_sites), peak) == 0.0


def test_rectangular_hopping_with_one_open_direction():
    H = rectangular_hopping((4, 5), pbc=(False, True))
    open_chain = -2.0 * np.cos(np.pi * np.arange(1, 5) / 5)
    ring = -2.0 * np.cos(2.0 * np.pi * np.arange(5) / 5)
    assert_allclose(np.linalg.eigvalsh(H), np.sort(np.add.outer(open_chain, ring).ravel()), atol=1e-12)


def test_power_law_coupling():
    square = Lattice.rectangular((3, 3), pbc=False)
    strength = 2.0 * np.pi * 0.25
    K = power_law_coupling(square, exponent=3.0, strength=strength)
    sites = np.indices((3, 3)).reshape(2, 9).T
    dist = np.linalg.norm(sites[:, None] - sites[None], axis=-1)
    ref = strength * ((dist + np.eye(9)) ** -3 - np.eye(9))
    assert_allclose(K, ref, rtol=1e-14, atol=1e-15)
    assert_allclose(np.diag(K), 0.0, atol=0.0)

    # 1D open chain matches ions.dipolar
    assert_allclose(power_law_coupling(jnp.arange(6), 3.0), ions.dipolar(6), rtol=0, atol=1e-15)

    # Cutoff retains only bonds with r <= cutoff
    K_cut = power_law_coupling(square, exponent=6.0, strength=1.5, cutoff=1.01)
    assert_allclose(K_cut, np.where((dist > 0) & (dist <= 1.01), 1.5, 0.0), atol=1e-15)

    # Smooth differentiation w.r.t. coordinates, exponent, and strength under jit
    coords = jnp.array([[0.0, 0.0], [1.2, 0.3], [0.4, 1.5]])

    def loss(pos, alpha, J):
        return jnp.sum(power_law_coupling(pos, alpha, J) ** 2)

    g_pos, g_alpha, g_J = jax.jit(jax.grad(loss, (0, 1, 2)))(coords, 3.0, 0.7)
    assert np.all(np.isfinite(g_pos)) and np.isfinite(g_alpha) and np.isfinite(g_J)
    eps = 1e-6
    assert_allclose(
        g_alpha,
        (loss(coords, 3.0 + eps, 0.7) - loss(coords, 3.0 - eps, 0.7)) / (2 * eps),
        rtol=1e-7,
    )
    assert_allclose(
        g_J,
        (loss(coords, 3.0, 0.7 + eps) - loss(coords, 3.0, 0.7 - eps)) / (2 * eps),
        rtol=1e-7,
    )

    # Batched strength broadcasts cleanly
    batched = power_law_coupling(coords, exponent=3.0, strength=jnp.array([1.0, 2.5]))
    assert batched.shape == (2, 3, 3)
    assert_allclose(batched[1], 2.5 * batched[0], atol=1e-15)

    # Reject periodic lattices, complex inputs, and non-positive cutoffs
    with pytest.raises(ValueError):
        power_law_coupling(Lattice.rectangular((3, 3), pbc=True))
    with pytest.raises(ValueError):
        power_law_coupling(coords + 1j)
    with pytest.raises(ValueError):
        power_law_coupling(coords, cutoff=0.0)
