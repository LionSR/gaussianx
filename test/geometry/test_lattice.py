"""Finite bond graphs, reciprocal boundary conditions and Hubbard hopping."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from gaussianx.lattice import (
    Lattice,
    dispersion_cubic,
    rectangular_hopping,
    translation_perms,
)
from gaussianx.operator import Hubbard
from gaussianx.vqs import SpinSlater

TRIANGULAR = np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])


def _check_fourier_blocks(lat, t, A):
    # Project the real-space operator onto independent plane waves on each
    # sublattice. Sorting eigenvalues would hide k -> -k and basis phase errors.
    waves = np.exp(-1j * lat.momenta @ lat.positions.T) / np.sqrt(lat.n_cells)
    assert_allclose(lat.F_qr, waves, atol=1e-14)
    transform = (waves[:, None, :] * np.eye(lat.n_basis)[:, lat.basis_index]).reshape(
        lat.n_sites, lat.n_sites
    )
    assert_allclose(transform @ transform.conj().T, np.eye(lat.n_sites), atol=1e-14)
    real = np.asarray(Hubbard.from_lattice(lat, U=3.0, t=t, A_vec=A).hopping)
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
    lat = Lattice.from_geometry(TRIANGULAR, (3, 3))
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
    torus = Lattice.from_geometry(np.eye(3), shape)
    assert_allclose(
        torus.dispersion()[:, 0],
        dispersion_cubic(shape, double_bonds=False),
        atol=5e-15,
    )
    cylinder = Lattice.from_geometry(np.eye(3), shape, pbc=(False, True, True))
    assert cylinder.q_grid is None and cylinder.F_qr is None
    with pytest.raises(ValueError, match="periodic boundaries"):
        cylinder.dispersion()
    assert len(cylinder.edges()) == 199 * 4 + 200 * 4


@pytest.mark.parametrize("width", [1, 2, 4])
def test_cylinder_matches_rectangular_hopping(width):
    shape = (3, width)
    lat = Lattice.from_geometry(np.eye(2), shape, pbc=(False, True))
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
    open_pair = Lattice.from_geometry([[1]], (2,), pbc=False)
    ring = Lattice.from_geometry([[1]], (2,))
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
    ring = Lattice.from_geometry([[1]], (5,), max_neighbor_order=5)
    i = np.arange(5)
    distance = np.abs(i[:, None] - i)
    distance = np.minimum(distance, 5 - distance)
    t = {0: 0.7, 1: 0.2, 2: 8.0, 3: 9.0, 4: 10.0}
    assert_array_equal(ring.hopping_matrix(t), -np.array([0, 0.7, 0.2])[distance])
    src, dst, colors = ring.edges(return_color=True).T
    assert_array_equal(colors, distance[src, dst] - 1)
    _check_fourier_blocks(ring, t, [0.3])


def test_skew_lattice_and_shifted_basis_shells():
    lat = Lattice.from_geometry([[1, 0], [2, 0.1]], (7, 5), max_neighbor_order=2)
    assert_allclose(np.linalg.norm(lat.bond_vectors, axis=1), [0.1, 0.2], atol=1e-15)
    for order in (1, 2):
        # (2,-1) cancels the long horizontal component of the second vector.
        targets = np.ravel_multi_index(
            (lat.cells + order * np.array([2, -1])).T, (7, 5), mode="wrap"
        )
        expected = {tuple(sorted(pair)) for pair in enumerate(targets)}
        assert set(map(tuple, lat.edges(filter_color=order - 1))) == expected
    # The nearest B is three cells away in this choice of home-cell coordinates.
    chain = Lattice.from_geometry([[2.0]], (6,), site_offsets=[[0.0], [6.25]])
    assert_array_equal(chain.bond_offsets, [[-3]])
    assert_allclose(chain.bond_vectors, [[0.25]])


def test_kagome_geometry_and_batched_site_lookup():
    offsets = np.array([TRIANGULAR[0], TRIANGULAR[1], TRIANGULAR.sum(axis=0)]) / 2
    lat = Lattice.from_geometry(TRIANGULAR, (3, 3), site_offsets=offsets)
    assert_array_equal(lat.adjacency_matrix().sum(axis=1), np.full(27, 4))
    ids = np.array([[0, 1, 2], [9, 10, 11]])
    points = offsets + np.array([[0.0, 0.0], TRIANGULAR[0]])[:, None, :]
    assert_array_equal(lat.id_from_position(points), ids)
    assert_allclose(
        lat.position_from_basis_coords(lat.basis_coords[ids]), points, atol=2e-15
    )
    assert lat.id_from_basis_coords([1, 0, 1]) == 10
    assert lat.id_from_position(points[1, 1]) == 10
    with pytest.raises(ValueError):
        lat.id_from_position(points[0, 0] + 3 * TRIANGULAR[0])
    with pytest.raises(ValueError):
        lat.id_from_position(points[0].mean(axis=0), atol=0.6)


def test_custom_cartesian_edges_and_shared_colors():
    lat = Lattice.from_geometry(
        [[2.0]],
        (3,),
        pbc=False,
        site_offsets=[[0.0], [0.5]],
        custom_edges=[(0, 1, [0.5], 7), (1, 0, [1.5], 3), (0, 0, [2.0], 3)],
    )
    assert_array_equal(lat.edges(filter_color=7), [[0, 1], [2, 3], [4, 5]])
    h = np.zeros((6, 6))
    h[[0, 2, 4], [1, 3, 5]] = -1.2
    h[[1, 3, 0, 2], [2, 4, 2, 4]] = 0.3
    assert_array_equal(lat.hopping_matrix({3: -0.3, 7: 1.2}), h + h.T)
    with pytest.raises(ValueError, match="color"):
        lat.hopping_matrix({7: 1.2})
    # The mismatch is small in fractional coordinates but too large in Cartesian units.
    with pytest.raises(ValueError):
        Lattice.from_geometry([[100.0]], (3,), custom_edges=[(0, 0, [100.0001])])


def test_hubbard_energy_and_flux_derivative_on_a_ring():
    n = 7
    lattice = Lattice.from_geometry([[1]], (n,), max_neighbor_order=2)
    k = 2 * np.pi / n
    down = jnp.exp(1j * k * jnp.arange(n))[:, None] / jnp.sqrt(n)
    up = jnp.eye(n)[:, :1]
    psi = SpinSlater(down=down, up=up)

    def energy(A, t):
        H = Hubbard.from_lattice(
            lattice, U=4.0, t={0: t[0], 1: t[1]}, A_vec=jnp.array([A])
        )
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
