import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.lattice import CrystalLattice, Lattice, rectangular_hopping, translation_perms
from gaussianx.operator import Hubbard


def _triangular(supercell):
    return CrystalLattice.from_unit_cell(
        [[1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]],
        bonds=[(0, 0, (1, 0)), (0, 0, (0, 1)), (0, 0, (-1, 1))],
        supercell=supercell,
    )


def _honeycomb(supercell):
    return CrystalLattice.from_unit_cell(
        [[1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]],
        basis=[[0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0]],
        bonds=[(0, 1, (0, 0)), (0, 1, (-1, 0)), (0, 1, (0, -1))],
        supercell=supercell,
    )


def test_triangular_crystal_analytic_and_real_space_spectra():
    with jax.enable_x64():
        lattice = _triangular((3, 3))
        hopping = 1.2
        chemical_potential = 0.4
        bands = np.asarray(lattice.dispersion(hopping, chemical_potential))
        q = lattice.q_grid
        reference = -2.0 * hopping * (
            np.cos(q[:, 0]) + np.cos(q[:, 1]) + np.cos(q[:, 1] - q[:, 0])
        ) - chemical_potential

        np.testing.assert_allclose(bands[:, 0], reference, atol=2e-14)
        np.testing.assert_allclose(
            np.sort(bands.ravel()),
            np.linalg.eigvalsh(np.asarray(lattice.hopping_matrix(hopping))) - chemical_potential,
            atol=3e-14,
        )
        np.testing.assert_allclose(
            lattice.primitive_vectors @ lattice.reciprocal_vectors.T,
            2.0 * np.pi * np.eye(2),
            atol=2e-15,
        )


def test_honeycomb_bands_and_translation_permutations():
    with jax.enable_x64():
        lattice = _honeycomb((3, 3))
        bands = np.asarray(lattice.dispersion())
        fractional_bonds = (
            lattice.bond_offsets
            + lattice.basis[lattice.bond_basis[:, 1]]
            - lattice.basis[lattice.bond_basis[:, 0]]
        )
        structure = np.sum(np.exp(1j * lattice.q_grid @ fractional_bonds.T), axis=1)

        assert lattice.n_sites == 18
        assert bands.shape == (9, 2)
        np.testing.assert_allclose(bands[:, 0], -np.abs(structure), atol=2e-15)
        np.testing.assert_allclose(bands[:, 1], np.abs(structure), atol=2e-15)
        np.testing.assert_allclose(
            np.sort(bands.ravel()), np.linalg.eigvalsh(np.asarray(lattice.hopping_matrix())), atol=2e-14
        )

        hopping = np.asarray(lattice.hopping_matrix())
        np.testing.assert_array_equal(Hubbard.from_lattice(lattice, U=4.0).hopping, hopping)
        permutations = np.asarray(translation_perms(lattice))
        assert permutations.shape == (9, 18)
        for permutation in permutations:
            assert len(np.unique(permutation)) == lattice.n_sites
            np.testing.assert_array_equal(hopping[permutation][:, permutation], hopping)


def test_tilted_crystal_with_anisotropic_peierls_hopping():
    with jax.enable_x64():
        lattice = _triangular([[2, 2], [2, -2]])
        amplitudes = jnp.array([0.7, 1.1, 1.4])
        vector_potential = jnp.array([0.2, -0.3])
        hopping = lattice.hopping_matrix(amplitudes, vector_potential)

        assert lattice.n_cells == 8
        np.testing.assert_allclose(hopping, hopping.conj().T, atol=2e-15)
        bloch_bands = jax.vmap(
            lambda k: jnp.linalg.eigvalsh(lattice.bloch_hopping(k, amplitudes, vector_potential))
        )(lattice.momenta)
        np.testing.assert_allclose(
            np.sort(np.asarray(bloch_bands).ravel()),
            np.linalg.eigvalsh(np.asarray(hopping)),
            atol=3e-14,
        )
        np.testing.assert_array_equal(lattice.q_neg_idx[lattice.q_neg_idx], np.arange(lattice.n_cells))


def test_netket_style_open_and_mixed_boundaries():
    with jax.enable_x64():
        chain = Lattice.from_geometry([[1.0]], (4,), pbc=False)
        np.testing.assert_allclose(chain.hopping_matrix(), rectangular_hopping((4,), pbc=False), atol=0.0)
        np.testing.assert_array_equal(chain.positions[:, 0], np.arange(4))

        cylinder = Lattice.from_geometry(np.eye(2), (3, 4), pbc=(False, True))
        np.testing.assert_allclose(
            cylinder.hopping_matrix(), rectangular_hopping((3, 4), pbc=(False, True)), atol=0.0
        )
        np.testing.assert_array_equal(cylinder.positions, np.indices((3, 4)).reshape(2, -1).T)
        assert cylinder.edges().shape == (20, 2)
        assert cylinder.q_grid is None
        with pytest.raises(ValueError, match="periodic boundaries"):
            cylinder.dispersion()

        site = cylinder.id_from_basis_coords([2, 3, 0])
        assert site == 11
        assert cylinder.id_from_position([2.0, 3.0]) == site
        np.testing.assert_array_equal(cylinder.position_from_basis_coords([2, 3, 0]), [2.0, 3.0])


def test_automatic_neighbor_shells_match_explicit_triangular_bonds():
    with jax.enable_x64():
        automatic = Lattice.from_geometry(
            [[1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]], (3, 3), max_neighbor_order=1
        )
        explicit = _triangular((3, 3))
        np.testing.assert_allclose(automatic.hopping_matrix(), explicit.hopping_matrix(), atol=2e-15)
        assert automatic.edges().shape == (27, 2)
        np.testing.assert_array_equal(automatic.bond_colors, np.zeros(3, dtype=int))


def test_custom_edge_colors_and_anisotropic_hopping():
    with jax.enable_x64():
        lattice = Lattice.from_geometry(
            [[1.0, 0.0], [0.0, 0.5]],
            (4, 6),
            pbc=False,
            custom_edges=[
                (0, 0, [1.0, 0.0], 0),
                (0, 0, [0.0, 0.5], 1),
            ],
        )
        assert lattice.n_sites == 24
        assert lattice.edges(filter_color=0).shape == (18, 2)
        assert lattice.edges(filter_color=1).shape == (20, 2)
        colored = lattice.edges(return_color=True)
        assert colored.shape == (38, 3)
        np.testing.assert_array_equal(np.bincount(colored[:, 2]), [18, 20])

        hopping = lattice.hopping_matrix([0.7, 1.3])
        np.testing.assert_allclose(hopping, hopping.T, atol=0.0)
        assert np.count_nonzero(np.asarray(hopping)) == 2 * 38


def test_netket_style_neighbor_shells_and_short_periodic_ring():
    with jax.enable_x64():
        chain = Lattice.from_geometry([[1.0]], (5,), pbc=False, max_neighbor_order=2)
        assert chain.edges(filter_color=0).shape == (4, 2)
        assert chain.edges(filter_color=1).shape == (3, 2)
        assert chain.edges().shape == (7, 2)

        ring = Lattice.from_geometry([[1.0]], (2,), pbc=True)
        np.testing.assert_allclose(ring.hopping_matrix(), [[0.0, -1.0], [-1.0, 0.0]], atol=0.0)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(np.asarray(ring.hopping_matrix())),
            np.sort(np.asarray(ring.dispersion()).ravel()),
            atol=2e-15,
        )


def test_netket_kagome_example_automatic_edges():
    with jax.enable_x64():
        primitive = np.array([[1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]])
        offsets = np.array([primitive[0] / 2.0, primitive[1] / 2.0, primitive.sum(axis=0) / 2.0])
        lattice = Lattice.from_geometry(primitive, (3, 3), site_offsets=offsets)

        assert lattice.n_sites == 27
        assert lattice.edges().shape == (54, 2)
        np.testing.assert_array_equal(lattice.basis_coords[:6], [[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 0], [0, 1, 1], [0, 1, 2]])
        np.testing.assert_allclose(lattice.hopping_matrix(), lattice.hopping_matrix().T, atol=0.0)
