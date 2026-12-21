"""Honeycomb hopping bands and the total energy of a two-electron Hubbard state."""

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng


def main():
    a = np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    lattice = ng.lattice.Lattice.from_unit_cell(
        a, (3, 3), basis=[[0, 0], [1 / 3, 1 / 3]], shells=2
    )
    t, t_prime, U = 1.0, -0.1, 4.0
    hopping = (t, t_prime)
    H = ng.operator.Hubbard.from_lattice(lattice, U=U, t=hopping)

    # At K the nearest-neighbor terms cancel. Second neighbors shift both bands.
    K = (lattice.reciprocal_vectors[0] - lattice.reciprocal_vectors[1]) / 3
    bands = lattice.dispersion(hopping)
    at_K = bands[lattice.momentum_index(K)]
    np.testing.assert_allclose(at_K, 3 * t_prime, atol=1e-14)
    np.testing.assert_allclose(
        np.sort(bands.ravel()), np.linalg.eigvalsh(H.hopping), atol=1e-14
    )
    print(f"One-particle energies at K: {at_K}")

    # Each site has three first and six second neighbors. Two electrons
    # in the uniform orbital occupy the same site with probability 1/N.
    orbital = jnp.ones((lattice.n_sites, 1)) / jnp.sqrt(lattice.n_sites)
    state = ng.vqs.SpinSlater(down=orbital, up=orbital)
    energy = state.expect(H)
    expected = 2 * (-3 * t - 6 * t_prime) + U / lattice.n_sites
    np.testing.assert_allclose(energy, expected, atol=1e-14)
    print(f"Two-electron total energy: {energy:.8f}")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
