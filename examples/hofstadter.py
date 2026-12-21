r"""Hofstadter hopping and chiral spin exchange at one third of a flux quantum."""

import jax
import numpy as np

import gaussianx as ng


def main():
    torus = ng.lattice.Lattice.from_unit_cell(
        np.eye(2), (3, 3), bonds=[(0, 0, (1, 0)), (0, 0, (0, 1))]
    )
    # Landau gauge. Only the y hops have a phase, which advances with x.
    x = torus.cells[:, 0]
    t = np.column_stack((np.ones_like(x), np.exp(2j * np.pi * x / 3)))
    hopping = torus.hopping_matrix(t)

    # A spin flip hops with amplitude -(J + iD)/2. D multiplies
    # S_i^x S_j^y - S_i^y S_j^x along each positive bond.
    J, D = 2 * t.real, 2 * t.imag
    exchange = np.zeros((*t.shape, 3, 3))
    exchange[..., 0, 0] = exchange[..., 1, 1] = J
    exchange[..., 0, 1] = -D
    exchange[..., 1, 0] = D
    spins = ng.operator.SpinHamiltonian.from_lattice(
        torus, exchange=exchange, pauli=False
    )
    one_flip = ng.fock.to_dense(spins, ng.fock.SpinFock(torus.n_sites, n_up=1))
    np.testing.assert_allclose(one_flip, hopping, rtol=0, atol=1e-14)

    # Each allowed y momentum cyclically permutes the diagonal (-2, 1, 1)
    # of the three-site x ring. All three blocks have the same eigenvalues.
    levels = np.linalg.eigvalsh(one_flip)
    expected = np.repeat([-1 - np.sqrt(3), -1 + np.sqrt(3), 2], 3)
    np.testing.assert_allclose(levels, expected, rtol=0, atol=1e-14)
    print("One-spin-flip energies")
    print(levels.reshape(3, 3))


if __name__ == "__main__":
    with jax.enable_x64():
        main()
