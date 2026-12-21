r"""One spin flip, a vibrating lattice and a single fermion on a kagome cylinder."""

import jax
import numpy as np

import gaussianx as ng


def main():
    a = [[1.0, 0.0], [0.5, np.sqrt(3) / 2]]
    lat = ng.lattice.Lattice.from_unit_cell(
        a,
        (2, 2),
        basis=[[0, 0], [0.5, 0], [0, 0.5]],
        pbc=(False, True),
    )
    n = lat.n_sites
    J = 0.8

    # A polarized spin-1/2 ferromagnet contributes -J/4 per bond.
    spins = ng.operator.SpinHamiltonian.from_lattice(lat, J_xy=J, J_zz=J, pauli=False)
    one_flip = ng.fock.to_dense(spins, ng.fock.SpinFock(n, n_up=1))
    polarized = -J * len(lat.edges()) / 4
    magnon = np.linalg.eigvalsh(one_flip) - polarized

    # The spring matrix is twice the one-magnon Hamiltonian above the ground state.
    springs = ng.operator.Harmonic.from_lattice(lat, omega_sq=0.0, coupling=J)
    omega_sq = np.linalg.eigvalsh(springs.h_b[:n, :n])

    # At open edges a site has fewer neighbors. A local potential J times
    # the degree turns the tight-binding matrix into the same Laplacian.
    degree = np.bincount(lat.edges().ravel(), minlength=n)
    fermions = ng.operator.QuadraticFermion.from_lattice(lat, t=J, mu=-J * degree)
    one_particle = ng.fock.to_dense(fermions, ng.fock.FermionFock(n, n_particles=1))
    energy = np.linalg.eigvalsh(one_particle)

    np.testing.assert_allclose(omega_sq, 2 * magnon, rtol=0, atol=1e-13)
    np.testing.assert_allclose(omega_sq, energy, rtol=0, atol=1e-13)
    print("Lowest nonzero mode")
    print(f"  Spin-flip energy    {magnon[1]:.8f}")
    print(f"  Frequency squared   {omega_sq[1]:.8f}")
    print(f"  Fermion energy      {energy[1]:.8f}")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
