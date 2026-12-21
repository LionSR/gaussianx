r"""Phonon-assisted hopping in a one-electron Su–Schrieffer–Heeger dimer."""

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import fock, lattice, operator as op, vqs


def main():
    omega, t, g = 1.4, 0.7, 0.25
    dimer = lattice.Lattice.rectangular((2,), pbc=False)
    bare = op.DensityPhonon.from_lattice(dimer, omega_b=omega, t=t, g=0.0)

    # B = c₁† c₀ + c₀† c₁. The hopping changes with the extension x₁ - x₀.
    B = -dimer.hopping_matrix()
    stretch = op.boson_linear_word(jnp.array([-1.0, 1.0, 0.0, 0.0]))
    coupling = op.product_word(
        (stretch, op.fermion_quadratic_word(B)), coeff=g, sector="bose_fermi"
    )
    H = bare.to_operator_sum() + coupling

    # In the bonding orbital B has eigenvalue +1. Completing the two squares
    # gives opposite coherent displacements and a total shift -2g²/ω.
    phonons = vqs.BosonGaussian.coherent(jnp.array([g, -g]) / omega)
    electron = vqs.FermionGaussian.fermi_sea(-B, 1)
    state = vqs.ProductGaussian(phonons, electron)
    exact = omega - t - 2 * g**2 / omega  # Includes the two zero-point energies.
    np.testing.assert_allclose(state.expect(H), exact, rtol=0, atol=1e-14)
    space = fock.ProductSpace(
        (fock.BosonFock(2, 8), fock.FermionFock(2, n_particles=1))
    )
    levels = np.linalg.eigvalsh(fock.to_dense(H, space))
    np.testing.assert_allclose(levels[0], exact, rtol=0, atol=1e-12)
    print(f"Ground energy including zero point   {exact:.10f}")
    print(f"Binding energy   {2 * g**2 / omega:.10f}")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
