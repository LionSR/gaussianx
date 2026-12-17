"""A stationary Slater determinant need not be an eigenstate of the Hubbard dimer."""

from math import isclose

import jax
import jax.numpy as jnp

import vargaussx as ng


def main():
    t, U = 1.0, 1.5
    H = ng.operator.Hubbard(jnp.array([[0.0, -t], [-t, 0.0]]), U)

    # One electron of each spin in the bonding orbital: N↓ = N↑ = 1.
    bonding = jnp.ones((2, 1)) / jnp.sqrt(2.0)
    psi = ng.vqs.SpinSlater(down=bonding, up=bonding)
    E = psi.expect(H)
    var = H.variance_components(psi)

    # The uniform Hartree shift U/2 leaves the orbital stationary.
    assert psi.entropy() == 0
    assert isclose(E, -2 * t + U / 2)
    assert isclose(var.singles, 0.0, abs_tol=1e-24)

    # Hopping is sharp, but double occupancy is 0 or 1 with equal probability.
    assert isclose(var.doubles, U**2 / 4)
    print(f"E = {E:.6f}, projected speed² = {var.singles:.2e}")
    print(f"Var(H) = {var.total:.6f} (doubles: {var.doubles:.6f})")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
