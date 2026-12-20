"""Bose–Hubbard Gaussian ground state, Bloch solver, and Bogoliubov excitation spectrum."""

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng


def main():
    L, J, U, n_target = 8, 1.0, 2.0, 1.0

    # 1. O(N) translation-invariant Bloch solver at fixed density n = 1
    bloch, mu = ng.models.bose_hubbard.solve_bloch_fixed_density(
        (L,), U=U, n=n_target, T=0.0, J=J
    )
    lat = ng.lattice.PeriodicLattice.chain(L)
    H = ng.operator.BoseHubbard(lat.hopping_matrix(t=J) - mu * jnp.eye(L), jnp.asarray(U))

    # 2. Independent real-space BosonGaussian relaxation at the same mu
    init = ng.vqs.BosonGaussian.coherent(jnp.full(L, jnp.sqrt(n_target)))
    gs = ng.minimizers.minimize(H, init, "flow", dt=0.02, tol=1e-9, max_steps=3000).checked()

    e_bloch = float(bloch.energy_from_dispersion(lat.dispersion(J=J, mu=mu), U)) / L
    e_real = float(gs.value.expect(H)) / L

    # 3. Linearized Gaussian tangent-space excitation spectrum
    lin = ng.observable.tangent.linearize(H, gs.value)
    freqs = np.sort(np.real(np.asarray(lin.modes().frequencies)))

    print(f"mu = {mu:.6f} | E/L: Bloch = {e_bloch:.8f}, real-space = {e_real:.8f}")
    print(f"Lowest 4 positive Bogoliubov modes: {np.round(freqs[:4], 5)}")
    np.testing.assert_allclose(e_real, e_bloch, atol=1e-7)
    # Gapless Goldstone mode (k = 0) plus gapped phonon excitations
    assert freqs[0] < 1e-4 and freqs[1] > 0.5


if __name__ == "__main__":
    with jax.enable_x64():
        main()
