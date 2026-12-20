"""Build interacting Hamiltonians with OperatorSum and run drivers without custom energy code."""

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng


def main():
    # 1. Interacting spinless fermion ring built purely from lattice + OperatorSum
    lat = ng.lattice.PeriodicLattice.chain(6)
    t_mat = lat.hopping_matrix(t=1.0)
    V_mat = 1.5 * lat.adjacency_matrix()
    H_ferm = (
        ng.operator.fermion_quadratic_word(t_mat)
        + ng.operator.fermion_density_density_word(V_mat)
    )

    init_f = ng.vqs.FermionGaussian.fermi_sea(t_mat, n_occ=3)
    sol = ng.driver.GroundState(
        H_ferm, init_f, dt=0.25, solver="lbfgs", normal_only=True
    ).solve(tol=1e-10, max_steps=400).checked()
    print(f"Interacting fermion ring (OperatorSum): E0 = {float(sol.value.expect(H_ferm)):.8f}")

    # 2. Bose-Hubbard ring via OperatorSum matches analytic BoseHubbard to machine precision
    U, mu = 1.8, 0.7
    H_bh_sum = (
        ng.operator.boson_quadratic_word(t_mat - mu * jnp.eye(6), kind="boson_hopping")
        + ng.operator.boson_density_density_word(U * jnp.eye(6))
    )
    H_bh_ref = ng.operator.BoseHubbard(t_mat - mu * jnp.eye(6), jnp.asarray(U))
    psi0 = ng.vqs.BosonGaussian.coherent(jnp.full(6, 0.9))
    np.testing.assert_allclose(psi0.expect(H_bh_sum), psi0.expect(H_bh_ref), atol=1e-13)

    # Relax with GroundState and compute Bogoliubov modes directly on OperatorSum
    gs_b = ng.driver.GroundState(H_bh_sum, psi0, dt=0.02).solve(tol=1e-9, max_steps=3000).checked()
    freqs = np.sort(np.real(np.asarray(ng.observable.tangent.linearize(H_bh_sum, gs_b.value).modes().frequencies)))
    print(f"Bose-Hubbard OperatorSum: E0 = {float(gs_b.value.expect(H_bh_sum)):.8f}, lowest modes = {np.round(freqs[:3], 4)}")

    # 3. Symplectic GL4 real-time quench directly on OperatorSum
    H_quench = ng.operator.boson_quadratic_word(t_mat, kind="boson_hopping")
    E_q0 = float(gs_b.value.expect(H_quench))
    evolved = ng.driver.RealTime(H_quench, gs_b.value, dt=0.05, integrator="gl4").run(100)
    drift = abs(float(evolved.expect(H_quench)) - E_q0)
    print(f"GL4 quench on OperatorSum (100 steps): |ΔE| = {drift:.2e}")
    assert drift < 1e-13


if __name__ == "__main__":
    with jax.enable_x64():
        main()
