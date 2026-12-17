"""Parity-decoupled Kondo chain: pure-JAX Cayley-BB, symplectic GL4, Equinox checkpoint."""

import os
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng


def main():
    # 1. Folded 1D anisotropic Kondo chain in the SpinParityDecoupling frame
    H_tmp = ng.models.kondo_parity.folded_kondo_chain(L=8, J_perp=1.2, J_par=1.2)
    seed, sigma_x = ng.models.kondo_parity.kondo_singlet_seed(H_tmp.h_bath)
    H = ng.models.kondo_parity.folded_kondo_chain(
        L=8, J_perp=1.2, J_par=1.2, sigma_x_imp=sigma_x
    )

    # 2. Pure-JAX Riemannian Cayley-BB solver via the unified GroundState driver
    gs = ng.driver.GroundState(
        H, seed, dt=0.25, method="cayley_bb", normal_only=False
    ).solve(tol=1e-9, max_steps=400)
    E0 = float(gs.state.expect(H))
    chi = H.spin_correlations(gs.state)
    print(
        f"Kondo ground state: steps = {gs.steps}, E0 = {E0:.8f}, "
        f"sum_l <S_imp · S_l> = {float(chi.sum_chi):.6f}"
    )

    # 3. Quench J_perp and verify symplectic GL4 preserves energy & purity
    H_quench = ng.models.kondo_parity.folded_kondo_chain(
        L=8, J_perp=0.6, J_par=1.2, sigma_x_imp=sigma_x
    )
    E_q0 = float(gs.state.expect(H_quench))
    evolved = ng.driver.RealTime(H_quench, gs.state, dt=0.05, integrator="gl4").run(80)
    drift = abs(float(evolved.expect(H_quench)) - E_q0)
    purity_err = float(
        jnp.max(jnp.abs(evolved.Gamma_f @ evolved.Gamma_f - evolved.Gamma_f))
    )
    print(f"GL4 quench (80 steps): |ΔE| = {drift:.2e}, max|Γ²-Γ| = {purity_err:.2e}")
    assert drift < 1e-10 and purity_err < 1e-8

    # 4. Zero-boilerplate checkpointing with Equinox (template matches complex128 dtype)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "kondo_gs.eqx")
        eqx.tree_serialise_leaves(path, gs.state)
        template = ng.vqs.FermionGaussian(jnp.zeros_like(seed.Gamma_f, dtype=jnp.complex128))
        restored = eqx.tree_deserialise_leaves(path, template)
        np.testing.assert_allclose(restored.Gamma_f, gs.state.Gamma_f, atol=0.0)
    print("Equinox checkpoint round-trip exact.")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
