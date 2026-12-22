"""Tests for gaussianx.models.tv_beyond_mf (arXiv:2611.19313)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.models.tv_beyond_mf import (
    TVLatticeSpec,
    _krylov_sh_m2_matrices_jit,
    binder_chain_statistics,
    build_krylov_gram_matrices,
    igasampling_tv,
    krylov_m2_matrix,
    minimize_variance,
    random_half_filled_slater,
    rgasampling_tv_exact_or_mcmc,
    select_krylov_orbitals,
    solve_krylov_min_variance,
    tdvp_imag_time_1rdm,
    tdvp_real_time_orbitals,
    thermal_mf_tv,
    tv_energy_and_mf,
    tv_staggered_moments,
    tv_subsystem_entropy,
    tv_variance_pure,
)
from gaussianx.operator.contraction import slater_tv_variance
from gaussianx.vqs import SlaterKet


def test_tv_energy_variance_moments_match_ed_machine_precision():
    """Verify O(N^2) energy, variance, M2, m4, and 2x2 entropy against exact Fock ED on 4x2 sites."""
    with jax.enable_x64():
        spec = TVLatticeSpec(Lx=4, Ly=2, J=1.0, V=1.2)
        adj = spec.adjacency
        edges = jnp.asarray(spec.lattice.edges(), dtype=jnp.int32)
        eta = jnp.asarray(spec.lattice.sublattice_signs(), dtype=jnp.float64)

        U = random_half_filled_slater(8, seed=3)
        P = U @ U.conj().T

        E_fast, _ = tv_energy_and_mf(P, adj, J=spec.J, V=spec.V)
        var_fast = tv_variance_pure(P, adj, edges, J=spec.J, V=spec.V)
        var_op = slater_tv_variance(
            spec.J * adj, spec.V * adj, SlaterKet(orbitals=U), offset=jnp.full((8,), -0.5)
        )
        assert abs(float(var_fast) - float(var_op)) < 1e-11

        space = fock.FermionFock(8, 4)
        H = fock.compile_operator(spec.as_operator_sum(), space)
        psi = fock.state_vector(SlaterKet(orbitals=U), space)
        assert abs(float(E_fast) - float(fock.expect(H, psi).real)) < 1e-11
        assert abs(float(var_fast) - float(fock.variance(H, psi))) < 1e-10

        # Check M2 and m4 via Levitov-Lesovik cumulants against the exact distribution
        m_vals = np.asarray(space.occupations) @ spec.lattice.sublattice_signs() / 8.0
        probs = np.abs(np.asarray(psi)) ** 2
        m2_ref = float(np.sum(probs * (m_vals**2)))
        m4_ref = float(np.sum(probs * (m_vals**4)))
        m2_fast, m4_fast = tv_staggered_moments(P, eta)
        assert abs(float(m2_fast) - m2_ref) < 1e-12
        assert abs(float(m4_fast) - m4_ref) < 1e-12

        # Check 2x2 subsystem entropy vs exact Fock RDM
        plaquette = (0, 1, 2, 3)
        exact = fock.vn_entropy(fock.partial_trace(psi, space, plaquette))
        assert abs(float(tv_subsystem_entropy(P, jnp.asarray(plaquette)) - exact)) < 1e-12


def test_minimum_variance_at_fixed_energy():
    """The constrained minimization converges and keeps the energy and the purity while the variance drops."""
    with jax.enable_x64():
        spec = TVLatticeSpec(Lx=4, Ly=4, J=1.0, V=1.0)
        adj = spec.adjacency
        edges = jnp.asarray(spec.lattice.edges(), dtype=jnp.int32)

        U0 = random_half_filled_slater(16, seed=11)
        P0 = U0 @ U0.conj().T
        E0, _ = tv_energy_and_mf(P0, adj, J=spec.J, V=spec.V)
        var0 = float(tv_variance_pure(P0, adj, edges, J=spec.J, V=spec.V))

        opt = minimize_variance(P0, spec)
        assert opt.converged
        P_opt, var_opt, E_opt = opt.value, opt.objective, opt.aux["energy"]
        assert abs(float(E_opt) - float(E0)) < 1e-9
        assert float(var_opt) < 0.7 * var0
        # Purity preserved
        assert float(jnp.max(jnp.abs(P_opt @ P_opt - P_opt))) < 1e-12


@pytest.mark.slow
def test_real_time_krylov_subspace_lowers_variance():
    """Real-time Slater orbitals conserve energy, and their superposition has a smaller variance than any one of them."""
    with jax.enable_x64():
        spec = TVLatticeSpec(Lx=4, Ly=2, J=1.0, V=1.0)
        adj = spec.adjacency
        U0 = random_half_filled_slater(8, seed=11)
        E0, _ = tv_energy_and_mf(U0 @ U0.conj().T, adj, J=spec.J, V=spec.V)
        var0 = float(tv_variance_pure(U0 @ U0.conj().T, adj, jnp.asarray(spec.lattice.edges()), J=spec.J, V=spec.V))

        # Real-time TDVP preserves energy and Krylov subspace lowers variance below single Slater
        U_traj = tdvp_real_time_orbitals(U0, spec, dt=0.05, n_steps=40, sub_steps=4)
        E_end, _ = tv_energy_and_mf(U_traj[-1] @ U_traj[-1].conj().T, adj, J=spec.J, V=spec.V)
        assert abs(float(E_end) - float(E0)) < 1e-6

        U_sel, _ = select_krylov_orbitals(U_traj, eta_tol=1e-10)
        res = solve_krylov_min_variance(U_sel, spec)
        assert res["variance"] < 0.6 * var0
        M2 = krylov_m2_matrix(U_sel, jnp.asarray(spec.lattice.sublattice_signs()))
        m2_k = np.vdot(res["coeffs"], M2 @ res["coeffs"]).real / spec.lattice.n_sites**2
        assert 0.0 <= m2_k <= 1.0


def test_thermal_mf_and_igasampling_ordering():
    """Verify thermal MF and iGasampling exhibit low-T CDW ordering and high-T disorder."""
    with jax.enable_x64():
        spec = TVLatticeSpec(Lx=4, Ly=4, J=1.0, V=1.0)
        mf_lo = thermal_mf_tv(spec, beta=5.0)
        mf_hi = thermal_mf_tv(spec, beta=0.5)
        assert mf_lo["M2"] > 0.12
        assert mf_hi["M2"] < 0.04

        # Check imaginary-time log-norm in non-interacting V=0 limit equals exact Tr(e^{-beta H}) ratio
        spec0 = TVLatticeSpec(Lx=2, Ly=2, J=1.0, V=0.0)
        adj0 = spec0.adjacency
        P_cb = jnp.diag(jnp.array([1.0, 0.0, 0.0, 1.0]))
        _, lw_tdvp = tdvp_imag_time_1rdm(P_cb, adj0, tau_final=0.4, n_steps=32, J=1.0, V=0.0)
        # Exact <psi| e^{-2 tau H} |psi> for V=0: det(U^dag e^{-2 tau h} U)
        eH = jax.scipy.linalg.expm(-0.8 * adj0)
        U_cb = jnp.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
        lw_exact = float(jnp.log(jnp.linalg.det(U_cb.T @ eH @ U_cb)))
        assert abs(float(lw_tdvp) - lw_exact) < 1e-7

        # Quick iGasampling smoke check
        mc = igasampling_tv(spec, beta=4.0, n_chains=8, n_burnin=40, n_samples=80, n_it_steps=12, seed=0)
        assert mc["M2"] > 0.05
        assert 0.05 < mc["accept_rate"] < 0.99


def test_binder_chain_statistics_jackknife_and_pooling():
    """U4 is the plug-in Binder cumulant, its error the leave-one-chain-out jackknife, and pooling is concatenation."""
    rng = np.random.default_rng(5)
    m2 = 0.01 + 0.002 * rng.random(12)
    m4 = 3.0 * m2**2 * (0.6 + 0.1 * rng.random(12))
    stats = binder_chain_statistics(m2, m4)
    assert stats["U4"] == pytest.approx(1.0 - m4.mean() / (3.0 * m2.mean() ** 2), rel=1e-14)
    assert stats["M2_err"] == pytest.approx(m2.std(ddof=1) / np.sqrt(12), rel=1e-14)
    jk = np.array([1.0 - np.delete(m4, c).mean() / (3.0 * np.delete(m2, c).mean() ** 2) for c in range(12)])
    assert stats["U4_err"] == pytest.approx(np.sqrt(11 / 12 * np.sum((jk - jk.mean()) ** 2)), rel=1e-10)
    halves = [binder_chain_statistics(m2[s], m4[s]) for s in (slice(0, 6), slice(6, 12))]
    pooled = binder_chain_statistics(*(np.concatenate([h[k] for h in halves]) for k in ("M2_chain", "m4_chain")))
    assert pooled["U4"] == stats["U4"] and pooled["U4_err"] == stats["U4_err"]


def test_rgasampling_kinetic_sign_matches_tdvp_and_ed():
    """Verify rGasampling projects the same +J Hamiltonian as TDVP and reproduces exact 4x2 canonical M2(beta)."""
    with jax.enable_x64():
        spec = TVLatticeSpec(Lx=4, Ly=2, J=1.0, V=1.0)
        adj = spec.adjacency
        eta = jnp.asarray(spec.lattice.sublattice_signs(), dtype=jnp.float64)

        # 1. Consistency between tdvp_real_time_orbitals, build_krylov_gram_matrices, and rGasampling's kernel
        U0 = np.zeros((spec.n_sites, spec.n_occ), dtype=np.complex128)
        for col in range(spec.n_occ):
            U0[col, col] = 1.0
        U0_j = jnp.asarray(U0)
        E0, _ = tv_energy_and_mf(U0_j @ U0_j.conj().T, adj, J=spec.J, V=spec.V)

        # Reuse (Lx=4, Ly=2, n_steps=40, sub_steps=2) so TDVP compiles once for both checks below
        U_traj = tdvp_real_time_orbitals(U0_j, spec, dt=0.05, n_steps=40, sub_steps=2)
        U_sel = U_traj[:21:5]
        S_op, H_op, _ = build_krylov_gram_matrices(U_sel, spec)
        # Diagonal energy under spec.as_operator_sum() is conserved along the TDVP trajectory
        diag_op = np.real(np.diag(H_op))
        assert float(np.max(np.abs(diag_op - float(E0)))) < 1e-5

        # On a regular periodic lattice at half-filling, omitting the -1/2 offset shifts H by a constant C * S
        const_shift = -0.125 * spec.V * float(jnp.sum(adj))
        S_pos, H_pos, _ = _krylov_sh_m2_matrices_jit(U_sel, float(spec.J) * adj, float(spec.V) * adj, eta)
        assert float(np.max(np.abs(np.asarray(S_pos) - S_op))) < 1e-12
        assert float(np.max(np.abs(np.asarray(H_pos) + const_shift * np.asarray(S_pos) - H_op))) < 1e-12

        # Flipping the hopping sign breaks both matrix equality and energy conservation by O(1)
        S_neg, H_neg, _ = _krylov_sh_m2_matrices_jit(U_sel, -float(spec.J) * adj, float(spec.V) * adj, eta)
        diag_neg = np.real(np.diag(np.asarray(H_neg))) + const_shift
        assert float(np.max(np.abs(diag_neg - float(E0)))) > 1.0
        assert float(np.max(np.abs(np.asarray(H_neg) + const_shift * np.asarray(S_neg) - H_op))) > 1.0

        # 2. End-to-end rGasampling vs exact canonical Fock ED on 4x2 (all 70 half-filled states enumerated)
        betas = 1.0 / np.array([0.7, 1.0, 1.5])
        space = fock.FermionFock(spec.n_sites, spec.n_occ)
        evals, evecs = fock.eigh(fock.compile_operator(spec.as_operator_sum(), space))
        evals_np = np.asarray(evals, dtype=np.float64)
        evecs_np = np.asarray(evecs)
        m_vals = np.asarray(space.occupations) @ np.asarray(eta) / spec.n_sites
        m2_eig = np.einsum("ij,i,ij->j", evecs_np.conj(), m_vals**2, evecs_np).real
        ed_m2 = np.array(
            [
                float(np.sum(np.exp(-b * (evals_np - evals_np[0])) * m2_eig) / np.sum(np.exp(-b * (evals_np - evals_np[0]))))
                for b in betas
            ]
        )

        # 4x2 has 4 interaction shells of sizes {2, 30, 32, 6}; n_fock_samples=128 enumerates all 70 states exactly
        rga = rgasampling_tv_exact_or_mcmc(spec, betas, dt=0.05, t_max_list=(2.0,), n_fock_samples=128, seed=0)[2.0]
        rel_err = np.abs(rga - ed_m2) / ed_m2
        assert float(np.max(rel_err)) < 0.06
        assert float(np.max(rel_err[1:])) < 0.035

        # Bipartite J -> -J symmetry leaves canonical M2(beta) invariant
        spec_neg_j = TVLatticeSpec(Lx=4, Ly=2, J=-1.0, V=1.0)
        rga_neg_j = rgasampling_tv_exact_or_mcmc(
            spec_neg_j, betas, dt=0.05, t_max_list=(2.0,), n_fock_samples=128, seed=0
        )[2.0]
        assert np.allclose(rga_neg_j, rga, atol=1e-12, rtol=1e-12)
