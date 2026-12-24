"""Comprehensive `quimb`-bridged tests for `gaussianx.tn` (multi-statistics MPO, DMRG2, TDVP2, Fishman-White, NGSMPS)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock, vqs
from gaussianx.operator.bose_hubbard import BoseHubbard, BosePolaronRecoil
from gaussianx.operator.coupled import DensityPhonon, SpinBosonSystem
from gaussianx.operator.hubbard import Hubbard
from gaussianx.operator.quadratic import Harmonic, QuadraticFermion
from gaussianx.operator.spin import SpinHamiltonian
from gaussianx.operator.terms import (
    fermion_density_density_word,
    fermion_quadratic_word,
    fermion_spin_exchange_word,
)


# ---------------------------------------------------------------------------
# 1. General build_mpo -> quimb.MatrixProductOperator vs gaussianx.fock (< 1e-12)
# ---------------------------------------------------------------------------


def test_build_mpo_matches_fock_across_all_statistics():
    """build_mpo compiles Hubbard, QuadraticFermion (spinless + BdG), BoseHubbard, Harmonic, BosePolaronRecoil, SpinHamiltonian, DensityPhonon, and OperatorSum to < 1e-12."""
    qtn = pytest.importorskip("quimb.tensor")
    pytest.importorskip("quspin")
    from gaussianx.ed import QuSpinEDBackend
    from gaussianx.tn import (
        BosonSite,
        SpinSite,
        SpinfulFermionSite,
        SpinlessFermionSite,
        build_mpo,
        exact_ket_to_mps,
        mps_expect_local,
        mps_expect_mpo,
        mps_expect_two_site,
        mps_spin_correlations,
        snake_order_2d,
    )

    with jax.enable_x64():
        rng = np.random.default_rng(101)

        # A. Spinless QuadraticFermion (normal + anomalous BdG pairing) + t-V OperatorSum
        N_sl = 4
        h11 = rng.normal(scale=0.6, size=(N_sl, N_sl))
        h11 = 0.5 * (h11 + h11.T)
        Delta = rng.normal(scale=0.35, size=(N_sl, N_sl))
        Delta = 0.5 * (Delta - Delta.T)
        H_bdg = jnp.block(
            [[jnp.asarray(h11), jnp.asarray(Delta)], [-jnp.asarray(Delta), -jnp.asarray(h11)]]
        )
        H_qf = QuadraticFermion(H_bdg, constant=0.25)
        sites_sl = [SpinlessFermionSite()] * N_sl
        mpo_qf = build_mpo(H_qf, sites_sl, mpo_cutoff=1e-12)
        assert isinstance(mpo_qf, qtn.MatrixProductOperator)
        np.testing.assert_allclose(
            np.asarray(mpo_qf.to_dense()),
            np.asarray(fock.to_dense(H_qf, fock.FermionFock(N_sl))),
            atol=1e-12,
        )

        V_raw = rng.normal(scale=0.5, size=(N_sl, N_sl))
        V_tv = jnp.asarray(0.5 * (V_raw + V_raw.T))
        off_tv = jnp.asarray([0.1, -0.2, 0.3, -0.15])
        H_tv = fermion_quadratic_word(jnp.asarray(h11)) + fermion_density_density_word(
            V_tv, offset=off_tv
        ) + 0.4
        mpo_tv = build_mpo(H_tv, sites_sl, mpo_cutoff=1e-12)
        np.testing.assert_allclose(
            np.asarray(mpo_tv.to_dense()),
            np.asarray(fock.to_dense(H_tv, fock.FermionFock(N_sl))),
            atol=1e-12,
        )

        # B. Bosonic BoseHubbard, Harmonic, and BosePolaronRecoil
        N_b = 3
        sites_b = [BosonSite(cutoff=3)] * N_b
        b_sp = fock.BosonFock(N_b, cutoff=4)

        H_bh = BoseHubbard.ring_1d(N_b, J=0.9, U=1.7, mu=0.45)
        mpo_bh = build_mpo(H_bh, sites_b, mpo_cutoff=1e-12)
        np.testing.assert_allclose(
            np.asarray(mpo_bh.to_dense()), np.asarray(fock.to_dense(H_bh, b_sp)), atol=1e-12
        )

        hb_mat = rng.normal(scale=0.25, size=(2 * N_b, 2 * N_b))
        hb_mat = 0.5 * (hb_mat + hb_mat.T) + 1.5 * np.eye(2 * N_b)
        lin_b = jnp.asarray(rng.normal(scale=0.3, size=(2 * N_b,)))
        H_harm = Harmonic(jnp.asarray(hb_mat), lin_b, constant=-0.3)
        mpo_harm = build_mpo(H_harm, sites_b, mpo_cutoff=1e-12)
        np.testing.assert_allclose(
            np.asarray(mpo_harm.to_dense()), np.asarray(fock.to_dense(H_harm, b_sp)), atol=1e-12
        )

        V_bp = rng.normal(scale=0.2, size=(N_b, N_b))
        V_bp = 0.5 * (V_bp + V_bp.T)
        W_bp = rng.normal(scale=0.2, size=(N_b, N_b))
        W_bp = 0.5 * (W_bp + W_bp.T)
        H_bpr = BosePolaronRecoil(
            omega=jnp.array([1.2, 1.5, 1.8]), V=jnp.asarray(V_bp), W=jnp.asarray(W_bp)
        )
        mpo_bpr = build_mpo(H_bpr, sites_b, mpo_cutoff=1e-12)
        np.testing.assert_allclose(
            np.asarray(mpo_bpr.to_dense()), np.asarray(fock.to_dense(H_bpr, b_sp)), atol=1e-12
        )

        # C. SpinHamiltonian: S=1/2 Heisenberg XXZ (complex h_y) & S=1 TFIM (pauli=True)
        N_sp = 4
        adj = jnp.diag(jnp.ones(N_sp - 1), 1) + jnp.diag(jnp.ones(N_sp - 1), -1)
        H_heis = SpinHamiltonian.xxz_exchange(
            -1.0 * adj,
            -1.3 * adj,
            h=jnp.asarray(rng.normal(scale=0.2, size=(N_sp, 3))),
            pauli=False,
        )
        mpo_heis = build_mpo(H_heis, [SpinSite(0.5, pauli=False)] * N_sp, mpo_cutoff=1e-12)
        np.testing.assert_allclose(
            np.asarray(mpo_heis.to_dense()),
            np.asarray(fock.to_dense(H_heis, fock.SpinFock(N_sp, spin=0.5))),
            atol=1e-12,
        )

        H_tfim_s1 = SpinHamiltonian.tfim_chain(3, J=0.8, g=0.55, h_z=0.15, periodic=False, pauli=True)
        mpo_s1 = build_mpo(H_tfim_s1, [SpinSite(1.0, pauli=False)] * 3, mpo_cutoff=1e-12)
        np.testing.assert_allclose(
            np.asarray(mpo_s1.to_dense()),
            np.asarray(fock.to_dense(H_tfim_s1, fock.SpinFock(3, spin=1.0))),
            atol=1e-12,
        )
        assert (mpo_heis.dtype, mpo_s1.dtype) == ("complex128", "float64")

        # D. Heterogeneous DensityPhonon: SpinlessFermion + BosonSite(3)
        N_dp = 2
        t_dp = jnp.array([[0.1, -1.0], [-1.0, -0.2]], dtype=jnp.float64)
        K_x = jnp.array([[1.4, 0.2], [0.2, 1.6]], dtype=jnp.float64)
        K_p = jnp.array([[1.4, 0.0], [0.0, 1.6]], dtype=jnp.float64)
        B_x = jnp.array([[0.6, 0.15], [0.15, 0.5]], dtype=jnp.float64)
        V_dp = jnp.array([[0.0, 0.4], [0.4, 0.0]], dtype=jnp.float64)
        H_dp = DensityPhonon(t_dp, K_x, K_p, B_x, V=V_dp, constant=0.3)

        sites_grouped = [SpinlessFermionSite(), SpinlessFermionSite(), BosonSite(3), BosonSite(3)]
        mpo_dp_g = build_mpo(H_dp, sites_grouped, mpo_cutoff=1e-12)
        prod_sp = fock.ProductSpace((fock.FermionFock(N_dp), fock.BosonFock(N_dp, cutoff=4)))
        H_dp_dense = fock.to_dense(H_dp, prod_sp)
        np.testing.assert_allclose(
            np.asarray(mpo_dp_g.to_dense()), np.asarray(H_dp_dense), atol=1e-12
        )

        sites_inter = [SpinlessFermionSite(), BosonSite(3), SpinlessFermionSite(), BosonSite(3)]
        mpo_dp_i = build_mpo(H_dp, sites_inter, mpo_cutoff=1e-12)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(np.asarray(mpo_dp_i.to_dense())),
            np.linalg.eigvalsh(np.asarray(H_dp_dense)),
            atol=1e-12,
        )

        # E. Spinful Hubbard + fermion_spin_exchange + mps_spin_correlations + mps_expect_local/two_site
        N_h = 4
        t_h = -jnp.diag(jnp.ones(N_h - 1), 1) - jnp.diag(jnp.ones(N_h - 1), -1)
        H_hub = Hubbard(t_h, 3.2)
        order = snake_order_2d(2, 2)
        mpo_hub = build_mpo(H_hub, [SpinfulFermionSite()] * N_h, site_order=order, mpo_cutoff=1e-12)
        sp_h = vqs.SpinSectorSpace.create(N_h, 2, 2)
        psi_h = rng.normal(size=sp_h.shape) + 1j * rng.normal(size=sp_h.shape)
        psi_h /= np.linalg.norm(psi_h)
        ket_h = vqs.ExactKet(jnp.asarray(psi_h), sp_h)
        mps_h = exact_ket_to_mps(ket_h, site_order=order, cutoff=1e-14)
        H_eff_h = vqs.EffectiveHubbardHamiltonian(
            t_mat=t_h,
            U=jnp.asarray(3.2),
            h_n=jnp.zeros((N_h,)),
            V_nn=jnp.zeros((N_h, N_h)),
            const_shift=jnp.asarray(0.0),
        )
        ed_h = QuSpinEDBackend(ket_h.space.n_sites, ket_h.space.n_dn, ket_h.space.n_up)
        sector_h = ed_h.sector_state(ket_h.psi, ket_h.space.occ_dn, ket_h.space.occ_up)
        np.testing.assert_allclose(
            mps_expect_mpo(mps_h, mpo_hub), float(ed_h.expect_operator(sector_h, H_eff_h)), atol=1e-12
        )

        # Verify mps_spin_correlations against fermion_spin_exchange MPO expectation
        J_raw = rng.normal(size=(N_h, N_h))
        J_ex = jnp.asarray(0.5 * (J_raw + J_raw.T))
        mpo_ex = build_mpo(
            fermion_spin_exchange_word(J_ex),
            [SpinfulFermionSite()] * N_h,
            site_order=order,
            mpo_cutoff=1e-12,
        )
        S_corr = mps_spin_correlations(mps_h, site_order=order)
        np.testing.assert_allclose(
            0.5 * float(jnp.sum(J_ex * S_corr)), mps_expect_mpo(mps_h, mpo_ex), atol=1e-12
        )

        # Verify mps_expect_local and mps_expect_two_site match the moments from QuSpin
        sf = SpinfulFermionSite()
        mom_ed = ed_h.moments(sector_h)
        n_loc = mps_expect_local(mps_h, sf.op("n_tot"), site_order=order)
        np.testing.assert_allclose(np.asarray(n_loc.real), np.asarray(mom_ed.density), atol=1e-12)
        rho_up = mps_expect_two_site(
            mps_h,
            sf.op("c_up_dag_F"),
            sf.op("c_up"),
            jw_string=jnp.diag(sf.op("F")),
            diag_op=jnp.diag(sf.op("n_up")),
            hermitian=True,
            site_order=order,
        )
        np.testing.assert_allclose(np.asarray(rho_up), np.asarray(mom_ed.one_rdm_up), atol=1e-12)


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (0, 2, 1, 3), (2, 0, 1, 3)])
def test_spins_and_modes_in_any_order(order):
    """Words number the spins 0, 1 and the modes 2, 3 of a chain separately, wherever they sit."""
    pytest.importorskip("quimb")
    from gaussianx.tn import BosonSite, SpinSite, build_mpo

    rng = np.random.default_rng(5)
    hopping = rng.normal(size=(2, 2))
    with jax.enable_x64():
        system = SpinBosonSystem(rng.normal(size=2), jnp.asarray(hopping + hopping.T), rng.normal(size=(2, 2)))
        space = fock.ProductSpace((fock.SpinFock(2), fock.BosonFock(2, 3)))
        dense = np.asarray(fock.to_dense(system.to_operator_sum(), space)).reshape((2, 2, 3, 3) * 2)
        dense = dense.transpose(*order, *(4 + k for k in order)).reshape(36, 36)
        mpo = build_mpo(system, [SpinSite() if k < 2 else BosonSite(2) for k in order])
        np.testing.assert_allclose(np.asarray(mpo.to_dense()), dense, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. solve_dmrg2 (quimb.tensor.DMRG2) across Bose-Hubbard, Spinless Holstein, Spin chains
# ---------------------------------------------------------------------------


def test_solve_dmrg2_multi_statistics_matches_fock():
    """solve_dmrg2 matches fock.ground_state to < 1e-10 on Bose-Hubbard, spinless t-V, Heisenberg, and heterogeneous DensityPhonon."""
    pytest.importorskip("quimb")
    from gaussianx.tn import (
        BosonSite,
        ElectronPhononSystem,
        SpinSite,
        SpinlessFermionSite,
        mps_entanglement_entropy,
        random_spinless_sector_mps,
        solve_dmrg2,
        solve_spinless_holstein_ngsmps,
    )

    with jax.enable_x64():
        # 1. 1D Bose-Hubbard (L=5, cutoff=3 -> d=4) in Mott (U=8) & Superfluid (U=1)
        for U_val, mu_val in ((8.0, 4.0), (1.0, 0.5)):
            L_b = 5
            t_open = (
                -jnp.diag(jnp.ones(L_b - 1), 1)
                - jnp.diag(jnp.ones(L_b - 1), -1)
                - mu_val * jnp.eye(L_b)
            )
            H_bh = BoseHubbard(t_open, jnp.full((L_b,), U_val))
            e_ed, _ = fock.ground_state(fock.compile_operator(H_bh, fock.BosonFock(L_b, cutoff=4)))
            res = solve_dmrg2(
                H_bh,
                [BosonSite(cutoff=3)] * L_b,
                max_bond=32,
                cutoffs=1e-12,
                tol=1e-11,
                max_sweeps=10,
                seed=7,
            )
            assert abs(res.objective - float(e_ed)) < 1e-10
            assert res.converged
            assert mps_entanglement_entropy(res.value, L_b // 2 - 1) > 0.0
        capped = solve_dmrg2(H_bh, [BosonSite(cutoff=3)] * L_b, max_bond=32, tol=1e-11, max_sweeps=1, seed=7)
        assert not capped.converged

        # 2. 1D spinless t-V (L=6, N=3) via penalty
        L_f = 6
        t_f = -jnp.diag(jnp.ones(L_f - 1), 1) - jnp.diag(jnp.ones(L_f - 1), -1)
        V_f = 1.5 * (jnp.diag(jnp.ones(L_f - 1), 1) + jnp.diag(jnp.ones(L_f - 1), -1))
        H_tv = fermion_quadratic_word(t_f) + fermion_density_density_word(V_f)
        e_tv_ed, _ = fock.ground_state(
            fock.compile_operator(H_tv, fock.FermionFock(L_f, n_particles=3))
        )
        res_tv = solve_dmrg2(
            H_tv,
            [SpinlessFermionSite()] * L_f,
            penalty_terms=[("n", 3.0, 20.0)],
            p0=random_spinless_sector_mps(L_f, 3, seed=11),
            max_bond=32,
            cutoffs=1e-12,
            tol=1e-11,
            max_sweeps=10,
        )
        assert abs(res_tv.objective - float(e_tv_ed)) < 1e-10

        # 3. 1D Spin-1/2 Heisenberg with complex transverse y-field (tests transpose_mpo_phys)
        L_s = 6
        adj_s = jnp.diag(jnp.ones(L_s - 1), 1) + jnp.diag(jnp.ones(L_s - 1), -1)
        h_s = jnp.zeros((L_s, 3)).at[:, 1].set(0.25).at[0, 2].set(0.1)
        H_heis = SpinHamiltonian.xxz_exchange(-adj_s, -adj_s, h=h_s, pauli=False)
        e_s_ed, _ = fock.ground_state(fock.compile_operator(H_heis, fock.SpinFock(L_s, spin=0.5)))
        res_s = solve_dmrg2(
            H_heis,
            [SpinSite(0.5, pauli=False)] * L_s,
            max_bond=32,
            cutoffs=1e-12,
            tol=1e-11,
            max_sweeps=10,
            seed=13,
        )
        assert abs(res_s.objective - float(e_s_ed)) < 1e-10

        # 4. Heterogeneous DensityPhonon (2 fermions + 2 bosons) directly via solve_dmrg2
        t_dp = jnp.array([[0.0, -1.0], [-1.0, 0.0]], dtype=jnp.float64)
        om_dp = 1.5 * jnp.eye(2, dtype=jnp.float64)
        g_dp = 0.7 * jnp.eye(2, dtype=jnp.float64)
        H_dp = DensityPhonon(t_dp, om_dp, om_dp, g_dp, constant=-1.5)
        sites_dp = [SpinlessFermionSite(), SpinlessFermionSite(), BosonSite(3), BosonSite(3)]
        prod_sp = fock.ProductSpace((fock.FermionFock(2, n_particles=1), fock.BosonFock(2, cutoff=4)))
        e_dp_ed, _ = fock.ground_state(fock.compile_operator(H_dp, prod_sp))
        res_dp = solve_dmrg2(
            H_dp,
            sites_dp,
            penalty_terms=[("n", 1.0, 20.0, [0, 1])],
            max_bond=32,
            cutoffs=1e-12,
            tol=1e-11,
            max_sweeps=10,
        )
        assert abs(res_dp.objective - float(e_dp_ed)) < 1e-10

        # 5. Spinless Holstein NGSMPS via quimb.tensor.DMRG2 satisfies exact variational bound vs Fock ED
        sys_sl = ElectronPhononSystem.chain_1d(4, t=1.0, omega=1.5, g0=math.sqrt(1.5 * 0.5), spinful=False)
        res_sl = solve_spinless_holstein_ngsmps(
            sys_sl, 2, max_bond=24, cutoff=1e-12, dmrg_tol=1e-10, max_iter=20, tol=1e-8
        ).checked().value
        H_dp4 = DensityPhonon(
            sys_sl.t_bare, sys_sl.omega, sys_sl.omega, sys_sl.g_eph, constant=-0.5 * 4 * 1.5
        )
        prod4 = fock.ProductSpace((fock.FermionFock(4, n_particles=2), fock.BosonFock(4, cutoff=5)))
        e_sl_ed, _ = fock.ground_state(
            fock.compile_operator(H_dp4, prod4, mode="matvec"), dense_threshold=0, tol=1e-10
        )
        assert res_sl.energy >= float(e_sl_ed) - 1e-8
        assert res_sl.energy - float(e_sl_ed) < 0.01


# ---------------------------------------------------------------------------
# 3. tdvp2_step real-time & imaginary-time on quimb MPS/MPO vs gaussianx.fock
# ---------------------------------------------------------------------------


def test_tdvp2_real_and_imag_time_bose_hubbard_matches_fock():
    """tdvp2_step matches fock.expm_step to < 1e-10 in both real and imaginary time on long-range Bose-Hubbard MPO."""
    qtn = pytest.importorskip("quimb.tensor")
    from gaussianx.tn import BosonSite, build_mpo, mps_expect_mpo, tdvp2_step

    with jax.enable_x64():
        L_b = 4
        # Include next-nearest-neighbor hopping so MPO is genuinely long-range
        t_b = (
            -jnp.diag(jnp.ones(L_b - 1), 1)
            - jnp.diag(jnp.ones(L_b - 1), -1)
            - 0.25 * (jnp.diag(jnp.ones(L_b - 2), 2) + jnp.diag(jnp.ones(L_b - 2), -2))
        )
        H_bh = BoseHubbard(t_b, jnp.full((L_b,), 2.5))
        b_sp = fock.BosonFock(L_b, cutoff=3)
        H_fock = fock.compile_operator(H_bh, b_sp)
        H_mpo = build_mpo(H_bh, [BosonSite(cutoff=2)] * L_b, mpo_cutoff=1e-12)

        # Entangled real initial state: ground state at U=0.5 quenched to U=2.5
        H_bh0 = BoseHubbard(t_b, jnp.full((L_b,), 0.5))
        _, psi0_vec = fock.ground_state(fock.compile_operator(H_bh0, b_sp))
        psi0_np = np.asarray(psi0_vec)
        # Rotate global phase to make real eigenstate purely float64
        max_idx = int(np.argmax(np.abs(psi0_np)))
        psi0_real = np.real(psi0_np * np.exp(-1j * np.angle(psi0_np[max_idx]))).astype(np.float64)
        psi0_real /= np.linalg.norm(psi0_real)
        mps0 = qtn.MatrixProductState.from_dense(psi0_real, dims=[3] * L_b, cutoff=0.0)
        mps0.canonicalize(0, inplace=True)
        psi0 = jnp.asarray(mps0.to_dense().ravel(), dtype=jnp.complex128)
        E_init = mps_expect_mpo(mps0, H_mpo)

        # Real-time quench: 4 steps dt=0.05
        dt = 0.05
        mps_rt = mps0
        psi_rt = psi0
        for _ in range(4):
            mps_rt = tdvp2_step(
                mps_rt, H_mpo, dt, max_bond=64, cutoff=1e-13, krylov_m=20, imag_time=False
            )
            psi_rt = fock.expm_step(H_fock, psi_rt, dt, imag=True)
        np.testing.assert_allclose(
            np.asarray(mps_rt.to_dense()).ravel(), np.asarray(psi_rt), atol=1e-10
        )
        assert abs(mps_expect_mpo(mps_rt, H_mpo) - E_init) < 1e-11

        # Imaginary-time evolution: 4 steps dtau=0.02 (preserves real dtype)
        dtau = 0.02
        mps_it = mps0
        psi_it = psi0
        for _ in range(4):
            mps_it = tdvp2_step(
                mps_it, H_mpo, dtau, max_bond=64, cutoff=1e-13, krylov_m=20, imag_time=True
            )
            psi_it = fock.expm_step(H_fock, psi_it, dtau, imag=False)
            psi_it = psi_it / jnp.linalg.norm(psi_it)
        assert not any(np.iscomplexobj(t.data) for t in mps_it.tensors)
        ov = abs(complex(np.vdot(np.asarray(psi_it), np.asarray(mps_it.to_dense()).ravel())))
        assert 1.0 - ov < 1e-10
        assert mps_expect_mpo(mps_it, H_mpo) < E_init

        # Heterogeneous fermion + boson DensityPhonon real-time TDVP2 vs exact fock.expm_step
        from gaussianx.tn import SpinlessFermionSite, product_state_mps

        t_dp = jnp.array([[0.0, -1.0], [-1.0, 0.0]], dtype=jnp.float64)
        om_dp = 1.4 * jnp.eye(2, dtype=jnp.float64)
        g_dp = 0.6 * jnp.eye(2, dtype=jnp.float64)
        H_dp = DensityPhonon(t_dp, om_dp, om_dp, g_dp)
        sites_het = [SpinlessFermionSite(), SpinlessFermionSite(), BosonSite(2), BosonSite(2)]
        mpo_het = build_mpo(H_dp, sites_het, mpo_cutoff=1e-12)
        prod_het = fock.ProductSpace((fock.FermionFock(2), fock.BosonFock(2, cutoff=3)))
        H_het_fock = fock.compile_operator(H_dp, prod_het)
        mps_het = product_state_mps(sites_het, [1, 0, 0, 1])
        psi_het = jnp.asarray(mps_het.to_dense().ravel(), dtype=jnp.complex128)
        for _ in range(3):
            mps_het = tdvp2_step(mps_het, mpo_het, 0.04, max_bond=32, cutoff=1e-13, krylov_m=18)
            psi_het = fock.expm_step(H_het_fock, psi_het, 0.04, imag=True)
        np.testing.assert_allclose(
            np.asarray(mps_het.to_dense()).ravel(), np.asarray(psi_het), atol=1e-9
        )


# ---------------------------------------------------------------------------
# 4. Fishman-White Gaussian -> quimb MPS Givens bridge (< 1e-12)
# ---------------------------------------------------------------------------


def test_slater_and_spin_slater_to_quimb_mps_matches_fock():
    """slater_to_mps & spin_slater_to_mps emit quimb MatrixProductState matching gaussianx.fock to < 1e-12."""
    qtn = pytest.importorskip("quimb.tensor")
    from gaussianx.tn import (
        SpinlessFermionSite,
        exact_ket_to_mps,
        mps_expect_two_site,
        mps_moments,
        slater_to_mps,
        snake_order_2d,
        spin_slater_to_mps,
    )

    with jax.enable_x64():
        rng = np.random.default_rng(2026)
        sf = SpinlessFermionSite()
        c_dag_F, c_op = sf.op("c_dag_F"), sf.op("c")
        F_diag, n_diag = jnp.diag(sf.op("F")), jnp.diag(sf.op("n"))

        # A. Spinless L=6 real & complex
        L, n_f = 6, 3
        for is_cplx in (False, True):
            raw = rng.normal(size=(L, L)) + (1j * rng.normal(size=(L, L)) if is_cplx else 0.0)
            _, evecs = np.linalg.eigh(0.5 * (raw + raw.conj().T))
            U = jnp.asarray(evecs[:, :n_f])
            C_ref = U.conj() @ U.T
            sk = vqs.SlaterKet(U)

            mps = slater_to_mps(sk, max_bond=64, cutoff=1e-13, tol=1e-12)
            assert isinstance(mps, qtn.MatrixProductState)
            assert mps.max_bond() <= 8
            if not is_cplx:
                assert not any(np.iscomplexobj(t.data) for t in mps.tensors)

            psi_fock = np.asarray(fock.state_vector(sk, fock.FermionFock(L)))
            psi_mps = np.asarray(mps.to_dense()).ravel()
            ov = abs(complex(np.vdot(psi_fock, psi_mps)))
            assert 1.0 - ov < 1e-12, f"spinless cplx={is_cplx}: 1 - ov = {1.0 - ov:.3e}"

            rdm = mps_expect_two_site(
                mps, c_dag_F, c_op, jw_string=F_diag, diag_op=n_diag, hermitian=True
            )
            np.testing.assert_allclose(np.asarray(rdm), np.asarray(C_ref), atol=1e-12)

            if is_cplx:
                fg = vqs.FermionGaussian.from_density(C_ref)
                mps_fg = slater_to_mps(fg, max_bond=64, cutoff=1e-13, tol=1e-12)
                assert 1.0 - abs(complex(np.vdot(psi_fock, np.asarray(mps_fg.to_dense()).ravel()))) < 1e-12

        # Low-entanglement gapped 1D SSH band insulator compression on L=12
        L12 = 12
        t_ssh = np.array([-1.5 if i % 2 == 0 else -0.3 for i in range(L12 - 1)], dtype=np.float64)
        _, U12_all = jnp.linalg.eigh(jnp.asarray(np.diag(t_ssh, 1) + np.diag(t_ssh, -1)))
        U12 = U12_all[:, :6]
        mps12 = slater_to_mps(U12, max_bond=32, cutoff=1e-7, tol=1e-14)
        assert mps12.max_bond() <= 16
        rdm12 = mps_expect_two_site(
            mps12, c_dag_F, c_op, jw_string=F_diag, diag_op=n_diag, hermitian=True
        )
        np.testing.assert_allclose(np.asarray(rdm12), np.asarray(U12 @ U12.T), atol=1e-8)

        # B. Spinful L=4: SU(2), spin-polarized, complex, 2D snake
        rng_sf = np.random.default_rng(31415)
        L4 = 4
        cases = [
            ("su2_real", False, 2, 2, True, None),
            ("su2_complex", True, 2, 2, True, None),
            ("polarized_real", False, 1, 3, False, None),
            ("polarized_complex", True, 1, 2, False, None),
            ("one_spin_complex", True, 0, 2, False, None),
            ("snake_complex", True, 2, 2, False, snake_order_2d(2, 2)),
        ]
        for label, is_cplx, n_dn, n_up, same_orb, order in cases:
            A1 = rng_sf.normal(size=(L4, L4)) + (
                1j * rng_sf.normal(size=(L4, L4)) if is_cplx else 0.0
            )
            U_dn = jnp.asarray(np.linalg.eigh(0.5 * (A1 + A1.conj().T))[1][:, :n_dn])
            if same_orb:
                U_up = U_dn
            else:
                A2 = rng_sf.normal(size=(L4, L4)) + (
                    1j * rng_sf.normal(size=(L4, L4)) if is_cplx else 0.0
                )
                U_up = jnp.asarray(np.linalg.eigh(0.5 * (A2 + A2.conj().T))[1][:, :n_up])

            ss = vqs.SpinSlater(down=U_dn, up=U_up)
            mps = spin_slater_to_mps(ss, max_bond=128, cutoff=1e-13, tol=1e-12, site_order=order)
            assert isinstance(mps, qtn.MatrixProductState)
            if not is_cplx:
                assert not any(np.iscomplexobj(t.data) for t in mps.tensors)

            sp = vqs.SpinSectorSpace.create(L4, n_dn, n_up)
            ket_ref = vqs.ExactKet(fock.state_vector(ss, sp).reshape(sp.shape), sp)
            mps_ref = exact_ket_to_mps(ket_ref, site_order=order, cutoff=1e-14)
            ov = abs(
                complex(
                    np.vdot(
                        np.asarray(mps_ref.to_dense()).ravel(),
                        np.asarray(mps.to_dense()).ravel(),
                    )
                )
            )
            assert 1.0 - ov < 1e-12, f"{label}: 1 - ov = {1.0 - ov:.3e}"

            mom = mps_moments(mps, site_order=order)
            np.testing.assert_allclose(np.asarray(mom.one_rdm_dn), np.asarray(U_dn.conj() @ U_dn.T), atol=1e-12)
            np.testing.assert_allclose(np.asarray(mom.one_rdm_up), np.asarray(U_up.conj() @ U_up.T), atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Two-stage SpinSlater -> ITE TDVP2 -> QuimbMPSBackend (DMRG2) + natural_gradient
# ---------------------------------------------------------------------------


def test_two_stage_slater_ite_warmup_dmrg2_natural_gradient():
    """SpinSlater -> spin_slater_to_mps -> warmup_ite_steps=2 -> QuimbMPSBackend (DMRG2) + natural_gradient matches QuSpin to < 1e-8."""
    pytest.importorskip("quimb")
    pytest.importorskip("quspin")
    from gaussianx.ed import QuSpinEDBackend
    from gaussianx.tn import (
        ElectronPhononSystem,
        QuimbMPSBackend,
        QuimbMPSConfig,
        solve_ngsmps_ground,
        spin_slater_to_mps,
    )

    with jax.enable_x64():
        L, n_dn, n_up = 4, 2, 2
        sys4 = ElectronPhononSystem.chain_1d(L, t=1.0, U=4.0, omega=1.0, g0=0.65, r_g=2)

        ed_be = QuSpinEDBackend(L, n_dn, n_up)
        res_ed = solve_ngsmps_ground(
            sys4, ed_be, max_iter=30, tol=1e-10, squeezing="full", phonon_solver="natural_gradient"
        ).checked().value

        _, evecs = jnp.linalg.eigh(sys4.t_bare)
        U_seed = evecs[:, :2]
        slater_seed = vqs.SpinSlater(down=U_seed, up=U_seed)

        q_be = QuimbMPSBackend(
            L,
            n_dn,
            n_up,
            config=QuimbMPSConfig(
                max_bond=32,
                cutoff=1e-13,
                mpo_cutoff=1e-13,
                dmrg_tol=1e-12,
                max_sweeps=12,
                penalty=20.0,
                max_number_var=1e-10,
                local_eig_tol=1e-11,
                local_eig_ncv=24,
            ),
        )

        # Standalone ITE warmup step lowers energy and conserves particle number
        mps_seed = spin_slater_to_mps(slater_seed, max_bond=32, cutoff=1e-13, tol=1e-12)
        e0_seed = float(q_be.expect_operator(mps_seed, res_ed.effective_hamiltonian))
        mps_ite, mom_ite = q_be.step_imag_time(mps_seed, res_ed.effective_hamiltonian, dtau=0.1)
        assert float(mom_ite.energy) < e0_seed
        vd_ite, vu_ite = q_be.number_variance(mps_ite)
        assert vd_ite + vu_ite < 1e-10

        # Full two-stage protocol: SpinSlater -> 2 ITE TDVP2 steps -> QuimbMPSBackend DMRG2 + natural_gradient
        res_2stage = solve_ngsmps_ground(
            sys4,
            q_be,
            max_iter=30,
            tol=1e-10,
            squeezing="full",
            phonon_solver="natural_gradient",
            init_slater=slater_seed,
            warmup_ite_steps=2,
            warmup_ite_dtau=0.1,
        ).checked().value

        assert abs(res_2stage.energy - res_ed.energy) < 1e-8
        np.testing.assert_allclose(
            np.asarray(res_2stage.V_total), np.asarray(res_ed.V_total), atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(res_2stage.density), np.asarray(res_ed.density), atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(res_2stage.one_rdm), np.asarray(res_ed.one_rdm), atol=1e-6
        )
        vd_fin, vu_fin = q_be.number_variance(res_2stage.matter_state)
        assert vd_fin + vu_fin < 1e-10
