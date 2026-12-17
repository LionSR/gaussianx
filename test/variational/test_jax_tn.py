"""Comprehensive pure-JAX tensor-network tests (`gaussianx.tn` with ZERO `quimb`)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import fock
from gaussianx.lattice import PeriodicLattice
from gaussianx.operator.bose_hubbard import BoseHubbard
from gaussianx.operator.coupled import DensityPhonon
from gaussianx.operator.hubbard import Hubbard
from gaussianx.operator.quadratic import Harmonic, QuadraticFermion
from gaussianx.operator.spin import SpinHamiltonian
from gaussianx.operator.terms import (
    OperatorSum,
    fermion_density_density_word,
    fermion_quadratic_word,
    fermion_spin_exchange_word,
)
from gaussianx.tn import (
    BosonSite,
    ElectronPhononSystem,
    JaxMPSBackend,
    JaxMPSConfig,
    LocalSite,
    MPO,
    MPS,
    SpinSite,
    SpinfulFermionSite,
    SpinlessFermionSite,
    build_effective_hubbard_jax_mpo,
    build_mpo,
    dmrg2,
    dressed_one_rdm,
    dressed_pair_correlations,
    effective_V_nn,
    exact_ket_to_jax_mps,
    mps_density_density_time_derivative,
    mps_expect_mpo,
    mps_moments,
    mps_pair_correlations,
    mps_spin_correlations,
    mps_to_exact_ket,
    optimal_squeezing_gamma_pp,
    pullback_effective_hamiltonian,
    snake_order_2d,
    solve_ngsmps_ground,
    solve_spinless_holstein_ngsmps,
    tdvp2_step,
)
from gaussianx.transformations.displacement import WeylLangFirsov
from gaussianx.vqs import (
    EffectiveHubbardHamiltonian,
    ExactKet,
    ExactMatterBackend,
    MatterBackend,
    SpinSectorSpace,
)


# ---------------------------------------------------------------------------
# 1. sites.py & mps.py: LocalSite algebra, PyTree, jit, grad, heterogeneous MPS
# ---------------------------------------------------------------------------


def test_sites_algebra_and_mps_mpo_pytree_jit_grad():
    """Verify LocalSite algebras, MPS/MPO PyTree/jit/grad, canonicalization, entropy, and heterogeneous MPS."""
    with jax.enable_x64():
        # Spinful fermion canonical anticommutation and SU(2) spin algebra
        sf = SpinfulFermionSite()
        assert isinstance(sf, LocalSite) and sf.dim == 4 and sf.fermionic
        I4 = sf.op("I")
        cu, cud = sf.op("c_up"), sf.op("c_up_dag")
        cd, cdd = sf.op("c_dn"), sf.op("c_dn_dag")
        np.testing.assert_allclose(cu @ cud + cud @ cu, I4, atol=1e-14)
        np.testing.assert_allclose(cd @ cdd + cdd @ cd, I4, atol=1e-14)
        np.testing.assert_allclose(cu @ cdd + cdd @ cu, 0.0, atol=1e-14)
        np.testing.assert_allclose(sf.op("Sx") @ sf.op("Sy") - sf.op("Sy") @ sf.op("Sx"), 1j * sf.op("Sz"), atol=1e-14)

        # Spinless fermion anticommutation
        sl = SpinlessFermionSite()
        assert isinstance(sl, LocalSite) and sl.dim == 2 and sl.fermionic
        c, cdag = sl.op("c"), sl.op("c_dag")
        np.testing.assert_allclose(c @ cdag + cdag @ c, sl.op("I"), atol=1e-14)

        # BosonSite [a, a†] = 1 and [x, p] = 2i on lower subspace
        bs = BosonSite(cutoff=4)
        assert isinstance(bs, LocalSite) and bs.dim == 5 and not bs.fermionic
        a, adag, x, p = bs.op("a"), bs.op("a_dag"), bs.op("x"), bs.op("p")
        np.testing.assert_allclose((a @ adag - adag @ a)[:4, :4], jnp.eye(4), atol=1e-14)
        np.testing.assert_allclose((x @ p - p @ x)[:4, :4], 2j * jnp.eye(4), atol=1e-14)

        # SpinSite spin-1/2 and spin-1
        sp_half = SpinSite(0.5, pauli=True)
        np.testing.assert_allclose(sp_half.op("Sx") @ sp_half.op("Sy") - sp_half.op("Sy") @ sp_half.op("Sx"), 2j * sp_half.op("Sz"), atol=1e-14)
        sp_one = SpinSite(1.0, pauli=False)
        assert sp_one.dim == 3
        np.testing.assert_allclose(sp_one.op("Sx") @ sp_one.op("Sy") - sp_one.op("Sy") @ sp_one.op("Sx"), 1j * sp_one.op("Sz"), atol=1e-14)

        # Heterogeneous MPS (SpinlessFermion + Boson + SpinfulFermion)
        het_dims = (2, 4, 4, 3)
        rng = np.random.default_rng(17)
        psi_dense = rng.normal(size=math.prod(het_dims)) + 1j * rng.normal(size=math.prod(het_dims))
        psi_dense /= np.linalg.norm(psi_dense)
        mps = MPS.from_dense(jnp.asarray(psi_dense), het_dims, cutoff=1e-14)
        assert mps.phys_dims == het_dims
        np.testing.assert_allclose(np.asarray(mps.to_dense()), psi_dense, atol=1e-13)

        # Canonicalization & isometry checks
        mps_l = mps.left_canonicalize()
        assert mps_l.center == 3
        for k in range(3):
            A = mps_l.tensors[k]
            M = A.reshape(-1, A.shape[2])
            np.testing.assert_allclose(np.asarray(M.conj().T @ M), np.eye(A.shape[2]), atol=1e-13)
        mps_r = mps_l.right_canonicalize()
        assert mps_r.center == 0
        for k in range(1, 4):
            B = mps_r.tensors[k]
            M = B.reshape(B.shape[0], -1)
            np.testing.assert_allclose(np.asarray(M @ M.conj().T), np.eye(B.shape[0]), atol=1e-13)
        np.testing.assert_allclose(np.asarray(mps_r.to_dense()), psi_dense, atol=1e-13)

        # Entanglement entropy: Bell pair = ln 2, product state = 0
        bell = MPS.from_dense(jnp.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2.0), (2, 2), cutoff=0.0)
        np.testing.assert_allclose(float(bell.entanglement_entropy(0)), math.log(2.0), atol=1e-13)
        prod = MPS.product_state([jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0, 0.0])])
        np.testing.assert_allclose(float(prod.entanglement_entropy(0)), 0.0, atol=1e-14)

        # PyTree flatten/unflatten, jax.jit, and jax.grad of mpo.expect(mps) w.r.t. BOTH MPO & MPS
        sites = [SpinSite(0.5, pauli=True)] * 4
        H_tfim = SpinHamiltonian.tfim_chain(4, J=1.1, g=0.7, periodic=False, pauli=True)
        mpo = build_mpo(H_tfim, sites, cutoff=1e-12)
        mps_s = MPS.random((2, 2, 2, 2), bond_dim=4, is_complex=False, seed=23)

        leaves, treedef = jax.tree.flatten((mps_s, mpo))
        mps_rt, mpo_rt = jax.tree.unflatten(treedef, leaves)
        np.testing.assert_allclose(float(jax.jit(lambda m, p: m.expect(p))(mpo_rt, mps_rt)), float(mpo.expect(mps_s)), atol=1e-14)

        # 1) Gradient w.r.t. MPO couplings via build_mpo(..., cutoff=0.0)
        def energy_of_J_g(params):
            J_val, g_val = params[0], params[1]
            H = SpinHamiltonian.tfim_chain(4, J=J_val, g=g_val, periodic=False, pauli=True)
            return build_mpo(H, sites, cutoff=0.0).expect(mps_s)

        p0 = jnp.array([1.1, 0.7])
        g_ad = jax.grad(energy_of_J_g)(p0)
        eps = 1e-6
        g_fd = np.array([
            (float(energy_of_J_g(p0 + eps * jnp.array([1.0, 0.0]))) - float(energy_of_J_g(p0 - eps * jnp.array([1.0, 0.0])))) / (2 * eps),
            (float(energy_of_J_g(p0 + eps * jnp.array([0.0, 1.0]))) - float(energy_of_J_g(p0 - eps * jnp.array([0.0, 1.0])))) / (2 * eps),
        ])
        np.testing.assert_allclose(np.asarray(g_ad), g_fd, atol=1e-8)

        # 2) Gradient w.r.t. MPS tensors
        g_mps = jax.jit(jax.grad(lambda st: mpo.expect(st)))(mps_s)
        t1 = mps_s.tensors[1]
        d_dir = jnp.asarray(rng.normal(size=t1.shape))
        ts_plus = list(mps_s.tensors)
        ts_minus = list(mps_s.tensors)
        ts_plus[1] = t1 + eps * d_dir
        ts_minus[1] = t1 - eps * d_dir
        fd_dir = (float(mpo.expect(MPS(tuple(ts_plus)))) - float(mpo.expect(MPS(tuple(ts_minus))))) / (2 * eps)
        ad_dir = float(jnp.sum(g_mps.tensors[1] * d_dir))
        np.testing.assert_allclose(ad_dir, fd_dir, atol=1e-8)


# ---------------------------------------------------------------------------
# 2. build_mpo exact dense-matrix checks vs gaussianx.fock.to_dense (< 1e-12)
# ---------------------------------------------------------------------------


def test_build_mpo_matches_fock_to_dense_across_all_statistics():
    """build_mpo matches fock.to_dense to < 1e-12 for spinless, bosonic, spin, Hubbard, and heterogeneous DensityPhonon."""
    with jax.enable_x64():
        rng = np.random.default_rng(101)

        # A. Spinless QuadraticFermion (normal + BdG pairing) + t-V OperatorSum
        N_sl = 4
        h11 = rng.normal(scale=0.6, size=(N_sl, N_sl))
        h11 = 0.5 * (h11 + h11.T)
        Delta = rng.normal(scale=0.35, size=(N_sl, N_sl))
        Delta = 0.5 * (Delta - Delta.T)
        H_bdg = jnp.block([[jnp.asarray(h11), jnp.asarray(Delta)], [-jnp.asarray(Delta), -jnp.asarray(h11)]])
        H_qf = QuadraticFermion(H_bdg, constant=0.25)
        sites_sl = [SpinlessFermionSite()] * N_sl
        mpo_qf = build_mpo(H_qf, sites_sl, cutoff=1e-12)
        H_qf_dense = fock.to_dense(H_qf, fock.FermionFock(N_sl))
        np.testing.assert_allclose(np.asarray(mpo_qf.to_dense()), np.asarray(H_qf_dense), atol=1e-12)

        V_tv = jnp.asarray(0.5 * (rng.normal(scale=0.5, size=(N_sl, N_sl)) + rng.normal(scale=0.5, size=(N_sl, N_sl)).T))
        V_tv = 0.5 * (V_tv + V_tv.T)
        off_tv = jnp.asarray([0.1, -0.2, 0.3, -0.15])
        H_tv = fermion_quadratic_word(jnp.asarray(h11)) + fermion_density_density_word(V_tv, offset=off_tv) + 0.4
        mpo_tv = build_mpo(H_tv, sites_sl, cutoff=1e-12)
        H_tv_dense = fock.to_dense(H_tv, fock.FermionFock(N_sl))
        np.testing.assert_allclose(np.asarray(mpo_tv.to_dense()), np.asarray(H_tv_dense), atol=1e-12)

        # B. Bosonic BoseHubbard (BosonSite(cutoff=3) <-> BosonFock(N, cutoff=4)) and Harmonic
        N_b = 3
        H_bh = BoseHubbard.ring_1d(N_b, J=0.9, U=1.7, mu=0.45)
        sites_b = [BosonSite(cutoff=3)] * N_b
        mpo_bh = build_mpo(H_bh, sites_b, cutoff=1e-12)
        H_bh_dense = fock.to_dense(H_bh, fock.BosonFock(N_b, cutoff=4))
        np.testing.assert_allclose(np.asarray(mpo_bh.to_dense()), np.asarray(H_bh_dense), atol=1e-12)

        hb_mat = rng.normal(scale=0.25, size=(2 * N_b, 2 * N_b))
        hb_mat = 0.5 * (hb_mat + hb_mat.T) + 1.5 * np.eye(2 * N_b)
        lin_b = jnp.asarray(rng.normal(scale=0.3, size=(2 * N_b,)))
        H_harm = Harmonic(jnp.asarray(hb_mat), lin_b, constant=-0.3)
        mpo_harm = build_mpo(H_harm, sites_b, cutoff=1e-12)
        H_harm_dense = fock.to_dense(H_harm, fock.BosonFock(N_b, cutoff=4))
        np.testing.assert_allclose(np.asarray(mpo_harm.to_dense()), np.asarray(H_harm_dense), atol=1e-12)

        # C. SpinHamiltonian: Heisenberg XXZ (pauli=False, S=1/2) & TFIM (pauli=True, S=1)
        N_sp = 4
        adj = jnp.diag(jnp.ones(N_sp - 1), 1) + jnp.diag(jnp.ones(N_sp - 1), -1)
        H_heis = SpinHamiltonian.xxz_exchange(-1.0 * adj, -1.3 * adj, h=jnp.asarray(rng.normal(scale=0.2, size=(N_sp, 3))), pauli=False)
        mpo_heis = build_mpo(H_heis, [SpinSite(0.5, pauli=False)] * N_sp, cutoff=1e-12)
        np.testing.assert_allclose(
            np.asarray(mpo_heis.to_dense()),
            np.asarray(fock.to_dense(H_heis, fock.SpinFock(N_sp, spin=0.5))),
            atol=1e-12,
        )
        H_tfim_s1 = SpinHamiltonian.tfim_chain(3, J=0.8, g=0.55, h_z=0.15, periodic=False, pauli=True)
        mpo_s1 = build_mpo(H_tfim_s1, [SpinSite(1.0, pauli=False)] * 3, cutoff=1e-12)
        np.testing.assert_allclose(
            np.asarray(mpo_s1.to_dense()),
            np.asarray(fock.to_dense(H_tfim_s1, fock.SpinFock(3, spin=1.0))),
            atol=1e-12,
        )

        # D. Heterogeneous DensityPhonon: SpinlessFermion + explicit BosonSite(3)
        N_dp = 2
        t_dp = jnp.array([[0.1, -1.0], [-1.0, -0.2]], dtype=jnp.float64)
        K_x = jnp.array([[1.4, 0.2], [0.2, 1.6]], dtype=jnp.float64)
        K_p = jnp.array([[1.4, 0.0], [0.0, 1.6]], dtype=jnp.float64)
        B_x = jnp.array([[0.6, 0.15], [0.15, 0.5]], dtype=jnp.float64)
        V_dp = jnp.array([[0.0, 0.4], [0.4, 0.0]], dtype=jnp.float64)
        H_dp = DensityPhonon(t_dp, K_x, K_p, B_x, V=V_dp, constant=0.3)

        # Grouped [F, F, B, B] matches ProductSpace((FermionFock(2), BosonFock(2, 4))) entry-for-entry!
        sites_grouped = [SpinlessFermionSite(), SpinlessFermionSite(), BosonSite(3), BosonSite(3)]
        mpo_dp_g = build_mpo(H_dp, sites_grouped, cutoff=1e-12)
        prod_sp = fock.ProductSpace((fock.FermionFock(N_dp), fock.BosonFock(N_dp, cutoff=4)))
        H_dp_dense = fock.to_dense(H_dp, prod_sp)
        np.testing.assert_allclose(np.asarray(mpo_dp_g.to_dense()), np.asarray(H_dp_dense), atol=1e-12)

        # Interleaved [F, B, F, B] has identical full spectrum to < 1e-12!
        sites_inter = [SpinlessFermionSite(), BosonSite(3), SpinlessFermionSite(), BosonSite(3)]
        mpo_dp_i = build_mpo(H_dp, sites_inter, cutoff=1e-12)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(np.asarray(mpo_dp_i.to_dense())),
            np.linalg.eigvalsh(np.asarray(H_dp_dense)),
            atol=1e-12,
        )

        # E. Spinful Hubbard & EffectiveHubbardHamiltonian with nonlocal V_nn + complex Peierls omega
        lat = PeriodicLattice.square(2, 2)
        N_h = lat.n_sites
        space = SpinSectorSpace.create(N_h, 2, 2)
        ed_be = ExactMatterBackend(space)
        order = snake_order_2d(2, 2)
        W_x = jnp.asarray(rng.normal(scale=0.3, size=(N_h, N_h)))
        W_p = jnp.asarray(rng.normal(scale=0.3, size=(N_h, N_h)))
        weyl = WeylLangFirsov(W_x, W_p)
        Delta_R = jnp.asarray(rng.normal(scale=0.2, size=(2 * N_h,)))
        Gamma_b = jnp.eye(2 * N_h, dtype=jnp.float64)
        t_bare = lat.hopping_matrix(1.0, A_vec=jnp.array([0.21, -0.17]))
        H_eff = EffectiveHubbardHamiltonian.from_weyl(
            weyl, Delta_R, Gamma_b, t_bare, 1.5 * jnp.eye(N_h), 1.5 * jnp.eye(N_h), 0.7 * jnp.eye(N_h), U=2.8
        )
        psi_h = jnp.asarray(rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape))
        psi_h = psi_h / jnp.linalg.norm(psi_h)
        ket = ExactKet(psi_h, space)
        mps_h = exact_ket_to_jax_mps(ket, site_order=order, cutoff=1e-14)
        ket_rt = mps_to_exact_ket(mps_h, space, site_order=order)
        np.testing.assert_allclose(np.asarray(ket_rt.psi), np.asarray(ket.psi), atol=1e-13)

        H_mpo = build_mpo(H_eff, [SpinfulFermionSite()] * N_h, site_order=order, cutoff=1e-12)
        Hpsi_ed = exact_ket_to_jax_mps(ExactKet(ed_be._matvec(H_eff)(psi_h), space), site_order=order, cutoff=0.0)
        np.testing.assert_allclose(
            np.asarray(H_mpo.apply(mps_h, cutoff=0.0).to_dense()),
            np.asarray(Hpsi_ed.to_dense()),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            mps_expect_mpo(mps_h, H_mpo), float(ed_be.expect_operator(ket, H_eff)), atol=1e-12
        )

        # Also check fermion_spin_exchange + Hubbard MPO + spin correlations + dC_ij + pairing
        mom_mps = mps_moments(mps_h, site_order=order, H_eff=H_eff)
        mom_ed = ed_be.moments(ket, H_eff=H_eff)
        np.testing.assert_allclose(float(mom_mps.energy), float(mom_ed.energy), atol=1e-12)
        np.testing.assert_allclose(np.asarray(mom_mps.one_rdm_dn), np.asarray(mom_ed.one_rdm_dn), atol=1e-12)
        np.testing.assert_allclose(np.asarray(mom_mps.one_rdm_up), np.asarray(mom_ed.one_rdm_up), atol=1e-12)
        np.testing.assert_allclose(np.asarray(mom_mps.nn_du), np.asarray(mom_ed.nn_du), atol=1e-12)
        np.testing.assert_allclose(
            np.asarray(mps_density_density_time_derivative(mps_h, H_eff, site_order=order)),
            np.asarray(ed_be.density_density_time_derivative(ket, H_eff)),
            atol=1e-12,
        )
        bonds = [(0, 1), (1, 3), (0, 2), (2, 3)]
        p_mps = mps_pair_correlations(mps_h, site_order=order, bonds=bonds)
        p_ed = ed_be.pair_correlations(ket, bonds=bonds)
        np.testing.assert_allclose(np.asarray(p_mps.P_s_ij), np.asarray(p_ed.P_s_ij), atol=1e-12)
        np.testing.assert_allclose(np.asarray(p_mps.P_bond), np.asarray(p_ed.P_bond), atol=1e-12)

        # Verify mps_spin_correlations matches fermion_spin_exchange expectation value!
        J_ex = jnp.asarray(0.5 * (rng.normal(size=(N_h, N_h)) + rng.normal(size=(N_h, N_h)).T))
        J_ex = 0.5 * (J_ex + J_ex.T)
        H_ex_mpo = build_mpo(fermion_spin_exchange_word(J_ex), [SpinfulFermionSite()] * N_h, site_order=order, cutoff=1e-12)
        S_corr = mps_spin_correlations(mps_h, site_order=order)
        np.testing.assert_allclose(
            0.5 * float(jnp.sum(J_ex * S_corr)),
            mps_expect_mpo(mps_h, H_ex_mpo),
            atol=1e-12,
        )


# ---------------------------------------------------------------------------
# 3. Pure-JAX dmrg2 & tdvp2_step vs gaussianx.fock ED (< 1e-10 / < 1e-8)
# ---------------------------------------------------------------------------


def test_pure_jax_dmrg2_across_statistics():
    """Pure-JAX dmrg2 matches fock.ground_state to < 1e-10 on Bose-Hubbard, spinless t-V, Heisenberg, and Hubbard."""
    with jax.enable_x64():
        # 1. 1D Bose-Hubbard (L=5, cutoff=3 -> d=4) in both Mott (U=8) and Superfluid (U=1)
        for U_val, mu_val in ((8.0, 4.0), (1.0, 0.5)):
            L_b = 5
            t_open = -jnp.diag(jnp.ones(L_b - 1), 1) - jnp.diag(jnp.ones(L_b - 1), -1) - mu_val * jnp.eye(L_b)
            H_bh = BoseHubbard(t_open, jnp.full((L_b,), U_val))
            e_ed, _ = fock.ground_state(fock.compile_operator(H_bh, fock.BosonFock(L_b, cutoff=4)))
            H_mpo = build_mpo(H_bh, [BosonSite(cutoff=3)] * L_b, cutoff=1e-12)
            psi0 = MPS.random([4] * L_b, bond_dim=8, seed=7)
            res = dmrg2(H_mpo, psi0, max_bond=32, cutoff=1e-12, max_sweeps=10, tol=1e-11)
            assert abs(res.energy - float(e_ed)) < 1e-10, f"BH U={U_val}: {res.energy} vs {float(e_ed)}"

        # 2. 1D spinless t-V (L=6, N=3) via penalty
        L_f = 6
        t_f = -jnp.diag(jnp.ones(L_f - 1), 1) - jnp.diag(jnp.ones(L_f - 1), -1)
        V_f = 1.5 * (jnp.diag(jnp.ones(L_f - 1), 1) + jnp.diag(jnp.ones(L_f - 1), -1))
        H_tv = fermion_quadratic_word(t_f) + fermion_density_density_word(V_f)
        e_tv_ed, _ = fock.ground_state(fock.compile_operator(H_tv, fock.FermionFock(L_f, n_particles=3)))
        H_tv_mpo = build_mpo(H_tv, [SpinlessFermionSite()] * L_f, penalty_terms=[("n", 3.0, 20.0)], cutoff=1e-12)
        res_tv = dmrg2(
            H_tv_mpo,
            MPS.random_sector_spinless(L_f, 3, seed=11),
            max_bond=32,
            cutoff=1e-12,
            max_sweeps=10,
            tol=1e-11,
            imag_time_steps=2,
            imag_time_dtau=0.05,
        )
        assert abs(res_tv.energy - float(e_tv_ed)) < 1e-10

        # 3. 1D spin-1/2 Heisenberg (L=6)
        L_s = 6
        adj_s = jnp.diag(jnp.ones(L_s - 1), 1) + jnp.diag(jnp.ones(L_s - 1), -1)
        H_heis = SpinHamiltonian.xxz_exchange(-adj_s, -adj_s, pauli=False)
        e_s_ed, _ = fock.ground_state(fock.compile_operator(H_heis, fock.SpinFock(L_s, spin=0.5)))
        H_s_mpo = build_mpo(H_heis, [SpinSite(0.5, pauli=False)] * L_s, cutoff=1e-12)
        res_s = dmrg2(H_s_mpo, MPS.random([2] * L_s, bond_dim=8, seed=13), max_bond=32, cutoff=1e-12, max_sweeps=10, tol=1e-11)
        assert abs(res_s.energy - float(e_s_ed)) < 1e-10

        # 4. 4-site Hubbard via JaxMPSBackend
        L_h = 4
        t_h = -jnp.diag(jnp.ones(L_h - 1), 1) - jnp.diag(jnp.ones(L_h - 1), -1)
        H_hub = Hubbard(t_h, 4.0)
        e_h_ed, _ = fock.ground_state(fock.compile_operator(H_hub, fock.FermionFock(2 * L_h, n_particles=(2, 2))))
        H_eff_h = EffectiveHubbardHamiltonian(
            t_mat=t_h, U=jnp.asarray(4.0), h_n=jnp.zeros((L_h,)), V_nn=jnp.zeros((L_h, L_h)), const_shift=jnp.asarray(0.0)
        )
        be = JaxMPSBackend(L_h, 2, 2, config=JaxMPSConfig(max_bond=32, cutoff=1e-13, dmrg_tol=1e-12, max_sweeps=10))
        assert isinstance(be, MatterBackend)
        psi_h, mom_h = be.solve_ground(H_eff_h)
        assert abs(float(mom_h.energy) - float(e_h_ed)) < 1e-10
        vd, vu = be.number_variance(psi_h)
        assert vd + vu < 1e-12


def test_pure_jax_tdvp2_real_and_imaginary_time():
    """Pure-JAX tdvp2_step matches fock.expm_step to < 1e-8 (energy drift < 1e-10) on Bose-Hubbard & Hubbard."""
    with jax.enable_x64():
        # 1. Bose-Hubbard (L=4, cutoff=2 -> d=3): real-time & imaginary-time TDVP vs fock.expm_step
        L_b = 4
        t_b = -jnp.diag(jnp.ones(L_b - 1), 1) - jnp.diag(jnp.ones(L_b - 1), -1)
        H_bh = BoseHubbard(t_b, jnp.full((L_b,), 2.5))
        b_sp = fock.BosonFock(L_b, cutoff=3)
        H_fock = fock.compile_operator(H_bh, b_sp)
        H_mpo = build_mpo(H_bh, [BosonSite(cutoff=2)] * L_b, cutoff=1e-12)

        # Entangled initial state: ground state at U0=0.5 quenched to U1=2.5 (full active bond space)
        H_bh0 = BoseHubbard(t_b, jnp.full((L_b,), 0.5))
        _, psi0_vec = fock.ground_state(fock.compile_operator(H_bh0, b_sp))
        mps0 = MPS.from_dense(psi0_vec, [3] * L_b, cutoff=0.0)
        psi0 = mps0.to_dense().astype(jnp.complex128)
        E_init = float(H_mpo.expect(mps0))

        # Real-time evolution: 4 steps of dt=0.05 -> t=0.2
        dt = 0.05
        mps_rt = mps0
        psi_rt = psi0
        for _ in range(4):
            mps_rt = tdvp2_step(mps_rt, H_mpo, dt, max_bond=64, cutoff=1e-13, krylov_m=20, imag_time=False)
            psi_rt = fock.expm_step(H_fock, psi_rt, dt, imag=True)
        np.testing.assert_allclose(np.asarray(mps_rt.to_dense()), np.asarray(psi_rt), atol=1e-10)
        assert abs(float(H_mpo.expect(mps_rt)) - E_init) < 1e-11

        # Imaginary-time evolution: 4 steps of dtau=0.02 -> tau=0.08
        dtau = 0.02
        mps_it = mps0
        psi_it = psi0
        for _ in range(4):
            mps_it = tdvp2_step(mps_it, H_mpo, dtau, max_bond=64, cutoff=1e-13, krylov_m=20, imag_time=True)
            psi_it = fock.expm_step(H_fock, psi_it, dtau, imag=False)
            psi_it = psi_it / jnp.linalg.norm(psi_it)
        ov = abs(complex(jnp.vdot(psi_it, mps_it.to_dense())))
        assert 1.0 - ov < 1e-10
        assert float(H_mpo.expect(mps_it)) < E_init

        # 2. Hubbard (L=4, complex Peierls flux) via JaxMPSBackend.step_real_time vs ExactMatterBackend
        lat = PeriodicLattice.square(2, 2)
        t_c = lat.hopping_matrix(1.0, A_vec=jnp.array([0.28, -0.19]))
        H_eff = EffectiveHubbardHamiltonian(
            t_mat=t_c, U=jnp.asarray(3.2), h_n=jnp.zeros((4,)), V_nn=jnp.zeros((4, 4)), const_shift=jnp.asarray(0.0)
        )
        ed_be = ExactMatterBackend.from_sector(4, 2, 2, krylov_m=20)
        jax_be = JaxMPSBackend(4, 2, 2, config=JaxMPSConfig(max_bond=32, tdvp_cutoff=1e-13, tdvp_krylov_m=20))
        ket0, _ = ed_be.solve_ground(
            EffectiveHubbardHamiltonian(
                t_mat=lat.hopping_matrix(1.0), U=jnp.asarray(3.2), h_n=jnp.zeros((4,)), V_nn=jnp.zeros((4, 4)), const_shift=jnp.asarray(0.0)
            )
        )
        mps_h0 = exact_ket_to_jax_mps(ket0, cutoff=1e-14)
        ket1, mom_ed1 = ed_be.step_real_time(ket0, H_eff, 0.05)
        mps1, mom_mps1 = jax_be.step_real_time(mps_h0, H_eff, 0.05)
        np.testing.assert_allclose(np.asarray(mps_to_exact_ket(mps1, ket0.space).psi), np.asarray(ket1.psi), atol=1e-11)
        np.testing.assert_allclose(float(mom_mps1.energy), float(mom_ed1.energy), atol=1e-11)


# ---------------------------------------------------------------------------
# 4. ngsmps.py: Eq. (9) squeezing, nonlocal g_lj NGSMPS vs ExactMatterBackend,
#    and spinless Holstein NGSMPS vs exact Fock-space ED
# ---------------------------------------------------------------------------


def test_ngsmps_pullback_squeezing_and_nonlocal_hubbard_holstein():
    """Verify Eq. (9) squeezing stationarity, pullback parity, and nonlocal NGSMPS vs ExactMatterBackend."""
    with jax.enable_x64():
        # 1. Exact Eq. (9) squeezing stationarity & pullback parity against EffectiveHubbardHamiltonian.from_weyl
        sys4 = ElectronPhononSystem.chain_1d(4, t=1.0, U=6.0, omega=0.5, g0=0.4, r_g=2, phonon_hop=0.05)
        rng = np.random.default_rng(71)
        W_x = jnp.asarray(rng.normal(scale=0.3, size=(4, 4)))
        rho = jnp.asarray([[0.8, 0.35, 0.05, 0.0], [0.35, 0.8, 0.35, 0.05], [0.05, 0.35, 0.8, 0.35], [0.0, 0.05, 0.35, 0.8]])
        dens = jnp.diag(rho)
        G_pp, G_xx = optimal_squeezing_gamma_pp(sys4.omega, sys4.t_bare, rho, W_x, squeezing="full")
        np.testing.assert_allclose(np.asarray(G_xx @ G_pp), np.eye(4), atol=1e-12)

        # Verify gradient of total energy w.r.t. symmetric log-squeezing S (G_pp = exp(S)) vanishes (< 1e-11)
        evals_g, evecs_g = jnp.linalg.eigh(G_pp)
        S0 = (evecs_g * jnp.log(evals_g)[None, :]) @ evecs_g.T

        def energy_of_S(S):
            S_sym = 0.5 * (S + S.T)
            w, Q = jnp.linalg.eigh(S_sym)
            gp = (Q * jnp.exp(w)[None, :]) @ Q.T
            gx = (Q * jnp.exp(-w)[None, :]) @ Q.T
            H_eff, _, _, _, _ = pullback_effective_hamiltonian(sys4, W_x, gp, dens, Gamma_xx=gx)
            e_kin = jnp.real(jnp.sum(H_eff.t_mat * rho))
            return jnp.real(H_eff.const_shift + e_kin)

        grad_S = jax.grad(energy_of_S)(S0)
        assert float(jnp.max(jnp.abs(grad_S))) < 1e-11

        # Verify pullback_effective_hamiltonian == EffectiveHubbardHamiltonian.from_weyl to < 1e-13
        H_pb, V_inst, V_ret, weyl, bos = pullback_effective_hamiltonian(sys4, W_x, G_pp, dens, Gamma_xx=G_xx)
        H_fw = EffectiveHubbardHamiltonian.from_weyl(
            weyl, bos.Delta_R, bos.Gamma_b, sys4.t_bare, sys4.omega, sys4.omega, sys4.g_eph, U=sys4.U, subtract_zpe=True
        )
        np.testing.assert_allclose(np.asarray(H_pb.t_mat), np.asarray(H_fw.t_mat), atol=1e-13)
        np.testing.assert_allclose(np.asarray(H_pb.h_n), np.asarray(H_fw.h_n), atol=1e-13)
        np.testing.assert_allclose(np.asarray(H_pb.V_nn), np.asarray(H_fw.V_nn), atol=1e-13)
        np.testing.assert_allclose(float(H_pb.const_shift), float(H_fw.const_shift), atol=1e-13)
        V_tot, Vi, Vr = effective_V_nn(sys4, weyl)
        np.testing.assert_allclose(np.asarray(V_tot), np.asarray(V_inst + V_ret), atol=1e-14)
        assert np.all(np.linalg.eigvalsh(np.asarray(Vr)) >= -1e-13)
        assert np.all(np.linalg.eigvalsh(np.asarray(Vi)) <= 1e-13)

        # 2. 4-site & 6-site nonlocal Generalized Hubbard-Holstein (r_g=2): JaxMPSBackend vs ExactMatterBackend (< 1e-8)
        for L, (nd, nu), mb in ((4, (2, 2), 32), (6, (2, 2), 32)):
            sys_nl = ElectronPhononSystem.chain_1d(L, t=1.0, U=4.0, omega=1.0, g0=0.65, r_g=2)
            ed_be = ExactMatterBackend.from_sector(L, nd, nu, lanczos_m=40)
            jax_be = JaxMPSBackend(
                L,
                nd,
                nu,
                config=JaxMPSConfig(
                    max_bond=mb, cutoff=1e-12, mpo_cutoff=1e-12, dmrg_tol=1e-10, max_sweeps=12, penalty=20.0
                ),
            )
            res_ed = solve_ngsmps_ground(sys_nl, ed_be, max_iter=30, tol=1e-9, squeezing="full", gauge="zero_far_field")
            res_mps = solve_ngsmps_ground(sys_nl, jax_be, max_iter=30, tol=1e-9, squeezing="full", gauge="zero_far_field")

            assert abs(res_mps.energy - res_ed.energy) < 1e-8
            np.testing.assert_allclose(np.asarray(res_mps.V_total), np.asarray(res_ed.V_total), atol=1e-6)
            assert float(res_mps.V_total[L // 2 - 1, L // 2]) < -0.1  # genuine nonlocal phonon-mediated NN attraction!

            stagger = jnp.asarray([(-1.0) ** i for i in range(L)], dtype=jnp.float64)
            S_rho_ed = float(stagger @ res_ed.density_density @ stagger) / L
            S_rho_mps = float(stagger @ res_mps.density_density @ stagger) / L
            np.testing.assert_allclose(S_rho_mps, S_rho_ed, atol=1e-6)

            S_corr_mps = jax_be.spin_correlations(res_mps.matter_state)
            S_sig_mps = float(stagger @ S_corr_mps @ stagger) / L
            S_sig_ed_z = 0.75 * float(stagger @ res_ed.moments.spin_spin @ stagger) / L
            np.testing.assert_allclose(S_sig_mps, S_sig_ed_z, atol=1e-6)

            rdm_dr_ed = dressed_one_rdm(res_ed.weyl, res_ed.bosons, res_ed.one_rdm)
            rdm_dr_mps = dressed_one_rdm(res_mps.weyl, res_mps.bosons, res_mps.one_rdm)
            np.testing.assert_allclose(np.asarray(rdm_dr_mps), np.asarray(rdm_dr_ed), atol=1e-6)

            pairs_ed = dressed_pair_correlations(res_ed.weyl, res_ed.bosons, ed_be.pair_correlations(res_ed.matter_state))
            pairs_mps = dressed_pair_correlations(res_mps.weyl, res_mps.bosons, jax_be.pair_correlations(res_mps.matter_state))
            P0_ed = float(jnp.real(jnp.sum(pairs_ed.P_s_ij))) / L
            P0_mps = float(jnp.real(jnp.sum(pairs_mps.P_s_ij))) / L
            np.testing.assert_allclose(P0_mps, P0_ed, atol=1e-6)

        # Gauge invariance check: zero_mode vs zero_far_field give identical energy!
        res_zm = solve_ngsmps_ground(sys_nl, ed_be, max_iter=30, tol=1e-9, squeezing="full", gauge="zero_mode")
        assert abs(res_zm.energy - res_ed.energy) < 1e-9

        # Translation-invariant NGSMPS* gives a valid variational upper bound >= unrestricted NGSMPS
        res_star = solve_ngsmps_ground(sys_nl, ed_be, max_iter=30, tol=1e-9, squeezing="full", translation_invariant=True)
        assert res_star.energy >= res_ed.energy - 1e-8


def test_spinless_holstein_ngsmps_vs_exact_fock_ed():
    """Pure-JAX spinless Holstein NGSMPS matches exact ProductSpace(FermionFock, BosonFock) ED closely."""
    with jax.enable_x64():
        L = 3
        n_p = 2
        omega = 1.5
        for g0 in (0.4, 1.1):
            sys_sl = ElectronPhononSystem.chain_1d(L, t=1.0, omega=omega, g0=g0, r_g=0, spinful=False)
            res = solve_spinless_holstein_ngsmps(
                sys_sl, n_p, max_bond=16, cutoff=1e-12, dmrg_tol=1e-10, max_iter=30, tol=1e-9, squeezing="full"
            )
            # Exact Fock ED on ProductSpace(FermionFock(L, n_p), BosonFock(L, cutoff=6))
            # Note: DensityPhonon includes harmonic ZPE 0.5 * L * omega, whereas NGSMPS subtracts it!
            H_dp = DensityPhonon(
                sys_sl.t_bare,
                sys_sl.omega,
                sys_sl.omega,
                sys_sl.g_eph,
                constant=-0.5 * L * omega,
            )
            prod_sp = fock.ProductSpace((fock.FermionFock(L, n_particles=n_p), fock.BosonFock(L, cutoff=6)))
            e_ed, _ = fock.ground_state(fock.compile_operator(H_dp, prod_sp, mode="dense"))

            # Variational principle: E_NGSMPS >= E_exact (within tiny Fock cutoff) and very close!
            assert res.energy >= float(e_ed) - 1e-6
            assert abs(res.energy - float(e_ed)) < 0.03, f"g0={g0}: NGSMPS={res.energy} vs ED={float(e_ed)}"
            assert abs(float(jnp.sum(res.density)) - n_p) < 1e-6
