"""Pure-JAX unit tests for Jiang & Shi (`arXiv:2607.08176`) methods in `gaussianx.tn`.

Covers:
1. Fishman–White Gaussian-to-MPS Givens compression (`slater_to_mps` & `spin_slater_to_mps`)
   verified against exact `gaussianx.fock.state_vector` and 1-RDMs to `< 1e-12`;
2. Non-Kähler McLachlan natural-gradient phonon flow (`natural_gradient_phonon_step`,
   `optimize_phonons_natural_gradient`, `phonon_softening_matrix`) vs `lbfgs` and
   exact softening eigendecomposition;
3. Two-stage anti-local-minima protocol (`init_slater` -> `warmup_ite_steps` TDVP2 ITE
   -> `dmrg2`) vs `ExactMatterBackend`;
4. Exact Franck–Condon dressed 4-point Cooper-pair correlators
   (`dressed_cooper_pair_correlations` for `s`, `bond`, `s*`, `d_x2y2`, `d_plaquette`)
   verified against exact `gaussianx.fock.ProductSpace` transformed expectations to `< 1e-11`.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import fock, vqs
from gaussianx.tn import (
    ElectronPhononSystem,
    JaxMPSBackend,
    JaxMPSConfig,
    SpinlessFermionSite,
    cooper_channel_bonds,
    correlation_matrix_to_givens_circuit,
    dressed_cooper_pair_correlations,
    exact_ket_to_jax_mps,
    mps_moments,
    mps_pair_correlations,
    natural_gradient_phonon_step,
    optimize_phonons_natural_gradient,
    phonon_softening_matrix,
    slater_to_mps,
    snake_order_2d,
    solve_ngsmps_ground,
    spin_slater_to_mps,
)
from gaussianx.transformations.displacement import WeylLangFirsov


# ---------------------------------------------------------------------------
# 1. Fishman–White spinless Gaussian -> MPS Givens compression
# ---------------------------------------------------------------------------


def test_slater_to_mps_matches_fock_exact_spinless():
    """Spinless slater_to_mps matches fock.state_vector and 1-RDM to < 1e-12 for real & complex orbitals."""
    with jax.enable_x64():
        rng = np.random.default_rng(2026)
        sf = SpinlessFermionSite()
        c_dag_F = sf.op("c_dag_F")
        c_op = sf.op("c")
        F_diag = jnp.diag(sf.op("F"))
        n_diag = jnp.diag(sf.op("n"))

        L, n_f = 6, 3
        for is_cplx in (False, True):
            raw = rng.normal(size=(L, L)) + (1j * rng.normal(size=(L, L)) if is_cplx else 0.0)
            H = 0.5 * (raw + raw.conj().T)
            _, evecs = np.linalg.eigh(H)
            U = jnp.asarray(evecs[:, :n_f])
            C_ref = U.conj() @ U.T  # C_ij = <c_i^dag c_j>

            # Direct Givens circuit unitarity & single-particle reconstruction check
            occ, gates = correlation_matrix_to_givens_circuit(C_ref, tol=1e-12)
            assert sum(occ) == n_f
            if not is_cplx:
                assert all(g.is_real() for g in gates)
            U_tot = np.eye(L, dtype=np.complex128 if is_cplx else np.float64)
            for g in gates:
                k = g.site
                U_tot[:, k : k + 2] = U_tot[:, k : k + 2] @ g.matrix_2x2(force_complex=is_cplx)
            P_rec = U_tot @ np.diag(occ) @ U_tot.conj().T
            np.testing.assert_allclose(P_rec.conj(), np.asarray(C_ref), atol=1e-12)

            # SlaterKet -> MPS vs exact FermionFock state vector
            sk = vqs.SlaterKet(U)
            mps = slater_to_mps(sk, max_bond=64, cutoff=1e-13, tol=1e-12)
            assert mps.max_bond <= 8
            if not is_cplx:
                assert not jnp.issubdtype(mps.dtype, jnp.complexfloating)

            psi_fock = fock.state_vector(sk, fock.FermionFock(L))
            psi_mps = mps.to_dense()
            ov = abs(complex(jnp.vdot(psi_fock, psi_mps)))
            assert 1.0 - ov < 1e-12, f"cplx={is_cplx}: 1 - |<psi_mps|psi_fock>| = {1.0 - ov:.3e}"

            rdm = mps.expect_two_site(
                c_dag_F, c_op, string_op=F_diag, diag_op=n_diag, hermitian=True
            )
            np.testing.assert_allclose(np.asarray(rdm), np.asarray(C_ref), atol=1e-12)

            # Raw orbital matrix U (real), correlation matrix C (complex), and FermionGaussian all agree to < 1e-12
            if not is_cplx:
                mps_from_U = slater_to_mps(U, max_bond=64, cutoff=1e-13, tol=1e-12)
                assert 1.0 - abs(complex(jnp.vdot(psi_fock, mps_from_U.to_dense()))) < 1e-12
            else:
                mps_from_C = slater_to_mps(C_ref, max_bond=64, cutoff=1e-13, tol=1e-12)
                fg = vqs.FermionGaussian.from_density(C_ref)
                mps_from_fg = slater_to_mps(fg, max_bond=64, cutoff=1e-13, tol=1e-12)
                for m_alt in (mps_from_C, mps_from_fg):
                    assert 1.0 - abs(complex(jnp.vdot(psi_fock, m_alt.to_dense()))) < 1e-12

        # Low-entanglement gapped 1D SSH band insulator compression on L=12, N_f=6 (full half-cut dim = 64)
        L12 = 12
        t_ssh = np.array([-1.5 if i % 2 == 0 else -0.3 for i in range(L12 - 1)], dtype=np.float64)
        h_ssh = jnp.asarray(np.diag(t_ssh, 1) + np.diag(t_ssh, -1))
        _, U12_all = jnp.linalg.eigh(h_ssh)
        U12 = U12_all[:, :6]
        mps12 = slater_to_mps(U12, max_bond=32, cutoff=1e-7, tol=1e-14)
        assert mps12.max_bond <= 16
        rdm12 = mps12.expect_two_site(
            c_dag_F, c_op, string_op=F_diag, diag_op=n_diag, hermitian=True
        )
        np.testing.assert_allclose(np.asarray(rdm12), np.asarray(U12 @ U12.T), atol=1e-8)


# ---------------------------------------------------------------------------
# 2. Fishman–White spinful Gaussian -> MPS Givens compression
# ---------------------------------------------------------------------------


def test_spin_slater_to_mps_matches_fock_exact_spinful():
    """Spinful spin_slater_to_mps matches fock.state_vector and mps_moments to < 1e-12 across SU(2), polarized & complex states."""
    with jax.enable_x64():
        rng = np.random.default_rng(31415)
        L = 4
        cases = [
            ("su2_real", False, 2, 2, True, None),
            ("su2_complex", True, 2, 2, True, None),
            ("polarized_real", False, 1, 3, False, None),
            ("polarized_complex", True, 1, 2, False, None),
            ("snake_complex", True, 2, 2, False, snake_order_2d(2, 2)),
        ]

        for label, is_cplx, n_dn, n_up, same_orb, order in cases:
            A1 = rng.normal(size=(L, L)) + (1j * rng.normal(size=(L, L)) if is_cplx else 0.0)
            U_dn = jnp.asarray(np.linalg.eigh(0.5 * (A1 + A1.conj().T))[1][:, :n_dn])
            if same_orb:
                U_up = U_dn
            else:
                A2 = rng.normal(size=(L, L)) + (1j * rng.normal(size=(L, L)) if is_cplx else 0.0)
                U_up = jnp.asarray(np.linalg.eigh(0.5 * (A2 + A2.conj().T))[1][:, :n_up])

            ss = vqs.SpinSlater(down=U_dn, up=U_up)
            mps = spin_slater_to_mps(ss, max_bond=128, cutoff=1e-13, tol=1e-12, site_order=order)
            if not is_cplx:
                assert not jnp.issubdtype(mps.dtype, jnp.complexfloating)

            # Exact Fock reference via SpinSectorSpace -> exact_ket_to_jax_mps
            sp = vqs.SpinSectorSpace.create(L, n_dn, n_up)
            psi_sec = fock.state_vector(ss, sp)
            ket_ref = vqs.ExactKet(psi_sec.reshape(sp.shape), sp)
            mps_ref = exact_ket_to_jax_mps(ket_ref, site_order=order, cutoff=1e-14)
            ov = abs(complex(jnp.vdot(mps_ref.to_dense(), mps.to_dense())))
            assert 1.0 - ov < 1e-12, f"{label}: 1 - |<psi_mps|psi_fock>| = {1.0 - ov:.3e}"

            # 1-RDM & particle-number conservation checks
            mom = mps_moments(mps, site_order=order)
            C_dn_ref = U_dn.conj() @ U_dn.T
            C_up_ref = U_up.conj() @ U_up.T
            np.testing.assert_allclose(np.asarray(mom.one_rdm_dn), np.asarray(C_dn_ref), atol=1e-12)
            np.testing.assert_allclose(np.asarray(mom.one_rdm_up), np.asarray(C_up_ref), atol=1e-12)
            np.testing.assert_allclose(
                np.asarray(mom.one_rdm), np.asarray(C_dn_ref + C_up_ref), atol=1e-12
            )
            var_dn = float(jnp.sum(mom.nn_dd)) - float(jnp.real(jnp.trace(mom.one_rdm_dn))) ** 2
            var_up = float(jnp.sum(mom.nn_uu)) - float(jnp.real(jnp.trace(mom.one_rdm_up))) ** 2
            assert abs(var_dn) + abs(var_up) < 1e-12

            # Also verify (U_dn, U_up) pair & spinful FermionGaussian inputs match identically
            if label == "su2_real":
                mps_pair = spin_slater_to_mps(U_dn, U_up, max_bond=128, cutoff=1e-13, tol=1e-12)
                assert 1.0 - abs(complex(jnp.vdot(mps_ref.to_dense(), mps_pair.to_dense()))) < 1e-12
            elif label == "polarized_complex":
                fg_spin = vqs.FermionGaussian(ss.Gamma_f)
                mps_fg = spin_slater_to_mps(fg_spin, max_bond=128, cutoff=1e-13, tol=1e-12)
                assert 1.0 - abs(complex(jnp.vdot(mps_ref.to_dense(), mps_fg.to_dense()))) < 1e-12


# ---------------------------------------------------------------------------
# 3. Natural-gradient C^{-1} phonon flow vs L-BFGS & softening diagnostic
# ---------------------------------------------------------------------------


def test_natural_gradient_phonon_solver_matches_lbfgs():
    """Natural-gradient phonon flow decreases energy monotonically, matches L-BFGS to < 1e-7, and matches exact softening eig."""
    with jax.enable_x64():
        for L, (n_dn, n_up) in ((4, (2, 2)), (6, (2, 2))):
            sys_nl = ElectronPhononSystem.chain_1d(L, t=1.0, U=4.0, omega=1.0, g0=0.65, r_g=2)
            ed_be = vqs.ExactMatterBackend.from_sector(L, n_dn, n_up, lanczos_m=40)

            res_lbfgs = solve_ngsmps_ground(
                sys_nl,
                ed_be,
                max_iter=30,
                tol=1e-9,
                squeezing="full",
                gauge="zero_far_field",
                phonon_solver="lbfgs",
            )
            res_ng = solve_ngsmps_ground(
                sys_nl,
                ed_be,
                max_iter=30,
                tol=1e-9,
                squeezing="full",
                gauge="zero_far_field",
                phonon_solver="natural_gradient",
            )

            assert abs(res_ng.energy - res_lbfgs.energy) < 1e-7
            np.testing.assert_allclose(
                np.asarray(res_ng.weyl.W_x), np.asarray(res_lbfgs.weyl.W_x), atol=1e-6
            )
            np.testing.assert_allclose(
                np.asarray(res_ng.bosons.Gamma_b), np.asarray(res_lbfgs.bosons.Gamma_b), atol=1e-6
            )
            np.testing.assert_allclose(
                np.asarray(res_ng.bosons.Delta_R), np.asarray(res_lbfgs.bosons.Delta_R), atol=1e-6
            )

            # Verify softening matrix kappa & min_softening_eig against explicit triple sum Eq. (10)/(A16)
            W_np = np.asarray(res_ng.weyl.W_x, dtype=np.float64)
            t_eff_np = np.asarray(res_ng.effective_hamiltonian.t_mat, dtype=np.float64)
            rho_np = np.real(np.asarray(res_ng.one_rdm))
            kappa_ref = np.zeros((L, L), dtype=np.float64)
            for i in range(L):
                for j in range(L):
                    if i == j:
                        continue
                    lam_ij = W_np[:, i] - W_np[:, j]
                    kappa_ref += 2.0 * np.outer(lam_ij, lam_ij) * t_eff_np[i, j] * rho_np[i, j]
            kappa_fn = phonon_softening_matrix(
                sys_nl.t_bare, res_ng.one_rdm, res_ng.weyl.W_x, res_ng.bosons.Gamma_b[L:, L:]
            )
            np.testing.assert_allclose(np.asarray(kappa_fn), kappa_ref, atol=1e-12)
            eig_ref = float(np.linalg.eigvalsh(np.asarray(sys_nl.omega) - kappa_ref)[0])
            assert res_ng.min_softening_eig is not None
            assert abs(res_ng.min_softening_eig - eig_ref) < 1e-12

            # Direct optimize_phonons_natural_gradient strict monotonic descent from cold start
            W_cold = 0.05 * jnp.linalg.solve(sys_nl.omega, sys_nl.g_eph)
            ng_opt = optimize_phonons_natural_gradient(
                sys_nl,
                res_lbfgs.one_rdm,
                res_lbfgs.density,
                res_lbfgs.density_density,
                W_x_init=W_cold,
                max_steps=150,
                tol=1e-10,
                squeezing="full",
                gauge="zero_far_field",
            )
            assert ng_opt.converged
            assert len(ng_opt.history) >= 2
            assert np.all(np.diff(ng_opt.history) <= 0.0), (
                f"Non-monotonic history: max diff = {float(np.max(np.diff(ng_opt.history))):.3e}"
            )
            assert abs(ng_opt.min_softening_eig - eig_ref) < 1e-6

        # Spin-resolved (N_b, 2*N) covariance nullspace & translation-invariant NGSMPS* sanity checks
        sys4 = ElectronPhononSystem.chain_1d(4, t=1.0, U=4.0, omega=1.0, g0=0.65, r_g=2)
        ed4 = vqs.ExactMatterBackend.from_sector(4, 2, 2, lanczos_m=40)
        res_star_lbfgs = solve_ngsmps_ground(
            sys4, ed4, max_iter=25, tol=1e-9, translation_invariant=True, phonon_solver="lbfgs"
        )
        res_star_ng = solve_ngsmps_ground(
            sys4, ed4, max_iter=25, tol=1e-9, translation_invariant=True, phonon_solver="natural_gradient"
        )
        assert abs(res_star_ng.energy - res_star_lbfgs.energy) < 1e-7

        # Spin-resolved natural_gradient_phonon_step handles dual fixed-(N_dn, N_up) nullspace cleanly
        mom4 = res_star_lbfgs.moments
        assert mom4 is not None
        rho_2 = jnp.block(
            [
                [mom4.one_rdm_dn, jnp.zeros((4, 4))],
                [jnp.zeros((4, 4)), mom4.one_rdm_up],
            ]
        )
        n_2 = jnp.concatenate([jnp.real(jnp.diag(mom4.one_rdm_dn)), jnp.real(jnp.diag(mom4.one_rdm_up))])
        nn_2 = jnp.block([[mom4.nn_dd, mom4.nn_du], [mom4.nn_du.T, mom4.nn_uu]])
        W_2 = jnp.concatenate([0.1 * res_star_lbfgs.weyl.W_x, 0.1 * res_star_lbfgs.weyl.W_x], axis=1)
        step_2 = natural_gradient_phonon_step(
            sys4,
            jnp.zeros((4,)),
            jnp.eye(4),
            W_2,
            rho_2,
            n_2,
            nn_2,
            dtau=0.5,
            reg=1e-8,
        )
        assert step_2.energy < step_2.history[0]
        assert np.all(np.isfinite(np.asarray(step_2.W_x)))


# ---------------------------------------------------------------------------
# 4. Two-stage Gaussian Slater seed -> ITE TDVP2 warm-up -> DMRG2
# ---------------------------------------------------------------------------


def test_two_stage_gaussian_init_and_ite_warmup_to_dmrg2():
    """Gaussian SpinSlater seed -> spin_slater_to_mps -> warmup_ite_steps=2 -> dmrg2 matches ExactMatterBackend to < 1e-6."""
    with jax.enable_x64():
        L, n_dn, n_up = 4, 2, 2
        sys4 = ElectronPhononSystem.chain_1d(L, t=1.0, U=4.0, omega=1.0, g0=0.65, r_g=2)

        ed_be = vqs.ExactMatterBackend.from_sector(L, n_dn, n_up, lanczos_m=40)
        res_ed = solve_ngsmps_ground(sys4, ed_be, max_iter=30, tol=1e-9, squeezing="full")

        # Build Hartree-Fock / Fermi-sea SpinSlater seed
        _, evecs = jnp.linalg.eigh(sys4.t_bare)
        U_seed = evecs[:, :2]
        slater_seed = vqs.SpinSlater(down=U_seed, up=U_seed)

        jax_be = JaxMPSBackend(
            L,
            n_dn,
            n_up,
            config=JaxMPSConfig(
                max_bond=32,
                cutoff=1e-12,
                mpo_cutoff=1e-12,
                dmrg_tol=1e-10,
                max_sweeps=10,
                penalty=20.0,
            ),
        )

        # Verify standalone ITE step decreases energy and preserves particle number
        mps_seed = spin_slater_to_mps(slater_seed, max_bond=32, cutoff=1e-12, tol=1e-12)
        e0_seed = float(jax_be.expect_operator(mps_seed, res_ed.effective_hamiltonian))
        mps_ite, mom_ite = jax_be.step_imag_time(mps_seed, res_ed.effective_hamiltonian, dtau=0.1)
        assert float(mom_ite.energy) < e0_seed
        vd_ite, vu_ite = jax_be.number_variance(mps_ite)
        assert vd_ite + vu_ite < 1e-10

        # Full two-stage protocol: SpinSlater seed -> 2 ITE warmup outer iterations -> DMRG2
        res_2stage = solve_ngsmps_ground(
            sys4,
            jax_be,
            max_iter=30,
            tol=1e-9,
            squeezing="full",
            phonon_solver="natural_gradient",
            init_slater=slater_seed,
            warmup_ite_steps=2,
            warmup_ite_dtau=0.1,
        )

        assert abs(res_2stage.energy - res_ed.energy) < 1e-6
        np.testing.assert_allclose(
            np.asarray(res_2stage.V_total), np.asarray(res_ed.V_total), atol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(res_2stage.density), np.asarray(res_ed.density), atol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(res_2stage.one_rdm), np.asarray(res_ed.one_rdm), atol=1e-5
        )
        vd_fin, vu_fin = jax_be.number_variance(res_2stage.matter_state)
        assert vd_fin + vu_fin < 1e-10


# ---------------------------------------------------------------------------
# 5. Exact dressed 4-point Cooper-pair correlators vs gaussianx.fock
# ---------------------------------------------------------------------------


def test_dressed_cooper_pair_correlations_matches_fock_exact():
    """Exact Franck-Condon dressed s, bond, s*, d_x2y2, and d_plaquette 4-point correlators match fock.ProductSpace to < 1e-11."""
    with jax.enable_x64():
        rng = np.random.default_rng(777)
        inv_s2 = 1.0 / math.sqrt(2.0)

        def _make_squeezed_bosons(n_b: int, scale: float = 0.16) -> vqs.BosonGaussian:
            A = rng.normal(scale=scale, size=(n_b, n_b))
            S = 0.5 * (A + A.T)
            w, Q = np.linalg.eigh(S)
            G_pp = (Q * np.exp(w)[None, :]) @ Q.T
            G_xx = (Q * np.exp(-w)[None, :]) @ Q.T
            Gamma_b = jnp.asarray(np.block([[G_xx, np.zeros((n_b, n_b))], [np.zeros((n_b, n_b)), G_pp]]))
            Delta_R = jnp.asarray(rng.normal(scale=0.18, size=(2 * n_b,)), dtype=jnp.float64)
            return vqs.BosonGaussian(Delta_R, Gamma_b)

        def _fock_dressed_bond_matrix(
            L: int,
            ket_e: vqs.ExactKet,
            weyl: WeylLangFirsov,
            bos: vqs.BosonGaussian,
            bonds: list[tuple[int, int]],
            *,
            boson_cutoff: int = 10,
            use_full_ops: bool = False,
        ) -> np.ndarray:
            sp_b = fock.BosonFock(weyl.W_x.shape[0], cutoff=boson_cutoff)
            psi_b_vec = fock.state_vector(bos, sp_b)
            if use_full_ops:
                sp_f_full = fock.FermionFock(2 * L)
                prod_sp = fock.ProductSpace((sp_f_full, sp_b))
                psi_e_full = fock.state_vector(ket_e, sp_f_full)
                psi_full = fock.apply_transformation(weyl, jnp.kron(psi_e_full, psi_b_vec), prod_sp)
                psi_mat = psi_full.reshape(sp_f_full.dim, sp_b.dim)
                c_ops, _ = sp_f_full.fermion_ops(bit_order="msb", dtype=jnp.complex128)
                # gaussianx down-then-up ordering: c_{i,dn} = c_ops[i], c_{i,up} = c_ops[L + i]
                b_kets = [
                    (inv_s2 * (c_ops[L + i] @ c_ops[j] - c_ops[i] @ c_ops[L + j])) @ psi_mat
                    for i, j in bonds
                ]
            else:
                # Exact (1, 1) sector -> (0, 0) vacuum contraction on ProductSpace(FermionFock(2L, (1,1)), BosonFock):
                # b_{i,j} (c_{a,dn}^dag c_{b,up}^dag |0>) = (delta_{ja} delta_{ib} + delta_{ia} delta_{jb}) / sqrt(2) |0>
                sp_f_sec = fock.FermionFock(2 * L, n_particles=(1, 1))
                prod_sp = fock.ProductSpace((sp_f_sec, sp_b))
                psi_e_sec = ket_e.psi.reshape(-1)
                psi_full = fock.apply_transformation(weyl, jnp.kron(psi_e_sec, psi_b_vec), prod_sp)
                psi_3 = psi_full.reshape(L, L, sp_b.dim)
                b_kets = [inv_s2 * (psi_3[j, i] + psi_3[i, j]) for i, j in bonds]

            M = len(bonds)
            out = np.zeros((M, M), dtype=np.complex128)
            for a in range(M):
                for b in range(M):
                    out[a, b] = complex(jnp.vdot(b_kets[a], b_kets[b]))
            return out

        # A. Spinful dimer (L=2, N_b=2): s-wave, bond-singlet, and 1D s*-wave (full fermion_ops + nonzero Delta_p)
        L2 = 2
        sp2 = vqs.SpinSectorSpace.create(L2, 1, 1)
        psi2 = rng.normal(size=sp2.shape) + 1j * rng.normal(size=sp2.shape)
        psi2 /= np.linalg.norm(psi2)
        ket2 = vqs.ExactKet(jnp.asarray(psi2), sp2)
        bos2 = _make_squeezed_bosons(2)
        W_x2 = jnp.array([[0.22, 0.08], [0.06, 0.19]], dtype=jnp.float64)
        weyl2 = WeylLangFirsov(W_x2, jnp.zeros_like(W_x2))

        bonds2 = [(0, 0), (1, 1), (0, 1)]
        P_fock_2 = _fock_dressed_bond_matrix(
            L2, ket2, weyl2, bos2, bonds2, boson_cutoff=10, use_full_ops=True
        )

        ed2 = vqs.ExactMatterBackend(sp2)
        mps2 = exact_ket_to_jax_mps(ket2, cutoff=1e-14)
        pairs_bare_ed = ed2.pair_correlations(ket2, bonds=bonds2)
        pairs_bare_mps = mps_pair_correlations(mps2, bonds=bonds2)

        P_bond_ed = dressed_cooper_pair_correlations(weyl2, bos2, pairs_bare_ed, bonds=bonds2)
        P_bond_mps = dressed_cooper_pair_correlations(weyl2, bos2, pairs_bare_mps, bonds=bonds2)
        np.testing.assert_allclose(np.asarray(P_bond_ed), P_fock_2, atol=1e-11)
        np.testing.assert_allclose(np.asarray(P_bond_mps), P_fock_2, atol=1e-11)

        # Onsite s-wave: b_{i,i} = sqrt(2) c_{i,up} c_{i,dn} => <b_{i,i}^dag b_{j,j}> = 2 * P_s_ij
        P_s_dressed = dressed_cooper_pair_correlations(weyl2, bos2, pairs_bare_mps, channel="s")
        np.testing.assert_allclose(2.0 * np.asarray(P_s_dressed), P_fock_2[:2, :2], atol=1e-11)

        # 1D extended s*-wave: P_{s*, 0} = b_{0, 1}
        P_sstar_1d = dressed_cooper_pair_correlations(
            weyl2, bos2, pairs_bare_mps, bonds=bonds2, channel="s*"
        )
        np.testing.assert_allclose(np.asarray(P_sstar_1d), P_fock_2[2:3, 2:3], atol=1e-11)

        # B. 2D 2x2 plaquette (L=4, N_b=2): 2D extended s*-wave & d_{x^2-y^2}-wave vs exact Fock!
        L4 = 4
        sp4 = vqs.SpinSectorSpace.create(L4, 1, 1)
        psi4 = rng.normal(size=sp4.shape) + 1j * rng.normal(size=sp4.shape)
        psi4 /= np.linalg.norm(psi4)
        ket4 = vqs.ExactKet(jnp.asarray(psi4), sp4)
        bos4 = _make_squeezed_bosons(2)
        # Zero Delta_p so raw (W_x, Gamma_pp) overload is also tested directly!
        bos4_eq = vqs.BosonGaussian(
            jnp.concatenate([bos4.Delta_R[:2], jnp.zeros((2,))]), bos4.Gamma_b
        )
        W_x4 = jnp.asarray(rng.normal(scale=0.14, size=(2, L4)), dtype=jnp.float64)
        weyl4 = WeylLangFirsov(W_x4, jnp.zeros_like(W_x4))

        _, bonds_s2d, M_s2d = cooper_channel_bonds("s*", shape=(2, 2), pbc_x=False, pbc_y=True)
        _, bonds_d2d, M_d2d = cooper_channel_bonds("d_x2y2", shape=(2, 2), pbc_x=False, pbc_y=True)
        all_bonds_4 = list(dict.fromkeys(list(bonds_s2d) + list(bonds_d2d)))

        P_fock_4 = _fock_dressed_bond_matrix(L4, ket4, weyl4, bos4_eq, all_bonds_4, boson_cutoff=10)
        mps4 = exact_ket_to_jax_mps(ket4, cutoff=1e-14)
        pairs4 = mps_pair_correlations(mps4, bonds=all_bonds_4)

        G_pp4 = bos4_eq.Gamma_b[2:, 2:]
        P_s2d = dressed_cooper_pair_correlations(
            W_x4, G_pp4, pairs4, bonds=all_bonds_4, channel="s*", shape=(2, 2), pbc_x=False, pbc_y=True
        )
        P_d2d = dressed_cooper_pair_correlations(
            W_x4, G_pp4, pairs4, bonds=all_bonds_4, channel="d_x2y2", shape=(2, 2), pbc_x=False, pbc_y=True
        )

        # Build exact Fock composite channel expectations P_{ch, r} = sum_a M_{r,a} b_a
        idx_s = [all_bonds_4.index(b) for b in bonds_s2d]
        idx_d = [all_bonds_4.index(b) for b in bonds_d2d]
        P_s2d_ref = np.asarray(M_s2d) @ P_fock_4[np.ix_(idx_s, idx_s)] @ np.asarray(M_s2d).T
        P_d2d_ref = np.asarray(M_d2d) @ P_fock_4[np.ix_(idx_d, idx_d)] @ np.asarray(M_d2d).T
        np.testing.assert_allclose(np.asarray(P_s2d), P_s2d_ref, atol=1e-11)
        np.testing.assert_allclose(np.asarray(P_d2d), P_d2d_ref, atol=1e-11)

        # C. 1x3 cylinder rung (L=3, N_b=2): plaquette d_square (Eq. 12b) vs exact Fock!
        L3 = 3
        sp3 = vqs.SpinSectorSpace.create(L3, 1, 1)
        psi3 = rng.normal(size=sp3.shape) + 1j * rng.normal(size=sp3.shape)
        psi3 /= np.linalg.norm(psi3)
        ket3 = vqs.ExactKet(jnp.asarray(psi3), sp3)
        bos3 = _make_squeezed_bosons(2)
        W_x3 = jnp.asarray(rng.normal(scale=0.14, size=(2, L3)), dtype=jnp.float64)
        weyl3 = WeylLangFirsov(W_x3, jnp.zeros_like(W_x3))

        _, bonds_dp, M_dp = cooper_channel_bonds("d_plaquette", shape=(1, 3), pbc_x=False, pbc_y=True)
        P_fock_3 = _fock_dressed_bond_matrix(L3, ket3, weyl3, bos3, list(bonds_dp), boson_cutoff=10)
        mps3 = exact_ket_to_jax_mps(ket3, cutoff=1e-14)
        pairs3 = mps_pair_correlations(mps3, bonds=bonds_dp)
        P_dp = dressed_cooper_pair_correlations(
            weyl3, bos3, pairs3, bonds=bonds_dp, channel="d_plaquette", shape=(1, 3), pbc_x=False, pbc_y=True
        )
        P_dp_ref = np.asarray(M_dp) @ P_fock_3 @ np.asarray(M_dp).T
        np.testing.assert_allclose(np.asarray(P_dp), P_dp_ref, atol=1e-11)
