"""Pure-JAX exact unit tests for `gaussianx.tn` (`sites`, `ngsmps`, Givens circuit, dressed Cooper pairs).

Runs with ZERO `quimb` import in `gaussianx/cpu` CI (< 15 s).
"""

from __future__ import annotations

import math
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock, vqs
from gaussianx.tn import (
    BosonSite,
    ElectronPhononSystem,
    LocalSite,
    SpinSite,
    SpinfulFermionSite,
    SpinlessFermionSite,
    cooper_channel_bonds,
    correlation_matrix_to_givens_circuit,
    dressed_cooper_pair_correlations,
    dressed_one_rdm,
    dressed_pair_correlations,
    effective_V_nn,
    natural_gradient_phonon_step,
    optimal_squeezing_gamma_pp,
    optimize_phonons_natural_gradient,
    phonon_softening_matrix,
    pullback_effective_hamiltonian,
    solve_ngsmps_ground,
)
from gaussianx.transformations.displacement import WeylLangFirsov
import pytest


@pytest.fixture(autouse=True)
def _quimb_blocked(monkeypatch):
    """Make `import quimb` raise during each test, whether or not an earlier test loaded it."""
    monkeypatch.setitem(sys.modules, "quimb", None)


def test_sites_algebra_and_givens_circuit_pure_jax():
    """Verify LocalSite CAR/CCR/SU(2) algebras and Fishman-White Givens circuit without importing quimb."""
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
        np.testing.assert_allclose(
            sf.op("Sx") @ sf.op("Sy") - sf.op("Sy") @ sf.op("Sx"), 1j * sf.op("Sz"), atol=1e-14
        )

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

        # SpinSite spin-1/2 (Pauli) and spin-1
        sp_half = SpinSite(0.5, pauli=True)
        np.testing.assert_allclose(
            sp_half.op("Sx") @ sp_half.op("Sy") - sp_half.op("Sy") @ sp_half.op("Sx"),
            2j * sp_half.op("Sz"),
            atol=1e-14,
        )
        sp_one = SpinSite(1.0, pauli=False)
        assert sp_one.dim == 3
        np.testing.assert_allclose(
            sp_one.op("Sx") @ sp_one.op("Sy") - sp_one.op("Sy") @ sp_one.op("Sx"),
            1j * sp_one.op("Sz"),
            atol=1e-14,
        )

        # Pure-NumPy Fishman-White Givens circuit single-particle reconstruction (real & complex)
        rng = np.random.default_rng(2026)
        L, n_f = 6, 3
        for is_cplx in (False, True):
            raw = rng.normal(size=(L, L)) + (1j * rng.normal(size=(L, L)) if is_cplx else 0.0)
            _, evecs = np.linalg.eigh(0.5 * (raw + raw.conj().T))
            U = evecs[:, :n_f]
            C_ref = U.conj() @ U.T
            occ, gates = correlation_matrix_to_givens_circuit(C_ref, tol=1e-12)
            assert sum(occ) == n_f
            if not is_cplx:
                assert all(g.is_real() for g in gates)
            U_tot = np.eye(L, dtype=np.complex128 if is_cplx else np.float64)
            for g in gates:
                k = g.site
                U_tot[:, k : k + 2] = U_tot[:, k : k + 2] @ g.matrix_2x2(force_complex=is_cplx)
            P_rec = U_tot @ np.diag(occ) @ U_tot.conj().T
            np.testing.assert_allclose(P_rec.conj(), C_ref, atol=1e-12)


@pytest.mark.slow
def test_ngsmps_pullback_v_inst_v_ret_and_natural_gradient_vs_lbfgs():
    """Verify V_inst + V_ret decomposition, Eq. (9) squeezing, and natural-gradient vs L-BFGS on ExactMatterBackend."""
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

            # Eq. (10) V_total = V_inst + V_ret identity & pullback consistency
            V_tot, V_inst, V_ret = effective_V_nn(sys_nl, res_ng.weyl)
            np.testing.assert_allclose(np.asarray(V_tot), np.asarray(V_inst + V_ret), atol=1e-14)
            np.testing.assert_allclose(np.asarray(V_tot), np.asarray(res_ng.V_total), atol=1e-14)
            assert float(jnp.min(jnp.linalg.eigvalsh(V_inst))) < 0.0
            assert float(jnp.min(jnp.linalg.eigvalsh(V_ret))) >= -1e-12

            # Eq. (9) squeezing fixed point self-consistency
            G_pp_eq9, G_xx_eq9 = optimal_squeezing_gamma_pp(
                sys_nl.omega,
                sys_nl.t_bare,
                res_ng.one_rdm,
                res_ng.weyl.W_x,
                squeezing="full",
            )
            np.testing.assert_allclose(
                np.asarray(G_pp_eq9 @ G_xx_eq9), np.eye(L), atol=1e-12
            )
            np.testing.assert_allclose(
                np.asarray(res_ng.bosons.Gamma_b[L:, L:]), np.asarray(G_pp_eq9), atol=1e-6
            )

            # Natural gradient agrees with L-BFGS to < 1e-7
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

            # Verify softening matrix kappa & min_softening_eig against explicit Eq. (10)/(A16)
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
            assert np.all(np.diff(ng_opt.history) <= 0.0)
            assert abs(ng_opt.min_softening_eig - eig_ref) < 1e-6

            # Pullback effective Hamiltonian energy matches variational total energy
            H_pb, _, _, _, _ = pullback_effective_hamiltonian(
                sys_nl,
                res_ng.weyl.W_x,
                res_ng.bosons.Gamma_b[L:, L:],
                res_ng.density,
                Delta_x=res_ng.bosons.Delta_R[:L],
            )
            assert abs(float(H_pb.expect_from_moments(res_ng.moments)) - res_ng.energy) < 1e-12
            rho_dr = dressed_one_rdm(res_ng.weyl, res_ng.bosons, res_ng.one_rdm)
            np.testing.assert_allclose(np.diag(np.asarray(rho_dr)), np.asarray(res_ng.density), atol=1e-12)

        # Translation-invariant NGSMPS* & spin-resolved (N_b, 2*N) covariance nullspace
        sys4 = ElectronPhononSystem.chain_1d(4, t=1.0, U=4.0, omega=1.0, g0=0.65, r_g=2)
        ed4 = vqs.ExactMatterBackend.from_sector(4, 2, 2, lanczos_m=40)
        res_star_lbfgs = solve_ngsmps_ground(
            sys4, ed4, max_iter=25, tol=1e-9, translation_invariant=True, phonon_solver="lbfgs"
        )
        res_star_ng = solve_ngsmps_ground(
            sys4, ed4, max_iter=25, tol=1e-9, translation_invariant=True, phonon_solver="natural_gradient"
        )
        assert abs(res_star_ng.energy - res_star_lbfgs.energy) < 1e-7

        mom4 = res_star_lbfgs.moments
        assert mom4 is not None
        rho_2 = jnp.block(
            [[mom4.one_rdm_dn, jnp.zeros((4, 4))], [jnp.zeros((4, 4)), mom4.one_rdm_up]]
        )
        n_2 = jnp.concatenate([jnp.real(jnp.diag(mom4.one_rdm_dn)), jnp.real(jnp.diag(mom4.one_rdm_up))])
        nn_2 = jnp.block([[mom4.nn_dd, mom4.nn_du], [mom4.nn_du.T, mom4.nn_uu]])
        W_2 = jnp.concatenate([0.1 * res_star_lbfgs.weyl.W_x, 0.1 * res_star_lbfgs.weyl.W_x], axis=1)
        step_2 = natural_gradient_phonon_step(
            sys4, jnp.zeros((4,)), jnp.eye(4), W_2, rho_2, n_2, nn_2, dtau=0.5, reg=1e-8
        )
        assert step_2.energy < step_2.history[0]
        assert np.all(np.isfinite(np.asarray(step_2.W_x)))


@pytest.mark.slow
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
            Gamma_b = jnp.asarray(
                np.block([[G_xx, np.zeros((n_b, n_b))], [np.zeros((n_b, n_b)), G_pp]])
            )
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
                b_kets = [
                    (inv_s2 * (c_ops[L + i] @ c_ops[j] - c_ops[i] @ c_ops[L + j])) @ psi_mat
                    for i, j in bonds
                ]
            else:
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

        # A. Spinful dimer (L=2, N_b=2): s-wave, bond-singlet, 1D s*-wave (with nonzero Delta_p)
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
        pairs_bare_2 = ed2.pair_correlations(ket2, bonds=bonds2)

        P_bond_2 = dressed_cooper_pair_correlations(weyl2, bos2, pairs_bare_2, bonds=bonds2)
        np.testing.assert_allclose(np.asarray(P_bond_2), P_fock_2, atol=1e-11)
        pairs_dr_2 = dressed_pair_correlations(weyl2, bos2, pairs_bare_2, bonds=bonds2)
        np.testing.assert_allclose(np.asarray(pairs_dr_2.P_bond), P_fock_2, atol=1e-11)

        P_s_dr = dressed_cooper_pair_correlations(weyl2, bos2, pairs_bare_2, channel="s")
        np.testing.assert_allclose(2.0 * np.asarray(P_s_dr), P_fock_2[:2, :2], atol=1e-11)

        P_sstar_1d = dressed_cooper_pair_correlations(
            weyl2, bos2, pairs_bare_2, bonds=bonds2, channel="s*"
        )
        np.testing.assert_allclose(np.asarray(P_sstar_1d), P_fock_2[2:3, 2:3], atol=1e-11)

        # B. 2D 2x2 plaquette (L=4, N_b=2): 2D s*-wave & d_{x^2-y^2}-wave
        L4 = 4
        sp4 = vqs.SpinSectorSpace.create(L4, 1, 1)
        psi4 = rng.normal(size=sp4.shape) + 1j * rng.normal(size=sp4.shape)
        psi4 /= np.linalg.norm(psi4)
        ket4 = vqs.ExactKet(jnp.asarray(psi4), sp4)
        bos4 = _make_squeezed_bosons(2)
        bos4_eq = vqs.BosonGaussian(
            jnp.concatenate([bos4.Delta_R[:2], jnp.zeros((2,))]), bos4.Gamma_b
        )
        W_x4 = jnp.asarray(rng.normal(scale=0.14, size=(2, L4)), dtype=jnp.float64)
        weyl4 = WeylLangFirsov(W_x4, jnp.zeros_like(W_x4))

        _, bonds_s2d, M_s2d = cooper_channel_bonds("s*", shape=(2, 2), pbc_x=False, pbc_y=True)
        _, bonds_d2d, M_d2d = cooper_channel_bonds("d_x2y2", shape=(2, 2), pbc_x=False, pbc_y=True)
        all_bonds_4 = list(dict.fromkeys(list(bonds_s2d) + list(bonds_d2d)))

        P_fock_4 = _fock_dressed_bond_matrix(L4, ket4, weyl4, bos4_eq, all_bonds_4, boson_cutoff=10)
        pairs4 = vqs.ExactMatterBackend(sp4).pair_correlations(ket4, bonds=all_bonds_4)

        G_pp4 = bos4_eq.Gamma_b[2:, 2:]
        P_s2d = dressed_cooper_pair_correlations(
            W_x4, G_pp4, pairs4, bonds=all_bonds_4, channel="s*", shape=(2, 2), pbc_x=False, pbc_y=True
        )
        P_d2d = dressed_cooper_pair_correlations(
            W_x4, G_pp4, pairs4, bonds=all_bonds_4, channel="d_x2y2", shape=(2, 2), pbc_x=False, pbc_y=True
        )
        idx_s = [all_bonds_4.index(b) for b in bonds_s2d]
        idx_d = [all_bonds_4.index(b) for b in bonds_d2d]
        np.testing.assert_allclose(
            np.asarray(P_s2d), np.asarray(M_s2d) @ P_fock_4[np.ix_(idx_s, idx_s)] @ np.asarray(M_s2d).T, atol=1e-11
        )
        np.testing.assert_allclose(
            np.asarray(P_d2d), np.asarray(M_d2d) @ P_fock_4[np.ix_(idx_d, idx_d)] @ np.asarray(M_d2d).T, atol=1e-11
        )

        # C. 1x3 cylinder rung: d_plaquette (Eq. 12b)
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
        pairs3 = vqs.ExactMatterBackend(sp3).pair_correlations(ket3, bonds=bonds_dp)
        P_dp = dressed_cooper_pair_correlations(
            weyl3, bos3, pairs3, bonds=bonds_dp, channel="d_plaquette", shape=(1, 3), pbc_x=False, pbc_y=True
        )
        np.testing.assert_allclose(
            np.asarray(P_dp), np.asarray(M_dp) @ P_fock_3 @ np.asarray(M_dp).T, atol=1e-11
        )
