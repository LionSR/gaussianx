"""Exact Fock ED, ParityKondo reduction, AD smoothness, and physics tests for `gaussianx.models.cavity_kondo`."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.models import cavity_kondo as ck
from gaussianx.operator import QuadraticFermion
from gaussianx.vqs import FermionGaussian


def _build_ed_gaussian(Omega_f: np.ndarray, sp: fock.FermionFock, c, cd, *, pure: bool):
    n = sp.n_modes
    C_ops = c + cd
    if not pure:
        rho = np.asarray(fock.density_matrix(FermionGaussian.thermal(jnp.asarray(Omega_f)), sp))
    else:
        K = np.asarray(fock.to_dense(QuadraticFermion(jnp.asarray(Omega_f)), sp))
        _, evecs = np.linalg.eigh(0.5 * (K + K.conj().T))
        psi = evecs[:, 0]
        rho = np.outer(psi, psi.conj())
    Gamma_f = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    for a in range(2 * n):
        for b in range(2 * n):
            Gamma_f[a, b] = np.trace(rho @ C_ops[a] @ C_ops[b].conj().T)
    return rho, Gamma_f


@pytest.mark.slow
def test_cavity_kondo_reduces_to_parity_kondo_at_eta_zero():
    """At eta = 0 (g = 0), CavityKondoHamiltonian matches ParityKondoHamiltonian to < 1e-12."""
    with jax.enable_x64():
        n_cut = 5
        H_ck = ck.CavityKondoHamiltonian.from_ring(
            n_cutoff=n_cut,
            n_electrons=10,
            j=0.8,
            eta=0.0,
            L=12.0,
            hz=0.17,
            sigma_x_imp=-1.0,
        )
        H_pk = H_ck.to_parity_kondo()

        U0, sx = ck.singlet_orbital_seed(n_cut, n_fermi_shell=2, fill_mode="open_above")
        assert sx == -1.0
        st_singlet = FermionGaussian.from_density(U0 @ U0.T)

        # Compare both general FermionGaussian path and fast orbital path vs ParityKondoHamiltonian:
        np.testing.assert_allclose(H_ck.energy(st_singlet), H_pk.energy(st_singlet), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(H_ck.energy_orbitals(U0), H_pk.energy(st_singlet), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(H_ck.impurity_mz(st_singlet), H_pk.impurity_mz(st_singlet), atol=1e-13)
        np.testing.assert_allclose(H_ck.impurity_mz_orbitals(U0), H_pk.impurity_mz(st_singlet), atol=1e-13)

        # Also check on a rotated generic real Slater state (non-singular <P> != 0):
        rng = np.random.default_rng(123)
        M = H_ck.n_momenta
        Q, _ = np.linalg.qr(rng.normal(size=(2 * M, U0.shape[1])))
        U_rand = jnp.asarray(Q, dtype=jnp.float64)
        st_rand = FermionGaussian.from_density(U_rand @ U_rand.T)
        np.testing.assert_allclose(H_ck.energy(st_rand), H_pk.energy(st_rand), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(H_ck.energy_orbitals(U_rand), H_pk.energy(st_rand), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            H_ck.momentum_spin_correlations(st_rand),
            H_ck.momentum_spin_correlations_orbitals(U_rand),
            atol=1e-12,
        )


@pytest.mark.slow
def test_cavity_kondo_exact_fock_ed_crosscheck():
    """Verify energy, <P_e^2>, mz, and chi_{k,k'} against exact dense Fock ED for M=3 (128-dim)."""
    with jax.enable_x64():
        n_cut = 1
        M = 2 * n_cut + 1  # 3 momentum modes: k = -dk, 0, +dk
        n_modes = 2 * M
        dim_b = 1 << n_modes
        I_b = np.eye(dim_b, dtype=np.complex128)
        SX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        SY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        SZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        I2 = np.eye(2, dtype=np.complex128)

        sp = fock.FermionFock(n_modes)
        c_j, cd_j = sp.fermion_ops()
        c, cd = [np.asarray(x) for x in c_j], [np.asarray(x) for x in cd_j]
        c_dn, cd_dn = c[:M], cd[:M]
        c_up, cd_up = c[M:], cd[M:]
        N_up = sum(cd_up[i] @ c_up[i] for i in range(M))
        P_bath = np.asarray(fock.expm_herm(N_up, 1j * np.pi))
        U_K = (np.kron(I2, I_b) + 1j * np.kron(SY, P_bath)) / math.sqrt(2.0)

        plus_x = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
        minus_x = np.array([1.0, -1.0], dtype=np.complex128) / math.sqrt(2.0)

        rng = np.random.default_rng(2404)
        # 1. Generic complex thermal Gaussian state
        Ac = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
        Bc = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
        Om_c = np.block(
            [
                [0.5 * (Ac + Ac.conj().T), 0.5 * (Bc - Bc.T)],
                [0.5 * (Bc - Bc.T).conj().T, -0.5 * (Ac + Ac.conj().T).T],
            ]
        )
        rho_th, Gf_th = _build_ed_gaussian(Om_c, sp, c, cd, pure=False)

        # 2. Pure real paired Gaussian state
        Ar = rng.normal(size=(n_modes, n_modes))
        Br = rng.normal(size=(n_modes, n_modes))
        Om_r = np.block(
            [[0.5 * (Ar + Ar.T), 0.5 * (Br - Br.T)], [0.5 * (Br - Br.T).T, -0.5 * (Ar + Ar.T)]]
        )
        rho_pr, Gf_pr = _build_ed_gaussian(Om_r, sp, c, cd, pure=True)

        # 3. Exact singular (<P> = 0) normal Slater singlet state (N_fill = 3: 1 pair + 1 singlet)
        U_sing, _ = ck.singlet_orbital_seed(n_cut, n_fermi_shell=0, fill_mode="open_above")
        # Wait: n_fermi_shell=0 gives 1 cos pair (n=0) + 1 cos singlet (n=1) = 3 electrons!
        # Lift U_sing to exact Fock state!
        U_np = np.asarray(U_sing)
        psi_sing = np.zeros(dim_b, dtype=np.complex128)
        psi_sing[0] = 1.0
        for col in range(U_np.shape[1]):
            op = sum(U_np[a, col] * cd[a] for a in range(n_modes))
            psi_sing = op @ psi_sing
        psi_sing /= np.linalg.norm(psi_sing)
        rho_sing = np.outer(psi_sing, psi_sing.conj())
        st_sing = FermionGaussian.from_density(U_sing @ U_sing.T)

        for include_jkk in (False, True):
            for s_imp, ket_imp in ((1.0, plus_x), (-1.0, minus_x)):
                H_ck = ck.CavityKondoHamiltonian.from_ring(
                    n_cutoff=n_cut,
                    n_electrons=6,
                    j=0.85,
                    eta=1.3,
                    L=5.0,
                    hz=0.23,
                    sigma_x_imp=s_imp,
                    include_momentum_exchange=include_jkk,
                )
                eps_np = np.asarray(H_ck.eps_k)
                k_np = np.asarray(H_ck.k_vec)
                W_np = np.asarray(H_ck.exchange_matrix())
                J_m = float(H_ck.J_mat)
                gam = float(H_ck.gamma_cav)
                hz = float(H_ck.hz)

                P_e = sum(k_np[i] * (cd_dn[i] @ c_dn[i] + cd_up[i] @ c_up[i]) for i in range(M))
                H_bath = sum(eps_np[i] * (cd_dn[i] @ c_dn[i] + cd_up[i] @ c_up[i]) for i in range(M)) - gam * (P_e @ P_e)
                H_full = np.kron(I2, H_bath) - 0.5 * hz * np.kron(SZ, I_b)
                for i in range(M):
                    for l in range(M):
                        w = J_m * W_np[i, l]
                        sx_il = cd_up[i] @ c_dn[l] + cd_dn[i] @ c_up[l]
                        sy_il = -1j * cd_up[i] @ c_dn[l] + 1j * cd_dn[i] @ c_up[l]
                        sz_il = cd_up[i] @ c_up[l] - cd_dn[i] @ c_dn[l]
                        H_full += 0.25 * w * (
                            np.kron(SX, sx_il) + np.kron(SY, sy_il) + np.kron(SZ, sz_il)
                        )

                for tag, rho_b, st, U_opt in [
                    ("thermal_complex", rho_th, FermionGaussian(jnp.asarray(Gf_th)), None),
                    ("pure_real_paired", rho_pr, FermionGaussian(jnp.asarray(Gf_pr.real)), None),
                    ("singlet_P0", rho_sing, st_sing, U_sing),
                ]:
                    rho_orig = U_K @ np.kron(np.outer(ket_imp, ket_imp.conj()), rho_b) @ U_K.conj().T
                    e_ed = np.trace(rho_orig @ H_full).real
                    p2_ed = np.trace(rho_b @ (P_e @ P_e)).real
                    mz_ed = np.trace(rho_orig @ np.kron(SZ, I_b)).real

                    np.testing.assert_allclose(
                        H_ck.energy(st), e_ed, rtol=1e-12, atol=1e-12, err_msg=f"{include_jkk}/{s_imp}/{tag}"
                    )
                    np.testing.assert_allclose(H_ck.total_momentum_squared(st), p2_ed, rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(H_ck.impurity_mz(st), mz_ed, atol=1e-12)

                    chi_ck = np.asarray(H_ck.momentum_spin_correlations(st))
                    for i in range(M):
                        for l in range(M):
                            sx_il = cd_up[i] @ c_dn[l] + cd_dn[i] @ c_up[l]
                            sy_il = -1j * cd_up[i] @ c_dn[l] + 1j * cd_dn[i] @ c_up[l]
                            sz_il = cd_up[i] @ c_up[l] - cd_dn[i] @ c_dn[l]
                            chi_ed = 0.25 * np.trace(
                                rho_orig @ (np.kron(SX, sx_il) + np.kron(SY, sy_il) + np.kron(SZ, sz_il))
                            ).real
                            np.testing.assert_allclose(chi_ck[i, l], chi_ed, atol=1e-12)

                    if U_opt is not None:
                        np.testing.assert_allclose(H_ck.energy_orbitals(U_opt), e_ed, rtol=1e-12, atol=1e-12)
                        np.testing.assert_allclose(
                            H_ck.total_momentum_squared_orbitals(U_opt), p2_ed, rtol=1e-12, atol=1e-12
                        )
                        np.testing.assert_allclose(H_ck.impurity_mz_orbitals(U_opt), mz_ed, atol=1e-12)
                        np.testing.assert_allclose(
                            H_ck.momentum_spin_correlations_orbitals(U_opt), chi_ck, atol=1e-12
                        )

        # Also check variational upper bound against exact Fock ground state in N_e = 3 sector!
        H_v = ck.CavityKondoHamiltonian.from_ring(
            n_cutoff=1, n_electrons=6, j=0.8, eta=1.5, L=5.0, sigma_x_imp=-1.0
        )
        res = ck.solve_cavity_kondo_ground(H_v, U_sing, gtol=1e-11)
        # Build exact H_full for H_v and project to N_e = 3 sector
        eps_np = np.asarray(H_v.eps_k)
        k_np = np.asarray(H_v.k_vec)
        J_m = float(H_v.J_mat)
        gam = float(H_v.gamma_cav)
        P_e = sum(k_np[i] * (cd_dn[i] @ c_dn[i] + cd_up[i] @ c_up[i]) for i in range(M))
        N_tot = sum(cd_dn[i] @ c_dn[i] + cd_up[i] @ c_up[i] for i in range(M))
        H_bath = sum(eps_np[i] * (cd_dn[i] @ c_dn[i] + cd_up[i] @ c_up[i]) for i in range(M)) - gam * (P_e @ P_e)
        H_full = np.kron(I2, H_bath)
        for i in range(M):
            for l in range(M):
                sx_il = cd_up[i] @ c_dn[l] + cd_dn[i] @ c_up[l]
                sy_il = -1j * cd_up[i] @ c_dn[l] + 1j * cd_dn[i] @ c_up[l]
                sz_il = cd_up[i] @ c_up[l] - cd_dn[i] @ c_dn[l]
                H_full += 0.25 * J_m * (np.kron(SX, sx_il) + np.kron(SY, sy_il) + np.kron(SZ, sz_il))
        N_diag = np.diag(np.kron(I2, N_tot)).real
        idx3 = np.where(np.isclose(N_diag, 3.0))[0]
        e_ed_gs = float(np.linalg.eigvalsh(H_full[np.ix_(idx3, idx3)])[0])
        assert res.energy >= e_ed_gs - 1e-11
        assert abs(res.energy - e_ed_gs) < 0.05


def test_sym_det_and_adj_smooth_ad_through_degeneracy():
    """Verify _sym_det_and_adj JVP and reverse-mode grad through repeated and corank-1/2/3 eigenvalues."""
    with jax.enable_x64():
        rng = np.random.default_rng(77)
        for lam in [
            rng.normal(size=8),
            np.array([-1.0] * 3 + [0.0] + [1.0] * 4),
            np.array([-1.0] * 3 + [0.0, 0.0] + [1.0] * 3),
            np.array([-1.0] * 2 + [0.0, 0.0, 0.0] + [1.0] * 3),
        ]:
            Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
            K = jnp.asarray(Q @ np.diag(lam) @ Q.T)
            dK = jnp.asarray(rng.normal(size=(8, 8)))
            dK = 0.5 * (dK + dK.T)
            W = jnp.asarray(rng.normal(size=(8, 8)))
            W = 0.5 * (W + W.T)

            eps = 1e-6
            dp, ap = ck._sym_det_and_adj(K + eps * dK)
            dm, am = ck._sym_det_and_adj(K - eps * dK)
            _, (ddet_ad, dadj_ad) = jax.jvp(ck._sym_det_and_adj, (K,), (dK,))
            np.testing.assert_allclose(ddet_ad, (dp - dm) / (2 * eps), atol=1e-8)
            np.testing.assert_allclose(dadj_ad, (ap - am) / (2 * eps), atol=1e-8)

            g_rev = jax.grad(lambda x: jnp.sum(W * ck._sym_det_and_adj(x)[1]))(K)
            np.testing.assert_allclose(jnp.sum(g_rev * dK), jnp.sum(W * dadj_ad), atol=1e-12)


@pytest.mark.slow
def test_cavity_enhancement_L_invariance_and_poor_mans_scaling():
    """Verify monotonic cavity enhancement T_K(eta) > T_K0, exact L-invariance, singlet sum rule, and poor person's scaling."""
    with jax.enable_x64():
        n_cut = 15
        n_shell = 7  # closed shell = 4*7+2 = 30, singlet fill = 31 = 2*15 + 1
        N_e = 30
        U0, sx = ck.singlet_orbital_seed(n_cut, n_shell, fill_mode="open_above")
        assert sx == -1.0

        # Solve at eta = 0.0, 0.5, 1.0, 2.0 for L = 30.0:
        tks = []
        p2s = []
        chis = []
        U_cur = U0
        for eta in (0.0, 0.5, 1.0, 2.0):
            H = ck.CavityKondoHamiltonian.from_ring(
                n_cutoff=n_cut, n_electrons=N_e, j=0.8, eta=eta, L=30.0, sigma_x_imp=sx
            )
            gs = ck.solve_cavity_kondo_ground(H, U_cur, gtol=1e-12)
            U_cur = gs.orbitals
            assert abs(gs.mz) < 1e-9
            sus = ck.extract_kondo_temperature(H, U_cur, gtol=1e-12)
            tks.append(sus.T_K)
            p2s.append(gs.P2_expect)
            chi_kk = H.momentum_spin_correlations_orbitals(U_cur)
            chis.append(chi_kk)

        # 1. Exact singlet sum rule Tr(chi_kk) ~ -3/4
        assert abs(float(jnp.trace(chis[0])) + 0.75) < 2e-3
        assert abs(float(jnp.trace(chis[-1])) + 0.75) < 2e-3

        # 2. Strict monotonic cavity enhancement T_K(eta) > T_K0 and positive virtual photons / entanglement
        assert tks[0] < tks[1] < tks[2] < tks[3]
        dn1 = float(ck.kondo_induced_photons(p2s[2], 1.0, N_e))
        see1 = float(ck.photon_electron_entanglement(p2s[2], 1.0, N_e))
        assert dn1 > 0.0 and see1 > 0.0

        # 3. Agreement in order of magnitude and sign with analytical poor person's scaling (Eq. 29)
        pp_ratio_1 = float(ck.poor_mans_kondo_temperature(1.0, 0.8, N_e))
        var_ratio_1 = tks[2] / tks[0]
        assert var_ratio_1 > 1.0 and pp_ratio_1 > 1.0
        assert abs((var_ratio_1 - 1.0) / (pp_ratio_1 - 1.0) - 1.0) < 0.35

        # 4. Exact L-invariance of T_K(1)/T_K0 and omega_c * delta_N_ph / T_K0 under L -> 2*L.
        # The L = 2L solves follow the same continuation path eta = 0 -> 0.5 -> 1 as the
        # L solves above. Doubling L rescales every energy by the exact binary factor 1/4,
        # so the two optimizer trajectories agree to roundoff. Solutions reached along
        # different continuation paths differ by the convergence error of the
        # finite-field susceptibility, gtol * max(eps_k) / hz ~ 4e-8 per solve here
        # (measured 6e-8 to 1.7e-7 on T_K(1)/T_K0), which is not what this check probes.
        U_2L = U0
        tks_2L = {}
        for eta in (0.0, 0.5, 1.0):
            H_2L = ck.CavityKondoHamiltonian.from_ring(
                n_cutoff=n_cut, n_electrons=N_e, j=0.8, eta=eta, L=60.0, sigma_x_imp=sx
            )
            gs1_2L = ck.solve_cavity_kondo_ground(H_2L, U_2L, gtol=1e-12)
            U_2L = gs1_2L.orbitals
            tks_2L[eta] = ck.extract_kondo_temperature(H_2L, U_2L, gtol=1e-12).T_K
        tk0_2L = tks_2L[0.0]
        tk1_2L = tks_2L[1.0]

        np.testing.assert_allclose(tk0_2L, tks[0] / 4.0, rtol=1e-10)
        np.testing.assert_allclose(tk1_2L / tk0_2L, tks[2] / tks[0], rtol=1e-10)
        dn1_2L = float(ck.kondo_induced_photons(gs1_2L.P2_expect, 1.0, N_e))
        np.testing.assert_allclose(dn1_2L / tk0_2L, dn1 / tks[0], rtol=1e-10)

        # 5. Analytic squeezing identity N_ph(0, g) == sinh^2(r)
        for eta in (0.0, 0.5, 1.5, 3.0):
            r = float(ck.cavity_squeezing_parameter(eta))
            np.testing.assert_allclose(float(ck.cavity_squeezed_photons(eta)), math.sinh(r) ** 2, atol=1e-14)
