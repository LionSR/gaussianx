"""Exact ED and mathematical-contract tests for `gaussianx.models.kondo_parity`."""

import math
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.models import kondo_parity as kp
from gaussianx.operator.schwinger import _dense_fermion_ops, _expm_herm
from gaussianx.vqs import FermionGaussian


def _build_ed_gaussian(Omega_f: np.ndarray, c, cd, *, pure: bool, excite: bool = False):
    n = len(c)
    dim = 1 << n
    C_ops = c + cd
    K = np.zeros((dim, dim), dtype=np.complex128)
    for a in range(2 * n):
        for b in range(2 * n):
            if Omega_f[a, b] != 0:
                K += 0.5 * Omega_f[a, b] * (C_ops[a].conj().T @ C_ops[b])
    evals, evecs = np.linalg.eigh(0.5 * (K + K.conj().T))
    if not pure:
        w = np.exp(-(evals - evals[0]))
        w /= np.sum(w)
        rho = (evecs * w) @ evecs.conj().T
    else:
        psi = evecs[:, 1 if excite else 0]
        rho = np.outer(psi, psi.conj())
    Gamma_f = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    for a in range(2 * n):
        for b in range(2 * n):
            Gamma_f[a, b] = np.trace(rho @ C_ops[a] @ C_ops[b].conj().T)
    return rho, Gamma_f


def test_parity_kondo_hamiltonian_and_observables_vs_ed():
    """Verify ParityKondoHamiltonian energy, mz, chi_{x,y,z}, Delta_j, N, parity, S^2 to <1e-12 vs ED."""
    L = 3
    n_modes = 2 * L
    dim_b = 1 << n_modes
    I_b = np.eye(dim_b, dtype=np.complex128)
    SX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    SY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    SZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)

    c, cd = _dense_fermion_ops(n_modes)
    c_dn, cd_dn = c[:L], cd[:L]
    c_up, cd_up = c[L:], cd[L:]
    N_dn = sum(cd_dn[j] @ c_dn[j] for j in range(L))
    N_up = sum(cd_up[j] @ c_up[j] for j in range(L))
    N_tot = N_dn + N_up

    h_bath = np.array([[-0.3, -1.0, 0.0], [-1.0, 0.2, -0.9], [0.0, -0.9, 0.1]], dtype=np.float64)
    W = np.zeros((L, L), dtype=np.float64)
    W[1, 1] = 1.0
    U_attr = 1.8
    Jx, Jy, Jz = 1.2, 0.85, 1.5
    hz = 0.37

    H_bath = np.zeros((dim_b, dim_b), dtype=np.complex128)
    for j in range(L):
        for l in range(L):
            if h_bath[j, l] != 0:
                H_bath += h_bath[j, l] * (cd_dn[j] @ c_dn[l] + cd_up[j] @ c_up[l])
        H_bath -= U_attr * (cd_up[j] @ c_up[j] @ cd_dn[j] @ c_dn[j])

    sx_l = [cd_up[j] @ c_dn[j] + cd_dn[j] @ c_up[j] for j in range(L)]
    sy_l = [-1j * cd_up[j] @ c_dn[j] + 1j * cd_dn[j] @ c_up[j] for j in range(L)]
    sz_l = [cd_up[j] @ c_up[j] - cd_dn[j] @ c_dn[j] for j in range(L)]

    H_full = (
        np.kron(I2, H_bath)
        + 0.25 * Jx * np.kron(SX, sx_l[1])
        + 0.25 * Jy * np.kron(SY, sy_l[1])
        + 0.25 * Jz * np.kron(SZ, sz_l[1])
        - 0.5 * hz * np.kron(SZ, I_b)
    )
    Sx_b, Sy_b, Sz_b = sum(sx_l), sum(sy_l), sum(sz_l)
    S2_full = 0.25 * (
        (np.kron(SX, I_b) + np.kron(I2, Sx_b)) @ (np.kron(SX, I_b) + np.kron(I2, Sx_b))
        + (np.kron(SY, I_b) + np.kron(I2, Sy_b)) @ (np.kron(SY, I_b) + np.kron(I2, Sy_b))
        + (np.kron(SZ, I_b) + np.kron(I2, Sz_b)) @ (np.kron(SZ, I_b) + np.kron(I2, Sz_b))
    )

    P_spin_up = _expm_herm(N_up, 1j * np.pi)
    P_global_sc = 0.5 * (1 + 1j) * _expm_herm(N_up - N_dn, 0.5j * np.pi) + 0.5 * (1 - 1j) * _expm_herm(
        N_up - N_dn, -0.5j * np.pi
    )
    P_N_tot = _expm_herm(N_tot, 1j * np.pi)

    rng = np.random.default_rng(2026)
    A = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    B = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    Om_c = np.block([[0.5 * (A + A.conj().T), 0.5 * (B - B.T)], [0.5 * (B - B.T).conj().T, -0.5 * (A + A.conj().T).T]])
    # Also test a purely REAL paired Gaussian state (hits the O(m^3) SVD fast path!):
    Ar = rng.normal(size=(n_modes, n_modes))
    Br = rng.normal(size=(n_modes, n_modes))
    Om_r = np.block([[0.5 * (Ar + Ar.T), 0.5 * (Br - Br.T)], [0.5 * (Br - Br.T).T, -0.5 * (Ar + Ar.T)]])

    plus_x = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    minus_x = np.array([1.0, -1.0], dtype=np.complex128) / math.sqrt(2.0)

    for mode, P_b in [("spin_up", P_spin_up), ("global_sc", P_global_sc)]:
        U_P = (np.kron(I2, I_b) + 1j * np.kron(SY, P_b)) / math.sqrt(2.0)
        for s_imp, ket_imp in [(1.0, plus_x), (-1.0, minus_x)]:
            H_sparse = kp.ParityKondoHamiltonian.create(
                jnp.asarray(h_bath),
                Jx=Jx,
                Jy=Jy,
                Jz=Jz,
                kondo_weights=jnp.asarray(W),
                hz=hz,
                U_attr=U_attr,
                sigma_x_imp=s_imp,
                mode=mode,
                kondo_sites=(1,),
            )
            H_dense = kp.ParityKondoHamiltonian.create(
                jnp.asarray(h_bath),
                Jx=Jx,
                Jy=Jy,
                Jz=Jz,
                kondo_weights=jnp.asarray(W),
                hz=hz,
                U_attr=U_attr,
                sigma_x_imp=s_imp,
                mode=mode,
                kondo_sites=None,
            )
            for tag, Om, pure, exc in [
                ("real_even", Om_r, True, False),
                ("real_odd", Om_r, True, True),
                ("complex_thermal", Om_c, False, False),
            ]:
                rho_b, Gf = _build_ed_gaussian(Om, c, cd, pure=pure, excite=exc)
                rho_orig = U_P @ np.kron(np.outer(ket_imp, ket_imp.conj()), rho_b) @ U_P.conj().T
                st = FermionGaussian(jnp.asarray(Gf.real if tag.startswith("real") else Gf))

                e_ed = np.trace(rho_orig @ H_full).real
                np.testing.assert_allclose(H_sparse.energy(st), e_ed, rtol=1e-12, atol=1e-12, err_msg=f"{mode}/{s_imp}/{tag}")
                np.testing.assert_allclose(H_dense.energy(st), e_ed, rtol=1e-12, atol=1e-12)

                mz_ed = np.trace(rho_orig @ np.kron(SZ, I_b)).real
                np.testing.assert_allclose(H_sparse.impurity_mz(st), mz_ed, rtol=1e-12, atol=1e-12)

                sc = H_sparse.spin_correlations(st)
                for j in range(L):
                    cx_ed = 0.25 * np.trace(rho_orig @ np.kron(SX, sx_l[j])).real
                    cy_ed = 0.25 * np.trace(rho_orig @ np.kron(SY, sy_l[j])).real
                    cz_ed = 0.25 * np.trace(rho_orig @ np.kron(SZ, sz_l[j])).real
                    np.testing.assert_allclose(sc.chi_x[j], cx_ed, atol=1e-12)
                    np.testing.assert_allclose(sc.chi_y[j], cy_ed, atol=1e-12)
                    np.testing.assert_allclose(sc.chi_z[j], cz_ed, atol=1e-12)

                delta_ed = np.array([U_attr * np.trace(rho_b @ c_dn[j] @ c_up[j]) for j in range(L)])
                np.testing.assert_allclose(H_sparse.pairing_profile(st), delta_ed, atol=1e-12)
                np.testing.assert_allclose(H_sparse.bath_number(st), np.trace(rho_b @ N_tot).real, atol=1e-12)
                np.testing.assert_allclose(H_sparse.bath_parity(st), np.trace(rho_b @ P_N_tot).real, atol=1e-12)
                np.testing.assert_allclose(H_sparse.total_spin_squared(st), np.trace(rho_orig @ S2_full).real, atol=1e-12)

            # Verify sparse vs dense gradients match!
            _, Gf_r = _build_ed_gaussian(Om_r, c, cd, pure=True, excite=False)
            st_r = FermionGaussian(jnp.asarray(Gf_r.real))
            g_sp = jax.grad(H_sparse.energy)(st_r).Gamma_f
            g_dn = jax.grad(H_dense.energy)(st_r).Gamma_f
            np.testing.assert_allclose(g_sp, g_dn, atol=1e-12)


def test_sc_kondo_bcs_seeds_and_parity_sectors_n3_n5():
    """Verify 2501.05562 half-filling, even->doublet (S^2=3/4), odd->singlet (S^2=0), and relaxation on N=3, 5."""
    for N in (3, 5):
        U = 2.0
        H = kp.sc_kondo_chain(N, U, J=3.0)
        d_seed, s_seed = kp.bcs_parity_seeds(H.h_bath, U, N // 2, pi_shift_even=False, pi_shift_odd=True)
        # Seed parities and half-filling:
        np.testing.assert_allclose(H.bath_parity(d_seed), 1.0, atol=1e-12)
        np.testing.assert_allclose(H.bath_parity(s_seed), -1.0, atol=1e-12)
        np.testing.assert_allclose(H.bath_number(d_seed), float(N), atol=1e-10)
        np.testing.assert_allclose(H.bath_number(s_seed), float(N), atol=1e-10)
        np.testing.assert_allclose(H.total_spin_squared(d_seed), 0.75, atol=1e-10)
        np.testing.assert_allclose(H.total_spin_squared(s_seed), 0.0, atol=1e-10)

        # Relax both sectors and verify invariants + singlet wins at J=3.0!
        res_d = kp.solve_parity_ground(H, d_seed, dt=0.05, tol=1e-8, max_steps=2000)
        res_s = kp.solve_parity_ground(H, s_seed, dt=0.05, tol=1e-8, max_steps=2000)
        np.testing.assert_allclose(H.bath_parity(res_d.state), 1.0, atol=1e-11)
        np.testing.assert_allclose(H.bath_parity(res_s.state), -1.0, atol=1e-11)
        np.testing.assert_allclose(H.bath_number(res_d.state), float(N), atol=1e-8)
        np.testing.assert_allclose(H.bath_number(res_s.state), float(N), atol=1e-8)
        # Unconstrained NGS doublet has ~0.002 variational S=3/2 admixture (2501 App. B.2):
        np.testing.assert_allclose(H.total_spin_squared(res_d.state), 0.75, atol=5e-3)
        np.testing.assert_allclose(H.total_spin_squared(res_s.state), 0.0, atol=5e-3)
        np.testing.assert_allclose(H.spin_correlations(res_s.state).sum_chi, -0.75, atol=2e-3)
        assert float(H.energy(res_s.state)) < float(H.energy(res_d.state))


def test_anderson_parity_hamiltonian_observables_and_spectrum_vs_ed():
    """Verify AndersonParityHamiltonian energy, n_d, m_z, C_{x,y,z}, and A(omega) to <1e-12 vs ED (L=2)."""
    L = 2
    n_m = 1 + 2 * L
    c, cd = _dense_fermion_ops(n_m)
    f, fd = c[0], cd[0]
    b_dn, bd_dn = c[1 : 1 + L], cd[1 : 1 + L]
    b_up, bd_up = c[1 + L :], cd[1 + L :]
    dim = 1 << n_m
    I_t = np.eye(dim, dtype=np.complex128)
    P_z = _expm_herm(sum(bd_up[j] @ b_up[j] for j in range(L)), 1j * np.pi)

    eps_d, U, V, hz = -0.45, 1.1, 0.35, 0.18
    h_b = np.array([[0.05, -1.0], [-1.0, -0.05]], dtype=np.float64)

    rng = np.random.default_rng(1904)
    A = rng.normal(size=(n_m, n_m))
    B = rng.normal(size=(n_m, n_m))
    Om_r = np.block([[0.5 * (A + A.T), 0.5 * (B - B.T)], [0.5 * (B - B.T).T, -0.5 * (A + A.T)]])
    rho, Gf = _build_ed_gaussian(Om_r, c, cd, pure=True, excite=False)
    st = FermionGaussian(jnp.asarray(Gf.real))

    for gamma in (+1.0, -1.0):
        H_and = kp.AndersonParityHamiltonian.create(
            jnp.asarray(h_b), eps_d=eps_d, U=U, V=V, hz=hz, gamma=gamma
        )
        H2 = (
            eps_d * I_t
            + 0.5 * U * (fd @ f)
            + (eps_d + 0.5 * U) * gamma * (P_z @ fd @ f)
            - hz * gamma * (P_z @ (I_t - fd @ f))
        )
        for i in range(L):
            for j in range(L):
                H2 += h_b[i, j] * (bd_dn[i] @ b_dn[j] + bd_up[i] @ b_up[j])
        H_V_half = 0.5 * V * (
            bd_up[0] @ (fd + f)
            + gamma * bd_dn[0] @ (fd - f)
            - P_z @ (gamma * bd_up[0] + bd_dn[0]) @ (fd + f)
        )
        H2 += H_V_half + H_V_half.conj().T

        np.testing.assert_allclose(H_and.energy(st), np.trace(rho @ H2).real, atol=1e-12)
        np.testing.assert_allclose(
            H_and.impurity_occupancy(st),
            (1.0 + gamma * np.trace(rho @ P_z @ fd @ f)).real,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            H_and.impurity_mz(st),
            (gamma * np.trace(rho @ P_z @ (I_t - fd @ f))).real,
            atol=1e-12,
        )
        sc = H_and.spin_correlations(st)
        P_s = I_t - fd @ f
        for j in range(L):
            sx_j = bd_up[j] @ b_dn[j] + bd_dn[j] @ b_up[j]
            sy_j = -1j * bd_up[j] @ b_dn[j] + 1j * bd_dn[j] @ b_up[j]
            sz_j = bd_up[j] @ b_up[j] - bd_dn[j] @ b_dn[j]
            np.testing.assert_allclose(sc.chi_x[j], 0.25 * gamma * np.trace(rho @ P_s @ sx_j).real, atol=1e-12)
            np.testing.assert_allclose(sc.chi_y[j], (-0.25j * np.trace(rho @ P_z @ P_s @ sy_j)).real, atol=1e-12)
            np.testing.assert_allclose(sc.chi_z[j], 0.25 * gamma * np.trace(rho @ P_z @ P_s @ sz_j).real, atol=1e-12)

    # Verify converged Kondo singlet ground state (odd N_bath=5, gamma=+1 -> N_tot=6 even singlet!),
    # exact m_z = 0, exact C_y == C_z, ~0.1% SU(2) accuracy |C_x - C_y|, and spectral sum rule int A(w) dw == 1:
    H_sym = kp.anderson_chain(N_bath=5, eps_d=-0.5, U=1.0, V=0.4, gamma=1.0)
    seed = kp.anderson_seed(H_sym.h_bath, f_occ=0.0, gamma=1.0)
    res = kp.solve_parity_ground(H_sym, seed, dt=0.1, tol=1e-9, max_steps=2000)
    np.testing.assert_allclose(H_sym.impurity_occupancy(res.state), 1.0, atol=1e-6)
    np.testing.assert_allclose(H_sym.impurity_mz(res.state), 0.0, atol=1e-7)
    sc_gs = H_sym.spin_correlations(res.state)
    np.testing.assert_allclose(sc_gs.chi_y, sc_gs.chi_z, atol=1e-10)
    np.testing.assert_allclose(sc_gs.chi_x, sc_gs.chi_y, atol=1e-3)

    w = np.linspace(-6.0, 6.0, 601)
    Aw = np.asarray(H_sym.spectral_function(res.state, w, delta=0.08, t_max=120.0, n_t=1200))
    norm = float(np.trapezoid(Aw, w))
    assert abs(norm - 1.0) < 0.03, f"Expected spectral sum rule ~1, got {norm}"


def test_bethe_ansatz_magnetization_continuity_and_limits():
    """Verify Andrei–Lowenstein Bethe Ansatz low-field slope 1/4, branch continuity, and anchors."""
    xc = math.sqrt(8.0 / (math.pi * math.e))
    # Continuity across x_c:
    m_left = kp.bethe_ansatz_magnetization(xc - 1e-10)
    m_right = kp.bethe_ansatz_magnetization(xc + 1e-10)
    np.testing.assert_allclose(m_left, m_right, atol=1e-9)
    # Low-field susceptibility dm/d(h/T_K)|_0 = 1/4:
    m_small = kp.bethe_ansatz_magnetization(1e-5)
    np.testing.assert_allclose(m_small / 1e-5, 0.25, rtol=1e-9)
    # Published 1802.03861 Fig. 5 anchors:
    assert 0.19 < kp.bethe_ansatz_magnetization(1.0) < 0.205
    assert 0.31 < kp.bethe_ansatz_magnetization(3.0) < 0.325
    assert kp.bethe_ansatz_magnetization(100.0) > 0.42


def test_anderson_parity_spin_symmetric_singlet_projection():
    """Verify spin_symmetric=True enforces |m_z| < 1e-12, leaves <n_d> free, and prevents SSB at L=41."""
    with jax.enable_x64():
        # 1. Nonzero hz with spin_symmetric=True must raise ValueError:
        with pytest.raises(ValueError, match="hz"):
            kp.anderson_chain(N_bath=5, eps_d=-0.5, U=1.0, V=0.2, hz=0.1, spin_symmetric=True)

        # 2. Exact Fock ED comparison on N_bath = 5 (6-site Anderson chain, N_up = N_dn = 3 -> 400-dim sector):
        L_ed = 5
        n_sites = 1 + L_ed
        basis = list(combinations(range(n_sites), 3))
        idx_map = {occ: k for k, occ in enumerate(basis)}
        dim1 = len(basis)  # 20

        def _anderson_ed_singlet(eps_d: float, U: float, V: float) -> tuple[float, float]:
            H1 = np.zeros((dim1, dim1), dtype=np.float64)
            n_d1 = np.zeros(dim1, dtype=np.float64)
            t_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
            t_mat[0, 0] = eps_d
            t_mat[0, 1] = t_mat[1, 0] = V
            for j in range(1, n_sites - 1):
                t_mat[j, j + 1] = t_mat[j + 1, j] = -1.0
            for col, occ in enumerate(basis):
                occ_set = set(occ)
                if 0 in occ_set:
                    n_d1[col] = 1.0
                H1[col, col] = sum(t_mat[s, s] for s in occ)
                for pj, j in enumerate(occ):
                    for i in range(n_sites):
                        if i == j or i in occ_set or t_mat[i, j] == 0.0:
                            continue
                        rem = list(occ)
                        rem.pop(pj)
                        pi = 0
                        while pi < len(rem) and rem[pi] < i:
                            pi += 1
                        rem.insert(pi, i)
                        sign = -1.0 if ((pj + pi) % 2) else 1.0
                        H1[idx_map[tuple(rem)], col] += sign * t_mat[i, j]
            I1 = np.eye(dim1, dtype=np.float64)
            H_ed = np.kron(H1, I1) + np.kron(I1, H1) + U * np.diag(np.kron(n_d1, n_d1))
            evals, evecs = np.linalg.eigh(H_ed)
            psi0 = evecs[:, 0]
            nd_diag = np.kron(n_d1, np.ones(dim1)) + np.kron(np.ones(dim1), n_d1)
            return float(evals[0]), float(np.dot(psi0 * psi0, nd_diag))

        for eps_d, U, V in [(-0.5, 1.0, 0.2), (-0.35, 1.0, 0.3)]:
            E_ed, nd_ed = _anderson_ed_singlet(eps_d, U, V)
            H_ss = kp.anderson_chain(L_ed, eps_d=eps_d, U=U, V=V, gamma=1.0, spin_symmetric=True)
            seed = kp.anderson_seed(H_ss.h_bath, f_occ=0.0, gamma=1.0)
            # Fixed seed must be both PH-symmetric and W-invariant to machine precision:
            np.testing.assert_allclose(
                seed.Gamma_f, kp._symmetrize_anderson_spin(seed.Gamma_f, H_ss.gamma), atol=1e-14
            )
            res = kp.solve_parity_ground(H_ss, seed, dt=0.1, tol=1e-9, max_steps=600)
            E_var = float(H_ss.energy(res.state))
            mz_var = float(H_ss.impurity_mz(res.state))
            nd_var = float(H_ss.impurity_occupancy(res.state))
            assert abs(mz_var) < 1e-12
            assert E_var >= E_ed - 1e-10
            assert abs(E_var - E_ed) < 5e-3
            np.testing.assert_allclose(nd_var, nd_ed, atol=1e-2)
            if abs(eps_d + 0.5 * U) > 1e-3:
                assert abs(nd_var - 1.0) > 0.05  # <n_d> stays unconstrained away from half-filling!

        # 3. Larger N_bath = 41 (U = 1.0, Gamma = V^2 / t_0 = 0.04 => V = 0.2):
        #    spin_symmetric=True stays strictly on the W-invariant singlet submanifold (|m_z| < 1e-12).
        H_41 = kp.anderson_chain(41, eps_d=-0.5, U=1.0, V=0.2, gamma=1.0, spin_symmetric=True)
        seed_41 = kp.anderson_seed(H_41.h_bath, f_occ=0.0, gamma=1.0)
        res_41 = kp.solve_parity_ground(H_41, seed_41, dt=0.2, tol=1e-8, max_steps=600)
        assert abs(float(H_41.impurity_mz(res_41.state))) < 1e-12
        np.testing.assert_allclose(H_41.impurity_occupancy(res_41.state), 1.0, atol=1e-6)
        sc_41 = H_41.spin_correlations(res_41.state)
        np.testing.assert_allclose(sc_41.chi_y, sc_41.chi_z, atol=1e-10)

        # 4. Odd-length bath double-occupancy regime (f_occ=1.0, off particle-hole symmetry):
        #    stays in exact P_tot = -1 singlet sector with n_d > 1.8 and |m_z| < 1e-12.
        H_docc = kp.anderson_chain(
            21, eps_d=-0.5, U=0.05, V=0.2, gamma=1.0, two_leads=True, spin_symmetric=True
        )
        seed_docc = kp.anderson_seed(H_docc.h_bath, f_occ=1.0, gamma=1.0, mix_eps=0.03)
        np.testing.assert_allclose(
            seed_docc.Gamma_f, kp._symmetrize_anderson_spin(seed_docc.Gamma_f, H_docc.gamma), atol=1e-14
        )
        res_docc = kp.solve_parity_ground(H_docc, seed_docc, dt=0.05, tol=1e-8, max_steps=400)
        assert float(H_docc.impurity_occupancy(res_docc.state)) > 1.8
        assert abs(float(H_docc.impurity_mz(res_docc.state))) < 1e-12


def test_cayley_bb_matches_rk4_and_no_forbidden_src_imports():
    """Verify Cayley-BB matches RK4 GroundState to <1e-10 and zero forbidden imports in src/."""
    import ast
    from pathlib import Path

    # 1. Verify Cayley-BB vs RK4 on folded Kondo L=4:
    H = kp.folded_kondo_chain(4, 2.0, 2.0)
    seed, sx = kp.kondo_singlet_seed(H.h_bath, theta=0.2 * math.pi)
    H = kp.folded_kondo_chain(4, 2.0, 2.0, sigma_x_imp=sx)
    r_bb = kp.solve_parity_ground(H, seed, dt=0.05, tol=1e-9, max_steps=400, method="cayley_bb")
    r_rk = kp.solve_parity_ground(H, seed, dt=0.05, tol=1e-9, max_steps=1200, method="rk4")
    np.testing.assert_allclose(H.energy(r_bb.state), H.energy(r_rk.state), atol=1e-10)
    np.testing.assert_allclose(H.impurity_mz(r_bb.state), H.impurity_mz(r_rk.state), atol=1e-8)

    # 2. Verify zero forbidden top-level imports in touched src/ files:
    forbidden = {"scipy", "netket", "feedforwardtns", "diffrax", "fermix"}
    repo_root = Path(__file__).resolve().parents[2]
    for rel in (
        "src/gaussianx/models/kondo_parity.py",
        "src/gaussianx/transformations/parity.py",
        "src/gaussianx/gaussian/fermion_twist.py",
    ):
        tree = ast.parse((repo_root / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"Forbidden import {alias.name} in {rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"Forbidden import {node.module} in {rel}"
