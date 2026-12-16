"""Golden Tests #13–16: Impurity/SC parity decoupling, 1+1D LGT, NGSED ExactKet & Bose-polaron vacuum."""

import math
import numpy as np
import jax
import jax.numpy as jnp

from flowngs.gaussian import boson_twist, bosons, fermions, wick
from flowngs.observable import tangent
from flowngs.operator.schwinger import Schwinger1D, _dense_fermion_ops, _expm_herm, su2_two_charge_dense_check
from flowngs.transformations.displacement import WeylLangFirsov
from flowngs.transformations.gauge_1d import obc_electric_kernel
from flowngs.transformations.parity import (
    AndersonParity,
    BosonParityDecoupling,
    SpinParityDecoupling,
    TwoSpinParityDecoupling,
    combine_sector_free_energies,
)
from flowngs.vqs import BosonGaussian, ExactKet, FermionGaussian, SpinSectorSpace
from flowngs.vqs.exact_sector import ngsed_effective_matvec, truncated_boson_012_hamiltonian


def _build_ed_fermion_gaussian(Omega_f: np.ndarray, c, cd, *, pure_ground: bool, excite_qp: bool = False):
    n = len(c)
    dim = 1 << n
    C_ops = c + cd
    K = np.zeros((dim, dim), dtype=np.complex128)
    for a in range(2 * n):
        for b in range(2 * n):
            if Omega_f[a, b] != 0:
                K += 0.5 * Omega_f[a, b] * (C_ops[a].conj().T @ C_ops[b])
    evals, evecs = np.linalg.eigh(0.5 * (K + K.conj().T))
    if not pure_ground:
        w = np.exp(-(evals - evals[0]))
        w /= np.sum(w)
        rho = (evecs * w) @ evecs.conj().T
    else:
        psi = evecs[:, 1 if excite_qp else 0]
        rho = np.outer(psi, psi.conj())
    Gamma_f = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    for a in range(2 * n):
        for b in range(2 * n):
            Gamma_f[a, b] = np.trace(rho @ C_ops[a] @ C_ops[b].conj().T)
    return rho, Gamma_f


def test_fermionic_parity_decoupling_sc_and_singular_yosida_ad():
    """Golden Test #13: 1801 & 2501 global SC parity, two-sector -T logsumexp & singular Yosida grad."""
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
    n_dn = [cd_dn[j] @ c_dn[j] for j in range(L)]
    n_up = [cd_up[j] @ c_up[j] for j in range(L)]
    N_dn = sum(n_dn)
    N_up = sum(n_up)

    h_bath = np.array([[-0.4, -1.0, 0.15], [-1.0, 0.1, -0.85], [0.15, -0.85, 0.35]], dtype=np.complex128)
    U_attr = 1.65
    Delta_sc = 0.55
    J_vec = (1.3, 0.9, 1.5)
    h_z = 0.42
    weights = np.array([[1.0, 0.25, 0.0], [0.25, 0.2, 0.0], [0.0, 0.0, 0.0]])

    H_bath = np.zeros((dim_b, dim_b), dtype=np.complex128)
    for j in range(L):
        for l in range(L):
            H_bath += h_bath[j, l] * (cd_dn[j] @ c_dn[l] + cd_up[j] @ c_up[l])
        H_bath -= U_attr * (n_up[j] @ n_dn[j])
    H_pair = sum(Delta_sc * (cd_up[j] @ cd_dn[j] + c_dn[j] @ c_up[j]) for j in range(L))

    Sx_b = sum(0.5 * J_vec[0] * weights[j, l] * (cd_up[j] @ c_dn[l] + cd_dn[j] @ c_up[l]) for j in range(L) for l in range(L) if weights[j, l] != 0)
    Sy_b = sum(0.5 * J_vec[1] * weights[j, l] * (-1j * cd_up[j] @ c_dn[l] + 1j * cd_dn[j] @ c_up[l]) for j in range(L) for l in range(L) if weights[j, l] != 0)
    Sz_b = sum(0.5 * J_vec[2] * weights[j, l] * (cd_up[j] @ c_up[l] - cd_dn[j] @ c_dn[l]) for j in range(L) for l in range(L) if weights[j, l] != 0)

    # 1. Exact two-sector free energy combine_sector_free_energies vs full 128-dim Kondo+SC ED!
    H_full_sc = (
        np.kron(I2, H_bath + H_pair)
        + 0.5 * np.kron(SX, Sx_b)
        + 0.5 * np.kron(SY, Sy_b)
        + 0.5 * np.kron(SZ, Sz_b)
        - 0.5 * h_z * np.kron(SZ, I_b)
    )
    P_sc = 0.5 * (1 + 1j) * _expm_herm(N_up - N_dn, 0.5j * np.pi) + 0.5 * (1 - 1j) * _expm_herm(N_up - N_dn, -0.5j * np.pi)
    H_plus_sc = (H_bath + H_pair) + 0.5 * Sx_b + P_sc @ (-0.5j * Sy_b + 0.5 * Sz_b - 0.5 * h_z * I_b)
    H_minus_sc = (H_bath + H_pair) - 0.5 * Sx_b + P_sc @ (-0.5j * Sy_b - 0.5 * Sz_b + 0.5 * h_z * I_b)

    T_val = 0.6
    eigs_full = np.linalg.eigvalsh(H_full_sc)
    F_full_ed = -T_val * np.log(np.sum(np.exp(-eigs_full / T_val)))
    F_p = -T_val * np.log(np.sum(np.exp(-np.linalg.eigvalsh(H_plus_sc) / T_val)))
    F_m = -T_val * np.log(np.sum(np.exp(-np.linalg.eigvalsh(H_minus_sc) / T_val)))
    F_comb = combine_sector_free_energies(jnp.array([F_p, F_m]), T_val)
    np.testing.assert_allclose(F_comb, F_full_ed, rtol=1e-12, atol=1e-12)

    # 2. Verify SpinParityDecoupling.kondo_energy for BOTH modes ("spin_up" 1801 & "global_sc" 2501)
    #    across pure even, pure odd, AND thermal mixed paired Gaussian states!
    rng = np.random.default_rng(13)
    A = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    B = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    H_sp = 0.5 * (A + A.conj().T)
    D_sp = 0.5 * (B - B.T)
    Omega_f = np.block([[H_sp, D_sp], [D_sp.conj().T, -H_sp.T]])

    P_18 = _expm_herm(N_up, 1j * np.pi)
    H_plus_18 = H_bath + 0.5 * Sx_b + P_18 @ (-0.5j * Sy_b + 0.5 * Sz_b - 0.5 * h_z * I_b)

    for label, pure_flag, exc_flag in [("pure_even", True, False), ("pure_odd", True, True), ("thermal", False, False)]:
        rho, Gf = _build_ed_fermion_gaussian(Omega_f, c, cd, pure_ground=pure_flag, excite_qp=exc_flag)
        Gf_j = jnp.asarray(Gf)
        # 1801 spin_up (Delta_sc = 0)
        u18 = SpinParityDecoupling(sector_sign=1.0, mode="spin_up")
        e18 = u18.kondo_energy(Gf_j, jnp.asarray(h_bath), U_attr=U_attr, J_vec=J_vec, kondo_weights=jnp.asarray(weights), h_z=h_z, Delta_sc=0.0)
        np.testing.assert_allclose(e18, np.trace(rho @ H_plus_18).real, rtol=1e-12, atol=1e-12, err_msg=f"1801 {label}")
        # 2501 global_sc (Delta_sc != 0)
        u25 = SpinParityDecoupling(sector_sign=1.0, mode="global_sc")
        e25 = u25.kondo_energy(Gf_j, jnp.asarray(h_bath), U_attr=U_attr, J_vec=J_vec, kondo_weights=jnp.asarray(weights), h_z=h_z, Delta_sc=Delta_sc)
        np.testing.assert_allclose(e25, np.trace(rho @ H_plus_sc).real, rtol=1e-12, atol=1e-12, err_msg=f"2501 {label}")

    # 3. Exact singular Yosida singlet state where <P_z>_G == 0 identically:
    #    verify BOTH energy AND jax.grad wrt Gamma_f are finite and match finite difference!
    vac = np.zeros(dim_b, dtype=np.complex128)
    vac[0] = 1.0
    psi_yos = ((cd[0] - cd[L]) / math.sqrt(2.0)) @ cd[1] @ cd[L + 1] @ vac
    psi_yos /= np.linalg.norm(psi_yos)
    rho_yos = np.outer(psi_yos, psi_yos.conj())
    C_ops = c + cd
    G_yos = np.array([[np.trace(rho_yos @ C_ops[a] @ C_ops[b].conj().T) for b in range(2 * n_modes)] for a in range(2 * n_modes)])
    u18 = SpinParityDecoupling(sector_sign=1.0, mode="spin_up")
    p_yos, _ = u18.parity_moments(jnp.asarray(G_yos))
    assert float(jnp.abs(p_yos)) < 1e-14, f"Expected exact singular <P_z> == 0, got {p_yos}"

    def loss_yos(Gf_real, Gf_imag):
        return u18.kondo_energy(
            Gf_real + 1j * Gf_imag,
            jnp.asarray(h_bath),
            U_attr=U_attr,
            J_vec=J_vec,
            kondo_weights=jnp.asarray(weights),
            h_z=h_z,
        )

    e_yos = loss_yos(jnp.asarray(G_yos.real), jnp.asarray(G_yos.imag))
    np.testing.assert_allclose(e_yos, np.trace(rho_yos @ H_plus_18).real, rtol=1e-12, atol=1e-12)
    g_re, g_im = jax.grad(loss_yos, argnums=(0, 1))(jnp.asarray(G_yos.real), jnp.asarray(G_yos.imag))
    assert jnp.all(jnp.isfinite(g_re)) and jnp.all(jnp.isfinite(g_im))
    # Directional finite-difference check of jax.grad right at the singular point <P_z> == 0!
    d_re = rng.normal(size=G_yos.shape)
    d_re = 0.5 * (d_re + d_re.T)
    d_im = rng.normal(size=G_yos.shape)
    d_im = 0.5 * (d_im - d_im.T)
    eps_fd = 1e-6
    fd = (
        loss_yos(jnp.asarray(G_yos.real + eps_fd * d_re), jnp.asarray(G_yos.imag + eps_fd * d_im))
        - loss_yos(jnp.asarray(G_yos.real - eps_fd * d_re), jnp.asarray(G_yos.imag - eps_fd * d_im))
    ) / (2.0 * eps_fd)
    ad = jnp.sum(g_re * d_re) + jnp.sum(g_im * d_im)
    np.testing.assert_allclose(ad, fd, rtol=1e-7, atol=1e-8)


def test_bosonic_partial_parity_and_anderson_smooth_jvp():
    """Golden Test #14: Bosonic partial-mode parity (squeezed+thermal) & Anderson U_A jvp at theta_f=0."""
    # 1. Bosonic partial-mode parity (1905.09615) on 2 modes: BOTH strongly squeezed pure (Gamma_SS !>= I!)
    #    AND displaced squeezed thermal state vs truncated Fock-space ED!
    nb = 2
    n_cut = 28
    a1 = np.diag(np.sqrt(np.arange(1, n_cut, dtype=np.complex128)), 1)
    I_c = np.eye(n_cut, dtype=np.complex128)
    b = [np.kron(a1, I_c), np.kron(I_c, a1)]
    bd = [op.conj().T for op in b]
    R_ops = [b[k] + bd[k] for k in range(nb)] + [1j * (bd[k] - b[k]) for k in range(nb)]
    P_ed = _expm_herm(bd[0] @ b[0], 1j * np.pi)

    # (a) Thermal displaced + two-mode-squeezed state
    Omega_b = np.array([[3.2, 0.45, 0.25, -0.20], [0.45, 2.9, -0.15, 0.30], [0.25, -0.15, 3.0, 0.35], [-0.20, 0.30, 0.35, 3.3]])
    Delta_t = np.array([0.35, -0.25, -0.2, 0.3])
    R_sh = [R_ops[i] - Delta_t[i] * np.eye(n_cut * n_cut) for i in range(2 * nb)]
    K_b = sum(0.25 * Omega_b[i, j] * (R_sh[i] @ R_sh[j]) for i in range(2 * nb) for j in range(2 * nb))
    ev, V = np.linalg.eigh(0.5 * (K_b + K_b.conj().T))
    w = np.exp(-(ev - ev[0]))
    w /= np.sum(w)
    rho_th = (V * w) @ V.conj().T

    # (b) Pure strongly squeezed state where Gamma_{b, SS} has eigenvalue < 1 (NOT >= I, only > 0!)
    vac = np.zeros(n_cut * n_cut, dtype=np.complex128)
    vac[0] = 1.0
    r_sq = 0.35
    G_sq = 0.5 * r_sq * (bd[0] @ bd[0] - b[0] @ b[0]) + 0.12 * (bd[0] @ bd[1] - b[0] @ b[1])
    G_disp = 0.22 * (bd[0] - b[0]) - 0.18 * (bd[1] - b[1])
    w_sq, V_sq = np.linalg.eigh(1j * G_sq)
    U_sq = (V_sq * np.exp(-1j * w_sq)) @ V_sq.conj().T
    w_d, V_d = np.linalg.eigh(1j * G_disp)
    U_d = (V_d * np.exp(-1j * w_d)) @ V_d.conj().T
    psi_sq = U_d @ U_sq @ vac
    psi_sq /= np.linalg.norm(psi_sq)
    rho_sq = np.outer(psi_sq, psi_sq.conj())

    u_bp = BosonParityDecoupling(subset=(0,), sector_sign=1.0)
    for label, rho in [("thermal", rho_th), ("squeezed_pure", rho_sq)]:
        Delta_R = np.array([np.trace(rho @ R_ops[i]).real for i in range(2 * nb)])
        Gamma_b = np.zeros((2 * nb, 2 * nb))
        for i in range(2 * nb):
            for j in range(2 * nb):
                dRi = R_ops[i] - Delta_R[i] * np.eye(n_cut * n_cut)
                dRj = R_ops[j] - Delta_R[j] * np.eye(n_cut * n_cut)
                Gamma_b[i, j] = 0.5 * np.trace(rho @ (dRi @ dRj + dRj @ dRi)).real
        if label == "squeezed_pure":
            # Confirm Gamma_{b, SS} has eigenvalue strictly < 1 (testing Γ_{b,SS} ≻ 0 without Γ_{b,SS} ⪰ I!)
            G_SS = Gamma_b[np.ix_([0, 2], [0, 2])]
            assert float(np.min(np.linalg.eigvalsh(G_SS))) < 0.7
        p_ed = np.trace(rho @ P_ed).real
        Om_ed = np.array([[np.trace(rho @ P_ed @ bd[i] @ b[j]) for j in range(nb)] for i in range(nb)])
        p_an, Om_an = u_bp.parity_moments(jnp.asarray(Delta_R), jnp.asarray(Gamma_b))
        np.testing.assert_allclose(p_an, p_ed, rtol=1e-10, atol=1e-10, err_msg=label)
        np.testing.assert_allclose(Om_an, Om_ed, rtol=1e-10, atol=1e-10, err_msg=label)
        # Cross-check against general Bargmann boson_twisted_expect at beta = (pi, 0)!
        p_tw = boson_twist.boson_twisted_expect(jnp.asarray(Delta_R), jnp.asarray(Gamma_b), jnp.array([jnp.pi, 0.0]))
        np.testing.assert_allclose(p_tw, p_an, rtol=1e-12, atol=1e-12, err_msg=label)

    # 2. Anderson U_A (1904.00932): exact operator decoupling & SMOOTH jax.jvp at theta_f = 0 (NO sqrt(sin) NaN!)
    n_modes = 6
    c, cd = _dense_fermion_ops(n_modes)
    rng = np.random.default_rng(14)
    A = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    B = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    Omega_f = np.block([[0.5 * (A + A.conj().T), 0.5 * (B - B.T)], [0.5 * (B - B.T).conj().T, -0.5 * (A + A.conj().T).T]])
    rho_a, Gf_a = _build_ed_fermion_gaussian(Omega_f, c, cd, pure_ground=False)
    bath_up = (2, 3)

    def eval_at_theta(theta_val):
        u_a = AndersonParity(theta_f=theta_val, sector_sign=1.0)
        return u_a.bath_parity_moments(jnp.asarray(Gf_a), bath_up)

    # Forward-mode JVP right at theta_f = 0.0 (would NaN under sqrt(sin(theta_f))!)
    (p0, G0), (dp0, dG0) = jax.jvp(eval_at_theta, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    assert jnp.isfinite(dp0) and jnp.all(jnp.isfinite(dG0))
    # Exact derivatives at theta = 0: d/dtheta <e^{i theta N_up_bath}> = i <N_up_bath>,
    # and d/dtheta <e^{i theta N_up_bath} C C†> = i <N_up_bath C C†>!
    N_up_b = cd[2] @ c[2] + cd[3] @ c[3]
    C_ops = c + cd
    dp0_ed = 1j * np.trace(rho_a @ N_up_b)
    dG0_ed = 1j * np.array([[np.trace(rho_a @ N_up_b @ C_ops[i] @ C_ops[j].conj().T) for j in range(2 * n_modes)] for i in range(2 * n_modes)])
    np.testing.assert_allclose(p0, 1.0, atol=1e-13)
    np.testing.assert_allclose(dp0, dp0_ed, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dG0, dG0_ed, rtol=1e-12, atol=1e-12)


def test_1d_schwinger_u1_flux_and_su2_two_charge_lgt():
    """Golden Test #15: 1+1D U(1) Schwinger OBC flux E_0 & neutral K_sym + SU(2) static self-energies & i^N."""
    N = 4
    eps, mass, g_val = 1.0, 0.65, 1.25
    E0 = 0.7
    q_ext = jnp.array([0.0, 1.0, 0.0, -1.0])

    # 1. Exact explicit gauge-link + matter Kogut–Susskind check WITH nonzero boundary flux E_0 = 0.7!
    c, cd = _dense_fermion_ops(N)
    n_ops = [cd[j] @ c[j] for j in range(N)]
    dim_m = 1 << N
    I_m = np.eye(dim_m, dtype=np.complex128)
    Q_ops = [n_ops[j] + (float(q_ext[j]) - 0.5 * (1 - (-1) ** (j + 1))) * I_m for j in range(N)]

    # Physical states in neutral total-charge sector ∑ Q_j = 0:
    phys_states = []
    phys_links = []
    for s in range(dim_m):
        qs = [((s >> j) & 1) - 0.5 * (1 - (-1) ** (j + 1)) + float(q_ext[j]) for j in range(N)]
        if abs(sum(qs)) < 1e-12:
            phys_states.append(s)
            phys_links.append(E0 + np.cumsum(qs[:-1]))
    n_phys = len(phys_states)
    sub = np.ix_(phys_states, phys_states)

    # Explicit KS matrix on physical subspace with E_l = E0 + sum_{j<=l} Q_j:
    H_ks = np.zeros((n_phys, n_phys), dtype=np.complex128)
    for col, (s, ls) in enumerate(zip(phys_states, phys_links)):
        H_ks[col, col] += sum(mass * ((-1) ** (j + 1)) * ((s >> j) & 1) for j in range(N))
        H_ks[col, col] += 0.5 * (g_val**2) * float(np.sum(ls * ls))
        for j in range(N - 1):
            for op in (cd[j] @ c[j + 1], cd[j + 1] @ c[j]):
                for row, s_new in enumerate(phys_states):
                    if op[s_new, s] != 0:
                        H_ks[row, col] += eps * op[s_new, s]

    H_obc_op = Schwinger1D(N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val), E0=jnp.asarray(E0), q_ext=q_ext, kernel="obc")
    H_obc_mat = H_obc_op.to_dense_matrix()
    np.testing.assert_allclose(H_obc_mat[sub], H_ks, atol=1e-12)

    # Real-time electric flux <E_l(t)> match vs explicit gauge-link ED!
    psi0 = np.zeros(n_phys, dtype=np.complex128)
    psi0[phys_states.index(0b0101)] = 1.0
    psi_t_ks = _expm_herm(H_ks, -1j * 1.2) @ psi0
    psi_t_obc = _expm_herm(H_obc_mat[sub], -1j * 1.2) @ psi0
    for link in range(N - 1):
        E_ks = np.array([ls[link] for ls in phys_links])
        E_elim = (E0 * I_m + sum(Q_ops[j] for j in range(link + 1)))[sub]
        np.testing.assert_allclose(
            np.vdot(psi_t_ks, E_ks * psi_t_ks).real,
            np.vdot(psi_t_obc, E_elim @ psi_t_obc).real,
            atol=1e-12,
        )

    # 2. PSD K_sym vs indefinite bare V_coul, AND exact FermionGaussian Wick energy vs dense Fock trace!
    H_sym_op = Schwinger1D(N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val), E0=jnp.asarray(0.0), kernel="neutral_sym")
    H_coul_op = Schwinger1D(N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val), E0=jnp.asarray(0.0), kernel="bare_coulomb")
    assert float(jnp.min(jnp.linalg.eigvalsh(H_sym_op.electric_kernel()))) >= -1e-14
    assert float(jnp.min(jnp.linalg.eigvalsh(H_coul_op.electric_kernel()))) < -0.5

    rng = np.random.default_rng(15)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    B = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Omega_f = np.block([[0.5 * (A + A.conj().T), 0.5 * (B - B.T)], [0.5 * (B - B.T).conj().T, -0.5 * (A + A.conj().T).T]])
    rho_g, Gf_g = _build_ed_fermion_gaussian(Omega_f, c, cd, pure_ground=False)
    st_f = FermionGaussian(jnp.asarray(Gf_g))
    # Paired thermal Gaussian has <Q_tot^2> > 0, so obc and neutral_sym genuinely differ while BOTH match dense trace!
    e_obc_g = H_obc_op.energy(st_f)
    e_sym_g = H_sym_op.energy(st_f)
    np.testing.assert_allclose(e_obc_g, np.trace(rho_g @ H_obc_mat).real, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e_sym_g, np.trace(rho_g @ H_sym_op.to_dense_matrix()).real, rtol=1e-12, atol=1e-12)
    flux_g = H_obc_op.electric_flux(st_f)
    for link in range(N - 1):
        E_op_full = E0 * I_m + sum(Q_ops[j] for j in range(link + 1))
        np.testing.assert_allclose(flux_g[link], np.trace(rho_g @ E_op_full).real, atol=1e-12)

    # 3. 1+1D SU(2) LGT 2-static-charge decoupling with NONZERO diagonal K_ii (OBC kernel!) -> static self-energies!
    K_su2 = np.asarray(obc_electric_kernel(2)) + np.array([[0.3, 0.0], [0.0, 0.4]])  # K_00=1.3, K_11=0.4 nonzero!
    su2_res = su2_two_charge_dense_check(2, K_su2, eps=1.0, mass=0.7, g=1.15, n1=0, n2=1)
    expected_se = (3.0 / 8.0) * (1.15**2) * (K_su2[0, 0] + K_su2[1, 1])
    np.testing.assert_allclose(su2_res["self_energy"], expected_se, atol=1e-14)
    np.testing.assert_allclose(su2_res["H_transformed_even"], su2_res["H_decoupled_even"], atol=1e-12)
    # Check allowed singlet sector labels (-i^N, -1):
    u_su2 = TwoSpinParityDecoupling()
    assert u_su2.allowed_singlet_labels(2) == (1.0, -1.0)
    assert u_su2.allowed_singlet_labels(4) == (-1.0, -1.0)


def test_ngsed_exact_ket_moving_bond_phase_and_bose_polaron_vacuum():
    """Golden Test #16: ExactKet Lanczos/Krylov, Weyl moving-phonon bond phase (C C†=I/2) & Bose-polaron vacuum."""
    rng = np.random.default_rng(16)

    # 1. NGSED spin-factorized ExactKet (N=4, 2 dn, 2 up, D=36) with Cartesian WeylLangFirsov (nonzero W_x & W_p):
    #    verify matvec, two-pass Lanczos GS, and two-pass Krylov expm RT against dense 36 x 36 ED!
    N_sites = 4
    space = SpinSectorSpace.create(N_sites, 2, 2)
    assert space.shape == (6, 6) and space.dim == 36

    t_bare = jnp.array(
        [
            [0.1, -1.0, 0.0, -0.4],
            [-1.0, -0.2, -1.0, 0.0],
            [0.0, -1.0, 0.15, -1.0],
            [-0.4, 0.0, -1.0, -0.05],
        ],
        dtype=jnp.complex128,
    )
    W_x = jnp.asarray(rng.normal(scale=0.35, size=(N_sites, N_sites)))
    W_p = jnp.asarray(rng.normal(scale=0.35, size=(N_sites, N_sites)))
    weyl = WeylLangFirsov(W_x, W_p)
    Delta_R = jnp.asarray(rng.normal(scale=0.4, size=2 * N_sites))
    Gamma_b = jnp.eye(2 * N_sites, dtype=jnp.float64)
    K_x = 2.0 * jnp.eye(N_sites)
    K_p = 2.0 * jnp.eye(N_sites)
    B_x = 0.8 * jnp.eye(N_sites)
    matvec = ngsed_effective_matvec(space, Delta_R, Gamma_b, weyl, t_bare, K_x, K_p, B_x, U=1.5)

    # Materialize dense 36x36 matrix by probing basis vectors and check Hermiticity + Lanczos + Krylov!
    H_dense = np.zeros((36, 36), dtype=np.complex128)
    for col in range(36):
        e = jnp.zeros((6, 6), dtype=jnp.complex128).at[col // 6, col % 6].set(1.0)
        H_dense[:, col] = np.asarray(matvec(e)).ravel()
    np.testing.assert_allclose(H_dense, H_dense.conj().T, atol=1e-13)

    psi0_arr = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    ket0 = ExactKet(jnp.asarray(psi0_arr), space).retract()
    # Two-pass Lanczos ground state (2 short cycles of m=25 reaches machine precision in O(D) RAM!):
    _, ket_gs = ket0.ground_state(matvec, m=25)
    e_lanc, ket_gs = ket_gs.ground_state(matvec, m=25)
    evals_ed, evecs_ed = np.linalg.eigh(H_dense)
    np.testing.assert_allclose(e_lanc, evals_ed[0], rtol=1e-12, atol=1e-12)
    overlap_gs = abs(np.vdot(evecs_ed[:, 0], np.asarray(ket_gs.psi).ravel()))
    np.testing.assert_allclose(overlap_gs, 1.0, atol=1e-11)

    dt = 0.75
    ket_t = ket0.krylov_step(matvec, dt, m=22)
    psi_t_ed = _expm_herm(H_dense, -1j * dt) @ np.asarray(ket0.psi).ravel()
    np.testing.assert_allclose(np.asarray(ket_t.psi).ravel(), psi_t_ed, rtol=1e-11, atol=1e-11)

    # Smoothness of WeylLangFirsov at W_x = W_p = 0 under jax.grad:
    def smooth_fn(wx, wp):
        w0 = WeylLangFirsov(wx, wp)
        return jnp.sum(jnp.real(w0.hopping_dressing(Delta_R, Gamma_b)))

    gwx, gwp = jax.grad(smooth_fn, argnums=(0, 1))(jnp.zeros_like(W_x), jnp.zeros_like(W_p))
    assert jnp.all(jnp.isfinite(gwx)) and jnp.all(jnp.isfinite(gwp))

    # 2. Exact moving-phonon closed-orbit bond phase (library_architecture.md §5):
    #    2-site bond, 1 dn + 1 up electron, H = ω b† b + g(b + b†) D, D = (n_L - n_R)/2, α = g/ω = 1/2.
    #    Starting from bonding determinant |psi_e(0)> = 0.5 [[1,1],[1,1]] and phonon vacuum |0>:
    #    At t = 2π/ω, phonon returns to vacuum AND moving Weyl gauge connection leaves EXACT C = 0.5[[i,1],[1,i]], C C† = I/2!
    bond_space = SpinSectorSpace.create(2, 1, 1)
    omega_ph = 2.0
    g_ph = 1.0  # alpha = g / omega = 0.5
    alpha = g_ph / omega_ph
    T_orb = 2.0 * math.pi / omega_ph
    # D = (n_L - n_R)/2 = [+0.5, -0.5] · n, so x B_x n = g x D -> B_x = [[+0.5 g, -0.5 g]]!
    # Phonon H_b = (omega/4)(x^2 + p^2) -> K_x = K_p = [[omega]] (ignoring zero-point constant -omega/2).
    K_b1 = jnp.array([[omega_ph]])
    B_x1 = jnp.array([[0.5 * g_ph, -0.5 * g_ph]])
    t_zero = jnp.zeros((2, 2), dtype=jnp.complex128)
    Delta_vac = jnp.zeros((2,), dtype=jnp.float64)
    Gamma_vac = jnp.eye(2, dtype=jnp.float64)

    # Exact moving-frame orbit keeping phonon reference in vacuum:
    # w_x(t) = alpha (1 - cos(w t)), w_p(t) = alpha sin(w t), multiplied by [0.5, -0.5] for D!
    d_vec = jnp.array([[0.5, -0.5]])
    n_steps = 80
    dt_orb = T_orb / n_steps
    psi_bond = jnp.full((2, 2), 0.5, dtype=jnp.complex128)
    ket_bond = ExactKet(psi_bond, bond_space)
    for step_idx in range(n_steps):
        t_mid = (step_idx + 0.5) * dt_orb
        wx_t = alpha * (1.0 - math.cos(omega_ph * t_mid)) * d_vec
        wp_t = alpha * math.sin(omega_ph * t_mid) * d_vec
        dwx_t = alpha * omega_ph * math.sin(omega_ph * t_mid) * d_vec
        dwp_t = alpha * omega_ph * math.cos(omega_ph * t_mid) * d_vec
        mv_t = ngsed_effective_matvec(
            bond_space, Delta_vac, Gamma_vac, WeylLangFirsov(wx_t, wp_t), t_zero, K_b1, K_b1, B_x1,
            dW_x=dwx_t, dW_p=dwp_t,
        )
        ket_bond = ket_bond.krylov_step(mv_t, dt_orb, m=4)

    # Remove scalar zero-point phase exp(-i * 0.5 * omega * T_orb) from K_x/K_p without -omega/2 subtraction:
    C_final = np.asarray(ket_bond.psi) * np.exp(1j * 0.5 * omega_ph * T_orb)
    # Match global phase to C[0, 1] = +0.5:
    C_final = C_final * (0.5 / C_final[0, 1])
    C_exact = 0.5 * np.array([[1j, 1.0], [1.0, 1j]], dtype=np.complex128)
    np.testing.assert_allclose(C_final, C_exact, atol=1e-10)
    np.testing.assert_allclose(C_final @ C_final.conj().T, 0.5 * np.eye(2), atol=1e-10)

    # Independent check against coupled electron-phonon Fock ED (4 electronic states x 18 boson Fock levels)!
    n_fock = 18
    b_op = np.diag(np.sqrt(np.arange(1, n_fock, dtype=np.complex128)), 1)
    bd_op = b_op.conj().T
    D_diag = np.diag([1.0, 0.0, 0.0, -1.0])  # LL, LR, RL, RR
    H_ep = omega_ph * np.kron(np.eye(4), bd_op @ b_op) + g_ph * np.kron(D_diag, b_op + bd_op)
    psi_ep0 = np.kron(np.full(4, 0.5, dtype=np.complex128), np.eye(n_fock, dtype=np.complex128)[0])
    psi_ep_T = _expm_herm(H_ep, -1j * T_orb) @ psi_ep0
    psi_ep_mat = psi_ep_T.reshape(4, n_fock)
    # Phonon must return to vacuum (norm in n=0 is 1!):
    np.testing.assert_allclose(np.linalg.norm(psi_ep_mat[:, 0]), 1.0, atol=1e-10)
    C_ed = psi_ep_mat[:, 0].reshape(2, 2)
    np.testing.assert_allclose(C_ed, C_exact, atol=1e-10)

    # 3. Bose-polaron vacuum exact agreement: T_0 M_Gaussian == H_1 (+) H_2 (2306.09075 / paper_coverage.md)!
    #    3 continuum modes with quartic LLP recoil ½ ∑_{kq} W_{kq} b_k† b_q† b_q b_k at zero condensate density!
    M_modes = 3
    omega_m = jnp.array([1.1, 1.8, 2.7])
    V_1b = jnp.array([[0.2, 0.35, -0.15], [0.35, -0.1, 0.25], [-0.15, 0.25, 0.15]])
    k_vec = jnp.array([-1.0, 0.5, 1.5])
    W_rec = jnp.outer(k_vec, k_vec) / 1.4  # symmetric quartic recoil k·q / m_imp

    class _BosePolaronRecoil:
        sector = "boson"

        def energy(self, state: BosonGaussian):
            dR, Gb = state.Delta_R, state.Gamma_b
            # One-body ∑ (diag(omega) + V)_{kq} b_k† b_q
            H1 = jnp.diag(omega_m) + V_1b
            Z = jnp.zeros((M_modes, M_modes))
            h1 = jnp.block([[H1, Z], [Z, H1]])
            E1 = 0.25 * (dR @ h1 @ dR + jnp.sum(h1 * Gb)) - 0.5 * jnp.trace(H1)
            # Quartic recoil ½ ∑_{kq} W_{kq} <b_k† b_q† b_q b_k> via exact boson_moment (or Gaussian Wick):
            # In Gaussian state: <b_k† b_q† b_q b_k> = n_k n_q + |<b_k† b_q>|² + |<b_k b_q>|² - 2 |a_k|² |a_q|²!
            # Wait: check at vacuum (Delta=0, Gamma=I+dG): n_k = O(dG^2), <b_k† b_q> = O(dG^2), <b_k b_q> = O(dG)!!
            # So |<b_k b_q>|² is quadratic in dG and gives the EXACT 2-boson recoil Hessian!
            dx, dp = dR[:M_modes], dR[M_modes:]
            alpha_v = 0.5 * (dx + 1j * dp)
            Gxx, Gpp = Gb[:M_modes, :M_modes], Gb[M_modes:, M_modes:]
            Gxp, Gpx = Gb[:M_modes, M_modes:], Gb[M_modes:, :M_modes]
            # <b_k† b_q> = 0.25*(Gxx + Gpp + i(Gxp - Gpx)) - 0.5 I + a_k* a_q
            rho_b = 0.25 * (Gxx + Gpp + 1j * (Gxp - Gpx)) - 0.5 * jnp.eye(M_modes) + jnp.outer(jnp.conj(alpha_v), alpha_v)
            # <b_k b_q> = 0.25*(Gxx - Gpp + i(Gxp + Gpx)) + a_k a_q
            kap_b = 0.25 * (Gxx - Gpp + 1j * (Gxp + Gpx)) + jnp.outer(alpha_v, alpha_v)
            n_b = jnp.real(jnp.diagonal(rho_b))
            a2 = alpha_v.real**2 + alpha_v.imag**2
            abs2_rho = rho_b.real**2 + rho_b.imag**2
            abs2_kap = kap_b.real**2 + kap_b.imag**2
            q_kq = jnp.outer(n_b, n_b) + abs2_rho + abs2_kap - 2.0 * jnp.outer(a2, a2)
            E2 = 0.5 * jnp.sum(W_rec * q_kq)
            return jnp.real(E1 + E2)

    H_bp = _BosePolaronRecoil()
    vac_g = BosonGaussian(jnp.zeros(2 * M_modes), jnp.eye(2 * M_modes))
    lin_bp = tangent.linearize(H_bp, vac_g)
    modes_g = lin_bp.modes()

    H_012, _ = truncated_boson_012_hamiltonian(omega_m, V_1b, W_rec)
    eigs_012, evecs_012 = np.linalg.eigh(H_012)
    # H_0 has 1 zero eigenvalue (|0>); H_1 (+) H_2 has M + M(M+1)/2 = 3 + 6 = 9 positive eigenvalues!
    np.testing.assert_allclose(modes_g.frequencies, eigs_012[1:], rtol=1e-12, atol=1e-12)

    # Also verify exact spectral weights for BOTH 1-boson (x_0 = b_0 + b_0†) AND 2-boson (b_0 b_1 + h.c.) probes!
    x_vac, restore_vac = tangent.real_chart(vac_g)
    # 1-boson probe A1 = b_0 + b_0† = x_0:
    g_A1 = jax.grad(lambda x: restore_vac(x).Delta_R[0])(x_vac)
    W_g1 = lin_bp.response_weights(modes_g, lin_bp.basis.T @ g_A1)
    # Exact 012 weights |<n| b_0† |0>|^2 (index 1 in H_012 is b_0†|0>):
    W_ed1 = np.abs(evecs_012[1, 1:]) ** 2
    np.testing.assert_allclose(W_g1, W_ed1, rtol=1e-11, atol=1e-11)

    # 2-boson probe A2 = b_0 b_1 + b_0† b_1† = 0.5 (x_0 x_1 - p_0 p_1):
    def exp_A2(x):
        st = restore_vac(x)
        return 0.5 * (st.Gamma_b[0, 1] - st.Gamma_b[M_modes, M_modes + 1] + st.Delta_R[0] * st.Delta_R[1] - st.Delta_R[M_modes] * st.Delta_R[M_modes + 1])

    g_A2 = jax.grad(exp_A2)(x_vac)
    W_g2 = lin_bp.response_weights(modes_g, lin_bp.basis.T @ g_A2)
    # In basis [(), (0,), (1,), (2,), (0,0), (0,1), ...], (0,1) is at index 1 + 3 + 1 = 5!
    W_ed2 = np.abs(evecs_012[5, 1:]) ** 2
    np.testing.assert_allclose(W_g2, W_ed2, rtol=1e-11, atol=1e-11)
