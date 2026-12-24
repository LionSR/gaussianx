"""Parity decoupling of impurities, 1+1D gauge theories, exact matter kets, and the Bose-polaron vacuum."""

import math
import numpy as np
import jax
import jax.numpy as jnp

from gaussianx import fock
from gaussianx.gaussian import boson_twist
from gaussianx.geometry.krylov import eigsh
from gaussianx.models.kondo_parity import ParityKondoHamiltonian
from gaussianx.observable import tangent
from gaussianx.operator import BosePolaronRecoil, QuadraticFermion
from gaussianx.operator.schwinger import Schwinger1D
from gaussianx.transformations.displacement import WeylLangFirsov
from gaussianx.transformations.parity import (
    BosonParityDecoupling,
)
from gaussianx.vqs import BosonGaussian, ExactKet, FermionGaussian, SpinSectorSpace
from gaussianx.vqs.exact_sector import ngsed_effective_matvec


def _build_ed_fermion_gaussian(Omega_f: np.ndarray, sp: fock.FermionFock, c, cd, *, pure_ground: bool, excite_qp: bool = False):
    n = sp.n_modes
    C_ops = c + cd
    if not pure_ground:
        rho = np.asarray(fock.density_matrix(FermionGaussian.thermal(jnp.asarray(Omega_f)), sp))
    else:
        K = np.asarray(fock.to_dense(QuadraticFermion(jnp.asarray(Omega_f)), sp))
        _, evecs = np.linalg.eigh(0.5 * (K + K.conj().T))
        psi = evecs[:, 1 if excite_qp else 0]
        rho = np.outer(psi, psi.conj())
    Gamma_f = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    for a in range(2 * n):
        for b in range(2 * n):
            Gamma_f[a, b] = np.trace(rho @ C_ops[a] @ C_ops[b].conj().T)
    return rho, Gamma_f


def test_parity_kondo_energy_of_a_superconducting_bath():
    """The energy matches Fock space in the 1801.05825 and 2501.05562 frames, for nonlocal anisotropic couplings.

    Its gradient is regular in the Yosida singlet, where the bath parity averages to zero.
    """
    L = 3
    n_modes = 2 * L
    sp_f = fock.FermionFock(n_modes)
    c, cd = ([np.asarray(x) for x in ops] for ops in sp_f.fermion_ops())
    c_dn, cd_dn, c_up, cd_up = c[:L], cd[:L], c[L:], cd[L:]
    N_dn = sum(cd_dn[j] @ c_dn[j] for j in range(L))
    N_up = sum(cd_up[j] @ c_up[j] for j in range(L))

    h_bath = np.array([[-0.4, -1.0, 0.15], [-1.0, 0.1, -0.85], [0.15, -0.85, 0.35]])
    weights = np.array([[1.0, 0.25, 0.0], [0.25, 0.2, 0.0], [0.0, 0.0, 0.0]])
    U_attr, Delta_sc, h_z = 1.65, 0.55, 0.42
    Jx, Jy, Jz = 1.3, 0.9, 1.5
    pairs = [(j, l) for j in range(L) for l in range(L)]

    H_bath = sum(h_bath[j, l] * (cd_dn[j] @ c_dn[l] + cd_up[j] @ c_up[l]) for j, l in pairs)
    H_bath = H_bath - U_attr * sum(cd_up[j] @ c_up[j] @ cd_dn[j] @ c_dn[j] for j in range(L))
    H_pair = Delta_sc * sum(cd_up[j] @ cd_dn[j] + c_dn[j] @ c_up[j] for j in range(L))
    raising = sum(weights[j, l] * cd_up[j] @ c_dn[l] for j, l in pairs)
    Sx_b = 0.5 * Jx * (raising + raising.conj().T)
    Sy_b = -0.5j * Jy * (raising - raising.conj().T)
    Sz_b = 0.5 * Jz * sum(weights[j, l] * (cd_up[j] @ c_up[l] - cd_dn[j] @ c_dn[l]) for j, l in pairs)

    quarter = np.asarray(fock.expm_herm(N_up - N_dn, 0.5j * np.pi))
    frames = {
        "spin_up": (np.asarray(fock.expm_herm(N_up, 1j * np.pi)), 0.0),
        "global_sc": (0.5 * (1 + 1j) * quarter + 0.5 * (1 - 1j) * quarter.conj().T, 1.0),
    }
    exact = {
        mode: H_bath + pairing * H_pair + 0.5 * Sx_b + P @ (-0.5j * Sy_b + 0.5 * Sz_b - 0.5 * h_z * np.eye(sp_f.dim))
        for mode, (P, pairing) in frames.items()
    }
    J = weights[:2, :2]  # the impurity couples to the first two sites
    models = {
        mode: ParityKondoHamiltonian.create(
            jnp.asarray(h_bath), Jx=Jx * J, Jy=Jy * J, Jz=Jz * J, contacts=(0, 1),
            hz=h_z, U_attr=U_attr, Delta_bcs=pairing * Delta_sc, mode=mode,
        )
        for mode, (_, pairing) in frames.items()
    }

    rng = np.random.default_rng(13)
    A = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    B = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    H_sp, D_sp = 0.5 * (A + A.conj().T), 0.5 * (B - B.T)
    Omega_f = np.block([[H_sp, D_sp], [D_sp.conj().T, -H_sp.T]])
    energies = jax.jit(lambda state: {mode: H.energy(state) for mode, H in models.items()})
    for pure_ground, excite_qp in ((True, False), (True, True), (False, False)):
        rho, Gf = _build_ed_fermion_gaussian(Omega_f, sp_f, c, cd, pure_ground=pure_ground, excite_qp=excite_qp)
        for mode, energy in energies(FermionGaussian(jnp.asarray(Gf))).items():
            np.testing.assert_allclose(energy, np.trace(rho @ exact[mode]).real, rtol=1e-12, atol=1e-12, err_msg=mode)

    # One electron of a singlet on each of sites 0 and 1 gives <P_z> = 0.
    vac = np.zeros(sp_f.dim, dtype=np.complex128)
    vac[0] = 1.0
    psi_yos = ((cd[0] - cd[L]) / math.sqrt(2.0)) @ cd[1] @ cd[L + 1] @ vac
    rho_yos = np.outer(psi_yos, psi_yos.conj())
    C_ops = c + cd
    G_yos = np.array([[np.trace(rho_yos @ a @ b.conj().T) for b in C_ops] for a in C_ops])
    H = models["spin_up"]
    np.testing.assert_allclose(H.unitary.parity_expect(jnp.asarray(G_yos)), 0.0, atol=1e-14)

    @jax.jit
    def loss_yos(Gf_real, Gf_imag):
        return H.energy(FermionGaussian(Gf_real + 1j * Gf_imag))

    e_yos, (g_re, g_im) = jax.jit(jax.value_and_grad(loss_yos, argnums=(0, 1)))(
        jnp.asarray(G_yos.real), jnp.asarray(G_yos.imag)
    )
    np.testing.assert_allclose(e_yos, np.trace(rho_yos @ exact["spin_up"]).real, rtol=1e-12, atol=1e-12)
    d_re = rng.normal(size=G_yos.shape)
    d_re = 0.5 * (d_re + d_re.T)
    d_im = rng.normal(size=G_yos.shape)
    d_im = 0.5 * (d_im - d_im.T)
    step = 1e-6
    up, down = (
        loss_yos(jnp.asarray(G_yos.real + sign * step * d_re), jnp.asarray(G_yos.imag + sign * step * d_im))
        for sign in (1.0, -1.0)
    )
    np.testing.assert_allclose(jnp.sum(g_re * d_re) + jnp.sum(g_im * d_im), (up - down) / (2.0 * step), rtol=1e-7, atol=1e-8)


def test_boson_partial_parity_moments():
    """The parity of one of two modes, and its moments, match Fock space for thermal and squeezed states."""
    nb = 2
    n_cut = 20
    sp_b = fock.BosonFock(nb, n_cut)
    b_j, bd_j = sp_b.boson_ops()
    b, bd = [np.asarray(x) for x in b_j], [np.asarray(x) for x in bd_j]
    x_j, p_j = sp_b.quadrature_ops()
    R_ops = [np.asarray(x) for x in x_j] + [np.asarray(x) for x in p_j]
    P_ed = np.asarray(sp_b.parity_op((0,)))

    # (a) Thermal displaced + two-mode-squeezed state
    Omega_b = np.array([[3.2, 0.45, 0.25, -0.20], [0.45, 2.9, -0.15, 0.30], [0.25, -0.15, 3.0, 0.35], [-0.20, 0.30, 0.35, 3.3]])
    Delta_t = np.array([0.35, -0.25, -0.2, 0.3])
    R_sh = [R_ops[i] - Delta_t[i] * np.eye(n_cut * n_cut) for i in range(2 * nb)]
    K_b = sum(0.25 * Omega_b[i, j] * (R_sh[i] @ R_sh[j]) for i in range(2 * nb) for j in range(2 * nb))
    ev, V = np.linalg.eigh(0.5 * (K_b + K_b.conj().T))
    w = np.exp(-(ev - ev[0]))
    w /= np.sum(w)

    # (b) Pure strongly squeezed state where Gamma_{b, SS} has eigenvalue < 1 (not >= I, only > 0)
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

    u_bp = BosonParityDecoupling(subset=(0,), sector_sign=1.0)
    beta_pi0 = jnp.array([jnp.pi, 0.0])

    @jax.jit
    def _eval_boson_parity(dR, Gb):
        p_an, Om_an = u_bp.parity_moments(dR, Gb)
        p_tw = boson_twist.boson_twisted_expect(dR, Gb, beta_pi0)
        return p_an, Om_an, p_tw

    # Avoid O(D^3) dense matrix products for moments using spectral/pure-state decompositions.
    states_ed = [
        ("thermal", V, w),
        ("squeezed_pure", psi_sq[:, None], np.array([1.0])),
    ]
    for label, vecs, probs in states_ed:
        RV = [op @ vecs for op in R_ops]
        Delta_R = np.array([np.sum(probs * np.sum(vecs.conj() * RV[i], axis=0)).real for i in range(2 * nb)])
        dRV = [RV[i] - Delta_R[i] * vecs for i in range(2 * nb)]
        Gamma_b = np.zeros((2 * nb, 2 * nb))
        for i in range(2 * nb):
            for j in range(i, 2 * nb):
                val = np.sum(probs * np.sum(dRV[i].conj() * dRV[j], axis=0)).real
                Gamma_b[i, j] = Gamma_b[j, i] = val
        if label == "squeezed_pure":
            # Confirm Gamma_{b, SS} has eigenvalue strictly < 1 (testing Γ_{b,SS} ≻ 0 without Γ_{b,SS} ⪰ I)
            G_SS = Gamma_b[np.ix_([0, 2], [0, 2])]
            assert float(np.min(np.linalg.eigvalsh(G_SS))) < 0.7
        PV = P_ed @ vecs
        p_ed = np.sum(probs * np.sum(vecs.conj() * PV, axis=0)).real
        bV = [b[j] @ vecs for j in range(nb)]
        Om_ed = np.array(
            [
                [np.sum(probs * np.sum((b[i] @ (P_ed.conj().T @ vecs)).conj() * bV[j], axis=0)) for j in range(nb)]
                for i in range(nb)
            ]
        )
        p_an, Om_an, p_tw = _eval_boson_parity(jnp.asarray(Delta_R), jnp.asarray(Gamma_b))
        np.testing.assert_allclose(p_an, p_ed, atol=1e-7, err_msg=label)
        np.testing.assert_allclose(Om_an, Om_ed, atol=1e-7, err_msg=label)
        # Cross-check against general Bargmann boson_twisted_expect at beta = (pi, 0)
        np.testing.assert_allclose(p_tw, p_an, rtol=1e-12, atol=1e-12, err_msg=label)


def test_schwinger_energy_and_flux_match_explicit_gauge_links():
    """The Schwinger model matches Kogut-Susskind links with a boundary flux, and dense traces in a paired state."""
    N = 4
    eps, mass, g_val = 1.0, 0.65, 1.25
    E0 = 0.7
    q_ext = jnp.array([0.0, 1.0, 0.0, -1.0])

    # 1. Exact explicit gauge-link + matter Kogut–Susskind check with nonzero boundary flux E_0 = 0.7
    sp_sw = fock.FermionFock(N)
    c_j, cd_j = sp_sw.fermion_ops()
    c, cd = [np.asarray(x) for x in c_j], [np.asarray(x) for x in cd_j]
    occ_sw = np.asarray(sp_sw.occupations)
    n_ops = [cd[j] @ c[j] for j in range(N)]
    dim_m = sp_sw.dim
    I_m = np.eye(dim_m, dtype=np.complex128)
    Q_ops = [n_ops[j] + (float(q_ext[j]) - 0.5 * (1 - (-1) ** (j + 1))) * I_m for j in range(N)]

    # Physical states in neutral total-charge sector ∑ Q_j = 0:
    phys_states = []
    phys_links = []
    for s in range(dim_m):
        qs = [float(occ_sw[s, j]) - 0.5 * (1 - (-1) ** (j + 1)) + float(q_ext[j]) for j in range(N)]
        if abs(sum(qs)) < 1e-12:
            phys_states.append(s)
            phys_links.append(E0 + np.cumsum(qs[:-1]))
    n_phys = len(phys_states)
    sub = np.ix_(phys_states, phys_states)

    # Explicit KS matrix on physical subspace with E_l = E0 + sum_{j<=l} Q_j:
    H_ks = np.zeros((n_phys, n_phys), dtype=np.complex128)
    for col, (s, ls) in enumerate(zip(phys_states, phys_links)):
        H_ks[col, col] += sum(mass * ((-1) ** (j + 1)) * float(occ_sw[s, j]) for j in range(N))
        H_ks[col, col] += 0.5 * (g_val**2) * float(np.sum(ls * ls))
        for j in range(N - 1):
            for op in (cd[j] @ c[j + 1], cd[j + 1] @ c[j]):
                for row, s_new in enumerate(phys_states):
                    if op[s_new, s] != 0:
                        H_ks[row, col] += eps * op[s_new, s]

    H_obc_op = Schwinger1D(N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val), E0=jnp.asarray(E0), q_ext=q_ext, kernel="obc")
    H_obc_mat = np.asarray(fock.to_dense(H_obc_op, sp_sw))
    np.testing.assert_allclose(H_obc_mat[sub], H_ks, atol=1e-12)

    # Real-time electric flux <E_l(t)> match vs explicit gauge-link ED
    # Néel state |1, 0, 1, 0> (modes 0 and 2 occupied = 0b1010 in canonical MSB)
    psi0 = np.zeros(n_phys, dtype=np.complex128)
    psi0[phys_states.index(0b1010)] = 1.0
    psi_t_ks = np.asarray(fock.expm_herm(H_ks, -1j * 1.2)) @ psi0
    psi_t_obc = np.asarray(fock.expm_herm(H_obc_mat[sub], -1j * 1.2)) @ psi0
    for link in range(N - 1):
        E_ks = np.array([ls[link] for ls in phys_links])
        E_elim = (E0 * I_m + sum(Q_ops[j] for j in range(link + 1)))[sub]
        np.testing.assert_allclose(
            np.vdot(psi_t_ks, E_ks * psi_t_ks).real,
            np.vdot(psi_t_obc, E_elim @ psi_t_obc).real,
            atol=1e-12,
        )

    # 2. PSD K_sym vs indefinite bare V_coul, and exact FermionGaussian Wick energy vs dense Fock trace
    H_sym_op = Schwinger1D(N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val), E0=jnp.asarray(0.0), kernel="neutral_sym")
    H_coul_op = Schwinger1D(N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val), E0=jnp.asarray(0.0), kernel="bare_coulomb")
    assert float(jnp.min(jnp.linalg.eigvalsh(H_sym_op.electric_kernel()))) >= -1e-14
    assert float(jnp.min(jnp.linalg.eigvalsh(H_coul_op.electric_kernel()))) < -0.5

    rng = np.random.default_rng(15)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    B = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Omega_f = np.block([[0.5 * (A + A.conj().T), 0.5 * (B - B.T)], [0.5 * (B - B.T).conj().T, -0.5 * (A + A.conj().T).T]])
    rho_g, Gf_g = _build_ed_fermion_gaussian(Omega_f, sp_sw, c, cd, pure_ground=False)
    st_f = FermionGaussian(jnp.asarray(Gf_g))
    # Paired thermal Gaussian has <Q_tot^2> > 0, so obc and neutral_sym genuinely differ while both match dense trace
    e_obc_g = H_obc_op.energy(st_f)
    e_sym_g = H_sym_op.energy(st_f)
    np.testing.assert_allclose(e_obc_g, np.trace(rho_g @ H_obc_mat).real, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e_sym_g, np.trace(rho_g @ np.asarray(fock.to_dense(H_sym_op, sp_sw))).real, rtol=1e-12, atol=1e-12)
    flux_g = H_obc_op.electric_flux(st_f)
    for link in range(N - 1):
        E_op_full = E0 * I_m + sum(Q_ops[j] for j in range(link + 1))
        np.testing.assert_allclose(flux_g[link], np.trace(rho_g @ E_op_full).real, atol=1e-12)


def test_exact_ket_krylov_solvers():
    """Lanczos ground state and Krylov time step of a phonon-dressed Hamiltonian match its dense matrix."""
    rng = np.random.default_rng(16)

    # 1. NGSED spin-factorized ExactKet (N=4, 2 dn, 2 up, D=36) with Cartesian WeylLangFirsov (nonzero W_x & W_p):
    #    verify matvec, two-pass Lanczos GS, and two-pass Krylov expm RT against dense 36 x 36 ED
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

    # Materialize dense 36x36 matrix by probing basis vectors and check Hermiticity + Lanczos + Krylov
    basis_36 = jnp.eye(36, dtype=jnp.complex128).reshape(36, 6, 6)
    H_dense = np.asarray(jax.jit(jax.vmap(matvec))(basis_36)).reshape(36, 36).T
    np.testing.assert_allclose(H_dense, H_dense.conj().T, atol=1e-13)

    psi0_arr = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    ket0 = ExactKet(jnp.asarray(psi0_arr), space).retract()
    e_lanc, psi_gs = eigsh(matvec, ket0.psi, tol=1e-12).checked().value
    ket_t = jax.jit(lambda k0: k0.krylov_step(matvec, 0.75, m=22))(ket0)
    evals_ed, evecs_ed = np.linalg.eigh(H_dense)
    np.testing.assert_allclose(e_lanc, evals_ed[0], rtol=1e-12, atol=1e-12)
    overlap_gs = abs(np.vdot(evecs_ed[:, 0], np.asarray(psi_gs).ravel()))
    np.testing.assert_allclose(overlap_gs, 1.0, atol=1e-11)

    dt = 0.75
    psi_t_ed = np.asarray(fock.expm_step(H_dense, ket0.psi.ravel(), dt, imag=True))
    np.testing.assert_allclose(np.asarray(ket_t.psi).ravel(), psi_t_ed, rtol=1e-11, atol=1e-11)


def test_moving_phonon_frame_leaves_a_bond_phase():
    """After one phonon period the gauge connection of the moving frame turns a bonding pair into C = [[i, 1], [1, i]] / 2.

    H = omega b^dag b + g (b + b^dag) D with D = (n_L - n_R) / 2 and alpha = g / omega = 1 / 2.
    """
    bond_space = SpinSectorSpace.create(2, 1, 1)
    omega_ph = 2.0
    g_ph = 1.0  # alpha = g / omega = 0.5
    alpha = g_ph / omega_ph
    T_orb = 2.0 * math.pi / omega_ph
    # D = (n_L - n_R)/2 = [+0.5, -0.5] · n, so x B_x n = g x D -> B_x = [[+0.5 g, -0.5 g]]
    # Phonon H_b = (omega/4)(x^2 + p^2) -> K_x = K_p = [[omega]] (ignoring zero-point constant -omega/2).
    K_b1 = jnp.array([[omega_ph]])
    B_x1 = jnp.array([[0.5 * g_ph, -0.5 * g_ph]])
    t_zero = jnp.zeros((2, 2), dtype=jnp.complex128)
    Delta_vac = jnp.zeros((2,), dtype=jnp.float64)
    Gamma_vac = jnp.eye(2, dtype=jnp.float64)

    # Exact moving-frame orbit keeping phonon reference in vacuum:
    # w_x(t) = alpha (1 - cos(w t)), w_p(t) = alpha sin(w t), multiplied by [0.5, -0.5] for D
    d_vec = jnp.array([[0.5, -0.5]])
    n_steps = 80
    dt_orb = T_orb / n_steps
    psi_bond = jnp.full((2, 2), 0.5, dtype=jnp.complex128)
    ket_bond = ExactKet(psi_bond, bond_space)

    @jax.jit
    def _evolve_moving_bond_orbit(k0):
        def _step(step_idx, ket):
            t_mid = (step_idx + 0.5) * dt_orb
            wx_t = alpha * (1.0 - jnp.cos(omega_ph * t_mid)) * d_vec
            wp_t = alpha * jnp.sin(omega_ph * t_mid) * d_vec
            dwx_t = alpha * omega_ph * jnp.sin(omega_ph * t_mid) * d_vec
            dwp_t = alpha * omega_ph * jnp.cos(omega_ph * t_mid) * d_vec
            mv_t = ngsed_effective_matvec(
                bond_space, Delta_vac, Gamma_vac, WeylLangFirsov(wx_t, wp_t), t_zero, K_b1, K_b1, B_x1,
                dW_x=dwx_t, dW_p=dwp_t,
            )
            return ket.krylov_step(mv_t, dt_orb, m=4)

        return jax.lax.fori_loop(0, n_steps, _step, k0)

    ket_bond = _evolve_moving_bond_orbit(ket_bond)

    # Remove scalar zero-point phase exp(-i * 0.5 * omega * T_orb) from K_x/K_p without -omega/2 subtraction:
    C_final = np.asarray(ket_bond.psi) * np.exp(1j * 0.5 * omega_ph * T_orb)
    # Match global phase to C[0, 1] = +0.5:
    C_final = C_final * (0.5 / C_final[0, 1])
    C_exact = 0.5 * np.array([[1j, 1.0], [1.0, 1j]], dtype=np.complex128)
    np.testing.assert_allclose(C_final, C_exact, atol=1e-10)
    np.testing.assert_allclose(C_final @ C_final.conj().T, 0.5 * np.eye(2), atol=1e-10)

    # Independent check against coupled electron-phonon Fock ED (4 electronic states x 18 boson Fock levels)
    n_fock = 18
    sp_b1 = fock.BosonFock(1, n_fock)
    (b_j,), (bd_j,) = sp_b1.boson_ops()
    b_op, bd_op = np.asarray(b_j), np.asarray(bd_j)
    D_diag = np.diag([1.0, 0.0, 0.0, -1.0])  # LL, LR, RL, RR
    H_ep = omega_ph * np.kron(np.eye(4), bd_op @ b_op) + g_ph * np.kron(D_diag, b_op + bd_op)
    psi_ep0 = np.kron(np.full(4, 0.5, dtype=np.complex128), np.asarray(sp_b1.vacuum()))
    psi_ep_T = np.asarray(fock.expm_step(H_ep, psi_ep0, T_orb, imag=True))
    psi_ep_mat = psi_ep_T.reshape(4, n_fock)
    # Phonon must return to vacuum (norm in n=0 is 1):
    np.testing.assert_allclose(np.linalg.norm(psi_ep_mat[:, 0]), 1.0, atol=1e-10)
    C_ed = psi_ep_mat[:, 0].reshape(2, 2)
    np.testing.assert_allclose(C_ed, C_exact, atol=1e-10)


def test_bose_polaron_vacuum_spectrum():
    """Fluctuations about the vacuum are exact: their frequencies and weights are those with one or two bosons."""
    M_modes = 2
    omega_m = jnp.array([1.1, 1.8])
    V_1b = jnp.array([[0.2, 0.35], [0.35, -0.1]])
    k_vec = jnp.array([-1.0, 1.5])
    W_rec = jnp.outer(k_vec, k_vec) / 1.4  # symmetric quartic recoil k·q / m_imp

    H_bp = BosePolaronRecoil(omega=omega_m, V=V_1b, W=W_rec)
    vac_g = BosonGaussian(jnp.zeros(2 * M_modes), jnp.eye(2 * M_modes))
    lin_bp = tangent.linearize(H_bp, vac_g)
    modes_g = lin_bp.modes()

    sp_012 = fock.BosonFock(M_modes, 2, total_cutoff=True)
    H_012 = np.asarray(fock.to_dense(H_bp, sp_012))
    eigs_012, evecs_012 = np.linalg.eigh(H_012)
    # The vacuum has energy zero; two one-boson and three two-boson states lie above it.
    np.testing.assert_allclose(modes_g.frequencies, eigs_012[1:], rtol=1e-12, atol=1e-12)

    # Also verify exact spectral weights for both 1-boson (x_0 = b_0 + b_0†) and 2-boson (b_0 b_1 + h.c.) probes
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
    W_ed2 = np.abs(evecs_012[sp_012.basis_tuples.index((0, 1)), 1:]) ** 2
    np.testing.assert_allclose(W_g2, W_ed2, rtol=1e-11, atol=1e-11)
