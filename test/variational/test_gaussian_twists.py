"""Golden Tests #11–12: Bosonic U2 Bargmann/metaplectic twists & Fermionic U1/U5 + singular AD."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import fock
from gaussianx.gaussian import boson_twist, fermion_twist, fermions, overlap
from gaussianx.group import su2
from gaussianx.transformations import CartanPhase, LocalRotation
from gaussianx.vqs import Coherent


def _majorana_cov_ed(rho, sp_f: fock.FermionFock):
    a1_j, a2_j = sp_f.majorana_ops()
    A = [np.asarray(x) for x in a1_j] + [np.asarray(x) for x in a2_j]
    n2 = len(A)
    Gm = np.zeros((n2, n2), dtype=np.float64)
    for p in range(n2):
        for q in range(n2):
            Gm[p, q] = (0.5j * np.trace(rho @ (A[p] @ A[q] - A[q] @ A[p]))).real
    return Gm


def test_bosonic_u2_bargmann_and_metaplectic():
    """Golden Test #11: U2 Bargmann sweep 0..4pi, 2pi metaplectic sign, small-angle expm1, Hessian."""
    rng = np.random.default_rng(11)
    N = 2
    n_cut = 28
    sp_b = fock.BosonFock(N, n_cut)
    b_j, bd_j = sp_b.boson_ops()
    x_j, p_j = sp_b.quadrature_ops()
    b_ops, bd_ops = [np.asarray(x) for x in b_j], [np.asarray(x) for x in bd_j]
    n_ops = [bd_ops[j] @ b_ops[j] for j in range(N)]
    R_ops = [np.asarray(x) for x in x_j] + [np.asarray(x) for x in p_j]
    b1_j, bd1_j, _, _ = sp_b.single_mode_ops()
    b1, bd1 = np.asarray(b1_j), np.asarray(bd1_j)
    sigma = np.block([[np.zeros((N, N)), np.eye(N)], [-np.eye(N), np.zeros((N, N))]])

    # Squeezed + beam-split 2-mode symplectic S2 = exp(sigma h_sym)
    h_raw = rng.normal(scale=0.16, size=(2 * N, 2 * N))
    h_sym = 0.5 * (h_raw + h_raw.T)
    S2 = np.asarray(jax.scipy.linalg.expm(jnp.asarray(sigma @ h_sym))).real
    H_sq = sum(
        0.25 * h_sym[a, b] * (R_ops[a] @ R_ops[b])
        for a in range(2 * N)
        for b in range(2 * N)
    )
    U_sq = np.asarray(fock.expm_herm(H_sq, -1j))

    Delta_R = np.array([0.24, -0.19, -0.17, 0.22])
    D_sites = []
    for j in range(N):
        alpha_j = 0.5 * (Delta_R[j] + 1j * Delta_R[N + j])
        D_sites.append(np.asarray(fock.expm_herm(1j * (alpha_j * bd1 - alpha_j.conjugate() * b1), -1j)))
    D_ed = np.kron(D_sites[0], D_sites[1])

    occ_b = np.asarray(sp_b.occupations)
    n0_grid, n1_grid = occ_b[:, 0], occ_b[:, 1]
    vac = np.asarray(sp_b.vacuum())
    psi_sq = U_sq @ vac
    Gamma_b_pure = jnp.asarray(S2 @ S2.T)

    # (a) 0..4pi sweep across Mp(2N) branch cut (pure squeezed) + 2pi metaplectic sign flip (2409.11628).
    eval_twist = jax.jit(lambda b: boson_twist.boson_twisted_expect(jnp.zeros(4), Gamma_b_pure, b))
    betas = np.linspace(0.0, 4.0 * math.pi, 41)
    for b_val in betas:
        beta = np.array([b_val, 0.65 * b_val])
        exact = np.vdot(psi_sq, np.exp(1j * (beta[0] * n0_grid + beta[1] * n1_grid)) * psi_sq)
        pred = eval_twist(jnp.asarray(beta))
        np.testing.assert_allclose(pred, exact, rtol=1e-11, atol=1e-12)

    # Exact 2pi periodicity for exp(i beta.n) vs (-1)^N ket sign flip for exp(i beta.(n + 1/2)):
    val_2pi_n = boson_twist.boson_twisted_expect(
        jnp.zeros(4), Gamma_b_pure, jnp.array([2.0 * math.pi, 0.0]), metaplectic_zpe=False
    )
    val_2pi_zpe = boson_twist.boson_twisted_expect(
        jnp.zeros(4), Gamma_b_pure, jnp.array([2.0 * math.pi, 0.0]), metaplectic_zpe=True
    )
    np.testing.assert_allclose(val_2pi_n, 1.0 + 0.0j, atol=1e-12)
    np.testing.assert_allclose(val_2pi_zpe, -1.0 + 0.0j, atol=1e-12)

    # (b) Full U2 expectations (pure + thermal) via unified CartanPhase.expect_boson vs Fock ED.
    M = jnp.array([[0.45, -0.73], [-0.73, 0.52]])
    V_diag = np.exp(
        -0.5j * (0.45 * n0_grid**2 - 2 * 0.73 * n0_grid * n1_grid + 0.52 * n1_grid**2)
    )
    cartan_u2 = CartanPhase(M)

    for mode in ("pure", "thermal"):
        if mode == "pure":
            psi_G = D_ed @ U_sq @ vac
            psi_U2 = V_diag * psi_G
            Gamma_b = Gamma_b_pure
            ed_exp = lambda O: np.vdot(psi_U2, O @ psi_U2)
        else:
            D_b = np.array([2.5, 2.9])
            p0 = (1.0 - np.exp(-D_b[0])) * np.exp(-D_b[0] * np.arange(n_cut))
            p1 = (1.0 - np.exp(-D_b[1])) * np.exp(-D_b[1] * np.arange(n_cut))
            w_th = np.kron(p0, p1)
            keep = np.where(w_th > 1e-16)[0]
            U_U2_sub = V_diag[:, None] * (D_ed @ U_sq)[:, keep]
            w_sub = w_th[keep]
            nu = 1.0 / np.tanh(0.5 * D_b)
            Gamma_b = jnp.asarray(S2 @ np.diag(np.concatenate([nu, nu])) @ S2.T)
            ed_exp = lambda O: np.sum(w_sub * np.sum(U_U2_sub.conj() * (O @ U_U2_sub), axis=0))

        Dr_j = jnp.asarray(Delta_R)
        np.testing.assert_allclose(
            cartan_u2.expect_boson(Dr_j, Gamma_b, (0,), (False,)),
            ed_exp(b_ops[0]),
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            cartan_u2.expect_boson(Dr_j, Gamma_b, (0, 1), (True, False)),
            ed_exp(bd_ops[0] @ b_ops[1]),
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            cartan_u2.expect_boson(Dr_j, Gamma_b, (0, 1), (False, False)),
            ed_exp(b_ops[0] @ b_ops[1]),
            rtol=1e-11,
            atol=1e-11,
        )
        # Check active-support exact marginalization on single-mode twist & parity fast path!
        tw_full = boson_twist.boson_twisted_expect(Dr_j, Gamma_b, jnp.array([math.pi, 0.0]))
        tw_act = boson_twist.boson_twisted_expect(Dr_j, Gamma_b, jnp.array([math.pi, 0.0]), active=(0,))
        par_fast = boson_twist.boson_parity_moments(Dr_j, Gamma_b, subset=(0,))
        np.testing.assert_allclose(tw_act, tw_full, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(par_fast, tw_full.real, rtol=1e-13, atol=1e-14)

    # (c) Small-angle expm1 cancellation test at beta = 1e-8, Delta_R = 1e6!
    # For a coherent state |alpha> (Gamma_b = I, Delta_R = (q, 0)), exact formula is:
    # <e^{i beta n}> = exp(|alpha|^2 (e^{i beta} - 1)) with |alpha|^2 = q^2 / 4!
    # So log chi = (q^2/4) * (-2 sin^2(beta/2) + i sin(beta)).
    beta_tiny = jnp.array([1e-8])
    q_big = jnp.array([1e6, 0.0])
    chi_tiny = boson_twist.boson_twisted_expect(q_big, jnp.eye(2), beta_tiny)
    # Exact modulus |chi| = exp(- (q^2/4) * 2 sin^2(beta/2)) = exp(-0.5e12 * 0.5e-16) = exp(-2.5e-5)
    exact_abs = np.exp(-0.5 * (1e6**2) * np.sin(0.5e-8) ** 2)
    np.testing.assert_allclose(jnp.abs(chi_tiny), exact_abs, rtol=1e-11, atol=1e-12)
    # Check smooth 2nd-order Hessian at beta = 0 (must equal exact -<n^2> for real part!):
    H_re = jax.hessian(
        lambda b: boson_twist.boson_twisted_expect(jnp.asarray(Delta_R), Gamma_b_pure, b).real
    )(jnp.zeros(2))
    assert jnp.all(jnp.isfinite(H_re))
    psi_G = D_ed @ U_sq @ vac
    n2_ed = np.array(
        [
            [np.vdot(psi_G, n_ops[0] @ n_ops[0] @ psi_G).real, np.vdot(psi_G, n_ops[0] @ n_ops[1] @ psi_G).real],
            [np.vdot(psi_G, n_ops[1] @ n_ops[0] @ psi_G).real, np.vdot(psi_G, n_ops[1] @ n_ops[1] @ psi_G).real],
        ]
    )
    np.testing.assert_allclose(-H_re, n2_ed, rtol=1e-10, atol=1e-11)


def test_fermionic_u1_u5_and_singular_pfaffian_ad():
    """Golden Test #12: U1 bordered Pfaffian, outer SO(2N), U5 composite, & singular Pf=0 AD."""
    rng = np.random.default_rng(12)
    N = 2
    sp_f = fock.FermionFock(N)
    c_j, cd_j = sp_f.fermion_ops()
    c_ops, cd_ops = [np.asarray(x) for x in c_j], [np.asarray(x) for x in cd_j]
    n_ops = [np.asarray(x) for x in sp_f.number_ops()]
    a1_j, a2_j = sp_f.majorana_ops()
    A_ops = [np.asarray(x) for x in a1_j] + [np.asarray(x) for x in a2_j]

    # Paired thermal Gaussian + outer SO(2N) rotation + non-Gaussian Cartan Jastrow M
    def rand_so2n_unitary(scale):
        K = rng.normal(scale=scale, size=(2 * N, 2 * N))
        K = 0.5 * (K - K.T)
        H = sum(0.25j * K[p, q] * (A_ops[p] @ A_ops[q]) for p in range(2 * N) for q in range(2 * N))
        U = np.asarray(fock.expm_herm(H, -1j))
        O = np.zeros((2 * N, 2 * N))
        for p in range(2 * N):
            rot = U.conj().T @ A_ops[p] @ U
            for q in range(2 * N):
                O[p, q] = (0.5 * np.trace(rot @ A_ops[q]) / (2 ** (N - 1))).real
        return U, O

    U_G2, _ = rand_so2n_unitary(0.75)
    U_G1, O1 = rand_so2n_unitary(0.6)
    rho0 = np.asarray(fock.expm_herm(0.55 * n_ops[0] - 0.75 * n_ops[1], 1.0))
    rho0 = rho0 / np.trace(rho0)
    rho_G = U_G2 @ rho0 @ U_G2.conj().T
    Gm = jnp.asarray(_majorana_cov_ed(rho_G, sp_f))
    Gf = fermions.nambu_covariance(Gm)

    M = np.array([[0.3, -0.8], [-0.8, 0.5]])
    V_ed = np.asarray(
        fock.expm_herm(
            sum(M[j, k] * (n_ops[j] @ n_ops[k]) for j in range(N) for k in range(N)),
            -0.5j,
        )
    )
    rho_u1_full = (U_G1 @ V_ed) @ rho_G @ (U_G1 @ V_ed).conj().T

    # (a) Full U1 = U(O1) V(M) rho_G U† matches ED, plus batched 2pt adjugate & real parity fast path.
    u1_full = CartanPhase(jnp.asarray(M), outer=LocalRotation(jnp.asarray(O1), group="so2n"))
    pred_hop = u1_full.expect_fermion(Gf, (0, 1), (True, False), is_majorana=False)
    np.testing.assert_allclose(pred_hop, np.trace(rho_u1_full @ cd_ops[0] @ c_ops[1]), rtol=1e-12, atol=1e-13)

    # Check real-Householder parity fast path vs bordered Pfaffian and ED:
    par_ed = np.trace(rho_G @ np.asarray(fock.expm_herm(math.pi * (n_ops[0] + n_ops[1]), 1j)))
    par_fast = fermion_twist.fermion_parity_expect(Gm, subset=(0, 1))
    par_tw = fermion_twist.fermion_twisted_expect(Gm, jnp.array([math.pi, math.pi]))
    np.testing.assert_allclose(par_fast, par_ed, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(par_tw, par_ed, rtol=1e-12, atol=1e-13)

    # Check active-support slicing (subset = (0,) when alpha[1] = 0):
    tw0_full = fermion_twist.fermion_twisted_expect(Gm, jnp.array([1.23, 0.0]))
    tw0_act = fermion_twist.fermion_twisted_expect(Gm, jnp.array([1.23, 0.0]), active=(0,))
    np.testing.assert_allclose(tw0_act, tw0_full, rtol=1e-13, atol=1e-14)

    # (b) Composite U5 (Boson x Fermion) AND cross-statistics (Spin S=1 x Fermion) via CartanPhase.expect_product!
    Sx, Sy, Sz, Sp, _ = su2.spin_matrices(1.0)
    u2_s = jnp.asarray(su2.euler_to_su2(0.7, 1.1, -0.4))
    U2_s = np.asarray(su2.su2_to_spin_S(u2_s, 1.0))
    lam_s = 0.65
    rho0_s = np.asarray(fock.expm_herm(np.asarray(Sz), lam_s))
    rho0_s = rho0_s / np.trace(rho0_s)
    rho_s_ref = U2_s @ rho0_s @ U2_s.conj().T

    M_sf = rng.normal(scale=0.7, size=(3, 3))
    M_sf = 0.5 * (M_sf + M_sf.T)
    Q_ed = [np.kron(np.asarray(Sz), np.eye(4)), np.kron(np.eye(3), n_ops[0]), np.kron(np.eye(3), n_ops[1])]
    V_sf = np.asarray(fock.expm_herm(sum(M_sf[a, b] * (Q_ed[a] @ Q_ed[b]) for a in range(3) for b in range(3)), -0.5j))
    rho_sf = V_sf @ np.kron(rho_s_ref, rho_G) @ V_sf.conj().T

    cartan_sf = CartanPhase(jnp.asarray(M_sf))
    rows_hop = jnp.stack([fermion_twist.majorana_row_c(2, 0, dagger=True), fermion_twist.majorana_row_c(2, 1, dagger=False)])
    pred_sf = cartan_sf.expect_product(
        jnp.array([1.0, 1.0, -1.0]),
        (1, 2),
        (
            lambda th_s: su2.su2_single_site_twisted(u2_s, th_s[0], S=1.0, lam=jnp.asarray(lam_s), ops=("+",)),
            lambda th_f: fermion_twist.fermion_twisted_expect(Gm, th_f, rows_hop, is_majorana=True),
        ),
    )
    np.testing.assert_allclose(pred_sf, np.trace(rho_sf @ np.kron(np.asarray(Sp), cd_ops[0] @ c_ops[1])), rtol=1e-12, atol=1e-13)

    # Also test composite U5 (1-mode squeezed boson x 2-mode paired fermion)!
    n_cut = 24
    sp_b1 = fock.BosonFock(1, n_cut)
    (b1_j,), (bd1_j,) = sp_b1.boson_ops()
    b1, bd1 = np.asarray(b1_j), np.asarray(bd1_j)
    nb1 = bd1 @ b1
    Delta_b = np.array([0.22, -0.18])
    psi_b = np.asarray(fock.state_vector(Coherent(jnp.asarray(Delta_b)), sp_b1))
    rho_b = np.outer(psi_b, psi_b.conj())
    Q_bf = [np.kron(nb1, np.eye(4)), np.kron(np.eye(n_cut), n_ops[0]), np.kron(np.eye(n_cut), n_ops[1])]
    V_bf = np.asarray(fock.expm_herm(sum(M_sf[a, b] * (Q_bf[a] @ Q_bf[b]) for a in range(3) for b in range(3)), -0.5j))
    rho_u5 = V_bf @ np.kron(rho_b, rho_G) @ V_bf.conj().T
    row_b = boson_twist.boson_row_b(1, 0, dagger=False)[None, :]
    pred_u5 = cartan_sf.expect_product(
        jnp.array([-1.0, 1.0, -1.0]),
        (1, 2),
        (
            lambda th_b: boson_twist.boson_twisted_expect(jnp.asarray(Delta_b), jnp.eye(2), th_b, row_b),
            lambda th_f: fermion_twist.fermion_twisted_expect(Gm, th_f, rows_hop, is_majorana=True),
        ),
    )
    np.testing.assert_allclose(pred_u5, np.trace(rho_u5 @ np.kron(b1, cd_ops[0] @ c_ops[1])), rtol=1e-12, atol=1e-12)

    # (c) Exact singular zero-overlap state |G> = (|00> + |11>)/sqrt(2), alpha = (pi, 0):
    # <e^{i pi n_0}> = 0 EXACTLY, yet <e^{i pi n_0} c_0 c_1> = -0.5 != 0 AND Hessian wrt alpha is NONZERO!
    psi_sing = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    Gm_sing = jnp.asarray(_majorana_cov_ed(np.outer(psi_sing, psi_sing.conj()), sp_f))
    alpha_sing = jnp.array([math.pi, 0.0])
    r0 = fermion_twist.majorana_row_c(2, 0, dagger=False)
    r1 = fermion_twist.majorana_row_c(2, 1, dagger=False)

    z0 = fermion_twist.fermion_twisted_expect(Gm_sing, alpha_sing)
    p_bor = fermion_twist.fermion_twisted_expect(Gm_sing, alpha_sing, jnp.stack([r0, r1]))
    p_adj = fermion_twist.fermion_twisted_2pt(Gm_sing, alpha_sing, r0, r1)
    assert abs(complex(z0)) < 1e-14
    exact_c0c1 = np.vdot(psi_sing, np.asarray(fock.expm_herm(math.pi * n_ops[0], 1j)) @ c_ops[0] @ c_ops[1] @ psi_sing)
    np.testing.assert_allclose(p_bor, exact_c0c1, atol=1e-13)
    np.testing.assert_allclose(p_adj, p_bor, atol=1e-13)

    # Exact derivatives wrt alpha at the singular zero point!
    # Analytic: <(|00>+|11>)/sqrt(2) | e^{i(a0 n0 + a1 n1)} | (|00>+|11>)/sqrt(2)> = (1 + e^{i(a0 + a1)}) / 2.
    # At (pi, 0): value = 0, grad = (-i/2, -i/2), hessian = [[+1/2, +1/2], [+1/2, +1/2]] (NONZERO!!).
    g_re = jax.grad(lambda a: fermion_twist.fermion_twisted_expect(Gm_sing, a).real)(alpha_sing)
    g_im = jax.grad(lambda a: fermion_twist.fermion_twisted_expect(Gm_sing, a).imag)(alpha_sing)
    H_re_sing = jax.hessian(lambda a: fermion_twist.fermion_twisted_expect(Gm_sing, a).real)(alpha_sing)
    np.testing.assert_allclose(g_re, np.zeros(2), atol=1e-13)
    np.testing.assert_allclose(g_im, np.array([-0.5, -0.5]), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(H_re_sing, np.full((2, 2), 0.5), rtol=1e-11, atol=1e-12)

    # Also check jax.grad AND 2nd-order jvp through fermion_twisted_2pt (pf_and_adjugate) at singular Pf=0!
    # Analytic: <e^{i(a0 n0 + a1 n1)} c0 c1> = 0.5 (independent of a0, a1 because c0 c1 maps |11>->|00>!).
    # Test instead <e^{i(a0 n0 + a1 n1)} c0^dag c0> = 0.5 e^{i(a0 + a1)}:
    # at (pi, 0): value = -0.5, grad = (-0.5i, -0.5i), hessian_re = +0.5!
    rc0d = fermion_twist.majorana_row_c(2, 0, dagger=True)
    f_n0 = lambda a: fermion_twist.fermion_twisted_2pt(Gm_sing, a, rc0d, r0)
    np.testing.assert_allclose(f_n0(alpha_sing), -0.5, atol=1e-13)
    gn_im = jax.grad(lambda a: f_n0(a).imag)(alpha_sing)
    Hn_re = jax.hessian(lambda a: f_n0(a).real)(alpha_sing)
    np.testing.assert_allclose(gn_im, np.array([-0.5, -0.5]), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(Hn_re, np.full((2, 2), 0.5), rtol=1e-10, atol=1e-11)


def test_fermion_twisted_expect_block_offdiag_fast_path_and_speedup():
    """Verify block-off-diagonal det fast path in fermion_twisted_expect (k=0,2,4), parity, 2pt, and AD."""
    import time

    with jax.enable_x64():
        rng = np.random.default_rng(202604)
        N = 12
        # Build a genuine real paired BCS Majorana covariance (exact block-off-diagonal: Gamma_m[:N, :N] == 0):
        A_r = rng.normal(scale=0.5, size=(N, N))
        h_r = 0.5 * (A_r + A_r.T)
        B_r = rng.normal(scale=0.4, size=(N, N))
        D_r = 0.5 * (B_r - B_r.T)
        H_bdg = np.block([[h_r, D_r], [D_r.T, -h_r]])
        _, vecs = np.linalg.eigh(H_bdg)
        W = vecs[:, :N]
        Gamma_f = jnp.asarray(W @ W.T)
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        # Confirm exact block-off-diagonal structure:
        assert float(jnp.max(jnp.abs(Gamma_m[:N, :N]))) < 1e-14
        assert float(jnp.max(jnp.abs(Gamma_m[N:, N:]))) < 1e-14

        alpha = jnp.asarray(rng.uniform(-2.5, 2.5, size=(N,)))

        # Reference via explicit general skew-symmetric Pfaffian on B = _twist_kernel(Gm, alpha):
        def _general_expect(Gm_in, al_in, rows_in=None):
            B, s_vec, perm_sign = fermion_twist._twist_kernel(Gm_in, al_in)
            if rows_in is None:
                return perm_sign * fermion_twist.pf(B)
            N_in = Gm_in.shape[-1] // 2
            L = jnp.asarray(rows_in, dtype=B.dtype)
            I_m_iG = jnp.eye(2 * N_in, dtype=B.dtype) - 1j * jnp.asarray(Gm_in, dtype=B.dtype)
            P = s_vec[:, None] * (I_m_iG @ L.T)
            W_full = L @ I_m_iG @ L.T
            W_u = jnp.triu(W_full, 1)
            W = W_u - W_u.T
            M_bor = jnp.block([[B, P], [-P.T, W]])
            return perm_sign * fermion_twist.pf(M_bor)

        # (a) k = 0 value and jax.grad wrt BOTH alpha and Gamma_m:
        v_fast = fermion_twist.fermion_twisted_expect(Gamma_m, alpha)
        v_gen = _general_expect(Gamma_m, alpha)
        np.testing.assert_allclose(v_fast, v_gen, rtol=1e-13, atol=1e-13)

        g_fast_al = jax.grad(lambda a: fermion_twist.fermion_twisted_expect(Gamma_m, a).real)(alpha)
        g_gen_al = jax.grad(lambda a: _general_expect(Gamma_m, a).real)(alpha)
        np.testing.assert_allclose(g_fast_al, g_gen_al, rtol=1e-13, atol=1e-13)

        g_fast_gm = jax.grad(lambda G: fermion_twist.fermion_twisted_expect(G, alpha).real)(Gamma_m)
        g_gen_gm = jax.grad(lambda G: _general_expect(G, alpha).real)(Gamma_m)
        np.testing.assert_allclose(g_fast_gm, g_gen_gm, rtol=1e-13, atol=1e-13)

        # (b) k = 2 and k = 4 bordered insertions (value + grad):
        rows_2 = jnp.stack([
            fermion_twist.majorana_row_c(N, 0, dagger=True),
            fermion_twist.majorana_row_c(N, 3, dagger=False),
        ])
        rows_4 = jnp.stack([
            fermion_twist.majorana_row_c(N, 0, dagger=True),
            fermion_twist.majorana_row_c(N, 1, dagger=False),
            fermion_twist.majorana_row_c(N, 2, dagger=True),
            fermion_twist.majorana_row_c(N, 4, dagger=False),
        ])
        for rows in (rows_2, rows_4):
            val_f = fermion_twist.fermion_twisted_expect(Gamma_m, alpha, rows)
            val_g = _general_expect(Gamma_m, alpha, rows)
            np.testing.assert_allclose(val_f, val_g, rtol=1e-13, atol=1e-13)
            gf = jax.grad(lambda a: fermion_twist.fermion_twisted_expect(Gamma_m, a, rows).real)(alpha)
            gg = jax.grad(lambda a: _general_expect(Gamma_m, a, rows).real)(alpha)
            np.testing.assert_allclose(gf, gg, rtol=1e-13, atol=1e-13)

        # (c) fermion_parity_expect and fermion_twisted_2pt(..., return_expect=True):
        par_fast = fermion_twist.fermion_parity_expect(Gamma_m)
        par_gen = _general_expect(Gamma_m, jnp.full(N, math.pi)).real
        np.testing.assert_allclose(par_fast, par_gen, rtol=1e-13, atol=1e-13)

        tw_exp, tw_mat = fermion_twist.fermion_twisted_2pt(
            Gamma_m, alpha, rows_2, rows_2, return_expect=True
        )
        tw_mat_only = fermion_twist.fermion_twisted_2pt(Gamma_m, alpha, rows_2, rows_2)
        np.testing.assert_allclose(tw_exp, v_fast, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(tw_mat, tw_mat_only, rtol=1e-14, atol=1e-14)

        # (d) Speedup check on N = 64 block-off-diagonal state (fast det vs general skew Pfaffian):
        N_big = 64
        A_b = rng.normal(scale=0.3, size=(N_big, N_big))
        h_b = 0.5 * (A_b + A_b.T)
        B_b = rng.normal(scale=0.25, size=(N_big, N_big))
        D_b = 0.5 * (B_b - B_b.T)
        _, vecs_b = np.linalg.eigh(np.block([[h_b, D_b], [D_b.T, -h_b]]))
        Gm_big = fermions.majorana_covariance(jnp.asarray(vecs_b[:, :N_big] @ vecs_b[:, :N_big].T))
        al_big = jnp.asarray(rng.uniform(-2.0, 2.0, size=(N_big,)))

        f_fast = jax.jit(lambda G, a: fermion_twist.fermion_twisted_expect(G, a))
        f_gen = jax.jit(lambda G, a: _general_expect(G, a))
        val_fast_b = f_fast(Gm_big, al_big).block_until_ready()
        val_gen_b = f_gen(Gm_big, al_big).block_until_ready()
        np.testing.assert_allclose(val_fast_b, val_gen_b, rtol=1e-12, atol=1e-12)

        t0 = time.perf_counter()
        for _ in range(10):
            f_fast(Gm_big, al_big).block_until_ready()
        dt_fast = (time.perf_counter() - t0) / 10.0

        t0 = time.perf_counter()
        for _ in range(3):
            f_gen(Gm_big, al_big).block_until_ready()
        dt_gen = (time.perf_counter() - t0) / 3.0
        assert dt_gen / dt_fast > 5.0, f"Expected >5x speedup at N=64, got {dt_gen / dt_fast:.1f}x"
