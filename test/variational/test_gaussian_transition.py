"""Fock-space ED verification of Layer-0 bi-Gaussian transition engines (`gaussian/transition.py`).

Verifies bosonic, Slater determinant, and paired HFB / Bogoliubov transition
overlaps, 1-body and 2-body matrix elements, exact rank-1/rank-2/rank-4 zero
overlaps, `jax.grad` vs finite differences, mixed singular+nonsingular `jit(vmap)`,
and `float32`/`complex64` composability.
"""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from vargaussx.gaussian import overlap, transition


# ---------------------------------------------------------------------------
# Exact Fock-space helpers (NumPy reference ED)
# ---------------------------------------------------------------------------


def _kron_all(mats):
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _boson_cov(X, K):
    X, K = np.asarray(X, dtype=np.float64), np.asarray(K, dtype=np.float64)
    return np.block([[X, X @ K], [K @ X, np.linalg.inv(X) + K @ X @ K]])


def _boson_fock_ops(n_max: int):
    """Exact 2-mode bosonic Fock operators in VarGaussX convention x = b + b†, p = i(b† - b)."""
    b1 = np.diag(np.sqrt(np.arange(1, n_max, dtype=np.float64)), 1).astype(np.complex128)
    bd1 = b1.conj().T
    I1 = np.eye(n_max, dtype=np.complex128)
    b = [np.kron(b1, I1), np.kron(I1, b1)]
    bd = [np.kron(bd1, I1), np.kron(I1, bd1)]
    n_ops = [bd[i] @ b[i] for i in range(2)]
    R = [b[i] + bd[i] for i in range(2)] + [1j * (bd[i] - b[i]) for i in range(2)]
    return b, bd, n_ops, R


def _boson_fock_ket(Delta_R, X, K, phase: float, n_max: int) -> np.ndarray:
    """Project `overlap.py` position wavefunction onto 2-mode Fock basis via Gauss-Hermite quadrature."""
    q, p = np.split(np.asarray(Delta_R, dtype=np.float64), 2)
    X = np.asarray(X, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    width = np.linalg.inv(X) - 1j * K

    y, w = np.polynomial.hermite.hermgauss(64)
    x = np.sqrt(2.0) * y
    phi = np.zeros((n_max, len(y)), dtype=np.float64)
    phi[0] = (2.0 * np.pi) ** (-0.25) * np.exp(-0.5 * y**2)
    if n_max > 1:
        phi[1] = x * phi[0]
    for n in range(1, n_max - 1):
        phi[n + 1] = (x * phi[n] - np.sqrt(n) * phi[n - 1]) / np.sqrt(n + 1)

    grid = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1)
    z = grid - q
    exponent = -0.25 * np.einsum("abi,ij,abj->ab", z, width, z) + 0.5j * np.einsum(
        "abi,i->ab", grid - 0.5 * q, p
    )
    psi_x = np.linalg.det(2.0 * np.pi * X) ** (-0.25) * np.exp(exponent + 1j * phase)
    w_x = np.sqrt(2.0) * w * np.exp(y**2)
    phi_w = phi * w_x[None, :]
    return (phi_w @ psi_x @ phi_w.T).reshape(-1)


def _fermion_fock_ops(N: int):
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    sm = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    c = [_kron_all([sz] * j + [sm] + [I2] * (N - 1 - j)) for j in range(N)]
    cd = [op.conj().T for op in c]
    vac = np.zeros(2**N, dtype=np.complex128)
    vac[0] = 1.0
    return c, cd, vac


def _slater_ket_ed(U: np.ndarray, cd, vac: np.ndarray) -> np.ndarray:
    """Construct |U> = d_0† ... d_{K-1}† |0> with d_k† = sum_i U_{ik} c_i†."""
    N, K = U.shape
    psi = vac.copy()
    for k in reversed(range(K)):
        dk_dag = sum(U[i, k] * cd[i] for i in range(N))
        psi = dk_dag @ psi
    return psi


def _hfb_ket_ed(U: np.ndarray, V: np.ndarray, cd, vac: np.ndarray) -> np.ndarray:
    """Construct canonical Robledo ket (det U)^* / |det U|^{1/2} exp(1/2 c† (V U^{-1})^* c†) |0>."""
    N = U.shape[0]
    Z = (V @ np.linalg.inv(U)).conj()
    Z = 0.5 * (Z - Z.T)
    op = sum(0.5 * Z[i, j] * (cd[i] @ cd[j]) for i in range(N) for j in range(N))
    psi = vac.copy()
    term = vac.copy()
    for k in range(1, N // 2 + 2):
        term = (op @ term) / k
        psi = psi + term
    det_U = np.linalg.det(U)
    return (det_U.conj() / np.sqrt(abs(det_U))) * psi


def _fd_jacobian(vmap_fn, x: np.ndarray, *extra_args, eps: float = 1e-6) -> np.ndarray:
    """Vectorized central finite-difference Jacobian wrt `x` using a pre-compiled `vmap_fn`."""
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    flat = x_arr.reshape(-1)
    n = flat.size
    eye = jnp.eye(n, dtype=jnp.float64) * eps
    xp = (flat[None, :] + eye).reshape((n, *x_arr.shape))
    xm = (flat[None, :] - eye).reshape((n, *x_arr.shape))
    vp = vmap_fn(xp, *extra_args)  # (n, *out_shape)
    vm = vmap_fn(xm, *extra_args)
    diff = (vp - vm) / (2.0 * eps)
    # Move output axes to front to match jax.jacrev shape (*out_shape, *x.shape)
    out_shape = diff.shape[1:]
    diff = jnp.moveaxis(diff, 0, -1)
    return np.asarray(diff.reshape((*out_shape, *x_arr.shape)))


# ---------------------------------------------------------------------------
# 1. Bosonic Bi-Gaussian Transition Engine Tests
# ---------------------------------------------------------------------------


def test_boson_transition_moments_and_operators_vs_fock_ed():
    """Verify boson moments, quadratic & quartic operators, coherent fast path, and jax.grad vs Fock ED."""
    n_max = 18
    b_ops, bd_ops, n_ops, R_ops = _boson_fock_ops(n_max)

    Delta_a = np.array([0.42, -0.31, 0.28, -0.37])
    X_a = np.array([[1.22, 0.19], [0.19, 0.88]])
    K_a = np.array([[0.21, -0.14], [-0.14, -0.18]])
    Gamma_a = _boson_cov(X_a, K_a)
    phase_a = 0.73

    Delta_b = np.array([-0.25, 0.38, -0.19, 0.34])
    X_b = np.array([[0.86, -0.15], [-0.15, 1.18]])
    K_b = np.array([[-0.17, 0.22], [0.22, 0.13]])
    Gamma_b = _boson_cov(X_b, K_b)
    phase_b = -1.12

    psi_a = _boson_fock_ket(Delta_a, X_a, K_a, phase_a, n_max)
    psi_b = _boson_fock_ket(Delta_b, X_b, K_b, phase_b, n_max)
    assert abs(np.linalg.norm(psi_a) - 1.0) < 1e-12
    assert abs(np.linalg.norm(psi_b) - 1.0) < 1e-12

    da_j, Ga_j = jnp.asarray(Delta_a), jnp.asarray(Gamma_a)
    db_j, Gb_j = jnp.asarray(Delta_b), jnp.asarray(Gamma_b)

    S_ab, Delta_ab, Gamma_ab = jax.jit(transition.boson_transition_moments)(
        da_j, Ga_j, db_j, Gb_j, phase_a, phase_b
    )

    S_ref = overlap.amplitude(da_j, Ga_j, db_j, Gb_j, phase_a, phase_b)
    assert_allclose(S_ab, S_ref, rtol=1e-14, atol=1e-15)
    S_ed = np.vdot(psi_a, psi_b)
    assert_allclose(S_ab, S_ed, atol=1e-11)

    Delta_ed = np.array([np.vdot(psi_a, R_ops[i] @ psi_b) / S_ed for i in range(4)])
    assert_allclose(Delta_ab, Delta_ed, atol=1e-11)

    dR_ops = [R_ops[i] - Delta_ed[i] * np.eye(n_max**2) for i in range(4)]
    Gamma_ed = np.zeros((4, 4), dtype=np.complex128)
    for i in range(4):
        for j in range(4):
            Gamma_ed[i, j] = (
                0.5 * np.vdot(psi_a, (dR_ops[i] @ dR_ops[j] + dR_ops[j] @ dR_ops[i]) @ psi_b) / S_ed
            )
    assert_allclose(Gamma_ab, Gamma_ed, atol=1e-11)

    # Complex symplectic purity identity & swap Hermiticity
    sigma = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    assert_allclose(np.asarray(Gamma_ab) @ sigma @ np.asarray(Gamma_ab), sigma, atol=1e-13)

    S_ba, Delta_ba, Gamma_ba = transition.boson_transition_moments(
        db_j, Gb_j, da_j, Ga_j, phase_b, phase_a
    )
    assert_allclose(S_ba, jnp.conj(S_ab), atol=1e-14)
    assert_allclose(Delta_ba, jnp.conj(Delta_ab), atol=1e-14)
    assert_allclose(Gamma_ba, jnp.conj(Gamma_ab), atol=1e-14)

    # Quadratic operator H = 1/4 R^T h_quad R + d_lin^T R + c
    rng = np.random.default_rng(17)
    h_raw = rng.normal(size=(4, 4))
    h_quad = 0.5 * (h_raw + h_raw.T)
    d_lin = rng.normal(size=(4,))
    const = 0.63
    H_quad_ed = (
        sum(0.25 * h_quad[i, j] * (R_ops[i] @ R_ops[j]) for i in range(4) for j in range(4))
        + sum(d_lin[i] * R_ops[i] for i in range(4))
        + const * np.eye(n_max**2)
    )
    quad_ed = np.vdot(psi_a, H_quad_ed @ psi_b) / S_ed
    quad_pred = transition.boson_transition_quadratic(
        Delta_ab, Gamma_ab, jnp.asarray(h_quad), jnp.asarray(d_lin), const
    )
    assert_allclose(quad_pred, quad_ed, atol=1e-10)

    # Quartic diagonal Wick contractions: n_i, n_i(n_i - 1), n_i n_j
    qdiag = jax.jit(transition.boson_transition_quartic_diag)(Delta_ab, Gamma_ab)
    n_ed = np.array([np.vdot(psi_a, n_ops[i] @ psi_b) / S_ed for i in range(2)])
    npair_ed = np.array(
        [np.vdot(psi_a, (bd_ops[i] @ bd_ops[i] @ b_ops[i] @ b_ops[i]) @ psi_b) / S_ed for i in range(2)]
    )
    nn_ed = np.array(
        [[np.vdot(psi_a, (n_ops[i] @ n_ops[j]) @ psi_b) / S_ed for j in range(2)] for i in range(2)]
    )
    assert_allclose(qdiag.n, n_ed, atol=1e-11)
    assert_allclose(qdiag.n_n_minus_1, npair_ed, atol=1e-10)
    assert_allclose(qdiag.nn, nn_ed, atol=1e-10)

    # Coherent fast path matches general boson_transition_moments at Gamma_b = I to < 1e-14
    I4 = jnp.eye(4)
    Sc, Dc, Gc = jax.jit(transition.coherent_transition_moments)(da_j, db_j, phase_a, phase_b)
    Sg, Dg, Gg = transition.boson_transition_moments(da_j, I4, db_j, I4, phase_a, phase_b)
    assert_allclose(Sc, Sg, rtol=1e-14, atol=1e-15)
    assert_allclose(Dc, Dg, rtol=1e-14, atol=1e-15)
    assert_allclose(Gc, Gg, rtol=1e-14, atol=1e-15)

    # Single jacrev checks Re/Im grads of S_ab and <a|H|b> against central FD to < 1e-9
    h_quad_j, d_lin_j = jnp.asarray(h_quad), jnp.asarray(d_lin)

    def eval_vec(db):
        S, D, G = transition.boson_transition_moments(da_j, Ga_j, db, Gb_j, phase_a, phase_b)
        q = transition.boson_transition_quartic_diag(D, G)
        H_ab = S * (
            transition.boson_transition_quadratic(D, G, h_quad_j, d_lin_j, const)
            + 0.4 * jnp.sum(q.n_n_minus_1)
            + 0.25 * q.nn[0, 1]
        )
        return jnp.array([jnp.real(S), jnp.imag(S), jnp.real(H_ab), jnp.imag(H_ab)])

    jac_ad = jax.jit(jax.jacrev(eval_vec))(db_j)
    jac_fd = _fd_jacobian(jax.jit(jax.vmap(eval_vec)), Delta_b)
    assert_allclose(jac_ad, jac_fd, atol=1e-9)


# ---------------------------------------------------------------------------
# 2. Fermionic Slater Determinant Fast Path Tests (N = 4, N_occ = 2)
# ---------------------------------------------------------------------------


def _build_slater_operators(N: int, seed: int):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    h = 0.5 * (h + h.conj().T)
    V = rng.normal(size=(N, N))
    V = 0.5 * (V + V.T)
    V4 = rng.normal(size=(N, N, N, N)) + 0.3j * rng.normal(size=(N, N, N, N))
    c, cd, vac = _fermion_fock_ops(N)
    H1 = sum(h[i, j] * (cd[i] @ c[j]) for i in range(N) for j in range(N))
    H2d = sum(0.5 * V[i, j] * (cd[i] @ cd[j] @ c[j] @ c[i]) for i in range(N) for j in range(N))
    H2g = sum(
        0.5 * V4[i, j, k, l] * (cd[i] @ cd[j] @ c[l] @ c[k])
        for i in range(N)
        for j in range(N)
        for k in range(N)
        for l in range(N)
    )
    return c, cd, vac, h, V, V4, H1, H2d, H2g


def test_slater_general_identical_rank1_and_rank2_vs_fock_ed():
    """Verify non-orthogonal, identical (a==b), rank-1 (1p-1h), and rank-2 (2p-2h) Slater transitions & grads vs Fock ED."""
    N, K = 4, 2
    _, cd, vac, h, V, V4, H1, H2d, H2g = _build_slater_operators(N, seed=101)
    rng = np.random.default_rng(202)
    Q, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    Qb, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    R2, _ = np.linalg.qr(rng.normal(size=(K, K)) + 1j * rng.normal(size=(K, K)))

    Ua = Q[:, [0, 1]]
    cases = [
        ("non_orth", Qb[:, :K], False, False),
        ("identical_a_eq_b", Ua, False, False),
        ("rank1_zero", Q[:, [0, 2]] @ R2, True, False),
        ("rank2_zero", Q[:, [2, 3]] @ R2, True, True),
    ]

    Ua_j = jnp.asarray(Ua)
    h_j, V_j, V4_j = jnp.asarray(h), jnp.asarray(V), jnp.asarray(V4)
    pa = _slater_ket_ed(Ua, cd, vac)

    # Compile ONCE and reuse across all 4 regimes!
    def eval_all(ub_r, ub_i):
        t = transition.slater_transition(Ua_j, ub_r + 1j * ub_i)
        e1 = transition.slater_1body(t, h_j)
        e2d = transition.slater_2body_density(t, V_j)
        e2g = transition.slater_2body_general(t, V4_j)
        return t.overlap, e1, e2d, e2g

    def eval_re_vec(ub_r, ub_i):
        s, e1, e2d, e2g = eval_all(ub_r, ub_i)
        return jnp.real(jnp.array([s, e1, e2d, e2g]))

    eval_all_jit = jax.jit(eval_all)
    jac_jit = jax.jit(jax.jacrev(eval_re_vec, argnums=(0, 1)))
    vmap_r = jax.jit(jax.vmap(eval_re_vec, in_axes=(0, None)))
    vmap_i = jax.jit(jax.vmap(lambda ui, ur: eval_re_vec(ur, ui), in_axes=(0, None)))

    for label, Ub, expect_S0, expect_1b0 in cases:
        pb = _slater_ket_ed(Ub, cd, vac)
        S_val, e1, e2d, e2g = eval_all_jit(jnp.asarray(Ub.real), jnp.asarray(Ub.imag))
        S_ed = np.vdot(pa, pb)
        ed_1b = np.vdot(pa, H1 @ pb)
        ed_2d = np.vdot(pa, H2d @ pb)
        ed_2g = np.vdot(pa, H2g @ pb)

        if expect_S0:
            assert abs(S_val) < 1e-14
        else:
            assert abs(S_ed) > 1e-2
        if expect_1b0:
            assert abs(e1) < 1e-13
        else:
            assert abs(ed_1b) > 1e-2
        assert abs(ed_2d) > 1e-2 and abs(ed_2g) > 1e-2

        assert_allclose(S_val, S_ed, atol=1e-13, err_msg=label)
        assert_allclose(e1, ed_1b, atol=1e-13, err_msg=label)
        assert_allclose(e2d, ed_2d, atol=1e-13, err_msg=label)
        assert_allclose(e2g, ed_2g, atol=1e-13, err_msg=label)

        gr, gi = jac_jit(jnp.asarray(Ub.real), jnp.asarray(Ub.imag))
        assert bool(jnp.all(jnp.isfinite(gr))) and bool(jnp.all(jnp.isfinite(gi)))
        fd_r = _fd_jacobian(vmap_r, Ub.real, jnp.asarray(Ub.imag))
        fd_i = _fd_jacobian(vmap_i, Ub.imag, jnp.asarray(Ub.real))
        assert_allclose(gr, fd_r, atol=1e-8, err_msg=f"{label} grad Re")
        assert_allclose(gi, fd_i, atol=1e-8, err_msg=f"{label} grad Im")


def test_slater_k3_rank1_and_rank2_w3_gradient():
    """Verify leave-three-out (w3) derivative terms for K = 3 Slater rank-1 and rank-2 zero overlaps."""
    N, K = 5, 3
    rng = np.random.default_rng(505)
    Q, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    R3, _ = np.linalg.qr(rng.normal(size=(K, K)) + 1j * rng.normal(size=(K, K)))
    Ua_j = jnp.asarray(Q[:, [0, 1, 2]])
    Ub_r1 = Q[:, [0, 1, 3]] @ R3
    Ub_r2 = Q[:, [0, 3, 4]] @ R3

    V_j = jnp.asarray(0.5 * (rng.normal(size=(N, N)) + rng.normal(size=(N, N)).T))
    V4_j = jnp.asarray(rng.normal(size=(N, N, N, N)) + 0.2j * rng.normal(size=(N, N, N, N)))

    def eval_vec(ub_r, ub_i):
        t = transition.slater_transition(Ua_j, ub_r + 1j * ub_i)
        return jnp.real(
            jnp.array([
                transition.slater_2body_density(t, V_j),
                transition.slater_2body_general(t, V4_j),
            ])
        )

    jac_jit = jax.jit(jax.jacrev(eval_vec, argnums=0))
    vmap_r = jax.jit(jax.vmap(eval_vec, in_axes=(0, None)))

    for label, Ub in [("K3_rank1", Ub_r1), ("K3_rank2", Ub_r2)]:
        gr = jac_jit(jnp.asarray(Ub.real), jnp.asarray(Ub.imag))
        assert bool(jnp.all(jnp.isfinite(gr)))
        fd_r = _fd_jacobian(vmap_r, Ub.real, jnp.asarray(Ub.imag))
        assert_allclose(gr, fd_r, atol=1e-8, err_msg=label)


def test_slater_hubbard_interaction_double_zero_overlap():
    """Verify spinful Hubbard interaction when BOTH spin overlaps vanish simultaneously."""
    N = 4
    c, cd, vac = _fermion_fock_ops(N)
    n_ops = [cd[i] @ c[i] for i in range(N)]
    rng = np.random.default_rng(606)
    Q_dn, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    Q_up, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))

    Ua_dn, Ub_dn = Q_dn[:, [0, 1]], Q_dn[:, [0, 2]]
    Ua_up, Ub_up = Q_up[:, [0, 1]], Q_up[:, [1, 3]]
    U_site = np.array([1.2, -0.7, 2.3, 0.9])

    pa_dn, pb_dn = _slater_ket_ed(Ua_dn, cd, vac), _slater_ket_ed(Ub_dn, cd, vac)
    pa_up, pb_up = _slater_ket_ed(Ua_up, cd, vac), _slater_ket_ed(Ub_up, cd, vac)
    ed_hub = sum(
        U_site[i] * np.vdot(pa_dn, n_ops[i] @ pb_dn) * np.vdot(pa_up, n_ops[i] @ pb_up)
        for i in range(N)
    )
    assert abs(ed_hub) > 1e-2

    tr_dn = transition.slater_transition(jnp.asarray(Ua_dn), jnp.asarray(Ub_dn))
    tr_up = transition.slater_transition(jnp.asarray(Ua_up), jnp.asarray(Ub_up))
    assert abs(tr_dn.overlap) < 1e-14 and abs(tr_up.overlap) < 1e-14

    pred_hub = jax.jit(transition.slater_hubbard_interaction)(tr_dn, tr_up, jnp.asarray(U_site))
    assert_allclose(pred_hub, ed_hub, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Fermionic Paired HFB / Bogoliubov Pfaffian Engine Tests (N = 4)
# ---------------------------------------------------------------------------


def test_hfb_paired_general_and_singular_vs_fock_ed():
    """Verify paired HFB overlaps, 1-body BdG, 2-body density (normal + 2-QP + 4-QP singular) & grad vs Fock ED."""
    N = 4
    c, cd, vac = _fermion_fock_ops(N)
    C_ops = c + cd
    Cd_ops = cd + c

    rng = np.random.default_rng(707)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    B = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Za = 0.55 * (A - A.T)
    Zb = 0.55 * (B - B.T)

    Ua0, Va0 = transition.hfb_from_thouless(jnp.asarray(Za))
    Ub0, Vb0 = transition.hfb_from_thouless(jnp.asarray(Zb))

    Wa = jnp.block([[Ua0, Va0.conj()], [Va0, Ua0.conj()]])
    assert_allclose(Wa.conj().T @ Wa, jnp.eye(2 * N), atol=1e-13)

    Ca, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    Cb, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    Ua, Va = np.asarray(Ua0) @ Ca, np.asarray(Va0) @ Ca
    Ub_gen, Vb_gen = np.asarray(Ub0) @ Cb, np.asarray(Vb0) @ Cb

    Ub_2qp, Vb_2qp = Ua.copy(), Va.copy()
    Ub_2qp[:, :2] = Va[:, :2].conj()
    Vb_2qp[:, :2] = Ua[:, :2].conj()

    Ub_4qp, Vb_4qp = Va.conj().copy(), Ua.conj().copy()

    t_mat = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    t_mat = 0.5 * (t_mat + t_mat.conj().T)
    D_raw = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Delta = 0.5 * (D_raw - D_raw.T)
    H_bdg = np.block([[t_mat, Delta], [Delta.conj().T, -t_mat.T]])
    H1_ed = sum(0.5 * H_bdg[p, q] * (Cd_ops[p] @ C_ops[q]) for p in range(2 * N) for q in range(2 * N))

    V_mat = rng.normal(size=(N, N))
    V_mat = 0.5 * (V_mat + V_mat.T)
    H2_ed = sum(0.5 * V_mat[i, j] * (cd[i] @ cd[j] @ c[j] @ c[i]) for i in range(N) for j in range(N))

    H_bdg_j, V_j = jnp.asarray(H_bdg), jnp.asarray(V_mat)
    Ua_j, Va_j = jnp.asarray(Ua), jnp.asarray(Va)

    def eval_hfb_all(ub, vb):
        tr = transition.hfb_transition(Ua_j, Va_j, ub, vb)
        return tr, transition.hfb_1body(tr, H_bdg_j), transition.hfb_2body_density(tr, V_j)

    eval_hfb_jit = jax.jit(eval_hfb_all)
    pa = _hfb_ket_ed(Ua, Va, cd, vac)

    for name, (Ub, Vb), expect_S_zero, expect_1b_zero in [
        ("general_paired", (Ub_gen, Vb_gen), False, False),
        ("exact_2qp_orth", (Ub_2qp, Vb_2qp), True, False),
        ("exact_4qp_orth", (Ub_4qp, Vb_4qp), True, True),
    ]:
        pb = _hfb_ket_ed(Ub, Vb, cd, vac)
        tr, h1_pred, h2_pred = eval_hfb_jit(jnp.asarray(Ub), jnp.asarray(Vb))

        S_ed = np.vdot(pa, pb)
        W1_ed = np.array([[np.vdot(pa, C_ops[p] @ Cd_ops[q] @ pb) for q in range(2 * N)] for p in range(2 * N)])
        h1_ed = np.vdot(pa, H1_ed @ pb)
        h2_ed = np.vdot(pa, H2_ed @ pb)

        if expect_S_zero:
            assert abs(S_ed) < 1e-14 and abs(tr.overlap) < 1e-13
        else:
            assert abs(S_ed) > 1e-2
        if not expect_1b_zero:
            assert abs(h1_ed) > 1e-2
        assert abs(h2_ed) > 1e-2

        assert_allclose(tr.overlap, S_ed, atol=1e-13, err_msg=name)
        assert_allclose(tr.W1, W1_ed, atol=1e-13, err_msg=name)
        assert_allclose(h1_pred, h1_ed, atol=1e-13, err_msg=name)
        assert_allclose(h2_pred, h2_ed, atol=1e-12, err_msg=name)

        if not expect_S_zero:
            assert_allclose(tr.normalized_covariance(), W1_ed / S_ed, atol=1e-12)

    # Verify jax.grad at exact singular 2-QP pair against FD
    Vb_2qp_j = jnp.asarray(Vb_2qp)

    def hfb_sing_loss(ub_r, ub_i):
        tr_s = transition.hfb_transition(Ua_j, Va_j, ub_r + 1j * ub_i, Vb_2qp_j)
        return jnp.real(
            transition.hfb_1body(tr_s, H_bdg_j) + transition.hfb_2body_density(tr_s, V_j)
        )

    gr_s, gi_s = jax.jit(jax.grad(hfb_sing_loss, argnums=(0, 1)))(
        jnp.asarray(Ub_2qp.real), jnp.asarray(Ub_2qp.imag)
    )
    assert bool(jnp.all(jnp.isfinite(gr_s))) and bool(jnp.all(jnp.isfinite(gi_s)))
    fd_r_s = _fd_jacobian(jax.jit(jax.vmap(hfb_sing_loss, in_axes=(0, None))), Ub_2qp.real, jnp.asarray(Ub_2qp.imag))
    assert_allclose(gr_s, fd_r_s, atol=1e-8)

    # Verify jax.grad through hfb_from_thouless(Z) at both general Z and vacuum Z = 0 (compiled ONCE)
    def thouless_loss(zr, zi):
        Ub_t, Vb_t = transition.hfb_from_thouless(zr + 1j * zi)
        tr_t = transition.hfb_transition(Ua0, Va0, Ub_t, Vb_t)
        return jnp.real(
            tr_t.overlap
            + transition.hfb_1body(tr_t, H_bdg_j)
            + transition.hfb_2body_density(tr_t, V_j)
        )

    th_grad_jit = jax.jit(jax.grad(thouless_loss, argnums=(0, 1)))
    th_vmap_r = jax.jit(jax.vmap(thouless_loss, in_axes=(0, None)))
    for z_name, Z_test in [("general_Z", Zb), ("vacuum_Z0", np.zeros((N, N), dtype=np.complex128))]:
        gz_r, gz_i = th_grad_jit(jnp.asarray(Z_test.real), jnp.asarray(Z_test.imag))
        assert bool(jnp.all(jnp.isfinite(gz_r))) and bool(jnp.all(jnp.isfinite(gz_i)))
        fd_zr = _fd_jacobian(th_vmap_r, Z_test.real, jnp.asarray(Z_test.imag))
        assert_allclose(gz_r, fd_zr, atol=1e-8, err_msg=z_name)


# ---------------------------------------------------------------------------
# 4. Batched `jit` + `vmap` (Mixed Singular + Non-Singular) & Float32 Contracts
# ---------------------------------------------------------------------------


def test_mixed_singular_nonsingular_batch_jit_vmap_and_grad():
    """Verify jit+vmap+grad over batched (M, ...) branches mixing singular and non-singular pairs."""
    N, K = 4, 2
    rng = np.random.default_rng(808)

    # --- Bosons: batched (3,) ---
    d_a = jnp.asarray(rng.normal(scale=0.3, size=(3, 4)))
    d_b = jnp.asarray(rng.normal(scale=0.3, size=(3, 4)))
    I4 = jnp.broadcast_to(jnp.eye(4), (3, 4, 4))
    S_b, D_b, G_b = jax.jit(jax.vmap(transition.boson_transition_moments))(d_a, I4, d_b, I4)
    S_b2, D_b2, G_b2 = jax.jit(transition.boson_transition_moments)(d_a, I4, d_b, I4)
    assert_allclose(S_b, S_b2, atol=1e-14)
    assert_allclose(D_b, D_b2, atol=1e-14)
    assert_allclose(G_b, G_b2, atol=1e-14)

    # --- Slater: mixed batch [identical, non-orthogonal, rank-1 zero, rank-2 zero] ---
    Q, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    Q2, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    Ua_s = Q[:, [0, 1]]
    Ub_batch = jnp.asarray(np.stack([Ua_s, Q2[:, :K], Q[:, [0, 2]], Q[:, [2, 3]]], axis=0))
    Ua_batch = jnp.broadcast_to(jnp.asarray(Ua_s), Ub_batch.shape)
    V_mat = jnp.asarray(0.5 * (rng.normal(size=(N, N)) + rng.normal(size=(N, N)).T))
    h_mat = jnp.asarray(0.5 * (rng.normal(size=(N, N)) + rng.normal(size=(N, N)).T))

    def slater_batch_loss(ub_r, ub_i):
        trs = transition.slater_transition(Ua_batch, ub_r + 1j * ub_i)
        e1 = transition.slater_1body(trs, h_mat)
        e2 = transition.slater_2body_density(trs, V_mat)
        return jnp.sum(jnp.real(e1 + e2))

    val_s, (g_sr, g_si) = jax.jit(jax.value_and_grad(slater_batch_loss, argnums=(0, 1)))(
        Ub_batch.real, Ub_batch.imag
    )
    assert jnp.isfinite(val_s)
    assert bool(jnp.all(jnp.isfinite(g_sr))) and bool(jnp.all(jnp.isfinite(g_si)))

    # --- Paired HFB: mixed batch [non-singular, exact 2-QP singular, exact 4-QP singular] ---
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    B = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Ua_h, Va_h = transition.hfb_from_thouless(jnp.asarray(0.5 * (A - A.T)))
    Ub_h1, Vb_h1 = transition.hfb_from_thouless(jnp.asarray(0.5 * (B - B.T)))
    Ub_h2 = Ua_h.at[:, :2].set(Va_h[:, :2].conj())
    Vb_h2 = Va_h.at[:, :2].set(Ua_h[:, :2].conj())
    Ub_h3, Vb_h3 = Va_h.conj(), Ua_h.conj()

    Ua_hb = jnp.stack([Ua_h, Ua_h, Ua_h])
    Va_hb = jnp.stack([Va_h, Va_h, Va_h])
    Ub_hb = jnp.stack([Ub_h1, Ub_h2, Ub_h3])
    Vb_hb = jnp.stack([Vb_h1, Vb_h2, Vb_h3])

    def hfb_batch_loss(ub_r, ub_i, vb_r, vb_i):
        trs = jax.vmap(transition.hfb_transition)(
            Ua_hb, Va_hb, ub_r + 1j * ub_i, vb_r + 1j * vb_i
        )
        e2 = jax.vmap(lambda t: transition.hfb_2body_density(t, V_mat))(trs)
        return jnp.sum(jnp.real(trs.overlap + e2))

    val_h, grads_h = jax.jit(jax.value_and_grad(hfb_batch_loss, argnums=(0, 1, 2, 3)))(
        Ub_hb.real, Ub_hb.imag, Vb_hb.real, Vb_hb.imag
    )
    assert jnp.isfinite(val_h)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads_h)

    # Direct batched API matches vmap
    e2_h_direct = jax.jit(
        lambda: transition.hfb_2body_density(
            transition.hfb_transition(Ua_hb, Va_hb, Ub_hb, Vb_hb), V_mat
        )
    )()
    assert_allclose(
        jnp.sum(jnp.real(transition.hfb_transition(Ua_hb, Va_hb, Ub_hb, Vb_hb).overlap + e2_h_direct)),
        val_h,
        atol=1e-13,
    )


def test_float32_complex64_support():
    """Verify every core transition kernel runs cleanly in float32/complex64 under jit and grad."""
    with jax.enable_x64(False):
        da = jnp.array([0.3, -0.2, 0.1, 0.4], dtype=jnp.float32)
        db = jnp.array([-0.1, 0.25, -0.3, 0.2], dtype=jnp.float32)
        G = jnp.eye(4, dtype=jnp.float32)
        S, D, Gam = jax.jit(transition.boson_transition_moments)(da, G, db, G)
        assert S.dtype == jnp.complex64 and D.dtype == jnp.complex64 and Gam.dtype == jnp.complex64
        Sc, Dc, _ = jax.jit(transition.coherent_transition_moments)(da, db)
        assert Sc.dtype == jnp.complex64 and Dc.dtype == jnp.complex64
        assert_allclose(S, Sc, atol=1e-6)
        q = transition.boson_transition_quartic_diag(D, Gam)
        assert q.nn.dtype == jnp.complex64 and bool(jnp.all(jnp.isfinite(q.nn)))

        I4 = jnp.eye(4, dtype=jnp.complex64)
        Ua, Ub = I4[:, [0, 1]], I4[:, [0, 2]]
        V = jnp.ones((4, 4), dtype=jnp.float32) - jnp.eye(4, dtype=jnp.float32)

        def s_loss(ub_r):
            tr = transition.slater_transition(Ua, ub_r + 1j * Ub.imag)
            return jnp.real(transition.slater_2body_density(tr, V))

        val_s, grad_s = jax.jit(jax.value_and_grad(s_loss))(Ub.real)
        assert val_s.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(grad_s)))

        Z = jnp.array(
            [
                [0, 0.4 + 0.1j, 0.1, -0.2j],
                [-0.4 - 0.1j, 0, 0.2, 0.1j],
                [-0.1, -0.2, 0, 0.5],
                [0.2j, -0.1j, -0.5, 0],
            ],
            dtype=jnp.complex64,
        )
        Ua_h, Va_h = transition.hfb_from_thouless(Z)
        assert Ua_h.dtype == jnp.complex64 and Va_h.dtype == jnp.complex64
        Ub_h = Ua_h.at[:, :2].set(Va_h[:, :2].conj())
        Vb_h = Va_h.at[:, :2].set(Ua_h[:, :2].conj())

        def h_loss(ub_r):
            tr = transition.hfb_transition(Ua_h, Va_h, ub_r + 1j * Ub_h.imag, Vb_h)
            return jnp.real(transition.hfb_2body_density(tr, V))

        val_h, grad_h = jax.jit(jax.value_and_grad(h_loss))(Ub_h.real)
        assert val_h.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(grad_h)))


def test_batched_slater_fermix_fastpath_and_det_singular_ad():
    """Verify batched Slater fermix LU fast path + value_and_grad and det_and_adjugate/det_smooth singular 2nd/3rd AD."""
    from vargaussx.gaussian import pfaffian

    with jax.enable_x64():
        rng = np.random.default_rng(909)
        B, N, K = 8, 24, 12
        Q0, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
        U0 = Q0[:, :K]
        Ua = jnp.asarray(
            np.stack([np.linalg.qr(U0 + 0.05 * (rng.normal(size=(N, K)) + 1j * rng.normal(size=(N, K))))[0] for _ in range(B)])
        )
        Ub = jnp.asarray(
            np.stack([np.linalg.qr(U0 + 0.05 * (rng.normal(size=(N, K)) + 1j * rng.normal(size=(N, K))))[0] for _ in range(B)])
        )
        V = jnp.asarray(0.5 * (rng.normal(size=(N, N)) + rng.normal(size=(N, N)).T))
        tr = jax.jit(transition.slater_transition)(Ua, Ub)
        assert_allclose(tr.singular_vals, jnp.ones((B, K)), atol=1e-14)
        tr0_svd = transition._slater_transition_svd_one(Ua[0], Ub[0])
        assert_allclose(tr.overlap[0], tr0_svd.overlap, rtol=1e-12)
        assert_allclose(tr.rho_weighted[0], tr0_svd.rho_weighted, rtol=1e-12)

        def loss(ub_r, ub_i):
            t = transition.slater_transition(Ua, ub_r + 1j * ub_i)
            return jnp.sum(jnp.real(t.overlap + transition.slater_2body_density(t, V)))

        val, (gr, gi) = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))(Ub.real, Ub.imag)
        assert jnp.isfinite(val) and bool(jnp.all(jnp.isfinite(gr))) and bool(jnp.all(jnp.isfinite(gi)))

        # Shared det_and_adjugate / det_smooth exact 1st/2nd/3rd derivs at rank n-1 and n-2
        n_d = 4
        Ud, _ = np.linalg.qr(rng.normal(size=(n_d, n_d)) + 1j * rng.normal(size=(n_d, n_d)))
        Vd, _ = np.linalg.qr(rng.normal(size=(n_d, n_d)) + 1j * rng.normal(size=(n_d, n_d)))
        Xd = jnp.asarray(rng.normal(size=(n_d, n_d)) + 1j * rng.normal(size=(n_d, n_d)))
        Wd = jnp.asarray(rng.normal(size=(n_d, n_d)) + 1j * rng.normal(size=(n_d, n_d)))
        ts = np.array([0.0, 1.0, -1.0, 2.0, -2.0])
        V5 = np.vander(ts, 5, increasing=True)
        for s_vals in ([1.4, 0.9, 0.0, 0.7], [1.4, 0.0, 0.0, 0.7]):
            M0 = jnp.asarray(Ud @ np.diag(s_vals) @ Vd.conj().T)
            g_det = lambda t, _M=M0: pfaffian.det_smooth(_M + t * Xd)
            g_adj = lambda t, _M=M0: (lambda d, a: d + jnp.sum(Wd * a))(*pfaffian.det_and_adjugate(_M + t * Xd))
            d1 = jax.jvp(g_det, (0.0,), (1.0,))[1]
            d2 = jax.jvp(lambda s: jax.jvp(g_det, (s,), (1.0,))[1], (0.0,), (1.0,))[1]
            d3 = jax.jvp(lambda u: jax.jvp(lambda s: jax.jvp(g_det, (s,), (1.0,))[1], (u,), (1.0,))[1], (0.0,), (1.0,))[1]
            _, c1, c2, c3, _ = np.linalg.solve(V5, np.array([complex(jnp.linalg.det(M0 + float(t) * Xd)) for t in ts]))
            assert_allclose([d1, d2, d3], [c1, 2.0 * c2, 6.0 * c3], rtol=1e-10, atol=1e-11)
            ad1 = jax.jvp(g_adj, (0.0,), (1.0,))[1]
            ad2 = jax.jvp(lambda s: jax.jvp(g_adj, (s,), (1.0,))[1], (0.0,), (1.0,))[1]
            _, ac1, ac2, _, _ = np.linalg.solve(V5, np.array([complex(g_adj(float(t))) for t in ts]))
            assert_allclose([ad1, ad2], [ac1, 2.0 * ac2], rtol=1e-10, atol=1e-11)
