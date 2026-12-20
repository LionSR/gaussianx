"""Fock-space ED verification of Layer-0 bi-Gaussian transition engines (`gaussian/transition.py`).

Verifies bosonic, Slater determinant, and paired HFB / Bogoliubov transition
overlaps, 1-body and 2-body matrix elements, exact rank-1/rank-2/rank-4 zero
overlaps, `jax.grad` vs finite differences, mixed singular+nonsingular `jit(vmap)`,
and `float32`/`complex64` composability.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import fock
from gaussianx.gaussian import overlap, pfaffian, transition
from gaussianx.operator import Harmonic, OperatorWord, QuadraticFermion, fermion_quadratic_word
from gaussianx.vqs import BosonGaussian, BosonKet, HFBKet, SlaterKet


def _boson_cov(X, K):
    X, K = np.asarray(X, dtype=np.float64), np.asarray(K, dtype=np.float64)
    return np.block([[X, X @ K], [K @ X, np.linalg.inv(X) + K @ X @ K]])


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
    """Transition moments and normalized quadratic and quartic matrix elements of two squeezed states."""
    n_max = 10
    sp_b = fock.BosonFock(2, n_max)
    b_j, bd_j = sp_b.boson_ops()
    x_j, p_j = sp_b.quadrature_ops()
    b_ops, bd_ops = [np.asarray(x) for x in b_j], [np.asarray(x) for x in bd_j]
    n_ops = [bd_ops[i] @ b_ops[i] for i in range(2)]
    R_ops = [np.asarray(x) for x in x_j] + [np.asarray(x) for x in p_j]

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

    da_j, Ga_j = jnp.asarray(Delta_a), jnp.asarray(Gamma_a)
    db_j, Gb_j = jnp.asarray(Delta_b), jnp.asarray(Gamma_b)

    psi_a = np.asarray(fock.state_vector(BosonKet(BosonGaussian(da_j, Ga_j), phase_a), sp_b))
    psi_b = np.asarray(fock.state_vector(BosonKet(BosonGaussian(db_j, Gb_j), phase_b), sp_b))

    S_ab, Delta_ab, Gamma_ab = jax.jit(transition.boson_transition_moments)(
        da_j, Ga_j, db_j, Gb_j, phase_a, phase_b
    )

    S_ref = overlap.amplitude(da_j, Ga_j, db_j, Gb_j, phase_a, phase_b)
    assert_allclose(S_ab, S_ref, rtol=1e-14, atol=1e-15)
    S_ed = np.vdot(psi_a, psi_b)
    assert_allclose(S_ab, S_ed, atol=1e-5)

    Delta_ed = np.array([np.vdot(psi_a, R_ops[i] @ psi_b) / S_ed for i in range(4)])
    assert_allclose(Delta_ab, Delta_ed, atol=1e-5)

    dR_ops = [R_ops[i] - Delta_ed[i] * np.eye(n_max**2) for i in range(4)]
    Gamma_ed = np.zeros((4, 4), dtype=np.complex128)
    for i in range(4):
        for j in range(4):
            Gamma_ed[i, j] = (
                0.5 * np.vdot(psi_a, (dR_ops[i] @ dR_ops[j] + dR_ops[j] @ dR_ops[i]) @ psi_b) / S_ed
            )
    assert_allclose(Gamma_ab, Gamma_ed, atol=1e-5)

    # Complex symplectic purity identity & swap Hermiticity
    sigma = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    assert_allclose(np.asarray(Gamma_ab) @ sigma @ np.asarray(Gamma_ab), sigma, atol=1e-13)

    S_ba, Delta_ba, Gamma_ba = jax.jit(transition.boson_transition_moments)(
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
    H_quad_ed = np.asarray(
        fock.to_dense(Harmonic(jnp.asarray(h_quad), jnp.asarray(d_lin), const), sp_b)
    )
    quad_ed = np.vdot(psi_a, H_quad_ed @ psi_b) / S_ed
    quad_pred = transition.boson_transition_quadratic(
        Delta_ab, Gamma_ab, jnp.asarray(h_quad), jnp.asarray(d_lin), const
    )
    assert_allclose(quad_pred, quad_ed, atol=1e-5)

    # Quartic diagonal Wick contractions: n_i, n_i(n_i - 1), n_i n_j
    qdiag = jax.jit(transition.boson_transition_quartic_diag)(Delta_ab, Gamma_ab)
    n_ed = np.array([np.vdot(psi_a, n_ops[i] @ psi_b) / S_ed for i in range(2)])
    npair_ed = np.array(
        [np.vdot(psi_a, (bd_ops[i] @ bd_ops[i] @ b_ops[i] @ b_ops[i]) @ psi_b) / S_ed for i in range(2)]
    )
    nn_ed = np.array(
        [[np.vdot(psi_a, (n_ops[i] @ n_ops[j]) @ psi_b) / S_ed for j in range(2)] for i in range(2)]
    )
    assert_allclose(qdiag.n, n_ed, atol=1e-5)
    assert_allclose(qdiag.n_n_minus_1, npair_ed, atol=1e-5)
    assert_allclose(qdiag.nn, nn_ed, atol=1e-5)


def test_coherent_transition_is_the_vacuum_covariance_case():
    da_j, db_j = jnp.array([0.42, -0.31, 0.28, -0.37]), jnp.array([-0.25, 0.38, -0.19, 0.34])
    phase_a, phase_b = 0.73, -1.12
    I4 = jnp.eye(4)
    Sc, Dc, Gc = jax.jit(transition.coherent_transition_moments)(da_j, db_j, phase_a, phase_b)
    Sg, Dg, Gg = jax.jit(transition.boson_transition_moments)(da_j, I4, db_j, I4, phase_a, phase_b)
    assert_allclose(Sc, Sg, rtol=1e-14, atol=1e-15)
    assert_allclose(Dc, Dg, rtol=1e-14, atol=1e-15)
    assert_allclose(Gc, Gg, rtol=1e-14, atol=1e-15)


def test_boson_transition_gradient():
    """Reverse-mode derivatives of <a|b> and <a|H|b> in the ket displacement match finite differences."""
    rng = np.random.default_rng(17)
    da_j = jnp.array([0.42, -0.31, 0.28, -0.37])
    Ga_j = jnp.asarray(_boson_cov([[1.22, 0.19], [0.19, 0.88]], [[0.21, -0.14], [-0.14, -0.18]]))
    Delta_b = np.array([-0.25, 0.38, -0.19, 0.34])
    Gb_j = jnp.asarray(_boson_cov([[0.86, -0.15], [-0.15, 1.18]], [[-0.17, 0.22], [0.22, 0.13]]))
    phase_a, phase_b, const = 0.73, -1.12, 0.63
    h_raw = rng.normal(size=(4, 4))
    h_quad_j, d_lin_j = jnp.asarray(0.5 * (h_raw + h_raw.T)), jnp.asarray(rng.normal(size=4))

    def eval_vec(db):
        S, D, G = transition.boson_transition_moments(da_j, Ga_j, db, Gb_j, phase_a, phase_b)
        q = transition.boson_transition_quartic_diag(D, G)
        H_ab = S * (
            transition.boson_transition_quadratic(D, G, h_quad_j, d_lin_j, const)
            + 0.4 * jnp.sum(q.n_n_minus_1)
            + 0.25 * q.nn[0, 1]
        )
        return jnp.array([jnp.real(S), jnp.imag(S), jnp.real(H_ab), jnp.imag(H_ab)])

    jac_ad = jax.jit(jax.jacrev(eval_vec))(jnp.asarray(Delta_b))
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
    sp_f = fock.FermionFock(N)
    c_j, cd_j = sp_f.fermion_ops()
    c, cd = [np.asarray(x) for x in c_j], [np.asarray(x) for x in cd_j]
    H1 = np.asarray(fock.to_dense(fermion_quadratic_word(jnp.asarray(h)), sp_f))
    H2d = sum(0.5 * V[i, j] * (cd[i] @ cd[j] @ c[j] @ c[i]) for i in range(N) for j in range(N))
    H2g = np.asarray(fock.to_dense(OperatorWord("fermion_2body_general", "fermion", jnp.asarray(V4)), sp_f))
    return sp_f, h, V, V4, H1, H2d, H2g


def test_slater_general_identical_rank1_and_rank2_vs_fock_ed():
    """Verify non-orthogonal, identical (a==b), rank-1 (1p-1h), and rank-2 (2p-2h) Slater transitions & grads vs Fock ED."""
    N, K = 4, 2
    sp_f, h, V, V4, H1, H2d, H2g = _build_slater_operators(N, seed=101)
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
    pa = np.asarray(fock.state_vector(SlaterKet(Ua_j), sp_f))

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
        pb = np.asarray(fock.state_vector(SlaterKet(jnp.asarray(Ub)), sp_f))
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
    sp_f = fock.FermionFock(N)
    n_ops = [np.asarray(x) for x in sp_f.number_ops()]
    rng = np.random.default_rng(606)
    Q_dn, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    Q_up, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))

    Ua_dn, Ub_dn = Q_dn[:, [0, 1]], Q_dn[:, [0, 2]]
    Ua_up, Ub_up = Q_up[:, [0, 1]], Q_up[:, [1, 3]]
    U_site = np.array([1.2, -0.7, 2.3, 0.9])

    pa_dn = np.asarray(fock.state_vector(SlaterKet(jnp.asarray(Ua_dn)), sp_f))
    pb_dn = np.asarray(fock.state_vector(SlaterKet(jnp.asarray(Ub_dn)), sp_f))
    pa_up = np.asarray(fock.state_vector(SlaterKet(jnp.asarray(Ua_up)), sp_f))
    pb_up = np.asarray(fock.state_vector(SlaterKet(jnp.asarray(Ub_up)), sp_f))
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


@pytest.mark.parametrize("rank_deficiency", [0, 1, 2])
def test_spinor_hubbard_and_wick_densities_at_zero_overlap(rank_deficiency):
    """Spinor Hubbard elements, their derivative and pair densities match Fock space, also at S_ab = 0."""
    n_sites, n_occ = 3, 3
    rng = np.random.default_rng(11)
    h = rng.normal(size=(n_sites, n_sites))
    h = h + h.T
    U_site = np.array([2.5, 1.0, 4.0])
    sp_f = fock.FermionFock(2 * n_sites, n_occ)
    n_ops = [np.asarray(x) for x in sp_f.number_ops()]
    H_dense = np.asarray(fock.to_dense(fermion_quadratic_word(jnp.asarray(np.kron(np.eye(2), h))), sp_f)) + sum(
        U_site[i] * n_ops[i] @ n_ops[n_sites + i] for i in range(n_sites)
    )
    Q, _ = np.linalg.qr(rng.normal(size=(2 * n_sites, 2 * n_sites)) + 1j * rng.normal(size=(2 * n_sites, 2 * n_sites)))
    Ua = Q[:, :n_occ]
    Ub = Q[:, :n_occ].copy()
    Ub[:, :rank_deficiency] = Q[:, n_occ : n_occ + rank_deficiency]  # orthogonal to Ua: S_ab = 0
    if rank_deficiency == 0:
        Ub = np.linalg.qr(Ub + 0.3 * rng.normal(size=Ub.shape))[0]
    dU = rng.normal(size=Ub.shape) + 1j * rng.normal(size=Ub.shape)
    psi_a = np.asarray(fock.state_vector(SlaterKet(jnp.asarray(Ua)), sp_f))

    def frame(t):
        return Ub + t * dU  # not orthonormal off t = 0; both sides use the same frame

    def exact(t):
        return np.vdot(psi_a, H_dense @ np.asarray(fock.state_vector(SlaterKet(jnp.asarray(frame(t))), sp_f)))

    def kernel(t):
        _, h_ab = transition.slater_spinor_hubbard(jnp.asarray(Ua), jnp.asarray(frame(t)), jnp.asarray(h), U_site)
        return jnp.stack([h_ab.real, h_ab.imag])

    assert_allclose(complex(*kernel(0.0)), exact(0.0), atol=1e-12)
    d_exact = (exact(1e-6) - exact(-1e-6)) / 2e-6
    assert_allclose(complex(*jax.jacfwd(kernel)(0.0)), d_exact, atol=1e-7)
    assert_allclose(complex(*jax.jacrev(kernel)(0.0)), d_exact, atol=1e-7)

    def pair_density(G):
        n = jnp.diagonal(G)
        return jnp.outer(n, n) + jnp.diag(n) - G.T * G  # <n_p n_q>

    psi_b = np.asarray(fock.state_vector(SlaterKet(jnp.asarray(Ub)), sp_f))
    S, nn = transition.slater_quadratic_transition(jnp.asarray(Ua), jnp.asarray(Ub), pair_density)
    nn_exact = np.array([[np.vdot(psi_a, n_p @ n_q @ psi_b) for n_q in n_ops] for n_p in n_ops])
    assert_allclose(S, np.vdot(psi_a, psi_b), atol=1e-14)
    assert np.abs(nn_exact).max() > 1e-2
    assert_allclose(nn, nn_exact, atol=1e-13)


def test_spinor_hubbard_batched_mixed_singular_gradient_and_edges():
    """Batched mixed well-conditioned/singular spinor Hubbard contractions match single pairs and finite differences."""
    with jax.enable_x64():
        rng = np.random.default_rng(29)
        n, k = 3, 3
        h = rng.normal(size=(n, n))
        h = jnp.asarray(0.5 * (h + h.T))
        u_site = jnp.array([2.5, 1.0, 3.5])

        # Unbroadcast (B, 1, 2N, K) vs (1, C, 2N, K) with size = 100 > 64 so gathered singular groups run.
        B, C = 5, 20
        bras = np.stack(
            [np.linalg.qr(rng.normal(size=(2 * n, k)) + 1j * rng.normal(size=(2 * n, k)))[0] for _ in range(B)]
        )
        kets = np.stack(
            [np.linalg.qr(rng.normal(size=(2 * n, k)) + 1j * rng.normal(size=(2 * n, k)))[0] for _ in range(C)]
        )
        # Inject rank-1, rank-2, near-singular (cond > 1e5), and a singular last slot (B - 1, C - 1).
        for bi, ki, rdef in [(0, 3, 1), (2, 11, 2), (B - 1, C - 1, 1)]:
            proj_orth = np.eye(2 * n) - bras[bi] @ bras[bi].conj().T
            tmp = kets[ki].copy()
            for col in range(rdef):
                tmp[:, col] = proj_orth @ tmp[:, col]
            kets[ki] = np.linalg.qr(tmp)[0]
        proj_orth = np.eye(2 * n) - bras[1] @ bras[1].conj().T
        orth_vec = proj_orth @ kets[7][:, 0]
        orth_vec /= np.linalg.norm(orth_vec)
        near = bras[1].copy()
        near[:, 0] = 1e-6 * bras[1][:, 0] + np.sqrt(1.0 - 1e-12) * orth_vec
        kets[7] = np.linalg.qr(near)[0]

        bras_j, kets_j = jnp.asarray(bras), jnp.asarray(kets)
        S_b, E_b = transition.slater_spinor_hubbard(bras_j[:, None], kets_j[None, :], h, u_site)
        for bi, ki in [(0, 0), (0, 3), (1, 7), (2, 11), (B - 1, C - 1)]:
            s1, e1 = transition.slater_spinor_hubbard(bras_j[bi], kets_j[ki], h, u_site)
            assert_allclose(S_b[bi, ki], s1, atol=1e-13)
            assert_allclose(E_b[bi, ki], e1, atol=1e-12)

        w = jnp.asarray(rng.normal(size=(B, C)) + 1j * rng.normal(size=(B, C)))
        da = jnp.asarray(rng.normal(size=bras.shape) + 1j * rng.normal(size=bras.shape))
        db = jnp.asarray(rng.normal(size=kets.shape) + 1j * rng.normal(size=kets.shape))

        def scalar_loss(t):
            s_t, e_t = transition.slater_spinor_hubbard((bras_j + t * da)[:, None], (kets_j + t * db)[None, :], h, u_site)
            return jnp.real(jnp.sum(w * (e_t + 0.4 * s_t)))

        _, g_ad = jax.value_and_grad(scalar_loss)(0.0)
        g_fd = (scalar_loss(1e-6) - scalar_loss(-1e-6)) / 2e-6
        assert_allclose(g_ad, g_fd, rtol=1e-7, atol=1e-7)

        # Empty batch and vacuum (N_occ = 0) edges.
        s_emp, e_emp = transition.slater_spinor_hubbard(
            jnp.zeros((0, 2 * n, k), dtype=jnp.complex128), jnp.zeros((0, 2 * n, k), dtype=jnp.complex128), h, u_site
        )
        assert s_emp.shape == (0,) and e_emp.shape == (0,)
        s_vac, e_vac = transition.slater_spinor_hubbard(
            jnp.zeros((2, 2 * n, 0), dtype=jnp.complex128), jnp.zeros((2, 2 * n, 0), dtype=jnp.complex128), h, u_site
        )
        assert_allclose(s_vac, jnp.ones(2, dtype=jnp.complex128), atol=1e-15)
        assert_allclose(e_vac, jnp.zeros(2, dtype=jnp.complex128), atol=1e-15)
        s_q, n_q = transition.slater_quadratic_transition(
            jnp.zeros((2, 2 * n, 0), dtype=jnp.complex128),
            jnp.zeros((2, 2 * n, 0), dtype=jnp.complex128),
            lambda G: jnp.diagonal(G) + 1.0,
        )
        assert_allclose(s_q, jnp.ones(2, dtype=jnp.complex128), atol=1e-15)
        assert_allclose(n_q, jnp.ones((2, 2 * n), dtype=jnp.complex128), atol=1e-15)


# ---------------------------------------------------------------------------
# 3. Fermionic Paired HFB / Bogoliubov Pfaffian Engine Tests (N = 4)
# ---------------------------------------------------------------------------


def test_hfb_paired_general_and_singular_vs_fock_ed():
    """Overlaps, one-body and density matrix elements of kets zero, two and four quasiparticles apart."""
    N = 4
    sp_f = fock.FermionFock(N)
    c_j, cd_j = sp_f.fermion_ops()
    c, cd = [np.asarray(x) for x in c_j], [np.asarray(x) for x in cd_j]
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
    H1_ed = np.asarray(fock.to_dense(QuadraticFermion(jnp.asarray(H_bdg)), sp_f))

    V_mat = rng.normal(size=(N, N))
    V_mat = 0.5 * (V_mat + V_mat.T)
    H2_ed = sum(0.5 * V_mat[i, j] * (cd[i] @ cd[j] @ c[j] @ c[i]) for i in range(N) for j in range(N))

    H_bdg_j, V_j = jnp.asarray(H_bdg), jnp.asarray(V_mat)
    Ua_j, Va_j = jnp.asarray(Ua), jnp.asarray(Va)

    def eval_hfb_all(ub, vb):
        tr = transition.hfb_transition(Ua_j, Va_j, ub, vb)
        return tr, transition.hfb_1body(tr, H_bdg_j), transition.hfb_2body_density(tr, V_j)

    eval_hfb_jit = jax.jit(eval_hfb_all)
    pa = np.asarray(fock.state_vector(HFBKet(Ua_j, Va_j), sp_f))

    for name, (Ub, Vb), expect_S_zero, expect_1b_zero in [
        ("general_paired", (Ub_gen, Vb_gen), False, False),
        ("exact_2qp_orth", (Ub_2qp, Vb_2qp), True, False),
        ("exact_4qp_orth", (Ub_4qp, Vb_4qp), True, True),
    ]:
        pb = np.asarray(fock.state_vector(HFBKet(jnp.asarray(Ub), jnp.asarray(Vb)), sp_f))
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


def test_hfb_gradients_at_orthogonal_kets():
    """Derivatives at a pair of kets two quasiparticles apart, and through the Thouless chart at its origin."""
    N = 4
    rng = np.random.default_rng(707)
    Z = 0.55 * np.stack([A - A.T for A in rng.normal(size=(2, N, N)) + 1j * rng.normal(size=(2, N, N))])
    Ua_j, Va_j = transition.hfb_from_thouless(jnp.asarray(Z[0]))
    Ub_2qp = np.asarray(Ua_j.at[:, :2].set(Va_j[:, :2].conj()))
    Vb_2qp_j = Va_j.at[:, :2].set(Ua_j[:, :2].conj())
    t_mat, Delta = (rng.normal(size=(2, N, N)) + 1j * rng.normal(size=(2, N, N))) / 2
    t_mat, Delta = t_mat + t_mat.conj().T, Delta - Delta.T
    H_bdg_j = jnp.asarray(np.block([[t_mat, Delta], [Delta.conj().T, -t_mat.T]]))
    V_mat = rng.normal(size=(N, N))
    V_j = jnp.asarray(0.5 * (V_mat + V_mat.T))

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

    def thouless_loss(zr, zi):
        Ub_t, Vb_t = transition.hfb_from_thouless(zr + 1j * zi)
        tr_t = transition.hfb_transition(Ua_j, Va_j, Ub_t, Vb_t)
        return jnp.real(
            tr_t.overlap
            + transition.hfb_1body(tr_t, H_bdg_j)
            + transition.hfb_2body_density(tr_t, V_j)
        )

    th_grad_jit = jax.jit(jax.grad(thouless_loss, argnums=(0, 1)))
    th_vmap_r = jax.jit(jax.vmap(thouless_loss, in_axes=(0, None)))
    for z_name, Z_test in [("general_Z", Z[1]), ("vacuum_Z0", np.zeros((N, N), dtype=np.complex128))]:
        gz_r, gz_i = th_grad_jit(jnp.asarray(Z_test.real), jnp.asarray(Z_test.imag))
        assert bool(jnp.all(jnp.isfinite(gz_r))) and bool(jnp.all(jnp.isfinite(gz_i)))
        fd_zr = _fd_jacobian(th_vmap_r, Z_test.real, jnp.asarray(Z_test.imag))
        assert_allclose(gz_r, fd_zr, atol=1e-8, err_msg=z_name)


@pytest.mark.parametrize("u", [1e-11, 0.0])
def test_hfb_energy_and_gradient_with_a_nearly_filled_pair(u):
    """A ket almost orthogonal to the vacuum has unit norm and the energy and derivative of its one-body density."""
    n = 4
    rng = np.random.default_rng(5)

    def cnormal():
        return rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))

    D, C = np.linalg.qr(cnormal())[0], np.linalg.qr(cnormal())[0]
    s = np.array([u, u, 0.6, 0.6])
    J = np.kron(np.eye(2), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    U = jnp.asarray(D @ np.diag(s) @ C.conj().T)
    V = jnp.asarray(D.conj() @ (np.sqrt(1.0 - s**2)[:, None] * J) @ C.conj().T)
    h, A, G = cnormal(), cnormal(), rng.normal(size=(n, n))
    h, W = h + h.conj().T, G + G.T
    # Tangent of the unitary rotation generated by a hopping and a pairing term.
    dU = 1j * h @ U + (A - A.T) @ V
    dV = (A - A.T).conj() @ U - 1j * h.conj() @ V

    def transition_energy(U, V):
        tr = transition.hfb_transition(U, V, U, V)
        e = jnp.sum(h * tr.W1[n:, n:]) + transition.hfb_2body_density(tr, W)
        return jnp.real(e / tr.overlap)

    def wick_energy(U, V):
        rho, kappa, kappa_d = V @ V.conj().T, U @ V.conj().T, V @ U.conj().T
        occ = jnp.diagonal(rho)
        pair = jnp.outer(occ, occ) - rho * rho.T - kappa_d * kappa
        return jnp.real(jnp.sum(h * rho) + 0.5 * jnp.sum(W * pair))

    assert_allclose(transition.hfb_transition(U, V, U, V).overlap, 1.0, atol=1e-13)
    e, de = jax.jvp(transition_energy, (U, V), (dU, dV))
    e_ref, de_ref = jax.jvp(wick_energy, (U, V), (dU, dV))
    assert_allclose(e, e_ref, atol=1e-12)
    assert_allclose(de, de_ref, atol=1e-11)
    gU, gV = jax.grad(transition_energy, argnums=(0, 1))(U, V)
    assert_allclose(jnp.real(jnp.sum(gU * dU + gV * dV)), de_ref, atol=1e-11)


# ---------------------------------------------------------------------------
# 4. Batched `jit` + `vmap` (Mixed Singular + Non-Singular) & Float32 Contracts
# ---------------------------------------------------------------------------


def test_mixed_singular_nonsingular_batch_jit_vmap_and_grad():
    """Verify jit+vmap+grad over batched (M, ...) branches mixing singular and non-singular pairs."""
    N, K = 4, 2
    rng = np.random.default_rng(808)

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

    overlap_h, e2_h = jax.jit(
        lambda ub, vb: (
            (pair := transition.hfb_transition(Ua_hb, Va_hb, ub, vb)).overlap,
            transition.hfb_2body_density(pair, V_mat),
        )
    )(Ub_hb, Vb_hb)
    assert_allclose(jnp.sum(jnp.real(overlap_h + e2_h)), val_h, atol=1e-13)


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


def test_determinant_derivatives_of_singular_matrices():
    """Along a line the 4 x 4 determinant is a quartic, whose coefficients give its derivatives at any rank."""
    with jax.enable_x64():
        rng = np.random.default_rng(909)
        n_d = 4
        Ud, _ = np.linalg.qr(rng.normal(size=(n_d, n_d)) + 1j * rng.normal(size=(n_d, n_d)))
        Vd, _ = np.linalg.qr(rng.normal(size=(n_d, n_d)) + 1j * rng.normal(size=(n_d, n_d)))
        Xd = jnp.asarray(rng.normal(size=(n_d, n_d)) + 1j * rng.normal(size=(n_d, n_d)))
        Wd = jnp.asarray(rng.normal(size=(n_d, n_d)) + 1j * rng.normal(size=(n_d, n_d)))
        ts = np.array([0.0, 1.0, -1.0, 2.0, -2.0])
        V5 = np.vander(ts, 5, increasing=True)

        def with_adjugate(M):
            d, a = pfaffian.det_and_adjugate(M)
            return d + jnp.sum(Wd * a)

        def derivatives(f, order):
            @jax.jit
            def evaluate(M):
                line = [lambda t: f(M + t * Xd)]
                for _ in range(order):
                    line.append(lambda t, g=line[-1]: jax.jvp(g, (t,), (1.0,))[1])
                return jax.vmap(line[0])(jnp.asarray(ts)), jnp.array([g(0.0) for g in line[1:]])

            return evaluate

        for evaluate in (derivatives(pfaffian.det_smooth, 3), derivatives(with_adjugate, 2)):
            for s_vals in ([1.4, 0.9, 0.0, 0.7], [1.4, 0.0, 0.0, 0.7]):
                values, forward = evaluate(jnp.asarray(Ud @ np.diag(s_vals) @ Vd.conj().T))
                taylor = np.linalg.solve(V5, values)[1:] * np.array([1.0, 2.0, 6.0, 24.0])
                assert_allclose(forward, taylor[: len(forward)], rtol=1e-10, atol=1e-11)
