"""Fock-space ED verification of Layer-0 bi-Gaussian transition engines (`gaussian/transition.py`).

Covers overlaps and one- and two-body matrix elements of bosonic, Slater determinant and
paired (HFB, Bogoliubov) kets with their derivatives, also for orthogonal kets, `jax.vmap`
against batch axes, and single precision.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import fock
from gaussianx.gaussian import overlap, transition
from gaussianx.operator import Harmonic, QuadraticFermion, contraction, fermion_quadratic_word, fermion_spin_exchange_word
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
# 2. Spinor Hubbard kernel for Slater determinants
# ---------------------------------------------------------------------------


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
    tr = transition.slater_transition(jnp.asarray(Ua), jnp.asarray(Ub))
    S, nn = tr.overlap, transition.slater_wick(tr, pair_density, degree=2)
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

        # Frames of shapes (B, 1, 2N, K) and (1, C, 2N, K), of which only the singular pairs are extrapolated.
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
        vacuum = jnp.zeros((2, 2 * n, 0), dtype=jnp.complex128)
        tr = transition.slater_transition(vacuum, vacuum)
        n_q = transition.slater_wick(tr, lambda G: jnp.diagonal(G) + 1.0)
        assert_allclose(tr.overlap, jnp.ones(2, dtype=jnp.complex128), atol=1e-15)
        assert_allclose(n_q, jnp.ones((2, 2 * n), dtype=jnp.complex128), atol=1e-15)


# ---------------------------------------------------------------------------
# 3. Paired (HFB, Bogoliubov) kets
# ---------------------------------------------------------------------------


def _paired_kets():
    """One paired ket of three sites with two spins, and four kets of which zero to three pairs are orthogonal to it."""
    rng = np.random.default_rng(707)

    def cnormal():
        return rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))

    angle = np.array([0.4, 0.7, 0.9])
    others = np.where(np.arange(3) < np.arange(4)[:, None], angle - np.pi / 2, [0.2, -0.3, 1.1])
    pair = np.kron(np.eye(3), [[0, 1], [-1, 0]])
    W, C, D = (np.linalg.qr(cnormal())[0] for _ in range(3))

    def ket(angle, gauge):
        angle = np.repeat(angle, 2, axis=-1)[..., None, :]
        return W * np.cos(angle) @ gauge, W.conj() * np.sin(angle) @ pair.T @ gauge

    return rng, cnormal, ket(angle, C), ket(others, D)


def test_second_derivatives_of_paired_contractions_with_orthogonal_pairs():
    r"""Rotations of both kets give $d^m/dt^m\, \langle a|e^{iAt} O e^{-iBt}|b\rangle$, a commutator series in Fock space."""
    rng, cnormal, (Ua, Va), (Ub, Vb) = _paired_kets()
    space = fock.FermionFock(6)
    A, B, h, D = (cnormal() for _ in range(4))
    # Traceless generators leave the phase of the kets, which is fixed relative to the vacuum.
    A, B = (x / 4 - np.trace(x) / 24 * np.eye(6) for x in (A + A.conj().T, B + B.conj().T))
    bdg = np.block([[h + h.conj().T, D - D.T], [(D - D.T).conj().T, -(h + h.conj().T).T]])
    V, J = (x + x.T for x in (rng.normal(size=(6, 6)), rng.normal(size=(3, 3))))
    exchange = fermion_spin_exchange_word(jnp.asarray(J))

    c, cd = (np.asarray(x) for x in space.fermion_ops())
    C, C_dag, number = np.concatenate((c, cd)), np.concatenate((cd, c)), cd @ c
    operators = {
        "overlap": np.eye(space.dim),
        "one-body matrix": C[:, None] @ C_dag,
        "one-body": np.asarray(fock.to_dense(QuadraticFermion(jnp.asarray(bdg)), space)),
        "density interaction": np.einsum("ij,iab,jbc->ac", V, number, number) / 2 - np.einsum("ii,iab->ab", V, number) / 2,
        "spin exchange": np.asarray(fock.to_dense(exchange, space)),
        "pair product": cd[0] @ cd[1] @ c[5] @ c[2] + 2 * np.eye(space.dim),
    }
    A_fock, B_fock = (np.asarray(fock.to_dense(fermion_quadratic_word(jnp.asarray(x)), space)) for x in (A, B))
    bra = np.asarray(fock.state_vector(HFBKet(jnp.asarray(Ua), jnp.asarray(Va)), space)).conj()
    kets = np.stack([fock.state_vector(HFBKet(*x), space) for x in zip(jnp.asarray(Ub), jnp.asarray(Vb))])

    def pair_product(R):  # <C C^dagger> holds <c c^dagger>, <c c>, <c^dagger c^dagger> and <c^dagger c>
        number, pairs, created = R[6:, 6:], R[:6, 6:], R[6:, :6]
        return 2 + created[0, 1] * pairs[5, 2] - number[0, 5] * number[1, 2] + number[0, 2] * number[1, 5]

    def contractions(t):
        turn_a, turn_b = (expm(-1j * t * jnp.asarray(x)) for x in (A, B))
        a, b = HFBKet(turn_a @ Ua, turn_a.conj() @ Va), HFBKet(turn_b @ Ub, turn_b.conj() @ Vb)
        tr = transition.hfb_transition(a.U, a.V, b.U, b.V)
        return {
            "overlap": tr.overlap,
            "one-body matrix": tr.W1,
            "one-body": transition.hfb_1body(tr, bdg),
            "density interaction": transition.hfb_2body_density(tr, V),
            "spin exchange": contraction.matrix_element(exchange, a, b),
            "pair product": transition.hfb_wick(tr, pair_product),
        }

    def slope(f):
        return lambda t: jax.jvp(f, (t,), (1.0,))[1]

    orders = jax.jit(lambda t: [f(t) for f in (contractions, slope(contractions), slope(slope(contractions)))])(0.0)
    for order, values in enumerate(orders):
        for name, value in values.items():
            expected = np.einsum("a,...ab,mb->m...", bra, operators[name], kets)
            assert_allclose(value, expected, atol=1e-11, err_msg=f"{name}, derivative {order}")
            operators[name] = 1j * (A_fock @ operators[name] - operators[name] @ B_fock)


def test_gradient_through_the_thouless_chart():
    """Reverse mode through `hfb_from_thouless` agrees with finite differences, also at the vacuum."""
    rng, cnormal, (Ua, Va), _ = _paired_kets()
    V = rng.normal(size=(6, 6))

    @jax.jit
    @jax.vmap
    def loss(x):
        tr = transition.hfb_transition(Ua, Va, *transition.hfb_from_thouless(x[0] + 1j * x[1]))
        return jnp.real(tr.overlap + jnp.sum(tr.W1[6:, 6:]) + transition.hfb_2body_density(tr, V + V.T))

    Z = np.stack([cnormal() / 2, np.zeros((6, 6))])
    x = np.stack([Z.real, Z.imag], axis=1)
    direction = rng.normal(size=x.shape)
    gradient = jax.jit(jax.grad(lambda x: loss(x).sum()))(jnp.asarray(x))
    difference = (loss(x + 1e-6 * direction) - loss(x - 1e-6 * direction)) / 2e-6
    assert_allclose(jnp.sum(gradient * direction, axis=(1, 2, 3)), difference, atol=1e-8)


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
# 4. Batches and single precision
# ---------------------------------------------------------------------------


def test_vmap_agrees_with_batch_axes():
    """Under `jax.vmap` both branches of a conditional are evaluated, for the same values and gradients."""
    rng, cnormal, (Ua, Va), paired_kets = _paired_kets()
    V = rng.normal(size=(6, 6))
    Q = np.linalg.qr(cnormal())[0]
    slater_kets = np.where(np.arange(3) < np.arange(4)[:, None, None], Q[:, 3:], Q[:, :3])

    def paired(ket):
        tr = transition.hfb_transition(Ua, Va, *ket)
        return jnp.real(tr.overlap + transition.hfb_2body_density(tr, V + V.T))

    def slater(ket):
        tr = transition.slater_transition(jnp.asarray(Q[:, :3]), ket)
        return jnp.real(tr.overlap + transition.slater_2body_density(tr, V + V.T))

    for f, kets in ((paired, paired_kets), (slater, slater_kets)):
        kets = jax.tree.map(jnp.asarray, kets)
        batched, mapped = (jax.jit(jax.value_and_grad(lambda x: g(x).sum()))(kets) for g in (f, jax.vmap(f)))
        jax.tree.map(partial(assert_allclose, atol=1e-11), mapped, batched)


@pytest.mark.parametrize("x64", [False, True])
def test_single_precision_is_kept(x64):
    """Kernels of single-precision kets, here orthogonal ones, return single precision also with x64 enabled."""
    with jax.enable_x64(x64):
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
