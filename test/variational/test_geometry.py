"""Golden Tests #2–4: Unified non-Kähler geometry, degenerate-ω AD, and thermal response."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import driver
from gaussianx.gaussian import bosons, fermions, overlap
from gaussianx.geometry import (
    PhasedState,
    TangentGeometry,
    berry_phase_rhs,
    eigh,
    expm,
    kahler_defect,
    masked_symplectic_solve,
    project_flow,
    safe_svd,
    so_matrix_log,
    symmetric_function,
)
from gaussianx.observable import tangent as obs_tangent
from gaussianx.operator import Harmonic
from gaussianx.vqs import BosonGaussian


def test_svd_qr_retry_and_batched_tangent(monkeypatch):
    """A failed member must leave a finite, oriented SVD of the whole batch."""
    svd = jnp.linalg.svd

    def failed(a, **kwargs):
        u, s, vh = svd(a, **kwargs)
        return u, s.at[1, 0].set(jnp.nan), vh

    with jax.enable_x64():
        a = jnp.array([[[1., 0.], [0., 1.], [0., 0.]],
                       [[2., -1.], [.5, 1.], [0., .1]]], dtype=jnp.complex128)
        a = a.at[1, 1, 0].add(.3j)
        monkeypatch.setattr(jnp.linalg, "svd", failed)
        u, s, vh = jax.jit(lambda x: safe_svd(x))(a)
        np.testing.assert_allclose((u * s[:, None]) @ vh, a, rtol=0, atol=2.e-14)
        # The squared Frobenius norm is smooth even at the repeated pair.
        tangent = jax.grad(lambda x: jnp.sum(safe_svd(x)[1]**2))(a)
        np.testing.assert_allclose(tangent, 2*a.conj(), rtol=0, atol=2.e-13)


def test_eigh_of_a_zero_matrix(monkeypatch):
    """Zero matrices never reach the solver, which on a GPU can return NaN for them."""
    solver = jnp.linalg.eigh

    def failing(a):
        values, vectors = solver(a)
        return jnp.where(jnp.any(a != 0, axis=(-2, -1))[..., None], values, jnp.nan), vectors

    with jax.enable_x64():
        monkeypatch.setattr(jnp.linalg, "eigh", failing)
        monkeypatch.setattr(jnp.linalg, "eigvalsh", lambda a: failing(a)[0])
        n = 5
        A = jnp.stack((jnp.zeros((n, n)), jnp.diag(jnp.array([3.0, 0.0, -1.0, 2.0, 0.0])))).astype(complex)
        values, vectors = jax.jit(eigh)(A)
        np.testing.assert_array_equal(values, [[0.0] * n, [-1.0, 0.0, 0.0, 2.0, 3.0]])
        np.testing.assert_allclose((vectors * values[:, None]) @ vectors.conj().mT, A, atol=1e-15)
        np.testing.assert_allclose(jax.grad(lambda a: eigh(a)[0].sum())(A[0].real), np.eye(n), atol=1e-15)
        # Functions with a zero eigenproblem at a physical point.
        zero, eye = jnp.zeros((2 * n, 2 * n)), jnp.eye(2 * n)
        np.testing.assert_allclose(fermions.thermal_covariance(zero), eye / 2, atol=1e-15)
        np.testing.assert_allclose(bosons.pure_squeezing_gf(zero), jnp.zeros((2, 2 * n, 2 * n)), atol=1e-15)
        np.testing.assert_allclose(overlap.continuous_logdet(eye), 0.0, atol=1e-15)
        np.testing.assert_allclose(so_matrix_log(eye), zero, atol=1e-15)


def test_eigh_repeats_matrices_that_fail(monkeypatch):
    """In single precision a GPU returns a few matrices as NaN. Derivatives must not touch that attempt."""
    solver = jnp.linalg.eigh

    def failing(a):
        values, vectors = solver(a)
        factor = jnp.where(a[..., 0, 0] == 2, jnp.nan, 1)  # in the derivatives as well
        return factor[..., None] * values, factor[..., None, None] * vectors

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert eigh(jnp.zeros((2, 0, 0), jnp.float32))[0].shape == (2, 0)
    monkeypatch.setattr(jnp.linalg, "eigh", failing)
    A, V, W = np.random.default_rng(0).normal(size=(3, 3, 4, 4)).astype(np.float32)
    A, V, W = (x + x.mT for x in (A, V, W))
    A[1, 0, 0] = 2

    def cube(a):
        values, vectors = eigh(a)
        return (vectors * values[..., None, :] ** 3) @ vectors.mT

    def derivatives(f):
        gradient = jax.grad(lambda a: jnp.sum(W * f(a)))
        return f(A), gradient(A), jax.jvp(gradient, (A,), (V,))[1]

    expected = derivatives(lambda a: a @ a @ a)
    for f in (cube, jax.vmap(cube)):
        for x, y in zip(derivatives(f), expected, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-5 * np.abs(y).max())


def test_exponentials_of_a_batch():
    """Matrices of any norm agree with their eigendecomposition, alone and in a common batch."""
    rng = np.random.default_rng(5)
    norms = np.array([0, 0.01, 0.2, 0.7, 1.7, 4, 10.6, 300])[:, None, None]
    with jax.enable_x64():
        H, E, W = (x + 1j * y for x, y in rng.normal(size=(3, 2, len(norms), 4, 4)))
        H = H + H.conj().mT
        H = H * norms / np.linalg.norm(H, 1, axis=(1, 2), keepdims=True)
        energies, vectors = np.linalg.eigh(H)
        exact = (vectors * np.exp(-1j * energies)[:, None]) @ vectors.conj().mT
        X = jnp.asarray(-1j * H)
        error = np.finfo(float).eps * (20 + 4 * norms)
        for result in (expm(X), jax.vmap(expm)(X), jnp.stack([expm(x) for x in X])):
            np.testing.assert_array_less(np.abs(result - exact), np.broadcast_to(error, exact.shape))

        # The upper-right block of exp([[X, E], [0, X]]) is the derivative of exp(X) in the direction E.
        block = expm(jnp.block([[X, E], [jnp.zeros_like(X), X]]))[:, :4, 4:]
        np.testing.assert_allclose(jax.jvp(expm, (X,), (jnp.asarray(E),))[1], block, atol=1e-12)
        cotangent = jax.vjp(expm, X)[1](jnp.asarray(W))[0]
        np.testing.assert_allclose(jnp.sum(cotangent * E), jnp.sum(W * block), rtol=1e-12)
        assert jnp.isnan(expm(1e6 * jnp.eye(2))).all()


def test_non_kahler_signs_example6_constraints_and_berry():
    """Golden Test #2: Signs, coordinate-invariant kahler_defect, Ex. 6 Fig. 4, constraints & Berry."""
    # 1. Bloch sphere sign dictionary + coordinate invariance of kahler_defect under A ∈ GL(2).
    theta = 1.1
    g_bloch = 0.5 * jnp.diag(jnp.array([1.0, jnp.sin(theta) ** 2]))
    w_bloch = 0.5 * jnp.array([[0.0, jnp.sin(theta)], [-jnp.sin(theta), 0.0]])
    geom_b = TangentGeometry(g_bloch, w_bloch)
    J_b = geom_b.complex_structure()
    np.testing.assert_allclose(J_b @ J_b, -jnp.eye(2), atol=1e-14)
    assert float(geom_b.kahler_defect()) < 1e-14

    # Non-Kähler 2D metric (Example 6: g = cosh(2r) I, omega = [[0, 1], [-1, 0]], c = sech(2r)).
    r = 0.35
    g_ex6 = jnp.cosh(2.0 * r) * jnp.eye(2)
    w_ex6 = jnp.array([[0.0, 1.0], [-1.0, 0.0]])
    A_gl = jnp.array([[1.7, -0.6], [0.4, 0.85]])
    def_raw = kahler_defect(g_ex6, w_ex6)
    def_xform = kahler_defect(A_gl.T @ g_ex6 @ A_gl, A_gl.T @ w_ex6 @ A_gl)
    expected_def = 1.0 - (1.0 / np.cosh(2.0 * r)) ** 2
    np.testing.assert_allclose(def_raw, expected_def, rtol=1e-13)
    np.testing.assert_allclose(def_xform, def_raw, rtol=1e-13)

    # 2. 2004.01015 Example 6 / Fig. 4: Lagrangian (conserves E) vs McLachlan (drifts E, smaller error)
    #    vs Kählerized (collapses for r > 0), and the driver's strict TypeError on missing Tier 2
    phi0 = 0.3
    eps1, eps2 = 1.0, 2.0
    c1 = 0.5 * ((eps1 + eps2) + (eps1 - eps2) * np.cos(phi0))
    c2 = 0.5 * ((eps1 + eps2) - (eps1 - eps2) * np.cos(phi0))
    c3 = 0.5 * (eps1 - eps2) * np.sin(phi0)
    H_mode = jnp.array([[c1, c3], [c3, c2]])
    H_4 = jnp.block([[H_mode, jnp.zeros((2, 2))], [jnp.zeros((2, 2)), H_mode]])
    sigma4 = jnp.block([[jnp.zeros((2, 2)), jnp.eye(2)], [-jnp.eye(2), jnp.zeros((2, 2))]])
    cr, sr = jnp.cosh(r), jnp.sinh(r)
    T_emb = jnp.array([[cr, 0.0], [-sr, 0.0], [0.0, cr], [0.0, sr]])

    @jax.tree_util.register_dataclass
    @dataclass(frozen=True, eq=False)
    class Ex6State:
        zt: jax.Array
        sector = "ex6"

        def tangent_geometry(self):
            return TangentGeometry(T_emb.T @ T_emb, T_emb.T @ sigma4 @ T_emb)

        def imaginary_force(self, H):
            z = T_emb @ self.zt
            # Exact 2 Im<V_mu|H|psi> = T_emb^T sigma4 H_4 z for coherent embedding z = (q1, q2, p1, p2)
            return T_emb.T @ sigma4 @ (H_4 @ z)

        def berry_connection(self):
            # Position-gauge Berry connection A_mu = 0.5 * z^T sigma4 (d_mu z) -> A = 0.5 * T^T sigma4^T T zt
            return 0.5 * (T_emb.T @ sigma4.T @ T_emb) @ self.zt

    @jax.tree_util.register_dataclass
    @dataclass(frozen=True, eq=False)
    class Ex6Ham:
        H4: jax.Array
        sector = "ex6"

        def energy(self, st):
            z = T_emb @ st.zt
            return 0.5 * (z @ self.H4 @ z)

    @jax.tree_util.register_dataclass
    @dataclass(frozen=True, eq=False)
    class Ex6NoTier2:
        zt: jax.Array
        sector = "ex6"

        def tangent_geometry(self):
            return TangentGeometry(T_emb.T @ T_emb, T_emb.T @ sigma4 @ T_emb)

    H_ex6 = Ex6Ham(H_4)
    st0 = Ex6State(jnp.array([1.0, 0.4]))

    # Strict TypeError on missing Tier-2 imaginary_force:
    try:
        driver.RealTime(H_ex6, Ex6NoTier2(st0.zt), dt=0.01, principle="mclachlan")
    except TypeError:
        pass
    else:
        raise AssertionError("McLachlan driver must reject states without imaginary_force().")
    try:
        project_flow(st0.tangent_geometry(), jnp.array([1.0, 0.0]), principle="mclachlan")
    except TypeError:
        pass
    else:
        raise AssertionError("project_flow(principle='mclachlan') must require f_im.")

    # Compare trajectories: Lagrangian conserves E; McLachlan drifts in E with smaller instantaneous error
    dt, n_steps = 0.01, 40
    st_lag = driver.RealTime(H_ex6, st0, dt=dt, principle="lagrangian").run(n_steps)
    st_mcl = driver.RealTime(H_ex6, st0, dt=dt, principle="mclachlan").run(n_steps)
    st_kah = driver.RealTime(H_ex6, st0, dt=dt, principle="kahlerized").run(n_steps)
    E0 = float(H_ex6.energy(st0))
    assert abs(float(H_ex6.energy(st_lag)) - E0) < 1e-11
    assert abs(float(H_ex6.energy(st_mcl)) - E0) > 1e-3  # non-Kähler McLachlan drifts in E
    # Kählerized collapses because c_1 = sech(2r) < 1
    np.testing.assert_allclose(st_kah.zt, st0.zt, atol=1e-14)
    # Instantaneous Hilbert-space projection residual ||(-i H psi) - V xdot||^2: McLachlan strictly < Lagrangian
    z0 = T_emb @ st0.zt
    dE0 = jax.grad(lambda zt: H_ex6.energy(Ex6State(zt)))(st0.zt)
    v_lag = project_flow(st0.tangent_geometry(), dE0, principle="lagrangian")
    v_mcl = project_flow(st0.tangent_geometry(), dE0, principle="mclachlan", f_im=st0.imaginary_force(H_ex6))
    # Exact coherent velocity in full 4D phase space is z_dot_exact = sigma4 H_4 z0, metric = I_4
    zdot_exact = sigma4 @ (H_4 @ z0)
    err_lag = float(jnp.linalg.norm(zdot_exact - T_emb @ v_lag))
    err_mcl = float(jnp.linalg.norm(zdot_exact - T_emb @ v_mcl))
    assert err_mcl < err_lag - 1e-3

    # 3. Conserved-quantity projector on a 4D non-Kähler manifold preserves both A(x) and E(x).
    rng = np.random.default_rng(2)
    M_rand = rng.normal(size=(4, 4))
    g4 = jnp.asarray(M_rand.T @ M_rand + 0.5 * np.eye(4))
    W_rand = rng.normal(size=(4, 4))
    W_skew = 0.2 * (W_rand - W_rand.T)
    w4 = jnp.asarray(W_skew)
    dE4 = jnp.asarray(rng.normal(size=4))
    dA4 = jnp.asarray(rng.normal(size=(4, 1)))
    f_im4 = jnp.asarray(rng.normal(size=4))
    geom4 = TangentGeometry(g4, w4)
    v4_lag = project_flow(geom4, dE4, principle="lagrangian", constraints=dA4)
    v4_mcl = project_flow(geom4, dE4, principle="mclachlan", f_im=f_im4, constraints=dA4)
    v4_ite = project_flow(geom4, dE4, principle="imaginary_time", constraints=dA4)
    assert abs(float(dA4[:, 0] @ v4_lag)) < 1e-13
    assert abs(float(dE4 @ v4_lag)) < 1e-13
    assert abs(float(dA4[:, 0] @ v4_mcl)) < 1e-13
    assert abs(float(dA4[:, 0] @ v4_ite)) < 1e-13

    # 4. Berry phase gauge invariance under |psi(x)> -> e^{i chi(x)} |psi(x)> + moving gauge connection.
    def chi(zt):
        return 0.37 * zt[0] ** 2 - 0.51 * zt[0] * zt[1] + 0.22 * zt[1]

    phased_end = driver.RealTime(H_ex6, st0, dt=0.01, principle="lagrangian", track_phase=True).run(20)
    assert isinstance(phased_end, PhasedState)
    # Check gauge covariance on instantaneous phase rate:
    xdot0 = v_lag
    A0 = st0.berry_connection()
    dchi0 = jax.grad(chi)(st0.zt)
    # Under |psi'> = e^{i chi} |psi>, A' = A + dchi, so phi_dot' + dchi . xdot == phi_dot
    rate_orig = berry_phase_rhs(A0, xdot0, H_ex6.energy(st0), gauge_connection=0.17)
    rate_gauge = berry_phase_rhs(A0 + dchi0, xdot0, H_ex6.energy(st0), gauge_connection=0.17)
    np.testing.assert_allclose(rate_gauge + jnp.dot(dchi0, xdot0), rate_orig, atol=1e-14)


def test_degenerate_omega_and_safe_svd_golub_pereyra_ad():
    """Golden Test #3: Degenerate ω (c=1e-4, dE ∉ im ω) + paired skew-SV jacfwd/grad (zero NaN)."""
    # Build 3D degenerate ω (rank 2, ker ω = 1D) with non-orthogonal metric g and c = 1e-4,
    # and embed into 4D with a 1D ker(g) redundant direction
    c_val = 1e-4
    # In orthonormal basis, omega_tilde has singular values (c_val, c_val, 0).
    w_orth = jnp.array([[0.0, c_val, 0.0], [-c_val, 0.0, 0.0], [0.0, 0.0, 0.0]])
    # Non-orthogonal metric transformation B ∈ GL(3) coupling T_bar and ker(omega):
    B = jnp.array([[1.2, 0.4, -0.5], [0.1, 0.9, 0.6], [-0.3, 0.2, 1.1]])
    g3 = B.T @ B
    w3 = B.T @ w_orth @ B
    # Choose dE with a large component along ker(omega) (dE ∉ im ω)
    dE3 = jnp.array([0.7, -1.1, 2.3])

    geom3 = TangentGeometry(g3, w3)
    x_svd = geom3.solve_symplectic(-dE3)
    # In the orthonormal frame y = B x the solution is pinv(w_orth) acting on B^-T (-dE).
    x_ref = np.linalg.solve(B, np.linalg.pinv(w_orth) @ np.linalg.solve(B.T, -dE3))
    np.testing.assert_allclose(x_svd, x_ref, rtol=1e-11, atol=1e-12)
    # Exact energy conservation (conditioning-aware scaled residual) even when dE ∉ im ω:
    assert abs(float(dE3 @ x_svd)) < 1e-14 * float(jnp.linalg.norm(dE3) * jnp.linalg.norm(x_svd))
    # Coordinate invariance under GL(3):
    Q_gl = jnp.array([[0.8, 0.5, -0.2], [-0.3, 1.3, 0.4], [0.6, -0.4, 0.9]])
    x_gl = TangentGeometry(Q_gl.T @ g3 @ Q_gl, Q_gl.T @ w3 @ Q_gl).solve_symplectic(-(Q_gl.T @ dE3))
    np.testing.assert_allclose(Q_gl @ x_gl, x_svd, rtol=1e-11, atol=1e-12)

    # Redundant 4D chart with ker(g) ≠ 0:
    E_emb = jnp.array([[1.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, -0.3], [0.0, 0.0, 1.0, 0.2]])
    g4 = E_emb.T @ g3 @ E_emb
    w4 = E_emb.T @ w3 @ E_emb
    dE4 = E_emb.T @ dE3
    x4 = TangentGeometry(g4, w4).solve_symplectic(-dE4)
    np.testing.assert_allclose(E_emb @ x4, x_svd, rtol=1e-11, atol=1e-12)

    # Critical AD TEST: paired skew singular values (s1 == s2 == c_val) + zero SV under jacfwd & grad
    def skew_from_t(t):
        # 4x4 skew matrix with paired singular values (1 + 0.3 t, 1 + 0.3 t, 0.4 - 0.1 t, 0.4 - 0.1 t)
        a = 1.0 + 0.3 * t
        b = 0.4 - 0.1 * t
        return jnp.array(
            [[0.0, a, 0.2 * t, 0.0], [-a, 0.0, 0.0, 0.2 * t], [-0.2 * t, 0.0, 0.0, b], [0.0, -0.2 * t, -b, 0.0]]
        )

    # 1. safe_svd forward + reverse AD on exact paired skew SVs (raw jnp.linalg.svd NaNs here).
    _, dS_fwd = jax.jvp(lambda t: safe_svd(skew_from_t(t))[1], (0.0,), (1.0,))
    g_svd_rev = jax.grad(lambda t: jnp.sum(safe_svd(skew_from_t(t))[1] ** 2))(jnp.asarray(0.0))
    assert jnp.all(jnp.isfinite(dS_fwd)) and jnp.isfinite(g_svd_rev)
    np.testing.assert_allclose(dS_fwd, jnp.array([0.3, 0.3, -0.1, -0.1]), rtol=1e-10, atol=1e-11)

    # 2. Golub–Pereyra masked_symplectic_solve jacfwd & grad (with both g(t) and w(t) varying and ker(w) != 0).
    def symp_fn(t):
        gt = g3 + 0.15 * t * jnp.array([[1.0, -0.2, 0.3], [-0.2, 0.7, 0.1], [0.3, 0.1, 1.3]])
        wt = (1.0 + 0.4 * t) * w3
        bt = -dE3 + t * jnp.array([0.2, -0.3, 0.5])
        return masked_symplectic_solve(gt, wt, bt, 1e-12, 1e-12)

    dx_fwd = jax.jacfwd(symp_fn)(jnp.asarray(0.0))
    g_rev = jax.grad(lambda t: jnp.sum(symp_fn(t) * jnp.array([0.3, -0.7, 0.5])))(jnp.asarray(0.0))
    eps = 1e-6
    dx_fd = (symp_fn(eps) - symp_fn(-eps)) / (2.0 * eps)
    assert jnp.all(jnp.isfinite(dx_fwd)) and jnp.isfinite(g_rev)
    np.testing.assert_allclose(dx_fwd, dx_fd, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(g_rev, jnp.dot(dx_fwd, jnp.array([0.3, -0.7, 0.5])), rtol=1e-10)

    # 3. Also test jit + vmap with zero host syncs
    batch_fn = jax.jit(jax.vmap(symp_fn))
    out_batch = batch_fn(jnp.array([0.0, 0.1, -0.2]))
    assert out_batch.shape == (3, 3) and jnp.all(jnp.isfinite(out_batch))


def test_fixed_ancilla_flow_of_a_mixed_qubit():
    """For rho = (1 + r Z) / 2 and H = X / 2, rotations of the purification give dr_x/dtau = -r^2 and not -1."""
    r = 0.6
    g_fix = jnp.array([[0.5]])
    dE_th = jnp.array([0.5 * r])
    th_dot_fix = project_flow(TangentGeometry(g_fix, jnp.zeros((1, 1))), dE_th, principle="imaginary_time")
    r_dot_x_fix = r * th_dot_fix[0]
    np.testing.assert_allclose(r_dot_x_fix, -(r**2), atol=1e-14)


def test_matrix_function_derivative_at_degenerate_eigenvalues():
    """The derivative of -A log A at A = 1 / 2 is -(1 + log(1 / 2)) times the perturbation."""

    def neg_xlogx(p):
        return -p * jnp.log(p)

    A0 = 0.5 * jnp.eye(4)
    D1 = jnp.array(
        [[0.1, 0.2, -0.1, 0.0], [0.2, -0.1, 0.3, 0.05], [-0.1, 0.3, 0.0, -0.2], [0.0, 0.05, -0.2, 0.1]]
    )
    val_dk, d1_dk = jax.jvp(
        lambda t: jnp.trace(symmetric_function(neg_xlogx, A0 + t * D1)[1]), (0.0,), (1.0,)
    )
    np.testing.assert_allclose(d1_dk, -(np.log(0.5) + 1.0) * jnp.trace(D1), rtol=1e-13)
    g_dk = jax.grad(lambda A: jnp.trace(symmetric_function(neg_xlogx, A)[1]))(A0)
    assert jnp.all(jnp.isfinite(g_dk))
    np.testing.assert_allclose(g_dk, -(np.log(0.5) + 1.0) * jnp.eye(4), rtol=1e-13)
    _, dM_dk = jax.jvp(lambda A: symmetric_function(neg_xlogx, A)[1], (A0,), (D1,))
    np.testing.assert_allclose(dM_dk, -(np.log(0.5) + 1.0) * D1, rtol=1e-13)


def test_matrix_function_derivative_with_degenerate_levels_at_zero():
    """The four-site ring has two zero modes, which `eigh` returns as unequal rounding errors."""
    with jax.enable_x64():
        ring = jnp.roll(jnp.eye(4), 1, 0) + jnp.roll(jnp.eye(4), -1, 0)
        noise = np.random.default_rng(8).normal(size=(4, 4))
        step = jnp.asarray(noise + noise.T)
        value = lambda e: symmetric_function(lambda x: jnp.exp(-x), ring + e * step)[1]
        derivative = jax.jvp(value, (0.0,), (1.0,))[1]
        np.testing.assert_allclose(derivative, (value(1e-5) - value(-1e-5)) / 2e-5, atol=1e-7)


def test_a_distant_level_does_not_merge_resolved_ones():
    """The gap of 20 stays resolved in single precision next to a level at 1e7."""
    e = jnp.array([-10, 10, 1e7], jnp.float32)
    step = jnp.zeros((3, 3), jnp.float32).at[0, 1].set(1).at[1, 0].set(1)
    f = lambda A: symmetric_function(lambda x: jax.nn.sigmoid(-x), A)[1]
    derivative = jax.jvp(f, (jnp.diag(e),), (step,))[1][0, 1]
    np.testing.assert_allclose(derivative, -np.tanh(5) / 20, rtol=1e-4)


def test_susceptibility_of_degenerate_oscillators():
    """The response of x to a kick of x has the Laplace transform and the spectral sum of the linearized flow."""
    omega0 = 1.5
    H_harm = Harmonic(omega0 * jnp.eye(4))
    gs = BosonGaussian.vacuum(2)
    lin = obs_tangent.linearize(H_harm, gs)
    modes = lin.modes()
    cov_x0 = BosonGaussian(jnp.array([1.0, 0.0, 0.0, 0.0]), jnp.zeros((4, 4)))
    w_resp = lin.response_weights(modes, cov_x0)
    z_grid = jnp.array([0.7 + 0.25j, 1.5 + 0.3j, 2.4 + 0.2j])
    chi_freq = lin.susceptibility(cov_x0, cov_x0, z_grid)
    dt_k = 0.002
    eps_k = 1e-6
    kick_dir = gs.real_time_rhs(
        type("_Kick", (), {"sector": "boson", "energy": lambda self, s: s.Delta_R[0]})()
    )
    st_kicked = BosonGaussian(gs.Delta_R + eps_k * kick_dir.Delta_R, gs.Gamma_b)
    n_k = 4000
    _, x0_t = driver.RealTime(H_harm, st_kicked, dt=dt_k).trajectory(
        n_k, lambda s, H, s0: (s.Delta_R[0] - gs.Delta_R[0]) / eps_k
    )
    ts = jnp.arange(n_k + 1) * dt_k
    # Trapezoidal transform of the kicked trajectory; Im z makes the cut at t = 8 negligible.
    z_check = 1.1 + 1.8j
    integrand = jnp.exp(1j * z_check * ts) * x0_t
    chi_time = dt_k * (jnp.sum(integrand) - 0.5 * (integrand[0] + integrand[-1]))
    chi_direct = lin.susceptibility(cov_x0, cov_x0, z_check)
    np.testing.assert_allclose(chi_direct, chi_time, rtol=1e-4, atol=1e-4)
    # chi(z) = sum_n 2 omega_n W_n / (z^2 - omega_n^2)
    chi_spectral = jnp.sum(
        (2.0 * modes.frequencies.real * w_resp)[:, None]
        / (z_grid[None, :] ** 2 - modes.frequencies.real[:, None] ** 2),
        axis=0,
    )
    np.testing.assert_allclose(chi_freq, chi_spectral, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(jnp.sum(w_resp), 1.0, rtol=1e-12)


def test_so_matrix_log_preserves_near_pi_and_mixed_pi_rotations():
    """Near-pi rotations retain their skew part while exact -1 eigenspaces pair into pi blocks."""
    from jax.scipy.linalg import expm

    def rot2(theta: float) -> np.ndarray:
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    for eps in (1e-6, 1e-9, 1e-12, 0.0):
        O2 = jnp.asarray(rot2(np.pi - eps))
        L2 = so_matrix_log(O2)
        np.testing.assert_allclose(L2 + L2.T, 0.0, atol=1e-14)
        np.testing.assert_allclose(expm(L2), O2, atol=1e-13)

    rng = np.random.default_rng(17)
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    blk = np.zeros((6, 6))
    blk[0:2, 0:2] = rot2(np.pi)
    blk[2:4, 2:4] = rot2(np.pi - 1e-9)
    blk[4:6, 4:6] = rot2(0.7)
    O6 = jnp.asarray(Q @ blk @ Q.T)
    L6 = so_matrix_log(O6)
    np.testing.assert_allclose(L6 + L6.T, 0.0, atol=1e-14)
    np.testing.assert_allclose(expm(L6), O6, atol=1e-13)

    # Integer rotation matrix promotes to floating point instead of truncating pi to 3.
    L_int = so_matrix_log(jnp.array([[-1, 0], [0, -1]], dtype=jnp.int32))
    assert jnp.issubdtype(L_int.dtype, jnp.floating)
    np.testing.assert_allclose(expm(L_int), -jnp.eye(2), atol=1e-14)
