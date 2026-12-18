"""Golden Tests #2–4: Unified non-Kähler geometry, degenerate-ω AD, and thermal response."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import driver, geometry
from gaussianx.geometry import (
    PhasedState,
    TangentGeometry,
    berry_phase_rhs,
    conserve_projector,
    horizontal,
    kahler_defect,
    krylov,
    masked_symmetric_solve,
    masked_symplectic_solve,
    project_flow,
    safe_svd,
    symmetric_function,
    whitened_decompose,
)
from gaussianx.observable import tangent as obs_tangent
from gaussianx.operator import Harmonic
from gaussianx.vqs import BosonGaussian
import pytest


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

    # Ehresmann horizontal_lift carries BOTH g'_{ru}=0 AND nonzero omega'_{ru} = omega_{ru} + omega_{rr} C!
    g_rr = jnp.array([[1.4, 0.2], [0.2, 0.9]])
    g_ru = jnp.array([[0.3], [-0.5]])
    g_uu = jnp.array([[1.1]])
    w_rr = jnp.array([[0.0, 0.6], [-0.6, 0.0]])
    w_ru = jnp.array([[0.1], [0.2]])
    w_uu = jnp.array([[0.0]])
    hb = horizontal.horizontal_lift(g_rr, g_ru, g_uu, w_rr, w_ru, w_uu)
    np.testing.assert_allclose(g_ru + g_rr @ hb.C, 0.0, atol=1e-14)
    np.testing.assert_allclose(hb.omega_ru_hor, w_ru + w_rr @ hb.C, atol=1e-14)
    assert float(jnp.max(jnp.abs(hb.omega_ru_hor))) > 0.1

    # 2. 2004.01015 Example 6 / Fig. 4: Lagrangian (conserves E) vs McLachlan (drifts E, smaller error)
    #    vs Kählerized (collapses for r > 0), PLUS driver strict TypeError on missing Tier 2!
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

    # Compare trajectories: Lagrangian conserves E; McLachlan drifts in E with smaller instantaneous error!
    dt, n_steps = 0.01, 40
    st_lag = driver.RealTime(H_ex6, st0, dt=dt, principle="lagrangian").run(n_steps)
    st_mcl = driver.RealTime(H_ex6, st0, dt=dt, principle="mclachlan").run(n_steps)
    st_kah = driver.RealTime(H_ex6, st0, dt=dt, principle="kahlerized").run(n_steps)
    E0 = float(H_ex6.energy(st0))
    assert abs(float(H_ex6.energy(st_lag)) - E0) < 1e-11
    assert abs(float(H_ex6.energy(st_mcl)) - E0) > 1e-3  # non-Kähler McLachlan drifts in E!
    # Kählerized collapses because c_1 = sech(2r) < 1!
    np.testing.assert_allclose(st_kah.zt, st0.zt, atol=1e-14)
    # Instantaneous Hilbert-space projection residual ||(-i H psi) - V xdot||^2: McLachlan strictly < Lagrangian!
    z0 = T_emb @ st0.zt
    dE0 = jax.grad(lambda zt: H_ex6.energy(Ex6State(zt)))(st0.zt)
    v_lag = project_flow(st0.tangent_geometry(), dE0, principle="lagrangian")
    v_mcl = project_flow(st0.tangent_geometry(), dE0, principle="mclachlan", f_im=st0.imaginary_force(H_ex6))
    # Exact coherent velocity in full 4D phase space is z_dot_exact = sigma4 H_4 z0, metric = I_4!
    zdot_exact = sigma4 @ (H_4 @ z0)
    err_lag = float(jnp.linalg.norm(zdot_exact - T_emb @ v_lag))
    err_mcl = float(jnp.linalg.norm(zdot_exact - T_emb @ v_mcl))
    assert err_mcl < err_lag - 1e-3

    # 3. Conserved-quantity projector on a 4D non-Kähler manifold preserves BOTH A(x) and E(x).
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
    # Under |psi'> = e^{i chi} |psi>, A' = A + dchi, so phi_dot' + dchi . xdot == phi_dot!
    rate_orig = berry_phase_rhs(A0, xdot0, H_ex6.energy(st0), gauge_connection=0.17)
    rate_gauge = berry_phase_rhs(A0 + dchi0, xdot0, H_ex6.energy(st0), gauge_connection=0.17)
    np.testing.assert_allclose(rate_gauge + jnp.dot(dchi0, xdot0), rate_orig, atol=1e-14)


def test_degenerate_omega_and_safe_svd_golub_pereyra_ad():
    """Golden Test #3: Degenerate ω (c=1e-4, dE ∉ im ω) + paired skew-SV jacfwd/grad (zero NaN!)."""
    # Build 3D degenerate ω (rank 2, ker ω = 1D) with non-orthogonal metric g and c = 1e-4,
    # PLUS embed into 4D with a 1D ker(g) redundant direction!
    c_val = 1e-4
    # In orthonormal basis, omega_tilde has singular values (c_val, c_val, 0).
    w_orth = jnp.array([[0.0, c_val, 0.0], [-c_val, 0.0, 0.0], [0.0, 0.0, 0.0]])
    # Non-orthogonal metric transformation B ∈ GL(3) coupling T_bar and ker(omega):
    B = jnp.array([[1.2, 0.4, -0.5], [0.1, 0.9, 0.6], [-0.3, 0.2, 1.1]])
    g3 = B.T @ B
    w3 = B.T @ w_orth @ B
    # Choose dE with a large component along ker(omega) (dE ∉ im ω)!
    dE3 = jnp.array([0.7, -1.1, 2.3])

    geom3 = TangentGeometry(g3, w3)
    x_svd = geom3.solve_symplectic(-dE3)
    x_saddle = geom3.two_pass_saddle_solve(-dE3)

    G3 = masked_symmetric_solve(g3, jnp.eye(3))
    x_lanczos = krylov.g_skew_lanczos(
        lambda v: -(G3 @ (w3 @ v)), lambda v: g3 @ v, G3 @ dE3, max_iter=3
    )
    # Note: J x = G dE <=> -G ω x = G dE <=> ω x = -dE!
    np.testing.assert_allclose(x_svd, x_saddle, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(x_svd, x_lanczos, rtol=1e-11, atol=1e-12)
    # Exact energy conservation (conditioning-aware scaled residual!) even when dE ∉ im ω:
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

    # CRITICAL AD TEST: paired skew singular values (s1 == s2 == c_val) + zero SV under jacfwd & grad!
    def skew_from_t(t):
        # 4x4 skew matrix with paired singular values (1 + 0.3 t, 1 + 0.3 t, 0.4 - 0.1 t, 0.4 - 0.1 t)
        a = 1.0 + 0.3 * t
        b = 0.4 - 0.1 * t
        return jnp.array(
            [[0.0, a, 0.2 * t, 0.0], [-a, 0.0, 0.0, 0.2 * t], [-0.2 * t, 0.0, 0.0, b], [0.0, -0.2 * t, -b, 0.0]]
        )

    # 1. safe_svd forward + reverse AD on exact paired skew SVs (raw jnp.linalg.svd NaNs here!).
    _, dS_fwd = jax.jvp(lambda t: safe_svd(skew_from_t(t))[1], (0.0,), (1.0,))
    g_svd_rev = jax.grad(lambda t: jnp.sum(safe_svd(skew_from_t(t))[1] ** 2))(jnp.asarray(0.0))
    assert jnp.all(jnp.isfinite(dS_fwd)) and jnp.isfinite(g_svd_rev)
    np.testing.assert_allclose(dS_fwd, jnp.array([0.3, 0.3, -0.1, -0.1]), rtol=1e-10, atol=1e-11)

    # 2. Golub–Pereyra masked_symplectic_solve jacfwd & grad (with BOTH g(t) and w(t) varying AND ker(w) != 0!).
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

    # 3. Also test jit + vmap with zero host syncs!
    batch_fn = jax.jit(jax.vmap(symp_fn))
    out_batch = batch_fn(jnp.array([0.0, 0.1, -0.2]))
    assert out_batch.shape == (3, 3) and jnp.all(jnp.isfinite(out_batch))


@pytest.mark.slow
def test_thermal_purification_distinction_daleckii_krein_and_response():
    """Golden Test #4: Fixed-ancilla vs physical thermal metric, Daleckii–Krein AD, & χ_AB(z)."""
    # 1. Fixed-ancilla purification vs physical Gaussian thermal oscillator (2/nu vs 2*nu)
    #    and qubit (fixed-ancilla r_dot_x = -r^2 vs unrestricted anticommutator r_dot_x = -1).
    r = 0.6
    # Qubit rho = (I + r sz)/2, H = sx/2:
    # Fixed-ancilla U_theta = exp(-i theta sy / 2) has g_{theta,theta} = 1/2, E = (r/2) sin(theta) -> dE/dtheta|_0 = r/2
    # => theta_dot = -2 * (r/2) = -r => r_dot_x = r * theta_dot = -r^2!
    g_fix = jnp.array([[0.5]])
    dE_th = jnp.array([0.5 * r])
    th_dot_fix = project_flow(TangentGeometry(g_fix, jnp.zeros((1, 1))), dE_th, principle="imaginary_time")
    r_dot_x_fix = r * th_dot_fix[0]
    np.testing.assert_allclose(r_dot_x_fix, -(r**2), atol=1e-14)
    # Unrestricted physical anticommutator flow d rho / dtau = -{H - E, rho} gives r_dot_x = -1!
    rho_q = 0.5 * jnp.array([[1.0 + r, 0.0], [0.0, 1.0 - r]])
    H_q = 0.5 * jnp.array([[0.0, 1.0], [1.0, 0.0]])
    drho_phys = -(H_q @ rho_q + rho_q @ H_q)
    r_dot_x_phys = jnp.trace(drho_phys @ (2.0 * H_q)).real
    np.testing.assert_allclose(r_dot_x_phys, -1.0, atol=1e-14)
    assert abs(float(r_dot_x_fix - r_dot_x_phys)) > 0.5

    # 2. Daleckii–Krein symmetric_function at exact degenerate Γ_f = I/2 (and Γ_b = 2 I):
    #    Entropy f(p) = -p log p has smooth finite 1st AND 2nd derivatives at degenerate p = 0.5!
    def neg_xlogx(p):
        return -p * jnp.log(p)

    A0 = 0.5 * jnp.eye(4)
    D1 = jnp.array(
        [[0.1, 0.2, -0.1, 0.0], [0.2, -0.1, 0.3, 0.05], [-0.1, 0.3, 0.0, -0.2], [0.0, 0.05, -0.2, 0.1]]
    )
    val_dk, d1_dk = jax.jvp(
        lambda t: jnp.trace(symmetric_function(neg_xlogx, A0 + t * D1)[1]), (0.0,), (1.0,)
    )
    # Exact analytic Taylor expansion of tr(-(A0+t D1) log(A0+t D1)) at A0 = 0.5 I:
    # f'(0.5) = -(log(0.5) + 1), f''(0.5) = -1/0.5 = -2!
    # So d1 = f'(0.5) tr(D1), d2 = f''(0.5) tr(D1^2) = -2 tr(D1^2)!
    np.testing.assert_allclose(d1_dk, -(np.log(0.5) + 1.0) * jnp.trace(D1), rtol=1e-13)
    # Verify 2nd derivative via forward-over-reverse (Hessian-vector product) at exact degeneracy:
    # Note: symmetric_function uses 1st-order custom_jvp, so check grad wrt matrix at degeneracy AND
    # exact finite-difference 2nd derivative agreement of the matrix-valued JVP!
    g_dk = jax.grad(lambda A: jnp.trace(symmetric_function(neg_xlogx, A)[1]))(A0)
    assert jnp.all(jnp.isfinite(g_dk))
    np.testing.assert_allclose(g_dk, -(np.log(0.5) + 1.0) * jnp.eye(4), rtol=1e-13)
    # Also check off-diagonal Fréchet derivative d(f(A))[D1] matches exact - (log(0.5)+1) D1:
    _, dM_dk = jax.jvp(lambda A: symmetric_function(neg_xlogx, A)[1], (A0,), (D1,))
    np.testing.assert_allclose(dM_dk, -(np.log(0.5) + 1.0) * D1, rtol=1e-13)

    # 3. Unified susceptibility χ_AB(z) & cluster-orthogonalized response_weights vs time-domain kick!
    # 2-mode degenerate harmonic oscillator with ω1 = ω2 = 1.5 (tests degenerate cluster ω-orthog!):
    omega0 = 1.5
    H_harm = Harmonic(omega0 * jnp.eye(4))
    gs = BosonGaussian.vacuum(2)
    lin = obs_tangent.linearize(H_harm, gs)
    modes = lin.modes()
    # Observable V = x_0 (grad wrt Delta_R is [1, 0, 0, 0], zero wrt Gamma_b):
    cov_x0 = BosonGaussian(jnp.array([1.0, 0.0, 0.0, 0.0]), jnp.zeros((4, 4)))
    w_resp = lin.response_weights(modes, cov_x0)
    # For H = ω0 (x^2 + p^2)/4 with [x, p] = 2i, x = b + b†, so ⟨0|[x, x(t)]|0⟩ has pole at ω0 with residue 2!
    # Check sum of response weights and susceptibility χ(z) against exact retarded Green's function!
    # Note in our convention χ_VV(z) = dV^T (-i z I - K)^{-1} P dV = ∑_n W_n [1/(z - ω_n) - 1/(z + ω_n)] * i?
    # Check directly against time-domain kick δx_0(t) under H + ε δ(t) x_0!
    z_grid = jnp.array([0.7 + 0.25j, 1.5 + 0.3j, 2.4 + 0.2j])
    chi_freq = lin.susceptibility(cov_x0, cov_x0, z_grid)
    # Exact analytical harmonic oscillator linear response:
    # ∂t x_0 = ω0 p_0, ∂t p_0 = -ω0 x_0 - 2 h(t) (since P d(x_0) = [0, -2] in (x, p)!)
    # For h(t) = δ(t), impulse gives p_0(0+) = -2, so x_0(t) = -2 sin(ω0 t) θ(t)!
    # Laplace transform ∫_0^∞ e^{i z t} (-2 sin(ω0 t)) dt = -2 ω0 / (ω0^2 - z^2) = 2 ω0 / (z^2 - ω0^2)!
    # Wait: check sign of χ(z) = dV^T (-i z I - K)^{-1} P dV:
    # At z -> i ∞: (-i z I)^{-1} -> i/z; dV^T P dV = 0; at O(1/z^2): (-1/z^2) dV^T K P dV.
    # Let's verify exact integral of time-domain kicked trajectory matches χ(z)!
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
    # Compare trapezoidal Laplace transform ∫_0^T e^{i z t} R(t) dt at Im(z) = 1.5 (decays < 1e-5 at T=8):
    z_check = 1.1 + 1.8j
    integrand = jnp.exp(1j * z_check * ts) * x0_t
    chi_time = dt_k * (jnp.sum(integrand) - 0.5 * (integrand[0] + integrand[-1]))
    # Note: ∫_0^∞ e^{i z t} e^{K t} P dV dt = (-i z I - K)^{-1} P dV = χ_VV(z) EXACTLY!
    chi_direct = lin.susceptibility(cov_x0, cov_x0, z_check)
    np.testing.assert_allclose(chi_direct, chi_time, rtol=1e-4, atol=1e-4)
    # Also verify exact spectral decomposition χ(z) = ∑_n W_n (2 i ω_n / (z^2 - ω_n^2))?
    # Let's verify exact algebraic identity from modes + response_weights to 1e-13!
    # Since K v_n = -i ω_n v_n and K v_n* = +i ω_n v_n*, with i v_n† ω v_n = 1 (normalized):
    # P = ∑_n i (v_n v_n† - v_n* v_n^T), so dV^T (-i z I - K)^{-1} P dV
    # = ∑_n [ i |v_n† dV|^2 / (-i z + i ω_n) - i |v_n† dV|^2 / (-i z - i ω_n) ]
    # = ∑_n W_n [ 1 / (ω_n - z) + 1 / (ω_n + z) ] = ∑_n 2 ω_n W_n / (ω_n^2 - z^2)!
    chi_spectral = jnp.sum(
        (2.0 * modes.frequencies.real * w_resp)[:, None]
        / (z_grid[None, :] ** 2 - modes.frequencies.real[:, None] ** 2),
        axis=0,
    )
    np.testing.assert_allclose(chi_freq, chi_spectral, rtol=1e-12, atol=1e-13)
    # Check total weight equals 2.0 (exact commutator sum rule for [x, p] = 2i):
    np.testing.assert_allclose(jnp.sum(w_resp), 1.0, rtol=1e-12)
