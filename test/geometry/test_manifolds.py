"""Manifold protocol: retractions, Riemannian gradients, and transport across state families."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import gaussianx as ng
from gaussianx import driver, dynamics, minimizers, operator, vqs
from gaussianx.gaussian import bosons, canonical
from gaussianx.geometry.manifolds import (
    EuclideanManifold,
    GrassmannManifold,
    Manifold,
    retract_bloch,
    retract_hfb_uv,
    retract_orthonormal,
)


def test_layer0_manifolds_and_retractions():
    """Verify Layer-0 Euclidean/Grassmann manifolds, Bloch geodesic, HFB polar, and GL4_COEFFS."""
    with jax.enable_x64():
        assert isinstance(EuclideanManifold(), Manifold)
        assert isinstance(GrassmannManifold(), Manifold)

        # GL4 Butcher tableau row sums.
        c = dynamics.GL4_COEFFS
        assert_allclose(c.a11 + c.a12, c.c1, atol=1e-15)
        assert_allclose(c.a21 + c.a22, c.c2, atol=1e-15)

        # GrassmannManifold: Cholesky & QR retractions and horizontal tangents.
        rng = np.random.default_rng(7)
        Y = jnp.asarray(rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2)))
        U_chol = retract_orthonormal(Y)
        assert_allclose(U_chol.conj().T @ U_chol, jnp.eye(2), atol=1e-13)
        gr = GrassmannManifold()
        Z = jnp.asarray(rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2)))
        g_r = gr.riemannian_grad(U_chol, Z)
        assert_allclose(U_chol.conj().T @ g_r, jnp.zeros((2, 2)), atol=1e-13)
        U_step = gr.retract_step(U_chol, -g_r, 0.2)
        assert_allclose(U_step.conj().T @ U_step, jnp.eye(2), atol=1e-13)

        # HFB polar retraction preserves unitarity and PH symmetry.
        U_raw = jnp.eye(3, dtype=jnp.complex128) + 0.15 * jnp.asarray(
            rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        )
        V_raw = 0.15 * jnp.asarray(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        Up, Vp = retract_hfb_uv(U_raw, V_raw)
        W = jnp.block([[Up, Vp.conj()], [Vp, Up.conj()]])
        assert_allclose(W.conj().T @ W, jnp.eye(6), atol=1e-13)

        # Bloch geodesic retraction: exact unit norm, exact arc rotation, and AD at step=0.
        n0 = jnp.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        tang = jnp.array([[1.0, 0.0, 0.3], [0.2, 1.0, 0.0]])
        n_rot = retract_bloch(n0, tang, 0.5 * math.pi)
        assert_allclose(jnp.linalg.norm(n_rot, axis=-1), 1.0, atol=1e-14)
        assert_allclose(n_rot[0], jnp.array([1.0, 0.0, 0.0]), atol=1e-14)
        assert_allclose(n_rot[1], jnp.array([0.0, 1.0, 0.0]), atol=1e-14)
        grad_zero = jax.grad(lambda s: jnp.sum(retract_bloch(n0, tang, s) * jnp.array([1.0, 1.0, 0.0])))(
            jnp.asarray(0.0)
        )
        assert_allclose(grad_zero, 2.0, atol=1e-13)

        # Non-autonomous midpoint_step_t: 2nd-order local O(dt^3) convergence and reverse-AD safety.
        def rhs_t(y, t, omega):
            return jnp.array([omega * y[1] + jnp.cos(t), -omega * y[0]])

        y0 = jnp.array([0.4, -0.3])
        dt = 0.05
        y_mid_1 = dynamics.midpoint_step_t(rhs_t, y0, 0.2, dt, 1.3, fixed_iters=8)
        y_ref_1 = dynamics.gl4_step_t(rhs_t, y0, 0.2, dt, 1.3)
        y_mid_2 = dynamics.midpoint_step_t(rhs_t, y0, 0.2, 0.5 * dt, 1.3, fixed_iters=8)
        y_ref_2 = dynamics.gl4_step_t(rhs_t, y0, 0.2, 0.5 * dt, 1.3)
        err1 = float(jnp.linalg.norm(y_mid_1 - y_ref_1))
        err2 = float(jnp.linalg.norm(y_mid_2 - y_ref_2))
        assert err1 < 2e-5 and err2 < 3e-6
        assert abs(err1 / err2 - 8.0) < 0.2
        g_mid = jax.grad(lambda w: jnp.sum(dynamics.midpoint_step_t(rhs_t, y0, 0.2, dt, w, fixed_iters=8) ** 2))(
            jnp.asarray(1.3)
        )
        assert jnp.isfinite(g_mid)


def test_universal_manifold_protocol_pure_and_thermal_safety():
    """Every VariationalState implements retract/retract_step/riemannian_grad/transport/perturb without corrupting thermal states."""
    with jax.enable_x64():
        key = jax.random.PRNGKey(42)
        h_f = ng.lattice.open_chain_hopping(4, t=1.0)

        # --- BosonGaussian: pure vs thermal safety ---
        bg_pure = vqs.BosonGaussian.coherent(jnp.array([0.5 + 0.2j, -0.3 + 0.1j]))
        H_b = operator.Harmonic(jnp.diag(jnp.array([1.5, 1.2, 1.3, 1.1])))
        g_bp = jax.grad(H_b.energy)(bg_pure)
        gr_bp = bg_pure.riemannian_grad(g_bp)
        step_bp = bg_pure.retract_step(jax.tree.map(lambda a: -a, gr_bp), 0.1)
        assert float(bosons.purity_defect(step_bp.Gamma_b)) < 1e-12
        pert_bp = bg_pure.perturb(key, scale=0.3)
        assert float(bosons.purity_defect(pert_bp.Gamma_b)) < 1e-12
        # Slightly noisy pure covariance gets retracted back to pure:
        noisy_pure = vqs.BosonGaussian(bg_pure.Delta_R, bg_pure.Gamma_b + 1e-4 * jnp.eye(4))
        assert float(bosons.purity_defect(noisy_pure.retract().Gamma_b)) < 1e-12

        # Thermal BosonGaussian MUST NEVER be corrupted to pure!
        bg_th = vqs.BosonGaussian.thermal(jnp.diag(jnp.array([1.4, 1.8, 1.4, 1.8])), jnp.array([0.3, -0.2, 0.1, 0.4]))
        S_th_before = float(bg_th.entropy())
        assert S_th_before > 0.5
        bg_th_ret = bg_th.retract()
        assert_allclose(bg_th_ret.Gamma_b, bg_th.Gamma_b, atol=1e-14)
        assert_allclose(bg_th_ret.entropy(), S_th_before, atol=1e-14)
        g_bt = jax.grad(lambda s: s.expect(H_b) - 0.8 * s.entropy())(bg_th)
        v_bt = jax.tree.map(lambda a: -a, bg_th.riemannian_grad(g_bt))
        bg_th_step = bg_th.retract_step(v_bt, 0.02)
        assert bool(bg_th_step.is_mixed_interior())
        assert float(bg_th_step.entropy()) > 0.3

        # --- FermionGaussian: pure vs thermal safety ---
        fg_pure = vqs.FermionGaussian.fermi_sea(h_f, n_occ=2)
        H_f = operator.fermion_quadratic_word(h_f)
        g_fp = jax.grad(H_f.energy)(fg_pure)
        v_fp = jax.tree.map(lambda a: -a, fg_pure.riemannian_grad(g_fp))
        fg_step = fg_pure.retract_step(v_fp, 0.2)
        assert float(jnp.max(jnp.abs(fg_step.Gamma_f @ fg_step.Gamma_f - fg_step.Gamma_f))) < 1e-12
        fg_pert = fg_pure.perturb(key, scale=0.3)
        assert float(jnp.max(jnp.abs(fg_pert.Gamma_f @ fg_pert.Gamma_f - fg_pert.Gamma_f))) < 1e-12

        # Thermal FermionGaussian MUST NEVER be corrupted to pure!
        h_bdg = jnp.block([[h_f, jnp.zeros_like(h_f)], [jnp.zeros_like(h_f), -h_f.T]])
        fg_th = vqs.FermionGaussian.thermal(1.5 * h_bdg)
        Sf_before = float(fg_th.entropy())
        assert Sf_before > 0.5
        fg_th_ret = fg_th.retract()
        assert_allclose(fg_th_ret.Gamma_f, fg_th.Gamma_f, atol=1e-14)
        g_ft = jax.grad(lambda s: s.expect(H_f) - 0.7 * s.entropy())(fg_th)
        v_ft = jax.tree.map(lambda a: -a, fg_th.riemannian_grad(g_ft))
        fg_th_step = fg_th.retract_step(v_ft, 0.05)
        assert bool(fg_th_step.is_mixed_interior())
        assert float(fg_th_step.entropy()) > 0.3

        # --- SlaterKet, HFBKet, SpinCoherent, ThermalSpinCoherent, SUnCoherent, ClusterState ---
        sk = vqs.SlaterKet.fermi_sea(h_f, n_occ=2)
        sk_p = sk.perturb(key, scale=0.3, unitary=True)
        assert_allclose(sk_p.orbitals.conj().T @ sk_p.orbitals, jnp.eye(2), atol=1e-13)
        g_sk = jax.grad(lambda s: jnp.real(jnp.sum(s.orbitals.conj() * (h_f @ s.orbitals))))(sk_p)
        gr_sk = sk_p.riemannian_grad(g_sk)
        assert_allclose(sk_p.orbitals.conj().T @ gr_sk.orbitals, jnp.zeros((2, 2)), atol=1e-13)
        sk_step = sk_p.retract_step(jax.tree.map(lambda a: -a, gr_sk), 0.1)
        assert_allclose(sk_step.orbitals.conj().T @ sk_step.orbitals, jnp.eye(2), atol=1e-13)

        hfb = vqs.HFBKet.vacuum(3, dtype=jnp.complex128).perturb(key, scale=0.3, unitary=True)
        W_hfb = jnp.block([[hfb.U, hfb.V.conj()], [hfb.V, hfb.U.conj()]])
        assert_allclose(W_hfb.conj().T @ W_hfb, jnp.eye(6), atol=1e-12)
        g_hfb = jax.grad(lambda s: jnp.real(jnp.sum(jnp.abs(s.V) ** 2)))(hfb)
        gr_hfb = hfb.riemannian_grad(g_hfb)
        hfb_step = hfb.retract_step(jax.tree.map(lambda a: -a, gr_hfb), 0.1)
        W_step = jnp.block([[hfb_step.U, hfb_step.V.conj()], [hfb_step.V, hfb_step.U.conj()]])
        assert_allclose(W_step.conj().T @ W_step, jnp.eye(6), atol=1e-12)

        spin = vqs.SpinCoherent.from_angles(jnp.array([0.4, 1.2]), jnp.array([0.3, -0.5]))
        spin_p = spin.perturb(key, scale=0.2)
        assert_allclose(jnp.linalg.norm(spin_p.q, axis=-1), 1.0, atol=1e-14)
        sun = vqs.SUnCoherent(jnp.broadcast_to(jnp.eye(3, dtype=jnp.complex128), (2, 3, 3))).perturb(key, scale=0.2)
        assert_allclose(sun.u.conj().mT @ sun.u, jnp.broadcast_to(jnp.eye(3), (2, 3, 3)), atol=1e-13)
        g_sun = jax.grad(lambda s: jnp.real(jnp.sum(jnp.abs(s.u[:, 0, 0]) ** 2)))(sun)
        gr_sun = sun.riemannian_grad(g_sun)
        uh_g = sun.u.conj().mT @ gr_sun.u
        assert_allclose(uh_g + uh_g.conj().mT, jnp.zeros_like(uh_g), atol=1e-13)

        cl = vqs.ClusterState(
            jnp.ones((2, 4), dtype=jnp.complex128) / 2.0,
            charges=jnp.ones((2, 2, 4)),
        )
        cl_p = cl.perturb(key, scale=0.2)
        assert_allclose(jnp.linalg.norm(cl_p.psi, axis=-1), 1.0, atol=1e-14)
        assert_allclose(cl_p.charges, cl.charges, atol=0.0)

        # --- ProductState, ProductGaussian, GaussianSum, GaussianMixture ---
        ps = vqs.ProductState((bg_pure, spin))
        ps_p = ps.perturb(key, scale=0.2)
        assert float(bosons.purity_defect(ps_p.factors[0].Gamma_b)) < 1e-12
        assert_allclose(jnp.linalg.norm(ps_p.factors[1].q, axis=-1), 1.0, atol=1e-14)
        assert jnp.isfinite(ps.tangent_inner(ps_p, ps_p))

        gsum = vqs.GaussianSum.from_branches(jnp.array([0.7, 0.3]), [sk, sk_p]).normalize()
        gsum_p = gsum.perturb(key, scale=0.15)
        assert_allclose(
            gsum_p.branches.orbitals.conj().mT @ gsum_p.branches.orbitals,
            jnp.broadcast_to(jnp.eye(2), (2, 2, 2)),
            atol=1e-12,
        )

        gmix = vqs.GaussianMixture.from_weights(jnp.array([0.6, 0.4]), [sk, sk_p])
        gmix_p = gmix.perturb(key, scale=0.15)
        assert_allclose(jnp.max(gmix_p.logits), 0.0, atol=1e-14)
        g_gm = jax.grad(lambda m: m.entropy())(gmix_p)
        gr_gm = gmix_p.riemannian_grad(g_gm)
        assert abs(float(jnp.sum(gr_gm.logits))) < 1e-13


def test_spin_slater_manifold_protocol_and_hubbard_ground_state():
    """SpinSlater Manifold protocol preserves orthonormal frames and converges on Hubbard with L-BFGS and GroundState."""
    with jax.enable_x64():
        rng = np.random.default_rng(101)
        N = 4
        h_raw = rng.normal(size=(N, N))
        h_real = jnp.asarray(0.5 * (h_raw + h_raw.T))
        h_c_raw = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        h_cplx = jnp.asarray(0.5 * (h_c_raw + h_c_raw.conj().T))

        # Protocol checks on both real and complex frames (including directional derivative & transport).
        for h_mat, key_seed in ((h_real, 11), (h_cplx, 12)):
            H = operator.Hubbard(h_mat, 2.5)
            _, U = jnp.linalg.eigh(h_mat)
            base = vqs.SpinSlater(down=U[:, :2], up=U[:, :1])
            st = base.perturb(jax.random.PRNGKey(key_seed), scale=0.35)
            st_u = base.perturb(jax.random.PRNGKey(key_seed + 100), scale=0.35, unitary=True)
            for cand in (st, st_u):
                assert_allclose(cand.down.conj().T @ cand.down, jnp.eye(2), atol=1e-13)
                assert_allclose(cand.up.conj().T @ cand.up, jnp.eye(1), atol=1e-13)

            g_euc = jax.grad(H.energy)(st)
            g_r = st.riemannian_grad(g_euc)
            assert_allclose(st.down.conj().T @ g_r.down, jnp.zeros((2, 2)), atol=1e-13)
            assert_allclose(st.up.conj().T @ g_r.up, jnp.zeros((1, 1)), atol=1e-13)

            _, jvp_val = jax.jvp(H.energy, (st,), (g_r,))
            assert_allclose(st.tangent_inner(g_r, g_r), jvp_val, atol=1e-12)

            v_desc = st.project_tangent(g_euc, real_time=False)
            assert_allclose(v_desc.down, st.imaginary_time_rhs(H).down, atol=1e-14)
            assert_allclose(v_desc.up, st.imaginary_time_rhs(H).up, atol=1e-14)

            if jnp.iscomplexobj(st.down):
                v_rt = st.project_tangent(g_euc, real_time=True)
                assert_allclose(v_rt.down, st.real_time_rhs(H).down, atol=1e-14)
                assert_allclose(v_rt.up, st.real_time_rhs(H).up, atol=1e-14)

            st_next = st.retract_step(jax.tree.map(lambda a: -a, g_r), 0.15)
            assert_allclose(st_next.down.conj().T @ st_next.down, jnp.eye(2), atol=1e-13)
            assert_allclose(st_next.up.conj().T @ st_next.up, jnp.eye(1), atol=1e-13)

            g_tr = st.transport(g_r, st_next)
            assert_allclose(st_next.down.conj().T @ g_tr.down, jnp.zeros((2, 2)), atol=1e-13)
            assert_allclose(st_next.up.conj().T @ g_tr.up, jnp.zeros((1, 1)), atol=1e-13)

        # Empty opposite spin block edge case stays clean across all protocol methods.
        empty_sl = vqs.SpinSlater(down=jnp.eye(N)[:, :2], up=jnp.empty((N, 0)))
        empty_p = empty_sl.perturb(jax.random.PRNGKey(13), scale=0.2, unitary=True)
        assert empty_p.up.shape == (N, 0)
        assert_allclose(empty_p.down.T @ empty_p.down, jnp.eye(2), atol=1e-13)

        # The 4-site Hubbard minimum is independent of chart radius and history length.
        H_hub = operator.Hubbard(h_real, 2.5)
        _, U_r = jnp.linalg.eigh(h_real)
        sl0 = vqs.SpinSlater(down=U_r[:, :2], up=U_r[:, :2]).perturb(
            jax.random.PRNGKey(21), scale=0.4
        )
        E_init = float(sl0.expect(H_hub))

        res_local = minimizers.minimize(
            H_hub, sl0, solver=minimizers.LBFGS(radius=1.0, gtol=1e-9, max_steps=400)
        )
        res_short = minimizers.minimize(
            H_hub, sl0, solver=minimizers.LBFGS(memory=5, gtol=1e-9, max_steps=400)
        )
        res_lbfgs = minimizers.minimize(
            H_hub, sl0, solver=minimizers.LBFGS(gtol=1e-9, max_steps=400)
        )
        gs = driver.GroundState(
            H_hub, sl0, solver=minimizers.LBFGS(radius=1.0, gtol=1e-9, max_steps=400)
        ).solve(tol=1e-9, max_steps=400)

        for res in (res_local, res_short, res_lbfgs):
            assert bool(res.converged), f"SpinSlater solver failed: res={res.residual}"
            assert float(res.objective) < E_init - 0.1
            assert_allclose(res.objective, res_local.objective, atol=1e-8)
            assert_allclose(res.value.down.T @ res.value.down, jnp.eye(2), atol=1e-12)
            assert_allclose(res.value.up.T @ res.value.up, jnp.eye(2), atol=1e-12)

        assert_allclose(gs.state.expect(H_hub), res_local.objective, atol=1e-10)
        assert_allclose(gs.state.down.T @ gs.state.down, jnp.eye(2), atol=1e-12)
        assert_allclose(gs.state.up.T @ gs.state.up, jnp.eye(2), atol=1e-12)
        assert float(H_hub.variance_components(gs.state).singles) < 1e-14


def test_canonical_spin_slater_manifold_protocol_and_hubbard_free_energy():
    """CanonicalSpinSlater Manifold protocol preserves U(N) frames & centered costs and converges on finite-T Hubbard."""
    with jax.enable_x64():
        rng = np.random.default_rng(202)
        N = 4
        T = 0.8
        beta = 1.0 / T
        h_raw = rng.normal(size=(N, N))
        h_real = jnp.asarray(0.5 * (h_raw + h_raw.T))
        h_c_raw = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        h_cplx = jnp.asarray(0.5 * (h_c_raw + h_c_raw.conj().T))

        # 1. Product-manifold U(N)^2 x (R_0^N)^2 protocol checks on real & complex frames.
        for h_mat, key_seed in ((h_real, 31), (h_cplx, 32)):
            H = operator.Hubbard(h_mat, 2.0)
            base = vqs.CanonicalSpinSlater.thermal_fermi_sea(h_mat, n_dn=2, n_up=1, beta=0.4)
            st = base.perturb(jax.random.PRNGKey(key_seed), scale=0.45)
            st_u = base.perturb(jax.random.PRNGKey(key_seed + 100), scale=0.45, unitary=True)
            for cand in (st, st_u):
                assert_allclose(cand.V_dn.conj().T @ cand.V_dn, jnp.eye(N), atol=1e-13)
                assert_allclose(cand.V_up.conj().T @ cand.V_up, jnp.eye(N), atol=1e-13)
                assert abs(float(jnp.mean(cand.x_dn))) < 1e-14
                assert abs(float(jnp.mean(cand.x_up))) < 1e-14

            def free_e(s):
                return s.free_energy(H, T)

            g_euc = jax.grad(free_e)(st)
            g_r = st.riemannian_grad(g_euc)
            for V, gV in ((st.V_dn, g_r.V_dn), (st.V_up, g_r.V_up)):
                vh_g = V.conj().T @ gV
                assert_allclose(vh_g + vh_g.conj().T, jnp.zeros((N, N)), atol=1e-13)
            assert abs(float(jnp.mean(g_r.x_dn))) < 1e-14
            assert abs(float(jnp.mean(g_r.x_up))) < 1e-14

            _, jvp_val = jax.jvp(free_e, (st,), (g_r,))
            assert_allclose(st.tangent_inner(g_r, g_r), jvp_val, atol=1e-12)

            v_desc = st.project_tangent(g_euc, real_time=False)
            assert_allclose(v_desc.V_dn, -g_r.V_dn, atol=1e-14)
            assert_allclose(v_desc.x_dn, -g_r.x_dn, atol=1e-14)
            with pytest.raises(NotImplementedError):
                st.project_tangent(g_euc, real_time=True)

            st_next = st.retract_step(v_desc, 0.15)
            assert_allclose(st_next.V_dn.conj().T @ st_next.V_dn, jnp.eye(N), atol=1e-13)
            assert_allclose(st_next.V_up.conj().T @ st_next.V_up, jnp.eye(N), atol=1e-13)
            assert abs(float(jnp.mean(st_next.x_dn))) < 1e-14
            assert abs(float(jnp.mean(st_next.x_up))) < 1e-14

            g_tr = st.transport(g_r, st_next)
            for V, tV in ((st_next.V_dn, g_tr.V_dn), (st_next.V_up, g_tr.V_up)):
                vh_t = V.conj().T @ tV
                assert_allclose(vh_t + vh_t.conj().T, jnp.zeros((N, N)), atol=1e-13)
            assert abs(float(jnp.mean(g_tr.x_dn))) < 1e-14
            assert abs(float(jnp.mean(g_tr.x_up))) < 1e-14

        # 2. Exact non-interacting canonical free-energy benchmark (U = 0) with L-BFGS and driver.FreeEnergy.
        H0 = operator.Hubbard(h_real, 0.0)
        eps = jnp.linalg.eigvalsh(h_real)
        F_exact = float(
            -T
            * (
                canonical.canonical_log_partition(beta * eps, 2)
                + canonical.canonical_log_partition(beta * eps, 1)
            )
        )
        cs0 = vqs.CanonicalSpinSlater.thermal_fermi_sea(h_real, n_dn=2, n_up=1, beta=0.3).perturb(
            jax.random.PRNGKey(41), scale=0.5
        )
        assert float(cs0.free_energy(H0, T)) > F_exact + 0.1

        for solver in (
            minimizers.LBFGS(radius=1.0, gtol=1e-8, max_steps=600),
            minimizers.LBFGS(memory=5, gtol=1e-8, max_steps=600),
            minimizers.LBFGS(gtol=1e-8, max_steps=600),
        ):
            res = minimizers.minimize(H0, cs0, solver=solver, T=T)
            assert bool(res.converged), f"{type(solver).__name__} residual={res.residual}"
            assert_allclose(res.objective, F_exact, atol=1e-9)
            assert_allclose(res.value.V_dn.T @ res.value.V_dn, jnp.eye(N), atol=1e-12)
            assert_allclose(res.value.V_up.T @ res.value.V_up, jnp.eye(N), atol=1e-12)
            assert abs(float(jnp.mean(res.value.x_dn))) < 1e-13
            assert abs(float(jnp.mean(res.value.x_up))) < 1e-13

        fe0 = driver.FreeEnergy(
            H0, cs0, T=T, solver=minimizers.LBFGS(radius=1.0, gtol=1e-8, max_steps=600)
        ).solve(tol=1e-8, max_steps=600)
        assert_allclose(fe0.state.free_energy(H0, T), F_exact, atol=1e-9)
        assert_allclose(fe0.state.V_dn.T @ fe0.state.V_dn, jnp.eye(N), atol=1e-12)
        assert_allclose(fe0.state.V_up.T @ fe0.state.V_up, jnp.eye(N), atol=1e-12)

        # 3. Interacting finite-T Hubbard free energy (U = 2.5, complex hopping) from the driver and a direct solve.
        H_int = operator.Hubbard(h_cplx, 2.5)
        cs_c0 = vqs.CanonicalSpinSlater.thermal_fermi_sea(
            h_cplx, n_dn=2, n_up=1, beta=0.3
        ).perturb(jax.random.PRNGKey(42), scale=0.5, unitary=True)
        F_init = float(cs_c0.free_energy(H_int, T))

        fe = driver.FreeEnergy(
            H_int, cs_c0, T=T, solver=minimizers.LBFGS(radius=1.0, gtol=1e-8, max_steps=600)
        ).solve(tol=1e-8, max_steps=600)
        res_short = minimizers.minimize(
            H_int, cs_c0, solver=minimizers.LBFGS(memory=5, gtol=1e-8, max_steps=600), T=T
        )
        assert bool(res_short.converged)
        F_driver = float(fe.state.free_energy(H_int, T))
        assert F_driver < F_init - 0.1
        assert_allclose(F_driver, res_short.objective, atol=1e-8)
        assert_allclose(fe.state.V_dn.conj().T @ fe.state.V_dn, jnp.eye(N), atol=1e-12)
        assert_allclose(fe.state.V_up.conj().T @ fe.state.V_up, jnp.eye(N), atol=1e-12)

        # Incompatible bosonic Hamiltonian still raises TypeError.
        with pytest.raises(TypeError):
            driver.FreeEnergy(
                operator.Harmonic(jnp.eye(2)), cs0, T=T, solver="lbfgs"
            )
