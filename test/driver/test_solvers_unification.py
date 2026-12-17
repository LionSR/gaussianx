"""Comprehensive tests for Wave 1 Solvers & Drivers Unification (Issue #95).

Covers:
1. Layer-0 retractions (`gaussian.fermions`, `gaussian.bosons`, `geometry.manifolds`)
   and non-autonomous `dynamics.midpoint_step_t` + `dynamics.GL4_COEFFS`.
2. Layer-1 universal Manifold protocol across `BosonGaussian` (pure & thermal),
   `FermionGaussian` (pure & thermal), `SlaterKet`, `HFBKet`, `SpinCoherent`,
   `ThermalSpinCoherent`, `SUnCoherent`, `ClusterState`, `ProductGaussian`,
   `ProductState`, `TransformedState`, `GaussianSum`, and `GaussianMixture`.
3. Layer-3 modular `minimizers` (`SolveResult`, `ManifoldProblem`, `RiemannianBB`,
   `RiemannianArmijo`, `RiemannianCG`, `LBFGS`, `VarPro`, `GreedyFED`, `BoutinBauer`,
   and unified `minimizers.minimize`).
4. Layer-3 `driver.GroundState` / `driver.FreeEnergy` pluggable solvers,
   `_Driver._rhs` XLA compilation cache-hit regression (`principle="mclachlan"` &
   `track_phase=True`), `driver.RealTime(H_of_t, ...)` non-autonomous driving,
   and `driver.sample_path`.
5. Layer-3 `solvers.newton` (direct JIT), `expand_bracket`, `fixed_point`, and
   `least_squares`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import gaussianx as ng
from gaussianx import driver, dynamics, geometry, minimizers, operator, solvers, vqs
from gaussianx.driver import _loops
from gaussianx.gaussian import bosons, canonical, fermions
from gaussianx.geometry.manifolds import (
    EuclideanManifold,
    GrassmannManifold,
    Manifold,
    retract_bloch,
    retract_hfb_uv,
    retract_orthonormal,
)


# ---------------------------------------------------------------------------
# 1. Layer-0 Retractions, Manifolds, GL4_COEFFS & midpoint_step_t
# ---------------------------------------------------------------------------


def test_layer0_manifolds_and_retractions():
    """Verify Layer-0 Euclidean/Grassmann manifolds, Bloch geodesic, HFB polar, and GL4_COEFFS."""
    with jax.enable_x64():
        assert isinstance(EuclideanManifold(), Manifold)
        assert isinstance(GrassmannManifold(), Manifold)

        # GL4_COEFFS matches legacy _GL4_* constants and Butcher tableau identities.
        c = dynamics.GL4_COEFFS
        assert c.a11 == dynamics._GL4_A11
        assert c.a12 == dynamics._GL4_A12
        assert c.a21 == dynamics._GL4_A21
        assert c.a22 == dynamics._GL4_A22
        assert c.c1 == dynamics._GL4_C1
        assert c.c2 == dynamics._GL4_C2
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


# ---------------------------------------------------------------------------
# 2. Layer-1 Universal Manifold Protocol Across All State Families
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 3. Unified minimizers.minimize & SolveResult Across Solvers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["riemannian_bb", "riemannian_armijo", "rcg", "lbfgs"])
def test_unified_minimize_solvers_and_solve_result(solver):
    """minimizers.minimize(H, state0, solver=...) returns SolveResult and converges across states."""
    with jax.enable_x64():
        # 1. Coherent harmonic ground state (unconstrained + Riemannian manifolds).
        h_b = jnp.diag(jnp.array([2.0, 1.5, 1.8, 1.2]))
        f_b = jnp.array([0.4, -0.3, 0.2, -0.1])
        H_b = operator.Harmonic(h_b, f_b)
        c0 = vqs.Coherent(jnp.array([0.6, -0.4, 0.2, 0.3]))
        E_exact_c = float(0.25 * jnp.trace(h_b) - f_b @ jnp.linalg.solve(h_b, f_b))
        res_c = minimizers.minimize(H_b, c0, solver=solver, tol=1e-8, max_steps=600)
        assert isinstance(res_c, minimizers.SolveResult)
        assert bool(res_c.converged), f"{solver} failed on Coherent: res={res_c.residual}"
        assert_allclose(res_c.objective, E_exact_c, atol=1e-8)

        # 2. Pure squeezed BosonGaussian harmonic ground state for Riemannian manifold solvers.
        if solver != "lbfgs":
            bg0 = vqs.BosonGaussian.coherent(jnp.array([0.6 + 0.2j, -0.4 + 0.3j]))
            omega, _, _ = bosons.harmonic_modes(h_b[:2, :2], h_b[2:, 2:])
            E_exact_b = float(0.5 * jnp.sum(omega) - f_b @ jnp.linalg.solve(h_b, f_b))
            res_b = minimizers.minimize(H_b, bg0, solver=solver, tol=1e-7, max_steps=600)
            assert isinstance(res_b, minimizers.SolveResult)
            assert bool(res_b.converged), f"{solver} failed on BosonGaussian: res={res_b.residual}"
            assert_allclose(res_b.objective, E_exact_b, atol=1e-7)
            assert float(bosons.purity_defect(res_b.value.Gamma_b)) < 1e-10

        # 3. SpinCoherent in magnetic field H = -sum h_i · S_i (exact E0 = -S * sum |h_i|).
        J = jnp.zeros((2, 2))
        H_s = operator.SpinHamiltonian.transverse_ising(J, g=1.4)
        sc0 = vqs.SpinCoherent.from_angles(jnp.array([0.5, 2.1]), jnp.array([0.4, -0.7]))
        res_s = minimizers.minimize(H_s, sc0, solver=solver, tol=1e-7, max_steps=600)
        assert isinstance(res_s, minimizers.SolveResult)
        assert bool(res_s.converged), f"{solver} failed on SpinCoherent: res={res_s.residual}"
        assert_allclose(res_s.objective, -1.4 * 2, atol=1e-7)
        assert_allclose(jnp.linalg.norm(res_s.value.q, axis=-1), 1.0, atol=1e-12)


def test_minimizer_classes_fermion_lbfgs_precond_and_vmap():
    """Verify RiemannianBB/Armijo/CG on FermionGaussian, preconditioned LBFGS, and jit(vmap) of SolveResult."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.chain(4)
        t_mat = lat.hopping_matrix(t=1.0)
        H_f = operator.fermion_quadratic_word(t_mat)
        fg0 = vqs.FermionGaussian.fermi_sea(t_mat, n_occ=2).perturb(jax.random.PRNGKey(3), scale=0.4)
        evals = jnp.linalg.eigvalsh(t_mat)
        # Exact ground energy for particle-number unrestricted / even-parity half-filling:
        E_exact = float(jnp.sum(evals[evals < 0]))

        for solver in (
            minimizers.RiemannianBB(tol=1e-8, max_steps=400),
            minimizers.RiemannianArmijo(tol=1e-7, max_steps=400),
            minimizers.RiemannianCG(gtol=1e-8, max_steps=300),
        ):
            res = minimizers.minimize(H_f, fg0, solver=solver)
            assert bool(res.converged), f"{type(solver).__name__} residual={res.residual}"
            assert_allclose(res.objective, E_exact, atol=1e-7)
            assert float(jnp.max(jnp.abs(res.value.Gamma_f @ res.value.Gamma_f - res.value.Gamma_f))) < 1e-11

        # Diagonal-preconditioned LBFGS on ill-conditioned quadratic.
        scale = jnp.array([1.0, 100.0, 0.01])
        target = jnp.array([1.2, -0.7, 2.5])
        solver_pre = minimizers.LBFGS(gtol=1e-10, max_steps=100, preconditioner=scale)
        res_pre = solver_pre.minimize(lambda x: 0.5 * jnp.sum((scale * (x - target)) ** 2), jnp.zeros(3))
        assert bool(res_pre.converged)
        assert_allclose(res_pre.value, target, atol=1e-9)

        # SolveResult works cleanly under jit(vmap).
        shifts = jnp.array([0.5, 1.0, 1.5])
        batched = jax.jit(
            jax.vmap(
                lambda s: minimizers.minimize(
                    operator.Harmonic(jnp.diag(jnp.array([2.0, 1.0])), jnp.array([s, 0.0])),
                    vqs.Coherent(jnp.zeros(2)),
                    solver="riemannian_bb",
                    tol=1e-10,
                )
            )
        )(shifts)
        assert bool(jnp.all(batched.converged))
        assert_allclose(batched.value.Delta_R[:, 0], -shifts, atol=1e-9)


def test_lcgs_minimizer_classes_and_gaussian_mixture_unified():
    """VarPro, GreedyFED, BoutinBauer, and GaussianMixture work cleanly via minimizers.minimize -> SolveResult."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.chain(4)
        t_mat = lat.hopping_matrix(t=1.0)
        adj = lat.adjacency_matrix()
        H = operator.fermion_quadratic_word(t_mat) + operator.fermion_density_density_word(1.0 * adj)

        sk0 = vqs.SlaterKet.fermi_sea(t_mat, n_occ=2)
        sk1 = sk0.perturb(jax.random.PRNGKey(9), scale=0.35, unitary=True)
        gsum = vqs.GaussianSum.from_branches(jnp.array([0.8, 0.2]), [sk0, sk1]).normalize()
        E0 = float(gsum.expect(H))

        for solver in (
            minimizers.VarPro(tol=1e-6, max_steps=40, lr=0.1),
            minimizers.GreedyFED(tol=1e-6, max_steps=40, lr=0.1, target_branches=2),
            minimizers.BoutinBauer(tol=1e-6, max_steps=40, lr=0.1, target_branches=2, grow_every=15),
        ):
            res = minimizers.minimize(H, gsum, solver=solver)
            assert isinstance(res, minimizers.SolveResult)
            assert float(res.objective) <= E0 + 1e-10
            assert res.value.n_branches == 2

        gmix = vqs.GaussianMixture.from_weights(jnp.array([0.6, 0.4]), [sk0, sk1])
        T = 0.5
        F0 = float(gmix.expect(H) - T * gmix.entropy())
        res_mix = minimizers.minimize(H, gmix, solver="riemannian_bb", T=T, tol=1e-6, max_steps=60)
        assert isinstance(res_mix, minimizers.SolveResult)
        assert float(res_mix.objective) <= F0 + 1e-10


# ---------------------------------------------------------------------------
# 4. Generalized GroundState & FreeEnergy Drivers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["flow", "riemannian_bb", "riemannian_armijo", "rcg"])
def test_driver_ground_state_pluggable_solvers(solver):
    """driver.GroundState supports pluggable Riemannian/flow solvers across manifolds."""
    with jax.enable_x64():
        h_b = jnp.diag(jnp.array([2.0, 1.5, 1.6, 1.2]))
        H_b = operator.Harmonic(h_b, jnp.array([0.3, -0.2, 0.1, 0.2]))
        bg0 = vqs.BosonGaussian.coherent(jnp.array([0.4 + 0.1j, -0.2 + 0.3j]))
        omega, _, _ = bosons.harmonic_modes(h_b[:2, :2], h_b[2:, 2:])
        f_b = jnp.array([0.3, -0.2, 0.1, 0.2])
        E_ref = float(0.5 * jnp.sum(omega) - f_b @ jnp.linalg.solve(h_b, f_b))

        gs = driver.GroundState(H_b, bg0, dt=0.05, solver=solver, retract_every=10).solve(
            tol=1e-7, max_steps=1500
        )
        assert_allclose(gs.state.expect(H_b), E_ref, atol=1e-7)
        assert float(bosons.purity_defect(gs.state.Gamma_b)) < 1e-10

    # SUnCoherent does not implement imaginary_time_rhs, yet works via GroundState(solver="riemannian_bb")!
    with jax.enable_x64():
        H_sun = operator.local_spin_word(
            jnp.array([[0], [1]]),
            jnp.broadcast_to(jnp.diag(jnp.array([1.0, 0.0, -1.0])), (2, 1, 3, 3)),
            jnp.array([1.0, 1.0]),
            sector="sun",
        )
        sun0 = vqs.SUnCoherent(
            jnp.broadcast_to(jnp.eye(3, dtype=jnp.complex128), (2, 3, 3))
        ).perturb(jax.random.PRNGKey(5), scale=0.4)
        gs_sun = driver.GroundState(H_sun, sun0, solver="riemannian_bb").solve(tol=1e-8, max_steps=300)
        assert_allclose(gs_sun.state.expect(H_sun), -2.0, atol=1e-8)


@pytest.mark.parametrize("solver", ["flow", "riemannian_bb", "riemannian_armijo"])
def test_driver_free_energy_pluggable_solvers(solver):
    """driver.FreeEnergy supports pluggable solvers on thermal bosons and fermions and matches exact F(T)."""
    with jax.enable_x64():
        T = 0.7
        # 1. Thermal BosonGaussian harmonic oscillator: exact F = T * sum log(2 sinh(omega / (2T))).
        h_b = jnp.diag(jnp.array([1.6, 1.1, 1.6, 1.1]))
        H_b = operator.Harmonic(h_b)
        omega = jnp.array([1.6, 1.1])
        F_exact_b = float(T * jnp.sum(jnp.log(2.0 * jnp.sinh(omega / (2.0 * T)))))

        bg_init = vqs.BosonGaussian(jnp.array([0.4, -0.3, 0.2, -0.1]), 2.5 * jnp.eye(4))
        fe_b = driver.FreeEnergy(H_b, bg_init, dt=0.04, T=T, solver=solver).solve(
            tol=1e-7, max_steps=1500
        )
        F_b = float(fe_b.state.expect(H_b) - T * fe_b.state.entropy())
        assert bool(fe_b.state.is_mixed_interior())
        assert_allclose(F_b, F_exact_b, atol=1e-7)

        # 2. Thermal FermionGaussian free chain: exact F = -T * sum log(1 + exp(-eps_k / T)).
        h_f = ng.lattice.open_chain_hopping(3, t=1.0)
        H_f = operator.fermion_quadratic_word(h_f)
        eps = jnp.linalg.eigvalsh(h_f)
        F_exact_f = float(-T * jnp.sum(jnp.logaddexp(0.0, -eps / T)))

        fg_init = vqs.FermionGaussian(0.5 * jnp.eye(6, dtype=jnp.float64))
        fe_f = driver.FreeEnergy(H_f, fg_init, dt=0.05, T=T, solver=solver).solve(
            tol=1e-7, max_steps=1500
        )
        F_f = float(fe_f.state.expect(H_f) - T * fe_f.state.entropy())
        assert bool(fe_f.state.is_mixed_interior())
        assert_allclose(F_f, F_exact_f, atol=1e-7)


# ---------------------------------------------------------------------------
# 5. _Driver._rhs XLA Compilation Cache-Hit Regression
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class _Tier2TrackedState(vqs._base._EnergyState):
    """Minimal Tier-2 harmonic state counting Python traces in `imaginary_force`."""

    Delta_R: jax.Array
    sector = "boson"

    @property
    def Gamma_b(self):
        return jnp.eye(self.Delta_R.size, dtype=self.Delta_R.dtype)

    def is_pure(self):
        return True

    def entropy(self):
        return jnp.zeros((), dtype=self.Delta_R.dtype)

    def tangent_geometry(self):
        m = self.Delta_R.size
        n = m // 2
        eye = jnp.eye(n, dtype=self.Delta_R.dtype)
        z = jnp.zeros((n, n), dtype=self.Delta_R.dtype)
        sigma = jnp.block([[z, eye], [-eye, z]])
        return geometry.TangentGeometry(g=0.5 * jnp.eye(m, dtype=self.Delta_R.dtype), omega=0.5 * sigma)

    def berry_connection(self):
        x, p = jnp.split(self.Delta_R, 2)
        return 0.25 * jnp.concatenate((p, -x))

    def imaginary_force(self, H):
        _MCLACHLAN_TRACES[0] += 1
        dE = jax.grad(H.energy)(self).Delta_R
        x, p = jnp.split(dE, 2)
        return 0.5 * jnp.concatenate((p, -x))


_MCLACHLAN_TRACES = [0]


def test_driver_rhs_xla_cache_hit_mclachlan_and_track_phase():
    """Repeated .run() calls with principle='mclachlan' / 'lagrangian' + track_phase=True compile ONCE."""
    with jax.enable_x64():
        H = operator.Harmonic(jnp.diag(jnp.array([1.7, 1.3])))

        # A. Tier-2 principle="mclachlan" + track_phase=True
        _MCLACHLAN_TRACES[0] = 0
        st0 = _Tier2TrackedState(jnp.array([0.8, -0.4]))
        drv_mc = driver.RealTime(H, st0, dt=0.02, principle="mclachlan", track_phase=True)
        out1 = drv_mc.run(5)
        traces_after_1 = _MCLACHLAN_TRACES[0]
        cache_after_1 = _loops._run._cache_size()
        assert traces_after_1 >= 1

        # Second call on the SAME driver AND a fresh driver with identical options: ZERO retracing!
        out2 = drv_mc.run(5)
        drv_mc2 = driver.RealTime(
            operator.Harmonic(jnp.diag(jnp.array([2.1, 0.9]))),
            _Tier2TrackedState(jnp.array([-0.5, 0.6])),
            dt=0.03,
            principle="mclachlan",
            track_phase=True,
        )
        out3 = drv_mc2.run(5)
        assert _MCLACHLAN_TRACES[0] == traces_after_1, (
            f"Expected zero XLA recompilation on repeated mclachlan+track_phase calls, "
            f"got {_MCLACHLAN_TRACES[0]} traces vs {traces_after_1} after first call."
        )
        assert _loops._run._cache_size() == cache_after_1
        assert_allclose(out1.state.Delta_R, out2.state.Delta_R, atol=1e-15)
        assert jnp.isfinite(out3.phase)

        # B. Coherent principle="lagrangian" + track_phase=True + dynamic conserve=(OperatorSum,)
        c0 = vqs.Coherent(jnp.array([0.6, -0.3]))
        drv_lag = driver.RealTime(H, c0, dt=0.02, principle="lagrangian", track_phase=True)
        _ = drv_lag.run(4)
        cache_lag_1 = _loops._run._cache_size()
        _ = drv_lag.run(4)
        drv_lag_b = driver.RealTime(H, vqs.Coherent(jnp.array([0.2, 0.5])), dt=0.02, principle="lagrangian", track_phase=True)
        _ = drv_lag_b.run(4)
        assert _loops._run._cache_size() == cache_lag_1


# ---------------------------------------------------------------------------
# 6. Non-Autonomous driver.RealTime(H_of_t, ...) & driver.sample_path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("integrator", ["rk4", "midpoint", "gl4"])
def test_non_autonomous_realtime_driven_oscillator(integrator):
    """driver.RealTime(H_of_t, state0, dt=...) matches exact analytical driven harmonic oscillator."""
    with jax.enable_x64():
        omega = 1.5
        drive_amp = 0.7
        drive_freq = 0.9
        h_b = jnp.diag(jnp.array([omega, omega]))

        def H_of_t(t):
            # H(t) = (omega/4)(x^2 + p^2) + f(t) x  =>  dx/dt = omega p, dp/dt = -omega x - 2 f(t).
            return operator.Harmonic(h_b, jnp.array([drive_amp * jnp.cos(drive_freq * t), 0.0]))

        c0 = vqs.Coherent(jnp.array([0.5, -0.3]))
        dt = 0.01
        n_steps = 100
        T_end = dt * n_steps

        # Exact closed-form analytical solution for dx/dt = w p, dp/dt = -w x - 2 A cos(nu t):
        # z(t) = x(t) + i p(t) obeys dz/dt = -i w z - 2 i A cos(nu t).
        # Particular solution: x_p = C cos(nu t), p_p = D sin(nu t) with
        #   -nu C = w D, nu D = -w C - 2 A => (w^2 - nu^2) C = -2 A w => C = -2 A w / (w^2 - nu^2),
        #   D = (2 A nu) / (w^2 - nu^2).
        denom = omega**2 - drive_freq**2
        C_p = -2.0 * drive_amp * omega / denom
        D_p = 2.0 * drive_amp * drive_freq / denom
        x_hom0 = float(c0.Delta_R[0]) - C_p
        p_hom0 = float(c0.Delta_R[1])

        def exact_xp(t):
            xh = x_hom0 * np.cos(omega * t) + p_hom0 * np.sin(omega * t)
            ph = -x_hom0 * np.sin(omega * t) + p_hom0 * np.cos(omega * t)
            return np.array([xh + C_p * np.cos(drive_freq * t), ph + D_p * np.sin(drive_freq * t)])

        drv = driver.RealTime(H_of_t, c0, dt=dt, integrator=integrator)
        end = drv.run(n_steps)
        tol = 5e-5 if integrator == "midpoint" else 1e-9
        assert_allclose(end.Delta_R, exact_xp(T_end), atol=tol)

        # Trajectory with 3-arg observe(state, H_t, initial) AND 4-arg observe(state, t, H_t, initial).
        end3, energies3 = drv.trajectory(n_steps, lambda s, Ht, _: s.expect(Ht), stride=20)
        end4, (ts4, xs4) = drv.trajectory(n_steps, lambda s, t, Ht, _: (t, s.Delta_R), stride=20)
        assert_allclose(end3.Delta_R, end.Delta_R, atol=1e-14)
        assert_allclose(end4.Delta_R, end.Delta_R, atol=1e-14)
        assert energies3.shape == (6,)
        assert_allclose(ts4, np.linspace(0.0, T_end, 6), atol=1e-14)
        for k, tk in enumerate(np.asarray(ts4)):
            assert_allclose(xs4[k], exact_xp(float(tk)), atol=tol)

        # Public autonomous driver.sample_path matches driver.RealTime.trajectory.
        H0 = operator.Harmonic(h_b)
        end_sp, traj_sp = driver.sample_path(
            vqs.Coherent.real_time_rhs, c0, H0, dt, 20, lambda s, H, _: s.Delta_R, stride=5, integrator="gl4"
        )
        end_tr, traj_tr = driver.RealTime(H0, c0, dt=dt, integrator="gl4").trajectory(
            20, lambda s, H, _: s.Delta_R, stride=5
        )
        assert_allclose(end_sp.Delta_R, end_tr.Delta_R, atol=1e-15)
        assert_allclose(traj_sp, traj_tr, atol=1e-15)


# ---------------------------------------------------------------------------
# 7. solvers.py: direct JIT newton, expand_bracket, fixed_point, least_squares
# ---------------------------------------------------------------------------


def test_solvers_newton_expand_bracket_fixed_point_and_least_squares():
    """Verify solvers.newton (direct JIT), expand_bracket, fixed_point, and least_squares."""
    with jax.enable_x64():
        # 1. solvers.newton is directly JIT-compiled and aliased as _newton.
        assert solvers._newton is solvers.newton

        @jax.jit
        def _traced_newton(shift, tol):
            return solvers.newton(lambda x, s: x**3 - s, jnp.asarray(1.5), shift, atol=tol, max_steps=30)

        x_n, steps_n, res_n = _traced_newton(jnp.asarray(8.0), jnp.asarray(1e-12))
        assert_allclose(x_n, 2.0, atol=1e-12)
        assert int(steps_n) > 0 and float(res_n) < 1e-11

        # 2. expand_bracket: right expansion, left expansion, vmap + bracketed composition.
        @jax.jit
        def find_shifted_root(shift):
            lo, hi, ok = solvers.expand_bracket(lambda x, s: x**3 - s, 0.0, 1.0, shift)
            root, _, _ = solvers.bracketed(lambda x, s: x**3 - s, lo, hi, shift, xtol=1e-12)
            return root, ok

        shifts = jnp.array([27.0, -64.0, 125.0])
        roots, oks = jax.vmap(find_shifted_root)(shifts)
        assert bool(jnp.all(oks))
        assert_allclose(roots, jnp.array([3.0, -4.0, 5.0]), atol=1e-11)

        # Unsolvable function returns found=False without raising.
        _, _, ok_no = solvers.expand_bracket(lambda x: x * x + 1.0, 0.0, 1.0, max_expansions=5)
        assert not bool(ok_no)

        # 2b. solvers.bisect: 1-ULP resolution, decreasing roots, cached endpoint values, vmap & implicit AD.
        @jax.jit
        def bisect_cube_root(shift):
            return solvers.bisect(lambda x, s: x**3 - s, -10.0, 10.0, shift, xtol=0.0)

        b_roots, _, b_vals = jax.vmap(bisect_cube_root)(shifts)
        assert_allclose(b_roots, jnp.array([3.0, -4.0, 5.0]), atol=1e-13)
        assert_allclose(b_vals, 0.0, atol=1e-12)

        # Implicit derivative d(s^(1/3))/ds = 1 / (3 s^(2/3))
        db_ds = jax.grad(lambda s: solvers.bisect(lambda x, sv: x**3 - sv, 0.0, 10.0, s, xtol=0.0)[0])(
            jnp.asarray(27.0)
        )
        assert_allclose(db_ds, 1.0 / 27.0, rtol=1e-12)

        # Decreasing function + cached endpoints (f_lower/f_upper) must skip evaluating fun at lo/hi!
        seen: list[float] = []

        def _host_decreasing(x: float) -> float:
            seen.append(x)
            return 1.0 if x < 0.37 else -1.0

        r_dec, n_dec, _ = solvers.bisect(
            solvers.host(_host_decreasing),
            0.0,
            1.0,
            xtol=1e-4,
            max_steps=32,
            f_lower=1.0,
            f_upper=-1.0,
        )
        assert abs(float(r_dec) - 0.37) <= 1e-4
        assert 0.0 not in seen and 1.0 not in seen
        assert int(n_dec) == len(seen)

        # Non-bracketing endpoints return NaN cleanly.
        r_bad, _, _ = solvers.bisect(lambda x: x * x + 1.0, -1.0, 1.0, xtol=1e-6)
        assert bool(jnp.isnan(r_bad))

        # 3. fixed_point: damped & optimistix methods, plus implicit differentiation!
        for method in ("damped", "optimistix"):
            fp, n_fp, r_fp = solvers.fixed_point(
                lambda x, a: jnp.cos(a * x), jnp.asarray(0.5), jnp.asarray(1.0), mixing=0.7, tol=1e-12, method=method
            )
            assert_allclose(fp, 0.7390851332151607, atol=1e-11)
            assert int(n_fp) > 0 and float(r_fp) < 1e-11

        # Implicit derivative d(x*)/da for x* = cos(a x*) => dx*/da = -x* sin(a x*) / (1 + a sin(a x*)).
        d_fp = jax.grad(
            lambda a: solvers.fixed_point(
                lambda x, aa: jnp.cos(aa * x), jnp.asarray(0.5), a, tol=1e-12, method="optimistix"
            )[0]
        )(jnp.asarray(1.0))
        x_star = 0.7390851332151607
        assert_allclose(d_fp, -x_star * math.sin(x_star) / (1.0 + math.sin(x_star)), rtol=1e-9)

        # 4. least_squares: nonlinear exponential fit under jit and vmap.
        ts = jnp.linspace(0.0, 2.0, 25)
        true_p = jnp.array([2.3, 1.4])
        ys = true_p[0] * jnp.exp(-true_p[1] * ts)

        @jax.jit
        def fit_exp(y_obs):
            return solvers.least_squares(
                lambda p, t, y: p[0] * jnp.exp(-p[1] * t) - y,
                jnp.array([1.0, 0.5]),
                ts,
                y_obs,
                rtol=1e-10,
                atol=1e-10,
            )

        p_fit, steps_ls, res_ls = fit_exp(ys)
        assert_allclose(p_fit, true_p, atol=1e-9)
        assert int(steps_ls) > 0 and float(res_ls) < 1e-9


# ---------------------------------------------------------------------------
# 8. Wave 2B: SpinSlater & CanonicalSpinSlater Manifold Protocols & Drivers
# ---------------------------------------------------------------------------


def test_spin_slater_manifold_protocol_and_hubbard_ground_state():
    """SpinSlater Manifold protocol preserves orthonormal frames and converges on Hubbard with BB/RCG/LBFGS/GroundState."""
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

        # Convergence on a 4-site Hubbard model via BB, RCG, LBFGS, and driver.GroundState.
        H_hub = operator.Hubbard(h_real, 2.5)
        _, U_r = jnp.linalg.eigh(h_real)
        sl0 = vqs.SpinSlater(down=U_r[:, :2], up=U_r[:, :2]).perturb(
            jax.random.PRNGKey(21), scale=0.4
        )
        E_init = float(sl0.expect(H_hub))

        res_bb = minimizers.minimize(
            H_hub, sl0, solver=minimizers.RiemannianBB(tol=1e-9, max_steps=400)
        )
        res_rcg = minimizers.minimize(
            H_hub, sl0, solver=minimizers.RiemannianCG(gtol=1e-9, max_steps=400)
        )
        res_lbfgs = minimizers.minimize(
            H_hub, sl0, solver=minimizers.LBFGS(gtol=1e-9, max_steps=400)
        )
        gs_bb = driver.GroundState(
            H_hub, sl0, solver=minimizers.RiemannianBB(tol=1e-9, max_steps=400)
        ).solve(tol=1e-9, max_steps=400)

        for res in (res_bb, res_rcg, res_lbfgs):
            assert bool(res.converged), f"SpinSlater solver failed: res={res.residual}"
            assert float(res.objective) < E_init - 0.1
            assert_allclose(res.objective, res_bb.objective, atol=1e-8)
            assert_allclose(res.value.down.T @ res.value.down, jnp.eye(2), atol=1e-12)
            assert_allclose(res.value.up.T @ res.value.up, jnp.eye(2), atol=1e-12)

        assert_allclose(gs_bb.state.expect(H_hub), res_bb.objective, atol=1e-10)
        assert_allclose(gs_bb.state.down.T @ gs_bb.state.down, jnp.eye(2), atol=1e-12)
        assert_allclose(gs_bb.state.up.T @ gs_bb.state.up, jnp.eye(2), atol=1e-12)
        assert float(H_hub.variance_components(gs_bb.state).singles) < 1e-14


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

        # 2. Exact non-interacting canonical free-energy benchmark (U = 0) across BB, RCG, LBFGS, and driver.FreeEnergy.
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
            minimizers.RiemannianBB(tol=1e-8, max_steps=600),
            minimizers.RiemannianCG(gtol=1e-8, max_steps=600),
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
            H0, cs0, T=T, solver=minimizers.RiemannianBB(tol=1e-8, max_steps=600)
        ).solve(tol=1e-8, max_steps=600)
        assert_allclose(fe0.state.free_energy(H0, T), F_exact, atol=1e-9)
        assert_allclose(fe0.state.V_dn.T @ fe0.state.V_dn, jnp.eye(N), atol=1e-12)
        assert_allclose(fe0.state.V_up.T @ fe0.state.V_up, jnp.eye(N), atol=1e-12)

        # 3. Interacting finite-T Hubbard free energy (U = 2.5, complex hopping) via driver.FreeEnergy & RCG.
        H_int = operator.Hubbard(h_cplx, 2.5)
        cs_c0 = vqs.CanonicalSpinSlater.thermal_fermi_sea(
            h_cplx, n_dn=2, n_up=1, beta=0.3
        ).perturb(jax.random.PRNGKey(42), scale=0.5, unitary=True)
        F_init = float(cs_c0.free_energy(H_int, T))

        fe_bb = driver.FreeEnergy(
            H_int, cs_c0, T=T, solver=minimizers.RiemannianBB(tol=1e-8, max_steps=600)
        ).solve(tol=1e-8, max_steps=600)
        res_rcg = minimizers.minimize(
            H_int, cs_c0, solver=minimizers.RiemannianCG(gtol=1e-8, max_steps=600), T=T
        )
        assert bool(res_rcg.converged)
        F_bb = float(fe_bb.state.free_energy(H_int, T))
        assert F_bb < F_init - 0.1
        assert_allclose(F_bb, res_rcg.objective, atol=1e-8)
        assert_allclose(fe_bb.state.V_dn.conj().T @ fe_bb.state.V_dn, jnp.eye(N), atol=1e-12)
        assert_allclose(fe_bb.state.V_up.conj().T @ fe_bb.state.V_up, jnp.eye(N), atol=1e-12)

        # Incompatible bosonic Hamiltonian still raises TypeError.
        with pytest.raises(TypeError):
            driver.FreeEnergy(
                operator.Harmonic(jnp.eye(2)), cs0, T=T, solver="riemannian_bb"
            )
