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


def _gram_defect(frame):
    """Distance of a frame, or a batch of frames, from orthonormal columns."""
    return frame.conj().mT @ frame - jnp.eye(frame.shape[-1])


def _negated(tangent):
    return jax.tree.map(jnp.negative, tangent)


def test_gaussian_manifold_steps_keep_pure_states_pure_and_thermal_states_mixed():
    """Retraction restores purity of pure covariances and leaves thermal covariances unchanged."""
    h_f = ng.lattice.open_chain_hopping(4, t=1.0)
    H_b = operator.Harmonic(jnp.diag(jnp.array([1.5, 1.2, 1.3, 1.1])))
    H_f = operator.fermion_quadratic_word(h_f)

    @jax.jit
    def pure_defects(key):
        boson = vqs.BosonGaussian.coherent(jnp.array([0.5 + 0.2j, -0.3 + 0.1j]))
        step = boson.retract_step(_negated(boson.riemannian_grad(jax.grad(H_b.energy)(boson))), 0.1)
        noisy = vqs.BosonGaussian(boson.Delta_R, boson.Gamma_b + 1e-4 * jnp.eye(4))
        bosonic = [bosons.purity_defect(s.Gamma_b) for s in (step, boson.perturb(key, scale=0.3), noisy.retract())]

        sea = vqs.FermionGaussian.fermi_sea(h_f, n_occ=2)
        step = sea.retract_step(_negated(sea.riemannian_grad(jax.grad(H_f.energy)(sea))), 0.2)
        fermionic = [s.Gamma_f @ s.Gamma_f - s.Gamma_f for s in (step, sea.perturb(key, scale=0.3))]
        return bosonic, fermionic

    for defect in jax.tree.leaves(pure_defects(jax.random.PRNGKey(42))):
        assert_allclose(defect, 0.0, atol=1e-12)

    @jax.jit
    def thermal(state, H, T, dt):
        descent = _negated(state.riemannian_grad(jax.grad(lambda s: s.expect(H) - T * s.entropy())(state)))
        step = state.retract_step(descent, dt)
        return state.retract(), state.entropy(), step.is_mixed_interior(), step.entropy()

    h_bdg = jnp.kron(jnp.diag(jnp.array([1.0, -1.0])), h_f)
    boson = vqs.BosonGaussian.thermal(jnp.diag(jnp.array([1.4, 1.8, 1.4, 1.8])), jnp.array([0.3, -0.2, 0.1, 0.4]))
    fermion = vqs.FermionGaussian.thermal(1.5 * h_bdg)
    for state, args in ((boson, (H_b, 0.8, 0.02)), (fermion, (H_f, 0.7, 0.05))):
        retracted, entropy, mixed, entropy_after = thermal(state, *args)
        for got, want in zip(jax.tree.leaves(retracted), jax.tree.leaves(state), strict=True):
            assert_allclose(got, want, atol=1e-14)
        assert entropy > 0.5
        assert mixed and entropy_after > 0.3


def test_ket_manifold_steps_preserve_frames_and_norms():
    """Orbital frames, Bogoliubov matrices, and coherent spins stay normalized; gradients are tangent."""
    h_f = ng.lattice.open_chain_hopping(4, t=1.0)

    def bogoliubov(state):
        return jnp.block([[state.U, state.V.conj()], [state.V, state.U.conj()]])

    @jax.jit
    def defects(key):
        sea = vqs.SlaterKet.fermi_sea(h_f, n_occ=2)
        slater = sea.perturb(key, scale=0.3, unitary=True)
        g = slater.riemannian_grad(jax.grad(lambda s: jnp.sum(s.orbitals.conj() * (h_f @ s.orbitals)).real)(slater))
        out = [
            _gram_defect(slater.orbitals),
            slater.orbitals.conj().T @ g.orbitals,
            _gram_defect(slater.retract_step(_negated(g), 0.1).orbitals),
        ]

        hfb = vqs.HFBKet.vacuum(3, dtype=jnp.complex128).perturb(key, scale=0.3, unitary=True)
        g = hfb.riemannian_grad(jax.grad(lambda s: jnp.sum(jnp.abs(s.V) ** 2))(hfb))
        out += [_gram_defect(bogoliubov(s)) for s in (hfb, hfb.retract_step(_negated(g), 0.1))]

        spin = vqs.SpinCoherent.from_angles(jnp.array([0.4, 1.2]), jnp.array([0.3, -0.5]))
        out.append(jnp.linalg.norm(spin.perturb(key, scale=0.2).q, axis=-1) - 1.0)

        sun = vqs.SUnCoherent(jnp.broadcast_to(jnp.eye(3, dtype=jnp.complex128), (2, 3, 3))).perturb(key, scale=0.2)
        g = sun.riemannian_grad(jax.grad(lambda s: jnp.sum(jnp.abs(s.u[:, 0, 0]) ** 2))(sun))
        generator = sun.u.conj().mT @ g.u
        out += [_gram_defect(sun.u), generator + generator.conj().mT]

        cluster = vqs.ClusterState(jnp.ones((2, 4), dtype=jnp.complex128) / 2.0, charges=jnp.ones((2, 2, 4)))
        moved = cluster.perturb(key, scale=0.2)
        out += [jnp.linalg.norm(moved.psi, axis=-1) - 1.0, moved.charges - cluster.charges]

        # Products and superpositions act on each factor or branch.
        product = vqs.ProductState((vqs.BosonGaussian.coherent(jnp.array([0.5 + 0.2j, -0.3 + 0.1j])), spin))
        moved = product.perturb(key, scale=0.2)
        out += [bosons.purity_defect(moved.factors[0].Gamma_b), jnp.linalg.norm(moved.factors[1].q, axis=-1) - 1.0]
        inner = product.tangent_inner(moved, moved)
        inner -= sum(f.tangent_inner(m, m) for f, m in zip(product.factors, moved.factors, strict=True))
        out.append(inner)

        superposition = vqs.GaussianSum.from_branches(jnp.array([0.7, 0.3]), [sea, slater]).normalize()
        out.append(_gram_defect(superposition.perturb(key, scale=0.15).branches.orbitals))
        mixture = vqs.GaussianMixture.from_weights(jnp.array([0.6, 0.4]), [sea, slater]).perturb(key, scale=0.15)
        g = mixture.riemannian_grad(jax.grad(lambda m: m.entropy())(mixture))
        return [*out, jnp.max(mixture.logits), jnp.sum(g.logits)]

    for defect in defects(jax.random.PRNGKey(42)):
        assert_allclose(defect, 0.0, atol=1e-12)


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


def test_canonical_spin_slater_manifold_protocol():
    """Every protocol method keeps `U(N)` frames and centered costs; the gradient is the Riesz vector of the energy."""
    N, T = 4, 0.8
    rng = np.random.default_rng(202)
    h = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    H = operator.Hubbard(jnp.asarray(0.5 * (h + h.conj().T)), 2.0)

    def frame_defects(state):
        """Distances of both frames from unitarity and of both costs from zero mean."""
        frames = (V.conj().T @ V - jnp.eye(N) for V in (state.V_dn, state.V_up))
        return [*frames, jnp.mean(state.x_dn), jnp.mean(state.x_up)]

    def tangent_defects(state, g):
        """Hermitian parts of `V^dag dV` and the means of the cost components."""
        generators = (V.conj().T @ dV for V, dV in ((state.V_dn, g.V_dn), (state.V_up, g.V_up)))
        return [*(A + A.conj().T for A in generators), jnp.mean(g.x_dn), jnp.mean(g.x_up)]

    @jax.jit
    def protocol(key):
        base = vqs.CanonicalSpinSlater.thermal_fermi_sea(H.hopping, n_dn=2, n_up=1, beta=0.4)
        free_energy = lambda s: s.free_energy(H, T)
        st = base.perturb(key, scale=0.45)
        rotated = base.perturb(key, scale=0.45, unitary=True)
        g_euc = jax.grad(free_energy)(st)
        g = st.riemannian_grad(g_euc)
        _, slope = jax.jvp(free_energy, (st,), (g,))
        descent = st.project_tangent(g_euc, real_time=False)
        moved = st.retract_step(descent, 0.15)
        defects = [
            *frame_defects(st), *frame_defects(rotated), *tangent_defects(st, g),
            *frame_defects(moved), *tangent_defects(moved, st.transport(g, moved)),
            *(a + b for a, b in zip(jax.tree.leaves(descent), jax.tree.leaves(g), strict=True)),
        ]
        return st, g_euc, defects, st.tangent_inner(g, g), slope

    st, g_euc, defects, norm, slope = protocol(jax.random.PRNGKey(31))
    for defect in defects:
        assert_allclose(defect, 0.0, atol=1e-13)
    assert_allclose(norm, slope, atol=1e-12)
    assert norm > 1e-2
    with pytest.raises(NotImplementedError):
        st.project_tangent(g_euc, real_time=True)


def test_canonical_free_energy_minimizers_reach_the_free_fermion_value():
    """At U = 0 every minimizer reaches the exact fixed-number free energy of free fermions."""
    N, T = 4, 0.8
    h = np.random.default_rng(202).normal(size=(N, N))
    h = jnp.asarray(0.5 * (h + h.T))
    H = operator.Hubbard(h, 0.0)
    eps = jnp.linalg.eigvalsh(h)
    F_exact = -T * sum(canonical.canonical_log_partition(eps / T, n) for n in (2, 1))

    @jax.jit
    def relax(key):
        state = vqs.CanonicalSpinSlater.thermal_fermi_sea(h, n_dn=2, n_up=1, beta=0.3).perturb(key, scale=0.5)
        solvers = (
            minimizers.RiemannianBB(tol=1e-8, max_steps=600),
            minimizers.RiemannianCG(gtol=1e-8, max_steps=600),
            minimizers.LBFGS(gtol=1e-8, max_steps=600),
        )
        results = [minimizers.minimize(H, state, solver=solver, T=T) for solver in solvers]
        return state.free_energy(H, T), results, [res.value.free_energy(H, T) for res in results]

    F_start, results, energies = relax(jax.random.PRNGKey(41))
    assert F_start > F_exact + 0.1
    for res, F in zip(results, energies, strict=True):
        assert res.converged
        assert_allclose([res.objective, F], F_exact, atol=1e-9)
        for V, x in ((res.value.V_dn, res.value.x_dn), (res.value.V_up, res.value.x_up)):
            assert_allclose(V.T @ V, np.eye(N), atol=1e-12)
            assert_allclose(jnp.mean(x), 0.0, atol=1e-13)
