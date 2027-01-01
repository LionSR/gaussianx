"""Tests for Layer-0 wigner primitives, Layer-1 WignerGaussianSum, and Layer-4 wigner_vmg and bosonic_codes."""

from __future__ import annotations

from copy import replace
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.gaussian import wigner
from gaussianx.models import bosonic_codes
from gaussianx.models.wigner_vmg import (
    KerrLatticeSpec,
    evolve_wigner_vmg,
    vmg_metric_and_force,
    vmg_tdvp_rhs,
)
from gaussianx.vqs import WignerGaussianSum


def _exact_kerr(spec: KerrLatticeSpec, cutoff: int, times: np.ndarray):
    """Occupation, parity and final density matrix of one mode that starts in the vacuum."""
    qutip = pytest.importorskip("qutip")
    a = qutip.destroy(cutoff)
    H, jumps = spec.lindblad_operators([a])
    observables = [a.dag() * a, qutip.qdiags((-1.0) ** np.arange(cutoff))]
    options = {"atol": 1e-12, "rtol": 1e-10, "store_final_state": True}
    result = qutip.mesolve(H, qutip.fock_dm(cutoff, 0), times, jumps, e_ops=observables, options=options)
    return *result.expect, result.final_state


def _wigner_function(rho, q_grid: np.ndarray, p_grid: np.ndarray) -> np.ndarray:
    """Wigner function `W[p, q]` of a density matrix in the Fock basis, for hbar = 1."""
    qutip = pytest.importorskip("qutip")
    return qutip.wigner(qutip.Qobj(rho), q_grid, p_grid, g=math.sqrt(2.0))


def _squeezed_coherent_fock(n_cut: int, alpha_c: complex, r: float, phi: float) -> np.ndarray:
    a = np.diag(np.sqrt(np.arange(1, n_cut, dtype=np.float64)), k=1).astype(np.complex128)
    ad = a.conj().T
    D = np.asarray(jax.scipy.linalg.expm(jnp.asarray(alpha_c * ad - np.conj(alpha_c) * a)))
    z = r * np.exp(1j * phi)
    S = np.asarray(jax.scipy.linalg.expm(jnp.asarray(0.5 * (np.conj(z) * (a @ a) - z * (ad @ ad)))))
    ket = D @ S @ np.eye(n_cut, 1)
    return ket @ ket.conj().T


def test_wigner_lindblad_matches_fock_ed_machine_precision():
    """Verify 1-mode local & 2-mode hopping/nonlocal Wigner Lindblad kernels against Fock ED."""
    with jax.enable_x64():
        n_cut = 52
        a = np.diag(np.sqrt(np.arange(1, n_cut, dtype=np.float64)), k=1).astype(np.complex128)
        ad = a.conj().T
        a2, ad2 = a @ a, ad @ ad

        rho1 = _squeezed_coherent_fock(n_cut, 0.30 - 0.20j, 0.20, 0.65)
        rho2 = _squeezed_coherent_fock(n_cut, -0.18 + 0.32j, 0.16, -0.95)
        mu1 = jnp.asarray([0.30, -0.20], dtype=jnp.float64) * math.sqrt(2.0)
        mu2 = jnp.asarray([-0.18, 0.32], dtype=jnp.float64) * math.sqrt(2.0)
        S1_b = wigner.squeezed_covariance_blocks(jnp.array([0.20]), jnp.array([0.65]))
        S2_b = wigner.squeezed_covariance_blocks(jnp.array([0.16]), jnp.array([-0.95]))
        S1_d = S1_b[0]
        S2_d = S2_b[0]

        U, Delta, G, gamma, eta = 1.3, 0.4, 0.7 - 0.5j, 0.8, 0.6
        H = 0.5 * U * (ad2 @ a2) + 0.5 * G * ad2 + 0.5 * np.conj(G) * a2 - Delta * (ad @ a)
        L_rho2 = (
            -1j * (H @ rho2 - rho2 @ H)
            + gamma * (a @ rho2 @ ad - 0.5 * (ad @ a @ rho2 + rho2 @ ad @ a))
            + eta * (a2 @ rho2 @ ad2 - 0.5 * (ad2 @ a2 @ rho2 + rho2 @ ad2 @ a2))
        )
        fock_ref = float(np.real(np.trace(rho1 @ L_rho2)))

        val_b = float(
            2.0
            * math.pi
            * jnp.real(
                wigner.liouvillian_pair_holomorphic_block(
                    mu1, S1_b, mu2, S2_b, U=U, Delta=Delta, G_re=G.real, G_im=G.imag, gamma=gamma, eta=eta
                )
            )
        )
        val_d = float(
            2.0
            * math.pi
            * jnp.real(
                wigner.liouvillian_pair_holomorphic_dense(
                    mu1, S1_d, mu2, S2_d, U=U, Delta=Delta, G_re=G.real, G_im=G.imag, gamma=gamma, eta=eta
                )
            )
        )
        assert abs(val_b - fock_ref) < 1e-12
        assert abs(val_d - fock_ref) < 1e-12
        assert abs(val_b - val_d) < 1e-14

        # Two-mode hopping + nonlocal jump operator (a_1 + a_2)
        n2 = 20
        a_s = np.diag(np.sqrt(np.arange(1, n2, dtype=np.float64)), k=1).astype(np.complex128)
        a1 = np.kron(a_s, np.eye(n2))
        a2m = np.kron(np.eye(n2), a_s)
        ad1, ad2m = a1.conj().T, a2m.conj().T

        rA = np.kron(
            _squeezed_coherent_fock(n2, 0.22 - 0.10j, 0.14, 0.4),
            _squeezed_coherent_fock(n2, -0.14 + 0.18j, 0.11, -0.5),
        )
        rB = np.kron(
            _squeezed_coherent_fock(n2, -0.10 + 0.20j, 0.09, 1.0),
            _squeezed_coherent_fock(n2, 0.18 - 0.12j, 0.13, 0.25),
        )
        muA = jnp.asarray([0.22, -0.10, -0.14, 0.18], dtype=jnp.float64) * math.sqrt(2.0)
        muB = jnp.asarray([-0.10, 0.20, 0.18, -0.12], dtype=jnp.float64) * math.sqrt(2.0)
        SA_b = wigner.squeezed_covariance_blocks(jnp.array([0.14, 0.11]), jnp.array([0.4, -0.5]))
        SB_b = wigner.squeezed_covariance_blocks(jnp.array([0.09, 0.13]), jnp.array([1.0, 0.25]))
        SA_d = wigner.blocks_to_dense(SA_b)
        SB_d = wigner.blocks_to_dense(SB_b)

        J_hop, kappa = 0.75, 0.45
        H_J = -J_hop * (ad1 @ a2m + ad2m @ a1)
        L_nl = math.sqrt(kappa) * (a1 + a2m)
        L_rB = -1j * (H_J @ rB - rB @ H_J) + (
            L_nl @ rB @ L_nl.conj().T - 0.5 * (L_nl.conj().T @ L_nl @ rB + rB @ L_nl.conj().T @ L_nl)
        )
        ref2 = float(np.real(np.trace(rA @ L_rB)))
        edges = jnp.array([[0, 1]], dtype=jnp.int32)
        v2_b = float(
            (2.0 * math.pi) ** 2
            * jnp.real(
                wigner.liouvillian_pair_holomorphic_block(
                    muA, SA_b, muB, SB_b, hop_edges=edges, J_hop=J_hop, nonlocal_edges=edges, kappa=kappa
                )
            )
        )
        v2_d = float(
            (2.0 * math.pi) ** 2
            * jnp.real(
                wigner.liouvillian_pair_holomorphic_dense(
                    muA, SA_d, muB, SB_d, hop_edges=edges, J_hop=J_hop, nonlocal_edges=edges, kappa=kappa
                )
            )
        )
        assert abs(v2_b - ref2) < 1e-11
        assert abs(v2_d - ref2) < 1e-11

        # One-body density matrix and parity of the first two-mode state
        observables = wigner.wigner_observables(jnp.ones(1), muA[None], jnp.zeros((1, 4)), SA_b[None], block_diag=True)
        g1 = [[np.trace(rA @ x.conj().T @ y) for y in (a1, a2m)] for x in (a1, a2m)]
        np.testing.assert_allclose(observables["g1"], g1, atol=1e-13)
        signs = (-1.0) ** np.add.outer(np.arange(n2), np.arange(n2)).ravel()
        np.testing.assert_allclose(observables["parity"], np.diag(rA).real @ signs, atol=1e-13)


def test_loss_channel_keeps_the_vacuum_covariance():
    """Pure loss rescales the mean by sqrt(eta) and leaves the vacuum covariance I/2 unchanged."""
    with jax.enable_x64():
        mu, S = wigner.gaussian_cptp_channel(jnp.array([1.0, -0.5]), 0.5 * jnp.eye(2), *wigner.loss_channel(0.7))
        np.testing.assert_allclose(mu, math.sqrt(0.7) * np.array([1.0, -0.5]), atol=1e-14)
        np.testing.assert_allclose(S, 0.5 * np.eye(2), atol=1e-14)


def test_measurement_based_gates():
    """Strongly squeezed ancillas without loss give the ideal gates, and lossy gates are completely positive."""
    with jax.enable_x64():
        for s in (1.0, -0.6):
            for (X, Y), ideal in (
                (bosonic_codes.realistic_pgate_cptp(s, 12.0), wigner.phase_gate_symplectic(s)),
                (bosonic_codes.realistic_cz_cptp(12.0, 1.0, 1.0, s), wigner.cz_symplectic(s)),
            ):
                np.testing.assert_allclose(X, ideal, atol=1e-14)
                np.testing.assert_allclose(Y, 0.0, atol=1e-10)
        for X, Y in (
            bosonic_codes.realistic_pgate_cptp(1.0, 1.0, eta_init=0.9, eta_bs=0.95, eta_det=0.97),
            bosonic_codes.realistic_cz_cptp(1.0, 0.95, 0.97),
        ):
            omega = np.kron(np.eye(len(X) // 2), [[0.0, 1.0], [-1.0, 0.0]])
            assert np.linalg.eigvalsh(Y + 0.5j * (omega - X @ omega @ X.T)).min() > 0.0


def test_magic_state_injection_applies_a_t_gate():
    """Teleporting a T state of 13 dB onto |+> gives the logical X, Y and Z outcomes of T|+>."""
    with jax.enable_x64():
        plus, magic = (
            WignerGaussianSum.from_gkp(math.sqrt(0.05), theta=0.5 * math.pi, phi=phi, weight_tol=1e-3)
            for phi in (0.0, -0.25 * math.pi)
        )
        magic = magic.apply_cptp(wigner.rotation_symplectic(0.5 * math.pi), 0.0)
        state = plus.kron(magic).apply_cptp(wigner.cz_symplectic(1.0), 0.0)
        readout = bosonic_codes.gkp_tgate_pauli_readout(state, key=jax.random.PRNGKey(0), n_shots=100)
        aligned = math.cos(math.pi / 8.0) ** 2
        for name, ideal, tolerance in (
            ("X", aligned, 2e-3),
            ("Z", 0.5, 2e-3),
            ("Ym", 1.0 - aligned, 2e-3),
            ("Yp", 1.0 - aligned, 2e-2),
        ):
            assert abs(readout[f"{name}_mean"] - ideal) < tolerance, name


@pytest.mark.slow
def test_vmg_1mode_kerr_matches_fock_ed():
    """Four Gaussians follow the driven, damped Kerr mode: occupation, parity, and final Wigner function match Fock space."""
    with jax.enable_x64():
        spec = KerrLatticeSpec(n_modes=1, U=0.2, Delta=0.1, G=0.3 + 0.3j, gamma=1.0, eta=0.0)
        n_exact, parity_exact, rho_exact = _exact_kerr(spec, 20, np.linspace(0.0, 1.0, 6))
        st0 = WignerGaussianSum.from_vacuum_spectators(
            1, 4, cov_kind="squeezed_cartesian", even_parity=True, spectator_weight=1e-3, seed=7
        )
        st_fin, ts, obs = evolve_wigner_vmg(
            st0,
            spec,
            t_final=1.0,
            dt=0.01,
            n_save=5,
            reg=1e-7,  # a smaller one amplifies roundoff of the initial state to errors of a few percent
            peak_normalized=True,
            relative_reg=True,
            integrator="rk4",
            observe=lambda s: (s.observables()["trace"], s.observables()["n_mean"], s.observables()["parity"]),
        )
        tr_t, n_t, par_t = obs
        assert float(jnp.max(jnp.abs(tr_t - 1.0))) < 1e-13
        assert float(jnp.max(jnp.abs(n_t - n_exact))) < 2e-3
        assert float(jnp.max(jnp.abs(par_t - parity_exact))) < 2e-3

        # Also check Wigner evaluation matches exact Fock Wigner function
        qs = np.linspace(-2.5, 2.5, 11)
        W_ed = _wigner_function(rho_exact, qs, qs)
        Q, P = np.meshgrid(qs, qs)
        xi = jnp.asarray(np.stack([Q, P], axis=-1))
        W_vmg = np.asarray(st_fin.eval(xi))
        assert float(np.max(np.abs(W_vmg - W_ed))) < 2e-3


def test_relative_regularization_scales_with_the_metric():
    """A relative regularization equals the absolute one times the mean diagonal of the metric."""
    with jax.enable_x64():
        M4 = 2
        spec4 = KerrLatticeSpec(
            n_modes=M4, U=0.2, Delta=0.0, G=0.5 + 0.5j, gamma=1.0, hop_edges=((0, 1),), J_hop=0.3
        )
        st4 = WignerGaussianSum.from_vacuum_spectators(
            M4, 4, cov_kind="squeezed_cartesian", even_parity=True, spectator_weight=1e-3, seed=11
        )

        @jax.jit
        def velocities(state):
            metric, _ = vmg_metric_and_force(state, spec4)
            scale = jnp.trace(metric) / len(metric)
            relative = vmg_tdvp_rhs(state, spec4, reg=1e-8, relative_reg=True)
            return relative, vmg_tdvp_rhs(state, spec4, reg=1e-8 * scale, relative_reg=False)

        rhs_rel, rhs_abs = velocities(st4)
        for a, b in zip(jax.tree.leaves(rhs_rel), jax.tree.leaves(rhs_abs)):
            np.testing.assert_allclose(a, b, atol=1e-12)


def test_velocity_derivative_matches_finite_differences():
    """The force contains the state twice, and its derivative needs both dependences; the Kerr rate `U` is traced too."""
    with jax.enable_x64():
        spec = KerrLatticeSpec(n_modes=1, U=0.2, Delta=0.1, G=0.3 + 0.3j, gamma=1.0, eta=0.4)
        state = WignerGaussianSum.from_vacuum_spectators(
            1, 2, cov_kind="squeezed_cartesian", even_parity=True, spectator_weight=0.2, seed=4
        )

        @jax.jit
        def velocity(theta, U):
            return vmg_tdvp_rhs(state.unpack_per_component(theta), replace(spec, U=U), reg=1e-3)

        theta, h = state.pack_per_component(), 1e-5
        step = h * jnp.asarray(np.random.default_rng(0).normal(size=theta.shape))
        _, change = jax.jvp(velocity, (theta, spec.U), (step, h))
        difference = 0.5 * (velocity(theta + step, spec.U + h) - velocity(theta - step, spec.U - h))
        np.testing.assert_allclose(change, difference, rtol=1e-6, atol=1e-6 * h)


@pytest.mark.parametrize(
    ("cov_kind", "even_parity", "peak_normalized"),
    [("squeezed", False, True), ("squeezed_cartesian", True, True), ("squeezed_cartesian", True, False)],
)
def test_velocity_of_many_modes_solves_the_equations_with_the_dense_metric(cov_kind, even_parity, peak_normalized):
    """With more modes than components the velocity comes from a smaller system that never forms the metric."""
    spec = KerrLatticeSpec.square_2d(3, U=4.0, Delta=-2.0, G=1.0, J=2.0, gamma=1.0, eta=1.0)
    state = WignerGaussianSum.from_vacuum_spectators(
        9, 2, cov_kind=cov_kind, even_parity=even_parity, spectator_weight=0.2, beta_spread=0.4, seed=4
    )

    def factors(theta):
        """Ratios of the weights in the two normalizations."""
        components = state.unpack_per_component(theta)
        return jnp.exp(jax.vmap(wigner.peak_beta_shift)(components.beta, components.covariances()))

    @jax.jit
    def velocities(theta):
        metric, force = vmg_metric_and_force(state, spec)
        if peak_normalized:
            jacobian = jax.jacfwd(lambda x: x.at[:, 0].multiply(factors(x)))(theta.at[:, 0].divide(factors(theta)))
            jacobian = jacobian.reshape(metric.shape)
            metric, force = jacobian.T @ metric @ jacobian, jacobian.T @ force
        shift = 1e-7 * jnp.trace(metric) / len(metric)
        expected = jnp.linalg.solve(metric + shift * jnp.eye(len(metric)), force)
        return vmg_tdvp_rhs(state, spec, peak_normalized=peak_normalized, preserve_trace=False).ravel(), expected

    velocity, expected = velocities(state.pack_per_component())
    np.testing.assert_allclose(velocity, expected, rtol=0, atol=1e-7 * np.abs(expected).max())


def test_dense_and_squeezed_covariances_give_the_same_force():
    """`cov_kind="dense"` stores the covariances themselves, not factors of them."""
    with jax.enable_x64():
        spec = KerrLatticeSpec.nonlocal_ring(3, U=0.5, G=0.4, kappa=0.3)
        squeezed = WignerGaussianSum.from_vacuum_spectators(3, 2, cov_kind="squeezed", spectator_weight=0.2, seed=4)
        dense = replace(squeezed, cov_params=wigner.blocks_to_dense(squeezed.covariances()), cov_kind="dense")
        centers = slice(None), slice(1 + 2 * 6)
        forces = [
            vmg_metric_and_force(state, spec)[1].reshape(state.pack_per_component().shape)[centers]
            for state in (squeezed, dense)
        ]
        np.testing.assert_allclose(*forces, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("block_diag", [False, True])
def test_shared_covariance_equals_equal_covariances(block_diag):
    """One covariance for all components gives the values and moments of the same covariance for each of them."""
    with jax.enable_x64():
        rng = np.random.default_rng(101)
        c = rng.normal(size=7) + 1j * rng.normal(size=7)
        alpha, beta = rng.normal(size=(2, 7, 4))
        xi = rng.normal(size=(19, 4))
        shared = wigner.squeezed_covariance_blocks(jnp.array([0.25, 0.4]), jnp.array([0.3, -0.7]))
        if not block_diag:
            A = rng.normal(size=(4, 4))
            shared = wigner.blocks_to_dense(shared) + 0.1 * (A @ A.T)
        each = jnp.broadcast_to(shared, (7, *shared.shape))
        same = partial(np.testing.assert_allclose, rtol=1e-13, atol=1e-13)
        for even_parity in (False, True):
            options = {"block_diag": block_diag, "even_parity": even_parity}
            values, moments = (partial(f, **options) for f in (wigner.wigner_eval, wigner.wigner_observables))
            same(values(xi, c, alpha, beta, shared), values(xi, c, alpha, beta, each))
            same(values(xi[0], c, alpha, beta, shared), values(xi, c, alpha, beta, each)[0])
            jax.tree.map(same, moments(c, alpha, beta, shared), moments(c, alpha, beta, each))


def test_wigner_lcg_kron_prune_compress():
    """Verify exact tensor product, weight pruning, and duplicate merging/cancellation."""
    with jax.enable_x64():
        cat_a = WignerGaussianSum.from_cat(1.1 - 0.3j, parity=+1)
        cat_b = WignerGaussianSum.from_cat(0.7 + 0.4j, parity=-1)
        # Explicit r keeps the Fock LCG weights O(1 / r^2) ~ 10 so products are testable to 1e-13;
        # the default r has cancelling weights ~ 1e8.
        fock_1 = WignerGaussianSum.from_fock(1, r=0.3)

        # Shared x Shared preserves cov_kind="shared"
        prod_ss = cat_a.kron(cat_b)
        assert prod_ss.is_shared_cov
        assert prod_ss.n_modes == 2
        assert prod_ss.n_gaussians == cat_a.n_gaussians * cat_b.n_gaussians

        rng = np.random.default_rng(7)
        xi_a = jnp.asarray(rng.normal(size=(15, 2)), dtype=jnp.float64)
        xi_b = jnp.asarray(rng.normal(size=(15, 2)), dtype=jnp.float64)
        xi_ab = jnp.concatenate([xi_a, xi_b], axis=1)
        np.testing.assert_allclose(
            prod_ss.eval(xi_ab), cat_a.eval(xi_a) * cat_b.eval(xi_b), rtol=1e-13, atol=1e-13
        )

        # Shared x Dense produces cov_kind="dense" and satisfies product identity
        prod_sd = cat_a.kron(fock_1)
        assert not prod_sd.is_shared_cov
        np.testing.assert_allclose(
            prod_sd.eval(xi_ab), cat_a.eval(xi_a) * fock_1.eval(xi_b), rtol=1e-13, atol=1e-13
        )

        # Duplicate merging + opposite-sign cancellation in compress()
        c0 = cat_a.c
        mu0 = cat_a.alpha + 1j * cat_a.beta
        S0 = cat_a.cov_params
        # Split component 0 into two halves + add a canceling +/- pair + tiny noise term
        c_dup = jnp.concatenate(
            [
                jnp.array([0.4 * c0[0], 0.6 * c0[0]]),
                c0[1:],
                jnp.array([0.25 + 0.1j, -0.25 - 0.1j, 1e-13]),
            ]
        )
        mu_dup = jnp.concatenate(
            [
                mu0[:1],
                mu0[:1],
                mu0[1:],
                jnp.array([[0.5, -0.2], [0.5, -0.2], [3.0, -3.0]], dtype=jnp.complex128),
            ],
            axis=0,
        )
        st_dup = WignerGaussianSum.from_terms(c_dup, mu_dup, S0)
        st_pruned = st_dup.prune(tol=1e-11)
        assert st_pruned.n_gaussians == st_dup.n_gaussians - 1
        st_comp = st_dup.compress(tol=1e-11, merge_tol=1e-9)
        assert st_comp.n_gaussians == cat_a.n_gaussians
        np.testing.assert_allclose(st_comp.eval(xi_a), cat_a.eval(xi_a), rtol=1e-13, atol=1e-13)


def test_wigner_homodyne_marginal_and_conditional():
    """Verify exact Bayes rule W(xi_A, x_B) = p(x_B) W_{A|x_B}(xi_A) on an entangled 2-mode state."""
    with jax.enable_x64():
        cat_a = WignerGaussianSum.from_cat(1.0, parity=+1)
        cat_b = WignerGaussianSum.from_cat(0.8j, parity=-1)
        st_sep = cat_a.kron(cat_b)

        # Apply 50:50 beamsplitter symplectic matrix to entangle modes 0 and 1
        inv_s2 = 1.0 / math.sqrt(2.0)
        X_bs = jnp.asarray(
            [
                [inv_s2, 0.0, inv_s2, 0.0],
                [0.0, inv_s2, 0.0, inv_s2],
                [-inv_s2, 0.0, inv_s2, 0.0],
                [0.0, -inv_s2, 0.0, inv_s2],
            ],
            dtype=jnp.float64,
        )
        st_ent = st_sep.apply_cptp(X_bs, jnp.zeros((4, 4), dtype=jnp.float64))
        assert st_ent.is_shared_cov

        # Integrate out p_1 numerically and compare with p(q_1) * W_{0|q_1}(q_0, p_0)
        p1_grid = jnp.linspace(-7.0, 7.0, 281, dtype=jnp.float64)
        dp1 = float(p1_grid[1] - p1_grid[0])
        q1_val = 0.42
        xi0_pts = jnp.asarray([[0.15, -0.25], [-0.8, 0.6], [1.1, 0.2]], dtype=jnp.float64)

        cond_st, prob_q1 = st_ent.homodyne_conditional(q1_val, modes=1, quadrature="q", return_prob=True)
        marg_q1 = st_ent.homodyne_marginal(jnp.asarray(q1_val), modes=1, quadrature="q")
        np.testing.assert_allclose(prob_q1, marg_q1, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(cond_st.observables()["trace"], 1.0, rtol=1e-13, atol=1e-13)

        # Numerical marginalization over p_1
        w_cond = cond_st.eval(xi0_pts)
        for idx in range(xi0_pts.shape[0]):
            xi_line = jnp.stack(
                [
                    jnp.full_like(p1_grid, xi0_pts[idx, 0]),
                    jnp.full_like(p1_grid, xi0_pts[idx, 1]),
                    jnp.full_like(p1_grid, q1_val),
                    p1_grid,
                ],
                axis=1,
            )
            num_int = float(jnp.sum(st_ent.eval(xi_line)) * dp1)
            np.testing.assert_allclose(float(prob_q1 * w_cond[idx]), num_int, rtol=1e-10, atol=1e-10)

        # Marginal probability integrates to 1 over q_1 and p_1 (and arbitrary angle)
        q_grid = jnp.linspace(-8.0, 8.0, 321, dtype=jnp.float64)
        dq = float(q_grid[1] - q_grid[0])
        for kw in ({"quadrature": "q"}, {"quadrature": "p"}, {"angles": 0.37}):
            p_vals = st_ent.homodyne_marginal(q_grid, modes=1, **kw)
            np.testing.assert_allclose(float(jnp.sum(p_vals) * dq), 1.0, rtol=1e-10, atol=1e-10)

        # Imperfect homodyne detector (meas_cov > 0) + per-component covariance path + jit/vmap
        st_dense = WignerGaussianSum.from_fock(1, r=0.3).kron(cat_b).apply_cptp(X_bs, jnp.zeros((4, 4)))
        assert not st_dense.is_shared_cov
        meas_cov = jnp.array([[0.18]], dtype=jnp.float64)
        cond_d, prob_d = st_dense.homodyne_conditional(
            0.3, modes=1, quadrature="p", meas_cov=meas_cov, return_prob=True
        )
        np.testing.assert_allclose(cond_d.observables()["trace"], 1.0, rtol=1e-12, atol=1e-12)
        assert float(prob_d) > 0.0

        # Many outcomes at once: mapping over homodyne_conditional
        terms, outcomes = st_ent.terms(), np.array([-0.5, 0.0, 0.6])
        *_, probs = jax.jit(jax.vmap(lambda r: wigner.homodyne_conditional(r, *terms, meas_indices=2)))(outcomes)
        np.testing.assert_allclose(
            probs, wigner.homodyne_marginal(outcomes, *terms, meas_indices=2), rtol=1e-13, atol=1e-13
        )

        # GKP readout along a direction after noise and a displacement by 0.3 times the outcome
        direction = np.array([math.cos(0.4), math.sin(0.4)])

        def readout(r):
            c, mu, S = st_ent.homodyne_conditional(r, modes=1, quadrature="q").terms()
            moved = WignerGaussianSum.from_terms(c, mu + 0.3 * r * direction, S + 0.05 * np.eye(2))
            return moved.gkp_bin_probability(angle=0.4)

        got = st_ent.gkp_bin_probability_given(outcomes, [0, 0, 1, 0], [*direction, 0.3, 0], noise=0.05)
        np.testing.assert_allclose(got, [readout(r) for r in outcomes], rtol=1e-12)


def test_wigner_builders_cat_fock_gkp_and_readout():
    """Verify cat, Fock, and GKP builders against Fock ED Wigner functions & numeric bin integrals."""
    with jax.enable_x64():
        n_cut = 40
        a = np.diag(np.sqrt(np.arange(1, n_cut, dtype=np.float64)), k=1).astype(np.complex128)
        ad = a.conj().T
        q_g = np.linspace(-3.0, 3.0, 17, dtype=np.float64)
        p_g = np.linspace(-3.0, 3.0, 15, dtype=np.float64)

        # 1. Exact cat states (parity +1 and -1, complex alpha, even_parity False/True)
        alpha_c = 0.85 - 0.45j
        D_p = np.asarray(jax.scipy.linalg.expm(jnp.asarray(alpha_c * ad - np.conj(alpha_c) * a)))
        D_m = np.asarray(jax.scipy.linalg.expm(jnp.asarray(-alpha_c * ad + np.conj(alpha_c) * a)))
        vac = np.eye(n_cut, 1)
        for parity in (+1, -1):
            ket = D_p @ vac + parity * (D_m @ vac)
            ket = ket / np.linalg.norm(ket)
            rho_cat = ket @ ket.conj().T
            W_ed = _wigner_function(rho_cat, q_g, p_g)
            for ep in (False, True):
                st_cat = WignerGaussianSum.from_cat(alpha_c, parity=parity, even_parity=ep)
                np.testing.assert_allclose(st_cat.eval_grid(q_g, p_g), W_ed, rtol=1e-11, atol=1e-11)

        # 2. Fock states |n><n| for n = 0, 1, 2, 3. The (n + 1)-term thermal sum is a forward
        # finite difference in x = r^2: truncation error O(r^2), cancelling weights O(r^{-2n}).
        # The default r = eps^(1 / (2n + 2)) balances the two and reaches 1e-3 up to n = 3.
        def fock_error(n, r=None):
            rho_n = np.zeros((n_cut, n_cut), dtype=np.complex128)
            rho_n[n, n] = 1.0
            st_fock = WignerGaussianSum.from_fock(n, r=r)
            return st_fock, float(np.max(np.abs(st_fock.eval_grid(q_g, p_g) - _wigner_function(rho_n, q_g, p_g))))

        for n in (0, 1, 2, 3):
            st_fock, err = fock_error(n)
            assert err < (1e-13 if n == 0 else 1e-3)
            obs = st_fock.observables()
            # sum(c) = 1 holds only up to round-off of the cancelling O(r^{-2n}) weights
            trace_tol = 8.0 * np.finfo(np.float64).eps * float(jnp.sum(jnp.abs(st_fock.c)))
            np.testing.assert_allclose(obs["trace"], 1.0, rtol=0.0, atol=trace_tol)
            np.testing.assert_allclose(obs["n_mean"], float(n), atol=2e-3)

        # First-order convergence in r^2: halving r divides the error by 4
        for n in (1, 2, 3):
            np.testing.assert_allclose(fock_error(n, 0.1)[1] / fock_error(n, 0.05)[1], 4.0, rtol=0.1)

        # 3. Finite-energy GKP states & Fourier bin readout vs numerical marginal integration
        delta = 0.35
        gkp_0 = WignerGaussianSum.from_gkp(delta, theta=0.0)
        gkp_1 = WignerGaussianSum.from_gkp(delta, theta=math.pi)
        gkp_plus = WignerGaussianSum.from_gkp(delta, theta=0.5 * math.pi, phi=0.0)
        assert gkp_0.is_shared_cov

        p0_q = float(gkp_0.gkp_bin_probability(quadrature="q"))
        p1_q = float(gkp_1.gkp_bin_probability(quadrature="q"))
        pp_q = float(gkp_plus.gkp_bin_probability(quadrature="q"))
        pp_p = float(gkp_plus.gkp_bin_probability(quadrature="p"))
        assert p0_q > 0.99
        assert p1_q < 0.01
        # Fourier duality |+_GKP> = F|0_GKP> commutes with the envelope exp(-Delta^2 n), so the
        # q/p readouts swap exactly.
        p0_p = float(gkp_0.gkp_bin_probability(quadrature="p"))
        np.testing.assert_allclose(pp_q, p0_p, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pp_p, p0_q, rtol=1e-12, atol=1e-12)

        # Adaptive quadrature of the homodyne marginal over the even bins of |0_GKP>
        from scipy.integrate import quad

        s = math.sqrt(math.pi)
        marg_0 = lambda x: float(gkp_0.homodyne_marginal(jnp.asarray(x), modes=0, quadrature="q"))
        p0_num = sum(quad(marg_0, (2 * n - 0.5) * s, (2 * n + 0.5) * s, epsabs=1e-13)[0] for n in range(-5, 6))
        np.testing.assert_allclose(p0_q, p0_num, rtol=0.0, atol=1e-11)


@pytest.mark.parametrize("integrator", ["rk4", "dopri5", "tsit5"])
def test_vmg_integrators_solve_gaussian_dynamics(integrator):
    """One squeezed Gaussian is exact for a lossless squeezing drive, so every integrator reproduces Fock space."""
    with jax.enable_x64():
        spec = KerrLatticeSpec(n_modes=1, U=0.0, Delta=0.1, G=0.3 + 0.3j, gamma=0.0, eta=0.0)
        n_exact, _, _ = _exact_kerr(spec, 20, np.linspace(0.0, 0.2, 3))
        _, _, (trace, occupation) = evolve_wigner_vmg(
            WignerGaussianSum.from_vacuum_spectators(1, 1, cov_kind="squeezed_cartesian", even_parity=False, seed=7),
            spec,
            t_final=0.2,
            dt=0.01,
            n_save=2,
            peak_normalized=integrator == "rk4",
            integrator=integrator,
            rtol=1e-7,
            atol=1e-9,
            observe=lambda s: (s.observables()["trace"], s.observables()["n_mean"]),
        )
        assert occupation[-1] > 5e-3
        np.testing.assert_allclose(trace, 1.0, atol=1e-13)
        np.testing.assert_allclose(occupation, n_exact, atol=1e-7)


def test_vmg_reports_too_many_steps():
    """An evolution that needs more than `max_steps` steps raises an error or returns infinite values."""
    start = WignerGaussianSum.from_vacuum_spectators(1, 1, cov_kind="squeezed_cartesian", even_parity=True)
    options = {"t_final": 1.0, "dt": 1e-3, "n_save": 10, "integrator": "tsit5", "max_steps": 3}
    evolve = partial(evolve_wigner_vmg, start, KerrLatticeSpec(n_modes=1, G=1.0), **options)
    final, _, weights = evolve(throw=False, observe=lambda state: state.c)
    assert np.isfinite(weights[:2]).all() and np.isinf(weights[2:]).all() and np.isinf(final.c).all()
    with pytest.raises(RuntimeError, match="maximum number of solver steps"):
        jax.block_until_ready(evolve())  # a GPU reports the error when the result is ready


def test_vmg_rejects_unknown_integrators():
    start = WignerGaussianSum.from_vacuum_spectators(1, 1, cov_kind="squeezed_cartesian", even_parity=False, seed=7)
    with pytest.raises(ValueError, match="Unknown integrator"):
        evolve_wigner_vmg(start, KerrLatticeSpec(n_modes=1), t_final=0.3, integrator="euler")


def test_homodyne_samples_of_a_density_with_negative_and_complex_terms():
    """The sample moments equal the moments of the density."""
    with jax.enable_x64():
        # The third term is 0.9 cos(2x) times the first Gaussian, and the sum is positive.
        c = jnp.array([1.2, -0.2, 0.9 * math.exp(-2.0)])
        c, mu, var = c / c.sum(), jnp.array([0.0, 0.0, 2.0j]), jnp.array([1.0, 0.5, 1.0])
        x = wigner.sample_homodyne_1d(jax.random.PRNGKey(0), c, mu, var, n_samples=40_000)
        for power, moment in ((1, mu), (2, mu**2 + var), (4, mu**4 + 6.0 * mu**2 * var + 3.0 * var**2)):
            error = jnp.mean(x**power) - jnp.sum(c * moment).real
            assert abs(error) < 4.0 * jnp.std(x**power) / 200.0


def test_sample_homodyne_1d_signals_exhaustion_with_nan_and_count():
    """Low-acceptance LCG envelopes leave unfilled slots NaN and report accepted count < n_samples."""
    with jax.enable_x64():
        c = jnp.array([1e9, 1.0 - 1e9], dtype=jnp.float64)
        mu = jnp.array([0.0, 0.0], dtype=jnp.float64)
        var = jnp.array([1.0, 1.0], dtype=jnp.float64)
        samples, count = wigner.sample_homodyne_1d(
            jax.random.PRNGKey(0), c, mu, var, n_samples=16, batch_size=8, max_rounds=1, return_count=True
        )
        n_acc = int(count)
        assert n_acc < 16
        assert bool(jnp.all(jnp.isfinite(samples[:n_acc])))
        assert bool(jnp.all(jnp.isnan(samples[n_acc:])))
