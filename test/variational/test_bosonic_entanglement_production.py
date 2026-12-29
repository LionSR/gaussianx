"""Unit tests for bosonic symplectic Lyapunov spectra and dynamical entanglement (arXiv:1710.04279)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm
from scipy.linalg import block_diag, eigh_tridiagonal
from scipy.special import entr
import numpy as np
import pytest

from gaussianx import dynamics, fock
from gaussianx.gaussian import bosons
from gaussianx.lattice import Lattice
from gaussianx.models import bosonic_instability as bi
from gaussianx.observable import entanglement as ent
from gaussianx.operator import Harmonic, OperatorSum
from gaussianx.operator.terms import boson_density_density_word, boson_quadratic_word


def _oscillators(omega_sq):
    """Symplectic generator of `H = (p^T p + q^T omega_sq q) / 2`."""
    omega_sq = np.asarray(omega_sq)
    return bosons.apply_sigma(jnp.asarray(block_diag(omega_sq, np.eye(len(omega_sq)))))


def _fock_entropies(delta, U, n, times, cutoff):
    """Von Neumann and Rényi-2 entropy of one mode after |n, n>, from all states below `cutoff` bosons per mode."""
    pairs = np.kron(np.diag([1.0, -1.0]), [[0.0, 1.0], [1.0, 0.0]])  # a_1^+ a_2^+ + a_1 a_2 = (x_1 x_2 - p_1 p_2) / 2
    words = (
        boson_quadratic_word(jnp.eye(2), kind="boson_hopping"),
        boson_quadratic_word(delta * pairs, kind="boson_quadrature"),
        boson_density_density_word(U * jnp.eye(2), normal_ordered=False),
    )
    space = fock.BosonFock(2, cutoff)
    H = fock.compile_operator(OperatorSum(terms=words, constant=0.0), space)
    psi0 = jnp.zeros(space.dim).at[n * cutoff + n].set(1.0)

    def entropies(psi):
        rho = fock.partial_trace(psi, space, keep=(0,))
        return fock.vn_entropy(rho), fock.renyi2_entropy(rho)

    return jax.vmap(entropies)(fock.evolve(H, psi0, times, dense_threshold=space.dim))


def _two_site_entropy(delta, t, n_bar=0.0, mu=0.0):
    """Closed-form entropy of one site for |delta| > 1, from n_bar bosons per site and real mu = <a_1 a_2>."""
    lam = math.sqrt(delta**2 - 1.0)
    diag = 2.0 * n_bar + 1.0
    growth = 2.0 * (delta**2 * diag + 2.0 * delta * mu)
    # The symplectic eigenvalue is diag + growth (sinh(lam t) / lam)^2; exp(2 lam t) stays out of the logarithm.
    decay = np.exp(-2.0 * lam * t)
    log_nu = 2.0 * lam * t + np.log(diag * decay + 0.25 * growth * (1.0 - decay) ** 2 / lam**2)
    return np.asarray(ent.boson_mode_renyi_entropy_from_log_nu(log_nu, 1.0))


def test_symplectic_preservation_and_overflow_free_log_svd_to_large_lambda_t():
    """S(t) preserves Omega and log-SVD stays finite and exact up to lambda*t = 40 and 150."""
    with jax.enable_x64():
        delta = 1.5
        K = bi.quadratic_generator(delta)
        lam = math.sqrt(delta * delta - 1.0)
        sigma = bosons.apply_sigma(jnp.eye(4, dtype=jnp.float64))

        # 1. Exact symplectic preservation S(t) Omega S(t)^T = Omega at moderate t
        for t_val in (0.0, 0.35, 1.0, 2.0):
            S_t = expm(t_val * K)
            defect = float(jnp.max(jnp.abs(S_t @ sigma @ S_t.T - sigma)))
            assert defect < 1e-13, f"Symplectic defect {defect} at t={t_val}"

        # 2. Overflow-free log-SVD evaluation up to lambda*t = 40 and lambda*t = 150
        # (at lambda*t = 150, e^{2*lambda*t} ~ 10^{130}, e^{4*lambda*t} ~ 10^{260})
        lt_vals = np.array([0.0, 0.5, 2.0, 10.0, 25.0, 40.0, 150.0])
        times = lt_vals / lam
        G0 = jnp.eye(4, dtype=jnp.float64)
        traj = ent.boson_gaussian_entanglement_trajectory(
            G0, K, times, [0], renyi_alphas=(1.0, 2.0, 3.0)
        )
        s1_exact = _two_site_entropy(delta, times)

        assert bool(jnp.all(jnp.isfinite(traj.von_neumann)))
        assert bool(jnp.all(jnp.isfinite(traj.renyi2)))
        assert bool(jnp.all(jnp.isfinite(traj.log_symplectic_eigenvalues)))
        np.testing.assert_allclose(np.asarray(traj.von_neumann), s1_exact, rtol=1e-12, atol=1e-12)

        # At lambda*t = 40: S_A ~ 2*lambda*t + log(0.5*(delta/lam)^2) + 1 - log(2)
        s_40_asymp = 80.0 + math.log(0.5 * (delta / lam) ** 2) + 1.0 - math.log(2.0)
        assert abs(float(traj.von_neumann[5]) - s_40_asymp) < 1e-11


@pytest.mark.parametrize("delta", [0.5, 1.0, 1.5])
def test_short_time_two_mode_quench_matches_boson_fock_exact(delta: float):
    """Gaussian covariance trajectory matches exact 2-mode BosonFock quench to < 1e-8."""
    with jax.enable_x64():
        times = np.array([0.0, 0.1, 0.25, 0.4])
        K = bi.quadratic_generator(delta)
        traj = ent.boson_gaussian_entanglement_trajectory(
            jnp.eye(4, dtype=jnp.float64), K, times, [0], renyi_alphas=(1.0, 2.0)
        )
        s1_fock, s2_fock = _fock_entropies(delta, 0.0, 0, times, cutoff=24)

        np.testing.assert_allclose(np.asarray(traj.von_neumann), s1_fock, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(np.asarray(traj.renyi2), s2_fock, atol=1e-10, rtol=1e-10)


def test_pair_probabilities_match_the_space_of_two_modes():
    """The pair states carry the whole evolution of |0, 0> and |1, 1>, also with an interaction."""
    with jax.enable_x64():
        times = np.array([0.0, 0.2, 0.5, 0.8])
        for n in (0, 1):
            s1, s2 = _fock_entropies(1.5, 0.05, n, times, cutoff=23)
            p = bi.pair_probabilities(1.5, 0.05, np.eye(2)[n], times, dim=23)
            np.testing.assert_allclose(entr(p).sum(axis=1), s1, atol=1e-10)
            np.testing.assert_allclose(-np.log((p**2).sum(axis=1)), s2, atol=1e-10)


def test_pair_probabilities_match_the_closed_form():
    """At Delta = 1 and U = 0 the probabilities after |m, m> are ratios of integers if q = t^2 is an integer."""
    m, q, dim = 10, 25, 3_000
    exact = []
    for n in range(dim):
        total = sum(math.comb(n, k) * math.comb(m, k) * (-q) ** (m - k) for k in range(m + 1))
        exact.append(total**2 * q**n / (q**m * (1 + q) ** (n + m + 1)))
    p = bi.pair_probabilities(1.0, 0.0, np.eye(m + 1)[m], [math.sqrt(q)], dim)
    np.testing.assert_allclose(p[0], exact, atol=1e-11)


def test_lyapunov_classification_linear_log_and_bounded_regimes():
    """Verify hyperbolic linear rate Lambda_A = h_KS, metastable Jordan C_A = n_meta/2, and stable oscillations."""
    with jax.enable_x64():
        # 1. Inverted oscillator, free particle and harmonic oscillator (Sec. II.A)
        for omega_sq, expected_cls in ((-1.0, "hyperbolic"), (0.0, "metastable_jordan"), (1.0, "stable")):
            spec = ent.symplectic_lyapunov_spectrum(_oscillators([[omega_sq]]))
            assert spec.classification == expected_cls
            assert spec.symplectic_defect < 1e-14

        # 2. Hyperbolic two-site model (Delta = 1.5): dS_A/dt -> Lambda_A = h_KS = 2*sqrt(Delta^2 - 1)
        K_hyp = bi.quadratic_generator(1.5)
        rate_hyp = ent.subsystem_lyapunov_rate(K_hyp, [0])
        expected_lam = 2.0 * math.sqrt(1.5**2 - 1.0)
        assert rate_hyp.spectrum.classification == "hyperbolic"
        assert abs(rate_hyp.ks_rate - expected_lam) < 1e-12
        assert abs(rate_hyp.lambda_A - expected_lam) < 1e-12
        assert rate_hyp.log_coeff_A == 0
        assert rate_hyp.is_generic

        t_lin = np.array([15.0, 25.0])
        traj_hyp = ent.boson_gaussian_entanglement_trajectory(
            jnp.eye(4, dtype=jnp.float64), K_hyp, t_lin, [0]
        )
        slope_lin = float((traj_hyp.von_neumann[1] - traj_hyp.von_neumann[0]) / (t_lin[1] - t_lin[0]))
        assert abs(slope_lin - rate_hyp.lambda_A) < 1e-12

        # 3. Metastable Jordan blocks: S_A(t) ~ (n_meta / 2) * ln(t)
        # Case 3a: Two-site Delta = 1.0 has two 2x2 Jordan blocks -> n_meta = 4, C_A = n_meta / 2 = 2
        K_meta2 = bi.quadratic_generator(1.0)
        rate_meta2 = ent.subsystem_lyapunov_rate(K_meta2, [0])
        assert rate_meta2.spectrum.classification == "metastable_jordan"
        assert rate_meta2.spectrum.metastable_dim == 4
        assert rate_meta2.lambda_A == 0.0
        assert rate_meta2.log_coeff_A == 2
        assert rate_meta2.log_coeff_A == rate_meta2.spectrum.metastable_dim // 2

        t_log = np.array([1e3, 1e5])
        traj_meta2 = ent.boson_gaussian_entanglement_trajectory(
            jnp.eye(4, dtype=jnp.float64), K_meta2, t_log, [0]
        )
        slope_log2 = float(
            (traj_meta2.von_neumann[1] - traj_meta2.von_neumann[0]) / math.log(t_log[1] / t_log[0])
        )
        assert abs(slope_log2 - 2.0) < 1e-6

        # Case 3b: n_j free particles mixed with 4 - n_j oscillators by a rotation have n_j Jordan blocks (n_meta = 2 n_j)
        rotation = np.linalg.qr(np.random.default_rng(5).normal(size=(4, 4)))[0]
        for n_j in (1, 2):
            K_jm = _oscillators(rotation @ np.diag([0.0] * n_j + [1.0] * (4 - n_j)) @ rotation.T)
            rate_jm = ent.subsystem_lyapunov_rate(K_jm, [0, 1])
            assert rate_jm.spectrum.classification == "metastable_jordan"
            assert rate_jm.spectrum.metastable_dim == 2 * n_j
            assert rate_jm.lambda_A == 0.0
            assert rate_jm.log_coeff_A == n_j
            traj_jm = ent.boson_gaussian_entanglement_trajectory(
                jnp.eye(8, dtype=jnp.float64), K_jm, np.array([1e3, 1e5]), [0, 1]
            )
            slope_jm = float(
                (traj_jm.von_neumann[1] - traj_jm.von_neumann[0]) / math.log(1e5 / 1e3)
            )
            assert abs(slope_jm - float(n_j)) < 5e-3

        # 4. Stable elliptic oscillator (Delta = 0.5): bounded quasi-periodic entropy
        K_stab = bi.quadratic_generator(0.5)
        rate_stab = ent.subsystem_lyapunov_rate(K_stab, [0])
        assert rate_stab.spectrum.classification == "stable"
        assert rate_stab.lambda_A == 0.0
        assert rate_stab.log_coeff_A == 0
        t_stab = np.linspace(0.0, 40.0, 200)
        traj_stab = ent.boson_gaussian_entanglement_trajectory(
            jnp.eye(4, dtype=jnp.float64), K_stab, t_stab, [0]
        )
        assert float(jnp.max(traj_stab.von_neumann)) < 1.0
        # Exact revival period pi / sqrt(1 - Delta^2)
        T_rev = math.pi / math.sqrt(1.0 - 0.5**2)
        traj_rev = ent.boson_gaussian_entanglement_trajectory(
            jnp.eye(4, dtype=jnp.float64), K_stab, [0.0, T_rev, 2.0 * T_rev], [0]
        )
        np.testing.assert_allclose(np.asarray(traj_rev.von_neumann), 0.0, atol=1e-13)


def test_multimode_chain_and_nongeneric_decoupled_subsystem():
    """Verify multi-mode Klein-Gordon chain rates (pure hyperbolic and mixed hyperbolic+Jordan) and decoupled zero rate."""
    with jax.enable_x64():
        # 1a. Pure hyperbolic 1D Klein-Gordon chain (N = 6, omega^2 = -1.2, c = 0.5 -> C_A = 0)
        ring = Lattice.rectangular((6,), pbc=True)
        K_pure_hyp = bosons.apply_sigma(Harmonic.from_lattice(ring, omega_sq=-1.2, coupling=0.5).h_b)
        rate_pure = ent.subsystem_lyapunov_rate(K_pure_hyp, [0, 1])
        assert rate_pure.spectrum.classification == "hyperbolic"
        assert rate_pure.log_coeff_A == 0
        assert rate_pure.lambda_A > 0.0
        assert rate_pure.lambda_A <= rate_pure.ks_rate + 1e-12

        t_chain = np.array([10.0, 16.0])
        traj_pure = ent.boson_gaussian_entanglement_trajectory(
            jnp.eye(12, dtype=jnp.float64), K_pure_hyp, t_chain, [0, 1]
        )
        slope_pure = float((traj_pure.von_neumann[1] - traj_pure.von_neumann[0]) / (t_chain[1] - t_chain[0]))
        assert abs(slope_pure - rate_pure.lambda_A) < 5e-3

        # 1b. Simultaneous hyperbolic + metastable Jordan chain (omega^2 = -1.5 -> k = +/-2pi/3 zero modes, C_A = 1)
        K_mix = bosons.apply_sigma(Harmonic.from_lattice(ring, omega_sq=-1.5, coupling=0.5).h_b)
        rate_mix = ent.subsystem_lyapunov_rate(K_mix, [0, 1])
        assert rate_mix.spectrum.classification == "hyperbolic"
        assert rate_mix.log_coeff_A == 1
        traj_mix = ent.boson_gaussian_entanglement_trajectory(
            jnp.eye(12, dtype=jnp.float64), K_mix, t_chain, [0, 1]
        )
        # Subtracting exact subleading C_A * ln(t) leaves Lambda_A * t + bounded X_A(t).
        s_corr = np.asarray(traj_mix.von_neumann) - rate_mix.log_coeff_A * np.log(t_chain)
        slope_corr = float((s_corr[1] - s_corr[0]) / (t_chain[1] - t_chain[0]))
        assert abs(slope_corr - rate_mix.lambda_A) < 1e-2

        # 2. Non-generic decoupled system: mode 0 harmonic, mode 1 inverted -> neither subsystem entangles
        h_dec = jnp.diag(jnp.array([1.0, -1.0, 1.0, 1.0], dtype=jnp.float64))
        K_dec = bosons.apply_sigma(h_dec)
        for sub in ([0], [1]):
            r_dec = ent.subsystem_lyapunov_rate(K_dec, sub)
            assert r_dec.lambda_A == 0.0
            assert r_dec.log_coeff_A == 0
            assert not r_dec.is_generic
            assert r_dec.generic_lambda_max > 0.99


def test_renyi_alpha_inequality_gaussian_bounds_and_common_rate():
    """Verify S_2 <= S_1 <= S_2 + (1 - ln 2)*N_A, full alpha-monotonicity, and identical asymptotic Lambda_A."""
    with jax.enable_x64():
        K = bi.quadratic_generator(1.5)
        rate = ent.subsystem_lyapunov_rate(K, [0])
        times = np.array([0.0, 0.5, 1.5, 5.0, 15.0, 25.0])
        alphas = (0.5, 1.0, 2.0, 3.0, math.inf)
        traj = ent.boson_gaussian_entanglement_trajectory(
            jnp.eye(4, dtype=jnp.float64), K, times, [0], renyi_alphas=alphas
        )

        # Monotonicity in alpha: S_{0.5} >= S_1 >= S_2 >= S_3 >= S_{inf}
        for a_lo, a_hi in zip(alphas[:-1], alphas[1:], strict=True):
            assert bool(jnp.all(traj.renyi[a_lo] >= traj.renyi[a_hi] - 1e-13))

        # Tight Gaussian bound (corrected sign of Eq. (267)): R_A <= S_A <= R_A + (1 - ln 2) * N_A
        gap = np.asarray(traj.von_neumann - traj.renyi2)
        assert float(np.min(gap)) >= -1e-14
        assert float(np.max(gap)) <= (1.0 - math.log(2.0)) + 1e-13
        # Asymptotic gap converges to 1 - ln 2
        assert abs(float(gap[-1]) - (1.0 - math.log(2.0))) < 1e-12

        # Identical asymptotic production rate Lambda_A across all alpha >= 1
        dt = times[-1] - times[-2]
        for a in (1.0, 2.0, 3.0, math.inf):
            slope_a = float((traj.renyi[a][-1] - traj.renyi[a][-2]) / dt)
            assert abs(slope_a - rate.lambda_A) < 1e-11

        # Non-Gaussian initial state |1, 1> and |ran> obey S_A(|psi>) <= S_A(rho_|psi>)
        t_check = np.array([0.0, 0.5, 1.0, 1.5])
        p1 = bi.pair_probabilities(1.5, 0.0, [0.0, 1.0], t_check, dim=400)
        tr_rho1 = ent.boson_gaussian_entanglement_trajectory(3.0 * jnp.eye(4), K, t_check, [0])
        assert np.all(entr(p1).sum(axis=1) <= np.asarray(tr_rho1.von_neumann) + 1e-12)

        # Exact match between analytic formula and trajectory for |ran> (nonzero mu)
        G_ran = bi.pair_covariance(np.random.default_rng(1710).random(51))
        n_bar = float(0.5 * (G_ran[0, 0] - 1.0))
        mu_re = float(0.5 * G_ran[0, 1])
        tr_ran = ent.boson_gaussian_entanglement_trajectory(G_ran, K, t_check, [0])
        s_an = _two_site_entropy(1.5, t_check, n_bar=n_bar, mu=mu_re)
        np.testing.assert_allclose(np.asarray(tr_ran.von_neumann), s_an, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_tridiagonal_pade_matches_dense_expm_and_converges_at_order_2p(order: int):
    """The Padé product is unitary for any step and its error falls as dt^(2p)."""
    with jax.enable_x64():
        rng = np.random.default_rng(order)
        dim = 40
        diag, offdiag = rng.normal(size=dim), rng.normal(size=dim - 1)
        psi0 = rng.normal(size=(dim, 3)) + 1j * rng.normal(size=(dim, 3))
        H = np.diag(diag) + np.diag(offdiag, 1) + np.diag(offdiag, -1)
        exact = np.asarray(expm(-1j * jnp.asarray(H))) @ psi0
        poles = dynamics.pade_poles(order)

        errors = []
        for n_steps in (16, 32):
            out = dynamics.tridiagonal_pade_evolve(
                jnp.asarray(diag), jnp.asarray(offdiag), jnp.asarray(psi0), 1.0 / n_steps, n_steps, poles
            )
            np.testing.assert_allclose(
                np.linalg.norm(out, axis=0), np.linalg.norm(psi0, axis=0), rtol=1e-13
            )
            errors.append(float(np.max(np.abs(np.asarray(out) - exact))))
        # Halving the step divides the global error by 2^(2p).
        assert errors[1] < 10.0 ** (-2 * order)
        assert abs(math.log2(errors[0] / errors[1]) - 2 * order) < 0.5


@pytest.mark.parametrize("delta", [1.0, 1.5])
def test_occupation_follows_the_symplectic_flow_for_non_gaussian_states(delta: float):
    """Under a quadratic Hamiltonian the occupation of any state evolves with exp(tK) (Eq. (77))."""
    dim, times = 8_000, np.linspace(0.0, 0.8, 5)
    rng = np.random.default_rng(7)
    for coeffs in (np.eye(11)[10], rng.random(61) * np.exp(2j * np.pi * rng.random(61))):
        with jax.enable_x64(False):  # The evolution scopes double precision itself.
            p = np.asarray(bi.pair_probabilities(delta, 0.0, coeffs, times, dim))
        with jax.enable_x64():
            K, Gamma0 = bi.quadratic_generator(delta), bi.pair_covariance(coeffs)
            gaussian = ent.boson_gaussian_entanglement_trajectory(Gamma0, K, times, [0])
        # The reduced state is diagonal in the Fock basis, so nu = 2 <n_1> + 1.
        occupation = 0.5 * np.expm1(np.asarray(gaussian.log_symplectic_eigenvalues[:, 0]))
        np.testing.assert_allclose(p @ np.arange(dim), occupation, rtol=1e-9)
        assert np.all(entr(p).sum(axis=1) <= np.asarray(gaussian.von_neumann) + 1e-10)


def test_pair_probabilities_match_the_eigenvectors_at_long_times():
    """The vacuum at Delta = 1 has an exponential tail of energies, which needs a smaller step than its variance."""
    with jax.enable_x64():
        times = np.array([1.0, 7.0, 30.0])
        energies, vectors = eigh_tridiagonal(*map(np.asarray, bi.pair_matrix(1.0, 1e-3, 1_000)))
        amplitudes = (vectors * vectors[0]) @ np.exp(-1j * np.outer(energies, times))
        p = bi.pair_probabilities(1.0, 1e-3, [1.0], times, dim=1_000)
        np.testing.assert_allclose(p, np.abs(amplitudes.T) ** 2, atol=1e-10)
