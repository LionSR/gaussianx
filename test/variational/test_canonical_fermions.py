"""Tests for canonical (fixed-count) fermion spectrum, CanonicalSpinSlater, atomic Hubbard control, and two-leg gate-angle force (zero many-body ED)."""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import ortho_group, unitary_group

from gaussianx import operator, vqs
from gaussianx.gaussian import canonical, fermions, fock_slater


# ---------------------------------------------------------------------------
# Helpers (combinatorial check for tiny M=5 only; zero many-body ED)
# ---------------------------------------------------------------------------


def _exact_subset_stats(x_np: np.ndarray, n_occ: int):
    """Exact subset enumeration for tiny single-spin toy checks (M <= 6)."""
    M = len(x_np)
    subsets = list(itertools.combinations(range(M), n_occ))
    bits = np.zeros((len(subsets), M), dtype=np.float64)
    for row, comb in enumerate(subsets):
        bits[row, list(comb)] = 1.0
    logits = -(bits @ x_np)
    shift = np.max(logits)
    weights = np.exp(logits - shift)
    Z_shift = np.sum(weights)
    log_Z = shift + np.log(Z_shift)
    probs = weights / Z_shift
    m = probs @ bits
    centered = bits - m[None, :]
    Sigma = (centered * probs[:, None]).T @ centered
    S = -np.sum(np.where(probs > 0, probs * np.log(probs), 0.0))
    return log_Z, m, Sigma, S


def _log_binom_scalar(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


# ---------------------------------------------------------------------------
# Test 1: Canonical DP, edge sectors, shift invariance, limits, AD, sampler
# ---------------------------------------------------------------------------


def test_canonical_dp_exact_tiny_enumeration_and_ad():
    """Log partition, marginals, covariance, entropy, and AD match enumeration on M=5, n=2."""
    with jax.enable_x64():
        x = jnp.array([-1.7, -0.4, 0.3, 1.1, 2.2], dtype=jnp.float64)
        n_occ = 2
        log_Z_ref, m_ref, Sigma_ref, S_ref = _exact_subset_stats(np.asarray(x), n_occ)

        stats = canonical.canonical_stats(x, n_occ)
        assert_allclose(stats.log_partition, log_Z_ref, atol=1e-13)
        assert_allclose(stats.marginals, m_ref, atol=1e-13)
        assert_allclose(stats.entropy, S_ref, atol=1e-13)
        assert_allclose(canonical.canonical_log_partition(x, n_occ), log_Z_ref, atol=1e-13)
        assert_allclose(canonical.canonical_marginals(x, n_occ), m_ref, atol=1e-13)
        assert_allclose(canonical.canonical_entropy(x, n_occ), S_ref, atol=1e-13)

        Sigma = canonical.canonical_covariance(x, n_occ)
        assert_allclose(Sigma, Sigma_ref, atol=1e-13)
        assert_allclose(Sigma, Sigma.T, atol=1e-14)
        assert_allclose(Sigma @ jnp.ones_like(x), 0.0, atol=1e-13)

        # Fundamental thermodynamic identity: grad_x S = -Sigma @ x.
        grad_S = jax.grad(canonical.canonical_entropy)(x, n_occ)
        assert_allclose(grad_S, -(Sigma @ x), atol=1e-13)

        # Smooth 2nd derivative at uniform costs x = 0 (where delta = 0).
        zeros = jnp.zeros(5, dtype=jnp.float64)
        hess_S_zero = jax.hessian(canonical.canonical_entropy)(zeros, n_occ)
        Sigma_zero = canonical.canonical_covariance(zeros, n_occ)
        assert_allclose(hess_S_zero, -Sigma_zero, atol=1e-13)

        # Binary entropy matches fermions.mode_entropy identically.
        deltas = jnp.array([-80.0, -2.5, 0.0, 1.3, 80.0], dtype=jnp.float64)
        assert_allclose(
            canonical._binary_entropy_logit(deltas), fermions.mode_entropy(deltas), atol=1e-15
        )


def test_canonical_sampler_exactness_and_moments():
    """Verify backward canonical sampler count conservation, sorted indices, log_prob, and moments."""
    with jax.enable_x64():
        x = jnp.array([-1.5, -0.3, 0.4, 1.0, 1.9], dtype=jnp.float64)
        n_occ = 2
        log_Z = canonical.canonical_log_partition(x, n_occ)
        m_exact = canonical.canonical_marginals(x, n_occ)
        Sigma_exact = canonical.canonical_covariance(x, n_occ)

        # Single draw
        one = jax.jit(lambda k, z: canonical.canonical_sample(k, z, n_occ))(
            jax.random.PRNGKey(7), x
        )
        assert one.bits.shape == (5,)
        assert one.sorted_indices.shape == (2,)
        assert int(jnp.sum(one.bits)) == n_occ
        assert int(one.sorted_indices[0]) < int(one.sorted_indices[1])
        assert_allclose(one.log_prob, -jnp.dot(x, one.bits) - log_Z, atol=1e-13)

        # Batched draw (statistical moment check + exact per-sample invariants)
        n_samples = 40_000
        draws = jax.jit(lambda k, z: canonical.canonical_sample(k, z, n_occ, n_samples=n_samples))(
            jax.random.PRNGKey(123), x
        )
        assert draws.bits.shape == (n_samples, 5)
        assert draws.sorted_indices.shape == (n_samples, 2)
        assert draws.log_prob.shape == (n_samples,)
        assert bool(jnp.all(jnp.sum(draws.bits, axis=-1) == n_occ))
        assert bool(jnp.all((draws.bits == 0) | (draws.bits == 1)))
        assert bool(jnp.all(draws.sorted_indices[:, 0] < draws.sorted_indices[:, 1]))

        # Verify sorted_indices reconstruct bits exactly
        reconstructed = jnp.zeros_like(draws.bits).at[
            jnp.arange(n_samples)[:, None], draws.sorted_indices
        ].set(1)
        assert bool(jnp.array_equal(draws.bits, reconstructed))

        # Exact log_prob matches -x @ bits - logZ and is shift-invariant
        assert_allclose(draws.log_prob, -(draws.bits @ x) - log_Z, atol=1e-13)
        draws_shifted = canonical.canonical_sample(
            jax.random.PRNGKey(123), x + 10_000.0, n_occ, n_samples=256
        )
        assert_allclose(draws_shifted.log_prob, draws.log_prob[:256], atol=1e-11)

        # Empirical moments match exact marginals & covariance
        bits_f = np.asarray(draws.bits, dtype=np.float64)
        emp_m = bits_f.mean(axis=0)
        emp_cov = np.cov(bits_f, rowvar=False, ddof=0)
        assert_allclose(emp_m, m_exact, atol=0.01)
        assert_allclose(emp_cov, Sigma_exact, atol=0.015)


def test_canonical_edge_sectors_validation_and_shift_invariance():
    """Check empty (n=0), full (n=M), validation errors, and uniform shift invariance."""
    with jax.enable_x64():
        x = jnp.array([-2.3, 0.5, 1.1, 3.4], dtype=jnp.float64)

        # Empty sector n = 0
        s0 = canonical.canonical_stats(x, 0)
        assert float(s0.log_partition) == 0.0
        assert_allclose(s0.marginals, jnp.zeros(4), atol=0.0)
        assert float(s0.entropy) == 0.0
        assert_allclose(canonical.canonical_covariance(x, 0), jnp.zeros((4, 4)), atol=0.0)
        assert_allclose(jax.grad(canonical.canonical_entropy)(x, 0), jnp.zeros(4), atol=0.0)
        samp0 = canonical.canonical_sample(jax.random.PRNGKey(0), x, 0, n_samples=8)
        assert samp0.bits.shape == (8, 4) and bool(jnp.all(samp0.bits == 0))
        assert samp0.sorted_indices.shape == (8, 0)
        assert_allclose(samp0.log_prob, jnp.zeros(8), atol=0.0)

        # Full sector n = M
        sM = canonical.canonical_stats(x, 4)
        assert_allclose(sM.log_partition, -jnp.sum(x), atol=1e-14)
        assert_allclose(sM.marginals, jnp.ones(4), atol=0.0)
        assert float(sM.entropy) == 0.0
        assert_allclose(canonical.canonical_covariance(x, 4), jnp.zeros((4, 4)), atol=0.0)
        assert_allclose(jax.grad(canonical.canonical_log_partition)(x, 4), -jnp.ones(4), atol=0.0)
        assert_allclose(jax.grad(canonical.canonical_entropy)(x, 4), jnp.zeros(4), atol=0.0)
        sampM = canonical.canonical_sample(jax.random.PRNGKey(1), x, 4, n_samples=8)
        assert sampM.bits.shape == (8, 4) and bool(jnp.all(sampM.bits == 1))
        assert sampM.sorted_indices.shape == (8, 4)
        assert_allclose(sampM.log_prob, jnp.zeros(8), atol=0.0)

        # Validation errors
        with pytest.raises(ValueError):
            canonical.canonical_log_partition(x, -1)
        with pytest.raises(ValueError):
            canonical.canonical_log_partition(x, 5)
        with pytest.raises(TypeError):
            canonical.canonical_log_partition(x, True)

        # Uniform shift invariance: x -> x + 37.5
        shift = 37.5
        x_sh = x + shift
        st_a = canonical.canonical_stats(x, 2)
        st_b = canonical.canonical_stats(x_sh, 2)
        assert_allclose(st_b.log_partition, st_a.log_partition - 2 * shift, atol=1e-12)
        assert_allclose(st_b.marginals, st_a.marginals, atol=1e-14)
        assert_allclose(st_b.entropy, st_a.entropy, atol=1e-14)
        assert_allclose(
            canonical.canonical_covariance(x_sh, 2),
            canonical.canonical_covariance(x, 2),
            atol=1e-14,
        )


def test_canonical_extreme_low_t_degenerate_shell_and_high_t_large_m():
    """Verify cancellation-free entropy at |x|=80, degenerate-shell T->0 residual ln(C(d,k)), and high-T M=40, n=19."""
    with jax.enable_x64():
        # 1. Extreme |x| = 80 non-degenerate gapped spectrum: strictly non-negative, zero cancellation.
        x_gap = jnp.array([-80.0, -80.0, -80.0, 80.0, 80.0, 80.0], dtype=jnp.float64)
        st_gap = canonical.canonical_stats(x_gap, 3)
        assert float(st_gap.entropy) >= 0.0
        assert float(st_gap.entropy) < 1e-30
        assert_allclose(st_gap.marginals, jnp.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), atol=1e-15)
        g_gap = jax.grad(canonical.canonical_entropy)(x_gap, 3)
        assert bool(jnp.all(jnp.isfinite(g_gap)))

        # 2. Degenerate shell T -> 0 (beta = 80): 2 deep filled, d=5 degenerate at 0, 3 deep empty, n = 4 (k = 2 in shell).
        x_shell = jnp.array(
            [-80.0, -80.0, 0.0, 0.0, 0.0, 0.0, 0.0, 80.0, 80.0, 80.0], dtype=jnp.float64
        )
        S_shell = canonical.canonical_entropy(x_shell, 4)
        assert_allclose(S_shell, _log_binom_scalar(5, 2), atol=1e-13)
        m_shell = canonical.canonical_marginals(x_shell, 4)
        assert_allclose(m_shell[:2], 1.0, atol=1e-14)
        assert_allclose(m_shell[2:7], 2.0 / 5.0, atol=1e-14)
        assert_allclose(m_shell[7:], 0.0, atol=1e-14)

        # 3. High-T limit (x = 0) at M = 40, n = 19: exact ln(C(40, 19)) and hypergeometric moments.
        M, n = 40, 19
        x_zero = jnp.zeros(M, dtype=jnp.float64)
        st_hi = canonical.canonical_stats(x_zero, n)
        exact_log_binom = _log_binom_scalar(M, n)
        assert_allclose(st_hi.log_partition, exact_log_binom, rtol=1e-13, atol=1e-12)
        assert_allclose(st_hi.entropy, exact_log_binom, rtol=1e-13, atol=1e-12)
        p = n / M
        assert_allclose(st_hi.marginals, jnp.full(M, p), atol=1e-13)
        Sigma_hi = canonical.canonical_covariance(x_zero, n)
        diag_ref = p * (1.0 - p)
        off_ref = -p * (1.0 - p) / (M - 1)
        Sigma_ref = jnp.full((M, M), off_ref) + (diag_ref - off_ref) * jnp.eye(M)
        assert_allclose(Sigma_hi, Sigma_ref, atol=1e-13)


def test_canonical_functions_keep_float32():
    x32 = jnp.array([-80.0, 0.0, 0.0, 0.0, 80.0], dtype=jnp.float32)
    st32 = canonical.canonical_stats(x32, 2)
    assert st32.log_partition.dtype == jnp.float32
    assert st32.marginals.dtype == jnp.float32
    assert st32.entropy.dtype == jnp.float32
    assert_allclose(st32.entropy, math.log(3.0), atol=1e-5)
    assert canonical.canonical_covariance(x32, 2).dtype == jnp.float32
    samp32 = canonical.canonical_sample(jax.random.PRNGKey(5), x32, 2, n_samples=16)
    assert samp32.log_prob.dtype == jnp.float32


def test_canonical_statistics_of_a_batch():
    with jax.enable_x64():
        x_batch = jnp.array(
            [[-1.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 0.0], [-5.0, -1.0, 1.0, 5.0]],
            dtype=jnp.float64,
        )
        st_b = canonical.canonical_stats(x_batch, 2)
        assert st_b.log_partition.shape == (3,)
        assert st_b.marginals.shape == (3, 4)
        assert st_b.entropy.shape == (3,)
        assert_allclose(st_b.entropy[1], math.log(6.0), atol=1e-13)


def test_determinant_coefficients_are_sums_of_minors():
    """The coefficients of det(1 + w A) are the elementary symmetric polynomials of the eigenvalues of A."""
    rng = np.random.default_rng(2025)
    A = jnp.asarray(rng.normal(size=(2, 5, 5)) + 1j * rng.normal(size=(2, 5, 5)))
    for matrices in (A, A.real):
        levels = np.linalg.eigvals(np.asarray(matrices))
        for k in range(6):
            exact = [sum(math.prod(pick) for pick in itertools.combinations(row, k)) for row in levels.tolist()]
            found = canonical.determinant_coefficient(jnp.eye(5), matrices, k, 5)
            assert found.dtype == matrices.dtype
            assert_allclose(found, exact, rtol=1e-11, atol=1e-11)


def test_derivative_of_a_coefficient_that_vanishes():
    """For a matrix of rank 2, the sum of the minors with 3 rows is zero, but not its derivative."""
    rng = np.random.default_rng(2026)
    u, v, dA = (jnp.asarray(rng.normal(size=shape)) for shape in ((4, 2), (4, 2), (4, 4)))

    def third(A):
        return canonical.determinant_coefficient(jnp.eye(4), A, 3, 4)

    value, slope = jax.jvp(third, (u @ v.T,), (dA,))
    assert_allclose(value, 0.0, atol=1e-13)
    step = 1e-5
    difference = (third(u @ v.T + step * dA) - third(u @ v.T - step * dA)) / (2 * step)
    assert abs(difference) > 0.1
    assert_allclose(slope, difference, rtol=1e-8)


@pytest.mark.parametrize("n", range(5))
def test_canonical_trace_and_matrix_elements(n):
    """Traces and matrix elements agree with sums over all occupied modes, for two different sets of orbitals."""
    rng = np.random.default_rng(2027)
    ket, bra = (jnp.asarray(unitary_group.rvs(4, random_state=rng)) for _ in range(2))
    A = jnp.asarray(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    x = jnp.array([-1.3, 0.2, 0.9, 2.4])
    modes = fock_slater.sector_indices(4, n)
    weights = np.exp(-np.sum(np.asarray(x)[modes], axis=-1))
    weights /= weights.sum()

    def minors(matrix):
        return np.array([[np.linalg.det(np.asarray(matrix)[np.ix_(s, a)]) for a in modes] for s in modes])

    f, probability = canonical.grand_canonical(x, n)
    assert probability >= 1 / 5
    assert_allclose(jnp.sum(f), n, atol=0.5)
    assert_allclose(canonical.canonical_trace(A, x, n), np.sum(weights * np.diag(minors(A))), atol=1e-13)
    s, t = (jnp.asarray(modes[index]) for index in np.divmod(np.arange(len(modes) ** 2), len(modes)))
    elements = canonical.canonical_matrix_element(ket, bra, x, s, t).reshape(len(modes), -1)
    assert_allclose(elements, (minors(ket) * weights) @ minors(bra).conj().T, atol=1e-13)


@pytest.mark.parametrize(("dtype", "atol"), [(jnp.float64, 1e-13), (jnp.float32, 1e-5)])
def test_canonical_state_at_low_temperature(dtype, atol):
    """Costs of 10^4 give the Slater determinant of the lowest modes, and a degenerate pair its even mixture."""
    rng = np.random.default_rng(2028)
    V = jnp.asarray(ortho_group.rvs(6, random_state=rng), dtype=dtype)
    A = V[jnp.array([1, 2, 3, 4, 5, 0])].T @ V
    sites = jnp.asarray(fock_slater.sector_indices(6, 3))
    levels = 1e4 * jnp.array([-2.0, -1.0, 0.0, 0.0, 1.5, 3.0], dtype=dtype)
    for x, occupied in ((levels.at[2].add(-1e4), [[0, 1, 2]]), (levels, [[0, 1, 2], [0, 1, 3]])):
        elements = canonical.canonical_matrix_element(V, V, x, sites, sites[::-1])
        assert elements.dtype == dtype
        amplitudes = [fock_slater.slater_fock_amplitude(V[:, jnp.array(a)], sites) for a in occupied]
        assert_allclose(elements, sum(psi * psi[::-1] for psi in amplitudes) / len(occupied), atol=atol)
        minors = [jnp.linalg.det(A[jnp.ix_(jnp.array(a), jnp.array(a))]) for a in occupied]
        assert_allclose(canonical.canonical_trace(A, x, 3), sum(minors) / len(occupied), atol=atol)


def test_canonical_spin_slater_constructors():
    """Thermal, pure and Slater constructors have the exact entropy, free energy and Hubbard energy."""
    with jax.enable_x64():
        rng = np.random.default_rng(99)
        N = 4
        h_raw = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        h_mat = jnp.asarray(0.5 * (h_raw + h_raw.conj().T))
        U_site = jnp.array([1.2, 2.5, -0.7, 3.1], dtype=jnp.float64)
        H = operator.Hubbard(h_mat, U_site)

        state = vqs.CanonicalSpinSlater.thermal_fermi_sea(h_mat, n_dn=2, n_up=1, beta=1.3)
        assert state.n_sites == 4
        assert state.n_modes == 8
        assert state.sector == "spin_fermion"
        assert not state.is_pure()
        assert state.n_parameters == 2 * (N * N + N)
        assert_allclose(state.entropy("bits"), state.entropy("nats") / math.log(2.0), atol=1e-14)

        # Pure sector check
        pure_st = vqs.CanonicalSpinSlater.thermal_fermi_sea(h_mat, n_dn=0, n_up=4, beta=1.0)
        assert pure_st.is_pure()
        assert float(pure_st.entropy()) == 0.0

        # Non-interacting exact canonical free energy F = -T ln(Z_dn Z_up) at U = 0
        H0 = operator.Hubbard(h_mat, 0.0)
        beta = 1.3
        T = 1.0 / beta
        eps = jnp.linalg.eigvalsh(h_mat)
        F_exact = -T * (
            canonical.canonical_log_partition(beta * eps, 2)
            + canonical.canonical_log_partition(beta * eps, 1)
        )
        assert_allclose(state.free_energy(H0, T), F_exact, atol=1e-12)

        # from_spin_slater matches SpinSlater energy on complex Hermitian Hubbard
        evals, evecs = jnp.linalg.eigh(h_mat)
        slater = vqs.SpinSlater(down=evecs[:, :2], up=evecs[:, :3])
        can_from_sl = vqs.CanonicalSpinSlater.from_spin_slater(slater)
        assert_allclose(can_from_sl.expect(H), slater.expect(H), atol=1e-12)
        P_dn, P_up = can_from_sl.one_body_density()
        assert_allclose(P_dn, slater.down @ slater.down.conj().T, atol=1e-12)
        assert_allclose(P_up, slater.up @ slater.up.conj().T, atol=1e-12)


def test_retraction_and_samples_of_a_canonical_state():
    """`retract` restores unitary frames and centered levels, and samples stay in the particle-number sector."""
    with jax.enable_x64():
        rng = np.random.default_rng(99)
        N = 4
        h_raw = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        h_mat = jnp.asarray(0.5 * (h_raw + h_raw.conj().T))
        state = vqs.CanonicalSpinSlater.thermal_fermi_sea(h_mat, n_dn=2, n_up=1, beta=1.3)
        perturbed = vqs.CanonicalSpinSlater(
            V_dn=state.V_dn + 0.05 * jnp.asarray(rng.normal(size=(N, N))),
            V_up=state.V_up + 0.05 * jnp.asarray(rng.normal(size=(N, N))),
            x_dn=state.x_dn + 12.3,
            x_up=state.x_up - 7.8,
            n_dn=state.n_dn,
            n_up=state.n_up,
        ).retract()
        assert_allclose(perturbed.V_dn.conj().T @ perturbed.V_dn, jnp.eye(N), atol=1e-13)
        assert_allclose(perturbed.V_up.conj().T @ perturbed.V_up, jnp.eye(N), atol=1e-13)
        assert_allclose(jnp.mean(perturbed.x_dn), 0.0, atol=1e-14)
        assert_allclose(jnp.mean(perturbed.x_up), 0.0, atol=1e-14)

        # sample_labels: independent down/up draws in down-then-up order
        draw = state.sample_labels(jax.random.PRNGKey(42), n_samples=128)
        assert draw.bits.shape == (128, 8)
        assert bool(jnp.all(jnp.sum(draw.bits_dn, axis=-1) == 2))
        assert bool(jnp.all(jnp.sum(draw.bits_up, axis=-1) == 1))


# ---------------------------------------------------------------------------
# Test 2: Interacting atomic Hubbard benchmark across (L, n_dn, n_up) & beta*U
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_sites,n_dn,n_up",
    [(1, 0, 1), (4, 2, 2), (11, 6, 8), (32, 13, 16), (40, 40, 19)],
)
@pytest.mark.parametrize("beta_U", [-7.1, 0.0, 0.9, 10.0])
def test_atomic_hubbard_canonical_benchmark(n_sites, n_dn, n_up, beta_U):
    """CanonicalSpinSlater + conditional up-orbital permutation reproduces exact atomic Hubbard to < 1e-12."""
    with jax.enable_x64():
        oracle = canonical.atomic_hubbard_canonical(n_sites, n_dn, n_up, beta_U)

        # Reference canonical product state:
        #   V_dn = V_up = I_L,
        #   x_dn = 0 (uniform over all C(L, n_dn) down patterns),
        #   x_up = (beta*U on the first n_dn orbital slots, 0 on the remaining L - n_dn slots).
        # The spin-controlled unitary permutation W_perm maps up slots [0..n_dn-1] bijectively
        # onto the occupied down sites of each configuration |a_dn>, pulling back
        #   W_perm^dagger (sum_i n_{i,dn} n_{i,up}) W_perm = sum_{j < n_dn} n_{j,up}.
        eye = jnp.eye(n_sites, dtype=jnp.float64)
        x_dn = jnp.zeros(n_sites, dtype=jnp.float64)
        x_up = jnp.where(jnp.arange(n_sites) < n_dn, float(beta_U), 0.0)
        state = vqs.CanonicalSpinSlater(
            V_dn=eye, V_up=eye, x_dn=x_dn, x_up=x_up, n_dn=n_dn, n_up=n_up
        )

        # Exact pulled-back doublon count via canonical marginals (equivalently P_up diagonal).
        _, m_up = state.occupations()
        doublons = jnp.sum(m_up[:n_dn])
        entropy = state.entropy()
        free_energy_beta = beta_U * doublons - entropy

        assert_allclose(doublons, oracle.doublons, rtol=1e-12, atol=1e-12)
        assert_allclose(entropy, oracle.entropy, rtol=1e-12, atol=1e-12)
        assert_allclose(free_energy_beta, oracle.free_energy_beta, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Test 3: Four-site two-leg gate-angle force
# ---------------------------------------------------------------------------
