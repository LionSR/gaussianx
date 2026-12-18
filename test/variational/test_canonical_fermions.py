"""Tests for canonical (fixed-count) fermion spectrum, CanonicalSpinSlater, atomic Hubbard control, and two-leg gate-angle force (zero many-body ED)."""

import itertools
import math
import os
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import operator, vqs
from gaussianx.gaussian import canonical, fermions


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
    """Verify DP tables, logZ, marginals, covariance, HVP, entropy, and AD on M=5, n=2."""
    with jax.enable_x64():
        x = jnp.array([-1.7, -0.4, 0.3, 1.1, 2.2], dtype=jnp.float64)
        n_occ = 2
        log_Z_ref, m_ref, Sigma_ref, S_ref = _exact_subset_stats(np.asarray(x), n_occ)

        tables = canonical.canonical_dp_tables(x, n_occ)
        assert tables.log_table.shape == (6, 3)
        assert tables.entropy_table.shape == (6, 3)
        assert_allclose(tables.log_table[5, 2] - 2 * tables.center, log_Z_ref, atol=1e-13)
        assert_allclose(tables.entropy_table[5, 2], S_ref, atol=1e-13)
        # Unreachable cells (r > j) are -inf in log_table and 0 in entropy_table.
        assert bool(jnp.isneginf(tables.log_table[0, 1]))
        assert bool(jnp.isneginf(tables.log_table[1, 2]))
        assert float(tables.entropy_table[0, 1]) == 0.0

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

        v = jnp.array([0.5, -1.2, 0.7, 2.0, -0.3], dtype=jnp.float64)
        hvp = canonical.canonical_covariance_hvp(x, n_occ, v)
        assert_allclose(hvp, Sigma @ v, atol=1e-13)

        # Fundamental thermodynamic identity: grad_x S = -Sigma @ x.
        grad_S = jax.grad(canonical.canonical_entropy)(x, n_occ)
        assert_allclose(grad_S, -(Sigma @ x), atol=1e-13)

        # Smooth 2nd derivative at uniform costs x = 0 (where delta = 0).
        zeros = jnp.zeros(5, dtype=jnp.float64)
        hess_S_zero = jax.hessian(canonical.canonical_entropy)(zeros, n_occ)
        Sigma_zero = canonical.canonical_covariance(zeros, n_occ)
        assert_allclose(hess_S_zero, -Sigma_zero, atol=1e-13)

        # Differentiating through canonical_dp_tables produces zero NaNs.
        g_tab = jax.grad(lambda z: canonical.canonical_dp_tables(z, n_occ).log_table[-1, -1])(x)
        assert bool(jnp.all(jnp.isfinite(g_tab)))
        assert_allclose(-g_tab, m_ref - n_occ / 5.0, atol=1e-13)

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
        v = jnp.array([1.0, -0.5, 0.25, -2.0], dtype=jnp.float64)

        # Empty sector n = 0
        s0 = canonical.canonical_stats(x, 0)
        assert float(s0.log_partition) == 0.0
        assert_allclose(s0.marginals, jnp.zeros(4), atol=0.0)
        assert float(s0.entropy) == 0.0
        assert_allclose(canonical.canonical_covariance(x, 0), jnp.zeros((4, 4)), atol=0.0)
        assert_allclose(canonical.canonical_covariance_hvp(x, 0, v), jnp.zeros(4), atol=0.0)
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
        assert_allclose(canonical.canonical_covariance_hvp(x, 4, v), jnp.zeros(4), atol=0.0)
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


@pytest.mark.slow
def test_canonical_float32_and_batching_and_exterior_trace():
    """Check float32 dtype preservation, batched inputs, and exterior_trace_fourier on complex/singular matrices."""
    # Float32 checks (without x64 forcing upcast)
    x32 = jnp.array([-80.0, 0.0, 0.0, 0.0, 80.0], dtype=jnp.float32)
    st32 = canonical.canonical_stats(x32, 2)
    assert st32.log_partition.dtype == jnp.float32
    assert st32.marginals.dtype == jnp.float32
    assert st32.entropy.dtype == jnp.float32
    assert_allclose(st32.entropy, math.log(3.0), atol=1e-5)
    assert canonical.canonical_covariance(x32, 2).dtype == jnp.float32
    samp32 = canonical.canonical_sample(jax.random.PRNGKey(5), x32, 2, n_samples=16)
    assert samp32.log_prob.dtype == jnp.float32

    with jax.enable_x64():
        # Batched leading axes
        x_batch = jnp.array(
            [[-1.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 0.0], [-5.0, -1.0, 1.0, 5.0]],
            dtype=jnp.float64,
        )
        st_b = canonical.canonical_stats(x_batch, 2)
        assert st_b.log_partition.shape == (3,)
        assert st_b.marginals.shape == (3, 4)
        assert st_b.entropy.shape == (3,)
        assert_allclose(st_b.entropy[1], math.log(6.0), atol=1e-13)

        # exterior_trace_fourier: general complex non-Hermitian matrix vs e_n(eigvals)
        rng = np.random.default_rng(2025)
        A_c = jnp.asarray(rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5)))
        eigs = np.linalg.eigvals(np.asarray(A_c))
        for k in range(6):
            ref = sum(np.prod(comb) for comb in itertools.combinations(eigs, k)) if k > 0 else 1.0
            got = canonical.exterior_trace_fourier(A_c, k)
            assert_allclose(got, ref, rtol=1e-11, atol=1e-11)

        # Tilt independence
        c2_auto = canonical.exterior_trace_fourier(A_c, 2)
        for t in (0.25, 1.0, 3.1):
            assert_allclose(canonical.exterior_trace_fourier(A_c, 2, tilt=t), c2_auto, rtol=1e-11)

        # Singular matrix (rank 2 out of 4): C_2 != 0, C_3 == 0, smooth AD verified by FD
        u = jnp.array([[1.0, 0.0], [0.5, 1.0], [-0.3, 0.7], [0.2, -0.4]], dtype=jnp.float64)
        v = jnp.array([[0.8, -0.2], [0.1, 0.9], [0.4, 0.3], [-0.5, 0.6]], dtype=jnp.float64)
        A_sing = u @ v.T
        assert_allclose(canonical.exterior_trace_fourier(A_sing, 3), 0.0, atol=1e-13)

        dA = jnp.asarray(rng.normal(size=(4, 4)))
        for k in (2, 3):
            _, jvp_val = jax.jvp(lambda M: canonical.exterior_trace_fourier(M, k), (A_sing,), (dA,))
            h = 1e-6
            fd_val = (
                canonical.exterior_trace_fourier(A_sing + h * dA, k)
                - canonical.exterior_trace_fourier(A_sing - h * dA, k)
            ) / (2.0 * h)
            assert jnp.isfinite(jvp_val)
            assert_allclose(jvp_val, fd_val, atol=1e-9)

        # Batched exterior_trace_fourier and float32 check
        A_b = jnp.stack([A_c, 2.0 * A_c], axis=0)
        c2_b = canonical.exterior_trace_fourier(A_b, 2)
        assert_allclose(c2_b, jnp.array([c2_auto, 4.0 * c2_auto]), rtol=1e-11)
        A32 = jnp.eye(4, dtype=jnp.float32) * 2.0
        c2_32 = canonical.exterior_trace_fourier(A32, 2)
        assert c2_32.dtype == jnp.float32
        assert_allclose(c2_32, 24.0, rtol=1e-5)


@pytest.mark.slow
def test_canonical_spin_slater_contracts_hubbard_and_equinox():
    """Verify CanonicalSpinSlater PyTree/jit/vmap/grad/Equinox round-trip, constructors, and Hubbard.energy."""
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

        # retract restores unitarity and zero-centered costs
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

        # PyTree flatten/unflatten, jit, grad, vmap, and Equinox checkpoint round-trip
        leaves, treedef = jax.tree.flatten(state)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        assert jax.tree.all(jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), state, rebuilt))

        val, grad = jax.jit(jax.value_and_grad(lambda st: st.free_energy(H, T)))(state)
        assert jnp.isfinite(val)
        assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grad))

        batched = jax.tree.map(lambda a: jnp.stack([a, a], axis=0), state)
        vals = jax.jit(jax.vmap(lambda st: st.free_energy(H, T)))(batched)
        assert_allclose(vals, jnp.array([val, val]), rtol=1e-12)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "CanonicalSpinSlater.eqx")
            eqx.tree_serialise_leaves(path, state)
            restored = eqx.tree_deserialise_leaves(path, state)
            assert jax.tree.all(
                jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), state, restored)
            )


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


def test_atomic_hubbard_conditional_permutation_sample_identity():
    """Verify sample-by-sample that permuting costly up orbitals onto occupied down sites matches sum_{j<n_dn} b_{up,j}."""
    with jax.enable_x64():
        L, n_dn, n_up, beta_U = 11, 6, 8, 2.3
        eye = jnp.eye(L, dtype=jnp.float64)
        x_dn = jnp.zeros(L, dtype=jnp.float64)
        x_up = jnp.where(jnp.arange(L) < n_dn, beta_U, 0.0)
        state = vqs.CanonicalSpinSlater(
            V_dn=eye, V_up=eye, x_dn=x_dn, x_up=x_up, n_dn=n_dn, n_up=n_up
        )
        draws = state.sample_labels(jax.random.PRNGKey(314), n_samples=64)
        bits_dn = np.asarray(draws.bits_dn)
        bits_up = np.asarray(draws.bits_up)

        for s in range(64):
            occ_dn = np.flatnonzero(bits_dn[s] == 1)
            empty_dn = np.flatnonzero(bits_dn[s] == 0)
            # Conditional permutation pi_{a_dn}: slot j < n_dn -> occ_dn[j], slot j >= n_dn -> empty_dn[j - n_dn].
            permuted_up = np.zeros(L, dtype=np.int32)
            permuted_up[occ_dn] = bits_up[s, :n_dn]
            permuted_up[empty_dn] = bits_up[s, n_dn:]
            doublon_after_perm = int(np.sum(bits_dn[s] * permuted_up))
            pulled_back = int(np.sum(bits_up[s, :n_dn]))
            assert doublon_after_perm == pulled_back


# ---------------------------------------------------------------------------
# Test 3: Four-site two-leg gate-angle force + state-only negative control (ZERO ED)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("phi", [0.0, 0.9])
@pytest.mark.parametrize("complex_frames", [False, True])
def test_four_site_two_leg_gate_angle_force_and_state_only_negative_control(phi, complex_frames):
    """Verify two-leg differentiation of W_theta^dagger H W_theta against exterior-trace oracle & FD; state-only gives 0."""
    with jax.enable_x64():
        L = 4
        n_dn, n_up = 2, 2
        T = 1.0
        x = jnp.array([-2.0, -0.8, 0.8, 2.0], dtype=jnp.float64)
        theta = jnp.asarray(0.61, dtype=jnp.float64)
        tau = -jnp.exp(1j * phi)

        # Generator J = |3><1| - |1><3| and exact one-body rotation g(t) = exp(t J).
        J = jnp.zeros((L, L), dtype=jnp.float64).at[3, 1].set(1.0).at[1, 3].set(-1.0)
        J2 = J @ J

        def g_rot(t):
            return jnp.eye(L, dtype=jnp.float64) + jnp.sin(t) * J + (1.0 - jnp.cos(t)) * J2

        assert_allclose(g_rot(theta), jax.scipy.linalg.expm(theta * J), atol=1e-14)

        # Canonical reference state with nonzero <c_{0,dn}^dagger c_{2,dn}> = P_dn[2, 0].
        # Case complex_frames=False keeps V_up = I_4 so C_2(A_up g(t)) also has an exact closed form.
        # Case complex_frames=True uses complex unitaries (V_dn, V_up) so C_2(A_up g(-t)) != C_2(A_up g(+t)).
        gen_dn = (
            jnp.zeros((L, L), dtype=jnp.float64).at[2, 0].set(0.55).at[0, 2].set(-0.55)
            + jnp.zeros((L, L), dtype=jnp.float64).at[1, 0].set(0.25).at[0, 1].set(-0.25)
        )
        if complex_frames:
            gen_dn_c = gen_dn + 1j * (
                jnp.zeros((L, L), dtype=jnp.float64).at[2, 0].set(0.3).at[0, 2].set(0.3)
                + jnp.zeros((L, L), dtype=jnp.float64).at[3, 2].set(-0.2).at[2, 3].set(-0.2)
            )
            gen_up_c = (
                jnp.zeros((L, L), dtype=jnp.float64).at[1, 0].set(0.4).at[0, 1].set(-0.4)
                + 1j
                * (
                    jnp.zeros((L, L), dtype=jnp.float64).at[3, 0].set(0.35).at[0, 3].set(0.35)
                    + jnp.zeros((L, L), dtype=jnp.float64).at[2, 1].set(0.25).at[1, 2].set(0.25)
                )
            )
            V_dn = jax.scipy.linalg.expm(gen_dn_c)
            V_up = jax.scipy.linalg.expm(gen_up_c)
        else:
            V_dn = jax.scipy.linalg.expm(gen_dn)
            V_up = jnp.eye(L, dtype=jnp.float64)

        state = vqs.CanonicalSpinSlater(V_dn=V_dn, V_up=V_up, x_dn=x, x_up=x, n_dn=n_dn, n_up=n_up)
        P_dn, _ = state.one_body_density()
        # <c_{0,dn}^dagger c_{2,dn}> = P_dn[2, 0] and <c_{2,dn}^dagger c_{0,dn}> = P_dn[0, 2] = conj(P_dn[2, 0]).
        c0d_c2 = P_dn[2, 0]
        c2d_c0 = P_dn[0, 2]
        assert float(jnp.abs(c0d_c2)) > 0.1

        # One-body weight matrix A_up = V_up diag(exp(-x)) V_up^dagger and exact Z_{0,up}.
        A_up = (V_up * jnp.exp(-x)[None, :]) @ V_up.conj().T
        Z_up = jnp.exp(canonical.canonical_log_partition(x, n_up))
        assert_allclose(canonical.exterior_trace_fourier(A_up, n_up), Z_up, rtol=1e-13)

        # Exact two-leg expectation functional:
        #   E(theta_L, theta_R) = tr(rho_0 W_{theta_L}^dagger H W_{theta_R})
        # Since W_theta = (1 - n_{0,dn}) x I_up + n_{0,dn} x Gamma_up(g(theta))
        # and H = tau c_{0,dn}^dagger c_{2,dn} + conj(tau) c_{2,dn}^dagger c_{0,dn}:
        #   W_{theta_L}^dagger (c_{0,dn}^dagger c_{2,dn}) W_{theta_R} = c_{0,dn}^dagger c_{2,dn} x Gamma_up(g(-theta_L)),
        #   W_{theta_L}^dagger (c_{2,dn}^dagger c_{0,dn}) W_{theta_R} = c_{2,dn}^dagger c_{0,dn} x Gamma_up(g(+theta_R)).
        def two_leg_energy(theta_L, theta_R):
            ov_L = canonical.exterior_trace_fourier(A_up @ g_rot(-theta_L), n_up) / Z_up
            ov_R = canonical.exterior_trace_fourier(A_up @ g_rot(theta_R), n_up) / Z_up
            return tau * c0d_c2 * ov_L + jnp.conj(tau) * c2d_c0 * ov_R

        def free_energy_exact(th):
            # W_theta is unitary, so S(W_theta rho_0 W_theta^dagger) = S(rho_0).
            return two_leg_energy(th, th).real - T * state.entropy()

        E_val = two_leg_energy(theta, theta)
        assert abs(float(E_val.imag)) < 1e-14

        # 1. Exact jax.grad differentiation of E(theta) = F(theta) + T S(rho_0).
        dF_grad = jax.grad(free_energy_exact)(theta)

        # 2. Independent differentiation of left and right legs via jax.jvp.
        _, dE_left_ad = jax.jvp(lambda tL: two_leg_energy(tL, theta), (theta,), (1.0,))
        _, dE_right_ad = jax.jvp(lambda tR: two_leg_energy(theta, tR), (theta,), (1.0,))
        dE_both_ad = dE_left_ad + dE_right_ad
        assert abs(float(dE_both_ad.imag)) < 1e-14
        assert_allclose(dE_left_ad, jnp.conj(dE_right_ad), atol=1e-13)

        # 3. Independent central finite differences on each leg and on total theta.
        h = 1e-6
        fd_left = (two_leg_energy(theta + h, theta) - two_leg_energy(theta - h, theta)) / (2.0 * h)
        fd_right = (two_leg_energy(theta, theta + h) - two_leg_energy(theta, theta - h)) / (2.0 * h)
        fd_both = fd_left + fd_right
        fd_total = (free_energy_exact(theta + h) - free_energy_exact(theta - h)) / (2.0 * h)

        assert_allclose(dE_left_ad, fd_left, atol=1e-9)
        assert_allclose(dE_right_ad, fd_right, atol=1e-9)
        assert_allclose(dE_both_ad.real, dF_grad, atol=1e-12)
        assert_allclose(dE_both_ad.real, fd_both.real, atol=1e-9)
        assert_allclose(dF_grad, fd_total, atol=1e-9)

        # Force must be strictly nonzero (genuine nontrivial test).
        force = -dF_grad
        assert abs(float(force)) > 0.05

        # Closed-form analytic check when V_up = I_4:
        # C_2(diag(d) g(+-t)) = d0*d2 + d1*d3 + (d0 + d2)*(d1 + d3)*cos(t).
        if not complex_frames:
            d = jnp.exp(-x)
            c2_exact = d[0] * d[2] + d[1] * d[3] + (d[0] + d[2]) * (d[1] + d[3]) * jnp.cos(theta)
            dc2_exact = -(d[0] + d[2]) * (d[1] + d[3]) * jnp.sin(theta)
            E_analytic = 2.0 * jnp.real(tau * c0d_c2) * (c2_exact / Z_up)
            dE_analytic = 2.0 * jnp.real(tau * c0d_c2) * (dc2_exact / Z_up)
            assert_allclose(E_val.real, E_analytic, atol=1e-13)
            assert_allclose(dF_grad, dE_analytic, atol=1e-12)

        # Neither single leg alone reproduces the real physical force.
        assert abs(complex(dE_left_ad) - float(dF_grad)) > 0.02
        assert abs(complex(dE_right_ad) - float(dF_grad)) > 0.02
        if phi != 0.0:
            assert abs(float(dE_left_ad.imag)) > 0.01

        # 4. State-only negative control: hold W_theta fixed in the transformed observable
        # and differentiate only the state (rho_0 and S(rho_0)) -> identically 0.0 (wrong!).
        def free_energy_state_only(th):
            th_fixed = jax.lax.stop_gradient(th)
            return two_leg_energy(th_fixed, th_fixed).real - T * state.entropy()

        dF_state_only = jax.grad(free_energy_state_only)(theta)
        assert float(dF_state_only) == 0.0
        assert abs(float(dF_state_only) - float(dF_grad)) > 0.05
