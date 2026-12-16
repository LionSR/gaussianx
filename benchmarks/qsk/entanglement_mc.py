"""Spin-1 Monte Carlo Rényi-2 subsystem purity and entropy estimator for spin-1/2 Cartan states.

For a pure spin-1/2 Cartan state ``|Ψ⟩ = U(w) V(M) ⨂_n |φ_n⟩`` with
``V(M) = exp(-i/4 ∑_{p<q} M_{pq} σ_p^z σ_q^z)``, outer local unitaries ``U(w)`` leave
subsystem entanglement invariant and the exact Rényi-2 purity of subsystem ``A``
(with complement ``B = {0, …, N-1} \\ A``) admits the unbiased spin-1 expectation:

    q_A = Tr(ρ_A²) = E_{j ~ P_A} [ ∏_{k ∈ B} (1 - v_k sin²(θ_k / 2)) ],   θ = jᵀ M_{AB},

where ``v_n = 4 |α_n|² |β_n|² = 1 - c_n² ∈ [0, 1]`` is the pole-safe spin variance and
``j_n ∈ {-1, 0, +1}`` are independent with

    P(j_n = +1) = P(j_n = -1) = v_n / 4,      P(j_n = 0) = 1 - v_n / 2.

Because ``S_2(A) = -log_2(q_A)`` is strictly convex in ``q_A``, the plug-in estimator
``-log_2(q̂_A)`` carries a finite-sample Jensen bias of leading order
``+(se_q / q_mean)² / (2 ln 2)`` (and, when ``S_2`` is very large so ``q_A ≪ 1``,
direct sampling can under-sample rare low-Hamming-weight ``j`` vectors). An explicit
warning is emitted whenever ``se_q / q_mean > warn_rel_se``.
"""

from __future__ import annotations

import math
import warnings
from functools import partial
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.optimize import curve_fit


def spin_variance(phi: Array) -> Array:
    """Pole-safe spin-z variance v_n = 4 |α_n|² |β_n|² = 1 - c_n² ∈ [0, 1]."""
    p_up = phi[..., 0].real ** 2 + phi[..., 0].imag ** 2
    p_dn = phi[..., 1].real ** 2 + phi[..., 1].imag ** 2
    return jnp.clip(4.0 * p_up * p_dn, 0.0, 1.0)


@partial(jax.jit, static_argnums=(4, 5))
def _mc_purity_sliced(
    key: Array,
    v_A: Array,
    v_B: Array,
    M_AB: Array,
    n_chunks: int,
    batch_size: int,
) -> tuple[Array, Array]:
    """Chunked spin-1 MC purity via one batched GEMM `theta = J @ M_AB` per chunk."""
    rdtype = M_AB.dtype
    nA = v_A.shape[0]
    p_edge = 0.25 * v_A  # P(j = -1) = P(j = +1) = v_n / 4

    def chunk_step(carry, chunk_key):
        sum_q, sum_q2 = carry
        u = jax.random.uniform(chunk_key, (batch_size, nA), dtype=rdtype)
        J = jnp.where(
            u < p_edge[None, :],
            -1.0,
            jnp.where(u >= 1.0 - p_edge[None, :], 1.0, 0.0),
        ).astype(rdtype)
        # Single batched GEMM: (batch_size, nA) @ (nA, nB) -> (batch_size, nB)
        theta = J @ M_AB
        factors = jnp.maximum(0.0, 1.0 - v_B[None, :] * (jnp.sin(0.5 * theta) ** 2))
        q_batch = jnp.prod(factors, axis=1)
        return (sum_q + jnp.sum(q_batch), sum_q2 + jnp.sum(q_batch * q_batch)), None

    chunk_keys = jax.random.split(key, n_chunks)
    zero = jnp.zeros((), dtype=rdtype)
    (sum_q, sum_q2), _ = jax.lax.scan(chunk_step, (zero, zero), chunk_keys)
    n_tot = jnp.asarray(n_chunks * batch_size, dtype=rdtype)
    q_mean = sum_q / n_tot
    var_q = jnp.maximum(0.0, (sum_q2 - sum_q * q_mean) / jnp.maximum(n_tot - 1.0, 1.0))
    se_q = jnp.sqrt(var_q / n_tot)
    return q_mean, se_q


@partial(jax.jit, static_argnums=(4, 5))
def _mc_purity_masked(
    key: Array,
    v: Array,
    M_sym: Array,
    mask_A: Array,
    n_chunks: int,
    batch_size: int,
) -> tuple[Array, Array]:
    """Static-shape spin-1 MC purity (single JIT compile per N for arbitrary masks)."""
    rdtype = M_sym.dtype
    N = v.shape[0]
    # Pure state symmetry Tr(rho_A^2) = Tr(rho_B^2): always sample on the smaller side.
    use_B = jnp.sum(mask_A.astype(jnp.int32)) > (N // 2)
    sample_mask = jnp.where(use_B, ~mask_A, mask_A)
    v_A = jnp.where(sample_mask, v, 0.0)
    v_B = jnp.where(~sample_mask, v, 0.0)
    p_edge = 0.25 * v_A

    def chunk_step(carry, chunk_key):
        sum_q, sum_q2 = carry
        u = jax.random.uniform(chunk_key, (batch_size, N), dtype=rdtype)
        J = jnp.where(
            u < p_edge[None, :],
            -1.0,
            jnp.where(u >= 1.0 - p_edge[None, :], 1.0, 0.0),
        ).astype(rdtype)
        theta = J @ M_sym
        factors = jnp.maximum(0.0, 1.0 - v_B[None, :] * (jnp.sin(0.5 * theta) ** 2))
        q_batch = jnp.prod(factors, axis=1)
        return (sum_q + jnp.sum(q_batch), sum_q2 + jnp.sum(q_batch * q_batch)), None

    chunk_keys = jax.random.split(key, n_chunks)
    zero = jnp.zeros((), dtype=rdtype)
    (sum_q, sum_q2), _ = jax.lax.scan(chunk_step, (zero, zero), chunk_keys)
    n_tot = jnp.asarray(n_chunks * batch_size, dtype=rdtype)
    q_mean = sum_q / n_tot
    var_q = jnp.maximum(0.0, (sum_q2 - sum_q * q_mean) / jnp.maximum(n_tot - 1.0, 1.0))
    se_q = jnp.sqrt(var_q / n_tot)
    return q_mean, se_q


def renyi2_mc(
    key: Array,
    phi: Array,
    M: Array,
    subsystem_A: Array | Sequence[int],
    *,
    n_samples: int = 16384,
    batch_size: int = 4096,
    warn_rel_se: float = 0.05,
) -> tuple[float, float, float, float]:
    """Estimate subsystem Rényi-2 entropy (bits) and purity via spin-1 Monte Carlo.

    Parameters
    ----------
    key : JAX PRNG key (explicit, never mutated globally).
    phi : (N, 2) complex unit spinors.
    M : (N, N) real symmetric zero-diagonal Cartan phase matrix.
    subsystem_A : indices forming subsystem A.
    n_samples : total Monte Carlo samples (rounded up to a multiple of `batch_size`).
    batch_size : chunk size for the batched GEMM `theta = J @ M_AB`.
    warn_rel_se : emit a RuntimeWarning when `se_q / q_mean > warn_rel_se` (Jensen /
        rare-event bias regime for `-log2(q_mean)`).

    Returns
    -------
    (S2_bits, se_S2, q_mean, se_q) : tuple of Python floats.
    """
    N = int(phi.shape[0])
    A_idx = tuple(int(i) for i in subsystem_A)
    A_set = set(A_idx)
    B_idx = tuple(j for j in range(N) if j not in A_set)
    if len(A_idx) == 0 or len(B_idx) == 0:
        return 0.0, 0.0, 1.0, 0.0

    # Pure state symmetry q_A = q_B: sample on the smaller subsystem.
    if len(A_idx) > len(B_idx):
        A_idx, B_idx = B_idx, A_idx

    M_sym = 0.5 * (M + M.T)
    M_sym = M_sym - jnp.diag(jnp.diag(M_sym))
    v = spin_variance(phi).astype(M_sym.dtype)
    A_arr = jnp.asarray(A_idx, dtype=jnp.int32)
    B_arr = jnp.asarray(B_idx, dtype=jnp.int32)
    M_AB = M_sym[A_arr][:, B_arr]

    eff_batch = min(batch_size, max(n_samples, 1))
    n_chunks = max(1, math.ceil(n_samples / eff_batch))
    q_mean_j, se_q_j = _mc_purity_sliced(key, v[A_arr], v[B_arr], M_AB, n_chunks, eff_batch)
    q_mean = float(q_mean_j)
    se_q = float(se_q_j)

    tiny = float(np.finfo(np.float64).tiny)
    q_safe = max(q_mean, tiny)
    S2_bits = -math.log2(q_safe)
    rel_se = se_q / q_safe
    se_S2 = rel_se / math.log(2.0)

    if q_mean <= 0.0 or rel_se > warn_rel_se:
        jensen_bias = 0.5 * (rel_se ** 2) / math.log(2.0)
        warnings.warn(
            f"Spin-1 MC Rényi-2 estimator has large relative purity error "
            f"(se_q/q_mean={rel_se:.3g} > {warn_rel_se:g}, q_mean={q_mean:.3e}, "
            f"est. Jensen bias ~ {jensen_bias:.3e} bits). Increase n_samples or "
            f"expect finite-sample/rare-event bias in -log2(q_mean).",
            RuntimeWarning,
            stacklevel=2,
        )
    return S2_bits, se_S2, q_mean, se_q


def renyi2_single_spin_exact(phi: Array, M: Array, site: int = 0) -> tuple[float, float]:
    """Exact O(N) single-spin Rényi-2 entropy (bits) and purity for A = {site}."""
    M_sym = 0.5 * (M + M.T)
    M_sym = M_sym - jnp.diag(jnp.diag(M_sym))
    v = spin_variance(phi).astype(M_sym.dtype)
    N = int(v.shape[0])
    mask_B = jnp.arange(N) != site
    factors = jnp.where(mask_B, 1.0 - v * (jnp.sin(0.5 * M_sym[site]) ** 2), 1.0)
    q = float((1.0 - 0.5 * v[site]) + 0.5 * v[site] * jnp.prod(factors))
    q_safe = max(q, float(np.finfo(np.float64).tiny))
    return -math.log2(q_safe), q


@partial(jax.jit, static_argnums=(4, 5))
def _mc_purity_profile_jit(
    keys: Array,
    v: Array,
    M_sym: Array,
    masks: Array,
    n_chunks: int,
    batch_size: int,
) -> tuple[Array, Array]:
    """Compiled `vmap` over subsystem masks for a single (v, M_sym) state."""
    return jax.vmap(
        lambda k, msk: _mc_purity_masked(k, v, M_sym, msk, n_chunks, batch_size)
    )(keys, masks)


def renyi2_profile_mc(
    key: Array,
    phi: Array,
    M: Array,
    L_values: Sequence[int],
    *,
    n_samples: int = 16384,
    batch_size: int = 4096,
    warn_rel_se: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate S_2(L) (bits) for contiguous subsystems A = {0, ..., L-1} across L_values.

    Uses a single static-shape JIT compilation per system size N via `jax.vmap` over L.
    Returns numpy arrays `(S2_bits, se_S2, q_mean, se_q)` of shape `(len(L_values),)`.
    """
    N = int(phi.shape[0])
    L_arr = np.asarray(L_values, dtype=np.int32)
    M_sym = 0.5 * (M + M.T)
    M_sym = M_sym - jnp.diag(jnp.diag(M_sym))
    v = spin_variance(phi).astype(M_sym.dtype)

    eff_batch = min(batch_size, max(n_samples, 1))
    n_chunks = max(1, math.ceil(n_samples / eff_batch))

    masks = jnp.asarray(np.arange(N)[None, :] < L_arr[:, None])  # (nL, N)
    keys = jax.random.split(key, len(L_arr))

    q_means, se_qs = _mc_purity_profile_jit(keys, v, M_sym, masks, n_chunks, eff_batch)
    q_np = np.asarray(q_means, dtype=np.float64)
    se_q_np = np.asarray(se_qs, dtype=np.float64)

    # Exact trivial endpoints L = 0 and L = N
    trivial = (L_arr <= 0) | (L_arr >= N)
    q_np = np.where(trivial, 1.0, q_np)
    se_q_np = np.where(trivial, 0.0, se_q_np)

    tiny = float(np.finfo(np.float64).tiny)
    q_safe = np.maximum(q_np, tiny)
    S2_np = -np.log2(q_safe)
    rel_se = se_q_np / q_safe
    se_S2_np = rel_se / math.log(2.0)

    max_rel = float(np.max(rel_se)) if rel_se.size else 0.0
    if max_rel > warn_rel_se:
        warnings.warn(
            f"Spin-1 MC profile max relative purity error {max_rel:.3g} > {warn_rel_se:g} "
            f"(N={N}); finite-sample Jensen bias may affect -log2(q_mean).",
            RuntimeWarning,
            stacklevel=2,
        )
    return S2_np, se_S2_np, q_np, se_q_np


def eq6_entropy_model(L: np.ndarray, C: float, B: float, N: int) -> np.ndarray:
    """Empirical fit Eq. (6) of `2204.02923` in singularity-free `(C, B)` parameters.

    Original form: ``S_2(L; N) = A(N) ln[1 + (B(N)/π) sin(π L / N)]``, with slope
    ``C(N) = A(N) B(N) / N``. Reparameterizing ``A = C N / B`` remains smooth as ``B → 0+``.
    """
    s = np.sin(np.pi * np.asarray(L, dtype=np.float64) / float(N))
    if B < 1e-8:
        x = s / np.pi
        return C * N * x * (1.0 - 0.5 * B * x)
    return (C * N / B) * np.log1p((B / np.pi) * s)


def fit_entropy_profile(
    L_vals: Sequence[int] | np.ndarray,
    S2_vals: Sequence[float] | np.ndarray,
    N: int,
    se_vals: Sequence[float] | np.ndarray | None = None,
) -> tuple[float, float, float, float, float]:
    """Fit Eq. (6) to disorder-averaged `S_2(L; N)` (bits).

    Returns `(C, se_C, A, B, rmse)` where `C = A * B / N` is the small-L slope in bits/spin.
    """
    L_arr = np.asarray(L_vals, dtype=np.float64)
    y_arr = np.asarray(S2_vals, dtype=np.float64)
    mask = (L_arr > 0) & (L_arr < N) & np.isfinite(y_arr)
    L_fit = L_arr[mask]
    y_fit = y_arr[mask]

    if y_fit.size == 0 or float(np.max(y_fit)) < 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # Initial guess for C from smallest L point
    i_min = int(np.argmin(L_fit))
    C0 = max(float(y_fit[i_min] / L_fit[i_min]), 1e-5)
    B0 = 2.0

    sigma = None
    if se_vals is not None:
        se_arr = np.asarray(se_vals, dtype=np.float64)[mask]
        if np.all(np.isfinite(se_arr)) and np.all(se_arr > 0):
            sigma = np.maximum(se_arr, 1e-6)

    def model(L, C, B):
        return eq6_entropy_model(L, C, B, N)

    try:
        popt, pcov = curve_fit(
            model,
            L_fit,
            y_fit,
            p0=[C0, B0],
            sigma=sigma,
            absolute_sigma=False,
            bounds=([0.0, 0.0], [5.0, 1e4]),
            maxfev=10000,
        )
        C_hat, B_hat = float(popt[0]), float(popt[1])
        se_C = float(np.sqrt(max(pcov[0, 0], 0.0))) if np.isfinite(pcov[0, 0]) else 0.0
    except RuntimeError:
        C_hat, B_hat, se_C = C0, 0.0, 0.0

    A_hat = (C_hat * N / B_hat) if B_hat > 1e-10 else float("nan")
    pred = model(L_fit, C_hat, B_hat)
    rmse = float(np.sqrt(np.mean((y_fit - pred) ** 2)))
    return C_hat, se_C, A_hat, B_hat, rmse


def validate_against_exact() -> None:
    """Validate spin-1 MC against `flowngs.observable.entanglement.renyi2_purity_exact` at N=10, 12."""
    from flowngs.observable.entanglement import renyi2_entropy, renyi2_purity_exact

    print("Validating spin-1 MC estimator against exact partial-trace purity (N=10, 12)...")
    with jax.enable_x64():
        key = jax.random.PRNGKey(2026)
        max_q_err = 0.0
        max_s_err = 0.0

        for N in (10, 12):
            key, k1, k2, k3 = jax.random.split(key, 4)
            thetas = jax.random.uniform(k1, (N,), minval=0.35, maxval=2.75)
            phis = jax.random.uniform(k2, (N,), minval=-math.pi, maxval=math.pi)
            phi = jnp.stack(
                [jnp.cos(0.5 * thetas), jnp.exp(1j * phis) * jnp.sin(0.5 * thetas)],
                axis=-1,
            )
            M_raw = jax.random.normal(k3, (N, N)) / math.sqrt(N)
            M = jnp.triu(M_raw, 1)
            M = M + M.T

            for L in (1, 3, N // 2):
                subA = tuple(range(L))
                q_ex = float(renyi2_purity_exact(phi, M, subA))
                s_ex = float(renyi2_entropy(phi, M, subA, units="bits"))
                key, kmc = jax.random.split(key)
                s_mc, se_s, q_mc, se_q = renyi2_mc(
                    kmc, phi, M, subA, n_samples=524288, batch_size=16384
                )
                q_err = abs(q_mc - q_ex)
                s_err = abs(s_mc - s_ex)
                max_q_err = max(max_q_err, q_err)
                max_s_err = max(max_s_err, s_err)
                print(
                    f"  N={N:2d}, L={L}: q_exact={q_ex:.6f}, q_mc={q_mc:.6f}±{se_q:.5f} "
                    f"(|Δq|={q_err:.2e}) | S2_exact={s_ex:.6f}, S2_mc={s_mc:.6f}±{se_s:.5f} "
                    f"(|ΔS2|={s_err:.2e})"
                )
                assert q_err < 1e-3, f"Purity error {q_err:.3e} >= 1e-3 at N={N}, L={L}"
                assert s_err < 1e-3, f"Entropy error {s_err:.3e} >= 1e-3 at N={N}, L={L}"

        # Also cross-check Random WGS analytic slopes for Var(M_{nm}) = 1/N vs 1/(2N):
        c_var_1 = -math.log2(0.5 * (1.0 + math.exp(-0.25)))
        c_var_half = -math.log2(0.5 * (1.0 + math.exp(-0.125)))
        print(
            f"  PASS! Max |Δq| = {max_q_err:.2e} < 1e-3, Max |ΔS2| = {max_s_err:.2e} < 1e-3.\n"
            f"  Analytic WGS L=1 slopes: Var=1/N -> C={c_var_1:.4f} bits/spin; "
            f"Var=1/(2N) (GOE) -> C={c_var_half:.4f} bits/spin."
        )


if __name__ == "__main__":
    validate_against_exact()
