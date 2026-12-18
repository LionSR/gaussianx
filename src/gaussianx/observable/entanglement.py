r"""Subsystem entanglement entropy diagnostics for spin-$1/2$ Cartan states (`2204.02923`), fermionic `GaussianSum` states (`2105.01088`), and bosonic symplectic Gaussian dynamics (`1710.04279`).

Provides:

- Exact $O(4^{|A|}|B|)$ partial-trace evaluation (`renyi2_purity_exact`,
  `renyi2_entropy`), exact $O(N)$ single-spin entropy (`renyi2_single_spin_exact`),
  scalable unbiased spin-1 Monte Carlo estimators (`renyi2_mc`, `renyi2_profile_mc`),
  and Eq. (6) entanglement-profile fitting (`eq6_entropy_model`, `fit_entropy_profile`).
- Division-free exact two-copy SWAP Rényi-2 purity and entropy for fermionic
  `GaussianSum` states (`gaussian_sum_renyi2_purity`, `gaussian_sum_renyi2_entropy`).
- Model-agnostic bosonic symplectic Lyapunov diagnostics and overflow-safe
  Gaussian entanglement trajectories (`symplectic_lyapunov_spectrum`,
  `subsystem_lyapunov_rate`, `boson_gaussian_entanglement_trajectory`,
  `boson_mode_renyi_entropy_from_log_nu`, `boson_subsystem_log_symplectic_eigenvalues`),
  reusing `gaussian.bosons` symplectic primitives directly.

Default entropy unit is **nats** (matching `NOTATION.md`), with optional
`units="bits"` for direct comparison against base-2 literature plots.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings
from collections.abc import Sequence
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm
import numpy as np
from jax import Array

from ..gaussian import bosons


def spin_variance(phi: Array) -> Array:
    r"""Pole-safe spin-$z$ variance $v_n = 4 |\alpha_n|^2 |\beta_n|^2 = 1 - c_n^2 \in [0, 1]$."""
    p_up = phi[..., 0].real ** 2 + phi[..., 0].imag ** 2
    p_dn = phi[..., 1].real ** 2 + phi[..., 1].imag ** 2
    return jnp.clip(4.0 * p_up * p_dn, 0.0, 1.0)


def _unit_scale(units: Literal["nats", "bits"]) -> float:
    if units == "nats":
        return 1.0
    if units == "bits":
        return 1.0 / math.log(2.0)
    raise ValueError(f"Unknown entropy units {units!r}; expected 'nats' or 'bits'.")


def renyi2_purity_exact(
    phi: Array, M: Array, subsystem_A: Array | tuple[int, ...] | list[int]
) -> Array:
    r"""Exact Rényi-2 purity $q_A = \mathrm{Tr}(\rho_A^2)$ for spin-$1/2$ Cartan state $V(M) \bigotimes_n |\phi_n\rangle$.

    Outer local unitaries $U(w) = \bigotimes_n w_n$ leave subsystem entanglement invariant.
    Expanding $\rho_A$ in the computational basis of $A$ (complement $B$) gives

    $$
    q_A = \sum_{z_A, z'_A \in \{\pm 1\}^{|A|}} \prod_{i \in A} p_i(z_i)\, p_i(z'_i)
          \prod_{j \in B} \left(1 - v_j \sin^2\!\left(\frac{1}{4}\sum_{i \in A} M_{ij} (z_i - z'_i)\right)\right).
    $$

    Exact in $O(4^{|A|} |B|)$ time and $O(2^{|A|} |B|)$ memory (practical for $|A| \le 8$;
    use `renyi2_mc` / `renyi2_profile_mc` for larger subsystems).
    """
    N = phi.shape[0]
    A_idx = tuple(int(i) for i in subsystem_A)
    B_idx = tuple(j for j in range(N) if j not in set(A_idx))
    nA = len(A_idx)
    if nA == 0 or len(B_idx) == 0:
        return jnp.ones((), dtype=M.dtype)

    M_sym = 0.5 * (M + M.T)
    p_up = phi[:, 0].real ** 2 + phi[:, 0].imag ** 2
    p_dn = phi[:, 1].real ** 2 + phi[:, 1].imag ** 2

    states = jnp.arange(1 << nA)
    bits = ((states[:, None] >> jnp.arange(nA - 1, -1, -1)[None, :]) & 1).astype(jnp.int32)
    Z_A = 1.0 - 2.0 * bits.astype(M.dtype)

    A_arr = jnp.asarray(A_idx, dtype=jnp.int32)
    B_arr = jnp.asarray(B_idx, dtype=jnp.int32)

    probs = jnp.prod(jnp.where(bits == 0, p_up[A_arr][None, :], p_dn[A_arr][None, :]), axis=1)

    M_AB = M_sym[A_arr][:, B_arr]
    v_B = 4.0 * p_up[B_arr] * p_dn[B_arr]
    half_phi = 0.25 * (Z_A @ M_AB)

    def body(acc, z_idx):
        delta = half_phi[z_idx][None, :] - half_phi
        prod_B = jnp.prod(1.0 - v_B[None, :] * (jnp.sin(delta) ** 2), axis=1)
        return acc + probs[z_idx] * jnp.sum(probs * prod_B), None

    q_A, _ = jax.lax.scan(body, jnp.zeros((), dtype=M.dtype), states)
    return q_A


def renyi2_entropy(
    phi: Array,
    M: Array,
    subsystem_A: Array | tuple[int, ...] | list[int],
    *,
    units: Literal["nats", "bits"] = "nats",
) -> Array:
    r"""Exact Rényi-2 entanglement entropy $S_2(A) = -\log \mathrm{Tr}(\rho_A^2)$ in nats or bits."""
    scale = _unit_scale(units)
    q_A = renyi2_purity_exact(phi, M, subsystem_A)
    return -scale * jnp.log(jnp.maximum(q_A, jnp.finfo(q_A.dtype).tiny))


def renyi2_single_spin_exact(
    phi: Array,
    M: Array,
    site: int = 0,
    *,
    units: Literal["nats", "bits"] = "nats",
) -> tuple[Array, Array]:
    r"""Exact $O(N)$ single-spin Rényi-2 entropy and purity for $A = \{\mathrm{site}\}$."""
    scale = _unit_scale(units)
    M_sym = 0.5 * (M + M.T)
    M_sym = M_sym - jnp.diag(jnp.diag(M_sym))
    v = spin_variance(phi).astype(M_sym.dtype)
    N = int(v.shape[0])
    mask_B = jnp.arange(N) != site
    factors = jnp.where(mask_B, 1.0 - v * (jnp.sin(0.5 * M_sym[site]) ** 2), 1.0)
    q = (1.0 - 0.5 * v[site]) + 0.5 * v[site] * jnp.prod(factors)
    q_safe = jnp.maximum(q, jnp.finfo(M_sym.dtype).tiny)
    return -scale * jnp.log(q_safe), q


@partial(jax.jit, static_argnums=(4, 5))
def _mc_purity_core(
    key: Array,
    v_A: Array,
    v_B: Array,
    M_mat: Array,
    n_chunks: int,
    batch_size: int,
) -> tuple[Array, Array]:
    r"""Chunked spin-1 MC purity via one batched GEMM $\boldsymbol{\theta} = J M$ per chunk."""
    rdtype = M_mat.dtype
    n_sample = v_A.shape[0]
    p_edge = 0.25 * v_A

    def chunk_step(carry, chunk_key):
        sum_q, sum_q2 = carry
        u = jax.random.uniform(chunk_key, (batch_size, n_sample), dtype=rdtype)
        J = jnp.where(
            u < p_edge[None, :],
            -1.0,
            jnp.where(u >= 1.0 - p_edge[None, :], 1.0, 0.0),
        ).astype(rdtype)
        theta = J @ M_mat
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


_mc_purity_sliced = _mc_purity_core


@partial(jax.jit, static_argnums=(4, 5))
def renyi2_purity_mc_masked(
    key: Array,
    v: Array,
    M_sym: Array,
    mask_A: Array,
    n_chunks: int,
    batch_size: int,
) -> tuple[Array, Array]:
    r"""Static-shape spin-1 MC purity (single JIT compile per $N$ for arbitrary boolean masks)."""
    N = v.shape[0]
    use_B = jnp.sum(mask_A.astype(jnp.int32)) > (N // 2)
    sample_mask = jnp.where(use_B, ~mask_A, mask_A)
    v_A = jnp.where(sample_mask, v, 0.0)
    v_B = jnp.where(~sample_mask, v, 0.0)
    return _mc_purity_core(key, v_A, v_B, M_sym, n_chunks, batch_size)


@partial(jax.jit, static_argnums=(4, 5))
def renyi2_purity_profile_mc_jit(
    keys: Array,
    v: Array,
    M_sym: Array,
    masks: Array,
    n_chunks: int,
    batch_size: int,
) -> tuple[Array, Array]:
    r"""Compiled `vmap` over boolean subsystem masks for a single $(v, M_{\mathrm{sym}})$ state."""
    return jax.vmap(
        lambda k, msk: renyi2_purity_mc_masked(k, v, M_sym, msk, n_chunks, batch_size)
    )(keys, masks)


def renyi2_mc(
    key: Array,
    phi: Array,
    M: Array,
    subsystem_A: Array | Sequence[int],
    *,
    n_samples: int = 16384,
    batch_size: int = 4096,
    units: Literal["nats", "bits"] = "nats",
    warn_rel_se: float = 0.05,
) -> tuple[float, float, float, float]:
    r"""Estimate subsystem Rényi-2 entropy and purity via unbiased spin-1 Monte Carlo.

    Evaluates

    $$
    q_A = \mathbb{E}_{\mathbf{j} \sim P_A}\!\left[\prod_{k \in B} \left(1 - v_k \sin^2\!\left(\frac{1}{2} (\mathbf{j}^{\mathsf{T}} M_{AB})_k\right)\right)\right],
    $$

    with independent spin-1 weights $P(j_n = \pm 1) = v_n / 4$ and $P(j_n = 0) = 1 - v_n / 2$,
    automatically sampling on the smaller of $(A, B)$. Emits a `RuntimeWarning` when
    $\mathrm{se}_q / q_{\mathrm{mean}} > \text{warn\_rel\_se}$ (finite-sample Jensen bias
    regime for $-\log q_{\mathrm{mean}}$).

    Returns
    -------
    tuple[float, float, float, float]
        `(S2, se_S2, q_mean, se_q)` as Python floats.
    """
    scale = _unit_scale(units)
    N = int(phi.shape[0])
    A_idx = tuple(int(i) for i in subsystem_A)
    A_set = set(A_idx)
    B_idx = tuple(j for j in range(N) if j not in A_set)
    if len(A_idx) == 0 or len(B_idx) == 0:
        return 0.0, 0.0, 1.0, 0.0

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
    S2 = -scale * math.log(q_safe)
    rel_se = se_q / q_safe
    se_S2 = scale * rel_se

    if q_mean <= 0.0 or rel_se > warn_rel_se:
        jensen_bias = 0.5 * scale * (rel_se ** 2)
        warnings.warn(
            f"Spin-1 MC Rényi-2 estimator has large relative purity error "
            f"(se_q/q_mean={rel_se:.3g} > {warn_rel_se:g}, q_mean={q_mean:.3e}, "
            f"est. Jensen bias ~ {jensen_bias:.3e} {units}). Increase n_samples.",
            RuntimeWarning,
            stacklevel=2,
        )
    return S2, se_S2, q_mean, se_q


def renyi2_profile_mc(
    key: Array,
    phi: Array,
    M: Array,
    L_values: Sequence[int],
    *,
    n_samples: int = 16384,
    batch_size: int = 4096,
    units: Literal["nats", "bits"] = "nats",
    warn_rel_se: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Evaluate Rényi-2 entropy for contiguous subsystems $A = \{0, \dots, L-1\}$.

    Uses one static-shape JIT compile per $N$ via `jax.vmap` over `L_values`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Arrays `(S2, se_S2, q_mean, se_q)` of shape `(len(L_values),)`.
    """
    scale = _unit_scale(units)
    N = int(phi.shape[0])
    L_arr = np.asarray(L_values, dtype=np.int32)
    M_sym = 0.5 * (M + M.T)
    M_sym = M_sym - jnp.diag(jnp.diag(M_sym))
    v = spin_variance(phi).astype(M_sym.dtype)

    eff_batch = min(batch_size, max(n_samples, 1))
    n_chunks = max(1, math.ceil(n_samples / eff_batch))

    masks = jnp.asarray(np.arange(N)[None, :] < L_arr[:, None])
    keys = jax.random.split(key, len(L_arr))

    q_means, se_qs = renyi2_purity_profile_mc_jit(keys, v, M_sym, masks, n_chunks, eff_batch)
    q_np = np.asarray(q_means, dtype=np.float64)
    se_q_np = np.asarray(se_qs, dtype=np.float64)

    trivial = (L_arr <= 0) | (L_arr >= N)
    q_np = np.where(trivial, 1.0, q_np)
    se_q_np = np.where(trivial, 0.0, se_q_np)

    tiny = float(np.finfo(np.float64).tiny)
    q_safe = np.maximum(q_np, tiny)
    S2_np = -scale * np.log(q_safe)
    rel_se = se_q_np / q_safe
    se_S2_np = scale * rel_se

    max_rel = float(np.max(rel_se)) if rel_se.size else 0.0
    if max_rel > warn_rel_se:
        warnings.warn(
            f"Spin-1 MC profile max relative purity error {max_rel:.3g} > {warn_rel_se:g} "
            f"(N={N}); finite-sample Jensen bias may affect -log(q_mean).",
            RuntimeWarning,
            stacklevel=2,
        )
    return S2_np, se_S2_np, q_np, se_q_np


def eq6_entropy_model(L: np.ndarray | Sequence[float] | Array, C: float, B: float, N: int) -> np.ndarray:
    r"""Empirical entanglement-profile model of `2204.02923` Eq. (6) in singularity-free $(C, B)$ form.

    Evaluates

    $$
    S_2(L; N) = \frac{C N}{B} \ln\!\left(1 + \frac{B}{\pi} \sin\!\frac{\pi L}{N}\right),
    $$

    using the smooth small-$B$ Taylor expansion $C N x (1 - \tfrac{1}{2} B x)$ with
    $x = \frac{1}{\pi}\sin(\pi L / N)$ for $B < 10^{-8}$.
    """
    s = np.sin(np.pi * np.asarray(L, dtype=np.float64) / float(N))
    if B < 1e-8:
        x = s / np.pi
        return C * N * x * (1.0 - 0.5 * B * x)
    return (C * N / B) * np.log1p((B / np.pi) * s)


def _eq6_basis_and_deriv(s: np.ndarray, B: float, N: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Evaluate $g(s; B) = S_2(L; N) / C$ and $\partial g / \partial B$ without small-$B$ cancellation."""
    x = s / np.pi
    bx = B * x
    small = bx < 1e-4
    g_small = N * x * (1.0 - 0.5 * bx + (bx**2) / 3.0 - (bx**3) / 4.0 + (bx**4) / 5.0)
    dg_small = N * (x**2) * (-0.5 + (2.0 / 3.0) * bx - 0.75 * (bx**2) + 0.8 * (bx**3))
    B_safe = np.where(small, 1.0, B)
    bx_safe = np.where(small, 1.0, bx)
    log1p_bx = np.log1p(bx_safe)
    g_gen = (N / B_safe) * log1p_bx
    dg_gen = (N / B_safe) * (x / (1.0 + bx_safe) - log1p_bx / B_safe)
    return np.where(small, g_small, g_gen), np.where(small, dg_small, dg_gen)


def fit_entropy_profile(
    L_vals: Sequence[int] | np.ndarray,
    S2_vals: Sequence[float] | np.ndarray,
    N: int,
    se_vals: Sequence[float] | np.ndarray | None = None,
) -> tuple[float, float, float, float, float]:
    r"""Fit `2204.02923` Eq. (6) to $S_2(L; N)$ via variable-projection least squares.

    Eliminates the linear parameter $C^*(B)$ analytically over $C \in [0, 5]$,
    then minimizes the reduced weighted residual over $B \in [0, 10^4]$ using a
    logarithmic grid search and golden-section refinement. Computes the
    Gauss–Newton parameter standard error $\mathrm{se}_C$ with residual-variance
    scaling $s^2 = \chi^2 / (n - 2)$ (matching `scipy.optimize.curve_fit` with
    `absolute_sigma=False`).

    Parameters
    ----------
    L_vals : sequence of int or np.ndarray
        Subsystem sizes $L \in (0, N)$.
    S2_vals : sequence of float or np.ndarray
        Measured subsystem Rényi-2 entropies $S_2(L; N)$ (typically in bits).
    N : int
        Total system size $N$.
    se_vals : sequence of float or np.ndarray or None, optional
        Optional standard errors for inverse-variance weighting.

    Returns
    -------
    tuple[float, float, float, float, float]
        `(C, se_C, A, B, rmse)` where $C = A B / N$ is the small-$L$ slope.
    """
    L_arr = np.asarray(L_vals, dtype=np.float64)
    y_arr = np.asarray(S2_vals, dtype=np.float64)
    mask = (L_arr > 0) & (L_arr < N) & np.isfinite(y_arr)
    L_fit = L_arr[mask]
    y_fit = y_arr[mask]

    if y_fit.size == 0 or float(np.max(y_fit)) < 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    s_fit = np.sin(np.pi * L_fit / float(N))
    inv_sig = np.ones_like(y_fit)
    if se_vals is not None:
        se_arr = np.asarray(se_vals, dtype=np.float64)[mask]
        if np.all(np.isfinite(se_arr)) and np.all(se_arr > 0):
            inv_sig = 1.0 / np.maximum(se_arr, 1e-6)
    w = inv_sig * inv_sig

    def _eval_B(B_val: float) -> tuple[float, float]:
        g, _ = _eq6_basis_and_deriv(s_fit, B_val, N)
        denom = float(np.sum(w * g * g))
        C_val = float(np.clip(np.sum(w * g * y_fit) / denom, 0.0, 5.0)) if denom > 0.0 else 0.0
        r = (y_fit - C_val * g) * inv_sig
        return float(np.dot(r, r)), C_val

    grid = np.concatenate([[0.0], np.geomspace(1e-7, 1e4, 256)])
    losses = np.array([_eval_B(float(b))[0] for b in grid], dtype=np.float64)
    k = int(np.argmin(losses))
    lo = float(grid[max(k - 1, 0)])
    hi = float(grid[min(k + 1, len(grid) - 1)])

    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = _eval_B(c)[0]
    fd = _eval_B(d)[0]
    for _ in range(90):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = _eval_B(c)[0]
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = _eval_B(d)[0]

    B_hat = 0.5 * (a + b)
    best_loss, C_hat = _eval_B(B_hat)
    for B_edge in (0.0, 1e4):
        loss_e, C_e = _eval_B(B_edge)
        if loss_e < best_loss:
            best_loss, C_hat, B_hat = loss_e, C_e, B_edge

    g, dg = _eq6_basis_and_deriv(s_fit, B_hat, N)
    se_C = 0.0
    if y_fit.size > 2:
        Jw = np.column_stack([g * inv_sig, C_hat * dg * inv_sig])
        _, sv, Vt = np.linalg.svd(Jw, full_matrices=False)
        if sv[0] > 0.0 and sv[1] > 1e-12 * sv[0]:
            s_sq = best_loss / (y_fit.size - 2)
            cov_00 = s_sq * float(np.sum((Vt[:, 0] / sv) ** 2))
            se_C = float(np.sqrt(max(cov_00, 0.0)))

    A_hat = (C_hat * N / B_hat) if B_hat > 1e-10 else float("nan")
    pred = eq6_entropy_model(L_fit, C_hat, B_hat, N)
    rmse = float(np.sqrt(np.mean((y_fit - pred) ** 2)))
    return C_hat, se_C, A_hat, B_hat, rmse


# ---------------------------------------------------------------------------
# Exact subsystem Rényi-2 purity & entropy for fermionic GaussianSum states
# ---------------------------------------------------------------------------


def _slater_block_overlaps(
    orbitals: Array, a_idx: Array, b_idx: Array
) -> tuple[Array, Array, Array]:
    r"""Return `(A_ov, B_ov, S_ov)` of shapes `(M, M, K, K)`, `(M, M, K, K)`, `(M, M)` via BLAS-3 GEMMs.

    For batched orthonormal orbital frames `orbitals` of shape `(M, N, K)`:
    $A_{\beta\alpha} = U_{\beta, A}^\dagger U_{\alpha, A}$,
    $B_{\beta\alpha} = U_{\beta, B}^\dagger U_{\alpha, B}$, and
    $S_{\beta\alpha} = \det(A_{\beta\alpha} + B_{\beta\alpha}) = \langle \beta | \alpha \rangle$.
    """
    m, _, k = orbitals.shape
    U_A = orbitals[:, a_idx, :]  # (M, N_A, K)
    U_B = orbitals[:, b_idx, :]  # (M, N_B, K)
    nA = U_A.shape[1]
    nB = U_B.shape[1]

    UA_f = U_A.transpose(1, 0, 2).reshape(nA, m * k)
    UB_f = U_B.transpose(1, 0, 2).reshape(nB, m * k)
    A_ov = (UA_f.conj().T @ UA_f).reshape(m, k, m, k).transpose(0, 2, 1, 3)
    B_ov = (UB_f.conj().T @ UB_f).reshape(m, k, m, k).transpose(0, 2, 1, 3)
    S_ov = jnp.ones((m, m), dtype=orbitals.dtype) if k == 0 else jnp.linalg.det(A_ov + B_ov)
    return A_ov, B_ov, S_ov


def _slater_swap_det_block(
    A_ov: Array, B_ov: Array, alpha: Array, gamma: Array
) -> Array:
    r"""Evaluate $T_{\alpha\beta\gamma\delta}(A) = \det \begin{pmatrix} B_{\beta\alpha} & A_{\beta\gamma} \\ -A_{\delta\alpha} & B_{\delta\gamma} \end{pmatrix}$ for all $(\beta, \delta) \in \{0,\dots,M-1\}^2$."""
    m = A_ov.shape[0]
    k = A_ov.shape[2]
    if k == 0:
        return jnp.ones((m, m), dtype=A_ov.dtype)
    B_ba = B_ov[:, alpha, :, :]  # (M, K, K) indexed by beta
    A_bg = A_ov[:, gamma, :, :]  # (M, K, K) indexed by beta
    A_da = A_ov[:, alpha, :, :]  # (M, K, K) indexed by delta
    B_dg = B_ov[:, gamma, :, :]  # (M, K, K) indexed by delta

    top = jnp.concatenate(
        (
            jnp.broadcast_to(B_ba[:, None, :, :], (m, m, k, k)),
            jnp.broadcast_to(A_bg[:, None, :, :], (m, m, k, k)),
        ),
        axis=-1,
    )
    bot = jnp.concatenate(
        (
            jnp.broadcast_to(-A_da[None, :, :, :], (m, m, k, k)),
            jnp.broadcast_to(B_dg[None, :, :, :], (m, m, k, k)),
        ),
        axis=-1,
    )
    M_mat = jnp.concatenate((top, bot), axis=-2)  # (M, M, 2K, 2K)
    return jnp.linalg.det(M_mat)


def gaussian_sum_renyi2_purity(
    state,
    subsystem_sites: Array | Sequence[int],
) -> Array:
    r"""Exact division-free subsystem Rényi-2 purity $\mathrm{Tr}(\rho_A^2)$ for fermionic `GaussianSum`.

    Supports `GaussianSum[SlaterKet]`, `GaussianSum[SpinSlater]`, and single `SlaterKet` /
    `SpinSlater` states without forming a Fock-space basis. Evaluates the exact two-copy
    fermionic SWAP determinant identity (avoiding all $1 / G_{\alpha\beta}$ singularities
    in Boutin & Bauer `2105.01088` Appendix B, so orthogonal branch pairs $S_{\alpha\beta} = 0$
    are exact to machine precision):

    $$
    \mathrm{Tr}(\rho_A^2)
    = \frac{1}{(c^\dagger S c)^2}
      \sum_{\alpha,\beta,\gamma,\delta=1}^{M}
      c_\alpha c_\beta^* c_\gamma c_\delta^* \,
      T_{\alpha\beta\gamma\delta}(A),
    \qquad
    T_{\alpha\beta\gamma\delta}(A)
    = \det\!\begin{pmatrix}
        U_\beta^\dagger P_B U_\alpha & U_\beta^\dagger P_A U_\gamma \\
        -U_\delta^\dagger P_A U_\alpha & U_\delta^\dagger P_B U_\gamma
      \end{pmatrix},
    $$

    factorized across spin sectors as $T^{\mathrm{spin}} = T^\downarrow T^\uparrow$ for
    `SpinSlater`, and accumulated via a memory-bounded `jax.lax.scan` over the
    $M(M+1)/2$ symmetric $(\alpha \le \gamma)$ pairs ($O(M^2 K^2)$ peak memory).
    """
    from ..vqs.gaussian_sum import GaussianSum, SlaterKet
    from ..vqs.slater import SpinSlater

    if isinstance(state, (SlaterKet, SpinSlater)):
        rdtype = jax.tree.leaves(state)[0].real.dtype
        state = GaussianSum.from_branches(jnp.ones((1,), dtype=rdtype), [state])
    if not isinstance(state, GaussianSum):
        raise TypeError(
            f"gaussian_sum_renyi2_purity expects GaussianSum[SlaterKet|SpinSlater] "
            f"(or single SlaterKet/SpinSlater), got {type(state).__name__}."
        )

    br = state.branches
    if isinstance(br, SlaterKet):
        n_total = int(br.orbitals.shape[-2])
        is_spin = False
    elif isinstance(br, SpinSlater):
        n_total = int(br.down.shape[-2])
        is_spin = True
    else:
        raise TypeError(
            f"gaussian_sum_renyi2_purity supports SlaterKet or SpinSlater branches, "
            f"got {type(br).__name__}."
        )

    a_list = sorted({int(i) for i in np.asarray(subsystem_sites).ravel().tolist()})
    if any(i < 0 or i >= n_total for i in a_list):
        raise ValueError(
            f"subsystem_sites entries must lie in [0, {n_total - 1}], got {a_list}."
        )
    a_set = set(a_list)
    b_list = [i for i in range(n_total) if i not in a_set]
    rdtype = state.coeffs.real.dtype
    if len(a_list) == 0 or len(b_list) == 0:
        return jnp.ones((), dtype=rdtype)

    a_idx = jnp.asarray(a_list, dtype=jnp.int32)
    b_idx = jnp.asarray(b_list, dtype=jnp.int32)
    m = state.n_branches

    if not is_spin:
        A_ov, B_ov, S_ov = _slater_block_overlaps(br.orbitals, a_idx, b_idx)
        A_dn = B_dn = A_up = B_up = None
    else:
        A_dn, B_dn, S_dn = _slater_block_overlaps(br.down, a_idx, b_idx)
        A_up, B_up, S_up = _slater_block_overlaps(br.up, a_idx, b_idx)
        S_ov = S_dn * S_up
        A_ov = B_ov = None

    dtype = jnp.result_type(state.coeffs, S_ov)
    c = jnp.asarray(state.coeffs, dtype=dtype)
    c_conj = c.conj()
    # S_ov[beta, alpha] = <beta | alpha>
    norm2 = jnp.real(jnp.vdot(c, S_ov @ c))
    w_bd = jnp.outer(c_conj, c_conj)  # (M, M) indexed by (beta, delta)

    # Enumerate unique (alpha <= gamma) pairs exploiting T_{a,b,g,d} = T_{g,d,a,b}.
    tri_a, tri_g = np.triu_indices(m)
    a_pairs = jnp.asarray(tri_a, dtype=jnp.int32)
    g_pairs = jnp.asarray(tri_g, dtype=jnp.int32)
    mult = jnp.asarray(np.where(tri_a == tri_g, 1.0, 2.0), dtype=rdtype)

    def _scan_step(acc, pair_data):
        alpha, gamma, factor = pair_data
        if not is_spin:
            T_bd = _slater_swap_det_block(A_ov, B_ov, alpha, gamma)
        else:
            T_dn = _slater_swap_det_block(A_dn, B_dn, alpha, gamma)
            T_up = _slater_swap_det_block(A_up, B_up, alpha, gamma)
            T_bd = T_dn * T_up
        contrib = factor * c[alpha] * c[gamma] * jnp.sum(w_bd * T_bd)
        return acc + jnp.real(contrib).astype(rdtype), None

    num, _ = jax.lax.scan(
        _scan_step, jnp.zeros((), dtype=rdtype), (a_pairs, g_pairs, mult)
    )
    tiny = jnp.asarray(1.0e-300 if rdtype == jnp.float64 else 1.0e-30, dtype=rdtype)
    return num / jnp.maximum(norm2 * norm2, tiny)


def gaussian_sum_renyi2_entropy(
    state,
    subsystem_sites: Array | Sequence[int],
    *,
    units: Literal["nats", "bits"] = "nats",
) -> Array:
    r"""Exact subsystem Rényi-2 entanglement entropy $S_2(A) = -\ln \mathrm{Tr}(\rho_A^2)$ for fermionic `GaussianSum`.

    Defaults to **nats** (matching `NOTATION.md`), with optional `units="bits"`.
    Supports `GaussianSum[SlaterKet]`, `GaussianSum[SpinSlater]`, and single
    `SlaterKet` / `SpinSlater` states directly in the orbital representation
    (without forming a Fock basis), using a division-free formula that handles
    orthogonal branch pairs ($S_{\alpha\beta} = 0$) exactly.
    """
    scale = _unit_scale(units)
    purity = gaussian_sum_renyi2_purity(state, subsystem_sites)
    tiny = jnp.finfo(purity.dtype).tiny
    return -scale * jnp.log(jnp.maximum(purity, tiny))


def _masked_slater_block_overlaps(
    orbitals: Array, mask_a: Array
) -> tuple[Array, Array]:
    r"""Return `(A_ov, B_ov)` of shape `(M, M, K, K)` for static-shape boolean site mask `mask_a`."""
    m, n_tot, k = orbitals.shape
    ma = mask_a.astype(orbitals.real.dtype)
    mb = (~mask_a).astype(orbitals.real.dtype)
    UA_f = (orbitals * ma[None, :, None]).transpose(1, 0, 2).reshape(n_tot, m * k)
    UB_f = (orbitals * mb[None, :, None]).transpose(1, 0, 2).reshape(n_tot, m * k)
    A_ov = (UA_f.conj().T @ UA_f).reshape(m, k, m, k).transpose(0, 2, 1, 3)
    B_ov = (UB_f.conj().T @ UB_f).reshape(m, k, m, k).transpose(0, 2, 1, 3)
    return A_ov, B_ov


def _slater_total_overlap(orbitals: Array) -> Array:
    m, n_tot, k = orbitals.shape
    if k == 0:
        return jnp.ones((m, m), dtype=orbitals.dtype)
    U_f = orbitals.transpose(1, 0, 2).reshape(n_tot, m * k)
    S_mat = (U_f.conj().T @ U_f).reshape(m, k, m, k).transpose(0, 2, 1, 3)
    return jnp.linalg.det(S_mat)


def gaussian_sum_renyi2_profile(
    state,
    cut_sizes: Sequence[int] | Array | None = None,
    *,
    site_order: Sequence[int] | Array | None = None,
    units: Literal["nats", "bits"] = "nats",
    return_purity: bool = False,
) -> Array | tuple[Array, Array]:
    r"""Compiled `lax.scan` all-cuts Rényi-2 entanglement profile for fermionic `GaussianSum`.

    Evaluates exact division-free $S_2(A_\ell) = -\ln \mathrm{Tr}(\rho_{A_\ell}^2)$
    for every contiguous bipartition $A_\ell = \{\pi_0, \dots, \pi_{\ell-1}\}$
    ($\ell \in$ `cut_sizes`, defaulting to $\ell = 1, \dots, N - 1$) inside a single
    static-shape `jax.lax.scan`, eliminating $O(L)$ Python dispatches and XLA
    recompilations. Works inside `jax.jit` and `jax.vmap` for `GaussianSum[SlaterKet]`,
    `GaussianSum[SpinSlater]`, and single `SlaterKet` / `SpinSlater` states.
    """
    from ..vqs.gaussian_sum import GaussianSum, SlaterKet
    from ..vqs.slater import SpinSlater

    scale = _unit_scale(units)
    if isinstance(state, (SlaterKet, SpinSlater)):
        rdtype = jax.tree.leaves(state)[0].real.dtype
        state = GaussianSum.from_branches(jnp.ones((1,), dtype=rdtype), [state])
    if not isinstance(state, GaussianSum):
        raise TypeError(
            f"gaussian_sum_renyi2_profile expects GaussianSum[SlaterKet|SpinSlater] "
            f"(or single SlaterKet/SpinSlater), got {type(state).__name__}."
        )

    br = state.branches
    if isinstance(br, SlaterKet):
        orb = br.orbitals
        if site_order is not None:
            orb = orb[:, jnp.asarray(site_order, dtype=jnp.int32), :]
        n_total = int(orb.shape[-2])
        is_spin = False
        S_ov = _slater_total_overlap(orb)
        orb_dn = orb_up = None
    elif isinstance(br, SpinSlater):
        orb_dn, orb_up = br.down, br.up
        if site_order is not None:
            perm = jnp.asarray(site_order, dtype=jnp.int32)
            orb_dn = orb_dn[:, perm, :]
            orb_up = orb_up[:, perm, :]
        n_total = int(orb_dn.shape[-2])
        is_spin = True
        S_ov = _slater_total_overlap(orb_dn) * _slater_total_overlap(orb_up)
        orb = None
    else:
        raise TypeError(
            f"gaussian_sum_renyi2_profile supports SlaterKet or SpinSlater branches, "
            f"got {type(br).__name__}."
        )

    cut_arr = (
        jnp.arange(1, n_total, dtype=jnp.int32)
        if cut_sizes is None
        else jnp.asarray(cut_sizes, dtype=jnp.int32).ravel()
    )
    rdtype = state.coeffs.real.dtype
    if cut_arr.shape[0] == 0:
        empty = jnp.zeros((0,), dtype=rdtype)
        return (empty, empty) if return_purity else empty

    masks = jnp.arange(n_total, dtype=jnp.int32)[None, :] < cut_arr[:, None]
    trivial = (cut_arr <= 0) | (cut_arr >= n_total)

    m = state.n_branches
    dtype = jnp.result_type(state.coeffs, S_ov)
    c = jnp.asarray(state.coeffs, dtype=dtype)
    c_conj = c.conj()
    norm2 = jnp.real(jnp.vdot(c, S_ov @ c))
    w_bd = jnp.outer(c_conj, c_conj)
    tiny_norm = jnp.asarray(1.0e-300 if rdtype == jnp.float64 else 1.0e-30, dtype=rdtype)
    denom = jnp.maximum(norm2 * norm2, tiny_norm)

    tri_a, tri_g = np.triu_indices(m)
    a_pairs = jnp.asarray(tri_a, dtype=jnp.int32)
    g_pairs = jnp.asarray(tri_g, dtype=jnp.int32)
    mult = jnp.asarray(np.where(tri_a == tri_g, 1.0, 2.0), dtype=rdtype)

    def _eval_cut(_carry, cut_item):
        mask_a, is_triv = cut_item
        if not is_spin:
            A_ov, B_ov = _masked_slater_block_overlaps(orb, mask_a)
            A_dn = B_dn = A_up = B_up = None
        else:
            A_dn, B_dn = _masked_slater_block_overlaps(orb_dn, mask_a)
            A_up, B_up = _masked_slater_block_overlaps(orb_up, mask_a)
            A_ov = B_ov = None

        def _pair_step(acc, pair_data):
            alpha, gamma, factor = pair_data
            if not is_spin:
                T_bd = _slater_swap_det_block(A_ov, B_ov, alpha, gamma)
            else:
                T_bd = _slater_swap_det_block(A_dn, B_dn, alpha, gamma) * _slater_swap_det_block(
                    A_up, B_up, alpha, gamma
                )
            contrib = factor * c[alpha] * c[gamma] * jnp.sum(w_bd * T_bd)
            return acc + jnp.real(contrib).astype(rdtype), None

        num, _ = jax.lax.scan(
            _pair_step, jnp.zeros((), dtype=rdtype), (a_pairs, g_pairs, mult)
        )
        q = jnp.where(is_triv, jnp.ones((), dtype=rdtype), num / denom)
        return None, q

    _, purities = jax.lax.scan(_eval_cut, None, (masks, trivial))
    tiny = jnp.finfo(rdtype).tiny
    s2 = -scale * jnp.log(jnp.maximum(purities, tiny))
    s2 = jnp.where(trivial, jnp.zeros_like(s2), s2)
    if return_purity:
        return s2, purities
    return s2


# ---------------------------------------------------------------------------
# Bosonic symplectic Lyapunov spectra and dynamical entanglement (`1710.04279`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class JordanBlock:
    r"""Real Jordan normal form block of a symplectic generator $K \in \mathfrak{sp}(2N, \mathbb{R})$.

    Attributes
    ----------
    eigenvalue : complex
        Cluster eigenvalue $\kappa = \lambda + i\omega$ with $\omega \ge 0$.
    size : int
        Jordan chain length $m_k(\kappa) \ge 1$ (`size == 1` is diagonalizable;
        `size >= 2` is a non-diagonalizable Jordan block).
    is_complex_pair : bool
        ``True`` when $\omega > 0$ represents a conjugate pair $\lambda \pm i\omega$
        whose real block dimension is $2 m_k(\kappa)$; ``False`` for a real eigenvalue
        whose real block dimension is $m_k(\kappa)$.
    """

    eigenvalue: complex
    size: int
    is_complex_pair: bool

    @property
    def real_dim(self) -> int:
        """Real phase-space dimension occupied by this Jordan block."""
        return 2 * self.size if self.is_complex_pair else self.size


@dataclass(frozen=True, slots=True)
class SymplecticLyapunovSpectrum:
    r"""Lyapunov spectrum, Kolmogorov–Sinai rate, and Jordan-block classification of $K = \sigma h_b$.

    Follows Hackl, Bianchi, Modak, and Rigol (`arXiv:1710.04279`, Sec. III and App. A).

    Attributes
    ----------
    eigenvalues : np.ndarray
        Complex eigenvalues $\kappa_i = \lambda_i + i\omega_i$ of $K$, sorted by
        descending real part $\lambda_i$.
    lyapunov_exponents : np.ndarray
        Real parts $\lambda_i = \mathrm{Re}(\kappa_i)$ sorted descending (shape `(2*N,)`).
    positive_exponents : np.ndarray
        Strictly positive Lyapunov exponents $\lambda_i > \mathrm{tol}$.
    ks_rate : float
        Kolmogorov–Sinai entropy rate $h_{\mathrm{KS}} = \sum_{\lambda_i > 0} \lambda_i$.
    classification : Literal["stable", "metastable_jordan", "hyperbolic"]
        Dynamical class of $K$: ``"hyperbolic"`` when $\max_i \lambda_i > \mathrm{tol}$,
        ``"metastable_jordan"`` when $\max_i \lambda_i \le \mathrm{tol}$ and $K$ has at
        least one non-diagonalizable Jordan block (`max_jordan_size >= 2`), and
        ``"stable"`` when all eigenvalues are purely imaginary and diagonalizable.
    jordan_blocks : tuple[JordanBlock, ...]
        Real Jordan block decomposition of $K^{\mathsf{T}}$ summing to dimension $2N$.
    max_jordan_size : int
        Maximum Jordan chain length across all blocks.
    metastable_dim : int
        Total real phase-space dimension of zero-Lyapunov non-diagonalizable blocks
        ($|\lambda| \le \mathrm{tol}$, `size >= 2`).
    symplectic_defect : float
        Algebra defect $\max |K \sigma + \sigma K^{\mathsf{T}}|$.
    """

    eigenvalues: np.ndarray
    lyapunov_exponents: np.ndarray
    positive_exponents: np.ndarray
    ks_rate: float
    classification: Literal["stable", "metastable_jordan", "hyperbolic"]
    jordan_blocks: tuple[JordanBlock, ...]
    max_jordan_size: int
    metastable_dim: int
    symplectic_defect: float


@dataclass(frozen=True, slots=True)
class SubsystemLyapunovRate:
    r"""Exact asymptotic entanglement production coefficients $(\Lambda_A, C_A)$ for subsystem $A$.

    In $S_A(t) = \Lambda_A t + C_A \ln(t) + X_A(t)$ (`arXiv:1710.04279`, Eq. (1) and Theorems 1–3),
    $\Lambda_A$ is the asymptotic linear rate and $C_A \in \mathbb{Z}_{\ge 0}$ is the exact
    logarithmic coefficient (both computed via exact subspace projection onto the generalized
    eigenspaces and Jordan chains of $K^{\mathsf{T}}$).

    Attributes
    ----------
    lambda_A : float
        Exact linear entanglement production rate $\Lambda_A$ for subsystem $A$ (in `units`).
    log_coeff_A : int
        Exact integer logarithmic coefficient $C_A$ in $S_A(t) \sim \Lambda_A t + C_A \ln(t)$
        (nats convention; multiply by $1 / \ln 2$ when comparing base-2 slopes).
    log_rate_A : float
        Logarithmic slope $C_A$ scaled into the requested entropy `units` (`"nats"` or `"bits"`).
    generic_lambda_max : float
        Generic maximal linear rate $\Lambda_{\max}^{2 N_A}$ of Theorem 2–3 (in `units`).
    generic_log_coeff_max : int
        Generic maximal integer logarithmic coefficient $C_{\max}^{2 N_A}$ of Theorem 2–3.
    is_generic : bool
        ``True`` if subsystem $A$ achieves the generic maximal $(\Lambda_{\max}^{2 N_A}, C_{\max}^{2 N_A})$.
    ks_rate : float
        Total Kolmogorov–Sinai rate $h_{\mathrm{KS}}$ (in `units`), satisfying $\Lambda_A \le h_{\mathrm{KS}}$.
    subsystem_indices : tuple[int, ...]
        Sorted physical mode indices belonging to subsystem $A$.
    units : Literal["nats", "bits"]
        Entropy unit convention.
    spectrum : SymplecticLyapunovSpectrum
        Full symplectic Lyapunov spectrum of $K$.
    """

    lambda_A: float
    log_coeff_A: int
    log_rate_A: float
    generic_lambda_max: float
    generic_log_coeff_max: int
    is_generic: bool
    ks_rate: float
    subsystem_indices: tuple[int, ...]
    units: Literal["nats", "bits"]
    spectrum: SymplecticLyapunovSpectrum


@dataclass(frozen=True, slots=True)
class BosonEntanglementTrajectory:
    r"""Time-resolved bosonic Gaussian subsystem entropies and log symplectic eigenvalues.

    Attributes
    ----------
    times : Array
        Time grid of shape `(n_times,)`.
    log_symplectic_eigenvalues : Array
        Ascending log symplectic eigenvalues $\ln \nu_k(t) \ge 0$ of $[\Gamma_b(t)]_A$
        with shape `(n_times, N_A)`.
    von_neumann : Array
        Subsystem von Neumann entropy $S_A(t)$ of shape `(n_times,)` in `units`.
    renyi2 : Array
        Subsystem Rényi-2 entropy $R_A(t) = S_A^{(2)}(t) = \sum_k \ln \nu_k(t)$ of shape
        `(n_times,)` in `units`.
    renyi : dict[float, Array]
        Mapping from each requested order $\alpha \in \text{renyi\_alphas}$ to
        $S_A^{(\alpha)}(t)$ of shape `(n_times,)` in `units`.
    units : Literal["nats", "bits"]
        Entropy unit convention (`"nats"` or `"bits"`).
    """

    times: Array
    log_symplectic_eigenvalues: Array
    von_neumann: Array
    renyi2: Array
    renyi: dict[float, Array]
    units: Literal["nats", "bits"]


def _nullspace_svd(mat: np.ndarray, rtol: float) -> np.ndarray:
    """Return an orthonormal column basis of ``ker(mat)`` via SVD."""
    n = mat.shape[1]
    if mat.shape[0] == 0:
        return np.eye(n, dtype=mat.dtype)
    _, s, Vh = np.linalg.svd(mat, full_matrices=True)
    s_ref = max(float(s[0]) if s.size else 0.0, 1.0)
    rank = int(np.sum(s > rtol * s_ref))
    return Vh[rank:, :].conj().T


def _orth_complement(Q: np.ndarray) -> np.ndarray:
    """Return an orthonormal column basis of ``span(Q)^perp``."""
    n, k = Q.shape
    if k == 0:
        return np.eye(n, dtype=Q.dtype)
    if k >= n:
        return np.zeros((n, 0), dtype=Q.dtype)
    U, _, _ = np.linalg.svd(Q, full_matrices=True)
    return U[:, k:]


def _staircase_jordan_decomposition(
    K_mat: np.ndarray,
    *,
    tol: float = 1e-9,
    cluster_tol: float | None = None,
    rank_tol: float = 1e-8,
) -> tuple[
    tuple[JordanBlock, ...],
    list[tuple[float, float, bool, list[np.ndarray]]],
    np.ndarray,
]:
    r"""Compute the real Jordan normal form of $K^{\mathsf{T}}$ via the SVD staircase algorithm.

    Avoids matrix powering $(K^{\mathsf{T}} - \kappa I)^m$ by iterating the exact
    subspace recurrence $E^{(m)} = \{v : (Q_{m-1}^{\perp})^{\dagger} (K^{\mathsf{T}} - \kappa I) v = 0\}$,
    using cluster-mean eigenvalues (which cancel $O(\epsilon^{1/m})$ Jordan-block root splitting).

    Returns ``(blocks, chains, eigenvalues)`` where each entry of ``chains`` is
    ``(lam, omega, is_complex_pair, [v^1, ..., v^m])`` spanning a real Jordan chain of
    $K^{\mathsf{T}}$ satisfying $(K^{\mathsf{T}} - \lambda I) v^l = v^{l-1}$ (real) or
    the real $(\mathrm{Re}, \mathrm{Im})$ pair of complex chains (complex $\lambda + i\omega$).
    """
    K_arr = np.asarray(K_mat, dtype=np.float64)
    if K_arr.ndim != 2 or K_arr.shape[0] != K_arr.shape[1] or (K_arr.shape[0] % 2 != 0):
        raise ValueError(
            f"Symplectic generator K must have square even shape (2*N, 2*N), got {K_arr.shape}."
        )
    KT = K_arr.T
    n2 = KT.shape[0]
    norm_K = max(float(np.linalg.norm(KT, ord="fro")), 1.0)
    raw_eigs = np.linalg.eigvals(KT)

    c_tol = (
        float(cluster_tol)
        if cluster_tol is not None
        else min(1e-5, max(1e-7, math.sqrt(max(tol, 1e-16)))) * norm_K
    )

    # Single-linkage clustering of eigenvalues to cancel O(eps^{1/m}) Jordan splitting.
    used = np.zeros(n2, dtype=bool)
    raw_clusters: list[tuple[complex, int]] = []
    for i in range(n2):
        if used[i]:
            continue
        cluster = [i]
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j in range(n2):
                if not used[j] and any(abs(raw_eigs[j] - raw_eigs[c]) <= c_tol for c in cluster):
                    cluster.append(j)
                    used[j] = True
                    changed = True
        center = complex(np.mean(raw_eigs[cluster]))
        if abs(center.imag) <= c_tol:
            center = complex(center.real, 0.0)
        raw_clusters.append((center, len(cluster)))

    # Keep distinct real clusters and upper-half-plane representatives of conjugate pairs.
    clusters: list[tuple[complex, int, bool]] = []
    for val, mult in raw_clusters:
        if val.imag < -1e-12:
            continue
        if val.imag == 0.0:
            merged_idx = None
            for idx, (mv, mm, is_c) in enumerate(clusters):
                if (not is_c) and abs(mv - val) <= c_tol:
                    merged_idx = idx
                    clusters[idx] = (
                        (mv * mm + val * mult) / (mm + mult),
                        mm + mult,
                        False,
                    )
                    break
            if merged_idx is None:
                clusters.append((val, mult, False))
        else:
            clusters.append((val, mult, True))

    blocks: list[JordanBlock] = []
    chains: list[tuple[float, float, bool, list[np.ndarray]]] = []
    clean_eigs: list[complex] = []

    for val, alg_mult, is_c in clusters:
        lam = float(val.real)
        if abs(lam) <= tol * norm_K:
            lam = 0.0
        om = float(val.imag) if is_c else 0.0

        if not is_c:
            A_scaled = (KT - lam * np.eye(n2)) / norm_K
            A_step = KT - lam * np.eye(n2)
            Qs: list[np.ndarray] = [np.zeros((n2, 0), dtype=np.float64)]
            dims = [0]
            while dims[-1] < alg_mult and len(dims) <= n2:
                Q_perp = _orth_complement(Qs[-1])
                Q_m = _nullspace_svd(Q_perp.T @ A_scaled, rank_tol)
                if Q_m.shape[1] <= dims[-1]:
                    break
                Qs.append(Q_m)
                dims.append(Q_m.shape[1])

            m_max = len(dims) - 1
            d_pad = dims + [dims[-1]]
            level_vecs: dict[int, list[np.ndarray]] = {lv: [] for lv in range(1, m_max + 1)}
            for m in range(m_max, 0, -1):
                count_m = 2 * d_pad[m] - d_pad[m - 1] - d_pad[m + 1]
                if count_m <= 0:
                    continue
                excl_cols = [Qs[m - 1]] + [v[:, None] for v in level_vecs[m]]
                excl = np.hstack(excl_cols)
                if excl.shape[1] > 0:
                    Q_ex, _ = np.linalg.qr(excl)
                    proj = Qs[m] - Q_ex @ (Q_ex.T @ Qs[m])
                else:
                    proj = Qs[m]
                U_p, _, _ = np.linalg.svd(proj, full_matrices=False)
                for k in range(count_m):
                    v = U_p[:, k]
                    chain: list[np.ndarray] = [np.empty(n2)] * m
                    cur = v
                    for lv in range(m, 0, -1):
                        chain[lv - 1] = cur
                        level_vecs[lv].append(cur)
                        cur = A_step @ cur
                    blocks.append(JordanBlock(complex(lam, 0.0), m, False))
                    chains.append((lam, 0.0, False, chain))
                    clean_eigs.extend([complex(lam, 0.0)] * m)
        else:
            kap = complex(lam, om)
            A_c_scaled = (KT.astype(np.complex128) - kap * np.eye(n2)) / norm_K
            A_c_step = KT.astype(np.complex128) - kap * np.eye(n2)
            Qcs: list[np.ndarray] = [np.zeros((n2, 0), dtype=np.complex128)]
            cdims = [0]
            while cdims[-1] < alg_mult and len(cdims) <= n2:
                Qc_perp = _orth_complement(Qcs[-1])
                Qc_m = _nullspace_svd(Qc_perp.conj().T @ A_c_scaled, rank_tol)
                if Qc_m.shape[1] <= cdims[-1]:
                    break
                Qcs.append(Qc_m)
                cdims.append(Qc_m.shape[1])

            mc_max = len(cdims) - 1
            cd_pad = cdims + [cdims[-1]]
            level_vecs_c: dict[int, list[np.ndarray]] = {lv: [] for lv in range(1, mc_max + 1)}
            for m in range(mc_max, 0, -1):
                count_m = 2 * cd_pad[m] - cd_pad[m - 1] - cd_pad[m + 1]
                if count_m <= 0:
                    continue
                excl_cols = [Qcs[m - 1]] + [v[:, None] for v in level_vecs_c[m]]
                excl = np.hstack(excl_cols)
                if excl.shape[1] > 0:
                    Q_ex, _ = np.linalg.qr(excl)
                    proj = Qcs[m] - Q_ex @ (Q_ex.conj().T @ Qcs[m])
                else:
                    proj = Qcs[m]
                U_p, _, _ = np.linalg.svd(proj, full_matrices=False)
                for k in range(count_m):
                    v = U_p[:, k]
                    cchain: list[np.ndarray] = [np.empty(n2, dtype=np.complex128)] * m
                    cur = v
                    for lv in range(m, 0, -1):
                        cchain[lv - 1] = cur
                        level_vecs_c[lv].append(cur)
                        cur = A_c_step @ cur
                    blocks.append(JordanBlock(kap, m, True))
                    chains.append((lam, om, True, [math.sqrt(2.0) * c.real for c in cchain]))
                    chains.append((lam, om, True, [math.sqrt(2.0) * c.imag for c in cchain]))
                    clean_eigs.extend([kap] * m)
                    clean_eigs.extend([kap.conjugate()] * m)

    # Sort eigenvalues deterministically by descending Re, descending |Im|, descending Im.
    eig_arr = np.asarray(clean_eigs if len(clean_eigs) == n2 else raw_eigs, dtype=np.complex128)
    order = sorted(
        range(eig_arr.size),
        key=lambda i: (
            round(float(eig_arr[i].real), 10),
            round(abs(float(eig_arr[i].imag)), 10),
            float(eig_arr[i].imag),
        ),
        reverse=True,
    )
    eig_sorted = eig_arr[order]

    blocks_sorted = tuple(
        sorted(
            blocks,
            key=lambda b: (
                round(float(b.eigenvalue.real), 10),
                b.size,
                round(float(b.eigenvalue.imag), 10),
            ),
            reverse=True,
        )
    )
    return blocks_sorted, chains, eig_sorted


def symplectic_lyapunov_spectrum(
    K: Array | np.ndarray,
    *,
    tol: float = 1e-9,
    cluster_tol: float | None = None,
) -> SymplecticLyapunovSpectrum:
    r"""Compute the exact Lyapunov spectrum, Kolmogorov–Sinai rate, and Jordan classification of $K = \sigma h_b$.

    For a quadratic bosonic Hamiltonian $\hat{H} = \frac{1}{4} R^{\mathsf{T}} h_b R$ in
    blocked $(x, p)$ order (`NOTATION.md`), the symplectic generator $K = \sigma h_b$
    lies in $\mathfrak{sp}(2N, \mathbb{R})$ ($K \sigma + \sigma K^{\mathsf{T}} = 0$).
    Its eigenvalues $\kappa_i = \lambda_i + i\omega_i$ determine the exact dynamical regime
    (`arXiv:1710.04279`, Sec. III.A):

    - ``"hyperbolic"``: $\max_i \lambda_i > \mathrm{tol}$, with Kolmogorov–Sinai rate
      $h_{\mathrm{KS}} = \sum_{\lambda_i > 0} \lambda_i > 0$ (linear entanglement growth).
    - ``"metastable_jordan"``: $\max_i \lambda_i \le \mathrm{tol}$ and $K$ is
      non-diagonalizable (`max_jordan_size >= 2`, logarithmic entanglement growth).
    - ``"stable"``: all eigenvalues are purely imaginary and diagonalizable (bounded
      quasi-periodic entanglement oscillations).

    Parameters
    ----------
    K : Array or np.ndarray
        Real symplectic generator of shape `(2*N, 2*N)` in blocked $(x, p)$ order.
    tol : float, optional
        Threshold separating zero and nonzero Lyapunov exponents.
    cluster_tol : float or None, optional
        Optional eigenvalue clustering tolerance for the SVD staircase Jordan analysis.

    Returns
    -------
    SymplecticLyapunovSpectrum
        Sorted eigenvalues, Lyapunov exponents, $h_{\mathrm{KS}}$, regime classification,
        and real Jordan block structure.
    """
    K_np = np.asarray(K, dtype=np.float64)
    if K_np.ndim != 2 or K_np.shape[0] != K_np.shape[1] or (K_np.shape[0] % 2 != 0):
        raise ValueError(
            f"Symplectic generator K must have square even shape (2*N, 2*N), got {K_np.shape}."
        )
    n = K_np.shape[0] // 2
    sigma = np.block(
        [
            [np.zeros((n, n), dtype=np.float64), np.eye(n, dtype=np.float64)],
            [-np.eye(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64)],
        ]
    )
    symp_def = float(np.max(np.abs(K_np @ sigma + sigma @ K_np.T))) if n > 0 else 0.0

    blocks, _, eig_sorted = _staircase_jordan_decomposition(
        K_np, tol=tol, cluster_tol=cluster_tol
    )
    lyap = np.real(eig_sorted).copy()
    lyap[np.abs(lyap) <= tol] = 0.0
    pos = lyap[lyap > tol]
    ks_rate = float(np.sum(pos))

    max_j = max((b.size for b in blocks), default=1)
    meta_dim = sum(
        b.real_dim for b in blocks if b.size >= 2 and abs(float(b.eigenvalue.real)) <= tol
    )

    if pos.size > 0:
        classification: Literal["stable", "metastable_jordan", "hyperbolic"] = "hyperbolic"
    elif max_j >= 2:
        classification = "metastable_jordan"
    else:
        classification = "stable"

    return SymplecticLyapunovSpectrum(
        eigenvalues=eig_sorted,
        lyapunov_exponents=lyap,
        positive_exponents=pos,
        ks_rate=ks_rate,
        classification=classification,
        jordan_blocks=blocks,
        max_jordan_size=max_j,
        metastable_dim=meta_dim,
        symplectic_defect=symp_def,
    )


def _generic_maximal_growth(
    blocks: tuple[JordanBlock, ...], n_sub_dim: int
) -> tuple[float, int]:
    r"""Evaluate Hackl–Bianchi–Modak–Rigol Theorem 2 $(\Lambda_{\max}^L, C_{\max}^L)$ for $L = 2 N_A$."""
    weights: list[tuple[float, int]] = []
    for blk in blocks:
        lam = float(blk.eigenvalue.real)
        m = blk.size
        mult = 2 if blk.is_complex_pair else 1
        for lv in range(1, m + 1):
            p_val = 2 * lv - 1 - m
            for _ in range(mult):
                weights.append((lam, p_val))
    weights.sort(key=lambda pair: (round(pair[0], 10), pair[1]), reverse=True)
    top = weights[:n_sub_dim]
    return float(sum(w[0] for w in top)), int(sum(w[1] for w in top))


def subsystem_lyapunov_rate(
    K: Array | np.ndarray,
    subsystem_indices: Sequence[int] | Array | np.ndarray,
    *,
    tol: float = 1e-9,
    cluster_tol: float | None = None,
    units: Literal["nats", "bits"] = "nats",
) -> SubsystemLyapunovRate:
    r"""Compute Hackl–Bianchi–Modak–Rigol's exact subsystem entanglement rates $(\Lambda_A, C_A)$.

    Evaluates the exact asymptotic growth

    $$
    S_A(t) = \Lambda_A \, t + C_A \ln(t) + X_A(t)
    $$

    for an arbitrary subsystem $A \subset \{0, \dots, N-1\}$ (both generic and
    non-generic/decoupled subsystems) by projecting the $2 N_A$-dimensional dual
    subspace $A^* = \mathrm{span}\{\hat{q}_i, \hat{p}_i : i \in A\}$ onto the real
    Jordan chains of $K^{\mathsf{T}}$ and performing exact matroid-greedy basis
    selection over $(\mathbb{E}, \Delta \mathbb{P})$ (`arXiv:1710.04279`, Theorems 1–3).

    Parameters
    ----------
    K : Array or np.ndarray
        Real symplectic generator $K = \sigma h_b$ of shape `(2*N, 2*N)` in blocked $(x, p)$ order.
    subsystem_indices : sequence of int or Array
        Physical mode indices $i \in \{0, \dots, N-1\}$ defining subsystem $A$.
    tol : float, optional
        Threshold separating zero and nonzero Lyapunov exponents.
    cluster_tol : float or None, optional
        Optional eigenvalue clustering tolerance for Jordan-block analysis.
    units : Literal["nats", "bits"], optional
        Entropy unit convention (default ``"nats"``).

    Returns
    -------
    SubsystemLyapunovRate
        Exact subsystem linear rate $\Lambda_A$, integer logarithmic coefficient $C_A$,
        generic Theorem 2–3 bounds, genericity flag, and underlying spectrum.
    """
    scale = _unit_scale(units)
    K_np = np.asarray(K, dtype=np.float64)
    if K_np.ndim != 2 or K_np.shape[0] != K_np.shape[1] or (K_np.shape[0] % 2 != 0):
        raise ValueError(
            f"Symplectic generator K must have square even shape (2*N, 2*N), got {K_np.shape}."
        )
    n_modes = K_np.shape[0] // 2
    sub_list = tuple(sorted({int(i) for i in np.asarray(subsystem_indices).ravel().tolist()}))
    if any(i < 0 or i >= n_modes for i in sub_list):
        raise ValueError(
            f"subsystem_indices entries must lie in [0, {n_modes - 1}], got {sub_list}."
        )

    spec = symplectic_lyapunov_spectrum(K_np, tol=tol, cluster_tol=cluster_tol)
    n_A = len(sub_list)
    dim_A = 2 * n_A
    gen_lam, gen_c = _generic_maximal_growth(spec.jordan_blocks, dim_A)

    if n_A == 0 or n_A == n_modes:
        return SubsystemLyapunovRate(
            lambda_A=0.0,
            log_coeff_A=0,
            log_rate_A=0.0,
            generic_lambda_max=scale * gen_lam,
            generic_log_coeff_max=gen_c,
            is_generic=(abs(gen_lam) <= tol and gen_c == 0),
            ks_rate=scale * spec.ks_rate,
            subsystem_indices=sub_list,
            units=units,
            spectrum=spec,
        )

    _, chains, _ = _staircase_jordan_decomposition(K_np, tol=tol, cluster_tol=cluster_tol)
    cols: list[np.ndarray] = []
    meta: list[tuple[float, int, int]] = []  # (lam, level_1based, chain_id)
    for cid, (lam, _, _, ch) in enumerate(chains):
        for lv, vec in enumerate(ch, start=1):
            cols.append(vec)
            meta.append((lam, lv, cid))
    W = np.column_stack(cols)
    n2 = 2 * n_modes
    if W.shape != (n2, n2):
        # Fallback to Theorem 2–3 generic bound if staircase missed a defective vector.
        return SubsystemLyapunovRate(
            lambda_A=scale * gen_lam,
            log_coeff_A=gen_c,
            log_rate_A=scale * float(gen_c),
            generic_lambda_max=scale * gen_lam,
            generic_log_coeff_max=gen_c,
            is_generic=True,
            ks_rate=scale * spec.ks_rate,
            subsystem_indices=sub_list,
            units=units,
            spectrum=spec,
        )

    idx_A = list(sub_list) + [i + n_modes for i in sub_list]
    E_A = np.zeros((n2, dim_A), dtype=np.float64)
    for j, row in enumerate(idx_A):
        E_A[row, j] = 1.0

    C_mat = np.linalg.solve(W, E_A)
    T_mat = C_mat.T  # (2*n_A, 2*N)
    col_norms = np.linalg.norm(T_mat, axis=0)
    t_scale = max(float(np.max(col_norms)) if col_norms.size else 1.0, 1.0)
    indep_tol = 1e-9

    picked_cols: list[np.ndarray] = []
    s_picked = [0] * len(chains)
    used_vec = [False] * n2
    lam_sum = 0.0
    c_sum = 0

    for _ in range(dim_A):
        cands = [
            (meta[j][0], (meta[j][1] - 1) - s_picked[meta[j][2]], j)
            for j in range(n2)
            if not used_vec[j]
        ]
        cands.sort(key=lambda item: (round(item[0], 9), item[1]), reverse=True)
        for lam_v, dc, j in cands:
            col = T_mat[:, j]
            if col_norms[j] <= indep_tol * t_scale:
                continue
            if picked_cols:
                B = np.column_stack(picked_cols + [col])
                sv = np.linalg.svd(B, compute_uv=False)
                if sv[-1] <= indep_tol * max(float(sv[0]), 1.0):
                    continue
            picked_cols.append(col)
            used_vec[j] = True
            s_picked[meta[j][2]] += 1
            lam_sum += lam_v
            c_sum += dc
            break

    if abs(lam_sum) <= tol * max(1.0, spec.ks_rate):
        lam_sum = 0.0
    is_gen = (abs(lam_sum - gen_lam) <= max(1e-7, 1e-6 * abs(gen_lam))) and (c_sum == gen_c)
    return SubsystemLyapunovRate(
        lambda_A=scale * lam_sum,
        log_coeff_A=int(c_sum),
        log_rate_A=scale * float(c_sum),
        generic_lambda_max=scale * gen_lam,
        generic_log_coeff_max=int(gen_c),
        is_generic=is_gen,
        ks_rate=scale * spec.ks_rate,
        subsystem_indices=sub_list,
        units=units,
        spectrum=spec,
    )


def boson_mode_renyi_entropy_from_log_nu(
    log_nu: Array,
    alpha: float = 1.0,
) -> Array:
    r"""Overflow-safe bosonic mode Rényi-$\alpha$ entropy (nats) from $\ell = \ln \nu \ge 0$.

    Evaluates $S^{(\alpha)}(\nu)$ directly from $\ell = \ln \nu$ so arbitrarily large
    symplectic eigenvalues ($\ell \gg 1$, e.g., $\nu \sim e^{80}$) never overflow:

    - $\alpha = 1$: delegates to `gaussian.bosons.mode_entropy_from_nu` for $\ell \le 20$
      and switches smoothly (to $< 10^{-17}$ discrepancy) to the exact expansion
      $\ell + (1 - \ln 2) - \frac{1}{6} e^{-2\ell} - \frac{1}{20} e^{-4\ell}$ for $\ell > 20$.
    - $\alpha = 2$: exact identity $S^{(2)}(\nu) = \ln \nu = \ell$.
    - $\alpha > 0, \alpha \ne 1$: exact formula
      $\frac{1}{\alpha - 1}\ln\!\left[\left(\frac{\nu + 1}{2}\right)^\alpha - \left(\frac{\nu - 1}{2}\right)^\alpha\right]$
      factored in $\ell$ and $x = e^{-\ell}$, switching at $\ell > 20$ to
      $\ell + \frac{\ln \alpha}{\alpha - 1} - \ln 2$.
    - $\alpha = \infty$: min-entropy $S^{(\infty)}(\nu) = \ln\frac{\nu + 1}{2} = \ell - \ln 2 + \ln(1 + e^{-\ell})$.
    """
    ell = jnp.maximum(jnp.asarray(log_nu), 0.0)
    dtype = ell.dtype
    alpha_f = float(alpha)
    if not (alpha_f > 0.0):
        raise ValueError(f"Rényi order alpha must be strictly positive, got {alpha}.")

    ln2 = jnp.asarray(math.log(2.0), dtype=dtype)
    if math.isinf(alpha_f):
        small_zero = ell <= jnp.asarray(1e-15 if dtype == jnp.float64 else 1e-7, dtype=dtype)
        val = ell - ln2 + jnp.log1p(jnp.exp(-ell))
        return jnp.where(small_zero, jnp.zeros_like(ell), jnp.maximum(val, 0.0))

    if abs(alpha_f - 2.0) <= 1e-12:
        return ell

    if abs(alpha_f - 1.0) <= 1e-12:
        large = ell > jnp.asarray(20.0, dtype=dtype)
        ell_safe_small = jnp.where(large, jnp.zeros_like(ell), ell)
        s_small = bosons.mode_entropy_from_nu(jnp.exp(ell_safe_small))
        e2 = jnp.exp(-2.0 * jnp.where(large, ell, jnp.asarray(20.0, dtype=dtype)))
        s_large = ell + (jnp.asarray(1.0, dtype=dtype) - ln2) - (e2 / 6.0) - (e2 * e2 / 20.0)
        return jnp.where(large, s_large, s_small)

    # General alpha > 0, alpha != 1, 2
    a = jnp.asarray(alpha_f, dtype=dtype)
    zero_tol = jnp.asarray(1e-15 if dtype == jnp.float64 else 1e-7, dtype=dtype)
    is_zero = ell <= zero_tol
    is_mid = (ell > zero_tol) & (ell <= jnp.asarray(1.0, dtype=dtype))
    is_large = ell > jnp.asarray(20.0, dtype=dtype)

    ell_clamped = jnp.clip(ell, zero_tol, jnp.asarray(20.0, dtype=dtype))
    x = jnp.exp(-ell_clamped)
    # Branch 1 (0 < ell <= 1): tanh(ell/2) <= 0.462 -> log1p(-tanh(ell/2)^alpha) has no cancellation.
    t_half = jnp.tanh(0.5 * ell_clamped)
    log_diff_mid = jnp.log1p(-(t_half ** a))
    # Branch 2 (1 < ell <= 20): x = exp(-ell) <= 0.368 -> u = alpha*(log1p(-x) - log1p(x)) < 0.
    u = a * (jnp.log1p(-x) - jnp.log1p(x))
    log_diff_hi = jnp.log(jnp.maximum(-jnp.expm1(u), jnp.finfo(dtype).tiny))
    log_diff = jnp.where(is_mid, log_diff_mid, log_diff_hi)
    s_finite = (a * (ell_clamped - ln2 + jnp.log1p(x)) + log_diff) / (a - 1.0)
    s_large = ell + (jnp.log(a) / (a - 1.0) - ln2)
    return jnp.where(is_zero, jnp.zeros_like(ell), jnp.where(is_large, s_large, s_finite))


def boson_subsystem_log_symplectic_eigenvalues(F_A: Array) -> Array:
    r"""Compute ascending $\ln \nu_k \ge 0$ of $\Gamma_A = F_A F_A^{\mathsf{T}}$ without squaring $F_A$.

    Given a real matrix factor $F_A$ of shape `(..., 2*N_A, M)` (for example, the
    subsystem rows of $e^{t K} L_0$), avoids forming $\Gamma_A = F_A F_A^{\mathsf{T}}$
    and avoids Cholesky factorization by using the thin SVD $F_A = U \mathrm{diag}(s) V^{\mathsf{T}}$
    rescaled by $s_{\max} = \max(s)$:

    - For $N_A = 1$, uses the exact identity $\ln \nu_1 = \ln s_1 + \ln s_2$ directly.
    - For $N_A \ge 2$, forms the unit-norm Hermitian matrix
      $\tilde{H} = i\,\mathrm{diag}(\tilde{s})\,(U^{\mathsf{T}} \sigma_A U)\,\mathrm{diag}(\tilde{s})$
      with $\tilde{s} = s / s_{\max}$ and returns $2 \ln s_{\max} + \ln \tilde{\nu}_k$.
    """
    F = jnp.asarray(F_A)
    n2 = F.shape[-2]
    if n2 % 2 != 0:
        raise ValueError(f"Expected even row dimension 2*N_A, got shape {F.shape}.")
    nA = n2 // 2
    if nA == 0:
        return jnp.zeros(F.shape[:-2] + (0,), dtype=F.dtype)

    U, s, _ = jnp.linalg.svd(F, full_matrices=False)
    tiny = jnp.asarray(jnp.finfo(F.dtype).tiny, dtype=F.dtype)
    if nA == 1:
        log_nu = jnp.log(jnp.maximum(s[..., 0], tiny)) + jnp.log(jnp.maximum(s[..., 1], tiny))
        return jnp.maximum(log_nu, 0.0)[..., None]

    s_max = jnp.maximum(jnp.max(s, axis=-1, keepdims=True), tiny)
    st = s / s_max
    # U^T sigma_A U using bosons._apply_sigma without constructing dense sigma_A.
    A_skew = jnp.swapaxes(U, -1, -2) @ bosons._apply_sigma(U, axis=-2)
    H_t = 1j * (st[..., :, None] * A_skew * st[..., None, :])
    H_t = 0.5 * (H_t + jnp.swapaxes(H_t.conj(), -1, -2))
    nu_t = jnp.linalg.eigvalsh(H_t)[..., nA:]
    log_nu = 2.0 * jnp.log(s_max) + jnp.log(jnp.maximum(nu_t, tiny))
    return jnp.maximum(log_nu, 0.0)


def boson_gaussian_entanglement_trajectory(
    Gamma0: Array | np.ndarray,
    K: Array | np.ndarray,
    times: Array | Sequence[float] | np.ndarray,
    subsystem_indices: Sequence[int] | Array | np.ndarray,
    *,
    renyi_alphas: Sequence[float] = (1.0, 2.0),
    units: Literal["nats", "bits"] = "nats",
) -> BosonEntanglementTrajectory:
    r"""Exact overflow-safe Gaussian subsystem entanglement trajectory under $\Gamma(t) = e^{t K} \Gamma_0 e^{t K^{\mathsf{T}}}$.

    Evaluates the symplectic propagator $M(t) = \exp(t K)$ vectorized over ``times`` via
    ``jax.vmap`` and ``jax.scipy.linalg.expm`` (no time-stepping integrator), factors the
    initial covariance $\Gamma_0 = L_0 L_0^{\mathsf{T}}$ (supporting both pure and mixed
    Gaussian initial states such as $\varrho_{|n,n\rangle}$), and extracts
    $\ln \nu_k(t)$ directly from the SVD of $F_A(t) = P_A e^{t K} L_0$ via
    :func:`boson_subsystem_log_symplectic_eigenvalues` so large-time exponential growth
    ($e^{2 \lambda t} \gg 10^{40}$) remains free of floating-point overflow.

    Parameters
    ----------
    Gamma0 : Array or np.ndarray
        Initial real symmetric positive-definite bosonic covariance matrix of shape
        `(2*N, 2*N)` in blocked $(x, p)$ order (`NOTATION.md`).
    K : Array or np.ndarray
        Real symplectic generator $K = \sigma h_b$ of shape `(2*N, 2*N)`.
    times : Array or sequence of float
        1D array of evaluation times.
    subsystem_indices : sequence of int or Array
        Physical mode indices $i \in \{0, \dots, N-1\}$ defining subsystem $A$.
    renyi_alphas : sequence of float, optional
        Rényi orders $\alpha > 0$ to compute (default ``(1.0, 2.0)``).
    units : Literal["nats", "bits"], optional
        Entropy unit convention (default ``"nats"``).

    Returns
    -------
    BosonEntanglementTrajectory
        Times, log symplectic eigenvalues $\ln \nu_k(t)$, von Neumann entropy $S_A(t)$,
        Rényi-2 entropy $R_A(t)$, and dictionary of requested Rényi-$\alpha$ trajectories.
    """
    scale = _unit_scale(units)
    G0 = jnp.asarray(Gamma0)
    K_j = jnp.asarray(K, dtype=G0.dtype)
    t_arr = jnp.asarray(times, dtype=G0.dtype)
    if t_arr.ndim != 1:
        raise ValueError(f"times must be 1D, got shape {t_arr.shape}.")
    if G0.ndim != 2 or G0.shape[0] != G0.shape[1] or (G0.shape[0] % 2 != 0):
        raise ValueError(f"Gamma0 must have square even shape (2*N, 2*N), got {G0.shape}.")
    if K_j.shape != G0.shape:
        raise ValueError(f"K shape {K_j.shape} does not match Gamma0 shape {G0.shape}.")

    n_modes = G0.shape[0] // 2
    sub_list = tuple(sorted({int(i) for i in np.asarray(subsystem_indices).ravel().tolist()}))
    if any(i < 0 or i >= n_modes for i in sub_list):
        raise ValueError(
            f"subsystem_indices entries must lie in [0, {n_modes - 1}], got {sub_list}."
        )

    nA = len(sub_list)
    if nA == 0:
        zeros_t = jnp.zeros((t_arr.shape[0],), dtype=G0.dtype)
        zeros_nu = jnp.zeros((t_arr.shape[0], 0), dtype=G0.dtype)
        return BosonEntanglementTrajectory(
            times=t_arr,
            log_symplectic_eigenvalues=zeros_nu,
            von_neumann=zeros_t,
            renyi2=zeros_t,
            renyi={float(a): zeros_t for a in renyi_alphas},
            units=units,
        )

    G0_sym = 0.5 * (G0 + G0.T)
    L0 = jnp.linalg.cholesky(G0_sym)
    idx_A = bosons._blocked_indices(n_modes, sub_list)

    def _one_time(t: Array) -> tuple[Array, Array]:
        M_t = expm(t * K_j)
        F_A = M_t[idx_A, :] @ L0
        log_nu = boson_subsystem_log_symplectic_eigenvalues(F_A)
        # Direct SVD Rényi-2: R_A = sum_j log(s_j) = 0.5 * log det(Gamma_A)
        s = jnp.linalg.svd(F_A, compute_uv=False)
        tiny = jnp.asarray(jnp.finfo(G0.dtype).tiny, dtype=G0.dtype)
        r2 = jnp.maximum(jnp.sum(jnp.log(jnp.maximum(s, tiny))), 0.0)
        return log_nu, r2

    log_nus, r2_nats = jax.vmap(_one_time)(t_arr)
    s1_nats = jnp.sum(boson_mode_renyi_entropy_from_log_nu(log_nus, 1.0), axis=-1)

    renyi_map: dict[float, Array] = {}
    for alpha in renyi_alphas:
        af = float(alpha)
        if abs(af - 1.0) <= 1e-12:
            renyi_map[af] = scale * s1_nats
        elif abs(af - 2.0) <= 1e-12:
            renyi_map[af] = scale * r2_nats
        else:
            sa_nats = jnp.sum(boson_mode_renyi_entropy_from_log_nu(log_nus, af), axis=-1)
            renyi_map[af] = scale * sa_nats

    return BosonEntanglementTrajectory(
        times=t_arr,
        log_symplectic_eigenvalues=log_nus,
        von_neumann=scale * s1_nats,
        renyi2=scale * r2_nats,
        renyi=renyi_map,
        units=units,
    )


__all__ = [
    "BosonEntanglementTrajectory",
    "JordanBlock",
    "SubsystemLyapunovRate",
    "SymplecticLyapunovSpectrum",
    "boson_gaussian_entanglement_trajectory",
    "boson_mode_renyi_entropy_from_log_nu",
    "boson_subsystem_log_symplectic_eigenvalues",
    "eq6_entropy_model",
    "fit_entropy_profile",
    "gaussian_sum_renyi2_entropy",
    "gaussian_sum_renyi2_profile",
    "gaussian_sum_renyi2_purity",
    "renyi2_entropy",
    "renyi2_mc",
    "renyi2_profile_mc",
    "renyi2_purity_exact",
    "renyi2_purity_mc_masked",
    "renyi2_purity_profile_mc_jit",
    "renyi2_single_spin_exact",
    "spin_variance",
    "subsystem_lyapunov_rate",
    "symplectic_lyapunov_spectrum",
]
