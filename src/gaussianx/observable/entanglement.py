r"""Rényi-2 subsystem purity, entanglement entropy, and Eq. (6) profile fitting for spin-$1/2$ Cartan states (`2204.02923`).

Provides exact $O(4^{|A|}|B|)$ partial-trace evaluation (`renyi2_purity_exact`,
`renyi2_entropy`), exact $O(N)$ single-spin entropy (`renyi2_single_spin_exact`),
scalable unbiased spin-1 Monte Carlo estimators (`renyi2_mc`, `renyi2_profile_mc`)
using a single batched GEMM $\boldsymbol{\theta} = J M_{AB}$ per chunk, and
Eq. (6) entanglement-profile fitting (`eq6_entropy_model`, `fit_entropy_profile`).

Default entropy unit is **nats** (matching `NOTATION.md`), with optional
`units="bits"` for direct comparison against base-2 literature plots.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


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


__all__ = [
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
]
