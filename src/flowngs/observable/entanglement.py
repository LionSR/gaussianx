"""Rényi-2 subsystem purity and entanglement entropy for spin-1/2 Cartan states (2204.02923).

Provides both exact O(4^{|A|} |B|) partial-trace evaluation (`renyi2_purity_exact`,
`renyi2_entropy`), exact O(N) single-spin entropy (`renyi2_single_spin_exact`), and
scalable unbiased spin-1 Monte Carlo estimators (`renyi2_mc`, `renyi2_profile_mc`)
using a single batched GEMM ``theta = J @ M_AB`` per chunk.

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
    """Pole-safe spin-z variance ``v_n = 4 |α_n|² |β_n|² = 1 - c_n² ∈ [0, 1]``."""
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
    """Exact Rényi-2 purity ``q_A = Tr(ρ_A²)`` for spin-1/2 Cartan state ``V(M) ⨂_n |φ_n⟩``.

    Outer local unitaries ``U(w) = ⨂_n w_n`` leave subsystem entanglement invariant.
    Expanding ``ρ_A`` in the computational basis of ``A`` (complement ``B``) gives:

        q_A = ∑_{z_A, z'_A ∈ {±1}^{|A|}} ∏_{i ∈ A} p_i(z_i) p_i(z'_i)
              · ∏_{j ∈ B} (1 - v_j sin²(¼ ∑_{i ∈ A} M_{ij} (z_i - z'_i)))

    Exact in O(4^{|A|} |B|) time and O(2^{|A|} |B|) memory (ideal for ``|A| ≤ 8``;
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
    """Exact Rényi-2 entanglement entropy ``S_2(A) = -log(Tr(ρ_A²))`` in nats or bits."""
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
    """Exact O(N) single-spin Rényi-2 entropy and purity for ``A = {site}``."""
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
def _mc_purity_sliced(
    key: Array,
    v_A: Array,
    v_B: Array,
    M_AB: Array,
    n_chunks: int,
    batch_size: int,
) -> tuple[Array, Array]:
    """Chunked spin-1 MC purity via one batched GEMM ``theta = J @ M_AB`` per chunk."""
    rdtype = M_AB.dtype
    nA = v_A.shape[0]
    p_edge = 0.25 * v_A

    def chunk_step(carry, chunk_key):
        sum_q, sum_q2 = carry
        u = jax.random.uniform(chunk_key, (batch_size, nA), dtype=rdtype)
        J = jnp.where(
            u < p_edge[None, :],
            -1.0,
            jnp.where(u >= 1.0 - p_edge[None, :], 1.0, 0.0),
        ).astype(rdtype)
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
def renyi2_purity_mc_masked(
    key: Array,
    v: Array,
    M_sym: Array,
    mask_A: Array,
    n_chunks: int,
    batch_size: int,
) -> tuple[Array, Array]:
    """Static-shape spin-1 MC purity (single JIT compile per N for arbitrary boolean masks)."""
    rdtype = M_sym.dtype
    N = v.shape[0]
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


@partial(jax.jit, static_argnums=(4, 5))
def renyi2_purity_profile_mc_jit(
    keys: Array,
    v: Array,
    M_sym: Array,
    masks: Array,
    n_chunks: int,
    batch_size: int,
) -> tuple[Array, Array]:
    """Compiled `vmap` over boolean subsystem masks for a single `(v, M_sym)` state."""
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
    """Estimate subsystem Rényi-2 entropy and purity via unbiased spin-1 Monte Carlo.

    Uses ``q_A = E_{j ~ P_A}[∏_{k ∈ B} (1 - v_k sin²(½ (jᵀ M_{AB})_k))]`` with
    ``P(j_n = ±1) = v_n/4, P(j_n = 0) = 1 - v_n/2``, automatically sampling on the
    smaller of ``(A, B)``. Emits a `RuntimeWarning` when ``se_q / q_mean > warn_rel_se``
    (finite-sample Jensen bias regime for ``-log(q_mean)``).

    Returns ``(S2, se_S2, q_mean, se_q)`` as Python floats.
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
    """Evaluate Rényi-2 entropy for contiguous subsystems ``A = {0, ..., L-1}``.

    Uses one static-shape JIT compile per ``N`` via `jax.vmap` over ``L_values``.
    Returns numpy arrays ``(S2, se_S2, q_mean, se_q)`` of shape ``(len(L_values),)``.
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
