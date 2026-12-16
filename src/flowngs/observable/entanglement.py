"""Exact Rényi-2 subsystem purity and entanglement entropy for spin Cartan states (2204.02923).

Default entropy unit is **nats** (matching `NOTATION.md`), with optional
`units="bits"` for direct comparison against base-2 literature plots.
"""

from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array


def renyi2_purity_exact(
    phi: Array, M: Array, subsystem_A: Array | tuple[int, ...] | list[int]
) -> Array:
    """Exact Rényi-2 purity q_A = Tr(ρ_A²) for spin-1/2 Cartan state V(M) ⨂_n |φ_n⟩.

    Note: outer local unitaries U(w) = ⨂_n w_n do not change subsystem entanglement!
    Let B = {0, …, N-1} \\ A. Expanding ρ_A in the computational basis of A gives:

        q_A = ∑_{z_A, z'_A ∈ {±1}^{|A|}} ∏_{i ∈ A} p_i(z_i) p_i(z'_i)
              · ∏_{j ∈ B} |⟨φ_j| exp(-i/4 ∑_{i ∈ A} M_{ij} (z_i - z'_i) σ_j^z) |φ_j⟩|²

    where p_i(+1) = |α_i|², p_i(-1) = |β_i|². Exact in O(4^{|A|} |B|) time (ideal for
    small/moderate |A| ≤ 8; stochastic/Hamming-tilted estimators belong in benchmarks).
    """
    N = phi.shape[0]
    A_idx = tuple(int(i) for i in subsystem_A)
    B_idx = tuple(j for j in range(N) if j not in set(A_idx))
    nA = len(A_idx)
    if nA == 0 or len(B_idx) == 0:
        return jnp.ones((), dtype=M.dtype)

    M_sym = 0.5 * (M + M.T)
    p_up = (phi[:, 0].real ** 2 + phi[:, 0].imag ** 2)
    p_dn = (phi[:, 1].real ** 2 + phi[:, 1].imag ** 2)

    # Enumerate all 2^{nA} bitstrings z ∈ {+1, -1}^{nA}
    states = jnp.arange(1 << nA)
    bits = ((states[:, None] >> jnp.arange(nA - 1, -1, -1)[None, :]) & 1).astype(jnp.int32)
    Z_A = 1.0 - 2.0 * bits.astype(M.dtype)  # (2^{nA}, nA)

    A_arr = jnp.asarray(A_idx, dtype=jnp.int32)
    B_arr = jnp.asarray(B_idx, dtype=jnp.int32)

    # Probabilities P(z_A) = ∏_{i ∈ A} p_i(z_i)
    probs = jnp.prod(jnp.where(bits == 0, p_up[A_arr][None, :], p_dn[A_arr][None, :]), axis=1)  # (2^{nA},)

    # Phase differences θ_j(z, z') = 0.25 * ∑_{i ∈ A} (z_i - z'_i) M_{i, j}
    # For each j ∈ B: |⟨φ_j| exp(-i θ_j σ_j^z) |φ_j⟩|² = cos²(θ_j) + c_j² sin²(θ_j)
    # = 1 - (1 - c_j²) sin²(θ_j) = 1 - v_j sin²(θ_j)!
    M_AB = M_sym[A_arr][:, B_arr]  # (nA, nB)
    v_B = 4.0 * p_up[B_arr] * p_dn[B_arr]  # pole-safe 1 - c_j^2, shape (nB,)
    half_phi = 0.25 * (Z_A @ M_AB)  # (2^{nA}, nB)

    # Accumulate over z via lax.scan to keep memory O(2^{nA} nB) instead of 4^{nA} nB!
    def body(acc, z_idx):
        delta = half_phi[z_idx][None, :] - half_phi  # (2^{nA}, nB)
        # |overlap_j|² = 1 - v_j sin²(delta_j)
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
    """Exact Rényi-2 entanglement entropy S_2(A) = -log(Tr(ρ_A²)) in nats (default) or bits."""
    q_A = renyi2_purity_exact(phi, M, subsystem_A)
    s_nats = -jnp.log(jnp.maximum(q_A, jnp.finfo(q_A.dtype).tiny))
    if units == "nats":
        return s_nats
    if units == "bits":
        return s_nats / jnp.log(2.0)
    raise ValueError(f"Unknown entropy units {units!r}; expected 'nats' or 'bits'.")
