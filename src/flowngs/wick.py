"""Short ordered products in a Gaussian reference (SDC 1707.05902, Eqs. 24–29).

The k rows of an array (..., k, 2N) specify linear forms left to right,
without conjugating their coefficients. Leading batch axes broadcast to one
scalar per product. The empty product is 1. Pure and mixed states use the
same contractions; transforming an observable into such products is separate.

For fixed k ≤ 8, projection costs O(k N² + k² N). The Wick recursion is
unrolled at trace time with at most O(k 2^k) work and O(2^k) cached moments.
It is not a long-string algorithm or a rule for general operator exponentials.
"""

from typing import Literal

import jax.numpy as jnp
from jax import Array

from .bosons import _apply_sigma


def _check_order(rows: Array) -> None:
    if rows.ndim < 2:
        raise ValueError("expected rows of shape (..., k, 2N)")
    if rows.shape[-2] > 8:
        raise ValueError("explicit Wick expansion supports at most 8 insertions")


def _contract(indices, pairs, means, moments):
    if indices in moments:
        return moments[indices]
    i, rest = indices[0], indices[1:]
    total = 0
    if means is not None:
        total = means[..., i] * _contract(rest, pairs, means, moments)
    for crossed, j in enumerate(rest):
        remaining = rest[:crossed] + rest[crossed + 1 :]
        term = pairs[..., i, j] * _contract(remaining, pairs, means, moments)
        total += -term if means is None and crossed % 2 else term
    moments[indices] = total
    return total


def _wick(pairs: Array, means: Array | None = None) -> Array:
    """Use ordered connected pairs i < j. No singletons for even fermion states."""
    k = pairs.shape[-1]
    batch, dtype = pairs.shape[:-2], pairs.dtype
    if means is not None:
        batch = jnp.broadcast_shapes(batch, means.shape[:-1])
        dtype = jnp.result_type(pairs, means)
    elif k % 2:
        return jnp.zeros(batch, dtype)

    moments = {(): jnp.ones(batch, dtype)}
    return _contract(tuple(range(k)), pairs, means, moments)


def fermion_moment(Gamma_f: Array, rows: Array) -> Array:
    """Return ⟨L₁⋯Lₖ⟩ for L = rows @ C, C = (c, c†), in an even Gaussian.

    Γ_f = ⟨C C†⟩ includes anomalous blocks. To contract with Cᵀ rather
    than C†, exchange the two blocks of the second coefficient vector.
    """
    _check_order(rows)
    c, cd = jnp.split(rows, 2, axis=-1)
    swapped = jnp.concatenate((cd, c), axis=-1)
    return _wick(rows @ (Gamma_f @ swapped.mT))


def boson_moment(Delta_R: Array, Gamma_b: Array, rows: Array) -> Array:
    """Return ⟨L₁⋯Lₖ⟩ for L = rows @ R, R = (x, p), [xᵢ,pⱼ] = 2i δᵢⱼ.

    Γ_b is symmetrized; the ordered centered contraction is Γ_b + iσ.
    For example bⱼ has row (eⱼ, i eⱼ)/2 and bⱼ† its complex conjugate.
    """
    _check_order(rows)
    columns = jnp.asarray(rows).mT
    pairs = rows @ (Gamma_b @ columns + 1j * _apply_sigma(columns))
    return _wick(pairs, jnp.matvec(rows, Delta_R))


def weyl_moment(
    Delta_R: Array,
    Gamma_b: Array,
    q: Array,
    rows: Array | None = None,
    *,
    side: Literal["left", "right"] = "left",
) -> Array:
    """Insert W = exp(i qᵀ R) on the specified side of a boson product.

    Return ⟨W L₁⋯Lₖ⟩ (left) or ⟨L₁⋯Lₖ W⟩ (right). With no rows return
    ⟨W⟩ (1707.05902, C3). Use real q of shape (..., 2N), e.g. (0, −w)
    for the momentum dressing of 1912.11907, SM36. Keep side static in JIT.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    Gamma_q = jnp.matvec(Gamma_b, q)
    chi = jnp.exp(jnp.sum(q * (1j * Delta_R - Gamma_q / 2), axis=-1))
    if rows is None:
        return chi

    # BCH: [i qᵀ R, R] = 2σq. Only the mean shifts; never divide by χ.
    shift = _apply_sigma(q, axis=-1)
    mean = Delta_R + 1j * Gamma_q + (shift if side == "left" else -shift)
    return chi * boson_moment(mean, Gamma_b, rows)
