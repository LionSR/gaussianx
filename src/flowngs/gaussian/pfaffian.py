"""Pfaffians whose first derivatives stay exact where the Pfaffian vanishes.

Pivoted Parlett–Reid elimination gives T = M A Mᵀ with tridiagonal T and
det M = ±1. Then Pf A = det M · t₀ t₂ t₄ ⋯ for the superdiagonal t of T, and
the gradient is the Pfaffian adjugate G(A) = det M · Mᵀ G(T) M. For a
tridiagonal matrix G(T) = Pf(T) T⁻¹ is a table of products of entries of t,
so no division by the Pfaffian occurs. A column that is already zero is left
alone instead of dividing by its zero pivot.

Work is O(n³) and storage O(n²) per matrix. First derivatives hold at any
rank; second derivatives differentiate the elimination itself and are not
certified at a zero pivot.
"""

import jax
import jax.numpy as jnp
from jax import Array, lax


def _tridiagonalize(A: Array) -> tuple[Array, Array, Array]:
    """Return the superdiagonal of T = M A Mᵀ, M and det M for one skew matrix."""
    n = A.shape[-1]
    index = jnp.arange(n)

    def eliminate(carry, k):
        A, M, sign = carry
        p = jnp.argmax(jnp.where(index > k, jnp.abs(A[:, k]), -1.0))
        swap = index.at[k + 1].set(p).at[p].set(k + 1)
        A, M = A[swap][:, swap], M[swap]
        sign = jnp.where(p == k + 1, sign, -sign)
        pivot = A[k + 1, k]
        # A zero pivot is the largest entry: the column needs no elimination.
        tau = jnp.where(
            (index > k + 1) & (pivot != 0), A[:, k] / jnp.where(pivot == 0, 1, pivot), 0
        )
        A = A - jnp.outer(tau, A[k + 1]) - jnp.outer(A[:, k + 1], tau)
        return (A, M - jnp.outer(tau, M[k + 1]), sign), None

    start = (A, jnp.eye(n, dtype=A.dtype), jnp.ones((), A.real.dtype))
    (T, M, sign), _ = lax.scan(eliminate, start, jnp.arange(n - 2))
    return jnp.diagonal(T, 1), M, sign


def _tridiagonal_adjugate(t: Array) -> Array:
    """Return Pf(T) T⁻¹ for skew tridiagonal T with superdiagonal t, without division.

    Deleting rows and columns a < b leaves three decoupled chains, each of
    which needs an even length: a even, b odd, and
    ∂Pf/∂T_ab = ∏_{even k<a} t_k · ∏_{odd a<k<b} t_k · ∏_{even k>b} t_k.
    """
    n = t.size + 1
    k = jnp.arange(n - 1)
    one = jnp.ones(1, t.dtype)
    even = jnp.where(k % 2 == 0, t, 1)
    odd = jnp.where(k % 2 == 1, t, 1)
    before = jnp.concatenate((one, jnp.cumprod(even)))
    after = jnp.concatenate((jnp.cumprod(even[::-1])[::-1][1:], one, one))
    a = jnp.arange(n)[:, None]
    between = jnp.cumprod(jnp.where(k > a, odd, 1), axis=1)
    between = jnp.concatenate((jnp.ones((n, 1), t.dtype), between), axis=1)
    b = a.T
    minors = jnp.where(
        (a % 2 == 0) & (b % 2 == 1) & (a < b), before[:, None] * between * after, 0
    )
    return minors.T - minors


def _parts(A: Array) -> tuple[Array, Array]:
    t, M, sign = _tridiagonalize(A)
    return sign * jnp.prod(t[::2]), sign * (M.T @ _tridiagonal_adjugate(t) @ M)


_batched_parts = jnp.vectorize(_parts, signature="(n,n)->(),(n,n)")


@jax.custom_jvp
def _pf(A):
    return _batched_parts(A)[0]


@_pf.defjvp
def _pf_jvp(primals, tangents):
    value, G = _batched_parts(*primals)
    # d Pf = ½ tr(G dA): each independent entry appears twice in a skew dA.
    return value, jnp.sum(G.mT * tangents[0], axis=(-2, -1)) / 2


def pf(A: Array) -> Array:
    """Return Pf of the skew matrix whose strict upper triangle is that of A.

    A has shape (..., n, n); the lower triangle and diagonal are not read, so
    derivatives are with respect to the upper entries. Odd n gives zero and
    n = 0 gives one. Real and complex (not Hermitian) matrices are supported;
    there is no conjugation.
    """
    n = A.shape[-1]
    if n % 2:
        return jnp.zeros(A.shape[:-2], A.dtype)
    if n == 0:
        return jnp.ones(A.shape[:-2], A.dtype)
    upper = jnp.triu(A, 1)
    return _pf(upper - upper.mT)
