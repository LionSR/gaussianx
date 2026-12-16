r"""Ordered products in a Gaussian reference (SDC `1707.05902`, Eqs. 24–29).

The $k$ rows of an array `(..., k, 2*N)` specify linear forms left to right,
without conjugating their coefficients. Leading batch axes broadcast to one
scalar per product. The empty product is $1$. Pure and mixed states use the
same contractions; transforming an observable into such products is separate.

Projection costs $O(k N^2 + k^2 N)$. Up to $k = 8$ the Wick recursion is
unrolled at trace time. Longer even fermion strings use the Pfaffian of
`pfaffian.py` in $O(k^3)$ work and $O(k^2)$ storage; its first derivative is
exact where the moment vanishes. Boson products are limited to $k \le 8$.
"""

from typing import Literal

import jax.numpy as jnp
from jax import Array

from .bosons import _apply_sigma
from .pfaffian import pf


def _check_rows(rows: Array) -> None:
    if rows.ndim < 2:
        raise ValueError("expected rows of shape (..., k, 2N)")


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
    r"""Use ordered connected pairs $i < j$. No singletons for even fermion states."""
    k = pairs.shape[-1]
    batch, dtype = pairs.shape[:-2], pairs.dtype
    if means is not None:
        batch = jnp.broadcast_shapes(batch, means.shape[:-1])
        dtype = jnp.result_type(pairs, means)
    elif k % 2:
        return jnp.zeros(batch, dtype)
    elif k > 8:
        # Only i < j is in product order; reversing operators adds CAR terms.
        return pf(pairs)

    moments = {(): jnp.ones(batch, dtype)}
    return _contract(tuple(range(k)), pairs, means, moments)


def fermion_pairs(Gamma_f: Array, rows: Array) -> Array:
    r"""Return the table $\langle L_i L_j \rangle_G$ of ordered contractions, $L_i$ left of $L_j$.

    $L = \mathrm{rows} \cdot C$ with $C = (c, c^\dagger)^{\mathsf{T}}$; `rows` has
    shape `(..., k, 2*N)` and is not conjugated. $\Gamma_f = \langle C C^\dagger \rangle_G$
    includes the anomalous blocks. The table is not skew:
    $\langle L_i L_j \rangle + \langle L_j L_i \rangle$ is the anticommutator.
    """
    _check_rows(rows)
    # Contract with Cᵀ rather than C† by exchanging the second row's blocks.
    c, cd = jnp.split(rows, 2, axis=-1)
    swapped = jnp.concatenate((cd, c), axis=-1)
    return rows @ (Gamma_f @ swapped.mT)


def fermion_product(pairs: Array) -> Array:
    r"""Return $\langle L_1 \cdots L_k \rangle_G$ in an even Gaussian from `pairs[..., i, j]` $= \langle L_i L_j \rangle_G$.

    Only $i < j$ is read. Odd products vanish; even ones equal the Pfaffian of
    the skew matrix with that upper triangle.
    """
    return _wick(pairs)


def fermion_moment(Gamma_f: Array, rows: Array) -> Array:
    r"""Return $\langle L_1 \cdots L_k \rangle_G$ for $L = \mathrm{rows} \cdot C$, $C = (c, c^\dagger)^{\mathsf{T}}$, in an even Gaussian.

    $\Gamma_f = \langle C C^\dagger \rangle_G$ has shape `(..., 2*N, 2*N)` and includes
    anomalous blocks. Rows of shape `(..., k, 2*N)` act left to right without conjugation.
    Odd products vanish. For even $k$ the result is $\operatorname{Pf}(A)$ with
    $A_{ij} = \langle L_i L_j \rangle_G$ for $i < j$ and $A^{\mathsf{T}} = -A$.
    """
    return fermion_product(fermion_pairs(Gamma_f, rows))


def boson_moment(Delta_R: Array, Gamma_b: Array, rows: Array) -> Array:
    r"""Return $\langle L_1 \cdots L_k \rangle_G$ for $L = \mathrm{rows} \cdot R$, $R = (x, p)^{\mathsf{T}}$, $[x_i, p_j] = 2i\delta_{ij}$.

    $\Gamma_b$ is symmetrized; the ordered centered contraction is $\Gamma_b + i\sigma$.
    For example $b_j$ has row $(e_j, i e_j)/2$ and $b_j^\dagger$ its complex conjugate.
    """
    _check_rows(rows)
    if rows.shape[-2] > 8:
        raise ValueError("boson Wick expansion supports at most 8 insertions")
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
    r"""Insert $W = \exp(i q^{\mathsf{T}} R)$ on the specified side of a boson product.

    Return $\langle W L_1 \cdots L_k \rangle_G$ (`side="left"`) or
    $\langle L_1 \cdots L_k W \rangle_G$ (`side="right"`). With no rows return
    $\langle W \rangle_G$ (`1707.05902`, C3). Use real `q` of shape `(..., 2*N)`,
    e.g. $(0, -w)$ for the momentum dressing of `1912.11907`, SM36. Keep `side` static in JIT.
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
