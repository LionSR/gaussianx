r"""Lattice gauge theories on an open chain without their gauge field (`1805.05190`).

Gauss's law fixes the electric field on each link by the charges on one side of it. The electric energy of staggered
fermions then is a long-range interaction $\frac{1}{2} g^2 \sum_{ij} K_{ij} Q_i Q_j$ of their charges.
"""

import jax.numpy as jnp
from jax import Array

from ..lattice import open_chain_hopping


def staggered_background_charge(N: int, dtype=jnp.float64) -> Array:
    r"""Background charge $s_i$ of staggered fermions, one on the sites $i = 0, 2, \dots$ and zero on the others.

    The charge is $Q_i = n_i - s_i$. The sites with $s_i = 1$ are filled in the vacuum without hopping.
    """
    return (jnp.arange(N) % 2 == 0).astype(dtype)


def staggered_chain(N: int, eps: float | Array, mass: float | Array, dtype=jnp.float64) -> Array:
    r"""One-particle matrix of $\varepsilon \sum_i (c_i^\dagger c_{i+1} + \mathrm{h.c.}) + m \sum_i (-1)^{i+1} n_i$."""
    signs = 1.0 - 2.0 * staggered_background_charge(N, dtype=dtype)
    return open_chain_hopping(N, -eps, dtype=dtype) + mass * jnp.diag(signs)


def electric_kernel(kind: str, N: int, dtype=jnp.float64) -> Array:
    r"""Kernel $K$ of the electric energy $\frac12 g^2 \sum_\ell E_\ell^2 = \frac12 g^2 \sum_{ij} K_{ij} Q_i Q_j$.

    - `"obc"`: $E_\ell = \sum_{j \le \ell} Q_j$ gives $K_{ij} = N - 1 - \max(i, j)$.
    - `"neutral_sym"`: the mean of $E_\ell^2$ for $E_\ell = \sum_{j \le \ell} Q_j$ and
      $E_\ell = -\sum_{j > \ell} Q_j$ gives $K_{ij} = \frac{1}{2}(N - 1 - |i - j|)$.

    Both kernels are positive semidefinite, and they agree if the total charge is zero.
    """
    i = jnp.arange(N, dtype=dtype)
    if kind == "obc":
        return N - 1 - jnp.maximum(i[:, None], i)
    if kind == "neutral_sym":
        return 0.5 * (N - 1 - jnp.abs(i[:, None] - i))
    raise ValueError(f"Unknown electric kernel {kind!r}.")
