r"""Sparse boson-number-conserving bilinears in a sector of fixed total boson number.

`BosonFock(total_cutoff=True)` holds every shell up to its cutoff and applies a hopping
matrix through all $M^2$ mode pairs. A Hamiltonian $\sum_{ab} H_{ab} b_a^\dagger b_b$
that conserves the boson number needs one shell only, and each nonzero $H_{ab}$ gives one
matrix element per state of $N - 1$ bosons. The tables here are built with vectorized
NumPy on the host; the matrix elements are JAX arrays, differentiable in $H$.
"""

from __future__ import annotations

import itertools
import math
from typing import NamedTuple

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np


class BosonRaisingTables(NamedTuple):
    r"""Action of every $b_m^\dagger$ from the shell of $N - 1$ bosons into the shell of $N$.

    $b_m^\dagger |s\rangle =$ `amplitude[m, s]` $|$`target[m, s]`$\rangle$. Each state
    of $N$ bosons with $n_m > 0$ occurs exactly once in `target[m]`, with amplitude
    $\sqrt{n_m}$. `lower_occupations[s, m]` is $n_m$ in the lower state $|s\rangle$, and
    `dimension` $= \binom{M + N - 1}{N}$ counts the states of $N$ bosons, which are indexed
    by their rank in the combinatorial number system.
    """

    target: np.ndarray
    amplitude: np.ndarray
    lower_occupations: np.ndarray
    dimension: int


def boson_raising_tables(n_modes: int, n_bosons: int) -> BosonRaisingTables:
    r"""Build the `BosonRaisingTables` of `n_bosons` $\ge 1$ bosons in `n_modes` modes."""
    below = n_bosons - 1
    count = math.comb(n_modes + below - 1, below)
    # Sorted mode lists of the lower shell, from strictly increasing combinations.
    lower = np.fromiter(
        itertools.chain.from_iterable(itertools.combinations(range(n_modes + below - 1), below)),
        dtype=np.int64,
        count=count * below,
    ).reshape(count, below) - np.arange(below)
    binomial = np.array(
        [[math.comb(top, k) for k in range(1, n_bosons + 1)] for top in range(n_modes + n_bosons)]
    )
    occupations = np.zeros((count, n_modes), dtype=np.int8)
    for column in lower.T:  # one mode per state, so a plain indexed increment is exact
        occupations[np.arange(count), column] += 1
    target = np.empty((n_modes, count), dtype=np.int32)
    for mode in range(n_modes):
        raised = np.sort(np.concatenate([lower, np.full((count, 1), mode)], axis=1), axis=1)
        target[mode] = binomial[raised + np.arange(n_bosons), np.arange(n_bosons)].sum(axis=1)
    return BosonRaisingTables(
        target, np.sqrt(1.0 + occupations.T), occupations, math.comb(n_modes + n_bosons - 1, n_bosons)
    )


def boson_sector_bilinear(
    matrix: Array, tables: BosonRaisingTables, *, max_occupation: np.ndarray | None = None
) -> tuple[Array, Array, Array]:
    r"""Coordinate-format matrix elements of $\sum_{ab} H_{ab} b_a^\dagger b_b$ in one boson-number sector.

    Returns `(rows, columns, elements)`; entries with equal indices add. The sparsity
    pattern is read from the concrete zeros of `matrix`, so it must not be traced. With
    `max_occupation` (shape `(n_modes,)`), matrix elements into or out of states with
    $n_m$ above the cap are dropped: the operator is then projected on the capped states,
    for example a hard-core mode with cap 1.
    """
    left, right = np.nonzero(np.asarray(matrix))
    rows, columns = tables.target[left], tables.target[right]
    elements = matrix[left, right][:, None] * (tables.amplitude[left] * tables.amplitude[right])
    if max_occupation is None:
        return jnp.asarray(rows.ravel()), jnp.asarray(columns.ravel()), elements.ravel()
    # A state reached by raising mode m exceeds a cap when the lower state does elsewhere
    # or already sits at the cap of m.
    room = np.asarray(max_occupation) - tables.lower_occupations
    within = (room >= 0).all(axis=1)
    kept = within & (room.T[left] >= 1) & (room.T[right] >= 1)
    return jnp.asarray(rows[kept]), jnp.asarray(columns[kept]), elements[kept]


def sparse_matvec(rows: Array, columns: Array, elements: Array, dimension: int):
    """Matrix-vector product `v -> A v` of a coordinate-format matrix, for the Krylov solvers."""

    def matvec(v):
        return jax.ops.segment_sum(elements * v[columns], rows, num_segments=dimension)

    return matvec


__all__ = ["BosonRaisingTables", "boson_raising_tables", "boson_sector_bilinear", "sparse_matvec"]
