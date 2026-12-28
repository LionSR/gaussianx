r"""Sparse boson-number-conserving bilinears in a sector of fixed total boson number.

`BosonFock(total_cutoff=True)` holds every shell up to its cutoff and applies a hopping
matrix through all $M^2$ mode pairs. A Hamiltonian $\sum_{ab} H_{ab} b_a^\dagger b_b$
that conserves the boson number needs one shell only: lower one boson, mix the modes with
$H$, raise one boson. The tables here are built with vectorized NumPy on the host; the
product is JAX, differentiable in the nonzero entries of $H$.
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

    $b_m^\dagger |s\rangle = \sqrt{1 + n_m}\, |$`target[m, s]`$\rangle$ with
    $n_m =$ `lower_occupations[m, s]` the occupation of mode $m$ in the lower state
    $|s\rangle$. Each state of $N$ bosons with $n_m > 0$ occurs exactly once in
    `target[m]`. `dimension` $= \binom{M + N - 1}{N}$ counts the states of $N$ bosons,
    which are indexed by their rank in the combinatorial number system. The tables take
    5 bytes per entry, about $5N$ bytes per state of the sector.
    """

    target: np.ndarray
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
    occupations = np.zeros((n_modes, count), dtype=np.int8)
    for column in lower.T:  # one mode per state, so a plain indexed increment is exact
        occupations[column, np.arange(count)] += 1
    dimension = math.comb(n_modes + n_bosons - 1, n_bosons)
    target = np.empty((n_modes, count), dtype=np.int32 if dimension < 2**31 else np.int64)
    for mode in range(n_modes):
        raised = np.sort(np.concatenate([lower, np.full((count, 1), mode)], axis=1), axis=1)
        target[mode] = binomial[raised + np.arange(n_bosons), np.arange(n_bosons)].sum(axis=1)
    return BosonRaisingTables(target, occupations, dimension)


@jax.jit
def _lower_mix_raise(v: Array, target: Array, occupations: Array, neighbours: Array, weights: Array) -> Array:
    r"""Apply $\sum_{ab} H_{ab} b_a^\dagger b_b$ with $H_{ab} =$ `weights[a, i]` for $b =$ `neighbours[a, i]`."""

    def raise_mode(out, row):
        mode, columns, weight = row
        lowered = jnp.sqrt(1.0 + occupations[columns]) * v[target[columns]]  # b_c v for the neighbours c
        return out.at[target[mode]].add(jnp.sqrt(1.0 + occupations[mode]) * (weight @ lowered)), None

    return jax.lax.scan(raise_mode, jnp.zeros_like(v), (jnp.arange(len(weights)), neighbours, weights))[0]


def boson_sector_matvec(matrix: Array, tables: BosonRaisingTables, *, max_occupation: np.ndarray | None = None):
    r"""Matrix-free product `v -> H v` with $H = \sum_{ab} H_{ab} b_a^\dagger b_b$ in one boson-number sector.

    The product lowers, mixes the modes and raises,
    $H v = \sum_a b_a^\dagger \sum_b H_{ab}\, (b_b v)$, in a scan over $a$. It stores
    no matrix elements: beside the tables it holds a few vectors of the lower shell, and
    it costs one gather per nonzero $H_{ab}$ and lower state. The mixing runs over the
    occupied diagonals of `matrix`, read from its concrete zeros, so `matrix` must not be
    traced. With `max_occupation` (shape `(n_modes,)`) the operator is projected on the
    states with every $n_m$ within its cap, for example a hard-core mode with cap 1.
    """
    matrix = jnp.asarray(matrix)
    modes = np.arange(matrix.shape[0])
    left, right = np.nonzero(np.asarray(matrix))
    neighbours = modes[:, None] + np.unique(right - left)
    inside = (neighbours >= 0) & (neighbours < modes.size)
    neighbours = np.clip(neighbours, 0, modes.size - 1)
    weights = jnp.where(inside, matrix[modes[:, None], neighbours], 0.0)
    target, occupations, neighbours = map(jnp.asarray, (tables.target, tables.lower_occupations, neighbours))
    kept = None
    if max_occupation is not None:
        room = np.asarray(max_occupation, dtype=np.int16)[:, None] - tables.lower_occupations
        within = (room >= 0).all(axis=0)
        allowed = np.zeros(tables.dimension, dtype=bool)
        for mode in modes:
            allowed[tables.target[mode]] = within & (room[mode] >= 1)
        kept = jnp.asarray(allowed)

    def matvec(v):
        if kept is not None:
            v = jnp.where(kept, v, 0.0)
        out = _lower_mix_raise(v, target, occupations, neighbours, weights)
        return out if kept is None else jnp.where(kept, out, 0.0)

    return matvec


__all__ = ["BosonRaisingTables", "boson_raising_tables", "boson_sector_matvec"]
