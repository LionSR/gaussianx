r"""Amplitudes of occupied modes, and their ratios when a few fermions move.

A state with fixed tables has the amplitude $\det W[I, :]$ or $\mathrm{Pf}\, F[I, I]$ for the sorted occupied
modes $I$. The columns of $W$ are orbitals, and $F^{\mathsf{T}} = -F$ is the pair function of an even Gaussian
state. If $k$ of $n$ fermions move, $k$ rows of the matrix change, and for a Pfaffian the same $k$ columns. Then
the old inverse gives the ratio of the amplitudes and the new inverse in $O(k n^2)$ steps, where a new
factorization takes $O(n^3)$. The package `lrux` (extra `vmc`) computes these updates.

A moved fermion keeps its place in the list of occupied modes, so the list is not sorted. Sorting changes the
amplitude by the sign of the permutation, and `hop_parity` gives the change of this sign.

The tables must not depend on the occupation. With backflow, or after a move that changes a conditional rotation,
every row changes, and `occupy` has to compute the amplitude again.
"""

from dataclasses import dataclass, field
import functools

import jax
import jax.numpy as jnp
from jax import Array

from .pfaffian import _fermix_det, _fermix_path, _raw_pf, permutation_parity


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Occupied:
    """Occupied modes with their amplitude.

    Attributes
    ----------
    occ : Array
        Occupied modes `(n,)` in any order.
    amplitude : Array
        Determinant or Pfaffian of the sorted modes.
    inverse : Array
        Inverse of `table[occ]`, or of `table[occ][:, occ]` if `paired`.
    paired : bool
        True for the Pfaffian of a pair function, false for the determinant of orbitals.
    """

    occ: Array
    amplitude: Array
    inverse: Array
    paired: bool = field(metadata={"static": True})


def _rows(table: Array, modes: Array, occ: Array, paired: bool) -> Array:
    """Rows of the matrix of `occ` that belong to `modes`."""
    return table[modes][:, occ] if paired else table[modes]


def occupy(table: Array, occ: Array, *, paired: bool = False) -> Occupied:
    """Amplitude of the modes `occ` from orbitals `(modes, n)` or, if `paired`, a pair function `(modes, modes)`."""
    factorize = _raw_pf if paired else _fermix_det
    value, inverse = factorize(_rows(table, occ, occ, paired), return_inv=True)
    return Occupied(occ, permutation_parity(occ) * value, inverse, paired)


def _moved(occ: Array, slots: Array) -> Array:
    return jnp.zeros(occ.shape, bool).at[slots].set(True)


def hop_parity(occ: Array, slots: Array, modes: Array) -> Array:
    """Sign of the permutation that sorts the modes after `occ[slots]` move to `modes`, times the sign before.

    `slots` and `modes` are arrays `(k,)`. The `modes` are empty before the move.
    """
    old, new = occ[slots], modes
    low, high = jnp.minimum(old, new)[:, None], jnp.maximum(old, new)[:, None]
    passed = (low < occ) & (occ < high) & ~_moved(occ, slots)
    exchanged = jnp.triu((old[:, None] > old) != (new[:, None] > new), 1)
    return 1 - 2 * ((jnp.sum(passed) + jnp.sum(exchanged)) % 2)


@functools.partial(jax.jit, static_argnames=("name", "return_update"))
def _lrux(name: str, *args, return_update: bool):
    """`lrux.<name>(*args)`, whose small determinants and Pfaffians come from `fermix`."""
    import lrux

    with _fermix_path():
        return getattr(lrux, name)(*args, return_update=return_update)


def hop(
    table: Array, state: Occupied, slots: Array, modes: Array, *, update: bool = False
) -> Array | tuple[Array, Occupied]:
    """Ratio of the new to the old amplitude when the fermions `state.occ[slots]` move to the empty `modes`.

    `slots` and `modes` are integers or arrays `(k,)`. With `update`, return the ratio and the new `Occupied`.

    An update of a Pfaffian contains a Pfaffian of 2k rows, which comes from `fermix`. Its kernels are fast on an
    NVIDIA A100 or newer. On a CPU and on older GPUs `occupy` is faster once more than a fifth to a third of the
    fermions move.
    """
    slots, modes = jnp.atleast_1d(slots), jnp.atleast_1d(modes)
    occ = state.occ.at[slots].set(modes)
    old, new = (_rows(table, o[slots], o, state.paired) for o in (state.occ, occ))
    change = (new - old).T
    if state.paired:
        # The matrix changes by Σ e cᵀ - c eᵀ with the columns c of `change` and the unit vectors e of the slots.
        # Entries between two moved fermions occur in two terms of the sum, so each term takes one half.
        change = jnp.where(_moved(occ, slots)[:, None], change / 2, change)
        result = _lrux("pf_lru", state.inverse, (change, slots), return_update=update)
    else:
        result = _lrux("det_lru", state.inverse, change, slots, return_update=update)
    parity = hop_parity(state.occ, slots, modes)
    if not update:
        return parity * result
    ratio = parity * result[0]
    return ratio, Occupied(occ, state.amplitude * ratio, result[1], state.paired)


def inverse_error(table: Array, state: Occupied) -> Array:
    """Largest entry of the matrix times its inverse, minus the identity. It grows with the number of updates."""
    matrix = _rows(table, state.occ, state.occ, state.paired)
    return jnp.max(jnp.abs(matrix @ state.inverse - jnp.eye(state.occ.size)))


__all__ = ["Occupied", "hop", "hop_parity", "inverse_error", "occupy"]
