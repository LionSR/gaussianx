r"""Internal PyTree-aware leading-batch dispatch helper for Layer-0 Gaussian kernels."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jax
from jax import Array
import jax.numpy as jnp


def run_batched(fn: Callable[..., Any], *args: Any, ndims: int | Sequence[Any]) -> Any:
    r"""Apply single-instance `fn(*args)` across broadcastable leading batch axes.

    Supports arbitrary JAX PyTree arguments: each entry in `ndims` matches the
    PyTree structure of the corresponding positional argument in `args` and gives
    the unbatched trailing rank of every array leaf. Uses a zero-overhead fast
    path when all arguments are unbatched.
    """
    if len(args) == 1 and isinstance(ndims, int):
        ndims_seq: tuple[Any, ...] = (ndims,)
    else:
        ndims_seq = tuple(ndims)
    if len(ndims_seq) != len(args):
        raise ValueError(f"Expected {len(args)} ndims entries, got {len(ndims_seq)}.")

    batch_shapes: list[tuple[int, ...]] = []
    for arg, nd_tree in zip(args, ndims_seq, strict=True):
        arg_leaves, arg_def = jax.tree.flatten(arg)
        nd_leaves, nd_def = jax.tree.flatten(nd_tree)
        if arg_def != nd_def:
            raise ValueError(
                f"ndims PyTree structure {nd_def} does not match argument {arg_def}."
            )
        for leaf, nd in zip(arg_leaves, nd_leaves, strict=True):
            batch_shapes.append(leaf.shape[: leaf.ndim - int(nd)])

    batch = jnp.broadcast_shapes(*batch_shapes) if batch_shapes else ()
    if not batch:
        return fn(*args)

    def _bcast_flat(leaf: Array, nd: int) -> Array:
        nd_i = int(nd)
        tail = leaf.shape[leaf.ndim - nd_i :] if nd_i > 0 else ()
        return jnp.broadcast_to(leaf, (*batch, *tail)).reshape((-1, *tail))

    flat_args = tuple(
        jax.tree.map(_bcast_flat, arg, nd_tree)
        for arg, nd_tree in zip(args, ndims_seq, strict=True)
    )
    out = jax.vmap(fn)(*flat_args)
    return jax.tree.map(lambda y: y.reshape((*batch, *y.shape[1:])), out)
