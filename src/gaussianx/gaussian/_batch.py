r"""Leading batch axes of Layer-0 Gaussian kernels written for a single entry or one batch axis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import functools
from typing import Any

import jax
from jax import Array, lax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp

from .._jit import any_entry


def _leaves(args: Sequence[Any], ndims: Sequence[Any]) -> tuple[list[Array], list[int], Any]:
    """Array leaves of `args` with their ranks in `ndims`, and the tree that holds them."""
    if len(ndims) != len(args):
        raise ValueError(f"Expected {len(args)} ndims entries, got {len(ndims)}.")
    leaves, tree = jax.tree.flatten(tuple(args))
    ranks, rank_tree = jax.tree.flatten(tuple(ndims))
    if tree != rank_tree:
        raise ValueError(f"ndims PyTree structure {rank_tree} does not match arguments {tree}.")
    return leaves, ranks, tree


def run_batched(fn: Callable[..., Any], *args: Any, ndims: int | Sequence[Any]) -> Any:
    r"""Apply single-instance `fn(*args)` across broadcastable leading batch axes.

    Supports arbitrary JAX PyTree arguments: each entry in `ndims` matches the
    PyTree structure of the corresponding positional argument in `args` and gives
    the unbatched trailing rank of every array leaf. Leaves without batch axes are
    shared by all entries, and `fn` runs as it is if no leaf has any.
    """
    leaves, ranks, tree = _leaves(args, (ndims,) if isinstance(ndims, int) else ndims)
    batch = jnp.broadcast_shapes(*(x.shape[: x.ndim - n] for x, n in zip(leaves, ranks)))
    if not batch:
        return fn(*args)

    def flat(x, n):
        tail = x.shape[x.ndim - n :]
        return x if x.ndim == n else jnp.broadcast_to(x, (*batch, *tail)).reshape((-1, *tail))

    axes = [None if x.ndim == n else 0 for x, n in zip(leaves, ranks)]
    out = jax.vmap(lambda leaves: fn(*tree.unflatten(leaves)), in_axes=(axes,))(
        [flat(x, n) for x, n in zip(leaves, ranks)]
    )
    return jax.tree.map(lambda y: y.reshape((*batch, *y.shape[1:])), out)


def keep(x: Any) -> Any:
    """Mark values inside `fn` of `replace_flagged` that reverse mode stores, in place of computing them again."""

    def mark(x):  # real and imaginary parts, since JAX 0.12 fails to store complex arrays
        if jnp.iscomplexobj(x):
            return lax.complex(mark(x.real), mark(x.imag))
        return checkpoint_name(x, "keep")

    return jax.tree.map(mark, x)


def replace_flagged(
    flagged: Array, values: Any, fn: Callable[..., Any], *args: Any, ndims: Sequence[Any]
) -> Any:
    r"""Return `values` with the batch entries where `flagged` is set recomputed as `fn(*args)`.

    This serves kernels with a cheap formula that fails for a few entries, known only at run time.
    `fn` takes the same entries of all arguments along one leading axis, and returns the arrays of
    `values` for them. `ndims` gives the ranks without batch axes as in `run_batched`; arguments that
    have none are passed as they are. The flagged entries are gathered into groups of equal size, and
    groups without any are skipped, so that the cost follows their number. Prefer batch axes of the
    arguments to `jax.vmap`: a group runs for all mapped entries if one of them needs it.
    """
    batch, size = flagged.shape, flagged.size
    if size == 0:
        return values
    if not batch:
        def recompute_entry():
            return jax.tree.map(lambda new, old: jnp.where(flagged, new, old), fn(*args), values)

        return lax.cond(any_entry(flagged), recompute_entry, lambda: values)
    # Large groups suit a GPU, where a batch costs little more than one entry and each step of a loop
    # has a fixed cost. For 8 to 40 particles, these numbers were the best compromise between a few
    # flagged entries and a fully flagged batch.
    groups, smallest = (256, 1) if jax.default_backend() == "cpu" else (8, 32)
    group = max(-(-size // groups), min(size, smallest))
    groups = -(-size // group)
    leaves, ranks, tree = _leaves(args, ndims)

    def recompute():
        index = jnp.nonzero(flagged.reshape(-1), size=groups * group, fill_value=size)[0]
        entry = jnp.unravel_index(jnp.minimum(index, size - 1), batch)

        def gather(x, n):  # without broadcasting `x` to the whole batch
            lead = x.shape[: x.ndim - n]
            pick = tuple(i if d > 1 else 0 * i for d, i in zip(lead, entry[len(batch) - len(lead) :]))
            return x[pick].reshape((groups, group, *x.shape[len(lead) :]))

        batched = [x.ndim > n for x, n in zip(leaves, ranks)]
        # Gathering before the loop leaves reverse mode one scatter instead of one per group.
        gathered = [gather(x, n) for x, n, b in zip(leaves, ranks, batched) if b]

        @functools.partial(jax.checkpoint, policy=jax.checkpoint_policies.save_only_these_names("keep"))
        def one_group(xs):
            first, gathered = xs[0], iter(xs[1])
            here = [next(gathered) if b else x for x, b in zip(leaves, batched)]

            def evaluate():
                return fn(*tree.unflatten(here))

            empty = jax.tree.map(jnp.zeros_like, jax.eval_shape(evaluate))
            return lax.cond(any_entry(first < size), evaluate, lambda: empty)

        new = lax.map(one_group, (index[::group], gathered))

        def put(old, new):
            # Add to zeros: on a GPU, XLA runs `set` for complex128 as a loop over the entries.
            tail = old.shape[len(batch) :]
            kept = jnp.where(flagged.reshape(batch + (1,) * len(tail)), 0, old).reshape((size, *tail))
            return kept.at[index].add(new.reshape((-1, *tail)), mode="drop").reshape(old.shape)

        return jax.tree.map(put, values, new)

    return lax.cond(any_entry(flagged), recompute, lambda: values)
