r"""Helpers for compiled JAX kernels."""

import jax
import jax.numpy as jnp
from jax.extend.core import get_opaque_trace_state


_EAGER_TRACE = get_opaque_trace_state()


def kernel_callback(fn):
    r"""Return whether to compile a nested call and the corresponding callback.

    A callable PyTree can expose its parameters as dynamic arguments. A
    plain function may instead close over traced coefficients, even when
    all the other inputs are constant. In this case evaluate the kernel
    in the enclosing transformation to avoid caching any traced values.
    """
    if fn is None or not jax.tree_util.treedef_is_leaf(jax.tree.structure(fn)):
        return True, fn
    if get_opaque_trace_state() != _EAGER_TRACE:
        return False, fn
    try:
        hash(fn)
    except TypeError:
        return False, fn
    return True, jax.tree_util.Partial(fn)


@jax.custom_batching.custom_vmap
def any_entry(flags):
    r"""Whether any of the boolean `flags` is set, counting all entries of an enclosing `jax.vmap`.

    If the predicate of a `jax.lax.cond` depends on the entry of a `jax.vmap`, both branches run for
    all entries. With this predicate only one branch runs. It then has to serve every entry:

        jax.lax.cond(any_entry(failed), lambda: jnp.where(failed, repair(x), y), lambda: y)
    """
    return jnp.any(flags)


@any_entry.def_vmap
def _any_entry_of_batch(axis_size, batched, flags):
    del axis_size, batched
    return any_entry(flags), False


def every_entry(flags):
    r"""Whether all of the boolean `flags` are set, counting entries as in `any_entry`.

    `every_entry(x <= limit)` is the predicate for a formula that holds within limits. It is false if
    an entry is NaN, unlike `~any_entry(x > limit)`.
    """
    return ~any_entry(~flags)
