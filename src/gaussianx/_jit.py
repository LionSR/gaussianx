r"""Prepare callbacks for reuse by a JAX kernel."""

import jax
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
