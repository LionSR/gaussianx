r"""Weighted Laplacians without one second derivative per direction.

Nested forward derivatives carry $\partial_lf$ and $\partial_l^2f$ of every intermediate result for each direction $l$,
although only $\sum_lw_l\partial_l^2f$ is needed. The forward Laplacian (Li et al., arXiv:2307.08214) carries the sum
itself. For $y=g(x)$ inside the calculation,

$$
\partial_ly=g'(x)\,\partial_lx,\qquad
\Delta y=g'(x)\,\Delta x+\sum_lw_l\,g''(x)[\partial_lx,\partial_lx],
$$

and the last term vanishes for linear operations. All derivatives of single operations are those of JAX, including
custom ones, so an operation without a rule here is slower but not wrong.
"""

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.extend.core import Literal


__all__ = ["forward_laplacian"]

# Linear in all arguments that can be differentiated, together.
_LINEAR = frozenset(
    "add sub neg add_any reshape squeeze expand_dims broadcast_in_dim transpose reduce_sum cumsum slice concatenate pad "
    "rev convert_element_type real imag complex conj copy copy_p gather dynamic_slice select_n scatter scatter-add "
    "scatter_add dynamic_update_slice".split()
)
# Linear in every argument alone.
_BILINEAR = frozenset(("mul", "dot_general", "conv_general_dilated"))


class _Jet(NamedTuple):
    """A value, its first derivatives with a leading axis of directions, and its Laplacian."""

    value: Array
    first: Array
    laplacian: Array


class _Root(_Jet):
    """A jet with the value zero, such as $x-x_0$ with $x_0$ from `stop_gradient`.

    A matrix product with it needs no derivative of the other factor. The derivatives of a solution of linear equations
    contain several such products.
    """


@jax.custom_jvp
def _vanishing(x: Array) -> Array:
    """Zero for an `x` that is known to be zero, with the derivatives of `x`. Without derivatives, `x` is not computed."""
    return jnp.zeros_like(x)


@_vanishing.defjvp
def _derivative_of_vanishing(primals, tangents):
    return _vanishing(*primals), tangents[0]


def _is_inexact(x: Any) -> bool:
    return jnp.issubdtype(jnp.result_type(x), jnp.inexact)


def _lift(x: Any, directions: int) -> Any:
    """`x` with zero derivatives if it is a constant. Integers have none."""
    if isinstance(x, _Jet) or not _is_inexact(x):
        return x
    x = jnp.asarray(x)
    return _Jet(x, jnp.zeros((directions, *x.shape), x.dtype), jnp.zeros_like(x))


def _contract(a: _Jet, b: _Jet, weights: Array, params: dict) -> Array:
    """Sum over the directions of the products of first derivatives in one contraction, as precise as that of `params`."""
    contract, batch = params["dimension_numbers"]
    shifted = [[i + 1 for i in axes] for axes in (*contract, *batch)]
    scaled = a.first * weights.reshape(-1, *[1] * a.value.ndim).astype(a.first.dtype)
    dims = ([0, *shifted[0]], [0, *shifted[1]]), (shifted[2], shifted[3])
    precise = {name: params[name] for name in ("precision", "preferred_element_type")}
    return 2 * jax.lax.dot_general(scaled, b.first, dims, **precise)


def _bind(eqn: Any, inputs: list) -> list:
    out = eqn.primitive.bind(*inputs, **eqn.primitive.get_bind_params(eqn.params))
    return list(out) if eqn.primitive.multiple_results else [out]


def _operation(eqn: Any, inputs: list, weights: Array) -> list:
    """One operation, by the derivatives of JAX."""
    name = eqn.primitive.name
    places = [k for k, v in enumerate(inputs) if isinstance(v, _Jet)]

    def apply(*xs):
        values = list(inputs)
        for k, x in zip(places, xs, strict=True):
            values[k] = x
        return _bind(eqn, values)

    jets = [inputs[k] for k in places]
    values, first, laplacian = (tuple(part) for part in zip(*jets, strict=True))
    smooth = [_is_inexact(v.aval) for v in eqn.outvars]

    def differentiable(*xs):
        return [y for y, keep in zip(apply(*xs), smooth, strict=True) if keep]

    def push(*tangents):
        return jax.jvp(differentiable, values, tangents)[1]

    def curved(*tangents):
        return jax.jvp(lambda *xs: jax.jvp(differentiable, xs, tangents)[1], values, tangents)

    linear = (
        name in _LINEAR
        or (name in _BILINEAR and len(places) == 1)
        or (name == "div" and places == [0])
        or (name == "triangular_solve" and places == [1])
    )
    pushed = push(*laplacian)
    roots = [isinstance(v, _Root) for v in jets]
    if linear:
        slopes = jax.vmap(push)(*first)
    elif name == "dot_general":
        if any(roots):
            slopes, pushed = [0], [0]
            for k in (0, 1):
                keep = _vanishing if roots[1 - k] else lambda v: v

                def times(x, k=k):
                    return apply(*(x if i == k else v for i, v in enumerate(values)))[0]

                slopes[0] += keep(jax.vmap(times)(first[k]))
                pushed[0] += keep(times(laplacian[k]))
        else:
            slopes = jax.vmap(push)(*first)
        # The products are summed over the directions at once, without storing one per direction.
        pushed = [pushed[0] + _contract(*jets, weights, eqn.params)]
    elif name == "mul":
        slopes = jax.vmap(push)(*first)
        # One of the factors may be a scalar.
        a, b, w = (v.reshape(*v.shape, *[1] * (1 + pushed[0].ndim - v.ndim)) for v in (*first, weights))
        pushed = [pushed[0] + 2 * jnp.sum(w * a * b, 0).astype(pushed[0].dtype)]
    else:
        slopes, second = jax.vmap(curved)(*first)
        pushed = [p + jnp.tensordot(weights.astype(s.dtype), s, 1) for p, s in zip(pushed, second, strict=True)]
    derivatives = iter(zip(slopes, pushed, strict=True))
    if name == "dot_general" and any(roots):
        return [_Root(_vanishing(apply(*values)[0]), *next(derivatives))]
    return [_Jet(y, *next(derivatives)) if keep else y for y, keep in zip(apply(*values), smooth, strict=True)]


def _scan(eqn: Any, inputs: list, weights: Array) -> list:
    """A loop that carries the derivatives next to the values."""
    params, directions = eqn.params, len(weights)
    # The carry of a loop keeps its type, so that jets lose the mark of a zero value.
    plain = lambda values: [_Jet(*v) if isinstance(v, _Root) else v for v in values]
    constants, carry, xs = map(list, params["ft_in"].update(plain(inputs)).unpack())
    lift = lambda values: [_lift(v, directions) for v in values]

    def swap(values):
        """Exchange the axis of the loop and that of the directions."""
        return [v._replace(first=jnp.swapaxes(v.first, 0, 1)) if isinstance(v, _Jet) else v for v in values]

    def body(state, x):
        out = _evaluate(params["jaxpr"].jaxpr, params["jaxpr"].consts, [*constants, *state, *x], weights)
        return lift(plain(out[: len(state)])), plain(out[len(state) :])

    carry, ys = jax.lax.scan(
        body,
        lift(carry),
        swap(xs),
        length=params["length"],
        reverse=params["reverse"],
        unroll=params["unroll"],
    )
    return [*carry, *swap(ys)]


def _evaluate(jaxpr: Any, constants: list, arguments: list, weights: Array) -> list:
    """Run a jaxpr on values and jets."""
    known = dict(zip(jaxpr.constvars, constants, strict=True)) | dict(zip(jaxpr.invars, arguments, strict=True))
    constant_of = {}  # results of `stop_gradient` and their arguments
    for eqn in jaxpr.eqns:
        inputs = [v.val if isinstance(v, Literal) else known[v] for v in eqn.invars]
        name = eqn.primitive.name
        if not any(isinstance(v, _Jet) for v in inputs):
            out = _bind(eqn, inputs)
        elif name == "stop_gradient":
            # A constant from here on: zero derivatives would cost time, and those of a singular operation are NaN.
            out = _bind(eqn, [inputs[0].value])  # still a barrier for derivatives of the result
            constant_of[id(eqn.outvars[0])] = eqn.invars[0]
        elif name == "sub" and constant_of.get(id(eqn.invars[1])) is eqn.invars[0]:
            out = [_Root(_vanishing(inputs[0].value - inputs[1]), *inputs[0][1:])]
        elif name == "optimization_barrier":
            out = jax.lax.optimization_barrier(inputs)
        elif name in ("jit", "pjit"):
            out = _evaluate(eqn.params["jaxpr"].jaxpr, eqn.params["jaxpr"].consts, inputs, weights)
        elif name == "scan":
            out = _scan(eqn, inputs, weights)
        else:
            out = _operation(eqn, inputs, weights)
        known.update(zip(eqn.outvars, out, strict=True))
    return [v.val if isinstance(v, Literal) else known[v] for v in jaxpr.outvars]


@partial(jax.jit, static_argnames="f")
def forward_laplacian(f: Callable[[Array], Any], x: Array, weights: Array) -> tuple[Any, Any, Any]:
    r"""Return $f(x)$, $\partial_lf$ with $l$ on the leading axis, and $\sum_lw_l\partial_l^2f$, for a vector `x`.

    `f` returns real or complex arrays in any PyTree, and so do the three results. The cost is about that of the
    first derivatives along all directions, in time and in memory.
    """
    jaxpr, shape = jax.make_jaxpr(f, return_shape=True)(x)
    start = _Jet(x, jnp.eye(len(x), dtype=x.dtype), jnp.zeros_like(x))
    outputs = [_lift(v, len(x)) for v in _evaluate(jaxpr.jaxpr, jaxpr.consts, [start], weights)]
    return tuple(jax.tree.unflatten(jax.tree.structure(shape), part) for part in zip(*outputs, strict=True))
