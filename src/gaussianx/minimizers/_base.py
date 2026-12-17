"""Core optimization result containers, manifold problem descriptors, and shared search helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .. import dynamics
from .._state import VariationalState
from ..geometry.manifolds import project_grassmann


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SolveResult:
    """Unified JAX PyTree result returned by `AbstractMinimizer.minimize` and `minimizers.minimize`.

    Attributes
    ----------
    value : PyTree
        Final optimized point / variational state on the manifold.
    objective : Array
        Scalar objective value (energy or free energy) at `value`.
    residual : Array
        Final optimality residual (e.g. `max |grad_R|` or `max |v|`).
    steps : Array
        Number of accepted optimization iterations.
    converged : Array
        Boolean convergence flag (`residual <= tol`).
    aux : Any, optional
        Optional auxiliary solver diagnostics (default `None`).
    """

    value: Any
    objective: Array
    residual: Array
    steps: Array
    converged: Array
    aux: Any = None

    def to_minimum(self) -> Minimum:
        """Convert to legacy `Minimum(x, value, gradient, steps, converged)` NamedTuple."""
        return Minimum(
            x=self.value,
            value=self.objective,
            gradient=self.residual,
            steps=self.steps,
            converged=self.converged,
        )


class Minimum(NamedTuple):
    """Legacy optimization result container `(x, value, gradient, steps, converged)`."""

    x: object  # PyTree of the end point
    value: Array
    gradient: Array  # largest absolute component at x
    steps: Array  # accepted line searches
    converged: Array  # gradient <= gtol

    def to_result(self, aux: Any = None) -> SolveResult:
        """Convert to unified `SolveResult`."""
        return SolveResult(
            value=self.x,
            objective=self.value,
            residual=self.gradient,
            steps=self.steps,
            converged=self.converged,
            aux=aux,
        )


def _tree_all_finite(tree: Any) -> Array:
    acc = jnp.asarray(True)
    for leaf in jax.tree.leaves(tree):
        acc = acc & jnp.all(jnp.isfinite(leaf))
    return acc


def _tree_where(cond: Array, a: Any, b: Any) -> Any:
    return jax.tree.map(lambda x, y: jnp.where(cond, x, y), a, b)


def _frob_inner(a: Any, b: Any) -> Array:
    leaves_a = jax.tree.leaves(a)
    leaves_b = jax.tree.leaves(b)
    if not leaves_a:
        return jnp.asarray(0.0)
    return sum(
        jnp.real(jnp.sum(x.conj() * y)) for x, y in zip(leaves_a, leaves_b, strict=True)
    )


def _wirtinger_slope(euc_grad: Any, tangent: Any) -> Array:
    """Exact real directional derivative Re sum(g_jax * v) along `tangent`."""
    leaves_g = jax.tree.leaves(euc_grad)
    leaves_v = jax.tree.leaves(tangent)
    if not leaves_g:
        return jnp.asarray(0.0)
    return sum(
        jnp.real(jnp.sum(g * v)) for g, v in zip(leaves_g, leaves_v, strict=True)
    )


def _state_riemannian_grad(state: Any, euc_grad: Any) -> Any:
    """Compute Riemannian gradient on any `VariationalState`, with Grassmann fallback for `SpinSlater`."""
    if hasattr(state, "riemannian_grad"):
        if (
            type(state).riemannian_grad is VariationalState.riemannian_grad
            and hasattr(state, "down")
            and hasattr(state, "up")
            and getattr(state, "sector", None) == "fermion"
        ):
            g_dn = (
                euc_grad.down.conj()
                if jnp.iscomplexobj(state.down)
                else jnp.real(euc_grad.down)
            )
            g_up = (
                euc_grad.up.conj()
                if jnp.iscomplexobj(state.up)
                else jnp.real(euc_grad.up)
            )
            return type(state)(
                down=project_grassmann(state.down, g_dn).astype(state.down.dtype),
                up=project_grassmann(state.up, g_up).astype(state.up.dtype),
            )
        return state.riemannian_grad(euc_grad)
    return jax.tree.map(
        lambda x, g: (g.conj() if jnp.iscomplexobj(x) else jnp.real(g)).astype(x.dtype),
        state,
        euc_grad,
    )


def _state_transport(state: Any, to_state: Any, tangent: Any) -> Any:
    """Vector transport of `tangent` from `state` to `to_state`, with `SpinSlater` Grassmann fallback."""
    if hasattr(state, "transport"):
        if (
            type(state).transport is VariationalState.transport
            and hasattr(to_state, "down")
            and hasattr(to_state, "up")
            and getattr(to_state, "sector", None) == "fermion"
        ):
            return type(to_state)(
                down=project_grassmann(to_state.down, tangent.down).astype(to_state.down.dtype),
                up=project_grassmann(to_state.up, tangent.up).astype(to_state.up.dtype),
            )
        return state.transport(tangent, to_state)
    return tangent


def _armijo_backtrack(
    init_carry,
    retract_step,
    eval_obj,
    accept_fn,
    next_step_fn,
    max_tries: int,
    *,
    skip=False,
):
    """Shared `jax.lax.while_loop` Armijo backtracking search returning `(step, x, val, ok, tries)`."""
    one_i = jnp.asarray(1, dtype=jnp.int32)
    skip_flag = jnp.asarray(skip)

    def cond(carry):
        _, _, _, ok, tries = carry
        return (~ok) & (~skip_flag) & (tries < max_tries)

    def body(carry):
        step_cur, _, _, _, tries = carry
        step_eval = next_step_fn(step_cur, tries)
        x_try = retract_step(step_eval)
        val_try = eval_obj(x_try)
        ok_try = accept_fn(step_eval, val_try, tries)
        return (step_eval, x_try, val_try, ok_try, tries + one_i)

    return jax.lax.while_loop(cond, body, init_carry)


@dataclass(frozen=True, slots=True)
class ManifoldProblem:
    """Functional specification of a smooth optimization problem on a Riemannian manifold.

    Parameters
    ----------
    energy_fn : callable
        Real-valued scalar objective `energy_fn(x) -> Array`.
    value_and_descent_fn : callable
        Returns `(val, descent_tangent, slope)` at `x`, where `descent_tangent` lies in
        $T_x M$ with directional derivative `slope <= 0`.
    retract_step_fn : callable
        Manifold step retraction `retract_step_fn(x, tangent, step) -> x_new`.
    inner_fn : callable or None, optional
        Real Riemannian inner product `inner_fn(x, u, v) -> Array` (defaults to real Frobenius).
    transport_fn : callable or None, optional
        Vector transport `transport_fn(x, to_x, tangent) -> tangent_at_to_x` (defaults to identity).
    grad_norm_fn : callable, optional
        Scalar optimality residual norm on tangent PyTrees (default `dynamics.max_abs`).
    """

    energy_fn: Callable[[Any], Array]
    value_and_descent_fn: Callable[[Any], tuple[Array, Any, Array]]
    retract_step_fn: Callable[[Any, Any, Array], Any]
    inner_fn: Callable[[Any, Any, Any], Array] | None = None
    transport_fn: Callable[[Any, Any, Any], Any] | None = None
    grad_norm_fn: Callable[[Any], Array] = dynamics.max_abs

    @classmethod
    def from_state(
        cls,
        H: Any,
        state0: Any,
        T: float | Array | None = None,
        *,
        energy_fn: Callable[[Any], Array] | None = None,
        grad_norm_fn: Callable[[Any], Array] | None = None,
    ) -> ManifoldProblem:
        """Build a `ManifoldProblem` from a Hamiltonian (or scalar callable) and a `VariationalState`."""
        del state0  # Reserved for future state-specialized problem hooks; kept for clean API.
        if energy_fn is not None:
            raw_obj = energy_fn
        elif callable(H) and not hasattr(H, "energy"):
            raw_obj = H
        else:

            def raw_obj(st):
                return st.expect(H) if hasattr(st, "expect") else H.energy(st)

        if T is None:

            def obj_fn(st):
                return jnp.real(raw_obj(st))

        else:

            def obj_fn(st):
                return jnp.real(raw_obj(st) - T * st.entropy())

        vg = jax.value_and_grad(obj_fn)

        def value_and_descent_fn(st):
            val, euc_grad = vg(st)
            g_r = _state_riemannian_grad(st, euc_grad)
            v = jax.tree.map(lambda a: -a, g_r)
            slope = _wirtinger_slope(euc_grad, v)
            return val, v, slope

        def retract_step_fn(st, v, step):
            if hasattr(st, "retract_step"):
                return st.retract_step(v, step)
            moved = jax.tree.map(lambda y, dy: (y + step * dy).astype(y.dtype), st, v)
            return moved.retract() if hasattr(moved, "retract") else moved

        def inner_fn(st, u, v):
            if hasattr(st, "tangent_inner"):
                return st.tangent_inner(u, v)
            return _frob_inner(u, v)

        def transport_fn(st, to_st, v):
            return _state_transport(st, to_st, v)

        return cls(
            energy_fn=obj_fn,
            value_and_descent_fn=value_and_descent_fn,
            retract_step_fn=retract_step_fn,
            inner_fn=inner_fn,
            transport_fn=transport_fn,
            grad_norm_fn=dynamics.max_abs if grad_norm_fn is None else grad_norm_fn,
        )

    @classmethod
    def from_manifold(
        cls,
        manifold: Any,
        fun: Callable[..., Array] | None,
        *args,
        value_and_grad_fn: Callable[..., tuple[Array, Any]] | None = None,
        grad_norm_fn: Callable[[Any], Array] | None = None,
    ) -> ManifoldProblem:
        """Build a `ManifoldProblem` from a Layer-0 `Manifold` descriptor and scalar objective."""
        if fun is None and value_and_grad_fn is None:
            raise ValueError("Provide at least one of `fun` or `value_and_grad_fn`.")

        def energy_fn(x):
            if fun is not None:
                return jnp.real(fun(x, *args))
            return jnp.real(value_and_grad_fn(x, *args)[0])

        if value_and_grad_fn is None:
            vg = jax.value_and_grad(energy_fn)
        else:

            def vg(x):
                return value_and_grad_fn(x, *args)

        def value_and_descent_fn(x):
            val, euc_grad = vg(x)
            g_r = manifold.riemannian_grad(x, euc_grad)
            v = jax.tree.map(lambda a: -a, g_r)
            slope = -manifold.inner(x, g_r, g_r)
            return jnp.real(val), v, slope

        return cls(
            energy_fn=energy_fn,
            value_and_descent_fn=value_and_descent_fn,
            retract_step_fn=manifold.retract_step,
            inner_fn=manifold.inner,
            transport_fn=manifold.transport,
            grad_norm_fn=dynamics.max_abs if grad_norm_fn is None else grad_norm_fn,
        )


class AbstractMinimizer(ABC):
    """Base interface for compiled Riemannian and quasi-Newton minimizers."""

    @abstractmethod
    def minimize(self, problem: ManifoldProblem, x0: Any) -> SolveResult:
        """Minimize `problem` starting from `x0` and return a `SolveResult`."""
        ...
