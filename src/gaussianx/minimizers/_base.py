"""Variational objectives, local coordinates and stationarity tests."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .. import dynamics
from ..geometry.manifolds import _wirtinger_to_euc
from ..solvers import SolveResult


def _tree_all_finite(tree: Any) -> Array:
    return jax.tree.reduce(
        jnp.logical_and,
        jax.tree.map(lambda x: jnp.all(jnp.isfinite(x)), tree),
        initializer=jnp.asarray(True),
    )


def _state_gradient(state, grad):
    if hasattr(state, "riemannian_grad"):
        return state.riemannian_grad(grad)
    return jax.tree.map(_wirtinger_to_euc, state, grad)


@dataclass(frozen=True, slots=True)
class ManifoldProblem:
    r"""A real objective in local coordinates on a manifold.

    Parameters
    ----------
    energy_fn : callable
        Scalar function $E(x)$.
    chart_fn : callable
        At each base point $x$, `chart_fn(x)` maps an unconstrained PyTree $K$
        of the same shape to a point $R_x(K)$ with $R_x(0) = x$. The chart
        includes any projection onto the tangent space.
    grad_norm_fn : callable
        Given $x$ and the JAX gradient of $E$ at $x$, return the physical
        stationarity residual. This test is independent of the chart used to
        reach $x$.
    """

    energy_fn: Callable[[Any], Array]
    chart_fn: Callable[[Any], Callable[[Any], Any]]
    grad_norm_fn: Callable[[Any, Any], Array]

    @classmethod
    def from_state(
        cls, H: Any, state0: Any, T: float | Array | None = None
    ) -> ManifoldProblem:
        r"""Use the state's retraction and metric for $E$ or $E-TS$."""
        if callable(H) and not hasattr(H, "energy"):
            objective = H
        elif hasattr(state0, "expect"):

            def objective(x):
                return x.expect(H)
        else:
            objective = H.energy

        def energy(x):
            value = objective(x)
            return jnp.real(value if T is None else value - T * x.entropy())

        def chart(x):
            if T is not None and hasattr(state0, "thermal_chart"):
                return x.thermal_chart()
            if hasattr(state0, "tangent_chart"):
                return x.tangent_chart()
            if hasattr(state0, "retract_step"):
                return lambda v: x.retract_step(v, 1.0)
            return lambda v: jax.tree.map(jnp.add, x, v)

        def norm(x, grad):
            return dynamics.max_abs(_state_gradient(x, grad))

        return cls(energy, chart, norm)

    @classmethod
    def from_manifold(cls, manifold, fun: Callable, *args) -> ManifoldProblem:
        r"""Use the retraction and metric of a manifold of matrices or frames."""

        def chart(x):
            def point(v):
                if hasattr(manifold, "project_tangent"):
                    v = manifold.project_tangent(x, v)
                return manifold.retract_step(x, v, 1.0)

            return point

        def norm(x, grad):
            return dynamics.max_abs(manifold.riemannian_grad(x, grad))

        return cls(lambda x: jnp.real(fun(x, *args)), chart, norm)


class AbstractMinimizer(ABC):
    """Base interface for compiled variational minimizers."""

    @abstractmethod
    def minimize(self, problem: ManifoldProblem, x0: Any) -> SolveResult:
        """Minimize `problem` starting from `x0` and return a `SolveResult`."""
        ...
