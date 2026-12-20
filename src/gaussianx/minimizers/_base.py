"""Variational objectives, local coordinates and stationarity tests."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from .. import dynamics
from ..geometry.manifolds import EuclideanManifold
from ..solvers import SolveResult


def _tree_all_finite(tree: Any) -> Array:
    return jax.tree.reduce(
        jnp.logical_and,
        jax.tree.map(lambda x: jnp.all(jnp.isfinite(x)), tree),
        initializer=jnp.asarray(True),
    )


def over_starts(solve: Callable, starts: Any, vectorize: bool | None = None) -> Any:
    """Apply `solve` to every start stacked along the leading axis.

    Under `jax.vmap` every `while_loop` runs until the slowest start stops and batched CPU
    linear algebra is slower than single calls: 40 L-BFGS steps on 8 starts took 3.8 times
    longer vmapped than one after another on a laptop CPU. So by default the starts are
    vectorized on a GPU only and run in a compiled `jax.lax.map` elsewhere.
    """
    if vectorize is None:
        vectorize = jax.default_backend() == "gpu"
    return jax.vmap(solve)(starts) if vectorize else jax.lax.map(solve, starts)


def _state_gradient(state, grad):
    if hasattr(state, "riemannian_grad"):
        return state.riemannian_grad(grad)
    return EuclideanManifold().riemannian_grad(state, grad)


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
    prepare_fn : callable, optional
        Validate or move the initial state before the first evaluation.
    """

    energy_fn: Callable[[Any], Array]
    chart_fn: Callable[[Any], Callable[[Any], Any]]
    grad_norm_fn: Callable[[Any, Any], Array]
    prepare_fn: Callable[[Any], Any] | None = None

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
            if T is not None and hasattr(x, "thermal_residual"):
                # Recover the energy derivative from dF without evaluating H twice.
                dS = jax.grad(type(x).entropy)(x)
                dE = jax.tree.map(lambda g, ds: g + T * ds, grad, dS)
                return dynamics.max_abs(x.thermal_residual(dE, T))
            return dynamics.max_abs(_state_gradient(x, grad))

        def prepare(x):
            if T is None and hasattr(x, "thermal_chart"):
                return eqx.error_if(
                    x, ~x.is_pure(),
                    "A Gaussian energy minimum requires a pure start. "
                    "For a mixed state supply T > 0 to minimize the free energy.",
                )
            if T is not None:
                x = eqx.error_if(x, ~(jnp.asarray(T) > 0), "Use T > 0 or T=None for a pure minimum.")
            return x.interior_start()

        return cls(energy, chart, norm, prepare if hasattr(state0, "interior_start") else None)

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
