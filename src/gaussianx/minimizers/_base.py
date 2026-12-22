"""Variational objectives, local coordinates and stationarity tests."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import dynamics
from ..geometry.manifolds import EuclideanManifold
from ..results import SolveResult


def _tree_all_finite(tree: Any) -> Array:
    return jax.tree.reduce(
        jnp.logical_and,
        jax.tree.map(lambda x: jnp.all(jnp.isfinite(x)), tree),
        initializer=jnp.asarray(True),
    )


def over_starts(
    solve: Callable, starts: Any, vectorize: bool | None = None, *, batch_size: int | None = None
) -> Any:
    """Apply `solve` to every start stacked along the leading axis.

    Under `jax.vmap` every `while_loop` runs until the slowest start stops and batched CPU
    linear algebra is slower than single calls: 40 L-BFGS steps on 8 starts took 3.8 times
    longer vmapped than one after another on a laptop CPU. So by default the starts are
    vectorized on a GPU only, in chunks of `batch_size` when given, and run in a compiled
    `jax.lax.map` elsewhere. With several CPU devices (set
    `XLA_FLAGS=--xla_force_host_platform_device_count=n` before importing JAX) the starts are
    split evenly across them with `jax.shard_map`, one `lax.map` per device: 64 product-state
    minimizations of the 48-spin QSK model ran 7 times faster on 8 devices than on one.
    """
    if vectorize is None:
        vectorize = jax.default_backend() == "gpu"
    if vectorize:
        return jax.vmap(solve)(starts) if batch_size is None else jax.lax.map(solve, starts, batch_size=batch_size)
    devices = jax.local_devices()
    n_dev = len(devices)
    # Inside another call's shard_map the devices are taken: run there one after another.
    if n_dev == 1 or jax.sharding.get_abstract_mesh().manual_axes:
        return jax.lax.map(solve, starts)
    n = jax.tree.leaves(starts)[0].shape[0]
    pad = -n % n_dev
    padded = jax.tree.map(lambda a: jnp.concatenate([a, jnp.repeat(a[:1], pad, axis=0)]), starts)
    mesh = jax.sharding.Mesh(np.array(devices), ("starts",))
    spec = jax.sharding.PartitionSpec("starts")
    # Each device runs its own loops, so no value is replicated across them.
    run = jax.shard_map(lambda xs: jax.lax.map(solve, xs), mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)
    out = run(padded)
    return jax.tree.map(lambda a: a[:n], out)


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
    flow_fn : callable, optional
        Imaginary-time velocity at $x$, a descent direction in the state's own
        metric, for `ImaginaryTimeFlow`.
    """

    energy_fn: Callable[[Any], Array]
    chart_fn: Callable[[Any], Callable[[Any], Any]]
    grad_norm_fn: Callable[[Any, Any], Array]
    prepare_fn: Callable[[Any], Any] | None = None
    flow_fn: Callable[[Any], Any] | None = None

    @classmethod
    def from_state(
        cls, H: Any, state0: Any, T: float | Array | None = None
    ) -> ManifoldProblem:
        r"""Use the state's retraction, metric and imaginary-time flow for $E$ or $E-TS$."""
        function = callable(H) and not hasattr(H, "energy")
        if function:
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

        def flow(x):
            return x.imaginary_time_rhs(H) if T is None else x.imaginary_time_rhs(H, T)

        return cls(
            energy,
            chart,
            norm,
            prepare if hasattr(state0, "interior_start") else None,
            None if function or not hasattr(state0, "imaginary_time_rhs") else flow,
        )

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
