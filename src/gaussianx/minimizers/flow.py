"""Imaginary-time flow as a minimizer, and the integrator steps it shares with `driver`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from .. import dynamics
from ..geometry.phase import needs_retraction
from ..solvers import SolveResult
from ._base import AbstractMinimizer, ManifoldProblem

_STEPPERS = {
    "rk4": dynamics.rk4_step,
    "midpoint": dynamics.midpoint_step,
    "gl4": dynamics.gl4_step,
}


def _validate_integrator(integrator: str) -> str:
    if integrator not in _STEPPERS:
        raise ValueError(
            f"Unknown integrator {integrator!r}; expected one of {tuple(_STEPPERS)}."
        )
    return integrator


def _resolve_retract_fn(state, retract_fn):
    if retract_fn is not None:
        return retract_fn
    return (lambda x: x.retract()) if hasattr(state, "retract") else None


def _step(rhs, state, dt, args, *, velocity=None, integrator: str = "rk4"):
    """One autonomous step of `rhs(state, *args)`, retracted if the state requires it."""
    z = _STEPPERS[integrator](rhs, state, dt, *args, k1=velocity)
    return z.retract() if needs_retraction(z) else z


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ImaginaryTimeFlow(AbstractMinimizer):
    r"""Integrate the imaginary-time (free-energy) flow $\dot x = -\nabla E$ until it stops.

    Uses `problem.flow_fn`, which `ManifoldProblem.from_state` takes from the state's
    `imaginary_time_rhs`. Every step applies the state's own retraction when it
    requires one. The residual is $\max|\dot x|$ and the objective is the energy
    (or free energy) at the returned point.

    Parameters
    ----------
    dt : float
        Integration step.
    tol : float
        Stop once $\max|\dot x| \le$ `tol`.
    max_steps : int
        Maximum number of steps.
    integrator : str
        `"rk4"`, `"midpoint"` or `"gl4"`.
    retract_every : int
        With a positive value, apply `retract_fn` (default `state.retract()`) every
        `retract_every` steps and once at the end. The residual is that of the
        last step, before the final retraction.
    retract_fn : callable, optional
        Periodic retraction.
    ftol : float, optional
        Also stop, as converged, once one step changes the objective by at most
        `ftol` $\cdot \max(1, |E|)$. The objective is then evaluated at every step.
    """

    dt: float = 0.05
    tol: float = 1.0e-8
    max_steps: int = 10_000
    integrator: str = field(default="rk4", metadata={"static": True})
    retract_every: int = field(default=0, metadata={"static": True})
    retract_fn: Callable[[Any], Any] | None = field(default=None, metadata={"static": True})
    ftol: float | None = field(default=None, metadata={"static": True})

    def __post_init__(self):
        _validate_integrator(self.integrator)

    @eqx.filter_jit
    def minimize(self, problem: ManifoldProblem, x0: Any) -> SolveResult:
        if problem.flow_fn is None:
            raise TypeError("ImaginaryTimeFlow needs a problem with an imaginary-time flow_fn.")
        if problem.prepare_fn is not None:
            x0 = problem.prepare_fn(x0)
        flow, energy = problem.flow_fn, problem.energy_fn
        retract = _resolve_retract_fn(x0, self.retract_fn)
        periodic = self.retract_every > 0 and retract is not None
        track = self.ftol is not None

        def small_change(i, change, value):
            return (i >= 1) & (change <= self.ftol * jnp.maximum(1.0, jnp.abs(value)))

        def running(carry):
            _, i, v, change, value = carry
            go = (i < self.max_steps) & (dynamics.max_abs(v) > self.tol)
            if track:
                go &= jnp.isfinite(value) & ~small_change(i, change, value)
            return go

        def advance(carry):
            y, i, v, _, value = carry
            y = _step(flow, y, self.dt, (), velocity=v, integrator=self.integrator)
            i = i + 1
            if periodic:
                y = jax.lax.cond((i % self.retract_every) == 0, retract, lambda x: x, y)
            if not track:
                return y, i, flow(y), change0, value
            new = energy(y)
            return y, i, flow(y), jnp.abs(new - value), new

        value0 = energy(x0) if track else jnp.zeros(())
        change0 = jnp.full_like(value0, jnp.inf)
        x, steps, velocity, change, value = jax.lax.while_loop(
            running, advance, (x0, 0, flow(x0), change0, value0)
        )
        if periodic:
            x = retract(x)
        residual = dynamics.max_abs(velocity)
        if not track or periodic:
            value = energy(x)
        stopped = residual <= self.tol
        if track:
            stopped |= small_change(steps, change, value)
        return SolveResult(x, residual, steps, stopped & jnp.isfinite(value), value)


__all__ = ["ImaginaryTimeFlow"]
