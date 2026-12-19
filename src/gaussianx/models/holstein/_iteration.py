"""Damped iterations shared by the Holstein charts, at fixed sources or fixed filling."""

from functools import partial

import jax
import jax.numpy as jnp

from ... import dynamics, solvers
from ..._compat import replace


def solve(
    correction, start, model, T, *mu, mixing, tol, max_steps
) -> solvers.SolveResult:
    """Iterate `correction(state, model, T, *mu) -> (step, residual, gap)` from `start`.

    By default `tol` is 1e-10 in float64 and 1e-5 in float32. A state at T = 0
    is accepted only if its fermion gap, returned in `aux`, exceeds `tol`.
    The model, T and the sources may be traced.
    """
    if tol is None:
        tol = 1e-10 if model.hopping.dtype == jnp.float64 else 1e-5
    _check(T, mixing, max_steps, tol)
    return _solve(
        correction, start, model, T, *mu, mixing=mixing, tol=tol, max_steps=max_steps
    )


@partial(jax.jit, static_argnums=0)
def _solve(correction, start, model, T, *mu, mixing, tol, max_steps):
    found = solvers.damped_iteration(
        correction, start, model, T, *mu, mixing=mixing, tol=tol, max_steps=max_steps
    )
    gap = found.aux
    return replace(
        found, converged=found.converged & ((T > 0) | (gap > tol)), aux={"gap": gap}
    )


def solve_at_filling(
    correction, start, model, T, filling, *args, mixing, tol, filling_atol, max_steps
) -> solvers.SolveResult:
    """Iterate `correction(x, model, T, filling, *args) -> (step, residual, (mu, achieved))`.

    Convergence requires `residual <= tol` and a filling error within
    `filling_atol`, both measured on the returned iterate. A traced filling
    outside $(0,1)$ is marked unconverged. The chemical
    potential and filling of that iterate are returned in `aux`.
    """
    _check(T, mixing, max_steps, tol, filling_atol)
    if not isinstance(filling, jax.core.Tracer) and not 0 < filling < 1:
        raise ValueError("Require 0 < filling < 1.")
    return _solve_at_filling(
        correction,
        start,
        model,
        T,
        filling,
        *args,
        mixing=mixing,
        tol=tol,
        filling_atol=filling_atol,
        max_steps=max_steps,
    )


@partial(jax.jit, static_argnums=0)
def _solve_at_filling(
    correction, start, model, T, filling, *args, mixing, tol, filling_atol, max_steps
):
    # A mapped call can contain invalid entries. Evaluate them at a safe
    # interior point and discard their solutions after the iteration.
    valid = (0 < filling) & (filling < 1)
    target = jnp.where(valid, filling, 0.5)

    def update(x):
        step, raw, (mu, achieved) = correction(x, model, T, target, *args)
        error = jnp.maximum(raw / tol, jnp.abs(achieved - target) / filling_atol)
        # A zero step cannot improve the filling. Stop iterating, but still
        # require both physical checks below, including for the initial state.
        error = jnp.where(dynamics.max_abs(step) == 0, 0.0, error)
        return step, error, (raw, mu, achieved)

    found = solvers.damped_iteration(
        update, start, mixing=mixing, tol=1.0, max_steps=max_steps
    )
    raw, mu, achieved = found.aux
    return replace(
        found,
        residual=jnp.where(valid, raw, jnp.inf),
        converged=valid & (raw <= tol) & (jnp.abs(achieved - target) <= filling_atol),
        aux={"mu": jnp.where(valid, mu, jnp.nan), "filling": achieved},
    )


def _check(T, mixing, max_steps, *tolerances):
    # T may be traced, e.g. when a transition temperature is searched for.
    if not (isinstance(T, jax.core.Tracer) or 0 <= T < jnp.inf):
        raise ValueError("Require finite T ≥ 0.")
    if not (0 < mixing <= 1 and max_steps >= 0):
        raise ValueError("Require mixing in (0, 1] and max_steps ≥ 0.")
    if not all(0 < tol < jnp.inf for tol in tolerances):
        raise ValueError("Require finite, positive tolerances.")
