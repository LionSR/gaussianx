"""Tell a minimum from a saddle point at the end of a minimization (Layer 3)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from copy import replace
from ..geometry.krylov import tridiagonal, lanczos_reorth
from ..geometry.tangent import eigh, real_chart
from ..results import SolveResult
from ._base import ManifoldProblem

# At a saddle point of a Slater determinant with 10^4 coordinates, the lowest curvature was -8e-5 of the largest one,
# close to the threshold of `saddle`. Ten random starts needed 57 to 67 steps to find it.
_LANCZOS_STEPS = 100
_TRIAL_STEPS = (0.01, 0.03, 0.1, 0.3, 1.0)


class Curvature(NamedTuple):
    r"""Lowest curvature of $E(R_x(K))$ at $K=0$ found by one Lanczos pass.

    Attributes
    ----------
    lowest, highest : Array
        Extremal Ritz values of the Hessian in the coordinates of the chart.
    direction : Array
        Unit vector of the lowest one, in the real coordinates of `geometry.tangent.real_chart`.
    saddle : Array
        Whether `lowest` is below $-10 \epsilon^{1/3}$ times the largest curvature in magnitude, where $\epsilon$ is
        the machine precision.
    """

    lowest: Array
    highest: Array
    direction: Array
    saddle: Array


def lowest_curvature(problem: ManifoldProblem, x: Any, *, steps: int = _LANCZOS_STEPS) -> Curvature:
    r"""Estimate the lowest eigenvalue of the Hessian of `problem` at a stationary point `x`.

    Every Ritz value lies above the lowest eigenvalue. A negative result therefore proves that
    `x` is not a minimum, while a positive one only makes it likely: a weakly negative
    direction can need more `steps`, and the energy can still fall at higher order along a flat
    one. Only several starts help there. Each step takes one gradient.
    """
    zero, restore = real_chart(jax.tree.map(jnp.zeros_like, x))
    point = problem.chart_fn(x)
    gradient = jax.grad(lambda z: problem.energy_fn(point(restore(z))))
    eps = jnp.finfo(zero.dtype).eps
    at_x, h = gradient(zero), eps**0.5  # balances the truncation and roundoff errors of the difference

    def hessian(v):
        return (gradient(h * v) - at_x) / h

    start = jax.random.normal(jax.random.PRNGKey(0), zero.shape, zero.dtype)
    V, alphas, betas, _ = lanczos_reorth(hessian, start, min(steps, zero.size))
    # The rows after a breakdown are zero and must not add a zero eigenvalue.
    used = jnp.any(V != 0, axis=1)
    alphas = jnp.where(used, alphas, jnp.max(jnp.where(used, alphas, -jnp.inf)))
    evals, evecs = eigh(tridiagonal(alphas, betas))
    lowest, highest = evals[0], evals[-1]
    saddle = lowest < -10 * eps ** (1 / 3) * jnp.maximum(jnp.abs(lowest), jnp.abs(highest))
    return Curvature(lowest, highest, evecs[:, 0] @ V, saddle)


def minimize_past_saddles(
    solver: Any,
    problem: ManifoldProblem,
    x0: Any,
    checks: int,
    *,
    curvature_chart_fn: Callable[[Any], Callable[[Any], Any]] | None = None,
) -> SolveResult:
    """Minimize, and after each run leave a saddle point along its lowest curvature.

    A run that stalls above the tolerance is tested like a converged one, but not a run that used up
    its steps. At most `checks` endpoints are tested and left. If the last one is still a saddle point,
    `converged` is false. `aux` holds the last `curvature` and the number of `saddles` met.
    `steps` counts all runs. When `curvature_chart_fn` is given, the Hessian probe and step off the
    saddle use that local chart (for instance, amplitude-balanced branch coordinates in a sum of
    states), while `solver.minimize` keeps `problem.chart_fn`.
    """
    curv_problem = problem if curvature_chart_fn is None else replace(problem, chart_fn=curvature_chart_fn)

    def leave(result, direction):
        _, restore = real_chart(jax.tree.map(jnp.zeros_like, result.value))
        point = curv_problem.chart_fn(result.value)
        sizes = jnp.asarray([sign * s for s in _TRIAL_STEPS for sign in (1, -1)], direction.dtype)
        energies = jax.lax.map(lambda s: curv_problem.energy_fn(point(restore(s * direction))), sizes)
        best = jnp.argmin(jnp.where(jnp.isfinite(energies), energies, jnp.inf))
        return point(restore(sizes[best] * direction))

    def run(carry):
        result, direction, saddle, saddles, _ = carry
        # The loop holds the only copy of the solver: its first pass starts from `x0`.
        x = jax.lax.cond(saddle, leave, lambda *_: x0, result, direction)
        new = solver.minimize(problem, x)
        curvature = lowest_curvature(curv_problem, new.value)
        saddle = curvature.saddle & (new.steps < solver.max_steps)
        new = replace(new, steps=new.steps + result.steps, aux={"curvature": curvature.lowest})
        saddles = saddles + saddle
        return new, curvature.direction, saddle, saddles, saddle & (saddles <= checks)

    def empty(x):
        result = solver.minimize(problem, x)
        curvature = lowest_curvature(curv_problem, x)
        return replace(result, aux={"curvature": curvature.lowest}), curvature.direction

    blank = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(empty, x0))
    result, _, saddle, saddles, _ = jax.lax.while_loop(
        lambda carry: carry[-1], run, (*blank, jnp.asarray(False), 0, jnp.asarray(True))
    )
    return replace(
        result, converged=result.converged & ~saddle, aux={**result.aux, "saddles": saddles}
    )
