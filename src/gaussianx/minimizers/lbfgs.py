"""Compiled L-BFGS minimizer backed by Optax zoom line search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import optax
from optax._src.linesearch import zoom_linesearch

from .. import dynamics
from ..geometry.tangent import real_chart
from ..solvers import Minimum, SolveResult
from ._base import AbstractMinimizer, ManifoldProblem


def lbfgs(fun, x0, *args, gtol: float, max_steps: int, memory: int = 10) -> Minimum:
    """L-BFGS with a zoom line search for fun(x, *args) on a real PyTree.

    One `lax.while_loop` of Optax updates; each search reuses the value and
    gradient of its accepted point. The loop ends when the largest gradient
    component is at most gtol, after max_steps searches, on a non-finite
    gradient, or when a search fails. A search accepts a step on sufficient
    decrease of the value or, where the values agree to a relative 1e-6, on
    the Hager–Zhang slope test, which resolves a minimum below the rounding
    of fun. It fails when both are lost in rounding; the trial step is then
    discarded. Pure: usable under jit and vmap, where a batch runs until its
    slowest member stops. It does not raise on non-convergence: check
    `converged` and certify the endpoint separately. A small gradient certifies
    local stationarity in this chart (global optimality must be verified
    separately).
    """
    return _lbfgs_impl(
        fun, x0, *args, gtol=gtol, max_steps=max_steps, memory=memory, zoom_steps=53
    )


def lbfgs_screened(
    fun, candidates, *args, n_starts: int, gtol: float, max_steps: int, memory: int = 10
) -> Minimum:
    """Global search for a few parameters: screen `candidates`, then run `lbfgs` from the best.

    `fun` is evaluated on every row of `candidates` (shape `(n, d)`), `lbfgs` runs from
    the `n_starts` rows of lowest value, and the run with the lowest finite value is
    returned; `n_starts` is static, and with `n_starts` equal to the number of candidates
    the screening is skipped. One evaluation per candidate costs far less than one L-BFGS
    run per candidate, whose batch runs until its slowest member stops. Pure: usable
    under jit and vmap. The result is a local minimum; the screening grid decides which basins
    are seen.
    """
    starts = candidates
    if n_starts < candidates.shape[0]:
        values = jax.vmap(lambda x: fun(x, *args))(candidates)
        _, lowest = jax.lax.top_k(-jnp.where(jnp.isfinite(values), values, jnp.inf), n_starts)
        starts = candidates[lowest]
    runs = jax.vmap(
        lambda x0: lbfgs(fun, x0, *args, gtol=gtol, max_steps=max_steps, memory=memory)
    )(starts)
    best = jnp.argmin(jnp.where(jnp.isfinite(runs.value), runs.value, jnp.inf))
    return jax.tree.map(lambda leaf: leaf[best], runs)


def _lbfgs_impl(
    fun,
    x0,
    *args,
    gtol: float,
    max_steps: int,
    memory: int = 10,
    zoom_steps: int = 53,
) -> Minimum:
    directions = optax.lbfgs(memory_size=memory, linesearch=None)
    # A search may halve a unit step down to its rounding: Optax's default of
    # 20 trials gives up where a chart needs steps near 1e-6.
    start_search, advance_search, searching = zoom_linesearch(zoom_steps)
    evaluate = jax.value_and_grad(lambda x: fun(x, *args))

    def trial(search):
        # Optax traces the objective in both phases of the search, bracketing and
        # zooming, which differ only in the trial point. Advancing once with a
        # value that always ends the search locates that point, so the program
        # holds one evaluation, and a batch runs one per trial.
        ended = jnp.full_like(search.value, -jnp.inf), optax.tree.zeros_like(search.grad)
        located = advance_search(
            search, value_and_grad_fn=lambda _: ended, fn_kwargs={}
        )
        found = evaluate(
            optax.tree.add_scale(search.params, located.stepsize, search.updates)
        )
        return advance_search(search, value_and_grad_fn=lambda _: found, fn_kwargs={})

    def running(carry):
        steps, _, _, _, grad, searched = carry
        return searched & (steps < max_steps) & (dynamics.max_abs(grad) > gtol)

    def step(carry):
        steps, x, state, value, grad, _ = carry
        updates, moved = directions.update(grad, state, x)
        search = jax.lax.while_loop(
            searching, trial, start_search(updates, x, value=value, grad=grad)
        )
        searched = search.decrease_error == 0
        accepted = (
            steps + 1,
            optax.tree.add_scale(x, search.stepsize, updates),
            moved,
            search.value,
            search.grad,
            searched,
        )
        return optax.tree.where(
            searched, accepted, (steps, x, state, value, grad, searched)
        )

    steps, x, _, value, grad, _ = jax.lax.while_loop(
        running, step, (0, x0, directions.init(x0), *evaluate(x0), True)
    )
    gradient = dynamics.max_abs(grad)
    return Minimum(x, value, gradient, steps, gradient <= gtol)


@dataclass(frozen=True, slots=True)
class LBFGS(AbstractMinimizer):
    """Compiled Optax L-BFGS with zoom line search and optional diagonal preconditioning.

    Works on unconstrained real or complex PyTrees (transparently charting complex
    leaves through `geometry.tangent.real_chart`) as well as `ManifoldProblem` instances.

    Parameters
    ----------
    gtol : float, optional
        Stopping tolerance on `max |grad|`.
    max_steps : int, optional
        Maximum accepted L-BFGS updates.
    memory : int, optional
        L-BFGS history size.
    zoom_steps : int, optional
        Maximum zoom line-search trials per update (default `53`).
    preconditioner : PyTree, Array, callable, or None, optional
        Optional positive diagonal scaling `d` (or callable `preconditioner(x0) -> d`)
        so L-BFGS optimizes in scaled coordinates `z = d * x`.
    """

    gtol: float = 1.0e-8
    max_steps: int = 500
    memory: int = 10
    zoom_steps: int = 53
    preconditioner: Any = None

    def minimize(self, problem: ManifoldProblem | Any, x0: Any, *args) -> SolveResult:
        if isinstance(problem, ManifoldProblem):
            base_loss = problem.energy_fn
        else:

            def base_loss(x):
                return jnp.real(problem(x, *args))

        has_complex = any(jnp.iscomplexobj(leaf) for leaf in jax.tree.leaves(x0))
        needs_ret = bool(getattr(x0, "needs_retraction", False)) and hasattr(x0, "retract")

        if has_complex:
            z0, restore = real_chart(x0)

            def from_z(z):
                st = restore(z)
                return st.retract() if needs_ret else st

        else:
            z0 = x0

            def from_z(z):
                return z.retract() if needs_ret else z

        precond = self.preconditioner
        if precond is not None:
            d = precond(x0) if callable(precond) else precond
            if has_complex and not isinstance(d, jax.Array):
                d, _ = real_chart(d)
            z_scaled0 = jax.tree.map(lambda scale, z: scale * z, d, z0)

            def loss_fn(z_s):
                z_raw = jax.tree.map(lambda z, scale: z / scale, z_s, d)
                return jnp.real(base_loss(from_z(z_raw)))

            sol = _lbfgs_impl(
                loss_fn,
                z_scaled0,
                gtol=self.gtol,
                max_steps=self.max_steps,
                memory=self.memory,
                zoom_steps=self.zoom_steps,
            )
            z_opt = jax.tree.map(lambda z, scale: z / scale, sol.x, d)
        else:

            def loss_fn(z):
                return jnp.real(base_loss(from_z(z)))

            sol = _lbfgs_impl(
                loss_fn,
                z0,
                gtol=self.gtol,
                max_steps=self.max_steps,
                memory=self.memory,
                zoom_steps=self.zoom_steps,
            )
            z_opt = sol.x

        x_opt = from_z(z_opt)
        return SolveResult(
            value=x_opt,
            objective=sol.value,
            residual=sol.gradient,
            steps=sol.steps,
            converged=sol.converged,
        )


__all__ = ["LBFGS", "lbfgs"]
