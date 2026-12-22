"""Optax L-BFGS in Euclidean coordinates and in local manifold charts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from optax._src.linesearch import zoom_linesearch

from .. import dynamics
from ..geometry.tangent import real_chart
from ._base import over_starts
from ..results import SolveResult
from ._base import AbstractMinimizer, ManifoldProblem, _tree_all_finite


# A unit trial may need halving all the way to machine precision.
_ZOOM_STEPS = 53


def float_floor_tol(energy: float, *, factor: float = 2.0, dtype=jnp.float64) -> float:
    r"""Stationarity tolerance just above the floating-point floor of an objective of size `energy`.

    A step at gradient residual $r$ lowers the objective by about $r^2$, which is resolved only if
    it exceeds $\varepsilon |E|$. No line search therefore reaches a residual much below
    $\sqrt{\varepsilon |E|}$ reliably, and whether a smaller fixed tolerance is met depends on
    the rounding of the machine. Returns $\mathrm{factor} \cdot \sqrt{\varepsilon |E|}$, with
    $\varepsilon$ the machine epsilon of `dtype`; for $|E| = 100$ in float64 that is $3\times 10^{-7}$.
    """
    return factor * float(jnp.sqrt(jnp.finfo(dtype).eps * abs(energy)))


class LBFGSState(NamedTuple):
    """Complete state of a `lbfgs` run, from which it continues exactly as if it had not stopped."""

    steps: Any
    x: Any
    memory: Any  # Optax L-BFGS state: the secant pairs
    value: Any
    grad: Any
    evaluations: Any
    active: Any  # False once a line search has failed


@jax.jit(static_argnums=0, static_argnames=("memory", "keep_state"))
def lbfgs(
    fun, x0, *args, gtol: float, max_steps: int, memory: int = 10, keep_state: bool = False
) -> SolveResult:
    r"""Minimize `fun(x, *args)` on a real PyTree by Optax L-BFGS.

    The zoom line search supplies the value and gradient for the next update.
    If the trials run out, the search keeps its best step of sufficient
    decrease, or leaves the point unchanged if no such step exists. Inspect
    `converged` to distinguish a stationary point from an exhausted budget
    or a failed search. The residual is the largest absolute gradient component.

    With `keep_state=True`, `aux["state"]` holds the `LBFGSState` at the end. Passed
    back as `x0` with a larger `max_steps` (a total over all calls), it continues the
    same iteration bit for bit, curvature memory included, which splits a long solve
    into checkpointed pieces (`experiment.Run.checkpointed`); the result again holds
    its state. `aux["state"].active` is false after a failed line search.
    """

    def loss(x):
        return fun(x, *args)

    if isinstance(x0, LBFGSState):
        return _lbfgs_impl(loss, x0.x, None, gtol, max_steps, memory, _ZOOM_STEPS, resume=x0)
    return _lbfgs_impl(
        loss, x0, jax.value_and_grad(loss)(x0), gtol, max_steps, memory, _ZOOM_STEPS, keep_state=keep_state
    )


def lbfgs_screened(
    fun,
    candidates,
    *args,
    n_starts: int,
    gtol: float,
    max_steps: int,
    memory: int = 10,
    vectorize: bool | None = None,
) -> SolveResult:
    """Global search for a few parameters: screen `candidates`, then run `lbfgs` from the best.

    `fun` is evaluated on every row of `candidates` (shape `(n, d)`), `lbfgs` runs from
    the `n_starts` rows of lowest value, and the run with the lowest finite value is
    returned; `n_starts` is static, and with `n_starts` equal to the number of candidates
    the screening is skipped. One evaluation per candidate costs far less than one L-BFGS
    run per candidate. The runs are vectorized on a GPU only, as in `over_starts`. Pure: usable
    under jit and vmap. The result is a local minimum; the screening grid decides which basins
    are seen.
    """
    starts = candidates
    if n_starts < candidates.shape[0]:
        values = jax.vmap(lambda x: fun(x, *args))(candidates)
        _, lowest = jax.lax.top_k(-jnp.where(jnp.isfinite(values), values, jnp.inf), n_starts)
        starts = candidates[lowest]
    runs = over_starts(
        lambda x0: lbfgs(fun, x0, *args, gtol=gtol, max_steps=max_steps, memory=memory), starts, vectorize
    )
    best = jnp.argmin(jnp.where(jnp.isfinite(runs.objective), runs.objective, jnp.inf))
    return jax.tree.map(lambda leaf: leaf[best], runs)


def _lbfgs_impl(
    loss, x0, initial, gtol, max_steps, memory, zoom_steps, radius=None, *, resume=None, keep_state=False
):
    directions = optax.lbfgs(memory_size=memory, linesearch=None)
    start_search, advance_search, searching = zoom_linesearch(zoom_steps)
    evaluate = jax.value_and_grad(loss)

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
        steps, x, _, _, grad, _, active = carry
        if radius is not None:
            active &= jnp.vdot(x, x) < radius**2
        return active & (steps < max_steps) & (dynamics.max_abs(grad) > gtol)

    def step(carry):
        steps, x, state, value, grad, evaluations, _ = carry
        updates, moved = directions.update(grad, state, x)
        search = jax.lax.while_loop(
            searching, trial, start_search(updates, x, value=value, grad=grad)
        )
        # A search that runs out of trials returns its best step of sufficient
        # decrease, while `decrease_error` still describes the last trial.
        ok = (
            ((search.decrease_error == 0) | (search.safe_stepsize > 0))
            # With an uphill direction even Armijo can admit an increase.
            & ((search.slope_init <= 0) | (search.value <= value))
            & jnp.isfinite(search.value)
            & _tree_all_finite(search.grad)
        )
        accepted = (
            optax.tree.add_scale(x, search.stepsize, updates),
            moved,
            search.value,
            search.grad,
        )
        active = ok
        if radius is not None:
            # A singular chart can give identical values and derivatives
            # even after a successful line search.
            active &= (search.value != value) | jnp.any(search.grad != grad)
        x, state, value, grad = optax.tree.where(ok, accepted, (x, state, value, grad))
        return steps + ok, x, state, value, grad, evaluations + search.count, active

    if resume is None:
        start = (0, x0, directions.init(x0), *initial, 0, jnp.isfinite(initial[0]))
    else:
        start = tuple(resume)
    end = LBFGSState(*jax.lax.while_loop(running, step, start))
    residual = dynamics.max_abs(end.grad)
    aux = {"evaluations": end.evaluations}
    if keep_state or resume is not None:
        aux["state"] = end
    return SolveResult(
        end.x,
        residual,
        end.steps,
        (residual <= gtol) & jnp.isfinite(end.value),
        end.value,
        aux=aux,
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class LBFGS(AbstractMinimizer):
    r"""Optax L-BFGS on successive tangent spaces.

    At a base point $x$, minimize $K \mapsto E(R_x(K))$ in real coordinates,
    splitting complex leaves into real and imaginary parts. After a displacement
    of norm at least `radius`, or when a local solve stops, move the origin to
    the accepted point and discard the secant pairs in the old coordinates.
    The budget counts accepted steps across all charts. Convergence is tested
    with the original manifold gradient at the returned point.

    Parameters
    ----------
    gtol : float
        Tolerance for the physical stationarity residual.
    max_steps : int
        Maximum number of accepted steps.
    memory : int
        Number of secant pairs retained by Optax.
    zoom_steps : int
        Maximum number of trials in one line search.
    preconditioner : PyTree or callable, optional
        A positive diagonal $d$ scales the displacement to $K/d$. A callable
        evaluated once per base point may return such a diagonal or a linear
        map $L$ on displacements. In the latter case the inverse Hessian
        approximation at the origin is proportional to $L L^*$.
    radius : float
        Norm in the scaled coordinates at which to change charts.
    """

    gtol: float = 1.0e-8
    max_steps: int = 500
    memory: int = field(default=10, metadata={"static": True})
    zoom_steps: int = field(default=_ZOOM_STEPS, metadata={"static": True})
    preconditioner: Any = None
    radius: float = 2.0

    @eqx.filter_jit
    def minimize(self, problem: ManifoldProblem | Any, x0: Any, *args) -> SolveResult:
        r"""Minimize the objective and certify the physical residual at the endpoint.

        `result.aux["evaluations"]` counts joint objective and gradient calls,
        including the initial point and the end of each chart.
        """
        if not isinstance(problem, ManifoldProblem):
            fun = problem
            problem = ManifoldProblem.from_state(lambda x: fun(x, *args), x0)

        if problem.prepare_fn is not None:
            x0 = problem.prepare_fn(x0)
        zero, restore = real_chart(jax.tree.map(jnp.zeros_like, x0))

        def evaluate(x):
            value, grad = jax.value_and_grad(problem.energy_fn)(x)
            return value, grad, problem.grad_norm_fn(x, grad)

        def running(carry):
            _, value, _, residual, steps, _, active = carry
            return (
                active
                & (steps < self.max_steps)
                & (residual > self.gtol)
                & jnp.isfinite(value)
                & jnp.isfinite(residual)
            )

        def solve_chart(carry):
            base, value, grad, _, steps, evaluations, _ = carry
            retract = problem.chart_fn(base)
            scale = self.preconditioner
            if callable(scale):
                scale = scale(base)

            def point(z):
                v = restore(z)
                if callable(scale):
                    v = scale(v)
                elif scale is not None:
                    v = jax.tree.map(jnp.divide, v, scale)
                return retract(v)

            def loss(z):
                return problem.energy_fn(point(z))

            # Pull back the already evaluated ambient gradient to the new origin.
            _, pullback = jax.vjp(point, zero)
            (g0,) = pullback(grad)
            # A small derivative in scaled coordinates need not imply stationarity.
            # Require progress from the origin even if g0 is already below gtol.
            inner_tol = 0.1 * jnp.minimum(self.gtol, dynamics.max_abs(g0))
            sol = _lbfgs_impl(
                loss,
                zero,
                (value, g0),
                inner_tol,
                self.max_steps - steps,
                self.memory,
                self.zoom_steps,
                self.radius,
            )
            moved = sol.steps > 0
            x = optax.tree.where(moved, point(sol.value), base)
            new_value, new_grad, residual = evaluate(x)
            # Identical energies can still give a better residual at roundoff.
            # Keep the accepted endpoint, but only restart after a decrease.
            active = moved & (new_value < value)
            return x, new_value, new_grad, residual, steps + sol.steps, evaluations + sol.aux["evaluations"] + 1, active

        start = (x0, *evaluate(x0), 0, 1, True)
        x, value, _, residual, steps, evaluations, _ = jax.lax.while_loop(
            running, solve_chart, start
        )
        return SolveResult(
            x,
            residual,
            steps,
            (residual <= self.gtol) & jnp.isfinite(value),
            value,
            aux={"evaluations": evaluations},
        )


__all__ = [
    "LBFGS",
    "LBFGSState",
    "float_floor_tol",
    "lbfgs",
    "lbfgs_screened",
]
