"""Compiled variational minimizers for single states and Gaussian sums."""

from __future__ import annotations

from functools import partial, wraps
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from copy import replace
from .._state import needs_complex
from ..geometry.manifolds import retract_orthonormal
from ..results import SolveResult
from ..vqs.gaussian import FermionGaussian
from ..vqs.gaussian_sum import GaussianSum
from ._base import AbstractMinimizer, ManifoldProblem, _tree_all_finite, over_starts
from .flow import ImaginaryTimeFlow
from .lbfgs import LBFGS, LBFGSState, float_floor_tol, lbfgs, lbfgs_screened
from .lcgs import (
    BoutinBauer,
    GaussianSumMinimizer,
    GreedyFED,
    VarPro,
    minimize_gaussian_mixture,
    minimize_gaussian_sum,
    minimize_projected_gaussian_sum,
    perturb_sites,
    rayleigh_ritz_energy,
    solve_generalized_eigen,
    spin_flip_pair,
)
from .riemannian import (
    projector_problem,
    fermion_gibbs_fixed_point,
    metric_bfgs_direction,
    riemannian_armijo,
)
from .stability import lowest_curvature, minimize_past_saddles

_GAUSSIAN_SUM_SOLVERS = {solver.strategy: solver for solver in (VarPro, GreedyFED, BoutinBauer)}


def _resolve_solver(
    solver: str | AbstractMinimizer | None,
    x0: Any,
    *,
    tol: float,
    max_steps: int,
    solver_kwargs: dict[str, Any],
) -> AbstractMinimizer:
    if isinstance(solver, AbstractMinimizer):
        return solver
    if solver is None:
        if isinstance(x0, GaussianSum):
            return VarPro(tol=tol, max_steps=max_steps, **solver_kwargs)
        return LBFGS(gtol=tol, max_steps=max_steps, **solver_kwargs)
    if not isinstance(solver, str):
        raise TypeError(
            f"Expected solver name or AbstractMinimizer, got {type(solver).__name__}."
        )
    key = solver.lower()
    if key == "lbfgs":
        return LBFGS(gtol=tol, max_steps=max_steps, **solver_kwargs)
    if key == "flow":
        return ImaginaryTimeFlow(tol=tol, max_steps=max_steps, **solver_kwargs)
    if key in _GAUSSIAN_SUM_SOLVERS:
        return _GAUSSIAN_SUM_SOLVERS[key](tol=tol, max_steps=max_steps, **solver_kwargs)
    raise ValueError(
        f"Unknown minimizer {solver!r}. Expected one of "
        "'lbfgs', 'flow', 'varpro', 'greedy_fed', 'boutin_bauer'."
    )


def _compiled(fn):
    r"""Compile a solve whose data are the numbers in the Hamiltonian and the temperature `T`.

    `equinox.filter_jit` alone holds Python numbers fixed, so a scan over them would compile again for every value.
    """
    solve = eqx.filter_jit(fn)

    @wraps(fn)
    def call(problem_or_H, *args, T=None, **settings):
        problem_or_H, T = jax.tree.map(
            lambda x: jnp.asarray(x) if isinstance(x, (float, complex)) else x, (problem_or_H, T)
        )
        return solve(problem_or_H, *args, T=T, **settings)

    return call


@_compiled
def minimize(
    problem_or_H: Any,
    x0: Any,
    solver: str | AbstractMinimizer | None = None,
    *,
    T: float | jax.Array | None = None,
    normal_only: bool = False,
    tol: float = 1.0e-8,
    max_steps: int = 600,
    saddle_checks: int = 0,
    **solver_kwargs,
) -> SolveResult:
    r"""Relax a variational state to a minimum of its energy or free energy: the one entry point.

    The numbers in the Hamiltonian and the temperature are data, so a scan over them compiles once.

    Parameters
    ----------
    problem_or_H : ManifoldProblem, Hamiltonian, or callable
        Either an explicit `ManifoldProblem`, a Hamiltonian with `.energy(state)`,
        or a real-valued scalar callable `fun(state)`.
    x0 : VariationalState or PyTree
        Initial point on the variational manifold.
    solver : str, AbstractMinimizer, or None, optional
        Minimizer name (`"lbfgs"`, `"flow"` for `ImaginaryTimeFlow`,
        `"varpro"`, `"greedy_fed"`, `"boutin_bauer"`) or an `AbstractMinimizer` instance.
        Defaults to `VarPro` for `GaussianSum` and `LBFGS` otherwise. A real state first
        becomes complex if the Hamiltonian is complex, and for `ImaginaryTimeFlow` also if
        the frame of the state requires it.
    T : float, Array, or None, optional
        Positive temperature for free-energy minimization $F = E - T S$.
        `BosonGaussian` and `FermionGaussian`, alone or as parts of a composite
        state, first move off the boundary of the mixed states, where the entropy
        has no finite derivative. Their residual tests the Gibbs covariance of the
        current energy field and, for bosons, stationarity of the mean. With
        `T=None` they must be pure.
    normal_only : bool, optional
        For a pure number-conserving `FermionGaussian`, rotate only the
        one-body density. Its rank is fixed and pairing stays zero.
        The residual is the maximum absolute entry of the projected
        gradient on the orbit of the initial projector.
    tol : float, optional
        Optimality tolerance when constructing a solver from its string name.
    max_steps : int, optional
        Maximum iteration budget when constructing a solver from its string name.
    saddle_checks : int, optional
        A descent keeps the symmetries of `x0` and can converge to a saddle point. With a
        positive number, test the curvature at the endpoint with :func:`lowest_curvature` and, at
        a saddle point, continue along the negative direction, at most this many times. A
        remaining saddle point is reported as not converged. `aux` holds the last `curvature` and
        the number of `saddles` met. Each test takes about 100 gradients.
    **solver_kwargs
        Additional keyword arguments forwarded to the solver constructor when `solver`
        is given as a string or `None`.
    """
    if normal_only and (T is not None or not isinstance(x0, FermionGaussian)):
        raise TypeError("normal_only requires a pure number-conserving FermionGaussian.")
    solver_obj = _resolve_solver(
        solver, x0, tol=tol, max_steps=max_steps, solver_kwargs=solver_kwargs
    )
    if isinstance(solver_obj, GaussianSumMinimizer):
        if isinstance(problem_or_H, ManifoldProblem):
            raise TypeError(
                f"{type(solver_obj).__name__} requires a Hamiltonian `H` and `GaussianSum`, "
                "not a generic ManifoldProblem."
            )
        if not isinstance(x0, GaussianSum):
            raise TypeError(
                f"{type(solver_obj).__name__} requires a GaussianSum initial state, "
                f"got {type(x0).__name__}."
            )
        if saddle_checks and not solver_obj.saddle_checks:
            solver_obj = replace(solver_obj, saddle_checks=saddle_checks)
        return solver_obj.minimize_state(problem_or_H, x0)

    if isinstance(problem_or_H, ManifoldProblem):
        problem = problem_or_H
    else:
        if hasattr(x0, "evolution_state") and hasattr(problem_or_H, "energy"):
            # A descent from a real state stays real, which is not general enough for a complex Hamiltonian.
            if needs_complex(problem_or_H) or isinstance(solver_obj, ImaginaryTimeFlow):
                x0 = x0.evolution_state(problem_or_H, real_time=False)
        problem = ManifoldProblem.from_state(problem_or_H, x0, T=T)
    solve = (
        partial(minimize_past_saddles, solver_obj, checks=saddle_checks) if saddle_checks else solver_obj.minimize
    )
    if normal_only:
        if problem.prepare_fn is not None:
            x0 = problem.prepare_fn(x0)
        energy = problem.energy_fn
        problem = projector_problem(lambda C: energy(FermionGaussian.from_density(C)))
        result = solve(problem, x0.density_matrix)
        return replace(result, value=FermionGaussian.from_density(result.value))
    return solve(problem, x0)


@_compiled
def minimize_multistart(
    problem_or_H: Any,
    starts: Any,
    solver: str | AbstractMinimizer | None = None,
    *,
    vectorize: bool | None = None,
    **kwargs,
) -> SolveResult:
    """Run `minimize` from a batch of starting points and return the lowest endpoint.

    A start whose objective or endpoint is not finite is discarded. The lowest remaining
    endpoint is returned even when it exhausted its budget: check `converged`. If every start
    is discarded, the result holds non-finite values and `converged` is false. Usable under
    `jit` and `vmap`.

    Parameters
    ----------
    problem_or_H : ManifoldProblem, Hamiltonian, or callable
        Objective, as for `minimize`.
    starts : PyTree
        Starting points stacked along a leading axis of every leaf.
    solver : str, AbstractMinimizer, or None, optional
        Minimizer, as for `minimize`.
    vectorize : bool or None, optional
        Run all starts together under `jax.vmap`, or one after another in a compiled
        `jax.lax.map`; by default on a GPU only (see `over_starts`).
    **kwargs
        Remaining keyword arguments of `minimize` (`T`, `tol`, `max_steps`, solver options).

    Returns
    -------
    SolveResult
        Result of the winning start. Its `aux` holds the final objective of every start, with
        NaN for discarded ones.
    """
    def solve(x0):
        return minimize(problem_or_H, x0, solver, **kwargs)

    runs = over_starts(solve, starts, vectorize)
    usable = jnp.isfinite(runs.objective) & jax.vmap(_tree_all_finite)(runs.value)
    winner = jnp.argmin(jnp.where(usable, runs.objective, jnp.inf))
    best = jax.tree.map(lambda leaf: leaf[winner], replace(runs, aux=None))
    return replace(
        best,
        converged=best.converged & usable[winner],
        aux=jnp.where(usable, runs.objective, jnp.nan),
    )


__all__ = [
    "AbstractMinimizer",
    "BoutinBauer",
    "GaussianSumMinimizer",
    "GreedyFED",
    "ImaginaryTimeFlow",
    "LBFGS",
    "LBFGSState",
    "ManifoldProblem",
    "SolveResult",
    "VarPro",
    "fermion_gibbs_fixed_point",
    "float_floor_tol",
    "lbfgs",
    "lbfgs_screened",
    "lowest_curvature",
    "metric_bfgs_direction",
    "minimize",
    "minimize_gaussian_mixture",
    "minimize_gaussian_sum",
    "minimize_multistart",
    "minimize_past_saddles",
    "minimize_projected_gaussian_sum",
    "perturb_sites",
    "projector_problem",
    "rayleigh_ritz_energy",
    "retract_orthonormal",
    "riemannian_armijo",
    "solve_generalized_eigen",
    "spin_flip_pair",
]
