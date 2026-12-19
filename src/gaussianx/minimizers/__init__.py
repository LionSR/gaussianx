"""Compiled Riemannian, quasi-Newton, and LCGS variational minimizers (Layer 3).

Unified entry point `minimize(problem_or_H, x0, solver=...) -> SolveResult` built on
`ManifoldProblem`, `AbstractMinimizer`, and `SolveResult`, while keeping 100% backward-compatible
functional re-exports (`lbfgs`, `riemannian_bb`, `riemannian_armijo`, `grassmann_rcg`,
`fermion_cayley_bb`, `minimize_gaussian_sum`, `minimize_projected_gaussian_sum`,
`minimize_gaussian_mixture`, `Minimum`, and Layer-0 retraction aliases).
"""

from __future__ import annotations

from typing import Any

from ..gaussian.bosons import symplectic_geodesic_retract as symplectic_boson_retract
from ..gaussian.fermions import (
    cayley_unitary as _cayley_unitary,
    paired_cayley_retract as fermion_paired_cayley_retract,
)
from ..geometry.manifolds import retract_orthonormal
from ..vqs.gaussian_sum import GaussianSum
from ._base import AbstractMinimizer, ManifoldProblem, Minimum, SolveResult
from .lbfgs import LBFGS, lbfgs, lbfgs_screened
from .lcgs import (
    BoutinBauer,
    GreedyFED,
    VarPro,
    _border_hermitian,
    minimize_gaussian_mixture,
    minimize_gaussian_sum,
    minimize_projected_gaussian_sum,
    perturb_sites,
    solve_generalized_eigen,
    spin_flip_pair,
)
from .riemannian import (
    RiemannianArmijo,
    RiemannianBB,
    RiemannianCG,
    fermion_cayley_bb,
    fermion_cayley_bb_jit,
    fermion_gibbs_fixed_point,
    grassmann_rcg,
    project_pure_fermion,
    riemannian_armijo,
    riemannian_bb,
)

_LCGS_SOLVERS = (VarPro, GreedyFED, BoutinBauer)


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
        return RiemannianBB(tol=tol, max_steps=max_steps, **solver_kwargs)
    if not isinstance(solver, str):
        raise TypeError(
            f"Expected solver name or AbstractMinimizer, got {type(solver).__name__}."
        )
    key = solver.lower()
    if key in ("riemannian_bb", "bb"):
        return RiemannianBB(tol=tol, max_steps=max_steps, **solver_kwargs)
    if key in ("riemannian_armijo", "armijo"):
        return RiemannianArmijo(tol=tol, max_steps=max_steps, **solver_kwargs)
    if key in ("rcg", "riemannian_cg"):
        return RiemannianCG(gtol=tol, max_steps=max_steps, **solver_kwargs)
    if key == "lbfgs":
        return LBFGS(gtol=tol, max_steps=max_steps, **solver_kwargs)
    if key == "varpro":
        return VarPro(tol=tol, max_steps=max_steps, **solver_kwargs)
    if key == "greedy_fed":
        return GreedyFED(tol=tol, max_steps=max_steps, **solver_kwargs)
    if key == "boutin_bauer":
        return BoutinBauer(tol=tol, max_steps=max_steps, **solver_kwargs)
    raise ValueError(
        f"Unknown minimizer {solver!r}; expected one of 'riemannian_bb', "
        "'riemannian_armijo', 'rcg', 'lbfgs', 'varpro', 'greedy_fed', 'boutin_bauer'."
    )


def minimize(
    problem_or_H: Any,
    x0: Any,
    solver: str | AbstractMinimizer | None = None,
    *,
    T: float | Any | None = None,
    tol: float = 1.0e-8,
    max_steps: int = 600,
    **solver_kwargs,
) -> SolveResult:
    """Unified variational minimization entry point returning `SolveResult`.

    Parameters
    ----------
    problem_or_H : ManifoldProblem, Hamiltonian, or callable
        Either an explicit `ManifoldProblem`, a Hamiltonian with `.energy(state)`,
        or a real-valued scalar callable `fun(state)`.
    x0 : VariationalState or PyTree
        Initial point on the variational manifold.
    solver : str, AbstractMinimizer, or None, optional
        Minimizer name (`"riemannian_bb"`, `"riemannian_armijo"`, `"rcg"`, `"lbfgs"`,
        `"varpro"`, `"greedy_fed"`, `"boutin_bauer"`) or an `AbstractMinimizer` instance.
        Defaults to `VarPro` for `GaussianSum` and `RiemannianBB` otherwise.
    T : float, Array, or None, optional
        Optional temperature for canonical free-energy minimization $F = E - T S$.
    tol : float, optional
        Optimality tolerance when constructing a solver from its string name.
    max_steps : int, optional
        Maximum iteration budget when constructing a solver from its string name.
    **solver_kwargs
        Additional keyword arguments forwarded to the solver constructor when `solver`
        is given as a string or `None`.
    """
    solver_obj = _resolve_solver(
        solver, x0, tol=tol, max_steps=max_steps, solver_kwargs=solver_kwargs
    )
    if isinstance(solver_obj, _LCGS_SOLVERS):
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
        return solver_obj.minimize_state(problem_or_H, x0)

    if isinstance(problem_or_H, ManifoldProblem):
        problem = problem_or_H
    else:
        problem = ManifoldProblem.from_state(problem_or_H, x0, T=T)
    return solver_obj.minimize(problem, x0)


__all__ = [
    "AbstractMinimizer",
    "BoutinBauer",
    "GreedyFED",
    "LBFGS",
    "ManifoldProblem",
    "Minimum",
    "RiemannianArmijo",
    "RiemannianBB",
    "RiemannianCG",
    "SolveResult",
    "VarPro",
    "_border_hermitian",
    "_cayley_unitary",
    "fermion_cayley_bb",
    "fermion_cayley_bb_jit",
    "fermion_gibbs_fixed_point",
    "fermion_paired_cayley_retract",
    "grassmann_rcg",
    "lbfgs",
    "lbfgs_screened",
    "minimize",
    "minimize_gaussian_mixture",
    "minimize_gaussian_sum",
    "minimize_projected_gaussian_sum",
    "perturb_sites",
    "project_pure_fermion",
    "retract_orthonormal",
    "riemannian_armijo",
    "riemannian_bb",
    "solve_generalized_eigen",
    "spin_flip_pair",
    "symplectic_boson_retract",
]
