"""Cayley coordinates, searches along physical directions and Gibbs iteration."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import optimistix as optx
from jax import Array

from .. import dynamics
from ..gaussian import fermions
from ..geometry.tangent import real_chart
from ..solvers import SolveResult
from ..vqs._base import fermion_field
from ..vqs.gaussian import FermionGaussian
from ._base import ManifoldProblem, _tree_all_finite


def projector_problem(energy) -> ManifoldProblem:
    r"""Minimize a scalar energy on a product of unitary orbits.

    Each trailing square matrix $C$ is transformed by $C\mapsto UCU^\dagger$.
    The input may be a single projector or a stack with a common matrix
    size and different ranks, for example two spin populations. The
    energy couples the blocks, while the Cayley rotations preserve the
    spectrum of each block separately. For a projector the residual is
    the largest absolute entry of the tangent gradient $[C,[C,h]]$.
    """

    def chart(C):
        return lambda v: fermions.normal_cayley_step(C, 0.5 * (v - v.conj().mT), 1.0)

    def norm(C, grad):
        h = 0.5 * (grad.conj() + grad.mT)
        k = C @ h - h @ C
        return dynamics.max_abs(k @ C - C @ k)

    return ManifoldProblem(energy, chart, norm)


def _normal_fermion_problem(energy) -> ManifoldProblem:
    return projector_problem(lambda C: energy(FermionGaussian.from_density(C)))


@eqx.filter_jit
def riemannian_armijo(
    obj_and_grad_fn,
    step_dir_fn,
    retract_fn,
    x0,
    *,
    grad_norm_fn=dynamics.max_abs,
    tol: float = 1.0e-7,
    max_steps: int = 200,
    dt: float = 0.25,
    dt_max: float = 2.0,
    dt_min: float = 1.0e-11,
    dt_grow: float = 1.25,
    dt_shrink: float = 0.5,
    c1: float = 1.0e-4,
    max_backtracks: int = 6,
    adaptive: bool = True,
) -> SolveResult:
    r"""Apply Optimistix backtracking to a prescribed physical descent.

    The model supplies $(v,\|v\|,f'(0))$ for the curve $f(t)=E(R_x(tv))$.
    The initial trial satisfies $t\|v\|\leq 1$. For a constrained step with
    no known slope, `c1=0` asks only for nonincrease. With `max_backtracks=0`
    every trial counts towards the budget, including rejected trials.
    """
    value, grad = obj_and_grad_fn(x0)
    initial = jnp.asarray(dt, value.dtype)
    zero = jnp.zeros_like(value)
    search = optx.BacktrackingArmijo(slope=c1 or 1.0e-4, decrease_factor=dt_shrink)
    state = search.init(zero, optx.FunctionInfo.EvalGrad(value, zero))

    def running(carry):
        _, val, g, h, factor, _, steps, retries = carry
        return (
            (steps < max_steps)
            & (retries <= max_backtracks)
            & (h * factor > dt_min)
            & jnp.isfinite(val)
            & (grad_norm_fn(g) > tol)
        )

    def trial(carry):
        x, val, g, h, factor, search_state, steps, retries = carry
        v, size, slope = step_dir_fn(x, g)
        cap = 1.0 / jnp.maximum(size, 1.0e-12)
        # With one trial per iteration, a rejection reduces the next
        # proposed step. Otherwise the search reduces the capped step.
        t = (
            jnp.minimum(factor * h, cap)
            if max_backtracks == 0
            else factor * jnp.minimum(h, cap)
        )
        y = retract_fn(x, v, t)
        f, dy = obj_and_grad_fn(y)
        # Below the resolution of the energy only require nonincrease.
        resolved = (c1 > 0) & (-t * slope > 1.0e-12 * (1.0 + jnp.abs(val)))
        info = optx.FunctionInfo.EvalGrad(val, jnp.where(resolved, slope, zero))
        finite = jnp.isfinite(f) & _tree_all_finite(dy) & _tree_all_finite(y)
        candidate = optx.FunctionInfo.Eval(jnp.where(finite, f, jnp.inf))
        next_factor, ok, _, next_state = search.step(
            False, zero, t, info, candidate, search_state
        )
        accepted = optax.tree.where(ok, (y, f, dy), (x, val, g))
        next_h = initial
        if adaptive:
            proposed = factor * h if max_backtracks == 0 else h
            next_h = jnp.where(
                t == proposed,
                jnp.minimum(dt_grow * proposed, dt_max),
                proposed if max_backtracks == 0 else t,
            )
        count = ok | (max_backtracks == 0)
        return (
            *accepted,
            jnp.where(ok, next_h, h),
            next_factor,
            next_state,
            steps + count,
            jnp.where(count, 0, retries + 1),
        )

    start = (x0, value, grad, initial, 1.0, state, 0, 0)
    x, value, grad, _, _, _, steps, _ = jax.lax.while_loop(running, trial, start)
    norm = grad_norm_fn(grad)
    return SolveResult(x, norm, steps, (norm <= tol) & jnp.isfinite(value), value)


@jax.jit(static_argnames=("max_steps",))
def fermion_gibbs_fixed_point(
    H: Any,
    beta: float | Array,
    init: FermionGaussian,
    *,
    e_const: float | Array = 0.0,
    mixing: float = 0.5,
    tol: float = 1.0e-10,
    max_steps: int = 400,
) -> SolveResult:
    r"""Solve the self-consistent thermal equation of Kraus and Cirac, Eq. (16).

    For $B(G)=(I+\exp(-\beta h_f(G)))^{-1}$, Optimistix iterates
    $(1-m)G+m B(G)$ with `mixing` $m$. Its step tolerance is $m$ times
    the requested tolerance. The reported residual is $\|B(G)-G\|_\infty$
    at the returned state, also when the step budget is exhausted.
    Optimistix requires `max_steps` to be a static integer under `jax.jit`.
    """
    init = init.evolution_state(H, real_time=False)
    x0, restore = real_chart(init.Gamma_f)
    beta = jnp.asarray(beta, x0.dtype)
    m = jnp.asarray(mixing, x0.dtype)
    grad_E = jax.grad(lambda G: jnp.real(H.energy(FermionGaussian(G))))

    def gibbs(G):
        h_f = fermion_field(FermionGaussian(grad_E(G)))
        target = fermions.thermal_covariance(beta * h_f)
        return 0.5 * (target + target.conj().mT)

    def mapping(x, args):
        return real_chart(gibbs(restore(x)))[0]

    def norm(x):
        # Optimistix initializes its scalar error in the default float dtype.
        return dynamics.max_abs(restore(x)).astype(float)

    solver = optx.FixedPointIteration(rtol=0.0, atol=m * tol, damp=1 - m, norm=norm)
    result = optx.fixed_point(mapping, solver, x0, max_steps=max_steps, throw=False)
    G = restore(result.value)
    residual = dynamics.max_abs(gibbs(G) - G)
    st = FermionGaussian(G)
    energy = jnp.real(H.energy(st)) + e_const
    entropy = st.entropy()
    free_energy = energy - entropy / beta
    return SolveResult(
        st,
        residual,
        result.stats["num_steps"],
        (residual <= tol) & jnp.isfinite(free_energy),
        free_energy,
        aux={"energy": energy, "entropy": entropy},
    )
