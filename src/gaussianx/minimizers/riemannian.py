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
from ..results import SolveResult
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


@eqx.filter_jit
def riemannian_armijo(
    obj_and_grad_fn,
    step_dir_fn,
    retract_fn,
    x0,
    *,
    slope_fn=optax.tree.vdot,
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

    The model supplies $(v,\|v\|)$ for the curve $f(t)=E(R_x(tv))$ and, with
    `slope_fn(v, g)`, the derivative of the energy along $v$ where its gradient
    is $g$. The initial trial satisfies $t\|v\|\leq 1$. With `c1=0` the energy
    only must not increase, and $f'(0)=0$ stands for an unknown slope.

    Close to a minimum rounding hides the decrease $-tf'(0)$. A step is then
    accepted if the energy is the same to rounding and $f'(t)\leq(2c_1-1)f'(0)$,
    which for a parabola is the usual condition on the decrease (W. W. Hager and
    H. Zhang, SIAM J. Optim. **16**, 170 (2005)). $f'(t)$ is `slope_fn(v, g)`
    with the gradient at the end, so $v$ and $g$ refer to a frame that moves
    along the curve, or that changes little on such a short step.

    With `max_backtracks=0` every trial counts towards the budget, including
    rejected trials.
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
        v, size = step_dir_fn(x, g)
        slope = slope_fn(v, g)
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
        noise = 64.0 * jnp.finfo(val.dtype).eps * (1.0 + jnp.abs(val))
        resolved = -t * slope > noise
        info = optx.FunctionInfo.EvalGrad(val, jnp.where((c1 > 0) & resolved, slope, zero))
        finite = jnp.isfinite(f) & _tree_all_finite(dy) & _tree_all_finite(y)
        level = (f <= val + noise) & (slope_fn(v, dy) <= (2.0 * c1 - 1.0) * slope)
        reached = jnp.where(resolved | (slope >= 0), f, jnp.where(level, val, jnp.inf))
        candidate = optx.FunctionInfo.Eval(jnp.where(finite, reached, jnp.inf))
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


def metric_bfgs_direction(inverse_metric, grad: Array, step: Array, change: Array, *, first: float = 0.25) -> Array:
    r"""Quasi-Newton direction $-Hg$ from the inverse metric and the last step.

    `inverse_metric` is a linear, symmetric and positive map from gradients to tangent vectors. $H$ is
    the BFGS update of a multiple of it with a single pair, the last `step` $s$ and the `change` $y$ of
    the gradient along it, so that $Hy = s$. If $s \cdot y$ is not clearly positive, as at the start
    with $s = 0$, the direction is the one of the metric flow times `first`. The vectors refer to
    coordinates that move with the point, such as rotations in a body frame.
    """
    curvature = step @ change
    convex = curvature > 1.0e-8 * jnp.linalg.norm(step) * jnp.linalg.norm(change)
    curvature = jnp.where(convex, curvature, 1.0)
    along = jnp.where(convex, step @ grad / curvature, 0.0)
    lifted, lifted_change = jax.vmap(inverse_metric)(jnp.stack([grad - along * change, change]))
    lifted = lifted * jnp.where(convex, curvature / jnp.where(convex, change @ lifted_change, 1.0), first)
    return -lifted - jnp.where(convex, along - change @ lifted / curvature, 0.0) * step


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
