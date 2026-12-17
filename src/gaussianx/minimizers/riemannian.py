"""Compiled pure-JAX Riemannian minimizers: Barzilai–Borwein, Armijo, and Polak–Ribière+ CG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .. import dynamics
from ..gaussian import fermions
from ..geometry.manifolds import GrassmannManifold
from ..vqs._base import fermion_field
from ..vqs.gaussian import FermionGaussian
from ._base import (
    AbstractMinimizer,
    ManifoldProblem,
    Minimum,
    SolveResult,
    _armijo_backtrack,
    _frob_inner,
    _tree_all_finite,
    _tree_where,
)


def project_pure_fermion(state: FermionGaussian) -> FermionGaussian:
    r"""Re-project a nearly pure `FermionGaussian` onto the exact projector manifold $\Gamma_f^2 = \Gamma_f$."""
    return FermionGaussian(fermions.project_pure(state.Gamma_f))


def _riemannian_bb_core(
    energy_fn,
    eval_fn,
    retract_fn,
    x0,
    *,
    returns_value: bool,
    tol: float,
    max_steps: int,
    alpha0: float,
    alpha_min: float,
    alpha_max: float,
    history: int,
    inner_fn,
    fallback: bool,
    grad_norm_fn=None,
) -> Minimum:
    r"""Shared pure-JAX BB1/BB2 + (non-)monotone Armijo backtracking `lax.while_loop` core."""
    if history < 1:
        raise ValueError(f"history must be >= 1, got {history}.")

    if returns_value:
        E0_raw, v0, slope0_raw = eval_fn(x0)
        E0_raw = jnp.asarray(E0_raw)
    else:
        E0_raw = jnp.asarray(energy_fn(x0))
        v0, slope0_raw = eval_fn(x0)
    rdtype = E0_raw.real.dtype
    E0 = jnp.asarray(jnp.real(E0_raw), dtype=rdtype)
    slope0 = jnp.asarray(jnp.real(slope0_raw), dtype=rdtype)
    gn_fn = dynamics.max_abs if grad_norm_fn is None else grad_norm_fn

    tol_arr = jnp.asarray(tol, dtype=rdtype)
    max_steps_arr = jnp.asarray(max_steps, dtype=jnp.int32)
    alpha0_arr = jnp.asarray(alpha0, dtype=rdtype)
    alpha_min_arr = jnp.asarray(alpha_min, dtype=rdtype)
    alpha_max_arr = jnp.asarray(alpha_max, dtype=rdtype)
    zero_r = jnp.asarray(0.0, dtype=rdtype)
    one_r = jnp.asarray(1.0, dtype=rdtype)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    c1 = jnp.asarray(1.0e-4, dtype=rdtype)
    max_ls_tries = 25 if fallback else 24
    total_tries = max_ls_tries + (12 if fallback else 0)

    if inner_fn is None:

        def _inner(x, a, b) -> Array:
            del x
            return jnp.asarray(_frob_inner(a, b), dtype=rdtype)

    else:

        def _inner(x, a, b) -> Array:
            return jnp.asarray(jnp.real(inner_fn(x, a, b)), dtype=rdtype)

    e_hist0 = jnp.full((history,), E0, dtype=rdtype)

    def outer_cond(carry):
        _, _, v, _, _, _, _, _, _, step, active = carry
        res = jnp.asarray(gn_fn(v), dtype=rdtype)
        return active & (step < max_steps_arr) & (res > tol_arr) & jnp.isfinite(res)

    def outer_body(carry):
        x, E, v, slope, prev_x, prev_v, has_prev, e_hist, alpha, step, _ = carry

        # Alternating BB1 / BB2 step estimate from s = x - prev_x, y = prev_v - v
        s = jax.tree.map(lambda a, b: a - b, x, prev_x)
        y = jax.tree.map(lambda a, b: a - b, prev_v, v)
        sy = _inner(x, s, y)
        ss = _inner(x, s, s)
        yy = _inner(x, y, y)
        pos_sy = sy > jnp.asarray(1.0e-18, dtype=rdtype)
        safe_sy = jnp.where(pos_sy, sy, one_r)
        bb1 = ss / safe_sy
        bb2 = sy / jnp.maximum(yy, jnp.asarray(1.0e-30, dtype=rdtype))
        bb_raw = jnp.where((step % 2) == 1, bb1, bb2)
        bb_clipped = jnp.clip(bb_raw, alpha_min_arr, alpha_max_arr)
        alpha_grow = jnp.minimum(
            alpha * jnp.asarray(1.25, dtype=rdtype),
            jnp.minimum(jnp.asarray(2.0, dtype=rdtype), alpha_max_arr),
        )
        alpha_bb = jnp.where(pos_sy, bb_clipped, alpha_grow)
        alpha_try = jnp.where(has_prev, alpha_bb, alpha)

        # GLL non-monotone (or monotone when history == 1) reference energy and slope
        ref_E = E if history == 1 else jnp.max(e_hist)
        v_norm_sq = _inner(x, v, v)
        slope_v = jnp.where(slope < zero_r, slope, -v_norm_sq)

        # Single-graph energy-only Armijo backtracking (plus optional small-step fallback)
        def _bb_next_step(a_cur, tries):
            if fallback:
                step_fb = jnp.where(
                    tries == max_ls_tries,
                    jnp.asarray(1.0e-4, dtype=rdtype),
                    a_cur
                    * jnp.where(
                        tries > max_ls_tries,
                        jnp.asarray(0.5, dtype=rdtype),
                        jnp.asarray(0.45, dtype=rdtype),
                    ),
                )
                return jnp.where(tries == zero_i, alpha_try, step_fb)
            return jnp.where(tries == zero_i, alpha_try, a_cur * jnp.asarray(0.45, dtype=rdtype))

        def _bb_accept(a_eval, En, tries):
            armijo_ok = (En <= ref_E + c1 * a_eval * slope_v) | (En < E)
            if fallback:
                return jnp.isfinite(En) & jnp.where(tries >= max_ls_tries, En < E, armijo_ok)
            return jnp.isfinite(En) & armijo_ok

        a_acc, xn, En, ok_ls, tries_used = _armijo_backtrack(
            (alpha_try, x, E, jnp.asarray(False), zero_i),
            lambda a_eval: retract_fn(x, v, a_eval),
            lambda x_try: jnp.asarray(jnp.real(energy_fn(x_try)), dtype=rdtype),
            _bb_accept,
            _bb_next_step,
            total_tries,
        )
        ok_main = (ok_ls & (tries_used <= max_ls_tries)) if fallback else ok_ls

        # Evaluate tangent once on a finite candidate; guard commit on finite tangent
        x_eval = _tree_where(ok_ls, xn, x)
        if returns_value:
            En_vg, vn, sn_raw = eval_fn(x_eval)
            En_use = jnp.where(ok_ls, jnp.asarray(jnp.real(En_vg), dtype=rdtype), E)
        else:
            vn, sn_raw = eval_fn(x_eval)
            En_use = En
        sn = jnp.asarray(jnp.real(sn_raw), dtype=rdtype)
        ok_all = ok_ls & _tree_all_finite(vn) & jnp.isfinite(sn) & jnp.isfinite(En_use)

        e_hist_cand = (
            En_use[None]
            if history == 1
            else jnp.concatenate([e_hist[1:], En_use[None]])
        )
        alpha_next_cand = jnp.where(
            ok_main,
            jnp.minimum(a_acc * jnp.asarray(1.25, dtype=rdtype), alpha_max_arr),
            alpha_try,
        )
        return (
            _tree_where(ok_all, x_eval, x),
            jnp.where(ok_all, En_use, E),
            _tree_where(ok_all, vn, v),
            jnp.where(ok_all, sn, slope),
            _tree_where(ok_all, x, prev_x),
            _tree_where(ok_all, v, prev_v),
            jnp.where(ok_all, jnp.asarray(True), has_prev),
            jnp.where(ok_all, e_hist_cand, e_hist),
            jnp.where(ok_all, alpha_next_cand, alpha),
            jnp.where(ok_all, step + one_i, step),
            ok_all,
        )

    init_carry = (
        x0,
        E0,
        v0,
        slope0,
        x0,
        v0,
        jnp.asarray(False),
        e_hist0,
        alpha0_arr,
        zero_i,
        jnp.asarray(True),
    )
    x_out, E_out, v_out, _, _, _, _, _, _, step_out, _ = jax.lax.while_loop(
        outer_cond, outer_body, init_carry
    )
    res = jnp.asarray(gn_fn(v_out), dtype=rdtype)
    return Minimum(
        x=x_out,
        value=E_out,
        gradient=res,
        steps=step_out,
        converged=res <= tol_arr,
    )


@dataclass(frozen=True, slots=True)
class RiemannianBB(AbstractMinimizer):
    """Non-monotone (or monotone with `history=1`) Riemannian Barzilai–Borwein minimizer."""

    tol: float = 1.0e-8
    max_steps: int = 600
    alpha0: float = 0.25
    alpha_min: float = 1.0e-5
    alpha_max: float = 8.0
    history: int = 6
    fallback: bool = True

    def minimize(self, problem: ManifoldProblem, x0: Any) -> SolveResult:
        sol = _riemannian_bb_core(
            problem.energy_fn,
            problem.value_and_descent_fn,
            problem.retract_step_fn,
            x0,
            returns_value=True,
            tol=self.tol,
            max_steps=self.max_steps,
            alpha0=self.alpha0,
            alpha_min=self.alpha_min,
            alpha_max=self.alpha_max,
            history=self.history,
            inner_fn=problem.inner_fn,
            fallback=self.fallback,
            grad_norm_fn=problem.grad_norm_fn,
        )
        return sol.to_result()


def riemannian_bb(
    energy_fn,
    tangent_and_slope_fn,
    retract_fn,
    x0,
    *,
    tol: float = 1.0e-8,
    max_steps: int = 600,
    alpha0: float = 0.25,
    alpha_min: float = 1.0e-5,
    alpha_max: float = 8.0,
    history: int = 6,
    inner_fn=None,
) -> Minimum:
    r"""Generic non-monotone Riemannian Barzilai–Borwein descent over an arbitrary manifold PyTree.

    Pure `jax.lax.while_loop` implementation composable with `jax.jit` and `jax.vmap`.
    Uses alternating BB1/BB2 step sizes with Grippo–Lampariello–Lucidi (GLL) non-monotone
    Armijo backtracking guarded by `jnp.isfinite(E_try)`.
    """
    inner3 = None if inner_fn is None else (lambda _x, a, b: inner_fn(a, b))
    return _riemannian_bb_core(
        energy_fn,
        tangent_and_slope_fn,
        retract_fn,
        x0,
        returns_value=False,
        tol=tol,
        max_steps=max_steps,
        alpha0=alpha0,
        alpha_min=alpha_min,
        alpha_max=alpha_max,
        history=history,
        inner_fn=inner3,
        fallback=True,
    )


def fermion_cayley_bb(
    H,
    init: FermionGaussian,
    *,
    normal_only: bool = False,
    tol: float = 1.0e-8,
    max_steps: int = 800,
    alpha0: float = 0.25,
    history: int = 8,
    alpha_max: float = 12.0,
) -> Minimum:
    r"""Riemannian Barzilai–Borwein descent along connected Cayley geodesics on `FermionGaussian`.

    Delegates its alternating BB1/BB2 + GLL non-monotone Armijo `jax.lax.while_loop`
    to `riemannian_bb`. Usable eagerly, under `jax.jit` (or `fermion_cayley_bb_jit`),
    and under `jax.vmap` over batched Hamiltonians and initial states.
    """
    is_real = (
        not jnp.iscomplexobj(init.Gamma_f)
        and not getattr(H, "complex_frame", False)
        and not any(jnp.iscomplexobj(leaf) for leaf in jax.tree.leaves(H))
    )
    if normal_only:
        C0 = init.density_matrix
        X0 = C0 if is_real or jnp.iscomplexobj(C0) else C0.astype(jnp.result_type(C0, 1j))
        xdtype = X0.dtype

        def _energy_fn(C_mat: Array) -> Array:
            return H.energy(FermionGaussian.from_density(C_mat))

        def _tangent_and_slope(C_mat: Array) -> tuple[Array, Array]:
            grad_mat = jax.grad(_energy_fn)(C_mat)
            g = grad_mat.conj()
            g = 0.5 * (g + g.conj().mT)
            h = -g
            K = h @ C_mat - C_mat @ h
            K = 0.5 * (K - K.conj().mT)
            V = K @ C_mat - C_mat @ K
            slope = jnp.real(jnp.sum(grad_mat * V))
            return V.astype(xdtype), slope

        def _retract(C_mat: Array, V: Array, step: Array) -> Array:
            K = V @ C_mat - C_mat @ V
            K = 0.5 * (K - K.conj().mT)
            return fermions.normal_cayley_step(C_mat, K, step)

    else:
        G0 = init.Gamma_f
        X0 = G0 if is_real or jnp.iscomplexobj(G0) else G0.astype(jnp.result_type(G0, 1j))
        xdtype = X0.dtype

        def _energy_fn(G: Array) -> Array:
            return H.energy(FermionGaussian(G))

        def _tangent_and_slope(G: Array) -> tuple[Array, Array]:
            g = jax.grad(_energy_fn)(G)
            h_f = fermion_field(FermionGaussian(g))
            V = fermions.imaginary_time_rhs(G, h_f)
            slope = jnp.real(jnp.sum(g * V))
            return V.astype(xdtype), slope

        def _retract(G: Array, V: Array, step: Array) -> Array:
            return fermions.paired_cayley_retract(G, V, step)

    sol = riemannian_bb(
        _energy_fn,
        _tangent_and_slope,
        _retract,
        X0,
        tol=tol,
        max_steps=max_steps,
        alpha0=alpha0,
        alpha_min=1.0e-5,
        alpha_max=alpha_max,
        history=history,
    )
    state_out = (
        FermionGaussian.from_density(sol.x) if normal_only else FermionGaussian(sol.x)
    )
    return sol._replace(x=state_out)


@jax.jit(static_argnames=("normal_only", "history"))
def fermion_cayley_bb_jit(
    H,
    init: FermionGaussian,
    *,
    normal_only: bool = False,
    tol: float = 1.0e-8,
    max_steps: int = 800,
    alpha0: float = 0.25,
    history: int = 8,
    alpha_max: float = 12.0,
) -> Minimum:
    """Compiled `fermion_cayley_bb` entry point sharing one XLA executable cache across models."""
    return fermion_cayley_bb(
        H,
        init,
        normal_only=normal_only,
        tol=tol,
        max_steps=max_steps,
        alpha0=alpha0,
        history=history,
        alpha_max=alpha_max,
    )


def riemannian_armijo(
    obj_and_grad_fn,
    step_dir_fn,
    retract_fn,
    x0,
    *,
    eval_obj_fn=None,
    grad_norm_fn=None,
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
) -> Minimum:
    r"""Monotone adaptive-step Riemannian Armijo backtracking minimizer with tangent-step cap.

    Pure `jax.lax.while_loop` implementation composable with `jax.jit` and `jax.vmap`.
    """
    obj0, grads0 = obj_and_grad_fn(x0)
    rdtype = jnp.asarray(obj0).real.dtype
    gn_fn = dynamics.max_abs if grad_norm_fn is None else grad_norm_fn
    gn0 = jnp.asarray(gn_fn(grads0), dtype=rdtype)

    tol_arr = jnp.asarray(tol, dtype=rdtype)
    dt_init = jnp.asarray(dt, dtype=rdtype)
    dt_max_arr = jnp.asarray(dt_max, dtype=rdtype)
    dt_min_arr = jnp.asarray(dt_min, dtype=rdtype)
    grow_arr = jnp.asarray(dt_grow, dtype=rdtype)
    shrink_arr = jnp.asarray(dt_shrink, dtype=rdtype)
    c1_arr = jnp.asarray(c1, dtype=rdtype)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)

    def cond(carry):
        _, _, _, gn, cur_dt, it, alive = carry
        return alive & (it < max_steps) & (gn > tol_arr) & (cur_dt > dt_min_arr)

    def accept_test(obj, obj_try, dt_try, slope):
        if c1 > 0.0:
            armijo = jnp.where(
                -dt_try * slope > 1.0e-12 * (1.0 + jnp.abs(obj)),
                obj_try <= obj + c1_arr * dt_try * slope,
                obj_try <= obj,
            )
        else:
            armijo = obj_try <= obj
        return jnp.isfinite(obj_try) & armijo

    if max_backtracks == 0:

        def body(carry):
            x, obj, grads, gn, cur_dt, it, _ = carry
            tangent, max_dir, slope = step_dir_fn(x, grads)
            dt_cap = jnp.where(max_dir > 1.0e-12, 1.0 / max_dir, cur_dt)
            dt_eff = jnp.minimum(cur_dt, dt_cap)
            x_try = retract_fn(x, tangent, dt_eff)
            obj_try, grads_try = obj_and_grad_fn(x_try)
            gn_try = jnp.asarray(gn_fn(grads_try), dtype=rdtype)
            ok = accept_test(obj, obj_try, dt_eff, slope)
            x_next = _tree_where(ok, x_try, x)
            obj_next = jnp.where(ok, obj_try, obj)
            grads_next = _tree_where(ok, grads_try, grads)
            gn_next = jnp.where(ok, gn_try, gn)
            if adaptive:
                uncapped = dt_eff >= cur_dt - 1.0e-15
                dt_grown = jnp.where(uncapped, jnp.minimum(cur_dt * grow_arr, dt_max_arr), cur_dt)
                next_dt = jnp.where(ok, dt_grown, cur_dt * shrink_arr)
            else:
                next_dt = jnp.where(ok, dt_init, cur_dt * shrink_arr)
            return (x_next, obj_next, grads_next, gn_next, next_dt, it + one_i, jnp.asarray(True))

    else:
        obj_only = (lambda x: obj_and_grad_fn(x)[0]) if eval_obj_fn is None else eval_obj_fn

        def body(carry):
            x, obj, grads, gn, cur_dt, it, _ = carry
            tangent, max_dir, slope = step_dir_fn(x, grads)
            dt_cap = jnp.where(max_dir > 1.0e-12, 1.0 / max_dir, cur_dt)
            dt_start = jnp.minimum(cur_dt, dt_cap)

            tr0 = retract_fn(x, tangent, dt_start)
            obj_tr0 = obj_only(tr0)
            ok0 = accept_test(obj, obj_tr0, dt_start, slope)

            dt_acc, tr_fin, _, ok_fin, bt_cnt = _armijo_backtrack(
                (dt_start, tr0, obj_tr0, ok0, zero_i),
                lambda dt_next: retract_fn(x, tangent, dt_next),
                obj_only,
                lambda dt_next, obj_tr, _: accept_test(obj, obj_tr, dt_next, slope),
                lambda dt_try, _: shrink_arr * dt_try,
                max_backtracks,
            )

            x_cand = _tree_where(ok_fin, tr_fin, x)
            obj_new, grads_new = obj_and_grad_fn(x_cand)
            gn_new = jnp.asarray(gn_fn(grads_new), dtype=rdtype)

            if adaptive:
                uncapped = dt_start >= cur_dt - 1.0e-15
                dt_grown = jnp.where(
                    (bt_cnt == 0) & uncapped,
                    jnp.minimum(cur_dt * grow_arr, dt_max_arr),
                    dt_acc,
                )
                next_dt = jnp.where(ok_fin, dt_grown, 0.25 * dt_acc)
            else:
                next_dt = jnp.where(ok_fin, dt_init, shrink_arr * dt_acc)

            return (
                _tree_where(ok_fin, x_cand, x),
                jnp.where(ok_fin, obj_new, obj),
                _tree_where(ok_fin, grads_new, grads),
                jnp.where(ok_fin, gn_new, gn),
                next_dt,
                it + one_i,
                ok_fin,
            )

    init_carry = (x0, obj0, grads0, gn0, dt_init, zero_i, jnp.asarray(True))
    x_fin, obj_fin, _, gn_fin, _, it_fin, _ = jax.lax.while_loop(cond, body, init_carry)
    return Minimum(
        x=x_fin,
        value=obj_fin,
        gradient=gn_fin,
        steps=it_fin,
        converged=gn_fin <= tol_arr,
    )


@dataclass(frozen=True, slots=True)
class RiemannianArmijo(AbstractMinimizer):
    """Monotone adaptive-step Riemannian Armijo backtracking minimizer over `ManifoldProblem`."""

    tol: float = 1.0e-7
    max_steps: int = 200
    dt: float = 0.25
    dt_max: float = 2.0
    dt_min: float = 1.0e-11
    dt_grow: float = 1.25
    dt_shrink: float = 0.5
    c1: float = 1.0e-4
    max_backtracks: int = 6
    adaptive: bool = True

    def minimize(self, problem: ManifoldProblem, x0: Any) -> SolveResult:
        def obj_and_grad_fn(x):
            val, v, slope = problem.value_and_descent_fn(x)
            return jnp.real(val), (v, jnp.real(slope))

        def step_dir_fn(x, grads):
            del x
            v, slope = grads
            max_dir = dynamics.max_abs(v)
            return v, max_dir, slope

        def grad_norm_fn(grads):
            return problem.grad_norm_fn(grads[0])

        sol = riemannian_armijo(
            obj_and_grad_fn,
            step_dir_fn,
            problem.retract_step_fn,
            x0,
            eval_obj_fn=lambda x: jnp.real(problem.energy_fn(x)),
            grad_norm_fn=grad_norm_fn,
            tol=self.tol,
            max_steps=self.max_steps,
            dt=self.dt,
            dt_max=self.dt_max,
            dt_min=self.dt_min,
            dt_grow=self.dt_grow,
            dt_shrink=self.dt_shrink,
            c1=self.c1,
            max_backtracks=self.max_backtracks,
            adaptive=self.adaptive,
        )
        return sol.to_result()


@dataclass(frozen=True, slots=True)
class RiemannianCG(AbstractMinimizer):
    r"""Riemannian Polak–Ribière+ conjugate gradient over an arbitrary `ManifoldProblem`.

    Pure `jax.lax.while_loop` implementation composable with `jax.jit` and `jax.vmap`,
    supporting vector transport, optional Riemannian preconditioning, asymptotic
    quadratic-basin secant refinement, and curvature-adapted trial steps.
    """

    gtol: float = 1.0e-10
    max_steps: int = 400
    alpha0: float = 1.0
    alpha_max: float = 10.0
    restart_every: int = 25
    preconditioner: Any = None

    def minimize(self, problem: ManifoldProblem, x0: Any) -> SolveResult:
        x_leaves = jax.tree.leaves(x0)
        if not x_leaves:
            raise ValueError("x0 must contain at least one array leaf.")
        rdtype = jnp.result_type(*(leaf.real.dtype for leaf in x_leaves))
        tol_arr = jnp.asarray(self.gtol, dtype=rdtype)
        max_steps_arr = jnp.asarray(self.max_steps, dtype=jnp.int32)
        alpha0_arr = jnp.asarray(self.alpha0, dtype=rdtype)
        alpha_max_arr = jnp.asarray(self.alpha_max, dtype=rdtype)
        zero_r = jnp.asarray(0.0, dtype=rdtype)
        one_r = jnp.asarray(1.0, dtype=rdtype)
        zero_i = jnp.asarray(0, dtype=jnp.int32)
        one_i = jnp.asarray(1, dtype=jnp.int32)
        restart_i = jnp.asarray(self.restart_every, dtype=jnp.int32)

        def _inner(x, A, B) -> Array:
            if problem.inner_fn is None:
                return jnp.asarray(_frob_inner(A, B), dtype=rdtype)
            return jnp.asarray(jnp.real(problem.inner_fn(x, A, B)), dtype=rdtype)

        def _transport(x_from, x_to, T):
            if problem.transport_fn is None:
                return T
            return problem.transport_fn(x_from, x_to, T)

        def _loss(x) -> Array:
            return jnp.asarray(jnp.real(problem.energy_fn(x)), dtype=rdtype)

        def _eval(x):
            E, v_desc, _ = problem.value_and_descent_fn(x)
            G_R = jax.tree.map(lambda a: -a, v_desc)
            return jnp.asarray(jnp.real(E), dtype=rdtype), G_R

        def _apply_precond(x, G_R):
            if self.preconditioner is None:
                return G_R
            if callable(self.preconditioner):
                raw = self.preconditioner(x, G_R)
            else:

                def _scale_leaf(x_l: Array, p_l, g_l: Array) -> Array:
                    P = jnp.asarray(p_l)
                    if P.ndim == x_l.ndim - 1:
                        P = P[..., :, None]
                    return P * g_l

                raw = jax.tree.map(_scale_leaf, x, self.preconditioner, G_R)
            PG = _transport(x, x, raw)
            return _tree_where(_inner(x, G_R, PG) > zero_r, PG, G_R)

        E0, G0 = _eval(x0)
        PG0 = _apply_precond(x0, G0)

        def outer_cond(carry):
            _, _, G_R, _, _, _, _, _, _, step, active = carry
            res = jnp.asarray(problem.grad_norm_fn(G_R), dtype=rdtype)
            return active & (step < max_steps_arr) & (res > tol_arr) & jnp.isfinite(res)

        def outer_body(carry):
            x, E, G_R, PG, x_prev, G_prev, PG_prev, D_prev, alpha, step, _ = carry

            G_prev_tr = _transport(x_prev, x, G_prev)
            G_diff = jax.tree.map(lambda a, b: a - b, G_R, G_prev_tr)
            num = _inner(x, PG, G_diff)
            den = _inner(x_prev, PG_prev, G_prev)
            pos_den = den > jnp.asarray(1.0e-30, dtype=rdtype)
            safe_den = jnp.where(pos_den, den, one_r)
            use_cg = (step > zero_i) & ((step % restart_i) != zero_i) & pos_den
            beta = jnp.where(use_cg, jnp.maximum(zero_r, num / safe_den), zero_r)

            D_tr = _transport(x_prev, x, D_prev)
            neg_PG = jax.tree.map(lambda p: -p, PG)
            D = jax.tree.map(lambda npg, dt: npg + beta * dt, neg_PG, D_tr)
            g0 = _inner(x, G_R, D)
            neg_pg_g = -_inner(x, G_R, PG)
            is_descent = g0 < zero_r
            D = _tree_where(is_descent, D, neg_PG)
            g0 = jnp.where(is_descent, g0, neg_pg_g)

            # Trial 0 evaluation (value + Riemannian gradient, reused when accepted)
            a1 = alpha
            x1 = problem.retract_step_fn(x, D, a1)
            E1, G1 = _eval(x1)
            ok1 = (
                jnp.isfinite(E1)
                & _tree_all_finite(G1)
                & (E1 <= E + jnp.asarray(1.0e-4, dtype=rdtype) * a1 * g0)
            )

            # Asymptotic quadratic-basin secant step when E1 - E hits float64 roundoff
            asymp = jnp.abs(g0) <= jnp.asarray(1.0e-11, dtype=rdtype) * (
                one_r + jnp.abs(E)
            )
            use_secant = asymp & (~ok1)
            g1 = _inner(x1, G1, _transport(x, x1, D))
            dg1 = g1 - g0
            pos_dg1 = dg1 > jnp.asarray(1.0e-30, dtype=rdtype)
            safe_dg1 = jnp.where(pos_dg1, dg1, one_r)
            sec_ratio = jnp.where(
                pos_dg1,
                jnp.clip(
                    -g0 / safe_dg1,
                    jnp.asarray(0.05, dtype=rdtype),
                    jnp.asarray(2.0, dtype=rdtype),
                ),
                jnp.asarray(0.5, dtype=rdtype),
            )
            a_sec = jnp.clip(
                a1 * sec_ratio, jnp.asarray(1.0e-12, dtype=rdtype), alpha_max_arr
            )

            # Scalar-only Armijo backtracking (skipped whenever ok1 or use_secant)
            a_bt, x_bt, E_bt, ok_bt, _ = _armijo_backtrack(
                (a1, x1, E1, ok1, zero_i),
                lambda a_next: problem.retract_step_fn(x, D, a_next),
                _loss,
                lambda a_next, E_try, _: jnp.isfinite(E_try)
                & (E_try <= E + jnp.asarray(1.0e-4, dtype=rdtype) * a_next * g0),
                lambda a_cur, _: a_cur * jnp.asarray(0.5, dtype=rdtype),
                24,
                skip=use_secant,
            )

            # Evaluate (E, G_R) once at the final accepted point if not trial 0
            need_eval = (~ok1) & (use_secant | ok_bt)
            a_sel = jnp.where(use_secant, a_sec, a_bt)

            def re_cond(st):
                return st[3]

            def re_body(st):
                x_in, _, _, _ = st
                x_eval = _tree_where(
                    use_secant, problem.retract_step_fn(x, D, a_sec), x_in
                )
                E_eval, G_eval = _eval(x_eval)
                return (x_eval, E_eval, G_eval, jnp.asarray(False))

            x_fin, E_fin, G_fin, _ = jax.lax.while_loop(
                re_cond,
                re_body,
                (_tree_where(need_eval, x_bt, x1), E1, G1, need_eval),
            )

            ok_all = (
                (ok1 | ok_bt | use_secant)
                & jnp.isfinite(E_fin)
                & _tree_all_finite(G_fin)
            )
            a_acc = jnp.where(ok1, a1, a_sel)

            if self.preconditioner is not None:
                alpha_next_cand = alpha0_arr
            else:
                g_fin = _inner(x_fin, G_fin, _transport(x, x_fin, D))
                dg_fin = g_fin - g0
                pos_dgf = dg_fin > jnp.asarray(1.0e-30, dtype=rdtype)
                safe_dgf = jnp.where(pos_dgf, dg_fin, one_r)
                a_quad = a_acc * (-g0 / safe_dgf)
                a_adapt = jnp.where(
                    pos_dgf,
                    jnp.clip(
                        a_quad,
                        jnp.asarray(0.25, dtype=rdtype) * a_acc,
                        jnp.minimum(
                            jnp.asarray(2.0, dtype=rdtype) * a_acc, alpha_max_arr
                        ),
                    ),
                    jnp.where(
                        ok1,
                        jnp.minimum(
                            a_acc * jnp.asarray(1.5, dtype=rdtype), alpha_max_arr
                        ),
                        a_acc,
                    ),
                )
                alpha_next_cand = jnp.clip(
                    a_adapt, jnp.asarray(1.0e-6, dtype=rdtype), alpha_max_arr
                )

            PG_fin = _apply_precond(x_fin, G_fin)
            return (
                _tree_where(ok_all, x_fin, x),
                jnp.where(ok_all, E_fin, E),
                _tree_where(ok_all, G_fin, G_R),
                _tree_where(ok_all, PG_fin, PG),
                _tree_where(ok_all, x, x_prev),
                _tree_where(ok_all, G_R, G_prev),
                _tree_where(ok_all, PG, PG_prev),
                _tree_where(ok_all, D, D_prev),
                jnp.where(ok_all, alpha_next_cand, alpha),
                jnp.where(ok_all, step + one_i, step),
                ok_all,
            )

        init_carry = (
            x0,
            E0,
            G0,
            PG0,
            x0,
            G0,
            PG0,
            jax.tree.map(jnp.zeros_like, x0),
            alpha0_arr,
            zero_i,
            jnp.asarray(True),
        )
        x_out, E_out, G_out, _, _, _, _, _, _, step_out, _ = jax.lax.while_loop(
            outer_cond, outer_body, init_carry
        )
        res = jnp.asarray(problem.grad_norm_fn(G_out), dtype=rdtype)
        return SolveResult(
            value=x_out,
            objective=E_out,
            residual=res,
            steps=step_out,
            converged=res <= tol_arr,
        )


def grassmann_rcg(
    fun,
    U0,
    *args,
    gtol: float = 1.0e-10,
    max_steps: int = 400,
    preconditioner=None,
    alpha0: float = 1.0,
    alpha_max: float = 10.0,
    value_and_grad_fn=None,
    weights=None,
) -> Minimum:
    r"""Riemannian Polak–Ribière+ conjugate gradient on a product of Grassmann manifolds $\prod_k \mathrm{Gr}(N_k, N_{\mathrm{sp},k})$.

    Thin wrapper building a `ManifoldProblem` over `GrassmannManifold(weights=weights)`
    and delegating to `RiemannianCG`. Pure `jax.lax.while_loop`, `jit` and `vmap` safe.
    """
    U_init = jax.tree.map(jnp.asarray, U0)
    manifold = GrassmannManifold(weights=weights, retraction="cholesky")
    problem = ManifoldProblem.from_manifold(
        manifold, fun, *args, value_and_grad_fn=value_and_grad_fn
    )
    precond = (
        (lambda U, G_R: preconditioner(U, G_R, *args))
        if callable(preconditioner)
        else preconditioner
    )
    solver = RiemannianCG(
        gtol=gtol,
        max_steps=max_steps,
        alpha0=alpha0,
        alpha_max=alpha_max,
        preconditioner=precond,
    )
    return solver.minimize(problem, U_init).to_minimum()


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
    r"""Solve the finite-temperature fermionic gHFT Gibbs fixed-point equation (Kraus & Cirac `1005.5284`, Eq. 16).

    Iterates the damped self-consistent map
    $\Gamma_f^{\mathrm{new}} = (I + e^{-\beta h_f(\Gamma_f)})^{-1}$ via a pure
    `jax.lax.while_loop` (`jit` and `vmap` safe), returning a `SolveResult` whose
    `value` is the thermal `FermionGaussian`, `objective` is the free energy
    $F = E - \beta^{-1} S$, and `aux` holds `{"energy": E, "entropy": S}`.
    """
    G0 = init.Gamma_f
    rdtype = G0.real.dtype
    beta_arr = jnp.asarray(beta, dtype=rdtype)
    mix_arr = jnp.asarray(mixing, dtype=rdtype)
    tol_arr = jnp.asarray(tol, dtype=rdtype)
    e_const_arr = jnp.asarray(e_const, dtype=rdtype)

    grad_E = jax.grad(lambda G: jnp.real(H.energy(FermionGaussian(G))))

    def _gibbs_target(G: Array) -> Array:
        h_f = fermion_field(FermionGaussian(grad_E(G)))
        return fermions.thermal_covariance(beta_arr * h_f)

    def cond(carry):
        _, res, step = carry
        return (step < max_steps) & (res > tol_arr) & jnp.isfinite(res)

    def body(carry):
        G, _, step = carry
        G_tgt = _gibbs_target(G)
        G_next = (1.0 - mix_arr) * G + mix_arr * G_tgt
        G_next = 0.5 * (G_next + G_next.conj().mT)
        res = jnp.max(jnp.abs(G_tgt - G))
        return G_next, res, step + 1

    res0 = jnp.max(jnp.abs(_gibbs_target(G0) - G0))
    G_fin, res_fin, steps = jax.lax.while_loop(
        cond, body, (G0, res0, jnp.asarray(0, dtype=jnp.int32))
    )
    st = FermionGaussian(G_fin)
    E = jnp.real(H.energy(st)) + e_const_arr
    S = st.entropy()
    F = E - S / beta_arr
    return SolveResult(
        value=st,
        objective=F,
        residual=res_fin,
        steps=steps,
        converged=res_fin <= tol_arr,
        aux={"energy": E, "entropy": S},
    )


__all__ = [
    "RiemannianArmijo",
    "RiemannianBB",
    "RiemannianCG",
    "fermion_cayley_bb",
    "fermion_cayley_bb_jit",
    "fermion_gibbs_fixed_point",
    "grassmann_rcg",
    "project_pure_fermion",
    "riemannian_armijo",
    "riemannian_bb",
]
