"""Compiled quasi-Newton minima of real JAX functions; not root finders."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import Array

from . import dynamics
from .gaussian import fermions
from .vqs._base import fermion_field
from .vqs.gaussian import FermionGaussian


class Minimum(NamedTuple):
    x: object  # PyTree of the end point
    value: Array
    gradient: Array  # largest absolute component at x
    steps: Array  # accepted line searches
    converged: Array  # gradient ≤ gtol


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
    slowest member stops. Nothing raises: read `converged`, and certify the
    end point separately. A small gradient is a stationary point of this
    chart, not a global minimum.
    """
    # A search may halve a unit step down to its rounding: Optax's default of
    # 20 trials gives up where a chart needs steps near 1e-6.
    search = optax.scale_by_zoom_linesearch(53, initial_guess_strategy="one")
    optimizer = optax.lbfgs(memory_size=memory, linesearch=search)

    def loss(x):
        return fun(x, *args)

    evaluate = optax.value_and_grad_from_state(loss)

    def running(carry):
        steps, _, _, _, grad, searched = carry
        return searched & (steps < max_steps) & (dynamics.max_abs(grad) > gtol)

    def step(carry):
        steps, x, state, value, grad, _ = carry
        updates, moved = optimizer.update(
            grad, state, x, value=value, grad=grad, value_fn=loss
        )
        searched = optax.tree.get(moved, "info").decrease_error == 0
        trial = optax.apply_updates(x, updates)
        accepted = steps + 1, trial, moved, *evaluate(trial, state=moved), searched
        return optax.tree.where(
            searched, accepted, (steps, x, state, value, grad, searched)
        )

    start = optimizer.init(x0)
    steps, x, _, value, grad, _ = jax.lax.while_loop(
        running, step, (0, x0, start, *evaluate(x0, state=start), True)
    )
    gradient = dynamics.max_abs(grad)
    return Minimum(x, value, gradient, steps, gradient <= gtol)


def project_pure_fermion(state: FermionGaussian) -> FermionGaussian:
    r"""Re-project a nearly pure `FermionGaussian` onto the exact projector manifold $\Gamma_f^2 = \Gamma_f$."""
    G = state.Gamma_f
    n = G.shape[-1] // 2
    G = 0.5 * (G + G.conj().mT)
    G_ph = jnp.eye(2 * n, dtype=G.dtype) - jnp.roll(G.conj(), (n, n), axis=(-2, -1))
    G = 0.5 * (G + G_ph)
    _, U = jnp.linalg.eigh(G)
    U_top = U[..., :, n:]
    G_proj = U_top @ U_top.conj().mT
    if not jnp.iscomplexobj(state.Gamma_f):
        G_proj = G_proj.real
    return FermionGaussian(G_proj)


def retract_orthonormal(Y: Array) -> Array:
    r"""BLAS-3 Cholesky polar/QR retraction onto the isometric frame manifold $U^\dagger U = I$.

    Accepts real or complex frames `Y` of shape `(..., N_sp, N)` with $N \le N_{\mathrm{sp}}$
    and returns $U = Y L^{-\dagger}$ where $L L^\dagger = Y^\dagger Y$ is lower-triangular.
    """
    G = Y.conj().mT @ Y
    G = 0.5 * (G + G.conj().mT)
    L = jnp.linalg.cholesky(G)
    return (
        jax.lax.linalg.triangular_solve(L, Y.conj().mT, left_side=True, lower=True)
        .conj()
        .mT
    )


def _cayley_unitary(K: Array, alpha: float | Array) -> Array:
    eye = jnp.eye(K.shape[-1], dtype=K.dtype)
    half = (0.5 * alpha) * K
    return jnp.linalg.solve(eye - half, eye + half)


def _normal_val_and_tangent(C_mat: Array, H) -> tuple[Array, Array, Array, Array]:
    E, grad_mat = jax.value_and_grad(
        lambda c: H.energy(FermionGaussian.from_density(c))
    )(C_mat)
    g = grad_mat.conj()
    g = 0.5 * (g + g.conj().mT)
    h = -g
    K = h @ C_mat - C_mat @ h
    K = 0.5 * (K - K.conj().mT)
    V = K @ C_mat - C_mat @ K
    slope = jnp.real(jnp.sum(grad_mat * V))
    return E, V, K, slope


def _normal_cayley_step(
    C_mat: Array, K_mat: Array, alpha: Array, polish: bool = False
) -> Array:
    U = _cayley_unitary(K_mat, alpha)
    Cn = U @ C_mat @ U.conj().mT
    Cn = 0.5 * (Cn + Cn.conj().mT)
    if polish:
        C2 = Cn @ Cn
        Cn = 3.0 * C2 - 2.0 * (C2 @ Cn)
    return Cn.real if not jnp.iscomplexobj(C_mat) else Cn


def _paired_val_and_tangent(G: Array, H) -> tuple[Array, Array, Array, Array]:
    def _loss(G_):
        return H.energy(FermionGaussian(G_))

    E, g = jax.value_and_grad(_loss)(G)
    h_f = fermion_field(FermionGaussian(g))
    V = fermions.imaginary_time_rhs(G, h_f)
    K = h_f @ G - G @ h_f
    slope = jnp.real(jnp.sum(g * V))
    return E, V, K, slope


def _paired_cayley_step(G: Array, K: Array, alpha: Array) -> Array:
    n2 = K.shape[-1]
    n = n2 // 2
    eye = jnp.eye(n2, dtype=K.dtype)
    K_sym = 0.5 * (K - K.conj().mT)
    K_sym = 0.5 * (K_sym + jnp.roll(K_sym.conj(), (n, n), axis=(-2, -1)))
    U = _cayley_unitary(K_sym, alpha)
    G_new = U @ G @ U.conj().mT
    G_new = 0.5 * (G_new + G_new.conj().mT)
    G_new = 0.5 * (G_new + (eye - jnp.roll(G_new.conj(), (n, n), axis=(-2, -1))))
    G2 = G_new @ G_new
    G_new = 3.0 * G2 - 2.0 * (G2 @ G_new)
    return G_new.real if not jnp.iscomplexobj(G) else G_new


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

    Pure `jax.lax.while_loop` implementation usable eagerly, under
    `jax.jit(..., static_argnames=("normal_only", "max_steps", "history"))`
    (`max_steps` may also be traced), and under `jax.vmap` over batched
    Hamiltonians and initial states.

    Strictly preserves purity $\Gamma_f^2 = \Gamma_f$, particle–hole symmetry, and fermion
    parity $(-1)^N$ (plus exact particle number when `normal_only=True`) at arbitrary step
    sizes, converging $10\times\text{–}100\times$ faster than fixed-step RK4 imaginary-time
    flow on stiff interacting chains (LGT, Kondo, Anderson, attractive Hubbard).

    Returns `Minimum(x=FermionGaussian, value=E, gradient=max|V|, steps, converged)`.
    """
    if history < 1:
        raise ValueError(f"history must be >= 1, got {history}.")

    is_real = (
        not jnp.iscomplexobj(init.Gamma_f)
        and not getattr(H, "complex_frame", False)
        and not any(jnp.iscomplexobj(leaf) for leaf in jax.tree.leaves(H))
    )
    if normal_only:
        C0 = init.density_matrix
        X0 = C0 if is_real or jnp.iscomplexobj(C0) else C0.astype(jnp.result_type(C0, 1j))
    else:
        G0 = init.Gamma_f
        X0 = G0 if is_real or jnp.iscomplexobj(G0) else G0.astype(jnp.result_type(G0, 1j))

    xdtype = X0.dtype
    rdtype = X0.real.dtype
    tol_arr = jnp.asarray(tol, dtype=rdtype)
    max_steps_arr = jnp.asarray(max_steps, dtype=jnp.int32)
    alpha0_arr = jnp.asarray(alpha0, dtype=rdtype)
    alpha_max_arr = jnp.asarray(alpha_max, dtype=rdtype)
    alpha_min_arr = jnp.asarray(1.0e-5, dtype=rdtype)
    zero_r = jnp.asarray(0.0, dtype=rdtype)
    one_r = jnp.asarray(1.0, dtype=rdtype)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    zero_i = jnp.asarray(0, dtype=jnp.int32)

    def _eval(X_cand: Array) -> tuple[Array, Array, Array, Array]:
        if normal_only:
            En, Vn, Kn, sn = _normal_val_and_tangent(X_cand, H)
        else:
            En, Vn, Kn, sn = _paired_val_and_tangent(X_cand, H)
        return (
            jnp.asarray(En, dtype=rdtype),
            jnp.asarray(Vn, dtype=xdtype),
            jnp.asarray(Kn, dtype=xdtype),
            jnp.asarray(sn, dtype=rdtype),
        )

    def _step(X_cur: Array, K_cur: Array, a_val: Array) -> Array:
        if normal_only:
            return _normal_cayley_step(X_cur, K_cur, a_val)
        return _paired_cayley_step(X_cur, K_cur, a_val)

    def _try_step(X_cur: Array, K_cur: Array, a_val: Array):
        Xn = _step(X_cur, K_cur, a_val)
        En, Vn, Kn, sn = _eval(Xn)
        return Xn, En, Vn, Kn, sn

    E0, V0, K0, slope0 = _eval(X0)
    e_hist0 = jnp.full((history,), E0, dtype=rdtype)

    def outer_cond(carry):
        _, _, V, _, _, _, _, _, _, _, step, active = carry
        res = jnp.max(jnp.abs(V))
        return active & (step < max_steps_arr) & (res > tol_arr) & jnp.isfinite(res)

    def outer_body(carry):
        X, E, V, K, slope, prev_X, prev_V, has_prev, e_hist, alpha, step, _ = carry

        # Alternating BB1 / BB2 Barzilai–Borwein step size
        S = X - prev_X
        Y = prev_V - V
        sy = jnp.asarray(jnp.real(jnp.sum(S.conj() * Y)), dtype=rdtype)
        ss = jnp.asarray(jnp.real(jnp.sum(S.conj() * S)), dtype=rdtype)
        yy = jnp.asarray(jnp.real(jnp.sum(Y.conj() * Y)), dtype=rdtype)
        pos_sy = sy > 1.0e-18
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

        # Non-monotone GLL reference energy and safeguarded descent slope
        ref_E = jnp.max(e_hist)
        v_norm_sq = jnp.asarray(jnp.real(jnp.sum(V.conj() * V)), dtype=rdtype)
        slope_v = jnp.where(slope > zero_r, -v_norm_sq, slope)

        # Primary non-monotone Armijo backtracking (trial 0 + up to 24 halvings)
        X1, E1, V1, K1, s1 = _try_step(X, K, alpha_try)
        ok1 = jnp.isfinite(E1) & (
            (E1 <= ref_E + jnp.asarray(1.0e-4, dtype=rdtype) * alpha_try * slope_v)
            | (E1 < E)
        )

        def ls_cond(ls):
            _, _, _, _, _, _, ok, tries = ls
            return (~ok) & (tries < 24)

        def ls_body(ls):
            a_cur, _, _, _, _, _, _, tries = ls
            a_next = a_cur * jnp.asarray(0.45, dtype=rdtype)
            Xn, En, Vn, Kn, sn = _try_step(X, K, a_next)
            ok_n = jnp.isfinite(En) & (
                (En <= ref_E + jnp.asarray(1.0e-4, dtype=rdtype) * a_next * slope_v)
                | (En < E)
            )
            return (a_next, Xn, En, Vn, Kn, sn, ok_n, tries + one_i)

        a_acc, Xn, En, Vn, Kn, sn, ok_main, _ = jax.lax.while_loop(
            ls_cond, ls_body, (alpha_try, X1, E1, V1, K1, s1, ok1, zero_i)
        )

        # Small-step fallback probe (skipped in 0 iterations whenever primary search succeeded)
        def fb_cond(fb):
            _, _, _, _, _, _, ok, tries = fb
            return (~ok) & (tries < 12)

        def fb_body(fb):
            a_cur, _, _, _, _, _, _, tries = fb
            Xn_f, En_f, Vn_f, Kn_f, sn_f = _try_step(X, K, a_cur)
            ok_f = jnp.isfinite(En_f) & (En_f < E)
            return (
                a_cur * jnp.asarray(0.5, dtype=rdtype),
                Xn_f,
                En_f,
                Vn_f,
                Kn_f,
                sn_f,
                ok_f,
                tries + one_i,
            )

        _, Xn, En, Vn, Kn, sn, ok_all, _ = jax.lax.while_loop(
            fb_cond,
            fb_body,
            (
                jnp.asarray(1.0e-4, dtype=rdtype),
                Xn,
                En,
                Vn,
                Kn,
                sn,
                ok_main,
                zero_i,
            ),
        )

        # Commit step if accepted; otherwise terminate cleanly at current iterate
        e_hist_cand = jnp.concatenate([e_hist[1:], En[None]])
        alpha_next_cand = jnp.where(
            ok_main,
            jnp.minimum(a_acc * jnp.asarray(1.25, dtype=rdtype), alpha_max_arr),
            alpha_try,
        )
        return (
            jnp.where(ok_all, Xn, X),
            jnp.where(ok_all, En, E),
            jnp.where(ok_all, Vn, V),
            jnp.where(ok_all, Kn, K),
            jnp.where(ok_all, sn, slope),
            jnp.where(ok_all, X, prev_X),
            jnp.where(ok_all, V, prev_V),
            jnp.where(ok_all, jnp.asarray(True), has_prev),
            jnp.where(ok_all, e_hist_cand, e_hist),
            jnp.where(ok_all, alpha_next_cand, alpha),
            jnp.where(ok_all, step + one_i, step),
            ok_all,
        )

    init_carry = (
        X0,
        E0,
        V0,
        K0,
        slope0,
        X0,
        V0,
        jnp.asarray(False),
        e_hist0,
        alpha0_arr,
        zero_i,
        jnp.asarray(True),
    )
    X_out, E_out, V_out, _, _, _, _, _, _, _, step_out, _ = jax.lax.while_loop(
        outer_cond, outer_body, init_carry
    )
    res = jnp.max(jnp.abs(V_out))
    state_out = (
        FermionGaussian.from_density(X_out) if normal_only else FermionGaussian(X_out)
    )
    return Minimum(
        x=state_out,
        value=E_out,
        gradient=res,
        steps=step_out,
        converged=res <= tol_arr,
    )


def grassmann_rcg(
    fun,
    U0: Array,
    *args,
    gtol: float = 1.0e-10,
    max_steps: int = 400,
    preconditioner=None,
    alpha0: float = 1.0,
    alpha_max: float = 10.0,
) -> Minimum:
    r"""Riemannian Polak–Ribière+ conjugate gradient on the Grassmann manifold $\mathrm{Gr}(N, N_{\mathrm{sp}})$.

    Minimizes any smooth right-unitary-invariant real scalar objective `fun(U, *args)`
    over real or complex isometric frames $U$ of shape `(..., N_sp, N)` satisfying
    $U^\dagger U = I_N$. Pure `jax.lax.while_loop` implementation compatible with
    `jax.jit` and `jax.vmap`.

    Parameters
    ----------
    fun : callable
        Real-valued scalar objective `fun(U, *args)`.
    U0 : Array
        Initial isometric frame of shape `(..., N_sp, N)` (real or complex).
    *args
        Extra positional arguments forwarded to `fun` and `preconditioner`.
    gtol : float, optional
        Convergence tolerance on $\max|G_R|$ where $G_R = G - U (U^\dagger G)$ is the
        Riemannian gradient with respect to $\operatorname{Re}\operatorname{tr}(A^\dagger B)$.
    max_steps : int, optional
        Maximum number of accepted RCG iterations.
    preconditioner : callable or Array, optional
        Optional Riemannian inverse-Hessian preconditioner: either a callable
        `preconditioner(U, G_R, *args)` or an array of positive diagonal weights broadcastable
        to `G_R` (or shape `(..., N_sp)`). Output is projected onto the tangent space
        $T_U \mathrm{Gr}$ and safeguarded for descent.
    alpha0 : float, optional
        Initial trial step size.
    alpha_max : float, optional
        Maximum allowed step size.

    Returns
    -------
    Minimum
        `Minimum(x=U_opt, value=E_opt, gradient=max|G_R|, steps, converged)`.
    """
    U_init = jnp.asarray(U0)
    udtype = U_init.dtype
    rdtype = U_init.real.dtype
    tol_arr = jnp.asarray(gtol, dtype=rdtype)
    max_steps_arr = jnp.asarray(max_steps, dtype=jnp.int32)
    alpha0_arr = jnp.asarray(alpha0, dtype=rdtype)
    alpha_max_arr = jnp.asarray(alpha_max, dtype=rdtype)
    zero_r = jnp.asarray(0.0, dtype=rdtype)
    one_r = jnp.asarray(1.0, dtype=rdtype)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)

    def _inner(A: Array, B: Array) -> Array:
        return jnp.asarray(jnp.real(jnp.sum(A.conj() * B)), dtype=rdtype)

    def _project(U: Array, Z: Array) -> Array:
        return Z - U @ (U.conj().mT @ Z)

    def _loss(U: Array) -> Array:
        return jnp.asarray(fun(U, *args), dtype=rdtype)

    _val_and_grad = jax.value_and_grad(_loss)

    def _eval(U: Array) -> tuple[Array, Array]:
        E, g_jax = _val_and_grad(U)
        # In JAX, df = Re sum(g_jax * dU) = Re<g_jax*, dU>, so the Euclidean
        # gradient wrt Re<A, B> = Re Tr(A† B) is g_jax.conj().
        G_euc = g_jax.conj().astype(udtype)
        return jnp.asarray(E, dtype=rdtype), _project(U, G_euc)

    def _apply_precond(U: Array, G_R: Array) -> Array:
        if preconditioner is None:
            return G_R
        if callable(preconditioner):
            raw = preconditioner(U, G_R, *args)
        else:
            P = jnp.asarray(preconditioner)
            if P.ndim == U.ndim - 1:
                P = P[..., :, None]
            raw = P * G_R
        PG = _project(U, jnp.asarray(raw, dtype=udtype))
        return jnp.where(_inner(G_R, PG) > zero_r, PG, G_R)

    E0, G0 = _eval(U_init)
    PG0 = _apply_precond(U_init, G0)

    def outer_cond(carry):
        _, _, G_R, _, _, _, _, _, step, active = carry
        res = jnp.max(jnp.abs(G_R))
        return active & (step < max_steps_arr) & (res > tol_arr) & jnp.isfinite(res)

    def outer_body(carry):
        U, E, G_R, PG, G_prev, PG_prev, D_prev, alpha, step, _ = carry

        # Transported Polak–Ribière+ beta (since U† PG = 0, <PG, T(G_prev)> == <PG, G_prev>)
        num = _inner(PG, G_R - G_prev)
        den = _inner(PG_prev, G_prev)
        pos_den = den > jnp.asarray(1.0e-30, dtype=rdtype)
        safe_den = jnp.where(pos_den, den, one_r)
        use_cg = (step > zero_i) & ((step % 25) != zero_i) & pos_den
        beta = jnp.where(use_cg, jnp.maximum(zero_r, num / safe_den), zero_r)

        D_tr = _project(U, D_prev)
        D = -PG + beta * D_tr
        g0 = _inner(G_R, D)
        neg_pg_g = -_inner(G_R, PG)
        is_descent = g0 < zero_r
        D = jnp.where(is_descent, D, -PG)
        g0 = jnp.where(is_descent, g0, neg_pg_g)

        # Trial 0 evaluation (value + Riemannian gradient, reused when accepted)
        a1 = alpha
        U1 = retract_orthonormal(U + a1 * D)
        E1, G1 = _eval(U1)
        ok1 = (
            jnp.isfinite(E1)
            & jnp.all(jnp.isfinite(G1))
            & (E1 <= E + jnp.asarray(1.0e-4, dtype=rdtype) * a1 * g0)
        )

        # Asymptotic quadratic-basin secant step when E1 - E hits float64 roundoff
        asymp = jnp.abs(g0) <= jnp.asarray(1.0e-11, dtype=rdtype) * (
            one_r + jnp.abs(E)
        )
        use_secant = asymp & (~ok1)
        g1 = _inner(G1, D)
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
        a_sec = jnp.clip(a1 * sec_ratio, jnp.asarray(1.0e-12, dtype=rdtype), alpha_max_arr)

        # Scalar-only Armijo backtracking (skipped in 0 iterations whenever ok1 or use_secant)
        def bt_cond(bt):
            _, _, _, ok, tries = bt
            return (~ok) & (~use_secant) & (tries < 24)

        def bt_body(bt):
            a_cur, _, _, _, tries = bt
            a_next = a_cur * jnp.asarray(0.5, dtype=rdtype)
            U_try = retract_orthonormal(U + a_next * D)
            E_try = _loss(U_try)
            ok_try = jnp.isfinite(E_try) & (
                E_try <= E + jnp.asarray(1.0e-4, dtype=rdtype) * a_next * g0
            )
            return (a_next, U_try, E_try, ok_try, tries + one_i)

        a_bt, U_bt, E_bt, ok_bt, _ = jax.lax.while_loop(
            bt_cond, bt_body, (a1, U1, E1, ok1, zero_i)
        )

        # Evaluate (E, G_R) once at the final accepted point if we didn't accept trial 0 directly
        need_eval = (~ok1) & (use_secant | ok_bt)
        a_sel = jnp.where(use_secant, a_sec, a_bt)
        U_pre = jnp.where(use_secant, U + a_sec * D, U_bt)

        def re_cond(st):
            return st[3]

        def re_body(st):
            U_in, _, _, _ = st
            U_eval = jnp.where(use_secant, retract_orthonormal(U_in), U_in)
            E_eval, G_eval = _eval(U_eval)
            return (U_eval, E_eval, G_eval, jnp.asarray(False))

        U_fin, E_fin, G_fin, _ = jax.lax.while_loop(
            re_cond,
            re_body,
            (jnp.where(need_eval, U_pre, U1), E1, G1, need_eval),
        )

        ok_all = (
            (ok1 | ok_bt | use_secant)
            & jnp.isfinite(E_fin)
            & jnp.all(jnp.isfinite(G_fin))
        )
        a_acc = jnp.where(ok1, a1, a_sel)

        # Next-step initial guess: fixed natural step alpha0 when preconditioned,
        # secant curvature-adapted step when unpreconditioned.
        if preconditioner is not None:
            alpha_next_cand = alpha0_arr
        else:
            g_fin = _inner(G_fin, D)
            dg_fin = g_fin - g0
            pos_dgf = dg_fin > jnp.asarray(1.0e-30, dtype=rdtype)
            safe_dgf = jnp.where(pos_dgf, dg_fin, one_r)
            a_quad = a_acc * (-g0 / safe_dgf)
            a_adapt = jnp.where(
                pos_dgf,
                jnp.clip(
                    a_quad,
                    jnp.asarray(0.25, dtype=rdtype) * a_acc,
                    jnp.minimum(jnp.asarray(2.0, dtype=rdtype) * a_acc, alpha_max_arr),
                ),
                jnp.where(
                    ok1,
                    jnp.minimum(a_acc * jnp.asarray(1.5, dtype=rdtype), alpha_max_arr),
                    a_acc,
                ),
            )
            alpha_next_cand = jnp.clip(
                a_adapt, jnp.asarray(1.0e-6, dtype=rdtype), alpha_max_arr
            )

        PG_fin = _apply_precond(U_fin, G_fin)
        return (
            jnp.where(ok_all, U_fin, U),
            jnp.where(ok_all, E_fin, E),
            jnp.where(ok_all, G_fin, G_R),
            jnp.where(ok_all, PG_fin, PG),
            jnp.where(ok_all, G_R, G_prev),
            jnp.where(ok_all, PG, PG_prev),
            jnp.where(ok_all, D, D_prev),
            jnp.where(ok_all, alpha_next_cand, alpha),
            jnp.where(ok_all, step + one_i, step),
            ok_all,
        )

    init_carry = (
        U_init,
        E0,
        G0,
        PG0,
        G0,
        PG0,
        jnp.zeros_like(U_init),
        alpha0_arr,
        zero_i,
        jnp.asarray(True),
    )
    U_out, E_out, G_out, _, _, _, _, _, step_out, _ = jax.lax.while_loop(
        outer_cond, outer_body, init_carry
    )
    res = jnp.max(jnp.abs(G_out))
    return Minimum(
        x=U_out,
        value=E_out,
        gradient=res,
        steps=step_out,
        converged=res <= tol_arr,
    )
