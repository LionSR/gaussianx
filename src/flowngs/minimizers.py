"""Compiled quasi-Newton minima of real JAX functions; not root finders."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import Array

from . import dynamics
from .gaussian import bosons, fermions
from .vqs._base import fermion_field
from .vqs.gaussian import BosonGaussian, BosonKet, Coherent, FermionGaussian
from .vqs.gaussian_sum import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    _qr_orthonormalize,
    _retract_hfb_uv,
)
from .vqs.slater import SpinSlater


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
    a = jnp.asarray(alpha, dtype=K.real.dtype)
    if a.ndim > 0:
        a = a[..., None, None]
    half = (0.5 * a) * K
    return jnp.linalg.solve(eye - half, eye + half)


def _apply_paired_cayley_generator(G: Array, Omega: Array, step: float | Array) -> Array:
    n2 = G.shape[-1]
    n = n2 // 2
    eye = jnp.eye(n2, dtype=G.dtype)
    Omega_sym = 0.5 * (Omega - Omega.conj().mT)
    Omega_sym = 0.5 * (Omega_sym + jnp.roll(Omega_sym.conj(), (n, n), axis=(-2, -1)))
    U = _cayley_unitary(Omega_sym, step)
    G_new = U @ G @ U.conj().mT
    G_new = 0.5 * (G_new + G_new.conj().mT)
    G_new = 0.5 * (G_new + (eye - jnp.roll(G_new.conj(), (n, n), axis=(-2, -1))))
    G2 = G_new @ G_new
    G_new = 3.0 * G2 - 2.0 * (G2 @ G_new)
    G_new = 0.5 * (G_new + G_new.conj().mT)
    G_new = 0.5 * (G_new + (eye - jnp.roll(G_new.conj(), (n, n), axis=(-2, -1))))
    return G_new.real if not jnp.iscomplexobj(G) else G_new


def fermion_paired_cayley_retract(G: Array, dG: Array, step: float | Array) -> Array:
    r"""Connected $\mathrm{SO}(2N)$ Cayley retraction on pure paired Nambu projectors $\Gamma_f$.

    Maps a pure particle–hole symmetric projector $G$ ($G^\dagger = G$, $G^2 = G$,
    $G + \tau_x G^* \tau_x = I$) and tangent $dG$ along the connected Bogoliubov
    geodesic $G(\alpha) = U(\alpha) G U(\alpha)^\dagger$ with anti-Hermitian,
    particle–hole even generator $\Omega = [dG, G]$ ($\tau_x \Omega^* \tau_x = +\Omega$)
    and $U(\alpha) = (I - \tfrac{\alpha}{2}\Omega)^{-1}(I + \tfrac{\alpha}{2}\Omega)$,
    followed by exact particle–hole symmetrization and one McWeeny purity polish
    $3 G^2 - 2 G^3$.

    Preserves purity, particle–hole symmetry, and fermion parity $(-1)^N$ at
    arbitrary step sizes and supports leading batch axes `(..., 2*N, 2*N)`.
    """
    Omega = dG @ G - G @ dG
    return _apply_paired_cayley_generator(G, Omega, step)


def symplectic_boson_retract(
    Gamma_b: Array, dGamma_b: Array, step: float | Array
) -> Array:
    r"""Exact geodesic retraction on pure bosonic Gaussian covariances $\mathrm{Sp}(2 N_b, \mathbb{R}) / \mathrm{U}(N_b)$.

    Maps a pure symmetric positive-definite covariance $\Gamma_b$ ($\Gamma_b^{\mathsf{T}} = \Gamma_b > 0$,
    $\Gamma_b \sigma \Gamma_b = \sigma$) and symmetric tangent $\dot\Gamma_b$ along the exact
    Riemannian geodesic

    $$
    \Gamma_b(\alpha) = \Gamma_b \exp\!\big(\alpha \Gamma_b^{-1} \dot\Gamma_b\big)
    = S(\alpha)\,\Gamma_b\, S(\alpha)^{\mathsf{T}},
    \qquad S(\alpha) = \exp\!\big(\tfrac{\alpha}{2} \dot\Gamma_b \Gamma_b^{-1}\big) \in \mathrm{Sp}(2 N_b, \mathbb{R}),
    $$

    preserving strict positive-definiteness and symplectic purity $\Gamma_b \sigma \Gamma_b = \sigma$
    at arbitrary step sizes. Supports leading batch axes `(..., 2*N_b, 2*N_b)`.

    - For single-mode bosons ($2 N_b = 2$), evaluates the closed-form $\mathrm{Sp}(2, \mathbb{R}) / \mathrm{U}(1)$
      formula via $\Gamma_b^{1/2} = (\Gamma_b + I) / \sqrt{\operatorname{tr}\Gamma_b + 2}$ and
      $\cosh(\theta)\,I + \operatorname{sinhc}(\theta)\,(\alpha M_{\mathrm{tr}=0})$ with zero
      eigendecomposition or matrix exponential overhead.
    - For general multi-mode bosons ($N_b > 1$), projects $\dot\Gamma_b$ onto $\mathfrak{sp}(2 N_b, \mathbb{R})$
      via $\Gamma_b^{-1} = -\sigma \Gamma_b \sigma$, forms $S(\alpha) = \exp(\alpha K)$ with
      `jax.scipy.linalg.expm`, applies $S \Gamma_b S^{\mathsf{T}}$, and runs one Cholesky–Newton
      symplectic purity polish $\frac{1}{2}(\Gamma - \sigma \Gamma^{-1} \sigma)$.
    """
    G = 0.5 * (Gamma_b + Gamma_b.mT)
    dG = 0.5 * (dGamma_b + dGamma_b.mT)
    dtype = G.dtype
    step_arr = jnp.asarray(step, dtype=dtype)
    n2 = G.shape[-1]

    if n2 == 2:
        eye = jnp.eye(2, dtype=dtype)
        det = G[..., 0, 0] * G[..., 1, 1] - G[..., 0, 1] * G[..., 1, 0]
        G = G / jnp.sqrt(jnp.maximum(det, jnp.asarray(1.0e-30, dtype=dtype)))[..., None, None]
        tr = G[..., 0, 0] + G[..., 1, 1]
        s = jnp.sqrt(jnp.maximum(tr + 2.0, jnp.asarray(4.0, dtype=dtype)))
        G_half = (G + eye) / s[..., None, None]
        G_inv = bosons._apply_sigma(bosons._apply_sigma(G, axis=-2), axis=-1)
        G_mhalf = (G_inv + eye) / s[..., None, None]

        M = G_mhalf @ dG @ G_mhalf
        M_tr0 = M - 0.5 * (M[..., 0, 0] + M[..., 1, 1])[..., None, None] * eye
        r_sq = M_tr0[..., 0, 0] ** 2 + M_tr0[..., 0, 1] ** 2
        theta_sq = (step_arr * step_arr) * r_sq
        small = theta_sq <= jnp.asarray(1.0e-12, dtype=dtype)
        safe_theta = jnp.sqrt(jnp.where(small, jnp.asarray(1.0, dtype=dtype), theta_sq))
        cap = jnp.asarray(8.0, dtype=dtype)
        theta_cap = jnp.minimum(safe_theta, cap)
        scale_cap = jnp.where(
            (~small) & (safe_theta > cap),
            cap / safe_theta,
            jnp.asarray(1.0, dtype=dtype),
        )
        cosh_t = jnp.where(
            small,
            1.0 + 0.5 * theta_sq + (theta_sq * theta_sq) / 24.0,
            jnp.cosh(theta_cap),
        )
        sinhc_t = jnp.where(
            small,
            1.0 + theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
            jnp.sinh(theta_cap) / theta_cap,
        )
        exp_M = (
            cosh_t[..., None, None] * eye
            + (sinhc_t * step_arr * scale_cap)[..., None, None] * M_tr0
        )
        G_new = G_half @ exp_M @ G_half
        G_new = 0.5 * (G_new + G_new.mT)
        det_new = G_new[..., 0, 0] * G_new[..., 1, 1] - G_new[..., 0, 1] * G_new[..., 1, 0]
        return G_new / jnp.sqrt(jnp.maximum(det_new, jnp.asarray(1.0e-30, dtype=dtype)))[..., None, None]

    # General N_b > 1: exact symplectic congruence S Gamma_b S^T with K in sp(2 N_b, R).
    dG_sig_G = dG @ bosons._apply_sigma(G, axis=-2)
    A = 0.5 * (dG_sig_G + dG_sig_G.mT)
    K = 0.5 * bosons._apply_sigma(A, axis=-1)
    a_mat = step_arr[..., None, None] if step_arr.ndim > 0 else step_arr
    S = jax.scipy.linalg.expm(a_mat * K)
    G_new = S @ G @ S.mT
    G_new = 0.5 * (G_new + G_new.mT)
    L = jnp.linalg.cholesky(G_new)
    eye_n2 = jnp.broadcast_to(jnp.eye(n2, dtype=dtype), G_new.shape)
    inv_L = jax.lax.linalg.triangular_solve(L, eye_n2, left_side=True, lower=True)
    sig_inv_LT = bosons._apply_sigma(inv_L.mT, axis=-2)
    G_pol = 0.5 * (G_new + sig_inv_LT @ sig_inv_LT.mT)
    return 0.5 * (G_pol + G_pol.mT)


def _tree_where(cond, a, b):
    return jax.tree.map(lambda x, y: jnp.where(cond, x, y), a, b)


def _tree_all_finite(tree) -> Array:
    acc = jnp.asarray(True)
    for leaf in jax.tree.leaves(tree):
        acc = acc & jnp.all(jnp.isfinite(leaf))
    return acc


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
    Armijo backtracking guarded by `jnp.isfinite(E_try)` so trial steps that overflow or
    violate manifold bounds are always rejected cleanly on CPU and GPU.

    Parameters
    ----------
    energy_fn : callable
        Real-valued scalar objective `energy_fn(x)`.
    tangent_and_slope_fn : callable
        Returns `(v, slope)` at `x`, where `v` is the descent tangent PyTree (same
        structure as `x`, e.g. `state.imaginary_time_rhs(H)`) and `slope` is the real
        directional derivative $\left.\frac{\mathrm{d}E}{\mathrm{d}\alpha}\right|_{\alpha=0} \le 0$
        along `v` (safeguarded by $-\langle v, v \rangle$ if nonnegative).
    retract_fn : callable
        Manifold retraction `retract_fn(x, v, step)` returning the updated PyTree along
        tangent `v` by positive step size `step`.
    x0 : PyTree
        Initial point on the manifold.
    tol : float, optional
        Convergence tolerance on $\max|v|$ (`dynamics.max_abs(v)`).
    max_steps : int, optional
        Maximum number of accepted BB iterations.
    alpha0 : float, optional
        Initial trial step size.
    alpha_min, alpha_max : float, optional
        Lower and upper clip bounds for BB step estimates.
    history : int, optional
        GLL non-monotone energy window length ($\ge 1$; keep static under `jax.jit`).
    inner_fn : callable, optional
        Optional real tangent inner product `inner_fn(a, b)`. Defaults to the real
        Frobenius sum $\sum_{\text{leaves}} \operatorname{Re}\sum a^* b$.

    Returns
    -------
    Minimum
        `Minimum(x=x_opt, value=E_opt, gradient=max|v|, steps, converged)`.
    """
    if history < 1:
        raise ValueError(f"history must be >= 1, got {history}.")

    E0_raw = jnp.asarray(energy_fn(x0))
    rdtype = E0_raw.real.dtype
    E0 = jnp.asarray(E0_raw.real, dtype=rdtype)
    v0, slope0_raw = tangent_and_slope_fn(x0)
    slope0 = jnp.asarray(jnp.real(slope0_raw), dtype=rdtype)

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

    if inner_fn is None:

        def _inner(a, b) -> Array:
            acc = zero_r
            for la, lb in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
                acc = acc + jnp.asarray(jnp.real(jnp.sum(la.conj() * lb)), dtype=rdtype)
            return acc

    else:

        def _inner(a, b) -> Array:
            return jnp.asarray(jnp.real(inner_fn(a, b)), dtype=rdtype)

    e_hist0 = jnp.full((history,), E0, dtype=rdtype)

    def outer_cond(carry):
        _, _, v, _, _, _, _, _, _, step, active = carry
        res = jnp.asarray(dynamics.max_abs(v), dtype=rdtype)
        return active & (step < max_steps_arr) & (res > tol_arr) & jnp.isfinite(res)

    def outer_body(carry):
        x, E, v, slope, prev_x, prev_v, has_prev, e_hist, alpha, step, _ = carry

        # Alternating BB1 / BB2 step estimate from s = x - prev_x, y = prev_v - v
        s = jax.tree.map(lambda a, b: a - b, x, prev_x)
        y = jax.tree.map(lambda a, b: a - b, prev_v, v)
        sy = _inner(s, y)
        ss = _inner(s, s)
        yy = _inner(y, y)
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

        # Non-monotone GLL reference energy and safeguarded descent slope
        ref_E = jnp.max(e_hist)
        v_norm_sq = _inner(v, v)
        slope_v = jnp.where(slope < zero_r, slope, -v_norm_sq)

        # Energy-only Armijo backtracking along retract_fn (guarded by isfinite)
        x1 = retract_fn(x, v, alpha_try)
        E1 = jnp.asarray(jnp.real(energy_fn(x1)), dtype=rdtype)
        ok1 = jnp.isfinite(E1) & ((E1 <= ref_E + c1 * alpha_try * slope_v) | (E1 < E))

        def ls_cond(ls):
            _, _, _, ok, tries = ls
            return (~ok) & (tries < 24)

        def ls_body(ls):
            a_cur, _, _, _, tries = ls
            a_next = a_cur * jnp.asarray(0.45, dtype=rdtype)
            xn = retract_fn(x, v, a_next)
            En = jnp.asarray(jnp.real(energy_fn(xn)), dtype=rdtype)
            ok_n = jnp.isfinite(En) & ((En <= ref_E + c1 * a_next * slope_v) | (En < E))
            return (a_next, xn, En, ok_n, tries + one_i)

        a_acc, xn, En, ok_main, _ = jax.lax.while_loop(
            ls_cond, ls_body, (alpha_try, x1, E1, ok1, zero_i)
        )

        # Small-step fallback probe (0 iterations whenever primary search succeeded)
        def fb_cond(fb):
            _, _, _, ok, tries = fb
            return (~ok) & (tries < 12)

        def fb_body(fb):
            a_cur, _, _, _, tries = fb
            xn_f = retract_fn(x, v, a_cur)
            En_f = jnp.asarray(jnp.real(energy_fn(xn_f)), dtype=rdtype)
            ok_f = jnp.isfinite(En_f) & (En_f < E)
            return (
                a_cur * jnp.asarray(0.5, dtype=rdtype),
                xn_f,
                En_f,
                ok_f,
                tries + one_i,
            )

        _, xn, En, ok_ls, _ = jax.lax.while_loop(
            fb_cond,
            fb_body,
            (jnp.asarray(1.0e-4, dtype=rdtype), xn, En, ok_main, zero_i),
        )

        # Evaluate tangent once on a finite candidate; guard commit on finite tangent
        x_eval = _tree_where(ok_ls, xn, x)
        vn, sn_raw = tangent_and_slope_fn(x_eval)
        sn = jnp.asarray(jnp.real(sn_raw), dtype=rdtype)
        ok_all = ok_ls & _tree_all_finite(vn) & jnp.isfinite(sn)

        e_hist_cand = jnp.concatenate([e_hist[1:], En[None]])
        alpha_next_cand = jnp.where(
            ok_main,
            jnp.minimum(a_acc * jnp.asarray(1.25, dtype=rdtype), alpha_max_arr),
            alpha_try,
        )
        return (
            _tree_where(ok_all, x_eval, x),
            jnp.where(ok_all, En, E),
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
    res = jnp.asarray(dynamics.max_abs(v_out), dtype=rdtype)
    return Minimum(
        x=x_out,
        value=E_out,
        gradient=res,
        steps=step_out,
        converged=res <= tol_arr,
    )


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

    Strictly preserves purity $\Gamma_f^2 = \Gamma_f$, particle–hole symmetry, and fermion
    parity $(-1)^N$ (plus exact particle number when `normal_only=True`) at arbitrary step
    sizes, converging $10\times\text{–}100\times$ faster than fixed-step RK4 imaginary-time
    flow on stiff interacting chains (LGT, Kondo, Anderson, attractive Hubbard).

    Returns `Minimum(x=FermionGaussian, value=E, gradient=max|V|, steps, converged)`.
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
            return _normal_cayley_step(C_mat, K, step)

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
            return fermion_paired_cayley_retract(G, V, step)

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
    At each outer iteration, computes `(tangent, max_dir, slope) = step_dir_fn(x, grads)`,
    caps the initial trial step by $1 / \max(\text{max\_dir}, 10^{-12})$, and enforces
    monotone finite decrease via `retract_fn(x, tangent, step)`:

    - When `max_backtracks > 0`, runs an inner Armijo backtracking loop using
      `eval_obj_fn` (or `obj_and_grad_fn(x)[0]` if `eval_obj_fn is None`) and calls
      `obj_and_grad_fn` once on the accepted candidate.
    - When `max_backtracks == 0`, evaluates `obj_and_grad_fn` once per outer step (zero
      extra forward passes for analytic single-matvec manifolds) and halves `dt` on
      rejection without terminating until `dt <= dt_min`.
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

            def bt_cond(bt_carry):
                _, _, _, ok, bt_i = bt_carry
                return (~ok) & (bt_i < max_backtracks)

            def bt_body(bt_carry):
                _, _, dt_try, _, bt_i = bt_carry
                dt_next = shrink_arr * dt_try
                tr = retract_fn(x, tangent, dt_next)
                obj_tr = obj_only(tr)
                return (tr, obj_tr, dt_next, accept_test(obj, obj_tr, dt_next, slope), bt_i + one_i)

            tr_fin, _, dt_acc, ok_fin, bt_cnt = jax.lax.while_loop(
                bt_cond, bt_body, (tr0, obj_tr0, dt_start, ok0, zero_i)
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

    Minimizes any smooth right-unitary-invariant real scalar objective `fun(U, *args)`
    over a single isometric frame `U` of shape `(..., N_sp, N)` or any JAX PyTree of
    real or complex isometric frames satisfying $U_k^\dagger U_k = I_{N_k}$.
    Pure `jax.lax.while_loop` implementation compatible with `jax.jit` and `jax.vmap`.

    Parameters
    ----------
    fun : callable
        Real-valued scalar objective `fun(U, *args)` used for energy evaluations and
        automatic differentiation (when `value_and_grad_fn` is `None`). May be `None`
        only if `value_and_grad_fn` is provided.
    U0 : Array or PyTree
        Initial isometric frame (or PyTree of frames), each leaf of shape
        `(..., N_sp, N)` (real or complex).
    *args
        Extra positional arguments forwarded to `fun`, `value_and_grad_fn`, and
        `preconditioner`.
    gtol : float, optional
        Convergence tolerance on $\max|G_R|$ where leaf $k$ of the Riemannian
        gradient with respect to $\sum_k w_k \operatorname{Re}\operatorname{tr}(A_k^\dagger B_k)$
        is $G_{R,k} = w_k^{-1}\big(G_k - U_k (U_k^\dagger G_k)\big)$.
    max_steps : int, optional
        Maximum number of accepted RCG iterations.
    preconditioner : callable, Array, or PyTree, optional
        Optional Riemannian inverse-Hessian preconditioner: either a callable
        `preconditioner(U, G_R, *args)` returning a PyTree matching `U`, or an array
        (or PyTree of arrays) of positive diagonal weights broadcastable to each leaf
        of `G_R` (or shape `(..., N_sp)`). Output is projected onto the tangent space
        $T_U \mathrm{Gr}$ and safeguarded for descent.
    alpha0 : float, optional
        Initial trial step size.
    alpha_max : float, optional
        Maximum allowed step size.
    value_and_grad_fn : callable, optional
        Optional custom `(value, grad) = value_and_grad_fn(U, *args)` following the
        `jax.value_and_grad` convention ($dE = \operatorname{Re}\sum_k \operatorname{tr}(g_k^{\mathsf{T}} dU_k)$,
        identical to the Euclidean gradient for real frames) to avoid reverse-mode AD
        overhead when analytic gradients are available.
    weights : float, Array, or PyTree, optional
        Optional positive scalar or PyTree of positive leaf weights $w_k$ defining
        the Riemannian metric $\sum_k w_k \operatorname{Re}\operatorname{tr}(A_k^\dagger B_k)$
        (e.g. `weights=(1.0, 2.0)` for $m = 0$ versus $\pm m$ radial angular-momentum
        shells). Defaults to unit weight $w_k = 1$ on every leaf.

    Returns
    -------
    Minimum
        `Minimum(x=U_opt, value=E_opt, gradient=max|G_R|, steps, converged)`.
    """
    if fun is None and value_and_grad_fn is None:
        raise ValueError("Provide at least one of `fun` or `value_and_grad_fn`.")

    U_init = jax.tree.map(jnp.asarray, U0)
    u_leaves, u_treedef = jax.tree.flatten(U_init)
    if not u_leaves:
        raise ValueError("U0 must contain at least one array leaf.")
    rdtype = jnp.result_type(*(leaf.real.dtype for leaf in u_leaves))
    tol_arr = jnp.asarray(gtol, dtype=rdtype)
    max_steps_arr = jnp.asarray(max_steps, dtype=jnp.int32)
    alpha0_arr = jnp.asarray(alpha0, dtype=rdtype)
    alpha_max_arr = jnp.asarray(alpha_max, dtype=rdtype)
    zero_r = jnp.asarray(0.0, dtype=rdtype)
    one_r = jnp.asarray(1.0, dtype=rdtype)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)

    if weights is None:
        w_leaves = [one_r] * len(u_leaves)
    elif isinstance(weights, (int, float)) or (
        isinstance(weights, jax.Array) and weights.ndim == 0 and len(u_leaves) > 1
    ):
        w_val = jnp.asarray(weights, dtype=rdtype)
        w_leaves = [w_val] * len(u_leaves)
    else:
        w_raw, w_treedef = jax.tree.flatten(weights)
        if w_treedef != u_treedef:
            raise ValueError(
                f"weights PyTree structure {w_treedef} does not match U0 {u_treedef}."
            )
        w_leaves = [jnp.asarray(w, dtype=rdtype) for w in w_raw]

    def _inner(A, B) -> Array:
        acc = zero_r
        for w, la, lb in zip(w_leaves, jax.tree.leaves(A), jax.tree.leaves(B), strict=True):
            acc = acc + w * jnp.asarray(jnp.real(jnp.sum(la.conj() * lb)), dtype=rdtype)
        return acc

    def _project_leaf(U_l: Array, Z_l: Array) -> Array:
        return Z_l - U_l @ (U_l.conj().mT @ Z_l)

    def _project(U, Z):
        return jax.tree.map(_project_leaf, U, Z)

    def _retract_tree(U, alpha_step: Array, D):
        return jax.tree.map(lambda u_l, d_l: retract_orthonormal(u_l + alpha_step * d_l), U, D)

    def _loss(U) -> Array:
        if fun is not None:
            return jnp.asarray(jnp.real(fun(U, *args)), dtype=rdtype)
        return jnp.asarray(jnp.real(value_and_grad_fn(U, *args)[0]), dtype=rdtype)

    if value_and_grad_fn is None:
        _vg = jax.value_and_grad(_loss)
    else:

        def _vg(U):
            return value_and_grad_fn(U, *args)

    def _eval(U):
        E, g_jax = _vg(U)
        # In JAX, df = Re sum(g_jax * dU) = Re<g_jax*, dU>, so the Euclidean
        # gradient wrt Re<A, B> = Re Tr(A† B) is g_jax.conj(), and the Riemannian
        # gradient wrt sum_k w_k Re Tr(A_k† B_k) divides leaf k by w_k.
        gr_leaves = [
            _project_leaf(u_l, jnp.asarray(g_l, dtype=u_l.dtype).conj()) / w
            for u_l, g_l, w in zip(
                jax.tree.leaves(U), jax.tree.leaves(g_jax), w_leaves, strict=True
            )
        ]
        return jnp.asarray(jnp.real(E), dtype=rdtype), jax.tree.unflatten(u_treedef, gr_leaves)

    def _apply_precond(U, G_R):
        if preconditioner is None:
            return G_R
        if callable(preconditioner):
            raw = preconditioner(U, G_R, *args)
        else:

            def _scale_leaf(u_l: Array, p_l, g_l: Array) -> Array:
                P = jnp.asarray(p_l)
                if P.ndim == u_l.ndim - 1:
                    P = P[..., :, None]
                return P * g_l

            raw = jax.tree.map(_scale_leaf, U, preconditioner, G_R)
        PG = jax.tree.map(
            lambda u_l, r_l: _project_leaf(u_l, jnp.asarray(r_l, dtype=u_l.dtype)),
            U,
            raw,
        )
        return _tree_where(_inner(G_R, PG) > zero_r, PG, G_R)

    E0, G0 = _eval(U_init)
    PG0 = _apply_precond(U_init, G0)

    def outer_cond(carry):
        _, _, G_R, _, _, _, _, _, step, active = carry
        res = jnp.asarray(dynamics.max_abs(G_R), dtype=rdtype)
        return active & (step < max_steps_arr) & (res > tol_arr) & jnp.isfinite(res)

    def outer_body(carry):
        U, E, G_R, PG, G_prev, PG_prev, D_prev, alpha, step, _ = carry

        # Transported Polak–Ribière+ beta (since U† PG = 0, <PG, T(G_prev)> == <PG, G_prev>)
        G_diff = jax.tree.map(lambda a, b: a - b, G_R, G_prev)
        num = _inner(PG, G_diff)
        den = _inner(PG_prev, G_prev)
        pos_den = den > jnp.asarray(1.0e-30, dtype=rdtype)
        safe_den = jnp.where(pos_den, den, one_r)
        use_cg = (step > zero_i) & ((step % 25) != zero_i) & pos_den
        beta = jnp.where(use_cg, jnp.maximum(zero_r, num / safe_den), zero_r)

        D_tr = _project(U, D_prev)
        neg_PG = jax.tree.map(lambda p: -p, PG)
        D = jax.tree.map(lambda npg, dt: npg + beta * dt, neg_PG, D_tr)
        g0 = _inner(G_R, D)
        neg_pg_g = -_inner(G_R, PG)
        is_descent = g0 < zero_r
        D = _tree_where(is_descent, D, neg_PG)
        g0 = jnp.where(is_descent, g0, neg_pg_g)

        # Trial 0 evaluation (value + Riemannian gradient, reused when accepted)
        a1 = alpha
        U1 = _retract_tree(U, a1, D)
        E1, G1 = _eval(U1)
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
            U_try = _retract_tree(U, a_next, D)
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
        U_sec_pre = jax.tree.map(lambda u_l, d_l: u_l + a_sec * d_l, U, D)
        U_pre = _tree_where(use_secant, U_sec_pre, U_bt)

        def re_cond(st):
            return st[3]

        def re_body(st):
            U_in, _, _, _ = st
            U_eval = _tree_where(
                use_secant, jax.tree.map(retract_orthonormal, U_in), U_in
            )
            E_eval, G_eval = _eval(U_eval)
            return (U_eval, E_eval, G_eval, jnp.asarray(False))

        U_fin, E_fin, G_fin, _ = jax.lax.while_loop(
            re_cond,
            re_body,
            (_tree_where(need_eval, U_pre, U1), E1, G1, need_eval),
        )

        ok_all = (
            (ok1 | ok_bt | use_secant)
            & jnp.isfinite(E_fin)
            & _tree_all_finite(G_fin)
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
            _tree_where(ok_all, U_fin, U),
            jnp.where(ok_all, E_fin, E),
            _tree_where(ok_all, G_fin, G_R),
            _tree_where(ok_all, PG_fin, PG),
            _tree_where(ok_all, G_R, G_prev),
            _tree_where(ok_all, PG, PG_prev),
            _tree_where(ok_all, D, D_prev),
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
        jax.tree.map(jnp.zeros_like, U_init),
        alpha0_arr,
        zero_i,
        jnp.asarray(True),
    )
    U_out, E_out, G_out, _, _, _, _, _, step_out, _ = jax.lax.while_loop(
        outer_cond, outer_body, init_carry
    )
    res = jnp.asarray(dynamics.max_abs(G_out), dtype=rdtype)
    return Minimum(
        x=U_out,
        value=E_out,
        gradient=res,
        steps=step_out,
        converged=res <= tol_arr,
    )


# ---------------------------------------------------------------------------
# Linear Combination of Gaussian States (VarPro & Incremental Greedy FED)
# ---------------------------------------------------------------------------


def solve_generalized_eigen(
    H_mat: Array,
    S_mat: Array,
    *,
    rtol: float = 1.0e-10,
) -> tuple[Array, Array]:
    r"""Canonical-orthogonalized lowest eigenpair `(E_min, c_opt)` of $H c = E S c$.

    Handles Hermitian positive-semidefinite Gram matrices $S$ (including exact
    rank deficiency / duplicate branches) using static-shape null-space filtering
    (`s_k > rtol * s_max`) with spectral shifting of discarded directions above
    the physical spectrum, so the function is 100% `jax.jit` and `jax.vmap`
    compatible for both negative and positive ground-state energies.

    Returns `(E_min, c_opt)` normalized so $\operatorname{Re}(c_{\mathrm{opt}}^\dagger S c_{\mathrm{opt}}) = 1$.
    """
    dtype = jnp.result_type(H_mat, S_mat, jnp.float32)
    rdtype = jnp.finfo(dtype).dtype
    H = jnp.asarray(H_mat, dtype=dtype)
    S = jnp.asarray(S_mat, dtype=dtype)
    H = 0.5 * (H + H.conj().mT)
    S = 0.5 * (S + S.conj().mT)

    m = H.shape[-1]
    s_vals, U = jnp.linalg.eigh(S)
    tiny = jnp.asarray(1.0e-300 if rdtype == jnp.float64 else 1.0e-30, dtype=rdtype)
    s_max = jnp.maximum(s_vals[..., -1], tiny)
    keep = (s_vals > jnp.asarray(rtol, dtype=rdtype) * s_max[..., None]) | (
        jnp.arange(m) == (m - 1)
    )
    safe_s = jnp.where(keep, jnp.maximum(s_vals, tiny), jnp.ones_like(s_vals))
    inv_sqrt_s = jnp.where(keep, jax.lax.rsqrt(safe_s), jnp.zeros_like(s_vals))

    X = U * inv_sqrt_s[..., None, :]
    A = X.conj().mT @ H @ X
    A = 0.5 * (A + A.conj().mT)

    # Push discarded null-space directions strictly above the entire kept spectrum.
    a_frob = jnp.sqrt(jnp.sum(A.real * A.real + A.imag * A.imag, axis=(-2, -1)))
    shift = a_frob + jnp.asarray(10.0, dtype=rdtype)
    penalty = jnp.where(keep, jnp.zeros_like(s_vals), shift[..., None])
    eye = jnp.eye(m, dtype=dtype)
    A_shifted = A + penalty[..., :, None] * eye

    _, Y = jnp.linalg.eigh(A_shifted)
    y0 = Y[..., :, 0]
    c_raw = jnp.einsum("...ij,...j->...i", X, y0)
    Sc = jnp.einsum("...ij,...j->...i", S, c_raw)
    n2 = jnp.real(jnp.sum(c_raw.conj() * Sc, axis=-1))
    safe_n2 = jnp.where(n2 > tiny, n2, jnp.ones_like(n2))
    c_opt = c_raw * jax.lax.rsqrt(safe_n2)[..., None]
    Hc = jnp.einsum("...ij,...j->...i", H, c_opt)
    E_min = jnp.real(jnp.sum(c_opt.conj() * Hc, axis=-1))
    return E_min, c_opt


def _border_hermitian(M_prev: Array, col: Array, diag: Array) -> Array:
    r"""Extend `(k, k)` Hermitian matrix `M_prev` by column `col` (`<a|O|new>`) and diagonal `diag`."""
    dtype = jnp.result_type(M_prev, col, diag)
    M_p = jnp.asarray(M_prev, dtype=dtype)
    c = jnp.asarray(col, dtype=dtype)
    d = jnp.asarray(diag, dtype=dtype)
    top = jnp.concatenate((M_p, c[:, None]), axis=1)
    bot = jnp.concatenate((c.conj()[None, :], d[None, None]), axis=1)
    return jnp.concatenate((top, bot), axis=0)


def _prepare_lcgs_branches(H, coeffs: Array, branches):
    r"""Promote branch dtypes for `while_loop` invariance and project initial branches onto their manifold."""
    if isinstance(branches, BosonKet):
        rdtype = branches.state.Delta_R.dtype
        batch_shape = branches.state.Delta_R.shape[:-1]
        phase = jnp.broadcast_to(jnp.asarray(branches.phase, dtype=rdtype), batch_shape)
        return BosonKet(state=branches.state, phase=phase)

    need_complex = (
        jnp.iscomplexobj(coeffs)
        or any(jnp.iscomplexobj(x) for x in jax.tree.leaves(H))
        or any(jnp.iscomplexobj(x) for x in jax.tree.leaves(branches))
    )
    if isinstance(branches, (SlaterKet, SpinSlater, HFBKet)):
        if need_complex:
            branches = jax.tree.map(
                lambda x: x.astype(jnp.result_type(x, 1j), copy=False), branches
            )
        if isinstance(branches, SlaterKet):
            return SlaterKet(orbitals=_qr_orthonormalize(branches.orbitals))
        if isinstance(branches, SpinSlater):
            return SpinSlater(
                down=_qr_orthonormalize(branches.down),
                up=_qr_orthonormalize(branches.up),
            )
        U_p, V_p = _retract_hfb_uv(branches.U, branches.V)
        return HFBKet(U=U_p, V=V_p)
    return branches


def _lcgs_descent_and_slope(branches, grad, reorth_fn):
    r"""Project JAX Wirtinger gradient onto branch manifold tangent space and compute exact descent slope."""
    if reorth_fn is not None:
        v = jax.tree.map(
            lambda x, g: (-g.conj()).astype(x.dtype)
            if jnp.iscomplexobj(x)
            else (-jnp.real(g)).astype(x.dtype),
            branches,
            grad,
        )
        slope = sum(
            jnp.real(jnp.sum(g * lv))
            for g, lv in zip(jax.tree.leaves(grad), jax.tree.leaves(v), strict=True)
        )
        return v, slope

    if isinstance(branches, SlaterKet):
        U = branches.orbitals
        g_euc = grad.orbitals.conj() if jnp.iscomplexobj(U) else jnp.real(grad.orbitals)
        v_orb = -(g_euc - U @ (U.conj().mT @ g_euc)).astype(U.dtype)
        return SlaterKet(orbitals=v_orb), jnp.real(jnp.sum(grad.orbitals * v_orb))

    if isinstance(branches, SpinSlater):

        def _grass_desc(U, g):
            g_euc = g.conj() if jnp.iscomplexobj(U) else jnp.real(g)
            return -(g_euc - U @ (U.conj().mT @ g_euc)).astype(U.dtype)

        v_dn = _grass_desc(branches.down, grad.down)
        v_up = _grass_desc(branches.up, grad.up)
        slope = jnp.real(jnp.sum(grad.down * v_dn) + jnp.sum(grad.up * v_up))
        return SpinSlater(down=v_dn, up=v_up), slope

    if isinstance(branches, HFBKet):
        U, V = branches.U, branches.V
        n = U.shape[-1]
        gU = grad.U.conj() if jnp.iscomplexobj(U) else jnp.real(grad.U)
        gV = grad.V.conj() if jnp.iscomplexobj(V) else jnp.real(grad.V)
        W = jnp.concatenate(
            (jnp.concatenate((U, V.conj()), axis=-1), jnp.concatenate((V, U.conj()), axis=-1)),
            axis=-2,
        )
        GW = jnp.concatenate(
            (jnp.concatenate((gU, gV.conj()), axis=-1), jnp.concatenate((gV, gU.conj()), axis=-1)),
            axis=-2,
        )
        PG = 0.5 * (GW - W @ GW.conj().mT @ W)
        vU = (-PG[..., :n, :n]).astype(U.dtype)
        vV = (-PG[..., n:, :n]).astype(V.dtype)
        slope = jnp.real(jnp.sum(grad.U * vU) + jnp.sum(grad.V * vV))
        return HFBKet(U=vU, V=vV), slope

    if isinstance(branches, BosonKet):
        st, gst = branches.state, grad.state
        v_phase = (-jnp.real(grad.phase)).astype(branches.phase.dtype)
        v_delta = (-jnp.real(gst.Delta_R)).astype(st.Delta_R.dtype)
        if isinstance(st, Coherent):
            slope = jnp.real(jnp.sum(gst.Delta_R * v_delta) + jnp.sum(grad.phase * v_phase))
            return BosonKet(state=Coherent(v_delta), phase=v_phase), slope
        if isinstance(st, BosonGaussian):
            gG = jnp.real(gst.Gamma_b)
            h_b = 2.0 * (gG + gG.mT)
            v_G = bosons.imaginary_time_rhs(st.Gamma_b, h_b).astype(st.Gamma_b.dtype)
            slope = jnp.real(
                jnp.sum(gst.Delta_R * v_delta)
                + jnp.sum(gst.Gamma_b * v_G)
                + jnp.sum(grad.phase * v_phase)
            )
            return BosonKet(state=BosonGaussian(v_delta, v_G), phase=v_phase), slope

    v = jax.tree.map(
        lambda x, g: (-g.conj()).astype(x.dtype)
        if jnp.iscomplexobj(x)
        else (-jnp.real(g)).astype(x.dtype),
        branches,
        grad,
    )
    slope = sum(
        jnp.real(jnp.sum(g * lv))
        for g, lv in zip(jax.tree.leaves(grad), jax.tree.leaves(v), strict=True)
    )
    return v, slope


def _lcgs_retract(branches, v, step: Array, reorth_fn):
    r"""Retract updated LCGS branch(es) back onto their exact physical manifold."""
    if reorth_fn is not None:
        moved = jax.tree.map(lambda x, dv: (x + step * dv).astype(x.dtype), branches, v)
        return reorth_fn(moved)

    if isinstance(branches, SlaterKet):
        return SlaterKet(
            orbitals=_qr_orthonormalize(branches.orbitals + step * v.orbitals).astype(
                branches.orbitals.dtype
            )
        )

    if isinstance(branches, SpinSlater):
        return SpinSlater(
            down=_qr_orthonormalize(branches.down + step * v.down).astype(branches.down.dtype),
            up=_qr_orthonormalize(branches.up + step * v.up).astype(branches.up.dtype),
        )

    if isinstance(branches, HFBKet):
        U_p, V_p = _retract_hfb_uv(branches.U + step * v.U, branches.V + step * v.V)
        return HFBKet(U=U_p.astype(branches.U.dtype), V=V_p.astype(branches.V.dtype))

    if isinstance(branches, BosonKet):
        st, vst = branches.state, v.state
        phase_n = (branches.phase + step * v.phase).astype(branches.phase.dtype)
        delta_n = (st.Delta_R + step * vst.Delta_R).astype(st.Delta_R.dtype)
        if isinstance(st, Coherent):
            return BosonKet(state=Coherent(delta_n), phase=phase_n)
        if isinstance(st, BosonGaussian):
            G_n = symplectic_boson_retract(st.Gamma_b, vst.Gamma_b, step).astype(st.Gamma_b.dtype)
            return BosonKet(state=BosonGaussian(delta_n, G_n), phase=phase_n)

    return jax.tree.map(lambda x, dv: (x + step * dv).astype(x.dtype), branches, v)


def _perturb_branch(branch, key: Array, scale: float = 0.25):
    r"""Generate a deterministic, manifold-retracted perturbed branch seed for greedy FED growth."""
    leaves, treedef = jax.tree.flatten(branch)
    keys = jax.random.split(key, len(leaves))
    perturbed = []
    for leaf, k in zip(leaves, keys, strict=True):
        if jnp.iscomplexobj(leaf):
            kr, ki = jax.random.split(k)
            rdtype = leaf.real.dtype
            noise = (
                jax.random.normal(kr, leaf.shape, dtype=rdtype)
                + 1j * jax.random.normal(ki, leaf.shape, dtype=rdtype)
            ) * (scale / jnp.sqrt(2.0))
        else:
            noise = jax.random.normal(k, leaf.shape, dtype=leaf.dtype) * scale
        perturbed.append(leaf + noise.astype(leaf.dtype))
    cand = jax.tree.unflatten(treedef, perturbed)
    if isinstance(branch, BosonKet) and isinstance(branch.state, BosonGaussian):
        dG = cand.state.Gamma_b - branch.state.Gamma_b
        dG = 0.5 * (dG + dG.mT)
        G_new = symplectic_boson_retract(branch.state.Gamma_b, dG, jnp.asarray(1.0, dtype=dG.dtype))
        return BosonKet(state=BosonGaussian(cand.state.Delta_R, G_new), phase=cand.phase)
    return _lcgs_retract(cand, jax.tree.map(jnp.zeros_like, cand), jnp.asarray(0.0), None)


def _lcgs_bb_minimize(
    energy_fn,
    val_grad_fn,
    retract_fn,
    x0,
    *,
    tol: float,
    max_steps: int,
    alpha0: float,
) -> Minimum:
    r"""Compact monotone Riemannian Barzilai–Borwein loop with minimal XLA graph duplication."""
    E0_raw, v0, slope0_raw = val_grad_fn(x0)
    rdtype = E0_raw.real.dtype
    E0 = jnp.asarray(jnp.real(E0_raw), dtype=rdtype)
    slope0 = jnp.asarray(jnp.real(slope0_raw), dtype=rdtype)
    tol_arr = jnp.asarray(tol, dtype=rdtype)
    max_steps_arr = jnp.asarray(max_steps, dtype=jnp.int32)
    alpha0_arr = jnp.asarray(alpha0, dtype=rdtype)
    alpha_min_arr = jnp.asarray(1.0e-5, dtype=rdtype)
    alpha_max_arr = jnp.asarray(8.0, dtype=rdtype)
    zero_r = jnp.asarray(0.0, dtype=rdtype)
    one_r = jnp.asarray(1.0, dtype=rdtype)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    c1 = jnp.asarray(1.0e-4, dtype=rdtype)

    def _inner(a, b) -> Array:
        acc = zero_r
        for la, lb in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            acc = acc + jnp.asarray(jnp.real(jnp.sum(la.conj() * lb)), dtype=rdtype)
        return acc

    def outer_cond(carry):
        _, _, v, _, _, _, _, _, step, active = carry
        res = jnp.asarray(dynamics.max_abs(v), dtype=rdtype)
        return active & (step < max_steps_arr) & (res > tol_arr) & jnp.isfinite(res)

    def outer_body(carry):
        x, E, v, slope, prev_x, prev_v, has_prev, alpha, step, _ = carry
        s = jax.tree.map(lambda a, b: a - b, x, prev_x)
        y = jax.tree.map(lambda a, b: a - b, prev_v, v)
        sy = _inner(s, y)
        ss = _inner(s, s)
        yy = _inner(y, y)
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
        alpha_try = jnp.where(has_prev, jnp.where(pos_sy, bb_clipped, alpha_grow), alpha)

        v_norm_sq = _inner(v, v)
        slope_v = jnp.where(slope < zero_r, slope, -v_norm_sq)

        def ls_cond(ls):
            _, _, _, ok, tries = ls
            return (~ok) & (tries < 24)

        def ls_body(ls):
            a_cur, _, _, _, tries = ls
            xn = retract_fn(x, v, a_cur)
            En = jnp.asarray(jnp.real(energy_fn(xn)), dtype=rdtype)
            ok_n = jnp.isfinite(En) & ((En <= E + c1 * a_cur * slope_v) | (En < E))
            a_next = jnp.where(ok_n, a_cur, a_cur * jnp.asarray(0.45, dtype=rdtype))
            return (a_next, xn, En, ok_n, tries + one_i)

        a_acc, xn, En, ok_ls, _ = jax.lax.while_loop(
            ls_cond, ls_body, (alpha_try, x, E, jnp.asarray(False), zero_i)
        )

        x_eval = _tree_where(ok_ls, xn, x)
        En_vg, vn, sn_raw = val_grad_fn(x_eval)
        En_use = jnp.where(ok_ls, jnp.asarray(jnp.real(En_vg), dtype=rdtype), E)
        sn = jnp.asarray(jnp.real(sn_raw), dtype=rdtype)
        ok_all = ok_ls & _tree_all_finite(vn) & jnp.isfinite(sn) & jnp.isfinite(En_use)
        alpha_next = jnp.minimum(a_acc * jnp.asarray(1.25, dtype=rdtype), alpha_max_arr)

        return (
            _tree_where(ok_all, x_eval, x),
            jnp.where(ok_all, En_use, E),
            _tree_where(ok_all, vn, v),
            jnp.where(ok_all, sn, slope),
            _tree_where(ok_all, x, prev_x),
            _tree_where(ok_all, v, prev_v),
            jnp.where(ok_all, jnp.asarray(True), has_prev),
            jnp.where(ok_all, alpha_next, alpha),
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
        alpha0_arr,
        zero_i,
        jnp.asarray(True),
    )
    x_out, E_out, v_out, _, _, _, _, _, step_out, _ = jax.lax.while_loop(
        outer_cond, outer_body, init_carry
    )
    res = jnp.asarray(dynamics.max_abs(v_out), dtype=rdtype)
    return Minimum(
        x=x_out,
        value=E_out,
        gradient=res,
        steps=step_out,
        converged=res <= tol_arr,
    )


def _small_unitary_rotation(
    n: int, key: Array, dtype: jnp.dtype, scale: float
) -> Array:
    r"""Build a random unitary/orthogonal Cayley rotation $Q = (I - \frac{1}{2}A)^{-1}(I + \frac{1}{2}A)$ with $\|Q - I\|_F \approx \mathrm{scale}$."""
    if n <= 1:
        return jnp.eye(n, dtype=dtype)
    rdtype = jnp.finfo(dtype).dtype
    if jnp.iscomplexobj(jnp.zeros((), dtype=dtype)):
        kr, ki = jax.random.split(key)
        G = (
            jax.random.normal(kr, (n, n), dtype=rdtype)
            + 1j * jax.random.normal(ki, (n, n), dtype=rdtype)
        ).astype(dtype)
        A = G - G.conj().T
    else:
        G = jax.random.normal(key, (n, n), dtype=rdtype).astype(dtype)
        A = G - G.T
    norm_a = jnp.linalg.norm(A)
    safe_norm = jnp.where(norm_a > 0, norm_a, jnp.ones_like(norm_a))
    A_scaled = jnp.where(norm_a > 0, (jnp.asarray(scale, dtype=rdtype) / safe_norm) * A, A)
    return _cayley_unitary(A_scaled, jnp.asarray(1.0, dtype=rdtype)).astype(dtype)


def _unitary_perturb_branch(branch, key: Array, scale: float = 0.25):
    r"""Apply a manifold-preserving small unitary/orthogonal rotation $Q$ ($\|Q - I\|_F \approx \mathrm{scale}$) for Boutin–Bauer rank growth."""
    if isinstance(branch, SlaterKet):
        U = branch.orbitals
        Q = _small_unitary_rotation(U.shape[-2], key, U.dtype, scale)
        return SlaterKet(orbitals=_qr_orthonormalize((Q @ U).astype(U.dtype)))

    if isinstance(branch, SpinSlater):
        kd, ku = jax.random.split(key)
        s_spin = scale / (2.0**0.5)
        Qd = _small_unitary_rotation(branch.down.shape[-2], kd, branch.down.dtype, s_spin)
        Qu = _small_unitary_rotation(branch.up.shape[-2], ku, branch.up.dtype, s_spin)
        return SpinSlater(
            down=_qr_orthonormalize((Qd @ branch.down).astype(branch.down.dtype)),
            up=_qr_orthonormalize((Qu @ branch.up).astype(branch.up.dtype)),
        )

    if isinstance(branch, HFBKet):
        U, V = branch.U, branch.V
        n = U.shape[-1]
        dtype = U.dtype
        rdtype = jnp.finfo(dtype).dtype
        if jnp.iscomplexobj(U):
            kr, ki = jax.random.split(key)
            G = (
                jax.random.normal(kr, (2 * n, 2 * n), dtype=rdtype)
                + 1j * jax.random.normal(ki, (2 * n, 2 * n), dtype=rdtype)
            ).astype(dtype)
        else:
            G = jax.random.normal(key, (2 * n, 2 * n), dtype=rdtype).astype(dtype)
        Om = 0.5 * (G - G.conj().T)
        Om = 0.5 * (Om + jnp.roll(Om.conj(), (n, n), axis=(-2, -1)))
        norm_o = jnp.linalg.norm(Om)
        safe_norm = jnp.where(norm_o > 0, norm_o, jnp.ones_like(norm_o))
        Om = jnp.where(norm_o > 0, (jnp.asarray(scale, dtype=rdtype) / safe_norm) * Om, Om)
        Q = _cayley_unitary(Om, jnp.asarray(1.0, dtype=rdtype))
        col = jnp.concatenate((U, V), axis=-2)
        col_new = Q @ col
        U_p, V_p = _retract_hfb_uv(col_new[:n, :], col_new[n:, :])
        return HFBKet(U=U_p.astype(U.dtype), V=V_p.astype(V.dtype))

    if isinstance(branch, BosonKet):
        leaves, treedef = jax.tree.flatten(branch)
        keys = jax.random.split(key, len(leaves))
        raw = [jax.random.normal(k, leaf.shape, dtype=leaf.dtype) for leaf, k in zip(leaves, keys, strict=True)]
        tot_norm = jnp.sqrt(sum(jnp.sum(r * r) for r in raw))
        safe_norm = jnp.where(tot_norm > 0, tot_norm, jnp.ones_like(tot_norm))
        deltas = [r * (scale / safe_norm) for r in raw]
        cand = jax.tree.unflatten(treedef, [l + d for l, d in zip(leaves, deltas, strict=True)])
        if isinstance(branch.state, BosonGaussian):
            dG = cand.state.Gamma_b - branch.state.Gamma_b
            dG = 0.5 * (dG + dG.mT)
            G_new = symplectic_boson_retract(branch.state.Gamma_b, dG, jnp.asarray(1.0, dtype=dG.dtype))
            return BosonKet(state=BosonGaussian(cand.state.Delta_R, G_new), phase=cand.phase)
        return cand

    return _perturb_branch(branch, key, scale=scale)


def _boutin_bauer_phase(
    sh_matrix_fn,
    branches,
    *,
    tol: float,
    max_steps: int,
    rtol: float,
    lr: float,
    reorth_fn,
    bb_eps: float,
) -> Minimum:
    r"""Fixed-rank Boutin–Bauer decoupled orthogonal imaginary-time descent with amplitude preconditioning."""
    def _energy_fn(b):
        S_b, H_b = sh_matrix_fn(b)
        E_b, _ = solve_generalized_eigen(H_b, S_b, rtol=rtol)
        return E_b

    def _val_grad_fn(b):
        def _fwd(bb):
            S_b, H_b = sh_matrix_fn(bb)
            _, c_opt = solve_generalized_eigen(H_b, S_b, rtol=rtol)
            c_fixed = jax.lax.stop_gradient(c_opt)
            num = jnp.real(jnp.vdot(c_fixed, H_b @ c_fixed))
            den = jnp.real(jnp.vdot(c_fixed, S_b @ c_fixed))
            return num / den, c_fixed

        (val, c_fixed), grad = jax.value_and_grad(_fwd, has_aux=True)(b)
        v_raw, _ = _lcgs_descent_and_slope(b, grad, reorth_fn)
        c_abs2 = c_fixed.real * c_fixed.real + c_fixed.imag * c_fixed.imag
        c_scale = jnp.maximum(jnp.max(jnp.abs(c_fixed)), jnp.asarray(1.0, dtype=c_abs2.dtype))
        eps_eff = jnp.asarray(bb_eps, dtype=c_abs2.dtype) * c_scale
        w_mu = jax.lax.rsqrt(c_abs2 + eps_eff * eps_eff)
        v = jax.tree.map(
            lambda leaf: (
                leaf * w_mu.reshape((w_mu.shape[0],) + (1,) * (leaf.ndim - 1))
            ).astype(leaf.dtype),
            v_raw,
        )
        slope = sum(
            jnp.real(jnp.sum(g * lv))
            for g, lv in zip(jax.tree.leaves(grad), jax.tree.leaves(v), strict=True)
        )
        return val, v, slope

    return _lcgs_bb_minimize(
        _energy_fn,
        _val_grad_fn,
        lambda b, v, step: _lcgs_retract(b, v, step, reorth_fn),
        branches,
        tol=tol,
        max_steps=max_steps,
        alpha0=lr,
    )


def _minimize_lcgs_core(
    sh_matrix_fn,
    row_sh_fn,
    H,
    init: GaussianSum,
    *,
    strategy: str = "varpro",
    tol: float = 1.0e-8,
    max_steps: int = 200,
    rtol: float = 1.0e-10,
    lr: float = 0.05,
    reorth_fn=None,
    target_branches: int | None = None,
    freeze_init: bool = False,
    seed: int = 0,
    grow_every: int = 20,
    perturb_scale: float = 0.25,
    bb_eps: float = 1.0e-6,
) -> Minimum:
    r"""Shared LCGS optimization engine for unprojected and symmetry-projected `GaussianSum` states."""
    if strategy not in ("varpro", "greedy_fed", "boutin_bauer"):
        raise ValueError(
            f"Unsupported LCGS strategy {strategy!r}; "
            "expected 'varpro', 'greedy_fed', or 'boutin_bauer'."
        )

    branches0 = _prepare_lcgs_branches(H, init.coeffs, init.branches)

    if strategy == "varpro":

        def _energy_fn(b):
            S_b, H_b = sh_matrix_fn(b)
            E_b, _ = solve_generalized_eigen(H_b, S_b, rtol=rtol)
            return E_b

        def _val_grad_fn(b):
            def _fwd(bb):
                S_b, H_b = sh_matrix_fn(bb)
                _, c_opt = solve_generalized_eigen(H_b, S_b, rtol=rtol)
                c_fixed = jax.lax.stop_gradient(c_opt)
                num = jnp.real(jnp.vdot(c_fixed, H_b @ c_fixed))
                den = jnp.real(jnp.vdot(c_fixed, S_b @ c_fixed))
                return num / den

            val, grad = jax.value_and_grad(_fwd)(b)
            v, slope = _lcgs_descent_and_slope(b, grad, reorth_fn)
            return val, v, slope

        sol = _lcgs_bb_minimize(
            _energy_fn,
            _val_grad_fn,
            lambda b, v, step: _lcgs_retract(b, v, step, reorth_fn),
            branches0,
            tol=tol,
            max_steps=max_steps,
            alpha0=lr,
        )
        S_fin, H_fin = sh_matrix_fn(sol.x)
        E_fin, c_fin = solve_generalized_eigen(H_fin, S_fin, rtol=rtol)
        return Minimum(
            x=GaussianSum(coeffs=c_fin, branches=sol.x),
            value=E_fin,
            gradient=sol.gradient,
            steps=sol.steps,
            converged=sol.converged,
        )

    if strategy == "boutin_bauer":
        m_init = init.n_branches
        m_target = m_init if target_branches is None else int(target_branches)
        if m_target < m_init:
            raise ValueError(
                f"boutin_bauer requires target_branches ({m_target}) >= init.n_branches ({m_init})."
            )
        if m_target == m_init:
            sol = _boutin_bauer_phase(
                sh_matrix_fn,
                branches0,
                tol=tol,
                max_steps=max_steps,
                rtol=rtol,
                lr=lr,
                reorth_fn=reorth_fn,
                bb_eps=bb_eps,
            )
            S_fin, H_fin = sh_matrix_fn(sol.x)
            E_fin, c_fin = solve_generalized_eigen(H_fin, S_fin, rtol=rtol)
            return Minimum(
                x=GaussianSum(coeffs=c_fin, branches=sol.x),
                value=E_fin,
                gradient=sol.gradient,
                steps=sol.steps,
                converged=sol.converged,
            )

        # Gradual rank growth R -> R + 1 every grow_every steps (Boutin & Bauer Sec. III.C)
        grow_steps = max(1, int(grow_every))
        sol_cur = _boutin_bauer_phase(
            sh_matrix_fn,
            branches0,
            tol=tol,
            max_steps=grow_steps,
            rtol=rtol,
            lr=lr,
            reorth_fn=reorth_fn,
            bb_eps=bb_eps,
        )
        cur_branches = sol_cur.x
        total_steps = sol_cur.steps
        last_grad = sol_cur.gradient
        last_conv = sol_cur.converged

        for r in range(m_init, m_target):
            S_r, H_r = sh_matrix_fn(cur_branches)
            _, c_r = solve_generalized_eigen(H_r, S_r, rtol=rtol)
            idx_max = jnp.argmax(jnp.abs(c_r))
            parent = jax.tree.map(lambda x: x[idx_max], cur_branches)
            new_branch = _unitary_perturb_branch(
                parent, jax.random.PRNGKey(seed + r), scale=perturb_scale
            )
            cur_branches = jax.tree.map(
                lambda x, y: jnp.concatenate((x, y[None, ...]), axis=0),
                cur_branches,
                new_branch,
            )
            stage_steps = max_steps if (r + 1 == m_target) else grow_steps
            sol_r = _boutin_bauer_phase(
                sh_matrix_fn,
                cur_branches,
                tol=tol,
                max_steps=stage_steps,
                rtol=rtol,
                lr=lr,
                reorth_fn=reorth_fn,
                bb_eps=bb_eps,
            )
            cur_branches = sol_r.x
            total_steps = total_steps + sol_r.steps
            last_grad = sol_r.gradient
            last_conv = sol_r.converged

        S_fin, H_fin = sh_matrix_fn(cur_branches)
        E_fin, c_fin = solve_generalized_eigen(H_fin, S_fin, rtol=rtol)
        return Minimum(
            x=GaussianSum(coeffs=c_fin, branches=cur_branches),
            value=E_fin,
            gradient=last_grad,
            steps=total_steps,
            converged=last_conv,
        )

    # strategy == "greedy_fed": incremental O(M N^3) single-row/column growth
    m_init = init.n_branches
    m_target = m_init if target_branches is None else int(target_branches)
    if m_target < 1:
        raise ValueError(f"target_branches must be >= 1, got {m_target}.")

    if freeze_init and m_init <= m_target:
        S_cur, H_cur = sh_matrix_fn(branches0)
        acc_branches = [jax.tree.map(lambda x, i=idx: x[i], branches0) for idx in range(m_init)]
        start_k = m_init
        total_steps = jnp.asarray(0, dtype=jnp.int32)
        last_grad = jnp.asarray(0.0, dtype=S_cur.real.dtype)
        last_conv = jnp.asarray(True)
    else:
        b0_init = jax.tree.map(lambda x: x[0], branches0)

        def _single_energy(b):
            b1 = jax.tree.map(lambda x: x[None, ...], b)
            s1, h1 = sh_matrix_fn(b1)
            return jnp.real(h1[0, 0] / s1[0, 0])

        def _single_vg(b):
            val, grad = jax.value_and_grad(_single_energy)(b)
            v, slope = _lcgs_descent_and_slope(b, grad, reorth_fn)
            return val, v, slope

        sol0 = _lcgs_bb_minimize(
            _single_energy,
            _single_vg,
            lambda b, v, step: _lcgs_retract(b, v, step, reorth_fn),
            b0_init,
            tol=tol,
            max_steps=max_steps,
            alpha0=lr,
        )
        b0_opt = sol0.x
        S_cur, H_cur = sh_matrix_fn(jax.tree.map(lambda x: x[None, ...], b0_opt))
        acc_branches = [b0_opt]
        start_k = 1
        total_steps = sol0.steps
        last_grad = sol0.gradient
        last_conv = sol0.converged

    for k in range(start_k, m_target):
        prev_branches = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *acc_branches)
        if k < m_init:
            bk_init = jax.tree.map(lambda x: x[k], branches0)
        else:
            bk_init = _perturb_branch(acc_branches[-1], jax.random.PRNGKey(seed + k))

        S_prev_fixed = S_cur
        H_prev_fixed = H_cur

        def _aug_matrices(b_new, pb=prev_branches, sp=S_prev_fixed, hp=H_prev_fixed):
            s_vec, h_vec, s_diag, h_diag = row_sh_fn(pb, b_new)
            return _border_hermitian(sp, s_vec, s_diag), _border_hermitian(hp, h_vec, h_diag)

        def _aug_energy(b_new, aug=_aug_matrices):
            S_a, H_a = aug(b_new)
            E_a, _ = solve_generalized_eigen(H_a, S_a, rtol=rtol)
            return E_a

        def _aug_vg(b_new, aug=_aug_matrices):
            def _fwd(bn):
                S_a, H_a = aug(bn)
                _, c_opt = solve_generalized_eigen(H_a, S_a, rtol=rtol)
                c_fixed = jax.lax.stop_gradient(c_opt)
                num = jnp.real(jnp.vdot(c_fixed, H_a @ c_fixed))
                den = jnp.real(jnp.vdot(c_fixed, S_a @ c_fixed))
                return num / den

            val, grad = jax.value_and_grad(_fwd)(b_new)
            v, slope = _lcgs_descent_and_slope(b_new, grad, reorth_fn)
            return val, v, slope

        sol_k = _lcgs_bb_minimize(
            _aug_energy,
            _aug_vg,
            lambda b, v, step: _lcgs_retract(b, v, step, reorth_fn),
            bk_init,
            tol=tol,
            max_steps=max_steps,
            alpha0=lr,
        )
        acc_branches.append(sol_k.x)
        S_cur, H_cur = _aug_matrices(sol_k.x)
        total_steps = total_steps + sol_k.steps
        last_grad = sol_k.gradient
        last_conv = sol_k.converged

    final_branches = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *acc_branches)
    E_fin, c_fin = solve_generalized_eigen(H_cur, S_cur, rtol=rtol)
    return Minimum(
        x=GaussianSum(coeffs=c_fin, branches=final_branches),
        value=E_fin,
        gradient=last_grad,
        steps=total_steps,
        converged=last_conv,
    )


def minimize_gaussian_sum(
    H,
    init: GaussianSum,
    *,
    strategy: str = "varpro",
    tol: float = 1.0e-8,
    max_steps: int = 200,
    rtol: float = 1.0e-10,
    lr: float = 0.05,
    reorth_fn=None,
    target_branches: int | None = None,
    freeze_init: bool = False,
    seed: int = 0,
    grow_every: int = 20,
    perturb_scale: float = 0.25,
    bb_eps: float = 1.0e-6,
    chunk_size: int | None = None,
) -> Minimum:
    r"""Variationally minimize $\langle \Psi | H | \Psi \rangle / \langle \Psi | \Psi \rangle$ for a `GaussianSum`.

    Supports three exact, manifold-preserving optimization strategies:

    - **`strategy="varpro"` (Golub–Pereyra Variable Projection):**
      Eliminates linear superposition weights $c^*(B)$ at every step via
      `solve_generalized_eigen` and evaluates the exact envelope-theorem /
      Hellmann–Feynman branch gradient with `c_fixed = jax.lax.stop_gradient(c_opt)`
      (zero differentiation through `eigh`), driving monotone Riemannian Barzilai–Borwein
      descent with exact manifold retractions for `SlaterKet`, `SpinSlater`, `HFBKet`,
      and `BosonKet`.
    - **`strategy="greedy_fed"` (Incremental $O(M N^3)$ Growth):**
      Builds the superposition branch-by-branch ($1 \to 2 \to \dots \to M$), holding
      previous branches and their cached `(S_prev, H_prev)` fixed while optimizing only
      the newly added branch via $O(M)$ `row_matrix_elements` updates. Pass
      `freeze_init=True` with `target_branches > init.n_branches` to keep already-optimized
      branches of `init` fixed and append only the new branches.
    - **`strategy="boutin_bauer"` (Boutin & Bauer `arXiv:2105.01088` Sec. III):**
      Alternates exact $H c = E S c$ subspace diagonalization with decoupled orthogonal
      imaginary-time Riemannian updates preconditioned by $w_\mu = 1 / \sqrt{|c_\mu|^2 + \epsilon^2}$
      (smooth even through $S_{\alpha\beta} = 0$) and monotone energy backtracking. When
      `target_branches > init.n_branches`, grows rank $R \to R + 1$ every `grow_every`
      steps by applying a small unitary/orthogonal rotation $Q$ ($\|Q - I\|_F \approx \mathrm{perturb\_scale}$)
      to the highest-amplitude branch, followed by `max_steps` final refinement steps.

    Returns `Minimum(x=GaussianSum, value=E_min, gradient, steps, converged)`.
    """
    from .operator.contraction import (
        _overlap_and_matrix_element,
        hamiltonian_matrix,
        row_matrix_elements,
    )

    c_dtype = init.coeffs.dtype

    def _sh_matrix_fn(b):
        m = int(jax.tree.leaves(b)[0].shape[0])
        return hamiltonian_matrix(
            H, GaussianSum(coeffs=jnp.ones((m,), dtype=c_dtype), branches=b), chunk_size=chunk_size
        )

    def _row_sh_fn(prev_b, new_b):
        k = int(jax.tree.leaves(prev_b)[0].shape[0])
        ps = GaussianSum(coeffs=jnp.ones((k,), dtype=c_dtype), branches=prev_b)
        s_vec, h_vec = row_matrix_elements(H, ps, new_b)
        s_diag, h_diag = _overlap_and_matrix_element(H, new_b, new_b)
        return s_vec, h_vec, s_diag, h_diag

    return _minimize_lcgs_core(
        _sh_matrix_fn,
        _row_sh_fn,
        H,
        init,
        strategy=strategy,
        tol=tol,
        max_steps=max_steps,
        rtol=rtol,
        lr=lr,
        reorth_fn=reorth_fn,
        target_branches=target_branches,
        freeze_init=freeze_init,
        seed=seed,
        grow_every=grow_every,
        perturb_scale=perturb_scale,
        bb_eps=bb_eps,
    )


def minimize_projected_gaussian_sum(
    H,
    init: GaussianSum,
    perms: Array,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
    strategy: str = "varpro",
    tol: float = 1.0e-8,
    max_steps: int = 200,
    rtol: float = 1.0e-10,
    lr: float = 0.05,
    reorth_fn=None,
    target_branches: int | None = None,
    freeze_init: bool = False,
    seed: int = 0,
    grow_every: int = 20,
    perturb_scale: float = 0.25,
    bb_eps: float = 1.0e-6,
    chunk_size: int | None = None,
) -> Minimum:
    r"""Symmetry-projected variation-after-projection (VAP) minimizer for $\hat{P}_G \sum_{a=1}^M c_a |\phi_a\rangle$.

    Optimizes both linear coefficients and Gaussian branches directly under the exact $O(M^2 Q)$
    symmetry projector $\hat{P}_G = \sum_{q=1}^Q \tilde{w}_q \hat{U}(g_q)$ (with optional
    spin-singlet inversion `spin_flip=True` for `SpinSlater` or $2N$-mode `SlaterKet`).
    Supports all three LCGS strategies: `"varpro"`, `"greedy_fed"`, and `"boutin_bauer"`.

    Returns `Minimum(x=GaussianSum, value=E_min, gradient, steps, converged)` where `x.coeffs`
    is normalized in the projected Gram metric ($c^\dagger S^{\mathrm{proj}} c = 1$).
    """
    from .operator.contraction import (
        projected_hamiltonian_matrix,
        projected_row_matrix_elements,
    )

    p_arr = jnp.asarray(perms, dtype=jnp.int32)
    c_dtype = init.coeffs.dtype

    def _sh_matrix_fn(b):
        m = int(jax.tree.leaves(b)[0].shape[0])
        return projected_hamiltonian_matrix(
            H,
            GaussianSum(coeffs=jnp.ones((m,), dtype=c_dtype), branches=b),
            p_arr,
            weights=weights,
            spin_flip=spin_flip,
            chunk_size=chunk_size,
        )

    def _row_sh_fn(prev_b, new_b):
        k = int(jax.tree.leaves(prev_b)[0].shape[0])
        ps = GaussianSum(coeffs=jnp.ones((k,), dtype=c_dtype), branches=prev_b)
        return projected_row_matrix_elements(
            H,
            ps,
            new_b,
            p_arr,
            weights=weights,
            spin_flip=spin_flip,
        )

    return _minimize_lcgs_core(
        _sh_matrix_fn,
        _row_sh_fn,
        H,
        init,
        strategy=strategy,
        tol=tol,
        max_steps=max_steps,
        rtol=rtol,
        lr=lr,
        reorth_fn=reorth_fn,
        target_branches=target_branches,
        freeze_init=freeze_init,
        seed=seed,
        grow_every=grow_every,
        perturb_scale=perturb_scale,
        bb_eps=bb_eps,
    )


def minimize_gaussian_mixture(
    H,
    init: GaussianMixture,
    T: float | Array,
    *,
    objective: str = "vn",
    tol: float = 1.0e-8,
    max_steps: int = 200,
    lr: float = 0.25,
    chunk_size: int | None = None,
) -> Minimum:
    r"""Variationally minimize canonical free energy $F(T) = E - T S(\rho)$ for a `GaussianMixture`.

    Supports von Neumann entropy (`objective="vn"`) and Rényi-2 entropy (`objective="renyi2"`)
    via monotone Riemannian Barzilai–Borwein descent over softmax logits and Gaussian branch
    manifolds. Compatible with `jax.jit` and `jax.vmap` over temperatures `T`.
    """
    if objective not in ("vn", "renyi2"):
        raise ValueError(f"Unsupported objective {objective!r}; expected 'vn' or 'renyi2'.")

    T_val = jnp.asarray(T, dtype=init.logits.dtype)
    branches0 = _prepare_lcgs_branches(H, init.logits, init.branches)
    init_clean = GaussianMixture(logits=init.logits - jnp.max(init.logits), branches=branches0)

    def obj_fn(m: GaussianMixture):
        E = m.expect(H)
        S = (
            m.entropy(chunk_size=chunk_size)
            if objective == "vn"
            else m.renyi2_entropy(chunk_size=chunk_size)
        )
        return jnp.real(E - T_val * S)

    def vg_fn(m: GaussianMixture):
        val, g = jax.value_and_grad(obj_fn)(m)
        v_logits = (-jnp.real(g.logits)).astype(m.logits.dtype)
        v_logits = v_logits - jnp.mean(v_logits)
        v_br, sl_br = _lcgs_descent_and_slope(m.branches, g.branches, None)
        slope = jnp.real(jnp.sum(g.logits * v_logits)) + sl_br
        return val, GaussianMixture(logits=v_logits, branches=v_br), slope

    def ret_fn(m: GaussianMixture, v: GaussianMixture, step):
        nl = m.logits + step * v.logits
        nl = nl - jnp.max(nl)
        nb = _lcgs_retract(m.branches, v.branches, step, None)
        return GaussianMixture(logits=nl, branches=nb)

    return _lcgs_bb_minimize(
        obj_fn, vg_fn, ret_fn, init_clean, tol=tol, max_steps=max_steps, alpha0=lr
    )
