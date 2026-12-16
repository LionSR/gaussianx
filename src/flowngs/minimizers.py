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
    """Re-project a nearly pure `FermionGaussian` onto the exact projector manifold ``Γ² = Γ``."""
    G = state.Gamma_f
    n = G.shape[-1] // 2
    G = 0.5 * (G + G.conj().mT)
    G_ph = jnp.eye(2 * n, dtype=G.dtype) - jnp.roll(G.conj(), (n, n), axis=(0, 1))
    G = 0.5 * (G + G_ph)
    _, U = jnp.linalg.eigh(G)
    U_top = U[:, n:]
    G_proj = U_top @ U_top.conj().mT
    if not jnp.iscomplexobj(state.Gamma_f):
        G_proj = G_proj.real
    return FermionGaussian(G_proj)


def _cayley_unitary(K: Array, alpha: float | Array) -> Array:
    eye = jnp.eye(K.shape[-1], dtype=K.dtype)
    half = (0.5 * alpha) * K
    return jnp.linalg.solve(eye - half, eye + half)


@jax.jit
def _normal_val_and_grad(C_mat: Array, H) -> tuple[Array, Array]:
    return jax.value_and_grad(lambda c: H.energy(FermionGaussian.from_density(c)))(C_mat)


@jax.jit
def _normal_riemann_grad(C_mat: Array, grad_mat: Array) -> tuple[Array, Array, Array]:
    g = grad_mat.conj()
    g = 0.5 * (g + g.conj().T)
    h = -g
    K = h @ C_mat - C_mat @ h
    K = 0.5 * (K - K.conj().T)
    G_tan = K @ C_mat - C_mat @ K
    slope = jnp.real(jnp.sum(grad_mat * G_tan))
    return K, G_tan, slope


@jax.jit
def _normal_cayley_step(C_mat: Array, K_mat: Array, alpha: Array, polish: bool = False) -> Array:
    U = _cayley_unitary(K_mat, alpha)
    Cn = U @ C_mat @ U.conj().T
    Cn = 0.5 * (Cn + Cn.conj().T)
    if polish:
        C2 = Cn @ Cn
        Cn = 3.0 * C2 - 2.0 * (C2 @ Cn)
    return Cn.real if not jnp.iscomplexobj(C_mat) else Cn


@jax.jit
def _paired_val_and_tangent(G: Array, H) -> tuple[Array, Array, Array, Array]:
    def _loss(G_):
        return H.energy(FermionGaussian(G_))

    E, g = jax.value_and_grad(_loss)(G)
    h_f = fermion_field(FermionGaussian(g))
    V = fermions.imaginary_time_rhs(G, h_f)
    K = h_f @ G - G @ h_f
    slope = jnp.real(jnp.sum(g * V))
    return E, V, K, slope


@jax.jit
def _paired_cayley_step(G: Array, K: Array, alpha: Array) -> Array:
    n2 = K.shape[0]
    n = n2 // 2
    eye = jnp.eye(n2, dtype=K.dtype)
    K_sym = 0.5 * (K - K.conj().mT)
    K_sym = 0.5 * (K_sym + jnp.roll(K_sym.conj(), (n, n), axis=(0, 1)))
    U = _cayley_unitary(K_sym, alpha)
    G_new = U @ G @ U.conj().mT
    G_new = 0.5 * (G_new + G_new.conj().mT)
    G_new = 0.5 * (G_new + (eye - jnp.roll(G_new.conj(), (n, n), axis=(0, 1))))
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
    """Riemannian Barzilai–Borwein descent along connected Cayley geodesics on `FermionGaussian`.

    Strictly preserves purity ``Γ² = Γ``, particle–hole symmetry, and fermion parity
    ``(-1)^N`` (plus exact particle number when ``normal_only=True``) at arbitrary step
    sizes, converging 10×–100× faster than fixed-step RK4 imaginary-time flow on stiff
    interacting chains (LGT, Kondo, Anderson, attractive Hubbard).

    Returns ``Minimum(x=FermionGaussian, value=E, gradient=max|V|, steps, converged)``.
    """
    is_real = (
        not jnp.iscomplexobj(init.Gamma_f)
        and not getattr(H, "complex_frame", False)
        and not any(jnp.iscomplexobj(leaf) for leaf in jax.tree.leaves(H))
    )
    if normal_only:
        C0 = init.density_matrix
        X = C0 if is_real or jnp.iscomplexobj(C0) else C0.astype(jnp.result_type(C0, 1j))
        E, grad = _normal_val_and_grad(X, H)
        K, V, slope = _normal_riemann_grad(X, grad)
    else:
        G0 = init.Gamma_f
        X = G0 if is_real or jnp.iscomplexobj(G0) else G0.astype(jnp.result_type(G0, 1j))
        E, V, K, slope = _paired_val_and_tangent(X, H)

    E_val = float(E)
    e_hist = [E_val]
    alpha = float(alpha0)
    prev_X: Array | None = None
    prev_V: Array | None = None
    rdtype = X.real.dtype

    def _eval(X_cand: Array):
        if normal_only:
            En, gn = _normal_val_and_grad(X_cand, H)
            Kn, Vn, sn = _normal_riemann_grad(X_cand, gn)
            return En, Vn, Kn, sn
        return _paired_val_and_tangent(X_cand, H)

    def _step(X_cur: Array, K_cur: Array, a_val: float) -> Array:
        a_arr = jnp.asarray(a_val, dtype=rdtype)
        if normal_only:
            return _normal_cayley_step(X_cur, K_cur, a_arr)
        return _paired_cayley_step(X_cur, K_cur, a_arr)

    res = float(jnp.max(jnp.abs(V)))
    steps_taken = 0
    for step in range(max_steps):
        res = float(jnp.max(jnp.abs(V)))
        if res <= tol:
            steps_taken = step
            break

        if prev_X is not None and prev_V is not None:
            S = X - prev_X
            Y = prev_V - V
            sy = float(jnp.real(jnp.sum(S.conj() * Y)))
            if sy > 1.0e-18:
                if step % 2 == 1:
                    ss = float(jnp.real(jnp.sum(S.conj() * S)))
                    alpha = ss / sy
                else:
                    yy = float(jnp.real(jnp.sum(Y.conj() * Y)))
                    alpha = sy / max(yy, 1.0e-30)
                alpha = min(max(alpha, 1.0e-5), alpha_max)
            else:
                alpha = min(alpha * 1.25, 2.0)

        ref_E = max(e_hist[-history:])
        slope_v = float(slope)
        if slope_v > 0.0:
            slope_v = -float(jnp.real(jnp.sum(V.conj() * V)))
        a = alpha
        accepted = False
        for _ in range(25):
            Xn = _step(X, K, a)
            En, Vn, Kn, sn = _eval(Xn)
            En_val = float(En)
            if En_val <= ref_E + 1.0e-4 * a * slope_v or En_val < E_val:
                prev_X, prev_V = X, V
                X, E_val, V, K, slope = Xn, En_val, Vn, Kn, sn
                e_hist.append(E_val)
                alpha = min(a * 1.25, alpha_max)
                accepted = True
                break
            a *= 0.45

        if not accepted:
            a = 1.0e-4
            for _ in range(12):
                Xn = _step(X, K, a)
                En, Vn, Kn, sn = _eval(Xn)
                En_val = float(En)
                if En_val < E_val:
                    prev_X, prev_V = X, V
                    X, E_val, V, K, slope = Xn, En_val, Vn, Kn, sn
                    e_hist.append(E_val)
                    accepted = True
                    break
                a *= 0.5
            if not accepted:
                steps_taken = step
                break
    else:
        steps_taken = max_steps

    res = float(jnp.max(jnp.abs(V)))
    state_out = FermionGaussian.from_density(X) if normal_only else FermionGaussian(X)
    return Minimum(
        x=state_out,
        value=jnp.asarray(E_val),
        gradient=jnp.asarray(res),
        steps=jnp.asarray(steps_taken),
        converged=jnp.asarray(res <= tol),
    )
