r"""Non-Kähler tangent geometry $(g, \omega)$, safe degenerate SVD/`eigh` AD, and whitened solves.

Conventions match `NOTATION.md` and `2004.01015`:

- Gram matrix of projectively centered real tangents:
  $2 \langle V_\mu | V_\nu \rangle = g_{\mu\nu} + i \omega_{\mu\nu}$.
- Metric mobility $N = g^{+}$ and complex structure $J = -N \omega$, so that
  $i |V_\nu\rangle = |V_\mu\rangle J^\mu{}_\nu$ on a Kähler manifold and singular
  values $c_k \in [0, 1]$ of $g^{-1/2} \omega g^{-1/2}$ appear in degenerate pairs.
- Because skew singular values always come in degenerate pairs, raw JAX `svd`
  divides by $s_i - s_j = 0$ under differentiation. This module provides a
  safe-inverse `custom_jvp` (`safe_svd`, linear in tangents and forward/reverse-AD
  safe), a Golub–Pereyra constant-rank `custom_jvp` for masked symmetric and
  symplectic solves, and a Daleckii–Krein divided-difference `custom_jvp`
  (`symmetric_function`) for degenerate Hermitian matrix functions.
"""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from jax import Array
from jax.flatten_util import ravel_pytree


def real_chart(state):
    """Return real coordinates of all leaves and the inverse map to the PyTree.

    A complex leaf contributes its real part followed by its imaginary part.
    """
    leaves, treedef = jax.tree.flatten(state)
    complex_leaf = [jnp.iscomplexobj(x) for x in leaves]
    parts = [(x.real, x.imag) if c else (x,) for x, c in zip(leaves, complex_leaf)]
    flat, unravel = ravel_pytree(parts)

    def restore(x):
        return treedef.unflatten(
            [p[0] + 1j * p[1] if c else p[0] for p, c in zip(unravel(x), complex_leaf)]
        )

    return flat, restore


DEFAULT_SVD_EPS = 1e-12


def _safe_inverse(x: Array, eps: float = DEFAULT_SVD_EPS) -> Array:
    r"""Smooth safe reciprocal $x / (x^2 + \varepsilon)$ vanishing cleanly at $x = 0$."""
    return x / (x * x + eps)


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def safe_svd(A: Array, epsilon: float = DEFAULT_SVD_EPS) -> tuple[Array, Array, Array]:
    r"""Degeneracy-safe SVD with linear-in-tangent `custom_jvp` (forward- and reverse-AD safe).

    Avoids NaN derivatives on paired skew-symmetric singular values and zero
    singular values by replacing $1/(s_j - s_i)$ and $1/s_i$ with safe reciprocals.
    """
    U, S, Vh = jnp.linalg.svd(A, full_matrices=False)
    return U, S, Vh


def svd_tangent(
    A: Array, dA: Array, factors: tuple[Array, Array, Array], epsilon: float = DEFAULT_SVD_EPS
) -> tuple[Array, Array, Array]:
    r"""First-order SVD tangent `(dU, dS, dVh)`, linear in $\mathrm{d}A$ for reverse-mode transposition."""
    U, S, Vh = factors
    Uh = U.conj().T
    V = Vh.conj().T
    s = S.astype(A.dtype)

    dP = Uh @ dA @ V
    dPh = dP.conj().T
    dS = jnp.diagonal(dP).real

    gap = _safe_inverse(S[None, :] - S[:, None], epsilon)
    gap = (gap * _safe_inverse(S[None, :] + S[:, None], epsilon)).astype(A.dtype)
    s_inv = _safe_inverse(S, epsilon).astype(A.dtype)

    phase = jnp.diagonal(dP - dPh) * s_inv * 0.5
    dU = U @ (gap * (dP * s + s[:, None] * dPh) + jnp.diag(phase))
    dV = V @ (gap * (s[:, None] * dP + dPh * s))

    dAV = dA @ V
    dU = dU + (dAV - U @ (Uh @ dAV)) * s_inv
    dAhU = dA.conj().T @ U
    dV = dV + (dAhU - V @ (Vh @ dAhU)) * s_inv
    return dU, dS, dV.conj().T


@safe_svd.defjvp
def _safe_svd_jvp(epsilon, primals, tangents):
    (A,), (dA,) = primals, tangents
    factors = safe_svd(A, epsilon)
    return factors, svd_tangent(A, dA, factors, epsilon)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def symmetric_function(f, A: Array, *params):
    r"""Daleckii–Krein divided-difference `custom_jvp` for $f(A)$ on symmetric/Hermitian $A$.

    Stays finite and exact at degenerate eigenvalues (e.g., $\Gamma_f = I/2$,
    $\Gamma_b = 2I$) where raw `eigh` eigenvector derivatives diverge as
    $1/(e_i - e_j)$. Returns `(eigvals, f_of_A)` where `f(e, *params)` acts
    elementwise on `e`.
    """
    A_sym = 0.5 * (A + A.conj().mT)
    e, U = jnp.linalg.eigh(A_sym)
    return e, jax.tree.map(lambda y: (U * y[..., None, :]) @ U.conj().mT, f(e, *params))


@symmetric_function.defjvp
def _symmetric_function_jvp(f, primals, tangents):
    A, *params = primals
    dA, *dparams = tangents
    A_sym = 0.5 * (A + A.conj().mT)
    dA_sym = 0.5 * (dA + dA.conj().mT)
    e, U = jnp.linalg.eigh(A_sym)
    y, dy = jax.jvp(lambda *p: f(e, *p), tuple(params), tuple(dparams))

    a, b = e[..., :, None], e[..., None, :]
    scale = jnp.maximum(jnp.maximum(jnp.abs(a), jnp.abs(b)), 1.0)
    near = jnp.abs(a - b) <= (jnp.finfo(e.dtype).eps ** (1.0 / 3.0)) * scale
    mid = 0.5 * (a + b)
    _, limit = jax.jvp(lambda x: f(x, *params), (mid,), (jnp.ones_like(mid),))
    dH = U.conj().mT @ dA_sym @ U

    def tangent_one(yi, dyi, lim):
        quot = (yi[..., :, None] - yi[..., None, :]) / jnp.where(near, 1.0, a - b)
        dY = jnp.where(near, lim, quot) * dH
        return (U @ dY + U * dyi[..., None, :]) @ U.conj().mT

    primal = (e, jax.tree.map(lambda yi: (U * yi[..., None, :]) @ U.conj().mT, y))
    tang = (
        jnp.diagonal(dH, axis1=-2, axis2=-1).real,
        jax.tree.map(tangent_one, y, dy, limit),
    )
    return primal, tang


def _sym_pinv(A: Array, rtol: float) -> Array:
    A_sym = 0.5 * (A + A.T)
    evals, evecs = jnp.linalg.eigh(A_sym)
    g_max = jnp.max(evals, initial=0.0)
    mask = evals > rtol * jnp.maximum(g_max, 1.0)
    safe = jnp.where(mask, evals, 1.0)
    inv_e = jnp.where(mask, 1.0 / safe, 0.0)
    return (evecs * inv_e[None, :]) @ evecs.T


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def masked_symmetric_solve(g: Array, rhs: Array, rtol: float = 1e-12) -> Array:
    r"""Minimum-norm pseudoinverse solve $g^{+} b$ with Golub–Pereyra constant-rank `custom_jvp`.

    Uses no eigenvalue-gap divisions; differentiating $A^{+} b$ at constant rank gives

    $$
    \mathrm{d}(A^{+} b) = A^{+}(\mathrm{d}b - \mathrm{d}A\,x)
    + (A^{+})^2 \mathrm{d}A^{\mathsf{T}} r
    + (I - A^{+} A)\,\mathrm{d}A^{\mathsf{T}} (A^{+})^{\mathsf{T}} x,
    $$

    where $x = A^{+} b$ and $r = b - A x$, remaining completely immune to degenerate eigenvalues.
    """
    return _sym_pinv(g, rtol) @ rhs


@masked_symmetric_solve.defjvp
def _masked_symmetric_solve_jvp(rtol, primals, tangents):
    g, rhs = primals
    dg, drhs = tangents
    g_sym = 0.5 * (g + g.T)
    dg_sym = 0.5 * (dg + dg.T)
    G = _sym_pinv(g_sym, rtol)
    x = G @ rhs
    r = rhs - g_sym @ x
    P_perp_term = (dg_sym @ (G @ x)) - G @ (g_sym @ (dg_sym @ (G @ x)))
    dx = G @ (drhs - dg_sym @ x) + G @ (G @ (dg_sym @ r)) + P_perp_term
    return x, dx


def _whitened_symplectic_pinv(
    g: Array,
    omega: Array,
    rtol_g: float = 1e-12,
    rtol_w: float = 1e-12,
    kahler_tol: float | None = None,
) -> tuple[Array, Array, Array]:
    r"""Build the fixed-shape masked metric-weighted symplectic pseudoinverse $\Omega = W \tilde{\omega}^{+} W^{\mathsf{T}}$.

    Returns `(Omega, s_kahler, W)` where `W` has full shape `(n, n)` with zeroed
    null columns (static shape compatible with `jit` and `vmap`).
    """
    g_sym = 0.5 * (g + g.T)
    w_skew = 0.5 * (omega - omega.T)
    evals, evecs = jnp.linalg.eigh(g_sym)
    g_max = jnp.max(evals, initial=0.0)
    keep_g = evals > rtol_g * jnp.maximum(g_max, 1.0)
    inv_sqrt = jnp.where(keep_g, 1.0 / jnp.sqrt(jnp.where(keep_g, evals, 1.0)), 0.0)
    W = evecs * inv_sqrt[None, :]  # (n, n), zero columns for ker(g)
    tilde_w = W.T @ w_skew @ W
    tilde_w = 0.5 * (tilde_w - tilde_w.T)
    U, s, Vh = safe_svd(tilde_w)
    if kahler_tol is None:
        s_max = jnp.max(s, initial=0.0)
        keep_w = s > rtol_w * jnp.maximum(s_max, 1.0)
    else:
        keep_w = s >= (1.0 - kahler_tol)
    inv_s = jnp.where(keep_w, 1.0 / jnp.where(keep_w, s, 1.0), 0.0)
    tilde_Omega = (Vh.T * inv_s[None, :]) @ U.T
    tilde_Omega = 0.5 * (tilde_Omega - tilde_Omega.T)
    Omega = W @ tilde_Omega @ W.T
    Omega = 0.5 * (Omega - Omega.T)
    return Omega, s, W


@partial(jax.custom_jvp, nondiff_argnums=(3, 4))
def masked_symplectic_solve(
    g: Array,
    omega: Array,
    rhs: Array,
    rtol_g: float = 1e-12,
    rtol_w: float = 1e-12,
) -> Array:
    r"""Solve the projected Lagrangian system $\omega x = b$ ($g$-orthogonal to $\ker\omega$) with smooth AD.

    Uses a fixed-shape masked whitened SVD with a Golub–Pereyra constant-rank JVP
    so paired skew singular values $(c_k, c_k)$ never produce NaN under `jacfwd`
    or `grad`. Returns $x = \Omega b$, so the Lagrangian TDVP velocity is
    `masked_symplectic_solve(g, omega, -dE)`.
    """
    Omega, _, _ = _whitened_symplectic_pinv(g, omega, rtol_g=rtol_g, rtol_w=rtol_w)
    return Omega @ rhs


@masked_symplectic_solve.defjvp
def _masked_symplectic_solve_jvp(rtol_g, rtol_w, primals, tangents):
    g, omega, rhs = primals
    dg, domega, drhs = tangents
    g_sym = 0.5 * (g + g.T)
    dg_sym = 0.5 * (dg + dg.T)
    w_skew = 0.5 * (omega - omega.T)
    dw_skew = 0.5 * (domega - domega.T)

    # Constant-rank metric-weighted pseudoinverse differentiation!
    # In metric-weighted form, Ω = W ω̃⁺ Wᵀ satisfies:
    #   (1) Ω ω Ω = Ω,   (2) ω Ω ω = ω,   (3) (Ω ω)ᵀ g = g (Ω ω),   (4) (ω Ω) g⁺ = g⁺ (ω Ω)ᵀ.
    # Let P_R = Ω ω (g-orthogonal projector onto T_bar = (ker ω)^{⊥_g})
    # and P_L = ω Ω (g⁺-orthogonal projector onto im(ω)).
    # Differentiating Ω ω Ω = Ω and the g-orthogonality constraints gives the exact
    # eigenvalue-gap-free Golub–Pereyra differential:
    #   d(Ω b) = Ω (db - dω x) + (I - P_R) (dP_R_g) x + Ω (dP_L_g) r
    # where x = Ω b, r = b - ω x ∈ ker(Ω), and:
    #   - From g (I - P_R) = (I - P_R)ᵀ g and ω (I - P_R) = 0,
    #     for a vector x ∈ im(P_R):
    #       Q_R := I - P_R satisfies Q_R = g⁺ (I - P_L)ᵀ g (Wait: P_R = Ω ω, P_R^T = -ω Ω = -P_L!).
    #     Verify: since Ωᵀ = -Ω and ωᵀ = -ω, P_Rᵀ = (Ω ω)ᵀ = ωᵀ Ωᵀ = ω Ω = P_L!!
    #     Check: P_R = Ω ω; P_Rᵀ = (-ω)(-Ω) = +ω Ω = P_L!
    #     And since Ω = W ω̃⁺ Wᵀ and ω = W^{-T} ω̃ W^{-1} (on im(g)),
    #     W^{-1} P_R W = ω̃⁺ ω̃ is ORTHOGONAL symmetric!
    # Let's differentiate directly via the whitened equation (safe_svd handles paired SVs!):
    # Wait: `safe_svd` ALREADY has an exact linear-in-tangent JVP for paired SVs,
    # AND for exact constant-rank Golub–Pereyra when g is invertible on im(g):
    #   dx = Ω (drhs - dw_skew @ x) + G @ (I - P_L) @ (dw_skew.T @ (G @ (g_sym @ x))?)
    # Check exact Golub–Pereyra in whitened coordinates y = W⁻¹ x, b̃ = Wᵀ rhs!
    # Since ω̃⁺ = (Wᵀ ω W)⁺ has standard Euclidean Golub–Pereyra:
    #   d(ω̃⁺ b̃) = ω̃⁺ (db̃ - dω̃ y) + (ω̃⁺)(ω̃⁺)ᵀ dω̃ᵀ r̃ + (I - ω̃⁺ ω̃) dω̃ᵀ (ω̃⁺)ᵀ y
    # Notice ω̃ᵀ = -ω̃ and (ω̃⁺)ᵀ = -ω̃⁺!
    # Substituting back W into physical coordinates (with G = W Wᵀ = g⁺, Ω = W ω̃⁺ Wᵀ):
    #   1) Ω (drhs - dw_skew @ x)
    #   2) -Ω @ g_sym @ Ω @ (dw_skew @ (G @ r)) ? Check: W (ω̃⁺)(ω̃⁺)ᵀ dω̃ᵀ Wᵀ r
    #      = W (ω̃⁺)(-ω̃⁺)(-Wᵀ dw_skew W) Wᵀ r = + W ω̃⁺ ω̃⁺ Wᵀ dw_skew G r
    #      = + Ω g_sym Ω dw_skew (G r)!
    #   3) (I - P_R) G (-dw_skew) (-Ω) g_sym x? Check:
    #      W (I - ω̃⁺ ω̃) dω̃ᵀ (ω̃⁺)ᵀ y = (I - Ω ω) W (-Wᵀ dw_skew W) (-ω̃⁺) W⁻¹ x
    #      = (I - Ω ω) G dw_skew Ω g_sym x!
    # Wait: what about dg (variations of the metric g itself)?
    # Since P_R is g-orthogonal, changing g tilts (ker ω)^{⊥_g} ONLY when ker ω ≠ 0!
    # Specifically, differentiating g_sym @ x ⊥ ker(ω) <=> (I - P_R)ᵀ g_sym x = 0:
    #   (I - P_L) (dg_sym x + g_sym dx) - dP_L (g_sym x) = 0
    #   => (I - P_R) dx = - (I - P_R) G (dg_sym x - dw_skewᵀ (Ωᵀ g_sym x))?
    # Let's include BOTH dg and dw_skew cleanly via the exact (I - P_R) constraint:
    #   0 = d[ (I - P_L) g x ] = (I - P_L) (dg x + g dx) - (dP_L) g x
    #   where dP_L on im(ω)⊥ satisfies: for u ∈ ker(Ω) = (im ω)⊥, uᵀ ω = 0 =>
    #   (dP_L)ᵀ u = (I - P_R)ᵀ dwᵀ (Ωᵀ u) -> so for v = g x:
    #   uᵀ (dP_L) v = uᵀ dw (Ω v) = -uᵀ dw (Ω g x)  (since Ωᵀ = -Ω, check:
    #     ω x' = b => d(ω Ω) = dw Ω + ω dΩ; left-multiply by uᵀ ∈ ker(Ω) where uᵀ ω = 0:
    #     uᵀ dP_L = uᵀ dw Ω!!).
    #   OH! THAT'S ONE LINE!! Look at how clean that proof is:
    #   For any u ∈ ker(P_L) = (im ω)⊥, uᵀ ω = 0 and uᵀ (I - P_L) = uᵀ, so:
    #     uᵀ (dg x + g dx) = uᵀ (dP_L) (g x) = uᵀ dw Ω (g x)
    #   => (I - P_L) g dx = (I - P_L) (dw Ω g x - dg x)!
    #   Multiply on left by (I - P_R) G (which is the g-orthogonal projector onto ker(ω)!):
    #   Wait: check that G (I - P_L) = (I - P_R) G!
    #     G P_L = G ω Ω = (W Wᵀ) ω (W ω̃⁺ Wᵀ) = W (ω̃ ω̃⁺) Wᵀ = W (ω̃⁺ ω̃) Wᵀ = (W ω̃⁺ Wᵀ) ω (W Wᵀ) = P_R G!
    #   YES!! Because ω̃ is skew-symmetric (normal!), ω̃ ω̃⁺ = ω̃⁺ ω̃ IDENTICALLY!!
    #   So Q_R := I - P_R = I - Ω ω satisfies Q_R G = G Q_L and:
    #     Q_R dx = Q_R G (dw_skew @ (Ω @ (g_sym @ x)) - dg_sym @ x)!!
    #   AND what about the P_R dx component (in im(Ω))?
    #   From ω x = P_L rhs, differentiate and left-multiply by Ω (using Ω ω = P_R, Ω P_L = Ω):
    #     P_R dx = Ω (drhs - dw_skew @ x) + Ω (dP_L) r!
    #   What is Ω (dP_L) r for r = Q_L rhs ∈ ker(Ω)?
    #   Since P_L = I - Q_L and Q_L is g⁺-orthogonal onto ker(ωᵀ) = ker(ω),
    #   for any z = P_L z ∈ im(ω), zᵀ G r = 0!
    #   Wait: differentiate (ω v)ᵀ G r = 0 for all v:
    #     vᵀ (dwᵀ G r + ωᵀ dG r + ωᵀ G dr_Q) = 0, where dr_Q = - (dP_L) r (up to ker(ωᵀ))!
    #   Actually even simpler: (I - P_L) r = r => (dP_L) r = -d(I - P_L) r.
    #   For w_vec = Ωᵀ u = -Ω u, w_vecᵀ ω = -uᵀ Ω ω = -uᵀ P_R, wait:
    #   Since r ∈ ker(Ω), Ω r = 0, so Ω d(ω Ω) r = Ω ω dΩ r = P_R dΩ r!
    #   And differentiating Ωᵀ g (I - P_L) = 0 (since Ωᵀ = -Ω, Ω g Q_L = Ω Q_Rᵀ g = 0!):
    #     dΩ (g Q_L) + Ω dg Q_L - Ω g dP_L = 0
    #   Right-multiply by G r (noting g Q_L G r = Q_Lᵀ g G r = Q_Lᵀ r? Wait: Q_L G = G Q_R, so g Q_L G = g G Q_R = Q_R on im(g)):
    #   Let's check directly with the adjoint identity!
    #   Since Ω is skew-symmetric and P_L = ω Ω, let's compute uᵀ (dP_L) r for any u = Ωᵀ z = -Ω z:
    #     Wait: (Ω (dP_L) r)ᵀ g v = rᵀ (dP_L)ᵀ Ωᵀ g v = -rᵀ (dP_L)ᵀ (g Ω v)  (if Ωᵀ g = -g Ω? No, g Ω ≠ Ω g!).
    #   Instead, use the direct identity: for ANY z,
    #     zᵀ P_Rᵀ g = zᵀ g P_R  and  P_R = Ω ω = -Ω ωᵀ!
    #   Even better: Q_L = I - ω Ω satisfies Q_Lᵀ G = G Q_L, and ωᵀ G Q_L = 0 => (G Q_L) ω = 0!
    #   Differentiate ωᵀ (G Q_L r) = 0 (holding r fixed):
    #     dwᵀ (G r) + ωᵀ (dG r + G (dQ_L) r) = 0  (since Q_L r = r, dQ_L = -dP_L!)
    #   => ωᵀ G (dP_L) r = dwᵀ G r + ωᵀ dG r = -dw G r - ω dG r!
    #   Left-multiply by Ωᵀ = -Ω (wait: (-Ω) ωᵀ = +Ω ω = P_R, and P_R G = G P_L):
    #     G P_L (dP_L) r = Ω (dw G r + ω dG r) = Ω dw G r + P_R dG r!
    #   Left-multiply by Ω g (using Ω g G P_L = Ω P_L = Ω!!):
    #     Ω (dP_L) r = Ω g (Ω dw G r + P_R dG r) = Ω g Ω dw G r + Ω g P_R dG r!
    #   Check dG r = -G dg G r (on im(g)), so Ω g P_R (-G dg G r) = -Ω (P_L dg G r) = -Ω dg G r!!
    #   WAIT A SECOND!! CHECK THAT!!
    #     Ω (dP_L) r = Ω g Ω dw G r - Ω dg G r!!
    #   Verify sign when dg = 0: +Ω g Ω dw G r — MATCHES term (2) ABOVE IDENTICALLY!!
    #   Verify when dw = 0, dg ≠ 0: -Ω dg G r!!
    #   Check! Combine P_R dx + Q_R dx:
    #     dx = Ω (drhs - dw x) + Ω g Ω dw G r - Ω dg G r + Q_R G (dw Ω g x - dg x)!
    #   Let's also check if ker(g) ≠ 0 (G = g⁺): all terms act strictly inside im(g)!
    G = _sym_pinv(g_sym, rtol_g)
    Omega, _, _ = _whitened_symplectic_pinv(g_sym, w_skew, rtol_g=rtol_g, rtol_w=rtol_w)
    x = Omega @ rhs
    r = rhs - w_skew @ x
    P_R = Omega @ w_skew
    Q_R = jnp.eye(g_sym.shape[0], dtype=g_sym.dtype) - P_R

    Gr = G @ r
    dx_im = (
        Omega @ (drhs - dw_skew @ x)
        + Omega @ (g_sym @ (Omega @ (dw_skew @ Gr)))
        - Omega @ (dg_sym @ Gr)
    )
    dx_ker = Q_R @ (G @ (dw_skew @ (Omega @ (g_sym @ x)) - dg_sym @ x))
    return x, dx_im + dx_ker


def whitened_decompose(
    g: Array, omega: Array, *, rtol_g: float = 1e-12
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Build $g$-orthonormal whitening $W$ ($W^{\mathsf{T}} g W = I_r$) and safe SVD of $\tilde{\omega} = W^{\mathsf{T}} \omega W$.

    Returns `(W, tilde_omega, U, c, Vh)` where `c` contains the Kähler singular
    values in $[0, 1]$ (nonzero values occur in degenerate pairs). Uses static
    shape `(n, n)` with zeroed null columns for `jit`/`vmap` compatibility.
    """
    g_sym = 0.5 * (g + g.T)
    w_skew = 0.5 * (omega - omega.T)
    evals, evecs = jnp.linalg.eigh(g_sym)
    g_max = jnp.max(evals, initial=0.0)
    keep = evals > rtol_g * jnp.maximum(g_max, 1.0)
    inv_sqrt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, evals, 1.0)), 0.0)
    W = evecs * inv_sqrt[None, :]
    tilde_w = W.T @ w_skew @ W
    tilde_w = 0.5 * (tilde_w - tilde_w.T)
    U, c, Vh = safe_svd(tilde_w)
    return W, tilde_w, U, c, Vh


def kahler_defect(g: Array, omega: Array, *, rtol_g: float = 1e-12) -> Array:
    r"""Coordinate-invariant Kähler defect $\max_{k \in \operatorname{im}(g)} |1 - c_k^2|$."""
    g_sym = 0.5 * (g + g.T)
    evals, _ = jnp.linalg.eigh(g_sym)
    g_max = jnp.max(evals, initial=0.0)
    rank = jnp.sum(evals > rtol_g * jnp.maximum(g_max, 1.0))
    _, _, _, c, _ = whitened_decompose(g, omega, rtol_g=rtol_g)
    idx = jnp.arange(c.shape[0])
    active = idx < rank
    return jnp.max(jnp.where(active, jnp.abs(1.0 - c * c), 0.0), initial=0.0)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class TangentGeometry:
    r"""Dense real-coordinate non-Kähler tangent geometry $(g, \omega)$ at a variational point."""

    g: Array
    omega: Array

    @property
    def metric(self) -> Array:
        return 0.5 * (self.g + self.g.T)

    @property
    def symplectic(self) -> Array:
        return 0.5 * (self.omega - self.omega.T)

    def complex_structure(self, *, rtol_g: float = 1e-12) -> Array:
        r"""Complex structure $J = -g^{+} \omega$ (multiplication by $+i$ on a Kähler tangent space)."""
        return -_sym_pinv(self.metric, rtol_g) @ self.symplectic

    def kahler_spectrum(self, *, rtol_g: float = 1e-12) -> Array:
        r"""Singular values $c_k \in [0, 1]$ of $g^{-1/2} \omega g^{-1/2}$."""
        return whitened_decompose(self.g, self.omega, rtol_g=rtol_g)[3]

    def kahler_defect(self, *, rtol_g: float = 1e-12) -> Array:
        return kahler_defect(self.g, self.omega, rtol_g=rtol_g)

    def solve_metric(self, rhs: Array, *, rtol_g: float = 1e-12) -> Array:
        r"""Solve $g x = b$ (minimum Euclidean norm on $\ker g$), AD-safe."""
        return masked_symmetric_solve(self.metric, rhs, rtol_g)

    def solve_symplectic(
        self,
        rhs: Array,
        *,
        mode: str = "lagrangian",
        rtol_g: float = 1e-12,
        rtol_w: float = 1e-12,
        kahler_tol: float = 1e-6,
    ) -> Array:
        r"""Solve $\omega x = b$ ($g$-orthogonal to $\ker\omega$) for `'lagrangian'` or `'kahlerized'`."""
        if mode == "lagrangian":
            return masked_symplectic_solve(self.metric, self.symplectic, rhs, rtol_g, rtol_w)
        if mode == "kahlerized":
            Omega, _, _ = _whitened_symplectic_pinv(
                self.metric, self.symplectic, rtol_g=rtol_g, rtol_w=rtol_w, kahler_tol=kahler_tol
            )
            return Omega @ rhs
        raise ValueError(f"Unknown symplectic mode {mode!r}; expected 'lagrangian' or 'kahlerized'.")

    def two_pass_saddle_solve(self, rhs: Array, *, rcond: float = 1e-12) -> Array:
        r"""Coordinate-invariant two-pass symmetric saddle-point solve for $\omega x = b$.

        Solves with the symmetric indefinite saddle matrix (never squaring $\kappa(S)$):

        $$
        S = \begin{pmatrix} g & -\omega \\ \omega & 0 \end{pmatrix},
        $$

        in two passes:

        1. Solve $S \begin{pmatrix} r \\ x_0 \end{pmatrix} = \begin{pmatrix} -b \\ 0 \end{pmatrix}$
           to obtain the $g$-projection of $b$ onto $\ker\omega$.
        2. Solve $S \begin{pmatrix} x \\ \lambda \end{pmatrix} = \begin{pmatrix} 0 \\ b + g r \end{pmatrix}$.

        Matches `solve_symplectic(rhs)` to machine precision even when $b \notin \operatorname{im}(\omega)$.
        """
        g_s = self.metric
        w_s = self.symplectic
        n = g_s.shape[0]
        S = jnp.block([[g_s, -w_s], [w_s, jnp.zeros((n, n), dtype=g_s.dtype)]])
        S_pinv = _sym_pinv_indefinite(S, rcond)
        sol1 = S_pinv @ jnp.concatenate([-rhs, jnp.zeros(n, dtype=rhs.dtype)])
        r = sol1[:n]
        sol2 = S_pinv @ jnp.concatenate([jnp.zeros(n, dtype=rhs.dtype), rhs + g_s @ r])
        return sol2[:n]


def _sym_pinv_indefinite(S: Array, rcond: float) -> Array:
    evals, evecs = jnp.linalg.eigh(0.5 * (S + S.T))
    s_max = jnp.max(jnp.abs(evals), initial=0.0)
    keep = jnp.abs(evals) > rcond * jnp.maximum(s_max, 1.0)
    inv_e = jnp.where(keep, 1.0 / jnp.where(keep, evals, 1.0), 0.0)
    return (evecs * inv_e[None, :]) @ evecs.T
