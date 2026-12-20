r"""Wigner phase-space Gaussian overlaps, generalized moments, Lindblad kernels, and CPTP maps.

Provides Layer-0 mathematical primitives for variational multi-Gaussian (VMG)
open-system bosonic dynamics ([`arXiv:2507.14076`](https://arxiv.org/abs/2507.14076))
and Gaussian completely positive trace-preserving (CPTP) channels.

**Quadrature convention (standard Wigner phase space, $\hbar = 1$):**

$$
\hat{q}_j = \frac{1}{\sqrt{2}}(\hat{a}_j + \hat{a}_j^\dagger),
\qquad
\hat{p}_j = \frac{1}{i\sqrt{2}}(\hat{a}_j - \hat{a}_j^\dagger),
\qquad
[\hat{q}_j, \hat{p}_k] = i\delta_{jk},
$$

with interleaved phase-space vector $\boldsymbol{\xi} = (q_1, p_1, \dots, q_M, p_M)^{\mathsf{T}} \in \mathbb{R}^{2M}$.
Relative to gaussianx's doubled quadrature convention $R = (x, p)^{\mathsf{T}}$ with
$[x_j, p_k] = 2i\delta_{jk}$, $\hat{q}_j = \hat{x}_j / \sqrt{2}$, $\hat{p}_j = \hat{p}_{\mathrm{gx},j} / \sqrt{2}$,
and the vacuum Wigner covariance is $\Sigma_{\mathrm{vac}} = \tfrac{1}{2} I_{2M}$.

Each complex-centered Gaussian component is normalized to $\int \mathrm{d}^{2M}\boldsymbol{\xi}\, G(\boldsymbol{\xi}; c, \boldsymbol{\mu}, \Sigma) = c$:

$$
G(\boldsymbol{\xi}; c, \boldsymbol{\mu}, \Sigma)
= \frac{c}{(2\pi)^M \sqrt{\det \Sigma}}
  \exp\!\left[-\frac{1}{2}(\boldsymbol{\xi} - \boldsymbol{\mu})^{\mathsf{T}} \Sigma^{-1} (\boldsymbol{\xi} - \boldsymbol{\mu})\right],
\qquad
\boldsymbol{\mu} = \boldsymbol{\alpha} + i\boldsymbol{\beta} \in \mathbb{C}^{2M},
$$

with real symmetric positive-definite covariance $\Sigma \in \mathbb{R}^{2M \times 2M}$.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np


# ---------------------------------------------------------------------------
# Covariance parametrizations
# ---------------------------------------------------------------------------


def squeezed_covariance_blocks(r: Array, phi: Array) -> Array:
    r"""Build per-mode $2\times 2$ pure squeezed vacuum covariances from `(r, phi)`.

    Computes $\Sigma_j(r_j, \phi_j) = \tfrac{1}{2}\cosh(2 r_j) I_2 - \tfrac{1}{2}\sinh(2 r_j) S_{\phi_j}$
    with $S_\phi = \begin{pmatrix}\cos\phi & \sin\phi \\ \sin\phi & -\cos\phi\end{pmatrix}$,
    which satisfies $\det \Sigma_j = \tfrac{1}{4}$ and $\Sigma_j + \tfrac{i}{2}\Omega \succeq 0$
    for all real $(r_j, \phi_j)$.

    Parameters
    ----------
    r : Array
        Squeezing amplitudes of shape `(..., M)`.
    phi : Array
        Squeezing angles of shape `(..., M)`.

    Returns
    -------
    Array
        Block-diagonal covariance stack of shape `(..., M, 2, 2)`.
    """
    r_arr = jnp.asarray(r, dtype=jnp.float64)
    phi_arr = jnp.asarray(phi, dtype=jnp.float64)
    ch = 0.5 * jnp.cosh(2.0 * r_arr)
    sh = 0.5 * jnp.sinh(2.0 * r_arr)
    cp = jnp.cos(phi_arr)
    sp = jnp.sin(phi_arr)
    s00 = ch - sh * cp
    s01 = -sh * sp
    s11 = ch + sh * cp
    row0 = jnp.stack([s00, s01], axis=-1)
    row1 = jnp.stack([s01, s11], axis=-1)
    return jnp.stack([row0, row1], axis=-2)


def squeezed_covariance_cartesian(zx: Array, zy: Array) -> Array:
    r"""Build per-mode $2\times 2$ pure squeezed vacuum covariances from singularity-free Cartesian squeezing $(\zeta_x, \zeta_y)$.

    With $\zeta = \zeta_x + i\zeta_y = r e^{i\phi}$ and $u = \zeta_x^2 + \zeta_y^2 = r^2$:

    $$
    \Sigma_j(\zeta_x, \zeta_y) = \frac{1}{2}\cosh(2r) I_2
      - \frac{1}{2}\frac{\sinh(2r)}{r}
        \begin{pmatrix}\zeta_x & \zeta_y \\ \zeta_y & -\zeta_x\end{pmatrix}.
    $$

    Eliminates the polar coordinate singularity ($\partial_\phi \Sigma = O(r) \to 0$)
    at the vacuum $r = 0$, keeping the quantum geometric tensor well-conditioned
    across zero-squeezing crossings and all derivatives smooth via an analytic
    Taylor branch for $u < 10^{-4}$.
    """
    zx_arr = jnp.asarray(zx, dtype=jnp.float64)
    zy_arr = jnp.asarray(zy, dtype=jnp.float64)
    u = zx_arr * zx_arr + zy_arr * zy_arr
    small = u < 1e-4
    r_safe = jnp.sqrt(jnp.where(small, 1.0, u))
    ch_exact = 0.5 * jnp.cosh(2.0 * r_safe)
    sinc_exact = 0.5 * jnp.sinh(2.0 * r_safe) / r_safe
    ch_taylor = 0.5 * (1.0 + u * (2.0 + u * (2.0 / 3.0 + u * (4.0 / 45.0))))
    sinc_taylor = 0.5 * (2.0 + u * (4.0 / 3.0 + u * (4.0 / 15.0 + u * (8.0 / 315.0))))
    ch = jnp.where(small, ch_taylor, ch_exact)
    sh_over_r = jnp.where(small, sinc_taylor, sinc_exact)
    s00 = ch - sh_over_r * zx_arr
    s01 = -sh_over_r * zy_arr
    s11 = ch + sh_over_r * zx_arr
    row0 = jnp.stack([s00, s01], axis=-1)
    row1 = jnp.stack([s01, s11], axis=-1)
    return jnp.stack([row0, row1], axis=-2)


def cholesky_covariance(L: Array, *, min_eig: float = 1e-6) -> Array:
    r"""Build symmetric positive-definite covariance $\Sigma = L^{\mathsf{T}} L + \epsilon I$.

    Parameters
    ----------
    L : Array
        Real factor matrix of shape `(..., 2M, 2M)`.
    min_eig : float, optional
        Diagonal jitter $\epsilon > 0$ ensuring strict positive definiteness.

    Returns
    -------
    Array
        Symmetric positive-definite covariance of shape `(..., 2M, 2M)`.
    """
    L_arr = jnp.asarray(L, dtype=jnp.float64)
    dim = L_arr.shape[-1]
    S = jnp.swapaxes(L_arr, -1, -2) @ L_arr
    return 0.5 * (S + jnp.swapaxes(S, -1, -2)) + min_eig * jnp.eye(dim, dtype=jnp.float64)


def blocks_to_dense(Sigma_blocks: Array) -> Array:
    r"""Convert block-diagonal covariances `(..., M, 2, 2)` to dense `(..., 2M, 2M)`."""
    M = Sigma_blocks.shape[-3]
    batch = Sigma_blocks.shape[:-3]
    flat = Sigma_blocks.reshape((-1, M, 2, 2))
    dense = jax.vmap(lambda bs: jax.scipy.linalg.block_diag(*[bs[m] for m in range(M)]))(flat)
    return dense.reshape((*batch, 2 * M, 2 * M))


# ---------------------------------------------------------------------------
# Phase-space evaluation and Gaussian observables
# ---------------------------------------------------------------------------


def _inv_and_logdet_2x2(S: Array) -> tuple[Array, Array]:
    """Closed-form inverse and log-determinant for batched $2\times 2$ real SPD blocks."""
    a, b, d = S[..., 0, 0], S[..., 0, 1], S[..., 1, 1]
    det = jnp.maximum(a * d - b * b, 1e-30)
    inv_det = 1.0 / det
    row0 = jnp.stack([d * inv_det, -b * inv_det], axis=-1)
    row1 = jnp.stack([-b * inv_det, a * inv_det], axis=-1)
    return jnp.stack([row0, row1], axis=-2), jnp.log(det)


def _eval_single_component_block(xi: Array, c: Array, mu: Array, S_blocks: Array) -> Array:
    """Evaluate complex Gaussian $G(\\xi; c, \\mu, \\Sigma)$ for block-diagonal $\\Sigma$ `(M, 2, 2)`."""
    M = S_blocks.shape[0]
    xi_m = xi.reshape((-1, M, 2))
    mu_m = mu.reshape((1, M, 2))
    diff = xi_m - mu_m  # (P, M, 2) complex
    S_inv, logdet = _inv_and_logdet_2x2(S_blocks)  # (M, 2, 2), (M,)
    quad = jnp.einsum("pmi,mij,pmj->p", diff, S_inv, diff)
    log_norm = -M * math.log(2.0 * math.pi) - 0.5 * jnp.sum(logdet)
    return c * jnp.exp(log_norm - 0.5 * quad)


def _eval_single_component_dense(xi: Array, c: Array, mu: Array, S: Array) -> Array:
    """Evaluate complex Gaussian $G(\\xi; c, \\mu, \\Sigma)$ for dense $\\Sigma$ `(2M, 2M)`."""
    M = S.shape[0] // 2
    diff = xi.reshape((-1, 2 * M)) - mu[None, :]
    chol = jnp.linalg.cholesky(S)
    # Solve chol @ y = diff^T for complex diff via real/imag split
    y_re = jax.scipy.linalg.solve_triangular(chol, diff.real.T, lower=True)
    y_im = jax.scipy.linalg.solve_triangular(chol, diff.imag.T, lower=True)
    y = y_re + 1j * y_im
    quad = jnp.sum(y * y, axis=0)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
    log_norm = -M * math.log(2.0 * math.pi) - 0.5 * logdet
    return c * jnp.exp(log_norm - 0.5 * quad)


def _as_weight_array(c: Array) -> Array:
    """Cast LCG weights preserving complex dtype when `c` is complex."""
    c_arr = jnp.asarray(c)
    if jnp.iscomplexobj(c_arr):
        return c_arr.astype(jnp.complex128)
    return c_arr.astype(jnp.float64)


def _is_shared_covariance(Sigma: Array, *, block_diag: bool, shared_cov: bool | None) -> bool:
    """Resolve whether `Sigma` represents a single covariance shared by all components."""
    if shared_cov is not None:
        return bool(shared_cov)
    return Sigma.ndim == (3 if block_diag else 2)


def _eval_shared_block(
    xi_flat: Array, c_arr: Array, mu: Array, S_blocks: Array, *, even_parity: bool
) -> Array:
    r"""Evaluate shared-covariance block-diagonal LCG using a single inversion and GEMM."""
    M = S_blocks.shape[0]
    S_inv, logdet = _inv_and_logdet_2x2(S_blocks)  # (M, 2, 2), (M,)
    log_norm = -M * math.log(2.0 * math.pi) - 0.5 * jnp.sum(logdet)
    xi_m = xi_flat.reshape((-1, M, 2))
    mu_m = mu.reshape((-1, M, 2))
    S_inv_xi = jnp.einsum("mij,pmj->pmi", S_inv, xi_m)  # (P, M, 2)
    u2 = jnp.sum(xi_m * S_inv_xi, axis=(1, 2))  # (P,)
    v2 = jnp.einsum("gmi,mij,gmj->g", mu_m, S_inv, mu_m)  # (N_G,) complex
    S_inv_xi_2d = S_inv_xi.reshape((-1, 2 * M))
    uv = (S_inv_xi_2d @ mu.real.T) + 1j * (S_inv_xi_2d @ mu.imag.T)  # (P, N_G)
    base = u2[:, None] + v2[None, :]
    total = jnp.real(jnp.exp(log_norm - 0.5 * (base - 2.0 * uv)) @ c_arr)
    if even_parity:
        total = total + jnp.real(jnp.exp(log_norm - 0.5 * (base + 2.0 * uv)) @ c_arr)
    return total


def _eval_shared_dense(
    xi_flat: Array, c_arr: Array, mu: Array, S: Array, *, even_parity: bool
) -> Array:
    r"""Evaluate shared-covariance dense LCG using one Cholesky factorization and GEMM."""
    M = S.shape[0] // 2
    chol = jnp.linalg.cholesky(S)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
    log_norm = -M * math.log(2.0 * math.pi) - 0.5 * logdet
    u = jax.scipy.linalg.solve_triangular(chol, xi_flat.T, lower=True)  # (2M, P) real
    v_re = jax.scipy.linalg.solve_triangular(chol, mu.real.T, lower=True)  # (2M, N_G)
    v_im = jax.scipy.linalg.solve_triangular(chol, mu.imag.T, lower=True)  # (2M, N_G)
    v = v_re + 1j * v_im
    u2 = jnp.sum(u * u, axis=0)  # (P,)
    v2 = jnp.sum(v * v, axis=0)  # (N_G,) holomorphic (no conj)
    uv = (u.T @ v_re) + 1j * (u.T @ v_im)  # (P, N_G)
    base = u2[:, None] + v2[None, :]
    total = jnp.real(jnp.exp(log_norm - 0.5 * (base - 2.0 * uv)) @ c_arr)
    if even_parity:
        total = total + jnp.real(jnp.exp(log_norm - 0.5 * (base + 2.0 * uv)) @ c_arr)
    return total


def wigner_eval(
    xi: Array,
    c: Array,
    alpha: Array,
    beta: Array,
    Sigma: Array,
    *,
    block_diag: bool = False,
    even_parity: bool = False,
    shared_cov: bool | None = None,
) -> Array:
    r"""Evaluate the real LCG / VMG Wigner function $W(\boldsymbol{\xi})$ at phase-space points `xi`.

    Supports both real and complex component weights `c` and automatically uses a
    single-Cholesky GEMM fast path whenever all components share a common covariance
    matrix $\Sigma$ (either passed unbatched with shape `(2M, 2M)` / `(M, 2, 2)`,
    or explicitly flagged via `shared_cov=True`).

    Parameters
    ----------
    xi : Array
        Phase-space points of shape `(..., 2M)` ordered as `(q_1, p_1, ..., q_M, p_M)`.
    c : Array
        Real or complex weights of shape `(N_G,)`.
    alpha : Array
        Real parts of Gaussian centers, shape `(N_G, 2M)`.
    beta : Array
        Imaginary parts of Gaussian centers, shape `(N_G, 2M)`.
    Sigma : Array
        Covariances of shape `(N_G, M, 2, 2)` or shared `(M, 2, 2)` if `block_diag=True`,
        else `(N_G, 2M, 2M)` or shared `(2M, 2M)`.
    block_diag : bool, optional
        Whether `Sigma` is given in per-mode $2\times 2$ block form.
    even_parity : bool, optional
        If `True`, sum $\mathrm{Re}[G(\boldsymbol{\xi}; c_i, \boldsymbol{\mu}_i, \Sigma_i) +
        G(\boldsymbol{\xi}; c_i, -\boldsymbol{\mu}_i, \Sigma_i)]$.
    shared_cov : bool or None, optional
        Force shared-covariance fast path (`True`) or per-component path (`False`).
        When `None` (default), auto-detected from `Sigma.ndim`.

    Returns
    -------
    Array
        Real Wigner values of shape `xi.shape[:-1]`.
    """
    orig_shape = xi.shape[:-1]
    xi_flat = jnp.asarray(xi, dtype=jnp.float64).reshape((-1, xi.shape[-1]))
    mu = jnp.asarray(alpha, dtype=jnp.float64) + 1j * jnp.asarray(beta, dtype=jnp.float64)
    c_arr = _as_weight_array(c)
    S_arr = jnp.asarray(Sigma, dtype=jnp.float64)
    is_shared = _is_shared_covariance(S_arr, block_diag=block_diag, shared_cov=shared_cov)
    if is_shared:
        S_single = S_arr if S_arr.ndim == (3 if block_diag else 2) else S_arr[0]
        if block_diag:
            total = _eval_shared_block(xi_flat, c_arr, mu, S_single, even_parity=even_parity)
        else:
            total = _eval_shared_dense(xi_flat, c_arr, mu, S_single, even_parity=even_parity)
        return total.reshape(orig_shape)

    eval_one = _eval_single_component_block if block_diag else _eval_single_component_dense
    vals_p = jax.vmap(lambda ci, mui, Si: eval_one(xi_flat, ci, mui, Si))(c_arr, mu, S_arr)
    total = jnp.sum(jnp.real(vals_p), axis=0)
    if even_parity:
        vals_m = jax.vmap(lambda ci, mui, Si: eval_one(xi_flat, ci, -mui, Si))(c_arr, mu, S_arr)
        total = total + jnp.sum(jnp.real(vals_m), axis=0)
    return total.reshape(orig_shape)


def wigner_observables(
    c: Array,
    alpha: Array,
    beta: Array,
    Sigma: Array,
    *,
    block_diag: bool = False,
    even_parity: bool = False,
    shared_cov: bool | None = None,
) -> dict[str, Array]:
    r"""Compute exact trace, mode occupations, 1-RDM, and global parity from an LCG / VMG Wigner state.

    Uses exact complex Gaussian moments $\int \xi_k \xi_l \mathrm{Re}[G]\,\mathrm{d}\boldsymbol{\xi}
    = \mathrm{Re}\big[c (\mu_k \mu_l + \Sigma_{kl})\big]$ and the Weyl parity identity
    $\langle \hat{\Pi} \rangle = \pi^M W(\mathbf{0})$.

    Returns
    -------
    dict[str, Array]
        Dictionary with keys ``trace``, ``n_mode``, ``n_mean``, ``g1``, and ``parity``.
    """
    c_arr = _as_weight_array(c)
    c_re = jnp.real(c_arr)
    a_arr = jnp.asarray(alpha, dtype=jnp.float64)
    b_arr = jnp.asarray(beta, dtype=jnp.float64)
    S_arr = jnp.asarray(Sigma, dtype=jnp.float64)
    M = a_arr.shape[-1] // 2
    mult = 2.0 if even_parity else 1.0
    trace = mult * jnp.sum(c_re)
    is_shared = _is_shared_covariance(S_arr, block_diag=block_diag, shared_cov=shared_cov)

    mu = a_arr + 1j * b_arr
    mu_q, mu_p = mu[:, 0::2], mu[:, 1::2]  # (N_G, M)
    qq = mult * jnp.real(jnp.einsum("g,gj,gk->jk", c_arr, mu_q, mu_q))
    pp = mult * jnp.real(jnp.einsum("g,gj,gk->jk", c_arr, mu_p, mu_p))
    qp = mult * jnp.real(jnp.einsum("g,gj,gk->jk", c_arr, mu_q, mu_p))

    if is_shared:
        S_single = S_arr if S_arr.ndim == (3 if block_diag else 2) else S_arr[0]
        if block_diag:
            qq = qq + jnp.diag(trace * S_single[:, 0, 0])
            pp = pp + jnp.diag(trace * S_single[:, 1, 1])
            qp = qp + jnp.diag(trace * S_single[:, 0, 1])
        else:
            qq = qq + trace * S_single[0::2, 0::2]
            pp = pp + trace * S_single[1::2, 1::2]
            qp = qp + trace * S_single[0::2, 1::2]
    elif block_diag:
        qq = qq + jnp.diag(mult * jnp.einsum("g,gm->m", c_re, S_arr[:, :, 0, 0]))
        pp = pp + jnp.diag(mult * jnp.einsum("g,gm->m", c_re, S_arr[:, :, 1, 1]))
        qp = qp + jnp.diag(mult * jnp.einsum("g,gm->m", c_re, S_arr[:, :, 0, 1]))
    else:
        qq = qq + mult * jnp.einsum("g,gjk->jk", c_re, S_arr[:, 0::2, 0::2])
        pp = pp + mult * jnp.einsum("g,gjk->jk", c_re, S_arr[:, 1::2, 1::2])
        qp = qp + mult * jnp.einsum("g,gjk->jk", c_re, S_arr[:, 0::2, 1::2])

    n_mode = 0.5 * (jnp.diag(qq) + jnp.diag(pp) - trace)
    g1 = 0.5 * ((qq + pp) + 1j * (qp - qp.T)) - 0.5 * trace * jnp.eye(M, dtype=jnp.float64)
    w0 = wigner_eval(
        jnp.zeros((2 * M,), dtype=jnp.float64),
        c_arr,
        a_arr,
        b_arr,
        S_arr,
        block_diag=block_diag,
        even_parity=even_parity,
        shared_cov=is_shared,
    )
    parity = (math.pi ** M) * w0
    return {
        "trace": trace,
        "n_mode": n_mode,
        "n_mean": jnp.mean(n_mode),
        "g1": g1,
        "parity": parity,
    }


# ---------------------------------------------------------------------------
# Generating function and exact holomorphic pair moments (block & dense)
# ---------------------------------------------------------------------------


def wigner_generating_function(
    J: Array,
    J_tilde: Array,
    mu_a: Array,
    Sigma_a: Array,
    mu_b: Array,
    Sigma_b: Array,
) -> Array:
    r"""Complex Gaussian pair generating function $Z_{ab}(\mathbf{J}, \tilde{\mathbf{J}})$.

    Evaluates the exact phase-space integral

    $$
    Z_{ab}(\mathbf{J}, \tilde{\mathbf{J}})
    = \int \mathrm{d}^{2M}\boldsymbol{\xi}\, e^{\mathbf{J}^{\mathsf{T}}\boldsymbol{\xi}}\,
      \mathcal{N}(\boldsymbol{\xi}; \boldsymbol{\mu}_a, \Sigma_a)\,
      \mathcal{N}(\boldsymbol{\xi} + \tilde{\mathbf{J}}; \boldsymbol{\mu}_b, \Sigma_b)
    $$

    so that mixed derivatives at $\mathbf{J} = \tilde{\mathbf{J}} = \mathbf{0}$ yield all
    generalized Gaussian moments $\int \mathcal{N}_a\, \xi_{i_1}\cdots\xi_{i_l}
    \partial_{\xi_{j_1}}\cdots\partial_{\xi_{j_k}} \mathcal{N}_b\,\mathrm{d}^{2M}\boldsymbol{\xi}$
    (compatible with `jax.experimental.jet` Taylor-mode AD).
    """
    M = Sigma_a.shape[0] // 2
    S_sum = Sigma_a + Sigma_b
    chol = jnp.linalg.cholesky(S_sum)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
    zeta = mu_b - mu_a - Sigma_a @ J - J_tilde
    y_re = jax.scipy.linalg.solve_triangular(chol, zeta.real, lower=True)
    y_im = jax.scipy.linalg.solve_triangular(chol, zeta.imag, lower=True)
    y = y_re + 1j * y_im
    quad_j = 0.5 * jnp.dot(J, Sigma_a @ J) + jnp.dot(J, mu_a)
    log_norm = -M * math.log(2.0 * math.pi) - 0.5 * logdet
    return jnp.exp(log_norm + quad_j - 0.5 * jnp.dot(y, y))


def _peak_beta_shift_block(mu: Array, S_blocks: Array) -> Array:
    r"""Return $-\tfrac{1}{2}\boldsymbol{\beta}^{\mathsf{T}}\Sigma^{-1}\boldsymbol{\beta} \le 0$ for block-diagonal `(M, 2, 2)` covariances."""
    M = S_blocks.shape[0]
    S_inv, _ = _inv_and_logdet_2x2(S_blocks)
    b = jnp.imag(mu).reshape((M, 2))
    return -0.5 * jnp.einsum("mi,mij,mj->", b, S_inv, b)


def _peak_beta_shift_dense(mu: Array, S: Array) -> Array:
    r"""Return $-\tfrac{1}{2}\boldsymbol{\beta}^{\mathsf{T}}\Sigma^{-1}\boldsymbol{\beta} \le 0$ for dense `(2M, 2M)` covariance."""
    chol = jnp.linalg.cholesky(S)
    b = jnp.imag(mu)
    y = jax.scipy.linalg.solve_triangular(chol, b, lower=True)
    return -0.5 * jnp.dot(y, y)


def pair_overlap_block(
    mu_a: Array,
    S_a: Array,
    mu_b: Array,
    S_b: Array,
    *,
    hilbert_schmidt: bool = False,
    peak_normalized: bool = False,
) -> Array:
    r"""Exact holomorphic overlap $\int \mathcal{N}_a \mathcal{N}_b\,\mathrm{d}^{2M}\boldsymbol{\xi}$ for block-diagonal covariances `(M, 2, 2)`.

    When `hilbert_schmidt=True`, omits the $(2\pi)^{-M}$ factor to return the exact
    Hilbert–Schmidt inner product $(2\pi)^M \int \mathcal{N}_a \mathcal{N}_b\,\mathrm{d}^{2M}\boldsymbol{\xi}
    = \operatorname{Tr}(\hat{\rho}_a \hat{\rho}_b)$, which stays $O(1)$ at arbitrary mode count $M$.
    When `peak_normalized=True`, includes $\exp(-\tfrac{1}{2}\boldsymbol{\beta}_a^{\mathsf{T}}\Sigma_a^{-1}\boldsymbol{\beta}_a -
    \tfrac{1}{2}\boldsymbol{\beta}_b^{\mathsf{T}}\Sigma_b^{-1}\boldsymbol{\beta}_b)$ inside the log-exponent
    so the real part of the exponent is globally $\le 0$ for all complex centers $\boldsymbol{\mu}$.
    """
    M = S_a.shape[0]
    S_inv, logdet = _inv_and_logdet_2x2(S_a + S_b)
    d = (mu_b - mu_a).reshape((M, 2))
    quad = jnp.einsum("mi,mij,mj->", d, S_inv, d)
    log_pref = 0.0 if hilbert_schmidt else -M * math.log(2.0 * math.pi)
    if peak_normalized:
        log_pref = log_pref + _peak_beta_shift_block(mu_a, S_a) + _peak_beta_shift_block(mu_b, S_b)
    return jnp.exp(log_pref - 0.5 * jnp.sum(logdet) - 0.5 * quad)


def pair_overlap_dense(
    mu_a: Array,
    S_a: Array,
    mu_b: Array,
    S_b: Array,
    *,
    hilbert_schmidt: bool = False,
    peak_normalized: bool = False,
) -> Array:
    r"""Exact holomorphic overlap $\int \mathcal{N}_a \mathcal{N}_b\,\mathrm{d}^{2M}\boldsymbol{\xi}$ for dense covariances `(2M, 2M)`.

    When `hilbert_schmidt=True`, omits the $(2\pi)^{-M}$ factor to return the exact
    Hilbert–Schmidt inner product $(2\pi)^M \int \mathcal{N}_a \mathcal{N}_b\,\mathrm{d}^{2M}\boldsymbol{\xi}$.
    When `peak_normalized=True`, evaluates peak-normalized complex Gaussians whose
    overlap exponent has real part globally $\le 0$.
    """
    M = S_a.shape[0] // 2
    chol = jnp.linalg.cholesky(S_a + S_b)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
    d = mu_b - mu_a
    y = jax.scipy.linalg.solve_triangular(chol, d.real, lower=True) + 1j * jax.scipy.linalg.solve_triangular(
        chol, d.imag, lower=True
    )
    log_pref = 0.0 if hilbert_schmidt else -M * math.log(2.0 * math.pi)
    if peak_normalized:
        log_pref = log_pref + _peak_beta_shift_dense(mu_a, S_a) + _peak_beta_shift_dense(mu_b, S_b)
    return jnp.exp(log_pref - 0.5 * logdet - 0.5 * jnp.dot(y, y))


def _wick2(m: Array, C: Array, i: int, j: int) -> Array:
    return m[..., i] * m[..., j] + C[..., i, j]


def _wick4(m: Array, C: Array, i: int, j: int, k: int, l: int) -> Array:
    mi, mj, mk, ml = m[..., i], m[..., j], m[..., k], m[..., l]
    return (
        mi * mj * mk * ml
        + mi * mj * C[..., k, l]
        + mi * mk * C[..., j, l]
        + mi * ml * C[..., j, k]
        + mj * mk * C[..., i, l]
        + mj * ml * C[..., i, k]
        + mk * ml * C[..., i, j]
        + C[..., i, j] * C[..., k, l]
        + C[..., i, k] * C[..., j, l]
        + C[..., i, l] * C[..., j, k]
    )


def _local_liouvillian_factor(
    m_loc: Array,
    C_loc: Array,
    *,
    U: float | Array,
    Delta: float | Array,
    G_re: float | Array,
    G_im: float | Array,
    gamma: float | Array,
    eta: float | Array,
) -> Array:
    r"""Evaluate exact local Wigner Lindblad expectation factor summed over all modes.

    Given per-mode effective 4-vector $m_j = (\ell_{J,q_j}, \ell_{J,p_j}, \ell_{\tilde J,q_j}, \ell_{\tilde J,p_j})$
    of shape `(M, 4)` and symmetric $4\times 4$ covariance $C_j$ of shape `(M, 4, 4)`, returns
    $\sum_{j=1}^M \langle \mathcal{L}_{\mathrm{loc}, j} \rangle_{ab} / I_{ab}$.
    """
    # Indices: 0 = q, 1 = p, 2 = dq, 3 = dp
    w02 = _wick2(m_loc, C_loc, 0, 2)
    w13 = _wick2(m_loc, C_loc, 1, 3)
    w12 = _wick2(m_loc, C_loc, 1, 2)
    w03 = _wick2(m_loc, C_loc, 0, 3)

    # Detuning -Delta a^dag a and two-boson drive (G/2) a^dag^2 + h.c.
    acc = Delta * (w12 - w03) + G_re * (w12 + w03) - G_im * (w02 - w13)

    # Single-boson loss gamma D[a]
    w22 = _wick2(m_loc, C_loc, 2, 2)
    w33 = _wick2(m_loc, C_loc, 3, 3)
    acc = acc + 0.5 * gamma * (w02 + w13 + 2.0 + 0.5 * (w22 + w33))

    # Kerr nonlinearity (U/2) a^dag^2 a^2
    if not (isinstance(U, (int, float)) and U == 0.0):
        w_kerr = 0.5 * (
            _wick4(m_loc, C_loc, 0, 0, 0, 3)
            + _wick4(m_loc, C_loc, 1, 1, 0, 3)
            - _wick4(m_loc, C_loc, 0, 0, 1, 2)
            - _wick4(m_loc, C_loc, 1, 1, 1, 2)
            + 2.0 * (w12 - w03)
            + 0.25
            * (
                _wick4(m_loc, C_loc, 1, 2, 2, 2)
                - _wick4(m_loc, C_loc, 0, 3, 3, 3)
                - _wick4(m_loc, C_loc, 0, 3, 2, 2)
                + _wick4(m_loc, C_loc, 1, 2, 3, 3)
            )
        )
        acc = acc + U * w_kerr

    # Two-boson loss eta D[a^2] (exact Bopp expansion verified to 1e-15 against Fock ED)
    if not (isinstance(eta, (int, float)) and eta == 0.0):
        w00 = _wick2(m_loc, C_loc, 0, 0)
        w11 = _wick2(m_loc, C_loc, 1, 1)
        w_eta = (
            0.5
            * (
                _wick4(m_loc, C_loc, 0, 0, 0, 2)
                + _wick4(m_loc, C_loc, 0, 1, 1, 2)
                + _wick4(m_loc, C_loc, 1, 1, 1, 3)
                + _wick4(m_loc, C_loc, 0, 0, 1, 3)
            )
            + 2.0 * (w00 + w11)
            + (w02 + w13)
            + 0.5
            * (
                _wick4(m_loc, C_loc, 0, 0, 2, 2)
                + _wick4(m_loc, C_loc, 0, 0, 3, 3)
                + _wick4(m_loc, C_loc, 1, 1, 2, 2)
                + _wick4(m_loc, C_loc, 1, 1, 3, 3)
            )
            + 0.125
            * (
                _wick4(m_loc, C_loc, 0, 2, 2, 2)
                + _wick4(m_loc, C_loc, 1, 3, 3, 3)
                + _wick4(m_loc, C_loc, 0, 2, 3, 3)
                + _wick4(m_loc, C_loc, 1, 3, 2, 2)
            )
        )
        acc = acc + eta * w_eta
    return jnp.sum(acc)


def liouvillian_pair_holomorphic_block(
    mu_a: Array,
    S_a: Array,
    mu_b: Array,
    S_b: Array,
    *,
    U: float | Array = 0.0,
    Delta: float | Array = 0.0,
    G_re: float | Array = 0.0,
    G_im: float | Array = 0.0,
    gamma: float | Array = 0.0,
    eta: float | Array = 0.0,
    hop_edges: Array | None = None,
    J_hop: float | Array = 0.0,
    nonlocal_edges: Array | None = None,
    kappa: float | Array = 0.0,
    hilbert_schmidt: bool = False,
    peak_normalized: bool = False,
) -> Array:
    r"""Exact holomorphic Lindblad matrix element $\int \mathcal{N}_a \mathcal{L}_W[\mathcal{N}_b]\,\mathrm{d}^{2M}\boldsymbol{\xi}$ for block-diagonal covariances `(M, 2, 2)`.

    Runs in $O(M + |E|)$ time per Gaussian pair with zero dense $2M\times 2M$ matrix inversions.
    When `hilbert_schmidt=True`, includes the $(2\pi)^M$ Hilbert–Schmidt metric factor.
    When `peak_normalized=True`, evaluates peak-normalized complex Gaussians (real exponent $\le 0$).
    """
    M = S_a.shape[0]
    S_inv, logdet = _inv_and_logdet_2x2(S_a + S_b)
    ma = mu_a.reshape((M, 2))
    mb = mu_b.reshape((M, 2))
    d = mb - ma
    quad = jnp.einsum("mi,mij,mj->", d, S_inv, d)
    log_pref = 0.0 if hilbert_schmidt else -M * math.log(2.0 * math.pi)
    if peak_normalized:
        log_pref = log_pref + _peak_beta_shift_block(mu_a, S_a) + _peak_beta_shift_block(mu_b, S_b)
    I_ab = jnp.exp(log_pref - 0.5 * jnp.sum(logdet) - 0.5 * quad)

    lJ = ma + jnp.einsum("mij,mjk,mk->mi", S_a, S_inv, d)  # (M, 2)
    lJt = jnp.einsum("mij,mj->mi", S_inv, d)  # (M, 2)
    m_loc = jnp.concatenate([lJ, lJt], axis=-1)  # (M, 4)

    Q_JJ = S_a - jnp.einsum("mij,mjk,mkl->mil", S_a, S_inv, S_a)
    Q_JJt = -jnp.einsum("mij,mjk->mik", S_a, S_inv)
    Q_JtJt = -S_inv
    top = jnp.concatenate([Q_JJ, Q_JJt], axis=-1)
    bot = jnp.concatenate([jnp.swapaxes(Q_JJt, -1, -2), Q_JtJt], axis=-1)
    C_loc = jnp.concatenate([top, bot], axis=-2)  # (M, 4, 4)

    # Effective per-site single-boson loss includes local part of any nonlocal jump kappa D[a_i + a_j]
    gamma_eff = jnp.broadcast_to(jnp.asarray(gamma, dtype=jnp.float64), (M,))
    if nonlocal_edges is not None and nonlocal_edges.shape[0] > 0:
        ei, ej = nonlocal_edges[:, 0], nonlocal_edges[:, 1]
        gamma_eff = gamma_eff.at[ei].add(kappa).at[ej].add(kappa)

    factor = _local_liouvillian_factor(
        m_loc, C_loc, U=U, Delta=Delta, G_re=G_re, G_im=G_im, gamma=gamma_eff, eta=eta
    )

    # For block-diagonal covariances, inter-mode covariances vanish so <s_i s_j> = m_i * m_j!
    if hop_edges is not None and hop_edges.shape[0] > 0:
        ei, ej = hop_edges[:, 0], hop_edges[:, 1]
        # H_J = -J_hop sum_{<i,j>} (a_i^dag a_j + h.c.) -> -J_hop (q_i dp_j + q_j dp_i - p_i dq_j - p_j dq_i)
        hop_term = (
            lJ[ei, 0] * lJt[ej, 1]
            + lJ[ej, 0] * lJt[ei, 1]
            - lJ[ei, 1] * lJt[ej, 0]
            - lJ[ej, 1] * lJt[ei, 0]
        )
        factor = factor - J_hop * jnp.sum(hop_term)

    if nonlocal_edges is not None and nonlocal_edges.shape[0] > 0:
        ei, ej = nonlocal_edges[:, 0], nonlocal_edges[:, 1]
        # Cross term of kappa D[a_i + a_j]: (kappa/2) (q_i dq_j + q_j dq_i + p_i dp_j + p_j dp_i + dq_i dq_j + dp_i dp_j)
        cross_term = (
            lJ[ei, 0] * lJt[ej, 0]
            + lJ[ej, 0] * lJt[ei, 0]
            + lJ[ei, 1] * lJt[ej, 1]
            + lJ[ej, 1] * lJt[ei, 1]
            + lJt[ei, 0] * lJt[ej, 0]
            + lJt[ei, 1] * lJt[ej, 1]
        )
        factor = factor + 0.5 * kappa * jnp.sum(cross_term)

    return I_ab * factor


def liouvillian_pair_holomorphic_dense(
    mu_a: Array,
    S_a: Array,
    mu_b: Array,
    S_b: Array,
    *,
    U: float | Array = 0.0,
    Delta: float | Array = 0.0,
    G_re: float | Array = 0.0,
    G_im: float | Array = 0.0,
    gamma: float | Array = 0.0,
    eta: float | Array = 0.0,
    hop_edges: Array | None = None,
    J_hop: float | Array = 0.0,
    nonlocal_edges: Array | None = None,
    kappa: float | Array = 0.0,
    hilbert_schmidt: bool = False,
    peak_normalized: bool = False,
) -> Array:
    r"""Exact holomorphic Lindblad matrix element $\int \mathcal{N}_a \mathcal{L}_W[\mathcal{N}_b]\,\mathrm{d}^{2M}\boldsymbol{\xi}$ for general dense covariances `(2M, 2M)`.

    When `hilbert_schmidt=True`, includes the $(2\pi)^M$ Hilbert–Schmidt metric factor.
    When `peak_normalized=True`, evaluates peak-normalized complex Gaussians (real exponent $\le 0$).
    """
    M = S_a.shape[0] // 2
    S_sum = S_a + S_b
    chol = jnp.linalg.cholesky(S_sum)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
    S_inv = jax.scipy.linalg.cho_solve((chol, True), jnp.eye(2 * M, dtype=jnp.float64))

    d = mu_b - mu_a
    quad = jnp.dot(d, S_inv @ d)
    log_pref = 0.0 if hilbert_schmidt else -M * math.log(2.0 * math.pi)
    if peak_normalized:
        log_pref = log_pref + _peak_beta_shift_dense(mu_a, S_a) + _peak_beta_shift_dense(mu_b, S_b)
    I_ab = jnp.exp(log_pref - 0.5 * logdet - 0.5 * quad)

    lJ = mu_a + S_a @ (S_inv @ d)  # (2M,)
    lJt = S_inv @ d  # (2M,)
    Q_JJ = S_a - S_a @ S_inv @ S_a
    Q_JJt = -S_a @ S_inv
    Q_JtJt = -S_inv

    # Extract per-mode 4-vectors (q_m, p_m, dq_m, dp_m) and 4x4 local covariances
    lJ_m = lJ.reshape((M, 2))
    lJt_m = lJt.reshape((M, 2))
    m_loc = jnp.concatenate([lJ_m, lJt_m], axis=-1)

    idx_m = jnp.arange(M)
    Q_JJ_b = Q_JJ.reshape((M, 2, M, 2))[idx_m, :, idx_m, :]
    Q_JJt_b = Q_JJt.reshape((M, 2, M, 2))[idx_m, :, idx_m, :]
    Q_JtJt_b = Q_JtJt.reshape((M, 2, M, 2))[idx_m, :, idx_m, :]
    top = jnp.concatenate([Q_JJ_b, Q_JJt_b], axis=-1)
    bot = jnp.concatenate([jnp.swapaxes(Q_JJt_b, -1, -2), Q_JtJt_b], axis=-1)
    C_loc = jnp.concatenate([top, bot], axis=-2)

    gamma_eff = jnp.broadcast_to(jnp.asarray(gamma, dtype=jnp.float64), (M,))
    if nonlocal_edges is not None and nonlocal_edges.shape[0] > 0:
        ei, ej = nonlocal_edges[:, 0], nonlocal_edges[:, 1]
        gamma_eff = gamma_eff.at[ei].add(kappa).at[ej].add(kappa)

    factor = _local_liouvillian_factor(
        m_loc, C_loc, U=U, Delta=Delta, G_re=G_re, G_im=G_im, gamma=gamma_eff, eta=eta
    )

    if hop_edges is not None and hop_edges.shape[0] > 0:
        ei, ej = hop_edges[:, 0], hop_edges[:, 1]
        qi, pi = 2 * ei, 2 * ei + 1
        qj, pj = 2 * ej, 2 * ej + 1
        hop_term = (
            (lJ[qi] * lJt[pj] + Q_JJt[qi, pj])
            + (lJ[qj] * lJt[pi] + Q_JJt[qj, pi])
            - (lJ[pi] * lJt[qj] + Q_JJt[pi, qj])
            - (lJ[pj] * lJt[qi] + Q_JJt[pj, qi])
        )
        factor = factor - J_hop * jnp.sum(hop_term)

    if nonlocal_edges is not None and nonlocal_edges.shape[0] > 0:
        ei, ej = nonlocal_edges[:, 0], nonlocal_edges[:, 1]
        qi, pi = 2 * ei, 2 * ei + 1
        qj, pj = 2 * ej, 2 * ej + 1
        cross_term = (
            (lJ[qi] * lJt[qj] + Q_JJt[qi, qj])
            + (lJ[qj] * lJt[qi] + Q_JJt[qj, qi])
            + (lJ[pi] * lJt[pj] + Q_JJt[pi, pj])
            + (lJ[pj] * lJt[pi] + Q_JJt[pj, pi])
            + (lJt[qi] * lJt[qj] + Q_JtJt[qi, qj])
            + (lJt[pi] * lJt[pj] + Q_JtJt[pi, pj])
        )
        factor = factor + 0.5 * kappa * jnp.sum(cross_term)

    return I_ab * factor


# ---------------------------------------------------------------------------
# Gaussian CPTP channels (shared primitive for open Gaussian circuits)
# ---------------------------------------------------------------------------


def gaussian_cptp_channel(mu: Array, Sigma: Array, X: Array, Y: Array) -> tuple[Array, Array]:
    r"""Apply a Gaussian completely positive trace-preserving (CPTP) channel.

    Maps Gaussian moments $(\boldsymbol{\mu}, \Sigma) \mapsto (X \boldsymbol{\mu}, X \Sigma X^{\mathsf{T}} + Y)$
    where $Y + \tfrac{i}{2}(\Omega - X\Omega X^{\mathsf{T}}) \succeq 0$ ensures complete positivity.

    Parameters
    ----------
    mu : Array
        Mean vector of shape `(..., 2M)`.
    Sigma : Array
        Covariance matrix of shape `(..., 2M, 2M)`.
    X : Array
        Linear scaling/symplectic contraction matrix of shape `(2M, 2M)`.
    Y : Array
        Symmetric additive noise covariance of shape `(2M, 2M)`.

    Returns
    -------
    tuple[Array, Array]
        Updated `(mu_out, Sigma_out)`.
    """
    mu_out = jnp.einsum("ij,...j->...i", X, mu)
    S_out = jnp.einsum("ij,...jk,lk->...il", X, Sigma, X) + Y
    S_out = 0.5 * (S_out + jnp.swapaxes(S_out, -1, -2))
    return mu_out, S_out


# ---------------------------------------------------------------------------
# LCG bosonic-qubit primitives: tensor product, pruning, homodyne, GKP/cat/Fock
# (Bourassa et al., PRX Quantum 2, 040315 (2021), arXiv:2103.05530)
# ---------------------------------------------------------------------------


def lcg_kron(
    c1: Array,
    mu1: Array,
    S1: Array,
    c2: Array,
    mu2: Array,
    S2: Array,
) -> tuple[Array, Array, Array]:
    r"""Tensor product of two multi-mode LCG Wigner states (`2103.05530` Sec. VI.A).

    Forms outer-product weights $c_{ij} = c^{(1)}_i c^{(2)}_j$, concatenated complex
    means $(\boldsymbol{\mu}^{(1)}_i, \boldsymbol{\mu}^{(2)}_j)$, and block-diagonal
    covariances $\Sigma^{(1)} \oplus \Sigma^{(2)}$. Preserves shared covariance shape
    `(2(M1 + M2), 2(M1 + M2))` when both inputs are 2D shared covariances; otherwise
    returns per-component `(N1 * N2, 2(M1 + M2), 2(M1 + M2))` covariances.
    """
    c1_a, c2_a = _as_weight_array(c1), _as_weight_array(c2)
    mu1_a = jnp.asarray(mu1)
    mu2_a = jnp.asarray(mu2)
    S1_a = jnp.asarray(S1, dtype=jnp.float64)
    S2_a = jnp.asarray(S2, dtype=jnp.float64)
    n1, n2 = c1_a.shape[0], c2_a.shape[0]

    c12 = (c1_a[:, None] * c2_a[None, :]).reshape((-1,))
    mu12 = jnp.concatenate(
        [jnp.repeat(mu1_a, n2, axis=0), jnp.tile(mu2_a, (n1, 1))],
        axis=1,
    )
    if S1_a.ndim == 2 and S2_a.ndim == 2:
        S12 = jax.scipy.linalg.block_diag(S1_a, S2_a)
        return c12, mu12, S12

    S1_b = jnp.broadcast_to(S1_a[None, :, :], (n1, *S1_a.shape)) if S1_a.ndim == 2 else S1_a
    S2_b = jnp.broadcast_to(S2_a[None, :, :], (n2, *S2_a.shape)) if S2_a.ndim == 2 else S2_a
    S1_rep = jnp.repeat(S1_b, n2, axis=0)
    S2_tile = jnp.tile(S2_b, (n1, 1, 1))
    S12 = jax.vmap(jax.scipy.linalg.block_diag)(S1_rep, S2_tile)
    return c12, mu12, S12


def lcg_prune(
    c: Array,
    mu: Array,
    Sigma: Array,
    *,
    tol: float = 1e-10,
    relative: bool = True,
) -> tuple[Array, Array, Array]:
    r"""Drop LCG components with negligible weight $|c_i| \le \mathrm{tol}$.

    When `relative=True` (default), compares $|c_i| > \mathrm{tol} \cdot \max_j |c_j|$.
    Always retains at least the maximum-weight component so the returned state is non-empty.
    """
    c_np = np.asarray(c)
    mu_np = np.asarray(mu)
    S_np = np.asarray(Sigma, dtype=np.float64)
    mags = np.abs(c_np)
    scale = float(np.max(mags)) if relative and mags.size > 0 else 1.0
    keep = mags > float(tol) * scale
    if not np.any(keep):
        keep = np.zeros_like(keep)
        keep[int(np.argmax(mags))] = True
    c_out = _as_weight_array(c_np[keep])
    mu_out = jnp.asarray(mu_np[keep])
    S_out = jnp.asarray(S_np if S_np.ndim == 2 else S_np[keep], dtype=jnp.float64)
    return c_out, mu_out, S_out


def lcg_compress(
    c: Array,
    mu: Array,
    Sigma: Array,
    *,
    tol: float = 1e-10,
    merge_tol: float = 1e-8,
    relative: bool = True,
) -> tuple[Array, Array, Array]:
    r"""Merge identical-center/covariance LCG duplicates and prune negligible weights.

    Groups components whose complex centers $\boldsymbol{\mu}_i$ (and covariances
    $\Sigma_i$ when per-component) agree within `merge_tol`, sums their real or complex
    weights, and drops merged terms with negligible magnitude via `lcg_prune`.
    """
    c_np = np.asarray(c)
    mu_np = np.asarray(mu)
    S_np = np.asarray(Sigma, dtype=np.float64)
    is_shared = S_np.ndim == 2
    n_g = c_np.shape[0]
    if n_g == 0:
        return _as_weight_array(c_np), jnp.asarray(mu_np), jnp.asarray(S_np, dtype=jnp.float64)

    feats = [np.real(mu_np).astype(np.float64), np.imag(mu_np).astype(np.float64)]
    if not is_shared:
        feats.append(S_np.reshape((n_g, -1)))
    feat_mat = np.concatenate(feats, axis=1)
    keys = np.round(feat_mat / float(merge_tol)).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)

    if np.iscomplexobj(c_np):
        c_u = np.bincount(inv, weights=c_np.real) + 1j * np.bincount(inv, weights=c_np.imag)
    else:
        c_u = np.bincount(inv, weights=c_np.astype(np.float64))

    d = mu_np.shape[1]
    mu_re = np.stack([np.bincount(inv, weights=np.real(mu_np[:, k])) / counts for k in range(d)], axis=1)
    if np.iscomplexobj(mu_np):
        mu_im = np.stack([np.bincount(inv, weights=np.imag(mu_np[:, k])) / counts for k in range(d)], axis=1)
        mu_u = mu_re + 1j * mu_im
    else:
        mu_u = mu_re

    if is_shared:
        S_u = S_np
    else:
        S_flat = S_np.reshape((n_g, -1))
        S_u = np.stack(
            [np.bincount(inv, weights=S_flat[:, k]) / counts for k in range(S_flat.shape[1])],
            axis=1,
        ).reshape((-1, d, d))
        S_u = 0.5 * (S_u + np.swapaxes(S_u, -1, -2))

    return lcg_prune(c_u, mu_u, S_u, tol=tol, relative=relative)


def _normalize_meas_indices(meas_indices: int | Sequence[int], dim: int) -> tuple[int, ...]:
    idx = (int(meas_indices),) if isinstance(meas_indices, (int, np.integer)) else tuple(int(i) for i in meas_indices)
    if len(idx) == 0:
        raise ValueError("meas_indices must be non-empty.")
    if any(i < 0 or i >= dim for i in idx):
        raise ValueError(f"meas_indices {idx} out of range for phase-space dimension {dim}.")
    if len(set(idx)) != len(idx):
        raise ValueError(f"meas_indices {idx} must be unique.")
    return idx


def _default_keep_indices(meas_idx: tuple[int, ...], dim: int) -> tuple[int, ...]:
    """Keep all quadratures of modes that do not appear in `meas_idx`."""
    meas_modes = {i // 2 for i in meas_idx}
    return tuple(k for k in range(dim) if (k // 2) not in meas_modes)


def homodyne_marginal(
    x: Array,
    c: Array,
    mu: Array,
    Sigma: Array,
    meas_indices: int | Sequence[int],
    *,
    meas_cov: Array | None = None,
    shared_cov: bool | None = None,
) -> Array:
    r"""Evaluate exact homodyne quadrature marginal probability density $p(\mathbf{x}_B)$ (`2103.05530` Eq. 10).

    For quadrature subset $B =$ `meas_indices` with optional additive detector noise
    covariance $\Sigma_{\mathrm{meas}}$, evaluates

    $$
    p(\mathbf{x}_B) = \mathrm{Re}\!\left[\sum_{m=1}^{N_{\mathrm{G}}}
      \frac{c_m}{(2\pi)^{|B|/2} \sqrt{\det S_m}}
      \exp\!\left(-\frac{1}{2}(\mathbf{x}_B - \boldsymbol{\mu}_{m,B})^{\mathsf{T}}
      S_m^{-1} (\mathbf{x}_B - \boldsymbol{\mu}_{m,B})\right)\right],
    $$

    where $S_m = \Sigma_{m,BB} + \Sigma_{\mathrm{meas}}$.

    Parameters
    ----------
    x : Array
        Query outcomes of shape `(..., |B|)` (or `(...)` when `|B| == 1`).
    c, mu, Sigma : Array
        LCG weights `(N_G,)`, complex means `(N_G, 2M)`, and dense shared `(2M, 2M)`
        or per-component `(N_G, 2M, 2M)` covariances.
    meas_indices : int or Sequence[int]
        Quadrature indices $B \subset \{0, \dots, 2M - 1\}$ in interleaved `(q_1, p_1, ...)` order.
    meas_cov : Array or None, optional
        Additive symmetric positive-semidefinite measurement covariance `(len(B), len(B))`.
    shared_cov : bool or None, optional
        Override auto-detection of shared covariance.

    Returns
    -------
    Array
        Real marginal probability density at `x`.
    """
    mu_a = jnp.asarray(mu)
    c_arr = _as_weight_array(c)
    S_arr = jnp.asarray(Sigma, dtype=jnp.float64)
    dim = mu_a.shape[-1]
    b_idx = _normalize_meas_indices(meas_indices, dim)
    k_b = len(b_idx)
    b_arr = jnp.asarray(b_idx, dtype=jnp.int32)

    x_in = jnp.asarray(x, dtype=jnp.float64)
    if k_b == 1 and (x_in.ndim == 0 or x_in.shape[-1] != 1):
        orig_shape = x_in.shape
        x_flat = x_in.reshape((-1, 1))
    else:
        orig_shape = x_in.shape[:-1]
        x_flat = x_in.reshape((-1, k_b))

    mu_B = mu_a[:, b_arr]  # (N_G, k_b)
    is_shared = _is_shared_covariance(S_arr, block_diag=False, shared_cov=shared_cov)
    noise = jnp.zeros((k_b, k_b), dtype=jnp.float64) if meas_cov is None else jnp.asarray(meas_cov, dtype=jnp.float64)

    if is_shared:
        S_single = S_arr if S_arr.ndim == 2 else S_arr[0]
        S_B = S_single[jnp.ix_(b_arr, b_arr)] + noise
        S_B = 0.5 * (S_B + S_B.T)
        chol = jnp.linalg.cholesky(S_B)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
        log_norm = -0.5 * k_b * math.log(2.0 * math.pi) - 0.5 * logdet
        u = jax.scipy.linalg.solve_triangular(chol, x_flat.T, lower=True)  # (k_b, P)
        v_re = jax.scipy.linalg.solve_triangular(chol, mu_B.real.T, lower=True)
        v_im = jax.scipy.linalg.solve_triangular(chol, mu_B.imag.T, lower=True)
        v = v_re + 1j * v_im
        quad = jnp.sum(u * u, axis=0)[:, None] + jnp.sum(v * v, axis=0)[None, :] - 2.0 * ((u.T @ v_re) + 1j * (u.T @ v_im))
        vals = jnp.real(jnp.exp(log_norm - 0.5 * quad) @ c_arr)
        return vals.reshape(orig_shape)

    S_B_all = S_arr[:, b_arr, :][:, :, b_arr] + noise[None, :, :]
    S_B_all = 0.5 * (S_B_all + jnp.swapaxes(S_B_all, -1, -2))

    def _eval_one(ci: Array, mui: Array, Si: Array) -> Array:
        diff = x_flat - mui[None, :]
        chol = jnp.linalg.cholesky(Si)
        y = jax.scipy.linalg.solve_triangular(chol, diff.real.T, lower=True) + 1j * jax.scipy.linalg.solve_triangular(
            chol, diff.imag.T, lower=True
        )
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
        return ci * jnp.exp(-0.5 * k_b * math.log(2.0 * math.pi) - 0.5 * logdet - 0.5 * jnp.sum(y * y, axis=0))

    total = jnp.sum(jnp.real(jax.vmap(_eval_one)(c_arr, mu_B, S_B_all)), axis=0)
    return total.reshape(orig_shape)


def homodyne_conditional(
    outcomes: Array | float,
    c: Array,
    mu: Array,
    Sigma: Array,
    meas_indices: int | Sequence[int],
    *,
    keep_indices: Sequence[int] | None = None,
    meas_cov: Array | None = None,
    shared_cov: bool | None = None,
) -> tuple[Array, Array, Array, Array]:
    r"""Exact Gaussian homodyne conditional state update (`2103.05530` Eqs. 11–14).

    Conditions an LCG state $(c, \boldsymbol{\mu}, \Sigma)$ on observing quadrature
    outcomes $\mathbf{r}_B$ on indices $B =$ `meas_indices` (with optional detector
    noise covariance $\Sigma_{\mathrm{meas}}$) and retains quadratures $A =$ `keep_indices`
    (by default, all quadratures belonging to the unmeasured modes):

    $$
    \tilde{\Sigma}_{m,AA} = \Sigma_{m,AA} - \Sigma_{m,AB} S_m^{-1} \Sigma_{m,BA},
    \qquad
    \tilde{\boldsymbol{\mu}}_{m,A} = \boldsymbol{\mu}_{m,A}
      + \Sigma_{m,AB} S_m^{-1} (\mathbf{r}_B - \boldsymbol{\mu}_{m,B}),
    $$

    with log-stabilized renormalized weights $\tilde{c}_m = c_m \mathcal{N}(\mathbf{r}_B; \boldsymbol{\mu}_{m,B}, S_m) / p(\mathbf{r}_B)$,
    where $S_m = \Sigma_{m,BB} + \Sigma_{\mathrm{meas}}$.

    Returns
    -------
    tuple[Array, Array, Array, Array]
        `(c_cond, mu_cond, Sigma_cond, prob)` where `prob` is the outcome probability
        density $p(\mathbf{r}_B)$. Preserves shared 2D covariance shape when the input
        covariance is shared.
    """
    mu_a = jnp.asarray(mu)
    c_arr = _as_weight_array(c)
    S_arr = jnp.asarray(Sigma, dtype=jnp.float64)
    dim = mu_a.shape[-1]
    b_idx = _normalize_meas_indices(meas_indices, dim)
    a_idx = _default_keep_indices(b_idx, dim) if keep_indices is None else tuple(int(i) for i in keep_indices)
    k_b = len(b_idx)
    b_arr = jnp.asarray(b_idx, dtype=jnp.int32)
    a_arr = jnp.asarray(a_idx, dtype=jnp.int32)

    r_B = jnp.atleast_1d(jnp.asarray(outcomes, dtype=jnp.float64))
    if r_B.shape != (k_b,):
        raise ValueError(f"Expected outcomes of shape ({k_b},), got {r_B.shape}.")

    noise = jnp.zeros((k_b, k_b), dtype=jnp.float64) if meas_cov is None else jnp.asarray(meas_cov, dtype=jnp.float64)
    is_shared = _is_shared_covariance(S_arr, block_diag=False, shared_cov=shared_cov)
    log_2pi_half = -0.5 * k_b * math.log(2.0 * math.pi)

    if is_shared:
        S_single = S_arr if S_arr.ndim == 2 else S_arr[0]
        S_AA = S_single[jnp.ix_(a_arr, a_arr)]
        S_AB = S_single[jnp.ix_(a_arr, b_arr)]
        S_BB = S_single[jnp.ix_(b_arr, b_arr)] + noise
        S_BB = 0.5 * (S_BB + S_BB.T)
        chol = jnp.linalg.cholesky(S_BB)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
        K_AB = jax.scipy.linalg.cho_solve((chol, True), S_AB.T).T  # S_AB @ S_BB^{-1}, shape (|A|, |B|)
        S_cond = S_AA - K_AB @ S_AB.T
        S_cond = 0.5 * (S_cond + S_cond.T)

        dm = r_B[None, :] - mu_a[:, b_arr]  # (N_G, |B|) complex
        mu_cond = mu_a[:, a_arr] + dm @ K_AB.T
        y_re = jax.scipy.linalg.solve_triangular(chol, dm.real.T, lower=True)
        y_im = jax.scipy.linalg.solve_triangular(chol, dm.imag.T, lower=True)
        y = y_re + 1j * y_im
        log_g = log_2pi_half - 0.5 * logdet - 0.5 * jnp.sum(y * y, axis=0)
        shift = jnp.max(jnp.real(log_g))
        w_unnorm = c_arr * jnp.exp(log_g - shift)
        denom = jnp.real(jnp.sum(w_unnorm))
        safe_denom = jnp.where(jnp.abs(denom) > 1e-300, denom, 1.0)
        c_cond = w_unnorm / safe_denom
        prob = denom * jnp.exp(shift)
        return c_cond, mu_cond, S_cond, prob

    def _cond_one(mui: Array, Si: Array):
        S_AA = Si[jnp.ix_(a_arr, a_arr)]
        S_AB = Si[jnp.ix_(a_arr, b_arr)]
        S_BB = Si[jnp.ix_(b_arr, b_arr)] + noise
        S_BB = 0.5 * (S_BB + S_BB.T)
        chol = jnp.linalg.cholesky(S_BB)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
        K_AB = jax.scipy.linalg.cho_solve((chol, True), S_AB.T).T
        S_c = S_AA - K_AB @ S_AB.T
        S_c = 0.5 * (S_c + S_c.T)
        dm = r_B - mui[b_arr]
        mu_c = mui[a_arr] + K_AB @ dm
        y = jax.scipy.linalg.solve_triangular(chol, dm.real, lower=True) + 1j * jax.scipy.linalg.solve_triangular(
            chol, dm.imag, lower=True
        )
        log_g = log_2pi_half - 0.5 * logdet - 0.5 * jnp.dot(y, y)
        return mu_c, S_c, log_g

    mu_cond, S_cond, log_g = jax.vmap(_cond_one)(mu_a, S_arr)
    shift = jnp.max(jnp.real(log_g))
    w_unnorm = c_arr * jnp.exp(log_g - shift)
    denom = jnp.real(jnp.sum(w_unnorm))
    safe_denom = jnp.where(jnp.abs(denom) > 1e-300, denom, 1.0)
    c_cond = w_unnorm / safe_denom
    prob = denom * jnp.exp(shift)
    return c_cond, mu_cond, S_cond, prob


def gkp_bin_probability(
    c: Array,
    mu_1d: Array,
    var_1d: Array | float,
    *,
    spacing: float = math.sqrt(math.pi),
    n_terms: int | None = None,
) -> Array:
    r"""Exact periodic GKP even-bin probability via analytic Fourier–Gaussian convolution (`2103.05530`).

    Integrates the 1D quadrature marginal $p(x) = \mathrm{Re}\sum_m c_m \mathcal{N}(x; \mu_m, \sigma_m^2)$
    over the even GKP bins $\bigcup_{n \in \mathbb{Z}} [(2n - \tfrac{1}{2}) s,\, (2n + \tfrac{1}{2}) s]$
    with grid spacing $s =$ `spacing` ($\sqrt{\pi}$ for square-lattice GKP at $\hbar = 1$):

    $$
    P_{\mathrm{even}} = \mathrm{Re}\!\left[
      \frac{1}{2} \sum_m c_m
      + \frac{2}{\pi} \sum_{k=0}^{K-1} \frac{(-1)^k}{2k + 1}
        \sum_m c_m \exp\!\left(-\frac{1}{2} \omega_k^2 \sigma_m^2\right) \cos(\omega_k \mu_m)
    \right],
    \qquad \omega_k = \frac{(2k + 1)\pi}{s}.
    $$

    The corresponding logical Pauli expectation is $\langle \bar{Z} \rangle = 2 P_{\mathrm{even}} - 1$.
    """
    c_arr = _as_weight_array(c)
    mu_arr = jnp.asarray(mu_1d)
    var_arr = jnp.asarray(var_1d, dtype=jnp.float64)
    w0 = math.pi / float(spacing)
    if n_terms is None:
        v_min = max(float(np.min(np.asarray(var_arr))), 1e-6)
        m_max = max(14, int(math.ceil(math.sqrt(74.0 / v_min) / (2.0 * w0))))
    else:
        m_max = int(n_terms)
    ms = jnp.arange(m_max, dtype=jnp.float64)
    k = (2.0 * ms + 1.0) * w0
    base = (2.0 / math.pi) * ((-1.0) ** ms) / (2.0 * ms + 1.0)
    cos_mk = jnp.cos(mu_arr[:, None] * k[None, :])  # (N_G, m_max)
    if var_arr.ndim == 0:
        coeffs = base * jnp.exp(-0.5 * (k * k) * var_arr)
        total = 0.5 * jnp.sum(c_arr) + jnp.dot(coeffs, c_arr @ cos_mk)
    else:
        damp = jnp.exp(-0.5 * var_arr[:, None] * (k * k)[None, :])
        total = 0.5 * jnp.sum(c_arr) + jnp.sum((c_arr[:, None] * damp * cos_mk) * base[None, :])
    return jnp.real(total)


def cat_lcg_params(
    alpha: complex | float,
    parity: int = 1,
) -> tuple[Array, Array, Array]:
    r"""Exact 4-component complex-center LCG for cat state $|\mathrm{cat}_\pm(\alpha)\rangle$ (`2103.05530` Eq. 27).

    Returns `(c, mu, Sigma)` with shared vacuum covariance $\Sigma = \tfrac{1}{2} I_2$
    for $|\psi\rangle \propto |\alpha\rangle + \mathrm{parity}\, |-\alpha\rangle$ (`parity` $\in \{+1, -1\}$).
    """
    if parity not in (1, -1):
        raise ValueError(f"parity must be +1 or -1, got {parity!r}.")
    a_c = complex(alpha)
    a2 = abs(a_c) ** 2
    sgn = float(parity)
    norm = 1.0 / (2.0 * (1.0 + sgn * math.exp(-2.0 * a2)))
    c_off = sgn * norm * math.exp(-2.0 * a2)
    c = jnp.asarray([norm, norm, c_off, c_off], dtype=jnp.float64)
    s2 = math.sqrt(2.0)
    ar, ai = a_c.real, a_c.imag
    mu = jnp.asarray(
        [
            [s2 * ar, s2 * ai],
            [-s2 * ar, -s2 * ai],
            [1j * s2 * ai, -1j * s2 * ar],
            [-1j * s2 * ai, 1j * s2 * ar],
        ],
        dtype=jnp.complex128,
    )
    Sigma = 0.5 * jnp.eye(2, dtype=jnp.float64)
    return c, mu, Sigma


def fock_lcg_params(
    n: int,
    *,
    r: float | None = None,
) -> tuple[Array, Array, Array]:
    r"""$(n + 1)$-component thermal-Gaussian LCG for Fock state $|n\rangle\langle n|$ (`2103.05530` Eq. 64).

    Represents $|n\rangle\langle n|$ as a signed linear combination of $n + 1$ zero-mean
    isotropic thermal Gaussians with variances $\sigma_m^2 = \tfrac{1}{2}\frac{1 + x_m}{1 - x_m}$,
    $x_m = (n - m) r^2$, which becomes exact as $r \to 0^+$ (with $n r^2 < 1$).
    Returns `(c, mu, Sigmas)` with per-component `Sigmas` of shape `(n + 1, 2, 2)`.

    The sum is an $n$-th forward difference in $r^2$. Its truncation error in the Wigner
    function is about $0.32\, n (n + 1)\, r^2$, while the weights grow as $r^{-2n}$ and
    lose about $0.3\, \epsilon \sum_m |c_m|$ to cancellation in double precision
    ($\epsilon = 2.2 \times 10^{-16}$). The default $r = \epsilon^{1/(2n+2)}$ balances the
    two, so the accuracy is limited to about $\epsilon^{1/(n+1)}$. Measured maximum error
    of $W(q, p)$ on $|q|, |p| \le 4$ at the default `r`:

    | $n$ | 1 | 2 | 3 | 4 | 5 | 6 |
    |---|---|---|---|---|---|---|
    | default `r` | 1.2e-4 | 2.5e-3 | 1.1e-2 | 2.7e-2 | 5.0e-2 | 7.6e-2 |
    | error | 2e-8 | 1e-5 | 5e-4 | 5e-3 | 2e-2 | 7e-2 |

    A smaller `r` does not improve these by more than a factor of two; for $n \ge 5$ no `r`
    reaches $10^{-2}$ in double precision.
    """
    n_int = int(n)
    if n_int < 0:
        raise ValueError(f"Fock number n must be >= 0, got {n!r}.")
    if n_int == 0:
        return (
            jnp.asarray([1.0], dtype=jnp.float64),
            jnp.zeros((1, 2), dtype=jnp.float64),
            0.5 * jnp.eye(2, dtype=jnp.float64)[None, :, :],
        )
    if r is None:
        r_val = float(np.finfo(np.float64).eps) ** (1.0 / (2 * n_int + 2))
    else:
        r_val = float(r)
    if not (0.0 < r_val and n_int * (r_val**2) < 1.0):
        raise ValueError(f"Require 0 < r < 1/sqrt(n) for Fock LCG; got n={n_int}, r={r_val}.")

    ms = np.arange(n_int + 1, dtype=np.int64)
    x = (n_int - ms) * (r_val**2)
    binom = np.array([float(math.comb(n_int, int(m))) for m in ms], dtype=np.float64)
    p = ((-1.0) ** (n_int - ms)) * binom * (1.0 - n_int * (r_val**2)) / (1.0 - x)
    c = p / np.sum(p)
    mu = np.zeros((n_int + 1, 2), dtype=np.float64)
    vars_m = 0.5 * (1.0 + x) / (1.0 - x)
    Sigmas = vars_m[:, None, None] * np.eye(2, dtype=np.float64)[None, :, :]
    return (
        jnp.asarray(c, dtype=jnp.float64),
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(Sigmas, dtype=jnp.float64),
    )


def gkp_lcg_params(
    delta: float,
    *,
    n_peaks: int | None = None,
    theta: float = 0.0,
    phi: float = 0.0,
    weight_tol: float = 1e-10,
) -> tuple[Array, Array, Array]:
    r"""Finite-energy square-lattice GKP state in real-weight LCG form (`2103.05530` Eq. 17 & App. B).

    Constructs $|\psi_\Delta\rangle \propto e^{-\Delta^2 \hat{n}}
    \big(\cos(\theta/2)|0_{\mathrm{GKP}}\rangle + e^{-i\phi}\sin(\theta/2)|1_{\mathrm{GKP}}\rangle\big)$
    with envelope parameter $\varepsilon = \Delta^2$ (`delta` $= \Delta > 0$, squeezing
    $-10\log_{10}(\Delta^2)\,\mathrm{dB}$) and shared isotropic covariance
    $\Sigma = \tfrac{1}{2}\tanh(\Delta^2) I_2$.

    Parameters
    ----------
    delta : float
        Finite-energy envelope parameter $\Delta > 0$ ($\varepsilon = \Delta^2$).
    n_peaks : int or None, optional
        Half-width of the integer lattice $(k, l) \in [-n_{\mathrm{peaks}}, n_{\mathrm{peaks}}]^2$.
        When `None`, automatically chosen from `delta` and `weight_tol`.
    theta, phi : float, optional
        Logical Bloch angles (`theta=0` is $|0_{\mathrm{GKP}}\rangle$, `theta=pi` is
        $|1_{\mathrm{GKP}}\rangle$, `theta=pi/2, phi=0` is $|+_{\mathrm{GKP}}\rangle$).
    weight_tol : float, optional
        Relative pruning threshold for exponentially suppressed outer peaks.

    Returns
    -------
    tuple[Array, Array, Array]
        `(c, mu, Sigma)` with shared `(2, 2)` covariance `Sigma`.
    """
    d_val = float(delta)
    if d_val <= 0.0:
        raise ValueError(f"GKP envelope parameter delta must be > 0, got {delta!r}.")
    eps = d_val * d_val
    t = math.tanh(eps)
    sech = 1.0 / math.cosh(eps)
    step = 0.5 * math.sqrt(math.pi)

    if n_peaks is None:
        tol_eff = max(float(weight_tol), 1e-14)
        n_max = max(10, min(40, int(math.ceil(math.sqrt(-math.log(tol_eff) / (t * step * step))))))
    else:
        n_max = int(n_peaks)

    ks = np.arange(-n_max, n_max + 1)
    K, L = np.meshgrid(ks, ks, indexing="ij")
    K, L = K.ravel(), L.ravel()

    c_ideal = np.zeros_like(K, dtype=np.float64)
    km2, lm2 = K % 2, L % 2
    km4, lm4 = K % 4, L % 4

    c_ideal[(km2 == 0) & (lm2 == 0)] = 1.0
    c_ideal[(km4 == 0) & (lm2 == 1)] = math.cos(theta)
    c_ideal[(km4 == 2) & (lm2 == 1)] = -math.cos(theta)
    c_ideal[((km4 == 1) | (km4 == 3)) & (lm4 == 0)] = math.sin(theta) * math.cos(phi)
    c_ideal[((km4 == 1) | (km4 == 3)) & (lm4 == 2)] = -math.sin(theta) * math.cos(phi)
    sel_y = ((km4 == 1) | (km4 == 3)) & ((lm4 == 1) | (lm4 == 3))
    c_ideal[sel_y] = np.where(
        km4[sel_y] == lm4[sel_y],
        -math.sin(theta) * math.sin(phi),
        math.sin(theta) * math.sin(phi),
    )

    nz = np.abs(c_ideal) > 1e-14
    K, L, c_ideal = K[nz], L[nz], c_ideal[nz]

    mu_ideal = np.stack([K * step, L * step], axis=-1)
    c = c_ideal * np.exp(-t * np.sum(mu_ideal**2, axis=-1))

    if weight_tol > 0.0:
        keep = np.abs(c) > float(weight_tol) * float(np.max(np.abs(c)))
        c, mu_ideal = c[keep], mu_ideal[keep]

    c = c / np.sum(c)
    mu = sech * mu_ideal
    Sigma = (0.5 * t) * np.eye(2, dtype=np.float64)
    return (
        jnp.asarray(c, dtype=jnp.float64),
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(Sigma, dtype=jnp.float64),
    )


__all__ = [
    "blocks_to_dense",
    "cat_lcg_params",
    "cholesky_covariance",
    "fock_lcg_params",
    "gaussian_cptp_channel",
    "gkp_bin_probability",
    "gkp_lcg_params",
    "homodyne_conditional",
    "homodyne_marginal",
    "lcg_compress",
    "lcg_kron",
    "lcg_prune",
    "liouvillian_pair_holomorphic_block",
    "liouvillian_pair_holomorphic_dense",
    "pair_overlap_block",
    "pair_overlap_dense",
    "squeezed_covariance_blocks",
    "squeezed_covariance_cartesian",
    "wigner_eval",
    "wigner_generating_function",
    "wigner_observables",
]
