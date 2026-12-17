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

import math

import jax
import jax.numpy as jnp
from jax import Array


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


def wigner_eval(
    xi: Array,
    c: Array,
    alpha: Array,
    beta: Array,
    Sigma: Array,
    *,
    block_diag: bool = False,
    even_parity: bool = False,
) -> Array:
    r"""Evaluate the real VMG Wigner function $W(\boldsymbol{\xi})$ at phase-space points `xi`.

    Parameters
    ----------
    xi : Array
        Phase-space points of shape `(..., 2M)` ordered as `(q_1, p_1, ..., q_M, p_M)`.
    c : Array
        Real weights of shape `(N_G,)`.
    alpha : Array
        Real parts of Gaussian centers, shape `(N_G, 2M)`.
    beta : Array
        Imaginary parts of Gaussian centers, shape `(N_G, 2M)`.
    Sigma : Array
        Covariances of shape `(N_G, M, 2, 2)` if `block_diag=True`, else `(N_G, 2M, 2M)`.
    block_diag : bool, optional
        Whether `Sigma` is given in per-mode $2\times 2$ block form.
    even_parity : bool, optional
        If `True`, sum $\operatorname{Re}[G(\boldsymbol{\xi}; c_i, \boldsymbol{\mu}_i, \Sigma_i)
        + G(\boldsymbol{\xi}; c_i, -\boldsymbol{\mu}_i, \Sigma_i)]$.

    Returns
    -------
    Array
        Real Wigner values of shape `xi.shape[:-1]`.
    """
    orig_shape = xi.shape[:-1]
    xi_flat = jnp.asarray(xi, dtype=jnp.float64).reshape((-1, xi.shape[-1]))
    mu = jnp.asarray(alpha, dtype=jnp.float64) + 1j * jnp.asarray(beta, dtype=jnp.float64)
    c_arr = jnp.asarray(c, dtype=jnp.float64)
    eval_one = _eval_single_component_block if block_diag else _eval_single_component_dense
    vals_p = jax.vmap(lambda ci, mui, Si: eval_one(xi_flat, ci, mui, Si))(c_arr, mu, Sigma)
    total = jnp.sum(jnp.real(vals_p), axis=0)
    if even_parity:
        vals_m = jax.vmap(lambda ci, mui, Si: eval_one(xi_flat, ci, -mui, Si))(c_arr, mu, Sigma)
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
) -> dict[str, Array]:
    r"""Compute exact trace, mode occupations, 1-RDM, and global parity from a VMG Wigner state.

    Uses exact Gaussian moments $\int \xi_k \xi_l \operatorname{Re}[G]\,\mathrm{d}\boldsymbol{\xi}
    = c (\alpha_k \alpha_l - \beta_k \beta_l + \Sigma_{kl})$ and the Weyl parity identity
    $\langle \hat{\Pi} \rangle = \pi^M W(\mathbf{0})$.

    Returns
    -------
    dict[str, Array]
        Dictionary with keys ``trace``, ``n_mode``, ``n_mean``, ``g1``, and ``parity``.
    """
    c_arr = jnp.asarray(c, dtype=jnp.float64)
    a_arr = jnp.asarray(alpha, dtype=jnp.float64)
    b_arr = jnp.asarray(beta, dtype=jnp.float64)
    M = a_arr.shape[-1] // 2
    mult = 2.0 if even_parity else 1.0
    trace = mult * jnp.sum(c_arr)

    a_q, a_p = a_arr[:, 0::2], a_arr[:, 1::2]  # (N_G, M)
    b_q, b_p = b_arr[:, 0::2], b_arr[:, 1::2]

    if block_diag:
        S_qq = Sigma[:, :, 0, 0]
        S_pp = Sigma[:, :, 1, 1]
        S_qp = Sigma[:, :, 0, 1]
        n_mode = 0.5 * (
            mult * jnp.einsum("g,gm->m", c_arr, a_q**2 + a_p**2 - b_q**2 - b_p**2 + S_qq + S_pp)
            - trace
        )
        # Off-diagonal 1-RDM <a_j^dag a_k> = 0.5 * (<q_j q_k + p_j p_k> + i <q_j p_k - p_j q_k>) - 0.5 delta_jk
        qq = mult * jnp.einsum("g,gj,gk->jk", c_arr, a_q, a_q) - mult * jnp.einsum("g,gj,gk->jk", c_arr, b_q, b_q)
        pp = mult * jnp.einsum("g,gj,gk->jk", c_arr, a_p, a_p) - mult * jnp.einsum("g,gj,gk->jk", c_arr, b_p, b_p)
        qp = mult * jnp.einsum("g,gj,gk->jk", c_arr, a_q, a_p) - mult * jnp.einsum("g,gj,gk->jk", c_arr, b_q, b_p)
        qq = qq + jnp.diag(mult * jnp.einsum("g,gm->m", c_arr, S_qq))
        pp = pp + jnp.diag(mult * jnp.einsum("g,gm->m", c_arr, S_pp))
        qp = qp + jnp.diag(mult * jnp.einsum("g,gm->m", c_arr, S_qp))
    else:
        S_qq_mat = Sigma[:, 0::2, 0::2]
        S_pp_mat = Sigma[:, 1::2, 1::2]
        S_qp_mat = Sigma[:, 0::2, 1::2]
        qq = mult * jnp.einsum("g,gjk->jk", c_arr, a_q[:, :, None] * a_q[:, None, :] - b_q[:, :, None] * b_q[:, None, :] + S_qq_mat)
        pp = mult * jnp.einsum("g,gjk->jk", c_arr, a_p[:, :, None] * a_p[:, None, :] - b_p[:, :, None] * b_p[:, None, :] + S_pp_mat)
        qp = mult * jnp.einsum("g,gjk->jk", c_arr, a_q[:, :, None] * a_p[:, None, :] - b_q[:, :, None] * b_p[:, None, :] + S_qp_mat)
        n_mode = 0.5 * (jnp.diag(qq) + jnp.diag(pp) - trace)

    g1 = 0.5 * ((qq + pp) + 1j * (qp - qp.T)) - 0.5 * trace * jnp.eye(M, dtype=jnp.float64)
    w0 = wigner_eval(
        jnp.zeros((2 * M,), dtype=jnp.float64),
        c_arr,
        a_arr,
        b_arr,
        Sigma,
        block_diag=block_diag,
        even_parity=even_parity,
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
    When `peak_normalized=True`, includes $\exp(-\tfrac{1}{2}\boldsymbol{\beta}_a^{\mathsf{T}}\Sigma_a^{-1}\boldsymbol{\beta}_a
    - \tfrac{1}{2}\boldsymbol{\beta}_b^{\mathsf{T}}\Sigma_b^{-1}\boldsymbol{\beta}_b)$ inside the log-exponent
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


__all__ = [
    "blocks_to_dense",
    "cholesky_covariance",
    "gaussian_cptp_channel",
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
