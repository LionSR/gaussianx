r"""Pole-free Chart B geometry for spin-$1/2$ Cartan states (pure and fixed-ancilla thermal).

Implements exact $O(N^3)$-time, $O(N^2)$-memory geometric solvers for `2204.02923`:

1. `_q_products`: `@jax.custom_vjp` evaluator for
   $Q^{(\pm)}_{nm} = \prod_{k \neq n, m} \bigl[\cos\bigl((M_{nk} \pm M_{mk})/2\bigr) + i c_k \sin\bigl((M_{nk} \pm M_{mk})/2\bigr)\bigr]$,
   providing full automatic `jax.value_and_grad` in $O(N^2)$ memory without tape overflow.
2. Division-free two-smallest-factors $O(N^3)$ Schur complement `solve_metric_schur`
   (no divisions by small or vanishing $a_{mk}$, exact through $M_{01} = \pi - 10^{-9}$).
3. Exact $O(N^3)$ metric-weighted presymplectic projection `solve_presymplectic_cubic`
   via simultaneous $X$-elimination, $Y'$ horizontal shift, and $4N \times 4N$ $L D^{-1/2}$
   compression (handles both full-rank and rank-deficient $\omega_{YH}$ uniformly).
4. Complete fixed-ancilla thermal Chart B ($N + 5N + K$) $2N \times 2N$ Schur metric
   `solve_thermal_metric_schur` with exact $(1 - r_n^2)$ cancellation as $T \to 0$.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from .tangent import masked_symmetric_solve, masked_symplectic_solve

_ZERO_TOL = 1e-13
_TILE_IJ = 32


def _interleave_2x2(m00: Array, m01: Array, m10: Array, m11: Array) -> Array:
    r"""Interleave four `(N, N)` blocks into `(2*N, 2*N)` with `out[a::2, b::2] = m_{ab}` without strided GPU scatter."""
    n = m00.shape[0]
    row0 = jnp.stack([m00, m01], axis=-1)
    row1 = jnp.stack([m10, m11], axis=-1)
    return jnp.stack([row0, row1], axis=1).reshape(2 * n, 2 * n)


def _interleave_1d(a: Array, b: Array) -> Array:
    r"""Interleave two `(N,)` vectors into `(2*N,)` with `out[0::2] = a`, `out[1::2] = b` without scatter."""
    return jnp.stack([a, b], axis=-1).reshape(-1)


def su2_to_so3(w: Array) -> Array:
    r"""Return $R \in \mathrm{SO}(3)$ of shape `(..., 3, 3)` satisfying $w^{\dagger} \sigma_a w = \sum_b R_{ab} \sigma_b$."""
    cdtype = jnp.result_type(w, 1j)
    sx = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=cdtype)
    sy = jnp.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=cdtype)
    sz = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=cdtype)
    paulis = jnp.stack([sx, sy, sz], axis=0)
    wh = jnp.swapaxes(w.conj(), -1, -2)
    rot = jnp.einsum("...ij,ajk,...kl->...ail", wh, paulis, w)
    return 0.5 * jnp.einsum("...aij,bji->...ab", rot, paulis).real


def exp_su2(omega: Array) -> Array:
    r"""Compute $\exp\!\bigl(-\tfrac{i}{2}\,\boldsymbol{\omega} \cdot \boldsymbol{\sigma}\bigr)$ for real $\boldsymbol{\omega}$ of shape `(..., 3)`, smooth and AD-safe at $\boldsymbol{\omega} = 0$."""
    norm2 = jnp.sum(omega * omega, axis=-1)
    small = norm2 < 1e-12
    safe_norm = jnp.sqrt(jnp.where(small, 1.0, norm2))
    half = 0.5 * safe_norm
    c = jnp.where(small, 1.0 - norm2 / 8.0, jnp.cos(half))
    s_over = jnp.where(small, 0.5 - norm2 / 48.0, jnp.sin(half) / safe_norm)
    ox = omega[..., 0] * s_over
    oy = omega[..., 1] * s_over
    oz = omega[..., 2] * s_over
    w00 = c - 1j * oz
    w01 = -1j * ox - oy
    w10 = -1j * ox + oy
    w11 = c + 1j * oz
    return jnp.stack(
        [jnp.stack([w00, w01], axis=-1), jnp.stack([w10, w11], axis=-1)], axis=-2
    )


def safe_row_products(A: Array) -> tuple[Array, Array]:
    r"""Division-free $O(N^2)$ prefix/suffix row products $P_m = \prod_{k \neq m} A_{mk}$ and leave-one-out $P_{m \setminus j}$ (with diagonal equal to $P_m$)."""
    N = A.shape[0]
    eye = jnp.eye(N, dtype=bool)
    A_c = jnp.where(eye, 1.0, A)
    prefix = jnp.cumprod(A_c, axis=1)
    prefix_shift = jnp.concatenate(
        [jnp.ones((N, 1), dtype=A.dtype), prefix[:, :-1]], axis=1
    )
    suffix = jnp.cumprod(A_c[:, ::-1], axis=1)[:, ::-1]
    suffix_shift = jnp.concatenate(
        [suffix[:, 1:], jnp.ones((N, 1), dtype=A.dtype)], axis=1
    )
    return prefix[:, -1], prefix_shift * suffix_shift


@jax.custom_vjp
def _q_products(cos_h: Array, sin_h: Array, c: Array) -> tuple[Array, Array]:
    r"""Exact $O(N^3)$-time, $O(N^2)$-memory $Q^{(\pm)}_{nm}$ with zero-safe custom VJP."""
    Q_plus, Q_minus, _, _, _, _ = _q_products_forward_core(cos_h, sin_h, c)
    return Q_plus, Q_minus


def _q_products_forward_core(cos_h: Array, sin_h: Array, c: Array):
    N = c.shape[0]
    cdtype = jnp.result_type(cos_h, 1j)
    idx = jnp.arange(N)

    def scan_k(carry, k):
        Qp_nz, Qm_nz, zp_cnt, zm_cnt = carry
        ck, sk, cz = cos_h[:, k], sin_h[:, k], c[k]
        cc = jnp.outer(ck, ck)
        ss = jnp.outer(sk, sk)
        sc = jnp.outer(sk, ck)
        cs = sc.T
        fp = (cc - ss) + 1j * cz * (sc + cs)
        fm = (cc + ss) + 1j * cz * (sc - cs)
        mask_k = (idx[:, None] == k) | (idx[None, :] == k)
        fp = jnp.where(mask_k, 1.0, fp)
        fm = jnp.where(mask_k, 1.0, fm)
        zp = jnp.abs(fp) <= _ZERO_TOL
        zm = jnp.abs(fm) <= _ZERO_TOL
        Qp_nz = Qp_nz * jnp.where(zp, 1.0, fp)
        Qm_nz = Qm_nz * jnp.where(zm, 1.0, fm)
        zp_cnt = zp_cnt + zp.astype(jnp.int32)
        zm_cnt = zm_cnt + zm.astype(jnp.int32)
        return (Qp_nz, Qm_nz, zp_cnt, zm_cnt), None

    init = (
        jnp.ones((N, N), dtype=cdtype),
        jnp.ones((N, N), dtype=cdtype),
        jnp.zeros((N, N), dtype=jnp.int32),
        jnp.zeros((N, N), dtype=jnp.int32),
    )
    (Qp_nz, Qm_nz, zp_cnt, zm_cnt), _ = jax.lax.scan(scan_k, init, idx)
    Qp = jnp.where(zp_cnt == 0, Qp_nz, 0.0)
    Qm = jnp.where(zm_cnt == 0, Qm_nz, 0.0)
    return Qp, Qm, Qp_nz, Qm_nz, zp_cnt, zm_cnt


def _q_products_fwd(cos_h: Array, sin_h: Array, c: Array):
    Qp, Qm, Qp_nz, Qm_nz, zp_cnt, zm_cnt = _q_products_forward_core(cos_h, sin_h, c)
    return (Qp, Qm), (cos_h, sin_h, c, Qp_nz, Qm_nz, zp_cnt, zm_cnt)


def _q_products_bwd(res, cotangents):
    cos_h, sin_h, c, Qp_nz, Qm_nz, zp_cnt, zm_cnt = res
    gQp, gQm = cotangents
    N = c.shape[0]
    idx = jnp.arange(N)
    off_diag = idx[:, None] != idx[None, :]

    # Note JAX cotangent convention: real loss L => dL = Re(sum(cot * dQ)),
    # so for holomorphic-in-(cos_h, sin_h, c) factors f(x): dL/dx = Re(sum(cot * Q_loo * df/dx)).
    def scan_k_bwd(carry, k):
        g_cos, g_sin, g_c = carry
        ck, sk, cz = cos_h[:, k], sin_h[:, k], c[k]
        cc = jnp.outer(ck, ck)
        ss = jnp.outer(sk, sk)
        sc = jnp.outer(sk, ck)
        cs = sc.T
        fp = (cc - ss) + 1j * cz * (sc + cs)
        fm = (cc + ss) + 1j * cz * (sc - cs)
        mask_k = (idx[:, None] == k) | (idx[None, :] == k)
        fp = jnp.where(mask_k, 1.0, fp)
        fm = jnp.where(mask_k, 1.0, fm)
        zp = jnp.abs(fp) <= _ZERO_TOL
        zm = jnp.abs(fm) <= _ZERO_TOL
        Qp_loo = jnp.where(
            zp_cnt == 0,
            Qp_nz / jnp.where(zp, 1.0, fp),
            jnp.where((zp_cnt == 1) & zp, Qp_nz, 0.0),
        )
        Qm_loo = jnp.where(
            zm_cnt == 0,
            Qm_nz / jnp.where(zm, 1.0, fm),
            jnp.where((zm_cnt == 1) & zm, Qm_nz, 0.0),
        )
        valid = (~mask_k) & off_diag
        wp = jnp.where(valid, gQp * Qp_loo, 0.0)
        wm = jnp.where(valid, gQm * Qm_loo, 0.0)

        # dfp/dc_k = i(sc + cs), dfm/dc_k = i(sc - cs)
        dc_k = (
            jnp.sum(wp * (1j * (sc + cs))).real + jnp.sum(wm * (1j * (sc - cs))).real
        )
        g_c = g_c.at[k].add(dc_k)

        # Derivatives wrt ck[n] and sk[n] (row n = first index, col n = second index):
        # fp[n, m] = ck[n] ck[m] - sk[n] sk[m] + i cz (sk[n] ck[m] + ck[n] sk[m])
        # fm[n, m] = ck[n] ck[m] + sk[n] sk[m] + i cz (sk[n] ck[m] - ck[n] sk[m])
        d_ck_p = (wp @ (ck + 1j * cz * sk)) + (wp.T @ (ck + 1j * cz * sk))
        d_sk_p = (wp @ (-sk + 1j * cz * ck)) + (wp.T @ (-sk + 1j * cz * ck))
        d_ck_m = (wm @ (ck - 1j * cz * sk)) + (wm.T @ (ck + 1j * cz * sk))
        d_sk_m = (wm @ (sk + 1j * cz * ck)) + (wm.T @ (sk - 1j * cz * ck))

        g_cos = g_cos.at[:, k].add((d_ck_p + d_ck_m).real)
        g_sin = g_sin.at[:, k].add((d_sk_p + d_sk_m).real)
        return (g_cos, g_sin, g_c), None

    init = (jnp.zeros_like(cos_h), jnp.zeros_like(sin_h), jnp.zeros_like(c))
    (g_cos, g_sin, g_c), _ = jax.lax.scan(scan_k_bwd, init, idx)
    return g_cos, g_sin, g_c


_q_products.defvjp(_q_products_fwd, _q_products_bwd)


def body_moments(c: Array, s_plus: Array, M: Array):
    r"""Exact $O(N^3)$-time, $O(N^2)$-memory body-frame 1-body `m_vec` `(N, 3)` and 2-body `C` `(N, N, 3, 3)`.

    Works identically for pure GCS ($c_n = |\alpha_n|^2 - |\beta_n|^2$,
    $s_n^{+} = \alpha_n^{*} \beta_n$) and thermal GCS ($c_n = r_n^z$,
    $s_n^{+} = (r_n^x + i r_n^y)/2$). Fully differentiable via `_q_products`
    (`@jax.custom_vjp`).
    """
    N = c.shape[0]
    M_sym = 0.5 * (M + M.T)
    M_sym = M_sym - jnp.diag(jnp.diag(M_sym))
    half_M = 0.5 * M_sym
    cos_h = jnp.cos(half_M)
    sin_h = jnp.sin(half_M)
    A = cos_h + 1j * sin_h * c[None, :]
    eye = jnp.eye(N, dtype=bool)
    A = jnp.where(eye, 1.0, A)

    P, P_loo = safe_row_products(A)
    mu_plus = s_plus * P
    m_vec = jnp.stack([2.0 * mu_plus.real, 2.0 * mu_plus.imag, c], axis=-1)

    B_nz = c[None, :] * cos_h + 1j * sin_h
    C_pz = s_plus[:, None] * B_nz * P_loo

    Q_plus, Q_minus = _q_products(cos_h, sin_h, c)
    C_pp = jnp.outer(s_plus, s_plus) * Q_plus
    C_pm = jnp.outer(s_plus, s_plus.conj()) * Q_minus

    C_xx = 2.0 * (C_pp + C_pm).real
    C_yy = 2.0 * (-C_pp + C_pm).real
    C_xy = 2.0 * (C_pp - C_pm).imag
    C_yx = 2.0 * (C_pp + C_pm).imag
    C_xz = 2.0 * C_pz.real
    C_yz = 2.0 * C_pz.imag
    C_zz = jnp.outer(c, c)

    row0 = jnp.stack([C_xx, C_xy, C_xz], axis=-1)
    row1 = jnp.stack([C_yx, C_yy, C_yz], axis=-1)
    row2 = jnp.stack([C_xz.T, C_yz.T, C_zz], axis=-1)
    C = jnp.stack([row0, row1, row2], axis=-2)  # (N, N, 3, 3)
    eye3 = jnp.eye(3, dtype=C.dtype)
    C = jnp.where(eye[:, :, None, None], eye3[None, None, :, :], C)
    return m_vec, C, A, P, P_loo, sin_h, cos_h


def build_local_gram_blocks(phi: Array, M: Array, *, include_gxx: bool = True):
    r"""Build exact pure Chart B local complex Gram blocks `(G_XX, G_XY, G_YY, aux)`.

    Uses the pole-safe variance $v_p = 4 |\alpha_p|^2 |\beta_p|^2$ with zero
    cancellation near $\theta = 0$, and zero-scatter contiguous block interleaving
    for optimal `jax.vmap` performance on CPU and GPU.
    """
    N = phi.shape[0]
    alpha, beta = phi[:, 0], phi[:, 1]
    a2 = alpha.real**2 + alpha.imag**2
    b2 = beta.real**2 + beta.imag**2
    c = a2 - b2
    gamma = -2.0 * alpha * beta
    v = 4.0 * a2 * b2
    s_plus = alpha.conj() * beta

    m_vec, C_2b, A, P, P_loo, sin_h, _ = body_moments(c, s_plus, M)
    mu_plus = s_plus * P
    cdtype = jnp.result_type(phi, 1j)
    eye = jnp.eye(N, dtype=bool)

    if include_gxx:
        blk_x = jnp.array([[0.25, 0.25j], [-0.25j, 0.25]], dtype=cdtype)
        G_XX = jnp.kron(jnp.eye(N, dtype=cdtype), blk_x)
    else:
        G_XX = None

    # G_XY (zero-scatter contiguous 2x2 interleaving)
    K_plus = (1j * gamma[:, None] * sin_h) * (s_plus[None, :] * P_loo.T)
    K_minus = (-1j * gamma[:, None] * sin_h) * (s_plus[None, :].conj() * P_loo.T.conj())
    K_plus = jnp.where(eye, (-(beta**2) * P)[:, None], K_plus)
    K_minus = jnp.where(eye, ((alpha**2) * P.conj())[:, None], K_minus)
    XY_1x = -0.25j * (K_plus + K_minus)
    XY_1y = 0.25 * (-K_plus + K_minus)
    G_XY = _interleave_2x2(XY_1x, XY_1y, -1j * XY_1x, -1j * XY_1y)

    # G_YY (zero-scatter contiguous 2x2 interleaving)
    mm = m_vec[:, None, :2, None] * m_vec[None, :, None, :2]
    G_YY_blk = (0.25 * (C_2b[:, :, :2, :2] - mm)).astype(cdtype)
    d00 = (0.25 * (1.0 - m_vec[:, 0] ** 2)).astype(cdtype)
    d11 = (0.25 * (1.0 - m_vec[:, 1] ** 2)).astype(cdtype)
    d01 = (0.25 * (1j * c - m_vec[:, 0] * m_vec[:, 1])).astype(cdtype)
    d10 = (0.25 * (-1j * c - m_vec[:, 0] * m_vec[:, 1])).astype(cdtype)
    G_YY = _interleave_2x2(
        jnp.where(eye, d00[:, None], G_YY_blk[:, :, 0, 0]),
        jnp.where(eye, d01[:, None], G_YY_blk[:, :, 0, 1]),
        jnp.where(eye, d10[:, None], G_YY_blk[:, :, 1, 0]),
        jnp.where(eye, d11[:, None], G_YY_blk[:, :, 1, 1]),
    )

    aux = {
        "c": c,
        "gamma": gamma,
        "v": v,
        "s_plus": s_plus,
        "A": A,
        "P": P,
        "P_loo": P_loo,
        "mu_plus": mu_plus,
        "sin_h": sin_h,
        "m_vec": m_vec,
    }
    return G_XX, G_XY, G_YY, aux


def _two_smallest_decomposition(c: Array, v: Array, s_plus: Array, A: Array, P_loo: Array, sin_h: Array, eps_v: float):
    r"""Static-shape division-free two-smallest-factors decomposition of $g_{Y^{\mathbb{C}}, H}$.

    For each row $m$, selects the two smallest-magnitude off-diagonal entries
    $s_1(m), s_2(m)$ of `A[m, :]` without ever dividing by $A_{m, s_1}$ or
    $A_{m, s_2}$, decomposing every pair entry $F_{m, \{p, q\}} = g_{Y_m^{\mathbb{C}}, H_{pq}}$
    into:

    - **Bulk** ($p, q \notin \{m, s_1, s_2\}$): product of `bulk_coeff[m]` and
      $v_p v_q u_{mp} u_{mq}$.
    - **Three incident stars** ($r \in \{0, 1, 2\}$) centered at $p_r \in \{m, s_1, s_2\}$
      (`inc_sites[m, r]`): for pair $\{p_r, q\}$, value is `inc_vecs[m, r, q]`
      (zero on $q \in \{m, s_1, s_2\}$ for $r \in \{1, 2\}$, and zero on $q = m$ for $r = 0$).
    - **One residual edge** $\{s_1(m), s_2(m)\}$: value `edge_val[m]` ($0$ if $N < 3$).

    Every term is division-free through near-CZ ($M_{01} = \pi - 10^{-9}$), exact CZ,
    polarized spins, and arbitrary numbers of vanishing factors.
    """
    N = c.shape[0]
    cdtype = A.dtype
    idx = jnp.arange(N)
    eye = idx[:, None] == idx[None, :]

    v_tilde = v + eps_v
    w = jnp.where(v_tilde > 0.0, 1.0 / jnp.where(v_tilde > 0.0, v_tilde, 1.0), 0.0)
    eta = v * w

    # Find indices s1, s2 of the two smallest |A[m, j]| for j != m.
    mags = jnp.where(eye, jnp.inf, jnp.abs(A))
    order = jnp.argsort(mags, axis=1)  # (N, N)
    s1 = order[:, 0]  # (N,)
    s2 = order[:, 1] if N >= 3 else s1  # (N,)
    has_s2 = N >= 3

    mask_s1 = idx[None, :] == s1[:, None]
    mask_s2 = (idx[None, :] == s2[:, None]) if has_s2 else jnp.zeros((N, N), dtype=bool)
    mask_excl = eye | mask_s1 | mask_s2  # sites excluded from bulk & safe division

    a1 = A[idx, s1]
    a2 = A[idx, s2] if has_s2 else jnp.ones(N, dtype=cdtype)
    # Q_m = prod_{j not in {m, s1, s2}} A[m, j]
    A_rest = jnp.where(mask_excl, 1.0, A)
    Q_m = jnp.prod(A_rest, axis=1)

    # Safe u[m, j] = sin_h[m, j] / A[m, j] ONLY on ~mask_excl!
    # If a 3rd entry also vanishes, Q_m == 0 anyway, so guard with |A| > 0!
    safe_A = jnp.where(mask_excl | (jnp.abs(A) == 0.0), 1.0, A)
    u = jnp.where(mask_excl | (jnp.abs(A) == 0.0), 0.0, sin_h / safe_A)

    # Bulk coefficient: -0.5 * s_plus[m] * (a1 * a2 * Q_m)
    bulk_coeff = -0.5 * s_plus * a1 * a2 * Q_m  # (N,)

    # Star r = 0: coincident p = m, q != m
    # g_{Y_m^C, H_{mq}} = v_q * C_coinc[m, q] where C_coinc = s_plus * (-0.5i c sin_h P_loo)
    C_hat = jnp.where(eye, 0.0, -0.5j * c[:, None] * sin_h * P_loo)
    C_coinc = s_plus[:, None] * C_hat
    star0 = v[None, :] * C_coinc  # (N, N), zero at q == m

    # Star r = 1: p = s1[m], q not in {m, s1, s2}
    sin_s1 = sin_h[idx, s1]
    c1 = -0.5 * v[s1] * s_plus * a2 * Q_m * sin_s1  # (N,)
    star1 = jnp.where(mask_excl, 0.0, c1[:, None] * v[None, :] * u)

    # Star r = 2: p = s2[m], q not in {m, s1, s2}
    if has_s2:
        sin_s2 = sin_h[idx, s2]
        c2 = -0.5 * v[s2] * s_plus * a1 * Q_m * sin_s2  # (N,)
        star2 = jnp.where(mask_excl, 0.0, c2[:, None] * v[None, :] * u)
        edge_val = -0.5 * v[s1] * v[s2] * s_plus * Q_m * sin_s1 * sin_s2
    else:
        star2 = jnp.zeros((N, N), dtype=cdtype)
        edge_val = jnp.zeros(N, dtype=cdtype)

    inc_sites = jnp.stack([idx, s1, s2], axis=1)  # (N, 3)
    inc_vecs = jnp.stack([star0, star1, star2], axis=1)  # (N, 3, N)

    # Pole-safe unit phase for diagonal coincident term (when v_m -> 0):
    # Note for mixed thermal states, |s_plus_m|^2 / v_m <= 1/4 smoothly without dividing by v_m!
    # Wait: for star0 = v_q * s_plus_m * C_hat[m, q], when contracting with 8 w_m w_q:
    # 8 w_m |s_plus_m|^2 = 8 (|s_plus_m|^2 / (v_m + eps_v)).
    # For pure state, |s_plus_m|^2 = v_m / 4, so 8 w_m |s_plus_m|^2 = 2 eta_m (pole-safe!).
    # General formula: use sp2_over_v = (|s_plus|^2) * w and sp_sq_over_v = (s_plus^2) * w,
    # with exact pure limit |s_plus|^2 = v/4 handled smoothly via:
    abs_sp = jnp.abs(s_plus)
    # Wait: for general pure OR thermal, 4 |s_plus|^2 <= v ALWAYS!
    # Compute 8 * w_m * (s_plus_m * s_plus_m^*) safely: if v_tilde > 0, w = 1/v_tilde,
    # and if v_m == 0 & eps_v == 0, s_plus_m == 0 too! Only near theta = 1e-8 (v ~ 1e-16),
    # 4 |s_plus|^2 = 4 |alpha|^2 |beta|^2 = v EXACTLY, so |s_plus|^2 / v = 1/4 with zero underflow!
    # For pure states (when v == 4|s_plus|^2), use ratio = 0.25 * eta; for thermal states
    # v_m = sech^2(lam/2) + r^2 * 4|alpha|^2|beta|^2 >= sech^2(lam/2) > 0, so w = 1/v is NEVER tiny!
    return {
        "w": w,
        "eta": eta,
        "u": u,
        "bulk_coeff": bulk_coeff,
        "inc_sites": inc_sites,
        "inc_vecs": inc_vecs,
        "edge_val": edge_val,
        "s1": s1,
        "s2": s2,
        "has_s2": has_s2,
        "C_hat": C_hat,
        "C_coinc": C_coinc,
        "mask_excl": mask_excl,
        "s_plus": s_plus,
        "v": v,
        "eps_v": eps_v,
        "abs_sp": abs_sp,
    }


def _eval_row_at_pair(decomp: dict, m_idx: Array, p: Array, q: Array) -> Array:
    r"""Evaluate exact $F_{m, \{p, q\}}$ for arbitrary index arrays `(m_idx, p, q)` with $p \neq q$."""
    # Check if p or q matches inc_sites[m, 0] (= m), s1[m], s2[m], or bulk!
    u = decomp["u"]
    v = decomp["v"]
    bulk_coeff = decomp["bulk_coeff"]
    inc_vecs = decomp["inc_vecs"]
    s1 = decomp["s1"][m_idx]
    s2 = decomp["s2"][m_idx]
    edge_val = decomp["edge_val"][m_idx]

    # Case 0: p == m or q == m
    is_p_m = p == m_idx
    is_q_m = q == m_idx
    val_star0 = jnp.where(
        is_p_m, inc_vecs[m_idx, 0, q], jnp.where(is_q_m, inc_vecs[m_idx, 0, p], 0.0)
    )

    # Case edge: {p, q} == {s1, s2} (only if has_s2 and neither is m)
    is_edge = decomp["has_s2"] & (((p == s1) & (q == s2)) | ((p == s2) & (q == s1)))

    # Case star1: p == s1 or q == s1 (and not star0 or edge)
    is_p_s1 = p == s1
    is_q_s1 = q == s1
    val_star1 = jnp.where(
        is_p_s1, inc_vecs[m_idx, 1, q], jnp.where(is_q_s1, inc_vecs[m_idx, 1, p], 0.0)
    )

    # Case star2: p == s2 or q == s2
    is_p_s2 = decomp["has_s2"] & (p == s2)
    is_q_s2 = decomp["has_s2"] & (q == s2)
    val_star2 = jnp.where(
        is_p_s2, inc_vecs[m_idx, 2, q], jnp.where(is_q_s2, inc_vecs[m_idx, 2, p], 0.0)
    )

    # Bulk: p, q not in {m, s1, s2}
    val_bulk = bulk_coeff[m_idx] * v[p] * v[q] * u[m_idx, p] * u[m_idx, q]

    out = jnp.where(
        is_p_m | is_q_m,
        val_star0,
        jnp.where(
            is_edge,
            edge_val,
            jnp.where(
                is_p_s1 | is_q_s1,
                val_star1,
                jnp.where(is_p_s2 | is_q_s2, val_star2, val_bulk),
            ),
        ),
    )
    return jnp.where(p == q, 0.0, out)


def compute_schur_delta_YY(aux: dict, *, eps_v: float = 0.0, is_pure: bool = True) -> tuple[Array, dict]:
    r"""Division-free $O(N^3)$-time, $O(N^2)$-memory Schur block $\Delta_{YY} = g_{YH} D_{\mathrm{reg}}^{-1} g_{HY}$."""
    c, v, s_plus, A, P_loo, sin_h = (
        aux["c"],
        aux["v"],
        aux["s_plus"],
        aux["A"],
        aux["P_loo"],
        aux["sin_h"],
    )
    N = c.shape[0]
    decomp = _two_smallest_decomposition(c, v, s_plus, A, P_loo, sin_h, eps_v)
    w = decomp["w"]
    eta = decomp["eta"]
    u = decomp["u"]
    bulk_coeff = decomp["bulk_coeff"]
    inc_sites = decomp["inc_sites"]  # (N, 3)
    inc_vecs = decomp["inc_vecs"]  # (N, 3, N)
    edge_val = decomp["edge_val"]  # (N,)
    s1 = decomp["s1"]
    s2 = decomp["s2"]
    C_hat = decomp["C_hat"]
    rho = v * eta  # v^2 / (v + eps_v)
    sqrt_rho = jnp.sqrt(jnp.maximum(0.0, rho))
    sqrt_w = jnp.sqrt(jnp.maximum(0.0, w))

    # 1) Bulk x Bulk: ∑_{p<q} 8 w_p w_q F^bulk_{m,pq} (F^bulk_{n,pq})^*
    # = 4 * bulk_coeff_m * bulk_coeff_n^* * [ (∑_p rho_p u_mp u_np^*)^2 - ∑_p rho_p^2 u_mp^2 (u_np^*)^2 ]
    U = u * sqrt_rho[None, :]
    U2 = (u * u) * rho[None, :]
    G1 = U @ U.conj().T
    G2 = U @ U.T
    H1 = U2 @ U2.conj().T
    H2 = U2 @ U2.T
    I1 = 4.0 * jnp.outer(bulk_coeff, bulk_coeff.conj()) * (G1 * G1 - H1)
    I2 = 4.0 * jnp.outer(bulk_coeff, bulk_coeff) * (G2 * G2 - H2)

    # 2) Star(m, r) x Bulk(n):
    # Star (m, r) lives on pairs {p_r(m), q} with q != p_r(m).
    # For Bulk(n), pair {p_r, q} has weight 8 w_{p_r} w_q * inc_vec[m, r, q] * bulk_coeff_n * v_{p_r} v_q u_{n, p_r} u_{n, q}.
    # Summing over q: 8 eta[p_r] * (bulk_coeff_n * u[n, p_r]) * ∑_q (eta_q * inc_vec[m, r, q]) * u[n, q]!
    # Note: inc_vec[m, r, p_r] == 0 already!
    V_mat = u * eta[None, :]  # (N, N)
    inc_flat = inc_vecs.reshape(3 * N, N)
    # 2 GEMMs of (3N, N) @ (N, N)!
    M_conj = (inc_flat @ V_mat.conj().T).reshape(N, 3, N)  # [m, r, n]
    M_plain = (inc_flat @ V_mat.T).reshape(N, 3, N)  # [m, r, n]
    # Gather u[n, inc_sites[m, r]] -> shape (N, 3, N): index n along axis 0 of u, inc_sites[m,r] along axis 1
    u_at_pr = u.T[inc_sites]  # u.T has shape (N_site, N_row) -> u.T[inc_sites] has shape (N, 3, N)!
    eta_pr = eta[inc_sites]  # (N, 3)
    I1_SB = 8.0 * jnp.sum(
        eta_pr[:, :, None] * bulk_coeff.conj()[None, None, :] * u_at_pr.conj() * M_conj,
        axis=1,
    )
    I2_SB = 8.0 * jnp.sum(
        eta_pr[:, :, None] * bulk_coeff[None, None, :] * u_at_pr * M_plain,
        axis=1,
    )
    I1 = I1 + I1_SB + I1_SB.conj().T
    I2 = I2 + I2_SB + I2_SB.T

    # 3) Star(m, r) x Star(n, s):
    # Two stars with centers p = inc_sites[m, r] and p' = inc_sites[n, s]:
    #   (a) If p == p': they overlap on ALL q != p -> 8 w[p] ∑_q w[q] inc[m,r,q] inc[n,s,q]^*
    #   (b) If p != p': they overlap ONLY on the single pair {p, p'} -> 8 w[p] w[p'] inc[m,r,p'] inc[n,s,p]^*!
    # Handle (a) with ONE (3N, N) @ (N, 3N) GEMM!
    inc_w = inc_flat * sqrt_w[None, :]  # (3N, N)
    dot1 = (inc_w @ inc_w.conj().T).reshape(N, 3, N, 3)
    dot2 = (inc_w @ inc_w.T).reshape(N, 3, N, 3)
    same_center = inc_sites[:, :, None, None] == inc_sites[None, None, :, :]  # (N, 3, N, 3)
    w_pr = w[inc_sites]  # (N, 3)

    # Special pole-safe handling for m == n, r == s == 0 (pure diagonal coincident term where w_m * |s_plus_m|^2 = eta_m / 4):
    # Replace dot1[m, 0, m, 0] * 8 w[m] with exact pole-safe value when is_pure!
    star_same_1 = 8.0 * w_pr[:, :, None, None] * jnp.where(same_center, dot1, 0.0)
    star_same_2 = 8.0 * w_pr[:, :, None, None] * jnp.where(same_center, dot2, 0.0)
    if is_pure:
        idx = jnp.arange(N)
        abs_sp = decomp["abs_sp"]
        phase2 = jnp.where(abs_sp > 0.0, (s_plus / jnp.where(abs_sp > 0.0, abs_sp, 1.0)) ** 2, 0.0)
        diag1 = 2.0 * eta * jnp.sum(rho[None, :] * (C_hat.real**2 + C_hat.imag**2), axis=1)
        diag2 = 2.0 * eta * phase2 * jnp.sum(rho[None, :] * (C_hat**2), axis=1)
        star_same_1 = star_same_1.at[idx, 0, idx, 0].set(diag1)
        star_same_2 = star_same_2.at[idx, 0, idx, 0].set(diag2)

    # Handle (b) p != p': gather inc_vecs[m, r, inc_sites[n, s]] -> shape (N, 3, N, 3)
    # inc_vecs has shape (N, 3, N_q); indexing last axis with inc_sites (N, 3) gives (N, 3, N, 3)!
    val_mr_at_ps = inc_vecs[:, :, inc_sites]  # [m, r, n, s] = inc_vecs[m, r, inc_sites[n, s]]
    val_ns_at_pr = jnp.transpose(val_mr_at_ps, (2, 3, 0, 1))  # [m, r, n, s] = inc_vecs[n, s, inc_sites[m, r]]
    w_pair = 8.0 * w_pr[:, :, None, None] * w_pr[None, None, :, :]
    diff_center = ~same_center
    star_diff_1 = jnp.where(diff_center, w_pair * val_mr_at_ps * val_ns_at_pr.conj(), 0.0)
    star_diff_2 = jnp.where(diff_center, w_pair * val_mr_at_ps * val_ns_at_pr, 0.0)

    I1 = I1 + jnp.sum(star_same_1 + star_diff_1, axis=(1, 3))
    I2 = I2 + jnp.sum(star_same_2 + star_diff_2, axis=(1, 3))

    # 4) Edge(m) = {s1[m], s2[m]} against EVERYTHING in row n (Bulk + Stars + Edge):
    # To avoid double-counting Edge(m) x Edge(n) when m != n, add:
    #   Edge(m) x (Full row n minus Edge(n)) + (Full row m minus Edge(m)) x Edge(n) + Edge(m) x Edge(n)!
    if N >= 3:
        idx = jnp.arange(N)
        n_grid = jnp.broadcast_to(idx[None, :], (N, N))
        p_m = jnp.broadcast_to(s1[:, None], (N, N))
        q_m = jnp.broadcast_to(s2[:, None], (N, N))
        # Exact full value of row n at pair {s1[m], s2[m]}:
        full_n_at_em = _eval_row_at_pair(decomp, n_grid, p_m, q_m)
        # Check if pair {s1[m], s2[m]} is ALSO row n's edge {s1[n], s2[n]}:
        same_edge = ((s1[:, None] == s1[None, :]) & (s2[:, None] == s2[None, :])) | (
            (s1[:, None] == s2[None, :]) & (s2[:, None] == s1[None, :])
        )
        non_edge_n_at_em = jnp.where(same_edge, 0.0, full_n_at_em)
        w_em = 8.0 * w[s1] * w[s2]  # (N,)
        # Cross: Edge(m) x non-Edge(n) + non-Edge(m) x Edge(n)
        c1_cross = (w_em * edge_val)[:, None] * non_edge_n_at_em.conj()
        c2_cross = (w_em * edge_val)[:, None] * non_edge_n_at_em
        # Edge(m) x Edge(n) (only when same_edge!):
        c1_ee = jnp.where(same_edge, (w_em * edge_val)[:, None] * edge_val.conj()[None, :], 0.0)
        c2_ee = jnp.where(same_edge, (w_em * edge_val)[:, None] * edge_val[None, :], 0.0)
        I1 = I1 + c1_cross + c1_cross.conj().T + c1_ee
        I2 = I2 + c2_cross + c2_cross.T + c2_ee

    Delta_YY = _interleave_2x2(
        0.5 * (I1 + I2).real,
        0.5 * (I2 - I1).imag,
        0.5 * (I2 + I1).imag,
        0.5 * (I1 - I2).real,
    )
    return 0.5 * (Delta_YY + Delta_YY.T), decomp


def apply_gYH_Dinv_rM(r_M: Array, decomp: dict) -> Array:
    r"""Compute $g_{YH} D_{\mathrm{reg}}^{-1} r_M$ of shape `(2*N,)` in $O(N^3)$ using the division-free decomposition."""
    N = r_M.shape[0]
    w = decomp["w"]
    eta = decomp["eta"]
    u = decomp["u"]
    bulk_coeff = decomp["bulk_coeff"]
    inc_sites = decomp["inc_sites"]
    inc_vecs = decomp["inc_vecs"]
    edge_val = decomp["edge_val"]
    s1 = decomp["s1"]
    s2 = decomp["s2"]

    eye = jnp.eye(N, dtype=bool)
    r_sym = jnp.where(eye, 0.0, 0.5 * (r_M + r_M.T))

    # 1) Bulk: ∑_{p<q} 8 w_p w_q (bulk_coeff_m v_p v_q u_{mp} u_{mq}) r_M[p, q]
    # = 4 * bulk_coeff_m * ∑_{p,q} u_{mp} (eta_p eta_q r_sym[p,q]) u_{mq}
    R_bulk = r_sym * jnp.outer(eta, eta)
    T = u @ R_bulk
    res_C = 4.0 * bulk_coeff * jnp.sum(T * u, axis=1)

    # 2) 3 incident stars: for each r in {0, 1, 2}, center p = inc_sites[m, r],
    # sum over q != p: 8 w[p] w[q] inc_vecs[m, r, q] r_sym[p, q]!
    r_at_pr = r_sym[inc_sites]  # (N, 3, N)
    w_pr = w[inc_sites]  # (N, 3)
    res_C = res_C + 8.0 * jnp.sum(
        w_pr * jnp.sum(inc_vecs * r_at_pr * w[None, None, :], axis=2), axis=1
    )

    # 3) Residual edge {s1[m], s2[m]}:
    if N >= 3:
        res_C = res_C + 8.0 * w[s1] * w[s2] * edge_val * r_sym[s1, s2]

    return _interleave_1d(res_C.real, res_C.imag).astype(r_M.dtype)


def apply_gHY_domega(domega: Array, decomp: dict) -> Array:
    r"""Compute the symmetric `(N, N)` matrix $(g_{HY}\,\mathrm{d}\omega)_{pq}$ in $O(N^3)$ without divisions."""
    N = domega.shape[0] // 2
    v = decomp["v"]
    u = decomp["u"]
    bulk_coeff = decomp["bulk_coeff"]
    inc_vecs = decomp["inc_vecs"]
    edge_val = decomp["edge_val"]
    s1 = decomp["s1"]
    s2 = decomp["s2"]

    dw_C = domega[0::2] + 1j * domega[1::2]  # (N,)

    # 1) Bulk: Re( ∑_m (bulk_coeff_m^* dw_C_m) u_{mp}^* u_{mq}^* ) * v_p v_q
    # Note Re(z) = Re(z^*) -> ∑_m (bulk_coeff_m dw_C_m^*) u_{mp} u_{mq}
    wm = bulk_coeff * dw_C.conj()
    bulk_mat = ((u.T * wm[None, :]) @ u).real
    out = jnp.outer(v, v) * bulk_mat

    # 2) 3 incident stars: pair {inc_sites[m, r], q} gets Re(inc_vecs[m, r, q]^* dw_C[m])!
    # r = 0 has inc_sites[m, 0] == m directly:
    star0_contrib = (inc_vecs[:, 0, :].conj() * dw_C[:, None]).real
    out = out + star0_contrib + star0_contrib.T
    # r = 1, 2 scatter-add into rows s1[m], s2[m]:
    c1 = (inc_vecs[:, 1, :].conj() * dw_C[:, None]).real
    out = out.at[s1, :].add(c1).at[:, s1].add(c1.T)
    if N >= 3:
        c2 = (inc_vecs[:, 2, :].conj() * dw_C[:, None]).real
        out = out.at[s2, :].add(c2).at[:, s2].add(c2.T)
        # 3) Residual edge {s1[m], s2[m]}:
        ce = (edge_val.conj() * dw_C).real
        out = out.at[s1, s2].add(ce).at[s2, s1].add(ce)

    return jnp.where(jnp.eye(N, dtype=bool), 0.0, out)


def solve_metric_schur(
    phi: Array,
    M: Array,
    rhs_u: Array,
    rhs_omega: Array,
    rhs_M: Array,
    *,
    eps_v: float = 0.0,
    lam_local: float = 0.0,
    rtol: float = 1e-12,
) -> tuple[Array, Array, Array]:
    r"""Solve the pure Chart B metric system $g_{\mathrm{reg}} [\mathrm{d}u, \mathrm{d}\omega, \mathrm{d}M] = \mathrm{rhs}$ in $O(N^3)$ time and $O(N^2)$ memory."""
    N = phi.shape[0]
    _, G_XY, G_YY, aux = build_local_gram_blocks(phi, M, include_gxx=False)
    c, gamma = aux["c"], aux["gamma"]

    r_z = rhs_u[:, 0] + 1j * rhs_u[:, 1]
    shift_vec = -0.5 * (r_z.conj() * gamma).imag
    r_M_hor = rhs_M + jnp.outer(shift_vec, c) + jnp.outer(c, shift_vec)
    r_M_hor = jnp.where(jnp.eye(N, dtype=bool), 0.0, r_M_hor)

    r_X = rhs_u.reshape(2 * N)
    r_Y = rhs_omega.reshape(2 * N)

    g_XX_diag = 0.5 + lam_local
    g_XY = 2.0 * G_XY.real
    g_YY = 2.0 * G_YY.real + lam_local * jnp.eye(2 * N, dtype=c.dtype)

    Delta_YY, decomp = compute_schur_delta_YY(aux, eps_v=eps_v, is_pure=True)
    r_Y_eff = r_Y - apply_gYH_Dinv_rM(r_M_hor, decomp)

    S_YY = g_YY - Delta_YY - (g_XY.T @ g_XY) / g_XX_diag
    S_YY = 0.5 * (S_YY + S_YY.T)
    rhs_Y_red = r_Y_eff - (g_XY.T @ r_X) / g_XX_diag

    if lam_local > 0.0:
        domega_vec = jax.scipy.linalg.cho_solve(
            jax.scipy.linalg.cho_factor(S_YY), rhs_Y_red
        )
    else:
        domega_vec = masked_symmetric_solve(S_YY, rhs_Y_red, rtol)

    u_tilde_vec = (r_X - g_XY @ domega_vec) / g_XX_diag
    gHY_dw = apply_gHY_domega(domega_vec, decomp)
    w = decomp["w"]
    dM = 8.0 * jnp.outer(w, w) * (r_M_hor - gHY_dw)
    dM = jnp.where(jnp.eye(N, dtype=bool), 0.0, dM)

    tilde_z = u_tilde_vec[0::2] + 1j * u_tilde_vec[1::2]
    dz = tilde_z + 0.5j * gamma * (dM @ c)
    du = jnp.stack([dz.real, dz.imag], axis=-1)
    return du, domega_vec.reshape(N, 2), dM


def _compute_F_Dinv_LT(coeff_L: Array, decomp: dict) -> Array:
    r"""Compute the exact $2N \times 2N$ matrix $F D^{+} L^{\mathsf{T}}$ in $O(N^3)$ without materializing $F$ or $L$.

    Here $L = \omega_{YH}$ has entries $L_{2m, \{m, k\}} = \operatorname{Re}(c_{mk})$ and
    $L_{2m+1, \{m, k\}} = \operatorname{Im}(c_{mk})$, where $c_{mk}$ is `coeff_L[m, k]`.
    For each column $2n$ (or $2n + 1$) of $L^{\mathsf{T}}$, the symmetric pair vector has
    support only on the star centered at site $n$, with entries $a_{x, nk} = \operatorname{Re}(c_{nk})$
    and $a_{y, nk} = \operatorname{Im}(c_{nk})$.
    """
    N = coeff_L.shape[0]
    w = decomp["w"]
    eta = decomp["eta"]
    u = decomp["u"]
    bulk_coeff = decomp["bulk_coeff"]
    inc_sites = decomp["inc_sites"]  # (N, 3)
    inc_vecs = decomp["inc_vecs"]  # (N, 3, N)
    edge_val = decomp["edge_val"]  # (N,)
    s1 = decomp["s1"]
    s2 = decomp["s2"]

    ax = coeff_L.real  # (N, N), zero diag
    ay = coeff_L.imag  # (N, N), zero diag

    def one_comp(a_mat: Array) -> Array:
        r"""Compute the `(N, N)` complex matrix $C_{mn} = \sum_{p < q} 8 w_p w_q F_{m, pq} L_{n, pq}$."""
        # L_{n, {p, q}} is nonzero ONLY if p == n (val a_mat[n, q]) or q == n (val a_mat[n, p]).
        # 1) Bulk(m) x L(n): ∑_{k != n} 8 w_n w_k (bulk_coeff_m v_n v_k u_{mn} u_{mk}) a_mat[n, k]
        # = 8 * eta_n * bulk_coeff_m * u_{m, n} * (u @ (a_mat * eta[None, :]).T)[m, n]
        A_eta = a_mat * eta[None, :]  # (N, N)
        U_A = u @ A_eta.T  # ONE N x N GEMM!
        C = 8.0 * bulk_coeff[:, None] * eta[None, :] * u * U_A

        # 2) Star(m, r) x L(n):
        #    - If inc_sites[m, r] == n: ∑_k 8 w_n w_k inc_vecs[m, r, k] a_mat[n, k]
        #    - If inc_sites[m, r] != n: single pair {inc_sites[m, r], n} -> 8 w[p] w[n] inc_vecs[m, r, n] a_mat[n, p]
        inc_w = inc_vecs.reshape(3 * N, N) * w[None, :]
        dot_mat = (inc_w @ a_mat.T).reshape(N, 3, N)  # [m, r, n]
        idx_n = jnp.arange(N)
        same_n = inc_sites[:, :, None] == idx_n[None, None, :]  # (N, 3, N)
        w_pr = w[inc_sites]  # (N, 3)
        # Gather a_mat[n, inc_sites[m, r]] -> a_mat.T[inc_sites] has shape (N, 3, N) [m, r, n]!
        a_n_pr = a_mat.T[inc_sites]  # [m, r, n] = a_mat[n, inc_sites[m, r]]
        term_same = 8.0 * w_pr[:, :, None] * dot_mat
        term_diff = 8.0 * w_pr[:, :, None] * w[None, None, :] * inc_vecs * a_n_pr
        C = C + jnp.sum(jnp.where(same_n, term_same, term_diff), axis=1)

        # 3) Edge(m) = {s1[m], s2[m]} x L(n): nonzero if n == s1[m] or n == s2[m]!
        if N >= 3:
            w_em = 8.0 * w[s1] * w[s2] * edge_val  # (N,)
            is_s1 = idx_n[None, :] == s1[:, None]
            is_s2 = idx_n[None, :] == s2[:, None]
            C = C + jnp.where(is_s1, (w_em * a_mat[s1, s2])[:, None], 0.0)
            C = C + jnp.where(is_s2, (w_em * a_mat[s2, s1])[:, None], 0.0)
        return C

    Cx = one_comp(ax)  # [m, n] complex -> rows 2m, 2m+1, cols 2n
    Cy = one_comp(ay)  # [m, n] complex -> rows 2m, 2m+1, cols 2n+1
    return _interleave_2x2(Cx.real, Cy.real, Cx.imag, Cy.imag).astype(ax.dtype)


def solve_presymplectic_cubic(
    phi: Array,
    M: Array,
    dE_u: Array,
    dE_omega: Array,
    dE_M: Array,
    *,
    rtol: float = 1e-12,
) -> tuple[Array, Array, Array]:
    r"""Exact $O(N^3)$-time, $O(N^2)$-memory metric-weighted projected Lagrangian TDVP ($\omega \dot{x} = -\mathrm{d}E$).

    Matches dense `masked_symplectic_solve(g_full, omega_full, -dE_full)` to machine
    precision across all $N$ (including $N \le 5$, generic $N \ge 6$, polarized $\theta = 0$,
    near-CZ, and rank-deficient $\omega_{YH}$ such as equatorial $N = 6$).
    """
    N = phi.shape[0]
    G_XX, G_XY, G_YY, aux = build_local_gram_blocks(phi, M)
    c, gamma, v, s_plus, P_loo, sin_h = (
        aux["c"],
        aux["gamma"],
        aux["v"],
        aux["s_plus"],
        aux["P_loo"],
        aux["sin_h"],
    )

    # 1) Horizontal pullback M -> H on covector dE
    e_z = dE_u[:, 0] + 1j * dE_u[:, 1]
    shift_vec = -0.5 * (e_z.conj() * gamma).imag
    e_H = dE_M + jnp.outer(shift_vec, c) + jnp.outer(c, shift_vec)
    e_H = jnp.where(jnp.eye(N, dtype=bool), 0.0, e_H)
    e_X = dE_u.reshape(2 * N)
    e_Y = dE_omega.reshape(2 * N)

    # 2) Simultaneous X-elimination from BOTH g and ω (since K_X = A^{-1} B = ω_XX^{-1} B_ω = 2 B!)
    g_XY = 2.0 * G_XY.real
    g_YY = 2.0 * G_YY.real
    omega_XX = 2.0 * G_XX.imag
    omega_XX_inv = -4.0 * omega_XX  # exact inverse of 0.5 I_N kron [[0,1],[-1,0]]
    omega_XY = 2.0 * G_XY.imag
    omega_YY = 2.0 * G_YY.imag

    K_X = 2.0 * g_XY
    e_Y1 = e_Y - K_X.T @ e_X
    omega_Y1Y1 = omega_YY + omega_XY.T @ omega_XX_inv @ omega_XY
    omega_Y1Y1 = 0.5 * (omega_Y1Y1 - omega_Y1Y1.T)
    # Decoupled X' velocity: ω_XX ẋ' = -e_X => ẋ' = -ω_XX^{-1} e_X
    x_prime_dot = -(omega_XX_inv @ e_X)

    # 3) Horizontal shift Y' = Y1 - H D⁺ Fᵀ (eliminates g_{Y1, H} = F!)
    # Mask sites with v_p <= rtol * max(v, 1) (in ker g at threshold rtol) consistently
    # across D⁺, Delta_YY, F D⁺ Lᵀ, and R = L D⁺ Lᵀ!
    v_eff = jnp.where(v > rtol * jnp.maximum(jnp.max(v, initial=0.0), 1.0), v, 0.0)
    aux_masked = {**aux, "v": v_eff}
    Delta_YY, decomp = compute_schur_delta_YY(aux_masked, eps_v=0.0, is_pure=True)
    S_YY = g_YY - 2.0 * (g_XY.T @ g_XY) - Delta_YY
    S_YY = 0.5 * (S_YY + S_YY.T)
    e_Yp = e_Y1 - apply_gYH_Dinv_rM(e_H, decomp)

    # Ultra-sparse L = ω_{YH}: coeff_L[p, q] = -0.5 v_q sin(M_{pq}/2) s_plus_p P_{p\q}
    coeff_L = jnp.where(
        jnp.eye(N, dtype=bool), 0.0, -0.5 * v_eff[None, :] * sin_h * (s_plus[:, None] * P_loo)
    )
    FDL = _compute_F_Dinv_LT(coeff_L, decomp)  # (2N, 2N) = F D⁺ Lᵀ
    W_skew = omega_Y1Y1 + FDL - FDL.T
    W_skew = 0.5 * (W_skew - W_skew.T)

    # 4) Compress H onto im(D^{+1/2} Lᵀ) via 2N x 2N matrix R = L D⁺ Lᵀ (O(N²)!)
    w = decomp["w"]
    ax, ay = coeff_L.real, coeff_L.imag
    w_pair = 8.0 * jnp.outer(w, w)
    eye = jnp.eye(N, dtype=bool)
    r00 = jnp.where(eye, (8.0 * w * jnp.sum(w[None, :] * ax * ax, axis=1))[:, None], w_pair * ax * ax.T)
    r01 = jnp.where(eye, (8.0 * w * jnp.sum(w[None, :] * ax * ay, axis=1))[:, None], w_pair * ax * ay.T)
    r10 = jnp.where(eye, (8.0 * w * jnp.sum(w[None, :] * ay * ax, axis=1))[:, None], w_pair * ay * ax.T)
    r11 = jnp.where(eye, (8.0 * w * jnp.sum(w[None, :] * ay * ay, axis=1))[:, None], w_pair * ay * ay.T)
    R = _interleave_2x2(r00, r01, r10, r11)
    R = 0.5 * (R + R.T)

    # Eigendecompose R = Q Λ Qᵀ. Note R's eigenvalues are squared singular values of L D^{-1/2},
    # so threshold against rtol (NOT rtol^2 = 1e-24 < FP64 machine eps!) to reject roundoff zeros!
    lam_R, Q_R = jnp.linalg.eigh(R)
    r_max = jnp.max(lam_R, initial=0.0)
    keep_R = lam_R > rtol * jnp.maximum(r_max, 1.0)
    sqrt_lam = jnp.where(keep_R, jnp.sqrt(jnp.where(keep_R, lam_R, 0.0)), 0.0)
    inv_sqrt_lam = jnp.where(keep_R, 1.0 / jnp.where(keep_R, sqrt_lam, 1.0), 0.0)
    mask_R = keep_R.astype(c.dtype)

    # L D⁺ e_H (size 2N, O(N²)):
    r_M_w = 8.0 * jnp.outer(w, w) * e_H
    L_Dinv_eH = _interleave_1d(jnp.sum(ax * r_M_w, axis=1), jnp.sum(ay * r_M_w, axis=1))
    e_z_comp = inv_sqrt_lam * (Q_R.T @ L_Dinv_eH)

    # Assemble 4N × 4N compressed (g_4N, omega_4N, rhs_4N)!
    L_comp = Q_R * sqrt_lam[None, :]  # (2N, 2N)
    zeros_2N = jnp.zeros((2 * N, 2 * N), dtype=c.dtype)
    g_4N = jnp.block([[S_YY, zeros_2N], [zeros_2N, jnp.diag(mask_R)]])
    omega_4N = jnp.block([[W_skew, L_comp], [-L_comp.T, zeros_2N]])
    rhs_4N = -jnp.concatenate([e_Yp, e_z_comp])

    sol_4N = masked_symplectic_solve(g_4N, omega_4N, rhs_4N, rtol_g=rtol, rtol_w=rtol)
    domega_vec = sol_4N[: 2 * N]
    dz_comp = sol_4N[2 * N :]

    # 5) Unpack dH' = D⁺ Lᵀ (Q Λ^{-1/2} dz_comp) in O(N²), then undo Y' and X' and H lifts!
    y_vec = Q_R @ (inv_sqrt_lam * dz_comp)
    yx, yy = y_vec[0::2], y_vec[1::2]
    LT_y = (ax * yx[:, None] + ay * yy[:, None]) + (ax * yx[:, None] + ay * yy[:, None]).T
    dH_prime = 8.0 * jnp.outer(w, w) * LT_y
    dH_prime = jnp.where(jnp.eye(N, dtype=bool), 0.0, dH_prime)

    # Undo Y' = Y1 - H D⁺ Fᵀ => dM = dH' - D⁺ (Fᵀ domega)
    gHY_dw = apply_gHY_domega(domega_vec, decomp)
    dM = dH_prime - 8.0 * jnp.outer(w, w) * gHY_dw
    dM = jnp.where(jnp.eye(N, dtype=bool), 0.0, dM)

    # Undo X' = X + K_X Y => u_tilde = x_prime_dot - K_X domega
    u_tilde_vec = x_prime_dot - K_X @ domega_vec
    tilde_z = u_tilde_vec[0::2] + 1j * u_tilde_vec[1::2]
    dz = tilde_z + 0.5j * gamma * (dM @ c)
    du = jnp.stack([dz.real, dz.imag], axis=-1)
    return du, domega_vec.reshape(N, 2), dM


def solve_thermal_metric_schur(
    u: Array,
    lam: Array,
    M: Array,
    grad_lam: Array,
    grad_Xt: Array,
    grad_Y: Array,
    grad_M: Array,
    *,
    eps_v: float = 0.0,
    lam_local: float = 0.0,
    rtol: float = 1e-12,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Complete fixed-ancilla thermal Chart B ($N + 3N_{\mathrm{in}} + 2N_{\mathrm{out}} + K$) $2N \times 2N$ Schur metric solve.

    Solves $g_{\mathrm{purif}} [\mathrm{d}\lambda, \mathrm{d}X_t, \mathrm{d}X_s, \mathrm{d}Y, \mathrm{d}M] = -[\nabla_\lambda, \nabla_{X_t}, 0, \nabla_Y, \nabla_M]$
    in $O(N^3)$ time and $O(N^2)$ memory, with exact analytical $(1 - r_n^2)$ cancellation
    in $g_{X_s, Y} = (1 - r_n^2) g_{\mathrm{scaled}}$ so that the $T \to 0$, $T \to \infty$,
    and $\theta_0 \to 0$ limits are completely smooth with no $0/0$ divisions.
    """
    N = lam.shape[0]
    cdtype = jnp.result_type(u, 1j)
    r_mag = jnp.tanh(0.5 * lam)
    sech2 = 1.0 / (jnp.cosh(0.5 * lam) ** 2)  # exact 1 - r_mag^2 (no cancellation at large lam!)

    # Body-frame Bloch vectors r_vec[n] = r_mag[n] * n_hat[n] where n_hat[n, a] = R_u[a, 2]
    # Note u @ diag((1+r)/2, (1-r)/2) @ u† = 0.5 (I + r (u σ_z u†))
    # Since u† σ_a u = ∑_b R_u[a, b] σ_b, we have u σ_z u† = ∑_a R_u[a, 2] σ_a!
    R_u = su2_to_so3(u)  # (N, 3, 3): (u† σ_a u) = ∑_b R_u[a, b] σ_b
    n_hat = R_u[:, :, 2]  # (N, 3)
    r_vec = r_mag[:, None] * n_hat
    c = r_vec[:, 2]
    s_plus = 0.5 * (r_vec[:, 0] + 1j * r_vec[:, 1])
    # Pole-safe variance v_n = sech^2(lam/2) + r^2 * 4 |u_{00}|^2 |u_{10}|^2 = 1 - c_n^2!
    phi_u = u[:, :, 0]
    p0_2 = phi_u[:, 0].real**2 + phi_u[:, 0].imag**2
    p1_2 = phi_u[:, 1].real**2 + phi_u[:, 1].imag**2
    v = sech2 + (r_mag**2) * (4.0 * p0_2 * p1_2)

    m_vec, C_2b, A, P, P_loo, sin_h, _ = body_moments(c, s_plus, M)

    # 0) Decoupled λ block: g_{lam, lam} = diag(sech^2(lam/2) / 8)
    safe_s2 = jnp.where(sech2 > 1e-14, sech2, 1.0)
    dlam = jnp.where(sech2 > 1e-14, -8.0 * grad_lam / safe_s2, 0.0)

    # 1) Analytic g_{Xs, Y} = sech^2(lam/2) * g_Xs_Y_scaled (O(N²)!)
    eye = jnp.eye(N, dtype=bool)
    z_off = 1j * n_hat[:, 2:3] * sin_h.T * (s_plus[None, :] * P_loo.T)  # [n, m]
    z_diag = 0.5 * (n_hat[:, 0] + 1j * n_hat[:, 1]) * P
    z_xs = jnp.where(eye, z_diag[:, None], z_off)
    g_Xs_Y_scaled = jnp.stack([z_xs.real, z_xs.imag], axis=-1).reshape(N, 2 * N)

    # 2) Analytic g_{Xt, Y} (2N x 2N, O(N²)!)
    sx = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=cdtype)
    sy = jnp.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=cdtype)
    sz = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=cdtype)
    sp = jnp.array([[0.0, 1.0], [0.0, 0.0]], dtype=cdtype)
    sm = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=cdtype)
    uh = jnp.swapaxes(u.conj(), -1, -2)
    diag_rho = jnp.stack([0.5 * (1.0 + r_mag), 0.5 * (1.0 - r_mag)], axis=-1).astype(cdtype)
    rho_in = u @ (diag_rho[:, :, None] * uh)  # (N, 2, 2)

    s_P = s_plus[None, :] * P_loo.T  # [n, m]
    xt_blocks = []
    for pauli_a in (sx, sy):
        gen_a = u @ pauli_a[None, :, :] @ uh  # (N, 2, 2)
        rho_gen = rho_in @ gen_a
        qp = jnp.einsum("nij,ji->n", rho_gen, sp)
        qm = jnp.einsum("nij,ji->n", rho_gen, sm)
        dz = jnp.einsum("nij,ji->n", rho_gen, sz)
        zp = 1j * sin_h.T * dz[:, None] * s_P
        zm = -1j * sin_h.T * dz[:, None] * s_P.conj()
        gx = jnp.where(eye, (0.5 * (qp * P + qm * P.conj()).real)[:, None], 0.5 * (zp + zm).real)
        gy = jnp.where(eye, (0.5 * (-1j * (qp * P - qm * P.conj())).real)[:, None], 0.5 * (-1j * (zp - zm)).real)
        xt_blocks.append((gx, gy))
    g_Xt_Y = _interleave_2x2(xt_blocks[0][0], xt_blocks[0][1], xt_blocks[1][0], xt_blocks[1][1])

    # 3) g_YY = 2 Re(G_YY)
    mm = m_vec[:, None, :2, None] * m_vec[None, :, None, :2]
    g_yy_blk = 0.5 * (C_2b[:, :, :2, :2] - mm)
    g00 = jnp.where(eye, (0.5 * (1.0 - m_vec[:, 0] ** 2))[:, None], g_yy_blk[:, :, 0, 0])
    g01 = jnp.where(eye, (-0.5 * m_vec[:, 0] * m_vec[:, 1])[:, None], g_yy_blk[:, :, 0, 1])
    g10 = jnp.where(eye, (-0.5 * m_vec[:, 0] * m_vec[:, 1])[:, None], g_yy_blk[:, :, 1, 0])
    g11 = jnp.where(eye, (0.5 * (1.0 - m_vec[:, 1] ** 2))[:, None], g_yy_blk[:, :, 1, 1])
    g_YY = _interleave_2x2(g00, g01, g10, g11)
    g_YY = 0.5 * (g_YY + g_YY.T) + lam_local * jnp.eye(2 * N, dtype=c.dtype)

    # 4) Horizontal lift M -> H + (c_q/2) X_pz + (c_p/2) X_qz
    # Remember u_n† σ_z u_n = ∑_a R_u[n, 2, a] σ_a!
    R_z = R_u[:, 2, :]  # (N, 3): [R_u[n, 2, 0], R_u[n, 2, 1], R_u[n, 2, 2]]
    grad_Xt_2 = grad_Xt.reshape(N, 2)
    grad_X_pz = R_z[:, 0] * grad_Xt_2[:, 0] + R_z[:, 1] * grad_Xt_2[:, 1]
    r_H = -(grad_M - 0.5 * jnp.outer(grad_X_pz, c) - 0.5 * jnp.outer(c, grad_X_pz))
    r_H = jnp.where(jnp.eye(N, dtype=bool), 0.0, r_H)
    r_Xt = -grad_Xt.reshape(2 * N)
    r_Y = -grad_Y.reshape(2 * N)

    # 5) 2N × 2N Schur complement eliminating Xt, Xs, AND H (zero division by sech2!)
    aux_th = {
        "c": c,
        "v": v,
        "s_plus": s_plus,
        "A": A,
        "P_loo": P_loo,
        "sin_h": sin_h,
    }
    Delta_YY, decomp = compute_schur_delta_YY(aux_th, eps_v=eps_v, is_pure=False)
    g_Xt_diag = 0.5 + lam_local
    # For Xs: g_Xs = 0.5 * sech2 + lam_local; notice g_Xs_Y = sech2 * g_Xs_Y_scaled!
    # Ratio sech2^2 / (0.5 * sech2 + lam_local) = 2 * sech2 * (sech2 / (sech2 + 2 lam_local))!
    xs_weight = jnp.where(
        lam_local > 0.0,
        (sech2 * sech2) / (0.5 * sech2 + lam_local),
        2.0 * sech2,
    )
    S_YY = (
        g_YY
        - Delta_YY
        - (g_Xt_Y.T @ g_Xt_Y) / g_Xt_diag
        - g_Xs_Y_scaled.T @ (xs_weight[:, None] * g_Xs_Y_scaled)
    )
    S_YY = 0.5 * (S_YY + S_YY.T)
    rhs_Y = r_Y - apply_gYH_Dinv_rM(r_H, decomp) - (g_Xt_Y.T @ r_Xt) / g_Xt_diag

    if lam_local > 0.0:
        dY = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(S_YY), rhs_Y)
    else:
        dY = masked_symmetric_solve(S_YY, rhs_Y, rtol)

    dXt_hor = (r_Xt - g_Xt_Y @ dY) / g_Xt_diag
    xs_back = jnp.where(lam_local > 0.0, sech2 / (0.5 * sech2 + lam_local), 2.0)
    dXs_hor = -xs_back * (g_Xs_Y_scaled @ dY)

    w_reg = decomp["w"]
    dM = 8.0 * jnp.outer(w_reg, w_reg) * (r_H - apply_gHY_domega(dY, decomp))
    dM = jnp.where(jnp.eye(N, dtype=bool), 0.0, dM)

    # 6) Undo horizontal lift into (dXt, dXs)
    dMc = dM @ c  # (N,)
    dXt = dXt_hor.reshape(N, 2) - 0.5 * dMc[:, None] * R_z[:, :2]
    dXs = dXs_hor - 0.5 * dMc * R_z[:, 2]
    return dlam, dXt, dXs, dY.reshape(N, 2), dM


def retract_chart_b(
    phi: Array,
    w: Array,
    M: Array,
    du: Array,
    domega: Array,
    dM: Array,
    h: Array | float,
) -> tuple[Array, Array, Array]:
    """Exact second-order-consistent Lie-group retraction on Chart B `(phi, w, M)`."""
    N = phi.shape[0]
    # Inner spinor geodesic: |φ(h)⟩ = cos(h|dz|/2)|φ⟩ + sin(h|dz|/2) (dz/|dz|) |φ^⊥⟩
    dz = du[:, 0] + 1j * du[:, 1]
    mag = jnp.abs(dz)
    half_angle = 0.5 * h * mag
    small = half_angle < 1e-7
    safe_mag = jnp.where(small, 1.0, mag)
    coeff_perp = jnp.where(small, 0.5 * h * dz, jnp.sin(half_angle) * (dz / safe_mag))
    phi_perp = jnp.stack([-phi[:, 1].conj(), phi[:, 0].conj()], axis=-1)
    phi_new = jnp.cos(half_angle)[:, None] * phi + coeff_perp[:, None] * phi_perp
    phi_new = phi_new / jnp.linalg.norm(phi_new, axis=-1, keepdims=True)

    # Outer SU(2) exponential: w_new = w @ exp(-i/2 h (domega_x σ_x + domega_y σ_y))
    omega3 = jnp.concatenate([h * domega, jnp.zeros((N, 1), dtype=domega.dtype)], axis=-1)
    w_new = w @ exp_su2(omega3)

    # Symmetric zero-diagonal M
    M_new = 0.5 * ((M + h * dM) + (M + h * dM).T)
    M_new = jnp.where(jnp.eye(N, dtype=bool), 0.0, M_new)
    return phi_new, w_new, M_new
