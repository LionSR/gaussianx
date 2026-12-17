r"""Root-free, division-free fermionic number-twist and parity kernels.

Computes exact ordered twisted expectations

$$
\operatorname{Tr}\!\left(\rho_G \exp\!\left(i \sum_j \alpha_j n_j\right) L_1 \cdots L_k\right)
$$

for pure and thermal paired fermionic Gaussian states via the asymmetric bordered
Pfaffian (`2012.12162` / `1707.05902`), backed by `pfaffian.pf` and
`pfaffian.pf_and_adjugate` (division-free, $O(n^2)$-memory reverse AD, certified
through 3rd derivatives even at exact zero overlap $\operatorname{Pf}(B) = 0$).
"""

import jax
import jax.numpy as jnp
from jax import Array

from .fermions import majorana_covariance
from .pfaffian import _adj_from_congruence, _d2G_T0, _dG_T0, pf, pf_and_adjugate


def _svd_block_congruence(K: Array) -> tuple[Array, Array, Array]:
    r"""For $2m \times 2m$ block-off-diagonal skew $A = \begin{pmatrix} 0 & K \\ -K^{\mathsf{T}} & 0 \end{pmatrix}$, return `(t, L, inv_det_L)`."""
    m = K.shape[-1]
    U, s, Vh = jnp.linalg.svd(K, full_matrices=False)
    n = 2 * m
    L = jnp.zeros((n, n), dtype=K.dtype)
    L = L.at[0::2, :m].set(U.conj().T)
    L = L.at[1::2, m:].set(jnp.conj(Vh))
    perm_sign = -1.0 if ((m * (m - 1)) // 2) % 2 else 1.0
    inv_det_L = perm_sign * jnp.linalg.det(U @ Vh)
    return s.astype(K.dtype), L, inv_det_L


def _block_skew_parts(A: Array) -> tuple[Array, Array]:
    m = A.shape[-1] // 2
    t, L, inv_det_L = _svd_block_congruence(A[:m, m:])
    return _adj_from_congruence(t, L, inv_det_L)


@jax.custom_jvp
def _block_skew_d1(
    _A: Array, t: Array, L: Array, inv_det_L: Array, G: Array, dA: Array
) -> tuple[Array, Array]:
    F = L @ dA @ L.T
    dG = inv_det_L * (L.T @ _dG_T0(t, F) @ L)
    return 0.5 * jnp.sum(G.mT * dA), dG


@_block_skew_d1.defjvp
def _block_skew_d1_jvp(primals, tangents):
    A, _t, _L, _inv_det_L, _G, dA1 = primals
    dA2, _, _, _, _, ddA1 = tangents
    m = A.shape[-1] // 2
    t, L, inv_det_L = _svd_block_congruence(A[:m, m:])
    F1, F2, Fd = L @ dA1 @ L.T, L @ dA2 @ L.T, L @ ddA1 @ L.T
    dG1 = inv_det_L * (L.T @ _dG_T0(t, F1) @ L)
    dG2 = inv_det_L * (L.T @ _dG_T0(t, F2) @ L)
    _, G = _adj_from_congruence(t, L, inv_det_L)
    dval1 = 0.5 * jnp.sum(G.mT * dA1)
    ddval = 0.5 * jnp.sum(dG2.mT * dA1) + 0.5 * jnp.sum(G.mT * ddA1)
    ddG = inv_det_L * (L.T @ (_d2G_T0(t, F1, F2) + _dG_T0(t, Fd)) @ L)
    return (dval1, dG1), (ddval, ddG)


def _block_skew_jvp_pair(A: Array, dA: Array):
    m = A.shape[-1] // 2
    t, L, inv_det_L = _svd_block_congruence(A[:m, m:])
    val, G = _adj_from_congruence(t, L, inv_det_L)
    return (val, G), _block_skew_d1(A, t, L, inv_det_L, G, dA)


@jax.custom_jvp
def _block_svd_pf_and_adj(A: Array) -> tuple[Array, Array]:
    return _block_skew_parts(A)


@_block_svd_pf_and_adj.defjvp
def _block_svd_pf_and_adj_jvp(primals, tangents):
    (A,), (dA,) = primals, tangents
    return _block_skew_jvp_pair(A, dA)


def _block_lu_check(A: Array) -> tuple[Array, Array, Array, Array]:
    r"""Factor the $m \times m$ off-diagonal block $K = A_{:m, m:}$ via LU with conditioning guard."""
    m = A.shape[-1] // 2
    K = A[:m, m:]
    lu, piv = jax.scipy.linalg.lu_factor(K)
    diag_u = jnp.diag(lu)
    abs_u = jnp.abs(diag_u)
    one_r = jnp.ones((), dtype=abs_u.dtype)
    safe_abs = jnp.where(abs_u > 0, abs_u, one_r)
    n_swaps = jnp.sum(piv != jnp.arange(m, dtype=piv.dtype))
    piv_sign = jnp.where(n_swaps % 2 == 0, one_r, -one_r)
    phase = jnp.prod(diag_u / safe_abs)
    log_abs = jnp.sum(jnp.log(safe_abs))
    det_K = (piv_sign * phase * jnp.exp(log_abs)).astype(K.dtype)
    max_u = jnp.max(abs_u)
    min_u = jnp.min(abs_u)
    min_det = 1.0e-250 if abs_u.dtype == jnp.float64 else 1.0e-30
    lu_ok = (
        (max_u > 0)
        & (min_u > 1.0e-5 * max_u)
        & jnp.all(jnp.isfinite(diag_u))
        & jnp.isfinite(det_K)
        & (jnp.abs(det_K) > min_det)
    )
    return lu, piv, det_K, lu_ok


@jax.custom_jvp
def _block_lu_pf_and_inv(
    _A: Array, lu: Array, piv: Array, det_K: Array
) -> tuple[Array, Array]:
    r"""Return $(\operatorname{Pf}(A), A^{-1})$ for block-off-diagonal $A$ from prefactored LU of $K$."""
    m = lu.shape[-1]
    perm_sign = jnp.asarray(-1.0 if ((m * (m - 1)) // 2) % 2 else 1.0, dtype=lu.real.dtype)
    val = (perm_sign * det_K).astype(lu.dtype)
    M = jax.scipy.linalg.lu_solve((lu, piv), jnp.eye(m, dtype=lu.dtype))
    z = jnp.zeros((m, m), dtype=lu.dtype)
    A_inv = jnp.block([[z, -M.T], [M, z]])
    return val, A_inv


@_block_lu_pf_and_inv.defjvp
def _block_lu_pf_and_inv_jvp(primals, tangents):
    A, lu, piv, det_K = primals
    dA, _, _, _ = tangents
    val, A_inv = _block_lu_pf_and_inv(A, lu, piv, det_K)
    dval = 0.5 * val * jnp.sum(A_inv.mT * dA)
    dA_inv = -(A_inv @ dA @ A_inv)
    return (val, A_inv), (dval, dA_inv)


def _block_pf_and_adjugate(A: Array) -> tuple[Array, Array]:
    r"""Exact $(\operatorname{Pf}(A), G(A))$ for block-off-diagonal $A$: $m\times m$ LU fast path with SVD fallback."""
    m = A.shape[-1] // 2
    lu, piv, det_K, lu_ok = jax.lax.stop_gradient(_block_lu_check(A))
    lu_safe = jnp.where(lu_ok, lu, jnp.eye(m, dtype=lu.dtype))
    piv_safe = jnp.where(lu_ok, piv, jnp.arange(m, dtype=piv.dtype))
    det_safe = jnp.where(lu_ok, det_K, jnp.ones((), dtype=det_K.dtype))

    def _lu_branch(args):
        a, lu_, piv_, det_ = args
        val, A_inv = _block_lu_pf_and_inv(a, lu_, piv_, det_)
        return val, val * A_inv

    def _svd_branch(args):
        return _block_svd_pf_and_adj(args[0])

    return jax.lax.cond(lu_ok, _lu_branch, _svd_branch, (A, lu_safe, piv_safe, det_safe))


def _is_block_offdiag(A: Array) -> Array:
    m = A.shape[-1] // 2
    diag_max = jnp.maximum(jnp.max(jnp.abs(A[:m, :m])), jnp.max(jnp.abs(A[m:, m:])))
    off_scale = jnp.maximum(jnp.asarray(1.0, dtype=diag_max.dtype), jnp.max(jnp.abs(A[:m, m:])))
    return diag_max <= 1.0e-14 * off_scale


def _fast_pf_and_adjugate(A: Array) -> tuple[Array, Array]:
    r"""Exact $(\operatorname{Pf}(A), G(A))$ using $m \times m$ LU (SVD fallback when singular) if block-off-diagonal, else `pf_and_adjugate`."""
    n = A.shape[-1]
    if n == 0 or n % 2 != 0:
        return pf_and_adjugate(A)
    upper = jnp.triu(A, 1)
    A_skew = upper - upper.mT
    is_blk = jax.lax.stop_gradient(_is_block_offdiag(A_skew))
    return jax.lax.cond(is_blk, _block_pf_and_adjugate, pf_and_adjugate, A_skew)


def majorana_row_c(N: int, j: int, *, dagger: bool = False, dtype=jnp.complex128) -> Array:
    r"""Majorana linear form $\ell$ such that $\ell^{\mathsf{T}} A = c_j$ (`dagger=False`) or $c_j^\dagger$ (`dagger=True`).

    In FlowNGS Majorana convention $a_1 = c + c^\dagger$, $a_2 = i(c^\dagger - c)$,
    $A = (a_1, a_2)^{\mathsf{T}}$, so $c = \tfrac{1}{2}(a_1 + i a_2)$ and
    $c^\dagger = \tfrac{1}{2}(a_1 - i a_2)$.
    """
    row = jnp.zeros(2 * N, dtype=dtype)
    row = row.at[j].set(0.5)
    row = row.at[N + j].set(-0.5j if dagger else 0.5j)
    return row


def mode_majorana_rows(
    n_modes: int,
    indices: Array | tuple[int, ...] | list[int],
    *,
    dagger: bool = False,
    dtype=jnp.complex128,
) -> Array:
    r"""Build Majorana linear-form rows of shape `(m, 2 * n_modes)` for $c_a$ (`dagger=False`) or $c_a^\dagger$ (`dagger=True`)."""
    idx = jnp.asarray(indices, dtype=jnp.int32)
    m = idx.shape[0]
    rows = jnp.zeros((m, 2 * n_modes), dtype=dtype)
    ar = jnp.arange(m, dtype=jnp.int32)
    rows = rows.at[ar, idx].set(0.5)
    rows = rows.at[ar, n_modes + idx].set(-0.5j if dagger else 0.5j)
    return rows


def nambu_rows_to_majorana(rows_nambu: Array) -> Array:
    r"""Convert Nambu rows $L = r^{\mathsf{T}} C$ with $C = (c, c^\dagger)^{\mathsf{T}}$ to Majorana rows $L = \ell^{\mathsf{T}} A$."""
    c_part, cd_part = jnp.split(jnp.asarray(rows_nambu), 2, axis=-1)
    a1 = 0.5 * (c_part + cd_part)
    a2 = 0.5j * (c_part - cd_part)
    return jnp.concatenate([a1, a2], axis=-1)


def _to_majorana(Gamma: Array, *, is_majorana: bool) -> Array:
    if is_majorana:
        return Gamma
    return majorana_covariance(Gamma)


def _slice_fermion_majorana(
    Gamma_m: Array,
    alpha: Array,
    rows: Array | None,
    active: Array | tuple[int, ...] | list[int],
):
    N = Gamma_m.shape[-1] // 2
    idx_m = jnp.asarray(active, dtype=jnp.int32)
    idx_2 = jnp.concatenate([idx_m, idx_m + N])
    Gm_s = Gamma_m[..., idx_2, :][..., :, idx_2]
    alpha_s = alpha[..., idx_m]
    rows_s = None if rows is None else rows[..., idx_2]
    return Gm_s, alpha_s, rows_s


def _twist_kernel(Gamma_m: Array, alpha: Array):
    r"""Build asymmetric skew Pfaffian matrix $B$ and scaling vector `s_vec`."""
    N = Gamma_m.shape[-1] // 2
    cdtype = jnp.result_type(Gamma_m, alpha, 1j)
    alpha_c = jnp.asarray(alpha, dtype=cdtype)
    exp_ia = jnp.exp(1j * alpha_c)
    u = 0.5 * (1.0 + exp_ia)
    v = 0.5 * (1.0 - exp_ia)
    s_vec = jnp.concatenate([-1j * v, jnp.ones(N, dtype=cdtype)])
    zeros = jnp.zeros((N, N), dtype=cdtype)
    du = jnp.diag(u)
    U_block = jnp.block([[zeros, du], [-du, zeros]])
    Gm_c = jnp.asarray(Gamma_m, dtype=cdtype)
    B = (s_vec[:, None] * (-1j * Gm_c) * s_vec[None, :]) + U_block
    perm_sign = -1.0 if ((N * (N - 1)) // 2) % 2 else 1.0
    return B, s_vec, perm_sign


def fermion_twisted_expect(
    Gamma: Array,
    alpha: Array,
    rows_majorana: Array | None = None,
    *,
    is_majorana: bool = True,
    active: Array | tuple[int, ...] | list[int] | None = None,
) -> Array:
    r"""Return $\operatorname{Tr}\!\big(\rho_G \exp(i \sum_j \alpha_j n_j)\, L_1 \cdots L_k\big)$ via exact bordered Pfaffian.

    Works identically for pure and thermal paired Gaussian states, even at
    exact zero overlap $\langle \exp(i \boldsymbol{\alpha} \cdot \mathbf{n}) \rangle_G = 0$,
    and stays smooth and $2\pi$-periodic for all real $\boldsymbol{\alpha}$
    (certified through 3rd derivatives via `pfaffian.pf`).
    """
    Gamma_m = _to_majorana(Gamma, is_majorana=is_majorana)
    if active is not None:
        Gamma_m, alpha, rows_majorana = _slice_fermion_majorana(
            Gamma_m, alpha, rows_majorana, active
        )
    N = Gamma_m.shape[-1] // 2
    B, s_vec, perm_sign = _twist_kernel(Gamma_m, alpha)
    if rows_majorana is None or rows_majorana.shape[-2] == 0:
        return perm_sign * pf(B)

    L = jnp.asarray(rows_majorana, dtype=B.dtype)
    k = L.shape[-2]
    if k % 2 == 1:
        return jnp.zeros((), dtype=B.dtype)

    I_m_iG = jnp.eye(2 * N, dtype=B.dtype) - 1j * jnp.asarray(Gamma_m, dtype=B.dtype)
    P = s_vec[:, None] * (I_m_iG @ L.T)
    W_full = L @ I_m_iG @ L.T
    W_u = jnp.triu(W_full, 1)
    W = W_u - W_u.T
    M_border = jnp.block([[B, P], [-P.T, W]])
    return perm_sign * pf(M_border)


def fermion_twisted_2pt(
    Gamma: Array,
    alpha: Array,
    rows_left: Array,
    rows_right: Array,
    *,
    is_majorana: bool = True,
    active: Array | tuple[int, ...] | list[int] | None = None,
) -> Array:
    r"""Batched division-free 2-point table $\operatorname{Tr}\!\big(\rho_G \exp(i \boldsymbol{\alpha} \cdot \mathbf{n})\, L_a R_b\big)$ in one $O(N^3)$ pass.

    Uses `pfaffian.pf_and_adjugate` (division-free even when $\operatorname{Pf}(B) = 0$ with
    $\operatorname{corank} \le 2$, and certified through 2nd derivatives).
    `rows_left` has shape `(..., m1, 2*N)` or `(2*N,)`;
    `rows_right` has shape `(..., m2, 2*N)` or `(2*N,)`.
    """
    Gamma_m = _to_majorana(Gamma, is_majorana=is_majorana)
    if active is not None:
        N = Gamma_m.shape[-1] // 2
        idx_m = jnp.asarray(active, dtype=jnp.int32)
        idx_2 = jnp.concatenate([idx_m, idx_m + N])
        Gamma_m = Gamma_m[idx_2][:, idx_2]
        alpha = alpha[idx_m]
        rows_left = rows_left[..., idx_2]
        rows_right = rows_right[..., idx_2]

    N = Gamma_m.shape[-1] // 2
    B, s_vec, perm_sign = _twist_kernel(Gamma_m, alpha)
    pf_B, G_B = _fast_pf_and_adjugate(B) if B.ndim == 2 else pf_and_adjugate(B)
    I_m_iG = jnp.eye(2 * N, dtype=B.dtype) - 1j * jnp.asarray(Gamma_m, dtype=B.dtype)

    L1 = jnp.asarray(rows_left, dtype=B.dtype)
    L2 = jnp.asarray(rows_right, dtype=B.dtype)
    single = L1.ndim == 1 and L2.ndim == 1
    if L1.ndim == 1:
        L1 = L1[None, :]
    if L2.ndim == 1:
        L2 = L2[None, :]

    P1 = (I_m_iG @ L1.T) * s_vec[:, None]  # (2N, m1)
    P2 = (I_m_iG @ L2.T) * s_vec[:, None]  # (2N, m2)
    W12 = L1 @ I_m_iG @ L2.T  # (m1, m2)
    out = perm_sign * (W12 * pf_B + P1.T @ G_B @ P2)
    return out[0, 0] if single else out


def fermion_parity_2pt(
    Gamma: Array,
    subset: Array | tuple[int, ...] | list[int],
    rows_left: Array,
    rows_right: Array,
    *,
    is_majorana: bool = True,
) -> tuple[Array, Array]:
    r"""Exact reduced $2|S| \times 2|S|$ real-skew $(\langle P_S \rangle_G, \langle P_S L_a R_b \rangle_G)$ for $P_S = \exp(i\pi \sum_{j \in S} n_j)$.

    Reduces the core Pfaffian and adjugate from $4N \times 4N$ complex to $2|S| \times 2|S|$ real
    (and further to $|S| \times |S|$ real LU — with division-free SVD fallback at singular
    overlaps — whenever $\Gamma_{m, SS}$ is block-off-diagonal), exact and smooth through
    singular $\langle P_S \rangle_G = 0$ for pure and thermal states.
    """
    Gamma_m = _to_majorana(Gamma, is_majorana=is_majorana)
    N = Gamma_m.shape[-1] // 2
    idx_m = jnp.asarray(subset, dtype=jnp.int32)
    s = idx_m.shape[0]
    idx_2 = jnp.concatenate([idx_m, idx_m + N])
    A_S = Gamma_m[idx_2][:, idx_2]  # real 2|S|×2|S| skew matrix
    pf_S, G_S = _fast_pf_and_adjugate(A_S)
    sign_S = -1.0 if ((s * (s + 1)) // 2) % 2 else 1.0
    p_val = sign_S * pf_S

    cdtype = jnp.result_type(Gamma_m, rows_left, rows_right, 1j)
    I_m_iG = jnp.eye(2 * N, dtype=cdtype) - 1j * jnp.asarray(Gamma_m, dtype=cdtype)
    L1 = jnp.asarray(rows_left, dtype=cdtype)
    L2 = jnp.asarray(rows_right, dtype=cdtype)
    single = L1.ndim == 1 and L2.ndim == 1
    if L1.ndim == 1:
        L1 = L1[None, :]
    if L2.ndim == 1:
        L2 = L2[None, :]

    P1 = (I_m_iG @ L1.T)[idx_2, :]  # (2|S|, m1)
    P2 = (I_m_iG @ L2.T)[idx_2, :]  # (2|S|, m2)
    W12 = L1 @ I_m_iG @ L2.T
    out = sign_S * (W12 * pf_S + 1j * (P1.T @ G_S.astype(cdtype) @ P2))
    return p_val, (out[0, 0] if single else out)


def fermion_twisted_2pt_pair(
    Gamma: Array,
    alpha: Array,
    rows_left: Array,
    rows_right: Array,
    *,
    is_majorana: bool = True,
) -> tuple[Array, Array, Array, Array]:
    r"""Evaluate both $+\boldsymbol{\alpha}$ and $-\boldsymbol{\alpha}$ twisted $(\langle e^{\pm i \boldsymbol{\alpha}\cdot\mathbf{n}} \rangle_G, \langle e^{\pm i \boldsymbol{\alpha}\cdot\mathbf{n}} L_a R_b \rangle_G)$ in one Pfaffian pass.

    Uses the exact symmetry $B(-\boldsymbol{\alpha}) = -D B(\boldsymbol{\alpha})^* D$
    with $D = \operatorname{diag}(-I_N, +I_N)$ for real $\Gamma_m$ and real $\boldsymbol{\alpha}$,
    so $\operatorname{Pf}(B(-\boldsymbol{\alpha})) = \operatorname{Pf}(B(\boldsymbol{\alpha}))^*$
    and $G(B(-\boldsymbol{\alpha})) = -D G(B(\boldsymbol{\alpha}))^* D$.
    """
    Gamma_m = _to_majorana(Gamma, is_majorana=is_majorana)
    N = Gamma_m.shape[-1] // 2
    B_p, s_p, perm_sign = _twist_kernel(Gamma_m, alpha)
    pf_p, G_p = _fast_pf_and_adjugate(B_p)
    D = jnp.concatenate([-jnp.ones(N, dtype=Gamma_m.dtype), jnp.ones(N, dtype=Gamma_m.dtype)])
    pf_m = jnp.conj(pf_p)
    G_m = -(D[:, None] * jnp.conj(G_p) * D[None, :])
    s_m = D * jnp.conj(s_p)

    I_m_iG = jnp.eye(2 * N, dtype=B_p.dtype) - 1j * jnp.asarray(Gamma_m, dtype=B_p.dtype)
    L1 = jnp.asarray(rows_left, dtype=B_p.dtype)
    L2 = jnp.asarray(rows_right, dtype=B_p.dtype)
    single = L1.ndim == 1 and L2.ndim == 1
    if L1.ndim == 1:
        L1 = L1[None, :]
    if L2.ndim == 1:
        L2 = L2[None, :]

    M1 = I_m_iG @ L1.T
    M2 = I_m_iG @ L2.T
    W12 = L1 @ M2

    P1_p = M1 * s_p[:, None]
    P2_p = M2 * s_p[:, None]
    out_p = perm_sign * (W12 * pf_p + P1_p.T @ G_p @ P2_p)

    P1_m = M1 * s_m[:, None]
    P2_m = M2 * s_m[:, None]
    out_m = perm_sign * (W12 * pf_m + P1_m.T @ G_m @ P2_m)

    p_p = perm_sign * pf_p
    p_m = perm_sign * pf_m
    if single:
        return p_p, out_p[0, 0], p_m, out_m[0, 0]
    return p_p, out_p, p_m, out_m


def fermion_parity_expect(
    Gamma: Array,
    subset: Array | tuple[int, ...] | list[int] | None = None,
    rows_majorana: Array | None = None,
    *,
    is_majorana: bool = True,
) -> Array:
    r"""Exact real-Householder fast path for fermion parity $\exp(i\pi \sum_{j \in S} n_j)$.

    Since $\exp(i\pi n_j) = 1 - 2 n_j = -i a_{1j} a_{2j}$, the parity expectation on subset
    $S$ (with $s = |S|$) reduces directly to the real skew Pfaffian
    $(-1)^{s(s+1)/2} \operatorname{Pf}(\Gamma_{m, SS})$ when there are no extra insertions
    (using LAPACK real Householder on CPU).
    """
    Gamma_m = _to_majorana(Gamma, is_majorana=is_majorana)
    N = Gamma_m.shape[-1] // 2
    if subset is None:
        subset = tuple(range(N))
    idx_m = jnp.asarray(subset, dtype=jnp.int32)
    if rows_majorana is None or rows_majorana.shape[-2] == 0:
        s = idx_m.shape[0]
        idx_2 = jnp.concatenate([idx_m, idx_m + N])
        Gm_s = jnp.asarray(Gamma_m)[idx_2][:, idx_2]
        # Check sign: exp(i pi n_j) = -i a_{1j} a_{2j}. In blocked order A_S = (a_{1,S}, a_{2,S}),
        # ordering a_{1,0} a_{2,0} ... a_{1,s-1} a_{2,s-1} vs a_{1,0}...a_{1,s-1} a_{2,0}...a_{2,s-1}
        # costs s(s-1)/2 swaps, and each contraction <a_p a_q> = -i Gamma_m[p, q] contributes (-i)^s,
        # which combined with (-i)^s from the operator gives (-1)^s * (-1)^{s(s-1)/2}!
        # Wait: verify at vacuum (n_j = 0 => exp(i pi n_j) = +1):
        # Vacuum has <a1 a2> = +i => Gamma_m = [[0, -I], [I, 0]].
        # Pf([[0, -I], [I, 0]]) = (-1)^{s(s-1)/2} * (-1)^s!
        # Multiply by (-1)^{s(s-1)/2} * (-1)^s => +1!
        sign = -1.0 if ((s * (s + 1)) // 2) % 2 else 1.0
        return sign * pf(Gm_s)

    alpha = jnp.zeros(N, dtype=jnp.result_type(Gamma_m, 0.0)).at[idx_m].set(jnp.pi)
    return fermion_twisted_expect(Gamma_m, alpha, rows_majorana, is_majorana=True)
