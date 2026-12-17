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

from .bosons import _blocked_indices
from .fermions import majorana_covariance
from .pfaffian import (
    _batched_parts_congruence,
    _fermix_det,
    _is_well_cond,
    _pf_inv_from_precomp,
    pf,
    pf_and_adjugate,
)


def _block_pf_and_adjugate(A: Array) -> tuple[Array, Array]:
    r"""Exact $(\operatorname{Pf}(A), G(A))$ for block-off-diagonal $A$: $m\times m$ `fermix.det` fast path with congruence fallback."""
    m = A.shape[-1] // 2
    K = A[:m, m:]
    det_K, K_inv = jax.lax.stop_gradient(_fermix_det(K, return_inv=True))
    ok = jax.lax.stop_gradient(_is_well_cond(K, det_K, K_inv))

    def _fast(args):
        a, dk, ki = args
        perm_sign = jnp.asarray(-1.0 if ((m * (m - 1)) // 2) % 2 else 1.0, dtype=a.real.dtype)
        val0 = jnp.where(ok, (perm_sign * dk).astype(a.dtype), jnp.zeros((), dtype=a.dtype))
        ki_s = jnp.where(ok, ki, jnp.zeros_like(ki))
        z = jnp.zeros((m, m), dtype=a.dtype)
        A_inv0 = jnp.block([[z, -ki_s.T], [ki_s, z]])
        val, A_inv = _pf_inv_from_precomp(a, val0, A_inv0)
        return val, val * A_inv

    return jax.lax.cond(
        ok, _fast, lambda args: _batched_parts_congruence(args[0]), (A, det_K, K_inv)
    )


def _is_block_offdiag(A: Array) -> Array:
    m = A.shape[-1] // 2
    diag_max = jnp.maximum(jnp.max(jnp.abs(A[:m, :m])), jnp.max(jnp.abs(A[m:, m:])))
    off_scale = jnp.maximum(jnp.asarray(1.0, dtype=diag_max.dtype), jnp.max(jnp.abs(A[:m, m:])))
    return diag_max <= 1.0e-14 * off_scale


def _fast_pf_and_adjugate(A: Array) -> tuple[Array, Array]:
    r"""Exact $(\operatorname{Pf}(A), G(A))$ using $m \times m$ `fermix.det` if block-off-diagonal, else `pf_and_adjugate`."""
    n = A.shape[-1]
    if n == 0 or n % 2 != 0:
        return pf_and_adjugate(A)
    upper = jnp.triu(A, 1)
    A_skew = upper - upper.mT
    is_blk = jax.lax.stop_gradient(_is_block_offdiag(A_skew))
    return jax.lax.cond(is_blk, _block_pf_and_adjugate, pf_and_adjugate, A_skew)


def majorana_row_c(N: int, j: int, *, dagger: bool = False, dtype=jnp.complex128) -> Array:
    r"""Majorana linear form $\ell$ such that $\ell^{\mathsf{T}} A = c_j$ (`dagger=False`) or $c_j^\dagger$ (`dagger=True`).

    In gaussianx Majorana convention $a_1 = c + c^\dagger$, $a_2 = i(c^\dagger - c)$,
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
    idx_m = jnp.asarray(active, dtype=jnp.int32)
    idx_2 = _blocked_indices(Gamma_m.shape[-1] // 2, idx_m)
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
        idx_2 = _blocked_indices(Gamma_m.shape[-1] // 2, active)
        Gamma_m, alpha, rows_left = _slice_fermion_majorana(Gamma_m, alpha, rows_left, active)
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
        # Blocked Majorana ordering A_S = (a_{1,S}, a_{2,S}) incurs (-1)^{s(s-1)/2} swaps and
        # (-i)^s (-i)^s = (-1)^s from exp(i pi n_j) = -i a_{1j} a_{2j} and <a_p a_q> = -i Gamma_m[p, q],
        # giving overall sign (-1)^{s(s+1)/2} (equals +1 at vacuum where Gamma_m = [[0, -I], [I, 0]]).
        sign = -1.0 if ((s * (s + 1)) // 2) % 2 else 1.0
        return sign * pf(Gm_s)

    alpha = jnp.zeros(N, dtype=jnp.result_type(Gamma_m, 0.0)).at[idx_m].set(jnp.pi)
    return fermion_twisted_expect(Gamma_m, alpha, rows_majorana, is_majorana=True)
