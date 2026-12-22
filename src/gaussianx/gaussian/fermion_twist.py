r"""Root-free, division-free fermionic number-twist and parity kernels.

Computes exact ordered twisted expectations

$$
\mathrm{Tr}\!\left(\rho_G \exp\!\left(i \sum_j \alpha_j n_j\right) L_1 \cdots L_k\right)
$$

for pure and thermal paired fermionic Gaussian states via the asymmetric bordered
Pfaffian (`2012.12162` / `1707.05902`), backed by `pfaffian.pf` and
`pfaffian.pf_and_adjugate` (division-free, $O(n^2)$-memory reverse AD, certified
through 3rd derivatives even at exact zero overlap $\mathrm{Pf}(B) = 0$).
"""

import jax
import jax.numpy as jnp
from jax import Array

from .bosons import blocked_indices
from .fermions import majorana_covariance
from .pfaffian import (
    _batched_parts_congruence,
    _fermix_det,
    _fermix_pf,
    _is_well_cond,
    _pf_inv_from_precomp,
    det_and_adjugate,
    pf,
    pf_and_adjugate,
    pf_small,
)


def _block_pf_and_adjugate(A: Array) -> tuple[Array, Array]:
    r"""Exact $(\mathrm{Pf}(A), G(A))$ for block-off-diagonal $A$: $m\times m$ `fermix.det` fast path with congruence fallback."""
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
    r"""Exact $(\mathrm{Pf}(A), G(A))$ using $m \times m$ `fermix.det` if block-off-diagonal, else `pf_and_adjugate`."""
    n = A.shape[-1]
    if n == 0 or n % 2 != 0 or A.ndim != 2:
        return pf_and_adjugate(A)
    upper = jnp.triu(A, 1)
    A_skew = upper - upper.mT
    is_blk = jax.lax.stop_gradient(_is_block_offdiag(A_skew))
    return jax.lax.cond(is_blk, _block_pf_and_adjugate, pf_and_adjugate, A_skew)


def _block_pf(A: Array) -> Array:
    r"""Exact $\mathrm{Pf}(A) = (-1)^{m(m-1)/2} \det(A_{01})$ for block-off-diagonal skew $A$."""
    m = A.shape[-1] // 2
    perm_sign = jnp.asarray(-1.0 if ((m * (m - 1)) // 2) % 2 else 1.0, dtype=A.real.dtype)
    return (perm_sign * _fermix_det(A[:m, m:])).astype(A.dtype)


@jax.custom_jvp
def _fast_pf_2d(A_skew: Array) -> Array:
    is_blk = jax.lax.stop_gradient(_is_block_offdiag(A_skew))
    return jax.lax.cond(
        is_blk,
        _block_pf,
        lambda a: _fermix_pf(a, skew_symmetrize=False),
        A_skew,
    )


@_fast_pf_2d.defjvp
def _fast_pf_2d_jvp(primals, tangents):
    (A_skew,), (dA,) = primals, tangents
    val, G = _fast_pf_and_adjugate(A_skew)
    return val, 0.5 * jnp.sum(G.mT * dA, axis=(-2, -1))


def _fast_pf(A: Array) -> Array:
    r"""Exact $\mathrm{Pf}(A)$ using $m \times m$ `fermix.det` when block-off-diagonal, certified through 3rd derivatives."""
    n = A.shape[-1]
    if n == 0 or n % 2 != 0 or A.ndim != 2:
        return pf(A)
    upper = jnp.triu(A, 1)
    return _fast_pf_2d(upper - upper.mT)


def _block_twist_det(Gamma_m: Array, alpha: Array) -> Array:
    r"""Direct $N \times N$ `fermix.det` for block-off-diagonal $\Gamma_m$, avoiding $2N \times 2N$ complex allocation."""
    N = Gamma_m.shape[-1] // 2
    cdtype = jnp.result_type(Gamma_m, alpha, 1j)
    exp_ia = jnp.exp(1j * jnp.asarray(alpha, dtype=cdtype))
    u = 0.5 * (1.0 + exp_ia)
    v = 0.5 * (1.0 - exp_ia)
    M = jnp.asarray(Gamma_m[:N, N:], dtype=cdtype)
    # B[:N, N:] = diag(u) - v[:, None] * M; perm_sign * blk_sign == +1 identically!
    K = (-v[:, None] * M).at[jnp.arange(N), jnp.arange(N)].add(u)
    return _fermix_det(K)


@jax.custom_jvp
def _fast_twist_expect_0(Gamma_m: Array, alpha: Array) -> Array:
    is_blk = jax.lax.stop_gradient(_is_block_offdiag(Gamma_m))

    def _general(args):
        gm, a = args
        B, _, perm_sign = twist_matrix(gm, a)
        upper = jnp.triu(B, 1)
        return perm_sign * _fermix_pf(upper - upper.mT, skew_symmetrize=False)

    return jax.lax.cond(
        is_blk,
        lambda args: _block_twist_det(args[0], args[1]),
        _general,
        (Gamma_m, alpha),
    )


@_fast_twist_expect_0.defjvp
def _fast_twist_expect_0_jvp(primals, tangents):
    Gamma_m, alpha = primals
    dGamma_m, dalpha = tangents
    (B, _, perm_sign), (dB, _, _) = jax.jvp(
        twist_matrix, (Gamma_m, alpha), (dGamma_m, dalpha)
    )
    upper_B = jnp.triu(B, 1)
    B_skew = upper_B - upper_B.mT
    upper_dB = jnp.triu(dB, 1)
    dB_skew = upper_dB - upper_dB.mT
    val, G = _fast_pf_and_adjugate(B_skew)
    return perm_sign * val, perm_sign * 0.5 * jnp.sum(G.mT * dB_skew, axis=(-2, -1))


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


def nambu_majorana_rows(
    n_modes: int,
    dtype: jnp.dtype = jnp.complex128,
    *,
    doubled: bool = False,
) -> tuple[Array, Array]:
    r"""Return Majorana-to-Nambu row matrices `(rows_c, rows_cd)`.

    When `doubled=False` (default), returns `(rows_c, rows_cd)` of shape `(n_modes, 2*n_modes)`
    satisfying $\mathrm{rows}_c\, A = c$ and $\mathrm{rows}_{c^\dagger}\, A = c^\dagger$
    (likewise $\mathrm{rows}_c\, R = b$ and $\mathrm{rows}_{c^\dagger}\, R = b^\dagger$ for
    bosonic quadratures). When `doubled=True`, returns the full `(2*n_modes, 2*n_modes)`
    Nambu pair `(rows_C, rows_Cdag)` mapping $A \mapsto (c, c^\dagger)^{\mathsf{T}}$ and
    $A \mapsto (c^\dagger, c)^{\mathsf{T}}$.
    """
    eye = jnp.eye(n_modes, dtype=dtype)
    rows_c = jnp.concatenate((0.5 * eye, 0.5j * eye), axis=-1)
    rows_cd = jnp.concatenate((0.5 * eye, -0.5j * eye), axis=-1)
    if doubled:
        rows_C = jnp.concatenate((rows_c, rows_cd), axis=0)
        rows_Cdag = jnp.concatenate((rows_cd, rows_c), axis=0)
        return rows_C, rows_Cdag
    return rows_c, rows_cd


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
    idx_2 = blocked_indices(Gamma_m.shape[-1] // 2, idx_m)
    Gm_s = Gamma_m[..., idx_2, :][..., :, idx_2]
    alpha_s = alpha[..., idx_m]
    rows_s = None if rows is None else rows[..., idx_2]
    return Gm_s, alpha_s, rows_s


def twist_matrix(Gamma_m: Array, alpha: Array) -> tuple[Array, Array, float]:
    r"""Skew matrix whose Pfaffian is the twisted expectation $\langle e^{i \boldsymbol{\alpha} \cdot \mathbf{n}} \rangle$.

    Parameters
    ----------
    Gamma_m : Array
        Real antisymmetric $2N \times 2N$ Majorana covariance of a Gaussian state.
    alpha : Array
        Twist angles $\alpha_j$, shape `(N,)`.

    Returns
    -------
    tuple[Array, Array, float]
        `(B, s_vec, perm_sign)` with $\langle e^{i \boldsymbol{\alpha} \cdot \mathbf{n}} \rangle
        = \mathrm{perm\_sign} \cdot \mathrm{Pf}(B)$. `s_vec` is the Majorana row scaling used to
        border $B$ with operator insertions, as in `fermion_twisted_expect`.
    """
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
    r"""Return $\mathrm{Tr}\!\big(\rho_G \exp(i \sum_j \alpha_j n_j)\, L_1 \cdots L_k\big)$ via exact bordered Pfaffian.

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
    if rows_majorana is None or rows_majorana.shape[-2] == 0:
        if Gamma_m.ndim == 2 and N > 0:
            return _fast_twist_expect_0(Gamma_m, alpha)
        B, _, perm_sign = twist_matrix(Gamma_m, alpha)
        return perm_sign * _fast_pf(B)

    B, s_vec, perm_sign = twist_matrix(Gamma_m, alpha)

    L = jnp.asarray(rows_majorana, dtype=B.dtype)
    k = L.shape[-2]
    if k % 2 == 1:
        return jnp.zeros((), dtype=B.dtype)

    I_m_iG = jnp.eye(2 * N, dtype=B.dtype) - 1j * jnp.asarray(Gamma_m, dtype=B.dtype)
    P = s_vec[:, None] * (I_m_iG @ L.T)
    W_full = L @ I_m_iG @ L.T
    W_u = jnp.triu(W_full, 1)
    W = W_u - W_u.T
    if k == 2 and B.ndim == 2:
        pf_B, G_B = _fast_pf_and_adjugate(B)
        return perm_sign * (W[0, 1] * pf_B + P[:, 0] @ (G_B @ P[:, 1]))
    if k >= 4 and B.ndim == 2:
        upper = jnp.triu(B, 1)
        B_skew = upper - upper.mT
        is_blk = jax.lax.stop_gradient(_is_block_offdiag(B_skew))
        m = B_skew.shape[-1] // 2
        K = B_skew[:m, m:]
        det_K, K_inv = jax.lax.stop_gradient(_fermix_det(K, return_inv=True))
        ok = is_blk & jax.lax.stop_gradient(_is_well_cond(K, det_K, K_inv))

        def _schur(args):
            b_s, p_m, w_m, dk, ki = args
            blk_sign = jnp.asarray(-1.0 if ((m * (m - 1)) // 2) % 2 else 1.0, dtype=b_s.real.dtype)
            val0 = jnp.where(ok, (blk_sign * dk).astype(b_s.dtype), jnp.zeros((), dtype=b_s.dtype))
            ki_s = jnp.where(ok, ki, jnp.zeros_like(ki))
            z = jnp.zeros((m, m), dtype=b_s.dtype)
            B_inv0 = jnp.block([[z, -ki_s.T], [ki_s, z]])
            pf_b, B_inv = _pf_inv_from_precomp(b_s, val0, B_inv0)
            return perm_sign * pf_b * pf(w_m + p_m.T @ B_inv @ p_m)

        def _full_border(args):
            b_s, p_m, w_m, _, _ = args
            M_border = jnp.block([[b_s, p_m], [-p_m.T, w_m]])
            return perm_sign * pf(M_border)

        return jax.lax.cond(ok, _schur, _full_border, (B_skew, P, W, det_K, K_inv))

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
    return_expect: bool = False,
) -> Array | tuple[Array, Array]:
    r"""Batched division-free 2-point table $\mathrm{Tr}\!\big(\rho_G \exp(i \boldsymbol{\alpha} \cdot \mathbf{n})\, L_a R_b\big)$ in one $O(N^3)$ pass.

    Uses `pfaffian.pf_and_adjugate` (division-free even when $\mathrm{Pf}(B) = 0$ with
    $\mathrm{corank}\, \le 2$, and certified through 2nd derivatives).
    `rows_left` has shape `(..., m1, 2*N)` or `(2*N,)`;
    `rows_right` has shape `(..., m2, 2*N)` or `(2*N,)`.
    When `return_expect=True`, returns `(p_val, out)` from the same single Pfaffian pass.
    """
    Gamma_m = _to_majorana(Gamma, is_majorana=is_majorana)
    if active is not None:
        idx_2 = blocked_indices(Gamma_m.shape[-1] // 2, active)
        Gamma_m, alpha, rows_left = _slice_fermion_majorana(Gamma_m, alpha, rows_left, active)
        rows_right = rows_right[..., idx_2]

    N = Gamma_m.shape[-1] // 2
    B, s_vec, perm_sign = twist_matrix(Gamma_m, alpha)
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
    res = out[0, 0] if single else out
    if return_expect:
        return perm_sign * pf_B, res
    return res


def fermion_parity_2pt(
    Gamma: Array,
    subset: Array | tuple[int, ...] | list[int],
    rows_left: Array,
    rows_right: Array,
    *,
    is_majorana: bool = True,
    return_adjugate: bool = False,
) -> tuple[Array, Array] | tuple[Array, Array, Array, float]:
    r"""Exact reduced $2|S| \times 2|S|$ real-skew $(\langle P_S \rangle_G, \langle P_S L_a R_b \rangle_G)$ for $P_S = \exp(i\pi \sum_{j \in S} n_j)$.

    Reduces the core Pfaffian and adjugate from $4N \times 4N$ complex to $2|S| \times 2|S|$ real
    (and further to $|S| \times |S|$ real LU — with division-free SVD fallback at singular
    overlaps — whenever $\Gamma_{m, SS}$ is block-off-diagonal), exact and smooth through
    singular $\langle P_S \rangle_G = 0$ for pure and thermal states.

    When `return_adjugate=True`, returns `(p_val, out, G_S, sign_S)` exposing the reduced
    real Pfaffian adjugate `G_S` and permutation sign `sign_S` for zero-extra-Pfaffian reuse.
    """
    Gamma_m = _to_majorana(Gamma, is_majorana=is_majorana)
    N = Gamma_m.shape[-1] // 2
    idx_m = jnp.asarray(subset, dtype=jnp.int32)
    s = idx_m.shape[0]
    idx_2 = blocked_indices(N, idx_m)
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
    res = out[0, 0] if single else out
    if return_adjugate:
        return p_val, res, G_S, sign_S
    return p_val, res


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
    with $D = \mathrm{diag}(-I_N, +I_N)$ for real $\Gamma_m$ and real $\boldsymbol{\alpha}$,
    so $\mathrm{Pf}(B(-\boldsymbol{\alpha})) = \mathrm{Pf}(B(\boldsymbol{\alpha}))^*$
    and $G(B(-\boldsymbol{\alpha})) = -D G(B(\boldsymbol{\alpha}))^* D$.
    """
    Gamma_m = _to_majorana(Gamma, is_majorana=is_majorana)
    N = Gamma_m.shape[-1] // 2
    B_p, s_p, perm_sign = twist_matrix(Gamma_m, alpha)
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
    $(-1)^{s(s+1)/2} \mathrm{Pf}(\Gamma_{m, SS})$ when there are no extra insertions
    (using LAPACK real Householder on CPU).
    """
    Gamma_m = _to_majorana(Gamma, is_majorana=is_majorana)
    N = Gamma_m.shape[-1] // 2
    if subset is None:
        subset = tuple(range(N))
    idx_m = jnp.asarray(subset, dtype=jnp.int32)
    if rows_majorana is None or rows_majorana.shape[-2] == 0:
        s = idx_m.shape[0]
        idx_2 = blocked_indices(N, idx_m)
        Gm_s = jnp.asarray(Gamma_m)[idx_2][:, idx_2]
        # Blocked Majorana ordering A_S = (a_{1,S}, a_{2,S}) incurs (-1)^{s(s-1)/2} swaps and
        # (-i)^s (-i)^s = (-1)^s from exp(i pi n_j) = -i a_{1j} a_{2j} and <a_p a_q> = -i Gamma_m[p, q],
        # giving overall sign (-1)^{s(s+1)/2} (equals +1 at vacuum where Gamma_m = [[0, -I], [I, 0]]).
        sign = -1.0 if ((s * (s + 1)) // 2) % 2 else 1.0
        return sign * _fast_pf(Gm_s)

    alpha = jnp.zeros(N, dtype=jnp.result_type(Gamma_m, 0.0)).at[idx_m].set(jnp.pi)
    return fermion_twisted_expect(Gamma_m, alpha, rows_majorana, is_majorana=True)


def slater_spin_parity_2pt(
    rho_dn: Array,
    rho_up: Array,
    rho_ud: Array,
    *,
    basis: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Division-free $M \times M$ spin-$\uparrow$ parity expectation and 2-point blocks `(p_val, G_dd, G_uu, G_ud, G_du)`.

    For a normal spinful Slater determinant (or normal Gaussian state) with
    1-RDM blocks $\rho_{\downarrow\downarrow} = \langle c_\downarrow^\dagger c_\downarrow \rangle$,
    $\rho_{\uparrow\uparrow} = \langle c_\uparrow^\dagger c_\uparrow \rangle$,
    $\rho_{\uparrow\downarrow} = \langle c_\uparrow^\dagger c_\downarrow \rangle$
    (and $\rho_{\downarrow\uparrow} = \rho_{\uparrow\downarrow}^\dagger$), evaluates
    $p = \langle P_\uparrow \rangle = \langle \exp(i\pi\sum_k n_{k\uparrow}) \rangle$
    and $G_{\alpha\beta} = \langle P_\uparrow c_\alpha^\dagger c_\beta \rangle$ in one
    $M \times M$ `pfaffian.det_and_adjugate(2 * rho_up - I)` pass.

    When `basis` $V$ of shape `(..., M, r)` is given, evaluates the projected
    blocks $V^\dagger G_{\alpha\beta} V$ directly in $O(M^2 r)$ without forming
    the full $M \times M$ output blocks. Supports arbitrary leading batch axes.
    """
    rho_dn_a = jnp.asarray(rho_dn)
    rho_up_a = jnp.asarray(rho_up)
    rho_ud_a = jnp.asarray(rho_ud)
    M = rho_up_a.shape[-1]
    sign_M = -1.0 if (M % 2 == 1) else 1.0
    eye_M = jnp.eye(M, dtype=rho_up_a.dtype)
    det_K, adj_K = det_and_adjugate(2.0 * rho_up_a - eye_M)
    p_val = sign_M * det_K
    s_adj = sign_M * adj_K

    if basis is None:
        rho_du_a = rho_ud_a.conj().mT
        A_ud = s_adj @ rho_ud_a
        G_dd = p_val[..., None, None] * rho_dn_a - 2.0 * (rho_du_a @ A_ud)
        G_uu = s_adj @ rho_up_a
        G_ud = A_ud
        G_du = -(rho_du_a @ s_adj)
        return p_val, G_dd, G_uu, G_ud, G_du

    dtype = jnp.result_type(rho_dn_a, rho_up_a, rho_ud_a, basis)
    V = jnp.asarray(basis, dtype=dtype)
    V_dag = V.conj().mT
    R_ud = rho_ud_a.astype(dtype) @ V
    A_ud = s_adj.astype(dtype) @ R_ud
    G_dd = p_val[..., None, None] * (V_dag @ (rho_dn_a.astype(dtype) @ V)) - 2.0 * (
        R_ud.conj().mT @ A_ud
    )
    G_uu = V_dag @ (s_adj.astype(dtype) @ (rho_up_a.astype(dtype) @ V))
    G_ud = V_dag @ A_ud
    G_du = -(R_ud.conj().mT @ (s_adj.astype(dtype) @ V))
    return p_val, G_dd, G_uu, G_ud, G_du


@jax.jit
def twisted_pair_products(
    Gamma_m: Array, alpha: Array, P: Array, W: Array, *,
    select: Array | None = None, keep: Array | None = None, shift: Array | None = None,
) -> Array:
    r"""Twisted expectations of many products of operator pairs from one Pfaffian per twist.

    Let $L_a$ be linear forms in Majorana operators, which may act outside the modes of
    `Gamma_m`. For each twist $\alpha$ and each choice of $K$ pairs of these forms evaluate

    $$
    \Big\langle e^{i\alpha\cdot n}\prod_{k=1}^{K}(w_k\,L_{2k-1}L_{2k}+s_k)\Big\rangle .
    $$

    With $w_k=0$, $s_k=1$ a pair is omitted. With $w_k=s_k=1$ and forms $(i a_{1},a_{2})$
    the factor is $2n$. The Schur complement of the twisted matrix is shared by all
    products. If any $|\langle e^{i\alpha\cdot n}\rangle|<10^{-8}$ use bordered Pfaffians,
    which need no division.

    Parameters
    ----------
    Gamma_m : Array
        Real Majorana covariance, shape `(2N, 2N)`.
    alpha : Array
        Twist angles, shape `(T, N)`.
    P : Array
        Contractions $\langle A_p L_a\rangle$ in the untwisted state, shape `(T, X, 2N, R)`.
    W : Array
        Contractions $\langle L_a L_b\rangle$ in this operator order, shape `(T, X, R, R)`.
    select : Array | None
        Ordered indices of the $2K$ forms in each product, shape `(M, 2K)`. By default all in order.
    keep, shift : Array | None
        Factors $w$ and $s$: scalars or arrays of shape `(1, K)` or `(M, K)`. The defaults are
        one and $1-w$.

    Returns
    -------
    Array
        Shape `(T, X, M)`.
    """
    P, W = jnp.asarray(P), jnp.asarray(W)
    R = P.shape[-1]
    select = jnp.arange(R)[None] if select is None else jnp.asarray(select)
    K = select.shape[-1] // 2
    if select.shape[-1] % 2:
        raise ValueError("Operators must come in pairs.")
    keep = jnp.ones((1, K)) if keep is None else jnp.asarray(keep, dtype=Gamma_m.dtype)
    shift = 1.0 - keep if shift is None else jnp.asarray(shift, dtype=Gamma_m.dtype)
    M = jnp.broadcast_shapes(select.shape[:1], keep.shape[:1], shift.shape[:1])[0]
    select = jnp.broadcast_to(select, (M, 2 * K))
    w = jnp.repeat(jnp.broadcast_to(keep, (M, K)), 2, axis=-1)
    units = jnp.zeros((M, 2 * K, 2 * K), dtype=w.dtype)
    units = units.at[:, 2 * jnp.arange(K), 2 * jnp.arange(K) + 1].set(jnp.broadcast_to(shift, (M, K)))

    def prepare(a):
        B, scale, sign = twist_matrix(Gamma_m, a)
        B = jnp.triu(B, 1)
        B = B - B.T
        return (B, scale, *pf_and_adjugate(B), jnp.asarray(sign))

    B, scale, weight, adjugate, sign = jax.vmap(prepare)(alpha)
    regular = jax.lax.stop_gradient(jnp.abs(weight) > 1e-8)
    Q = scale[:, None, :, None] * P

    def product(S):
        S = S[..., select[:, :, None], select[:, None, :]] * (w[:, :, None] * w[:, None, :]) + units
        S = jnp.triu(S, 1)
        return S - S.mT

    def schur(_):
        inverse = jnp.where(regular, 1.0 / jnp.where(regular, weight, 1.0), 0.0)
        S = product(W + inverse[:, None, None, None] * (Q.mT @ (adjugate[:, None] @ Q)))
        return (sign * weight)[:, None, None] * (pf_small(S) if 2 * K <= 8 else pf(S))

    def bordered(_):
        side = jnp.moveaxis(Q[..., select] * w, -2, -3)
        corner = product(W)
        body = jnp.broadcast_to(B[:, None, None], (*side.shape[:-2], *B.shape[-2:]))
        top = jnp.concatenate([body, side], axis=-1)
        return sign[:, None, None] * pf(
            jnp.concatenate([top, jnp.concatenate([-side.mT, corner], axis=-1)], axis=-2)
        )

    return jax.lax.cond(jnp.all(regular), schur, bordered, None)
