r"""Pfaffians and adjugates with exact division-free derivatives through order 3.

For well-conditioned skew matrices of order $n > 64$, primal Pfaffians use a
blocked Parlett–Reid / $2\times 2$ skew-Gaussian elimination (Wimmer, ACM TOMS
2012, Algorithm 923) with 1-column partial pivoting, lazy row/column
permutations, and Level-3 BLAS GEMM trailing updates, while adjugates pair that
exact scalar Pfaffian with `lu_factor`/`lu_solve` and a closed-form recursive
Jacobi `@jax.custom_jvp` ($O(n^2)$ reverse-AD storage, exact to all derivative
orders).

For $n \le 64$ or whenever the LU conditioning guard detects a singular or
near-singular matrix, execution routes cleanly via `jax.lax.cond` to a pivoted
$2\times 2$ skew congruence $L A L^{\mathsf{T}} = \bigoplus_j t_j \sigma_2$
($\det L = \pm 1$), which reduces any real or complex skew matrix — of any rank,
including exact zero pivots — to decoupled $2\times 2$ blocks. Holding
$(t, L, s)$ frozen outside the linearized `custom_jvp` body gives exact,
division-free Taylor differentials of $\operatorname{Pf}(A)$ through degree 3
(and of the adjugate $G(A) = \operatorname{Pf}(A) A^{-1}$ through degree 2)
using pure prefix/suffix products, with $O(n^3)$ work and strict $O(n^2)$
reverse-AD storage (no scan tape).
"""

import jax
import jax.numpy as jnp
from jax import Array, lax

_FAST_LU_MIN_N = 64
_PF_BLOCK_SIZE = 32


def _reflect(A: Array) -> tuple[Array, Array, Array]:
    """Tridiagonal Householder reduction for a real skew matrix on CPU."""
    H, taus = lax.linalg.hessenberg(A)
    Q = lax.linalg.householder_product(H[1:, :-1], taus)
    M = jnp.eye(A.shape[-1], dtype=A.dtype).at[1:, 1:].set(Q.T)
    return jnp.diagonal(H, 1), M, jnp.prod(jnp.where(taus == 0, 1, -1)).astype(A.dtype)


def _tridiagonal_adjugate(t: Array) -> Array:
    r"""Return $\operatorname{Pf}(T)\, T^{-1}$ for skew tridiagonal $T$ with superdiagonal `t`, division-free."""
    n = t.size + 1
    k = jnp.arange(n - 1)
    one = jnp.ones(1, t.dtype)
    even = jnp.where(k % 2 == 0, t, 1)
    odd = jnp.where(k % 2 == 1, t, 1)
    before = jnp.concatenate((one, jnp.cumprod(even)))
    after = jnp.concatenate((jnp.cumprod(even[::-1])[::-1][1:], one, one))
    a = jnp.arange(n)[:, None]
    between = jnp.cumprod(jnp.where(k > a, odd, 1), axis=1)
    between = jnp.concatenate((jnp.ones((n, 1), t.dtype), between), axis=1)
    b = a.T
    minors = jnp.where(
        (a % 2 == 0) & (b % 2 == 1) & (a < b), before[:, None] * between * after, 0
    )
    return minors.T - minors


def _parts_reflect_one(A: Array) -> tuple[Array, Array]:
    t, M, sign = _reflect(A)
    return sign * jnp.prod(t[::2]), sign * (M.T @ _tridiagonal_adjugate(t) @ M)


def _skew_block_diag_one(A: Array) -> tuple[Array, Array, Array]:
    r"""Pivoted $2\times 2$ congruence $L A L^{\mathsf{T}} = \bigoplus_j t_j \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}$ with $\det L = \mathrm{sign}$."""
    n = A.shape[-1]
    m = n // 2
    idx = jnp.arange(n)

    def step(carry, p):
        A_cur, L, sign = carry
        k = 2 * p
        mask = (idx[:, None] >= k) & (idx[None, :] > idx[:, None])
        mags = jnp.where(mask, jnp.abs(A_cur), -1.0)
        flat = jnp.argmax(mags)
        i, j = flat // n, flat % n
        has_piv = mags[i, j] > 0

        def eliminate(args):
            A_c, L_c, s_c = args
            sw1 = idx.at[k].set(i).at[i].set(k)
            A_c, L_c = A_c[sw1][:, sw1], L_c[sw1]
            s_c = jnp.where(i == k, s_c, -s_c)
            sw2 = idx.at[k + 1].set(j).at[j].set(k + 1)
            A_c, L_c = A_c[sw2][:, sw2], L_c[sw2]
            s_c = jnp.where(j == k + 1, s_c, -s_c)
            d = A_c[k, k + 1]
            safe_d = jnp.where(d == 0, 1.0, d)
            after = idx > k + 1
            u = jnp.where(after, -A_c[:, k + 1] / safe_d, 0.0)
            v = jnp.where(after, A_c[:, k] / safe_d, 0.0)
            rk, rk1, ck, ck1 = A_c[k], A_c[k + 1], A_c[:, k], A_c[:, k + 1]
            A_c = (
                A_c
                + jnp.outer(u, rk)
                + jnp.outer(v, rk1)
                + jnp.outer(ck, u)
                + jnp.outer(ck1, v)
                + d * (jnp.outer(u, v) - jnp.outer(v, u))
            )
            L_c = L_c + jnp.outer(u, L_c[k]) + jnp.outer(v, L_c[k + 1])
            return A_c, L_c, s_c

        A_cur, L, sign = lax.cond(has_piv, eliminate, lambda x: x, (A_cur, L, sign))
        return (A_cur, L, sign), A_cur[k, k + 1]

    start = (A, jnp.eye(n, dtype=A.dtype), jnp.ones((), A.real.dtype))
    (_, L, sign), t = lax.scan(step, start, jnp.arange(m))
    return t, L, sign


def _excl_prods_1_2(t: Array):
    r"""Division-free complementary products `c1[i]` and `c2[i, j]` (zero on diagonal)."""
    m = t.shape[0]
    one = jnp.ones(1, dtype=t.dtype)
    before = jnp.concatenate((one, jnp.cumprod(t)[:-1]))
    after = jnp.concatenate((jnp.cumprod(t[::-1])[::-1][1:], one))
    c1 = before * after
    idx = jnp.arange(m)

    def row_between(i):
        vals = jnp.where(idx > i, t, 1)
        cp = jnp.cumprod(vals)
        shifted = jnp.concatenate((one, cp[:-1]))
        return jnp.where(idx > i, shifted, 0)

    between_u = jax.vmap(row_between)(idx)
    c2_u = before[:, None] * between_u * after[None, :]
    c2 = c2_u + c2_u.T
    return c1, c2, before, between_u, after


def _diag_blocks(diag_val: Array, dtype) -> Array:
    r"""Embed $2\times 2$ diagonal blocks $\begin{pmatrix} 0 & -d_i \\ d_i & 0 \end{pmatrix}$ without scatter ops."""
    m = diag_val.shape[0]
    J2 = jnp.array([[0.0, -1.0], [1.0, 0.0]], dtype=dtype)
    return jnp.einsum("i,ij,ab->iajb", diag_val, jnp.eye(m, dtype=dtype), J2)


def _adj_from_congruence(t: Array, L: Array, s: Array) -> tuple[Array, Array]:
    c1, _, _, _, _ = _excl_prods_1_2(t)
    L_ev, L_od = L[0::2], L[1::2]
    G_A = s * ((L_od * c1[:, None]).T @ L_ev - (L_ev * c1[:, None]).T @ L_od)
    return s * jnp.prod(t), G_A


def _dG_T0(t: Array, F: Array) -> Array:
    r"""Exact division-free 1st differential $dG(T_0)[F]$ for $T_0 = \bigoplus_i t_i \sigma_2$."""
    m = t.shape[0]
    n = 2 * m
    _, c2, _, _, _ = _excl_prods_1_2(t)
    Fb = F.reshape(m, 2, m, 2)
    c2_ = c2[:, None, :, None]
    dG_off = c2_ * jnp.stack(
        [
            jnp.stack([Fb[:, 1, :, 1], -Fb[:, 1, :, 0]], axis=-1),
            jnp.stack([-Fb[:, 0, :, 1], Fb[:, 0, :, 0]], axis=-1),
        ],
        axis=1,
    )
    f_diag = jnp.diagonal(Fb[:, 0, :, 1])
    return (dG_off + _diag_blocks(c2 @ f_diag, t.dtype)).reshape(n, n)


def _d2G_T0(t: Array, F1: Array, F2: Array) -> Array:
    r"""Exact division-free 2nd differential $d^2 G(T_0)[F_1, F_2]$ (order-3 Pfaffian)."""
    m = t.shape[0]
    n = 2 * m
    _, _, before, between_u, after = _excl_prods_1_2(t)
    c3_u = (
        before[:, None, None]
        * between_u[:, :, None]
        * between_u[None, :, :]
        * after[None, None, :]
    )
    c3 = (
        c3_u
        + c3_u.transpose(0, 2, 1)
        + c3_u.transpose(1, 0, 2)
        + c3_u.transpose(1, 2, 0)
        + c3_u.transpose(2, 0, 1)
        + c3_u.transpose(2, 1, 0)
    )
    J2 = jnp.array([[0.0, 1.0], [-1.0, 0.0]], dtype=t.dtype)
    F1b, F2b = F1.reshape(m, 2, m, 2), F2.reshape(m, 2, m, 2)
    f1d, f2d = jnp.diagonal(F1b[:, 0, :, 1]), jnp.diagonal(F2b[:, 0, :, 1])
    B_jk = (
        jnp.outer(f1d, f2d)
        + jnp.outer(f2d, f1d)
        - (F1b[:, 0, :, 0] * F2b[:, 1, :, 1] + F2b[:, 0, :, 0] * F1b[:, 1, :, 1])
        + (F1b[:, 0, :, 1] * F2b[:, 1, :, 0] + F2b[:, 0, :, 1] * F1b[:, 1, :, 0])
    )
    diag_val = 0.5 * jnp.einsum("ijk,jk->i", c3, B_jk)
    c3_f2 = jnp.einsum("ijk,k->ij", c3, f2d)
    c3_f1 = jnp.einsum("ijk,k->ij", c3, f1d)
    term_a = F1b * c3_f2[:, None, :, None] + F2b * c3_f1[:, None, :, None]
    F1J = jnp.einsum("iakd,dc->iakc", F1b, J2)
    F2J = jnp.einsum("iakd,dc->iakc", F2b, J2)
    term_b = -(
        jnp.einsum("ijk,iakc,jbkc->iajb", c3, F1J, F2b)
        + jnp.einsum("ijk,iakc,jbkc->iajb", c3, F2J, F1b)
    )
    P = term_a + term_b
    d2G_off = jnp.stack(
        [
            jnp.stack([P[:, 1, :, 1], -P[:, 1, :, 0]], axis=-1),
            jnp.stack([-P[:, 0, :, 1], P[:, 0, :, 0]], axis=-1),
        ],
        axis=1,
    )
    return (d2G_off + _diag_blocks(diag_val, t.dtype)).reshape(n, n)


def _parts_block_one(A: Array) -> tuple[Array, Array]:
    t, L, s = _skew_block_diag_one(A)
    return _adj_from_congruence(t, L, s)


_SIG_1 = "(n,n)->(),(n,n)"
_SIG_2 = "(n,n),(n,n)->(),(n,n)"
_SIG_4 = "(n,n),(n,n),(n,n),(n,n)->(),(n,n),(),(n,n)"

_batched_reflect = jnp.vectorize(_parts_reflect_one, signature=_SIG_1)
_batched_block = jnp.vectorize(_parts_block_one, signature=_SIG_1)


def _d1_from_tls_one(
    _A: Array, t: Array, L: Array, s: Array, G: Array, dA: Array
) -> tuple[Array, Array]:
    F = L @ dA @ L.T
    dG = s * (L.T @ _dG_T0(t, F) @ L)
    return 0.5 * jnp.sum(G.mT * dA), dG


def _d1_jvp_one(A: Array, dA1: Array, dA2: Array, ddA1: Array):
    t, L, s = _skew_block_diag_one(A)
    F1, F2, Fd = L @ dA1 @ L.T, L @ dA2 @ L.T, L @ ddA1 @ L.T
    dG1 = s * (L.T @ _dG_T0(t, F1) @ L)
    dG2 = s * (L.T @ _dG_T0(t, F2) @ L)
    _, G = _adj_from_congruence(t, L, s)
    dval1 = 0.5 * jnp.sum(G.mT * dA1)
    ddval = 0.5 * jnp.sum(dG2.mT * dA1) + 0.5 * jnp.sum(G.mT * ddA1)
    ddG = s * (L.T @ (_d2G_T0(t, F1, F2) + _dG_T0(t, Fd)) @ L)
    return dval1, dG1, ddval, ddG


def _run_batched(fn, *args, ndim_base: tuple[int, ...]):
    """Apply `fn` across arbitrary leading batch axes (0-overhead fast path when unbatched)."""
    batch = args[0].shape[: args[0].ndim - ndim_base[0]]
    if not batch:
        return fn(*args)
    flat = [
        a.reshape((-1,) + a.shape[len(batch) :]) for a in args
    ]
    out = jax.vmap(fn)(*flat)
    return jax.tree.map(lambda x: x.reshape(batch + x.shape[1:]), out)


def _batched_factor_and_parts(A: Array):
    def _one(X):
        t, L, s = _skew_block_diag_one(X)
        val, G = _adj_from_congruence(t, L, s)
        return val, G, t, L, s

    return _run_batched(_one, A, ndim_base=(2,))


_batched_d1_jvp = jnp.vectorize(_d1_jvp_one, signature=_SIG_4)


def _primal_parts(A: Array) -> tuple[Array, Array]:
    if jnp.isrealobj(A):
        return lax.platform_dependent(
            A, cpu=_batched_reflect, default=_batched_block
        )
    return _batched_block(A)


@jax.custom_jvp
def _pf_adj_d1(
    A: Array, t: Array, L: Array, s: Array, G: Array, dA: Array
) -> tuple[Array, Array]:
    return _run_batched(
        _d1_from_tls_one, A, t, L, s, G, dA, ndim_base=(2, 1, 2, 0, 2, 2)
    )


@_pf_adj_d1.defjvp
def _pf_adj_d1_jvp(primals, tangents):
    A, _t, _L, _s, _G, dA1 = primals
    dA2, _, _, _, _, ddA1 = tangents
    dval1, dG1, ddval, ddG = _batched_d1_jvp(A, dA1, dA2, ddA1)
    return (dval1, dG1), (ddval, ddG)


@jax.custom_jvp
def _batched_parts_congruence(A: Array) -> tuple[Array, Array]:
    return _primal_parts(A)


@_batched_parts_congruence.defjvp
def _batched_parts_congruence_jvp(primals, tangents):
    (A,), (dA,) = primals, tangents
    val, G, t, L, s = _batched_factor_and_parts(A)
    return (val, G), _pf_adj_d1(A, t, L, s, G, dA)


def _pf_parlett_reid_blocked(A: Array, block_size: int = _PF_BLOCK_SIZE) -> Array:
    r"""Exact scalar $\operatorname{Pf}(A)$ for even skew $A$ via blocked Parlett–Reid / $2\times 2$ elimination.

    Implements Wimmer (ACM TOMS 2012, Algorithm 923) with 1-column partial pivoting
    ($|v_r| \le 1$), lazy permutation tracking (read-only $A$ inside each panel scan),
    Level-3 BLAS GEMM trailing updates, and log-domain overflow/underflow protection.
    """
    n = A.shape[-1]
    if n == 0:
        return jnp.ones((), dtype=A.dtype)
    if n % 2 != 0:
        return jnp.zeros((), dtype=A.dtype)
    bp_max = max(1, block_size // 2)
    rdtype = A.real.dtype
    one = jnp.ones((), dtype=A.dtype)
    zero = jnp.zeros((), dtype=A.dtype)
    neg_one_r = jnp.asarray(-1.0, dtype=rdtype)
    one_r = jnp.ones((), dtype=rdtype)

    A_cur = A
    sign = one_r
    t_parts: list[Array] = []
    rem = n
    while rem > 0:
        bp = min(bp_max, rem // 2)
        p_dim = 2 * bp
        idx = jnp.arange(rem)
        V0 = jnp.zeros((rem, bp), dtype=A.dtype)
        W0 = jnp.zeros((rem, bp), dtype=A.dtype)

        def step(carry, j, _Ac=A_cur, _idx=idx):
            perm, V, W, s = carry
            k = 2 * j
            r = k + 1
            a = _Ac[perm[k]][perm] + V @ W[k] - W @ V[k]
            mags = jnp.where(_idx > k, jnp.abs(a), neg_one_r)
            q = jnp.argmax(mags)
            has_piv = mags[q] > 0
            do_sw = has_piv & (q != r)
            q_eff = jnp.where(do_sw, q, r)
            s = jnp.where(do_sw, -s, s)
            pr, pq = perm[r], perm[q_eff]
            perm = perm.at[r].set(pq).at[q_eff].set(pr)
            vr, vq = V[r], V[q_eff]
            V = V.at[r].set(vq).at[q_eff].set(vr)
            wr, wq = W[r], W[q_eff]
            W = W.at[r].set(wq).at[q_eff].set(wr)
            ar, aq = a[r], a[q_eff]
            a = a.at[r].set(aq).at[q_eff].set(ar)

            b = _Ac[perm[r]][perm] + V @ W[r] - W @ V[r]
            d = a[r]
            safe_d = jnp.where(has_piv, d, one)
            after = (_idx > r) & has_piv
            v_col = jnp.where(after, a / safe_d, zero)
            w_col = jnp.where(after, b, zero)
            V = V.at[:, j].set(v_col)
            W = W.at[:, j].set(w_col)
            return (perm, V, W, s), d

        (perm, V, W, sign), t_panel = lax.scan(
            step, (idx, V0, W0, sign), jnp.arange(bp)
        )
        t_parts.append(t_panel)
        if rem > p_dim:
            p_tr = perm[p_dim:]
            V_tr = V[p_dim:, :]
            W_tr = W[p_dim:, :]
            U = W_tr @ V_tr.T
            A_cur = A_cur[p_tr][:, p_tr] + U - U.T
        rem -= p_dim

    t = jnp.concatenate(t_parts)
    abs_t = jnp.abs(t)
    has_zero = jnp.any(abs_t == 0)
    safe_abs = jnp.where(abs_t > 0, abs_t, one_r)
    phase = jnp.prod(t / safe_abs)
    val = (sign * phase * jnp.exp(jnp.sum(jnp.log(safe_abs)))).astype(A.dtype)
    return jnp.where(has_zero, zero, val)


def _lu_check_one(A: Array) -> tuple[Array, Array, Array]:
    r"""Factor `A` via LU and return `(lu, piv, lu_ok)` with conditioning and magnitude guards."""
    lu, piv = jax.scipy.linalg.lu_factor(A)
    diag_u = jnp.diag(lu)
    abs_u = jnp.abs(diag_u)
    max_u = jnp.max(abs_u)
    min_u = jnp.min(abs_u)
    one_r = jnp.ones((), dtype=abs_u.dtype)
    safe_abs = jnp.where(abs_u > 0, abs_u, one_r)
    abs_pf = jnp.exp(0.5 * jnp.sum(jnp.log(safe_abs)))
    min_pf = 1.0e-250 if abs_u.dtype == jnp.float64 else 1.0e-30
    lu_ok = (
        (max_u > 0)
        & (min_u > 1.0e-5 * max_u)
        & jnp.all(jnp.isfinite(diag_u))
        & jnp.isfinite(abs_pf)
        & (abs_pf > min_pf)
    )
    return lu, piv, lu_ok


@jax.custom_jvp
def _lu_pf_and_inv_one(A: Array, lu: Array, piv: Array) -> tuple[Array, Array]:
    r"""Return $(\operatorname{Pf}(A), A^{-1})$ from prefactored LU with recursive Jacobi AD."""
    n = A.shape[-1]
    val = _pf_parlett_reid_blocked(A)
    A_inv = jax.scipy.linalg.lu_solve((lu, piv), jnp.eye(n, dtype=A.dtype))
    A_inv = 0.5 * (A_inv - A_inv.T)
    return val, A_inv


@_lu_pf_and_inv_one.defjvp
def _lu_pf_and_inv_one_jvp(primals, tangents):
    A, lu, piv = primals
    dA, _, _ = tangents
    val, A_inv = _lu_pf_and_inv_one(A, lu, piv)
    dval = 0.5 * val * jnp.sum(A_inv.mT * dA)
    dA_inv = -(A_inv @ dA @ A_inv)
    return (val, A_inv), (dval, dA_inv)


def _parts_fast_one(A: Array) -> tuple[Array, Array]:
    r"""Fast well-conditioned LU+blocked-Parlett–Reid $(\operatorname{Pf}(A), G(A))$ with congruence fallback."""
    n = A.shape[-1]
    lu, piv, lu_ok = lax.stop_gradient(_lu_check_one(A))
    lu_safe = jnp.where(lu_ok, lu, jnp.eye(n, dtype=lu.dtype))
    piv_safe = jnp.where(lu_ok, piv, jnp.arange(n, dtype=piv.dtype))

    def _lu_branch(args):
        a, lu_, piv_ = args
        val, A_inv = _lu_pf_and_inv_one(a, lu_, piv_)
        return val, val * A_inv

    def _fallback_branch(args):
        return _batched_parts_congruence(args[0])

    return lax.cond(lu_ok, _lu_branch, _fallback_branch, (A, lu_safe, piv_safe))


def _batched_parts(A: Array) -> tuple[Array, Array]:
    if A.shape[-1] > _FAST_LU_MIN_N:
        return _run_batched(_parts_fast_one, A, ndim_base=(2,))
    return _batched_parts_congruence(A)


@jax.custom_jvp
def _pf(A: Array) -> Array:
    if A.shape[-1] > _FAST_LU_MIN_N:
        return _run_batched(_pf_parlett_reid_blocked, A, ndim_base=(2,))
    return _batched_parts_congruence(A)[0]


@_pf.defjvp
def _pf_jvp(primals, tangents):
    (A,), (dA,) = primals, tangents
    value, G = _batched_parts(A)
    # d Pf = ½ tr(G dA): each independent entry appears twice in a skew dA.
    return value, jnp.sum(G.mT * dA, axis=(-2, -1)) / 2


def pf_and_adjugate(A: Array) -> tuple[Array, Array]:
    r"""Return $(\operatorname{Pf}(A), G(A))$ for skew matrix $A$ (upper triangle read), exact to order 2.

    $G(A) = \operatorname{Pf}(A)\, A^{-1}$ satisfies $d\operatorname{Pf}(A) = \frac{1}{2}\operatorname{tr}(G(A)^{\mathsf{T}} dA)$
    and stays exact and division-free at every rank, including $\operatorname{Pf}(A) = 0$.
    Certified through 2nd derivatives (3rd derivatives of $\operatorname{Pf}$) for both
    forward and reverse JAX AD.
    """
    n = A.shape[-1]
    if n % 2:
        return (
            jnp.zeros(A.shape[:-2], A.dtype),
            jnp.zeros(A.shape, A.dtype),
        )
    if n == 0:
        return (
            jnp.ones(A.shape[:-2], A.dtype),
            jnp.zeros(A.shape, A.dtype),
        )
    upper = jnp.triu(A, 1)
    return _batched_parts(upper - upper.mT)


def pf(A: Array) -> Array:
    r"""Return $\operatorname{Pf}(A)$ of the skew matrix whose strict upper triangle is that of `A`.

    `A` has shape `(..., n, n)`; the lower triangle and diagonal are not read, so
    derivatives are with respect to the upper entries. Odd $n$ gives zero and
    $n = 0$ gives one. Real and complex (not Hermitian) matrices are supported;
    there is no conjugation. Certified through 3rd derivatives at any rank.
    """
    n = A.shape[-1]
    if n % 2:
        return jnp.zeros(A.shape[:-2], A.dtype)
    if n == 0:
        return jnp.ones(A.shape[:-2], A.dtype)
    upper = jnp.triu(A, 1)
    return _pf(upper - upper.mT)
