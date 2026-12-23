r"""Root-free fermionic number-twist and parity kernels.

Computes exact ordered twisted expectations

$$
\mathrm{Tr}\!\left(\rho_G \exp\!\left(i \sum_j \alpha_j n_j\right) L_1 \cdots L_k\right)
$$

for pure and thermal paired fermionic Gaussian states from the asymmetric bordered
Pfaffian (`2012.12162` / `1707.05902`). `pfaffian.minor_sum` evaluates it from the inverse
of the twisted matrix $B$, with derivatives also where $\mathrm{Pf}(B) = 0$.
"""

import functools

import jax
import jax.numpy as jnp
from jax import Array

from .bosons import blocked_indices
from .fermions import majorana_covariance
from .pfaffian import (
    Factors,
    _fermix_det,
    _invert,
    _raw_pf,
    adjugate,
    det_and_adjugate,
    factorize,
    minor_sum,
    pf,
    pf_small,
)


def _half_sign(m: int) -> float:
    r"""$\mathrm{Pf}\begin{pmatrix} 0 & K \\ -K^{\mathsf{T}} & 0 \end{pmatrix} / \det K$ for $K$ of $m$ rows."""
    return -1.0 if (m * (m - 1) // 2) % 2 else 1.0


def _is_block_offdiag(A: Array) -> Array:
    """True if the diagonal blocks of all matrices `(..., 2m, 2m)` vanish."""
    m = A.shape[-1] // 2

    def largest(x, initial):  # also of an empty batch
        return jnp.max(jnp.abs(x), initial=initial)

    diagonal = jnp.maximum(largest(A[..., :m, :m], 0), largest(A[..., m:, m:], 0))
    return jax.lax.stop_gradient(diagonal <= 1.0e-14 * largest(A[..., :m, m:], 1))


def _factorize(A: Array) -> Factors:
    """`pfaffian.factorize` of skew matrices, from determinants of half the size if the diagonal blocks vanish."""
    upper = jnp.triu(A, 1)
    A = upper - upper.mT
    m = A.shape[-1] // 2
    if m == 0:
        return factorize(A, skew=True)

    def halves(A):
        det, inv = _invert(A[..., :m, m:], skew=False)
        zero = jnp.zeros_like(inv)
        return _half_sign(m) * det, jnp.block([[zero, -inv.mT], [inv, zero]])

    inverted = jax.lax.cond(_is_block_offdiag(A), halves, lambda A: _invert(A, skew=True), A)
    return factorize(A, skew=True, inverted=inverted)


@jax.custom_jvp
def _pf(A: Array) -> Array:
    """`pfaffian.pf` of a skew matrix, from a determinant of half the size if the diagonal blocks vanish."""
    m = A.shape[-1] // 2
    return jax.lax.cond(
        _is_block_offdiag(A), lambda A: _half_sign(m) * _fermix_det(A[..., :m, m:]), _raw_pf, A
    )


@_pf.defjvp
def _pf_jvp(primals, tangents):
    (A,), (dA,) = primals, tangents
    value, G = adjugate(_factorize(A), skew=True)
    return value, 0.5 * jnp.sum(G.mT * dA, axis=(-2, -1))


def majorana_row_c(N: int, j: int, *, dagger: bool = False, dtype=jnp.complex128) -> Array:
    r"""Majorana linear form $\ell$ such that $\ell^{\mathsf{T}} A = c_j$ (`dagger=False`) or $c_j^\dagger$ (`dagger=True`).

    In gaussianx Majorana convention $a_1 = c + c^\dagger$, $a_2 = i(c^\dagger - c)$,
    $A = (a_1, a_2)^{\mathsf{T}}$, so $c = \tfrac{1}{2}(a_1 + i a_2)$ and
    $c^\dagger = \tfrac{1}{2}(a_1 - i a_2)$.
    """
    row = jnp.zeros(2 * N, dtype=dtype)
    return row.at[j].add(0.5).at[N + j].add(-0.5j if dagger else 0.5j)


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
    return rows.at[ar, idx].add(0.5).at[ar, n_modes + idx].add(-0.5j if dagger else 0.5j)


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
        Real antisymmetric Majorana covariance of a Gaussian state, shape `(..., 2N, 2N)`.
    alpha : Array
        Twist angles $\alpha_j$, shape `(..., N)`.

    Returns
    -------
    tuple[Array, Array, float]
        `(B, s_vec, perm_sign)` with $\langle e^{i \boldsymbol{\alpha} \cdot \mathbf{n}} \rangle
        = \mathrm{perm\_sign} \cdot \mathrm{Pf}(B)$. `s_vec` is the Majorana row scaling used to
        border $B$ with operator insertions, as in `fermion_twisted_expect`.
    """
    N = Gamma_m.shape[-1] // 2
    cdtype = jnp.result_type(Gamma_m, alpha, 1j)
    exp_ia = jnp.exp(1j * jnp.asarray(alpha, dtype=cdtype))
    u = 0.5 * (1.0 + exp_ia)
    v = 0.5 * (1.0 - exp_ia)
    s_vec = jnp.concatenate([-1j * v, jnp.ones_like(v)], axis=-1)
    du = u[..., None] * jnp.eye(N, dtype=cdtype)
    zeros = jnp.zeros_like(du)
    U_block = jnp.block([[zeros, du], [-du, zeros]])
    Gm_c = jnp.asarray(Gamma_m, dtype=cdtype)
    B = (s_vec[..., :, None] * (-1j * Gm_c) * s_vec[..., None, :]) + U_block
    return B, s_vec, _half_sign(N)


def _twisted_norm(Gamma_m: Array, alpha: Array) -> Array:
    r"""$\langle e^{i \boldsymbol{\alpha} \cdot \mathbf{n}} \rangle$ from the Pfaffian of `twist_matrix`."""
    if Gamma_m.shape[-1] == 0:
        return jnp.ones(Gamma_m.shape[:-2], dtype=jnp.result_type(Gamma_m, alpha, 1j))
    B, _, perm_sign = twist_matrix(Gamma_m, alpha)
    upper = jnp.triu(B, 1)
    return perm_sign * _pf(upper - upper.mT)


@functools.partial(jax.jit, static_argnames="is_majorana")
def fermion_twisted_expect(
    Gamma: Array,
    alpha: Array,
    rows_majorana: Array | None = None,
    *,
    is_majorana: bool = True,
    active: Array | tuple[int, ...] | list[int] | None = None,
) -> Array:
    r"""Return $\mathrm{Tr}\!\big(\rho_G \exp(i \sum_j \alpha_j n_j)\, L_1 \cdots L_k\big)$ from the bordered Pfaffian.

    Works for pure and thermal paired Gaussian states, also where
    $\langle \exp(i \boldsymbol{\alpha} \cdot \mathbf{n}) \rangle_G = 0$, and is smooth and
    $2\pi$-periodic for all real $\boldsymbol{\alpha}$. `Gamma` of shape `(..., 2N, 2N)`, `alpha` of
    shape `(..., N)` and the rows of shape `(..., k, 2N)` may have leading batch axes.
    """
    Gamma_m = _to_majorana(Gamma, is_majorana=is_majorana)
    if active is not None:
        Gamma_m, alpha, rows_majorana = _slice_fermion_majorana(
            Gamma_m, alpha, rows_majorana, active
        )
    if rows_majorana is None or rows_majorana.shape[-2] == 0:
        return _twisted_norm(Gamma_m, alpha)

    B, s_vec, perm_sign = twist_matrix(Gamma_m, alpha)
    L = jnp.asarray(rows_majorana, dtype=B.dtype)
    k = L.shape[-2]
    if k % 2 == 1:
        return jnp.zeros(jnp.broadcast_shapes(B.shape[:-2], L.shape[:-2]), dtype=B.dtype)
    I_m_iG = jnp.eye(B.shape[-1], dtype=B.dtype) - 1j * jnp.asarray(Gamma_m, dtype=B.dtype)
    P = s_vec[..., None] * (I_m_iG @ L.mT)
    W = jnp.triu(L @ I_m_iG @ L.mT, 1)

    def border(value, inverse, P, W):
        # Pf(B) times the Pfaffian of the Schur complement, of which the upper triangle is read.
        S = W + P.mT @ inverse @ P
        return value * (pf_small(S) if k <= 8 else pf(S))

    return perm_sign * minor_sum(_factorize(B), border, P, W, ndims=(2, 2), degree=k // 2, skew=True)


@functools.partial(jax.jit, static_argnames=("is_majorana", "return_expect"))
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
    pf_B, G_B = adjugate(_factorize(B), skew=True)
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


@functools.partial(jax.jit, static_argnames=("is_majorana", "return_adjugate"))
def fermion_parity_2pt(
    Gamma: Array,
    subset: Array | tuple[int, ...] | list[int],
    rows_left: Array,
    rows_right: Array,
    *,
    is_majorana: bool = True,
    return_adjugate: bool = False,
) -> tuple[Array, Array] | tuple[Array, Array, Array, Array]:
    r"""Exact reduced $2|S| \times 2|S|$ real-skew $(\langle P_S \rangle_G, \langle P_S L_a R_b \rangle_G)$ for $P_S = \exp(i\pi \sum_{j \in S} n_j)$.

    Reduces the core Pfaffian and adjugate from $4N \times 4N$ complex to $2|S| \times 2|S|$ real,
    and further to an $|S| \times |S|$ real inverse where $\Gamma_{m, SS}$ is block-off-diagonal.
    Exact and smooth also where $\langle P_S \rangle_G = 0$, for pure and thermal states.

    When `return_adjugate=True`, returns `(p_val, out, G_S, sign_S)` exposing the reduced
    real Pfaffian adjugate `G_S` and permutation sign `sign_S` for zero-extra-Pfaffian reuse.
    """
    Gamma_m = _to_majorana(Gamma, is_majorana=is_majorana)
    N = Gamma_m.shape[-1] // 2
    idx_m = jnp.asarray(subset, dtype=jnp.int32)
    s = idx_m.shape[0]
    idx_2 = blocked_indices(N, idx_m)
    A_S = Gamma_m[idx_2][:, idx_2]  # real 2|S|×2|S| skew matrix
    pf_S, G_S = adjugate(_factorize(A_S), skew=True)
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


@functools.partial(jax.jit, static_argnames="is_majorana")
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
    pf_p, G_p = adjugate(_factorize(B_p), skew=True)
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


@functools.partial(jax.jit, static_argnames="is_majorana")
def fermion_parity_expect(
    Gamma: Array,
    subset: Array | tuple[int, ...] | list[int] | None = None,
    rows_majorana: Array | None = None,
    *,
    is_majorana: bool = True,
) -> Array:
    r"""Expectation of the fermion parity $\exp(i\pi \sum_{j \in S} n_j)$ from a real Pfaffian.

    Since $\exp(i\pi n_j) = 1 - 2 n_j = -i a_{1j} a_{2j}$, the parity expectation on subset
    $S$ (with $s = |S|$) reduces directly to the real skew Pfaffian
    $(-1)^{s(s+1)/2} \mathrm{Pf}(\Gamma_{m, SS})$ when there are no extra insertions.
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
        return sign * _pf(Gm_s) if s else jnp.ones((), dtype=Gm_s.dtype)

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
    the factor is $2n$. All products share the inverse of the twisted matrix. They are also
    right where $\langle e^{i\alpha\cdot n}\rangle=0$, see `pfaffian.minor_sum`.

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

    B, scale, sign = twist_matrix(Gamma_m, alpha)

    def products(value, inverse, P, W):
        S = W + P.mT @ (inverse[..., None, :, :] @ P)
        S = S[..., select[:, :, None], select[:, None, :]] * (w[:, :, None] * w[:, None, :]) + units
        return value[..., None, None] * (pf_small(S) if 2 * K <= 8 else pf(S))

    return sign * minor_sum(
        _factorize(B), products, scale[:, None, :, None] * P, W, ndims=(3, 3), degree=K, skew=True
    )
