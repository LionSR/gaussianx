r"""Pfaffians, determinants, and adjugates with exact singular AD.

Two factorizations supply values and inverses:

- **`fermix`:** all determinants, and Pfaffians on CUDA GPUs of compute capability 8.0
  (Ampere) or higher, where its Pallas/Triton kernels run. On an A100 they are up to three
  times faster than the elimination below, but compile for 2 to 20 s up to 512 rows, so a
  persistent JAX compilation cache pays off. Older GPUs and CPUs use the generic JAX path
  of `fermix`, with `FermixFallbackWarning` suppressed, and so does any device inside
  `jax.shard_map`.
- **Skew Gauss–Jordan elimination:** Pfaffians in every other case, for even sizes above
  four; `fermix` keeps the others. One elimination gives the phase and logarithm of the
  Pfaffian and the inverse, and compiles for a GPU in less than a second. On a CPU the
  value alone drops the rows it has eliminated, which halves the run time at 128 rows and
  cuts it to a third or less from 512 rows on.

Well-conditioned matrices pair the factorization with a closed-form recursive Jacobi
`@jax.custom_jvp` ($O(n^2)$ reverse-AD storage, exact to all derivative orders, single
factorization).

Whenever the $O(n^2)$ conditioning guard detects a singular or near-singular
matrix, execution branches via batch-hoisted `jax.lax.cond` to exact division-free
decompositions:

- **Pfaffians (`pf`, `pf_and_adjugate`):** pivoted $2\times 2$ skew congruence
  $L A L^{\mathsf{T}} = \bigoplus_j t_j \sigma_2$, exact through 3rd derivatives
  of $\mathrm{Pf}(A)$ and 2nd derivatives of $G(A) = \mathrm{Pf}(A) A^{-1}$.
- **Determinants (`det_smooth`, `det_and_adjugate`):** hoisted SVD diagonal
  perturbation $U^\dagger M V = \mathrm{diag}(s)$, exact through 3rd
  derivatives of $\det M$ and 2nd derivatives of $\mathrm{adj}\, M$.
"""

import contextlib
import functools
from itertools import permutations as _itertools_permutations
import math
import warnings

import jax
import jax.numpy as jnp
from jax import Array, lax

from ..geometry.tangent import safe_svd
from ._batch import run_batched

PERMS4: tuple[tuple[int, int, int, int], ...] = tuple(_itertools_permutations(range(4)))


# ---------------------------------------------------------------------------
# fermix: every determinant, and Pfaffians where its kernels run
# ---------------------------------------------------------------------------


def _has_fermix_kernels() -> bool:
    """True where the kernels of `fermix` run.

    Triton compiles them for CUDA GPUs of compute capability 8.0 or higher. They do not run
    inside `jax.shard_map`, which rejects their output types.
    """
    device = jax.devices()[0]
    major = str(getattr(device, "compute_capability", "")).split(".")[0]
    sharded = bool(jax.sharding.get_abstract_mesh().manual_axes)
    return device.platform == "gpu" and major.isdigit() and int(major) >= 8 and not sharded


def _uses_fermix(n: int) -> bool:
    """True if `fermix` evaluates the Pfaffian of `n` rows. It has closed forms up to four rows."""
    return n <= 4 or n % 2 == 1 or _has_fermix_kernels()


@contextlib.contextmanager
def _fermix_path():
    """Within this context, traced calls of `fermix` take its generic JAX path where its kernels do not run."""
    import fermix

    # fermix chooses its kernels by platform alone and would send a V100 to them. For a traced
    # input it reads the platform from the default device, so naming "cpu" while tracing selects
    # the generic path. Only the name is set: no CPU backend is needed (JAX_PLATFORMS=cuda works),
    # and the program still runs where its inputs live.
    device = contextlib.nullcontext() if _has_fermix_kernels() else jax.default_device("cpu")
    with device, warnings.catch_warnings():
        warnings.simplefilter("ignore", fermix.FermixFallbackWarning)
        yield


@functools.partial(jax.jit, static_argnums=0, static_argnames=("return_inv", "skew_symmetrize"))
def _fermix_call(name: str, a: Array, **options):
    """`fermix.<name>(a, **options)` on any device."""
    import fermix

    with _fermix_path():
        return getattr(fermix, name)(a, **options)


def _fermix_det(a: Array, *, return_inv: bool = False):
    return _fermix_call("det", a, return_inv=return_inv)


# ---------------------------------------------------------------------------
# Skew Gauss-Jordan elimination: every other Pfaffian
# ---------------------------------------------------------------------------


def permutation_parity(occ: Array) -> Array:
    r"""Return canonical sorting sign $\sigma(\text{occ}) \in \{-1, +1\}$ for distinct mode indices.

    Equals $\det(P)$ where $P$ sorts `occ` into strictly ascending order, so
    $\det(W[\mathrm{sort}(\text{occ}), :]) = \sigma(\text{occ})\det(W[\text{occ}, :])$
    and $\mathrm{Pf}(F[\mathrm{sort}(\text{occ}), \mathrm{sort}(\text{occ})]) =
    \sigma(\text{occ})\mathrm{Pf}(F[\text{occ}, \text{occ}])$.
    """
    occ_i = jnp.asarray(occ, dtype=jnp.int32)
    n = occ_i.shape[-1]
    idx = jnp.arange(n, dtype=jnp.int32)
    upper = idx[:, None] < idx[None, :]
    inversions = jnp.sum(upper & (occ_i[..., :, None] > occ_i[..., None, :]), axis=(-2, -1))
    return jnp.where((inversions & 1) == 0, 1.0, -1.0)


def _sweep_pairs(M: Array, order: Array, pivots: Array, first: int | Array, half: int, *, inverse: bool = True):
    r"""Sweep the next `half` pairs of rows of a skew matrix, and return $(U, V)$, `order`, and `pivots`.

    A step pairs the first free row $i$ with the position $q$ of its largest free entry $t = M_{iq}$.
    With $u = M_i / t$ and $v = M_q$, the update $M' = M + v u^{\mathsf{T}} - u v^{\mathsf{T}}$ gives
    $\mathrm{Pf}(M) = \pm t\, \mathrm{Pf}(M')$ on the rows that stay free (Parlett–Reid elimination,
    arXiv:1102.3440). If rows and columns $i$, $q$ of $M$ are cleared first and
    $(u_i, u_q) = (-1/t, 0)$, $(v_i, v_q) = (0, -1)$, the same update gives the principal pivot
    transform of $M$ (arXiv:math/9807132), which is $A^{-1}$ after the last pair.

    `order` numbers the swept rows, two per pair, and is $-1$ on free rows; `first` is the number of
    rows swept before the call. `pivots` holds $t$ at $q$ and starts from ones. $M$ itself is not
    updated: the caller clears, or drops, the rows and columns that were swept here and adds
    $V^{\mathsf{T}} U - U^{\mathsf{T}} V$ in one matrix product. With `inverse=False`, $(U, V)$ hold for
    the free rows only.
    """
    n = M.shape[-1]
    index, last = jnp.arange(n), first + 2 * jnp.arange(1, half + 1)[:, None]

    def step(carry, j):
        U, V, order, pivots = carry

        def row(r):
            if not inverse:
                return M[r] + V[:, r] @ U - U[:, r] @ V
            # Each step updates the columns that no later step clears. Adding the terms one by one
            # compiles to a single kernel, while a reduction would store them first.
            terms = jnp.where(order < last, V[:, r, None] * U - U[:, r, None] * V, 0)
            return sum(terms, start=jnp.where(order < first, M[r], 0))

        k = first + 2 * j
        active = k < n  # an incomplete last panel ends with idle steps
        free = order < 0
        i = jnp.argmax(free)
        u = row(i)
        q = jnp.argmax(jnp.where(free & (index != i), jnp.abs(u.real) + jnp.abs(u.imag), -1))
        v, t = row(q), u[q]
        at_i, at_q = active & (index == i), active & (index == q)
        scale = jnp.where(t == 0, 1, t)
        u = jnp.where(at_i, -1 / scale, jnp.where(at_q, 0, u / scale))
        v = jnp.where(at_i, 0, jnp.where(at_q, -1, v))
        carry = (
            U.at[j].set(jnp.where(active, u, 0)),
            V.at[j].set(jnp.where(active, v, 0)),
            jnp.where(at_i, k, jnp.where(at_q, k + 1, order)),
            jnp.where(at_q, t, pivots),
        )
        return carry, None

    zeros = jnp.zeros_like(M, shape=(half, n))
    (U, V, order, pivots), _ = lax.scan(step, (zeros, zeros, order, pivots), jnp.arange(half))
    return jnp.where(order < last, U, 0), jnp.where(order < last, V, 0), order, pivots


def _free_rows(A: Array) -> tuple[Array, Array]:
    """Initial `order` and `pivots`. As `*_like` arrays they vary over the same devices as `A` in `jax.shard_map`."""
    n = A.shape[-1]
    return jnp.full_like(A, -1, int, n), jnp.ones_like(A, shape=n)


def _phase_and_log(sign: Array, pivots: Array) -> tuple[Array, Array]:
    r"""Phase and logarithm of `sign * prod(pivots)`; a zero pivot gives $(0, -\infty)$."""
    return sign.astype(pivots.dtype) * jnp.prod(jnp.sign(pivots)), jnp.sum(jnp.log(jnp.abs(pivots)))


@jax.jit
@functools.partial(jnp.vectorize, signature="(n,n)->(),(),(n,n)")
def _sweep(A: Array) -> tuple[Array, Array, Array]:
    """Phase and logarithm of the Pfaffian, and inverse; the phase and the inverse are zero if a pivot is exactly zero."""
    n = A.shape[-1]
    panels = math.ceil(n / (16 if n <= 64 else 32))
    half = math.ceil(n / (2 * panels))

    def panel(carry, first):
        M, order, pivots = carry
        U, V, order, pivots = _sweep_pairs(M, order, pivots, first, half)
        kept, update = order < first, V.T @ U
        M = jnp.where(kept & kept[:, None], M, 0) + (update - update.T)
        return (M, order, pivots), None

    (inv, order, pivots), _ = lax.scan(panel, (A, *_free_rows(A)), 2 * half * jnp.arange(panels))
    return *_phase_and_log(permutation_parity(order), pivots), jnp.where(jnp.all(pivots != 0), inv, 0)


@jax.jit
@functools.partial(jnp.vectorize, signature="(n,n)->(),()")
def _shrinking_sweep(A: Array) -> tuple[Array, Array]:
    """Phase and logarithm of the Pfaffian, dropping the swept rows after each of at most eight panels."""
    half = max(16, math.ceil(A.shape[-1] / 16))
    sign, pivots = jnp.ones(()), []
    while n := A.shape[-1]:
        U, V, order, t = _sweep_pairs(A, *_free_rows(A), 0, min(half, n // 2), inverse=False)
        free = order < 0
        # The free rows follow the swept ones in their old order: equal entries count no inversion.
        sign = sign * permutation_parity(jnp.where(free, n, order))
        pivots.append(t)
        rest = jnp.nonzero(free, size=max(n - 2 * half, 0))[0]
        update = V[:, rest].T @ U[:, rest]
        A = A[rest][:, rest] + (update - update.T)
    return _phase_and_log(sign, jnp.concatenate(pivots))


@jax.custom_jvp
def _slogpf_and_inverse(A: Array) -> tuple[Array, Array, Array]:
    """`_sweep`, with derivatives of every order from the inverse."""
    return _sweep(A)


@_slogpf_and_inverse.defjvp
def _slogpf_and_inverse_jvp(primals, tangents):
    (A,), (dA,) = primals, tangents
    phase, logabs, inv = _slogpf_and_inverse(A)
    slope = jnp.sum(inv.mT * dA, axis=(-2, -1)) / 2  # d ln Pf = ½ tr(A⁻¹ dA)
    dphase = 1j * slope.imag * phase if jnp.iscomplexobj(A) else jnp.zeros_like(phase)
    return (phase, logabs, inv), (dphase, slope.real, -inv @ dA @ inv)


@jax.custom_jvp
def _slogpf(A: Array) -> tuple[Array, Array]:
    # Dropping rows saves work, which counts on a CPU, and adds kernels, which count on a GPU.
    return _shrinking_sweep(A) if jax.default_backend() == "cpu" else _sweep(A)[:2]


@_slogpf.defjvp
def _slogpf_jvp(primals, tangents):
    return jax.jvp(lambda A: _slogpf_and_inverse(A)[:2], primals, tangents)


def _raw_pf(A: Array, *, return_inv: bool = False):
    r"""Pfaffian, and optionally the inverse, of skew matrices `(..., n, n)`.

    The inverse is zero if a pivot is exactly zero, and is not checked otherwise: a matrix that is singular
    up to rounding has a huge one. Derivatives use the inverse. `pf` and `pf_and_adjugate` add the check
    and derivatives that hold at every rank.
    """
    if _uses_fermix(A.shape[-1]):
        out = _fermix_call("pf", A, skew_symmetrize=False, return_inv=return_inv)
        if not return_inv:
            return out
        value, inv = out
        return value, (inv - inv.mT) / 2  # the kernels leave rounding errors on the diagonal
    phase, logabs, *inv = _slogpf_and_inverse(A) if return_inv else _slogpf(A)
    value = phase * jnp.exp(logabs)  # overflows only if the Pfaffian does
    return (value, *inv) if return_inv else value


def slogpf(A: Array) -> tuple[Array, Array]:
    r"""Return the phase of $\mathrm{Pf}(A)$ and $\ln|\mathrm{Pf}(A)|$, also where $\mathrm{Pf}(A)$ overflows or underflows.

    `A` of shape `(..., n, n)` is read as in `pf`. A singular matrix gives $(0, -\infty)$. Derivatives
    of every order use $A^{-1}$ and diverge near a zero of the Pfaffian, where `pf` stays smooth.
    """
    n = A.shape[-1]
    upper = jnp.triu(A, 1)
    A = upper - upper.mT
    if not _uses_fermix(n):
        return _slogpf(A)
    # fermix squares complex entries, and for four rows it forms Pf before its logarithm. For a
    # diagonal D, Pf(DAD) = det(D) Pf(A), so rows and columns are first scaled to entries of at most two.
    # Division by a power of two does not round, so an exactly singular matrix keeps a Pfaffian of zero.
    largest = lax.stop_gradient(jnp.max(jnp.abs(A), axis=-1, initial=0))
    exponent = jnp.frexp(largest)[1] // 2
    scale = jnp.ldexp(jnp.ones_like(largest), exponent)
    A = A / scale[..., None] / scale[..., None, :]
    phase, logabs = _fermix_call("slogpf", A, skew_symmetrize=False)
    return phase, logabs + math.log(2) * jnp.sum(exponent, axis=-1)


def _max_row_norm(A: Array) -> Array:
    abs2 = A.real * A.real + A.imag * A.imag if jnp.iscomplexobj(A) else A * A
    return jnp.sqrt(jnp.max(jnp.sum(abs2, axis=-1), axis=-1))


def _is_well_cond(
    M: Array,
    val: Array,
    inv: Array,
    *,
    max_cond: float | None = None,
    min_val: float | None = None,
    min_scale: Array | None = None,
) -> Array:
    r"""Dimension-invariant $O(n^2)$ conditioning and magnitude guard for determinants and Pfaffians."""
    rdtype = M.real.dtype
    if max_cond is None:
        max_cond = 1.0e5 if rdtype == jnp.float64 else 1.0e3
    if min_val is None:
        min_val = 1.0e-250 if rdtype == jnp.float64 else 1.0e-30
    r_m = _max_row_norm(M)
    if min_scale is not None:
        r_m = jnp.maximum(r_m, min_scale)
    r_inv = _max_row_norm(inv)
    return (
        jnp.isfinite(val)
        & (jnp.abs(val) > min_val)
        & jnp.all(jnp.isfinite(inv), axis=(-2, -1))
        & (r_inv > 0.0)
        & (r_m * r_inv < max_cond)
    )


# ---------------------------------------------------------------------------
# Leave-k-out complementary products (single Layer-0 source of truth)
# ---------------------------------------------------------------------------


def complementary_products(t: Array):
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


def _c3_from_parts(before: Array, between_u: Array, after: Array) -> Array:
    c3_u = (
        before[:, None, None]
        * between_u[:, :, None]
        * between_u[None, :, :]
        * after[None, None, :]
    )
    return (
        c3_u
        + c3_u.transpose(0, 2, 1)
        + c3_u.transpose(1, 0, 2)
        + c3_u.transpose(1, 2, 0)
        + c3_u.transpose(2, 0, 1)
        + c3_u.transpose(2, 1, 0)
    )


def excl_prods_1_2_3(t: Array) -> tuple[Array, Array, Array]:
    r"""Division-free leave-1, leave-2, and leave-3-out products `(c1, c2, c3)` for 1D `t`."""
    c1, c2, before, between_u, after = complementary_products(t)
    return c1, c2, _c3_from_parts(before, between_u, after)


def excl_prods_1_2_3_4(t: Array) -> tuple[Array, Array, Array, Array]:
    r"""Division-free leave-1, leave-2, leave-3, and leave-4-out products `(c1, c2, c3, c4)` for 1D `t`."""
    c1, c2, before, between_u, after = complementary_products(t)
    c3 = _c3_from_parts(before, between_u, after)
    c4_u = (
        before[:, None, None, None]
        * between_u[:, :, None, None]
        * between_u[None, :, :, None]
        * between_u[None, None, :, :]
        * after[None, None, None, :]
    )
    c4 = jnp.zeros_like(c4_u)
    for perm in PERMS4:
        c4 = c4 + c4_u.transpose(perm)
    return c1, c2, c3, c4


# ---------------------------------------------------------------------------
# Singular skew congruence fallback (exact Pf=0 AD through order 3)
# ---------------------------------------------------------------------------


def _skew_block_diag_one(A: Array) -> tuple[Array, Array, Array]:
    r"""Pivoted $2\times 2$ congruence $L A L^{\mathsf{T}} = \bigoplus_j t_j \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}$ with $\det L = \mathrm{sign}$."""
    n = A.shape[-1]
    idx = jnp.arange(n)

    def swap(a, b):
        return jnp.where(idx == a, b, jnp.where(idx == b, a, idx))

    def step(carry, k):
        A, L, sign = carry
        # If every free entry is zero, argmax returns (k, k + 1), and the step changes nothing.
        free = (idx[:, None] >= k) & (idx > idx[:, None])
        largest = jnp.argmax(jnp.where(free, jnp.abs(A.real) + jnp.abs(A.imag), -1.0))
        i, j = largest // n, largest % n
        order = swap(k, i)[swap(k + 1, j)]
        A, L = A[order][:, order], L[order]
        sign = jnp.where((i == k) == (j == k + 1), sign, -sign)
        t = A[k, k + 1]
        scale = jnp.where(t == 0, 1.0, t)
        after = idx > k + 1
        u = jnp.where(after, -A[:, k + 1] / scale, 0.0)
        v = jnp.where(after, A[:, k] / scale, 0.0)
        # Later steps read only the block after k + 1, so the cleared entries keep their old values.
        update = t * jnp.outer(v, u)
        L = L + jnp.outer(u, L[k]) + jnp.outer(v, L[k + 1])
        return (A + (update - update.T), L, sign), t

    start = (A, jnp.diag(jnp.ones_like(A, shape=n)), jnp.ones_like(A.real, shape=()))
    (_, L, sign), t = lax.scan(step, start, 2 * jnp.arange(n // 2))
    return t, L, sign


def _diag_blocks(diag_val: Array, dtype) -> Array:
    r"""Embed $2\times 2$ diagonal blocks $\begin{pmatrix} 0 & -d_i \\ d_i & 0 \end{pmatrix}$ without scatter ops."""
    m = diag_val.shape[0]
    J2 = jnp.array([[0.0, -1.0], [1.0, 0.0]], dtype=dtype)
    return jnp.einsum("i,ij,ab->iajb", diag_val, jnp.eye(m, dtype=dtype), J2)


def _adj_from_congruence(t: Array, L: Array, s: Array) -> tuple[Array, Array]:
    c1, _, _, _, _ = complementary_products(t)
    L_ev, L_od = L[0::2], L[1::2]
    G_A = s * ((L_od * c1[:, None]).T @ L_ev - (L_ev * c1[:, None]).T @ L_od)
    return s * jnp.prod(t), G_A


def _dG_T0(t: Array, F: Array) -> Array:
    r"""Exact division-free 1st differential $dG(T_0)[F]$ for $T_0 = \bigoplus_i t_i \sigma_2$."""
    m = t.shape[0]
    n = 2 * m
    _, c2, _, _, _ = complementary_products(t)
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
    _, _, c3 = excl_prods_1_2_3(t)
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


def _batched_factor_and_parts(A: Array):
    def _one(X):
        t, L, s = _skew_block_diag_one(X)
        val, G = _adj_from_congruence(t, L, s)
        return val, G, t, L, s

    return run_batched(_one, A, ndims=(2,))


_batched_d1_jvp = jnp.vectorize(_d1_jvp_one, signature="(n,n),(n,n),(n,n),(n,n)->(),(n,n),(),(n,n)")


@jax.custom_jvp
def _pf_adj_d1(
    A: Array, t: Array, L: Array, s: Array, G: Array, dA: Array
) -> tuple[Array, Array]:
    return run_batched(_d1_from_tls_one, A, t, L, s, G, dA, ndims=(2, 1, 2, 0, 2, 2))


@_pf_adj_d1.defjvp
def _pf_adj_d1_jvp(primals, tangents):
    A, _t, _L, _s, _G, dA1 = primals
    dA2, _, _, _, _, ddA1 = tangents
    dval1, dG1, ddval, ddG = _batched_d1_jvp(A, dA1, dA2, ddA1)
    return (dval1, dG1), (ddval, ddG)


@jax.custom_jvp
def _batched_parts_congruence(A: Array) -> tuple[Array, Array]:
    val, G, _, _, _ = _batched_factor_and_parts(A)
    return val, G


@_batched_parts_congruence.defjvp
def _batched_parts_congruence_jvp(primals, tangents):
    (A,), (dA,) = primals, tangents
    val, G, t, L, s = _batched_factor_and_parts(A)
    return (val, G), _pf_adj_d1(A, t, L, s, G, dA)


# ---------------------------------------------------------------------------
# Fast well-conditioned Pfaffian & Determinant (single factorization + recursive Jacobi AD)
# ---------------------------------------------------------------------------


@jax.custom_jvp
def _pf_inv_from_precomp(A: Array, pf_val: Array, A_inv: Array) -> tuple[Array, Array]:
    return pf_val, A_inv


@_pf_inv_from_precomp.defjvp
def _pf_inv_from_precomp_jvp(primals, tangents):
    A, pf_val, A_inv = primals
    dA, _, _ = tangents
    val, inv = _pf_inv_from_precomp(A, pf_val, A_inv)
    dval = 0.5 * val * jnp.sum(inv.mT * dA, axis=(-2, -1))
    dinv = -(inv @ dA @ inv)
    return (val, inv), (dval, dinv)


def _batched_parts(A: Array) -> tuple[Array, Array]:
    val0, inv0 = lax.stop_gradient(_raw_pf(A, return_inv=True))
    ok = lax.stop_gradient(_is_well_cond(A, val0, inv0))
    all_ok = jnp.all(ok)

    def _fast(args):
        a, v0, i0 = args
        v_s = jnp.where(all_ok, v0, jnp.zeros_like(v0))
        i_s = jnp.where(all_ok, i0, jnp.zeros_like(i0))
        val, inv = _pf_inv_from_precomp(a, v_s, i_s)
        return val, val[..., None, None] * inv

    return lax.cond(
        all_ok, _fast, lambda args: _batched_parts_congruence(args[0]), (A, val0, inv0)
    )


@jax.custom_jvp
def _pf(A: Array) -> Array:
    return _raw_pf(A)


@_pf.defjvp
def _pf_jvp(primals, tangents):
    (A,), (dA,) = primals, tangents
    value, G = _batched_parts(A)
    # d Pf = ½ tr(G^T dA): each independent entry appears twice in a skew dA.
    return value, jnp.sum(G.mT * dA, axis=(-2, -1)) / 2


@jax.jit
def pf_and_adjugate(A: Array) -> tuple[Array, Array]:
    r"""Return $(\mathrm{Pf}(A), G(A))$ for skew matrix $A$ (upper triangle read), exact to order 2.

    $G(A) = \mathrm{Pf}(A)\, A^{-1}$ satisfies $d\mathrm{Pf}(A) = \frac{1}{2}\mathrm{tr}(G(A)^{\mathsf{T}} dA)$
    and stays exact and division-free at every rank, including $\mathrm{Pf}(A) = 0$.
    Certified through 2nd derivatives (3rd derivatives of $\mathrm{Pf}$) for both
    forward and reverse JAX AD.
    """
    n = A.shape[-1]
    if n % 2:
        return jnp.zeros(A.shape[:-2], A.dtype), jnp.zeros(A.shape, A.dtype)
    if n == 0:
        return jnp.ones(A.shape[:-2], A.dtype), jnp.zeros(A.shape, A.dtype)
    upper = jnp.triu(A, 1)
    return _batched_parts(upper - upper.mT)


def pf(A: Array) -> Array:
    r"""Return $\mathrm{Pf}(A)$ of the skew matrix whose strict upper triangle is that of `A`.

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


# ---------------------------------------------------------------------------
# Shared Layer-0 determinant & adjugate (fermix.det + division-free SVD fallback)
# ---------------------------------------------------------------------------


@jax.custom_jvp
def _det_inv_from_precomp(M: Array, det_val: Array, M_inv: Array) -> tuple[Array, Array]:
    return det_val, M_inv


@_det_inv_from_precomp.defjvp
def _det_inv_from_precomp_jvp(primals, tangents):
    M, det_val, M_inv = primals
    dM, _, _ = tangents
    val, inv = _det_inv_from_precomp(M, det_val, M_inv)
    dval = val * jnp.sum(inv.mT * dM, axis=(-2, -1))
    dinv = -(inv @ dM @ inv)
    return (val, inv), (dval, dinv)


def _det_adj_d1_eval(s: Array, F: Array) -> tuple[Array, Array]:
    r"""Exact 1st differential `(d_det, d_adj)` of $(\det M, \mathrm{adj}\, M)$ at $M = \mathrm{diag}(s)$."""
    c1, c2, _, _, _ = complementary_products(s)
    f_diag = jnp.diagonal(F)
    return jnp.sum(c1 * f_diag), jnp.diag(c2 @ f_diag) - c2 * F


def _det_adj_d2_eval(s: Array, F1: Array, F2: Array) -> tuple[Array, Array]:
    r"""Exact 2nd differential `(d2_det, d2_adj)` at $M = \mathrm{diag}(s)$ via leave-3-out products."""
    _, c2, c3 = excl_prods_1_2_3(s)
    f1_d = jnp.diagonal(F1)
    f2_d = jnp.diagonal(F2)
    pair = jnp.outer(f1_d, f2_d) - F1 * F2.T
    d2_det = jnp.sum(c2 * pair)
    diag_p = jnp.einsum("pqr,qr->p", c3, pair)
    c3_f2 = jnp.einsum("pqr,r->pq", c3, f2_d)
    c3_f1 = jnp.einsum("pqr,r->pq", c3, f1_d)
    off = (
        -F1 * c3_f2
        - F2 * c3_f1
        + jnp.einsum("pqr,pr,rq->pq", c3, F1, F2)
        + jnp.einsum("pqr,pr,rq->pq", c3, F2, F1)
    )
    return d2_det, off + jnp.diag(diag_p)


@jax.custom_jvp
def _det_adj_d1_diag(M_hat: Array, s_const: Array, dM: Array) -> tuple[Array, Array]:
    return _det_adj_d1_eval(s_const.astype(M_hat.dtype), dM)


@_det_adj_d1_diag.defjvp
def _det_adj_d1_diag_jvp(primals, tangents):
    M_hat, s_const, F1 = primals
    F2, _, Fd = tangents
    s = s_const.astype(M_hat.dtype)
    d_det1, d_adj1 = _det_adj_d1_eval(s, F1)
    d_det_fd, d_adj_fd = _det_adj_d1_eval(s, Fd)
    d2_det, d2_adj = _det_adj_d2_eval(s, F1, F2)
    return (d_det1, d_adj1), (d2_det + d_det_fd, d2_adj + d_adj_fd)


@jax.custom_jvp
def _det_and_adj_from_diag(M_hat: Array, s_const: Array) -> tuple[Array, Array]:
    r"""Division-free $(\det \hat{M}, \mathrm{adj}\, \hat{M})$ at diagonal primal $\hat{M} = \mathrm{diag}(s)$, exact to order 2."""
    s = s_const.astype(M_hat.dtype)
    c1, _, _, _, _ = complementary_products(s)
    return jnp.prod(s), jnp.diag(c1)


@_det_and_adj_from_diag.defjvp
def _det_and_adj_from_diag_jvp(primals, tangents):
    M_hat, s_const = primals
    dM, _ = tangents
    return _det_and_adj_from_diag(M_hat, s_const), _det_adj_d1_diag(M_hat, s_const, dM)


def _det_and_adj_svd_one(M: Array, U: Array, s_const: Array, Vh: Array) -> tuple[Array, Array]:
    V = Vh.conj().T
    phase = lax.stop_gradient(jnp.linalg.det(U) * jnp.linalg.det(Vh)).astype(M.dtype)
    M_hat = U.conj().T @ M @ V
    det_hat, adj_hat = _det_and_adj_from_diag(M_hat, s_const)
    return phase * det_hat, phase * (V @ adj_hat @ U.conj().T)


@jax.jit
def det_and_adjugate(M: Array) -> tuple[Array, Array]:
    r"""Return $(\det M, \mathrm{adj}\, M)$ via `fermix.det` with division-free SVD fallback (exact through order 2).

    Here $\mathrm{adj}(M) = \det(M)\, M^{-1}$ satisfies $M \mathrm{adj}(M) = (\det M) I$
    and $d\det(M) = \mathrm{tr}(\mathrm{adj}(M)\, dM)$. Batched well-conditioned inputs
    execute a single `fermix.det(..., return_inv=True)` call without touching SVD.
    """
    n = M.shape[-1]
    if n == 0:
        return jnp.ones(M.shape[:-2], M.dtype), jnp.zeros(M.shape, M.dtype)
    val0, inv0 = lax.stop_gradient(_fermix_det(M, return_inv=True))
    ok = lax.stop_gradient(_is_well_cond(M, val0, inv0))
    all_ok = jnp.all(ok)

    def _fast(args):
        m, v0, i0 = args
        v_s = jnp.where(all_ok, v0, jnp.zeros_like(v0))
        i_s = jnp.where(all_ok, i0, jnp.zeros_like(i0))
        val, inv = _det_inv_from_precomp(m, v_s, i_s)
        return val, val[..., None, None] * inv

    def _singular(args):
        factors = safe_svd(lax.stop_gradient(args[0]))
        return run_batched(_det_and_adj_svd_one, args[0], *factors, ndims=(2, 2, 1, 2))

    return lax.cond(all_ok, _fast, _singular, (M, val0, inv0))


@jax.custom_jvp
def det_smooth(M: Array) -> Array:
    r"""Smooth determinant via `fermix.det` with division-free derivatives through order 3."""
    if M.shape[-1] == 0:
        return jnp.ones(M.shape[:-2], dtype=M.dtype)
    return _fermix_det(M)


@det_smooth.defjvp
def _det_smooth_jvp(primals, tangents):
    (M,), (dM,) = primals, tangents
    if M.shape[-1] == 0:
        return jnp.ones(M.shape[:-2], dtype=M.dtype), jnp.zeros(M.shape[:-2], dtype=M.dtype)
    det_M, adj_M = det_and_adjugate(M)
    return det_M, jnp.sum(adj_M.mT * dM, axis=(-2, -1))


def pf_small(A: Array) -> Array:
    r"""Pfaffian of batched skew matrices of size at most eight by expansion along the first row.

    Reads the upper triangle only. No factorization is called, so large batches of small
    matrices stay cheap and the result is a polynomial in the entries.
    """
    n = A.shape[-1]
    if n % 2 or n > 8:
        raise ValueError(f"Expected an even size of at most eight, got {n}.")

    def expand(rows):
        if not rows:
            return jnp.ones(A.shape[:-2], dtype=A.dtype)
        i, rest = rows[0], rows[1:]
        if len(rest) == 1:
            return A[..., i, rest[0]]
        return sum(
            (-1) ** k * A[..., i, j] * expand(rest[:k] + rest[k + 1:]) for k, j in enumerate(rest)
        )

    return expand(tuple(range(n)))
