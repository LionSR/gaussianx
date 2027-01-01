r"""Determinants, Pfaffians and inverses, and sums of minors at every rank.

Two factorizations supply values and inverses:

- **`fermix`:** all determinants, and Pfaffians with up to four rows or an odd number of
  rows, which have a closed form. On CUDA GPUs of compute capability 8.0 (Ampere) or higher
  the determinants use its Triton kernels, which can compile for more than a minute, so a
  persistent JAX compilation cache pays off. Older GPUs and CPUs use its generic JAX path,
  with `FermixFallbackWarning` suppressed, and so does any device inside `jax.shard_map`.
- **Skew Gauss–Jordan elimination:** all other Pfaffians. One elimination gives the phase
  and logarithm of the Pfaffian and the inverse, and compiles for a GPU in about a second.
  On a CPU the value alone drops the rows it has eliminated, which halves the run time at
  128 rows and cuts it to a third or less from 512 rows on. The kernels of `fermix` for
  Pfaffians are up to four times faster on an A100. They are not used here, because their
  choice of pivots can fail: for a well-conditioned boundary value problem with 804 rows
  they return zero.

Matrix elements between Gaussian states have the form $\det(M)\,p(M^{-1})$, or
$\mathrm{Pf}(M)\,p(M^{-1})$ for paired fermions, with a polynomial $p$. They are sums of
minors of $M$, which stay finite and smooth where $M$ has no inverse. `minor_sum` evaluates
them with their derivatives at every rank. The adjugates, and with them the derivatives of
`pf` and `det_smooth`, are the sums with $p(M^{-1}) = M^{-1}$.
"""

import contextlib
from copy import replace
from dataclasses import dataclass, field
import functools
import math
from typing import Any
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from .._jit import any_entry, every_entry
from ..geometry.tangent import eigh
from ._batch import keep, replace_flagged


# ---------------------------------------------------------------------------
# fermix: every determinant, and Pfaffians with a closed form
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


def _has_closed_form(n: int) -> bool:
    """True if `fermix` has a closed form for the Pfaffian of `n` rows. It is zero for an odd number."""
    return n <= 4 or n % 2 == 1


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


def slogdet(M: Array, *, return_inv: bool = False) -> tuple[Array, ...]:
    r"""Return the phase of $\det M$ and $\ln|\det M|$ of matrices `(..., n, n)`, and $M^{-1}$ with `return_inv`.

    All come from one factorization. The convention is that of `jnp.linalg.slogdet`, and a singular matrix has the
    inverse zero. Derivatives of every order use $M^{-1}$ and diverge where the determinant vanishes, where
    `det_smooth` stays smooth. The fast kernels do not run inside `jax.shard_map`, which NetKet uses by default.
    With one GPU, `NETKET_SHARDING=0` turns this off.
    """
    return _fermix_call("slogdet", M, return_inv=return_inv)


# ---------------------------------------------------------------------------
# Skew Gauss-Jordan elimination: all other Pfaffians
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


def _size(x: Array) -> Array:
    """Size of the entries of `x` for the choice of pivots, as in LAPACK."""
    return jnp.abs(x.real) + jnp.abs(x.imag)


def _sweep_pairs(M: Array, rows: tuple[Array, Array, Array], first: int | Array, half: int, *, inverse: bool = True):
    r"""Sweep the next `half` pairs of rows of a skew matrix, and return $(U, V)$ and the new `rows`.

    A step pairs a free row $i$ with the position $q$ of its largest free entry $t = M_{iq}$.
    With $u = M_i / t$ and $v = M_q$, the update $M' = M + v u^{\mathsf{T}} - u v^{\mathsf{T}}$ gives
    $\mathrm{Pf}(M) = \pm t\, \mathrm{Pf}(M')$ on the rows that stay free (Parlett–Reid elimination,
    arXiv:1102.3440). If rows and columns $i$, $q$ of $M$ are cleared first and
    $(u_i, u_q) = (-1/t, 0)$, $(v_i, v_q) = (0, -1)$, the same update gives the principal pivot
    transform of $M$ (arXiv:math/9807132), which is $A^{-1}$ after the last pair.

    `rows` holds three numbers for every row, as `_free_rows` starts them. `order` numbers the swept rows,
    two per pair, and is $-1$ on free rows. `pivots` holds $t$ at $q$, and one elsewhere. `seen` is the
    largest entry of each row among those computed so far: all of $A$, then the entries that the row
    shares with the rows $i$ and $q$ of each step.

    Row $i$ is the free row where `seen` is largest. An entry $M_{rk}$ between free rows changes by at most
    $|M_{qr}| + |M_{qk}|$, times $\sqrt{2}$ for complex entries, and `seen` records the first term for
    row $r$ and the second for row $k$. So if an entry grows, row $r$ or row $k$ is soon swept. With the
    first free row instead, entries can grow exponentially with the number of rows, as in boundary value
    problems (doi:10.1137/0914013) and along a chain with an energy gap.

    `first` is the number of rows swept before the call. $M$ itself is not updated: the caller clears, or
    drops, the rows and columns that were swept here and adds $V^{\mathsf{T}} U - U^{\mathsf{T}} V$ in one
    matrix product. With `inverse=False`, $(U, V)$ hold for the free rows only.
    """
    n = M.shape[-1]
    index, last = jnp.arange(n), first + 2 * jnp.arange(1, half + 1)[:, None]

    def step(carry, j):
        U, V, (order, pivots, seen) = carry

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
        i = jnp.argmax(jnp.where(free, seen, -1))
        u = row(i)
        q = jnp.argmax(jnp.where(free & (index != i), _size(u), -1))
        u, v = lax.optimization_barrier((u, row(q)))  # or XLA computes the rows again for each of their uses
        t = u[q]
        seen = jnp.maximum(seen, jnp.maximum(_size(u), _size(v)))
        at_i, at_q = active & (index == i), active & (index == q)
        scale = jnp.where(t == 0, 1, t)
        u = jnp.where(at_i, -1 / scale, jnp.where(at_q, 0, u / scale))
        v = jnp.where(at_i, 0, jnp.where(at_q, -1, v))
        carry = (
            U.at[j].set(jnp.where(active, u, 0)),
            V.at[j].set(jnp.where(active, v, 0)),
            (jnp.where(at_i, k, jnp.where(at_q, k + 1, order)), jnp.where(at_q, t, pivots), seen),
        )
        return carry, None

    zeros = jnp.zeros_like(M, shape=(half, n))
    (U, V, rows), _ = lax.scan(step, (zeros, zeros, rows), jnp.arange(half))
    swept = rows[0] < last
    return jnp.where(swept, U, 0), jnp.where(swept, V, 0), rows


def _free_rows(A: Array) -> tuple[Array, Array, Array]:
    """`order`, `pivots` and `seen` of `_sweep_pairs` at the start."""
    n = A.shape[-1]
    # As `*_like` arrays they vary over the same devices as `A` in `jax.shard_map`.
    return jnp.full_like(A, -1, int, n), jnp.ones_like(A, shape=n), jnp.max(_size(A), axis=-1)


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
        M, rows = carry
        U, V, rows = _sweep_pairs(M, rows, first, half)
        kept, update = rows[0] < first, V.T @ U
        M = jnp.where(kept & kept[:, None], M, 0) + (update - update.T)
        return (M, rows), None

    (inv, (order, pivots, _)), _ = lax.scan(panel, (A, _free_rows(A)), 2 * half * jnp.arange(panels))
    return *_phase_and_log(permutation_parity(order), pivots), jnp.where(jnp.all(pivots != 0), inv, 0)


@jax.jit
@functools.partial(jnp.vectorize, signature="(n,n)->(),()")
def _shrinking_sweep(A: Array) -> tuple[Array, Array]:
    """Phase and logarithm of the Pfaffian, dropping the swept rows after each of at most eight panels."""
    half = max(16, math.ceil(A.shape[-1] / 16))
    sign, pivots = jnp.ones(()), []
    while n := A.shape[-1]:
        U, V, (order, t, _) = _sweep_pairs(A, _free_rows(A), 0, min(half, n // 2), inverse=False)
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
    if _has_closed_form(A.shape[-1]):
        return _fermix_call("pf", A, skew_symmetrize=False, return_inv=return_inv)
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
    if not _has_closed_form(n):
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


# ---------------------------------------------------------------------------
# Sums of minors, from the inverse
# ---------------------------------------------------------------------------


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _with_inverse(power: float, A: Array, value: Array, inverse: Array) -> tuple[Array, Array]:
    r"""Return `value` $\propto(\det A)^{\mathrm{power}}$ and `inverse` $=A^{-1}$ with their derivatives in `A`.

    The power is 1 for a determinant and 1/2 for a Pfaffian.
    """
    return value, inverse


@_with_inverse.defjvp
def _with_inverse_jvp(power, primals, tangents):
    value, inverse = _with_inverse(power, *primals)
    dA = tangents[0]
    dvalue = power * value * jnp.sum(inverse.mT * dA, axis=(-2, -1))
    return (value, inverse), (dvalue, -(inverse @ dA @ inverse))


def _offdiag_sign(m: int) -> float:
    r"""$\mathrm{Pf}\begin{pmatrix} 0 & K \\ -K^{\mathsf{T}} & 0 \end{pmatrix} / \det K$ for $K$ of $m$ rows."""
    return -1.0 if (m * (m - 1) // 2) % 2 else 1.0


def _from_offdiag(K: Array) -> Array:
    """Skew matrix with the block `K` in the upper right corner and vanishing diagonal blocks."""
    zero = jnp.zeros_like(K)
    return jnp.block([[zero, K], [-K.mT, zero]])


def _is_offdiag(A: Array) -> Array:
    """True if the diagonal blocks of all skew matrices `(..., 2m, 2m)` vanish."""
    m = A.shape[-1] // 2

    def largest(x, initial):  # also of an empty batch
        return jnp.max(jnp.abs(x), initial=initial)

    diagonal = jnp.maximum(largest(A[..., :m, :m], 0), largest(A[..., m:, m:], 0))
    return every_entry(diagonal <= 1.0e-14 * largest(A[..., :m, m:], 1))


@functools.partial(jax.jit, static_argnames=("skew", "offdiag"))
def _invert(M: Array, skew: bool, offdiag: bool = False) -> tuple[Array, Array]:
    """Determinant, or Pfaffian of a skew matrix, and inverse, as constants. `offdiag` is that of `factorize`."""
    M = lax.stop_gradient(M)
    if not offdiag:
        return (_raw_pf if skew else _fermix_det)(M, return_inv=True)

    def from_block(M):
        m = M.shape[-1] // 2
        det, inverse = _invert(M[..., :m, m:], skew=False)
        return _offdiag_sign(m) * det, _from_offdiag(-inverse.mT)

    return lax.cond(_is_offdiag(M), from_block, lambda M: _invert(M, skew=True), M)


def _differentiable(M: Array, value: Array, inverse: Array, skew: bool) -> tuple[Array, Array]:
    """The output of `_invert` as functions of `M`, with derivatives of every order."""
    return _with_inverse(0.5 if skew else 1.0, M, value, inverse)


def _row_norm(M: Array) -> Array:
    abs2 = M.real * M.real + M.imag * M.imag if jnp.iscomplexobj(M) else M * M
    return jnp.sqrt(jnp.max(jnp.sum(abs2, axis=-1), axis=-1, initial=0))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Factors:
    r"""Square matrices with their determinant and inverse, for `minor_sum`.

    Where the condition number is not `well_conditioned`, the inverse is zero, and the determinant has
    no derivatives.
    """

    matrix: Array  # (..., n, n)
    value: Array  # (...,) determinant, or Pfaffian of a skew matrix
    inverse: Array  # (..., n, n)
    condition: Array  # (...,) estimated condition number, infinite without an inverse
    scale: Array  # (...,) magnitude against which a singular value counts as small
    skew: bool = field(metadata={"static": True})
    offdiag: bool = field(metadata={"static": True})

    def well_conditioned(self, degree: int = 1) -> Array:
        r"""True where the inverse serves for polynomials $p$ of this degree in `minor_sum`.

        Large terms cancel in $\det(M)\,p(M^{-1})$, which costs a factor $\kappa^{\mathrm{degree} - 1}$ in
        accuracy at condition number $\kappa$, and another $\kappa$ for each derivative. The bound leaves
        12 digits to the value, and to the second derivative at least 4, in double precision. In single
        precision they are 5 and 1.
        """
        double = self.condition.dtype == jnp.float64
        return self.condition < (1e4 if double else 1e2) ** (1 / max(degree - 1, 1))

    def refine(self, value: Array) -> Array:
        """The determinant of the elimination, with the derivatives of `value`, the same from `minor_sum`.

        Extrapolation gives a small determinant to the same absolute, but not relative, accuracy.
        """
        return value + lax.stop_gradient(self.value - value)


def factorize(
    M: Array, *, skew: bool = False, offdiag: bool = False, scale: Array | float | None = None
) -> Factors:
    r"""Factorize matrices `(..., n, n)` once for any number of calls of `minor_sum`.

    With `skew=True` they are skew, of even size. If their diagonal blocks of half the size may vanish,
    as for real paired states, `offdiag=True` tests this at run time. Where it holds for the whole batch,
    everything follows from the off-diagonal block, at the cost of a second program to compile.

    `scale` is the size of a typical matrix of this kind. It matters where all singular values are small
    at once, as for two orbitals that are orthogonal to two others, and it defaults to the size of `M`
    itself.
    """
    real = jnp.finfo(M.dtype).dtype
    size = _row_norm(M) if scale is None else jnp.maximum(_row_norm(M), scale)
    size = lax.stop_gradient(size).astype(real)
    if M.shape[-1] == 0:
        return Factors(M, jnp.ones(M.shape[:-2], M.dtype), M, jnp.zeros_like(size), size, skew, offdiag)
    value, inverse = _invert(M, skew, offdiag)
    condition = size * _row_norm(inverse)
    # An elimination that meets a zero pivot returns a zero inverse, or one that is not finite.
    exists = jnp.isfinite(value) & jnp.isfinite(condition) & (condition > 0)
    factors = Factors(M, value, inverse, jnp.where(exists, condition, jnp.inf), size, skew, offdiag)
    value = jnp.where(jnp.isfinite(value), value, 0)
    inverse = jnp.where(factors.well_conditioned()[..., None, None], inverse, 0)
    value, inverse = _differentiable(M, value, inverse, skew)
    return replace(factors, value=value, inverse=inverse)


def minor_sum(factors: Factors, contract, *args: Any, ndims: tuple = (), degree: int) -> Any:
    r"""Evaluate $\det(M)\,p(M^{-1})$ at every rank of $M$, where it is a sum of minors of $M$.

    By Jacobi's identity $\det M$ times a minor of $M^{-1}$ is the complementary minor of $M$, so
    that the product is finite for linear combinations $p$ of such minors. For skew matrices, read
    Pfaffian for determinant and sub-Pfaffian for minor.

    `contract(value, inverse, *args)` returns the product, an array or a PyTree of arrays, from a
    determinant and an inverse with any leading batch axes. `args` are arrays, or PyTrees of them,
    whose ranks without batch axes `ndims` gives as in `run_batched`. `degree` is that of $p$.
    Call this inside `jax.jit`, since the conditionals are compiled for each `contract`.

    Derivatives also need those of `contract`, at an inverse of which any minor can vanish. Polynomials
    in the entries, `pf_small` and `det_smooth` have them at every order, while `jnp.linalg.det` can be
    wrong at a singular matrix from the second derivative on.

    Where the inverse is accurate enough, it enters `contract` directly. For the other batch entries,
    $M$ is shifted along a matrix $X$ of rank $r$ which lifts the small singular values. At any $M$
    and $X$, $\det(M + zX)\,p((M + zX)^{-1})$ is a polynomial in $z$ of degree $r$, or $r/2$ for the
    Pfaffian. It is evaluated at a few points where the inverse is accurate, and extrapolated to
    $z = 0$. This is an identity in $M$ and `args`, hence right in derivatives as well.
    """
    values = contract(factors.value, factors.inverse, *args)
    if factors.matrix.shape[-1] == 0:
        return values
    leaves, ranks = jax.tree.leaves(args), jax.tree.leaves(ndims)
    batch = jnp.broadcast_shapes(
        factors.value.shape, *(x.shape[: x.ndim - n] for x, n in zip(leaves, ranks, strict=True))
    )
    flagged = jnp.broadcast_to(~factors.well_conditioned(degree), batch)

    def singular(M, scale, *args):
        def with_args(value, inverse):
            return contract(value, inverse, *args)

        return _extrapolate(M, scale, with_args, degree, skew=factors.skew, offdiag=factors.offdiag)

    return replace_flagged(
        flagged, values, singular, factors.matrix, factors.scale, *args, ndims=(2, 0, *ndims)
    )


def _smallest_singular(m: Array, count: int | None) -> tuple[Array, Array]:
    r"""Singular values of matrices `(..., n, n)` in ascending order, and their right singular vectors.

    A `count` limits them to that many, by two steps of inverse iteration with $m^\dagger m + \epsilon^2$
    from random columns. The shift is above the rounding errors of the product, and the values found are
    accurate if they are separated from the next ones or larger than about $10^{-6}$ ($10^{-2}$ in single
    precision) times the size of $m$.
    """
    if count is not None:
        n = m.shape[-1]
        square = m.conj().mT @ m
        largest = jnp.max(jnp.diagonal(square, axis1=-2, axis2=-1).real, axis=-1)
        shift = 10 * n * jnp.finfo(m.dtype).eps * largest[..., None, None] * jnp.eye(n, dtype=m.dtype)
        factor = jnp.linalg.cholesky(square + shift), True  # lower triangular
        start = np.random.default_rng(0).normal(size=(n, count))
        basis = jnp.broadcast_to(jnp.asarray(start, m.dtype), (*m.shape[:-1], count))
        for _ in range(2):
            basis = jnp.linalg.qr(jax.scipy.linalg.cho_solve(factor, basis))[0]
        m = m @ basis
    # Singular vectors from eigh, which stays fast for batches on a GPU, where the SVD of more than
    # 32 rows runs one matrix after the other.
    square, vectors = eigh(m.conj().mT @ m)
    return jnp.sqrt(jnp.maximum(square, 0)), vectors if count is None else basis @ vectors


def _lift(M: Array, scale: Array, resolved: int, skew: bool, offdiag: bool = False) -> tuple[Array, Array]:
    r"""Return $X$, such that $M + zX$ has no small singular value for $1/2 \le |z| \le 3/2$, and its rank.

    For a skew $M$, $X$ is skew, its singular values come in equal pairs, and the number of pairs is
    returned in place of the rank. Small are the values below a quarter of a level: the smallest value
    after the first `resolved`, but not below $10^{-6}$ ($10^{-2}$ in single precision) times `scale` nor
    above `scale`, or `scale` if there are no more than these.
    """
    n = M.shape[-1]
    if offdiag:
        def from_block(M):
            X, rank = _lift(M[..., : n // 2, n // 2 :], scale, resolved, skew=False)
            return _from_offdiag(X), rank

        return lax.cond(_is_offdiag(M), from_block, lambda M: _lift(M, scale, resolved, skew=True), M)

    unit = jnp.where(scale == 0, 1, scale)[..., None, None]
    m = M / unit

    def lift(count):
        s, right = _smallest_singular(m, count)
        if skew:
            s = s[..., 1::2]
        level = jnp.ones_like(s[..., 0])
        if s.shape[-1] > resolved:
            # The floor is well above the error of s, the square root of the rounding error.
            level = jnp.clip(s[..., resolved], 1e-6 if s.dtype == jnp.float64 else 1e-2, 1)
        small = s < level[..., None] / 4
        if skew:
            # M = V^* T V^dagger with T made of 2 x 2 blocks, for the right singular vectors V.
            block = jnp.kron(jnp.eye(s.shape[-1]), jnp.array([[0.0, 1.0], [-1.0, 0.0]])).astype(M.dtype)
            X = (right.conj() * jnp.repeat(small, 2, axis=-1)[..., None, :]) @ block @ right.conj().mT
            X = (X - X.mT) / 2
        else:
            left = _smallest_singular(m.conj().mT, count)[1]
            X = (left * small[..., None, :]) @ right.conj().mT
        return X * (level[..., None, None] * unit), jnp.count_nonzero(small, axis=-1)

    count = (resolved + 3) * (2 if skew else 1)
    if n <= 4 * count:
        return lift(None)
    X, rank = lift(count)
    # All singular vectors are needed if more than `resolved` values are small, or if the iteration failed.
    found = (rank <= resolved) & jnp.all(jnp.isfinite(X), axis=(-2, -1))
    return lax.cond(every_entry(found), lambda: (X, rank), lambda: lift(None))


def _extrapolate(M: Array, scale: Array, contract, degree: int, *, skew: bool, offdiag: bool) -> Any:
    r"""Evaluate `contract(value, inverse)` of `minor_sum` by extrapolation from $M + zX$ to $z = 0$.

    The mean over $\pm z$ is a polynomial in $z^2 = 5/4 + x$ of at most half the rank of $X$. It is
    interpolated at $k$ Chebyshev nodes in $x$ and read off at $x = -5/4$, with weights whose moduli
    add up to at most $2^{k-1}$.
    """
    # The m-th derivative divides by at most degree + m singular values. Beyond the number resolved
    # here, X lifts the values to 1e-6 (1e-2 in single precision), and what the nodes miss is of the
    # power 5 - m of that.
    resolved = degree + 4
    X, rank = keep(_lift(lax.stop_gradient(M), scale, resolved, skew, offdiag))
    most = resolved // 2 + 1
    k = jnp.minimum(rank // 2 + 1, most)
    # One row per node. All values depend on the rank and so vary over the same devices as M: inside
    # jax.shard_map, jax.vmap cannot batch a conditional that uses a constant.
    j = jnp.arange(most).reshape((most,) + (1,) * k.ndim)
    angle = jnp.pi * (j + 0.5) / k
    z2 = 1.25 + jnp.cos(angle)
    sign = jnp.where((k + j) % 2, 1.0, -1.0)
    weight = jnp.where(j < k, sign * (2.0**k + 0.5**k) * jnp.sin(angle) / (4 * k * z2), 0)
    # The nodes are found in the default precision, which may be higher than that of M.
    weight, z = (x.astype(jnp.finfo(M.dtype).dtype) for x in (weight, jnp.sqrt(z2)))

    def term(weight, z):
        def at(z):
            shifted = M + z[..., None, None] * X
            return contract(*_differentiable(shifted, *_invert(shifted, skew, offdiag), skew))

        def weighted(f):
            return weight.reshape(weight.shape + (1,) * (f.ndim - 1 - weight.ndim)) * (f[0] + f[1])

        return jax.tree.map(weighted, jax.vmap(at)(jnp.stack([z, -z])))

    def add(total, node):
        needed, weight, z = node
        # The weights of the nodes that an entry does not need are zero.
        return lax.cond(any_entry(needed), lambda: jax.tree.map(jnp.add, total, term(weight, z)), lambda: total), None

    zero = jax.tree.map(jnp.zeros_like, jax.eval_shape(term, weight[0], z[0]))
    return lax.scan(add, zero, (jnp.arange(most) < jnp.max(k), weight, z))[0]


def adjugate(factors: Factors) -> tuple[Array, Array]:
    r"""Determinant and adjugate $\det(M) M^{-1}$ at every rank, or the same with the Pfaffian."""
    value, adj = minor_sum(
        factors, lambda value, inverse: (value, value[..., None, None] * inverse), degree=1
    )
    return factors.refine(value), adj


# ---------------------------------------------------------------------------
# Pfaffians and determinants with derivatives at every rank
# ---------------------------------------------------------------------------


@jax.jit
def _pf_offdiag(A: Array) -> Array:
    """Pfaffian, from a determinant of half the size if the diagonal blocks vanish."""
    m = A.shape[-1] // 2
    return lax.cond(
        _is_offdiag(A), lambda A: _offdiag_sign(m) * _fermix_det(A[..., :m, m:]), _raw_pf, A
    )


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _pf(A: Array, offdiag: bool) -> Array:
    return _pf_offdiag(A) if offdiag else _raw_pf(A)


@_pf.defjvp
def _pf_jvp(offdiag, primals, tangents):
    (A,), (dA,) = primals, tangents
    value, G = pf_and_adjugate(A, offdiag=offdiag)
    # d Pf = ½ tr(G^T dA): each independent entry appears twice in a skew dA.
    return value, jnp.sum(G.mT * dA, axis=(-2, -1)) / 2


@functools.partial(jax.jit, static_argnames="offdiag")
def pf_and_adjugate(A: Array, *, offdiag: bool = False) -> tuple[Array, Array]:
    r"""Return $(\mathrm{Pf}(A), G(A))$ for skew matrices `(..., n, n)`, of which the upper triangle is read.

    $G(A) = \mathrm{Pf}(A)\, A^{-1}$ satisfies $d\mathrm{Pf}(A) = \frac{1}{2}\mathrm{tr}(G(A)^{\mathsf{T}} dA)$.
    Its entries are sub-Pfaffians, so that it is finite and smooth also where $\mathrm{Pf}(A) = 0$.
    `offdiag` is that of `factorize`.
    """
    n = A.shape[-1]
    if n % 2:
        return jnp.zeros(A.shape[:-2], A.dtype), jnp.zeros(A.shape, A.dtype)
    upper = jnp.triu(A, 1)
    return adjugate(factorize(upper - upper.mT, skew=True, offdiag=offdiag))


def pf(A: Array, *, offdiag: bool = False) -> Array:
    r"""Return $\mathrm{Pf}(A)$ of the skew matrix whose strict upper triangle is that of `A`.

    `A` has shape `(..., n, n)`; the lower triangle and diagonal are not read, so
    derivatives are with respect to the upper entries. Odd $n$ gives zero and
    $n = 0$ gives one. Real and complex (not Hermitian) matrices are supported;
    there is no conjugation. Derivatives hold at any rank. `offdiag` is that of `factorize`.
    """
    n = A.shape[-1]
    if n % 2:
        return jnp.zeros(A.shape[:-2], A.dtype)
    if n <= 4:  # for accurate derivatives, as in `det_smooth`
        return pf_small(A)
    upper = jnp.triu(A, 1)
    return _pf(upper - upper.mT, offdiag)


@jax.jit
def det_and_adjugate(M: Array) -> tuple[Array, Array]:
    r"""Return $(\det M, \mathrm{adj}\, M)$ for matrices `(..., n, n)`.

    $\mathrm{adj}(M) = \det(M)\, M^{-1}$ satisfies $M\, \mathrm{adj}(M) = (\det M) I$ and
    $d\det(M) = \mathrm{tr}(\mathrm{adj}(M)\, dM)$. Its entries are cofactors, so that it is finite and
    smooth also where $\det M = 0$.
    """
    return adjugate(factorize(M))


@jax.custom_jvp
def _det(M: Array) -> Array:
    return _fermix_det(M)


@_det.defjvp
def _det_jvp(primals, tangents):
    (M,), (dM,) = primals, tangents
    det_M, adj_M = det_and_adjugate(M)
    return det_M, jnp.sum(adj_M.mT * dM, axis=(-2, -1))


def det_smooth(M: Array) -> Array:
    r"""Determinant of matrices `(..., n, n)`, with derivatives that hold at any rank."""
    n = M.shape[-1]
    if n == 0:
        return jnp.ones(M.shape[:-2], dtype=M.dtype)
    # The k-th derivative of `_det` holds terms of the power n - k of the entries, which cancel for k > n.
    # Where all entries are tiny this leaves large rounding errors, so the smallest sizes are polynomials.
    if n == 1:
        return M[..., 0, 0]
    if n == 2:
        return M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
    return _det(M)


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
