r"""Signed overlaps $\langle \mathrm{bra} | \mathrm{ket} \rangle$ in fixed phase charts for pure fermionic Gaussians.

A covariance matrix determines a Gaussian state up to a global phase; no phase
is inferred from $\Gamma_f$ or $\Gamma_m$. For additional ket phases
$\theta_1, \theta_2$, multiply the result by $\exp\!\big(i(\theta_2 - \theta_1)\big)$.
Leading batch axes broadcast.

Raw signed overlaps (`slater_overlap`, `slater_gram`, `bipartite_thouless_overlap`, `thouless_overlap`)
route through `pfaffian.det_smooth` and `pfaffian.pf` (`fermix` on well-conditioned
matrices with exact division-free fallbacks at singular cross matrices), keeping
0th, 1st, and 2nd derivatives smooth and exact through exact nodal zeros.
`thouless_slog_overlap` targets extreme scales via `slogpf` and does not
support derivatives at exact zero where $\ln|\langle F | G \rangle|$ diverges.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from ..geometry.tangent import qr_orthonormalize
from . import pfaffian


def _as_inexact(x: Array) -> Array:
    arr = jnp.asarray(x)
    if not jnp.issubdtype(arr.dtype, jnp.inexact):
        return arr.astype(jnp.asarray(0.0).dtype)
    return arr


def slater_overlap(X: Array, Y: Array) -> Array:
    r"""Return $\langle X | Y \rangle$ for ordered orbital columns of shape `(..., modes, occupied)`.

    $|X\rangle = d_1^\dagger \cdots d_n^\dagger |0\rangle$ with
    $d_j^\dagger = \sum_i X_{ij} c_i^\dagger$. Different particle counts give zero.
    Orthonormal columns give normalized states; no rephasing or normalization is
    applied. Replacing $Y$ by $Y U$ multiplies $\langle X | Y \rangle$ by $\det U$.

    Routes through `pfaffian.det_smooth(X.conj().mT @ Y)` so raw overlaps and
    their 1st and 2nd derivatives stay smooth and exact even at singular cross
    matrices (real and complex, including rank deficiency $\ge 2$).
    """
    X = _as_inexact(X)
    Y = _as_inexact(Y)
    if X.shape[-2] != Y.shape[-2]:
        raise ValueError("Slater frames must use the same mode space")
    if X.shape[-1] != Y.shape[-1]:
        batch = jnp.broadcast_shapes(X.shape[:-2], Y.shape[:-2])
        return jnp.zeros(batch, dtype=jnp.result_type(X, Y))
    return pfaffian.det_smooth(X.conj().mT @ Y)


@partial(jax.jit, static_argnames="batch_size")
def slater_gram(X: Array, Y: Array | None = None, *, batch_size: int | None = None) -> Array:
    r"""Return the matrix $S_{ab} = \langle X_a | Y_b \rangle$ for stacks of orbital frames.

    `X` has shape `(M_X, modes, occupied)` and `Y` (default `X`) has shape
    `(M_Y, modes, occupied)`; the result has shape `(M_X, M_Y)`. All cross matrices
    $X_a^\dagger Y_b$ come from one matrix product and their determinants from
    `slater_overlap`, so derivatives stay exact through orthogonal pairs.
    `batch_size` evaluates that many rows at a time, bounding memory at
    `batch_size * M_Y * occupied**2` entries for long stacks.
    """
    X = _as_inexact(X)
    Y = X if Y is None else _as_inexact(Y)
    if X.ndim != 3 or Y.ndim != 3:
        raise ValueError("Slater stacks must have shape (branches, modes, occupied)")
    if X.shape[-2] != Y.shape[-2]:
        raise ValueError("Slater frames must use the same mode space")
    if X.shape[-1] != Y.shape[-1]:
        return jnp.zeros((X.shape[0], Y.shape[0]), dtype=jnp.result_type(X, Y))
    if batch_size is not None:
        return jax.lax.map(lambda x: slater_overlap(x, Y), X, batch_size=batch_size)
    return pfaffian.det_smooth(jnp.einsum("aik,bil->abkl", X.conj(), Y))


def _pair_frame(F: Array) -> Array:
    # Normalize the columns of [F; I] by QR, retaining the phase of det R
    # so the identity minor (vacuum amplitude) stays positive.
    F = _as_inexact(F)
    n = F.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n, dtype=F.dtype), (*F.shape[:-2], n, n))
    return qr_orthonormalize(jnp.concatenate((F, eye), axis=-2))


def slog_minor(A: Array, rows: Array, columns: Array) -> tuple[Array, Array]:
    r"""Return $(\mathrm{phase},\ln|\det A_{IJ}|)$ for the occupied `rows` $I$ and `columns` $J$ of one square matrix.

    The occupations are arrays of zeros and ones. Their number may vary between
    calls of one compiled function; different numbers give $(0,-\infty)$.
    """
    rows, columns = rows.astype(bool), columns.astype(bool)
    inside = jnp.arange(rows.size) < jnp.sum(rows)
    minor = A[jnp.argsort(~rows, stable=True)][:, jnp.argsort(~columns, stable=True)]
    # Ones on the rest of the diagonal keep the shape fixed.
    phase, logabs = jnp.linalg.slogdet(jnp.where(inside[:, None] & inside, minor, jnp.eye(rows.size, dtype=A.dtype)))
    equal = jnp.sum(rows) == jnp.sum(columns)
    return jnp.where(equal, phase, 0), jnp.where(equal, logabs, -jnp.inf)


def thermal_minor(filled: Array, empty: Array, rows: Array, columns: Array) -> Array:
    r"""Matrix $M$ with $\det M=\langle I|\rho|J\rangle$ for free fermions in the normalized state $\rho\propto e^{-c^\dagger hc}$.

    `filled` is $(1+e^{h})^{-1}$ and `empty` is $(1+e^{-h})^{-1}$; `rows` $I$ and `columns` $J$
    are occupations with the same number of ones, which may vary between calls of one compiled
    function. Column $k$ of $M$ is that of `empty` if $k\notin I$, and otherwise the column of
    `filled` for the corresponding element of $J$. Unlike a minor of $e^{-h}$, it stays
    bounded at low temperature, with an absolute error at the level of roundoff.
    """
    rows = rows.astype(bool)
    occupied = jnp.argsort(~columns.astype(bool), stable=True)
    partner = occupied[jnp.maximum(jnp.cumsum(rows) - 1, 0)]
    return jnp.where(rows, filled[:, partner], empty)


def bipartite_thouless_overlap(F: Array, G: Array) -> Array:
    r"""Return $\langle F | G \rangle$ for normalized pair states with positive vacuum amplitude.

    $|F\rangle \propto \exp\!\big(\sum_{ij} F_{ij} c^\dagger_{\downarrow i} c^\dagger_{\uparrow j}\big) |0\rangle$.
    Pass the finite `(..., N_down, N_up)` cross block `F` for states paired
    across the same two disjoint blocks (for full skew-symmetric pair matrices,
    use `thouless_overlap`).

    By Cauchy–Binet the unnormalized overlap is $\det(I + F^\dagger G)$: the signs of
    reordering paired creators cancel between matching minors. This is the Slater
    overlap of $\begin{pmatrix} F \\ I \end{pmatrix}$ and $\begin{pmatrix} G \\ I \end{pmatrix}$
    before column orthonormalization. Routing through `slater_overlap` preserves
    smooth, exact 1st and 2nd derivatives through singular cross blocks.
    """
    if F.shape[-2:] != G.shape[-2:]:
        raise ValueError("Thouless pair blocks must have matching mode dimensions")
    return slater_overlap(_pair_frame(F), _pair_frame(G))


def _log_norm(F: Array) -> Array:
    r"""Log ket norm from reduced QR of $\begin{pmatrix} F \\ I \end{pmatrix}$, without forming $F^\dagger F$."""
    n = F.shape[-1]
    if n == 0:
        return jnp.zeros(F.shape[:-2], dtype=F.real.dtype)
    identity = jnp.broadcast_to(jnp.eye(n, dtype=F.dtype), F.shape)
    R = jnp.linalg.qr(jnp.concatenate((F, identity), axis=-2), mode="r")
    return 0.5 * jnp.log(jnp.abs(jnp.linalg.diagonal(R))).sum(axis=-1)


def _prepare_thouless_matrix(F: Array, G: Array) -> tuple[Array, Array, int]:
    """Validate shapes, skew-symmetrize `(F, G)`, compute QR log norms, and form the Robledo skew block."""
    F = jnp.asarray(F)
    G = jnp.asarray(G)
    if F.ndim < 2 or F.shape[-2] != F.shape[-1] or F.shape[-2:] != G.shape[-2:]:
        raise ValueError("expected matching square Thouless pair matrices")
    n = F.shape[-1]
    dtype = jnp.result_type(F, G, 1.0)
    # Mirror one triangle so even roundoff in the other cannot break skewness.
    F, G = jnp.triu(F.astype(dtype), 1), jnp.triu(G.astype(dtype), 1)
    F, G = F - F.mT, G - G.mT
    # Normalize each input batch before broadcasting across its partner.
    log_norm = _log_norm(F) + _log_norm(G)
    F, G, eye = jnp.broadcast_arrays(F, G, jnp.eye(n, dtype=dtype))
    matrix = jnp.block([[G, -eye], [eye, -F.conj()]])
    return matrix, log_norm, n


def thouless_slog_overlap(F: Array, G: Array) -> tuple[Array, Array]:
    r"""Return $(\mathrm{phase}, \ln|\langle F | G \rangle|)$ for the normalized states of `thouless_overlap`.

    Pass full skew pair matrices of shape `(..., n, n)`. For a nonzero
    overlap the phase has unit modulus; zero gives $(0, -\infty)$. Uses Fermix's
    signed log-Pfaffian (`slogpf`) for extreme-scale underflow protection.

    .. warning::
       **Unsupported derivative regime:** log-magnitude derivatives of
       `thouless_slog_overlap` are **unsupported at exact zero overlaps**
       (singular cross matrices), where $\ln|\langle F | G \rangle| = -\infty$
       diverges. Use `thouless_overlap` for smooth raw 1st and 2nd derivatives
       through exact nodal zeros.

    Robledo's unnormalized overlap is
    $(-1)^{n(n+1)/2} \mathrm{Pf}\!\begin{pmatrix} G & -I \\ I & -F^* \end{pmatrix}$,
    with $*$ denoting elementwise conjugation. The prefactor is the vacuum Pfaffian
    itself. Use one Pfaffian and subtract the two log norms from QR before
    exponentiating, without forming large norms or choosing a square-root branch.
    Work is $O(n^3)$, storage $O(n^2)$.
    """
    matrix, log_norm, n = _prepare_thouless_matrix(F, G)
    phase, logabs = pfaffian.slogpf(matrix, skew_symmetrize=False)
    return (-1) ** (n * (n + 1) // 2) * phase, logabs - log_norm


def thouless_overlap(F: Array, G: Array) -> Array:
    r"""Return the signed, normalized even Thouless overlap $\langle F | G \rangle$.

    $|F\rangle = \det(I + F^\dagger F)^{-1/4} \exp\!\big(\tfrac{1}{2} \sum_{ij} F_{ij} c_i^\dagger c_j^\dagger\big) |0\rangle$,
    with positive vacuum amplitude. `F` and `G` are finite real or complex skew-symmetric
    matrices ($F^{\mathsf{T}} = -F$; transpose without conjugation) of shape `(..., n, n)` in the same
    mode order. Only the strict upper triangles are read. Batch axes broadcast; $n$
    need not be even.

    Evaluated via `pfaffian.pf` scaled by $\exp(-\ln\|F\| - \ln\|G\|)$ using QR
    norms, preserving exact phase and smooth, exact 1st and 2nd derivatives
    through exact zero overlaps (singular cross matrices, real and complex).
    Use `thouless_slog_overlap` only to retain tiny nonsingular magnitudes in
    the floating-point underflow regime.
    """
    matrix, log_norm, n = _prepare_thouless_matrix(F, G)
    sign = (-1) ** (n * (n + 1) // 2)
    return sign * jnp.exp(-log_norm) * pfaffian.pf(matrix)
