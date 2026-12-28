r"""Non-Kähler tangent geometry $(g, \omega)$, safe degenerate SVD/`eigh` AD, and whitened solves.

Conventions match `NOTATION.md` and `2004.01015`:

- Gram matrix of projectively centered real tangents:
  $2 \langle V_\mu | V_\nu \rangle = g_{\mu\nu} + i \omega_{\mu\nu}$.
- Metric mobility $N = g^{+}$ and complex structure $J = -N \omega$, so that
  $i |V_\nu\rangle = |V_\mu\rangle J^\mu{}_\nu$ on a Kähler manifold and singular
  values $c_k \in [0, 1]$ of $g^{-1/2} \omega g^{-1/2}$ appear in degenerate pairs.
- Because skew singular values always come in degenerate pairs, raw JAX `svd`
  divides by $s_i - s_j = 0$ under differentiation. This module provides a
  safe-inverse `custom_jvp` (`safe_svd`, linear in tangents and forward/reverse-AD
  safe), a Golub–Pereyra constant-rank `custom_jvp` for masked symmetric and
  symplectic solves, and a Daleckii–Krein divided-difference `custom_jvp`
  (`symmetric_function`) for degenerate Hermitian matrix functions.
"""

from dataclasses import dataclass
from functools import partial
import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.flatten_util import ravel_pytree

from .._jit import any_entry, every_entry


def real_chart(state):
    """Return real coordinates of all leaves and the inverse map to the PyTree.

    A complex leaf contributes its real part followed by its imaginary part.
    """
    leaves, treedef = jax.tree.flatten(state)
    complex_leaf = [jnp.iscomplexobj(x) for x in leaves]
    parts = [(x.real, x.imag) if c else (x,) for x, c in zip(leaves, complex_leaf)]
    flat, unravel = ravel_pytree(parts)

    def restore(x):
        return treedef.unflatten(
            [p[0] + 1j * p[1] if c else p[0] for p, c in zip(unravel(x), complex_leaf)]
        )

    return flat, restore


DEFAULT_SVD_EPS = 1e-12


def _safe_inverse(x: Array, eps: float = DEFAULT_SVD_EPS) -> Array:
    r"""Regularized reciprocal $x / (x^2 + \varepsilon)$ that vanishes smoothly at $x = 0$."""
    return x / (x * x + eps)


@partial(jax.custom_jvp, nondiff_argnums=(1,))
@jax.jit
def safe_svd(A: Array, epsilon: float = DEFAULT_SVD_EPS) -> tuple[Array, Array, Array]:
    r"""Degeneracy-safe SVD with linear-in-tangent `custom_jvp` (forward- and reverse-AD safe).

    Avoids NaN derivatives on paired skew-symmetric singular values and zero
    singular values by replacing $1/(s_j - s_i)$ and $1/s_i$ with safe reciprocals.

    For a nonfinite decomposition retry the same input with QR iteration.
    In particular, equal singular values in Slater overlaps can defeat
    divide-and-conquer iteration even for a nonsingular matrix.
    """
    factors = tuple(jnp.linalg.svd(A, full_matrices=False))
    u, s, vh = factors
    finite = jnp.isfinite(s).all() & jnp.isfinite(u).all() & jnp.isfinite(vh).all()

    def retry(x):
        again = jax.lax.linalg.svd(
            x, full_matrices=False, algorithm=jax.lax.linalg.SvdAlgorithm.QR
        )
        return jax.tree.map(lambda new, old: jnp.where(finite, old, new), again, factors)

    return jax.lax.cond(every_entry(finite), lambda _: factors, retry, A)


def svd_tangent(
    A: Array, dA: Array, factors: tuple[Array, Array, Array], epsilon: float = DEFAULT_SVD_EPS
) -> tuple[Array, Array, Array]:
    r"""First-order SVD tangent `(dU, dS, dVh)`, linear in $\mathrm{d}A$ for reverse-mode transposition."""
    if A.ndim > 2:
        return jax.vmap(partial(svd_tangent, epsilon=epsilon))(A, dA, factors)
    U, S, Vh = factors
    Uh = U.conj().T
    V = Vh.conj().T
    s = S.astype(A.dtype)

    dP = Uh @ dA @ V
    dPh = dP.conj().T
    dS = jnp.diagonal(dP).real

    gap = _safe_inverse(S[None, :] - S[:, None], epsilon)
    gap = (gap * _safe_inverse(S[None, :] + S[:, None], epsilon)).astype(A.dtype)
    s_inv = _safe_inverse(S, epsilon).astype(A.dtype)

    phase = jnp.diagonal(dP - dPh) * s_inv * 0.5
    dU = U @ (gap * (dP * s + s[:, None] * dPh) + jnp.diag(phase))
    dV = V @ (gap * (s[:, None] * dP + dPh * s))

    dAV = dA @ V
    dU = dU + (dAV - U @ (Uh @ dAV)) * s_inv
    dAhU = dA.conj().T @ U
    dV = dV + (dAhU - V @ (Vh @ dAhU)) * s_inv
    return dU, dS, dV.conj().T


@safe_svd.defjvp
def _safe_svd_jvp(epsilon, primals, tangents):
    (A,), (dA,) = primals, tangents
    factors = safe_svd(A, epsilon)
    return factors, svd_tangent(A, dA, factors, epsilon)


def qr_orthonormalize(X: Array) -> Array:
    r"""Phase-stabilized reduced QR orthonormalization supporting leading batch axes `(..., N, K)`."""
    if X.shape[-1] == 0:
        return X
    Q, R = jnp.linalg.qr(X, mode="reduced")
    d = jnp.linalg.diagonal(R)
    mag = jnp.abs(d)
    safe_mag = jnp.where(mag > 0, mag, jnp.ones_like(mag))
    phase = jnp.where(mag > 0, d / safe_mag, jnp.ones_like(d))
    return Q * phase[..., None, :]


@jax.custom_jvp
def _rotation_2x2(A: Array) -> tuple[Array, Array]:
    """Eigenvalues and Jacobi rotation of real symmetric 2×2 blocks, elementwise."""
    a, b, d = A[..., 0, 0], (A[..., 1, 0] + A[..., 0, 1]) / 2, A[..., 1, 1]
    mean, radius = (a + d) / 2, jnp.hypot((a - d) / 2, b)
    theta = jnp.arctan2(2 * b, a - d) / 2
    c, s = jnp.cos(theta), jnp.sin(theta)
    vectors = jnp.stack((jnp.stack((-s, c), -1), jnp.stack((c, s), -1)), -2)
    return jnp.stack((mean - radius, mean + radius), -1), vectors


@_rotation_2x2.defjvp
def _rotation_2x2_jvp(primals, tangents):
    return tuple(map(tuple, jax.jvp(jnp.linalg.eigh, primals, tangents)))


def _keep(A: Array, failed: Array, e: Array, U: Array) -> tuple[Array, Array]:
    return e, U


def _decompose_again(A: Array, failed: Array, e: Array, U: Array) -> tuple[Array, Array]:
    shift = 0.3 * jnp.max(jnp.abs(A), axis=(-2, -1), keepdims=True, initial=0)
    e2, U2 = jnp.linalg.eigh(A[..., ::-1, ::-1] - shift * jnp.eye(A.shape[-1], dtype=A.dtype))
    return (
        jnp.where(failed[..., None], e2 + shift[..., 0], e),
        jnp.where(failed[..., None, None], U2[..., ::-1, :], U),
    )


@jax.custom_jvp
def _eigh_repeated(A: Array) -> tuple[Array, Array]:
    """`jnp.linalg.eigh`, repeated in reversed order and with a shift for matrices that come back as NaN."""
    e, U = jnp.linalg.eigh(A)
    failed = jnp.isnan(e).any(axis=-1)
    return jax.lax.cond(any_entry(failed), _decompose_again, _keep, A, failed, e, U)


@_eigh_repeated.defjvp
def _eigh_repeated_jvp(primals, tangents):
    # The rule of `jnp.linalg.eigh`. Differentiating the first attempt would bring its NaN back.
    (A,), (dA,) = primals, tangents
    e, U = _eigh_repeated(A)
    dot = partial(jnp.matmul, precision="highest")
    dH = dot(dot(U.conj().mT, (dA + dA.conj().mT) / 2), U)
    eye = jnp.eye(A.shape[-1], dtype=e.dtype)
    factors = 1 / (e[..., None, :] - e[..., :, None] + eye) - eye
    return (e, U), (jnp.diagonal(dH, axis1=-2, axis2=-1).real, dot(U, factors * dH))


def eigh(A: Array) -> tuple[Array, Array]:
    r"""`jnp.linalg.eigh` without the NaN that it returns for some matrices on a GPU (JAX 0.12).

    - The eigenvalues of a zero matrix of more than 32 rows are NaN if the memory held NaN before,
      and a smaller matrix fails if all its entries are subnormal. Such a matrix is diagonalized
      after adding the identity, and its eigenvalues are returned as zero.
    - In single precision, a few matrices of more than 32 rows with groups of nearly equal levels
      fail, for example up to 8 in a million hopping matrices of a 12×12 lattice whose site energies
      are close to a checkerboard. They are decomposed again in reversed order and with a shift.

    V100, P100 and A100 cards behave alike. Every other matrix is passed on unchanged, and
    derivatives are those of `jnp.linalg.eigh`. Use this function in single precision, and wherever
    the matrix can vanish: a squeezing matrix at the vacuum, a generator at infinite temperature,
    the logarithm of the identity, or a sector without matrix elements.
    """
    A = jnp.asarray(A, jnp.result_type(A, 1.0))
    single = jnp.finfo(A.dtype).dtype == jnp.float32
    solve = _eigh_repeated if single and jax.default_backend() == "gpu" else jnp.linalg.eigh
    zero = jnp.all(jnp.abs(A) < jnp.finfo(A.dtype).tiny, axis=(-2, -1), keepdims=True)
    values, vectors = solve(jnp.where(zero, A + jnp.eye(A.shape[-1], dtype=A.dtype), A))
    return values - jax.lax.stop_gradient(jnp.where(zero[..., 0], values, 0)), vectors


# Orders of the diagonal Padé approximants of the exponential, with the 1-norms up to which they and their
# derivatives are exact to rounding in double precision (Al-Mohy and Higham, SIAM J. Matrix Anal. Appl.
# 30, 1639, 2009).
_PADE_NORMS = {3: 1.08e-2, 5: 2.00e-1, 7: 7.83e-1, 9: 1.78, 13: 4.74}
_dot = partial(jnp.matmul, precision="highest")


def _pade_parts(A: Array, order: int) -> tuple[Array, Array]:
    r"""Even and odd part of the polynomial $q$ in the Padé approximant $q(-A)^{-1} q(A)$ of $e^A$."""
    b = [float(math.perm(2 * order - k, order) // math.factorial(k)) for k in range(order + 1)]
    powers = [jnp.eye(A.shape[-1], dtype=A.dtype), _dot(A, A)]
    n_powers = 4 if order == 13 else order // 2 + 1  # the rest is a multiple of the last power
    while len(powers) < n_powers:
        powers.append(_dot(powers[-1], powers[1]))

    def polynomial(b):
        value = sum(c * P for c, P in zip(b, powers))
        if len(b) > n_powers:
            value = value + _dot(powers[-1], sum(c * P for c, P in zip(b[n_powers:], powers[1:])))
        return value

    return polynomial(b[::2]), _dot(A, polynomial(b[1::2]))


@jax.jit
def expm(A: Array) -> Array:
    r"""Matrix exponential of a batch `(..., n, n)`, from a Padé approximant with scaling and squaring.

    For a single matrix, `jax.scipy.linalg.expm` chooses one of five approximants and the number of
    squarings by the norm. For a batch, and under `jax.vmap`, it evaluates all five and squares
    sixteen times. Here the largest norm decides for the whole batch, while each matrix is scaled by
    its own norm. As in JAX, a matrix that needs more than sixteen squarings, of 1-norm above
    $3.1 \times 10^5$, gives NaN.
    """
    A = jnp.asarray(A, jnp.result_type(A, 1.0))
    norm = jax.lax.stop_gradient(jnp.max(jnp.sum(jnp.abs(A), axis=-2), axis=-1, initial=0))
    *bounds, largest = _PADE_NORMS.values()
    squarings = jnp.ceil(jnp.log2(jnp.maximum(norm / largest, 1)))[..., None, None]
    even, odd = jax.lax.switch(
        sum(any_entry(norm > bound) for bound in bounds),
        [partial(_pade_parts, order=order) for order in _PADE_NORMS],
        A / jnp.exp2(squarings),
    )

    def square(X, i):
        needed = i < squarings
        return jax.lax.cond(any_entry(needed), lambda: jnp.where(needed, _dot(X, X), X), lambda: X), None

    X = jax.lax.scan(square, jnp.linalg.solve(even - odd, even + odd), jnp.arange(16))[0]
    return jnp.where(squarings <= 16, X, jnp.nan)


def _eigh_fast(A: Array) -> tuple[Array, Array]:
    """`eigh`, using a closed-form Jacobi rotation for real symmetric 2×2 blocks."""
    return (_rotation_2x2 if (A.shape[-1] == 2 and jnp.isrealobj(A)) else eigh)(A)


def _divided_differences(values, gap, near, limit):
    difference = values[..., :, None] - values[..., None, :]
    return jnp.where(near, limit, difference / jnp.where(near, 1.0, gap))


def lowest_projector(A: Array, rank: int | Array) -> Array:
    r"""Orthogonal projector onto the lowest `rank` levels of a Hermitian matrix.

    The rank is a scalar integer between zero and the matrix dimension.
    Repeated eigenvalues within either subspace do not affect the derivative.
    In an eigenbasis of $A$ the first variation has entries
    $(p_i-p_j)\,\delta A_{ij}/(e_i-e_j)$ across the gap, where $p_i$ is
    the occupation of level $i$. It vanishes within each subspace.

    If the cut splits a degenerate eigenspace the projector is nonunique.
    The chosen eigenbasis is held fixed within an exact tie. There is no
    derivative of the ranked projector at such a cut.
    """
    # Keep the thin matrix product when the rank is known at trace time.
    cols = rank if isinstance(rank, int) else None
    return _lowest_projector(A, rank, cols)


def _project_columns(U, rank, cols):
    if cols is not None:
        V = U[..., :cols]
        return V @ V.conj().mT
    occupied = jnp.arange(U.shape[-1]) < rank
    return (U * occupied) @ U.conj().mT


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def _lowest_projector(A, rank, cols):
    _, U = eigh(A)
    return _project_columns(U, rank, cols)


@_lowest_projector.defjvp
def _lowest_projector_jvp(cols, primals, tangents):
    A, rank = primals
    dA, _ = tangents
    e, U = eigh(A)
    p = (jnp.arange(e.shape[-1]) < rank).astype(e.dtype)
    gap = e[..., :, None] - e[..., None, :]
    # An arbitrarily small nonzero gap can separate the two subspaces.
    # Only an exact tie can be dropped from the divided differences.
    factors = _divided_differences(p, gap, gap == 0, 0.0)
    dH = U.conj().mT @ (0.5 * (dA + dA.conj().mT)) @ U
    return _project_columns(U, rank, cols), U @ (factors * dH) @ U.conj().mT


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def symmetric_function(f, A: Array, *params):
    r"""Daleckii–Krein divided-difference `custom_jvp` for $f(A)$ on symmetric/Hermitian $A$.

    Stays finite and exact at degenerate eigenvalues (e.g., $\Gamma_f = I/2$,
    $\Gamma_b = 2I$) where raw `eigh` eigenvector derivatives diverge as
    $1/(e_i - e_j)$. Returns `(eigvals, f_of_A)` where `f(e, *params)` acts
    elementwise on `e`.
    """
    A_sym = 0.5 * (A + A.conj().mT)
    e, U = _eigh_fast(A_sym)
    return e, jax.tree.map(lambda y: (U * y[..., None, :]) @ U.conj().mT, f(e, *params))


@symmetric_function.defjvp
def _symmetric_function_jvp(f, primals, tangents):
    A, *params = primals
    dA, *dparams = tangents
    A_sym = 0.5 * (A + A.conj().mT)
    dA_sym = 0.5 * (dA + dA.conj().mT)
    e, U = _eigh_fast(A_sym)
    y, dy = jax.jvp(lambda *p: f(e, *p), tuple(params), tuple(dparams))

    a, b = e[..., :, None], e[..., None, :]
    scale = jnp.maximum(jnp.abs(a), jnp.abs(b))
    eps = jnp.finfo(e.dtype).eps
    # A degenerate level at zero comes out as noise of size eps * |A|, whose relative gaps are large.
    noise = 10 * eps * jnp.max(jnp.abs(e), axis=-1)[..., None, None]
    near = jnp.abs(a - b) <= jnp.maximum(eps ** (1.0 / 3.0) * scale, noise)
    mid = 0.5 * (a + b)
    _, limit = jax.jvp(lambda x: f(x, *params), (mid,), (jnp.ones_like(mid),))
    dH = U.conj().mT @ dA_sym @ U

    def tangent_one(yi, dyi, lim):
        dY = _divided_differences(yi, a - b, near, lim) * dH
        return (U @ dY + U * dyi[..., None, :]) @ U.conj().mT

    primal = (e, jax.tree.map(lambda yi: (U * yi[..., None, :]) @ U.conj().mT, y))
    tang = (
        jnp.diagonal(dH, axis1=-2, axis2=-1).real,
        jax.tree.map(tangent_one, y, dy, limit),
    )
    return primal, tang


def tikhonov_inverse(evals: Array, reg: float) -> Array:
    r"""Regularized inverse $\lambda/(\lambda^2+\varepsilon^2)$ of the eigenvalues of a metric.

    Here $\varepsilon$ is `reg` times the larger of one and the largest eigenvalue. Negative
    eigenvalues, from roundoff or a truncated metric, give zero. `reg` must be positive.
    """
    rdtype = evals.dtype
    g_scale = jnp.maximum(jnp.max(evals), jnp.asarray(1.0, dtype=rdtype))
    eps = jnp.asarray(reg, dtype=rdtype) * g_scale
    lam = jnp.maximum(evals, jnp.asarray(0.0, dtype=rdtype))
    big = lam > eps
    safe_lam = jnp.where(big, lam, eps)
    inv_r = eps / safe_lam
    r = lam / eps
    return jnp.where(
        big,
        1.0 / (safe_lam * (1.0 + inv_r * inv_r)),
        (r / (r * r + 1.0)) / eps,
    )


def tikhonov_solve(g: Array, rhs: Array, reg: float) -> Array:
    r"""Solve $gx=b$ for a symmetric positive semidefinite metric and a vector $b$ with `tikhonov_inverse`."""
    evals, V = eigh(g)
    return V @ (tikhonov_inverse(evals, reg) * (V.T @ rhs))


def _sym_pinv(A: Array, rtol: float) -> Array:
    A_sym = 0.5 * (A + A.T)
    evals, evecs = eigh(A_sym)
    g_max = jnp.max(evals, initial=0.0)
    mask = evals > rtol * jnp.maximum(g_max, 1.0)
    safe = jnp.where(mask, evals, 1.0)
    inv_e = jnp.where(mask, 1.0 / safe, 0.0)
    return (evecs * inv_e[None, :]) @ evecs.T


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def masked_symmetric_solve(g: Array, rhs: Array, rtol: float = 1e-12) -> Array:
    r"""Minimum-norm pseudoinverse solve $g^{+} b$ with Golub–Pereyra constant-rank `custom_jvp`.

    Uses no eigenvalue-gap divisions; differentiating $A^{+} b$ at constant rank gives

    $$
    \mathrm{d}(A^{+} b) = A^{+}(\mathrm{d}b - \mathrm{d}A\,x)
    + (A^{+})^2 \mathrm{d}A^{\mathsf{T}} r
    + (I - A^{+} A)\,\mathrm{d}A^{\mathsf{T}} (A^{+})^{\mathsf{T}} x,
    $$

    where $x = A^{+} b$ and $r = b - A x$, remaining well-defined at degenerate eigenvalues.
    """
    return _sym_pinv(g, rtol) @ rhs


@masked_symmetric_solve.defjvp
def _masked_symmetric_solve_jvp(rtol, primals, tangents):
    g, rhs = primals
    dg, drhs = tangents
    g_sym = 0.5 * (g + g.T)
    dg_sym = 0.5 * (dg + dg.T)
    G = _sym_pinv(g_sym, rtol)
    x = G @ rhs
    r = rhs - g_sym @ x
    P_perp_term = (dg_sym @ (G @ x)) - G @ (g_sym @ (dg_sym @ (G @ x)))
    dx = G @ (drhs - dg_sym @ x) + G @ (G @ (dg_sym @ r)) + P_perp_term
    return x, dx


def _whitened_core(
    g: Array, omega: Array, rtol_g: float = 1e-12
) -> tuple[Array, Array, Array, Array, Array, Array]:
    g_sym = 0.5 * (g + g.T)
    w_skew = 0.5 * (omega - omega.T)
    evals, evecs = eigh(g_sym)
    g_max = jnp.max(evals, initial=0.0)
    keep = evals > rtol_g * jnp.maximum(g_max, 1.0)
    inv_sqrt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, evals, 1.0)), 0.0)
    W = evecs * inv_sqrt[None, :]
    tilde_w = W.T @ w_skew @ W
    tilde_w = 0.5 * (tilde_w - tilde_w.T)
    U, c, Vh = safe_svd(tilde_w)
    return W, tilde_w, U, c, Vh, jnp.sum(keep)


def _whitened_symplectic_pinv(
    g: Array,
    omega: Array,
    rtol_g: float = 1e-12,
    rtol_w: float = 1e-12,
    kahler_tol: float | None = None,
) -> tuple[Array, Array, Array]:
    r"""Build the fixed-shape masked metric-weighted symplectic pseudoinverse $\Omega = W \tilde{\omega}^{+} W^{\mathsf{T}}$.

    Returns `(Omega, s_kahler, W)` where `W` has full shape `(n, n)` with zeroed
    null columns (static shape compatible with `jit` and `vmap`).
    """
    W, _, U, s, Vh, _ = _whitened_core(g, omega, rtol_g=rtol_g)
    if kahler_tol is None:
        s_max = jnp.max(s, initial=0.0)
        keep_w = s > rtol_w * jnp.maximum(s_max, 1.0)
    else:
        keep_w = s >= (1.0 - kahler_tol)
    inv_s = jnp.where(keep_w, 1.0 / jnp.where(keep_w, s, 1.0), 0.0)
    tilde_Omega = (Vh.T * inv_s[None, :]) @ U.T
    tilde_Omega = 0.5 * (tilde_Omega - tilde_Omega.T)
    Omega = W @ tilde_Omega @ W.T
    Omega = 0.5 * (Omega - Omega.T)
    return Omega, s, W


@partial(jax.custom_jvp, nondiff_argnums=(3, 4))
def masked_symplectic_solve(
    g: Array,
    omega: Array,
    rhs: Array,
    rtol_g: float = 1e-12,
    rtol_w: float = 1e-12,
) -> Array:
    r"""Solve the projected Lagrangian system $\omega x = b$ ($g$-orthogonal to $\ker\omega$) with smooth AD.

    Uses a fixed-shape masked whitened SVD with a Golub–Pereyra constant-rank JVP
    so paired skew singular values $(c_k, c_k)$ never produce NaN under `jacfwd`
    or `grad`. Returns $x = \Omega b$, so the Lagrangian TDVP velocity is
    `masked_symplectic_solve(g, omega, -dE)`.
    """
    Omega, _, _ = _whitened_symplectic_pinv(g, omega, rtol_g=rtol_g, rtol_w=rtol_w)
    return Omega @ rhs


@masked_symplectic_solve.defjvp
def _masked_symplectic_solve_jvp(rtol_g, rtol_w, primals, tangents):
    g, omega, rhs = primals
    dg, domega, drhs = tangents
    g_sym = 0.5 * (g + g.T)
    dg_sym = 0.5 * (dg + dg.T)
    w_skew = 0.5 * (omega - omega.T)
    dw_skew = 0.5 * (domega - domega.T)

    # Constant-rank metric-weighted Golub-Pereyra differential of x = Omega b,
    # where Omega = W tilde_omega^+ W^T, G = g^+, P_R = Omega omega, Q_R = I - P_R,
    # and r = b - omega x in ker(Omega). Using P_R^T = omega Omega = P_L and Q_R G = G Q_L:
    #   P_R dx = Omega (db - domega x) + Omega g Omega domega G r - Omega dg G r,
    #   Q_R dx = Q_R G (domega Omega g x - dg x).
    G = _sym_pinv(g_sym, rtol_g)
    Omega, _, _ = _whitened_symplectic_pinv(g_sym, w_skew, rtol_g=rtol_g, rtol_w=rtol_w)
    x = Omega @ rhs
    r = rhs - w_skew @ x
    P_R = Omega @ w_skew
    Q_R = jnp.eye(g_sym.shape[0], dtype=g_sym.dtype) - P_R

    Gr = G @ r
    dx_im = (
        Omega @ (drhs - dw_skew @ x)
        + Omega @ (g_sym @ (Omega @ (dw_skew @ Gr)))
        - Omega @ (dg_sym @ Gr)
    )
    dx_ker = Q_R @ (G @ (dw_skew @ (Omega @ (g_sym @ x)) - dg_sym @ x))
    return x, dx_im + dx_ker


def whitened_decompose(
    g: Array, omega: Array, *, rtol_g: float = 1e-12
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Build $g$-orthonormal whitening $W$ ($W^{\mathsf{T}} g W = I_r$) and safe SVD of $\tilde{\omega} = W^{\mathsf{T}} \omega W$.

    Returns `(W, tilde_omega, U, c, Vh)` where `c` contains the Kähler singular
    values in $[0, 1]$ (nonzero values occur in degenerate pairs). Uses static
    shape `(n, n)` with zeroed null columns for `jit`/`vmap` compatibility.
    """
    return _whitened_core(g, omega, rtol_g=rtol_g)[:5]


def kahler_defect(g: Array, omega: Array, *, rtol_g: float = 1e-12) -> Array:
    r"""Coordinate-invariant Kähler defect $\max_{k \in \mathrm{im}(g)} |1 - c_k^2|$."""
    _, _, _, c, _, rank = _whitened_core(g, omega, rtol_g=rtol_g)
    active = jnp.arange(c.shape[0]) < rank
    return jnp.max(jnp.where(active, jnp.abs(1.0 - c * c), 0.0), initial=0.0)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class TangentGeometry:
    r"""Dense real-coordinate non-Kähler tangent geometry $(g, \omega)$ at a variational point."""

    g: Array
    omega: Array

    @property
    def metric(self) -> Array:
        return 0.5 * (self.g + self.g.T)

    @property
    def symplectic(self) -> Array:
        return 0.5 * (self.omega - self.omega.T)

    def pullback(self, T: Array) -> "TangentGeometry":
        r"""Geometry of the tangent vectors $\sum_\mu |V_\mu\rangle T_{\mu\nu}$.

        For a family of states with parameters $y$ inside this one, $T_{\mu\nu} = \partial x_\mu / \partial y_\nu$.
        """
        return TangentGeometry(T.T @ self.metric @ T, T.T @ self.symplectic @ T)

    def complex_structure(self, *, rtol_g: float = 1e-12) -> Array:
        r"""Complex structure $J = -g^{+} \omega$ (multiplication by $+i$ on a Kähler tangent space)."""
        return -_sym_pinv(self.metric, rtol_g) @ self.symplectic

    def kahler_spectrum(self, *, rtol_g: float = 1e-12) -> Array:
        r"""Singular values $c_k \in [0, 1]$ of $g^{-1/2} \omega g^{-1/2}$."""
        return whitened_decompose(self.g, self.omega, rtol_g=rtol_g)[3]

    def kahler_defect(self, *, rtol_g: float = 1e-12) -> Array:
        return kahler_defect(self.g, self.omega, rtol_g=rtol_g)

    def solve_metric(self, rhs: Array, *, rtol_g: float = 1e-12) -> Array:
        r"""Solve $g x = b$ (minimum Euclidean norm on $\ker g$), AD-safe."""
        return masked_symmetric_solve(self.metric, rhs, rtol_g)

    def solve_symplectic(
        self,
        rhs: Array,
        *,
        mode: str = "lagrangian",
        rtol_g: float = 1e-12,
        rtol_w: float = 1e-12,
        kahler_tol: float = 1e-6,
    ) -> Array:
        r"""Solve $\omega x = b$ ($g$-orthogonal to $\ker\omega$) for `'lagrangian'` or `'kahlerized'`."""
        if mode == "lagrangian":
            return masked_symplectic_solve(self.metric, self.symplectic, rhs, rtol_g, rtol_w)
        if mode == "kahlerized":
            Omega, _, _ = _whitened_symplectic_pinv(
                self.metric, self.symplectic, rtol_g=rtol_g, rtol_w=rtol_w, kahler_tol=kahler_tol
            )
            return Omega @ rhs
        raise ValueError(f"Unknown symplectic mode {mode!r}; expected 'lagrangian' or 'kahlerized'.")
