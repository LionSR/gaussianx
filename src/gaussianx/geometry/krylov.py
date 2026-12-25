r"""Krylov methods for operators given as JAX functions.

1. `eigsh`: extremal eigenpairs of a Hermitian operator with SciPy or CuPy.
2. `krylov_expm_multiply`: compiled $\exp(-i\,\mathrm{d}t\,H) v_0$ in $O(D)$ memory (`fock` and TDVP).
3. `g_skew_tridiagonal`: Lanczos basis of a skew-adjoint operator in a metric $g$ (linearized Gaussian flows).
"""

import os
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import Partial

from ..results import SolveResult
from .tangent import eigh


def g_skew_tridiagonal(
    apply_J,
    apply_g,
    v0: Array,
    *,
    max_iter: int,
    rtol: float = 1e-13,
) -> tuple[Array, Array, Array]:
    r"""Build a $g$-orthonormal skew-Lanczos tridiagonal basis starting from `v0`.

    Assumes `apply_J` is skew-adjoint under the symmetric positive semidefinite
    inner product $\langle u, v \rangle_g = u^{\mathsf{T}} g v$ (`apply_g`).
    Returns `(betas, norm0, V)` where `betas` has shape `(m - 1,)` (subdiagonal
    of the skew tridiagonal matrix $T_m$), `norm0` is $\sqrt{\langle v_0, v_0 \rangle_g}$,
    and `V` has shape `(m, n)`.
    """
    norm0 = jnp.sqrt(jnp.maximum(jnp.dot(v0, apply_g(v0)), 0.0))
    n = v0.shape[0]
    m = min(max_iter, n)

    def build_nonzero():
        q0 = v0 / norm0
        V0 = jnp.zeros((m, n), dtype=v0.dtype).at[0].set(q0)
        betas0 = jnp.zeros((max(m - 1, 1),), dtype=v0.dtype)

        def body(carry, k):
            V, betas, active = carry
            v = V[k]
            w = apply_J(v)
            gV = jax.vmap(apply_g)(V)  # (m, n)
            overlaps = jnp.where(jnp.arange(m) <= k, gV @ w, 0.0)
            w = w - overlaps @ V
            beta = jnp.sqrt(jnp.maximum(jnp.dot(w, apply_g(w)), 0.0))
            still_ok = active & (beta > rtol * norm0)
            v_next = jnp.where(still_ok, w / jnp.where(still_ok, beta, 1.0), 0.0)
            V = jax.lax.cond(
                k + 1 < m,
                lambda A: A.at[k + 1].set(v_next),
                lambda A: A,
                V,
            )
            betas = jax.lax.cond(
                k < m - 1,
                lambda B: B.at[k].set(jnp.where(still_ok, beta, 0.0)),
                lambda B: B,
                betas,
            )
            return (V, betas, still_ok), None

        (V, betas, _), _ = jax.lax.scan(body, (V0, betas0, jnp.asarray(True)), jnp.arange(m))
        return betas[: max(m - 1, 0)], norm0, V

    return jax.lax.cond(
        norm0 > rtol,
        build_nonzero,
        lambda: (
            jnp.zeros((max(m - 1, 0),), dtype=v0.dtype),
            jnp.zeros((), dtype=v0.dtype),
            jnp.zeros((m, n), dtype=v0.dtype),
        ),
    )


def _lanczos_tridiag(matvec, v0: Array, m: int):
    """Pass 1: three-term Hermitian Lanczos recurrence in $O(D)$ memory, returning `(alphas, betas, norm0)`."""
    v_arr = jnp.asarray(v0)
    rdtype = v_arr.real.dtype
    v_dtype = jnp.result_type(v_arr.dtype, jax.eval_shape(matvec, v_arr).dtype)
    v_cast = v_arr.astype(v_dtype)
    one = jnp.asarray(1.0, dtype=rdtype)
    zero = jnp.asarray(0.0, dtype=rdtype)
    norm0 = jnp.linalg.norm(v_cast).real
    q0 = v_cast / jnp.where(norm0 > 0, norm0, one)
    q_prev0 = jnp.zeros_like(q0)

    def step(carry, _):
        q, q_prev, beta_prev, active = carry
        w = matvec(q) - beta_prev * q_prev
        alpha = jnp.vdot(q, w).real
        w = w - alpha * q
        beta = jnp.linalg.norm(w).real
        ok = active & (beta > 1e-14)
        q_next = jnp.where(ok, w / jnp.where(ok, beta, one), jnp.zeros_like(w))
        return (q_next, q, jnp.where(ok, beta, zero), ok), (
            jnp.where(active, alpha, zero),
            jnp.where(ok, beta, zero),
        )

    _, (alphas, betas) = jax.lax.scan(
        step, (q0, q_prev0, zero, jnp.asarray(True)), jnp.arange(m)
    )
    return alphas, betas[:-1], norm0


def _lanczos_reconstruct(matvec, v0: Array, coeffs: Array, alphas: Array, betas: Array):
    r"""Pass 2: reconstruct $\sum_j c_j q_j$ (`coeffs[j]`) using only 3 state vectors in $O(D)$ memory."""
    v_arr = jnp.asarray(v0)
    rdtype = v_arr.real.dtype
    v_dtype = jnp.result_type(v_arr.dtype, jax.eval_shape(matvec, v_arr).dtype)
    v_cast = v_arr.astype(v_dtype)
    one = jnp.asarray(1.0, dtype=rdtype)
    norm0 = jnp.linalg.norm(v_cast).real
    q0 = v_cast / jnp.where(norm0 > 0, norm0, one)
    q_prev0 = jnp.zeros_like(q0)
    acc0 = jnp.zeros_like(q0, dtype=jnp.result_type(q0, coeffs))
    betas_pad = jnp.concatenate([betas, jnp.zeros((1,), dtype=betas.dtype)])

    def step(carry, xs):
        q, q_prev, beta_prev, acc = carry
        c_j, alpha_j, beta_j = xs
        acc = acc + c_j * q
        w = matvec(q) - alpha_j * q - beta_prev * q_prev
        ok = beta_j > 1e-14
        q_next = jnp.where(ok, w / jnp.where(ok, beta_j, one), jnp.zeros_like(w))
        return (q_next, q, beta_j, acc), None

    (_, _, _, acc), _ = jax.lax.scan(
        step, (q0, q_prev0, jnp.zeros((), dtype=betas.dtype), acc0), (coeffs, alphas, betas_pad)
    )
    return acc


def tridiagonal(alphas: Array, betas: Array) -> Array:
    """Symmetric tridiagonal matrix with diagonal `alphas` and off-diagonal `betas`."""
    T = jnp.diag(alphas)
    if betas.shape[0] > 0:
        T = T + jnp.diag(betas, k=1) + jnp.diag(betas, k=-1)
    return T


def lanczos_reorth(matvec, v0: Array, m: int):
    """Single-pass full-reorthogonalized (CGS2) Hermitian Lanczos returning `(V, alphas, betas, norm0)`.

    The recursion ends at a breakdown; the remaining steps of the scan apply no `matvec`.
    """
    v_arr = jnp.asarray(v0)
    rdtype = v_arr.real.dtype
    v_dtype = jnp.result_type(v_arr.dtype, jax.eval_shape(matvec, v_arr).dtype)
    v_cast = v_arr.astype(v_dtype)
    n = v_cast.shape[0]
    norm0 = jnp.linalg.norm(v_cast).real
    q0 = v_cast / jnp.where(norm0 > 0, norm0, 1.0)
    idx_m = jnp.arange(m)

    def step(carry, k):
        def advance(carry):
            V, alphas, betas, _ = carry
            w = matvec(V[k])
            alphas = alphas.at[k].set(jnp.vdot(V[k], w).real)
            # Two passes of Classical Gram-Schmidt (CGS2) -> machine-precision orthogonality
            for _ in range(2):
                w = w - jnp.where(idx_m <= k, V.conj() @ w, 0.0) @ V
            beta = jnp.linalg.norm(w).real
            ok = beta > 1e-13
            V = V.at[k + 1].set(jnp.where(ok, w / jnp.where(ok, beta, 1.0), 0.0), mode="drop")
            return V, alphas, betas.at[k].set(jnp.where(ok, beta, 0.0)), ok

        return jax.lax.cond(carry[3], advance, lambda c: c, carry), None

    zeros = jnp.zeros(m, dtype=rdtype)
    V0 = jnp.zeros((m, n), dtype=v_dtype).at[0].set(q0)
    (V_fin, alphas, betas, _), _ = jax.lax.scan(step, (V0, zeros, zeros, jnp.asarray(True)), idx_m)
    return V_fin, alphas, betas[:-1], norm0


def _eigen_library(start: Array):
    """`(linalg, to_jax, from_jax, memory)`: CuPy for a vector on a GPU, otherwise SciPy."""
    if next(iter(start.devices())).platform == "gpu":
        try:
            import cupy
            from cupyx.scipy.sparse import linalg
        except ImportError:
            warnings.warn(
                "CuPy is not installed: SciPy solves this eigenproblem, with its vectors in host memory "
                "and two copies per operator product. Install the CuPy build for your GPU to avoid them.",
                stacklevel=3,
            )
        else:
            def to_jax(x):
                return jax.dlpack.from_dlpack(cupy.ascontiguousarray(x))

            return linalg, to_jax, cupy.from_dlpack, cupy.cuda.runtime.memGetInfo()[0]
    from scipy.sparse import linalg

    return linalg, jnp.asarray, np.asarray, os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def eigsh(
    matvec,
    v0: Array,
    *,
    k: int | None = None,
    which: str = "SA",
    ncv: int | None = None,
    tol: float = 1e-10,
    max_steps: int = 2000,
    precondition=None,
) -> SolveResult:
    r"""Extremal eigenpairs of a Hermitian JAX operator with SciPy, or with CuPy on a GPU.

    Calls `scipy.sparse.linalg.eigsh` (ARPACK), or `cupyx.scipy.sparse.linalg.eigsh` without
    copying vectors if `v0` is on a GPU; with `precondition`, `lobpcg` of the same library.
    Runs on the host, so not inside `jax.jit` or `jax.vmap`. Added to the library call are
    arrays of any shape, a basis that fits in memory, and residuals from a fresh product.
    Use a GPU for about $10^7$ states or more: the products dominate the time there, and on a
    CPU several hundred of them take minutes.

    Parameters
    ----------
    matvec : Callable[[Array], Array]
        Real symmetric or complex Hermitian linear operator on arrays shaped like `v0`. A
        function is compiled here; a `jax.tree_util.Partial` of a `jax.jit` function and its
        parameters reuses the compiled code for other parameters.
    v0 : Array
        Starting vector. It must overlap with the wanted states. The iteration keeps the symmetry of
        `v0`: from the ground state at other parameters it can return an excited state if the new
        ground state has another symmetry. This does not select a symmetry reliably, since ARPACK
        adds a random vector if the products of `v0` span a small space.
    k : int, optional
        Number of eigenpairs. `None` (default) returns one pair without the leading axis.
        All are grown from the one vector `v0`, so copies of a degenerate level can be missed.
    which : {"SA", "LA", "LM"}, optional
        Smallest (default) or largest eigenvalues, or those of largest magnitude, in that order.
    ncv : int, optional
        Number of basis vectors, which sets the memory. Default: the larger of 40 and
        `2 * k + 1`, or fewer if these fill half of the memory (installed for a CPU, free for a
        GPU). Fewer vectors need more products; SciPy's 20 can fail to converge on a cluster of
        nearly degenerate lowest levels. The whole matrix is diagonalized if its
        dimension is at most `ncv`.
    tol : float, optional
        Converged when every residual norm $\|H\psi - E\psi\|_2$ is at most `tol * max(1, |E|)`, or at
        rounding accuracy: 100 machine epsilons times $\max(1, |E|, \|H v_0\| / \|v_0\|)$.
        The error of the energy is of the order of the residual squared over the gap, that of
        the state linear in it: if only the energy is needed, a larger `tol` saves products.
    max_steps : int, optional
        Stop after about this many operator products (default `2000`).
    precondition : Callable[[Array], Array], optional
        Positive definite approximation of $(H - E)^{-1}$, for one eigenpair with `which="SA"`.

    Returns
    -------
    SolveResult
        `value` is `(evals, evecs)` with shapes `(k,)` and `(k, *v0.shape)`, `residual` the
        residual norm of each pair and `steps` the number of operator products. SciPy withholds
        vectors that have not converged: an unfinished run returns the Ritz vectors of one
        Lanczos pass from `v0` instead, with `converged` false.
    """
    count = 1 if k is None else int(k)
    start = jnp.asarray(v0)
    shape, n = start.shape, start.size
    supported = precondition is None or (count, which) == (1, "SA")
    if which not in ("SA", "LA", "LM") or not 1 <= count <= n or not supported:
        raise ValueError(f"Cannot compute k={k}, which={which!r} in dimension {n} with these options.")
    product = matvec if isinstance(matvec, Partial) else jax.jit(matvec)
    dtype = jnp.result_type(start, jax.eval_shape(product, start), jnp.float32)
    start = start.astype(dtype)
    eps = float(jnp.finfo(dtype).eps)
    tol = max(tol, 100 * eps)
    linalg, to_jax, from_jax, memory = _eigen_library(start)
    if ncv is None:
        ncv = max(2 * count + 1, min(40, memory // (2 * n * dtype.itemsize)))
    steps = 0

    def apply(x):
        nonlocal steps
        steps += 1
        return product(x.reshape(shape)).astype(dtype).reshape(-1)

    def operator(function):
        return linalg.LinearOperator((n, n), matvec=lambda x: from_jax(function(to_jax(x))), dtype=dtype)

    def wanted_first(evals):
        return jnp.argsort({"SA": evals, "LA": -evals, "LM": -jnp.abs(evals)}[which])

    size = float(jnp.linalg.norm(apply(start)) / jnp.linalg.norm(start))  # root mean square energy of `start`
    x0 = from_jax(start.reshape(-1))
    if n <= max(ncv, count + 1):
        evals, V = eigh(jnp.stack([apply(e) for e in jnp.eye(n, dtype=dtype)], axis=1))
        V = V[:, wanted_first(evals)[:count]]
    elif precondition is not None:
        with warnings.catch_warnings():  # `converged` reports an unfinished run
            warnings.simplefilter("ignore", UserWarning)
            M = operator(lambda x: precondition(x.reshape(shape)).reshape(-1))
            V = to_jax(linalg.lobpcg(operator(apply), x0[:, None], M=M, tol=tol, maxiter=max_steps, largest=False)[1])
    else:
        options = {"k": count, "which": which, "v0": x0, "ncv": ncv}
        if hasattr(linalg, "ArpackNoConvergence"):
            # ARPACK first multiplies the start vector by the matrix, which removes a level of energy zero from
            # it (https://github.com/scipy/scipy/issues/26823). A shift moves the wanted level away from zero:
            # the lowest level is at most the energy of the start vector, which is at most `size`, and the
            # highest is at least `-size`. The level of largest magnitude is zero only if the matrix is.
            shift = {"SA": -1.1, "LA": 1.1, "LM": 0.0}[which] * (size or 1.0)
            shifted = operator(lambda x: apply(x) + shift * x)
            # Its tolerance is relative to the shifted energy. A restart takes about ncv / 2 products.
            limits = {
                "tol": max(0.5 * tol / (1.0 + abs(shift)), eps),
                "maxiter": 1 + max(0, max_steps - ncv) // max(1, ncv // 2),
            }
            try:
                V = linalg.eigsh(shifted, **options, **limits)[1]
            except linalg.ArpackNoConvergence:
                V = linalg.eigsh(shifted, **options, tol=np.inf)[1]
        else:  # CuPy, which returns its last vectors if they have not converged
            V = linalg.eigsh(operator(apply), **options, tol=0.5 * tol, maxiter=max_steps)[1]
        # The vectors of a degenerate level of a complex matrix are not orthogonal in ARPACK.
        V = to_jax(V) if count == 1 else jnp.linalg.qr(to_jax(V))[0]

    X = (V / jnp.linalg.norm(V, axis=0)).T
    HX = jnp.stack([apply(x) for x in X])
    evals = jnp.sum(X.conj() * HX, axis=1).real
    order = wanted_first(evals)
    evals, X, HX = evals[order], X[order], HX[order]
    residual = jnp.linalg.norm(HX - evals[:, None] * X, axis=1)
    limit = jnp.maximum(tol * jnp.maximum(1.0, jnp.abs(evals)), 100 * eps * size)
    converged, evecs = jnp.all(residual <= limit), X.reshape(count, *shape)
    if k is None:
        evals, evecs, residual = evals[0], evecs[0], residual[0]
    return SolveResult((evals, evecs), residual, jnp.asarray(steps), converged)


def krylov_expm_multiply(
    matvec,
    v0: Array,
    dt: Array | float,
    *,
    m: int = 25,
    imag: bool = True,
    reorth: bool = False,
) -> Array:
    r"""Krylov action of $\exp(-i\,\mathrm{d}t\,H) v_0$ (`imag=True`) or $\exp(-\mathrm{d}t\,H) v_0$ (`imag=False`)."""
    if reorth:
        V, alphas, betas, norm0 = lanczos_reorth(matvec, v0, m)
    else:
        alphas, betas, norm0 = _lanczos_tridiag(matvec, v0, m)
    T = tridiagonal(alphas, betas)
    evals, evecs = eigh(T)
    factor = (-1j * dt) if imag else (-dt)
    # exp(factor * T) e_0 = evecs @ (exp(factor * evals) * evecs[0, :])
    coeffs = norm0 * (evecs @ (jnp.exp(factor * evals) * evecs[0, :]))
    if reorth:
        return coeffs.astype(jnp.result_type(V.dtype, coeffs.dtype)) @ V
    return _lanczos_reconstruct(matvec, v0, coeffs, alphas, betas)
