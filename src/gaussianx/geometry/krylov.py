r"""Shared matrix-free Krylov routines.

1. `g_skew_lanczos`: matrix-free $g$-metric skew-Lanczos for $J x = b$ without squaring $\kappa(J)$.
2. `extremal_eigenpairs`: extremal eigenpairs of a Hermitian operator by restarted Davidson
   iteration, storing a few vectors.
3. `krylov_expm_multiply`: two-pass Krylov $\exp(-i\,\mathrm{d}t\,H) v_0$ in $O(D)$ memory (`ExactKet` and BdG).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..results import SolveResult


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


def g_skew_lanczos(
    apply_J,
    apply_g,
    b: Array,
    *,
    max_iter: int,
    rtol: float = 1e-13,
) -> Array:
    r"""Solve $J x = b$ in the $g$-inner product $\langle u, v \rangle_g = u^{\mathsf{T}} g v$ for $g$-skew-adjoint $J$.

    Builds a $g$-orthonormal Krylov basis starting from $r_0 = J b \in \mathrm{im}(J) = \bar{T}$,
    keeping every iterate $g$-orthogonal to $\ker(\omega)$ without squaring $\kappa(J)$.
    """
    r0 = apply_J(b)
    betas, norm_r0, V = g_skew_tridiagonal(apply_J, apply_g, r0, max_iter=max_iter, rtol=rtol)
    m = V.shape[0]

    def solve_nonzero():
        idx = jnp.arange(m - 1)
        T = jnp.zeros((m, m), dtype=b.dtype)
        if m > 1:
            T = T.at[idx + 1, idx].set(betas).at[idx, idx + 1].set(-betas)
        gb = apply_g(b)
        c = V @ gb
        U, s, Vh = jnp.linalg.svd(T, full_matrices=False)
        s_max = jnp.max(s, initial=0.0)
        keep = s > rtol * jnp.maximum(s_max, 1.0)
        inv_s = jnp.where(keep, 1.0 / jnp.where(keep, s, 1.0), 0.0)
        y = Vh.T @ (inv_s * (U.T @ c))
        return y @ V

    return jax.lax.cond(norm_r0 > rtol, solve_nonzero, lambda: jnp.zeros_like(b))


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


def _build_tridiag(alphas: Array, betas: Array) -> Array:
    T = jnp.diag(alphas)
    if betas.shape[0] > 0:
        T = T + jnp.diag(betas, k=1) + jnp.diag(betas, k=-1)
    return T


def _lanczos_reorth(matvec, v0: Array, m: int):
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


class _RitzState(NamedTuple):
    """Basis `V`, its image `W = H V` and projection `T = V† H V`, with the Ritz pair being improved."""

    V: Array
    W: Array
    T: Array
    size: Array  # rows of V in use; the others are zero
    theta: Array
    S: Array  # Ritz vectors as columns of coefficients, wanted end of the spectrum first
    target: Array
    previous: Array  # coefficients of the target one step earlier
    residual: Array
    norm: Array
    scale: Array  # largest |H q| seen, a lower bound on the operator norm
    steps: Array
    extended: Array


def _project(V: Array, x: Array) -> Array:
    """Coefficients `V* x` without forming the conjugate of the whole basis."""
    return (V @ x.conj().T).conj()


def _rotate_rows(C: Array, V: Array, block: int = 2**18) -> Array:
    """`C.T @ V`, overwriting `V` block by block so that no second copy of a large basis is needed."""
    whole, rest = divmod(V.shape[1], block)
    if whole == 0:
        return C.T @ V

    def turn(i, V):
        part = jax.lax.dynamic_slice_in_dim(V, i * block, block, axis=1)
        return jax.lax.dynamic_update_slice_in_dim(V, C.T @ part, i * block, axis=1)

    V = jax.lax.fori_loop(0, whole, turn, V)
    return V.at[:, whole * block :].set(C.T @ V[:, whole * block :]) if rest else V


def extremal_eigenpairs(
    matvec,
    v0: Array,
    *,
    k: int | None = None,
    which: str = "SA",
    basis: int | None = None,
    tol: float | Array = 1e-10,
    rtol: float | None = None,
    max_steps: int | Array = 2000,
    precondition=None,
) -> SolveResult:
    r"""Extremal eigenpairs of a Hermitian operator, matrix-free, by restarted Davidson iteration.

    Each step adds the residual $r = H\psi - \theta\psi$ of the first unconverged Ritz pair to
    an orthonormal basis and diagonalizes $H$ in it, which without `precondition` is the
    Lanczos process. A full basis restarts from its best half together with the previous
    Ritz vector (the GD+1 method of Stathopoulos and Saad). That one extra vector carries the
    conjugate direction through the restart: a basis of 8 then needs about as many operator
    products as Lanczos without restarts, also when the gap is small, and a basis of 3 is
    locally optimal conjugate gradients.

    The last Ritz vectors are returned whether or not they converged, so an unfinished run,
    or the next point of a scan, continues from `result.value[1]`. Pure JAX: works under
    `jax.jit` and `jax.vmap`.

    Parameters
    ----------
    matvec : Callable[[Array], Array]
        Real symmetric or complex Hermitian linear operator on arrays of one fixed shape.
    v0 : Array
        Starting vector of any shape. With `k` given, a stack of starting vectors along a
        new leading axis. Only states that overlap with the span of these can be found: one
        vector finds one state of each degenerate level, `k` generic vectors find all.
    k : int, optional
        Number of eigenpairs. `None` (default) returns one pair without the leading axis.
    which : {"SA", "LA", "LM"}, optional
        Smallest (default) or largest eigenvalues, or those of largest magnitude, in that order.
    basis : int, optional
        Number of basis vectors, at least `k + 2` (default `max(8, 4 * k + 4)`). The memory
        is about `2 * basis + k + 3` vectors besides that of `matvec`.
    tol : float, optional
        Converged when every residual norm $\|H\psi - E\psi\|_2$ is at most `tol`.
    rtol : float, optional
        Accept residuals up to `rtol` times the operator norm (estimated from below) when
        that exceeds `tol`. The default, 100 machine epsilons, is about the reachable accuracy.
    max_steps : int, optional
        Stop after about this many operator products (default `2000`).
    precondition : Callable[[Array, Array], Array], optional
        Approximation `precondition(r, theta)` of $(H - \theta)^{-1} r$ by a positive
        definite operator, such as $r / |\mathrm{diag} H - \theta|$. An indefinite one can
        make the iteration settle on an interior eigenpair.

    Returns
    -------
    SolveResult
        `value` is `(evals, evecs)` with shapes `(k,)` and `(k, *shape)`; `residual` holds
        the residual norm of each pair, computed from a fresh product with the returned
        vector; `steps` counts operator products. If the Krylov space of the starting
        vectors contains fewer than `k` states, the missing eigenvalues are NaN, their
        vectors are zero and `converged` is false.
    """
    starts = jnp.asarray(v0)
    count = 1 if k is None else int(k)
    if k is None:
        starts = starts[None]
    shape, starts = starts.shape[1:], starts.reshape(starts.shape[0], -1)
    n = starts.shape[1]
    m = min(max(8, 4 * count + 4) if basis is None else int(basis), n)
    if not 1 <= count <= n or starts.shape[0] > m or (m < n and m < count + 2):
        raise ValueError(
            f"Expected 1 <= k <= {n}, a basis of at least k + 2 vectors and at most that many "
            f"starting vectors; got k={k}, basis={m}, {starts.shape[0]} starting vectors."
        )
    keep = min(max(count, m // 2), m - 2 if m < n else m)
    order = {"SA": lambda x: x, "LA": lambda x: -x, "LM": lambda x: -jnp.abs(x)}[which]

    dtype = jnp.result_type(
        starts, jax.eval_shape(matvec, jax.ShapeDtypeStruct(shape, starts.dtype)), jnp.float32
    )
    starts = starts.astype(dtype)
    eps = jnp.finfo(dtype).eps
    rtol = 100 * eps if rtol is None else rtol
    rows = jnp.arange(m)

    def apply(q):
        return matvec(q.reshape(shape)).reshape(-1).astype(dtype)

    def unit(x):
        norm = jnp.linalg.norm(x)
        return x / jnp.where(norm > 0, norm, 1.0), norm

    def orthogonal(x, Q):
        """Unit vector along the part of `x` orthogonal to the rows of `Q`; zero if there is none."""

        def reduce(x):
            return unit(x - _project(Q, x) @ Q)

        x, length = unit(x)
        x, left = reduce(x)
        new = (length > 0) & (left > 20 * eps)
        # Orthogonal to roundoff if almost nothing was removed. Otherwise the error of the basis
        # itself would enter undamped and grow from step to step; a second pass prevents that.
        x, left = jax.lax.cond(left > 0.99, lambda x: (x, left), reduce, x)
        found = new & (left > 0.5)
        return jnp.where(found, x, 0.0), found

    def limit(state):
        return jnp.maximum(tol, rtol * state.scale)

    def extend(state, d):
        """Append the part of `d` orthogonal to the basis; nothing if there is none."""
        V, W, T, size = state.V, state.W, state.T, state.size
        q, extended = orthogonal(d, V)
        Hq = apply(q)
        V, W = V.at[size].set(q), W.at[size].set(Hq)
        column = _project(V, Hq)
        T = T.at[:, size].set(column).at[size].set(column.conj())
        T = T.at[size, size].set(column[size].real)
        return state._replace(
            V=V, W=W, T=T, size=size + extended, steps=state.steps + 1, extended=extended,
            scale=jnp.maximum(state.scale, jnp.linalg.norm(Hq)),
        )

    def aim(state, target):
        """Diagonalize `T` and take the residual of the first unconverged pair from `target` on."""
        # Unused rows lie above every Ritz value, so they come last in ascending order.
        unused = jnp.where(rows < state.size, 0.0, 2.0 * jnp.linalg.norm(state.T) + 1.0)
        theta, S = jnp.linalg.eigh(state.T + jnp.diag(unused).astype(dtype))
        rank = jnp.argsort(jnp.where(rows < state.size, order(theta), jnp.inf))
        theta, S = theta[rank], S[:, rank]

        def residual(target):
            s = S[:, target]
            r = s @ state.W - theta[target] * (s @ state.V)
            return target, r, jnp.linalg.norm(r)

        target, r, norm = jax.lax.while_loop(
            lambda c: (c[2] <= limit(state)) & (c[0] < count - 1),
            lambda c: residual(c[0] + 1),
            residual(target),
        )
        return state._replace(theta=theta, S=S, target=target, residual=r, norm=norm)

    def improve(state):
        d = state.residual
        if precondition is not None:
            shifted = precondition(d.reshape(shape), state.theta[state.target])
            d = jnp.where(state.extended, shifted.reshape(-1).astype(dtype), d)
        previous = state.S[:, state.target]
        return aim(extend(state._replace(previous=previous), d), state.target)

    def unfinished(state):
        return (state.norm > limit(state)) & (state.steps < max_steps)

    def restart(state):
        """Keep the best Ritz vectors, and the previous target made orthogonal to them."""
        size = jnp.minimum(state.size, keep)
        C = jnp.where(rows < size, state.S, 0.0)
        if keep < m:
            c, found = orthogonal(state.previous, C.T)
            found &= state.size > keep
            C = C.at[:, keep].set(jnp.where(found, c, 0.0))
            size = size + found
        T = C.conj().T @ state.T @ C
        return state._replace(
            V=_rotate_rows(C, state.V), W=_rotate_rows(C, state.W), T=0.5 * (T + T.conj().T),
            size=size, S=jnp.eye(m, dtype=dtype),
        )

    def cycle(carry):
        return restart(
            jax.lax.while_loop(lambda s: unfinished(s) & (s.size < m), improve, carry[0])
        ), False

    def verify(state):
        """Replace the accumulated products of the wanted vectors by fresh ones and test those."""
        X = state.V[:count]
        HX = jax.lax.map(apply, X)
        columns = _project(state.V, HX)
        energies = jnp.diagonal(columns).real
        T = state.T.at[:, :count].set(columns).at[:count].set(columns.conj().T)
        T = T.at[:count, :count].set(0.5 * (columns[:count] + columns[:count].conj().T))
        norms = jnp.linalg.norm(HX - energies[:, None] * X, axis=1)
        state = state._replace(
            W=state.W.at[:count].set(HX), T=T, steps=state.steps + count,
            scale=jnp.maximum(state.scale, jnp.max(jnp.linalg.norm(HX, axis=1))),
        )
        return state, energies, norms

    def round_(carry):
        state, _ = jax.lax.while_loop(
            lambda c: unfinished(c[0]) | c[1], cycle, (aim(carry[0], 0), True)
        )
        return verify(state)

    real = jnp.finfo(dtype).dtype
    zero = jnp.zeros((), real)
    state = _RitzState(
        V=jnp.zeros((m, n), dtype), W=jnp.zeros((m, n), dtype), T=jnp.zeros((m, m), dtype),
        size=jnp.asarray(0), theta=jnp.zeros(m, real), S=jnp.eye(m, dtype=dtype),
        target=jnp.asarray(0), previous=jnp.zeros(m, dtype), residual=jnp.zeros(n, dtype),
        norm=zero, scale=zero, steps=jnp.asarray(0), extended=jnp.asarray(True),
    )
    state, _ = jax.lax.scan(lambda s, x: (extend(s, x), None), state, starts)
    state, energies, norms = jax.lax.while_loop(
        lambda c: jnp.any(c[2] > limit(c[0])) & (c[0].steps < max_steps),
        round_,
        (state, jnp.full(count, jnp.nan, real), jnp.full(count, jnp.inf, real)),
    )
    found = jnp.arange(count) < state.size
    X = state.V[:count]
    lengths = jnp.linalg.norm(X, axis=1, keepdims=True)
    evecs = (X / jnp.where(lengths > 0, lengths, 1.0)).reshape(count, *shape)
    evals = jnp.where(found, energies, jnp.nan)
    converged = jnp.all(found & (norms <= limit(state)))
    if k is None:
        evals, evecs, norms = evals[0], evecs[0], norms[0]
    return SolveResult((evals, evecs), norms, state.steps, converged)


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
        V, alphas, betas, norm0 = _lanczos_reorth(matvec, v0, m)
    else:
        alphas, betas, norm0 = _lanczos_tridiag(matvec, v0, m)
    T = _build_tridiag(alphas, betas)
    evals, evecs = jnp.linalg.eigh(T)
    factor = (-1j * dt) if imag else (-dt)
    # exp(factor * T) e_0 = evecs @ (exp(factor * evals) * evecs[0, :])
    coeffs = norm0 * (evecs @ (jnp.exp(factor * evals) * evecs[0, :]))
    if reorth:
        return coeffs.astype(jnp.result_type(V.dtype, coeffs.dtype)) @ V
    return _lanczos_reconstruct(matvec, v0, coeffs, alphas, betas)
