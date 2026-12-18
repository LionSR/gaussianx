r"""Shared matrix-free Krylov and two-pass Lanczos routines.

Used across three modules with zero duplication:

1. `g_skew_lanczos`: matrix-free $g$-metric skew-Lanczos for $J x = b$ without squaring $\kappa(J)$.
2. `lanczos_ground_state` / `lanczos_ground_state_restarted`: two-pass (and pure-JAX restarted) Lanczos ground state in $O(D)$ memory (`ExactKet` NGSED).
3. `krylov_expm_multiply`: two-pass Krylov $\exp(-i\,\mathrm{d}t\,H) v_0$ in $O(D)$ memory (`ExactKet` and BdG).
"""

import jax
import jax.numpy as jnp
from jax import Array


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
    """Pass 1: three-term Hermitian Lanczos recurrence in $O(D)$ memory, returning `(alphas, betas, active_mask, norm0)`."""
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
            active,
        )

    _, (alphas, betas, active_mask) = jax.lax.scan(
        step, (q0, q_prev0, zero, jnp.asarray(True)), jnp.arange(m)
    )
    return alphas, betas[:-1], active_mask, norm0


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
    """Single-pass full-reorthogonalized (CGS2) Hermitian Lanczos returning `(V, alphas, betas, active_mask, norm0)`."""
    v_arr = jnp.asarray(v0)
    rdtype = v_arr.real.dtype
    v_dtype = jnp.result_type(v_arr.dtype, jax.eval_shape(matvec, v_arr).dtype)
    v_cast = v_arr.astype(v_dtype)
    n = v_cast.shape[0]
    one = jnp.asarray(1.0, dtype=rdtype)
    zero = jnp.asarray(0.0, dtype=rdtype)
    norm0 = jnp.linalg.norm(v_cast).real
    q0 = v_cast / jnp.where(norm0 > 0, norm0, one)
    V0 = jnp.zeros((m, n), dtype=v_dtype).at[0].set(q0)
    idx_m = jnp.arange(m)

    def step(carry, k):
        V, active = carry
        q = V[k]
        w = matvec(q)
        alpha = jnp.vdot(q, w).real
        # Two passes of Classical Gram-Schmidt (CGS2) -> machine-precision orthogonality
        c1 = jnp.where(idx_m <= k, V.conj() @ w, jnp.asarray(0.0, dtype=v_dtype))
        w = w - c1 @ V
        c2 = jnp.where(idx_m <= k, V.conj() @ w, jnp.asarray(0.0, dtype=v_dtype))
        w = w - c2 @ V
        beta = jnp.linalg.norm(w).real
        ok = active & (beta > 1e-13)
        q_next = jnp.where(ok, w / jnp.where(ok, beta, one), jnp.zeros_like(w))
        V_next = jax.lax.cond(
            k + 1 < m,
            lambda A: A.at[k + 1].set(q_next),
            lambda A: A,
            V,
        )
        return (V_next, ok), (
            jnp.where(active, alpha, zero),
            jnp.where(ok, beta, zero),
            active,
        )

    (V_fin, _), (alphas, betas, active_mask) = jax.lax.scan(
        step, (V0, jnp.asarray(True)), idx_m
    )
    return V_fin, alphas, betas[:-1], active_mask, norm0


def lanczos_ground_state(
    matvec, v0: Array, *, m: int = 40, reorth: bool = False
) -> tuple[Array, Array]:
    """Hermitian Lanczos ground state `(E0, psi0)` (two-pass $O(D)$-memory by default; single-pass CGS2 when `reorth=True`)."""
    if reorth:
        V, alphas, betas, active_mask, _ = _lanczos_reorth(matvec, v0, m)
    else:
        alphas, betas, active_mask, _ = _lanczos_tridiag(matvec, v0, m)
    rdtype = alphas.dtype
    # Push post-breakdown inactive slots strictly above the active Krylov spectrum via
    # Gershgorin's bound so positive-definite operators never select a padded 0.0 slot.
    upper = (
        jnp.max(jnp.where(active_mask, alphas, -jnp.inf))
        + 2.0 * jnp.sum(jnp.abs(betas))
        + jnp.asarray(1.0, dtype=rdtype)
    )
    T = _build_tridiag(jnp.where(active_mask, alphas, upper), betas)
    evals, evecs = jnp.linalg.eigh(T)
    e0 = evals[0]
    y0 = jnp.where(active_mask, evecs[:, 0], jnp.asarray(0.0, dtype=rdtype))
    if reorth:
        psi0 = y0.astype(V.dtype) @ V
    else:
        psi0 = _lanczos_reconstruct(matvec, v0, y0, alphas, betas)
    nrm = jnp.linalg.norm(psi0).real
    return e0, psi0 / jnp.where(nrm > 0, nrm, jnp.asarray(1.0, dtype=rdtype))


def lanczos_ground_state_restarted(
    matvec,
    v0: Array,
    *,
    m: int = 35,
    max_restarts: int = 5,
    tol: float = 1e-10,
    reorth: bool = False,
) -> tuple[Array, Array]:
    r"""Pure-JAX restarted Hermitian Lanczos ground state `(E0, psi0)`.

    Runs up to `max_restarts` Lanczos cycles of Krylov dimension `min(m, v0.size)`
    inside `jax.lax.while_loop`, terminating early once $\|H\psi - E_0\psi\|_2 \le \mathrm{tol}$.
    When `reorth=False` (default), uses two-pass $O(D)$-memory Lanczos; when
    `reorth=True`, uses single-pass full-reorthogonalized (CGS2) Lanczos.
    """
    v_arr = jnp.asarray(v0)
    shape = v_arr.shape
    m_eff = min(int(m), int(v_arr.size))
    if m_eff < 1:
        raise ValueError(f"Expected non-empty v0 and m >= 1, got shape={shape}, m={m}.")
    if max_restarts < 1:
        raise ValueError(f"Expected max_restarts >= 1, got {max_restarts}.")

    def mv_flat(vec: Array) -> Array:
        return matvec(vec.reshape(shape)).ravel()

    v_flat = v_arr.ravel()
    v_dtype = jnp.result_type(v_flat.dtype, jax.eval_shape(mv_flat, v_flat).dtype)
    v_cast = v_flat.astype(v_dtype)
    rdtype = v_cast.real.dtype
    one = jnp.asarray(1.0, dtype=rdtype)
    nrm0 = jnp.linalg.norm(v_cast).real
    v_init = v_cast / jnp.where(nrm0 > 0, nrm0, one)
    tol_arr = jnp.asarray(tol, dtype=rdtype)
    max_i = jnp.asarray(max_restarts, dtype=jnp.int32)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)

    def cond(carry):
        _, _, res, k = carry
        return (k < max_i) & (res > tol_arr)

    def body(carry):
        v, _, _, k = carry
        _, v_next = lanczos_ground_state(mv_flat, v, m=m_eff, reorth=reorth)
        hv = mv_flat(v_next)
        e_next = jnp.real(jnp.vdot(v_next, hv))
        res_next = jnp.linalg.norm(hv - e_next * v_next).real
        return v_next, e_next, res_next, k + one_i

    init_carry = (v_init, jnp.zeros((), dtype=rdtype), jnp.asarray(jnp.inf, dtype=rdtype), zero_i)
    v_fin, e_fin, _, _ = jax.lax.while_loop(cond, body, init_carry)
    return e_fin, v_fin.reshape(shape)


def lanczos_extremal_eigs(
    matvec,
    v0: Array,
    *,
    k: int = 2,
    m: int = 32,
    largest: bool = True,
    by_magnitude: bool = False,
) -> tuple[Array, Array]:
    r"""Single-pass CGS2 reorthogonalized Hermitian Lanczos extremal eigenpairs `(evals, evecs)`.

    Computes the `k` extremal eigenvalues and corresponding Ritz vectors of a Hermitian
    linear operator `matvec` using an `m`-dimensional Krylov subspace built from `v0`.

    Parameters
    ----------
    matvec : Callable[[Array], Array]
        Hermitian linear operator mapping shape `v0.shape` to `v0.shape`.
    v0 : Array
        Starting vector (arbitrary shape; flattened internally).
    k : int, optional
        Number of extremal eigenpairs to return (default `2`).
    m : int, optional
        Krylov subspace dimension (default `32`, clamped to `v0.size`).
    largest : bool, optional
        If `True` (default), return the `k` largest algebraic eigenvalues (descending);
        if `False`, return the `k` smallest algebraic eigenvalues (ascending).
    by_magnitude : bool, optional
        If `True`, select the `k` eigenvalues with largest absolute value $|\lambda|$
        (descending), useful for real symmetric transfer operators with negative
        subleading eigenvalues.

    Returns
    -------
    evals : Array
        Selected eigenvalues of shape `(k,)`.
    evecs : Array
        Corresponding normalized Ritz vectors of shape `(k, *v0.shape)`.
    """
    v_arr = jnp.asarray(v0)
    shape = v_arr.shape
    m_eff = min(int(m), int(v_arr.size))
    k_eff = min(int(k), m_eff)
    if k_eff < 1:
        raise ValueError(f"Expected non-empty v0 and k, m >= 1, got shape={shape}, k={k}, m={m}.")

    def mv_flat(vec: Array) -> Array:
        return matvec(vec.reshape(shape)).ravel()

    V, alphas, betas, active_mask, _ = _lanczos_reorth(mv_flat, v_arr.ravel(), m_eff)
    rdtype = alphas.dtype
    bound = (
        jnp.max(jnp.where(active_mask, jnp.abs(alphas), jnp.asarray(0.0, dtype=rdtype)))
        + 2.0 * jnp.sum(jnp.abs(betas))
        + jnp.asarray(1.0, dtype=rdtype)
    )
    if by_magnitude:
        pad_val = jnp.asarray(0.0, dtype=rdtype)
    elif largest:
        pad_val = -bound
    else:
        pad_val = bound

    T = _build_tridiag(jnp.where(active_mask, alphas, pad_val), betas)
    evals_all, evecs_all = jnp.linalg.eigh(T)
    if by_magnitude:
        order = jnp.argsort(-jnp.abs(evals_all))[:k_eff]
    elif largest:
        order = jnp.arange(m_eff - 1, m_eff - 1 - k_eff, -1)
    else:
        order = jnp.arange(k_eff)

    sel_evals = evals_all[order]
    sel_coeffs = jnp.where(active_mask[:, None], evecs_all[:, order], jnp.asarray(0.0, dtype=rdtype))
    # sel_coeffs: (m_eff, k_eff), V: (m_eff, D) -> (k_eff, D)
    ritz = sel_coeffs.T.astype(V.dtype) @ V
    norms = jnp.linalg.norm(ritz, axis=-1, keepdims=True).real
    ritz = ritz / jnp.where(norms > 0, norms, jnp.asarray(1.0, dtype=rdtype))
    return sel_evals, ritz.reshape((k_eff,) + shape)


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
        V, alphas, betas, _, norm0 = _lanczos_reorth(matvec, v0, m)
    else:
        alphas, betas, _, norm0 = _lanczos_tridiag(matvec, v0, m)
    T = _build_tridiag(alphas, betas)
    evals, evecs = jnp.linalg.eigh(T)
    factor = (-1j * dt) if imag else (-dt)
    # exp(factor * T) e_0 = evecs @ (exp(factor * evals) * evecs[0, :])
    coeffs = norm0 * (evecs @ (jnp.exp(factor * evals) * evecs[0, :]))
    if reorth:
        return coeffs.astype(jnp.result_type(V.dtype, coeffs.dtype)) @ V
    return _lanczos_reconstruct(matvec, v0, coeffs, alphas, betas)
