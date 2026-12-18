r"""Exact canonical (fixed-count) fermionic spectrum, sampling, exterior traces, and atomic Hubbard oracle.

Given $M$ fermionic modes with real mode costs $x \in \mathbb{R}^M$ ($w_j = e^{-x_j}$)
and fixed particle count $n \in \{0, 1, \dots, M\}$, the canonical distribution over
occupation bitstrings $b \in \{0, 1\}^M$ with $\sum_j b_j = n$ is

$$
p(b; x) = \frac{\exp(-x \cdot b)}{Z_0(x)}, \qquad
Z_0(x) = e_n(e^{-x_0}, \dots, e^{-x_{M-1}}) = \sum_{\sum_j b_j = n} e^{-x \cdot b}.
$$

All dynamic-programming passes center $x$ by $c = \frac{1}{M}\sum_j x_j$ before
scanning and restore $-n c$ to $\ln Z_0(x)$, making probabilities, marginals $m$,
covariances $\Sigma$, and entropy $S$ strictly invariant under uniform shifts
$x \mapsto x + \alpha \mathbf{1}$. Unreachable DP entries ($r > j$) are masked
with finite sentinels prior to `jnp.logaddexp`, keeping every order of JAX
automatic differentiation NaN-free.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.scipy.special import gammaln, logsumexp

from . import pfaffian


class CanonicalDPTables(NamedTuple):
    r"""Centered log-ESP and recursive canonical entropy DP tables of shape `(..., M + 1, n_occ + 1)`."""

    log_table: Array
    entropy_table: Array
    center: Array


class CanonicalStats(NamedTuple):
    r"""Canonical log-partition $\ln Z_0$, occupation marginals $m$, and entropy $S$ (nats)."""

    log_partition: Array
    marginals: Array
    entropy: Array


class CanonicalSample(NamedTuple):
    r"""Exact canonical occupation draw: binary `bits`, ascending `sorted_indices`, and `log_prob`."""

    bits: Array
    sorted_indices: Array
    log_prob: Array


class AtomicHubbardResult(NamedTuple):
    r"""Exact canonical atomic-limit Hubbard thermodynamics: $(\ln Z_{\mathcal{C}}, \langle D \rangle, S, \beta F)$."""

    log_Z: Array
    doublons: Array
    entropy: Array
    free_energy_beta: Array


def _to_index(val: int, name: str) -> int:
    if isinstance(val, bool) or not hasattr(val, "__index__"):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}.")
    return int(val.__index__())


def _validate_count(n_occ: int, n_modes: int, name: str = "n_occ") -> int:
    n = _to_index(n_occ, name)
    if n < 0 or n > n_modes:
        raise ValueError(f"{name}={n} out of range [0, {n_modes}].")
    return n


def _as_real_float(x: Array) -> Array:
    arr = jnp.asarray(x)
    if jnp.iscomplexobj(arr):
        raise ValueError(f"Expected real mode costs, got complex dtype {arr.dtype}.")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(jnp.asarray(0.0).dtype)
    return arr


def _run_batched_1d(fn, x: Array, *extra):
    """Apply `fn` across leading batch axes of 1D-trailing `x` (zero overhead when `x.ndim == 1`)."""
    if x.ndim == 1:
        return fn(x, *extra)
    batch = x.shape[:-1]
    flat_x = x.reshape((-1, x.shape[-1]))
    flat_extra = [e.reshape((-1,) + e.shape[len(batch) :]) for e in extra]
    out = jax.vmap(fn)(flat_x, *flat_extra)
    return jax.tree.map(lambda y: y.reshape(batch + y.shape[1:]), out)


def _binary_entropy_logit(delta: Array) -> Array:
    r"""Binary entropy $H_2(\sigma(\Delta)) = \mathrm{softplus}(-|\Delta|) + |\Delta|\,\sigma(-|\Delta|)$.

    Matches `fermions.mode_entropy` everywhere while keeping exact second
    derivatives at $\Delta = 0$ (where `jnp.abs` has zero subgradient).
    """
    a = jnp.where(delta >= 0, delta, -delta)
    return jax.nn.softplus(-a) + a * jax.nn.sigmoid(-a)


def _canonical_scan_1d(x: Array, n_occ: int) -> tuple[Array, Array, Array]:
    r"""Finite-masked shift-centered DP scan returning `(L_finite, S_table, center)` for 1D `x`."""
    M = x.shape[0]
    dtype = x.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    if M == 0:
        return (
            jnp.zeros((1, 1), dtype=dtype),
            jnp.zeros((1, 1), dtype=dtype),
            zero,
        )

    center = jnp.mean(x)
    x_c = x - center

    L0 = jnp.zeros((n_occ + 1,), dtype=dtype)
    S0 = jnp.zeros((n_occ + 1,), dtype=dtype)
    zero1 = jnp.zeros((1,), dtype=dtype)
    r = jnp.arange(n_occ + 1)

    def step(carry, inputs):
        L_prev, S_prev = carry
        idx, x_j = inputs
        can_skip = r <= idx
        can_take = (r >= 1) & (r <= idx + 1)
        both = can_skip & can_take

        L_take = -x_j + jnp.concatenate((zero1, L_prev[:-1]))
        S_take = jnp.concatenate((zero1, S_prev[:-1]))

        L_both = jnp.logaddexp(L_prev, L_take)
        next_L = jnp.where(
            both,
            L_both,
            jnp.where(can_take, L_take, jnp.where(can_skip, L_prev, zero)),
        )

        delta = L_take - L_prev
        q = jax.nn.sigmoid(delta)
        one_minus_q = jax.nn.sigmoid(-delta)
        S_both = _binary_entropy_logit(delta) + one_minus_q * S_prev + q * S_take
        next_S = jnp.where(
            both,
            S_both,
            jnp.where(can_take, S_take, jnp.where(can_skip, S_prev, zero)),
        )
        return (next_L, next_S), (next_L, next_S)

    _, (L_rows, S_rows) = lax.scan(step, (L0, S0), (jnp.arange(M), x_c))
    L_finite = jnp.concatenate((L0[None, :], L_rows), axis=0)
    S_table = jnp.concatenate((S0[None, :], S_rows), axis=0)
    return L_finite, S_table, center


def canonical_dp_tables(x: Array, n_occ: int) -> CanonicalDPTables:
    r"""Shift-centered log-ESP table $L_{j,r}$ and recursive entropy table $S_{j,r}$.

    Parameters
    ----------
    x : Array
        Real mode costs of shape `(..., M)` with single-mode weights $w_j = e^{-x_j}$.
    n_occ : int
        Fixed occupation number $0 \le n_{\mathrm{occ}} \le M$.

    Returns
    -------
    CanonicalDPTables
        NamedTuple `(log_table, entropy_table, center)` where `log_table` and
        `entropy_table` have shape `(..., M + 1, n_occ + 1)` and `center` has
        shape `(...,)`. For reachable entries ($0 \le r \le j$),
        $\ln e_r(e^{-x_0}, \dots, e^{-x_{j-1}}) = L_{j, r} - r\,c$; unreachable
        entries ($r > j$) are $-\infty$ in `log_table` and $0$ in `entropy_table`.
    """
    x = _as_real_float(x)
    if x.ndim < 1:
        raise ValueError(f"Expected x with at least 1 axis, got shape {x.shape}.")
    M = x.shape[-1]
    n = _validate_count(n_occ, M)

    def _one(x1: Array) -> CanonicalDPTables:
        L_finite, S_table, center = _canonical_scan_1d(x1, n)
        reachable = jnp.arange(n + 1)[None, :] <= jnp.arange(M + 1)[:, None]
        neg_inf = jnp.asarray(-jnp.inf, dtype=x1.dtype)
        log_table = jnp.where(reachable, L_finite, neg_inf)
        return CanonicalDPTables(log_table=log_table, entropy_table=S_table, center=center)

    return _run_batched_1d(_one, x)


def _log_Z_and_S_1d(x: Array, n: int) -> tuple[Array, Array]:
    M = x.shape[0]
    dtype = x.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    if n == 0:
        return zero, zero
    if n == M:
        return -jnp.sum(x), zero
    L_finite, S_table, center = _canonical_scan_1d(x, n)
    log_Z = L_finite[M, n] - jnp.asarray(n, dtype=dtype) * center
    return log_Z, S_table[M, n]


@jax.jit(static_argnames="n_occ")
def canonical_log_partition(x: Array, n_occ: int) -> Array:
    r"""Canonical log-partition function $\ln Z_0(x) = \ln e_{n_{\mathrm{occ}}}(e^{-x})$.

    Handles empty ($n = 0 \implies \ln Z_0 = 0$) and full ($n = M \implies \ln Z_0 = -\sum_j x_j$)
    sectors in $O(M)$ and general sectors via the shift-centered log-ESP DP in $O(M n)$.
    """
    x = _as_real_float(x)
    if x.ndim < 1:
        raise ValueError(f"Expected x with at least 1 axis, got shape {x.shape}.")
    n = _validate_count(n_occ, x.shape[-1])
    return _run_batched_1d(lambda x1: _log_Z_and_S_1d(x1, n)[0], x)


@jax.jit(static_argnames="n_occ")
def canonical_entropy(x: Array, n_occ: int) -> Array:
    r"""Cancellation-free recursive canonical von Neumann entropy $S(x)$ in nats.

    Propagates

    $$
    S_{j, r} = H_2(\Delta_{j, r}) + (1 - q_{j, r})\, S_{j-1, r} + q_{j, r}\, S_{j-1, r-1},
    $$

    with $\Delta_{j, r} = -\tilde{x}_j + L_{j-1, r-1} - L_{j-1, r}$ and
    $q_{j, r} = \sigma(\Delta_{j, r})$, guaranteeing non-negativity, zero
    catastrophic cancellation at large $|x|$, exact shift invariance, and exact
    degenerate-shell residual entropy $\ln\binom{d}{k}$ as $T \to 0$.
    """
    x = _as_real_float(x)
    if x.ndim < 1:
        raise ValueError(f"Expected x with at least 1 axis, got shape {x.shape}.")
    n = _validate_count(n_occ, x.shape[-1])
    return _run_batched_1d(lambda x1: _log_Z_and_S_1d(x1, n)[1], x)


def _marginals_1d(x: Array, n: int) -> Array:
    M = x.shape[0]
    if n == 0:
        return jnp.zeros_like(x)
    if n == M:
        return jnp.ones_like(x)
    return -jax.grad(lambda z: _log_Z_and_S_1d(z, n)[0])(x)


@jax.jit(static_argnames="n_occ")
def canonical_marginals(x: Array, n_occ: int) -> Array:
    r"""Canonical occupation marginals $m_j = \langle b_j \rangle = -\partial_{x_j} \ln Z_0(x)$."""
    x = _as_real_float(x)
    if x.ndim < 1:
        raise ValueError(f"Expected x with at least 1 axis, got shape {x.shape}.")
    n = _validate_count(n_occ, x.shape[-1])
    return _run_batched_1d(lambda x1: _marginals_1d(x1, n), x)


@jax.jit(static_argnames="n_occ")
def canonical_stats(x: Array, n_occ: int) -> CanonicalStats:
    r"""Return `CanonicalStats(log_partition, marginals, entropy)` in a single DP pass."""
    x = _as_real_float(x)
    if x.ndim < 1:
        raise ValueError(f"Expected x with at least 1 axis, got shape {x.shape}.")
    M = x.shape[-1]
    n = _validate_count(n_occ, M)

    def _one(x1: Array) -> CanonicalStats:
        dtype = x1.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        if n == 0:
            return CanonicalStats(zero, jnp.zeros_like(x1), zero)
        if n == M:
            return CanonicalStats(-jnp.sum(x1), jnp.ones_like(x1), zero)
        (log_Z, S), grad_x = jax.value_and_grad(lambda z: _log_Z_and_S_1d(z, n), has_aux=True)(x1)
        return CanonicalStats(log_partition=log_Z, marginals=-grad_x, entropy=S)

    return _run_batched_1d(_one, x)


def canonical_covariance_hvp(x: Array, n_occ: int, v: Array) -> Array:
    r"""Exact $O(M n)$ covariance-vector product $\Sigma v = -\mathrm{jvp}(m, (x,), (v,))$.

    Satisfies $\Sigma_{ij} = \mathrm{Cov}(b_i, b_j) = -\partial_{x_j} m_i$,
    $\Sigma \mathbf{1} = 0$, and $\nabla_x S = -\Sigma x$.
    """
    x = _as_real_float(x)
    v = _as_real_float(v)
    if x.ndim < 1:
        raise ValueError(f"Expected x with at least 1 axis, got shape {x.shape}.")
    if v.shape != x.shape:
        raise ValueError(f"Tangent v shape {v.shape} must match x shape {x.shape}.")
    dtype = jnp.result_type(x.dtype, v.dtype)
    x = x.astype(dtype, copy=False)
    v = v.astype(dtype, copy=False)
    M = x.shape[-1]
    n = _validate_count(n_occ, M)

    def _one(x1: Array, v1: Array) -> Array:
        if n == 0 or n == M:
            return jnp.zeros_like(x1)
        _, dm = jax.jvp(lambda z: _marginals_1d(z, n), (x1,), (v1,))
        return -dm

    return _run_batched_1d(_one, x, v)


@jax.jit(static_argnames="n_occ")
def canonical_covariance(x: Array, n_occ: int) -> Array:
    r"""Exact $M \times M$ canonical occupation covariance $\Sigma_{ij} = \mathrm{Cov}(b_i, b_j)$."""
    x = _as_real_float(x)
    if x.ndim < 1:
        raise ValueError(f"Expected x with at least 1 axis, got shape {x.shape}.")
    M = x.shape[-1]
    n = _validate_count(n_occ, M)

    def _one(x1: Array) -> Array:
        if n == 0 or n == M:
            return jnp.zeros((M, M), dtype=x1.dtype)
        return -jax.jacfwd(lambda z: _marginals_1d(z, n))(x1)

    return _run_batched_1d(_one, x)


def canonical_sample(
    key: Array,
    x: Array,
    n_occ: int,
    n_samples: int | None = None,
) -> CanonicalSample:
    r"""Exact $O(M)$ backward canonical sampler given mode costs $x \in \mathbb{R}^M$ and count $n_{\mathrm{occ}}$.

    Computes the shift-centered log-ESP table once in $O(M n)$ and scans
    backwards over $j = M - 1, \dots, 0$ using conditional Bernoulli logits
    $\Delta_{j, r} = -\tilde{x}_j + L_{j, r-1} - L_{j, r}$, handling forced
    moves ($r = 0$ and $r = j + 1$) directly.

    Returns `CanonicalSample(bits, sorted_indices, log_prob)` with shapes:
    - `(M,)`, `(n_occ,)`, `()` when `n_samples is None`;
    - `(n_samples, M)`, `(n_samples, n_occ)`, `(n_samples,)` when `n_samples` is an int.
    """
    x = _as_real_float(x)
    if x.ndim != 1:
        raise ValueError(f"canonical_sample expects 1D mode costs x, got shape {x.shape}.")
    M = x.shape[0]
    n = _validate_count(n_occ, M)
    if n_samples is not None:
        ns = _to_index(n_samples, "n_samples")
        if ns < 0:
            raise ValueError(f"n_samples must be non-negative, got {ns}.")
    else:
        ns = None

    dtype = x.dtype
    zero = jnp.asarray(0.0, dtype=dtype)

    if n == 0:
        if ns is None:
            return CanonicalSample(
                bits=jnp.zeros((M,), dtype=jnp.int32),
                sorted_indices=jnp.empty((0,), dtype=jnp.int32),
                log_prob=zero,
            )
        return CanonicalSample(
            bits=jnp.zeros((ns, M), dtype=jnp.int32),
            sorted_indices=jnp.empty((ns, 0), dtype=jnp.int32),
            log_prob=jnp.zeros((ns,), dtype=dtype),
        )

    if n == M:
        if ns is None:
            return CanonicalSample(
                bits=jnp.ones((M,), dtype=jnp.int32),
                sorted_indices=jnp.arange(M, dtype=jnp.int32),
                log_prob=zero,
            )
        return CanonicalSample(
            bits=jnp.ones((ns, M), dtype=jnp.int32),
            sorted_indices=jnp.broadcast_to(jnp.arange(M, dtype=jnp.int32), (ns, M)).copy(),
            log_prob=jnp.zeros((ns,), dtype=dtype),
        )

    L_finite, _, center = _canonical_scan_1d(x, n)
    x_c = x - center
    log_Z_c = L_finite[M, n]
    L_prev_rows = L_finite[:-1]  # row j is L_{j, :} (prefix of modes 0..j-1)
    j_indices = jnp.arange(M, dtype=jnp.int32)

    def _draw_one(draw_key: Array) -> CanonicalSample:
        step_keys = jax.random.split(draw_key, M)
        init_r = jnp.asarray(n, dtype=jnp.int32)
        init_idx = jnp.zeros((n,), dtype=jnp.int32)

        def bwd_step(carry, inputs):
            r, indices = carry
            j, x_j, L_j, subkey = inputs
            r_safe = jnp.clip(r, 0, n)
            rm1_safe = jnp.clip(r - 1, 0, n)
            delta = -x_j + L_j[rm1_safe] - L_j[r_safe]
            draw = jax.random.bernoulli(subkey, jax.nn.sigmoid(delta))
            forced_skip = r <= 0
            forced_take = r >= (j + 1)
            take = jnp.where(forced_skip, False, jnp.where(forced_take, True, draw))
            bit = take.astype(jnp.int32)
            slot = jnp.clip(r - 1, 0, n - 1)
            indices = indices.at[slot].set(jnp.where(take, j, indices[slot]))
            return (r - bit, indices), bit

        (_, sorted_indices), bits = lax.scan(
            bwd_step,
            (init_r, init_idx),
            (j_indices, x_c, L_prev_rows, step_keys),
            reverse=True,
        )
        # Shift-invariant log-probability: -(x_c + c) @ bits - (log_Z_c - n * c) = -x_c @ bits - log_Z_c.
        log_prob = -jnp.sum(x_c * bits.astype(dtype)) - log_Z_c
        return CanonicalSample(bits=bits, sorted_indices=sorted_indices, log_prob=log_prob)

    if ns is None:
        return _draw_one(key)
    keys = jax.random.split(key, ns)
    return jax.vmap(_draw_one)(keys)


def _auto_tilt(A: Array, n_occ: int) -> Array:
    r"""Stop-gradient positive tilt $s$ keeping $s^n C_n(A)$ and its derivatives $O(1)$-balanced.

    Uses $s^{-1} = \max(\sqrt{\sigma_n \sigma_{n+1}}, \frac{1}{2}\sigma_n)$ whenever
    $\sigma_n$ is above the SVD roundoff floor $16 M \varepsilon \sigma_1$, and falls
    back to $s^{-1} = \sigma_1$ (or $1$) for rank-deficient matrices so higher-order
    Fourier components never swamp derivatives of $C_n(A)$.
    """
    sv = lax.stop_gradient(jnp.linalg.svd(A, compute_uv=False))
    M = A.shape[-1]
    s_hi = sv[..., n_occ - 1]
    s_lo = sv[..., n_occ]
    s_max = sv[..., 0]
    rdtype = A.real.dtype
    one = jnp.asarray(1.0, dtype=rdtype)
    half = jnp.asarray(0.5, dtype=rdtype)
    zero = jnp.asarray(0.0, dtype=rdtype)
    tiny_floor = jnp.asarray(jnp.finfo(rdtype).tiny ** 0.5, dtype=rdtype)
    tol = jnp.maximum(
        jnp.asarray(16.0 * M * jnp.finfo(rdtype).eps, dtype=rdtype) * s_max,
        tiny_floor,
    )
    hi_pos = s_hi > tol
    lo_pos = s_lo > tol
    any_pos = s_max > tiny_floor
    safe_hi = jnp.where(hi_pos, s_hi, one)
    safe_lo = jnp.where(lo_pos, s_lo, zero)
    geom = jnp.sqrt(safe_hi) * jnp.sqrt(safe_lo)
    scale_hi = jnp.maximum(geom, half * safe_hi)
    scale = jnp.where(hi_pos, scale_hi, jnp.where(any_pos, s_max, one))
    return one / scale


def exterior_trace_fourier(
    A: Array,
    n_occ: int,
    *,
    tilt: float | Array | None = None,
) -> Array:
    r"""Exact tilted Fourier exterior-power trace $C_{n}(A) = \mathrm{tr}(\Lambda^{n} A)$.

    Evaluates

    $$
    C_n(A) = \frac{1}{m s^n} \sum_{w^m = 1} w^{-n}\, \det_{\mathrm{smooth}}(I + w s A)
    $$

    for the smallest odd integer $m \ge M + 1$, where $A$ has shape `(..., M, M)`
    (real or complex, possibly non-Hermitian or singular). Uses `pfaffian.det_smooth`
    so derivatives stay smooth and exact even when $A$ or $I + w s A$ is singular.
    """
    A = jnp.asarray(A)
    if A.ndim < 2 or A.shape[-2] != A.shape[-1]:
        raise ValueError(f"Expected square matrix A with shape (..., M, M), got {A.shape}.")
    if not (jnp.issubdtype(A.dtype, jnp.floating) or jnp.issubdtype(A.dtype, jnp.complexfloating)):
        A = A.astype(jnp.asarray(0.0).dtype)
    M = A.shape[-1]
    n = _validate_count(n_occ, M)

    if n == 0:
        return jnp.ones(A.shape[:-2], dtype=A.dtype)
    if n == M:
        return pfaffian.det_smooth(A)

    m = M + 1 + (M % 2)
    rdtype = A.real.dtype
    cdtype = jnp.result_type(A.dtype, jnp.complex64)

    if tilt is None:
        s = _auto_tilt(A, n)
    else:
        s = jnp.asarray(tilt, dtype=rdtype)

    k = jnp.arange(m, dtype=rdtype)
    angles = (jnp.asarray(2.0 * jnp.pi / m, dtype=rdtype)) * k
    im_unit = jnp.asarray(1j, dtype=cdtype)
    w = jnp.exp(im_unit * angles)
    w_inv_n = jnp.exp(-im_unit * (jnp.asarray(n, dtype=rdtype) * angles))

    eye = jnp.eye(M, dtype=cdtype)
    ws = w * s[..., None]
    M_batch = eye + ws[..., None, None] * A.astype(cdtype)[..., None, :, :]
    dets = pfaffian.det_smooth(M_batch)
    raw = jnp.sum(w_inv_n * dets, axis=-1) / jnp.asarray(m, dtype=rdtype)
    res = raw * jnp.exp(-jnp.asarray(n, dtype=rdtype) * jnp.log(s))
    if jnp.iscomplexobj(A):
        return res.astype(A.dtype)
    return res.real.astype(A.dtype)


def _log_binom(n: Array, k: Array) -> Array:
    return gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)


def atomic_hubbard_canonical(
    n_sites: int,
    n_dn: int,
    n_up: int,
    beta_U: float | Array,
) -> AtomicHubbardResult:
    r"""Exact $O(L)$ canonical combinatorial oracle for the atomic-limit Hubbard model ($t = 0$).

    For $H = U \sum_{i=1}^L n_{i\downarrow} n_{i\uparrow}$ at fixed counts
    $(N_\downarrow, N_\uparrow)$, evaluates

    $$
    \ln Z_{\mathcal{C}} = \ln\binom{L}{N_\downarrow}
    + \mathrm{logsumexp}_{k = k_{\min}}^{k_{\max}}
      \left[\ln\binom{N_\downarrow}{k} + \ln\binom{L - N_\downarrow}{N_\uparrow - k} - \beta U\, k\right],
    $$

    with $k_{\min} = \max(0, N_\downarrow + N_\uparrow - L)$ and
    $k_{\max} = \min(N_\downarrow, N_\uparrow)$. Returns
    `AtomicHubbardResult(log_Z, doublons, entropy, free_energy_beta)` where
    $\langle D \rangle = -\partial \ln Z_{\mathcal{C}} / \partial(\beta U)$,
    $S = \ln Z_{\mathcal{C}} + (\beta U)\langle D \rangle$, and
    $\beta F = -\ln Z_{\mathcal{C}}$.
    """
    L = _to_index(n_sites, "n_sites")
    if L < 0:
        raise ValueError(f"n_sites must be non-negative, got {L}.")
    nd = _validate_count(n_dn, L, name="n_dn")
    nu = _validate_count(n_up, L, name="n_up")

    bU = _as_real_float(beta_U)
    dtype = bU.dtype

    k_min = max(0, nd + nu - L)
    k_max = min(nd, nu)
    ks = jnp.arange(k_min, k_max + 1, dtype=dtype)

    L_f = jnp.asarray(L, dtype=dtype)
    nd_f = jnp.asarray(nd, dtype=dtype)
    nu_f = jnp.asarray(nu, dtype=dtype)
    log_binom_dn = _log_binom(L_f, nd_f)
    log_mult = _log_binom(nd_f, ks) + _log_binom(L_f - nd_f, nu_f - ks)

    def _single(tau: Array) -> AtomicHubbardResult:
        def _log_Z(t: Array) -> Array:
            return log_binom_dn + logsumexp(log_mult - t * ks)

        log_Z, d_log_Z = jax.value_and_grad(_log_Z)(tau)
        doublons = -d_log_Z
        entropy = log_Z + tau * doublons
        free_energy_beta = -log_Z
        return AtomicHubbardResult(
            log_Z=log_Z,
            doublons=doublons,
            entropy=entropy,
            free_energy_beta=free_energy_beta,
        )

    if bU.ndim == 0:
        return _single(bU)
    flat = jax.vmap(_single)(bU.ravel())
    return jax.tree.map(lambda y: y.reshape(bU.shape), flat)
