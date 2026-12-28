r"""Exact Fock-basis Slater determinant amplitudes, $O(L n^2)$ sampling, and Jordan–Wigner hop combinatorics.

Layer-0 pure-JAX primitives backing Fock-space spin-controlled unitary
transformations. All routines follow `NOTATION.md` (down-then-up spin-orbital
ordering, ascending occupied site indices $|I\rangle = c_{i_0}^\dagger \cdots
c_{i_{n-1}}^\dagger |0\rangle$ with $i_0 < \dots < i_{n-1}$).
"""

import math
from itertools import combinations
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from . import pfaffian


class SlaterFockSample(NamedTuple):
    r"""Exact projection-determinantal Fock draw: ascending `sorted_indices` and Born `log_prob`."""

    sorted_indices: Array
    log_prob: Array


class HubbardConnectedHops(NamedTuple):
    r"""Static-shape connected single-electron hops for down and up spins on undirected bonds `(i, j)`.

    For each undirected bond $e = (i, j)$ with hopping amplitude $t_e = h_{ij}$
    (representing $t_e c_i^\dagger c_j + t_e^* c_j^\dagger c_i$ in the Hamiltonian),
    at most one hopping direction is valid for a given bra bitstring $s$:

    - If $(s_i, s_j) = (1, 0)$, the connected ket $s'$ has $(s'_i, s'_j) = (0, 1)$
      and matrix element $H_{s, s'} = \langle s | t_e c_i^\dagger c_j | s' \rangle = t_e\,\eta(s; i, j)$.
    - If $(s_i, s_j) = (0, 1)$, the connected ket $s'$ has $(s'_i, s'_j) = (1, 0)$
      and matrix element $H_{s, s'} = \langle s | t_e^* c_j^\dagger c_i | s' \rangle = t_e^*\,\eta(s; i, j)$.
    """

    dn_valid: Array
    dn_signs: Array
    dn_hop_weights: Array
    dn_matrix_elements: Array
    dn_bits: Array
    dn_indices: Array
    up_valid: Array
    up_signs: Array
    up_hop_weights: Array
    up_matrix_elements: Array
    up_bits: Array
    up_indices: Array


def to_index(val: int, name: str) -> int:
    """Return `val` as a Python integer; `name` labels the error for a Boolean or non-integer."""
    if isinstance(val, bool) or not hasattr(val, "__index__"):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}.")
    return int(val.__index__())


def sector_indices(n_sites: int, n_occ: int) -> np.ndarray:
    r"""Occupied sites of all $\binom{L}{n}$ configurations in lexicographic order, shape `(D, n_occ)`."""
    sites = np.array(list(combinations(range(n_sites), n_occ)), dtype=np.int32)
    return sites.reshape(math.comb(n_sites, n_occ), n_occ)


def indices_to_bits(indices: Array, n_sites: int) -> Array:
    r"""Convert occupied site indices `(..., n_occ)` into binary occupation bitstrings `(..., n_sites)`."""
    L = to_index(n_sites, "n_sites")
    if L < 0:
        raise ValueError(f"n_sites must be non-negative, got {L}.")
    idx = jnp.asarray(indices, dtype=jnp.int32)
    if idx.ndim < 1:
        raise ValueError(f"Expected indices with at least 1 axis, got shape {idx.shape}.")
    batch = idx.shape[:-1]
    n_occ = idx.shape[-1]
    if n_occ == 0:
        return jnp.zeros(batch + (L,), dtype=jnp.int32)

    def _one(ind: Array) -> Array:
        return jnp.zeros((L,), dtype=jnp.int32).at[ind].set(jnp.int32(1))

    if not batch:
        return _one(idx)
    flat = idx.reshape((-1, n_occ))
    return jax.vmap(_one)(flat).reshape(batch + (L,))


def bits_to_indices(bits: Array, n_occ: int) -> Array:
    r"""Convert binary occupation bitstrings `(..., L)` into sorted indices `(..., n_occ)`."""
    n = to_index(n_occ, "n_occ")
    b = jnp.asarray(bits, dtype=jnp.int32)
    if b.ndim < 1:
        raise ValueError(f"Expected bits with at least 1 axis, got shape {b.shape}.")
    L = b.shape[-1]
    if n < 0 or n > L:
        raise ValueError(f"n_occ={n} out of range [0, {L}].")
    batch = b.shape[:-1]
    if n == 0:
        return jnp.empty(batch + (0,), dtype=jnp.int32)

    def _one(row: Array) -> Array:
        return jnp.nonzero(row, size=n)[0].astype(jnp.int32)

    if not batch:
        return _one(b)
    flat = b.reshape((-1, L))
    return jax.vmap(_one)(flat).reshape(batch + (n,))


def hopping_matrix_to_edges(hopping: Array) -> tuple[Array, Array, Array]:
    r"""Extract static-shape upper-triangular undirected `(edges, t_edge, onsite)` from Hermitian `hopping`."""
    h = jnp.asarray(hopping)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError(f"Expected square 2D hopping matrix, got shape {h.shape}.")
    L = h.shape[0]
    i, j = jnp.triu_indices(L, k=1)
    edges = jnp.stack((i, j), axis=-1).astype(jnp.int32)
    t_edge = h[i, j]
    onsite = jnp.diagonal(h).real
    return edges, t_edge, onsite


def _gather_slater_submatrix(W: Array, indices: Array) -> tuple[Array, tuple[int, ...]]:
    W = jnp.asarray(W)
    if not (jnp.issubdtype(W.dtype, jnp.floating) or jnp.issubdtype(W.dtype, jnp.complexfloating)):
        W = W.astype(jnp.asarray(0.0).dtype)
    if W.ndim < 2:
        raise ValueError(f"Expected orbital frame W of shape (..., L, n_occ), got {W.shape}.")
    idx = jnp.asarray(indices, dtype=jnp.int32)
    if idx.ndim < 1:
        raise ValueError(f"Expected indices of shape (..., n_occ), got {idx.shape}.")
    n_occ = W.shape[-1]
    if idx.shape[-1] != n_occ:
        raise ValueError(
            f"Occupied index count {idx.shape[-1]} does not match frame column count {n_occ}."
        )
    batch = jnp.broadcast_shapes(W.shape[:-2], idx.shape[:-1])
    if n_occ == 0:
        return jnp.empty(batch + (0, 0), dtype=W.dtype), batch
    if W.ndim == 2:
        M = W[idx, :]
    else:
        W_b = jnp.broadcast_to(W, batch + W.shape[-2:])
        idx_b = jnp.broadcast_to(idx, batch + (n_occ,))
        M = jnp.take_along_axis(W_b, idx_b[..., :, None], axis=-2)
    return M, batch


def slater_fock_amplitude(W: Array, indices: Array) -> Array:
    r"""Exact signed Fock amplitude $\langle I | W \rangle = \det_{\mathrm{smooth}}(W[I, :])$.

    Uses `pfaffian.det_smooth` so raw gradients and higher derivatives stay smooth
    and exact through Slater nodal zeros. Returns `1` for the empty sector
    ($n_{\mathrm{occ}} = 0$). Supports arbitrary broadcastable leading batch axes
    on `W` `(..., L, n_occ)` and `indices` `(..., n_occ)`.
    """
    M, batch = _gather_slater_submatrix(W, indices)
    if M.shape[-1] == 0:
        return jnp.ones(batch, dtype=M.dtype)
    return pfaffian.det_smooth(M)


def slater_fock_log_amplitude(W: Array, indices: Array) -> tuple[Array, Array]:
    r"""Signed log-amplitude `(sign, logabs)` of $\det(W[I, :])$ via `fermix.slogdet`.

    Satisfies $\text{sign} \cdot \exp(\text{logabs}) = \det(W[I, :])$, with
    `sign = 1` and `logabs = 0` when $n_{\mathrm{occ}} = 0$. The derivatives diverge where the
    determinant vanishes; those of `slater_fock_amplitude` do not.
    """
    M, batch = _gather_slater_submatrix(W, indices)
    if M.shape[-1] == 0:
        return jnp.ones(batch, dtype=M.dtype), jnp.zeros(batch, dtype=M.real.dtype)
    return pfaffian._fermix_call("slogdet", M)


@jax.jit(static_argnames="n_samples")
def sample_slater_fock(
    key: Array,
    W: Array,
    n_samples: int | None = None,
) -> SlaterFockSample:
    r"""Exact $O(L n^2)$ projection-determinantal Fock sampler for an orthonormal frame $W \in \mathbb{C}^{L \times n}$.

    Runs an exact `jax.lax.scan` over the $n$ particles, sequentially drawing
    site $i_k$ with marginal probability $P_{k, ii} / (n - k) = \|Q_k[i, :]\|_2^2 / (n - k)$
    and downdating the rank-$(n-k)$ basis $Q_k$ ($P_k = Q_k Q_k^\dagger$) via the
    exact Schur complement $Q_{k+1} = Q_k (I_n - \hat{u}_k \hat{u}_k^\dagger)$ with
    $\hat{u}_k = Q_k[i_k, :]^\dagger / \|Q_k[i_k, :]\|_2$.

    Returns `SlaterFockSample(sorted_indices, log_prob)` where `sorted_indices`
    has ascending occupied sites and `log_prob` equals $\ln |\det W[I, :]|^2$.
    """
    W = jnp.asarray(W)
    if not (jnp.issubdtype(W.dtype, jnp.floating) or jnp.issubdtype(W.dtype, jnp.complexfloating)):
        W = W.astype(jnp.asarray(0.0).dtype)
    if W.ndim != 2:
        raise ValueError(f"sample_slater_fock expects 2D frame W of shape (L, n), got {W.shape}.")
    L, n = W.shape
    if n > L:
        raise ValueError(f"Frame has more occupied columns ({n}) than sites ({L}).")
    if n_samples is not None:
        ns = to_index(n_samples, "n_samples")
        if ns < 0:
            raise ValueError(f"n_samples must be non-negative, got {ns}.")
    else:
        ns = None

    rdtype = W.real.dtype
    zero = jnp.asarray(0.0, dtype=rdtype)

    if n == 0:
        if ns is None:
            return SlaterFockSample(
                sorted_indices=jnp.empty((0,), dtype=jnp.int32),
                log_prob=zero,
            )
        return SlaterFockSample(
            sorted_indices=jnp.empty((ns, 0), dtype=jnp.int32),
            log_prob=jnp.zeros((ns,), dtype=rdtype),
        )

    if n == L:
        all_idx = jnp.arange(L, dtype=jnp.int32)
        if ns is None:
            return SlaterFockSample(sorted_indices=all_idx, log_prob=zero)
        return SlaterFockSample(
            sorted_indices=jnp.broadcast_to(all_idx, (ns, L)).copy(),
            log_prob=jnp.zeros((ns,), dtype=rdtype),
        )

    is_cplx = jnp.iscomplexobj(W)
    neg_one = jnp.asarray(-1.0, dtype=rdtype)
    tiny = jnp.asarray(jnp.finfo(rdtype).tiny, dtype=rdtype)

    def _draw_one(draw_key: Array) -> SlaterFockSample:
        step_keys = jax.random.split(draw_key, n)
        init_used = jnp.zeros((L,), dtype=jnp.bool_)

        def scan_step(carry, subkey):
            Q, used, log_p = carry
            if is_cplx:
                row_sq = jnp.sum(Q.real * Q.real + Q.imag * Q.imag, axis=-1)
            else:
                row_sq = jnp.sum(Q * Q, axis=-1)
            weights = jnp.where(used, zero, jnp.maximum(row_sq, zero))
            total = jnp.maximum(jnp.sum(weights), tiny)
            probs = weights / total

            u = jax.random.uniform(subkey, dtype=rdtype)
            cdf = jnp.cumsum(probs)
            # Equal to cdf[-1], with which XLA cannot compile a batch of 64 modes for an A100 (JAX 0.12.1).
            cdf = cdf / jnp.maximum(jnp.max(cdf), tiny)
            cand = (cdf > u) & (~used)
            site = jnp.where(
                jnp.any(cand),
                jnp.argmax(cand),
                jnp.argmax(jnp.where(~used, weights, neg_one)),
            ).astype(jnp.int32)

            v = Q[site, :]
            norm_sq = jnp.maximum(row_sq[site], tiny)
            inv_norm = jax.lax.rsqrt(norm_sq)
            u_vec = (v.conj() if is_cplx else v) * inv_norm
            proj = Q @ u_vec
            u_row = u_vec.conj() if is_cplx else u_vec
            used_next = used.at[site].set(True)
            Q_next = jnp.where(used_next[:, None], 0, Q - proj[:, None] * u_row[None, :])
            log_p_next = log_p + jnp.log(norm_sq)
            return (Q_next, used_next, log_p_next), site

        (_, _, log_prob), sites = lax.scan(scan_step, (W, init_used, zero), step_keys)
        return SlaterFockSample(sorted_indices=jnp.sort(sites), log_prob=log_prob)

    if ns is None:
        return _draw_one(key)
    keys = jax.random.split(key, ns)
    return jax.vmap(_draw_one)(keys)


def single_hop_sign(bits: Array, i: Array | int, j: Array | int) -> Array:
    r"""Exact Jordan–Wigner sign $(-1)^{\#\{k : \min(i,j) < k < \max(i,j),\; \text{bits}[k]=1\}}$ for $c_i^\dagger c_j |s\rangle$.

    Valid for $i \neq j$ when moving a fermion between sites $i$ and $j$. Because
    the open interval $(\min(i, j), \max(i, j))$ excludes both endpoints, the sign
    is identical evaluated on either the source or target bitstring.
    """
    b = jnp.asarray(bits, dtype=jnp.int32)
    if b.ndim < 1:
        raise ValueError(f"Expected bits with at least 1 axis, got shape {b.shape}.")
    L = b.shape[-1]
    i_arr = jnp.asarray(i, dtype=jnp.int32)
    j_arr = jnp.asarray(j, dtype=jnp.int32)
    lo = jnp.minimum(i_arr, j_arr)
    hi = jnp.maximum(i_arr, j_arr)
    k = jnp.arange(L, dtype=jnp.int32)
    between = (k > lo[..., None]) & (k < hi[..., None])
    n_between = jnp.sum(jnp.where(between, b, jnp.int32(0)), axis=-1)
    return jnp.where((n_between & jnp.int32(1)) == 0, jnp.int32(1), jnp.int32(-1))


def single_spin_hops(
    bits: Array,
    edges: Array,
    t_edge: Array,
    n_occ: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Hops of one spin species along every edge, starting from the occupation `bits`.

    Returns `(valid, signs, hop_weights, matrix_elements, out_bits, out_indices)`
    with one row per edge; a blocked hop has `valid=False`, zero weight, and the
    input configuration as output.
    """
    L = bits.shape[0]
    E = edges.shape[0]
    dtype = t_edge.dtype
    zero_t = jnp.asarray(0.0, dtype=dtype)

    if E == 0:
        return (
            jnp.zeros((0,), dtype=jnp.bool_),
            jnp.ones((0,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=dtype),
            jnp.zeros((0,), dtype=dtype),
            jnp.zeros((0, L), dtype=jnp.int32),
            jnp.zeros((0, n_occ), dtype=jnp.int32),
        )

    i_idx = edges[:, 0]
    j_idx = edges[:, 1]
    b_i = bits[i_idx]
    b_j = bits[j_idx]
    distinct = i_idx != j_idx
    fwd = distinct & (b_i == 1) & (b_j == 0)
    bwd = distinct & (b_i == 0) & (b_j == 1)
    valid = fwd | bwd

    signs = single_hop_sign(bits, i_idx, j_idx)
    hop_weights = jnp.where(fwd, t_edge, jnp.where(bwd, jnp.conj(t_edge), zero_t))
    matrix_elements = hop_weights * signs.astype(dtype)

    base_indices = bits_to_indices(bits, n_occ) if n_occ > 0 else jnp.empty((0,), dtype=jnp.int32)

    def _one_edge(a, b, is_fwd, is_valid):
        # Flip sites a and b when valid; otherwise keep bits unchanged so particle count is preserved.
        new_bits = bits.at[a].set(bits[b]).at[b].set(bits[a])
        out_bits = jnp.where(is_valid, new_bits, bits)
        if n_occ == 0:
            out_idx = base_indices
        else:
            old_site = jnp.where(is_fwd, a, b)
            new_site = jnp.where(is_fwd, b, a)
            replaced = jnp.where(base_indices == old_site, new_site, base_indices)
            out_idx = jnp.where(is_valid, jnp.sort(replaced), base_indices)
        return out_bits, out_idx

    out_bits, out_idx = jax.vmap(_one_edge)(i_idx, j_idx, fwd, valid)
    return valid, signs, hop_weights, matrix_elements, out_bits, out_idx


def hubbard_connected_hops(
    bits_dn: Array,
    bits_up: Array,
    edges: Array,
    t_edge: Array,
    *,
    n_dn: int | None = None,
    n_up: int | None = None,
) -> HubbardConnectedHops:
    r"""Static-shape JAX generator of all connected single-electron hops on down and up spins.

    Parameters
    ----------
    bits_dn, bits_up : Array
        Binary occupation bitstrings of shape `(L,)` for spin-$\downarrow$ and spin-$\uparrow$.
    edges : Array
        Integer array of shape `(E, 2)` listing each **undirected** bond `(i, j)` once.
    t_edge : Array
        Real or complex hopping amplitudes of shape `(E,)` giving $t_{ij}$ for
        the Hermitian bond term $t_{ij} c_i^\dagger c_j + t_{ij}^* c_j^\dagger c_i$.
    n_dn, n_up : int, optional
        Static particle counts required when called inside `jax.jit`; inferred
        from `bits_dn` / `bits_up` when concrete outside `jit`.
    """
    b_dn = jnp.asarray(bits_dn, dtype=jnp.int32)
    b_up = jnp.asarray(bits_up, dtype=jnp.int32)
    if b_dn.ndim != 1 or b_up.ndim != 1 or b_dn.shape != b_up.shape:
        raise ValueError(
            f"bits_dn and bits_up must be 1D arrays of matching shape (L,), got {b_dn.shape} and {b_up.shape}."
        )
    edges_arr = jnp.asarray(edges, dtype=jnp.int32)
    if edges_arr.ndim != 2 or edges_arr.shape[1] != 2:
        raise ValueError(f"edges must have shape (E, 2), got {edges_arr.shape}.")
    t_arr = jnp.asarray(t_edge)
    if not (jnp.issubdtype(t_arr.dtype, jnp.floating) or jnp.issubdtype(t_arr.dtype, jnp.complexfloating)):
        t_arr = t_arr.astype(jnp.asarray(0.0).dtype)
    if t_arr.ndim != 1 or t_arr.shape[0] != edges_arr.shape[0]:
        raise ValueError(
            f"t_edge must have shape ({edges_arr.shape[0]},), got {t_arr.shape}."
        )

    nd = to_index(n_dn, "n_dn") if n_dn is not None else int(jnp.sum(b_dn))
    nu = to_index(n_up, "n_up") if n_up is not None else int(jnp.sum(b_up))

    dn_valid, dn_signs, dn_w, dn_me, dn_bits, dn_idx = single_spin_hops(b_dn, edges_arr, t_arr, nd)
    up_valid, up_signs, up_w, up_me, up_bits, up_idx = single_spin_hops(b_up, edges_arr, t_arr, nu)
    return HubbardConnectedHops(
        dn_valid=dn_valid,
        dn_signs=dn_signs,
        dn_hop_weights=dn_w,
        dn_matrix_elements=dn_me,
        dn_bits=dn_bits,
        dn_indices=dn_idx,
        up_valid=up_valid,
        up_signs=up_signs,
        up_hop_weights=up_w,
        up_matrix_elements=up_me,
        up_bits=up_bits,
        up_indices=up_idx,
    )


def relabel_fock_sign(indices: Array, perm: Array) -> Array:
    r"""Exact fermionic sign parity of relabeling modes by bijection `perm` ($k \mapsto \text{perm}[k]$).

    For ascending occupied indices $I = (i_0 < \dots < i_{n-1})$, sorting
    $(\pi(i_0), \dots, \pi(i_{n-1}))$ into ascending order multiplies the Fock ket
    by $(-1)^{\mathrm{inv}(\pi(I))}$, where $\mathrm{inv}$ counts
    inverted pairs $a < b$ with $\pi(i_a) > \pi(i_b)$. Under full spin-block
    exchange ($\pi(k) = (k + L) \bmod 2L$ on down-then-up indices), this yields
    $(-1)^{n_\downarrow n_\uparrow}$ identically.
    """
    idx = jnp.asarray(indices, dtype=jnp.int32)
    p = jnp.asarray(perm, dtype=jnp.int32)
    if idx.ndim < 1:
        raise ValueError(f"Expected indices with at least 1 axis, got shape {idx.shape}.")
    if p.ndim != 1:
        raise ValueError(f"Expected 1D permutation perm, got shape {p.shape}.")
    n = idx.shape[-1]
    if n <= 1:
        return jnp.ones(idx.shape[:-1], dtype=jnp.int32)

    mapped = p[idx]
    pos = jnp.arange(n, dtype=jnp.int32)
    upper = pos[:, None] < pos[None, :]
    inv_mapped = jnp.sum(upper & (mapped[..., :, None] > mapped[..., None, :]), axis=(-2, -1))
    inv_orig = jnp.sum(upper & (idx[..., :, None] > idx[..., None, :]), axis=(-2, -1))
    return jnp.where(((inv_mapped ^ inv_orig) & jnp.int32(1)) == 0, jnp.int32(1), jnp.int32(-1))


@jax.jit
def sample_occupations(key: Array, P: Array) -> Array:
    r"""Draw one occupation pattern of a number-conserving Gaussian state.

    `P` is the Hermitian matrix $\langle c_i^\dagger c_j\rangle$ or its transpose, with eigenvalues
    in $[0,1]$: a projector for a Slater determinant, otherwise a thermal state. Each mode is
    measured in turn and `P` is conditioned on the outcome. The particle number need not
    be known, so one compiled program serves all sectors. The cost is $O(L^3)$; for a
    determinant with a known number of orbitals `sample_slater_fock` is cheaper.

    Returns a Boolean array of shape `(L,)`. Use `jax.vmap` for many draws.
    """
    L = P.shape[-1]

    def measure(P, x):
        i, u = x
        p = P[i, i].real
        occupied = u < p
        # p - 1 < 0 for an empty mode, which adds the hole contribution.
        P = P - jnp.outer(P[:, i], P[i, :]) / jnp.where(occupied, p, p - 1.0)
        return P, occupied

    return lax.scan(measure, P, (jnp.arange(L), jax.random.uniform(key, (L,), dtype=P.real.dtype)))[1]
