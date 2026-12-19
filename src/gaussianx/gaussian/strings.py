r"""Jordan–Wigner strings in a paired fermionic Gaussian (`2108.13730`, S14–S39).

With $\sigma^z_l = 2 n_l - 1$ and $\sigma^+_l = \exp\!\big(i\pi \sum_{k < l} n_k\big) c_l^\dagger$,
two spin flips leave the parity $P_{ij} = \prod_l (1 - 2 n_l)$ of the sites
strictly between them:

$$
\sigma^+_i \sigma^-_j = c_i^\dagger P_{ij} c_j \quad (i \neq j), \qquad
\sigma^-_i \sigma^-_j = P_{ij} c_j c_i \quad (i < j).
$$

Each interior factor is the ordered product $(c_l^\dagger + c_l)(c_l^\dagger - c_l)$,
so a string of length $d = |i - j|$ is one ordered product of $2d$ linear forms and
its average is a single Pfaffian of their contractions. Nothing is divided by
$\langle P_{ij} \rangle$, which may vanish while the insertion does not.

The products are evaluated in the Majorana basis $A = (c + c^\dagger, i(c^\dagger - c))^{\mathsf{T}}$,
where $\langle a_p a_q \rangle = \delta_{pq} - i \Gamma_{m,pq}$ with real $\Gamma_m$
for every state: an interior factor is $-i a_{1,l} a_{2,l}$ and an end form $c$ or
$c^\dagger$ is a complex pair of Majorana operators, so every Pfaffian is real and an
insertion is a fixed combination of four of them. For real $\Gamma_f$ only two of the
four are nonzero.

$\Gamma_f = \langle C C^\dagger \rangle_G$ has shape `(..., 2*N, 2*N)`, is Hermitian,
and may be mixed or complex. All intervals of one length are batched: a full table
costs $O(N^5)$ work and its largest batch holds about $2.4\, N^3$ real entries, or
half of that for real $\Gamma_f$.
"""

import jax
import jax.numpy as jnp
from jax import Array

from . import fermions, wick

type _End = tuple[tuple[complex, complex], bool]  # Majorana pair, and whether at j

_ANNIHILATE, _CREATE = (0.5, 0.5j), (0.5, -0.5j)


def _strings(Gamma_m: Array, d: int, ends: tuple[_End, _End] | None, real: bool):
    r"""Average all strings $i < j = i + d$, optionally between two end forms."""
    N = Gamma_m.shape[-1] // 2
    i = jnp.arange(N - d)[:, None]
    interior = i + jnp.arange(1, d)
    interior = jnp.stack((interior, N + interior), -1).reshape(N - d, -1)
    if ends is None:
        orders, weights = interior[None], jnp.array([(-1.0) ** (d - 1)])
    else:
        (left, left_upper), (right, right_upper) = ends
        first, last = i + d * left_upper, i + d * right_upper
        # A real Γ_f contracts the two kinds of Majorana operator only with each other.
        kinds = [(a, b) for a in (0, 1) for b in (0, 1) if not (real and a == b)]
        orders = jnp.stack(
            [
                jnp.concatenate((a * N + first, interior, b * N + last), -1)
                for a, b in kinds
            ]
        )
        # 2d Majorana operators give (−i)ᵈ Pf(Γ_m) and the interior factors (−i)ᵈ⁻¹.
        weights = 1j * (-1) ** d * jnp.array([left[a] * right[b] for a, b in kinds])
        # The mixed kinds of c and c† have imaginary products, so these are real.
        weights = weights.real if real else weights
    products = wick.fermion_product(
        Gamma_m[..., orders[..., :, None], orders[..., None, :]]
    )
    return jnp.einsum("k,...kn->...n", weights, products)


def _upper(Gamma_f: Array, ends: tuple[_End, _End] | None) -> Array:
    """Strictly upper triangular table of string averages."""
    Gamma_m = fermions.majorana_covariance(Gamma_f)
    real = jnp.isrealobj(Gamma_f)
    N = Gamma_f.shape[-1] // 2
    i = jnp.arange(N)
    dtype = Gamma_m.dtype if real or ends is None else Gamma_f.dtype
    table = jnp.zeros((*Gamma_f.shape[:-2], N, N), dtype)
    for d in range(1, N):
        table = table.at[..., i[:-d], i[d:]].set(_strings(Gamma_m, d, ends, real))
    return table


def hopping(Gamma_f: Array) -> Array:
    r"""Return $\langle \sigma^+_i \sigma^-_j \rangle = \langle c_i^\dagger P_{ij} c_j \rangle$, Hermitian, with $\langle n_i \rangle$ on the diagonal."""
    N = Gamma_f.shape[-1] // 2
    upper = _upper(Gamma_f, ((_CREATE, False), (_ANNIHILATE, True)))
    i = jnp.arange(N)
    n = jnp.linalg.diagonal(Gamma_f[..., N:, N:])
    return (upper + upper.conj().mT).at[..., i, i].set(n)


@jax.jit(static_argnames="fixed_number")
def pairing(Gamma_f: Array, *, fixed_number: bool = False) -> Array:
    r"""Return $\langle \sigma^-_i \sigma^-_j \rangle$, symmetric with zero diagonal.

    For $i < j$ this is $\langle P_{ij} c_j c_i \rangle = -\langle P_{ij} c_i c_j \rangle$,
    which is S39 with its factor $\mathrm{sgn}(m - n)$ and without the phonon dressing.
    When `fixed_number=True`, performs a fast $O(N^2)$ zero-anomalous check and skips
    the redundant $O(N^5)$ Pfaffian tables whenever the anomalous block vanishes.
    """
    N = Gamma_f.shape[-1] // 2
    if fixed_number:
        anom = Gamma_f[..., :N, N:]
        is_zero = jax.lax.stop_gradient(jnp.max(jnp.abs(anom)) <= 1.0e-14)
        return jax.lax.cond(
            is_zero,
            lambda G: jnp.zeros((*G.shape[:-2], N, N), G.dtype),
            lambda G: (lambda u: u + u.mT)(
                _upper(G, ((_ANNIHILATE, True), (_ANNIHILATE, False)))
            ),
            Gamma_f,
        )
    upper = _upper(Gamma_f, ((_ANNIHILATE, True), (_ANNIHILATE, False)))
    return upper + upper.mT


def parity(Gamma_f: Array) -> Array:
    r"""Return $\langle P_{ij} \rangle$, real symmetric; one on the diagonal and for adjacent sites."""
    upper = _upper(Gamma_f, None)
    return upper + upper.mT + jnp.eye(upper.shape[-1])


# ---------------------------------------------------------------------------
# Incremental rank-2 / rank-4 Schur-complement nested JW strings (O(N^3) per start site)
# ---------------------------------------------------------------------------


def _pf4_skew(A: Array) -> Array:
    """Closed-form Pfaffian of a $4\\times 4$ skew-symmetric matrix."""
    return A[0, 1] * A[2, 3] - A[0, 2] * A[1, 3] + A[0, 3] * A[1, 2]


def _inv4_skew(A: Array, pf_safe: Array) -> Array:
    """Closed-form inverse of a $4\\times 4$ skew-symmetric matrix given safe Pfaffian."""
    a01, a02, a03 = A[0, 1], A[0, 2], A[0, 3]
    a12, a13, a23 = A[1, 2], A[1, 3], A[2, 3]
    z = jnp.zeros_like(a01)
    adj = jnp.array(
        [
            [z, -a23, a13, -a12],
            [a23, z, -a03, a02],
            [-a13, a03, z, -a01],
            [a12, -a02, a01, z],
        ],
        dtype=A.dtype,
    )
    return adj / pf_safe


def _pf6_skew(A: Array) -> Array:
    """Closed-form Pfaffian of a $6\\times 6$ skew-symmetric matrix via cofactor expansion."""
    # Expand along row 0: sum_{k=1}^5 (-1)^{k-1} A[0, k] * Pf(A without {0, k})
    return (
        A[0, 1] * _pf4_skew(A[jnp.ix_(jnp.array([2, 3, 4, 5]), jnp.array([2, 3, 4, 5]))])
        - A[0, 2] * _pf4_skew(A[jnp.ix_(jnp.array([1, 3, 4, 5]), jnp.array([1, 3, 4, 5]))])
        + A[0, 3] * _pf4_skew(A[jnp.ix_(jnp.array([1, 2, 4, 5]), jnp.array([1, 2, 4, 5]))])
        - A[0, 4] * _pf4_skew(A[jnp.ix_(jnp.array([1, 2, 3, 5]), jnp.array([1, 2, 3, 5]))])
        + A[0, 5] * _pf4_skew(A[jnp.ix_(jnp.array([1, 2, 3, 4]), jnp.array([1, 2, 3, 4]))])
    )


def _interleave_majorana(Gamma_m: Array) -> Array:
    """Permute blocked Majorana `(a_{1,0..N-1}, a_{2,0..N-1})` into site-interleaved `(a_{1,0}, a_{2,0}, ...)`."""
    N = Gamma_m.shape[-1] // 2
    idx = jnp.arange(N)
    perm = jnp.stack((idx, N + idx), axis=-1).reshape((-1,))
    return Gamma_m[perm][:, perm]


def _schur_nested_single_start(
    M: Array, i_start: Array, *, pivot_tol: float, compute_zz: bool
) -> tuple[Array, Array, Array, Array]:
    r"""Incremental rank-2 / rank-4 skew Schur-complement sweep for one fixed start site `i_start` ($O(N^3)$).

    Advances $j = i + 1, \dots, N - 1$ by eliminating interior site pairs $(a_{1,l}, a_{2,l})$
    via rank-2 Schur updates $S \leftarrow S + \tau^{-1}(v u^{\mathsf{T}} - u v^{\mathsf{T}})$.
    Whenever a single-site pivot $|\tau| = |S_{2l, 2l+1}| \le \mathrm{pivot\_tol}$ (for example,
    every site in a half-filled translation-invariant chain where $\langle \sigma_l^z \rangle = 0$),
    defers elimination by one site and performs an exact division-free $4\times 4$ readout followed
    by a rank-4 Schur update $S \leftarrow S + U_4 A_4^{-1} U_4^{\mathsf{T}}$.
    """
    two_n = M.shape[0]
    N = two_n // 2
    idx2n = jnp.arange(two_n)
    dtype = M.dtype
    tol2 = jnp.asarray(pivot_tol, dtype=dtype)
    tol4 = jnp.asarray(pivot_tol * pivot_tol, dtype=dtype)
    max_entry_guard = jnp.asarray(1.0e4, dtype=dtype)

    # Mask initial matrix to keep only site i_start and sites > i_start active
    i0 = 2 * i_start
    init_active = (idx2n == i0) | (idx2n == i0 + 1) | (idx2n >= i0 + 2)
    S0 = jnp.where(init_active[:, None] & init_active[None, :], M, jnp.zeros((), dtype=dtype))
    pf0 = jnp.ones((), dtype=dtype)

    def scan_step(carry, step_k):
        S, pf_base, pending, pend_site, ok = carry
        j = i_start + 1 + step_k
        in_bounds = j < N
        j_safe = jnp.minimum(j, N - 1)
        j0 = 2 * j_safe
        j1 = j0 + 1
        p_safe = jnp.minimum(pend_site, N - 1)
        p0 = 2 * p_safe
        p1 = p0 + 1

        # --- 1. Exact readout at (i_start, j) ---
        # Normal case (pending == False): interior I_{i,j} fully eliminated -> O(1) readout!
        # Pending case (pending == True): one uneliminated site p -> exact division-free 4x4 Pfaffian!
        s_i0_j0, s_i0_j1 = S[i0, j0], S[i0, j1]
        s_i1_j0, s_i1_j1 = S[i0 + 1, j0], S[i0 + 1, j1]
        B_direct = jnp.array([[s_i0_j0, s_i0_j1], [s_i1_j0, s_i1_j1]], dtype=dtype)

        tau_p = S[p0, p1]
        # B_pend[a, b] = Pf(S[{r, c, p0, p1}]) = S[r,c]*S[p0,p1] - S[r,p0]*S[c,p1] + S[r,p1]*S[c,p0]
        si_p0 = jnp.array([S[i0, p0], S[i0 + 1, p0]], dtype=dtype)
        si_p1 = jnp.array([S[i0, p1], S[i0 + 1, p1]], dtype=dtype)
        sj_p0 = jnp.array([S[j0, p0], S[j1, p0]], dtype=dtype)
        sj_p1 = jnp.array([S[j0, p1], S[j1, p1]], dtype=dtype)
        B_pend = (
            B_direct * tau_p
            - si_p0[:, None] * sj_p1[None, :]
            + si_p1[:, None] * sj_p0[None, :]
        )

        pf_int = jnp.where(pending, pf_base * tau_p, pf_base)
        B_out = pf_base * jnp.where(pending, B_pend, B_direct)

        if compute_zz:
            s_ii = S[i0, i0 + 1]
            s_jj = S[j0, j1]
            zz_direct = pf_base * (s_ii * s_jj - s_i0_j0 * s_i1_j1 + s_i0_j1 * s_i1_j0)
            idx6 = jnp.array([i0, i0 + 1, p0, p1, j0, j1])
            zz_pend = pf_base * _pf6_skew(S[jnp.ix_(idx6, idx6)])
            zz_val = jnp.where(pending, zz_pend, zz_direct)
        else:
            zz_val = jnp.zeros((), dtype=dtype)

        # --- 2. Advance Schur complement past site j (only needed if j + 1 < N) ---
        need_advance = j < (N - 1)
        active_next = (idx2n == i0) | (idx2n == i0 + 1) | (idx2n >= j0 + 2)
        mask_next = active_next[:, None] & active_next[None, :]

        # Candidate A: rank-2 elimination of site j (when ~pending and |tau_j| > tol2)
        tau_j = S[j0, j1]
        can_r2 = (~pending) & (jnp.abs(tau_j) > tol2)
        tau_j_safe = jnp.where(can_r2, tau_j, jnp.ones((), dtype=dtype))
        u2 = jnp.where(active_next, S[:, j0], jnp.zeros((), dtype=dtype))
        v2 = jnp.where(active_next, S[:, j1], jnp.zeros((), dtype=dtype))
        S_r2 = jnp.where(
            mask_next,
            S + (v2[:, None] * u2[None, :] - u2[:, None] * v2[None, :]) / tau_j_safe,
            jnp.zeros((), dtype=dtype),
        )
        pf_r2 = pf_base * tau_j

        # Candidate B: defer site j to pending (when ~pending and |tau_j| <= tol2)
        defer_r2 = (~pending) & (~can_r2)

        # Candidate C: rank-4 elimination of (pend_site, j) (when pending)
        idx4 = jnp.array([p0, p1, j0, j1])
        A4 = S[jnp.ix_(idx4, idx4)]
        pf4 = _pf4_skew(A4)
        can_r4 = pending & (jnp.abs(pf4) > tol4)
        pf4_safe = jnp.where(can_r4, pf4, jnp.ones((), dtype=dtype))
        inv_A4 = _inv4_skew(A4, pf4_safe)
        U4 = jnp.where(active_next[:, None], S[:, idx4], jnp.zeros((), dtype=dtype))
        S_r4 = jnp.where(
            mask_next,
            S + (U4 @ inv_A4) @ U4.T,
            jnp.zeros((), dtype=dtype),
        )
        pf_r4 = pf_base * pf4

        # Select transition cleanly without branching NaNs
        S_adv = jnp.where(can_r2, S_r2, jnp.where(can_r4, S_r4, S))
        pf_adv = jnp.where(can_r2, pf_r2, jnp.where(can_r4, pf_r4, pf_base))
        pend_adv = defer_r2
        psite_adv = jnp.where(defer_r2, j_safe, pend_site)
        step_ok = (can_r2 | defer_r2 | can_r4) & jnp.isfinite(pf_adv) & (jnp.max(jnp.abs(S_adv)) < max_entry_guard)

        S_next = jnp.where(need_advance, S_adv, S)
        pf_next = jnp.where(need_advance, pf_adv, pf_base)
        pend_next = jnp.where(need_advance, pend_adv, pending)
        psite_next = jnp.where(need_advance, psite_adv, pend_site)
        ok_next = ok & jnp.where(need_advance, step_ok, jnp.asarray(True))

        pf_int_out = jnp.where(in_bounds, pf_int, jnp.zeros((), dtype=dtype))
        B_masked = jnp.where(in_bounds, B_out, jnp.zeros((2, 2), dtype=dtype))
        zz_masked = jnp.where(in_bounds, zz_val, jnp.zeros((), dtype=dtype))
        return (S_next, pf_next, pend_next, psite_next, ok_next), (pf_int_out, B_masked, zz_masked)

    init_carry = (S0, pf0, jnp.asarray(False), jnp.asarray(0, dtype=jnp.int32), jnp.asarray(True))
    (_, _, _, _, ok_final), (pf_ints, B_blocks, zz_vals) = jax.lax.scan(
        scan_step, init_carry, jnp.arange(N - 1, dtype=jnp.int32)
    )
    return pf_ints, B_blocks, zz_vals, ok_final


def _nested_jw_single_matrix(
    Gamma_f: Array, *, include_pairing: bool, include_zz: bool, pivot_tol: float
) -> tuple[Array, Array, Array, Array]:
    """Compute `(parity, hopping, pairing, zz_string)` for a single `(2N, 2N)` Nambu covariance."""
    N = Gamma_f.shape[-1] // 2
    real = jnp.isrealobj(Gamma_f)
    Gamma_m = fermions.majorana_covariance(Gamma_f)
    rdtype = Gamma_m.dtype
    odtype = rdtype if real else Gamma_f.dtype
    n_diag = jnp.linalg.diagonal(Gamma_f[N:, N:])

    if N == 0:
        z_r = jnp.zeros((0, 0), dtype=rdtype)
        z_o = jnp.zeros((0, 0), dtype=odtype)
        return z_r, z_o, z_o, z_r
    if N == 1:
        par = jnp.ones((1, 1), dtype=rdtype)
        hop = n_diag.reshape((1, 1)).astype(odtype)
        pair = jnp.zeros((1, 1), dtype=odtype)
        zz = jnp.array([[Gamma_m[0, 1]]], dtype=rdtype) if include_zz else jnp.zeros((1, 1), dtype=rdtype)
        return par, hop, pair, zz

    M = _interleave_majorana(Gamma_m)

    def _schur_pass(M_in: Array):
        starts = jnp.arange(N, dtype=jnp.int32)
        pf_ints, B_blocks, zz_vals, oks = jax.vmap(
            lambda i_s: _schur_nested_single_start(M_in, i_s, pivot_tol=pivot_tol, compute_zz=include_zz)
        )(starts)
        all_ok = jnp.all(oks)

        # Scatter (i, k) -> (i, j = i + 1 + k) into upper-triangular (N, N) tables
        steps = jnp.arange(N - 1, dtype=jnp.int32)
        signs_m = (-1.0) ** steps.astype(rdtype)  # (-1)^{d - 1} for parity
        signs_d = -signs_m  # (-1)^d for hopping / pairing

        par_k = pf_ints * signs_m[None, :]  # (N, N-1)
        B00, B01, B10, B11 = (
            B_blocks[:, :, 0, 0],
            B_blocks[:, :, 0, 1],
            B_blocks[:, :, 1, 0],
            B_blocks[:, :, 1, 1],
        )
        # Hopping: (-1)^d * (0.25*(B10 - B01) + 0.25j*(B00 + B11))
        hop_re = 0.25 * signs_d[None, :] * (B10 - B01)
        hop_k = hop_re if real else (hop_re + 0.25j * signs_d[None, :] * (B00 + B11))

        if include_pairing:
            pair_re = 0.25 * signs_d[None, :] * (B10 + B01)
            pair_k = pair_re if real else (pair_re + 0.25j * signs_d[None, :] * (B11 - B00))
        else:
            pair_k = jnp.zeros((N, N - 1), dtype=odtype)

        ii, kk = jnp.meshgrid(starts, steps, indexing="ij")
        jj = ii + 1 + kk
        valid = jj < N
        jj_safe = jnp.minimum(jj, N - 1)

        par_u = jnp.zeros((N, N), dtype=rdtype).at[ii, jj_safe].add(jnp.where(valid, par_k, 0.0))
        hop_u = jnp.zeros((N, N), dtype=odtype).at[ii, jj_safe].add(jnp.where(valid, hop_k, 0.0))
        par_full = par_u + par_u.T + jnp.eye(N, dtype=rdtype)
        hop_full = (hop_u + hop_u.conj().T).at[starts, starts].set(n_diag.astype(odtype))

        if include_pairing:
            pair_u = jnp.zeros((N, N), dtype=odtype).at[ii, jj_safe].add(jnp.where(valid, pair_k, 0.0))
            pair_full = pair_u + pair_u.T
        else:
            pair_full = jnp.zeros((N, N), dtype=odtype)

        if include_zz:
            zz_u = jnp.zeros((N, N), dtype=rdtype).at[ii, jj_safe].add(jnp.where(valid, zz_vals, 0.0))
            zz_diag = M_in[2 * starts, 2 * starts + 1]
            zz_full = (zz_u + zz_u.T).at[starts, starts].set(zz_diag)
        else:
            zz_full = jnp.zeros((N, N), dtype=rdtype)

        return par_full, hop_full, pair_full, zz_full, all_ok

    def _exact_fallback(Gf: Array):
        par_f = parity(Gf)
        hop_f = hopping(Gf)
        pair_f = pairing(Gf) if include_pairing else jnp.zeros((N, N), dtype=odtype)
        if include_zz:
            zz_f = _all_interval_zz_pfaffian(fermions.majorana_covariance(Gf))
        else:
            zz_f = jnp.zeros((N, N), dtype=rdtype)
        return par_f, hop_f, pair_f, zz_f

    par_s, hop_s, pair_s, zz_s, all_ok = _schur_pass(M)
    return jax.lax.cond(
        all_ok,
        lambda _: (par_s, hop_s, pair_s, zz_s),
        _exact_fallback,
        Gamma_f,
    )


def _all_interval_zz_pfaffian(Gamma_m: Array) -> Array:
    r"""Batched Pfaffian tables of the closed-interval strings $\langle \prod_{l=i}^j \sigma_l^z \rangle$."""
    N = Gamma_m.shape[-1] // 2
    idx = jnp.arange(N)
    table = jnp.zeros((*Gamma_m.shape[:-2], N, N), dtype=Gamma_m.dtype)
    for d in range(N):
        i = jnp.arange(N - d)[:, None]
        sites = i + jnp.arange(d + 1)
        orders = jnp.stack((sites, N + sites), -1).reshape(N - d, -1)
        vals = wick.fermion_product(Gamma_m[..., orders[..., :, None], orders[..., None, :]])
        table = table.at[..., idx[: N - d], idx[d:]].set(vals)
    return table + jnp.triu(table, k=1).mT


def nested_jw_strings(
    Gamma_f: Array,
    *,
    include_pairing: bool = True,
    include_zz: bool = False,
    pivot_tol: float = 1e-3,
) -> dict[str, Array]:
    r"""Evaluate all-interval Jordan–Wigner strings by incremental Schur complements.

    Computes the complete $(..., N, N)$ tables of interior parity $\langle P_{ij} \rangle$,
    spin-flip hopping $\langle \sigma_i^+ \sigma_j^- \rangle = \langle c_i^\dagger P_{ij} c_j \rangle$,
    and (optionally) pairing $\langle \sigma_i^- \sigma_j^- \rangle$ and closed-interval $Z$-strings
    $\langle \prod_{l=i}^j \sigma_l^z \rangle$ in a single `jax.vmap` over starting sites $i$,
    with $O(N^3)$ work per starting site instead of the $O(N^4)$ of the Pfaffian tables
    (`hopping`, `pairing`, `parity`, `all_interval_zz_correlations`), which it reproduces.

    Uses rank-2 skew Schur-complement updates along nested intervals $[i, j]$ for
    $j = i + 1, \dots, N - 1$, upgrading to division-free $4\times 4$ readouts and rank-4
    Schur steps whenever a single-site pivot $|\tau_l| \le \mathrm{pivot\_tol}$ (for example
    half-filled chains with $\langle \sigma_l^z \rangle = 0$).

    The elimination is unpivoted: when a $4\times 4$ block is also singular or the Schur
    complement grows beyond $10^4$ for any start site, the whole table is recomputed from the
    exact Pfaffians through `jax.lax.cond`, so the result is always exact but then costs the
    Schur pass in addition to the Pfaffian tables.

    Measured on one CPU for a nearest-neighbour chain with $p$-wave pairing and chemical
    potential $\mu$ (hopping 1, pairing 1/2, real $\Gamma_f$, parity, hopping and pairing
    tables, warm and jitted): the fast path holds in the polarized regime $|\mu| = 3$ for the
    ground state and at $T = 1$, and takes 0.5, 0.16 and 0.07 of the Pfaffian-table time at
    $N = 16, 32, 64$ (2.5 s against 0.19 s at $N = 64$), with agreement to $10^{-15}$. For
    $|\mu| \le 1$, where $\langle \sigma_l^z \rangle$ is small, the sweep falls back from
    $N = 32$ on at $T = 0, 1, 5$ (from $N = 16$ for the $\mu = 0$ ground state) and the call
    takes 1.0 to 1.4 times the Pfaffian-table time. Use `hopping`, `pairing` and `parity`
    directly for such states.

    Leading batch axes are mapped sequentially to keep the fallback lazy; under an outer
    `jax.vmap` both branches are always evaluated. Compatible with `jax.jit` and `jax.grad`
    for complex and mixed states.

    Returns
    -------
    dict[str, Array]
        Dictionary with keys ``parity``, ``hopping``, and (when enabled) ``pairing``
        and ``zz_string``.
    """
    G_arr = jnp.asarray(Gamma_f)
    batch = G_arr.shape[:-2]
    tables = jax.lax.map(
        lambda g: _nested_jw_single_matrix(
            g, include_pairing=include_pairing, include_zz=include_zz, pivot_tol=pivot_tol
        ),
        G_arr.reshape((-1, *G_arr.shape[-2:])),
    )
    names = ("parity", "hopping", "pairing", "zz_string")
    keep = (True, True, include_pairing, include_zz)
    return {k: t.reshape(batch + t.shape[-2:]) for k, t, on in zip(names, tables, keep) if on}


def all_interval_zz_correlations(Gamma_f: Array) -> Array:
    r"""Return the closed-interval $Z$-strings $\langle \prod_{l=i}^j \sigma_l^z \rangle$, real symmetric.

    Entry `(..., i, j)` with $i \le j$ is $\langle \prod_{l=i}^j (2 n_l - 1) \rangle
    = \mathrm{Pf}(\Gamma_m[I_{[i,j]}, I_{[i,j]}])$, with $\langle \sigma_i^z \rangle = 2\langle n_i \rangle - 1$
    on the diagonal. All intervals of one length are one batched Pfaffian, $O(N^5)$ work in total.
    """
    return _all_interval_zz_pfaffian(fermions.majorana_covariance(Gamma_f))


__all__ = [
    "all_interval_zz_correlations",
    "hopping",
    "nested_jw_strings",
    "pairing",
    "parity",
]
