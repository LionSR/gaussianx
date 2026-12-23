r"""Optional `lrux` low-rank Slater determinant and Pfaffian incremental updates.

Delegates all Sherman--Morrison--Woodbury matrix algebra directly to the
external `lrux` package (`gaussianx[vmc]`, deferred import only) and all
initial/refresh dense factorizations to `fermix` via :mod:`gaussianx.gaussian.pfaffian`.
Never hand-rolls low-rank determinant or Pfaffian inverse updates inside
`gaussianx`.

Fermionic antisymmetry bridge
-----------------------------
A canonical Fock basis state $|I\rangle = c_{i_0}^\dagger \cdots c_{i_{n-1}}^\dagger |0\rangle$
with sorted occupied modes $i_0 < \dots < i_{n-1}$ has unnormalized fixed-table
amplitude $\det(W[I, :])$ (Slater) or $\mathrm{Pf}(F[I, I])$ (even Thouless /
Pfaffian, $F^{\mathsf{T}} = -F$).

Keeping an unsorted slot vector `occ` of length $n$ lets any single-particle
hop `occ[slot] -> new_mode` modify **only row `slot`** (Slater: rank-1) or
**only row and column `slot`** (Pfaffian: rank-2 skew), regardless of how many
occupied modes the hop crosses. Because both $\det$ and $\mathrm{Pf}$ transform
by $\det(P) = \sigma(\text{occ}) \in \{\pm 1\}$ under simultaneous permutation
of occupied slots into canonical sorted order, the exact canonical Fock
amplitude ratio is simply

$$
\frac{\Psi(I'_{\mathrm{sorted}})}{\Psi(I_{\mathrm{sorted}})}
= \frac{\sigma(\text{occ}')}{\sigma(\text{occ})} \, r_{\mathrm{lru}},
$$

where for a single-slot replacement $i_{\mathrm{old}} \to i_{\mathrm{new}}$,
$\sigma(\text{occ}') / \sigma(\text{occ}) = (-1)^p$ with $p$ the count of
occupied modes strictly between $\min(i_{\mathrm{old}}, i_{\mathrm{new}})$ and
$\max(i_{\mathrm{old}}, i_{\mathrm{new}})$ — valid for **arbitrary** unsorted
slot permutations `occ`.

Locality scope
--------------
Low-rank updates apply strictly to **fixed-table** (or proven low-rank) moves:
control-preserving hops on a fixed orbital/pairing table, or the fixed-table
factor of a control-changing move. Global backflow or full-rank conditional
rotations $R_\uparrow(d')$ change all $n$ rows simultaneously and require
refreshing the affected inverse via :func:`init_slater_cache` /
:func:`init_pfaffian_cache`.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jax import Array

from .pfaffian import _fermix_det, _fermix_pf


# ---------------------------------------------------------------------------
# Deferred optional dependency loader (never imported at module import time)
# ---------------------------------------------------------------------------


def _require_lrux() -> Any:
    """Import `lrux` lazily, raising an actionable ImportError when missing."""
    try:
        import lrux  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Low-rank Slater/Pfaffian incremental updates require the optional "
            "`lrux` dependency (`pip install 'gaussianx[vmc]'` or `pip install lrux>=0.2.2`)."
        ) from exc
    return lrux


# ---------------------------------------------------------------------------
# Exact canonical fermionic permutation parity helpers (pure JAX)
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


def single_hop_parity(occ: Array, slot: Array, new_mode: Array) -> Array:
    r"""Exact canonical fermionic sign $(-1)^p$ for replacing `occ[slot]` with unoccupied `new_mode`.

    Valid for any permutation order of `occ` (sorted or unsorted): replacing a
    single entry $u = \text{occ}[\text{slot}]$ with $v = \text{new\_mode} \notin \text{occ}$
    flips the inversion parity by exactly one for every other occupied mode
    strictly between $\min(u, v)$ and $\max(u, v)$.
    """
    occ_i = jnp.asarray(occ, dtype=jnp.int32)
    s = jnp.asarray(slot, dtype=jnp.int32)
    v = jnp.asarray(new_mode, dtype=jnp.int32)
    u = occ_i[s]
    lo = jnp.minimum(u, v)
    hi = jnp.maximum(u, v)
    idx = jnp.arange(occ_i.shape[0], dtype=jnp.int32)
    between = (idx != s) & (occ_i > lo) & (occ_i < hi)
    crossings = jnp.sum(between)
    return jnp.where((crossings & 1) == 0, 1.0, -1.0)


def multi_hop_parity(occ: Array, slots: Array, new_modes: Array) -> Array:
    r"""Exact canonical fermionic parity ratio $\sigma(\text{occ}') / \sigma(\text{occ})$ for $k$-slot hops."""
    occ_i = jnp.asarray(occ, dtype=jnp.int32)
    slots_i = jnp.asarray(slots, dtype=jnp.int32)
    modes_i = jnp.asarray(new_modes, dtype=jnp.int32)
    new_occ = occ_i.at[slots_i].set(modes_i)
    return permutation_parity(occ_i) * permutation_parity(new_occ)


def _hop(update, args, cache, slots, new_modes, parity, return_update):
    """Signed ratio of the `lrux` update `update(cache.inv, *args)`, with the updated cache if `return_update`."""
    if not return_update:
        return parity * update(cache.inv, *args, return_update=False)
    raw_ratio, inv = update(cache.inv, *args, return_update=True)
    ratio = parity * raw_ratio
    occ = cache.occ.at[slots].set(new_modes)
    return ratio, type(cache)(occ=occ, inv=inv, amp=cache.amp * ratio, sign=cache.sign * parity)


# ---------------------------------------------------------------------------
# Slater determinant low-rank cache & updates (`fermix.det` + `lrux.det_lru`)
# ---------------------------------------------------------------------------


class SlaterCache(NamedTuple):
    r"""Cached fixed-table Slater determinant state for incremental VMC updates.

    Attributes
    ----------
    occ : Array
        Integer occupied mode indices of shape `(n,)` (arbitrary slot order).
    inv : Array
        Cached inverse $(W[\text{occ}, :])^{-1}$ of shape `(n, n)`.
    amp : Array
        Canonical signed amplitude $\sigma(\text{occ})\det(W[\text{occ}, :])$.
    sign : Array
        Canonical permutation sign $\sigma(\text{occ}) \in \{-1, +1\}$.
    """

    occ: Array
    inv: Array
    amp: Array
    sign: Array


def init_slater_cache(orbitals: Array, occ: Array, *, sort_occ: bool = False) -> SlaterCache:
    r"""Initialize a :class:`SlaterCache` via `fermix.det(..., return_inv=True)`."""
    occ_i = jnp.asarray(occ, dtype=jnp.int32)
    if sort_occ:
        occ_i = jnp.sort(occ_i)
    minor = orbitals[occ_i]
    det_val, inv = _fermix_det(minor, return_inv=True)
    sign = permutation_parity(occ_i).astype(det_val.real.dtype)
    return SlaterCache(occ=occ_i, inv=inv, amp=sign * det_val, sign=sign)


def slater_hop_ratio(
    orbitals: Array,
    cache: SlaterCache,
    slot: Array,
    new_mode: Array,
    *,
    return_update: bool = False,
) -> Array | tuple[Array, SlaterCache]:
    r"""Canonical signed ratio $\Psi(I')/\Psi(I)$ for a single-particle Slater hop via `lrux.det_lru`.

    Replaces occupied mode `cache.occ[slot]` with unoccupied `new_mode`.
    When `return_update=True`, also returns the updated :class:`SlaterCache`.
    """
    lrux = _require_lrux()
    s = jnp.asarray(slot, dtype=jnp.int32)
    m = jnp.asarray(new_mode, dtype=jnp.int32)
    old_mode = cache.occ[s]
    delta = orbitals[m] - orbitals[old_mode]
    parity = single_hop_parity(cache.occ, s, m).astype(cache.amp.real.dtype)

    return _hop(lrux.det_lru, (delta, s), cache, s, m, parity, return_update)


def slater_k_hop_ratio(
    orbitals: Array,
    cache: SlaterCache,
    slots: Array,
    new_modes: Array,
    *,
    return_update: bool = False,
) -> Array | tuple[Array, SlaterCache]:
    r"""Canonical signed ratio $\Psi(I')/\Psi(I)$ for a simultaneous $k$-particle Slater hop via `lrux.det_lru`."""
    lrux = _require_lrux()
    s = jnp.atleast_1d(jnp.asarray(slots, dtype=jnp.int32))
    m = jnp.atleast_1d(jnp.asarray(new_modes, dtype=jnp.int32))
    # A' - A = sum_r e_{s_r} d_r^T = E D^T -> lrux.det_lru(inv, u=D, v=slots)
    delta_cols = (orbitals[m] - orbitals[cache.occ[s]]).T
    parity = multi_hop_parity(cache.occ, s, m).astype(cache.amp.real.dtype)

    return _hop(lrux.det_lru, (delta_cols, s), cache, s, m, parity, return_update)


def slater_inverse_residual(orbitals: Array, cache: SlaterCache) -> Array:
    r"""Return $\max_{ij} |(W[\text{occ}, :]\, A^{-1} - I)_{ij}|$ to monitor drift."""
    minor = orbitals[cache.occ]
    n = minor.shape[-1]
    eye = jnp.eye(n, dtype=minor.dtype)
    return jnp.max(jnp.abs(minor @ cache.inv - eye))


# ---------------------------------------------------------------------------
# Pfaffian / Thouless low-rank cache & updates (`fermix.pf` + `lrux.pf_lru`)
# ---------------------------------------------------------------------------


class PfaffianCache(NamedTuple):
    r"""Cached fixed-table Pfaffian (even Thouless) state for incremental VMC updates.

    Attributes
    ----------
    occ : Array
        Integer occupied mode indices of even length `(n,)` (arbitrary slot order).
    inv : Array
        Cached inverse $(F[\text{occ}, \text{occ}])^{-1}$ of shape `(n, n)`.
    amp : Array
        Canonical signed amplitude $\sigma(\text{occ})\,\mathrm{Pf}(F[\text{occ}, \text{occ}])$.
    sign : Array
        Canonical permutation sign $\sigma(\text{occ}) \in \{-1, +1\}$.
    """

    occ: Array
    inv: Array
    amp: Array
    sign: Array


def init_pfaffian_cache(pairing: Array, occ: Array, *, sort_occ: bool = False) -> PfaffianCache:
    r"""Initialize a :class:`PfaffianCache` via `fermix.pf(..., return_inv=True)`."""
    occ_i = jnp.asarray(occ, dtype=jnp.int32)
    if sort_occ:
        occ_i = jnp.sort(occ_i)
    minor = pairing[occ_i[:, None], occ_i[None, :]]
    pf_val, inv = _fermix_pf(minor, return_inv=True)
    sign = permutation_parity(occ_i).astype(pf_val.real.dtype)
    return PfaffianCache(occ=occ_i, inv=inv, amp=sign * pf_val, sign=sign)


def pfaffian_hop_ratio(
    pairing: Array,
    cache: PfaffianCache,
    slot: Array,
    new_mode: Array,
    *,
    return_update: bool = False,
) -> Array | tuple[Array, PfaffianCache]:
    r"""Canonical signed ratio $\Psi(I')/\Psi(I)$ for a single-particle Pfaffian hop via `lrux.pf_lru`.

    Uses exact skew rank-2 decomposition $A' = A + e_s d^{\mathsf{T}} - d e_s^{\mathsf{T}}
    = A - [d, e_s] J_2 [d, e_s]^{\mathsf{T}}$ with $d_s = 0$ (ordinary transpose
    even for complex pairing matrices).
    """
    lrux = _require_lrux()
    s = jnp.asarray(slot, dtype=jnp.int32)
    m = jnp.asarray(new_mode, dtype=jnp.int32)
    old_mode = cache.occ[s]
    delta = pairing[m, cache.occ] - pairing[old_mode, cache.occ]
    delta = jnp.where(jnp.arange(delta.size) == s % delta.size, 0, delta)
    parity = single_hop_parity(cache.occ, s, m).astype(cache.amp.real.dtype)

    return _hop(lrux.pf_lru, ((delta, s),), cache, s, m, parity, return_update)


def pfaffian_k_hop_ratio(
    pairing: Array,
    cache: PfaffianCache,
    slots: Array,
    new_modes: Array,
    *,
    return_update: bool = False,
) -> Array | tuple[Array, PfaffianCache]:
    r"""Canonical signed ratio $\Psi(I')/\Psi(I)$ for a simultaneous $k$-particle Pfaffian hop via `lrux.pf_lru`.

    Constructs the exact skew rank-$2k$ update $A' - A = E D^{\mathsf{T}} - D E^{\mathsf{T}}
    = -[D, E] J_{2k} [D, E]^{\mathsf{T}}$ where $E$ holds unit columns `slots`
    and $D \in \mathbb{C}^{n \times k}$ halves the $k\times k$ slot intersection block.
    """
    lrux = _require_lrux()
    s = jnp.atleast_1d(jnp.asarray(slots, dtype=jnp.int32))
    m = jnp.atleast_1d(jnp.asarray(new_modes, dtype=jnp.int32))
    old_modes = cache.occ[s]
    # Off-slot entries: D[q, p] = F[m_p, occ[q]] - F[old_p, occ[q]]
    D = (
        pairing[m[:, None], cache.occ[None, :]] - pairing[old_modes[:, None], cache.occ[None, :]]
    ).T
    # k x k intersection block: D[s_q, p] = 0.5 * (F[m_p, m_q] - F[old_p, old_q])
    delta_kk = (
        pairing[m[:, None], m[None, :]] - pairing[old_modes[:, None], old_modes[None, :]]
    ).T
    in_slot = jnp.zeros(D.shape[0], dtype=bool).at[s].set(True)
    D = jnp.where(in_slot[:, None], 0, D).at[s, :].add(0.5 * delta_kk)
    parity = multi_hop_parity(cache.occ, s, m).astype(cache.amp.real.dtype)

    return _hop(lrux.pf_lru, ((D, s),), cache, s, m, parity, return_update)


def pfaffian_inverse_residual(pairing: Array, cache: PfaffianCache) -> Array:
    r"""Return $\max_{ij} |(F[\text{occ}, \text{occ}]\, A^{-1} - I)_{ij}|$ to monitor drift."""
    minor = pairing[cache.occ[:, None], cache.occ[None, :]]
    n = minor.shape[-1]
    eye = jnp.eye(n, dtype=minor.dtype)
    return jnp.max(jnp.abs(minor @ cache.inv - eye))


__all__ = [
    "PfaffianCache",
    "SlaterCache",
    "init_pfaffian_cache",
    "init_slater_cache",
    "multi_hop_parity",
    "permutation_parity",
    "pfaffian_hop_ratio",
    "pfaffian_inverse_residual",
    "pfaffian_k_hop_ratio",
    "single_hop_parity",
    "slater_hop_ratio",
    "slater_inverse_residual",
    "slater_k_hop_ratio",
]
