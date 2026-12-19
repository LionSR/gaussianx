r"""Operator compilation from gaussianx IR and high-level Hamiltonians to exact Fock operators.

Supports every `OperatorWord.kind` in `gaussianx.operator.terms` and every high-level
Hamiltonian (`OperatorSum`, `Harmonic`, `QuadraticFermion`, `Hubbard`, `BoseHubbard`,
`BosePolaronRecoil`, `SpinHamiltonian`, `DensityPhonon`, `Schwinger1D`,
`EffectiveHubbardHamiltonian`, and `InFrame`) in both `"dense"` and matrix-free
`"matvec"` modes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..operator.bose_hubbard import BoseHubbard, BosePolaronRecoil
from ..operator.coupled import DensityPhonon, InFrame
from ..operator.hubbard import Hubbard
from ..operator.quadratic import Harmonic, QuadraticFermion
from ..operator.schwinger import Schwinger1D
from ..operator.spin import SpinHamiltonian
from ..operator.terms import OperatorSum, OperatorWord
from ..vqs.exact_sector import SpinSectorSpace
from ..vqs.matter_backend import EffectiveHubbardHamiltonian, _is_traced
from .spaces import (
    BosonFock,
    FermionFock,
    FockSpace,
    ProductSpace,
    SpinFock,
    SymmetrySector,
    _apply_local_matrix_on_axis,
    _cyclic_offsets,
    _as_fock_space,
    _kron_list,
    _space_dim,
    _space_sector,
    _spin_sector_tables,
)


def _is_zero(x: Any) -> bool:
    """Whether `x` is known at compile time and vanishes.

    A compiled operator is real when its coefficients have real dtypes. Beyond dtypes, only
    this test is used: a concrete coefficient whose imaginary part is zero, or whose entries
    for odd powers of $p$ or $S^y$ are all zero, also gives a real operator.
    """
    return not _is_traced(x) and not np.any(np.asarray(x))


def _nonzero(x: Any) -> np.ndarray:
    """Boolean mask of the entries of `x` that may be nonzero (all of them when traced)."""
    return np.ones(x.shape, dtype=bool) if _is_traced(x) else np.asarray(x) != 0


def _known(x: Any) -> Any:
    """Return `x` as a NumPy array when its value is known at compile time."""
    return x if _is_traced(x) else np.asarray(x)


def _drop_zero_imag(op: Any) -> Any:
    """Replace complex coefficients of `op` whose imaginary part is known to vanish by real ones."""
    if isinstance(op, InFrame):
        return op

    def real(x):
        if not isinstance(x, (jax.Array, np.ndarray)) or _is_traced(x) or not np.iscomplexobj(x):
            return x
        x_np = np.asarray(x)
        if not _is_zero(x_np.imag):
            return x
        with jax.ensure_compile_time_eval():
            return jnp.asarray(x_np.real)

    return jax.tree.map(real, op)


def _absorb_i(coeff: Array, n_imag: np.ndarray) -> Array:
    r"""Return $i^{n_{\mathrm{imag}}}$ `coeff`, real when the entries with odd powers are known to vanish.

    $p = i\,(b^\dagger - b)$ and $S^y$ are $i$ times a real matrix. The factors $i$ go into the
    coefficients, so even powers, such as $p^2$ and $S^y S^y$, keep an operator real.
    """
    n_imag = np.broadcast_to(n_imag, coeff.shape)
    phases = np.array([1.0, 1j, -1.0, -1j])
    if not _is_traced(coeff) and _is_zero(np.asarray(coeff)[n_imag % 2 == 1]):
        phases = np.array([1.0, 0.0, -1.0, 0.0])
    return coeff * phases[n_imag % 4]


@lru_cache(maxsize=32)
def _prefix_parity(n_before: int) -> np.ndarray:
    r"""Return $(-1)^{\mathrm{popcount}(a)}$ for $a = 0, \dots, 2^{n_{\mathrm{before}}} - 1$ as NumPy array."""
    a = np.arange(1 << n_before, dtype=np.int64)
    parity = np.zeros_like(a)
    tmp = a.copy()
    while np.any(tmp):
        parity ^= tmp & 1
        tmp >>= 1
    return np.where(parity == 1, -1.0, 1.0).astype(np.float64)


# ---------------------------------------------------------------------------
# Matrix-free primitive actions on canonical Fock spaces
# ---------------------------------------------------------------------------


def _fermion_full_apply_c(psi: Array, m: int, n_modes: int) -> Array:
    """Apply canonical MSB annihilation $c_m$ to flat `(2**N,)` vector in $O(2^N)$."""
    x = psi.reshape(1 << m, 2, 1 << (n_modes - 1 - m))
    sgn = jnp.asarray(_prefix_parity(m), dtype=psi.dtype)
    z = jnp.zeros_like(x[:, 0, :])
    return jnp.stack((sgn[:, None] * x[:, 1, :], z), axis=1).reshape(-1)


def _fermion_full_apply_cd(psi: Array, m: int, n_modes: int) -> Array:
    r"""Apply canonical MSB creation $c_m^\dagger$ to flat `(2**N,)` vector in $O(2^N)$."""
    x = psi.reshape(1 << m, 2, 1 << (n_modes - 1 - m))
    sgn = jnp.asarray(_prefix_parity(m), dtype=psi.dtype)
    z = jnp.zeros_like(x[:, 0, :])
    return jnp.stack((z, sgn[:, None] * x[:, 0, :]), axis=1).reshape(-1)


def _boson_apply_x(psi: Array, m: int, space: BosonFock) -> Array:
    return space.apply_b(psi, m) + space.apply_bd(psi, m)


def _boson_apply_Q(psi: Array, idx: int, space: BosonFock) -> Array:
    r"""Apply entry `idx` of the real matrices $(x_0, \dots, x_{M-1}, -i p_0, \dots, -i p_{M-1})$."""
    if idx < space.n_modes:
        return _boson_apply_x(psi, idx, space)
    m = idx - space.n_modes
    return space.apply_bd(psi, m) - space.apply_b(psi, m)  # -i p_m


def _materialize_dense(matvec: Callable[[Array], Array], dim: int, dtype: Any) -> Array:
    """Materialize a `(dim, dim)` matrix from a linear `matvec`, in batches of columns when it is large."""
    if dim <= 1024:
        return jax.vmap(matvec)(jnp.eye(dim, dtype=dtype)).T
    column = lambda i: matvec(jnp.zeros(dim, dtype=dtype).at[i].set(1.0))
    return jax.lax.map(column, jnp.arange(dim), batch_size=256).T


# ---------------------------------------------------------------------------
# FockOperator container
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FockOperator:
    r"""Compiled linear operator acting on a `FockSpace` (or `SpinSectorSpace`).

    Supports direct vector application `H(psi)` (accepting flat `(D,)` kets or
    2D `(D_dn, D_up)` spin-sector arrays) and on-demand dense realization `H.to_dense()`.
    """

    space: FockSpace | SpinSectorSpace
    matvec: Callable[[Array], Array]
    _dense: Array | None = None
    dtype: Any = jnp.complex128

    @property
    def dim(self) -> int:
        return _space_dim(self.space)

    @property
    def shape(self) -> tuple[int, int]:
        d = self.dim
        return (d, d)

    def __call__(self, psi: Array) -> Array:
        arr = jnp.asarray(psi)
        if arr.ndim == 2 and isinstance(self.space, SpinSectorSpace) and arr.shape == self.space.shape:
            return self.matvec(arr.reshape(-1)).reshape(self.space.shape)
        if arr.ndim == 2 and isinstance(self.space, FermionFock) and self.space.is_spin_sector:
            sp_shape = self.space.as_spin_sector().shape
            if arr.shape == sp_shape:
                return self.matvec(arr.reshape(-1)).reshape(sp_shape)
        if arr.ndim != 1 or arr.shape[0] != self.dim:
            raise ValueError(
                f"Expected state vector of length {self.dim}, got shape {arr.shape}."
            )
        return self.matvec(arr)

    def to_dense(self) -> Array:
        """Return the exact `(dim, dim)` dense matrix representation."""
        if self._dense is not None:
            return self._dense
        return _materialize_dense(self.matvec, self.dim, self.dtype)

    def __neg__(self) -> FockOperator:
        return self * (-1.0)

    def __mul__(self, scalar: Any) -> FockOperator:
        s = jnp.asarray(scalar)
        out_dtype = jnp.result_type(self.dtype, s)
        dense = None if self._dense is None else (self._dense * s).astype(out_dtype)
        mv = (lambda v: dense @ v) if dense is not None else (lambda v: s * self.matvec(v))
        return FockOperator(space=self.space, matvec=mv, _dense=dense, dtype=out_dtype)

    def __rmul__(self, scalar: Any) -> FockOperator:
        return self.__mul__(scalar)

    def __add__(self, other: FockOperator | float | complex | Array) -> FockOperator:
        if isinstance(other, FockOperator):
            if other.dim != self.dim:
                raise ValueError(
                    f"Cannot add FockOperators of dimensions {self.dim} and {other.dim}."
                )
            out_dtype = jnp.result_type(self.dtype, other.dtype)
            if self._dense is not None and other._dense is not None:
                dense = (self._dense + other._dense).astype(out_dtype)
                return FockOperator(self.space, lambda v: dense @ v, _dense=dense, dtype=out_dtype)
            mv_a, mv_b = self.matvec, other.matvec
            return FockOperator(
                self.space,
                lambda v: mv_a(v).astype(out_dtype) + mv_b(v).astype(out_dtype),
                _dense=None,
                dtype=out_dtype,
            )
        s = jnp.asarray(other)
        out_dtype = jnp.result_type(self.dtype, s)
        if self._dense is not None:
            dense = self._dense.astype(out_dtype) + s * jnp.eye(self.dim, dtype=out_dtype)
            return FockOperator(self.space, lambda v: dense @ v, _dense=dense, dtype=out_dtype)
        mv_a = self.matvec
        return FockOperator(
            self.space,
            lambda v: mv_a(v).astype(out_dtype) + s * v.astype(out_dtype),
            _dense=None,
            dtype=out_dtype,
        )

    def __radd__(self, other: Any) -> FockOperator:
        return self.__add__(other)

    def __sub__(self, other: FockOperator | float | complex | Array) -> FockOperator:
        return self + (-other)

    def __rsub__(self, other: Any) -> FockOperator:
        return (-self) + other


# ---------------------------------------------------------------------------
# Single-word compilers by sector
# ---------------------------------------------------------------------------


def _resolve_spin_local_twist(
    twist: Array,
    space: SpinFock,
    batch_size: int,
    sector_hint: Any,
) -> Array:
    """Resolve `local_product` twist into diagonal phase angles of shape `(B, N, d)`."""
    n = space.n_sites
    d = int(space.local_dim)
    tw = jnp.asarray(twist)
    sec = space.sector if sector_hint is None else sector_hint

    if sec == "cluster" or space.charges is not None:
        if space.charges is None:
            if tw.ndim == 2 and tw.shape == (n, d):
                return jnp.broadcast_to(tw[None, :, :], (batch_size, n, d))
            if tw.ndim == 3 and tw.shape[-2:] == (n, d):
                return tw
            raise ValueError(
                f"Cluster twist shape {tw.shape} requires SpinFock(..., charges=...) "
                f"or shape ({n}, {d}) / (B, {n}, {d})."
            )
        ch = jnp.asarray(space.charges, dtype=tw.dtype)  # (N_c, k_c, d_c)
        n_c, k_c, d_c = ch.shape
        if tw.ndim == 1 and tw.shape[0] == n_c * k_c:
            th = jnp.einsum("ca,cam->cm", tw.reshape(n_c, k_c), ch)
            return jnp.broadcast_to(th[None, :, :], (batch_size, n_c, d_c))
        if tw.ndim == 2 and tw.shape == (n_c, k_c):
            th = jnp.einsum("ca,cam->cm", tw, ch)
            return jnp.broadcast_to(th[None, :, :], (batch_size, n_c, d_c))
        if tw.ndim == 2 and tw.shape[-1] == n_c * k_c:
            return jnp.einsum("bca,cam->bcm", tw.reshape(batch_size, n_c, k_c), ch)
        if tw.ndim == 3 and tw.shape[-2:] == (n_c, k_c):
            return jnp.einsum("bca,cam->bcm", tw, ch)
        if tw.ndim == 2 and tw.shape == (n_c, d_c):
            return jnp.broadcast_to(tw[None, :, :], (batch_size, n_c, d_c))
        if tw.ndim == 3 and tw.shape[-2:] == (n_c, d_c):
            return tw
        raise ValueError(f"Incompatible cluster twist shape {tw.shape}.")

    if sec == "sun":
        if tw.ndim == 1 and tw.shape[0] == n * d:
            return jnp.broadcast_to(tw.reshape(1, n, d), (batch_size, n, d))
        if tw.ndim == 2 and tw.shape == (n, d):
            return jnp.broadcast_to(tw[None, :, :], (batch_size, n, d))
        if tw.ndim == 2 and tw.shape[-1] == n * d:
            return tw.reshape(batch_size, n, d)
        if tw.ndim == 3 and tw.shape[-2:] == (n, d):
            return tw
        raise ValueError(f"Incompatible SU(d) twist shape {tw.shape} for N={n}, d={d}.")

    # Default: spin-S (twist multiplies S_z eigenvalues [S, S-1, ..., -S])
    s = space.spin
    ms = jnp.array([s - m for m in range(d)], dtype=tw.dtype)
    if tw.ndim == 1:
        th = tw[:, None] * ms[None, :]
        return jnp.broadcast_to(th[None, :, :], (batch_size, n, d))
    if tw.ndim == 2 and tw.shape[-1] == n:
        return tw[:, :, None] * ms[None, None, :]
    if tw.ndim == 2 and tw.shape == (n, d):
        return jnp.broadcast_to(tw[None, :, :], (batch_size, n, d))
    if tw.ndim == 3 and tw.shape[-2:] == (n, d):
        return tw
    raise ValueError(f"Incompatible spin twist shape {tw.shape} for N={n}, d={d}.")


def _spin_sector_matvec(sites: np.ndarray, mats: Array, space: SpinFock) -> Callable[[Array], Array]:
    r"""Apply $\sum_b T_b$ on a fixed-`n_up` sector, with `mats[b]` a $2^k \times 2^k$ matrix on `sites[b]`.

    The rows of `sites` hold $k$ distinct sites, the first one being the most significant.
    An element between local states $c$ and $c \oplus x$ contributes
    $T_{c,\, c \oplus x}\, \psi(s \oplus x)$ to state $s$, so each flip mask $x$ costs one gather.
    """
    k = sites.shape[1]
    c = np.arange(1 << k)
    down = np.bitwise_count(c)
    if not _is_traced(mats) and np.abs(np.asarray(mats)[:, down[:, None] != down[None, :]]).max(initial=0.0) > 1e-12:
        raise ValueError("The operator changes the number of up spins; use the full SpinFock(n_sites).")
    states_np, offset_np, rank_lo_np, n_lo = _spin_sector_tables(space.n_sites, int(space.n_up))
    itype = states_np.dtype
    states, offset, rank_lo = (jnp.asarray(t) for t in (states_np, offset_np, rank_lo_np))
    shifts = (space.n_sites - 1 - sites).astype(itype)  # bit position of each site
    place = np.arange(k - 1, -1, -1)

    def local_state(shift: Array) -> Array:
        return sum(((states >> shift[r]) & 1) << int(place[r]) for r in range(k))

    def add_diagonal(diag: Array, term: tuple[Array, Array]) -> tuple[Array, None]:
        shift, values = term
        return diag + values[local_state(shift)], None

    diag, _ = jax.lax.scan(
        add_diagonal, jnp.zeros(states.shape, mats.dtype), (jnp.asarray(shifts), mats[:, c, c])
    )

    flips = np.array([x for x in c[1:] if down[x] % 2 == 0], dtype=int)
    allowed = down[None, :] == down[flips[:, None] ^ c[None, :]]
    amps = mats[:, c[None, :], flips[:, None] ^ c[None, :]] * allowed  # (rows, flips, 2**k)
    bits = (flips[:, None] >> place) & 1
    masks = (bits[None] << shifts[:, None, :]).sum(axis=-1).astype(itype)
    used = np.flatnonzero(_nonzero(amps).any(axis=(1, 2))) if flips.size else np.arange(0)
    terms = (jnp.asarray(shifts[used]), amps[used], jnp.asarray(masks[used]))

    def matvec(psi: Array) -> Array:
        def add_flips(out: Array, term: tuple[Array, Array, Array]) -> tuple[Array, None]:
            shift, amp, mask = term
            here = local_state(shift)
            for x in range(flips.size):
                target = states ^ mask[x]
                source = offset[target >> n_lo] + rank_lo[target & ((1 << n_lo) - 1)]
                # `source` is meaningless where the flip leaves the sector; `amp` vanishes there.
                out = out + amp[x][here] * psi[source]
            return out, None

        out = (diag * psi).astype(jnp.result_type(psi, mats))
        return jax.lax.scan(add_flips, out, terms)[0] if used.size else out

    return matvec


def _compile_local_product_sector(word: OperatorWord, space: SpinFock) -> Callable[[Array], Array]:
    """Compile `local_product` words, each of which must conserve `n_up`, on a fixed-`n_up` sector."""
    if word.twist is not None or _is_traced(word.sites):
        raise ValueError(
            "A fixed n_up sector needs untwisted words with static sites (NumPy arrays inside jit); "
            "use the full SpinFock(n_sites) otherwise."
        )
    sites = np.atleast_2d(np.asarray(word.sites))
    ops = word.ops.reshape(*sites.shape, 2, 2)
    coeff = jnp.atleast_1d(word.coeff)
    # A product visiting a site twice is first reduced to one matrix per site.
    groups: dict[tuple[int, ...], list[int]] = {}
    for b, row in enumerate(sites.tolist()):
        groups.setdefault(tuple(row.index(site) for site in row), []).append(b)
    matvecs = []
    for pattern, rows in groups.items():
        firsts = sorted(set(pattern))
        mats = coeff[jnp.asarray(rows)][:, None, None]
        for first in firsts:
            slots = [r for r, f in enumerate(pattern) if f == first]
            local = ops[np.asarray(rows), slots[0]]
            for r in slots[1:]:
                local = local @ ops[np.asarray(rows), r]
            dim = 2 * mats.shape[-1]
            mats = jnp.einsum("bmn,bkl->bmknl", mats, local).reshape(-1, dim, dim)
        matvecs.append(_spin_sector_matvec(sites[rows][:, firsts], mats, space))
    return lambda psi: sum((mv(psi) for mv in matvecs), jnp.zeros_like(psi))


def _compile_local_product(word: OperatorWord, space: SpinFock) -> Callable[[Array], Array]:
    """Matrix-free compiler for `local_product` words (with arbitrary support and optional twist)."""
    sites = jnp.asarray(word.sites, dtype=jnp.int32)
    ops = _known(word.ops)
    coeff = jnp.asarray(word.coeff)
    if sites.ndim == 1:
        sites = sites[None, :]
        ops = ops[None, ...]
        coeff = jnp.atleast_1d(coeff)

    B, k = int(sites.shape[0]), int(sites.shape[1])
    d = int(space.local_dim)
    n = space.n_sites
    local_dims = space.local_dims
    if B == 0:
        return lambda psi: jnp.zeros_like(psi)

    has_twist = word.twist is not None
    cdtype = jnp.result_type(ops, coeff, 1j if has_twist else jnp.float64)
    ops_c = ops.astype(cdtype)
    coeff_c = coeff.astype(cdtype)
    exp_tw = (
        jnp.exp(1j * _resolve_spin_local_twist(word.twist, space, B, word.sector)).astype(cdtype)
        if has_twist
        else None
    )

    # Static fast path when sites are concrete (common for Hamiltonians & benchmarks).
    if not _is_traced(sites):
        sites_np = np.asarray(sites, dtype=np.int32)
        used = np.flatnonzero(_nonzero(coeff))

        def matvec(psi: Array) -> Array:
            psi_t = psi.astype(jnp.result_type(psi, cdtype)).reshape(local_dims)
            out_t = jnp.zeros_like(psi_t)
            for b in used:
                term = psi_t
                # Ordered product L_0 L_1 ... L_{k-1} applies right-to-left on |psi>.
                for r in range(k - 1, -1, -1):
                    term = _apply_local_matrix_on_axis(term, ops_c[b, r], int(sites_np[b, r]))
                if exp_tw is not None:
                    for site_idx in range(n):
                        sh = [1] * n
                        sh[site_idx] = d
                        term = term * exp_tw[b, site_idx].reshape(sh)
                out_t = out_t + coeff_c[b] * term
            return out_t.reshape(-1)

        return matvec

    # General traced-site fallback via lax.switch over site axis.
    ops_c = jnp.asarray(ops_c)

    def _apply_one_site(tensor: Array, site_idx: Array, mat: Array) -> Array:
        branches = [
            (lambda s: lambda t, m: _apply_local_matrix_on_axis(t, m, s))(s)
            for s in range(n)
        ]
        return jax.lax.switch(site_idx, branches, tensor, mat)

    def matvec_traced(psi: Array) -> Array:
        psi_t = psi.astype(jnp.result_type(psi, cdtype)).reshape(local_dims)

        def apply_b(b_idx):
            term = psi_t
            for r in range(k - 1, -1, -1):
                term = _apply_one_site(term, sites[b_idx, r], ops_c[b_idx, r])
            if exp_tw is not None:
                for site_idx in range(n):
                    sh = [1] * n
                    sh[site_idx] = d
                    term = term * exp_tw[b_idx, site_idx].reshape(sh)
            return coeff_c[b_idx] * term

        return jnp.sum(jax.vmap(apply_b)(jnp.arange(B)), axis=0).reshape(-1)

    return matvec_traced


def _fermion_apply_twist_left(
    psi: Array, twist: Array | None, occ: Array
) -> Array:
    if twist is None:
        return psi
    ph = jnp.exp(1j * (occ @ jnp.asarray(twist)))
    return psi * ph.astype(jnp.result_type(psi, ph))


def _fermion_expand_spin_hopping(M: Array, n_modes: int, spinful: bool) -> Array:
    """Accept `(N_sites, N_sites)` or `(2*N_sites, 2*N_sites)` on spinful spaces."""
    M_arr = jnp.asarray(M)
    if M_arr.shape == (n_modes, n_modes):
        return M_arr
    if spinful and M_arr.shape == (n_modes // 2, n_modes // 2):
        z = jnp.zeros_like(M_arr)
        return jnp.block([[M_arr, z], [z, M_arr]])
    raise ValueError(
        f"Incompatible fermion hopping matrix shape {M_arr.shape} for n_modes={n_modes}."
    )


def _fermion_hop_matvec_full(M: Array, n_modes: int) -> Callable[[Array], Array]:
    r"""Apply $\sum_{ij} M_{ij} c_i^\dagger c_j$ on full $2^N$ space in $O(N^2 2^N)$."""
    M_arr = jnp.asarray(M)

    def matvec(psi: Array) -> Array:
        dtype = jnp.result_type(psi, M_arr)
        psi_c = psi.astype(dtype)
        M_c = M_arr.astype(dtype)
        c_psi = jnp.stack(
            [_fermion_full_apply_c(psi_c, j, n_modes) for j in range(n_modes)], axis=0
        )  # (N, D)
        mc = M_c @ c_psi  # (N, D)
        out = jnp.zeros_like(psi_c)
        for i in range(n_modes):
            out = out + _fermion_full_apply_cd(mc[i], i, n_modes)
        return out

    return matvec


def _fermion_hop_matvec_fixed_k(M: Array, space: FermionFock) -> Callable[[Array], Array]:
    r"""Apply $\sum_{ij} M_{ij} c_i^\dagger c_j$ on fixed-$K$ `FermionFock`."""
    M_arr = jnp.asarray(M)
    occ = space.occupations
    diag_e = occ @ jnp.diagonal(M_arr)
    src, dst, sgn, i_arr, j_arr = space.hop_table
    amp = sgn.astype(M_arr.dtype) * M_arr[i_arr, j_arr]

    def matvec(psi: Array) -> Array:
        dtype = jnp.result_type(psi, M_arr)
        out = diag_e.astype(dtype) * psi.astype(dtype)
        if src.shape[0] > 0:
            out = out.at[dst].add(amp.astype(dtype) * psi[src].astype(dtype))
        return out

    return matvec


def _fermion_hop_matvec_spin_sector(M: Array, sp: SpinSectorSpace) -> Callable[[Array], Array]:
    r"""Apply spin-conserving $\sum_{ij} M_{ij} c_i^\dagger c_j$ on `SpinSectorSpace`."""
    n_s = sp.n_sites
    M_arr = jnp.asarray(M)
    if M_arr.shape == (n_s, n_s):
        M_dn = M_arr
        M_up = M_arr
    elif M_arr.shape == (2 * n_s, 2 * n_s):
        if not _is_traced(M_arr):
            off = max(
                float(jnp.max(jnp.abs(M_arr[:n_s, n_s:]))),
                float(jnp.max(jnp.abs(M_arr[n_s:, :n_s]))),
            )
            if off > 1e-12:
                raise ValueError(
                    "Spin-flipping fermion_hopping is not closed on a fixed (n_dn, n_up) SpinSectorSpace."
                )
        M_dn = M_arr[:n_s, :n_s]
        M_up = M_arr[n_s:, n_s:]
    else:
        raise ValueError(
            f"Expected hopping matrix of shape ({n_s}, {n_s}) or ({2 * n_s}, {2 * n_s}), got {M_arr.shape}."
        )

    e_dn = sp.occ_dn @ jnp.diagonal(M_dn)
    e_up = sp.occ_up @ jnp.diagonal(M_up)
    diag = e_dn[:, None] + e_up[None, :]
    src_dn, dst_dn, sgn_dn, i_dn, j_dn = sp.hop_dn
    src_up, dst_up, sgn_up, i_up, j_up = sp.hop_up
    amp_dn = sgn_dn.astype(M_dn.dtype) * M_dn[i_dn, j_dn]
    amp_up = sgn_up.astype(M_up.dtype) * M_up[i_up, j_up]
    shape = sp.shape

    def matvec(psi: Array) -> Array:
        dtype = jnp.result_type(psi, M_arr)
        p = psi.astype(dtype).reshape(shape)
        out = diag.astype(dtype) * p
        if src_dn.shape[0] > 0:
            out = out.at[dst_dn, :].add(p[src_dn, :] * amp_dn.astype(dtype)[:, None])
        if src_up.shape[0] > 0:
            out = out.at[:, dst_up].add(p[:, src_up] * amp_up.astype(dtype)[None, :])
        return out.reshape(-1)

    return matvec


def _fermion_single_epq(space: FermionFock, p: int, q: int) -> Callable[[Array], Array]:
    r"""Return matrix-free action of single bilinear $c_p^\dagger c_q$ on `FermionFock`."""
    if space.is_full:
        n = space.n_modes
        return lambda psi: _fermion_full_apply_cd(_fermion_full_apply_c(psi, q, n), p, n)
    if space.is_spin_sector:
        sp = space.as_spin_sector()
        n_s = sp.n_sites
        if (p < n_s) != (q < n_s):
            raise ValueError("Cross-spin c_p† c_q leaves SpinSectorSpace.")
        if p == q:
            col = sp.occ_dn[:, p][:, None] if p < n_s else sp.occ_up[:, p - n_s][None, :]
            return lambda psi: (psi.reshape(sp.shape) * col).reshape(-1)
        if p < n_s:
            src, dst, sgn, i_a, j_a = sp.hop_dn
            mask = (np.asarray(i_a) == p) & (np.asarray(j_a) == q)
            s_m = jnp.asarray(np.asarray(src)[mask], dtype=jnp.int32)
            d_m = jnp.asarray(np.asarray(dst)[mask], dtype=jnp.int32)
            g_m = jnp.asarray(np.asarray(sgn)[mask], dtype=jnp.float64)

            def mv_dn(psi: Array) -> Array:
                p2 = psi.reshape(sp.shape)
                out = jnp.zeros_like(p2)
                if s_m.shape[0] > 0:
                    out = out.at[d_m, :].add(p2[s_m, :] * g_m[:, None])
                return out.reshape(-1)

            return mv_dn
        src, dst, sgn, i_a, j_a = sp.hop_up
        mask = (np.asarray(i_a) == (p - n_s)) & (np.asarray(j_a) == (q - n_s))
        s_m = jnp.asarray(np.asarray(src)[mask], dtype=jnp.int32)
        d_m = jnp.asarray(np.asarray(dst)[mask], dtype=jnp.int32)
        g_m = jnp.asarray(np.asarray(sgn)[mask], dtype=jnp.float64)

        def mv_up(psi: Array) -> Array:
            p2 = psi.reshape(sp.shape)
            out = jnp.zeros_like(p2)
            if s_m.shape[0] > 0:
                out = out.at[:, d_m].add(p2[:, s_m] * g_m[None, :])
            return out.reshape(-1)

        return mv_up

    # Fixed total-K sector
    if p == q:
        col = space.occupations[:, p]
        return lambda psi: psi * col
    src, dst, sgn, i_a, j_a = space.hop_table
    mask = (np.asarray(i_a) == p) & (np.asarray(j_a) == q)
    s_m = jnp.asarray(np.asarray(src)[mask], dtype=jnp.int32)
    d_m = jnp.asarray(np.asarray(dst)[mask], dtype=jnp.int32)
    g_m = jnp.asarray(np.asarray(sgn)[mask], dtype=jnp.float64)

    def mv_k(psi: Array) -> Array:
        out = jnp.zeros_like(psi)
        if s_m.shape[0] > 0:
            out = out.at[d_m].add(psi[s_m] * g_m)
        return out

    return mv_k


def _compile_fermion_word(word: OperatorWord, space: FermionFock) -> Callable[[Array], Array]:
    """Matrix-free compiler for every fermionic `OperatorWord.kind`."""
    kind = word.kind
    n = space.n_modes
    occ = space.occupations

    if kind == "constant":
        c = jnp.asarray(word.coeff)
        return lambda psi: _fermion_apply_twist_left(c * psi, word.twist, occ)

    if kind in ("fermion_hopping", "fermion_quadratic"):
        if space.is_spin_sector:
            base = _fermion_hop_matvec_spin_sector(word.coeff, space.as_spin_sector())
        else:
            M = _fermion_expand_spin_hopping(word.coeff, n, space.spinful or (n % 2 == 0))
            base = _fermion_hop_matvec_full(M, n) if space.is_full else _fermion_hop_matvec_fixed_k(M, space)
        return lambda psi: _fermion_apply_twist_left(base(psi), word.twist, occ)

    if kind == "fermion_hopping_twisted_matrix":
        M = jnp.asarray(word.coeff)
        tw = jnp.asarray(word.twist)  # (N, N, N)
        cdtype = jnp.result_type(M, tw, 1j)
        M_c = M.astype(cdtype)
        hops = np.argwhere(_nonzero(word.coeff))
        if space.is_full:
            def mv_tw_full(psi: Array) -> Array:
                psi_c = psi.astype(cdtype)
                c_psi = [_fermion_full_apply_c(psi_c, j, n) for j in range(n)]
                out = jnp.zeros_like(psi_c)
                for i, j in hops:
                    term = _fermion_full_apply_cd(c_psi[j], int(i), n)
                    ph = jnp.exp(1j * (occ @ tw[i, j])).astype(cdtype)
                    out = out + M_c[i, j] * ph * term
                return out

            return mv_tw_full

        if space.is_spin_sector:
            sp = space.as_spin_sector()
            n_s = sp.n_sites
            src_dn, dst_dn, sgn_dn, i_dn, j_dn = sp.hop_dn
            src_up, dst_up, sgn_up, i_up, j_up = sp.hop_up
            occ_3 = occ.reshape(*sp.shape, n)

            def mv_tw_sp(psi: Array) -> Array:
                p = psi.astype(cdtype).reshape(sp.shape)
                diag = jnp.zeros(sp.shape, dtype=cdtype)
                for i in range(n):
                    ph_ii = jnp.exp(1j * jnp.einsum("abk,k->ab", occ_3, tw[i, i]))
                    diag = diag + M_c[i, i] * ph_ii * occ_3[:, :, i]
                out = diag * p
                if src_dn.shape[0] > 0:
                    tw_dn = tw[i_dn, j_dn]  # (nnz_dn, 2*n_s)
                    ph_own = jnp.sum(sp.occ_dn[dst_dn] * tw_dn[:, :n_s], axis=1)
                    ph_other = tw_dn[:, n_s:] @ sp.occ_up.T
                    amp = (sgn_dn * M_c[i_dn, j_dn])[:, None] * jnp.exp(1j * (ph_own[:, None] + ph_other))
                    out = out.at[dst_dn, :].add(p[src_dn, :] * amp)
                if src_up.shape[0] > 0:
                    tw_up = tw[n_s + i_up, n_s + j_up]  # (nnz_up, 2*n_s)
                    ph_own = jnp.sum(sp.occ_up[dst_up] * tw_up[:, n_s:], axis=1)
                    ph_other = sp.occ_dn @ tw_up[:, :n_s].T
                    amp = (sgn_up * M_c[n_s + i_up, n_s + j_up])[None, :] * jnp.exp(
                        1j * (ph_own[None, :] + ph_other)
                    )
                    out = out.at[:, dst_up].add(p[:, src_up] * amp)
                return out.reshape(-1)

            return mv_tw_sp

        # Fixed total-K sector
        src, dst, sgn, i_arr, j_arr = space.hop_table
        ph_off = jnp.exp(1j * jnp.sum(occ[dst] * tw[i_arr, j_arr], axis=-1)).astype(cdtype)
        amp_off = sgn.astype(cdtype) * M_c[i_arr, j_arr] * ph_off

        def mv_tw_k(psi: Array) -> Array:
            psi_c = psi.astype(cdtype)
            diag = jnp.zeros((space.dim,), dtype=cdtype)
            for i in range(n):
                diag = diag + M_c[i, i] * jnp.exp(1j * (occ @ tw[i, i])) * occ[:, i]
            out = diag * psi_c
            if src.shape[0] > 0:
                out = out.at[dst].add(amp_off * psi_c[src])
            return out

        return mv_tw_k

    if kind == "fermion_pairing":
        Delta = jnp.asarray(word.coeff)
        if not space.is_full:
            if not _is_traced(Delta) and float(jnp.max(jnp.abs(Delta))) == 0.0:
                return lambda psi: jnp.zeros_like(psi)
            raise ValueError(
                "Nonzero fermion_pairing does not conserve particle number; use full FermionFock(n_modes)."
            )

        def mv_pair(psi: Array) -> Array:
            dtype = jnp.result_type(psi, Delta)
            psi_c = psi.astype(dtype)
            D_c = Delta.astype(dtype)
            cd_psi = jnp.stack([_fermion_full_apply_cd(psi_c, j, n) for j in range(n)], axis=0)
            c_psi = jnp.stack([_fermion_full_apply_c(psi_c, i, n) for i in range(n)], axis=0)
            d_cd = D_c @ cd_psi  # sum_j Delta_{ij} c_j† |psi>
            dc_c = D_c.conj().T @ c_psi  # sum_i Delta_{ij}^* c_i |psi>
            out = jnp.zeros_like(psi_c)
            for i in range(n):
                out = out + 0.5 * _fermion_full_apply_cd(d_cd[i], i, n)
                out = out + 0.5 * _fermion_full_apply_c(dc_c[i], i, n)
            return _fermion_apply_twist_left(out, word.twist, occ)

        return mv_pair

    if kind in ("fermion_nambu", "fermion_bdg"):
        h_f = jnp.asarray(word.coeff)
        if h_f.shape != (2 * n, 2 * n):
            raise ValueError(f"Expected Nambu matrix of shape ({2 * n}, {2 * n}), got {h_f.shape}.")
        h11 = h_f[:n, :n]
        h12 = h_f[:n, n:]
        h21 = h_f[n:, :n]
        h22 = h_f[n:, n:]
        const_shift = 0.5 * jnp.trace(h22)
        h_eff = 0.5 * (h11 - h22.T)

        if not space.is_full:
            if not _is_traced(h_f):
                anom = max(float(jnp.max(jnp.abs(h12))), float(jnp.max(jnp.abs(h21))))
                if anom > 1e-12:
                    raise ValueError(
                        "Anomalous fermion_nambu block does not conserve particle number; "
                        "use full FermionFock(n_modes)."
                    )
            hop_mv = (
                _fermion_hop_matvec_spin_sector(h_eff, space.as_spin_sector())
                if space.is_spin_sector
                else _fermion_hop_matvec_fixed_k(h_eff, space)
            )
            return lambda psi: _fermion_apply_twist_left(
                const_shift * psi + hop_mv(psi), word.twist, occ
            )

        def mv_nambu(psi: Array) -> Array:
            dtype = jnp.result_type(psi, h_f)
            psi_c = psi.astype(dtype)
            c_psi = jnp.stack([_fermion_full_apply_c(psi_c, j, n) for j in range(n)], axis=0)
            cd_psi = jnp.stack([_fermion_full_apply_cd(psi_c, j, n) for j in range(n)], axis=0)
            out = const_shift.astype(dtype) * psi_c
            m_hop = h_eff.astype(dtype) @ c_psi
            m_cdcd = (0.5 * h12).astype(dtype) @ cd_psi
            m_cc = (0.5 * h21).astype(dtype) @ c_psi
            for i in range(n):
                out = out + _fermion_full_apply_cd(m_hop[i] + m_cdcd[i], i, n)
                out = out + _fermion_full_apply_c(m_cc[i], i, n)
            return _fermion_apply_twist_left(out, word.twist, occ)

        return mv_nambu

    if kind == "fermion_density_density":
        V = jnp.asarray(word.coeff)
        offset = word.aux
        if V.shape == (n, n):
            q = occ if offset is None else (occ + jnp.asarray(offset)[None, :])
            diag = 0.5 * jnp.sum((q @ V) * q, axis=-1)
        elif (n % 2 == 0) and V.shape == (n // 2, n // 2):
            n_s = n // 2
            n_site = occ[:, :n_s] + occ[:, n_s:]
            q = n_site if offset is None else (n_site + jnp.asarray(offset)[None, :])
            diag = 0.5 * jnp.sum((q @ V) * q, axis=-1)
        else:
            raise ValueError(
                f"Incompatible fermion_density_density shape {V.shape} for n_modes={n}."
            )
        return lambda psi: _fermion_apply_twist_left(diag * psi, word.twist, occ)

    if kind == "hubbard_onsite":
        if n % 2 != 0:
            raise ValueError(f"hubbard_onsite requires even n_modes = 2 * n_sites, got {n}.")
        n_s = n // 2
        u_vec = jnp.broadcast_to(jnp.asarray(word.coeff), (n_s,))
        diag = jnp.sum(u_vec[None, :] * occ[:, :n_s] * occ[:, n_s:], axis=-1)
        return lambda psi: _fermion_apply_twist_left(diag * psi, word.twist, occ)

    if kind == "fermion_spin_exchange":
        if n % 2 != 0:
            raise ValueError(f"fermion_spin_exchange requires even n_modes = 2 * n_sites, got {n}.")
        n_s = n // 2
        J = jnp.asarray(word.coeff)
        if J.shape != (n_s, n_s):
            raise ValueError(f"Expected spin-exchange matrix ({n_s}, {n_s}), got {J.shape}.")
        J_sym = 0.5 * (J + J.T)
        n_dn = occ[:, :n_s]
        n_up = occ[:, n_s:]
        sz = 0.5 * (n_up - n_dn)
        diag_zz = 0.5 * jnp.sum((sz @ J_sym) * sz, axis=-1)
        j_diag = jnp.diagonal(J_sym)
        diag_onsite = 0.25 * jnp.sum(
            j_diag[None, :] * (n_up + n_dn - 2.0 * n_up * n_dn), axis=-1
        )
        diag_tot = diag_zz + diag_onsite

        if space.is_spin_sector:
            sp = space.as_spin_sector()
            # Precompute non-zero (i != j) pairs
            pairs = []
            for i in range(n_s):
                for j in range(n_s):
                    if i == j:
                        continue
                    if not _is_traced(J_sym) and float(jnp.abs(J_sym[i, j])) == 0.0:
                        continue
                    pairs.append((i, j, _fermion_single_epq(space, j, i), _fermion_single_epq(space, n_s + i, n_s + j)))

            def mv_ex_sp(psi: Array) -> Array:
                dtype = jnp.result_type(psi, J_sym)
                psi_c = psi.astype(dtype)
                out = diag_tot.astype(dtype) * psi_c
                for i, j, e_dn_ji, e_up_ij in pairs:
                    out = out - 0.5 * J_sym[i, j].astype(dtype) * e_dn_ji(e_up_ij(psi_c))
                return _fermion_apply_twist_left(out, word.twist, occ)

            return mv_ex_sp

        # Full or fixed-K sector: exact -0.5 * sum_{i != j} J_sym[i, j] (c_{j,dn}† c_{i,dn})(c_{i,up}† c_{j,up})
        pairs_g = []
        for i in range(n_s):
            for j in range(n_s):
                if i == j:
                    continue
                if not _is_traced(J_sym) and float(jnp.abs(J_sym[i, j])) == 0.0:
                    continue
                pairs_g.append(
                    (i, j, _fermion_single_epq(space, j, i), _fermion_single_epq(space, n_s + i, n_s + j))
                )

        def mv_ex(psi: Array) -> Array:
            dtype = jnp.result_type(psi, J_sym)
            psi_c = psi.astype(dtype)
            out = diag_tot.astype(dtype) * psi_c
            for i, j, e_dn_ji, e_up_ij in pairs_g:
                out = out - 0.5 * J_sym[i, j].astype(dtype) * e_dn_ji(e_up_ij(psi_c))
            return _fermion_apply_twist_left(out, word.twist, occ)

        return mv_ex

    if kind == "fermion_2body_general":
        V = jnp.asarray(word.coeff)
        if V.shape != (n, n, n, n):
            raise ValueError(f"Expected 2-body tensor ({n}, {n}, {n}, {n}), got {V.shape}.")

        if space.is_full:
            def mv_2b_full(psi: Array) -> Array:
                dtype = jnp.result_type(psi, V)
                psi_c = psi.astype(dtype)
                V_c = V.astype(dtype)
                c_psi = [_fermion_full_apply_c(psi_c, k, n) for k in range(n)]
                # Pair annihilations c_l c_k |psi> (shape (N, N, D))
                cc = jnp.stack(
                    [
                        jnp.stack([_fermion_full_apply_c(c_psi[k], l_i, n) for l_i in range(n)], axis=0)
                        for k in range(n)
                    ],
                    axis=1,
                )  # (l, k, D)
                # Contract V_{ijkl} with cc_{lk} -> W_{ij, D} = 0.5 * sum_{k, l} V_{ijkl} c_l c_k |psi>
                W = 0.5 * jnp.einsum("ijkl,lkd->ijd", V_c, cc)
                out = jnp.zeros_like(psi_c)
                for i in range(n):
                    tmp_i = jnp.zeros_like(psi_c)
                    for j in range(n):
                        tmp_i = tmp_i + _fermion_full_apply_cd(W[i, j], j, n)
                    out = out + _fermion_full_apply_cd(tmp_i, i, n)
                return _fermion_apply_twist_left(out, word.twist, occ)

            return mv_2b_full

        if space.is_spin_sector:
            sp = space.as_spin_sector()
            n_s = sp.n_sites
            # Use c_i† c_j† c_l c_k conserving (n_dn, n_up):
            # Case A: same-spin pairs (i,k) and (j,l) -> (c_i† c_k)(c_j† c_l) - delta_{jk} c_i† c_l
            # Case B: opposite-spin swap (i,l same spin, j,k same spin, s_i != s_j) -> -(c_i† c_l)(c_j† c_k)
            def _same_spin(a: int, b: int) -> bool:
                return (a < n_s) == (b < n_s)

            if not _is_traced(V):
                V_np = np.asarray(V)
                for i in range(n):
                    for j in range(n):
                        for k in range(n):
                            for l_i in range(n):
                                if abs(V_np[i, j, k, l_i]) > 1e-12:
                                    s_in = (k < n_s) + (l_i < n_s)
                                    s_out = (i < n_s) + (j < n_s)
                                    if s_in != s_out:
                                        raise ValueError(
                                            "Spin-non-conserving fermion_2body_general term is not closed "
                                            "on SpinSectorSpace."
                                        )

            epq = {
                (a, b): _fermion_single_epq(space, a, b) for a in range(n) for b in range(n) if _same_spin(a, b)
            }

            def mv_2b_sp(psi: Array) -> Array:
                dtype = jnp.result_type(psi, V)
                psi_c = psi.astype(dtype)
                V_c = V.astype(dtype)
                out = jnp.zeros_like(psi_c)
                e_psi = {pair: apply_e(psi_c) for pair, apply_e in epq.items()}
                for i in range(n):
                    for k in range(n):
                        if _same_spin(i, k):
                            acc = jnp.zeros_like(psi_c)
                            for j in range(n):
                                for l_i in range(n):
                                    if _same_spin(j, l_i):
                                        acc = acc + 0.5 * V_c[i, j, k, l_i] * e_psi[(j, l_i)]
                            out = out + epq[(i, k)](acc)
                        else:
                            # Case B: s_i != s_k, require s_i == s_l and s_j == s_k
                            for l_i in range(n):
                                if not _same_spin(i, l_i):
                                    continue
                                acc = jnp.zeros_like(psi_c)
                                for j in range(n):
                                    if _same_spin(j, k):
                                        acc = acc - 0.5 * V_c[i, j, k, l_i] * e_psi[(j, k)]
                                out = out + epq[(i, l_i)](acc)
                # Contraction correction -0.5 * sum_{i,j,l (same spin)} V_{ijjl} E_{il} |psi>
                for i in range(n):
                    for l_i in range(n):
                        if _same_spin(i, l_i):
                            c_il = -0.5 * sum(
                                V_c[i, j, j, l_i] for j in range(n) if _same_spin(i, j)
                            )
                            out = out + c_il * e_psi[(i, l_i)]
                return _fermion_apply_twist_left(out, word.twist, occ)

            return mv_2b_sp

        # Fixed total-K sector: exact c_i† c_j† c_l c_k = (c_i† c_k)(c_j† c_l) - delta_{jk} c_i† c_l
        epq = {(p, q): _fermion_single_epq(space, p, q) for p in range(n) for q in range(n)}

        def mv_2b_k(psi: Array) -> Array:
            dtype = jnp.result_type(psi, V)
            psi_c = psi.astype(dtype)
            V_c = V.astype(dtype)
            e_psi = jnp.stack(
                [jnp.stack([epq[(j, l_i)](psi_c) for l_i in range(n)], axis=0) for j in range(n)],
                axis=0,
            )  # (j, l, D)
            # W_{ik, D} = 0.5 * sum_{j, l} V_{ijkl} E_{jl} |psi>
            W = 0.5 * jnp.einsum("ijkl,jld->ikd", V_c, e_psi)
            out = jnp.zeros_like(psi_c)
            for i in range(n):
                for k in range(n):
                    out = out + epq[(i, k)](W[i, k])
            # Subtract 0.5 * sum_{i, j, l} V_{ijjl} E_{il} |psi>
            v_contract = -0.5 * jnp.einsum("ijjl->il", V_c)
            out = out + jnp.einsum("il,ild->d", v_contract, e_psi)
            return _fermion_apply_twist_left(out, word.twist, occ)

        return mv_2b_k

    raise ValueError(f"Unsupported fermionic OperatorWord kind {kind!r}.")


def _boson_apply_twist_left(psi: Array, twist: Array | None, occ: Array) -> Array:
    if twist is None:
        return psi
    ph = jnp.exp(1j * (occ @ jnp.asarray(twist)))
    return psi * ph.astype(jnp.result_type(psi, ph))


def _compile_boson_word(word: OperatorWord, space: BosonFock) -> Callable[[Array], Array]:
    """Matrix-free compiler for every bosonic `OperatorWord.kind`."""
    kind = word.kind
    m_n = space.n_modes
    occ = space.occupations

    if kind == "constant":
        c = jnp.asarray(word.coeff)
        return lambda psi: _boson_apply_twist_left(c * psi, word.twist, occ)

    if kind in ("boson_quadrature_linear", "boson_linear"):
        f = jnp.asarray(word.coeff)
        if f.shape != (2 * m_n,):
            raise ValueError(f"Expected linear quadrature vector ({2 * m_n},), got {f.shape}.")

        f = _absorb_i(f, np.arange(2 * m_n) // m_n)
        used = np.flatnonzero(_nonzero(f))

        def mv_lin(psi: Array) -> Array:
            dtype = jnp.result_type(psi, f)
            psi_c = psi.astype(dtype)
            f_c = f.astype(dtype)
            out = jnp.zeros_like(psi_c)
            for idx in used:
                out = out + f_c[idx] * _boson_apply_Q(psi_c, int(idx), space)
            return _boson_apply_twist_left(out, word.twist, occ)

        return mv_lin

    if kind == "boson_creation":
        g = jnp.asarray(word.coeff)
        if g.shape != (m_n,):
            raise ValueError(f"Expected boson_creation vector ({m_n},), got {g.shape}.")

        def mv_cr(psi: Array) -> Array:
            dtype = jnp.result_type(psi, g)
            psi_c = psi.astype(dtype)
            g_c = g.astype(dtype)
            out = jnp.zeros_like(psi_c)
            for k in range(m_n):
                out = out + g_c[k] * space.apply_bd(psi_c, k) + jnp.conj(g_c[k]) * space.apply_b(psi_c, k)
            return _boson_apply_twist_left(out, word.twist, occ)

        return mv_cr

    if kind in ("boson_quadrature", "boson_quadratic"):
        h = jnp.asarray(word.coeff)
        if h.shape != (2 * m_n, 2 * m_n):
            raise ValueError(f"Expected boson_quadrature matrix ({2 * m_n}, {2 * m_n}), got {h.shape}.")

        is_p = np.arange(2 * m_n) // m_n
        h = _absorb_i(h, is_p[:, None] + is_p[None, :])

        def mv_quad(psi: Array) -> Array:
            dtype = jnp.result_type(psi, h)
            psi_c = psi.astype(dtype)
            h_c = h.astype(dtype)
            Q_psi = jnp.stack([_boson_apply_Q(psi_c, b, space) for b in range(2 * m_n)], axis=0)
            hQ = 0.25 * (h_c @ Q_psi)
            out = jnp.zeros_like(psi_c)
            for a in range(2 * m_n):
                out = out + _boson_apply_Q(hQ[a], a, space)
            return _boson_apply_twist_left(out, word.twist, occ)

        return mv_quad

    if kind == "boson_hopping":
        H = jnp.asarray(word.coeff)
        if H.shape != (m_n, m_n):
            raise ValueError(f"Expected boson_hopping matrix ({m_n}, {m_n}), got {H.shape}.")

        def mv_hop(psi: Array) -> Array:
            dtype = jnp.result_type(psi, H)
            psi_c = psi.astype(dtype)
            H_c = H.astype(dtype)
            b_psi = jnp.stack([space.apply_b(psi_c, j) for j in range(m_n)], axis=0)
            hb = H_c @ b_psi
            out = jnp.zeros_like(psi_c)
            for i in range(m_n):
                out = out + space.apply_bd(hb[i], i)
            return _boson_apply_twist_left(out, word.twist, occ)

        return mv_hop

    if kind == "boson_hopping_twisted_matrix":
        H = jnp.asarray(word.coeff)
        tw = jnp.asarray(word.twist)  # (M, M, M)
        cdtype = jnp.result_type(H, tw, 1j)
        H_c = H.astype(cdtype)
        hops = np.argwhere(_nonzero(word.coeff))

        def mv_hop_tw(psi: Array) -> Array:
            psi_c = psi.astype(cdtype)
            b_psi = [space.apply_b(psi_c, j) for j in range(m_n)]
            out = jnp.zeros_like(psi_c)
            for i, j in hops:
                term = space.apply_bd(b_psi[j], int(i))
                ph = jnp.exp(1j * (occ @ tw[i, j])).astype(cdtype)
                out = out + H_c[i, j] * ph * term
            return out

        return mv_hop_tw

    if kind == "boson_quartic_normal":
        W = jnp.asarray(word.coeff)
        if W.shape != (m_n, m_n):
            raise ValueError(f"Expected boson_quartic_normal matrix ({m_n}, {m_n}), got {W.shape}.")
        diag = 0.5 * (jnp.sum((occ @ W) * occ, axis=-1) - occ @ jnp.diagonal(W))
        return lambda psi: _boson_apply_twist_left(diag * psi, word.twist, occ)

    if kind == "boson_density_density":
        W = jnp.asarray(word.coeff)
        if W.shape != (m_n, m_n):
            raise ValueError(f"Expected boson_density_density matrix ({m_n}, {m_n}), got {W.shape}.")
        diag = 0.5 * jnp.sum((occ @ W) * occ, axis=-1)
        return lambda psi: _boson_apply_twist_left(diag * psi, word.twist, occ)

    if kind == "boson_quartic_diag":
        U = jnp.broadcast_to(jnp.asarray(word.coeff), (m_n,))
        diag = 0.5 * jnp.sum(U[None, :] * occ * (occ - 1.0), axis=-1)
        return lambda psi: _boson_apply_twist_left(diag * psi, word.twist, occ)

    raise ValueError(f"Unsupported bosonic OperatorWord kind {kind!r}.")


def _find_bose_fermi_axes(space: ProductSpace) -> tuple[int, int]:
    b_axes = [i for i, f in enumerate(space.factors) if isinstance(f, BosonFock)]
    f_axes = [
        i for i, f in enumerate(space.factors) if isinstance(f, (FermionFock, SpinSectorSpace))
    ]
    if len(b_axes) != 1 or len(f_axes) != 1:
        raise ValueError(
            "Expected a ProductSpace with exactly one BosonFock factor and one "
            f"FermionFock/SpinSectorSpace factor; got {space.sector}."
        )
    return b_axes[0], f_axes[0]


def _fermion_density_matrix_for_coupling(
    f_space: FermionFock, n_cols: int
) -> Array:
    """Return `(D_f, n_cols)` fermion occupations (spin-orbital or site-summed)."""
    occ = f_space.occupations
    if n_cols == f_space.n_modes:
        return occ
    if f_space.n_modes % 2 == 0 and n_cols == f_space.n_modes // 2:
        n_s = f_space.n_modes // 2
        return occ[:, :n_s] + occ[:, n_s:]
    raise ValueError(
        f"Expected {f_space.n_modes} or {f_space.n_modes // 2} fermion columns for FermionFock(n_modes={f_space.n_modes}); got {n_cols}."
    )


def _compile_bose_fermi_coupling(
    G_mat: Array,
    space: ProductSpace,
) -> Callable[[Array], Array]:
    r"""Matrix-free compiler for $\sum_{a, i} G_{ai} x_a n_i$ on `ProductSpace`."""
    b_ax, f_ax = _find_bose_fermi_axes(space)
    b_space = space.factors[b_ax]
    assert isinstance(b_space, BosonFock)
    f_space = _as_fock_space(space.factors[f_ax])
    assert isinstance(f_space, FermionFock)

    G = jnp.asarray(G_mat)
    if G.shape[0] != b_space.n_modes:
        raise ValueError(
            f"Boson-fermion coupling has {G.shape[0]} boson rows, expected {b_space.n_modes}."
        )
    n_occ = _fermion_density_matrix_for_coupling(f_space, int(G.shape[1]))  # (D_f, N_cols)
    # y[a, f_idx] = sum_i G[a, i] n_i(f_idx) -> shape (N_b, D_f)
    y_af = G @ n_occ.T
    f_dims = space.factor_dims

    # Build broadcast shape for multiplying along f_ax inside tensor shape f_dims
    f_bcast = [1] * len(f_dims)
    f_bcast[f_ax] = f_dims[f_ax]
    f_bcast_t = tuple(f_bcast)

    def matvec(psi: Array) -> Array:
        dtype = jnp.result_type(psi, G, jnp.float64)
        psi_t = psi.astype(dtype).reshape(f_dims)
        y_c = y_af.astype(dtype)
        out_t = jnp.zeros_like(psi_t)
        for a in range(b_space.n_modes):
            weighted = psi_t * y_c[a].reshape(f_bcast_t)
            # Apply x_a along boson axis b_ax
            w_moved = jnp.moveaxis(weighted, b_ax, -1)
            prefix = w_moved.shape[:-1]
            q_applied = jax.vmap(lambda v: _boson_apply_x(v, a, b_space))(
                w_moved.reshape(-1, f_dims[b_ax])
            ).reshape(*prefix, f_dims[b_ax])
            out_t = out_t + jnp.moveaxis(q_applied, -1, b_ax)
        return out_t.reshape(-1)

    return matvec


def _compile_sector_matvec(op: Any, sector: SymmetrySector) -> Callable[[Array], Array]:
    """Restrict an operator compiled on `sector.space` to `sector`, checking that it commutes."""
    inner = _compile_to_matvec(op, _as_fock_space(sector.space))
    probe = np.random.default_rng(0).normal(size=sector.dim)
    image = inner(sector.embed(jnp.asarray(probe)))
    if not _is_traced(image):
        leak = jnp.linalg.norm(image - sector.embed(sector.project(image)))
        if leak > 1e-9 * jnp.linalg.norm(image):
            raise ValueError("The operator does not commute with the symmetry that defines the sector.")
    return lambda psi: sector.project(inner(sector.embed(psi)))


def _compile_word_matvec(
    word: OperatorWord,
    space: FockSpace,
) -> Callable[[Array], Array]:
    """Dispatch any `OperatorWord` to a matrix-free `matvec` on `space`."""
    kind = word.kind

    if kind == "constant":
        c = jnp.asarray(word.coeff)
        if word.twist is None:
            return lambda psi: c * psi
        # Defer twisted constant to sector handler
        if isinstance(space, FermionFock):
            return _compile_fermion_word(word, space)
        if isinstance(space, BosonFock):
            return _compile_boson_word(word, space)
        raise ValueError(f"Twisted constant not supported on {type(space).__name__}.")

    if isinstance(space, ProductSpace):
        if kind == "factor":
            idx = int(word.aux["factor_index"])
            inner = word.aux["word"]
            sub_mv = _compile_to_matvec(inner, _as_fock_space(space.factors[idx]))
            scale = jnp.asarray(word.coeff)
            return lambda psi: scale * space.apply_factor_op(idx, sub_mv, psi)

        if isinstance(word.aux, dict) and "factor_index" in word.aux:
            idx = int(word.aux["factor_index"])
            sub_space = _as_fock_space(space.factors[idx])
            inner = OperatorWord(
                kind=word.kind,
                sector=sub_space.sector,
                coeff=word.coeff,
                sites=word.sites,
                ops=word.ops,
                twist=word.twist,
                charge_change=word.charge_change,
                aux=word.aux.get("aux", None),
            )
            sub_mv = _compile_word_matvec(inner, sub_space)
            return lambda psi: space.apply_factor_op(idx, sub_mv, psi)

        if kind == "product":
            factor_words = word.aux
            if len(factor_words) != len(space.factors):
                raise ValueError(
                    f"product_word has {len(factor_words)} factors, expected {len(space.factors)}."
                )
            sub_mvs = [
                None if fw is None else _compile_to_matvec(fw, _as_fock_space(f_sp))
                for f_sp, fw in zip(space.factors, factor_words, strict=True)
            ]
            scale = jnp.asarray(word.coeff)
            return lambda psi: scale * space.apply_factor_ops(sub_mvs, psi)

        if kind == "bose_fermi_density":
            return _compile_bose_fermi_coupling(word.coeff, space)

        # Unique sector-matched fallback on ProductSpace (mirrors vqs/composite.py)
        matches = [
            i for i, f in enumerate(space.factors) if _space_sector(f) == word.sector
        ]
        if len(matches) == 1:
            idx = matches[0]
            sub_mv = _compile_word_matvec(word, _as_fock_space(space.factors[idx]))
            return lambda psi: space.apply_factor_op(idx, sub_mv, psi)

        raise ValueError(
            f"Unsupported or ambiguous OperatorWord kind={kind!r}, sector={word.sector!r} "
            f"for ProductSpace with sectors {space.sector}."
        )

    if isinstance(space, SpinFock):
        if kind == "local_product":
            compiler = _compile_local_product if space.is_full else _compile_local_product_sector
            return compiler(word, space)
        raise ValueError(f"Unsupported OperatorWord kind {kind!r} for SpinFock.")

    if isinstance(space, FermionFock):
        return _compile_fermion_word(word, space)

    if isinstance(space, BosonFock):
        return _compile_boson_word(word, space)

    if isinstance(space, SymmetrySector):
        return _compile_sector_matvec(word, space)

    raise TypeError(f"Unsupported FockSpace type {type(space).__name__}.")


# ---------------------------------------------------------------------------
# High-level Hamiltonian compilers
# ---------------------------------------------------------------------------


def _compile_effective_hubbard(
    op: EffectiveHubbardHamiltonian,
    space: FermionFock,
) -> Callable[[Array], Array]:
    r"""Compile `EffectiveHubbardHamiltonian` (including density-dependent `peierls_omega`)."""
    n_s = op.n_sites
    if space.n_modes != 2 * n_s:
        raise ValueError(
            f"EffectiveHubbardHamiltonian has {n_s} sites (2*N={2 * n_s} spin-orbitals), "
            f"got FermionFock(n_modes={space.n_modes})."
        )
    if space.is_spin_sector:
        sp = space.as_spin_sector()
        mv_2d = sp.hubbard_holstein_matvec(
            op.t_mat,
            U=op.U,
            h_n=op.h_n,
            V_nn=op.V_nn,
            peierls_omega=op.peierls_omega,
            const_shift=op.const_shift,
        )
        shape = sp.shape
        return lambda psi: mv_2d(psi.reshape(shape)).reshape(-1)

    # Full or fixed-K FermionFock(2*N): exact diagonal + hopping (with optional Peierls phase)
    occ = space.occupations
    n_dn = occ[:, :n_s]
    n_up = occ[:, n_s:]
    n_tot = n_dn + n_up
    t_diag = jnp.real(jnp.diagonal(op.t_mat))
    h_eff = t_diag + op.h_n
    u_vec = op.U_vec
    V_sym = 0.5 * (op.V_nn + op.V_nn.T)
    diag = (
        op.const_shift
        + n_tot @ h_eff
        + jnp.sum(u_vec[None, :] * n_dn * n_up, axis=-1)
        + 0.5 * jnp.sum((n_tot @ V_sym) * n_tot, axis=-1)
    )
    t_off = op.t_mat - jnp.diag(jnp.diagonal(op.t_mat))

    if op.peierls_omega is None:
        t_block = jnp.block(
            [[t_off, jnp.zeros_like(t_off)], [jnp.zeros_like(t_off), t_off]]
        )
        hop_mv = (
            _fermion_hop_matvec_full(t_block, 2 * n_s)
            if space.is_full
            else _fermion_hop_matvec_fixed_k(t_block, space)
        )
        return lambda psi: diag * psi + hop_mv(psi)

    # With density-dependent Peierls phase: exp(i (e_i - e_j)^T omega n) c_{i,s}† c_{j,s}
    # Note n acts on the ket |src> BEFORE c_i† c_j (matching SpinSectorSpace.hubbard_holstein_matvec:169)!
    omega = jnp.asarray(op.peierls_omega)
    cdtype = jnp.result_type(op.t_mat, omega, 1j)
    t_c = t_off.astype(cdtype)
    n_tot_omega = n_tot @ omega.T  # (D, N_s): [state, r] = (omega @ n)_r
    hops = [(int(i), int(j)) for i, j in np.argwhere(_nonzero(op.t_mat)) if i != j]

    if space.is_full:
        def mv_peierls_full(psi: Array) -> Array:
            psi_c = psi.astype(cdtype)
            out = diag.astype(cdtype) * psi_c
            for spin_off in (0, n_s):
                for i, j in hops:
                    ph = jnp.exp(1j * (n_tot_omega[:, i] - n_tot_omega[:, j])).astype(cdtype)
                    term = _fermion_full_apply_cd(
                        _fermion_full_apply_c(ph * psi_c, spin_off + j, 2 * n_s),
                        spin_off + i,
                        2 * n_s,
                    )
                    out = out + t_c[i, j] * term
            return out

        return mv_peierls_full

    # Fixed total-K sector
    src, dst, sgn, i_arr, j_arr = space.hop_table
    # Keep spin-conserving hops only
    same_spin = (i_arr < n_s) == (j_arr < n_s)
    si = i_arr % n_s
    sj = j_arr % n_s
    ph_ket = jnp.exp(1j * (n_tot_omega[src, si] - n_tot_omega[src, sj])).astype(cdtype)
    amp = jnp.where(same_spin, sgn.astype(cdtype) * t_c[si, sj] * ph_ket, 0.0)

    def mv_peierls_k(psi: Array) -> Array:
        psi_c = psi.astype(cdtype)
        out = diag.astype(cdtype) * psi_c
        if src.shape[0] > 0:
            out = out.at[dst].add(amp * psi_c[src])
        return out

    return mv_peierls_k


def _compile_spin_hamiltonian(op: SpinHamiltonian, space: SpinFock) -> Callable[[Array], Array]:
    r"""Matrix-free compiler for `SpinHamiltonian`: $-\frac{1}{2}\sum_{i \neq j, ab} J_{ij}^{ab} O_i^a O_j^b - \sum_{ia} h_i^a O_i^a$."""
    n = space.n_sites
    if op.h.shape != (n, 3) or op.J.shape != (n, n, 3, 3):
        raise ValueError(
            f"SpinHamiltonian shapes J={op.J.shape}, h={op.h.shape} do not match SpinFock(n_sites={n})."
        )
    ox, oy, oz = space.local_spin_ops(pauli=op.pauli, dtype=jnp.complex128)
    Q = _known(jnp.stack([ox.real, oy.imag, oz.real]))  # O^y = i Q^y
    is_y = np.array([0, 1, 0])
    J, h = _known(op.J), _known(op.h)
    J = _absorb_i(0.5 * (J + J.transpose(1, 0, 3, 2)), is_y[:, None] + is_y[None, :])
    h = _absorb_i(h, is_y)
    H1 = _known(-jnp.einsum("ia,amn->imn", h, Q))
    # (i < j, b) with a nonzero -sum_a J_ij^ab O_i^a acting on site i after O_j^b
    active = np.triu(_nonzero(J).any(axis=2).transpose(2, 0, 1), 1).transpose(1, 2, 0)

    if not space.is_full:
        pairs = np.argwhere(active.any(axis=-1))
        H2 = -jnp.einsum("pab,amn,bkl->pmknl", J[pairs[:, 0], pairs[:, 1]], Q, Q).reshape(-1, 4, 4)
        mv_1 = _spin_sector_matvec(np.arange(n)[:, None], H1, space)
        mv_2 = _spin_sector_matvec(pairs, H2, space)
        return lambda psi: mv_1(psi) + mv_2(psi)

    bonds = [(int(i), int(j), int(b)) for i, j, b in np.argwhere(active)]
    right = sorted({(j, b) for _, j, b in bonds})
    left = {(i, j, b): _known(-jnp.einsum("a,amn->mn", J[i, j, :, b], Q)) for i, j, b in bonds}

    def matvec(psi: Array) -> Array:
        psi_t = psi.astype(jnp.result_type(psi, H1, J)).reshape(space.local_dims)
        out_t = jnp.zeros_like(psi_t)
        for i in range(n):
            out_t = out_t + _apply_local_matrix_on_axis(psi_t, H1[i], i)
        applied = {(j, b): _apply_local_matrix_on_axis(psi_t, Q[b], j) for j, b in right}
        for i, j, b in bonds:
            out_t = out_t + _apply_local_matrix_on_axis(applied[j, b], left[i, j, b], i)
        return out_t.reshape(-1)

    return matvec


def _decompose_hamiltonian(op: Any, space: FockSpace) -> OperatorSum | None:
    """Decompose high-level Hamiltonians that map directly onto an `OperatorSum`."""
    if isinstance(op, Harmonic):
        if not isinstance(space, BosonFock):
            raise TypeError(f"Harmonic requires BosonFock, got {type(space).__name__}.")
        terms = [OperatorWord(kind="boson_quadrature", sector="boson", coeff=jnp.asarray(op.h_b))]
        lin = jnp.asarray(op.linear)
        if lin.ndim == 0:
            if _is_traced(lin) or float(jnp.abs(lin)) != 0.0:
                terms.append(
                    OperatorWord(
                        kind="boson_quadrature_linear",
                        sector="boson",
                        coeff=jnp.broadcast_to(lin, (2 * space.n_modes,)),
                    )
                )
        else:
            terms.append(
                OperatorWord(kind="boson_quadrature_linear", sector="boson", coeff=lin)
            )
        return OperatorSum(tuple(terms), constant=op.constant, sector="boson")

    if isinstance(op, QuadraticFermion):
        if not isinstance(space, FermionFock):
            raise TypeError(f"QuadraticFermion requires FermionFock, got {type(space).__name__}.")
        word = OperatorWord(kind="fermion_nambu", sector="fermion", coeff=jnp.asarray(op.H_f))
        return OperatorSum((word,), constant=op.constant, sector="fermion")

    if isinstance(op, Hubbard):
        if not isinstance(space, FermionFock):
            raise TypeError(f"Hubbard requires FermionFock or SpinSectorSpace, got {type(space).__name__}.")
        return OperatorSum(
            (
                OperatorWord(kind="fermion_hopping", sector="fermion", coeff=jnp.asarray(op.hopping)),
                OperatorWord(kind="hubbard_onsite", sector="fermion", coeff=jnp.asarray(op.U)),
            ),
            constant=0.0,
            sector="fermion",
        )

    if isinstance(op, BoseHubbard):
        if not isinstance(space, BosonFock):
            raise TypeError(f"BoseHubbard requires BosonFock, got {type(space).__name__}.")
        return OperatorSum(
            (
                OperatorWord(kind="boson_hopping", sector="boson", coeff=jnp.asarray(op.t)),
                OperatorWord(kind="boson_quartic_diag", sector="boson", coeff=jnp.asarray(op.U)),
            ),
            constant=0.0,
            sector="boson",
        )

    if isinstance(op, BosePolaronRecoil):
        if not isinstance(space, BosonFock):
            raise TypeError(f"BosePolaronRecoil requires BosonFock, got {type(space).__name__}.")
        H1 = jnp.diag(jnp.asarray(op.omega)) + jnp.asarray(op.V)
        return OperatorSum(
            (
                OperatorWord(kind="boson_hopping", sector="boson", coeff=H1),
                OperatorWord(kind="boson_quartic_normal", sector="boson", coeff=jnp.asarray(op.W)),
            ),
            constant=0.0,
            sector="boson",
        )

    if isinstance(op, DensityPhonon):
        if not isinstance(space, ProductSpace):
            raise TypeError(f"DensityPhonon requires ProductSpace, got {type(space).__name__}.")
        b_ax, f_ax = _find_bose_fermi_axes(space)
        b_space = space.factors[b_ax]
        assert isinstance(b_space, BosonFock)
        n_b = b_space.n_modes
        z_b = jnp.zeros((n_b, n_b), dtype=jnp.result_type(op.K_x, op.K_p))
        h_b = jnp.block([[jnp.asarray(op.K_x), z_b], [z_b, jnp.asarray(op.K_p)]])
        terms = [
            OperatorWord(
                kind="factor",
                sector=space.sector,
                coeff=jnp.asarray(1.0),
                aux={
                    "factor_index": f_ax,
                    "word": OperatorWord(
                        kind="fermion_hopping", sector="fermion", coeff=jnp.asarray(op.hopping)
                    ),
                },
            ),
            OperatorWord(
                kind="factor",
                sector=space.sector,
                coeff=jnp.asarray(1.0),
                aux={
                    "factor_index": b_ax,
                    "word": OperatorWord(kind="boson_quadrature", sector="boson", coeff=h_b),
                },
            ),
            OperatorWord(
                kind="bose_fermi_density",
                sector="bose_fermi",
                coeff=jnp.asarray(op.B_x),
            ),
        ]
        if op.V is not None:
            terms.append(
                OperatorWord(
                    kind="factor",
                    sector=space.sector,
                    coeff=jnp.asarray(1.0),
                    aux={
                        "factor_index": f_ax,
                        "word": OperatorWord(
                            kind="fermion_density_density",
                            sector="fermion",
                            coeff=jnp.asarray(op.V),
                        ),
                    },
                )
            )
        return OperatorSum(tuple(terms), constant=op.constant)

    if isinstance(op, Schwinger1D):
        if not isinstance(space, FermionFock):
            raise TypeError(f"Schwinger1D requires FermionFock, got {type(space).__name__}.")
        return op.to_operator_sum()

    return None


def _embed_factor_dense(space: ProductSpace, idx: int, mat: Array) -> Array:
    d_before = 1
    for d in space.factor_dims[:idx]:
        d_before *= d
    d_after = 1
    for d in space.factor_dims[idx + 1 :]:
        d_after *= d
    out = mat
    if d_before > 1:
        out = jnp.kron(jnp.eye(d_before, dtype=mat.dtype), out)
    if d_after > 1:
        out = jnp.kron(out, jnp.eye(d_after, dtype=mat.dtype))
    return out


def _try_compile_word_dense(word: OperatorWord, space: FockSpace, dtype: Any) -> Array | None:
    """Fast direct dense realization for diagonal words and `ProductSpace` tensor products."""
    kind = word.kind
    dim = _space_dim(space)

    if kind == "constant":
        c = jnp.asarray(word.coeff, dtype=dtype)
        if word.twist is None:
            return c * jnp.eye(dim, dtype=dtype)
        if isinstance(space, (FermionFock, BosonFock)):
            ph = jnp.exp(1j * (space.occupations @ jnp.asarray(word.twist))).astype(dtype)
            return jnp.diag(c * ph)
        return None

    if isinstance(space, FermionFock) and kind in ("fermion_density_density", "hubbard_onsite"):
        mv = _compile_fermion_word(word, space)
        diag = mv(jnp.ones((dim,), dtype=dtype))
        return jnp.diag(diag.astype(dtype))

    if isinstance(space, BosonFock) and kind in (
        "boson_quartic_normal",
        "boson_density_density",
        "boson_quartic_diag",
    ):
        mv = _compile_boson_word(word, space)
        diag = mv(jnp.ones((dim,), dtype=dtype))
        return jnp.diag(diag.astype(dtype))

    if isinstance(space, ProductSpace):
        if kind == "factor":
            idx = int(word.aux["factor_index"])
            inner = word.aux["word"]
            sub_d = _compile_dense(inner, _as_fock_space(space.factors[idx]), dtype)
            return jnp.asarray(word.coeff, dtype=dtype) * _embed_factor_dense(space, idx, sub_d)

        if isinstance(word.aux, dict) and "factor_index" in word.aux:
            idx = int(word.aux["factor_index"])
            sub_space = _as_fock_space(space.factors[idx])
            inner = OperatorWord(
                kind=word.kind,
                sector=sub_space.sector,
                coeff=word.coeff,
                sites=word.sites,
                ops=word.ops,
                twist=word.twist,
                charge_change=word.charge_change,
                aux=word.aux.get("aux", None),
            )
            sub_d = _compile_dense(inner, sub_space, dtype)
            return _embed_factor_dense(space, idx, sub_d)

        if kind == "product":
            factor_words = word.aux
            if len(factor_words) != len(space.factors):
                raise ValueError(
                    f"product_word has {len(factor_words)} factors, expected {len(space.factors)}."
                )
            mats = [
                jnp.eye(_space_dim(f_sp), dtype=dtype)
                if fw is None
                else _compile_dense(fw, _as_fock_space(f_sp), dtype)
                for f_sp, fw in zip(space.factors, factor_words, strict=True)
            ]
            return jnp.asarray(word.coeff, dtype=dtype) * _kron_list(mats)

        if kind == "bose_fermi_density":
            b_ax, f_ax = _find_bose_fermi_axes(space)
            b_space = space.factors[b_ax]
            assert isinstance(b_space, BosonFock)
            f_space = _as_fock_space(space.factors[f_ax])
            assert isinstance(f_space, FermionFock)
            G = jnp.asarray(word.coeff, dtype=dtype)
            n_occ = _fermion_density_matrix_for_coupling(f_space, int(G.shape[1])).astype(dtype)
            y_af = G @ n_occ.T  # (N_b, D_f)
            x_ops, _ = b_space.quadrature_ops(dtype=dtype)
            out = jnp.zeros((dim, dim), dtype=dtype)
            for a in range(b_space.n_modes):
                mats = [
                    x_ops[a]
                    if k == b_ax
                    else (jnp.diag(y_af[a]) if k == f_ax else jnp.eye(_space_dim(f_sp), dtype=dtype))
                    for k, f_sp in enumerate(space.factors)
                ]
                out = out + _kron_list(mats)
            return out

        matches = [
            i for i, f in enumerate(space.factors) if _space_sector(f) == word.sector
        ]
        if len(matches) == 1:
            idx = matches[0]
            sub_d = _compile_dense(word, _as_fock_space(space.factors[idx]), dtype)
            return _embed_factor_dense(space, idx, sub_d)

    return None


def _compile_dense(op: Any, space: FockSpace, dtype: Any) -> Array:
    """Direct dense compiler exploiting diagonal words, `OperatorSum` linearity, and `ProductSpace` Kronecker structure."""
    dim = _space_dim(space)
    if isinstance(op, FockOperator) and op.dim == dim:
        return op.to_dense().astype(dtype)

    if isinstance(op, (jax.Array, np.ndarray)):
        M = jnp.asarray(op, dtype=dtype)
        if M.shape != (dim, dim):
            raise ValueError(f"Expected dense operator of shape ({dim}, {dim}), got {M.shape}.")
        return M

    if isinstance(space, SymmetrySector) and not isinstance(op, FockOperator):
        parent = _compile_dense(op, _as_fock_space(space.space), dtype)
        keep = np.flatnonzero(space.amplitudes)
        if keep.size == dim:  # the sector of a diagonal symmetry is a set of basis states
            return parent[keep[:, None], keep]
        project_columns = jax.vmap(space.project, in_axes=1, out_axes=1)
        return project_columns(project_columns(parent).conj().T).conj().T.astype(dtype)

    decomp = _decompose_hamiltonian(op, space)
    if decomp is not None:
        return _compile_dense(decomp, space, dtype)

    if isinstance(op, OperatorSum):
        out = jnp.asarray(op.constant, dtype=dtype) * jnp.eye(dim, dtype=dtype)
        for term in op.terms:
            out = out + _compile_dense(term, space, dtype)
        return out

    if isinstance(op, OperatorWord):
        fast = _try_compile_word_dense(op, space, dtype)
        if fast is not None:
            return fast.astype(dtype)
        return _materialize_dense(_compile_word_matvec(op, space), dim, dtype)

    if isinstance(op, InFrame):
        from .lift import apply_transformation

        H_inner = _compile_dense(op.hamiltonian, space, dtype)
        U_mat = jax.vmap(lambda v: apply_transformation(op.transformation, v, space, dagger=False))(
            jnp.eye(dim, dtype=dtype)
        ).T
        U_dag = jax.vmap(lambda v: apply_transformation(op.transformation, v, space, dagger=True))(
            jnp.eye(dim, dtype=dtype)
        ).T
        return (U_dag @ H_inner @ U_mat).astype(dtype)

    return _materialize_dense(_compile_to_matvec(op, space), dim, dtype)


def _compile_to_matvec(op: Any, space: FockSpace) -> Callable[[Array], Array]:
    """Recursively compile any supported operator or Hamiltonian into a matrix-free `matvec`."""
    if isinstance(op, FockOperator):
        if op.dim == _space_dim(space):
            return op.matvec
        if isinstance(space, SymmetrySector) and op.dim == _space_dim(space.space):
            return _compile_sector_matvec(op, space)
        raise ValueError(f"FockOperator dim {op.dim} != space dim {_space_dim(space)}.")

    if isinstance(op, (jax.Array, np.ndarray)):
        M = _known(op)
        d = _space_dim(space)
        if M.shape != (d, d):
            raise ValueError(f"Expected dense operator of shape ({d}, {d}), got {M.shape}.")
        if not _is_traced(M) and _cyclic_offsets(M).size > 2:
            M = jnp.asarray(op)
        return lambda psi: _apply_local_matrix_on_axis(psi, M, 0)

    if isinstance(space, SymmetrySector):
        return _compile_sector_matvec(op, space)

    if isinstance(op, OperatorWord):
        return _compile_word_matvec(op, space)

    if isinstance(op, OperatorSum):
        term_mvs = [_compile_word_matvec(t, space) for t in op.terms]
        const = jnp.asarray(op.constant)

        def mv_sum(psi: Array) -> Array:
            out = const * psi
            for mv in term_mvs:
                out = out + mv(psi)
            return out

        return mv_sum

    if isinstance(op, InFrame):
        from .lift import apply_transformation

        inner_mv = _compile_to_matvec(op.hamiltonian, space)
        U = op.transformation

        def mv_frame(psi: Array) -> Array:
            u_psi = apply_transformation(U, psi, space, dagger=False)
            hu_psi = inner_mv(u_psi)
            return apply_transformation(U, hu_psi, space, dagger=True)

        return mv_frame

    decomp = _decompose_hamiltonian(op, space)
    if decomp is not None:
        return _compile_to_matvec(decomp, space)

    if isinstance(op, SpinHamiltonian):
        if not isinstance(space, SpinFock):
            raise TypeError(f"SpinHamiltonian requires SpinFock, got {type(space).__name__}.")
        return _compile_spin_hamiltonian(op, space)

    if isinstance(op, EffectiveHubbardHamiltonian):
        if not isinstance(space, FermionFock):
            raise TypeError(
                f"EffectiveHubbardHamiltonian requires FermionFock or SpinSectorSpace, "
                f"got {type(space).__name__}."
            )
        return _compile_effective_hubbard(op, space)

    raise TypeError(f"Unsupported operator type {type(op).__name__} in compile_operator.")


def compile_operator(
    op: Any,
    space: FockSpace | SpinSectorSpace,
    *,
    mode: str = "auto",
    dense_threshold: int = 1024,
) -> FockOperator:
    r"""Compile an operator or Hamiltonian onto `space` as a `FockOperator`.

    Parameters
    ----------
    op : OperatorSum, OperatorWord, Hamiltonian, FockOperator, or Array
        Operator to compile.
    space : FockSpace or SpinSectorSpace
        Target exact Hilbert space.
    mode : {"auto", "dense", "matvec"}, optional
        - `"auto"` (default): materialize a dense `(D, D)` matrix when `space.dim <= dense_threshold`,
          and stay matrix-free otherwise.
        - `"dense"`: always materialize the `(D, D)` matrix.
        - `"matvec"`: strictly matrix-free; never allocates a `(D, D)` matrix.
    dense_threshold : int, optional
        Dimension cutoff for `"auto"` mode (default `1024`).

    Notes
    -----
    The operator is real when all its matrix elements are real by dtype. Coefficients that
    are known at compile time are also inspected: those with a vanishing imaginary part count
    as real, and quadratures and spins stay real when only even powers of $p$ and $S^y$ occur.
    Traced coefficients of words with $p$ or $S^y$ give a complex operator.

    On a symmetry sector (`SpinFock(n, n_up)`, `SymmetrySector`) an operator that leaves the
    sector raises `ValueError`. A traced operator is projected onto the sector unchecked.
    A `SymmetrySector` also accepts a `FockOperator` of its full space.
    """
    if mode not in ("auto", "dense", "matvec"):
        raise ValueError(f"Unknown compile mode {mode!r}; expected 'auto', 'dense', or 'matvec'.")
    fspace = _as_fock_space(space)
    dim = _space_dim(space)
    use_dense = (mode == "dense") or (mode == "auto" and dim <= int(dense_threshold))

    if isinstance(op, FockOperator) and op.dim == dim:
        if use_dense and op._dense is None:
            dense = op.to_dense()
            return FockOperator(space=space, matvec=lambda v: dense @ v, _dense=dense, dtype=dense.dtype)
        return op

    if isinstance(op, (jax.Array, np.ndarray)):
        M = jnp.asarray(op)
        if M.shape != (dim, dim):
            raise ValueError(f"Expected dense operator of shape ({dim}, {dim}), got {M.shape}.")
        return FockOperator(space=space, matvec=lambda v: M @ v, _dense=M, dtype=M.dtype)

    op = _drop_zero_imag(op)
    mv = _compile_to_matvec(op, fspace)
    real_ket = jax.ShapeDtypeStruct((dim,), jax.dtypes.canonicalize_dtype(jnp.float64))
    dtype = jax.eval_shape(mv, real_ket).dtype
    if use_dense:
        dense = _compile_dense(op, fspace, dtype)
        return FockOperator(space=space, matvec=lambda v: dense @ v, _dense=dense, dtype=dense.dtype)
    return FockOperator(space=space, matvec=mv, _dense=None, dtype=dtype)


def to_dense(op: Any, space: FockSpace | SpinSectorSpace) -> Array:
    r"""Compile `op` onto `space` and return its exact `(dim, dim)` dense matrix."""
    return compile_operator(op, space, mode="dense").to_dense()


__all__ = [
    "FockOperator",
    "compile_operator",
    "to_dense",
]
