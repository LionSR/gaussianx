r"""Hilbert-space descriptors for Layer-3 exact Fock-space diagonalization (`gaussianx.fock`).

All spaces follow `NOTATION.md` conventions verbatim:

- Big-endian Kronecker / C-order tensor axes (mode/site/factor 0 outermost) so a flat
  state vector of shape `(D,)` reshapes directly to `local_dims`.
- Fermions: $|n_0, \dots, n_{N-1}\rangle = (c_0^\dagger)^{n_0} \cdots (c_{N-1}^\dagger)^{n_{N-1}} |0\rangle$,
  $c_m |n\rangle = (-1)^{\sum_{k < m} n_k} \delta_{n_m, 1} |n - e_m\rangle$, with spinful
  modes ordered down-then-up $(c_{0\downarrow}, \dots, c_{N-1,\downarrow}, c_{0\uparrow}, \dots, c_{N-1,\uparrow})$.
- Bosons: $x = b + b^\dagger$, $p = i(b^\dagger - b)$, $[x_j, p_k] = 2i\delta_{jk}$.
- Spins: spin-$S$ highest-weight-first $|S, +S\rangle, \dots, |S, -S\rangle$;
  $\mathrm{SU}(d)$ / cluster basis $|0\rangle, \dots, |d - 1\rangle$.

Pure JAX + NumPy only (zero optional dependencies).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from itertools import combinations_with_replacement
import math
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..gaussian import fock_slater
from ..group import su2
from ..vqs.exact_sector import SpinSectorSpace, hopping_transitions, spin_sector_basis


@runtime_checkable
class FockSpace(Protocol):
    """Minimal protocol shared by all exact Fock-space descriptors."""

    @property
    def dim(self) -> int: ...

    @property
    def sector(self) -> Any: ...

    @property
    def local_dims(self) -> tuple[int, ...]: ...


# ---------------------------------------------------------------------------
# Internal helpers shared across fock modules
# ---------------------------------------------------------------------------


def _as_fock_space(space: FockSpace | SpinSectorSpace) -> FockSpace:
    """Wrap a bare `SpinSectorSpace` in `FermionFock`, or return `space` unchanged."""
    if isinstance(space, SpinSectorSpace):
        return FermionFock.from_spin_sector(space)
    return space


def _space_dim(space: FockSpace | SpinSectorSpace) -> int:
    return int(space.dim)


def _space_sector(space: FockSpace | SpinSectorSpace) -> Any:
    if isinstance(space, SpinSectorSpace):
        return "fermion"
    return space.sector


def _space_local_dims(space: FockSpace | SpinSectorSpace) -> tuple[int, ...]:
    if isinstance(space, SpinSectorSpace):
        return space.shape
    return space.local_dims


def _cyclic_offsets(mat: np.ndarray) -> np.ndarray:
    """Offsets `(column - row) % d` of the cyclic diagonals of `mat` that are not zero."""
    rows, cols = np.nonzero(mat)
    return np.unique((cols - rows) % len(mat))


def _apply_local_matrix_on_axis(
    psi_tensor: Array,
    mat: Array | np.ndarray,
    axis: int,
) -> Array:
    r"""Apply local `(d, d)` matrix `mat` along `axis` of tensor `psi_tensor` in $O(d D)$.

    A NumPy matrix with at most two nonzero cyclic diagonals, such as a spin component or a
    ladder operator, costs only $O(D)$.
    """
    x = jnp.moveaxis(psi_tensor, axis, -1)
    if isinstance(mat, np.ndarray):
        offsets = _cyclic_offsets(mat)
        if offsets.size <= 2:
            row = np.arange(len(mat))
            y = jnp.zeros(x.shape, jnp.result_type(x, mat))
            for col in (row + offsets[:, None]) % len(mat):
                y = y + jnp.asarray(mat[row, col]) * x[..., col]
            return jnp.moveaxis(y, -1, axis)
    y = jnp.einsum("ij,...j->...i", mat, x)
    return jnp.moveaxis(y, -1, axis)


def _apply_matvec_on_axis(
    psi_tensor: Array,
    matvec: Callable[[Array], Array],
    axis: int,
) -> Array:
    r"""Apply a 1D `matvec` of size `psi_tensor.shape[axis]` along `axis` via `vmap`."""
    x = jnp.moveaxis(psi_tensor, axis, -1)
    orig_prefix = x.shape[:-1]
    d_ax = x.shape[-1]
    flat = x.reshape(-1, d_ax)
    y = jax.vmap(matvec)(flat).reshape(*orig_prefix, d_ax)
    return jnp.moveaxis(y, -1, axis)


def _kron_list(factors: Sequence[Array]) -> Array:
    """Big-endian Kronecker product of a non-empty sequence of vectors or matrices."""
    out = factors[0]
    for factor in factors[1:]:
        out = jnp.kron(out, factor)
    return out


def _embed(psi: Array, states: np.ndarray, dim: int) -> Array:
    """Return vectors `psi` of shape `(..., len(states))` in a space of `dim` states that contains `states`."""
    return jnp.zeros((*psi.shape[:-1], dim), dtype=psi.dtype).at[..., states].add(psi)


@lru_cache(maxsize=32)
def _fermion_full_occupations_np(n_modes: int) -> np.ndarray:
    """Return `(2**N, N)` MSB occupation matrix as float64 NumPy array."""
    dim = 1 << n_modes
    states = np.arange(dim, dtype=np.int64)
    shifts = np.arange(n_modes - 1, -1, -1, dtype=np.int64)
    return ((states[:, None] >> shifts[None, :]) & 1).astype(np.float64)


@lru_cache(maxsize=32)
def _prefix_parity(n_before: int) -> np.ndarray:
    r"""Return $(-1)^{\mathrm{popcount}(a)}$ for $a = 0, \dots, 2^{n_{\mathrm{before}}} - 1$ as NumPy array."""
    return 1.0 - 2.0 * (np.bitwise_count(np.arange(1 << n_before)) & 1)


@lru_cache(maxsize=32)
def _fermion_fixed_k_tables(
    n_modes: int, n_particles: int
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute pure-NumPy masks, occupations, and JW hopping table for fixed-K spinless sector."""
    masks_np, occ_np, idx_map = spin_sector_basis(n_modes, n_particles)
    with jax.ensure_compile_time_eval():
        hop = hopping_transitions(n_modes, masks_np, idx_map)
        hop_np = tuple(np.asarray(x) for x in hop)
    return masks_np, occ_np, hop_np  # type: ignore[return-value]


@lru_cache(maxsize=32)
def _boson_per_mode_occupations_np(n_modes: int, cutoff: int) -> np.ndarray:
    """Return `(cutoff**n_modes, n_modes)` float64 NumPy occupation matrix."""
    dim = cutoff**n_modes
    idx = np.arange(dim, dtype=np.int64)
    coords = np.unravel_index(idx, (cutoff,) * n_modes)
    return np.stack(coords, axis=-1).astype(np.float64)


@lru_cache(maxsize=32)
def _boson_total_cutoff_tables(
    n_modes: int, cutoff: int
) -> tuple[
    tuple[tuple[int, ...], ...],
    np.ndarray,
    tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...],
]:
    r"""Build graded-lexicographic total-excitation boson basis ($\sum_m n_m \le \text{cutoff}$).

    With `cutoff == 2` the order is `[(), (0,), ..., (M-1,), (0, 0), (0, 1), ..., (M-1, M-1)]`.
    """
    basis_tuples: list[tuple[int, ...]] = []
    occ_rows: list[tuple[int, ...]] = []
    occ_to_idx: dict[tuple[int, ...], int] = {}

    for n_tot in range(cutoff + 1):
        for comb in combinations_with_replacement(range(n_modes), n_tot):
            occ = [0] * n_modes
            for m in comb:
                occ[m] += 1
            occ_t = tuple(occ)
            occ_to_idx[occ_t] = len(basis_tuples)
            basis_tuples.append(comb)
            occ_rows.append(occ_t)

    occ_arr = np.asarray(occ_rows, dtype=np.float64)
    raise_tables: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for m in range(n_modes):
        src_l, dst_l, val_l = [], [], []
        for idx, occ_t in enumerate(occ_rows):
            if sum(occ_t) < cutoff:
                nxt = list(occ_t)
                nxt[m] += 1
                src_l.append(idx)
                dst_l.append(occ_to_idx[tuple(nxt)])
                val_l.append(math.sqrt(occ_t[m] + 1.0))
        raise_tables.append(
            (
                np.asarray(src_l, dtype=np.int32),
                np.asarray(dst_l, dtype=np.int32),
                np.asarray(val_l, dtype=np.float64),
            )
        )
    return tuple(basis_tuples), occ_arr, tuple(raise_tables)


@lru_cache(maxsize=32)
def _spin_sector_tables(
    n_sites: int, n_up: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    r"""Basis and two-table ranking of the spin-1/2 sector with `n_up` up spins.

    Returns `(states, offset, rank_lo, n_lo)`. `states` lists the full-space indices
    (bit 0 is $|\uparrow\rangle$, site 0 is the highest bit) in ascending order. The
    position of a sector state $s$ is `offset[s >> n_lo] + rank_lo[s & (2**n_lo - 1)]`,
    so no table of length $2^N$ is needed.
    """
    n_lo = n_sites // 2
    lo, hi = np.arange(1 << n_lo), np.arange(1 << (n_sites - n_lo))
    down_lo = np.bitwise_count(lo).astype(np.int64)
    count = np.bincount(down_lo, minlength=n_lo + 1)
    start = np.cumsum(count) - count
    by_count = np.argsort(down_lo, kind="stable")
    rank_lo = np.empty_like(lo)
    rank_lo[by_count] = lo - start[down_lo[by_count]]
    need = n_sites - n_up - np.bitwise_count(hi).astype(np.int64)  # down spins left for the low bits
    fits = (need >= 0) & (need <= n_lo)
    size = np.where(fits, count[np.clip(need, 0, n_lo)], 0)
    offset = np.cumsum(size) - size
    hi_of = np.repeat(hi, size)
    within = np.arange(hi_of.size) - offset[hi_of]
    states = (hi_of << n_lo) | by_count[start[need[hi_of]] + within]
    itype = np.int32 if n_sites < 32 else np.int64
    return states.astype(itype), offset.astype(itype), rank_lo.astype(itype), n_lo


# ---------------------------------------------------------------------------
# FermionFock
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FermionFock:
    r"""Exact fermionic Fock space (full $2^N$, fixed total $K$, or spinful $(n_\downarrow, n_\uparrow)$).

    Parameters
    ----------
    n_modes : int
        Total number of fermionic spin-orbitals $N$ (following `NOTATION.md`).
        For spinful models with $L$ sites, `n_modes = 2 * L` in down-then-up order
        $(c_{0\downarrow}, \dots, c_{L-1,\downarrow}, c_{0\uparrow}, \dots, c_{L-1,\uparrow})$.
    n_particles : int, tuple[int, int], or None, optional
        - `None`: full $2^N$ Fock space in big-endian MSB bit order.
        - `int` $K$: fixed total particle-number sector of dimension $\binom{N}{K}$.
        - `tuple[int, int]` $(n_\downarrow, n_\uparrow)$: fixed spinful sector directly
          wrapping `vqs.exact_sector.SpinSectorSpace.create(n_modes // 2, n_dn, n_up)`.
    spinful : bool, optional
        Marks the space as spinful (automatically `True` when `n_particles` is a tuple).
    """

    n_modes: int
    n_particles: int | tuple[int, int] | None = None
    spinful: bool = field(default=False, kw_only=True)
    _spin_sector: SpinSectorSpace | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        n_m = int(self.n_modes)
        if n_m < 0:
            raise ValueError(f"n_modes must be non-negative, got {self.n_modes}.")
        object.__setattr__(self, "n_modes", n_m)

        np_arg = self.n_particles
        if isinstance(np_arg, tuple):
            if len(np_arg) != 2:
                raise ValueError(
                    f"Spinful n_particles must be a 2-tuple (n_dn, n_up), got {np_arg!r}."
                )
            if n_m % 2 != 0:
                raise ValueError(
                    f"Spinful sector requires even n_modes = 2 * n_sites, got n_modes={n_m}."
                )
            n_dn, n_up = int(np_arg[0]), int(np_arg[1])
            n_sites = n_m // 2
            if not (0 <= n_dn <= n_sites and 0 <= n_up <= n_sites):
                raise ValueError(
                    f"Spinful particle counts ({n_dn}, {n_up}) out of range for {n_sites} sites."
                )
            object.__setattr__(self, "n_particles", (n_dn, n_up))
            object.__setattr__(self, "spinful", True)
            object.__setattr__(
                self, "_spin_sector", SpinSectorSpace.create(n_sites, n_dn, n_up)
            )
        elif np_arg is not None:
            k = int(np_arg)
            if not (0 <= k <= n_m):
                raise ValueError(
                    f"n_particles={k} out of range [0, {n_m}]."
                )
            object.__setattr__(self, "n_particles", k)
            if self.spinful and n_m % 2 != 0:
                raise ValueError(
                    f"spinful=True requires even n_modes = 2 * n_sites, got n_modes={n_m}."
                )
        else:
            if self.spinful and n_m % 2 != 0:
                raise ValueError(
                    f"spinful=True requires even n_modes = 2 * n_sites, got n_modes={n_m}."
                )

    @classmethod
    def from_spin_sector(cls, space: SpinSectorSpace) -> FermionFock:
        """Wrap an existing `SpinSectorSpace` without recomputing its transition tables."""
        obj = object.__new__(cls)
        object.__setattr__(obj, "n_modes", 2 * int(space.n_sites))
        object.__setattr__(obj, "n_particles", (int(space.n_dn), int(space.n_up)))
        object.__setattr__(obj, "spinful", True)
        object.__setattr__(obj, "_spin_sector", space)
        return obj

    def as_spin_sector(self) -> SpinSectorSpace:
        """Return the underlying `SpinSectorSpace` for a fixed `(n_dn, n_up)` sector."""
        if self._spin_sector is None:
            raise ValueError(
                "as_spin_sector() requires a spinful (n_dn, n_up) FermionFock sector."
            )
        return self._spin_sector

    @property
    def sector(self) -> str:
        return "fermion"

    @property
    def is_full(self) -> bool:
        return self.n_particles is None

    @property
    def is_spin_sector(self) -> bool:
        return self._spin_sector is not None

    @property
    def n_sites(self) -> int:
        """Number of physical sites (`n_modes // 2` if `spinful`, else `n_modes`)."""
        return self.n_modes // 2 if self.spinful else self.n_modes

    @property
    def dim(self) -> int:
        if self.n_particles is None:
            return 1 << self.n_modes
        if self._spin_sector is not None:
            return self._spin_sector.dim
        return math.comb(self.n_modes, int(self.n_particles))

    @property
    def local_dims(self) -> tuple[int, ...]:
        if self.n_particles is None:
            return (2,) * self.n_modes
        if self._spin_sector is not None:
            return self._spin_sector.shape
        return (self.dim,)

    @property
    def occupations(self) -> Array:
        """Return `(dim, n_modes)` float64 occupation matrix in canonical basis order."""
        if self.n_particles is None:
            return jnp.asarray(_fermion_full_occupations_np(self.n_modes), dtype=jnp.float64)
        if self._spin_sector is not None:
            sp = self._spin_sector
            d_dn, d_up = sp.shape
            n_s = sp.n_sites
            od = jnp.broadcast_to(sp.occ_dn[:, None, :], (d_dn, d_up, n_s))
            ou = jnp.broadcast_to(sp.occ_up[None, :, :], (d_dn, d_up, n_s))
            return jnp.concatenate((od, ou), axis=-1).reshape(self.dim, self.n_modes)
        _, occ_np, _ = _fermion_fixed_k_tables(self.n_modes, int(self.n_particles))
        return jnp.asarray(occ_np, dtype=jnp.float64)

    @property
    def hop_table(self) -> tuple[Array, Array, Array, Array, Array]:
        r"""Sparse JW hopping table `(src, dst, sgn, i, j)` for fixed total-$K$ sectors ($i \neq j$)."""
        if not isinstance(self.n_particles, int):
            raise ValueError(
                "hop_table is defined for fixed total-K sectors; "
                "for spin sectors use as_spin_sector().hop_dn / hop_up."
            )
        _, _, hop_np = _fermion_fixed_k_tables(self.n_modes, self.n_particles)
        return tuple(jnp.asarray(x) for x in hop_np)  # type: ignore[return-value]

    def vacuum(self, *, dtype=jnp.complex128) -> Array:
        r"""Return the Fock vacuum $|0\rangle$ (requires $K = 0$ or full space)."""
        if self.n_particles is None or self.n_particles == 0 or self.n_particles == (0, 0):
            return jnp.zeros((self.dim,), dtype=dtype).at[0].set(1.0)
        raise ValueError(
            f"Fock vacuum is not contained in particle sector n_particles={self.n_particles!r}."
        )

    @cached_property
    def states(self) -> np.ndarray:
        """Indices of the basis states in the full space `FermionFock(n_modes)`, of shape `(dim,)`.

        With more than 63 modes they are Python integers.
        """
        if self.is_full:
            return np.arange(self.dim)
        dtype = np.int64 if self.n_modes < 64 else object
        powers = np.array([1 << m for m in reversed(range(self.n_modes))], dtype=dtype)
        if isinstance(self.n_particles, int):
            return powers[fock_slater.sector_indices(self.n_modes, self.n_particles)].sum(axis=1)
        n, (n_dn, n_up) = self.n_sites, self.n_particles
        down = powers[fock_slater.sector_indices(n, n_dn)].sum(axis=1)
        up = powers[n + fock_slater.sector_indices(n, n_up)].sum(axis=1)
        return np.add.outer(down, up).ravel()

    def to_full(self, psi: Array) -> Array:
        r"""Return `psi` of shape `(..., dim)` as vectors of the full space `FermionFock(n_modes)`."""
        return psi if self.is_full else _embed(psi, self.states, 1 << self.n_modes)

    def apply_c(self, psi: Array, m: int) -> Array:
        r"""Return $c_m|\psi\rangle$ in $O(D)$ for `psi` of shape `(..., dim)` in the full space."""
        return self._apply_ladder(psi, m, creates=False)

    def apply_cd(self, psi: Array, m: int) -> Array:
        r"""Return $c_m^\dagger|\psi\rangle$ in $O(D)$ for `psi` of shape `(..., dim)` in the full space."""
        return self._apply_ladder(psi, m, creates=True)

    def _apply_ladder(self, psi: Array, m: int, *, creates: bool) -> Array:
        if not self.is_full:
            raise ValueError("c_m changes the particle number: it acts in the full space, see to_full().")
        x = psi.reshape(*psi.shape[:-1], 1 << m, 2, 1 << (self.n_modes - 1 - m))
        moved = jnp.asarray(_prefix_parity(m), dtype=psi.dtype)[:, None] * x[..., 0 if creates else 1, :]
        zero = jnp.zeros_like(moved)
        return jnp.stack((zero, moved) if creates else (moved, zero), axis=-2).reshape(psi.shape)

    def fermion_ops(
        self,
        *,
        bit_order: str = "msb",
        dtype=jnp.complex128,
    ) -> tuple[list[Array], list[Array]]:
        r"""Return dense annihilation and creation operator lists `(c_list, cd_list)`.

        Parameters
        ----------
        bit_order : {"msb", "lsb"}, optional
            - `"msb"` (default, canonical per `NOTATION.md`): mode $m$ occupies bit
              $N - 1 - m$ so flat vectors reshape directly to `(2,)*N` with mode 0 outermost.
            - `"lsb"`: mode $m$ occupies bit $m$ (`1 << m`), with the identical JW phase
              $(-1)^{\sum_{k < m} n_k}$ (the order of bit masks).
        dtype : jnp.dtype, optional
            Matrix dtype (default `jnp.complex128`).
        """
        if self.n_particles is not None:
            raise ValueError(
                "fermion_ops() requires the full 2^N Fock space (n_particles=None) "
                "because c_m changes particle number."
            )
        if bit_order not in ("msb", "lsb"):
            raise ValueError(f"Unknown bit_order {bit_order!r}; expected 'msb' or 'lsb'.")
        n = self.n_modes
        dim = 1 << n
        c_list: list[Array] = []
        cd_list: list[Array] = []
        states = np.arange(dim, dtype=np.int64)
        for m in range(n):
            if bit_order == "msb":
                bit_pos = n - 1 - m
                bit = 1 << bit_pos
                # Modes k < m correspond to bits strictly higher than bit_pos.
                occ_before = states >> (bit_pos + 1)
            else:
                bit = 1 << m
                occ_before = states & (bit - 1)
            has_bit = (states & bit) != 0
            src = states[has_bit]
            dst = src ^ bit
            mat = np.zeros((dim, dim), dtype=np.complex128)
            mat[dst, src] = 1.0 - 2.0 * (np.bitwise_count(occ_before[has_bit]) & 1)
            c_m = jnp.asarray(mat, dtype=dtype)
            c_list.append(c_m)
            cd_list.append(c_m.conj().T)
        return c_list, cd_list

    def number_ops(self, *, dtype=jnp.float64) -> list[Array]:
        r"""Return dense number operator matrices `[n_0, ..., n_{N-1}]` on this space."""
        occ = self.occupations.astype(dtype)
        return [jnp.diag(occ[:, m]) for m in range(self.n_modes)]

    def majorana_ops(
        self,
        *,
        bit_order: str = "msb",
        dtype=jnp.complex128,
    ) -> tuple[list[Array], list[Array]]:
        r"""Return Majorana operator lists `(a1_list, a2_list)` with $a_1 = c + c^\dagger$, $a_2 = i(c^\dagger - c)$."""
        c_list, cd_list = self.fermion_ops(bit_order=bit_order, dtype=dtype)
        a1 = [c + cd for c, cd in zip(c_list, cd_list, strict=True)]
        a2 = [1j * (cd - c) for c, cd in zip(c_list, cd_list, strict=True)]
        return a1, a2

    def spin_ops(
        self,
        *,
        bit_order: str = "msb",
        dtype=jnp.complex128,
    ) -> tuple[list[Array], list[Array], list[Array]]:
        r"""Return site spin operators `(Sx_list, Sy_list, Sz_list)` in down-then-up ordering.

        Defines $\mathbf{S}_i = \frac{1}{2} \sum_{\alpha,\beta \in \{\uparrow, \downarrow\}} c_{i\alpha}^\dagger \boldsymbol{\sigma}_{\alpha\beta} c_{i\beta}$
        so $S_i^z = \frac{1}{2}(n_{i\uparrow} - n_{i\downarrow})$, $S_i^+ = c_{i\uparrow}^\dagger c_{i\downarrow}$,
        $S_i^- = c_{i\downarrow}^\dagger c_{i\uparrow}$.
        """
        if self.n_modes % 2 != 0:
            raise ValueError(
                f"spin_ops() requires even n_modes = 2 * n_sites, got n_modes={self.n_modes}."
            )
        if self._spin_sector is not None:
            raise ValueError(
                "spin_ops() (S^x, S^y) changes (n_dn, n_up) and is not closed on a fixed spin sector; "
                "use full FermionFock(2*N) or fixed total-K FermionFock(2*N, K)."
            )
        n_s = self.n_modes // 2
        if self.n_particles is None:
            c, cd = self.fermion_ops(bit_order=bit_order, dtype=dtype)
            sx_l, sy_l, sz_l = [], [], []
            for i in range(n_s):
                sp = cd[n_s + i] @ c[i]
                sm = cd[i] @ c[n_s + i]
                sx_l.append(0.5 * (sp + sm))
                sy_l.append(-0.5j * (sp - sm))
                sz_l.append(0.5 * (cd[n_s + i] @ c[n_s + i] - cd[i] @ c[i]))
            return sx_l, sy_l, sz_l

        # Fixed total-K sector: build sparse c_{i,up}^\dagger c_{i,dn} via hop_table.
        dim = self.dim
        occ = self.occupations
        src, dst, sgn, i_arr, j_arr = self.hop_table
        src_np = np.asarray(src)
        dst_np = np.asarray(dst)
        sgn_np = np.asarray(sgn)
        i_np = np.asarray(i_arr)
        j_np = np.asarray(j_arr)
        sx_l, sy_l, sz_l = [], [], []
        for site in range(n_s):
            sp = np.zeros((dim, dim), dtype=np.complex128)
            m_up = (i_np == (n_s + site)) & (j_np == site)
            sp[dst_np[m_up], src_np[m_up]] = sgn_np[m_up]
            sp_j = jnp.asarray(sp, dtype=dtype)
            sm_j = sp_j.conj().T
            sx_l.append(0.5 * (sp_j + sm_j))
            sy_l.append(-0.5j * (sp_j - sm_j))
            sz_l.append(jnp.diag((0.5 * (occ[:, n_s + site] - occ[:, site])).astype(dtype)))
        return sx_l, sy_l, sz_l


# ---------------------------------------------------------------------------
# BosonFock
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BosonFock:
    r"""Exact truncated bosonic Fock space (per-mode cutoff or total-excitation cutoff).

    Parameters
    ----------
    n_modes : int
        Number of bosonic modes $M$.
    cutoff : int
        - If `total_cutoff=False` (default): per-mode Fock dimension $d$ ($n_m \in \{0, \dots, d - 1\}$),
          so total dimension is $D = d^M$ and `local_dims = (d,) * M`.
        - If `total_cutoff=True`: maximum total occupation $\sum_m n_m \le \text{cutoff}$ in
          graded-lexicographic order ($N_{\mathrm{tot}} = 0, 1, \dots, \text{cutoff}$),
          so $D = \binom{M + \text{cutoff}}{\text{cutoff}}$.
    total_cutoff : bool, optional
        Select total-excitation truncation instead of per-mode tensor-product truncation.
    """

    n_modes: int
    cutoff: int
    total_cutoff: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        n_m = int(self.n_modes)
        cut = int(self.cutoff)
        if n_m < 1:
            raise ValueError(f"n_modes must be >= 1, got {self.n_modes}.")
        if self.total_cutoff:
            if cut < 0:
                raise ValueError(f"total_cutoff cutoff must be >= 0, got {self.cutoff}.")
        else:
            if cut < 1:
                raise ValueError(f"Per-mode cutoff must be >= 1, got {self.cutoff}.")
        object.__setattr__(self, "n_modes", n_m)
        object.__setattr__(self, "cutoff", cut)

    @property
    def sector(self) -> str:
        return "boson"

    @property
    def dim(self) -> int:
        if self.total_cutoff:
            return math.comb(self.n_modes + self.cutoff, self.cutoff)
        return self.cutoff**self.n_modes

    @property
    def local_dims(self) -> tuple[int, ...]:
        if self.total_cutoff:
            return (self.dim,)
        return (self.cutoff,) * self.n_modes

    @cached_property
    def basis_tuples(self) -> tuple[tuple[int, ...], ...]:
        """For `total_cutoff=True`, return sorted mode-excitation multisets `((), (0,), ...)`."""
        if not self.total_cutoff:
            raise ValueError("basis_tuples is defined for total_cutoff=True BosonFock spaces.")
        tuples, _, _ = _boson_total_cutoff_tables(self.n_modes, self.cutoff)
        return tuples

    @property
    def raise_tables(self) -> tuple[tuple[Array, Array, Array], ...]:
        r"""For `total_cutoff=True`, per-mode sparse raise tables `(src, dst, sqrt_val)` for $b_m^\dagger$."""
        if not self.total_cutoff:
            raise ValueError("raise_tables is defined for total_cutoff=True BosonFock spaces.")
        _, _, tables = _boson_total_cutoff_tables(self.n_modes, self.cutoff)
        return tuple(
            (
                jnp.asarray(src, dtype=jnp.int32),
                jnp.asarray(dst, dtype=jnp.int32),
                jnp.asarray(val, dtype=jnp.float64),
            )
            for src, dst, val in tables
        )

    @property
    def occupations(self) -> Array:
        """Return `(dim, n_modes)` float64 occupation matrix in canonical basis order."""
        if self.total_cutoff:
            _, occ_arr, _ = _boson_total_cutoff_tables(self.n_modes, self.cutoff)
            return jnp.asarray(occ_arr, dtype=jnp.float64)
        return jnp.asarray(_boson_per_mode_occupations_np(self.n_modes, self.cutoff), dtype=jnp.float64)

    @property
    def total_occupation(self) -> np.ndarray:
        r"""Integer $\sum_m n_m$ of every basis state, of shape `(dim,)`."""
        if self.total_cutoff:
            occ = _boson_total_cutoff_tables(self.n_modes, self.cutoff)[1]
        else:
            occ = _boson_per_mode_occupations_np(self.n_modes, self.cutoff)
        return occ.sum(axis=1).astype(int)

    def vacuum(self, *, dtype=jnp.complex128) -> Array:
        r"""Return the bosonic vacuum $|0, \dots, 0\rangle$ of shape `(dim,)`."""
        return jnp.zeros((self.dim,), dtype=dtype).at[0].set(1.0)

    def single_mode_ops(self, *, dtype=jnp.complex128) -> tuple[Array, Array, Array, Array]:
        r"""Return 1-mode `(b, b^\dagger, x, p)` matrices of shape `(cutoff, cutoff)` (per-mode spaces)."""
        if self.total_cutoff:
            raise ValueError("single_mode_ops() applies to per-mode (total_cutoff=False) BosonFock.")
        d = self.cutoff
        sub = jnp.sqrt(jnp.arange(1, d, dtype=float))
        b = jnp.diag(sub, k=1).astype(dtype)
        bd = b.conj().T
        x = b + bd
        p = 1j * (bd - b)
        return b, bd, x, p

    def apply_b(self, psi: Array, m: int = 0) -> Array:
        r"""Return $b_m|\psi\rangle$ in $O(D)$ for `psi` of shape `(..., dim)`."""
        return self._apply_ladder(psi, m, raising=False)

    def apply_bd(self, psi: Array, m: int = 0) -> Array:
        r"""Return $b_m^\dagger|\psi\rangle$ in $O(D)$ for `psi` of shape `(..., dim)`."""
        return self._apply_ladder(psi, m, raising=True)

    def _apply_ladder(self, psi: Array, m: int, *, raising: bool) -> Array:
        if self.total_cutoff:
            low, high, val = _boson_total_cutoff_tables(self.n_modes, self.cutoff)[2][m]
            src, dst = (low, high) if raising else (high, low)
            return jnp.zeros_like(psi).at[..., dst].add(jnp.asarray(val, dtype=psi.dtype) * psi[..., src])
        d = self.cutoff
        x = psi.reshape(*psi.shape[:-1], d**m, d, d ** (self.n_modes - 1 - m))
        sq = jnp.sqrt(jnp.arange(1, d, dtype=float)).astype(psi.dtype)[:, None]
        z = jnp.zeros_like(x[..., :1, :])
        parts = (z, x[..., :-1, :] * sq) if raising else (x[..., 1:, :] * sq, z)
        return jnp.concatenate(parts, axis=-2).reshape(psi.shape)

    def boson_ops(self, *, dtype=jnp.complex128) -> tuple[list[Array], list[Array]]:
        r"""Return dense annihilation and creation matrices `(b_list, bd_list)` of shape `(dim, dim)`."""
        b_list: list[Array] = []
        bd_list: list[Array] = []
        if self.total_cutoff:
            dim = self.dim
            for src, dst, val in self.raise_tables:
                bd = jnp.zeros((dim, dim), dtype=dtype).at[dst, src].add(val.astype(dtype))
                bd_list.append(bd)
                b_list.append(bd.conj().T)
            return b_list, bd_list

        b1, bd1, _, _ = self.single_mode_ops(dtype=dtype)
        eye = jnp.eye(self.cutoff, dtype=dtype)
        for m in range(self.n_modes):
            factors_b = [b1 if k == m else eye for k in range(self.n_modes)]
            bm = _kron_list(factors_b)
            b_list.append(bm)
            bd_list.append(bm.conj().T)
        return b_list, bd_list

    def quadrature_ops(self, *, dtype=jnp.complex128) -> tuple[list[Array], list[Array]]:
        r"""Return dense quadrature matrices `(x_list, p_list)` with $x = b + b^\dagger$, $p = i(b^\dagger - b)$."""
        b_list, bd_list = self.boson_ops(dtype=dtype)
        x_list = [b + bd for b, bd in zip(b_list, bd_list, strict=True)]
        p_list = [1j * (bd - b) for b, bd in zip(b_list, bd_list, strict=True)]
        return x_list, p_list

    def parity_op(
        self,
        subset: Sequence[int] | None = None,
        *,
        dtype=jnp.float64,
    ) -> Array:
        r"""Return dense parity matrix $P_S = \mathrm{diag}((-1)^{\sum_{m \in S} n_m})$."""
        occ = self.occupations
        if subset is None:
            n_sum = jnp.sum(occ, axis=-1)
        else:
            idx = jnp.asarray(tuple(int(s) for s in subset), dtype=jnp.int32)
            n_sum = jnp.sum(occ[:, idx], axis=-1) if idx.size > 0 else jnp.zeros((self.dim,))
        diag = jnp.where((jnp.rint(n_sum).astype(jnp.int32) % 2) == 1, -1.0, 1.0)
        return jnp.diag(diag.astype(dtype))


# ---------------------------------------------------------------------------
# SpinFock
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SpinFock:
    r"""Exact tensor-product spin-$S$, $\mathrm{SU}(d)$, or cluster Hilbert space.

    Parameters
    ----------
    n_sites : int
        Number of sites or clusters $N$.
    n_up : int or None, optional
        - `None` (default): full tensor-product space.
        - `int` $k$ (spin-1/2 only): sector with $k$ up spins, $S^z = k - N/2$, of dimension
          $\binom{N}{k}$. Its basis states are those of the full space in the same order;
          `states` gives their full-space indices.
    spin : float, optional
        Spin quantum number $S \in \{\frac{1}{2}, 1, \frac{3}{2}, \dots\}$ (default `0.5`).
        Ignored when `local_dim` is given explicitly for non-spin $\mathrm{SU}(d)$ / cluster systems.
    local_dim : int or None, optional
        Explicit local Hilbert-space dimension $d$ (defaults to $2S + 1$).
    sector : str, optional
        Sector tag (`"spin"`, `"sun"`, or `"cluster"`; default `"spin"`).
    charges : Array or None, optional
        Optional fixed diagonal Cartan charge eigenvalues of shape `(n_sites, k_c, local_dim)`
        (e.g., for `ClusterState` pair clusters).
    """

    n_sites: int
    n_up: int | None = None
    spin: float = field(default=0.5, kw_only=True)
    local_dim: int | None = field(default=None, kw_only=True)
    sector: str = field(default="spin", kw_only=True)
    charges: Array | None = field(default=None, kw_only=True)

    def __post_init__(self):
        n = int(self.n_sites)
        if n < 1:
            raise ValueError(f"n_sites must be >= 1, got {self.n_sites}.")
        object.__setattr__(self, "n_sites", n)
        if self.local_dim is None:
            d = int(round(2.0 * float(self.spin) + 1.0))
            if d < 2 or abs(2.0 * float(self.spin) - (d - 1)) > 1e-9:
                raise ValueError(f"spin must be a half-integer >= 1/2, got {self.spin}.")
            object.__setattr__(self, "local_dim", d)
            object.__setattr__(self, "spin", 0.5 * (d - 1))
        else:
            d = int(self.local_dim)
            if d < 2:
                raise ValueError(f"local_dim must be >= 2, got {self.local_dim}.")
            object.__setattr__(self, "local_dim", d)
            object.__setattr__(self, "spin", 0.5 * (d - 1))
        if self.n_up is not None:
            k = int(self.n_up)
            if self.local_dim != 2:
                raise ValueError("n_up requires spin-1/2 sites (local_dim=2).")
            if not 0 <= k <= n:
                raise ValueError(f"n_up={k} out of range [0, {n}].")
            object.__setattr__(self, "n_up", k)

    @property
    def is_full(self) -> bool:
        return self.n_up is None

    @property
    def dim(self) -> int:
        if self.n_up is not None:
            return math.comb(self.n_sites, self.n_up)
        return int(self.local_dim) ** self.n_sites

    @property
    def local_dims(self) -> tuple[int, ...]:
        if self.n_up is not None:
            return (self.dim,)
        return (int(self.local_dim),) * self.n_sites

    @property
    def states(self) -> np.ndarray:
        """Ascending full-space indices of the basis states, of shape `(dim,)`."""
        if self.n_up is not None:
            return _spin_sector_tables(self.n_sites, self.n_up)[0]
        return np.arange(self.dim, dtype=np.int64)

    @property
    def digits(self) -> np.ndarray:
        r"""Local basis labels $n_k$ of every basis state, of shape `(dim, n_sites)`."""
        shape = (int(self.local_dim),) * self.n_sites
        return np.stack(np.unravel_index(self.states, shape), axis=-1)

    def local_spin_ops(
        self,
        *,
        pauli: bool = False,
        dtype=jnp.complex128,
    ) -> tuple[Array, Array, Array]:
        r"""Return single-site `(Ox, Oy, Oz)` matrices in highest-weight-first $|S, +S\rangle, \dots, |S, -S\rangle$ order."""
        s = 0.5 * (int(self.local_dim) - 1)
        return su2.spin_matrices(s, pauli=pauli, dtype=dtype)[:3]

    def spin_ops(
        self,
        *,
        pauli: bool = False,
        dtype=jnp.complex128,
    ) -> tuple[list[Array], list[Array], list[Array]]:
        r"""Return full dense `(Ox_list, Oy_list, Oz_list)` on all `n_sites` sites."""
        if not self.is_full:
            raise ValueError("spin_ops() requires the full space (n_up=None) because S^x and S^y change n_up.")
        ox, oy, oz = self.local_spin_ops(pauli=pauli, dtype=dtype)
        eye = jnp.eye(int(self.local_dim), dtype=dtype)
        xs, ys, zs = [], [], []
        for k in range(self.n_sites):
            xs.append(_kron_list([ox if j == k else eye for j in range(self.n_sites)]))
            ys.append(_kron_list([oy if j == k else eye for j in range(self.n_sites)]))
            zs.append(_kron_list([oz if j == k else eye for j in range(self.n_sites)]))
        return xs, ys, zs

    def cartan_diag(
        self,
        charges: Array | None = None,
        *,
        dtype=jnp.float64,
    ) -> Array:
        r"""Return `(dim, K)` diagonal Cartan charge eigenvalues in the computational basis.

        - If `charges` (or `self.charges`) of shape `(N_c, k_c, d_c)` is provided:
          returns `(dim, N_c * k_c)`.
        - If `sector == "sun"`: returns `(dim, N * d)` local basis projector eigenvalues
          $\delta_{n_k, p}$.
        - Otherwise (`sector == "spin"`): returns `(dim, N)` local $S_z$ eigenvalues
          $m_k = S - n_k$.
        """
        d = int(self.local_dim)
        coords = self.digits  # (dim, N)
        ch = self.charges if charges is None else charges
        if ch is not None:
            ch_arr = jnp.asarray(ch, dtype=dtype)  # (N_c, k_c, d_c)
            n_c, k_c, d_c = ch_arr.shape
            if n_c != self.n_sites or d_c != d:
                raise ValueError(
                    f"charges shape {ch_arr.shape} incompatible with SpinFock(n_sites={self.n_sites}, local_dim={d})."
                )
            cols = []
            coords_j = jnp.asarray(coords, dtype=jnp.int32)
            for c_idx in range(n_c):
                # ch_arr[c_idx]: (k_c, d_c); index by coords_j[:, c_idx] -> (dim, k_c)
                cols.append(ch_arr[c_idx][:, coords_j[:, c_idx]].T)
            return jnp.concatenate(cols, axis=-1)

        if self.sector == "sun":
            coords_j = jnp.asarray(coords, dtype=jnp.int32)
            return jax.nn.one_hot(coords_j, d, dtype=dtype).reshape(self.dim, self.n_sites * d)

        s = 0.5 * (d - 1)
        return jnp.asarray(s - coords, dtype=dtype)


# ---------------------------------------------------------------------------
# ProductSpace
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ProductSpace:
    r"""Tensor product of independent `FockSpace` (or `SpinSectorSpace`) factors.

    Stores factors in big-endian C-order `(factor_0, factor_1, ...)` and supports
    matrix-free factor actions via `jnp.moveaxis` and `jax.vmap` without dense
    Kronecker allocation.
    """

    factors: tuple[FockSpace | SpinSectorSpace, ...]

    def __post_init__(self):
        facs = tuple(self.factors)
        if not facs:
            raise ValueError("ProductSpace requires at least one factor.")
        object.__setattr__(self, "factors", facs)

    @property
    def dim(self) -> int:
        return math.prod(_space_dim(f) for f in self.factors)

    @property
    def factor_dims(self) -> tuple[int, ...]:
        return tuple(_space_dim(f) for f in self.factors)

    @property
    def local_dims(self) -> tuple[int, ...]:
        return tuple(d for f in self.factors for d in _space_local_dims(f))

    @property
    def sector(self) -> tuple[Any, ...]:
        return tuple(_space_sector(f) for f in self.factors)

    def apply_factor_op(
        self,
        axis: int,
        matvec: Callable[[Array], Array],
        psi: Array,
    ) -> Array:
        """Apply single-factor `matvec` along factor `axis` to a flat `(dim,)` vector."""
        psi_t = psi.reshape(self.factor_dims)
        out_t = _apply_matvec_on_axis(psi_t, matvec, axis)
        return out_t.reshape(-1)

    def apply_factor_ops(
        self,
        ops: Sequence[Callable[[Array], Array] | None],
        psi: Array,
    ) -> Array:
        r"""Apply a tensor product $\bigotimes_a O_a$ sequentially in $O(D)$ memory."""
        if len(ops) != len(self.factors):
            raise ValueError(
                f"Expected {len(self.factors)} factor matvecs, got {len(ops)}."
            )
        cur = psi.reshape(self.factor_dims)
        for axis, mv in enumerate(ops):
            if mv is not None:
                cur = _apply_matvec_on_axis(cur, mv, axis)
        return cur.reshape(-1)


# ---------------------------------------------------------------------------
# SymmetrySector
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SymmetrySector:
    r"""Eigenspace of a symmetry of `space` given by the caller.

    Every basis state $|s\rangle$ of `space` belongs to at most one basis state of the
    sector, $|r\rangle_{\mathrm{sec}} = \sum_{s:\, \mathrm{label}(s) = r} a_s |s\rangle$.
    Build a sector with `from_diagonal` or `from_permutation`. The constructors take the
    symmetry as an array over the basis of `space`, so one mechanism serves matter-boson
    parity, conserved excitation numbers, translations, and reflections.

    An operator compiled on the sector is compiled on `space` and restricted. It must
    commute with the symmetry; `compile_operator` checks this unless the operator is traced.

    Examples
    --------
    Even sector of $(-1)^{i + n}$ for matter level $i$ and photon number $n$:

    >>> space = ProductSpace((SpinFock(1, local_dim=4, sector="cluster"), BosonFock(1, 8)))
    >>> SymmetrySector.matter_boson_parity(space, 0).dim
    16

    Zero-momentum sector of a spin chain, with the cyclic shift of site axes:

    >>> chain = SpinFock(6)
    >>> index = np.arange(chain.dim).reshape(chain.local_dims)
    >>> shift = np.moveaxis(index, 0, -1).ravel()
    >>> SymmetrySector.from_permutation(chain, shift).dim
    14
    """

    space: FockSpace
    labels: np.ndarray
    amplitudes: np.ndarray
    dim: int

    @classmethod
    def from_diagonal(cls, space: FockSpace, charges: Array, value: float) -> SymmetrySector:
        """Span of the basis states of `space` whose entry of `charges` equals `value`."""
        q = np.asarray(charges)
        if q.shape != (_space_dim(space),):
            raise ValueError(f"charges must have shape ({_space_dim(space)},), got {q.shape}.")
        keep = np.isclose(q, value)
        return cls._create(space, np.cumsum(keep) - 1, keep.astype(np.float64))

    @classmethod
    def matter_boson_parity(cls, space: ProductSpace, value: int) -> SymmetrySector:
        r"""States with $i + \sum_m n_m \equiv$ `value` (mod 2) for matter level $i$ times a `BosonFock`.

        The matter levels must alternate in parity, as the bound states of a symmetric
        potential do in order of energy.
        """
        matter, bosons = space.factors
        parity = np.add.outer(np.arange(_space_dim(matter)), bosons.total_occupation).ravel() % 2
        return cls.from_diagonal(space, parity, value)

    @classmethod
    def from_permutation(
        cls,
        space: FockSpace,
        perm: Array,
        eigenvalue: complex = 1.0,
        *,
        phases: Array | None = None,
    ) -> SymmetrySector:
        r"""Eigenspace of $P|s\rangle = \mathrm{phases}_s\,|\mathrm{perm}_s\rangle$ with the given eigenvalue.

        Each orbit contributes its projection $\sum_j \lambda^{-j} P^j |r\rangle$, where $r$ is
        the smallest index of the orbit. The amplitudes are real when $\lambda = \pm 1$ and
        the phases are real.
        """
        dim = _space_dim(space)
        perm = np.asarray(perm)
        if not np.array_equal(np.sort(perm), np.arange(dim)):
            raise ValueError(f"perm must be a permutation of range({dim}).")
        if not np.isclose(abs(eigenvalue), 1.0):
            raise ValueError(f"eigenvalue must have modulus one, got {eigenvalue}.")
        step = np.ones(dim) if phases is None else np.asarray(phases)
        step = step / (eigenvalue if np.imag(eigenvalue) != 0 else np.real(eigenvalue))
        # Walk all orbits together: after j steps state s is at `image` with coefficient `coef`.
        start = np.arange(dim)
        orbit_min, image, coef = start, start, np.ones_like(step)
        amplitudes = np.zeros_like(step)
        walks = []
        while True:
            walks.append((image, coef))
            orbit_min = np.minimum(orbit_min, image)
            image, coef = perm[image], coef * step[image]
            if np.array_equal(image, start):
                break
        reps = np.flatnonzero(orbit_min == start)
        for image_j, coef_j in walks:
            amplitudes[image_j[reps]] += coef_j[reps]
        # One full cycle multiplies a state by `coef`; only coefficient one is in the eigenspace.
        # (the order of `perm` can be a multiple of the cycle; the sum at `r` then cancels).
        kept = np.isclose(coef[reps], 1.0) & (np.abs(amplitudes[reps]) > 0.5)
        position = np.zeros(dim, dtype=np.int64)
        position[reps] = np.cumsum(kept) - 1
        in_sector = np.zeros(dim, dtype=bool)
        in_sector[reps] = kept
        labels = position[orbit_min]
        amplitudes = np.where(in_sector[orbit_min], amplitudes, 0.0)
        return cls._create(space, labels, amplitudes)

    @classmethod
    def _create(cls, space: FockSpace, labels: np.ndarray, amplitudes: np.ndarray) -> SymmetrySector:
        support = amplitudes != 0
        if not support.any():
            raise ValueError("The symmetry sector is empty.")
        labels = np.where(support, labels, 0)
        norm2 = np.bincount(labels, weights=np.abs(amplitudes) ** 2)
        return cls(space, labels.astype(np.int32), amplitudes / np.sqrt(norm2)[labels], norm2.size)

    @property
    def sector(self) -> Any:
        return self.space.sector

    @property
    def local_dims(self) -> tuple[int, ...]:
        return (self.dim,)

    def embed(self, psi: Array) -> Array:
        """Return the vector of `space` for sector coefficients `psi` of shape `(dim,)`."""
        return jnp.asarray(self.amplitudes) * psi[jnp.asarray(self.labels)]

    def project(self, psi: Array) -> Array:
        """Return the sector coefficients of a vector of `space`; the adjoint of `embed`."""
        return jax.ops.segment_sum(
            jnp.asarray(self.amplitudes.conj()) * psi, jnp.asarray(self.labels), num_segments=self.dim
        )


__all__ = [
    "BosonFock",
    "FermionFock",
    "FockSpace",
    "ProductSpace",
    "SpinFock",
    "SymmetrySector",
]
