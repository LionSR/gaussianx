r"""General multi-statistics FSM MPO compiler and `quimb` MPS/MPO builders (`gaussianx.tn.mpo_builder`).

Compiles `EffectiveHubbardHamiltonian`, `Hubbard`, `QuadraticFermion`,
`BoseHubbard`, `Harmonic`, `BosePolaronRecoil`, `SpinHamiltonian`,
`DensityPhonon`, and general `OperatorSum` / `OperatorWord` Hamiltonians onto
homogeneous or heterogeneous `LocalSite` chains (`SpinfulFermionSite`,
`SpinlessFermionSite`, `BosonSite`, `SpinSite`) directly into compressed
`quimb.tensor.MatrixProductOperator` objects (using `quimb`'s built-in
`H_mpo.compress`), alongside `ExactKet` $\leftrightarrow$ `quimb` MPS converters
and sector-pure `quimb` MPS state constructors.

All `quimb` imports are deferred to call sites via `_require_quimb()`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..operator.bose_hubbard import BoseHubbard, BosePolaronRecoil
from ..operator.coupled import DensityPhonon
from ..operator.hubbard import Hubbard
from ..operator.quadratic import Harmonic
from ..operator.spin import SpinHamiltonian
from ..operator.terms import OperatorWord, to_operator_sum
from ..vqs.exact_sector import ExactKet, SpinSectorSpace
from ..vqs.matter_backend import EffectiveHubbardHamiltonian
from .sites import (
    _SPINFUL_OPS,
    BosonSite,
    LocalSite,
    SpinSite,
    SpinfulFermionSite,
    _site_ops,
)


def _require_quimb():
    """Lazily import `quimb.tensor`, raising a clear install hint when absent."""
    try:
        import quimb.tensor as qtn
    except ImportError as exc:
        raise ImportError(
            "quimb is required for gaussianx.tn; install gaussianx[tn] "
            "(`uv pip install 'gaussianx[tn]'`)."
        ) from exc
    return qtn


# ---------------------------------------------------------------------------
# Lattice ordering & quimb physical-index helper
# ---------------------------------------------------------------------------


def snake_order_2d(Lx: int, Ly: int) -> tuple[int, ...]:
    r"""Return snaked 1D MPS ordering of a row-major $L_x \times L_y$ 2D cylinder (`site = x * Ly + y`).

    Traverses columns $x = 0, \dots, L_x - 1$ alternating upward ($y = 0 \to L_y - 1$
    for even $x$) and downward ($y = L_y - 1 \to 0$ for odd $x$) to bound
    nearest-neighbor MPS range by $\le 2 L_y - 1$.
    """
    if Lx < 1 or Ly < 1:
        raise ValueError(f"Expected Lx >= 1 and Ly >= 1, got ({Lx}, {Ly}).")
    order: list[int] = []
    for x in range(Lx):
        ys = range(Ly) if (x % 2 == 0) else range(Ly - 1, -1, -1)
        for y in ys:
            order.append(x * Ly + y)
    return tuple(order)


def normalize_site_order(
    n_sites: int, site_order: Sequence[int] | None = None
) -> tuple[int, ...]:
    """Validate and return a permutation of `0 .. n_sites - 1` mapping MPS position to physical site."""
    if site_order is None:
        return tuple(range(n_sites))
    order = tuple(int(i) for i in site_order)
    if len(order) != n_sites or sorted(order) != list(range(n_sites)):
        raise ValueError(
            f"site_order must be a permutation of 0..{n_sites - 1}, got {order!r}."
        )
    return order


def _inverse_order(order: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(order)
    for mps_pos, phys in enumerate(order):
        inv[phys] = mps_pos
    return tuple(inv)


def transpose_mpo_phys(mpo: Any) -> Any:
    r"""Return a copy of `mpo` with physical indices `k{i}` and `b{i}` swapped.

    `quimb.tensor.MatrixProductOperator` stores `shape='lrud'` with `upper_ind='k{}'`
    as matrix row and `lower_ind='b{}'` as matrix column (so `mpo.apply(mps)` acts as
    $H |\psi\rangle$), whereas `DMRG2` aligns ket `'k{}'` to `upper_ind` and bra to
    `lower_ind`. Swapping `k{i} <-> b{i}` ensures `DMRG2` and `MovingEnvironment`
    minimize exact $\langle \psi | H | \psi \rangle$ even for complex Hamiltonians.
    """
    L = mpo.L
    out = mpo.copy()
    u_id = mpo.upper_ind_id
    l_id = mpo.lower_ind_id
    out.reindex_({u_id.format(i): f"__swap_phys_{i}__" for i in range(L)})
    out.reindex_({l_id.format(i): u_id.format(i) for i in range(L)})
    out.reindex_({f"__swap_phys_{i}__": l_id.format(i) for i in range(L)})
    return out


# ---------------------------------------------------------------------------
# ExactKet <-> quimb MPS basis conversion with exact Jordan–Wigner sign
# ---------------------------------------------------------------------------


def _sector_mps_index_and_sign(
    space: SpinSectorSpace, order: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute flat $4^N$ MPS indices and exact fermion signs $\sigma(a, b; \pi)$ for every basis pair `(a, b)`."""
    N = space.n_sites
    ord_arr = np.asarray(order, dtype=np.int64)
    occ_dn_ord = np.asarray(space.occ_dn, dtype=np.int64)[:, ord_arr]  # (D_dn, N)
    occ_up_ord = np.asarray(space.occ_up, dtype=np.int64)[:, ord_arr]  # (D_up, N)

    # Local 4-dim basis code s_p = n_{pi(p), up} + 2 * n_{pi(p), dn} in {0, 1, 2, 3}
    powers = 4 ** np.arange(N - 1, -1, -1, dtype=np.int64)
    idx_dn = occ_dn_ord @ (2 * powers)  # (D_dn,)
    idx_up = occ_up_ord @ powers  # (D_up,)
    flat_idx = idx_dn[:, None] + idx_up[None, :]  # (D_dn, D_up)

    # Spin-interleaving sign: (-1)^{sum_{p_u <= p_d} n_{pi(p_u), up} n_{pi(p_d), dn}}
    tri_u = np.triu(np.ones((N, N), dtype=np.int64))
    cross_par = (occ_dn_ord @ tri_u.T @ occ_up_ord.T) % 2  # (D_dn, D_up)

    # Intra-spin reordering sign when site_order pi is not identity
    inv_mat = np.zeros((N, N), dtype=np.int64)
    for p1 in range(N):
        for p2 in range(p1 + 1, N):
            if order[p1] > order[p2]:
                inv_mat[p1, p2] = 1
    par_dn = np.sum((occ_dn_ord @ inv_mat) * occ_dn_ord, axis=1) % 2
    par_up = np.sum((occ_up_ord @ inv_mat) * occ_up_ord, axis=1) % 2

    tot_par = (cross_par + par_dn[:, None] + par_up[None, :]) % 2
    signs = np.where(tot_par == 0, 1.0, -1.0)
    return flat_idx, signs


def exact_ket_to_mps(
    ket: ExactKet,
    *,
    site_order: Sequence[int] | None = None,
    max_bond: int | None = None,
    cutoff: float = 1e-13,
) -> Any:
    r"""Convert a spin-factorized `ExactKet` into a normalized 4-dim `quimb` `MatrixProductState`."""
    qtn = _require_quimb()
    space = ket.space
    N = space.n_sites
    order = normalize_site_order(N, site_order)
    flat_idx, signs = _sector_mps_index_and_sign(space, order)

    psi_np = np.asarray(ket.psi)
    dtype = np.complex128 if np.iscomplexobj(psi_np) else np.float64
    dense = np.zeros((4**N,), dtype=dtype)
    dense[flat_idx.ravel()] = (psi_np * signs).ravel()
    mps = qtn.MatrixProductState.from_dense(dense, dims=[4] * N, cutoff=cutoff, max_bond=max_bond)
    mps.canonicalize(0, inplace=True)
    return mps


def mps_to_exact_ket(
    mps: Any,
    space: SpinSectorSpace,
    *,
    site_order: Sequence[int] | None = None,
) -> ExactKet:
    r"""Project a 4-dim `quimb` `MatrixProductState` back onto `ExactKet` in `space`."""
    N = space.n_sites
    order = normalize_site_order(N, site_order)
    flat_idx, signs = _sector_mps_index_and_sign(space, order)
    dense = np.asarray(mps.to_dense()).ravel()
    psi_mat = dense[flat_idx] * signs
    return ExactKet(jnp.asarray(psi_mat), space)


# ---------------------------------------------------------------------------
# Direct quimb MatrixProductState constructors
# ---------------------------------------------------------------------------


def _extract_dims(sites: Sequence[LocalSite | int]) -> tuple[int, ...]:
    return tuple(s.dim if hasattr(s, "dim") else int(s) for s in sites)


def _normalized_mps(arrays: Sequence[np.ndarray]) -> Any:
    """MPS of `arrays` in `lrp` axis order, normalized and with the orthogonality center at site 0."""
    mps = _require_quimb().MatrixProductState(arrays, shape="lrp")
    mps.canonicalize(0, inplace=True)
    mps.normalize(insert=0)
    return mps


def _diagonal_bonds(rows: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Site tensors of a sum of products, where `rows[k][m]` is the factor of term `m` at site `k`."""
    arrays = [rows[0]]
    for row in rows[1:-1]:
        terms = np.arange(len(row))
        array = np.zeros((len(row), *row.shape), dtype=row.dtype)
        array[terms, terms] = row
        arrays.append(array)
    return [*arrays, rows[-1]]


def product_state_mps(
    sites: Sequence[LocalSite | int],
    occupations: Sequence[int | np.ndarray | Any],
    *,
    dtype: Any = None,
) -> Any:
    r"""Build a normalized bond-1 `quimb.tensor.MatrixProductState` product state.

    Parameters
    ----------
    sites : Sequence[LocalSite | int]
        Local sites or integer local dimensions `(d_0, ..., d_{N-1})`.
    occupations : Sequence[int | array-like]
        Per-site basis state index `0 <= occ < d_k` or explicit local state vector
        of length `d_k`.
    dtype : numpy dtype, optional
        Optional target floating/complex dtype (defaults to `float64` or `complex128`
        inferred from `occupations`).
    """
    dims = _extract_dims(sites)
    N = len(dims)
    if N < 1:
        raise ValueError("product_state_mps requires at least one site.")
    if len(occupations) != N:
        raise ValueError(f"Expected {N} occupations, got {len(occupations)}.")

    vecs: list[np.ndarray] = []
    any_cplx = dtype is not None and np.issubdtype(np.dtype(dtype), np.complexfloating)
    for k, (d_k, occ) in enumerate(zip(dims, occupations, strict=True)):
        if isinstance(occ, (int, np.integer)):
            idx = int(occ)
            if not (0 <= idx < d_k):
                raise ValueError(f"Occupation {idx} out of range 0..{d_k - 1} at site {k}.")
            v = np.zeros((d_k,), dtype=np.float64)
            v[idx] = 1.0
        else:
            v = np.asarray(occ).reshape(-1)
            if v.shape != (d_k,):
                raise ValueError(f"Local vector at site {k} has shape {v.shape}, expected ({d_k},).")
            if np.iscomplexobj(v):
                any_cplx = True
        vecs.append(v)

    np_dtype = np.dtype(dtype) if dtype is not None else (np.complex128 if any_cplx else np.float64)
    bonds = [(1,) * ((k > 0) + (k < N - 1)) for k in range(N)]
    return _normalized_mps(
        [v.astype(np_dtype).reshape(*bond, -1) for bond, v in zip(bonds, vecs, strict=True)]
    )


def _superpose_configs_mps(
    configs: Sequence[tuple[int, ...]],
    local_dim: int,
    *,
    is_complex: bool,
    rng: np.random.Generator,
) -> Any:
    """Superpose the distinct basis configurations among `configs` with random weights."""
    configs = list(dict.fromkeys(configs))
    weights = rng.normal(size=len(configs))
    if is_complex:
        weights = weights + 1j * rng.normal(size=len(configs))
    basis = np.eye(local_dim, dtype=weights.dtype)
    rows = [basis[list(occupations)] for occupations in zip(*configs, strict=True)]
    rows[0] = weights[:, None] * rows[0]
    return _normalized_mps(_diagonal_bonds(rows) if len(rows) > 1 else [rows[0].sum(axis=0)])


def random_sector_mps(
    n_sites: int,
    n_dn: int,
    n_up: int,
    *,
    bond_dim: int = 8,
    is_complex: bool = False,
    seed: int = 42,
) -> Any:
    r"""Build a small-bond normalized 4-dim `quimb` MPS strictly inside the $(N_\downarrow, N_\uparrow)$ sector.

    Combines staggered AFM/Néel, checkerboard CDW/doublon, and deterministic random
    configurations in the target $(N_\downarrow, N_\uparrow)$ sector so initial
    particle-number variance is identically zero and both AFM and CDW basins have
    nonzero initial overlap.
    """
    N = int(n_sites)
    if N < 1:
        raise ValueError(f"random_sector_mps requires n_sites >= 1, got {N}.")
    if not (0 <= n_dn <= N and 0 <= n_up <= N):
        raise ValueError(f"Invalid electron counts (n_dn={n_dn}, n_up={n_up}) for n_sites={N}.")
    rng = np.random.default_rng(seed)

    def _encode(dn_sites: Sequence[int], up_sites: Sequence[int]) -> tuple[int, ...]:
        code = [0] * N
        for s in up_sites:
            code[int(s)] += 1
        for s in dn_sites:
            code[int(s)] += 2
        return tuple(code)

    even = list(range(0, N, 2))
    odd = list(range(1, N, 2))
    even_first = even + odd
    odd_first = odd + even
    configs = [
        _encode(odd_first[:n_dn], even_first[:n_up]),
        _encode(even_first[:n_dn], odd_first[:n_up]),
        _encode(even_first[:n_dn], even_first[:n_up]),
        _encode(odd_first[:n_dn], odd_first[:n_up]),
    ]
    for _ in range(max(0, int(bond_dim) - 4)):
        dn_r = rng.choice(N, size=n_dn, replace=False) if n_dn > 0 else []
        up_r = rng.choice(N, size=n_up, replace=False) if n_up > 0 else []
        configs.append(_encode(dn_r, up_r))

    return _superpose_configs_mps(configs, 4, is_complex=is_complex, rng=rng)


def random_spinless_sector_mps(
    n_sites: int,
    n_particles: int,
    *,
    bond_dim: int = 8,
    is_complex: bool = False,
    seed: int = 42,
) -> Any:
    """Build a small-bond normalized 2-dim `quimb` MPS strictly inside a fixed spinless particle-number sector."""
    N = int(n_sites)
    if N < 1:
        raise ValueError(f"random_spinless_sector_mps requires n_sites >= 1, got {N}.")
    if not (0 <= n_particles <= N):
        raise ValueError(f"Invalid n_particles={n_particles} for n_sites={N}.")
    rng = np.random.default_rng(seed)

    def _encode(occ_sites: Sequence[int]) -> tuple[int, ...]:
        code = [0] * N
        for s in occ_sites:
            code[int(s)] = 1
        return tuple(code)

    even = list(range(0, N, 2))
    odd = list(range(1, N, 2))
    configs = [_encode((even + odd)[:n_particles]), _encode((odd + even)[:n_particles])]
    for _ in range(max(0, int(bond_dim) - 2)):
        r = rng.choice(N, size=n_particles, replace=False) if n_particles > 0 else []
        configs.append(_encode(r))

    return _superpose_configs_mps(configs, 2, is_complex=is_complex, rng=rng)


def random_mps(
    sites: Sequence[LocalSite | int],
    *,
    bond_dim: int = 8,
    is_complex: bool = False,
    seed: int = 42,
) -> Any:
    """Build a normalized canonical random `quimb` MPS for homogeneous or heterogeneous local dimensions."""
    dims = _extract_dims(sites)
    N = len(dims)
    if N < 1:
        raise ValueError("random_mps requires at least one site.")
    rng = np.random.default_rng(seed)

    chis = [1]
    for k in range(N - 1):
        chis.append(min(int(bond_dim), chis[-1] * dims[k]))
    chis.append(1)
    for k in range(N - 1, 0, -1):
        chis[k] = min(chis[k], chis[k + 1] * dims[k])

    # Gaussian entries give E<psi|psi> = prod_k (1 + is_complex) d_k chi_{k+1}, which overflows past
    # a few hundred sites. Power-of-two scales whose running sum tracks log2 of that product keep the
    # norm O(1) and leave the normalized state bitwise unchanged.
    log2_norm = np.cumsum(0.5 * np.log2((1 + is_complex) * np.asarray(dims) * np.asarray(chis[1:])))
    shifts = np.diff(np.round(log2_norm), prepend=0.0)
    arrays = []
    for k in range(N):
        shape = (*chis[max(k, 1) : min(k + 2, N)], dims[k])
        array = rng.normal(size=shape)
        if is_complex:
            array = array + 1j * rng.normal(size=shape)
        arrays.append(array * 2.0 ** -shifts[k])
    return _normalized_mps(arrays)


# ---------------------------------------------------------------------------
# Generic Finite-State-Automaton (FSM) -> quimb MatrixProductOperator compiler
# ---------------------------------------------------------------------------


def _is_nonzero(val: Any, tol: float = 1e-15) -> bool:
    arr = np.asarray(val)
    return bool(arr.size > 0 and float(np.max(np.abs(arr))) > tol)


def _is_complex_val(val: Any) -> bool:
    arr = np.asarray(val)
    return bool(np.iscomplexobj(arr) and float(np.max(np.abs(np.imag(arr)))) > 1e-15)


Term = tuple[int, Any, np.ndarray]  # (site, coefficient, matrix)


class _FSMBuilder:
    r"""Generic finite-state-automaton MPO builder emitting `quimb.tensor.MatrixProductOperator`.

    A channel is one bond state. Operators $L_i$ open it, operators $R_j$ close it, and it adds
    $\sum_{i < j} L_i S_{i+1} \cdots S_{j-1} R_j$, where $S$ is the identity or the fermion parity.

    `sites` are in physical order. `order[p]` is the physical site at position `p` of the chain and
    `position[i]` the position of physical site `i`. `self.sites` and all methods refer to positions.
    """

    def __init__(self, sites: Sequence[LocalSite], order: Sequence[int] | None = None) -> None:
        self.order: tuple[int, ...] = normalize_site_order(len(sites), order)
        self.sites: tuple[LocalSite, ...] = tuple(sites[i] for i in self.order)
        self.position: tuple[int, ...] = _inverse_order(self.order)
        self.N: int = len(self.sites)
        self.use_complex: bool = False
        self.local_terms: list[list[tuple[Any, np.ndarray]]] = [[] for _ in range(self.N)]
        # Channel key -> (whether S is the parity, openings, closings)
        self.channels: dict[Any, tuple[bool, list[Term], list[Term]]] = {}
        self.extra_mpos: list[Any] = []
        self._ops: dict[tuple[int, str], np.ndarray] = {}

    def op(self, k: int, name: str) -> np.ndarray:
        """Named local operator of the site at position `k`."""
        if (k, name) not in self._ops:
            (self._ops[k, name],) = _site_ops(self.sites[k], name)
        return self._ops[k, name]

    def positions(self, selected: Callable[[LocalSite], bool]) -> list[int]:
        """Positions of the selected sites, in physical order."""
        return [p for p in self.position if selected(self.sites[p])]

    def _register_val(self, val: Any) -> None:
        if _is_complex_val(val):
            self.use_complex = True

    def add_constant(self, coeff: Any) -> None:
        if not _is_nonzero(coeff):
            return
        self._register_val(coeff)
        c_per = complex(np.asarray(coeff).item()) / float(self.N)
        for k in range(self.N):
            self.local_terms[k].append((c_per, self.op(k, "I")))

    def add_local(self, k: int, coeff: Any, op: Any) -> None:
        if not _is_nonzero(coeff):
            return
        op_np = np.asarray(op)
        self._register_val(coeff)
        self._register_val(op_np)
        self.local_terms[k].append((coeff, op_np))

    def add_pair(
        self,
        a: int,
        b: int,
        coeff: Any,
        op_a: Any,
        op_b: Any,
        *,
        fermionic_string: bool = False,
    ) -> None:
        """Add `coeff * op_a op_b`, with the parity on the sites between them if `fermionic_string`.

        Operators without a string commute on different sites, so they may come in either order.
        Pairs that open with the same operator share a channel.
        """
        if not _is_nonzero(coeff):
            return
        op_a, op_b = np.asarray(op_a), np.asarray(op_b)
        if a == b:
            self.add_local(a, coeff, op_a @ op_b)
            return
        if a > b:
            if fermionic_string:
                raise ValueError(f"A pair with a fermionic string needs a < b, got a={a}, b={b}.")
            a, b, op_a, op_b = b, a, op_b, op_a
        for value in (coeff, op_a, op_b):
            self._register_val(value)
        key = (a, fermionic_string, op_a.dtype.str, op_a.tobytes())
        _, _, closings = self.channels.setdefault(key, (fermionic_string, [(a, 1.0, op_a)], []))
        closings.append((b, coeff, op_b))

    def add_all_pairs(self, coeff: Any, left: Sequence[Term], right: Sequence[Term]) -> None:
        r"""Add $c \sum_{i < j} l_i L_i r_j R_j$ for the terms `(i, l_i, L_i)` and `(j, r_j, R_j)` through one channel."""
        if not (left and right and _is_nonzero(coeff)):
            return
        closings = [(k, coeff * weight, op) for k, weight, op in right]
        for _, *values in (*left, *closings):
            for value in values:
                self._register_val(value)
        self.channels[len(self.channels)] = (False, list(left), closings)

    def add_product_of_sums(self, coeff: Any, left: Sequence[Term], right: Sequence[Term]) -> None:
        r"""Add $c \sum_i l_i L_i \sum_j r_j R_j$ for the terms `(i, l_i, L_i)` and `(j, r_j, R_j)`."""
        for p, a, L in left:
            for q, b, R in right:
                if p == q:
                    self.add_local(p, coeff * a * b, L @ R)
        self.add_all_pairs(coeff, left, right)
        self.add_all_pairs(coeff, right, left)

    def add_product(self, coeff: Any, factors: Sequence[tuple[int, np.ndarray]]) -> None:
        """Add `coeff` times an ordered product of `(site, matrix)` factors as a bond-1 MPO."""
        if not _is_nonzero(coeff):
            return
        qtn = _require_quimb()
        values = [coeff, *(op for _, op in factors)]
        if any(_is_complex_val(v) for v in values):
            coeff, *ops = (np.asarray(v, dtype=np.complex128) for v in values)
        else:
            coeff, *ops = (np.real(np.asarray(v)).astype(np.float64) for v in values)
        mats = [self.op(k, "I").astype(coeff.dtype) for k in range(self.N)]
        for (k, _), op in zip(factors, ops, strict=True):
            mats[k] = mats[k] @ op
        mats[0] = coeff * mats[0]
        if self.N > 1:
            mats = [mats[0][None], *(m[None, None] for m in mats[1:-1]), mats[-1][None]]
        self.extra_mpos.append(qtn.MatrixProductOperator(mats, shape="lrud"))

    def add_symmetric_bilinear(
        self, V: Any, positions: Sequence[int], ops: Sequence[np.ndarray]
    ) -> None:
        r"""Add $\frac{1}{2} \sum_{r, s} V_{rs} O_{p_r} O_{p_s}$ with one channel per eigenvector of $V$."""
        if len(positions) == 0 or not _is_nonzero(V, tol=1e-14):
            return
        V = np.asarray(V, dtype=np.float64)
        V = 0.5 * (V + V.T)
        for p, op, v in zip(positions, ops, np.diag(V), strict=True):
            self.add_local(p, 0.5 * v, op @ op)

        # The eigenvectors include the diagonal of V, which keeps the rank of a low-rank V.
        largest = np.max(np.abs(V))
        if largest <= 1e-14:
            return
        strengths, modes = np.linalg.eigh(V)
        for strength, mode in zip(strengths, modes.T, strict=True):
            if abs(strength) > 1e-14 * max(1.0, largest):
                terms = [t for t in zip(positions, mode, ops, strict=True) if abs(t[1]) > 1e-14]
                self.add_all_pairs(strength, terms, terms)

    def add_penalty(
        self,
        op_name: str,
        target: float,
        strength: float,
        site_indices: Sequence[int] | None = None,
    ) -> None:
        r"""Add $\Lambda \bigl(\sum_{k \in S} O_k - N_0\bigr)^2$ using 1 bond channel."""
        if not _is_nonzero(strength):
            return
        lam = float(strength)
        t0 = float(target)

        idxs = list(range(self.N)) if site_indices is None else [int(i) for i in site_indices]
        active: list[tuple[int, np.ndarray]] = []
        for k in idxs:
            try:
                active.append((k, self.op(k, op_name)))
            except KeyError:
                continue
        if not active:
            return

        self.add_constant(lam * (t0 * t0))
        for k, op_k in active:
            self.add_local(k, lam, op_k @ op_k - (2.0 * t0) * op_k)
        terms = [(k, 1.0, op_k) for k, op_k in active]
        self.add_all_pairs(2.0 * lam, terms, terms)

    def assemble(self, *, cutoff: float = 1e-16, max_bond: int | None = None) -> Any:
        """Return the MPO, compressed unless `cutoff` is zero and `max_bond` is not given."""
        N = self.N
        dtype = np.complex128 if self.use_complex else np.float64

        def number(x: Any) -> np.ndarray:
            x = np.asarray(x)
            return (x if self.use_complex else np.real(x)).astype(dtype, copy=False)

        states: list[list[Any]] = [["start"], *(["start", "end"] for _ in range(N - 1)), ["end"]]
        opened, closed = ([[] for _ in range(N)] for _ in range(2))
        for key, (_, openings, closings) in self.channels.items():
            for k in range(min(k for k, _, _ in openings), max(k for k, _, _ in closings)):
                states[k + 1].append(key)
            for k, coeff, op in openings:
                opened[k].append((key, coeff, op))
            for k, coeff, op in closings:
                closed[k].append((key, coeff, op))

        arrays: list[np.ndarray] = []
        for k, site in enumerate(self.sites):
            left, right = ({key: i for i, key in enumerate(states[bond])} for bond in (k, k + 1))
            W = np.zeros((len(left), len(right), site.dim, site.dim), dtype=dtype)
            identity, parity = number(self.op(k, "I")), number(site.parity())
            transitions = [("start", "start", identity), ("end", "end", identity)]
            transitions += [("start", "end", number(c) * number(op)) for c, op in self.local_terms[k]]
            transitions += [("start", key, number(c) * number(op)) for key, c, op in opened[k]]
            transitions += [(key, "end", number(c) * number(op)) for key, c, op in closed[k]]
            transitions += [
                (key, key, parity if self.channels[key][0] else identity)
                for key in left
                if key in right and key in self.channels
            ]
            for source, target, op in transitions:
                if source in left and target in right:
                    W[left[source], right[target]] += op
            if k == N - 1:
                W = W[:, 0]
            arrays.append(W[0] if k == 0 else W)

        mpo = _require_quimb().MatrixProductOperator(arrays, shape="lrud")
        for ex in self.extra_mpos:
            mpo = mpo + ex
        if cutoff > 0.0 or max_bond is not None:
            mpo.compress(cutoff=float(cutoff), max_bond=max_bond)
        return mpo


# ---------------------------------------------------------------------------
# Density-dependent Peierls hopping MPO & EffectiveHubbardHamiltonian compiler
# ---------------------------------------------------------------------------


# Operators on a < b of the hops c_a^dag c_b and c_b^dag c_a, down and up.
_FORWARD_HOPS = (("c_dn_dag_F", "c_dn"), ("c_up_dag_F", "c_up"))
_BACKWARD_HOPS = (("F_c_dn", "c_dn_dag"), ("F_c_up", "c_up_dag"))


def _spinful_hops(t: np.ndarray) -> Iterator[tuple[int, int, Any, int, np.ndarray, np.ndarray]]:
    r"""Split $\sum_{i \ne j, \sigma} t_{ij} c_{i\sigma}^\dagger c_{j\sigma}$ into pairs of local operators.

    Yields `(a, b, coeff, direction, op_a, op_b)` with `a < b`, the parity on the sites between them,
    and `direction` 1 for $c_a^\dagger c_b$ or -1 for $c_b^\dagger c_a$.
    """
    N = t.shape[0]
    for a in range(N):
        for b in range(a + 1, N):
            for coeff, direction, hops in ((t[a, b], 1, _FORWARD_HOPS), (t[b, a], -1, _BACKWARD_HOPS)):
                if abs(coeff) > 1e-14:
                    for name_a, name_b in hops:
                        yield a, b, coeff, direction, _SPINFUL_OPS[name_a], _SPINFUL_OPS[name_b]


def _peierls_hopping_mpo(t: np.ndarray, omega: np.ndarray) -> Any | None:
    r"""Exact MPO, with one bond state per hop, of $\sum_{a \ne b,\sigma} t_{ab} e^{i(\mathbf{e}_a-\mathbf{e}_b)^{\mathsf{T}}\omega \mathbf{n}} c_{a\sigma}^\dagger c_{b\sigma}$."""
    hops = list(_spinful_hops(t))
    if not hops:
        return None
    charge = np.array([0.0, 1.0, 1.0, 2.0])
    rows = []
    for k in range(t.shape[0]):
        factors = []
        for a, b, coeff, direction, op_a, op_b in hops:
            if k == a:
                op = coeff * op_a
            elif k == b:
                op = op_b
            else:
                op = _SPINFUL_OPS["F" if a < k < b else "I"]
            phase = np.exp(1j * direction * (omega[a, k] - omega[b, k]) * charge)
            factors.append(phase[:, None] * op)
        rows.append(np.stack(factors))

    return _require_quimb().MatrixProductOperator(_diagonal_bonds(rows), shape="lrud")


def _effective_hubbard_builder(
    H_eff: EffectiveHubbardHamiltonian,
    site_order: Sequence[int] | None,
    *,
    hopping_only: bool = False,
) -> _FSMBuilder:
    """Automaton of `H_eff` with the physical site `site_order[p]` at position `p`."""
    N = H_eff.n_sites
    if N < 2:
        raise ValueError(f"The MPO of an EffectiveHubbardHamiltonian requires n_sites >= 2, got {N}.")
    builder = _FSMBuilder([SpinfulFermionSite()] * N, site_order)
    chain = np.asarray(builder.order)
    pairs = np.ix_(chain, chain)
    t = np.asarray(H_eff.t_mat)[pairs]

    if not hopping_only:
        n_tot, n_dbl = _SPINFUL_OPS["n_tot"], _SPINFUL_OPS["n_dbl"]
        h = np.asarray(H_eff.h_n, dtype=np.float64)[chain] + np.real(np.diag(t))
        U = np.asarray(H_eff.U_vec, dtype=np.float64)[chain]
        builder.add_constant(float(np.real(np.asarray(H_eff.const_shift))))
        for k in range(N):
            builder.add_local(k, h[k], n_tot)
            builder.add_local(k, U[k], n_dbl)
        builder.add_symmetric_bilinear(np.asarray(H_eff.V_nn)[pairs], range(N), [n_tot] * N)

    if H_eff.has_peierls_phases:
        hopping = _peierls_hopping_mpo(t, np.asarray(H_eff.peierls_omega, dtype=np.float64)[pairs])
        if hopping is not None:
            builder.extra_mpos.append(hopping)
    else:
        for a, b, coeff, _, op_a, op_b in _spinful_hops(t):
            builder.add_pair(a, b, coeff, op_a, op_b, fermionic_string=True)
    return builder


def build_effective_hubbard_mpo(
    H_eff: EffectiveHubbardHamiltonian,
    *,
    site_order: Sequence[int] | None = None,
    n_dn: int | None = None,
    n_up: int | None = None,
    penalty: float = 0.0,
    mpo_cutoff: float = 1e-16,
    max_bond: int | None = None,
    hopping_only: bool = False,
) -> Any:
    r"""Compile `EffectiveHubbardHamiltonian` into a compact compressed `quimb` `MatrixProductOperator`."""
    builder = _effective_hubbard_builder(H_eff, site_order, hopping_only=hopping_only)
    if penalty > 0.0 and not hopping_only:
        if n_dn is None or n_up is None:
            raise ValueError("penalty > 0 requires both n_dn and n_up.")
        builder.add_penalty("n_up", n_up, penalty)
        builder.add_penalty("n_dn", n_dn, penalty)
    return builder.assemble(cutoff=mpo_cutoff, max_bond=max_bond)


# ---------------------------------------------------------------------------
# General multi-statistics build_mpo compiler -> quimb.tensor.MatrixProductOperator
# ---------------------------------------------------------------------------


def _fermion_modes(builder: _FSMBuilder, positions: Sequence[int], n_modes: int) -> list[tuple[int, str]]:
    """Position and spin suffix of `n_modes` fermion modes on the sites at `positions`, down before up."""
    kinds = {builder.sites[p].kind for p in positions}
    if len(kinds) != 1:
        raise ValueError(f"A fermion term needs fermionic sites of one kind, got {sorted(kinds)}.")
    spins = ("_dn", "_up") if kinds == {"spinful_fermion"} else ("",)
    if n_modes != len(spins) * len(positions):
        raise ValueError(
            f"Expected {len(spins) * len(positions)} fermion modes on {len(positions)} sites, got {n_modes}."
        )
    return [(p, spin) for spin in spins for p in positions]


def _add_fermion_bilinear(
    builder: _FSMBuilder, M: np.ndarray, modes: list[tuple[int, str]], left: str, right: str
) -> None:
    r"""Add $\sum_{ij} M_{ij} A_i B_j$ with Jordan–Wigner strings.

    `left` and `right` select the ladder operators $A$ and $B$: `"_dag"` for $c^\dagger$ and `""` for $c$.
    """
    for i, (p, spin_i) in enumerate(modes):
        for j, (q, spin_j) in enumerate(modes):
            if not _is_nonzero(M[i, j], tol=1e-14):
                continue
            A, B = f"c{spin_i}{left}", f"c{spin_j}{right}"
            if p == q:
                builder.add_local(p, M[i, j], builder.op(p, A) @ builder.op(p, B))
            elif p < q:
                builder.add_pair(
                    p, q, M[i, j], builder.op(p, f"{A}_F"), builder.op(q, B), fermionic_string=True
                )
            else:
                builder.add_pair(
                    q, p, M[i, j], builder.op(q, f"F_{B}"), builder.op(p, A), fermionic_string=True
                )


def _add_operator(builder: _FSMBuilder, op: Any, scale: Any = 1.0) -> None:
    """Add `scale` times an `OperatorSum`, or times anything that converts to one."""
    op = to_operator_sum(op)
    builder.add_constant(np.asarray(op.constant) * scale)
    for word in op.terms:
        _add_operator_word(builder, word, scale)


def _single_site_terms(builder: _FSMBuilder, op: Any) -> list[Term]:
    """The terms of `op`, a sum over single sites, on the chain of `builder`."""
    part = _FSMBuilder([builder.sites[p] for p in builder.position], builder.order)
    _add_operator(part, op)
    if part.channels or part.extra_mpos:
        raise ValueError("build_mpo needs factors of a product word that are sums over single sites.")
    return [(p, coeff, matrix) for p, terms in enumerate(part.local_terms) for coeff, matrix in terms]


def _add_operator_word(builder: _FSMBuilder, word: OperatorWord, scale: Any = 1.0) -> None:
    """Add `scale` times a single `OperatorWord`."""
    kind = word.kind
    if word.twist is not None:
        raise ValueError(f"Twisted OperatorWord ({kind!r}) is not supported by build_mpo.")
    coeff = np.asarray(word.coeff) * np.asarray(scale)

    bosons = builder.positions(lambda site: site.kind == "boson")
    fermions = builder.positions(lambda site: site.fermionic)
    spinful = builder.positions(lambda site: site.kind == "spinful_fermion")

    def require(*shape: int) -> None:
        if coeff.shape != shape:
            raise ValueError(f"The coefficient of {kind} has shape {coeff.shape}, but the sites need {shape}.")

    def densities(n_columns: int) -> list[tuple[int, np.ndarray]]:
        """Densities that the columns of a coefficient act on: per site, or down before up."""
        if n_columns == len(fermions):
            names = ("n_tot",)
        elif n_columns == 2 * len(fermions) and fermions == spinful:
            names = ("n_dn", "n_up")
        else:
            raise ValueError(
                f"{kind} has {n_columns} fermion columns, incompatible with {len(fermions)} fermion sites."
            )
        return [(p, builder.op(p, name)) for name in names for p in fermions]

    if kind == "factor":
        _add_operator(builder, word.aux["word"], coeff)

    elif kind == "product":
        factors = [factor for factor in word.aux if factor is not None]
        if len(factors) == 1:
            _add_operator(builder, factors[0], coeff)
        elif len(factors) == 2:
            builder.add_product_of_sums(coeff, *(_single_site_terms(builder, f) for f in factors))
        else:
            raise ValueError(f"build_mpo supports product words of one or two factors, got {len(factors)}.")

    elif kind == "constant":
        builder.add_constant(coeff)

    elif kind == "fermion_hopping":
        if spinful and len(coeff) == len(fermions):
            coeff = np.kron(np.eye(2), coeff)
        modes = _fermion_modes(builder, fermions, len(coeff))
        _add_fermion_bilinear(builder, coeff, modes, "_dag", "")

    elif kind == "fermion_pairing":
        modes = _fermion_modes(builder, fermions, len(coeff))
        _add_fermion_bilinear(builder, 0.5 * coeff, modes, "_dag", "_dag")
        _add_fermion_bilinear(builder, 0.5 * coeff.conj().T, modes, "", "")

    elif kind == "fermion_nambu":
        M = len(coeff) // 2
        modes = _fermion_modes(builder, fermions, M)
        builder.add_constant(0.5 * np.trace(coeff[M:, M:]))
        normal = 0.5 * (coeff[:M, :M] - coeff[M:, M:].T)
        _add_fermion_bilinear(builder, normal, modes, "_dag", "")
        _add_fermion_bilinear(builder, 0.5 * coeff[:M, M:], modes, "_dag", "_dag")
        _add_fermion_bilinear(builder, 0.5 * coeff[M:, :M], modes, "", "")

    elif kind == "hubbard_onsite":
        for p, U in zip(spinful, np.broadcast_to(coeff, len(spinful)), strict=True):
            builder.add_local(p, U, builder.op(p, "n_dbl"))

    elif kind == "fermion_density_density":
        V = 0.5 * (coeff + coeff.T)
        columns = densities(len(V))
        if len(V) == len(fermions):
            builder.add_symmetric_bilinear(V, *zip(*columns, strict=True))
        else:
            for r, (p, n_r) in enumerate(columns):
                for s, (q, n_s) in enumerate(columns):
                    builder.add_pair(p, q, 0.5 * V[r, s], n_r, n_s)
        if word.aux is not None:
            offset = np.asarray(word.aux)
            for (p, n_r), field in zip(columns, V @ offset, strict=True):
                builder.add_local(p, field, n_r)
            builder.add_constant(0.5 * offset @ V @ offset)

    elif kind == "fermion_spin_exchange":
        require(len(spinful), len(spinful))
        J = 0.5 * (coeff + coeff.T)
        for i, p in enumerate(spinful):
            for j, q in enumerate(spinful):
                for weight, left, right in ((0.5, "Sz", "Sz"), (0.25, "Sp", "Sm"), (0.25, "Sm", "Sp")):
                    builder.add_pair(p, q, weight * J[i, j], builder.op(p, left), builder.op(q, right))

    elif kind == "boson_hopping":
        require(len(bosons), len(bosons))
        for i, p in enumerate(bosons):
            for j, q in enumerate(bosons):
                builder.add_pair(p, q, coeff[i, j], builder.op(p, "a_dag"), builder.op(q, "a"))

    elif kind == "boson_quadrature":
        require(2 * len(bosons), 2 * len(bosons))
        quadratures = [(p, builder.op(p, name)) for name in ("x", "p") for p in bosons]
        for r, (p, R_r) in enumerate(quadratures):
            for s, (q, R_s) in enumerate(quadratures):
                builder.add_pair(p, q, 0.25 * coeff[r, s], R_r, R_s)

    elif kind == "boson_quadrature_linear":
        require(2 * len(bosons))
        quadratures = [(p, name) for name in ("x", "p") for p in bosons]
        for (p, name), f in zip(quadratures, coeff, strict=True):
            builder.add_local(p, f, builder.op(p, name))

    elif kind == "boson_creation":
        require(len(bosons))
        for p, g in zip(bosons, coeff, strict=True):
            builder.add_local(p, g, builder.op(p, "a_dag"))
            builder.add_local(p, np.conj(g), builder.op(p, "a"))

    elif kind == "boson_quartic_diag":
        for p, U in zip(bosons, np.broadcast_to(coeff, len(bosons)), strict=True):
            builder.add_local(p, 0.5 * U, builder.op(p, "n_pair"))

    elif kind in ("boson_quartic_normal", "boson_density_density"):
        require(len(bosons), len(bosons))
        n_ops = [builder.op(p, "n") for p in bosons]
        builder.add_symmetric_bilinear(coeff, bosons, n_ops)
        if kind == "boson_quartic_normal":
            for p, n, W in zip(bosons, n_ops, np.diag(coeff), strict=True):
                builder.add_local(p, -0.5 * W, n)

    elif kind == "bose_fermi_density":
        require(len(bosons), coeff.shape[1])
        columns = densities(coeff.shape[1])
        for p, row in zip(bosons, coeff, strict=True):
            for (q, density), G in zip(columns, row, strict=True):
                builder.add_pair(p, q, G, builder.op(p, "x"), density)

    elif kind == "local_product":
        spins = builder.positions(lambda site: site.kind == "spin")
        for c, row, matrices in zip(coeff, np.asarray(word.sites), np.asarray(word.ops), strict=True):
            factors = [(spins[i], matrix) for i, matrix in zip(row, matrices, strict=True)]
            if len(factors) == 1:
                builder.add_local(factors[0][0], c, factors[0][1])
            elif len(factors) == 2:
                (p, A), (q, B) = factors
                builder.add_pair(p, q, c, A, B)
            else:
                builder.add_product(c, factors)

    else:
        raise ValueError(f"Unsupported OperatorWord kind {kind!r} in build_mpo.")


def build_mpo(
    op: Any,
    sites: Sequence[LocalSite],
    *,
    site_order: Sequence[int] | None = None,
    mpo_cutoff: float = 1e-16,
    max_bond: int | None = None,
    penalty_terms: Sequence[tuple[Any, ...]] | None = None,
) -> Any:
    r"""Compile any supported gaussianx Hamiltonian or `OperatorSum` directly into a compressed `quimb` `MatrixProductOperator`.

    Supported operators:

    - `EffectiveHubbardHamiltonian` (including low-rank $V_{nn}$ and density-dependent `peierls_omega`)
    - `Hubbard` (`SpinfulFermionSite`)
    - `QuadraticFermion` (`SpinlessFermionSite` or `SpinfulFermionSite`, normal + BdG)
    - `BoseHubbard`, `Harmonic`, `BosePolaronRecoil` (`BosonSite`)
    - `SpinHamiltonian` (`SpinSite`)
    - `DensityPhonon` (heterogeneous fermion + boson chains in any site layout)
    - `OperatorSum` / `OperatorWord` across fermionic, bosonic, spin, and coupled sectors, and any
      Hamiltonian with `to_operator_sum`, such as `SpinBosonSystem`

    A word numbers the sites of its own kind in physical order, as `gaussianx.fock` does, so one
    `OperatorSum` serves every layout of a chain of fermions, bosons and spins.

    Parameters
    ----------
    op : Hamiltonian, OperatorSum, OperatorWord, or EffectiveHubbardHamiltonian
        Hamiltonian or observable to compile.
    sites : Sequence[LocalSite]
        Local Hilbert spaces in physical site order (length `N`).
    site_order : Sequence[int] or None, optional
        Permutation mapping MPS chain position `p` to physical site `site_order[p]`.
    mpo_cutoff : float, optional
        Compression of the MPO: the squares of the dropped singular values add up to at most this
        fraction of the total (default `1e-16`; `0.0` disables compression). Strong terms such as a
        number penalty raise the total and can hide weak long-range couplings: with a penalty of 20,
        the value `1e-12` changed the energy of a 12-site Holstein chain by $10^{-7} t$.
    max_bond : int or None, optional
        Optional maximum MPO bond dimension during compression.
    penalty_terms : Sequence of `(op_name, target, strength)` or `(op_name, target, strength, site_indices)`, optional
        Optional quadratic conservation penalties $\Lambda (\sum_k O_k - N_0)^2$.
    """
    sites = tuple(sites)
    if not sites:
        raise ValueError("build_mpo requires at least one LocalSite.")
    builder = _FSMBuilder(sites, site_order)

    if isinstance(op, EffectiveHubbardHamiltonian):
        if not all(isinstance(s, SpinfulFermionSite) for s in sites):
            raise TypeError("EffectiveHubbardHamiltonian requires SpinfulFermionSite sites.")
        builder = _effective_hubbard_builder(op, site_order)

    elif isinstance(op, SpinHamiltonian):
        if not all(isinstance(s, SpinSite) for s in sites):
            raise TypeError("SpinHamiltonian requires all sites to be SpinSite.")
        if len(op.h) != len(sites):
            raise ValueError(f"SpinHamiltonian has {len(op.h)} sites, but {len(sites)} were given.")
        chain = np.asarray(builder.order)
        J = np.asarray(op.J)[np.ix_(chain, chain)]
        # The matrices are S^x, Im S^y and S^z, with S^y = i Im S^y, so a real Hamiltonian has a real MPO.
        phase = np.array([1.0, 1j, 1.0])
        J = 0.5 * (J + J.transpose(1, 0, 3, 2)) * phase[:, None] * phase
        h = np.asarray(op.h)[chain] * phase
        spins = []
        for k, site in enumerate(builder.sites):
            factor = (2.0 if op.pauli else 1.0) / (2.0 if site.pauli else 1.0)
            matrices = (builder.op(k, "Sx"), builder.op(k, "Sy").imag, builder.op(k, "Sz"))
            spins.append([factor * matrix for matrix in matrices])
        for i, a in np.argwhere(h):
            builder.add_local(i, -h[i, a], spins[i][a])
        for i, j, a, b in np.argwhere(J):
            if i < j:
                builder.add_pair(i, j, -J[i, j, a, b], spins[i][a], spins[j][b])

    else:
        if isinstance(op, Hubbard):
            if not all(isinstance(s, SpinfulFermionSite) for s in sites):
                raise TypeError("Hubbard requires SpinfulFermionSite sites.")
        elif isinstance(op, (BoseHubbard, Harmonic, BosePolaronRecoil)):
            if not all(isinstance(s, BosonSite) for s in sites):
                raise TypeError(f"{type(op).__name__} requires all sites to be BosonSite.")
        elif isinstance(op, DensityPhonon):
            has_b = any(s.kind == "boson" for s in sites)
            has_f = any(s.fermionic for s in sites)
            if not has_b or not has_f:
                raise TypeError(
                    "DensityPhonon requires both fermionic and bosonic LocalSite entries."
                )

        with jax.enable_x64():
            _add_operator(builder, op)

    for term in penalty_terms or ():
        if len(term) not in (3, 4):
            raise ValueError(f"Invalid penalty term tuple {term!r}.")
        name, target, strength, *sites_of_term = term
        positions = [builder.position[int(i)] for i in sites_of_term[0]] if sites_of_term else None
        builder.add_penalty(name, target, strength, site_indices=positions)

    return builder.assemble(cutoff=mpo_cutoff, max_bond=max_bond)


__all__ = [
    "build_effective_hubbard_mpo",
    "build_mpo",
    "exact_ket_to_mps",
    "mps_to_exact_ket",
    "normalize_site_order",
    "product_state_mps",
    "random_mps",
    "random_sector_mps",
    "random_spinless_sector_mps",
    "snake_order_2d",
    "transpose_mpo_phys",
]
