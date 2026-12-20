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

from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np

from ..operator.bose_hubbard import BoseHubbard, BosePolaronRecoil
from ..operator.coupled import DensityPhonon
from ..operator.hubbard import Hubbard
from ..operator.quadratic import Harmonic, QuadraticFermion
from ..operator.spin import SpinHamiltonian
from ..operator.terms import OperatorSum, OperatorWord
from ..vqs.exact_sector import ExactKet, SpinSectorSpace
from ..vqs.matter_backend import EffectiveHubbardHamiltonian
from .sites import (
    _SPINFUL_OPS,
    BosonSite,
    LocalSite,
    SpinSite,
    SpinfulFermionSite,
    SpinlessFermionSite,
)

# ---------------------------------------------------------------------------
# Single-source-of-truth backward-compatible spinful operator aliases
# Basis: |0>, c_up†|0>, c_dn†|0>, c_up† c_dn†|0>
# ---------------------------------------------------------------------------

I4 = _SPINFUL_OPS["I"]
F_PARITY = _SPINFUL_OPS["F"]
C_UP_DAG = _SPINFUL_OPS["c_up_dag"]
C_UP = _SPINFUL_OPS["c_up"]
C_DN_DAG = _SPINFUL_OPS["c_dn_dag"]
C_DN = _SPINFUL_OPS["c_dn"]
C_UP_DAG_F = _SPINFUL_OPS["c_up_dag_F"]
F_C_UP = _SPINFUL_OPS["F_c_up"]
C_DN_DAG_F = _SPINFUL_OPS["c_dn_dag_F"]
F_C_DN = _SPINFUL_OPS["F_c_dn"]
C_DN_F = _SPINFUL_OPS["c_dn_F"]
C_UP_F = _SPINFUL_OPS["c_up_F"]
N_UP = _SPINFUL_OPS["n_up"]
N_DN = _SPINFUL_OPS["n_dn"]
N_TOT = _SPINFUL_OPS["n_tot"]
N_DBL = _SPINFUL_OPS["n_dbl"]
PAIR_S_DAG = _SPINFUL_OPS["pair_s_dag"]
PAIR_S = _SPINFUL_OPS["pair_s"]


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
    split_opts: dict[str, Any] = {"cutoff": cutoff}
    if max_bond is not None:
        split_opts["max_bond"] = int(max_bond)
    mps = qtn.MatrixProductState.from_dense(dense, dims=[4] * N, **split_opts)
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
    qtn = _require_quimb()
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
    vecs = [v.astype(np_dtype) for v in vecs]

    if N == 1:
        v0 = vecs[0]
        nrm = float(np.linalg.norm(v0))
        if nrm > 0.0:
            v0 = v0 / nrm
        return qtn.MatrixProductState([v0], shape="lrp")

    arrays: list[np.ndarray] = []
    for k, v in enumerate(vecs):
        if k == 0 or k == N - 1:
            arrays.append(v[None, :])  # (1, d_k)
        else:
            arrays.append(v[None, None, :])  # (1, 1, d_k)

    mps = qtn.MatrixProductState(arrays, shape="lrp")
    mps.canonicalize(0, inplace=True)
    nrm = float(np.real(mps.norm()))
    if nrm > 0.0:
        mps[0].modify(data=mps[0].data / nrm)
    return mps


def _superpose_configs_mps(
    configs: Sequence[tuple[int, ...]],
    local_dim: int,
    *,
    is_complex: bool,
    rng: np.random.Generator,
) -> Any:
    """Assemble a normalized direct-sum `quimb` MPS over basis configurations `configs`."""
    qtn = _require_quimb()
    M = len(configs)
    N = len(configs[0])
    dtype = np.complex128 if is_complex else np.float64
    weights = (rng.normal(size=M) + 1j * rng.normal(size=M)) if is_complex else rng.normal(size=M)
    weights = weights / np.linalg.norm(weights)

    if N == 1:
        v = np.zeros((local_dim,), dtype=dtype)
        for m, cfg in enumerate(configs):
            v[cfg[0]] += weights[m]
        v = v / np.linalg.norm(v)
        return qtn.MatrixProductState([v], shape="lrp")

    arrays: list[np.ndarray] = []
    for k in range(N):
        if k == 0:
            W = np.zeros((M, local_dim), dtype=dtype)
            for m, cfg in enumerate(configs):
                W[m, cfg[0]] = weights[m]
        elif k == N - 1:
            W = np.zeros((M, local_dim), dtype=dtype)
            for m, cfg in enumerate(configs):
                W[m, cfg[k]] = 1.0
        else:
            W = np.zeros((M, M, local_dim), dtype=dtype)
            for m, cfg in enumerate(configs):
                W[m, m, cfg[k]] = 1.0
        arrays.append(W)

    mps = qtn.MatrixProductState(arrays, shape="lrp")
    mps.canonicalize(0, inplace=True)
    nrm = float(np.real(mps.norm()))
    if nrm > 0.0:
        mps[0].modify(data=mps[0].data / nrm)
    return mps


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

    configs_set: list[tuple[int, ...]] = []
    even = list(range(0, N, 2))
    odd = list(range(1, N, 2))
    even_first = even + odd
    odd_first = odd + even
    for cfg in (
        _encode(odd_first[:n_dn], even_first[:n_up]),
        _encode(even_first[:n_dn], odd_first[:n_up]),
        _encode(even_first[:n_dn], even_first[:n_up]),
        _encode(odd_first[:n_dn], odd_first[:n_up]),
    ):
        if cfg not in configs_set:
            configs_set.append(cfg)
    for _ in range(max(0, int(bond_dim) - 4)):
        dn_r = rng.choice(N, size=n_dn, replace=False) if n_dn > 0 else []
        up_r = rng.choice(N, size=n_up, replace=False) if n_up > 0 else []
        cfg = _encode(dn_r, up_r)
        if cfg not in configs_set:
            configs_set.append(cfg)

    return _superpose_configs_mps(configs_set, 4, is_complex=is_complex, rng=rng)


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

    configs: list[tuple[int, ...]] = []
    even = list(range(0, N, 2))
    odd = list(range(1, N, 2))
    for cfg in (_encode((even + odd)[:n_particles]), _encode((odd + even)[:n_particles])):
        if cfg not in configs:
            configs.append(cfg)
    for _ in range(max(0, int(bond_dim) - 2)):
        r = rng.choice(N, size=n_particles, replace=False) if n_particles > 0 else []
        cfg = _encode(r)
        if cfg not in configs:
            configs.append(cfg)

    return _superpose_configs_mps(configs, 2, is_complex=is_complex, rng=rng)


def random_mps(
    sites: Sequence[LocalSite | int],
    *,
    bond_dim: int = 8,
    is_complex: bool = False,
    seed: int = 42,
) -> Any:
    """Build a normalized canonical random `quimb` MPS for homogeneous or heterogeneous local dimensions."""
    qtn = _require_quimb()
    dims = _extract_dims(sites)
    N = len(dims)
    if N < 1:
        raise ValueError("random_mps requires at least one site.")
    rng = np.random.default_rng(seed)

    if N == 1:
        v = rng.normal(size=(dims[0],)) + (1j * rng.normal(size=(dims[0],)) if is_complex else 0.0)
        v = v / np.linalg.norm(v)
        return qtn.MatrixProductState([v], shape="lrp")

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
    arrays: list[np.ndarray] = []
    for k in range(N):
        if k == 0:
            shape: tuple[int, ...] = (chis[1], dims[0])
        elif k == N - 1:
            shape = (chis[N - 1], dims[N - 1])
        else:
            shape = (chis[k], chis[k + 1], dims[k])
        arr = (
            rng.normal(size=shape) + 1j * rng.normal(size=shape)
            if is_complex
            else rng.normal(size=shape)
        )
        arrays.append(arr * 2.0 ** -shifts[k])

    mps = qtn.MatrixProductState(arrays, shape="lrp")
    mps.canonicalize(0, inplace=True)
    nrm = float(np.real(mps.norm()))
    if nrm > 0.0:
        mps[0].modify(data=mps[0].data / nrm)
    return mps


# ---------------------------------------------------------------------------
# Generic Finite-State-Automaton (FSM) -> quimb MatrixProductOperator compiler
# ---------------------------------------------------------------------------


def _is_nonzero(val: Any, tol: float = 1e-15) -> bool:
    arr = np.asarray(val)
    return bool(arr.size > 0 and float(np.max(np.abs(arr))) > tol)


def _is_complex_val(val: Any) -> bool:
    arr = np.asarray(val)
    return bool(np.iscomplexobj(arr) and float(np.max(np.abs(np.imag(arr)))) > 1e-15)


class _FSMBuilder:
    """Generic finite-state-automaton MPO builder emitting `quimb.tensor.MatrixProductOperator`."""

    def __init__(self, sites: Sequence[LocalSite]) -> None:
        self.sites: tuple[LocalSite, ...] = tuple(sites)
        self.N: int = len(self.sites)
        self.use_complex: bool = False
        self.local_terms: list[list[tuple[Any, np.ndarray]]] = [[] for _ in range(self.N)]
        # Channel key: (a, op_tag, use_parity) -> (op_a, list of (b, coeff, op_b))
        self.pair_channels: dict[
            tuple[int, str, bool], tuple[np.ndarray, list[tuple[int, Any, np.ndarray]]]
        ] = {}
        # Low-rank symmetric channels: (a_min, a_max, left_entries, right_entries)
        self.low_rank: list[
            tuple[int, int, list[tuple[int, float, np.ndarray]], list[tuple[int, float, np.ndarray]]]
        ] = []
        self.extra_mpos: list[Any] = []
        self.op_tags: dict[tuple[str, tuple[int, ...], bytes], str] = {}

    def _register_val(self, val: Any) -> None:
        if _is_complex_val(val):
            self.use_complex = True

    def add_constant(self, coeff: Any) -> None:
        if not _is_nonzero(coeff):
            return
        self._register_val(coeff)
        c_per = complex(np.asarray(coeff).item()) / float(self.N)
        for k in range(self.N):
            self.local_terms[k].append((c_per, np.asarray(self.sites[k].op("I"))))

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
        left_tag: str | None = None,
    ) -> None:
        if not _is_nonzero(coeff):
            return
        op_a_np = np.asarray(op_a)
        op_b_np = np.asarray(op_b)
        if a == b:
            self.add_local(a, coeff, op_a_np @ op_b_np)
            return
        if a > b:
            raise ValueError(f"add_pair expects a < b, got a={a}, b={b}.")
        self._register_val(coeff)
        self._register_val(op_a_np)
        self._register_val(op_b_np)
        tag = left_tag if left_tag is not None else f"mat_{id(op_a)}_{len(self.pair_channels)}"
        key = (a, tag, fermionic_string)
        if key not in self.pair_channels:
            self.pair_channels[key] = (op_a_np, [])
        self.pair_channels[key][1].append((b, coeff, op_b_np))

    def op_tag(self, op: np.ndarray) -> str:
        """Name a left operator by its value, so that pairs opening with it share a channel."""
        key = (op.dtype.str, op.shape, op.tobytes())
        return self.op_tags.setdefault(key, f"op_{len(self.op_tags)}")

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
        mats = [np.asarray(s.op("I"), dtype=coeff.dtype) for s in self.sites]
        for (k, _), op in zip(factors, ops, strict=True):
            mats[k] = mats[k] @ op
        mats[0] = coeff * mats[0]
        if self.N > 1:
            mats = [mats[0][None], *(m[None, None] for m in mats[1:-1]), mats[-1][None]]
        self.extra_mpos.append(qtn.MatrixProductOperator(mats, shape="lrud"))

    def add_symmetric_bilinear(
        self,
        V: Any,
        positions: Sequence[int],
        ops_per_pos: Sequence[Any],
        *,
        include_diag: bool = True,
    ) -> None:
        r"""Add $\frac{1}{2} \sum_{r, s} V_{rs} O_{p_r} O_{p_s}$ (eigendecomposed off-diagonals)."""
        M = len(positions)
        if M == 0 or not _is_nonzero(V, tol=1e-14):
            return
        V_np = np.asarray(V, dtype=np.float64)
        V_sym = 0.5 * (V_np + V_np.T)
        ops_np = [np.asarray(o) for o in ops_per_pos]
        for o in ops_np:
            self._register_val(o)

        if include_diag:
            for r in range(M):
                v_rr = 0.5 * float(V_sym[r, r])
                if abs(v_rr) > 1e-15:
                    self.add_local(positions[r], v_rr, ops_np[r] @ ops_np[r])

        if M < 2:
            return

        # Eigendecompose FULL V_sym (without zeroing diagonal!) for low-rank MPO channels
        v_norm = float(np.max(np.abs(V_sym)))
        if v_norm <= 1e-14:
            return
        evals, evecs = np.linalg.eigh(V_sym)
        thresh = 1e-14 * max(1.0, v_norm)
        for alpha in range(M):
            lam = float(evals[alpha])
            if abs(lam) <= thresh:
                continue
            u = evecs[:, alpha]
            nz_pairs = [
                (positions[r], float(u[r]), ops_np[r])
                for r in range(M)
                if abs(float(u[r])) > 1e-14
            ]
            if len(nz_pairs) < 2:
                continue
            nz_pairs.sort(key=lambda x: x[0])
            a_min = nz_pairs[0][0]
            a_max = nz_pairs[-1][0]
            s_abs = float(np.sqrt(abs(lam)))
            sgn = 1.0 if lam > 0.0 else -1.0
            left_entries = [(pos, (sgn * s_abs) * val, op) for pos, val, op in nz_pairs]
            right_entries = [(pos, s_abs * val, op) for pos, val, op in nz_pairs]
            self.low_rank.append((a_min, a_max, left_entries, right_entries))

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
                op_k = np.asarray(self.sites[k].op(op_name))
                active.append((k, op_k))
            except KeyError:
                continue
        if not active:
            return

        self.add_constant(lam * (t0 * t0))
        for k, op_k in active:
            self.add_local(k, lam, op_k @ op_k - (2.0 * t0) * op_k)
        if len(active) >= 2:
            active.sort(key=lambda x: x[0])
            a_min, a_max = active[0][0], active[-1][0]
            left_entries = [(k, 1.0, op_k) for k, op_k in active]
            right_entries = [(k, 2.0 * lam, op_k) for k, op_k in active]
            self.low_rank.append((a_min, a_max, left_entries, right_entries))

    def assemble(self, *, cutoff: float = 1e-12, max_bond: int | None = None) -> Any:
        """Assemble FSM into a `quimb.tensor.MatrixProductOperator` and compress via `quimb`."""
        qtn = _require_quimb()
        N = self.N
        np_dtype = np.complex128 if self.use_complex else np.float64

        def _to_np(x: Any) -> np.ndarray:
            a = np.asarray(x)
            if not self.use_complex and np.iscomplexobj(a):
                a = np.real(a)
            return a.astype(np_dtype, copy=False)

        if N == 1:
            d0 = self.sites[0].dim
            H0 = np.zeros((d0, d0), dtype=np_dtype)
            for c, op in self.local_terms[0]:
                H0 += _to_np(c) * _to_np(op)
            mpo = qtn.MatrixProductOperator([H0], shape="lrud")
            for ex in self.extra_mpos:
                mpo = mpo + ex
            return mpo

        pair_meta: list[
            tuple[tuple[int, str, bool], int, int, np.ndarray, list[tuple[int, Any, np.ndarray]]]
        ] = []
        for key, (op_a, targets) in self.pair_channels.items():
            a, _, _ = key
            b_max = max(b for b, _, _ in targets)
            pair_meta.append((key, a, b_max, op_a, targets))

        bond_states: list[list[tuple[Any, ...]]] = []
        for k in range(N - 1):
            st: list[tuple[Any, ...]] = [("start",), ("end",)]
            for idx, (a_min, a_max, _, _) in enumerate(self.low_rank):
                if a_min <= k < a_max:
                    st.append(("lr", idx))
            for key, a, b_max, _, _ in pair_meta:
                if a <= k < b_max:
                    st.append(("pair", key))
            bond_states.append(st)

        lr_left_at: list[list[tuple[int, float, np.ndarray]]] = [[] for _ in range(N)]
        lr_right_at: list[list[tuple[int, float, np.ndarray]]] = [[] for _ in range(N)]
        for idx, (_, _, l_ent, r_ent) in enumerate(self.low_rank):
            for pos, coeff, op in l_ent:
                lr_left_at[pos].append((idx, coeff, op))
            for pos, coeff, op in r_ent:
                lr_right_at[pos].append((idx, coeff, op))

        pair_open_at: list[list[tuple[tuple[int, str, bool], np.ndarray]]] = [[] for _ in range(N)]
        pair_close_at: list[list[tuple[tuple[int, str, bool], Any, np.ndarray]]] = [
            [] for _ in range(N)
        ]
        for key, a, _, op_a, targets in pair_meta:
            pair_open_at[a].append((key, op_a))
            for b, coeff, op_b in targets:
                pair_close_at[b].append((key, coeff, op_b))

        arrays: list[np.ndarray] = []
        for k in range(N):
            site_k = self.sites[k]
            d_k = site_k.dim
            left_st = [("start",)] if k == 0 else bond_states[k - 1]
            right_st = [("end",)] if k == N - 1 else bond_states[k]
            l_map = {s: idx for idx, s in enumerate(left_st)}
            r_map = {s: idx for idx, s in enumerate(right_st)}

            I_np = _to_np(site_k.op("I"))
            F_np = _to_np(site_k.parity())
            W_np = np.zeros((len(left_st), len(right_st), d_k, d_k), dtype=np_dtype)

            if ("start",) in l_map and ("start",) in r_map:
                W_np[l_map[("start",)], r_map[("start",)]] += I_np
            if ("end",) in l_map and ("end",) in r_map:
                W_np[l_map[("end",)], r_map[("end",)]] += I_np

            if ("start",) in l_map and ("end",) in r_map:
                li, ri = l_map[("start",)], r_map[("end",)]
                for c, op in self.local_terms[k]:
                    W_np[li, ri] += _to_np(c) * _to_np(op)

            for idx, coeff, op in lr_left_at[k]:
                tag = ("lr", idx)
                if ("start",) in l_map and tag in r_map:
                    W_np[l_map[("start",)], r_map[tag]] += _to_np(coeff) * _to_np(op)
            for s_tag, l_idx in l_map.items():
                if s_tag[0] == "lr" and s_tag in r_map:
                    W_np[l_idx, r_map[s_tag]] += I_np
            for idx, coeff, op in lr_right_at[k]:
                tag = ("lr", idx)
                if tag in l_map and ("end",) in r_map:
                    W_np[l_map[tag], r_map[("end",)]] += _to_np(coeff) * _to_np(op)

            for key, op_a in pair_open_at[k]:
                tag = ("pair", key)
                if ("start",) in l_map and tag in r_map:
                    W_np[l_map[("start",)], r_map[tag]] += _to_np(op_a)
            for s_tag, l_idx in l_map.items():
                if s_tag[0] == "pair" and s_tag in r_map:
                    use_par = s_tag[1][2]
                    W_np[l_idx, r_map[s_tag]] += F_np if use_par else I_np
            for key, coeff, op_b in pair_close_at[k]:
                tag = ("pair", key)
                if tag in l_map and ("end",) in r_map:
                    W_np[l_map[tag], r_map[("end",)]] += _to_np(coeff) * _to_np(op_b)

            if k == 0:
                arrays.append(W_np[0])  # (D_R, d, d)
            elif k == N - 1:
                arrays.append(W_np[:, 0])  # (D_L, d, d)
            else:
                arrays.append(W_np)  # (D_L, D_R, d, d)

        mpo = qtn.MatrixProductOperator(arrays, shape="lrud")
        for ex in self.extra_mpos:
            mpo = mpo + ex
        if cutoff > 0.0 or max_bond is not None:
            comp_opts: dict[str, Any] = {"cutoff": float(cutoff)}
            if max_bond is not None:
                comp_opts["max_bond"] = int(max_bond)
            mpo.compress(**comp_opts)
        return mpo


# ---------------------------------------------------------------------------
# Density-dependent Peierls hopping MPO & EffectiveHubbardHamiltonian compiler
# ---------------------------------------------------------------------------


def _build_peierls_bond_mpo(
    n_sites: int,
    t_ord: np.ndarray,
    omega_ord: np.ndarray,
    mpo_cutoff: float,
    max_bond: int | None = None,
) -> Any | None:
    r"""Build exact compressed `quimb` MPO for $\sum_{a \ne b,\sigma} t_{ab} e^{i(\mathbf{e}_a-\mathbf{e}_b)^{\mathsf{T}}\omega \mathbf{n}} c_{a\sigma}^\dagger c_{b\sigma}$."""
    qtn = _require_quimb()
    N = n_sites
    terms: list[tuple[int, int, complex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for a in range(N):
        for b in range(a + 1, N):
            tab = complex(t_ord[a, b])
            tba = complex(t_ord[b, a])
            if abs(tab) <= 1e-14 and abs(tba) <= 1e-14:
                continue
            theta = omega_ord[a, :] - omega_ord[b, :]  # (N,) real
            if abs(tab) > 1e-14:
                terms.append((a, b, tab, theta, C_UP_DAG_F, F_PARITY, C_UP))
                terms.append((a, b, tab, theta, C_DN_DAG_F, F_PARITY, C_DN))
            if abs(tba) > 1e-14:
                terms.append((a, b, tba, -theta, F_C_UP, F_PARITY, C_UP_DAG))
                terms.append((a, b, tba, -theta, F_C_DN, F_PARITY, C_DN_DAG))

    if not terms:
        return None

    M = len(terms)
    arrays: list[np.ndarray] = []
    for k in range(N):
        if k == 0 or k == N - 1:
            W = np.zeros((M, 4, 4), dtype=np.complex128)
        else:
            W = np.zeros((M, M, 4, 4), dtype=np.complex128)

        for m, (a, b, coeff, theta, op_a, op_mid, op_b) in enumerate(terms):
            th = float(theta[k])
            e1 = np.exp(1j * th)
            e2 = e1 * e1
            D_k = np.array([1.0, e1, e1, e2], dtype=np.complex128)
            if k == a:
                loc = (D_k[:, None] * op_a) * coeff
            elif k == b:
                loc = D_k[:, None] * op_b
            elif a < k < b:
                loc = np.diag(D_k * np.diag(op_mid))
            else:
                loc = np.diag(D_k)

            if k == 0 or k == N - 1:
                W[m, :, :] = loc
            else:
                W[m, m, :, :] = loc
        arrays.append(W)

    mpo = qtn.MatrixProductOperator(arrays, shape="lrud")
    if mpo_cutoff > 0.0 or max_bond is not None:
        comp_opts: dict[str, Any] = {"cutoff": float(mpo_cutoff)}
        if max_bond is not None:
            comp_opts["max_bond"] = int(max_bond)
        mpo.compress(**comp_opts)
    return mpo


def build_effective_hubbard_mpo(
    H_eff: EffectiveHubbardHamiltonian,
    *,
    site_order: Sequence[int] | None = None,
    n_dn: int | None = None,
    n_up: int | None = None,
    penalty: float = 0.0,
    mpo_cutoff: float = 1e-12,
    max_bond: int | None = None,
    hopping_only: bool = False,
) -> Any:
    r"""Compile `EffectiveHubbardHamiltonian` into a compact compressed `quimb` `MatrixProductOperator`."""
    qtn = _require_quimb()
    N = H_eff.n_sites
    if N < 2:
        raise ValueError(f"build_effective_hubbard_mpo requires n_sites >= 2, got {N}.")
    order = normalize_site_order(N, site_order)
    ord_arr = np.asarray(order, dtype=np.int64)
    sites = tuple(SpinfulFermionSite() for _ in range(N))

    t_ord = np.asarray(H_eff.t_mat)[np.ix_(ord_arr, ord_arr)]
    has_omega = (
        H_eff.peierls_omega is not None
        and float(np.max(np.abs(np.asarray(H_eff.peierls_omega)))) > 1e-14
    )
    omega_ord = (
        np.asarray(H_eff.peierls_omega, dtype=np.float64)[np.ix_(ord_arr, ord_arr)]
        if has_omega
        else None
    )

    if hopping_only and has_omega:
        assert omega_ord is not None
        peierls_mpo = _build_peierls_bond_mpo(
            N, t_ord.astype(np.complex128), omega_ord, mpo_cutoff, max_bond=max_bond
        )
        if peierls_mpo is not None:
            return peierls_mpo
        z_arrs = [np.zeros((1, 4, 4), dtype=np.complex128)]
        for _ in range(N - 2):
            z_arrs.append(np.zeros((1, 1, 4, 4), dtype=np.complex128))
        z_arrs.append(np.zeros((1, 4, 4), dtype=np.complex128))
        return qtn.MatrixProductOperator(z_arrs, shape="lrud")

    builder = _FSMBuilder(sites)

    if not hopping_only:
        U_ord = np.asarray(H_eff.U_vec, dtype=np.float64)[ord_arr]
        h_ord = np.asarray(H_eff.h_n, dtype=np.float64)[ord_arr]
        V_raw = np.asarray(H_eff.V_nn, dtype=np.float64)[np.ix_(ord_arr, ord_arr)]
        V_ord = 0.5 * (V_raw + V_raw.T)
        t_diag = np.real(np.diag(t_ord))

        builder.add_constant(float(np.real(np.asarray(H_eff.const_shift))))
        for k in range(N):
            builder.add_local(k, h_ord[k] + t_diag[k], N_TOT)
            builder.add_local(k, U_ord[k], N_DBL)
        builder.add_symmetric_bilinear(V_ord, list(range(N)), [N_TOT] * N, include_diag=True)

        pen = float(penalty)
        if pen > 0.0:
            if n_dn is None or n_up is None:
                raise ValueError("penalty > 0 requires both n_dn and n_up.")
            builder.add_penalty("n_up", float(n_up), pen)
            builder.add_penalty("n_dn", float(n_dn), pen)

    if not has_omega:
        for a in range(N):
            for b in range(a + 1, N):
                tab = t_ord[a, b]
                tba = t_ord[b, a]
                if abs(tab) > 1e-14:
                    builder.add_pair(
                        a, b, tab, C_UP_DAG_F, C_UP, fermionic_string=True, left_tag="cdag_up"
                    )
                    builder.add_pair(
                        a, b, tab, C_DN_DAG_F, C_DN, fermionic_string=True, left_tag="cdag_dn"
                    )
                if abs(tba) > 1e-14:
                    builder.add_pair(
                        a, b, tba, F_C_UP, C_UP_DAG, fermionic_string=True, left_tag="c_up"
                    )
                    builder.add_pair(
                        a, b, tba, F_C_DN, C_DN_DAG, fermionic_string=True, left_tag="c_dn"
                    )
    else:
        assert omega_ord is not None
        peierls_mpo = _build_peierls_bond_mpo(
            N, t_ord.astype(np.complex128), omega_ord, mpo_cutoff, max_bond=max_bond
        )
        if peierls_mpo is not None:
            builder.extra_mpos.append(peierls_mpo)

    return builder.assemble(cutoff=mpo_cutoff, max_bond=max_bond)


# ---------------------------------------------------------------------------
# General multi-statistics build_mpo compiler -> quimb.tensor.MatrixProductOperator
# ---------------------------------------------------------------------------


def _add_fermion_mode_pair(
    builder: _FSMBuilder,
    pos_a: int,
    op_a_kind: str,
    pos_b: int,
    op_b_kind: str,
    coeff: Any,
) -> None:
    """Add exact Jordan–Wigner fermion bilinear `coeff * O_{pos_a} O_{pos_b}`."""
    if not _is_nonzero(coeff, tol=1e-14):
        return
    if pos_a == pos_b:
        site = builder.sites[pos_a]
        builder.add_local(pos_a, coeff, np.asarray(site.op(op_a_kind)) @ np.asarray(site.op(op_b_kind)))
        return
    if pos_a < pos_b:
        sa, sb = builder.sites[pos_a], builder.sites[pos_b]
        builder.add_pair(
            pos_a,
            pos_b,
            coeff,
            sa.op(f"{op_a_kind}_F"),
            sb.op(op_b_kind),
            fermionic_string=True,
            left_tag=f"f_{op_a_kind}_F",
        )
    else:
        sb, sa = builder.sites[pos_b], builder.sites[pos_a]
        builder.add_pair(
            pos_b,
            pos_a,
            coeff,
            sb.op(f"F_{op_b_kind}"),
            sa.op(op_a_kind),
            fermionic_string=True,
            left_tag=f"f_F_{op_b_kind}",
        )


def _fermion_mode_map(
    inv_order: tuple[int, ...],
    n_modes: int,
    *,
    physical_sites: Sequence[LocalSite],
) -> list[tuple[int, str]]:
    """Map fermion orbital index `m in 0..n_modes-1` to `(mps_pos, spin_suffix)`."""
    f_phys = [i for i, s in enumerate(physical_sites) if s.fermionic]
    if not f_phys:
        raise ValueError("No fermionic sites found in `sites`.")
    kinds = {physical_sites[i].kind for i in f_phys}
    if len(kinds) != 1:
        raise ValueError(f"Mixed fermion site kinds in one fermion term: {kinds}.")
    kind = next(iter(kinds))
    n_f = len(f_phys)

    if kind == "spinless_fermion":
        if n_modes != n_f:
            raise ValueError(f"Expected {n_f} spinless fermion modes, got {n_modes}.")
        return [(inv_order[p], "") for p in f_phys]

    if n_modes == 2 * n_f:
        return [(inv_order[p], "_dn") for p in f_phys] + [(inv_order[p], "_up") for p in f_phys]
    raise ValueError(
        f"Incompatible fermion matrix size {n_modes} for {n_f} SpinfulFermionSite sites."
    )


def _add_fermion_hopping_matrix(
    builder: _FSMBuilder,
    M: Any,
    physical_sites: Sequence[LocalSite],
    inv_order: tuple[int, ...],
    scale: Any = 1.0,
) -> None:
    r"""Add $\sum_{ij} M_{ij} c_i^\dagger c_j$ (spinless, spinful site-level, and spin-orbital)."""
    M_s = np.asarray(M) * np.asarray(scale)
    f_phys = [i for i, s in enumerate(physical_sites) if s.fermionic]
    n_f = len(f_phys)
    if n_f == 0:
        raise ValueError("Fermion hopping term requires fermionic sites.")
    kind = physical_sites[f_phys[0]].kind
    m_dim = int(M_s.shape[0])

    if kind == "spinful_fermion" and m_dim == n_f:
        for i in range(n_f):
            pi = inv_order[f_phys[i]]
            for j in range(n_f):
                pj = inv_order[f_phys[j]]
                val = M_s[i, j]
                if not _is_nonzero(val, tol=1e-14):
                    continue
                _add_fermion_mode_pair(builder, pi, "c_up_dag", pj, "c_up", val)
                _add_fermion_mode_pair(builder, pi, "c_dn_dag", pj, "c_dn", val)
        return

    mode_map = _fermion_mode_map(inv_order, m_dim, physical_sites=physical_sites)
    for i in range(m_dim):
        pi, si = mode_map[i]
        for j in range(m_dim):
            pj, sj = mode_map[j]
            val = M_s[i, j]
            if not _is_nonzero(val, tol=1e-14):
                continue
            _add_fermion_mode_pair(builder, pi, f"c{si}_dag", pj, f"c{sj}", val)


def _add_fermion_nambu(
    builder: _FSMBuilder,
    H_f: Any,
    physical_sites: Sequence[LocalSite],
    inv_order: tuple[int, ...],
    scale: Any = 1.0,
) -> None:
    r"""Add $\frac{1}{2} C^\dagger H_f C$ (normal + anomalous BdG blocks)."""
    hf = np.asarray(H_f) * np.asarray(scale)
    M = int(hf.shape[0]) // 2
    h11 = hf[:M, :M]
    h12 = hf[:M, M:]
    h21 = hf[M:, :M]
    h22 = hf[M:, M:]

    builder.add_constant(0.5 * np.trace(h22))
    h_eff = 0.5 * (h11 - h22.T)
    _add_fermion_hopping_matrix(builder, h_eff, physical_sites, inv_order, scale=1.0)

    mode_map = _fermion_mode_map(inv_order, M, physical_sites=physical_sites)
    for i in range(M):
        pi, si = mode_map[i]
        for j in range(M):
            pj, sj = mode_map[j]
            c12 = 0.5 * h12[i, j]
            if _is_nonzero(c12, tol=1e-14):
                _add_fermion_mode_pair(builder, pi, f"c{si}_dag", pj, f"c{sj}_dag", c12)
            c21 = 0.5 * h21[i, j]
            if _is_nonzero(c21, tol=1e-14):
                _add_fermion_mode_pair(builder, pi, f"c{si}", pj, f"c{sj}", c21)


def _add_boson_quadrature(
    builder: _FSMBuilder,
    h_b: Any,
    b_positions: Sequence[int],
    scale: Any = 1.0,
) -> None:
    r"""Add $\frac{1}{4} R^{\mathsf{T}} h_b R$ on bosonic sites `b_positions`."""
    hb = np.asarray(h_b) * np.asarray(scale)
    M = len(b_positions)
    if hb.shape != (2 * M, 2 * M):
        raise ValueError(f"Expected boson_quadrature shape ({2 * M}, {2 * M}), got {hb.shape}.")
    hxx = hb[:M, :M]
    hxp = hb[:M, M:]
    hpx = hb[M:, :M]
    hpp = hb[M:, M:]

    for a in range(M):
        pa = b_positions[a]
        sa = builder.sites[pa]
        xa, pa_op = np.asarray(sa.op("x")), np.asarray(sa.op("p"))
        builder.add_local(pa, 0.25 * hxx[a, a], xa @ xa)
        builder.add_local(pa, 0.25 * hpp[a, a], pa_op @ pa_op)
        builder.add_local(pa, 0.25 * hxp[a, a], xa @ pa_op)
        builder.add_local(pa, 0.25 * hpx[a, a], pa_op @ xa)

    for a in range(M):
        pa = b_positions[a]
        sa = builder.sites[pa]
        xa, pa_op = np.asarray(sa.op("x")), np.asarray(sa.op("p"))
        for b in range(a + 1, M):
            pb = b_positions[b]
            sb = builder.sites[pb]
            xb, pb_op = np.asarray(sb.op("x")), np.asarray(sb.op("p"))
            c_xx = 0.25 * (hxx[a, b] + hxx[b, a])
            c_pp = 0.25 * (hpp[a, b] + hpp[b, a])
            c_xp = 0.25 * (hxp[a, b] + hpx[b, a])
            c_px = 0.25 * (hpx[a, b] + hxp[b, a])
            if pa < pb:
                builder.add_pair(pa, pb, c_xx, xa, xb, left_tag="b_x")
                builder.add_pair(pa, pb, c_pp, pa_op, pb_op, left_tag="b_p")
                builder.add_pair(pa, pb, c_xp, xa, pb_op, left_tag="b_x")
                builder.add_pair(pa, pb, c_px, pa_op, xb, left_tag="b_p")
            else:
                builder.add_pair(pb, pa, c_xx, xb, xa, left_tag="b_x")
                builder.add_pair(pb, pa, c_pp, pb_op, pa_op, left_tag="b_p")
                builder.add_pair(pb, pa, c_xp, pb_op, xa, left_tag="b_p")
                builder.add_pair(pb, pa, c_px, xb, pa_op, left_tag="b_x")


def _add_boson_hopping(
    builder: _FSMBuilder,
    t_mat: Any,
    b_positions: Sequence[int],
    scale: Any = 1.0,
) -> None:
    r"""Add $\sum_{ij} t_{ij} b_i^\dagger b_j$ on bosonic sites `b_positions`."""
    t_s = np.asarray(t_mat) * np.asarray(scale)
    M = len(b_positions)
    if t_s.shape != (M, M):
        raise ValueError(f"Expected boson_hopping shape ({M}, {M}), got {t_s.shape}.")
    for i in range(M):
        pi = b_positions[i]
        si = builder.sites[pi]
        builder.add_local(pi, t_s[i, i], si.op("n"))
        for j in range(i + 1, M):
            pj = b_positions[j]
            sj = builder.sites[pj]
            tij, tji = t_s[i, j], t_s[j, i]
            if pi < pj:
                builder.add_pair(pi, pj, tij, si.op("a_dag"), sj.op("a"), left_tag="b_adag")
                builder.add_pair(pi, pj, tji, si.op("a"), sj.op("a_dag"), left_tag="b_a")
            else:
                builder.add_pair(pj, pi, tij, sj.op("a"), si.op("a_dag"), left_tag="b_a")
                builder.add_pair(pj, pi, tji, sj.op("a_dag"), si.op("a"), left_tag="b_adag")


def _add_bose_fermi_density(
    builder: _FSMBuilder,
    G_mat: Any,
    physical_sites: Sequence[LocalSite],
    inv_order: tuple[int, ...],
    scale: Any = 1.0,
) -> None:
    r"""Add $\sum_{a, i} G_{ai} x_a n_i$ coupling bosonic and fermionic sites."""
    G_s = np.asarray(G_mat) * np.asarray(scale)
    b_phys = [i for i, s in enumerate(physical_sites) if s.kind == "boson"]
    f_phys = [i for i, s in enumerate(physical_sites) if s.fermionic]
    N_b, N_f = len(b_phys), len(f_phys)
    if G_s.shape[0] != N_b:
        raise ValueError(f"bose_fermi_density has {G_s.shape[0]} boson rows, expected {N_b}.")

    n_cols = int(G_s.shape[1])
    if n_cols == N_f:
        f_cols = [(inv_order[p], np.asarray(builder.sites[inv_order[p]].op("n_tot"))) for p in f_phys]
    elif n_cols == 2 * N_f and all(physical_sites[p].kind == "spinful_fermion" for p in f_phys):
        f_cols = [
            (inv_order[p], np.asarray(builder.sites[inv_order[p]].op("n_dn"))) for p in f_phys
        ] + [(inv_order[p], np.asarray(builder.sites[inv_order[p]].op("n_up"))) for p in f_phys]
    else:
        raise ValueError(
            f"bose_fermi_density has {n_cols} fermion cols, incompatible with {N_f} fermion sites."
        )

    for a in range(N_b):
        pa = inv_order[b_phys[a]]
        xa = np.asarray(builder.sites[pa].op("x"))
        for col_idx, (pf, n_op) in enumerate(f_cols):
            val = G_s[a, col_idx]
            if not _is_nonzero(val, tol=1e-14):
                continue
            if pa < pf:
                builder.add_pair(pa, pf, val, xa, n_op, left_tag=f"bf_x_{pa}")
            else:
                builder.add_pair(pf, pa, val, n_op, xa, left_tag=f"bf_n_{pf}_{id(n_op)}")


def _add_operator_word(
    builder: _FSMBuilder,
    word: OperatorWord,
    physical_sites: Sequence[LocalSite],
    inv_order: tuple[int, ...],
    scale: Any = 1.0,
) -> None:
    """Compile a single `OperatorWord` into `_FSMBuilder`."""
    kind = word.kind
    if getattr(word, "twist", None) is not None:
        raise ValueError(f"Twisted OperatorWord ({kind!r}) is not supported by build_mpo.")

    if kind == "factor":
        inner = word.aux["word"]
        fac_scale = np.asarray(scale) * np.asarray(word.coeff)
        if isinstance(inner, OperatorSum):
            builder.add_constant(fac_scale * np.asarray(inner.constant))
            for sub in inner.terms:
                _add_operator_word(builder, sub, physical_sites, inv_order, scale=fac_scale)
        else:
            _add_operator_word(builder, inner, physical_sites, inv_order, scale=fac_scale)
        return

    if kind == "constant":
        builder.add_constant(np.asarray(scale) * np.asarray(word.coeff))
        return

    if kind in ("fermion_hopping", "fermion_quadratic"):
        _add_fermion_hopping_matrix(builder, word.coeff, physical_sites, inv_order, scale=scale)
        return

    if kind == "fermion_pairing":
        Delta = np.asarray(word.coeff) * np.asarray(scale)
        M = int(Delta.shape[0])
        mode_map = _fermion_mode_map(inv_order, M, physical_sites=physical_sites)
        for i in range(M):
            pi, si = mode_map[i]
            for j in range(M):
                pj, sj = mode_map[j]
                val = 0.5 * Delta[i, j]
                if _is_nonzero(val, tol=1e-14):
                    _add_fermion_mode_pair(builder, pi, f"c{si}_dag", pj, f"c{sj}_dag", val)
                    _add_fermion_mode_pair(builder, pj, f"c{sj}", pi, f"c{si}", np.conj(val))
        return

    if kind in ("fermion_nambu", "fermion_bdg"):
        _add_fermion_nambu(builder, word.coeff, physical_sites, inv_order, scale=scale)
        return

    if kind == "hubbard_onsite":
        f_phys = [i for i, s in enumerate(physical_sites) if s.kind == "spinful_fermion"]
        u_vec = np.broadcast_to(np.asarray(word.coeff) * np.asarray(scale), (len(f_phys),))
        for idx, p in enumerate(f_phys):
            mp = inv_order[p]
            builder.add_local(mp, u_vec[idx], builder.sites[mp].op("n_dbl"))
        return

    if kind == "fermion_density_density":
        V = np.asarray(word.coeff) * np.asarray(scale)
        offset = word.aux
        f_phys = [i for i, s in enumerate(physical_sites) if s.fermionic]
        n_f = len(f_phys)
        if V.shape == (n_f, n_f):
            pos = [inv_order[p] for p in f_phys]
            ops = [np.asarray(builder.sites[mp].op("n_tot")) for mp in pos]
        elif V.shape == (2 * n_f, 2 * n_f) and all(
            physical_sites[p].kind == "spinful_fermion" for p in f_phys
        ):
            pos = [inv_order[p] for p in f_phys] + [inv_order[p] for p in f_phys]
            ops = [np.asarray(builder.sites[inv_order[p]].op("n_dn")) for p in f_phys] + [
                np.asarray(builder.sites[inv_order[p]].op("n_up")) for p in f_phys
            ]
        else:
            raise ValueError(
                f"Incompatible fermion_density_density shape {V.shape} for {n_f} fermion sites."
            )

        V_sym = 0.5 * (V + V.T)
        if V.shape == (n_f, n_f):
            builder.add_symmetric_bilinear(V_sym, pos, ops, include_diag=True)
        else:
            for r in range(2 * n_f):
                for s in range(r, 2 * n_f):
                    c = (0.5 if r == s else 1.0) * V_sym[r, s]
                    if not _is_nonzero(c, tol=1e-14):
                        continue
                    pr, ps = pos[r], pos[s]
                    if pr == ps:
                        builder.add_local(pr, c, ops[r] @ ops[s])
                    elif pr < ps:
                        builder.add_pair(pr, ps, c, ops[r], ops[s], left_tag=f"fdd_{r}")
                    else:
                        builder.add_pair(ps, pr, c, ops[s], ops[r], left_tag=f"fdd_{s}")

        if offset is not None:
            o = np.asarray(offset)
            h_lin = V_sym @ o
            for r in range(len(pos)):
                builder.add_local(pos[r], h_lin[r], ops[r])
            builder.add_constant(0.5 * np.sum(o * (V_sym @ o)))
        return

    if kind == "fermion_spin_exchange":
        f_phys = [i for i, s in enumerate(physical_sites) if s.kind == "spinful_fermion"]
        n_f = len(f_phys)
        J = np.asarray(word.coeff) * np.asarray(scale)
        J_sym = 0.5 * (J + J.T)
        for i in range(n_f):
            pi = inv_order[f_phys[i]]
            si = builder.sites[pi]
            if _is_nonzero(J_sym[i, i], tol=1e-14):
                sz = np.asarray(si.op("Sz"))
                sp = np.asarray(si.op("Sp"))
                sm = np.asarray(si.op("Sm"))
                s2_op = sz @ sz + 0.5 * (sp @ sm + sm @ sp)
                builder.add_local(pi, 0.5 * J_sym[i, i], s2_op)
            for j in range(i + 1, n_f):
                pj = inv_order[f_phys[j]]
                sj = builder.sites[pj]
                c = J_sym[i, j]
                if not _is_nonzero(c, tol=1e-14):
                    continue
                a, sa, b, sb = (pi, si, pj, sj) if pi < pj else (pj, sj, pi, si)
                builder.add_pair(a, b, c, sa.op("Sz"), sb.op("Sz"), left_tag="f_Sz")
                builder.add_pair(a, b, 0.5 * c, sa.op("Sp"), sb.op("Sm"), left_tag="f_Sp")
                builder.add_pair(a, b, 0.5 * c, sa.op("Sm"), sb.op("Sp"), left_tag="f_Sm")
        return

    if kind == "boson_hopping":
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if s.kind == "boson"]
        _add_boson_hopping(builder, word.coeff, b_pos, scale=scale)
        return

    if kind in ("boson_quadrature", "boson_quadratic"):
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if s.kind == "boson"]
        _add_boson_quadrature(builder, word.coeff, b_pos, scale=scale)
        return

    if kind in ("boson_quadrature_linear", "boson_linear"):
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if s.kind == "boson"]
        M = len(b_pos)
        f = np.asarray(word.coeff) * np.asarray(scale)
        for a in range(M):
            pa = b_pos[a]
            builder.add_local(pa, f[a], builder.sites[pa].op("x"))
            builder.add_local(pa, f[M + a], builder.sites[pa].op("p"))
        return

    if kind == "boson_creation":
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if s.kind == "boson"]
        g = np.asarray(word.coeff) * np.asarray(scale)
        for a, pa in enumerate(b_pos):
            builder.add_local(pa, g[a], builder.sites[pa].op("a_dag"))
            builder.add_local(pa, np.conj(g[a]), builder.sites[pa].op("a"))
        return

    if kind == "boson_quartic_diag":
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if s.kind == "boson"]
        U = np.broadcast_to(np.asarray(word.coeff) * np.asarray(scale), (len(b_pos),))
        for a, pa in enumerate(b_pos):
            builder.add_local(pa, 0.5 * U[a], builder.sites[pa].op("n_pair"))
        return

    if kind in ("boson_quartic_normal", "boson_density_density"):
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if s.kind == "boson"]
        W = np.asarray(word.coeff) * np.asarray(scale)
        W_sym = 0.5 * (W + W.T)
        n_ops = [np.asarray(builder.sites[pa].op("n")) for pa in b_pos]
        builder.add_symmetric_bilinear(W_sym, b_pos, n_ops, include_diag=True)
        if kind == "boson_quartic_normal":
            for a, pa in enumerate(b_pos):
                builder.add_local(pa, -0.5 * W_sym[a, a], n_ops[a])
        return

    if kind == "bose_fermi_density":
        _add_bose_fermi_density(builder, word.coeff, physical_sites, inv_order, scale=scale)
        return

    if kind == "local_product":
        assert word.sites is not None and word.ops is not None
        sites_arr = np.asarray(word.sites, dtype=np.int64)
        ops_arr = np.asarray(word.ops)
        coeffs = np.asarray(word.coeff) * np.asarray(scale)
        for b, row in enumerate(sites_arr):
            c = coeffs[b]
            if not _is_nonzero(c, tol=1e-14):
                continue
            # Sites of different dimension share one array: each matrix is cut to its site.
            factors = []
            for slot, p in enumerate(row):
                mp = inv_order[int(p)]
                d = builder.sites[mp].dim
                factors.append((mp, ops_arr[b, slot, :d, :d]))
            if len(factors) == 1:
                builder.add_local(factors[0][0], c, factors[0][1])
            elif len(factors) == 2:
                (p0, o0), (p1, o1) = sorted(factors, key=lambda f: f[0])
                if p0 == p1:
                    builder.add_local(p0, c, o0 @ o1)
                else:
                    builder.add_pair(p0, p1, c, o0, o1, left_tag=builder.op_tag(o0))
            else:
                builder.add_product(c, factors)
        return

    raise ValueError(f"Unsupported OperatorWord kind {kind!r} in build_mpo.")


def build_mpo(
    op: Any,
    sites: Sequence[LocalSite],
    *,
    site_order: Sequence[int] | None = None,
    mpo_cutoff: float = 1e-12,
    cutoff: float | None = None,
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
    - `OperatorSum` / `OperatorWord` across fermionic, bosonic, spin, and coupled sectors

    Parameters
    ----------
    op : Hamiltonian, OperatorSum, OperatorWord, or EffectiveHubbardHamiltonian
        Hamiltonian or observable to compile.
    sites : Sequence[LocalSite]
        Local Hilbert spaces in physical site order (length `N`).
    site_order : Sequence[int] or None, optional
        Permutation mapping MPS chain position `p` to physical site `site_order[p]`.
    mpo_cutoff : float, optional
        SVD compression cutoff passed to `H_mpo.compress` (default `1e-12`; pass `0.0`
        to disable compression).
    cutoff : float or None, optional
        Alias for `mpo_cutoff` (takes precedence if explicitly provided).
    max_bond : int or None, optional
        Optional maximum MPO bond dimension during compression.
    penalty_terms : Sequence of `(op_name, target, strength)` or `(op_name, target, strength, site_indices)`, optional
        Optional quadratic conservation penalties $\Lambda (\sum_k O_k - N_0)^2$.
    """
    physical_sites = tuple(sites)
    N = len(physical_sites)
    if N < 1:
        raise ValueError("build_mpo requires at least one LocalSite.")
    order = normalize_site_order(N, site_order)
    inv_order = _inverse_order(order)
    sites_mps = tuple(physical_sites[p] for p in order)
    eff_cutoff = float(mpo_cutoff if cutoff is None else cutoff)

    # Fast path for EffectiveHubbardHamiltonian (supports peierls_omega directly)
    if isinstance(op, EffectiveHubbardHamiltonian):
        if not all(isinstance(s, SpinfulFermionSite) for s in sites_mps):
            raise TypeError("EffectiveHubbardHamiltonian requires SpinfulFermionSite sites.")
        mpo = build_effective_hubbard_mpo(
            op,
            site_order=order,
            penalty=0.0,
            mpo_cutoff=0.0 if penalty_terms else eff_cutoff,
            max_bond=None if penalty_terms else max_bond,
        )
        if penalty_terms:
            pen_builder = _FSMBuilder(sites_mps)
            for pt in penalty_terms:
                if len(pt) == 3:
                    pen_builder.add_penalty(pt[0], pt[1], pt[2])
                elif len(pt) == 4:
                    mapped = [inv_order[int(i)] for i in pt[3]]
                    pen_builder.add_penalty(pt[0], pt[1], pt[2], site_indices=mapped)
                else:
                    raise ValueError(f"Invalid penalty term tuple {pt!r}.")
            mpo = mpo + pen_builder.assemble(cutoff=0.0)
            if N > 1 and (eff_cutoff > 0.0 or max_bond is not None):
                comp_opts: dict[str, Any] = {"cutoff": eff_cutoff}
                if max_bond is not None:
                    comp_opts["max_bond"] = int(max_bond)
                mpo.compress(**comp_opts)
        return mpo

    builder = _FSMBuilder(sites_mps)

    if isinstance(op, Hubbard):
        if not all(isinstance(s, SpinfulFermionSite) for s in sites_mps):
            raise TypeError("Hubbard requires SpinfulFermionSite sites.")
        _add_fermion_hopping_matrix(builder, op.hopping, physical_sites, inv_order)
        u_vec = np.broadcast_to(np.asarray(op.U, dtype=np.float64), (N,))
        for p in range(N):
            mp = inv_order[p]
            builder.add_local(mp, u_vec[p], builder.sites[mp].op("n_dbl"))

    elif isinstance(op, QuadraticFermion):
        builder.add_constant(op.constant)
        _add_fermion_nambu(builder, op.H_f, physical_sites, inv_order)

    elif isinstance(op, BoseHubbard):
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if isinstance(s, BosonSite)]
        if len(b_pos) != N:
            raise TypeError("BoseHubbard requires all sites to be BosonSite.")
        _add_boson_hopping(builder, op.t, b_pos)
        u_vec = np.broadcast_to(np.asarray(op.U, dtype=np.float64), (N,))
        for idx, mp in enumerate(b_pos):
            builder.add_local(mp, 0.5 * u_vec[idx], builder.sites[mp].op("n_pair"))

    elif isinstance(op, Harmonic):
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if isinstance(s, BosonSite)]
        if len(b_pos) != N:
            raise TypeError("Harmonic requires all sites to be BosonSite.")
        builder.add_constant(op.constant)
        _add_boson_quadrature(builder, op.h_b, b_pos)
        lin = np.asarray(op.linear)
        if _is_nonzero(lin, tol=1e-14):
            f = np.broadcast_to(lin, (2 * N,))
            for a, pa in enumerate(b_pos):
                builder.add_local(pa, f[a], builder.sites[pa].op("x"))
                builder.add_local(pa, f[N + a], builder.sites[pa].op("p"))

    elif isinstance(op, BosePolaronRecoil):
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if isinstance(s, BosonSite)]
        if len(b_pos) != N:
            raise TypeError("BosePolaronRecoil requires all sites to be BosonSite.")
        H1 = np.diag(np.asarray(op.omega)) + np.asarray(op.V)
        _add_boson_hopping(builder, H1, b_pos)
        W_np = np.asarray(op.W)
        W_sym = 0.5 * (W_np + W_np.T)
        n_ops = [np.asarray(builder.sites[pa].op("n")) for pa in b_pos]
        builder.add_symmetric_bilinear(W_sym, b_pos, n_ops, include_diag=True)
        for a, pa in enumerate(b_pos):
            builder.add_local(pa, -0.5 * W_sym[a, a], n_ops[a])

    elif isinstance(op, SpinHamiltonian):
        if not all(isinstance(s, SpinSite) for s in sites_mps):
            raise TypeError("SpinHamiltonian requires all sites to be SpinSite.")
        J_arr = np.asarray(op.J)
        h_arr = np.asarray(op.h)
        J_sym = 0.5 * (J_arr + np.swapaxes(np.swapaxes(J_arr, 0, 1), 2, 3))
        op_names = ("Sx", "Sy", "Sz")
        scaled_ops = []
        for k in range(N):
            sk = sites_mps[k]
            assert isinstance(sk, SpinSite)
            fac = (2.0 if op.pauli else 1.0) / (2.0 if sk.pauli else 1.0)
            scaled_ops.append(tuple(fac * np.asarray(sk.op(nm)) for nm in op_names))

        for i in range(N):
            pi = inv_order[i]
            for a_idx in range(3):
                builder.add_local(pi, -h_arr[i, a_idx], scaled_ops[pi][a_idx])
        for i in range(N):
            pi = inv_order[i]
            for j in range(i + 1, N):
                pj = inv_order[j]
                for a_idx in range(3):
                    for b_idx in range(3):
                        c = -J_sym[i, j, a_idx, b_idx]
                        if not _is_nonzero(c, tol=1e-14):
                            continue
                        if pi < pj:
                            builder.add_pair(
                                pi,
                                pj,
                                c,
                                scaled_ops[pi][a_idx],
                                scaled_ops[pj][b_idx],
                                left_tag=f"spin_{a_idx}",
                            )
                        else:
                            builder.add_pair(
                                pj,
                                pi,
                                c,
                                scaled_ops[pj][b_idx],
                                scaled_ops[pi][a_idx],
                                left_tag=f"spin_{b_idx}",
                            )

    elif isinstance(op, DensityPhonon):
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if s.kind == "boson"]
        f_phys = [i for i, s in enumerate(physical_sites) if s.fermionic]
        if not b_pos or not f_phys:
            raise TypeError("DensityPhonon requires both fermionic and bosonic LocalSite entries.")
        builder.add_constant(op.constant)
        _add_fermion_hopping_matrix(builder, op.hopping, physical_sites, inv_order)
        N_b = len(b_pos)
        Kx, Kp = np.asarray(op.K_x), np.asarray(op.K_p)
        z_b = np.zeros((N_b, N_b), dtype=np.result_type(Kx, Kp))
        h_b = np.block([[Kx, z_b], [z_b, Kp]])
        _add_boson_quadrature(builder, h_b, b_pos)
        _add_bose_fermi_density(builder, op.B_x, physical_sites, inv_order)
        if op.V is not None:
            V_word = OperatorWord(
                kind="fermion_density_density", sector="fermion", coeff=jnp.asarray(op.V)
            )
            _add_operator_word(builder, V_word, physical_sites, inv_order)

    elif isinstance(op, OperatorSum):
        builder.add_constant(op.constant)
        for term in op.terms:
            _add_operator_word(builder, term, physical_sites, inv_order)

    elif isinstance(op, OperatorWord):
        _add_operator_word(builder, op, physical_sites, inv_order)

    else:
        raise TypeError(f"Unsupported operator type {type(op).__name__} in build_mpo.")

    if penalty_terms:
        for pt in penalty_terms:
            if len(pt) == 3:
                builder.add_penalty(pt[0], pt[1], pt[2])
            elif len(pt) == 4:
                mapped = [inv_order[int(i)] for i in pt[3]]
                builder.add_penalty(pt[0], pt[1], pt[2], site_indices=mapped)
            else:
                raise ValueError(f"Invalid penalty term tuple {pt!r}.")

    return builder.assemble(cutoff=eff_cutoff, max_bond=max_bond)


__all__ = [
    "C_DN",
    "C_DN_DAG",
    "C_DN_DAG_F",
    "C_DN_F",
    "C_UP",
    "C_UP_DAG",
    "C_UP_DAG_F",
    "C_UP_F",
    "F_C_DN",
    "F_C_UP",
    "F_PARITY",
    "I4",
    "N_DBL",
    "N_DN",
    "N_TOT",
    "N_UP",
    "PAIR_S",
    "PAIR_S_DAG",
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
