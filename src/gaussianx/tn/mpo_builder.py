r"""General multi-statistics FSM MPO compiler and `ExactKet` $\leftrightarrow$ MPS converters.

Compiles `EffectiveHubbardHamiltonian`, `Hubbard`, `QuadraticFermion`,
`BoseHubbard`, `Harmonic`, `BosePolaronRecoil`, `SpinHamiltonian`,
`DensityPhonon`, and general `OperatorSum` / `OperatorWord` Hamiltonians onto
homogeneous or heterogeneous `LocalSite` chains (`SpinfulFermionSite`,
`SpinlessFermionSite`, `BosonSite`, `SpinSite`) as pure-JAX compressed `MPO`
objects (with optional lazy conversion to `quimb.tensor.MatrixProductOperator`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..operator.bose_hubbard import BoseHubbard, BosePolaronRecoil
from ..operator.coupled import DensityPhonon
from ..operator.hubbard import Hubbard
from ..operator.quadratic import Harmonic, QuadraticFermion
from ..operator.spin import SpinHamiltonian
from ..operator.terms import OperatorSum, OperatorWord
from ..vqs.exact_sector import ExactKet, SpinSectorSpace
from ..vqs.matter_backend import EffectiveHubbardHamiltonian
from .mps import MPO, MPS, _is_traced, _require_quimb
from .sites import (
    _SPINFUL_OPS,
    BosonSite,
    LocalSite,
    SpinSite,
    SpinfulFermionSite,
    SpinlessFermionSite,
)

# Single-source-of-truth backward-compatible spinful operator aliases from sites.py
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


# ---------------------------------------------------------------------------
# Lattice ordering & quimb physical-index helper
# ---------------------------------------------------------------------------


def snake_order_2d(Lx: int, Ly: int) -> tuple[int, ...]:
    r"""Return snaked 1D MPS ordering of a row-major $L_x \times L_y$ 2D cylinder (`site = x * Ly + y`)."""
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
    r"""Return a copy of a `quimb` `MatrixProductOperator` with physical indices `k{i}` and `b{i}` swapped."""
    L = mpo.L
    out = mpo.copy()
    u_id = mpo.upper_ind_id
    l_id = mpo.lower_ind_id
    out.reindex_({u_id.format(i): f"__swap_phys_{i}__" for i in range(L)})
    out.reindex_({l_id.format(i): u_id.format(i) for i in range(L)})
    out.reindex_({f"__swap_phys_{i}__": l_id.format(i) for i in range(L)})
    return out


# ---------------------------------------------------------------------------
# ExactKet <-> MPS basis conversion with exact Jordan–Wigner sign
# ---------------------------------------------------------------------------


def _sector_mps_index_and_sign(
    space: SpinSectorSpace, order: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute flat $4^N$ MPS indices and exact fermion signs $\sigma(a, b; \pi)$ for every basis pair `(a, b)`."""
    N = space.n_sites
    ord_arr = np.asarray(order, dtype=np.int64)
    occ_dn_ord = np.asarray(space.occ_dn, dtype=np.int64)[:, ord_arr]
    occ_up_ord = np.asarray(space.occ_up, dtype=np.int64)[:, ord_arr]

    powers = 4 ** np.arange(N - 1, -1, -1, dtype=np.int64)
    idx_dn = occ_dn_ord @ (2 * powers)
    idx_up = occ_up_ord @ powers
    flat_idx = idx_dn[:, None] + idx_up[None, :]

    tri_u = np.triu(np.ones((N, N), dtype=np.int64))
    cross_par = (occ_dn_ord @ tri_u.T @ occ_up_ord.T) % 2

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


def exact_ket_to_jax_mps(
    ket: ExactKet,
    *,
    site_order: Sequence[int] | None = None,
    max_bond: int | None = None,
    cutoff: float = 1e-13,
) -> MPS:
    r"""Convert a spin-factorized `ExactKet` into a normalized 4-dim pure-JAX `MPS`."""
    space = ket.space
    N = space.n_sites
    order = normalize_site_order(N, site_order)
    flat_idx, signs = _sector_mps_index_and_sign(space, order)

    psi_np = np.asarray(ket.psi)
    dtype = np.complex128 if np.iscomplexobj(psi_np) else np.float64
    dense = np.zeros((4**N,), dtype=dtype)
    dense[flat_idx.ravel()] = (psi_np * signs).ravel()
    return MPS.from_dense(jnp.asarray(dense), dims=[4] * N, max_bond=max_bond, cutoff=cutoff)


def exact_ket_to_mps(
    ket: ExactKet,
    *,
    site_order: Sequence[int] | None = None,
    max_bond: int | None = None,
    cutoff: float = 1e-13,
    as_quimb: bool = True,
) -> Any:
    r"""Convert a spin-factorized `ExactKet` into a normalized 4-dim MPS (`quimb` when `as_quimb=True`, else pure-JAX `MPS`)."""
    jax_mps = exact_ket_to_jax_mps(
        ket, site_order=site_order, max_bond=max_bond, cutoff=cutoff
    )
    if not as_quimb:
        return jax_mps
    q_mps = jax_mps.to_quimb()
    q_mps.canonicalize(0, inplace=True)
    return q_mps


def mps_to_exact_ket(
    mps: MPS | Any,
    space: SpinSectorSpace,
    *,
    site_order: Sequence[int] | None = None,
) -> ExactKet:
    r"""Project a 4-dim pure-JAX `MPS` or `quimb` `MatrixProductState` back onto `ExactKet` in `space`."""
    N = space.n_sites
    order = normalize_site_order(N, site_order)
    flat_idx, signs = _sector_mps_index_and_sign(space, order)
    jax_mps = mps if isinstance(mps, MPS) else MPS.from_quimb(mps)
    dense = np.asarray(jax_mps.to_dense()).ravel()
    psi_mat = dense[flat_idx] * signs
    return ExactKet(jnp.asarray(psi_mat), space)


# ---------------------------------------------------------------------------
# Generic Finite-State-Automaton (FSM) pure-JAX MPO assembler
# ---------------------------------------------------------------------------


def _is_nonzero(val: Any, tol: float = 1e-15) -> bool:
    if _is_traced(val):
        return True
    arr = np.asarray(val)
    return bool(arr.size > 0 and float(np.max(np.abs(arr))) > tol)


def _is_complex_val(val: Any) -> bool:
    if _is_traced(val):
        return bool(jnp.iscomplexobj(val))
    arr = np.asarray(val)
    return bool(np.iscomplexobj(arr) and float(np.max(np.abs(np.imag(arr)))) > 1e-15)


class _FSMBuilder:
    """Generic finite-state-automaton MPO builder for heterogeneous `LocalSite` chains."""

    def __init__(self, sites: Sequence[LocalSite]) -> None:
        self.sites: tuple[LocalSite, ...] = tuple(sites)
        self.N: int = len(self.sites)
        self.has_tracer: bool = False
        self.use_complex: bool = False
        self.local_terms: list[list[tuple[Any, Array]]] = [[] for _ in range(self.N)]
        # Channel key: (a, op_tag, use_parity) -> (op_a, list of (b, coeff, op_b))
        self.pair_channels: dict[tuple[int, str, bool], tuple[Array, list[tuple[int, Any, Array]]]] = {}
        # Low-rank symmetric channels: (a_min, a_max, lw, rw, op_name_per_site)
        self.low_rank: list[tuple[int, int, list[tuple[int, Any, Array]], list[tuple[int, Any, Array]]]] = []
        self.extra_mpos: list[MPO] = []

    def _register_val(self, val: Any) -> None:
        if _is_traced(val):
            self.has_tracer = True
        if _is_complex_val(val):
            self.use_complex = True

    def add_constant(self, coeff: Any) -> None:
        if not _is_nonzero(coeff):
            return
        self._register_val(coeff)
        c_per = coeff / float(self.N)
        for k in range(self.N):
            self.local_terms[k].append((c_per, self.sites[k].op("I")))

    def add_local(self, k: int, coeff: Any, op: Array) -> None:
        if not _is_nonzero(coeff):
            return
        self._register_val(coeff)
        self._register_val(op)
        self.local_terms[k].append((coeff, op))

    def add_pair(
        self,
        a: int,
        b: int,
        coeff: Any,
        op_a: Array,
        op_b: Array,
        *,
        fermionic_string: bool = False,
        left_tag: str | None = None,
    ) -> None:
        if not _is_nonzero(coeff):
            return
        if a == b:
            self.add_local(a, coeff, op_a @ op_b)
            return
        if a > b:
            raise ValueError(f"add_pair expects a < b, got a={a}, b={b}.")
        self._register_val(coeff)
        self._register_val(op_a)
        self._register_val(op_b)
        tag = left_tag if left_tag is not None else f"mat_{id(op_a)}_{len(self.pair_channels)}"
        key = (a, tag, fermionic_string)
        if key not in self.pair_channels:
            self.pair_channels[key] = (op_a, [])
        self.pair_channels[key][1].append((b, coeff, op_b))

    def add_symmetric_bilinear(
        self,
        V: Array,
        positions: Sequence[int],
        ops_per_pos: Sequence[Array],
        *,
        include_diag: bool = True,
    ) -> None:
        r"""Add $\frac{1}{2} \sum_{r, s} V_{rs} O_{p_r} O_{p_s}$ (eigendecomposed off-diagonals)."""
        M = len(positions)
        if M == 0 or not _is_nonzero(V, tol=1e-14):
            return
        V_arr = jnp.asarray(V)
        V_sym = 0.5 * (V_arr + V_arr.T)
        self._register_val(V_sym)
        for o in ops_per_pos:
            self._register_val(o)

        if include_diag:
            for r in range(M):
                v_rr = 0.5 * V_sym[r, r]
                if _is_nonzero(v_rr):
                    self.add_local(positions[r], v_rr, ops_per_pos[r] @ ops_per_pos[r])

        if M < 2:
            return

        if _is_traced(V_sym):
            # Traced path: add explicit a < b pairs for full differentiability
            for r in range(M):
                for s in range(r + 1, M):
                    pr, ps = positions[r], positions[s]
                    if pr < ps:
                        self.add_pair(
                            pr, ps, V_sym[r, s], ops_per_pos[r], ops_per_pos[s],
                            left_tag=f"bilin_{r}_{id(ops_per_pos[r])}",
                        )
                    else:
                        self.add_pair(
                            ps, pr, V_sym[r, s], ops_per_pos[s], ops_per_pos[r],
                            left_tag=f"bilin_{s}_{id(ops_per_pos[s])}",
                        )
            return

        # Concrete path: eigendecompose FULL V_sym (without zeroing diagonal!) for low-rank MPO
        V_np = np.asarray(V_sym, dtype=np.float64)
        v_norm = float(np.max(np.abs(V_np)))
        if v_norm <= 1e-14:
            return
        evals, evecs = np.linalg.eigh(V_np)
        thresh = 1e-14 * max(1.0, v_norm)
        for alpha in range(M):
            lam = float(evals[alpha])
            if abs(lam) <= thresh:
                continue
            u = evecs[:, alpha]
            # Map active indices onto MPS positions
            nz_pairs = [
                (positions[r], float(u[r]), ops_per_pos[r])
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
        lam = float(strength) if not _is_traced(strength) else strength
        t0 = float(target) if not _is_traced(target) else target
        self._register_val(lam)
        self._register_val(t0)

        idxs = list(range(self.N)) if site_indices is None else [int(i) for i in site_indices]
        active: list[tuple[int, Array]] = []
        for k in idxs:
            try:
                op_k = self.sites[k].op(op_name)
                active.append((k, op_k))
            except KeyError:
                continue
        if not active:
            return

        # Constant: lam * target^2
        self.add_constant(lam * (t0 * t0))
        # Diagonal: lam * (O_k^2 - 2 * target * O_k)
        for k, op_k in active:
            self.add_local(k, lam, op_k @ op_k - (2.0 * t0) * op_k)
        # Off-diagonal: 2 * lam * sum_{a < b} O_a O_b (single channel!)
        if len(active) >= 2:
            active.sort(key=lambda x: x[0])
            a_min, a_max = active[0][0], active[-1][0]
            left_entries = [(k, 1.0, op_k) for k, op_k in active]
            right_entries = [(k, 2.0 * lam, op_k) for k, op_k in active]
            self.low_rank.append((a_min, a_max, left_entries, right_entries))

    def assemble(self, *, cutoff: float = 1e-12, max_bond: int | None = None) -> MPO:
        N = self.N
        dtype = jnp.complex128 if self.use_complex else jnp.float64
        np_dtype = np.complex128 if self.use_complex else np.float64

        if N == 1:
            d0 = self.sites[0].dim
            if self.has_tracer:
                H0 = jnp.zeros((d0, d0), dtype=dtype)
                for c, op in self.local_terms[0]:
                    H0 = H0 + jnp.asarray(c, dtype=dtype) * op.astype(dtype)
            else:
                H0_np = np.zeros((d0, d0), dtype=np_dtype)
                for c, op in self.local_terms[0]:
                    H0_np += np.asarray(c, dtype=np_dtype) * np.asarray(op, dtype=np_dtype)
                H0 = jnp.asarray(H0_np, dtype=dtype)
            mpo = MPO((H0[None, None, :, :],))
            for ex in self.extra_mpos:
                mpo = mpo + ex
            return mpo

        # Compute active span for each pair channel
        pair_meta: list[tuple[tuple[int, str, bool], int, int, Array, list[tuple[int, Any, Array]]]] = []
        for key, (op_a, targets) in self.pair_channels.items():
            a, _, _ = key
            b_max = max(b for b, _, _ in targets)
            pair_meta.append((key, a, b_max, op_a, targets))

        # Interior bond states on bond k in 0 .. N-2 (between site k and k+1)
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

        # Index low-rank entries by site for O(1) lookup
        lr_left_at: list[list[tuple[int, Any, Array]]] = [[] for _ in range(N)]
        lr_right_at: list[list[tuple[int, Any, Array]]] = [[] for _ in range(N)]
        for idx, (_, _, l_ent, r_ent) in enumerate(self.low_rank):
            for pos, coeff, op in l_ent:
                lr_left_at[pos].append((idx, coeff, op))
            for pos, coeff, op in r_ent:
                lr_right_at[pos].append((idx, coeff, op))

        # Index pair opens/closes by site
        pair_open_at: list[list[tuple[tuple[int, str, bool], Array]]] = [[] for _ in range(N)]
        pair_close_at: list[list[tuple[tuple[int, str, bool], Any, Array]]] = [[] for _ in range(N)]
        for key, a, _, op_a, targets in pair_meta:
            pair_open_at[a].append((key, op_a))
            for b, coeff, op_b in targets:
                pair_close_at[b].append((key, coeff, op_b))

        tensors: list[Array] = []
        for k in range(N):
            site_k = self.sites[k]
            d_k = site_k.dim
            left_st = [("start",)] if k == 0 else bond_states[k - 1]
            right_st = [("end",)] if k == N - 1 else bond_states[k]
            l_map = {s: idx for idx, s in enumerate(left_st)}
            r_map = {s: idx for idx, s in enumerate(right_st)}

            if self.has_tracer:
                I_k = site_k.op("I", dtype=dtype)
                F_k = site_k.parity(dtype=dtype)
                W = jnp.zeros((len(left_st), len(right_st), d_k, d_k), dtype=dtype)

                if ("start",) in l_map and ("start",) in r_map:
                    W = W.at[l_map[("start",)], r_map[("start",)]].add(I_k)
                if ("end",) in l_map and ("end",) in r_map:
                    W = W.at[l_map[("end",)], r_map[("end",)]].add(I_k)

                if ("start",) in l_map and ("end",) in r_map:
                    li, ri = l_map[("start",)], r_map[("end",)]
                    for c, op in self.local_terms[k]:
                        W = W.at[li, ri].add(jnp.asarray(c, dtype=dtype) * op.astype(dtype))

                for idx, coeff, op in lr_left_at[k]:
                    tag = ("lr", idx)
                    if ("start",) in l_map and tag in r_map:
                        W = W.at[l_map[("start",)], r_map[tag]].add(
                            jnp.asarray(coeff, dtype=dtype) * op.astype(dtype)
                        )
                for s_tag, l_idx in l_map.items():
                    if s_tag[0] == "lr" and s_tag in r_map:
                        W = W.at[l_idx, r_map[s_tag]].add(I_k)
                for idx, coeff, op in lr_right_at[k]:
                    tag = ("lr", idx)
                    if tag in l_map and ("end",) in r_map:
                        W = W.at[l_map[tag], r_map[("end",)]].add(
                            jnp.asarray(coeff, dtype=dtype) * op.astype(dtype)
                        )

                for key, op_a in pair_open_at[k]:
                    tag = ("pair", key)
                    if ("start",) in l_map and tag in r_map:
                        W = W.at[l_map[("start",)], r_map[tag]].add(op_a.astype(dtype))
                for s_tag, l_idx in l_map.items():
                    if s_tag[0] == "pair" and s_tag in r_map:
                        use_par = s_tag[1][2]
                        W = W.at[l_idx, r_map[s_tag]].add(F_k if use_par else I_k)
                for key, coeff, op_b in pair_close_at[k]:
                    tag = ("pair", key)
                    if tag in l_map and ("end",) in r_map:
                        W = W.at[l_map[tag], r_map[("end",)]].add(
                            jnp.asarray(coeff, dtype=dtype) * op_b.astype(dtype)
                        )
                tensors.append(W)
            else:
                def _to_np(x: Any) -> np.ndarray:
                    a = np.asarray(x)
                    if not self.use_complex and np.iscomplexobj(a):
                        a = np.real(a)
                    return a.astype(np_dtype, copy=False)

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
                tensors.append(jnp.asarray(W_np, dtype=dtype))

        mpo = MPO(tuple(tensors))
        for ex in self.extra_mpos:
            mpo = mpo + ex
        if cutoff > 0.0 or max_bond is not None:
            mpo = mpo.compress(cutoff=cutoff, max_bond=max_bond)
        return mpo


# ---------------------------------------------------------------------------
# Pure-JAX Peierls density-dependent hopping MPO
# ---------------------------------------------------------------------------


def _build_peierls_bond_jax_mpo(
    n_sites: int,
    t_ord: np.ndarray,
    omega_ord: np.ndarray,
    mpo_cutoff: float,
    max_bond: int | None = None,
) -> MPO | None:
    r"""Build exact compressed pure-JAX MPO for $\sum_{a \ne b,\sigma} t_{ab} e^{i(\mathbf{e}_a-\mathbf{e}_b)^{\mathsf{T}}\omega \mathbf{n}} c_{a\sigma}^\dagger c_{b\sigma}$."""
    N = n_sites
    terms: list[tuple[int, int, complex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for a in range(N):
        for b in range(a + 1, N):
            tab = complex(t_ord[a, b])
            tba = complex(t_ord[b, a])
            if abs(tab) <= 1e-14 and abs(tba) <= 1e-14:
                continue
            theta = omega_ord[a, :] - omega_ord[b, :]
            if abs(tab) > 1e-14:
                terms.append((a, b, tab, theta, C_UP_DAG_F, F_PARITY, C_UP))
                terms.append((a, b, tab, theta, C_DN_DAG_F, F_PARITY, C_DN))
            if abs(tba) > 1e-14:
                terms.append((a, b, tba, -theta, F_C_UP, F_PARITY, C_UP_DAG))
                terms.append((a, b, tba, -theta, F_C_DN, F_PARITY, C_DN_DAG))

    if not terms:
        return None

    M = len(terms)
    tensors: list[Array] = []
    for k in range(N):
        if k == 0:
            W = np.zeros((1, M, 4, 4), dtype=np.complex128)
        elif k == N - 1:
            W = np.zeros((M, 1, 4, 4), dtype=np.complex128)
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

            if k == 0:
                W[0, m] = loc
            elif k == N - 1:
                W[m, 0] = loc
            else:
                W[m, m] = loc
        tensors.append(jnp.asarray(W, dtype=jnp.complex128))

    mpo = MPO(tuple(tensors))
    if mpo_cutoff > 0.0 or max_bond is not None:
        mpo = mpo.compress(cutoff=mpo_cutoff, max_bond=max_bond)
    return mpo


# ---------------------------------------------------------------------------
# Specialized spinful EffectiveHubbardHamiltonian MPO compilers
# ---------------------------------------------------------------------------


def build_effective_hubbard_jax_mpo(
    H_eff: EffectiveHubbardHamiltonian,
    *,
    site_order: Sequence[int] | None = None,
    n_dn: int | None = None,
    n_up: int | None = None,
    penalty: float = 0.0,
    mpo_cutoff: float = 1e-12,
    max_bond: int | None = None,
    hopping_only: bool = False,
) -> MPO:
    r"""Compile `EffectiveHubbardHamiltonian` into a compact compressed pure-JAX `MPO`."""
    N = H_eff.n_sites
    if N < 2:
        raise ValueError(f"build_effective_hubbard_jax_mpo requires n_sites >= 2, got {N}.")
    order = normalize_site_order(N, site_order)
    ord_idx = jnp.asarray(order, dtype=jnp.int32)
    sites = tuple(SpinfulFermionSite() for _ in range(N))

    t_ord = jnp.asarray(H_eff.t_mat)[jnp.ix_(ord_idx, ord_idx)]
    has_omega = H_eff.peierls_omega is not None and _is_nonzero(H_eff.peierls_omega, tol=1e-14)
    omega_ord = (
        np.asarray(H_eff.peierls_omega, dtype=np.float64)[np.ix_(order, order)]
        if has_omega
        else None
    )

    if hopping_only and has_omega:
        assert omega_ord is not None
        peierls_mpo = _build_peierls_bond_jax_mpo(
            N, np.asarray(t_ord, dtype=np.complex128), omega_ord, mpo_cutoff, max_bond=max_bond
        )
        if peierls_mpo is not None:
            return peierls_mpo
        return MPO(tuple(jnp.zeros((1, 1, 4, 4), dtype=jnp.complex128) for _ in range(N)))

    builder = _FSMBuilder(sites)
    sf = sites[0]

    if not hopping_only:
        U_ord = H_eff.U_vec[ord_idx]
        h_ord = jnp.asarray(H_eff.h_n, dtype=jnp.float64)[ord_idx]
        V_raw = jnp.asarray(H_eff.V_nn, dtype=jnp.float64)[jnp.ix_(ord_idx, ord_idx)]
        V_ord = 0.5 * (V_raw + V_raw.T)
        t_diag = jnp.real(jnp.diag(t_ord))

        builder.add_constant(jnp.real(jnp.asarray(H_eff.const_shift)))
        n_tot = sf.op("n_tot")
        n_dbl = sf.op("n_dbl")
        for k in range(N):
            builder.add_local(k, h_ord[k] + t_diag[k], n_tot)
            builder.add_local(k, U_ord[k], n_dbl)
        builder.add_symmetric_bilinear(V_ord, list(range(N)), [n_tot] * N, include_diag=True)

        pen = float(penalty)
        if pen > 0.0:
            if n_dn is None or n_up is None:
                raise ValueError("penalty > 0 requires both n_dn and n_up.")
            builder.add_penalty("n_up", float(n_up), pen)
            builder.add_penalty("n_dn", float(n_dn), pen)

    if not has_omega:
        c_up_dag_F = sf.op("c_up_dag_F")
        c_dn_dag_F = sf.op("c_dn_dag_F")
        F_c_up = sf.op("F_c_up")
        F_c_dn = sf.op("F_c_dn")
        c_up = sf.op("c_up")
        c_dn = sf.op("c_dn")
        c_up_dag = sf.op("c_up_dag")
        c_dn_dag = sf.op("c_dn_dag")
        for a in range(N):
            for b in range(a + 1, N):
                tab = t_ord[a, b]
                tba = t_ord[b, a]
                if _is_nonzero(tab, tol=1e-14):
                    builder.add_pair(a, b, tab, c_up_dag_F, c_up, fermionic_string=True, left_tag="cdag_up")
                    builder.add_pair(a, b, tab, c_dn_dag_F, c_dn, fermionic_string=True, left_tag="cdag_dn")
                if _is_nonzero(tba, tol=1e-14):
                    builder.add_pair(a, b, tba, F_c_up, c_up_dag, fermionic_string=True, left_tag="c_up")
                    builder.add_pair(a, b, tba, F_c_dn, c_dn_dag, fermionic_string=True, left_tag="c_dn")
    else:
        assert omega_ord is not None
        peierls_mpo = _build_peierls_bond_jax_mpo(
            N, np.asarray(t_ord, dtype=np.complex128), omega_ord, mpo_cutoff, max_bond=max_bond
        )
        if peierls_mpo is not None:
            builder.extra_mpos.append(peierls_mpo)

    return builder.assemble(cutoff=mpo_cutoff, max_bond=max_bond)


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
    as_quimb: bool = True,
) -> Any:
    r"""Compile `EffectiveHubbardHamiltonian` into a compressed MPO (`quimb` when `as_quimb=True`, else pure-JAX `MPO`)."""
    jax_mpo = build_effective_hubbard_jax_mpo(
        H_eff,
        site_order=site_order,
        n_dn=n_dn,
        n_up=n_up,
        penalty=penalty,
        mpo_cutoff=mpo_cutoff,
        max_bond=max_bond,
        hopping_only=hopping_only,
    )
    return jax_mpo.to_quimb() if as_quimb else jax_mpo


# ---------------------------------------------------------------------------
# General multi-statistics build_mpo compiler
# ---------------------------------------------------------------------------


def _add_fermion_mode_pair(
    builder: _FSMBuilder,
    pos_a: int,
    op_a_kind: str,  # "c_dag" or "c" (or with spin suffix)
    pos_b: int,
    op_b_kind: str,
    coeff: Any,
) -> None:
    """Add exact Jordan–Wigner fermion bilinear `coeff * O_{pos_a} O_{pos_b}`."""
    if not _is_nonzero(coeff, tol=1e-14):
        return
    if pos_a == pos_b:
        site = builder.sites[pos_a]
        builder.add_local(pos_a, coeff, site.op(op_a_kind) @ site.op(op_b_kind))
        return
    if pos_a < pos_b:
        # O_a O_b = (O_a F)_a F...F O_b
        sa, sb = builder.sites[pos_a], builder.sites[pos_b]
        left_op = sa.op(f"{op_a_kind}_F")
        right_op = sb.op(op_b_kind)
        builder.add_pair(
            pos_a, pos_b, coeff, left_op, right_op,
            fermionic_string=True, left_tag=f"f_{op_a_kind}_F",
        )
    else:
        # O_a O_b = - O_b O_a = (F O_b)_b F...F O_a (pos_b < pos_a)
        sb, sa = builder.sites[pos_b], builder.sites[pos_a]
        left_op = sb.op(f"F_{op_b_kind}")
        right_op = sa.op(op_a_kind)
        builder.add_pair(
            pos_b, pos_a, coeff, left_op, right_op,
            fermionic_string=True, left_tag=f"f_F_{op_b_kind}",
        )


def _fermion_mode_map(
    sites_mps: Sequence[LocalSite],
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

    # SpinfulFermionSite: either n_modes == 2 * n_f (down-then-up) or n_modes == n_f (site-level)
    if n_modes == 2 * n_f:
        return [(inv_order[p], "_dn") for p in f_phys] + [(inv_order[p], "_up") for p in f_phys]
    raise ValueError(
        f"Incompatible fermion matrix size {n_modes} for {n_f} SpinfulFermionSite sites."
    )


def _add_fermion_hopping_matrix(
    builder: _FSMBuilder,
    M: Array,
    physical_sites: Sequence[LocalSite],
    inv_order: tuple[int, ...],
    scale: Any = 1.0,
) -> None:
    """Add $\\sum_{ij} M_{ij} c_i^\\dagger c_j$ (supporting spinless, spinful site-level, and spin-orbital)."""
    M_s = jnp.asarray(M) * scale
    f_phys = [i for i, s in enumerate(physical_sites) if s.fermionic]
    n_f = len(f_phys)
    if n_f == 0:
        raise ValueError("Fermion hopping term requires fermionic sites.")
    kind = physical_sites[f_phys[0]].kind
    m_dim = int(M_s.shape[0])

    if kind == "spinful_fermion" and m_dim == n_f:
        # Spin-independent hopping summed over both spins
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

    mode_map = _fermion_mode_map(builder.sites, inv_order, m_dim, physical_sites=physical_sites)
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
    H_f: Array,
    physical_sites: Sequence[LocalSite],
    inv_order: tuple[int, ...],
    scale: Any = 1.0,
) -> None:
    r"""Add $\frac{1}{2} C^\dagger H_f C$ (normal + anomalous blocks)."""
    hf = jnp.asarray(H_f) * scale
    M = int(hf.shape[0]) // 2
    h11 = hf[:M, :M]
    h12 = hf[:M, M:]
    h21 = hf[M:, :M]
    h22 = hf[M:, M:]

    builder.add_constant(0.5 * jnp.trace(h22))
    h_eff = 0.5 * (h11 - h22.T)
    _add_fermion_hopping_matrix(builder, h_eff, physical_sites, inv_order, scale=1.0)

    mode_map = _fermion_mode_map(builder.sites, inv_order, M, physical_sites=physical_sites)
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
    h_b: Array,
    b_positions: Sequence[int],
    scale: Any = 1.0,
) -> None:
    r"""Add $\frac{1}{4} R^{\mathsf{T}} h_b R$ on bosonic sites `b_positions`."""
    hb = jnp.asarray(h_b) * scale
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
        xa, pa_op = sa.op("x"), sa.op("p")
        builder.add_local(pa, 0.25 * hxx[a, a], xa @ xa)
        builder.add_local(pa, 0.25 * hpp[a, a], pa_op @ pa_op)
        builder.add_local(pa, 0.25 * hxp[a, a], xa @ pa_op)
        builder.add_local(pa, 0.25 * hpx[a, a], pa_op @ xa)

    for a in range(M):
        pa = b_positions[a]
        sa = builder.sites[pa]
        xa, pa_op = sa.op("x"), sa.op("p")
        for b in range(a + 1, M):
            pb = b_positions[b]
            sb = builder.sites[pb]
            xb, pb_op = sb.op("x"), sb.op("p")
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
    t_mat: Array,
    b_positions: Sequence[int],
    scale: Any = 1.0,
) -> None:
    r"""Add $\sum_{ij} t_{ij} b_i^\dagger b_j$ on bosonic sites `b_positions`."""
    t_s = jnp.asarray(t_mat) * scale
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
    G_mat: Array,
    physical_sites: Sequence[LocalSite],
    inv_order: tuple[int, ...],
    scale: Any = 1.0,
) -> None:
    r"""Add $\sum_{a, i} G_{ai} x_a n_i$ coupling bosonic and fermionic sites."""
    G_s = jnp.asarray(G_mat) * scale
    b_phys = [i for i, s in enumerate(physical_sites) if s.kind == "boson"]
    f_phys = [i for i, s in enumerate(physical_sites) if s.fermionic]
    N_b, N_f = len(b_phys), len(f_phys)
    if G_s.shape[0] != N_b:
        raise ValueError(f"bose_fermi_density has {G_s.shape[0]} boson rows, expected {N_b}.")

    # Determine fermion density operator per column
    n_cols = int(G_s.shape[1])
    if n_cols == N_f:
        f_cols = [(inv_order[p], builder.sites[inv_order[p]].op("n_tot")) for p in f_phys]
    elif n_cols == 2 * N_f and all(physical_sites[p].kind == "spinful_fermion" for p in f_phys):
        f_cols = (
            [(inv_order[p], builder.sites[inv_order[p]].op("n_dn")) for p in f_phys]
            + [(inv_order[p], builder.sites[inv_order[p]].op("n_up")) for p in f_phys]
        )
    else:
        raise ValueError(
            f"bose_fermi_density has {n_cols} fermion cols, incompatible with {N_f} fermion sites."
        )

    for a in range(N_b):
        pa = inv_order[b_phys[a]]
        xa = builder.sites[pa].op("x")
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
        fac_scale = scale * word.coeff
        if isinstance(inner, OperatorSum):
            builder.add_constant(fac_scale * inner.constant)
            for sub in inner.terms:
                _add_operator_word(builder, sub, physical_sites, inv_order, scale=fac_scale)
        else:
            _add_operator_word(builder, inner, physical_sites, inv_order, scale=fac_scale)
        return

    if kind == "constant":
        builder.add_constant(scale * word.coeff)
        return

    if kind in ("fermion_hopping", "fermion_quadratic"):
        _add_fermion_hopping_matrix(builder, word.coeff, physical_sites, inv_order, scale=scale)
        return

    if kind == "fermion_pairing":
        Delta = jnp.asarray(word.coeff) * scale
        M = int(Delta.shape[0])
        mode_map = _fermion_mode_map(builder.sites, inv_order, M, physical_sites=physical_sites)
        for i in range(M):
            pi, si = mode_map[i]
            for j in range(M):
                pj, sj = mode_map[j]
                val = 0.5 * Delta[i, j]
                if _is_nonzero(val, tol=1e-14):
                    _add_fermion_mode_pair(builder, pi, f"c{si}_dag", pj, f"c{sj}_dag", val)
                    _add_fermion_mode_pair(builder, pj, f"c{sj}", pi, f"c{si}", jnp.conj(val))
        return

    if kind in ("fermion_nambu", "fermion_bdg"):
        _add_fermion_nambu(builder, word.coeff, physical_sites, inv_order, scale=scale)
        return

    if kind == "hubbard_onsite":
        f_phys = [i for i, s in enumerate(physical_sites) if s.kind == "spinful_fermion"]
        u_vec = jnp.broadcast_to(jnp.asarray(word.coeff) * scale, (len(f_phys),))
        for idx, p in enumerate(f_phys):
            mp = inv_order[p]
            builder.add_local(mp, u_vec[idx], builder.sites[mp].op("n_dbl"))
        return

    if kind == "fermion_density_density":
        V = jnp.asarray(word.coeff) * scale
        offset = word.aux
        f_phys = [i for i, s in enumerate(physical_sites) if s.fermionic]
        n_f = len(f_phys)
        if V.shape == (n_f, n_f):
            pos = [inv_order[p] for p in f_phys]
            ops = [builder.sites[mp].op("n_tot") for mp in pos]
        elif V.shape == (2 * n_f, 2 * n_f) and all(
            physical_sites[p].kind == "spinful_fermion" for p in f_phys
        ):
            pos = [inv_order[p] for p in f_phys] + [inv_order[p] for p in f_phys]
            ops = [builder.sites[inv_order[p]].op("n_dn") for p in f_phys] + [
                builder.sites[inv_order[p]].op("n_up") for p in f_phys
            ]
        else:
            raise ValueError(f"Incompatible fermion_density_density shape {V.shape} for {n_f} fermion sites.")

        V_sym = 0.5 * (V + V.T)
        if V.shape == (n_f, n_f):
            builder.add_symmetric_bilinear(V_sym, pos, ops, include_diag=True)
        else:
            # Handle (2N, 2N) with distinct spin operators on same site explicitly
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
            o = jnp.asarray(offset)
            h_lin = V_sym @ o
            for r in range(len(pos)):
                builder.add_local(pos[r], h_lin[r], ops[r])
            builder.add_constant(0.5 * jnp.sum(o * (V_sym @ o)))
        return

    if kind == "fermion_spin_exchange":
        f_phys = [i for i, s in enumerate(physical_sites) if s.kind == "spinful_fermion"]
        n_f = len(f_phys)
        J = jnp.asarray(word.coeff) * scale
        J_sym = 0.5 * (J + J.T)
        for i in range(n_f):
            pi = inv_order[f_phys[i]]
            si = builder.sites[pi]
            if _is_nonzero(J_sym[i, i], tol=1e-14):
                s2_op = si.op("Sz") @ si.op("Sz") + 0.5 * (si.op("Sp") @ si.op("Sm") + si.op("Sm") @ si.op("Sp"))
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
        f = jnp.asarray(word.coeff) * scale
        for a in range(M):
            pa = b_pos[a]
            builder.add_local(pa, f[a], builder.sites[pa].op("x"))
            builder.add_local(pa, f[M + a], builder.sites[pa].op("p"))
        return

    if kind == "boson_creation":
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if s.kind == "boson"]
        g = jnp.asarray(word.coeff) * scale
        for a, pa in enumerate(b_pos):
            builder.add_local(pa, g[a], builder.sites[pa].op("a_dag"))
            builder.add_local(pa, jnp.conj(g[a]), builder.sites[pa].op("a"))
        return

    if kind == "boson_quartic_diag":
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if s.kind == "boson"]
        U = jnp.broadcast_to(jnp.asarray(word.coeff) * scale, (len(b_pos),))
        for a, pa in enumerate(b_pos):
            builder.add_local(pa, 0.5 * U[a], builder.sites[pa].op("n_pair"))
        return

    if kind in ("boson_quartic_normal", "boson_density_density"):
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if s.kind == "boson"]
        W = jnp.asarray(word.coeff) * scale
        W_sym = 0.5 * (W + W.T)
        n_ops = [builder.sites[pa].op("n") for pa in b_pos]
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
        ops_arr = jnp.asarray(word.ops)
        coeffs = jnp.asarray(word.coeff) * scale
        B, k_body = sites_arr.shape
        for b in range(B):
            c = coeffs[b]
            if not _is_nonzero(c, tol=1e-14):
                continue
            if k_body == 1:
                mp = inv_order[int(sites_arr[b, 0])]
                builder.add_local(mp, c, ops_arr[b, 0])
            elif k_body == 2:
                p0 = inv_order[int(sites_arr[b, 0])]
                p1 = inv_order[int(sites_arr[b, 1])]
                if p0 == p1:
                    builder.add_local(p0, c, ops_arr[b, 0] @ ops_arr[b, 1])
                elif p0 < p1:
                    builder.add_pair(p0, p1, c, ops_arr[b, 0], ops_arr[b, 1])
                else:
                    builder.add_pair(p1, p0, c, ops_arr[b, 1], ops_arr[b, 0])
            else:
                # General k-body rank-1 product MPO
                dtype_loc = jnp.result_type(c, ops_arr)
                site_mats = [s.op("I", dtype=dtype_loc) for s in builder.sites]
                for slot in range(k_body):
                    mp = inv_order[int(sites_arr[b, slot])]
                    site_mats[mp] = site_mats[mp] @ ops_arr[b, slot].astype(dtype_loc)
                site_mats[0] = jnp.asarray(c, dtype=dtype_loc) * site_mats[0]
                builder.extra_mpos.append(MPO(tuple(m[None, None, :, :] for m in site_mats)))
        return

    raise ValueError(f"Unsupported OperatorWord kind {kind!r} in build_mpo.")


def build_mpo(
    op: Any,
    sites: Sequence[LocalSite],
    *,
    site_order: Sequence[int] | None = None,
    cutoff: float = 1e-12,
    max_bond: int | None = None,
    penalty_terms: Sequence[tuple[Any, ...]] | None = None,
    as_quimb: bool = False,
) -> MPO | Any:
    r"""Compile any supported gaussianx Hamiltonian or `OperatorSum` into a compressed pure-JAX `MPO`.

    Supported operators:

    - `EffectiveHubbardHamiltonian` (including low-rank $V_{nn}$ and density-dependent `peierls_omega`)
    - `Hubbard` (`SpinfulFermionSite`)
    - `QuadraticFermion` (`SpinlessFermionSite` or `SpinfulFermionSite`)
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
    cutoff : float, optional
        SVD compression cutoff (default `1e-12`; pass `0.0` to disable compression).
    max_bond : int or None, optional
        Optional maximum MPO bond dimension during compression.
    penalty_terms : Sequence of `(op_name, target, strength)` or `(op_name, target, strength, site_indices)`, optional
        Optional quadratic conservation penalties $\Lambda (\sum_k O_k - N_0)^2$.
    as_quimb : bool, optional
        If `True`, convert the resulting `MPO` to `quimb.tensor.MatrixProductOperator`.
    """
    physical_sites = tuple(sites)
    N = len(physical_sites)
    if N < 1:
        raise ValueError("build_mpo requires at least one LocalSite.")
    order = normalize_site_order(N, site_order)
    inv_order = _inverse_order(order)
    sites_mps = tuple(physical_sites[p] for p in order)

    # Fast path for EffectiveHubbardHamiltonian (supports peierls_omega directly)
    if isinstance(op, EffectiveHubbardHamiltonian):
        if not all(isinstance(s, SpinfulFermionSite) for s in sites_mps):
            raise TypeError("EffectiveHubbardHamiltonian requires SpinfulFermionSite sites.")
        mpo = build_effective_hubbard_jax_mpo(
            op,
            site_order=order,
            penalty=0.0,
            mpo_cutoff=0.0 if penalty_terms else cutoff,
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
            if cutoff > 0.0 or max_bond is not None:
                mpo = mpo.compress(cutoff=cutoff, max_bond=max_bond)
        return mpo.to_quimb() if as_quimb else mpo

    builder = _FSMBuilder(sites_mps)

    if isinstance(op, Hubbard):
        if not all(isinstance(s, SpinfulFermionSite) for s in sites_mps):
            raise TypeError("Hubbard requires SpinfulFermionSite sites.")
        _add_fermion_hopping_matrix(builder, op.hopping, physical_sites, inv_order)
        u_vec = jnp.broadcast_to(jnp.asarray(op.U), (N,))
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
        u_vec = jnp.broadcast_to(jnp.asarray(op.U), (N,))
        for idx, mp in enumerate(b_pos):
            builder.add_local(mp, 0.5 * u_vec[idx], builder.sites[mp].op("n_pair"))

    elif isinstance(op, Harmonic):
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if isinstance(s, BosonSite)]
        if len(b_pos) != N:
            raise TypeError("Harmonic requires all sites to be BosonSite.")
        builder.add_constant(op.constant)
        _add_boson_quadrature(builder, op.h_b, b_pos)
        lin = jnp.asarray(op.linear)
        if _is_nonzero(lin, tol=1e-14):
            f = jnp.broadcast_to(lin, (2 * N,))
            for a, pa in enumerate(b_pos):
                builder.add_local(pa, f[a], builder.sites[pa].op("x"))
                builder.add_local(pa, f[N + a], builder.sites[pa].op("p"))

    elif isinstance(op, BosePolaronRecoil):
        b_pos = [inv_order[i] for i, s in enumerate(physical_sites) if isinstance(s, BosonSite)]
        if len(b_pos) != N:
            raise TypeError("BosePolaronRecoil requires all sites to be BosonSite.")
        H1 = jnp.diag(jnp.asarray(op.omega)) + jnp.asarray(op.V)
        _add_boson_hopping(builder, H1, b_pos)
        W_sym = 0.5 * (jnp.asarray(op.W) + jnp.asarray(op.W).T)
        n_ops = [builder.sites[pa].op("n") for pa in b_pos]
        builder.add_symmetric_bilinear(W_sym, b_pos, n_ops, include_diag=True)
        for a, pa in enumerate(b_pos):
            builder.add_local(pa, -0.5 * W_sym[a, a], n_ops[a])

    elif isinstance(op, SpinHamiltonian):
        if not all(isinstance(s, SpinSite) for s in sites_mps):
            raise TypeError("SpinHamiltonian requires all sites to be SpinSite.")
        J_arr = jnp.asarray(op.J)
        h_arr = jnp.asarray(op.h)
        J_sym = 0.5 * (J_arr + jnp.swapaxes(jnp.swapaxes(J_arr, 0, 1), 2, 3))
        op_names = ("Sx", "Sy", "Sz")
        # Scale operators so op.pauli always matches regardless of site.pauli
        scaled_ops = []
        for k in range(N):
            sk = sites_mps[k]
            assert isinstance(sk, SpinSite)
            fac = (2.0 if op.pauli else 1.0) / (2.0 if sk.pauli else 1.0)
            scaled_ops.append(tuple(fac * sk.op(nm) for nm in op_names))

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
                                pi, pj, c, scaled_ops[pi][a_idx], scaled_ops[pj][b_idx],
                                left_tag=f"spin_{a_idx}",
                            )
                        else:
                            builder.add_pair(
                                pj, pi, c, scaled_ops[pj][b_idx], scaled_ops[pi][a_idx],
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
        z_b = jnp.zeros((N_b, N_b), dtype=jnp.result_type(op.K_x, op.K_p))
        h_b = jnp.block([[jnp.asarray(op.K_x), z_b], [z_b, jnp.asarray(op.K_p)]])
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

    mpo = builder.assemble(cutoff=cutoff, max_bond=max_bond)
    return mpo.to_quimb() if as_quimb else mpo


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
    "build_effective_hubbard_jax_mpo",
    "build_effective_hubbard_mpo",
    "build_mpo",
    "exact_ket_to_jax_mps",
    "exact_ket_to_mps",
    "mps_to_exact_ket",
    "normalize_site_order",
    "snake_order_2d",
    "transpose_mpo_phys",
]
