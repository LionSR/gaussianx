r"""Pure-JAX Matrix Product State (`MPS`) and Matrix Product Operator (`MPO`) PyTrees.

Canonical tensor conventions:

- `MPS`: tuple of site tensors $A^{[k]}$ with shape `(chi_L, d_k, chi_R)` and
  $\chi_0 = \chi_N = 1$, supporting heterogeneous local dimensions
  `(d_0, ..., d_{N-1})` (e.g., coupled fermion + boson chains).
- `MPO`: tuple of site tensors $W^{[k]}$ with shape `(D_L, D_R, d_bra, d_ket)`
  and $D_0 = D_N = 1$, where `d_bra` is the output (row) physical leg and
  `d_ket` is the input (column) physical leg.

All operations run in pure JAX (supporting `jax.jit` and `jax.grad` of
`MPO.expect(MPS)` w.r.t. both MPO tensors and MPS tensors) with lazy zero-overhead
`quimb` conversion (`from_quimb` / `to_quimb`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


def _require_quimb():
    """Lazily import `quimb.tensor`, raising a clear install hint when absent."""
    try:
        import quimb.tensor as qtn
    except ImportError as exc:
        raise ImportError(
            "quimb is required for quimb interop in gaussianx.tn; install gaussianx[tn] "
            "(`uv pip install 'gaussianx[tn]'`)."
        ) from exc
    return qtn


def _is_traced(x: Any) -> bool:
    return isinstance(x, jax.core.Tracer)


def _svd_truncate_jax(
    mat: Array,
    *,
    max_bond: int | None = None,
    cutoff: float = 0.0,
) -> tuple[Array, Array, Array, float]:
    r"""Truncated SVD of a 2D JAX matrix returning `(U, s, Vh, trunc_err)`.

    Uses relative discarded squared singular weight
    $\sum_{j \ge k} s_j^2 / \sum_j s_j^2 \le \mathrm{cutoff}^2$ (matching standard
    DMRG/TDVP `rsum2` truncation), always keeping at least one singular value.
    When `cutoff <= 0.0` or inside `jax.jit` (traced singular values), slices
    statically to `min(s.shape[0], max_bond)`.
    """
    U, s, Vh = jnp.linalg.svd(mat, full_matrices=False)
    n_sv = int(s.shape[0])
    k_cap = n_sv if max_bond is None else max(1, min(n_sv, int(max_bond)))

    if _is_traced(s):
        return U[:, :k_cap], s[:k_cap], Vh[:k_cap, :], 0.0

    s_np = np.asarray(s, dtype=np.float64)
    w = s_np * s_np
    total = float(np.sum(w))
    if total <= 0.0:
        return U[:, :1], s[:1], Vh[:1, :], 0.0

    k = k_cap
    if cutoff > 0.0:
        # Tail sum from index j onward: tail[j] = sum_{i >= j} s_i^2
        tail = np.cumsum(w[::-1])[::-1]
        thresh = (float(cutoff) ** 2) * total
        # Keep smallest k >= 1 such that tail[k] <= thresh (i.e. indices 0..k-1 kept)
        keep_mask = tail > thresh
        k_cut = int(np.count_nonzero(keep_mask))
        k = max(1, min(k_cap, k_cut))

    trunc_err = float(np.sum(w[k:]) / total) if k < n_sv else 0.0
    return U[:, :k], s[:k], Vh[:k, :], trunc_err


def _apply_local_op_jax(op: Array | None, A: Array) -> Array:
    """Apply `(d, d)` matrix or `(d,)` diagonal vector to physical axis 1 of `(chi_L, d, chi_R)`."""
    if op is None:
        return A
    if op.ndim == 1:
        return A * op[None, :, None]
    return jnp.einsum("ij,ljr->lir", op, A)


def _transfer_step_jax(
    E: Array,
    A_bra: Array,
    op: Array | None,
    A_ket: Array,
) -> Array:
    """Advance left transfer matrix `E[chi_Lb, chi_Lk]` across one site in pure JAX."""
    B = _apply_local_op_jax(op, A_ket)
    chi_Lb, d, chi_Rb = A_bra.shape
    chi_Lk, _, chi_Rk = B.shape
    EB = (E @ B.reshape(chi_Lk, d * chi_Rk)).reshape(chi_Lb * d, chi_Rk)
    return A_bra.reshape(chi_Lb * d, chi_Rb).conj().T @ EB


def _close_right_identity_jax(
    E: Array,
    A_bra: Array,
    op: Array | None,
    A_ket: Array,
) -> Array:
    """Close transfer matrix `E` at a right-canonical site whose right environment is identity."""
    B = _apply_local_op_jax(op, A_ket)
    chi_Lb, d, chi_Rb = A_bra.shape
    chi_Lk, _, chi_Rk = B.shape
    EB = (E @ B.reshape(chi_Lk, d * chi_Rk)).reshape(chi_Lb, d, chi_Rk)
    return jnp.sum(A_bra.conj() * EB)


def _advance_left_env_jax(L: Array, A: Array, W: Array, A_bra: Array | None = None) -> Array:
    r"""Contract one site tensor into left MPO environment `L(bL, wL, kL)` $\to$ `L'(bR, wR, kR)`."""
    Ab = A if A_bra is None else A_bra
    t = jnp.einsum("awk,ksr->awsr", L, A)
    t = jnp.einsum("awsr,wmus->amur", t, W)
    return jnp.einsum("aub,amur->bmr", Ab.conj(), t)


def _advance_right_env_jax(R: Array, B: Array, W: Array, B_bra: Array | None = None) -> Array:
    r"""Contract one site tensor into right MPO environment `R(bR, wR, kR)` $\to$ `R'(bL, wL, kL)`."""
    Bb = B if B_bra is None else B_bra
    t = jnp.einsum("ksr,bvr->ksbv", B, R)
    t = jnp.einsum("ksbv,mvus->kmbu", t, W)
    return jnp.einsum("aub,kmbu->amk", Bb.conj(), t)


def _normalize_site_ops(
    ops: Array | Sequence[Array | None] | None,
    n_sites: int,
    *,
    allow_none: bool = False,
) -> list[Array | None]:
    """Normalize a single local operator or per-site sequence into a length-`n_sites` list."""
    if ops is None:
        if allow_none:
            return [None] * n_sites
        raise ValueError("Expected an operator array or sequence of per-site operators.")
    if isinstance(ops, (jax.Array, np.ndarray)):
        arr = jnp.asarray(ops)
        return [arr] * n_sites
    op_list = [None if o is None else jnp.asarray(o) for o in ops]
    if len(op_list) != n_sites:
        raise ValueError(f"Expected {n_sites} site operators, got {len(op_list)}.")
    return op_list


# ---------------------------------------------------------------------------
# Pure-JAX MPS PyTree
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class MPS:
    r"""Pure-JAX Matrix Product State PyTree with canonical `(chi_L, d_k, chi_R)` tensors.

    Supports arbitrary heterogeneous local Hilbert-space dimensions `(d_0, ..., d_{N-1})`,
    exact left/right/mixed canonicalization, entanglement entropy, generic 1- and 2-site
    canonical observable sweeps (with optional Jordan–Wigner string), and lazy `quimb`
    interoperability.
    """

    tensors: tuple[Array, ...]
    center: int | None = field(default=None, metadata={"static": True})

    def __post_init__(self) -> None:
        ts = tuple(jnp.asarray(t) for t in self.tensors)
        if not ts:
            raise ValueError("MPS requires at least one site tensor.")
        for k, t in enumerate(ts):
            if t.ndim != 3:
                raise ValueError(f"MPS tensor at site {k} must have rank 3 (chi_L, d, chi_R), got {t.shape}.")
        if ts[0].shape[0] != 1 or ts[-1].shape[2] != 1:
            raise ValueError(
                f"MPS boundary bond dims must be 1, got left={ts[0].shape[0]}, right={ts[-1].shape[2]}."
            )
        for k in range(len(ts) - 1):
            if ts[k].shape[2] != ts[k + 1].shape[0]:
                raise ValueError(
                    f"Bond dimension mismatch between site {k} ({ts[k].shape[2]}) and {k + 1} ({ts[k + 1].shape[0]})."
                )
        if self.center is not None and not (0 <= self.center < len(ts)):
            raise ValueError(f"MPS center {self.center} out of range 0..{len(ts) - 1}.")
        object.__setattr__(self, "tensors", ts)

    @property
    def n_sites(self) -> int:
        return len(self.tensors)

    @property
    def phys_dims(self) -> tuple[int, ...]:
        return tuple(int(t.shape[1]) for t in self.tensors)

    @property
    def bond_dims(self) -> tuple[int, ...]:
        return tuple(int(t.shape[2]) for t in self.tensors[:-1])

    @property
    def max_bond(self) -> int:
        return max(self.bond_dims, default=1)

    @property
    def dtype(self) -> Any:
        return jnp.result_type(*(t.dtype for t in self.tensors))

    def copy(self) -> MPS:
        return MPS(self.tensors, center=self.center)

    def astype(self, dtype: Any) -> MPS:
        return MPS(tuple(t.astype(dtype) for t in self.tensors), center=self.center)

    def left_canonicalize(self) -> MPS:
        """Sweep reduced QR from left to right, placing orthogonality center at `N - 1`."""
        ts = list(self.tensors)
        N = len(ts)
        for k in range(N - 1):
            A = ts[k]
            chi_L, d, chi_R = A.shape
            Q, R = jnp.linalg.qr(A.reshape(chi_L * d, chi_R), mode="reduced")
            chi_new = Q.shape[1]
            ts[k] = Q.reshape(chi_L, d, chi_new)
            An = ts[k + 1]
            ts[k + 1] = (R @ An.reshape(An.shape[0], -1)).reshape(chi_new, An.shape[1], An.shape[2])
        return MPS(tuple(ts), center=N - 1)

    def right_canonicalize(self) -> MPS:
        """Sweep conjugate-transpose reduced QR from right to left, placing orthogonality center at `0`."""
        ts = list(self.tensors)
        N = len(ts)
        for k in range(N - 1, 0, -1):
            B = ts[k]
            chi_L, d, chi_R = B.shape
            # B = L @ Q_dag where Q_dag @ Q_dag^H = I -> QR of B^H
            Q, R = jnp.linalg.qr(B.reshape(chi_L, d * chi_R).conj().T, mode="reduced")
            chi_new = Q.shape[1]
            ts[k] = Q.conj().T.reshape(chi_new, d, chi_R)
            L_mat = R.conj().T  # (chi_L, chi_new)
            Ap = ts[k - 1]
            ts[k - 1] = (Ap.reshape(-1, Ap.shape[2]) @ L_mat).reshape(Ap.shape[0], Ap.shape[1], chi_new)
        return MPS(tuple(ts), center=0)

    def canonicalize(self, center: int = 0) -> MPS:
        """Bring MPS into mixed-canonical form with orthogonality center at `center`."""
        N = self.n_sites
        c = int(center)
        if not (0 <= c < N):
            raise ValueError(f"center must be in 0..{N - 1}, got {center}.")
        if self.center == c:
            return self
        ts = list(self.tensors)
        if self.center is not None:
            cur = self.center
            if cur < c:
                for k in range(cur, c):
                    A = ts[k]
                    chi_L, d, chi_R = A.shape
                    Q, R = jnp.linalg.qr(A.reshape(chi_L * d, chi_R), mode="reduced")
                    chi_new = Q.shape[1]
                    ts[k] = Q.reshape(chi_L, d, chi_new)
                    An = ts[k + 1]
                    ts[k + 1] = (R @ An.reshape(An.shape[0], -1)).reshape(chi_new, An.shape[1], An.shape[2])
            else:
                for k in range(cur, c, -1):
                    B = ts[k]
                    chi_L, d, chi_R = B.shape
                    Q, R = jnp.linalg.qr(B.reshape(chi_L, d * chi_R).conj().T, mode="reduced")
                    chi_new = Q.shape[1]
                    ts[k] = Q.conj().T.reshape(chi_new, d, chi_R)
                    L_mat = R.conj().T
                    Ap = ts[k - 1]
                    ts[k - 1] = (Ap.reshape(-1, Ap.shape[2]) @ L_mat).reshape(Ap.shape[0], Ap.shape[1], chi_new)
            return MPS(tuple(ts), center=c)

        # General non-canonical input: sweep left 0..c-1 and right N-1..c+1
        for k in range(c):
            A = ts[k]
            chi_L, d, chi_R = A.shape
            Q, R = jnp.linalg.qr(A.reshape(chi_L * d, chi_R), mode="reduced")
            chi_new = Q.shape[1]
            ts[k] = Q.reshape(chi_L, d, chi_new)
            An = ts[k + 1]
            ts[k + 1] = (R @ An.reshape(An.shape[0], -1)).reshape(chi_new, An.shape[1], An.shape[2])
        for k in range(N - 1, c, -1):
            B = ts[k]
            chi_L, d, chi_R = B.shape
            Q, R = jnp.linalg.qr(B.reshape(chi_L, d * chi_R).conj().T, mode="reduced")
            chi_new = Q.shape[1]
            ts[k] = Q.conj().T.reshape(chi_new, d, chi_R)
            L_mat = R.conj().T
            Ap = ts[k - 1]
            ts[k - 1] = (Ap.reshape(-1, Ap.shape[2]) @ L_mat).reshape(Ap.shape[0], Ap.shape[1], chi_new)
        return MPS(tuple(ts), center=c)

    def inner(self, other: MPS) -> Array:
        r"""Compute exact inner product $\langle \mathrm{self} | \mathrm{other} \rangle$ in pure JAX."""
        if self.n_sites != other.n_sites:
            raise ValueError(f"MPS length mismatch: {self.n_sites} vs {other.n_sites}.")
        dtype = jnp.result_type(self.dtype, other.dtype)
        E = jnp.ones((1, 1), dtype=dtype)
        for Ak, Bk in zip(self.tensors, other.tensors, strict=True):
            E = _transfer_step_jax(E, Ak, None, Bk)
        return E[0, 0]

    def norm(self) -> Array:
        r"""Return Euclidean norm $\sqrt{\langle \psi | \psi \rangle}$."""
        if self.center is not None:
            return jnp.linalg.norm(self.tensors[self.center]).real
        return jnp.sqrt(jnp.maximum(jnp.real(self.inner(self)), 0.0))

    def normalize(self) -> MPS:
        """Return a unit-norm copy of this MPS."""
        if self.center is not None:
            c = self.center
            nrm = jnp.linalg.norm(self.tensors[c]).real
            safe = jnp.where(nrm > 0.0, nrm, 1.0)
            ts = list(self.tensors)
            ts[c] = ts[c] / safe
            return MPS(tuple(ts), center=c)
        can = self.canonicalize(0)
        return can.normalize()

    def entanglement_entropy(self, bond: int) -> Array:
        r"""Compute von Neumann entanglement entropy (in nats) across cut `(bond, bond + 1)`."""
        N = self.n_sites
        b = int(bond)
        if not (0 <= b < N - 1):
            raise ValueError(f"bond must be in 0..{N - 2}, got {bond}.")
        can = self.canonicalize(b).normalize()
        A = can.tensors[b]
        chi_L, d, chi_R = A.shape
        s = jnp.linalg.svd(A.reshape(chi_L * d, chi_R), compute_uv=False)
        p = s * s
        p = p / jnp.maximum(jnp.sum(p), 1e-300)
        safe = jnp.where(p > 1e-300, p, 1.0)
        return -jnp.sum(jnp.where(p > 1e-300, p * jnp.log(safe), 0.0))

    def to_dense(self) -> Array:
        """Contract the MPS into a flat state vector of shape `(prod(phys_dims),)`."""
        psi = self.tensors[0]  # (1, d0, chi1)
        for k in range(1, self.n_sites):
            Ak = self.tensors[k]  # (chi_k, d_k, chi_{k+1})
            psi = jnp.einsum("...a,asr->...sr", psi, Ak)
        return psi.reshape(-1)

    @classmethod
    def from_dense(
        cls,
        psi: Array,
        dims: Sequence[int],
        *,
        max_bond: int | None = None,
        cutoff: float = 1e-13,
    ) -> MPS:
        """Factorize a dense state vector into a canonical pure-JAX `MPS` via sequential SVD."""
        dims_t = tuple(int(d) for d in dims)
        N = len(dims_t)
        if N < 1:
            raise ValueError("dims must be non-empty.")
        total_dim = 1
        for d in dims_t:
            total_dim *= d
        vec = jnp.asarray(psi).reshape(-1)
        if vec.shape[0] != total_dim:
            raise ValueError(f"Expected dense state of size {total_dim}, got {vec.shape[0]}.")
        if N == 1:
            return cls((vec.reshape(1, dims_t[0], 1),), center=0)

        tensors: list[Array] = []
        rem = vec.reshape(1, -1)
        chi_L = 1
        for k in range(N - 1):
            d_k = dims_t[k]
            mat = rem.reshape(chi_L * d_k, -1)
            U, s, Vh, _ = _svd_truncate_jax(mat, max_bond=max_bond, cutoff=cutoff)
            chi_new = int(s.shape[0])
            tensors.append(U.reshape(chi_L, d_k, chi_new))
            rem = s[:, None] * Vh
            chi_L = chi_new
        tensors.append(rem.reshape(chi_L, dims_t[-1], 1))
        return cls(tuple(tensors), center=N - 1).canonicalize(0)

    @classmethod
    def product_state(
        cls,
        local_vectors: Sequence[Array],
        *,
        normalize: bool = True,
    ) -> MPS:
        """Build a bond-dimension-1 product `MPS` from local state vectors `(v_0, ..., v_{N-1})`."""
        if not local_vectors:
            raise ValueError("product_state requires at least one local vector.")
        dtype = jnp.result_type(*(jnp.asarray(v).dtype for v in local_vectors))
        ts: list[Array] = []
        for v in local_vectors:
            arr = jnp.asarray(v, dtype=dtype).reshape(-1)
            if normalize:
                nrm = jnp.linalg.norm(arr).real
                arr = arr / jnp.where(nrm > 0.0, nrm, 1.0)
            ts.append(arr[None, :, None])
        return cls(tuple(ts), center=0 if normalize else None)

    @classmethod
    def random_sector_fermion(
        cls,
        n_sites: int,
        n_dn: int,
        n_up: int,
        *,
        is_complex: bool = False,
        seed: int = 42,
    ) -> MPS:
        r"""Build a small-bond normalized spinful fermion `MPS` strictly inside $(N_\downarrow, N_\uparrow)$.

        Superposes staggered AFM/Néel, checkerboard CDW/doublon, and deterministic
        random sector-pure configurations so initial particle-number variance is
        identically zero and both AFM and CDW basins have nonzero initial overlap.
        """
        N = int(n_sites)
        if N < 1:
            raise ValueError(f"Expected n_sites >= 1, got {N}.")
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

        configs: list[tuple[int, ...]] = []

        def _add(cfg: tuple[int, ...]) -> None:
            if cfg not in configs:
                configs.append(cfg)

        even = list(range(0, N, 2))
        odd = list(range(1, N, 2))
        even_first = even + odd
        odd_first = odd + even

        _add(_encode(odd_first[:n_dn], even_first[:n_up]))
        _add(_encode(even_first[:n_dn], odd_first[:n_up]))
        _add(_encode(even_first[:n_dn], even_first[:n_up]))
        _add(_encode(odd_first[:n_dn], odd_first[:n_up]))
        for _ in range(4):
            dn_r = rng.choice(N, size=n_dn, replace=False) if n_dn > 0 else []
            up_r = rng.choice(N, size=n_up, replace=False) if n_up > 0 else []
            _add(_encode(dn_r, up_r))

        M = len(configs)
        dtype = np.complex128 if is_complex else np.float64
        weights = (rng.normal(size=M) + 1j * rng.normal(size=M)) if is_complex else rng.normal(size=M)
        weights = weights / np.linalg.norm(weights)

        if N == 1:
            v = np.zeros((1, 4, 1), dtype=dtype)
            for m, cfg in enumerate(configs):
                v[0, cfg[0], 0] += weights[m]
            return cls((jnp.asarray(v),), center=0).normalize()

        ts: list[Array] = []
        for k in range(N):
            if k == 0:
                W = np.zeros((1, 4, M), dtype=dtype)
                for m, cfg in enumerate(configs):
                    W[0, cfg[0], m] = weights[m]
            elif k == N - 1:
                W = np.zeros((M, 4, 1), dtype=dtype)
                for m, cfg in enumerate(configs):
                    W[m, cfg[k], 0] = 1.0
            else:
                W = np.zeros((M, 4, M), dtype=dtype)
                for m, cfg in enumerate(configs):
                    W[m, cfg[k], m] = 1.0
            ts.append(jnp.asarray(W))
        return cls(tuple(ts), center=None).canonicalize(0).normalize()

    @classmethod
    def random_sector_spinless(
        cls,
        n_sites: int,
        n_particles: int,
        *,
        is_complex: bool = False,
        seed: int = 42,
    ) -> MPS:
        """Build a small-bond normalized spinless fermion `MPS` strictly inside fixed particle sector."""
        N = int(n_sites)
        if not (0 <= n_particles <= N):
            raise ValueError(f"Invalid n_particles={n_particles} for n_sites={N}.")
        rng = np.random.default_rng(seed)

        def _encode(occ_sites: Sequence[int]) -> tuple[int, ...]:
            code = [0] * N
            for s in occ_sites:
                code[int(s)] = 1
            return tuple(code)

        configs: list[tuple[int, ...]] = []

        def _add(cfg: tuple[int, ...]) -> None:
            if cfg not in configs:
                configs.append(cfg)

        even = list(range(0, N, 2))
        odd = list(range(1, N, 2))
        _add(_encode((even + odd)[:n_particles]))
        _add(_encode((odd + even)[:n_particles]))
        for _ in range(6):
            r = rng.choice(N, size=n_particles, replace=False) if n_particles > 0 else []
            _add(_encode(r))

        M = len(configs)
        dtype = np.complex128 if is_complex else np.float64
        weights = (rng.normal(size=M) + 1j * rng.normal(size=M)) if is_complex else rng.normal(size=M)
        weights = weights / np.linalg.norm(weights)

        if N == 1:
            v = np.zeros((1, 2, 1), dtype=dtype)
            for m, cfg in enumerate(configs):
                v[0, cfg[0], 0] += weights[m]
            return cls((jnp.asarray(v),), center=0).normalize()

        ts: list[Array] = []
        for k in range(N):
            if k == 0:
                W = np.zeros((1, 2, M), dtype=dtype)
                for m, cfg in enumerate(configs):
                    W[0, cfg[0], m] = weights[m]
            elif k == N - 1:
                W = np.zeros((M, 2, 1), dtype=dtype)
                for m, cfg in enumerate(configs):
                    W[m, cfg[k], 0] = 1.0
            else:
                W = np.zeros((M, 2, M), dtype=dtype)
                for m, cfg in enumerate(configs):
                    W[m, cfg[k], m] = 1.0
            ts.append(jnp.asarray(W))
        return cls(tuple(ts), center=None).canonicalize(0).normalize()

    @classmethod
    def random(
        cls,
        dims: Sequence[int],
        bond_dim: int = 8,
        *,
        is_complex: bool = False,
        seed: int = 42,
    ) -> MPS:
        """Build a normalized random canonical `MPS` with physical dimensions `dims`."""
        dims_t = tuple(int(d) for d in dims)
        N = len(dims_t)
        rng = np.random.default_rng(seed)
        chis = [1]
        for k in range(N - 1):
            c_left = min(bond_dim, chis[-1] * dims_t[k])
            chis.append(c_left)
        chis.append(1)
        for k in range(N - 1, 0, -1):
            chis[k] = min(chis[k], chis[k + 1] * dims_t[k])

        ts: list[Array] = []
        for k in range(N):
            shape = (chis[k], dims_t[k], chis[k + 1])
            arr = (
                rng.normal(size=shape) + 1j * rng.normal(size=shape)
                if is_complex
                else rng.normal(size=shape)
            )
            ts.append(jnp.asarray(arr))
        return cls(tuple(ts), center=None).canonicalize(0).normalize()

    # ------------------------------------------------------------------
    # Generic pure-JAX canonical observable sweeps
    # ------------------------------------------------------------------

    def expect_local(self, ops: Array | Sequence[Array]) -> Array:
        r"""Compute 1-site expectation values $\langle O_k \rangle$ across all sites in one $O(N \chi^3 d)$ sweep."""
        N = self.n_sites
        op_list = _normalize_site_ops(ops, N, allow_none=False)
        can = self.canonicalize(0).normalize()
        As = can.tensors

        vals: list[Array] = []
        A_cur = As[0]
        for k in range(N):
            op_k = op_list[k]
            assert op_k is not None
            B = _apply_local_op_jax(op_k, A_cur)
            vals.append(jnp.sum(A_cur.conj() * B))
            if k < N - 1:
                chi_L, d, chi_R = A_cur.shape
                _, R = jnp.linalg.qr(A_cur.reshape(chi_L * d, chi_R), mode="reduced")
                An = As[k + 1]
                A_cur = (R @ An.reshape(An.shape[0], -1)).reshape(R.shape[0], An.shape[1], An.shape[2])
        return jnp.stack(vals)

    def expect_two_site(
        self,
        op_left: Array | Sequence[Array],
        op_right: Array | Sequence[Array],
        *,
        string_op: Array | Sequence[Array | None] | None = None,
        diag_op: Array | Sequence[Array] | None = None,
        reverse_op_left: Array | Sequence[Array] | None = None,
        reverse_op_right: Array | Sequence[Array] | None = None,
        hermitian: bool = True,
    ) -> Array:
        r"""Compute `(N, N)` two-site expectation matrix in one $O(N^2 \chi^3 d)$ canonical sweep.

        For $a < b$, evaluates
        $M_{ab} = \langle \psi | O^{(L)}_a \bigl(\prod_{a < k < b} S_k\bigr) O^{(R)}_b | \psi \rangle$.
        For $a = b$, uses `diag_op[a]` if provided, otherwise `op_left[a] @ op_right[a]`.
        For $a > b$:
        - If `hermitian=True` (and no `reverse_op_left` given): sets $M_{ba} = M_{ab}^*$.
        - Else if `reverse_op_left` and `reverse_op_right` are provided: evaluates
          $M_{ba}$ in the same sweep with those operators.
        - Else: evaluates $M_{ba}$ by swapping `op_left` and `op_right` (exact for
          commuting bosonic/spin/density operators).
        """
        N = self.n_sites
        left_ops = _normalize_site_ops(op_left, N)
        right_ops = _normalize_site_ops(op_right, N)
        str_ops = _normalize_site_ops(string_op, N, allow_none=True)
        diag_ops = _normalize_site_ops(diag_op, N) if diag_op is not None else None

        compute_rev = (not hermitian) or (reverse_op_left is not None)
        if compute_rev:
            rev_left = _normalize_site_ops(
                op_right if reverse_op_left is None else reverse_op_left, N
            )
            rev_right = _normalize_site_ops(
                op_left if reverse_op_right is None else reverse_op_right, N
            )
        else:
            rev_left = rev_right = None

        can = self.canonicalize(0).normalize()
        As = can.tensors

        dtypes = [self.dtype]
        for lst in (left_ops, right_ops, str_ops, diag_ops or [], rev_left or [], rev_right or []):
            for o in lst:
                if o is not None:
                    dtypes.append(o.dtype)
        out_dtype = jnp.result_type(*dtypes)

        rows: list[list[Array]] = [[jnp.zeros((), dtype=out_dtype) for _ in range(N)] for _ in range(N)]
        A_cur = As[0]
        for a in range(N):
            chi_L, d, chi_R = A_cur.shape
            if diag_ops is not None:
                d_op = diag_ops[a]
            else:
                lo_a, ro_a = left_ops[a], right_ops[a]
                assert lo_a is not None and ro_a is not None
                if lo_a.ndim == 1 and ro_a.ndim == 1:
                    d_op = lo_a * ro_a
                else:
                    lo_m = jnp.diag(lo_a) if lo_a.ndim == 1 else lo_a
                    ro_m = jnp.diag(ro_a) if ro_a.ndim == 1 else ro_a
                    d_op = lo_m @ ro_m
            rows[a][a] = jnp.sum(A_cur.conj() * _apply_local_op_jax(d_op, A_cur)).astype(out_dtype)

            if a < N - 1:
                A_flat_H = A_cur.reshape(chi_L * d, chi_R).conj().T
                E_fwd = A_flat_H @ _apply_local_op_jax(left_ops[a], A_cur).reshape(chi_L * d, chi_R)
                E_rev = (
                    A_flat_H @ _apply_local_op_jax(rev_left[a], A_cur).reshape(chi_L * d, chi_R)
                    if compute_rev and rev_left is not None
                    else None
                )
                for b in range(a + 1, N):
                    Ab = As[b]
                    v_ab = _close_right_identity_jax(E_fwd, Ab, right_ops[b], Ab).astype(out_dtype)
                    rows[a][b] = v_ab
                    if compute_rev and E_rev is not None and rev_right is not None:
                        v_ba = _close_right_identity_jax(E_rev, Ab, rev_right[b], Ab).astype(out_dtype)
                        rows[b][a] = v_ba
                    else:
                        rows[b][a] = jnp.conj(v_ab)

                    if b < N - 1:
                        E_fwd = _transfer_step_jax(E_fwd, Ab, str_ops[b], Ab)
                        if E_rev is not None:
                            E_rev = _transfer_step_jax(E_rev, Ab, str_ops[b], Ab)

                _, R = jnp.linalg.qr(A_cur.reshape(chi_L * d, chi_R), mode="reduced")
                An = As[a + 1]
                A_cur = (R @ An.reshape(An.shape[0], -1)).reshape(R.shape[0], An.shape[1], An.shape[2])

        return jnp.stack([jnp.stack(r) for r in rows])

    # ------------------------------------------------------------------
    # Lazy quimb interop
    # ------------------------------------------------------------------

    @classmethod
    def from_quimb(cls, q_mps: Any) -> MPS:
        """Convert a `quimb.tensor.MatrixProductState` into a pure-JAX `MPS` (no `quimb` import)."""
        if isinstance(q_mps, cls):
            return q_mps
        N = int(q_mps.L)
        ts: list[Array] = []
        for p in range(N):
            t = q_mps[p]
            phys = q_mps.site_ind(p)
            left = next(iter(set(q_mps[p - 1].inds) & set(t.inds))) if p > 0 else None
            right = next(iter(set(t.inds) & set(q_mps[p + 1].inds))) if p < N - 1 else None
            perm = [ind for ind in (left, phys, right) if ind is not None]
            arr = np.asarray(t.transpose(*perm).data)
            if p == 0:
                arr = arr[None, :, :]
            if p == N - 1:
                arr = arr[:, :, None]
            ts.append(jnp.asarray(arr))
        return cls(tuple(ts), center=None)

    def to_quimb(self) -> Any:
        """Convert this pure-JAX `MPS` into a `quimb.tensor.MatrixProductState` (lazy `quimb` import)."""
        qtn = _require_quimb()
        N = self.n_sites
        if N == 1:
            arrs = [np.asarray(self.tensors[0])[0, :, 0]]
            return qtn.MatrixProductState(arrs, shape="p")
        arrs = []
        for k, t in enumerate(self.tensors):
            a = np.asarray(t)
            if k == 0:
                arrs.append(a[0])  # (d, chi_R) -> quimb shape='lrp' expects (chi_R, d)
            elif k == N - 1:
                arrs.append(a[:, :, 0])  # (chi_L, d)
            else:
                arrs.append(a)  # (chi_L, d, chi_R)
        # Note: quimb shape='lpr' matches (chi_L, d, chi_R), with site 0 -> (d, chi_R) and site N-1 -> (chi_L, d)!
        return qtn.MatrixProductState(arrs, shape="lpr")


# ---------------------------------------------------------------------------
# Pure-JAX MPO PyTree
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class MPO:
    r"""Pure-JAX Matrix Product Operator PyTree with canonical `(D_L, D_R, d_bra, d_ket)` tensors.

    `expect(mps)` is end-to-end differentiable under `jax.grad` with respect to
    both `MPO` tensors and `MPS` tensors.
    """

    tensors: tuple[Array, ...]

    def __post_init__(self) -> None:
        ts = tuple(jnp.asarray(t) for t in self.tensors)
        if not ts:
            raise ValueError("MPO requires at least one site tensor.")
        for k, t in enumerate(ts):
            if t.ndim != 4:
                raise ValueError(
                    f"MPO tensor at site {k} must have rank 4 (D_L, D_R, d_bra, d_ket), got {t.shape}."
                )
        if ts[0].shape[0] != 1 or ts[-1].shape[1] != 1:
            raise ValueError(
                f"MPO boundary bond dims must be 1, got left={ts[0].shape[0]}, right={ts[-1].shape[1]}."
            )
        for k in range(len(ts) - 1):
            if ts[k].shape[1] != ts[k + 1].shape[0]:
                raise ValueError(
                    f"MPO bond mismatch between site {k} ({ts[k].shape[1]}) and {k + 1} ({ts[k + 1].shape[0]})."
                )
        object.__setattr__(self, "tensors", ts)

    @property
    def n_sites(self) -> int:
        return len(self.tensors)

    @property
    def phys_dims(self) -> tuple[int, ...]:
        return tuple(int(t.shape[2]) for t in self.tensors)

    @property
    def bond_dims(self) -> tuple[int, ...]:
        return tuple(int(t.shape[1]) for t in self.tensors[:-1])

    @property
    def max_bond(self) -> int:
        return max(self.bond_dims, default=1)

    @property
    def dtype(self) -> Any:
        return jnp.result_type(*(t.dtype for t in self.tensors))

    def astype(self, dtype: Any) -> MPO:
        return MPO(tuple(t.astype(dtype) for t in self.tensors))

    def __mul__(self, scalar: Any) -> MPO:
        ts = list(self.tensors)
        ts[0] = ts[0] * scalar
        return MPO(tuple(ts))

    def __rmul__(self, scalar: Any) -> MPO:
        return self.__mul__(scalar)

    def __add__(self, other: MPO) -> MPO:
        """Exact direct sum of two MPOs of identical site structure."""
        if not isinstance(other, MPO):
            return NotImplemented
        if self.n_sites != other.n_sites or self.phys_dims != other.phys_dims:
            raise ValueError("Cannot add MPOs with mismatched site counts or physical dimensions.")
        N = self.n_sites
        dtype = jnp.result_type(self.dtype, other.dtype)
        if N == 1:
            return MPO((self.tensors[0].astype(dtype) + other.tensors[0].astype(dtype),))

        out: list[Array] = []
        for k in range(N):
            A = self.tensors[k].astype(dtype)
            B = other.tensors[k].astype(dtype)
            dL1, dR1, d_b, d_k = A.shape
            dL2, dR2, _, _ = B.shape
            if k == 0:
                W = jnp.concatenate([A, B], axis=1)  # (1, dR1+dR2, d_b, d_k)
            elif k == N - 1:
                W = jnp.concatenate([A, B], axis=0)  # (dL1+dL2, 1, d_b, d_k)
            else:
                z12 = jnp.zeros((dL1, dR2, d_b, d_k), dtype=dtype)
                z21 = jnp.zeros((dL2, dR1, d_b, d_k), dtype=dtype)
                top = jnp.concatenate([A, z12], axis=1)
                bot = jnp.concatenate([z21, B], axis=1)
                W = jnp.concatenate([top, bot], axis=0)
            out.append(W)
        return MPO(tuple(out))

    def matrix_element(self, bra: MPS, ket: MPS) -> Array:
        r"""Compute exact complex matrix element $\langle \mathrm{bra} | H | \mathrm{ket} \rangle$."""
        if bra.n_sites != self.n_sites or ket.n_sites != self.n_sites:
            raise ValueError("MPO/MPS site count mismatch.")
        dtype = jnp.result_type(self.dtype, bra.dtype, ket.dtype)
        L = jnp.ones((1, 1, 1), dtype=dtype)
        for Ab, Wk, Ak in zip(bra.tensors, self.tensors, ket.tensors, strict=True):
            L = _advance_left_env_jax(L, Ak, Wk, A_bra=Ab)
        return L[0, 0, 0]

    def expect(self, mps: MPS, *, normalize: bool = True, real: bool = True) -> Array:
        r"""Compute differentiable expectation value $\langle \psi | H | \psi \rangle / \langle \psi | \psi \rangle$.

        Uses smooth contraction without QR/SVD gauge fixing so `jax.grad` works
        directly with respect to both `MPO` tensors and `MPS` tensors.
        """
        val = self.matrix_element(mps, mps)
        if normalize:
            nrm2 = jnp.real(mps.inner(mps))
            val = val / jnp.where(nrm2 > 0.0, nrm2, 1.0)
        return jnp.real(val) if real else val

    def apply(
        self,
        mps: MPS,
        *,
        max_bond: int | None = None,
        cutoff: float = 1e-12,
    ) -> MPS:
        r"""Compute exact/compressed $|H \psi\rangle$ via direct contraction + QR/SVD compression."""
        if mps.n_sites != self.n_sites:
            raise ValueError(f"MPO ({self.n_sites}) and MPS ({mps.n_sites}) length mismatch.")
        N = self.n_sites
        ts: list[Array] = []
        for Wk, Ak in zip(self.tensors, mps.tensors, strict=True):
            # Wk: (D_L, D_R, d_bra, d_ket), Ak: (chi_L, d_ket, chi_R)
            # -> (D_L, chi_L, d_bra, D_R, chi_R)
            D_L, D_R, d_bra, _ = Wk.shape
            chi_L, _, chi_R = Ak.shape
            C = jnp.einsum("wrus,lsq->wlurq", Wk, Ak)
            ts.append(C.reshape(D_L * chi_L, d_bra, D_R * chi_R))

        if N == 1:
            return MPS(tuple(ts), center=0)

        # Right-QR sweep (exact) followed by left-to-right truncated SVD sweep
        for k in range(N - 1, 0, -1):
            B = ts[k]
            cL, d, cR = B.shape
            Q, R = jnp.linalg.qr(B.reshape(cL, d * cR).conj().T, mode="reduced")
            c_new = Q.shape[1]
            ts[k] = Q.conj().T.reshape(c_new, d, cR)
            L_mat = R.conj().T
            Ap = ts[k - 1]
            ts[k - 1] = (Ap.reshape(-1, Ap.shape[2]) @ L_mat).reshape(Ap.shape[0], Ap.shape[1], c_new)

        if max_bond is None and cutoff <= 0.0:
            return MPS(tuple(ts), center=0)

        for k in range(N - 1):
            A = ts[k]
            cL, d, cR = A.shape
            U, s, Vh, _ = _svd_truncate_jax(
                A.reshape(cL * d, cR), max_bond=max_bond, cutoff=cutoff
            )
            c_new = int(s.shape[0])
            ts[k] = U.reshape(cL, d, c_new)
            SVh = s[:, None] * Vh
            An = ts[k + 1]
            ts[k + 1] = (SVh @ An.reshape(An.shape[0], -1)).reshape(c_new, An.shape[1], An.shape[2])
        return MPS(tuple(ts), center=N - 1)

    def compress(
        self,
        *,
        cutoff: float = 1e-12,
        max_bond: int | None = None,
    ) -> MPO:
        """Pure-JAX right-QR + left-SVD MPO compression preserving Hilbert–Schmidt norm."""
        N = self.n_sites
        if N <= 1 or (cutoff <= 0.0 and max_bond is None):
            return self

        # View each W[k] (D_L, D_R, d_b, d_k) as (D_L, d_b * d_k, D_R)
        shapes_phys = [(int(t.shape[2]), int(t.shape[3])) for t in self.tensors]
        mats = [
            jnp.transpose(t, (0, 2, 3, 1)).reshape(t.shape[0], t.shape[2] * t.shape[3], t.shape[1])
            for t in self.tensors
        ]

        # 1. Exact right-canonicalization via reduced QR
        for k in range(N - 1, 0, -1):
            B = mats[k]
            dL, dp, dR = B.shape
            Q, R = jnp.linalg.qr(B.reshape(dL, dp * dR).conj().T, mode="reduced")
            d_new = Q.shape[1]
            mats[k] = Q.conj().T.reshape(d_new, dp, dR)
            L_mat = R.conj().T
            Ap = mats[k - 1]
            mats[k - 1] = (Ap.reshape(-1, Ap.shape[2]) @ L_mat).reshape(Ap.shape[0], Ap.shape[1], d_new)

        # 2. Left-to-right truncated SVD
        for k in range(N - 1):
            A = mats[k]
            dL, dp, dR = A.shape
            U, s, Vh, _ = _svd_truncate_jax(
                A.reshape(dL * dp, dR), max_bond=max_bond, cutoff=cutoff
            )
            d_new = int(s.shape[0])
            mats[k] = U.reshape(dL, dp, d_new)
            SVh = s[:, None] * Vh
            An = mats[k + 1]
            mats[k + 1] = (SVh @ An.reshape(An.shape[0], -1)).reshape(d_new, An.shape[1], An.shape[2])

        # Reshape back to canonical (D_L, D_R, d_bra, d_ket)
        out = [
            jnp.transpose(m.reshape(m.shape[0], db, dk, m.shape[2]), (0, 3, 1, 2))
            for m, (db, dk) in zip(mats, shapes_phys, strict=True)
        ]
        return MPO(tuple(out))

    def to_dense(self) -> Array:
        """Contract MPO into its exact dense `(prod(d_bra), prod(d_ket))` matrix."""
        W = self.tensors[0][0]  # (D_R, d_b0, d_k0)
        bra_dim = int(W.shape[1])
        ket_dim = int(W.shape[2])
        # Track shape (bra_dim, ket_dim, D_R)
        cur = jnp.transpose(W, (1, 2, 0))
        for k in range(1, self.n_sites):
            Wk = self.tensors[k]  # (D_L, D_R, d_b, d_k)
            _, D_R, db, dk = Wk.shape
            cur = jnp.einsum("ijw,wvab->iajbv", cur, Wk).reshape(bra_dim * db, ket_dim * dk, D_R)
            bra_dim *= db
            ket_dim *= dk
        return cur[:, :, 0]

    @classmethod
    def from_quimb(cls, q_mpo: Any) -> MPO:
        """Convert a `quimb.tensor.MatrixProductOperator` into a pure-JAX `MPO` (no `quimb` import)."""
        if isinstance(q_mpo, cls):
            return q_mpo
        N = int(q_mpo.L)
        ts: list[Array] = []
        for p in range(N):
            t = q_mpo[p]
            u_ind = q_mpo.upper_ind(p)
            l_ind = q_mpo.lower_ind(p)
            left = next(iter(set(q_mpo[p - 1].inds) & set(t.inds))) if p > 0 else None
            right = next(iter(set(t.inds) & set(q_mpo[p + 1].inds))) if p < N - 1 else None
            perm = [ind for ind in (left, right, u_ind, l_ind) if ind is not None]
            arr = np.asarray(t.transpose(*perm).data)
            if p == 0:
                arr = arr[None, :, :, :]
            if p == N - 1:
                arr = arr[:, None, :, :]
            ts.append(jnp.asarray(arr))
        return cls(tuple(ts))

    def to_quimb(self) -> Any:
        """Convert this pure-JAX `MPO` into a `quimb.tensor.MatrixProductOperator` (lazy `quimb` import)."""
        qtn = _require_quimb()
        N = self.n_sites
        if N == 1:
            return qtn.MatrixProductOperator([np.asarray(self.tensors[0])[0, 0]], shape="ud")
        arrs = []
        for k, t in enumerate(self.tensors):
            a = np.asarray(t)
            if k == 0:
                arrs.append(a[0])  # (D_R, d_bra, d_ket)
            elif k == N - 1:
                arrs.append(a[:, 0])  # (D_L, d_bra, d_ket)
            else:
                arrs.append(a)  # (D_L, D_R, d_bra, d_ket)
        return qtn.MatrixProductOperator(arrs, shape="lrud")


__all__ = [
    "MPO",
    "MPS",
    "_advance_left_env_jax",
    "_advance_right_env_jax",
    "_apply_local_op_jax",
    "_close_right_identity_jax",
    "_require_quimb",
    "_svd_truncate_jax",
    "_transfer_step_jax",
]
