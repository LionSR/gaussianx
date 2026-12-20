r"""MPS expectation values from one transfer-matrix kernel (`gaussianx.tn.observables`).

`MPSTransfer` holds the left and right environments of
$\langle \mathrm{bra} | \prod_k B_k | \mathrm{ket} \rangle$ on an open `quimb`
MPS with any local dimensions. It evaluates one-site insertions, ordered
two-site insertions with a string operator between them (Jordan–Wigner parity
for fermions), weighted sums of two-site insertions, and products over a window.
The correlators below are operator tables of a `LocalSite` evaluated by it:

- `mps_expect_local`, `mps_expect_two_site`: arbitrary local operators,
- `mps_fermion_correlations`: one-body density matrices and density–density
  correlators of `SpinfulFermionSite` and `SpinlessFermionSite` chains,
- `mps_spin_correlations`: $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$ on
  `SpinfulFermionSite` and `SpinSite` chains,
- `mps_moments`, `mps_pair_correlations`, `mps_density_density_time_derivative`:
  the spinful-fermion quantities consumed by `QuimbMPSBackend`.

`mps_expect_mpo` and `mps_entanglement_entropy` delegate to `quimb`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterMoments,
    PairCorrelations,
)
from .mpo_builder import (
    _inverse_order,
    _require_quimb,
    build_effective_hubbard_mpo,
    normalize_site_order,
)
from .sites import LocalSite, SpinfulFermionSite

# Upper bound on the bytes held by the open left chains of one `MPSTransfer.pairs` block.
_PAIR_BLOCK_BYTES = 1 << 28

# Flavor suffixes of the fermion operator tables: `c{f}`, `c{f}_dag_F`, `n{f}`.
_FERMION_FLAVORS = {"spinful_fermion": ("_dn", "_up"), "spinless_fermion": ("",)}


def extract_mps_arrays(
    mps: Any, *, canonicalize_left_end: bool = False, normalize: bool = False
) -> list[np.ndarray]:
    """Extract `quimb` MPS site tensors in canonical `(chi_L, d_p, chi_R)` axis order without mutating `mps`."""
    mps_c = mps.copy()
    N = mps_c.L
    if canonicalize_left_end and N > 1:
        mps_c.canonicalize(0, inplace=True)
    if normalize:
        nrm = float(np.real(mps_c.norm()))
        if nrm > 0.0:
            mps_c[0].modify(data=mps_c[0].data / nrm)

    arrays: list[np.ndarray] = []
    for p in range(N):
        t = mps_c[p]
        phys = mps_c.site_ind(p)
        left = next(iter(set(mps_c[p - 1].inds) & set(t.inds))) if p > 0 else None
        right = next(iter(set(t.inds) & set(mps_c[p + 1].inds))) if p < N - 1 else None
        perm = [ind for ind in (left, phys, right) if ind is not None]
        arr = np.asarray(t.transpose(*perm).data)
        if N == 1:
            arr = arr[None, :, None]
        elif p == 0:
            arr = arr[None, :, :]
        elif p == N - 1:
            arr = arr[:, :, None]
        arrays.append(arr)
    return arrays


def extract_mpo_arrays(mpo: Any) -> list[np.ndarray]:
    """Extract `quimb` MPO site tensors in canonical `(D_L, D_R, d_upper, d_lower)` = `(l, r, row, col)` order."""
    N = mpo.L
    arrays: list[np.ndarray] = []
    for p in range(N):
        t = mpo[p]
        u_ind = mpo.upper_ind(p)
        l_ind = mpo.lower_ind(p)
        left = next(iter(set(mpo[p - 1].inds) & set(t.inds))) if p > 0 else None
        right = next(iter(set(t.inds) & set(mpo[p + 1].inds))) if p < N - 1 else None
        perm = [ind for ind in (left, right, u_ind, l_ind) if ind is not None]
        arr = np.asarray(t.transpose(*perm).data)
        if N == 1:
            arr = arr[None, None, :, :]
        elif p == 0:
            arr = arr[None, :, :, :]
        elif p == N - 1:
            arr = arr[:, None, :, :]
        arrays.append(arr)
    return arrays


def _site_ops(site: LocalSite, *names: str) -> list[np.ndarray]:
    """Return named operators of `site` as 64-bit NumPy matrices."""
    with jax.enable_x64():
        return [np.asarray(site.op(name)) for name in names]


def _as_matrix(op: Any) -> np.ndarray:
    arr = np.asarray(op)
    return np.diag(arr) if arr.ndim == 1 else arr


def _per_site(op: Any, n_sites: int) -> list[np.ndarray | None]:
    """Broadcast `None`, a `(d, d)` matrix, a `(d,)` diagonal, or a length-`n_sites` sequence of them."""
    if op is None:
        return [None] * n_sites
    if isinstance(op, (list, tuple)):
        if len(op) != n_sites:
            raise ValueError(f"Expected {n_sites} site operators, got {len(op)}.")
        return [None if o is None else _as_matrix(o) for o in op]
    return [_as_matrix(op)] * n_sites


class MPSTransfer:
    r"""Transfer environments of $\langle \mathrm{bra} | \prod_k B_k | \mathrm{ket} \rangle$ on an open MPS.

    Site tensors have axes `(chi_L, d, chi_R)` in MPS order, and the local
    dimension may change from site to site. The background operators $B_k$
    (default identity) act on every site that carries no insertion. Operators
    are `(d, d)` matrices, `(d,)` diagonals, or length-`N` sequences of them
    indexed by MPS position. An insertion entry `None` gives zero at that site;
    a string or background entry `None` is the identity. Values are not divided
    by $\langle \mathrm{bra} | \mathrm{ket} \rangle$.

    Building the environments costs $O(N \chi^3 d)$, `local` and `product` cost
    $O(N \chi^3 d)$, and `pairs` costs $O(N^2 \chi^3 d)$ per left operator, or
    $O(K N \chi^3 d)$ for `K` weight rows. `step_left` and `step_right` advance
    batched left or right environments across a single site for custom sweeps.
    """

    def __init__(
        self,
        bra: Sequence[np.ndarray],
        ket: Sequence[np.ndarray] | None = None,
        *,
        background: Any = None,
    ) -> None:
        self.bra = [np.asarray(a) for a in bra]
        self.ket = self.bra if ket is None else [np.asarray(a) for a in ket]
        N = len(self.bra)
        if len(self.ket) != N:
            raise ValueError(f"bra has {N} sites but ket has {len(self.ket)}.")
        self.n_sites = N
        self.background = _per_site(background, N)
        conj = [a.conj() for a in self.bra]
        self._bra_r = [c.reshape(-1, c.shape[2]) for c in conj]
        self._bra_h = [b.T for b in self._bra_r]
        self.dtype = np.result_type(
            *self.bra, *self.ket, *(b for b in self.background if b is not None)
        )
        self.left = [np.ones((1, 1), self.dtype)]
        for k in range(N):
            self.left.append(self.step_left(self.left[k], k, self.background[k]))
        self.right = [np.ones((1, 1), self.dtype)] * (N + 1)
        for k in range(N - 1, -1, -1):
            self.right[k] = self.step_right(self.right[k + 1], k, self.background[k])

    @classmethod
    def from_mps(cls, mps: Any, *, ket: Any = None, background: Any = None) -> MPSTransfer:
        """Use `mps` canonicalized and normalized, or, with `ket`, both `quimb` MPS as given."""
        if ket is None:
            arrays = extract_mps_arrays(mps, canonicalize_left_end=True, normalize=True)
            return cls(arrays, background=background)
        return cls(extract_mps_arrays(mps), extract_mps_arrays(ket), background=background)

    @property
    def total(self) -> Any:
        r"""Return $\langle \mathrm{bra} | \prod_k B_k | \mathrm{ket} \rangle$."""
        return self.left[-1][0, 0]

    def _apply(self, k: int, op: Any) -> np.ndarray:
        return self.ket[k] if op is None else _as_matrix(op) @ self.ket[k]

    def step_left(self, E: np.ndarray, k: int, op: Any = None) -> np.ndarray:
        r"""Advance left environments across MPS site `k`, `op` acting on the ket.

        Parameters
        ----------
        E : np.ndarray
            Left environments of shape `(..., chi_bra_k, chi_ket_k)` at bond `k`.
        k : int
            MPS site index in `0..n_sites - 1`.
        op : array_like or None, optional
            Local `(d, d)` matrix, `(d,)` diagonal, or `None` for the identity.

        Returns
        -------
        np.ndarray
            Updated left environments of shape `(..., chi_bra_{k+1}, chi_ket_{k+1})`.
        """
        E_arr = np.asarray(E)
        K = self._apply(k, op)
        chi_k, d, chi_r = K.shape
        EK = (E_arr.reshape(-1, chi_k) @ K.reshape(chi_k, d * chi_r)).reshape(
            *E_arr.shape[:-2], E_arr.shape[-2] * d, chi_r
        )
        return self._bra_h[k] @ EK

    def step_right(self, R: np.ndarray, k: int, op: Any = None) -> np.ndarray:
        r"""Advance right environments across MPS site `k`, `op` acting on the ket.

        Parameters
        ----------
        R : np.ndarray
            Right environments of shape `(..., chi_bra_{k+1}, chi_ket_{k+1})` at
            bond `k + 1`.
        k : int
            MPS site index in `0..n_sites - 1`.
        op : array_like or None, optional
            Local `(d, d)` matrix, `(d,)` diagonal, or `None` for the identity.

        Returns
        -------
        np.ndarray
            Updated right environments of shape `(..., chi_bra_k, chi_ket_k)`.
        """
        R_arr = np.asarray(R)
        K = self._apply(k, op)
        chi_k, d, chi_r = K.shape
        BR = self._bra_r[k] @ R_arr
        return (BR.reshape(-1, d * chi_r) @ K.reshape(chi_k, d * chi_r).T).reshape(
            *R_arr.shape[:-2], self.bra[k].shape[0], chi_k
        )

    def _zeros(self, k: int) -> np.ndarray:
        return np.zeros((self.bra[k].shape[0], self.ket[k].shape[0]), self.dtype)

    def _result_type(self, tables: Sequence[Sequence[np.ndarray | None]], *extra: Any) -> Any:
        ops = (o for t in tables for o in t if o is not None)
        return np.result_type(self.dtype, *ops, *extra)

    def local(self, ops: Sequence[Any]) -> np.ndarray:
        r"""Return `(n_ops, N)` values $\langle \cdots B_{k-1} O_k B_{k+1} \cdots \rangle$."""
        N = self.n_sites
        tables = [_per_site(op, N) for op in ops]
        out = np.zeros((len(tables), N), self._result_type(tables))
        for k in range(N):
            for i, table in enumerate(tables):
                if table[k] is not None:
                    out[i, k] = np.sum(self.left[k] * self.step_right(self.right[k + 1], k, table[k]))
        return out

    def pairs(
        self,
        left: Sequence[Any],
        right: Sequence[Any],
        *,
        string: Any = None,
        weights: Any = None,
    ) -> np.ndarray:
        r"""Return ordered two-site values with `string` $S$ between the insertions.

        Without `weights`, returns `out[l, r, p, q]`
        $= \langle \cdots X^{(l)}_p S_{p+1} \cdots S_{q-1} Y^{(r)}_q \cdots \rangle$
        for $p < q$ and zero for $p \ge q$. With `weights` of shape `(K, N)`,
        returns `out[k, l, r, q]` $= \sum_{p<q} w_{kp} \langle \cdots \rangle$.
        The right operators add no transfer steps, so every pair of `left` and
        `right` costs the same as the left operators alone.
        """
        N = self.n_sites
        X = [_per_site(op, N) for op in left]
        Y = [_per_site(op, N) for op in right]
        S = _per_site(string, N)
        if weights is not None:
            W = np.asarray(weights)
            if W.ndim != 2 or W.shape[1] != N:
                raise ValueError(f"weights must have shape (K, {N}), got {W.shape}.")
            out = np.zeros((W.shape[0], len(X), len(Y), N), self._result_type(X + Y + [S], W))
            self._sweep(X, Y, S, 0, N, W, out)
            return out
        out = np.zeros((N, len(X), len(Y), N), self._result_type(X + Y + [S]))
        chi = max(max(a.shape[0], a.shape[2]) for a in (*self.bra, *self.ket))
        block = max(1, _PAIR_BLOCK_BYTES // (max(1, len(X)) * chi * chi * out.itemsize))
        for p0 in range(0, N, block):
            self._sweep(X, Y, S, p0, min(N, p0 + block), None, out[p0 : p0 + block])
        return out.transpose(1, 2, 0, 3)

    def _sweep(
        self,
        X: list[list[np.ndarray | None]],
        Y: list[list[np.ndarray | None]],
        S: list[np.ndarray | None],
        start: int,
        stop: int,
        W: np.ndarray | None,
        out: np.ndarray,
    ) -> None:
        """Open left chains at sites `start..stop-1` (or weighted by `W`) and close them at every later site."""
        N = self.n_sites
        E: np.ndarray | None = None
        for q in range(start, N):
            if E is not None:
                C = np.stack(
                    [
                        self._zeros(q) if y[q] is None else self.step_right(self.right[q + 1], q, y[q])
                        for y in Y
                    ]
                )
                n = E.shape[0]
                vals = E.reshape(n * len(X), -1) @ C.reshape(len(Y), -1).T
                out[:n, :, :, q] = vals.reshape(n, len(X), len(Y))
            if q == N - 1:
                break
            if E is not None:
                E = self.step_left(E, q, S[q])
            if W is None and q >= stop:
                continue
            if W is not None and not np.any(W[:, q]):
                continue
            new = np.stack(
                [
                    self._zeros(q + 1) if x[q] is None else self.step_left(self.left[q], q, x[q])
                    for x in X
                ]
            )
            if W is None:
                E = new[None] if E is None else np.concatenate([E, new[None]])
            else:
                new = W[:, q, None, None, None] * new[None]
                E = new if E is None else E + new

    def product(self, ops: Mapping[int, Any]) -> Any:
        r"""Return $\langle \prod_k O_k \rangle$ with `ops[k]` at MPS position `k` and the background elsewhere."""
        lo, hi = min(ops), max(ops)

        def op_at(k: int) -> np.ndarray | None:
            op = ops.get(k, self.background[k])
            return None if op is None else _as_matrix(op)

        E = self.left[lo]
        for k in range(lo, hi):
            E = self.step_left(E, k, op_at(k))
        return np.sum(E * self.step_right(self.right[hi + 1], hi, op_at(hi)))


def _inverse(order: Sequence[int]) -> np.ndarray:
    return np.asarray(_inverse_order(tuple(order)), dtype=np.int64)


def _in_mps_order(op: Any, order: Sequence[int]) -> Any:
    """Reorder a per-site operator sequence from physical to MPS order."""
    if isinstance(op, (list, tuple)):
        return [op[site] for site in order]
    return op


def _physical(mat: np.ndarray, order: Sequence[int]) -> np.ndarray:
    """Map trailing `(N, N)` axes from MPS order back to physical lattice order."""
    inv = _inverse(order)
    return mat[..., inv[:, None], inv[None, :]]


def _symmetric(upper: np.ndarray, lower: np.ndarray, diag: np.ndarray) -> np.ndarray:
    """Assemble `upper + lower.T` with `diag` on the diagonal (trailing two axes)."""
    out = (upper + np.swapaxes(lower, -1, -2)).astype(
        np.result_type(upper, lower, diag), copy=False
    )
    idx = np.arange(out.shape[-1])
    out[..., idx, idx] = diag
    return out


def mps_expect_mpo(mps: Any, mpo: Any) -> float:
    r"""Compute exact real expectation value $\langle\psi | H_{\mathrm{mpo}} | \psi\rangle / \langle\psi|\psi\rangle$."""
    qtn = _require_quimb()
    k = mps.copy()
    nrm = float(np.real(k.norm()))
    if nrm > 0.0:
        k[0].modify(data=k[0].data / nrm)
    if k.L == 1:
        v = np.asarray(k.to_dense()).ravel()
        H = np.asarray(mpo.to_dense())
        return float(np.real(np.vdot(v, H @ v)))
    return float(np.real(qtn.expec_TN_1D(k.H, mpo, k)))


def mps_entanglement_entropy(mps: Any, bond: int) -> float:
    r"""Return bipartite von Neumann entanglement entropy in nats across bond `(bond, bond + 1)`."""
    N = mps.L
    b = int(bond)
    if not (0 <= b < N - 1):
        raise ValueError(f"bond must be in 0..{N - 2}, got {bond}.")
    k = mps.copy()
    nrm = float(np.real(k.norm()))
    if nrm > 0.0:
        k[0].modify(data=k[0].data / nrm)
    # quimb.MatrixProductState.entropy(i) uses base-2 logarithms across left block of `i` sites.
    return float(k.entropy(b + 1)) * math.log(2.0)


def mps_expect_local(
    mps: Any,
    ops: Any,
    *,
    site_order: Sequence[int] | None = None,
) -> Array:
    r"""Compute local expectation values $\langle \psi | O_k | \psi \rangle$ for all sites in one $O(N \chi^3 d)$ sweep.

    Accepts either a single `(d, d)` matrix / `(d,)` diagonal vector broadcast to all
    sites, or a length-`N` sequence of per-site operators in physical order
    (supporting heterogeneous sites).
    """
    if ops is None:
        raise ValueError("Expected local operator or sequence of operators, got None.")
    order = normalize_site_order(mps.L, site_order)
    vals = MPSTransfer.from_mps(mps).local([_in_mps_order(ops, order)])[0]
    return jnp.asarray(vals[_inverse(order)])


def mps_expect_two_site(
    mps: Any,
    op_i: Any,
    op_j: Any,
    *,
    jw_string: Any = None,
    diag_op: Any = None,
    reverse_op_i: Any = None,
    reverse_op_j: Any = None,
    hermitian: bool = True,
    site_order: Sequence[int] | None = None,
) -> Array:
    r"""Compute the `(N, N)` two-site expectation matrix on a `quimb` MPS in $O(N^2 \chi^3 d)$.

    For MPS positions $a < b$, evaluates
    $M_{ab} = \langle \psi | O^{(i)}_a \bigl(\prod_{a < k < b} S_k\bigr) O^{(j)}_b | \psi \rangle$,
    where $S_k$ is `jw_string` (default identity). For $a = b$, uses `diag_op[a]` if
    provided, else `op_i[a] @ op_j[a]`. For $a > b$:

    - If `hermitian=True` (and `reverse_op_i` is `None`): sets $M_{ba} = M_{ab}^*$.
    - Otherwise evaluates the lower triangle in the same sweep using `(reverse_op_i, reverse_op_j)`
      if provided, or `(op_j, op_i)` by default.
    """
    N = mps.L
    order = normalize_site_order(N, site_order)
    left = [_in_mps_order(op_i, order)]
    right = [_in_mps_order(op_j, order)]
    reverse = (not hermitian) or (reverse_op_i is not None)
    if reverse:
        left.append(_in_mps_order(op_j if reverse_op_i is None else reverse_op_i, order))
        right.append(_in_mps_order(op_i if reverse_op_j is None else reverse_op_j, order))
    T = MPSTransfer.from_mps(mps)
    U = T.pairs(left, right, string=_in_mps_order(jw_string, order))
    if diag_op is None:
        diag_op = [a @ b for a, b in zip(_per_site(left[0], N), _per_site(right[0], N))]
    else:
        diag_op = _in_mps_order(diag_op, order)
    lower = U[1, 1] if reverse else U[0, 0].conj()
    M = _symmetric(U[0, 0], lower, T.local([diag_op])[0])
    return jnp.asarray(_physical(M, order))


def _fermion_correlations(
    T: MPSTransfer, site: LocalSite
) -> tuple[np.ndarray, np.ndarray]:
    """Return `one_rdm[f, a, b]` and `nn[f, g, a, b]` in MPS order."""
    flavors = _FERMION_FLAVORS.get(site.kind)
    if flavors is None:
        raise ValueError(f"Expected a fermion site, got kind {site.kind!r}.")
    n_f = len(flavors)
    c_dag_F = _site_ops(site, *(f"c{f}_dag_F" for f in flavors))
    c = _site_ops(site, *(f"c{f}" for f in flavors))
    n = _site_ops(site, *(f"n{f}" for f in flavors))
    (F,) = _site_ops(site, "F")
    f = np.arange(n_f)
    hop = T.pairs(c_dag_F, c, string=F)[f, f]
    dens = np.real(T.pairs(n, n))
    on_site = np.real(T.local([a @ b for a in n for b in n])).reshape(n_f, n_f, -1)
    one_rdm = _symmetric(hop, hop.conj(), on_site[f, f])
    nn = _symmetric(dens, dens.transpose(1, 0, 2, 3), on_site)
    return one_rdm, nn


def mps_fermion_correlations(
    mps: Any,
    *,
    site: LocalSite = SpinfulFermionSite(),
    site_order: Sequence[int] | None = None,
) -> tuple[Array, Array]:
    r"""Compute one-body density matrices and density–density correlators of a fermion MPS.

    For flavors $f$ ($\downarrow, \uparrow$ for `SpinfulFermionSite`, a single
    flavor for `SpinlessFermionSite`) returns `one_rdm[f, i, j]`
    $= \langle c_{if}^\dagger c_{jf} \rangle$ and `nn[f, g, i, j]`
    $= \langle n_{if} n_{jg} \rangle$ in physical site order, from two
    $O(N^2 \chi^3 d)$ sweeps whose cost is set by $2 n_f$ left operators.
    """
    order = normalize_site_order(mps.L, site_order)
    one_rdm, nn = _fermion_correlations(MPSTransfer.from_mps(mps), site)
    return jnp.asarray(_physical(one_rdm, order)), jnp.asarray(_physical(nn, order))


def mps_moments(
    mps: Any,
    *,
    site_order: Sequence[int] | None = None,
    H_eff: EffectiveHubbardHamiltonian | None = None,
    mpo_cutoff: float = 1e-12,
) -> MatterMoments:
    r"""Compute exact spinful-fermion `MatterMoments` with `mps_fermion_correlations`."""
    order = normalize_site_order(mps.L, site_order)
    one_rdm, nn = _fermion_correlations(MPSTransfer.from_mps(mps), SpinfulFermionSite())
    one_rdm = _physical(one_rdm, order)
    nn = _physical(nn, order)
    density = np.real(np.einsum("fii->i", one_rdm))

    mom_zero_e = MatterMoments(
        energy=jnp.asarray(0.0, dtype=jnp.float64),
        one_rdm_dn=jnp.asarray(one_rdm[0]),
        one_rdm_up=jnp.asarray(one_rdm[1]),
        density=jnp.asarray(density, dtype=jnp.float64),
        nn_dd=jnp.asarray(nn[0, 0], dtype=jnp.float64),
        nn_uu=jnp.asarray(nn[1, 1], dtype=jnp.float64),
        nn_du=jnp.asarray(nn[0, 1], dtype=jnp.float64),
    )

    if H_eff is None:
        return mom_zero_e

    has_omega = (
        H_eff.peierls_omega is not None
        and float(np.max(np.abs(np.asarray(H_eff.peierls_omega)))) > 1e-14
    )
    if not has_omega:
        energy = H_eff.expect_from_moments(mom_zero_e)
    else:
        H_mpo = build_effective_hubbard_mpo(
            H_eff, site_order=order, penalty=0.0, mpo_cutoff=mpo_cutoff
        )
        energy = jnp.asarray(mps_expect_mpo(mps, H_mpo), dtype=jnp.float64)

    return mom_zero_e._replace(energy=energy)


def mps_spin_correlations(
    mps: Any,
    *,
    site: LocalSite = SpinfulFermionSite(),
    site_order: Sequence[int] | None = None,
) -> Array:
    r"""Compute the vector spin–spin correlation matrix $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$.

    Evaluates
    $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle
    = \langle S_i^z S_j^z \rangle + \tfrac{1}{2}\bigl(\langle S_i^+ S_j^- \rangle + \langle S_i^- S_j^+ \rangle\bigr)$
    from the `Sz`, `Sp`, `Sm` operators of `site` (`SpinfulFermionSite` or
    `SpinSite`, in that site's units) in one $O(N^2 \chi^3 d)$ sweep.
    """
    order = normalize_site_order(mps.L, site_order)
    Sz, Sp, Sm = _site_ops(site, "Sz", "Sp", "Sm")
    T = MPSTransfer.from_mps(mps)
    U = T.pairs([Sz, Sp, Sm], [Sz, Sm, Sp])
    upper = np.real(U[0, 0] + 0.5 * (U[1, 1] + U[2, 2]))
    diag = np.real(T.local([Sz @ Sz + 0.5 * (Sp @ Sm + Sm @ Sp)])[0])
    return jnp.asarray(_physical(_symmetric(upper, upper, diag), order), dtype=jnp.float64)


def mps_pair_correlations(
    mps: Any,
    *,
    site_order: Sequence[int] | None = None,
    bonds: Sequence[tuple[int, int]] | Array | None = None,
) -> PairCorrelations:
    r"""Compute exact bare $s$-wave `P_s_ij` and singlet-bond `P_bond` correlations on a spinful `quimb` MPS."""
    N = mps.L
    order = normalize_site_order(N, site_order)
    inv_order = _inverse(order)
    pair_dag, pair, c_dn_F, c_up_F, c_dn, c_up, F, eye = _site_ops(
        SpinfulFermionSite(), "pair_s_dag", "pair_s", "c_dn_F", "c_up_F", "c_dn", "c_up", "F", "I"
    )
    T = MPSTransfer.from_mps(mps)

    P_s = T.pairs([pair_dag], [pair])[0, 0]
    P_s = _symmetric(P_s, P_s.conj(), T.local([pair_dag @ pair])[0])
    P_s_phys = _physical(P_s, order)

    bonds_arr = (
        np.zeros((0, 2), dtype=np.int64)
        if bonds is None
        else np.asarray(bonds, dtype=np.int64).reshape(-1, 2)
    )
    M_bonds = bonds_arr.shape[0]

    # b_(i, j) as signed products of position-ordered fermion operators with JW strings.
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    bond_terms: list[list[tuple[float, dict[int, np.ndarray]]]] = []
    for bi, bj in bonds_arr:
        pi, pj = int(inv_order[int(bi)]), int(inv_order[int(bj)])
        if pi == pj:
            bond_terms.append([(math.sqrt(2.0), {pi: pair})])
            continue
        a, b = min(pi, pj), max(pi, pj)
        string = {k: F for k in range(a + 1, b)}
        bond_terms.append(
            [
                (inv_sqrt2, {a: c_dn_F, **string, b: c_up}),
                (-inv_sqrt2, {a: c_up_F, **string, b: c_dn}),
            ]
        )

    P_bond = np.zeros((M_bonds, M_bonds), dtype=np.complex128)
    for i1 in range(M_bonds):
        for i2 in range(i1, M_bonds):
            total = 0.0 + 0.0j
            for w1, ops1 in bond_terms[i1]:
                for w2, ops2 in bond_terms[i2]:
                    ops = {
                        k: ops1.get(k, eye).conj().T @ ops2.get(k, eye)
                        for k in ops1.keys() | ops2.keys()
                    }
                    total += w1 * w2 * T.product(ops)
            P_bond[i1, i2] = total
            P_bond[i2, i1] = np.conj(total)

    return PairCorrelations(
        P_s_ij=jnp.asarray(P_s_phys, dtype=jnp.complex128),
        P_bond=jnp.asarray(P_bond, dtype=jnp.complex128),
    )


def mps_density_density_time_derivative(
    mps: Any,
    H_eff: EffectiveHubbardHamiltonian,
    *,
    site_order: Sequence[int] | None = None,
    mpo_cutoff: float = 1e-12,
    apply_max_bond: int = 256,
) -> Array:
    r"""Compute the real `(N, N)` matrix $2\,\mathrm{Im}\,\langle\psi | n_i n_j | T_{\mathrm{eff}} \psi\rangle$ from transition environments."""
    order = normalize_site_order(mps.L, site_order)

    mps_n = mps.copy()
    nrm = float(np.real(mps_n.norm()))
    if nrm > 0.0:
        mps_n[0].modify(data=mps_n[0].data / nrm)

    T_mpo = build_effective_hubbard_mpo(
        H_eff,
        site_order=order,
        penalty=0.0,
        mpo_cutoff=mpo_cutoff,
        hopping_only=True,
    )
    phi = T_mpo.apply(
        mps_n, compress=True, cutoff=min(mpo_cutoff, 1e-13), max_bond=apply_max_bond
    )

    (n,) = _site_ops(SpinfulFermionSite(), "n_tot")
    T = MPSTransfer.from_mps(mps_n, ket=phi)
    U = T.pairs([n], [n])[0, 0]
    M = _symmetric(U, U, T.local([n @ n])[0])
    return jnp.asarray(2.0 * np.imag(_physical(M, order)), dtype=jnp.float64)


__all__ = [
    "MPSTransfer",
    "extract_mpo_arrays",
    "extract_mps_arrays",
    "mps_density_density_time_derivative",
    "mps_entanglement_entropy",
    "mps_expect_local",
    "mps_expect_mpo",
    "mps_expect_two_site",
    "mps_fermion_correlations",
    "mps_moments",
    "mps_pair_correlations",
    "mps_spin_correlations",
]
