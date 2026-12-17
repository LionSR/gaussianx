r"""Canonical $O(N^2 \chi^3 d)$ `quimb` MPS observable sweeps (`gaussianx.tn.observables`).

Computes generic local ($\langle O_i \rangle$) and two-site
($\langle O^{(1)}_i (\prod_{i<k<j} S_k) O^{(2)}_j \rangle$) correlators on
arbitrary homogeneous or heterogeneous `quimb.tensor.MatrixProductState`
objects, plus spinful-fermion `MatterMoments`, vector spin–spin correlations
($\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$), bare $s$-wave and
singlet-bond pairing matrices (`P_s_ij`, `P_bond`), von Neumann entanglement
entropy (in nats), exact MPO expectation values, and transition density–density
time derivatives $2\operatorname{Im}\,\langle\psi | n_i n_j | T_{\mathrm{eff}} \psi\rangle$.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterMoments,
    PairCorrelations,
)
from .mpo_builder import (
    C_DN,
    C_DN_DAG_F,
    C_DN_F,
    C_UP,
    C_UP_DAG_F,
    C_UP_F,
    PAIR_S,
    PAIR_S_DAG,
    _require_quimb,
    build_effective_hubbard_mpo,
    normalize_site_order,
)
from .sites import _SPINFUL_OPS

_N_DIAG = np.array([0.0, 1.0, 1.0, 2.0], dtype=np.float64)
_N2_DIAG = np.array([0.0, 1.0, 1.0, 4.0], dtype=np.float64)
_F_DIAG = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
_N_UP_DIAG = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
_N_DN_DIAG = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
_SZ_DIAG = np.diag(_SPINFUL_OPS["Sz"]).astype(np.float64)
_S2_DIAG = np.array([0.0, 0.75, 0.75, 0.0], dtype=np.float64)
_SP_OP = _SPINFUL_OPS["Sp"]
_SM_OP = _SPINFUL_OPS["Sm"]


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


def _apply_local_op(op: np.ndarray | None, A: np.ndarray) -> np.ndarray:
    """Apply a `(d, d)` matrix or `(d,)` diagonal vector to axis 1 of `(chi_L, d, chi_R)`."""
    if op is None:
        return A
    if op.ndim == 1:
        return A * op[None, :, None]
    return np.einsum("ij,ljr->lir", op, A)


def _transfer_step(
    E: np.ndarray,
    A_bra: np.ndarray,
    op: np.ndarray | None,
    A_ket: np.ndarray,
) -> np.ndarray:
    """Advance left transfer matrix `E[chi_Lb, chi_Lk]` across one site via two BLAS matmuls."""
    B = _apply_local_op(op, A_ket)
    chi_Lb, d, chi_Rb = A_bra.shape
    chi_Lk, _, chi_Rk = B.shape
    EB = (E @ B.reshape(chi_Lk, d * chi_Rk)).reshape(chi_Lb * d, chi_Rk)
    return A_bra.reshape(chi_Lb * d, chi_Rb).conj().T @ EB


def _close_right_identity(
    E: np.ndarray,
    A_bra: np.ndarray,
    op: np.ndarray | None,
    A_ket: np.ndarray,
) -> complex:
    """Close transfer matrix `E` at a site whose right environment is the identity."""
    B = _apply_local_op(op, A_ket)
    chi_Lb, d, chi_Rb = A_bra.shape
    chi_Lk, _, chi_Rk = B.shape
    EB = (E @ B.reshape(chi_Lk, d * chi_Rk)).reshape(chi_Lb, d, chi_Rk)
    return complex(np.sum(A_bra.conj() * EB))


def _unpermute_matrix(mat_mps: np.ndarray, order: tuple[int, ...]) -> np.ndarray:
    """Map an `(N, N)` matrix from MPS order back to physical lattice order."""
    N = len(order)
    inv = np.empty(N, dtype=np.int64)
    for p, site in enumerate(order):
        inv[site] = p
    return mat_mps[np.ix_(inv, inv)]


def _normalize_site_ops(
    ops: Any, n_sites: int, *, allow_none: bool = False
) -> list[np.ndarray | None]:
    """Normalize a single local operator or length-`n_sites` sequence into NumPy arrays."""
    if ops is None:
        if allow_none:
            return [None] * n_sites
        raise ValueError("Expected local operator or sequence of operators, got None.")
    if isinstance(ops, (list, tuple)):
        if len(ops) != n_sites:
            raise ValueError(f"Expected {n_sites} site operators, got {len(ops)}.")
        out: list[np.ndarray | None] = []
        for o in ops:
            if o is None:
                if not allow_none:
                    raise ValueError("None operator entry is not allowed here.")
                out.append(None)
            else:
                out.append(np.asarray(o))
        return out
    arr = np.asarray(ops)
    return [arr] * n_sites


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
    sites, or a length-`N` sequence of per-site operators (supporting heterogeneous sites).
    """
    N = mps.L
    order = normalize_site_order(N, site_order)
    op_phys = _normalize_site_ops(ops, N, allow_none=False)
    op_mps = [op_phys[p] for p in order]

    As = extract_mps_arrays(mps, canonicalize_left_end=True, normalize=True)
    is_cplx = any(np.iscomplexobj(a) for a in As) or any(
        o is not None and np.iscomplexobj(o) for o in op_mps
    )
    out_mps = np.zeros((N,), dtype=np.complex128 if is_cplx else np.float64)

    A_cur = As[0]
    for k in range(N):
        B = _apply_local_op(op_mps[k], A_cur)
        val = complex(np.sum(A_cur.conj() * B))
        out_mps[k] = val if is_cplx else float(val.real)
        if k < N - 1:
            chi_L, d, chi_R = A_cur.shape
            _, R = np.linalg.qr(A_cur.reshape(chi_L * d, chi_R), mode="reduced")
            An = As[k + 1]
            A_cur = (R @ An.reshape(An.shape[0], -1)).reshape(R.shape[0], An.shape[1], An.shape[2])

    inv = np.empty(N, dtype=np.int64)
    for p, site in enumerate(order):
        inv[site] = p
    return jnp.asarray(out_mps[inv])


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
    r"""Compute `(N, N)` two-site expectation matrix in one $O(N^2 \chi^3 d)$ canonical sweep on a `quimb` MPS.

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
    left_phys = _normalize_site_ops(op_i, N, allow_none=False)
    right_phys = _normalize_site_ops(op_j, N, allow_none=False)
    str_phys = _normalize_site_ops(jw_string, N, allow_none=True)
    diag_phys = _normalize_site_ops(diag_op, N, allow_none=False) if diag_op is not None else None

    left_ops = [left_phys[p] for p in order]
    right_ops = [right_phys[p] for p in order]
    str_ops = [str_phys[p] for p in order]
    diag_ops = [diag_phys[p] for p in order] if diag_phys is not None else None

    compute_rev = (not hermitian) or (reverse_op_i is not None)
    if compute_rev:
        rl_phys = _normalize_site_ops(op_j if reverse_op_i is None else reverse_op_i, N)
        rr_phys = _normalize_site_ops(op_i if reverse_op_j is None else reverse_op_j, N)
        rev_left: list[np.ndarray | None] | None = [rl_phys[p] for p in order]
        rev_right: list[np.ndarray | None] | None = [rr_phys[p] for p in order]
    else:
        rev_left = rev_right = None

    As = extract_mps_arrays(mps, canonicalize_left_end=True, normalize=True)
    all_arrs: list[np.ndarray] = list(As)
    for lst in (left_ops, right_ops, str_ops, diag_ops or [], rev_left or [], rev_right or []):
        for o in lst:
            if o is not None:
                all_arrs.append(o)
    is_cplx = any(np.iscomplexobj(a) for a in all_arrs)
    out_mps = np.zeros((N, N), dtype=np.complex128 if is_cplx else np.float64)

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
                lo_m = np.diag(lo_a) if lo_a.ndim == 1 else lo_a
                ro_m = np.diag(ro_a) if ro_a.ndim == 1 else ro_a
                d_op = lo_m @ ro_m
        v_aa = complex(np.sum(A_cur.conj() * _apply_local_op(d_op, A_cur)))
        out_mps[a, a] = v_aa if is_cplx else float(v_aa.real)

        if a < N - 1:
            A_flat_conj = A_cur.reshape(chi_L * d, chi_R).conj().T
            E_fwd = A_flat_conj @ _apply_local_op(left_ops[a], A_cur).reshape(chi_L * d, chi_R)
            E_rev = (
                A_flat_conj @ _apply_local_op(rev_left[a], A_cur).reshape(chi_L * d, chi_R)
                if compute_rev and rev_left is not None
                else None
            )
            for b in range(a + 1, N):
                Ab = As[b]
                v_ab = _close_right_identity(E_fwd, Ab, right_ops[b], Ab)
                if is_cplx:
                    out_mps[a, b] = v_ab
                else:
                    out_mps[a, b] = float(v_ab.real)
                if compute_rev and E_rev is not None and rev_right is not None:
                    v_ba = _close_right_identity(E_rev, Ab, rev_right[b], Ab)
                    out_mps[b, a] = v_ba if is_cplx else float(v_ba.real)
                else:
                    out_mps[b, a] = np.conj(v_ab) if is_cplx else float(v_ab.real)

                if b < N - 1:
                    E_fwd = _transfer_step(E_fwd, Ab, str_ops[b], Ab)
                    if E_rev is not None:
                        E_rev = _transfer_step(E_rev, Ab, str_ops[b], Ab)

            _, R = np.linalg.qr(A_cur.reshape(chi_L * d, chi_R), mode="reduced")
            An = As[a + 1]
            A_cur = (R @ An.reshape(An.shape[0], -1)).reshape(R.shape[0], An.shape[1], An.shape[2])

    return jnp.asarray(_unpermute_matrix(out_mps, order))


def mps_moments(
    mps: Any,
    *,
    site_order: Sequence[int] | None = None,
    H_eff: EffectiveHubbardHamiltonian | None = None,
    mpo_cutoff: float = 1e-12,
) -> MatterMoments:
    r"""Compute exact `MatterMoments` in a single $O(N^2 \chi^3 d)$ canonical sweep."""
    N = mps.L
    order = normalize_site_order(N, site_order)
    As = extract_mps_arrays(mps, canonicalize_left_end=True, normalize=True)
    is_cplx = any(np.iscomplexobj(A) for A in As)
    rdm_dtype = np.complex128 if is_cplx else np.float64

    one_rdm_dn = np.zeros((N, N), dtype=rdm_dtype)
    one_rdm_up = np.zeros((N, N), dtype=rdm_dtype)
    nn_dd = np.zeros((N, N), dtype=np.float64)
    nn_uu = np.zeros((N, N), dtype=np.float64)
    nn_du = np.zeros((N, N), dtype=np.float64)

    A_cur = As[0]
    for a in range(N):
        chi_L, d, chi_R = A_cur.shape
        p_s = np.sum(np.abs(A_cur) ** 2, axis=(0, 2))
        n_up_a = float(p_s[1] + p_s[3])
        n_dn_a = float(p_s[2] + p_s[3])
        n_dbl_a = float(p_s[3])

        one_rdm_dn[a, a] = n_dn_a
        one_rdm_up[a, a] = n_up_a
        nn_dd[a, a] = n_dn_a
        nn_uu[a, a] = n_up_a
        nn_du[a, a] = n_dbl_a

        if a < N - 1:
            A_flat_conj = A_cur.reshape(chi_L * d, chi_R).conj().T
            E_dn = A_flat_conj @ _apply_local_op(C_DN_DAG_F, A_cur).reshape(chi_L * d, chi_R)
            E_up = A_flat_conj @ _apply_local_op(C_UP_DAG_F, A_cur).reshape(chi_L * d, chi_R)
            E_nd = A_flat_conj @ _apply_local_op(_N_DN_DIAG, A_cur).reshape(chi_L * d, chi_R)
            E_nu = A_flat_conj @ _apply_local_op(_N_UP_DIAG, A_cur).reshape(chi_L * d, chi_R)

            for b in range(a + 1, N):
                Ab = As[b]
                v_dn = _close_right_identity(E_dn, Ab, C_DN, Ab)
                v_up = _close_right_identity(E_up, Ab, C_UP, Ab)
                v_dd = float(np.real(_close_right_identity(E_nd, Ab, _N_DN_DIAG, Ab)))
                v_uu = float(np.real(_close_right_identity(E_nu, Ab, _N_UP_DIAG, Ab)))
                v_du = float(np.real(_close_right_identity(E_nd, Ab, _N_UP_DIAG, Ab)))
                v_ud = float(np.real(_close_right_identity(E_nu, Ab, _N_DN_DIAG, Ab)))

                if is_cplx:
                    one_rdm_dn[a, b] = v_dn
                    one_rdm_dn[b, a] = np.conj(v_dn)
                    one_rdm_up[a, b] = v_up
                    one_rdm_up[b, a] = np.conj(v_up)
                else:
                    one_rdm_dn[a, b] = one_rdm_dn[b, a] = float(np.real(v_dn))
                    one_rdm_up[a, b] = one_rdm_up[b, a] = float(np.real(v_up))

                nn_dd[a, b] = nn_dd[b, a] = v_dd
                nn_uu[a, b] = nn_uu[b, a] = v_uu
                nn_du[a, b] = v_du
                nn_du[b, a] = v_ud

                if b < N - 1:
                    E_dn = _transfer_step(E_dn, Ab, _F_DIAG, Ab)
                    E_up = _transfer_step(E_up, Ab, _F_DIAG, Ab)
                    E_nd = _transfer_step(E_nd, Ab, None, Ab)
                    E_nu = _transfer_step(E_nu, Ab, None, Ab)

            _, R = np.linalg.qr(A_cur.reshape(chi_L * d, chi_R), mode="reduced")
            An = As[a + 1]
            A_cur = (R @ An.reshape(An.shape[0], -1)).reshape(R.shape[0], d, An.shape[2])

    one_rdm_dn_p = _unpermute_matrix(one_rdm_dn, order)
    one_rdm_up_p = _unpermute_matrix(one_rdm_up, order)
    nn_dd_p = _unpermute_matrix(nn_dd, order)
    nn_uu_p = _unpermute_matrix(nn_uu, order)
    nn_du_p = _unpermute_matrix(nn_du, order)
    density_p = np.real(np.diag(one_rdm_dn_p) + np.diag(one_rdm_up_p))

    mom_zero_e = MatterMoments(
        energy=jnp.asarray(0.0, dtype=jnp.float64),
        one_rdm_dn=jnp.asarray(one_rdm_dn_p),
        one_rdm_up=jnp.asarray(one_rdm_up_p),
        density=jnp.asarray(density_p, dtype=jnp.float64),
        nn_dd=jnp.asarray(nn_dd_p, dtype=jnp.float64),
        nn_uu=jnp.asarray(nn_uu_p, dtype=jnp.float64),
        nn_du=jnp.asarray(nn_du_p, dtype=jnp.float64),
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
    site_order: Sequence[int] | None = None,
) -> Array:
    r"""Compute exact vector spin–spin correlation matrix $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$.

    Evaluates
    $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle
    = \langle S_i^z S_j^z \rangle + \tfrac{1}{2}\bigl(\langle S_i^+ S_j^- \rangle + \langle S_i^- S_j^+ \rangle\bigr)$
    in a single $O(N^2 \chi^3 d)$ canonical sweep on a 4-dim spinful fermion `quimb` MPS.
    """
    N = mps.L
    order = normalize_site_order(N, site_order)
    As = extract_mps_arrays(mps, canonicalize_left_end=True, normalize=True)

    S_mps = np.zeros((N, N), dtype=np.float64)
    A_cur = As[0]
    for a in range(N):
        chi_L, d, chi_R = A_cur.shape
        S_mps[a, a] = float(np.real(np.sum(A_cur.conj() * _apply_local_op(_S2_DIAG, A_cur))))
        if a < N - 1:
            A_flat_conj = A_cur.reshape(chi_L * d, chi_R).conj().T
            E_zz = A_flat_conj @ _apply_local_op(_SZ_DIAG, A_cur).reshape(chi_L * d, chi_R)
            E_pm = A_flat_conj @ _apply_local_op(_SP_OP, A_cur).reshape(chi_L * d, chi_R)
            E_mp = A_flat_conj @ _apply_local_op(_SM_OP, A_cur).reshape(chi_L * d, chi_R)
            for b in range(a + 1, N):
                Ab = As[b]
                v_zz = float(np.real(_close_right_identity(E_zz, Ab, _SZ_DIAG, Ab)))
                v_pm = float(np.real(_close_right_identity(E_pm, Ab, _SM_OP, Ab)))
                v_mp = float(np.real(_close_right_identity(E_mp, Ab, _SP_OP, Ab)))
                val = v_zz + 0.5 * (v_pm + v_mp)
                S_mps[a, b] = S_mps[b, a] = val
                if b < N - 1:
                    E_zz = _transfer_step(E_zz, Ab, None, Ab)
                    E_pm = _transfer_step(E_pm, Ab, None, Ab)
                    E_mp = _transfer_step(E_mp, Ab, None, Ab)
            _, R = np.linalg.qr(A_cur.reshape(chi_L * d, chi_R), mode="reduced")
            An = As[a + 1]
            A_cur = (R @ An.reshape(An.shape[0], -1)).reshape(R.shape[0], d, An.shape[2])

    return jnp.asarray(_unpermute_matrix(S_mps, order), dtype=jnp.float64)


def mps_pair_correlations(
    mps: Any,
    *,
    site_order: Sequence[int] | None = None,
    bonds: Sequence[tuple[int, int]] | Array | None = None,
) -> PairCorrelations:
    r"""Compute exact bare $s$-wave `P_s_ij` and singlet-bond `P_bond` correlations on a `quimb` MPS."""
    N = mps.L
    order = normalize_site_order(N, site_order)
    inv_order = np.empty(N, dtype=np.int64)
    for p, site in enumerate(order):
        inv_order[site] = p

    As_R = extract_mps_arrays(mps, canonicalize_left_end=True, normalize=True)

    # 1. Onsite s-wave pairing P_s_ij via O(N^2 chi^3 d) right-canonical sweep
    P_s_mps = np.zeros((N, N), dtype=np.complex128)
    A_cur = As_R[0]
    for a in range(N):
        chi_L, d, chi_R = A_cur.shape
        P_s_mps[a, a] = float(np.sum(np.abs(A_cur[:, 3, :]) ** 2))
        if a < N - 1:
            A_flat_conj = A_cur.reshape(chi_L * d, chi_R).conj().T
            E_s = A_flat_conj @ _apply_local_op(PAIR_S_DAG, A_cur).reshape(chi_L * d, chi_R)
            for b in range(a + 1, N):
                Ab = As_R[b]
                val = _close_right_identity(E_s, Ab, PAIR_S, Ab)
                P_s_mps[a, b] = val
                P_s_mps[b, a] = np.conj(val)
                if b < N - 1:
                    E_s = _transfer_step(E_s, Ab, None, Ab)
            _, R = np.linalg.qr(A_cur.reshape(chi_L * d, chi_R), mode="reduced")
            An = As_R[a + 1]
            A_cur = (R @ An.reshape(An.shape[0], -1)).reshape(R.shape[0], d, An.shape[2])

    P_s_phys = _unpermute_matrix(P_s_mps, order)

    bonds_arr = (
        np.zeros((0, 2), dtype=np.int64)
        if bonds is None
        else np.asarray(bonds, dtype=np.int64).reshape(-1, 2)
    )
    M_bonds = bonds_arr.shape[0]
    if M_bonds == 0:
        return PairCorrelations(
            P_s_ij=jnp.asarray(P_s_phys, dtype=jnp.complex128),
            P_bond=jnp.zeros((0, 0), dtype=jnp.complex128),
        )

    # 2. Exact singlet-bond correlations P_bond[alpha, beta] = <b_alpha psi | b_beta psi>
    L_env: list[np.ndarray] = [np.ones((1, 1), dtype=As_R[0].dtype)]
    for k in range(N):
        L_env.append(_transfer_step(L_env[-1], As_R[k], None, As_R[k]))

    bond_specs: list[list[tuple[float, int, int, np.ndarray, np.ndarray | None]]] = []
    bond_spans: list[tuple[int, int]] = []
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for bi, bj in bonds_arr:
        pi, pj = int(inv_order[int(bi)]), int(inv_order[int(bj)])
        if pi == pj:
            bond_specs.append([(math.sqrt(2.0), pi, pi, PAIR_S, None)])
            bond_spans.append((pi, pi))
        else:
            a, b = (pi, pj) if pi < pj else (pj, pi)
            bond_specs.append(
                [
                    (inv_sqrt2, a, b, C_DN_F, C_UP),
                    (-inv_sqrt2, a, b, C_UP_F, C_DN),
                ]
            )
            bond_spans.append((a, b))

    def _op_at(spec: tuple[float, int, int, np.ndarray, np.ndarray | None], k: int):
        _, a, b, op_a, op_b = spec
        if k == a:
            return op_a
        if op_b is not None and k == b:
            return op_b
        if a < k < b:
            return _F_DIAG
        return None

    P_bond = np.zeros((M_bonds, M_bonds), dtype=np.complex128)
    for idx1 in range(M_bonds):
        a1, b1 = bond_spans[idx1]
        for idx2 in range(idx1, M_bonds):
            a2, b2 = bond_spans[idx2]
            s_min = min(a1, a2)
            s_max = max(b1, b2)
            total = 0.0 + 0.0j
            for sp1 in bond_specs[idx1]:
                for sp2 in bond_specs[idx2]:
                    E = L_env[s_min]
                    for k in range(s_min, s_max + 1):
                        A1_k = _apply_local_op(_op_at(sp1, k), As_R[k])
                        A2_k = _apply_local_op(_op_at(sp2, k), As_R[k])
                        if k < s_max:
                            E = _transfer_step(E, A1_k, None, A2_k)
                        else:
                            total += (sp1[0] * sp2[0]) * _close_right_identity(
                                E, A1_k, None, A2_k
                            )
            P_bond[idx1, idx2] = total
            P_bond[idx2, idx1] = np.conj(total)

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
    r"""Compute exact real `(N, N)` matrix $2\operatorname{Im}\,\langle\psi | n_i n_j | T_{\mathrm{eff}} \psi\rangle$ via transition transfer sweep."""
    N = mps.L
    order = normalize_site_order(N, site_order)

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

    As = extract_mps_arrays(mps_n, canonicalize_left_end=False, normalize=False)
    Bs = extract_mps_arrays(phi, canonicalize_left_end=False, normalize=False)

    dtype = np.result_type(*(a.dtype for a in As), *(b.dtype for b in Bs))
    L_ov: list[np.ndarray] = [np.ones((1, 1), dtype=dtype)]
    for k in range(N):
        L_ov.append(_transfer_step(L_ov[-1], As[k], None, Bs[k]))

    R_ov: list[np.ndarray] = [np.ones((1, 1), dtype=dtype)] * (N + 1)
    for k in range(N - 1, -1, -1):
        Ak, Bk = As[k], Bs[k]
        BR = np.einsum("lsr,qr->lsq", Bk, R_ov[k + 1])
        R_ov[k] = np.einsum("asr,bsr->ab", Ak.conj(), BR)

    M_mps = np.zeros((N, N), dtype=np.complex128)
    for a in range(N):
        E_aa = _transfer_step(L_ov[a], As[a], _N2_DIAG, Bs[a])
        M_mps[a, a] = complex(np.sum(E_aa * R_ov[a + 1]))

        if a < N - 1:
            E = _transfer_step(L_ov[a], As[a], _N_DIAG, Bs[a])
            for b in range(a + 1, N):
                E_close = _transfer_step(E, As[b], _N_DIAG, Bs[b])
                val = complex(np.sum(E_close * R_ov[b + 1]))
                M_mps[a, b] = val
                M_mps[b, a] = val
                if b < N - 1:
                    E = _transfer_step(E, As[b], None, Bs[b])

    M_phys = _unpermute_matrix(M_mps, order)
    return jnp.asarray(2.0 * np.imag(M_phys), dtype=jnp.float64)


__all__ = [
    "extract_mpo_arrays",
    "extract_mps_arrays",
    "mps_density_density_time_derivative",
    "mps_entanglement_entropy",
    "mps_expect_local",
    "mps_expect_mpo",
    "mps_expect_two_site",
    "mps_moments",
    "mps_pair_correlations",
    "mps_spin_correlations",
]
