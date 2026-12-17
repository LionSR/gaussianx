r"""Pure-JAX canonical $O(N^2 \chi^3 d)$ MPS observable sweeps.

Transparently accepts either a pure-JAX `MPS` / `MPO` or a `quimb`
`MatrixProductState` / `MatrixProductOperator` (converting once at the boundary
with zero `quimb` imports required when running in pure JAX).

Computes spin-resolved 1-RDMs ($\langle c_{i\sigma}^\dagger c_{j\sigma}\rangle$),
density–density correlators ($\langle n_{i\sigma} n_{j\sigma'}\rangle$),
full vector spin–spin correlators ($\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$),
bare $s$-wave and singlet-bond pairing matrices (`P_s_ij`, `P_bond`),
exact MPO expectation values, and transition density–density time derivatives
$2\operatorname{Im}\langle\psi | n_i n_j | T_{\mathrm{eff}} \psi\rangle$.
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
from .mpo_builder import build_effective_hubbard_jax_mpo, normalize_site_order
from .mps import (
    MPO,
    MPS,
    _apply_local_op_jax,
    _close_right_identity_jax,
    _transfer_step_jax,
)
from .sites import SpinfulFermionSite


def _as_jax_mps(mps: MPS | Any) -> MPS:
    return mps if isinstance(mps, MPS) else MPS.from_quimb(mps)


def _as_jax_mpo(mpo: MPO | Any) -> MPO:
    return mpo if isinstance(mpo, MPO) else MPO.from_quimb(mpo)


def _unpermute_matrix(mat_mps: Array, order: tuple[int, ...]) -> Array:
    """Map an `(N, N)` matrix from MPS chain order back to physical lattice order."""
    N = len(order)
    inv = np.empty(N, dtype=np.int32)
    for p, site in enumerate(order):
        inv[site] = p
    inv_j = jnp.asarray(inv, dtype=jnp.int32)
    return mat_mps[jnp.ix_(inv_j, inv_j)]


def extract_mps_arrays(
    mps: MPS | Any, *, canonicalize_left_end: bool = False, normalize: bool = False
) -> list[np.ndarray]:
    """Extract MPS site tensors in canonical `(chi_L, d, chi_R)` axis order as NumPy arrays."""
    jmps = _as_jax_mps(mps)
    if canonicalize_left_end:
        jmps = jmps.canonicalize(0)
    if normalize:
        jmps = jmps.normalize()
    return [np.asarray(t) for t in jmps.tensors]


def extract_mpo_arrays(mpo: MPO | Any) -> list[np.ndarray]:
    """Extract MPO site tensors in canonical `(D_L, D_R, d_bra, d_ket)` axis order as NumPy arrays."""
    jmpo = _as_jax_mpo(mpo)
    return [np.asarray(t) for t in jmpo.tensors]


def mps_expect_mpo(mps: MPS | Any, mpo: MPO | Any) -> float:
    r"""Compute exact real expectation value $\langle\psi | H_{\mathrm{mpo}} | \psi\rangle / \langle\psi|\psi\rangle$."""
    return float(jnp.real(_as_jax_mpo(mpo).expect(_as_jax_mps(mps), normalize=True, real=True)))


def mps_moments(
    mps: MPS | Any,
    *,
    site_order: Sequence[int] | None = None,
    H_eff: EffectiveHubbardHamiltonian | None = None,
    mpo_cutoff: float = 1e-12,
) -> MatterMoments:
    r"""Compute exact `MatterMoments` in a single pure-JAX $O(N^2 \chi^3 d)$ canonical sweep."""
    jmps = _as_jax_mps(mps).canonicalize(0).normalize()
    N = jmps.n_sites
    order = normalize_site_order(N, site_order)
    As = jmps.tensors
    is_cplx = bool(jnp.issubdtype(jmps.dtype, jnp.complexfloating))
    rdm_dtype = jnp.complex128 if is_cplx else jnp.float64

    site = SpinfulFermionSite()
    c_dn_dag_F = site.op("c_dn_dag_F")
    c_up_dag_F = site.op("c_up_dag_F")
    c_dn = site.op("c_dn")
    c_up = site.op("c_up")
    F_diag = jnp.diag(site.op("F"))
    n_up_diag = jnp.diag(site.op("n_up"))
    n_dn_diag = jnp.diag(site.op("n_dn"))

    one_rdm_dn = np.zeros((N, N), dtype=np.complex128 if is_cplx else np.float64)
    one_rdm_up = np.zeros((N, N), dtype=np.complex128 if is_cplx else np.float64)
    nn_dd = np.zeros((N, N), dtype=np.float64)
    nn_uu = np.zeros((N, N), dtype=np.float64)
    nn_du = np.zeros((N, N), dtype=np.float64)

    A_cur = As[0]
    for a in range(N):
        chi_L, d, chi_R = A_cur.shape
        p_s = np.asarray(jnp.sum(jnp.abs(A_cur) ** 2, axis=(0, 2)), dtype=np.float64)
        n_up_a = float(p_s[1] + p_s[3])
        n_dn_a = float(p_s[2] + p_s[3])
        n_dbl_a = float(p_s[3])

        one_rdm_dn[a, a] = n_dn_a
        one_rdm_up[a, a] = n_up_a
        nn_dd[a, a] = n_dn_a
        nn_uu[a, a] = n_up_a
        nn_du[a, a] = n_dbl_a

        if a < N - 1:
            A_flat_H = A_cur.reshape(chi_L * d, chi_R).conj().T
            E_dn = A_flat_H @ _apply_local_op_jax(c_dn_dag_F, A_cur).reshape(chi_L * d, chi_R)
            E_up = A_flat_H @ _apply_local_op_jax(c_up_dag_F, A_cur).reshape(chi_L * d, chi_R)
            E_nd = A_flat_H @ _apply_local_op_jax(n_dn_diag, A_cur).reshape(chi_L * d, chi_R)
            E_nu = A_flat_H @ _apply_local_op_jax(n_up_diag, A_cur).reshape(chi_L * d, chi_R)

            for b in range(a + 1, N):
                Ab = As[b]
                v_dn = complex(_close_right_identity_jax(E_dn, Ab, c_dn, Ab))
                v_up = complex(_close_right_identity_jax(E_up, Ab, c_up, Ab))
                v_dd = float(jnp.real(_close_right_identity_jax(E_nd, Ab, n_dn_diag, Ab)))
                v_uu = float(jnp.real(_close_right_identity_jax(E_nu, Ab, n_up_diag, Ab)))
                v_du = float(jnp.real(_close_right_identity_jax(E_nd, Ab, n_up_diag, Ab)))
                v_ud = float(jnp.real(_close_right_identity_jax(E_nu, Ab, n_dn_diag, Ab)))

                if is_cplx:
                    one_rdm_dn[a, b] = v_dn
                    one_rdm_dn[b, a] = np.conj(v_dn)
                    one_rdm_up[a, b] = v_up
                    one_rdm_up[b, a] = np.conj(v_up)
                else:
                    one_rdm_dn[a, b] = one_rdm_dn[b, a] = float(v_dn.real)
                    one_rdm_up[a, b] = one_rdm_up[b, a] = float(v_up.real)

                nn_dd[a, b] = nn_dd[b, a] = v_dd
                nn_uu[a, b] = nn_uu[b, a] = v_uu
                nn_du[a, b] = v_du
                nn_du[b, a] = v_ud

                if b < N - 1:
                    E_dn = _transfer_step_jax(E_dn, Ab, F_diag, Ab)
                    E_up = _transfer_step_jax(E_up, Ab, F_diag, Ab)
                    E_nd = _transfer_step_jax(E_nd, Ab, None, Ab)
                    E_nu = _transfer_step_jax(E_nu, Ab, None, Ab)

            _, R = jnp.linalg.qr(A_cur.reshape(chi_L * d, chi_R), mode="reduced")
            An = As[a + 1]
            A_cur = (R @ An.reshape(An.shape[0], -1)).reshape(R.shape[0], d, An.shape[2])

    one_rdm_dn_p = _unpermute_matrix(jnp.asarray(one_rdm_dn, dtype=rdm_dtype), order)
    one_rdm_up_p = _unpermute_matrix(jnp.asarray(one_rdm_up, dtype=rdm_dtype), order)
    nn_dd_p = _unpermute_matrix(jnp.asarray(nn_dd, dtype=jnp.float64), order)
    nn_uu_p = _unpermute_matrix(jnp.asarray(nn_uu, dtype=jnp.float64), order)
    nn_du_p = _unpermute_matrix(jnp.asarray(nn_du, dtype=jnp.float64), order)
    density_p = jnp.real(jnp.diag(one_rdm_dn_p) + jnp.diag(one_rdm_up_p))

    mom_zero_e = MatterMoments(
        energy=jnp.asarray(0.0, dtype=jnp.float64),
        one_rdm_dn=one_rdm_dn_p,
        one_rdm_up=one_rdm_up_p,
        density=density_p,
        nn_dd=nn_dd_p,
        nn_uu=nn_uu_p,
        nn_du=nn_du_p,
    )

    if H_eff is None:
        return mom_zero_e

    has_omega = (
        H_eff.peierls_omega is not None
        and float(jnp.max(jnp.abs(jnp.asarray(H_eff.peierls_omega)))) > 1e-14
    )
    if not has_omega:
        energy = H_eff.expect_from_moments(mom_zero_e)
    else:
        H_mpo = build_effective_hubbard_jax_mpo(
            H_eff, site_order=order, penalty=0.0, mpo_cutoff=mpo_cutoff
        )
        energy = jnp.asarray(H_mpo.expect(jmps, normalize=True, real=True), dtype=jnp.float64)

    return mom_zero_e._replace(energy=energy)


def mps_spin_correlations(
    mps: MPS | Any,
    *,
    site_order: Sequence[int] | None = None,
) -> Array:
    r"""Compute exact vector spin–spin correlation matrix $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$.

    Evaluates
    $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle
    = \langle S_i^z S_j^z \rangle + \tfrac{1}{2}\bigl(\langle S_i^+ S_j^- \rangle + \langle S_i^- S_j^+ \rangle\bigr)$
    in a single pure-JAX $O(N^2 \chi^3 d)$ canonical sweep on a 4-dim spinful fermion MPS.
    """
    jmps = _as_jax_mps(mps).canonicalize(0).normalize()
    N = jmps.n_sites
    order = normalize_site_order(N, site_order)
    As = jmps.tensors

    site = SpinfulFermionSite()
    sz_diag = jnp.diag(site.op("Sz"))
    sp_op = site.op("Sp")
    sm_op = site.op("Sm")
    # Diagonal S_i . S_i = 0.75 * (n_up + n_dn - 2 n_up n_dn) = diag(0, 0.75, 0.75, 0)
    s2_diag = jnp.array([0.0, 0.75, 0.75, 0.0], dtype=jnp.float64)

    S_mps = np.zeros((N, N), dtype=np.float64)
    A_cur = As[0]
    for a in range(N):
        chi_L, d, chi_R = A_cur.shape
        S_mps[a, a] = float(
            jnp.real(jnp.sum(A_cur.conj() * _apply_local_op_jax(s2_diag, A_cur)))
        )
        if a < N - 1:
            A_flat_H = A_cur.reshape(chi_L * d, chi_R).conj().T
            E_zz = A_flat_H @ _apply_local_op_jax(sz_diag, A_cur).reshape(chi_L * d, chi_R)
            E_pm = A_flat_H @ _apply_local_op_jax(sp_op, A_cur).reshape(chi_L * d, chi_R)
            E_mp = A_flat_H @ _apply_local_op_jax(sm_op, A_cur).reshape(chi_L * d, chi_R)
            for b in range(a + 1, N):
                Ab = As[b]
                v_zz = float(jnp.real(_close_right_identity_jax(E_zz, Ab, sz_diag, Ab)))
                v_pm = float(jnp.real(_close_right_identity_jax(E_pm, Ab, sm_op, Ab)))
                v_mp = float(jnp.real(_close_right_identity_jax(E_mp, Ab, sp_op, Ab)))
                val = v_zz + 0.5 * (v_pm + v_mp)
                S_mps[a, b] = S_mps[b, a] = val
                if b < N - 1:
                    E_zz = _transfer_step_jax(E_zz, Ab, None, Ab)
                    E_pm = _transfer_step_jax(E_pm, Ab, None, Ab)
                    E_mp = _transfer_step_jax(E_mp, Ab, None, Ab)
            _, R = jnp.linalg.qr(A_cur.reshape(chi_L * d, chi_R), mode="reduced")
            An = As[a + 1]
            A_cur = (R @ An.reshape(An.shape[0], -1)).reshape(R.shape[0], d, An.shape[2])

    return _unpermute_matrix(jnp.asarray(S_mps, dtype=jnp.float64), order)


def mps_pair_correlations(
    mps: MPS | Any,
    *,
    site_order: Sequence[int] | None = None,
    bonds: Sequence[tuple[int, int]] | Array | None = None,
) -> PairCorrelations:
    r"""Compute exact bare $s$-wave `P_s_ij` and singlet-bond `P_bond` correlations in pure JAX."""
    jmps = _as_jax_mps(mps).canonicalize(0).normalize()
    N = jmps.n_sites
    order = normalize_site_order(N, site_order)
    inv_order = np.empty(N, dtype=np.int64)
    for p, site_idx in enumerate(order):
        inv_order[site_idx] = p

    site = SpinfulFermionSite()
    pair_s_dag = site.op("pair_s_dag")
    pair_s = site.op("pair_s")
    c_dn_F = site.op("c_dn_F")
    c_up_F = site.op("c_up_F")
    c_up = site.op("c_up")
    c_dn = site.op("c_dn")
    F_diag = jnp.diag(site.op("F"))
    n_dbl_diag = jnp.diag(site.op("n_dbl"))

    # 1. Onsite s-wave pairing P_s_ij via unified MPS.expect_two_site
    P_s_mps = jmps.expect_two_site(
        pair_s_dag, pair_s, string_op=None, diag_op=n_dbl_diag, hermitian=True
    )
    P_s_phys = _unpermute_matrix(P_s_mps.astype(jnp.complex128), order)

    bonds_arr = (
        np.zeros((0, 2), dtype=np.int64)
        if bonds is None
        else np.asarray(bonds, dtype=np.int64).reshape(-1, 2)
    )
    M_bonds = bonds_arr.shape[0]
    if M_bonds == 0:
        return PairCorrelations(
            P_s_ij=P_s_phys,
            P_bond=jnp.zeros((0, 0), dtype=jnp.complex128),
        )

    # 2. Exact singlet-bond correlations P_bond[alpha, beta] = <b_alpha psi | b_beta psi>
    As_R = jmps.tensors
    L_env: list[Array] = [jnp.ones((1, 1), dtype=jmps.dtype)]
    for k in range(N):
        L_env.append(_transfer_step_jax(L_env[-1], As_R[k], None, As_R[k]))

    bond_specs: list[list[tuple[float, int, int, Array, Array | None]]] = []
    bond_spans: list[tuple[int, int]] = []
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for bi, bj in bonds_arr:
        pi, pj = int(inv_order[int(bi)]), int(inv_order[int(bj)])
        if pi == pj:
            bond_specs.append([(math.sqrt(2.0), pi, pi, pair_s, None)])
            bond_spans.append((pi, pi))
        else:
            a, b = (pi, pj) if pi < pj else (pj, pi)
            bond_specs.append(
                [
                    (inv_sqrt2, a, b, c_dn_F, c_up),
                    (-inv_sqrt2, a, b, c_up_F, c_dn),
                ]
            )
            bond_spans.append((a, b))

    def _op_at(spec: tuple[float, int, int, Array, Array | None], k: int):
        _, a, b, op_a, op_b = spec
        if k == a:
            return op_a
        if op_b is not None and k == b:
            return op_b
        if a < k < b:
            return F_diag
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
                        A1_k = _apply_local_op_jax(_op_at(sp1, k), As_R[k])
                        A2_k = _apply_local_op_jax(_op_at(sp2, k), As_R[k])
                        if k < s_max:
                            E = _transfer_step_jax(E, A1_k, None, A2_k)
                        else:
                            total += (sp1[0] * sp2[0]) * complex(
                                _close_right_identity_jax(E, A1_k, None, A2_k)
                            )
            P_bond[idx1, idx2] = total
            P_bond[idx2, idx1] = np.conj(total)

    return PairCorrelations(
        P_s_ij=P_s_phys,
        P_bond=jnp.asarray(P_bond, dtype=jnp.complex128),
    )


def mps_density_density_time_derivative(
    mps: MPS | Any,
    H_eff: EffectiveHubbardHamiltonian,
    *,
    site_order: Sequence[int] | None = None,
    mpo_cutoff: float = 1e-12,
    apply_max_bond: int = 256,
) -> Array:
    r"""Compute exact real `(N, N)` matrix $2\operatorname{Im}\langle\psi | n_i n_j | T_{\mathrm{eff}} \psi\rangle$ in pure JAX."""
    jmps = _as_jax_mps(mps).normalize()
    N = jmps.n_sites
    order = normalize_site_order(N, site_order)

    T_mpo = build_effective_hubbard_jax_mpo(
        H_eff,
        site_order=order,
        penalty=0.0,
        mpo_cutoff=mpo_cutoff,
        hopping_only=True,
    )
    phi = T_mpo.apply(
        jmps, max_bond=apply_max_bond, cutoff=min(mpo_cutoff, 1e-13)
    )

    As = jmps.tensors
    Bs = phi.tensors
    dtype = jnp.result_type(jmps.dtype, phi.dtype)
    site = SpinfulFermionSite()
    n_diag = jnp.diag(site.op("n_tot"))
    n2_diag = jnp.diag(site.op("n2"))

    L_ov: list[Array] = [jnp.ones((1, 1), dtype=dtype)]
    for k in range(N):
        L_ov.append(_transfer_step_jax(L_ov[-1], As[k], None, Bs[k]))

    R_ov: list[Array] = [jnp.ones((1, 1), dtype=dtype)] * (N + 1)
    for k in range(N - 1, -1, -1):
        Ak, Bk = As[k], Bs[k]
        BR = jnp.einsum("lsr,qr->lsq", Bk, R_ov[k + 1])
        R_ov[k] = jnp.einsum("asr,bsr->ab", Ak.conj(), BR)

    M_mps = np.zeros((N, N), dtype=np.complex128)
    for a in range(N):
        E_aa = _transfer_step_jax(L_ov[a], As[a], n2_diag, Bs[a])
        M_mps[a, a] = complex(jnp.sum(E_aa * R_ov[a + 1]))
        if a < N - 1:
            E = _transfer_step_jax(L_ov[a], As[a], n_diag, Bs[a])
            for b in range(a + 1, N):
                E_close = _transfer_step_jax(E, As[b], n_diag, Bs[b])
                val = complex(jnp.sum(E_close * R_ov[b + 1]))
                M_mps[a, b] = val
                M_mps[b, a] = val
                if b < N - 1:
                    E = _transfer_step_jax(E, As[b], None, Bs[b])

    M_phys = _unpermute_matrix(jnp.asarray(M_mps, dtype=jnp.complex128), order)
    return (2.0 * jnp.imag(M_phys)).astype(jnp.float64)


__all__ = [
    "extract_mpo_arrays",
    "extract_mps_arrays",
    "mps_density_density_time_derivative",
    "mps_expect_mpo",
    "mps_moments",
    "mps_pair_correlations",
    "mps_spin_correlations",
]
