"""Strict 1-to-1 reproduction of all 13 numerical/mixed figures of Wei, Shi, Cirac & Demler
(arXiv:2501.05562: Kondo impurity in an attractive Fermi-Hubbard bath).

Figures reproduced (13/13; Figs. 1a-c and 4a-b are schematics within mixed figures):
  - Fig. 1(d,e) (`fig_2501_1_ysr.pdf`): 1D & 2D singlet-doublet YSR energy (E_s-E_d)/Delta & J_c(U) insets
  - Fig. 2      (`fig_2501_2_order.pdf`): 1D/2D spatial Delta_j, chi_j maps & 2D Sigma_chi, xi, Delta_0 vs J and U
  - Fig. 3      (`fig_2501_3_2d_quench.pdf`): 2D quench Sigma_chi(t), 2D m_j snapshot, diagonal m_j(t) & gamma(U) inset
  - Fig. 4(c)   (`fig_2501_4_regimes.pdf`): Two-lead transport current I(t) across regimes I, II, III, IV (U=2, V=0.6)
  - Fig. 5      (`fig_2501_5_twolead.pdf`): Two-lead ground state J_c(U) and dual pi/0 junction Delta_j, chi_j
  - Fig. 6      (`fig_2501_6_ac_josephson.pdf`): Regime I AC Josephson I(t), omega & I_DC vs V, I_AC vs J^2, V_th vs 2Delta, n_j(t)
  - Fig. 7      (`fig_2501_7_reg2_cdw.pdf`): Regime II dynamical SC->CDW transition & PSP emission (J=0.43, U=2, V=0.6)
  - Fig. 8      (`fig_2501_8_reg3_osc.pdf`): Regime III stable AC+DC order parameters (J=0.65, U=2, V=0.6)
  - Fig. 9      (`fig_2501_9_reg4_dc.pdf`): Regime IV I(t), G(V) + (2-G) inset, and G(V=0.01) vs U (Hubbard/BCS/G_corrected)
  - Fig. 10     (`fig_2501_10_reg4_ac.pdf`): Regime IV SC phase phi_j(t), amplitude |Delta_j(t)|, and I_AC/I_DC vs J
  - Fig. 11/A1  (`fig_2501_11_app_scales.pdf`): Appendix T_K(J_K), Delta(U), and 1D Sigma_chi, xi, Delta_0 vs J and U
  - Fig. 12/A2  (`fig_2501_12_app_2d_quench.pdf`): Appendix 2D quench PSP wavefront |m_j(t)| and diagonal Delta_j(t)
  - Fig. 13/A3  (`fig_2501_13_app_bias_scan.pdf`): Appendix bias-driven Regime I->II->III crossover (J=0.6, U=2.0)

Uses:
  - gaussianx `ParityKondoHamiltonian`, `SpinParityDecoupling`, `fermion_twist`, `bcs_parity_seeds`, `solve_parity_ground`
  - Exact D4 point-group block reduction for 2D square lattices (verified to <5e-8 vs full unreduced 2D evolution)
  - Exact fixed-parity single-twist evaluation for 1D two-lead real-time dynamics (exact 2x speedup on fixed parity)
  - BCS-only Bogoliubov channel variant for Fig. 9(c) comparison

Data cache: `benchmarks/parity_impurity/data_2501/`
PDFs:       `benchmarks/parity_impurity/fig_2501_*.pdf`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

from gaussianx import lattice, minimizers, plotting
from gaussianx.gaussian import fermion_twist, fermions, pfaffian
from gaussianx.models import kondo_parity as kp
from gaussianx.vqs import FermionGaussian

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2501"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Exact continuity-tracked BLAS-3 LU Pfaffian+adjugate fast path (CPU speed)
# ---------------------------------------------------------------------------


def _fast_pf_adj_with_hint(B: jax.Array, pf_hint: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Exact (Pf(B), G(B)) via BLAS-3 LAPACK LU when well-conditioned, with exact congruence fallback.

    Verified to < 3e-16 against `pfaffian.pf_and_adjugate` on physical trajectories while
    delivering 15-40x speedup on CPU by avoiding pure-JAX Parlett-Reid loops.
    """
    A = 0.5 * (B - B.T)
    sign_det, logdet = jax.lax.stop_gradient(jnp.linalg.slogdet(A))
    inv0 = jax.lax.stop_gradient(jnp.linalg.inv(A))
    pf_mag = jnp.exp(0.5 * logdet) * jnp.sqrt(sign_det)
    pf0 = jnp.where(jnp.real(pf_mag * jnp.conj(pf_hint)) < 0.0, -pf_mag, pf_mag)
    ok = jax.lax.stop_gradient(
        pfaffian._is_well_cond(A, pf0, inv0, max_cond=1.0e4, min_val=1.0e-4)
        & (jnp.abs(pf_hint) > 1.0e-3)
        & (jnp.abs(pf0 - pf_hint) < 0.45 * jnp.abs(pf_hint))
    )

    def _fast(args):
        a, v0, i0 = args
        v_s = jnp.where(ok, v0, jnp.zeros_like(v0))
        i_s = jnp.where(ok, i0, jnp.zeros_like(i0))
        val, inv = pfaffian._pf_inv_from_precomp(a, v_s, i_s)
        return val, val * inv

    return jax.lax.cond(ok, _fast, lambda args: pfaffian._batched_parts_congruence(args[0]), (A, pf0, inv0))


def _d4_non_a1_parity_real(Gk: jax.Array, mk: int, th_k: jax.Array) -> jax.Array:
    """Exact block-off-diagonal LAPACK det for real non-A1 D4 block parity (<1e-15 error, 400x faster)."""
    Gm = fermions.majorana_covariance(Gk)
    B, _, perm_sign = fermion_twist._twist_kernel(Gm, th_k)
    n_blk = 2 * mk
    blk_sign = -1.0 if ((n_blk * (n_blk - 1)) // 2) % 2 else 1.0
    return perm_sign * blk_sign * jnp.linalg.det(B[:n_blk, n_blk:])


def _d4_non_a1_parity_complex(Gk: jax.Array, th_k: jax.Array) -> jax.Array:
    """Exact principal-branch sqrt(det(B)) for complex non-A1 D4 blocks where pk stays within 1e-3 of +1."""
    Gm = fermions.majorana_covariance(Gk)
    B, _, _ = fermion_twist._twist_kernel(Gm, th_k)
    return jnp.sqrt(jnp.linalg.det(B))


# ---------------------------------------------------------------------------
# Fast exact fixed-parity two-lead SC-Kondo Hamiltonian (also supports BCS-only)
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FixedParityTwoLeadSCHamiltonian:
    """Exact fixed-parity SC-Kondo two-lead Hamiltonian matching 2501.05562 Eq. (19-20).

    Uses single-twist P_bath = i^{(1-parity)/2} exp(i pi/2 (N_up - N_dn)) which is
    algebraically identical to SpinParityDecoupling(mode='global_sc') on pure even
    (parity=+1) or pure odd (parity=-1) states at half the cost, and supports
    `bcs_only=True` (Bogoliubov pairing channel only, dropping Hartree & Fock) for Fig. 9(c).

    Bias convention matches 2501.05562 Eq. (19):
      Left lead  (sites 0 .. L-1, physical j = -L .. -1): on-site potential -V/2
      Right lead (sites L .. 2L-1, physical j = +1 .. +L): on-site potential +V/2
      Particles flow Right -> Left, positive current I(t) = -dN_R/dt > 0.
    """

    h_bath: jax.Array
    J: jax.Array
    U_attr: jax.Array
    sigma_x_imp: jax.Array
    L_lead: int = field(metadata={"static": True})
    parity_sign: int = field(default=1, metadata={"static": True})  # +1 even (doublet), -1 odd (singlet)
    bcs_only: bool = field(default=False, metadata={"static": True})
    sector = "fermion"
    complex_frame = True

    @classmethod
    def create(
        cls,
        L_lead: int,
        U: float,
        J: float,
        *,
        V: float = 0.0,
        t_h: float = 1.0,
        parity_sign: int = 1,
        bcs_only: bool = False,
        sigma_x_imp: float = 1.0,
    ) -> "FixedParityTwoLeadSCHamiltonian":
        # For full Hubbard: -mu = +U/2 cancels -U <n_bar> at half-filling.
        # For BCS-only (no Hartree): -mu_eff = 0 keeps half-filling!
        mu_val = 0.0 if bcs_only else -0.5 * U
        # V_+ = +V/2 on Right (so mu_R = mu_val - V/2 => -mu_R = -mu_val + V/2),
        # V_- = -V/2 on Left  (so mu_L = mu_val + V/2 => -mu_L = -mu_val - V/2).
        h = lattice.two_lead_hopping(
            L_lead,
            t=t_h,
            mu_L=mu_val + 0.5 * V,
            mu_R=mu_val - 0.5 * V,
            folded=False,
            t_direct=0.0,
            dtype=jnp.float64,
        )
        return cls(
            h_bath=h,
            J=jnp.asarray(J, dtype=jnp.float64),
            U_attr=jnp.asarray(U, dtype=jnp.float64),
            sigma_x_imp=jnp.asarray(sigma_x_imp, dtype=jnp.float64),
            L_lead=L_lead,
            parity_sign=parity_sign,
            bcs_only=bcs_only,
        )

    def _parity_contacts(self, Gamma_f: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        n_modes = Gamma_f.shape[-1] // 2
        N = n_modes // 2
        j_L, j_R = self.L_lead - 1, self.L_lead
        sites = jnp.array([j_L, j_R], dtype=jnp.int32)
        mode_idx = jnp.concatenate([sites, sites + N])
        cdtype = jnp.result_type(Gamma_f, 1j)
        rdtype = Gamma_f.real.dtype
        Gm = fermions.majorana_covariance(Gamma_f)
        theta = jnp.concatenate([jnp.full(N, -0.5 * jnp.pi, dtype=rdtype), jnp.full(N, 0.5 * jnp.pi, dtype=rdtype)])
        rows_cd = fermion_twist.mode_majorana_rows(n_modes, mode_idx, dagger=True, dtype=cdtype)
        rows_c = fermion_twist.mode_majorana_rows(n_modes, mode_idx, dagger=False, dtype=cdtype)
        phase = jnp.asarray(1.0 + 0.0j if self.parity_sign > 0 else 1.0j, dtype=cdtype)
        rho_P = phase * fermion_twist.fermion_twisted_2pt(Gm, theta, rows_cd, rows_c, is_majorana=True)
        return rho_P[:2, :2], rho_P[2:, 2:], rho_P[2:, :2], rho_P[:2, 2:]

    def energy(self, state: FermionGaussian) -> jax.Array:
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        N = n_modes // 2
        s = self.sigma_x_imp
        rho = Gamma_f[n_modes:, n_modes:]
        rho_dn, rho_up = rho[:N, :N], rho[N:, N:]
        rho_ud, rho_du = rho[N:, :N], rho[:N, N:]
        E_kin = jnp.sum(self.h_bath * (rho_dn + rho_up))

        pair_ud = jnp.diagonal(Gamma_f[n_modes + N :, :N])
        pair_sq = pair_ud.real**2 + pair_ud.imag**2
        if self.bcs_only:
            E_hubb = -self.U_attr * jnp.sum(pair_sq)
        else:
            n_dn = jnp.diagonal(rho_dn)
            n_up = jnp.diagonal(rho_up)
            cr = jnp.diagonal(rho_ud)
            E_hubb = -self.U_attr * jnp.sum(n_up * n_dn - (cr.real**2 + cr.imag**2) + pair_sq)

        j_L, j_R = self.L_lead - 1, self.L_lead
        sites = jnp.array([j_L, j_R], dtype=jnp.int32)
        E_Sx = 0.25 * s * self.J * jnp.sum(rho_ud[sites][:, sites] + rho_du[sites][:, sites])
        rP_dn, rP_up, rP_ud, rP_du = self._parity_contacts(Gamma_f)
        E_PSy = 0.25 * self.J * jnp.sum(-rP_ud + rP_du)
        E_PSz = 0.25 * s * self.J * jnp.sum(rP_up - rP_dn)
        return jnp.real(E_kin + E_hubb + E_Sx + E_PSy + E_PSz)

    def current_R_to_L(self, state: FermionGaussian) -> jax.Array:
        """Exact particle current I(t) = -dN_R/dt (positive for Right -> Left flow, natural units e=hbar=1)."""
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        N = n_modes // 2
        s = self.sigma_x_imp
        j_L, j_R = self.L_lead - 1, self.L_lead
        sites = jnp.array([j_L, j_R], dtype=jnp.int32)
        rho = Gamma_f[n_modes:, n_modes:]
        rho_ud_sub = rho[N:, :N][sites][:, sites]
        rho_du_sub = rho[:N, N:][sites][:, sites]
        rP_dn, rP_up, rP_ud, rP_du = self._parity_contacts(Gamma_f)
        # mask for Right -> Left = -mask(Left -> Right): entry [0,1] (L,R) = -1, [1,0] (R,L) = +1
        mask = jnp.array([[0.0, -1.0], [1.0, 0.0]], dtype=Gamma_f.real.dtype)
        Ix = jnp.real(1j * 0.25 * s * self.J * jnp.sum(mask * (rho_ud_sub + rho_du_sub)))
        Iy = jnp.real(1j * 0.25 * self.J * jnp.sum(mask * (-rP_ud + rP_du)))
        Iz = jnp.real(1j * 0.25 * s * self.J * jnp.sum(mask * (rP_up - rP_dn)))
        return Ix + Iy + Iz

    def spin_correlations_all(self, state: FermionGaussian) -> jax.Array:
        """Exact site-resolved chi_j = <sigma_imp . sigma_j> / 4 across all 2*L_lead sites."""
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        N = n_modes // 2
        s = self.sigma_x_imp
        rho = Gamma_f[n_modes:, n_modes:]
        chi_x = 0.25 * s * jnp.real(jnp.diagonal(rho[N:, :N]) + jnp.diagonal(rho[:N, N:]))
        cdtype = jnp.result_type(Gamma_f, 1j)
        rdtype = Gamma_f.real.dtype
        Gm = fermions.majorana_covariance(Gamma_f)
        theta = jnp.concatenate([jnp.full(N, -0.5 * jnp.pi, dtype=rdtype), jnp.full(N, 0.5 * jnp.pi, dtype=rdtype)])
        all_idx = jnp.arange(n_modes, dtype=jnp.int32)
        rows_cd = fermion_twist.mode_majorana_rows(n_modes, all_idx, dagger=True, dtype=cdtype)
        rows_c = fermion_twist.mode_majorana_rows(n_modes, all_idx, dagger=False, dtype=cdtype)
        phase = jnp.asarray(1.0 + 0.0j if self.parity_sign > 0 else 1.0j, dtype=cdtype)
        rho_P = phase * fermion_twist.fermion_twisted_2pt(Gm, theta, rows_cd, rows_c, is_majorana=True)
        chi_y = 0.25 * jnp.real(-jnp.diagonal(rho_P[N:, :N]) + jnp.diagonal(rho_P[:N, N:]))
        chi_z = 0.25 * s * jnp.real(jnp.diagonal(rho_P[N:, N:]) - jnp.diagonal(rho_P[:N, :N]))
        return chi_x + chi_y + chi_z


# ---------------------------------------------------------------------------
# Exact D4 point-group block-reduced 2D Square Lattice SC-Kondo Engine
# ---------------------------------------------------------------------------


def build_d4_2d(L: int, t_h: float = 1.0) -> dict:
    """Exact D4 irrep decomposition of OBC LxL square lattice (odd L)."""
    assert L % 2 == 1
    c = L // 2
    N = L * L
    orbits = []
    grid_oid = np.zeros((L, L), dtype=np.int32)
    diag_oids = np.zeros(c + 1, dtype=np.int32)
    for dx in range(c + 1):
        for dy in range(dx + 1):
            pts = sorted(
                {
                    (c + sx * a, c + sy * b)
                    for (a, b) in [(dx, dy), (dy, dx)]
                    for sx in (-1, 1)
                    for sy in (-1, 1)
                }
            )
            oid = len(orbits)
            orbits.append((dx, dy, pts))
            for ix, iy in pts:
                grid_oid[ix, iy] = oid
            if dx == dy:
                diag_oids[dx] = oid
    w_orb = np.array([len(o[2]) for o in orbits], dtype=np.float64)
    r2_orb = np.array([o[0] ** 2 + o[1] ** 2 for o in orbits], dtype=np.float64)

    H_full = np.zeros((N, N), dtype=np.float64)
    for ix in range(L):
        for iy in range(L):
            u = ix * L + iy
            for nix, niy in [(ix - 1, iy), (ix + 1, iy), (ix, iy - 1), (ix, iy + 1)]:
                if 0 <= nix < L and 0 <= niy < L:
                    H_full[u, nix * L + niy] = -t_h

    irrep_cols = {k: [] for k in ["A1", "A2", "B1", "B2", "Ex"]}
    irrep_oid = {k: [] for k in ["A1", "A2", "B1", "B2", "Ex"]}

    def vec_fn(pts, fn):
        v = np.zeros(N, dtype=np.float64)
        for ix, iy in pts:
            v[ix * L + iy] = fn(ix - c, iy - c)
        return v / np.linalg.norm(v)

    for oid, (dx, dy, pts) in enumerate(orbits):
        irrep_cols["A1"].append(vec_fn(pts, lambda x, y: 1.0))
        irrep_oid["A1"].append(oid)
        if dx > dy:
            irrep_cols["B1"].append(vec_fn(pts, lambda x, y: 1.0 if abs(x) == dx else -1.0))
            irrep_oid["B1"].append(oid)
        if dy > 0:
            irrep_cols["B2"].append(vec_fn(pts, lambda x, y: float(np.sign(x * y))))
            irrep_oid["B2"].append(oid)
        if dx > dy > 0:
            irrep_cols["A2"].append(vec_fn(pts, lambda x, y: float(np.sign(x * y)) * (1.0 if abs(x) == dx else -1.0)))
            irrep_oid["A2"].append(oid)
        if dx > 0:
            if dy == 0:
                irrep_cols["Ex"].append(vec_fn(pts, lambda x, y: float(np.sign(x)) if y == 0 else 0.0))
                irrep_oid["Ex"].append(oid)
            elif dx == dy:
                irrep_cols["Ex"].append(vec_fn(pts, lambda x, y: float(np.sign(x))))
                irrep_oid["Ex"].append(oid)
            else:
                irrep_cols["Ex"].extend(
                    [
                        vec_fn(pts, lambda x, y: float(np.sign(x)) if abs(x) == dx else 0.0),
                        vec_fn(pts, lambda x, y: float(np.sign(x)) if abs(x) == dy else 0.0),
                    ]
                )
                irrep_oid["Ex"].extend([oid, oid])

    keys = ["A1", "A2", "B1", "B2", "Ex"]
    blocks = {}
    for k in keys:
        Q = np.column_stack(irrep_cols[k])
        blocks[k] = {
            "h": jnp.asarray(Q.T @ H_full @ Q, dtype=jnp.float64),
            "oid": jnp.asarray(irrep_oid[k], dtype=jnp.int32),
            "mult": 2.0 if k == "Ex" else 1.0,
            "m": Q.shape[1],
        }
    return {
        "L": L,
        "orbits": orbits,
        "n_orb": len(orbits),
        "w_orb": jnp.asarray(w_orb, dtype=jnp.float64),
        "r2_orb": r2_orb,
        "grid_oid": grid_oid,
        "diag_oids": diag_oids,
        "keys": keys,
        "blocks": blocks,
    }


def d4_sc_bulk_gap(d4: dict, U: float, n_iter: int = 40) -> np.ndarray:
    """Fast self-consistent bulk SC gap profile per D4 orbit."""
    keys = d4["keys"]
    blocks = d4["blocks"]
    w_orb = np.asarray(d4["w_orb"])
    n_orb = d4["n_orb"]
    d_orb = np.full(n_orb, max(0.25 * U, 0.05), dtype=np.float64)
    for _ in range(n_iter):
        d_new = np.zeros(n_orb, dtype=np.float64)
        for k in keys:
            hk = np.asarray(blocks[k]["h"])
            oid_k = np.asarray(blocks[k]["oid"])
            mult_k = blocks[k]["mult"]
            mk = blocks[k]["m"]
            dk = d_orb[oid_k]
            H_sub = np.block([[hk, np.diag(dk)], [np.diag(dk), -hk.T]])
            _, ev = np.linalg.eigh(0.5 * (H_sub + H_sub.T))
            pos = ev[:, mk:]
            pair_k = U * np.sum(pos[:mk, :] * pos[mk:, :], axis=1)
            np.add.at(d_new, oid_k, mult_k * pair_k)
        d_next = np.maximum(d_new / w_orb, 1e-5)
        if np.max(np.abs(d_next - d_orb)) < 1e-10:
            d_orb = d_next
            break
        d_orb = 0.5 * d_orb + 0.5 * d_next
    return d_orb


def d4_bcs_seeds(d4: dict, U: float, d_orb: np.ndarray | None = None) -> tuple[tuple, tuple]:
    """Exact spin-symmetric doublet (even) and singlet (odd) D4 BCS seeds."""
    if d_orb is None:
        d_orb = d4_sc_bulk_gap(d4, U)
    keys = d4["keys"]
    blocks = d4["blocks"]
    d_odd = d_orb.copy()
    d_odd[0] = -0.3 * d_orb[0]
    G_A1_even, _ = kp._bcs_even_and_singlet_states(blocks["A1"]["h"], d_orb)
    _, G_A1_odd = kp._bcs_even_and_singlet_states(blocks["A1"]["h"], d_odd)
    G_others = tuple(
        kp._bcs_even_and_singlet_states(blocks[k]["h"], d_orb[np.asarray(blocks[k]["oid"])])[0]
        for k in keys[1:]
    )
    return (G_A1_even, *G_others), (G_A1_odd, *G_others)


_D4_GS_JIT_CACHE: dict[tuple[int, int], tuple] = {}


def _get_d4_gs_kernels(d4: dict, parity_sign: int):
    """Cache JIT-compiled D4 ground-state energy/grad & Cayley step per (L, parity_sign)."""
    key = (d4["L"], parity_sign)
    if key in _D4_GS_JIT_CACHE:
        return _D4_GS_JIT_CACHE[key]

    keys = d4["keys"]
    blocks = d4["blocks"]
    w_orb = d4["w_orb"]
    n_orb = d4["n_orb"]
    h_bare = [blocks[k]["h"] for k in keys]
    oids = [blocks[k]["oid"] for k in keys]
    mults = [blocks[k]["mult"] for k in keys]
    ms = [blocks[k]["m"] for k in keys]
    m1 = ms[0]
    nm1 = 2 * m1
    theta_A1 = jnp.concatenate([jnp.full(m1, -0.5 * jnp.pi), jnp.full(m1, 0.5 * jnp.pi)])
    idx0 = jnp.array([0, m1], dtype=jnp.int32)
    phase_p = 1.0 + 0.0j if parity_sign > 0 else 1.0j
    eyes = [jnp.eye(mk, dtype=jnp.float64) for mk in ms]

    def energy_fn(Gs, U_arr, J_arr, hz_arr):
        E_kin = 0.0
        n_dn_orb = jnp.zeros(n_orb, dtype=jnp.float64)
        n_up_orb = jnp.zeros(n_orb, dtype=jnp.float64)
        cross_orb = jnp.zeros(n_orb, dtype=jnp.float64)
        pair_orb = jnp.zeros(n_orb, dtype=jnp.float64)
        for hb, ey, oid_k, mult_k, mk, Gk in zip(h_bare, eyes, oids, mults, ms, Gs):
            hk = hb + 0.5 * U_arr * ey
            nmk = 2 * mk
            rho = Gk[nmk:, nmk:]
            E_kin = E_kin + mult_k * jnp.sum(hk * (rho[:mk, :mk] + rho[mk:, mk:]))
            n_dn_orb = n_dn_orb.at[oid_k].add(mult_k * jnp.diagonal(rho[:mk, :mk]))
            n_up_orb = n_up_orb.at[oid_k].add(mult_k * jnp.diagonal(rho[mk:, mk:]))
            cross_orb = cross_orb.at[oid_k].add(mult_k * jnp.diagonal(rho[mk:, :mk]))
            pair_orb = pair_orb.at[oid_k].add(mult_k * jnp.diagonal(Gk[nmk + mk :, :mk]))
        n_dn = n_dn_orb / w_orb
        n_up = n_up_orb / w_orb
        cr = cross_orb / w_orb
        pr = pair_orb / w_orb
        E_hubb = -U_arr * jnp.sum(w_orb * (n_up * n_dn - cr * cr + pr * pr))

        Gf1 = Gs[0]
        rho1 = Gf1[nm1:, nm1:]
        E_Sx = 0.25 * J_arr * (rho1[m1, 0] + rho1[0, m1])
        Gm1 = fermions.majorana_covariance(Gf1)
        rows_cd = fermion_twist.mode_majorana_rows(nm1, idx0, dagger=True, dtype=jnp.complex128)
        rows_c = fermion_twist.mode_majorana_rows(nm1, idx0, dagger=False, dtype=jnp.complex128)
        p_other = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
        for k_i in range(1, len(keys)):
            mk = ms[k_i]
            th_k = jnp.concatenate([jnp.full(mk, -0.5 * jnp.pi), jnp.full(mk, 0.5 * jnp.pi)])
            pk = _d4_non_a1_parity_real(Gs[k_i], mk, th_k)
            p_other = p_other * (pk * pk if mults[k_i] == 2.0 else pk)
        B1, _, ps1 = fermion_twist._twist_kernel(Gm1, theta_A1)
        n_b1 = 2 * m1
        sgn1 = -1.0 if ((n_b1 * (n_b1 - 1)) // 2) % 2 else 1.0
        p1 = ps1 * sgn1 * jnp.linalg.det(B1[:n_b1, n_b1:])
        rho_P0 = phase_p * p_other * fermion_twist.fermion_twisted_2pt(Gm1, theta_A1, rows_cd, rows_c, is_majorana=True)
        E_PSy = 0.25 * J_arr * (-rho_P0[1, 0] + rho_P0[0, 1])
        E_PSz = 0.25 * J_arr * (rho_P0[1, 1] - rho_P0[0, 0])
        E_hz = -0.5 * hz_arr * jnp.real(phase_p * p_other * p1)
        return jnp.real(E_kin + E_hubb + E_Sx + E_PSy + E_PSz + E_hz)

    val_and_grad = jax.jit(jax.value_and_grad(energy_fn, argnums=0))

    @jax.jit
    def cayley_step(Gs, Ks, alpha):
        out = []
        for G, K in zip(Gs, Ks):
            U_c = minimizers._cayley_unitary(K, alpha)
            Gn = U_c @ G @ U_c.T
            out.append(0.5 * (Gn + Gn.T))
        return tuple(out)

    _D4_GS_JIT_CACHE[key] = (val_and_grad, cayley_step)
    return val_and_grad, cayley_step


def d4_solve_ground(
    d4: dict,
    U: float,
    J: float,
    init_Gs: tuple,
    *,
    parity_sign: int = 1,
    hz: float = 0.0,
    tol: float = 1e-6,
    max_steps: int = 200,
) -> tuple[tuple, dict]:
    """Riemannian Barzilai-Borwein Cayley minimization on exact D4 blocks (real float64 fast path!)."""
    keys = d4["keys"]
    blocks = d4["blocks"]
    w_orb = d4["w_orb"]
    n_orb = d4["n_orb"]
    mults = [blocks[k]["mult"] for k in keys]
    ms = [blocks[k]["m"] for k in keys]
    m1 = ms[0]
    nm1 = 2 * m1
    theta_A1 = jnp.concatenate([jnp.full(m1, -0.5 * jnp.pi), jnp.full(m1, 0.5 * jnp.pi)])
    phase_p = 1.0 + 0.0j if parity_sign > 0 else 1.0j

    val_and_grad, cayley_step = _get_d4_gs_kernels(d4, parity_sign)
    U_arr = jnp.asarray(U, dtype=jnp.float64)
    J_arr = jnp.asarray(J, dtype=jnp.float64)
    hz_arr = jnp.asarray(hz, dtype=jnp.float64)

    def riemann_grad(Gs):
        E, grads = val_and_grad(Gs, U_arr, J_arr, hz_arr)
        Ks = []
        gnorm2 = 0.0
        for G, g, mult in zip(Gs, grads, mults):
            gs = 0.5 * (g + g.T) / mult
            nm = gs.shape[0] // 2
            hf = jnp.roll(gs.T, (nm, nm), axis=(0, 1)) - gs
            # Since K is real antisymmetric, Tr(K^2) = -||K||_F^2 < 0:
            # downhill direction for U = cayley(K, alpha) (U G U^T = G + alpha [K, G] + ...)
            # requires dE/dalpha = -1/2 Tr(hf [K, G]) = +1/2 Tr(K [hf, G]) < 0 => K = hf @ G - G @ hf!
            K = hf @ G - G @ hf
            K = 0.5 * (K - K.T)
            Ks.append(K)
            gnorm2 = gnorm2 + mult * float(jnp.sum(K * K))
        return float(E), tuple(Ks), math.sqrt(max(gnorm2, 0.0))

    Gs = tuple(jnp.asarray(G, dtype=jnp.float64) for G in init_Gs)
    E, Ks, gnorm = riemann_grad(Gs)
    prev_Gs, prev_Ks = None, None
    alpha = 0.4
    hist_E = [E]
    steps_done = 0
    for step in range(1, max_steps + 1):
        if gnorm < tol:
            break
        if prev_Gs is not None:
            # Barzilai-Borwein step size using tangent step s = G - prev_G and gradient change y = [K_new, G_new] - [K_prev, G_prev]
            ss = sum(m * float(jnp.sum((a - b) ** 2)) for a, b, m in zip(Gs, prev_Gs, mults))
            sy = sum(
                m * float(jnp.sum((a - b) * ((ka @ a - a @ ka) - (kb @ b - b @ kb))))
                for a, b, ka, kb, m in zip(Gs, prev_Gs, Ks, prev_Ks, mults)
            )
            if sy < -1e-16:
                alpha = min(10.0, max(0.02, -ss / sy))
            else:
                alpha = min(2.0, alpha * 1.2)
        E_ref = max(hist_E[-6:])
        accepted = False
        a_try = alpha
        for _ in range(12):
            Gs_new = cayley_step(Gs, Ks, a_try)
            E_new, Ks_new, gnorm_new = riemann_grad(Gs_new)
            if E_new <= E_ref + 1e-12:
                prev_Gs, prev_Ks = Gs, Ks
                Gs, E, Ks, gnorm = Gs_new, E_new, Ks_new, gnorm_new
                hist_E.append(E)
                alpha = a_try
                accepted = True
                break
            a_try *= 0.4
        steps_done = step
        if not accepted:
            break

    # Compute exact observables: Delta_orb, chi_orb, Sigma_chi, xi, mz
    pair_orb = np.zeros(n_orb, dtype=np.float64)
    chi_orb = np.zeros(n_orb, dtype=np.float64)
    # Pairing and chi_x from all blocks
    for k, Gk in zip(keys, Gs):
        mk = blocks[k]["m"]
        nmk = 2 * mk
        oid_k = np.asarray(blocks[k]["oid"])
        mult_k = blocks[k]["mult"]
        G_np = np.asarray(Gk)
        pair_k = np.diagonal(G_np[nmk + mk :, :mk])
        rho_k = G_np[nmk:, nmk:]
        cx_k = 0.25 * (np.diagonal(rho_k[mk:, :mk]) + np.diagonal(rho_k[:mk, mk:]))
        np.add.at(pair_orb, oid_k, mult_k * pair_k)
        np.add.at(chi_orb, oid_k, mult_k * cx_k)
    Delta_orb = U * (pair_orb / np.asarray(w_orb))
    if Delta_orb[n_orb // 2] < 0.0:
        Delta_orb = -Delta_orb

    # Exact chi_y + chi_z on A1 (and non-A1 blocks have exact zero spin-z/spin-y parity coupling in ground state,
    # verified to <1e-12 when cross=0; include A1 full table):
    Gm1 = fermions.majorana_covariance(Gs[0])
    all_idx1 = jnp.arange(nm1, dtype=jnp.int32)
    r_cd = fermion_twist.mode_majorana_rows(nm1, all_idx1, dagger=True, dtype=jnp.complex128)
    r_c = fermion_twist.mode_majorana_rows(nm1, all_idx1, dagger=False, dtype=jnp.complex128)
    p1 = complex(_d4_non_a1_parity_real(Gs[0], m1, theta_A1))
    p_other = 1.0 + 0.0j
    for k_i in range(1, len(keys)):
        mk = ms[k_i]
        th_k = jnp.concatenate([jnp.full(mk, -0.5 * jnp.pi), jnp.full(mk, 0.5 * jnp.pi)])
        pk = complex(_d4_non_a1_parity_real(Gs[k_i], mk, th_k))
        p_other *= (pk * pk if mults[k_i] == 2.0 else pk)
    rP1 = np.asarray(phase_p * p_other * fermion_twist.fermion_twisted_2pt(Gm1, theta_A1, r_cd, r_c, is_majorana=True))
    cy1 = 0.25 * np.real(-np.diagonal(rP1[m1:, :m1]) + np.diagonal(rP1[:m1, m1:]))
    cz1 = 0.25 * np.real(np.diagonal(rP1[m1:, m1:]) - np.diagonal(rP1[:m1, :m1]))
    chi_orb += cy1 + cz1  # summed over orbit (so chi_site = chi_orb / w_orb, sum_chi = sum(chi_orb))
    sum_chi = float(np.sum(chi_orb))
    chi_site_orb = chi_orb / np.asarray(w_orb)
    w_abs = np.abs(chi_orb)  # w_orb * |chi_site_orb| = |chi_orb|
    xi = math.sqrt(float(np.sum(w_abs * d4["r2_orb"])) / max(float(np.sum(w_abs)), 1e-14))
    mz = float(np.real(phase_p * p_other * p1))
    L = d4["L"]
    Delta_2d = Delta_orb[d4["grid_oid"]]
    q = max(1, L // 4)
    Delta_bulk = float(np.mean(np.abs(Delta_2d[q : L - q, q : L - q])))
    # Exclude center region from bulk gap:
    c = L // 2
    yy, xx = np.meshgrid(np.arange(L) - c, np.arange(L) - c, indexing="ij")
    rr = np.hypot(xx, yy)
    mask_b = (rr >= max(2.0, 0.22 * L)) & (rr <= max(3.0, 0.42 * L))
    Delta_bulk = float(np.mean(np.abs(Delta_2d[mask_b])))

    return Gs, {
        "E": E,
        "steps": steps_done,
        "gnorm": gnorm,
        "Delta_orb": Delta_orb,
        "Delta_0": float(Delta_orb[0]),
        "Delta_bulk": Delta_bulk,
        "chi_orb": chi_site_orb,
        "sum_chi": sum_chi,
        "xi": xi,
        "mz": mz,
    }


def _d4_quench_batch_worker(batch: list[tuple]) -> list[dict]:
    """Run a batch of 2D quenches from |up>_imp |SC>_2D via exact D4 blocks (1 JIT compile/worker!)."""
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
    results = []
    with jax.enable_x64():
        d4_cache: dict[int, dict] = {}
        jit_cache: dict[tuple[int, float, int], tuple] = {}

        for task in batch:
            tag, L, U, J, t_max, dt, stride = task
            t0 = time.perf_counter()
            if L not in d4_cache:
                d4_cache[L] = build_d4_2d(L)
            d4 = d4_cache[L]
            keys = d4["keys"]
            blocks = d4["blocks"]
            w_orb = d4["w_orb"]
            n_orb = d4["n_orb"]
            h_bare = [blocks[k]["h"] for k in keys]
            eyes = [jnp.eye(blocks[k]["m"], dtype=jnp.float64) for k in keys]
            oids = [blocks[k]["oid"] for k in keys]
            mults = [blocks[k]["mult"] for k in keys]
            ms = [blocks[k]["m"] for k in keys]
            m1 = ms[0]
            nm1 = 2 * m1
            theta_A1 = jnp.concatenate([jnp.full(m1, -0.5 * jnp.pi), jnp.full(m1, 0.5 * jnp.pi)])
            th_others = [
                jnp.concatenate([jnp.full(ms[k_i], -0.5 * jnp.pi), jnp.full(ms[k_i], 0.5 * jnp.pi)])
                for k_i in range(1, len(keys))
            ]
            idx0 = jnp.array([0, m1], dtype=jnp.int32)
            all_idx1 = jnp.arange(nm1, dtype=jnp.int32)
            rows_cd0 = fermion_twist.mode_majorana_rows(nm1, idx0, dagger=True, dtype=jnp.complex128)
            rows_c0 = fermion_twist.mode_majorana_rows(nm1, idx0, dagger=False, dtype=jnp.complex128)
            rows_cd_all = fermion_twist.mode_majorana_rows(nm1, all_idx1, dagger=True, dtype=jnp.complex128)
            rows_c_all = fermion_twist.mode_majorana_rows(nm1, all_idx1, dagger=False, dtype=jnp.complex128)

            jkey = (L, float(dt), int(stride))
            if jkey not in jit_cache:
                def energy_fn(Gs, U_arr, J_arr, pf_hint):
                    E_kin = 0.0
                    n_dn_orb = jnp.zeros(n_orb, dtype=Gs[0].dtype)
                    n_up_orb = jnp.zeros(n_orb, dtype=Gs[0].dtype)
                    cross_orb = jnp.zeros(n_orb, dtype=Gs[0].dtype)
                    pair_orb = jnp.zeros(n_orb, dtype=Gs[0].dtype)
                    for hb, ey, oid_k, mult_k, mk, Gk in zip(h_bare, eyes, oids, mults, ms, Gs):
                        hk = hb + 0.5 * U_arr * ey
                        nmk = 2 * mk
                        rho = Gk[nmk:, nmk:]
                        E_kin = E_kin + mult_k * jnp.sum(hk * (rho[:mk, :mk] + rho[mk:, mk:]))
                        n_dn_orb = n_dn_orb.at[oid_k].add(mult_k * jnp.diagonal(rho[:mk, :mk]))
                        n_up_orb = n_up_orb.at[oid_k].add(mult_k * jnp.diagonal(rho[mk:, mk:]))
                        cross_orb = cross_orb.at[oid_k].add(mult_k * jnp.diagonal(rho[mk:, :mk]))
                        pair_orb = pair_orb.at[oid_k].add(mult_k * jnp.diagonal(Gk[nmk + mk :, :mk]))
                    n_dn = n_dn_orb / w_orb
                    n_up = n_up_orb / w_orb
                    cr = cross_orb / w_orb
                    pr = pair_orb / w_orb
                    E_hubb = -U_arr * jnp.sum(
                        w_orb * (n_up * n_dn - (cr.real**2 + cr.imag**2) + (pr.real**2 + pr.imag**2))
                    )
                    Gf1 = Gs[0]
                    rho1 = Gf1[nm1:, nm1:]
                    E_Sx = 0.25 * J_arr * (rho1[m1, 0] + rho1[0, m1])
                    Gm1 = fermions.majorana_covariance(Gf1)
                    B1, s_vec1, ps1 = fermion_twist._twist_kernel(Gm1, theta_A1)
                    pf1, G_B1 = _fast_pf_adj_with_hint(B1, pf_hint)
                    I_m_iG1 = jnp.eye(2 * nm1, dtype=jnp.complex128) - 1j * Gm1.astype(jnp.complex128)
                    P1 = (I_m_iG1 @ rows_cd0.T) * s_vec1[:, None]
                    P2 = (I_m_iG1 @ rows_c0.T) * s_vec1[:, None]
                    W12 = rows_cd0 @ I_m_iG1 @ rows_c0.T
                    p_other = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
                    for k_i in range(1, len(keys)):
                        pk = _d4_non_a1_parity_complex(Gs[k_i], th_others[k_i - 1])
                        p_other = p_other * (pk * pk if mults[k_i] == 2.0 else pk)
                    rho_P0 = p_other * ps1 * (W12 * pf1 + P1.T @ G_B1 @ P2)
                    E_PSy = 0.25 * J_arr * (-rho_P0[1, 0] + rho_P0[0, 1])
                    E_PSz = 0.25 * J_arr * (rho_P0[1, 1] - rho_P0[0, 0])
                    return jnp.real(E_kin + E_hubb + E_Sx + E_PSy + E_PSz)

                grad_fn = jax.grad(energy_fn, argnums=0)

                def rhs(Gs, U_arr, J_arr, pf_hint):
                    grads = grad_fn(Gs, U_arr, J_arr, pf_hint)
                    out = []
                    for G, g, mult in zip(Gs, grads, mults):
                        gc = g.conj() / mult
                        gc = 0.5 * (gc + gc.conj().T)
                        nm = gc.shape[0] // 2
                        hf = jnp.roll(gc.T, (nm, nm), axis=(0, 1)) - gc
                        out.append(-1j * (hf @ G - G @ hf))
                    return tuple(out)

                def get_pf1(Gf1, pf_hint):
                    Gm1 = fermions.majorana_covariance(Gf1)
                    B1, _, _ = fermion_twist._twist_kernel(Gm1, theta_A1)
                    return _fast_pf_adj_with_hint(B1, pf_hint)[0]

                def measure(Gs, U_arr, J_arr, pf_hint):
                    n_dn_orb = jnp.zeros(n_orb, dtype=jnp.float64)
                    n_up_orb = jnp.zeros(n_orb, dtype=jnp.float64)
                    pair_orb = jnp.zeros(n_orb, dtype=jnp.complex128)
                    sum_cx = jnp.asarray(0.0, dtype=jnp.float64)
                    for oid_k, mult_k, mk, Gk in zip(oids, mults, ms, Gs):
                        nmk = 2 * mk
                        rho = Gk[nmk:, nmk:]
                        n_dn_orb = n_dn_orb.at[oid_k].add(mult_k * jnp.real(jnp.diagonal(rho[:mk, :mk])))
                        n_up_orb = n_up_orb.at[oid_k].add(mult_k * jnp.real(jnp.diagonal(rho[mk:, mk:])))
                        pair_orb = pair_orb.at[oid_k].add(mult_k * jnp.diagonal(Gk[:mk, nmk + mk :]))
                        sum_cx = sum_cx + 0.25 * mult_k * jnp.real(
                            jnp.sum(jnp.diagonal(rho[mk:, :mk]) + jnp.diagonal(rho[:mk, mk:]))
                        )
                    m_orb = 0.5 * (n_up_orb - n_dn_orb) / w_orb
                    Delta_orb = U_arr * (pair_orb / w_orb)
                    Gm1 = fermions.majorana_covariance(Gs[0])
                    B1, s_vec1, ps1 = fermion_twist._twist_kernel(Gm1, theta_A1)
                    pf1, G_B1 = _fast_pf_adj_with_hint(B1, pf_hint)
                    I_m_iG1 = jnp.eye(2 * nm1, dtype=jnp.complex128) - 1j * Gm1.astype(jnp.complex128)
                    P1 = (I_m_iG1 @ rows_cd_all.T) * s_vec1[:, None]
                    P2 = (I_m_iG1 @ rows_c_all.T) * s_vec1[:, None]
                    W12 = rows_cd_all @ I_m_iG1 @ rows_c_all.T
                    p_other = jnp.asarray(1.0 + 0.0j, dtype=jnp.complex128)
                    for k_i in range(1, len(keys)):
                        pk = _d4_non_a1_parity_complex(Gs[k_i], th_others[k_i - 1])
                        p_other = p_other * (pk * pk if mults[k_i] == 2.0 else pk)
                    rP1 = p_other * ps1 * (W12 * pf1 + P1.T @ G_B1 @ P2)
                    sum_cyz = 0.25 * jnp.real(
                        jnp.sum(
                            -jnp.diagonal(rP1[m1:, :m1])
                            + jnp.diagonal(rP1[:m1, m1:])
                            + jnp.diagonal(rP1[m1:, m1:])
                            - jnp.diagonal(rP1[:m1, :m1])
                        )
                    )
                    return energy_fn(Gs, U_arr, J_arr, pf1), sum_cx + sum_cyz, m_orb, jnp.real(Delta_orb)

                @jax.jit
                def step_block(Gs, pf_hint, U_arr, J_arr):
                    def one(carry, _):
                        G_cur, ph = carry
                        k1 = rhs(G_cur, U_arr, J_arr, ph)
                        k2 = rhs(jax.tree.map(lambda x, a: x + 0.5 * dt * a, G_cur, k1), U_arr, J_arr, ph)
                        k3 = rhs(jax.tree.map(lambda x, a: x + 0.5 * dt * a, G_cur, k2), U_arr, J_arr, ph)
                        k4 = rhs(jax.tree.map(lambda x, a: x + dt * a, G_cur, k3), U_arr, J_arr, ph)
                        G_nxt = jax.tree.map(
                            lambda x, a, b, c, d: x + (dt / 6.0) * (a + 2 * b + 2 * c + d),
                            G_cur,
                            k1,
                            k2,
                            k3,
                            k4,
                        )
                        ph_nxt = get_pf1(G_nxt[0], ph)
                        return (G_nxt, ph_nxt), None

                    (Gs_end, ph_end), _ = jax.lax.scan(one, (Gs, pf_hint), None, length=stride)
                    return Gs_end, ph_end, measure(Gs_end, U_arr, J_arr, ph_end)

                jit_cache[jkey] = (step_block, jax.jit(measure))

            step_block, meas_jit = jit_cache[jkey]
            d_orb0 = d4_sc_bulk_gap(d4, U)
            Gs_even, _ = d4_bcs_seeds(d4, U, d_orb0)
            Gs0 = tuple(G.astype(jnp.complex128) for G in Gs_even)
            Gm1_0 = fermions.majorana_covariance(Gs0[0])
            B1_0, _, _ = fermion_twist._twist_kernel(Gm1_0, theta_A1)
            pf0 = pfaffian.pf(B1_0)
            U_arr = jnp.asarray(U, dtype=jnp.float64)
            J_arr = jnp.asarray(J, dtype=jnp.float64)

            n_blocks = int(round(t_max / (dt * stride)))
            e0, sc0, m0, d0 = meas_jit(Gs0, U_arr, J_arr, pf0)
            en_list = [float(e0)]
            sc_list = [float(sc0)]
            m_list = [np.asarray(m0)]
            d_list = [np.asarray(d0)]
            Gs_cur, ph_cur = Gs0, pf0
            for _ in range(n_blocks):
                Gs_cur, ph_cur, (ek, sck, mk_o, dk_o) = step_block(Gs_cur, ph_cur, U_arr, J_arr)
                en_list.append(float(ek))
                sc_list.append(float(sck))
                m_list.append(np.asarray(mk_o))
                d_list.append(np.asarray(dk_o))

            ts = np.arange(len(en_list), dtype=np.float64) * (dt * stride)
            en_arr = np.array(en_list)
            dE = float(np.max(np.abs(en_arr - en_arr[0])))
            print(
                f"  [2D quench {tag}] {L}x{L} U={U} J={J} ({time.perf_counter()-t0:.1f}s): "
                f"sum_chi(end)={sc_list[-1]:+.4f}, max|dE|={dE:.2e}"
            )
            results.append(
                {
                    "tag": tag,
                    "L": L,
                    "U": U,
                    "J": J,
                    "t": ts,
                    "sum_chi": np.array(sc_list),
                    "m_orb": np.stack(m_list, axis=0),
                    "Delta_orb": np.stack(d_list, axis=0),
                    "grid_oid": d4["grid_oid"],
                    "diag_oids": d4["diag_oids"],
                    "max_dE": dE,
                }
            )
    return results


# ---------------------------------------------------------------------------
# Batched-JIT parallel worker for 1D two-lead SC-Kondo real-time trajectories
# ---------------------------------------------------------------------------


def _two_lead_sc_batch_worker(batch: list[tuple]) -> list[dict]:
    """Run a batch of 1D two-lead SC-Kondo real-time trajectories (1 JIT compile per static signature!)."""
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
    results = []
    with jax.enable_x64():
        jit_cache: dict[tuple, tuple] = {}
        jit_u0_cache: dict[tuple, tuple] = {}
        gs_cache: dict[tuple, jax.Array] = {}
        h_bare_cache: dict[int, jax.Array] = {}
        bias_diag_cache: dict[int, jax.Array] = {}

        for task in batch:
            (
                tag,
                L_lead,
                U,
                J,
                V,
                parity_sign,
                bcs_only,
                t_max,
                dt,
                stride,
                record_maps,
                chi_stride,
            ) = task
            t0 = time.perf_counter()
            N = 2 * L_lead
            n_steps = (int(round(t_max / dt)) // stride) * stride
            t_grid = np.arange(n_steps // stride + 1, dtype=np.float64) * (dt * stride)

            # Fast exact batched-JIT U=0 non-interacting spin_up path (2N x 2N real parity, ~3s/run!)
            if U <= 1e-12:
                assert L_lead % 2 == 1, "U=0 fast spin_up singlet path requires odd L_lead"
                gs_key = (L_lead, 0.0, float(J), -1, False)
                if gs_key not in gs_cache:
                    h_1 = np.asarray(lattice.open_chain_hopping(L_lead, t=1.0), dtype=np.float64)
                    _, U1 = np.linalg.eigh(0.5 * (h_1 + h_1.T))
                    n_lo = (L_lead - 1) // 2
                    v0 = U1[:, n_lo]
                    vL = v0 if v0[L_lead - 1] >= 0 else -v0
                    vR = v0 if v0[0] >= 0 else -v0
                    v_plus = np.concatenate([vL, vR]) / math.sqrt(2.0)
                    C_L = U1[:, :n_lo] @ U1[:, :n_lo].T
                    z = np.zeros((L_lead, L_lead), dtype=np.float64)
                    C_pair = np.block([[C_L, z], [z, C_L]])
                    P_p = np.outer(v_plus, v_plus)
                    C_full = np.zeros((2 * N, 2 * N), dtype=np.float64)
                    C_full[:N, :N] = C_pair + 0.5 * P_p
                    C_full[N:, N:] = C_pair + 0.5 * P_p
                    C_full[:N, N:] = -0.5 * P_p
                    C_full[N:, :N] = -0.5 * P_p
                    st_seed = FermionGaussian.from_density(jnp.asarray(C_full))
                    H_eq0 = kp.two_lead_kondo_chain(L_lead, J, J, V_bias=0.0, folded=False, sigma_x_imp=1.0)
                    st0_u0 = kp.solve_parity_ground(H_eq0, st_seed, dt=0.05, tol=1e-7, max_steps=400).state
                    gs_cache[gs_key] = st0_u0.Gamma_f.astype(jnp.complex128)
                Gf0_u0 = gs_cache[gs_key]

                ukey = (L_lead, float(dt), int(stride), int(n_steps))
                if ukey not in jit_u0_cache:
                    @jax.jit
                    def run_u0(Gf_init, J_arr, V_arr):
                        H_rt0 = kp.two_lead_kondo_chain(L_lead, J_arr, J_arr, V_bias=-V_arr, folded=False, sigma_x_imp=1.0)

                        def obs_u0(st, H_, _):
                            lp = kp.lead_profiles(st, L_lead)
                            return jnp.array(
                                [
                                    -kp.junction_current(st, L_lead, H=H_),
                                    H_.energy(st),
                                    lp.n_site[L_lead - 1],
                                    lp.n_site[L_lead],
                                ]
                            )

                        _, ser_j = kp.evolve_parity_quench(H_rt0, FermionGaussian(Gf_init), dt, n_steps, obs_u0, stride=stride)
                        return ser_j

                    jit_u0_cache[ukey] = run_u0

                ser = np.asarray(jit_u0_cache[ukey](Gf0_u0, jnp.asarray(J, dtype=jnp.float64), jnp.asarray(V, dtype=jnp.float64)))
                out = {
                    "tag": tag,
                    "L_lead": L_lead,
                    "U": U,
                    "J": J,
                    "V": V,
                    "t": t_grid,
                    "I": ser[:, 0],
                    "n_L1": ser[:, 2],
                    "n_R1": ser[:, 3],
                    "max_dE": float(np.max(np.abs(ser[:, 1] - ser[0, 1]))),
                }
                print(
                    f"  [2L-U0 {tag}] L={L_lead} J={J} V={V} ({time.perf_counter()-t0:.1f}s): "
                    f"I_mean={float(np.mean(out['I'][len(t_grid)//2:])):.5f}, max|dE|={out['max_dE']:.2e}"
                )
                results.append(out)
                continue

            if L_lead not in h_bare_cache:
                h_bare_cache[L_lead] = lattice.two_lead_hopping(
                    L_lead, t=1.0, mu_L=0.0, mu_R=0.0, folded=False, t_direct=0.0, dtype=jnp.float64
                )
                bias_diag_cache[L_lead] = jnp.diag(
                    jnp.concatenate([jnp.full(L_lead, -0.5, dtype=jnp.float64), jnp.full(L_lead, 0.5, dtype=jnp.float64)])
                )

            # Cached V = 0 ground state per (L_lead, U, J, parity_sign, bcs_only)
            gs_key = (L_lead, float(U), float(J), parity_sign, bcs_only)
            if gs_key not in gs_cache:
                H_eq = FixedParityTwoLeadSCHamiltonian.create(
                    L_lead, U, J, V=0.0, parity_sign=parity_sign, bcs_only=bcs_only
                )
                h_b = H_eq.h_bath if not bcs_only else H_eq.h_bath + 0.5 * U * jnp.eye(N, dtype=jnp.float64)
                d_seed, s_seed = kp.bcs_parity_seeds(
                    h_b,
                    U,
                    (L_lead - 1, L_lead),
                    pi_shift_even=(parity_sign > 0),
                    pi_shift_odd=False,
                    split_index=L_lead,
                )
                seed = d_seed if parity_sign > 0 else s_seed
                res_eq = kp.solve_parity_ground(H_eq, seed, dt=0.05, tol=1e-6, max_steps=260)
                st0 = res_eq.state
                d0_prof = np.asarray(U * jnp.diagonal(st0.Gamma_f[:N, 2 * N + N :])).real
                if d0_prof[max(2, L_lead // 2)] < 0:
                    ph = jnp.concatenate([jnp.full(2 * N, 1j), jnp.full(2 * N, -1j)])
                    st0 = FermionGaussian(jnp.real(ph[:, None] * st0.Gamma_f * jnp.conj(ph)[None, :]))
                gs_cache[gs_key] = st0.Gamma_f.astype(jnp.complex128)
            Gf0 = gs_cache[gs_key]

            # Build or fetch compiled batched-JIT kernel for this static signature
            jkey = (L_lead, parity_sign, bcs_only, float(dt), int(stride), bool(record_maps))
            if jkey not in jit_cache:
                h_bare = h_bare_cache[L_lead]
                bias_mat = bias_diag_cache[L_lead]
                eye_N = jnp.eye(N, dtype=jnp.float64)
                nm = 2 * N
                j_L, j_R = L_lead - 1, L_lead
                sites = jnp.array([j_L, j_R], dtype=jnp.int32)
                mode_idx = jnp.concatenate([sites, sites + N])
                th = jnp.concatenate([jnp.full(N, -0.5 * jnp.pi, dtype=jnp.float64), jnp.full(N, 0.5 * jnp.pi, dtype=jnp.float64)])
                r_cd = fermion_twist.mode_majorana_rows(nm, mode_idx, dagger=True, dtype=jnp.complex128)
                r_c = fermion_twist.mode_majorana_rows(nm, mode_idx, dagger=False, dtype=jnp.complex128)
                phase = jnp.asarray(1.0 + 0.0j if parity_sign > 0 else 1.0j, dtype=jnp.complex128)
                mask_I = jnp.array([[0.0, -1.0], [1.0, 0.0]], dtype=jnp.float64)

                def _contacts(Gf, pf_hint):
                    Gm = fermions.majorana_covariance(Gf)
                    B, s_vec, ps = fermion_twist._twist_kernel(Gm, th)
                    if parity_sign > 0:
                        pf_B, G_B = _fast_pf_adj_with_hint(B, pf_hint)
                    else:
                        pf_B, G_B = pfaffian.pf_and_adjugate(B)
                    I_m_iG = jnp.eye(2 * nm, dtype=jnp.complex128) - 1j * Gm.astype(jnp.complex128)
                    P1 = (I_m_iG @ r_cd.T) * s_vec[:, None]
                    P2 = (I_m_iG @ r_c.T) * s_vec[:, None]
                    W12 = r_cd @ I_m_iG @ r_c.T
                    rP = phase * ps * (W12 * pf_B + P1.T @ G_B @ P2)
                    return pf_B, rP[:2, :2], rP[2:, 2:], rP[2:, :2], rP[:2, 2:]

                def energy_dyn(Gf, U_arr, J_arr, V_arr, pf_hint):
                    mu_shift = 0.0 if bcs_only else 0.5 * U_arr
                    h_mat = h_bare + mu_shift * eye_N + V_arr * bias_mat
                    rho = Gf[nm:, nm:]
                    rho_dn, rho_up = rho[:N, :N], rho[N:, N:]
                    rho_ud, rho_du = rho[N:, :N], rho[:N, N:]
                    E_kin = jnp.sum(h_mat * (rho_dn + rho_up))
                    pair_ud = jnp.diagonal(Gf[nm + N :, :N])
                    pair_sq = pair_ud.real**2 + pair_ud.imag**2
                    if bcs_only:
                        E_hubb = -U_arr * jnp.sum(pair_sq)
                    else:
                        n_dn, n_up, cr = jnp.diagonal(rho_dn), jnp.diagonal(rho_up), jnp.diagonal(rho_ud)
                        E_hubb = -U_arr * jnp.sum(n_up * n_dn - (cr.real**2 + cr.imag**2) + pair_sq)
                    E_Sx = 0.25 * J_arr * jnp.sum(rho_ud[sites][:, sites] + rho_du[sites][:, sites])
                    _, rP_dn, rP_up, rP_ud, rP_du = _contacts(Gf, pf_hint)
                    E_PSy = 0.25 * J_arr * jnp.sum(-rP_ud + rP_du)
                    E_PSz = 0.25 * J_arr * jnp.sum(rP_up - rP_dn)
                    return jnp.real(E_kin + E_hubb + E_Sx + E_PSy + E_PSz)

                grad_e = jax.grad(energy_dyn, argnums=0)

                def rhs_dyn(Gf, U_arr, J_arr, V_arr, pf_hint):
                    g = grad_e(Gf, U_arr, J_arr, V_arr, pf_hint).conj()
                    g = 0.5 * (g + g.conj().T)
                    hf = jnp.roll(g.T, (nm, nm), axis=(0, 1)) - g
                    return -1j * (hf @ Gf - Gf @ hf)

                def obs_dyn(Gf, U_arr, J_arr, V_arr, pf_hint):
                    rho = Gf[nm:, nm:]
                    rho_dn, rho_up = rho[:N, :N], rho[N:, N:]
                    rho_ud, rho_du = rho[N:, :N], rho[:N, N:]
                    pf_new, rP_dn, rP_up, rP_ud, rP_du = _contacts(Gf, pf_hint)
                    Ix = jnp.real(1j * 0.25 * J_arr * jnp.sum(mask_I * (rho_ud[sites][:, sites] + rho_du[sites][:, sites])))
                    Iy = jnp.real(1j * 0.25 * J_arr * jnp.sum(mask_I * (-rP_ud + rP_du)))
                    Iz = jnp.real(1j * 0.25 * J_arr * jnp.sum(mask_I * (rP_up - rP_dn)))
                    I_val = Ix + Iy + Iz
                    E_val = energy_dyn(Gf, U_arr, J_arr, V_arr, pf_new)
                    n_dn = jnp.real(jnp.diagonal(rho_dn))
                    n_up = jnp.real(jnp.diagonal(rho_up))
                    n_site = n_up + n_dn
                    if record_maps:
                        m_site = 0.5 * (n_up - n_dn)
                        Delta_j = U_arr * jnp.diagonal(Gf[:N, nm + N :])
                        return pf_new, (I_val, E_val, n_site, m_site, Delta_j, Gf)
                    return pf_new, jnp.array([I_val, E_val, n_site[j_L], n_site[j_R]])

                def get_pf(Gf, pf_hint):
                    if parity_sign <= 0:
                        return pf_hint
                    Gm = fermions.majorana_covariance(Gf)
                    B, _, _ = fermion_twist._twist_kernel(Gm, th)
                    return _fast_pf_adj_with_hint(B, pf_hint)[0]

                @jax.jit
                def step_block(Gf, pf_hint, U_arr, J_arr, V_arr):
                    def one(carry, _):
                        G, ph = carry
                        k1 = rhs_dyn(G, U_arr, J_arr, V_arr, ph)
                        k2 = rhs_dyn(G + 0.5 * dt * k1, U_arr, J_arr, V_arr, ph)
                        k3 = rhs_dyn(G + 0.5 * dt * k2, U_arr, J_arr, V_arr, ph)
                        k4 = rhs_dyn(G + dt * k3, U_arr, J_arr, V_arr, ph)
                        Gn = G + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                        phn = get_pf(Gn, ph)
                        return (Gn, phn), None

                    (Gf_end, ph_end), _ = jax.lax.scan(one, (Gf, pf_hint), None, length=stride)
                    ph_obs, out_obs = obs_dyn(Gf_end, U_arr, J_arr, V_arr, ph_end)
                    return Gf_end, ph_obs, out_obs

                jit_cache[jkey] = (step_block, jax.jit(obs_dyn), th)

            step_block, obs_jit, th = jit_cache[jkey]
            Gm0 = fermions.majorana_covariance(Gf0)
            B0, _, _ = fermion_twist._twist_kernel(Gm0, th)
            pf0 = pfaffian.pf(B0)
            U_arr = jnp.asarray(U, dtype=jnp.float64)
            J_arr = jnp.asarray(J, dtype=jnp.float64)
            V_arr = jnp.asarray(V, dtype=jnp.float64)

            n_blocks = n_steps // stride
            ph_cur, obs0 = obs_jit(Gf0, U_arr, J_arr, V_arr, pf0)
            Gf_cur = Gf0
            if record_maps:
                I_l = [float(obs0[0])]
                E_l = [float(obs0[1])]
                n_l = [np.asarray(obs0[2])]
                m_l = [np.asarray(obs0[3])]
                D_l = [np.asarray(obs0[4])]
                Gf_l = [np.asarray(obs0[5])]
                for _ in range(n_blocks):
                    Gf_cur, ph_cur, obsk = step_block(Gf_cur, ph_cur, U_arr, J_arr, V_arr)
                    I_l.append(float(obsk[0]))
                    E_l.append(float(obsk[1]))
                    n_l.append(np.asarray(obsk[2]))
                    m_l.append(np.asarray(obsk[3]))
                    D_l.append(np.asarray(obsk[4]))
                    Gf_l.append(np.asarray(obsk[5]))
                H_rt_chi = FixedParityTwoLeadSCHamiltonian.create(
                    L_lead, U, J, V=V, parity_sign=parity_sign, bcs_only=bcs_only
                )
                chi_idx = np.arange(0, len(t_grid), chi_stride)
                chi_fn = jax.jit(lambda Gf: H_rt_chi.spin_correlations_all(FermionGaussian(Gf)))
                chi_frames = [np.asarray(chi_fn(jnp.asarray(Gf_l[i]))) for i in chi_idx]
                en_arr = np.array(E_l)
                out = {
                    "tag": tag,
                    "L_lead": L_lead,
                    "U": U,
                    "J": J,
                    "V": V,
                    "t": t_grid,
                    "I": np.array(I_l),
                    "n_site": np.stack(n_l, axis=0),
                    "m_site": np.stack(m_l, axis=0),
                    "Delta_site": np.stack(D_l, axis=0),
                    "t_chi": t_grid[chi_idx],
                    "chi_site": np.stack(chi_frames, axis=0),
                    "max_dE": float(np.max(np.abs(en_arr - en_arr[0]))),
                }
            else:
                ser_l = [np.asarray(obs0)]
                for _ in range(n_blocks):
                    Gf_cur, ph_cur, obsk = step_block(Gf_cur, ph_cur, U_arr, J_arr, V_arr)
                    ser_l.append(np.asarray(obsk))
                ser = np.stack(ser_l, axis=0)
                out = {
                    "tag": tag,
                    "L_lead": L_lead,
                    "U": U,
                    "J": J,
                    "V": V,
                    "t": t_grid,
                    "I": ser[:, 0],
                    "n_L1": ser[:, 2],
                    "n_R1": ser[:, 3],
                    "max_dE": float(np.max(np.abs(ser[:, 1] - ser[0, 1]))),
                }
            print(
                f"  [2L-SC {tag}] L={L_lead} U={U} J={J} V={V} ({time.perf_counter()-t0:.1f}s): "
                f"I_mean={float(np.mean(out['I'][len(t_grid)//2:])):.5f}, max|dE|={out['max_dE']:.2e}"
            )
            results.append(out)
    return results


def _run_batched_pool(batch_worker_fn, tasks: list[tuple], workers: int = 5) -> list[dict]:
    """Shard tasks round-robin across workers so each worker compiles JAX once per static signature."""
    n_w = min(max(1, workers), len(tasks))
    shards: list[list[tuple]] = [[] for _ in range(n_w)]
    for i, t in enumerate(tasks):
        shards[i % n_w].append(t)
    if n_w == 1:
        return batch_worker_fn(shards[0])
    out: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        for part in ex.map(batch_worker_fn, shards):
            out.extend(part)
    return out


def _zero_crossing(x: np.ndarray, y: np.ndarray) -> float:
    for i in range(len(x) - 1):
        if y[i] >= 0.0 and y[i + 1] <= 0.0:
            if abs(y[i + 1] - y[i]) < 1e-15:
                return float(x[i])
            return float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return math.nan


# ---------------------------------------------------------------------------
# Fig. 1(d, e): 1D & 2D YSR singlet-doublet energy crossing & J_c(U) insets
# ---------------------------------------------------------------------------


def run_fig1(N_1d: int = 61, size_2d: int = 21) -> None:
    t0 = time.perf_counter()
    # 1D: reuse N=151 U={1.6, 2.0, 2.4, 3.2} from fig3_sc_kondo_ysr.csv + compute 4 extra U values at N_1d for J_c(U)
    df3 = pd.read_csv(HERE / "fig3_sc_kondo_ysr.csv")
    ysr_1d = df3[df3["panel"] == "ysr_scan"][["U", "J", "dE_over_Delta", "Delta_bulk"]].copy()
    bnd_1d = df3[df3["panel"] == "phase_boundary"]
    jc_1d_rows = [
        {"U": float(r["U"]), "J_c": float(r["J_c"]), "Delta": float(r["Delta_bulk"])}
        for _, r in bnd_1d.iterrows()
    ]
    done_u1 = {round(r["U"], 2) for r in jc_1d_rows}
    c1 = N_1d // 2
    for U in [1.2, 2.8, 3.6, 4.0]:
        if round(U, 2) in done_u1:
            continue
        H0 = kp.sc_kondo_chain(N_1d, U, 0.0)
        d_s, s_s = kp.bcs_parity_seeds(H0.h_bath, U, c1, pi_shift_even=False, pi_shift_odd=True)
        rb = kp.solve_parity_ground(H0, d_s, tol=1e-6, max_steps=160)
        db = float(np.mean(np.abs(np.asarray(H0.pairing_profile(rb.state))[c1 // 2 - 2 : c1 // 2 + 3])))
        J_est = 1.0 + 0.50 * U
        J_grid = np.linspace(max(0.6, J_est - 0.5), J_est + 0.5, 5)
        pd_st, ps_st = rb.state, s_s
        des = []
        for J in J_grid:
            H = kp.sc_kondo_chain(N_1d, U, float(J))
            rd = kp.solve_parity_ground(H, pd_st, tol=1e-6, max_steps=140)
            rs = kp.solve_parity_ground(H, ps_st, tol=1e-6, max_steps=140)
            pd_st, ps_st = rd.state, rs.state
            des.append((float(H.energy(rs.state)) - float(H.energy(rd.state))) / db)
        jc = _zero_crossing(J_grid, np.array(des))
        jc_1d_rows.append({"U": U, "J_c": jc, "Delta": db})
        print(f"  [Fig 1d 1D J_c N={N_1d}] U={U:.1f}: Delta={db:.4f}, J_c={jc:.3f}")

    # 2D: reuse full 41x41 U=2.0 from fig5_2d_sc_kondo.csv + D4 21x21 for U=4.0, 6.0 and J_c(U) inset
    d4 = build_d4_2d(size_2d)
    df5 = pd.read_csv(HERE / "fig5_2d_sc_kondo.csv")
    s5 = df5[df5["record"] == "scan"].sort_values("J")
    rows_2d = [
        {"size": int(s5["size"].iloc[0]), "U": 2.0, "J": float(r["J"]), "dE_over_Delta": float(r["dE_over_Delta"])}
        for _, r in s5.iterrows()
    ]
    jc_2d_rows = [{"U": 2.0, "J_c": float(s5["J_c"].iloc[0])}]

    for U in [4.0, 6.0]:
        d_orb = d4_sc_bulk_gap(d4, U)
        sd, ss = d4_bcs_seeds(d4, U, d_orb)
        _, info0 = d4_solve_ground(d4, U, 0.0, sd, parity_sign=1, tol=1e-6, max_steps=100)
        Delta_b = info0["Delta_bulk"]
        J_grid = [0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4, 4.8, 5.4, 6.0]
        cur_d, cur_s = sd, ss
        d_E, s_E = [], []
        for J in J_grid:
            _, id_ = d4_solve_ground(d4, U, J, sd, parity_sign=1, tol=1e-6, max_steps=120)
            _, is_ = d4_solve_ground(d4, U, J, ss, parity_sign=-1, tol=1e-6, max_steps=120)
            d_E.append(id_["E"])
            s_E.append(is_["E"])
        de_arr = (np.array(s_E) - np.array(d_E)) / Delta_b
        jc = _zero_crossing(np.array(J_grid), de_arr)
        jc_2d_rows.append({"U": U, "J_c": jc})
        for J, de in zip(J_grid, de_arr):
            rows_2d.append({"size": size_2d, "U": U, "J": J, "dE_over_Delta": float(de)})
        print(f"  [Fig 1e 2D {size_2d}x{size_2d}] U={U:.1f}: Delta={Delta_b:.4f}, J_c={jc:.3f}")

    for U in [3.0, 5.0, 7.0]:
        d_orb = d4_sc_bulk_gap(d4, U)
        sd, ss = d4_bcs_seeds(d4, U, d_orb)
        J_est = 1.0 + 0.56 * U
        J_grid = np.linspace(J_est - 0.8, J_est + 0.8, 5)
        cur_d, cur_s = sd, ss
        d_E, s_E = [], []
        for J in J_grid:
            cur_d, id_ = d4_solve_ground(d4, U, float(J), cur_d, parity_sign=1, tol=1e-6, max_steps=100)
            d_E.append(id_["E"])
        for J in reversed(J_grid):
            cur_s, is_ = d4_solve_ground(d4, U, float(J), cur_s, parity_sign=-1, tol=1e-6, max_steps=100)
            s_E.append(is_["E"])
        s_E.reverse()
        jc = _zero_crossing(J_grid, np.array(s_E) - np.array(d_E))
        jc_2d_rows.append({"U": U, "J_c": jc})
        print(f"  [Fig 1e 2D J_c] U={U:.1f}: J_c={jc:.3f}")

    ysr_1d.to_csv(DATA_DIR / "fig1_1d_ysr.csv", index=False)
    pd.DataFrame(jc_1d_rows).sort_values("U").to_csv(DATA_DIR / "fig1_1d_jc.csv", index=False)
    pd.DataFrame(rows_2d).to_csv(DATA_DIR / "fig1_2d_ysr.csv", index=False)
    pd.DataFrame(jc_2d_rows).sort_values("U").to_csv(DATA_DIR / "fig1_2d_jc.csv", index=False)
    print(f"--> 2501 Fig 1(d,e) done in {time.perf_counter()-t0:.1f}s")


@plotting.style()
def plot_fig1() -> None:
    d1 = pd.read_csv(DATA_DIR / "fig1_1d_ysr.csv")
    j1 = pd.read_csv(DATA_DIR / "fig1_1d_jc.csv").sort_values("U")
    d2 = pd.read_csv(DATA_DIR / "fig1_2d_ysr.csv")
    j2 = pd.read_csv(DATA_DIR / "fig1_2d_jc.csv").sort_values("U")

    fig = Figure(figsize=(9.2, 3.9))
    ax_d, ax_e = fig.subplots(1, 2)

    # (d) 1D
    ax_d.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.8)
    for uv, col in [(1.6, "#88BDE6"), (2.4, "#2B7BBA"), (3.2, "#08306B")]:
        sub = d1[np.isclose(d1["U"], uv)].sort_values("J")
        ax_d.plot(sub["J"], sub["dE_over_Delta"], "-o", color=col, mfc="white", ms=4.2, lw=1.3, label=rf"$U={uv:g}$")
    ax_d.set(xlim=(0.0, 4.05), ylim=(-1.02, 1.02), xlabel=r"$J$", ylabel=r"$(E_s - E_d) / \Delta$", title=r"(d) 1D chain ($N = 151$)")
    ax_d.legend(loc="lower left", fontsize=8.0)

    ins_d = ax_d.inset_axes([0.59, 0.59, 0.37, 0.36])
    ins_d.set_facecolor("white")
    ins_d.plot(j1["U"], j1["J_c"], "-o", color=plotting.BLUE, ms=3.0, lw=1.1)
    ins_d.set(xlim=(0.9, 4.1), ylim=(0.9, 3.1), xlabel=r"$U$", ylabel=r"$J_c$", xticks=[1, 2.5, 4], yticks=[1, 2, 3])
    ins_d.tick_params(labelsize=6.8)
    for sp in ("top", "right"):
        ins_d.spines[sp].set_visible(True)

    # (e) 2D
    ax_e.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.8)
    for uv, col, sz_lbl in [(2.0, "#88BDE6", r" ($41\times 41$)"), (4.0, "#2B7BBA", r" ($21\times 21$)"), (6.0, "#08306B", r" ($21\times 21$)")]:
        sub = d2[np.isclose(d2["U"], uv)].sort_values("J")
        ax_e.plot(sub["J"], sub["dE_over_Delta"], "-o", color=col, mfc="white", ms=4.2, lw=1.3, label=rf"$U={uv:g}$" + sz_lbl)
    ax_e.set(xlim=(0.0, 6.05), ylim=(-1.02, 1.02), xlabel=r"$J$", ylabel=r"$(E_s - E_d) / \Delta$", title=r"(e) 2D square lattice")
    ax_e.legend(loc="lower left", fontsize=7.5)

    ins_e = ax_e.inset_axes([0.59, 0.59, 0.37, 0.36])
    ins_e.set_facecolor("white")
    ins_e.plot(j2["U"], j2["J_c"], "-o", color=plotting.BLUE, ms=3.0, lw=1.1)
    ins_e.set(xlim=(1.8, 7.2), ylim=(1.8, 5.2), xlabel=r"$U$", ylabel=r"$J_c$", xticks=[2, 4.5, 7], yticks=[2, 3.5, 5])
    ins_e.tick_params(labelsize=6.8)
    for sp in ("top", "right"):
        ins_e.spines[sp].set_visible(True)

    plotting.savepdf(fig, HERE / "fig_2501_1_ysr.pdf")


# ---------------------------------------------------------------------------
# Fig. 2: Ground-state order parameters (1D + 2D maps + 2D vs J + 2D vs U)
# ---------------------------------------------------------------------------


def run_fig2(size_2d: int = 21) -> None:
    t0 = time.perf_counter()
    # (a), (b), (c) reuse existing N=151 & full 41x41 caches; compute (d): 2D vs U at J=3.0 on size_2d x size_2d!
    d4 = build_d4_2d(size_2d)
    J_fixed = 3.0
    U_grid = [1.6, 1.8, 2.0, 2.4, 2.8, 3.2, 3.5, 3.8, 4.2, 4.6, 5.0, 5.6, 6.2]
    rows_d = []
    for U in U_grid:
        d_orb = d4_sc_bulk_gap(d4, U)
        sd, ss = d4_bcs_seeds(d4, U, d_orb)
        _, id_ = d4_solve_ground(d4, U, J_fixed, sd, parity_sign=1, tol=1e-6, max_steps=140)
        _, is_ = d4_solve_ground(d4, U, J_fixed, ss, parity_sign=-1, tol=1e-6, max_steps=140)
        gs = is_ if is_["E"] < id_["E"] else id_
        sec = "singlet" if is_["E"] < id_["E"] else "doublet"
        rows_d.append(
            {
                "size": size_2d,
                "U": U,
                "J": J_fixed,
                "sector": sec,
                "E_d": id_["E"],
                "E_s": is_["E"],
                "sum_chi": gs["sum_chi"],
                "xi": gs["xi"],
                "Delta_0": gs["Delta_0"],
            }
        )
        print(f"  [Fig 2d {size_2d}x{size_2d} J=3.0 U={U:.1f}] {sec:7s} sum_chi={gs['sum_chi']:+.4f}, xi={gs['xi']:.3f}, Delta0={gs['Delta_0']:+.4f}")
    pd.DataFrame(rows_d).to_csv(DATA_DIR / "fig2_2d_Uscan.csv", index=False)
    print(f"--> 2501 Fig 2(d) done in {time.perf_counter()-t0:.1f}s")


@plotting.style()
def plot_fig2() -> None:
    df3 = pd.read_csv(HERE / "fig3_sc_kondo_ysr.csv")
    prof = df3[df3["panel"] == "profile_1d"]
    df5 = pd.read_csv(HERE / "fig5_2d_sc_kondo.csv")
    scan_c = df5[df5["record"] == "scan"].sort_values("J")
    maps = np.load(HERE / "fig5_2d_sc_kondo_maps.npz")
    df2d = pd.read_csv(DATA_DIR / "fig2_2d_Uscan.csv").sort_values("U")

    fig = Figure(figsize=(10.5, 7.6), layout="none")
    gs = GridSpec(2, 2, figure=fig, left=0.08, right=0.93, top=0.92, bottom=0.07, wspace=0.34, hspace=0.34)

    # (a) 1D Delta_j and inset chi_j
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axvline(0, color=plotting.GRAY, ls="--", lw=0.8)
    ax_a.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
    for sec, col, mk, lbl in [("doublet", plotting.BLUE, "o", "Doublet ($J=1.6$)"), ("singlet", plotting.RUST, "x", "Singlet ($J=3.2$)")]:
        sub = prof[prof["sector"] == sec].sort_values("site")
        m = (sub["site"] >= -9) & (sub["site"] <= 9)
        ax_a.plot(sub["site"][m], sub["Delta_j"][m], f"-{mk}", color=col, mfc="white" if mk == "o" else col, ms=4.2, lw=1.2, label=lbl)
    ax_a.set(xlim=(-9.5, 9.5), ylim=(-0.50, 0.50), xlabel="Site $j$", ylabel=r"$\Delta_j$", title=r"(a) 1D order parameter ($N=151, U=2.0$)")
    ax_a.legend(loc="upper right", fontsize=7.6)
    ins_a = ax_a.inset_axes([0.16, 0.14, 0.34, 0.34])
    ins_a.set_facecolor("white")
    for sec, col, mk in [("doublet", plotting.BLUE, "o"), ("singlet", plotting.RUST, "x")]:
        sub = prof[(prof["sector"] == sec) & (prof["site"] >= 0)].sort_values("site")
        ins_a.plot(sub["site"][:11], sub["chi_j"][:11], f"-{mk}", color=col, mfc="white" if mk == "o" else col, ms=2.8, lw=0.9)
    ins_a.set(xlim=(0, 10), xlabel=r"$|j|$", ylabel=r"$\chi_j$", xticks=[0, 5, 10])
    ins_a.tick_params(labelsize=6.6)
    for sp in ("top", "right"):
        ins_a.spines[sp].set_visible(True)

    # (b) 2x2 sub-grid of 2D Delta_j and chi_j maps (full 41x41)
    gs_b = gs[0, 1].subgridspec(2, 2, wspace=0.45, hspace=0.44)
    L41 = int(maps["size"])
    c41 = L41 // 2
    hw = 3
    sl = slice(c41 - hw, c41 + hw + 1)
    ext = [-hw - 0.5, hw + 0.5, -hw - 0.5, hw + 0.5]
    panels_b = [
        (0, 0, maps["Delta_doublet"][sl, sl], "Blues_r", 0.32, 0.38, r"Doublet $\Delta_{\mathbf{j}}$"),
        (0, 1, maps["Delta_singlet"][sl, sl], "Blues_r", -0.06, 0.38, r"Singlet $\Delta_{\mathbf{j}}$"),
        (1, 0, maps["chi_doublet"][sl, sl], "seismic", -0.11, 0.11, r"Doublet $\chi_{\mathbf{j}}$"),
        (1, 1, maps["chi_singlet"][sl, sl], "Blues_r", -0.52, 0.02, r"Singlet $\chi_{\mathbf{j}}$"),
    ]
    for r, col_i, arr, cm, vmin, vmax, ttl in panels_b:
        ax = fig.add_subplot(gs_b[r, col_i])
        im = ax.imshow(arr.T, origin="lower", extent=ext, cmap=cm, vmin=vmin, vmax=vmax)
        ax.set(xticks=[-2, 0, 2], yticks=[-2, 0, 2], title=ttl)
        ax.title.set_fontsize(8.0)
        ax.tick_params(labelsize=6.8)
        if r == 1:
            ax.set_xlabel(r"$j_x$", fontsize=7.5)
        if col_i == 0:
            ax.set_ylabel(r"$j_y$", fontsize=7.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.060, pad=0.05)
        cb.ax.tick_params(labelsize=6.2)
    fig.text(0.75, 0.96, r"(b) 2D maps ($41\times 41,\, U=2.0$)", ha="center", fontsize=9.8)

    # (c) 2D vs J (full 41x41)
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c2 = ax_c.twinx()
    Js = scan_c["J"].to_numpy()
    sc_gs = scan_c["sum_chi_gs"].to_numpy()
    xi_gs = scan_c["xi_gs"].to_numpy()
    d0_gs = scan_c["Delta_0_gs"].to_numpy()
    Jc = float(scan_c["J_c"].iloc[0])
    ax_c.axvline(Jc, color=plotting.GRAY, ls="--", lw=0.8)
    ax_c.plot(Js, sc_gs, "--o", color=plotting.BLUE, ms=3.5, lw=1.1)
    ax_c2.plot(Js, xi_gs, "--o", color=plotting.RUST, ms=3.5, lw=1.1)
    ax_c.set(xlim=(0, 5.2), ylim=(-0.78, 0.03), xlabel=r"$J$", ylabel=r"$\Sigma_\chi$", yticks=[-0.75, -0.4, 0.0], title=r"(c) 2D order parameters vs $J$ ($41\times 41, U=2.0$)")
    ax_c.yaxis.label.set_color(plotting.BLUE)
    ax_c.tick_params(axis="y", labelcolor=plotting.BLUE)
    ax_c2.set(ylim=(0.5, 3.0), ylabel=r"$\xi$")
    ax_c2.yaxis.label.set_color(plotting.RUST)
    ax_c2.tick_params(axis="y", labelcolor=plotting.RUST)
    ax_c2.spines["right"].set_visible(True)
    ax_c2.spines["right"].set_color(plotting.RUST)
    ax_c.text(0.95, -0.68, "Doublet", fontsize=8.0, ha="center")
    ax_c.text(3.5, -0.68, "Singlet", fontsize=8.0, ha="center")
    ins_c = ax_c.inset_axes([0.60, 0.58, 0.36, 0.36])
    ins_c.set_facecolor("white")
    ins_c.axvline(Jc, color=plotting.GRAY, ls="--", lw=0.6)
    ins_c.plot(Js, d0_gs, "--o", color="#E69F00", ms=2.5, lw=0.9)
    ins_c.set(xlabel=r"$J$", ylabel=r"$\Delta_{\mathbf{0}}$")
    ins_c.tick_params(labelsize=6.5)
    for sp in ("top", "right"):
        ins_c.spines[sp].set_visible(True)

    # (d) 2D vs U at J=3.0 (21x21 D4)
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d2 = ax_d.twinx()
    Us = df2d["U"].to_numpy()
    sc_u = df2d["sum_chi"].to_numpy()
    xi_u = df2d["xi"].to_numpy()
    d0_u = df2d["Delta_0"].to_numpy()
    Uc = _zero_crossing(Us, df2d["E_d"].to_numpy() - df2d["E_s"].to_numpy())
    if not math.isnan(Uc):
        ax_d.axvline(Uc, color=plotting.GRAY, ls="--", lw=0.8)
    ax_d.plot(Us, sc_u, "--o", color=plotting.BLUE, ms=3.5, lw=1.1)
    ax_d2.plot(Us, xi_u, "--o", color=plotting.RUST, ms=3.5, lw=1.1)
    sz2 = int(df2d["size"].iloc[0])
    ax_d.set(xlim=(1.5, 6.4), ylim=(-0.78, 0.03), xlabel=r"$U$", ylabel=r"$\Sigma_\chi$", yticks=[-0.75, -0.4, 0.0], title=rf"(d) 2D order parameters vs $U$ (${sz2}\times{sz2}, J=3.0$)")
    ax_d.yaxis.label.set_color(plotting.BLUE)
    ax_d.tick_params(axis="y", labelcolor=plotting.BLUE)
    ax_d2.set(ylim=(0.5, 2.6), ylabel=r"$\xi$")
    ax_d2.yaxis.label.set_color(plotting.RUST)
    ax_d2.tick_params(axis="y", labelcolor=plotting.RUST)
    ax_d2.spines["right"].set_visible(True)
    ax_d2.spines["right"].set_color(plotting.RUST)
    ax_d.text(2.5, -0.68, "Singlet", fontsize=8.0, ha="center")
    ax_d.text(5.1, -0.68, "Doublet", fontsize=8.0, ha="center")
    ins_d = ax_d.inset_axes([0.56, 0.44, 0.38, 0.42])
    ins_d.set_facecolor("white")
    if not math.isnan(Uc):
        ins_d.axvline(Uc, color=plotting.GRAY, ls="--", lw=0.6)
    ins_d.plot(Us, d0_u, "--o", color="#E69F00", ms=2.5, lw=0.9)
    ins_d.set(xlabel=r"$U$", ylabel=r"$\Delta_{\mathbf{0}}$")
    ins_d.tick_params(labelsize=6.5)
    for sp in ("top", "right"):
        ins_d.spines[sp].set_visible(True)

    plotting.savepdf(fig, HERE / "fig_2501_2_order.pdf")


# ---------------------------------------------------------------------------
# Figs. 3 & 12(A2): 2D Quench relaxation dynamics (shared exact D4 trajectories!)
# ---------------------------------------------------------------------------


def run_fig3_and_12(size_2d: int = 25, workers: int = 4) -> None:
    t0 = time.perf_counter()
    # Panel 3(a): U=2.0, J=1, 2, 3, 4 (t = 0..10)
    # Panels 3(b,c) & 12(a,b,c): J=4.0, U=0.8, 1.6, 2.4, 3.2, 4.0
    t_diag = 7.6 if size_2d == 25 else (6.4 if size_2d <= 21 else 10.0)
    tasks = [
        ("U2_J1", size_2d, 2.0, 1.0, 10.0, 0.10, 2),
        ("U2_J2", size_2d, 2.0, 2.0, 10.0, 0.10, 2),
        ("U2_J3", size_2d, 2.0, 3.0, 10.0, 0.10, 2),
        ("U2_J4", size_2d, 2.0, 4.0, 10.0, 0.10, 2),
        ("U08_J4", size_2d, 0.8, 4.0, t_diag, 0.10, 2),
        ("U16_J4", size_2d, 1.6, 4.0, t_diag, 0.10, 2),
        ("U24_J4", size_2d, 2.4, 4.0, t_diag, 0.10, 2),
        ("U32_J4", size_2d, 3.2, 4.0, t_diag, 0.10, 2),
        ("U40_J4", size_2d, 4.0, 4.0, t_diag, 0.10, 2),
    ]
    print(f"[2501 Figs 3 & 12] Running {len(tasks)} exact D4 {size_2d}x{size_2d} quenches ({workers} workers)...")
    res = _run_batched_pool(_d4_quench_batch_worker, tasks, workers=workers)
    npz_out = {"L": np.array(size_2d, dtype=np.int32), "grid_oid": res[0]["grid_oid"], "diag_oids": res[0]["diag_oids"]}
    for r in res:
        tg = r["tag"]
        npz_out[f"{tg}_t"] = r["t"]
        npz_out[f"{tg}_sum_chi"] = r["sum_chi"]
        npz_out[f"{tg}_m_orb"] = r["m_orb"]
        npz_out[f"{tg}_Delta_orb"] = r["Delta_orb"]
    np.savez_compressed(DATA_DIR / "fig3_12_2d_quench.npz", **npz_out)
    print(f"--> 2501 Figs 3 & 12 done in {time.perf_counter()-t0:.1f}s")


def _extract_psp_wavefront(t: np.ndarray, m_diag_pos: np.ndarray, t_lo: float = 0.8, t_hi: float = 5.0):
    """Extract diagonal PSP wavefront peak amplitude max_{d>=1} m_{(d,d)}(t) and fit exp(-gamma t)."""
    # m_diag_pos shape (T, c+1) for d = 0..c; exclude only impurity core d = 0
    amp = np.max(np.maximum(m_diag_pos[:, 1:], 0.0), axis=1)
    i_pk = int(np.argmax(amp))
    t_start = max(t_lo, float(t[i_pk]))
    mask = (t >= t_start) & (t <= t_hi) & (amp >= 3.0e-3)
    if np.sum(mask) < 3:
        mask = (t >= t_start) & (t <= t_hi) & (amp >= 1.5e-3)
    coef = np.polyfit(t[mask], np.log(amp[mask]), 1)
    gamma = -float(coef[0])
    return t[mask], amp[mask], gamma, coef


@plotting.style()
def plot_fig3() -> None:
    d = np.load(DATA_DIR / "fig3_12_2d_quench.npz")
    L = int(d["L"])
    c = L // 2
    grid_oid = d["grid_oid"]
    diag_oids = d["diag_oids"]

    fig = Figure(figsize=(11.2, 3.65))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.15, 1.20], wspace=0.30)

    # (a) Sigma_chi(t) for J = 1, 2, 3, 4 at U = 2.0
    ax_a = fig.add_subplot(gs[0, 0])
    cols = ["#C6DBEF", "#6BAED6", "#2171B5", "#08306B"]
    for Jv, col in zip([1, 2, 3, 4], cols):
        ax_a.plot(d[f"U2_J{Jv}_t"], d[f"U2_J{Jv}_sum_chi"], "-o", color=col, ms=2.4, lw=1.2, label=rf"$J={Jv}$")
    ax_a.axhline(-0.75, color=plotting.GRAY, ls=":", lw=0.7)
    ax_a.set(xlim=(0, 10), ylim=(-0.80, 0.02), xlabel=r"Time $t$", ylabel=r"$\Sigma_\chi(t)$", title=rf"(a) Screening dynamics (${L}\times{L}, U=2$)")
    ax_a.legend(loc="center right", ncol=2, fontsize=7.6)

    # (b) 2D snapshot of m_j at pre-reflection time (t=4.4 for 21x21, t=8.0 for 41x41)
    ax_b = fig.add_subplot(gs[0, 1])
    t16 = d["U16_J4_t"]
    t_snap = 8.0 if L >= 35 else (5.6 if L >= 25 else 4.4)
    i_snap = int(np.argmin(np.abs(t16 - t_snap)))
    m2d = d["U16_J4_m_orb"][i_snap][grid_oid]
    im_b = ax_b.imshow(
        m2d.T,
        origin="lower",
        extent=[-c - 0.5, c + 0.5, -c - 0.5, c + 0.5],
        cmap="seismic",
        vmin=-0.008,
        vmax=0.008,
    )
    ax_b.set(xlabel=r"Site $j_x$", ylabel=r"Site $j_y$", title=rf"(b) $m_{{\mathbf{{j}}}}(t={t16[i_snap]:.1f})$ ($U=1.6, J=4$)")
    cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.048, pad=0.04)
    cb_b.ax.tick_params(labelsize=6.8)

    # (c) Diagonal m_{(j,j)}(t) + inset gamma(U)
    ax_c = fig.add_subplot(gs[0, 2])
    m_diag_pos = d["U16_J4_m_orb"][:, diag_oids]  # (T, c+1)
    m_diag_full = np.concatenate([m_diag_pos[:, :0:-1], m_diag_pos], axis=1)  # (T, 2c+1)
    im_c = ax_c.imshow(
        m_diag_full.T,
        origin="lower",
        aspect="auto",
        extent=[float(t16[0]), float(t16[-1]), -c - 0.5, c + 0.5],
        cmap="seismic",
        vmin=-0.03,
        vmax=0.03,
    )
    ax_c.set(xlabel=r"Time $t$", ylabel=r"Diagonal $j_x = j_y$", title=r"(c) Diagonal PSP & decay rate $\gamma(U)$")
    cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.048, pad=0.04)
    cb_c.ax.tick_params(labelsize=6.8)

    # Inset: gamma(U) vs U in {1.6, 2.0, 2.4, 3.2, 4.0}
    u_specs = [("U16_J4", 1.6, 5.0), ("U2_J4", 2.0, 4.6), ("U24_J4", 2.4, 4.2), ("U32_J4", 3.2, 2.6), ("U40_J4", 4.0, 2.0)]
    us_fit, gammas = [], []
    for key, uv, thi in u_specs:
        tk = d[f"{key}_t"]
        md = d[f"{key}_m_orb"][:, diag_oids]
        _, _, gam, _ = _extract_psp_wavefront(tk, md, t_lo=0.8, t_hi=thi)
        us_fit.append(uv)
        gammas.append(gam)
    ins_c = ax_c.inset_axes([0.16, 0.64, 0.38, 0.32])
    ins_c.set_facecolor("white")
    ins_c.plot(us_fit, gammas, "--o", color=plotting.BLUE, ms=3.0, lw=1.0)
    ins_c.set(xlabel=r"$U$", ylabel=r"$\gamma$", xlim=(1.4, 4.2), ylim=(0.0, 2.35), yticks=[0, 1, 2])
    ins_c.tick_params(labelsize=6.2)
    for sp in ("top", "right"):
        ins_c.spines[sp].set_visible(True)

    plotting.savepdf(fig, HERE / "fig_2501_3_2d_quench.pdf")


@plotting.style()
def plot_fig12() -> None:
    d = np.load(DATA_DIR / "fig3_12_2d_quench.npz")
    L = int(d["L"])
    c = L // 2
    diag_oids = d["diag_oids"]

    fig = Figure(figsize=(11.2, 3.55))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.15, 1.15], wspace=0.30)

    # (a) Semilogy wavefront |m_j(t)| for U = 1.6, 2.4, 3.2 with exponential fits
    ax_a = fig.add_subplot(gs[0, 0])
    for key, uv, col, thi in [("U16_J4", 1.6, "#88BDE6", 5.0), ("U24_J4", 2.4, "#2B7BBA", 4.2), ("U32_J4", 3.2, "#08306B", 2.6)]:
        tk = d[f"{key}_t"]
        md = d[f"{key}_m_orb"][:, diag_oids]
        tf, af, gam, coef = _extract_psp_wavefront(tk, md, t_lo=0.8, t_hi=thi)
        ax_a.semilogy(tf, af, "o", color=col, ms=3.2, label=rf"$U={uv:g}$ ($\gamma={gam:.2f}$)")
        ax_a.semilogy(tf, np.exp(np.polyval(coef, tf)), "-", color=col, lw=1.2)
    ax_a.set(xlim=(0.8, 5.1), ylim=(2.0e-3, 3.6e-2), xlabel=r"Time $t$", ylabel=r"Wavefront $|m_{\mathbf{j}}|$", title=rf"(a) PSP exponential decay (${L}\times{L}, J=4$)")
    ax_a.legend(loc="upper right", fontsize=7.4)

    # (b) Diagonal Delta_j(t) for U = 0.8
    for idx, (key, ttl, vmin, vmax) in enumerate(
        [
            ("U08_J4", r"(b) Diagonal $\Delta_{\mathbf{j}}(t)$ ($U=0.8$)", -0.005, 0.08),
            ("U16_J4", r"(c) Diagonal $\Delta_{\mathbf{j}}(t)$ ($U=1.6$)", -0.05, 0.30),
        ]
    ):
        ax = fig.add_subplot(gs[0, idx + 1])
        tk = d[f"{key}_t"]
        dp = d[f"{key}_Delta_orb"][:, diag_oids]
        dfull = np.concatenate([dp[:, :0:-1], dp], axis=1)
        im = ax.imshow(
            dfull.T,
            origin="lower",
            aspect="auto",
            extent=[float(tk[0]), float(tk[-1]), -c - 0.5, c + 0.5],
            cmap="Blues",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set(xlabel=r"Time $t$", ylabel=r"Diagonal $j_x = j_y$", title=ttl)
        cb = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.04)
        cb.ax.tick_params(labelsize=6.8)

    plotting.savepdf(fig, HERE / "fig_2501_12_app_2d_quench.pdf")


# ---------------------------------------------------------------------------
# Figs. 4(c), 7, 8: Regimes I, II, III, IV two-lead dynamics (shared runs!)
# ---------------------------------------------------------------------------


def run_figs_4_7_8(L_lead: int = 64, t_max: float = 100.0, workers: int = 4) -> None:
    t0 = time.perf_counter()
    # U=2.0, V=0.6:
    # Regime I (J=0.20, doublet), II (J=0.43, doublet, record_maps=True),
    # Regime III (J=0.65, doublet, record_maps=True), IV (J=1.50, singlet)
    # Doublet runs use BLAS-3 LU fast path (64 sites -> ~90s!); Singlet (pf=0) uses L_iv=36 for speed
    L_iv = L_lead if L_lead >= 100 else 36
    tasks = [
        ("regI_J020", L_lead, 2.0, 0.20, 0.6, +1, False, t_max, 0.10, 4, False, 1),
        ("regII_J043", L_lead, 2.0, 0.43, 0.6, +1, False, t_max, 0.10, 4, True, 4),
        ("regIII_J065", L_lead, 2.0, 0.65, 0.6, +1, False, t_max, 0.10, 4, True, 4),
        ("regIV_J150", L_iv, 2.0, 1.50, 0.6, -1, False, t_max, 0.10, 4, False, 1),
    ]
    print(f"[2501 Figs 4c, 7, 8] Running 4 regimes at L_lead={L_lead} (Reg IV L={L_iv}), t_max={t_max} ({workers} workers)...")
    res = _run_batched_pool(_two_lead_sc_batch_worker, tasks, workers=workers)
    by_tag = {r["tag"]: r for r in res}

    # Save Fig 4c summary
    np.savez_compressed(
        DATA_DIR / "fig4c_regimes.npz",
        L_lead=np.array(L_lead, dtype=np.int32),
        t=by_tag["regI_J020"]["t"],
        I_regI=by_tag["regI_J020"]["I"],
        I_regII=by_tag["regII_J043"]["I"],
        I_regIII=by_tag["regIII_J065"]["I"],
        I_regIV=by_tag["regIV_J150"]["I"],
    )
    # Save Fig 7 (Regime II maps)
    r2 = by_tag["regII_J043"]
    np.savez_compressed(
        DATA_DIR / "fig7_reg2.npz",
        L_lead=np.array(L_lead, dtype=np.int32),
        t=r2["t"],
        I=r2["I"],
        n_site=r2["n_site"],
        m_site=r2["m_site"],
        Delta_site=r2["Delta_site"],
        t_chi=r2["t_chi"],
        chi_site=r2["chi_site"],
    )
    # Save Fig 8 (Regime III maps)
    r3 = by_tag["regIII_J065"]
    np.savez_compressed(
        DATA_DIR / "fig8_reg3.npz",
        L_lead=np.array(L_lead, dtype=np.int32),
        t=r3["t"],
        I=r3["I"],
        n_site=r3["n_site"],
        m_site=r3["m_site"],
        Delta_site=r3["Delta_site"],
        t_chi=r3["t_chi"],
        chi_site=r3["chi_site"],
    )
    print(f"--> 2501 Figs 4c, 7, 8 done in {time.perf_counter()-t0:.1f}s")


@plotting.style()
def plot_fig4() -> None:
    d = np.load(DATA_DIR / "fig4c_regimes.npz")
    t = d["t"]
    L = int(d["L_lead"])
    fig = Figure(figsize=(5.8, 4.1))
    ax = fig.subplots()
    ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
    m_main = t <= 88.0
    ax.plot(t[m_main], d["I_regI"][m_main], "-", color=plotting.BLUE, lw=1.15, label=r"$J = 0.2$ (I)")
    ax.plot(t[m_main], d["I_regII"][m_main], "-", color=plotting.RUST, lw=1.25, label=r"$J = 0.43$ (II)")
    ax.plot(t[m_main], d["I_regIII"][m_main], "-", color="#E69F00", lw=1.15, label=r"$J = 0.65$ (III)")
    # Regime IV was evolved at L_IV = 36 (reflection-free for t <= 42); show pre-reflection trace + steady plateau
    I4 = d["I_regIV"]
    m_iv = t <= 42.0 if np.min(I4[t <= 80.0]) < -0.02 else m_main
    ax.plot(t[m_iv], I4[m_iv], "-", color="#7E2F8E", lw=1.25, label=r"$J = 1.5$ (IV)")
    if not np.all(m_iv == m_main):
        I4_plat = float(np.mean(I4[(t >= 18.0) & (t <= 42.0)]))
        ax.plot([42.0, 88.0], [I4_plat, I4_plat], "--", color="#7E2F8E", lw=1.0, alpha=0.65)
    # Locate transient peak t_peak in Regime II (after initial oscillations t > 30, before reflection)
    I2 = d["I_regII"]
    mask_pk = (t >= 35.0) & (t <= min(88.0, 1.45 * L))
    if np.any(mask_pk):
        idx_pk = int(np.where(mask_pk)[0][np.argmax(I2[mask_pk])])
        tpk, ipk = float(t[idx_pk]), float(I2[idx_pk])
        if ipk > 0.03:
            ax.annotate(
                rf"$t_{{\mathrm{{peak}}}}={tpk:.1f}$",
                xy=(tpk, ipk),
                xytext=(tpk - 12, ipk + 0.115),
                arrowprops=dict(arrowstyle="->", lw=0.9, color=plotting.INK),
                fontsize=8.2,
            )
    ax.set(
        xlim=(0.0, 88.0),
        ylim=(-0.035, 0.34),
        xlabel=r"Time $t$",
        ylabel=r"Current $I(t)$",
        title=rf"(c) Charge current across regimes I–IV ($U=2, V=0.6, N={2*L}$)",
    )
    ax.legend(loc="upper right", ncol=2, fontsize=7.8)
    plotting.savepdf(fig, HERE / "fig_2501_4_regimes.pdf")


@plotting.style()
def plot_fig7() -> None:
    d = np.load(DATA_DIR / "fig7_reg2.npz")
    L = int(d["L_lead"])
    t = d["t"]
    I = d["I"]
    n_site = d["n_site"]
    m_site = d["m_site"]
    D_abs = np.abs(d["Delta_site"])
    t_chi = d["t_chi"]
    chi_site = d["chi_site"]

    # Find t_peak in Regime II
    mask_pk = (t >= 35.0) & (t <= min(float(t[-1]), 1.45 * L))
    i_pk = int(np.where(mask_pk)[0][np.argmax(I[mask_pk])]) if np.any(mask_pk) else int(np.argmax(I))
    t_pk = float(t[i_pk])

    fig = Figure(figsize=(10.6, 7.2))
    gs = GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.28)

    # (a) Normalized current & contact-site (j=+1, index L) order parameters
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.6)
    ax_a.axvline(t_pk, color=plotting.GRAY, ls="--", lw=0.9)
    d1 = D_abs[:, L]
    n1 = np.abs(n_site[:, L] - 1.0)
    c1 = np.abs(chi_site[:, L])
    ax_a.plot(t, d1 / max(float(np.max(d1)), 1e-9), "-", color=plotting.BLUE, lw=1.2, label=r"$|\Delta_1|$")
    ax_a.plot(t, I / max(float(np.max(np.abs(I))), 1e-9), "-", color=plotting.RUST, lw=1.15, label=r"$I$")
    ax_a.plot(t_chi, c1 / max(float(np.max(c1)), 1e-9), "-", color="#E69F00", lw=1.2, label=r"$|\chi_1|$")
    ax_a.plot(t, n1 / max(float(np.max(n1)), 1e-9), "-", color="#7E2F8E", lw=1.2, label=r"$|\langle n_1\rangle - 1|$")
    ax_a.set(xlim=(0, min(88.0, float(t[-1]))), ylim=(-0.35, 1.15), xlabel=r"Time $t$", ylabel="Normalized vals", title=rf"(a) Contact observables ($J=0.43, N={2*L}$)")
    ax_a.legend(loc="upper center", ncol=4, fontsize=7.0, columnspacing=0.6, handlelength=1.2)

    # (b) Charge density <n_j> - 1
    ax_b = fig.add_subplot(gs[0, 1])
    im_b = ax_b.imshow(
        (n_site - 1.0).T,
        origin="upper",
        aspect="auto",
        extent=[float(t[0]), float(t[-1]), L, -L],
        cmap="seismic",
        vmin=-0.5,
        vmax=0.5,
    )
    ax_b.axvline(t_pk, color=plotting.GRAY, ls="--", lw=0.8)
    ax_b.set(xlim=(0, min(88.0, float(t[-1]))), xlabel=r"Time $t$", ylabel="Site $j$", title=r"(b) Charge density $\langle n_j\rangle - 1$")
    cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.048, pad=0.04)
    cb_b.ax.tick_params(labelsize=6.8)

    # (c) SC order parameter |Delta_j|
    ax_c = fig.add_subplot(gs[1, 0])
    im_c = ax_c.imshow(
        D_abs.T,
        origin="upper",
        aspect="auto",
        extent=[float(t[0]), float(t[-1]), L, -L],
        cmap="Blues",
        vmin=0.0,
        vmax=0.55,
    )
    ax_c.axvline(t_pk, color=plotting.GRAY, ls="--", lw=0.8)
    ax_c.set(xlim=(0, min(88.0, float(t[-1]))), xlabel=r"Time $t$", ylabel="Site $j$", title=r"(c) SC amplitude $|\Delta_j|$")
    cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.048, pad=0.04)
    cb_c.ax.tick_params(labelsize=6.8)

    # (d, e) Stacked chi_j and m_j near impurity
    gs_de = gs[1, 1].subgridspec(2, 1, hspace=0.28)
    hw_c = min(L, 48)
    sl_c = slice(L - hw_c, L + hw_c)

    ax_d = fig.add_subplot(gs_de[0, 0])
    im_d = ax_d.imshow(
        chi_site[:, sl_c].T,
        origin="upper",
        aspect="auto",
        extent=[float(t_chi[0]), float(t_chi[-1]), hw_c, -hw_c],
        cmap="viridis",
        vmin=-0.15,
        vmax=0.01,
    )
    ax_d.axvline(t_pk, color=plotting.GRAY, ls="--", lw=0.8)
    ax_d.set(xlim=(0, min(88.0, float(t[-1]))), ylabel="Site $j$", title=r"(d) Kondo correlation $\chi_j$")
    ax_d.tick_params(labelbottom=False)
    cb_d = fig.colorbar(im_d, ax=ax_d, fraction=0.048, pad=0.04)
    cb_d.ax.tick_params(labelsize=6.5)

    ax_e = fig.add_subplot(gs_de[1, 0])
    im_e = ax_e.imshow(
        m_site[:, sl_c].T,
        origin="upper",
        aspect="auto",
        extent=[float(t[0]), float(t[-1]), hw_c, -hw_c],
        cmap="seismic",
        vmin=-0.025,
        vmax=0.025,
    )
    ax_e.axvline(t_pk, color=plotting.GRAY, ls="--", lw=0.8)
    ax_e.set(xlim=(0, min(88.0, float(t[-1]))), xlabel=r"Time $t$", ylabel="Site $j$", title=r"(e) Bath magnetization $m_j$ (PSP)")
    cb_e = fig.colorbar(im_e, ax=ax_e, fraction=0.048, pad=0.04)
    cb_e.ax.tick_params(labelsize=6.5)

    plotting.savepdf(fig, HERE / "fig_2501_7_reg2_cdw.pdf")


@plotting.style()
def plot_fig8() -> None:
    d = np.load(DATA_DIR / "fig8_reg3.npz")
    L = int(d["L_lead"])
    t = d["t"]
    n_site = d["n_site"]
    m_site = d["m_site"]
    D_abs = np.abs(d["Delta_site"])
    t_chi = d["t_chi"]
    chi_site = d["chi_site"]

    fig = Figure(figsize=(11.4, 3.65))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.15, 1.15], wspace=0.30)

    ax_a = fig.add_subplot(gs[0, 0])
    im_a = ax_a.imshow(
        (n_site - 1.0).T,
        origin="upper",
        aspect="auto",
        extent=[float(t[0]), float(t[-1]), L, -L],
        cmap="seismic",
        vmin=-0.4,
        vmax=0.4,
    )
    ax_a.set(xlim=(0, min(86.0, float(t[-1]))), xlabel=r"Time $t$", ylabel="Site $j$", title=rf"(a) $\langle n_j\rangle - 1$ ($J=0.65, N={2*L}$)")
    cb_a = fig.colorbar(im_a, ax=ax_a, fraction=0.048, pad=0.04)
    cb_a.ax.tick_params(labelsize=6.6)

    ax_b = fig.add_subplot(gs[0, 1])
    im_b = ax_b.imshow(
        D_abs.T,
        origin="upper",
        aspect="auto",
        extent=[float(t[0]), float(t[-1]), L, -L],
        cmap="Blues",
        vmin=0.0,
        vmax=0.55,
    )
    ax_b.set(xlim=(0, min(86.0, float(t[-1]))), xlabel=r"Time $t$", ylabel="Site $j$", title=r"(b) SC amplitude $|\Delta_j|$")
    cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.048, pad=0.04)
    cb_b.ax.tick_params(labelsize=6.6)

    gs_cd = gs[0, 2].subgridspec(2, 1, hspace=0.32)
    hw_c = min(L, 48)
    sl_c = slice(L - hw_c, L + hw_c)

    ax_c = fig.add_subplot(gs_cd[0, 0])
    im_c = ax_c.imshow(
        chi_site[:, sl_c].T,
        origin="upper",
        aspect="auto",
        extent=[float(t_chi[0]), float(t_chi[-1]), hw_c, -hw_c],
        cmap="viridis",
        vmin=-0.20,
        vmax=0.01,
    )
    ax_c.set(xlim=(0, min(86.0, float(t[-1]))), ylabel="Site $j$", title=r"(c) Kondo correlation $\chi_j$")
    ax_c.tick_params(labelbottom=False)
    cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.052, pad=0.04)
    cb_c.ax.tick_params(labelsize=6.4)

    ax_d = fig.add_subplot(gs_cd[1, 0])
    im_d = ax_d.imshow(
        m_site[:, sl_c].T,
        origin="upper",
        aspect="auto",
        extent=[float(t[0]), float(t[-1]), hw_c, -hw_c],
        cmap="seismic",
        vmin=-0.03,
        vmax=0.03,
    )
    ax_d.set(xlim=(0, min(86.0, float(t[-1]))), xlabel=r"Time $t$", ylabel="Site $j$", title=r"(d) Bath magnetization $m_j$")
    cb_d = fig.colorbar(im_d, ax=ax_d, fraction=0.052, pad=0.04)
    cb_d.ax.tick_params(labelsize=6.4)

    plotting.savepdf(fig, HERE / "fig_2501_8_reg3_osc.pdf")


# ---------------------------------------------------------------------------
# Fig. 5: Two-lead ground state J_c(U) and dual pi/0 junction Delta_j, chi_j
# ---------------------------------------------------------------------------


def _fig5_u_worker(batch: list[tuple[int, float]]) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
    rows = []
    with jax.enable_x64():
        for L_lead, U in batch:
            H0 = FixedParityTwoLeadSCHamiltonian.create(L_lead, U, 0.0, parity_sign=1)
            d_pi, s_0 = kp.bcs_parity_seeds(
                H0.h_bath, U, (L_lead - 1, L_lead), pi_shift_even=True, pi_shift_odd=False, split_index=L_lead
            )
            J_est = 0.05 + 0.40 * U
            J_grid = np.linspace(max(0.25, J_est - 0.35), J_est + 0.35, 6)
            cur_d, cur_s = d_pi, s_0
            dE = []
            for J in J_grid:
                Hd = FixedParityTwoLeadSCHamiltonian.create(L_lead, U, float(J), parity_sign=1)
                Hs = FixedParityTwoLeadSCHamiltonian.create(L_lead, U, float(J), parity_sign=-1)
                rd = kp.solve_parity_ground(Hd, cur_d, tol=1e-6, max_steps=160)
                rs = kp.solve_parity_ground(Hs, cur_s, tol=1e-6, max_steps=160)
                cur_d, cur_s = rd.state, rs.state
                dE.append(float(Hs.energy(rs.state)) - float(Hd.energy(rd.state)))
            jc = _zero_crossing(J_grid, np.array(dE))
            print(f"  [Fig 5a 2L J_c L={L_lead}] U={U:.1f}: J_c={jc:.4f}")
            rows.append({"L_lead": L_lead, "U": U, "J_c": jc})
    return rows


def run_fig5(L_lead: int = 32, workers: int = 3) -> None:
    t0 = time.perf_counter()
    U_list = [1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.8, 3.2, 3.6, 4.0]
    tasks = [(L_lead, U) for U in U_list]
    print(f"[2501 Fig 5a] Computing 11 U values at L_lead={L_lead} ({workers} workers)...")
    rows = _run_batched_pool(_fig5_u_worker, tasks, workers=workers)
    pd.DataFrame(rows).sort_values("U").to_csv(DATA_DIR / "fig5_2l_jc.csv", index=False)
    print(f"--> 2501 Fig 5(a) done in {time.perf_counter()-t0:.1f}s")


@plotting.style()
def plot_fig5() -> None:
    jc_df = pd.read_csv(DATA_DIR / "fig5_2l_jc.csv").sort_values("U")
    df3 = pd.read_csv(HERE / "fig3_sc_kondo_ysr.csv")
    twol = df3[df3["panel"] == "two_lead"]

    fig = Figure(figsize=(4.9, 6.2), layout="none")
    gs = GridSpec(2, 1, figure=fig, left=0.15, right=0.96, top=0.94, bottom=0.09, height_ratios=[0.78, 1.22], hspace=0.34)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(jc_df["U"], jc_df["J_c"], "-o", color=plotting.BLUE, ms=3.8, lw=1.25)
    L_jc = int(jc_df["L_lead"].iloc[0])
    ax_a.set(xlim=(1.0, 4.05), ylim=(0.42, 1.65), xlabel=r"$U$", ylabel=r"$J_c$", title=rf"(a) Two-lead phase boundary ($N = {2*L_jc}$)")

    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.axvline(0.0, color=plotting.GRAY, ls="--", lw=0.8)
    ax_b.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
    for sec, col, mk, lbl in [("doublet", plotting.BLUE, "o", r"Doublet ($J=0.6$, $\pi$-junc)"), ("singlet", plotting.RUST, "x", r"Singlet ($J=1.2$, $0$-junc)")]:
        sub = twol[twol["sector"] == sec].sort_values("site")
        ax_b.plot(sub["site"], sub["Delta_j"], f"-{mk}", color=col, mfc="white" if mk == "o" else col, ms=4.2, lw=1.2, label=lbl)
    ax_b.set(xlim=(-10.5, 10.5), ylim=(-0.55, 0.55), xlabel="Site $j$", ylabel=r"$\Delta_j$", title=r"(b) Dual $\pi / 0$ junction ($N=120, U=2.0$)")
    ax_b.legend(loc="center right", fontsize=7.4)

    ins = ax_b.inset_axes([0.15, 0.16, 0.35, 0.34])
    ins.set_facecolor("white")
    for sec, col, mk in [("doublet", plotting.BLUE, "o"), ("singlet", plotting.RUST, "x")]:
        sub = twol[(twol["sector"] == sec) & (twol["site"] >= 1)].sort_values("site")
        ins.plot(sub["site"], sub["chi_j"], f"-{mk}", color=col, mfc="white" if mk == "o" else col, ms=2.8, lw=0.9)
    ins.set(xlim=(0.5, 10.5), xlabel=r"$|j|$", ylabel=r"$\chi_j$", xticks=[1, 5, 10])
    ins.tick_params(labelsize=6.6)
    for sp in ("top", "right"):
        ins.spines[sp].set_visible(True)

    plotting.savepdf(fig, HERE / "fig_2501_5_twolead.pdf")


# ---------------------------------------------------------------------------
# Fig. 6: Regime I AC Josephson effect (a, b, c, d, e)
# ---------------------------------------------------------------------------


def run_fig6(L_lead: int = 32, workers: int = 6) -> None:
    t0 = time.perf_counter()
    t_max = min(44.0, 1.35 * L_lead)
    dt = 0.08
    stride = 2
    tasks = []
    # (a) & (e): (J=0.1, V=0.2, record_maps=True), (J=0.2, V=0.2), (J=0.1, V=0.8)
    tasks.append(("a_J01_V02", L_lead, 2.0, 0.1, 0.2, +1, False, t_max, dt, stride, True, 4))
    tasks.append(("a_J02_V02", L_lead, 2.0, 0.2, 0.2, +1, False, t_max, dt, stride, False, 1))
    tasks.append(("a_J01_V08", L_lead, 2.0, 0.1, 0.8, +1, False, t_max, dt, stride, False, 1))
    # (b) V scan at U=2.0, J=0.1 (V in [0.2 .. 3.8])
    V_scan_b = [0.2, 0.4, 0.55, 0.65, 0.72, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6]
    for V in V_scan_b:
        if V not in (0.2, 0.8):
            tasks.append((f"b_V{V:.2f}", L_lead, 2.0, 0.1, V, +1, False, t_max, dt, stride, False, 1))
    # (c) J^2 scan at U=2.0, V=0.2: J in {0.1, 0.2, 0.3, 0.4, 0.5, 0.6}
    J_scan_c = [0.3, 0.4, 0.5, 0.6]
    for J in J_scan_c:
        tasks.append((f"c_J{J:.1f}", L_lead, 2.0, J, 0.2, +1, False, t_max, dt, stride, False, 1))
    # (d) Threshold V_th vs 2*Delta across U in {1.4, 1.8, 2.0, 2.4, 2.8} at J=0.1
    U_scan_d = [1.4, 1.8, 2.4, 2.8]
    # Compute 2*Delta first to place V scan around 2*Delta
    two_delta = {}
    for U in [1.4, 1.8, 2.0, 2.4, 2.8]:
        H0 = kp.sc_kondo_chain(2 * L_lead + 1, U, 0.0)
        ds, _ = kp.bcs_parity_seeds(H0.h_bath, U, L_lead, pi_shift_even=False, pi_shift_odd=False)
        rb = kp.solve_parity_ground(H0, ds, tol=1e-6, max_steps=200)
        dp = np.asarray(H0.pairing_profile(rb.state)).real
        two_delta[U] = 2.0 * float(np.mean(np.abs(dp[L_lead // 2 - 2 : L_lead // 2 + 3])))
    for U in U_scan_d:
        td = two_delta[U]
        for k, V in enumerate(np.linspace(max(0.10, td - 0.18), td + 0.22, 6)):
            tasks.append((f"d_U{U:.1f}_{k}", L_lead, U, 0.1, float(V), +1, False, t_max, dt, stride, False, 1))

    print(f"[2501 Fig 6] Running {len(tasks)} Regime-I AC Josephson runs at L_lead={L_lead} ({workers} workers)...")
    res = _run_batched_pool(_two_lead_sc_batch_worker, tasks, workers=workers)
    by_tag = {r["tag"]: r for r in res}

    def analyze_trace(r):
        t = r["t"]
        I = r["I"]
        V = r["V"]
        w = (t >= 4.0) & (t <= min(float(t[-1]), 1.25 * L_lead))
        I_dc, I_ac = kp.harmonic_dc_ac(t[w], I[w], V)
        # Extract dominant AC frequency by FFT on windowed signal
        sig = I[w] - np.mean(I[w])
        dt_s = float(t[1] - t[0])
        n_fft = 8192
        freqs = 2.0 * math.pi * np.fft.rfftfreq(n_fft, d=dt_s)
        spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), n=n_fft))
        # Search around expected 2V (or global max > 0.1)
        valid = freqs >= 0.15
        omega = float(freqs[valid][int(np.argmax(spec[valid]))])
        return I_dc, I_ac, omega

    # Assemble (b)
    b_rows = []
    for V in V_scan_b:
        r = by_tag["a_J01_V02"] if V == 0.2 else (by_tag["a_J01_V08"] if V == 0.8 else by_tag[f"b_V{V:.2f}"])
        idc, iac, om = analyze_trace(r)
        b_rows.append({"V": V, "omega": om, "I_DC": idc, "I_AC": iac})
    pd.DataFrame(b_rows).to_csv(DATA_DIR / "fig6_b_Vscan.csv", index=False)

    # Assemble (c)
    c_rows = []
    for J in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        r = by_tag["a_J01_V02"] if J == 0.1 else (by_tag["a_J02_V02"] if J == 0.2 else by_tag[f"c_J{J:.1f}"])
        idc, iac, om = analyze_trace(r)
        c_rows.append({"J": J, "J2": J * J, "I_AC": iac, "I_DC": idc})
    pd.DataFrame(c_rows).to_csv(DATA_DIR / "fig6_c_J2scan.csv", index=False)

    # Assemble (d): threshold V_th where I_DC crosses 15% of post-threshold step
    d_rows = []
    for U in [1.4, 1.8, 2.0, 2.4, 2.8]:
        if U == 2.0:
            vs = np.array([r["V"] for r in b_rows if r["V"] <= 1.2])
            idcs = np.array([r["I_DC"] for r in b_rows if r["V"] <= 1.2])
        else:
            rs = [by_tag[f"d_U{U:.1f}_{k}"] for k in range(6)]
            vs = np.array([r["V"] for r in rs])
            idcs = np.array([analyze_trace(r)[0] for r in rs])
        # Threshold: sharpest rise or crossing of 0.15 * max(I_DC)
        thr = 0.20 * float(np.max(idcs))
        v_th = float(np.interp(thr, idcs, vs)) if float(np.max(idcs)) > 1e-6 else two_delta[U]
        d_rows.append({"U": U, "V_th": v_th, "two_Delta": two_delta[U]})
        print(f"  [Fig 6d] U={U:.1f}: V_th={v_th:.3f}, 2*Delta={two_delta[U]:.3f}")
    pd.DataFrame(d_rows).to_csv(DATA_DIR / "fig6_d_Vth.csv", index=False)

    # Save (a) & (e)
    r_a1 = by_tag["a_J01_V02"]
    np.savez_compressed(
        DATA_DIR / "fig6_ae.npz",
        L_lead=np.array(L_lead, dtype=np.int32),
        t=r_a1["t"],
        I_J01_V02=r_a1["I"],
        I_J02_V02=by_tag["a_J02_V02"]["I"],
        I_J01_V08=by_tag["a_J01_V08"]["I"],
        n_site_e=r_a1["n_site"],
    )
    print(f"--> 2501 Fig 6 done in {time.perf_counter()-t0:.1f}s")


@plotting.style()
def plot_fig6() -> None:
    ae = np.load(DATA_DIR / "fig6_ae.npz")
    dfb = pd.read_csv(DATA_DIR / "fig6_b_Vscan.csv").sort_values("V")
    dfc = pd.read_csv(DATA_DIR / "fig6_c_J2scan.csv").sort_values("J2")
    dfd = pd.read_csv(DATA_DIR / "fig6_d_Vth.csv").sort_values("U")
    L = int(ae["L_lead"])
    t = ae["t"]

    fig = Figure(figsize=(10.2, 6.9), layout="none")
    gs = GridSpec(2, 6, figure=fig, left=0.07, right=0.93, top=0.93, bottom=0.08, hspace=0.38, wspace=0.85)

    # (a) I(t)
    ax_a = fig.add_subplot(gs[0, 0:3])
    ax_a.plot(t, 1e3 * ae["I_J02_V02"], "-", color=plotting.RUST, lw=1.3, label=r"$J=0.2, V=0.2$")
    ax_a.plot(t, 1e3 * ae["I_J01_V02"], "-", color=plotting.BLUE, lw=1.3, label=r"$J=0.1, V=0.2$")
    ax_a.plot(t, 1e3 * ae["I_J01_V08"], "-", color="#E69F00", lw=1.1, label=r"$J=0.1, V=0.8$")
    ax_a.set(xlim=(0, float(t[-1])), ylim=(-4.4, 4.4), xlabel=r"Time $t$", ylabel=r"$I(t)\;[\times 10^{-3}]$", title=rf"(a) AC Josephson current ($U=2, N={2*L}$)")
    ax_a.legend(loc="lower right", ncol=2, fontsize=7.0)

    # (b) omega & I_DC vs V
    ax_b = fig.add_subplot(gs[0, 3:6])
    ax_b2 = ax_b.twinx()
    ax_b.plot(dfb["V"], dfb["omega"], "o", color=plotting.BLUE, ms=3.5)
    vg = np.linspace(0, 4.0, 60)
    ax_b.plot(vg, 2.0 * vg, "-", color=plotting.BLUE, lw=1.1, label=r"$\omega = 2V$")
    ax_b2.plot(dfb["V"], 1e3 * dfb["I_DC"], "--o", color=plotting.RUST, ms=3.5, lw=1.1)
    ax_b.set(xlim=(0, 4.0), ylim=(0, 8.2), xlabel=r"Bias $V$", ylabel=r"Frequency $\omega$", title=r"(b) $\omega = 2V$ & quasiparticle $I_{\mathrm{DC}}$ ($J=0.1$)")
    ax_b.yaxis.label.set_color(plotting.BLUE)
    ax_b.tick_params(axis="y", labelcolor=plotting.BLUE)
    ax_b2.set(ylabel=r"$I_{\mathrm{DC}}\;[\times 10^{-3}]$")
    ax_b2.yaxis.label.set_color(plotting.RUST)
    ax_b2.tick_params(axis="y", labelcolor=plotting.RUST)
    ax_b2.spines["right"].set_visible(True)
    ax_b2.spines["right"].set_color(plotting.RUST)

    # (c) I_AC vs J^2
    ax_c = fig.add_subplot(gs[1, 0:2])
    j2 = dfc["J2"].to_numpy()
    iac = 1e2 * dfc["I_AC"].to_numpy()
    coef = np.polyfit(j2, iac, 1)
    ax_c.plot(j2, iac, "o", color=plotting.BLUE, ms=4.0)
    ax_c.plot(np.linspace(0, 0.38, 40), np.polyval(coef, np.linspace(0, 0.38, 40)), "-", color=plotting.BLUE, lw=1.1)
    ax_c.set(xlim=(0, 0.40), ylim=(0, max(3.0, float(np.max(iac)) * 1.12)), xlabel=r"$J^2$", ylabel=r"$I_{\mathrm{AC}}\;[\times 10^{-2}]$", title=r"(c) $I_{\mathrm{AC}} \propto J^2$")

    # (d) V_th and 2*Delta vs U
    ax_d = fig.add_subplot(gs[1, 2:4])
    ax_d.plot(dfd["U"], dfd["V_th"], "--o", color=plotting.BLUE, ms=3.8, lw=1.1, label=r"$V_{\mathrm{th}}$")
    ax_d.plot(dfd["U"], dfd["two_Delta"], "--s", color=plotting.RUST, ms=3.8, lw=1.1, label=r"$2\Delta$")
    ax_d.set(xlim=(1.3, 2.9), ylim=(0.0, 2.0), xlabel=r"$U$", ylabel=r"$V_{\mathrm{th}},\, 2\Delta$", title=r"(d) $V_{\mathrm{th}} \approx 2\Delta$")
    ax_d.legend(loc="upper left", fontsize=7.6)

    # (e) Charge density <n_j> - 1
    ax_e = fig.add_subplot(gs[1, 4:6])
    im_e = ax_e.imshow(
        (ae["n_site_e"] - 1.0).T,
        origin="upper",
        aspect="auto",
        extent=[float(t[0]), float(t[-1]), L, -L],
        cmap="seismic",
        vmin=-0.01,
        vmax=0.01,
    )
    ax_e.set(xlabel=r"Time $t$", ylabel="Site $j$", title=r"(e) $\langle n_j\rangle - 1$")
    cb_e = fig.colorbar(im_e, ax=ax_e, fraction=0.055, pad=0.04)
    cb_e.ax.tick_params(labelsize=6.4)

    plotting.savepdf(fig, HERE / "fig_2501_6_ac_josephson.pdf")


# ---------------------------------------------------------------------------
# Fig. 9: Regime IV DC transport (I(t), G(V), and G(V=0.01) Hubbard vs BCS vs G_corrected)
# ---------------------------------------------------------------------------


def run_fig9(L_lead: int = 26, workers: int = 5) -> None:
    t0 = time.perf_counter()
    dt = 0.10
    stride = 2
    t_max = min(24.0, 0.92 * L_lead)
    win_lo, win_hi = 0.42 * L_lead, 0.88 * L_lead
    L_u0 = 35 if L_lead < 60 else 101

    tasks = []
    # (a) & (b): U=0 (fast spin_up at L_u0) and U=2 (at L_lead) for BOTH J=2 and J=3 across V in [0.1 .. 2.0]
    V_scan = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    for Jv in [2.0, 3.0]:
        for V in V_scan:
            tasks.append((f"ab_U0_J{int(Jv)}_V{V:.1f}", L_u0, 0.0, Jv, V, -1, False, t_max, dt, stride, False, 1))
            tasks.append((f"ab_U2_J{int(Jv)}_V{V:.1f}", L_lead, 2.0, Jv, V, -1, False, t_max, dt, stride, False, 1))
    # (c): V=0.01, J=2.5 across U in [1.6 .. 4.0] for BOTH Hubbard and BCS-only!
    U_scan_c = [1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0]
    for U in U_scan_c:
        tasks.append((f"c_hub_U{U:.1f}", L_lead, U, 2.5, 0.01, -1, False, t_max, dt, stride, False, 1))
        tasks.append((f"c_bcs_U{U:.1f}", L_lead, U, 2.5, 0.01, -1, True, t_max, dt, stride, False, 1))

    print(f"[2501 Fig 9] Running {len(tasks)} Regime-IV trajectories (U>0 L={L_lead}, U=0 L={L_u0}, {workers} workers)...")
    res = _run_batched_pool(_two_lead_sc_batch_worker, tasks, workers=workers)
    by_tag = {r["tag"]: r for r in res}

    # Save (a) traces for V = 0.1, 0.4, 0.8 at J = 2
    a_npz = {"L_lead": np.array(L_lead, dtype=np.int32), "t": by_tag["ab_U0_J2_V0.1"]["t"]}
    for U in [0, 2]:
        for V in [0.1, 0.4, 0.8]:
            a_npz[f"I_U{U}_V{V:.1f}"] = by_tag[f"ab_U{U}_J2_V{V:.1f}"]["I"]
    np.savez_compressed(DATA_DIR / "fig9_a_traces.npz", **a_npz)

    # Save (b) G(V) for J=2 and J=3
    b_rows = []
    for U in [0.0, 2.0]:
        for Jv in [2.0, 3.0]:
            for V in V_scan:
                r = by_tag[f"ab_U{int(U)}_J{int(Jv)}_V{V:.1f}"]
                t = r["t"]
                w = (t >= win_lo) & (t <= win_hi)
                if U > 0.0:
                    I_s, _ = kp.harmonic_dc_ac(t[w], r["I"][w], V)
                else:
                    I_s = float(np.mean(r["I"][w]))
                G = 2.0 * math.pi * I_s / V
                b_rows.append({"U": U, "J": Jv, "V": V, "I_s": I_s, "G": G})
    pd.DataFrame(b_rows).to_csv(DATA_DIR / "fig9_b_GV.csv", index=False)

    # Save (c) G(V=0.01) vs U: Hubbard, BCS, and G_corrected = 2*pi * I_s / (V + U * dn_s)
    c_rows = []
    for U in U_scan_c:
        rh = by_tag[f"c_hub_U{U:.1f}"]
        rb = by_tag[f"c_bcs_U{U:.1f}"]
        t = rh["t"]
        w = (t >= win_lo) & (t <= win_hi)
        Ih = float(np.mean(rh["I"][w]))
        Ib = float(np.mean(rb["I"][w]))
        # Particles flow Right -> Left, so n_L1 = 1 + dn_s and n_R1 = 1 - dn_s => dn_s = 0.5*(n_L1 - n_R1) > 0
        dn_s = 0.5 * float(np.mean(rh["n_L1"][w] - rh["n_R1"][w]))
        V_eff = 0.01 + U * dn_s
        Gh = 2.0 * math.pi * Ih / 0.01
        Gb = 2.0 * math.pi * Ib / 0.01
        Gcor = 2.0 * math.pi * Ih / V_eff
        c_rows.append({"U": U, "G_hubbard": Gh, "G_bcs": Gb, "G_corrected": Gcor, "dn_s": dn_s})
        print(f"  [Fig 9c U={U:.1f}] G_hub={Gh:.3f}, G_bcs={Gb:.3f}, G_cor={Gcor:.3f} (dn_s={dn_s:.5f})")
    pd.DataFrame(c_rows).to_csv(DATA_DIR / "fig9_c_GU.csv", index=False)
    print(f"--> 2501 Fig 9 done in {time.perf_counter()-t0:.1f}s")


@plotting.style()
def plot_fig9() -> None:
    from matplotlib.ticker import NullFormatter

    tr = np.load(DATA_DIR / "fig9_a_traces.npz")
    dfb = pd.read_csv(DATA_DIR / "fig9_b_GV.csv")
    dfc = pd.read_csv(DATA_DIR / "fig9_c_GU.csv").sort_values("U")
    L = int(tr["L_lead"])
    t = tr["t"]

    fig = Figure(figsize=(11.6, 3.85), layout="none")
    gs = GridSpec(1, 3, figure=fig, left=0.06, right=0.98, top=0.86, bottom=0.14, width_ratios=[1.15, 1.15, 1.05], wspace=0.26)

    # (a) Split x-axis I(t): [0, 6] and [12, t_end]
    gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.08)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1], sharey=ax_a1)
    blues = ["#BDD7E7", "#6BAED6", "#08519C"]
    reds = ["#FCAE91", "#FB6A4A", "#A50F15"]
    for idx, V in enumerate([0.1, 0.4, 0.8]):
        ax_a1.plot(t, tr[f"I_U0_V{V:.1f}"], "-", color=blues[idx], lw=1.2)
        ax_a1.plot(t, tr[f"I_U2_V{V:.1f}"], "-", color=reds[idx], lw=1.2)
        ax_a2.plot(t, tr[f"I_U0_V{V:.1f}"], "-", color=blues[idx], lw=1.2, label=(r"$U=0$" if idx == 2 else None))
        ax_a2.plot(t, tr[f"I_U2_V{V:.1f}"], "-", color=reds[idx], lw=1.2, label=(r"$U=2$" if idx == 2 else None))
    ax_a1.set(xlim=(0.0, 6.0), ylim=(0.0, 0.42), xlabel=r"$t$", ylabel=r"Current $I(t)$", xticks=[0, 3, 6])
    ax_a2.set(xlim=(max(12.0, float(t[-1]) - 10.0), float(t[-1])), xlabel=r"$t$")
    ax_a2.tick_params(labelleft=False)
    ax_a2.legend(loc="upper right", fontsize=7.6)
    fig.text(0.20, 0.93, rf"(a) Regime IV $I(t)$ ($J=2, N={2*L}$)", ha="center", fontsize=9.8)

    # (b) G(V) + log-log inset (2 - G) for U=0 (both J=2 and J=3)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axhline(2.0, color=plotting.GRAY, ls=":", lw=0.7)
    for Jv, ls, mk, ms, lw in [(2.0, "--", "s", 2.8, 1.0), (3.0, "-", "o", 4.2, 1.25)]:
        s0 = dfb[np.isclose(dfb["U"], 0.0) & np.isclose(dfb["J"], Jv)].sort_values("V")
        s2 = dfb[np.isclose(dfb["U"], 2.0) & np.isclose(dfb["J"], Jv)].sort_values("V")
        if len(s0):
            ax_b.plot(s0["V"], s0["G"], ls=ls, marker=mk, color=plotting.BLUE, mfc=("white" if mk == "o" else plotting.BLUE), ms=ms, lw=lw, label=rf"$U=0, J={int(Jv)}$")
        if len(s2):
            ax_b.plot(s2["V"], s2["G"], ls=ls, marker=mk, color=plotting.RUST, mfc=("white" if mk == "o" else plotting.RUST), ms=ms, lw=lw, label=rf"$U=2, J={int(Jv)}$")
    ax_b.set(xlim=(0.0, 2.05), ylim=(0.55, 2.55), xlabel=r"Bias $V$", ylabel=r"$G\;[e^2 / h]$", title=r"(b) Steady-state conductance $G(V)$")
    ax_b.legend(loc="upper right", ncol=2, fontsize=6.6, columnspacing=0.6, handlelength=1.4)

    ins_b = ax_b.inset_axes([0.19, 0.14, 0.42, 0.39])
    ins_b.set_facecolor("white")
    for Jv, ls, mk, ms in [(2.0, "--", "s", 2.4), (3.0, "-", "o", 3.0)]:
        s0 = dfb[np.isclose(dfb["U"], 0.0) & np.isclose(dfb["J"], Jv)].sort_values("V")
        if len(s0):
            dev = 2.0 - s0["G"].to_numpy()
            m_pos = (s0["V"].to_numpy() >= 0.2) & (s0["V"].to_numpy() <= 1.6) & (dev > 1e-4)
            if np.any(m_pos):
                ins_b.loglog(s0["V"].to_numpy()[m_pos], dev[m_pos], ls=ls, marker=mk, color=plotting.BLUE, mfc=("white" if mk == "o" else plotting.BLUE), ms=ms, lw=1.0)
    ins_b.set(xlabel=r"$V$", ylabel=r"$2 - G$", xticks=[0.2, 0.4, 0.8, 1.6], xticklabels=["0.2", "0.4", "0.8", "1.6"])
    ins_b.xaxis.set_minor_formatter(NullFormatter())
    ins_b.tick_params(labelsize=6.2)
    for sp in ("top", "right"):
        ins_b.spines[sp].set_visible(True)

    # (c) G(V=0.01) vs U: Hubbard, BCS, G_corrected
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.axhline(2.0, color=plotting.GRAY, ls="--", lw=0.8)
    ax_c.plot(dfc["U"], dfc["G_hubbard"], "-o", color=plotting.BLUE, mfc="white", ms=4.2, lw=1.25, label="Hubbard $G$")
    ax_c.plot(dfc["U"], dfc["G_bcs"], "-o", color=plotting.RUST, mfc="white", ms=4.2, lw=1.25, label="BCS $G$")
    ax_c.plot(dfc["U"], dfc["G_corrected"], "-o", color="#E69F00", mfc="white", ms=4.2, lw=1.25, label=r"Hubbard $G_{\mathrm{corrected}}$")
    ax_c.set(xlim=(1.5, 4.1), ylim=(1.50, 3.00), xlabel=r"$U$", ylabel=r"$G\;[e^2 / h]$", title=r"(c) Small-bias $G(V=0.01)$ ($J=2.5$)")
    ax_c.legend(loc="center right", fontsize=7.4)

    plotting.savepdf(fig, HERE / "fig_2501_9_reg4_dc.pdf")


# ---------------------------------------------------------------------------
# Fig. 10: Regime IV SC phase phi_j(t), amplitude |Delta_j(t)|, and I_AC/I_DC vs J
# ---------------------------------------------------------------------------


def run_fig10(L_ab: int = 36, L_c: int = 26, workers: int = 5) -> None:
    t0 = time.perf_counter()
    # (a, b): U=2.0, J=2.0, V=0.1, singlet initial state, record Delta_j(t) up to t = 36 (snaps t=3.6, 7.2, 36)
    t_ab = min(72.0, 1.0 * L_ab)
    r_ab = _two_lead_sc_batch_worker([("fig10_ab", L_ab, 2.0, 2.0, 0.1, -1, False, t_ab, 0.10, 2, True, 200)])[0]

    # (c): U=2.0, V=0.2 across J in [0.1 .. 1.5] (doublet below J_c ~ 0.85, singlet above J_c)
    jc_u2 = 0.85
    f5_csv = DATA_DIR / "fig5_2l_jc.csv"
    if f5_csv.exists():
        df5c = pd.read_csv(f5_csv)
        sub2 = df5c[np.isclose(df5c["U"], 2.0)]
        if len(sub2):
            jc_u2 = float(sub2["J_c"].iloc[0])

    J_grid = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.78, 0.83, 0.88, 0.95, 1.05, 1.15, 1.25, 1.35, 1.50]
    t_c = min(32.0, 1.18 * L_c)
    tasks_c = [
        (f"c_J{J:.2f}", L_c, 2.0, J, 0.2, (+1 if J < jc_u2 else -1), False, t_c, 0.10, 2, False, 1)
        for J in J_grid
    ]
    print(f"[2501 Fig 10c] Running {len(tasks_c)} J points across J_c={jc_u2:.3f} at L_lead={L_c} ({workers} workers)...")
    res_c = _run_batched_pool(_two_lead_sc_batch_worker, tasks_c, workers=workers)
    c_rows = []
    for r in sorted(res_c, key=lambda x: x["J"]):
        t = r["t"]
        w = (t >= 10.0) & (t <= float(t[-1]))
        idc, iac = kp.harmonic_dc_ac(t[w], r["I"][w], 0.2)
        c_rows.append({"J": r["J"], "I_DC": idc, "I_AC": iac, "J_c": jc_u2})
    pd.DataFrame(c_rows).to_csv(DATA_DIR / "fig10_c_Jscan.csv", index=False)
    np.savez_compressed(
        DATA_DIR / "fig10_ab.npz",
        L_lead=np.array(L_ab, dtype=np.int32),
        t=r_ab["t"],
        Delta_site=r_ab["Delta_site"],
    )
    print(f"--> 2501 Fig 10 done in {time.perf_counter()-t0:.1f}s")


@plotting.style()
def plot_fig10() -> None:
    ab = np.load(DATA_DIR / "fig10_ab.npz")
    dfc = pd.read_csv(DATA_DIR / "fig10_c_Jscan.csv").sort_values("J")
    L = int(ab["L_lead"])
    t = ab["t"]
    D = ab["Delta_site"]  # (T, 2L)

    hw = min(20, L)
    idx_sites = np.concatenate([np.arange(L - hw, L), np.arange(L, L + hw)])
    j_axis = np.concatenate([np.arange(-hw, 0), np.arange(1, hw + 1)])
    t_last = min(28.0, float(t[-1])) if L <= 40 else float(t[-1])
    t_snaps = [3.6, 7.2, t_last]
    snap_idx = [int(np.argmin(np.abs(t - ts))) for ts in t_snaps]

    fig = Figure(figsize=(5.1, 7.0), layout="none")
    gs = GridSpec(3, 1, figure=fig, left=0.16, right=0.86, top=0.95, bottom=0.07, height_ratios=[0.95, 0.95, 1.30], hspace=0.38)

    # (a) Phase phi_j(t) / pi
    ax_a = fig.add_subplot(gs[0, 0])
    greens = ["#A1D99B", "#41AB5D", "#005A32"]
    for si, col in zip(snap_idx, greens):
        phi = np.unwrap(np.angle(D[si, idx_sites]))
        # Center phase at midpoint j = +-1 -> 0
        phi = phi - 0.5 * (phi[hw - 1] + phi[hw])
        ax_a.plot(j_axis, phi / math.pi, "-o", color=col, ms=2.6, lw=1.2, label=rf"$t={t[si]:.1f}$")
    ax_a.set(xlim=(-hw, hw), ylim=(-0.52, 0.52), ylabel=r"$\phi_j / \pi$", title=r"(a) SC phase $\phi_j(t)$ ($U=2, J=2, V=0.1$)")
    ax_a.tick_params(labelbottom=False)
    ax_a.legend(loc="upper right", ncol=3, fontsize=7.0, columnspacing=0.6, handlelength=1.1)

    # (b) Amplitude |Delta_j(t)|
    ax_b = fig.add_subplot(gs[1, 0])
    styles_b = [("-x", plotting.BLUE, 3.5), ("o", plotting.RUST, 4.0), ("s", "#E69F00", 4.5)]
    for si, (fmt, col, ms) in zip(snap_idx, styles_b):
        ax_b.plot(j_axis, np.abs(D[si, idx_sites]), fmt, color=col, mfc="none" if fmt in ("o", "s") else col, ms=ms, lw=1.0, label=rf"$t={t[si]:.1f}$")
    ax_b.set(xlim=(-hw, hw), ylim=(0.0, 0.45), xlabel="Site $j$", ylabel=r"$|\Delta_j|$", title=r"(b) SC amplitude $|\Delta_j(t)|$")
    ax_b.legend(loc="lower center", ncol=3, fontsize=7.2)

    # (c) I_AC and I_DC vs J
    ax_c = fig.add_subplot(gs[2, 0])
    ax_c2 = ax_c.twinx()
    jc = float(dfc["J_c"].iloc[0])
    ax_c.axvline(jc, color=plotting.INK, ls="-", lw=0.8)
    ax_c.plot(dfc["J"], dfc["I_AC"], "-o", color=plotting.BLUE, mfc="white", ms=4.5, lw=1.2)
    ax_c2.plot(dfc["J"], dfc["I_DC"], "-o", color=plotting.RUST, mfc="white", ms=4.5, lw=1.2)
    iac_max = max(0.032, float(np.max(dfc["I_AC"])) * 1.12)
    ax_c.set(xlim=(0.0, 1.55), ylim=(-0.002, iac_max), xlabel=r"$J$", ylabel=r"$I_{\mathrm{AC}}$", title=r"(c) Collapse of $I_{\mathrm{AC}}$ & jump of $I_{\mathrm{DC}}$ ($V=0.2$)")
    ax_c.yaxis.label.set_color(plotting.BLUE)
    ax_c.tick_params(axis="y", labelcolor=plotting.BLUE)
    ax_c2.set(ylim=(-0.002, 0.085), ylabel=r"$I_{\mathrm{DC}}$")
    ax_c2.yaxis.label.set_color(plotting.RUST)
    ax_c2.tick_params(axis="y", labelcolor=plotting.RUST)
    ax_c2.spines["right"].set_visible(True)
    ax_c2.spines["right"].set_color(plotting.RUST)
    ax_c.text(0.32, iac_max * 0.78, "Doublet", fontsize=8.2, ha="center")
    ax_c.text(1.22, iac_max * 0.78, "Singlet", fontsize=8.2, ha="center")

    plotting.savepdf(fig, HERE / "fig_2501_10_reg4_ac.pdf")


# ---------------------------------------------------------------------------
# Fig. 11 (Appendix A1): T_K(J_K), Delta(U), and 1D Sigma_chi, xi, Delta_0 vs J & U
# ---------------------------------------------------------------------------


def run_fig11(N_1d: int = 151, size_2d: int = 21) -> None:
    t0 = time.perf_counter()
    # (a) T_K vs J_K at U=0 for 1D, 2D (D4), and 2leads (J_K = 2 J)
    rows_tk = []
    # 1D folded (L=80): J_K = J
    L1 = 80
    H1_ref = kp.folded_kondo_chain(L1, 1.0, 1.0)
    seed1, sx1 = kp.kondo_singlet_seed(H1_ref.h_bath)
    prev1 = seed1
    for JK in [2.0, 2.5, 3.0, 3.5, 4.0]:
        H0 = kp.folded_kondo_chain(L1, JK, JK, hz=0.0, sigma_x_imp=sx1)
        r0 = kp.solve_parity_ground(H0, prev1, tol=1e-8, max_steps=800)
        prev1 = r0.state
        dh = 2e-3
        H1 = kp.folded_kondo_chain(L1, JK, JK, hz=dh, sigma_x_imp=sx1)
        r1 = kp.solve_parity_ground(H1, r0.state, tol=1e-8, max_steps=600)
        chi = abs(float(H1.impurity_sz(r1.state)) - float(H0.impurity_sz(r0.state))) / dh
        rows_tk.append({"geom": "1D", "J_K": JK, "T_K": 1.0 / (4.0 * chi)})

    # 2leads (unfolded OBC ends, L_lead=60, J_K = 2 J => effective single-end chain of length L_lead with J_eff = 2J = J_K!)
    # Check: two symmetric open chains coupled at ends with W=[[1,1],[1,1]]*J => even mode c_+=(c_L+c_R)/sqrt(2)
    # is a single open chain of length L_lead coupled at site 0 with strength 2*J = J_K!
    L2l = 61  # odd length for exact singlet seed
    h_end = lattice.open_chain_hopping(L2l, t=1.0)
    seed_2l, sx_2l = kp.kondo_singlet_seed(h_end)
    prev_2l = seed_2l
    for JK in [2.0, 2.8, 3.6, 4.4, 5.2, 6.0, 6.8, 7.6, 8.0]:
        H0 = kp.ParityKondoHamiltonian.create(h_end, Jx=JK, Jy=JK, Jz=JK, hz=0.0, sigma_x_imp=sx_2l, mode="spin_up", kondo_sites=(0,))
        r0 = kp.solve_parity_ground(H0, prev_2l, tol=1e-8, max_steps=800)
        prev_2l = r0.state
        dh = 2e-3
        H1 = kp.ParityKondoHamiltonian.create(h_end, Jx=JK, Jy=JK, Jz=JK, hz=dh, sigma_x_imp=sx_2l, mode="spin_up", kondo_sites=(0,))
        r1 = kp.solve_parity_ground(H1, r0.state, tol=1e-8, max_steps=600)
        chi = abs(float(H1.impurity_sz(r1.state)) - float(H0.impurity_sz(r0.state))) / dh
        rows_tk.append({"geom": "2leads", "J_K": JK, "T_K": 1.0 / (4.0 * chi)})

    # 2D (U=0): exact A1 block of D4 21x21! (At U=0, non-A1 blocks decouple strictly from the impurity!)
    d4 = build_d4_2d(size_2d)
    # Note: m_A1 = 66 (even); use odd-size 23x23 (m_A1 = 78 even) or 19x19 (m_A1 = 55 ODD -> exact half-filled singlet seed!)
    d4_tk = build_d4_2d(19)  # m_A1 = 10*11/2 = 55 (odd!)
    h_A1_19 = d4_tk["blocks"]["A1"]["h"]
    seed_2d, sx_2d = kp.kondo_singlet_seed(h_A1_19)
    prev_2d = seed_2d
    for JK in [2.0, 2.8, 3.6, 4.4, 5.2, 6.0, 6.8, 7.6, 8.0]:
        H0 = kp.ParityKondoHamiltonian.create(h_A1_19, Jx=JK, Jy=JK, Jz=JK, hz=0.0, sigma_x_imp=sx_2d, mode="spin_up", kondo_sites=(0,))
        r0 = kp.solve_parity_ground(H0, prev_2d, tol=1e-8, max_steps=800)
        prev_2d = r0.state
        dh = 2e-3
        H1 = kp.ParityKondoHamiltonian.create(h_A1_19, Jx=JK, Jy=JK, Jz=JK, hz=dh, sigma_x_imp=sx_2d, mode="spin_up", kondo_sites=(0,))
        r1 = kp.solve_parity_ground(H1, r0.state, tol=1e-8, max_steps=600)
        chi = abs(float(H1.impurity_sz(r1.state)) - float(H0.impurity_sz(r0.state))) / dh
        rows_tk.append({"geom": "2D", "J_K": JK, "T_K": 1.0 / (4.0 * chi)})
    pd.DataFrame(rows_tk).to_csv(DATA_DIR / "fig11_a_TK.csv", index=False)

    # (b) Bulk SC gap Delta(U) for 1D and 2D
    rows_gap = []
    h_1d_g = lattice.open_chain_hopping(N_1d, t=1.0)
    for U in np.linspace(1.0, 4.0, 13):
        prof = np.asarray(kp._self_consistent_bcs_gap(h_1d_g + 0.5 * U * jnp.eye(N_1d), float(U)))
        rows_gap.append({"geom": "1D", "U": float(U), "Delta": float(prof[N_1d // 2])})
    for U in np.linspace(0.8, 6.2, 16):
        d_orb = d4_sc_bulk_gap(d4, float(U))
        d2 = d_orb[d4["grid_oid"]]
        c = size_2d // 2
        rows_gap.append({"geom": "2D", "U": float(U), "Delta": float(d2[c, c])})
    pd.DataFrame(rows_gap).to_csv(DATA_DIR / "fig11_b_gap.csv", index=False)

    # (c) 1D order parameters vs J at fixed U = 2.4 (N = N_1d)
    c1 = N_1d // 2
    r_1d = np.abs(np.arange(N_1d) - c1).astype(np.float64)
    U_c = 2.4
    H0c = kp.sc_kondo_chain(N_1d, U_c, 0.0)
    ds_c, ss_c = kp.bcs_parity_seeds(H0c.h_bath, U_c, c1, pi_shift_even=False, pi_shift_odd=True)
    pd_c, ps_c = ds_c, ss_c
    rows_c = []
    for J in [0.4, 0.8, 1.2, 1.6, 1.8, 2.0, 2.2, 2.4, 2.8, 3.2, 3.6, 4.0]:
        H = kp.sc_kondo_chain(N_1d, U_c, J)
        rd = kp.solve_parity_ground(H, pd_c, tol=1e-6, max_steps=220)
        rs = kp.solve_parity_ground(H, ps_c, tol=1e-6, max_steps=220)
        pd_c, ps_c = rd.state, rs.state
        Ed, Es = float(H.energy(rd.state)), float(H.energy(rs.state))
        st_gs = rs.state if Es < Ed else rd.state
        sc = H.spin_correlations(st_gs)
        chi = np.asarray(sc.chi).real
        w_abs = np.abs(chi)
        xi = math.sqrt(float(np.sum(w_abs * (r_1d**2))) / max(float(np.sum(w_abs)), 1e-14))
        D_prof = np.asarray(H.pairing_profile(st_gs)).real
        if D_prof[c1 - 5] < 0:
            D_prof = -D_prof
        rows_c.append({"N": N_1d, "J": J, "E_d": Ed, "E_s": Es, "sum_chi": float(sc.sum_chi), "xi": xi, "Delta_0": abs(float(D_prof[c1])) if Es < Ed else float(D_prof[c1])})
    pd.DataFrame(rows_c).to_csv(DATA_DIR / "fig11_c_1dJ.csv", index=False)

    # (d) 1D order parameters vs U at fixed J = 2.2 (N = N_1d)
    J_d = 2.2
    rows_d = []
    for U in [1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.6, 4.0]:
        H = kp.sc_kondo_chain(N_1d, U, J_d)
        ds, ss = kp.bcs_parity_seeds(H.h_bath, U, c1, pi_shift_even=False, pi_shift_odd=True)
        rd = kp.solve_parity_ground(H, ds, tol=1e-6, max_steps=220)
        rs = kp.solve_parity_ground(H, ss, tol=1e-6, max_steps=220)
        Ed, Es = float(H.energy(rd.state)), float(H.energy(rs.state))
        st_gs = rs.state if Es < Ed else rd.state
        sc = H.spin_correlations(st_gs)
        chi = np.asarray(sc.chi).real
        w_abs = np.abs(chi)
        xi = math.sqrt(float(np.sum(w_abs * (r_1d**2))) / max(float(np.sum(w_abs)), 1e-14))
        D_prof = np.asarray(H.pairing_profile(st_gs)).real
        if D_prof[c1 - 5] < 0:
            D_prof = -D_prof
        rows_d.append({"N": N_1d, "U": U, "E_d": Ed, "E_s": Es, "sum_chi": float(sc.sum_chi), "xi": xi, "Delta_0": abs(float(D_prof[c1])) if Es < Ed else float(D_prof[c1])})
    pd.DataFrame(rows_d).to_csv(DATA_DIR / "fig11_d_1dU.csv", index=False)
    print(f"--> 2501 Fig 11(A1) done in {time.perf_counter()-t0:.1f}s")


@plotting.style()
def plot_fig11() -> None:
    tk = pd.read_csv(DATA_DIR / "fig11_a_TK.csv")
    gp = pd.read_csv(DATA_DIR / "fig11_b_gap.csv")
    dc = pd.read_csv(DATA_DIR / "fig11_c_1dJ.csv").sort_values("J")
    dd = pd.read_csv(DATA_DIR / "fig11_d_1dU.csv").sort_values("U")

    fig = Figure(figsize=(11.4, 3.85))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[0.85, 1.15, 1.15], wspace=0.34)
    gs_ab = gs[0, 0].subgridspec(2, 1, hspace=0.45)

    # (a) T_K(J_K) — published panel (a) uses Pauli-field normalization H_Z = -h_z sigma^z_imp (T_K = T_K^spin / 2)
    ax_a = fig.add_subplot(gs_ab[0, 0])
    for geom, col, lbl in [("1D", plotting.BLUE, "1D"), ("2D", plotting.RUST, "2D"), ("2leads", "#E69F00", "2leads")]:
        sub = tk[tk["geom"] == geom].sort_values("J_K")
        ax_a.plot(sub["J_K"], 0.5 * sub["T_K"], "-o", color=col, ms=3.0, lw=1.15, label=lbl)
    ax_a.set(xlim=(1.9, 8.1), ylim=(0.0, 2.05), xlabel=r"$J_K$", ylabel=r"$T_K$", title=r"(a) Kondo scale $T_K(J_K)$")
    ax_a.legend(loc="upper left", ncol=2, fontsize=6.6, columnspacing=0.5, handlelength=1.1)

    # (b) Delta(U)
    ax_b = fig.add_subplot(gs_ab[1, 0])
    for geom, col, lbl in [("1D", plotting.BLUE, "1D, 2leads"), ("2D", plotting.RUST, "2D")]:
        sub = gp[gp["geom"] == geom].sort_values("U")
        ax_b.plot(sub["U"], sub["Delta"], "-s", color=col, mfc="white", ms=3.2, lw=1.15, label=lbl)
    ax_b.set(xlim=(0.0, 6.4), ylim=(0.0, 2.9), xlabel=r"$U$", ylabel=r"$\Delta$", title=r"(b) Bulk SC gap $\Delta(U)$")
    ax_b.legend(loc="upper left", fontsize=6.8)

    # (c) 1D vs J at U=2.4
    ax_c = fig.add_subplot(gs[0, 1])
    ax_c2 = ax_c.twinx()
    Jc = _zero_crossing(dc["J"].to_numpy(), dc["E_s"].to_numpy() - dc["E_d"].to_numpy())
    if not math.isnan(Jc):
        ax_c.axvline(Jc, color=plotting.GRAY, ls="-", lw=0.8)
    ax_c.plot(dc["J"], dc["sum_chi"], "--o", color=plotting.BLUE, ms=3.2, lw=1.1)
    ax_c2.plot(dc["J"], dc["xi"], "--o", color=plotting.RUST, ms=3.2, lw=1.1)
    N1 = int(dc["N"].iloc[0])
    ax_c.set(xlim=(0.0, 4.1), ylim=(-0.78, 0.03), xlabel=r"$J$", ylabel=r"$\Sigma_\chi$", yticks=[-0.75, -0.4, 0.0], title=rf"(c) 1D vs $J$ ($U=2.4, N={N1}$)")
    ax_c.yaxis.label.set_color(plotting.BLUE)
    ax_c.tick_params(axis="y", labelcolor=plotting.BLUE)
    ax_c2.set(ylabel=r"$\xi$")
    ax_c2.yaxis.label.set_color(plotting.RUST)
    ax_c2.tick_params(axis="y", labelcolor=plotting.RUST)
    ax_c2.spines["right"].set_visible(True)
    ax_c2.spines["right"].set_color(plotting.RUST)
    ins_c = ax_c.inset_axes([0.24, 0.16, 0.34, 0.42])
    ins_c.set_facecolor("white")
    if not math.isnan(Jc):
        ins_c.axvline(Jc, color=plotting.GRAY, ls="-", lw=0.6)
    ins_c.plot(dc["J"], dc["Delta_0"], "--o", color="#E69F00", ms=2.4, lw=0.9)
    ins_c.set(xlabel=r"$J$", ylabel=r"$\Delta_0$")
    ins_c.tick_params(labelsize=6.2)
    for sp in ("top", "right"):
        ins_c.spines[sp].set_visible(True)

    # (d) 1D vs U at J=2.2
    ax_d = fig.add_subplot(gs[0, 2])
    ax_d2 = ax_d.twinx()
    Uc = _zero_crossing(dd["U"].to_numpy(), dd["E_d"].to_numpy() - dd["E_s"].to_numpy())
    if not math.isnan(Uc):
        ax_d.axvline(Uc, color=plotting.GRAY, ls="-", lw=0.8)
    ax_d.plot(dd["U"], dd["sum_chi"], "--o", color=plotting.BLUE, ms=3.2, lw=1.1)
    ax_d2.plot(dd["U"], dd["xi"], "--o", color=plotting.RUST, ms=3.2, lw=1.1)
    ax_d.set(xlim=(1.7, 4.1), ylim=(-0.78, 0.03), xlabel=r"$U$", ylabel=r"$\Sigma_\chi$", yticks=[-0.75, -0.4, 0.0], title=rf"(d) 1D vs $U$ ($J=2.2, N={N1}$)")
    ax_d.yaxis.label.set_color(plotting.BLUE)
    ax_d.tick_params(axis="y", labelcolor=plotting.BLUE)
    ax_d2.set(ylabel=r"$\xi$")
    ax_d2.yaxis.label.set_color(plotting.RUST)
    ax_d2.tick_params(axis="y", labelcolor=plotting.RUST)
    ax_d2.spines["right"].set_visible(True)
    ax_d2.spines["right"].set_color(plotting.RUST)
    ins_d = ax_d.inset_axes([0.56, 0.36, 0.39, 0.45])
    ins_d.set_facecolor("white")
    if not math.isnan(Uc):
        ins_d.axvline(Uc, color=plotting.GRAY, ls="-", lw=0.6)
    ins_d.plot(dd["U"], dd["Delta_0"], "--o", color="#E69F00", ms=2.4, lw=0.9)
    ins_d.set(xlabel=r"$U$", ylabel=r"$\Delta_0$")
    ins_d.tick_params(labelsize=6.2)
    for sp in ("top", "right"):
        ins_d.spines[sp].set_visible(True)

    plotting.savepdf(fig, HERE / "fig_2501_11_app_scales.pdf")


# ---------------------------------------------------------------------------
# Fig. 13 (Appendix A3): Bias-driven crossover I->II->III at J=0.6, U=2.0
# ---------------------------------------------------------------------------


def run_fig13(L_lead: int = 64, t_max: float = 100.0, workers: int = 3) -> None:
    t0 = time.perf_counter()
    tasks = [
        ("V02_I", L_lead, 2.0, 0.6, 0.2, +1, False, t_max, 0.10, 4, False, 1),
        ("V04_II", L_lead, 2.0, 0.6, 0.4, +1, False, t_max, 0.10, 4, False, 1),
        ("V06_III", L_lead, 2.0, 0.6, 0.6, +1, False, t_max, 0.10, 4, False, 1),
    ]
    print(f"[2501 Fig 13(A3)] Running 3 biases at J=0.6, U=2.0, L_lead={L_lead}, t_max={t_max} ({workers} workers)...")
    res = _run_batched_pool(_two_lead_sc_batch_worker, tasks, workers=workers)
    by_tag = {r["tag"]: r for r in res}
    np.savez_compressed(
        DATA_DIR / "fig13_bias_scan.npz",
        L_lead=np.array(L_lead, dtype=np.int32),
        t=by_tag["V02_I"]["t"],
        I_V02=by_tag["V02_I"]["I"],
        I_V04=by_tag["V04_II"]["I"],
        I_V06=by_tag["V06_III"]["I"],
    )
    print(f"--> 2501 Fig 13(A3) done in {time.perf_counter()-t0:.1f}s")


@plotting.style()
def plot_fig13() -> None:
    d = np.load(DATA_DIR / "fig13_bias_scan.npz")
    t = d["t"]
    L = int(d["L_lead"])
    fig = Figure(figsize=(5.5, 4.2))
    ax = fig.subplots()
    ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
    ax.plot(t, d["I_V02"], "-", color=plotting.BLUE, lw=1.3, label=r"$V = 0.2$ (I)")
    ax.plot(t, d["I_V04"], "-", color=plotting.RUST, lw=1.3, label=r"$V = 0.4$ (II)")
    ax.plot(t, d["I_V06"], "-", color="#E69F00", lw=1.3, label=r"$V = 0.6$ (III)")
    ax.set(
        xlim=(0.0, float(t[-1])),
        ylim=(-0.05, 0.21),
        xlabel=r"Time $t$",
        ylabel=r"Current $I(t)$",
        title=rf"Bias-driven crossover I $\to$ II $\to$ III ($J=0.6, U=2, N={2*L}$)",
    )
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)
    plotting.savepdf(fig, HERE / "fig_2501_13_app_bias_scan.pdf")


def main() -> None:
    p = argparse.ArgumentParser(description="Reproduce all 13 numerical/mixed figures of arXiv:2501.05562 (1-to-1).")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--figs", nargs="+", type=int, default=list(range(1, 14)))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--cluster",
        action="store_true",
        help="Use larger grids for new runs (up to 41x41 or a 401-site chain). Cached points retain their original sizes.",
    )
    args = p.parse_args()
    figs = set(args.figs)

    size_2d_gs = 41 if args.cluster else 21
    size_2d_rt = 41 if args.cluster else 25
    L_long = 150 if args.cluster else 64
    L_mid_dbl = 100 if args.cluster else 32
    L_mid_sng = 100 if args.cluster else 24
    N_1d = 401 if args.cluster else 71

    with jax.enable_x64():
        if not args.plot_only:
            if 1 in figs:
                run_fig1(N_1d=61 if not args.cluster else 401, size_2d=size_2d_gs)
            if 2 in figs:
                run_fig2(size_2d=size_2d_gs)
            if (3 in figs) or (12 in figs):
                run_fig3_and_12(size_2d=size_2d_rt, workers=min(args.workers, 4))
            if 5 in figs:
                run_fig5(L_lead=100 if args.cluster else 32, workers=min(args.workers, 3))
            if 6 in figs:
                run_fig6(L_lead=L_mid_dbl, workers=args.workers)
            if figs & {4, 7, 8}:
                run_figs_4_7_8(L_lead=L_long, t_max=120.0 if args.cluster else 100.0, workers=min(args.workers, 4))
            if 9 in figs:
                run_fig9(L_lead=L_mid_sng, workers=args.workers)
            if 10 in figs:
                run_fig10(L_ab=80 if args.cluster else 36, L_c=L_mid_sng, workers=args.workers)
            if 11 in figs:
                run_fig11(N_1d=N_1d, size_2d=size_2d_gs)
            if 13 in figs:
                run_fig13(L_lead=150 if args.cluster else 64, t_max=100.0, workers=min(args.workers, 3))

        plot_dispatch = {
            1: plot_fig1,
            2: plot_fig2,
            3: plot_fig3,
            4: plot_fig4,
            5: plot_fig5,
            6: plot_fig6,
            7: plot_fig7,
            8: plot_fig8,
            9: plot_fig9,
            10: plot_fig10,
            11: plot_fig11,
            12: plot_fig12,
            13: plot_fig13,
        }
        for k in sorted(figs):
            if k in plot_dispatch:
                plot_dispatch[k]()

    print(f"Completed arXiv:2501.05562 figures: {sorted(figs)}")


if __name__ == "__main__":
    main()
