#!/usr/bin/env python3
"""Benchmark comparison for Mochida & Ashida, Phys. Rev. B 110, 035158 (2024) [arXiv:2404.14148].

Compares all 3 numerical figures of *Cavity-enhanced Kondo effect*:
  - Fig. 2(a–d): Cavity-enhanced Kondo temperature T_K/T_K0, Kondo screening length xi_K/xi_K0,
                 and universal collapse vs. g/T_K0 (N_e = 70 in a,c; N_e = 122 in b,d).
  - Fig. 3(a, b): Kondo-induced virtual photon energy hbar*omega_c*delta_N_ph/(k_B*T_K0)
                  and cavity–electron entanglement entropy S_EE(eta) (N_e = 122).
  - Fig. 4: Variational non-Gaussian state vs. poor person's scaling Eq. (29) (N_e = 70),
            also showing the inferred N_e = 122 scaling with a calibrated horizontal axis.

Caches all computed datasets in `benchmarks/cavity_kondo/data/` and supports `--plot-only`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

import jax
import numpy as np

import gaussianx as ng
from gaussianx.experiment import read_arrays, write_arrays, write_rows
from gaussianx.models import cavity_kondo as ck

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPO_ROOT = ROOT.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "mochida_2024_cavity_kondo"

# Dimension names of the cached arrays: Kondo couplings j and light-matter couplings eta
# (g = eta / sqrt(N_e) shares the eta axis). Arrays left out are scalars.
_J_ETA = ("j_vals", "etas")
DIMS = {
    "fig2a": {"j_vals": ("j_vals",), "etas": ("etas",), "tk_eq9": _J_ETA, "tk_a12": _J_ETA},
    "fig2c_fig4": {"j_vals": ("j_vals",), "etas": ("etas",), "g_vals": ("etas",), "tk_mat": _J_ETA},
    "fig2bd": {
        "j_vals": ("j_vals",),
        "tk0_vals": ("j_vals",),
        "etas": ("etas",),
        "g_vals": ("etas",),
        "xi_over_L": _J_ETA,
        "sum_chi": _J_ETA,
    },
    "fig3": {
        "j_3a": ("j_3a",),
        "tk0_3a": ("j_3a",),
        "etas_3a": ("etas_3a",),
        "g_3a": ("etas_3a",),
        "p2_3a": ("j_3a", "etas_3a"),
        "dNph_over_tk0": ("j_3a", "etas_3a"),
        "j_3b": ("j_3b",),
        "etas_3b": ("etas_3b",),
        "p2_3b": ("j_3b", "etas_3b"),
        "see_3b": ("j_3b", "etas_3b"),
    },
}


# ---------------------------------------------------------------------------
# Stage 1: Fig. 2(a) — T_K(eta)/T_K0 for N_e = 70 (j = 0.6, 0.7, 0.8)
# ---------------------------------------------------------------------------


def compute_fig2a() -> tuple[dict[str, np.ndarray], float]:
    """Compute Fig. 2(a) for both main-text Eq. (13) and Appendix A Eq. (A18) J_{kk'}."""
    t0 = time.perf_counter()
    n_cut, n_shell, N_e = 35, 17, 70
    # The paper prints no ring length L. Each L below is our choice, made per panel to reproduce the published
    # axis range or peak values; see compute_fig3 for the two panels that no single L reproduces.
    L_ring = 90.0  # E_F = 0.746 (chosen to reproduce the published Fig. 2a values at eta = 1 and eta = 3)
    j_vals = np.array([0.6, 0.7, 0.8], dtype=np.float64)
    etas = np.array(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0],
        dtype=np.float64,
    )
    U0, sx = ck.singlet_orbital_seed(n_cut, n_shell, fill_mode="open_above")

    tk_eq9 = np.zeros((len(j_vals), len(etas)), dtype=np.float64)
    tk_a12 = np.zeros((len(j_vals), len(etas)), dtype=np.float64)
    max_mz = 0.0
    max_res = 0.0

    for ij, jv in enumerate(j_vals):
        # Main-text Eq. (9) (J_{kk'} = J_0)
        U_cur = U0
        for ie, ev in enumerate(etas):
            H = ck.CavityKondoHamiltonian.from_ring(
                n_cut, N_e, jv, ev, L=L_ring, sigma_x_imp=sx, include_momentum_exchange=False
            )
            gs = ck.solve_cavity_kondo_ground(H, U_cur, gtol=1e-11, max_steps=600)
            U_cur = gs.value
            sus = ck.extract_kondo_temperature(H, U_cur, gtol=1e-12, max_steps=400)
            tk_eq9[ij, ie] = sus.T_K
            max_mz = max(max_mz, abs(gs.aux["impurity_mz"]))
            max_res = max(max_res, gs.residual)

        # Appendix A Eq. (A12) (J_{kk'} = (1 - 0.5*xi_g^2*(k - k')^2) J_0)
        U_cur = U0
        for ie, ev in enumerate(etas):
            H = ck.CavityKondoHamiltonian.from_ring(
                n_cut, N_e, jv, ev, L=L_ring, sigma_x_imp=sx, include_momentum_exchange=True
            )
            gs = ck.solve_cavity_kondo_ground(H, U_cur, gtol=1e-11, max_steps=600)
            U_cur = gs.value
            sus = ck.extract_kondo_temperature(H, U_cur, gtol=1e-12, max_steps=400)
            tk_a12[ij, ie] = sus.T_K
            max_mz = max(max_mz, abs(gs.aux["impurity_mz"]))
            max_res = max(max_res, gs.residual)

    dt = time.perf_counter() - t0
    data = {
        "j_vals": j_vals,
        "etas": etas,
        "tk_eq9": tk_eq9,
        "tk_a12": tk_a12,
        "L_ring": np.array(L_ring),
        "N_e": np.array(N_e),
        "n_cut": np.array(n_cut),
        "max_mz": np.array(max_mz),
        "max_res": np.array(max_res),
        "wall_s": np.array(dt),
    }
    write_arrays(DATA_DIR / "fig2a.nc", data, DIMS["fig2a"])
    print(f"[Stage 1: Fig. 2a] done in {dt:.2f}s (max |mz|={max_mz:.2e}, max res={max_res:.2e})")
    for ij, jv in enumerate(j_vals):
        r1_a = tk_a12[ij, 10] / tk_a12[ij, 0]
        r3_a = tk_a12[ij, -1] / tk_a12[ij, 0]
        r1_9 = tk_eq9[ij, 10] / tk_eq9[ij, 0]
        r3_9 = tk_eq9[ij, -1] / tk_eq9[ij, 0]
        print(f"  j={jv:.1f}: Eq(A12) eta=1:{r1_a:.5f} eta=3:{r3_a:.5f} | Eq(9) eta=1:{r1_9:.5f} eta=3:{r3_9:.5f}")
    return data, dt


# ---------------------------------------------------------------------------
# Stage 2: Fig. 2(c) & Fig. 4 — Universal T_K/T_K0 vs g/T_K0 (N_e = 70)
# ---------------------------------------------------------------------------


def compute_fig2c_fig4() -> tuple[dict[str, np.ndarray], float]:
    """Compute Fig. 2(c) and Fig. 4 variational curves at N_e = 70, N_lam = 35."""
    t0 = time.perf_counter()
    n_cut, n_shell, N_e = 35, 17, 70
    # Chosen so the g / T_K0 axis spans the published range [0, 0.022] up to eta = 1.4; Fig. 2(a) uses L = 90
    # at the same N_e.
    L_ring = 31.0  # E_F = 6.29
    j_vals = np.array([0.85, 0.90, 0.95, 1.00], dtype=np.float64)
    etas = np.array(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4],
        dtype=np.float64,
    )
    U0, sx = ck.singlet_orbital_seed(n_cut, n_shell, fill_mode="open_above")

    tk_mat = np.zeros((len(j_vals), len(etas)), dtype=np.float64)
    max_mz = 0.0
    max_res = 0.0

    for ij, jv in enumerate(j_vals):
        U_cur = U0
        for ie, ev in enumerate(etas):
            H = ck.CavityKondoHamiltonian.from_ring(
                n_cut, N_e, jv, ev, L=L_ring, sigma_x_imp=sx, include_momentum_exchange=False
            )
            gs = ck.solve_cavity_kondo_ground(H, U_cur, gtol=1e-11, max_steps=600)
            U_cur = gs.value
            sus = ck.extract_kondo_temperature(H, U_cur, gtol=1e-12, max_steps=400)
            tk_mat[ij, ie] = sus.T_K
            max_mz = max(max_mz, abs(gs.aux["impurity_mz"]))
            max_res = max(max_res, gs.residual)

    dt = time.perf_counter() - t0
    g_vals = etas / math.sqrt(N_e)
    data = {
        "j_vals": j_vals,
        "etas": etas,
        "g_vals": g_vals,
        "tk_mat": tk_mat,
        "L_ring": np.array(L_ring),
        "N_e": np.array(N_e),
        "n_cut": np.array(n_cut),
        "max_mz": np.array(max_mz),
        "max_res": np.array(max_res),
        "wall_s": np.array(dt),
    }
    write_arrays(DATA_DIR / "fig2c_fig4.nc", data, DIMS["fig2c_fig4"])
    print(f"[Stage 2: Fig. 2c & Fig. 4] done in {dt:.2f}s (max |mz|={max_mz:.2e}, max res={max_res:.2e})")
    for ij, jv in enumerate(j_vals):
        tk0 = tk_mat[ij, 0]
        print(
            f"  j={jv:.2f}: T_K0={tk0:.4f}, g(1.4)/T_K0={g_vals[-1]/tk0:.5f}, "
            f"T_K(1.0)/T_K0={tk_mat[ij, 10]/tk0:.5f}, T_K(1.4)/T_K0={tk_mat[ij, -1]/tk0:.5f}"
        )
    return data, dt


# ---------------------------------------------------------------------------
# Stage 3: Fig. 2(b) & Fig. 2(d) — Kondo screening length xi_K (N_e = 122)
# ---------------------------------------------------------------------------


def compute_fig2bd() -> tuple[dict[str, np.ndarray], float]:
    """Compute Fig. 2(b) and Fig. 2(d) screening lengths xi_K at N_e = 122, N_lam = 61."""
    t0 = time.perf_counter()
    n_cut, n_shell, N_e = 61, 30, 122
    L_ring = 90.0  # E_F = 2.27 (chosen to reproduce the Fig. 2d and Fig. 3a g / T_K0 axis range)
    j_vals = np.array([0.75, 0.85, 0.90], dtype=np.float64)
    etas = np.array(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8],
        dtype=np.float64,
    )
    U0, sx = ck.singlet_orbital_seed(n_cut, n_shell, fill_mode="open_above")

    xi_over_L = np.zeros((len(j_vals), len(etas)), dtype=np.float64)
    sum_chi = np.zeros((len(j_vals), len(etas)), dtype=np.float64)
    tk0_vals = np.zeros(len(j_vals), dtype=np.float64)
    max_mz = 0.0

    for ij, jv in enumerate(j_vals):
        U_cur = U0
        for ie, ev in enumerate(etas):
            H = ck.CavityKondoHamiltonian.from_ring(
                n_cut, N_e, jv, ev, L=L_ring, sigma_x_imp=sx, include_momentum_exchange=False
            )
            gs = ck.solve_cavity_kondo_ground(H, U_cur, gtol=1e-10, max_steps=600)
            U_cur = gs.value
            max_mz = max(max_mz, abs(gs.aux["impurity_mz"]))
            if ie == 0:
                tk0_vals[ij] = ck.extract_kondo_temperature(H, U_cur, gtol=1e-11, max_steps=400).T_K
            chi_kk = np.asarray(H.momentum_spin_correlations_orbitals(U_cur))
            xi_r, s_val = ck.extract_kondo_length_ratio(chi_kk, f=0.03, n_grid=8001)
            xi_over_L[ij, ie] = xi_r
            sum_chi[ij, ie] = s_val

    dt = time.perf_counter() - t0
    g_vals = etas / math.sqrt(N_e)
    data = {
        "j_vals": j_vals,
        "etas": etas,
        "g_vals": g_vals,
        "xi_over_L": xi_over_L,
        "sum_chi": sum_chi,
        "tk0_vals": tk0_vals,
        "L_ring": np.array(L_ring),
        "N_e": np.array(N_e),
        "n_cut": np.array(n_cut),
        "max_mz": np.array(max_mz),
        "wall_s": np.array(dt),
    }
    write_arrays(DATA_DIR / "fig2bd.nc", data, DIMS["fig2bd"])
    print(f"[Stage 3: Fig. 2b & 2d] done in {dt:.2f}s (max |mz|={max_mz:.2e})")
    for ij, jv in enumerate(j_vals):
        print(
            f"  j={jv:.2f}: T_K0={tk0_vals[ij]:.4f}, xi0/L={xi_over_L[ij, 0]:.5f}, "
            f"sum_chi={sum_chi[ij, 0]:.5f}, xi(1.4)/xi0={xi_over_L[ij, 12]/xi_over_L[ij, 0]:.4f}, "
            f"xi(2.8)/xi0={xi_over_L[ij, -1]/xi_over_L[ij, 0]:.4f}"
        )
    return data, dt


# ---------------------------------------------------------------------------
# Stage 4: Fig. 3(a) & Fig. 3(b) — Virtual photons & S_EE (N_e = 122)
# ---------------------------------------------------------------------------


def compute_fig3() -> tuple[dict[str, np.ndarray], float]:
    """Compute Fig. 3(a) Kondo-induced photon energy and Fig. 3(b) entanglement entropy at N_e = 122."""
    t0 = time.perf_counter()
    n_cut, n_shell, N_e = 61, 30, 122
    # The two panels use different L at the same N_e, each chosen to reproduce that panel's published scale.
    # No single L does both: rescaling the saved data by (2 pi / L)^2, L = 90 gives S_EE peaks 0.103–0.109
    # (published 0.068–0.073), and L = 115 gives Fig. 3(a) end points g / T_K0 = 0.066, 0.059, 0.054
    # (published 0.040, 0.036, 0.033).
    L_3a = 90.0   # E_F = 2.27 (chosen to reproduce the published g / T_K0 range [0, 0.045] for eta <= 1.0)
    L_3b = 115.0  # E_F = 1.39 (chosen to reproduce the published S_EE peaks 0.068–0.073)
    U0, sx = ck.singlet_orbital_seed(n_cut, n_shell, fill_mode="open_above")

    # Fig. 3(a): j = 0.75, 0.80, 0.85 over eta in [0.05, 1.00]
    j_3a = np.array([0.75, 0.80, 0.85], dtype=np.float64)
    etas_3a = np.array(
        [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00],
        dtype=np.float64,
    )
    tk0_3a = np.zeros(len(j_3a), dtype=np.float64)
    p2_3a = np.zeros((len(j_3a), len(etas_3a)), dtype=np.float64)
    dNph_over_tk0 = np.zeros((len(j_3a), len(etas_3a)), dtype=np.float64)

    for ij, jv in enumerate(j_3a):
        H0 = ck.CavityKondoHamiltonian.from_ring(n_cut, N_e, jv, 0.0, L=L_3a, sigma_x_imp=sx)
        gs0 = ck.solve_cavity_kondo_ground(H0, U0, gtol=1e-10, max_steps=600)
        tk0 = ck.extract_kondo_temperature(H0, gs0.value, gtol=1e-11, max_steps=400).T_K
        tk0_3a[ij] = tk0
        U_cur = gs0.value
        for ie, ev in enumerate(etas_3a):
            H = ck.CavityKondoHamiltonian.from_ring(n_cut, N_e, jv, ev, L=L_3a, sigma_x_imp=sx)
            gs = ck.solve_cavity_kondo_ground(H, U_cur, gtol=1e-10, max_steps=600)
            U_cur = gs.value
            p2_3a[ij, ie] = gs.aux["momentum_squared"]
            dNph_over_tk0[ij, ie] = float(ck.kondo_induced_photons(gs.aux["momentum_squared"], ev, N_e)) / tk0

    # Fig. 3(b): j = 0.70, 0.80, 0.90, 1.00 over eta in [0.0, 3.0]
    j_3b = np.array([0.70, 0.80, 0.90, 1.00], dtype=np.float64)
    etas_3b = np.array(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0],
        dtype=np.float64,
    )
    p2_3b = np.zeros((len(j_3b), len(etas_3b)), dtype=np.float64)
    see_3b = np.zeros((len(j_3b), len(etas_3b)), dtype=np.float64)

    for ij, jv in enumerate(j_3b):
        U_cur = U0
        for ie, ev in enumerate(etas_3b):
            H = ck.CavityKondoHamiltonian.from_ring(n_cut, N_e, jv, ev, L=L_3b, sigma_x_imp=sx)
            gs = ck.solve_cavity_kondo_ground(H, U_cur, gtol=1e-10, max_steps=600)
            U_cur = gs.value
            p2_3b[ij, ie] = gs.aux["momentum_squared"]
            see_3b[ij, ie] = float(ck.photon_electron_entanglement(gs.aux["momentum_squared"], ev, N_e))

    dt = time.perf_counter() - t0
    data = {
        "j_3a": j_3a,
        "etas_3a": etas_3a,
        "g_3a": etas_3a / math.sqrt(N_e),
        "tk0_3a": tk0_3a,
        "p2_3a": p2_3a,
        "dNph_over_tk0": dNph_over_tk0,
        "j_3b": j_3b,
        "etas_3b": etas_3b,
        "p2_3b": p2_3b,
        "see_3b": see_3b,
        "L_3a": np.array(L_3a),
        "L_3b": np.array(L_3b),
        "N_e": np.array(N_e),
        "n_cut": np.array(n_cut),
        "wall_s": np.array(dt),
    }
    write_arrays(DATA_DIR / "fig3.nc", data, DIMS["fig3"])
    print(f"[Stage 4: Fig. 3a & 3b] done in {dt:.2f}s")
    for ij, jv in enumerate(j_3a):
        print(
            f"  3a j={jv:.2f}: T_K0={tk0_3a[ij]:.4f}, max g/T_K0={(etas_3a[-1]/math.sqrt(N_e))/tk0_3a[ij]:.5f}, "
            f"peak dNph/T_K0={np.max(dNph_over_tk0[ij]):.4e}, end={dNph_over_tk0[ij, -1]:.4e}"
        )
    for ij, jv in enumerate(j_3b):
        ipk = int(np.argmax(see_3b[ij]))
        print(
            f"  3b j={jv:.2f}: peak S_EE={see_3b[ij, ipk]:.5f} at eta={etas_3b[ipk]:.1f}, "
            f"S_EE(1.0)={see_3b[ij, 10]:.5f}, S_EE(3.0)={see_3b[ij, -1]:.5f}"
        )
    return data, dt


# ---------------------------------------------------------------------------
# CSV export & plotting helpers
# ---------------------------------------------------------------------------


def write_csv_tables(d2a: dict, d2c: dict, d2bd: dict, d3: dict) -> None:
    """Export clean flat CSV tables for archival inspection."""
    write_rows(
        DATA_DIR / "fig2a_tk_eta.csv",
        (
            [
                f"{jv:.2f}",
                f"{ev:.2f}",
                f"{d2a['tk_eq9'][ij, ie] / d2a['tk_eq9'][ij, 0]:.8f}",
                f"{d2a['tk_a12'][ij, ie] / d2a['tk_a12'][ij, 0]:.8f}",
            ]
            for ij, jv in enumerate(d2a["j_vals"])
            for ie, ev in enumerate(d2a["etas"])
        ),
        ["j", "eta", "T_K_over_T_K0_eq9", "T_K_over_T_K0_appA_Jkk"],
    )

    write_rows(
        DATA_DIR / "fig2c_fig4_universal_tk.csv",
        (
            [
                f"{jv:.2f}",
                f"{ev:.2f}",
                f"{d2c['g_vals'][ie] / tk0:.8f}",
                f"{d2c['tk_mat'][ij, ie] / tk0:.8f}",
                f"{float(ck.poor_mans_kondo_temperature(ev, jv, 70.0)):.8f}",
                f"{float(ck.poor_mans_kondo_temperature(ev, jv, 122.0)):.8f}",
            ]
            for ij, jv in enumerate(d2c["j_vals"])
            for tk0 in [float(d2c["tk_mat"][ij, 0])]
            for ie, ev in enumerate(d2c["etas"])
        ),
        ["j", "eta", "g_over_T_K0", "T_K_over_T_K0_ngs", "T_K_over_T_K0_pp_Ne70", "T_K_over_T_K0_pp_Ne122"],
    )

    write_rows(
        DATA_DIR / "fig2bd_kondo_length.csv",
        (
            [
                f"{jv:.2f}",
                f"{ev:.2f}",
                f"{d2bd['g_vals'][ie] / tk0:.8f}",
                f"{d2bd['xi_over_L'][ij, ie]:.8f}",
                f"{d2bd['xi_over_L'][ij, ie] / xi0:.8f}",
                f"{d2bd['sum_chi'][ij, ie]:.8f}",
            ]
            for ij, jv in enumerate(d2bd["j_vals"])
            for tk0, xi0 in [(float(d2bd["tk0_vals"][ij]), float(d2bd["xi_over_L"][ij, 0]))]
            for ie, ev in enumerate(d2bd["etas"])
        ),
        ["j", "eta", "g_over_T_K0", "xi_over_L", "xi_over_xi0", "sum_chi"],
    )

    panel_3a = [
        ["3a", f"{jv:.2f}", f"{ev:.2f}", f"{d3['g_3a'][ie] / tk0:.8f}", f"{d3['dNph_over_tk0'][ij, ie]:.8e}"]
        for ij, jv in enumerate(d3["j_3a"])
        for tk0 in [float(d3["tk0_3a"][ij])]
        for ie, ev in enumerate(d3["etas_3a"])
    ]
    panel_3b = [
        ["3b", f"{jv:.2f}", f"{ev:.2f}", f"{ev:.2f}", f"{d3['see_3b'][ij, ie]:.8f}"]
        for ij, jv in enumerate(d3["j_3b"])
        for ie, ev in enumerate(d3["etas_3b"])
    ]
    write_rows(
        DATA_DIR / "fig3_photons_entanglement.csv",
        panel_3a + panel_3b,
        ["panel", "j", "eta", "x_axis", "y_axis"],
    )


def plot_all(d2a: dict, d2c: dict, d2bd: dict, d3: dict) -> None:
    """Generate publication-grade matched PDFs and WebP assets for Figs. 2, 3, and 4."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    colors4 = [ng.plotting.BLUE, ng.plotting.RUST, ng.plotting.GOLD, ng.plotting.PLUM]
    markers4 = ["s", "o", "^", "D"]
    markers3b = ["o", "^", "D", "v"]

    with ng.plotting.style():
        # ------------------------------------------------------------------
        # Fig. 2 (2x2): (a) T_K/T_K0 vs eta, (b) xi_K/xi_K0 vs eta,
        #               (c) T_K/T_K0 vs g/T_K0, (d) xi_K/xi_K0 vs g/T_K0
        # ------------------------------------------------------------------
        fig2, axes = plt.subplots(2, 2, figsize=(7.6, 5.8))
        ax_a, ax_b = axes[0]
        ax_c, ax_d = axes[1]

        # (a) T_K / T_K0 vs eta (N_e = 70)
        for ij, jv in enumerate(d2a["j_vals"]):
            y_a12 = d2a["tk_a12"][ij] / d2a["tk_a12"][ij, 0]
            y_eq9 = d2a["tk_eq9"][ij] / d2a["tk_eq9"][ij, 0]
            ax_a.plot(
                d2a["etas"],
                y_a12,
                color=colors4[ij],
                marker=markers4[ij],
                markerfacecolor="none",
                markersize=4.0,
                lw=1.1,
                label=rf"$j = {jv:.1f}$",
            )
            ax_a.plot(
                d2a["etas"],
                y_eq9,
                color=colors4[ij],
                ls="--",
                lw=0.85,
                alpha=0.65,
            )
        ax_a.plot([], [], color=ng.plotting.GRAY, ls="--", lw=0.85, label=r"Eq. (13) ($J_{kk'}=J_0$)")
        ax_a.set_xlabel(r"$\eta$")
        ax_a.set_ylabel(r"$T_{\mathrm{K}} / T_{\mathrm{K}0}$")
        ax_a.set_xlim(0.0, 3.05)
        ax_a.set_ylim(1.0, 1.037)
        ax_a.legend(
            loc="upper left",
            frameon=True,
            edgecolor=ng.plotting.GRAY,
            framealpha=0.95,
            fontsize=6.8,
            borderpad=0.35,
            handlelength=1.5,
        )
        ax_a.text(-0.19, 1.02, "(a)", transform=ax_a.transAxes, fontsize=10, fontweight="bold")

        # (b) xi_K / xi_K0 vs eta (N_e = 122)
        for ij, jv in enumerate(d2bd["j_vals"]):
            y_xi = d2bd["xi_over_L"][ij] / d2bd["xi_over_L"][ij, 0]
            ax_b.plot(
                d2bd["etas"],
                y_xi,
                color=colors4[ij],
                marker=markers4[ij],
                markerfacecolor="none",
                markersize=4.0,
                lw=1.1,
                label=rf"$j = {jv:.2f}$",
            )
        ax_b.set_xlabel(r"$\eta$")
        ax_b.set_ylabel(r"$\xi_{\mathrm{K}} / \xi_{\mathrm{K}0}$")
        ax_b.set_xlim(0.0, 3.0)
        ax_b.set_ylim(0.968, 1.002)
        ax_b.legend(loc="upper right", frameon=True, edgecolor=ng.plotting.GRAY, framealpha=0.92, fontsize=7.5)
        ax_b.text(-0.19, 1.02, "(b)", transform=ax_b.transAxes, fontsize=10, fontweight="bold")

        # (c) T_K / T_K0 vs g / T_K0 (N_e = 70, eta <= 1.4)
        for ij, jv in enumerate(d2c["j_vals"]):
            tk0 = float(d2c["tk_mat"][ij, 0])
            ax_c.plot(
                d2c["g_vals"] / tk0,
                d2c["tk_mat"][ij] / tk0,
                color=colors4[ij],
                marker=markers4[ij],
                markerfacecolor="none",
                markersize=4.0,
                lw=1.1,
                label=rf"$j = {jv:.2f}$",
            )
        ax_c.set_xlabel(r"$g / T_{\mathrm{K}0}$")
        ax_c.set_ylabel(r"$T_{\mathrm{K}} / T_{\mathrm{K}0}$")
        ax_c.set_xlim(0.0, 0.0225)
        ax_c.set_ylim(1.0, 1.0145)
        ax_c.legend(loc="upper left", frameon=True, edgecolor=ng.plotting.GRAY, framealpha=0.92, fontsize=7.5)
        ax_c.text(-0.19, 1.02, "(c)", transform=ax_c.transAxes, fontsize=10, fontweight="bold")

        # (d) xi_K / xi_K0 vs g / T_K0 (N_e = 122, eta <= 1.4)
        mask_14 = d2bd["etas"] <= 1.401
        for ij, jv in enumerate(d2bd["j_vals"]):
            tk0 = float(d2bd["tk0_vals"][ij])
            y_xi = d2bd["xi_over_L"][ij, mask_14] / d2bd["xi_over_L"][ij, 0]
            ax_d.plot(
                d2bd["g_vals"][mask_14] / tk0,
                y_xi,
                color=colors4[ij],
                marker=markers4[ij],
                markerfacecolor="none",
                markersize=4.0,
                lw=1.1,
                label=rf"$j = {jv:.2f}$",
            )
        ax_d.set_xlabel(r"$g / T_{\mathrm{K}0}$")
        ax_d.set_ylabel(r"$\xi_{\mathrm{K}} / \xi_{\mathrm{K}0}$")
        ax_d.set_xlim(0.0, 0.060)
        ax_d.set_ylim(0.968, 1.002)
        ax_d.legend(loc="upper right", frameon=True, edgecolor=ng.plotting.GRAY, framealpha=0.92, fontsize=7.5)
        ax_d.text(-0.19, 1.02, "(d)", transform=ax_d.transAxes, fontsize=10, fontweight="bold")

        pdf2 = ROOT / "fig2_cavity_kondo.pdf"
        ng.plotting.savefig(fig2, pdf2, webp=ASSETS_DIR / "repro_2404_fig2.webp", close=True)

        # ------------------------------------------------------------------
        # Fig. 3 (2x1 vertical): (a) hbar*omega_c*delta_N_ph/(k_B*T_K0),
        #                        (b) S_EE vs eta (N_e = 122)
        # ------------------------------------------------------------------
        fig3, (ax3a, ax3b) = plt.subplots(2, 1, figsize=(4.6, 6.4))

        for ij, jv in enumerate(d3["j_3a"]):
            tk0 = float(d3["tk0_3a"][ij])
            ax3a.plot(
                d3["g_3a"] / tk0,
                d3["dNph_over_tk0"][ij],
                color=colors4[ij],
                marker=markers4[ij],
                markerfacecolor="none",
                markersize=4.2,
                lw=1.15,
                label=rf"$j = {jv:.2f}$",
            )
        ax3a.set_xlabel(r"$g / T_{\mathrm{K}0}$")
        ax3a.set_ylabel(r"$\hbar\omega_{\mathrm{c}}\,\delta N_{\mathrm{ph}} / (k_{\mathrm{B}} T_{\mathrm{K}0})$")
        ax3a.set_xlim(0.0, 0.045)
        ax3a.set_ylim(0.0, 6.6e-3)
        sf = ScalarFormatter(useMathText=True)
        sf.set_powerlimits((-3, -3))
        ax3a.yaxis.set_major_formatter(sf)
        ax3a.legend(loc="upper left", frameon=True, edgecolor=ng.plotting.GRAY, framealpha=0.92, fontsize=8.0)
        ax3a.text(-0.18, 1.03, "(a)", transform=ax3a.transAxes, fontsize=10, fontweight="bold")

        for ij, jv in enumerate(d3["j_3b"]):
            ax3b.plot(
                d3["etas_3b"],
                d3["see_3b"][ij],
                color=colors4[ij],
                marker=markers3b[ij],
                markerfacecolor="none",
                markersize=4.2,
                lw=1.15,
                label=rf"$j = {jv:.2f}$",
            )
        ax3b.set_xlabel(r"$\eta$")
        ax3b.set_ylabel(r"$S_{\mathrm{EE}}$")
        ax3b.set_xlim(0.0, 3.05)
        ax3b.set_ylim(0.0, 0.080)
        ax3b.legend(loc="upper right", frameon=True, edgecolor=ng.plotting.GRAY, framealpha=0.92, fontsize=8.0)
        ax3b.text(-0.18, 1.03, "(b)", transform=ax3b.transAxes, fontsize=10, fontweight="bold")

        pdf3 = ROOT / "fig3_photons_entanglement.pdf"
        ng.plotting.savefig(fig3, pdf3, webp=ASSETS_DIR / "repro_2404_fig3.webp", close=True)

        # ------------------------------------------------------------------
        # Fig. 4 (single panel): NGS vs Poor Person's Scaling (N_e = 70)
        # ------------------------------------------------------------------
        fig4, ax4 = plt.subplots(figsize=(5.4, 4.3))
        etas_dense = np.linspace(0.0, 1.45, 200)
        g_dense_70 = etas_dense / math.sqrt(70.0)
        # Poor person's scaling reference D anchored so D * exp(-1 / 1.0) matches variational T_K0(1.0)
        D_pp = float(d2c["tk_mat"][-1, 0]) * math.e

        for ij, jv in enumerate(d2c["j_vals"]):
            tk0 = float(d2c["tk_mat"][ij, 0])
            # Variational NGS (solid + open markers)
            ax4.plot(
                d2c["g_vals"] / tk0,
                d2c["tk_mat"][ij] / tk0,
                color=colors4[ij],
                marker=markers4[ij],
                markerfacecolor="none",
                markersize=4.4,
                lw=1.15,
                label=rf"$j = {jv:.2f}$",
            )
            # Eq. (29) at the caption value N_e = 70 (dashed)
            tk0_pp = D_pp * math.exp(-1.0 / jv)
            y_pp70 = np.asarray(ck.poor_mans_kondo_temperature(etas_dense, jv, 70.0))
            ax4.plot(
                g_dense_70 / tk0_pp,
                y_pp70,
                color=colors4[ij],
                ls="--",
                lw=1.35,
                alpha=0.9,
            )
            # Eq. (29) at the candidate N_e = 122 from the neighboring panels.
            etas_122 = np.linspace(0.0, 1.50, 200)
            y_pp122 = np.asarray(ck.poor_mans_kondo_temperature(etas_122, jv, 122.0))
            # Fix the horizontal scale using the j=1 endpoint for this overlay.
            # See methods/check_reproduction.py for a common calibration test.
            g_122 = etas_122 / math.sqrt(122.0)
            cutoff = g_122[-1] / 0.01891 * math.e
            tk0_122 = cutoff * math.exp(-1.0 / jv)
            ax4.plot(
                g_122 / tk0_122,
                y_pp122,
                color=colors4[ij],
                ls="-.",
                lw=1.45,
                alpha=0.85,
            )

        ax4.set_xlabel(r"$g / T_{\mathrm{K}0}$")
        ax4.set_ylabel(r"$T_{\mathrm{K}} / T_{\mathrm{K}0}$")
        ax4.set_xlim(0.0, 0.022)
        ax4.set_ylim(1.0, 1.0145)
        ax4.legend(
            loc="upper left",
            frameon=True,
            edgecolor=ng.plotting.GRAY,
            framealpha=0.92,
            fontsize=8.0,
        )

        ax4.text(
            0.0018,
            1.0090,
            "non-Gaussian state\n(solid + markers)",
            fontsize=8.2,
            color=ng.plotting.INK,
        )
        ax4.text(
            0.0096,
            1.0124,
            "Eq. (29)\n($N_{\\mathrm{e}} = 70$, dashed)",
            fontsize=7.6,
            color=ng.plotting.INK,
        )
        ax4.text(
            0.0110,
            1.0033,
            "Eq. (29) at $N_{\\mathrm{e}} = 122$\n(dash-dot, inferred)",
            fontsize=7.6,
            color=ng.plotting.INK,
        )

        pdf4 = ROOT / "fig4_poor_mans_scaling.pdf"
        ng.plotting.savefig(fig4, pdf4, webp=ASSETS_DIR / "repro_2404_fig4.webp", close=True)

    print(f"[Plot] Saved PDFs in {ROOT} and WebPs in {ASSETS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Mochida & Ashida (arXiv:2404.14148) Figs. 2–4.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render plots from cached .nc files.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        d2a = read_arrays(DATA_DIR / "fig2a.nc", as_dict=True)
        d2c = read_arrays(DATA_DIR / "fig2c_fig4.nc", as_dict=True)
        d2bd = read_arrays(DATA_DIR / "fig2bd.nc", as_dict=True)
        d3 = read_arrays(DATA_DIR / "fig3.nc", as_dict=True)
        plot_all(d2a, d2c, d2bd, d3)
        return

    with jax.enable_x64():
        t_all = time.perf_counter()
        d2a, dt1 = compute_fig2a()
        d2c, dt2 = compute_fig2c_fig4()
        d2bd, dt3 = compute_fig2bd()
        d3, dt4 = compute_fig3()
        write_csv_tables(d2a, d2c, d2bd, d3)
        t_plot0 = time.perf_counter()
        plot_all(d2a, d2c, d2bd, d3)
        dt_plot = time.perf_counter() - t_plot0
        total_s = time.perf_counter() - t_all

        summary = {
            "paper": "J. Mochida and Y. Ashida, Phys. Rev. B 110, 035158 (2024), arXiv:2404.14148",
            "hardware": f"{platform.machine()} CPU ({jax.default_backend()}), OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'default')}",
            "timings_s": {
                "stage1_fig2a": round(dt1, 2),
                "stage2_fig2c_fig4": round(dt2, 2),
                "stage3_fig2bd": round(dt3, 2),
                "stage4_fig3": round(dt4, 2),
                "plot_and_webp": round(dt_plot, 2),
                "total": round(total_s, 2),
            },
        }
        (DATA_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\n[Done] Total wall time: {total_s:.2f}s")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
