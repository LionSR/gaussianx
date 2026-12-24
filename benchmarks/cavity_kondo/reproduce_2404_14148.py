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
from gaussianx.results import SolveResult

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
# Computation
#
# The paper prints no ring length L. Each L below is our choice, made per panel to reproduce the published
# axis range or peak values; see compute_fig3 for the two panels that no single L reproduces.
# ---------------------------------------------------------------------------


def ground_states(n_cut: int, L: float, j: float, etas: np.ndarray, *, gtol: float, **options) -> list[tuple]:
    """Hamiltonian and ground state for every eta, found from the state before, with N_e = 2 n_cut."""
    state, sigma_x = ck.singlet_orbital_seed(n_cut, n_cut)
    path = []
    for eta in etas:
        H = ck.CavityKondoHamiltonian.from_ring(n_cut, 2 * n_cut, j, eta, L=L, sigma_x_imp=sigma_x, **options)
        found = ck.solve_cavity_kondo_ground(H, state, gtol=gtol, max_steps=600)
        state = found.value
        path.append((H, found))
    return path


def kondo_temperature(H: ck.CavityKondoHamiltonian, found: SolveResult, *, gtol: float) -> float:
    return ck.extract_kondo_temperature(H, found.value, gtol=gtol, max_steps=400).T_K


def largest(paths: list[list[tuple]]) -> dict[str, np.ndarray]:
    """Largest impurity magnetization, which is zero in a singlet, and largest residual gradient."""
    found = [result for path in paths for _, result in path]
    return {
        "max_mz": np.array(max(abs(float(result.aux["impurity_mz"])) for result in found)),
        "max_res": np.array(max(float(result.residual) for result in found)),
    }


def compute_fig2a() -> dict[str, np.ndarray]:
    """T_K(eta) at N_e = 70 for J_kk' = J_0 of Eq. (13), and for the J_kk' of Eq. (A18) in Appendix A."""
    n_cut = 35
    L_ring = 90.0  # E_F = 0.746 (chosen to reproduce the published Fig. 2a values at eta = 1 and eta = 3)
    j_vals = np.array([0.6, 0.7, 0.8])
    etas = np.array(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0]
    )
    eq9, a12 = (
        [ground_states(n_cut, L_ring, j, etas, gtol=1e-11, include_momentum_exchange=flag) for j in j_vals]
        for flag in (False, True)
    )
    tk_eq9, tk_a12 = (
        np.array([[kondo_temperature(*point, gtol=1e-12) for point in path] for path in paths]) for paths in (eq9, a12)
    )
    for j, tk_9, tk_12 in zip(j_vals, tk_eq9, tk_a12):
        ratios = [f"{name}: {tk[10] / tk[0]:.5f}, {tk[-1] / tk[0]:.5f}" for name, tk in (("A18", tk_12), ("13", tk_9))]
        print(f"  j={j:.1f}: T_K/T_K0 at eta = 1 and 3, Eq. " + " | Eq. ".join(ratios))
    return {
        "j_vals": j_vals,
        "etas": etas,
        "tk_eq9": tk_eq9,
        "tk_a12": tk_a12,
        "L_ring": np.array(L_ring),
        "N_e": np.array(2 * n_cut),
        "n_cut": np.array(n_cut),
    } | largest(eq9 + a12)


def compute_fig2c_fig4() -> dict[str, np.ndarray]:
    """Universal curve T_K / T_K0 over g / T_K0 at N_e = 70."""
    n_cut = 35
    # Chosen so the g / T_K0 axis spans the published range [0, 0.022] up to eta = 1.4; Fig. 2(a) uses L = 90
    # at the same N_e.
    L_ring = 31.0  # E_F = 6.29
    j_vals = np.array([0.85, 0.90, 0.95, 1.00])
    etas = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4])
    g_vals = etas / math.sqrt(2 * n_cut)
    paths = [ground_states(n_cut, L_ring, j, etas, gtol=1e-11) for j in j_vals]
    tk_mat = np.array([[kondo_temperature(*point, gtol=1e-12) for point in path] for path in paths])
    for j, tk in zip(j_vals, tk_mat):
        print(
            f"  j={j:.2f}: T_K0={tk[0]:.4f}, g(1.4)/T_K0={g_vals[-1] / tk[0]:.5f}, "
            f"T_K(1.0)/T_K0={tk[10] / tk[0]:.5f}, T_K(1.4)/T_K0={tk[-1] / tk[0]:.5f}"
        )
    return {
        "j_vals": j_vals,
        "etas": etas,
        "g_vals": g_vals,
        "tk_mat": tk_mat,
        "L_ring": np.array(L_ring),
        "N_e": np.array(2 * n_cut),
        "n_cut": np.array(n_cut),
    } | largest(paths)


def compute_fig2bd() -> dict[str, np.ndarray]:
    """Kondo screening length xi_K at N_e = 122."""
    n_cut = 61
    L_ring = 90.0  # E_F = 2.27 (chosen to reproduce the Fig. 2d and Fig. 3a g / T_K0 axis range)
    j_vals = np.array([0.75, 0.85, 0.90])
    etas = np.array(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8]
    )
    paths = [ground_states(n_cut, L_ring, j, etas, gtol=1e-10) for j in j_vals]
    tk0_vals = np.array([kondo_temperature(*path[0], gtol=1e-11) for path in paths])
    lengths = [
        [
            ck.extract_kondo_length_ratio(H.momentum_spin_correlations(found.value), f=0.03, n_grid=8001)
            for H, found in path
        ]
        for path in paths
    ]
    xi_over_L, sum_chi = np.moveaxis(np.array(lengths), -1, 0)
    for j, tk0, xi, total in zip(j_vals, tk0_vals, xi_over_L, sum_chi):
        print(
            f"  j={j:.2f}: T_K0={tk0:.4f}, xi0/L={xi[0]:.5f}, sum_chi={total[0]:.5f}, "
            f"xi(1.4)/xi0={xi[12] / xi[0]:.4f}, xi(2.8)/xi0={xi[-1] / xi[0]:.4f}"
        )
    return {
        "j_vals": j_vals,
        "etas": etas,
        "g_vals": etas / math.sqrt(2 * n_cut),
        "xi_over_L": xi_over_L,
        "sum_chi": sum_chi,
        "tk0_vals": tk0_vals,
        "L_ring": np.array(L_ring),
        "N_e": np.array(2 * n_cut),
        "n_cut": np.array(n_cut),
        "max_mz": largest(paths)["max_mz"],
    }


def compute_fig3() -> dict[str, np.ndarray]:
    """Energy of the photons induced by the Kondo effect, and entanglement entropy, at N_e = 122."""
    n_cut, N_e = 61, 122
    # The two panels use different L at the same N_e, each chosen to reproduce that panel's published scale.
    # No single L does both: rescaling the saved data by (2 pi / L)^2, L = 90 gives S_EE peaks 0.103–0.109
    # (published 0.068–0.073), and L = 115 gives Fig. 3(a) end points g / T_K0 = 0.066, 0.059, 0.054
    # (published 0.040, 0.036, 0.033).
    L_3a = 90.0  # E_F = 2.27 (chosen to reproduce the published g / T_K0 range [0, 0.045] for eta <= 1.0)
    L_3b = 115.0  # E_F = 1.39 (chosen to reproduce the published S_EE peaks 0.068–0.073)

    def momentum_squared(paths):
        return np.array([[float(found.aux["momentum_squared"]) for _, found in path] for path in paths])

    j_3a = np.array([0.75, 0.80, 0.85])
    etas_3a = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    paths = [ground_states(n_cut, L_3a, j, [0.0, *etas_3a], gtol=1e-10) for j in j_3a]
    tk0_3a = np.array([kondo_temperature(*path[0], gtol=1e-11) for path in paths])
    p2_3a = momentum_squared(paths)[:, 1:]
    dNph_over_tk0 = np.asarray(ck.kondo_induced_photons(p2_3a, etas_3a, N_e)) / tk0_3a[:, None]
    g_3a = etas_3a / math.sqrt(N_e)
    for j, tk0, photons in zip(j_3a, tk0_3a, dNph_over_tk0):
        print(
            f"  3a j={j:.2f}: T_K0={tk0:.4f}, max g/T_K0={g_3a[-1] / tk0:.5f}, "
            f"peak dNph/T_K0={photons.max():.4e}, end={photons[-1]:.4e}"
        )

    j_3b = np.array([0.70, 0.80, 0.90, 1.00])
    etas_3b = np.array(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0]
    )
    p2_3b = momentum_squared([ground_states(n_cut, L_3b, j, etas_3b, gtol=1e-10) for j in j_3b])
    see_3b = np.asarray(ck.photon_electron_entanglement(p2_3b, etas_3b, N_e))
    for j, entropy in zip(j_3b, see_3b):
        peak = int(np.argmax(entropy))
        print(
            f"  3b j={j:.2f}: peak S_EE={entropy[peak]:.5f} at eta={etas_3b[peak]:.1f}, "
            f"S_EE(1.0)={entropy[10]:.5f}, S_EE(3.0)={entropy[-1]:.5f}"
        )
    return {
        "j_3a": j_3a,
        "etas_3a": etas_3a,
        "g_3a": g_3a,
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
    }


STAGES = {
    "fig2a": compute_fig2a,
    "fig2c_fig4": compute_fig2c_fig4,
    "fig2bd": compute_fig2bd,
    "fig3": compute_fig3,
}


def compute(name: str) -> dict[str, np.ndarray]:
    """Compute and store the data of one stage, with its wall time."""
    print(f"[{name}]")
    t0 = time.perf_counter()
    data = STAGES[name]()
    data["wall_s"] = np.array(time.perf_counter() - t0)
    write_arrays(DATA_DIR / f"{name}.nc", data, DIMS[name])
    print(f"  done in {data['wall_s']:.2f}s")
    return data


# ---------------------------------------------------------------------------
# Tables and figures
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


COLORS = (ng.plotting.BLUE, ng.plotting.RUST, ng.plotting.GOLD, ng.plotting.PLUM)
MARKERS = ("s", "o", "^", "D")


def _curve(ax, i, j, x, y, *, markers=MARKERS, label=r"$j = {:.2f}$", markersize=4.0, lw=1.1) -> None:
    """Curve with open markers of the coupling `j`, the number `i` in its panel."""
    ax.plot(
        x, y, color=COLORS[i], marker=markers[i], markerfacecolor="none", markersize=markersize, lw=lw,
        label=label.format(j),
    )


def _axes(ax, xlabel, ylabel, xlim, ylim, *, letter=None, at=(-0.19, 1.02), **legend) -> None:
    """Labels, limits, legend and panel letter."""
    ax.set(xlabel=xlabel, ylabel=ylabel, xlim=xlim, ylim=ylim)
    ax.legend(**dict(frameon=True, edgecolor=ng.plotting.GRAY, framealpha=0.92) | legend)
    if letter is not None:
        ax.text(*at, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")


def plot_all(d2a: dict, d2c: dict, d2bd: dict, d3: dict) -> None:
    """Draw Figs. 2, 3 and 4 as PDF files and as WebP files for the website."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    eta, g = r"$\eta$", r"$g / T_{\mathrm{K}0}$"
    temperature, length = r"$T_{\mathrm{K}} / T_{\mathrm{K}0}$", r"$\xi_{\mathrm{K}} / \xi_{\mathrm{K}0}$"
    tk_c = d2c["tk_mat"][:, 0]
    xi = d2bd["xi_over_L"] / d2bd["xi_over_L"][:, :1]

    with ng.plotting.style():
        # Fig. 2, at N_e = 70 on the left and at N_e = 122 on the right
        fig2, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(2, 2, figsize=(7.6, 5.8))
        a12, eq9 = (d2a[name] / d2a[name][:, :1] for name in ("tk_a12", "tk_eq9"))
        for i, j in enumerate(d2a["j_vals"]):
            _curve(ax_a, i, j, d2a["etas"], a12[i], label=r"$j = {:.1f}$")
            ax_a.plot(d2a["etas"], eq9[i], color=COLORS[i], ls="--", lw=0.85, alpha=0.65)
        ax_a.plot([], [], color=ng.plotting.GRAY, ls="--", lw=0.85, label=r"Eq. (13) ($J_{kk'}=J_0$)")
        _axes(
            ax_a, eta, temperature, (0.0, 3.05), (1.0, 1.037), letter="(a)",
            loc="upper left", framealpha=0.95, fontsize=6.8, borderpad=0.35, handlelength=1.5,
        )
        shown = d2bd["etas"] <= 1.401
        for i, j in enumerate(d2bd["j_vals"]):
            _curve(ax_b, i, j, d2bd["etas"], xi[i])
            _curve(ax_d, i, j, d2bd["g_vals"][shown] / d2bd["tk0_vals"][i], xi[i, shown])
        _axes(ax_b, eta, length, (0.0, 3.0), (0.968, 1.002), letter="(b)", loc="upper right", fontsize=7.5)
        for i, j in enumerate(d2c["j_vals"]):
            _curve(ax_c, i, j, d2c["g_vals"] / tk_c[i], d2c["tk_mat"][i] / tk_c[i])
        _axes(ax_c, g, temperature, (0.0, 0.0225), (1.0, 1.0145), letter="(c)", loc="upper left", fontsize=7.5)
        _axes(ax_d, g, length, (0.0, 0.060), (0.968, 1.002), letter="(d)", loc="upper right", fontsize=7.5)
        ng.plotting.savefig(fig2, ROOT / "fig2_cavity_kondo.pdf", webp=ASSETS_DIR / "repro_2404_fig2.webp", close=True)

        # Fig. 3, at N_e = 122
        fig3, (ax3a, ax3b) = plt.subplots(2, 1, figsize=(4.6, 6.4))
        photons = r"$\hbar\omega_{\mathrm{c}}\,\delta N_{\mathrm{ph}} / (k_{\mathrm{B}} T_{\mathrm{K}0})$"
        panel, line = dict(at=(-0.18, 1.03), fontsize=8.0), dict(markersize=4.2, lw=1.15)
        for i, j in enumerate(d3["j_3a"]):
            _curve(ax3a, i, j, d3["g_3a"] / d3["tk0_3a"][i], d3["dNph_over_tk0"][i], **line)
        _axes(ax3a, g, photons, (0.0, 0.045), (0.0, 6.6e-3), letter="(a)", loc="upper left", **panel)
        sf = ScalarFormatter(useMathText=True)
        sf.set_powerlimits((-3, -3))
        ax3a.yaxis.set_major_formatter(sf)
        for i, j in enumerate(d3["j_3b"]):
            _curve(ax3b, i, j, d3["etas_3b"], d3["see_3b"][i], markers=("o", "^", "D", "v"), **line)
        _axes(ax3b, eta, r"$S_{\mathrm{EE}}$", (0.0, 3.05), (0.0, 0.080), letter="(b)", loc="upper right", **panel)
        ng.plotting.savefig(
            fig3, ROOT / "fig3_photons_entanglement.pdf", webp=ASSETS_DIR / "repro_2404_fig3.webp", close=True
        )

        # Fig. 4: variational states and poor person's scaling, Eq. (29)
        fig4, ax4 = plt.subplots(figsize=(5.4, 4.3))
        # The cutoff D of the scaling at N_e = 70 is chosen so that D exp(-1 / j) is the variational T_K0 at j = 1.
        # The dash-dotted curves use the N_e = 122 of the neighboring panels instead. Their horizontal scale is
        # fixed by the end point at j = 1; see methods/check_reproduction.py for a common calibration test.
        etas_70, etas_122 = np.linspace(0.0, 1.45, 200), np.linspace(0.0, 1.50, 200)
        g_70, g_122 = etas_70 / math.sqrt(70.0), etas_122 / math.sqrt(122.0)
        cutoff_70, cutoff_122 = float(tk_c[-1]) * math.e, g_122[-1] / 0.01891 * math.e
        for i, j in enumerate(d2c["j_vals"]):
            _curve(ax4, i, j, d2c["g_vals"] / tk_c[i], d2c["tk_mat"][i] / tk_c[i], markersize=4.4, lw=1.15)
            for etas, g_vals, N_e, cutoff, line in (
                (etas_70, g_70, 70.0, cutoff_70, dict(ls="--", lw=1.35, alpha=0.9)),
                (etas_122, g_122, 122.0, cutoff_122, dict(ls="-.", lw=1.45, alpha=0.85)),
            ):
                scaling = np.asarray(ck.poor_mans_kondo_temperature(etas, j, N_e))
                ax4.plot(g_vals / (cutoff * math.exp(-1.0 / j)), scaling, color=COLORS[i], **line)
        _axes(ax4, g, temperature, (0.0, 0.022), (1.0, 1.0145), loc="upper left", fontsize=8.0)
        for x, y, text, size in (
            (0.0018, 1.0090, "non-Gaussian state\n(solid + markers)", 8.2),
            (0.0096, 1.0124, "Eq. (29)\n($N_{\\mathrm{e}} = 70$, dashed)", 7.6),
            (0.0110, 1.0033, "Eq. (29) at $N_{\\mathrm{e}} = 122$\n(dash-dot, inferred)", 7.6),
        ):
            ax4.text(x, y, text, fontsize=size, color=ng.plotting.INK)
        ng.plotting.savefig(
            fig4, ROOT / "fig4_poor_mans_scaling.pdf", webp=ASSETS_DIR / "repro_2404_fig4.webp", close=True
        )

    print(f"[Plot] Saved PDFs in {ROOT} and WebPs in {ASSETS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Mochida & Ashida (arXiv:2404.14148) Figs. 2–4.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render plots from cached .nc files.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        plot_all(*(read_arrays(DATA_DIR / f"{name}.nc", as_dict=True) for name in STAGES))
        return

    with jax.enable_x64():
        t_all = time.perf_counter()
        data = [compute(name) for name in STAGES]
        write_csv_tables(*data)
        t_plot = time.perf_counter()
        plot_all(*data)
        t_end = time.perf_counter()

    summary = {
        "paper": "J. Mochida and Y. Ashida, Phys. Rev. B 110, 035158 (2024), arXiv:2404.14148",
        "hardware": f"{platform.machine()} CPU ({jax.default_backend()}), "
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'default')}",
        "timings_s": {
            f"stage{i}_{name}": round(float(d["wall_s"]), 2) for i, (name, d) in enumerate(zip(STAGES, data), start=1)
        }
        | {"plot_and_webp": round(t_end - t_plot, 2), "total": round(t_end - t_all, 2)},
    }
    (DATA_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
