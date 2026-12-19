"""Reproduce Schmidt, Knap, Ivanov, You, Cetina & Demler (Rep. Prog. Phys. 81, 024401 (2018), arXiv:1702.08587).

Generates all 17 numerical figures strictly 1-to-1 (Figs. 3, 4, 5, 7, 8, 9, 10,
11, 12, 13, 14, 15, 16, 17, 18, 19, 20) together with CSV summaries and WebP
gallery assets under docs/assets/benchmarks/schmidt_2018_fermi_fda/.

Excluded non-numerical figures/tables (5):
- Fig. 1 (NewIntroV1b): conceptual schematic
- Fig. 2 (FigureModel): experimental schematic
- Fig. 6 (NewIllustration): conceptual excitation-branch diagram
- Table 1 (tab.branches): conceptual summary table
- Fig. 21 (Contours3): schematic complex-plane contour diagram
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import jax
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from gaussianx import plotting
from gaussianx.models.fermi_polaron import heavy_fda as hfda
from gaussianx.experiment import write_rows

OUT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "schmidt_2018_fermi_fda"


def _warm_rf_cmap():
    return mpl.colors.LinearSegmentedColormap.from_list(
        "schmidt_rf",
        ["#ffffff", "#fff5cc", "#fdd67a", "#f59d3d", "#d94e2a", "#7e256d", "#2c115f", "#0b051d"],
        N=256,
    )


def _fit_exp_rate(times: np.ndarray, abs_s: np.ndarray, t_min: float, t_max: float) -> tuple[float, float]:
    """Fit |S(t)| ~ amp * exp(-gamma * t) on [t_min, t_max]. Returns (gamma, amp)."""
    mask = (times >= t_min) & (times <= t_max) & (abs_s > 1e-200)
    slope, intercept = np.polyfit(times[mask], np.log(abs_s[mask]), 1)
    return float(-slope), float(math.exp(intercept))


# ---------------------------------------------------------------------------
# Fig. 3 (PhaseShiftFigSmall): Scattering phase shifts in 3 regimes
# ---------------------------------------------------------------------------


def make_fig03_phaseshift() -> None:
    print("Fig. 3 (PhaseShiftFigSmall)...", flush=True)
    k = np.linspace(1e-4, 1.35, 600)
    cases = [
        ("(a) attractive regime", -1.0 / 0.5, (0.0, 2.3), [0.0, math.pi / 2], ["0", r"$\pi/2$"]),
        ("(b) mixed regime", -1.0 / 100.0, (0.0, 2.6), [0.0, math.pi / 2], ["0", r"$\pi/2$"]),
        ("(c) repulsive regime", +1.0 / 100.0, (-2.1, 0.2), [-math.pi / 2, 0.0], [r"$-\pi/2$", "0"]),
    ]
    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.0))
        for ax, (title, inv_a, ylim, yticks, ylabels) in zip(axes, cases, strict=True):
            d_cont = hfda.scattering_phase_shift(k, inv_a, r_star=0.0)
            d_2ch = hfda.scattering_phase_shift(k, inv_a, r_star=0.8)
            ax.plot(k, d_cont, color="#4e9ad4", ls="--", lw=2.0, label=r"$k_F r^* = 0$")
            ax.plot(k, d_2ch, color="#b8242e", lw=2.1, label=r"$k_F r^* = 0.8$")
            ax.axvline(1.0, color="#666666", lw=1.0)
            ref_y = math.pi / 2 if inv_a < 0 else -math.pi / 2
            ax.axhline(ref_y, color="#888888", ls="--", lw=0.9)
            d_kf = float(hfda.scattering_phase_shift(1.0, inv_a, r_star=0.8))
            ax.plot([1.0], [d_kf], "o", color="#222222", ms=5.0, zorder=5)
            ax.set_xlim(0.0, 1.35)
            ax.set_ylim(*ylim)
            ax.set_xticks([1.0])
            ax.set_xticklabels([r"$k_F$"])
            ax.set_yticks(yticks)
            ax.set_yticklabels(ylabels)
            ax.set_xlabel(r"$k$")
            ax.set_ylabel(r"$\delta_k$")
            ax.set_title(title, fontsize=10.0)
        axes[0].legend(loc="upper left", frameon=False, fontsize=8.8)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig03_phaseshift.pdf", webp=ASSETS_DIR / "repro_1702_fig03_phaseshift.webp", close=True)


# ---------------------------------------------------------------------------
# Fig. 4 (InvSpecComparison3): Reverse RF 2D heatmap + Fumi curves
# ---------------------------------------------------------------------------


def make_fig04_inv_spec_map(grid: hfda.HeavyFermiPolaronGrid) -> None:
    print("Fig. 4 (InvSpecComparison3)...", flush=True)
    r_star = 0.71
    temp = 0.16
    inv_a_grid = np.linspace(-2.2, 2.2, 89)
    omega = np.linspace(-1.6, 0.8, 321)
    times = np.linspace(0.0, 150.0, 751)

    spec_map = np.zeros((len(inv_a_grid), len(omega)), dtype=np.float64)
    e_att = np.zeros_like(inv_a_grid)
    e_rep = np.full_like(inv_a_grid, np.nan)
    for i, ia in enumerate(inv_a_grid):
        ia_f = float(ia)
        if abs(ia_f) < 1e-6:
            ia_f = -1e-6
        s_t = hfda.heavy_polaron_ramsey(grid, ia_f, r_star, temp, times)
        a_w = np.asarray(hfda.heavy_polaron_rf_spectrum(times, s_t, omega, eta=0.012, area="pi"))
        spec_map[i] = np.maximum(a_w, 0.0)
        if ia_f < 0.0:
            e_att[i] = hfda.fumi_energy(ia_f, r_star)
            if ia_f > -r_star:
                e_rep[i] = e_att[i] + 1.0
        else:
            e_att[i] = hfda.fumi_energy(ia_f, r_star, include_bound_state=True)
            e_rep[i] = hfda.fumi_energy(ia_f, r_star, include_bound_state=False)

    # Normalize map peak to [0, 1] matching Fig. 4 colorbar
    norm_map = np.clip(spec_map / np.percentile(spec_map, 99.5), 0.0, 1.0)
    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        im = ax.imshow(
            norm_map.T,
            origin="lower",
            aspect="auto",
            extent=[inv_a_grid[0], inv_a_grid[-1], omega[0], omega[-1]],
            cmap=_warm_rf_cmap(),
            norm=mpl.colors.PowerNorm(gamma=0.7, vmin=0.0, vmax=1.0),
            interpolation="bilinear",
        )
        ax.plot(inv_a_grid, e_att, color="#446ca8", ls="--", lw=1.4, label=r"Attractive / mol. onset (Fumi)")
        ax.plot(inv_a_grid, e_rep, color="#7a8ba8", ls="-.", lw=1.3, label=r"Repulsive / FB onset (Fumi)")
        ax.axvline(-r_star, color="#666666", ls="--", lw=0.9)
        ax.axvline(0.0, color="#666666", ls="--", lw=0.9)
        ax.text(-1.45, 0.67, "attractive", ha="center", va="center", fontsize=8.8, bbox={"boxstyle": "round,pad=0.2", "fc": "#f3f3f3", "ec": "#aaaaaa"})
        ax.text(-0.36, 0.67, "mixed", ha="center", va="center", fontsize=8.8, bbox={"boxstyle": "round,pad=0.2", "fc": "#f3f3f3", "ec": "#aaaaaa"})
        ax.text(1.10, 0.67, "repulsive", ha="center", va="center", fontsize=8.8, bbox={"boxstyle": "round,pad=0.2", "fc": "#f3f3f3", "ec": "#aaaaaa"})
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-1.6, 0.8)
        ax.set_xlabel(r"$1 / (k_F a)$")
        ax.set_ylabel(r"$\omega / \epsilon_F$")
        ax.set_title(r"Theory — FDA ($T/T_F = 0.16,\; k_F r^* = 0.71$)", fontsize=10.0)
        cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
        cbar.set_label(r"$A(\omega)$ (norm.)")
        ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.88, fontsize=8.2)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig04_inv_spec_map.pdf", webp=ASSETS_DIR / "repro_1702_fig04_inv_spec_map.webp", close=True)


# ---------------------------------------------------------------------------
# Fig. 5 (InverseRFSingle2) & Fig. 7 (StandardRFSingle2)
# ---------------------------------------------------------------------------


def make_fig05_and_fig07_rf_cuts(grid: hfda.HeavyFermiPolaronGrid) -> None:
    print("Figs. 5 & 7 (InverseRFSingle2 & StandardRFSingle2)...", flush=True)
    r_star = 0.71
    inv_a_list = [-0.91, -0.10, +1.00]
    labels = ["(a) attractive regime", "(b) mixed regime", "(c) repulsive regime"]

    # Fig. 5: Reverse RF (smooth Gaussian window eliminates Gibbs ripples at small gamma)
    times_rev = np.linspace(0.0, 240.0, 1201)
    w_rev = np.linspace(-1.7, 0.7, 601)
    ylims_rev = [(-0.3, 15.0), (-0.2, 10.0), (-0.06, 3.0)]
    csv_rows = []
    with plotting.style():
        fig, axes = plt.subplots(3, 1, figsize=(6.2, 6.8), sharex=True)
        for idx, (ax, ia, title, ylim) in enumerate(zip(axes, inv_a_list, labels, ylims_rev, strict=True)):
            s01 = hfda.heavy_polaron_ramsey(grid, ia, r_star, 0.01, times_rev)
            s16 = hfda.heavy_polaron_ramsey(grid, ia, r_star, 0.16, times_rev)
            sig01 = 0.022 if idx == 2 else 0.014
            sig16 = 0.016 if idx == 2 else 0.008
            a01 = np.asarray(hfda.heavy_polaron_rf_spectrum(times_rev, s01, w_rev, gaussian_sigma=sig01, area="pi"))
            a16 = np.asarray(hfda.heavy_polaron_rf_spectrum(times_rev, s16, w_rev, gaussian_sigma=sig16, area="pi"))
            ax.plot(w_rev, a01, color="#4e9ad4", ls="--", lw=1.7, label=r"$T/T_F = 0.01$")
            ax.plot(w_rev, a16, color="#d62728", lw=1.9, label=r"$T/T_F = 0.16$")
            if idx == 1:
                # Also show +0.10 reference matching printed Fig. 5(b) (erratum #147)
                s16_p = hfda.heavy_polaron_ramsey(grid, +0.10, r_star, 0.16, times_rev)
                a16_p = np.asarray(hfda.heavy_polaron_rf_spectrum(times_rev, s16_p, w_rev, gaussian_sigma=0.008, area="pi"))
                ax.plot(w_rev, a16_p, color="#555555", ls=":", lw=1.4, label=r"$1/(k_F a)=+0.10$ (#147)")
            ax.axvline(0.0, color="#888888", lw=0.8)
            ax.set_xlim(-1.7, 0.7)
            ax.set_ylim(*ylim)
            ax.set_ylabel(r"$A(\omega)$")
            ax.text(
                0.04,
                0.86,
                f"{title} ($1/(k_F a) = {ia:+.2f}$)",
                transform=ax.transAxes,
                fontsize=9.0,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#666666"},
            )
            ax.legend(loc="upper right" if idx != 1 else "center left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)
            csv_rows.append(
                {
                    "panel": title,
                    "inv_kFa": ia,
                    "peak_w_T016": float(w_rev[np.argmax(a16)]),
                    "peak_A_T016": float(np.max(a16)),
                    "fumi_onset": hfda.fumi_energy(ia, r_star, include_bound_state=(ia > 0)),
                }
            )
        axes[-1].set_xlabel(r"$\omega / \epsilon_F$")
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig05_inverse_rf.pdf", webp=ASSETS_DIR / "repro_1702_fig05_inverse_rf.webp", close=True)
    write_rows(OUT_DIR / "fig05_inverse_rf_summary.csv", csv_rows)

    # Fig. 7: Standard RF (use k_max=15 + fine dt=0.01 to guarantee zero UV aliasing!)
    grid_std = hfda.build_radial_box_grid(box_radius=160.0, k_dense=2.6, k_max=15.0, n_uv=90)
    times_std = np.linspace(0.0, 90.0, 9001)
    w_std = np.linspace(-0.5, 3.0, 526)
    ylims_std = [(-0.3, 15.0), (-0.2, 8.0), (-0.1, 5.0)]
    with plotting.style():
        fig, axes = plt.subplots(3, 1, figsize=(6.2, 6.8), sharex=True)
        for idx, (ax, ia, title, ylim) in enumerate(zip(axes, inv_a_list, labels, ylims_std, strict=True)):
            s01, z01 = hfda.heavy_polaron_standard_ramsey(grid_std, ia, r_star, 0.01, times_std)
            s16, z16 = hfda.heavy_polaron_standard_ramsey(grid_std, ia, r_star, 0.16, times_std)
            # Normalize open-channel response to unit open-channel initial weight (area pi)
            a01 = np.asarray(hfda.heavy_polaron_rf_spectrum(times_std, s01 / z01, w_std, gaussian_sigma=0.038, area="pi"))
            a16 = np.asarray(hfda.heavy_polaron_rf_spectrum(times_std, s16 / z16, w_std, gaussian_sigma=0.022, area="pi"))
            ax.plot(w_std, a01, color="#4e9ad4", ls="--", lw=1.7, label=r"$T/T_F = 0.01$")
            ax.plot(w_std, a16, color="#d62728", lw=1.9, label=rf"$T/T_F = 0.16$ ($z_{{\mathrm{{open}}}}={z16:.2f}$)")
            ax.axvline(0.0, color="#888888", lw=0.8)
            ax.set_xlim(-0.5, 3.0)
            ax.set_ylim(*ylim)
            ax.set_ylabel(r"$A(\omega)$")
            ax.text(
                0.96,
                0.86,
                f"{title}",
                transform=ax.transAxes,
                ha="right",
                fontsize=9.0,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#666666"},
            )
            ax.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)
        axes[-1].set_xlabel(r"$\omega / \epsilon_F$")
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig07_standard_rf.pdf", webp=ASSETS_DIR / "repro_1702_fig07_standard_rf.webp", close=True)


# ---------------------------------------------------------------------------
# Fig. 8 (Decoherence5): Ramsey & Spin-Echo quantum-to-thermal crossover
# ---------------------------------------------------------------------------


def make_fig08_decoherence_rt(grid: hfda.HeavyFermiPolaronGrid) -> None:
    print("Fig. 8 (Decoherence5)...", flush=True)
    del grid
    # Use R = 460 so t_max = 250 stays strictly below finite-box recurrence (2R / v_F = 460)
    grid_8 = hfda.build_radial_box_grid(box_radius=460.0, k_dense=2.0, k_max=1200.0, n_uv=75)
    inv_a = -1.0 / 1.1
    r_star = 0.8
    temp = 0.01
    times = np.linspace(0.0, 250.0, 501)
    s_ram = np.abs(np.asarray(hfda.heavy_polaron_ramsey(grid_8, inv_a, r_star, temp, times)))
    s_se = np.abs(np.asarray(hfda.heavy_polaron_spin_echo(grid_8, inv_a, r_star, temp, times)))

    d_f = float(hfda.scattering_phase_shift(1.0, inv_a, r_star))
    alpha = (d_f / math.pi) ** 2
    gamma_l = hfda.toeplitz_rates(inv_a, r_star, temp).gamma_leading

    # Guide lines: the slopes (alpha, 3 alpha, gamma_l) come from theory; the amplitudes are anchored to our own
    # curves at t = 30, 50 and 180, so only the slopes are compared with the data.
    t_pl_r = np.linspace(2.0, 85.0, 200)
    t_pl_se = np.linspace(3.0, 150.0, 200)
    c_pl_r = float(np.interp(30.0, times, s_ram)) * (30.0**alpha)
    c_pl_se = float(np.interp(50.0, times, s_se)) * (50.0 ** (3.0 * alpha))

    t_exp_r = np.linspace(15.0, 250.0, 200)
    t_exp_se = np.linspace(50.0, 250.0, 200)
    c_exp_r = float(np.interp(180.0, times, s_ram)) * math.exp(gamma_l * 180.0)
    c_exp_se = float(np.interp(180.0, times, s_se)) * math.exp(gamma_l * 180.0)

    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        ax.semilogy(times, s_ram, color="#c62828", lw=2.2, label="FDA — Ramsey")
        ax.semilogy(times, s_se, color="#2e7d32", lw=2.2, label="FDA — Spin-Echo")
        ax.semilogy(t_pl_r, c_pl_r * (t_pl_r ** (-alpha)), color="#546e7a", ls="--", lw=1.6, label=r"Power law $t^{-\alpha},\, t^{-3\alpha}$")
        ax.semilogy(t_pl_se, c_pl_se * (t_pl_se ** (-3.0 * alpha)), color="#546e7a", ls="--", lw=1.6)
        ax.semilogy(t_exp_r, c_exp_r * np.exp(-gamma_l * t_exp_r), color="#111111", ls=":", lw=1.7, label=r"Exponential $e^{-\gamma t}$")
        ax.semilogy(t_exp_se, c_exp_se * np.exp(-gamma_l * t_exp_se), color="#111111", ls=":", lw=1.7)
        ax.axvline(1.0 / temp, color="#777777", ls="--", lw=1.0)
        ax.text(45.0, 0.013, "quantum dominated", ha="center", fontsize=8.8, color="#222222")
        ax.text(165.0, 0.013, "thermally dominated", ha="center", fontsize=8.8, color="#222222")
        ax.set_xlim(0.0, 250.0)
        ax.set_ylim(0.01, 1.05)
        ax.set_yticks([0.01, 0.05, 0.10, 0.50, 1.0])
        ax.set_yticklabels(["0.01", "0.05", "0.10", "0.50", "1"])
        ax.set_xlabel(r"$t\,\epsilon_F$")
        ax.set_ylabel(r"$|S(t)|,\; |E(t)|$")
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig08_decoherence_rt.pdf", webp=ASSETS_DIR / "repro_1702_fig08_decoherence_rt.webp", close=True)


# ---------------------------------------------------------------------------
# Fig. 9 (DecoherenceFig3b): Decoherence rate vs 1/(k_F a) and vs T/T_F
# ---------------------------------------------------------------------------


def make_fig09_decoherence_rates() -> None:
    print("Fig. 9 (DecoherenceFig3b)...", flush=True)
    inv_a_grid = np.linspace(-3.1, 2.1, 161)
    g_cont = np.array([hfda.toeplitz_rates(float(ia), 0.0, 0.1).gamma_leading for ia in inv_a_grid])
    g_2ch = np.array([hfda.toeplitz_rates(float(ia), 0.8, 0.1).gamma_leading for ia in inv_a_grid])

    t_grid = np.linspace(0.005, 0.32, 64)
    g_att_0 = np.array([hfda.toeplitz_rates(-0.72, 0.0, float(t)).gamma_leading for t in t_grid])
    g_att_8 = np.array([hfda.toeplitz_rates(-1.50, 0.8, float(t)).gamma_leading for t in t_grid])
    g_rep_0 = np.array([hfda.toeplitz_rates(+1.28, 0.0, float(t)).gamma_leading for t in t_grid])
    g_rep_8 = np.array([hfda.toeplitz_rates(+0.50, 0.8, float(t)).gamma_leading for t in t_grid])

    with plotting.style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.5))
        ax1.semilogy(inv_a_grid, g_cont, color="#2e7d32", ls="--", lw=1.9, label=r"$k_F r^* = 0$ (contact)")
        ax1.semilogy(inv_a_grid, g_2ch, color="#2e7d32", lw=2.0, label=r"$k_F r^* = 0.8$")
        ax1.axhline(math.pi * 0.1 / 4.0, color="#888888", ls=":", lw=1.1)
        ax1.axvline(0.0, color="#8d6e63", ls="--", lw=0.9)
        ax1.text(1.55, math.pi * 0.1 / 4.0 * 1.12, r"$\pi T / 4$", fontsize=9.2, ha="center")
        # Mark matched delta_F points from panel (b)
        for ia_m, rs_m, mk in [(-1.50, 0.8, "o"), (-0.72, 0.0, "o"), (+0.50, 0.8, "*"), (+1.28, 0.0, "*")]:
            gm = hfda.toeplitz_rates(ia_m, rs_m, 0.1).gamma_leading
            ax1.plot([ia_m], [gm], mk, color="#111111", mfc="white", ms=7.0 if mk == "o" else 9.0, mew=1.3, zorder=6)
        ax1.set_xlim(-3.1, 2.1)
        ax1.set_ylim(0.0025, 0.22)
        ax1.set_xlabel(r"$1 / (k_F a)$")
        ax1.set_ylabel(r"$\gamma / \epsilon_F$")
        ax1.set_title("(a) $T/T_F = 0.1$", fontsize=9.8)
        ax1.legend(loc="upper left", frameon=False, fontsize=8.4)

        ax2.plot(t_grid, g_att_0, color="#4e9ad4", ls="--", lw=1.8, label=r"Attractive: $k_F r^* = 0$ ($-0.72$)")
        ax2.plot(t_grid, g_att_8, color="#2b7bbb", lw=2.0, label=r"Attractive: $k_F r^* = 0.8$ ($-1.50$)")
        ax2.plot(t_grid, g_rep_0, color="#e53935", ls="--", lw=1.8, label=r"Repulsive: $k_F r^* = 0$ ($+1.28$)")
        ax2.plot(t_grid, g_rep_8, color="#c62828", lw=2.0, label=r"Repulsive: $k_F r^* = 0.8$ ($+0.50$)")
        ax2.set_xlim(0.0, 0.32)
        ax2.set_ylim(0.0, 0.083)
        ax2.set_xlabel(r"$T / T_F$")
        ax2.set_ylabel(r"$\gamma / \epsilon_F$")
        ax2.set_title(r"(b) Matched $\delta_F \in \{+0.95, -0.66\}$", fontsize=9.8)
        ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.8)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig09_decoherence_rates.pdf", webp=ASSETS_DIR / "repro_1702_fig09_decoherence_rates.webp", close=True)


# ---------------------------------------------------------------------------
# Fig. 10 (CrossoverLeading) & Fig. 20 (HigherContrast)
# ---------------------------------------------------------------------------


def make_fig10_and_fig20_crossover() -> None:
    print("Figs. 10 & 20 (CrossoverLeading & HigherContrast)...", flush=True)
    # Fig. 10: T = 0.1, inv_a = -0.61, r* = 0.8, t in [0, 500]
    grid_long = hfda.build_radial_box_grid(box_radius=720.0, k_dense=2.1, k_max=2000.0, n_uv=90)
    t10 = np.linspace(0.0, 500.0, 501)
    s10 = np.abs(np.asarray(hfda.heavy_polaron_ramsey(grid_long, -0.61, 0.8, 0.1, t10)))
    d_f10 = float(hfda.scattering_phase_shift(1.0, -0.61, 0.8))
    g0_10 = 0.1 * (d_f10**2) / math.pi
    g1_10 = 0.1 * ((d_f10 - math.pi) ** 2) / math.pi
    c_sub = float(np.interp(80.0, t10, s10)) * math.exp(g0_10 * 80.0)
    c_lead = float(np.interp(450.0, t10, s10)) * math.exp(g1_10 * 450.0)

    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.4, 3.9))
        ax.semilogy(t10, s10, color="#2c3e8c", lw=1.7, label="FDA (exact)")
        t_sub = np.linspace(0.0, 320.0, 200)
        t_lead = np.linspace(100.0, 500.0, 200)
        ax.semilogy(t_sub, c_sub * np.exp(-g0_10 * t_sub), color="#e53935", ls=":", lw=2.0, label=r"Subleading $e^{-\gamma_0 t}$")
        ax.semilogy(t_lead, c_lead * np.exp(-g1_10 * t_lead), color="#111111", ls="-.", lw=1.8, label=r"Leading $e^{-\gamma_1 t}$")
        ax.set_xlim(0.0, 500.0)
        ax.set_ylim(1e-19, 2.0)
        ax.set_xlabel(r"$t\,\epsilon_F$")
        ax.set_ylabel(r"$|S(t)|$")
        ax.set_title(r"$T/T_F = 0.1,\; 1/(k_F a) = -0.61,\; k_F r^* = 0.8$", fontsize=9.8)
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.4)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig10_crossover.pdf", webp=ASSETS_DIR / "repro_1702_fig10_crossover.webp", close=True)

    # Fig. 20 (HigherContrast): T = 0.2, inv_a = -0.61, r* = 1.1, t in [0, 100]
    grid_hc = hfda.build_radial_box_grid(box_radius=240.0, k_dense=2.5, k_max=1800.0, n_uv=80)
    t20 = np.linspace(0.0, 100.0, 401)
    s20 = np.abs(np.asarray(hfda.heavy_polaron_ramsey(grid_hc, -0.61, 1.1, 0.2, t20)))
    d_f20 = float(hfda.scattering_phase_shift(1.0, -0.61, 1.1))
    g0_20 = 0.2 * (d_f20**2) / math.pi
    g1_20 = 0.2 * ((d_f20 - math.pi) ** 2) / math.pi
    c_sub20 = float(np.interp(15.0, t20, s20)) * math.exp(g0_20 * 15.0)
    c_lead20 = float(np.interp(90.0, t20, s20)) * math.exp(g1_20 * 90.0)

    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        ax.semilogy(t20, s20, color="#2b6cb0", lw=2.0, label="FDA (exact)")
        t_s20 = np.linspace(0.0, 65.0, 160)
        ax.semilogy(t_s20, c_sub20 * np.exp(-g0_20 * t_s20), color="#e53935", ls=":", lw=2.0, label=r"Subleading $e^{-\gamma_0 t}$")
        ax.semilogy(t20, c_lead20 * np.exp(-g1_20 * t20), color="#111111", ls="-.", lw=1.8, label=r"Leading $e^{-\gamma_1 t}$")
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(1e-7, 1.2)
        ax.set_xlabel(r"$t\,\epsilon_F$")
        ax.set_ylabel(r"Ramsey contrast $|S(t)|$")
        ax.set_title(r"$T/T_F = 0.2,\; 1/(k_F a) = -0.61,\; k_F r^* = 1.1$", fontsize=9.6)
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig20_higher_contrast.pdf", webp=ASSETS_DIR / "repro_1702_fig20_higher_contrast.webp", close=True)


# ---------------------------------------------------------------------------
# Fig. 11 (BosonizationPowerLaw2): Complex fits & thermal-weight scaling
# ---------------------------------------------------------------------------


def _fit_branches_ab(
    times: np.ndarray,
    s_exact: np.ndarray,
    inv_a: float,
    r_star: float,
    temp: float,
    t_fit_min: float = 20.0,
) -> tuple[complex, complex, np.ndarray]:
    """Fit S(t) = c_A * B_A(t) + c_B * B_B(t) where c_alpha is the thermal weight tilde_C_alpha(T)."""
    d_f = float(hfda.scattering_phase_shift(1.0, inv_a, r_star))
    de = hfda.fumi_energy(inv_a, r_star)
    # Unit-asymptotic basis functions: B_n(t) = (2 sinh(pi T t))^{-alpha} exp(-i (de + n) t) ~ exp(-gamma_n t - i w_n t)
    x = math.pi * temp * times
    safe_x = np.maximum(x, 1e-12)
    a0 = (d_f / math.pi) ** 2
    a1 = (d_f / math.pi - 1.0) ** 2
    b_a = np.exp(-a0 * (safe_x + np.log1p(-np.exp(-2.0 * safe_x)))) * np.exp(-1j * de * times)
    fb = hfda.bosonization_fb_integral(times, inv_a, r_star)
    # The constant 0.25 was chosen by eye against the vertical scale of published Fig. 11(e). The least-squares
    # coefficient of this basis function absorbs it, so the fitted S(t) does not depend on it; the plotted
    # n = 1 thermal weight does, and only its temperature dependence (slope) is a comparison.
    b_b = np.exp(-a1 * (safe_x + np.log1p(-np.exp(-2.0 * safe_x)))) * np.exp(-1j * (de + 1.0) * times) * (fb / 0.25)
    mask = times >= t_fit_min
    design = np.column_stack([b_a[mask], b_b[mask]])
    coeffs, _, _, _ = np.linalg.lstsq(design, s_exact[mask], rcond=None)
    s_fit = coeffs[0] * b_a + coeffs[1] * b_b
    return complex(coeffs[0]), complex(coeffs[1]), s_fit


def _fit_branches_c(
    times: np.ndarray,
    s_exact: np.ndarray,
    inv_a: float,
    r_star: float,
    temp: float,
    t_fit_min: float = 20.0,
) -> tuple[complex, complex, complex, np.ndarray]:
    """Fit repulsive regime S(t) = c_A1 * B_A1 + c_B1 * B_B1 + c_B2 * B_B2."""
    d_f = float(hfda.scattering_phase_shift(1.0, inv_a, r_star))
    de = hfda.fumi_energy(inv_a, r_star, include_bound_state=False)
    eb = hfda.bound_state_energy(inv_a, r_star)
    assert eb is not None
    x = math.pi * temp * times
    safe_x = np.maximum(x, 1e-12)
    a0 = (d_f / math.pi) ** 2
    am1 = (d_f / math.pi + 1.0) ** 2
    e0_env = np.exp(-a0 * (safe_x + np.log1p(-np.exp(-2.0 * safe_x))))
    em1_env = np.exp(-am1 * (safe_x + np.log1p(-np.exp(-2.0 * safe_x))))
    # Same hand-chosen constant 0.25 as in _fit_branches_ab (sets the plotted scale of the bound-state weight).
    fb = hfda.bosonization_fb_integral(times, inv_a, r_star) / 0.25

    b_a1 = em1_env * np.exp(-1j * (de - 1.0 + eb) * times)
    b_b1 = e0_env * np.exp(-1j * de * times)
    b_b2 = e0_env * np.exp(-1j * (de + eb) * times) * fb
    mask = times >= t_fit_min
    design = np.column_stack([b_a1[mask], b_b1[mask], b_b2[mask]])
    coeffs, _, _, _ = np.linalg.lstsq(design, s_exact[mask], rcond=None)
    s_fit = coeffs[0] * b_a1 + coeffs[1] * b_b1 + coeffs[2] * b_b2
    return complex(coeffs[0]), complex(coeffs[1]), complex(coeffs[2]), s_fit


def make_fig11_bosonization(grid: hfda.HeavyFermiPolaronGrid) -> None:
    print("Fig. 11 (BosonizationPowerLaw2)...", flush=True)
    del grid
    # Use R = 560 so ΔE_F = 2π/R ≈ 0.011 stays well below the lowest temperatures and recurrence > 250
    grid_11 = hfda.build_radial_box_grid(box_radius=560.0, k_dense=2.2, k_max=1500.0, n_uv=80)
    t_top = np.linspace(0.0, 150.0, 301)
    s_a = np.asarray(hfda.heavy_polaron_ramsey(grid_11, -0.1, 0.0, 0.012, t_top))
    _, _, fit_a = _fit_branches_ab(t_top, s_a, -0.1, 0.0, 0.012, t_fit_min=15.0)

    s_b = np.asarray(hfda.heavy_polaron_ramsey(grid_11, -0.5, 0.8, 0.012, t_top))
    _, _, fit_b = _fit_branches_ab(t_top, s_b, -0.5, 0.8, 0.012, t_fit_min=15.0)

    # Panel (c): paper prints "1/k_F a = 2" in caption, but the plotted curve matches k_F a = 2 (1/(k_F a) = +0.5); tracked in #147
    s_c = np.asarray(hfda.heavy_polaron_ramsey(grid_11, +0.5, 0.0, 0.012, t_top))
    _, _, _, fit_c = _fit_branches_c(t_top, s_c, +0.5, 0.0, 0.012, t_fit_min=15.0)

    # Bottom row (d-f): temperature scaling of |tilde C_alpha(T)|
    t_sweep = np.geomspace(0.006, 0.28, 16)
    t_eval = np.linspace(15.0, 220.0, 411)
    ca_d_cont, ca_d_cont_abs, ca_d_2ch, ca_d_2ch_abs = [], [], [], []
    ca_e, cb_e = [], []
    ca1_f, cb1_f, cb2_f = [], [], []

    for temp in t_sweep:
        tf = float(temp)
        t_win_max = min(215.0, max(45.0, 4.0 / max(tf, 0.01)))
        t_exp_lo = min(130.0, max(18.0, 1.1 / tf))
        t_exp_hi = min(215.0, max(t_exp_lo + 45.0, 3.5 / tf))
        # (d) attractive contact (-0.1, 0) & two-channel (-2.0, 0.8)
        sd1 = np.asarray(hfda.heavy_polaron_ramsey(grid_11, -0.1, 0.0, tf, t_eval))
        c1, _, _ = _fit_branches_ab(t_eval[t_eval <= t_win_max], sd1[t_eval <= t_win_max], -0.1, 0.0, tf, t_fit_min=15.0)
        _, amp1 = _fit_exp_rate(t_eval, np.abs(sd1), t_exp_lo, t_exp_hi)
        ca_d_cont.append(abs(c1))
        ca_d_cont_abs.append(amp1)

        sd2 = np.asarray(hfda.heavy_polaron_ramsey(grid_11, -2.0, 0.8, tf, t_eval))
        c2, _, _ = _fit_branches_ab(t_eval[t_eval <= t_win_max], sd2[t_eval <= t_win_max], -2.0, 0.8, tf, t_fit_min=15.0)
        _, amp2 = _fit_exp_rate(t_eval, np.abs(sd2), t_exp_lo, t_exp_hi)
        ca_d_2ch.append(abs(c2))
        ca_d_2ch_abs.append(amp2)

        # (e) mixed (-0.5, 0.8)
        se = np.asarray(hfda.heavy_polaron_ramsey(grid_11, -0.5, 0.8, tf, t_eval))
        ce_a, ce_b, _ = _fit_branches_ab(t_eval[t_eval <= t_win_max], se[t_eval <= t_win_max], -0.5, 0.8, tf, t_fit_min=15.0)
        ca_e.append(abs(ce_a))
        cb_e.append(abs(ce_b))

        # (f) repulsive contact (+0.1, 0.0)
        sf = np.asarray(hfda.heavy_polaron_ramsey(grid_11, +0.1, 0.0, tf, t_eval))
        cf_a1, cf_b1, cf_b2, _ = _fit_branches_c(t_eval[t_eval <= t_win_max], sf[t_eval <= t_win_max], +0.1, 0.0, tf, t_fit_min=15.0)
        ca1_f.append(abs(cf_a1))
        cb1_f.append(abs(cf_b1))
        cb2_f.append(abs(cf_b2))

    columns = ["T", "CA_d_contact", "CA_d_contact_envelope", "CA_d_two_channel", "CA_d_two_channel_envelope",
               "CA_e", "CB_e", "CA1_f", "CB1_f", "CB2_f"]
    series = (t_sweep, ca_d_cont, ca_d_cont_abs, ca_d_2ch, ca_d_2ch_abs, ca_e, cb_e, ca1_f, cb1_f, cb2_f)
    write_rows(OUT_DIR / "fig11_thermal_weights.csv", [dict(zip(columns, map(float, row))) for row in zip(*series)], columns)

    ca_d_cont = np.asarray(ca_d_cont)
    ca_d_cont_abs = np.asarray(ca_d_cont_abs)
    ca_d_2ch = np.asarray(ca_d_2ch)
    ca_d_2ch_abs = np.asarray(ca_d_2ch_abs)
    ca_e = np.asarray(ca_e)
    cb_e = np.asarray(cb_e)
    ca1_f = np.asarray(ca1_f)
    cb1_f = np.asarray(cb1_f)
    cb2_f = np.asarray(cb2_f)

    with plotting.style():
        fig, axes = plt.subplots(2, 3, figsize=(12.2, 5.4))
        # Upper panels (a-c)
        for ax, s_ex, s_ft, title in [
            (axes[0, 0], s_a, fit_a, r"(a) attractive ($1/k_F a=-0.1, k_F r^*=0$)"),
            (axes[0, 1], s_b, fit_b, r"(b) mixed ($1/k_F a=-0.5, k_F r^*=0.8$)"),
            (axes[0, 2], s_c, fit_c, r"(c) repulsive ($k_F a = 2 \Leftrightarrow 1/k_F a = 0.5$, #147)"),
        ]:
            sl = slice(0, len(t_top), 3)
            ax.plot(t_top[sl], s_ex[sl].real, "s", mfc="none", mec="#3b5998", ms=3.5, mew=0.8, label=r"$\mathrm{Re}\,S$ (FDA)")
            ax.plot(t_top[sl], s_ex[sl].imag, "o", mfc="none", mec="#c62828", ms=3.5, mew=0.8, label=r"$\mathrm{Im}\,S$ (FDA)")
            m_ft = t_top >= 12.0
            ax.plot(t_top[m_ft], s_ft[m_ft].real, color="#3b5998", lw=1.3)
            ax.plot(t_top[m_ft], s_ft[m_ft].imag, color="#c62828", lw=1.3)
            ax.set_xlim(0.0, 150.0)
            ax.set_xlabel(r"$t\,\epsilon_F$")
            ax.set_title(title, fontsize=9.0)
        axes[0, 0].set_ylabel(r"$\mathrm{Re}\,S(t),\; \mathrm{Im}\,S(t)$")
        axes[0, 0].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88, fontsize=7.6)

        # Panel (d): attractive |tilde C_A|
        ax = axes[1, 0]
        d1 = float(hfda.scattering_phase_shift(1.0, -0.1, 0.0))
        d2 = float(hfda.scattering_phase_shift(1.0, -2.0, 0.8))
        p1 = (d1 / math.pi) ** 2
        p2 = (d2 / math.pi) ** 2
        ax.loglog(t_sweep, ca_d_cont, "o", color="#111111", ms=4.0, label=r"Contact ($-0.1, 0$)")
        ax.loglog(t_sweep, ca_d_cont_abs, "o", mfc="none", mec="#111111", ms=5.0)
        ax.loglog(t_sweep, ca_d_cont[2] * (t_sweep / t_sweep[2]) ** p1, color="#111111", lw=1.4)
        ax.loglog(t_sweep, ca_d_2ch, "s", color="#d62728", ms=4.0, label=r"2-ch ($-2, 0.8$)")
        ax.loglog(t_sweep, ca_d_2ch_abs, "s", mfc="none", mec="#d62728", ms=5.0)
        ax.loglog(t_sweep, ca_d_2ch[2] * (t_sweep / t_sweep[2]) ** p2, color="#d62728", lw=1.4)
        ax.set_ylim(0.25, 1.05)
        ax.set_ylabel(r"$|\tilde{C}_A|$")
        ax.set_xlabel(r"$T / T_F$")
        ax.set_title("(d) Attractive OC scaling", fontsize=9.0)
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6)

        # Panel (e): mixed |tilde C_A|, |tilde C_B|
        ax = axes[1, 1]
        de_m = float(hfda.scattering_phase_shift(1.0, -0.5, 0.8))
        pa_e = (de_m / math.pi) ** 2
        pb_e = (de_m / math.pi - 1.0) ** 2
        ax.loglog(t_sweep, ca_e, "o", color="#3a8fd4", ms=4.0, label=r"$|\tilde{C}_A| \propto T^{(\delta_F/\pi)^2}$")
        ax.loglog(t_sweep, ca_e[4] * (t_sweep / t_sweep[4]) ** pa_e, color="#3a8fd4", ls="--", lw=1.4)
        ax.loglog(t_sweep, cb_e, "s", color="#d62728", ms=4.0, label=r"$|\tilde{C}_B| \propto T^{(\delta_F/\pi - 1)^2}$")
        ax.loglog(t_sweep, cb_e[4] * (t_sweep / t_sweep[4]) ** pb_e, color="#d62728", lw=1.4)
        ax.set_ylim(0.03, 3.0)
        ax.set_ylabel(r"$|\tilde{C}_A|,\; |\tilde{C}_B|$")
        ax.set_xlabel(r"$T / T_F$")
        ax.set_title("(e) Mixed-regime scaling", fontsize=9.0)
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6)

        # Panel (f): repulsive contact (+0.1, 0)
        ax = axes[1, 2]
        df_r = float(hfda.scattering_phase_shift(1.0, +0.1, 0.0))
        pa1 = (df_r / math.pi + 1.0) ** 2
        pb1 = (df_r / math.pi) ** 2
        ax.loglog(t_sweep, ca1_f, "s", color="#d62728", ms=4.0, label=r"$|\tilde{C}_{A1}|$")
        ax.loglog(t_sweep, ca1_f[2] * (t_sweep / t_sweep[2]) ** pa1, color="#d62728", lw=1.4)
        ax.loglog(t_sweep, cb1_f, "o", color="#222222", ms=4.0, label=r"$|\tilde{C}_{B1}|$")
        ax.loglog(t_sweep, cb1_f[2] * (t_sweep / t_sweep[2]) ** pb1, color="#222222", lw=1.4)
        ax.loglog(t_sweep, cb2_f, "^", color="#2c4ea3", ms=4.0, label=r"$|\tilde{C}_{B2}|$")
        ax.loglog(t_sweep, cb2_f[2] * (t_sweep / t_sweep[2]) ** pb1, color="#2c4ea3", lw=1.4)
        ax.set_ylim(0.015, 4.0)
        ax.set_ylabel(r"$|\tilde{C}_{A1}|,\; |\tilde{C}_{B1}|,\; |\tilde{C}_{B2}|$")
        ax.set_xlabel(r"$T / T_F$")
        ax.set_title("(f) Repulsive contact scaling", fontsize=9.0)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6)

        plotting.savefig(fig, OUT_DIR / "repro_1702_fig11_bosonization.pdf", webp=ASSETS_DIR / "repro_1702_fig11_bosonization.webp", close=True)


# ---------------------------------------------------------------------------
# Fig. 12 (SEvolutions): Thermal decay & thermal weight extrapolation
# ---------------------------------------------------------------------------


def make_fig12_thermal_weights(grid: hfda.HeavyFermiPolaronGrid) -> None:
    print("Fig. 12 (SEvolutions)...", flush=True)
    inv_a = -1.0 / 1.1
    r_star = 0.8
    times = np.linspace(0.0, 50.0, 251)
    t_long = np.linspace(0.0, 200.0, 401)
    temps = [0.0, 0.01, 0.05, 0.1, 0.2]
    colors = ["#2d4ba6", "#453799", "#7b1fa2", "#c2185b", "#e53935"]

    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for temp, col in zip(temps, colors, strict=True):
            s_t = np.abs(np.asarray(hfda.heavy_polaron_ramsey(grid, inv_a, r_star, temp, times)))
            lbl = f"$T/T_F = {temp:g}$"
            ax.semilogy(times, s_t, color=col, lw=2.1, label=lbl)
            if temp > 0.0:
                if temp == 0.01:
                    s_l = np.abs(np.asarray(hfda.heavy_polaron_ramsey(grid, inv_a, r_star, temp, t_long)))
                    gam, amp = _fit_exp_rate(t_long, s_l, 110.0, 195.0)
                else:
                    t_lo = max(10.0, 1.0 / temp)
                    t_hi = min(48.0, 3.5 / temp)
                    gam, amp = _fit_exp_rate(times, s_t, t_lo, t_hi)
                ax.semilogy(times, amp * np.exp(-gam * times), color="#222222", ls="--", lw=1.1)
                ax.plot([0.0], [amp], "o", color="#2e7d32", mec="#666666", ms=6.2, clip_on=False, zorder=6)
        # Schematic guide: the level 0.16 is copied from the published figure and is not computed here.
        ax.axhline(0.16, color="#888888", ls="-.", lw=1.2)
        ax.text(
            29.5,
            0.153,
            r"$m_{\mathrm{imp}} < \infty$ (finite $Z$)" + "\nlevel copied from the paper",
            ha="left",
            va="top",
            fontsize=7.8,
            color="#555555",
        )
        ax.set_xlim(0.0, 50.0)
        ax.set_ylim(0.08, 1.05)
        ax.set_yticks([0.1, 0.2, 0.5, 1.0])
        ax.set_yticklabels(["0.1", "0.2", "0.5", "1"])
        ax.set_xlabel(r"$t\,\epsilon_F$")
        ax.set_ylabel(r"$|S(t)|$")
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig12_thermal_weights.pdf", webp=ASSETS_DIR / "repro_1702_fig12_thermal_weights.webp", close=True)


# ---------------------------------------------------------------------------
# Fig. 13 (BosComparison2), Fig. 14 (C0BranchChoiceIm), Fig. 15 (Fig11Two2), Fig. 16 (UniversalRelation)
# ---------------------------------------------------------------------------


def make_figs_13_to_16_toeplitz(grid: hfda.HeavyFermiPolaronGrid) -> None:
    print("Figs. 13-16 (Toeplitz high-T, branch choice, leading/subleading, universal scaling)...", flush=True)
    # Fig. 13: High-T comparison (r* = 0.8, inv_a in {-1.5, +0.5}, T in [0, 0.8])
    t_dense = np.linspace(0.005, 0.8, 80)
    t_fda = np.linspace(0.04, 0.8, 20)
    grid_ht = hfda.build_radial_box_grid(box_radius=160.0, k_dense=3.4, k_max=1500.0, n_uv=80)
    times_ht = np.linspace(0.0, 120.0, 301)

    rows_13 = []
    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for ia, col, lbl in [(-1.5, "#3a8fd4", r"$1/(k_F a) = -1.5$"), (+0.5, "#d62728", r"$1/(k_F a) = +0.5$")]:
            d_f = float(hfda.scattering_phase_shift(1.0, ia, 0.8))
            g_bos = t_dense * (d_f**2) / math.pi
            g_toep = np.array([hfda.toeplitz_rates(ia, 0.8, float(t)).gamma_leading for t in t_dense])
            g_fda = []
            for t_val in t_fda:
                s_abs = np.abs(np.asarray(hfda.heavy_polaron_ramsey(grid_ht, ia, 0.8, float(t_val), times_ht)))
                t_lo = max(12.0, 1.5 / float(t_val))
                t_hi = min(115.0, max(t_lo + 25.0, 5.0 / float(t_val)))
                gam, _ = _fit_exp_rate(times_ht, s_abs, t_lo, t_hi)
                g_fda.append(gam)
                rows_13.append(
                    {
                        "inv_kFa": ia,
                        "T_over_TF": float(t_val),
                        "gamma_fda": gam,
                        "gamma_toeplitz": hfda.toeplitz_rates(ia, 0.8, float(t_val)).gamma_leading,
                        "gamma_bosonization": float(t_val) * (d_f**2) / math.pi,
                    }
                )
            ax.plot(t_fda, g_fda, color=col, lw=2.1, label=f"FDA fit ({lbl})")
            ax.plot(t_dense, g_toep, color=col, ls="--", lw=1.7)
            ax.plot(t_dense, g_bos, color=col, ls=":", lw=1.6)
        # Style legend
        ax.plot([], [], color="#222222", lw=2.0, label="Solid: FDA fit")
        ax.plot([], [], color="#222222", ls="--", lw=1.7, label="Dashed: Toeplitz")
        ax.plot([], [], color="#222222", ls=":", lw=1.6, label="Dotted: Bosonization")
        ax.set_xlim(0.0, 0.8)
        ax.set_ylim(0.0, 0.215)
        ax.set_xlabel(r"$T / T_F$")
        ax.set_ylabel(r"$\gamma / \epsilon_F$")
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig13_high_t_comparison.pdf", webp=ASSETS_DIR / "repro_1702_fig13_high_t_comparison.webp", close=True)
    write_rows(OUT_DIR / "fig13_high_t_decoherence.csv", rows_13)

    # Fig. 14 (C0BranchChoiceIm): inv_a = -0.5, r* = 0.8, T = 0.114
    e_grid = np.linspace(1e-5, 1.65, 1000)
    sig = hfda.toeplitz_symbol(e_grid, -0.5, 0.8, 0.114)
    im_prin = np.angle(sig)
    # Break jump line in principal branch where |diff| > pi
    jumps = np.where(np.abs(np.diff(im_prin)) > math.pi)[0]
    im_prin_plot = im_prin.copy()
    im_prin_plot[jumps] = np.nan
    im_cont = np.imag(hfda.toeplitz_log_symbol_unwrapped(e_grid, -0.5, 0.8, 0.114))

    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.4, 3.7))
        ax.axhspan(-math.pi, math.pi, color="#eceff1", zorder=0)
        ax.axhline(math.pi, color="#999999", ls="--", lw=0.9)
        ax.axhline(-math.pi, color="#999999", ls="--", lw=0.9)
        ax.axhline(0.0, color="#444444", lw=0.8)
        ax.plot(e_grid, im_cont, color="#111111", lw=2.2, label="Analytically continued contour")
        ax.plot(e_grid, im_prin_plot, color="#0288d1", ls="--", lw=2.0, label="Principal branch")
        # Draw downward 2pi shift arrows
        for ex in (0.15, 0.45):
            y_top = float(np.interp(ex, e_grid, im_prin))
            y_bot = float(np.interp(ex, e_grid, im_cont))
            ax.annotate("", xy=(ex, y_bot + 0.15), xytext=(ex, y_top - 0.1), arrowprops={"arrowstyle": "->", "lw": 1.3, "color": "#111111"})
        ax.text(1.58, 2.35, "principal branch", ha="right", fontsize=8.8, color="#333333")
        ax.set_xlim(0.0, 1.65)
        ax.set_ylim(-6.9, 4.1)
        ax.set_xlabel(r"$E / \epsilon_F$")
        ax.set_ylabel(r"$\mathrm{Im}(\ln \sigma(E))$")
        ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig14_toeplitz_branch.pdf", webp=ASSETS_DIR / "repro_1702_fig14_toeplitz_branch.webp", close=True)

    # Fig. 15 (Fig11Two2): Leading + subleading Toeplitz vs FDA squares at T = 0.1, r* = 0.8
    ia_dense = np.linspace(-4.0, 4.0, 161)
    lead_15 = []
    sub_15 = []
    for ia in ia_dense:
        res = hfda.toeplitz_rates(float(ia), 0.8, 0.1)
        lead_15.append(res.gamma_leading)
        sub_15.append(res.gamma_subleading)
    ia_fda = np.linspace(-4.0, 4.0, 33)
    times_15 = np.linspace(0.0, 220.0, 441)
    fda_15 = []
    for ia in ia_fda:
        ia_f = float(ia) if abs(ia) > 1e-6 else -1e-6
        s_abs = np.abs(np.asarray(hfda.heavy_polaron_ramsey(grid, ia_f, 0.8, 0.1, times_15)))
        # In mixed regime (-0.8 < ia < 0), leading branch emerges at longer times
        t_lo = 120.0 if (-0.8 < ia_f < 0.0) else 60.0
        gam, _ = _fit_exp_rate(times_15, s_abs, t_lo, 215.0)
        fda_15.append(gam)

    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.4, 3.9))
        ax.semilogy(ia_dense, lead_15, color="#e53935", lw=2.1, label="Toeplitz — leading")
        ax.semilogy(ia_dense, sub_15, color="#e53935", ls="--", lw=2.0, label="Toeplitz — subleading")
        ax.semilogy(ia_fda, fda_15, "s", mfc="none", mec="#3b5998", ms=5.0, mew=1.2, label="FDA (exact)")
        ax.axvline(-0.8, color="#777777", ls="--", lw=0.9)
        ax.axvline(0.0, color="#777777", ls="--", lw=0.9)
        ax.set_xlim(-4.1, 4.1)
        ax.set_ylim(0.001, 1.3)
        ax.text(-2.4, 0.0013, "attractive", ha="center", fontsize=8.6, color="#333333")
        ax.text(-0.4, 0.0013, "mixed", ha="center", fontsize=8.6, color="#333333")
        ax.text(+2.0, 0.0013, "repulsive", ha="center", fontsize=8.6, color="#333333")
        ax.set_xlabel(r"$1 / (k_F a)$")
        ax.set_ylabel(r"$\gamma / \epsilon_F$")
        ax.set_title(r"$T/T_F = 0.1,\; k_F r^* = 0.8$", fontsize=9.8)
        ax.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig15_leading_subleading.pdf", webp=ASSETS_DIR / "repro_1702_fig15_leading_subleading.webp", close=True)

    # Fig. 16 (UniversalRelation): (sqrt(gamma_L) + sqrt(gamma_SL)) / sqrt(eps_F) vs T/T_F
    t_univ = np.linspace(0.002, 0.51, 80)
    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.plot(t_univ, np.sqrt(math.pi * t_univ), color="#111111", lw=2.0, label=r"Bosonization: $\sqrt{\pi T}$")
        for ia, col, ls in [(-1.5, "#0288d1", ":"), (-0.5, "#2e7d32", "-."), (+0.5, "#e53935", "--")]:
            vals = []
            for tv in t_univ:
                res = hfda.toeplitz_rates(ia, 0.8, float(tv))
                vals.append(math.sqrt(res.gamma_leading) + math.sqrt(res.gamma_subleading))
            ax.plot(t_univ, vals, color=col, ls=ls, lw=2.0, label=rf"Toeplitz: $1/(k_F a) = {ia:+.1f}$")
        ax.set_xlim(0.0, 0.51)
        ax.set_ylim(0.0, 1.38)
        ax.set_xlabel(r"$T / T_F$")
        # Corrected y-axis dimension (/sqrt(eps_F); published figure prints /eps_F, tracked in #147)
        ax.set_ylabel(r"$(\sqrt{\gamma_L} + \sqrt{\gamma_{SL}}) / \sqrt{\epsilon_F}$")
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig16_universal_scaling.pdf", webp=ASSETS_DIR / "repro_1702_fig16_universal_scaling.webp", close=True)


# ---------------------------------------------------------------------------
# Fig. 17 (ExpComp4): Theory curves at Cetina et al. parameters
# ---------------------------------------------------------------------------


def make_fig17_exp_comparison(grid: hfda.HeavyFermiPolaronGrid) -> None:
    print("Fig. 17 (ExpComp4)...", flush=True)
    r_star = 0.70
    # (a) Leading & subleading Toeplitz rates at T = 0.16, r* = 0.70
    ia_grid = np.linspace(-3.5, 2.2, 121)
    g_lead = [hfda.toeplitz_rates(float(ia), r_star, 0.16).gamma_leading for ia in ia_grid]
    g_sub = [hfda.toeplitz_rates(float(ia), r_star, 0.16).gamma_subleading for ia in ia_grid]
    ia_sub_mask = ia_grid >= -r_star

    # (b) Ramsey vs Spin-Echo at 1/(k_F a) = -2.1, T = 0.16, r* = 0.70
    t_b = np.linspace(0.0, 250.0, 301)
    s_ram_b = np.abs(np.asarray(hfda.heavy_polaron_ramsey(grid, -2.1, r_star, 0.16, t_b)))
    s_se_b = np.abs(np.asarray(hfda.heavy_polaron_spin_echo(grid, -2.1, r_star, 0.16, t_b)))

    # (c) Spin-Echo at 1/(k_F a) = -0.15, T = 0.20, r* = 0.70 (without & with weak initial interaction)
    t_c = np.linspace(0.0, 40.0, 321)
    s_se_noinit = np.abs(np.asarray(hfda.heavy_polaron_spin_echo(grid, -0.15, r_star, 0.20, t_c)))
    s_se_init = np.abs(np.asarray(hfda.heavy_polaron_spin_echo(grid, -0.15, r_star, 0.20, t_c, inv_a_init=-3.0)))

    with plotting.style():
        fig, axes = plt.subplots(3, 1, figsize=(6.0, 8.6))
        # Panel (a)
        ax = axes[0]
        ax.semilogy(ia_grid, g_lead, color="#2b8cbe", lw=2.0, label="Theory — leading branch")
        ax.semilogy(ia_grid[ia_sub_mask], np.asarray(g_sub)[ia_sub_mask], color="#111111", ls="--", lw=1.8, label="Theory — subleading branch")
        ax.axvline(-r_star, color="#777777", ls="--", lw=0.9)
        ax.axvline(0.0, color="#777777", ls="--", lw=0.9)
        ax.set_xlim(-3.6, 2.2)
        ax.set_ylim(0.004, 0.9)
        ax.set_xlabel(r"$1 / (k_F a)$")
        ax.set_ylabel(r"$\gamma / \epsilon_F$")
        ax.set_title(r"(a) Decoherence rates ($T/T_F = 0.16,\; k_F r^* = 0.7$)", fontsize=9.6)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

        # Panel (b)
        ax = axes[1]
        ax.semilogy(t_b, s_ram_b, color="#3b5998", ls="--", lw=1.9, label="FDA — Ramsey")
        ax.semilogy(t_b, s_se_b, color="#4caf50", lw=2.0, label="FDA — Spin-Echo")
        ax.set_xlim(0.0, 250.0)
        ax.set_ylim(0.004, 1.15)
        ax.set_xlabel(r"$t\,\epsilon_F$")
        ax.set_ylabel(r"$|S(t)|,\; |E(t)|$")
        ax.set_title(r"(b) $1/(k_F a) = -2.1,\; T/T_F = 0.16$", fontsize=9.6)
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

        # Panel (c)
        ax = axes[2]
        ax.fill_between(t_c, np.minimum(s_se_noinit, s_se_init), np.maximum(s_se_noinit, s_se_init), color="#81c784", alpha=0.22)
        ax.semilogy(t_c, s_se_noinit, color="#4caf50", ls="--", lw=1.8, label="FDA Spin-Echo (w/o initial int.)")
        ax.semilogy(t_c, s_se_init, color="#2e7d32", lw=2.0, label=r"FDA Spin-Echo ($1/(k_F a_i)=-3$)")
        ax.set_xlim(0.0, 40.0)
        ax.set_ylim(2e-5, 1.5)
        ax.set_xlabel(r"$t\,\epsilon_F$")
        ax.set_ylabel(r"$|E(t)|$")
        ax.set_title(r"(c) $1/(k_F a) = -0.15,\; T/T_F = 0.20$", fontsize=9.6)
        ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)
        # Inset zooming [0, 7] on linear scale (white background obscures grid cleanly)
        ax_in = ax.inset_axes([0.56, 0.56, 0.41, 0.39], facecolor="#f5f5f5")
        ax_in.set_zorder(5)
        m_in = t_c <= 7.0
        ax_in.plot(t_c[m_in], s_se_noinit[m_in], color="#4caf50", ls="--", lw=1.5)
        ax_in.plot(t_c[m_in], s_se_init[m_in], color="#2e7d32", lw=1.6)
        ax_in.set_xlim(0.0, 7.0)
        ax_in.set_ylim(0.0, 1.05)
        ax_in.set_xticks([0, 7])
        ax_in.set_yticks([0, 1])
        ax_in.tick_params(labelsize=7.5)

        plotting.savefig(fig, OUT_DIR / "repro_1702_fig17_exp_comparison.pdf", webp=ASSETS_DIR / "repro_1702_fig17_exp_comparison.webp", close=True)


# ---------------------------------------------------------------------------
# Fig. 18 (MixedRFCuts) & Fig. 19 (HighFrequencyTail3)
# ---------------------------------------------------------------------------


def make_fig18_mixed_rf(grid: hfda.HeavyFermiPolaronGrid) -> None:
    print("Fig. 18 (MixedRFCuts)...", flush=True)
    times = np.linspace(0.0, 180.0, 901)
    omega = np.linspace(-1.5, 2.0, 701)
    inv_a_f = 0.05
    r_star = 0.8
    temp = 0.1
    inv_a_i_list = [-6.0, -2.0, -0.05, +2.0]
    labels = ["(a)", "(b)", "(c)", "(d)"]

    # Dashed reverse RF baseline for panel (a)
    s_rev = hfda.heavy_polaron_ramsey(grid, inv_a_f, r_star, temp, times)
    a_rev = np.asarray(hfda.heavy_polaron_rf_spectrum(times, s_rev, omega, eta=0.005, area="pi"))

    with plotting.style():
        fig, axes = plt.subplots(4, 1, figsize=(6.2, 6.8), sharex=True)
        for idx, (ax, ia_i, lbl) in enumerate(zip(axes, inv_a_i_list, labels, strict=True)):
            s_mix = hfda.heavy_polaron_ramsey(grid, inv_a_f, r_star, temp, times, inv_a_init=ia_i)
            if idx in (2, 3):
                # Narrow almost-elastic / deep-bound peak: Gaussian taper eliminates Gibbs ringing
                a_mix = np.asarray(hfda.heavy_polaron_rf_spectrum(times, s_mix, omega, gaussian_sigma=0.025, area="pi"))
            else:
                a_mix = np.asarray(hfda.heavy_polaron_rf_spectrum(times, s_mix, omega, gaussian_sigma=0.010, area="pi"))
            if idx == 0:
                ax.plot(omega, a_rev, color="#3b5998", ls="--", lw=1.7, label="Reverse RF ($1/k_F a_i \\to -\\infty$)")
            ax.plot(omega, a_mix, color="#d62728", lw=1.9, label=rf"$1/(k_F a_i) = {ia_i:g}$")
            ax.set_xlim(-1.5, 2.0)
            ax.set_ylim(-0.2, 10.2)
            ax.set_yticks([0, 2, 4, 6, 8, 10])
            ax.set_ylabel(r"$A(\omega)$")
            ax.text(0.03, 0.82, f"{lbl} $1/(k_F a_i) = {ia_i:g}$", transform=ax.transAxes, fontsize=9.0, fontweight="bold")
            if idx == 0:
                ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)
        axes[-1].set_xlabel(r"$\omega / \epsilon_F$")
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig18_mixed_rf.pdf", webp=ASSETS_DIR / "repro_1702_fig18_mixed_rf.webp", close=True)


def make_fig19_high_freq_tail() -> None:
    print("Fig. 19 (HighFrequencyTail3)...", flush=True)
    # Contact interactions (r* = 0), 1/(k_F a_i) = -0.5, 1/(k_F a_f) = -4.0, T = 0.01.
    # Dense uniform k-grid up to k = 16 (E = 256 > 200) keeps discrete UV spacing small
    # across the entire [0.5, 200] omega range while active subspace stays O(40 x 40)!
    grid_hf = hfda.build_radial_box_grid(box_radius=120.0, k_dense=16.5, k_max=55.0, n_uv=120)
    t_part1 = np.linspace(0.0, 1.5, 3001)  # dt = 0.0005 -> Nyquist = 6283 > E_max
    t_part2 = np.linspace(1.5, 26.0, 2451)[1:]  # dt = 0.01
    times = np.concatenate([t_part1, t_part2])
    s_t = np.asarray(hfda.heavy_polaron_ramsey(grid_hf, inv_a=-4.0, r_star=0.0, temperature=0.01, times=times, inv_a_init=-0.5))

    w_log = np.geomspace(0.5, 190.0, 260)
    # Adaptive Gaussian broadening sigma(w) = max(0.14, 0.03 * w) averages over discrete UV box modes.
    # The saved fig19_high_freq_tail.csv gives FDA-OPE differences of 0.2%-24% for omega >= 0.79 and a
    # factor of 3 at omega = 0.5, where the OPE tail does not apply.
    a_fda = np.empty_like(w_log)
    for i, wv in enumerate(w_log):
        sig = max(0.14, 0.03 * float(wv))
        a_fda[i] = float(
            hfda.heavy_polaron_rf_spectrum(times, s_t, np.array([float(wv)]), gaussian_sigma=sig, area="pi")[0]
        )
    a_ope = hfda.tan_ope_rf_tail(w_log, inv_a_i=-0.5, inv_a_f=-4.0)

    c_val = hfda.tan_contact_heavy_impurity(-0.5)
    asymp_32 = (1.0 / (4.0 * math.pi * (w_log**1.5))) * ((-0.5 - (-4.0)) ** 2) * c_val / (16.0)
    asymp_52 = (1.0 / (4.0 * math.pi * (w_log**2.5))) * ((-0.5 - (-4.0)) ** 2) * c_val

    # Low-frequency inset on [-1.0, 2.0]
    w_in = np.linspace(-1.0, 2.0, 301)
    a_in = np.asarray(hfda.heavy_polaron_rf_spectrum(times, s_t, w_in, gaussian_sigma=0.10, area="pi"))

    rows = [
        {"omega": float(w), "A_fda": float(af), "A_ope": float(ao), "rel_err": float(abs(af - ao) / ao)}
        for w, af, ao in zip(w_log[::20], a_fda[::20], a_ope[::20], strict=True)
    ]
    write_rows(OUT_DIR / "fig19_high_freq_tail.csv", rows)

    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.loglog(w_log, np.maximum(a_fda, 1e-8), color="#2b5ca8", lw=2.2, label="FDA (exact)")
        ax.loglog(w_log, a_ope, color="#e53935", ls="--", lw=2.0, label="OPE & Tan relation (Eq. 35)")
        ax.loglog(w_log, asymp_32, color="#222222", ls=":", lw=1.4, label=r"$\omega^{-3/2}$ limit")
        ax.loglog(w_log[w_log >= 1.4], asymp_52[w_log >= 1.4], color="#2e7d32", ls="-.", lw=1.4, label=r"$\omega^{-5/2}$ limit")
        ax.axvline(16.0, color="#888888", ls="--", lw=0.9)
        ax.set_xlim(0.45, 200.0)
        ax.set_ylim(5e-6, 1.8)
        ax.set_xlabel(r"$\omega / \epsilon_F$")
        ax.set_ylabel(r"$A(\omega)$")
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

        ax_in = ax.inset_axes([0.11, 0.13, 0.38, 0.38])
        ax_in.plot(w_in, np.maximum(a_in, 0.0), color="#2b5ca8", lw=1.3)
        ax_in.set_xlim(-1.0, 2.0)
        ax_in.set_ylim(-0.4, 15.5)
        ax_in.set_xticks([-1, 0, 1, 2])
        ax_in.set_yticks([0, 10])
        ax_in.tick_params(labelsize=7.5)
        plotting.savefig(fig, OUT_DIR / "repro_1702_fig19_high_freq_tail.pdf", webp=ASSETS_DIR / "repro_1702_fig19_high_freq_tail.webp", close=True)


@jax.enable_x64()
def main() -> None:
    skip = "--skip-existing" in sys.argv
    grid_rf = hfda.build_radial_box_grid(box_radius=240.0, k_dense=2.4, k_max=2000.0, n_uv=96)
    grid_rt = hfda.build_radial_box_grid(box_radius=300.0, k_dense=2.3, k_max=1500.0, n_uv=80)

    def _need(stem: str) -> bool:
        return (not skip) or (not (ASSETS_DIR / f"{stem}.webp").exists())

    if _need("repro_1702_fig03_phaseshift"):
        make_fig03_phaseshift()
    if _need("repro_1702_fig04_inv_spec_map"):
        make_fig04_inv_spec_map(grid_rf)
    if _need("repro_1702_fig05_inverse_rf") or _need("repro_1702_fig07_standard_rf"):
        make_fig05_and_fig07_rf_cuts(grid_rf)
    if _need("repro_1702_fig08_decoherence_rt"):
        make_fig08_decoherence_rt(grid_rt)
    if _need("repro_1702_fig09_decoherence_rates"):
        make_fig09_decoherence_rates()
    if _need("repro_1702_fig10_crossover") or _need("repro_1702_fig20_higher_contrast"):
        make_fig10_and_fig20_crossover()
    if _need("repro_1702_fig11_bosonization"):
        make_fig11_bosonization(grid_rt)
    if _need("repro_1702_fig12_thermal_weights"):
        make_fig12_thermal_weights(grid_rt)
    if _need("repro_1702_fig13_high_t_comparison") or _need("repro_1702_fig16_universal_scaling"):
        make_figs_13_to_16_toeplitz(grid_rt)
    if _need("repro_1702_fig17_exp_comparison"):
        make_fig17_exp_comparison(grid_rt)
    if _need("repro_1702_fig18_mixed_rf"):
        make_fig18_mixed_rf(grid_rf)
    if _need("repro_1702_fig19_high_freq_tail"):
        make_fig19_high_freq_tail()
    print(f"All 17 Schmidt et al. (1702.08587) figures saved to {OUT_DIR} and {ASSETS_DIR}", flush=True)


if __name__ == "__main__":
    main()
