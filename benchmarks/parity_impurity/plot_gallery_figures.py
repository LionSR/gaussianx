"""Generate spacious, 1-to-1 gallery WebP figures for the Impurities benchmark docs.

Reads saved CSV/NPZ benchmark outputs in ``benchmarks/parity_impurity/`` and renders
every split comparison figure cleanly using ``gaussianx.plotting`` and
``docs.scripts.render_figure.render_figure_to_webp`` (dpi=220, max_width=1400).

Usage:
    PYTHONPATH=src:. .venv/bin/python benchmarks/parity_impurity/plot_gallery_figures.py
"""

from __future__ import annotations

import csv
import math
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting
from gaussianx.models import kondo_parity as kp

DATA_DIR = Path(__file__).resolve().parent
REPO_ROOT = DATA_DIR.parents[1]
ASSETS_ROOT = REPO_ROOT / "docs" / "assets" / "benchmarks"

WEI_DIR = ASSETS_ROOT / "wei_2025_sc_kondo"
ASHIDA_DIR = ASSETS_ROOT / "ashida_2018_kondo"
SHI_DIR = ASSETS_ROOT / "shi_2019_anderson_holstein"

TEAL = "#2A8C82"
GOLD = "#C48B28"
PLUM = "#6A3D9A"
BROWN = "#9A6324"


def _load_csv(name: str) -> list[dict[str, str]]:
    with (DATA_DIR / name).open("r", newline="") as f:
        return list(csv.DictReader(f))


def _col(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows], dtype=np.float64)


def _save_webp(fig: plt.Figure, dst: Path) -> Path:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_pdf = Path(tmpdir) / "figure.pdf"
        plotting.savepdf(fig, tmp_pdf)
        plt.close(fig)
        out = render_figure_to_webp(tmp_pdf, dst, dpi=220, max_width=1400, trim=True)
    return out


# ============================================================================
# Page 1: wei_2025_sc_kondo (8 figures)
# ============================================================================


def render_wei_figures() -> list[Path]:
    outputs: list[Path] = []
    rows3 = _load_csv("fig3_sc_kondo_ysr.csv")
    rows5 = _load_csv("fig5_2d_sc_kondo.csv")
    z5 = dict(np.load(DATA_DIR / "fig5_2d_sc_kondo_maps.npz"))
    z6 = dict(np.load(DATA_DIR / "fig6_two_lead_transport_data.npz"))

    ysr = [r for r in rows3 if r["panel"] == "ysr_scan"]
    bnd = [r for r in rows3 if r["panel"] == "phase_boundary"]
    prof = [r for r in rows3 if r["panel"] == "profile_1d"]
    twol = [r for r in rows3 if r["panel"] == "two_lead"]
    scan2d = sorted(
        [r for r in rows5 if r["record"] == "scan"],
        key=lambda r: float(r["J"]),
    )

    # ------------------------------------------------------------------
    # Wei Fig. 1 — 1D & 2D YSR singlet-doublet transition (2501 Fig. 1)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))

        # (a) 1D YSR transition
        ax1.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.8)
        u_vals = sorted({float(r["U"]) for r in ysr})
        colors_u = ["#6BAED6", "#3182BD", "#176597", "#08306B"]
        for idx, uv in enumerate(u_vals):
            sub = [r for r in ysr if abs(float(r["U"]) - uv) < 1e-9]
            js = _col(sub, "J")
            de = _col(sub, "dE_over_Delta")
            ax1.plot(
                js,
                de,
                "-o",
                color=colors_u[idx % len(colors_u)],
                ms=3.6,
                mfc="white",
                lw=1.3,
                label=rf"$U={uv:.1f}$",
            )
        ax1.set_xlabel(r"Kondo coupling $J$")
        ax1.set_ylabel(r"$(E_s - E_d) / \Delta$")
        ax1.set_title(r"(a) 1D chain ($N = 151$)")
        ax1.set_xlim(0.2, 4.15)
        ax1.set_ylim(-1.05, 0.96)
        ax1.legend(loc="lower left", fontsize=8)

        ax_in = ax1.inset_axes([0.57, 0.56, 0.40, 0.39])
        ax_in.set_facecolor("white")
        u_b = _col(bnd, "U")
        jc_b = _col(bnd, "J_c")
        ax_in.plot(u_b, jc_b, "-o", color=plotting.BLUE, ms=3.2, lw=1.15, label="NGS")
        ax_in.plot(
            [1.6, 2.0, 2.4, 3.2],
            [1.80, 1.90, 2.15, 2.73],
            "x",
            color=plotting.RUST,
            ms=4.5,
            mew=1.0,
            label="2501",
        )
        ax_in.set_xlabel(r"$U$", fontsize=7.5, labelpad=1)
        ax_in.set_ylabel(r"$J_c$", fontsize=7.5, labelpad=1)
        ax_in.tick_params(labelsize=7)
        ax_in.legend(loc="upper left", fontsize=6.8, handletextpad=0.3)

        # (b) 2D YSR transition (41 x 41, U = 2.0)
        L2d = int(z5["size"])
        U2d = float(z5["U"])
        Jc2d = float(z5["J_c"])
        js2d = _col(scan2d, "J")
        de2d = _col(scan2d, "dE_over_Delta")

        ax2.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.8)
        ax2.axvline(Jc2d, color=plotting.GRAY, ls=":", lw=0.85)
        ax2.plot(
            js2d,
            de2d,
            "-o",
            color=plotting.BLUE,
            ms=4.0,
            mfc="white",
            lw=1.35,
            label=rf"$U = {U2d:.1f}$",
        )
        ax2.plot([Jc2d], [0.0], "o", color=plotting.RUST, ms=5.5, zorder=5)
        ax2.annotate(
            rf"$J_c = {Jc2d:.2f}$",
            xy=(Jc2d, 0.0),
            xytext=(Jc2d + 0.55, 0.22),
            color=plotting.RUST,
            fontsize=8.5,
            arrowprops={"arrowstyle": "->", "color": plotting.RUST, "lw": 0.85},
        )
        ax2.text(0.65, -0.78, "Doublet\n($E_d < E_s$)", fontsize=8, color=plotting.GRAY)
        ax2.text(3.45, 0.55, "Singlet\n($E_s < E_d$)", fontsize=8, color=plotting.GRAY)
        ax2.set_xlabel(r"Kondo coupling $J$")
        ax2.set_ylabel(r"$(E_s - E_d) / \Delta_{\mathrm{bulk}}$")
        ax2.set_title(rf"(b) 2D square lattice (${L2d}\times{L2d},\,U = {U2d:.1f}$)")
        ax2.set_xlim(0.2, 5.2)
        ax2.set_ylim(-1.08, 0.98)
        ax2.legend(loc="upper right", fontsize=8)

        outputs.append(_save_webp(fig, WEI_DIR / "repro_fig1_ysr_1d_2d.webp"))

    # ------------------------------------------------------------------
    # Wei Fig. 2 — 1D SC pairing & global pi-phase shift (2501 Fig. 2a)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.8, 4.35))
        ax.axvline(0, color=plotting.GRAY, ls="--", lw=0.85)
        ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.65)
        for sec, col, mk, lbl in [
            ("doublet", plotting.BLUE, "o", r"Doublet ($J = 1.6$)"),
            ("singlet", plotting.RUST, "x", r"Singlet ($J = 3.2$, $\pi$-shift)"),
        ]:
            sub = sorted(
                [r for r in prof if r["sector"] == sec],
                key=lambda r: int(float(r["site"])),
            )
            sites = np.array([int(float(r["site"])) for r in sub])
            dj = _col(sub, "Delta_j")
            mask = (sites >= -9) & (sites <= 9)
            ax.plot(
                sites[mask],
                dj[mask],
                f"-{mk}",
                color=col,
                ms=4.5,
                mfc="white" if mk == "o" else col,
                lw=1.3,
                label=lbl,
            )
        ax.set_xlabel(r"site $j$")
        ax.set_ylabel(r"$\Delta_j = U\langle c_{j\downarrow} c_{j\uparrow}\rangle$")
        ax.set_title(r"1D SC pairing & global $\pi$-shift ($N = 151,\,U = 2.0$)")
        ax.set_xlim(-9.5, 9.5)
        ax.set_xticks([-8, -4, 0, 4, 8])
        ax.set_ylim(-0.48, 0.48)
        ax.legend(loc="upper right", fontsize=8.2)

        ax_in = ax.inset_axes([0.13, 0.14, 0.35, 0.36])
        ax_in.set_facecolor("white")
        for sec, col, mk in [("doublet", plotting.BLUE, "o"), ("singlet", plotting.RUST, "x")]:
            sub = sorted(
                [r for r in prof if r["sector"] == sec and int(float(r["site"])) >= 0],
                key=lambda r: int(float(r["site"])),
            )
            sites = np.array([int(float(r["site"])) for r in sub])
            cj = _col(sub, "chi_j")
            ax_in.plot(
                sites[:11],
                cj[:11],
                f"-{mk}",
                color=col,
                ms=3.2,
                mfc="white" if mk == "o" else col,
                lw=1.0,
            )
        ax_in.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.55)
        ax_in.set_xlabel(r"$|j|$", fontsize=7.5, labelpad=1)
        ax_in.set_ylabel(r"$\chi_j$", fontsize=7.5, labelpad=1)
        ax_in.tick_params(labelsize=7)

        outputs.append(_save_webp(fig, WEI_DIR / "repro_fig2_1d_order_pishift.webp"))

    # ------------------------------------------------------------------
    # Wei Fig. 3 — Two-lead dual pi/0 SC junction (2501 Fig. 5b)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(5.6, 5.6), gridspec_kw={"height_ratios": [1.55, 1.0]}
        )
        ax_top.axvline(0, color=plotting.GRAY, ls="--", lw=0.85)
        ax_top.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.65)
        for sec, col, mk, lbl in [
            ("doublet", plotting.BLUE, "o", r"Doublet ($J = 0.6$, $\pi$-junction)"),
            ("singlet", plotting.RUST, "x", r"Singlet ($J = 1.2$, $0$-junction)"),
        ]:
            sub = sorted(
                [r for r in twol if r["sector"] == sec],
                key=lambda r: int(float(r["site"])),
            )
            sites = np.array([int(float(r["site"])) for r in sub])
            dj = _col(sub, "Delta_j")
            ax_top.plot(
                sites,
                dj,
                f"-{mk}",
                color=col,
                ms=4.3,
                mfc="white" if mk == "o" else col,
                lw=1.3,
                label=lbl,
            )
        ax_top.set_xlabel(r"site $j$")
        ax_top.set_ylabel(r"$\Delta_j$")
        ax_top.set_title(r"(a) Two-lead SC pairing ($L_{\mathrm{lead}} = 60,\,U = 2.0$)")
        ax_top.set_xlim(-10.5, 10.5)
        ax_top.set_xticks([-10, -5, 0, 5, 10])
        ax_top.set_ylim(-0.54, 0.54)
        ax_top.legend(loc="lower left", fontsize=8.0)

        ax_bot.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.65)
        for sec, col, mk, lbl in [
            ("doublet", plotting.BLUE, "o", r"Doublet ($J = 0.6$)"),
            ("singlet", plotting.RUST, "x", r"Singlet ($J = 1.2$)"),
        ]:
            sub = sorted(
                [r for r in twol if r["sector"] == sec and int(float(r["site"])) >= 1],
                key=lambda r: int(float(r["site"])),
            )
            sites = np.array([int(float(r["site"])) for r in sub])
            cj = _col(sub, "chi_j")
            ax_bot.plot(
                sites,
                cj,
                f"-{mk}",
                color=col,
                ms=4.0,
                mfc="white" if mk == "o" else col,
                lw=1.2,
                label=lbl,
            )
        ax_bot.set_xlabel(r"distance $|j|$ from impurity")
        ax_bot.set_ylabel(r"spin correlation $\chi_j$")
        ax_bot.set_title(r"(b) Impurity–lead spin correlation $\chi_j$")
        ax_bot.set_xlim(0.5, 10.5)
        ax_bot.set_ylim(-0.33, 0.05)
        ax_bot.legend(loc="lower right", fontsize=8.0)

        outputs.append(_save_webp(fig, WEI_DIR / "repro_fig3_twolead_dual_junction.webp"))

    # ------------------------------------------------------------------
    # Wei Fig. 4 — 2D screening sum rule, cloud size & Delta_0 (2501 Fig. 2c)
    # ------------------------------------------------------------------
    with plotting.style():
        L2d = int(z5["size"])
        U2d = float(z5["U"])
        Jc2d = float(z5["J_c"])
        js2d = _col(scan2d, "J")
        sum_chi = _col(scan2d, "sum_chi_gs")
        xi_gs = _col(scan2d, "xi_gs")
        delta0 = _col(scan2d, "Delta_0_gs")
        mask_d = js2d < Jc2d
        mask_s = ~mask_d

        fig, ax = plt.subplots(figsize=(6.3, 4.4))
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(plotting.RUST)
        ax2.spines["right"].set_linewidth(0.55)

        ax.axhline(-0.75, color=plotting.BLUE, ls=":", lw=0.8, alpha=0.85)
        ax.axvline(Jc2d, color=plotting.GRAY, ls="--", lw=0.85)
        for m_arr in (mask_d, mask_s):
            ax.plot(
                js2d[m_arr],
                sum_chi[m_arr],
                "-o",
                color=plotting.BLUE,
                ms=4.0,
                mfc="white",
                lw=1.3,
            )
            ax2.plot(
                js2d[m_arr],
                xi_gs[m_arr],
                "--s",
                color=plotting.RUST,
                ms=3.6,
                lw=1.2,
            )
        ax.set_xlabel(r"Kondo coupling $J$")
        ax.set_ylabel(r"$\Sigma_\chi = \sum_{\mathbf{r}} \chi_{\mathbf{r}}$", color=plotting.BLUE)
        ax.tick_params(axis="y", labelcolor=plotting.BLUE)
        ax.set_xlim(0.2, 5.2)
        ax.set_ylim(-0.82, 0.05)
        ax.set_yticks([-0.75, -0.5, -0.25, 0.0])

        ax2.set_ylabel(r"cloud radius $\xi$", color=plotting.RUST)
        ax2.tick_params(axis="y", labelcolor=plotting.RUST, color=plotting.RUST)
        ax2.set_ylim(0.5, 3.35)
        ax.set_title(rf"2D screening sum rule & cloud size (${L2d}\times{L2d},\,U = {U2d:.1f}$)")

        ax.text(1.05, -0.66, "Doublet", ha="center", fontsize=8.5, color=plotting.INK)
        ax.text(3.55, -0.66, r"Singlet ($\Sigma_\chi = -3/4$)", ha="center", fontsize=8.5, color=plotting.INK)

        # Inset: on-site pairing Delta_{(0,0)}(J) matching 2501 Fig. 2c inset
        ax_in = ax.inset_axes([0.58, 0.60, 0.38, 0.36])
        ax_in.set_facecolor("white")
        ax_in.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.65)
        ax_in.axvline(Jc2d, color=plotting.GRAY, ls=":", lw=0.65)
        ax_in.plot(js2d[mask_d], delta0[mask_d], "-o", color=plotting.BLUE, ms=3.0, lw=1.1)
        ax_in.plot(js2d[mask_s], delta0[mask_s], "-s", color=plotting.RUST, ms=3.0, lw=1.1)
        ax_in.set_xlabel(r"$J$", fontsize=7.5, labelpad=1)
        ax_in.set_ylabel(r"$\Delta_{(0,0)}$", fontsize=7.5, labelpad=1)
        ax_in.tick_params(labelsize=7)
        ax_in.set_xlim(0.2, 5.2)
        ax_in.set_ylim(-0.10, 0.42)
        ax_in.set_yticks([0.0, 0.2, 0.4])

        outputs.append(_save_webp(fig, WEI_DIR / "repro_fig4_2d_screening_cloud.webp"))

    # ------------------------------------------------------------------
    # Wei Fig. 5 — 2D local pairing & spin cloud maps (2501 Fig. 2b)
    # ------------------------------------------------------------------
    with plotting.style():
        L2d = int(z5["size"])
        J_d = float(z5["J_doublet"])
        J_s = float(z5["J_singlet"])
        D_d = np.asarray(z5["Delta_doublet"])
        D_s = np.asarray(z5["Delta_singlet"])
        C_d = np.asarray(z5["chi_doublet"])
        C_s = np.asarray(z5["chi_singlet"])
        c = L2d // 2
        hw = 3
        sl = slice(c - hw, c + hw + 1)
        extent = [-hw - 0.5, hw + 0.5, -hw - 0.5, hw + 0.5]
        ticks = [-2, 0, 2]

        signed_kw = plotting.signed_colors()
        # Positive-only warm sequential colormap for Doublet Delta (strictly in [0.328, 0.375])
        # so positive pairing stays warm rust while Singlet's sign reversal (-0.06) pops in blue.
        pos_cmap = LinearSegmentedColormap.from_list("pos_delta", ["#FAF1E8", plotting.RUST], N=257)
        singlet_delta_norm = TwoSlopeNorm(vmin=-0.07, vcenter=0.0, vmax=0.39)

        fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.1))

        # Top-left: Doublet Delta
        im00 = axes[0, 0].imshow(
            D_d[sl, sl].T, origin="lower", extent=extent, cmap=pos_cmap, vmin=0.325, vmax=0.378
        )
        axes[0, 0].set_title(rf"Doublet $\Delta_{{\mathbf{{j}}}}$ ($J={J_d:g},\,\Delta_0={D_d[c,c]:+.2f}$)", fontsize=9)
        axes[0, 0].set_ylabel(r"site $j_y$")
        cb00 = fig.colorbar(im00, ax=axes[0, 0], fraction=0.048, pad=0.04, ticks=[0.33, 0.35, 0.37])
        cb00.ax.tick_params(labelsize=7.5)

        # Top-right: Singlet Delta
        im01 = axes[0, 1].imshow(
            D_s[sl, sl].T,
            origin="lower",
            extent=extent,
            cmap=signed_kw["cmap"],
            norm=singlet_delta_norm,
        )
        axes[0, 1].set_title(rf"Singlet $\Delta_{{\mathbf{{j}}}}$ ($J={J_s:g},\,\Delta_0={D_s[c,c]:+.2f}$)", fontsize=9)
        cb01 = fig.colorbar(im01, ax=axes[0, 1], fraction=0.048, pad=0.04, ticks=[-0.05, 0.0, 0.15, 0.35])
        cb01.ax.tick_params(labelsize=7.5)

        # Bottom-left: Doublet chi
        c_d_abs = max(float(np.max(np.abs(C_d[sl, sl]))), 1e-3)
        im10 = axes[1, 0].imshow(
            C_d[sl, sl].T,
            origin="lower",
            extent=extent,
            cmap=signed_kw["cmap"],
            vmin=-c_d_abs,
            vmax=c_d_abs,
        )
        axes[1, 0].set_title(rf"Doublet $\chi_{{\mathbf{{j}}}}$ ($\Sigma_\chi = {float(z5['sum_chi_doublet']):+.3f}$)", fontsize=9)
        axes[1, 0].set_xlabel(r"site $j_x$")
        axes[1, 0].set_ylabel(r"site $j_y$")
        cb10 = fig.colorbar(im10, ax=axes[1, 0], fraction=0.048, pad=0.04, ticks=[-0.10, -0.05, 0.0, 0.05, 0.10])
        cb10.ax.tick_params(labelsize=7.5)

        # Bottom-right: Singlet chi
        c_s_abs = max(float(np.max(np.abs(C_s[sl, sl]))), 1e-3)
        im11 = axes[1, 1].imshow(
            C_s[sl, sl].T,
            origin="lower",
            extent=extent,
            cmap=signed_kw["cmap"],
            vmin=-c_s_abs,
            vmax=c_s_abs,
        )
        axes[1, 1].set_title(rf"Singlet $\chi_{{\mathbf{{j}}}}$ ($\Sigma_\chi = {float(z5['sum_chi_singlet']):+.3f}$)", fontsize=9)
        axes[1, 1].set_xlabel(r"site $j_x$")
        cb11 = fig.colorbar(im11, ax=axes[1, 1], fraction=0.048, pad=0.04, ticks=[-0.5, -0.25, 0.0, 0.25, 0.5])
        cb11.ax.tick_params(labelsize=7.5)

        for ax in axes.flat:
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)

        outputs.append(_save_webp(fig, WEI_DIR / "repro_fig5_2d_maps.webp"))

    # ------------------------------------------------------------------
    # Wei Fig. 6 — Two-lead normal-metal Kondo quench & fronts (1802 Fig. 7)
    # ------------------------------------------------------------------
    with plotting.style():
        L_lead = int(z6["L_lead"])
        t_win = np.asarray(z6["t_win"])
        V_front = float(z6["V_front"])
        t_front = np.asarray(z6["t_front"])
        I_front = np.asarray(z6["I_front"])
        mz_front = np.asarray(z6["mz_front"])
        dn_front = np.asarray(z6["dn_front"])
        chiz_front = np.asarray(z6["chiz_front"])

        fig, (ax_a, ax_b, ax_c) = plt.subplots(
            1, 3, figsize=(10.8, 3.6), gridspec_kw={"width_ratios": [1.55, 1.0, 1.0]}
        )

        # (a) Current & magnetization
        ax_a2 = ax_a.twinx()
        ax_a2.spines["top"].set_visible(False)
        ax_a2.spines["right"].set_visible(True)
        ax_a2.spines["right"].set_color(plotting.RUST)
        ax_a2.spines["right"].set_linewidth(0.55)

        ax_a.axvspan(t_win[0], t_win[1], color=plotting.BLUE, alpha=0.08)
        ax_a.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.65)
        ax_a.axhline(2.0 * V_front, color=plotting.GRAY, ls="--", lw=0.8)
        ax_a.axvline(float(L_lead), color=plotting.GRAY, ls="-.", lw=0.8)

        I_f_eth = 2.0 * math.pi * I_front
        l1 = ax_a.plot(t_front, I_f_eth, color=plotting.INK, lw=1.3, label=r"$I(t)$")
        l2 = ax_a2.plot(
            t_front, mz_front, "--", color=plotting.RUST, lw=1.2, label=r"$\langle\sigma_{\mathrm{imp}}^z(t)\rangle$"
        )
        ax_a.set_xlabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_a.set_ylabel(r"current $I(t)\;[e t_{\mathrm{h}} / h]$", color=plotting.INK)
        ax_a2.set_ylabel(r"$\langle\sigma_{\mathrm{imp}}^z(t)\rangle$", color=plotting.RUST)
        ax_a2.tick_params(axis="y", labelcolor=plotting.RUST, color=plotting.RUST)
        ax_a.set_xlim(0.0, float(t_front[-1]))
        y_lim = max(1.15 * 2.0 * V_front, float(np.max(np.abs(I_f_eth))) * 1.12)
        ax_a.set_ylim(-y_lim, y_lim)
        ax_a2.set_ylim(-0.35, 1.08)
        ax_a.set_title(rf"(a) Normal quench ($L_{{\mathrm{{lead}}}}={L_lead},\,V={V_front:.2f}$)")
        ax_a.text(float(L_lead) + 2.0, 0.80 * y_lim, r"$t_{\mathrm{ref}}\approx L_{\mathrm{lead}}$", fontsize=7.8, color=plotting.GRAY)
        handles_a = l1 + l2
        ax_a.legend(handles_a, [h.get_label() for h in handles_a], loc="lower left", fontsize=8)

        # (b) Spin cloud chi_j^z(t) (matches 1802 Fig. 7b order!)
        signed_kw = plotting.signed_colors()
        site_extent = [-L_lead - 0.5, L_lead + 0.5, float(t_front[0]), float(t_front[-1])]

        cz_scale = max(float(np.percentile(np.abs(chiz_front), 93.0)), 0.005)
        im_cz = ax_b.imshow(
            chiz_front,
            origin="lower",
            aspect="auto",
            extent=site_extent,
            cmap=signed_kw["cmap"],
            vmin=-cz_scale,
            vmax=cz_scale,
        )
        ax_b.axvline(0.0, color=plotting.INK, ls=":", lw=0.65)
        ax_b.axhline(float(L_lead), color=plotting.INK, ls="--", lw=0.65, alpha=0.65)
        ax_b.set_xlabel(r"site ($L < 0 < R$)")
        ax_b.set_ylabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_b.set_title(r"(b) Spin cloud $\chi_j^z(t)$")
        cb_cz = fig.colorbar(im_cz, ax=ax_b, fraction=0.055, pad=0.04)
        cb_cz.ax.tick_params(labelsize=7.5)

        # (c) Density fronts delta n_j(t) (matches 1802 Fig. 7c order!)
        dn_max = max(float(np.percentile(np.abs(dn_front), 99.5)), 0.05)
        im_dn = ax_c.imshow(
            dn_front,
            origin="lower",
            aspect="auto",
            extent=site_extent,
            cmap=signed_kw["cmap"],
            vmin=-dn_max,
            vmax=dn_max,
        )
        ax_c.axvline(0.0, color=plotting.INK, ls=":", lw=0.65)
        ax_c.axhline(float(L_lead), color=plotting.INK, ls="--", lw=0.65, alpha=0.65)
        ax_c.set_xlabel(r"site ($L < 0 < R$)")
        ax_c.set_ylabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_c.set_title(r"(c) Density fronts $\delta n_j(t)$")
        cb_dn = fig.colorbar(im_dn, ax=ax_c, fraction=0.055, pad=0.04)
        cb_dn.ax.tick_params(labelsize=7.5)

        outputs.append(_save_webp(fig, WEI_DIR / "repro_fig6_normal_quench_fronts.webp"))

    # ------------------------------------------------------------------
    # Wei Fig. 7 — SC AC/DC Josephson regimes + FFT (2501 Fig. 6)
    # ------------------------------------------------------------------
    with plotting.style():
        U_sc = float(z6["U_sc"])
        J_val = float(z6["J"])
        V_jos = float(z6["V_jos"])
        t_grid = np.asarray(z6["t_grid"])
        t_win = np.asarray(z6["t_win"])
        I_norm_B = np.asarray(z6["jos_normalB_I"])
        I_reg1 = np.asarray(z6["jos_regimeI_J025_I"])
        I_reg3 = np.asarray(z6["jos_regimeIII_J065_I"])
        I_reg4_A = np.asarray(z6["jos_regimeIV_scA_I"])
        I_reg4_B = np.asarray(z6["jos_regimeIV_scB_I"])
        meta_reg1 = np.asarray(z6["jos_regimeI_J025_meta"])
        meta_reg3 = np.asarray(z6["jos_regimeIII_J065_meta"])

        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(6.8, 5.15), gridspec_kw={"height_ratios": [1.55, 1.0]}
        )

        ax_top.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.65)
        ax_top.axvspan(t_win[0], t_win[1], color=plotting.GRAY, alpha=0.08)
        ax_top.plot(
            t_grid, I_norm_B, ":", color=plotting.GRAY, lw=1.25, label=rf"Normal eq. ($U=0,\,J={J_val:g}$)"
        )
        ax_top.plot(
            t_grid, I_reg4_B, "-", color=PLUM, lw=1.3, label=rf"SC IV eq. ($J={J_val:g}$, $0$-junc)"
        )
        ax_top.plot(
            t_grid, I_reg4_A, "--", color=plotting.INK, lw=1.05, alpha=0.85, label=rf"SC IV disc. ($J={J_val:g}$)"
        )
        ax_top.plot(
            t_grid, I_reg3, "-", color=plotting.RUST, lw=1.25, label=r"SC III ($J=0.65$, AC+DC)"
        )
        ax_top.plot(
            t_grid, 10.0 * I_reg1, "-", color=plotting.BLUE, lw=1.2, label=r"SC I ($J=0.25$, $\times 10$)"
        )
        ax_top.set_xlabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_top.set_ylabel(r"current $I(t)\;[e t_{\mathrm{h}} / \hbar]$")
        ax_top.set_xlim(0.0, float(t_grid[-1]))
        ax_top.set_ylim(-0.09, 0.59)
        ax_top.set_title(
            rf"(a) SC Josephson current ($U = {U_sc:g},\,V = {V_jos:.2f},\,\omega_J = 2V = {2*V_jos:.2f}$)"
        )
        ax_top.legend(loc="upper right", fontsize=7.6, ncol=2, columnspacing=0.8, handlelength=1.5)

        # (b) Dedicated FFT spectrum panel (zero overlap!)
        f_mask = (t_grid >= 2.0) & (t_grid <= t_win[1])
        dt_s = float(t_grid[1] - t_grid[0])
        n_fft = 2048
        w_axis = 2.0 * math.pi * np.fft.rfftfreq(n_fft, d=dt_s) / (2.0 * V_jos)
        for sig_raw, col, lbl in [
            (I_reg1, plotting.BLUE, rf"Regime I ($\omega_{{\mathrm{{I}}}} = {meta_reg1[3]:.2f}$)"),
            (I_reg3, plotting.RUST, rf"Regime III ($\omega_{{\mathrm{{III}}}} = {meta_reg3[3]:.2f}$)"),
        ]:
            s = sig_raw[f_mask] - np.mean(sig_raw[f_mask])
            sp = np.abs(np.fft.rfft(s * np.hanning(len(s)), n=n_fft))
            if float(np.max(sp)) > 0:
                sp = sp / float(np.max(sp))
            ax_bot.plot(w_axis, sp, color=col, lw=1.35, label=lbl)
            ax_bot.fill_between(w_axis, 0.0, sp, color=col, alpha=0.10)

        ax_bot.axvline(1.0, color=plotting.GRAY, ls="--", lw=0.85, label=r"$\omega = 2V$")
        ax_bot.set_xlim(0.0, 2.5)
        ax_bot.set_ylim(0.0, 1.15)
        ax_bot.set_xlabel(r"normalized frequency $\omega / (2V)$")
        ax_bot.set_ylabel(r"normalized $|\hat{I}(\omega)|$")
        ax_bot.set_title(r"(b) AC Josephson Fourier spectrum ($t \in [2, 84]$)")
        ax_bot.legend(loc="upper right", fontsize=8.0)

        outputs.append(_save_webp(fig, WEI_DIR / "repro_fig7_sc_josephson.webp"))

    # ------------------------------------------------------------------
    # Wei Fig. 8 — Singlet-phase DC conductance & I(t) (2501 Fig. 9)
    # ------------------------------------------------------------------
    with plotting.style():
        U_sc = float(z6["U_sc"])
        Delta_bulk = float(z6["Delta_bulk"])
        V_grid = np.asarray(z6["V_grid"])
        t_grid = np.asarray(z6["t_grid"])
        t_win = np.asarray(z6["t_win"])
        norm_I = np.asarray(z6["normal_prepB_I"])
        sc_I = np.asarray(z6["sc_prepB_I"])

        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(11.0, 3.6))

        # (a) Real-time I(t) traces at V = 0.15, 0.45, 0.80 (Prep B eq., J = 2)
        ax_a.axvspan(t_win[0], t_win[1], color=plotting.GRAY, alpha=0.08)
        blues = ["#9ECAE1", "#3182BD", "#084594"]
        rusts = ["#FCAE91", "#DE5A2B", "#8C2D04"]
        v_indices = [0, 2, 4]  # V = 0.15, 0.45, 0.80
        for rank, idx in enumerate(v_indices):
            ax_a.plot(
                t_grid,
                norm_I[idx],
                color=blues[rank],
                lw=1.15,
                label=r"$U=0$" if rank == 2 else None,
            )
            ax_a.plot(
                t_grid,
                sc_I[idx],
                color=rusts[rank],
                lw=1.15,
                label=rf"$U={U_sc:g}$" if rank == 2 else None,
            )
        ax_a.set_xlabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_a.set_ylabel(r"current $I(t)\;[e t_{\mathrm{h}} / \hbar]$")
        ax_a.set_xlim(0.0, float(t_grid[-1]))
        ax_a.set_ylim(-0.01, 0.44)
        ax_a.set_title(r"(a) Singlet $I(t)$ ($V = 0.15, 0.45, 0.80$)")
        ax_a.legend(loc="upper right", fontsize=8.0)

        # (b) & (c): 2x2 matrix G_chord and G_diff for Normal & SC leads
        all_G = np.concatenate(
            [z6[f"{c}_Gchord"] for c in ("normal_prepA", "normal_prepB", "sc_prepA", "sc_prepB")]
            + [z6[f"{c}_Gdiff"] for c in ("normal_prepA", "normal_prepB", "sc_prepA", "sc_prepB")]
        )
        g_lo = max(0.0, float(np.min(all_G)) - 0.18)
        g_hi = min(3.15, max(float(np.max(all_G)) + 0.42, 2.95))

        for ax_sub, title_s, pair_specs, show_gap in [
            (
                ax_b,
                r"(b) Normal leads ($U = 0$)",
                [
                    ("normal_prepA", "Prep A (disc.)", plotting.BLUE),
                    ("normal_prepB", "Prep B (eq.)", plotting.RUST),
                ],
                False,
            ),
            (
                ax_c,
                rf"(c) SC leads ($U = {U_sc:g}$)",
                [
                    ("sc_prepA", "Prep A (disc.)", plotting.BLUE),
                    ("sc_prepB", "Prep B (eq.)", plotting.RUST),
                ],
                True,
            ),
        ]:
            ax_sub.axhline(2.0, color=plotting.GRAY, ls=":", lw=0.85)
            if show_gap and Delta_bulk > 0.0:
                ax_sub.axvline(2.0 * Delta_bulk, color=plotting.GRAY, ls="--", lw=0.8)
                ax_sub.text(
                    2.0 * Delta_bulk + 0.03,
                    g_lo + 0.07 * (g_hi - g_lo),
                    r"$2\Delta$",
                    fontsize=8.2,
                    color=plotting.GRAY,
                )
            for key, lbl, col in pair_specs:
                gc = np.asarray(z6[f"{key}_Gchord"])
                gd = np.asarray(z6[f"{key}_Gdiff"])
                ax_sub.plot(
                    V_grid, gc, "-o", color=col, ms=3.8, lw=1.3, label=rf"{lbl} $\bar{{I}}/V$"
                )
                ax_sub.plot(
                    V_grid,
                    gd,
                    "--^",
                    color=col,
                    ms=3.6,
                    mfc="white",
                    lw=1.1,
                    label=rf"{lbl} $d\bar{{I}}/dV$",
                )
            ax_sub.set_xlabel(r"bias $V\;[t_{\mathrm{h}}]$")
            ax_sub.set_ylabel(r"conductance $G\;[e^2 / h]$")
            ax_sub.set_xlim(0.08, float(V_grid[-1]) + 0.08)
            ax_sub.set_ylim(g_lo, g_hi)
            ax_sub.set_title(title_s)
            ax_sub.legend(
                loc="lower left" if not show_gap else "upper right",
                fontsize=7.0,
                handlelength=1.45,
                labelspacing=0.25,
            )

        outputs.append(_save_webp(fig, WEI_DIR / "repro_fig8_singlet_dc_conductance.webp"))

    return outputs


# ============================================================================
# Page 2: ashida_2018_kondo (7 figures)
# ============================================================================


def render_ashida_figures() -> list[Path]:
    outputs: list[Path] = []
    rows1 = _load_csv("fig1_kondo_qpt.csv")
    rows2 = _load_csv("fig2_kondo_quench.csv")
    map2 = dict(np.load(DATA_DIR / "fig2_crossover_map.npz"))
    rows4 = _load_csv("fig4_anderson_parity.csv")

    qpt = [r for r in rows1 if r["panel"] == "qpt"]
    cloud = [r for r in rows1 if r["panel"] == "cloud"]
    bethe = [r for r in rows1 if r["panel"] == "bethe"]

    # ------------------------------------------------------------------
    # Ashida Fig. 1 — Anisotropic Kondo QPT (1802 Fig. 3)
    # ------------------------------------------------------------------
    with plotting.style():
        jp = _col(qpt, "j_par")
        er = _col(qpt, "E_rel")
        ey = _col(qpt, "E_yosida")
        mv = _col(qpt, "m")
        my = _col(qpt, "m_yosida")

        fig, (ax_e, ax_m) = plt.subplots(2, 1, figsize=(5.2, 6.2), sharex=True)
        ax_e.axvline(-0.5, color=plotting.GRAY, ls=":", lw=0.85)
        ax_e.plot(jp, ey, ":", color=plotting.GRAY, lw=1.3, label="Yosida")
        ax_e.plot(jp, er, "-o", color=plotting.BLUE, ms=3.5, lw=1.35, label="NGS")
        ax_e.set_ylabel(r"$E_{\mathrm{var}} - E_f\;[t_{\mathrm{h}}]$")
        ax_e.set_title(r"(a) Ground-state energy ($j_\perp = 0.5,\,L = 200$)")
        ax_e.legend(loc="lower left", fontsize=8.5)

        ax_m.axvline(-0.5, color=plotting.GRAY, ls=":", lw=0.85)
        ax_m.plot(jp, my, ":", color=plotting.GRAY, lw=1.3, label="Yosida")
        ax_m.plot(jp, mv, "-o", color=plotting.RUST, ms=3.5, lw=1.35, label="NGS")
        ax_m.set_xlabel(r"$j_\parallel$")
        ax_m.set_ylabel(r"magnetization $m = \langle s_{\mathrm{imp}}^z\rangle$")
        ax_m.set_title(r"(b) Impurity magnetization across phase boundary")
        ax_m.set_ylim(-0.03, 0.54)
        ax_m.text(-0.88, 0.14, "FM", fontsize=9, color=plotting.GRAY)
        ax_m.text(0.45, 0.14, "AFM", fontsize=9, color=plotting.GRAY)
        ax_m.legend(loc="upper right", fontsize=8.5)

        outputs.append(_save_webp(fig, ASHIDA_DIR / "repro_fig1_kondo_qpt.webp"))

    # ------------------------------------------------------------------
    # Ashida Fig. 2 — Kondo screening length & cloud collapse (1801 Fig. 2)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, (ax_xi, ax_c) = plt.subplots(1, 2, figsize=(9.0, 4.15))

        j_vals = sorted({float(r["j_perp"]) for r in cloud})
        f_specs = [
            (0.05, plotting.BLUE, "*", r"$f = 0.05$"),
            (0.08, plotting.RUST, "o", r"$f = 0.08$"),
            (0.10, plotting.INK, "s", r"$f = 0.10$"),
        ]
        inv_j = np.array([1.0 / jv for jv in j_vals])
        xi_by_f: dict[float, list[float]] = {f: [] for f, _, _, _ in f_specs}
        tail_j030: tuple[np.ndarray, np.ndarray, float] | None = None

        for jv in j_vals:
            sub = sorted(
                [r for r in cloud if abs(float(r["j_perp"]) - jv) < 1e-9],
                key=lambda r: int(float(r["site"])),
            )
            chi_phys = _col(sub, "chi_l")
            chi_folded = chi_phys.copy()
            chi_folded[1:] *= 2.0
            for f_val, _, _, _ in f_specs:
                xi_by_f[f_val].append(kp.extract_kondo_length(chi_folded, f=f_val))
            if abs(jv - 0.30) < 1e-9:
                # Integrated remaining correlation fraction 1 - cumsum(chi_folded)/sum(chi_folded)
                sites_t = np.arange(len(chi_folded))
                cum_frac = np.cumsum(chi_folded) / np.sum(chi_folded)
                tail_j030 = (sites_t, 1.0 - cum_frac, xi_by_f[0.05][-1])

        x_fit = np.linspace(inv_j.min() - 0.12, inv_j.max() + 0.12, 60)
        for f_val, col, mk, lbl in f_specs:
            arr_xi = np.array(xi_by_f[f_val])
            coeff = np.polyfit(inv_j, np.log(arr_xi), 1)
            ax_xi.semilogy(
                inv_j,
                arr_xi,
                mk,
                color=col,
                ms=5.2 if mk == "*" else 4.2,
                mfc="white" if mk != "*" else col,
                mew=0.95,
                label=rf"{lbl} ($e^{{{coeff[0]:.2f}/j}}$)",
            )
            ax_xi.semilogy(x_fit, np.exp(np.polyval(coeff, x_fit)), "--", color=col, lw=0.95, alpha=0.8)

        ax_xi.set_xlabel(r"inverse Kondo coupling $1 / j$")
        ax_xi.set_ylabel(r"Kondo length $\xi_K$")
        ax_xi.set_title(r"(a) Exponential Kondo length scaling ($L = 200$)")
        ax_xi.set_xlim(1.85, 3.48)
        ax_xi.set_ylim(0.22, 48.0)
        ax_xi.legend(loc="upper left", fontsize=7.6)

        if tail_j030 is not None:
            sites_t, tail_f, xi_ref = tail_j030
            ax_in = ax_xi.inset_axes([0.44, 0.11, 0.52, 0.33])
            ax_in.set_facecolor("white")
            ax_in.plot(sites_t[:101], tail_f[:101], "-", color=plotting.BLUE, lw=1.1)
            ax_in.axhline(0.05, color=plotting.GRAY, ls="--", lw=0.7)
            ax_in.axvline(xi_ref, color=plotting.INK, ls="--", lw=0.8)
            ax_in.set_xlim(0, 100)
            ax_in.set_ylim(0.0, 0.42)
            ax_in.set_yticks([0.0, 0.2, 0.4])
            ax_in.set_xlabel("lattice site", fontsize=6.8, labelpad=1)
            ax_in.set_ylabel("tail frac.", fontsize=6.8, labelpad=1)
            ax_in.tick_params(labelsize=6.5)
            ax_in.text(55, 0.12, r"$f = 0.05$", fontsize=6.8, color=plotting.GRAY)

        # (b) Universal scaling collapse |chi_l| xi_K vs l / xi_K
        palette = [plotting.BLUE, "#2B8CBE", TEAL, GOLD, plotting.RUST]
        markers = ["o", "s", "^", "v", "D"]
        for idx, jv in enumerate(j_vals):
            sub = [r for r in cloud if abs(float(r["j_perp"]) - jv) < 1e-9]
            sites = np.array([int(float(r["site"])) for r in sub])
            chi = _col(sub, "chi_l")
            xi_k = float(sub[0]["xi_K"])
            L_val = int(float(sub[0]["L"]))
            mask = (sites >= 2) & (sites <= int(0.75 * L_val)) & (sites % 2 == 0) & (np.abs(chi) > 1e-9)
            x_sc = sites[mask] / xi_k
            y_sc = np.abs(chi[mask]) * xi_k
            keep = (x_sc >= 0.08) & (x_sc <= 6.0)
            ax_c.loglog(
                x_sc[keep],
                y_sc[keep],
                markers[idx % len(markers)],
                color=palette[idx % len(palette)],
                ms=3.6,
                mfc="none",
                mew=0.9,
                label=rf"$j = {jv:.2f}$",
            )
        x1 = np.array([0.09, 0.25])
        ax_c.loglog(x1, 0.46 * x1 ** (-1.0), "--", color=plotting.INK, lw=1.0)
        ax_c.text(0.13, 3.8, r"$\propto l^{-1}$", fontsize=8.5)
        x2 = np.array([1.1, 4.8])
        ax_c.loglog(x2, 0.16 * x2 ** (-2.0), "--", color=plotting.INK, lw=1.0)
        ax_c.text(2.3, 0.048, r"$\propto l^{-2}$", fontsize=8.5)
        ax_c.set_xlabel(r"$l / \xi_K$")
        ax_c.set_ylabel(r"$|\chi_l|\,\xi_K$")
        ax_c.set_title(r"(b) Universal cloud collapse ($\Sigma_\chi = -3/4$)")
        ax_c.set_xlim(0.07, 6.5)
        ax_c.set_ylim(2e-3, 12.0)
        ax_c.legend(loc="lower left", fontsize=7.8, ncol=2, handletextpad=0.3, columnspacing=0.8)

        outputs.append(_save_webp(fig, ASHIDA_DIR / "repro_fig2_kondo_cloud.webp"))

    # ------------------------------------------------------------------
    # Ashida Fig. 3 — Zero-T magnetization vs Bethe Ansatz (1802 Fig. 5)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.8, 4.3))
        x_dense = np.linspace(0.0, 3.0, 220)
        ax.plot(
            x_dense,
            kp.bethe_ansatz_magnetization(x_dense),
            "--",
            color=plotting.INK,
            lw=1.4,
            label="Bethe Ansatz (exact)",
        )
        for jv, col, mk in [(0.35, plotting.BLUE, "o"), (0.45, plotting.RUST, "^")]:
            sub = [r for r in bethe if abs(float(r["j_perp"]) - jv) < 1e-9]
            xs = _col(sub, "h_over_tk")
            ms = _col(sub, "m")
            tk = float(sub[0]["T_K"])
            ax.plot(
                xs,
                ms,
                f"-{mk}",
                color=col,
                ms=4.2,
                lw=1.3,
                label=rf"$j = {jv:.2f}$ ($T_K = {tk:.3f}$)",
            )
        ax.set_xlabel(r"$h_z / T_K$")
        ax.set_ylabel(r"magnetization $m = \langle s_{\mathrm{imp}}^z\rangle$")
        ax.set_title(r"Zero-$T$ magnetization vs. Bethe Ansatz ($L = 200$)")
        ax.set_xlim(0.0, 3.05)
        ax.set_ylim(0.0, 0.45)
        ax.legend(loc="upper left", fontsize=8.5)

        outputs.append(_save_webp(fig, ASHIDA_DIR / "repro_fig3_bethe_magnetization.webp"))

    # ------------------------------------------------------------------
    # Ashida Fig. 4 — Real-time Kondo quench SU(2) & aniso (1802 Fig. 4)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.0, 4.05))

        # (a) SU(2)-symmetric j = +/- 0.35
        for key, lbl, col in [
            ("su2_fm_m035", r"FM ($j = -0.35$)", plotting.BLUE),
            ("su2_afm_035", r"AFM ($j = +0.35$)", plotting.RUST),
        ]:
            sub = [r for r in rows2 if r["case"] == key]
            ax_a.plot(_col(sub, "t"), _col(sub, "sigma_z"), "-", color=col, lw=1.35, label=lbl)
        ax_a.axhline(0.0, color=plotting.GRAY, lw=0.65, ls=":")
        ax_a.set_xlabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_a.set_ylabel(r"$\langle\sigma_{\mathrm{imp}}^z(t)\rangle$")
        ax_a.set_title(r"(a) $\mathrm{SU}(2)$-symmetric quench ($L = 151$)")
        ax_a.set_xlim(0.0, 20.0)
        ax_a.set_ylim(-0.08, 1.05)
        ax_a.legend(loc="center right", fontsize=8.2)

        # (b) Anisotropic (0.1, 0.4) & (-0.4, 0.1) + FM inset
        sub_fm = [r for r in rows2 if r["case"] == "aniso_fm_m04_01"]
        sub_afm = [r for r in rows2 if r["case"] == "aniso_afm_01_04"]
        t_fm, sz_fm = _col(sub_fm, "t"), _col(sub_fm, "sigma_z")
        t_afm, sz_afm = _col(sub_afm, "t"), _col(sub_afm, "sigma_z")

        ax_b.plot(t_fm, sz_fm, "-", color=plotting.BLUE, lw=1.35, label=r"FM $(-0.4, 0.1)$")
        ax_b.plot(t_afm, sz_afm, "-", color=plotting.RUST, lw=1.35, label=r"AFM $(0.1, 0.4)$")
        ax_b.axhline(0.0, color=plotting.GRAY, lw=0.65, ls=":")
        ax_b.set_xlabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_b.set_ylabel(r"$\langle\sigma_{\mathrm{imp}}^z(t)\rangle$")
        ax_b.set_title(r"(b) Anisotropic quench ($L = 151$)")
        ax_b.set_xlim(0.0, 20.0)
        ax_b.set_ylim(-0.05, 1.05)
        ax_b.legend(loc="lower left", fontsize=8.2)

        ax_in = ax_b.inset_axes([0.36, 0.48, 0.59, 0.36])
        ax_in.set_facecolor("white")
        ax_in.plot(t_fm, sz_fm, "-", color=plotting.BLUE, lw=1.1)
        ax_in.set_xlim(0.0, 20.0)
        ax_in.set_ylim(0.96, 1.003)
        ax_in.set_yticks([0.96, 0.98, 1.00])
        ax_in.tick_params(labelsize=7)
        ax_in.set_title("FM zoom", fontsize=7.5, loc="left", pad=2)

        outputs.append(_save_webp(fig, ASHIDA_DIR / "repro_fig4_kondo_quench.webp"))

    # ------------------------------------------------------------------
    # Ashida Fig. 5 — Easy-plane quench & dynamical FM->AFM map (1801 Fig. 1)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(6.4, 5.8), gridspec_kw={"height_ratios": [1.05, 1.0]}
        )

        styles_b = [
            ("I_fm_m05_02", r"I: FM $(-0.5, 0.2)$", plotting.BLUE, "-"),
            ("II_afm_05_02", r"II: AFM $(0.5, 0.2)$", plotting.RUST, "--"),
            ("III_easyplane_m185_20", r"III: Easy-plane $(-1.85, 2.0)$", BROWN, "-"),
        ]
        for key, lbl, col, ls in styles_b:
            sub = [r for r in rows2 if r["case"] == key]
            ax_top.plot(_col(sub, "t"), _col(sub, "sigma_z"), ls, color=col, lw=1.25, label=lbl)
        ax_top.axhline(0.0, color=plotting.GRAY, lw=0.65, ls=":")
        ax_top.set_xlabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_top.set_ylabel(r"$\langle\sigma_{\mathrm{imp}}^z(t)\rangle$")
        ax_top.set_title(r"(a) Anisotropic quench magnetization ($L = 151$)")
        ax_top.set_xlim(0.0, 30.0)
        ax_top.set_ylim(-0.26, 1.05)
        ax_top.legend(loc="center right", fontsize=8.0)

        t_m = map2["t"]
        sites_m = map2["sites"]
        chiz = map2["chi_z"]
        signed_kw = plotting.signed_colors()
        im = ax_bot.imshow(
            chiz,
            origin="lower",
            aspect="auto",
            extent=[sites_m[0] - 0.5, sites_m[-1] + 0.5, t_m[0], t_m[-1]],
            cmap=signed_kw["cmap"],
            vmin=-0.015,
            vmax=0.015,
        )
        cbar = fig.colorbar(im, ax=ax_bot, pad=0.025, fraction=0.042)
        cbar.set_label(r"$\chi_l^z(t)$", fontsize=8.5)
        cbar.ax.tick_params(labelsize=7.5)
        ax_bot.set_xlabel(r"lattice site $l$")
        ax_bot.set_ylabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_bot.set_title(r"(b) Regime III spatiotemporal spin correlation $\chi_l^z(t)$")

        outputs.append(_save_webp(fig, ASHIDA_DIR / "repro_fig5_easyplane_crossover.webp"))

    # ------------------------------------------------------------------
    # Ashida Fig. 6 — Pure Anderson spin correlations (1904 Fig. 3)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.2), sharex=True)
        corr_panels = [
            (0, 0, "kondo_a", r"(a) Kondo: $U = 1,\,\Gamma = 0.16$"),
            (0, 1, "kondo_b", r"(b) Kondo: $U = 1,\,\Gamma = 0.04$"),
            (1, 0, "docc_c", r"(c) Double-occ: $U = 0.25,\,\Gamma = 0.04$"),
            (1, 1, "docc_d", r"(d) Double-occ: $U = 0.05,\,\Gamma = 0.04$"),
        ]
        for r_i, c_i, key, title in corr_panels:
            ax = axes[r_i, c_i]
            sub = [r for r in rows4 if r["panel"] == "corr" and r["case"] == key]
            sites = np.array([int(float(r["site"])) for r in sub])
            cx = _col(sub, "C_x")
            cy = _col(sub, "C_y")
            cz = _col(sub, "C_z")
            nd = float(sub[0]["n_d"])
            scale = 1e3 if key.startswith("docc") else 1.0
            mask = sites <= 40

            ax.axhline(0.0, color=plotting.GRAY, lw=0.65, ls=":")
            ax.plot(sites[mask], cx[mask] * scale, "-", color=plotting.BLUE, lw=1.2, label=r"$C_x$")
            ax.plot(
                sites[mask],
                cy[mask] * scale,
                "o",
                color=plotting.INK,
                ms=3.4,
                mfc="none",
                mew=0.85,
                label=r"$C_y$",
            )
            ax.plot(sites[mask], cz[mask] * scale, "+", color=plotting.RUST, ms=4.0, mew=0.95, label=r"$C_z$")
            ax.set_title(title, fontsize=9.2)
            ax.set_xlim(0.5, 40.5)
            if r_i == 1:
                ax.set_xlabel("lattice site $j$")
            ax.set_ylabel(r"$C_\alpha(j)\;[\times 10^{-3}]$" if scale > 1 else r"$C_\alpha(j)$")
            ax.text(
                0.56,
                0.24 if (r_i == 0 and c_i == 0) else 0.16,
                rf"$\langle n_d\rangle = {nd:.2f}$",
                transform=ax.transAxes,
                fontsize=8.2,
                color=plotting.GRAY,
            )
            if r_i == 0 and c_i == 0:
                ax.legend(loc="lower right", fontsize=8.0, ncol=3, handletextpad=0.25, columnspacing=0.7)

        outputs.append(_save_webp(fig, ASHIDA_DIR / "repro_fig6_anderson_corr.webp"))

    # ------------------------------------------------------------------
    # Ashida Fig. 7 — Pure Anderson spectral function (1904 Fig. 4)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.8, 3.6))
        spec_panels = [
            (ax_a, "kondo_b", r"(a) Kondo ($U = 1,\,\Gamma = 0.04$)", plotting.BLUE),
            (ax_b, "docc_d", r"(b) Double-occ ($U = 0.05,\,\Gamma = 0.04$)", plotting.RUST),
        ]
        for ax, key, title, col in spec_panels:
            sub = [r for r in rows4 if r["panel"] == "spec" and r["case"] == key]
            w = _col(sub, "omega")
            aw = _col(sub, "A_omega")
            ax.plot(w, aw, "-", color=col, lw=1.25)
            ax.fill_between(w, 0.0, np.maximum(aw, 0.0), color=col, alpha=0.14)
            ax.axvline(0.0, color=plotting.GRAY, lw=0.65, ls="--")
            ax.axvline(-0.5, color=plotting.GRAY, lw=0.65, ls=":")
            if key == "kondo_b":
                ax.axvline(+0.5, color=plotting.GRAY, lw=0.65, ls=":")
            ax.set_title(title)
            ax.set_xlabel(r"frequency $\omega\;[t_0]$")
            ax.set_ylabel(r"$\mathcal{A}(\omega)$")
            ax.set_xlim(-3.2, 3.2)
            ax.set_ylim(0.0, None)

        outputs.append(_save_webp(fig, ASHIDA_DIR / "repro_fig7_anderson_spectral.webp"))

    return outputs


# ============================================================================
# Page 3: shi_2019_anderson_holstein (3 figures)
# ============================================================================


def render_shi_figures() -> list[Path]:
    outputs: list[Path] = []
    rows = _load_csv("fig7_anderson_holstein.csv")
    col_map = {0.0: plotting.GRAY, 0.3: TEAL, 0.6: plotting.BLUE, 0.9: plotting.RUST, 1.2: plotting.INK}

    # ------------------------------------------------------------------
    # Shi Fig. 1 — Equilibrium polaron transition & Fock ED (1904 Fig. 5)
    # ------------------------------------------------------------------
    with plotting.style():
        eq_sub = [r for r in rows if r["panel"] == "eq_junction"]
        L_eq = int(float(eq_sub[0]["L_lead"]))
        g_eq = _col(eq_sub, "g_over_w")
        nd_eq = _col(eq_sub, "n_d")
        x_eq = _col(eq_sub, "x")

        ed_ex = [r for r in rows if r["panel"] == "ed_val" and r["method"] == "ed_exact"]
        ed_ng = [r for r in rows if r["panel"] == "ed_val" and r["method"] == "ed_ngs"]
        ed_ga = [r for r in rows if r["panel"] == "ed_val" and r["method"] == "ed_gaussian"]
        g_ed = _col(ed_ex, "g_over_w")
        dE_ng = np.maximum(_col(ed_ng, "energy") - _col(ed_ex, "energy"), 1e-12)
        dE_ga = np.maximum(_col(ed_ga, "energy") - _col(ed_ex, "energy"), 1e-12)

        fig, (ax_a, ax_ed) = plt.subplots(
            2, 1, figsize=(6.0, 5.5), gridspec_kw={"height_ratios": [1.4, 1.0]}
        )

        ax_a2 = ax_a.twinx()
        ax_a2.spines["top"].set_visible(False)
        ax_a2.spines["right"].set_visible(True)
        ax_a2.spines["right"].set_color(plotting.RUST)
        ax_a2.tick_params(axis="y", colors=plotting.RUST)

        (l1,) = ax_a.plot(
            g_eq,
            nd_eq,
            "o-",
            color=plotting.BLUE,
            lw=1.4,
            ms=4.2,
            label=rf"$\langle n_d\rangle$ ($L_{{\mathrm{{lead}}}} = {L_eq}$)",
        )
        (l2,) = ax_a2.plot(
            g_eq,
            x_eq,
            "s--",
            color=plotting.RUST,
            lw=1.3,
            ms=4.0,
            mfc="white",
            label=r"$\langle X\rangle$",
        )
        ax_a.set_title(r"(a) Equilibrium charge-state & polaron shift ($U = 0.05$)")
        ax_a.set_xlabel(r"coupling $g / \omega_b$")
        ax_a.set_ylabel(r"impurity occupation $\langle n_d\rangle$", color=plotting.BLUE)
        ax_a.tick_params(axis="y", colors=plotting.BLUE)
        ax_a2.set_ylabel(r"phonon displacement $\langle X\rangle$", color=plotting.RUST)
        ax_a.set_xlim(-0.02, 0.89)
        ax_a.set_ylim(-0.08, 2.15)
        ax_a2.set_ylim(-3.8, 0.35)
        ax_a.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="lower left", fontsize=8.2)

        ax_ed.semilogy(g_ed[1:], dE_ga[1:], "x--", color=plotting.GRAY, lw=1.2, ms=5.0, label=r"Pure Gaussian ($\lambda = 0$)")
        ax_ed.semilogy(g_ed[1:], dE_ng[1:], "o-", color=plotting.INK, lw=1.35, ms=4.0, label="Moving-polaron NGS")
        ax_ed.set_title(r"(b) Exact Fock ED validation ($L_{\mathrm{lead}} = 1,\,n_{\mathrm{ph},\max} = 16$)")
        ax_ed.set_xlabel(r"coupling $g / \omega_b$")
        ax_ed.set_ylabel(r"variational error $E - E_{\mathrm{ED}}$")
        ax_ed.set_xlim(0.10, 0.85)
        ax_ed.set_ylim(2e-7, 0.4)
        ax_ed.set_yticks([1e-6, 1e-4, 1e-2])
        ax_ed.legend(loc="lower right", fontsize=8.0)

        outputs.append(_save_webp(fig, SHI_DIR / "repro_fig1_eq_polaron.webp"))

    # ------------------------------------------------------------------
    # Shi Fig. 2 — THz-driven occupation, phonon & current (1904 Fig. 10)
    # ------------------------------------------------------------------
    with plotting.style():
        sub_ref = [
            r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - 0.6) < 1e-6
        ]
        t_ref = _col(sub_ref, "t")
        vb_ref = _col(sub_ref, "V_bias")
        vb_scaled = vb_ref / max(float(np.max(np.abs(vb_ref))), 1e-9)

        fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.6), sharex=True)
        ax_nd, ax_i = axes[0, 0], axes[0, 1]
        ax_x, ax_nb = axes[1, 0], axes[1, 1]

        # (a) Delta <n_d(t)> + shaded THz pulse
        ax_nd.axhline(0.0, color=plotting.GRAY, lw=0.6, ls=":")
        ax_nd.fill_between(t_ref, -0.068, -0.068 + 0.013 * vb_scaled, color=plotting.GRAY, alpha=0.22, lw=0)
        for gv in [0.3, 0.6, 0.9]:
            sub = [
                r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - gv) < 1e-6
            ]
            tv = _col(sub, "t")
            dnd = _col(sub, "n_d") - float(sub[0]["n_d"])
            ax_nd.plot(tv, dnd, "-", color=col_map[gv], lw=1.3, label=rf"$g/\omega_b = {gv:.1f}$")
        ax_nd.set_ylim(-0.084, 0.036)
        ax_nd.set_ylabel(r"$\langle n_d(t)\rangle - \langle n_d(0)\rangle$")
        ax_nd.set_title(r"(a) Impurity occupation $\Delta\langle n_d(t)\rangle$")
        ax_nd.legend(loc="lower right", fontsize=7.8)
        ax_nd.text(0.03, 0.06, r"THz pulse $V_{\mathrm{bias}}(t)$", transform=ax_nd.transAxes, fontsize=7.5, color=plotting.GRAY)

        # (b) Transient junction current I(t)
        ax_i.axhline(0.0, color=plotting.GRAY, lw=0.6, ls=":")
        for gv in [0.0, 0.3, 0.6, 0.9, 1.2]:
            sub = [
                r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - gv) < 1e-6
            ]
            tv = _col(sub, "t")
            Iv = _col(sub, "I_avg")
            ls = ":" if gv == 0.0 else "-"
            ax_i.plot(tv, Iv * 1e2, ls=ls, color=col_map[gv], lw=1.25, label=rf"$g/\omega_b = {gv:.1f}$")
        ax_i.set_ylabel(r"$I(t)\;[\times 10^{-2}\,t_0]$")
        ax_i.set_title(r"(b) Franck–Condon current suppression")
        ax_i.legend(loc="upper right", fontsize=7.4, ncol=2, columnspacing=0.65, handlelength=1.4)

        # (c) Coherent phonon displacement Delta <X(t)>
        ax_x.axhline(0.0, color=plotting.GRAY, lw=0.6, ls=":")
        for gv in [0.3, 0.6, 0.9]:
            sub = [
                r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - gv) < 1e-6
            ]
            tv = _col(sub, "t")
            dx = _col(sub, "x") - float(sub[0]["x"])
            ax_x.plot(tv, dx, "-", color=col_map[gv], lw=1.25, label=rf"$g/\omega_b = {gv:.1f}$")
        ax_x.set_xlabel(r"time $t\;[t_0^{-1}]$")
        ax_x.set_ylabel(r"$\langle X(t)\rangle - \langle X(0)\rangle$")
        ax_x.set_title(r"(c) Coherent phonon displacement $\Delta\langle X(t)\rangle$")
        ax_x.set_xlim(float(t_ref[0]), float(t_ref[-1]))

        # (d) Post-pulse phonon pumping Delta <n_b(t)>
        ax_nb.axhline(0.0, color=plotting.GRAY, lw=0.6, ls=":")
        for gv in [0.3, 0.6, 0.9, 1.2]:
            sub = [
                r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - gv) < 1e-6
            ]
            tv = _col(sub, "t")
            dnb = _col(sub, "n_b") - float(sub[0]["n_b"])
            ax_nb.plot(tv, dnb * 1e2, "-", color=col_map[gv], lw=1.25, label=rf"$g/\omega_b = {gv:.1f}$")
        ax_nb.set_xlabel(r"time $t\;[t_0^{-1}]$")
        ax_nb.set_ylabel(r"$\Delta\langle n_b(t)\rangle\;[\times 10^{-2}]$")
        ax_nb.set_title(r"(d) Post-pulse phonon pumping $\Delta\langle n_b(t)\rangle$")
        ax_nb.set_xlim(float(t_ref[0]), float(t_ref[-1]))

        outputs.append(_save_webp(fig, SHI_DIR / "repro_fig2_thz_pulse_dynamics.webp"))

    # ------------------------------------------------------------------
    # Shi Fig. 3 — Net charge Q(t) & moving-frame polaron (1904 Fig. 11)
    # ------------------------------------------------------------------
    with plotting.style():
        sub_mov = [
            r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - 0.9) < 1e-6
        ]
        sub_g0 = [
            r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - 0.0) < 1e-6
        ]
        sub_sta = [r for r in rows if r["panel"] == "frame_compare" and r["method"] == "static_frame"]
        sub_gau = [r for r in rows if r["panel"] == "frame_compare" and r["method"] == "pure_gaussian"]
        t_ref = _col(sub_mov, "t")

        fig, (ax_q, ax_l) = plt.subplots(
            2, 1, figsize=(6.1, 5.4), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]}
        )

        ax_q.axhline(0.0, color=plotting.GRAY, lw=0.6, ls=":")
        ax_q.plot(_col(sub_g0, "t"), _col(sub_g0, "Q_avg") * 1e2, ":", color=plotting.GRAY, lw=1.2, label=r"$g = 0$ (bare)")
        ax_q.plot(_col(sub_mov, "t"), _col(sub_mov, "Q_avg") * 1e2, "-", color=plotting.BLUE, lw=1.5, label=r"Moving ($\dot{\lambda}\neq 0$)")
        ax_q.plot(_col(sub_sta, "t"), _col(sub_sta, "Q_avg") * 1e2, "--", color=plotting.RUST, lw=1.35, label=r"Static ($\dot{\lambda} = 0$)")
        ax_q.plot(_col(sub_gau, "t"), _col(sub_gau, "Q_avg") * 1e2, "-.", color=plotting.INK, lw=1.25, label=r"Gaussian ($\lambda = 0$)")
        ax_q.set_ylabel(r"net charge $Q(t)\;[\times 10^{-2}]$")
        ax_q.set_title(r"(a) Net transported charge $Q(t)$ at $g/\omega_b = 0.9$")
        ax_q.set_ylim(-0.6, 4.15)
        ax_q.legend(loc="upper right", fontsize=8.0, ncol=2, columnspacing=0.8, handlelength=1.5)

        ax_l.axhline(0.0, color=plotting.GRAY, lw=0.6, ls=":")
        ax_l.plot(t_ref, _col(sub_mov, "lam_x"), "-", color=plotting.BLUE, lw=1.3, label=r"$\lambda_x(t)$")
        ax_l.plot(
            t_ref,
            _col(sub_mov, "lam_p") - float(sub_mov[0]["lam_p"]),
            "--",
            color=plotting.RUST,
            lw=1.2,
            label=r"$\Delta\lambda_p(t)$",
        )
        ax_l.set_xlabel(r"time $t\;[t_0^{-1}]$")
        ax_l.set_ylabel(r"polaron shift $\lambda(t)$")
        ax_l.set_title(r"(b) Self-consistent moving-frame polaron coordinates")
        ax_l.set_xlim(float(t_ref[0]), float(t_ref[-1]))
        ax_l.legend(loc="upper right", fontsize=8.0, ncol=2, columnspacing=0.8)

        outputs.append(_save_webp(fig, SHI_DIR / "repro_fig3_net_charge_moving_frame.webp"))

    return outputs


def main() -> None:
    all_out: list[Path] = []
    all_out.extend(render_wei_figures())
    all_out.extend(render_ashida_figures())
    all_out.extend(render_shi_figures())
    for p in all_out:
        print(f"Rendered {p.relative_to(REPO_ROOT)} ({p.stat().st_size // 1024} KB)")
    print(f"Total rendered: {len(all_out)} figures.")


if __name__ == "__main__":
    main()
