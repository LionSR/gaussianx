"""Generate spacious 1-to-1 benchmark gallery WebP figures for Ashida et al.

Reads the saved full-resolution (N_b = 80, N_grid = 1600) CSV datasets under
``benchmarks/boson_kondo/`` and renders each individual 1-to-1 comparison figure
to ``docs/assets/benchmarks/ashida_2019_boson_kondo/*.webp`` via
``docs.scripts.render_figure.render_figure_to_webp``.

Usage (from repository root):
    PYTHONPATH=src:. JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/boson_kondo/plot_gallery_figures.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import tempfile
import time

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting
from gaussianx.models import boson_kondo as bk

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "ashida_2019_boson_kondo"

INK = plotting.INK
BLUE = plotting.BLUE
RUST = plotting.RUST
GRAY = plotting.GRAY
TEAL = "#1F8A70"
AMBER = "#C97A16"


def _save_webp(fig: plt.Figure, filename: str, *, dpi: int = 220, max_width: int = 1400) -> Path:
    """Save figure to a temporary high-res PNG and convert to trimmed WebP."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    dst = ASSETS_DIR / filename
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_png = Path(tmpdir) / "fig.png"
        fig.savefig(tmp_png, dpi=dpi, facecolor="white")
        render_figure_to_webp(tmp_png, dst, dpi=dpi, max_width=max_width)
    plt.close(fig)
    return dst


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def render_fig1_splits(rows1: list[dict[str, str]]) -> None:
    """Split 1905.09615 App. Fig. 1, Fig. 1, and Fig. 2 into three crisp 1-to-1 figures."""
    with plotting.style():
        # ------------------------------------------------------------------
        # 1905.09615 App. Fig. 1: 87Rb(87s) potential V_mean(r) & bound states
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(6.8, 3.9))
        bath_r = [r for r in rows1 if r["panel"] == "bath"]
        r_a0 = np.array([float(r["x"]) for r in bath_r]) / 1000.0
        v_mean = np.array([float(r["y1"]) for r in bath_r])
        u1 = np.array([float(r["y2"]) for r in bath_r])
        u2 = np.array([float(r["y3"]) for r in bath_r])
        u3 = np.array([float(r["y4"]) for r in bath_r])

        ax.axhline(0.0, color=GRAY, lw=0.6, alpha=0.5)
        ax.plot(r_a0, u1, color=BLUE, lw=1.6, label=r"$\nu=1\;(-21.4\,\mathrm{kHz})$")
        ax.fill_between(r_a0, 0.0, u1, color=BLUE, alpha=0.16)
        ax.plot(r_a0, u2, color=TEAL, lw=1.45, label=r"$\nu=2\;(-13.7\,\mathrm{kHz})$")
        ax.fill_between(r_a0, 0.0, u2, color=TEAL, alpha=0.12)
        ax.plot(r_a0, u3, color=RUST, lw=1.3, label=r"$\nu=3\;(-3.8\,\mathrm{kHz})$")
        ax.set_xlim(1.5, 20.5)
        ax.set_ylim(-0.025, 0.032)
        ax.set_xlabel(r"$r\;[10^3\,a_0]$")
        ax.set_ylabel(r"Radial wavefunction $u_\nu(r)\;[a_0^{-1/2}]$")
        ax.set_title(r"$^{87}\mathrm{Rb}(87s)$ mean-field potential $V_{\mathrm{mean}}(r)$ & bound states")
        ax.legend(loc="upper right", fontsize=8.4)

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(True)
        ax_r.spines["right"].set_color(GRAY)
        ax_r.spines["right"].set_linewidth(0.55)
        ax_r.plot(r_a0, v_mean, color=INK, ls="--", lw=0.8, alpha=0.75)
        ax_r.set_ylim(-82.0, 52.0)
        ax_r.set_ylabel(r"$V_{\mathrm{mean}}(r)\;[\mathrm{kHz}]$", color=INK)
        ax_r.tick_params(axis="y", colors=INK, labelsize=8)
        ax_r.annotate(
            r"$-61.2\,\mathrm{kHz}$",
            xy=(13.59, -61.2),
            xytext=(15.0, -73.0),
            fontsize=8.2,
            color=INK,
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7),
        )
        _save_webp(fig, "repro_1905_09615_appfig1.webp")

        # ------------------------------------------------------------------
        # 1905.09615 Fig. 1: 2x3 XXZ Ramsey S(t) (+ inset |S(t)|) & A(omega)
        # ------------------------------------------------------------------
        fig, axes = plt.subplots(2, 3, figsize=(9.8, 5.5))
        col_specs = [
            ("xxz_6.0e+11", r"$\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$", 0.72, (-210.0, 35.0), (1e-2, 1.3)),
            ("xxz_1.2e+12", r"$\rho = 1.2\times 10^{12}\,\mathrm{cm}^{-3}$", 0.51, (-260.0, 35.0), (5e-3, 1.3)),
            ("xxz_3.0e+12", r"$\rho = 3\times 10^{12}\,\mathrm{cm}^{-3}$", 0.32, (-350.0, 35.0), (1e-5, 1.3)),
        ]
        for j, (key_s, col_title, t_hi, om_lim, inset_ylim) in enumerate(col_specs):
            # Top row: Re S(t), Im S(t) + inset |S(t)|
            ax_t = axes[0, j]
            sub_t = [r for r in rows1 if r["panel"] == "ramsey_time" and r["series"] == key_s]
            tx = np.array([float(r["x"]) for r in sub_t])
            reS = np.array([float(r["y1"]) for r in sub_t])
            imS = np.array([float(r["y2"]) for r in sub_t])
            absS = np.maximum(np.array([float(r["y3"]) for r in sub_t]), 1e-6)

            ax_t.axhline(0.0, color=GRAY, lw=0.5, alpha=0.45)
            ax_t.plot(tx, reS, color=BLUE, lw=1.25, label=r"$\mathrm{Re}\,S(t)$")
            ax_t.plot(tx, imS, color=RUST, ls="--", lw=1.15, label=r"$\mathrm{Im}\,S(t)$")
            ax_t.set_xlim(0.0, t_hi)
            ax_t.set_ylim(-0.70, 1.44)
            ax_t.set_yticks([-0.5, 0.0, 0.5, 1.0])
            ax_t.set_xlabel(r"$t\;[\mathrm{ms}]$")
            if j == 0:
                ax_t.set_ylabel(r"$S(t)$")
            ax_t.set_title(col_title, fontsize=9.6, loc="center", pad=5)
            ax_t.legend(loc="lower right", fontsize=7.2, handlelength=1.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

            ax_in = inset_axes(ax_t, width="53%", height="37%", loc="upper right", borderpad=0.45)
            ax_in.patch.set_alpha(1.0)
            ax_in.semilogy(tx, absS, color=INK, lw=1.05)
            ax_in.set_xlim(0.0, t_hi)
            ax_in.set_ylim(*inset_ylim)
            ax_in.set_xlabel(r"$t$", fontsize=6.6, labelpad=1)
            ax_in.set_ylabel(r"$|S(t)|$", fontsize=6.6, labelpad=1)
            ax_in.tick_params(labelsize=6.2)

            # Bottom row: A(omega) + vertical dashed Delta_MF
            ax_w = axes[1, j]
            sub_w = [r for r in rows1 if r["panel"] == "ramsey_spec" and r["series"] == key_s]
            om = np.array([float(r["x"]) for r in sub_w])
            A = np.array([float(r["y1"]) for r in sub_w])
            A_norm = A / max(float(np.max(A)), 1e-12)
            dmf = float(sub_w[0]["y2"])

            ax_w.plot(om, A_norm, color=BLUE, lw=1.35)
            ax_w.fill_between(om, 0.0, A_norm, color=BLUE, alpha=0.16)
            ax_w.axvline(dmf, color=BLUE, ls="--", lw=1.1, label=rf"$\Delta_{{\mathrm{{MF}}}} = {dmf:.1f}\,\mathrm{{kHz}}$")
            ax_w.set_xlim(*om_lim)
            ax_w.set_ylim(0.0, 1.15)
            ax_w.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
            if j == 0:
                ax_w.set_ylabel(r"$A(\omega) / A_{\max}$")
            ax_w.legend(loc="upper left", fontsize=7.3, handlelength=1.3, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

        _save_webp(fig, "repro_1905_09615_fig1.webp")

        # ------------------------------------------------------------------
        # 1905.09615 Fig. 2: Full interacting H vs noninteracting H_parallel
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(5.8, 4.4))
        sub_full = [r for r in rows1 if r["panel"] == "fig_rev" and r["series"] == "iso_full_3e12"]
        sub_mf = [r for r in rows1 if r["panel"] == "fig_rev" and r["series"] == "mf_par_3e12"]
        om_f = np.array([float(r["x"]) for r in sub_full])
        A_f = np.array([float(r["y1"]) for r in sub_full])
        A_m = np.array([float(r["y1"]) for r in sub_mf])
        A_f = A_f / max(float(np.max(A_f)), 1e-12)
        A_m = A_m / max(float(np.max(A_m)), 1e-12)

        ax.plot(om_f, A_f, color=BLUE, lw=1.55, label=r"Interacting $\hat{H}$")
        ax.fill_between(om_f, 0.0, A_f, color=BLUE, alpha=0.16)
        ax.plot(om_f, A_m, color=RUST, ls="--", lw=1.35, label=r"Noninteracting $\hat{H}_\parallel$")
        ax.set_xlim(-330.0, 35.0)
        ax.set_ylim(0.0, 1.12)
        ax.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$A(\omega) / A_{\max}$")
        ax.set_title(r"Interacting $\hat{H}$ vs. bare $\hat{H}_\parallel$ ($\rho = 3\times 10^{12}\,\mathrm{cm}^{-3}$)")
        ax.legend(loc="upper left", fontsize=8.8)
        _save_webp(fig, "repro_1905_09615_fig2_rev.webp")


def render_fig2_mobile_vs_static(rows2: list[dict[str, str]]) -> None:
    """Re-render 1905.08523 Fig. 2 (already 1-to-1) with refined spacing and matched aspect."""
    with plotting.style():
        fig = plt.figure(figsize=(8.8, 6.4))
        gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.34)
        rhos_f2 = [
            (1.8e12, TEAL, "-", r"$\rho = 1.8\times 10^{12}\,\mathrm{cm}^{-3}$"),
            (3.0e12, BLUE, "--", r"$\rho = 3.0\times 10^{12}\,\mathrm{cm}^{-3}$"),
            (6.0e12, RUST, ":", r"$\rho = 6.0\times 10^{12}\,\mathrm{cm}^{-3}$"),
        ]

        # (a) Mobile A(omega)
        ax = fig.add_subplot(gs[0, 0])
        for rho, col, ls, lbl in rhos_f2:
            sub = [r for r in rows2 if r["panel"] == "spectrum" and abs(float(r["rho"]) - rho) < 1e8]
            om = np.array([float(r["x"]) for r in sub])
            A = np.array([float(r["mobile"]) for r in sub])
            A_norm = A / max(float(np.max(A)), 1e-12)
            dmf = float(sub[0]["extra1"])
            ax.plot(om, A_norm, color=col, ls=ls, lw=1.25, label=lbl)
            ax.fill_between(om, 0.0, A_norm, color=col, alpha=0.10)
            ax.axvline(dmf, color=col, ls=":", lw=0.9, alpha=0.8)
        ax.set_xlim(-460.0, 20.0)
        ax.set_ylim(0.0, 1.15)
        ax.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$A(\omega) / A_{\max}$")
        ax.set_title(r"(a) Mobile bath $A(\omega)$ (isotropic $\mathrm{SU}(2)$, $h_z=0$)")
        ax.legend(loc="upper left", fontsize=7.6)

        # (b) Mobile sustained m_z(t) as 3 clean stacked subpanels
        gs_b = gs[0, 1].subgridspec(3, 1, hspace=0.12)
        axes_b = [fig.add_subplot(gs_b[i, 0]) for i in range(3)]
        for i, ((rho, col, _, lbl), axb) in enumerate(zip(rhos_f2, axes_b)):
            sub = [r for r in rows2 if r["panel"] == "mz_mobile" and abs(float(r["rho"]) - rho) < 1e8]
            tx = np.array([float(r["x"]) for r in sub])
            mz = np.array([float(r["mobile"]) for r in sub])
            axb.plot(tx, mz, color=col, lw=1.05)
            ymin = max(0.45, math.floor((float(np.min(mz)) - 0.07) * 20.0) / 20.0)
            axb.set_xlim(0.0, 0.32)
            axb.set_ylim(ymin, 1.04)
            axb.set_yticks([round(ymin + 0.05, 2), 1.0])
            axb.text(
                0.315,
                ymin + 0.015,
                lbl,
                ha="right",
                va="bottom",
                fontsize=7.3,
                color=col,
                bbox=dict(facecolor="white", alpha=0.90, edgecolor="none", pad=1.2),
            )
            if i == 0:
                axb.set_title(r"(b) Mobile bath: sustained central-spin oscillations")
            if i == 1:
                axb.set_ylabel(r"$m_z(t)$")
            if i < 2:
                axb.tick_params(labelbottom=False)
            else:
                axb.set_xlabel(r"$t\;[\mathrm{ms}]$")

        # (c) Static m -> inf A(omega)
        ax = fig.add_subplot(gs[1, 0])
        for rho, col, ls, lbl in rhos_f2:
            sub = [r for r in rows2 if r["panel"] == "spectrum" and abs(float(r["rho"]) - rho) < 1e8]
            om = np.array([float(r["x"]) for r in sub])
            A_st = np.array([float(r["static"]) for r in sub])
            A_st = A_st / max(float(np.max(A_st)), 1e-12)
            m_om = float(sub[0]["extra2"])
            ax.plot(om, A_st, color=col, ls=ls, lw=1.3, label=lbl)
            ax.fill_between(om, 0.0, A_st, color=col, alpha=0.10)
            ax.axvline(m_om, color=col, ls=":", lw=0.9, alpha=0.8)
        ax.set_xlim(-460.0, 20.0)
        ax.set_ylim(0.0, 1.15)
        ax.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$A_{m\to\infty}(\omega) / A_{\max}$")
        ax.set_title(r"(c) Immobile bath ($m\to\infty$ MC): broad featureless spectrum")
        ax.legend(loc="upper left", fontsize=7.6)

        # (d) Static m -> inf rapid m_z(t) damping + single realizations at rho = 6e12
        ax = fig.add_subplot(gs[1, 1])
        sub_6 = [r for r in rows2 if r["panel"] == "mz_static" and abs(float(r["rho"]) - 6.0e12) < 1e8]
        tx6 = np.array([float(r["x"]) for r in sub_6])
        ax.plot(tx6, [float(r["static"]) for r in sub_6], color=GRAY, ls="--", lw=0.65, alpha=0.55, label=r"Single MC ($6\times 10^{12}$)")
        ax.plot(tx6, [float(r["extra1"]) for r in sub_6], color=AMBER, ls=":", lw=0.65, alpha=0.55)
        for rho, col, ls, lbl in rhos_f2:
            sub = [r for r in rows2 if r["panel"] == "mz_static" and abs(float(r["rho"]) - rho) < 1e8]
            tx = np.array([float(r["x"]) for r in sub])
            mz = np.array([float(r["mobile"]) for r in sub])
            ax.plot(tx, mz, color=col, ls=ls, lw=1.65, label=lbl)
        ax.axhline(0.0, color=GRAY, lw=0.5, alpha=0.5)
        ax.set_xlim(0.0, 0.32)
        ax.set_ylim(-0.46, 1.08)
        ax.set_xlabel(r"$t\;[\mathrm{ms}]$")
        ax.set_ylabel(r"$m_z^{m\to\infty}(t)$")
        ax.set_title(r"(d) Immobile bath ($m\to\infty$ MC): rapid dephasing ($t\lesssim 0.03\,\mathrm{ms}$)")
        ax.legend(loc="lower right", fontsize=7.1, ncol=2)

        _save_webp(fig, "repro_fig2_mobile_vs_static.webp")


def render_fig3_splits(rows3: list[dict[str, str]]) -> None:
    """Split 1905.08523 Fig. 3, 1905.08523 Fig. 5, and 1905.09615 Fig. 4 into three 1-to-1 figures."""
    with plotting.style():
        # ------------------------------------------------------------------
        # 1905.08523 Fig. 3: Spectral autocorrelation C(nu)/C(0) + peak shift inset
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(6.8, 4.1))
        om_b_val = 22.0
        for kind_k, col, ls, lbl in [
            ("ac_iso_3.0e12", BLUE, "-", r"Full $\hat{H}$, $\rho = 3.0\times 10^{12}\,\mathrm{cm}^{-3}$"),
            ("ac_iso_1.2e12", TEAL, "--", r"Full $\hat{H}$, $\rho = 1.2\times 10^{12}\,\mathrm{cm}^{-3}$"),
            ("ac_MF", RUST, ":", r"Quadratic $C_{\mathrm{MF}}(\nu)$"),
        ]:
            sub = [r for r in rows3 if r["kind"] == kind_k]
            nu_v = np.array([float(r["x"]) for r in sub])
            c_v = np.array([float(r["y"]) for r in sub])
            ax.plot(nu_v, c_v, color=col, ls=ls, lw=1.5, label=lbl)
            om_b_val = float(sub[0]["y2"])

        for n_mult in (1, 2, 3, 4):
            x_m = n_mult * om_b_val
            ax.axvline(x_m, color=RUST, ls="-.", lw=0.75, alpha=0.55)
            lbl_m = r"$\omega_b$" if n_mult == 1 else rf"${n_mult}\omega_b$"
            ax.text(x_m, -1.03, lbl_m, ha="center", va="bottom", fontsize=8.0, color=INK, bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0))

        ax.axhline(0.0, color=GRAY, lw=0.55, alpha=0.45)
        ax.set_xlim(0.0, 98.0)
        ax.set_ylim(-1.12, 1.88)
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.set_xlabel(r"Detuning $\nu\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$C(\nu) / C(0)$")
        ax.set_title(r"Spectral autocorrelation $C(\nu)$ & molecular peak shift ($\omega_b = 22.0\,\mathrm{kHz}$)")
        ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        ax_in = inset_axes(ax, width="41%", height="32%", loc="upper right", borderpad=0.75)
        sh_rows = [r for r in rows3 if r["kind"] == "autocorr_shift"]
        rho_sh = np.array([float(r["x"]) for r in sh_rows]) / 1e12
        d_om = np.array([float(r["y2"]) for r in sh_rows])
        ax_in.patch.set_alpha(0.96)
        ax_in.plot(rho_sh, d_om, "o-", color=TEAL, lw=1.25, ms=4.2)
        ax_in.set_xlim(0.4, 6.6)
        ax_in.set_ylim(2.0, 6.5)
        ax_in.set_xlabel(r"$\rho\;[10^{12}\,\mathrm{cm}^{-3}]$", fontsize=7.2, labelpad=1.5)
        ax_in.set_ylabel(r"$\omega_s - \omega_b\;[\mathrm{kHz}]$", fontsize=7.2, labelpad=1.5)
        ax_in.tick_params(labelsize=6.8)
        _save_webp(fig, "repro_1905_08523_fig3.webp")

        # ------------------------------------------------------------------
        # 1905.08523 Fig. 5: 1x2 sqrt(rho) & sqrt(2) scaling + Zeeman shift delta_omega(h_z)
        # ------------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.4))

        # (a) Density scaling & anisotropy ratio
        r_iso = [r for r in rows3 if r["kind"] == "freq_iso"]
        r_xxz = [r for r in rows3 if r["kind"] == "freq_xxz"]
        rho_i = np.array([float(r["x"]) for r in r_iso]) / 1e12
        om_i = np.array([float(r["y"]) for r in r_iso])
        rho_x = np.array([float(r["x"]) for r in r_xxz]) / 1e12
        om_x = np.array([float(r["y"]) for r in r_xxz])
        a_iso = float(np.sum(np.sqrt(rho_i) * om_i) / np.sum(rho_i))
        a_xxz = float(np.sum(np.sqrt(rho_x) * om_x) / np.sum(rho_x))

        rho_line = np.linspace(0.0, 6.2, 200)
        ax1.plot(rho_line, a_xxz * np.sqrt(rho_line), color=BLUE, ls="--", lw=1.2, alpha=0.85)
        ax1.plot(rho_line, a_iso * np.sqrt(rho_line), color=RUST, ls="--", lw=1.2, alpha=0.85)
        ax1.plot(rho_x, om_x, "o", color=BLUE, ms=5.2, label=rf"XXZ ($g^\perp = \sqrt{{2}}g^\parallel$): ${a_xxz:.0f}\sqrt{{\rho_{{12}}}}$")
        ax1.plot(rho_i, om_i, "s", color=RUST, ms=4.8, label=rf"SU(2) ($g^\perp = g^\parallel$): ${a_iso:.0f}\sqrt{{\rho_{{12}}}}$")
        ax1.text(
            3.65,
            135.0,
            rf"Slope ratio: ${a_xxz / a_iso:.3f}$" + "\n" + rf"($\sqrt{{2}} = {math.sqrt(2):.3f}$)",
            fontsize=8.2,
            color=INK,
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.5),
        )
        ax1.set_xlim(0.0, 6.3)
        ax1.set_ylim(0.0, 840.0)
        ax1.set_xlabel(r"Density $\rho\;[10^{12}\,\mathrm{cm}^{-3}]$")
        ax1.set_ylabel(r"$\omega_{\mathrm{mag}}\;[\mathrm{kHz}]$")
        ax1.set_title(r"(a) Precession frequency $\sqrt{\rho}$ scaling ($h_z = 0$)")
        ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

        # (b) Zeeman shift delta_omega(h_z) vs bare -h_z
        zh = [r for r in rows3 if r["kind"] == "zeeman_hi"]
        zl = [r for r in rows3 if r["kind"] == "zeeman_lo"]
        hz_x = np.array([float(r["x"]) for r in zh])
        dw_hi = np.array([float(r["y"]) for r in zh])
        dw_lo = np.array([float(r["y"]) for r in zl])
        hz_line = np.linspace(-65.0, 65.0, 100)
        ax2.axhline(0.0, color=GRAY, lw=0.5, alpha=0.45)
        ax2.axvline(0.0, color=GRAY, lw=0.5, alpha=0.45)
        ax2.plot(hz_line, -hz_line, color=INK, ls="--", lw=1.2, label=r"Bare scaling $\delta\omega = -h_z$")
        ax2.plot(hz_x, dw_lo, "s-", color=RUST, lw=1.35, ms=4.8, label=r"Gaussian TDVP ($\lambda = 120\,\mathrm{kHz}$)")
        ax2.plot(hz_x, dw_hi, "o-", color=BLUE, lw=1.35, ms=4.8, label=r"Gaussian TDVP ($\lambda = 566\,\mathrm{kHz}$)")
        ax2.set_xlim(-70.0, 70.0)
        ax2.set_ylim(-75.0, 82.0)
        ax2.set_xlabel(r"Magnetic field $h_z\;[\mathrm{kHz}]$")
        ax2.set_ylabel(r"Frequency shift $\delta\omega\;[\mathrm{kHz}]$")
        ax2.set_title(r"(b) Zeeman shift ($\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$, XXZ)")
        ax2.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
        _save_webp(fig, "repro_1905_08523_fig5.webp")

        # ------------------------------------------------------------------
        # 1905.09615 Fig. 4: 2x1 Zeeman spectra m_z~(delta_omega) & dynamics m_z(t)
        # ------------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.5, 6.8))
        traces = {}
        for hz_lbl in ("-62", "+0", "+62"):
            sub = [r for r in rows3 if r["kind"] == f"zeeman_trace_{hz_lbl}"]
            traces[hz_lbl] = (
                np.array([float(r["x"]) for r in sub]),
                np.array([float(r["y"]) for r in sub]),
            )

        with jax.enable_x64():
            om_grid = jnp.linspace(200.0, 520.0, 1281)
            specs = {}
            for hz_lbl, (tx, mz) in traces.items():
                sp = np.asarray(
                    bk.magnetization_spectrum(jnp.asarray(tx), jnp.asarray(mz), om_grid, subtract_mean=True, hann=True)
                )
                specs[hz_lbl] = sp
            om_np = np.asarray(om_grid)
            om0 = float(om_np[int(np.argmax(specs["+0"]))])

        z_styles = [
            ("+62", BLUE, "--", r"$h_z = +62\,\mathrm{kHz}$", -62.0),
            ("+0", TEAL, "-", r"$h_z = 0\,\mathrm{kHz}$", 0.0),
            ("-62", "#22A06B", "-.", r"$h_z = -62\,\mathrm{kHz}$", +62.0),
        ]
        # Normalize spectra cleanly by global maximum for legible comparison
        sp_max = max(float(np.max(v)) for v in specs.values())
        for hz_lbl, col, ls, lbl, bare_shift in z_styles:
            d_om = om_np - om0
            sp_n = specs[hz_lbl] / max(sp_max, 1e-12)
            ax1.plot(d_om, sp_n, color=col, ls=ls, lw=1.5, label=lbl)
            ax1.fill_between(d_om, 0.0, sp_n, color=col, alpha=0.14)
            ax1.axvline(bare_shift, color=col, ls=":", lw=1.0, alpha=0.7)
        ax1.set_xlim(-130.0, 130.0)
        ax1.set_ylim(0.0, 1.16)
        ax1.set_xlabel(r"$\delta\omega = \omega - \omega_0\;[\mathrm{kHz}]$")
        ax1.set_ylabel(r"$\tilde{m}_z(\omega)$ (norm.)")
        ax1.set_title(r"(a) Spin Fourier spectra ($\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$, $\lambda = 566\,\mathrm{kHz}$)")
        ax1.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        for hz_lbl, col, ls, lbl, _ in reversed(z_styles):
            tx, mz = traces[hz_lbl]
            ax2.plot(tx, mz, color=col, ls=ls, lw=1.25, label=lbl)
        ax2.set_xlim(0.0, 0.25)
        ax2.set_ylim(0.64, 1.05)
        ax2.set_xlabel(r"$t\;[\mathrm{ms}]$")
        ax2.set_ylabel(r"$m_z(t)$")
        ax2.set_title(r"(b) Real-time Rydberg electron spin dynamics")
        ax2.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="none")
        _save_webp(fig, "repro_1905_09615_fig4_zeeman.webp")


def render_fig4_validation(rows4: list[dict[str, str]]) -> None:
    """Re-render standalone exact N_b=2 Fock ED validation & App. A ground state cleanly."""
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))

        # (a) N_b = 2 real-time TDVP vs exact Fock ED
        ax = axes[0]
        sub_rt = [r for r in rows4 if r["panel"] == "rt_ed"]
        tx = np.array([float(r["x"]) for r in sub_rt])
        mz_v = np.array([float(r["y_var"]) for r in sub_rt])
        mz_e = np.array([float(r["y_ed"]) for r in sub_rt])
        S_v = np.array([float(r["y2_var"]) for r in sub_rt])
        S_e = np.array([float(r["y2_ed"]) for r in sub_rt])
        E_dr = float(np.max(np.array([float(r["extra"]) for r in sub_rt])))
        exp_e = int(math.floor(math.log10(max(E_dr, 1e-30))))
        mant_e = E_dr / (10.0**exp_e)

        ax.plot(tx, mz_e, color=INK, lw=1.65, label=r"$m_z(t)$ exact Fock ED")
        ax.plot(tx, mz_v, color=BLUE, ls="--", lw=1.35, label=r"$m_z(t)$ Gaussian TDVP")
        ax.plot(tx, S_e, color=GRAY, lw=1.45, label=r"$|S(t)|$ exact Fock ED")
        ax.plot(tx, S_v, color=RUST, ls=":", lw=1.45, label=r"$|S(t)|$ BosonKet")
        ax.set_xlim(0.0, 12.0)
        ax.set_ylim(0.26, 1.04)
        ax.set_xlabel(r"Dimensionless time $t$")
        ax.set_ylabel(r"$m_z(t),\;|S(t)|$")
        ax.set_title(r"(a) Exact $N_b = 2$ Fock ED vs. Gaussian TDVP")
        ax.legend(loc="lower left", fontsize=7.4, ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
        ax.text(
            11.8,
            0.99,
            rf"$\max|\Delta E(t)| = {mant_e:.1f}\times 10^{{{exp_e}}}$",
            ha="right",
            va="top",
            fontsize=7.8,
            color=INK,
            bbox=dict(facecolor="white", alpha=0.90, edgecolor="none", pad=1.4),
        )

        # (b) Imaginary-time ground-state energy & magnetization across h_z & anisotropy
        ax = axes[1]
        sub_gs = [r for r in rows4 if r["panel"] == "gs_ite"]
        aniso_specs = [
            ("aniso_0.0000", GRAY, ":", r"$g^\perp / g^\parallel = 0$"),
            ("aniso_1.0000", RUST, "--", r"$g^\perp / g^\parallel = 1$"),
            ("aniso_1.4142", BLUE, "-", r"$g^\perp / g^\parallel = \sqrt{2}$"),
        ]
        for ser, col, ls, lbl in aniso_specs:
            s_rows = [r for r in sub_gs if r["series"] == ser]
            hz_g = np.array([float(r["x"]) for r in s_rows])
            Ev = np.array([float(r["y_var"]) for r in s_rows])
            Ee = np.array([float(r["y_ed"]) for r in s_rows])
            ax.plot(hz_g, Ev, color=col, ls=ls, lw=1.45, label=lbl + " (ITE)")
            ax.plot(hz_g, Ee, "o", color=col, ms=3.5, mfc="none", mew=0.9)
        ax.set_xlim(-1.05, 1.45)
        ax.set_ylim(-0.62, 0.56)
        ax.set_xlabel(r"Zeeman field $h_z$")
        ax.set_ylabel(r"Ground-state energy $E_{\mathrm{GS}}$ (circles: ED)")
        ax.set_title(r"(b) App. A imaginary-time ground state (two-sector ITE)")
        ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        ax_mz = inset_axes(
            ax,
            width="41%",
            height="37%",
            loc="upper left",
            bbox_to_anchor=(0.10, 0.0, 0.90, 0.99),
            bbox_transform=ax.transAxes,
            borderpad=0.45,
        )
        ax_mz.patch.set_alpha(0.95)
        for ser, col, ls, _ in aniso_specs:
            s_rows = [r for r in sub_gs if r["series"] == ser]
            hz_g = np.array([float(r["x"]) for r in s_rows])
            mzv = np.array([float(r["y2_var"]) for r in s_rows])
            mze = np.array([float(r["y2_ed"]) for r in s_rows])
            ax_mz.plot(hz_g, mzv, color=col, ls=ls, lw=1.15)
            ax_mz.plot(hz_g, mze, "o", color=col, ms=2.5, mfc="none", mew=0.7)
        ax_mz.set_xlabel(r"$h_z$", fontsize=6.8, labelpad=1)
        ax_mz.set_ylabel(r"$\langle\sigma_e^z\rangle_{\mathrm{GS}}$", fontsize=6.8, labelpad=1)
        ax_mz.set_ylim(-1.18, 1.18)
        ax_mz.tick_params(labelsize=6.3)

        _save_webp(fig, "repro_fig4_validation_and_ground.webp")


def main() -> None:
    t0 = time.perf_counter()
    rows1 = _read_csv(BENCH_DIR / "fig1_ramsey.csv")
    rows2 = _read_csv(BENCH_DIR / "fig2_mobile_vs_static.csv")
    rows3 = _read_csv(BENCH_DIR / "fig3_scaling.csv")
    rows4 = _read_csv(BENCH_DIR / "fig4_validation.csv")

    print("[1/4] Rendering arXiv:1905.09615 App. Fig. 1, Fig. 1 & Fig. 2...")
    render_fig1_splits(rows1)
    print("[2/4] Rendering arXiv:1905.08523 Fig. 2 (mobile vs. static MC)...")
    render_fig2_mobile_vs_static(rows2)
    print("[3/4] Rendering arXiv:1905.08523 Figs. 3 & 5 + arXiv:1905.09615 Fig. 4...")
    render_fig3_splits(rows3)
    print("[4/4] Rendering standalone exact N_b = 2 Fock ED validation & ground state...")
    render_fig4_validation(rows4)
    print(f"Done: rendered all 8 Boson-Kondo WebP figures in {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    main()
