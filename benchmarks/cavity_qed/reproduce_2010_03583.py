"""Reproduce Ashida, Imamoglu & Demler (PRL 126, 153603 (2021), arXiv:2010.03583).

Generates all five published figures 1-to-1 (Figs. 1, 2, 3, S1, S2) together with
CSV summaries and WebP gallery assets:
- Fig. 1: Effective length scale xi_g(g) and exact periodic electron-polariton
  spectrum across g/omega_c in [10^-2, 10^2] (plus BosonGaussian variational audit).
- Fig. 2: Exact electron-polariton bands at g/omega_c in {0.1, 1, 10, 100} and
  lowest-band AD-frame vs Coulomb-gauge tight-binding comparison.
- Fig. 3: Deep (lam=50, mu=95) and shallow (lam=3, mu=3.85) double-well dipole
  spectra at photon cutoff n_c = 100 comparing AD frame vs PZW frame.
- Fig. S1: Linear vs circular polarization effective length scale xi_g(g).
- Fig. S2: Photon-number cutoff n_c in [0, 100] convergence at g/omega_c in
  {2, 5, 10, 50} comparing AD frame vs PZW frame.

Note on Fig. 1-2 potential depth (tracked in LionSR/gaussianx#134):
The captions state v = 5, d = 4 in units omega_c = hbar = m = 1, whereas the
published plots use the dimensionless-cell rescaling v = 5 / d^2 = 5/16 = 0.3125
(reproducing Fig. 2(a-e) to < 1 px). This script uses v = 5/16 for 1-to-1 figure
reproduction and records both v = 5/16 and literal v = 5 in CSV diagnostics.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from gaussianx import plotting
from gaussianx.models import cavity_qed

OUT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "ashida_2021_cavity_qed"

V_PLOT = 5.0 / 16.0  # rescaled v = 5 / d^2 matching published Figs. 1 & 2 (see #134)
D_LAT = 4.0


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _save_pdf_and_webp(fig: plt.Figure, stem: str, *, dpi: int = 220) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor("white")
    for ax in fig.axes:
        ax.set_facecolor("white")
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_tmp = OUT_DIR / f".{stem}.tmp.png"
    webp_path = ASSETS_DIR / f"{stem}.webp"
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(png_tmp, dpi=dpi, bbox_inches="tight", facecolor="white")
    with Image.open(png_tmp) as im:
        im.convert("RGB").save(webp_path, format="WEBP", quality=90, method=6)
    png_tmp.unlink()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: xi_g(g) and periodic electron-polariton spectrum vs g/omega_c
# ---------------------------------------------------------------------------


def make_fig1() -> None:
    print("Computing Fig. 1 (periodic electron-polariton spectrum vs g/omega_c)...", flush=True)
    g_vals = np.geomspace(1e-2, 1e2, 72)
    k_vals = np.linspace(0.0, math.pi / D_LAT, 6)
    n_show = 28

    xi_vals = np.asarray(cavity_qed.ad_frame_params(jnp.asarray(g_vals), polarization="linear").xi_g)

    spec = np.zeros((len(g_vals), len(k_vals), n_show), dtype=np.float64)
    csv_rows: list[dict] = []
    # Cache JIT-compiled vectorized k-sweep solvers per (m_cut, n_c) regime
    k_j = jnp.asarray(k_vals)

    def _make_solver(mc: int, nc: int):
        return jax.jit(
            jax.vmap(
                lambda k, g_s: cavity_qed.periodic_cavity_spectrum(
                    k, g_s, v=V_PLOT, d=D_LAT, m_cut=mc, n_c=nc, frame="ad", n_states=n_show
                ),
                in_axes=(0, None),
            )
        )

    solvers = {(mc, nc): _make_solver(mc, nc) for mc, nc in ((16, 14), (24, 10), (44, 6))}
    for ig, g in enumerate(g_vals):
        # Adaptive plane-wave cutoff: localized ESC states need larger m_cut, smaller n_c
        key = (16, 14) if g < 5.0 else ((24, 10) if g < 30.0 else (44, 6))
        spec[ig] = np.asarray(solvers[key](k_j, float(g)))
        if ig % 6 == 0 or ig == len(g_vals) - 1:
            vg = cavity_qed.ad_gaussian_photon_periodic(float(g), k=0.0, v=V_PLOT, d=D_LAT, m_cut=key[0])
            csv_rows.append(
                {
                    "g": round(float(g), 6),
                    "xi_g": round(float(xi_vals[ig]), 6),
                    "E0_k0": round(float(spec[ig, 0, 0]), 6),
                    "E0_kpi": round(float(spec[ig, -1, 0]), 6),
                    "E1_k0": round(float(spec[ig, 0, 1]), 6),
                    "E_boson_gaussian_k0": round(float(vg.energy), 6),
                    "var_gap": f"{float(vg.energy) - float(spec[ig, 0, 0]):.3e}",
                    "gaussian_n_ph": f"{float(vg.mean_photon_number):.3e}",
                }
            )
    _write_csv(OUT_DIR / "fig1_periodic_spectrum.csv", csv_rows)

    cmap = mpl.colormaps["viridis"]
    norm = mpl.colors.Normalize(vmin=0.0, vmax=math.pi / D_LAT)

    with plotting.style():
        fig = plt.figure(figsize=(6.4, 6.2))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 3.3])
        ax_top = fig.add_subplot(gs[0])
        ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

        # Light blue ESC shading in top panel
        gx = np.geomspace(1e-2, 1e2, 200)
        shade = np.clip((np.log10(gx) + 0.5) / 2.5, 0.0, 1.0)
        for i in range(len(gx) - 1):
            if shade[i] > 0:
                ax_top.axvspan(gx[i], gx[i + 1], color="#6b8cff", alpha=0.22 * shade[i], lw=0)
        ax_top.plot(g_vals, xi_vals, color="#1a1a1a", lw=1.6)
        ax_top.set_ylabel(r"$\xi_g$")
        ax_top.set_ylim(0.0, 0.48)
        ax_top.set_yticks([0.0, 0.2, 0.4])
        ax_top.text(28.0, 0.20, r"$\propto 1/g^{1/2}$", fontsize=10.5, color="#1a1a1a")
        plt.setp(ax_top.get_xticklabels(), visible=False)

        for n in range(n_show):
            for ik in range(len(k_vals) - 1, -1, -1):
                ax_bot.plot(
                    g_vals,
                    spec[:, ik, n],
                    color=cmap(norm(k_vals[ik])),
                    lw=0.95,
                    alpha=0.92,
                )
        ax_bot.set_xscale("log")
        ax_bot.set_yscale("log")
        ax_bot.set_xlim(1e-2, 1e2)
        ax_bot.set_ylim(0.055, 4.8)
        ax_bot.set_xlabel(r"Coupling strength $g / \omega_c$")
        ax_bot.set_ylabel(r"Energy $E / \omega_c$")
        ax_bot.text(32.0, 0.46, r"$\propto 1/g$", fontsize=11.0, color="#1a1a1a")
        ax_bot.text(
            26.0,
            2.15,
            "ESC localized\nharmonic wells",
            fontsize=8.8,
            color="#1f3b73",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="#eef3ff", ec="#9eb6e8", lw=0.8),
        )

        # Compact inset colorbar for Bloch wavevector k
        cax = ax_bot.inset_axes([0.16, 0.11, 0.032, 0.20])
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_ticks([0.0, math.pi / D_LAT])
        cbar.set_ticklabels([r"$0$", r"$\pi/d$"])
        cbar.ax.yaxis.set_ticks_position("left")
        cax.set_ylabel(r"$k$", rotation=0, labelpad=12, fontsize=10)

        _save_pdf_and_webp(fig, "repro_fig1_periodic_spectrum")


# ---------------------------------------------------------------------------
# Figure 2: Electron-polariton bands (a-d) and tight-binding comparison (e)
# ---------------------------------------------------------------------------


def make_fig2() -> None:
    print("Computing Fig. 2 (polariton bands and AD vs Coulomb tight-binding)...", flush=True)
    k_grid = np.linspace(-math.pi / D_LAT, math.pi / D_LAT, 81)
    k_j = jnp.asarray(k_grid)
    cmap = mpl.colormaps["viridis"]
    norm = mpl.colors.Normalize(vmin=0.0, vmax=math.pi / D_LAT)

    # Bare g=0 bands + photon replicas (for gray dashed overlays in a-c)
    bare_matter = np.asarray(
        jax.vmap(lambda k: cavity_qed.periodic_bloch_bands(k, v=V_PLOT, d=D_LAT, m_cut=18)[0][:8])(k_j)
    )
    bare_replicas = []
    for n_ph in range(6):
        bare_replicas.append(bare_matter + float(n_ph))
    bare_all = np.sort(np.concatenate(bare_replicas, axis=-1), axis=-1)

    panel_specs = [
        ("(a)", 0.1, 16, 16, 18, (0.0, 5.2), 1.0),
        ("(b)", 1.0, 16, 18, 18, (0.0, 5.2), 1.0),
        ("(c)", 10.0, 26, 12, 18, (0.0, 0.78), 1.0),
        ("(d)", 100.0, 36, 8, 16, (0.0, 10.0), 100.0),
    ]
    band_data = {}
    for label, g, m_cut, n_c, n_st, _, _ in panel_specs:
        ev_k = jax.vmap(
            lambda k: cavity_qed.periodic_cavity_spectrum(
                k, g, v=V_PLOT, d=D_LAT, m_cut=m_cut, n_c=n_c, frame="ad", n_states=n_st
            )
        )(k_j)
        band_data[label] = np.asarray(ev_k)

    # Panel (e): g in {0.1, 1, 2, 10}
    tb_gs = [0.1, 1.0, 2.0, 10.0]
    tb_exact, tb_ad, tb_coul = {}, {}, {}
    tb_rows: list[dict] = []
    for g in tb_gs:
        m_cut = 18 if g < 5.0 else 26
        n_c = 16 if g < 5.0 else 12
        ex = np.asarray(
            jax.vmap(
                lambda k: cavity_qed.periodic_cavity_spectrum(
                    k, g, v=V_PLOT, d=D_LAT, m_cut=m_cut, n_c=n_c, frame="ad", n_states=1
                )[0]
            )(k_j)
        )
        ad = np.asarray(
            cavity_qed.periodic_ad_tight_binding_spectrum(k_j, g, v=V_PLOT, d=D_LAT, m_cut=m_cut, n_c=n_c, n_k=64)
        )
        cl = np.asarray(
            cavity_qed.periodic_coulomb_tight_binding_spectrum(k_j, g, v=V_PLOT, d=D_LAT, m_cut=m_cut, n_k=64)
        )
        tb_exact[g], tb_ad[g], tb_coul[g] = ex, ad, cl
        mid = len(k_grid) // 2
        tb_rows.append(
            {
                "g": g,
                "v_used": V_PLOT,
                "exact_k0": round(float(ex[mid]), 6),
                "exact_kpi": round(float(ex[-1]), 6),
                "ad_tb_k0": round(float(ad[mid]), 6),
                "ad_tb_kpi": round(float(ad[-1]), 6),
                "coulomb_tb_k0": round(float(cl[mid]), 6),
                "coulomb_tb_kpi": round(float(cl[-1]), 6),
                "max_ad_tb_err": f"{float(np.max(np.abs(ad - ex))):.3e}",
                "max_coulomb_tb_err": f"{float(np.max(np.abs(cl - ex))):.3e}",
            }
        )
    # Also record literal v=5 diagnostic row at g=0.1 and g=10 for #134 audit
    for g in (0.1, 10.0):
        ex_lit = float(
            cavity_qed.periodic_cavity_spectrum(0.0, g, v=5.0, d=D_LAT, m_cut=24, n_c=14, frame="ad", n_states=1)[0]
        )
        ex_lit_pi = float(
            cavity_qed.periodic_cavity_spectrum(
                math.pi / D_LAT, g, v=5.0, d=D_LAT, m_cut=24, n_c=14, frame="ad", n_states=1
            )[0]
        )
        tb_rows.append(
            {
                "g": g,
                "v_used": 5.0,
                "exact_k0": round(ex_lit, 6),
                "exact_kpi": round(ex_lit_pi, 6),
                "ad_tb_k0": "",
                "ad_tb_kpi": "",
                "coulomb_tb_k0": "",
                "coulomb_tb_kpi": "",
                "max_ad_tb_err": "",
                "max_coulomb_tb_err": "",
            }
        )
    _write_csv(OUT_DIR / "fig2_tight_binding_summary.csv", tb_rows)

    def _plot_colored_line(ax, x, y, *, lw=1.25):
        pts = np.array([x, y]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = mpl.collections.LineCollection(
            segs, cmap=cmap, norm=norm, array=np.abs(0.5 * (x[:-1] + x[1:])), linewidths=lw
        )
        ax.add_collection(lc)

    with plotting.style():
        fig = plt.figure(figsize=(10.2, 6.0))
        gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.05])
        ax_map = {
            "(a)": fig.add_subplot(gs[0, 0]),
            "(b)": fig.add_subplot(gs[0, 1]),
            "(c)": fig.add_subplot(gs[1, 0]),
            "(d)": fig.add_subplot(gs[1, 1]),
        }
        ax_e = fig.add_subplot(gs[:, 2])

        g_titles = {
            "(a)": r"$g/\omega_c = 10^{-1}$",
            "(b)": r"$g/\omega_c = 1$",
            "(c)": r"$g/\omega_c = 10$",
            "(d)": r"$g/\omega_c = 10^2$",
        }

        for label, g, _, _, n_st, ylim, scale in panel_specs:
            ax = ax_map[label]
            ev = band_data[label] * scale
            if label in ("(a)", "(b)", "(c)"):
                for j in range(min(18, bare_all.shape[1])):
                    if np.min(bare_all[:, j] * scale) < ylim[1]:
                        ax.plot(k_grid, bare_all[:, j] * scale, color="#9e9e9e", ls="--", lw=0.7, alpha=0.8)
            for j in range(n_st):
                if np.min(ev[:, j]) < ylim[1]:
                    _plot_colored_line(ax, k_grid, ev[:, j], lw=1.15)
            ax.set_xlim(-math.pi / D_LAT, math.pi / D_LAT)
            ax.set_ylim(*ylim)
            ax.set_xticks([-math.pi / D_LAT, 0.0, math.pi / D_LAT])
            if label in ("(c)", "(d)"):
                ax.set_xticklabels([r"$-\pi/d$", r"$0$", r"$\pi/d$"])
                ax.set_xlabel(r"Wavevector $k$")
            else:
                ax.set_xticklabels([])
            if label in ("(a)", "(c)"):
                ax.set_ylabel(r"Energy $E / \omega_c$")
            elif label == "(d)":
                ax.set_ylabel(r"Energy [$\times 10^{-2}$]")
            pill = dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.86)
            ax.text(0.04, 0.91, label, transform=ax.transAxes, fontweight="bold", fontsize=11, bbox=pill)
            ax.text(0.52, 0.91, g_titles[label], transform=ax.transAxes, ha="center", fontsize=10.5, bbox=pill)

        # Panel (e)
        for idx_g, g in enumerate(tb_gs):
            _plot_colored_line(ax_e, k_grid, tb_exact[g], lw=1.6)
            ax_e.plot(
                k_grid,
                tb_ad[g],
                color="#111111",
                ls="--",
                lw=1.25,
                label="AD tight-binding" if idx_g == 0 else None,
            )
            ax_e.plot(
                k_grid,
                tb_coul[g],
                color="#c62828",
                ls=":",
                lw=1.35,
                label="Coulomb tight-binding" if idx_g == 0 else None,
            )
        ax_e.plot([], [], color=cmap(0.25), lw=1.8, label="Exact (AD frame)")
        ax_e.set_xlim(-math.pi / D_LAT, math.pi / D_LAT)
        ax_e.set_ylim(0.0, 0.47)
        ax_e.set_xticks([-math.pi / D_LAT, 0.0, math.pi / D_LAT])
        ax_e.set_xticklabels([r"$-\pi/d$", r"$0$", r"$\pi/d$"])
        ax_e.set_xlabel(r"Wavevector $k$")
        ax_e.set_ylabel(r"Energy $E / \omega_c$")
        ax_e.text(0.05, 0.955, "(e)", transform=ax_e.transAxes, fontweight="bold", fontsize=11)
        ax_e.annotate(
            "",
            xy=(0.64, 0.05),
            xytext=(0.64, 0.44),
            arrowprops=dict(arrowstyle="->", color="#1a1a1a", lw=1.6),
        )
        ax_e.text(0.56, 0.43, r"$g$ increase", ha="right", fontsize=10)
        ax_e.legend(loc="lower left", frameon=False, fontsize=8.8, bbox_to_anchor=(0.01, 0.14))

        _save_pdf_and_webp(fig, "repro_fig2_bands_and_tb")


# ---------------------------------------------------------------------------
# Figure 3: Deep and shallow double-well spectra (AD vs PZW at n_c = 100)
# ---------------------------------------------------------------------------


def make_fig3() -> None:
    print("Computing Fig. 3 (double-well spectra AD vs PZW at n_c=100)...", flush=True)
    g_ad = np.geomspace(1e-2, 1e2, 49)
    g_pzw = np.geomspace(1e-2, 1e2, 25)
    n_states = 7

    configs = [
        ("(a)", "Deep double well", 50.0, 95.0, 28, 280),
        ("(b)", "Shallow double well", 3.0, 3.85, 28, 240),
    ]
    csv_rows: list[dict] = []

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.2), sharey=True)
        for ax, (label, title, lam, mu, n_m, n_grid) in zip(axes, configs, strict=True):
            ev_ad = np.zeros((len(g_ad), n_states - 1), dtype=np.float64)
            for i, g in enumerate(g_ad):
                e = cavity_qed.double_well_cavity_spectrum(
                    float(g), lam=lam, mu=mu, n_m=n_m, n_c=100, frame="ad", n_states=n_states, n_grid=n_grid
                )
                ev_ad[i] = np.asarray(e[1:] - e[0])

            ev_pzw = np.zeros((len(g_pzw), n_states - 1), dtype=np.float64)
            for i, g in enumerate(g_pzw):
                e = cavity_qed.double_well_cavity_spectrum(
                    float(g), lam=lam, mu=mu, n_m=n_m, n_c=100, frame="pzw", n_states=n_states, n_grid=n_grid
                )
                ev_pzw[i] = np.asarray(e[1:] - e[0])
                csv_rows.append(
                    {
                        "well": title,
                        "lam": lam,
                        "mu": mu,
                        "g": round(float(g), 6),
                        "ad_E1": round(float(ev_ad[2 * i, 0]), 6),
                        "ad_E2": round(float(ev_ad[2 * i, 1]), 6),
                        "ad_E3": round(float(ev_ad[2 * i, 2]), 6),
                        "pzw_E1": round(float(ev_pzw[i, 0]), 6),
                        "pzw_E2": round(float(ev_pzw[i, 1]), 6),
                        "pzw_E3": round(float(ev_pzw[i, 2]), 6),
                    }
                )

            for j in range(n_states - 1):
                ax.plot(
                    g_ad,
                    np.maximum(ev_ad[:, j], 1e-12),
                    color="#1d2b64",
                    lw=1.5,
                    label="AD frame" if j == 0 else None,
                )
                ax.plot(
                    g_pzw,
                    np.maximum(ev_pzw[:, j], 1e-12),
                    color="#c62828",
                    ls=":",
                    lw=1.1,
                    marker="o",
                    ms=3.6,
                    mfc="white",
                    mec="#c62828",
                    mew=1.0,
                    label=r"PZW frame ($n_c = 100$)" if j == 0 else None,
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(1e-2, 1e2)
            ax.set_ylim(0.055, 3.8)
            ax.set_xlabel(r"Coupling strength $g / \omega_c$")
            ax.set_title(
                rf"{label} {title} ($\lambda = {lam:g},\; \mu = {mu:g}$)",
                fontsize=10.5,
                pad=6,
            )
            ax.legend(loc="lower left", frameon=False, fontsize=9.2)
        axes[0].set_ylabel(r"Excitation energy $(E - E_0) / \omega_c$")

        _save_pdf_and_webp(fig, "repro_fig3_double_well")
    _write_csv(OUT_DIR / "fig3_double_well_spectra.csv", csv_rows)


# ---------------------------------------------------------------------------
# Figure S1: Linear vs circular polarization xi_g(g)
# ---------------------------------------------------------------------------


def make_figS1() -> None:
    print("Computing Fig. S1 (linear vs circular polarization xi_g)...", flush=True)
    g_vals = np.geomspace(1e-2, 1e2, 200)
    gj = jnp.asarray(g_vals)
    xi_lin = np.asarray(cavity_qed.ad_frame_params(gj, polarization="linear").xi_g)
    xi_circ = np.asarray(cavity_qed.ad_frame_params(gj, polarization="circular").xi_g)

    rows = [
        {"g": round(float(g), 6), "xi_linear": round(float(xl), 6), "xi_circular": round(float(xc), 6)}
        for g, xl, xc in zip(g_vals[::10], xi_lin[::10], xi_circ[::10], strict=True)
    ]
    _write_csv(OUT_DIR / "figS1_xi_polarization.csv", rows)

    with plotting.style():
        fig, ax = plt.subplots(figsize=(7.6, 4.1))
        ax.plot(g_vals, xi_circ, color="#1a1a1a", lw=1.8, label="Circular polarization")
        ax.plot(g_vals, xi_lin, color="#c62828", ls="--", lw=1.8, label="Linear polarization")
        ax.set_xscale("log")
        ax.set_xlim(1e-2, 1e2)
        ax.set_ylim(0.0, 0.55)
        ax.set_xlabel(r"Coupling strength $g / \omega_c$")
        ax.set_ylabel(r"Effective length scale $\xi_g$")
        ax.text(22.0, 0.16, r"$\propto 1 / g^{1/2}$", color="#c62828", fontsize=11)
        ax.text(13.0, 0.095, r"$\propto 1 / g$", color="#1a1a1a", fontsize=11)
        ax.legend(loc="upper left", frameon=False, fontsize=10)
        _save_pdf_and_webp(fig, "repro_figS1_polarization_xi")


# ---------------------------------------------------------------------------
# Figure S2: Photon-number cutoff convergence (AD vs PZW)
# ---------------------------------------------------------------------------


def make_figS2() -> None:
    print("Computing Fig. S2 (photon cutoff n_c convergence AD vs PZW)...", flush=True)
    lam, mu = 3.0, 3.85
    n_m, n_grid = 28, 220
    n_states = 8
    nc_ad = [0, 1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 40, 50, 60, 80, 100]
    nc_pzw = list(range(0, 21, 2)) + list(range(24, 101, 4))
    g_panels = [
        (2.0, (0.0, 3.5)),
        (5.0, (0.0, 1.0)),
        (10.0, (0.0, 0.5)),
        (50.0, (0.0, 0.2)),
    ]
    csv_rows: list[dict] = []

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.8, 8.2))
        for ax, (g, ylim) in zip(axes.ravel(), g_panels, strict=True):
            ev_ad = np.zeros((len(nc_ad), n_states), dtype=np.float64)
            for i, nc in enumerate(nc_ad):
                e = cavity_qed.double_well_cavity_spectrum(
                    g,
                    lam=lam,
                    mu=mu,
                    n_m=n_m,
                    n_c=nc,
                    frame="ad",
                    n_states=n_states,
                    n_grid=n_grid,
                    photon_power="truncated",
                )
                ev_ad[i] = np.asarray(e - e[0])

            ev_pzw = np.zeros((len(nc_pzw), n_states), dtype=np.float64)
            for i, nc in enumerate(nc_pzw):
                e = cavity_qed.double_well_cavity_spectrum(
                    g,
                    lam=lam,
                    mu=mu,
                    n_m=n_m,
                    n_c=nc,
                    frame="pzw",
                    n_states=n_states,
                    n_grid=n_grid,
                )
                ev_pzw[i] = np.asarray(e - e[0])

            # Record key convergence checkpoints
            for nc_chk in (2, 6, 20, 60, 100):
                ia = nc_ad.index(nc_chk)
                ip = nc_pzw.index(nc_chk)
                csv_rows.append(
                    {
                        "g": g,
                        "n_c": nc_chk,
                        "ad_E1": round(float(ev_ad[ia, 1]), 6),
                        "ad_E2": round(float(ev_ad[ia, 2]), 6),
                        "ad_E3": round(float(ev_ad[ia, 3]), 6),
                        "pzw_E1": round(float(ev_pzw[ip, 1]), 6),
                        "pzw_E2": round(float(ev_pzw[ip, 2]), 6),
                        "pzw_E3": round(float(ev_pzw[ip, 3]), 6),
                    }
                )

            for j in range(n_states):
                ax.plot(nc_ad, ev_ad[:, j], color="#1d2b64", lw=1.4, label="AD frame" if j == 0 else None)
                ax.plot(
                    nc_pzw,
                    ev_pzw[:, j],
                    color="#c62828",
                    ls=":",
                    lw=1.0,
                    marker="o",
                    ms=3.3,
                    mfc="white",
                    mec="#c62828",
                    mew=0.95,
                    label="PZW frame" if j == 0 else None,
                )
            ax.set_xlim(0, 100)
            ax.set_ylim(*ylim)
            ax.set_title(rf"$g / \omega_c = {int(g)}$", fontsize=11)
            ax.set_xlabel(r"Photon-number cutoff $n_c$")
            ax.set_ylabel(r"Energy $E - E_0$")

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 1.03))
        _save_pdf_and_webp(fig, "repro_figS2_cutoff_convergence")
    _write_csv(OUT_DIR / "figS2_cutoff_convergence.csv", csv_rows)


def main() -> None:
    import sys

    jax.config.update("jax_enable_x64", True)
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else {"1", "2", "3", "S1", "S2"}
    if "1" in only:
        make_fig1()
    if "2" in only:
        make_fig2()
    if "3" in only:
        make_fig3()
    if "S1" in only:
        make_figS1()
    if "S2" in only:
        make_figS2()
    print(f"Requested figures ({sorted(only)}) & CSVs saved to {OUT_DIR} and {ASSETS_DIR}", flush=True)


if __name__ == "__main__":
    main()
