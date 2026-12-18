"""Render individual 1-to-1 gallery WebP figures for Guaita et al. (arXiv:1907.04837).

Splits the previously combined Figs. 2&3, Figs. 5&6, and Figs. 7&8 into six spacious,
uncrowded single-figure assets under ``docs/assets/benchmarks/guaita_2019_bose_hubbard/``.
All dispersion, slice, Ward-identity, merge-spectrum, and Beliaev-survival curves are read
directly from the saved CSVs in ``benchmarks/bose_hubbard/``; the 2D spectral heatmaps for
Fig. 5 are evaluated via ``gaussianx.models.bose_hubbard`` and
``gaussianx.observable.low_rank`` with the exact parameters of ``dispersion_and_spectra.py``.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

matplotlib.use("Agg")

from gaussianx import plotting
from gaussianx.models import bose_hubbard as bh
from gaussianx.observable import low_rank as lr
from gaussianx.experiment import read_rows

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ASSET_DIR = REPO / "docs" / "assets" / "benchmarks" / "guaita_2019_bose_hubbard"

AMBER = "#C68623"
TEAL = "#1F8A70"
PURPLE = "#6A4C93"
OLIVE = "#5B7F2B"
APRICOT = "#F6D9BD"
LIGHT_BLUE = "#D7E8F5"
LIGHT_RED = "#F5D0CE"


def _k_vec(dim: int, kx: int) -> tuple[int, ...]:
    return (int(kx),) + (0,) * (dim - 1)


def _format_pi_ticks(ax) -> None:
    ax.set_xlim(0.0, np.pi)
    ax.set_xticks([0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    ax.set_xticklabels(
        [r"$0$", r"$\frac{\pi}{4}$", r"$\frac{\pi}{2}$", r"$\frac{3\pi}{4}$", r"$\pi$"]
    )


def _float_or_nan(val: str) -> float:
    return float("nan") if val == "" or val.lower() == "nan" else float(val)


@plotting.style()
def render_fig2_dispersion() -> Path:
    rows = read_rows(HERE / "fig2_dispersion.csv")
    data2: dict[tuple[int, float], dict[str, np.ndarray]] = {}
    for dim in (1, 2, 3):
        for U in (0.1, 1.0):
            sub = [
                r for r in rows if int(r["dim"]) == dim and abs(float(r["U"]) - U) < 1e-9
            ]
            sub.sort(key=lambda r: int(r["kx"]))
            data2[(dim, U)] = {
                "theta": np.array([float(r["theta"]) for r in sub]),
                "c_min": np.array([float(r["continuum_min"]) for r in sub]),
                "c_max": np.array([float(r["continuum_max"]) for r in sub]),
                "w_G": np.array([_float_or_nan(r["omega_G"]) for r in sub]),
                "w_D": np.array([_float_or_nan(r["omega_D"]) for r in sub]),
                "E_c": np.array([float(r["E_c_k"]) for r in sub]),
            }

    fig = Figure(figsize=(6.8, 7.6))
    gs = GridSpec(3, 2, figure=fig, hspace=0.16, wspace=0.12)

    ylims = {1: (0.0, 13.0), 2: (0.0, 24.5), 3: (0.0, 36.5)}
    size_tags = {
        1: r"$\dim = 1$ ($N=501$)",
        2: r"$\dim = 2$ ($N=101^2$)",
        3: r"$\dim = 3$ ($N=41^3$)",
    }

    handles_top, labels_top = None, None
    for row_i, dim in enumerate((1, 2, 3)):
        for col_i, U in enumerate((0.1, 1.0)):
            ax = fig.add_subplot(gs[row_i, col_i])
            d = data2[(dim, U)]
            th = d["theta"]
            ax.fill_between(
                th,
                d["c_min"],
                d["c_max"],
                color=APRICOT,
                alpha=0.88,
                label="2-particle continuum (TDVP)",
            )
            ax.plot(th, d["c_min"], color=plotting.INK, lw=0.85, label="Continuum boundary")
            ax.plot(th, d["c_max"], color=plotting.INK, lw=0.85)
            ax.plot(th, d["w_G"], color=TEAL, lw=1.65, label="Goldstone mode (TDVP)")
            ax.plot(th, d["E_c"], color=plotting.RUST, lw=1.3, ls="--", label="Bogoliubov $E_k^c$")
            ax.plot(th, d["w_D"], color=plotting.BLUE, lw=1.6, label="Doublon mode (TDVP)")

            _format_pi_ticks(ax)
            ax.set_ylim(*ylims[dim])
            if row_i == 0:
                ax.set_title(rf"$U = {U:g},\ \mu = 0$", loc="center", fontsize=10)
            if col_i == 0:
                ax.set_ylabel(r"$\omega$")
            else:
                ax.set_yticklabels([])
                ax.text(
                    1.04,
                    0.5,
                    size_tags[dim],
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="left",
                    fontsize=8.6,
                    color=plotting.INK,
                )
            if row_i < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$2\pi k_x / N_x$")

            if row_i == 0 and col_i == 0:
                handles_top, labels_top = ax.get_legend_handles_labels()

    if handles_top is not None:
        fig.legend(
            handles_top,
            labels_top,
            loc="outside upper center",
            ncol=3,
            fontsize=7.8,
            columnspacing=1.2,
            handlelength=1.6,
        )

    return plotting.savefig(fig, webp=ASSET_DIR / "repro_fig2_dispersion.webp")


@plotting.style()
def render_fig3_continuum_zoom() -> Path:
    rows = read_rows(HERE / "fig3_merge_zoom.csv")
    rows.sort(key=lambda r: int(r["kx"]))
    th = np.array([float(r["theta"]) for r in rows])
    c_min = np.array([float(r["continuum_min"]) for r in rows])
    c_max = np.array([float(r["continuum_max"]) for r in rows])
    w_G = np.array([_float_or_nan(r["omega_G"]) for r in rows])
    w_D = np.array([_float_or_nan(r["omega_D"]) for r in rows])
    E_c = np.array([float(r["E_c_k"]) for r in rows])
    bog2_min = np.array([float(r["bog_2p_min"]) for r in rows])
    bogn_min = np.array([float(r["bog_np_min"]) for r in rows])

    fig = Figure(figsize=(8.8, 3.8))
    ax3a, ax3b = fig.subplots(1, 2)

    # Panel (a): Full 1D U=0.01 dispersion
    ax3a.fill_between(
        th, c_min, c_max, color=APRICOT, alpha=0.88, label="TDVP continuum"
    )
    ax3a.plot(th, c_min, color=plotting.INK, lw=0.9)
    ax3a.plot(th, c_max, color=plotting.INK, lw=0.9)
    ax3a.plot(th, w_G, color=TEAL, lw=1.6, label="Goldstone (TDVP)")
    ax3a.plot(th, E_c, color=plotting.RUST, lw=1.25, ls="--", label=r"Bogoliubov $E_k^c$")
    ax3a.plot(th, w_D, color=plotting.BLUE, lw=1.5, label="Doublon (TDVP)")
    ax3a.annotate(
        "Merge",
        xy=(0.48 * np.pi, 3.25),
        xytext=(0.22 * np.pi, 5.9),
        arrowprops={"arrowstyle": "->", "color": plotting.INK, "lw": 0.85},
        fontsize=8.2,
        color=plotting.INK,
    )
    _format_pi_ticks(ax3a)
    ax3a.set_ylim(0.0, 12.2)
    ax3a.set_ylabel(r"$\omega$")
    ax3a.set_xlabel(r"$2\pi k / N$")
    ax3a.set_title(r"(a) Gaussian TDVP spectrum ($1\mathrm{D},\ N=501,\ U=0.01$)")
    ax3a.legend(loc="lower right", fontsize=7.4, handlelength=1.45)

    # Panel (b): Zoomed light strip around E_k^c
    c_rel = c_min - E_c
    b2_rel = bog2_min - E_c
    bn_rel = bogn_min - E_c
    wg_rel = w_G - E_c

    ax3b.fill_between(th, bn_rel, b2_rel, color=LIGHT_BLUE, alpha=0.85, label="Bog. $n$-particle")
    ax3b.fill_between(
        th,
        b2_rel,
        c_rel,
        where=(c_rel > b2_rel),
        color=LIGHT_RED,
        alpha=0.72,
        label="Bog. 2-particle",
    )
    ax3b.fill_between(th, c_rel, 1.0, color=APRICOT, alpha=0.88, label="TDVP continuum")
    ax3b.plot(th, bn_rel, color=plotting.GRAY, lw=0.7)
    ax3b.plot(th, c_rel, color=plotting.INK, lw=1.05)
    ax3b.axhline(0.0, color=plotting.RUST, lw=1.25, ls="--", label=r"Bogoliubov $E_k^c$")
    ax3b.plot(th, wg_rel, color=TEAL, lw=1.55, label="Goldstone (TDVP)")
    ax3b.annotate(
        r"Merge ($0.27\pi$–$0.71\pi$)",
        xy=(0.48 * np.pi, -0.15),
        xytext=(0.24 * np.pi, 0.48),
        arrowprops={"arrowstyle": "->", "color": plotting.INK, "lw": 0.85},
        fontsize=8.0,
        color=plotting.INK,
    )
    _format_pi_ticks(ax3b)
    ax3b.set_ylim(-1.05, 0.92)
    ax3b.set_ylabel(r"$\omega - E_k^c$")
    ax3b.set_xlabel(r"$2\pi k / N$")
    ax3b.set_title(r"(b) Zoomed strip around $E_k^c$ ($\mu = 0$)")
    ax3b.legend(
        loc="lower center",
        fontsize=7.0,
        ncol=2,
        columnspacing=0.9,
        handlelength=1.35,
    )

    return plotting.savefig(fig, webp=ASSET_DIR / "repro_fig3_continuum_zoom.webp")


def _compute_fig5_data() -> tuple[dict[tuple[int, str], dict], dict[tuple[int, str], list[dict]]]:
    """Evaluate exact Fig. 5 heatmaps and slices via the 3-moment Woodbury resolvent."""
    U = 0.1
    specs = [
        (1, (501,), np.unique(np.concatenate([np.arange(1, 251, 5), [250]])), 13.0, 0.08),
        (2, (101, 101), np.arange(1, 51, 2), 24.5, 0.12),
        (3, (41, 41, 41), np.arange(1, 21, 1), 36.0, 0.18),
    ]
    slice_fracs = [0.05, 0.38, 0.86]
    heatmaps: dict[tuple[int, str], dict] = {}
    slices: dict[tuple[int, str], list[dict]] = {}

    for dim, shape, kxs, w_max, eta_map in specs:
        Lx = shape[0]
        t0 = time.perf_counter()
        eps = bh.dispersion_cubic(shape, mu=0.0, J=1.0)
        st = bh.solve_bloch(eps, shape, U=U, T=0.0)

        w_map = np.linspace(0.05, w_max, 140)
        z_map = jnp.asarray(w_map + 1j * eta_map)
        w_slice = np.linspace(0.04, w_max, 420)
        eta_slice = 0.008 if dim == 1 else (0.015 if dim == 2 else 0.025)
        z_slice = jnp.asarray(w_slice + 1j * eta_slice)

        for probe in ("density", "kinetic"):
            Z_grid = np.empty((len(kxs), len(w_map)), dtype=np.float64)
            for ik, kx in enumerate(kxs):
                chi = np.asarray(
                    lr.bh_woodbury_susceptibility(
                        st, U, _k_vec(dim, int(kx)), z_map, probe_A=probe, is_pure=True, freq_chunk=32
                    )
                )
                Z_grid[ik] = np.maximum(-chi.imag / math.pi, 1e-18)
            heatmaps[(dim, probe)] = {
                "theta": 2.0 * math.pi * kxs / Lx,
                "w": w_map,
                "Z": Z_grid,
            }

            sl_list = []
            for frac in slice_fracs:
                kx_s = max(1, int(round(frac * Lx / 2.0)))
                th_s = 2.0 * math.pi * kx_s / Lx
                chi_s = np.asarray(
                    lr.bh_woodbury_susceptibility(
                        st, U, _k_vec(dim, kx_s), z_slice, probe_A=probe, is_pure=True, freq_chunk=32
                    )
                )
                Z_s = np.maximum(-chi_s.imag / math.pi, 1e-18)
                sl_list.append({"frac": frac, "kx": kx_s, "theta": th_s, "w": w_slice, "Z": Z_s})
            slices[(dim, probe)] = sl_list
        print(f"  [Fig. 5] computed {dim}D spectral maps in {time.perf_counter() - t0:.2f}s", flush=True)

    return heatmaps, slices


@plotting.style()
def render_fig5_spectral_functions() -> Path:
    heatmaps, slices = _compute_fig5_data()

    fig = Figure(figsize=(10.2, 6.9))
    gs = GridSpec(3, 4, figure=fig, hspace=0.18, wspace=0.16)

    slice_colors = [TEAL, AMBER, plotting.BLUE]
    ylims = {1: (0.0, 13.0), 2: (0.0, 24.5), 3: (0.0, 36.0)}
    size_tags = {
        1: r"$\dim=1$ ($501$)",
        2: r"$\dim=2$ ($101^2$)",
        3: r"$\dim=3$ ($41^3$)",
    }

    pcm_ref = None
    axes_grid = []
    for row_i, dim in enumerate((1, 2, 3)):
        for p_idx, (probe, p_title) in enumerate(
            (("density", "(a) Density variation"), ("kinetic", "(b) Lattice modulation"))
        ):
            ax_sl = fig.add_subplot(gs[row_i, 2 * p_idx])
            ax_hm = fig.add_subplot(gs[row_i, 2 * p_idx + 1])
            axes_grid.extend([ax_sl, ax_hm])

            for col, sl in zip(slice_colors, slices[(dim, probe)]):
                ax_sl.plot(sl["Z"], sl["w"], color=col, lw=1.1, label=rf"${sl['frac']:.2f}\pi$")
            ax_sl.set_xscale("log")
            ax_sl.set_xlim(1e-8, 1e4)
            ax_sl.set_ylim(*ylims[dim])
            ax_sl.set_xticks([1e-6, 1e-3, 1.0, 1e3])
            if row_i == 0:
                ax_sl.set_title(f"{p_title} — slices", fontsize=9.0)
            if p_idx == 0:
                ax_sl.set_ylabel(r"$\omega$")
            else:
                ax_sl.set_yticklabels([])
            if row_i < 2:
                ax_sl.set_xticklabels([])
            else:
                ax_sl.set_xlabel(r"$Z_k(\omega)$")
            if row_i == 0 and p_idx == 0:
                ax_sl.legend(
                    loc="upper right",
                    fontsize=6.8,
                    handlelength=1.25,
                    title=r"$2\pi k_x/N_x$",
                    title_fontsize=6.8,
                )

            hm = heatmaps[(dim, probe)]
            pcm = ax_hm.pcolormesh(
                hm["theta"],
                hm["w"],
                hm["Z"].T,
                norm=LogNorm(vmin=1e-7, vmax=1e2),
                cmap="magma_r",
                shading="auto",
                rasterized=True,
            )
            pcm_ref = pcm
            for col, sl in zip(slice_colors, slices[(dim, probe)]):
                ax_hm.axvline(sl["theta"], color=col, lw=1.0, alpha=0.92)
            _format_pi_ticks(ax_hm)
            ax_hm.set_ylim(*ylims[dim])
            ax_hm.set_yticklabels([])
            if row_i == 0:
                ax_hm.set_title(f"{p_title} ($U=0.1$)", fontsize=9.0)
            if row_i < 2:
                ax_hm.set_xticklabels([])
            else:
                ax_hm.set_xlabel(r"$2\pi k_x / N_x$")
            if p_idx == 1:
                ax_hm.text(
                    1.05,
                    0.5,
                    size_tags[dim],
                    transform=ax_hm.transAxes,
                    rotation=90,
                    va="center",
                    ha="left",
                    fontsize=8.4,
                    color=plotting.INK,
                )

    if pcm_ref is not None:
        cbar = fig.colorbar(pcm_ref, ax=axes_grid, shrink=0.84, pad=0.055, aspect=30)
        cbar.set_label(r"$Z_k(\omega) = -\frac{1}{\pi}\mathrm{Im}\,\chi_k(\omega + i\eta)$", fontsize=8.4)

    return plotting.savefig(fig, webp=ASSET_DIR / "repro_fig5_spectral_functions.webp")


@plotting.style()
def render_fig6_density_vs_modulation() -> Path:
    rows = read_rows(HERE / "fig6_k0_ward.csv")
    ylims = {1: 13.0, 2: 24.5, 3: 36.0}
    size_tags = {1: r"1D ($N=501$)", 2: r"2D ($N=101^2$)", 3: r"3D ($N=41^3$)"}

    fig = Figure(figsize=(9.6, 3.35))
    axes = fig.subplots(1, 3, sharey=True)

    handles, labels = None, None
    for col_i, dim in enumerate((1, 2, 3)):
        ax = axes[col_i]
        sub = [r for r in rows if int(r["dim"]) == dim]
        sub.sort(key=lambda r: float(r["omega"]))
        w = np.array([float(r["omega"]) for r in sub])
        z_kin = np.array([float(r["Z_kinetic_k0"]) for r in sub])
        z_den = np.array([float(r["Z_density_k1"]) for r in sub])
        ward_max = max(float(r["abs_chi_density_k0"]) for r in sub)

        ax.plot(
            w,
            np.maximum(z_kin, 1e-9),
            color=AMBER,
            lw=1.5,
            label=r"$Z_0^{\mathrm{kinetic}}(\omega)$ ($k = 0$)",
        )
        ax.plot(
            w,
            np.maximum(z_den, 1e-9),
            color=plotting.BLUE,
            lw=1.3,
            ls="--",
            label=r"$Z_{k_1}^{\mathrm{density}}(\omega)$ ($k_1 = 2\pi / L$)",
        )
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 2e2)
        ax.set_xlim(0.0, ylims[dim])
        ax.set_xlabel(r"$\omega$")
        if col_i == 0:
            ax.set_ylabel(r"$Z(\omega)$")
            handles, labels = ax.get_legend_handles_labels()
        ax.set_title(rf"({chr(97 + col_i)}) {size_tags[dim]}, $U=0.1,\ \mu=0$", fontsize=9.2)
        ax.text(
            0.96,
            0.07,
            r"Ward ID ($k=0$):" + "\n" + rf"$\max|\chi_{{nn}}(0)| = {ward_max:.1e}$",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.3,
            color=plotting.RUST,
            bbox={
                "boxstyle": "round,pad=0.28",
                "fc": "white",
                "ec": plotting.GRAY,
                "lw": 0.5,
                "alpha": 0.94,
            },
        )

    if handles is not None:
        fig.legend(
            handles,
            labels,
            loc="outside upper center",
            ncol=2,
            fontsize=8.2,
            columnspacing=1.8,
            handlelength=1.8,
        )

    return plotting.savefig(fig, webp=ASSET_DIR / "repro_fig6_density_vs_modulation.webp")


def _load_env_u001() -> dict[str, np.ndarray]:
    rows = read_rows(HERE / "fig3_merge_zoom.csv")
    rows.sort(key=lambda r: int(r["kx"]))
    return {
        "theta": np.array([float(r["theta"]) for r in rows]),
        "c_min": np.array([float(r["continuum_min"]) for r in rows]),
        "c_max": np.array([float(r["continuum_max"]) for r in rows]),
    }


@plotting.style()
def render_fig7_continuum_merge() -> Path:
    N = 501
    rows = read_rows(HERE / "fig7_merge_spectra.csv")
    env = _load_env_u001()

    fig = Figure(figsize=(6.0, 4.35))
    ax = fig.subplots(1, 1)

    cols7 = {2: plotting.BLUE, 30: TEAL, 60: AMBER, 90: PURPLE}
    for k in (2, 30, 60, 90):
        sub = [r for r in rows if int(r["k"]) == k]
        sub.sort(key=lambda r: float(r["omega"]))
        w = np.array([float(r["omega"]) for r in sub])
        Z = np.array([float(r["Z_density"]) for r in sub])
        ax.plot(w, Z, color=cols7[k], lw=1.2, label=rf"$k={k}\ ({2 * k / N:.2f}\pi)$")

    ax.set_yscale("log")
    ax.set_xlim(0.0, 11.8)
    ax.set_ylim(2e-6, 5e5)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$Z_k^{\mathrm{density}}(\omega)$")
    ax.set_title(r"Peak merging into continuum (1D $N=501,\ \mu=0,\ U=0.01$)")
    ax.legend(
        loc="lower right",
        ncol=2,
        fontsize=7.6,
        columnspacing=0.9,
        handlelength=1.4,
        bbox_to_anchor=(0.98, 0.02),
    )
    ax.annotate(
        "Broadened Beliaev\nresonance ($k=90$)",
        xy=(2.43, 2.8e3),
        xytext=(3.2, 4.5e4),
        arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.85},
        fontsize=7.6,
        color=PURPLE,
    )
    ax.annotate(
        "Doublon spikes",
        xy=(10.67, 8e-3),
        xytext=(7.3, 9e-2),
        arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.8},
        fontsize=7.6,
        color=PURPLE,
    )

    ins = ax.inset_axes([0.55, 0.55, 0.42, 0.40])
    ins.set_facecolor("white")
    ins.fill_between(env["theta"], env["c_min"], env["c_max"], color=APRICOT, alpha=0.88)
    ins.plot(env["theta"], env["c_min"], color=plotting.INK, lw=0.65)
    ins.plot(env["theta"], env["c_max"], color=plotting.INK, lw=0.65)
    for k in (2, 30, 60, 90):
        ins.axvline(2.0 * math.pi * k / N, color=cols7[k], lw=1.15)
    ins.set_xlim(0.0, np.pi)
    ins.set_ylim(0.0, 12.2)
    ins.set_xticks([0.0, np.pi / 2, np.pi])
    ins.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$"], fontsize=7.0)
    ins.set_yticks([0, 6, 12])
    ins.tick_params(labelsize=7.0)
    ins.set_xlabel(r"$2\pi k / N$", fontsize=7.2, labelpad=1)
    ins.set_ylabel(r"$\omega$", fontsize=7.2, labelpad=1)
    ins.spines["top"].set_visible(True)
    ins.spines["right"].set_visible(True)

    return plotting.savefig(fig, webp=ASSET_DIR / "repro_fig7_continuum_merge.webp")


@plotting.style()
def render_fig8_beliaev_time() -> Path:
    N = 501
    rows = read_rows(HERE / "fig8_beliaev_survival.csv")
    rows.sort(key=lambda r: float(r["t"]))
    t_grid = np.array([float(r["t"]) for r in rows])
    env = _load_env_u001()

    fig = Figure(figsize=(6.0, 4.55))
    ax = fig.subplots(1, 1)

    # Paper inset momenta (1907.04837 Fig. 8): 0.20pi, 0.30pi, 0.35pi, 0.50pi -> k = 50, 75, 88, 125.
    # k = 60 and k = 69 are additional momenta on either side of our merge point 0.271pi.
    plot_specs8 = [
        (50, plotting.BLUE, "-", r"$0.20\pi\ (k=50)$: isolated [paper]"),
        (60, TEAL, "-", r"$0.24\pi\ (k=60)$: pre-merge"),
        (69, AMBER, "-", r"$0.275\pi\ (k=69)$: merge edge"),
        (75, OLIVE, "-.", r"$0.30\pi\ (k=75)$: merged [paper]"),
        (88, plotting.RUST, "--", r"$0.35\pi\ (k=88)$: merged [paper]"),
        (125, PURPLE, "-", r"$0.50\pi\ (k=125)$: Beliaev decay [paper]"),
    ]
    for k, col, ls, lab in plot_specs8:
        W = np.array([float(r[f"W_k{k}"]) for r in rows])
        ax.plot(t_grid, W, color=col, ls=ls, lw=1.35, label=lab)

    ax.set_xlim(0.0, 500.0)
    ax.set_ylim(-0.02, 1.07)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"$W_k(t) = |\langle \psi_k(0) | e^{K_k t} | \psi_k(0) \rangle_h|^2$")
    ax.set_title(r"Real-time 1-particle survival & Beliaev damping (1D $U=0.01$)", fontsize=9.6)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=2,
        fontsize=7.3,
        columnspacing=1.0,
        handlelength=1.5,
        title=(
            r"[paper]: momenta of the published inset. Published $0.30\pi$ stays near $0.87$ and "
            r"$0.35\pi$ plateaus near $0.22$ (visual reading)."
        ),
        title_fontsize=6.6,
    )

    ins = ax.inset_axes([0.53, 0.35, 0.44, 0.40])
    ins.set_facecolor("white")
    ins.fill_between(env["theta"], env["c_min"], env["c_max"], color=APRICOT, alpha=0.88)
    ins.plot(env["theta"], env["c_min"], color=plotting.INK, lw=0.65)
    ins.plot(env["theta"], env["c_max"], color=plotting.INK, lw=0.65)
    for k, col, ls, _ in plot_specs8:
        ins.axvline(2.0 * math.pi * k / N, color=col, ls=ls, lw=1.05)
    ins.set_xlim(0.0, np.pi)
    ins.set_ylim(0.0, 12.2)
    ins.set_xticks([0.0, np.pi / 2, np.pi])
    ins.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$"], fontsize=7.0)
    ins.set_yticks([0, 6, 12])
    ins.tick_params(labelsize=7.0)
    ins.set_xlabel(r"$2\pi k / N$", fontsize=7.2, labelpad=1)
    ins.set_ylabel(r"$\omega$", fontsize=7.2, labelpad=1)
    ins.spines["top"].set_visible(True)
    ins.spines["right"].set_visible(True)

    return plotting.savefig(fig, HERE / "fig8_beliaev_time.pdf", webp=ASSET_DIR / "repro_fig8_beliaev_time.webp")


def main() -> None:
    with jax.enable_x64():
        outs = [
            render_fig2_dispersion(),
            render_fig3_continuum_zoom(),
            render_fig5_spectral_functions(),
            render_fig6_density_vs_modulation(),
            render_fig7_continuum_merge(),
            render_fig8_beliaev_time(),
        ]
    for p in outs:
        print(f"Wrote {p.relative_to(REPO)} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
