"""Generate spacious 1-to-1 benchmark gallery WebP figures for Christianen et al.

Reads saved benchmark CSV datasets under ``benchmarks/bose_polaron/`` and runs
fast CPU evaluations for the analytical Landau model (arXiv:2306.09075 Figs. 9–12,
~7 s) and multi-density beyond-Bogoliubov sweep (arXiv:2306.09075 Fig. 5, ~25 s,
cached to ``fig5_density_sweep.csv``), rendering each individual comparison figure
to ``docs/assets/benchmarks/christianen_bose_polaron/*.webp`` via
``docs.scripts.render_figure.render_figure_to_webp``.

Usage (from repository root):
    PYTHONPATH=src:. JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/bose_polaron/plot_gallery_figures.py
    PYTHONPATH=src:. JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/bose_polaron/plot_gallery_figures.py --plot-only
"""

from __future__ import annotations

import argparse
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
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, LogNorm, PowerNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting
from gaussianx.models import bose_polaron as bp

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "christianen_bose_polaron"
TEAL = "#1F7A6B"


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


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _fill_below_a_star_for_gouraud(arr: np.ndarray, stable: np.ndarray) -> np.ndarray:
    """Extend last stable value downward per density column for seam-free Gouraud shading."""
    out = arr.copy()
    for j in range(out.shape[1]):
        ok = np.where(stable[:, j] & np.isfinite(out[:, j]))[0]
        if ok.size > 0:
            last_i = int(ok[-1])
            out[last_i + 1 :, j] = out[last_i, j]
        else:
            out[:, j] = 0.0
    return out


def _neg_log_formatter(val: float, _pos: int) -> str:
    """Format positive magnitude on an inverted log axis as negative powers of 10."""
    if val <= 0.0:
        return ""
    exp = round(math.log10(val))
    if abs(val - 10.0**exp) / max(val, 1e-30) < 1e-3:
        return rf"$-10^{{{exp}}}$"
    return ""


# =============================================================================
# 1. arXiv:2108.03175 Table I & Figs. 2, 3, 4
# =============================================================================


def render_2108_efimov_and_clusters() -> None:
    tex_map = {
        "168Er": r"$^{168}\mathrm{Er}$",
        "133Cs": r"$^{133}\mathrm{Cs}$",
        "87Rb": r"$^{87}\mathrm{Rb}$",
        "41K": r"$^{41}\mathrm{K}$",
        "23Na": r"$^{23}\mathrm{Na}$",
        "7Li": r"$^{7}\mathrm{Li}$",
    }
    table_rows = []
    for row in _read_csv(BENCH_DIR / "fig1_efimov_table.csv"):
        table_rows.append(
            {
                "species": row["species"],
                "label_tex": tex_map[row["species"]],
                "M_over_m": float(row["M_over_m"]),
                "a_minus_Lambda": float(row["a_minus_Lambda"]),
                "table_I_ref": float(row["table_I_ref"]),
            }
        )
    a_minus_cs = float(table_rows[1]["a_minus_Lambda"])

    with jax.enable_x64():
        grid_stm = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0,
            breakpoints=(0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0),
            n_per_segment=14,
        )
        ratios_curve = np.geomspace(0.03, 0.90, 35)
        a_minus_curve = np.array(
            [bp.efimov_trimer_threshold(float(r), grid_stm, l_max=None)["a_minus_Lambda"] for r in ratios_curve]
        )

    a_c_pairs: list[tuple[float, float]] = []
    grid_entries: list[tuple[float, float, float, float]] = []
    fig4_entries: dict[float, list[tuple[float, float, float]]] = {}
    for row in _read_csv(BENCH_DIR / "fig1_clusters.csv"):
        p = row["panel"]
        if p == "a_c_curve":
            a_c_pairs.append((float(row["N"]), float(row["a_Lambda"])))
        elif p == "fig2_3_grid":
            grid_entries.append(
                (float(row["N"]), float(row["a_Lambda"]), float(row["E_per_N_invM"]), float(row["R_Lambda"]))
            )
        elif p == "fig4_energy_ratio":
            n_v = float(row["N"])
            fig4_entries.setdefault(n_v, []).append(
                (float(row["a_Lambda"]), float(row["E_kin_bos_over_abs_Eint"]), float(row["E_kin_imp_over_abs_Eint"]))
            )

    N_grid = np.array([x[0] for x in a_c_pairs])
    a_c_vals = np.array([x[1] for x in a_c_pairs])
    a_grid = np.array(
        [-7.0, -6.5, -6.0, -5.5, -5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.6, -1.3, -1.0, -0.8, -0.6, -0.5, -0.4],
        dtype=np.float64,
    )
    E_per_N_map = np.zeros((a_grid.size, N_grid.size))
    R_map = np.full((a_grid.size, N_grid.size), np.nan)
    for n_v, a_v, e_v, r_v in grid_entries:
        j = int(np.argmin(np.abs(N_grid - n_v)))
        i = int(np.argmin(np.abs(a_grid - a_v)))
        E_per_N_map[i, j] = e_v
        R_map[i, j] = r_v

    a_fig3_list = [-7.0, -6.0, -5.0, -4.0, -3.0, -2.0]
    R_fig3 = {}
    for a_val in a_fig3_list:
        i = int(np.argmin(np.abs(a_grid - a_val)))
        mask = np.isfinite(R_map[i])
        R_fig3[a_val] = (N_grid[mask], R_map[i, mask])

    N_fig4 = sorted(fig4_entries.keys())
    fig4_data = {
        n_v: (np.array([x[0] for x in pts]), np.array([x[1] for x in pts]), np.array([x[2] for x in pts]))
        for n_v, pts in fig4_entries.items()
    }

    with plotting.style():
        # Standalone Table I: Efimov trimer thresholds across 6 species
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(
            ratios_curve,
            np.abs(a_minus_curve),
            color=plotting.BLUE,
            lw=1.7,
            label=r"gaussianx STM ($l_{\max}\to\infty$)",
        )
        r_pts = [r["M_over_m"] for r in table_rows]
        a_pts = [abs(r["a_minus_Lambda"]) for r in table_rows]
        ref_pts = [abs(r["table_I_ref"]) for r in table_rows]
        ax.scatter(r_pts, a_pts, color=plotting.BLUE, s=34, zorder=4)
        ax.scatter(
            r_pts,
            ref_pts,
            facecolors="none",
            edgecolors=plotting.RUST,
            s=64,
            lw=1.3,
            zorder=5,
            label=r"arXiv:2108.03175 Table I",
        )
        offsets = [(-8, 16), (-6, -18), (8, -14), (9, -8), (-56, 8), (-64, -6)]
        for row, (dx, dy) in zip(table_rows, offsets):
            lbl = (
                f"{row['label_tex']} ({row['a_minus_Lambda']:.2f})"
                if abs(row["a_minus_Lambda"]) < 10.0
                else f"{row['label_tex']} ({row['a_minus_Lambda']:.1f})"
            )
            ax.annotate(
                lbl,
                (row["M_over_m"], abs(row["a_minus_Lambda"])),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.2,
                color=plotting.INK,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.024, 1.15)
        ax.set_ylim(2.7, 230.0)
        ax.set_xlabel(r"Mass ratio $M / m$ ($^6\mathrm{Li}$ impurity)")
        ax.set_ylabel(r"$|a_-|\,\Lambda$")
        ax.set_title(r"Three-body Efimov thresholds across Table I mixtures")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.text(
            0.97,
            0.05,
            r"Li–Cs bound: $a_{c,\mathrm{lim}}\Lambda = -\frac{\pi M}{2m} = -0.0709$",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            color=plotting.GRAY,
        )
        _save_webp(fig, "repro_table1_efimov_thresholds.webp")

        # 2108 Fig. 2: Cooperative binding contours E/<N>
        fig, ax = plt.subplots(figsize=(6.0, 4.1))
        NN, AA = np.meshgrid(N_grid, a_grid)
        ax.set_facecolor("#F6F7F8")
        levels = np.linspace(-0.075, -0.002, 26)
        cs = ax.contour(NN, AA, E_per_N_map, levels=levels, cmap="viridis_r", linewidths=1.05)
        ax.plot(N_grid, a_c_vals, color="#3A0CA3", lw=2.3)
        ax.text(1.5, -3.15, r"$a_c$", fontsize=10.0, color="#3A0CA3", ha="center")
        ax.hlines(a_minus_cs, 0.1, 0.34, colors=plotting.INK, linestyles="--", lw=1.25)
        ax.text(0.11, a_minus_cs - 0.38, r"$a_- = -5.69$", fontsize=8.6, color=plotting.INK, va="top")
        ax.text(0.30, -1.45, "free particles", fontsize=9.8, color=plotting.INK)
        ax.text(
            4.0,
            -5.55,
            "bound states",
            fontsize=9.6,
            color=plotting.INK,
            bbox=dict(boxstyle="square,pad=0.28", fc="white", ec=plotting.INK, lw=0.75),
        )
        ax.set_xscale("log")
        ax.set_xlim(0.1, 50.0)
        ax.set_ylim(-7.0, 0.0)
        ax.set_xlabel(r"$\langle \hat{N} \rangle$")
        ax.set_ylabel(r"$a\Lambda$")
        ax.set_title(r"Cooperative binding $E/\langle\hat{N}\rangle$ ($^6\mathrm{Li}$–$^{133}\mathrm{Cs}$)")
        cbar = fig.colorbar(cs, ax=ax, pad=0.025, aspect=22)
        cbar.set_label(r"$E / \langle\hat{N}\rangle\ (\Lambda^2/M)$", fontsize=9)
        cbar.set_ticks([-0.06, -0.03, 0.0])
        _save_webp(fig, "repro_2108_fig2_coopbind.webp")

        # 2108 Fig. 3: Efimov cluster spatial extent R*Lambda
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        cmap_c = plt.cm.cool(np.linspace(0.05, 0.95, len(a_fig3_list)))
        for col, a_val in zip(cmap_c, a_fig3_list):
            Ns_b, Rs_b = R_fig3[a_val]
            ax.plot(Ns_b, Rs_b, color=col, lw=1.6, label=rf"$a\Lambda = {int(a_val)}$")
        ax.set_xscale("log")
        ax.set_xlim(0.1, 50.0)
        ax.set_ylim(1.32, 2.48)
        ax.set_xlabel(r"$\langle \hat{N} \rangle$")
        ax.set_ylabel(r"$R\Lambda$")
        ax.set_title(r"Efimov cluster spatial extent $R\Lambda$ ($^6\mathrm{Li}$–$^{133}\mathrm{Cs}$)")
        ax.legend(loc="upper right", ncol=2, fontsize=8.4, columnspacing=1.1)
        _save_webp(fig, "repro_2108_fig3_clustersize.webp")

        # 2108 Fig. 4: Kinetic-to-interaction energy ratios (2x1)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.6, 5.4), sharex=True)
        cmap_d = plt.cm.cool(np.linspace(0.05, 0.95, len(N_fig4)))
        for col, N_val in zip(cmap_d, N_fig4):
            a_ok, r_bos, r_imp = fig4_data[N_val]
            ax1.plot(a_ok, r_bos, color=col, lw=1.55, label=rf"$\langle N\rangle={N_val:g}$")
            ax2.plot(a_ok, r_imp, color=col, lw=1.55)
        ax1.set_xlim(-8.1, -0.4)
        ax1.set_ylim(0.088, 0.275)
        ax2.set_ylim(0.30, 0.91)
        ax1.set_ylabel(r"$E_{\mathrm{kin}}^{(\mathrm{bos})} / |E_{\mathrm{int}}|$")
        ax2.set_ylabel(r"$E_{\mathrm{kin}}^{(\mathrm{imp})} / |E_{\mathrm{int}}|$")
        ax2.set_xlabel(r"$a\Lambda$")
        ax1.set_title(r"(a) Boson kinetic fraction ($^6\mathrm{Li}$–$^{133}\mathrm{Cs}$)")
        ax2.set_title(r"(b) Impurity recoil kinetic fraction")
        ax1.legend(loc="upper left", ncol=2, fontsize=8.0, handlelength=1.5, columnspacing=1.0)
        _save_webp(fig, "repro_2108_fig4_coopekin.webp")


# =============================================================================
# 2. arXiv:2108.03175 Figs. 6, 7, 8, 9
# =============================================================================


def render_2108_polaron_maps_and_cuts() -> None:
    rows2 = _read_csv(BENCH_DIR / "fig2_polaron_phase_map.csv")
    r_n_lics = np.array(sorted({float(r["r_n_Lambda"]) for r in rows2}))
    a_lics = np.array(sorted({float(r["a_Lambda"]) for r in rows2}, reverse=True))
    r_idx = {v: i for i, v in enumerate(r_n_lics)}
    a_idx = {v: i for i, v in enumerate(a_lics)}

    def blank_map(na: int, nr: int) -> dict[str, np.ndarray]:
        return {
            "Z": np.zeros((na, nr)),
            "Z_MF": np.zeros((na, nr)),
            "rel_dE": np.full((na, nr), np.nan),
            "stable": np.zeros((na, nr), dtype=bool),
            "a_star": np.full(nr, np.nan),
        }

    map_001 = blank_map(a_lics.size, r_n_lics.size)
    map_010 = blank_map(a_lics.size, r_n_lics.size)
    for row in rows2:
        mp = map_001 if abs(float(row["a_B_Lambda"]) - 0.01) < 1e-6 else map_010
        i = a_idx[float(row["a_Lambda"])]
        j = r_idx[float(row["r_n_Lambda"])]
        mp["Z"][i, j] = float(row["Z"])
        mp["Z_MF"][i, j] = float(row["Z_MF"])
        mp["rel_dE"][i, j] = float(row["rel_dE"])
        mp["stable"][i, j] = row["stable"] == "True"
        mp["a_star"][j] = float(row["a_star_Lambda"])

    cut_densities = [5.0, 10.0, 20.0, 50.0, 100.0]
    cuts_raw: dict[tuple[float, float], list[tuple[float, float]]] = {}
    na_rows: list[dict[str, str]] = []
    r_na_set, a_na_set = set(), set()
    for row in _read_csv(BENCH_DIR / "fig3_polaron_cuts.csv"):
        if row["section"] == "fig7_lics_cut":
            key = (float(row["a_B_Lambda"]), float(row["r_n_Lambda"]))
            cuts_raw.setdefault(key, []).append((float(row["a_Lambda"]), float(row["N_ex_GS"])))
        elif row["section"] == "fig9_lina_map":
            na_rows.append(row)
            r_na_set.add(float(row["r_n_Lambda"]))
            a_na_set.add(float(row["a_Lambda"]))

    with jax.enable_x64():
        grid_pol = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0,
            breakpoints=(0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0),
            n_per_segment=4,
        )
        a_cut_grid = np.linspace(-0.08, -5.85, 80)
        cuts_data = {}
        for a_B_val in [0.01, 0.1]:
            for r_n in cut_densities:
                pts = cuts_raw[(a_B_val, r_n)]
                n_mf = np.array(
                    [
                        float(
                            bp.SphericalBosePolaron.create(
                                6.0 / 133.0, float(av), r_n ** (-3), a_B_val, grid_pol, l_max=1
                            ).mean_field_benchmark()["N_MF"]
                        )
                        for av in a_cut_grid
                    ]
                )
                a_gs = np.array([p[0] for p in pts])
                n_gs = np.array([p[1] for p in pts])
                cuts_data[(a_B_val, r_n)] = {
                    "a_gs": a_gs,
                    "N_gs": n_gs,
                    "a_all": a_cut_grid,
                    "N_mf": n_mf,
                    "a_star": float(a_gs[-1]),
                    "N_star": float(n_gs[-1]),
                }

    r_n_lina = np.array(sorted(r_na_set))
    a_lina = np.array(sorted(a_na_set, reverse=True))
    rna_i = {v: i for i, v in enumerate(r_n_lina)}
    ana_i = {v: i for i, v in enumerate(a_lina)}
    map_lina = blank_map(a_lina.size, r_n_lina.size)
    for row in na_rows:
        i = ana_i[float(row["a_Lambda"])]
        j = rna_i[float(row["r_n_Lambda"])]
        map_lina["Z"][i, j] = float(row["Z"])
        map_lina["rel_dE"][i, j] = float(row["rel_dE"])
        map_lina["stable"][i, j] = np.isfinite(float(row["rel_dE"]))
        map_lina["a_star"][j] = float(row["a_star_Lambda"])

    nc_a, nc_N = [], []
    for row in _read_csv(BENCH_DIR / "fig1_clusters.csv"):
        if row["panel"] == "a_c_curve":
            nc_a.append(float(row["a_Lambda"]))
            nc_N.append(float(row["N"]))
    nc_a_arr = np.array(nc_a)
    nc_N_arr = np.array(nc_N)

    yellow_zero = plt.cm.viridis_r(0.0)

    # Prepend exact non-interacting boundary a*Lambda = 0 (Z = Z_MF = 1, rel_dE = 0)
    # so colormaps reach a*Lambda = 0 cleanly with no thin white strip at the top.
    def _prepend_zero_a(a_vec: np.ndarray, mp: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        nr = mp["Z"].shape[1]
        a_ext = np.concatenate([[0.0], a_vec])
        mp_ext = {
            "Z": np.vstack([np.ones((1, nr)), mp["Z"]]),
            "Z_MF": np.vstack([np.ones((1, nr)), mp["Z_MF"]]),
            "rel_dE": np.vstack([np.zeros((1, nr)), mp["rel_dE"]]),
            "stable": np.vstack([np.ones((1, nr), dtype=bool), mp["stable"]]),
            "a_star": mp["a_star"],
        }
        return a_ext, mp_ext

    a_lics_ext, map_001 = _prepend_zero_a(a_lics, map_001)
    _, map_010 = _prepend_zero_a(a_lics, map_010)
    a_lina_ext, map_lina = _prepend_zero_a(a_lina, map_lina)
    RR, AA = np.meshgrid(r_n_lics, a_lics_ext)

    with plotting.style():
        # 2108 Fig. 6 (HERO THUMBNAIL!): Li-Cs Quasiparticle Weight Z
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.3), sharey=True)
        specs_z = [
            (axes[0], map_001, r"(a) $a_B\Lambda = 0.01$", [0.1, 0.8], False),
            (axes[1], map_010, r"(b) $a_B\Lambda = 0.1$", [0.2, 0.9], True),
        ]
        for ax, mp, title, mf_lvls, show_ref in specs_z:
            Z_smooth = _fill_below_a_star_for_gouraud(mp["Z"], mp["stable"])
            pcm = ax.pcolormesh(RR, AA, Z_smooth, shading="gouraud", cmap="viridis_r", vmin=0.0, vmax=1.0)
            ax.fill_between(r_n_lics, -6.0, mp["a_star"], facecolor=yellow_zero, edgecolor="none", zorder=3)
            ax.plot(r_n_lics, mp["a_star"], color="black", lw=2.2, zorder=5, label=r"$a^*(n_0)$")
            if show_ref:
                ax.plot(
                    r_n_lics,
                    map_001["a_star"],
                    color="black",
                    ls=":",
                    lw=1.35,
                    zorder=5,
                    label=r"$a^*$ ($a_B\Lambda=0.01$)",
                )
            c_lo = ax.contour(
                RR, AA, mp["Z_MF"], levels=[mf_lvls[0]], colors="black", linestyles="--", linewidths=1.25, zorder=4
            )
            c_hi = ax.contour(
                RR, AA, mp["Z_MF"], levels=[mf_lvls[1]], colors="white", linestyles="--", linewidths=1.25, zorder=4
            )
            ax.clabel(c_lo, fmt={mf_lvls[0]: rf"$Z_{{\mathrm{{MF}}}}={mf_lvls[0]:g}$"}, fontsize=8.0, inline=True)
            ax.clabel(c_hi, fmt={mf_lvls[1]: rf"$Z_{{\mathrm{{MF}}}}={mf_lvls[1]:g}$"}, fontsize=8.0, inline=True)
            ax.set_xscale("log")
            ax.set_xlim(2.0, 400.0)
            ax.set_ylim(-6.0, 0.0)
            ax.set_xlabel(r"$n_0^{-1/3}\Lambda$")
            ax.set_title(title)
            if show_ref:
                ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
        axes[0].set_ylabel(r"$a\Lambda$")
        cbar = fig.colorbar(pcm, ax=axes, pad=0.02, aspect=22)
        cbar.set_label(r"Quasiparticle weight $Z$", fontsize=9.5)
        cbar.set_ticks([0.0, 0.5, 1.0])
        _save_webp(fig, "repro_fig2_polaron_phase_map.webp")

        # 2108 Fig. 8: Li-Cs Beyond-Mean-Field Energy Shift
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.3), sharey=True)
        norm_e = PowerNorm(gamma=1.0 / 3.0, vmin=0.0, vmax=0.085)
        specs_e = [
            (axes[0], map_001, r"(a) $a_B\Lambda = 0.01$", False),
            (axes[1], map_010, r"(b) $a_B\Lambda = 0.1$", True),
        ]
        for ax, mp, title, show_ref in specs_e:
            dE_smooth = np.clip(_fill_below_a_star_for_gouraud(mp["rel_dE"], mp["stable"]), 0.0, 0.085)
            pcm_e = ax.pcolormesh(RR, AA, dE_smooth, shading="gouraud", cmap="PuBu", norm=norm_e)
            ax.fill_between(
                r_n_lics, -6.0, mp["a_star"], facecolor="white", hatch="/", edgecolor="#9AA3AC", lw=0.0, zorder=3
            )
            ax.plot(r_n_lics, mp["a_star"], color="black", lw=2.2, zorder=5, label=r"$a^*(n_0)$")
            if show_ref:
                ax.plot(
                    r_n_lics,
                    map_001["a_star"],
                    color="black",
                    ls=":",
                    lw=1.35,
                    zorder=5,
                    label=r"$a^*$ ($a_B\Lambda=0.01$)",
                )
                ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
            ax.set_xscale("log")
            ax.set_xlim(2.0, 400.0)
            ax.set_ylim(-6.0, 0.0)
            ax.set_xlabel(r"$n_0^{-1/3}\Lambda$")
            ax.set_title(title)
        axes[0].set_ylabel(r"$a\Lambda$")
        cbar_e = fig.colorbar(pcm_e, ax=axes, pad=0.02, aspect=22)
        cbar_e.set_label(r"$(E - E_{\mathrm{MF}}) / E_{\mathrm{MF}}$", fontsize=9.5)
        cbar_e.set_ticks([0.0, 0.001, 0.01, 0.05])
        cbar_e.set_ticklabels(["0", "0.1%", "1%", "5%"])
        _save_webp(fig, "repro_2108_fig8_lics_e.webp")

        # 2108 Fig. 7: Cloud Excitations <N_ex> cuts (2x1)
        fig, axes = plt.subplots(2, 1, figsize=(5.6, 6.2), sharex=True)
        cut_colors = ["#38A169", "#2C9AB7", "#2B6CB0", "#6B46C1", "#D53F8C"]
        for row_idx, (a_B_val, panel_lbl) in enumerate([(0.01, "(a)"), (0.1, "(b)")]):
            ax = axes[row_idx]
            for col, r_n in zip(cut_colors, cut_densities):
                d = cuts_data[(a_B_val, r_n)]
                ax.plot(d["a_all"], d["N_mf"], color=col, ls=":", lw=1.15, alpha=0.9)
                ax.plot(d["a_gs"], d["N_gs"], color=col, ls="--", lw=1.55, label=rf"$n_0^{{-1/3}}\Lambda = {int(r_n)}$")
                ax.scatter([d["a_star"]], [d["N_star"]], color=col, marker="x", s=44, linewidths=1.6, zorder=5)
            ax.plot(nc_a_arr, nc_N_arr, color="black", lw=2.2, label=r"vacuum $N_c(a)$")
            ax.set_yscale("log")
            ax.set_xlim(0.0, -6.0)
            ax.set_ylim(1e-2, 260.0)
            ax.set_ylabel(r"$\langle \hat{N}_{\mathrm{ex}} \rangle$")
            ax.set_title(rf"{panel_lbl} Li–Cs polaron cloud ($a_B\Lambda = {a_B_val:g}$)")
            if row_idx == 0:
                ax.text(
                    0.97,
                    0.06,
                    "dashed: GS   dotted: CS (MF)\n" + r"$\times$: Gaussian breakdown $a^*$",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8.0,
                    color=plotting.GRAY,
                    bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.5),
                )
            else:
                ax.set_xlabel(r"$a\Lambda$")
                ax.legend(
                    loc="upper right",
                    ncol=2,
                    fontsize=7.8,
                    columnspacing=0.9,
                    frameon=True,
                    facecolor="white",
                    framealpha=0.92,
                    edgecolor="none",
                )
        _save_webp(fig, "repro_2108_fig7_colmech.webp")

        # 2108 Fig. 9: Li-Na Mass-Ratio Scaling (1x2 horizontal matching orig)
        RR_na, AA_na = np.meshgrid(r_n_lina, a_lina_ext)
        fig, (ax_z, ax_e) = plt.subplots(1, 2, figsize=(9.0, 4.3), sharey=True)
        Z_na_smooth = _fill_below_a_star_for_gouraud(map_lina["Z"], map_lina["stable"])
        pcm_nz = ax_z.pcolormesh(RR_na, AA_na, Z_na_smooth, shading="gouraud", cmap="viridis_r", vmin=0.0, vmax=1.0)
        ax_z.fill_between(r_n_lina, -20.0, map_lina["a_star"], facecolor=yellow_zero, edgecolor="none", zorder=3)
        ax_z.plot(r_n_lina, map_lina["a_star"], color="black", lw=2.2, zorder=5)
        ax_z.hlines(-18.948, 220.0, 1000.0, colors=plotting.INK, linestyles="--", lw=1.1, zorder=4)
        ax_z.text(200.0, -18.5, r"$a_- = -19.0$", color=plotting.INK, fontsize=8.4, ha="right", zorder=5)
        ax_z.set_xscale("log")
        ax_z.set_xlim(5.0, 1000.0)
        ax_z.set_ylim(-20.0, 0.0)
        ax_z.set_xlabel(r"$n_0^{-1/3}\Lambda$")
        ax_z.set_ylabel(r"$a\Lambda$")
        ax_z.set_title(r"(a) Li–Na residue $Z$ ($M/m=6/23,\ a_B\Lambda=0.1$)")
        cb_nz = fig.colorbar(pcm_nz, ax=ax_z, pad=0.025, aspect=22)
        cb_nz.set_label(r"$Z$", fontsize=9)
        cb_nz.set_ticks([0.0, 0.5, 1.0])

        norm_na = PowerNorm(gamma=1.0 / 3.0, vmin=0.0, vmax=0.18)
        dE_na_smooth = np.clip(_fill_below_a_star_for_gouraud(map_lina["rel_dE"], map_lina["stable"]), 0.0, 0.18)
        pcm_ne = ax_e.pcolormesh(RR_na, AA_na, dE_na_smooth, shading="gouraud", cmap="PuBu", norm=norm_na)
        ax_e.fill_between(
            r_n_lina, -20.0, map_lina["a_star"], facecolor="white", hatch="/", edgecolor="#9AA3AC", lw=0.0, zorder=3
        )
        ax_e.plot(r_n_lina, map_lina["a_star"], color="black", lw=2.2, zorder=5)
        ax_e.set_xscale("log")
        ax_e.set_xlim(5.0, 1000.0)
        ax_e.set_ylim(-20.0, 0.0)
        ax_e.set_xlabel(r"$n_0^{-1/3}\Lambda$")
        ax_e.set_title(r"(b) Li–Na energy shift $(E - E_{\mathrm{MF}})/E_{\mathrm{MF}}$")
        cb_ne = fig.colorbar(pcm_ne, ax=ax_e, pad=0.025, aspect=22)
        cb_ne.set_label(r"$\Delta E / E_{\mathrm{MF}}$", fontsize=9)
        cb_ne.set_ticks([0.0, 0.001, 0.01, 0.10])
        cb_ne.set_ticklabels(["0", "0.1%", "1%", "10%"])
        _save_webp(fig, "repro_2108_fig9_lina.webp")


# =============================================================================
# 3. arXiv:2306.09075 Figs. 9, 10, 11, 12 (Analytical Landau Model, ~7 s CPU)
# =============================================================================


def render_2306_landau_figures() -> None:
    t0 = time.perf_counter()
    M_lics = 6.0 / 133.0
    with jax.enable_x64():
        # Fig. 9: U = 0 landscape
        n0_9 = 1.25e-5
        mod0 = bp.LandauBosePolaron.create(M_lics, aB_over_LU=0.0, L_U=2.0, sigma_g=1.0)
        scale_9 = float(mod0.mu_r) * (n0_9 ** (-2.0 / 3.0))
        x_9 = np.linspace(0.0, 1.0, 401)
        a_list_9 = [-6.0, -7.0, -8.0, -9.0, -10.0]
        fig9_curves = {}
        for aeff in a_list_9:
            E_coh = np.asarray(mod0.energy_coherent(jnp.asarray(x_9), aeff, n0_9)) * scale_9
            E_g = np.asarray(mod0.energy_zero_repulsion(jnp.asarray(x_9), aeff, n0_9)) * scale_9
            fig9_curves[aeff] = (E_coh, E_g)

        # Fig. 10: Finite-U landscapes (L_U = 4.5, a_B/L_U = 0.7, 0.9, 1.1)
        LU_10 = 4.5
        a_list_10 = np.linspace(-8.0, -17.0, 19)
        ab_list_10 = [
            (0.7, r"(a) 1st-order transition ($a_B/L_U = 0.7$)", 3.3),
            (0.9, r"(b) Critical point ($a_B/L_U = 0.9$)", 2.4),
            (1.1, r"(c) Crossover ($a_B/L_U = 1.1$)", 1.5),
        ]
        fig10_data = {}
        for ab_val, title, xmax in ab_list_10:
            mod = bp.LandauBosePolaron.create(M_lics, aB_over_LU=ab_val, L_U=LU_10, sigma_g=1.0)
            a_m = float(mod.a_eff_minus)
            xs = np.linspace(0.0, xmax, 401)
            curves = []
            for aeff in a_list_10:
                if np.isfinite(a_m) and a_m < 0.0 and aeff <= a_m + 0.05:
                    continue
                E_val = np.asarray(mod.energy(jnp.asarray(xs), float(aeff), n0_9)) * scale_9
                curves.append((float(aeff), E_val))
            fig10_data[ab_val] = (title, xmax, xs, curves, a_m)

        # Fig. 11: Strong-coupling phase diagram (n0 = 2.5e-5, L_U = 2.0)
        n0_11 = 2.5e-5
        LU_11 = 2.0
        ab_grid_11 = np.linspace(0.02, 1.50, 95)
        inva_grid_11 = np.linspace(-0.22, -0.05, 110)
        E_map_11 = np.full((inva_grid_11.size, ab_grid_11.size), np.nan, dtype=np.float64)
        inv_a_1st = np.full(ab_grid_11.size, np.nan, dtype=np.float64)
        inv_a_inst = np.full(ab_grid_11.size, np.nan, dtype=np.float64)
        inv_a_minus_11 = np.full(ab_grid_11.size, np.nan, dtype=np.float64)
        for j, ab_val in enumerate(ab_grid_11):
            mod = bp.LandauBosePolaron.create(M_lics, aB_over_LU=float(ab_val), L_U=LU_11, sigma_g=1.0)
            b = mod.phase_boundaries(n0_11, inv_a_min=-0.22, inv_a_max=-0.05, n_scan=90)
            inv_a_minus_11[j] = b["inv_a_minus"]
            if b["has_first_order"]:
                inv_a_1st[j] = b["inv_a_first_order"]
                inv_a_inst[j] = b["inv_a_instability"]
            M_val = float(mod.M)
            for i, inva in enumerate(inva_grid_11):
                info = mod.analyze_landscape(1.0 / float(inva), n0_11, phi_norm_max=7.0, n_grid=800)
                if not info["valid"]:
                    continue
                E_show = info["E_polaron"] if info["is_double_well"] else info["E_ground"]
                E_map_11[i, j] = abs(E_show) * M_val
            # Extend last valid value below inv_a_minus so the smooth gray mask has zero seam
            ok = np.where(np.isfinite(E_map_11[:, j]))[0]
            if ok.size > 0:
                last_i = int(ok[-1])
                E_map_11[last_i + 1 :, j] = E_map_11[last_i, j]
        cp_11 = bp.LandauBosePolaron.critical_point(M_lics, n0_11, L_U=LU_11, sigma_g=1.0)

        # Fig. 12: Mass-ratio stability diagram (n0 = 1.25e-5, L_U = 2.0)
        n0_12 = 1.25e-5
        LU_12 = 2.0
        mass_grid = np.geomspace(0.016, 1.8, 44)
        ab_grid_12 = np.linspace(0.04, 1.70, 64)
        inva_c_map = np.full((mass_grid.size, ab_grid_12.size), np.nan, dtype=np.float64)
        ab_crit_boundary = np.zeros(mass_grid.size, dtype=np.float64)
        for i, mass_r in enumerate(mass_grid):
            cp_m = bp.LandauBosePolaron.critical_point(
                float(mass_r), n0_12, L_U=LU_12, sigma_g=1.0, aB_lo=0.01, aB_hi=1.6, tol=5e-3
            )
            ab_crit_boundary[i] = cp_m["aB_over_LU_crit"]
            for j, ab_val in enumerate(ab_grid_12):
                if ab_val > ab_crit_boundary[i]:
                    continue
                mod = bp.LandauBosePolaron.create(float(mass_r), aB_over_LU=float(ab_val), L_U=LU_12, sigma_g=1.0)
                b = mod.phase_boundaries(n0_12, inv_a_min=-0.22, inv_a_max=-0.01, n_scan=75)
                if b["has_first_order"]:
                    inva_c_map[i, j] = b["inv_a_instability"]

    print(f"  Computed Landau Figs. 9–12 in {time.perf_counter() - t0:.2f} s")

    with plotting.style():
        # 2306 Fig. 9
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        cmap_9 = plt.cm.cool(np.linspace(0.05, 0.95, len(a_list_9)))
        for col, aeff in zip(cmap_9, a_list_9):
            E_coh, E_g = fig9_curves[aeff]
            ax.plot(x_9, E_coh, color=col, ls="--", lw=1.15, alpha=0.85)
            ax.plot(x_9, E_g, color=col, ls="-", lw=1.65, label=rf"$a_{{\mathrm{{eff}}}}\sigma_g^{{-1/2}} = {int(aeff)}$")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-3.0, 3.0)
        ax.set_xlabel(r"$\phi \sqrt{S_0}$")
        ax.set_ylabel(r"$E\,\mu_r n_0^{-2/3}$")
        ax.set_title(r"$U = 0$ Landau energy landscape (solid: GS, dashed: CS)")
        ax.legend(loc="upper right", fontsize=8.4)
        _save_webp(fig, "repro_2306_fig9_landau_noU.webp")

        # 2306 Fig. 10 (1x3 with top horizontal colorbar)
        fig = plt.figure(figsize=(9.4, 4.3), constrained_layout=False)
        gs = GridSpec(
            2,
            3,
            figure=fig,
            height_ratios=[0.11, 0.89],
            left=0.075,
            right=0.985,
            top=0.89,
            bottom=0.13,
            wspace=0.14,
            hspace=0.34,
        )
        ax_cb = fig.add_subplot(gs[0, :])
        cmap_10 = LinearSegmentedColormap.from_list(
            "landau10", ["#C8232C", "#B8249A", "#5028C6", "#1664C0", "#1EC5C8"], N=256
        )
        bounds_10 = np.linspace(-17.25, -7.75, 20)
        norm_10 = BoundaryNorm(bounds_10, cmap_10.N)
        sm_10 = plt.cm.ScalarMappable(cmap=cmap_10, norm=norm_10)
        sm_10.set_array([])
        cb = fig.colorbar(sm_10, cax=ax_cb, orientation="horizontal")
        cb.set_ticks(np.arange(-17, -7, 1))
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.xaxis.set_label_position("top")
        cb.set_label(r"$a_{\mathrm{eff}}\sigma_g^{-1/2}$", fontsize=9.5, labelpad=4)
        cb.ax.tick_params(labelsize=8.0, pad=2)

        for idx_p, (ab_val, stitle, xmax) in enumerate(ab_list_10):
            ax_p = fig.add_subplot(gs[1, idx_p])
            _, _, xs, curves, _ = fig10_data[ab_val]
            for aeff, Eval in curves:
                ax_p.plot(xs, Eval, color=cmap_10(norm_10(aeff)), lw=1.15)
            ax_p.set_xlim(0.0, xmax)
            ax_p.set_ylim(-5.5, 3.5)
            ax_p.set_xlabel(r"$\phi \sqrt{S_0}$")
            ax_p.set_title(stitle, fontsize=8.8, loc="left", pad=5)
            if idx_p == 0:
                ax_p.set_ylabel(r"$E\,\mu_r n_0^{-2/3}$")
            else:
                plt.setp(ax_p.get_yticklabels(), visible=False)
        _save_webp(fig, "repro_2306_fig10_landau_U.webp")

        # 2306 Fig. 11: Strong-coupling phase diagram
        fig, ax = plt.subplots(figsize=(6.2, 4.3))
        ax.set_facecolor("#D6D9DC")
        AB11, IA11 = np.meshgrid(ab_grid_11, inva_grid_11)
        valid_mask = np.isfinite(E_map_11) & (E_map_11 > 0.0)
        E_plot = np.where(valid_mask, np.clip(E_map_11, 2e-4, 2.0), np.nan)
        pcm = ax.pcolormesh(
            AB11,
            IA11,
            E_plot,
            shading="auto",
            cmap="viridis",
            norm=LogNorm(vmin=3e-4, vmax=1.5),
            edgecolors="none",
            rasterized=True,
        )
        # Smooth gray mask below the analytical breakdown boundary inv_a_minus(a_B/L_U)
        mask_gray = np.isfinite(inv_a_minus_11) & (inv_a_minus_11 <= -0.05)
        ax.fill_between(
            ab_grid_11,
            -0.05,
            np.where(mask_gray, inv_a_minus_11, -0.05),
            facecolor="#D6D9DC",
            edgecolor="none",
            zorder=4,
        )
        fo_mask = np.isfinite(inv_a_inst)
        ax.plot(ab_grid_11[fo_mask], inv_a_1st[fo_mask], color="white", ls=":", lw=2.0, zorder=5, label="1st-order transition")
        ax.plot(ab_grid_11[fo_mask], inv_a_inst[fo_mask], color="#E11D48", ls="-", lw=2.0, zorder=5, label="polaronic instability")
        ax.scatter(
            [cp_11["aB_over_LU_crit"]],
            [cp_11["inv_a_crit"]],
            color="white",
            edgecolor=plotting.INK,
            marker="s",
            s=52,
            zorder=6,
        )
        ax.text(cp_11["aB_over_LU_crit"] + 0.05, cp_11["inv_a_crit"] + 0.005, "crit. point", color="white", fontsize=8.8)
        ax.text(0.86, -0.185, "polaron", color="white", fontsize=10.2)
        ax.text(0.20, -0.095, "cluster", color=plotting.INK, fontsize=10.2)
        ax.set_xlim(0.02, 1.50)
        ax.set_ylim(-0.05, -0.22)
        ax.set_xlabel(r"$a_B / L_U$")
        ax.set_ylabel(r"$\sigma_g^{1/2} a_{\mathrm{eff}}^{-1}$")
        ax.set_title(r"Analytical Landau phase diagram ($^6\mathrm{Li}$–$^{133}\mathrm{Cs}$)")
        cbar_c = fig.colorbar(pcm, ax=ax, pad=0.025, aspect=22)
        cbar_c.set_label(r"$|E|\ (M^{-1}\sigma_g^{-1})$", fontsize=9)
        ax.legend(loc="upper right", fontsize=8.0, labelcolor="white", facecolor="none")
        _save_webp(fig, "repro_2306_fig11_phasediag.webp")

        # 2306 Fig. 12: Impurity-mass stability diagram (silky Gouraud shading + smooth white crossover mask)
        inva_c_smooth = inva_c_map.copy()
        for i in range(inva_c_smooth.shape[0]):
            ok = np.where(np.isfinite(inva_c_smooth[i]))[0]
            if ok.size > 0:
                inva_c_smooth[i, ok[-1] + 1 :] = inva_c_smooth[i, ok[-1]]
                inva_c_smooth[i, : ok[0]] = inva_c_smooth[i, ok[0]]
            else:
                inva_c_smooth[i, :] = -0.035
        fig, ax = plt.subplots(figsize=(6.2, 4.3))
        AB12, MM12 = np.meshgrid(ab_grid_12, mass_grid)
        pcm_d = ax.pcolormesh(
            AB12,
            MM12,
            inva_c_smooth,
            shading="gouraud",
            cmap="Reds_r",
            vmin=-0.12,
            vmax=-0.035,
            rasterized=True,
        )
        ax.fill_betweenx(mass_grid, ab_crit_boundary, 1.70, facecolor="white", edgecolor="none", zorder=3)
        ax.plot(ab_crit_boundary, mass_grid, color=plotting.INK, ls="--", lw=2.0, zorder=5)
        ax.set_yscale("log")
        ax.set_xlim(0.04, 1.65)
        ax.set_ylim(0.017, 1.8)
        ax.set_xlabel(r"$a_B / L_U$")
        ax.set_ylabel(r"$M / m$")
        ax.set_title(r"Impurity-mass stability diagram ($n_0\sigma_g^{3/2} = 1.25\times 10^{-5}$)")
        ax.text(0.84, 0.48, "crossover regime", fontsize=10.0, color=plotting.INK)
        ax.text(0.10, 0.028, "instability regime\n(first order)", fontsize=9.4, color="white")
        ax.text(
            0.70,
            0.135,
            "critical boundary (2nd order)",
            fontsize=8.4,
            color=plotting.INK,
            rotation=-38,
            ha="center",
            va="center",
        )
        cbar_d = fig.colorbar(pcm_d, ax=ax, pad=0.025, aspect=22)
        cbar_d.set_label(r"$\sigma_g^{1/2} / a_c$", fontsize=9)
        _save_webp(fig, "repro_2306_fig12_massdiag.webp")


# =============================================================================
# 4. arXiv:2306.09075 Figs. 3 & 5 + Extensions & Zero-Density Proof
# =============================================================================


def compute_fig5_density_sweep(csv_path: Path) -> list[dict]:
    """Compute 6-density GS & DE sweeps + dimer/trimer/cluster0 for arXiv:2306.09075 Fig. 5."""
    t0 = time.perf_counter()
    M_lics = 6.0 / 133.0
    densities = [10.0 ** (-5.5), 10.0 ** (-5.0), 10.0 ** (-4.5), 10.0 ** (-4.0), 10.0 ** (-3.5), 10.0 ** (-3.0)]
    inv_a_15 = np.concatenate(
        [
            np.linspace(-0.70, -0.36, 7, endpoint=False),
            np.linspace(-0.36, -0.10, 14, endpoint=False),
            np.linspace(-0.10, 0.20, 8),
        ]
    )
    inv_a_27 = np.concatenate(
        [
            np.linspace(-0.40, -0.14, 7, endpoint=False),
            np.linspace(-0.14, 0.16, 13, endpoint=False),
            np.linspace(0.16, 0.50, 8),
        ]
    )

    rows: list[dict] = []
    with jax.enable_x64():
        ref = bp.BeyondBogoliubovBosePolaron.create(M_lics, 0.0, 1e-5, 1.5, L_g=1.0, L_U=2.3, n_grid=24, l_max=3)

        for a_B, grid_a in [(1.5, inv_a_15), (2.7, inv_a_27)]:
            # Six background densities: GS (polaron forward) and DE
            for n0 in densities:
                prev_gs, prev_de = None, None
                for inv_a in grid_a:
                    mod = bp.BeyondBogoliubovBosePolaron.create(
                        M_lics,
                        float(inv_a),
                        n0,
                        a_B,
                        L_g=1.0,
                        L_U=2.3,
                        n_grid=24,
                        l_max=3,
                        grid=ref.grid,
                        r_grid=ref.r_grid,
                    )
                    gs = mod.solve_gaussian(init=prev_gs, branch="polaron", max_iter=380, tol=1e-6)
                    de = mod.solve_double_excitation(init_vec=prev_de, max_iter=95, tol=1e-8)
                    prev_gs, prev_de = gs["state"], de["vec"]
                    rows.append(
                        {
                            "kind": "polaron",
                            "a_B_Lg": a_B,
                            "log10_n0": round(math.log10(n0), 2),
                            "inv_a_Lg": float(inv_a),
                            "E_GS_M": float(gs["E"] * M_lics),
                            "E_DE_M": float(de["E"] * M_lics),
                        }
                    )

            # Zero-density reference curves: dimer (1b), trimer (2b), and Gaussian cluster
            prev_p = None
            dim_vals, tri_vals = [], []
            for inv_a in grid_a:
                mod = bp.BeyondBogoliubovBosePolaron.create(
                    M_lics,
                    float(inv_a),
                    0.0,
                    a_B,
                    L_g=1.0,
                    L_U=2.3,
                    n_grid=24,
                    l_max=3,
                    grid=ref.grid,
                    r_grid=ref.r_grid,
                )
                r1 = mod.solve_double_excitation(sector="single")
                r2 = mod.solve_double_excitation(sector="pair", init_vec=prev_p, max_iter=95, tol=1e-8)
                prev_p = r2["vec"]
                dim_vals.append(float(r1["E"] * M_lics) if r1["E"] < -1e-5 else float("nan"))
                tri_vals.append(float(r2["E"] * M_lics) if r2["E"] < -1e-5 else float("nan"))

            prev_c = None
            clu_vals = []
            for inv_a in grid_a[::-1]:
                mod = bp.BeyondBogoliubovBosePolaron.create(
                    M_lics,
                    float(inv_a),
                    0.0,
                    a_B,
                    L_g=1.0,
                    L_U=2.3,
                    n_grid=24,
                    l_max=3,
                    grid=ref.grid,
                    r_grid=ref.r_grid,
                )
                gc = mod.solve_gaussian(init=prev_c, branch="cluster", max_iter=380, tol=1e-6)
                if gc["E"] < -1e-4 and gc["N_ex"] > 1.0:
                    prev_c = gc["state"]
                    clu_vals.append(float(gc["E"] * M_lics))
                else:
                    clu_vals.append(float("nan"))
            clu_vals = clu_vals[::-1]

            for inv_a, ed, et, ec in zip(grid_a, dim_vals, tri_vals, clu_vals):
                rows.append(
                    {
                        "kind": "vacuum",
                        "a_B_Lg": a_B,
                        "log10_n0": float("nan"),
                        "inv_a_Lg": float(inv_a),
                        "E_GS_M": ec,
                        "E_DE_M": et,
                        "E_dimer_M": ed,
                    }
                )

    # Ensure uniform keys across all rows
    for r in rows:
        r.setdefault("E_dimer_M", float("nan"))
    _write_csv(csv_path, rows)
    print(f"  Computed 2306 Fig. 5 density sweep ({len(rows)} rows) in {time.perf_counter() - t0:.2f} s")
    return rows


def render_2306_full_and_extensions(*, plot_only: bool) -> None:
    curve_rows = _read_csv(BENCH_DIR / "fig5_beyond_bogoliubov_curves.csv")
    prof_rows = _read_csv(BENCH_DIR / "fig5_beyond_bogoliubov_profiles.csv")
    tan_rows = _read_csv(BENCH_DIR / "fig5_zero_density_tangent.csv")

    density_csv = BENCH_DIR / "fig5_density_sweep.csv"
    if plot_only and density_csv.exists():
        dens_rows = _read_csv(density_csv)
    else:
        dens_rows = compute_fig5_density_sweep(density_csv)

    def _by_regime(name: str) -> dict[str, np.ndarray]:
        sub = [r for r in curve_rows if r["regime"] == name]
        keys = [
            "inv_a_n13",
            "inv_a_Lg",
            "E_CS_En",
            "E_GS_En",
            "E_GS_clu_En",
            "E_DE_En",
            "E_CS_M",
            "E_GS_M",
            "E_GS_clu_M",
            "E_DE_M",
            "Z_CS",
            "Z_GS",
            "Z_DE",
            "Delta_N_CS",
            "Delta_N_GS",
            "Delta_N_DE",
        ]
        return {k: np.array([float(r[k]) for r in sub], dtype=np.float64) for k in keys}

    def _by_profile(name: str) -> dict[str, np.ndarray]:
        sub = [r for r in prof_rows if r["profile"] == name]
        keys = ["r_Lg", "rho_n0_CS", "rho_n0_GS", "rho_n0_DE"]
        return {k: np.array([float(r[k]) for r in sub], dtype=np.float64) for k in keys}

    d_inst = _by_regime("LiCs_aB1.5")
    d_xover = _by_regime("LiCs_aB2.7")
    p_xover = _by_profile("crossover_aB2.7")
    p_clu = _by_profile("cluster_aB1.5")

    with plotting.style():
        # ------------------------------------------------------------------
        # 2306 Fig. 3: CS, DE, GS comparison at n_0 = 1e-5 L_g^{-3} (exact n_grid=64 CSV)
        # ------------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.2), sharey=True)
        x1 = d_inst["inv_a_Lg"]
        e_gs1 = np.abs(d_inst["E_GS_M"])
        ratios = e_gs1[1:] / np.maximum(e_gs1[:-1], 1e-30)
        j_idx = int(np.argmax(ratios)) if np.max(ratios) > 5.0 else -1

        ax1.plot(x1, np.abs(d_inst["E_CS_M"]), color=plotting.INK, ls="--", lw=1.5, label="CS")
        ax1.plot(x1, np.abs(d_inst["E_DE_M"]), color=plotting.BLUE, ls="-.", lw=1.65, label="DE")
        if j_idx >= 0:
            ax1.plot(x1[: j_idx + 1], e_gs1[: j_idx + 1], color=plotting.RUST, ls="-", lw=1.85, label="GS")
            ax1.plot(x1[j_idx + 1 :], e_gs1[j_idx + 1 :], color=plotting.RUST, ls="-", lw=1.85)
            ax1.plot(
                [x1[j_idx], x1[j_idx + 1]],
                [e_gs1[j_idx], e_gs1[j_idx + 1]],
                color=plotting.RUST,
                ls=":",
                lw=1.45,
            )
            ax1.scatter(
                [x1[j_idx], x1[j_idx + 1]],
                [e_gs1[j_idx], e_gs1[j_idx + 1]],
                color=plotting.RUST,
                s=34,
                zorder=6,
            )
        clu_mask = np.isfinite(d_inst["E_GS_clu_M"])
        if np.any(clu_mask):
            ax1.plot(
                x1[clu_mask],
                np.abs(d_inst["E_GS_clu_M"][clu_mask]),
                color=plotting.RUST,
                ls="--",
                lw=1.45,
                alpha=0.88,
                label="GS (cluster)",
            )
        ax1.set_yscale("log")
        ax1.set_ylim(4.0, 8e-5)
        ax1.yaxis.set_major_formatter(FuncFormatter(_neg_log_formatter))
        ax1.set_xlim(-0.46, 0.42)
        ax1.set_xlabel(r"$a^{-1} L_g$")
        ax1.set_ylabel(r"Energy ($M^{-1} L_g^{-2}$)")
        ax1.set_title(r"(a) $a_B = 1.5\,L_g$ (first-order instability)")

        x2 = d_xover["inv_a_Lg"]
        ax2.plot(x2, np.abs(d_xover["E_CS_M"]), color=plotting.INK, ls="--", lw=1.5)
        ax2.plot(x2, np.abs(d_xover["E_DE_M"]), color=plotting.BLUE, ls="-.", lw=1.65)
        ax2.plot(x2, np.abs(d_xover["E_GS_M"]), color=plotting.RUST, ls="-", lw=1.85)
        ax2.set_xlim(-0.46, 0.42)
        ax2.set_xlabel(r"$a^{-1} L_g$")
        ax2.set_title(r"(b) $a_B = 2.7\,L_g$ (smooth crossover)")

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9.0, bbox_to_anchor=(0.53, 1.07), frameon=False)
        _save_webp(fig, "repro_2306_fig3_ansatz_cmp.webp")

        # ------------------------------------------------------------------
        # 2306 Fig. 5: 1x4 Density sweep for GS & DE across 6 densities + vacuum curves
        # ------------------------------------------------------------------
        fig = plt.figure(figsize=(11.2, 4.4), constrained_layout=False)
        gs = GridSpec(1, 4, figure=fig, left=0.07, right=0.99, top=0.73, bottom=0.14, wspace=0.14)
        axes5 = [fig.add_subplot(gs[0, k]) for k in range(4)]
        for k in range(1, 4):
            axes5[k].sharey(axes5[0])

        log_dens = [-5.5, -5.0, -4.5, -4.0, -3.5, -3.0]
        dens_colors = ["#22C55E", "#0EA5E9", "#2563EB", "#9333EA", "#DB2777", "#D97706"]
        panel_specs = [
            (0, 1.5, "GS", r"(a) $a_B = 1.5\,L_g$", (-0.70, 0.20)),
            (1, 2.7, "GS", r"(b) $a_B = 2.7\,L_g$", (-0.40, 0.50)),
            (2, 1.5, "DE", r"(c) $a_B = 1.5\,L_g$", (-0.70, 0.20)),
            (3, 2.7, "DE", r"(d) $a_B = 2.7\,L_g$", (-0.40, 0.50)),
        ]

        for idx_p, a_B_val, ansatz, title, xlims in panel_specs:
            ax = axes5[idx_p]
            # Plot 6 density curves
            for ld, col in zip(log_dens, dens_colors):
                sub = [
                    r
                    for r in dens_rows
                    if r["kind"] == "polaron"
                    and abs(float(r["a_B_Lg"]) - a_B_val) < 1e-6
                    and abs(float(r["log10_n0"]) - ld) < 1e-4
                ]
                xs = np.array([float(r["inv_a_Lg"]) for r in sub])
                es = np.abs(np.array([float(r["E_GS_M" if ansatz == "GS" else "E_DE_M"]) for r in sub]))
                ls_cur = "-" if ansatz == "GS" else "-."
                if ansatz == "GS" and a_B_val < 2.0:
                    rats = es[1:] / np.maximum(es[:-1], 1e-30)
                    jm = int(np.argmax(rats))
                    if rats[jm] > 8.0:
                        ax.plot(xs[: jm + 1], es[: jm + 1], color=col, ls=ls_cur, lw=1.4)
                        ax.plot(xs[jm + 1 :], es[jm + 1 :], color=col, ls=ls_cur, lw=1.4)
                        ax.plot([xs[jm], xs[jm + 1]], [es[jm], es[jm + 1]], color=col, ls=":", lw=1.2)
                        ax.scatter([xs[jm], xs[jm + 1]], [es[jm], es[jm + 1]], color=col, s=20, zorder=5)
                        continue
                ax.plot(xs, es, color=col, ls=ls_cur, lw=1.4)

            # Plot vacuum reference curves (dimer, trimer, GS cluster)
            vsub = [r for r in dens_rows if r["kind"] == "vacuum" and abs(float(r["a_B_Lg"]) - a_B_val) < 1e-6]
            xv = np.array([float(r["inv_a_Lg"]) for r in vsub])
            ed = np.abs(np.array([float(r["E_dimer_M"]) for r in vsub]))
            et = np.abs(np.array([float(r["E_DE_M"]) for r in vsub]))
            ec = np.abs(np.array([float(r["E_GS_M"]) for r in vsub]))
            m_d = np.isfinite(ed)
            m_t = np.isfinite(et)
            m_c = np.isfinite(ec)
            if np.any(m_d):
                ax.plot(xv[m_d], ed[m_d], color="black", ls="--", lw=1.2)
            if np.any(m_t):
                ax.plot(xv[m_t], et[m_t], color="black", ls="--", lw=1.15, marker="v", ms=3.5, markevery=2)
            if np.any(m_c):
                ax.plot(xv[m_c], ec[m_c], color="black", ls="-", lw=1.8)

            ax.set_xlim(*xlims)
            ax.set_xticks([-0.5, 0.0] if a_B_val < 2.0 else [0.0, 0.5])
            ax.set_xlabel(r"$a^{-1} L_g$")
            ax.set_title(title, fontsize=9.2, loc="left", pad=5)
            if idx_p == 0:
                ax.set_yscale("log")
                ax.set_ylim(3.5, 2.0e-5)
                ax.yaxis.set_major_formatter(FuncFormatter(_neg_log_formatter))
                ax.set_ylabel(r"Energy ($M^{-1} L_g^{-2}$)")
            else:
                plt.setp(ax.get_yticklabels(), visible=False)

        # Group headers over (a,b) and (c,d)
        fig.text(0.295, 0.805, "Gaussian state", ha="center", va="bottom", fontsize=10.2, style="italic", color=plotting.INK)
        fig.text(0.765, 0.805, "Double excitation", ha="center", va="bottom", fontsize=10.2, style="italic", color=plotting.INK)

        # Clean top legend
        leg_handles = [
            Line2D([0], [0], color="black", ls="--", lw=1.2, label="dimer"),
            Line2D([0], [0], color="black", ls="--", lw=1.15, marker="v", ms=4.0, label="trimer"),
            Line2D([0], [0], color="black", ls="-", lw=1.8, label="GS cluster ($n_0=0$)"),
        ] + [
            Line2D([0], [0], color=col, ls="-", lw=1.6, label=rf"$n_0 L_g^3 = 10^{{{ld:.1f}}}$")
            for ld, col in zip(log_dens, dens_colors)
        ]
        fig.legend(
            handles=leg_handles,
            loc="upper center",
            ncol=5,
            fontsize=8.1,
            bbox_to_anchor=(0.53, 0.99),
            columnspacing=1.1,
            handlelength=1.8,
            frameon=False,
        )
        _save_webp(fig, "repro_2306_fig5_cs_gs_de.webp")

        # ------------------------------------------------------------------
        # Standalone: Beyond-Bogoliubov Observables (Z, Delta N) & Radial Profiles
        # ------------------------------------------------------------------
        fig = plt.figure(figsize=(9.6, 4.7), constrained_layout=False)
        gs_o = GridSpec(1, 2, figure=fig, left=0.075, right=0.985, top=0.91, bottom=0.12, wspace=0.26)
        gs_left = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_o[0, 0], hspace=0.14)
        ax_z = fig.add_subplot(gs_left[0, 0])
        ax_n = fig.add_subplot(gs_left[1, 0], sharex=ax_z)
        ax_p = fig.add_subplot(gs_o[0, 1])

        x_i = d_inst["inv_a_n13"]
        x_x = d_xover["inv_a_n13"]
        ax_z.plot(x_i, d_inst["Z_CS"], color=plotting.INK, ls="--", lw=1.2, label=r"CS ($a_B=1.5$)")
        ax_z.plot(x_i, d_inst["Z_DE"], color=plotting.BLUE, ls="-.", lw=1.45, label=r"DE ($a_B=1.5$)")
        if j_idx >= 0:
            ax_z.plot(x_i[: j_idx + 1], d_inst["Z_GS"][: j_idx + 1], color=plotting.RUST, ls="-", lw=1.7, label=r"GS ($a_B=1.5$, jump)")
            ax_z.plot(x_i[j_idx + 1 :], d_inst["Z_GS"][j_idx + 1 :], color=plotting.RUST, ls="-", lw=1.7)
            ax_z.plot(
                [x_i[j_idx], x_i[j_idx + 1]],
                [d_inst["Z_GS"][j_idx], d_inst["Z_GS"][j_idx + 1]],
                color=plotting.RUST,
                ls=":",
                lw=1.3,
            )
        ax_z.plot(x_x, d_xover["Z_GS"], color=TEAL, ls="-", lw=1.45, label=r"GS ($a_B=2.7$, smooth)")
        ax_z.plot(x_x, d_xover["Z_DE"], color=plotting.BLUE, ls=":", lw=1.25, alpha=0.88, label=r"DE ($a_B=2.7$)")
        ax_z.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.75, alpha=0.65)
        ax_z.set_ylim(-0.05, 1.06)
        ax_z.set_xlim(-21.0, 18.5)
        ax_z.set_ylabel(r"Residue $Z$")
        ax_z.set_title(r"(a) Quasiparticle residue $Z$ & excess bosons $\Delta N$")
        plt.setp(ax_z.get_xticklabels(), visible=False)
        ax_z.legend(
            loc="upper right",
            fontsize=7.2,
            ncol=1,
            handlelength=1.45,
            labelspacing=0.32,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="none",
        )

        ax_n.plot(x_i, np.maximum(d_inst["Delta_N_CS"], 1e-3), color=plotting.INK, ls="--", lw=1.2)
        ax_n.plot(x_i, np.maximum(d_inst["Delta_N_DE"], 1e-3), color=plotting.BLUE, ls="-.", lw=1.45)
        if j_idx >= 0:
            ax_n.plot(x_i[: j_idx + 1], np.maximum(d_inst["Delta_N_GS"][: j_idx + 1], 1e-3), color=plotting.RUST, ls="-", lw=1.7)
            ax_n.plot(x_i[j_idx + 1 :], np.maximum(d_inst["Delta_N_GS"][j_idx + 1 :], 1e-3), color=plotting.RUST, ls="-", lw=1.7)
            ax_n.plot(
                [x_i[j_idx], x_i[j_idx + 1]],
                [max(d_inst["Delta_N_GS"][j_idx], 1e-3), max(d_inst["Delta_N_GS"][j_idx + 1], 1e-3)],
                color=plotting.RUST,
                ls=":",
                lw=1.3,
            )
        ax_n.plot(x_x, np.maximum(d_xover["Delta_N_GS"], 1e-3), color=TEAL, ls="-", lw=1.45)
        ax_n.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.75, alpha=0.65)
        ax_n.set_yscale("log")
        ax_n.set_ylim(0.5, 1.5e3)
        ax_n.set_xlabel(r"$(a_{IB} n_0^{1/3})^{-1}$")
        ax_n.set_ylabel(r"Excess $\Delta N$")

        r_c = p_clu["r_Lg"]
        r_x = p_xover["r_Lg"]
        ax_p.plot(r_c, p_clu["rho_n0_GS"], color=plotting.RUST, ls="-", lw=1.8, label=r"GS cluster ($a_B=1.5$)")
        ax_p.plot(r_c, p_clu["rho_n0_DE"], color=plotting.BLUE, ls="-.", lw=1.5, label=r"DE trimer ($a_B=1.5$)")
        ax_p.plot(r_c, p_clu["rho_n0_CS"], color=plotting.INK, ls="--", lw=1.25, label=r"CS GPE ($a_B=1.5$)")
        ax_p.plot(r_x, p_xover["rho_n0_GS"], color=TEAL, ls="-", lw=1.5, label=r"GS crossover ($a_B=2.7$)")
        ax_p.plot(r_x, p_xover["rho_n0_DE"], color=plotting.BLUE, ls=":", lw=1.35, label=r"DE crossover ($a_B=2.7$)")
        ax_p.axhline(1.0, color=plotting.GRAY, ls=":", lw=0.8)
        ax_p.set_xscale("log")
        ax_p.set_yscale("log")
        ax_p.set_xlim(4e-2, 1.5e2)
        ax_p.set_ylim(0.6, 5e6)
        ax_p.set_xlabel(r"Distance from impurity $r / L_g$")
        ax_p.set_ylabel(r"Bath density $\rho(r) / n_0$")
        ax_p.set_title(r"(b) Radial bath density profile at unitarity ($a_{IB}^{-1} = 0$)")
        ax_p.legend(loc="upper right", fontsize=8.0, handlelength=1.6)
        _save_webp(fig, "repro_2306_observables_and_profiles.webp")

        # ------------------------------------------------------------------
        # Standalone: Zero-density H_1 (+) H_2 tangent-vs-ED verification
        # ------------------------------------------------------------------
        t_arr = np.array([float(r["t"]) for r in tan_rows], dtype=np.float64)
        ed_1 = np.array([float(r["abs_ed_1"]) for r in tan_rows], dtype=np.float64)
        g_1 = np.array([float(r["abs_g_1"]) for r in tan_rows], dtype=np.float64)
        c_1 = np.array([float(r["abs_c_1"]) for r in tan_rows], dtype=np.float64)
        ed_2 = np.array([float(r["abs_ed_2"]) for r in tan_rows], dtype=np.float64)
        g_2 = np.array([float(r["abs_g_2"]) for r in tan_rows], dtype=np.float64)
        c_2 = np.array([float(r["abs_c_2"]) for r in tan_rows], dtype=np.float64)
        err_g1 = np.maximum(np.array([float(r["err_g_1"]) for r in tan_rows], dtype=np.float64), 1e-16)
        err_g2 = np.maximum(np.array([float(r["err_g_2"]) for r in tan_rows], dtype=np.float64), 1e-16)
        err_c2 = np.maximum(np.array([float(r["err_c_2"]) for r in tan_rows], dtype=np.float64), 1e-16)
        max_g_err = float(tan_rows[0]["max_gaussian_err"])
        exp_i = int(math.floor(math.log10(max(max_g_err, 1e-30))))
        mant = max_g_err / (10.0**exp_i)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
        ax1.plot(t_arr, ed_1, color=plotting.INK, ls="-", lw=1.45, label=r"ED $|s_1\rangle \in \mathcal{H}_1$")
        ax1.plot(t_arr[::6], g_1[::6], color=plotting.BLUE, ls="none", marker="o", ms=3.8, label=r"Gauss $T_0\mathcal{M}$ ($|s_1\rangle$)")
        ax1.plot(t_arr[::10], c_1[::10], color=plotting.GRAY, ls="none", marker="x", ms=4.2, label=r"Coherent ($|s_1\rangle$)")
        ax1.plot(t_arr, ed_2, color=plotting.RUST, ls="-", lw=1.55, label=r"ED $|s_2\rangle \in \mathcal{H}_2$ (pair)")
        ax1.plot(t_arr[::6], g_2[::6], color=TEAL, ls="none", marker="^", ms=4.2, label=r"Gauss $T_0\mathcal{M}$ ($|s_2\rangle$)")
        ax1.plot(t_arr, c_2, color=plotting.GRAY, ls="--", lw=1.4, label=r"Coherent ($|s_2\rangle$: $0$ wt)")
        ax1.set_ylim(-0.08, 1.48)
        ax1.set_yticks([0.0, 0.5, 1.0])
        ax1.set_xlim(t_arr[0], t_arr[-1])
        ax1.set_xlabel(r"Time $t$")
        ax1.set_ylabel(r"$|\langle s|e^{-it(H-E_0)}|s\rangle|$")
        ax1.set_title(r"(a) Zero-density survival amplitudes ($T_0\mathcal{M} = \mathcal{H}_1 \oplus \mathcal{H}_2$)")
        ax1.legend(loc="upper center", fontsize=7.2, ncol=2, columnspacing=0.9, handlelength=1.4)

        ax2.semilogy(t_arr, err_g1, color=plotting.BLUE, lw=1.35, label=r"Gaussian $|s_1\rangle$")
        ax2.semilogy(t_arr, err_g2, color=TEAL, lw=1.35, label=r"Gaussian $|s_2\rangle$")
        ax2.semilogy(t_arr, err_c2, color=plotting.RUST, ls="--", lw=1.45, label=r"Coherent $|s_2\rangle$ (missed)")
        ax2.axhline(1e-11, color=plotting.GRAY, ls=":", lw=0.85)
        ax2.set_ylim(1e-16, 4.0)
        ax2.set_yticks([1e-15, 1e-10, 1e-5, 1.0])
        ax2.set_xlim(t_arr[0], t_arr[-1])
        ax2.set_xlabel(r"Time $t$")
        ax2.set_ylabel(r"Complex amplitude error $|\Delta A(t)|$")
        ax2.set_title(rf"(b) Pointwise tangent-vs-ED error ($\max = {mant:.1f}\times 10^{{{exp_i}}}$)")
        ax2.legend(loc="center right", fontsize=8.0, handlelength=1.6)
        _save_webp(fig, "repro_2306_zero_density_tangent.webp")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 1-to-1 Bose polaron gallery figures.")
    parser.add_argument("--plot-only", action="store_true", help="Reuse cached fig5_density_sweep.csv if present.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("[1/4] Rendering arXiv:2108.03175 Table I & Figs. 2, 3, 4...")
    render_2108_efimov_and_clusters()
    print("[2/4] Rendering arXiv:2108.03175 Figs. 6, 7, 8, 9...")
    render_2108_polaron_maps_and_cuts()
    print("[3/4] Rendering arXiv:2306.09075 Figs. 9, 10, 11, 12 (Landau model)...")
    render_2306_landau_figures()
    print("[4/4] Rendering arXiv:2306.09075 Figs. 3, 5 + observables + zero-density tangent...")
    render_2306_full_and_extensions(plot_only=args.plot_only)
    print(f"Done: rendered all 16 Bose polaron WebP figures in {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    main()
