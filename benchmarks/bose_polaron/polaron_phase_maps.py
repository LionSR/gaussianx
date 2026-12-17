"""Reproduce 2108.03175 Figs. 6, 7, 8 & 9: Polaron phase maps, excitation cuts, and Li–Na mass scaling."""

import csv
import math
from pathlib import Path
import sys
import time

import jax
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.gridspec import GridSpec
import numpy as np

from gaussianx import plotting
from gaussianx.models import bose_polaron as bp

OUT = Path(__file__).resolve().parent


def sweep_density_map(
    M_over_m: float,
    a_B: float,
    r_n_grid: np.ndarray,
    a_grid: np.ndarray,
    grid: bp.SphericalMomentumGrid,
    *,
    l_max: int,
    max_iter: int = 350,
    refine_steps: int = 5,
) -> dict[str, np.ndarray]:
    """Sweep `(r_n = n_0^{-1/3} Lambda, a Lambda)` map with warm-started continuation and bisection for `a*`."""
    n_a, n_r = a_grid.size, r_n_grid.size
    Z_map = np.zeros((n_a, n_r), dtype=np.float64)
    Z_mf_map = np.zeros((n_a, n_r), dtype=np.float64)
    dE_map = np.full((n_a, n_r), np.nan, dtype=np.float64)
    N_ex_map = np.full((n_a, n_r), np.nan, dtype=np.float64)
    N_mf_map = np.full((n_a, n_r), np.nan, dtype=np.float64)
    E_p_map = np.full((n_a, n_r), np.nan, dtype=np.float64)
    E_mf_map = np.full((n_a, n_r), np.nan, dtype=np.float64)
    stable_map = np.zeros((n_a, n_r), dtype=bool)
    a_star = np.full(n_r, np.nan, dtype=np.float64)

    # Ensure a_grid runs from weak coupling (closest to 0) toward strong coupling (most negative):
    assert a_grid[0] > a_grid[-1], "a_grid must decrease from near 0 to negative values."
    da = float(a_grid[0] - a_grid[1])

    for j, r_n in enumerate(r_n_grid):
        n0 = float(r_n) ** (-3)
        prev_state = None
        last_ok_a = float("nan")
        last_ok_state = None
        collapsed = False

        for i, a_val in enumerate(a_grid):
            # Mean-field benchmark is always defined for a < 0:
            if not collapsed:
                res = bp.solve_bose_polaron(
                    M_over_m,
                    float(a_val),
                    n0,
                    a_B,
                    grid,
                    l_max=l_max,
                    max_iter=max_iter,
                    tol=1e-7,
                    init=prev_state,
                )
                Z_mf_map[i, j] = res["Z_MF"]
                N_mf_map[i, j] = res["N_MF"]
                E_mf_map[i, j] = res["E_MF"]
                if res["stable"]:
                    stable_map[i, j] = True
                    Z_map[i, j] = res["Z"]
                    dE_map[i, j] = res["rel_dE"]
                    N_ex_map[i, j] = res["N_ex"]
                    E_p_map[i, j] = res["E_p"]
                    prev_state = res["state"]
                    last_ok_a = float(a_val)
                    last_ok_state = res["state"]
                else:
                    collapsed = True
            else:
                # Compute cheap MF quantities in the collapsed region for Z_MF contour lines:
                model_mf = bp.SphericalBosePolaron.create(M_over_m, float(a_val), n0, a_B, grid, l_max=1)
                mf = model_mf.mean_field_benchmark()
                Z_mf_map[i, j] = float(mf["Z_MF"])
                N_mf_map[i, j] = float(mf["N_MF"])
                E_mf_map[i, j] = float(mf["E_MF"])

        # Refine a*(r_n) by bisection between last_ok_a and last_ok_a - da:
        if np.isfinite(last_ok_a):
            hi = last_ok_a
            lo = max(float(a_grid[-1]) - da, last_ok_a - da)
            st_hi = last_ok_state
            for _ in range(refine_steps):
                mid = 0.5 * (lo + hi)
                res_m = bp.solve_bose_polaron(
                    M_over_m, mid, n0, a_B, grid, l_max=l_max, max_iter=max_iter, tol=1e-7, init=st_hi
                )
                if res_m["stable"]:
                    hi = mid
                    st_hi = res_m["state"]
                else:
                    lo = mid
            a_star[j] = hi
        else:
            a_star[j] = float(a_grid[0])

    return {
        "Z": Z_map,
        "Z_MF": Z_mf_map,
        "rel_dE": dE_map,
        "N_ex": N_ex_map,
        "N_MF": N_mf_map,
        "E_p": E_p_map,
        "E_MF": E_mf_map,
        "stable": stable_map,
        "a_star": a_star,
    }


def main() -> None:
    t0 = time.perf_counter()
    with jax.enable_x64():
        grid_pol = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0,
            breakpoints=(0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0),
            n_per_segment=4,
        )
        M_lics = 6.0 / 133.0
        M_lina = 6.0 / 23.0

        # ------------------------------------------------------------------
        # 1. Fig. 2 (2108 Figs. 6 & 8): Li-Cs phase maps for a_B = 0.01 and 0.1
        # ------------------------------------------------------------------
        r_n_lics = np.geomspace(2.0, 400.0, 22)
        a_lics = np.linspace(-0.08, -6.0, 38)
        t1 = time.perf_counter()
        map_001 = sweep_density_map(M_lics, 0.01, r_n_lics, a_lics, grid_pol, l_max=9, max_iter=350, refine_steps=5)
        print(f"=== Li-Cs a_B=0.01 map done in {time.perf_counter() - t1:.2f} s ===")
        print(f"  a*(r_n=2) = {map_001['a_star'][0]:.3f}, a*(r_n=400) = {map_001['a_star'][-1]:.3f}")

        t2 = time.perf_counter()
        map_010 = sweep_density_map(M_lics, 0.1, r_n_lics, a_lics, grid_pol, l_max=9, max_iter=350, refine_steps=5)
        print(f"=== Li-Cs a_B=0.10 map done in {time.perf_counter() - t2:.2f} s ===")
        print(f"  a*(r_n=2) = {map_010['a_star'][0]:.3f}, a*(r_n=400) = {map_010['a_star'][-1]:.3f}")

        # Save Fig. 2 CSV
        with open(OUT / "fig2_polaron_phase_map.csv", "w", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "a_B_Lambda",
                    "r_n_Lambda",
                    "a_Lambda",
                    "stable",
                    "a_star_Lambda",
                    "Z",
                    "Z_MF",
                    "E_p",
                    "E_MF",
                    "rel_dE",
                    "N_ex",
                    "N_MF",
                ],
            )
            writer.writeheader()
            for a_B_val, mp in [(0.01, map_001), (0.1, map_010)]:
                for j, r_n in enumerate(r_n_lics):
                    for i, a_val in enumerate(a_lics):
                        writer.writerow(
                            {
                                "a_B_Lambda": a_B_val,
                                "r_n_Lambda": float(r_n),
                                "a_Lambda": float(a_val),
                                "stable": bool(mp["stable"][i, j]),
                                "a_star_Lambda": float(mp["a_star"][j]),
                                "Z": float(mp["Z"][i, j]),
                                "Z_MF": float(mp["Z_MF"][i, j]),
                                "E_p": float(mp["E_p"][i, j]),
                                "E_MF": float(mp["E_MF"][i, j]),
                                "rel_dE": float(mp["rel_dE"][i, j]),
                                "N_ex": float(mp["N_ex"][i, j]),
                                "N_MF": float(mp["N_MF"][i, j]),
                            }
                        )

        # ------------------------------------------------------------------
        # 2. Fig. 3 left (2108 Fig. 7): High-resolution <N_ex> cuts vs a*Lambda
        # ------------------------------------------------------------------
        t3 = time.perf_counter()
        cut_densities = [5.0, 10.0, 20.0, 50.0, 100.0]
        a_cut_grid = np.linspace(-0.08, -5.85, 80)
        cuts_data: dict[tuple[float, float], dict] = {}
        fig3_rows = []
        for a_B_val in [0.01, 0.1]:
            for r_n in cut_densities:
                n0 = r_n ** (-3)
                prev_st = None
                a_ok, n_gs, n_mf_all = [], [], []
                z_gs, de_gs = [], []
                collapsed = False
                last_ok_a = float("nan")
                last_ok_st = None
                for a_val in a_cut_grid:
                    if not collapsed:
                        res = bp.solve_bose_polaron(
                            M_lics, float(a_val), n0, a_B_val, grid_pol, l_max=9, max_iter=450, tol=1e-7, init=prev_st
                        )
                        n_mf_all.append(res["N_MF"])
                        if res["stable"]:
                            prev_st = res["state"]
                            last_ok_a = float(a_val)
                            last_ok_st = res["state"]
                            a_ok.append(float(a_val))
                            n_gs.append(res["N_ex"])
                            z_gs.append(res["Z"])
                            de_gs.append(res["rel_dE"])
                        else:
                            collapsed = True
                    else:
                        mf = bp.SphericalBosePolaron.create(M_lics, float(a_val), n0, a_B_val, grid_pol, l_max=1).mean_field_benchmark()
                        n_mf_all.append(float(mf["N_MF"]))

                # Refine right up to a* with fine step for crisp cross placement:
                if np.isfinite(last_ok_a):
                    da_c = float(a_cut_grid[0] - a_cut_grid[1])
                    hi, lo = last_ok_a, last_ok_a - da_c
                    st_hi = last_ok_st
                    res_hi = None
                    for _ in range(5):
                        mid = 0.5 * (lo + hi)
                        rm = bp.solve_bose_polaron(
                            M_lics, mid, n0, a_B_val, grid_pol, l_max=9, max_iter=500, tol=1e-7, init=st_hi
                        )
                        if rm["stable"]:
                            hi = mid
                            st_hi = rm["state"]
                            res_hi = rm
                        else:
                            lo = mid
                    if res_hi is not None and hi < a_ok[-1]:
                        a_ok.append(hi)
                        n_gs.append(res_hi["N_ex"])
                        z_gs.append(res_hi["Z"])
                        de_gs.append(res_hi["rel_dE"])

                cuts_data[(a_B_val, r_n)] = {
                    "a_gs": np.array(a_ok),
                    "N_gs": np.array(n_gs),
                    "a_all": a_cut_grid,
                    "N_mf": np.array(n_mf_all),
                    "a_star": a_ok[-1] if a_ok else float("nan"),
                    "N_star": n_gs[-1] if n_gs else float("nan"),
                }
                print(
                    f"  Fig. 7 cut a_B={a_B_val:4.2f}, r_n={r_n:5.1f}: a* = {a_ok[-1]:.3f}, "
                    f"N_GS(a*) = {n_gs[-1]:6.2f}, N_MF(a*) = {np.interp(-a_ok[-1], -a_cut_grid, n_mf_all):5.2f}"
                )
                for av, ng, zv, dev in zip(a_ok, n_gs, z_gs, de_gs):
                    fig3_rows.append(
                        {
                            "section": "fig7_lics_cut",
                            "species": "Li-Cs",
                            "a_B_Lambda": a_B_val,
                            "r_n_Lambda": r_n,
                            "a_Lambda": av,
                            "a_star_Lambda": a_ok[-1],
                            "N_ex_GS": ng,
                            "N_ex_MF": float(np.interp(-av, -a_cut_grid, n_mf_all)),
                            "Z": zv,
                            "rel_dE": dev,
                        }
                    )
        print(f"=== Fig. 7 excitation cuts done in {time.perf_counter() - t3:.2f} s ===")

        # Load vacuum critical curve N_c(a) from fig1_clusters.csv if present:
        nc_a, nc_N = [], []
        f1_csv = OUT / "fig1_clusters.csv"
        if f1_csv.exists():
            with open(f1_csv) as fh:
                for row in csv.DictReader(fh):
                    if row["panel"] == "a_c_curve":
                        nc_a.append(float(row["a_Lambda"]))
                        nc_N.append(float(row["N"]))
        nc_a_arr = np.array(nc_a)
        nc_N_arr = np.array(nc_N)

        # ------------------------------------------------------------------
        # 3. Fig. 3 right (2108 Fig. 9): Li-Na (M/m = 6/23, a_B = 0.1) phase map
        # ------------------------------------------------------------------
        t4 = time.perf_counter()
        r_n_lina = np.geomspace(5.0, 1000.0, 20)
        a_lina = np.linspace(-0.4, -20.0, 36)
        map_lina = sweep_density_map(M_lina, 0.1, r_n_lina, a_lina, grid_pol, l_max=6, max_iter=350, refine_steps=5)
        print(f"=== Li-Na a_B=0.1 map done in {time.perf_counter() - t4:.2f} s ===")
        print(f"  Li-Na a*(r_n=5) = {map_lina['a_star'][0]:.3f}, a*(r_n=1000) = {map_lina['a_star'][-1]:.3f} (a_- = -18.95)")

        for j, r_n in enumerate(r_n_lina):
            for i, a_val in enumerate(a_lina):
                fig3_rows.append(
                    {
                        "section": "fig9_lina_map",
                        "species": "Li-Na",
                        "a_B_Lambda": 0.1,
                        "r_n_Lambda": float(r_n),
                        "a_Lambda": float(a_val),
                        "a_star_Lambda": float(map_lina["a_star"][j]),
                        "N_ex_GS": float(map_lina["N_ex"][i, j]),
                        "N_ex_MF": float(map_lina["N_MF"][i, j]),
                        "Z": float(map_lina["Z"][i, j]),
                        "rel_dE": float(map_lina["rel_dE"][i, j]),
                    }
                )

        with open(OUT / "fig3_polaron_cuts.csv", "w", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "section",
                    "species",
                    "a_B_Lambda",
                    "r_n_Lambda",
                    "a_Lambda",
                    "a_star_Lambda",
                    "N_ex_GS",
                    "N_ex_MF",
                    "Z",
                    "rel_dE",
                ],
            )
            writer.writeheader()
            writer.writerows(fig3_rows)

    render_standalone_figs(r_n_lics, a_lics, map_001, map_010, cut_densities, cuts_data, nc_a_arr, nc_N_arr, r_n_lina, a_lina, map_lina)
    print(f"Saved fig_2108_{{6,7,8,9}}_*.pdf + CSVs in {time.perf_counter() - t0:.2f} s total.")


def _box_spines(ax) -> None:
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#202C35")
        ax.spines[sp].set_linewidth(0.75)


def _fill_below_a_star_for_gouraud(arr: np.ndarray, stable: np.ndarray) -> np.ndarray:
    """Extend last stable value downward per density column so Gouraud shading has zero white seams along a*."""
    out = arr.copy()
    for j in range(out.shape[1]):
        ok = np.where(stable[:, j] & np.isfinite(out[:, j]))[0]
        if ok.size > 0:
            last_i = int(ok[-1])
            out[last_i + 1 :, j] = out[last_i, j]
        else:
            out[:, j] = 0.0
    return out


def render_standalone_figs(
    r_n_lics,
    a_lics,
    map_001,
    map_010,
    cut_densities,
    cuts_data,
    nc_a_arr,
    nc_N_arr,
    r_n_lina,
    a_lina,
    map_lina,
) -> None:
    """Render strict 1-to-1 standalone PDFs for arXiv:2108.03175 Figs. 6, 7, 8, and 9."""
    yellow_zero = plt.cm.viridis_r(0.0)

    def _pad_a0(a_arr, arr, fill_val):
        """Prepend exact non-interacting boundary a=0 row so pcolormesh fills cleanly to y=0."""
        return np.concatenate([[0.0], a_arr]), np.vstack([np.full((1, arr.shape[1]), fill_val), arr])

    a_lics_0 = np.concatenate([[0.0], a_lics])
    RR, AA = np.meshgrid(r_n_lics, a_lics_0)

    with plotting.style():
        # ------------------------------------------------------------------
        # 2108.03175 Fig. 6: Li-Cs quasiparticle weight Z (1x2)
        # ------------------------------------------------------------------
        fig6 = plt.figure(figsize=(7.5, 3.85), constrained_layout=False)
        gs6 = GridSpec(1, 3, figure=fig6, width_ratios=[1.0, 1.0, 0.06], wspace=0.10, left=0.10, right=0.91, top=0.95, bottom=0.16)
        ax6a = fig6.add_subplot(gs6[0, 0])
        ax6b = fig6.add_subplot(gs6[0, 1], sharey=ax6a)
        cax6 = fig6.add_subplot(gs6[0, 2])
        specs_z = [
            (ax6a, map_001, "a)\n" + r"$a_B\Lambda = 0.01$", [0.1, 0.8], False),
            (ax6b, map_010, "b)\n" + r"$a_B\Lambda = 0.1$", [0.2, 0.9], True),
        ]
        for ax, mp, lbl, mf_lvls, show_ref in specs_z:
            _box_spines(ax)
            _, Z_smooth = _pad_a0(a_lics, _fill_below_a_star_for_gouraud(mp["Z"], mp["stable"]), 1.0)
            _, Z_mf_0 = _pad_a0(a_lics, mp["Z_MF"], 1.0)
            pcm = ax.pcolormesh(RR, AA, Z_smooth, shading="gouraud", cmap="viridis_r", vmin=0.0, vmax=1.0, rasterized=True)
            ax.fill_between(r_n_lics, -6.0, mp["a_star"], facecolor=yellow_zero, edgecolor="none", zorder=3)
            ax.plot(r_n_lics, mp["a_star"], color="black", lw=2.3, zorder=5)
            if show_ref:
                ax.plot(r_n_lics, map_001["a_star"], color="black", ls=":", lw=1.3, zorder=5)
            c_lo = ax.contour(RR, AA, Z_mf_0, levels=[mf_lvls[0]], colors="black", linestyles="--", linewidths=1.3, zorder=4)
            c_hi = ax.contour(RR, AA, Z_mf_0, levels=[mf_lvls[1]], colors="white", linestyles="--", linewidths=1.3, zorder=4)
            ax.clabel(c_lo, fmt={mf_lvls[0]: f".{int(round(mf_lvls[0]*10))}"}, fontsize=9.0, inline=True)
            ax.clabel(c_hi, fmt={mf_lvls[1]: f".{int(round(mf_lvls[1]*10))}"}, fontsize=9.0, inline=True)
            ax.text(13.0 if not show_ref else 8.5, -3.25 if not show_ref else -3.45, r"$Z_{\mathrm{MF}}$", color="black", fontsize=9.5, zorder=5)
            ax.text(0.55, 0.94, lbl, transform=ax.transAxes, ha="left", va="top", color="white", fontsize=9.8, zorder=6)
            ax.set_xscale("log")
            ax.set_xlim(2.0, 400.0)
            ax.set_ylim(-6.0, 0.0)
            ax.set_xlabel(r"$n_0^{-1/3}\Lambda$", fontsize=10)
        ax6a.set_ylabel(r"$a\Lambda$", fontsize=10)
        plt.setp(ax6b.get_yticklabels(), visible=False)
        cbar6 = fig6.colorbar(pcm, cax=cax6)
        cbar6.set_ticks([0.0, 0.5, 1.0])
        cbar6.ax.set_xlabel(r"$Z$", fontsize=10, labelpad=6)
        plotting.savepdf(fig6, OUT / "fig_2108_6_lics_z.pdf")
        plt.close(fig6)

        # ------------------------------------------------------------------
        # 2108.03175 Fig. 7: Cloud excitations <N_ex> cuts (2x1)
        # ------------------------------------------------------------------
        fig7, (ax7a, ax7b) = plt.subplots(2, 1, figsize=(5.5, 6.2), sharex=True, gridspec_kw={"hspace": 0.11})
        cut_colors = ["#38A169", "#2C9AB7", "#2B6CB0", "#6B46C1", "#D53F8C"]
        for ax, a_B_val, panel_lbl in [(ax7a, 0.01, "a)"), (ax7b, 0.1, "b)")]:
            _box_spines(ax)
            for col, r_n in zip(cut_colors, cut_densities):
                d = cuts_data[(a_B_val, r_n)]
                ax.plot(d["a_all"], d["N_mf"], color=col, ls=":", lw=1.15, alpha=0.95)
                ax.plot(d["a_gs"], d["N_gs"], color=col, ls="--", lw=1.55, label=rf"${int(r_n)}$")
                ax.scatter([d["a_star"]], [d["N_star"]], color=col, marker="x", s=44, linewidths=1.6, zorder=5)
            if nc_a_arr.size > 0:
                ax.plot(nc_a_arr, nc_N_arr, color="black", lw=2.3, label=r"$\infty$")
            ax.set_yscale("log")
            ax.set_xlim(0.0, -6.0)
            ax.set_ylim(1e-2, 220.0)
            ax.set_ylabel(r"$\langle N_{\mathrm{ex}} \rangle$", fontsize=10)
            ax.text(0.50, 0.06, f"{panel_lbl}\n" + rf"$a_B\Lambda = {a_B_val:g}$", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.8)
        ax7b.set_xlabel(r"$a\Lambda$", fontsize=10)
        ax7b.legend(
            title=r"$n_0^{-1/3}\Lambda =$",
            title_fontsize=9.0,
            loc="upper right",
            ncol=3,
            fontsize=8.5,
            columnspacing=0.9,
            frameon=True,
            facecolor="white",
            edgecolor="#CBD2D9",
        )
        ax7a.text(
            0.97,
            0.06,
            "dashed: GS   dotted: CS\n" + r"$\times$: breakdown $a^*$",
            transform=ax7a.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            color=plotting.GRAY,
        )
        plotting.savepdf(fig7, OUT / "fig_2108_7_colmech.pdf")
        plt.close(fig7)

        # ------------------------------------------------------------------
        # 2108.03175 Fig. 8: Li-Cs fractional energy difference (1x2, cubic scale)
        # ------------------------------------------------------------------
        fig8 = plt.figure(figsize=(7.5, 3.85), constrained_layout=False)
        gs8 = GridSpec(1, 3, figure=fig8, width_ratios=[1.0, 1.0, 0.06], wspace=0.10, left=0.10, right=0.89, top=0.95, bottom=0.16)
        ax8a = fig8.add_subplot(gs8[0, 0])
        ax8b = fig8.add_subplot(gs8[0, 1], sharey=ax8a)
        cax8 = fig8.add_subplot(gs8[0, 2])
        norm_e = PowerNorm(gamma=1.0 / 3.0, vmin=0.0, vmax=0.085)
        specs_e = [
            (ax8a, map_001, "a)\n" + r"$a_B\Lambda = 0.01$", False),
            (ax8b, map_010, "b)\n" + r"$a_B\Lambda = 0.1$", True),
        ]
        for ax, mp, lbl, show_ref in specs_e:
            _box_spines(ax)
            _, dE_smooth = _pad_a0(a_lics, np.clip(_fill_below_a_star_for_gouraud(mp["rel_dE"], mp["stable"]), 0.0, 0.085), 0.0)
            pcm_e = ax.pcolormesh(RR, AA, dE_smooth, shading="gouraud", cmap="PuBu", norm=norm_e, rasterized=True)
            ax.fill_between(r_n_lics, -6.0, mp["a_star"], facecolor="white", hatch="/", edgecolor="#7B8794", lw=0.0, zorder=3)
            ax.plot(r_n_lics, mp["a_star"], color="black", lw=2.3, zorder=5)
            if show_ref:
                ax.plot(r_n_lics, map_001["a_star"], color="black", ls=":", lw=1.3, zorder=5)
            ax.text(0.55, 0.94, lbl, transform=ax.transAxes, ha="left", va="top", color="black", fontsize=9.8, zorder=6)
            ax.set_xscale("log")
            ax.set_xlim(2.0, 400.0)
            ax.set_ylim(-6.0, 0.0)
            ax.set_xlabel(r"$n_0^{-1/3}\Lambda$", fontsize=10)
        ax8a.set_ylabel(r"$a\Lambda$", fontsize=10)
        plt.setp(ax8b.get_yticklabels(), visible=False)
        cbar8 = fig8.colorbar(pcm_e, cax=cax8)
        cbar8.set_ticks([0.0, 0.001, 0.01, 0.05])
        cbar8.set_ticklabels(["0", "0.1%", "1%", "5%"])
        cbar8.ax.set_xlabel(r"$\Delta E/E_{\mathrm{MF}}$", fontsize=9.2, labelpad=6)
        plotting.savepdf(fig8, OUT / "fig_2108_8_lics_e.pdf")
        plt.close(fig8)

        # ------------------------------------------------------------------
        # 2108.03175 Fig. 9: Li-Na (M/m = 6/23, a_B*Lambda = 0.1) Z and dE/E_MF (1x2)
        # ------------------------------------------------------------------
        a_lina_0 = np.concatenate([[0.0], a_lina])
        RR_na, AA_na = np.meshgrid(r_n_lina, a_lina_0)
        fig9 = plt.figure(figsize=(7.9, 3.85), constrained_layout=False)
        gs9 = GridSpec(
            1, 4, figure=fig9,
            width_ratios=[1.0, 0.06, 1.0, 0.06],
            wspace=0.22,
            left=0.10, right=0.90, top=0.95, bottom=0.16,
        )
        ax9a = fig9.add_subplot(gs9[0, 0])
        cax9a = fig9.add_subplot(gs9[0, 1])
        ax9b = fig9.add_subplot(gs9[0, 2], sharey=ax9a)
        cax9b = fig9.add_subplot(gs9[0, 3])
        _box_spines(ax9a)
        _box_spines(ax9b)

        _, Z_na_smooth = _pad_a0(a_lina, _fill_below_a_star_for_gouraud(map_lina["Z"], map_lina["stable"]), 1.0)
        pcm_nz = ax9a.pcolormesh(RR_na, AA_na, Z_na_smooth, shading="gouraud", cmap="viridis_r", vmin=0.0, vmax=1.0, rasterized=True)
        ax9a.fill_between(r_n_lina, -20.0, map_lina["a_star"], facecolor=yellow_zero, edgecolor="none", zorder=3)
        ax9a.plot(r_n_lina, map_lina["a_star"], color="black", lw=2.3, zorder=5)
        ax9a.text(0.62, 0.92, "a)", transform=ax9a.transAxes, ha="left", va="top", color="white", fontsize=10.5, zorder=6)
        ax9a.set_xscale("log")
        ax9a.set_xlim(5.0, 1000.0)
        ax9a.set_ylim(-20.0, 0.0)
        ax9a.set_xlabel(r"$n_0^{-1/3}\Lambda$", fontsize=10)
        ax9a.set_ylabel(r"$a\Lambda$", fontsize=10)
        cb9a = fig9.colorbar(pcm_nz, cax=cax9a)
        cb9a.set_ticks([0.0, 0.5, 1.0])
        cb9a.ax.set_xlabel(r"$Z$", fontsize=10, labelpad=6)

        norm_na = PowerNorm(gamma=1.0 / 3.0, vmin=0.0, vmax=0.20)
        _, dE_na_smooth = _pad_a0(a_lina, np.clip(_fill_below_a_star_for_gouraud(map_lina["rel_dE"], map_lina["stable"]), 0.0, 0.20), 0.0)
        pcm_ne = ax9b.pcolormesh(RR_na, AA_na, dE_na_smooth, shading="gouraud", cmap="PuBu", norm=norm_na, rasterized=True)
        ax9b.fill_between(r_n_lina, -20.0, map_lina["a_star"], facecolor="white", hatch="/", edgecolor="#7B8794", lw=0.0, zorder=3)
        ax9b.plot(r_n_lina, map_lina["a_star"], color="black", lw=2.3, zorder=5)
        ax9b.text(0.62, 0.92, "b)", transform=ax9b.transAxes, ha="left", va="top", color="black", fontsize=10.5, zorder=6)
        ax9b.set_xscale("log")
        ax9b.set_xlim(5.0, 1000.0)
        ax9b.set_ylim(-20.0, 0.0)
        ax9b.set_xlabel(r"$n_0^{-1/3}\Lambda$", fontsize=10)
        plt.setp(ax9b.get_yticklabels(), visible=False)
        cb9b = fig9.colorbar(pcm_ne, cax=cax9b)
        cb9b.set_ticks([0.0, 0.001, 0.01, 0.10])
        cb9b.set_ticklabels(["0", "0.1%", "1%", "10%"])
        cb9b.ax.set_xlabel(r"$\Delta E/E_{\mathrm{MF}}$", fontsize=9.2, labelpad=6)

        plotting.savepdf(fig9, OUT / "fig_2108_9_lina.pdf")
        plt.close(fig9)


def plot_from_csv() -> None:
    """Re-render standalone 2108.03175 Figs. 6, 7, 8, and 9 directly from saved CSVs."""
    # Reconstruct Fig. 2 maps:
    r_set, a_set = set(), set()
    rows2 = []
    with open(OUT / "fig2_polaron_phase_map.csv") as fh:
        for row in csv.DictReader(fh):
            rows2.append(row)
            r_set.add(float(row["r_n_Lambda"]))
            a_set.add(float(row["a_Lambda"]))
    r_n_lics = np.array(sorted(r_set))
    a_lics = np.array(sorted(a_set, reverse=True))
    r_idx = {v: i for i, v in enumerate(r_n_lics)}
    a_idx = {v: i for i, v in enumerate(a_lics)}

    def blank_map(na, nr):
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

    # Reconstruct Fig. 3 cuts & Li-Na map:
    cut_densities = [5.0, 10.0, 20.0, 50.0, 100.0]
    cuts_raw: dict[tuple[float, float], list[tuple[float, float]]] = {}
    na_rows = []
    r_na_set, a_na_set = set(), set()
    with open(OUT / "fig3_polaron_cuts.csv") as fh:
        for row in csv.DictReader(fh):
            if row["section"] == "fig7_lics_cut":
                key = (float(row["a_B_Lambda"]), float(row["r_n_Lambda"]))
                cuts_raw.setdefault(key, []).append((float(row["a_Lambda"]), float(row["N_ex_GS"])))
            elif row["section"] == "fig9_lina_map":
                na_rows.append(row)
                r_na_set.add(float(row["r_n_Lambda"]))
                a_na_set.add(float(row["a_Lambda"]))

    with jax.enable_x64():
        grid_pol = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0, breakpoints=(0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=4
        )
        a_cut_grid = np.linspace(-0.08, -5.85, 80)
        cuts_data = {}
        for a_B_val in [0.01, 0.1]:
            for r_n in cut_densities:
                pts = cuts_raw[(a_B_val, r_n)]
                n_mf = np.array(
                    [
                        float(bp.SphericalBosePolaron.create(6.0 / 133.0, float(av), r_n ** (-3), a_B_val, grid_pol, l_max=1).mean_field_benchmark()["N_MF"])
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
    with open(OUT / "fig1_clusters.csv") as fh:
        for row in csv.DictReader(fh):
            if row["panel"] == "a_c_curve":
                nc_a.append(float(row["a_Lambda"]))
                nc_N.append(float(row["N"]))
    render_standalone_figs(r_n_lics, a_lics, map_001, map_010, cut_densities, cuts_data, np.array(nc_a), np.array(nc_N), r_n_lina, a_lina, map_lina)
    print("Re-rendered fig_2108_{6,7,8,9}_*.pdf from CSV.")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot_from_csv()
    else:
        main()
