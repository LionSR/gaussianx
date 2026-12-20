"""Reproduce arXiv:2306.09075 Figs. 9–12: Beyond-Bogoliubov analytical Landau phase diagram.

Saves cached NetCDF (`fig_2306_9_12_landau.nc`) and CSV (`fig4_beyond_bogoliubov.csv`),
and renders strict 1-to-1 standalone PDFs matching the published subplot layouts:
  - fig_2306_9_landau_noU.pdf
  - fig_2306_10_landau_U.pdf
  - fig_2306_11_phasediag.pdf
  - fig_2306_12_massdiag.pdf

Pass `--plot-only` to re-render all four PDFs instantly from the cached file.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LogNorm
from matplotlib.gridspec import GridSpec
import numpy as np

from gaussianx import plotting
from gaussianx.experiment import read_arrays, write_arrays
from gaussianx.models import bose_polaron as bp

OUT = Path(__file__).resolve().parent
CACHE = OUT / "fig_2306_9_12_landau.nc"
# Dimension names of the cached arrays; "x_10" indexes the points of each panel's own grid
# `xs_10`. Arrays left out are scalars.
DIMS = {
    "x_9": ("x_9",),
    "a_list_9": ("a_list_9",),
    "E_coh_9": ("a_list_9", "x_9"),
    "E_g_9": ("a_list_9", "x_9"),
    "a_list_10": ("a_list_10",),
    "ab_vals_10": ("ab_vals_10",),
    "xmax_10": ("ab_vals_10",),
    "xs_10": ("ab_vals_10", "x_10"),
    "E_10": ("ab_vals_10", "a_list_10", "x_10"),
    "ab_grid_11": ("ab_grid_11",),
    "inva_grid_11": ("inva_grid_11",),
    "E_map_11": ("inva_grid_11", "ab_grid_11"),
    "inv_a_1st": ("ab_grid_11",),
    "inv_a_inst": ("ab_grid_11",),
    "inv_a_minus_11": ("ab_grid_11",),
    "mass_grid": ("mass_grid",),
    "ab_grid_12": ("ab_grid_12",),
    "inva_c_map": ("mass_grid", "ab_grid_12"),
    "ab_crit_boundary": ("mass_grid",),
}


def compute_all() -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    rows = []

    with jax.enable_x64():
        M_over_m_lics = 6.0 / 133.0

        # ------------------------------------------------------------------
        # 1. Fig. 9: U = 0 Landau energy landscape (Li-Cs, n0 * sigma_g^{3/2} = 1.25e-5)
        # ------------------------------------------------------------------
        n0_9 = 1.25e-5
        mod0 = bp.LandauBosePolaron.create(M_over_m_lics, aB_over_LU=0.0, L_U=2.0, sigma_g=1.0)
        scale_9 = float(mod0.mu_r) * (n0_9 ** (-2.0 / 3.0))
        x_9 = np.linspace(0.0, 1.0, 401)
        a_list_9 = np.array([-6.0, -7.0, -8.0, -9.0, -10.0], dtype=np.float64)
        E_coh_9 = np.zeros((a_list_9.size, x_9.size), dtype=np.float64)
        E_g_9 = np.zeros((a_list_9.size, x_9.size), dtype=np.float64)
        for idx, aeff in enumerate(a_list_9):
            E_coh_9[idx] = np.asarray(mod0.energy_coherent(jnp.asarray(x_9), float(aeff), n0_9)) * scale_9
            E_g_9[idx] = np.asarray(mod0.energy_zero_repulsion(jnp.asarray(x_9), float(aeff), n0_9)) * scale_9
            for xi, ec, eg in zip(x_9[::10], E_coh_9[idx, ::10], E_g_9[idx, ::10]):
                rows.append(
                    {
                        "panel": "fig9_U0_landscape",
                        "M_over_m": M_over_m_lics,
                        "aB_over_LU": 0.0,
                        "a_eff": float(aeff),
                        "inv_a_eff": 1.0 / float(aeff),
                        "phi_norm": float(xi),
                        "E_scaled": float(eg),
                        "E_aux": float(ec),
                        "aux_flag": "",
                    }
                )

        # ------------------------------------------------------------------
        # 2. Fig. 10: Finite-U Landau landscapes (LU = 4.5, aB/LU = 0.7, 0.9, 1.1)
        # ------------------------------------------------------------------
        n0_10 = 1.25e-5
        LU_10 = 4.5
        a_list_10 = np.linspace(-17.0, -8.0, 19)  # 0.5 spacing matching published colorbar [-17, -8]
        ab_vals_10 = np.array([0.7, 0.9, 1.1], dtype=np.float64)
        xmax_10 = np.array([3.5, 2.5, 1.5], dtype=np.float64)
        xs_10 = np.zeros((3, 451), dtype=np.float64)
        E_10 = np.full((3, a_list_10.size, 451), np.nan, dtype=np.float64)
        for p_idx, (ab_val, xm) in enumerate(zip(ab_vals_10, xmax_10)):
            mod = bp.LandauBosePolaron.create(M_over_m_lics, aB_over_LU=float(ab_val), L_U=LU_10, sigma_g=1.0)
            a_m = float(mod.a_eff_minus)
            xs = np.linspace(0.0, float(xm), 451)
            xs_10[p_idx] = xs
            n_plotted = 0
            for k_idx, aeff in enumerate(a_list_10):
                # Outside the model (a_eff <= a_eff,-(U)): left as NaN and not drawn.
                # This omits 6 of 19 curves at a_B/L_U = 0.7 and 2 of 19 at 0.9.
                if np.isfinite(a_m) and a_m < 0.0 and aeff <= a_m + 0.05:
                    continue
                E_10[p_idx, k_idx] = np.asarray(mod.energy(jnp.asarray(xs), float(aeff), n0_10)) * scale_9
                n_plotted += 1
            print(f"  Fig. 10 a_B/L_U={ab_val}: a_eff,-(U) = {a_m:.3f}, plotted {n_plotted} curves")

        # ------------------------------------------------------------------
        # 3. Fig. 11: (a_B/L_U, sqrt(sigma_g)/a_eff) phase diagram (n0 = 2.5e-5, LU = 2.0)
        # ------------------------------------------------------------------
        n0_11 = 2.5e-5
        LU_11 = 2.0
        ab_grid_11 = np.linspace(0.02, 1.50, 110)
        inva_grid_11 = np.linspace(-0.22, -0.05, 130)
        E_map_11 = np.full((inva_grid_11.size, ab_grid_11.size), np.nan, dtype=np.float64)
        inv_a_1st = np.full(ab_grid_11.size, np.nan, dtype=np.float64)
        inv_a_inst = np.full(ab_grid_11.size, np.nan, dtype=np.float64)
        inv_a_minus_11 = np.full(ab_grid_11.size, np.nan, dtype=np.float64)

        for j, ab_val in enumerate(ab_grid_11):
            mod = bp.LandauBosePolaron.create(M_over_m_lics, aB_over_LU=float(ab_val), L_U=LU_11, sigma_g=1.0)
            b = mod.phase_boundaries(n0_11, inv_a_min=-0.22, inv_a_max=-0.05, n_scan=100)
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
                E_map_11[i, j] = abs(E_show) * M_val  # units of M^{-1} sigma_g^{-1}

            rows.append(
                {
                    "panel": "fig11_boundaries",
                    "M_over_m": M_over_m_lics,
                    "aB_over_LU": float(ab_val),
                    "a_eff": float(1.0 / b["inv_a_instability"]) if b["has_first_order"] else float("nan"),
                    "inv_a_eff": float(b["inv_a_instability"]) if b["has_first_order"] else float("nan"),
                    "phi_norm": float("nan"),
                    "E_scaled": float(b["inv_a_first_order"]) if b["has_first_order"] else float("nan"),
                    "E_aux": float(b["inv_a_minus"]),
                    "aux_flag": "first_order" if b["has_first_order"] else "crossover",
                }
            )

        cp_11 = bp.LandauBosePolaron.critical_point(M_over_m_lics, n0_11, L_U=LU_11, sigma_g=1.0)
        print(
            f"=== Fig. 11 critical point: a_B/L_U = {cp_11['aB_over_LU_crit']:.4f}, "
            f"sqrt(sigma_g)/a_eff = {cp_11['inv_a_crit']:.4f} (2306 Fig. 11: ~0.85, -0.100) ==="
        )

        # ------------------------------------------------------------------
        # 4. Fig. 12: (a_B/L_U, M/m) stability diagram (n0 = 1.25e-5, LU = 2.0)
        # ------------------------------------------------------------------
        n0_12 = 1.25e-5
        LU_12 = 2.0
        mass_grid = np.geomspace(0.016, 1.9, 52)
        ab_grid_12 = np.linspace(0.04, 1.70, 72)
        inva_c_map = np.full((mass_grid.size, ab_grid_12.size), np.nan, dtype=np.float64)
        ab_crit_boundary = np.zeros(mass_grid.size, dtype=np.float64)

        for i, mass_r in enumerate(mass_grid):
            cp_m = bp.LandauBosePolaron.critical_point(
                float(mass_r), n0_12, L_U=LU_12, sigma_g=1.0, aB_lo=0.01, aB_hi=1.6, tol=4e-3
            )
            ab_crit_boundary[i] = cp_m["aB_over_LU_crit"]
            rows.append(
                {
                    "panel": "fig12_crit_boundary",
                    "M_over_m": float(mass_r),
                    "aB_over_LU": cp_m["aB_over_LU_crit"],
                    "a_eff": float("nan"),
                    "inv_a_eff": cp_m["inv_a_crit"],
                    "phi_norm": float("nan"),
                    "E_scaled": float("nan"),
                    "E_aux": float("nan"),
                    "aux_flag": "critical_boundary",
                }
            )
            for j, ab_val in enumerate(ab_grid_12):
                if ab_val > ab_crit_boundary[i]:
                    continue
                mod = bp.LandauBosePolaron.create(float(mass_r), aB_over_LU=float(ab_val), L_U=LU_12, sigma_g=1.0)
                b = mod.phase_boundaries(n0_12, inv_a_min=-0.22, inv_a_max=-0.01, n_scan=80)
                if b["has_first_order"]:
                    inva_c_map[i, j] = b["inv_a_instability"]

        print("=== Fig. 12 critical boundary samples (n0 = 1.25e-5, LU = 2.0) ===")
        for target_m in [1.0, 0.3, 0.1, 6.0 / 133.0, 0.02]:
            idx = int(np.argmin(np.abs(mass_grid - target_m)))
            print(f"  M/m = {mass_grid[idx]:.4f}: (a_B/L_U)_crit = {ab_crit_boundary[idx]:.4f}")

    with open(OUT / "fig4_beyond_bogoliubov.csv", "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "panel",
                "M_over_m",
                "aB_over_LU",
                "a_eff",
                "inv_a_eff",
                "phi_norm",
                "E_scaled",
                "E_aux",
                "aux_flag",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    data = {
        "x_9": x_9,
        "a_list_9": a_list_9,
        "E_coh_9": E_coh_9,
        "E_g_9": E_g_9,
        "a_list_10": a_list_10,
        "ab_vals_10": ab_vals_10,
        "xmax_10": xmax_10,
        "xs_10": xs_10,
        "E_10": E_10,
        "ab_grid_11": ab_grid_11,
        "inva_grid_11": inva_grid_11,
        "E_map_11": E_map_11,
        "inv_a_1st": inv_a_1st,
        "inv_a_inst": inv_a_inst,
        "inv_a_minus_11": inv_a_minus_11,
        "cp_11_aB": np.array(cp_11["aB_over_LU_crit"]),
        "cp_11_inva": np.array(cp_11["inv_a_crit"]),
        "mass_grid": mass_grid,
        "ab_grid_12": ab_grid_12,
        "inva_c_map": inva_c_map,
        "ab_crit_boundary": ab_crit_boundary,
    }
    write_arrays(CACHE, data, DIMS)
    print(f"Computed and cached {CACHE.name} in {time.perf_counter() - t0:.2f} s.")
    return data


def render_standalone_figs(data: dict[str, np.ndarray]) -> None:
    """Render strict 1-to-1 standalone PDFs for arXiv:2306.09075 Figs. 9, 10, 11, and 12."""
    with plotting.style():
        # ------------------------------------------------------------------
        # 2306.09075 Fig. 9: U = 0 Landau landscape (single panel)
        # ------------------------------------------------------------------
        x_9 = data["x_9"]
        a_list_9 = data["a_list_9"]
        E_coh_9 = data["E_coh_9"]
        E_g_9 = data["E_g_9"]
        fig9, ax9 = plt.subplots(figsize=(5.9, 3.45))
        plotting.box_spines(ax9)
        cmap_9 = plt.cm.cool(np.linspace(0.05, 0.92, a_list_9.size))
        for idx, (col, aeff) in enumerate(zip(cmap_9, a_list_9)):
            ax9.plot(x_9, E_coh_9[idx], color=col, ls="--", lw=1.25)
            ax9.plot(x_9, E_g_9[idx], color=col, ls="-", lw=1.75, label=rf"${int(aeff)}$")
        ax9.set_xlim(0.0, 1.0)
        ax9.set_ylim(-3.0, 3.0)
        ax9.set_xlabel(r"$\phi\sqrt{S_0}$", fontsize=10)
        ax9.set_ylabel(r"$E\,\mu_r n_0^{-2/3}$", fontsize=10)
        ax9.legend(
            title=r"$a_{\mathrm{eff}}\sigma_g^{-1/2}=$",
            title_fontsize=9.2,
            loc="upper right",
            fontsize=9.0,
            frameon=False,
        )
        plotting.savefig(fig9, OUT / "fig_2306_9_landau_noU.pdf")
        plt.close(fig9)

        # ------------------------------------------------------------------
        # 2306.09075 Fig. 10: Finite-U Landau landscapes (1x3 + top colorbar)
        # ------------------------------------------------------------------
        a_list_10 = data["a_list_10"]
        xmax_10 = data["xmax_10"]
        xs_10 = data["xs_10"]
        E_10 = data["E_10"]
        fig10 = plt.figure(figsize=(8.6, 3.8), constrained_layout=False)
        gs10 = GridSpec(2, 3, figure=fig10, height_ratios=[0.11, 1.0], hspace=0.38, wspace=0.18, left=0.08, right=0.98, top=0.88, bottom=0.15)
        cax10 = fig10.add_subplot(gs10[0, :])
        # Build discrete cyan -> blue -> purple -> magenta -> crimson palette matching published Fig. 10
        cmap_10 = plt.cm.turbo_r
        # Use a clean perceptual cool-to-crimson map: cyan (-8) -> blue (-11) -> magenta (-14) -> crimson (-17)
        from matplotlib.colors import LinearSegmentedColormap
        cmap_10 = LinearSegmentedColormap.from_list(
            "landau10",
            ["#C62828", "#C2185B", "#AB19B5", "#512DA8", "#1E40AF", "#0284C7", "#14B8A6"],
            N=256,
        )
        bounds = np.linspace(-17.0, -8.0, 19)
        norm_10 = BoundaryNorm(bounds, cmap_10.N)
        sm_10 = plt.cm.ScalarMappable(cmap=cmap_10, norm=norm_10)
        sm_10.set_array([])
        cb10 = fig10.colorbar(sm_10, cax=cax10, orientation="horizontal", ticks=np.arange(-17, -7, 1))
        cb10.ax.xaxis.set_ticks_position("top")
        cb10.ax.xaxis.set_label_position("top")
        cb10.set_label(r"$a_{\mathrm{eff}}\sigma_g^{-1/2}$", fontsize=10, labelpad=5)
        cb10.ax.tick_params(labelsize=8.5, length=3.5)

        # Panel titles copied from the published figure; the landscapes are not classified here.
        titles_10 = ["1st order transition", "critical point", "crossover"]
        pan_10 = ["a)", "b)", "c)"]
        axes10 = []
        for p_idx in range(3):
            ax = fig10.add_subplot(gs10[1, p_idx], sharey=axes10[0] if axes10 else None)
            axes10.append(ax)
            plotting.box_spines(ax)
            xs = xs_10[p_idx]
            for k_idx, aeff in enumerate(a_list_10):
                ev = E_10[p_idx, k_idx]
                if not np.all(np.isfinite(ev)):
                    continue
                ax.plot(xs, ev, color=cmap_10((float(aeff) + 17.0) / 9.0), lw=1.15)
            ax.set_xlim(0.0, float(xmax_10[p_idx]))
            ax.set_ylim(-5.5, 3.5)
            ax.set_xlabel(r"$\phi\sqrt{S_0}$", fontsize=10)
            ax.set_title(titles_10[p_idx], fontsize=10, loc="center", pad=5)
            ax.text(0.05, 0.94, pan_10[p_idx], transform=ax.transAxes, ha="left", va="top", fontsize=9.8)
            if p_idx == 0:
                ax.set_ylabel(r"$E\,\mu_r n_0^{-2/3}$", fontsize=10)
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
        plotting.savefig(fig10, OUT / "fig_2306_10_landau_U.pdf")
        plt.close(fig10)

        # ------------------------------------------------------------------
        # 2306.09075 Fig. 11: Analytical strong-coupling phase diagram
        # ------------------------------------------------------------------
        ab_grid_11 = data["ab_grid_11"]
        inva_grid_11 = data["inva_grid_11"]
        E_map_11 = data["E_map_11"]
        inv_a_1st = data["inv_a_1st"]
        inv_a_inst = data["inv_a_inst"]
        cp_aB = float(data["cp_11_aB"])
        cp_inva = float(data["cp_11_inva"])

        fig11, ax11 = plt.subplots(figsize=(5.7, 3.9))
        plotting.box_spines(ax11)
        ax11.set_facecolor("#D3D3D3")
        AB11, IA11 = np.meshgrid(ab_grid_11, inva_grid_11)
        valid_mask = np.isfinite(E_map_11) & (E_map_11 > 0.0)
        E_plot = np.where(valid_mask, np.clip(E_map_11, 2e-4, 2.0), np.nan)
        pcm11 = ax11.pcolormesh(
            AB11, IA11, E_plot, shading="auto", cmap="viridis", norm=LogNorm(vmin=3e-4, vmax=1.6), rasterized=True
        )
        inv_a_minus_11 = data["inv_a_minus_11"]
        m_inv = np.isfinite(inv_a_minus_11)
        if np.any(m_inv):
            ax11.fill_between(ab_grid_11[m_inv], inv_a_minus_11[m_inv], -0.05, facecolor="#D3D3D3", edgecolor="none", zorder=3)
        fo_mask = np.isfinite(inv_a_inst)
        ax11.plot(ab_grid_11[fo_mask], inv_a_1st[fo_mask], color="white", ls=":", lw=1.9, zorder=5)
        ax11.plot(ab_grid_11[fo_mask], inv_a_inst[fo_mask], color="#E11D48", ls="-", lw=2.0, zorder=5)
        ax11.scatter([cp_aB], [cp_inva], color="white", edgecolor="none", marker="s", s=46, zorder=6)
        ax11.text(cp_aB + 0.05, cp_inva + 0.008, "crit. point", color="white", fontsize=9.8, zorder=6)
        ax11.text(0.80, -0.185, "polaron", color="white", fontsize=10.5, zorder=6)
        ax11.text(0.20, -0.092, "cluster", color="black", fontsize=10.5, zorder=6)
        ax11.text(0.14, -0.130, "instability", color="#E11D48", fontsize=10.0, rotation=-10, zorder=6)
        ax11.text(0.19, -0.165, "1st order transition", color="white", fontsize=9.5, rotation=-47, zorder=6)
        ax11.set_xlim(0.02, 1.50)
        ax11.set_ylim(-0.05, -0.22)  # Inverted y-axis matching published Fig. 11
        ax11.set_xlabel(r"$a_B / L_U$", fontsize=10)
        ax11.set_ylabel(r"$\sigma_g^{1/2} a_{\mathrm{eff}}^{-1}$", fontsize=10)
        cbar11 = fig11.colorbar(pcm11, ax=ax11, pad=0.03, aspect=22)
        cbar11.set_label(r"Energy ($M^{-1}\sigma_g^{-1}$)", fontsize=9.5)
        plotting.savefig(fig11, OUT / "fig_2306_11_phasediag.pdf")
        plt.close(fig11)

        # ------------------------------------------------------------------
        # 2306.09075 Fig. 12: Analytical impurity-mass stability diagram
        # ------------------------------------------------------------------
        mass_grid = data["mass_grid"]
        ab_grid_12 = data["ab_grid_12"]
        inva_c_map = data["inva_c_map"]
        ab_crit_boundary = data["ab_crit_boundary"]

        fig12, ax12 = plt.subplots(figsize=(5.7, 3.9))
        plotting.box_spines(ax12)
        # Fill each row rightward so Gouraud shading has zero jagged stair-step along the dashed boundary:
        inva_fill = inva_c_map.copy()
        for i in range(inva_fill.shape[0]):
            ok = np.where(np.isfinite(inva_fill[i]))[0]
            if ok.size > 0:
                inva_fill[i, ok[-1] + 1 :] = inva_fill[i, ok[-1]]
            else:
                inva_fill[i, :] = -0.025
        AB12, MM12 = np.meshgrid(ab_grid_12, mass_grid)
        pcm12 = ax12.pcolormesh(
            AB12, MM12, inva_fill, shading="gouraud", cmap="Reds_r", vmin=-0.125, vmax=-0.025, rasterized=True
        )
        ax12.fill_betweenx(mass_grid, ab_crit_boundary, 1.75, facecolor="white", edgecolor="none", zorder=3)
        ax12.plot(ab_crit_boundary, mass_grid, color="black", ls="--", lw=2.0, zorder=5)
        ax12.set_yscale("log")
        ax12.set_xlim(0.04, 1.70)
        ax12.set_ylim(0.017, 1.9)
        ax12.set_xlabel(r"$a_B / L_U$", fontsize=10)
        ax12.set_ylabel(r"$M / m$", fontsize=10)
        ax12.text(0.80, 0.50, "crossover regime", fontsize=10.5, color="black")
        ax12.text(0.10, 0.026, "instability regime\n(first order)", fontsize=10.0, color="white")
        ax12.text(0.24, 0.070, "critical boundary (second order)", fontsize=9.2, color="black", rotation=-42)
        cbar12 = fig12.colorbar(pcm12, ax=ax12, pad=0.03, aspect=22)
        cbar12.set_ticks([-0.10, -0.05])
        cbar12.ax.set_xlabel(r"$\sigma_g^{1/2}/a_c$", fontsize=9.8, labelpad=6)
        plotting.savefig(fig12, OUT / "fig_2306_12_massdiag.pdf")
        plt.close(fig12)


def main() -> None:
    if "--plot-only" in sys.argv and CACHE.exists():
        data = read_arrays(CACHE, as_dict=True)
    else:
        data = compute_all()
    render_standalone_figs(data)
    print("Rendered fig_2306_{9,10,11,12}_*.pdf.")


if __name__ == "__main__":
    main()
