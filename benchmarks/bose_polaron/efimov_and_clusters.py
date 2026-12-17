"""Reproduce 2108.03175 Table I and Figs. 2–4: Efimov thresholds and many-body cooperative binding."""

import csv
import math
from pathlib import Path
import sys
import time

import jax
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np

from vargaussx import plotting
from vargaussx.models import bose_polaron as bp

OUT = Path(__file__).resolve().parent


def main() -> None:
    t0 = time.perf_counter()
    with jax.enable_x64():
        # ------------------------------------------------------------------
        # 1. Table I: Exact 3-body Efimov thresholds across all 6 species
        # ------------------------------------------------------------------
        grid_stm = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0,
            breakpoints=(0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0),
            n_per_segment=14,
        )
        species_spec = [
            (r"$^{168}\mathrm{Er}$", "168Er", 6.0 / 168.0, -5.20),
            (r"$^{133}\mathrm{Cs}$", "133Cs", 6.0 / 133.0, -5.69),
            (r"$^{87}\mathrm{Rb}$", "87Rb", 6.0 / 87.0, -6.91),
            (r"$^{41}\mathrm{K}$", "41K", 6.0 / 41.0, -11.1),
            (r"$^{23}\mathrm{Na}$", "23Na", 6.0 / 23.0, -19.0),
            (r"$^{7}\mathrm{Li}$", "7Li", 6.0 / 7.0, -135.0),
        ]
        table_rows = []
        print("=== 2108.03175 Table I: 3-body Efimov thresholds a_- * Lambda ===")
        for label_tex, name, ratio, ref in species_spec:
            res_inf = bp.efimov_trimer_threshold(ratio, grid_stm, l_max=None)
            res_l10 = bp.efimov_trimer_threshold(ratio, grid_stm, l_max=10)
            rel_err = abs(res_inf["a_minus_Lambda"] - ref) / abs(ref)
            table_rows.append(
                {
                    "species": name,
                    "label_tex": label_tex,
                    "M_over_m": ratio,
                    "a_minus_Lambda": res_inf["a_minus_Lambda"],
                    "a_minus_Lambda_lmax10": res_l10["a_minus_Lambda"],
                    "table_I_ref": ref,
                    "rel_err_pct": 100.0 * rel_err,
                    "a_c_lim_Lambda": res_inf["a_c_lim"],
                }
            )
            print(
                f"  {name:6s} (M/m={ratio:.5f}): a_-*L = {res_inf['a_minus_Lambda']:8.3f} "
                f"(ref {ref:7.2f}, err={100*rel_err:.2f}%), a_c,lim*L = {res_inf['a_c_lim']:.5f}"
            )

        with open(OUT / "fig1_efimov_table.csv", "w", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "species",
                    "M_over_m",
                    "a_minus_Lambda",
                    "a_minus_Lambda_lmax10",
                    "table_I_ref",
                    "rel_err_pct",
                    "a_c_lim_Lambda",
                ],
            )
            writer.writeheader()
            for r in table_rows:
                writer.writerow({k: r[k] for k in writer.fieldnames})

        # Smooth curve a_-(M/m) for visual guide in Panel (a):
        ratios_curve = np.geomspace(0.03, 0.90, 35)
        a_minus_curve = np.array(
            [bp.efimov_trimer_threshold(float(r), grid_stm, l_max=None)["a_minus_Lambda"] for r in ratios_curve]
        )

        # ------------------------------------------------------------------
        # 2. Figs. 2 & 3: Vacuum fixed-<N> clusters for Li-Cs (M/m = 6/133)
        # ------------------------------------------------------------------
        M_over_m = 6.0 / 133.0
        a_minus_cs = float(table_rows[1]["a_minus_Lambda"])
        grid_cl = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0,
            breakpoints=(0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0),
            n_per_segment=5,
        )

        N_grid = np.geomspace(0.1, 50.0, 18)
        # Include exact integer Fig. 3 values (-7, -6, -5, -4, -3, -2) directly in a_grid to avoid duplicate solves!
        a_grid = np.array(
            [-7.0, -6.5, -6.0, -5.5, -5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.6, -1.3, -1.0, -0.8, -0.6, -0.5, -0.4],
            dtype=np.float64,
        )
        E_per_N_map = np.zeros((a_grid.size, N_grid.size), dtype=np.float64)
        R_map = np.full((a_grid.size, N_grid.size), np.nan, dtype=np.float64)
        bound_map = np.zeros((a_grid.size, N_grid.size), dtype=bool)
        cluster_rows = []

        t1 = time.perf_counter()
        seed_at_m7 = None
        xi_m7_list: list[np.ndarray | None] = [None] * N_grid.size
        for j in range(N_grid.size - 1, -1, -1):
            res = bp.solve_vacuum_cluster(
                M_over_m, -7.0, float(N_grid[j]), grid_cl, l_max=6, max_iter=220, tol=1e-6, init_xi=seed_at_m7
            )
            seed_at_m7 = res["xi"]
            xi_m7_list[j] = res["xi"]

        a_c_vals = np.full(N_grid.size, np.nan, dtype=np.float64)
        for j, N_val in enumerate(N_grid):
            xi_cur = xi_m7_list[j]
            last_bound_idx = 0
            last_bound_xi = xi_cur
            for i, a_val in enumerate(a_grid):
                res = bp.solve_vacuum_cluster(
                    M_over_m, float(a_val), float(N_val), grid_cl, l_max=6, max_iter=160, tol=1e-6, init_xi=xi_cur
                )
                if res["bound"]:
                    E_per_N_map[i, j] = res["E_per_N_in_invM"]
                    R_map[i, j] = res["R"]
                    bound_map[i, j] = True
                    xi_cur = res["xi"]
                    last_bound_idx = i
                    last_bound_xi = res["xi"]
                else:
                    E_per_N_map[i, j] = 0.0
                    bound_map[i, j] = False
                    break
                cluster_rows.append(
                    {
                        "panel": "fig2_3_grid",
                        "N": float(N_val),
                        "a_Lambda": float(a_val),
                        "E_per_N_invM": res["E_per_N_in_invM"],
                        "R_Lambda": res["R"],
                        "E_kin_bos_over_abs_Eint": res["E_kin_bos"] / abs(res["E_int"]),
                        "E_kin_imp_over_abs_Eint": res["E_kin_imp"] / abs(res["E_int"]),
                        "bound": True,
                    }
                )
            # Refine a_c(N) cleanly between last_bound_a and next grid point (only ~7 bisection steps!)
            a_lo = float(a_grid[last_bound_idx])
            a_hi = float(a_grid[last_bound_idx + 1]) if (last_bound_idx + 1 < a_grid.size) else -0.15
            a_c_j, _ = bp.vacuum_cluster_critical_a(
                M_over_m,
                float(N_val),
                grid_cl,
                l_max=6,
                a_lo=a_lo,
                a_hi=a_hi,
                tol=8e-3,
                init_xi=last_bound_xi,
            )
            a_c_vals[j] = a_c_j

        # Extract Fig. 3 curves directly from the computed grid (zero duplicate solves!):
        a_fig3_list = [-7.0, -6.0, -5.0, -4.0, -3.0, -2.0]
        R_fig3: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        for a_val in a_fig3_list:
            i_idx = int(np.argmin(np.abs(a_grid - a_val)))
            mask = bound_map[i_idx] & np.isfinite(R_map[i_idx])
            R_fig3[a_val] = (N_grid[mask], R_map[i_idx, mask])

        print(f"=== Fig. 2-3 cluster grid + refined a_c(<N>) done in {time.perf_counter() - t1:.2f} s ===")
        for N_chk in [0.1, 1.0, 10.0, 50.0]:
            idx = int(np.argmin(np.abs(N_grid - N_chk)))
            print(f"  <N>={N_grid[idx]:5.2f}: a_c*Lambda = {a_c_vals[idx]:.3f}, E/<N>(a=-7) = {E_per_N_map[0, idx]:.5f}")

        # ------------------------------------------------------------------
        # 3. Fig. 4: Energy decomposition E_kin^(bos)/|E_int|, E_kin^(imp)/|E_int|
        # ------------------------------------------------------------------
        t2 = time.perf_counter()
        N_fig4 = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        a_fig4 = np.linspace(-8.0, -0.6, 20)
        fig4_data: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        xi_seed_8 = None
        for N_val in reversed(N_fig4):
            res0 = bp.solve_vacuum_cluster(
                M_over_m, -8.0, N_val, grid_cl, l_max=6, max_iter=200, tol=1e-6, init_xi=xi_seed_8
            )
            xi_seed_8 = res0["xi"]
            a_ok, r_bos, r_imp = [], [], []
            xi_cur = res0["xi"]
            for a_val in a_fig4:
                res = bp.solve_vacuum_cluster(
                    M_over_m, float(a_val), N_val, grid_cl, l_max=6, max_iter=150, tol=1e-6, init_xi=xi_cur
                )
                if not res["bound"]:
                    break
                xi_cur = res["xi"]
                rb = res["E_kin_bos"] / abs(res["E_int"])
                ri = res["E_kin_imp"] / abs(res["E_int"])
                a_ok.append(float(a_val))
                r_bos.append(rb)
                r_imp.append(ri)
                cluster_rows.append(
                    {
                        "panel": "fig4_energy_ratio",
                        "N": float(N_val),
                        "a_Lambda": float(a_val),
                        "E_per_N_invM": res["E_per_N_in_invM"],
                        "R_Lambda": res["R"],
                        "E_kin_bos_over_abs_Eint": rb,
                        "E_kin_imp_over_abs_Eint": ri,
                        "bound": True,
                    }
                )
            fig4_data[N_val] = (np.array(a_ok), np.array(r_bos), np.array(r_imp))

        # Save critical curve a_c(<N>) rows too so Fig. 3 can reuse N_c(a) directly from CSV!
        for j, N_val in enumerate(N_grid):
            cluster_rows.append(
                {
                    "panel": "a_c_curve",
                    "N": float(N_val),
                    "a_Lambda": float(a_c_vals[j]),
                    "E_per_N_invM": 0.0,
                    "R_Lambda": float("nan"),
                    "E_kin_bos_over_abs_Eint": float("nan"),
                    "E_kin_imp_over_abs_Eint": float("nan"),
                    "bound": True,
                }
            )

        with open(OUT / "fig1_clusters.csv", "w", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "panel",
                    "N",
                    "a_Lambda",
                    "E_per_N_invM",
                    "R_Lambda",
                    "E_kin_bos_over_abs_Eint",
                    "E_kin_imp_over_abs_Eint",
                    "bound",
                ],
            )
            writer.writeheader()
            writer.writerows(cluster_rows)
        print(f"=== Fig. 4 energy ratios done in {time.perf_counter() - t2:.2f} s ===")

    render_fig1(
        table_rows,
        ratios_curve,
        a_minus_curve,
        N_grid,
        a_grid,
        E_per_N_map,
        a_c_vals,
        a_minus_cs,
        a_fig3_list,
        R_fig3,
        N_fig4,
        fig4_data,
    )
    print(f"Saved fig1_efimov_and_clusters.pdf + CSVs in {time.perf_counter() - t0:.2f} s total.")


def render_fig1(table_rows, ratios_curve, a_minus_curve, N_grid, a_grid, E_per_N_map, a_c_vals, a_minus_cs, a_fig3_list, R_fig3, N_fig4, fig4_data) -> None:
    with plotting.style():
        fig = plt.figure(figsize=(9.2, 7.2))
        gs = GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.30)

        # Panel (a): Table I Efimov thresholds across all 6 species
        ax_a = fig.add_subplot(gs[0, 0])
        ax_a.plot(ratios_curve, np.abs(a_minus_curve), color=plotting.BLUE, lw=1.5, label=r"VarGaussX STM ($l_{\max}\to\infty$)")
        r_pts = [r["M_over_m"] for r in table_rows]
        a_pts = [abs(r["a_minus_Lambda"]) for r in table_rows]
        ref_pts = [abs(r["table_I_ref"]) for r in table_rows]
        ax_a.scatter(r_pts, a_pts, color=plotting.BLUE, s=28, zorder=4)
        ax_a.scatter(r_pts, ref_pts, facecolors="none", edgecolors=plotting.RUST, s=52, lw=1.1, zorder=5, label=r"2108.03175 Table I")
        offsets = [(-4, 14), (-2, -16), (6, -12), (8, -6), (-50, 6), (-56, -4)]
        for row, (dx, dy) in zip(table_rows, offsets):
            ax_a.annotate(
                f"{row['label_tex']} ({row['a_minus_Lambda']:.2f})" if abs(row["a_minus_Lambda"]) < 10 else f"{row['label_tex']} ({row['a_minus_Lambda']:.1f})",
                (row["M_over_m"], abs(row["a_minus_Lambda"])),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.2,
                color=plotting.INK,
            )
        ax_a.set_xscale("log")
        ax_a.set_yscale("log")
        ax_a.set_xlim(0.026, 1.15)
        ax_a.set_ylim(3.0, 220.0)
        ax_a.set_xlabel(r"Mass ratio $M / m$ ($^6\mathrm{Li}$ impurity)")
        ax_a.set_ylabel(r"$|a_-|\,\Lambda$")
        ax_a.set_title(r"(a) Three-body Efimov thresholds (Table I)")
        ax_a.legend(loc="upper left", fontsize=7.5)
        ax_a.text(
            0.97,
            0.05,
            r"Li–Cs bound: $a_{c,\mathrm{lim}}\Lambda = -\frac{\pi M}{2m} = -0.0709$",
            transform=ax_a.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.1,
            color=plotting.GRAY,
        )

        # Panel (b): Fig. 2 cooperative binding contours E/<N>
        ax_b = fig.add_subplot(gs[0, 1])
        NN, AA = np.meshgrid(N_grid, a_grid)
        ax_b.set_facecolor("#F6F7F8")
        levels = np.linspace(-0.075, -0.002, 26)
        cs = ax_b.contour(NN, AA, E_per_N_map, levels=levels, cmap="viridis_r", linewidths=0.9)
        ax_b.plot(N_grid, a_c_vals, color="#3A0CA3", lw=2.1, label=r"$a_c(\langle N\rangle)$")
        ax_b.hlines(a_minus_cs, 0.1, 0.30, colors=plotting.INK, linestyles="--", lw=1.1)
        ax_b.text(0.11, a_minus_cs - 0.50, r"$a_- = -5.69$", fontsize=7.4, color=plotting.INK)
        ax_b.text(0.28, -1.6, "free particles", fontsize=8.5, color=plotting.INK)
        ax_b.text(3.8, -5.6, "bound states", fontsize=8.5, color=plotting.INK, bbox=dict(boxstyle="square,pad=0.22", fc="white", ec=plotting.GRAY, lw=0.6))
        ax_b.set_xscale("log")
        ax_b.set_xlim(0.1, 50.0)
        ax_b.set_ylim(-7.0, 0.0)
        ax_b.set_xlabel(r"$\langle \hat{N} \rangle$")
        ax_b.set_ylabel(r"$a\Lambda$")
        ax_b.set_title(r"(b) Cooperative binding $E/\langle\hat{N}\rangle$ (Li–Cs)")
        cbar = fig.colorbar(cs, ax=ax_b, pad=0.02, aspect=22)
        cbar.set_label(r"$E / \langle\hat{N}\rangle\ (\Lambda^2/M)$", fontsize=8)
        cbar.set_ticks([-0.06, -0.03, 0.0])

        # Panel (c): Fig. 3 cluster radius R*Lambda
        ax_c = fig.add_subplot(gs[1, 0])
        cmap_c = plt.cm.cool(np.linspace(0.05, 0.95, len(a_fig3_list)))
        for col, a_val in zip(cmap_c, a_fig3_list):
            Ns_b, Rs_b = R_fig3[a_val]
            ax_c.plot(Ns_b, Rs_b, color=col, lw=1.35, label=rf"$a\Lambda = {int(a_val)}$")
        ax_c.set_xscale("log")
        ax_c.set_xlim(0.1, 50.0)
        ax_c.set_ylim(1.32, 2.48)
        ax_c.set_xlabel(r"$\langle \hat{N} \rangle$")
        ax_c.set_ylabel(r"$R\Lambda$")
        ax_c.set_title(r"(c) Efimov cluster size $R\Lambda$ (Li–Cs)")
        ax_c.legend(loc="upper right", ncol=2, fontsize=7.3, columnspacing=0.9)

        # Panel (d): Fig. 4 nested 2x1 kinetic-to-interaction energy ratios
        gs_d = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.14)
        ax_d1 = fig.add_subplot(gs_d[0])
        ax_d2 = fig.add_subplot(gs_d[1], sharex=ax_d1)
        cmap_d = plt.cm.cool(np.linspace(0.05, 0.95, len(N_fig4)))
        for col, N_val in zip(cmap_d, N_fig4):
            a_ok, r_bos, r_imp = fig4_data[N_val]
            ax_d1.plot(a_ok, r_bos, color=col, lw=1.2, label=rf"$\langle N\rangle={N_val:g}$")
            ax_d2.plot(a_ok, r_imp, color=col, lw=1.2)
        ax_d1.set_xlim(-8.0, -0.4)
        ax_d1.set_ylim(0.09, 0.28)
        ax_d2.set_ylim(0.30, 0.91)
        ax_d1.set_ylabel(r"$E_{\mathrm{kin}}^{(\mathrm{bos})} / |E_{\mathrm{int}}|$", fontsize=8)
        ax_d2.set_ylabel(r"$E_{\mathrm{kin}}^{(\mathrm{imp})} / |E_{\mathrm{int}}|$", fontsize=8)
        ax_d2.set_xlabel(r"$a\Lambda$")
        ax_d1.set_title(r"(d) Kinetic/interaction ratios (Li–Cs)")
        ax_d1.legend(loc="upper left", ncol=2, fontsize=6.6, handlelength=1.2, columnspacing=0.7)
        plt.setp(ax_d1.get_xticklabels(), visible=False)

        plotting.savepdf(fig, OUT / "fig1_efimov_and_clusters.pdf")
        plt.close(fig)


def plot_from_csv() -> None:
    """Re-render fig1_efimov_and_clusters.pdf directly from saved CSVs."""
    tex_map = {
        "168Er": r"$^{168}\mathrm{Er}$",
        "133Cs": r"$^{133}\mathrm{Cs}$",
        "87Rb": r"$^{87}\mathrm{Rb}$",
        "41K": r"$^{41}\mathrm{K}$",
        "23Na": r"$^{23}\mathrm{Na}$",
        "7Li": r"$^{7}\mathrm{Li}$",
    }
    table_rows = []
    with open(OUT / "fig1_efimov_table.csv") as fh:
        for row in csv.DictReader(fh):
            table_rows.append(
                {
                    "species": row["species"],
                    "label_tex": tex_map[row["species"]],
                    "M_over_m": float(row["M_over_m"]),
                    "a_minus_Lambda": float(row["a_minus_Lambda"]),
                    "table_I_ref": float(row["table_I_ref"]),
                }
            )
    with jax.enable_x64():
        grid_stm = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0, breakpoints=(0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=14
        )
        ratios_curve = np.geomspace(0.03, 0.90, 35)
        a_minus_curve = np.array(
            [bp.efimov_trimer_threshold(float(r), grid_stm, l_max=None)["a_minus_Lambda"] for r in ratios_curve]
        )
    a_c_pairs = []
    grid_entries = []
    fig4_entries: dict[float, list[tuple[float, float, float]]] = {}
    with open(OUT / "fig1_clusters.csv") as fh:
        for row in csv.DictReader(fh):
            p = row["panel"]
            if p == "a_c_curve":
                a_c_pairs.append((float(row["N"]), float(row["a_Lambda"])))
            elif p == "fig2_3_grid":
                grid_entries.append((float(row["N"]), float(row["a_Lambda"]), float(row["E_per_N_invM"]), float(row["R_Lambda"])))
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
    render_fig1(table_rows, ratios_curve, a_minus_curve, N_grid, a_grid, E_per_N_map, a_c_vals, float(table_rows[1]["a_minus_Lambda"]), a_fig3_list, R_fig3, N_fig4, fig4_data)
    print("Re-rendered fig1_efimov_and_clusters.pdf from CSV.")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot_from_csv()
    else:
        main()
