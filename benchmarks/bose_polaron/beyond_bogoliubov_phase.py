"""Reproduce 2306.09075 Figs. 9–12: Beyond-Bogoliubov analytical Landau phase diagram."""

import csv
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np

from gaussianx import plotting
from gaussianx.models import bose_polaron as bp

OUT = Path(__file__).resolve().parent


def main() -> None:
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
        x_9 = np.linspace(0.0, 0.85, 341)
        a_list_9 = [-6.0, -7.0, -8.0, -9.0, -10.0]
        fig9_curves = {}
        for aeff in a_list_9:
            E_coh = np.asarray(mod0.energy_coherent(jnp.asarray(x_9), aeff, n0_9)) * scale_9
            E_g = np.asarray(mod0.energy_zero_repulsion(jnp.asarray(x_9), aeff, n0_9)) * scale_9
            fig9_curves[aeff] = (E_coh, E_g)
            for xi, ec, eg in zip(x_9[::10], E_coh[::10], E_g[::10]):
                rows.append(
                    {
                        "panel": "fig9_U0_landscape",
                        "M_over_m": M_over_m_lics,
                        "aB_over_LU": 0.0,
                        "a_eff": aeff,
                        "inv_a_eff": 1.0 / aeff,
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
        a_list_10 = np.linspace(-8.0, -15.5, 16)
        ab_list_10 = [
            (0.7, r"1st-order ($a_B/L_U=0.7$)", 3.2),
            (0.9, r"critical ($a_B/L_U=0.9$)", 2.3),
            (1.1, r"crossover ($a_B/L_U=1.1$)", 1.5),
        ]
        fig10_data = {}
        for ab_val, title, xmax in ab_list_10:
            mod = bp.LandauBosePolaron.create(M_over_m_lics, aB_over_LU=ab_val, L_U=LU_10, sigma_g=1.0)
            a_m = float(mod.a_eff_minus)
            xs = np.linspace(0.0, xmax, 401)
            curves = []
            for aeff in a_list_10:
                if np.isfinite(a_m) and a_m < 0.0 and aeff <= a_m + 0.05:
                    continue
                E_val = np.asarray(mod.energy(jnp.asarray(xs), float(aeff), n0_10)) * scale_9
                curves.append((float(aeff), E_val))
            fig10_data[ab_val] = (title, xmax, xs, curves, a_m)
            print(f"  Fig. 10 a_B/L_U={ab_val}: a_eff,-(U) = {a_m:.3f}, plotted {len(curves)} curves")

        # ------------------------------------------------------------------
        # 3. Fig. 11: (a_B/L_U, sqrt(sigma_g)/a_eff) phase diagram (n0 = 2.5e-5, LU = 2.0)
        # ------------------------------------------------------------------
        n0_11 = 2.5e-5
        LU_11 = 2.0
        ab_grid_11 = np.linspace(0.02, 1.50, 95)
        inva_grid_11 = np.linspace(-0.22, -0.05, 110)
        E_map_11 = np.full((inva_grid_11.size, ab_grid_11.size), np.nan, dtype=np.float64)
        inv_a_1st = np.full(ab_grid_11.size, np.nan, dtype=np.float64)
        inv_a_inst = np.full(ab_grid_11.size, np.nan, dtype=np.float64)
        inv_a_minus_11 = np.full(ab_grid_11.size, np.nan, dtype=np.float64)

        for j, ab_val in enumerate(ab_grid_11):
            mod = bp.LandauBosePolaron.create(M_over_m_lics, aB_over_LU=float(ab_val), L_U=LU_11, sigma_g=1.0)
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
                # In Fig. 11, polaron energy is shown until the instability line (metastable polaron), then cluster energy below!
                if info["is_double_well"]:
                    E_show = info["E_polaron"]
                else:
                    E_show = info["E_ground"]
                E_map_11[i, j] = abs(E_show) * M_val  # in units of M^{-1} sigma_g^{-1}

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
        mass_grid = np.geomspace(0.016, 1.8, 44)
        ab_grid_12 = np.linspace(0.04, 1.70, 64)
        inva_c_map = np.full((mass_grid.size, ab_grid_12.size), np.nan, dtype=np.float64)
        ab_crit_boundary = np.zeros(mass_grid.size, dtype=np.float64)

        for i, mass_r in enumerate(mass_grid):
            cp_m = bp.LandauBosePolaron.critical_point(
                float(mass_r), n0_12, L_U=LU_12, sigma_g=1.0, aB_lo=0.01, aB_hi=1.6, tol=5e-3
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
                b = mod.phase_boundaries(n0_12, inv_a_min=-0.22, inv_a_max=-0.01, n_scan=75)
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

    # ----------------------------------------------------------------------
    # 5. Render 2x2 publication figure (with nested 1x3 in panel (b))
    # ----------------------------------------------------------------------
    with plotting.style():
        fig = plt.figure(figsize=(10.2, 7.6))
        gs = GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.32)

        # Panel (a): Fig. 9 U=0 Landau landscape
        ax_a = fig.add_subplot(gs[0, 0])
        cmap_9 = plt.cm.cool(np.linspace(0.05, 0.95, len(a_list_9)))
        for col, aeff in zip(cmap_9, a_list_9):
            E_coh, E_g = fig9_curves[aeff]
            ax_a.plot(x_9, E_coh, color=col, ls="--", lw=1.0, alpha=0.8)
            ax_a.plot(x_9, E_g, color=col, ls="-", lw=1.4, label=rf"$a_{{\mathrm{{eff}}}}\sigma_g^{{-1/2}} = {int(aeff)}$")
        ax_a.set_xlim(0.0, 0.85)
        ax_a.set_ylim(-3.0, 3.0)
        ax_a.set_xlabel(r"$\phi \sqrt{S_0}$")
        ax_a.set_ylabel(r"$E\,\mu_r n_0^{-2/3}$")
        ax_a.set_title(r"(a) $U = 0$ Landau landscape (2306 Fig. 9)")
        ax_a.legend(loc="upper right", fontsize=7.2)

        # Panel (b): Fig. 10 nested 1x3 repulsion-stabilized landscapes with clean header & colorbar
        gs_b_outer = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[0.10, 0.90], hspace=0.42)
        ax_cb10 = fig.add_subplot(gs_b_outer[0, 0])
        gs_b = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_b_outer[1, 0], wspace=0.14)
        cmap_10 = plt.cm.cool_r
        norm_10 = plt.Normalize(vmin=-15.5, vmax=-8.0)
        sm_10 = plt.cm.ScalarMappable(cmap=cmap_10, norm=norm_10)
        sm_10.set_array([])
        cb_10 = fig.colorbar(sm_10, cax=ax_cb10, orientation="horizontal")
        cb_10.ax.xaxis.set_ticks_position("bottom")
        cb_10.set_ticks([-15, -13, -11, -9])
        cb_10.ax.tick_params(labelsize=7.2, pad=1)
        ax_cb10.set_title(r"(b) Finite-repulsion Landau landscapes ($L_U = 4.5\sqrt{\sigma_g}$, color: $a_{\mathrm{eff}}\sigma_g^{-1/2}$)", fontsize=9.2, loc="left", pad=4)

        sub_titles = [r"$a_B/L_U=0.7$ (1st-order)", r"$a_B/L_U=0.9$ (critical)", r"$a_B/L_U=1.1$ (crossover)"]
        for idx_p, ((ab_val, _, xmax), stitle) in enumerate(zip(ab_list_10, sub_titles)):
            ax_p = fig.add_subplot(gs_b[0, idx_p])
            _, _, xs, curves, _ = fig10_data[ab_val]
            for aeff, Eval in curves:
                ax_p.plot(xs, Eval, color=cmap_10(norm_10(aeff)), lw=0.95)
            ax_p.set_xlim(0.0, xmax)
            ax_p.set_ylim(-5.2, 3.2)
            ax_p.set_xlabel(r"$\phi\sqrt{S_0}$", fontsize=8)
            ax_p.set_title(stitle, fontsize=7.4, loc="left", pad=3)
            if idx_p == 0:
                ax_p.set_ylabel(r"$E\,\mu_r n_0^{-2/3}$", fontsize=8.5)
            else:
                plt.setp(ax_p.get_yticklabels(), visible=False)

        # Panel (c): Fig. 11 (a_B/L_U, sqrt(sigma_g)/a_eff) phase diagram
        ax_c = fig.add_subplot(gs[1, 0])
        ax_c.set_facecolor("#D6D9DC")
        AB11, IA11 = np.meshgrid(ab_grid_11, inva_grid_11)
        valid_mask = np.isfinite(E_map_11) & (E_map_11 > 0.0)
        E_plot = np.where(valid_mask, np.clip(E_map_11, 2e-4, 2.0), np.nan)
        pcm = ax_c.pcolormesh(AB11, IA11, E_plot, shading="auto", cmap="viridis", norm=LogNorm(vmin=3e-4, vmax=1.5))
        fo_mask = np.isfinite(inv_a_inst)
        ax_c.plot(ab_grid_11[fo_mask], inv_a_1st[fo_mask], color="white", ls=":", lw=1.7, label="1st-order transition")
        ax_c.plot(ab_grid_11[fo_mask], inv_a_inst[fo_mask], color="#E11D48", ls="-", lw=1.7, label="polaronic instability")
        ax_c.scatter([cp_11["aB_over_LU_crit"]], [cp_11["inv_a_crit"]], color="white", edgecolor=plotting.INK, marker="s", s=44, zorder=6)
        ax_c.text(cp_11["aB_over_LU_crit"] + 0.05, cp_11["inv_a_crit"] + 0.006, "crit. point", color="white", fontsize=8)
        ax_c.text(0.88, -0.185, "polaron", color="white", fontsize=9)
        ax_c.text(0.22, -0.095, "cluster", color=plotting.INK, fontsize=9)
        ax_c.set_xlim(0.02, 1.50)
        ax_c.set_ylim(-0.05, -0.22)  # Inverted y-axis matching 2306 Fig. 11!
        ax_c.set_xlabel(r"$a_B / L_U$")
        ax_c.set_ylabel(r"$\sigma_g^{1/2} a_{\mathrm{eff}}^{-1}$")
        ax_c.set_title(r"(c) Strong-coupling phase diagram (2306 Fig. 11)")
        cbar_c = fig.colorbar(pcm, ax=ax_c, pad=0.02, aspect=22)
        cbar_c.set_label(r"$|E|\ (M^{-1}\sigma_g^{-1})$", fontsize=8)
        ax_c.legend(loc="upper right", fontsize=7.2, labelcolor="white", facecolor="none")

        # Panel (d): Fig. 12 (a_B/L_U, M/m) stability diagram
        ax_d = fig.add_subplot(gs[1, 1])
        AB12, MM12 = np.meshgrid(ab_grid_12, mass_grid)
        pcm_d = ax_d.pcolormesh(AB12, MM12, inva_c_map, shading="auto", cmap="Reds_r", vmin=-0.12, vmax=-0.035)
        ax_d.plot(ab_crit_boundary, mass_grid, color=plotting.INK, ls="--", lw=1.7, label="critical boundary (2nd order)")
        ax_d.set_yscale("log")
        ax_d.set_xlim(0.04, 1.65)
        ax_d.set_ylim(0.017, 1.8)
        ax_d.set_xlabel(r"$a_B / L_U$")
        ax_d.set_ylabel(r"$M / m$")
        ax_d.set_title(r"(d) Impurity-mass stability diagram (2306 Fig. 12)")
        ax_d.text(0.82, 0.45, "crossover regime", fontsize=9, color=plotting.INK)
        ax_d.text(0.10, 0.030, "instability regime\n(first order)", fontsize=8.5, color="white")
        cbar_d = fig.colorbar(pcm_d, ax=ax_d, pad=0.02, aspect=22)
        cbar_d.set_label(r"$\sigma_g^{1/2} / a_c$", fontsize=8)

        plotting.savepdf(fig, OUT / "fig4_beyond_bogoliubov_phase.pdf")
        plt.close(fig)

    print(f"Saved fig4_beyond_bogoliubov_phase.pdf + CSV in {time.perf_counter() - t0:.2f} s total.")


if __name__ == "__main__":
    main()
