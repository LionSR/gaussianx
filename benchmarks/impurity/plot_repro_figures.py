r"""Plot clean standalone 1-to-1 gaussianx reproductions of Shi, Demler & Cirac (1707.05902) Figs. 8–11.

Reads the computed ``N_b = 200`` CSVs in ``benchmarks/impurity/`` (and evaluates the two 1D
``Delta`` slices for Fig. 9 squeezing $S_X(k, \alpha)$) to render standalone figures in
``gaussianx.plotting.style()`` matching Figs. 8, 9, 10(b–d), and 11(a–f) of arXiv:1707.05902.
"""

from __future__ import annotations

from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaussianx import plotting
from gaussianx.models import impurity as sb

ROOT = Path(__file__).resolve().parent


def _plot_fig8(eq: pd.DataFrame) -> None:
    """Fig. 8(a–d): Spin-boson phase diagram (E, m_x, m_x cuts, N_perp) on [0, 1]^2."""
    sub = eq[(eq["alpha"] <= 1.0 + 1e-9) & (eq["Delta"] <= 1.0 + 1e-9)].copy()
    # Grid for contours: exclude the extra Delta=0.01 cut row so spacing is uniform 0.05
    grid = sub[np.abs(sub["Delta"] - 0.01) > 1e-6].sort_values(["Delta", "alpha"])
    alphas = np.sort(grid["alpha"].unique())
    deltas = np.sort(grid["Delta"].unique())
    A, D = np.meshgrid(alphas, deltas)

    E = grid["E"].to_numpy().reshape(len(deltas), len(alphas))
    mx = grid["mx"].to_numpy().reshape(len(deltas), len(alphas))
    nperp = grid["N_perp"].to_numpy().reshape(len(deltas), len(alphas)) * 1e2

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.0))

    # (a) Ground-state energy E_GS
    cf_a = axes[0, 0].contourf(A, D, E, levels=12, cmap="viridis")
    axes[0, 0].contour(A, D, E, levels=12, colors=plotting.INK, linewidths=0.35, alpha=0.55)
    cb_a = fig.colorbar(cf_a, ax=axes[0, 0], pad=0.03, shrink=0.95)
    cb_a.set_label(r"$E_{\mathrm{GS}}/\omega_c$")
    axes[0, 0].set(title=r"(a) Ground-state energy $E_{\mathrm{GS}}$", xlabel=r"$\alpha$", ylabel=r"$\Delta/\omega_c$")

    # (b) Magnetization m_x
    cf_b = axes[0, 1].contourf(A, D, mx, levels=np.linspace(0.0, 1.0, 11), cmap="viridis")
    axes[0, 1].contour(A, D, mx, levels=np.linspace(0.0, 1.0, 11), colors=plotting.INK, linewidths=0.35, alpha=0.55)
    cb_b = fig.colorbar(cf_b, ax=axes[0, 1], pad=0.03, shrink=0.95)
    cb_b.set_label(r"$m_x$")
    axes[0, 1].set(title=r"(b) Magnetization $m_x$", xlabel=r"$\alpha$", ylabel=r"$\Delta/\omega_c$")

    # (c) Cuts at Delta = 1, 0.1, 0.01
    cut_specs = [
        (1.0, r"$\Delta = 1$", plotting.TEAL, "-."),
        (0.1, r"$\Delta = 0.1$", plotting.RUST, "--"),
        (0.01, r"$\Delta = 0.01$", plotting.BLUE, "-"),
    ]
    for delta_val, label, color, ls in cut_specs:
        c = sub[np.abs(sub["Delta"] - delta_val) < 1e-6].sort_values("alpha")
        axes[1, 0].semilogy(c["alpha"], c["mx"], color=color, linestyle=ls, label=label)
    axes[1, 0].set(
        title=r"(c) Magnetization cuts",
        xlabel=r"$\alpha$",
        ylabel=r"$m_x$",
        xlim=(0.0, 1.0),
        ylim=(1e-3, 1.15),
    )
    axes[1, 0].legend(loc="lower left")

    # (d) Projection norm N_perp * 1e2
    cf_d = axes[1, 1].contourf(A, D, nperp, levels=np.linspace(0.0, 1.55, 11), cmap="viridis")
    axes[1, 1].contour(A, D, nperp, levels=np.linspace(0.0, 1.55, 11), colors=plotting.INK, linewidths=0.35, alpha=0.55)
    cb_d = fig.colorbar(cf_d, ax=axes[1, 1], pad=0.03, shrink=0.95)
    cb_d.set_label(r"$\mathcal{N}_\perp \times 10^2$")
    axes[1, 1].set(title=r"(d) Projection error $\mathcal{N}_\perp$", xlabel=r"$\alpha$", ylabel=r"$\Delta/\omega_c$")

    for ax in (axes[0, 0], axes[0, 1], axes[1, 1]):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
    axes[1, 0].set_xticks([0.0, 0.5, 1.0])

    plotting.savefig(fig, ROOT / "fig8_spin_boson.pdf")
    plt.close(fig)


def _plot_fig9() -> None:
    """Fig. 9(a–b): Phonon squeezing parameter S_X(k, alpha) for Delta = 0.01 and 0.1."""
    N = 200
    alphas = np.linspace(0.0, 1.0, 21)
    k_vals = np.arange(1, 21) / N

    @jax.jit
    def solve_sx(model, seed):
        found = sb.stationary(*model, seed)
        E, _, _, sx = sb.observables(found.value, *model)
        return found, E, sx

    surfaces = []
    for delta in (0.01, 0.1):
        rows = []
        for alpha in alphas:
            k_arr, g_arr = sb.ohmic(N, float(alpha))
            model = (k_arr, g_arr, float(delta))
            found0, e0, sx0 = solve_sx(model, 0.0 * k_arr)
            found1, e1, sx1 = solve_sx(model, g_arr / k_arr)
            found0.checked()
            found1.checked()
            sx = np.asarray(sx0 if float(e0) <= float(e1) else sx1)
            rows.append(sx[:20])
        surfaces.append(np.asarray(rows))  # shape (len(alphas), 20)

    A, K = np.meshgrid(alphas, k_vals, indexing="ij")
    fig = plt.figure(figsize=(8.2, 3.6))
    for idx, (delta, Z, title, zmax) in enumerate(
        [
            (0.01, surfaces[0], r"(a) $\Delta = 0.01$", 0.07),
            (0.1, surfaces[1], r"(b) $\Delta = 0.1$", 0.22),
        ],
        start=1,
    ):
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        ax.plot_surface(
            A,
            K,
            Z,
            cmap="viridis",
            edgecolor=plotting.INK,
            linewidth=0.18,
            antialiased=True,
            rstride=1,
            cstride=1,
        )
        ax.view_init(elev=27, azim=-130)
        ax.set_title(title, pad=6)
        ax.set_xlabel(r"$\alpha$", labelpad=4)
        ax.set_ylabel(r"$k/\omega_c$", labelpad=5)
        ax.set_zlabel(r"$S_X$", labelpad=4)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 0.1)
        ax.set_zlim(0.0, zmax)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.05, 0.1])
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
    plotting.savefig(fig, ROOT / "fig9_squeezing.pdf")
    plt.close(fig)


@jax.enable_x64()
def main() -> None:
    eq = pd.read_csv(ROOT / "equilibrium.csv")
    kondo = pd.read_csv(ROOT / "kondo.csv")
    traces = pd.read_csv(ROOT / "quench" / "traces.csv")
    dens_dir = ROOT / "quench" / "density"

    with plotting.style():
        _plot_fig8(eq)
        _plot_fig9()

        # --- Fig. 10(b-d): Conditional Kondo spin-density clouds ---
        fig10, axes = plt.subplots(1, 3, figsize=(8.2, 2.55))
        panels = [
            ("Jperp0.1_Jpar0.2", r"(b) $J_\perp=0.1,\; J_\parallel=0.2$", plotting.BLUE),
            ("Jperp0.1_Jpar-0.2", r"(c) $J_\perp=0.1,\; J_\parallel=-0.2$", plotting.RUST),
            ("Jperp1_Jpar-0.2", r"(d) $J_\perp=1.0,\; J_\parallel=-0.2$", plotting.TEAL),
        ]
        r = kondo["radius"].to_numpy()
        for ax, (col, title, color) in zip(axes, panels):
            ax.axhline(0.0, color=plotting.GRAY, linewidth=0.5, linestyle=":")
            ax.plot(r, kondo[col].to_numpy(), color=color)
            ax.set_title(title)
            ax.set_xlabel(r"radius $r$")
            ax.set_xlim(0.0, 60.0)
        axes[0].set_ylabel(r"$\rho^+_{\mathrm{spin}}(r)$")
        plotting.savefig(fig10, ROOT / "fig10_kondo_clouds.pdf")
        plt.close(fig10)

        # --- Fig. 11(a-f): Spin-boson quenches (top) and space-time Kondo clouds (bottom) ---
        fig11, axes11 = plt.subplots(2, 3, figsize=(8.6, 5.2))
        sb_cases = [
            ("sb_alpha0.1_Delta0.01", r"(a) $\alpha=0.1,\; \Delta=0.01$"),
            ("sb_alpha0.5_Delta0.01", r"(b) $\alpha=0.5,\; \Delta=0.01$"),
            ("sb_alpha1_Delta0.01", r"(c) $\alpha=1.0,\; \Delta=0.01$"),
        ]
        for ax, (case, title) in zip(axes11[0], sb_cases):
            sub = traces[(traces["case"] == case) & (traces["t"] > 0) & (traces["t"] <= 30.0)]
            ax.semilogy(sub["t"], sub["mx"], color=plotting.BLUE, label=r"$m_x(t)$")
            ax.semilogy(sub["t"], sub["N_perp"], color=plotting.RUST, label=r"$\mathcal{N}_\perp(t)$")
            ax.semilogy(
                sub["t"],
                sub["N_perp"] / 0.01,
                color=plotting.GRAY,
                linestyle="--",
                label=r"$\mathcal{N}_\perp/\Delta$",
            )
            ax.set_title(title)
            ax.set_xlabel(r"$t$")
            ax.set_xlim(0.0, 30.0)
            ax.set_ylim(1e-9, 2.0)
        axes11[0, 0].set_ylabel(r"$m_x(t),\; \mathcal{N}_\perp(t)$")
        axes11[0, 2].legend(loc="lower right")

        dens_specs = [
            ("kondo_Jperp0.1_Jpar0.2_N200_dt0.125.csv", r"(d) $J_\perp=0.1,\; J_\parallel=0.2$", 30.0),
            ("kondo_Jperp0.1_Jpar-0.2_N200_dt0.125.csv", r"(e) $J_\perp=0.1,\; J_\parallel=-0.2$", 30.0),
            ("kondo_Jperp1_Jpar-0.2_N200_dt0.125.csv", r"(f) $J_\perp=1.0,\; J_\parallel=-0.2$", 300.0),
        ]
        sc = plotting.signed_colors()
        for ax, (fname, title, tmax) in zip(axes11[1], dens_specs):
            df_d = pd.read_csv(dens_dir / fname)
            df_d = df_d[df_d["t"] <= tmax + 1e-9]
            t_vals = df_d["t"].to_numpy()
            r_cols = [c for c in df_d.columns if c != "t"]
            r_vals = np.array([float(c) for c in r_cols])
            Z = df_d[r_cols].to_numpy()
            vmax = float(np.max(np.abs(Z)))
            im = ax.pcolormesh(
                r_vals,
                t_vals,
                Z,
                cmap=sc["cmap"],
                vmin=-vmax,
                vmax=vmax,
                shading="auto",
                rasterized=True,
            )
            ax.set_title(title)
            ax.set_xlabel(r"radius $r$")
            ax.set_xlim(0.0, 100.0)
            ax.set_ylim(0.0, tmax)
            cb = fig11.colorbar(im, ax=ax, pad=0.02, shrink=0.92)
            cb.ax.tick_params(labelsize=7)
        axes11[1, 0].set_ylabel(r"$t$")

        plotting.savefig(fig11, ROOT / "fig11_impurity_quench.pdf")
        plt.close(fig11)


if __name__ == "__main__":
    main()
