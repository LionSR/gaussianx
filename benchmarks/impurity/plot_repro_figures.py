"""Plot clean standalone 1-to-1 FlowNGS reproductions of Shi, Demler & Cirac (1707.05902) Figs. 10 & 11.

Reads the already computed N_b=200 CSVs in ``benchmarks/impurity/`` and renders standalone
figures in ``flowngs.plotting.style()`` matching Figs. 10(b-d) and 11(a-f) of arXiv:1707.05902.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from flowngs import plotting

ROOT = Path(__file__).resolve().parent


def main() -> None:
    kondo = pd.read_csv(ROOT / "kondo.csv")
    traces = pd.read_csv(ROOT / "quench" / "traces.csv")
    dens_dir = ROOT / "quench" / "density"

    with plotting.style():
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
        plotting.savepdf(fig10, ROOT / "fig10_kondo_clouds.pdf")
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

        plotting.savepdf(fig11, ROOT / "fig11_impurity_quench.pdf")
        plt.close(fig11)


if __name__ == "__main__":
    main()
