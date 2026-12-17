"""Plot clean standalone 1-to-1 gaussianx reproductions of Shi, Demler & Cirac (1707.05902) Figs. 12 & 13.

Reads the already computed 10x10 2D Holstein CSV tables (``scan.csv`` and ``maps.csv``)
in ``benchmarks/sublattice/scans/`` and renders standalone 2x2 figures
``fig12_holstein_mu.pdf`` and ``fig13_holstein_maps.pdf`` in ``gaussianx.plotting.style()``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

from gaussianx import plotting

ROOT = Path(__file__).resolve().parent


def _plot_fig12(scan: pd.DataFrame) -> None:
    """Fig. 12(a-d): Delta, n_sigma, and rho_s vs mu for g/omega_0 = 0.4, 0.5, 0.6, 0.7."""
    low = scan[(scan["L"] == 10) & scan["lowest"]].drop_duplicates(["g", "mu"]).copy()
    low[["Delta_0", "rho_s"]] = low[["Delta_0", "rho_s"]].abs()
    low = low.sort_values(["g", "mu"])

    panels = [
        (
            4.0,
            r"(a) $g = 0.4\,\omega_0$",
            (-5.5, -1.0),
            [-5.0, -4.0, -3.0, -2.0, -1.0],
            (0.0, 1.05),
            [0.0, 0.5, 1.0],
        ),
        (
            5.0,
            r"(b) $g = 0.5\,\omega_0$",
            (-6.3, -3.7),
            [-6.0, -5.0, -4.0],
            (0.0, 2.05),
            [0.0, 1.0, 2.0],
        ),
        (
            6.0,
            r"(c) $g = 0.6\,\omega_0$",
            (-8.0, -6.5),
            [-8.0, -7.5, -7.0, -6.5],
            (0.0, 3.05),
            [0.0, 1.0, 2.0, 3.0],
        ),
        (
            7.0,
            r"(d) $g = 0.7\,\omega_0$",
            (-10.4, -9.2),
            [-10.4, -10.0, -9.6, -9.2],
            (0.0, 3.2),
            [0.0, 1.0, 2.0, 3.0],
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.5))
    for ax, (g_val, title, xlim, xticks, ylim, yticks) in zip(
        axes.ravel(), panels, strict=True
    ):
        sub = low[np.isclose(low["g"], g_val)]
        mu = sub["mu"].to_numpy()
        ax.plot(
            mu,
            sub["Delta_0"].to_numpy(),
            color=plotting.BLUE,
            linestyle="-",
            label=r"$\Delta$",
        )
        ax.plot(
            mu,
            sub["filling"].to_numpy(),
            color=plotting.RUST,
            linestyle="-.",
            label=r"$n_\sigma$",
        )
        ax.plot(
            mu,
            sub["rho_s"].to_numpy(),
            color=plotting.INK,
            linestyle="--",
            label=r"$\rho_s$",
        )
        ax.set_title(title)
        ax.set_xlabel(r"$\mu$")
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.legend(loc="upper left")

    axes[0, 0].set_ylabel(r"$\Delta,\; n_\sigma,\; \rho_s$")
    axes[1, 0].set_ylabel(r"$\Delta,\; n_\sigma,\; \rho_s$")

    plotting.savepdf(fig, ROOT / "fig12_holstein_mu.pdf")
    plt.close(fig)


def _plot_fig13(maps: pd.DataFrame) -> None:
    """Fig. 13(a-d): Delta_k, phonon displacement x_i, and SC/CDW phonon covariance."""
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.2))

    # (a) Superconducting order parameter Delta_k at mu = -5.3
    part_a = maps[maps["map"] == "Delta_k"].pivot(
        index="y", columns="x", values="value"
    )
    kx, ky = part_a.columns.to_numpy(), part_a.index.to_numpy()
    za = part_a.to_numpy()
    levels_a = np.linspace(float(za.min()), float(za.max()), 13)
    cf_a = axes[0, 0].contourf(kx, ky, za, levels=levels_a, cmap="viridis")
    axes[0, 0].contour(
        kx, ky, za, levels=levels_a, colors=plotting.INK, linewidths=0.3, alpha=0.45
    )
    cb_a = fig.colorbar(cf_a, ax=axes[0, 0], pad=0.03, shrink=0.92)
    cb_a.formatter = FormatStrFormatter("%.4f")
    cb_a.set_ticks([1.8700, 1.8710, 1.8720, 1.8730, 1.8740])
    cb_a.ax.tick_params(labelsize=7.5)
    axes[0, 0].set(
        title=r"(a) $\Delta_k$ (SC, $\mu = -5.3$)",
        xlabel=r"$k_x$",
        ylabel=r"$k_y$",
        aspect="equal",
        xticks=[-2, -1, 0, 1, 2, 3],
        yticks=[-2, -1, 0, 1, 2, 3],
    )

    # (b) Phonon displacement <x_i> in the CDW phase at mu = -5
    part_b = maps[maps["map"] == "d_j"].pivot(index="y", columns="x", values="value")
    zb = part_b.to_numpy()
    im_b = axes[0, 1].imshow(
        zb,
        origin="lower",
        extent=(0.5, 10.5, 0.5, 10.5),
        cmap="viridis",
        aspect="equal",
        interpolation="nearest",
    )
    cb_b = fig.colorbar(im_b, ax=axes[0, 1], pad=0.03, shrink=0.92)
    cb_b.set_ticks([-1.8, -1.4, -1.0, -0.6, -0.2])
    cb_b.ax.tick_params(labelsize=7.5)
    axes[0, 1].set(
        title=r"(b) $\langle x_i \rangle$ (CDW, $\mu = -5$)",
        xlabel="lattice site",
        ylabel="lattice site",
        xlim=(0.5, 10.5),
        ylim=(0.5, 10.5),
        xticks=[2, 4, 6, 8, 10],
        yticks=[2, 4, 6, 8, 10],
    )

    # (c) SC phonon covariance (Gamma_{b,q})_{xx} at mu = -5.3
    part_c = maps[maps["map"] == "X_q SC"].pivot(index="y", columns="x", values="value")
    qx, qy = part_c.columns.to_numpy(), part_c.index.to_numpy()
    zc = part_c.to_numpy()
    levels_c = np.linspace(float(zc.min()), float(zc.max()), 13)
    cf_c = axes[1, 0].contourf(qx, qy, zc, levels=levels_c, cmap="viridis")
    axes[1, 0].contour(
        qx, qy, zc, levels=levels_c, colors=plotting.INK, linewidths=0.3, alpha=0.45
    )
    cb_c = fig.colorbar(cf_c, ax=axes[1, 0], pad=0.03, shrink=0.92)
    cb_c.set_ticks([1.00, 1.01, 1.02, 1.03, 1.04, 1.05])
    cb_c.ax.tick_params(labelsize=7.5)
    axes[1, 0].set(
        title=r"(c) $(\Gamma_{b,q})_{xx}$ (SC, $\mu = -5.3$)",
        xlabel=r"$q_x$",
        ylabel=r"$q_y$",
        aspect="equal",
        xticks=[-2, -1, 0, 1, 2, 3],
        yticks=[-2, -1, 0, 1, 2, 3],
    )

    # (d) CDW phonon covariance (Gamma_{b,q})_{xx} at mu = -5
    part_d = maps[maps["map"] == "X_q CDW"].pivot(
        index="y", columns="x", values="value"
    )
    zd = part_d.to_numpy()
    levels_d = np.linspace(float(zd.min()), float(zd.max()), 13)
    cf_d = axes[1, 1].contourf(qx, qy, zd, levels=levels_d, cmap="viridis")
    axes[1, 1].contour(
        qx, qy, zd, levels=levels_d, colors=plotting.INK, linewidths=0.3, alpha=0.45
    )
    cb_d = fig.colorbar(cf_d, ax=axes[1, 1], pad=0.03, shrink=0.92)
    cb_d.set_ticks([1.00, 1.01, 1.02, 1.03])
    cb_d.ax.tick_params(labelsize=7.5)
    axes[1, 1].set(
        title=r"(d) $(\Gamma_{b,q})_{xx}$ (CDW, $\mu = -5$)",
        xlabel=r"$q_x$",
        ylabel=r"$q_y$",
        aspect="equal",
        xticks=[-2, -1, 0, 1, 2, 3],
        yticks=[-2, -1, 0, 1, 2, 3],
    )

    plotting.savepdf(fig, ROOT / "fig13_holstein_maps.pdf")
    plt.close(fig)


def main() -> None:
    scan = pd.read_csv(ROOT / "scan.csv")
    maps = pd.read_csv(ROOT / "maps.csv")
    with plotting.style():
        _plot_fig12(scan)
        _plot_fig13(maps)


if __name__ == "__main__":
    main()
