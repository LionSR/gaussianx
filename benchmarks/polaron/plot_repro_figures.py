"""Plot clean standalone 1-to-1 VarGaussX reproductions of Shi, Demler & Cirac (1707.05902) Figs. 1–4.

Reads the already computed N=50 LLP polaron CSV datasets in ``benchmarks/polaron/published/``
and ``benchmarks/polaron/clouds.csv`` and renders standalone figures in
``vargaussx.plotting.style()`` matching the panel structure and axis ranges of
Figs. 1, 2, 3, and 4 of arXiv:1707.05902 (no digitized overlay markers).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vargaussx import plotting

ROOT = Path(__file__).resolve().parent
PUB = ROOT / "published"


def _lowest_branch(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.groupby(["model", "g", "k"])["E"].idxmin()
    return df.loc[idx].sort_values(["model", "g", "k"]).reset_index(drop=True)


def _plot_cloud_figure(
    clouds: pd.DataFrame,
    specs: list[tuple[str, float, float, str, tuple[float, float], list[float], str]],
    out_path: Path,
) -> None:
    """Render a standalone 2x2 phonon quadrature + 2D connected covariance figure."""
    xx_cols = [f"xx_{j}" for j in range(-25, 25)]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8))

    for col, (model, g_val, k_val, k_title, ylim, yticks, legend_loc) in enumerate(
        specs
    ):
        sub = clouds[
            (clouds["model"] == model)
            & np.isclose(clouds["g"], g_val)
            & np.isclose(clouds["k"], k_val, atol=1e-4)
        ].sort_values("i")
        if len(sub) != 50:
            raise ValueError(
                f"Expected 50 sites for {model} g={g_val} k={k_val}, found {len(sub)}"
            )

        sites = sub["i"].to_numpy()
        ax_top = axes[0, col]
        ax_top.axhline(0.0, color=plotting.GRAY, linewidth=0.5, linestyle=":")
        ax_top.plot(
            sites,
            sub["x"].to_numpy(),
            color=plotting.BLUE,
            linestyle="-",
            label=r"$\langle x_i \rangle$",
        )
        ax_top.plot(
            sites,
            sub["p"].to_numpy(),
            color=plotting.RUST,
            linestyle="--",
            label=r"$\langle p_i \rangle$",
        )
        top_tag = "a" if col == 0 else "b"
        ax_top.set_title(rf"({top_tag}) {k_title}")
        ax_top.set_xlabel(r"lattice site $i$")
        if col == 0:
            ax_top.set_ylabel("quadrature")
        ax_top.set_xlim(-25, 24)
        ax_top.set_xticks([-20, -10, 0, 10, 20])
        ax_top.set_ylim(*ylim)
        ax_top.set_yticks(yticks)
        ax_top.legend(loc=legend_loc)

        # Connected covariance <delta x_i delta x_j> - delta_{ij} over central [-10, 10]^2
        xx = sub[xx_cols].to_numpy() - np.eye(50)
        core = xx[15:36, 15:36]
        ax_bot = axes[1, col]
        im = ax_bot.imshow(
            core,
            extent=(-10.5, 10.5, -10.5, 10.5),
            origin="lower",
            aspect="equal",
            **plotting.signed_colors(),
        )
        bot_tag = "c" if col == 0 else "d"
        ax_bot.set_title(
            rf"({bot_tag}) $\langle \delta x_i \delta x_j \rangle - \delta_{{ij}}$, {k_title}",
            fontsize=9.5,
        )
        ax_bot.set_xlabel(r"lattice site $j$")
        ax_bot.set_ylabel(r"lattice site $i$")
        ax_bot.set_xticks([-10, -5, 0, 5, 10])
        ax_bot.set_yticks([-10, -5, 0, 5, 10])
        cb = fig.colorbar(im, ax=ax_bot, pad=0.03, shrink=0.90)
        cb.ax.tick_params(labelsize=7.5)
        cb.locator = plt.MaxNLocator(nbins=5)
        cb.update_ticks()

    plotting.savepdf(fig, out_path)
    plt.close(fig)


def main() -> None:
    bands = _lowest_branch(pd.read_csv(PUB / "bands_N50.csv"))
    coupling = pd.read_csv(PUB / "coupling_N50.csv")
    coupling = (
        coupling.loc[coupling.groupby(["model", "g"])["E"].idxmin()]
        .sort_values("g")
        .reset_index(drop=True)
    )
    clouds = pd.read_csv(ROOT / "clouds.csv")

    g_styles = [
        (0.5, plotting.BLUE, "-", None, r"$g=0.5$"),
        (1.0, plotting.RUST, "-", "^", r"$g=1.0$"),
        (1.5, plotting.INK, "-", "o", r"$g=1.5$"),
        (2.0, plotting.TEAL, "-", "s", r"$g=2.0$"),
    ]

    with plotting.style():
        # --- Fig. 1: 2x2 Holstein polaron dispersion, residue, and coupling crossover ---
        fig1, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
        hol = bands[bands["model"] == "Holstein"]

        for g_val, col, ls, mk, lbl in g_styles:
            sub = hol[np.isclose(hol["g"], g_val)]
            kw = dict(color=col, linestyle=ls, label=lbl, markevery=2 if mk else None)
            if mk:
                kw.update(
                    marker=mk,
                    markersize=3.4,
                    markerfacecolor="white",
                    markeredgewidth=0.9,
                )
            axes[0, 0].plot(sub["k"], sub["E"], **kw)
            axes[0, 1].plot(sub["k"], sub["Z"], **kw)

        axes[0, 0].set_title(r"(a) Holstein dispersion $E_k$")
        axes[0, 0].set_xlabel(r"$k$")
        axes[0, 0].set_ylabel(r"$E_k$")
        axes[0, 0].set_xlim(0.0, np.pi)
        axes[0, 0].set_ylim(-10.0, 0.0)
        axes[0, 0].legend(
            loc="center right", bbox_to_anchor=(0.99, 0.37), ncol=2, columnspacing=0.9
        )

        axes[0, 1].set_title(r"(b) Quasiparticle residue $Z_k$")
        axes[0, 1].set_xlabel(r"$k$")
        axes[0, 1].set_ylabel(r"$Z_k$")
        axes[0, 1].set_xlim(0.0, np.pi)
        axes[0, 1].set_ylim(0.0, 1.0)
        axes[0, 1].legend(loc="upper right")

        c_hol = coupling[coupling["model"] == "Holstein"]
        lam = (
            c_hol["g"].to_numpy() ** 2
        ) / 0.5  # g^2 / (omega_0 * t_0), omega_0 = 0.5, t_0 = 1
        axes[1, 0].plot(lam, c_hol["E"], color=plotting.BLUE)
        axes[1, 0].set_title(r"(c) Ground-state energy $E_0$")
        axes[1, 0].set_xlabel(r"$g^2 / (\omega_0 t_0)$")
        axes[1, 0].set_ylabel(r"$E_0$")
        axes[1, 0].set_xlim(0.0, 8.0)
        axes[1, 0].set_ylim(-8.0, -2.0)

        axes[1, 1].plot(lam, c_hol["Z"], color=plotting.BLUE)
        axes[1, 1].set_title(r"(d) Ground-state residue $Z_0$")
        axes[1, 1].set_xlabel(r"$g^2 / (\omega_0 t_0)$")
        axes[1, 1].set_ylabel(r"$Z_0$")
        axes[1, 1].set_xlim(0.0, 8.0)
        axes[1, 1].set_ylim(0.0, 1.0)

        plotting.savepdf(fig1, ROOT / "fig1_holstein.pdf")
        plt.close(fig1)

        # --- Fig. 3: 1x2 SSH polaron dispersion and residue ---
        fig3, axes3 = plt.subplots(1, 2, figsize=(7.2, 3.0))
        ssh = bands[bands["model"] == "SSH"]

        for g_val, col, ls, mk, lbl in g_styles:
            sub = ssh[np.isclose(ssh["g"], g_val)]
            kw = dict(color=col, linestyle=ls, label=lbl, markevery=2 if mk else None)
            if mk:
                kw.update(
                    marker=mk,
                    markersize=3.4,
                    markerfacecolor="white",
                    markeredgewidth=0.9,
                )
            axes3[0].plot(sub["k"], sub["E"], **kw)
            axes3[1].plot(sub["k"], sub["Z"], **kw)

        axes3[0].set_title(r"(a) SSH dispersion $E_k$")
        axes3[0].set_xlabel(r"$k$")
        axes3[0].set_ylabel(r"$E_k$")
        axes3[0].set_xlim(0.0, np.pi)
        axes3[0].set_ylim(-10.0, 0.0)

        axes3[1].set_title(r"(b) Quasiparticle residue $Z_k$")
        axes3[1].set_xlabel(r"$k$")
        axes3[1].set_ylabel(r"$Z_k$")
        axes3[1].set_xlim(0.0, np.pi)
        axes3[1].set_ylim(0.0, 1.0)
        axes3[1].legend(loc="upper right")

        plotting.savepdf(fig3, ROOT / "fig3_ssh.pdf")
        plt.close(fig3)

        # --- Fig. 2: 2x2 Holstein polaron phonon cloud (g = 1; k = 0 and k = pi/2) ---
        _plot_cloud_figure(
            clouds,
            specs=[
                (
                    "Holstein",
                    1.0,
                    0.0,
                    r"$k = 0$",
                    (-2.0, 0.5),
                    [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5],
                    "center right",
                ),
                (
                    "Holstein",
                    1.0,
                    np.pi / 2,
                    r"$k = \pi/2$",
                    (-3.0, 1.0),
                    [-3.0, -2.0, -1.0, 0.0, 1.0],
                    "center right",
                ),
            ],
            out_path=ROOT / "fig2_holstein_cloud.pdf",
        )

        # --- Fig. 4: 2x2 SSH polaron phonon cloud (g = 0.5, k = 0 and g = 1, k = 0.88) ---
        _plot_cloud_figure(
            clouds,
            specs=[
                (
                    "SSH",
                    0.5,
                    0.0,
                    r"$g = 0.5,\; k = 0$",
                    (-0.75, 0.75),
                    [-0.5, 0.0, 0.5],
                    "upper right",
                ),
                (
                    "SSH",
                    1.0,
                    0.88,
                    r"$g = 1,\; k = 0.88$",
                    (-1.05, 1.05),
                    [-1.0, -0.5, 0.0, 0.5, 1.0],
                    "upper right",
                ),
            ],
            out_path=ROOT / "fig4_ssh_cloud.pdf",
        )


if __name__ == "__main__":
    main()
