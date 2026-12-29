"""Figs. 2, 3, 5 and S3 of `arXiv:2004.07797` from the tables in `data/`.

All panels have the places, limits, symbols and colors of the published ones.
"""

from pathlib import Path

import matplotlib.axes
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap

from digitize_2004_07797 import BLUE, GREEN, PANELS, RED, STEEL, TEAL
from gaussianx import plotting
from gaussianx.experiment.digitize import Axes

FRAMES = {name: panel.axes for name, panel in PANELS.items()} | {  # These three are bitmaps in the published files.
    "3a inset": Axes((484.35, 815.9), (59.1, 257.35), (-1, 1), (1.1, 0)),
    "S3c": Axes((315.972, 739.604), (580.244, 940.599), (-5.5, 5.5), (-5.5, 5.5)),
    "S3c color bar": Axes((750.329, 771.778), (580.244, 940.599), (0, 1), (-15, 0)),
}

PEACH, LILAC, MINT, SHADE = (0.992, 0.753, 0.525), (0.745, 0.682, 0.831), (0.6, 0.83, 0.78), (0.45, 0.48, 0.48)
COBALT, SCARLET = (0.22, 0.32, 0.64), (0.93, 0.13, 0.14)  # the CMYK colors of Fig. 3(c)

SMALL = {"fontsize": 6.5, "labelspacing": 0.25, "handlelength": 1.2, "borderaxespad": 0.2}  # legends

Curves = dict[tuple[str, str], np.ndarray]


class Page:
    """Figure with the part of a published page that starts at (left, top) and has the given size, in points."""

    def __init__(self, left: float, top: float, width: float, height: float):
        self.box = left, top, width, height
        self.fig = plt.figure(figsize=(5.2, 5.2 * height / width), layout="none")

    def panel(self, name: str, **settings) -> matplotlib.axes.Axes:
        x, y, xlim, ylim = FRAMES[name]
        left, top, width, height = self.box
        place = (x[0] - left) / width, 1 - (y[1] - top) / height, np.ptp(x) / width, np.ptp(y) / height
        ax = self.fig.add_axes(place, xlim=xlim, ylim=sorted(ylim), **settings)
        plotting.box_axes(ax)
        if "inset" in name:
            ax.tick_params(labelsize=6.5)
        return ax


def color(panel: str, curve: str) -> tuple[float, ...]:
    return PANELS[panel].curves[curve][0]


def guide(x: np.ndarray, y: np.ndarray, power: int) -> np.ndarray:
    """Least-squares fit a + b x^power."""
    slope, constant = np.polyfit(x**power, y, 1)
    return constant + slope * x**power


def relaxation(curves: Curves) -> plt.Figure:
    """Fig. 2: density around the dephased site at several times, and its decay to the steady state at this site."""
    page = Page(175, 195, 705, 680)
    ax = page.panel("2a", xlabel="$x$", ylabel="$n_x$", yticks=[0.15, 0.2, 0.25])
    for time in ("2", "10", "25", "50"):
        look = {"color": color("2a", time), "mfc": "none", "ms": 2.6, "mew": 0.7, "lw": 0.8}
        ax.plot(*curves["2a", time], "o-", **look, label=f"$t = {time}$")
    ax.legend(loc="lower left", bbox_to_anchor=(0.06, 0.02))
    ax.text(-0.11, 0.97, "(a)", transform=ax.transAxes)

    inset = page.panel("2a inset", xticks=[40, 80, 120, 160, 200], yticks=[0.229, 0.23, 0.231])
    x, density = curves["2a inset", "steady state"]
    inset.plot(x, density, "o-", color="black", mfc=STEEL, ms=2, mew=0.4, lw=0.5)
    lowest = (x % 4 == 1) & (x > 57)  # the minima of the Friedel oscillation, whose period is 4 sites
    inset.plot(x[lowest], guide(x[lowest], density[lowest], -1), color="red")
    inset.text(0.5, 0.86, "NESS", ha="center", transform=inset.transAxes)
    inset.text(160, 0.2296, "$x^{-1}$ fit")

    ax = page.panel("2b", xlabel=r"$\log\,t$", ylabel=r"$\log(n_0 - n_0^\infty)$", yticks=range(-10, 0, 2))
    log_time, log_excess = curves["2b", "1"]
    ax.plot(log_time, log_excess, color=color("2b", "1"))
    late, ends = log_time > 4, np.array([2.3, 5.5])
    ax.plot(ends, np.mean(log_excess[late] + 2 * log_time[late]) - 2 * ends, "--", color="red", lw=0.8)
    ax.text(2.7, -3.7, "$t^{-2}$ fit")
    ax.text(-0.27, 1.08, "(b)", transform=ax.transAxes)
    ax.set_title(r"$\mathbf{I}$", loc="center")

    ax = page.panel("2c", xlabel="$t$", ylabel=r"$10^5\,(n_0 - n_0^\infty)$", xticks=[50, 100, 150, 200])
    ax.set_yticks(np.arange(5) * 1e-5, range(5))
    t, excess = curves["2c", "15"]
    ax.plot(t, excess, color=TEAL)
    ax.plot(t[t > 60], guide(t[t > 60], excess[t > 60], -2), "--", color=TEAL, lw=0.8, label="$t^{-2}$ fit")
    ax.legend(loc="lower right", bbox_to_anchor=(0.95, 0.07))
    ax.text(-0.24, 0.96, "(c)", transform=ax.transAxes)
    ax.set_title(r"$\mathbf{II}$", loc="center")
    inset = page.panel("2c inset", xlabel="$t$", ylabel=r"$\log(n_0 - n_0^\infty)$", xticks=range(5, 30, 5))
    inset.set_yticks(range(-10, 0, 2))
    for gamma in ("15", "30", "45"):
        inset.plot(*curves["2c inset", gamma], color=color("2c inset", gamma), label=rf"$\gamma = {gamma}$")
    inset.legend(loc="lower left", **SMALL)
    return page.fig


def steady_state(curves: Curves) -> plt.Figure:
    """Fig. 3: fraction of fermions outside the Fermi sea, density and local density of states at the dephased site."""
    page = Page(165, 30, 705, 785)
    ax = page.panel("3a", xlabel=r"Heater strength $\gamma$, in $J$", ylabel="$f$", xticks=range(0, 50, 10))
    ax.set_yticks([0, 0.05, 0.1, 0.15])
    for N, marker, ms in (("250", "x", 3.6), ("500", "d", 5), ("1000", "o", 4.6)):
        look = {"color": color("3a", N), "mfc": "none", "ms": ms, "ls": "none"}
        ax.plot(*curves["3a", N], marker, **look, label=f"$N = {N}$", clip_on=False)
    ax.axvline(2, color="black", lw=0.7, ls=(0, (7, 3)))
    ax.legend(loc="lower left", bbox_to_anchor=(0.07, 0.03))
    ax.text(0, 0.206, r"$\mathbf{I}$", ha="center", va="center")
    ax.text(12.5, 0.206, r"$\mathbf{II}$", ha="center", va="center")
    ax.text(-0.11, 0.96, "(a)", transform=ax.transAxes)

    inset = page.panel("3a inset", xlabel=r"$k/\pi$", ylabel="$n_k$", xticks=[-1, -0.5, 0, 0.5, 1], yticks=[0, 0.5, 1])
    k, occupation = curves["3a inset", "1"]
    sea = (np.abs(k) < 0.25).astype(float)
    inset.fill_between(k, sea, occupation, color=SHADE, lw=0)
    inset.plot(k, sea, "--", color=STEEL, lw=0.9, label="$t = 0$", clip_on=False)
    inset.plot(k, occupation, color=RED, label="$t = 239$")
    inset.legend(loc="center left", bbox_to_anchor=(0, 0.6), **SMALL)
    curved = {"arrowstyle": "-|>", "connectionstyle": "arc3,rad=-0.25", "color": "black", "lw": 0.7}
    inset.annotate("", (0.53, 0.09), (0.28, 0.87), arrowprops=curved)
    inset.text(0.55, 0.62, "$f$")

    ax = page.panel("3b", xlabel=r"$\gamma$", ylabel="$n_0$", xticks=[0, 20, 40], yticks=[0.1, 0.15, 0.2, 0.25])
    ax.plot(*curves["3b", "infinite chain"], color="black")
    ax.plot(*curves["3b", "ring"], "d", color=TEAL, mfc=MINT, ms=4, mew=0.5)
    ax.text(-0.33, 0.98, "(b)", transform=ax.transAxes)

    ax = page.panel("3c", xlabel=r"$\omega$", ylabel=r"$\nu_0$", xticks=[-5, 0, 5], yticks=[0, 0.2, 0.4, 0.6])
    ax.plot(*curves["3c", "0"], "--", color=COBALT, lw=0.9, label=r"$\gamma = 0$")
    ax.plot(*curves["3c", "1"], color=SCARLET, label=r"$\gamma = 1$")
    ax.legend(loc="upper right", **SMALL)
    ax.text(-0.2, 0.98, "(c)", transform=ax.transAxes)
    return page.fig


def correlations(curves: Curves) -> plt.Figure:
    """Fig. 5: single realizations of the noise, and density correlations across the dephased site."""
    page = Page(175, 0, 705, 880)
    ax = page.panel("5a", ylabel=r"$n_{0,\xi} - n_0$", yticks=[-0.2, 0, 0.2, 0.4])
    for number, dashes, shade in (("1", "-", RED), ("2", "--", GREEN), ("3", "-.", STEEL)):
        ax.plot(*curves["5a", number], dashes, color=shade, lw=0.8)
    ax.tick_params(labelbottom=False)
    ax.text(-0.19, 0.93, "(a)", transform=ax.transAxes)

    ax = page.panel("5b", xlabel="$t$", yticks=[0, 0.2, 0.4, 0.6])
    ax.plot(*curves["5b", "1"], "d", color=BLUE, mfc=PEACH, ms=2.6, mew=0.5, clip_on=False)
    words = r"$[\Delta_{\mathrm{LR}} - \Delta_{\mathrm{LR}}^{\mathrm{GS}}]\,/\,\Delta_{\mathrm{LR}}$"
    ax.text(0.47, 0.68, words, ha="center", transform=ax.transAxes, fontsize=10)
    ax.text(-0.19, 0.95, "(b)", transform=ax.transAxes)

    gammas = [0, 2, 4, 6]
    ax = page.panel("5c", xlabel=r"$\gamma$", ylabel=r"$10\,\Delta_{\mathrm{LR}}$", xticks=gammas)
    ax.set_yticks([-0.16, -0.12, -0.08], ["$-1.6$", "$-1.2$", "$-0.8$"])
    ax.plot(*curves["5c", "LR"], "d-", color=BLUE, mfc=PEACH, ms=4.5, lw=0.5, mew=0.6)
    ax.text(-0.3, 1.13, "(c)", transform=ax.transAxes)

    ax = page.panel("5d", xlabel=r"$\gamma$", ylabel=r"$\Delta$", xticks=gammas, yticks=[0.8, 1, 1.2, 1.4])
    ax.plot(*curves["5d", "total"], "s-", color=BLUE, mfc=LILAC, ms=3.6, lw=0.5, mew=0.6)
    ax.plot(*curves["5d", "Fermi sea"], color="black", lw=0.7, ls=(0, (7, 3)))
    ax.text(-0.15, 0.94, "(d)", transform=ax.transAxes)
    inset = page.panel("5d inset", xlabel="$T$", ylabel=r"$\Delta$", xticks=[0, 0.4, 0.8], yticks=[0.8, 1, 1.2, 1.4])
    inset.plot(*curves["5d inset", "thermal"], "s", color=BLUE, mfc=LILAC, ms=1.8, mew=0.4)
    return page.fig


def convergence(curves: Curves) -> plt.Figure:
    """Fig. S3: averages over realizations of the noise for 20 sites, and the exact non-Gaussian correlations."""
    page = Page(180, 275, 720, 740)
    looks = {"1e4": ("o", (0, 0, 1), (0.22, 0.424, 0.69)), "1e5": ("s", BLUE, (0.498, 0.788, 0.498))}
    looks["1e6"] = "d", color("S3a", "1e6"), LILAC
    ax = page.panel("S3a", xlabel="$t$", ylabel=r"$10^3\,(\langle n_0\rangle_\xi - n_0)$")
    ax.set_yticks(np.arange(-4, 5, 2) * 1e-3, range(-4, 5, 2))
    norm = page.panel("S3b", xlabel="$t$", ylabel=r"$10^2\,\Vert\Pi_{ij} - \Pi_{ij}^{\mathrm{GS}}\Vert$")
    norm.set_yticks(np.arange(0, 7, 2) * 1e-2, range(0, 7, 2))
    for name, (marker, edge, face) in looks.items():
        look = {"color": edge, "mfc": face, "ms": 2.4, "mew": 0.5, "lw": 0.6, "label": f"$10^{name[-1]}$"}
        for panel, axes in (("S3a", ax), ("S3b", norm)):
            axes.plot(*curves[panel, name], marker + "-", **look, clip_on=False)
    norm.plot(*curves["S3b", "exact"], color="black", lw=0.6, label="exact", zorder=5)
    for axes, letter in ((ax, "(a)"), (norm, "(b)")):
        axes.legend(loc="lower right", **SMALL)
        axes.text(-0.17, 1.1, letter, transform=axes.transAxes)

    sites = range(-4, 5, 2)
    ax = page.panel("S3c", xlabel="site index $i$", ylabel="site index $j$", xticks=sites, yticks=sites)
    values = np.array([curves["S3c", str(j)][1] for j in range(-5, 6)])
    pink = ListedColormap(plt.get_cmap("pink")(np.linspace(0, 1, 64)))  # MATLAB's color map
    ax.imshow(1e3 * values, cmap=pink, vmin=-15, vmax=0, extent=(-5.5, 5.5) * 2, origin="lower", aspect="auto")
    ax.text(-0.1, 1.0, "(c)", transform=ax.transAxes)
    bar = page.panel("S3c color bar", xticks=[], yticks=[-15, -10, -5, 0], xlabel=r"$\times 10^{-3}$")
    bar.imshow(np.arange(64)[:, None], cmap=pink, extent=(0, 1, -15, 0), origin="lower", aspect="auto")
    bar.yaxis.tick_right()
    return page.fig


def draw(tables: dict[str, pd.DataFrame], folder: Path) -> None:
    names = {"fig2": "fig2_lindblad", "fig3": "fig3_ness", "fig5": "fig5_sse", "figS3": "figS3_ngmap"}
    with plotting.style():
        for (table, name), figure in zip(names.items(), (relaxation, steady_state, correlations, convergence)):
            curves = {key: rows[["x", "y"]].to_numpy().T for key, rows in tables[table].groupby(["panel", "curve"])}
            plotting.savefig(figure(curves), folder / f"{name}.pdf", close=True)
