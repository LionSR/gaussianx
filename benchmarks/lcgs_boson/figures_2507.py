"""Figs. 2, 3, 4, 6, 7 and 8 of `arXiv:2507.14076` in the layout of the paper.

The places of the frames are in points: left, upper, right and lower edges.
"""

from functools import partial

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from gaussianx import plotting

# Published values: the critical drive and the critical exponents of the Ising model in two dimensions plus time.
CRITICAL_DRIVE, BETA, NU, Z = 1.0, 0.32641871, 0.62997097, 2.0235
MARKERS = {5: "v", 6: "s", 8: "p", 10: "*", 12: "h"}


def page(edges, width: float = 6.3):
    """A figure in the shape of a published one, and a function that adds axes at the place of a published frame."""
    fig = plotting.page_figure(edges, width=width)
    return fig, partial(plotting.framed_axes, fig, page=edges)


def label(ax, text: str, x=0.04, y=0.96, **settings) -> None:
    ax.text(x, y, text, transform=ax.transAxes, va="top", **settings)


def draw_fig2(data: dict[str, np.ndarray]) -> plt.Figure:
    fig, add_axes = page((21.7, -395.3, 1912.7, 66.5))
    frames = ((101.6, -379.1, 510.9, -16.0), (722.9, -379.1, 1132.3, -16.0), (1338.1, -379.1, 1747.5, -16.0))
    bars = ((536.8, -379.1, 554.7, -16.0), (1158.1, -379.1, 1176.1, -16.0), (1773.3, -379.1, 1791.3, -16.0))
    values = data["exact"], data["gaussians"], np.abs(data["exact"] - data["gaussians"])
    titles = "(a) Exact diag.", "(b) VMG ($N_G = 32$)", r"(c) $|W_\mathrm{exact} - W_\mathrm{VMG}|$"
    for i, (frame, bar, W, title) in enumerate(zip(frames, bars, values, titles, strict=True)):
        ax = add_axes(frame, xlim=(-4, 4), ylim=(-4, 4), xticks=range(-4, 5, 2), yticks=range(-4, 5, 2))
        colors = {"cmap": "RdBu", "vmin": -W.max(), "vmax": W.max()} if i < 2 else {"cmap": "Greys", "vmin": 0}
        image = ax.pcolormesh(data["q"], data["p"], W, rasterized=True, **colors)
        ax.set_xlabel("$q$", labelpad=1)
        ax.set_ylabel("$p$", labelpad=0)
        ax.tick_params(labelsize=7)
        label(ax, title, fontsize=7.5)
        label(ax, r"$\eta t = 5$", 0.96, 0.14, ha="right", fontsize=7.5)
        scale = fig.colorbar(image, cax=add_axes(bar))
        scale.ax.tick_params(labelsize=6.5)
        if i < 2:
            scale.set_ticks((-0.1, 0, 0.1, 0.2))
            scale.ax.set_ylim(W.min(), W.max())
        else:
            scale.formatter.set_powerlimits((-2, 2))
            scale.ax.yaxis.get_offset_text().set(size=6.5, ha="left")
    return fig


def draw_fig3(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page((291.1, 279.2, 1704.8, 644.2))
    exact = table[table["gaussians"] == 12]
    number = add_axes((380.5, 313.7, 737.6, 579.9), ylim=(0, 0.64), yticks=np.arange(7) / 10)
    parity = add_axes((835.7, 313.5, 1192.8, 579.6), ylim=(0.6, 1.0), yticks=(0.7, 0.8, 0.9, 1.0))
    ticks = {"yscale": "log", "yticks": (1e-8, 1e-6, 1e-4, 1e-2)}
    error = add_axes((1315.0, 313.5, 1672.1, 579.6), ylim=(10**-9.1, 0.02), **ticks)
    for ax, name in ((number, "n"), (parity, "parity")):
        circles = {"color": "blue", "mfc": "none", "ms": 4.5, "label": "VMG ($N_G = 12$)", "clip_on": False}
        ax.plot("t", name, "-o", data=exact[::2], lw=1.5, **circles)
        ax.plot("t", f"exact_{name}", data=exact, color="red", lw=1.5, label="Fock", zorder=3)
    for gaussians, marker, color in ((6, "<", "red"), (12, "x", "blue"), (24, "o", "forestgreen")):
        curve = table[table["gaussians"] == gaussians]
        relative = np.abs(curve["parity"] / curve["exact_parity"] - 1)
        error.plot(curve["t"], relative, marker=marker, color=color, ms=2.8, lw=0.6, label=f"VMG ($N_G = {gaussians}$)")
    labels = r"$\langle a^\dagger a\rangle$", r"$\langle\Pi\rangle$", r"Relative error of $\langle\Pi\rangle$"
    corners = "lower right", "upper right", "lower right"
    for ax, text, corner, title in zip((number, parity, error), labels, corners, ("(a)", "(b)", "(c)"), strict=True):
        ax.set_xlim(0, 50)
        ax.set_xlabel(r"$\gamma t$", labelpad=1)
        ax.set_ylabel(text, labelpad=1)
        ax.legend(loc=corner, fontsize=7.5 if ax is not error else 6.5, labelspacing=0.3, borderaxespad=0.2)
        ax.set_title(title, loc="left", fontsize=8, pad=3)
    return fig


def draw_fig4(gaussians: pd.DataFrame, exact: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page((661.3, -40.7, 1556.3, 859.7), width=5.0)
    upper = add_axes((811.5, -30.5, 1528.1, 356.1), xlim=(1, 20), ylim=(-0.09, 2.04), yticks=np.arange(5) / 2)
    ticks = np.arange(-18, -12) / 40
    lower = add_axes((811.5, 392.0, 1528.1, 778.6), xlim=(1, 20), ylim=(-0.455, -0.305), yticks=ticks)
    for kappa, color in ((2, "tab:green"), (4, "tab:blue"), (8, "tab:red")):
        line, triangles = (table[table["kappa"] == kappa] for table in (exact, gaussians))
        style, case = {"color": color, "clip_on": False}, rf"$\kappa/\gamma = {kappa}$"
        for ax, name in ((upper, "n"), (lower, "g1")):
            ax.plot("G", name, "-o", data=line, ms=4, lw=1, label=f"Exact {case}", **style)
            ax.plot("G", name, "^", data=triangles, ms=4.5, label=f"VMG {case}", **style)
    handles = [*upper.lines[::2], *upper.lines[1::2]]
    upper.legend(handles=handles, loc="upper left", fontsize=9)
    upper.set_ylabel("$N$")
    upper.tick_params(labelbottom=False)
    lower.set_ylabel(r"$g^{(1)}_{1,2}$")
    lower.set_xlabel(r"$G/\gamma$")
    for ax, text in ((upper, "(a)"), (lower, "(b)")):
        label(ax, text, 0.985, 0.13, ha="right", fontsize=12)
    return fig


def drive(L: int, rows: pd.DataFrame) -> pd.Series:
    return rows["G"]


def shifted(L: int, rows: pd.DataFrame) -> pd.Series:
    """Distance from the critical drive in the variable of the finite-size scaling."""
    return (rows["G"] - CRITICAL_DRIVE) * L ** (1 / NU)


def lattices(ax, table: pd.DataFrame, x, y, colors, size: float = 4.5) -> None:
    """One curve for every size of the lattice. `x` and `y` give the plotted values of its rows."""
    for (L, rows), color in zip(table.groupby("L"), colors, strict=True):
        style = {"marker": MARKERS[L], "color": color, "ms": size, "lw": 1}
        ax.plot(x(L, rows), y(L, rows), label=rf"${L} \times {L}$", **style)


def draw_fig6(table: pd.DataFrame, published: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page((0, 0, 576, 288))
    colors = [(1, 0.3, 0.3), (0.84, 0.25, 0.25), (0.6, 0.05, 0.1), (0.45, 0.09, 0), (0.36, 0.18, 0)]
    parity = lambda L, rows: rows["parity"]
    scaled = lambda L, rows: rows["parity"] * L ** (BETA / NU)

    ax = add_axes((39.6, 3.0, 188.0, 250.1), xlim=(0.02, 1.58), ylim=(0.418, 1.022), xticks=(0.5, 1, 1.5))
    here, corner = table[table["L"] == 6], published[published["kind"] == "corner space"]
    ax.plot("G", "parity", "-s", data=here, color="tab:red", ms=5, lw=1, label=r"VMG, $6 \times 6$")
    ax.plot("x", "y", "--o", data=corner, color="tab:blue", mfc="none", ms=5, lw=1, label=r"CSR, $6 \times 6$")
    ax.legend(loc="lower left", fontsize=8)

    middle = add_axes((231.3, 3.0, 379.8, 250.1), xlim=(0.02, 1.58), ylim=(-0.047, 1.05), xticks=(0.5, 1, 1.5))
    lattices(middle, table, drive, parity, colors)
    small = add_axes((267.0, 125.5, 320.5, 214.4), xlim=(0, 1.57), ylim=(-0.2, 3.8), xticks=(0.5, 1.5), yticks=(0, 2))
    lattices(small, table, drive, scaled, colors, 2.5)
    small.axvline(CRITICAL_DRIVE, ls="--", color="dimgray", lw=0.8)
    small.tick_params(labelsize=7, pad=2)
    small.set_xlabel(r"$G/\gamma$", fontsize=7, labelpad=0)
    small.set_ylabel(r"$\Pi_\mathrm{ss} L^{\beta/\nu}$", fontsize=7, labelpad=1)

    right = add_axes((424.6, 3.0, 573.0, 250.1), xlim=(-51, 30), ylim=(-0.16, 3.8), xticks=range(-40, 21, 20))
    lattices(right, table, shifted, scaled, colors)
    right.legend(loc="lower left", fontsize=8)
    right.set_xlabel(r"$(G - G_c) L^{1/\nu} / \gamma$", labelpad=1)
    right.set_ylabel(r"$\Pi_\mathrm{ss} L^{\beta/\nu}$", labelpad=1)
    for ax_, text in ((ax, "(a)"), (middle, "(b)"), (right, "(c)")):
        label(ax_, text, 0.97, 0.985, ha="right", fontsize=8)
        if ax_ is not right:
            ax_.set_xlabel(r"$G/\gamma$", labelpad=1)
            ax_.set_ylabel(r"$\Pi_\mathrm{ss}$", labelpad=1)
    return fig


def draw_fig7(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page((20.7, 26.8, 344.1, 334.4), width=3.6)
    ticks = {"xticks": range(0, 21, 5), "yticks": np.arange(5) / 5}
    ax = add_axes((71.2, 32.5, 271.2, 293.5), xlim=(0, 20), ylim=(-0.01, 0.9), **ticks)
    colors = LinearSegmentedColormap.from_list("drive", [(1, 0.737, 0), (0.09, 0.742, 0.809), (0, 0, 0)])
    limits = plt.Normalize(0.1, 1.1)
    for G, curve in table.groupby("G"):
        ax.plot("t", "N", data=curve, color=colors(limits(G)), lw=1.6)
    ax.set_xlabel(r"$\gamma t$", labelpad=1)
    ax.set_ylabel(r"$\sum_j \langle a_j^\dagger a_j\rangle$", labelpad=2)
    bar = fig.colorbar(plt.cm.ScalarMappable(limits, colors), cax=add_axes((283.7, 32.5, 296.6, 293.5)))
    bar.set_label(r"$G/G_c$", labelpad=2)
    return fig


def draw_fig8(decay: pd.DataFrame, rates: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page((30, 20, 700, 330))
    colors = [(1, 0, 0), (0.772, 0, 0), (0.543, 0, 0), (0.269, 0, 0), (0, 0, 0)]
    left = add_axes((81.0, 37.0, 243.7, 293.5), xlim=(1, 9), ylim=(0.1, 2.5), yscale="log", xticks=(2, 4, 6, 8))
    for (_, curve), color, width in zip(decay.groupby("L"), colors, (1.2, 1.5, 1.8, 2.1, 2.5), strict=True):
        left.plot("t", "value", data=curve, color=color, lw=width)
    left.set_xlabel(r"$\gamma t$", labelpad=1)
    left.yaxis.set_minor_formatter(NullFormatter())
    left.set_ylabel(r"$(\Pi - \Pi_\mathrm{ss})\,/\,(\Pi(\gamma t = 1) - \Pi_\mathrm{ss})$", labelpad=1)

    middle = add_axes((302.9, 37.0, 465.6, 293.5), xlim=(0.03, 1.57), ylim=(0, 6.9), xticks=(0.5, 1, 1.5))
    lattices(middle, rates, drive, lambda L, rows: rows["rate"], colors, 4)
    middle.legend(loc="upper right", fontsize=7.5)
    middle.set_xlabel(r"$G/\gamma$", labelpad=1)
    middle.set_ylabel(r"$\lambda/\gamma$", labelpad=1)

    ticks = {"xticks": (-40, -20, 0, 20), "yticks": range(50, 351, 50)}
    right = add_axes((524.8, 37.0, 687.5, 293.5), xlim=(-50, 30), ylim=(0, 375), **ticks)
    lattices(right, rates, shifted, lambda L, rows: rows["rate"] * L**Z, colors, 4)
    right.set_xlabel(r"$(G - G_c) L^{1/\nu} / \gamma$", labelpad=1)
    right.set_ylabel(r"$\lambda L^z / \gamma$", labelpad=1)
    for ax, text in ((left, "(a)"), (middle, "(b)"), (right, "(c)")):
        label(ax, text, 0.03, 0.98, fontsize=8)
    return fig


FIGURES = {
    "fig2": (draw_fig2, "fig2.nc"),
    "fig3": (draw_fig3, "fig3.csv"),
    "fig4": (draw_fig4, "fig4_gaussians.csv", "fig4_exact.csv"),
    "fig6": (draw_fig6, "fig6.csv", "published.csv"),
    "fig7": (draw_fig7, "fig7.csv"),
    "fig8": (draw_fig8, "fig8_decay.csv", "fig8_rates.csv"),
}
