"""Figs. 2 to 6 of `arXiv:2006.03032`, with the size, places, limits, symbols and colors of the published panels."""

from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt

from gaussianx import plotting

# Left, upper, right and lower edges of the pictures and of their panels on the printed page, in points
PAGES = {
    "2": (317, 52, 562.5, 211),
    "3": (54, 52, 299.5, 220.5),
    "4": (317, 52, 562.5, 312.5),
    "5": (317, 52, 562.5, 430.5),
    "6": (317, 52, 562.5, 227.5),
}
FRAMES = {
    "2": (344.0, 57.3, 558.4, 189.4),
    "3": (75.0, 62.7, 295.3, 198.5),
    "4a": (342.3, 53.5, 556.6, 160.7),
    "4b": (343.8, 183.7, 559.1, 291.4),
    "5a": (346.6, 56.8, 555.4, 237.4),
    "5a, inset": (462.0, 144.3, 550.4, 222.4),
    "5b": (350.9, 267.1, 555.5, 403.6),
    "6": (346.2, 57.6, 559.6, 201.0),
}
BLUE, ORANGE, VIOLET, GREEN, YELLOW = "#0072bd", "#d85319", "#974ea2", "#00a03b", "#edb120"
STEEL, RED = "#365b94", "#a0312f"  # lines and edges for delta = 4 and 1
PALE = {STEEL: "#a3bdd7", RED: "#c28884"}


def panel(fig: plt.Figure, name: str, size: float = 7, **settings) -> plt.Axes:
    """Axes at the place of a panel, with labels of the published size and light grid lines."""
    ax = plotting.framed_axes(fig, FRAMES[name], PAGES[name[0]], **settings)
    ax.spines[:].set_linewidth(0.5)
    ax.tick_params(labelsize=size, length=2, width=0.5, pad=2)
    ax.tick_params(axis="x", pad=3.5)
    ax.grid(True, color="0.87", lw=0.4)
    for axis in (ax.xaxis, ax.yaxis):
        axis.label.set_size(1.2 * size)
        axis.labelpad = 1
        if axis.get_scale() == "linear":
            axis.set_major_formatter("{x:g}")
    return ax


def symbols(color: str, marker: str, size: float, **settings) -> dict:
    """The look of symbols, which are drawn over the frame."""
    shape = {"color": color, "marker": marker, "ls": "none", "mfc": "none", "ms": size, "mew": 0.7}
    return {**shape, "clip_on": False, "zorder": 3, **settings}


def legend(ax: plt.Axes, size: float = 6.5) -> None:
    box = ax.legend(
        loc="upper left", fontsize=size, frameon=True, fancybox=False, edgecolor=plotting.INK, framealpha=1,
        borderaxespad=0.5, borderpad=0.3, handlelength=1.6, handletextpad=0.3, labelspacing=0.25,
    )  # fmt: skip
    box.get_frame().set_linewidth(0.5)


@plotting.style()
def draw_fig2(states: pd.DataFrame, path: Path) -> None:
    fig = plotting.page_figure(PAGES["2"])
    settings = {"xlim": (-30, 30), "xlabel": "$E_k$", "ylim": (1e-4, 1), "ylabel": r"$D_{\delta,k}(E_k)$"}
    ax = panel(fig, "2", yscale="log", **settings)
    ax.grid(True, which="minor", axis="y", color="0.9", lw=0.3, ls=":")
    ax.plot(states["E2"], states["D"], **symbols(YELLOW, "o", 3.5), label="Original")
    ax.plot(states["E2"], states["D_r1"], **symbols("blue", "+", 3.5), label="Optimized ($r=1$)")
    ax.plot(states["E2"], states["D_r04"], **symbols(BLUE, "x", 2.5), label="Optimized ($r=0.4$)")
    legend(ax)
    plotting.savefig(fig, path)


@plotting.style()
def draw_fig3(states: pd.DataFrame, path: Path) -> None:
    fig = plotting.page_figure(PAGES["3"])
    settings = {"xlim": (-30, 30), "xlabel": "$E_k$", "ylim": (-8.5, 8.5), "ylabel": r"$[H_{\delta,k}(E_k) - E_k]/N$"}
    ax = panel(fig, "3", **settings)
    ax.set_title(r"$\times 10^{-3}$", loc="left", fontsize=7, pad=2)
    ax.plot(states["E3"], 1e3 * states["shift01"], **symbols(GREEN, "^", 3.8), label=r"$\delta=0.1$ (Original)")
    ax.plot(states["E3"], 1e3 * states["shift1"], **symbols(RED, "o", 3.5), label=r"$\delta=1$ (Original)")
    ax.plot(states["E3"], 1e3 * states["shift1_r1"], **symbols(ORANGE, "+", 3.5), label=r"$\delta=1$ (Optimized $r=1$)")
    legend(ax)
    plotting.savefig(fig, path)


def curves(table: pd.DataFrame, name: str) -> dict:
    """Abscissas and values of the curves in a panel, for every kind and delta."""
    rows = table[(table["figure"] == int(name[0])) & (table["panel"] == name[1])]
    return {key: (part["coordinate"], part["magnetization"]) for key, part in rows.groupby(["kind", "delta"])}


def draw_filtered(ax: plt.Axes, found: dict, scale: float = 1, residual=lambda E, M: M) -> None:
    """Lines and symbols for delta = 4 and 1 in Figs. 4 and 5, with symbols of `scale` times the size in Fig. 4."""
    for delta, color in ((4, STEEL), (1, RED)):
        E, M = found["line", delta]
        ax.plot(E, residual(E, M), color=color, lw=0.7 * scale, label=rf"$\delta={delta}$")
    for delta, color, marker, size in ((4, STEEL, "s", 2.1), (1, RED, "o", 2.8)):
        E, M = found["mc", delta]
        style = symbols(color, marker, scale * size, mfc=PALE[color])
        ax.plot(E, residual(E, M), **style, label=rf"$\delta={delta}$ (MC)")


@plotting.style()
def draw_fig4(table: pd.DataFrame, path: Path) -> None:
    fig = plotting.page_figure(PAGES["4"])
    limits = {"4a": {"ylim": (0, 0.55)}, "4b": {"ylim": (0.3, 0.51), "yticks": (0.3, 0.35, 0.4, 0.45, 0.5)}}
    for name, y in limits.items():
        ax = panel(fig, name, xlim=(-30, 0), xlabel="$E$", ylabel=r"$M_\delta(E)$", **y)
        found = curves(table, name)
        draw_filtered(ax, found)
        ax.plot(*found["dotted", 1], color=ORANGE, lw=0.7, ls=(0, (6, 4)), label=r"$\delta=1$ (sum)")
        ax.text(-0.075, 1, f"({name[1]})", transform=ax.transAxes, ha="right", va="top", fontsize=8.3)
        legend(ax)
    plotting.savefig(fig, path)


@plotting.style()
def draw_fig5(table: pd.DataFrame, path: Path) -> None:
    fig = plotting.page_figure(PAGES["5"])
    limits = {"5a": {"ylim": (0, 0.55)}, "5b": {"ylim": (0.33, 0.52), "yticks": (0.35, 0.4, 0.45, 0.5)}}
    for name, y in limits.items():
        ax = panel(fig, name, 9, xlim=(-100, 0), xlabel="$E$", ylabel=r"$M_\delta(E)$", **y)
        found = curves(table, name)
        draw_filtered(ax, found, 1.27)
        ax.text(-0.09, 1, f"({name[1]})", transform=ax.transAxes, ha="center", va="top", fontsize=10.7)
        if name == "5a":
            inset = {"ylim": (-0.05, 0.05), "yticks": (-0.05, 0, 0.05), "ylabel": r"$M'_\delta(E)$"}
            small = panel(fig, "5a, inset", 4.8, xlim=(-100, 0), xlabel="$E$", **inset)
            draw_filtered(small, found, 0.57, lambda E, M: M - 0.5 - 0.004 * E)
            for delta, color, marker in ((4, VIOLET, "+"), (1, ORANGE, "x")):
                E, M = found["cutoff", delta]
                small.plot(E, M - 0.5 - 0.004 * E, **symbols(color, marker, 1.4, mew=0.4))
                ax.plot([], **symbols(color, marker, 3.6), label=rf"$\delta={delta}$ (MC, cutoff=$10^{{-2}}$)")
        legend(ax, 6.7 if name == "5a" else 7.8)
    plotting.savefig(fig, path)


@plotting.style()
def draw_fig6(table: pd.DataFrame, path: Path) -> None:
    fig = plotting.page_figure(PAGES["6"])
    ax = panel(fig, "6", 9, xlim=(0, 5), xlabel=r"$\beta$", ylim=(0, 0.5), ylabel=r"$M_\delta(\beta)$")
    for name, color, cutoff, text, height in (
        ("6b", STEEL, VIOLET, "$g=0.4$, $h=0.4$", 0.285),
        ("6a", RED, ORANGE, "$g=0.3$, $h=0.8$", 0.108),
    ):
        found = curves(table, name)
        ax.plot(*found["line", 1], color=color, lw=0.9)
        ax.plot(*found["mc", 1], **symbols(color, "o", 3.7))
        ax.plot(*found["cutoff", 1], **symbols(cutoff, "+", 3.7))
        ax.text(3.53, height, text, fontsize=7.8, va="center")
    plotting.savefig(fig, path)
