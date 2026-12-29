"""Figs. 1 to 3 of `arXiv:1912.11907` from the tables `data/figures.csv` and `data/maps.csv`.

The panels have the places, limits, symbols and colors of the published ones.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from digitize_1912_11907 import COLORS, MAPS, PANELS, SITES
from gaussianx import plotting

PAGES = {"1": (0, 0, 598, 267), "2": (0, 0, 595, 231), "3": (0, 0, 607, 490)}  # left, top, right, bottom
BARS = {"density 0.6": (0.2, 0.4, 0.6), "pair 0.6": (0.1, 0.2, 0.3)}  # ticks of the color bars
SUPERCONDUCTOR, SEPARATED = "#fdeaa9", "#a0eba0"
PARULA = LinearSegmentedColormap.from_list("parula", [f"#{color}" for color in MAPS["pair 0.56"][2].split()])
BOX = {"frameon": True, "fancybox": False, "edgecolor": "black", "framealpha": 1}  # legends


def frame(axes) -> tuple[float, float, float, float]:
    """Left, upper, right and lower frame line of digitized axes."""
    (left, right), (bottom, top) = axes[:2]
    return left, top, right, bottom


def panel(fig: plt.Figure, name: str, table: pd.DataFrame, looks: dict[str, dict], **settings) -> plt.Axes:
    """Axes at the place of a published panel, with its curves in the given looks."""
    ax = plotting.framed_axes(fig, frame(PANELS[name].axes), PAGES[name[0]], **settings)
    ax.tick_params(labelsize=7)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter("{x:g}")
    curves = table[table["panel"] == name].groupby("curve")
    for curve, look in looks.items():
        ax.plot(curves.get_group(curve)["x"], curves.get_group(curve)["y"], **look)
    return ax


def small(ax: plt.Axes) -> plt.Axes:
    ax.tick_params(labelsize=5.5, length=2, pad=1.5)
    return ax


def look(color: str, style="-", width: float = 1.2, **settings) -> dict:
    return {"color": COLORS.get(color, color), "ls": style, "lw": width} | settings


def letter(ax: plt.Axes, text: str, x: float = 0.02, y: float = 0.98, **settings) -> None:
    ax.text(x, y, f"({text})", transform=ax.transAxes, fontsize=13, zorder=5, **{"va": "top"} | settings)


def draw_fig1(table: pd.DataFrame, maps: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(6.3, 6.3 * 267 / 598), layout="none")
    ax = panel(
        fig, "1a", table, {"phase separation": look("blue", (0, (4, 2)), 2), "pairing": look("red", ":", 2)},
        xlim=(3, 6), ylim=(0, 2), xticks=range(3, 7), yticks=np.arange(0, 2.1, 0.5), xlabel="$g/t$", ylabel="$T/t$",
    )  # fmt: skip
    lines = table[table["panel"] == "1a"].groupby("curve")
    pairing, separation = lines.get_group("pairing"), lines.get_group("phase separation")
    g, T = pairing["x"], pairing["y"]
    ax.fill_between(g, T, color=SUPERCONDUCTOR, lw=0, zorder=0)
    ax.fill_betweenx(separation["y"], separation["x"], 6, color=SEPARATED, lw=0, zorder=0)
    ax.fill_between(g, T, where=g > separation["x"].max(), color=SEPARATED, lw=0, zorder=0)
    for coupling in (4.3, 4.7, 5):  # of Fig. 3(a, b)
        ax.plot([coupling] * 2, [0, np.interp(coupling, g, T)], **look("blue", "--", 0.8))
    ax.plot(5, 0.2, "o", color="black", ms=4)
    for x, y, text in ((5.05, 0.13, "P"), (5, 1.45, "N"), (3.62, 0.14, "SC"), (5.23, 0.57, "PS")):
        ax.text(x, y, text, fontsize=11)
    ax.text(4.2, 1.83, r"$\omega_b/t=10$", fontsize=8.5)
    letter(ax, "a")
    small(panel(
        fig, "1a inset", table,
        {
            "stable": look("blue"), "half filling": look("blue"),
            "unstable, nu < 1/2": look("orange", "--", 1), "unstable, nu >= 1/2": look("red", "--", 1),
        },
        xlim=(-6.2, -3.8), ylim=(0, 1), xticks=np.arange(-6, -3.9, 0.5), yticks=(0, 0.5, 1),
        xlabel=r"$\mu/t$", ylabel=r"$\nu$",
    )).yaxis.labelpad = 0  # fmt: skip

    sites = np.arange(1, SITES + 1)
    for name, (left_right, bottom_top, colors) in MAPS.items():
        quantity, filling = name.split()
        values = maps[maps["filling"] == float(filling)][quantity].to_numpy().reshape(SITES, SITES).T
        number = len(colors.split())
        levels = np.linspace(values.min(), values.max(), number + 1)
        left, top, right, bottom = frame((left_right, bottom_top))
        ax = plotting.framed_axes(
            fig, (left, top, right, bottom), PAGES["1"],
            xticks=(10, 20) if quantity == "pair" else (), yticks=(10, 20) if name == "pair 0.56" else (),
        )  # fmt: skip
        ax.contourf(sites, sites, values, levels, colors=PARULA(np.linspace(0, 1, number)))
        ax.contour(sites, sites, values, levels[1:-1], colors="black", linewidths=0.3)
        ax.tick_params(labelsize=7)
        if name == "density 0.56":
            letter(ax, "b", path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")])
        if name in BARS:  # A bar ends at the highest contour level, as the published ones.
            bar = plotting.framed_axes(fig, (567.7, top, 578.4, bottom), PAGES["1"])
            shades = plt.cm.ScalarMappable(plt.Normalize(levels[0], levels[-2]), PARULA)
            fig.colorbar(shades, cax=bar, ticks=BARS[name])
            bar.tick_params(labelsize=7)
    return fig


def draw_fig2(table: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(6.3, 6.3 * 231 / 595), layout="none")
    triangles = {"marker": "^", "ms": 1.6, "label": r"$\epsilon=10^{-12}$"}
    cooled = {
        "1e-8": look("black", (0, (4, 2)), 0.8, label=r"$\epsilon=10^{-8}$"),
        "1e-12": look("blue", "-", 0.8, **triangles),
    }
    for name, color, label, limits, ticks, inset_limits, inset_ticks in (
        ("a", "orange", r"$\Delta_\mathrm{s}/t$", (0, 0.4), np.arange(0, 0.41, 0.1), (0, 0.4), np.arange(0, 0.41, 0.1)),
        ("b", "red", "$f/t$", (-1.701, -1.63), (-1.7, -1.65), (-1.64, -1.62), np.arange(-1.64, -1.619, 0.005)),
    ):
        circles = look(color, "none", marker="o", mfc="none", ms=3.5, mew=1)
        ax = panel(
            fig, f"2{name}", table, {"mean field": look("black"), "flow": circles},
            xlim=(0, 0.301), ylim=limits, xticks=np.arange(0, 0.31, 0.1), yticks=ticks, xlabel="$T/t$", ylabel=label,
        )  # fmt: skip
        letter(ax, name, 0.98, 0.04, ha="right", va="bottom")
        inset = small(panel(
            fig, f"2{name} inset", table, cooled,
            xlim=(0, 0.05), ylim=inset_limits, xticks=np.arange(0, 0.051, 0.01), yticks=inset_ticks,
        ))  # fmt: skip
        inset.legend(loc="upper right" if name == "a" else "center right", fontsize=6.5, **BOX)
    return fig


def draw_fig3(table: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(6.3, 6.3 * 490 / 607), layout="none")
    gaps = {}
    for g, color, style in (("4.3", "red", ":"), ("4.7", "blue", "--"), ("5", "green", "-.")):
        circles = {"marker": "o", "mfc": "none", "ms": 2.8, "mew": 0.8, "label": rf"$\Delta_\pi/t$  $g/t={g}$"}
        gaps[f"Delta_0 {g}"] = look(color, style, 1, label=rf"$\Delta_0/t$  $g/t={g}$")
        gaps[f"Delta_pi {g}"] = look("orange" if g == "4.3" else color, style, 1, **circles)
    visible = table[(table["panel"] != "3a") | (table["y"] > 0.002)]  # The published frame begins there.
    ax = panel(
        fig, "3a", visible, gaps,
        xlim=(0, 1.2), ylim=(0, 2), xticks=(0, 0.5, 1), yticks=np.arange(0, 2.1, 0.5), xlabel="$T/t$",
    )  # fmt: skip
    ax.legend(loc="upper right", fontsize=5.5, borderaxespad=0.6, **BOX)
    letter(ax, "a")

    widths = {"4.3": ("red", ":", 2), "4.7": ("blue", "--", 1.4), "5": ("green", "-.", 1.6)}
    ax = panel(
        fig, "3b", table, {g: look(*style, label=f"$g/t={g}$") for g, style in widths.items()},
        xlim=(0, 1.1), ylim=(-0.05, 0.04), xticks=(0, 0.5, 1), yticks=np.arange(-0.04, 0.041, 0.02),
        xlabel="$T/t$", ylabel=r"$\kappa$",
    )  # fmt: skip
    ax.axhline(0, color="black", lw=0.9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.41, 1), fontsize=7, **BOX)
    letter(ax, "b")

    pair = {
        "Delta_0": look("blue", width=1.4, label=r"$\Delta_0/t$"),
        "Delta_pi": look("blue", "--", 1.4, label=r"$\Delta_\pi/t$"),
    }
    over_filling = {"xlim": (0, 1), "xticks": np.arange(0, 1.1, 0.2)}
    ax = panel(fig, "3c", table, pair, ylim=(-1, 2), yticks=range(-1, 3), xlabel=r"$\nu$", **over_filling)
    ax.legend(loc="lower right", bbox_to_anchor=(0.9, 0.42), fontsize=8, **BOX)
    letter(ax, "c")

    left = panel(
        fig, "3d f_s", table, {"f_s": look("blue", width=1.4, label=r"$f_\mathrm{s}/t$")},
        ylim=(-0.6, 0.02), yticks=(-0.6, -0.4, -0.2, 0), xlabel=r"$\nu$", **over_filling,
    )  # fmt: skip
    right = panel(
        fig, "3d mu", table, {"mu": look("orange", "--", 1.4, label=r"$\mu/t$")},
        xlim=(0, 1), ylim=(-6.4, -3.6), xticks=(), yticks=np.arange(-6.4, -3.9, 0.8), facecolor="none",
    )  # fmt: skip
    left.tick_params(right=False)
    right.tick_params(left=False, labelleft=False, labelright=True)
    for ax, side, color in ((left, "left", "blue"), (right, "right", "orange")):
        ax.spines[side].set(color=COLORS[color], linewidth=1.2, zorder=3)
        ax.tick_params(axis="y", colors=COLORS[color])
    handles = [*left.get_lines(), *right.get_lines()]
    left.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.3, 0.93), fontsize=8, **BOX)
    letter(left, "d")
    return fig


def draw(table: pd.DataFrame, maps: pd.DataFrame, folder: Path) -> None:
    with plotting.style(), plt.rc_context({"patch.linewidth": 0.8}):
        plotting.savefig(draw_fig1(table, maps), folder / "fig1_phase_diagram.pdf", close=True)
        plotting.savefig(draw_fig2(table), folder / "fig2_attractive_hubbard.pdf", close=True)
        plotting.savefig(draw_fig3(table), folder / "fig3_order_parameters.pdf", close=True)
