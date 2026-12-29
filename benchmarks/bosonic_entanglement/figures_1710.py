"""Figs. 1 to 7 of `arXiv:1710.04279` from the tables in `data/`.

All panels have the places, limits, symbols and colors of the published ones.
"""

import re
from pathlib import Path

import matplotlib.axes
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from digitize_1710_04279 import BLUE, BROWN, GOLD, GRAY, INSETS, NAVY, PANELS, RED, RUST
from gaussianx import plotting
from gaussianx.experiment.digitize import Axes

WIDTH, HEIGHT = 342, 318  # of a published page, in points

LEGENDS = {  # of the lines and of the symbols, where # stands for the name of the curve
    "1a": (r"\vert\text{0,0}\rangle,\ \Delta=#", r"\vert\text{0,0}\rangle,\ \Delta=#"),
    "1b": (r"\varrho_{\vert\text{1,1}\rangle},\ \Delta=#", r"\vert\text{1,1}\rangle,\ \Delta=#"),
    "2a": (r"\varrho_{\vert\text{#,#}\rangle}", r"\vert\text{#,#}\rangle"),
    "2b": (r"\varrho_{\vert\text{#,#}\rangle}", r"\vert\text{#,#}\rangle"),
    "3a": (r"\varrho_{\vert\text{ran}\rangle}", r"\vert\text{ran}\rangle,\ T=#"),
    "3b": (r"\varrho_{\vert\text{ran}\rangle}", r"\vert\text{ran}\rangle,\ T=#"),
    "4a": (r"\vert\text{0,0}\rangle,\ U=0", r"\vert\text{0,0}\rangle,\ U=10^{-4},\ T=#"),
    "4b": (r"\vert\text{0,0}\rangle,\ U=0", r"\vert\text{0,0}\rangle,\ U=10^{-6},\ T=#"),
    "5a": (r"\vert\text{0,0}\rangle,\ U=0", r"\vert\text{0,0}\rangle,\ U=#"),
    "5b": (r"\vert\text{0,0}\rangle,\ U=0", r"\vert\text{0,0}\rangle,\ U=#"),
    "6a": (r"\varrho_{\vert\text{#,#}\rangle},\ U=0", r"\vert\text{#,#}\rangle,\ U=10^{-4}"),
    "6b": (r"\varrho_{\vert\text{#,#}\rangle},\ U=0", r"\vert\text{#,#}\rangle,\ U=10^{-6}"),
    "7a": (r"\varrho_{\vert\text{ran}\rangle},\ U=0", r"\vert\text{ran}\rangle,\ U=10^{-4},\ T=#"),
    "7b": (r"\varrho_{\vert\text{ran}\rangle},\ U=0", r"\vert\text{ran}\rangle,\ U=10^{-6},\ T=#"),
}
COMPACT = {"fontsize": 7.5, "handlelength": 1.3, "handletextpad": 0.4, "columnspacing": 1.2, "labelspacing": 0.35}
DOTS = {"ls": (0, (1, 1))}


def label(text: str, curve: str) -> str:
    return "$" + re.sub(r"1e(-\d)", r"10^{\1}", text.replace("#", curve.removeprefix("Gaussian "))) + "$"


def frame(fig: plt.Figure, axes: Axes, logarithmic: bool, marks: range) -> matplotlib.axes.Axes:
    """Axes at the place of a published frame, with those of the `marks` on the vertical axis that lie inside."""
    left, right, bottom, top = *np.divide(axes.x, WIDTH), *(1 - np.divide(axes.y[::-1], HEIGHT))
    ax = fig.add_axes((left, bottom, right - left, top - bottom), xscale="log" if logarithmic else "linear")
    plotting.box_axes(ax)
    low, high = sorted(axes.y_values)
    ax.set(yticks=[y for y in marks if low < y < high], ylim=(low, high))
    return ax


def draw_panel(fig: plt.Figure, name: str, curves: dict[tuple[str, str], np.ndarray]) -> None:
    axes, names, _, lines, logarithmic = PANELS[name]
    figure, part = name
    ax = frame(fig, axes, logarithmic, range(0, 18, 5 if figure == "1" else 2))
    first, last = np.exp(axes.x_values).round(9) if logarithmic else axes.x_values
    times = (1, 2, 5, 10, 20, 50, 100, 200) if logarithmic else np.arange(0, 9) * (1 if last > 2.5 else 0.5)
    times = [t for t in times if t <= last]
    ax.set_xticks(times, [f"{t:g}" for t in times])
    ax.set(xlim=(first, last), xlabel="$t$", ylabel="$S_A(t)$")
    ax.minorticks_off()
    if part == "a":
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.tick_params(bottom=True)

    text = LEGENDS[name]
    for curve, color in zip(lines, (GRAY,) if len(lines) == 1 else (BLUE, RED, GOLD), strict=True):
        t, entropy = curves[name, curve]
        ax.plot(t, entropy, color=color, label=label(text[0], curve))
        if name == "1b" or figure in "23":
            ax.fill_between(t, entropy, color=color, alpha=0.075, lw=0)
    markers = zip(names, (NAVY, RUST, BROWN), "Dos", (2.6, 4, 2.8), (5, 4, 3), strict=True)
    for curve, color, marker, size, order in markers:
        look = DOTS if figure == "5" else {"ls": "none", "marker": marker, "ms": size, "mew": 0}
        ax.plot(*curves[name, curve], color=color, zorder=order, label=label(text[1], curve), **look)
    ax.legend(loc="lower right" if figure == "5" else "upper left", ncols=2 if len(lines) == 3 else 1, **COMPACT)
    title = f"({part})" if figure == "1" else rf"({part})   $\Delta={1.5 if part == 'a' else '1.0'}$"
    ax.text(0.58, 0.87, title, transform=ax.transAxes)


def draw_inset(fig: plt.Figure, name: str, U: np.ndarray, entropy: np.ndarray) -> None:
    ax = frame(fig, INSETS[name], logarithmic=True, marks=range(2, 10, 2))
    ax.plot(U, entropy, color=GRAY, **DOTS)
    ax.set_xlim(U[0], U[-1])
    ax.set_xlabel("$U$", fontsize=7)
    ax.set_ylabel(r"$S_A^{\mathrm{max}}$", fontsize=7, labelpad=1)
    ax.minorticks_off()
    ax.tick_params(labelsize=6)


def draw(tables: dict[str, pd.DataFrame], folder: Path) -> None:
    with plotting.style():
        for name, table in tables.items():
            curves = {key: rows[["x", "y"]].to_numpy().T for key, rows in table.groupby(["panel", "curve"])}
            fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), layout="none")
            for panel in table["panel"].unique():
                if panel in INSETS:
                    draw_inset(fig, panel, *curves[panel, "maximum"])
                else:
                    draw_panel(fig, panel, curves)
            plotting.savefig(fig, folder / f"repro_1710_{name}.pdf", close=True)
