"""Figs. 2 to 4 of `arXiv:2404.14148` from the table `data/figures.csv`.

The panels have the places, limits, symbols and colors of the published ones.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from digitize_2404_14148 import COLORS, PANELS
from gaussianx import plotting

PAGES = {"2": (225, 55, 1205, 785), "3": (55, 8, 570, 820), "4": (70, 110, 605, 530)}  # left, top, right, bottom
FRAMES = {
    "2a": (300, 66, 676, 361),
    "2b": (820, 66, 1196, 362),
    "2c": (300, 426, 676, 724),
    "2d": (820, 425, 1196, 730),
    "3a": (133, 26, 560, 364),
    "3b": (133, 435, 560, 773),
    "4": (150, 119, 597, 472),
}
TEMPERATURE, LENGTH = r"$T_\mathrm{K}/T_\mathrm{K0}$", r"$\xi_\mathrm{K}/\xi_\mathrm{K0}$"
SCALED = r"$g/T_\mathrm{K0}$"
LABELS = {
    "2a": (r"$\eta$", TEMPERATURE),
    "2b": (r"$\eta$", LENGTH),
    "2c": (SCALED, TEMPERATURE),
    "2d": (SCALED, LENGTH),
    "3a": (SCALED, r"$\hbar\omega_\mathrm{c}\,\delta N_\mathrm{ph}/(k_\mathrm{B}T_\mathrm{K0})$"),
    "3b": (r"$\eta$", r"$S_\mathrm{EE}$"),
    "4": (SCALED, TEMPERATURE),
}
STEPS = {  # between the ticks
    "2a": (0.5, 0.005),
    "2b": (0.5, 0.01),
    "2c": (0.004, 0.002),
    "2d": (0.005, 0.01),
    "3a": (0.005, 5e-4),
    "3b": (0.5, 0.01),
    "4": (0.002, 0.002),
}
BOX = {"fontsize": 7, "frameon": True, "fancybox": False, "edgecolor": "black", "framealpha": 1}  # legends


def panel(fig: plt.Figure, name: str, table: pd.DataFrame) -> plt.Axes:
    """Axes with the curves of a panel. Fig. 4 has those of Fig. 2(c)."""
    published = PANELS["2c" if name == "4" else name]
    limits = published.axes.x_values, published.axes.y_values
    ticks = [np.arange(low, high + step / 2, step) for (low, high), step in zip(limits, STEPS[name], strict=True)]
    ax = plotting.framed_axes(
        fig, FRAMES[name], PAGES[name[0]], xlim=limits[0], ylim=limits[1], xticks=ticks[0], yticks=ticks[1],
        xlabel=LABELS[name][0], ylabel=LABELS[name][1],
    )  # fmt: skip
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_formatter("{x:g}")
    if name == "3a":
        ax.ticklabel_format(axis="y", scilimits=(-3, -3), useMathText=True)
    else:
        ax.yaxis.set_major_formatter("{x:g}")
    curves = table[table["panel"] == ("2c" if name == "4" else name)].groupby("curve")
    for color, (curve, (marker, _)) in zip(COLORS, published.curves.items(), strict=False):
        points = curves.get_group(curve)
        look = {"color": np.divide(color, 255), "marker": marker, "mfc": "none", "ms": 4.5, "mew": 0.7, "lw": 0.7}
        label = f"$j={curve[:-1] if name == '2a' else curve}$"
        ax.plot(points["x"], points["y"], **look, label=label, clip_on=False)
    return ax


def letter(ax: plt.Axes, text: str) -> None:
    ax.text(-0.15, 1, f"({text})", transform=ax.transAxes, ha="right", va="top", fontsize=11)


def draw_fig2(table: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(6.3, 4.69), layout="none")
    for name in ("2a", "2b", "2c", "2d"):
        ax = panel(fig, name, table)
        ax.legend(loc="upper left" if name in ("2a", "2c") else "lower left", **BOX)
        letter(ax, name[1])
    return fig


def draw_fig3(table: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(3.6, 5.68), layout="none")
    for name, corner in (("3a", "upper left"), ("3b", "upper right")):
        ax = panel(fig, name, table)
        ax.legend(loc=corner, **BOX)
        letter(ax, name[1])
    return fig


def draw_fig4(table: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(4.2, 3.3), layout="none")
    ax = panel(fig, "4", table)
    ax.legend(loc="upper left", bbox_to_anchor=(0.04, 0.95), **BOX)
    for color, (_, line) in zip(COLORS, table[table["panel"] == "4"].groupby("curve"), strict=True):
        ax.plot(line["x"], line["y"], "-.", color=np.divide(color, 255), lw=1.8, zorder=1)
    ax.text(0.06, 0.63, "non-Gaussian state", transform=ax.transAxes)
    ax.text(0.49, 0.26, "poor person scaling", transform=ax.transAxes)
    return fig


def draw(table: pd.DataFrame, folder: Path) -> None:
    with plotting.style(), plt.rc_context({"patch.linewidth": 0.5}):
        plotting.savefig(draw_fig2(table), folder / "fig2_cavity_kondo.pdf", close=True)
        plotting.savefig(draw_fig3(table), folder / "fig3_photons_entanglement.pdf", close=True)
        plotting.savefig(draw_fig4(table), folder / "fig4_poor_mans_scaling.pdf", close=True)
