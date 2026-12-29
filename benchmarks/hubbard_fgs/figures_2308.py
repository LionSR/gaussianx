"""Figs. 1 to 6 of `arXiv:2308.06700` from the table `data/figures.csv`.

The panels have the places, limits, symbols and colors of the published ones.
"""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from gaussianx import plotting

PAGES = {"1": (921, 398), "2": (921, 704), "3": (921, 399), "4": (921, 704), "5": (934, 556), "6": (935, 704)}
FRAMES = {  # left, upper, right and lower edge
    "1a": (80, 43.5, 448.5, 313), "1b": (514, 43.5, 882.5, 313),
    "1a inset": (211.5, 60, 313, 141), "1b inset": (650.5, 61, 750, 141),
    "2a": (105, 43, 473.5, 298), "2b": (539, 43, 907.5, 298),
    "2c": (105, 365.5, 473.5, 620.5), "2d": (539, 365.5, 907.5, 620.5),
    "3a": (93, 44.5, 461.5, 314), "3b": (538, 44.5, 906, 314),
    "4a": (105, 42, 473.5, 297), "4b": (539, 42, 907.5, 297),
    "4c": (105, 365.5, 473.5, 620.5), "4d": (539, 365.5, 907.5, 620.5),
    "5a": (88, 7, 442.5, 241), "5b": (88, 241, 442.5, 474.5), "5c": (541, 7, 910, 474.5),
    "6a": (85, 42, 453.5, 297), "6b": (83, 365.5, 451.5, 620.5),
    "6c": (547.5, 42, 916, 297), "6d": (547.5, 365.5, 916, 620.5),
}  # fmt: skip
BURGUNDY, GREEN, BLUE = "#a2142f", "#008000", "#0072bd"
COLORS = {20: "red", 40: "blue", 60: "black", 4: BURGUNDY, 6: GREEN, 8: BLUE, 10: "black"}  # of the lengths
MARKERS = {20: "o", 40: "+", 60: "s", 4: "o", 6: "x", 8: "+", 10: "s"}
BOX = {"frameon": True, "fancybox": False, "edgecolor": "black", "framealpha": 1}  # legends
ATTRACTION = {"xlim": (-12, 0), "xticks": range(-12, 1, 2)}
PERCENT = {"ylim": (0, 0.05), "yticks": (0, 0.02, 0.04), "yticklabels": ("0", "2%", "4%")}


class Page:
    """A figure of the paper with the table of its curves."""

    def __init__(self, number: str, table: pd.DataFrame):
        self.size = PAGES[number]
        self.fig = plt.figure(figsize=(6.3, 6.3 * self.size[1] / self.size[0]), layout="none")
        self.table = table

    def panel(self, name: str, letter: str = "", at=(0.02, 0.97), **settings) -> plt.Axes:
        ax = plotting.framed_axes(self.fig, FRAMES[name], (0, 0, *self.size), **settings)
        ax.tick_params(labelsize=10)
        x, y = at
        ax.text(
            x, y, letter, transform=ax.transAxes, fontsize=11.5,
            ha="left" if x < 0.5 else "right", va="bottom" if y < 0.5 else "top",
        )  # fmt: skip
        return ax

    def curves(self, name: str, method: str, key: str = "L"):
        """Couplings and values of the curves in a panel, for every length or filling."""
        chosen = self.table[(self.table["panel"] == name) & (self.table["method"] == method)]
        for value, curve in chosen.groupby(key):
            yield value, curve["U"], curve["value"]


def symbols(L: int) -> dict:
    return {"color": COLORS[L], "marker": MARKERS[L], "mfc": "none", "ms": 4, "mew": 0.9}


def draw_fig1(table: pd.DataFrame) -> plt.Figure:
    page = Page("1", table)
    styles = {20: "--", 40: "-.", 60: "-", 4: "--", 6: "-.", 8: ":", 10: "-"}
    for name, title, top, color, style, end, limits, ticks in (
        ("1a", "1D", 8, "magenta", ":", -9.95, (6.6893, 6.7703), (6.7, 6.75)),
        ("1b", "2D", 4, "#bf00bf", "--", -9.9, (3.4848, 3.6532), (3.5, 3.6)),
    ):
        ax = page.panel(
            name, f"({name[1]})", (0.02, 0.04), title=title, xlabel="$U/t$",
            xlim=(-10, 0), ylim=(0, top), xticks=range(-10, 1, 2), yticks=np.linspace(0, top, 5),
        )  # fmt: skip
        ax.yaxis.set_major_formatter("{x:g}")
        inset = page.panel(name + " inset", xlim=(-10, end), ylim=limits, xticks=(-10, end), yticks=ticks)
        inset.xaxis.set_major_formatter("{x:g}")
        inset.tick_params(labelsize=7.5, length=2, pad=2)
        circles = {"color": color, "marker": "o", "mfc": "none", "ms": 4.5}
        for L, U, binding in page.curves(name, "FGS"):
            for axes in (ax, inset):
                axes.plot(U, binding, styles[L], color=COLORS[L], lw=1, label=f"$L={L}$")
        for _, U, binding in page.curves(name, "infinite"):
            ax.plot(U, binding, style, label="exact", clip_on=False, zorder=3, **circles)
            inset.plot(U, binding, ":", color=color)
            inset.plot(U.iloc[0], binding.iloc[0], clip_on=False, zorder=3, **circles)
        ax.legend(loc="upper right", fontsize=7.5, handlelength=1.8, handletextpad=0.5, borderaxespad=0.4, **BOX)
        if name == "1a":
            ax.set_ylabel("$E_b/t$")
    return page.fig


def draw_energies(number: str, table: pd.DataFrame, L: int, label: str, method: str) -> plt.Figure:
    """Figs. 2 and 4."""
    page = Page(number, table)
    for energies, errors, title, limits, ticks in (
        ("a", "c", r"$\rho=1/4$", (-3.5, -0.5), (-3, -2, -1)), ("b", "d", r"$\rho=1/2$", (-7, -1), (-6, -4, -2)),
    ):  # fmt: skip
        ax = page.panel(
            number + energies, f"$L={L}$ ({energies})", (0.98, 0.03),
            title=title, ylim=limits, yticks=ticks, **ATTRACTION,
        )  # fmt: skip
        for kind, name, style in (("FGS", "GS", "-"), (method, method, ":")):
            for _, U, energy in page.curves(number + energies, kind):
                ax.plot(U, energy, style, color="black", label=name)
        lower = page.panel(number + errors, f"({errors})", (0.98, 0.97), xlabel="$U/t$", **PERCENT, **ATTRACTION)
        for size, U, error in page.curves(number + errors, "error"):
            lower.plot(U, error, ":", label=f"$L={size}$", clip_on=False, **symbols(size))
        if energies == "a":
            ax.set_ylabel(label)
            lower.set_ylabel(rf"$|\Delta E/E_\mathrm{{{method}}}|$")
            for axes in (ax, lower):
                axes.legend(loc="upper left", fontsize=8.5, borderaxespad=0.5, **BOX)
    return page.fig


def draw_double_occupancy(page: Page, name: str, method: str, letter: str, at, legend: str, **settings) -> plt.Axes:
    """Dashed lines of the Gaussian states and symbols of the reference, of which the legend names one."""
    ax = page.panel(name, letter, at, ylabel="$d$", **settings, **ATTRACTION)
    for L, U, double in page.curves(name, "FGS"):
        ax.plot(U, double, "--", color=COLORS[L], label=f"$L={L}$, GS" if legend == "FGS" else None)
    for L, U, double in page.curves(name, method):
        style = symbols(L) | {"ms": 3}
        ax.plot(U, double, ls="none", label=f"$L={L}$, {method}" if legend == method else None, clip_on=False, **style)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    return ax


def draw_fig3(table: pd.DataFrame) -> plt.Figure:
    page = Page("3", table)
    for name, title, limits, legend in (
        ("3a", r"$\rho=1/4$", (0, 0.25), "FGS"), ("3b", r"$\rho=1/2$", (0.2, 0.5), "exact"),
    ):  # fmt: skip
        ax = draw_double_occupancy(
            page, name, "exact", f"({name[1]})", (0.98, 0.97), legend,
            title=title, xlabel="$U/t$", ylim=limits, yticks=np.arange(*limits, 0.1).round(1),
        )  # fmt: skip
        if name == "3b":
            ax.set(ylabel="", yticks=(0.2, 0.3, 0.4, 0.5))
    return page.fig


def draw_fig5(table: pd.DataFrame) -> plt.Figure:
    page = Page("5", table)
    draw_double_occupancy(
        page, "5a", "QMC", r"(a) $\rho=1/4$", (0.98, 0.97), "FGS", ylim=(0, 0.25), yticks=(0.1, 0.2), xticklabels=()
    )
    draw_double_occupancy(
        page, "5b", "QMC", r"(b) $\rho=1/2$", (0.98, 0.97), "QMC",
        xlabel="$U/t$", ylim=(0.2, 0.5), yticks=(0.2, 0.3, 0.4, 0.5),
    )  # fmt: skip
    ticks = range(-14, 1, 2)
    ax = page.panel(
        "5c", "(c)", (0.98, 0.97), xlabel="$U/t$", ylabel="$d$",
        xlim=(-14.5, 0.2), ylim=(-0.01, 0.41), yticks=np.arange(5) / 10,
        xticks=ticks, xticklabels=[r"$-\infty$", *(f"${U}$" for U in ticks[1:])],
    )  # fmt: skip
    for rho, U, double in page.curves("5c", "FGS", "rho"):
        ax.plot(U, double, ":", color=shade(rho), marker="o", ms=2.5)
    for rho, _, (strong, free) in page.curves("5c", "limit", "rho"):
        ax.plot(-14, strong, "s", color=shade(rho), ms=5)
        ax.plot(0, free, "o", color=shade(rho), ms=6.5, clip_on=False, zorder=3)
    axis = {"color": "black", "lw": 1, "transform": ax.get_xaxis_transform(), "clip_on": False}
    for x in (-13.15, -12.9):  # The axis is broken there.
        ax.plot([x - 0.2, x + 0.2], [-0.012, 0.012], **axis)
    return page.fig


def shade(rho: float) -> tuple[float, float, float]:
    """From black through red to orange."""
    return min(4 * rho, 1), max(4 * rho - 1, 0), 0


def draw_fig6(table: pd.DataFrame) -> plt.Figure:
    page = Page("6", table)
    ax = page.panel("6a", "(a)", title="1D", ylabel="$E/L$", ylim=(-7, 0), yticks=range(-6, 1, 2), **ATTRACTION)
    rings = {1 / 8: BURGUNDY, 1 / 4: BLUE, 3 / 8: GREEN, 1 / 2: "black"}
    for method, style, name in (("FGS", "-", "GS"), ("exact", ":", "exact")):
        for rho, U, energy in page.curves("6a", method, "rho"):
            ax.plot(U, energy, style, color=rings[rho], label=name if rho == 1 / 2 else None)
    ax.legend(loc="lower right", fontsize=8.5, borderaxespad=0.5, **BOX)

    ax = page.panel(
        "6b", "(b)", xlabel="$U/t$", ylabel=r"$|\Delta E/E_\mathrm{exact}|$",
        ylim=(0, 0.08), yticks=(0, 0.04, 0.08), yticklabels=("0", "4%", "8%"), **ATTRACTION,
    )  # fmt: skip
    for rho, U, error in page.curves("6b", "error", "rho"):
        label = rf"$\rho_\uparrow={Fraction(rho)}$"
        ax.plot(U, error, ":", color=rings[rho], marker="o", mfc="none", ms=3, label=label, clip_on=False)
    ax.legend(loc="upper right", fontsize=7.5, borderaxespad=0.5, **BOX)

    ax = page.panel("6c", "(c)", title="2D", ylabel="$E/L^2$", ylim=(-7, 0), yticks=range(-6, 1, 2), **ATTRACTION)
    for (rho, U, energy), color in zip(
        page.curves("6c", "FGS", "rho"), (BURGUNDY, BLUE, "#77ac30", "black"), strict=True
    ):
        ax.plot(U, energy, color=color, label=rf"$\rho_\uparrow={rho:g}$")
    ax.legend(loc="lower right", fontsize=7.5, borderaxespad=0.5, **BOX)

    ax = page.panel(
        "6d", "(d)", xlabel="$U/t$", ylabel=r"$\tilde d$",
        xlim=(0, 13), ylim=(0, 0.4), xticks=range(0, 13, 2), yticks=np.arange(5) / 10,
    )  # fmt: skip
    for _, U, double in page.curves("6d", "FGS"):
        ax.plot(U, double, ":", color="black", marker="o", ms=2.5)
    return page.fig


def draw(table: pd.DataFrame, folder: Path) -> None:
    settings = {"lines.linewidth": 1, "axes.labelsize": 12, "axes.titlesize": 13, "axes.titlelocation": "center"}
    with plotting.style(), plt.rc_context(settings):
        figures = {
            "fig1_binding_energy": draw_fig1(table),
            "fig2_rings": draw_energies("2", table, 60, "$E/L$", "exact"),
            "fig3_rings_double_occupancy": draw_fig3(table),
            "fig4_squares": draw_energies("4", table, 10, "$E/L^2$", "QMC"),
            "fig5_squares_double_occupancy": draw_fig5(table),
            "fig6_different_fillings": draw_fig6(table),
        }
        for name, fig in figures.items():
            plotting.savefig(fig, folder / f"{name}.pdf", close=True)
