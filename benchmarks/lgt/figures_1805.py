"""Figs. 1 to 6 of `arXiv:1805.05190`, with the size, places, limits, symbols and colors of the published panels.

The energies and correlations of matrix product states (MPS) are those of the paper, read from its figures.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt

from gaussianx import plotting

# Left, upper, right and lower edges of the pictures and of their panels in points, with Fig. 3 below Fig. 2
PAGES = {
    "1": (-3, 66, 600, 228),
    "2-3": (-3, 11, 600, 527),
    "4": (-12, -3, 600, 601),
    "5": (1, 0, 592, 240),
    "6": (-12, -2, 600, 272),
}
FRAMES = {
    "1a": (27.6, 72.6, 191.7, 204.3), "1b": (226.9, 72.3, 391.6, 203.7), "1c": (428.3, 72.7, 592.4, 204.0),
    "2a": (20.4, 26.7, 164.5, 156.6), "2b": (220.8, 26.7, 364.1, 157.2), "2c": (420.0, 26.0, 563.9, 157.4),
    "3a": (20.6, 192.4, 163.3, 327.7), "3b": (218.9, 191.7, 361.9, 328.2), "3c": (418.4, 191.4, 563.1, 328.2),
    "3d": (20.5, 371.0, 163.0, 503.6), "3e": (219.8, 370.6, 362.0, 504.5), "3f": (418.2, 371.0, 562.9, 504.8),
    "4a": (21.9, 2.6, 184.9, 129.2), "4b": (226.3, 2.1, 390.9, 129.2), "4c": (424.6, 1.8, 588.9, 123.4),
    "4d": (21.7, 152.2, 184.1, 275.9), "4e": (225.8, 150.5, 389.9, 275.8), "4f": (424.4, 150.4, 588.4, 275.2),
    "4g": (23.9, 306.9, 183.7, 433.2), "4h": (225.1, 306.2, 388.6, 433.7), "4i": (424.1, 305.6, 587.6, 433.5),
    "4j": (21.3, 459.0, 184.6, 581.5), "4k": (227.4, 458.6, 391.2, 580.9), "4l": (422.8, 458.0, 587.1, 580.8),
    "5a": (26.1, 12.7, 279.0, 208.5), "5b": (330.6, 12.1, 585.9, 208.5),
    "6a": (14.3, 10.7, 179.1, 117.7), "6b": (212.5, 11.0, 378.6, 117.4), "6c": (412.1, 10.4, 578.5, 117.7),
    "6d": (20.6, 144.9, 188.0, 251.6), "6e": (219.4, 144.4, 386.5, 252.1), "6f": (418.2, 144.6, 587.3, 252.4),
}  # fmt: skip
BLUE, ORANGE = "#0072bd", "#d95319"
BOX = {"frameon": True, "fancybox": False, "edgecolor": "black", "framealpha": 1}  # legends


class Page:
    """A picture of the paper with the table of its curves."""

    def __init__(self, name: str, table: pd.DataFrame | None = None):
        self.box = PAGES[name]
        left, top, right, bottom = self.box
        self.fig = plt.figure(figsize=((right - left) / 72, (bottom - top) / 72), layout="none")
        self.table = table

    def panel(self, name: str, at=(0.98, 0.96), ink: str = plotting.INK, **settings) -> plt.Axes:
        """Axes at the place of a panel, with its letter in a corner."""
        ax = plotting.framed_axes(self.fig, FRAMES[name], self.box, **settings)
        ax.tick_params(labelsize=6, length=2.5, pad=1.5)
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set_size(8)
            axis.labelpad = 0.5
        x, y = at
        side = "right" if x > 0.5 else "left"
        ax.text(x, y, f"({name[-1]})", transform=ax.transAxes, ha=side, va="top", fontsize=11, color=ink)
        return ax

    def points(self, figure: str, curve: str) -> tuple[pd.Series, pd.Series]:
        chosen = self.table[(self.table["figure"] == figure) & (self.table["curve"] == curve)]
        return chosen["x"], chosen["y"]

    def map(self, name: str, flux: xr.DataArray, title: str, bar: tuple[float, float], levels, colors, **settings):
        """Color map of the flux over time and link, and between the positions of `bar` its color bar with `levels`."""
        ax = self.panel(name, xlabel="$t$", ylabel="$n$", yticks=range(10, 100, 10), **settings)
        links = flux.sizes["link"]
        extent = (0, float(flux["time"][-1]), links + 0.5, 0.5)
        picture = ax.imshow(flux.T, extent=extent, aspect="auto", interpolation="nearest", **colors)
        _, top, _, bottom = FRAMES[name]
        side = plotting.framed_axes(self.fig, (bar[0], top, bar[1], bottom), self.box)
        self.fig.colorbar(picture, cax=side, ticks=levels, format="{x:g}")
        side.tick_params(labelsize=6, length=2, pad=1.5)
        side.set_title(title, fontsize=8, loc="center", pad=3)


def symbols(color: str, marker: str, size: float = 4, **settings) -> dict:
    return {"color": color, "marker": marker, "ls": "none", "mfc": "none", "ms": size, "mew": 0.8, **settings}


@plotting.style()
def draw_fig1(table: pd.DataFrame, published: pd.DataFrame, path: Path) -> None:
    page = Page("1", pd.concat([table, published[published["curve"].str.startswith("MPS")]]))
    legend = {"fontsize": 6, "title_fontsize": 6.5, "handlelength": 1.6, "labelspacing": 0.25, **BOX}

    distance = {"xlim": (0, 15), "xticks": range(0, 16, 3), "xlabel": r"$L\cdot g$"}
    ax = page.panel("1a", yscale="log", ylim=(1e-4, 1), ylabel=r"$\Delta$", **distance)
    ends = np.array([0, 15])
    ax.plot(ends, np.sqrt(np.pi) / 2 * np.exp(-ends / np.sqrt(np.pi)), "k-", lw=0.8, label="Continuum")
    for x, color in ((100, "red"), (400, "blue")):
        ax.plot(*page.points("1a", f"Gaussian, x = {x}"), color=color, lw=0.8, label=f"Gauss. ($x={x}$)")
    for x, color, marker in ((100, "lime", "x"), (400, "cyan", (6, 2))):
        ax.plot(*page.points("1a", f"MPS, x = {x}"), **symbols(color, marker, 3.5), label=f"MPS ($x={x}$)")
    ax.legend(title="$Q/g=1$", loc="lower right", **legend)

    ax = page.panel("1b", ylim=(0, 6), ylabel="$V_Q(L)/g$", **distance)
    colors = {0.125: BLUE, 0.25: ORANGE, 0.5: "#edb120", 0.75: "#7e2f8e", 1: "#77ac30", 2: "#4dbeee"}
    crosses = symbols("black", "x", 3)
    for mass, color in colors.items():
        ax.plot(*page.points("1b", f"Gaussian, m/g = {mass}"), color=color, label=f"{mass}")
        ax.plot(*page.points("1b", f"MPS, m/g = {mass}"), **crosses, label="MPS" if mass == 2 else None)
    ax.legend(title="$m/g$ (Gauss.)", loc="upper left", **legend)

    distance |= {"xlim": (0, 10.5), "xticks": range(11)}
    ax = page.panel("1c", (0.98, 0.9), ylim=(0, 14), ylabel="$V_Q(L)/g$", **distance)
    for charge, color in ((1.75, "blue"), (2.5, "red"), (3.25, "lime")):
        ax.plot(*page.points("1c", f"Gaussian, Q/g = {charge}"), color=color, label=f"{charge}")
        ax.plot(*page.points("1c", f"MPS, Q/g = {charge}"), **crosses, label="MPS" if charge == 3.25 else None)
    ax.legend(title="$Q/g$ (Gauss.)", loc="lower right", **legend)
    plotting.savefig(page.fig, path)


@plotting.style()
def draw_fig2_3(flux: xr.DataArray, path: Path) -> None:
    page = Page("2-3")
    colors = {"cmap": plotting.signed_colors()["cmap"], "vmin": -1, "vmax": 1}
    bars = {"a": (173.4, 183.4), "b": (372.9, 382.8), "c": (572.7, 582.7)}
    bars |= dict(zip("def", bars.values(), strict=True))
    title, levels = r"$\langle L_n\rangle$", (-1, -0.5, 0, 0.5, 1)
    for name in flux["panel"].values:
        page.map(name, flux.sel(panel=name), title, bars[name[1]], levels, colors, xticks=range(5, 31, 5))
    plotting.savefig(page.fig, path)


@plotting.style()
def draw_fig4(table: pd.DataFrame, path: Path) -> None:
    page = Page("4", table)
    legend = {"fontsize": 6.5, "labelspacing": 0.4, "handletextpad": 0.6, **BOX}
    gauss, mps = symbols("blue", (6, 2)), symbols("black", "o")
    distances = {"xlim": (0, 25), "xticks": range(0, 25, 4), "xlabel": "$L/a$"}

    distances["ylabel"] = r"$V_Q(L)/\varepsilon$"
    ax = page.panel("4a", (0.02, 0.98), ylim=(0, 3.1), yticks=np.arange(0, 3.1, 0.5), **distances)
    signs = ax.twinx()
    ax.tick_params(right=False)
    ax.tick_params(axis="y", colors=BLUE)
    ax.yaxis.label.set_color(BLUE)
    signs.set(ylim=(-1, 1), yticks=(-1, -0.5, 0, 0.5, 1))
    signs.tick_params(axis="y", colors=ORANGE, direction="in", labelsize=6, length=2.5, pad=1.5)
    signs.yaxis.set_major_formatter("{x:g}")
    handles = [
        *ax.plot(*page.points("4a", "Gaussian"), **gauss, label="Gauss. ($s_1=s_2=-1$)"),
        *ax.plot(*page.points("4a", "Gaussian, s1 = 1"), **symbols("red", "^"), label="Gauss. ($-s_1=s_2=-1$)"),
        *ax.plot(*page.points("4a", "MPS"), **mps, label="MPS"),
        *signs.plot(*page.points("4a", "MPS, s1"), **symbols("lime", "s"), label="$s_1$ (MPS)", clip_on=False),
        *signs.plot(*page.points("4a", "MPS, s2"), **symbols("magenta", "x"), label="$s_2$ (MPS)", clip_on=False),
    ]
    signs.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.98, 0.04), **legend | {"labelspacing": 0.3})
    for name, bottom, top, steps in (("4b", 0.5, 2, 4), ("4c", 0.5, 2.6, 5)):
        ticks = {"ylim": (bottom, top), "yticks": 0.5 * np.arange(1, steps + 1)}
        ax = page.panel(name, (0.02, 0.98), **ticks, **distances)
        ax.plot(*page.points(name, "Gaussian"), **gauss, label="Gauss.")
        ax.plot(*page.points(name, "MPS"), **mps, label="MPS")
        ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.04), **legend)

    for name, bottom, top, step in (
        ("4d", 0.05, 0.9, 0.1), ("4e", 0.05, 0.9, 0.1), ("4f", 0.07, 0.6, 0.1),
        ("4g", 0.08, 0.22, 0.02), ("4h", 0.1, 0.3, 0.05), ("4i", 0.07, 0.18, 0.02),
    ):  # fmt: skip
        ticks = step * np.arange(np.ceil(bottom / step - 1e-9), top / step + 1e-9)
        ax = page.panel(
            name, (0.02, 0.98), xlim=(0, 40), ylim=(bottom, top), xticks=range(0, 41, 5), yticks=ticks,
            xlabel="$n$", ylabel=r"$\langle\mathbf{L}_n^2\rangle$",
        )  # fmt: skip
        ax.plot(*page.points(name, "Gaussian"), "r-", lw=0.9, label="Gauss.")
        ax.plot(*page.points(name, "MPS"), "k-.", lw=0.9, label="MPS")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.93), **legend)

    for name in ("4j", "4k", "4l"):
        ticks = {"ylim": (-0.8, 0.05), "yticks": np.arange(-0.75, 0.01, 0.15)}
        ax = page.panel(name, (0.02, 0.98), **ticks, **distances | {"ylabel": "$C_2(L)$"})
        ax.plot(*page.points(name, "Gaussian"), **gauss, label="Gauss." if name != "4l" else "Gauss., $m=0.75$")
        if name == "4l":
            ax.plot(*page.points(name, "Gaussian, m = 0.5"), **symbols("red", "+"), label="Gauss., $m=0.5$")
        ax.plot(*page.points(name, "MPS"), **mps, label="MPS")
        ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.04), **legend)
    plotting.savefig(page.fig, path)


@plotting.style()
def draw_fig5(table: pd.DataFrame, path: Path) -> None:
    page = Page("5", table)
    looks = {"x": {"color": "red", "ls": "-."}, "y": symbols("blue", "o"), "z": symbols("black", "x", 3)}
    for name, limits, ticks in (
        ("5a", (-0.01, 0.006), np.arange(-10, 7, 2) / 1000),
        ("5b", (-0.2, 0.05), np.arange(-0.2, 0.051, 0.05)),
    ):
        ax = page.panel(name, xlim=(0, 40), ylim=limits, xticks=range(0, 41, 5), yticks=ticks, xlabel="$n$")
        for component, look in looks.items():
            label = rf"$C^{component}_\mathrm{{dyn}}$"
            ax.plot(*page.points(name, component), **look, label=label)
        ax.legend(title=r"$C^\alpha_\mathrm{dyn}(n_1,n)$", loc="lower right", fontsize=7, title_fontsize=7.5, **BOX)
        if name == "5a":
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3), useMathText=True)
            ax.yaxis.get_offset_text().set_fontsize(6)
    plotting.savefig(page.fig, path)


@plotting.style()
def draw_fig6(data: xr.Dataset, path: Path) -> None:
    page = Page("6")
    bars = {"6a": (184.0, 188.3), "6b": (383.5, 387.9), "6c": (583.4, 587.8)}
    for (name, bar), below in zip(bars.items(), ("6d", "6e", "6f"), strict=True):
        flux = data["flux"].sel(panel=name)
        label, ticks = r"$\langle\mathbf{L}_n^2\rangle$", np.arange(0.2, 1, 0.2)
        settings = {"at": (0.02, 0.98), "ink": "white", "xticks": range(3, 31, 3)}
        page.map(name, flux, label, bar, ticks, {"cmap": "jet"}, **settings)
        ax = page.panel(
            below, (0.02, 0.98), xlim=(0, 30), ylim=(-0.75, 0.05), xticks=range(5, 31, 5),
            yticks=np.arange(-0.75, 0.01, 0.15), xlabel="$t$", ylabel="$C_2(t)$",
        )  # fmt: skip
        ax.plot(data["fine_time"], data["C2"].sel(panel=name), color=BLUE, lw=0.4)
    plotting.savefig(page.fig, path)
