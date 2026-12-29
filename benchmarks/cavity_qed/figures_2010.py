"""Figs. 1 to 3, S1 and S2 of `arXiv:2010.03583` from the arrays in `data/`.

The panels have the places, limits and colors of the published ones.
"""

from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from digitize_2010_03583 import MOMENTA
from gaussianx import plotting

COUPLINGS = {"2a": 0.1, "2b": 1, "2c": 10, "2d": 100}
PAGES = {"1": (5.0, 4.88), "2": (7.2, 4.33), "3": (6.4, 3.43), "S1": (4.4, 2.35), "S2": (5.4, 5.1)}  # inches
PLACES = {  # left, bottom, width and height in units of the page
    "1a": (0.096, 0.817, 0.884, 0.181),
    "1b": (0.096, 0.092, 0.884, 0.725),
    "2a": (0.059, 0.538, 0.275, 0.458),
    "2b": (0.381, 0.538, 0.275, 0.458),
    "2c": (0.059, 0.080, 0.275, 0.458),
    "2d": (0.381, 0.080, 0.275, 0.458),
    "2e": (0.715, 0.080, 0.275, 0.916),
    "3a": (0.071, 0.138, 0.459, 0.855),
    "3b": (0.530, 0.138, 0.459, 0.855),
    "S1": (0.123, 0.183, 0.852, 0.798),
    "S2 g=2": (0.075, 0.526, 0.408, 0.345),
    "S2 g=5": (0.579, 0.526, 0.408, 0.345),
    "S2 g=10": (0.075, 0.065, 0.408, 0.345),
    "S2 g=50": (0.579, 0.065, 0.408, 0.345),
}

NAVY, RED, GRAY, OCEAN, SKY = "#210F63", "#C01E48", "#A0A0A0", "#0F50A5", "#CFE0F5"
MOMENTUM = LinearSegmentedColormap.from_list("momentum", np.divide([*MOMENTA.values()], 255))
STRENGTH = LinearSegmentedColormap.from_list(
    "strength", [(0, "white"), (0.3, "white"), (0.57, "#E0EDFE"), (0.78, "#D6DFFC"), (1, "#B7C2FF")]
)
WHITE = {"fc": "white", "ec": "none", "pad": 1}
RINGS = {"color": RED, "ls": ":", "lw": 0.7, "marker": "o", "mfc": "white", "mew": 0.8}


def place(fig: plt.Figure, name: str, **settings) -> Axes:
    ax = fig.add_axes(PLACES[name])
    plotting.box_axes(ax)
    ax.set(**settings)
    return ax


def sketch(
    ax: Axes, bounds: tuple, x: np.ndarray, potential: np.ndarray, minima: tuple, half_width: float, height: float
) -> None:
    """A potential with four levels in each of its wells and the density of a localized state.

    Each well has the `half_width`, and the barrier between two wells has the `height`.
    """
    small = ax.inset_axes(bounds)
    small.axis("off")
    small.plot(x, potential, color="black", lw=1.4)
    for minimum in minima:
        near = np.abs(x - minimum) < half_width
        density = 0.65 * np.exp(-((7 * (x - minimum) / half_width) ** 2))
        inside = near & (density > potential)
        small.fill_between(x[inside], density[inside], color=SKY, lw=0)
        small.plot(x[inside], density[inside], color=OCEAN, lw=0.7)
        for level in height * np.array([0.1, 0.3, 0.5, 0.7]):
            ends = x[near & (potential < level)][[0, -1]]
            small.hlines(level, *ends, color=OCEAN, lw=0.8)


def bands(ax: Axes, k: np.ndarray, energies: np.ndarray) -> None:
    """Energies `[k, level]` as lines whose color shows the momentum."""
    starts = range(0, len(k) - 1, 4)
    pieces = [np.column_stack([k[i : i + 5], level[i : i + 5]]) for level in energies.T for i in starts]
    colors = np.tile([abs(k[i + 2]) for i in starts], energies.shape[1])
    ax.add_collection(LineCollection(pieces, array=colors, cmap=MOMENTUM, lw=1.0, capstyle="round"))


def draw_fig1(data: xr.Dataset) -> plt.Figure:
    fig = plt.figure(figsize=PAGES["1"], layout="none")
    top, bottom = (place(fig, name, xscale="log") for name in ("1a", "1b"))
    top.pcolormesh(data.g, [0, 1], np.tile(np.linspace(0, 1, len(data.g)), (2, 1)), cmap=STRENGTH, shading="gouraud")
    top.plot(data.g, data.xi_linear, color="black")
    top.text(0.86, 0.36, r"$\propto 1/g^{1/2}$", transform=top.transAxes)
    top.set(xlim=(0.01, 100), ylim=(0, 0.461), ylabel=r"$\xi_g$")
    top.set_yticks([0, 0.2, 0.4], ["0", "0.2", "0.4"])
    top.tick_params(labelbottom=False)
    for k in data.k.to_numpy()[::-1]:
        bottom.plot(data.g, data.energy.sel(k=k), color=MOMENTUM(k), lw=0.9)
    bottom.set(xlim=(0.01, 100), ylim=(0.05, 5), yscale="log")
    bottom.set(xlabel=r"coupling strength $g/\omega_c$", ylabel="energy")
    bottom.text(0.89, 0.48, r"$\propto 1/g$", transform=bottom.transAxes)

    x = np.linspace(-0.12, 3.12, 400)
    sketch(bottom, (0.73, 0.79, 0.23, 0.17), x, (1 + np.cos(2 * np.pi * x)) / 2, (0.5, 1.5, 2.5), 0.5, 1)
    bottom.text(0.845, 0.74, "ESC", ha="center", transform=bottom.transAxes)
    bar = bottom.inset_axes((0.145, 0.1, 0.027, 0.19))
    bar.imshow(np.linspace(0, 1, 256)[:, None], cmap=MOMENTUM, origin="lower", aspect="auto")
    bar.set(xticks=[], yticks=[0, 255], yticklabels=["0", r"$\pi/d$"], ylabel="$k$")
    bar.tick_params(length=0)
    return fig


def draw_fig2(data: xr.Dataset) -> plt.Figure:
    fig, k = plt.figure(figsize=PAGES["2"], layout="none"), data.k.to_numpy()
    momentum = {"xlim": (-1.04, 1.04), "xticks": [-1, 0, 1], "xticklabels": [r"$-\pi/d$", "0", r"$\pi/d$"]}
    limits = {"2a": (-0.112, 5.268), "2b": (-0.112, 5.268), "2c": (-0.018, 0.843), "2d": (-0.0022, 0.1054)}
    for panel, g in COUPLINGS.items():
        ax = place(fig, panel, **momentum, ylim=limits[panel])
        ax.plot(k, data.energy.sel(g=0), color=GRAY, lw=0.6, ls=(0, (3, 2)))
        bands(ax, k, data.energy.sel(g=g).to_numpy())
        label = f"({panel[1]})"
        ax.text(0.03, 0.9, label, transform=ax.transAxes, bbox=WHITE)
        title = rf"$g/\omega_c = 10^{{{round(np.log10(g))}}}$" if g in (0.1, 100) else rf"$g/\omega_c = {g}$"
        ax.text(0.5, 0.92, title, ha="center", transform=ax.transAxes, bbox=WHITE)
        ax.set_ylabel(r"energy [$\times 10^{-2}$]" if panel == "2d" else "energy", labelpad=1)
        ticks = {"2c": np.arange(0, 0.8, 0.2), "2d": np.arange(0, 0.1, 0.02)}.get(panel, np.arange(6))
        ax.set_yticks(ticks, [f"{100 * tick if panel == '2d' else tick:.1g}" for tick in ticks])
        if panel in ("2a", "2b"):
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("wavevector $k$", labelpad=1)

    ax = place(fig, "2e", **momentum, ylim=(0.0014, 0.4734), yticks=[0.1, 0.2, 0.3, 0.4])
    bands(ax, k, data.energy_lowest.sel(model="exact").T.to_numpy())
    ax.plot(k, data.energy_lowest.sel(model="coulomb").T, color=RED, lw=0.9, ls=":")
    ax.plot(k, data.energy_lowest.sel(model="ad").T, color="black", lw=0.9, ls="--")
    sample = {"extent": (0.04, 0.25, 0.2335, 0.2365), "transform": ax.transAxes, "aspect": "auto"}
    ax.imshow(np.abs(np.linspace(-1, 1, 64))[None], cmap=MOMENTUM, **sample)
    ax.plot([0.04, 0.25], [0.185, 0.185], color=RED, ls=":", transform=ax.transAxes)
    ax.plot([0.04, 0.25], [0.135, 0.135], color="black", ls="--", transform=ax.transAxes)
    for y, name in ((0.235, "Exact"), (0.185, "Coulomb gauge"), (0.135, "AD frame")):
        ax.text(0.28, y, name, va="center", transform=ax.transAxes)
    ax.annotate("", (0.86, 0.035), (0.86, 0.95), xycoords="axes fraction", arrowprops={"arrowstyle": "->", "lw": 1.6})
    ax.text(0.82, 0.92, "$g$ increase", ha="right", va="center", transform=ax.transAxes)
    ax.text(0.05, 0.95, "(e)", transform=ax.transAxes)
    ax.set_xlabel("wavevector $k$", labelpad=1)
    ax.set_ylabel("energy", labelpad=1)
    return fig


def draw_fig3(data: xr.Dataset) -> plt.Figure:
    fig = plt.figure(figsize=PAGES["3"], layout="none")
    for panel, well, barrier in (("3a", "deep", 0.7), ("3b", "shallow", 0.35)):
        ax = place(fig, panel, xscale="log", yscale="log", xlim=(0.01, 100), ylim=(0.05, 3.7))
        ax.plot(data.g_ad, data.energy_ad.sel(well=well), color=NAVY, lw=0.9)
        ax.plot(data.g_pzw, data.energy_pzw.sel(well=well), **RINGS, ms=2.8)
        ax.set_yticks([0.1, 0.5, 1], ["0.1", "0.5", "1"] if panel == "3a" else [])
        ax.set_xlabel(r"coupling strength $g/\omega_c$")
        ax.text(0.015, 0.93, f"({panel[1]})", transform=ax.transAxes, zorder=5, bbox=WHITE)
        x = np.linspace(-1, 1, 400) * np.sqrt(1 + barrier**-0.5)
        left, width = (0.09, 0.34) if panel == "3a" else (0.02, 0.46)
        sketch(ax, (left, 0.22, width, 0.3), x, barrier * (x**2 - 1) ** 2, (-1, 1), 1, barrier)
        ax.text(0.26, 0.49, "ESC", ha="center", transform=ax.transAxes)
        ax.plot([], [], color=NAVY, label="AD frame")
        ax.plot([], [], **RINGS, ms=2.8, label="PZW frame")
        ax.legend(loc="lower left", borderaxespad=0.2)
    fig.axes[0].set_ylabel("energy", labelpad=1)
    fig.axes[1].set_xticks([0.1, 1, 10, 100])  # The first label would cover the last one of (a).
    return fig


def draw_figS1(data: xr.Dataset) -> plt.Figure:
    fig = plt.figure(figsize=PAGES["S1"], layout="none")
    ax = place(fig, "S1", xscale="log", xlim=(0.01, 100), ylim=(0, 0.55), yticks=np.arange(0, 0.6, 0.1))
    ax.plot(data.g, data.xi_circular, color="black", label="Circular polarization")
    ax.plot(data.g, data.xi_linear, color=RED, ls="--", label="Linear polarization")
    ax.set(xlabel=r"coupling strength $g/\omega_c$", ylabel=r"$\xi_g$")
    ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.text(0.73, 0.14, r"$\propto 1/g$", ha="right", transform=ax.transAxes)
    ax.text(0.84, 0.28, r"$\propto 1/g^{1/2}$", color=RED, transform=ax.transAxes)
    ax.legend(loc="upper left")
    return fig


def draw_figS2(data: xr.Dataset) -> plt.Figure:
    fig = plt.figure(figsize=PAGES["S2"], layout="none")
    axes = {2: (-0.05, 3.5, 0.5), 5: (-0.022, 1, 0.2), 10: (-0.0103, 0.5, 0.1), 50: (-0.0102, 0.2, 0.05)}
    for g, (bottom, height, step) in axes.items():
        ax = place(fig, f"S2 g={g}", xlim=(0, 100), ylim=(bottom, height), yticks=np.arange(0, 1.01 * height, step))
        for frame, look in (("ad", {"color": NAVY, "lw": 0.9}), ("pzw", {**RINGS, "ms": 2.2, "mew": 0.6})):
            levels = data.energy.sel(frame=frame, g=g)
            ax.plot(data.cutoff, np.pad(levels, ((0, 0), (1, 0))), **look)  # with the ground state at zero
        ax.set_title(rf"$g/\omega_c = {g}$", loc="center", pad=3)
        ax.set_xlabel("photon-number cutoff $n_c$", labelpad=1)
        ax.set_ylabel(r"energy $E - E_0$", labelpad=1)
    lines = fig.axes[0].lines
    fig.legend([lines[0], lines[-1]], ["AD frame", "PZW frame"], loc="upper center", ncols=1)
    return fig


def draw(data: dict[str, xr.Dataset], folder: Path) -> None:
    with plotting.style():
        for name, figure in (
            ("fig1_periodic_spectrum", draw_fig1(data["fig1"])),
            ("fig2_bands_and_tb", draw_fig2(data["fig2"])),
            ("fig2_stated_depth", draw_fig2(data["fig2_stated_depth"])),
            ("fig3_double_well", draw_fig3(data["fig3"])),
            ("figS1_polarization_xi", draw_figS1(data["fig1"])),
            ("figS2_cutoff_convergence", draw_figS2(data["figS2"])),
        ):
            plotting.savefig(figure, folder / f"repro_{name}.pdf", close=True)
