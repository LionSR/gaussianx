r"""Figures of `arXiv:1707.05902v1` with their panels.

`FIGURES` names the function that draws a figure and the files of `data/` that this function takes.
"""

from collections.abc import Iterable
from functools import partial

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx.plotting import BLUE, INK, RUST, TEAL, box_spines

LEGEND = {"frameon": True, "fancybox": False, "fontsize": 8}
MOMENTUM = {"xlabel": "$k$", "xlim": (0, np.pi), "xticks": [0, 1, 2, 3]}
ENERGY = {"ylabel": "$E_k$", "ylim": (-10, 0), "yticks": [-10, -5, 0]}
RESIDUE = {"ylabel": "$Z_k$", "ylim": (0, 1), "yticks": [0, 0.5, 1]}
COUPLINGS = {
    0.5: {"color": BLUE},
    1.0: {"color": RUST, "marker": "^"},
    1.5: {"color": INK, "marker": "o"},
    2.0: {"color": TEAL, "marker": "s"},
}


def frame(axes: Iterable[Axes]) -> None:
    for ax in axes:
        box_spines(ax)
        ax.tick_params(direction="in", top=True, right=True)


def letter(ax: Axes, text: str, x: float = 0.04, y: float = 0.9) -> None:
    ax.text(x, y, f"({text})", transform=ax.transAxes, fontsize=10)


def draw_bands(axes: Iterable[Axes], bands: pd.DataFrame, model: str) -> None:
    """Energy and weight of the bare electron at the momenta of the 50-site ring below π.

    Dashed: the state at the largest momentum, followed to smaller ones, where it is not the lowest state.
    """
    bands = bands[(bands["model"] == model) & (bands["n"] == 50)]
    on_ring = np.abs(bands["k"] * 25 / np.pi - np.round(bands["k"] * 25 / np.pi)) < 1e-9
    bands = bands[on_ring & (bands["k"] < 3.1)]
    style = {"lw": 0.9, "ms": 3.5, "mfc": "none", "mew": 0.7}
    for g, look in COUPLINGS.items():
        curve = bands[bands["g"] == g]
        higher = curve["energy_followed"] - curve["energy"] > 1e-3
        followed = curve[higher | higher.shift(1, fill_value=False) | higher.shift(-1, fill_value=False)]
        for ax, name in zip(axes, ("energy", "residue"), strict=True):
            ax.plot(curve["k"], curve[name], label=f"$g = {g:g}$", **style, **look)
            ax.plot(followed["k"], followed[f"{name}_followed"], color=look["color"], ls=(0, (2, 1.5)), lw=0.9)


def holstein_bands(bands: pd.DataFrame, crossover: pd.DataFrame) -> Figure:
    """Fig. 1: (a) energies, (b) weights of the bare electron, (c, d) both at zero momentum against the coupling."""
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 5.0))
    draw_bands(axes[0], bands, "Holstein")
    axes[0, 0].legend(loc="lower right", bbox_to_anchor=(1.0, 0.17), **LEGEND)
    axes[0, 1].legend(loc="center right", **LEGEND)
    axes[0, 0].set(**MOMENTUM, **ENERGY)
    axes[0, 1].set(**MOMENTUM, **RESIDUE)
    curve = crossover[crossover["n"] == 50][1::2]  # the published lines have a corner at every multiple of 0.1
    for ax, name, start in zip(axes[1], ("energy", "residue"), (-2.0, 1.0), strict=True):
        ax.plot([0, *2 * curve["g"] ** 2], [start, *curve[name]], color=BLUE, lw=0.9)
        ax.set(xlabel=r"$g^2/(\omega_0 t_0)$", xlim=(0, 8), xticks=[0, 2, 4, 6, 8])
    axes[1, 0].set(ylabel="$E_0$", ylim=(-8, -2), yticks=[-8, -6, -4, -2])
    axes[1, 1].set(ylabel="$Z_0$", ylim=(0, 1), yticks=[0, 0.5, 1])
    for ax, text in zip(axes.flat, "abcd", strict=True):
        letter(ax, text, y=0.06)
    frame(axes.flat)
    return fig


def ssh_bands(bands: pd.DataFrame) -> Figure:
    """Fig. 3: (a) energies and (b) weights of the bare electron."""
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5))
    draw_bands(axes, bands, "SSH")
    axes[0].set(**MOMENTUM, **ENERGY)
    axes[1].set(**MOMENTUM, **RESIDUE)
    axes[1].legend(loc="upper right", **LEGEND)
    for ax, text in zip(axes, "ab", strict=True):
        letter(ax, text)
    frame(axes)
    return fig


def clouds(data: xr.Dataset, *, panels: tuple[str, str], ylims, zlims) -> Figure:
    """Figs. 2 and 4: (a, b) means of x and p around the electron, (c, d) correlations of x at two sites."""
    fig = plt.figure(figsize=(6.0, 5.0), layout="none")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.98, bottom=0.03, wspace=0.28, hspace=0.22)
    x, y = np.meshgrid(data["site"], data["other_site"], indexing="ij")
    for i, name in enumerate(panels):
        cloud = data.sel(panels=name)
        ax = fig.add_subplot(2, 2, i + 1)
        for quadrature, look in {"x": {"color": BLUE}, "p": {"color": RUST, "ls": "--"}}.items():
            label = rf"$\langle {quadrature}_i \rangle$"
            ax.plot(cloud["site"], cloud["mean"].sel(quadrature=quadrature), lw=0.9, label=label, **look)
        ax.set(xlabel="lattice site", xlim=(-25, 24), ylim=ylims[i][:2], yticks=ylims[i][2])
        ax.legend(loc="center right" if panels[0][0] == "2" else "upper right", **LEGEND)
        letter(ax, "ab"[i])
        frame([ax])
        with plt.rc_context({"grid.linestyle": ":", "grid.linewidth": 0.5}):
            surface = fig.add_subplot(2, 2, i + 3, projection="3d")
        z = cloud["covariance"].sel(quadrature="x").to_numpy()
        surface.plot_surface(x, y, z, cmap="viridis", rcount=50, ccount=50, lw=0.15, edgecolor=INK)
        surface.set(xlim=(24, -25), ylim=(-25, 24), zlim=zlims[i][:2], zticks=zlims[i][2])
        surface.set(xticks=[20, 0, -20], yticks=[-20, 0, 20])
        surface.set_xlabel("lattice site", labelpad=-6)
        surface.set_ylabel("lattice site", labelpad=-6)
        surface.zaxis.set_ticks_position("lower")
        for axis in (surface.xaxis, surface.yaxis, surface.zaxis):
            axis.set_pane_color("white")
        surface.tick_params(pad=-2, labelsize=8)
        surface.view_init(elev=14, azim=-62)
        surface.set_box_aspect((1.25, 1, 0.8), zoom=1.12)
        surface.text2D(0.04, 0.86, f"({'cd'[i]})", transform=surface.transAxes, fontsize=10)
    return fig


def spectra(lines: pd.DataFrame) -> Figure:
    """Fig. 5: spectra after one electron is added, at the frequencies 2πj/T joined by straight lines."""
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5))
    for ax, model, top in zip(axes, "HS", (27, 24), strict=True):
        for name, g, look in (("B", 0.5, {"color": BLUE}), ("R", 1, {"color": RUST, "ls": "-."})):
            curve = lines[lines["curve"] == model + name]
            ax.plot(curve["omega"], curve["A"], lw=0.9, label=f"$g = {g}$", **look)
        ax.set(xlabel=r"$\omega$", xlim=(-4, 0), xticks=range(-4, 1))
        ax.set(ylabel=r"$A(\omega)$", ylim=(0, top), yticks=[0, 10, 20])
        ax.legend(loc="upper right", **LEGEND)
    for ax, text in zip(axes, "ab", strict=True):
        letter(ax, text)
    frame(axes)
    return fig


def maps(data: xr.Dataset, *, rows: tuple[str, str], ticks) -> Figure:
    """Figs. 6 and 7: half of ⟨x⟩, half of ⟨p⟩ and the variance of x, for two momenta."""
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.7), sharex=True, sharey=True)
    for row, name in enumerate(rows):
        for column, (quantity, scale) in enumerate((("x", 0.5), ("p", 0.5), ("variance", 1.0))):
            ax = axes[row, column]
            values = scale * data[quantity].sel(panels=name).to_numpy().T
            image = ax.imshow(values, origin="lower", aspect="auto", extent=(0, 100, -25.5, 24.5), cmap="viridis")
            bar = fig.colorbar(image, ax=ax, ticks=ticks[row][column], fraction=0.07, pad=0.03)
            bar.ax.tick_params(labelsize=7, length=2)
            letter(ax, "abcdef"[3 * row + column], y=0.86)
            ax.texts[-1].set_color("white")
            box_spines(ax)
    axes[0, 0].set(xticks=[0, 50, 100], yticks=[-20, 0, 20])
    fig.supxlabel("$t$", fontsize=9)
    fig.supylabel("lattice site", fontsize=9)
    return fig


def two_times(data: xr.Dataset, lines: pd.DataFrame) -> Figure:
    """Spectra from the overlaps with the first state and from the overlaps at two times; dotted: published maxima."""
    titles = {"HB": "Holstein, $g = 0.5$", "HR": "Holstein, $g = 1$", "SB": "SSH, $g = 0.5$", "SR": "SSH, $g = 1$"}
    fig, axes = plt.subplots(2, 4, figsize=(6.3, 3.0), sharex=True, sharey="col")
    for column, (curve, title) in enumerate(titles.items()):
        for row, matrix in enumerate(("returns", "two times")):
            ax = axes[row, column]
            ax.axhline(0, color=INK, lw=0.4)
            for omega in lines[lines["curve"] == curve]["published_omega"]:
                ax.axvline(omega, color=INK, lw=0.6, ls=":")
            ax.plot(data["omega"], data["A"].sel(curve=curve, matrix=matrix), lw=0.8, color=(BLUE, RUST)[row])
        axes[0, column].set_title(title, fontsize=8)
        axes[1, column].set(xlabel=r"$\omega$", xlim=(-4.2, 0), xticks=[-4, -2, 0])
    axes[0, 0].set_ylabel(r"$A$ from $C(t)$")
    axes[1, 0].set_ylabel("$A$ from two times")
    frame(axes.flat)
    return fig


FIGURES = {
    "fig1": (holstein_bands, "bands.csv", "crossover.csv"),
    "fig2": (
        partial(
            clouds,
            panels=("2ac", "2bd"),
            ylims=((-2, 0.5, [-2, -1.5, -1, -0.5, 0, 0.5]), (-3, 1, [-3, -2, -1, 0, 1])),
            zlims=((-0.2, 1.6, [-0.2, 0.6, 1.4]), (-0.5, 1.6, [-0.5, 0.5, 1.5])),
        ),
        "clouds.nc",
    ),
    "fig3": (ssh_bands, "bands.csv"),
    "fig4": (
        partial(
            clouds,
            panels=("4ac", "4bd"),
            ylims=((-0.8, 0.8, [-0.5, 0, 0.5]), (-1, 1, [-1, -0.5, 0, 0.5, 1])),
            zlims=((-0.5, 1.7, [-0.5, 0.5, 1.5]), (-2, 6, [-2, 2, 6])),
        ),
        "clouds.nc",
    ),
    "fig5": (spectra, "spectral_lines.csv"),
    "fig6": (
        partial(
            maps,
            rows=("6abc", "6def"),
            ticks=(
                ([-1.5, -1, -0.5, 0], [-0.5, 0, 0.5], [1, 1.5, 2, 2.5]),
                ([-3, -2, -1, 0], [-1, 0, 1], [1, 2, 3, 4]),
            ),
        ),
        "injection.nc",
    ),
    "fig7": (
        partial(
            maps,
            rows=("7abc", "7def"),
            ticks=(
                ([-1, -0.5, 0, 0.5, 1], [-0.5, 0, 0.5], [2, 6, 10]),
                ([-0.5, 0, 0.5, 1], [-0.5, 0, 0.5], [1, 5, 9, 13]),
            ),
        ),
        "injection.nc",
    ),
    "two_times": (two_times, "two_time_spectra.nc", "lines.csv"),
}
