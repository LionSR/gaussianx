r"""Figs. 8–11 of `arXiv:1707.05902v1` with their panels.

`EQUILIBRIUM` and `QUENCH` name the functions that draw the figures and the files in `data/` and `quench/` that they
take. The gray lines, which the paper does not have, belong to the states of lowest energy.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure

from gaussianx.plotting import BLUE, GRAY, INK, RUST, TEAL, box_axes, signed_colors

LEGEND = {"frameon": True, "fancybox": False, "fontsize": 8}


def letter(ax: Axes, text: str, x: float = 0.04, y: float = 0.9, **style) -> None:
    ax.text(x, y, f"({text})", transform=ax.transAxes, fontsize=10, **style)


def spin_boson(plane: xr.Dataset) -> Figure:
    """Fig. 8: (a) energy, (b) magnetization, (c) magnetization along three cuts, (d) projection error."""
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 5.0))
    stopped, lowest = plane.sel(tau=500), plane.sel(tau=np.inf)
    maps = {
        "a": (axes[0, 0], stopped["energy"], np.arange(-7, 1) / 10, [-0.2, -0.4, -0.6]),
        "b": (axes[0, 1], stopped["m_x"], np.arange(11) / 10, [0.2, 0.4, 0.6, 0.8]),
        "d": (axes[1, 1], 100 * stopped["error"], np.arange(9) / 5, [0, 0.7, 1.4]),
    }
    for text, (ax, values, levels, ticks) in maps.items():
        image = ax.contourf(plane["alpha"], plane["Delta"], values, levels=levels, cmap="viridis")
        lines = {"levels": levels[1:-1], "colors": INK, "linewidths": 0.4, "linestyles": "-"}
        ax.contour(plane["alpha"], plane["Delta"], values, **lines)
        bar = fig.colorbar(image, ax=ax, ticks=ticks, fraction=0.07, pad=0.03)
        bar.ax.tick_params(labelsize=7, length=2)
        ax.set(xlabel=r"$\alpha$", ylabel=r"$\Delta$", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        letter(ax, text, color=INK if text != "d" else "white")
    bar.ax.set_title(r"$\times 10^{-2}$", fontsize=7)
    ax = axes[1, 0]
    looks = {1: {"color": TEAL, "ls": "-."}, 0.1: {"color": RUST, "ls": "--"}, 0.01: {"color": BLUE}}
    for Delta, look in looks.items():
        ax.plot(plane["alpha"], lowest["m_x"].sel(Delta=Delta, method="nearest"), color=GRAY, lw=0.8)
        ax.plot(plane["alpha"], stopped["m_x"].sel(Delta=Delta, method="nearest"), label=rf"$\Delta = {Delta}$", **look)
    ax.set(xlabel=r"$\alpha$", ylabel="$m_x$", yscale="log", xlim=(0, 1), ylim=(1e-3, 1), xticks=[0, 0.5, 1])
    ax.set_yticks([1e-2, 1])
    ax.legend(loc="center left", bbox_to_anchor=(0.03, 0.45), **LEGEND)
    letter(ax, "c", y=0.05)
    box_axes(axes)
    return fig


def squeezing(data: xr.Dataset) -> Figure:
    """Fig. 9: S_X of the slowest oscillators. Its largest values belong to k = 1/200, the front edge."""
    fig = plt.figure(figsize=(6.0, 2.7), layout="none")
    fig.subplots_adjust(left=0.05, right=0.98, top=1.02, bottom=0.04, wspace=0.12)
    panels = ((0.01, (0, 0.03, 0.06), (28.5, -131.3)), (0.1, (0, 0.1, 0.2), (22.3, -127.4)))
    for i, (Delta, ticks, (elevation, azimuth)) in enumerate(panels):
        with plt.rc_context({"grid.linestyle": ":", "grid.linewidth": 0.5}):
            ax = fig.add_subplot(1, 2, i + 1, projection="3d", proj_type="ortho", computed_zorder=False)
        cut = data["S_X"].sel(Delta=Delta, method="nearest")
        stopped, lowest = cut.sel(tau=500)[::2], cut.sel(tau=np.inf)
        k, alpha = np.meshgrid(data["k"], stopped["alpha"])
        ax.plot_surface(alpha, k, stopped.to_numpy(), cmap="viridis", rcount=51, ccount=20, lw=0.15, edgecolor=INK)
        front = np.full(lowest["alpha"].size, lowest["k"][0].item())
        ax.plot(lowest["alpha"], front, lowest.isel(k=0), color=GRAY, lw=0.8, zorder=5)
        ax.set(xlim=(0, 1), ylim=(0, 0.1), zlim=(0, ticks[-1]))
        for axis, places in ((ax.xaxis, (0, 0.5, 1)), (ax.yaxis, (0, 0.05, 0.1)), (ax.zaxis, ticks)):
            axis.set_ticks(places, [f"{place:g}" for place in places])
        ax.set_xlabel(r"$\alpha$", labelpad=-6)
        ax.set_ylabel("$k$", labelpad=-6)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color("white")
        ax.tick_params(pad=-2, labelsize=8)
        ax.view_init(elev=elevation, azim=azimuth)
        ax.set_box_aspect((1.1, 1, 0.75), zoom=1.05)
        ax.text2D(0.04, 0.82, f"({'ab'[i]}) $S_X$", transform=ax.transAxes, fontsize=10)
    return fig


def clouds(data: pd.DataFrame) -> Figure:
    """Fig. 10: (a) renormalization of the couplings, (b–d) spin density around the impurity."""
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 5.0))
    ax, x = axes[0, 0], np.linspace(-2, 2, 401)
    ax.plot(x, np.sqrt(1 + x**2), color=BLUE)  # the flow keeps J_perp^2 - J_parallel^2
    for side in (-1, 1):
        part = side * np.linspace(1, 2, 201)
        ax.plot(part, np.sqrt(part**2 - 1), color=RUST, ls="--")
    ax.plot([-2, 0, 0], [2, 0, 2.5], color=INK, lw=2.2)
    ax.plot([0, 2], [0, 2], color=INK, lw=0.7, ls=":")
    arrow = {"arrowstyle": "-|>", "lw": 0, "mutation_scale": 13}
    for start, color in ((-1.45, BLUE), (1.35, BLUE), (-1.55, RUST), (1.2, RUST)):
        sign = 1 if color == BLUE else -1
        ends = np.array([start, start + 0.12])
        ax.annotate("", (ends[1], np.sqrt(ends[1] ** 2 + sign)), (ends[0], np.sqrt(ends[0] ** 2 + sign)),
                    arrowprops=dict(arrow, color=color))
    for marker, color, J_perp, J_parallel in (("o", INK, 0.1, 0.2), ("s", RUST, 0.1, -0.2), ("^", BLUE, 1.0, -0.2)):
        ax.plot(J_parallel, J_perp, marker, color=color, ms=5)
    for text, position in {"AFII": (-0.95, 1.6), "AFI": (0.1, 0.62), "F": (-1.45, 0.45)}.items():
        ax.text(*position, text)
    ax.set(xlabel=r"$J_\parallel$", ylabel=r"$J_\perp$", xlim=(-2, 2), ylim=(0, 2.5), yticks=[0, 1, 2])
    letter(ax, "a")
    for ax, text, limit, ticks in zip(axes.flat[1:], "bcd", (6, 5, 30), ([-5, 0, 5], [-5, 0, 5], [-30, 0, 30])):
        cloud = data[data["panel"] == f"10{text}"]
        for sign, label, look in ((1, "+", {"color": BLUE}), (-1, "-", {"color": RUST, "ls": "--"})):
            ax.plot(cloud["radius"], sign * 1000 * cloud["lowest"], color=GRAY, lw=0.8)
            name = rf"$\rho^{label}_\mathrm{{spin}}$"
            ax.plot(cloud["radius"], sign * 1000 * cloud["stopped"], lw=0.9, label=name, **look)
        ax.set(xlabel="radius", xlim=(0, 100), ylim=(-limit, limit), xticks=[0, 50, 100], yticks=ticks)
        ax.set_title(r"$\times 10^{-3}$", fontsize=8, pad=3)
        ax.legend(loc="upper right", **LEGEND)
        letter(ax, text, x=0.12)
    box_axes(axes)
    return fig


def quench(traces: pd.DataFrame, density: xr.Dataset) -> Figure:
    """Fig. 11: (a–c) magnetization and 100 times the projection error, (d–f) spin density around the impurity."""
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.2))
    panels = {"a": (0.1, 1e-10, [1e-10, 1e-5, 1]), "b": (0.5, 1e-8, [1e-5, 1]), "c": (1.0, 1e-7, [1e-6, 1e-4, 1e-2, 1])}
    for ax, (text, (alpha, lowest, ticks)) in zip(axes[0], panels.items(), strict=True):
        run = traces[(traces["alpha"] == alpha) & (traces["Delta"] == 0.01)]
        ax.plot(run["t"], run["m_x"], color=BLUE, lw=0.9, label="$m_x$")
        ax.plot(run["t"], 100 * run["error"], color=RUST, ls="--", lw=0.9, label=r"$100\,\mathcal{N}_\perp$")
        ax.set(xlabel="$t$", xlim=(0, 30), xticks=[0, 10, 20, 30], yscale="log", ylim=(lowest, 1), yticks=ticks)
        ax.legend(loc="center right" if text != "c" else "upper right", **LEGEND)
        letter(ax, text, x=0.83, y=0.05)
    colors = signed_colors()["cmap"]
    limits = {"d": (-6, 6), "e": (-6, 6), "f": (-25, 5)}
    for ax, (text, (low, high)) in zip(axes[1], limits.items(), strict=True):
        panel = density.sel(panel=f"11{text}")
        scale = TwoSlopeNorm(0, low, high)
        look = {"cmap": colors, "norm": scale, "shading": "gouraud", "rasterized": True}
        image = ax.pcolormesh(panel["radius"], panel["t"], 1000 * panel["density"], **look)
        bar = fig.colorbar(image, ax=ax, ticks=[low, 0, high], fraction=0.07, pad=0.03)
        bar.ax.tick_params(labelsize=7, length=2)
        bar.ax.set_title(r"$\times 10^{-3}$", fontsize=7)
        end = panel["t"][-1].item()
        ax.set(xlabel="radius", xlim=(0, 100), xticks=[0, 50, 100], ylim=(0, end), yticks=[0, end / 2, end])
        letter(ax, text, x=0.83)
    axes[1, 0].set_ylabel("time")
    box_axes(axes)
    return fig


EQUILIBRIUM = {
    "fig8": (spin_boson, "plane.nc"),
    "fig9": (squeezing, "squeezing.nc"),
    "fig10": (clouds, "clouds.csv"),
}
QUENCH = {"fig11": (quench, "traces.csv", "density.nc")}
