r"""Figures of `arXiv:1507.08837` from the files in `data/`.

`FIGURES` gives for every figure the function that draws it, its size and its files. Layout, symbols and colors are
those of the paper.
"""

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from digitize_1507_08837 import BLACK, BLUE, CYAN, GREEN, MAGENTA, RED
from gaussianx.experiment.digitize import jet
from gaussianx.plotting import GRAY, box_axes

VIOLET, ORANGE = (0.5, 0, 1), (1, 0.5, 0)
JET = ListedColormap(jet((np.arange(64) + 1) / 64) / 255)
STAR = (8, 2, 0)  # with eight arms
# Symbols of Figs. 14 and 17
STRINGS = {"A": ("s", RED), "B": ("o", BLUE), "C": (STAR, MAGENTA), "D": ("^", BLACK)}


def bloch_components(fig: Figure, data: xr.Dataset) -> None:
    """Fig. 4: components of the covariance matrix of the matter, each on a color scale of its own."""
    titles = {
        "R": r"$R(\mathbf{k})$",
        "I": r"$I(\mathbf{k})$",
        "P": r"$P(\mathbf{k})$",
        "R_rot": r"$R(\Lambda\mathbf{k}) = R(\mathbf{k})$",
        "I_rot": r"$I(\Lambda\mathbf{k}) = P(\mathbf{k})$",
        "P_rot": r"$P(\Lambda\mathbf{k}) = -I(\mathbf{k})$",
    }
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    for ax, (panel, title) in zip(axes.flat, titles.items(), strict=True):
        ax.imshow(data["value"].sel(panel=panel), origin="lower", extent=(-np.pi, np.pi) * 2, cmap=JET)
        ax.set(title=title, xticks=[-2, 0, 2], yticks=[-2, 0, 2])
    for ax in axes[1]:
        ax.set_xlabel("$k_2$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$k_1$")
    box_axes(axes)


def gapless_lines(fig: Figure, data: pd.DataFrame) -> None:
    """Fig. 5: the lines on which the parent Hamiltonian of the matter has no gap, and Chern numbers on them."""
    ax = fig.subplots()
    colors = {"A": BLUE, "B": RED, "C": GREEN, "D": VIOLET, "E": ORANGE}
    y, branch = np.array([-2.65, 2.65]), np.linspace(1, 2.65, 200)
    for sign in (1, -1):
        ax.plot(y, y + sign, color=BLUE)
        ax.plot(y, sign - y, color=RED)
        ax.plot(branch, sign * np.sqrt(branch**2 - 1), color=GREEN)
        ax.plot(-branch, sign * np.sqrt(branch**2 - 1), color=GREEN)
        ax.plot(0, sign, "o", color=VIOLET, ms=8)
        ax.plot(sign, 0, "o", color=ORANGE, ms=8)
    for line, y, z, chern in data[data["line"].isin(list(colors))].itertuples(index=False):
        shift = {"A": (0, 7), "B": (0, 7), "C": (-10, 0), "D": (-9, 13), "E": (4, 9)}[line]
        look = {"color": colors[line], "ha": "center", "va": "center"}
        ax.annotate(f"{chern:.0f}", (y, z), shift, textcoords="offset points", **look)
    for line, *places in (
        ("A", (2, 3.45), (-2, -3.5)),
        ("B", (2.45, -0.95), (-2.1, 0.6)),
        ("C", (2.1, 2.3), (-2.1, -2.3)),
        ("D", (0.18, 1.6), (-0.15, -1.6)),
        ("E", (0.93, 0.6), (-0.9, -0.6)),
    ):
        for place in places:
            ax.text(*place, line, color=colors[line], weight="bold", ha="center", va="center")
    ax.spines[["left", "bottom"]].set_position("zero")
    ax.set(xlim=(-2.65, 2.65), ylim=(-3.8, 3.8), xticks=[-2, 2], yticks=[-2, 2])
    ax.set_xlabel("$y$", loc="right")
    ax.set_ylabel("$z$", loc="top", rotation=0)


def correlations(fig: Figure, data: xr.Dataset) -> None:
    """Fig. 6: logarithms of the correlators of the matter at the point y = 1, z = √2."""
    titles = {
        "normal": r"$\log|\langle\psi^\dagger_{\mathbf{x}}\psi_{\mathbf{0}}\rangle|$",
        "pair": r"$\log|\langle\psi^\dagger_{\mathbf{x}}\psi^\dagger_{\mathbf{0}}\rangle|$",
    }
    axes = fig.subplots(1, 2)
    for ax, (name, title) in zip(axes, titles.items(), strict=True):
        image = ax.imshow(np.log(data[name].T.clip(1e-30)), origin="lower", cmap=JET, vmin=-46, vmax=-2)
        ax.set(title=title, xlabel="$x_1$", ylabel="$x_2$", xticks=[0, 49], yticks=[0, 49])
        fig.colorbar(image, ax=ax, shrink=0.75, ticks=range(-45, 0, 5))
    box_axes(axes)


def gap_maps(fig: Figure, data: xr.Dataset) -> None:
    """Fig. 8: gap of the transfer operator without matter (top) and with it (bottom) on two cylinders."""
    axes = fig.subplots(2, 2)
    for t, row in zip((0, 1), axes, strict=True):
        for L1, ax in zip((6, 8), row, strict=True):
            image = ax.pcolormesh(data["y"], data["z"], data["gap"].sel(t=t, L1=L1).T, cmap=JET, vmin=0, vmax=1)
            image.set_rasterized(True)
            ax.set(xlim=(-2.5, 2.5), ylim=data["z"][[0, -1]], xticks=range(-2, 3), yticks=np.arange(-3, 4) / 2)
            ax.set(xlabel="$y$", ylabel="$z$", title=f"$t = {t}$, $L_1 = {L1}$")
            fig.colorbar(image, ax=ax, ticks=np.arange(6) / 5)
    box_axes(axes)


def loop_correlator(fig: Figure, data: pd.DataFrame) -> None:
    """Fig. 10: correlator of two loops around the cylinder without matter, by the number of rows between them."""
    ax = fig.subplots()
    looks = {"A": ("o", BLUE), "B": ("x", GREEN), "C": (">", RED), "D": ("s", CYAN)}
    for phase, (marker, color) in looks.items():
        # The published points belong to L1 = 4 and to loops l2 + 1 rows apart, not to the settings of the caption.
        points = data[(data["phase"] == phase) & (data["L1"] == 4) & (data["distance"] > 0)]
        look = {"color": color, "mfc": "none", "ms": 5}
        label = f"{phase}: $(y, z) = ({points['y'].iloc[0]:g}, {points['z'].iloc[0]:g})$"
        ax.semilogy(points["distance"] - 1, points["correlator"].abs(), marker, label=label, **look)
    ax.set(xlim=(-0.1, 9), ylim=(1e-35, 1e-5), xticks=range(10), yticks=10.0 ** np.arange(-35, 0, 5))
    ax.set(xlabel="$l_2$", ylabel=r"$|\langle WW \rangle - \langle W \rangle^2|$")
    ax.legend(loc="upper right")
    box_axes(ax)


def draw_loops(ax: Axes, loops: pd.DataFrame, phase: str, marker: str | tuple, **limits) -> None:
    """Logarithms of the Wilson loops against the area in phase B and against the perimeter in the others."""
    area = phase == "B"
    size = loops["l1"] * loops["l2"] if area else 2 * (loops["l1"] + loops["l2"])
    # Fig. 16 leaves out the loops with two even sides. Fig. 12, which has dots, shows all loops.
    drawn = (loops["l1"] % 2 == 1) | (loops["l2"] % 2 == 1) | (marker == ".")
    values, look = -np.log(loops["wilson"]), {"marker": marker, "ls": "none", "ms": 3.5, "mew": 0.6}
    ax.plot(size[~drawn], values[~drawn], color=GRAY, **look)
    ax.plot(size[drawn], values[drawn], color=RED if area else BLUE, **look)
    ax.set(xlabel="$A = l_1 l_2$" if area else "$P = 2(l_1 + l_2)$", **limits)
    t, y, z = loops[["t", "y", "z"]].iloc[0]
    ax.text(0.96, 0.17, phase, size=12, ha="right", transform=ax.transAxes)
    ax.text(0.96, 0.06, f"$t = {t:g}$, $y = {y:g}$, $z = {z:.3g}$", ha="right", transform=ax.transAxes)
    ax.set_title(r"$-\log\langle W(l_1, l_2) \rangle$")


def pure_gauge_loops(fig: Figure, data: pd.DataFrame) -> None:
    """Fig. 12: Wilson loops without matter."""
    axes = fig.subplots(1, 3)
    limits = {"B": (140, 0, 70, 40), "C": (60, 0, 140, 20), "D": (60, 20, 110, 20)}
    for ax, (phase, (end, low, high, step)) in zip(axes, limits.items(), strict=True):
        loops = data[(data["phase"] == phase) & (data["t"] == 0)]
        draw_loops(ax, loops, phase, ".", xlim=(0, end), ylim=(low, high), xticks=range(0, end + 1, step))
    box_axes(axes)


def matter_loops(fig: Figure, data: pd.DataFrame) -> None:
    """Fig. 16: Wilson loops with matter."""
    axes = fig.subplots(2, 2)
    limits = {"A": (60, 200), "B": (150, 80), "C": (60, 60), "D": (60, 100)}
    for ax, (phase, (end, high)) in zip(axes.flat, limits.items(), strict=True):
        loops = data[(data["phase"] == phase) & (data["t"] == 1)]
        draw_loops(ax, loops, phase, STAR, xlim=(0, end), ylim=(0, high))
    box_axes(axes)


def gap_against_matter(fig: Figure, data: pd.DataFrame) -> None:
    """Fig. 13: gap against the parameter t that couples the matter."""
    ax = fig.subplots()
    inset = ax.inset_axes((0.09, 0.085, 0.385, 0.4))
    looks = {"B": ("o", BLUE), "A": ("x", GREEN), "D": (">", RED), "C": ("s", CYAN)}
    points = {"A": "0, 5", "B": "1.32, 2.5", "C": "0.1, 0.1", "D": "5, 0.1"}
    for phase, (marker, color) in looks.items():
        # The file has two values of z for each phase. The published curve belongs to the smaller one.
        curve = data[(data["phase"] == phase) & (data["z"] == data["z"][data["phase"] == phase].min())]
        look = {"color": color, "mfc": "none", "label": rf"$(y, z) = ({points[phase]} / \sqrt{{2}})$"}
        for axis, size in ((ax, 4.5), (inset, 3)):
            axis.plot(curve["t"], curve["gap"], marker, ms=size, **look)
    ax.set(xlim=(0, 6.4), ylim=(0, 1), xticks=range(7), yticks=np.arange(6) / 5, xlabel="$t$", ylabel=r"$\Delta$")
    inset.set(xlim=(0, 0.6), ylim=(0.998, 1), xticks=np.arange(4) / 5, yticks=[0.998, 1], yticklabels=["0.998", "1"])
    inset.tick_params(labelsize="small")
    ax.legend(loc="lower right")
    box_axes([ax, inset])


def strings(fig: Figure, data: pd.DataFrame, quantity: str, **settings) -> None:
    ax = fig.subplots()
    for phase, (marker, color) in STRINGS.items():
        values = np.log(np.abs(data[f"{quantity}_{phase}"]))
        ax.plot(data["l"], values, ls="none", marker=marker, color=color, mfc="none", ms=6, label=phase, clip_on=False)
    ax.set(xlabel="$l$", **settings)
    ax.legend(loc="lower left")
    box_axes(ax)


def mesons(fig: Figure, data: pd.DataFrame) -> None:
    """Fig. 14: strings that create a pair of charges."""
    title = r"$\log|\langle M^\dagger(l) \rangle|$"
    strings(fig, data, "meson", title=title, xlim=(0, 25), ylim=(-70, 0), xticks=range(0, 26, 5))


def horseshoe(fig: Figure, data: pd.DataFrame) -> None:
    """Fig. 17: the horseshoe order parameter."""
    strings(fig, data, "rho", title=r"$\log|\rho|$", xlim=(0, 21), ylim=(-8.2, 1), xticks=range(0, 21, 5))


def cut(fig: Figure, data: pd.DataFrame) -> None:
    """Fig. 18: loops and a string on the line z = 1.5, and the gap for L1 = 8 on the line z = 1.05 √2."""
    left = fig.subplots()
    right = left.twinx()
    look = {"ls": "none", "mfc": "none", "ms": 5, "clip_on": False}
    left.semilogy(data["y"], data["wilson"], marker=STAR, color=BLUE, label="Wilson loop", **look)
    left.semilogy(data["y"], data["meson"], marker="+", color=BLUE, label="Meson", **look)
    right.plot(data["y"], data["gap_L8"], marker="s", color=RED, label="gap", **look)
    right.plot(data["y"], data["thooft"], marker="o", color=RED, label="'t Hooft loop", **look)
    left.set(xlim=(0, 3), ylim=(1e-8, 10**-1.53), xlabel="$y$", yticks=10.0 ** np.arange(-8, -1))
    right.set(ylim=(0, 1.1), yticks=np.arange(6) / 5)
    handles = [handle for ax in (left, right) for handle in ax.get_legend_handles_labels()[0]]
    left.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.04))
    box_axes([left, right])
    left.tick_params(axis="y", colors=BLUE, right=False, which="both")
    right.tick_params(axis="y", colors=RED, left=False)


def diagonal_cut(fig: Figure, data: pd.DataFrame) -> None:
    """Fig. 19: Wilson loop on a line from phase C to phase B."""
    ax = fig.subplots()
    data = data[data["L1"] == 8]
    ax.plot(data["y"], 1e3 * data["wilson_4x3"], ls="none", marker=STAR, color=BLUE, ms=5, clip_on=False)
    ax.set(xlim=(0, 2), ylim=(0, 1.8), xticks=np.arange(5) / 2, yticks=np.arange(4) / 2, xlabel="$y$")
    ax.set(ylabel=r"$\langle W \rangle \cdot 10^3$", title="$t = 1$, $z = 1/2 + 4y/3$")
    box_axes(ax)


FIGURES = {
    "fig04_bloch": (bloch_components, (6.0, 4.2), ("bloch.nc",)),
    "fig05_phasediag": (gapless_lines, (4.6, 3.6), ("chern_numbers.csv",)),
    "fig06_realspace": (correlations, (6.2, 2.7), ("correlations.nc",)),
    "fig08_gap_maps": (gap_maps, (6.2, 5.2), ("gap_maps.nc",)),
    "fig10_wilsoncorr": (loop_correlator, (4.6, 3.6), ("loop_correlator.csv",)),
    "fig12_wloops_t0": (pure_gauge_loops, (6.3, 2.4), ("wilson_loops.csv",)),
    "fig13_increase_t": (gap_against_matter, (5.0, 3.6), ("gap_against_t.csv",)),
    "fig14_mesons": (mesons, (4.4, 3.6), ("strings.csv",)),
    "fig16_wloops_t1": (matter_loops, (5.4, 4.6), ("wilson_loops.csv",)),
    "fig17_horseshoe": (horseshoe, (4.4, 3.6), ("strings.csv",)),
    "fig18_phase_trans": (cut, (4.8, 3.6), ("cut.csv",)),
    "fig19_wilson_diag": (diagonal_cut, (4.6, 3.4), ("diagonal_cut.csv",)),
}
