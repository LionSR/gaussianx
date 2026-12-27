r"""Figures of `arXiv:1811.04390` with their panels and colors.

`FIGURES` names the function that draws a figure and the files of `data/` that this function takes.
"""

from collections.abc import Iterable
from math import pi

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx.plotting import INK, box_spines, inset

PURPLE, BLUE, GREEN, YELLOW, ORANGE = "#7e2f8e", "#0072bd", "#77ac30", "#edb120", "#d95319"
SKY, SEA, WINE, NAVY = "#4dbfed", "#009e73", "#a3142e", "#362987"
LIGHT = LinearSegmentedColormap.from_list(
    "light",
    ["#352a87", "#0363e1", "#1485d4", "#06a7c6", "#38b99e", "#92bf73", "#d9ba56", "#fcce2e", "#f9fb0e"],
)
DISORDER = {"none": "no disorder", "bonds": "off-diagonal", "onsite": "diagonal"}


def frame(axes: Iterable[Axes]) -> None:
    for ax in axes:
        box_spines(ax)
        ax.tick_params(direction="in", top=True, right=True)


def panel(ax: Axes, letter: str, x: float = -0.2) -> None:
    ax.text(x, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")


def excitation(table: pd.DataFrame) -> Figure:
    """Fig. 2: excitation of one emitter at the middle of gaps of different width, with the limits at long times."""
    fig, ax = plt.subplots(figsize=(3.7, 3.0))
    places = {0.7: (PURPLE, 40, 1.0), 0.5: (BLUE, 70, 0.95), 0.3: (GREEN, 70, 0.67), 0.1: (YELLOW, 70, 0.38)}
    for delta, (color, x, y) in (places | {0.05: (ORANGE, 70, 0.18)}).items():
        ax.plot(table["tJ"], table[f"pop_delta{delta:g}"], color=color)
        ax.axhline((1 + 0.4**2 / (4 * delta)) ** -2, color=color, ls=":")
        ax.text(x, y, rf"$|\delta| = {delta}$" if delta == 0.7 else f"{delta}", color=color)
    ax.set(xlabel="time $[J^{-1}]$", ylabel="$|C_e(t)|^2$", xlim=(0, 100), ylim=(0, 1.1))
    frame([ax])
    return fig


def two_emitters(ax: Axes, sides: tuple[int, int]) -> None:
    """Sketch of two emitters in the gap and of their light, which is on the left (-1) or on the right (1) of each."""
    cavities = np.cumsum([0.0, 0.8, 0.58, 0.8, 0.58, 0.8, 0.58, 0.8])
    ax.axis("off")
    ax.set(xlim=(-0.35, cavities[-1] + 0.35), ylim=(-0.35, 1.5))
    box = FancyBboxPatch((0, 0), 1, 1, "round,pad=0,rounding_size=0.08", transform=ax.transAxes, clip_on=False)
    box.set(facecolor="white", edgecolor=INK, linewidth=0.6)
    ax.add_patch(box)
    for i, (left, right) in enumerate(zip(cavities[:-1], cavities[1:], strict=True)):
        ax.plot([left, right], [0, 0], color=INK, lw=1.0, ls="-" if i % 2 else (0, (1, 1)))
    for x, side in zip(cavities[[2, 5]], sides, strict=True):
        distance = np.linspace(0, 1.7, 40)
        ax.fill_between(x + side * distance, 0, np.exp(-2.2 * distance), color="red", alpha=0.3, lw=0)
        ax.plot([x, x], [0, 1], color=INK, lw=0.6)
        ax.plot(x, 1.05, "o", ms=7, color="#6767ff", mec=INK, mew=0.5)
        ax.plot([[x - 0.1] * 2, [x + 0.1] * 2], [[0.96, 1.14]] * 2, color=INK, lw=0.6)
    for start, fill in enumerate((INK, "white")):
        ax.plot(cavities[start::2], np.zeros(4), "o", ms=3.5, color=INK, mfc=fill, mew=0.5)


def bound_states(light: pd.DataFrame, lengths: pd.DataFrame, coupling: pd.DataFrame) -> Figure:
    """Fig. 3: (A) light around one emitter, (B) its inverse localization length, (C) coupling of two emitters."""
    fig = plt.figure(figsize=(6.3, 3.8))
    left, right = fig.subfigures(1, 2, width_ratios=(1.25, 1))
    above, below = right.subfigures(2, 1, height_ratios=(1, 1.6))

    axes = left.subplots(3, 3, sharex=True, sharey="row")
    limits = {2.2: (-0.34, 0.3), 0.0: (-0.405, 0.325), -2.2: (-0.36, 0.0)}
    for row, (detuning, ylim) in zip(axes, limits.items(), strict=True):
        for ax, disorder in zip(row, DISORDER, strict=True):
            state = light[(light["detuning"] == detuning) & (light["disorder"] == disorder)]
            ax.bar(state["j"], state["C_a"], 0.5, color=BLUE)
            ax.bar(state["j"] + 0.5, state["C_b"], 0.5, color=ORANGE)
            energy = round(state["energy"].iloc[0], 2) + 0.0
            ax.text(0.05, 0.05, rf"$E_\mathrm{{BS}} = {energy}J$", transform=ax.transAxes, fontsize=7)
            ax.set(xlim=(-8.1, 8.1), ylim=ylim, xticks=(-5, 0, 5))
    for ax, title in zip(axes[0], DISORDER.values(), strict=True):
        ax.set_title(title, loc="center", fontsize=9)
    axes[1, 0].set_ylabel("$C_{j,a}$, $C_{j,b}$")
    axes[2, 1].set_xlabel("$j$")
    panel(axes[0, 0], "A", -0.55)

    pair = above.subplots(1, 2, sharey=True)
    for ax, disorder, ticks in zip(pair, ("bonds", "onsite"), ((0.0, 0.5, 1.0), (0, 2, 4)), strict=True):
        cases = lengths[lengths["disorder"] == disorder].groupby(lengths["detuning"] > 0)
        for upper, marker, color, label in ((True, "^", PURPLE, "$2.06J$"), (False, "o", BLUE, "$0.0J$")):
            case = cases.get_group(upper)
            w = case["w"] + (0 if upper else 0.025 * ticks[-1])
            ax.errorbar(w, case["mean"], case["std"], marker=marker, color=color, label=label)
        ax.set(xlabel="$w/J$", xticks=ticks, ylim=(0.42, 1.75))
        ax.set_title(DISORDER[disorder], loc="center", fontsize=9)
    pair[0].set_ylabel(r"$1/\lambda_\mathrm{BS}$")
    pair[1].legend(ncols=2, loc="upper center", fontsize=7, columnspacing=0.6, handletextpad=0.2, borderaxespad=0.1)
    panel(pair[0], "B", -0.5)

    ax = below.subplots()
    delta = np.linspace(0, 1, 201)
    for x, color in enumerate((PURPLE, BLUE, GREEN, YELLOW)):
        exact = coupling[coupling["x12"] == x]
        markov = ((1 - delta) / (1 + delta)) ** x / (1 + delta)
        ax.plot(exact["delta"], exact["coupling"], "o", color=color, mfc="none", ms=3)
        ax.plot(np.r_[-1, 0, delta], np.r_[0, 0, markov], color=color, label=f"$x_{{12}} = {x}$")
    ax.set(xlabel=r"$\delta$", ylabel=r"$|J_{12}^{AB}|\thinspace J/g^2$", xlim=(-1.05, 1.05), ylim=(-0.05, 1.05))
    ax.legend(loc="center left", bbox_to_anchor=(0.06, 0.38))
    two_emitters(inset(ax, (0.02, 0.8, 0.45, 0.17)), (-1, 1))
    two_emitters(inset(ax, (0.53, 0.8, 0.45, 0.17)), (1, -1))
    panel(ax, "C", -0.2)
    frame([*axes.flat, *pair, ax])
    return fig


def spins(ax: Axes, x: float, y: float, turns: Iterable[float]) -> None:
    """Row of spins with these angles from the vertical direction, in units of pi."""
    for i, turn in enumerate(turns):
        dx, dy = 0.42 * np.sin(pi * turn), 0.42 * np.cos(pi * turn)
        ax.plot(x + i, y, "o", ms=5, color="#1a8cff" if dy > 0 else "#9a9af0", mec=INK, mew=0.3)
        arrow = {"arrowstyle": "-|>", "mutation_scale": 5, "color": INK, "lw": 0.7, "shrinkA": 0, "shrinkB": 0}
        ax.annotate("", (x + i + dx, y + dy), (x + i - dx, y - dy), arrowprops=arrow)


def bonds(ax: Axes, y: float, pairs: Iterable[tuple[float, float]], color: str, lw: float, bend: float) -> None:
    """Arcs between spins at this height. A negative bend is an arc above the spins."""
    style = {"arrowstyle": "-", "connectionstyle": f"arc3,rad={bend}", "color": color, "lw": lw}
    for start, end in pairs:
        ax.add_patch(FancyArrowPatch((start, y), (end, y), shrinkA=0, shrinkB=0, clip_on=False, **style))


def spin_chain(sectors: pd.DataFrame, correlations: pd.DataFrame) -> Figure:
    """Fig. 4: (A) magnetization of twenty emitters, with sketches of the states, (B) correlations of the ninth one."""
    fig = plt.figure(figsize=(6.3, 2.7))
    left, right = fig.subfigures(1, 2, width_ratios=(1, 1.1))

    phases, sketch = left.subplots(2, 1, height_ratios=(3, 1))
    energies = sectors.pivot(index="xi", columns="n_up", values="energy")
    mu, excited = np.linspace(0, 3, 301), np.arange(11)
    magnetization = np.argmin(energies.to_numpy()[:, None] - mu[:, None] * excited, axis=-1) / 10
    colors = phases.pcolormesh(energies.index, mu, magnetization.T, cmap="CMRmap", vmin=0, vmax=1, rasterized=True)
    bar = left.colorbar(colors, ax=phases, label=r"$\langle\sum_n(\sigma_z^{n,A} + \sigma_z^{n,B})\rangle/N_e$")
    bar.ax.tick_params(direction="in")
    phases.set(xlabel=r"$\xi$", ylabel=r"$\mu/|J_{nn}^{AB}|$", xticks=(1, 2, 3), yticks=range(4))
    phases.text(0.16, 0.45, "VBS", color="white")
    phases.text(2.4, 1.2, "DN", color="white")
    panel(phases, "A")
    for start, end in (((0.36, 0.14), (0.36, -0.95)), ((2.6, 0.14), (2.6, -0.95)), ((0.83, 2.0), (0.83, 2.5))):
        arrow = {"arrowstyle": "-|>", "color": "#009900", "lw": 1.4, "shrinkA": 0, "shrinkB": 0}
        phases.annotate("", end, start, arrowprops=arrow, annotation_clip=False)
        phases.plot(*start, "o", ms=6, color="white", mec="#009900", mew=1.2)
    above = phases.inset_axes((0.08, 0.86, 0.62, 0.12))
    above.set(xlim=(-0.6, 7.6), ylim=(-0.5, 0.5))
    spins(above, 0, 0, [0] * 8)

    up, down = 0, 1
    sketch.set(xlim=(-3, 17), ylim=(-0.9, 2.6))
    sketch.text(-0.8, 1.9, r"$\delta < 0$", ha="right", va="center", fontsize=7)
    sketch.text(-0.8, 0.0, r"$\delta > 0$", ha="right", va="center", fontsize=7)
    sketch.plot([-3, 8, 8, 8], [1.05, 1.05, 2.6, -0.6], color=INK, lw=0.7, ls="--")
    spins(sketch, 0, 1.9, [0.2, *(up, down) * 3, 0.2])
    bonds(sketch, 2.3, ((1, 2), (3, 4), (5, 6)), "#ff5555", 1.8, -0.4)
    spins(sketch, 0, 0, (down, up) * 4)
    bonds(sketch, 0.4, ((0, 1), (2, 3), (4, 5), (6, 7)), "#ff5555", 1.8, -0.4)
    spins(sketch, 9, 0.95, (up, down, down, up) * 2)
    bonds(sketch, 1.4, ((9, 10), (11, 12), (13, 14), (15, 16)), "#ff5555", 1.8, -0.4)
    bonds(sketch, 1.6, ((9, 14), (11, 16)), "#ff5555", 0.9, -0.25)
    bonds(sketch, 0.5, ((9, 12), (11, 14), (13, 16)), "#5599ff", 0.9, 0.35)
    bonds(sketch, 0.4, ((9, 16),), "#5599ff", 0.7, 0.3)
    for ax in (above, sketch):
        ax.axis("off")

    axes = right.subplots(2, 2, sharex=True, sharey=True)
    series = ((0.1, "o", PURPLE), (1.5, "s", BLUE), (5.0, "D", GREEN))
    shades = plt.get_cmap("inferno")(np.linspace(0, 0.85, 11))
    for row, name in zip(axes, ("C_z", "C_x"), strict=True):
        found = correlations.pivot(index=["xi", "n_up"], columns="r", values=name)
        for xi, marker, color in series:
            label = rf"$\xi = {xi}$" if xi == 0.1 else f"{xi}"
            row[0].plot(found.loc[xi, 10], marker=marker, color=color, label=label)
        for (_, curve), color in zip(found.loc[5.0].iterrows(), shades, strict=True):
            row[1].plot(curve, marker="o", ms=2.5, lw=0.9, color=color)
        row[0].set(ylabel=f"${name}(r)$", ylim=(-1.2, 1.2), yticks=(-1, 0, 1), xticks=range(0, 11, 2))
    axes[0, 0].legend(ncols=3, loc="lower right", fontsize=7, columnspacing=0.6, handletextpad=0.1, handlelength=0.9)
    axes[1, 0].plot([0, 11], [0.5, 0.5], color=YELLOW, ls="--")
    axes[1, 1].annotate(r"$\mu$", (3.5, -0.1), (3.5, 0.95), ha="center", arrowprops={"arrowstyle": "->", "color": INK})
    for ax in axes[1]:
        ax.set_xlabel("$r$")
    panel(axes[0, 0], "B", -0.35)
    frame([phases, *axes.flat])
    return fig


def transmission(data: xr.Dataset) -> Figure:
    """Fig. 5(B): transmission of a photon at one and at two emitters."""
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(4.8, 2.5))
    for curve, color, ls in zip(data["one"], (ORANGE, PURPLE, BLUE), ("--", "-", "-"), strict=True):
        left.plot(data["energy"] - 1.5, curve, color=color, ls=ls)
    for curve, color in zip(data["two"], (PURPLE, BLUE), strict=True):
        right.plot(data["x"], curve, color=color)
    right.axvline(data["transparency"], color=INK, ls="--")
    right.annotate("", (-1, 0.5), (1, 0.5), arrowprops={"arrowstyle": "<->", "color": INK, "shrinkA": 0, "shrinkB": 0})
    right.text(-0.1, 0.52, r"$2\Gamma_e$", ha="center", va="bottom")
    left.text(-0.46, 0.13, r"$\alpha = 0$", color=ORANGE)
    left.text(-0.46, 0.04, r"$\alpha = 0.3$")
    for ax, x in ((left, 0.21), (right, -1.85)):
        ax.text(x, 0.13, r"$\delta > 0$", color=PURPLE)
        ax.text(x, 0.04, r"$\delta < 0$", color=BLUE)
    left.set(ylabel="$|t|^2$", ylim=(0, 1))
    left.set(xlabel=r"$(\omega_k - \Delta)/J$", xlim=(-0.55, 0.55), xticks=(-0.5, 0, 0.5))
    right.set(xlabel=r"$(\omega_k - \Delta)/\Gamma_e$", xlim=(-2, 2))
    frame([left, right])
    return fig


def contour_parts(table: pd.DataFrame) -> Figure:
    """Fig. S2: weights of the poles and branch cuts at time zero, and decay rates with the Markov approximation."""
    fig, (weights, rates) = plt.subplots(2, 1, sharex=True, figsize=(3.7, 3.3))
    fig.get_layout_engine().set(h_pad=0.0, hspace=0.0)
    detuning, hollow = table["detuning"], {"ls": "none", "mfc": "none", "ms": 3.5}
    for name, marker, color in (
        ("lower_state", "o", BLUE),
        ("middle_state", "o", ORANGE),
        ("upper_state", "o", YELLOW),
        ("lower_pole", "s", PURPLE),
        ("upper_pole", "s", GREEN),
    ):
        weights.plot(detuning, table[name].where(table[name] > 0), marker=marker, color=color, **hollow)
    for name, color in (("cut_1", NAVY), ("cut_2", SEA), ("cut_3", WINE), ("cut_4", SKY)):
        weights.plot(detuning, table[name], marker="x", color=color, **hollow)
    for name, side, color in (("lower_rate", -1, PURPLE), ("upper_rate", 1, GREEN)):
        rates.plot(detuning, table[name], marker="D", color=color, **hollow)
        energy = side * np.linspace(1, 2, 402)[1:-1]
        markov = 2 * 0.4**2 * abs(energy) / np.sqrt((4 - energy**2) * (energy**2 - 1))
        rates.plot(energy, markov, color=INK, lw=0.7)
    for edge in (-2, -1, 1, 2):
        rates.axvline(edge, color=INK, lw=0.4)
    weights.set(ylabel=r"$|R(z_j)|$, $|C_{j,BC}(0)|$", ylim=(-0.02, 1.1), xlim=(-3.5, 3.5))
    rates.set(ylabel=r"$\Gamma_e$", xlabel=r"$\Delta/J$", ylim=(0, 0.6), yticks=(0, 0.2, 0.4))
    for ax, letter in ((weights, "(a)"), (rates, "(b)")):
        ax.text(0.96, 0.72, letter, ha="right", transform=ax.transAxes)
    frame([weights, rates])
    return fig


def band_edge(table: pd.DataFrame) -> Figure:
    """Fig. S3: decaying part of the excitation at a band edge, with the power law of the cut that starts there."""
    fig, ax = plt.subplots(figsize=(3.7, 2.8))
    late = np.array([30.0, 1000.0])
    ax.loglog(table["tJ"], table["decaying_part"], color=BLUE, lw=0.9)
    ax.loglog(late, (1 - 0.5**2) / (pi * 0.2**4) * late**-3, color="red")
    ax.text(100, 1e-6, r"$\propto t^{-3}$", color="red")
    ax.set(xlabel="time $[J^{-1}]$", ylabel="$|D(t)|^2$", xlim=(10, 1000), ylim=(1e-8, 0.2))
    frame([ax])
    return fig


def pair_states(data: xr.Dataset) -> Figure:
    """Fig. S4: bound states of two emitters in the same cell, symmetric (solid) and antisymmetric (dashed)."""
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(3.9, 3.8))
    for ax, delta, letter in zip(axes, (-0.5, 0.5), "ab", strict=True):
        for low in (-2, 1):
            ax.axhspan(low, low + 1, color="#dbdbdb", lw=0)
        for parity, ls in ((1, "-"), (-1, "--")):
            energies = data["energy"].sel(delta=delta, parity=parity)
            for energy, color in zip(energies, ("#0061ad", SEA, "#57b5e8"), strict=True):
                ax.plot(data["detuning"], energy, color=color, ls=ls)
        for name, label in (("middle", "mid"), ("upper", "out")):
            critical = float(data["critical"].sel(delta=delta, entered=name))
            ax.plot([critical, critical], [-2.6, 4], color=INK, lw=0.6)
            ax.text(critical, -2.7, rf"$\Delta_c^\mathrm{{{label}}}$", ha="center", va="top")
        ax.text(0.04, 0.88, rf"({letter}) $\delta = {delta}$", va="center", transform=ax.transAxes)
        ax.set(ylabel=r"$E_\mathrm{BS}$ $[J]$", ylim=(-4, 4), xlim=(-4, 4), yticks=(-3, 0, 3))
    axes[1].set_xlabel(r"$\Delta$ $[J]$")
    frame(axes)
    return fig


def edge_states(data: xr.Dataset) -> Figure:
    """Fig. S5: (a-c) light and excitation of one emitter, (d, e) excitation of two emitters, in short waveguides.

    The color scales are those of the published maps.
    """
    fig = plt.figure(figsize=(6.3, 3.4))
    left, right = fig.subfigures(1, 2)
    axes = left.subplot_mosaic([["a", "b"], ["c", "c"]], height_ratios=(1.3, 1))
    scales = {"topological": (1e-2, 1.0), "trivial": (1.2e-3, 3.5e-2)}
    for letter, (title, scale), light in zip("ab", scales.items(), data["light"], strict=True):
        ax, extent = axes[letter], (0, light["site"].size / 2, 0, 2)
        ax.imshow(light, norm=LogNorm(*scale, clip=True), cmap=LIGHT, origin="lower", aspect="auto", extent=extent)
        ax.set(xlabel="site", xticks=(0, 10, 20, 30), yticks=(0, 1, 2))
        ax.set_title(title, loc="center", fontsize=9)
        ax.text(0.05, 0.88, f"({letter})", color="white", transform=ax.transAxes)
    axes["a"].set_ylabel(r"time $[10^7 J^{-1}]$")
    axes["b"].tick_params(labelleft=False)
    t = data["t"] / 1e7
    for curve, color in zip(data["one"], (BLUE, ORANGE), strict=True):
        axes["c"].plot(t, curve, color=color, lw=0.9)
    axes["c"].plot(t, np.cos(data["frequency"][0] * data["t"]) ** 2, color=INK, ls="--")
    axes["c"].set(xlabel=r"time $[10^7 J^{-1}]$", ylabel="$|C_e(t)|^2$")
    axes["c"].set(xlim=(0, 2), ylim=(0, 1), xticks=(0, 1, 2), yticks=(0, 1))
    axes["c"].text(0.05, 0.8, "(c)", transform=axes["c"].transAxes)

    pair = right.subplots(2, 1, sharex=True)
    t = data["t_pair"] / 1e3
    for ax, letter, population in zip(pair, "de", data["two"][::-1], strict=True):
        for curve, color in zip(population.T, (BLUE, ORANGE), strict=True):
            ax.plot(t, curve, color=color, lw=0.9)
        ax.set(ylabel="$|C_{1,2}(t)|^2$", xlim=(0, 5), ylim=(0, 1), yticks=(0, 0.5, 1))
        white = {"fc": "white", "ec": "none", "pad": 1}
        ax.text(0.94, 0.85, f"({letter})", ha="center", transform=ax.transAxes, bbox=white)
    slow, fast = data["pair_frequencies"][0]
    pair[1].plot(t, np.cos((fast - slow) * data["t_pair"] / 2) ** 2, color=INK, ls="--")
    pair[1].set_xlabel(r"time $[10^3 J^{-1}]$")
    frame([*axes.values(), *pair])
    return fig


FIGURES = {
    "fig2": (excitation, "decay.csv"),
    "fig3": (bound_states, "bound_states.csv", "localization.csv", "dipolar_coupling.csv"),
    "fig4": (spin_chain, "spin_sectors.csv", "spin_correlations.csv"),
    "fig5": (transmission, "transmission.nc"),
    "figS2": (contour_parts, "contour_parts.csv"),
    "figS3": (band_edge, "band_edge.csv"),
    "figS4": (pair_states, "pair_states.nc"),
    "figS5": (edge_states, "edge_states.nc"),
}
