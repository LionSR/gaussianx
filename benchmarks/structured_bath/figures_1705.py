r"""Figures of the letter `arXiv:1705.06673` and of the long paper `arXiv:1705.06677`, with their panels and colors.

`FIGURES` names the function that draws a figure and the files of `data/` that this function takes.
"""

from itertools import pairwise
from math import exp, pi, sqrt

import jax
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx.models import structured_bath as sb
from gaussianx.observable import resolvent
from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST, TEAL, inset

# The two color scales of the papers, for curves and dispersions and for the amplitudes of the light.
RAINBOW = LinearSegmentedColormap.from_list(
    "rainbow", ["#771b86", "#423bc6", "#447ecb", "#5ca8a1", "#87ba72", "#b4bd4b", "#dda83a", "#e46f2e", "#db211e"]
)
LIGHT = LinearSegmentedColormap.from_list(
    "light",
    ["#2e4eee", "#4f71f0", "#7491f2", "#a4b8f6", "#d1dbfb", "#eff3fd", "#fbfce8"]
    + ["#fefdba", "#fdfc7b", "#f4dc48", "#e7a83e", "#db7334", "#d0222a"],
)
SERIES = (("s", INK), ("o", BLUE), ("^", RUST), ("p", TEAL), (">", GOLD), ("D", PLUM))
# Bound states (BS), unstable poles (UP) and branch cuts (BC) at the lower (L), middle (M) and upper (U) singularity.
CHAIN = dict(zip(("LBS", "UBS", "UP", "LBC", "UBC", "BC"), (*SERIES[:5], ("D", TEAL)), strict=True))
SQUARE = dict(zip(("LBS", "UBS", "UPII", "UPIII", "LBC", "UBC"), SERIES, strict=True))
SQUARE |= {"MBC": ("*", "#8c564b"), "BC": SQUARE["LBC"]}
DETUNINGS = {-3.0: "-3J", -2.0: "-2J", -1.0: "-J", 0.0: "0"}
CONTRIBUTIONS, TIME, DETUNING = "Contributions", "$tJ$", r"$\Delta/J$"


def tag(ax: Axes, letter: str, x: float = 0.96, y: float = 0.95, **style) -> None:
    side = "right" if x > 0.5 else "left"
    ax.text(x, y, f"({letter})", ha=side, va="top", transform=ax.transAxes, **{"fontsize": 10} | style)


def arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], **style) -> None:
    ax.annotate("", end, start, arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8, "shrinkA": 0} | style)


def markers(ax: Axes, x: np.ndarray, y: np.ndarray, marker: str, color: str, **style) -> None:
    tint = 0.8 + 0.2 * np.array(to_rgb(color))
    ax.plot(x, y, marker, color=color, mfc=tint, **{"ms": 3.5, "mew": 0.7} | style)


def self_energy(bath: resolvent.Bath, E: np.ndarray, g: float = 1.0) -> np.ndarray:
    """Self-energy of the emitters on the real axis. The Markov approximation takes the rate -2 Im at the detuning."""
    with jax.enable_x64():
        return g**2 * np.asarray(resolvent.retarded(bath, E))


def scan(parts: pd.DataFrame, lattice: str, separation: tuple[int, int] = (0, 0), parity: int = 0) -> pd.DataFrame:
    return parts.groupby(["lattice", "n_x", "n_y", "parity"]).get_group((lattice, *separation, parity))


def contributions(ax: Axes, table: pd.DataFrame, series: dict, names: dict, **style) -> None:
    """Weights of the poles and cuts at time zero, with their names at the given places."""
    for name, place in names.items():
        markers(ax, table["Delta"], table[name].where(table[name] > 1e-3), *series[name], **style)
        if place is not None:
            ax.text(*place, name, color=series[name][1], ha="center", va="center", fontsize=8)


def light(ax: Axes, field: np.ndarray, percentile: float = 99.9, extent: tuple | None = None) -> None:
    """Amplitudes of the light. A few sites near the emitters are brighter than the color scale."""
    top = np.percentile(field, percentile)
    extent = extent or (0, field.shape[0], 0, field.shape[1])
    ax.imshow(field.T, cmap=LIGHT, vmin=0, vmax=top, origin="lower", extent=extent)


def whole(quadrant: xr.DataArray) -> np.ndarray:
    """A field on the periodic lattice that has the symmetry of the square, from one quadrant."""
    distance = np.abs(np.arange(-len(quadrant) + 1, len(quadrant) - 1))
    return quadrant.values[np.ix_(distance, distance)]


def contour(ax: Axes, cuts: tuple[float, ...], poles: dict[tuple[float, float], str]) -> None:
    """Path of integration in the complex plane, which surrounds the branch cuts on several Riemann sheets."""
    ax.set(xlim=(-3.8, 3.8), ylim=(-2.6, 1.2))
    ax.axis("off")
    for end in ((3.7, 0), (0, 1.1)):
        arrow(ax, (-end[0], -2.3 * end[1]), end, arrowstyle="<->")
    ax.text(3.3, -0.12, r"$\mathrm{Re}(z)$", ha="right", va="top")
    ax.text(-0.1, 1.05, r"$\mathrm{Im}(z)$", ha="right", va="center")
    for x in cuts:
        ax.plot([x - 0.05, x - 0.05, x + 0.05, x + 0.05], [-2.1, 0, 0, -2.1], color=BLUE)
        for side in (-1, 1):
            outside = x == (cuts[0] if side < 0 else cuts[-1])
            ends = [(x + 0.17 * side, y) for y in ((0.13, -2.1) if side < 0 else (-2.1, 0.13))]
            arrow(ax, *ends, color=GOLD, ls="-" if outside else "--")
    for left, right in pairwise(cuts):
        x = np.linspace(left + 0.17, right - 0.17, 50)
        ax.plot(x, -2.1 - 0.3 * np.sin(np.linspace(0, pi, 50)), color=GOLD, ls="--")
    phi = np.linspace(0, pi / 2, 50)
    for side, cut, energy in ((-1, cuts[0], -2.6), (1, cuts[-1], 2.6)):
        edge = cut + 0.17 * side
        ax.plot(edge + (3.4 * side - edge) * np.cos(phi), 0.13 - 2.23 * np.sin(phi), color=GOLD)
        ax.text(side * 2.7, -1.0, "1st RS", color=GOLD, ha="center")
        ax.plot(energy, 0, "o", color=RUST, mfc="white", ms=5, mew=1.2)
        arrow(ax, (side * 1.1, 0.8), (side * 2.5, 0.12), color=RUST)
    phi = np.linspace(0, pi, 30)
    top = [np.linspace(-3.4, -2.8, 2), -2.6 - 0.2 * np.cos(phi), np.linspace(-2.4, 2.4, 2), 2.6 - 0.2 * np.cos(phi)]
    height = [np.full(2, 0.13), 0.13 + 0.2 * np.sin(phi)] * 2
    ax.plot(np.r_[(*top, 3.4)], np.r_[(*height, 0.13)], color=GOLD)
    ax.text(0.15, 0.85, "Bound states", color=RUST)
    for (x, y), name in poles.items():
        ax.plot(x, y, "o", color=TEAL, mfc="white", ms=5, mew=1.2)
        ax.text(x, y - 0.17, name, color=TEAL, ha="center", va="top")


# ---------------------------------------------------------------------------
# Letter
# ---------------------------------------------------------------------------


def density_of_states() -> Figure:
    """Fig. 1 of the letter: dispersion with its contour at zero energy, and density of states."""
    fig = plt.figure(figsize=(6.3, 2.9))
    surface, density = fig.add_subplot(121, projection="3d"), fig.add_subplot(122)
    k = np.linspace(-pi, pi, 81)
    kx, ky = np.meshgrid(k, k)
    surface.plot_surface(kx, ky, -2 * (np.cos(kx) + np.cos(ky)), cmap=RAINBOW, rcount=80, ccount=80, alpha=0.9)
    surface.plot([pi, 0, -pi, 0, pi], [0, pi, 0, -pi, 0], 0, color="black", lw=2, zorder=10)
    surface.set(xlabel="$k_x$", ylabel="$k_y$", zlabel=r"$\omega(\mathbf{k})/J$", zlim=(-4, 4))
    surface.set(xticks=(-2, 0, 2), yticks=(-2, 0, 2), zticks=(-4, -2, 0, 2, 4))
    surface.zaxis.set_ticks_position("lower")
    surface.zaxis.set_label_position("lower")
    surface.zaxis.set_rotate_label(False)
    surface.zaxis.label.set_rotation(90)
    surface.view_init(elev=24, azim=-48)
    surface.set_box_aspect((1, 1, 0.8), zoom=1.1)
    surface.annotate(
        r"$\omega(\mathbf{k})/J = 0$", (0.38, 0.43), (0.43, 0.12), xycoords="axes fraction", ha="center",
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8}, bbox={"color": "white", "pad": 0.5},
    )  # fmt: skip
    E = np.linspace(-5, 5, 2000)
    D = -self_energy(sb.SquareBath(), E).imag / pi
    density.plot(E, D, color=INK, lw=1.4)
    area = density.fill_between(E, D, color="none")
    fade = LinearSegmentedColormap.from_list("fade", ["#3d3a98", "white"])
    image = density.imshow(np.linspace(0, 1, 256)[None], fade, aspect="auto", extent=(-4, 4, 0, 0.6))
    image.set_clip_path(area.get_paths()[0], density.transData)
    density.set(xlim=(-5, 5), ylim=(-0.01, 0.42), xticks=(-4, 0, 4), yticks=())
    density.set(xlabel="$E/J$", ylabel="$D(E)$ (arb. units)")
    tag(density, "b", 0.03)
    surface.text2D(0.02, 0.95, "(a)", fontsize=10, va="top", transform=surface.transAxes)
    return fig


def one_emitter(decay: pd.DataFrame, van_hove: pd.DataFrame, emission: xr.Dataset) -> Figure:
    """Fig. 2 of the letter: decay of one emitter, and its light at the time 100."""
    fig, axes = plt.subplot_mosaic("aa;bc", figsize=(4.6, 5.0), height_ratios=(1.15, 1))
    places = {-3.0: (210, 0.4), -2.0: (270, 0.3), -1.0: (318, 0.21), 0.0: (30, 0.5)}
    for (Delta, place), (marker, color) in zip(places.items(), (*SERIES[2:5], SERIES[5]), strict=True):
        markers(axes["a"], decay["tJ"][::8], decay[f"pop_Delta{Delta:g}"][::8], marker, color)
        if Delta:
            axes["a"].text(*place, f"${Delta:g}$", color=color)
    axes["a"].set(xlim=(-8, 408), ylim=(0, 1.2), xlabel=TIME, ylabel="$|C_e(t)|^2$")
    small = inset(axes["a"], (0.31, 0.57, 0.67, 0.4), xscale="log", yscale="log", xlim=(0.1, 1e4), ylim=(1e-8, 8))
    small.plot(van_hove["tJ"], van_hove["pop_g0.1"], color=PLUM)
    small.set(yticks=(1e-6, 1e-3, 1), xlabel=TIME)
    small.text(4, 1e-3, r"$\Delta/J = 0$", color=PLUM)
    axes["a"].annotate("", (165, 1.0), (75, 0.24), arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8}, zorder=6)
    tag(axes["a"], "a", 0.02, 0.12)
    for letter, Delta, percentile in (("b", -3.0, 99.99), ("c", 0.0, 99.97)):
        light(axes[letter], whole(emission["light"].sel(Delta=Delta)), percentile)
        axes[letter].text(256, 25, rf"$\Delta/J = {Delta:g}$", color="white", ha="center")
        axes[letter].text(20, 490, r"$|C_{\mathbf{n}}|$", color="white", va="top")
        axes[letter].set(xlabel="$n_x$", xticks=(200, 400), yticks=(200, 400))
        tag(axes[letter], letter, color="white")
    axes["b"].set_ylabel("$n_y$")
    axes["c"].tick_params(labelleft=False)
    return fig


def collective_states(states: xr.Dataset) -> Figure:
    """Fig. 3 of the letter: two and four emitters in phase and with alternating signs."""
    fig, axes = plt.subplot_mosaic("aa;bc;de", figsize=(4.6, 6.6))
    styles = {"4-": (BLUE, ":", (105, 0.87)), "2-": (INK, "-", (105, 0.6))}
    styles |= {"2+": (RUST, "--", (150, 0.32)), "4+": (TEAL, "-.", (42, 0.35))}
    for state, (color, ls, place) in styles.items():
        axes["a"].plot(states["t"], states["population"].sel(state=state), color=color, ls=ls, lw=1.6)
        axes["a"].text(*place, ket(state), color=color)
    axes["a"].set(xlim=(0, 200), ylim=(0, 1.1), xticks=range(0, 201, 50), xlabel=TIME, ylabel=r"$|C_\alpha(t)|^2$")
    tag(axes["a"], "a")
    windows = (("b", "2+", 512, (200, 400)), ("c", "2-", 256, (100, 200)))
    windows += (("d", "4-", 40, (10, 20, 30, 40)), ("e", "4+", 256, (100, 200)))
    for letter, state, side, ticks in windows:
        window = slice(256 - side // 2, 256 + side // 2)
        light(axes[letter], states["light"].sel(state=state).values[window, window], 100 if side == 40 else 99.99)
        axes[letter].set(xticks=ticks, yticks=ticks)
        axes[letter].text(0.5, 0.06, ket(state), color="white", ha="center", transform=axes[letter].transAxes)
        tag(axes[letter], letter, 0.03 if letter == "b" else 0.96, color="white")
    for letter in "bd":
        axes[letter].set_ylabel("$n_y$")
    for letter in "de":
        axes[letter].set_xlabel("$n_x$")
    return fig


def ket(state: str) -> str:
    return rf"$|\Phi_{{{state[0]},{state[1]}}}\rangle$"


# ---------------------------------------------------------------------------
# Long paper
# ---------------------------------------------------------------------------


def group_velocities() -> Figure:
    """Fig. 1: dispersion with the group velocities on four contours, and self-energy of one emitter with g = J."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(4.4, 5.8), height_ratios=(1.6, 1))
    k = np.linspace(-pi, pi, 301)
    omega = -2 * (np.cos(k) + np.cos(k[:, None]))
    image = top.imshow(omega, cmap=RAINBOW, origin="lower", extent=(-pi, pi, -pi, pi))
    bar = fig.colorbar(image, ax=top, ticks=(-4, 0, 4))
    bar.set_label(r"$\omega(\mathbf{k})/J$", labelpad=2)
    for lines in top.contour(k, k, omega, levels=(-3, -2, -1, 0), colors="none").allsegs:
        kx, ky = np.concatenate([line[::7] for line in lines]).T
        top.quiver(kx, ky, np.sin(kx), np.sin(ky), scale=18, width=0.003, headwidth=4)
    top.set(xlabel="$k_x$", ylabel="$k_y$", xticks=(-2, 0, 2), yticks=(-2, 0, 2))
    E = np.linspace(-6, 6, 1600)
    Sigma = self_energy(sb.SquareBath(), E)
    bottom.plot(E, -Sigma.imag, color=INK)
    for half in (E < 0, E > 0):  # the real part jumps at zero energy
        bottom.plot(E[half], Sigma.real[half], color=RUST, ls="--")
    bottom.set(xlim=(-6, 6), ylim=(-0.65, 1.1), yticks=(-0.5, 0, 0.5, 1), xlabel="$E/J$", ylabel=" ")
    bottom.text(-0.15, 0.7, r"$\Gamma_e/(2J)$", rotation=90, va="center", ha="center", transform=bottom.transAxes)
    label = r"$\delta\omega_e/J$"
    bottom.text(-0.15, 0.2, label, color=RUST, rotation=90, va="center", ha="center", transform=bottom.transAxes)
    tag(top, "a", 0.02)
    tag(bottom, "b", 0.02)
    return fig


def chain_decay(decay: pd.DataFrame) -> Figure:
    """Fig. 2: decay of one emitter that is coupled to a chain."""
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    places = {-3.0: (24, 1.01), -2.0: (24, 0.57), -1.0: (0.5, 0.01), 0.0: (19, 0.14)}
    for (Delta, place), (marker, color) in zip(places.items(), SERIES, strict=False):
        markers(ax, decay["tJ"][::5], decay[f"pop_Delta{Delta:g}"][::5], marker, color, ms=5)
        ax.text(*place, rf"$\Delta = {DETUNINGS[Delta]}$", color=color, fontsize=11)
    ax.set(xlim=(-0.8, 40.8), ylim=(-0.04, 1.1), xticks=range(0, 41, 10), xlabel=TIME, ylabel="$|C_e(t)|^2$")
    return fig


def chain_parts(parts: pd.DataFrame) -> Figure:
    """Fig. 3: path of integration for a chain, its parts at time zero, and rate of the unstable pole."""
    table = scan(parts, "chain").rename(columns={"UPII": "UP"})
    fig, (path, weight, rate) = plt.subplots(3, 1, figsize=(4.4, 6.6), height_ratios=(1.15, 1, 0.8))
    contour(path, (-1.7, 1.7), {(-0.6, -0.45): "Unstable\npole"})
    path.text(-1.97, -1.0, "Branch cut", color=BLUE, rotation=90, ha="right", va="center")
    path.text(1.97, -1.0, "Branch cut", color=BLUE, rotation=270, va="center")
    path.text(0.8, -2.0, "2nd RS", color=GOLD, ha="center")
    names = {"LBS": (-3.3, 0.8), "UBS": (3.3, 0.8), "UP": (0, 0.9), "LBC": (-2.8, 0.33), "UBC": (2.9, 0.33)}
    contributions(weight, table, CHAIN, names)
    weight.set(ylim=(0, 1.1), ylabel=CONTRIBUTIONS)
    weight.tick_params(labelbottom=False)
    Delta = np.linspace(-4, 4, 1600)
    rate.plot(Delta, -2 * self_energy(sb.ChainBath(), Delta, 0.4).imag, color=INK)
    markers(rate, table["Delta"], table["rate_II"], *CHAIN["UP"])
    rate.text(0, 0.2, "UP", color=RUST, ha="center")
    rate.text(-3.8, 0.24, "Markov (line)")
    rate.set(ylim=(0, 0.5), xlabel=DETUNING, ylabel=r"$\Gamma_{\mathrm{UP}}/J,\ \Gamma_e(\Delta)/J$")
    tag(path, "a", 0.0)
    tag(weight, "b", 0.98, 0.25)
    tag(rate, "c", 0.98)
    for ax in (weight, rate):
        ax.set_xlim(-4, 4)
    return fig


def chain_pair_parts(parts: pd.DataFrame) -> Figure:
    """Fig. 4: parts at time zero and rates for two emitters at the distance 1 (upper row) and 2 on a chain."""
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.2))
    names = [
        {"LBS": (-3.4, 0.8), "UBS": (3.2, 0.84), "UP": (0, 0.88), "LBC": (-3.3, 0.25), "UBC": (3.2, 0.17)},
        {"LBS": (-3.2, 0.84), "UBS": (3.4, 0.8), "UP": (0, 0.88), "LBC": (-3.2, 0.17), "UBC": (3.3, 0.25)},
        {"LBS": (-3.4, 0.8), "UBS": (3.4, 0.8), "UP": (0, 0.8), "BC": None},
        {"LBS": (-3.2, 0.84), "UBS": (3.2, 0.84), "UP": (0, 0.98), "BC": None},
    ]
    Delta = np.linspace(-2.2, 2.2, 1600)
    for row, n in enumerate((1, 2)):
        rate = axes[row, 2]
        for column, (parity, sign) in enumerate(((1, "+"), (-1, "-"))):
            ax, (marker, color) = axes[row, column], SERIES[column]
            table = scan(parts, "chain", (n, 0), parity).rename(columns={"UPII": "UP"})
            contributions(ax, table, CHAIN, names[2 * row + column], ms=3)
            ax.text(0, 0.45, f"$n_{{12}} = {n}$", ha="center")
            ax.set(xlim=(-4, 4), ylim=(0, 1.25))
            tag(ax, "abde"[2 * row + column], 0.03)
            rate.plot(Delta, -2 * self_energy(sb.ChainBath(separation=n, parity=parity), Delta, 0.4).imag, color=color)
            inside = table[table["Delta"].abs() < 2.2]
            markers(rate, inside["Delta"], inside["rate_II"], marker, color)
            y = 0.68 if sign == "+" else 0.32
            rate.text(-0.2, y, rf"$\Gamma_{sign}/J$", color=color, rotation=90, va="center", transform=rate.transAxes)
        rate.text(0, 0.72, f"$n_{{12}} = {n}$\n$g/J = 0.4$", ha="center")
        rate.set(xlim=(-2.2, 2.2), ylim=(0, 1), ylabel=" ")
        tag(rate, "cf"[row], 0.93)
        axes[row, 0].set_ylabel(CONTRIBUTIONS)
        axes[row, 1].tick_params(labelleft=False)
    for ax in axes[1, :2]:  # each of the two integrals alone diverges at this distance
        ax.text(0, 0.2, "LBC + UBC", color=TEAL, ha="center", fontsize=8)
    axes[0, 0].set_title("Symmetric", loc="center", fontsize=9)
    axes[0, 1].set_title("Antisymmetric", loc="center", fontsize=9)
    for upper, lower in axes.T:
        upper.tick_params(labelbottom=False)
        lower.set_xlabel(DETUNING)
    return fig


def chain_pairs(pairs: xr.Dataset) -> Figure:
    """Fig. 5: subradiant pairs on a chain, and the light between two emitters at the distance 42."""
    fig, (centre, middle, detuned) = plt.subplots(3, 1, figsize=(4.4, 6.6))
    for ax, case, Delta, stride in ((centre, "a", 0.0, 3), (detuned, "c", -sqrt(2), 5)):
        curves = pairs[f"population_{case}"]
        for curve, (marker, color) in zip(curves, SERIES, strict=True):
            plateau = (1 + 0.1**2 * curve[f"separation_{case}"].item() / (4 - Delta**2)) ** -2
            ax.axhline(plateau, color=color, lw=0.6)
            markers(ax, curve[f"t_{case}"][::stride], curve[::stride], marker, color, ms=3)
        ax.set(xlim=(0, curves[f"t_{case}"][-1]), ylabel=r"$|C_{\mathrm{sb}}(t)|^2$")
        tag(ax, case, y=1.0)
    centre.set(ylim=(0.76, 1.05))
    detuned.set(ylim=(0.5, 1.05), xlabel=TIME)
    centre.text(1, 0.775, r"$\Delta = 0$")
    detuned.text(2, 0.53, r"$\Delta = -\sqrt{2}J$")
    detuned.text(8, 0.97, "$n_{12} = 8n$")
    for ax, first, last, start, end in (
        (centre, "$n_{12} = 2$", "$n_{12} = 42$", (20, 1.005), (24, 0.8)),
        (detuned, "$n = 1$", "$n = 6$", (52, 0.96), (62, 0.63)),
    ):
        arrow(ax, start, end)
        ax.text(*start, first, ha="center", va="bottom")
        ax.text(*end, last, color=PLUM, ha="center", va="top")
    extent = (0, 40, pairs["site"][0] - 0.5, pairs["site"][-1] + 0.5)
    middle.imshow(pairs["light"].T, cmap=LIGHT, vmin=0, origin="lower", aspect="auto", extent=extent)
    middle.set(ylabel="Bath site")
    middle.text(1.5, 21, "$n_{12} = 42$", color="white", rotation=90, ha="center", va="center")
    middle.text(36, 50, "$|C_n(t)|^2$", color="white", ha="right", va="top")
    tag(middle, "b", color="white")
    return fig


def band_scan(decay: pd.DataFrame, emission: xr.Dataset) -> Figure:
    """Fig. 6: decay at eleven detunings, and the light at the time 100 in real space and in momentum space."""
    fig, axes = plt.subplot_mosaic("acdef;aghij", figsize=(9.6, 3.5), width_ratios=(1.9, 1, 1, 1, 1))
    for name, color in zip(decay.columns[1:], RAINBOW(np.linspace(0.15, 1, 11)), strict=True):
        axes["a"].semilogy(decay["tJ"], decay[name], color=color, lw=1.4)
    axes["a"].axvline(100, color=INK, ls=":")
    axes["a"].set(xlim=(-8, 408), ylim=(1e-5, 5), xlabel=TIME, ylabel="$|C_e(t)|^2$")
    axes["a"].text(220, 1.5, r"$\Delta = -5J$", color=BLUE, ha="center")
    axes["a"].text(240, 2e-3, r"$\Delta = 0$", color=RUST)
    arrow(axes["a"], (220, 1.2), (220, 3e-3))
    tag(axes["a"], "a")
    for upper, lower, (Delta, name) in zip("cdef", "ghij", DETUNINGS.items(), strict=True):
        light(axes[upper], whole(emission["light"].sel(Delta=Delta)), 99.97 if Delta else 99.9)
        light(axes[lower], whole(emission["waves"].sel(Delta=Delta)), 99.8, (-pi, pi, -pi, pi))
        axes[upper].xaxis.tick_top()
        axes[upper].set(xticks=(200, 400), yticks=(200, 400))
        axes[lower].set(xticks=(-pi, pi), yticks=(-pi, pi), xlabel="$k_x$")
        axes[lower].set(xticklabels=(r"$-\pi$", r"$\pi$"), yticklabels=(r"$-\pi$", r"$\pi$"))
        height = -2.8 if Delta else -0.2
        axes[lower].text(0, height, rf"$\Delta = {name}$", color="white", ha="center")
        for letter in (upper, lower):
            tag(axes[letter], letter, 0.03, color="white")
            axes[letter].tick_params(labelleft=letter in "cg")
    axes["c"].set_ylabel(r"$|C_{\mathbf{n}}(t)|$")
    axes["g"].set_ylabel(r"$|C_{\mathbf{k}}(t)|$")
    return fig


def square_parts(parts: pd.DataFrame) -> Figure:
    """Fig. 7: path of integration for the square lattice, its parts at time zero, and rates of the unstable poles."""
    table = scan(parts, "square")
    fig, (path, weight, rate) = plt.subplots(3, 1, figsize=(4.4, 6.6), height_ratios=(1.15, 1.1, 0.8))
    contour(path, (-1.8, 0.0, 1.8), {(-0.9, -0.45): "UPII", (0.9, -0.45): "UPIII"})
    for x, name in ((-2.07, "LBC"), (-0.27, "MBC"), (2.3, "UBC")):
        path.text(x, -1.5, name, color=BLUE, rotation=90, ha="right", va="center")
    path.text(-0.95, -2.0, "2nd RS", color=GOLD, ha="center")
    path.text(0.9, -2.0, "3rd RS", color=GOLD, ha="center")
    names = {"LBS": (-5.2, 1.08), "UBS": (5.2, 1.08), "UPII": (-1.9, 1.16), "UPIII": (1.9, 1.16)}
    names |= {"LBC": (-4.8, 0.33), "MBC": (0, 0.42), "UBC": (4.8, 0.33)}
    contributions(weight, table, SQUARE, names)
    weight.axvspan(-0.5, 0.5, color="#c9c9ea", lw=0)
    weight.set(ylim=(0, 1.3), ylabel=CONTRIBUTIONS)
    weight.tick_params(labelbottom=False)
    rates(rate, table, sb.SquareBath())
    rate.set(ylim=(0, 1.25), yticks=np.linspace(0, 1.2, 7))
    rate.set(xlabel=DETUNING, ylabel=r"$-2\,\mathrm{Im}(z_{\mathrm{UP}})/J$")
    for ax in (weight, rate):
        ax.set_xlim(-6, 6)
    rate.text(-2.4, 0.87, "UPII", color=RUST, ha="center")
    rate.text(2.4, 0.87, "UPIII", color=TEAL, ha="center")
    rate.text(0, 0.2, "Markov (line)", ha="center")
    tag(path, "a", 0.0)
    tag(weight, "b", 0.98)
    tag(rate, "c", 0.98)
    return fig


def rates(ax: Axes, table: pd.DataFrame, bath: resolvent.Bath) -> None:
    """Rates of the two unstable poles on a square lattice for g = J, and the rate of the Markov approximation."""
    Delta = np.linspace(-6, 6, 1600)
    ax.plot(Delta, -2 * self_energy(bath, Delta).imag, color=INK)
    for name in ("II", "III"):
        rate = table[f"rate_{name}"]
        markers(ax, table["Delta"], rate.where(rate > 0), *SQUARE[f"UP{name}"])


def van_hove_decay(decay: pd.DataFrame) -> Figure:
    """Fig. 8: decay at the Van Hove singularity in the middle of the band."""
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for name, color, y in (("0.1", BLUE, 3e-3), ("0.2", GOLD, 3e-4), ("0.3", RUST, 3e-5)):
        ax.loglog(decay["tJ"], decay[f"pop_g{name}"], color=color, lw=1.6)
        ax.text(1.15, y, f"$g = {name}J$", color=color, fontsize=11)
    ax.text(1.15, 3e-7, r"$\Delta = 0$", fontsize=11)
    ax.set(xlim=(0.9, 1.2e4), ylim=(1e-8, 1.5), xlabel=TIME, ylabel="$|C_e(t)|^2$")
    return fig


def square_pair_parts(parts: pd.DataFrame) -> Figure:
    """Fig. 9: parts at time zero and rates for two emitters at the distances (1, 0) and (1, 1)."""
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.2), sharex=True, sharey="row")
    nowhere = dict.fromkeys(("LBS", "UPII", "UPIII", "UBS", "BC"))
    names = {
        "b": {"LBS": (-5, 0.65), "UPII": (-2.5, 0.78), "UPIII": (1.6, 0.66), "UBS": (4.9, 0.8), "BC": (-0.4, 0.32)},
        "c": {"LBS": (-5, 0.78), "UPII": (-2.8, 0.72), "UPIII": (2.6, 0.72), "UBS": (5, 0.78), "BC": (0, 0.3)},
    }
    cases = [((1, 0), -1), ((1, 0), 1), ((1, 1), -1), ((1, 1), 1)]
    for column, ((separation, parity), upper, lower) in enumerate(zip(cases, "abcd", "efgh", strict=True)):
        table, (weight, rate) = scan(parts, "square", separation, parity), axes[:, column]
        contributions(weight, table, SQUARE, names.get(upper, nowhere), ms=3)
        rates(rate, table, sb.SquareBath(diagonal=1 if separation == (1, 1) else None, parity=parity))
        weight.text(0, 1.27, rf"$\Sigma_{'+' if parity > 0 else '-'}(z)$", ha="center")
        weight.set_title(rf"$\mathbf{{n}} = {separation}$", loc="center", fontsize=9)
        rate.set_xlabel(DETUNING)
        tag(weight, upper, 0.03)
        tag(rate, lower, 0.03)
    axes[0, 0].set(xlim=(-6, 6), ylim=(0, 1.42), yticks=np.linspace(0, 1.4, 8), ylabel=CONTRIBUTIONS)
    axes[1, 0].set(ylim=(0, 2), ylabel=r"$\Gamma_\pm/J$")
    axes[1, 2].text(-5.8, 1.1, "Markov (line)")
    return fig


def square_pairs(pairs: xr.Dataset) -> Figure:
    """Fig. 10: two emitters on a diagonal in the antisymmetric (left) and symmetric state, and their light."""
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 5.0), height_ratios=(0.8, 1.2))
    for column, (parity, sign) in enumerate(((-1, "-"), (1, "+"))):
        upper, lower = axes[:, column]
        for k, (curve, (_, color)) in enumerate(zip(pairs["population"].sel(parity=parity), SERIES, strict=False)):
            upper.plot(pairs["t"], curve, color=color, lw=1.6)
            x, y = (3, 0.42) if parity < 0 else (76, 0.85)
            upper.text(x, y - 0.1 * k, f"$n = {curve['n'].item()}$", color=color)
        upper.set(xlim=(0, 100), ylim=(0, 1.1), xlabel=TIME, ylabel=f"$|C_{sign}(t)|^2$")
        light(lower, pairs["light"].sel(parity=parity).values, 99.85)
        lower.text(256, 25, "$n = 4$", color="white", ha="center", fontsize=11)
        lower.set(xlabel="$n_x$", xticks=(200, 400), yticks=(200, 400))
        tag(upper, "ab"[column])
        tag(lower, "cd"[column], color="white")
    axes[1, 0].set_ylabel("$n_y$")
    axes[1, 1].tick_params(labelleft=False)
    return fig


def pole_rates(poles: pd.DataFrame) -> Figure:
    """Fig. 11: superradiant (solid) and subradiant (dashed) poles of two emitters at the distance (n, n)."""
    fig, axes = plt.subplots(4, 1, figsize=(4.4, 7.4), sharex=True, height_ratios=(1.25, 1, 1, 1))
    top, shift, bright, dark = axes
    for (_, pole), color in zip(poles.groupby("g"), RAINBOW(np.linspace(0.1, 1, 8)), strict=True):
        n, line = pole["n"], {"color": color, "lw": 1.1}
        top.plot(n, pole["superradiant_rate"], "o-", mfc="white", **line)
        top.plot(n, pole["subradiant_rate"], "o--", mfc="white", **line)
        top.plot(n, pole["superradiant_rate"] + pole["subradiant_rate"], ":", **line)
        shift.plot(n, pole["superradiant_shift"], **line)
        bright.plot(n, pole["superradiant_loss"], **line)
        dark.semilogy(n, pole["subradiant_loss"], "--", **line)
    top.set(ylim=(0, 2), yticks=(0, 0.5, 1, 1.5, 2), ylabel=r"$\Gamma_{\mathrm{sp,sb}}/\bar{\Gamma}_e$")
    top.text(13, 0.8, "$g = 10^{-1}J$", color=RUST, ha="center")
    top.text(13, 0.02, r"$g = 5 \times 10^{-4}J$", color=BLUE, ha="center")
    arrow(top, (13, 0.2), (13, 0.75))
    shift.set(ylim=(1.85, 2), yticks=np.linspace(1.86, 2, 8), ylabel=r"$\delta_{\mathrm{sp}}/\delta_e$")
    bright.set(ylim=(0.05, 0.15), ylabel=r"$1 - |R_{\mathrm{sp}}|$")
    dark.set(ylim=(1e-16, 1e-2), ylabel=r"$1 - |R_{\mathrm{sb}}|$", xlabel="$n$", xlim=(0.5, 25.5))
    dark.set_yticks([1e-16, 1e-13, 1e-10, 1e-7, 1e-4])
    for ax, letter, place in zip(axes, "abcd", ((0.98, 0.14), (0.98, 0.95), (0.02, 0.95), (0.98, 0.17)), strict=True):
        tag(ax, letter, *place)
    return fig


def subradiant_scaling(rates: pd.DataFrame) -> Figure:
    """Fig. 12: subradiant rate of two emitters at the distance (2n, 2n) (markers) and Eq. (49) (lines)."""
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for k, ((_, rate), (marker, color)) in enumerate(zip(rates.groupby("g_over_J"), SERIES, strict=False)):
        ax.loglog(rate["two_n"], rate["gamma_sb_asymp_over_Ge"], color=color, lw=1.6)
        markers(ax, rate["two_n"], rate["gamma_sb_exact_over_Ge"], marker, color, ms=5)
        ax.text(330, 0.2 / 1.2**k, f"$g = 10^{{{k - 4}}}J$", color=color, ha="right", va="center")
    ax.set(xlim=(1.8, 360), ylim=(0.1, 1.15), xlabel="$2n$", ylabel=r"$\Gamma_{\mathrm{sb}}/\bar{\Gamma}_e$")
    ticks = (0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0)
    ax.set_yticks(ticks, [f"{y:.2f}" for y in ticks])
    ax.set_xticks((5, 10, 50, 100), ("5", "10", "50", "100"))
    ax.tick_params(which="minor", labelleft=False, labelbottom=False)
    return fig


def four_emitters(four: xr.Dataset, limits: pd.DataFrame, published: pd.DataFrame) -> Figure:
    """Fig. 13: light that is trapped by four emitters, with the published curve for n = 8 in the inset."""
    fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(4.4, 7.4), height_ratios=(1, 1.6, 0.9))
    large = four["population"].sel(side=2048)
    for curve, color in zip(large, RAINBOW(np.linspace(0.1, 1, 8)), strict=True):
        top.plot(four["t"], curve, color=color, lw=1.4)
    top.set(xlim=(0, 1000), ylim=(0.32, 1.06), xlabel=TIME, ylabel="$|C_4(t)|^2$")
    arrow(top, (270, 0.99), (330, 0.71))
    top.text(270, 1.0, "$n = 1$", color=BLUE, ha="center", va="bottom")
    top.text(330, 0.7, "$n = 8$", color=RUST, ha="center", va="top")
    sites = ("(2n, 0)", "(0, 2n)", "(2n, 4n)", "(4n, 2n)")
    top.text(20, 0.34, "\n".join(rf"$\mathbf{{n}}_{j} = {site}$" for j, site in enumerate(sites, 1)), fontsize=7)
    small = inset(top, (0.5, 0.14, 0.38, 0.42), xlim=(250, 1000), ylim=(0.748, 0.776))
    for side, color, ls in ((2048, RUST, "-"), (1024, TEAL, ":"), (512, BLUE, "--")):
        small.plot(four["t"], four["population"].sel(side=side, n=8), color=color, ls=ls, lw=1, label=f"${side}^2$")
    small.plot(published["tJ"][::2], published["population"][::2], ".", color=INK, ms=2.2, label="published")
    small.legend(fontsize=6, loc="upper right", ncols=2, columnspacing=0.8, handlelength=1.5, borderaxespad=0.2)
    light(middle, four["light"].sel(light_side=256).values, 100)
    middle.set(xlabel="$n_x$", ylabel="$n_y$")
    middle.text(75, 8, "$n = 8$", color="white", ha="center", fontsize=12)
    scheme = middle.inset_axes((0.02, 0.6, 0.38, 0.38), facecolor="white")
    scheme.set(xlim=(-3.6, 3.6), ylim=(-3.6, 3.6), xticks=(), yticks=())
    for line in range(-3, 4):
        scheme.axhline(line, color="#d0d4d8", lw=0.4)
        scheme.axvline(line, color="#d0d4d8", lw=0.4)
    for x, y in ((0, -2), (-2, 0), (0, 2), (2, 0)):
        for sign in (-1, 1):
            scheme.plot([x - 1.4, x + 1.4], [y - 1.4 * sign, y + 1.4 * sign], color=RUST, lw=0.9)
        scheme.plot(x, y, "o", color=BLUE, ms=5)
    n = np.linspace(1, 8, 100)
    bottom.plot(n, sb.four_emitter_subradiant_steady_amplitude(n, 0.05) ** 2, color=INK)
    limits = limits[limits["lattice_side"] == 2048]
    markers(bottom, limits["n"], limits["lattice_t1000"], "s", INK, ms=5)
    bottom.set(xlim=(0.8, 8.2), ylim=(0, 1.1), xlabel="$n$", ylabel=r"$|C_4(\infty)|^2$")
    bottom.text(4.5, 0.25, r"$\left(1 + g^2 n^2/J^2\right)^{-2}$", ha="center")
    tag(top, "a", 0.98, 0.2)
    tag(middle, "b", 0.98, 0.97, color="white")
    tag(bottom, "c", 0.98)
    return fig


def many_emitters(decay: pd.DataFrame, ratios: pd.DataFrame, published: pd.DataFrame) -> Figure:
    """Fig. 14: decay of up to 15 emitters in phase, and their rates with the published ones (crosses)."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(4.4, 5.6))
    for name, color in zip(decay.columns[1:], RAINBOW(np.linspace(0.08, 1, 15)), strict=True):
        top.plot(decay["tJ"], decay[name], color=color)
    top.axhline(exp(-1), color=GRAY, ls="--", lw=1)
    top.text(1, exp(-1) + 0.02, "$e^{-1}$", color=GRAY)
    top.set(xlim=(0, 50), ylim=(0, 1.3), xlabel=TIME, ylabel="$|C_{N_e}(t)|^2$")
    top.text(9, 1.18, "$g = 0.1J$")
    top.text(11, 0.93, "$N_e = 1$", color=PLUM, ha="center", va="bottom")
    top.text(11, 0.17, "$N_e = 15$", color=RUST, ha="center", va="top")
    arrow(top, (11, 0.92), (11, 0.19))
    small = inset(top, (0.62, 0.62, 0.36, 0.36), yscale="log", xlim=(0, 50), ylim=(1e-5, 1.5), yticks=(1e-4, 1e-2, 1))
    small.plot(decay["tJ"], decay["pop_15"], color=RUST)
    ratios = ratios[ratios["lattice_side"] == 2048]
    # The two weaker couplings enclose the published points for g = 0.05 J.
    for g, y in ((0.035, 5.3), (0.04, 4.9)):
        ratio = ratios[ratios["g_over_J"] == g]
        bottom.plot(ratio["N_e"], ratio["rate_ratio"], ":", color=GRAY, lw=0.9)
        bottom.text(15.3, y, f"${g:g}J$", color=GRAY, fontsize=7, va="center")
    places = ((0.1, 5, 1.55), (0.05, 2.8, 3.6), (0.075, 13.2, 2.75))
    for (g, x, y), (marker, color) in zip(places, SERIES, strict=False):
        ratio, points = ratios[ratios["g_over_J"] == g], published[published["label"] == f"g={g:g}J"]
        markers(bottom, ratio["N_e"], ratio["rate_ratio"], marker, color, ms=5)
        bottom.plot(points["N_e"], points["rate_ratio"], "x", color=color)
        bottom.text(x, y, f"$g = {g:g}J$", color=color, ha="center")
    bottom.text(0.7, 5.3, r"$|C_{N_e}(t = \Gamma_{N_e}^{-1})|^2 = e^{-1}$")
    bottom.text(0.7, 4.75, r"$\times$ published")
    bottom.set(xlim=(0.4, 16.8), ylim=(0, 6), xlabel="$N_e$", ylabel=r"$\Gamma_{N_e}/\Gamma_1$")
    tag(top, "a", 0.02)
    tag(bottom, "b", 0.98, 0.15)
    return fig


def optical_lattice(ax: Axes) -> None:
    """Atoms in a deep lattice (blue) as emitters and in a shallow lattice (red) as light."""
    ax.set(xlim=(-3.2, 3.4), ylim=(-0.05, 3.2))
    ax.axis("off")
    x, well = np.linspace(-2.6, 2.6, 400), 1.3  # distance of the wells
    ax.plot(x, 0.55 - 0.4 * np.cos(2 * pi * x / well), color=BLUE, lw=2)
    ax.plot(x, 1.95 - 0.06 * np.cos(2 * pi * x / well), color=RUST, lw=1.8)
    for center in (-well, 0, well):
        ax.fill_between(x, 0, 0.55 * np.exp(-(((x - center) / 0.15) ** 2)), color=BLUE, alpha=0.3, lw=0)
    for y, name in ((0.55, r"$\omega_e$"), (1.95, r"$\omega_a$"), (2.95, r"$\omega_{\mathrm{aux}}$")):
        ax.plot([-2.6, 2.6], [y, y], color=INK, lw=1)
        ax.text(2.75, y, name, va="center", fontsize=11)
    ax.plot([-2.6, 2.6], [2.78, 2.78], color=GRAY, ls=":", lw=1)
    ax.plot(0, 0.55, "o", color=BLUE, ms=9)
    ax.plot(0, 1.95, "o", color=RUST, ms=9)
    arrow(ax, (0, 0.72), (0, 1.8), arrowstyle="<->", lw=1.4)
    for x, bottom in ((-0.28, 0.6), (-0.13, 2.1)):
        arrow(ax, (x, bottom), (x, 2.78), arrowstyle="<->", color=GRAY)
    for side in (-1, 1):
        bend = f"arc3,rad={-0.4 * side}"
        arrow(ax, (0.25 * side, 1.8), (1.1 * side, 1.8), arrowstyle="<->", color=RUST, connectionstyle=bend, lw=1.2)
    ax.text(0.1, 1.25, "$g$", fontsize=11)
    ax.text(0.68, 1.3, "$J$", color=RUST, fontsize=11)
    ax.text(0.3, 2.2, r"$a_{\mathbf{k}}$", fontsize=11)
    ax.text(-2.95, 0.85, "$b_i$", fontsize=11)


def bath_loss(loss: pd.DataFrame) -> Figure:
    """Fig. 15: scheme with ultracold atoms, and decay of the subradiant state of four emitters in a lossy bath."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(4.4, 5.4), height_ratios=(1, 1.05))
    optical_lattice(top)
    places = [("0", INK, (0.05, 3e-2)), ("0.01", BLUE, (20, 3e-3)), ("0.02", TEAL, (20, 8e-4))]
    places += [("0.05", GOLD, (20, 2.2e-4)), ("0.1", RUST, (20, 6e-5))]
    for ratio, color, place in places:
        above = {"ls": "--", "zorder": 3} if ratio == "0" else {}
        bottom.loglog(loss["tJ"], loss[f"loss_{ratio}"], color=color, lw=1.6, **above)
        bottom.text(*place, rf"$\kappa/g = {ratio}$", color=color, fontsize=11)
    bottom.set(xlim=(0.01, 1e4), ylim=(1e-5, 1), xlabel=TIME, ylabel="$1 - |C_4(t)|^2$")
    tag(top, "a", 0.0)
    tag(bottom, "b", 0.02)
    return fig


FIGURES = {
    "1705_06673_fig1": (density_of_states,),
    "1705_06673_fig2": (one_emitter, "square_decay.csv", "van_hove_decay_2d.csv", "emission.nc"),
    "1705_06673_fig3": (collective_states, "collective_states.nc"),
    "1705_06677_fig1": (group_velocities,),
    "1705_06677_fig2": (chain_decay, "chain_decay.csv"),
    "1705_06677_fig3": (chain_parts, "contour_parts.csv"),
    "1705_06677_fig4": (chain_pair_parts, "contour_parts.csv"),
    "1705_06677_fig5": (chain_pairs, "chain_pairs.nc"),
    "1705_06677_fig6": (band_scan, "square_decay.csv", "emission.nc"),
    "1705_06677_fig7": (square_parts, "contour_parts.csv"),
    "1705_06677_fig8": (van_hove_decay, "van_hove_decay_2d.csv"),
    "1705_06677_fig9": (square_pair_parts, "contour_parts.csv"),
    "1705_06677_fig10": (square_pairs, "square_pairs.nc"),
    "1705_06677_fig11": (pole_rates, "pole_rates.csv"),
    "1705_06677_fig12": (subradiant_scaling, "two_qe_subradiant_scaling.csv"),
    "1705_06677_fig13": (four_emitters, "four_emitters.nc", "four_qe_subradiance.csv", "published_fig13a_n8.csv"),
    "1705_06677_fig14": (
        many_emitters,
        "many_emitter_decay.csv",
        "many_qe_superradiance.csv",
        "published_fig14b.csv",
    ),
    "1705_06677_fig15": (bath_loss, "bath_loss.csv"),
}
