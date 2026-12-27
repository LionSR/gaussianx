r"""Figures of `arXiv:2108.13730v2` in the layout and the colors of the paper.

`FIGURES` names the function that draws a figure and the files of `data/` that this function takes.
"""

from functools import partial

from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, TEAL, box_spines

SITES, TICKS = np.arange(1, 49), (10, 20, 30, 40)
SPIN, MODE = "Spin site $i$", "Normal mode index $n$"
FORCE, WIDTH = "Coupling $F_z$", r"$W_z$"
HALVES = {np.pi / 2: r"$\pi/2$", np.pi: r"$\pi$", 3 * np.pi / 2: r"$3\pi/2$"}
NEAR_PI = {np.pi - 0.4: r"$\pi - 0.4$", np.pi: r"$\pi$", np.pi + 0.4: r"$\pi + 0.4$"}


def panel(ax: Axes, letter: str, **settings) -> None:
    box_spines(ax)
    ax.text(0.04, 0.95, f"({letter})", va="top", transform=ax.transAxes, **settings)


def couplings(fig: Figure, ax: Axes, g: xr.DataArray) -> None:
    image = ax.imshow(g.transpose("mode", "site"), origin="lower", extent=(0.5, 48.5, 0.5, 48.5), cmap="coolwarm")
    fig.colorbar(image, ax=ax)
    box_spines(ax)
    ax.set(xlabel=SPIN, ylabel=MODE, xticks=(1, *TICKS), yticks=(1, *TICKS))


def normal_modes(modes: xr.Dataset) -> Figure:
    """Fig. 1(b, c): squared frequencies for four elasticities, and the couplings at ξ = 0."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.8))
    for xi, color, line in ((3.0, "red", "--"), (0.0, "olive", ":"), (-0.9, "blue", ":"), (-3.0, "black", "-")):
        square = modes["omega"].sel(xi=xi) ** 2
        left.semilogy(modes["mode"], square, ls=line, color=color, marker="o", ms=2.5, label=rf"$\xi = {xi:g}$")
    panel(left, "b")
    left.set(xlabel=MODE, ylabel=r"$\Omega_n^2 / \omega_z^2$", xlim=(1, 48), ylim=(0.9, 4500), xticks=TICKS)
    left.legend(loc="center right", bbox_to_anchor=(1.0, 0.57))
    couplings(fig, right, modes["g"].sel(xi=0.0))
    right.set_title("(c) Coupling $g_{in}$", loc="left")
    return fig


def soft_and_stiff(modes: xr.Dataset) -> Figure:
    """Fig. S2: couplings of a soft and a stiff chain."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.8))
    for ax, xi in zip(axes, (3.0, -3.0)):
        couplings(fig, ax, modes["g"].sel(xi=xi))
        ax.set_title(rf"$\xi = {xi}$", loc="center")
    return fig


def exchange_decay(table: pd.DataFrame) -> Figure:
    """Fig. S1: transverse exchange for twice the printed stiffness, which matches the published curves."""
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for power, color, line in ((-1, "green", ":"), (-2, "black", "--"), (-3, "blue", "-")):
        curve = table[(table["coefficient"] == 2) & (table["beta"] == 10.0**power) & (table["distance"] < 24)]
        ax.semilogy(curve["distance"], curve["ratio"], line, color=color, label=rf"$\log\beta_{{x,y}} = {power}$")
    distance = np.arange(1.0, 24.0)
    ax.semilogy(distance, distance**-3, "o", ms=4, label="$1/j^3$")
    box_spines(ax)
    ax.set(xlabel="$j$", ylabel="$J_{i,i+j} / J_{i,i+1}$", xticks=range(0, 24, 5))
    ax.legend()
    return fig


def ground_energies(table: pd.DataFrame) -> Figure:
    """Fig. S3: energies of Slater and paired states with the published points."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9))
    for ax, letter, xi, limits in zip(axes, "ab", (-3.0, 3.0), ((-6, -1), (9, 10.5))):
        energies = table[table["xi"] == xi].set_index("F_z")
        slater, paired = (energies[energies["paired"] == kind] for kind in (False, True))
        ax.plot(slater["E_NGS_published"], "o", color="red", ms=5, mec="black", mew=0.4, label="published NGS")
        ax.plot(slater["E_DMRG_published"], "x", color="black", ms=5, label="published DMRG")
        ax.plot(slater["energy_per_2N"], color=BLUE, label="Slater states")
        ax.plot(paired["energy_per_2N"], "--", color=TEAL, label="paired states")
        panel(ax, letter)
        ax.set(xlabel=FORCE, xlim=(1.85, 3.55), ylim=limits)
        ax.legend(loc="upper right")
    axes[0].set_ylabel(r"Ground-state energy $E_\mathrm{GS} / 2N$")
    return fig


def textures(data: xr.Dataset, *, paired: bool) -> Figure:
    """Fig. S4 with paired states, or Fig. 3, whose published states have a fixed number, with Slater states."""
    data = data.sel(paired=int(paired))
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.3), sharex=True, sharey="row")
    for column, tag in enumerate(("SC", "", "CDW", "pCDW")):
        upper, lower = axes[:, column]
        point = data.isel(panel=column)
        Pi, (low, high) = point["Pi"], (point["Pi"].min().item(), point["Pi"].max().item())
        colors = {"cmap": "bwr", "norm": TwoSlopeNorm(0.0, low, high)} if low < 0 else {"cmap": "Reds"}
        image = upper.imshow(Pi, origin="lower", extent=(0.5, 48.5, 0.5, 48.5), aspect="auto", **colors)
        bar = fig.colorbar(image, ax=upper, location="top", aspect=18)
        bar.ax.set_xscale("linear")
        bar.locator = plt.MaxNLocator(3)
        upper.text(0.92, 0.08, tag, ha="right", transform=upper.transAxes)
        style, color = ("x--", "firebrick") if paired else ("o-", "0.35")
        lower.plot(SITES, point["density"], style, color=color, ms=3, lw=0.6)
        lower.set(xlabel="Spin index $i$", xticks=TICKS, ylim=(0, 1))
        panel(upper, "abcd"[column])
        panel(lower, "efgh"[column], bbox={"fc": "white", "ec": "none", "pad": 1})
    axes[0, 0].set(ylabel="Phonon index $j$", yticks=TICKS)
    axes[1, 0].set_ylabel(r"$\langle c_i^\dagger c_i \rangle$" if paired else r"$\langle 1 + \sigma_i^z \rangle / 2$")
    return fig


def structure_factors(data: xr.Dataset) -> Figure:
    """Fig. S5: the scale is S(q)/4 of Eq. S44."""
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.4))
    for ax, letter in zip(axes, "abc"):
        curve = data["S"].sel(panel=letter)
        window = 0.4 if letter == "a" else np.pi - 0.5
        curve = curve.where(abs(curve["q"] - np.pi) <= window, drop=True)
        ax.plot(curve["q"], curve, color="blue", lw=0.9)
        panel(ax, letter)
        ticks = NEAR_PI if letter == "a" else HALVES
        ax.set(xlabel="Momentum $q$", xlim=(np.pi - window, np.pi + window), ylim=(0, None))
        ax.set_xticks(list(ticks), list(ticks.values()))
    axes[0].set_ylabel("Structure factor $S(q)$")
    return fig


def domain_wall(profiles: xr.Dataset, widths: pd.DataFrame, published: pd.DataFrame) -> Figure:
    """Fig. S6: the domain wall in a chain of 48 sites, and the published widths with ours by two definitions."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.9))
    density = profiles["density"].sel(F_z=5.0).to_numpy()
    first, last = SITES[(density > 0.03) & (density < 0.97)][[0, -1]] + (-0.5, 0.5)
    left.axvspan(first, last, color="gold", alpha=0.3, lw=0)
    left.plot(SITES, density, "o-", color="0.45", ms=3, lw=0.6)
    left.annotate("", (first, 0.5), (last, 0.5), arrowprops={"arrowstyle": "<->"})
    left.text(last - 1, 0.46, WIDTH, ha="right", va="top")
    for site in (4, 7, 10, 13):
        left.annotate("", (site, 0.04), (site, 0.17), arrowprops={"arrowstyle": "->"})
        left.annotate("", (49 - site, 0.96), (49 - site, 0.83), arrowprops={"arrowstyle": "->"})
    panel(left, "a")
    left.set(xlabel="Site $i$", ylabel=r"$\langle 1 + \sigma_i^z \rangle / 2$", xlim=(1, 48), yticks=(0, 1))
    right.plot(published["F_z"], published["W_z"], "o--", color="blue", ms=3, lw=0.8, label="published")
    walls = widths[widths["imbalance"] > 0.25]
    for N, color in zip((32, 48, 64, 96), (GOLD, INK, TEAL, PLUM)):
        curve = walls[walls["N"] == N].set_index("F_z")
        right.plot(curve["W_root"], color=color, lw=0.9, label=rf"$\sqrt{{W_z}}$, $N = {N}$")
        if N == 48:
            right.plot(curve["W_sum"], ":", color=color, label=r"$\sum_n (1 - |\langle\sigma_n^z\rangle|)$, $N = 48$")
    panel(right, "b")
    right.set(xlabel=FORCE, ylabel=WIDTH, xlim=(3, 10), ylim=(0, 14))
    right.legend(loc="upper right", fontsize=7, labelspacing=0.15)
    return fig


def phase_diagram(points: pd.DataFrame, published: pd.DataFrame) -> Figure:
    """Fig. 2: paired states where the chain is soft and Slater states elsewhere, with the published NGS points.

    The dotted line in the CDW is not in the paper. It marks the onset of the density wave of period 3.
    """
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True)
    fig.get_layout_engine().set(w_pad=0.0, wspace=0.0)
    for ax, N_e, title, lowest in zip(axes, (24, 12), (r"$\nu = 1/2$", r"$\nu = 1/4$"), (1.0, 0.9)):
        lines = points[(points["N_e"] == N_e) & (points["paired"] == (points["xi"] >= 1))]
        xi = np.round(np.linspace(-3.0, 3.0, 61), 1)

        def edge(phases):
            """First F_z of every ξ in one of these phases, or 9, beyond the frame, if there is none."""
            return lines[lines["phase"].isin(phases)].groupby("xi")["F_z"].min().reindex(xi, fill_value=9.0)

        ordered, separated = edge(["CDW", "period 3"]), edge(["PS", "pCDW"])
        last = lines[lines["phase"] != "PS"].groupby("xi")["F_z"].max()  # the last point of every ξ outside of PS
        full = lines[lines["F_z"] > lines["xi"].map(last)].groupby("xi")["F_z"].min().reindex(xi, fill_value=9.0)
        ax.set_facecolor("#DCDCFB")
        ax.fill_betweenx(xi, np.minimum(ordered, separated), separated, color="#EEEEFE", lw=0)
        ax.fill_betweenx(xi, separated, full, color="#FEF6F6", lw=0)
        ax.fill_betweenx(xi, full, 9.0, color="#FFD5D5", lw=0)
        reference = published[published["filling"] == N_e / 48]
        ax.plot(reference["F_z"], reference["xi"], "o", mfc="none", color=GRAY, ms=5, mew=0.6, label="published NGS")
        half = separated < full  # the pCDW, whose line ends on that of PS
        for line, label in ((separated.where(half | half.shift(fill_value=False)), None), (full, "NGS")):
            ax.plot(line, xi, "o--", color="blue", ms=2.5, lw=0.6, label=label)
        third = edge(["period 3"])
        ax.plot(third.where(third < separated), xi, ":", color="blue", lw=0.9)
        box_spines(ax)
        ax.set_title(title, loc="center")
        ax.set(xlabel="Coupling strength $F_z$", xlim=(lowest, 4.0), ylim=(-3, 3), xticks=(1.0, 2.0, 3.0))
        ax.text(1.4, 2.3, "SC", ha="center")
        ax.text(2.5, 0.0, "PS", ha="center")
    axes[0].text(1.4, -2.4, "CDW", ha="center")
    axes[1].text(1.1, -2.8, "CDW", ha="center")
    axes[1].text(2.25, -2.75, "pCDW", ha="center")
    axes[0].set_ylabel(r"$\xi$")
    axes[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.3))
    return fig


FIGURES = {
    "2108_fig1": (normal_modes, "modes.nc"),
    "2108_fig2": (phase_diagram, "phase_diagram.csv", "fig2_published.csv"),
    "2108_fig3": (partial(textures, paired=False), "textures.nc"),
    "2108_figS1": (exchange_decay, "exchange.csv"),
    "2108_figS2": (soft_and_stiff, "modes.nc"),
    "2108_figS3": (ground_energies, "energies.csv"),
    "2108_figS4": (partial(textures, paired=True), "textures.nc"),
    "2108_figS5": (structure_factors, "structure.nc"),
    "2108_figS6": (domain_wall, "wall_profiles.nc", "domain_walls.csv", "figS6_published.csv"),
}
