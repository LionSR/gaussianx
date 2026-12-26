r"""Figures of `arXiv:2108.03175` with the panels of the paper.

`FIGURES` names the function that draws a figure and the files of `data_2108/` that this function takes. In these,
`spacing` is $n_0^{-1/3} \Lambda$.
"""

from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
import xarray as xr

from gaussianx.plotting import BLUE, GRAY, INK, PLUM, RUST, TEAL

LENGTH = r"$a \Lambda$"
SPACING = r"$n_0^{-1/3} \Lambda$"
BREAKDOWN = {"color": INK, "lw": 2.2}


def binding(data: xr.Dataset, trimers: pd.DataFrame) -> Figure:
    """Fig. 2: lines of equal energy per boson of a cluster, and the weakest attraction that binds it."""
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    N = data["N"].values
    per_boson = data.attrs["M_over_m"] * data["E"].values / N[:, None]
    N_all, levels = np.broadcast_to(N[:, None], per_boson.shape), np.linspace(-0.072, 0.0, 31)
    lines = ax.contour(N_all, data["a"], per_boson, levels, cmap="viridis_r", norm=Normalize(-0.072, 0.0))
    lines.set_linewidth(1.0)
    ax.plot(N, data["a"][:, -1], color=PLUM, lw=2.2)
    threshold = trimers.set_index("boson").loc[133, "a_minus"]
    ax.plot([0.1, 0.35], [threshold, threshold], color=INK, ls="--", lw=1.2)
    ax.text(0.4, threshold, "$a_-$", va="center")
    ax.text(1.5, -3.1, "$a_c$", color=PLUM)
    ax.text(0.3, -1.4, "free particles")
    ax.text(3.0, -5.3, "bound states", bbox={"boxstyle": "square,pad=0.3", "fc": "white", "ec": INK, "lw": 0.8})
    ax.set(xscale="log", xlim=(0.1, 50), ylim=(-7, 0), xlabel=r"$\langle N \rangle$", ylabel=LENGTH)
    fig.colorbar(lines, ax=ax, ticks=(-0.06, -0.03, 0.0), label=r"$E / \langle N \rangle$ ($\Lambda^2 / M$)")
    return fig


def sizes(data: xr.Dataset) -> Figure:
    """Fig. 3: radius of the clusters."""
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    lengths = np.arange(-7.0, -1.0)
    # Interpolated along the scattering length for every number of bosons, as long as the cluster is bound.
    radii = np.array([CubicSpline(a, R, extrapolate=False)(lengths) for a, R in zip(data["a"], data["R"])])
    for a, R, color in zip(lengths, radii.T, plt.cm.cool(np.linspace(0.05, 0.95, len(lengths)))):
        ax.plot(data["N"], R, color=color, label=rf"$a \Lambda = {a:.0f}$")
    ax.set(xscale="log", xlim=(0.1, 50), ylim=(1.33, 2.46), xlabel=r"$\langle N \rangle$", ylabel=r"$R \Lambda$")
    ax.legend(loc="upper right")
    return fig


def kinetic_energies(data: xr.Dataset) -> Figure:
    """Fig. 4: kinetic energies of the bosons and of the impurity over the energy of the attraction."""
    fig, axes = plt.subplots(2, 1, figsize=(5.3, 5.2), sharex=True)
    numbers = 0.5 * 2.0 ** np.arange(7)
    colors = plt.cm.cool(np.linspace(0.05, 0.95, len(numbers)))
    for ax, part, symbol, letter in zip(axes, ("E_kin_bos", "E_kin_imp"), ("bos", "imp"), "ab"):
        for N, color in zip(numbers, colors):
            cluster = data.sel(N=N, method="nearest")
            ratio, label = cluster[part] / abs(cluster["E_int"]), rf"$\langle N \rangle = {N:g}$"
            ax.plot(cluster["a"], ratio, color=color, label=label)
        ax.set_ylabel(rf"$E_{{\mathrm{{kin}}}}^{{(\mathrm{{{symbol}}})}} / |E_{{\mathrm{{int}}}}|$")
        ax.set_title(f"({letter})")
    axes[0].set(xlim=(-8, 0), ylim=(0.088, 0.278))
    axes[1].set(ylim=(0.31, 0.9), xlabel=LENGTH)
    axes[0].legend(loc="upper left", ncols=2)
    return fig


def phase_panel(ax: Axes, data: xr.Dataset, values: np.ndarray, **style) -> QuadMesh:
    """Map of `values` from the free impurity to the breakdown of the polaron."""
    spacing = np.broadcast_to(data["spacing"].values[:, None], data["a"].shape)
    image = ax.pcolormesh(spacing, data["a"], values, shading="gouraud", rasterized=True, **style)
    ax.plot(data["spacing"], data["a"][:, -1], **BREAKDOWN)
    limits = data["spacing"].values[[0, -1]], (data["a_all"].values[-1], 0.0)
    ax.set(xscale="log", xlim=limits[0], ylim=limits[1], xlabel=SPACING)
    return image


def residue_panel(ax: Axes, data: xr.Dataset) -> QuadMesh:
    """Residue of the polaron. Beyond the breakdown it has the color of zero."""
    ax.set_facecolor(plt.cm.viridis_r(0.0))
    return phase_panel(ax, data, data["Z"], cmap="viridis_r", vmin=0.0, vmax=1.0)


def energy_panel(ax: Axes, data: xr.Dataset, largest: float) -> QuadMesh:
    """Energy that the polaron gains against the best coherent state. The region beyond the breakdown is hatched."""
    bottom = data["a_all"].values[-1]
    ax.fill_between(data["spacing"], bottom, 0.0, facecolor="white", hatch="//", edgecolor=GRAY, lw=0.0)
    gain = data["E"].values[:, 1:] / data["E_MF"].values[:, 1:] - 1.0
    gain = np.clip(np.insert(gain, 0, 0.0, axis=1), 0.0, largest)
    return phase_panel(ax, data, gain, cmap="PuBu", norm=PowerNorm(1.0 / 3.0, 0.0, largest))


def residue(weak: xr.Dataset, strong: xr.Dataset) -> Figure:
    """Fig. 6: residue for Li in Cs, with lines of equal residue of the coherent states."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8), sharey=True)
    for ax, data, levels, letter in zip(axes, (weak, strong), ((0.1, 0.8), (0.2, 0.9)), "ab"):
        image = residue_panel(ax, data)
        style = {"colors": (INK, "white"), "linestyles": "--", "linewidths": 1.3}
        lines = ax.contour(data["spacing"], data["a_all"], data["Z_MF"].T, levels, **style)
        ax.clabel(lines, fmt=lambda level: f".{10 * level:.0f}")
        repulsion = rf"$a_B \Lambda = {data.attrs['a_B']:g}$"
        ax.text(0.95, 0.94, repulsion, c="white", ha="right", va="top", transform=ax.transAxes)
        ax.set_title(f"({letter})")
    axes[1].plot(weak["spacing"], weak["a"][:, -1], color=INK, ls=":", lw=1.3)
    axes[0].set_ylabel(LENGTH)
    fig.colorbar(image, ax=axes, ticks=(0.0, 0.5, 1.0), label="$Z$")
    return fig


def cloud(table: pd.DataFrame, data: xr.Dataset) -> Figure:
    """Fig. 7: excitations of the polaron up to its breakdown and of the coherent states, and critical clusters."""
    fig, axes = plt.subplots(2, 1, figsize=(5.5, 6.2), sharex=True)
    for ax, (a_B, half), letter in zip(axes, table.groupby("a_B"), "ab"):
        for (spacing, curve), color in zip(half.groupby("spacing"), ("#38A169", TEAL, BLUE, PLUM, RUST)):
            ax.plot(curve["a"], curve["N_ex_MF"], color=color, ls=":", lw=1.2)
            ax.plot(curve["a"], curve["N_ex"], color=color, ls="--", label=f"${spacing:g}$")
            ax.plot(*curve.dropna().iloc[-1][["a", "N_ex"]], color=color, marker="x", ms=7, mew=1.7)
        ax.plot(data["a"][:, -1], data["N"], color=INK, lw=2.2, label=r"$\infty$")
        ax.set(yscale="log", ylim=(1e-2, 220), ylabel=r"$\langle N_{\mathrm{ex}} \rangle$")
        ax.set_title(rf"({letter}) $a_B \Lambda = {a_B:g}$")
    axes[1].set(xlim=(0, -6), xlabel=LENGTH)
    axes[1].legend(title=f"{SPACING} =", loc="upper right", ncols=3)
    lines = "dashed: Gaussian states\ndotted: coherent states"
    axes[0].text(0.97, 0.06, lines, ha="right", c=GRAY, transform=axes[0].transAxes)
    return fig


def energy_gain(weak: xr.Dataset, strong: xr.Dataset) -> Figure:
    """Fig. 8: energy for Li in Cs relative to that of the coherent states."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8), sharey=True)
    for ax, data, letter in zip(axes, (weak, strong), "ab"):
        image = energy_panel(ax, data, 0.085)
        ax.text(0.95, 0.94, rf"$a_B \Lambda = {data.attrs['a_B']:g}$", ha="right", va="top", transform=ax.transAxes)
        ax.set_title(f"({letter})")
    axes[1].plot(weak["spacing"], weak["a"][:, -1], color=INK, ls=":", lw=1.3)
    axes[0].set_ylabel(LENGTH)
    bar = fig.colorbar(image, ax=axes, label=r"$\Delta E / E_{\mathrm{MF}}$")
    bar.set_ticks([0.0, 0.001, 0.01, 0.05], labels=["0", "0.1%", "1%", "5%"])
    return fig


def lithium_in_sodium(data: xr.Dataset) -> Figure:
    """Fig. 9: residue and energy for Li in Na."""
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.8), sharey=True)
    fig.colorbar(residue_panel(axes[0], data), ax=axes[0], ticks=(0.0, 0.5, 1.0), label="$Z$")
    bar = fig.colorbar(energy_panel(axes[1], data, 0.2), ax=axes[1], label=r"$\Delta E / E_{\mathrm{MF}}$")
    bar.set_ticks([0.0, 0.001, 0.01, 0.1], labels=["0", "0.1%", "1%", "10%"])
    axes[0].set(ylabel=LENGTH, title="(a)")
    axes[1].set_title("(b)")
    return fig


FIGURES = {
    "2_coopbind": (binding, "clusters.nc", "table1_trimers.csv"),
    "3_clustersize": (sizes, "clusters.nc"),
    "4_coopekin": (kinetic_energies, "clusters.nc"),
    "6_lics_z": (residue, "li_cs_weak.nc", "li_cs_strong.nc"),
    "7_colmech": (cloud, "fig7_excitations.csv", "clusters.nc"),
    "8_lics_e": (energy_gain, "li_cs_weak.nc", "li_cs_strong.nc"),
    "9_lina": (lithium_in_sodium, "li_na.nc"),
}
