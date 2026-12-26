r"""Figures of `arXiv:2209.10998v1` with the panels of the paper.

`FIGURES` names the function that draws a figure and the files of `data_2209/` that this function takes. In these,
$x$ stands for $1 / (k_F a_{\mathrm{2D}})$.
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from gaussianx import plotting
from gaussianx.observable.spectra import first_downward_zero
from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST, TEAL

GUIDE = {"color": GRAY, "lw": 0.8, "ls": "--"}
STAR = {"marker": "*", "color": INK, "ms": 8, "ls": "", "zorder": 5}

STRENGTH = r"$1 / (k_F a_{\mathrm{2D}})$"
TIME = "$t E_F$"
FREQUENCY = r"$\omega / E_F$"


def heavy_impurity(data: xr.Dataset) -> Figure:
    """Fig. 1, for M = 5 m. The lower of the two branches is the ground state."""
    fig, axes = plt.subplot_mosaic("ab;ac", figsize=(7.6, 4.8), width_ratios=(1.8, 1.0))
    lower = data["energy"].argmin("branch")
    energy, residue = (data[name].isel(branch=lower) for name in ("energy", "residue"))
    change = 100.0 * (energy - energy.sel(K=0.0))
    for x, color, marker in zip((1.1, 1.2, 1.3, 1.4, 1.5), (BLUE, TEAL, RUST, GOLD, PLUM), "osD^v"):
        axes["a"].plot(data["K"], change.sel(x=x), color=color, marker=marker, ms=4.5, lw=1.0, label=f"${x}$")
    axes["a"].set(xlim=(0, 1.5), ylim=(-2.0, 4.1), xlabel="$K / k_F$", ylabel="$100\\, (E_K - E_0) / E_F$", title="(a)")
    axes["a"].legend(title=STRENGTH, loc="upper left")

    crossing = first_downward_zero(data["x"].values, change.sel(K=1.0).values)
    axes["b"].plot(data["x"], change.sel(K=1.0), color=RUST)
    axes["b"].axhline(0.0, color=INK, lw=0.8)
    axes["b"].plot(crossing, 0.0, **STAR)
    axes["b"].text(crossing + 0.015, 0.35, f"${crossing:.2f}$")
    axes["b"].set(ylim=(-1.8, 4.1), ylabel="$100\\, (E_{k_F} - E_0) / E_F$", title="(b)")
    axes["b"].tick_params(labelbottom=False)
    for K, color, label in ((0.0, BLUE, "$K = 0$"), (1.0, TEAL, "$K = k_F$")):
        axes["c"].plot(data["x"], residue.sel(K=K), color=color, label=label)
    axes["c"].set(ylim=(0, 0.42), xlabel=STRENGTH, ylabel="$Z$", title="(c)")
    axes["c"].legend(loc=(0.45, 0.25))
    for letter in "bc":
        axes[letter].set_xlim(1.1, 1.5)
    return fig


def crossing(table: pd.DataFrame) -> Figure:
    """Fig. 2(a), on the grid of the paper: cutoff 20 k_F and 40 modes below k_F."""
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    scan = table[(table["cutoff"] == 20.0) & (table["modes_per_kF"] == 40)]
    x, polaron, molecule = (scan[name].to_numpy() for name in ("x", "E_polaron", "E_molecule"))
    ax.plot(x, polaron, color=BLUE, label="Polaron")
    ax.plot(x, molecule, color=RUST, label="Molecule")
    x_c = first_downward_zero(x, molecule - polaron)
    ax.plot(x_c, np.interp(x_c, x, polaron), **STAR)
    ax.axvline(x_c, **GUIDE)
    ax.text(x_c + 0.08, -0.55, f"${x_c:.2f}$")
    ax.set(xlim=(0, 4), ylim=(-0.8, 0.6), xlabel=STRENGTH, ylabel=r"$(E - E_{\mathrm{FS}} + E_B) / E_F$")
    ax.legend(loc="upper right")
    return fig


def residues(table: pd.DataFrame) -> Figure:
    """Fig. 3: overlaps of the molecule with the Fermi sea and with the states B and M, and of the polaron."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 4.2))
    polaron = plotting.inset(left, (0.47, 0.16, 0.5, 0.42), xlim=(0, 4), ylim=(0, 1), title="Polaron")
    broad = plotting.inset(right, (0.47, 0.13, 0.5, 0.42), xlim=(1, 4), ylim=(0.7, 0.9), ylabel="$Z_M$")
    panels = ((left, "Z_molecule"), (polaron, "Z_polaron"), (right, "Z_B"), (broad, "Z_M"))
    styles = {(40.0, 20.0): (PLUM, "+"), (20.0, 40.0): (BLUE, "o"), (40.0, 40.0): (RUST, "x")}
    for (cutoff, modes), scan in table.groupby(["cutoff", "modes_per_kF"]):
        if math.isinf(cutoff):
            style = {"color": INK, "label": r"$\Lambda \to \infty,\ \delta \to 0$"}
        else:
            color, marker = styles[cutoff, modes]
            label = rf"$\Lambda = {cutoff:g}\, k_F,\ \delta = k_F / {modes:g}$"
            style = {"color": color, "marker": marker, "mfc": "none", "ms": 5, "ls": "", "label": label}
        for ax, name in panels:
            ax.plot(scan["x"], scan[name], **style)
    left.set(xlim=(0, 4), ylim=(0, 1), xlabel=STRENGTH, ylabel="$Z$", title="(a) Molecule")
    right.set(xlim=(1, 4), ylim=(0, 1), xlabel=STRENGTH, ylabel="$Z_B$", title="(b) Molecule")
    left.legend(loc="upper right")
    return fig


def response(column: list[Axes], letters: str, data: xr.Dataset, name: str) -> None:
    """Overlap, spectrum, and change of the density in units of k_F^2."""
    top, middle, bottom = column
    top.plot(data["t"], abs(data["S"]), color=TEAL, label=f"$|{name}|$")
    top.plot(data["t"], data["S"].real, color=BLUE, lw=1.0, label=rf"$\mathrm{{Re}}\, {name}$")
    top.set(xlim=(0, 25), ylim=(-1, 1), xlabel=TIME, title=f"({letters[0]}) {STRENGTH[:-1]} = {data.attrs['x']:g}$")
    middle.plot(data["omega"], data["A"], color=RUST)
    middle.set(xlim=data["omega"][[0, -1]], ylim=(0, 2.05), xlabel=FREQUENCY, title=f"({letters[1]})")
    middle.text(0.5, 0.88, rf"$\eta = {data.attrs['eta']:g}\, E_F$", ha="center", transform=middle.transAxes)
    t, r = data["t_density"].values, data["r"].values
    image = bottom.imshow(data["change"].T, aspect="auto", extent=(t[0], t[-1], r[-1], r[0]))
    bottom.figure.colorbar(image, ax=bottom, label=r"$\delta \rho$")
    bottom.set(xlabel=TIME, title=f"({letters[2]})")
    for ax in column:
        ax.locator_params(axis="y", nbins=5)


def polaron_quench(weak: xr.Dataset, strong: xr.Dataset) -> Figure:
    """Fig. 5: evolution of the Fermi sea."""
    return quenches(weak, strong, "S")


def molecule_quench(weak: xr.Dataset, strong: xr.Dataset) -> Figure:
    """Fig. 6: evolution of the molecule B. In (d) its overlap oscillates too fast to show all times."""
    fig = quenches(weak, strong, "S_B")
    fig.axes[1].set_xlim(0, 4)
    return fig


def quenches(weak: xr.Dataset, strong: xr.Dataset, name: str) -> Figure:
    fig, axes = plt.subplots(3, 2, figsize=(7.8, 8.6))
    response(axes[:, 0], "abc", weak, name)
    response(axes[:, 1], "def", strong, name)
    for ax, label in zip(axes[:, 0], (f"${name}$", f"$A{name[1:]} E_F$", "$r k_F$")):
        ax.set_ylabel(label)
    axes[0, 0].legend(loc="lower right")
    return fig


def collective_modes(data: xr.Dataset) -> Figure:
    """Fig. 7: density of the collective modes in units of the peak without interaction."""
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    labels = {"free": "$g = 0$", "polaron": "$x = 1$", "molecule": "$x = 4$"}
    peak = data["nu"].sel(state="free").values.max()
    for nu, color, ls in zip(data["nu"], (INK, GOLD, TEAL), ("-", "--", ":")):
        label = rf"{labels[str(nu['state'].values)]}, $\sigma = {float(nu['width']):g}\, E_F$"
        ax.plot(data["omega"], nu / peak, color=color, ls=ls, label=label)
    ax.set(xlim=(0, 40), ylim=(0, 1.12), yticks=[], xlabel=FREQUENCY, ylabel=r"$\nu_\omega$ (arb. u.)")
    ax.legend(loc="upper right")
    return fig


FIGURES = {
    "fig1_heavy": (heavy_impurity, "fig1_heavy.nc"),
    "fig2_crossing": (crossing, "fig2_3_radial.csv"),
    "fig3_residues": (residues, "fig2_3_radial.csv"),
    "fig5_pol_ramsey": (polaron_quench, "fig5_x1.nc", "fig5_x4.nc"),
    "fig6_mol_rf": (molecule_quench, "fig6_x1.nc", "fig6_x4.nc"),
    "fig7_cm_dos": (collective_modes, "fig7_dos.nc"),
}
