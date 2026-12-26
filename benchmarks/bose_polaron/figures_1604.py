r"""Figures of `arXiv:1604.06469` with the panels of the paper, and its published curves as dotted lines.

`FIGURES` names the function that draws a figure and the files that this function takes. In these, `inv_a` is
$1 / (a_{\mathrm{IB}} n^{1/3})$ for the scattering length between the impurity and a boson. Energies are in units of
$\hbar^2 n^{2/3} / m$, and `lines_bec` and `lines_ideal` hold the energies of the polaron, of a phonon bound to it, and
of the dimer, for condensates with and without repulsion.
"""

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ABSORPTION = LinearSegmentedColormap.from_list(
    "absorption", ["#ffffff", "#fff3cc", "#fbd063", "#ef8a2e", "#b52b1e", "#4b134f", "#14082b"]
)
GREEN, RED, GOLD, BROWN = "#1b8a2f", "#d32f2f", "#d4a017", "#7a3e00"
PUBLISHED = {"color": "black", "ls": ":", "lw": 0.9}
INVERSE_LENGTH = r"1/(a_{\mathrm{IB}}\,n^{1/3})"
FREQUENCY = r"$\omega\,n^{-2/3}$"


def spectral_map(ax: Axes, data: xr.Dataset, A: xr.DataArray, lines: xr.DataArray, phonons: int = 0) -> None:
    """Spectra as a color map, with the energies of the polaron, of the dimer, and of up to `phonons` bound phonons."""
    inv_a, (polaron, phonon, dimer) = data["inv_a"].values, lines.values
    norm = PowerNorm(0.65, vmin=0.0, vmax=0.6)
    ax.pcolormesh(inv_a, data["omega_map"], A.T, cmap=ABSORPTION, norm=norm, shading="gouraud", rasterized=True)
    attractive, repulsive = polaron < 0.0, polaron > 0.0
    for side, label in ((attractive, r"$E_{\mathrm{pol}}$, Eq. (4)"), (repulsive, None)):
        ax.plot(inv_a[side], polaron[side], c=GREEN, lw=1.4, label=label)
    ax.plot(inv_a, dimer, c="#7a7a7a", ls="-.", lw=1.0, label="Dimer at the cutoff")
    for count in range(1, phonons + 1):
        label = "Bound states, Eq. (7)" if count == 1 else None
        ax.plot(inv_a[repulsive], (polaron + count * phonon)[repulsive], c=RED, ls="--", lw=1.0, label=label)
    ax.set(xlim=(-4.0, 6.0), ylim=(-20.0, 20.0), xlabel=f"${INVERSE_LENGTH}$")


def name_panels(axes: np.ndarray, inv_a: tuple[float, ...]) -> None:
    for ax, panel, x in zip(axes, "abcd", inv_a):
        ax.text(0.02, 0.92, f"({panel})", va="top", transform=ax.transAxes)
        box = {"boxstyle": "round,pad=0.25", "fc": "white", "lw": 0.6}
        ax.text(0.98, 0.9, f"${INVERSE_LENGTH} = {x:g}$", ha="right", va="top", transform=ax.transAxes, bbox=box)


def spectrum(data: xr.Dataset, published: xr.Dataset) -> Figure:
    """Fig. 1: absorption spectra over the inverse scattering length."""
    fig, ax = plt.subplots(figsize=(6.3, 4.3), layout="constrained")
    spectral_map(ax, data, data["map_bec"], data["lines_bec"], phonons=3)
    names = [name for name in published if name.startswith("fig1_")]
    for name in names:
        ax.plot(*published[name].values.T, **PUBLISHED, label="Published lines" if name == names[0] else None)
    ax.set_ylabel(FREQUENCY)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.85)
    return fig


def cuts(data: xr.Dataset, published: xr.Dataset) -> Figure:
    """Fig. 2: absorption spectra for four scattering lengths."""
    fig, axes = plt.subplots(4, 1, figsize=(6.2, 6.8), sharex=True, layout="constrained")
    for ax, panel, A, top in zip(axes, "abcd", data["cuts"][0], (0.8, 0.1, 0.2, 0.8)):
        ax.fill_between(data["omega_cut"], 0.0, A, color="#f8ec9c")
        ax.plot(data["omega_cut"], A, c=BROWN, lw=1.2, label="Coherent state")
        ax.plot(*published[f"fig2{panel}"].values.T, **PUBLISHED, label="Published")
        ax.set(xlim=(-30.0, 20.0), ylim=(0.0, top), ylabel=r"$A(\omega)$")
    name_panels(axes, (-2.0, 0.0, 2.5, 4.5))
    axes[0].legend(loc="center left")
    axes[-1].set_xlabel(FREQUENCY)
    return fig


def phonon_number(data: xr.Dataset, published: xr.Dataset) -> Figure:
    """Fig. 3: number of phonons after the quench."""
    fig, axes = plt.subplots(3, 1, figsize=(6.2, 5.4), sharex=True, layout="constrained")
    for p, (ax, panel, top) in enumerate(zip(axes, "abc", (2.0, 5.0, 3.4))):
        ax.plot(data["times"], data["coherent"][0, p], c=GOLD, lw=1.7, label="Coherent state, Eq. (3)")
        ax.plot(data["times"], data["single"][0, p], c=RED, ls="--", lw=1.4, label="One phonon at most, Eq. (8)")
        for method, label in (("coherent", "Published"), ("single", None)):
            ax.plot(*published[f"fig3{panel}_{method}"].values.T, **PUBLISHED, label=label)
        ax.set(xlim=(0.0, 5.0), ylim=(0.0, top))
    name_panels(axes, (-2.0, -1.0, 4.0))
    axes[1].legend(loc="center right", fontsize=8)
    axes[1].set_ylabel("Phonon number")
    axes[-1].set_xlabel(r"$t\,n^{2/3}$")
    return fig


def methods(data: xr.Dataset, tmatrix: xr.Dataset) -> Figure:
    """Fig. 4: three methods for bosons that do not repel each other."""
    maps = {
        "single particle excitation": data["map_ideal_single"],
        "self-consistent T-matrix": tmatrix["sct"],
        "coherent state approach": data["map_ideal"],
    }
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.7), sharey=True, layout="constrained")
    for ax, panel, (method, A) in zip(axes, "abc", maps.items()):
        spectral_map(ax, data, A, data["lines_ideal"], phonons=3 if panel == "c" else 0)
        ax.text(0.03, 0.96, f"({panel})", va="top", transform=ax.transAxes)
        ax.text(0.97, 0.96, method, ha="right", va="top", transform=ax.transAxes)
    axes[0].set_ylabel(FREQUENCY)
    return fig


FIGURES = {
    "fig1_spectrum_map": (spectrum, "data_1604_06469.nc", "published_1604_06469.nc"),
    "fig2_spectral_cuts": (cuts, "data_1604_06469.nc", "published_1604_06469.nc"),
    "fig3_phonon_number": (phonon_number, "data_1604_06469.nc", "published_1604_06469.nc"),
    "fig4_method_comparison": (methods, "data_1604_06469.nc", "data_1604_06469_tmatrix.nc"),
}
