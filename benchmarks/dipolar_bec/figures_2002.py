r"""Figures of `arXiv:2002.11298` from the files in `data/`.

`FIGURES` gives for every figure the function that draws it, its size and its files. The measured values in Figs. 1,
2(a) and 4 are those that the paper shows. It takes them from Schmitt et al., Nature **539**, 259 (2016), and from
Böttcher et al., Phys. Rev. Research **1**, 033088 (2019).
"""

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from gaussianx.plotting import BLUE, GOLD, INK, PLUM, RUST, box_axes

EPS_DD = r"$\varepsilon_{\mathrm{dd}}$"
PLANE = {"xlim": (1.2, 2.4), "ylim": (400, 1400), "xticks": [1.2, 1.5, 1.8, 2.1, 2.4], "yticks": range(400, 1401, 200)}


def boundary(f_c: xr.DataArray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Line above which the coherent fraction exceeds `level`, as arrays of eps_dd and N.

    For every eps_dd it lies in the middle between two neighboring numbers of atoms.
    """
    points = []
    for column in f_c.sortby("eps_dd").transpose("eps_dd", "N"):
        N, above = column["N"].to_numpy(), column.to_numpy() > level
        if above[-1] and not above.all():
            first = np.argmax(above)
            points.append((float(column["eps_dd"]), N[first - 1 : first + 1].mean()))
    return tuple(np.array(points).T)


def measured(curves: pd.DataFrame, figure: str) -> pd.DataFrame:
    return curves[(curves["figure"].astype(str) == figure) & (curves["curve"] == "measured")]


def number_distribution(fig: Figure, data: pd.DataFrame, curves: pd.DataFrame) -> None:
    """Fig. 1: distribution of the number of atoms, and the measured histogram."""
    ax = fig.subplots()
    bars = measured(curves, "1")
    ax.bar(bars["x"], bars["y"], width=40, color=BLUE, edgecolor=INK, lw=0.6)
    ax.plot(data["n"], data["equation_9"], "^", color=RUST, ms=5.5, clip_on=False, zorder=3)
    ax.set(xlim=(300, 1500), ylim=(0, 0.4), xticks=range(300, 1501, 300), yticks=np.arange(5) / 10)
    ax.set(xlabel="Atom number", ylabel="Probability per 50 atoms")
    box_axes(ax)


def draw_map(fig: Figure, ax: Axes, values: xr.DataArray, levels: np.ndarray, ticks: list[float]) -> None:
    """Values in the plane of eps_dd and N."""
    filled = ax.contourf(values["eps_dd"], values["N"], values, levels=levels, cmap="jet", extend="both")
    filled.set_edgecolor("face")
    bar = fig.colorbar(filled, ax=ax, ticks=ticks, pad=0.02, aspect=12, extendrect=True, extendfrac=0)
    bar.ax.tick_params(direction="in")
    ax.set(**PLANE, xlabel=EPS_DD, ylabel="$N$")


def phase_diagram(fig: Figure, data: xr.Dataset, cut: pd.DataFrame, curves: pd.DataFrame) -> None:
    """Fig. 2: coherent fraction, two cuts through it, and the parts of the energy for 1000 atoms."""
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.25, 1))
    ax = top.subplots()
    draw_map(top, ax, data["f_c"], np.linspace(0, 1, 65), np.arange(6) / 5)
    ax.plot(*boundary(data["f_c"], 0.72), "k--")
    ax.plot(*boundary(data["f_c"], 1e-3), "w:", lw=1.5)
    droplets = measured(curves, "2a")
    ax.plot(droplets["x"], droplets["y"], "^", mfc="white", mec=INK, ms=5)
    for x, y, label, color in ((1.255, 490, "EG", INK), (1.58, 790, "SBG", INK), (2.17, 1090, "SBL", "white")):
        ax.text(x, y, label, color=color, ha="center")
    ax.text(0.96, 0.87, "(a)", color="white", ha="right", transform=ax.transAxes)

    left, right = bottom.subplots(1, 2)
    row = data.sel(N=1000)
    (across,) = left.plot(row["eps_dd"], row["f_c"], color=RUST, label="$N = 1000$")
    left.set(xlim=(1.2, 2.4), ylim=(0, 1), xticks=PLANE["xticks"], ylabel="$f_c$")
    left.set_xlabel(EPS_DD, color=RUST)
    atoms = left.twiny()
    (along,) = atoms.plot(cut["N"], cut["f_c"], "--", color=BLUE, label=r"$\varepsilon_{\mathrm{dd}} = 1.92$")
    atoms.set(xlim=(400, 1400), xticks=range(400, 1401, 200))
    atoms.set_xlabel("$N$", color=BLUE)
    left.legend(handles=[across, along], loc="lower right")
    right.plot(row["eps_dd"], row["kinetic"], color=BLUE, label=r"$E_{\mathrm{kin}}$")
    right.plot(row["eps_dd"], -row["two_body"], "--", color=RUST, label="$|E_{2B}|$")
    right.plot(row["eps_dd"], row["three_body"], "-.", color=INK, label="$E_{3B}$")
    right.set(xlim=(1.2, 2.4), ylim=(0, 2), xticks=PLANE["xticks"], yticks=np.arange(5) / 2, xlabel=EPS_DD)
    right.set_ylabel(r"Energy per atom ($10^{-6}\,\hbar^2 / M a_B^2$)")
    right.legend(loc="upper left", bbox_to_anchor=(0, 0.9))
    for axes, name in ((left, "(b)"), (right, "(c)")):
        axes.text(0.04, 0.9, name, transform=axes.transAxes)
    box_axes([ax, left, right])
    left.tick_params(axis="x", top=False, colors=RUST)
    atoms.tick_params(axis="x", direction="in", colors=BLUE)


def clouds(fig: Figure, data: xr.Dataset) -> None:
    """Fig. 3: peak density and radius."""
    axes = fig.subplots(2, 1)
    titles = {
        "log10_n_peak": r"(a) $\log_{10}(n_{\mathrm{peak}} / \mathrm{m}^{-3})$",
        "sigma_rho": r"(b) $\sigma_\rho$ (µm)",
    }
    scales = (21.10, 22.708, [21.5, 22, 22.5]), (0.0815, 0.273, [0.1, 0.15, 0.2, 0.25])
    for ax, (name, title), (low, high, ticks) in zip(axes, titles.items(), scales, strict=True):
        draw_map(fig, ax, data[name], np.linspace(low, high, 65), ticks)
        ax.plot(*boundary(data["f_c"], 0.72), "w--")
        ax.plot(*boundary(data["f_c"], 1e-3), "k:", lw=1.5)
        ax.set_title(title)
    box_axes(axes)


def critical_numbers(fig: Figure, data: pd.DataFrame, curves: pd.DataFrame) -> None:
    """Fig. 4: smallest liquid droplets of 162Dy, with the measured ones."""
    ax = fig.subplots()
    droplets = measured(curves, "4")
    ax.plot(droplets["x"], droplets["y"], "^", color=INK, ms=5, label=r"$^{162}$Dy, $a_{\mathrm{bg}} = 140(7)\,a_B$")
    ax.plot(data["a_s"], data["N_gaussian"], color=RUST, label=r"Gaussian state, $a_{\mathrm{dd}} = 129\,a_B$")
    ax.plot(data["a_s"], data["N_egpe"], "--", color=BLUE, label=r"eGPE, $a_{\mathrm{dd}} = 131\,a_B$")
    ax.set(xlim=(80, 110), ylim=(0, 12000), xticks=[80, 90, 100, 110], yticks=range(0, 12001, 2000))
    ax.set(xlabel=r"$a_s$ (units of $a_B$)", ylabel="$N$")
    ax.legend(loc="upper left")
    box_axes(ax)


def squeezed_modes(fig: Figure, data: xr.Dataset) -> None:
    """Fig. 5: number of squeezed modes that hold at least 0.5% of the squeezed atoms."""
    ax = fig.subplots()
    modes = data["modes"]
    draw_map(fig, ax, modes, np.arange(1, 17), [1, 4, 8, 12, 16])
    ax.contour(modes["eps_dd"], modes["N"], modes, levels=np.arange(2, 17), colors=INK, linewidths=0.4)
    box_axes(ax)


def density_profiles(fig: Figure, data: xr.Dataset) -> None:
    """Fig. 6: densities of the condensate and of the squeezed modes of 700 atoms on both axes."""
    axes = fig.subplots(2, 2)
    looks = dict(zip((2.08, 1.92, 1.67, 1.33), (("-", BLUE), ("--", RUST), ("-.", GOLD), (":", PLUM)), strict=True))
    panels = zip(axes.flat, "abcd", ("n_c_rho", "n_c_z", "n_s_rho", "n_s_z"), (0.2, 2, 0.4, 3), strict=True)
    for ax, name, density, end in panels:
        scale, power = (1e22, 22) if density.startswith("n_c") else (1e21, 21)
        axis = density.rpartition("_")[2]
        for eps_dd, (line, color) in looks.items():
            ax.plot(data[axis], data[density].sel(eps_dd=eps_dd) / scale, line, color=color, label=f"{eps_dd}")
        point = r"(\rho, 0)" if axis == "rho" else "(0, z)"
        ax.set(xlim=(0, end), ylim=(0, 5), xlabel=r"$\rho$ (µm)" if axis == "rho" else "$z$ (µm)")
        ax.set_ylabel(rf"$n_{density[2]}{point}$ ($10^{{{power}}}\,\mathrm{{m}}^{{-3}}$)")
        ax.text(0.95, 0.88, f"({name})", ha="right", transform=ax.transAxes)
    axes[0, 0].legend(loc="center right", bbox_to_anchor=(1, 0.55))
    box_axes(axes)


FIGURES = {
    "fig1": (number_distribution, (4.4, 3.2), ("distribution.csv", "published_curves.csv")),
    "fig2": (phase_diagram, (5.6, 6.0), ("phase_diagram.nc", "atom_number_cut.csv", "published_curves.csv")),
    "fig3": (clouds, (5.2, 6.0), ("phase_diagram.nc",)),
    "fig4": (critical_numbers, (4.4, 3.4), ("critical_numbers.csv", "published_curves.csv")),
    "fig5": (squeezed_modes, (5.2, 3.0), ("phase_diagram.nc",)),
    "fig6": (density_profiles, (5.8, 4.6), ("profiles.nc",)),
}
