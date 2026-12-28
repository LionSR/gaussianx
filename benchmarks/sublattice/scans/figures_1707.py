r"""Figs. 12 and 13 of `arXiv:1707.05902v1` with their panels.

`FIGURES` names the functions that draw them and the data files that they take. The gray lines in Fig. 12, which the
paper does not have, belong to a scan with a small spacing.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure

from gaussianx.plotting import BLUE, GRAY, INK, RUST, box_axes

# The coupling in every panel of Fig. 12, the limits and ticks of its axes, and the spacing of the published points.
PANELS = {
    "12a": (4.0, (-5.5, -1.0), [-5, -4, -3, -2, -1], [0, 0.5, 1], 0.1),
    "12b": (5.0, (-6.3, -3.7), [-6, -5, -4], [0, 1, 2], 0.1),
    "12c": (6.0, (-8.0, -6.5), [-8, -7.5, -7, -6.5], [0, 1, 2, 3], 0.05),
    "12d": (7.0, (-10.4, -9.2), [-10.4, -9.8, -9.2], [0, 1, 2, 3], 0.05),
}

# The variable of the data file in every map of Fig. 13.
MAPS = {"13a": "Delta_k", "13b": "displacement", "13c": "X_SC", "13d": "X_CDW"}

# The contour lines in Fig. 13 that the plotting program of the paper chooses for our data: multiples of a round step
# above the smallest value. The displacements take only two values with the mean -1, so the line at this level runs
# through the center of every square of four sites. The small shift connects the areas there as in the paper.
LEVELS = {
    "13a": np.arange(3739, 3749) / 2000,
    "13b": np.arange(-9, 0) / 5 - 1e-9,
    "13c": np.arange(201, 211) / 200,
    "13d": np.arange(201, 207) / 200,
}


def samples(mu: pd.Series, g: float, step: float) -> pd.Series:
    """Marks the points at multiples of `step` from the symmetric chemical potential."""
    n = (mu + g**2 / 5) / step
    return (n - n.round()).abs() < 1e-6


def lower_phase(scan: pd.DataFrame) -> pd.DataFrame:
    """Gap, filling and staggered density of the phase with the lower grand potential."""
    charge = scan["omega_CDW"] < scan["omega_SC"]
    return scan[["g", "mu"]].assign(
        Delta=scan["Delta"].mask(charge, 0),
        n_sigma=scan["filling_SC"].mask(charge, scan["filling_CDW"]),
        rho_s=scan["rho_s"].where(charge, 0),
    )


def curves(scan: pd.DataFrame) -> Figure:
    """Fig. 12: gap, filling and staggered density against the chemical potential for four couplings."""
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 4.6))
    looks = {
        "Delta": (r"$\Delta_m$", {"color": BLUE}),
        "n_sigma": (r"$n_\sigma$", {"color": RUST, "ls": "-."}),
        "rho_s": (r"$\rho_s$", {"color": INK, "ls": "--"}),
    }
    for ax, (panel, (g, limits, places, values, step)) in zip(axes.flat, PANELS.items(), strict=True):
        fine = lower_phase(scan[scan["g"] == g])
        coarse = fine[samples(fine["mu"], g, step)]
        for name, (label, look) in looks.items():
            ax.plot(fine["mu"], fine[name], color=GRAY, lw=0.6)
            ax.plot(coarse["mu"], coarse[name], label=label, lw=1.1, **look)
        ax.set(xlabel=r"$\mu$", xlim=limits, xticks=places, ylim=(0, values[-1]), yticks=values)
        ax.legend(loc="upper left", frameon=True, fancybox=False, fontsize=8)
        ax.set_title(f"({panel[-1]})", fontsize=10)
    box_axes(axes)
    return fig


def maps(data: xr.Dataset) -> Figure:
    """Fig. 13: (a) pair field, (b) displacements, (c, d) covariances of the phonons in the two phases."""
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 4.9))
    panels = {
        "13a": (["$k_x$", "$k_y$"], [1.870, 1.871, 1.872, 1.873]),
        "13b": (["lattice sites"] * 2, [-1.5, -1, -0.5]),
        "13c": (["$q_x$", "$q_y$"], [1, 1.02, 1.04]),
        "13d": (["$q_x$", "$q_y$"], [1, 1.01, 1.02]),
    }
    colors = plt.get_cmap("viridis")
    for ax, (panel, (labels, ticks)) in zip(axes.flat, panels.items(), strict=True):
        values = data[MAPS[panel]]
        x, y = (values[dim] for dim in values.dims)
        low, high = values.min().item(), values.max().item()
        scale = plt.Normalize(low, LEVELS[panel][-1])
        areas = colors(scale(np.append(low, LEVELS[panel])))
        ax.contourf(x, y, values.T, levels=[low, *LEVELS[panel], high], colors=areas)
        bar = fig.colorbar(ScalarMappable(scale, colors), ax=ax, ticks=ticks, fraction=0.07, pad=0.03)
        bar.ax.tick_params(labelsize=7, length=2)
        places = [2, 4, 6, 8, 10] if panel == "13b" else [-2, -1, 0, 1, 2, 3]
        ax.set(xlabel=labels[0], ylabel=labels[1], xticks=places, yticks=places, aspect="equal")
        ax.set_title(f"({panel[-1]})", fontsize=10)
    box_axes(axes)
    return fig


FIGURES = {"fig12": (curves, "scan.csv"), "fig13": (maps, "maps.nc")}
