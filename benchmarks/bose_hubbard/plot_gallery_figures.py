r"""Draw the figures of `arXiv:1907.04837` from the tables of `ground_and_gap.py` and `dispersion_and_spectra.py`.

    python benchmarks/bose_hubbard/plot_gallery_figures.py

`FIGURES` gives for every figure the function that draws it, its size and its files. Layout and colors are those of the
paper. Figs. 5 to 7 show the published form of the response (see `pair_modes.py`), and `fig5_exact_form.pdf` repeats
Fig. 5 with the exact one. `fig_thermal_extension.pdf` goes beyond the paper.
"""

from functools import partial
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from digitize_1907_04837 import BLACK, BLUE, GOLD, GREEN, MOMENTUM_COLORS, NAVY, OLIVE, ORANGE, PLUM, RED, SCALE, VIOLET
from gaussianx import plotting
from gaussianx.experiment import read_data

HERE = Path(__file__).resolve().parent

CONTINUUM, PAIRS, MANY = (1, 0.9, 0.8), (1, 0.85, 0.85), (0.87, 0.94, 1)  # colors of the areas
DOTS = (0, (1.2, 1.2))
SIDES = {1: 501, 2: 101, 3: 41}
RESPONSE = {
    "cmap": LinearSegmentedColormap.from_list("response", [((x + 18) / 30, c) for x, c in SCALE.items()], N=1500),
    "vmin": -18,
    "vmax": 12,
}


def momentum_axis(ax: Axes, ends: bool = True) -> None:
    """Axis for k from 0 to π in units of π."""
    fractions = [rf"$\frac{{{p}\pi}}{{{q}}}$" for p, q in (("", 4), ("", 2), (3, 4))]
    ax.set(xlim=(0, 1), xticks=np.arange(5) / 4, xticklabels=["0", *fractions, r"$\pi$" if ends else ""])
    ax.set_xlabel("$2\\pi k / N$")


def show_map(ax: Axes, values: xr.DataArray) -> None:
    """Logarithm of a response in the plane of momentum and energy. The first dimension is the upper end of the bins."""
    energy, momentum = (values[name].to_numpy() for name in values.dims)
    step = 1 / (len(momentum) - 0.5)  # of the momentum in units of π
    extent = (-step / 2, 1, energy[0] - (energy[1] - energy[0]), energy[-1])
    ax.imshow(np.log10(values.where(values > 0)), extent=extent, origin="lower", aspect="auto", **RESPONSE)


def ground_state_energies(fig: Figure, lines: pd.DataFrame, symbols: pd.DataFrame) -> None:
    """Fig. 1: energies per site of the variational states and from DMRG."""
    axes = fig.subplots(2, 1, sharex=True)
    for ax, U, low, high in zip(axes, (1, 20), (-85, -11), (10, 1), strict=True):
        inset = ax.inset_axes((0.427, 0.09, 0.05, 0.82)) if U == 1 else None
        curves, points = lines[lines["U"] == U], symbols[symbols["U"] == U]
        for axis, size in ((ax, 5), (inset, 3)):
            if axis is not None:
                axis.plot(curves["mu"], curves["E_coh_per_site"], color=NAVY, lw=1.4)
                axis.plot(curves["mu"], curves["E_bog_per_site"], color=GOLD, lw=1.4)
                axis.plot(points["mu"], points["E_dmrg_per_site"], "o", mfc="white", mec=BLACK, ms=size, mew=1.1)
                axis.plot(points["mu"], points["E_g_per_site"], "x", color=RED, ms=size, mew=1.2)
        ax.set(xlim=(-2.25, 10.25), ylim=(low, high), ylabel="$E/N$")
        ax.text(0.98, 0.8, f"$U = {U}$", ha="right", transform=ax.transAxes)
        ax.text(0.03, 0.1, "super fluid", transform=ax.transAxes)
        if U == 1:
            inset.set(xlim=(4.048, 4.052), ylim=(-20, -18), xticks=[], yticks=[-20, -19, -18], facecolor="white")
            for corner in (0.09, 0.91):
                ax.plot([-2.25 + 12.5 * 0.477, 4.05], [low + (high - low) * corner, -19.6], color=BLACK, lw=0.5)
            plotting.box_axes(inset)
        else:
            ax.axvspan(1.5, 10.25, color="0.85", lw=0, zorder=0)
            ax.text(0.33, 0.1, "Mott insulator", transform=ax.transAxes)
    axes[0].set_yticks([-75, -50, -25, 0])
    axes[1].set(yticks=[-10, -5, 0], xlabel=r"$\mu$")
    plotting.box_axes(axes)
    handles = [
        Line2D([], [], color=NAVY, lw=1.4, label=r"$E_{|\beta_0\rangle}$"),
        Line2D([], [], color=GOLD, lw=1.4, label=r"$E_{\mathrm{Bogoliubov}}$"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=BLACK, ms=5, mew=1.1, label=r"$E_{\mathrm{DMRG}}$"),
        Line2D([], [], ls="", marker="x", color=RED, ms=5, mew=1.2, label=r"$E_{|\psi^g\rangle}$"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=4)


def up_to_pi(table: pd.DataFrame, L: int) -> tuple[pd.Series, pd.DataFrame]:
    """Momenta in units of π and the table, with one more row for the momentum index (L + 1) / 2.

    This momentum is equivalent to that with the index -(L - 1) / 2 and has the energies of the last row.
    """
    table = pd.concat([table, table.iloc[[-1]].assign(kx=L // 2 + 1)], ignore_index=True)
    return 2 * table["kx"] / L, table


def dispersion_relations(fig: Figure, modes: pd.DataFrame, bogoliubov: pd.DataFrame) -> None:
    """Fig. 2: isolated modes and pair continuum in one, two and three dimensions."""
    axes = fig.subplots(3, 2, sharey="row", gridspec_kw={"wspace": 0.02, "hspace": 0.03})
    for (row, column), (dim, U) in zip(np.ndindex(3, 2), product((1, 2, 3), (0.1, 1)), strict=True):
        ax = axes[row, column]
        x, table = up_to_pi(modes.query("dim == @dim and U == @U and form == 'exact'"), SIDES[dim])
        ax.fill_between(x, table["pair_min"], table["pair_max"], color=CONTINUUM, lw=0)
        ax.plot(x, table[["pair_min", "pair_max"]], color=BLACK, lw=0.8)
        ax.plot(x, table["goldstone"].where(x > 0, 0), color=GREEN, lw=1.6)  # no energy at zero momentum
        ax.plot(x, table["doublon"], color=BLUE, lw=1.6)
        x, table = up_to_pi(bogoliubov.query("dim == @dim and U == @U"), SIDES[dim])
        ax.plot(x, table["E_c_k"], color=RED, lw=1.4, ls=DOTS)
        momentum_axis(ax, ends=False)
        ax.set(ylim=(0, (13, 25, 37)[row]), yticks=(range(0, 13, 4), range(0, 21, 5), range(0, 31, 10))[row])
        if row < 2:
            ax.set(xticklabels=[], xlabel="")
    for ax, U in zip(axes[0], ("0.1", "1"), strict=True):
        ax.set_title(f"$U = {U}$", loc="center")
    for row, dim in enumerate(SIDES):
        axes[row, 0].set_ylabel(r"$\omega$")
        axes[row, 1].yaxis.set_label_position("right")
        axes[row, 1].set_ylabel(rf"$\dim = {dim}$")
    plotting.box_axes(axes)
    fig.legend(
        handles=[
            Patch(color=CONTINUUM, label="Excitation continuum (TDVP)"),
            Line2D([], [], color=GREEN, lw=1.6, label="Goldstone mode (TDVP)"),
            Line2D([], [], color=RED, lw=1.4, ls=DOTS, label="Goldstone mode (Bogoliubov)"),
            Line2D([], [], color=BLACK, lw=0.8, label="Continuum boundary (TDVP)"),
            Line2D([], [], color=BLUE, lw=1.6, label="Doublon mode (TDVP)"),
        ],
        loc="outside lower center",
        ncols=2,
    )


def merging(fig: Figure, modes: pd.DataFrame, edges: pd.DataFrame) -> None:
    """Fig. 3: the Goldstone mode merges with the continuum. The bright strips have the width of the middle panel."""
    left, middle, right = axes = fig.subplots(1, 3)
    x, energy = 2 * edges["kx"] / SIDES[1], edges["E_c_k"]
    table = modes.query("U == 0.01 and form == 'exact'").set_index(edges.index)
    left.fill_between(x, table["pair_min"], table["pair_max"], color=CONTINUUM, lw=0)
    left.plot(x, table["pair_min"], color=BLACK, lw=1)
    left.plot(x, table["doublon"], color=BLUE, lw=1.2)
    left.plot(x, table["goldstone"], color=GREEN, lw=1.2)

    lowest = table["pair_min"] - energy
    pairs, many = edges["bog_2p_min"] - energy, edges["bog_np_min"] - energy
    middle.fill_between(x, lowest, 1, color=CONTINUUM, lw=0)
    middle.fill_between(x, pairs, lowest, color=PAIRS, lw=0)
    middle.fill_between(x, many, pairs, color=MANY, lw=0)
    middle.plot(x, pairs, color=BLACK, lw=0.3)
    middle.plot(x, many, color=BLACK, lw=0.3)
    middle.plot(x, table["goldstone"] - energy, color=GREEN, lw=1.2)
    middle.plot(x, lowest, color=BLACK, lw=1)

    bogoliubov_areas(right, edges)
    for ax, line in ((left, energy), (middle, 0 * energy), (right, energy)):
        ax.plot(x, line, color=RED, lw=1.2, ls=DOTS)
        ax.fill_between(x, line + 0.9, 12, color="black", alpha=0.1, lw=0)
        ax.fill_between(x, line - 0.9, -1, color="black", alpha=0.1, lw=0)
        momentum_axis(ax)
    arrow = {"arrowstyle": "-|>", "lw": 0.6, "color": "black", "shrinkB": 0}
    for ax, tip, text in ((left, 3.5, 5.8), (middle, -0.07, 0.3), (right, 3.5, 5.8)):
        ax.annotate("Merge", (0.5, tip), (0.405, text), arrowprops=arrow, ha="center", fontsize=8)
    middle.set(ylim=(-1, 1), yticks=[-1, 0, 1], ylabel=r"$\omega - \mathcal{E}_k$")
    for ax, text in ((left, r"$\dim = 1, \mu = 0, U = 0.01$"), (right, r"$\dim = 1, \mu = 0$")):
        ax.set(ylim=(0, 12), yticks=range(0, 13, 2), ylabel=r"$\omega$")
        ax.text(0.98, 1.1, text, ha="right", fontsize=8)
    titles = ("Gaussian TDVP spectrum", "Combined figure (zoomed onto light strip)", "Bogoliubov spectrum")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="center", fontsize=9)
    plotting.box_axes(axes)
    fig.legend(
        handles=[
            Patch(color=CONTINUUM, label="Continuum spectrum (TDVP)"),
            Patch(color=PAIRS, label="2-particle spectrum (Bogoliubov)"),
            Line2D([], [], color=BLACK, lw=1, label="Continuum boundary (TDVP)"),
            Patch(color=MANY, label="n-particle spectrum (Bogoliubov)"),
            Line2D([], [], color=GREEN, lw=1.2, label="Goldstone mode (TDVP)"),
            Line2D([], [], color=RED, lw=1.2, ls=DOTS, label="Goldstone mode (Bogoliubov)"),
            Line2D([], [], color=BLUE, lw=1.2, label="Doublon mode (TDVP)"),
        ],
        loc="outside lower center",
        ncols=4,
    )


def bogoliubov_areas(ax: Axes, edges: pd.DataFrame) -> None:
    """Energies of two and of more quasiparticles in the Bogoliubov theory."""
    x = 2 * edges["kx"] / SIDES[1]
    ax.fill_between(x, edges["bog_2p_min"], edges["bog_2p_max"], color=PAIRS, lw=0)
    ax.fill_between(x, edges["bog_np_min"], edges["bog_2p_min"], color=MANY, lw=0)
    ax.fill_between(x, edges["bog_2p_max"], 12, color=MANY, lw=0)
    ax.plot(x, edges[["bog_np_min", "bog_2p_min", "bog_2p_max"]], color=BLACK, lw=0.4)


def gaps(fig: Figure, table: pd.DataFrame, limits: pd.DataFrame) -> None:
    """Fig. 4: gap at zero momentum. The thin lines are the gap with the correct norm of the pair of equal momenta."""
    axes = fig.subplots(2, 1, sharex=True, gridspec_kw={"hspace": 0.03})
    for ax, (dim, group) in zip(axes, table.groupby("dim"), strict=True):
        for (L, line), color in zip(group.groupby("L"), (NAVY, GOLD, OLIVE, ORANGE), strict=True):
            label = f"$N = {L}$" if dim == 1 else rf"$N = {L} \times {L}$"
            ax.plot(line["inv_U"], line["equal_norms_over_U"], color=color, lw=1.4, label=label)
            ax.plot(line["inv_U"], line["omega1_over_U"], color=color, lw=0.5)
        limit = limits[(limits["dim"] == dim) & (limits["L"] == L)]["asymptote"].iloc[0]
        ax.plot([700, 5000], [limit, limit], "--", color=BLACK, lw=0.8, label="asymptote")
        ax.set(xscale="log", xlim=(1.2, 5000), ylim=(0, 1.9), yticks=np.arange(4) / 2)
        ax.set_ylabel(r"$E_{\mathrm{Higgs}} / U$")
        ax.text(0.05, 0.12, "$n = 1$", transform=ax.transAxes)
        ax.text(1.02, 0.5, rf"$\dim = {dim}$", rotation=90, va="center", transform=ax.transAxes)
        ax.legend(loc="upper right", ncols=2)
    ticks = [5, 10, 50, 100, 500, 1000, 5000]
    axes[1].set(xticks=ticks, xticklabels=ticks, xlabel="$1/U$")
    plotting.box_axes(axes)


def spectral_functions(fig: Figure, data: xr.Dataset, *, form: str) -> None:
    """Fig. 5: responses to a density variation and to a lattice modulation."""
    momenta = {1: (12, 95, 215), 2: (2, 19, 43), 3: (1, 7, 17)}
    titles = {"density": "(a) Density variation", "lattice": "(b) Lattice modulations"}
    halves = fig.subfigures(1, 2, width_ratios=(1, 1.13))
    for half, (probe, title) in zip(halves, titles.items(), strict=True):
        axes = half.subplots(3, 3, sharey="row", sharex="col", gridspec_kw={"wspace": 0.03, "hspace": 0.03})
        half.suptitle(title)
        for (dim, marks), (sections, *panels) in zip(momenta.items(), axes, strict=True):
            values = data[f"Z_{dim}d"].sel(form=form, probe=probe)
            for ax, U in zip(panels, (0.1, 1.0), strict=True):
                show_map(ax, values.sel(U=U))
                momentum_axis(ax, ends=False)
            for K, color in zip(marks, MOMENTUM_COLORS, strict=True):
                section = values.sel({"U": 0.1, f"K_{dim}d": K})
                sections.plot(section.where(section > 0, 1e-15), section[f"omega_{dim}d"], color=color, lw=1.3)
                panels[0].axvline(2 * K / SIDES[dim], color=color, lw=1.2)
            top, step = {1: (13, 4), 2: (25, 5), 3: (37, 10)}[dim]
            sections.set(xscale="log", xlim=(1e-13, 1e9), xticks=[1e-12, 1e-6, 1, 1e6], ylim=(0, top))
            sections.set(yticks=range(0, top, step), ylabel=r"$\omega$")
            panels[1].yaxis.set_label_position("right")
            panels[1].set_ylabel(rf"$\dim = {dim}$")
        for ax, U in zip(axes[0], (0.1, 0.1, 1), strict=True):
            ax.set_title(f"$U = {U}$", loc="center")
        for ax in axes[:2].flat:
            ax.set_xlabel("")
        axes[2, 0].set_xlabel(r"$Z_k(\omega)$")
        plotting.box_axes(axes)
    bar = halves[1].colorbar(axes[0, 1].images[0], ax=axes, aspect=32, pad=0.03, ticks=range(-18, 13, 6))
    bar.ax.set_yticklabels([rf"$10^{{{x}}}$" if x else "1" for x in range(-18, 13, 6)])


def zero_momentum(fig: Figure, table: pd.DataFrame) -> None:
    """Fig. 6: responses at zero momentum."""
    axes = fig.subplots(1, 3, sharey=True)
    for ax, (dim, rows), powers in zip(axes, table.groupby("dim"), ((5, -2), (7, -3), (9, -4)), strict=True):
        for probe, power, color in zip(("density", "lattice"), powers, (NAVY, GOLD), strict=True):
            label = rf"$10^{{{power:+d}}} \times \hat{{V}}_{{\mathrm{{{probe}}}}}$"
            ax.plot(rows["omega"], 10.0**power * rows[f"{probe}_published"], color=color, lw=1.3, label=label)
        top, step = {1: (12, 4), 2: (25, 5), 3: (35, 5)}[dim]
        ax.set(xlim=(0, top), ylim=(0, 1), xticks=range(0, top + 1, step), xlabel=r"$\omega$")
        ax.set_title(rf"$U = 0.1, \mu = 0, \dim = {dim}$", loc="center")
        ax.legend(loc="upper left")
    axes[0].set_ylabel(r"$Z_0(\omega)$")
    plotting.box_axes(axes)


def merged_modes(fig: Figure, table: pd.DataFrame, modes: pd.DataFrame, data: xr.Dataset) -> None:
    """Fig. 7: weights of the modes in the response to a lattice modulation where the Goldstone mode merges."""
    ax = fig.subplots()
    inset = ax.inset_axes((0.545, 0.54, 0.4, 0.4))
    show_map(inset, data["weight_fig7"])
    isolated = modes.query("U == 0.01 and form == 'published'").set_index("kx")["goldstone"]
    for K, color in zip((1, 29, 59, 89), (NAVY, OLIVE, ORANGE, PLUM), strict=True):
        omega, weight = table.query("form == 'published' and K == @K")[["omega", "lattice"]].to_numpy().T
        first = int(np.isfinite(isolated[K]))
        ax.vlines([*omega[:first], omega[-1]], 1e-5, [*weight[:first], weight[-1]], color=color, lw=2)
        ax.plot([omega[first], *omega[first:-1]], [1e-5, *weight[first:-1]], color=color, lw=1.3)
        inset.axvline(2 * K / SIDES[1], color=color, lw=1.6)
    ax.set(yscale="log", xlim=(0, 12), ylim=(1e-5, 1e7), yticks=[1e-3, 1, 1e3, 1e6], xticks=range(0, 13, 2))
    ax.set(xlabel=r"$\omega$", ylabel=r"$Z_k(\omega)$")
    ax.set_title(r"$\dim = 1, \mu = 0, U = 0.01$", loc="center")
    small_map_axes(inset, range(0, 13, 4), 12)
    plotting.box_axes([ax, inset])


def small_map_axes(inset: Axes, ticks, top: float) -> None:
    momentum_axis(inset)
    inset.set(xticks=[0, 0.5, 1], xticklabels=["0", r"$\frac{\pi}{2}$", r"$\pi$"], ylim=(0, top), yticks=ticks)
    inset.set_ylabel(r"$\omega$")


def overlaps(fig: Figure, table: pd.DataFrame, data: xr.Dataset) -> None:
    """Fig. 8: overlap of a quasiparticle with its initial state, and the spectrum of the quasiparticle."""
    ax = fig.subplots()
    inset = ax.inset_axes((0.55, 0.34, 0.4, 0.4))
    show_map(inset, data["Z_fig8"])
    for K, color in zip((79, 119, 139, 199), (NAVY, OLIVE, ORANGE, PLUM), strict=True):
        ax.plot(table["t"], table[f"K{K}"], color=color, lw=1.6)
        inset.axvline(2 * K / 801, color=color, lw=1.6)
    ax.set(xlim=(0, 500), ylim=(0, 1.1), yticks=np.arange(6) / 5, xlabel="$t$", ylabel="$W_k(t)$")
    ax.set_title(r"$\dim = 1, \mu = 0, U = 0.02$", loc="center")
    small_map_axes(inset, (0, 5, 10), 12)
    inset.text(0.96, 0.07, "$U = 0.01$", ha="right", fontsize=7, transform=inset.transAxes)
    plotting.box_axes([ax, inset])


def bogoliubov_edges(fig: Figure, edges: pd.DataFrame) -> None:
    """Fig. 9: spectrum of the Bogoliubov theory."""
    ax = fig.subplots()
    bogoliubov_areas(ax, edges)
    ax.plot(2 * edges["kx"] / SIDES[1], edges["E_c_k"], color=RED, lw=1.8, ls=DOTS)
    momentum_axis(ax)
    ax.set(ylim=(0, 12), yticks=range(0, 13, 4), ylabel=r"$\mathcal{E}_k$")
    ax.set_title(r"$\dim = 1, \mu = -0.5$", loc="center")
    plotting.box_axes(ax)
    fig.legend(
        handles=[
            Patch(color=PAIRS, label="Two-particle spectrum"),
            Line2D([], [], color=RED, lw=1.8, ls=DOTS, label="Goldstone mode"),
            Patch(color=MANY, label="n-particle spectrum"),
        ],
        loc="outside lower center",
        ncols=2,
    )


def iterated_bogoliubov(fig: Figure, modes: pd.DataFrame, iterated: pd.DataFrame) -> None:
    """Fig. 11: modes of the linearized flow, and independent quasiparticles of the Gaussian ground state."""
    ax = fig.subplots()
    table = modes.query("dim == 1 and U == 1 and form == 'exact'")
    x = 2 * table["kx"] / SIDES[1]
    ax.fill_between(x, table["pair_min"], table["pair_max"], color=CONTINUUM, lw=0)
    ax.plot(x, table[["pair_min", "pair_max"]], color=BLACK, lw=1.3)
    ax.plot(x, table["goldstone"], color=GREEN, lw=1.8)
    ax.plot(x, table["doublon"], color=BLUE, lw=1.8)
    x = 2 * iterated["kx"] / SIDES[1]
    ax.fill_between(x, iterated["ibog_2p_min"], iterated["ibog_2p_max"], fc="none", ec=VIOLET, hatch="//", lw=0)
    ax.plot(x, iterated[["ibog_2p_min", "ibog_2p_max"]], color=VIOLET, lw=0.7)
    ax.plot(x, iterated["E_g_1p"], color=VIOLET, lw=1.8)
    momentum_axis(ax)
    ax.set(ylim=(0, 13), yticks=range(0, 13, 4), ylabel=r"$\omega$")
    ax.set_title(r"$\dim = 1, \mu = 0, U = 1$", loc="center")
    plotting.box_axes(ax)
    fig.legend(
        handles=[
            Line2D([], [], color=VIOLET, lw=1.8, label="1-particle spectrum (iBogoliubov)"),
            Patch(color=CONTINUUM, label="Excitation continuum (TDVP)"),
            Line2D([], [], color=GREEN, lw=1.8, label="Goldstone mode (TDVP)"),
            Patch(fc="none", ec=VIOLET, hatch="//", label="2-particle spectrum (iBogoliubov)"),
            Line2D([], [], color=BLACK, lw=1.3, label="Continuum boundary (TDVP)"),
            Line2D([], [], color=BLUE, lw=1.8, label="Doublon mode (TDVP)"),
        ],
        loc="outside lower center",
        ncols=2,
    )


def thermal_states(fig: Figure, branches: pd.DataFrame, spectra: pd.DataFrame) -> None:
    """Free energies of the superfluid and of the normal solution, and density responses at finite temperature."""
    left, *panels = fig.subplots(1, 3)
    T, difference = branches["T"], branches["F_sf_per_site"] - branches["F_normal_per_site"]
    after = np.flatnonzero(difference > 0)[0]
    crossing = np.interp(0, difference[after - 1 : after + 1], T[after - 1 : after + 1])
    stable = branches["eq_phase"] == "superfluid"
    left.axvspan(crossing, T[difference.notna()].max(), color=CONTINUUM, lw=0, label="SF branch above crossing")
    superfluid = branches["F_sf_per_site"]
    left.plot(T, superfluid, "--", color=plotting.BLUE, label=r"$F_{\mathrm{SF}}/N$ (higher $F$)")
    left.plot(T[stable], superfluid[stable], color=plotting.BLUE, label=r"$F_{\mathrm{SF}}/N$ (lower $F$)")
    left.plot(T, branches["F_normal_per_site"], color=plotting.RUST, label=r"$F_{\mathrm{normal}}/N$")
    left.axvline(crossing, color=plotting.INK, ls=":", lw=0.9)
    left.text(crossing - 0.06, -4.45, rf"$T_c \approx {crossing:.2f}$", ha="right")
    left.set(xlim=(0, 3.5), ylim=(-4.65, -0.95), xlabel="Temperature $T$", ylabel="Free energy per site $F / N$")
    left.set_title("(a) Free-energy crossing (1D $N = 101, U = 1$)", fontsize=8.8)
    left.legend(loc="lower left", fontsize=6.8)
    inset = left.inset_axes((0.61, 0.65, 0.36, 0.315))
    inset.plot(T, branches["n0_sf"], "--", color=plotting.BLUE, lw=1)
    inset.plot(T, branches["eq_n0"], color=plotting.BLUE, lw=1.25)
    inset.set(xlim=(0, 3.2), ylim=(-0.1, 2.35), xticks=range(4), yticks=range(3), xlabel="$T$", ylabel="$n_0$")
    plotting.box_axes(inset)
    titles = (r"(b) 1D $N = 201, k = 30\ (0.30 \pi)$", r"(c) 2D $51^2, \mathbf{k} = (8, 0)\ (0.31 \pi)$")
    colors = (plotting.INK, plotting.BLUE, plotting.GOLD, plotting.RUST)
    for ax, (_, sector), title, end in zip(panels, spectra.groupby("dim"), titles, (12.2, 14.5), strict=True):
        edges = sector[sector["T"] == 1.5].iloc[0]
        ax.axvspan(0, edges["landau_max"], color=MANY, lw=0)
        ax.axvspan(edges["pair_min"], end, color=CONTINUUM, lw=0)
        for (temperature, line), color in zip(sector.groupby("T"), colors, strict=True):
            phase = "SF" if line["phase"].iloc[0] == "superfluid" else "normal"
            style = "-" if temperature else "--"
            ax.plot(line["omega"], line["Z_density"], style, color=color, label=f"$T = {temperature:g}$ ({phase})")
        ax.text(0.12, 2.8, "Landau\n$T = 1.5$", fontsize=6.4, color=plotting.BLUE)
        ax.text((edges["pair_min"] + end) / 2, 4e-4, "Pair creation\n$T = 1.5$", ha="center", fontsize=6.6)
        ax.set(yscale="log", xlim=(0, end), ylim=(2e-4, 30), xlabel=r"$\omega$")
        ax.set_title(title, fontsize=8.8)
        ax.legend(loc="upper right", fontsize=6.8)
    panels[0].set_ylabel(r"$Z_k^{\mathrm{density}}(\omega)$")


FIGURES = {
    "fig1_ground_energy": (ground_state_energies, (4.4, 3.3), ("fig1_ground.csv", "fig1_symbols.csv")),
    "fig2_dispersion": (dispersion_relations, (5.0, 6.4), ("fig2_3_modes.csv", "fig2_dispersion.csv")),
    "fig3_continuum_zoom": (merging, (10.0, 3.6), ("fig2_3_modes.csv", "fig3_bogoliubov.csv")),
    "fig4_higgs_gap": (gaps, (4.8, 3.9), ("fig4_equal_norms.csv", "fig4_higgs.csv")),
    "fig5_spectral_functions": (partial(spectral_functions, form="published"), (10.4, 5.4), ("fig5_maps.nc",)),
    "fig5_exact_form": (partial(spectral_functions, form="exact"), (10.4, 5.4), ("fig5_maps.nc",)),
    "fig6_density_vs_modulation": (zero_momentum, (9.6, 2.4), ("fig6_zero_momentum.csv",)),
    "fig7_continuum_merge": (merged_modes, (5.6, 3.9), ("fig7_modes.csv", "fig2_3_modes.csv", "fig7_8_insets.nc")),
    "fig8_beliaev_time": (overlaps, (5.6, 3.9), ("fig8_overlaps.csv", "fig7_8_insets.nc")),
    "fig9_bogoliubov": (bogoliubov_edges, (5.4, 4.2), ("fig9_bogoliubov.csv",)),
    "fig11_iterated_bogoliubov": (
        iterated_bogoliubov,
        (5.4, 5.0),
        ("fig2_3_modes.csv", "fig11_iterated_bogoliubov.csv"),
    ),
    "fig_thermal_extension": (thermal_states, (10.4, 3.65), ("fig_thermal_branches.csv", "fig_thermal_landau.csv")),
}


def main() -> None:
    for name, (draw, size, files) in FIGURES.items():
        with plotting.style():
            fig = plt.figure(figsize=size)
            draw(fig, *(read_data(HERE / file) for file in files))
            plotting.savefig(fig, HERE / f"{name}.pdf", close=True)


if __name__ == "__main__":
    main()
