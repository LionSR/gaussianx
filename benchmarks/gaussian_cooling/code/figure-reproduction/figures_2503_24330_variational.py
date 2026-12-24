#!/usr/bin/env python3
r"""Compare the optimized protocols with the published curves of arXiv:2503.24330v2 and draw both (Figs. 2, 13-23).

Reads `data/2503_24330/{variational.csv,environment.nc,published.csv}`. Writes `comparison_variational.csv` and
`summary_variational.csv` beside them, and the figures into `figures/`. Run from the repository root::

    python benchmarks/gaussian_cooling/code/figure-reproduction/figures_2503_24330_variational.py
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import gaussianx as ng
from gaussianx.experiment import write_rows

import paper_figures
from paper_figures import (BLUE, GRAY, GREEN, ORANGE, PAPER, PURPLE, RED, SKY, VIOLET, YELLOW, Comparison, curves, dots, page, rgb)

DATA = paper_figures.COOLING_DATA
save = partial(paper_figures.save, record="molpeceres_2025_cooling")
K = np.arange(101)

SCALE = 700 / 229  # pixels of `page` per point of the published panels, which are 229 points wide
THETA = r"$\theta/\pi$"
NEIGHBORS = {"0": (ORANGE, "o"), "0.5": (BLUE, "s"), "1": (GREEN, "D"), "1.5": (PURPLE, "^"), "2": (YELLOW, "v")}
NOISE = {"0.01": ORANGE, "0.04": BLUE, "0.1": GREEN}


def grid_page(columns, lines, heights=None):
    """A page of published panels and a function that adds the panel in a given column and line."""
    fig, add = page(700 * columns, 446 * lines)

    def panel(column, line, **settings):
        left, top = 700 * column, 446 * line
        return add(left + 39 * SCALE, top + 6 * SCALE, left + 223 * SCALE, top + 116 * SCALE, **settings)

    return fig, panel


def angle(ax):
    ax.set(xlim=(0, 0.5), xticks=(0, 0.1, 0.2, 0.3, 0.4, 0.5), xlabel=THETA)


def main():
    P, C, compare = curves(DATA / "published.csv"), curves(DATA / "variational.csv"), Comparison()

    def phases(figure, name):
        return [C[figure, f"{name}:phase{i}"] for i in (1, 2)]

    def add(figure, name, run, quantity, x, y):
        compare.add(figure, name, run, quantity, *P[figure, name], x, y[None])

    with ng.plotting.style(), plt.rc_context(PAPER):
        # Fig. 2: state preparation toward the ground state of theta = pi/2.
        fig, panel = grid_page(1, 1)
        ax = panel(0, 0, ylim=(-0.6, 0), yticks=(-0.6, -0.4, -0.2, 0), ylabel="$E/N$")
        angle(ax)
        inset = ax.inset_axes((0.53, 0.55, 0.4, 0.35), xlim=(0, 0.5), ylim=(0, 1), xticks=(0, 0.5), yticks=(0, 0.5, 1),
                              xlabel=THETA, ylabel="$e$")
        inset.tick_params(labelsize=7)
        for a, name, color, label in ((ax, ("2", "GS"), GRAY, "GS"), (ax, ("2", "DSP"), PURPLE, "Dissipative"),
                                      (inset, ("2-inset", "DSP"), PURPLE, None)):
            a.plot(*C[name], color=color, lw=1, label=label)
            dots(a, P[name], color, every=6)
            add(*name, "2", "e" if a is inset else "E/N", *C[name])
        ax.legend(loc="center left")
        save(fig, "fig2_state_preparation")

        # Fig. 13: cooling at theta = pi/3 with the parameters that fit the published curves.
        fig, panel = grid_page(2, 1)
        a = panel(0, 0, xlim=(0, 100), ylim=(-2, 2), yticks=(-2, -1, 0, 1, 2), xlabel="$k$", ylabel="$E_k$")
        b = panel(1, 0, xlim=(0, 100), ylim=(0, 0.03), yticks=(0, 0.01, 0.02, 0.03), xlabel="$k$", ylabel="$e_k$")
        initial = C["13a", "initial"]
        a.plot(initial[0], -initial[1], color=GRAY, lw=1)
        for name, color, marker in (("initial", YELLOW, "o"), ("n5", RED, "s"), ("n10", SKY, "D"), ("n40", VIOLET, "^")):
            label = None if name == "initial" else f"$n={name[1:]}$"
            a.plot(*C["13a", name], color=color, lw=1)
            dots(a, P["13a", name], color, marker, every=3, label=label)
            add("13a", name, "13", "E_k", *C["13a", name])
            if name != "initial":
                add("13a", name, "13-optimum", "E_k", *C["13-optimuma", name])
        a.text(58, 0.97, "Initial", color=YELLOW)
        a.text(68, -1.12, "GS", color=GRAY)
        a.legend(loc="lower center", ncols=3)
        b.plot(*C["13b", "steady"], color=VIOLET, lw=1)
        dots(b, P["13b", "steady"], VIOLET, "^")
        for run in ("13", "13-optimum"):
            add("13b", "steady", run, "e_k", *C[f"{run}b", "steady"])
        save(fig, "fig13_optimal_cooling")

        # Figs. 14 and 15: parameters optimized for every theta. Figs. 16 and 17: one set for each phase.
        fig, panel = grid_page(2, 2)
        for i, figure in enumerate(("14", "15")):
            ax = panel(i, 0, yscale="log", ylim=((1e-12, 1e-11)[i], 1), yticks=(1e-9, 1e-6, 1e-3, 1), ylabel="$e$")
            angle(ax)
            for nn in ("0", "1", "2"):
                color, marker = NEIGHBORS[nn]
                x, e = C[figure, f"nn{nn}"]
                ax.plot(x, np.maximum(e, 1e-16), color=color, lw=1)
                dots(ax, P[figure, f"nn{nn}"], color, marker, label=f"$nn={nn}$")
                add(figure, f"nn{nn}", figure, "e", x, e)
            ax.legend(loc="lower center", ncols=3)
        for i, figure in enumerate(("16", "17")):
            ax = panel(i, 1, yscale="log", ylim=(1e-7, 1), yticks=(1e-6, 1e-4, 1e-2, 1), ylabel="$e$")
            angle(ax)
            for nn, (color, marker) in NEIGHBORS.items():
                versions = {figure: phases(figure, f"nn{nn}")}
                if figure == "16" and nn in ("0", "0.5", "1"):  # the parameters printed in Table I
                    versions["16-table"] = phases("16-table", f"nn{nn}")
                for run, parts in versions.items():
                    add(figure, f"nn{nn}", run, "e", *np.concatenate(parts, axis=1))
                for part in versions[figure]:  # the lowest minimum of all starts
                    ax.plot(*part, color=color, lw=1)
                dots(ax, P[figure, f"nn{nn}"], color, marker, every=3, label=f"$nn={nn}$")
            ax.legend(loc="lower center", ncols=3, fontsize=7)
        save(fig, "fig14_17_optimized")

        # Fig. 18: depolarizing noise. The published curves have four times the noise of the caption.
        fig, panel = grid_page(1, 1)
        ax = panel(0, 0, xlim=(0, 100), ylim=(-1.5, 0), yticks=(-1.5, -1, -0.5, 0), xlabel="$k$", ylabel="$E_k$")
        for kappa, color, marker in (("0.3", GREEN, "^"), ("0.1", BLUE, "D"), ("0.03", ORANGE, "s"), ("0.01", rgb(64, 8, 18), "o")):
            ax.plot(*C["18", f"k{kappa}"], color=color, lw=1)
            dots(ax, P["18", f"k{kappa}"], color, marker, every=5, label=rf"$\kappa/g^2={kappa}$")
            add("18", f"k{kappa}", "18", "E_k", *C["18", f"k{kappa}"])
        ax.plot(K, -np.sqrt(1 + np.sin(2 * np.pi / 3) * np.cos(np.pi * K / 100)), "--", color=GRAY, lw=1, label="GS")
        ax.legend(loc="upper left")
        save(fig, "fig18_noise")

        # Figs. 19 and 20: finite environment, as a function of its gap and its initial state.
        environment = xr.open_dataset(DATA / "environment.nc")
        fig, add_panel = page(1600, 600)
        # Both color scales are those of the paper.
        for i, (protocol, top, step) in enumerate((("cooling", 0.0095, 0.001), ("dsp", 1.95, 0.25))):
            left = 800 * i
            ax = add_panel(left + 110, 25, left + 640, 525, xlabel=r"$\Delta_E/\Delta$", ylabel="$p_E$", yticks=(-1, -0.5, 0, 0.5, 1))
            levels = np.linspace(0, top, 20)
            e = environment[protocol]
            filled = ax.contourf(e.gap, e.p, e, levels, cmap="inferno", extend="max")
            ax.contour(e.gap, e.p, e, levels, colors="black", linewidths=0.4)
            bar = fig.colorbar(filled, cax=add_panel(left + 660, 25, left + 685, 525), ticks=np.arange(step, top, step))
            bar.set_label("$e$")
        save(fig, "fig19_20_environment")

        # Figs. 21 and 22: finite environment, before and after optimizing again.
        fig, panel = grid_page(2, 1)
        for i, (figure, limits) in enumerate((("21", (1e-4, 1)), ("22", (1e-6, 1e-2)))):
            ax = panel(i, 0, yscale="log", ylim=limits, ylabel="$e$")
            angle(ax)
            for kind, label, ls, marker in (("noiseless", "No reopt", "-.", "o"), ("reoptimized", "Reopt", "-", "s")):
                for kappa, color in NOISE.items():
                    name = f"{kind}:e{kappa}"
                    parts = phases(figure, name)
                    for n, part in enumerate(parts):
                        ax.plot(*part, ls=ls, color=color, lw=1, label=None if n else rf"{label} $\kappa'/g={kappa}$")
                    dots(ax, P[figure, name], color, marker, every=5)
                    add(figure, name, figure, "e", *np.concatenate(parts, axis=1))
            ax.axvline(0.25, color="black", ls="--", lw=0.8)
            ax.legend(loc="lower left", fontsize=6, frameon=True)
        save(fig, "fig21_22_reoptimized")

        # Fig. 23: the parameters found for 20 sites on longer chains.
        fig, panel = grid_page(1, 1)
        ax = panel(0, 0, yscale="log", ylim=(1e-6, 1e-2), ylabel="$e$")
        angle(ax)
        for N, color, marker in (("20", ORANGE, "o"), ("200", BLUE, "s"), ("2000", GREEN, "D")):
            parts = phases("23", f"N{N}")
            for part in parts:
                ax.plot(*part, color=color, lw=1)
            dots(ax, P["23", f"N{N}"], color, marker, every=4, label=f"$N={N}$")
            add("23", f"N{N}", "23", "e", *np.concatenate(parts, axis=1))
        ax.axvline(0.25, color="black", ls="--", lw=0.8)
        ax.legend(loc="upper right", frameon=True)
        save(fig, "fig23_size")

    write_rows(DATA / "comparison_variational.csv", compare.points)
    write_rows(DATA / "summary_variational.csv", compare.summary)
    print(f"{len(compare.points)} points of {len(compare.summary)} curves")


if __name__ == "__main__":
    main()
