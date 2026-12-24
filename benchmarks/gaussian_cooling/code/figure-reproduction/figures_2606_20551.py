#!/usr/bin/env python3
r"""Compare the randomized cooling runs with the published points of arXiv:2606.20551v1 and draw both.

Reads `data/2606_20551/{curves,sizes,published}.csv`, writes `comparison.csv` and `summary.csv` beside them and the
figures `figures/randomized_*.pdf`. Panels, axes and colors follow the paper. Run from the repository root::

    python benchmarks/gaussian_cooling/code/figure-reproduction/figures_2606_20551.py
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import adiabatic
from adiabatic import one_frequency
import paper_figures
from paper_figures import GRAY, PAPER, Comparison, dots, page, scientific
from reproduce_2606_20551 import COUPLINGS, ETA, band_width, equidistant, window_function

import gaussianx as ng
from gaussianx.experiment import write_rows

DATA = paper_figures.RANDOMIZED_DATA
save = partial(paper_figures.save, record="molpeceres_2026_randomized_cooling", prefix="randomized_")
BLUE, ORANGE, GREEN, PURPLE = (0, 0.606, 0.979), (0.889, 0.436, 0.278), (0.242, 0.643, 0.304), (0.764, 0.444, 0.824)
COOLING, IDEAL, REALISTIC = (0.122, 0.467, 0.706), (1.0, 0.498, 0.055), (0.173, 0.627, 0.173)


def many_frequencies(theta, kappa, window):
    """Eq. 24: the optimal energy with many frequencies."""
    low, high = equidistant(theta, window, 2)
    A, C = 1 / ((1 + low) * (1 + high)), np.sqrt(2 / 3) * np.pi / (high - low)
    return 3 / C * (A**2 / ETA**2 * kappa) ** (1 / 3)


def main():
    curves = pd.read_csv(DATA / "curves.csv", dtype={"figure": str})
    sizes = pd.read_csv(DATA / "sizes.csv")
    ramps = pd.read_csv(DATA / "ramps.csv", dtype={"figure": str})
    P = paper_figures.curves(DATA / "published.csv")
    Q = paper_figures.curves(paper_figures.COOLING_DATA / "published.csv")  # points of arXiv:2503.24330
    compare = Comparison()

    def curve(figure, **match):
        rows = curves[curves.figure == figure]
        for name, value in match.items():
            rows = rows[np.isclose(rows[name], value)]
        return rows

    def add(figure, name, c, columns, run, log=True):
        f = np.log10 if log else np.asarray
        compare.add(figure, name, run, "log10 e" if log else "e", *P[figure, name], c.x.to_numpy(), f(c[columns].to_numpy()).T)

    def shade(ax, c, color, log=True):
        f = np.log10 if log else np.asarray
        ax.fill_between(c.x, f(c.draw_min), f(c.draw_max), color=color, alpha=0.2, lw=0)

    draws = ["draw_median", "draw_min", "draw_max"]
    with ng.plotting.style(), plt.rc_context(PAPER):
        # Fig. 4: optimal energy of cooling and of adiabatic evolution from the exact or from the cooled product state.
        start = curve("4", theta=np.pi / 2)
        fig, panel = page(1200, 963)
        for i, n in enumerate((3, 6, 8, 10)):
            left, top, letter = 105 + 620 * (i % 2), 40 + 490 * (i // 2), "abcd"[i]
            ax = panel(left, top, left + 460, top + 375, xlim=(-7.15, -1.85), xticks=range(-7, -1),
                       ylim=(-5.55, -0.25) if i == 0 else (-2.55, -0.2), yticks=np.arange(-5.5, 0) if i == 0 else np.arange(-2.5, 0, 0.5),
                       xlabel=r"$\log_{10}\kappa$", ylabel=r"$\log_{10}e$", title=rf"({letter}) $\pi/2\to\pi/{n}$")
            c = curve("4", theta=np.pi / n)
            ax.plot(c.x, np.log10(c["mean"]), color=COOLING, lw=1, label="Calculated")
            ax.plot(c.x, np.log10(many_frequencies(np.pi / n, 10**c.x, 0.4)), "--", color=COOLING, lw=1, label="Analytical")
            dots(ax, P[f"4{letter}", "cooling"], COOLING, label="Published")
            add(f"4{letter}", "cooling", c, ["mean"], "mean channel")
            ramp = ramps[(ramps.figure == "4") & np.isclose(ramps.theta, np.pi / n)]
            ideal = adiabatic.best_energy(ramp["T"].to_numpy(), ramp.e.to_numpy(), 10**c.x.to_numpy())
            realistic = 1 - (1 - ideal) * (1 - start["mean"].to_numpy())
            for name, e, color in (("ideal", ideal, IDEAL), ("realistic", realistic, REALISTIC)):
                ax.plot(c.x, np.log10(e), color=color, lw=1)
                ax.plot(c.x, np.log10(adiabatic.optimum(np.pi / n, 10**c.x, name == "realistic")), "--", color=color, lw=1)
                dots(ax, P[f"4{letter}", name], color, "s", label=f"{name.capitalize()} adiabatic")
                compare.add(f"4{letter}", name, "ramp", "log10 e", *P[f"4{letter}", name], c.x.to_numpy(), np.log10(e)[None])
            if i == 0:
                ax.legend(loc="lower right")
        save(fig, "fig4_optimal_energy")

        # Fig. 8: spacing of the frequencies.
        fig, panel = page(643, 520)
        ax = panel(98, 12, 630, 440, xlim=(-0.14, 8.4), ylim=(0.0268, 0.08), xticks=(0, 2, 4, 6, 8),
                   yticks=(0.03, 0.04, 0.05, 0.06, 0.07), xlabel=r"$\mathrm{x}$", ylabel="$e$")
        for t, color in ((50, BLUE), (200, GREEN)):
            c, name = curve("8", t=t), f"t{t}"
            ax.plot(c.x, c["mean"], color=color, lw=1, label=f"$t={t}$")
            shade(ax, c, color, log=False)
            dots(ax, P["8", name], color)
            ax.plot(*P["8", f"analytical:{name}"], "--", color="black", lw=1)
            add("8", name, c, ["mean"], "mean channel", log=False)
            add("8", name, c, draws, "single sequences", log=False)
        ax.legend(loc="upper left", frameon=True)
        save(fig, "fig8_spacing")

        # Fig. 9: noise at three cycle times.
        fig, panel = page(1200, 1118)
        names = ("g0.003", "g0.005", "g0.013", "g0.025")
        width = band_width(np.pi / 8, 0.1)
        for i, t in enumerate((10, 50, 100)):
            left, top, letter = 160 + 665 * (i % 2), 20 + 600 * (i // 2), "abc"[i]
            ax = panel(left, top, left + 360, top + 400, xlim=(-1.95, 3.15), ylim=(-1.74, 0.05), xticks=(-1, 0, 1, 2, 3),
                       yticks=(-1.5, -1, -0.5, 0), xlabel=r"$\log_{10}(\kappa/g^2)$", ylabel=r"$\log_{10}e$",
                       title=f"({letter}) $t={t}$")
            for g, name, color in zip(COUPLINGS, names, (BLUE, ORANGE, GREEN, PURPLE)):
                c = curve("9", t=t, g=g)
                ax.plot(c.x, np.log10(c["mean"]), color=color, lw=1, label=f"$g={name[1:]}$")
                shade(ax, c, color)
                dots(ax, P[f"9{letter}", name], color)
                add(f"9{letter}", name, c, ["mean"], "mean channel")
                add(f"9{letter}", name, c, draws, "single sequences")
            x = np.linspace(-1.2, 3, 50)
            ax.plot(x, -np.log10(1 + np.sqrt(2 / 3) * np.pi / (10**x * width)), "--", color="black", lw=1)
            if i == 0:
                ax.legend(loc="lower right", fontsize=7)
        save(fig, "fig9_noise")

        # Fig. 10: from one frequency to many.
        fig, panel = page(1200, 1077)
        for i, n in enumerate((1000, 100, 50, 20)):
            left, top, letter, theta = 120 + 625 * (i % 2), 40 + 550 * (i // 2), "abcd"[i], np.pi / n
            ax = panel(left, top, left + 440, top + 405, xlim=(-9.2, -1.8), ylim=(-5.4, -0.4), xticks=(-8, -6, -4, -2),
                       yticks=(-5, -4, -3, -2, -1), xlabel=r"$\log_{10}\kappa$", ylabel=r"$\log_{10}e_{\mathrm{opt}}$",
                       title=rf"({letter}) $\theta=\pi/{n}$")
            c, x = curve("10", theta=theta), np.linspace(-9, -2, 50)
            one, many = one_frequency(10**x), many_frequencies(theta, 10**x, window_function(theta))
            ax.plot(c.x, np.log10(c["mean"]), color=BLUE, lw=1.2, label="Calculated")
            ax.plot(x, np.log10(one + many), "--", color="black", lw=1, label="Analytical")
            ax.plot(x, np.log10(one), "--", color=GREEN, lw=1, label=r"$\propto\kappa^{2/3}$")
            ax.plot(x, np.log10(many), "--", color=ORANGE, lw=1, label=r"$\propto\kappa^{1/3}$")
            dots(ax, P[f"10{letter}", "exact"], BLUE, label="Published")
            add(f"10{letter}", "exact", c, ["mean"], "mean channel")
            add(f"10{letter}", "exact", c, ["rates"], "weak-coupling rates")
            if i == 0:
                ax.legend(loc="lower right")
        save(fig, "fig10_few_frequencies")

        # Scaling with N. The published points use the frequencies in turn (Fig. 10 of arXiv:2503.24330).
        fig, panel = page(1400, 340)
        ax = panel(85, 30, 415, 265, xlim=(0, 5000), ylim=(0, 0.04), yticks=(0, 0.01, 0.02, 0.03, 0.04), xlabel="$N$", ylabel="$e$",
                   title="(a) total energy")
        colors = ((0.49, 0.18, 0.56), (0.93, 0.69, 0.13), (0.85, 0.33, 0.1), (0, 0.45, 0.74), (0.47, 0.67, 0.19))
        for (g, t, name), color in zip(((1e-2, 10, "purple-x"), (1e-2, 20, "yellow-o"), (1e-3, 20, "orange-plus"),
                                        (1e-3, 50, "blue-star"), (1e-3, 200, "green-o")), colors):
            s = sizes[(sizes.quantity == "e") & np.isclose(sizes.g, g) & np.isclose(sizes.t, t)]
            ax.plot(s.N, s.value, color=color, lw=1, label=rf"$g=10^{{{round(np.log10(g))}}},\,t={t}$")
            dots(ax, Q["10a", name], color)
        ax = panel(545, 30, 875, 265, xlim=(0, 1e5), ylim=(0, 0.3), yticks=(0, 0.1, 0.2, 0.3),
                   xticks=range(0, 100_001, 20_000), xlabel="$N$", ylabel="$e_k$", title="(b) modes $N/8$ and $N/4$")
        for g, solid, dashed, color in ((1e-2, "solid:2", "dashed-top", (0.3, 0.75, 0.93)),
                                        (5e-3, "solid:1", "dashed-middle", (0.47, 0.67, 0.19)),
                                        (1e-3, "solid:0", "dashed-bottom", (0.49, 0.18, 0.56))):
            for quantity, name, ls in (("e_N8", solid, "-"), ("e_N4", dashed, "--")):
                s = sizes[(sizes.quantity == quantity) & np.isclose(sizes.g, g)]
                ax.plot(s.N, s.value, ls=ls, color=color, lw=1, label=f"$g={g:g}$" if ls == "-" else None)
                dots(ax, Q["10b", name], color)
        ax.legend(loc="upper left", fontsize=6.5, ncol=3, columnspacing=0.9, handlelength=1.4)
        scientific(ax.xaxis, 4)
        ax = panel(1015, 30, 1385, 265, xscale="log", yscale="log", xlabel="$N$", ylabel="total time $T$", title="(c) infidelity below 0.1")
        for protocol, label, color, marker in (("in turn", r"in turn, $g=\eta/(Rt)$", ORANGE, "s"),
                                               ("in turn, same coupling", r"in turn, $g=\eta/t$", GRAY, "D"),
                                               ("random", r"random, $g=\eta/t$", COOLING, "o")):
            s = sizes[(sizes.quantity == "total time") & (sizes.protocol == protocol)]
            ax.plot(s.N, s.value, marker, color=color, ms=4, mfc="none", label=label)
            N = np.geomspace(8, 800, 30)
            if protocol == "in turn":
                ax.plot(N, s.value.iloc[-1] * (N / s.N.iloc[-1]) ** 4, "--", color=color, lw=0.8)
            elif protocol == "random":
                law = N**2 * np.log(N / 0.1)
                ax.plot(N, s.value.iloc[-1] * law / (s.N.iloc[-1] ** 2 * np.log(s.N.iloc[-1] / 0.1)), "--", color=color, lw=0.8)
        ax.set(xlim=(8, 800), ylim=(2e3, 1e13))
        ax.legend(loc="upper left", fontsize=6.5)
        save(fig, "scaling_with_n")

    write_rows(DATA / "comparison.csv", compare.points)
    write_rows(DATA / "summary.csv", compare.summary)
    print(pd.DataFrame(compare.summary)[["figure", "curve", "run", "points", "within_draws", "median_difference", "largest_absolute_difference", "median_half_range"]].to_string())


if __name__ == "__main__":
    main()
