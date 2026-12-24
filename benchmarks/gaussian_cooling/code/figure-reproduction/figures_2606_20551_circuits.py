#!/usr/bin/env python3
r"""Compare the unitary and the optimized protocols with arXiv:2606.20551v1 and draw both (Figs. 1, 2, 5, 6 and 11).

Reads `data/2606_20551/{curves,ramps,published}.csv`, `variational.nc` and `published_maps.nc`, writes
`comparison_circuits.csv` and `summary_circuits.csv` beside them and the figures. Run from the repository root::

    python benchmarks/gaussian_cooling/code/figure-reproduction/figures_2606_20551_circuits.py
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

import gaussianx as ng
from gaussianx.experiment import write_rows

import adiabatic
import paper_figures
from paper_figures import PAPER, Comparison, dots, page

DATA = paper_figures.RANDOMIZED_DATA
save = partial(paper_figures.save, record="molpeceres_2026_randomized_cooling", prefix="randomized_")
SERIES = ((0.122, 0.467, 0.706), (1.0, 0.498, 0.055), (0.173, 0.627, 0.173), (0.839, 0.153, 0.157))
NOISE = ((0.0, "k0", (0, 0.606, 0.979)), (1e-5, "k1e-05", (0.242, 0.643, 0.304)), (1e-4, "k0.0001", (0.675, 0.556, 0.094)),
         (1e-3, "k0.001", (0.93, 0.367, 0.575)))


def heat_map(ax, theta, kappa, values, published, limits):
    """Difference of two energies, its zero (solid) and the zero of the published values read from the colors (dashed white)."""
    x, y = np.asarray(theta) / np.pi, np.log10(kappa)
    image = ax.pcolormesh(x, y, np.asarray(values).T, vmin=limits[0], vmax=limits[1], cmap="viridis", shading="gouraud", rasterized=True)
    for data, style in ((values, {"colors": "black", "linewidths": 1.4}), (published, {"colors": "white", "linewidths": 1, "linestyles": "--"})):
        if np.min(data) < 0 < np.max(data):
            ax.contour(x, y, np.asarray(data).T, [0], **style)
    ax.set(xlabel=r"$\theta/\pi$")
    return image


def main():
    curves = pd.read_csv(DATA / "curves.csv", dtype={"figure": str})
    ramps = pd.read_csv(DATA / "ramps.csv", dtype={"figure": str})
    maps, best = xr.open_dataset(DATA / "published_maps.nc"), xr.open_dataset(DATA / "variational.nc")
    P, compare, summary = paper_figures.curves(DATA / "published.csv"), Comparison(), []

    def ramp(figure, N, theta):
        r = ramps[(ramps.figure == figure) & (ramps.N == N) & np.isclose(ramps.theta, theta)]
        return r["T"].to_numpy(), r.e.to_numpy()

    def add_map(figure, name, cooling, other, published, limits):
        """Compare `cooling - other` with the published map, and the cooling energy with the one that the map implies."""
        cooling, other, published = (np.asarray(a) for a in (cooling, other, published))
        ours, implied = np.clip(cooling - other, *limits), published + other
        resolved = (published > limits[0] + 0.005) & (published < limits[1] - 0.005) & (implied > 0.02)
        difference = ours - published
        same, large = np.sign(ours) == np.sign(published), np.abs(published) > 0.01
        summary.append({"figure": figure, "map": name, "points": ours.size, "rms_difference": f"{np.sqrt((difference**2).mean()):.3g}",
                        "largest_absolute_difference": f"{np.abs(difference).max():.3g}",
                        "same_sign": f"{same.mean():.3g}",
                        "points_above_0.01": int(large.sum()),
                        "same_sign_above_0.01": f"{same[large].mean():.3g}",
                        "points_with_implied_cooling_energy": int(resolved.sum()),
                        "median_log10_ratio_of_cooling_energies": f"{np.median(np.log10(cooling[resolved] / implied[resolved])):.3g}"})

    with ng.plotting.style(), plt.rc_context(PAPER):
        # Fig. 1: cooling minus adiabatic evolution.
        fig, panel = page(1400, 1040)
        cooling = curves[curves.figure == "1"].pivot(index="theta", columns="x", values="mean")
        kappa = 10.0 ** cooling.columns.to_numpy()
        for i, start in enumerate(("ideal", "realistic")):
            for j, phase in enumerate(("topological", "trivial")):
                inside = cooling.index < np.pi / 4 if j == 0 else cooling.index > np.pi / 4
                theta = cooling.index[inside].to_numpy()
                cooled = cooling[inside].to_numpy()
                ramped = np.array([adiabatic.optimum(x, kappa, start == "realistic") for x in theta])
                published = maps[f"{start}_{phase}"].values[::2]
                left, top = 110 + 640 * j, 45 + 510 * i
                ax = panel(left, top, left + 480, top + 370, title=f"({'abcd'[2 * i + j]}) {phase} phase, {start}",
                           ylabel=r"$\log_{10}\kappa$", yticks=range(-7, -1))
                image = heat_map(ax, theta, kappa, cooled - ramped, published, (-0.2, 0.2))
                fig.colorbar(image, cax=panel(left + 495, top, left + 515, top + 370))
                add_map("1" + "abcd"[2 * i + j], f"{start}, {phase}", cooled, ramped, published, (-0.2, 0.2))
        save(fig, "fig1_cooling_adiabatic")

        # Fig. 2: optimized cooling minus QAOA.
        fig, panel = page(1400, 860)
        for i, parameters in enumerate((12, 20)):
            for j, delta in enumerate((0.0, 0.02, 0.05)):
                left, top = 100 + 420 * j, 45 + 420 * i
                at = best.sel(parameters=parameters, delta=delta)
                published = maps.variational.sel(parameters=parameters, delta=delta).transpose(..., "kappa2")
                ax = panel(left, top, left + 340, top + 290, yticks=range(-5, -1), ylabel="" if j else r"$\log_{10}\kappa$",
                           title=rf"({'abcdef'[3 * i + j]}) $N_{{\rm pars}}={parameters}$, $\delta={delta:g}$")
                image = heat_map(ax, best.theta, best.kappa, at.e_cooling - at.e_qaoa, published, (-0.2, 0.1))
                figure, label = "2" + "abcdef"[3 * i + j], f"{parameters} parameters, delta={delta:g}"
                add_map(figure, label, at.e_cooling, at.e_qaoa, published, (-0.2, 0.1))
                started = 1 - (1 - at.e_exact_initial.values) * (1 - at.e_circuit.values)
                add_map(figure, f"{label}, exact cooling", at.e_exact, started, published, (-0.2, 0.1))
            fig.colorbar(image, cax=panel(1300, top, 1320, top + 290))
            # The published QAOA energies need less noise than that of all p layers.
            at = best.sel(parameters=parameters, delta=0.0)
            published = maps.variational.sel(parameters=parameters, delta=0.0).transpose(..., "kappa2")
            logs = np.log(best.kappa.values)
            for divisor in (3, parameters // 2, 30):
                circuit = np.exp([np.interp(logs - np.log(divisor), logs, np.log(e)) for e in at.e_circuit.values])
                for cooling, initial, suffix in ((at.e_cooling.values, at.e_cooling.values[-1], ""),
                                                 (at.e_exact.values, at.e_exact_initial.values, ", exact cooling")):
                    add_map("2" + "ad"[i], f"{parameters} parameters, delta=0, QAOA noise divided by {divisor}{suffix}", cooling,
                            1 - (1 - initial) * (1 - circuit), published, (-0.2, 0.1))
        save(fig, "fig2_cooling_qaoa")

        # Fig. 5: finite size of the ideal adiabatic protocol.
        fig, panel = page(700, 560)
        ax = panel(105, 20, 680, 460, xlim=(-7.15, -1.85), ylim=(-2.23, -0.48), yticks=(-2, -1.5, -1, -0.5),
                   xlabel=r"$\log_{10}\kappa$", ylabel=r"$\log_{10}e$")
        for N, color in zip((20, 50, 100, 1000), SERIES):
            xy = P["5", f"N{N}"]
            x = np.linspace(-7, -2, 101)
            T, ideal = ramp("5", N, np.pi / 10)
            e = np.log10(adiabatic.best_energy(T, ideal, 10**x))
            ax.plot(x, e, color=color, lw=1)
            dots(ax, xy, color, label=f"$N={N}$")
            compare.add("5", f"N{N}", "5", "log10 e", *xy, x, e[None])
            # The same with the duration that is best for the longest chain. All ramps share the grid of T.
            kappa_t = np.multiply.outer(10**x, T)
            longest = adiabatic.noisy(ramp("5", 1000, np.pi / 10)[1], kappa_t).argmin(1)
            e = np.log10(adiabatic.noisy(ideal, kappa_t)[np.arange(len(x)), longest])
            compare.add("5", f"N{N}", "5-duration-of-N1000", "log10 e", *xy, x, e[None])
        ax.legend(loc="lower right")
        save(fig, "fig5_finite_size")

        # Fig. 6: the energies of Fig. 2(d) as surfaces.
        fig = plt.figure(figsize=(8, 3.8))
        for i, (name, title) in enumerate((("e_cooling", "Optimized cooling"), ("e_qaoa", "QAOA"))):
            ax = fig.add_axes((0.02 + 0.45 * i, 0.08, 0.4, 0.84), projection="3d")
            ax.set_box_aspect(None, zoom=0.82)  # room for the vertical label
            e = np.log10(best[name].sel(parameters=20, delta=0.0).transpose("theta", "kappa"))
            x, y = np.meshgrid(best.theta / np.pi, np.log10(best.kappa), indexing="ij")
            surface = ax.plot_surface(x, y, e, cmap="viridis", vmin=-5, vmax=-0.5, rcount=60, ccount=60, lw=0)
            ax.set(xlabel=r"$\theta/\pi$", ylabel=r"$\log_{10}\kappa$", zlabel=r"$\log_{10}e$", title=title)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_minor_locator(plt.NullLocator())
            ax.view_init(30, -60)
        fig.colorbar(surface, cax=fig.add_axes((0.93, 0.2, 0.012, 0.6)))
        save(fig, "fig6_surfaces")

        # Fig. 11: energy against the duration of the ramp.
        fig, panel = page(1400, 560)
        for i, (n, ylim, yticks) in enumerate(((8, (-1.28, -0.24), (-1.2, -1, -0.8, -0.6, -0.4)), (3, (-5.5, -0.6), (-5, -4, -3, -2, -1)))):
            left, letter = 105 + 700 * i, "ab"[i]
            ax = panel(left, 40, left + 570, 460, xlim=(-0.06, 2.06), ylim=ylim, yticks=yticks, xlabel=r"$\log_{10}T$",
                       ylabel=r"$\log_{10}e$", title=rf"({letter}) $\theta_f=\pi/{n}$")
            T, e = ramp("11", 20, np.pi / n)
            for kappa, name, color in NOISE:
                ours = np.log10(adiabatic.noisy(e, kappa * T))
                ax.plot(np.log10(T), ours, color=color, lw=1, label=rf"$\kappa={kappa:g}$")
                ax.plot(np.log10(T), np.log10(adiabatic.ramp_energy(np.pi / n, 20, T, kappa)), "--", color="black", lw=0.8)
                dots(ax, P[f"11{letter}", name], color, every=2)
                compare.add(f"11{letter}", name, "11", "log10 e", *P[f"11{letter}", name], np.log10(T), ours[None])
            ax.legend(loc="lower left" if i else "upper right")
        save(fig, "fig11_ramp_time")

    write_rows(DATA / "comparison_circuits.csv", compare.points)
    write_rows(DATA / "summary_circuits.csv", compare.summary)
    write_rows(DATA / "summary_maps.csv", summary)
    print(pd.DataFrame(compare.summary)[["figure", "curve", "points", "median_difference", "largest_absolute_difference"]].to_string())
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()
