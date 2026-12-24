#!/usr/bin/env python3
r"""Read the curves of Figs. 4, 5 and 8 to 11 of arXiv:2606.20551v1 and the maps of Figs. 1 and 2 from its source.

The curves are vector graphics, and every frame is calibrated on its major ticks. The maps are bitmaps, and their
colors are compared with the color bar of the same file, which resolves 0.003 in Fig. 2 and 0.002 in Fig. 1. The bar
ends at -0.2 and 0.2 (Fig. 1) or 0.1 (Fig. 2), and so do the values. Download the source with
`curl -L https://arxiv.org/e-print/2606.20551v1 | tar xz -C <dir>`, then run::

    python benchmarks/gaussian_cooling/code/figure-reproduction/digitize_2606_20551.py <dir>
"""

from pathlib import Path
import sys

from digitize_2503_24330 import paths
import numpy as np
import xarray as xr

from gaussianx.experiment import digitize, write_arrays, write_rows

OUTPUT = Path(__file__).resolve().parents[2] / "data/2606_20551/published.csv"
BLACK, BLUE, RED, GREEN, PURPLE = (0, 0, 0), (0, 61, 98), (89, 44, 28), (24, 64, 30), (76, 44, 82)
HALVES = (-0.5, -1, -1.5, -2, -2.5)
LOG_KAPPA, LOG_E = (-8, -6, -4, -2), (-1, -2, -3, -4, -5)
RATIO, LOG_E9 = (-1, 0, 1, 2, 3), (0, -0.5, -1, -1.5)
CROSSOVER = {"exact": ("circles", BLACK), "approx": ("dashed", BLACK), "one-frequency": ("dashed", GREEN),
             "many-frequencies": ("dashed", RED)}
SCALING = {"cooling": ("circles", BLACK), "ideal": ("squares:0", BLACK), "realistic": ("squares:1", BLACK),
           "cooling, analytical": ("dashed", (12, 47, 71))}
COUPLINGS = {"g0.003": ("solid", BLUE), "g0.005": ("solid", RED), "g0.013": ("solid", GREEN),
             "g0.025": ("solid", PURPLE), "analytical": ("dashed", BLACK)}
SIZES = {f"N{N}": (f"circles:{i}", BLACK) for i, N in enumerate((20, 50, 100, 1000))}
RAMPS = {"k0": ("solid", BLUE), "k1e-05": ("solid", GREEN), "k0.0001": ("solid", (68, 56, 9)), "k0.001": ("solid", (93, 37, 58))}
# Figure, file, index of its frame, abscissae and ordinates (top to bottom), curves.
PANELS = [
    *((f"10{p}", f"cooling_kappa_crossover_{a}", 0, LOG_KAPPA, LOG_E, CROSSOVER)
      for p, a in zip("abcd", ("pi1000", "pi100", "pi50", "pi20"))),
    ("8", "lowx_check", 0, (0, 2, 4, 6, 8), (0.07, 0.06, 0.05, 0.04, 0.03),
     {"t50": ("solid", BLUE), "t200": ("solid", GREEN), "analytical": ("dashed", BLACK)}),
    *((f"9{p}", "kappag2_analyticfit_subplots", i, RATIO, LOG_E9, COUPLINGS) for i, p in enumerate("abc")),
    *((f"4{p}", f"{a}_optcool_vs_optadiab_N100_2", 0, (-7, -6, -5, -4, -3, -2), y, SCALING) for p, a, y in (
        ("a", "pi_thirds", (-0.5, -1.5, -2.5, -3.5, -4.5, -5.5)), ("b", "pi_sixths", HALVES),
        ("c", "pi_eighths", HALVES), ("d", "pi_tenths", HALVES))),
    ("5", "pi_tenths_finiteN_crossover", 0, (-7, -6, -5, -4, -3, -2), (-0.5, -1, -1.5, -2), SIZES),
    ("11a", "adiab_num_vs_an_pi8", 0, (0, 0.5, 1, 1.5, 2), (-0.4, -0.6, -0.8, -1, -1.2), RAMPS),
    ("11b", "adiab_num_vs_an_pi3", 0, (0, 0.5, 1, 1.5, 2), (-1, -2, -3, -4, -5), RAMPS),
]
POINTS = 26  # noise strengths of every series in Figs. 4 and 5


def read(figure, file, index, xvalues, yvalues, curves, source):
    drawn = paths(source / f"{file}.pdf")
    frames = [p.points for p in drawn if p.filled and p.color == (100, 100, 100) and np.ptp(p.points[:, 0]) > 260]
    # The panels of Fig. 9 are ordered top left, top right, bottom left.
    frames.sort(key=lambda f: (round(f[:, 1].min()), f[:, 0].min()))
    low, high = frames[index].min(0), frames[index].max(0)
    lines = [p.points for p in drawn if p.color == BLACK and len(p.points) == 2 and not p.dashed]
    ticks = []
    for axis, edge in ((0, high[1]), (1, low[0])):
        ticks.append(np.unique([a[axis].round(2) for a, b in lines
                                if abs(a[axis] - b[axis]) < 1e-3 and 0 < abs(a[1 - axis] - b[1 - axis]) < 6
                                and min(abs(a[1 - axis] - edge), abs(b[1 - axis] - edge)) < 0.1
                                and low[axis] - 0.1 < a[axis] < high[axis] + 0.1]))
    if len(ticks[1]) != len(yvalues) or len(ticks[0]) != len(xvalues):
        raise ValueError(f"{figure}: ticks at {ticks}")
    axes = [digitize.calibrate(t, v) for t, v in zip(ticks, (xvalues, yvalues))]
    misfit = max(digitize.misfit(a, t, v) for a, t, v in zip(axes, ticks, (xvalues, yvalues)))
    rows = []
    for name, (kind, color) in curves.items():
        inside = [p for p in drawn if p.color == color and not p.filled
                  and (p.points > low - 0.5).all() and (p.points < high + 0.5).all()]
        shape, _, series = kind.partition(":")
        if shape in ("circles", "squares"):
            corners = 14 if shape == "circles" else 5
            symbols = np.array([(p.points.min(0) + p.points.max(0)) / 2 for p in inside
                                if len(p.points) == corners and 2 < np.ptp(p.points[:, 0]) < 9])
            # Several series share the black outline and are told apart by their order in the file.
            groups = [symbols[int(series) * POINTS :][:POINTS] if series else symbols]
        else:
            # The samples of the legend are two-point lines; the plateaus of Fig. 8 are too, but start at x = 0.1.
            groups = [p.points for p in inside if p.dashed == (kind == "dashed")
                      and (len(p.points) > 5 or (figure == "8" and np.ptp(p.points[:, 0]) > 50 and kind == "dashed"))]
        if not groups or not len(groups[0]):
            raise ValueError(f"{figure}: no curve {name}")
        for i, xy in enumerate(groups):
            label = name if len(groups) == 1 else f"{name}:{('t50', 't200')[i]}"
            rows += [{"figure": figure, "curve": label, "x": f"{a:.5g}", "y": f"{b:.5g}", "tick_misfit": f"{misfit:.1g}"}
                     for a, b in zip(axes[0](xy[:, 0]), axes[1](xy[:, 1]))]
    return rows


def bitmap_values(image, bar, low, high):
    """Values of the pixels of a map, from the nearest color of its bar."""
    bar = bar.reshape(-1, 3)
    if bar[0].sum() > bar[-1].sum():  # drawn from top to bottom
        bar = bar[::-1]
    distance = ((image[..., None, :] - bar) ** 2).sum(-1)
    return low + (high - low) * (distance.argmin(-1) + 0.5) / len(bar)


def sample(image, bar, limits, shape):
    """Values at `shape` equidistant points (abscissa, ordinate), from the corners of the map inward."""
    i, j = (np.linspace(0, n - 1, m).round().astype(int) for n, m in zip(image.shape[:2], shape[::-1]))
    return bitmap_values(image[np.ix_(i[::-1], j)], bar, *limits).T


def read_maps(source):
    """Fig. 1 on 45 angles per phase and 21 noise strengths, Fig. 2 on 25 and 13."""
    data = {}
    for phase, name in (("topological", "entangled"), ("trivial", "product")):
        for start, file in (("ideal", "adiab"), ("realistic", "realadiab")):
            image, bar = digitize.embedded_images(source / f"corrected_cooling_vs_{file}_{name}_analytic.pdf")[:2]
            data[f"{start}_{phase}"] = (("theta1", "kappa1"), sample(image, bar, (-0.2, 0.2), (45, 21)))
    maps = []
    for parameters in (12, 20):
        *images, bar = digitize.embedded_images(source / f"qaoa_vs_cooling_variance_plot_{parameters}params.pdf")
        # These images are stored upside down.
        maps.append([sample(image[::-1], bar, (-0.2, 0.1), (25, 13)) for image in images])
    data["variational"] = (("parameters", "delta", "theta2", "kappa2"), np.array(maps))
    write_arrays(OUTPUT.with_name("published_maps.nc"), xr.Dataset(
        data, {"kappa1": np.logspace(-7, -2, 21), "kappa2": np.logspace(-5, -2, 13), "theta2": np.pi * np.linspace(0.01, 0.49, 25),
               "parameters": [12, 20], "delta": [0.0, 0.02, 0.05],
               "theta_topological": ("theta1", np.pi * np.linspace(0.005, 0.22, 45)),
               "theta_trivial": ("theta1", np.pi * np.linspace(0.28, 0.5, 45))},
        {"content": "e(cooling) - e(adiabatic) of Fig. 1 and e(cooling) - e(QAOA) of Fig. 2, read from the colors"}))


if __name__ == "__main__":
    source = Path(sys.argv[1])
    rows = [row for panel in PANELS for row in read(*panel, source)]
    write_rows(OUTPUT, rows)
    read_maps(source)
    print(f"{len(rows)} points of {len(PANELS)} panels")
