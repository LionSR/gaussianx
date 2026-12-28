"""Read the published curves of three papers on Gaussian fermionic PEPS from the figure files of their sources.

    python benchmarks/gfpeps/digitize_gfpeps.py SOURCE_0904 SOURCE_1308 SOURCE_1405

The three folders hold the unpacked sources of arXiv:0904.4667v2 (https://arxiv.org/e-print/0904.4667v2),
arXiv:1308.0316v1, whose vector figures have the curves that version 3 shows as bitmaps, and arXiv:1405.0447v2.
Writes published.csv with the values on the printed axes. Needs the `digitize` extra and Ghostscript.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate, embedded_images, strokes

PI = np.pi
COLORS = {"blue": (0, 0, 1), "green": (0, 1, 0), "red": (1, 0, 0), "black": (0,)}


def log_axis(positions, exponents):
    exponent = calibrate(positions, exponents)
    return lambda position: 10 ** exponent(position)


def markers(paths):
    """Centers of markers that are drawn with one path each."""
    return np.array([np.unique(path, axis=0).mean(axis=0) for path in paths]).T


def crosses(lines, count=None):
    """Centers of the first markers among these lines, of which each upright cross takes two."""
    pairs = zip(lines[::2], lines[1::2])
    return markers([np.concatenate(pair) for pair in pairs][:count])


def kraus(source: Path):
    """Fig. 3(b) of arXiv:0904.4667: symbols and lines of the panels p and q."""
    colors = {"red": (0.9, 0, 0.1), "green": (0, 0.7, 0.3), "dark green": (0, 0.6, 0.4), "blue": (0, 0.2, 0.8)}
    paths = [
        (color.removeprefix("dark "), path)
        for color, group in strokes(source / "Corr.pdf", colors).items()
        for path in group
    ]
    x = log_axis((54.583, 207.417), (0, 2))
    for panel, upper, y in (
        ("p", True, log_axis((42.833, 118.417), (-3, -9))),
        ("q", False, log_axis((168.5, 244.083), (-3, -9))),
    ):
        for color, direction in (("red", "1"), ("green", "n1+1" if upper else "n1"), ("blue", "2n1")):
            drawn = [path for name, path in paths if name == color and (path[:, 1].mean() < 130.7) == upper]
            symbols = markers(path for path in drawn if np.ptp(path[:, 0]) < 8)
            pieces = [path for path in drawn if np.ptp(path[:, 0]) > 8 and len(path) > 2]  # not the legend
            for kind, points in (("symbols", symbols), ("line", np.unique(np.concatenate(pieces), axis=0).T)):
                yield "0904 3b", f"{panel} n2={direction} {kind}", x(points[0]), y(points[1])


def wahl_2013(source: Path):
    """Figs. 2 and 3 of arXiv:1308.0316v3 from the figures `Fig2Final` and `Fig4Final` of version 1."""
    cmyk = {"blue": (0.99, 0.96, 0, 0), "red": (0, 0.99, 0.95, 0), "green": (0.91, 0.16, 1, 0)}
    found = strokes(source / "Fig2Final.eps", cmyk)
    x, y = log_axis((80.979, 132.333), (0, np.log10(2))), log_axis((320.354, 208.175), (0, 2))
    for curve, color in (("axis", "blue"), ("diag", "green")):
        # The stars are drawn as 250 upright crosses followed by 250 diagonal ones, and then those of the inset.
        points = crosses(found[color], 250)
        yield "1308 2", curve, x(points[0]), y(points[1])
    # The inset of version 1 is Fig. 3(a) of version 3.
    y = log_axis((240.04, 361.29), (0, -4))
    for curve, color in (("distance", "blue"), ("entropy", "red"), ("Hall error", "green")):
        (path,) = [path for path in found[color] if len(path) == 4]
        yield "1308 3a", curve, np.array([2, 4, 6, 8]), y(path[:, 1])

    found = strokes(source / "Fig4Final.eps", {"blue": (0, 0, 1), "green": (0, 0.5, 0)})
    entropy = calibrate((63.667, 180.75), (0, 1))
    hall, free = calibrate((26.833, 148.833), (1, 0)), calibrate((196.333, 318.333), (0.05, 0))
    e_S, energy = calibrate((286.75, 435.75), (-1, 1)), calibrate((26.833, 318.333), (0.07, 0))
    thermal = [path.T for path in found["blue"] if path[:, 0].mean() < 250]
    exact, error = sorted(thermal, key=lambda path: path[1].mean())
    (state,) = [path.T for path in found["green"] if path[:, 0].mean() < 250]
    yield "1308 3b", "exact", entropy(exact[0]), hall(exact[1])
    yield "1308 3b", "state", entropy(state[0]), hall(state[1])
    yield "1308 3c", "state", entropy(error[0]), free(error[1])
    for chern, points in (
        (0, crosses([path for path in found["green"] if path[:, 0].mean() > 250 and len(path) == 2])),
        (-1, markers(path for path in found["blue"] if path[:, 0].mean() > 250 and len(path) == 5)),
    ):
        yield "1308 3d", f"C={chern}", e_S(points[0]), energy(points[1])


def wahl_2014(source: Path):
    """Figs. 2, 5, 7 to 10, 12 and 13 of arXiv:1405.0447."""
    # Fig. 2 is a bitmap. Only markers that touch no other one are read.
    (image,) = embedded_images(source / "corr_decay.eps")
    red, green, blue = np.moveaxis(image, -1, 0)
    x, y = log_axis((1527, 2435), (1, 2)), log_axis((432, 1376), (6, 2))
    for curve, mask in (
        ("axis", (blue > 150) & (red < 120) & (green < 120)),
        ("diag", (green > 90) & (red < 100) & (blue < 100)),
    ):
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
        boxes = [box for box in ndimage.find_objects(labels) if all(s.stop - s.start == 26 for s in box)]
        row, column = np.array([[(s.start + s.stop - 1) / 2 for s in box] for box in boxes]).T
        yield "1405 2", curve, x(column), y(row)

    x, y = calibrate((110.75, 771), (0, 100)), calibrate((87.833, 496.667), (1.35, 1.15))
    points = markers(strokes(source / "gap.eps", COLORS)["blue"])
    yield "1405 5", "samples", 10 * np.rint(x(points[0]) / 10), y(points[1])

    thirds = {"blue": "1/4", "green": "1/2", "red": "3/4"}
    lengths = {"black": "N=1", "green": "N=3", "red": "N=8", "blue": "N=100"}
    for figure, name, x, y, curves in (
        ("7", "chi1_div2", ((97.989, 633.645), (0, 2 * PI)), ((35.001, 425.523), (10, -10)), thirds),
        ("8", "chi00", ((95.202, 633.983), (-PI, PI)), ((77.457, 399.884), (4, -4)), thirds),
        ("12 top", "chi1_div", ((109.515, 633.73), (-PI, PI)), ((33.057, 384.254), (10, -10)), thirds),
        ("12 middle", "convergence3", ((108.684, 633.983), (-PI, PI)), ((65.442, 337.151), (1, -1)), lengths),
        ("12 bottom", "decay_spec2", ((103.807, 634.141), (-PI, PI)), ((67.741, 401.511), (1, 0)), lengths),
        ("13", "chi2", ((119.705, 832.713), (-PI, PI)), ((38.893, 465.735), (10, -10)), {"blue": "-1", "red": "1"}),
    ):
        found = strokes(source / f"{name}.eps", COLORS)
        for color, curve in curves.items():
            points = np.concatenate([path for path in found[color] if len(path) > 2])  # not the legend
            points = points[np.argsort(points[:, 0], kind="stable")]
            yield f"1405 {figure}", curve, calibrate(*x)(points[:, 0]), calibrate(*y)(points[:, 1])

    x, y = calibrate((91.041, 633.413), (0, 12)), calibrate((35.355, 417.469), (8, -1))
    found = strokes(source / "entropy2.eps", COLORS)
    for curve, points in (
        ("S_vN", crosses(found["blue"], 6)),
        ("S_0", markers(path for path in found["red"] if len(path) == 4)),
    ):
        yield "1405 9", curve, x(points[0]), y(points[1])

    x, y = log_axis((69.383, 289.7), (0, 2)), log_axis((52.614, 228.105), (4, 2))
    lines = strokes(source / "Ham2.eps", COLORS)["blue"]
    points = crosses(lines[: len(lines) // 2])  # the other half are the diagonal crosses of the same stars
    yield "1405 10", "hopping", x(points[0]), y(points[1])


if __name__ == "__main__":
    readers = zip((kraus, wahl_2013, wahl_2014), map(Path, sys.argv[1:]), strict=True)
    tables = [
        pd.DataFrame({"figure": figure, "curve": curve, "x": x, "y": y})
        for reader, source in readers
        for figure, curve, x, y in reader(source)
    ]
    write_rows(Path(__file__).with_name("published.csv"), pd.concat(tables), float_format="%.5g")
