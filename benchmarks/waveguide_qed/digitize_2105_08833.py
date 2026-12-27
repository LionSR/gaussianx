r"""Read the published values of `arXiv:2105.08833` from the figures in its TeX source.

    curl -L https://arxiv.org/e-print/2105.08833v5 | tar -xz -C <source>
    python benchmarks/waveguide_qed/digitize_2105_08833.py <source>

Writes `data/published.csv`. The plots are bitmaps with a transparent background, except for the curve of Fig. 9. Every
axis is calibrated on labelled ticks. Needs the `digitize` extra.
"""

import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pdfplumber
from pdfminer.pdftypes import resolve1
from scipy import ndimage

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate, centres, dominant


def pictures(pdf: Path) -> list[np.ndarray]:
    """The bitmaps of a figure on a white page."""
    found = []
    with pdfplumber.open(pdf) as document:
        for image in document.pages[0].images:
            color, (width, height) = image["stream"], image["srcsize"]
            layers = (color, resolve1(color.attrs["SMask"]))
            rgb, opacity = (np.frombuffer(x.get_data(), np.uint8).reshape(height, width, -1) for x in layers)
            found.append(255 + (rgb.astype(float) - 255) * (opacity / 255))
    return found


def strokes(ink: np.ndarray, count: int = 1, step: int = 25, first: int = 20, last: int | None = None) -> np.ndarray:
    """Column and rows, from the top, of `count` lines in every `step`-th of the columns that show all of them."""
    found = [(column, *centres(ink[:, column])) for column in range(first, last or ink.shape[1] - 20)]
    return np.array([rows for rows in found if len(rows) == count + 1][::step]).T


def circles(ink: np.ndarray, size: int = 34) -> np.ndarray:
    """Columns and rows of the centres of the open circles of this size that do not overlap with others."""
    boxes = np.array(
        [
            (column.start, column.stop - 1, row.start, row.stop - 1)
            for row, column in ndimage.find_objects(ndimage.label(ndimage.binary_fill_holes(ink))[0])
        ]
    )
    left, right, top, bottom = boxes.T
    single = (np.abs(bottom - top + 1 - size) <= 3) & (right - left + 1 >= size - 3)
    return np.array([left + right, top + bottom])[:, single] / 2


def logarithmic(positions: Sequence[float], values: Sequence[float]) -> Callable:
    exponent = calibrate(positions, np.log(values))
    return lambda position: np.exp(exponent(position))


def main(source: Path) -> None:
    rows = []

    def add(figure: str, curve: str, x: np.ndarray, y: np.ndarray) -> None:
        rows.append(pd.DataFrame({"figure": figure, "curve": curve, "x": x, "y": y}))

    displacement, photons, frequency = pictures(source / "fig_xi.pdf")
    g = logarithmic((965.5, 1919.5), (1, 10))
    # The dashed lines are read where all of them have a dash. In panel (a) the lines of the ranks 35 and 39 touch each
    # other, so they are left out. In panel (b) the line of rank 39 ends before the others.
    ranks = (5, 10, 15, 20, 25, 30, 35, 39)
    for figure, image, value, parts in (
        ("2a", frequency, logarithmic((309.5, 722.1), (10, 1)), [(7, 50, 20, 2380)]),
        ("2b", displacement, logarithmic((305.5, 718.0), (0.1, 0.01)), [(8, 10, 20, 600), (7, 10, 720, 1240)]),
    ):
        column, row = strokes(dominant(image, "red", 40))
        add(figure, "rank 0", g(column), value(row))
        for count, step, first, last in parts:
            column, *found = strokes(dominant(image, "blue", 40), count, step, first, last)
            for rank, row in zip(ranks[:6] if figure == "2a" else ranks, found, strict=False):
                add(figure, f"rank {rank}", g(column), value(row))
    g, number = logarithmic((969.5, 1919.5), (1, 10)), logarithmic((19.5, 184.5), (10, 1))
    for color, frame in (("red", "dressed"), ("blue", "coulomb")):
        column, excited, ground = strokes(dominant(photons, color, 40), 2, last=1200)
        add("2c", f"{frame}_excited", g(column), number(excited))
        add("2c", f"{frame}_ground", g(column), number(ground))

    _, *close = pictures(source / "fig_sp.pdf")
    levels = (1.05, 1.0, 0.95, 0.9)
    for figure, image, g, energy in (
        ("3a", close[0], logarithmic((18.5, 769.5, 1452.5, 2081.5), (1, 1.1, 1.2, 1.3)), (234, 459, 700.5, 954.5)),
        ("3b", close[1], logarithmic((302.5, 861, 1390.5, 1894.5), (1.8, 1.9, 2, 2.1)), (247.5, 481.5, 726.5, 984.5)),
    ):
        ink, energy = dominant(image, "blue", 60), logarithmic(energy, levels)
        for column in range(100, 2350, 125):
            row = centres(ink[:, column])
            add(figure, "levels", np.full(len(row), g(column)), energy(row))

    g = logarithmic((23.5, 707.5, 1390.5, 2078.5), (0.01, 0.1, 1, 10))
    for figure, image, ends in zip(("4a", "4b"), pictures(source / "fig_veff.pdf"), ((15.5, 1181.5), (24.5, 1189.5))):
        column, row = strokes(dominant(image, "blue", 40))
        add(figure, "barrier", g(column), calibrate(ends, (0.5, 0))(row))

    above, below = pictures(source / "fig_rwa_rev.pdf")
    for figure, image, g, energy in (
        ("5a", above, logarithmic((18.5, 2380.5), (0.1, 5)), logarithmic((18.5, 746.5, 1476.5), (1, 0.1, 0.01))),
        ("5b", below, logarithmic((10, 990.5, 1969.5), (0.1, 1, 10)), logarithmic((322, 1138.5), (1e-2, 1e-8))),
    ):
        column, row = strokes(dominant(image, "blue", 40))
        add(figure, "exact", g(column), energy(row))
        column, row = circles(dominant(image, "green", 40), 50)
        add(figure, "rotating_wave" if figure == "5a" else "rabi", g(column), energy(row))
    column, row = strokes(dominant(above, "red", 40))
    g, energy = logarithmic((18.5, 2380.5), (0.1, 5)), logarithmic((18.5, 746.5, 1476.5), (1, 0.1, 0.01))
    add("5a", "coulomb", g(column), energy(row))

    plots = pictures(source / "fig_quench.pdf")
    for name, trace, end, ticks, values, weights, energies, tens in (
        ("a", plots[5], 20, (14.5, 1206.5), (0.8, 0.2), plots[0], (151.5, 1460), (64, 622.5, 1180.5)),
        ("b", plots[6], 50, (18.5, 1210.5), (1, 0.5), plots[7], (64.5, 1844), (31.5, 905.5)),
        ("c", plots[8], 100, (218.5, 1056), (1.18, 1.14), plots[11], (60, 1760), (11, 906.5)),
    ):
        column, row = strokes(dominant(trace, "blue", 40), step=5)
        add(f"6, trace {name}", "photons", calibrate((19, 2398.5), (0, end))(column), calibrate(ticks, values)(row))
        column, row = circles(dominant(weights, "red", 40))
        weight = logarithmic(tens, 10.0 ** (-2 * np.arange(len(tens))))
        add(f"6, weights {name}", "weight", calibrate(energies, (0, 1))(column), weight(row))

    coupling, mass = pictures(source / "fig_G12.pdf")
    for figure, image, distance, value in (
        ("7a", coupling, calibrate((23.5, 2398.5), (0, 5)), calibrate((22.5, 1210.5), (0.1, -0.5))),
        ("7b", mass, calibrate((31.5, 2394), (0, 5)), logarithmic((76, 538.5, 1206.5), (50, 10, 1))),
    ):
        red, green, blue = np.moveaxis(image, -1, 0)
        inks = {
            "g0.5": dominant(image, "blue", 40),
            "g2": np.minimum(green, blue) - red > 40,
            "g5": np.minimum(red, green) - blue > 60,
        }
        for curve, ink in inks.items():
            column, row = strokes(ink)
            add(figure, curve, distance(column), value(row))

    with pdfplumber.open(source / "fig_frg.pdf") as document:
        x, y = np.array(document.pages[0].curves[0]["pts"]).T
    eta, inverse_barrier = calibrate((53.6, 291.68), (0, 1))(x), calibrate((268.58, 26.66), (0, 200))(y)
    for curve, part in (("eta up to 1", eta < 1.01), ("eta above 1", eta > 1.01)):
        add("9", curve, eta[part], inverse_barrier[part])

    panels = {  # pixel rows of two ticks and their values, in the order of the bitmaps
        1.0: ((172.5, 1064.5), (1, 0.4)),
        0.1: ((22.5, 1043.5), (1.1, 0.8)),
        0.5: ((260.5, 1214.5), (1, 0.6)),
        5.0: ((143.5, 1093.5), (0.8, 0)),
        10.0: ((143.5, 1093.5), (0.4, 0)),
        50.0: ((231.5, 1022.5), (0.08, 0)),
    }
    for (coupling, ticks), image in zip(panels.items(), pictures(source / "fig_nc.pdf"), strict=True):
        column, row = circles(dominant(image, "red", 40))
        add("10", f"g = {coupling:g}", np.abs(np.rint((column - 77) / 517)), calibrate(*ticks)(row))

    table = pd.concat(rows)
    table[["x", "y"]] = table[["x", "y"]].map(lambda value: float(f"{value:.5g}"))
    write_rows(Path(__file__).with_name("data") / "published.csv", table)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
