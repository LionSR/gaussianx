r"""Read Figs. 1 to 3 of `arXiv:1912.11907` from the vector graphics in its TeX source.

    curl -L https://arxiv.org/e-print/1912.11907v1 | tar -xz -C <source>
    python benchmarks/holstein/digitize_1912_11907.py <source>

Writes `data/published.csv` and `data/published_maps.csv`. Needs the `digitize` extra.
"""

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, strokes

DATA = Path(__file__).resolve().parent / "data"

COLORS = {
    "blue": (0, 0.4392, 0.7412),
    "orange": (0.851, 0.3176, 0.0902),
    "red": (1, 0, 0),
    "green": (0, 0.4902, 0),
    "black": (0, 0, 0),
}
MARKER = 5  # vertices of a circle, whose first one comes again at the end


class Panel(NamedTuple):
    """The axes of a panel, and the color and the number of vertices of every curve."""

    file: str
    axes: Axes  # places of the frame lines on the page
    grid: tuple[float, float]  # spacing of the plotted values in both directions, 0 for the computed ones
    curves: dict[str, list[tuple[str, int]]]


PANELS = {
    "1a": Panel(
        "fig0.pdf", Axes((47.106, 278.61), (214.078, 20.801), (3, 6), (0, 2)), (0.01, 0.001),
        {"phase separation": [("blue", 8), ("blue", 14)], "pairing": [("red", 29)]},
    ),
    "1a inset": Panel(
        "fig0.pdf", Axes((74.488, 169.539), (128.59, 47.848), (-6.2, -3.8), (0, 1)), (0, 0.01),
        {
            "stable": [("blue", 40)], "half filling": [("blue", 2)],
            "unstable, nu < 1/2": [("orange", 11)], "unstable, nu >= 1/2": [("red", 12)],
        },
    ),
    "2a": Panel(
        "fig1.pdf", Axes((48.789, 269.473), (192.457, 19.817), (0, 0.301), (0, 0.4)), (0.005, 0),
        {"flow": [("orange", MARKER)], "mean field": [("black", 43)]},
    ),
    "2a inset": Panel(
        "fig1.pdf", Axes((62.071, 171.899), (179.621, 88.762), (0, 0.05), (0, 0.4)), (1e-4, 0),
        {"1e-8": [("black", 118)], "1e-12": [("blue", 54)]},
    ),
    "2b": Panel(
        "fig1.pdf", Axes((347.789, 568.672), (192.828, 17.344), (0, 0.301), (-1.701, -1.63)), (0.005, 0),
        {"flow": [("red", MARKER)], "mean field": [("black", 55)]},
    ),
    "2b inset": Panel(
        "fig1.pdf", Axes((374.508, 484.379), (178.602, 75.125), (0, 0.05), (-1.64, -1.62)), (1e-4, 0),
        {"1e-8": [("black", 299)], "1e-12": [("blue", 306)]},
    ),
    "3a": Panel(
        "fig2.pdf", Axes((32.226, 255.332), (213.051, 19.535), (0, 1.2), (0.002, 2)), (0.01, 0),
        {
            "Delta_0 4.3": [("red", 56)], "Delta_0 4.7": [("blue", 84)], "Delta_0 5": [("green", 93)],
            "Delta_pi 4.3": [("orange", 53)], "Delta_pi 4.7": [("blue", 82)], "Delta_pi 5": [("green", 86)],
        },
    ),
    "3b": Panel(
        "fig2.pdf", Axes((352.676, 577.457), (209.121, 19.113), (0, 1.1), (-0.05, 0.04)), (0.01, 0),
        {"4.3": [("red", 93)], "4.7": [("blue", 99)], "5": [("green", 103)]},
    ),
    "3c": Panel(
        "fig2.pdf", Axes((34.196, 256.899), (450.617, 259.645), (0, 1), (-1, 2)), (0.01, 0),
        {"Delta_0": [("blue", 101)], "Delta_pi": [("blue", 30)]},
    ),
    "3d f_s": Panel(
        "fig2.pdf", Axes((352.785, 576.871), (447.098, 257.379), (0, 1), (-0.6, 0.02)), (0.01, 0),
        {"f_s": [("blue", 101)]},
    ),
    "3d mu": Panel(
        "fig2.pdf", Axes((352.785, 576.871), (447.098, 257.379), (0, 1), (-6.4, -3.6)), (0.01, 0),
        {"mu": [("orange", 101)]},
    ),
}  # fmt: skip

SITES = 20  # of a row in Fig. 1(b), whose axes go from the first one to the last one
MAPS = {  # frame lines and the colors between the contour levels, from the lowest values to the highest ones
    "density 0.56": ((325.738, 440.203), (121.953, 18.633), "3a23a6 4261fa 19a8de 4aca82 eeb833 f8fa11"),
    "density 0.6": ((442.785, 557.59), (122.098, 18.703), "3a23a6 4261fa 19a8de 4aca82 eeb833 f8fa11"),
    "pair 0.56": (
        (326.203, 439.832), (225.32, 125.039), "3a23a6 454af0 307afa 1ea3e1 17bdb3 61ca6e cfbd26 facf2e f8fa11"
    ),
    "pair 0.6": ((443.039, 557.551), (225.375, 125.094), "3a23a6 4557f5 2694eb 17bdb3 7fca57 fdbd3a f8fa11"),
}  # fmt: skip


def curves(source: Path) -> Iterator[pd.DataFrame]:
    """Vertices of the lines, which leave out points on straight parts, and the middles of the circles in Fig. 2."""
    for name, panel in PANELS.items():
        paths = strokes(source / panel.file, COLORS)
        for curve, pieces in panel.curves.items():
            points = []
            for color, vertices in pieces:
                found = [path for path in paths[color] if len(path) == vertices]
                if vertices == MARKER:
                    found = [path[:-1].mean(axis=0, keepdims=True) for path in found]
                points += [path for path in found if panel.axes.hold(path)]
            values = panel.axes.values(np.concatenate(points))
            for i, step in enumerate(panel.grid):
                if step:
                    number = values[:, i] / step
                    whole = np.round(number) + 0.0
                    values[:, i] = step * whole
                    values = values[np.abs(number - whole) < 0.04]  # The frame cuts a line between two points.
            yield pd.DataFrame({"panel": name, "curve": curve, "x": values[:, 0], "y": values[:, 1]})


def site_values(figure: Path, axes: Axes, colors: str) -> np.ndarray:
    """Values on the sites `[x, y]` of a map, from 0 at the lowest one to 1 at the highest one, or NaN.

    Contour lines cross the bonds between neighboring sites where the linear interpolation between the two values
    reaches a level. Every vertex of a line is such a place, and we solve the equations of all vertices by least
    squares. They do not determine sites whose bonds no line crosses. One color per level begins at the lowest value,
    and the levels have equal distances up to the highest value.
    """
    bands = {str(k): np.divide(list(bytes.fromhex(color)), 255) for k, color in enumerate(colors.split())}
    paths = strokes(figure, {"line": COLORS["black"]} | bands, fills=True)
    paths = {name: [axes.values(path) for path in found if axes.hold(path)] for name, found in paths.items()}
    # A line at level k has the colors k - 1 and k on its two sides.
    nearest = [cKDTree(np.concatenate(paths[band])) for band in bands]
    points, levels = [], []
    for line in paths["line"]:
        touched = np.array([tree.query(line)[0] < 0.02 for tree in nearest])
        points.append(line)
        levels.append(np.full(len(line), 1 + np.argmax(np.sum(touched[:-1] & touched[1:], axis=1))))
    points, levels = np.concatenate(points), np.concatenate(levels)
    on_row = np.abs(points - points.round()) < 4e-3
    points = np.where(on_row, points.round(), points)[on_row.any(axis=1)]
    weights = (1 - np.abs(points[..., None] - np.arange(1, SITES + 1))).clip(0)
    equations = np.einsum("ni,nj->nij", weights[:, 0], weights[:, 1]).reshape(len(points), -1)
    U, s, V = np.linalg.svd(equations, full_matrices=False)
    U, s, V = U[:, s > 0.01], s[s > 0.01], V[s > 0.01]
    values = V.T @ (U.T @ levels[on_row.any(axis=1)] / s) / len(bands)
    values[np.sum(V**2, axis=0) < 0.999] = np.nan
    return values.reshape(SITES, SITES)


def maps(source: Path) -> pd.DataFrame:
    """The values that the contour lines of Fig. 1(b) determine, one row for each filling and site."""
    x, y = np.indices((SITES, SITES)).reshape(2, -1) + 1
    tables = []
    for filling in ("0.56", "0.6"):
        columns = {}
        for quantity in ("density", "pair"):
            left_right, bottom_top, colors = MAPS[f"{quantity} {filling}"]
            axes = Axes(left_right, bottom_top, (1, SITES), (1, SITES))
            columns[quantity] = site_values(source / "fig0.pdf", axes, colors).ravel()
        tables.append(pd.DataFrame({"filling": filling, "x": x, "y": y} | columns))
    return pd.concat(tables)


if __name__ == "__main__":
    source = Path(sys.argv[1])
    write_rows(DATA / "published.csv", pd.concat(curves(source)), float_format="%.6g")
    write_rows(DATA / "published_maps.csv", maps(source).round(4))
