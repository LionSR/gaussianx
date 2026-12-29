r"""Read Figs. 2, 3 and 4(a) of `arXiv:1512.07238` from the files in its TeX source.

    curl -L https://arxiv.org/e-print/1512.07238 | tar -xz -C <source>
    python benchmarks/boson_impurity_bound/digitize_1512_07238.py <source>

Writes `data/published.csv` with the corners of the lines and with the symbols. Needs the `digitize` extra.
"""

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, strokes

DATA = Path(__file__).resolve().parent / "data"

LINES = {"black": (0, 0, 0), "blue": (0, 0, 1), "red": (1, 0, 0), "green": (0, 2 / 3, 0)}
# Outlines of the squares, circles, triangles and pentagons
SYMBOLS = {"black": (0, 0, 0), "blue": (0, 0, 2 / 3), "red": (2 / 3, 0, 0), "green": (0, 2 / 3, 0)}


class Panel(NamedTuple):
    file: str
    frame: tuple[float, float, float, float]  # left, right, top and bottom edge on the page
    axes: Axes  # with exponents of ten, except for the numbers N in Fig. 4
    curves: dict[str, tuple[str, int | None, float]]  # quantity, N and Delta by color


OMEGA = (np.log10(0.02), 0)
PATHS = {"black": 0.0, "blue": -0.2, "red": 0.2}
NUMBERS = dict(zip(LINES, (2, 3, 4, 5), strict=True))
PANELS = {
    "2a": Panel("fig2v3.pdf", (64.1, 312.1, 0, 153.9), Axes((77.582, 307.129), (0.375, 153.648), OMEGA, (0, -4)),
                {color: ("binding_energy", 3, Delta) for color, Delta in PATHS.items()}),
    "2b": Panel("fig2v3.pdf", (64.1, 312.1, 153.9, 308), Axes((77.633, 307.18), (154.215, 307.488), OMEGA, (0, -4)),
                {color: ("binding_energy", 4, Delta) for color, Delta in PATHS.items()}),
    "3a": Panel("fig3v2.pdf", (41.7, 289.7, 0, 158.8),
                Axes((55.164, 284.711), (5.406, 123.219), OMEGA, (np.log10(50), np.log10(5))),
                {color: ("xi_g", N, 0.0) for color, N in NUMBERS.items()}),
    "3b": Panel("fig3v2.pdf", (41.7, 289.7, 158.8, 313),
                Axes((55.176, 284.723), (158.906, 251.672), OMEGA, (np.log10(50), 1)),
                {color: ("xi_e", N, 0.0) for color, N in NUMBERS.items()}),
    "4a": Panel("fig4v3.pdf", (59.9, 307.9, 0, 163), Axes((64.832, 302.914), (35.418, 149.195), (2, 5), (0, -3)),
                {"black": ("p_plus", None, 0.0), "blue": ("p_minus", None, 0.0), "red": ("p_rest", None, 0.0)}),
}  # fmt: skip


def inside(points: np.ndarray, frame: tuple[float, float, float, float]) -> np.ndarray:
    left, right, top, bottom = frame
    return (points > [left, top]).all(axis=1) & (points < [right, bottom]).all(axis=1)


def centre(symbol: np.ndarray) -> np.ndarray:
    """Point for which a symbol stands: the mean of its corners, for a triangle the middle of its height."""
    corners = np.unique(symbol.round(4), axis=0)
    return (corners.min(axis=0) + corners.max(axis=0)) / 2 if len(corners) == 3 else corners.mean(axis=0)


def coupling(position: float) -> float:
    """Coupling of a symbol, a multiple of 0.005 up to 0.1 and of 0.05 above."""
    step = 0.005 if position < 0.125 else 0.05
    return round(step * round(position / step), 3)


def read(source: Path) -> Iterator[tuple]:
    """Rows of the table."""
    for figure, (file, frame, axes, curves) in PANELS.items():
        lines, symbols = strokes(source / file, LINES), strokes(source / file, SYMBOLS)
        for color, (quantity, N, Delta) in curves.items():
            for line in lines[color]:
                if len(line) > 300 and inside(line, frame).any():
                    for Omega, value in 10 ** axes.values(line[inside(line, frame)]):
                        yield figure, quantity, N, Delta, "line", Omega, value
            small = [path for path in symbols[color] if ((np.ptp(path, axis=0) > 4) & (np.ptp(path, axis=0) < 8)).all()]
            points = np.array([centre(path) for path in small])
            points = axes.values(points[inside(points, frame)])
            if figure == "3a":
                points = points[:-1]  # the legend
            for x, exponent in points:
                where = (round(x), Delta, "symbol", 0.5) if N is None else (N, Delta, "symbol", coupling(10**x))
                yield figure, quantity, *where, 10**exponent


if __name__ == "__main__":
    columns = ["figure", "quantity", "N", "Delta", "kind", "Omega", "value"]
    table = pd.DataFrame(read(Path(sys.argv[1])), columns=columns)
    write_rows(DATA / "published.csv", table.round({"Omega": 6, "value": 8}))
