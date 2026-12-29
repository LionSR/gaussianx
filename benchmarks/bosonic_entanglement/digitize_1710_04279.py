r"""Read Figs. 1 to 7 of `arXiv:1710.04279` from the files in its TeX source.

    curl -L https://arxiv.org/e-print/1710.04279v2 | tar -xz -C <source>
    python benchmarks/bosonic_entanglement/digitize_1710_04279.py <source>

Writes `data/published.csv`. Needs the `digitize` extra.
"""

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, glyphs, strokes

DATA = Path(__file__).resolve().parent / "data"

BLUE, RED, GOLD, GRAY = (0.365, 0.428, 0.758), (0.9, 0.36, 0.054), (0.945, 0.594, 0), (0.5, 0.5, 0.5)
NAVY, RUST, BROWN = (0.244, 0.285, 0.506), (0.6, 0.24, 0.036), (0.63, 0.396, 0)
MARKERS = "◆●■"  # drawn in NAVY, RUST and BROWN


class Panel(NamedTuple):
    axes: Axes  # corners of the frame
    curves: tuple[str, ...]  # drawn with the markers, or in Fig. 5 as dotted lines of the same colors
    step: float  # between the times of these curves
    lines: tuple[str, ...] = ("Gaussian",)  # drawn in GRAY, or in BLUE, RED and GOLD
    logarithmic: bool = False


def panel(part: str, last: float, entropies: tuple[float, float], curves: str, step: float, lines: int = 1) -> Panel:
    """Part "a" of a figure is above part "b". Axes that end after the time 8 are logarithmic and start at 1."""
    logarithmic, names = last > 8, tuple(curves.split())
    times = (0, np.log(last) if logarithmic else last)
    axes = Axes((36, 327.602), (37, 158.5) if part == "a" else (159, 280.5), times, entropies)
    gaussian = ("Gaussian",) if lines == 1 else tuple(f"Gaussian {name}" for name in names)
    return Panel(axes, names, step, gaussian, logarithmic)


PANELS = {
    "1a": panel("a", 8, (16, -1), "1.5 1.0 0.5", 0.1, lines=3),
    "1b": panel("b", 8, (16, -1), "1.5 1.0 0.5", 0.1, lines=3),
    "2a": panel("a", 2.5, (13, -1), "50 10 1", 0.05, lines=3),
    "2b": panel("b", 20, (13, 1), "50 10 1", 1, lines=3),
    "3a": panel("a", 2.5, (11, 3), "25000 10000 5000", 0.05),
    "3b": panel("b", 20, (11.5, 5.5), "25000 10000 5000", 1),
    "4a": panel("a", 5, (11, -1), "20000 10000 1000", 0.1),
    "4b": panel("b", 50, (9, 1), "10000 3000 500", 1),
    "5a": panel("a", 6, (14, -1), "1e-4 1e-3 1e-2", 0.1),
    "5b": panel("b", 250, (11.5, 1), "1e-6 1e-5 1e-4", 1),
    "6a": panel("a", 5, (18, -1), "50 10 1", 0.1, lines=3),
    "6b": panel("b", 50, (15, 1), "50 10 1", 1, lines=3),
    "7a": panel("a", 5, (18, 3), "20000 10000 3000", 0.1),
    "7b": panel("b", 50, (15, 5), "30000 20000 5000", 1),
}
INSETS = {  # over the exponent of U
    "5a inset": Axes((59.328, 157.715), (43.074, 92.27), (-4, -1), (10.1, 1.9)),
    "5b inset": Axes((59.328, 157.715), (165.074, 214.27), (-6, -3), (8.1, 3.9)),
}


def drawn(source: Path) -> Iterator[pd.DataFrame]:
    """One table per curve with the points of its line or markers."""
    for name, (axes, curves, step, lines, logarithmic) in PANELS.items():
        file = source / f"figure{name[0]}.pdf"
        colors = dict(zip(lines, (GRAY,) if len(lines) == 1 else (BLUE, RED, GOLD), strict=True))
        colors |= dict(zip(curves, (NAVY, RUST, BROWN), strict=True))
        points = {}
        for curve, paths in strokes(file, colors).items():
            for path in paths:
                if len(path) > 4 and axes.hold(path):  # not a line in a legend or in an inset
                    points[curve] = path
        for curve, rows in zip(curves, glyphs(file, MARKERS).values(), strict=True):
            # The data point is 2 points above the base line, as the values S(0) = 0 show. Markers in legends are
            # larger.
            marks = rows[(rows[:, 2] < 7) & (np.abs(rows[:, 1] - 2 - np.mean(axes.y)) < 61), :2] - [0, 2]
            if len(marks):
                points[curve] = marks
        for curve, positions in points.items():
            t, entropy = axes.values(positions).T
            t = np.exp(t) if logarithmic else t
            if curve in curves:
                known = step * np.rint(t / step)
                if np.abs(t - known).max() > 0.05 * step:
                    raise ValueError(f"Fig. {name}, {curve}: the times are no multiples of {step}.")
                t = known
            yield pd.DataFrame({"panel": name, "curve": curve, "x": t, "y": entropy})


def maxima(source: Path) -> Iterator[pd.DataFrame]:
    """The insets of Fig. 5: the first maximum of the entropy for four interactions."""
    for name, axes in INSETS.items():
        (path,) = (p for p in strokes(source / "figure5.pdf", {"line": GRAY})["line"] if len(p) == 4 and axes.hold(p))
        exponent, entropy = axes.values(path).T
        yield pd.DataFrame({"panel": name, "curve": "maximum", "x": 10 ** np.rint(exponent), "y": entropy})


if __name__ == "__main__":
    table = pd.concat([*drawn(Path(sys.argv[1])), *maxima(Path(sys.argv[1]))]).round(6)
    # Adding zero removes the sign of -0.0.
    write_rows(DATA / "published.csv", table.assign(x=table["x"] + 0.0, y=table["y"] + 0.0))
