r"""Read Figs. 2 to 4 of `arXiv:2404.14148` from the bitmaps in its TeX source.

    curl -L https://arxiv.org/e-print/2404.14148v1 | tar -xz -C <source>
    python benchmarks/cavity_kondo/digitize_2404_14148.py <source>

Writes `data/published.csv`. Needs the `digitize` extra.
"""

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import (
    Axes,
    embedded_images,
    ink,
    line_crossings,
    polyline_distance,
    resemblance,
)

DATA = Path(__file__).resolve().parent / "data"

COLORS = (0, 114, 189), (217, 83, 25), (237, 177, 32), (126, 47, 142)  # of the curves of every panel, in this order
ETA = np.r_[0.1:1.01:0.1, 1.2:3.01:0.2].round(2)
FINE = np.r_[0.05:0.51:0.05, 0.6:1.01:0.1, 1.2, 1.4, 1.6].round(2)
CIRCLE = np.linspace(0, 2 * np.pi, 40, endpoint=False)
CORNERS = {  # of the open markers, in pixels to the right of and below the data point
    "s": [(-5, -5), (5, -5), (5, 5), (-5, 5)],
    "o": 6.3 * np.stack([np.cos(CIRCLE), np.sin(CIRCLE)], axis=-1),
    "^": [(0, -8.9), (7.2, 3.7), (-7.2, 3.7)],
    "v": [(0, 8.9), (7.2, -3.7), (-7.2, -3.7)],
    "d": [(0, -8.3), (6, 0), (0, 8.3), (-6, 0)],
}


class Panel(NamedTuple):
    """A bitmap with the axes, the legend and the curves of one panel."""

    file: str
    number: int  # of the bitmap in the file
    axes: Axes
    legend: tuple[int, int, int, int]  # first and last row, first and last column
    curves: dict[str, tuple[str, float]]  # marker, and column of the last one
    eta: np.ndarray  # light-matter couplings of the markers
    size: float = 1.0  # of the markers

    def columns(self, curve: str) -> np.ndarray:
        """Columns of the markers, whose distances from the left end of the axis are proportional to the couplings."""
        start, last = self.axes.x[0], self.curves[curve][1]
        return start + self.eta / self.eta[-1] * (last - start)


PANELS = {
    "2a": Panel(
        "fig2.pdf", 2, Axes((91, 633), (466, 39), (0, 3), (1, 1.035)), (52, 100, 104, 193),
        {"0.60": ("s", 633), "0.70": ("o", 633), "0.80": ("^", 633)}, ETA, 0.8,
    ),
    "2b": Panel(
        "fig2.pdf", 3, Axes((114, 791), (583, 48), (0, 3), (0.94, 1)), (65, 125, 654, 774),
        {"0.75": ("s", 745.9), "0.85": ("o", 745.9), "0.90": ("^", 745.9)}, ETA[:-1],
    ),
    "2c": Panel(
        "fig2.pdf", 0, Axes((114, 791), (583, 48), (0, 0.022), (1, 1.014)), (65, 143, 130, 251),
        {"0.85": ("s", 782), "0.90": ("o", 724.5), "0.95": ("^", 676), "1.00": ("d", 634)}, ETA[:12],
    ),
    "2d": Panel(
        "fig2.pdf", 1, Axes((114, 791), (583, 48), (0, 0.03), (0.94, 1)), (65, 125, 654, 774),
        {"0.75": ("s", 719), "0.85": ("o", 604.5), "0.90": ("^", 561)}, ETA[:12],
    ),
    "3a": Panel(
        "fig3.pdf", 0, Axes((114, 791), (583, 49), (0, 0.045), (0, 4.5e-3)), (65, 125, 130, 256),
        {"0.75": ("s", 722), "0.80": ("o", 658.5), "0.85": ("^", 607)}, FINE,
    ),
    "3b": Panel(
        "fig3.pdf", 1, Axes((114, 791), (583, 49), (0, 3), (0, 0.08)), (89, 169, 651, 776),
        {"0.70": ("o", 791), "0.80": ("^", 791), "0.90": ("d", 791), "1.00": ("v", 791)}, ETA,
    ),
}  # fmt: skip


def picture(marker: str, size: float) -> np.ndarray:
    """Ink of an open marker in the pixels around its data point."""
    offsets = np.arange(-10, 11)
    points = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    corners = size * np.array([*CORNERS[marker], CORNERS[marker][0]])
    return (1.2 - polyline_distance(points, corners)).clip(0, 1).reshape(21, 21)


def markers(source: Path) -> Iterator[pd.DataFrame]:
    """Figs. 2 and 3 without markers that others hide. The rows are whole pixels, as those of the published markers."""
    for name, panel in PANELS.items():
        image = embedded_images(source / panel.file)[panel.number]
        top, bottom, left, right = panel.legend
        image[top : bottom + 1, left : right + 1] = 255
        for color, (curve, (marker, _)) in zip(COLORS, panel.curves.items(), strict=False):
            columns = panel.columns(curve)
            found = resemblance(ink(image, color, 45), picture(marker, panel.size), columns.round().astype(int), 1)
            x, y = panel.axes.values(np.stack([columns, found.argmax(axis=1)], axis=-1)).T
            table = pd.DataFrame({"panel": name, "curve": curve, "eta": panel.eta, "x": x, "y": y})
            yield table[found.max(axis=1) > 0.3]


def scaling(source: Path) -> Iterator[pd.DataFrame]:
    """The dash-dotted lines of Fig. 4, which also has the markers and lines of Fig. 2(c)."""
    image, panel = embedded_images(source / "fig4.pdf")[3], PANELS["2c"]
    for color, curve in zip(COLORS, panel.curves, strict=True):
        columns = np.arange(120, 790, 4)
        columns = columns[np.abs(np.subtract.outer(columns, panel.columns(curve))).min(axis=1) > 8]
        x, y = panel.axes.values(line_crossings(image, ink(image, color, 45), columns, (2.6, 4.5))).T
        yield pd.DataFrame({"panel": "4", "curve": curve, "x": x, "y": y})


if __name__ == "__main__":
    source = Path(sys.argv[1])
    write_rows(DATA / "published.csv", pd.concat([*markers(source), *scaling(source)]), float_format="%.6g")
