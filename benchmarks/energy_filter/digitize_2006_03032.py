r"""Read the published values of `arXiv:2006.03032` from its figures.

    curl -L https://arxiv.org/e-print/2006.03032v3 | tar -xz -C <source>
    curl -L -o <paper> https://arxiv.org/pdf/2006.03032v3
    python benchmarks/energy_filter/digitize_2006_03032.py <source> <paper>

Writes `published.csv` with the lines and symbols of Figs. 4 to 6 from the figures in the source, and `paper.csv` with
the symbols of Figs. 2 and 3 from the pages of the paper. `digitization.md` describes both tables. Needs the `digitize`
extra and Poppler.
"""

import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, strokes

HERE = Path(__file__).resolve().parent
COLORS = {
    "frame": (0.149,),
    "blue": (0.2118, 0.3569, 0.5804),
    "red": (0.6275, 0.1922, 0.1843),
    "orange": (0.8471, 0.3255, 0.098),
    "violet": (0.5922, 0.3059, 0.6353),
}
Curves = Iterator[tuple[str, str, int, np.ndarray]]  # panel, kind, delta, and the points of every curve


def axes(frame: list[np.ndarray], x: tuple, y: tuple, width: float | None = None) -> Axes:
    """The axes with the limits `x` and `y`, whose grid lines have the given width or else the largest one."""
    widths = [round(np.ptp(xy[:, 0]), 2) for xy in frame]
    width = width or max(widths)
    corners = np.concatenate([xy for xy, across in zip(frame, widths, strict=True) if across == width])
    (left, top), (right, bottom) = corners.min(axis=0), corners.max(axis=0)
    return Axes((left, right), (bottom, top), x, y)


def line(shapes: list[np.ndarray]) -> np.ndarray:
    """The corners of the first curve."""
    return next(xy for xy in shapes if len(xy) > 10)


def centers(shapes: list[np.ndarray]) -> np.ndarray:
    """The middle of every symbol. A plus or a cross consists of two lines with the same middle."""
    small = [xy for xy in shapes if np.ptp(xy, axis=0).max() < 12]
    middle = np.array([(xy.min(axis=0) + xy.max(axis=0)) / 2 for xy in small])
    return middle[::2] if len(small[0]) == 2 else middle


def one_panel(panel: str, path: Path, x: tuple, y: tuple) -> Curves:
    """Figs. 4 and 5(b), where the last symbol of each color is the sample in the legend."""
    paths = strokes(path, COLORS)
    box = axes(paths["frame"], x, y)
    for delta, color in ((4, "blue"), (1, "red")):
        yield panel, "line", delta, box.values(line(paths[color]))
    if paths["orange"]:
        yield panel, "dotted", 1, box.values(line(paths["orange"]))
    for delta, color in ((4, "blue"), (1, "red")):
        yield panel, "mc", delta, box.values(centers(paths[color])[:-1])


def with_inset(path: Path) -> Curves:
    """Fig. 5(a). The file contains the panel, a hidden copy of it with the samples of the legend, and the inset."""
    paths = strokes(path, COLORS)
    box = axes(paths["frame"], (-100, 0), (0, 0.55))
    small = axes(paths["frame"], (-100, 0), (-0.05, 0.05), width=197.06)

    def magnetization(points):  # The inset shows M - 0.5 - 0.004 E.
        E, difference = small.values(points[-25:]).T
        return np.column_stack([E, difference + 0.5 + 0.004 * E.round(2)])

    for color in ("blue", "red"):  # The inset repeats these symbols.
        symbols = centers(paths[color])
        assert np.all(abs(magnetization(symbols) - box.values(symbols[:25])) < (1e-4, 5e-7))
    for delta, color in ((4, "violet"), (1, "orange")):
        yield "5a", "cutoff", delta, magnetization(centers(paths[color]))
    for delta, color in ((4, "blue"), (1, "red")):
        yield "5a", "line", delta, box.values(line(paths[color]))
    for delta, color in ((4, "blue"), (1, "red")):
        yield "5a", "mc", delta, box.values(centers(paths[color])[:25])


def thermal(path: Path) -> Curves:
    """Fig. 6."""
    paths = strokes(path, COLORS)
    box = axes(paths["frame"], (0, 5), (0, 0.5))
    for panel, color, cutoff in (("6a", "red", "orange"), ("6b", "blue", "violet")):
        yield panel, "line", 1, box.values(line(paths[color]))
        yield panel, "mc", 1, box.values(centers(paths[color]))
        yield panel, "cutoff", 1, box.values(centers(paths[cutoff]))


def rows(curves: Curves) -> Iterator[tuple]:
    """The points of the curves, whose abscissas lie on uniform grids."""
    for (figure, panel), kind, delta, points in curves:
        first, last = points[[0, -1], 0].round(2) + 0.0
        grid = np.linspace(first, last, len(points))
        np.testing.assert_allclose(points[:, 0], grid, atol=1e-4, rtol=0)
        for x, y in zip(grid, points[:, 1], strict=True):
            yield figure, panel, kind, delta, f"{x:.14g}", f"{y:.10f}"


def random_states(paper: Path, page: int) -> np.ndarray:
    """Energies and values of the three kinds of symbols in Fig. 2 on page 6 or Fig. 3 on page 7."""
    command = ["pdftocairo", "-f", str(page), "-l", str(page), "-svg", str(paper), "-"]
    drawing = ElementTree.fromstring(subprocess.run(command, check=True, capture_output=True).stdout)
    paths = [path for path in drawing.iter() if "stroke" in path.attrib]

    def matrix(path):
        return np.fromstring(path.get("transform")[7:-1], sep=",")

    sx, _, _, sy, x0, y0 = matrix(next(path for path in paths if path.get("stroke-opacity") == "0.14902"))  # the grid
    places = {}
    for path in paths:
        places.setdefault(path.get("stroke"), []).append(matrix(path)[-2:])
    first, second, third = (np.array(group[:-1]) for group in places.values() if len(group) == 51)  # the last: legend
    # In the units of the drawing, the energy 0 is at 388 in Fig. 2 and at 369 in Fig. 3, and 620 units are 60. On the
    # vertical axis, 382 units are four decades in Fig. 2, with 1 at 15, and 0.016 in Fig. 3, with 0 at 221.
    energy = ((first[:, 0] - x0) / sx - (388 if page == 6 else 369)) * 60 / 620
    y = (np.array([third, second, first])[:, :, 1] - y0) / sy
    return np.column_stack([energy, *(10 ** ((15 - y) * 4 / 382) if page == 6 else (221 - y) * 0.016 / 382)])


def main(source: Path, paper: Path) -> None:
    curves = [
        *one_panel("4a", source / "Fig3a.pdf", (-30, 0), (0, 0.55)),
        *one_panel("4b", source / "Fig3b.pdf", (-30, 0), (0.3, 0.51)),
        *with_inset(source / "Fig4a-combined.pdf"),
        *one_panel("5b", source / "Fig4b.pdf", (-100, 0), (0.33, 0.52)),
        *thermal(source / "Fig5.pdf"),
    ]
    names = ["figure", "panel", "kind", "delta", "coordinate", "magnetization"]
    write_rows(HERE / "published.csv", rows(curves), names)
    names = ["E2", "D", "D_r1", "D_r04", "E3", "shift1", "shift1_r1", "shift01"]
    write_rows(HERE / "paper.csv", np.hstack([random_states(paper, page) for page in (6, 7)]).tolist(), names)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
