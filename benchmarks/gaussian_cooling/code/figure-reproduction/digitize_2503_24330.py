#!/usr/bin/env python3
r"""Read the curves of Figs. 2 to 18 and 21 to 23 of arXiv:2503.24330v2 from the vector graphics of its source.

The figures are vector PDFs, so every plotted point is recovered to the resolution of the file,
about $10^{-3}$ of an axis. Each axis is calibrated on its major ticks, and the largest misfit of
a tick is saved with the points. Points outside a frame are clipped by the authors' export.

Download the source with `curl -L https://arxiv.org/e-print/2503.24330v2 | tar xz -C <dir>`, then run::

    python benchmarks/gaussian_cooling/code/figure-reproduction/digitize_2503_24330.py <dir>

`pdftocairo` (Poppler) converts the PDFs to SVG.
"""

from pathlib import Path
import re
import subprocess
import sys
from typing import NamedTuple

import numpy as np

from gaussianx.experiment import digitize, write_rows

OUTPUT = Path(__file__).resolve().parents[2] / "data/2503_24330/published.csv"
AXIS = (15, 15, 15)
# Stroke colors in percent, as written by the exporter.
ORANGE, ORANGE_DASH = (85, 33, 10), (93, 42, 20)
BLUE, BLUE_DASH = (22, 49, 72), (32, 59, 82)
GREEN, PURPLE = (47, 67, 19), (49, 18, 56)
K = (0, 20, 40, 60, 80, 100)
K2 = (0, 50, 100)
THETA = (0, 0.1, 0.2, 0.3, 0.4, 0.5)
THETA2 = (0, 0.2, 0.4)


class Path2D(NamedTuple):
    color: tuple
    dashed: bool
    filled: bool
    points: np.ndarray


class Panel(NamedTuple):
    """One frame of a figure: its corner in the SVG, its major ticks, and its curves by color and dash."""

    figure: str
    file: str
    corner: tuple[float, float]  # left and bottom edge
    xticks: tuple
    yticks: tuple
    curves: dict
    log: bool = False
    markers: dict = {}  # name -> color, for symbols that no line connects
    decades: bool = False  # calibrate on every tick of the ordinate, for axes with one major tick


def paths(pdf: Path) -> list[Path2D]:
    """Stroked and filled paths of the page in SVG coordinates."""
    svg = subprocess.run(
        ["pdftocairo", "-svg", str(pdf), "-"], capture_output=True, text=True, check=True
    ).stdout
    found = []
    for match in re.finditer(r"<path ([^>]*)/>", svg):
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', match[1]))
        paint = next((a[key] for key in ("stroke", "fill") if a.get(key, "").startswith("rgb")), None)
        if paint is None or "d" not in a:
            continue
        color = tuple(round(float(x)) for x in re.findall(r"([\d.]+)%", paint))
        xy = np.array(re.findall(r"-?\d+\.?\d*", a["d"]), float).reshape(-1, 2)
        matrix = a.get("transform", "1 0 0 1 0 0")
        sx, _, _, sy, tx, ty = (float(x) for x in re.findall(r"-?\d+\.?\d*", matrix))
        found.append(Path2D(color, "stroke-dasharray" in a, "stroke" not in a, xy * (sx, sy) + (tx, ty)))
    return found


def ticks_on(drawn: list[Path2D], corner, end, axis: int, major: bool = True) -> np.ndarray:
    """Positions along `axis` of the major or of all ticks on the left or bottom edge of a frame."""
    across, edge = 1 - axis, corner[1 - axis]
    ticks = []
    for p in drawn:
        if p.color != AXIS or len(p.points) != 2:
            continue
        a, b = p.points
        length = abs(b[across] - a[across])
        inside = min(corner[axis], end) - 0.3 < a[axis] < max(corner[axis], end) + 0.3
        if abs(a[axis] - b[axis]) < 1e-3 and abs(a[across] - edge) < 0.2 and 0 < length < 6 and inside:
            ticks.append((a[axis], length))
    ticks = np.array(ticks)
    chosen = ticks[ticks[:, 1] > (0.75 * ticks[:, 1].max() if major else 0), 0]
    return np.unique(chosen.round(2))


def frame_end(drawn: list[Path2D], corner) -> tuple[float, float]:
    """Right and top edge of the frame whose left and bottom edges are `corner`."""
    left, bottom = corner
    lines = [p.points for p in drawn if p.color == AXIS and len(p.points) == 2]
    right = [b[0] for a, b in lines if np.allclose(a, corner, atol=0.2) and abs(a[1] - b[1]) < 0.1 and b[0] - a[0] > 20]
    top = [min(a[1], b[1]) for a, b in lines if abs(a[0] - left) < 0.2 and abs(b[0] - left) < 0.2
           and abs(max(a[1], b[1]) - bottom) < 0.2 and abs(a[1] - b[1]) > 20]
    return right[0], top[0]


def read(panel: Panel, source: Path) -> list[dict]:
    drawn = paths(source / f"{panel.file}.pdf")
    right, top = frame_end(drawn, panel.corner)
    values = [np.array(panel.xticks, float), np.array(panel.yticks, float)]
    if panel.log:
        values[1] = np.log10(values[1])
    axes, misfits = [], []
    for axis, end in ((0, right), (1, top)):
        found = ticks_on(drawn, panel.corner, end, axis, axis == 0 or not panel.decades)
        if axis == 1:
            found = found[::-1]
        if len(found) != len(values[axis]):
            raise ValueError(f"{panel.figure}: axis {axis} has ticks at {found}, expected {values[axis]}")
        axes.append(digitize.calibrate(found, values[axis]))
        misfits.append(digitize.misfit(axes[axis], found, values[axis]))
    rows = []

    def inside(xy):
        return ((xy[:, 0] > panel.corner[0] - 0.5) & (xy[:, 0] < right + 0.5)
                & (xy[:, 1] > top - 0.5) & (xy[:, 1] < panel.corner[1] + 0.5)).all()

    def add(name, xy):
        y = axes[1](xy[:, 1])
        for a, b in zip(axes[0](xy[:, 0]), 10**y if panel.log else y):
            rows.append({"figure": panel.figure, "curve": name, "x": f"{a:.5g}", "y": f"{b:.5g}",
                         "tick_misfit_x": f"{misfits[0]:.1g}", "tick_misfit_y": f"{misfits[1]:.1g}"})

    for name, (color, dashed) in panel.curves.items():
        match = [p.points for p in drawn if p.color == color and p.dashed == dashed
                 and not p.filled and len(p.points) > 8 and inside(p.points)
                 # A curve of an inset lies inside the frame too, but does not start at its left edge.
                 and p.points[:, 0].min() - panel.corner[0] < 6]
        for index, xy in enumerate(match):
            add(name if len(match) == 1 else f"{name}:{index}", xy)
        if not match:
            raise ValueError(f"{panel.figure}: no curve {name}")
    for name, color in panel.markers.items():
        centres = [np.array([(p.points[:, i].min() + p.points[:, i].max()) / 2 for i in (0, 1)])
                   for p in drawn if p.color == color and np.ptp(p.points, axis=0).max() < 8]
        xy = np.array([c for c in centres if inside(c[None])])
        add(name, xy[np.argsort(xy[:, 0], kind="stable")])
    return rows


PAIR = {"numerical": (ORANGE, False), "analytical": (ORANGE_DASH, True)}
RATE = {"numerical": (BLUE, False), "analytical": (BLUE_DASH, True)}
E = (-1.5, -1, -0.5)
YELLOW = (93, 69, 13)
FOUR = {"orange": (ORANGE, False), "blue": (BLUE, False), "green": (GREEN, False), "purple": (PURPLE, False)}
SYMBOLS = {f"{name}-symbol": color for name, (color, _) in FOUR.items()}
PANELS = [
    Panel("3a", "Fig2", (28.5, 116.3), K, (-2, -1, 0, 1, 2),
          {"n10": ((84, 24, 31), False), "n100": ((20, 60, 86), False), "n1000": ((46, 44, 70), False),
           "initial": ((93, 69, 13), False)}),
    Panel("3b", "Fig2inset", (33.0, 116.3), K, (0, 0.5, 1, 1.5, 2), {"n1000": ((46, 44, 70), False)}),
    Panel("4a", "Fig3", (36.5, 116.3), K, (*E, 0), PAIR),
    Panel("4a-inset", "Fig3", (61.5, 51.1), K2, (0, 0.2, 0.4), PAIR),
    Panel("4b", "Fig3inset2", (35.0, 116.3), K, (0, 200, 400, 600), RATE),
    Panel("5a", "Fig4smallg", (38.0, 78.5), THETA, (0, 0.05), {**PAIR, "analytical": ((88, 46, 28), True)}),
    Panel("5b", "Fig4smallg", (38.0, 166.1), THETA, (0, 500), {**RATE, "analytical": ((37, 60, 78), True)}),
    Panel("6a", "Fig4compareg", (38.0, 65.3), THETA2, (0, 0.05), {**PAIR, "analytical": ((88, 46, 28), True)}),
    Panel("6b", "Fig4compareg", (181.2, 65.3), THETA2, (0, 0.05),
          {"numerical": (ORANGE_DASH, False), "analytical": ((94, 54, 36), True)}),
    Panel("6c", "Fig4compareg", (324.9, 65.3), THETA2, (0, 0.05, 0.1),
          {"numerical": ((100, 53, 30), False), "analytical": ((100, 62, 44), True)}),
    Panel("6d", "Fig4compareg", (38.0, 133.6), THETA2, (10, 100),
          {"numerical": (BLUE, False), "analytical": ((37, 60, 78), True)}, log=True, decades=True),
    Panel("6e", "Fig4compareg", (181.2, 133.6), THETA2, (1, 100),
          {"numerical": (BLUE_DASH, False), "analytical": ((45, 67, 85), True)}, log=True),
    Panel("6f", "Fig4compareg", (324.9, 133.6), THETA2, (1, 10, 100),
          {"numerical": ((42, 69, 92), False), "analytical": ((53, 76, 94), True)}, log=True, decades=True),
    Panel("7a", "Fig5", (36.5, 114.7), K, E, PAIR),
    Panel("7a-inset", "Fig5", (61.5, 46.4), K2, (0, 0.1, 0.2), PAIR),
    Panel("7b", "Fig5inset2", (40.0, 116.3), K, (0, 1000, 2000, 3000, 4000), RATE),
    *(Panel(f"8{p}", f, (x, 97.8), K2, y, c) for p, f, x, y, c in (
        ("a", "Fig6", 38.1, (0, 0.02, 0.04), PAIR), ("b", "Fig6", 158.8, (0, 2000, 4000, 6000), RATE),
        ("c", "Fig7", 38.1, (0, 0.02, 0.04), PAIR), ("d", "Fig7", 158.8, (0, 2e4, 4e4, 6e4), RATE))),
    Panel("9", "Fig8", (39.5, 158.0), (0, 50, 100, 150, 200, 250), (1e-2, 1e-1, 1),
          {"g0.1": (ORANGE, False), "g0.01": (BLUE, False), "g0.001": (GREEN, False)}, log=True),
    Panel("10a", "NewFig", (37.9, 116.3), (0, 1000, 2000, 3000, 4000, 5000), (0, 0.01, 0.02, 0.03, 0.04), {},
          markers={"purple-x": PURPLE, "yellow-o": (93, 69, 13), "orange-plus": ORANGE,
                   "blue-star": (0, 45, 74), "green-o": GREEN}),
    Panel("10b", "NewFig2", (37.9, 116.3), (0, 2e4, 4e4, 6e4, 8e4, 1e5), (0, 0.05, 0.1, 0.15, 0.2),
          {"solid": ((0, 0, 100), False), "dashed-top": ((30, 75, 93), True),
           "dashed-middle": (GREEN, True), "dashed-bottom": (PURPLE, True)}),
    Panel("11a", "Fig9", (33.0, 109.8), K, (*E, 0),
          FOUR, markers=SYMBOLS),
    Panel("11b", "Fig9", (33.0, 245.6), K2, (0, 0.5, 1),
          FOUR, markers=SYMBOLS),
    Panel("11c", "Fig9", (141.6, 245.6), K2, (0, 1e5, 2e5, 3e5),
          FOUR, markers=SYMBOLS),
    *(Panel(f"12{'abcdefghi'[3 * i + j]}", "NewFig3_combined", (x, y), K2, E if j == 0 else (*E, 0),
            {"R1": ((0, 0, 100), False), "R11": (ORANGE, True), "R21": ((93, 69, 13), True)})
      for i, y in enumerate((111.4, 246.3, 380.7)) for j, x in enumerate((36.5, 179.5, 322.5))),
    Panel("2", "Fig1", (36.5, 116.3), THETA, (-0.6, -0.4, -0.2, 0), {"DSP": (PURPLE, False), "GS": ((50, 50, 50), False)}),
    Panel("2-inset", "Fig1", (135.5, 55.1), (0, 0.5), (0, 0.5, 1), {"DSP": (PURPLE, False)}),
    Panel("13a", "Fig2opt", (28.5, 116.3), K, (-2, -1, 0, 1, 2),
          {"n5": ((84, 24, 31), False), "n10": ((20, 60, 86), False), "n40": ((46, 44, 70), False), "initial": (YELLOW, False)}),
    Panel("13b", "Fig2opt_inset", (38.0, 116.3), K, (0, 0.01, 0.02, 0.03), {"steady": ((46, 44, 70), False)}),
    *(Panel(f, file, (39.5, 116.3), THETA, y, {"nn0": (ORANGE, False), "nn1": (GREEN, True), "nn2": (YELLOW, True)}, log=True)
      for f, file, y in (("14", "Fig13_cooling_theta-specific", (1e-9, 1e-6, 1e-3, 1)),
                         ("15", "Fig14_dsp_theta-specific", (1e-9, 1e-6, 1e-3, 1)))),
    *(Panel(f, file, (39.5, 116.3), THETA, (1e-6, 1e-4, 1e-2, 1),
            {"nn0": (ORANGE, False), "nn0.5": (BLUE, True), "nn1": (GREEN, True), "nn1.5": (PURPLE, True), "nn2": (YELLOW, False)}, log=True)
      for f, file in (("16", "Fig15_cooling_phase-averaged"), ("17", "Fig16_dsp_phase-averaged"))),
    Panel("18", "Fig18_g01_energy_spectrum_g01_spec", (36.5, 116.3), K, (*E, 0),
          {"k0.01": ((64, 8, 18), False), "k0.03": (ORANGE, True), "k0.1": (BLUE, True), "k0.3": (GREEN, True)}),
    *(Panel(f, file, corner, THETA, y, {f"{name}:e{e}": (color, dashed) for name, dashed in (("noiseless", True), ("reoptimized", False))
                                        for e, color in ((0.01, ORANGE), (0.04, BLUE), (0.1, GREEN))}, log=True)
      for f, file, corner, y in (("21", "FigActual18_dsp_phase-averaged", (39.5, 116.3), (1e-4, 1e-3, 1e-2, 1e-1, 1)),
                                 ("22", "FigActual19_cooling_phase-averaged", (39.5, 114.7), (1e-5, 1e-4, 1e-3)))),
    Panel("23", "FigActual21_cooling_scalability", (40.0, 116.9), THETA, (1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
          {"N20": (ORANGE, False), "N200": (BLUE, False), "N2000": (GREEN, False)}, log=True),
]

if __name__ == "__main__":
    source = Path(sys.argv[1])
    rows = [row for panel in PANELS for row in read(panel, source)]
    write_rows(OUTPUT, rows)
    print(f"{len(rows)} points of {len(PANELS)} panels in {OUTPUT}")
