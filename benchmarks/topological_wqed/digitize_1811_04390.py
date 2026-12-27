r"""Read the published values of `arXiv:1811.04390` from the vector figures in its TeX source.

    curl -L https://arxiv.org/e-print/1811.04390v2 | tar -xz -C <source>
    python benchmarks/topological_wqed/digitize_1811_04390.py <source>

Writes `data/published.csv`: the curves of Figs. 2 and 5(B), the bars of the waveguide without disorder in Fig. 3(A),
the means and standard deviations of Fig. 3(B) and the circles of Fig. 3(C). Every axis is calibrated on two of its
labelled ticks. Needs the `digitize` extra.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pdfplumber

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate

COLORS = {
    "purple": (0.494, 0.184, 0.557),
    "blue": (0.0, 0.447, 0.741),
    "green": (0.467, 0.675, 0.188),
    "yellow": (0.929, 0.694, 0.125),
    "orange": (0.851, 0.325, 0.098),
}


def drawn(pdf: Path) -> dict[str, list[np.ndarray]]:
    """Page coordinates, from the top left, of everything that is drawn or filled with one of the colors."""
    found = {name: [] for name in COLORS}
    with pdfplumber.open(pdf) as document:
        page = document.pages[0]
        for item in (*page.lines, *page.rects, *page.curves):
            color = item["stroking_color"] if item["stroke"] else item["non_stroking_color"]
            for name, reference in COLORS.items():
                if np.shape(color) == (3,) and np.allclose(color, reference, atol=1e-3):
                    found[name].append(np.array(item["pts"]))
    return found


def curves(shapes: list[np.ndarray], left: float, right: float) -> np.ndarray:
    """Points of the curves between two edges of the page."""
    chosen = [xy for xy in shapes if len(xy) > 12 and left < xy[:, 0].min() and xy[:, 0].max() < right]
    return np.concatenate(chosen).T


def main(source: Path) -> None:
    rows = []

    def add(figure: str, curve: str, x: np.ndarray, y: np.ndarray) -> None:
        rows.append(pd.DataFrame({"figure": figure, "curve": curve, "x": x, "y": y}))

    shapes = drawn(source / "singleQE_dynamics.pdf")
    time, population = calibrate((40.32, 239.4), (0, 100)), calibrate((19.427, 173.376), (1, 0))
    for color, delta in zip(COLORS, (0.7, 0.5, 0.3, 0.1, 0.05), strict=True):
        x, y = curves(shapes[color], 39, 241)
        add("2", f"delta = {delta}", time(x), population(y))

    shapes = drawn(source / "bound_states_A.pdf")
    cell = calibrate((56.988, 106.793), (-5, 5))
    heights = {
        2.2: calibrate((30.105, 80.465), (0.2, -0.2)),
        0.0: calibrate((116.383, 160.102), (0.2, -0.2)),
        -2.2: calibrate((187.492, 256.98), (0.0, -0.3)),
    }
    for color, name in (("blue", "C_a"), ("orange", "C_b")):
        bars = np.array([xy for xy in shapes[color] if len(xy) == 4 and 42 < xy[:, 0].min() and xy[:, 0].max() < 122])
        # Bars of the next column that lie outside of its frame are in the file, too. They do not stand at whole or
        # half numbers here.
        x = 2 * cell(bars[..., 0].mean(axis=1))
        bars, x = (part[np.abs(x - np.rint(x)) < 0.01] for part in (bars, np.rint(x) / 2))
        for (detuning, height), top in zip(heights.items(), (17, 102, 187), strict=True):
            row = (bars[..., 1].min(axis=1) > top) & (bars[..., 1].max(axis=1) < top + 84)
            ends = height(np.stack([bars[row, :, 1].min(axis=1), bars[row, :, 1].max(axis=1)]))
            add("3A", f"{name}, Delta = {detuning}", x[row], ends.sum(axis=0))

    inverse_length = calibrate((31.082, 86.074), (1.5, 0.5))
    for disorder, left, largest in (("bonds", 341, 1.0), ("onsite", 432, 4.0)):
        w = largest * np.arange(1, 10) / 9
        for color, state in (("purple", "outer"), ("blue", "middle")):
            lines = [xy for xy in shapes[color] if len(xy) == 2 and left < xy[0, 0] < left + 84]
            bars = np.array([xy for xy in sorted(lines, key=lambda xy: xy[0, 0]) if 40 < xy[:, 1].max() < 90])
            ends = inverse_length(bars[..., 1])
            add("3B, mean", f"{disorder}, {state}", w, ends.mean(axis=1))
            add("3B, std", f"{disorder}, {state}", w, np.ptp(ends, axis=1) / 2)

    delta, coupling = calibrate((348.727, 508.0), (-1, 1)), calibrate((129.422, 261.602), (1, 0))
    for x12, color in enumerate(("purple", "blue", "green", "yellow")):
        circles = np.array([xy for xy in shapes[color] if len(xy) == 10 and xy[:, 1].min() > 125])
        x, y = (circles.min(axis=1) + circles.max(axis=1)).T / 2
        add("3C", f"x12 = {x12}", delta(x), coupling(y))

    shapes = drawn(source / "scatteringv2.pdf")
    transmission = calibrate((104.496, 203.496), (1, 0))
    energy, distance = calibrate((36.645, 129.918), (-0.5, 0.5)), calibrate((144.84, 247.441), (-2, 2))
    one = {"orange": "alpha = 0", "purple": "alpha = 0.3, delta = 0.5", "blue": "alpha = 0.3, delta = -0.5"}
    for color, curve in one.items():
        x, y = curves(shapes[color], 31, 136)
        add("5B, one emitter", curve, energy(x), transmission(y))
    for color, name in (("purple", "delta = 0.5"), ("blue", "delta = -0.5")):
        x, y = curves(shapes[color], 144, 249)
        add("5B, two emitters", name, distance(x), transmission(y))

    write_rows(Path(__file__).with_name("data") / "published.csv", pd.concat(rows).round(5))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
