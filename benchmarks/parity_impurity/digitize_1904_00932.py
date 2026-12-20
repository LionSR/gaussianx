"""Read the published curves of arXiv:1904.00932 Figs. 4, 6 and 7-12 from the vector figures in its TeX source.

    python -m benchmarks.parity_impurity.digitize_1904_00932 <source>

``<source>`` is the unpacked arXiv source of 1904.00932v1. Every curve is one stroked polyline,
and its vertices are the published values, on axes calibrated on the ticks. The tick labels are
outlines, not text, so their values are written below as they read on the figures. Traces are
told apart by the legend colours; a marker series (n_d in Fig. 7) is read at the marker centres,
leaving out the legend sample. No computed number enters. Needs the `digitize` extra.

Figs. 12(c, d) are stored on their printed horizontal axis (labelled t, vertices at 1 to 101);
the record reads it as the index of a grid in V_0.
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pdfplumber

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate, misfit

HERE = Path(__file__).parent
OUTPUT = HERE / "data_1904" / "published_1904_00932.csv"
DARK = (0.137255, 0.137255, 0.137255)
# Legend colours (MATLAB defaults) and the pulse amplitude V_e0 (V_0 in Fig. 12) of each trace
TRACES = {
    (0.0, 0.439216, 0.741176): 0.5,
    (0.85098, 0.317647, 0.0901961): 1.0,
    (0.921569, 0.690196, 0.117647): 1.5,
    (0.490196, 0.180392, 0.54902): 2.0,
}
TRACE_LINE = (0.0, 0.439216, 0.741176)  # the colour of a single curve
T, V, W = (0, 50, 100), (0, 0.5, 1, 1.5, 2), (-4, -2, 0, 2, 4)


class Panel(NamedTuple):
    name: str
    quantity: str
    x: tuple  # tick values, left to right
    y: tuple  # tick values, bottom to top
    traced: bool = True  # one curve per V_e0 (else a single curve)
    markers: str | None = None  # quantity of a marker series in the same axes


# Figure: (file, panels in the order of their frames, top to bottom and left to right)
FIGURES = {
    "4": (
        "SFwithoutphonon.pdf",
        [Panel("a", "A", W, (0, 1, 2, 3, 4), False), Panel("b", "A", W, (0, 2, 4, 6), False)],
    ),
    "6": (
        "SFwithphonon.pdf",
        [
            Panel("a", "A", W, (0, 2, 4), False),
            Panel("b", "A", W, (0, 2, 4, 6), False),
            Panel("c", "A", W, (0, 2, 4, 6, 8), False),
            Panel("d", "A", W, (0, 2, 4, 6, 8), False),
        ],
    ),
    "7": (
        "tdwithoutphonon.pdf",
        [
            Panel("a", "sigma_c", (-0.5, 0, 0.5), (1, 1.5, 2), False, "n_d"),
            Panel("b", "sigma_c", (-0.2, 0.3, 0.8), (0, 0.5, 1, 1.5, 2), False, "n_d"),
        ],
    ),
    "8": (
        "tdIwithoutphonon.pdf",
        [
            Panel("a", "I", T, (-4e-3, -2e-3, 0), True),
            Panel("b", "n_d", T, (1.86, 1.89, 1.92), True),
            Panel("c", "I", T, (-0.02, -0.01, 0, 0.01), True),
            Panel("d", "n_d", T, (0.95, 1.0, 1.05), True),
        ],
    ),
    "9": (
        "Ntrwithoutphonon.pdf",
        [Panel("a", "N_tran", V, (0, 10e-3, 20e-3), False), Panel("b", "N_tran", V, (0, 2e-3, 4e-3), False)],
    ),
    "10": (
        "D1withphonon.pdf",
        [
            Panel("a", "n_d", T, (1.84, 1.88, 1.92), True),
            Panel("b", "x_0", T, (-0.08, -0.04, 0), True),
            Panel("c", "I", T, (-4e-3, -2e-3, 0, 2e-3), True),
            Panel("b", "p_0", T, (-0.05, 0, 0.05), True),
            Panel("d", "n_d", T, (0.9, 0.95, 1.0), True),
            Panel("e", "x_0", T, (-0.5, -0.4, -0.3), True),
            Panel("f", "I", T, (-0.02, -0.01, 0, 0.01), True),
            Panel("e", "p_0", T, (-0.1, 0, 0.1), True),
        ],
    ),
    "11": (
        "Ntrwithphonon.pdf",
        [
            Panel("a", "N_tran", T, (0, 10e-3, 20e-3), True),
            Panel("b", "N_tran_avg", V, (0, 0.01, 0.02), False),
            Panel("c", "N_tran", T, (0, 0.03, 0.06), True),
            Panel("d", "N_tran_avg", V, (0, 2e-3, 4e-3), False),
        ],
    ),
    "12": (
        "RTMtb.pdf",
        [
            Panel("a", "I", T, (-0.04, -0.02, 0, 0.02), True),
            Panel("b", "I", T, (-0.04, 0, 0.04), True),
            Panel("c", "N_tran", T, (0, 0.01, 0.02, 0.03), False),
            Panel("d", "N_tran", T, (0, 2e-3, 4e-3), False),
        ],
    ),
}


def frames(page) -> list[tuple[float, float, float, float]]:
    """Axes boxes (x0, x1, top, bottom): pairs of long dark horizontal lines over the same span."""
    edges = {}
    for line in page.lines:
        if line["stroking_color"] == DARK and line["height"] < 1e-3 and line["width"] > 40:
            edges.setdefault((round(line["x0"], 1), round(line["x1"], 1)), []).append(line["top"])
    boxes = []
    for (x0, x1), tops in edges.items():
        tops = sorted(tops)
        if len(tops) % 2:
            raise RuntimeError(f"unpaired frame edge over x = [{x0}, {x1}]: {tops}")
        boxes += [(x0, x1, top, bottom) for top, bottom in zip(tops[::2], tops[1::2], strict=True)]
    rows = []  # boxes whose tops lie within 10 pt form one row
    for box in sorted(boxes, key=lambda b: b[2]):
        if rows and box[2] - rows[-1][0][2] < 10:
            rows[-1].append(box)
        else:
            rows.append([box])
    return [box for row in rows for box in sorted(row)]


def ticks(page, box) -> tuple[list[float], list[float]]:
    """Inner tick positions on the bottom edge (left to right) and the left edge (bottom to top)."""
    x0, x1, top, bottom = box
    short = [line for line in page.lines if line["stroking_color"] == DARK and max(line["width"], line["height"]) < 6]
    xs = {round(line["x0"], 2) for line in short if line["width"] < 1e-3 and x0 - 0.5 <= line["x0"] <= x1 + 0.5 and abs(line["bottom"] - bottom) < 0.5}
    ys = {round(line["top"], 2) for line in short if line["height"] < 1e-3 and abs(line["x0"] - x0) < 0.5 and top - 0.5 <= line["top"] <= bottom + 0.5}
    return sorted(xs), sorted(ys, reverse=True)


def inside(x: float, y: float, box: tuple[float, float, float, float]) -> bool:
    x0, x1, top, bottom = box
    return x0 - 0.5 <= x <= x1 + 0.5 and top - 0.5 <= y <= bottom + 0.5


def marker_centres(page, box, legends) -> list[tuple[float, float]]:
    """Centres of the small marker curves inside `box`, leaving out the legend samples."""
    centres = []
    for c in page.curves:
        if len(c["pts"]) > 50 or c["stroking_color"] in (DARK, TRACE_LINE) or c["width"] >= 6:
            continue
        x, y = (c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2
        in_legend = any(inside(x, y, (r["x0"], r["x1"], r["top"], r["bottom"])) for r in legends)
        if inside(x, y, box) and not in_legend:
            centres.append((x, y))
    return centres


def row(panel: str, quantity: str, amplitude, x: float, value: float) -> dict:
    return {"panel": panel, "quantity": quantity, "V0": amplitude, "x": round(float(x), 4), "value": float(f"{value:.6g}")}


def read(pdf: Path, panels) -> list[dict]:
    rows = []
    with pdfplumber.open(pdf) as document:
        page = document.pages[0]
        boxes = frames(page)
        if len(boxes) != len(panels):
            raise RuntimeError(f"{pdf.name}: {len(boxes)} frames for {len(panels)} panels")
        legends = [r for r in page.rects if r["non_stroking_color"] == (1.0, 1.0, 1.0) and r["stroking_color"] not in (0, DARK)]
        for box, (panel, quantity, x_values, y_values, traced, markers) in zip(boxes, panels, strict=True):
            x_ticks, y_ticks = ticks(page, box)
            if (len(x_ticks), len(y_ticks)) != (len(x_values), len(y_values)):
                raise RuntimeError(f"{pdf.name} ({panel}, {quantity}): ticks {x_ticks}, {y_ticks}")
            x_axis, y_axis = calibrate(x_ticks, x_values), calibrate(y_ticks, y_values)
            x0, x1, top, bottom = box
            curves = [
                c
                for c in page.curves
                if len(c["pts"]) > 50 and c["x0"] >= x0 - 1 and c["x1"] <= x1 + 1 and c["top"] >= top - 1 and c["bottom"] <= bottom + 1
            ]
            amplitudes = [TRACES[tuple(c["stroking_color"])] for c in curves]
            if sorted(amplitudes) != (sorted(TRACES.values()) if traced else [0.5]):
                raise RuntimeError(f"{pdf.name} ({panel}, {quantity}): curves for V = {amplitudes}")
            for curve, amplitude in zip(curves, amplitudes, strict=True):
                points = np.asarray(curve["pts"])
                for x, value in zip(x_axis(points[:, 0]), y_axis(points[:, 1]), strict=True):
                    rows.append(row(panel, quantity, amplitude if traced else "", x, value))
            if markers:
                centres = marker_centres(page, box, legends)
                for x, value in sorted(zip(x_axis(np.array([c[0] for c in centres])), y_axis(np.array([c[1] for c in centres])), strict=True)):
                    rows.append(row(panel, markers, "", x, value))
                print(f"  {pdf.name} ({panel}) {markers}: {len(centres)} markers")
            off = max(misfit(x_axis, x_ticks, x_values), misfit(y_axis, y_ticks, y_values))
            print(f"  {pdf.name} ({panel}) {quantity}: {len(curves)} curves, ticks off the line by at most {off:.3f} pt")
    return rows


def main(source: Path, output: Path = OUTPUT) -> None:
    rows = [{"figure": figure} | row for figure, (name, panels) in FIGURES.items() for row in read(source / name, panels)]
    write_rows(output, rows, ["figure", "panel", "quantity", "V0", "x", "value"])
    print(f"{len(rows)} points -> {output}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), *map(Path, sys.argv[2:]))
