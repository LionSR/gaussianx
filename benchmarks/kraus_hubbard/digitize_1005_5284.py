"""Read Figs. 10 and 11 of arXiv:1005.5284 from the vector figures in its TeX source.

    python -m benchmarks.kraus_hubbard.digitize_1005_5284 <source>

Every point of every curve has its own marker, a square or a diamond in one of five colours,
and the legend ties each marker to its u. A value is the centre of a marker on an axis
calibrated on the labelled ticks. No computed number enters. Needs the `digitize` extra.
"""

import sys
from pathlib import Path

import numpy as np
import pdfplumber

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate, misfit

HERE = Path(__file__).parent
FIGURES = {
    "10": ("Spin_Spin_Cd_final.pdf", "C"),
    "11": ("Magnetic_Structure_final.pdf", "S"),
}
# The 16 points of the path (0,0), (5,0), (5,5), (0,0), in steps of one site (2 pi/10 in Fig. 11).
PATH = (
    [(i, 0) for i in range(5)]
    + [(5, i) for i in range(5)]
    + [(i, i) for i in range(5, -1, -1)]
)


def centre(item):
    return (item["x0"] + item["x1"]) / 2, (item["top"] + item["bottom"]) / 2


def calibration(figure, axis, lines, shapes, ticks):
    """Keep both ends of the clipped path at the maximum in Fig. 11."""
    base = dict(
        figure=figure,
        intercept=axis(0),
        slope=axis.deriv()(0),
        pdf_allowance=0.13,
        printed_half_digit=0.000005,
    )
    if figure == "10":
        return [base | dict(side="", tick="", cut="", frame="", x="", y="")]
    top = min(ticks)
    # The missing marker is the tenth step, at the third labelled tick.
    xs = sorted(
        {
            line["x0"]
            for line in lines
            if line["width"] < 1e-3
            and 0 < line["height"] < 10
            and abs(line["top"] - top) < 1e-3
        }
    )
    if len(xs) != 4:
        raise ValueError(f"Expected four major ticks, found {xs}.")
    peak = xs[2]
    rows = []
    for path in shapes:
        if path["stroking_color"] != (0, 1, 1) or path["width"] < 50:
            continue
        pts = path["pts"]
        for seq in (pts, pts[::-1]):
            (cut, frame), (x, y) = seq[:2]
            if abs(frame - top) < 1e-3 and abs(cut - peak) < 1:
                side = "left" if cut < peak else "right"
                rows.append(
                    base | dict(side=side, tick=peak, cut=cut, frame=frame, x=x, y=y)
                )
    if sorted(row["side"] for row in rows) != ["left", "right"]:
        raise ValueError("Both clipped segments must meet the top of the frame.")
    return rows


def read(pdf: Path):
    """Value axis, and {path index: marker height} of every u, from one figure."""
    with pdfplumber.open(pdf) as document:
        page = document.pages[0]
        words, lines, shapes = (
            page.extract_words(),
            page.lines,
            page.rects + page.curves,
        )
    text = {
        word["text"].replace("−", "-"): (word["x1"], centre(word)[1]) for word in words
    }
    legend = {
        int(name[2:]): y for name, (_, y) in text.items() if name.startswith("u=")
    }
    labels = {
        float(n): y
        for n, (x, y) in text.items()
        if x < 60 and n.lstrip("-").replace(".", "").isdigit()
    }

    # The outer columns of short horizontal ticks stand on the left and right frame lines.
    short = [line for line in lines if line["height"] < 1e-3 and 0 < line["width"] < 10]
    left, right = min(line["x0"] for line in short), max(line["x1"] for line in short)
    ticks = sorted({round(line["top"], 3) for line in short if line["x0"] < left + 1})
    values = sorted(labels, reverse=True)
    if len(ticks) != len(values):
        raise RuntimeError(f"{pdf.name}: {len(ticks)} ticks for labels {values}")
    axis = calibrate(ticks, values)
    to_index = calibrate((left, right), (0, len(PATH) - 1))
    print(
        f"{pdf.name}: ticks off the line by at most {misfit(axis, ticks, values):.3f} pt"
    )

    series = {}
    for item in shapes:
        # Markers are small outlines in an RGB colour; the frame has a single grey level.
        colour = item["stroking_color"]
        if isinstance(colour, tuple) and len(colour) == 3 and item["width"] < 10:
            series.setdefault((item["object_type"], colour), []).append(centre(item))
    curves = {}
    for points in series.values():
        position = to_index(np.array([x for x, _ in points]))
        on_path = abs(position - position.round()) < 0.05
        (entry,) = [y for (_, y), on in zip(points, on_path, strict=True) if not on]
        u = min(legend, key=lambda u: abs(legend[u] - entry))
        curves[u] = {
            int(i): y
            for i, (_, y), on in zip(position.round(), points, on_path, strict=True)
            if on
        }
    if sorted(curves) != sorted(legend):
        raise RuntimeError(
            f"{pdf.name}: found u = {sorted(curves)}, expected {sorted(legend)}"
        )
    return (
        axis,
        curves,
        calibration(
            "11" if pdf.name == FIGURES["11"][0] else "10", axis, lines, shapes, ticks
        ),
    )


def main(source: Path, output: Path = HERE) -> None:
    rows = []
    geometry = []
    for figure, (name, quantity) in FIGURES.items():
        axis, curves, frame = read(source / name)
        geometry.extend(frame)
        for u, heights in sorted(curves.items()):
            for index, height in sorted(heights.items()):
                x, y = PATH[index]
                rows.append(
                    {
                        "figure": figure,
                        "quantity": quantity,
                        "u": u,
                        "x": x,
                        "y": y,
                        "value": f"{axis(height):.5f}",
                    }
                )
        missing = {
            u: [PATH[i] for i in range(len(PATH)) if i not in h]
            for u, h in curves.items()
            if len(h) < len(PATH)
        }
        print(f"  {len(curves)} curves; outside the plot: {missing}")
    write_rows(output / "published_1005_5284_fig10_11.csv", rows)
    write_rows(
        output / "published_1005_5284_spin_axes.csv", geometry, lineterminator="\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), *map(Path, sys.argv[2:]))
