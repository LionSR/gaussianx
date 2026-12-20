"""Read the paths in Figs. 21–24 from the TeX source of arXiv:1005.5284v2.

Axes are calibrated from the vector ticks or the corners of the labelled
plot frame. Read the centre of each line at a uniform set of abscissae.
The half-width in each coordinate allows for half the stroke and 0.13 PDF
points for the rounding of the path, ticks and frame (a 1/12 point grid).
These are graphical reading intervals. They have no statistical meaning.
"""

from pathlib import Path
import sys

import numpy as np
import pdfplumber

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate

OUT = Path(__file__).parent
CYAN, MAGENTA, RED, YELLOW = (0, 1, 1), (1, 0, 1), (1, 0, 0), (1, 1, 0)


def paths(source, name):
    with pdfplumber.open(source / (name + ".pdf")) as doc:
        page = doc.pages[0]
        # Legends contain horizontal line samples, wider than the 8.25 pt
        # horizontal pieces in the data. Curved paths are split independently.
        return page.curves + [q for q in page.lines if q["width"] <= 8.251]


def series(items, fig, direction, time, colour, box, extent, intervals=40):
    left, right, top, bottom = box
    low, high, maximum, minimum = extent
    x_axis = calibrate((left, right), (low, high))
    y_axis = calibrate((top, bottom), (maximum, minimum))
    points = []
    widths = set()
    for q in items:
        if q["stroking_color"] != colour:
            continue
        if q["x0"] < left - 0.12 or q["x1"] > right + 0.12:
            continue
        if q["top"] < top - 0.12 or q["bottom"] > bottom + 0.12:
            continue
        if fig == "22" and (q["top"] > bottom - 1) != (direction == "rev"):
            continue
        if direction == "main" and q["x0"] > 128 and q["top"] > 149:
            continue
        widths.add(q["linewidth"])
        points.extend(q["pts"])
    if len(widths) != 1:
        raise ValueError(f"{fig} {time} {direction}: ambiguous line widths {widths}")
    xy = np.array(sorted(set(points)))
    x, y = xy.T
    if max(abs(x[0] - left), abs(x[-1] - right)) > 0.15 or np.max(np.diff(x)) > 14.0:
        raise ValueError(
            f"Path incomplete in Fig. {fig} {time} {direction}: {x[0], x[-1]}"
        )
    # More than one vertex can lie in the same column after rounding.
    columns, inverse = np.unique(x, return_inverse=True)
    mid = np.bincount(inverse, weights=y) / np.bincount(inverse)
    half = widths.pop() / 2 + 0.13
    for s in np.linspace(low, high, intervals + 1):
        cx = left + (s - low) / (high - low) * (right - left)
        cy = np.interp(cx, columns, mid)
        yield dict(
            figure=fig,
            direction=direction,
            T_f=time,
            x=round(s, 9),
            published=round(float(y_axis(cy)), 10),
            dx=round(float(abs(x_axis.deriv()(cx)) * half), 10),
            dy=round(float(abs(y_axis.deriv()(cy)) * half), 10),
        )


def ground_markers(items):
    # The marker is an equilateral triangle. The ordinate corresponds to
    # its centroid and the abscissa to an integer tick. The leftmost
    # visible triangle of the main panel is at -6. Omit the legend sample.
    panels = [
        ("ground", 8.0, 54.25, 401.417, 11.667, 222.417, 7, -80.0, -250.0),
        ("ground_a", 4.5, 128.75, 212.583, 149.917, 200.25, 2, -158.0, -164.0),
        ("ground_b", 4.5, 245.25, 329.083, 149.917, 200.25, 2, -158.0, -164.0),
    ]
    for name, size, left, right, top, bottom, n, high, low in panels:
        x = calibrate((left, right), (-n, n))
        y = calibrate((top, bottom), (high, low))
        found = {}
        for q in items:
            if (
                q["stroking_color"] != 0
                or len(q["pts"]) != 4
                or abs(q["width"] - size) > 0.02
            ):
                continue
            cx, cy = np.mean(q["pts"][:3], axis=0)
            k = round(float(x(cx)))
            if abs(x(cx) - k) > 0.01 or abs(k) > n or not top < cy < bottom:
                continue
            if k in found and abs(found[k] - cy) > 1e-3:
                raise ValueError(f"Ambiguous triangle at {k}")
            found[k] = cy
        if sorted(found) != list(range(-6 if n == 7 else -2, n + 1)):
            raise ValueError(f"Missing ground-state markers in {name}")
        for k, cy in sorted(found.items()):
            yield dict(
                figure="21",
                direction=name,
                T_f="",
                x=float(k),
                published=round(float(y(cy)), 10),
                dx=0.0,
                dy=round(float(abs(y.deriv()(cy)) * 0.13), 10),
            )


def extract(source: Path):
    main = paths(source, "Crossover_inset")
    yield from ground_markers(main)
    for t, col in ((1, YELLOW), (10, MAGENTA), (100, CYAN)):
        yield from series(
            main,
            "21",
            "main",
            t,
            col,
            (54.25, 401.417, 11.667, 222.417),
            (-7.0, 7.0, -80.0, -250.0),
            70,
        )
    for t, col in ((100, CYAN), (250, RED)):
        for name, x0, x1 in (("fwd", 128.75, 212.583), ("rev", 245.25, 329.083)):
            yield from series(
                main,
                "21",
                name,
                t,
                col,
                (x0, x1, 149.917, 200.25),
                (-2.0, 2.0, -158.0, -164.0),
            )
    pairing = paths(source, "Crossover_Pairing_final")
    for t, col in ((100, CYAN), (250, RED)):
        for direction in ("fwd", "rev"):
            yield from series(
                pairing,
                "22",
                direction,
                t,
                col,
                (49.167, 396.417, 10.917, 215.167),
                (-2.0, 2.0, 0.01, 0.0),
            )
    for fig, key, limits, panels in (
        (
            "23",
            "energy",
            (-300.0, -600.0),
            [(35.917, 218.5, 11.417, 102.667), (219.0, 401.667, 11.417, 102.75)],
        ),
        (
            "24",
            "pairing",
            (0.5, 0.2),
            [(27.25, 177.167, 11.083, 101.083), (177.417, 326.417, 11.417, 100.75)],
        ),
    ):
        items = paths(source, "Dynamic_trap_" + key)
        for t, box in zip((100, 200), panels, strict=True):
            for direction, col in (("inc", CYAN), ("dec", MAGENTA)):
                yield from series(
                    items, fig, direction, t, col, box, (0.1, 0.25, *limits), 60
                )


def main(source: Path, folder: Path = OUT):
    write_rows(
        folder / "published_1005_5284_ramps.csv",
        list(extract(source)),
        lineterminator="\n",
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
