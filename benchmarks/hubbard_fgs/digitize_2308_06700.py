r"""Read theoretical curves and numerical references from arXiv:2308.06700v1.

Run with the path to the v1 PDF. The main axes on pages 4–6 contain vector
paths. Labelled ticks set the ordinate, and the equally spaced vertices give
integer values of $U/t$. The two error panels of Fig. 4 are read independently
of both energy panels. No energy is inferred from a relative error.

The last column is a conservative allowance of 0.002 PDF points for coordinate
rounding (0.03 points for marker centres). It does not include physical errors
such as finite sampling or discretization of imaginary time.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pdfplumber

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate, misfit

OUT = Path(__file__).parent
# Left edge, vertical window and labelled ticks from bottom to top.
PANELS = {
    "1a": (75.28, 60, 140, [0, 2, 4, 6, 8]),
    "1b": (190.73, 60, 140, [0, 1, 2, 3, 4]),
    "2a": (344.97, 60, 140, [-3, -2, -1]),
    "2b": (460.42, 60, 140, [-6, -4, -2]),
    "2c": (344.97, 145, 220, [0, 0.02, 0.04]),
    "2d": (460.42, 145, 220, [0, 0.02, 0.04]),
    "3a": (78.74, 60, 140, [0, 0.1, 0.2]),
    "3b": (197.12, 60, 140, [0.2, 0.3, 0.4, 0.5]),
    "4a": (344.97, 60, 140, [-3, -2, -1]),
    "4b": (460.42, 60, 140, [-6, -4, -2]),
    "4c": (344.97, 145, 220, [0, 0.02, 0.04]),
    "4d": (460.42, 145, 220, [0, 0.02, 0.04]),
    "5a": (77.08, 53, 114, [0.1, 0.2]),
    "5b": (77.08, 115, 177, [0.2, 0.3, 0.4, 0.5]),
    "5c": (195.91, 52, 177, [0, 0.1, 0.2, 0.3, 0.4]),
    "6a": (339.31, 60, 135, [-6, -4, -2, 0]),
    "6b": (338.79, 145, 218, [0, 0.04, 0.08]),
    "6c": (460.50, 60, 135, [-6, -4, -2, 0]),
    "6d": (460.50, 145, 218, [0, 0.1, 0.2, 0.3, 0.4]),
}


def series(panel, curve):
    """Identify a path by the legend, independently of its ordinate."""
    colour = curve["stroking_color"]
    dashed = bool(curve["dash"][0])
    # Red, green, blue and black denote L = 4, 6, 8, 10 on squares.
    index = 3 if colour == 0 else int(np.argmax(colour))
    chain = {0: 20, 2: 40, 3: 60}
    sizes = [4, 6, 8, 10]
    if panel[0] == "1":
        return "FGS", (chain[index] if panel == "1a" else sizes[index]), ""
    rho = 0.25 if panel[1] in "ac" else 0.5
    if panel[0] in "24":
        if panel[1] in "ab":
            ref = "MPS" if panel[0] == "2" else "QMC"
            return ref if dashed else "FGS", (60 if panel[0] == "2" else 10), rho
        return "error", (chain[index] if panel[0] == "2" else sizes[index]), rho
    if panel[0] == "3":
        return "FGS", chain[index], rho
    if panel in ("5a", "5b"):
        return "FGS", sizes[index], rho
    if panel == "5c":
        return "FGS", 10, round(sum(colour) / 4, 2)
    if panel in ("6a", "6b"):
        rho = [0.125, 0.375, 0.25, 0.5][index]
        method = ("MPS" if dashed else "FGS") if panel == "6a" else "error"
        return method, (40 if rho in (0.125, 0.375) else 60), rho
    if panel == "6c":
        return "FGS", 10, [0.05, 0.25, 0.13, 0.5][index]
    return "FGS", 10, 0.5


def occupancy_markers(page, top, bottom, *, chain=False, left=77.084, right=170.073):
    """Locate disks, crosses, pluses and squares using their path geometry."""
    for item in page.curves + page.lines + page.rects:
        x = (item["x0"] + item["x1"]) / 2
        y = (item["top"] + item["bottom"]) / 2
        if not (left - 0.1 < x < right + 0.1 and top < y < bottom):
            continue
        i = (x - left) / (right - left) * 12
        if abs(i - round(i)) > 0.005:  # legend
            continue
        if (
            item["object_type"] == "curve"
            and item["fill"]
            and len(item["pts"]) == 6
            and 2.0 < item["width"] < 2.2
        ):
            L = 4
        elif item["object_type"] == "line" and isinstance(
            item["stroking_color"], tuple
        ):
            if item["height"] > 1 and item["width"] == 0:
                L = 8
            elif 1 < item["height"] < 1.2 and item["pts"][0][1] < item["pts"][1][1]:
                L = 6
            else:
                continue
        elif (
            item["object_type"] == "rect"
            and item["stroke"]
            and 0.95 < item["width"] < 1.1
        ):
            L = 10
        else:
            continue
        if chain:
            if L == 6:
                continue
            L = {4: 20, 8: 40, 10: 60}[L]
        yield L, round(i) - 12, y


def binding_points(page, panel, left, axis):
    """Thermodynamic circles and the two ends of each inset line.

    The square has no open circle at -0.5. Its last segment is clipped
    against the plot frame. Read circle centres independently of that
    segment. Use L=0 for an infinite lattice.
    """
    square = panel == "1b"
    right = left + 98.03
    colour = (0.748047, 0.0, 0.748047) if square else (1.0, 0.0, 1.0)
    x0 = 227.043 if square else 110.262
    ticks = sorted(
        [
            line["top"]
            for line in page.lines
            if abs(line["x0"] - x0) < 0.004
            and 67 < line["top"] < 92
            and 0.2 < line["width"] < 0.3
        ],
        reverse=True,
    )
    inset = calibrate(ticks, [3.5, 3.6] if square else [6.70, 6.75])

    def point(cal, method, L, u, y):
        return dict(
            panel=panel,
            method=method,
            L=L,
            rho="",
            U=u,
            published=f"{cal(y):.8f}",
            reading=f"{abs(cal.coef[1]) * 0.003:.8f}",
        )

    for a in page.curves:
        if not (60 < a["top"] and a["bottom"] < 140):
            continue
        mid = (a["x0"] + a["x1"]) / 2
        if (
            len(a["pts"]) == 6
            and a["fill"]
            and 3.1 < a["width"] < 3.3
            and a["stroking_color"] == colour
            and left - 0.01 <= mid <= right + 0.01
        ):
            u = (mid - right) * 10 / (right - left)
            if abs(u * 2 - round(u * 2)) < 0.003:
                yield point(
                    axis, "infinite", 0, round(u * 2) / 2, (a["top"] + a["bottom"]) / 2
                )
        if len(a["pts"]) == 3 and abs(a["x0"] - x0) < 0.005 and 26 < a["width"] < 28:
            _, L, _ = series(panel, a)
            for x, (_, y) in zip(
                [-10, -9.9 if square else -9.95], a["pts"][1:], strict=True
            ):
                yield point(inset, "inset", L, x, y)


def digitize(pdf):
    rows = []
    with pdfplumber.open(pdf) as paper:
        for panel, (left, top, bottom, labels) in PANELS.items():
            page = paper.pages[3 + (int(panel[0]) - 1) // 2]
            ticks = sorted(
                [
                    a["top"]
                    for a in page.lines
                    if abs(a["x0"] - left) < 0.02
                    and top < a["top"] < bottom
                    and a["height"] < 1.0e-5
                    and 0.7 < a["width"] < 1.4
                ],
                reverse=True,
            )
            if len(ticks) != len(labels):
                raise ValueError(f"{panel}: expected ticks for {labels}, got {ticks}")
            axis = calibrate(ticks, labels)
            if misfit(axis, ticks, labels) > 0.001:
                raise ValueError(f"{panel}: inconsistent tick spacing")

            if panel[0] == "1":
                rows.extend(binding_points(page, panel, left, axis))

            def add(method, L, rho, u, y, uncertainty=0.002):
                rows.append(
                    dict(
                        panel=panel,
                        method=method,
                        L=L,
                        rho=rho,
                        U=u,
                        published=f"{axis(y):.8f}",
                        reading=f"{abs(axis.coef[1]) * uncertainty:.8f}",
                    )
                )

            for c in page.curves:
                if not (top - 0.01 <= c["top"] and c["bottom"] <= bottom + 0.01):
                    continue
                x0 = 212.37 if panel == "5c" else left
                if abs(c["x0"] - x0) > 0.03 or c["width"] < 60:
                    continue
                pts = c["pts"]
                if panel[0] == "1":
                    if len(pts) != 12:  # open circles read separately
                        continue
                    pts = pts[1:]  # clipping adds one vertex left of the frame
                u = np.arange(
                    -10 if panel[0] == "1" else -12, -1 if panel == "5c" else 1
                )
                if panel == "6d":
                    u = -u
                xs, ys = np.array(pts).T
                if len(xs) != len(u) or np.ptp(np.diff(xs)) > 0.003:
                    raise ValueError(f"{panel}: unexpected abscissae {xs}")
                key = series(panel, c)
                for interaction, y in zip(u, ys, strict=True):
                    add(*key, interaction, y)
            if panel in ("3a", "3b"):
                right = 176.766 if panel == "3a" else 295.010
                for L, u, y in occupancy_markers(
                    page, top, bottom, chain=True, left=left, right=right
                ):
                    add("MPS", L, 0.25 if panel == "3a" else 0.5, u, y, 0.03)
            if panel in ("5a", "5b"):
                for L, u, y in occupancy_markers(page, top, bottom):
                    add("QMC", L, 0.25 if panel == "5a" else 0.5, u, y, 0.03)

    keys = [(r["panel"], r["method"], r["L"], r["rho"], r["U"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate published point")
    expected = [
        60,
        72,
        26,
        26,
        39,
        39,
        78,
        78,
        26,
        26,
        52,
        52,
        104,
        104,
        88,
        104,
        52,
        52,
        13,
    ]
    for panel, n in zip(PANELS, expected, strict=True):
        count = sum(r["panel"] == panel for r in rows)
        if count != n:
            raise ValueError(f"{panel}: expected {n} points, got {count}")
    return sorted(
        rows, key=lambda r: (r["panel"], r["method"], r["rho"], r["L"], r["U"])
    )


if __name__ == "__main__":
    write_rows(
        OUT / "published_2308_06700.csv",
        digitize(Path(sys.argv[1])),
        lineterminator="\n",
    )
