"""Recover vector coordinates from the five figure PDFs of arXiv:2006.03032v3."""

from collections import defaultdict
import csv
from pathlib import Path
import re
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / ".cache/arxiv/2006.03032v3"

# First labelled tick, last labelled tick and number of ticks on each axis;
# each endpoint is (local drawing coordinate, physical value).
AXES = {
    "4a": ((66, -30, 686, 0, 7), (314, 0, 314 - 310 * 0.5 / 0.55, 0.5, 6)),
    "4b": ((77, -30, 697, 0, 7), (314, 0.30, 314 - 310 * 0.20 / 0.21, 0.5, 5)),
    "5a": ((66, -100, 531, 0, 6), (407, 0, 407 - 402.5 * 0.5 / 0.55, 0.5, 6)),
    "inset": ((104.5, -100, 543, 0, 6), (402.5, -0.05, 14.5, 0.05, 3)),
    "5b": (
        (77, -100, 542, 0, 6),
        (314 - 310 * 0.02 / 0.19, 0.35, 314 - 310 * 0.17 / 0.19, 0.5, 4),
    ),
    "6": ((63.5, 0, 528.5, 5, 6), (324.5, 0, 12, 0.5, 6)),
}


def strokes(filename):
    """Read isolated q ... cm ... S Q strokes in these Flate-compressed PDFs."""
    for stream in re.findall(
        rb"stream(.*?)endstream", (SOURCE / filename).read_bytes(), re.S
    ):
        try:
            data = zlib.decompress(stream.lstrip())
        except zlib.error:
            continue  # Non-Flate resources
        for block in b" ".join(data.split()).split(b"q ")[1:]:
            matrix, _, body = block.partition(b" cm ")
            if not body or len(matrix.split()) != 6:
                continue
            path, stroke, _ = body.partition(b" S Q")
            if not stroke or b" Q" in path:
                continue
            sx, _, _, sy, tx, ty = map(float, matrix.split())
            # In ordinary panels the style follows cm, in the composite it precedes q.
            yield (sx, sy, tx, ty), path.split(b" M ")[-1].split()


def extract(filename, panel):
    # The composite has three distinct scales: main, clipped legend artwork,
    # and inset. The first long polyline in each gives its local frame.
    frames = {}
    markers = defaultdict(list)
    curves = defaultdict(list)
    ticks = defaultdict(list)
    for matrix, path in strokes(filename):
        scale = matrix[:2]
        if path[-1] == b"l" and path.count(b"l") >= 10:
            frames[scale] = matrix[2:]
            curves[scale].append(np.column_stack((path[::3], path[1::3])).astype(float))
        elif len(path) == 6 and path[-1] == b"l":
            ticks[scale].append(tuple(map(float, path[:2])))
        elif path[:2] in (
            [b"-3", b"-3"],
            [b"4", b"0"],
            [b"0", b"-4"],
            [b"-2.828427", b"-2.828427"],
        ):
            markers[scale].append(matrix[2:])

    def decode(scale, name):
        origin = frames[scale]
        centres = (np.array(markers[scale]) - origin) / scale
        data = [*curves[scale], centres]
        for axis, (p, lo, q, hi, n) in enumerate(AXES[name]):
            positions = np.array(ticks[scale])[:, axis]
            for tick in np.linspace(p, q, n):
                np.testing.assert_allclose(min(abs(positions - tick)), 0, atol=0.0002)
            for points in data:
                points[:, axis] = lo + (points[:, axis] - p) * (hi - lo) / (q - p)
        return data

    if panel == "5a":
        main, _, inset = frames
        return decode(main, panel), decode(inset, "inset")
    (main,) = frames
    return decode(main, panel)


def series():
    for panel, filename in [
        ("4a", "Fig3a.pdf"),
        ("4b", "Fig3b.pdf"),
        ("5a", "Fig4a-combined.pdf"),
        ("5b", "Fig4b.pdf"),
    ]:
        data = extract(filename, panel)
        if panel == "5a":
            data, inset = data
            mc = data[-1]
            squares, plus, circles, cross = np.split(inset[-1], 4)
            for points in inset:
                # The caption's extra division by N fails the overlap test.
                points[:, 1] += 0.5 + 0.004 * np.round(points[:, 0], 2)
            for main, repeated in zip(
                data, [*inset[:2], np.vstack([squares, circles])], strict=True
            ):
                print("5a max |main - inset|:", abs(main - repeated).max(axis=0))
                np.testing.assert_allclose(
                    main[:, 0], repeated[:, 0], atol=1e-4, rtol=0
                )
                np.testing.assert_allclose(
                    main[:, 1], repeated[:, 1], atol=5e-7, rtol=0
                )
            yield panel, "cutoff", 4, plus, -99.84, 0, 25
            yield panel, "cutoff", 1, cross, -99.84, 0, 25
        else:
            mc = data[-1][:-2]  # terminal square and circle are legend keys
        if panel.startswith("4"):
            blue, red, dotted, _ = data
            yield panel, "line", 4, blue, -30, 0, 101
            yield panel, "line", 1, red, -24, 0, 81
            yield panel, "dotted", 1, dotted, -30, -24 if panel == "4a" else -20, 11
            yield panel, "mc", 4, mc[:21], -30, 0, 21
            shift = -0.75 if panel == "4a" else 0
            yield panel, "mc", 1, mc[21:], -24 + shift, shift, 17
        else:
            blue, red, _ = data
            yield panel, "line", 4, blue, -67.6, 0, 66
            yield panel, "line", 1, red, -61.36, 0, 60
            yield panel, "mc", 4, mc[:25], -99.84, 0, 25
            yield (
                panel,
                "mc",
                1,
                mc[25:],
                -99.84 if panel == "5a" else -95.68,
                0,
                25 if panel == "5a" else 24,
            )

    lower, upper, markers = extract("Fig5.pdf", "6")
    for panel, line, group in zip(
        ("6a", "6b"), (lower, upper), np.split(markers, 2), strict=True
    ):
        yield panel, "line", 1, line, 0, 5, 31
        yield panel, "mc", 1, group[:16], 0, 5, 16
        yield panel, "cutoff", 1, group[16:], 0, 5, 16


def rows():
    for panel, kind, delta, points, start, end, n in series():
        grid = np.linspace(start, end, n)
        np.testing.assert_allclose(
            points[:, 0], grid, atol=0.0001, rtol=0, err_msg=f"{panel} {kind} {delta}"
        )
        if kind == "line":
            np.testing.assert_allclose(
                points[0 if panel[0] == "6" else -1, 1], 0.5, atol=2e-7
            )
        for x, y in zip(grid, points[:, 1], strict=True):
            yield (*panel, kind, delta, f"{x:.14g}", f"{y:.10f}")


if __name__ == "__main__":
    result = list(rows())
    with (HERE / "published.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            ["figure", "panel", "kind", "delta", "coordinate", "magnetization"]
        )
        writer.writerows(result)
