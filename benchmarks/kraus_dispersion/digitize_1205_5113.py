"""Read the vector drawings in the source of Kraus and Osborne, arXiv:1205.5113v1.

The marker centres and frame are quantized in increments of at most
0.053 PDF points. Use 0.11 pt for the ordinate including calibration.
For the surfaces we allow 0.18 pt for the height, base plane and scale
combined (a grid step is at most 0.063 pt). These are reading bounds.
No calculated spectrum is used to locate a point or identify a branch.
"""

from collections import defaultdict, deque
from pathlib import Path
import sys

import numpy as np
import pdfplumber
from scipy.spatial import cKDTree

from gaussianx.experiment import write_rows


PARAMETERS = {
    2: [(-4, 1), (-2, 2), (-4, 3)],
    3: [(4, 0), (4, -3), (4, -4)],
}
HERE = Path(__file__).parent


def point(fig, column, symbol, i, j, omega, uncertainty):
    u, mu = PARAMETERS[fig][column]
    return dict(figure=fig, u=u, mu=mu, symbol=symbol, i=i, j=j,
                omega=f"{omega:.8f}", bound=f"{uncertainty:.8f}")


def cuts(page, fig):
    # In Fig. 2 the panels without labels have ticks at 0, 1, 2 and
    # half a division above the last tick. Carry over the first tick unit.
    frames = sorted((q["x0"], q["x1"], q["y0"]) for q in page.lines
                    if q["width"] > 180 and q["y0"] > 230)
    markers = [q for q in [*page.curves, *page.rects]
               if isinstance(q["stroking_color"], tuple) and q["width"] < 6]
    for col in range(3):
        left = [f for f in frames if 215 * col < f[0] < 215 * col + 60]
        x0, x1, y0 = min(left, key=lambda f: f[2])
        y1 = max(f[2] for f in left)
        ticks = [q for q in page.lines if abs(q["x0"] - x0) < .01 and 1 < q["width"] < 3]
        scale = (y1 - y0) / (3.5 if fig == 2 and col == 0 else 2.5)
        step = scale if fig == 2 else scale / 2
        ticks = sorted(q["y0"] for q in ticks if q["y0"] >= y0 - .01 and q["height"] == 0)
        np.testing.assert_allclose(ticks, np.arange(y0, y1 + .01, step), atol=.065)
        seen = set()
        for q in markers:
            x = (q["x0"] + q["x1"]) / 2
            y = (q["y0"] + q["y1"]) / 2
            i = (x - x0) * 31 / (x1 - x0)
            if not .5 < i < 31.5:
                continue
            assert abs(i - round(i)) < .01
            if q["object_type"] == "rect":
                symbol = "square"
            elif q["path"][1][0] == "c":
                symbol = "circle"
            elif len(q["pts"]) == 5:
                symbol = "flat_diamond" if q["stroking_color"][0] == .349 else "diamond"
            else:
                symbol = "flat_triangle"
                # Matlab's inverted triangle is centred at its centroid.
                y = (q["y0"] + 2 * q["y1"]) / 3
            assert (symbol, round(i)) not in seen
            seen.add((symbol, round(i)))
            yield point(fig, col, symbol, round(i), 1, (y - y0) / scale, .11 / scale)
        assert len(seen) == 31 * (4 if fig == 3 and col else 3)


def surfaces(page, fig, col):
    # In each projection the two edges through (1,1,0) run to the
    # extremal abscissae of the box. The vertical scale comes from its
    # labelled z axis. The mesh covers indices 1,...,30 in each direction.
    lines = [q for q in page.lines if q["y0"] < 235 and (q["x0"] > 320) == bool(col)]
    axes = [q for q in lines if q["stroking_color"] == 0 and q["width"] + q["height"] > 90]
    a, b = axes[18:20]
    assert abs(a["x0"] - b["x1"]) < .005 and abs(a["y0"] - b["y0"]) < .005
    origin = np.array([a["x0"], a["y0"]])
    step_x = np.array([a["width"], a["height"]]) / 30
    step_y = np.array([-b["width"], b["height"]]) / 30
    ticks = [a["y0"] for a in axes[12:17:2]]
    scale = (ticks[2] - ticks[0]) / 2
    assert abs(ticks[1] - ticks[0] - scale) < .066
    mesh = [q for q in lines if q["stroking_color"] == .4]
    # A vertex is shared by the adjacent faces. Repeated copies have
    # sub-millipoint roundoff. Infer indices from the projected edges.
    pts = np.array([(x, page.height - y) for q in mesh for x, y in q["pts"]])
    ids = np.array([min(nb) for nb in cKDTree(pts).query_ball_point(pts, .003)])
    adj = defaultdict(set)
    for r, s in ids.reshape(-1, 2):
        if pts[r, 0] > pts[s, 0]:
            r, s = s, r
        dx = pts[s, 0] - pts[r, 0]
        if abs(dx - step_x[0]) < .066:
            di, dj = 1, 0
        elif abs(dx + step_y[0]) < .066:
            di, dj = 0, -1
        else:
            continue  # clipped edge
        adj[r].add((s, di, dj))
        adj[s].add((r, -di, -dj))
    start = ids[np.argmin(pts[:, 0])]
    indices = {start: (1, 30)}
    queue = deque([start])
    while queue:
        r = queue.popleft()
        i, j = indices[r]
        for s, di, dj in adj[r]:
            idx = (i + di, j + dj)
            if s in indices:
                assert indices[s] == idx
            else:
                indices[s] = idx
                queue.append(s)
    assert len(set(indices.values())) == len(indices)
    for r, (i, j) in sorted(indices.items(), key=lambda p: p[1]):
        base = origin + (i - 1) * step_x + (j - 1) * step_y
        assert abs(pts[r, 0] - base[0]) < .12 and 1 <= i <= 30 and 1 <= j <= 30
        yield point(fig, col, "surface", i, j, (pts[r, 1] - base[1]) / scale, .18 / scale)


def main(source):
    rows = []
    for fig, sign in ((2, "uneg"), (3, "upos")):
        with pdfplumber.open(source / f"Excitations_{sign}.pdf") as doc:
            page = doc.pages[0]
            rows.extend(cuts(page, fig))
            for col in [0, 2]:
                data = list(surfaces(page, fig, col))
                print(fig, col, len(data))
                rows.extend(data)
    write_rows(HERE / "published_1205_5113.csv", rows, list(rows[0]), lineterminator="\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
