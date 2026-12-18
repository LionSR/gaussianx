r"""Extract the measured points of Boll et al. (`arXiv:1605.05661v3`) Figs. 2 and 3 from the PDF vector paths.

The figures on page 3 of the arXiv PDF are vector graphics. Marker centres and
error-bar end points are read from the path coordinates and calibrated against
the axis tick marks, so the values carry the drawing precision of the figure
and not a pixel resolution. Requires `pdftocairo` (Poppler).

```sh
curl -L -o 1605.05661v3.pdf https://arxiv.org/pdf/1605.05661v3
python benchmarks/hubbard_thermal/digitize_1605_05661.py 1605.05661v3.pdf
```

Outputs `boll_2016_fig2.csv` (spin correlation $C(d)$ at $U/t = 12.6$, both
density filters, and the quantum Monte Carlo values the paper plots with them)
and `boll_2016_fig3.csv` (loosely filtered $C(1)$, $C(2)$, $C(3)$ and the
doublon and hole fractions of both filters against $U/t$).
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from gaussianx.experiment import write_rows

HERE = Path(__file__).resolve().parent

# Fill and stroke colours of the plotted series (percent RGB, as written by pdftocairo).
BLUE_LIGHT = (59.6, 69.4, 76.9)
BLUE_DARK = (22.0, 35.3, 47.8)
RED_LIGHT = (92.9, 60.4, 61.2)
RED_DARK = (76.9, 21.6, 21.6)
GRAY = (81.6, 82.4, 81.6)
BLUE_C1 = (23.9, 50.2, 80.0)
RED_DOUBLON = (82.4, 31.0, 31.0)
STROKE_C1 = (11.8, 23.1, 43.1)
STROKE_C3 = (46.7, 54.1, 67.1)


def _rgb(text: str | None) -> tuple[float, float, float] | None:
    if text is None or not text.startswith("rgb("):
        return None
    return tuple(float(v) for v in re.findall(r"[\d.]+(?=%)", text))


def _same(colour, target) -> bool:
    return colour is not None and max(abs(a - b) for a, b in zip(colour, target)) < 0.06


def _figure_paths(svg: str, source: int) -> list[dict]:
    """Return the paths of one embedded figure with page-frame vertex coordinates."""
    start = svg.index(f'<g id="source-{source}"')
    stop = svg.find('<g id="source-', start + 10)
    group = svg[start : stop if stop > 0 else svg.index("</defs>")]
    out = []
    for match in re.finditer(r"<path ([^>]*)/>", group):
        attrs = match.group(1)
        fill = re.search(r'fill="([^"]*)"', attrs)
        stroke = re.search(r'stroke="([^"]*)"', attrs)
        d = re.search(r'(?:^| )d="([^"]*)"', attrs).group(1)
        tr = re.search(r'transform="matrix\(([^)]*)\)"', attrs)
        m = [float(v) for v in tr.group(1).split(",")] if tr else [1, 0, 0, 1, 0, 0]
        xy = np.array([float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", d)]).reshape(-1, 2)
        out.append(
            {
                "fill": _rgb(fill.group(1)) if fill else None,
                "stroke": _rgb(stroke.group(1)) if stroke else None,
                "n": len(re.findall(r"[MLCZ]", d)),
                "x": m[0] * xy[:, 0] + m[2] * xy[:, 1] + m[4],
                "y": m[1] * xy[:, 0] + m[3] * xy[:, 1] + m[5],
            }
        )
    return out


def _centre(p: dict) -> tuple[float, float, float]:
    return (
        0.5 * (p["x"].min() + p["x"].max()),
        0.5 * (p["y"].min() + p["y"].max()),
        p["x"].max() - p["x"].min(),
    )


def _ticks(paths: list[dict], *, axis: str, edge: float, length: float) -> np.ndarray:
    """Positions of the black tick marks of one length that start on a frame edge."""
    out = []
    for p in paths:
        if p["n"] != 2 or not _same(p["stroke"], (0.0, 0.0, 0.0)):
            continue
        along, across = (p["y"], p["x"]) if axis == "x" else (p["x"], p["y"])
        if abs(across[0] - across[1]) > 1e-6:
            continue
        if abs(along[0] - edge) < 1e-2 and abs(abs(along[1] - along[0]) - length) < 2e-2:
            out.append(across[0])
    return np.sort(np.unique(np.round(out, 3)))


def _markers(paths, fill, n, width, y_range=(-np.inf, np.inf)):
    rows = []
    for p in paths:
        cx, cy, w = _centre(p)
        if _same(p["fill"], fill) and p["n"] == n and abs(w - width) < 0.05 and y_range[0] < cy < y_range[1]:
            rows.append((cx, cy))
    return sorted(rows)


def _bars(paths, stroke, y_range=(-np.inf, np.inf)):
    """Vertical error bars `{x: (y_top, y_bottom)}` drawn with `stroke`."""
    out = {}
    for p in paths:
        if p["n"] == 2 and _same(p["stroke"], stroke) and abs(p["x"][0] - p["x"][1]) < 1e-6:
            if y_range[0] < p["y"].mean() < y_range[1] and abs(p["y"][0] - p["y"][1]) > 1e-6:
                out[float(p["x"][0])] = (float(p["y"].min()), float(p["y"].max()))
    return out


def _bar_at(bars: dict, cx: float, cy: float) -> tuple[float, float]:
    """Error bar whose abscissa matches the marker centre `cx`, or a zero-length bar."""
    for x, ends in bars.items():
        if abs(x - cx) < 0.05:
            return ends
    return (cy, cy)


def digitize(pdf: Path) -> tuple[list[dict], list[dict]]:
    with tempfile.TemporaryDirectory() as tmp:
        svg_path = Path(tmp) / "page3.svg"
        subprocess.run(
            ["pdftocairo", "-svg", "-f", "3", "-l", "3", str(pdf), str(svg_path)], check=True
        )
        svg = svg_path.read_text()
    sources = [int(s) for s in re.findall(r'<use xlink:href="#source-(\d+)"', svg)]
    if len(sources) != 2:
        raise RuntimeError(f"Expected two embedded figures on page 3, found {sources}.")
    fig2, fig3 = (_figure_paths(svg, s) for s in sources)

    # --- Fig. 2: C(d) against distance at U/t = 12.6 -----------------------------------
    y_frame = max(p["y"].max() for p in fig2 if p["n"] == 2 and _same(p["stroke"], (0, 0, 0)) and np.ptp(p["x"]) > 150)
    x_frame = min(p["x"].min() for p in fig2 if p["n"] == 2 and _same(p["stroke"], (0, 0, 0)) and np.ptp(p["y"]) > 100)
    xt = _ticks(fig2, axis="x", edge=y_frame, length=2.46)  # d = 1 ... 5
    yt = _ticks(fig2, axis="y", edge=x_frame, length=2.46)  # C = 0.1 ... -0.4
    if len(xt) != 5 or len(yt) != 6:
        raise RuntimeError(f"Fig. 2 tick calibration failed: {xt}, {yt}.")
    to_d = lambda x: 1.0 + (x - xt[0]) * 4.0 / (xt[-1] - xt[0])  # noqa: E731
    to_c = lambda y: 0.1 - (y - yt[0]) * 0.5 / (yt[-1] - yt[0])  # noqa: E731
    main = (-np.inf, y_frame)
    rows2 = []
    for series, kind, fill, n, width, stroke in (
        ("tight", "experiment", RED_LIGHT, 6, 4.65, RED_DARK),
        ("loose", "experiment", BLUE_LIGHT, 9, 4.11, BLUE_DARK),
        ("tight", "qmc_s0.51", RED_DARK, 6, 2.33, None),
        ("loose", "qmc_s0.61", BLUE_DARK, 9, 1.64, None),
    ):
        bars = _bars(fig2, stroke, main) if stroke else {}
        for cx, cy in _markers(fig2, fill, n, width, main):
            lo, hi = _bar_at(bars, cx, cy)
            rows2.append(
                {
                    "filter": series,
                    "kind": kind,
                    "U_over_t": 12.6,
                    "d": int(round(to_d(cx))),
                    "C": round(to_c(cy), 4),
                    "C_lo": round(to_c(hi), 4),
                    "C_hi": round(to_c(lo), 4),
                }
            )

    # --- Fig. 3: correlations and density fractions against U/t ------------------------
    frames = sorted(
        {round(float(p["y"][0]), 2) for p in fig3 if p["n"] == 2 and _same(p["stroke"], (0, 0, 0)) and np.ptp(p["x"]) > 150}
    )
    top_a, bottom_a, bottom_b = frames[0], frames[1], frames[-1]
    x_frame = min(p["x"].min() for p in fig3 if p["n"] == 2 and _same(p["stroke"], (0, 0, 0)) and np.ptp(p["y"]) > 100)
    xt = _ticks(fig3, axis="x", edge=bottom_a, length=2.99)  # U/t = 0, 6, 12, 18
    yt = _ticks(fig3, axis="y", edge=x_frame, length=2.99)
    yt_a = yt[yt < bottom_a]  # C = 0.1, 0, -0.1, -0.2
    yt_b = yt[yt > bottom_a]  # P = 0.4, 0.2, 0
    if len(xt) != 4 or len(yt_a) != 4 or len(yt_b) != 3:
        raise RuntimeError(f"Fig. 3 tick calibration failed: {xt}, {yt_a}, {yt_b}.")
    to_u = lambda x: (x - xt[0]) * 18.0 / (xt[-1] - xt[0])  # noqa: E731
    to_c = lambda y: 0.1 - (y - yt_a[0]) * 0.3 / (yt_a[-1] - yt_a[0])  # noqa: E731
    to_p = lambda y: 0.4 - (y - yt_b[0]) * 0.4 / (yt_b[-1] - yt_b[0])  # noqa: E731
    pan_a, pan_b = (top_a, bottom_a), (bottom_a, bottom_b)
    rows3 = []
    for quantity, fill, n, width, stroke in (
        ("C1", BLUE_C1, 9, 4.48, STROKE_C1),
        ("C2", BLUE_LIGHT, 6, 3.49, BLUE_DARK),
        ("C3", GRAY, 6, 4.93, STROKE_C3),
    ):
        bars = _bars(fig3, stroke, pan_a)
        for cx, cy in _markers(fig3, fill, n, width, pan_a):
            lo, hi = _bar_at(bars, cx, cy)
            rows3.append(
                {
                    "filter": "loose",
                    "quantity": quantity,
                    "U_over_t": round(to_u(cx), 3),
                    "value": round(to_c(cy), 4),
                    "lo": round(to_c(hi), 4),
                    "hi": round(to_c(lo), 4),
                }
            )
    for series, quantity, fill, n, width in (
        ("loose", "doublon", BLUE_C1, 6, 4.93),
        ("tight", "doublon", RED_DOUBLON, 6, 4.93),
        ("loose", "hole", BLUE_LIGHT, 9, 3.98),
        ("tight", "hole", RED_LIGHT, 9, 3.98),
    ):
        for cx, cy in _markers(fig3, fill, n, width, pan_b):
            v = round(to_p(cy), 4)
            rows3.append(
                {"filter": series, "quantity": quantity, "U_over_t": round(to_u(cx), 3), "value": v, "lo": v, "hi": v}
            )
    return rows2, rows3


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: digitize_1605_05661.py <arXiv PDF of 1605.05661v3>")
    rows2, rows3 = digitize(Path(sys.argv[1]))
    write_rows(HERE / "boll_2016_fig2.csv", rows2)
    write_rows(HERE / "boll_2016_fig3.csv", rows3)
    print(f"Fig. 2: {len(rows2)} rows; Fig. 3: {len(rows3)} rows")


if __name__ == "__main__":
    main()
