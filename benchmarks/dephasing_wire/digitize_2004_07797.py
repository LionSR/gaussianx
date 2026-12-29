r"""Read Figs. 2, 3, 5 and S3 of `arXiv:2004.07797` from the files in its TeX source.

    curl -L https://arxiv.org/e-print/2004.07797v5 | tar -xz -C <source>
    python benchmarks/dephasing_wire/digitize_2004_07797.py <source>

Writes `data/published.csv`. Needs the `digitize` extra.
"""

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, dominant, embedded_images, on_scale, strokes

DATA = Path(__file__).resolve().parent / "data"

BLUE, ORANGE, YELLOW, PURPLE = (0, 0.447, 0.741), (0.851, 0.325, 0.098), (0.929, 0.694, 0.125), (0.494, 0.184, 0.557)
TEAL, RUST, VIOLET = (0.106, 0.62, 0.467), (0.851, 0.373, 0.008), (0.459, 0.439, 0.702)
RED, STEEL, GREEN = (0.894, 0.102, 0.11), (0.216, 0.494, 0.722), (0.302, 0.686, 0.29)
# Fig. 3(b, c) is drawn in CMYK.
MINT, NAVY, SCARLET = (0.789, 0.109, 0.832, 0.008), (0.879, 0.766, 0, 0), (0, 0.988, 1, 0)

RATES = np.array([0.01, *np.arange(1, 11) / 2, *np.arange(2, 15) * 3.0])  # gamma / J in Fig. 3(a, b)


class Panel(NamedTuple):
    file: str
    axes: Axes  # corners of the frame
    curves: dict[str, tuple[tuple[float, ...], int]]  # color of a curve, and number of points of its line or symbol
    step: float | None = None  # The abscissas are multiples of it.


PANELS = {
    "2a": Panel(
        "Lindblad.pdf", Axes((249.784, 837.686), (211.444, 477.599), (0, 120), (0.28, 0.14)),
        {"2": (BLUE, 122), "10": (ORANGE, 122), "25": (YELLOW, 122), "50": (PURPLE, 122)}, 1,
    ),
    "2a inset": Panel(
        "Lindblad.pdf", Axes((505.014, 811.318), (290.341, 443.487), (40, 200), (0.231, 0.229)),
        {"steady state": ((0,), 160)}, 1,
    ),
    "2b": Panel(
        "Lindblad.pdf", Axes((246.345, 507.217), (577.795, 795.435), (-2, 6), (-2, -10)), {"1": (BLUE, 999)},
    ),
    "2c": Panel(
        "Lindblad.pdf", Axes((574.14, 855.068), (547.326, 821.346), (40, 200), (4e-5, -5e-6)),
        {"15": (TEAL, 801)}, 0.2,
    ),
    "2c inset": Panel(
        "Lindblad.pdf", Axes((672.678, 835.14), (558.987, 721.668), (5, 25), (-2, -10)),
        {"15": (TEAL, 103), "30": (RUST, 103), "45": (VIOLET, 103)}, 0.2,
    ),
    "3a": Panel(
        "NESS_v2.pdf", Axes((250.578, 833.174), (46.815, 469.293), (-2, 42), (0.22, -0.02)),
        {"250": (TEAL, 2), "500": (RUST, 5), "1000": (VIOLET, 5)},
    ),
    "3b": Panel(
        "NESS_v2.pdf", Axes((258.797, 499.765), (550.467, 758.707), (-1, 40), (0.26, 0.08)),
        {"ring": (MINT, 5), "infinite chain": ((0, 0, 0, 1), 101)},
    ),
    "3c": Panel(
        "NESS_v2.pdf", Axes((601.958, 853.265), (549.626, 757.866), (-5, 5), (0.7, -0.02)),
        {"0": (NAVY, 392), "1": (SCARLET, 1000)},
    ),
    "5a": Panel(
        "SSE_new.pdf", Axes((251.868, 837.071), (8.049, 273.361), (0, 60), (0.55, -0.25)),
        {"1": (RED, 602), "2": (GREEN, 602), "3": (STEEL, 602)}, 0.1,
    ),
    "5b": Panel(
        "SSE_new.pdf", Axes((251.41, 838.188), (285.624, 473.316), (0, 60), (0.6, 0)), {"1": (BLUE, 5)}, 0.1,
    ),
    "5c": Panel(
        "SSE_new.pdf", Axes((258.336, 522.091), (568.635, 772.916), (0, 6), (-0.08, -0.16)), {"LR": (BLUE, 12)}, 0.25,
    ),
    "5d": Panel(
        "SSE_new.pdf", Axes((597.322, 859.112), (524.888, 824.333), (0, 6), (1.5, 0.8)), {"total": (BLUE, 12)}, 0.25,
    ),
    "5d inset": Panel(
        "SSE_new.pdf", Axes((710.32, 845.203), (536.754, 650.91), (0, 0.8), (1.4, 0.8)), {"thermal": (BLUE, 77)},
    ),
    "S3a": Panel(
        "NGmap.pdf", Axes((261.119, 533.28), (311.815, 515.708), (0, 8), (4e-3, -4e-3)),
        {"1e4": ((0, 0, 1), 82), "1e5": (BLUE, 82), "1e6": (ORANGE, 82)}, 0.1,
    ),
    "S3b": Panel(
        "NGmap.pdf", Axes((617.395, 890.79), (308.873, 520.889), (0, 8), (6e-2, 0)),
        {"1e4": ((0, 0, 1), 82), "1e5": (BLUE, 82), "1e6": (ORANGE, 82)}, 0.1,
    ),
}  # fmt: skip


def drawn(source: Path) -> Iterator[pd.DataFrame]:
    """Lines and symbols."""
    for panel, (file, axes, curves, step) in PANELS.items():
        paths = strokes(source / file, {name: color for name, (color, _) in curves.items()})
        for name, (_, size) in curves.items():
            chosen = [path for path in paths[name] if len(path) == size]
            if panel == "2c":  # without the dashed line, which looks the same in the file but never rises
                chosen = [path for path in chosen if np.diff(path[:, 1]).min() < 0]
            if size <= 5:  # symbols, among them crosses of two lines each
                chosen = [np.unique(path.round(4), axis=0).mean(axis=0)[None] for path in chosen]
            x, y = np.concatenate([axes.values(path) for path in chosen if axes.hold(path)]).T
            # Lines that leave the frame have further points on it, and a legend has symbols of its own.
            valid = y < axes.y_values[0]
            if step is not None:
                known = step * np.rint(x / step)
                valid &= np.abs(x - known) < 0.01 * step
            elif size <= 5:
                known = RATES[np.abs(x[:, None] - RATES).argmin(axis=1)]
                valid &= np.abs(x - known) < 0.05
            else:
                known = x
            yield pd.DataFrame({"panel": panel, "curve": name, "x": known, "y": y})[valid].drop_duplicates("x")


def momentum(source: Path) -> pd.DataFrame:
    """The red line in the inset of Fig. 3(a), which is a bitmap."""
    (picture,) = embedded_images(source / "NESS_v2.pdf")
    axes = Axes((132.5, 396.5), (29.0, 172.5), (-0.5, 0.5), (1, 0.5))
    red = dominant(picture, "red", 90)
    red[135:155, :55] = False  # the legend
    points = []
    for column in range(3, 527):
        rows = np.flatnonzero(red[:, column])
        if 0 < len(rows) <= 6 and np.ptp(rows) == len(rows) - 1:  # not on the steps at the Fermi edges
            points.append((column, rows.mean()))
    x, y = axes.values(np.array(points)).T
    return pd.DataFrame({"panel": "3a inset", "curve": "1", "x": x, "y": y})


def correlation_map(source: Path) -> pd.DataFrame:
    """Fig. S3(c). Its color bar goes from 0 to -0.015."""
    picture, bar, _ = embedded_images(source / "NGmap.pdf")
    rows, columns = (((np.arange(11) + 0.5) * size / 11).astype(int) for size in picture.shape[:2])
    value = -0.015 * on_scale(picture[np.ix_(rows, columns)], bar[:, bar.shape[1] // 2])
    j, i = (sites.ravel() for sites in np.mgrid[5:-6:-1, -5:6])
    return pd.DataFrame({"panel": "S3c", "curve": j.astype(str), "x": i, "y": value.ravel()})


if __name__ == "__main__":
    source = Path(sys.argv[1])
    table = pd.concat([*drawn(source), momentum(source), correlation_map(source)])
    # Adding zero removes the sign of -0.0.
    write_rows(DATA / "published.csv", table.assign(x=table["x"].round(5) + 0.0, y=[f"{y:.6g}" for y in table["y"]]))
