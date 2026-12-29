r"""Read the curves and markers of `arXiv:2003.13695` from the bitmaps in its TeX source.

    curl -L https://arxiv.org/e-print/2003.13695v3 | tar -xz -C <source>
    python benchmarks/cavity_ferroelectric/digitize_2003_13695.py <source>

Writes `data/published.csv`. Needs the `digitize` extra.
"""

import sys
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, centres, dominant, embedded_images, ink, line_crossings

DATA = Path(__file__).resolve().parent / "data"

# Columns and rows of two points on each axis, and the values there. The bitmaps round the positions of frames and
# ticks to steps of up to four pixels, but not those of the curves. Therefore we choose the axes, within about four
# pixels of the ticks, for which the curves agree best with ours in Figs. 4, 6, 7, 12 and 14, the green lines with
# r S + S^2 in Fig. 8(a), and the markers for U = 1 in Fig. 8(b) with those of Fig. 3(c).
AXES = {
    "3c": Axes((397, 1637.5), (2280, 1222), (-250, 100), (0, 5)),
    "3c inset": Axes((1251.7, 1597.3), (1777.5, 1128.5), (-100, 0), (5, 25)),
    "4": Axes((60.75, 1431.96), (1403.59, 33.29), (0, 7), (0, 7)),
    "6a": Axes((61.11, 1431.3), (1415.48, 45.51), (0, 7), (0, 7)),
    "6b": Axes((61.14, 1431.26), (1407.53, 37.5), (0, 7), (0, 7)),
    "6c": Axes((61.23, 1431.27), (1407.51, 37.47), (0, 7), (0, 7)),
    "6d": Axes((117.22, 1435.48), (1359.44, 41.51), (0, 7), (0.5, 1)),
    "6e": Axes((167.76, 1413.92), (1295.45, 49.42), (0, 7), (0.69, 1.01)),
    "6f": Axes((139.9, 1420.75), (1282.7, 82.22), (0, 7), (0.5, 1)),
    "7a": Axes((38.5, 319.36), (419.46, 60.62), (0, 1), (0, 0.5)),
    "7b": Axes((61.69, 343.53), (421.34, 11.12), (0, 1), (-0.08, 0)),
    "8a r=-20": Axes((87.5, 674.31), (296.65, 22.48), (0, 10), (-100, 0)),
    "8a r=-40": Axes((104.68, 692.44), (296.58, 11.6), (0, 10), (-400, -200)),
    "8a r=-60": Axes((89.45, 678.17), (297.56, 11.13), (0, 10), (-900, -300)),
    **{f"8b U={U}": Axes((34.7, 1322.1), (428.5, 60.5), (-500, 0), (0, 5)) for U in (1, 2, 3)},
    "12 g=0.5": Axes((34.17, 1226.12), (557.1, 124.52), (0, 5), (0.935, 0.94)),
    "12 g=1.5": Axes((33.41, 1227.33), (562.12, 41.06), (0, 5), (0.71, 0.73)),
    "12 g=4": Axes((33.53, 1227.26), (446.39, 233.76), (0, 5), (0.39, 0.4)),
    "14": Axes((151.43, 1407.67), (1007.58, 110.57), (0, 7), (0, 2)),
}
FAMILIES = ("TM2", "TM1", "SS", "AS2", "AS1"), ("RTM5", "RTM4", "RTM3", "RTM2", "RTM1")  # columns of Fig. 9
PROFILE_LIMITS = (-2.08, 2.08), (-1, 1)  # z and the height at the frames of the panels in Figs. 9 to 11
PROFILE_PIXELS = {"9": (715, 213), "10": (591, 179), "11c": (574, 172), "11d": (553, 167)}  # sizes of these panels
BLACK, PURPLE, ORANGE = (0, 0, 0), (160, 60, 100), (180, 60, 30)
IN_PLANE, OUT_OF_PLANE = (212, 68, 46), (45, 62, 215)
DISPERSIONS = {  # file, number of the bitmap, and a point from which each curve is followed to the right
    "4": ("fig4", 0, {"upper": (1.5, 3.92), "longitudinal": (0, 3.64), "lower": (0, 0.05)}),
    "6a": ("fig6", 3, {"TM2": (0, 5.0), "SS": (0, 4.1), "L": (0, 3.64)}),
    "6b": ("fig6", 0, {"TM1": (0, 4.97), "AS2": (0, 3.65), "AS1": (1.2, 0.27)}),
    "6c": ("fig6", 4, {"TE1": (0, 4.97), "TE0": (0, 4.1)}),
    "6d": ("fig6", 1, {"RTM4": (0, 0.967), "RTM2": (0, 0.904), "RTM0": (0, 0.536)}),
    "6e": ("fig6", 2, {"RTM5": (0, 0.978), "RTM3": (0, 0.947), "RTM1": (0, 0.801)}),
    "6f": ("fig6", 5, {
        "RTE5": (0, 0.978), "RTE4": (0, 0.967), "RTE3": (0, 0.947),
        "RTE2": (0, 0.904), "RTE1": (0, 0.801), "RTE0": (0, 0.536),
    }),
    "12 g=0.5": ("fig8", 2, {"RTM0": (0, 0.9376)}),
    "12 g=1.5": ("fig8", 1, {"RTM0": (0, 0.7117)}),
    "12 g=4": ("fig8", 0, {"RTM0": (0, 0.3843)}),
}  # fmt: skip
LOSS = {"1": (30, 54, 222), "0.5": (174, 54, 90), "0.1": (66, 174, 90), "0.01": (222, 54, 42)}
ENERGY = {"1": (228, 61, 39), "3": (39, 60, 226), "bulk": (56, 177, 32)}
THICKNESS = {"4": (57, 0, 228), "3": (0, 145, 0), "2": (230, 173, 0), "1": (232, 0, 0)}


def table(panel: str, curve: str, points) -> pd.DataFrame:
    """Values at the `points`, rows of a column and a row of the bitmap, between the ends of the horizontal axis."""
    x, y = AXES[panel].values(np.asarray(points, float)).T
    values = pd.DataFrame({"panel": panel, "curve": curve, "x": x, "y": y})
    return values[values["x"].between(*AXES[panel].x_values)]


def lines(image: np.ndarray, color: tuple, step: int, thickness: tuple, *, steep: bool = False) -> np.ndarray:
    """Points of the lines of one color on every `step`-th column of pixels and, if `steep`, also on such rows."""
    share = ink(image, color, 45)
    points = line_crossings(image, share, range(step, share.shape[1], step), thickness)
    if steep:
        turned = line_crossings(image.swapaxes(0, 1), share.T, range(step, share.shape[0], step), thickness)
        points = np.concatenate([points, turned[:, ::-1]])
    return points


def follow(points: np.ndarray, column: float, row: float, reach: float = 12) -> np.ndarray:
    """Points of the smooth line that begins at the given place."""
    line, slope = [(column, row)], 0.0
    for column in np.unique(points[points[:, 0] > column, 0]):
        rows = points[points[:, 0] == column, 1]
        distance = column - line[-1][0]
        expected = line[-1][1] + slope * distance
        nearest = rows[np.abs(rows - expected).argmin()]
        if abs(nearest - expected) < reach:
            slope = (nearest - line[-1][1]) / distance
            line.append((column, nearest))
    return np.array(line[1:])


def dispersions(source: Path) -> Iterator[pd.DataFrame]:
    """Solid lines of Figs. 4, 6 and 12 where they do not touch others, with the RTM and RTE lines from Fig. 6(d-f)."""
    for panel, (file, number, starts) in DISPERSIONS.items():
        image = embedded_images(source / f"{file}.pdf")[number]
        colors = (BLACK,) if panel == "4" else (PURPLE, ORANGE)
        points = np.concatenate([lines(image, color, 20, (3.5, 9)) for color in colors])
        points = points[points[:, 1] > 45]  # without the upper frame line
        for curve, start in starts.items():
            yield table(panel, curve, follow(points, *AXES[panel].positions(np.array([start], float))[0]))


def colored(source: Path) -> Iterator[pd.DataFrame]:
    """Lines with a color of their own: Figs. 7, 8(a) and 14."""
    for panel, image in zip(("7a", "7b"), embedded_images(source / "fig_app_loss.pdf"), strict=True):
        for Omega, color in LOSS.items():
            yield table(panel, Omega, lines(image, color, 5, (0.8, 3)))
    for r, image in zip((-20, -40, -60), embedded_images(source / "fig9.pdf"), strict=False):
        for d, color in ENERGY.items():
            yield table(f"8a r={r}", d, lines(image, color, 8, (1, 5), steep=True))
    (image,) = embedded_images(source / "fig10.pdf")
    for d, color in THICKNESS.items():
        yield table("14", d, lines(image, color, 20, (2, 9)))
    yield table("14", "bulk", lines(image[60:120, 170:1400], BLACK, 20, (2, 9)) + (170, 60))


def boundaries(source: Path) -> Iterator[pd.DataFrame]:
    """Green markers of Figs. 3(c) and 8(b), and their dashed lines for the bulk, which we list at y = 0."""
    images = embedded_images(source / "fig9.pdf")
    panels = {"3c": (embedded_images(source / "fig3.pdf")[0], 698)}
    panels |= {f"8b U={U}": (images[k], column) for U, k, column in ((1, 4, 897), (2, 3, 485), (3, 5, 136))}
    for panel, (image, dashed) in panels.items():
        label, _ = ndimage.label(dominant(image, "green", 35))
        discs = [box for i, box in enumerate(ndimage.find_objects(label), 1) if np.sum(label[box] == i) > 100]
        middles = np.array([[(side.start + side.stop - 1) / 2 for side in box[::-1]] for box in discs])
        inset = (middles[:, 0] > 1240) & (panel == "3c")
        yield table(panel, "slab", middles[~inset])
        if inset.any():
            yield table("3c inset", "slab", middles[inset])
        bottom, top = AXES[panel].y
        strip = ink(image[round(top) : round(bottom), dashed - 12 : dashed + 13], BLACK, 60).sum(axis=0)
        yield table(panel, "bulk", [(dashed - 12 + np.average(np.arange(25), weights=strip), bottom)])


def profiles(source: Path) -> Iterator[pd.DataFrame]:
    """The mode functions of Figs. 9, 10 and 11(c, d) between the frame lines at z = -2.08 and 2.08.

    Fig. 9 has no scale, and the captions state no normalization. Therefore the heights are fractions of the panel, from
    -1 at the lower frame line to 1 at the upper one.
    """
    (sheet,) = embedded_images(source / "figapp1.pdf")
    cuts = (60, 310, 537, 760, 988, 1236), (60, 307, 538, 769, 1000, 1236)
    panels = {}
    for i, (left, right) in enumerate(((105, 855), (940, 1690), (1774, 2520), (2600, 3332))):
        for name, (top, bottom) in zip(FAMILIES[i // 2], pairwise(cuts[min(i, 1)]), strict=True):
            panels[f"9 {name} {('low', 'high')[i % 2]}"] = sheet[top:bottom, left:right].copy()
    for name, image in panels.items():
        if name.startswith(("9 TM2", "9 RTM5")):
            image[50:130, 20:100] = 255  # the legend
    modes = "RTE3", "TE1", "RTE2", "TE0", "RTE5", "RTE4", "RTE1", "RTE0"
    panels |= {f"10 {mode}": image for mode, image in zip(modes, embedded_images(source / "figapp2.pdf"), strict=True)}
    _, panels["11d"], panels["11c"], _ = embedded_images(source / "fig7.pdf")
    for panel, image in panels.items():
        dark = image.max(axis=-1) < 128
        (left, right), (top, bottom) = (centres(dark.mean(axis=i) > 0.5)[[0, -1]] for i in (0, 1))
        axes = Axes((left, right), (bottom, top), *PROFILE_LIMITS)
        for curve, color in (("in-plane", IN_PLANE), ("out-of-plane", OUT_OF_PLANE)):
            x, y = axes.values(lines(image, color, 7, (1.5, 8), steep=True)).T
            yield pd.DataFrame({"panel": panel, "curve": curve, "x": x, "y": y})


if __name__ == "__main__":
    source = Path(sys.argv[1])
    tables = [*boundaries(source), *dispersions(source), *colored(source), *profiles(source)]
    write_rows(DATA / "published.csv", pd.concat(tables), float_format="%.6g")
