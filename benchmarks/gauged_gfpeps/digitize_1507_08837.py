r"""Read the numerical figures of `arXiv:1507.08837` from the files in its TeX source.

    curl -L https://arxiv.org/e-print/1507.08837v2 | tar -xz -C <source>
    python benchmarks/gauged_gfpeps/digitize_1507_08837.py <source>

Writes `data/published_points.csv` with the symbols of Figs. 10, 12 to 14 and 16 to 19, and `data/published_maps.nc`
with the color maps of Figs. 4, 6 and 8. Needs the `digitize` extra.
"""

import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image
from scipy import signal

from gaussianx.experiment import write_arrays, write_rows
from gaussianx.experiment.digitize import Axes, calibrate, embedded_images, jet, strokes

DATA = Path(__file__).resolve().parent / "data"

BLACK, RED, GREEN, BLUE = (0, 0, 0), (1, 0, 0), (0, 0.501961, 0), (0, 0, 1)
CYAN, MAGENTA = (0, 0.74902, 0.74902), (1, 0, 1)

# Vector figures: file, colors of the curves, and two ticks of each axis.
STRINGS = {"A": RED, "B": BLUE, "C": MAGENTA, "D": BLACK}
DRAWN = [
    ("10", "WilsonCorr6.pdf", {"A": BLUE, "B": GREEN, "C": RED, "D": CYAN},
     Axes((99.117, 665.703), (18.531, 482.699), (0, 9), (-5, -35))),
    ("12", "Wloops.pdf", {"B": RED}, Axes((21.387, 418.984), (3.977, 317.113), (0, 140), (70, 0))),
    ("12", "Wloops.pdf", {"C": BLUE}, Axes((455.691, 851.035), (6.011, 317.367), (0, 60), (140, 0))),
    ("12", "Wloops.pdf", {"D": BLUE}, Axes((893.184, 1287.469), (6.957, 317.477), (0, 60), (110, 20))),
    ("14", "mesons.pdf", STRINGS, Axes((36.863, 649.59), (44.676, 527.52), (0, 25), (0, -70))),
    ("16", "Wt1.pdf", {"A": BLUE}, Axes((58.266, 415.313), (10.5, 283.535), (0, 60), (200, 0))),
    ("16", "Wt1.pdf", {"B": RED}, Axes((527.965, 886.918), (10.5, 283.535), (0, 150), (80, 0))),
    ("16", "Wt1.pdf", {"C": BLUE}, Axes((58.266, 415.313), (390.457, 663.496), (0, 60), (60, 0))),
    ("16", "Wt1.pdf", {"D": BLUE}, Axes((527.965, 886.918), (390.457, 663.496), (0, 60), (100, 0))),
    ("17", "horseshoe.pdf", STRINGS, Axes((25.945, 613.395), (35.777, 522.234), (0, 20), (1, -8))),
]  # fmt: skip
ABSCISSAS = {"10": np.arange(10), "14": np.arange(1, 22, 2), "17": np.arange(1, 22, 2)}
# Sides of the loops in Figs. 12 and 16 in the order of the files. Fig. 16 has only those with an odd side.
LOOPS = np.array([(l1, l2) for l2 in range(1, 21) for l1 in range(1, 8)])

# Bitmaps: file, two ticks of each axis in pixels, abscissas of the symbols, and for each curve its color and the box
# (left, top, width, height) around a symbol that touches no other one.
CUT, TIMES = np.arange(61) / 20, np.arange(41) ** 3 / 1e4
PRINTED = [
    ("13", "increase_t.png", Axes((461.5, 3217), (166.5, 1978.5), (0, 6.4), (1, 0)), TIMES, {
        "A": ((0, 127, 0), (1996, 299, 26, 26)), "B": ((0, 0, 255), (1854, 559, 37, 37)),
        "C": ((0, 191, 191), (791, 221, 31, 31)), "D": ((255, 0, 0), (1996, 213, 38, 44)),
    }),
    ("13 inset", "increase_t.png", Axes((708, 1766), (1101, 1826), (0, 0.6), (1, 0.998)), TIMES[:19], {
        "A": ((0, 127, 0), (1004, 1096, 18, 18)), "B": ((0, 0, 255), (1418, 1230, 26, 26)),
        "C": ((0, 191, 191), (1293, 1385, 22, 22)), "D": ((255, 0, 0), (1183, 1683, 27, 32)),
    }),
    ("18", "phase_trans.png", Axes((461.5, 3217), (288.5, 1936.5), (0, 3), (1, 0)), CUT, {
        "gap": ((255, 0, 0), (1411, 285, 31, 30)), "thooft": ((255, 0, 0), (3107, 310, 37, 37)),
    }),
    ("18", "phase_trans.png", Axes((461.5, 3217), (257.5, 1936.5), (0, 3), (-2, -8)), CUT, {
        "wilson": ((0, 0, 255), (2328, 446, 34, 34)), "meson": ((0, 0, 255), (2374, 154, 34, 34)),
    }),
    ("19", "Wilson_diagonal.png", Axes((461.5, 3217), (475.5, 1978.5), (0, 2), (1.5e-3, 0)), CUT[:41], {
        "wilson": ((0, 0, 255), (1891, 1379, 34, 34)),
    }),
]  # fmt: skip

# Fig. 4: first and last row and column of the panels in the two bitmaps, one below the other.
PANEL_ROWS, PANEL_COLUMNS = [(29, 158), (210, 339)], [(77, 203), (243, 369), (409, 535)]
# Fig. 6: edges (left, right, top, bottom) of the maps and of their color bars, and two ticks of the bars.
CORRELATORS = {
    "normal": ((102, 746, 80, 771), (796, 828, 79, 785), ((135.5, 740.5), (-5, -50))),
    "pair": ((1008, 1652, 80, 771), (1700, 1733, 78, 773), ((157.5, 723.5), (-15, -50))),
}
# Fig. 8: end of the first cell and size of the cells, for the columns and the rows, and first and last row of the color
# bar, which is read in the column BAR.
BAR = 698
GAPS = {
    (0, 6): ((106.30, 5.669), (53.91, 5.252), (50, 577)), (0, 8): ((106.86, 5.690), (51.58, 5.261), (50, 575)),
    (1, 6): ((106.85, 5.680), (51.61, 5.250), (50, 574)), (1, 8): ((106.85, 5.680), (51.66, 5.280), (50, 577)),
}  # fmt: skip


def is_symbol(path: np.ndarray) -> bool:
    """A closed symbol, or the falling diagonal, which every cross and every star has once."""
    return len(path) > 2 or np.prod(path[1] - path[0]) > 1


def loops(x: np.ndarray, size: np.ndarray) -> list[int]:
    """Position in the list `size` of areas or perimeters for each of the symbols, which are in the same order.

    The symbols lie on a raster of up to 0.8, and Fig. 12 has a few symbols fewer than loops.
    """
    found = []
    for value in x:
        first = found[-1] + 1 if found else 0
        found.append(first + int(np.argmax(np.abs(size[first:] - value) < 0.85)))
    assert np.abs(size[found] - x).max() < 0.85
    return found


def drawn_symbols(source: Path) -> Iterator[pd.DataFrame]:
    """Symbols of the vector figures."""
    for figure, file, colors, axes in DRAWN:
        ends = np.sort([axes.x_values, axes.y_values]).T
        margin = 0.06 * np.ptp(ends, axis=0)
        for curve, paths in strokes(source / file, colors, fills=True).items():
            # The point of a triangle is the mean of its corners.
            middles = [np.unique(path, axis=0).mean(axis=0) for path in paths if is_symbol(path)]
            points = axes.values(np.array(middles))
            x, y = points[((points > ends[0] - margin) & (points < ends[1] + margin)).all(axis=1)].T
            table = pd.DataFrame({"figure": figure, "curve": curve, "x": x, "y": y})
            if figure in ABSCISSAS:
                nearest = ABSCISSAS[figure][np.abs(x[:, None] - ABSCISSAS[figure]).argmin(axis=1)]
                yield table.assign(x=nearest)[np.abs(x - nearest) < 0.1]  # without the symbol of the legend
            else:
                drawn = LOOPS if figure == "12" else LOOPS[(LOOPS % 2).any(axis=1)]
                size = drawn.prod(axis=1) if curve == "B" else 2 * drawn.sum(axis=1)
                found = loops(x, size)
                yield table.assign(x=size[found], l1=drawn[found, 0], l2=drawn[found, 1])


def copies(mask: np.ndarray, symbol: np.ndarray, lefts: np.ndarray) -> Iterator[tuple[int, int] | None]:
    """Top left corners of the copies of a symbol, up to one pixel beside the given columns.

    The result is None where fewer than 70% of the pixels are there.
    """
    share = signal.fftconvolve(mask, symbol[::-1, ::-1], mode="valid") / symbol.sum()
    for left in lefts:
        row, column = np.unravel_index(share[:, left - 1 : left + 2].argmax(), (len(share), 3))
        yield (row, left - 1 + column) if share[row, left - 1 + column] > 0.7 else None


def printed_symbols(source: Path) -> Iterator[pd.DataFrame]:
    """Symbols of the bitmaps, whose abscissas are known."""
    for figure, file, axes, abscissas, curves in PRINTED:
        picture = np.array(Image.open(source / file).convert("RGB"), int)
        columns = axes.positions(np.column_stack([abscissas, 0 * abscissas]))[:, 0]
        for curve, (color, (left, top, width, height)) in curves.items():
            mask = np.abs(picture - color).sum(axis=-1) < 90
            symbol = mask[top : top + height, left : left + width]
            # The mean of the corners of the triangle lies at a third of its width.
            lefts = np.rint(columns - (width - 1) * (1 / 3 if curve == "D" else 1 / 2)).astype(int)
            points = []
            for x, column, corner in zip(abscissas, columns, copies(mask, symbol, lefts), strict=True):
                if corner is not None:
                    row, left = corner
                    points.append((x, axes.values(np.array([[column, row + (height - 1) / 2]]))[0, 1]))
                    # Each symbol is erased once it is read, because a star contains a plus sign.
                    picture[row : row + height, left : left + width][symbol] = 255
            yield pd.DataFrame(points, columns=["x", "y"]).assign(figure=figure, curve=curve)


def on_scale(pixels: np.ndarray, scale: np.ndarray, tolerance: float = np.inf) -> np.ndarray:
    """Positions of colors on a color scale, from 0 at its first to 1 at its last end, NaN for other colors."""
    colors, index = np.unique(pixels.reshape(-1, 3), axis=0, return_inverse=True)
    distance = np.abs(colors[:, None] - scale).sum(axis=-1)
    nearest = distance == distance.min(axis=1, keepdims=True)
    position = nearest @ (np.arange(len(scale)) + 0.5) / nearest.sum(axis=1) / len(scale)
    return np.where(distance.min(axis=1) > tolerance, np.nan, position)[index].reshape(pixels.shape[:-1])


def panels(source: Path) -> np.ndarray:
    """Fig. 4 as positions on the color map, which spans the range of each panel. The panels have no color bar."""
    picture = np.concatenate(embedded_images(source / "Matlab.pdf")[:2])
    positions = on_scale(picture, jet((np.arange(64) + 1) / 64))
    return np.stack([positions[r0 : r1 + 1, c0 : c1 + 1][::-1] for r0, r1 in PANEL_ROWS for c0, c1 in PANEL_COLUMNS])


def correlators(source: Path) -> np.ndarray:
    """Fig. 6 with the axes (correlator, x1, x2). It shows 49 x 49 of the 50 x 50 sites, from 0 to 48."""
    (picture,) = embedded_images(source / "realspace.pdf")
    found = []
    for (left, right, top, bottom), (bar_left, bar_right, first, last), (ticks, values) in CORRELATORS.values():
        columns, rows = np.linspace(left, right, 50).astype(int), np.linspace(bottom, top, 50).astype(int)
        # The color of a cell is the median, since thin lines of the renderer cross the map.
        colors = np.array([
            [np.median(picture[rows[j + 1] + 4 : rows[j] - 3, columns[i] + 4 : columns[i + 1] - 3], axis=(0, 1))
             for j in range(49)]
            for i in range(49)
        ])  # fmt: skip
        scale = np.median(picture[first:last, bar_left:bar_right], axis=1)
        found.append(calibrate(ticks, values)(first + on_scale(colors, scale) * len(scale) - 0.5))
    return np.stack(found)


def gaps(source: Path) -> np.ndarray:
    """Fig. 8 with the axes (t, L1, y, z), NaN for white cells and where a tick or a blurred edge changes the color."""
    found = []
    for (t, L1), (*cells, (first, last)) in GAPS.items():
        picture = np.array(Image.open(source / f"t{t}_Nh{L1}.png").convert("RGB"), int)
        # One pixel beside the middle of the cells. The frame cuts the cells at the edges.
        columns, rows = (
            np.clip(end + size * (np.arange(101) - 0.5) + 1, end - 1, end + 99 * size + 1).astype(int)
            for end, size in cells
        )
        found.append(1 - on_scale(picture[np.ix_(rows[::-1], columns)], picture[first:last, BAR], tolerance=10).T)
    return np.reshape(found, (2, 2, 101, 101))


def maps(source: Path) -> xr.Dataset:
    fig4 = panels(source)
    k1, k2 = (np.pi * ((2 * np.arange(n) + 1) / n - 1) for n in fig4.shape[1:])
    return xr.Dataset(
        {
            "fig4": (("panel", "k1", "k2"), fig4, {"units": "1", "long_name": "position on the color map"}),
            "fig6": (("correlator", "x1", "x2"), correlators(source), {"units": "1", "long_name": "natural logarithm"}),
            "gap": (("t", "L1", "y", "z"), gaps(source), {"units": "1", "long_name": "Fig. 8"}),
        },
        {
            "panel": ["R", "I", "P", "R_rot", "I_rot", "P_rot"],
            "k1": ("k1", k1, {"units": "1"}),
            "k2": ("k2", k2, {"units": "1"}),
            "correlator": list(CORRELATORS),
            "x1": ("x1", np.arange(49), {"units": "sites"}),
            "x2": ("x2", np.arange(49), {"units": "sites"}),
            "t": ("t", [0.0, 1.0], {"units": "1"}),
            "L1": ("L1", [6, 8], {"units": "sites"}),
            "y": ("y", np.arange(-50, 51) / 20, {"units": "1"}),
            "z": ("z", np.sqrt(2) * np.arange(-50, 51) / 40, {"units": "1"}),
        },
        {"source": "arXiv:1507.08837v2, Figs. 4, 6 and 8"},
    ).astype(np.float32)


def main(source: Path) -> None:
    points = pd.concat([*drawn_symbols(source), *printed_symbols(source)])
    points = points[["figure", "curve", "x", "l1", "l2", "y"]].astype({"l1": "Int64", "l2": "Int64"})
    write_rows(DATA / "published_points.csv", points.assign(x=points.x.round(4), y=[f"{y:.6g}" for y in points.y]))
    write_arrays(DATA / "published_maps.nc", maps(source))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
