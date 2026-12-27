"""Read the published values of Figs. 8–11 of `arXiv:1707.05902v1`.

    python benchmarks/impurity/digitize_1707_05902.py --source DIRECTORY

`DIRECTORY` holds the unpacked source of the paper (https://arxiv.org/e-print/1707.05902v1), whose figures are bitmaps.
The script writes the files `published_*` in `data/` and needs the `digitize` extra.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import tyro
import xarray as xr
from matplotlib import colormaps

from gaussianx.experiment import write_data
from gaussianx.experiment.digitize import calibrate, dominant, embedded_images, runs

DATA = Path(__file__).resolve().parent / "data"

# Of every panel with curves: the figure file and the position of its bitmap there, two columns and two rows of pixels
# with the values of x and y there (on a logarithmic axis the exponents), the positions x at which the curves are read,
# the columns and rows of the legend, and the curves by their colors.
RADIUS, TIME = np.arange(1, 100), np.arange(1, 60) / 2
RHO, TRACES = {"blue": "rho_plus"}, {"blue": "m_x", "red": "error"}
CURVES = {
    "8c": (
        ("EGSB", 2),
        ((61.5, 459.5), (0, 1)),
        ((21.5, 336.5), (0, -3)),
        np.arange(1, 50) / 50,
        (73, 237, 125, 255),
        {"blue": "Delta = 0.01", "red": "Delta = 0.1", "green": "Delta = 1"},
    ),
    "10b": (("Kondo", 0), ((72.5, 509.5), (0, 100)), ((39.5, 374.5), (6e-3, -6e-3)), RADIUS, (378, 510, 39, 147), RHO),
    "10c": (("Kondo", 1), ((72.5, 509.5), (0, 100)), ((39.5, 374.5), (5e-3, -5e-3)), RADIUS, (378, 510, 39, 167), RHO),
    "10d": (("Kondo", 2), ((69.5, 486.5), (0, 100)), ((33.5, 387.5), (0.03, -0.03)), RADIUS, (353, 487, 33, 168), RHO),
    "11a": (("EGSBRT", 0), ((43, 328), (0, 30)), ((20, 274), (0, -10)), TIME, (214, 329, 134, 236), TRACES),
    "11b": (("EGSBRT", 1), ((34, 320.5), (0, 30)), ((16, 273.5), (0, -8)), TIME, (206, 321, 124, 210), TRACES),
    "11c": (("EGSBRT", 2), ((39, 322), (0, 30)), ((17, 279), (0, -7)), TIME, (209, 323, 17, 109), TRACES),
}

# Of every panel with contour lines: its bitmap, the columns and rows of the frame around 0 < alpha, Delta < 1, and the
# levels of the lines. The areas between them have the colors of the map "jet" at equal distances.
CONTOURS = {
    "8a": (("EGSB", 0), (70.5, 434.5), (346.5, 13.5), np.arange(-6, 0) / 10),
    "8b": (("EGSB", 1), (72.0, 435.5), (365.5, 12.5), np.arange(1, 10) / 10),
    "8d": (("EGSB", 3), (72.5, 442.5), (348.0, 17.5), np.arange(1, 8) * 2e-3),
}

# Of every surface in Fig. 9: its bitmap, the positions (column, row) of the corner alpha = k = 0 and of the ends
# alpha = 1 and k = 0.1 of the axes, the rows of two ticks of the vertical axis with their values, and the range of
# alpha in which the front edge of the surface, k = 1/200, has nothing behind it.
SURFACES = {
    "9a": (("SBGx", 1), ((266.2, 378.0), (498.7, 280.5), (60.7, 266.3)), ((265.7, 101.5), (0, 0.06)), (0.34, 0.56)),
    "9b": (("SBGx", 0), ((231.1, 357.1), (469.5, 288.1), (47.2, 265.9)), ((265.7, 68.0), (0, 0.2)), (0.58, 0.92)),
}

# Of every color map: its bitmap, its columns and rows, the columns and rows of its color bar, the rows of the ticks of
# the bar with their values, and the length of the time axis.
MAPS = {
    "11d": (("EGSBRT", 5), (51, 299, 24, 243), (316, 335, 22, 242), ((59, 238.5), (4e-3, -6e-3)), 30),
    "11e": (("EGSBRT", 4), (52, 296, 22, 248), (312, 331, 22, 248), ((62, 211.5), (4e-3, -4e-3)), 30),
    "11f": (("EGSBRT", 3), (61, 288, 22, 251), (302, 320, 22, 250), ((65, 219.5), (0, -0.02)), 300),
}


def read_curves(images: dict[str, list[np.ndarray]]) -> pd.DataFrame:
    """Middle of every stroke at the given positions, front edges of the surfaces in Fig. 9, and the size of a pixel.

    Where the vertical axis is logarithmic, y is the exponent.
    """
    rows = []
    for panel, ((name, index), horizontal, vertical, positions, legend, series) in CURVES.items():
        image, x_axis, y_axis = images[name][index], calibrate(*horizontal), calibrate(*vertical)
        visible = np.zeros(image.shape[:2], bool)
        visible[int(vertical[0][0]) + 2 : int(vertical[0][1]) - 1, int(horizontal[0][0]) + 2 : -3] = True
        visible[legend[2] : legend[3], legend[0] : legend[1]] = False
        columns = np.rint((positions - x_axis.coef[0]) / x_axis.coef[1]).astype(int)
        for color, label in series.items():
            mask = dominant(image, color, 50 if color == "green" else 70) & visible
            for x, column in zip(positions, columns, strict=True):
                pieces = runs(mask[:, column], gap=1)
                if len(pieces) == 1 and np.ptp(pieces[0]) <= 6:
                    y = y_axis(np.mean(pieces[0]))
                    rows.append((panel, label, x, y, abs(x_axis.coef[1]), abs(y_axis.coef[1])))
    for panel, ((name, index), corners, ticks, (first, last)) in SURFACES.items():
        ink, height = images[name][index].min(axis=-1) < 130, calibrate(*ticks)
        corner, one, back = np.array(corners)
        for alpha in np.arange(round(50 * first), round(50 * last) + 1) / 50:
            column, zero = corner + alpha * (one - corner) + (back - corner) / 20
            # The surface begins where nine pixels below each other are dark. White lies above it.
            solid = np.lib.stride_tricks.sliding_window_view(ink[:, round(column)], 9).all(axis=1)
            y = height(np.argmax(solid) + 0.5) - height(zero)
            rows.append((panel, "S_X", alpha, y, 1 / (one - corner)[0], abs(height.coef[1])))
    return pd.DataFrame(rows, columns=["panel", "series", "x", "y", "x_pixel", "y_pixel"])


def read_contours(images: dict[str, list[np.ndarray]]) -> pd.DataFrame:
    """Points at which the contour lines cross the lines of a square grid with the spacing 0.05."""
    rows = []
    for panel, ((name, index), columns, lines, levels) in CONTOURS.items():
        axes = calibrate(columns, (0, 1)), calibrate(lines, (0, 1))
        colors = 255 * colormaps["jet"](np.linspace(0, 1, levels.size + 1))[:, :3]
        area = ((images[name][index][:, :, None] - colors) ** 2).sum(axis=-1).argmin(axis=-1)
        for value in np.arange(1, 20) / 20:
            for axis, along, across in ((0, *axes), (1, *axes[::-1])):
                line = np.take(area, round((value - across.coef[0]) / across.coef[1]), axis=axis)
                pieces = sorted((*piece, i) for i in range(levels.size + 1) for piece in runs(line == i))
                # Where a contour line is nearly parallel to the grid line, its dark pixels look like a small area.
                pieces = [piece for piece in pieces if piece[1] - piece[0] >= 8]
                for (_, end, i), (start, _, j) in pairwise(pieces):
                    position = along((end + start) / 2)
                    if abs(i - j) == 1 and start - end <= 5 and 0.02 < position < 0.98:
                        point = (position, value) if axis == 0 else (value, position)
                        rows.append((panel, levels[min(i, j)], *point, *(abs(axis.coef[1]) for axis in axes)))
    table = pd.DataFrame(rows, columns=["panel", "level", "alpha", "Delta", "x_pixel", "y_pixel"])
    return table.sort_values(["panel", "level", "alpha"])


def hue(colors: np.ndarray) -> np.ndarray:
    """A color without its admixture of white or gray, followed by its strength with a small weight.

    The lines between the cells of the maps are lighter or darker than the cells. At both ends of the color bar only
    the brightness changes.
    """
    pure = colors - colors.min(axis=-1, keepdims=True)
    strength = pure.max(axis=-1, keepdims=True)
    return np.concatenate([255 * pure / np.maximum(strength, 1), strength / 4], axis=-1)


def split(values: np.ndarray, parts: int, axis: int) -> list[np.ndarray]:
    """Blocks whose borders lie at equal distances. (`np.array_split` makes the first blocks larger.)"""
    borders = np.linspace(0, values.shape[axis], parts + 1).round().astype(int)
    return np.split(values, borders[1:-1], axis=axis)


def read_maps(images: dict[str, list[np.ndarray]]) -> xr.Dataset:
    """Medians of the values in 100 by 30 blocks."""
    maps = []
    for (name, index), (left, right, top, bottom), bar, ticks, _ in MAPS.values():
        image = images[name][index]
        scale_rows = np.arange(bar[2] + 1, bar[3])
        scale = hue(np.median(image[scale_rows, bar[0] + 3 : bar[1] - 2], axis=1))
        pixels = image[top : bottom + 1, left : right + 1]
        nearest = ((hue(pixels)[:, :, None] - scale) ** 2).sum(axis=-1).argmin(axis=-1)
        values = calibrate(*ticks)(scale_rows)[nearest][::-1]
        maps.append([[np.median(block) for block in split(line, 100, axis=1)] for line in split(values, 30, axis=0)])
    return xr.Dataset(
        {"density": (("panel", "block", "radius"), np.array(maps, dtype="float32"))},
        {
            "panel": [*MAPS],
            "radius": np.arange(100) + 0.5,
            "time": (("panel", "block"), np.array([(np.arange(30) + 0.5) * end / 30 for *_, end in MAPS.values()])),
        },
        {"title": "Color maps of Fig. 11(d–f) of arXiv:1707.05902v1, medians in blocks around the given points"},
    )


def main(source: Path) -> None:
    """Read all panels.

    Parameters
    ----------
    source : Path
        Folder of the unpacked source of the paper.
    """
    images = {name: embedded_images(source / f"{name}.pdf") for name in ("EGSB", "SBGx", "Kondo", "EGSBRT")}
    write_data(DATA / "published_curves.csv", read_curves(images).round(8))
    write_data(DATA / "published_contours.csv", read_contours(images).round(5))
    write_data(DATA / "published_maps.nc", read_maps(images))


if __name__ == "__main__":
    tyro.cli(main)
