"""Read the published curves of Figs. 1–4 and the color maps of Figs. 6 and 7 of `arXiv:1707.05902v1`.

    python benchmarks/polaron/digitize_1707_05902.py --source DIRECTORY

`DIRECTORY` holds the unpacked source of the paper (https://arxiv.org/e-print/1707.05902v1), whose figures are bitmaps
with about 2 to 5 pixels per site and per unit of time. The script writes the files `published_*` in `data/` and needs
the `digitize` extra. The points of Fig. 5 in `../overlap/fig5/digitized.csv` were read by hand.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import tyro
import xarray as xr
from scipy.optimize import least_squares

from gaussianx.experiment import write_data
from gaussianx.experiment.digitize import calibrate, dominant, embedded_images, polyline_distance, runs

DATA = Path(__file__).resolve().parent / "data"

# Of every panel with curves: the figure file and the position of its bitmap there, two columns and two rows of pixels
# with the values of x and y there, and the columns and rows of the legend.
CURVES = {
    "1a": (("H1DEZ", 3), ((60.5, 541.5), (0, np.pi)), ((17.5, 431.5), (0, -10)), (340, 541, 225, 345)),
    "1b": (("H1DEZ", 2), ((53.5, 510.0), (0, np.pi)), ((15.5, 382.5), (1, 0)), (355, 470, 140, 285)),
    "1c": (("H1DEZ", 1), ((47.5, 482.5), (0, 8)), ((11.5, 370.5), (-2, -8)), None),
    "1d": (("H1DEZ", 0), ((63.5, 491.5), (0, 8)), ((16.5, 361.5), (1, 0)), None),
    "2a": (("H1DRG", 1), ((125.5, 508.5), (-20, 20)), ((34.5, 419.5), (0.5, -2)), (405, 547, 140, 255)),
    "2b": (("H1DRG", 0), ((125.5, 508.5), (-20, 20)), ((35.5, 419.5), (1, -3)), (405, 547, 195, 305)),
    "3a": (("S1DEZ", 0), ((59.5, 512.5), (0, np.pi)), ((17.5, 374.5), (0, -10)), (355, 512, 255, 372)),
    "3b": (("S1DEZ", 1), ((53.5, 506.5), (0, np.pi)), ((10.5, 382.5), (1, 0)), (345, 470, 55, 185)),
    "4a": (("S1DRG", 1), ((125.5, 508.5), (-20, 20)), ((107.5, 347.5), (0.5, -0.5)), (425, 547, 36, 155)),
    "4b": (("S1DRG", 0), ((125.5, 508.5), (-20, 20)), ((35.5, 419.5), (1, -1)), (425, 547, 36, 155)),
}
FRAME_4A = (37.5, 417.5)  # its rows with known values lie inside of the frame
COUPLINGS = {"blue": "g = 0.5", "red": "g = 1", "black": "g = 1.5", "green": "g = 2"}
QUADRATURES = {"blue": "x", "red": "p"}
SITES = np.arange(-9, 10)
STROKE = 1.5  # reading error in pixels of the middle of a stroke
CORNER = 2.0  # and of a corner of a fitted polyline

# Of every color map: its bitmap, and the rows of the ticks of its color bar with their values.
MAPS = {
    "6a": (("RGtH1D", 3), (43.5, 100, 156, 212), (0, -0.5, -1, -1.5)),
    "6b": (("RGtH1D", 4), (55, 139, 223), (0.5, 0, -0.5)),
    "6c": (("RGtH1D", 5), (72, 126, 179, 232), (2.5, 2, 1.5, 1)),
    "6d": (("RGtH1D", 2), (69.5, 121, 173, 225), (0, -1, -2, -3)),
    "6e": (("RGtH1D", 1), (66, 137, 208), (1, 0, -1)),
    "6f": (("RGtH1D", 0), (55, 112, 169, 226.5), (4, 3, 2, 1)),
    "7a": (("RGtS1D", 0), (29, 87, 144, 202), (1, 0.5, 0, -0.5)),
    "7b": (("RGtS1D", 1), (35, 144, 253), (0.5, 0, -0.5)),
    "7c": (("RGtS1D", 2), (80, 161, 242), (10, 6, 2)),
    "7d": (("RGtS1D", 5), (29, 86, 144, 201), (1, 0.5, 0, -0.5)),
    "7e": (("RGtS1D", 4), (44, 146, 249), (0.5, 0, -0.5)),
    "7f": (("RGtS1D", 3), (28, 105, 182, 259), (13, 9, 5, 1)),
}


def strokes(image: np.ndarray) -> dict[str, np.ndarray]:
    """Pixels of the curves of every color. The dark edges of a colored stroke are not black."""
    masks = {name: dominant(image, name, by) for name, by in {"blue": 39, "red": 59, "green": 49}.items()}
    colored = np.logical_or.reduce([*masks.values()])
    near = np.logical_or.reduce([np.roll(colored, (i, j), (0, 1)) for i in range(-2, 3) for j in range(-2, 3)])
    return {**masks, "black": (image.max(axis=-1) < 90) & ~near}


def fit_polyline(mask: np.ndarray, columns: np.ndarray, zero: float) -> tuple[np.ndarray, np.ndarray]:
    """Corners of a polyline through all pixels of a stroke, and the number of pixels around each of them.

    The corners lie at the `columns` of the sites, apart from a common shift, and start from the row `zero` where a
    curve is covered by the other one.
    """
    rows, cols = np.nonzero(mask)
    inside = (columns[0] <= cols) & (cols <= columns[-1])
    points = np.stack([cols[inside], rows[inside]], axis=1).astype(float)
    near = [points[np.abs(points[:, 0] - column) <= 1, 1] for column in columns]
    start = [0.0, *(np.median(found) if found.size else zero for found in near)]

    def corners(z):
        return np.stack([columns + z[0], z[1:]], axis=1)

    fitted = corners(least_squares(lambda z: polyline_distance(points, corners(z)), start, x_scale="jac").x)
    half = (columns[1] - columns[0]) / 2
    return fitted, np.array([np.sum(np.abs(points[:, 0] - x) <= half) for x in fitted[:, 0]])


def read_curves(images: dict[str, list[np.ndarray]]) -> pd.DataFrame:
    """Points of all curves: in the middle between two momenta of the ring, at the couplings or at the sites."""
    ring = 2 * np.pi / 50 * np.arange(25)
    rows = []
    for panel, ((name, index), horizontal, vertical, legend) in CURVES.items():
        image, x_axis, y_axis = images[name][index], calibrate(*horizontal), calibrate(*vertical)
        visible = np.zeros(image.shape[:2], bool)
        top, bottom = FRAME_4A if panel == "4a" else sorted(vertical[0])
        visible[int(top) + 3 : int(bottom) - 2, int(horizontal[0][0]) + 3 : -3] = True
        if legend:
            visible[legend[2] : legend[3], legend[0] : legend[1]] = False
        curves = {color: mask & visible for color, mask in strokes(image).items()}
        profile = panel[0] in "24"
        if profile:
            series, positions = QUADRATURES, SITES
        elif panel[1] in "ab":
            series, positions = COUPLINGS, (ring[1:] + ring[:-1]) / 2
        else:
            series, positions = {"blue": "k = 0"}, 2 * (np.arange(1, 40) / 20) ** 2
        columns = (positions - x_axis.coef[0]) / x_axis.coef[1]
        for color, label in series.items():
            if profile:
                if curves[color].sum() < 60:
                    continue  # a quadrature that vanishes, hidden by the other one
                corners, pixels = fit_polyline(curves[color], columns, -y_axis.coef[0] / y_axis.coef[1])
                found = [(x, corner[1]) for x, corner, n in zip(SITES, corners, pixels) if n >= 4 and abs(x) < 9]
            else:
                hits = [(x, runs(curves[color][:, round(column)], gap=1)) for x, column in zip(positions, columns)]
                longest = [(x, max(pieces, key=np.ptp)) for x, pieces in hits if pieces]
                found = [(x, np.mean(piece)) for x, piece in longest]
            pixel = (CORNER if profile else STROKE) * abs(y_axis.coef[1])
            rows += [(panel, label, x, y_axis(row), pixel, abs(x_axis.coef[1])) for x, row in found]
    return pd.DataFrame(rows, columns=["panel", "series", "x", "value", "value_error", "x_error"])


def read_map(image: np.ndarray, rows, values) -> tuple[np.ndarray, tuple[float, float], float]:
    """Values in unit intervals of time at the sites −25 to 23, both ends of the color bar and their reading error.

    MATLAB draws a map of 50 sites with 49 cells of one color, from −25 upwards, and its color bar ends at the smallest
    and the largest value of the map.
    """
    value = calibrate(rows, values)
    colored = np.ptp(image, axis=-1) > 40
    (left, right), (first, last) = runs(colored.mean(axis=0) > 0.5)
    # The darkest blue is nearly black: a row belongs to the bar if it is far from white, as the lines of the frame are.
    bar = np.flatnonzero((255 - image[:, first : last + 1]).max(axis=-1).mean(axis=1) > 100)
    scale_rows = np.arange(bar[0] + 2, bar[-1] - 1)
    scale = image[scale_rows, first + 3 : last - 2].mean(axis=1)
    inside = np.flatnonzero(colored[:, left : right + 1].mean(axis=1) > 0.8)
    pixels = image[inside[0] : inside[-1] + 1, left : right + 1]
    colors, index = np.unique(pixels.reshape(-1, 3), axis=0, return_inverse=True)
    nearest = ((colors[:, None] - scale) ** 2).sum(axis=-1).argmin(axis=-1)
    field = value(scale_rows)[nearest[index.reshape(pixels.shape[:2])]]
    cells = np.linspace(0, field.shape[0], 50).astype(int)
    times = np.linspace(0, field.shape[1], 101).astype(int)
    blocks = [[field[a + 2 : b - 1, c:d] for c, d in zip(times, times[1:])] for a, b in zip(cells, cells[1:])]
    medians = np.array([[np.median(block) for block in line] for line in blocks])[::-1]
    lower, upper = sorted(value(bar[[0, -1]].astype(float)))
    return medians, (lower, upper), 1.5 * abs(value.coef[1])


def main(source: Path) -> None:
    """Read all panels.

    Parameters
    ----------
    source : Path
        Folder of the unpacked source of the paper.
    """
    names = sorted({name for (name, _), *_ in [*CURVES.values(), *MAPS.values()]})
    images = {name: embedded_images(source / f"{name}.pdf") for name in names}
    write_data(DATA / "published_curves.csv", read_curves(images).round(6))
    maps, ends, errors = zip(*(read_map(images[name][index], *ticks) for (name, index), *ticks in MAPS.values()))
    limits = pd.DataFrame(ends, columns=["lower", "upper"]).assign(error=errors)
    limits.insert(0, "panel", [*MAPS])
    write_data(DATA / "published_limits.csv", limits.round(4))
    published = xr.Dataset(
        {"value": (("panel", "site", "time"), np.array(maps, dtype="float32"))},
        {"panel": [*MAPS], "site": np.arange(-25, 24), "time": np.arange(100) + 0.5},
        {"title": "Color maps of Figs. 6 and 7 of arXiv:1707.05902v1, medians in unit intervals of time"},
    )
    write_data(DATA / "published_maps.nc", published)


if __name__ == "__main__":
    tyro.cli(main)
