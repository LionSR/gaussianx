"""Read the published values of Figs. 12 and 13 of `arXiv:1707.05902v1`.

    python benchmarks/sublattice/scans/digitize_1707_05902.py --source DIRECTORY

`DIRECTORY` holds the unpacked source of the paper (https://arxiv.org/e-print/1707.05902v1), whose figures are bitmaps.
The script writes the files `published_*` and needs the `digitize` extra.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import tyro
from scipy.ndimage import binary_dilation, label

from figures_1707 import LEVELS
from gaussianx.experiment import write_data
from gaussianx.experiment.digitize import calibrate, contour_crossings, dominant, embedded_images, jet, runs

HERE = Path(__file__).resolve().parent

# Of every panel of Fig. 12, in the order of the bitmaps in the file: the columns of the left and right side of the
# frame with the chemical potentials there, the rows of its lower and upper side with the values there, and the
# columns and rows of the legend.
CURVES = {
    "12a": (((46.2, 471.5), (-5.5, -1)), ((318.2, 14.2), (0, 1)), (59, 153, 26, 174)),
    "12b": (((32.6, 509.7), (-6.3, -3.7)), ((387.8, 15.8), (0, 2)), (39, 133, 22, 170)),
    "12c": (((27.8, 505.5), (-8, -6.5)), ((387.8, 15.8), (0, 3)), (36, 130, 22, 170)),
    "12d": (((33.8, 463.8), (-10.4, -9.2)), ((383.8, 17.8), (0, 3)), (41, 135, 31, 178)),
}

# Of every map of Fig. 13: its bitmap, the columns and rows of the frame, on which the first and the last momentum or
# site lie, and the rows of two labels of the color bar with their values. The bar is as high as the map.
MAPS = {
    "13a": (0, (77, 403), (331, 10), ((282.5, 77.5), (1.870, 1.873))),
    "13b": (3, (73, 405), (346, 13), ((276.5, 73.5), (-1.5, -0.5))),
    "13c": (1, (74, 400), (327, 6), ((327.5, 69.5), (1.00, 1.04))),
    "13d": (2, (57.5, 396.5), (328.5, 7.5), ((329.5, 114.5), (1.00, 1.02))),
}

MOMENTA = -0.8 * np.pi, np.pi


def read_curves(images: list[np.ndarray]) -> pd.DataFrame:
    """Middle of the strokes in every fourth column and, for the solid line of the gap, in every fourth row.

    Pieces longer than 8 pixels are left out, because there the line runs along the column or row.
    """
    rows = []
    for image, (panel, (horizontal, vertical, legend)) in zip(images, CURVES.items(), strict=True):
        mu, value = calibrate(*horizontal), calibrate(*vertical)
        blue, red = dominant(image, "blue", 51), dominant(image, "red", 51)
        # The compression darkens single pixels beside the colored lines and where these cross.
        black = (image.max(axis=-1) < 51) & ~binary_dilation(blue | red, iterations=3)
        pieces, _ = label(black, np.ones((3, 3)))
        black &= np.bincount(pieces.ravel())[pieces] > 3
        visible = np.zeros(image.shape[:2], bool)
        (left, right), (bottom, top) = np.round(horizontal[0]).astype(int), np.round(vertical[0]).astype(int)
        visible[top + 7 : bottom - 6, left + 7 : right - 6] = True
        visible[legend[2] - 16 : legend[3] + 17, legend[0] - 16 : legend[1] + 17] = False
        size = abs(mu.coef[1]), abs(value.coef[1])
        for series, stroke in (("Delta", blue), ("n_sigma", red), ("rho_s", black)):
            stroke = stroke & visible
            for column in range(0, stroke.shape[1], 4):
                for piece in runs(stroke[:, column], gap=1):
                    if np.ptp(piece) < 8:
                        rows.append((panel, series, mu(column), value(np.mean(piece)), *size))
            for row in range(0, stroke.shape[0], 4) if series == "Delta" else ():
                for piece in runs(stroke[row], gap=1):
                    if np.ptp(piece) < 8:
                        rows.append((panel, series, mu(np.mean(piece)), value(row), *size))
    return pd.DataFrame(rows, columns=["panel", "series", "mu", "value", "mu_pixel", "value_pixel"])


def read_contours(images: list[np.ndarray]) -> pd.DataFrame:
    """Points at which the contour lines cross the lines of a square grid with the spacing 0.2."""
    rows = []
    for panel in ("13a", "13c", "13d"):
        (index, columns, lines, labels), levels = MAPS[panel], LEVELS[panel]
        axes = calibrate(columns, MOMENTA), calibrate(lines, MOMENTA)
        # The colors begin at the smallest value of the data and end at the highest line.
        lowest = calibrate(*labels)(lines[0])
        colors = jet((np.append(lowest, levels) - lowest) / (levels[-1] - lowest))
        for value in np.arange(-12, 16) / 5:
            for axis, along, across, ends in ((0, *axes, columns), (1, *axes[::-1], lines[::-1])):
                first = round(ends[0]) + 2  # inside the frame
                pixels = np.take(images[index], round((value - across.coef[0]) / across.coef[1]), axis=axis)
                for pixel, i in contour_crossings(pixels[first : round(ends[1]) - 1], colors):
                    point = along(first + pixel), value
                    size = (abs(a.coef[1]) for a in axes)
                    rows.append((panel, levels[i], *(point if axis == 0 else point[::-1]), *size))
    table = pd.DataFrame(rows, columns=["panel", "level", "k_x", "k_y", "x_pixel", "y_pixel"])
    return table.sort_values(["panel", "level", "k_x"])


def read_bars() -> pd.DataFrame:
    """Values at the ends of the color bars, extrapolated from their labels."""
    rows = []
    for panel, (_, _, lines, labels) in MAPS.items():
        scale = calibrate(*labels)
        rows.append((panel, *scale(np.array(lines)), abs(scale.coef[1])))
    return pd.DataFrame(rows, columns=["panel", "low", "high", "pixel"])


def main(source: Path) -> None:
    """Read all panels.

    Parameters
    ----------
    source : Path
        Folder of the unpacked source of the paper.
    """
    write_data(HERE / "published_curves.csv", read_curves(embedded_images(source / "PTMP.pdf")).round(6))
    maps = embedded_images(source / "GX.pdf")
    write_data(HERE / "published_contours.csv", read_contours(maps).round(5))
    write_data(HERE / "published_bars.csv", read_bars().round(7))


if __name__ == "__main__":
    tyro.cli(main)
