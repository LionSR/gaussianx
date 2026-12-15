"""Trace the raster panels of 1707.05902 Figs. 12 and 13 into CSV tables.

The arXiv source embeds each panel as a JPEG. Extract them first with
``pdfimages -png PTMP.pdf ptmp`` and ``pdfimages -png GX.pdf gx`` and pass
the directory. Axes are calibrated on the centres of the labelled tick
marks; nothing here uses a computed result.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import tyro
from matplotlib.image import imread
from scipy.ndimage import binary_dilation

HERE = Path(__file__).parent
MARGIN = 7
# Fig. 12 (a)–(d): file, g, approximate μ at the frame edges (only to pair
# tick marks with labels), then the labelled ticks used for the calibration.
CURVES = {
    "a": ("ptmp-000.png", 4.0, (-5.5, -1), (-5, -4, -3, -2, -1), (0, 0.5, 1)),
    "b": ("ptmp-001.png", 5.0, (-6.3, -3.7), (-6, -5, -4), (0, 1, 2)),
    "c": ("ptmp-002.png", 6.0, (-8, -6.5), (-8, -7.5, -7, -6.5), (0, 1, 2, 3)),
    "d": ("ptmp-003.png", 7.0, (-10.4, -9.2), (-10.4, -9.8, -9.2), (0, 1, 2, 3)),
}
# Fig. 13 colour bars in the order of the embedded images: file, quantity
# and the printed tick labels from top to bottom.
BARS = {
    "a": ("gx-000.png", "Delta_k", (1.873, 1.872, 1.871, 1.870)),
    "c": ("gx-001.png", "X_q SC", (1.04, 1.02, 1.00)),
    "d": ("gx-002.png", "X_q CDW", (1.02, 1.01, 1.00)),
    "b": ("gx-003.png", "d_j", (-0.5, -1.0, -1.5)),
}


def runs(mask):
    """Inclusive (first, last) index pairs of the consecutive true entries."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2] - 1, strict=True))


def centres(mask):
    return np.array([(a + b) / 2 for a, b in runs(mask)])


def channels(path):
    """Masks of the frame-coloured pixels and of the three plotted curves."""
    image = imread(path)[..., :3]
    r, g, b = np.moveaxis(image, -1, 0)
    dark = image.max(axis=-1) < 0.35
    blue, red = b - np.maximum(r, g) > 0.2, r - np.maximum(g, b) > 0.2
    # JPEG ringing darkens pixels beside the coloured lines, and the dots of
    # the dash-dotted line come out grey: keep only near-black pixels.
    fringe = binary_dilation(blue | red, iterations=3)
    black = (image.max(axis=-1) < 0.2) & ~fringe
    return {"dark": dark, "Delta": blue, "n_sigma": red, "rho_s": black}


def calibrate(marks, values, limits, lo, hi):
    """Least-squares line through the marks that belong to labelled values.

    The frame positions `lo` and `hi` with their approximate data `limits`
    give a first guess, and count as marks where a label sits on the frame.
    A label whose mark is not within two pixels of the guess (hidden by a
    curve) is left out. Return the pixel-to-data map, the largest residual
    in pixels and the number of labels used.
    """
    guess = np.polyfit(limits, (lo, hi), 1)
    marks = np.r_[marks, lo, hi]
    values = np.asarray(values, float)
    found = marks[abs(marks - np.polyval(guess, values)[:, None]).argmin(axis=1)]
    keep = abs(found - np.polyval(guess, values)) <= 2
    line = np.polyfit(found[keep], values[keep], 1)
    residual = abs(np.polyval(line, found[keep]) - values[keep]).max() / abs(line[0])
    return line, residual, keep.sum()


def frame(dark):
    """Centres of the left, right, top and bottom frame lines."""
    rows = centres(dark.mean(axis=1) > 0.6)
    cols = centres(dark.mean(axis=0) > 0.6)
    return cols[0], cols[-1], rows[0], rows[-1]


def long_lines(mask, axis):
    """Indices along `axis` of the lines holding a run of over 60 pixels."""
    lines = np.moveaxis(mask, axis, 0)
    return [i for i, line in enumerate(lines) if any(b - a > 60 for a, b in runs(line))]


def curves(directory):
    """Vertical extent of each coloured curve in every pixel column."""
    rows, checks = [], []
    for panel, (name, g, xlim, xticks, yticks) in CURVES.items():
        masks = channels(directory / name)
        dark = masks.pop("dark")
        left, right, top, bottom = (round(v) for v in frame(dark))
        # Tick marks are four pixels long and start on the frame.
        xline, xres, nx = calibrate(
            centres(dark[bottom - 4 : bottom - 1].all(axis=0)),
            xticks,
            xlim,
            left,
            right,
        )
        yline, yres, ny = calibrate(
            centres(dark[:, left + 2 : left + 5].all(axis=1)),
            yticks,
            (yticks[-1], yticks[0]),
            top,
            bottom,
        )
        # The legend box holds the only long straight dark lines inside the frame.
        within = np.zeros_like(dark)
        within[top + 3 : bottom - 2, left + 3 : right - 2] = True
        # A stroke within one 16-pixel JPEG chroma block of it loses its colour.
        legend = tuple(
            slice(min(lines) - 16, max(lines) + 17)
            for lines in (long_lines(dark & within, axis) for axis in (0, 1))
        )
        # Stay clear of the frame and its ticks; curves there are not traced.
        i0, j0 = top + MARGIN, left + MARGIN
        inside = slice(i0, bottom - MARGIN + 1), slice(j0, right - MARGIN + 1)
        for curve, mask in masks.items():
            mask = mask.copy()
            mask[legend] = False
            mask = mask[inside]
            for j in np.flatnonzero(mask.any(axis=0)):
                i = np.flatnonzero(mask[:, j]) + i0
                rows.append(
                    {
                        "panel": panel,
                        "g": g,
                        "curve": curve,
                        "mu": np.polyval(xline, j + j0),
                        "low": np.polyval(yline, i.max() + 0.5),
                        "high": np.polyval(yline, i.min() - 0.5),
                    }
                )
        checks.append(
            {
                "panel": panel,
                "g": g,
                "mu_per_pixel": xline[0],
                "value_per_pixel": -yline[0],
                "tick_residual_pixels": max(xres, yres),
                "ticks_used": nx + ny,
                "mu_left": np.polyval(xline, left),
                "mu_right": np.polyval(xline, right),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(checks)


def bars(directory):
    """Data values at the two ends of each colour bar.

    The bars carry no tick marks, so the calibration uses the vertical
    centres of the printed tick labels.
    """
    rows = []
    for panel, (name, quantity, ticks) in BARS.items():
        image = imread(directory / name)[..., :3]
        dark = image.max(axis=-1) < 0.35
        # Vertical lines: map frame left and right, then the two bar edges.
        left, right = centres(dark.mean(axis=0) > 0.5)[-2:].astype(int)
        coloured = image[:, left + 1 : right].min(axis=-1).mean(axis=1) < 0.9
        top, bottom = runs(coloured)[0]
        # One block of text rows per label, in the printed order.
        labels = centres(dark[:, right + 3 :].any(axis=1))
        line = np.polyfit(labels, ticks, 1)
        residual = abs(np.polyval(line, labels) - ticks).max() / abs(line[0])
        rows.append(
            {
                "panel": panel,
                "quantity": quantity,
                "low": np.polyval(line, bottom + 0.5),
                "high": np.polyval(line, top - 0.5),
                "value_per_pixel": -line[0],
                "tick_residual_pixels": residual,
            }
        )
    return pd.DataFrame(rows)


def main(directory: Path, /) -> None:
    """Write fig12.csv, fig12_axes.csv and fig13_bars.csv.

    Args:
        directory: Folder holding the PNG files written by pdfimages.
    """
    traced, axes = curves(directory)
    for name, table in (
        ("fig12.csv", traced),
        ("fig12_axes.csv", axes),
        ("fig13_bars.csv", bars(directory)),
    ):
        table.round(6).to_csv(HERE / name, index=False, lineterminator="\n")
        print(table.describe() if name == "fig12.csv" else table.to_string())


if __name__ == "__main__":
    tyro.cli(main)
