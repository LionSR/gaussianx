"""Read Figs. 8, 10 and 11 of arXiv:1707.05902v1 from the panels embedded in its source.

The e-print contains each panel as a bitmap of about 220 dpi inside EGSB.pdf,
Kondo.pdf and EGSBRT.pdf. Axes are calibrated on the drawn frame, values of
filled maps on the colour bar drawn in the same bitmap. No computed number
enters. Requires poppler's pdfimages.
"""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import pandas as pd
import tyro
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
STROKES = {
    "blue": lambda r, g, b: b - np.maximum(r, g) > 70,
    "red": lambda r, g, b: r - np.maximum(g, b) > 70,
    "green": lambda r, g, b: g - np.maximum(r, b) > 50,
}


class Curves(NamedTuple):
    """A framed line plot: axis limits at the frame and (name, colour) strokes."""

    file: str
    index: int
    x: tuple[float, float]
    y: tuple[float, float]
    strokes: dict[str, str]
    log: bool = False
    legend: tuple[float, float, float, float] = (0, 0, 0, 0)


class Field(NamedTuple):
    """A filled map with its colour bar; ticks are read from top to bottom."""

    file: str
    index: int
    x: tuple[float, float]
    y: tuple[float, float]
    ticks: tuple[float, ...]
    cell: tuple[float, float]
    framed: bool = False


# Legend rectangles are fractions (left, right, top, bottom) of the frame.
CURVES = {
    "fig8c": Curves(
        "EGSB",
        2,
        (0, 1),
        (-3, 0),
        {"Delta=0.01": "blue", "Delta=0.1": "red", "Delta=1": "green"},
        log=True,
        legend=(0.03, 0.44, 0.33, 0.74),
    ),
    "fig10b": Curves(
        "Kondo",
        0,
        (0, 100),
        (-6e-3, 6e-3),
        {"rho_plus": "blue"},
        legend=(0.7, 1, 0, 0.32),
    ),
    "fig10c": Curves(
        "Kondo",
        1,
        (0, 100),
        (-5e-3, 5e-3),
        {"rho_plus": "blue"},
        legend=(0.7, 1, 0, 0.38),
    ),
    "fig10d": Curves(
        "Kondo",
        2,
        (0, 100),
        (-0.03, 0.03),
        {"rho_plus": "blue"},
        legend=(0.68, 1, 0, 0.38),
    ),
    "fig11a": Curves(
        "EGSBRT",
        0,
        (0, 30),
        (-10, 0),
        {"mx": "blue", "N_perp": "red"},
        log=True,
        legend=(0.6, 1, 0.45, 0.85),
    ),
    "fig11b": Curves(
        "EGSBRT",
        1,
        (0, 30),
        (-8, 0),
        {"mx": "blue", "N_perp": "red"},
        log=True,
        legend=(0.6, 1, 0.42, 0.75),
    ),
    "fig11c": Curves(
        "EGSBRT",
        2,
        (0, 30),
        (-7, 0),
        {"mx": "blue", "N_perp": "red"},
        log=True,
        legend=(0.6, 1, 0, 0.35),
    ),
}
FIELDS = {
    "fig8a": Field(
        "EGSB", 0, (0, 1), (0, 1), (-0.2, -0.4, -0.6), (0.05, 0.05), framed=True
    ),
    "fig8b": Field(
        "EGSB", 1, (0, 1), (0, 1), (0.8, 0.6, 0.4, 0.2), (0.05, 0.05), framed=True
    ),
    # MATLAB drew the single tick 0 at the bottom; the published labels 0.7
    # and 1.4 (x 0.01) were typeset by hand, 1.4 beside the top of the bar.
    "fig8d": Field("EGSB", 3, (0, 1), (0, 1), (), (0.05, 0.05), framed=True),
    "fig11d": Field(
        "EGSBRT",
        5,
        (0, 100),
        (0, 30),
        (4e-3, 2e-3, 0, -2e-3, -4e-3, -6e-3),
        (2, 1),
    ),
    "fig11e": Field(
        "EGSBRT", 4, (0, 100), (0, 30), (4e-3, 2e-3, 0, -2e-3, -4e-3), (2, 1)
    ),
    "fig11f": Field(
        "EGSBRT",
        3,
        (0, 100),
        (0, 300),
        (0, -5e-3, -10e-3, -15e-3, -20e-3),
        (2, 10),
    ),
}
FIG8D_TOP = 0.014


def bitmaps(source: Path, name: str) -> list[np.ndarray]:
    """Embedded images of source/name.pdf in document order, as int RGB arrays."""
    with TemporaryDirectory() as scratch:
        subprocess.run(
            ["pdfimages", "-png", source / f"{name}.pdf", f"{scratch}/p"], check=True
        )
        return [
            np.asarray(Image.open(path).convert("RGB")).astype(int)
            for path in sorted(Path(scratch).glob("p-*.png"))
        ]


def runs(mask):
    """(first, last) index of each run of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(edges[::2], edges[1::2] - 1))


def frame(image):
    """Centres (left, right, top, bottom) of the first black axes frame."""
    dark = image.max(axis=2) < 90
    columns = runs(dark.sum(axis=0) > 0.5 * image.shape[0])
    rows = runs(dark.sum(axis=1) > 0.5 * image.shape[1])
    return *(np.mean(columns[i]) for i in (0, 1)), np.mean(rows[0]), np.mean(rows[-1])


def scale(limits, low, high):
    """Affine map from a pixel coordinate to the axis, and its value per pixel."""
    slope = (limits[1] - limits[0]) / (high - low)
    return (lambda pixel: limits[0] + slope * (pixel - low)), abs(slope)


def curves(name, panel: Curves, image):
    """One vertex per pixel column: the mean row of the stroke's pixels.

    Columns where the stroke spans more than six rows (steep rises, crossings
    of two strokes of one colour) are dropped.
    """
    left, right, top, bottom = frame(image)
    to_x, dx = scale(panel.x, left, right)
    to_y, dy = scale(panel.y, bottom, top)
    r, g, b = np.moveaxis(image, 2, 0)
    rows, cols = np.indices(r.shape)
    fx, fy = (cols - left) / (right - left), (rows - top) / (bottom - top)
    l, rt, t, bt = panel.legend
    plot = (fx > 0.004) & (fx < 0.996) & (fy > 0.004) & (fy < 0.996)
    plot &= ~((fx > l) & (fx < rt) & (fy > t) & (fy < bt))
    out = []
    for stroke, colour in panel.strokes.items():
        mask = STROKES[colour](r, g, b) & plot
        for col in np.flatnonzero(mask.any(axis=0)):
            hit = np.flatnonzero(mask[:, col])
            if np.ptp(hit) <= 6:
                y = to_y(hit.mean())
                out.append((name, stroke, to_x(col), 10**y if panel.log else y))
    table = pd.DataFrame(out, columns=["panel", "curve", "x", "y"])
    unit = "decades" if panel.log else "y"
    return table, {"panel": name, "x_per_pixel": dx, "y_per_pixel": dy, "y_unit": unit}


def colour_bar(image, right_of):
    """Rows and colours of the bar: the narrow saturated strip right of the map."""
    saturated = np.ptp(image, axis=2) > 60
    strips = [
        s
        for s in runs(saturated.mean(axis=0) > 0.45)
        if s[0] > right_of and s[1] - s[0] > 5
    ]
    first, last = strips[0]
    top, bottom = runs(saturated[:, first + 2 : last - 1].mean(axis=1) > 0.8)[0]
    return (
        first,
        last,
        top,
        bottom,
        np.median(image[top : bottom + 1, first + 2 : last - 1], axis=1),
    )


def tick_rows(image, bar, count):
    """Vertical centres of the tick labels right of the bar, top to bottom.

    A label within 12 rows of the top of the bar merges with the multiplier
    printed above it and is skipped; do not declare its value.
    """
    _, last, top, bottom, _ = bar
    text = (image[:, last + 6 :].max(axis=2) < 110).any(axis=1)
    labels = runs(ndimage.binary_closing(text, np.ones(9)))
    inside = [np.mean(s) for s in labels if top + 12 < s[0] and s[1] <= bottom + 6]
    if len(inside) != count:
        raise RuntimeError(f"expected {count} tick labels, found {inside}")
    return np.array(inside)


def hue(colours):
    """Direction of the chromatic part, and a quarter of its size.

    The facet grid of the surface plots blends white and grey into the
    cells. Removing the smallest channel and normalizing discards any such
    achromatic admixture. Only the two ends of the bar, where the colour map
    changes brightness at fixed hue, rely on the weakly weighted size; there
    the reading is uncertain by a sixteenth of the range of the bar.
    """
    chromatic = colours - colours.min(axis=-1, keepdims=True)
    size = chromatic.max(axis=-1, keepdims=True)
    return np.concatenate((255 * chromatic / np.maximum(size, 1), size / 4), axis=-1)


def field(name, panel: Field, image):
    """Median colour-bar value in cells of the map, on a grid of cell centres.

    Pixels on contour lines, without colour, or further than 40 units of
    hue from every colour of the bar are ignored; cells with fewer than a
    third of their pixels left are dropped.
    """
    if panel.framed:
        left, right, top, bottom = frame(image)
    else:
        saturated = np.ptp(image, axis=2) > 60
        left, right = runs(saturated.mean(axis=0) > 0.45)[0]
        top, bottom = runs(saturated[:, left : right + 1].mean(axis=1) > 0.45)[0]
        # A facet covers a pixel; the axes span the outer edges.
        left, right, top, bottom = left - 0.5, right + 0.5, top - 0.5, bottom + 0.5
    bar = colour_bar(image, right)
    _, _, bar_top, bar_bottom, colours = bar
    rows = np.arange(bar_top, bar_bottom + 1)
    if panel.ticks:
        at = tick_rows(image, bar, len(panel.ticks))
        slope, intercept = np.polyfit(at, panel.ticks, 1)
        misfit = abs(np.polyval((slope, intercept), at) - panel.ticks).max() / abs(
            slope
        )
    else:
        slope = -FIG8D_TOP / (bar_bottom - bar_top)
        intercept, misfit = -slope * bar_bottom, np.nan
    values = intercept + slope * rows
    distance, nearest = cKDTree(hue(colours)).query(hue(image.reshape(-1, 3)))
    value = np.where(distance < 40, values[nearest], np.nan).reshape(image.shape[:2])
    value[np.ptp(image, axis=2) < 40] = np.nan
    value[image.max(axis=2) < 90] = np.nan

    to_x, dx = scale(panel.x, left, right)
    to_y, dy = scale(panel.y, bottom, top)
    ys, xs = np.indices(value.shape)
    inside = (xs > left + 1) & (xs < right - 1) & (ys > top + 1) & (ys < bottom - 1)
    cell_x = np.round(to_x(xs) / panel.cell[0]).astype(int)
    cell_y = np.round(to_y(ys) / panel.cell[1]).astype(int)
    cells = pd.DataFrame(
        {
            "x": cell_x[inside] * panel.cell[0],
            "y": cell_y[inside] * panel.cell[1],
            "value": value[inside],
        }
    ).groupby(["y", "x"])["value"]
    table = cells.median()[cells.count() >= cells.size() / 3].reset_index()
    table = table[table["x"].between(*panel.x) & table["y"].between(*panel.y)]
    calibration = {
        "panel": name,
        "x_per_pixel": dx,
        "y_per_pixel": dy,
        "y_unit": "y",
        "value_per_pixel": abs(slope),
        "tick_misfit_pixels": misfit,
        "bar_low": values[-1],
        "bar_high": values[0],
    }
    return table.assign(panel=name)[["panel", "x", "y", "value"]], calibration


def main(source: Path, /, output: Path = HERE / "published"):
    """Write curves.csv, fields.csv and calibration.csv.

    Args:
        source: Directory with the extracted arXiv e-print of 1707.05902v1.
        output: Directory for the three tables.
    """
    images = {name: bitmaps(source, name) for name in ("EGSB", "Kondo", "EGSBRT")}
    traced = [curves(n, p, images[p.file][p.index]) for n, p in CURVES.items()]
    mapped = [field(n, p, images[p.file][p.index]) for n, p in FIELDS.items()]
    for name, parts in (("curves", traced), ("fields", mapped)):
        pd.concat([table for table, _ in parts]).to_csv(
            output / f"{name}.csv",
            index=False,
            lineterminator="\n",
            float_format="%.5g",
        )
    pd.DataFrame([row for _, row in traced + mapped]).to_csv(
        output / "calibration.csv",
        index=False,
        lineterminator="\n",
        float_format="%.4g",
    )


if __name__ == "__main__":
    tyro.cli(main)
