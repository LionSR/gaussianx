"""Read the line panels of 1707.05902v1 Figs. 1–4 from the embedded rasters.

The panels are the bitmaps of H1DEZ.pdf, H1DRG.pdf, S1DEZ.pdf and S1DRG.pdf in
the arXiv source. Axis limits are the centres of the two-pixel frame lines and
were checked against the tick marks. Pixel coordinates are (column, row) of
those images. Needs the `digitize` extra.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import tyro
from scipy.optimize import minimize

from benchmarks.polaron.published.grid import LATTICE
from gaussianx.experiment.digitize import dominant, embedded_images, runs

HERE = Path(__file__).parent
PI = np.pi
# panel: image, (column, x) twice, (row, value) twice, legend box (col0, col1, row0, row1).
PANELS = {
    "1a": (
        ("H1DEZ", 3),
        (60.5, 0, 541.5, PI),
        (17.5, 0, 431.5, -10),
        (340, 541, 225, 345),
    ),
    "1b": (
        ("H1DEZ", 2),
        (53.5, 0, 510.0, PI),
        (15.5, 1, 382.5, 0),
        (355, 470, 140, 285),
    ),
    "1c": (("H1DEZ", 1), (47.5, 0, 482.5, 8), (11.5, -2, 370.5, -8), None),
    "1d": (("H1DEZ", 0), (63.5, 0, 491.5, 8), (16.5, 1, 361.5, 0), None),
    "2a": (
        ("H1DRG", 1),
        (125.5, -20, 508.5, 20),
        (34.5, 0.5, 419.5, -2),
        (405, 547, 140, 255),
    ),
    "2b": (
        ("H1DRG", 0),
        (125.5, -20, 508.5, 20),
        (35.5, 1, 419.5, -3),
        (405, 547, 195, 305),
    ),
    "3a": (
        ("S1DEZ", 0),
        (59.5, 0, 512.5, PI),
        (17.5, 0, 374.5, -10),
        (355, 512, 255, 372),
    ),
    "3b": (("S1DEZ", 1), (53.5, 0, 506.5, PI), (10.5, 1, 382.5, 0), (345, 470, 55, 185)),
    "4a": (
        ("S1DRG", 1),
        (125.5, -20, 508.5, 20),
        (107.5, 0.5, 347.5, -0.5),
        (425, 547, 36, 155),
    ),
    "4b": (
        ("S1DRG", 0),
        (125.5, -20, 508.5, 20),
        (35.5, 1, 419.5, -1),
        (425, 547, 36, 155),
    ),
}
COUPLINGS = {"blue": 0.5, "red": 1.0, "black": 1.5, "green": 2.0}
MIDPOINTS = (LATTICE[1:25] + LATTICE[:24]) / 2  # between markers: line only
SITES = np.arange(-9, 10)
STROKE_PX = 1.5  # half stroke width plus half a pixel of frame calibration
VERTEX_PX = 2.0  # polyline vertices, from the left–right asymmetry of 2(a), 4(a)


def strokes(image):
    # At least 40, 60 and 50 levels above both other channels.
    thresholds = {"blue": 39, "red": 59, "green": 49}
    colour = {name: dominant(image, name, by) for name, by in thresholds.items()}
    near = np.zeros_like(colour["blue"])
    for mask in colour.values():
        for shift in np.ndindex(5, 5):
            near |= np.roll(mask, np.subtract(shift, 2), (0, 1))
    # Dark fringes of the coloured strokes are not the black series.
    colour["black"] = (image.max(axis=-1) < 90) & ~near
    return colour


def column_centre(mask, column):
    """Centre row of the longest run of stroke pixels in one pixel column."""
    line = mask[:, int(np.floor(column + 0.5))]
    pixels = [a + np.flatnonzero(line[a : b + 1]) for a, b in runs(line, gap=1)]
    return max(pixels, key=len).mean() if pixels else None


def distance2(points, columns, rows):
    """Squared distance of every point to the nearest segment of a polyline."""
    start = np.stack([columns[:-1], rows[:-1]], -1)[None]
    along = np.stack([np.diff(columns), np.diff(rows)], -1)[None]
    offset = points[:, None, :] - start
    s = np.clip((offset * along).sum(-1) / (along * along).sum(-1), 0, 1)
    return ((offset - s[..., None] * along) ** 2).sum(-1).min(1)


def polyline(mask, site_column, spacing, zero_row):
    """Vertex rows at integer sites by an orthogonal fit to all stroke pixels.

    One sub-pixel column offset is shared by the vertices. Steep flanks and
    acute tips are treated like flat parts, unlike a column-wise reading.
    """
    rows, columns = np.nonzero(mask)
    inside = abs(columns - site_column) <= spacing * SITES[-1]
    points = np.stack([columns[inside], rows[inside]], -1).astype(float)
    start = [0.0]
    for site in SITES:
        near = points[abs(points[:, 0] - site_column - spacing * site) <= 1, 1]
        start.append(np.median(near) if near.size else zero_row)

    def cost(z):
        return distance2(points, site_column + z[0] + spacing * SITES, z[1:]).sum()

    z = np.array(start)
    for tolerance in (1e-3, 1e-4):
        z = minimize(
            cost, z, method="Powell", options={"xtol": tolerance, "ftol": 1e-11}
        ).x
    knots = site_column + z[0] + spacing * SITES
    support = [(abs(points[:, 0] - knot) <= spacing / 2).sum() for knot in knots]
    residual = np.sqrt(distance2(points, knots, z[1:]).mean())
    return knots, z[1:], np.array(support), residual


def main(source: Path, write: bool = False):
    """Digitize the ten line panels.

    Args:
        source: Directory with the extracted arXiv e-print of 1707.05902v1.
        write: Regenerate `digitized.csv`.
    """
    figures = {name for (name, _), *_ in PANELS.values()}
    images = {name: embedded_images(source / f"{name}.pdf") for name in figures}
    records = []
    for panel, ((name, index), (c0, x0, c1, x1), (r0, y0, r1, y1), legend) in PANELS.items():
        image = images[name][index]
        px_x, px_y = (c1 - c0) / (x1 - x0), (r1 - r0) / (y1 - y0)
        inside = np.zeros(image.shape[:2], bool)
        top, bottom = (37.5, 417.5) if panel == "4a" else sorted((r0, r1))
        inside[int(top) + 3 : int(bottom) - 2, int(min(c0, c1)) + 3 : -3] = True
        if legend:
            inside[legend[2] : legend[3], legend[0] : legend[1]] = False
        masks = {name: mask & inside for name, mask in strokes(image).items()}

        def record(series, colour, x, column, row, allowance, panel=panel, **scale):
            records.append(
                {
                    "figure": int(panel[0]),
                    "panel": panel[1],
                    "series": series,
                    "colour": colour,
                    "x": x,
                    "value": scale["y0"] + (row - scale["r0"]) / scale["px_y"],
                    "d_value": allowance / abs(scale["px_y"]),
                    "d_x": 1 / abs(scale["px_x"]),
                    "column": column,
                    "row": row,
                }
            )

        scale = {"y0": y0, "r0": r0, "px_y": px_y, "px_x": px_x}
        if panel[1] in "ab" and panel[0] in "24":
            for colour, series in (("blue", "x"), ("red", "p")):
                if masks[colour].sum() < 60:
                    continue
                knots, rows, support, residual = polyline(
                    masks[colour], c0 - x0 * px_x, px_x, r0 - y0 * px_y
                )
                print(f"{panel} {series}: orthogonal rms {residual:.2f} px")
                for site, knot, row, n in zip(SITES, knots, rows, support, strict=True):
                    if abs(site) < SITES[-1] and n >= 4:
                        if not top <= row <= bottom:
                            raise RuntimeError(f"{panel} {series}: vertex {site} left the panel")
                        record(series, colour, site, knot, row, VERTEX_PX, **scale)
            continue
        if panel[1] in "ab":
            series, abscissae = COUPLINGS, MIDPOINTS
        else:
            series, abscissae = {"blue": "k=0"}, 2 * (np.arange(33) / 16) ** 2
        for colour, label in series.items():
            for x in abscissae:
                column = c0 + (x - x0) * px_x
                row = column_centre(masks[colour], column)
                if row is not None:
                    record(
                        f"g={label}" if panel[1] in "ab" else label,
                        colour,
                        x,
                        column,
                        row,
                        STROKE_PX,
                        **scale,
                    )
    table = pd.DataFrame(records)
    print(table.groupby(["figure", "panel", "series"]).size().to_string())
    if write:
        table.to_csv(
            HERE / "digitized.csv",
            index=False,
            lineterminator="\n",
            float_format="%.6g",
        )


if __name__ == "__main__":
    tyro.cli(main)
