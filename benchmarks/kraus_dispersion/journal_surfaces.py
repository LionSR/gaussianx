r"""Visible outlines of the two Hubbard meshes in Phys. Rev. B 88, 195126.

The scans preserve the axes and visible faces but hide some mesh edges.
Use the vertical extent of the coloured pixels in each column. Rows in the
bitmap increase downwards. Neither an intensity nor a colour is an energy.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from gaussianx.experiment import digitize

HERE = Path(__file__).parent
# Native pixel centres, counting from zero. Read the left, front and right
# corners of the floor from the axis lines and the unit tick on the left.
# Each row gives the image shape, the three corners, the tick row and (u, mu).
AXES = {
    "2c": ((254, 297), (4, 202), (188, 252), (295, 168.5), 123, (-4, 1)),
    "4b": ((238, 283), (3.5, 176), (123, 236.5), (278, 190), 87, (4, 0)),
}
TOLERANCE = 2


def outlines(pdf):
    """Locate the top and bottom of the mesh, keeping the clipped columns."""
    images = digitize.embedded_images(pdf, page=4)
    for (panel, (shape, *_)), image in zip(AXES.items(), images, strict=True):
        if image.shape[:2] != shape:
            raise ValueError(f"Unexpected image size in Fig. {panel}")
        # JPEG introduces colour into the nominally grey axes and white paper.
        contrast = np.ptp(image, axis=-1)
        columns = np.flatnonzero((contrast >= 48).sum(axis=0) >= 3)
        mask = contrast[:, columns, None] >= np.array([24, 32, 48])
        for edge, pixels in (("upper", mask), ("lower", mask[::-1])):
            positions = pixels.argmax(axis=0)
            for x, rows in zip(columns, positions, strict=True):
                clipped = bool(rows.min() == 0)
                if edge == "lower":
                    rows = shape[0] - 1 - rows
                yield dict(
                    panel=panel,
                    edge=edge,
                    column=int(x),
                    clipped=clipped,
                    row24=int(rows[0]),
                    row=int(rows[1]),
                    row48=int(rows[2]),
                )


def envelope(panel, energy, columns):
    """Extrema on the intersections of the projected wire mesh with each column."""
    _, left, front, right, tick, _ = AXES[panel]
    # The preprint has 30 grid points across 30 intervals, starting at
    # the front corner. The last grid line falls one interval short.
    a, b = np.indices(energy.shape) / 30
    floor = (
        front
        + a[..., None] * np.subtract(left, front)
        + b[..., None] * np.subtract(right, front)
    )
    floor[..., 1] -= (left[1] - tick) * energy
    start = np.vstack((floor[:-1].reshape(-1, 2), floor[:, :-1].reshape(-1, 2)))
    delta = np.vstack(
        (np.diff(floor, axis=0).reshape(-1, 2), np.diff(floor, axis=1).reshape(-1, 2))
    )
    t = (columns - start[:, :1]) / delta[:, :1]
    y = start[:, 1:] + t * delta[:, 1:]
    inside = (t >= 0) & (t <= 1)
    if not inside.any(axis=0).all():
        raise ValueError(f"A column misses the projected grid in Fig. {panel}")
    return {
        "upper": np.min(y, axis=0, where=inside, initial=np.inf),
        "lower": np.max(y, axis=0, where=inside, initial=-np.inf),
    }


def compare(spectra):
    """Keep the original scale and grid, and the changes inferred from the cuts."""
    data = pd.read_csv(HERE / "published_prb_88_195126_outlines.csv")
    frames = []
    for panel, (*_, (u, mu)) in AXES.items():
        subset = data[data.panel == panel]
        suffix = f"_u{u}_mu{mu}"
        literal = spectra["minus" + suffix][:30, :30, 0]
        inferred = spectra["reversed" + suffix][1:, 1:, -1]
        # A separate sensitivity test extends the mesh to the far box
        # edge by identifying momentum index 31 with 0. Only the test
        # extending both axes includes the formal self-paired origin.
        periodic = np.roll(spectra["reversed" + suffix][:, :, -1], (-1, -1), axis=(0, 1)) / 2
        estimates = {
            "literal": literal,
            "preprint": inferred,
            "journal": inferred / 2,
            "close_x": periodic[:, :30],
            "close_y": periodic[:30, :],
            "close_both": periodic,
        }
        columns = np.arange(
            subset.column.min() - TOLERANCE, subset.column.max() + TOLERANCE + 1
        )
        curves = {k: envelope(panel, e, columns) for k, e in estimates.items()}
        for edge, part in subset.groupby("edge", sort=False):
            part = part.copy()
            i = part.column.to_numpy() - columns[0]
            rows = part[["row24", "row", "row48"]].to_numpy()
            for name, curve in curves.items():
                values = curve[edge]
                part[name] = values[i]
                part[name + "_error"] = np.where(
                    part.clipped, np.nan, values[i] - part.row
                )
                # Same two-pixel box at each point, including steep sides.
                nearby = values[i[:, None] + np.arange(-TOLERANCE, TOLERANCE + 1)]
                distance = np.abs(nearby[:, None, :] - rows[:, :, None]).min(axis=-1)
                part[name + "_within"] = np.where(
                    part.clipped, None, distance[:, 1] <= TOLERANCE
                )
                part[name + "_all_thresholds"] = np.where(
                    part.clipped, None, distance.max(axis=1) <= TOLERANCE
                )
            frames.append(part)
    return pd.concat(frames, ignore_index=True)
