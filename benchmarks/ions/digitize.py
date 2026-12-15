"""Read the energies of supplementary Fig. 3 from the bitmaps in the arXiv source."""

from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
import tyro

HERE = Path(__file__).parent
COUPLINGS = np.round(np.linspace(1.9, 3.5, 17), 1)
# Panel, ξ and the axis values of the top and bottom frame ticks.
PANELS = (("a", -3.0, -1.0, -6.0), ("b", 3.0, 10.5, 9.0))


def bitmaps(path: Path):
    """The embedded panel images from left to right, as integer RGB arrays."""
    document = pymupdf.open(path)
    page = document[0]
    images = sorted(
        page.get_images(full=True), key=lambda im: page.get_image_rects(im[0])[0].x0
    )
    for image in images:
        pixels = pymupdf.Pixmap(document, image[0])
        yield (
            np.frombuffer(pixels.samples, np.uint8)
            .reshape(pixels.height, pixels.width, -1)[..., :3]
            .astype(int)
        )


def runs(mask):
    """Consecutive index groups where a one-dimensional mask holds."""
    index = np.flatnonzero(mask)
    return np.split(index, np.flatnonzero(np.diff(index) > 1) + 1)


def panel(image, top, bottom):
    """Energies of the red discs (NGS) and of the crosses drawn on them (DMRG)."""
    red = (image[..., 0] > 180) & (image[..., 1] < 90) & (image[..., 2] < 90)
    dark = image.sum(-1) < 200
    frame = np.flatnonzero(dark.sum(0) > dark.sum(0).max() / 2)[0]
    ticks = [
        group.mean() for group in runs(dark[:, frame + 3 : frame + 14].sum(1) >= 8)
    ]
    legend = ticks[0] + (ticks[-1] - ticks[0]) / 8
    red[: int(legend), red.shape[1] // 2 :] = False

    def energy(row):
        return top + (row - ticks[0]) * (bottom - top) / (ticks[-1] - ticks[0])

    y, x = np.nonzero(dark)
    rows = []
    columns = np.flatnonzero(red.any(0))
    discs = np.split(columns, np.flatnonzero(np.diff(columns) > 20) + 1)
    for F_z, disc in zip(COUPLINGS, discs, strict=True):
        extent = np.flatnonzero(red[:, disc[0] : disc[-1] + 1].any(1))
        centre, radius = (extent[0] + extent[-1]) / 2, (extent[-1] - extent[0] + 1) / 2
        inside = (y - centre) ** 2 + (x - (disc[0] + disc[-1]) / 2) ** 2 < (
            0.8 * radius
        ) ** 2
        rows.append((F_z, energy(centre), energy(y[inside].mean())))
    return rows, abs(bottom - top) / (ticks[-1] - ticks[0])


def main(figure: Path):
    """Write s3.csv with the plotted energy per site of both methods.

    Args:
        figure: SM_Figure3.pdf from the arXiv e-print of 2108.13730v2.
    """
    rows = []
    for (name, xi, top, bottom), image in zip(PANELS, bitmaps(figure), strict=True):
        points, per_pixel = panel(image, top, bottom)
        print(f"panel {name}: {per_pixel:.5f} energy units per pixel")
        rows += [(name, xi, *point, per_pixel) for point in points]
    columns = ["panel", "xi", "F_z", "E_NGS_published", "E_DMRG_published", "per_pixel"]
    pd.DataFrame(rows, columns=columns).to_csv(
        HERE / "s3.csv", index=False, lineterminator="\n", float_format="%.5f"
    )


if __name__ == "__main__":
    tyro.cli(main)
