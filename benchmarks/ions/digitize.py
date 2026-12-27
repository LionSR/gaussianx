"""Read the published points of Figs. 2, S3 and S6 from the bitmaps in the paper.

    python benchmarks/ions/digitize.py 2108.13730v2.pdf

Writes `s3.csv`, `data/fig2_published.csv` and `data/figS6_published.csv`. Needs the `digitize` extra.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import tyro

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate, centres, dominant, embedded_images, runs

HERE = Path(__file__).parent
COUPLINGS = np.round(np.linspace(1.9, 3.5, 17), 1)
# Panel, ξ and the axis values of the top and bottom frame ticks.
PANELS = (("a", -3.0, -1.0, -6.0), ("b", 3.0, 10.5, 9.0))


def panel(image, top, bottom):
    """Energies of the red discs (NGS) and of the crosses drawn on them (DMRG)."""
    red = (image[..., 0] > 180) & (image[..., 1] < 90) & (image[..., 2] < 90)
    dark = image.sum(-1) < 200
    frame = np.flatnonzero(dark.sum(0) > dark.sum(0).max() / 2)[0]
    ticks = centres(dark[:, frame + 3 : frame + 14].sum(1) >= 8)
    legend = ticks[0] + (ticks[-1] - ticks[0]) / 8
    red[: int(legend), red.shape[1] // 2 :] = False
    energy = calibrate((ticks[0], ticks[-1]), (top, bottom))
    y, x = np.nonzero(dark)
    rows = []
    for F_z, (first, last) in zip(COUPLINGS, runs(red.any(0), gap=19), strict=True):
        extent = np.flatnonzero(red[:, first : last + 1].any(1))
        centre, radius = (extent[0] + extent[-1]) / 2, (extent[-1] - extent[0] + 1) / 2
        inside = np.hypot(y - centre, x - (first + last) / 2) < 0.8 * radius
        rows.append((F_z, energy(centre), energy(y[inside].mean())))
    return rows, abs(energy.coef[1])


def energies(paper: Path) -> None:
    """Fig. S3: the plotted energy per site of both methods."""
    rows = []
    for (name, xi, top, bottom), image in zip(PANELS, embedded_images(paper, page=9), strict=True):
        points, per_pixel = panel(image, top, bottom)
        print(f"panel {name}: {per_pixel:.5f} energy units per pixel")
        rows += [(name, xi, *point, per_pixel) for point in points]
    columns = ["panel", "xi", "F_z", "E_NGS_published", "E_DMRG_published", "per_pixel"]
    write_rows(HERE / "s3.csv", pd.DataFrame(rows, columns=columns), float_format="%.5f")


def boundaries(paper: Path) -> None:
    """Fig. 2: the blue circles (NGS) at multiples of 0.1 of ξ, except those that a DMRG star or the frame covers."""
    images = embedded_images(paper, page=3)
    rows = []
    # Filling, bitmap, and the pixels of F_z = 1 and 4; ξ = 3 and −3 are at the pixels 307 and 3301.
    for filling, image, ticks in ((0.5, images[1], (744, 3790)), (0.25, images[0], (342, 3490))):
        force, height = calibrate(ticks, (1.0, 4.0)), calibrate((3.0, -3.0), (307, 3301))
        blue = (image[..., 2] > 120) & (image[..., :2].max(-1) < 60)
        for xi in np.round(np.linspace(-3.0, 3.0, 61), 1):
            chords = runs(blue[round(height(xi))], gap=1)
            # The diameter of a circle is 44 pixels.
            rows += [(filling, xi, force((first + last) / 2)) for first, last in chords if last - first > 40]
    table = pd.DataFrame(rows, columns=["filling", "xi", "F_z"])
    write_rows(HERE / "data" / "fig2_published.csv", table, float_format="%.3f")


def widths(paper: Path) -> None:
    """Fig. S6(b): lower edges of the blue circles, whose radius is 11 pixels. The frame cuts the first and last one."""
    blue = dominant(embedded_images(paper, page=14)[1], "blue", 100)
    column, width = calibrate((4.0, 10.0), (609.5, 2289.5)), calibrate((106.5, 1856.5), (10.0, 2.0))
    rows = []
    for F_z in np.linspace(3.5, 10.0, 14):
        _, lower = max(runs(blue[:, min(round(column(F_z)), 2286)]), key=lambda run: run[1] - run[0])
        rows.append((F_z, width(lower - 11)))
    table = pd.DataFrame(rows, columns=["F_z", "W_z"])
    write_rows(HERE / "data" / "figS6_published.csv", table, float_format="%.3f")


def main(paper: Path) -> None:
    energies(paper)
    boundaries(paper)
    widths(paper)


if __name__ == "__main__":
    tyro.cli(main)
