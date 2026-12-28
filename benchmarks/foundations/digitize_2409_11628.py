r"""Read the three numerical figures of `arXiv:2409.11628` from the files in its TeX source.

    curl -L https://arxiv.org/e-print/2409.11628v1 | tar -xz -C <source>
    python benchmarks/foundations/digitize_2409_11628.py <source>

Writes `published.csv`. The curves of Fig. 4 are vector lines, and the table has all their corners, also those that
the frame hides at $t > 10$. The maps of Figs. 6 and 8 are bitmaps. The table has points on their white lines, where
the modulus is 0.2, 0.4, 0.6 or 0.8, and the phase on a grid of pixels, read from the color. Needs the `digitize`
extra.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate, embedded_images, runs, strokes


def curves(figure: Path) -> pd.DataFrame:
    """Time and phase along the curves of one panel of Fig. 4."""
    shapes = strokes(figure, {"exact": (0, 0, 1), "naive": (1, 0.5, 0), "levels": (0.5, 0.5, 0.5)})
    time = calibrate((11.496, 355.766), (0, 10))  # the labelled ticks
    heights = np.concatenate(shapes.pop("levels"))[:, 1]  # gray lines at pi, pi/2, -pi/2 and -pi
    phase = calibrate((heights.min(), heights.max()), (np.pi, -np.pi))
    return pd.concat(
        pd.DataFrame({"part": name, "x": time(x), "value": phase(y)})
        for name, paths in shapes.items()
        for x, y in (path.T for path in paths)
    )


def bitmap(figure: Path) -> pd.DataFrame:
    """Points on the white lines, and phases on a grid of pixels, in the map of Fig. 6 or 8."""
    picture, bar = embedded_images(figure)[:2]
    x, y = calibrate((777, 1458), (2 * np.pi, 4 * np.pi)), calibrate((1022, 341), (2 * np.pi, 4 * np.pi))  # ticks
    rows, columns = np.arange(20, 1690), np.arange(120, 1780)  # the map without its edges
    picture = picture[np.ix_(rows, columns)]
    white = picture.min(axis=-1) > 235

    # Middles of the lines in every tenth row and column, where they are not nearly parallel to it.
    crossings = [((a + b) / 2, k) for k in range(0, len(rows), 10) for a, b in runs(white[k]) if b - a < 12]
    crossings += [(k, (a + b) / 2) for k in range(0, len(columns), 10) for a, b in runs(white[:, k]) if b - a < 12]
    column, row = np.array(crossings).T
    lines = pd.DataFrame({"part": "line", "x": x(columns[0] + column), "y": y(rows[0] + row)})

    # The bar shows the phases from pi to -pi in full brightness. The modulus scales the color in the map.
    row, column = np.nonzero(~ndimage.binary_dilation(white, iterations=8) & (picture.max(axis=-1) > 60))
    grid = (row % 25 == 0) & (column % 25 == 0)
    row, column = row[grid], column[grid]
    colors, scale = picture[row, column].astype(float), bar[4:985, 33].astype(float)
    colors, scale = (c / np.linalg.norm(c, axis=1, keepdims=True) for c in (colors, scale))
    overlap = colors @ scale.T
    best = overlap > overlap.max(axis=1, keepdims=True) - 1e-12  # rows of the bar with the same color
    phase = np.angle(best @ np.exp(1j * np.pi * (1 - 2 * (np.arange(len(scale)) + 0.5) / len(scale))))
    return pd.concat(
        [lines, pd.DataFrame({"part": "phase", "x": x(columns[column]), "y": y(rows[row]), "value": phase})]
    )


def main(source: Path) -> None:
    tables = {"4a": curves(source / "figure4a.pdf"), "4b": curves(source / "figure4b.pdf")}
    tables |= {"6": bitmap(source / "figure6.pdf"), "8": bitmap(source / "figure8.pdf")}
    table = pd.concat(tables, names=["figure"]).reset_index("figure")[["figure", "part", "x", "y", "value"]]
    write_rows(Path(__file__).with_name("published.csv"), table.round(5))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
