r"""Read the points of Fig. 2 of `arXiv:1305.4577` from its vector graphics.

    curl -L https://arxiv.org/e-print/1305.4577v2 | tar -xz -C <source>
    python benchmarks/kraus_hubbard/digitize_1305_4577.py <source>

Writes `published_1305_4577_fig2.csv`. `index` counts the points of a panel from the left. The file places its corners
on a grid with a spacing of 1/12 point. `reading` is the reading error of two spacings, one for the point and one for
the axis. Needs the `digitize` extra.
"""

import sys
from pathlib import Path

import numpy as np

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate, misfit, strokes

HERE = Path(__file__).resolve().parent
LABELS = {"C": [-0.5, 0, 0.5, 1], "S": [0, 4, 8], "A": [0.1, 0.25]}  # of the vertical axes, from below


def main(source: Path) -> None:
    paths = strokes(source / "deFinetti_numerics.pdf", {"black": (0.0,)})["black"]
    curves = [path for path in paths if len(path) >= 9 and np.ptp(path[:, 0]) > 300]
    curves.sort(key=lambda path: (path[0, 1] > 250, path[0, 0]))
    marks = [path for path in paths if len(path) == 2 and np.ptp(path[:, 1]) == 0 and 3.4 < np.ptp(path[:, 0]) < 3.7]
    rows = []
    for (quantity, labels), curve in zip(LABELS.items(), curves, strict=True):
        left = curve[0, 0]
        heights = sorted((mark[0, 1] for mark in marks if abs(mark[:, 0].min() - left) < 0.01), reverse=True)
        axis = calibrate(heights, labels)
        assert misfit(axis, heights, labels) < 1 / 12 and np.ptp(np.diff(curve[:, 0])) < 0.2
        reading = abs(axis.coef[1]) / 6
        rows += [(quantity, i, f"{value:.8f}", f"{reading:.8f}") for i, value in enumerate(axis(curve[:, 1]))]
    write_rows(HERE / "published_1305_4577_fig2.csv", rows, ["observable", "index", "published", "reading"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
