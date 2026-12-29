r"""Read Figs. 1 and 2 and the energies in Eq. (175) of `arXiv:1609.00735` from its TeX source.

    curl -L https://arxiv.org/e-print/1609.00735v1 | tar -xz -C <source>
    python benchmarks/bravyi_gosset/digitize_1609_00735.py <source>

Writes `data/published.csv`. Both figures are bitmaps. Needs the `digitize` extra.
"""

import re
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, embedded_images

DATA = Path(__file__).resolve().parent / "data"

# Columns and rows of the frame, or of the outer ticks, and the exponents there
ERRORS = Axes((263, 772), (36, 388), (-6, -2), (0, -15))
SEPARATIONS = Axes((105, 455), (48, 382), (8, 40), (-1, -7))

# Degrees of the polynomials in Fig. 1 and strengths U in Fig. 2, with the colors of their curves
DEGREES = {4: (255, 0, 0), 6: (0, 0, 255), 8: (0, 255, 0), 10: (255, 0, 255), 12: (0, 255, 255)}
COUPLINGS = {64: (0, 0, 255), 8: (255, 0, 0), 1: (0, 0, 0)}
SIZES, TICKS = range(8, 41, 4), (105, 149, 193, 236, 280, 324, 367, 411, 455)  # numbers of modes and their columns
SYMBOLS = {  # for one and for two Gaussian states
    1: "....#.... ...#.#... ..#...#.. ..#...#.. .#.....#. #.......# .#.....#. ..#...#.. ..#...#.. ...#.#... ....#....",
    2: "....#.... .#..#..#. ..#.#.#.. ...###... ######### ...###... ..#.#.#.. .#..#..#. ....#....",
}


def colored(image: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    return np.abs(image - color).max(axis=-1) < 3


def errors(source: Path) -> Iterator[pd.DataFrame]:
    """Fig. 1: the mean row of every curve in each column between the edges of the frame."""
    image, *_ = embedded_images(source / "square_root_plot.pdf")
    columns = np.arange(ERRORS.x[0] + 1, ERRORS.x[1])
    for degree, color in DEGREES.items():
        area = colored(image, color)
        area[207:, 309:431] = False  # the legend
        rows = [np.flatnonzero(area[:, column]).mean() for column in columns]
        omega, error = 10 ** ERRORS.values(np.stack([columns, rows], axis=-1)).T
        yield pd.DataFrame({"panel": "1", "curve": f"d={degree}", "x": omega, "y": error})


def separations(source: Path) -> Iterator[pd.DataFrame]:
    """Fig. 2: the rows where most pixels of a symbol have the color of the curve."""
    image, *_ = embedded_images(source / "variational_data.pdf")
    for states, picture in SYMBOLS.items():
        symbol = np.array([list(row) for row in picture.split()]) == "#"
        for U, color in COUPLINGS.items():
            area = colored(image, color)
            strips = np.stack([area[:, column - 4 : column + 5] for column in TICKS])
            windows = np.lib.stride_tricks.sliding_window_view(strips, len(symbol), axis=1).swapaxes(-1, -2)
            rows = (windows & symbol).sum(axis=(-2, -1)).argmax(axis=1) + len(symbol) // 2
            exponents = SEPARATIONS.values(np.stack([TICKS, rows], axis=-1))[:, 1]
            yield pd.DataFrame({"panel": "2", "curve": f"chi={states} U={U}", "x": SIZES, "y": 10**exponents})


def energies(source: Path) -> Iterator[pd.DataFrame]:
    """Eq. (175), where the last digit stands in parentheses."""
    lines = re.findall(r"\$n=(\d+)\$((?:[ &]*\$-[\d.]+\(\d\)\$)+)", (source / "Impurity.tex").read_text())
    values = np.array([re.sub(r"[()&$]", "", line).split() for _, line in lines], float)
    for U, column in zip((1, 8, 64), values.T, strict=True):
        yield pd.DataFrame({"panel": "eq175", "curve": f"U={U}", "x": [int(n) for n, _ in lines], "y": column})


if __name__ == "__main__":
    source = Path(sys.argv[1])
    table = pd.concat([*errors(source), *separations(source), *energies(source)])
    write_rows(DATA / "published.csv", table, float_format="%.8g")
