r"""Read Tables V and VI of `arXiv:2009.11884` and the convergence curves in its notebook from the TeX source.

    curl -L https://arxiv.org/e-print/2009.11884v3 | tar -xz -C <source>
    python benchmarks/gaussian_purification/digitize_2009_11884.py <source>

Writes `data/published.csv`.
"""

import base64
import re
import struct
import sys
import zlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from gaussianx.experiment import write_rows

DATA = Path(__file__).resolve().parent / "data"

COLUMNS = (  # of Table VI: N_A + N_B with N_A' + N_B'
    "1+1 with 1+1", "1+2 with 1+2", "1+2 with 2+1", "1+3 with 1+3", "1+3 with 2+2", "1+3 with 3+1",
    "2+2 with 1+3", "2+2 with 2+2", "2+2 with 3+1",
)
PLOTS = {  # cells of the notebook
    "field entanglement": 314, "field complexity": 359, "chain entanglement": 387, "chain complexity": 415,
}


def tables(source: Path) -> Iterator[pd.DataFrame]:
    """The entries of both tables over the distance d."""
    tex = (source / "local_optimization.tex").read_text()
    rows = np.array(re.findall(r"^ (\d\d) & (\d\.\d{8}) & (\d\.\d{8}) \\\\$", tex, re.M), float)
    distances, *columns = rows.T
    for curve, values in zip(("non-Gaussian", "Gaussian"), columns, strict=True):
        yield pd.DataFrame({"panel": "V", "curve": curve, "x": distances, "y": values})
    rows = [re.findall(r"\d\.\d{8}", row) for row in re.findall(r"^ \$d=\d\d\$ &(.*)\\\\$", tex, re.M)]
    for panel, half in zip(("VI field", "VI chain"), np.split(np.array(rows, float), 2), strict=True):
        for curve, values in zip(COLUMNS, half.T, strict=True):
            yield pd.DataFrame({"panel": panel, "curve": curve, "x": distances, "y": values})


def points(cell: str) -> np.ndarray:
    """The points of the lowest curve of a plot, which are stored as text or as compressed numbers."""
    curves = [
        np.array(re.findall(r"[\d.]+", line), float).reshape(-1, 2)
        for line in re.findall(r"LineBox\[\{([\d.,`{}\s]*)\}\]", cell)
    ]
    for encoded in re.findall(r'CompressedData\["\s*1:([^"]*)"\]', cell):
        data = zlib.decompress(base64.b64decode("".join(encoded.split())))
        # Five bytes that mark an array of real numbers, the number of its dimensions, the dimensions, the numbers.
        if data[:5] == b"!boRe":
            (rank,) = struct.unpack_from("<i", data, 5)
            shape = struct.unpack_from(f"<{rank}i", data, 9)
            curves.append(np.frombuffer(data, "<f8", offset=9 + 4 * rank).reshape(shape))
    return min(curves, key=lambda curve: curve[-1, 1])


def convergence(source: Path) -> Iterator[pd.DataFrame]:
    """The minimized quantity over the number of the iteration."""
    notebook = (source / "anc/GaussianOptimizationExamples.nb").read_text(errors="replace")
    cells = notebook.split("\nCell[")[1:]
    for curve, index in PLOTS.items():
        iteration, value = points(cells[index]).T
        yield pd.DataFrame({"panel": "notebook", "curve": curve, "x": iteration, "y": value})


if __name__ == "__main__":
    source = Path(sys.argv[1])
    write_rows(DATA / "published.csv", pd.concat([*tables(source), *convergence(source)]).astype({"x": int}))
