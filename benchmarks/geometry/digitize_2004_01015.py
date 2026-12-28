r"""Read the curves of Fig. 4 of `arXiv:2004.01015` from the vector figure in its TeX source.

    curl -L https://arxiv.org/e-print/2004.01015v4 | tar -xz -C <source>
    python benchmarks/geometry/digitize_2004_01015.py <source>

Writes `published_fig4.csv`: every tenth point of the twelve curves, and the tips of the three arrows on each of them.
The names of the curves are those of the legend. Every axis is calibrated on two of its labelled ticks. Needs the
`digitize` extra.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pdfplumber

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate

COLORS = {"exact": (0, 0, 0), "Lagrangian": (1 / 3, 1 / 3, 1), "McLachlan": (1, 1 / 3, 1 / 3)}
CENTERS = {"a": 129.602, "b": 302.5, "c": 475.5, "d": 648.5}  # horizontal position of the tick 0 on the page
UNIT = 66.461  # distance between the ticks 0 and 1


def main(source: Path) -> None:
    with pdfplumber.open(source / "figure4.pdf") as document:
        shapes = [shape for shape in document.pages[0].curves if shape["stroke"]]
    p = calibrate((35.617, 146.383), (1, -1))
    rows = []
    for panel, center in CENTERS.items():
        q = calibrate((center, center + UNIT), (0, 1))
        for name, color in COLORS.items():
            for shape in shapes:
                if not np.allclose(shape["stroking_color"], color, atol=1e-3):
                    continue
                x, y = np.array(shape["pts"]).T
                if abs(q(x.mean())) > 1.3:  # in another panel
                    continue
                # An arrow has fifteen corners, and the fourteenth is its tip.
                part, chosen = ("arrow", [13]) if len(x) == 15 else ("line", np.r_[0 : len(x) - 1 : 10, len(x) - 1])
                points = pd.DataFrame({"panel": panel, "curve": name, "part": part, "q": q(x), "p": p(y)})
                rows.append(points.iloc[chosen])
    write_rows(Path(__file__).with_name("published_fig4.csv"), pd.concat(rows).round(5))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
