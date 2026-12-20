"""Read the three paths in Fig. 2 of arXiv:1305.4577v2.

Pass the directory containing the unpacked arXiv source. Only the published
vector paths and labelled tick positions enter the calculation. The grid in
this PDF resolves approximately one twelfth of a point. Allow one such unit
for the path and one for the calibration, including the middle tick in (b).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pdfplumber

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate, misfit

SOURCE = "deFinetti_numerics.pdf"
OUT = Path(__file__).parent / "published_1305_4577_fig2.csv"


def digitize(folder):
    with pdfplumber.open(folder / SOURCE) as document:
        page = document.pages[0]
        paths = [c for c in page.curves if c["width"] > 300 and len(c["pts"]) >= 9]
        paths.sort(key=lambda c: (c["top"] > 250, c["x0"]))
        result = []
        for (name, labels, count), curve in zip(
            (("C", [-0.5, 0, 0.5, 1], 16), ("S", [0, 4, 8], 16), ("A", [0.1, 0.25], 9)),
            paths,
            strict=True,
        ):
            ticks = sorted(
                (
                    t["top"]
                    for t in page.lines
                    if abs(t["x0"] - curve["x0"]) < 0.01
                    and t["height"] == 0
                    and 3.4 < t["width"] < 3.7
                ),
                reverse=True,
            )
            axis = calibrate(ticks, labels)
            x, y = np.array(curve["pts"]).T
            if (
                len(x) != count
                or np.ptp(np.diff(x)) > 0.2
                or misfit(axis, ticks, labels) > 1 / 12
            ):
                raise ValueError(f"Check the ticks and vertices for {name}")
            for j, v in enumerate(axis(y)):
                result.append(
                    dict(
                        observable=name,
                        index=j,
                        published=f"{v:.8f}",
                        reading=f"{abs(axis.coef[1]) / 6:.8f}",
                    )
                )
        return result


if __name__ == "__main__":
    write_rows(OUT, digitize(Path(sys.argv[1])), lineterminator="\n")
