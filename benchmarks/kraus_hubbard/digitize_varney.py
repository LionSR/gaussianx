"""Read the three Fig. 4 curves in Phys. Rev. B 80, 075116 (2009).

Use the published version at https://web.cs.ucdavis.edu/~bai/publications/varneyleebai09.pdf.
The black rectangle marks the axis limits, and the paths join marker centres.
The drawing quantizes coordinates in steps of roughly 0.06 PDF point. Allow
0.12 point in the ordinate for the frame and the path together. The rounded
comparison refers to 0.01 increments used in Fig. 9 of arXiv:1005.5284v2.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pdfplumber

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate

OUT = Path(__file__).parent


def read(path):
    beta = {(0.0, 0.0, 1.0): 24, (1.0, 0.0, 0.0): 12, 0.0: 4}
    rows = []
    with pdfplumber.open(path) as source:
        page = source.pages[3]
        frames = [
            r
            for r in page.rects
            if r["x0"] < 110
            and r["top"] < 100
            and r["width"] > 160
            and 130 < r["height"] < 140
        ]
        frame = frames[0]
        for other in frames[1:]:
            np.testing.assert_allclose(frame["pts"], other["pts"])
        u = calibrate([frame["x0"], frame["x1"]], [0, 16])
        c = calibrate([frame["bottom"], frame["top"]], [0.5, 1.0])
        for curve in page.curves:
            if not (
                curve["x0"] < 110
                and curve["top"] < 100
                and curve["width"] > 160
                and curve["height"] > 120
            ):
                continue
            for x, y in curve["pts"]:
                if 0.5 < u(x) < 8.5:
                    np.testing.assert_allclose(u(x), round(u(x)), atol=0.005)
                    rows.append(
                        dict(
                            u=round(u(x)),
                            beta=beta[curve["stroking_color"]],
                            varney=c(y),
                            varney_reading=0.12 * abs(c.coef[1]),
                        )
                    )
    result = pd.DataFrame(rows)
    assert len(result) == 24 and not result.duplicated(["u", "beta"]).any()
    return result.sort_values(["u", "beta"])


def main(path):
    pub = pd.read_csv(OUT / "published_1005_5284_equilibrium.csv")
    comparison = read(path).merge(
        pub[pub.quantity == "C0_QMC"][["u", "published", "dy"]],
        on="u",
        validate="many_to_one",
    )
    assert len(comparison) == 24
    comparison["delta"] = comparison.varney - comparison.published
    comparison["overlap"] = (
        abs(comparison.delta) <= comparison.varney_reading + comparison.dy
    )
    comparison["rounded_overlap"] = (
        abs(comparison.delta) <= comparison.varney_reading + comparison.dy + 0.005
    )
    rows = comparison.to_dict("records")
    for row in rows:
        for name, value in row.items():
            if isinstance(value, float):
                row[name] = format(value, ".11g")
    write_rows(OUT / "1005_5284_fig9_references.csv", rows)
    print(comparison.groupby("beta")[["overlap", "rounded_overlap"]].sum())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
