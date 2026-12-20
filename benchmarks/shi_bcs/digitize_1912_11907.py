r"""Extract the vector paths in Fig. 2 of arXiv:1912.11907v1.

Pass fig1.pdf from the source distribution. Coordinates are in PDF points.
Every axis is calibrated on its own ticks. The width of a symbol is not a
statistical error. Report the uncertainty of its centre separately from
the extent of the ink. Omit the line segments clipped by the right spine.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pdfplumber

from gaussianx.experiment.digitize import calibrate, misfit

OUT = Path(__file__).parent / "published_fig2.csv"


def digitize(path: Path):
    with pdfplumber.open(path) as source:
        (page,) = source.pages
        lines, curves = page.lines, page.curves

    def axis(first, dim, values):
        ticks = [a["pts"][0][dim] for a in lines[first : first + len(values)]]
        scale = calibrate(ticks, values)
        # Allow 0.005 pt for the rounding of the ticks and coordinates.
        return scale, (0.005 + misfit(scale, ticks, values)) * abs(scale.coef[1])

    rows = []
    for quantity, x0, y0, y, inset, paths in [
        (
            "gap",
            46,
            56,
            np.arange(5) / 10,
            False,
            [("FEFVM", 667, 61, 4), ("BCSbulk", 666, 1, 0)],
        ),
        (
            "f_shifted",
            30,
            40,
            [-1.70, -1.65],
            False,
            [("FEFVM", 576, 60, 4), ("BCSbulk", 575, 1, 0)],
        ),
        (
            "gap",
            68,
            82,
            np.arange(5) / 10,
            True,
            [
                ("ITVM1e-8", 771, 1, 0),
                ("ITVM1e-12", 772, 1, 0),
                ("ITVM1e-12", 773, 491, 3),
            ],
        ),
        (
            "f_shifted",
            2,
            16,
            -1.64 + np.arange(5) / 200,
            True,
            [
                ("ITVM1e-8", 51, 1, 0),
                ("ITVM1e-12", 52, 1, 0),
                ("ITVM1e-12", 53, 491, 3),
            ],
        ),
    ]:
        tx, dx = axis(x0, 0, np.arange(6) / 100 if inset else np.arange(4) / 10)
        value, dy = axis(y0, 1, y)
        for method, first, count, corners in paths:
            for index in range(first, first + count):
                c = curves[index]
                p = np.asarray(c["pts"])
                if corners:
                    if len(p) != corners + 1 or not np.allclose(p[-1], p[0]):
                        raise ValueError(f"Unexpected symbol on path {index}.")
                    points = [p[:corners].mean(axis=0)]
                else:
                    points = p[1:] if inset else p[:-1]
                for vertex, (x, y) in enumerate(
                    points, start=int(not corners and inset)
                ):
                    raw = tx(x)
                    step = 10000 if inset else 200
                    t = np.rint(raw * step) / step
                    if abs(t - raw) > dx:
                        raise ValueError((index, raw, t, dx))
                    radius = (np.ptp(p[:, 1]) if corners else 0) / 2
                    rows.append(
                        dict(
                            method=method,
                            quantity=quantity,
                            shape={0: "line", 3: "triangle", 4: "circle"}[corners],
                            path=index,
                            vertex=vertex,
                            T=t,
                            T_read=raw,
                            reference=value(y),
                            dT=dx,
                            dy=dy,
                            half_stroke=abs(value.coef[1]) * c["linewidth"] / 2,
                            radius=abs(value.coef[1]) * radius,
                        )
                    )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=Path)
    digitize(parser.parse_args().figure).to_csv(OUT, index=False, lineterminator="\n")
