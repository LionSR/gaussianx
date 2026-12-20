"""Read the vertices of Fig. 2 from TVDP_numerics.pdf (arXiv:1206.3102v2).

The labelled ticks are one sample to the left of the first vertex. Retain
the printed abscissa and the elapsed sample count as separate columns.
A digitized ordinate has half the line width plus 0.13 PDF points for
the rounding of the ticks and path. In panel (a) use marker centres.
"""

from pathlib import Path
import sys

import numpy as np
import pdfplumber

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate

OUT = Path(__file__).parent


def read(source: Path):
    with pdfplumber.open(source / "TVDP_numerics.pdf") as doc:
        page = doc.pages[0]
        c = page.curves
        if len(c) != 47 or len(c[0]["pts"]) != 4:
            raise ValueError("Expected the vector figure distributed with v2.")
        axis = calibrate((220.3972, 18.0702), (0, 1))
        for i, (x, y) in enumerate(c[0]["pts"]):
            centre = np.mean(c[i + 1]["pts"][:4], axis=0)
            if abs(centre[0] - x) > 0.001:
                raise ValueError("Different marker abscissae in panel (a)")
            for name, value in (("af_init", y), ("fm_final", centre[1])):
                yield dict(
                    panel="a",
                    quantity=name,
                    x=i + 1,
                    elapsed="",
                    published=round(float(axis(value)), 9),
                    dy=round(float(abs(axis.deriv()(value)) * 0.13), 9),
                )
        # Black solid and red dash-dotted distances, purities and populations.
        # The flat tails of the exact curves are single line segments.
        for panel, name, path, zero, top, high in [
            ("b", "dG_fro", (16, 15), 220.1665, 15.9997, 3),
            ("b", "drho_fro", (18, 17), 220.1665, 15.9997, 3),
            ("c", "pur_ex", (12,), 486.111, 281.944, 1),
            ("c", "pur_fgs", (14, 13), 486.111, 281.944, 1),
            ("d", "nup_ex", (6,), 487.111, 282.944, 4),
            ("d", "nup_fgs", (8, 7), 487.111, 282.944, 4),
            ("d", "ndn_ex", (9,), 487.111, 282.944, 4),
            ("d", "ndn_fgs", (11, 10), 487.111, 282.944, 4),
        ]:
            left = 48.326 if panel == "c" else 422.327
            x = calibrate((left, left + 333.083), (0, 400))
            y = calibrate((zero, top), (0, high))
            parts = [c[k] for k in path]
            if len(path) == 1:
                last = np.asarray(parts[0]["pts"][-1])
                (tail,) = [
                    l
                    for l in page.lines
                    if l["width"] > 245
                    and np.max(abs(np.asarray(l["pts"][0]) - last)) < 0.002
                ]
                parts.append(tail)
            if not np.allclose(
                parts[0]["pts"][-1], parts[1]["pts"][0], atol=0.002, rtol=0
            ):
                raise ValueError(f"Path discontinuity in {name}")
            points = [*parts[0]["pts"], *parts[1]["pts"][1:]]
            samples = [round(float(x(p))) for p, _ in points]
            if samples[0] != 1 or samples[-1] != 417 or min(np.diff(samples)) < 1:
                raise ValueError(f"Unexpected time axis for {name}")
            for (p, value), k in zip(points, samples, strict=True):
                if abs(x(p) - k) > 0.16:
                    raise ValueError(f"Noninteger tick in {name}")
                yield dict(
                    panel=panel,
                    quantity=name,
                    x=k,
                    elapsed=k - 1,
                    published=round(float(y(value)), 9),
                    dy=round(
                        float(
                            abs(y.deriv()(value)) * (parts[0]["linewidth"] / 2 + 0.13)
                        ),
                        9,
                    ),
                )


def main(source: Path, folder: Path = OUT):
    write_rows(
        folder / "published_1206_3102_fig2.csv", list(read(source)), lineterminator="\n"
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
