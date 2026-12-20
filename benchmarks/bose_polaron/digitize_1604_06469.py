"""Read the published curves of arXiv:1604.06469v1 from the vector figures in its TeX source.

    curl -L https://arxiv.org/e-print/1604.06469v1 | tar -xz -C <source>
    python benchmarks/bose_polaron/digitize_1604_06469.py <source>

Writes `published_1604_06469.nc` beside this script: the spectra of Fig. 2, the phonon
numbers of Fig. 3 and the lines of Fig. 1, in the units of the axes. Each axis is calibrated
on two of its labelled major ticks, read from the same PDF. Needs the `digitize` extra.
"""

import sys
from pathlib import Path

import numpy as np
import pdfplumber

from gaussianx.experiment import write_arrays
from gaussianx.experiment.digitize import calibrate

# CMYK stroke colours as written in the PDFs.
DARK, GOLD, RED = (0.855, 0.848, 0.785, 1.0), (0.153, 0.306, 0.969, 0.0), (0.023, 0.984, 0.816, 0.004)
GREEN, GREY, PINK = (0.789, 0.0, 1.0, 0.0), (0.395, 0.305, 0.285, 0.0), (0.0, 0.781, 0.563, 0.0)


def strokes(pdf: Path) -> list[tuple[tuple, np.ndarray]]:
    """Stroke colour and page coordinates, from the top left, of every drawn curve."""
    with pdfplumber.open(pdf) as document:
        return [(c["stroking_color"], np.array(c["pts"])) for c in document.pages[0].curves]


def curves(paths, colour, min_points: int = 30) -> list[np.ndarray]:
    """Curves of one colour from top to bottom of the page; repeated strokes are kept once."""
    chosen = {}
    for stroke, xy in paths:
        if stroke == colour and len(xy) >= min_points:
            chosen.setdefault(xy.tobytes(), xy)
    return sorted(chosen.values(), key=lambda xy: (xy[:, 1].max(), xy[:, 0].min()))


def main(source: Path) -> None:
    out = {}
    # Fig. 2: ticks at omega = -30 and 20; A = 0 and the top label of each panel.
    paths = strokes(source / "Figure2VersionA.pdf")
    omega = calibrate((54.034, 373.139), (-30.0, 20.0))
    heights = [calibrate((102.598, 7.623), (0.0, 0.8)), calibrate((197.557, 102.580), (0.0, 0.10)),
               calibrate((292.367, 197.404), (0.0, 0.20)), calibrate((387.346, 292.381), (0.0, 0.8))]  # fmt: skip
    for panel, height, xy in zip("abcd", heights, curves(paths, DARK, 100), strict=True):
        out[f"fig2{panel}"] = np.c_[omega(xy[:, 0]), height(xy[:, 1])]
    # Fig. 3: ticks at t = 0 and 5; N_ph = 0 and the top label of each panel.
    paths = strokes(source / "Figure4VersionA.pdf")
    time = calibrate((43.026, 378.483), (0.0, 5.0))
    numbers = [calibrate((97.417, 7.550), (0.0, 1.5)), calibrate((193.398, 116.719), (0.0, 4.0)), calibrate((289.247, 209.373), (0.0, 2.5))]
    for name, colour in (("coherent", GOLD), ("single", RED)):
        for panel, number, xy in zip("abc", numbers, curves(paths, colour, 100), strict=True):
            out[f"fig3{panel}_{name}"] = np.c_[time(xy[:, 0]), number(xy[:, 1])]
    # Fig. 1: ticks at 1/a = -4 and 6 and at omega = 20 and -20.
    paths = strokes(source / "Figure1VersionA.pdf")
    inv_a, energy = calibrate((41.815, 368.815), (-4.0, 6.0)), calibrate((7.050, 208.901), (20.0, -20.0))
    lines = {"polaron": curves(paths, GREEN), "dimer": curves(paths, GREY), "bound": curves(paths, PINK)}
    for name, group in lines.items():
        for index, xy in enumerate(sorted(group, key=lambda xy: -xy[:, 0].max())):
            out[f"fig1_{name}{index}"] = np.c_[inv_a(xy[:, 0]), energy(xy[:, 1])]
    # Each curve has its own number of points; "xy" runs over abscissa and ordinate.
    dims = {key: (f"point_{key}", "xy") for key in out}
    write_arrays(Path(__file__).with_name("published_1604_06469.nc"), out, dims)
    for key, value in out.items():
        print(f"{key:18s} {len(value):5d} points  x {value[:, 0].min():8.3f} … {value[:, 0].max():8.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
