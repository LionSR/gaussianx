"""Read the left panel of Fig. 2 of arXiv:2204.02923 from the PNG in its TeX source.

    python -m benchmarks.qsk.digitize <source>

Every series has its own flat colour. A marker centre is the position where the marker
outline overlaps best with the pixels of that colour; `visible` is the overlapping share.
Markers are drawn larger in the panel than in the legend, so the outline size is measured on
the N = 22 markers of the panel. The axes are calibrated on the labelled ticks; no computed
number enters. Needs the `digitize` extra.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.image import imread
from scipy.signal import fftconvolve

from gaussianx.experiment.digitize import calibrate, centres, misfit, runs

HERE = Path(__file__).parent
COLOURS = {
    ("ED", 8): (158, 154, 200), ("ED", 12): (121, 110, 178), ("ED", 16): (91, 52, 149), ("ED", 22): (63, 0, 125),
    ("GCS", 8): (106, 174, 214), ("GCS", 12): (55, 135, 192), ("GCS", 16): (16, 91, 164), ("GCS", 22): (8, 48, 107),
}  # fmt: skip
FIELDS = np.round(np.arange(0, 1.05, 0.1), 1)
TICKS = (20, 15, 10, 5, 0)
STROKE = 6  # pixels
HIDDEN = 0.3  # leave out markers of which less than this share can be seen


def overlap(mask, method, outer):
    """Share of the marker outline found in the mask, for every centre."""
    reach = int(np.ceil(outer)) + 1
    i, j = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    r = np.hypot(i, j) if method == "ED" else np.maximum(abs(i), abs(j))
    outline = (r <= outer) & (r > outer - STROKE)
    return fftconvolve(mask.astype(float), outline, mode="same") / outline.sum()


def main(source: Path, output: Path = HERE) -> None:
    image = np.rint(imread(source / "comparison_zoom_V3_modified.png")[..., :3] * 255).astype(int)
    image = image[:, : image.shape[1] // 2]
    dark = image.max(axis=-1) < 60
    left = runs(dark.mean(axis=0) > 0.7)[0]
    bottom = runs(dark[:, left[0] :].mean(axis=1) > 0.7)[-1]
    # Ticks cross the frame: look just outside it.
    y_ticks = centres(dark[:, left[0] - 5 : left[0] - 2].all(axis=1))
    x_ticks = left[1] + 1 + centres(dark[bottom[1] + 3 : bottom[1] + 6, left[1] + 1 :].all(axis=0))
    to_chi, to_column = calibrate(y_ticks, TICKS), calibrate((0, 1), x_ticks[:2])
    per_pixel = abs(to_chi.coef[1])
    print(f"{per_pixel:.4f} per pixel; ticks off the line by at most {misfit(to_chi, y_ticks, TICKS):.2f} px")

    def column_scores(colour, method, outer):
        score = overlap(abs(image - colour).max(axis=-1) <= 8, method, outer)[: bottom[0]]
        return {g: score[:, round(to_column(g)) - 3 :][:, :7].max(axis=1) for g in FIELDS}

    records = []
    sizes = np.arange(18, 34, 0.5)
    for method in ("ED", "GCS"):
        fit = [
            np.mean([s.max() for s in column_scores(COLOURS[method, 22], method, outer).values()])
            for outer in sizes
        ]
        outer = sizes[np.argmax(fit)]
        print(f"{method}: outer half-size {outer} px")
        for N in (8, 12, 16, 22):
            for g, score in column_scores(COLOURS[method, N], method, outer).items():
                if score.max() < HIDDEN:
                    continue
                # Centre and half-width of the rows that match about equally well.
                rows = np.flatnonzero(score > score.max() - 0.05)
                rows = rows[abs(rows - score.argmax()) <= 8]
                records.append(
                    {"method": method, "N": N, "g": g, "chi_sg": to_chi(rows.mean()),
                     "allowance": per_pixel * (1 + np.ptp(rows) / 2), "visible": score.max()}
                )  # fmt: skip
    table = pd.DataFrame(records)
    table.to_csv(output / "published_fig2_left.csv", index=False, lineterminator="\n", float_format="%.4f")
    print(table.groupby(["method", "N"]).size().to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), *map(Path, sys.argv[2:]))
