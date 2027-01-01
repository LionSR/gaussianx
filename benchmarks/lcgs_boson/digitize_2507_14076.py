r"""Read the curves of `arXiv:2507.14076` from the vector graphics of its figures, and two cuts of Fig. 2(a).

    curl -L https://arxiv.org/e-print/2507.14076v2 | tar -xz -C <source>
    python benchmarks/lcgs_boson/digitize_2507_14076.py <source>

Writes `data_2507/figures/published.csv`. A row is one plotted point. `curve` is the angle in degrees between the cut
and the $q$ axis in Fig. 2, the number of Gaussians in Fig. 3, the rate $\kappa$ in Fig. 4, the drive in Fig. 7, and
the side of the lattice otherwise. Needs the `digitize` extra.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, embedded_images, on_scale, render, strokes

DATA = Path(__file__).resolve().parent / "data_2507" / "figures"
SIDES = (5, 6, 8, 10, 12)


def table(figure: str, curve, points: np.ndarray, error=np.nan, kind: str = "") -> pd.DataFrame:
    values = {"x": points[:, 0], "y": points[:, 1], "error": error}
    return pd.DataFrame({"figure": figure, "kind": kind, "curve": curve} | values)


def inside(paths, left: float, right: float, least: int) -> list[np.ndarray]:
    """Paths of at least `least` points that lie between two abscissas and cover most of this interval."""
    return [p for p in paths if len(p) >= least and p[:, 0].min() > left - 1 and p[:, 0].max() < right + 1]


def figure2(source: Path):
    """Wigner function along the two axes, from the colors of the first panel and of its color bar."""
    figure = source / "Fig_Wigner_vs_exact.pdf"
    picture, bar = render(figure, 144), embedded_images(figure)[0]
    axes, line = Axes((159.7, 978.3), (758.7, 32.5), (-4, 4), (-4, 4)), np.linspace(-3, 3, 61)
    for angle, points in ((0, np.stack([line, 0 * line], axis=1)), (90, np.stack([0 * line, line], axis=1))):
        columns, rows = np.rint(axes.positions(points)).astype(int).T
        # The color bar begins at 0.321 and ends at -0.174.
        values = 0.321 - 0.495 * on_scale(picture[rows, columns], bar[:, bar.shape[1] // 2])
        yield table("2a", angle, np.stack([line, values], axis=1), kind="exact")


def figure3(source: Path):
    """The horizontal axis of the file shows a hundredth of the time in units of the inverse loss rate."""
    colors = {"blue": (0, 0, 1), "red": (1, 0, 0), "green": (0.133, 0.545, 0.133)}
    paths = strokes(source / "Fig_single_photon_obs.pdf", colors)
    number = Axes((451.94, 737.64), (579.86, 330.38), (10, 50), (0, 0.6))
    parity = Axes((835.73, 1192.85), (513.04, 313.45), (0, 50), (0.7, 1.0))
    error = Axes((1315.02, 1672.14), (538.34, 313.45), (0, 50), (-8, -2))
    for figure, axes, left, right in (("3a", number, 380, 738), ("3b", parity, 835, 1193)):
        yield table(figure, 12, axes.values(inside(paths["blue"], left, right, 46)[0]), kind="Gaussians")
        yield table(figure, 0, axes.values(inside(paths["red"], left, right, 46)[0]), kind="exact")
    for color, gaussians in (("red", 6), ("blue", 12), ("green", 24)):
        points = error.values(inside(paths[color], 1314, 1673, 100)[0])
        points[:, 1] = 10 ** points[:, 1]
        yield table("3c", gaussians, points, kind="Gaussians")


def figure4(source: Path):
    """Circles are the exact points and triangles the sums of Gaussians. The values lie in the middle of the symbols."""
    colors = {2: (0.173, 0.627, 0.173), 4: (0.122, 0.467, 0.706), 8: (0.839, 0.153, 0.157)}
    paths = strokes(source / "figu_nonlocal_cropped.pdf", colors)
    x = {"x": (868.1, 1528.14), "x_values": (2.5, 20)}
    upper = Axes(y=(340.12, -23.03), y_values=(0, 2), **x)
    lower = Axes(y=(763.13, 453.85), y_values=(-0.45, -0.35), **x)
    for kappa, drawn in paths.items():
        for figure, axes, low, high in (("4a", upper, -40, 356), ("4b", lower, 392, 779)):
            symbols = [p for p in drawn if low < p[:, 1].mean() < high and np.ptp(p[:, 0]) < 12]
            for kind, corners in (("Gaussians", 4), ("exact", 10)):
                points = [(p.min(axis=0) + p.max(axis=0)) / 2 for p in symbols if len(p) == corners]
                values = axes.values(np.array(points))
                values = values[values[:, 0] > 0.9]
                legend = abs(values[:, 0] - np.round(values[:, 0])) > 0.02
                yield table(figure, kappa, values[~legend], kind=kind)


def figure6(source: Path):
    colors = {5: (1, 0, 0), 6: (0.772, 0, 0), 8: (0.544, 0.001, 0), 10: (0.452, 0.091, 0), 12: (0.361, 0.18, 0)}
    colors["CSR"] = (0.122, 0.467, 0.706)
    paths = strokes(source / "Fig_Parity.pdf", colors)
    comparison = Axes((84.88, 181.26), (215.33, 12.99), (0.5, 1.5), (0.5, 1.0))
    sides = Axes((276.64, 373.01), (239.37, 13.62), (0.5, 1.5), (0.0, 1.0))
    yield table("6a", 6, comparison.values(inside(paths["CSR"], 40, 188, 15)[0]), kind="corner space")
    yield table("6a", 6, comparison.values(inside(paths[6], 40, 188, 15)[0]), kind="Gaussians")
    for side in SIDES:
        long = [p for p in inside(paths[side], 232, 380, 15) if np.ptp(p[:, 0]) > 100]
        yield table("6b", side, sides.values(long[0]), kind="Gaussians")


def figure7(source: Path):
    yellow = (1, 0.737, 0), (0.822, 0.739, 0.159), (0.636, 0.74, 0.325), (0.458, 0.742, 0.484), (0.272, 0.744, 0.649)
    blue = (0.09, 0.742, 0.809), (0.072, 0.596, 0.649), (0.054, 0.444, 0.484), (0.036, 0.298, 0.325)
    levels = {(k + 1) / 10: color for k, color in enumerate((*yellow, *blue, (0.018, 0.146, 0.159), (0,)))}
    paths = strokes(source / "Fig_Dyn.pdf", levels)
    axes = Axes((71.22, 271.17), (290.61, 61.18), (0, 20), (0, 0.8))
    for drive in levels:
        yield table("7", drive, axes.values(inside(paths[drive], 71, 272, 30)[0]), kind="Gaussians")


def figure8(source: Path):
    colors = {5: (1, 0, 0), 6: (0.772, 0, 0), 8: (0.543, 0, 0), 10: (0.269, 0, 0), 12: (0,)}
    paths = strokes(source / "Fig_Gap.pdf", colors)
    decay = Axes((101.37, 223.37), (293.48, 110.01), (2, 8), (-1, 0))
    rate = Axes((352.58, 458.21), (293.48, 37.0), (0.5, 1.5), (0, 5))
    for side in SIDES:
        curve = decay.values(max(inside(paths[side], 81, 244, 30), key=len))
        curve[:, 1] = 10 ** curve[:, 1]
        yield table("8a", side, curve, kind="Gaussians")
        line = next(p for p in inside(paths[side], 303, 466, 18) if np.ptp(p[:, 0]) > 100)
        bars = np.array([p for p in paths[side] if len(p) == 2 and np.ptp(p[:, 0]) == 0 and 303 < p[0, 0] < 466])
        at_point = np.abs(bars.mean(axis=1) - line[:, None]).max(axis=-1) < 0.05
        half = np.where(at_point, np.ptp(bars[:, :, 1], axis=1) / 2, 0).max(axis=1)
        yield table("8b", side, rate.values(line), error=half * 5 / (293.48 - 37.0), kind="Gaussians")


def main(source: Path) -> None:
    figures = figure2, figure3, figure4, figure6, figure7, figure8
    published = pd.concat([part for figure in figures for part in figure(source)])
    write_rows(DATA / "published.csv", published, float_format="%.5g")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
