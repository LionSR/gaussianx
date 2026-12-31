r"""Read the published values of `arXiv:2609.30225` from the vector graphics of Figs. 2, 3 and A1.

    curl -L https://arxiv.org/e-print/2609.30225v1 | tar -xz -C <source>
    python benchmarks/vmg_trajectories/digitize_2609_30225.py <source>/figs

Writes `data_2609/published.csv` with the points of all curves except the single trajectories in Figs. 2(a) and 3(a, b),
whose noise is unknown. For Fig. 2(b) it has the median error for times above 0.5. Needs the `digitize` extra.
"""

import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from figures_2609 import FRAMES
from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, strokes

HERE = Path(__file__).resolve().parent
PANELS = {  # positions of two ticks on each axis and their values
    "2b": Axes((78.383, 309.713), (450.511, 256.226), (0, 10), (-9, 0)),
    "2c": Axes((445.538, 599.758), (217.897, 35.605), (2, 4), (0, 0.8)),
    "2d": Axes((445.538, 599.758), (436.839, 272.776), (2, 4), (0.02, 0.08)),
    "2e": Axes((735.583, 966.913), (208.576, 13.081), (1, 5), (0, 0.25)),
    "2f": Axes((735.583, 966.913), (445.400, 259.238), (1, 5), (0, 0.12)),
    "3c": Axes((482.286, 630.583), (229.464, 79.956), (2, 6), (0, 0.2)),
    "3d": Axes((739.210, 887.507), (229.464, 79.956), (2, 6), (0, 0.2)),
    "A1": Axes((84.061, 449.298), (252.582, 13.081), (1, 4), (0.05, 0.25)),
}
COMPONENTS = {
    "1": (0.8407, 0.9016, 0.9587),
    "2": (0.6719, 0.8144, 0.9007),
    "4": (0.2157, 0.5294, 0.7542),
    "6": (0.0314, 0.1882, 0.4196),
}
SCALES = {
    "8": (0.4757, 0.8381, 0.6835),
    "16": (0.2519, 0.7183, 0.6787),
    "32": (0.2041, 0.5870, 0.6621),
    "64": (0.2092, 0.4512, 0.6312),
    "128": (0.2413, 0.3129, 0.5828),
    "256": (0.2383, 0.1936, 0.3920),
    "512": (0.1624, 0.1024, 0.1934),
    "1024": (0.0450, 0.0148, 0.0209),
}
SIZES = {
    "smallest": (0.4877, 0.8409, 0.6855),
    "8x1": (0.2455, 0.7096, 0.6784),
    "middle": (0.2058, 0.4995, 0.6422),
    "32x1": (0.2429, 0.2035, 0.4128),
    "6x6": (0.2169, 0.1585, 0.3169),
}
CONVERGENCE = {"6x6": (0.1216, 0.4667, 0.7059), "32x1": (1.0, 0.4980, 0.0549)}
BLACK = {"black": (0.0,)}  # dotted and dashed lines, and all symbols outside of the legends
Curve = tuple[str, str, np.ndarray]  # panel, name and points


def inside(panel: str, shapes: list[np.ndarray]) -> list[np.ndarray]:
    """Shapes whose median point lies in a panel, since some lines continue behind the lower edge of Fig. 2(b)."""
    left, top, right, bottom = FRAMES[panel]
    middles = [np.median(xy, axis=0) for xy in shapes]
    return [xy for xy, (x, y) in zip(shapes, middles, strict=True) if left < x < right and top < y < bottom]


def lines(panel: str, shapes: list[np.ndarray]) -> list[np.ndarray]:
    """Values along the lines in a panel, which have more corners than the symbols and the samples of the legends."""
    return [PANELS[panel].values(xy) for xy in inside(panel, shapes) if len(xy) > 12]


def symbols(panel: str, shapes: list[np.ndarray], corners: int) -> np.ndarray:
    """Values of the symbols whose outline has 11 corners (stars), 10 (circles) or 4 (triangles)."""
    chosen = [xy for xy in inside(panel, shapes) if len(xy) == corners]
    if corners == 11:  # The center of a star is the mean of its corners, that of the others the middle of their box.
        places = [np.unique(xy.round(3), axis=0).mean(axis=0) for xy in chosen]
    else:
        places = [(xy.min(axis=0) + xy.max(axis=0)) / 2 for xy in chosen]
    return PANELS[panel].values(np.array(places))


def dimer(figure: Path) -> Iterator[Curve]:
    """Fig. 2."""
    for name, shapes in strokes(figure, COMPONENTS).items():
        if name == "6":  # also the color of the stars
            shapes = [xy for xy in shapes if len(xy) != 11]
        ((time, exponent),) = (points.T for points in lines("2b", shapes))
        grid = np.arange(50, 1001) / 100
        yield "2b", "median", np.array([[float(name), 10 ** np.median(np.interp(grid, time, exponent))]])
    black = strokes(figure, BLACK)["black"]
    for panel in ("2c", "2d"):
        (exact,) = lines(panel, black)
        yield panel, "exact", exact
        yield panel, "sVMG", symbols(panel, black, 11)
        yield panel, "GTA", symbols(panel, black, 10)
        if panel == "2c":
            yield panel, "TWA", symbols(panel, black, 4)
    scales = strokes(figure, SCALES)
    for panel in ("2e", "2f"):
        for name, shapes in scales.items():
            (points,) = lines(panel, shapes)
            yield panel, name, points
        (field,) = lines(panel, black)
        yield panel, "MF", field


def lattices(figure: Path) -> Iterator[Curve]:
    """Fig. 3(c, d)."""
    paths = strokes(figure, SIZES | BLACK)
    for panel, names in (
        ("3c", {"4x1": "smallest", "8x1": "8x1", "16x1": "middle", "32x1": "32x1", "MF": "black"}),
        ("3d", {"2x2": "smallest", "4x4": "middle", "6x6": "6x6", "MF": "black"}),
    ):
        for name, color in names.items():
            (points,) = lines(panel, paths[color])
            yield panel, name, points


def convergence(figure: Path) -> Iterator[Curve]:
    """Fig. A1."""
    for name, shapes in strokes(figure, CONVERGENCE).items():
        yield "A1", name, PANELS["A1"].values(max(shapes, key=lambda xy: np.ptp(xy[:, 0])))


def rows(curves: Iterator[Curve]) -> Iterator[tuple]:
    for panel, name, points in curves:
        for x, value in points[np.argsort(points[:, 0], kind="stable")]:
            if name != "MF":  # Matplotlib moves the corners of the dense mean-field lines when it simplifies them.
                assert abs(x - round(x, 1)) < 1e-3
                x = round(x, 1)
            yield panel, name, f"{x:.4f}".rstrip("0").rstrip("."), f"{value:.6f}"


def main(figures: Path) -> None:
    curves = [
        *dimer(figures / "svmg-bhd-bench-and-res.pdf"),
        *lattices(figures / "bh_1d_vs_2d_ssb.pdf"),
        *convergence(figures / "convNc.pdf"),
    ]
    write_rows(HERE / "data_2609" / "published.csv", rows(curves), ["panel", "curve", "x", "value"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
