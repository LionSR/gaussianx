r"""Read the points of Fig. 2 of `arXiv:1206.3102` from its vector graphics.

    curl -L https://arxiv.org/e-print/1206.3102v2 | tar -xz -C <source>
    python benchmarks/kraus_hubbard/digitize_1206_3102.py <source>

Writes `published_1206_3102_fig2.csv`. The curves in the panels (b) to (d) have corners at the integers `x` from 1 to
417. The corner at 1 belongs to the initial state, so `elapsed` = `x` - 1 is the time. `dy` is the reading error, which
is 0.13 points for the symbols and half of the line width more for the curves. Needs the `digitize` extra.
"""

import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, strokes

HERE = Path(__file__).resolve().parent
PANELS = {  # positions of two ticks on each axis and their values
    "a": Axes((45.8, 389.9), (220.3972, 18.0702), (1, 4), (0, 1)),
    "b": Axes((422.327, 755.410), (220.1665, 15.9997), (0, 400), (0, 3)),
    "c": Axes((48.326, 381.409), (486.111, 281.944), (0, 400), (0, 1)),
    "d": Axes((422.327, 755.410), (487.111, 282.944), (0, 400), (0, 4)),
}
COLORS = {"black": (0.0,), "red": (1.0, 0.0, 0.0)}
CURVES = {  # in the order in which the file draws the curves of one color
    "b": {"black": ["dG_fro"], "red": ["drho_fro"]},
    "c": {"black": ["pur_ex"], "red": ["pur_fgs"]},
    "d": {"black": ["nup_ex", "nup_fgs"], "red": ["ndn_ex", "ndn_fgs"]},
}
COLUMNS = ["panel", "quantity", "x", "elapsed", "published", "dy"]


def interval(panel: str, points: float) -> float:
    """Change of the plotted value over a distance in points."""
    (upper, lower), (first, last) = PANELS[panel].y, PANELS[panel].y_values
    return round(abs((last - first) / (lower - upper)) * points, 9)


def symbols(paths: dict[str, list[np.ndarray]]) -> Iterator[tuple]:
    """Panel (a): the corners of the dotted line, and the circles above them."""
    (line,) = [path for path in paths["black"] if len(path) == 4 and np.ptp(path[:, 0]) > 300]
    centres = np.array([path[:4].mean(axis=0) for path in paths["red"] if len(path) == 5])
    for x, corner in enumerate(line, 1):
        (circle,) = centres[abs(centres[:, 0] - corner[0]) < 1e-3]
        for name, position in (("af_init", corner), ("fm_final", circle)):
            yield "a", name, x, "", round(PANELS["a"].values(position[None])[0, 1], 9), interval("a", 0.13)


def curves(panel: str, paths: dict[str, list[np.ndarray]]) -> Iterator[tuple]:
    """The curves of a panel, which are drawn in two parts that begin at x = 1 and x = 119."""
    top = PANELS[panel].y_values[1]
    for color, names in CURVES[panel].items():
        values = [PANELS[panel].values(path) for path in paths[color]]
        inside = [xy for xy in values if -0.02 * top < xy[0, 1] < 1.02 * top]
        first, second = ([xy for xy in inside if abs(xy[0, 0] - start) < 0.16] for start in (1, 119))
        for name, part in zip(names, first, strict=True):
            (rest,) = [xy for xy in second if np.allclose(xy[0], part[-1], rtol=0, atol=0.003)]
            points = np.vstack([part, rest[1:]])
            x = points[:, 0].round().astype(int)
            assert x[-1] == 417 and np.diff(x).min() > 0 and abs(points[:, 0] - x).max() < 0.16
            for sample, value in zip(x, points[:, 1], strict=True):
                yield panel, name, sample, sample - 1, round(value, 9), interval(panel, 1.13)


def main(source: Path) -> None:
    paths = strokes(source / "TVDP_numerics.pdf", COLORS)
    rows = [*symbols(paths), *(row for panel in CURVES for row in curves(panel, paths))]
    write_rows(HERE / "published_1206_3102_fig2.csv", rows, COLUMNS)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
