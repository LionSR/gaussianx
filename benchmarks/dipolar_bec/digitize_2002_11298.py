r"""Read the six figures of `arXiv:2002.11298` from the files in its TeX source.

    curl -L https://arxiv.org/e-print/2002.11298v1 | tar -xz -C <source>
    python benchmarks/dipolar_bec/digitize_2002_11298.py <source>

Writes `data/published_curves.csv` and `data/published_maps.csv`. The curves and symbols are vector lines, and the table
has all their corners. The maps in Figs. 2 and 3 are bitmaps with 64 colors, and Fig. 5 consists of filled areas. The
second table has their values at the ratios $\varepsilon_{\mathrm{dd}}$ of Fig. 2(b) for every fiftieth atom number.
Needs the `digitize` extra.
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from matplotlib.path import Path as Outline

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate, embedded_images, strokes

DATA = Path(__file__).resolve().parent / "data"

RED, BLUE, BLACK, WHITE = (1, 0, 0), (0, 0, 1), (0,), (1,)
DARK_BLUE, ORANGE = (0, 0.447021, 0.740234), (0.851563, 0.324951, 0.0979004)
YELLOW, PURPLE = (0.929688, 0.693359, 0.125), (0.493896, 0.184082, 0.556641)

# Colors of the areas in Fig. 5, and the smallest number of modes in each of them according to the color bar.
AREAS = {
    1: (0, 0, 0.560547), 4: (0, 0.310059, 1), 7: (0.12207, 1, 0.875), 8: (0.373047, 1, 0.623047),
    9: (0.685547, 1, 0.310059), 10: (0.9375, 1, 0.058991), 11: (1, 0.8125, 0), 12: (1, 0.560547, 0),
    13: (1, 0.24707, 0), 14: (1, 0, 0), 15: (0.748047, 0, 0), 16: (0.498047, 0, 0),
}  # fmt: skip

EPS, ATOMS = (1.2, 2.4), (400, 1400)


class Axes(NamedTuple):
    """Positions of two labelled ticks of each axis on the page, and their values."""

    x: tuple[float, float]
    y: tuple[float, float]
    x_values: tuple[float, float]
    y_values: tuple[float, float]

    def values(self, points: np.ndarray) -> np.ndarray:
        scales = calibrate(self.x, self.x_values), calibrate(self.y, self.y_values)
        return np.stack([scale(position) for scale, position in zip(scales, points.T, strict=True)], axis=-1)

    def positions(self, values: np.ndarray) -> np.ndarray:
        scales = calibrate(self.x_values, self.x), calibrate(self.y_values, self.y)
        return np.stack([scale(value) for scale, value in zip(scales, values.T, strict=True)], axis=-1)

    def hold(self, path: np.ndarray) -> bool:
        low, high = np.sort(np.transpose([self.x, self.y]), axis=0) + [[-1], [1]]
        return bool(np.all((path > low) & (path < high)))


AXES = {
    "1": Axes((39, 263), (173, 5), (300, 1500), (0, 0.4)),
    "2a": Axes((55.545, 361), (156.5, 5.5), EPS, ATOMS),
    "2c": Axes((252, 403), (354, 236.5), EPS, (0, 2)),
    "3a": Axes((55.545, 361), (156, 5), EPS, ATOMS),
    "3b": Axes((55.545, 361), (357.5, 206.5), EPS, ATOMS),
    "4": Axes((75, 411), (258, 6), (80, 110), (0, 12000)),
    "5": Axes((52.5, 360.5), (156.5, 5.5), EPS, ATOMS),
    "6a": Axes((31, 171), (121, 16), (0, 0.2), (0, 5e22)),
    "6b": Axes((210, 350), (121, 16), (0, 2), (0, 5e22)),
    "6c": Axes((31, 171), (276.5, 171.5), (0, 0.4), (0, 5e21)),
    "6d": Axes((210, 350), (276.5, 171.5), (0, 3), (0, 5e21)),
}
# The two curves of Fig. 2(b) have different horizontal axes.
AXES |= {name: Axes((53, 204), (352.837, 236.5), x, (0, 1)) for name, x in (("2b N", ATOMS), ("2b eps_dd", EPS))}


def is_triangle(path: np.ndarray) -> bool:
    return len(path) == 4 and np.array_equal(path[0], path[-1])


def lines(paths: list, axes: Axes) -> np.ndarray:
    """Corners of the curves within a panel. The lines of the legends have two corners."""
    return axes.values(np.concatenate([p for p in paths if len(p) > 2 and not is_triangle(p) and axes.hold(p)]))


def triangles(paths: list, axes: Axes) -> np.ndarray:
    """Data points of the triangular symbols, the means of their corners."""
    return axes.values(np.array([p[:3].mean(axis=0) for p in paths if is_triangle(p)]))


def curves(source: Path) -> pd.DataFrame:
    tables = {}
    paths = strokes(source / "numstat.pdf", {"calculated": RED, "measured": BLACK})
    tables["1", "calculated"] = triangles(paths["calculated"], AXES["1"])
    bars = np.array([[path[:, 0].mean(), path[:, 1].min()] for path in paths["measured"] if len(path) == 4])
    tables["1", "measured"] = AXES["1"].values(bars)

    paths = strokes(source / "phnum.pdf", {"red": RED, "blue": BLUE, "black": BLACK, "white": WHITE})
    tables["2a", "gas-liquid"] = lines(paths["black"], AXES["2a"])
    tables["2a", "vacuum-coherent"] = lines(paths["white"], AXES["2a"])
    tables["2a", "measured"] = triangles(paths["black"], AXES["2a"])
    tables["2b", "N = 1000"] = lines(paths["red"], AXES["2b eps_dd"])
    tables["2b", "eps_dd = 1.92"] = lines(paths["blue"], AXES["2b N"])
    for color, energy in (("blue", "kinetic"), ("red", "two-body"), ("black", "three-body")):
        tables["2c", energy] = lines(paths[color], AXES["2c"])
    # White squares cover the points without a bound state. The table has the highest one of every column.
    squares = strokes(source / "phnum.pdf", {"white": WHITE}, fills=True)["white"]
    squares = np.array([path.mean(axis=0) for path in squares if np.allclose(np.ptp(path, axis=0), 4, atol=0.05)])
    tables["2a", "unbound"] = pd.DataFrame(AXES["2a"].values(squares).round(4)).groupby(0)[1].max().reset_index()

    paths = strokes(source / "dy162.pdf", {"Gaussian": ORANGE, "eGPE": BLUE, "measured": BLACK})
    for name in ("Gaussian", "eGPE"):
        tables["4", name] = lines(paths[name], AXES["4"])
    measured = triangles(paths["measured"], AXES["4"])
    tables["4", "measured"] = measured[(measured[:, 0] > 90) | (measured[:, 1] < 10000)]  # without the legend

    paths = strokes(source / "wave.pdf", {"2.08": DARK_BLUE, "1.92": ORANGE, "1.67": YELLOW, "1.33": PURPLE})
    tables |= {(f"6{p}", ratio): lines(found, AXES[f"6{p}"]) for p in "abcd" for ratio, found in paths.items()}

    tables = {key: pd.DataFrame(np.asarray(table), columns=["x", "y"]) for key, table in tables.items()}
    return pd.concat(tables, names=["figure", "curve"]).reset_index(["figure", "curve"])


def colors(figure: Path, image: int, points: np.ndarray, axes: Axes) -> np.ndarray:
    """Values at `points` as fractions of the color bar, which is the image after the map."""
    picture, bar = embedded_images(figure)[image : image + 2]
    column = calibrate((54.909, 361.036), (0, picture.shape[1]))(axes.positions(points)[:, 0]).astype(int)
    row = calibrate(axes.y, (picture.shape[0], 0))(axes.positions(points)[:, 1]).astype(int)
    pixels = picture[np.clip(row, 0, picture.shape[0] - 1), np.clip(column, 0, picture.shape[1] - 1)]
    scale = bar[:, bar.shape[1] // 2]
    distance = np.abs(pixels[:, None] - scale).sum(axis=-1)
    nearest = distance == distance.min(axis=1, keepdims=True)  # the rows of the bar with this color
    return 1 - nearest @ (np.arange(len(scale)) + 0.5) / nearest.sum(axis=1) / len(scale)


def modes(figure: Path, points: np.ndarray) -> np.ndarray:
    """Smallest numbers of squeezed modes in the filled areas.

    A contour line passes through points of the calculation that have its value, so the largest value next to a point
    counts.
    """
    steps = 0.3 * np.array([(1, 1), (1, -1), (-1, 1), (-1, -1)])
    nearby = (AXES["5"].positions(points)[:, None] + steps).reshape(-1, 2)
    found = np.zeros(len(points), int)
    for number, areas in strokes(figure, AREAS, fills=True).items():
        for area in areas:
            if len(area) > 4:  # the contour lines consist of short pieces
                inside = Outline(area).contains_points(nearby).reshape(len(points), -1)
                found[inside.any(axis=1)] = number
    return found


def maps(source: Path, ratios: np.ndarray, unbound: pd.DataFrame) -> pd.DataFrame:
    points = np.array([(ratio, N) for N in range(400, 1401, 50) for ratio in ratios])
    edge = np.interp(points[:, 0], unbound["x"], unbound["y"], right=0)
    points = points[points[:, 1] > edge + 14]  # half of the height of a square
    log_peak = calibrate((24.568, 118.448), (22.5, 21.5))  # ticks of the color bars
    radius = calibrate((224.635, 342.91), (0.25, 0.1))
    return pd.DataFrame(
        {
            "eps_dd": points[:, 0],
            "N": points[:, 1].astype(int),
            "f_c": colors(source / "phnum.pdf", 0, points, AXES["2a"]),
            "log10_n_peak": log_peak(156 - 151 * colors(source / "denwid.pdf", 0, points, AXES["3a"])),
            "sigma_rho": radius(357.5 - 151 * colors(source / "denwid.pdf", 3, points, AXES["3b"])),
            "modes": modes(source / "squmodes.pdf", points),
        }
    )


def main(source: Path) -> None:
    table = curves(source)
    write_rows(DATA / "published_curves.csv", table.assign(x=table["x"].round(5), y=[f"{y:.5g}" for y in table["y"]]))
    ratios = table.query("figure == '2b' and curve == 'N = 1000'")["x"].drop_duplicates().sort_values().round(4)
    unbound = table.query("curve == 'unbound'")
    write_rows(DATA / "published_maps.csv", maps(source, ratios.to_numpy(), unbound).round(4))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
