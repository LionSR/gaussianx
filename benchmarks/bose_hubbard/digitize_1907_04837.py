r"""Read the figures of `arXiv:1907.04837` from the files in its TeX source.

    curl -L https://arxiv.org/e-print/1907.04837v2 | tar -xz -C <source>
    python benchmarks/bose_hubbard/digitize_1907_04837.py <source>

Writes `published_curves.csv` with the corners of all lines and with the symbols, and `published_maps.nc` with the
twelve bitmaps of Fig. 5 and those in the insets of Figs. 7 and 8. Momenta are in units of $\pi$, and logarithms have
the base 10. Needs the `digitize` extra.
"""

import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from gaussianx.experiment import write_arrays, write_rows
from gaussianx.experiment.digitize import Axes, embedded_images, strokes

HERE = Path(__file__).resolve().parent

BLACK, RED, GREEN, BLUE, VIOLET = (0, 0, 0), (1, 0, 0), (0, 2 / 3, 0), (0, 0, 1), (0.5, 0, 0.5)
# Lines of Figs. 1, 4, 6, 7 and 8, and the three momenta of Fig. 5.
NAVY, GOLD, OLIVE, ORANGE, PLUM = PALETTE = [
    (0.368, 0.507, 0.710), (0.881, 0.611, 0.142), (0.560, 0.692, 0.195), (0.923, 0.386, 0.209), (0.528, 0.471, 0.701),
]  # fmt: skip
MOMENTUM_COLORS = [(0.280, 0.715, 0.429), (0.973, 0.622, 0.073), (0.364, 0.618, 0.782)]

# Colors of Fig. 5 at powers of ten of the spectral function. Between them the components are linear in the logarithm.
SCALE = {
    -18: (1, 1, 1), -3: (1, 0.7, 0.4), -1: (1, 0.4, 0.4), 0: (0.6, 0, 0), 1: (0.7, 0.4, 0.7), 2: (0.4, 0.4, 1),
    3: (0, 0, 1), 4: (0, 0, 0.6), 12: (0, 0, 0),
}  # fmt: skip

EMPTY = (127, 0, 0)  # color of the pixels without a mode, which a mask hides

# Width and number of the bins of energy in Fig. 5 by dimension, and in the insets by figure. The caption of Fig. 5
# rounds the widths to 0.13, 0.2 and 0.37.
BINS = {1: (1 / 8, 100), 2: (1 / 5, 119), 3: (10 / 27, 95)}
INSETS = {7: (1 / 8, 91), 8: (1 / 15, 170)}

PANELS = [f"{dim}D U={U}" for dim in (1, 2, 3) for U in (0.1, 1)]
MU, ZONE = (-2, 10), (0, 1)

# Two ticks of each axis, by figure and panel.
AXES = {
    ("1", "U=1"): Axes((45.16, 283.043), (39.316, 88.223), MU, (0, -75)),
    ("1", "U=20"): Axes((45.16, 283.043), (106.641, 158.266), MU, (0, -10)),
    ("1", "inset"): Axes((146.07, 158.68), (38.551, 88.988), (4.048, 4.052), (-18, -20)),
    ("2", PANELS[0]): Axes((30.199, 170.602), (119.863, 33.461), ZONE, (0, 12)),
    ("2", PANELS[1]): Axes((176.52, 316.922), (119.863, 33.461), ZONE, (0, 12)),
    ("2", PANELS[2]): Axes((30.199, 170.602), (218.102, 143.219), ZONE, (0, 20)),
    ("2", PANELS[3]): Axes((176.52, 316.922), (218.102, 143.219), ZONE, (0, 20)),
    ("2", PANELS[4]): Axes((30.199, 170.602), (316.539, 240.648), ZONE, (0, 30)),
    ("2", PANELS[5]): Axes((176.52, 316.922), (316.539, 240.648), ZONE, (0, 30)),
    ("3", "Gaussian"): Axes((36.102, 230.5), (156.301, 26.699), ZONE, (0, 12)),
    ("3", "difference"): Axes((281.102, 475.5), (156.301, 26.699), ZONE, (-1, 1)),
    ("3", "Bogoliubov"): Axes((526.102, 720.5), (156.301, 26.699), ZONE, (0, 12)),
    ("4", "1D"): Axes((103.91, 253.168), (109.059, 23.75), (1, 3), (0, 1.5)),
    ("4", "2D"): Axes((103.91, 253.168), (224.059, 138.75), (1, 3), (0, 1.5)),
    ("6", "1D"): Axes((43.199, 280.801), (130.668, 22.668), (0, 12), (0, 1)),
    ("6", "2D"): Axes((295.199, 532.801), (130.668, 22.668), (0, 25), (0, 1)),
    ("6", "3D"): Axes((547.199, 784.801), (130.668, 22.668), (0, 35), (0, 1)),
    ("7", "modes"): Axes((55.641, 440), (223.211, 44.754), (0, 12), (-3, 6)),
    ("8", "overlap"): Axes((55, 440), (262.867, 46.555), (0, 500), (0, 1)),
    ("9", "edges"): Axes((43.625, 445), (231.176, 30.488), ZONE, (0, 12)),
    ("11", "edges"): Axes((46.625, 448), (278.176, 49.191), ZONE, (0, 12)),
}
# In the first and fourth column of Fig. 5 the spectral function is on the horizontal axis.
for probe, unit, million in (("density", 84.41, 109.938), ("lattice", 436.77, 462.297)):
    for dim, bottom, top, value in ((1, 134.559, 48.16, 12), (2, 233.961, 159.078, 20), (3, 332.961, 257.066, 30)):
        AXES["5", f"{probe} {dim}D"] = Axes((bottom, top), (unit, million), (0, value), (0, 6))

# Names of the lines in the order in which the files draw them, by color. The number after the name of a file is the
# smallest number of corners of these lines, which excludes ticks, legends, arrows and hatches.
LINES = {
    ("2", "Figure02-ExcitationSpectrumPanel.pdf", 100): {
        BLACK: [(panel, edge) for panel in PANELS for edge in ("pair_max", "pair_min")],
        GREEN: [(panel, "goldstone") for panel in PANELS],
        BLUE: [(panel, "doublon") for panel in PANELS],
        RED: [(panel, "bogoliubov") for panel in PANELS],
    },
    ("3", "Figure03-ContinuumZoom.pdf", 100): {
        BLACK: [("Gaussian", "pair_max"), ("Gaussian", "pair_min")]
        + [("difference", name) for name in ("bog_np_min", "bog_2p_min", "pair_min")]
        + [("Bogoliubov", name) for name in ("bog_np_min", "bog_2p_min", "bog_2p_max")],
        GREEN: [("Gaussian", "goldstone"), ("difference", "goldstone")],
        BLUE: [("Gaussian", "doublon")],
        RED: [("Gaussian", "bogoliubov"), ("Bogoliubov", "bogoliubov")],
    },
    ("4", "Figure04-HiggsGap-dim1and2.pdf", 13): {
        color: [("1D", chain), ("2D", side)]
        for color, chain, side in zip(PALETTE[:4], (101, 201, 501, 1001), (11, 21, 51, 101), strict=True)
    },
    ("5", "Figure05-SpectralFunctions.pdf", 13): {
        color: [(f"{probe} {dim}D", K[dim - 1]) for probe in ("density", "lattice") for dim in (1, 2, 3)]
        for color, K in zip(MOMENTUM_COLORS, ((12, 2, 1), (95, 19, 7), (215, 43, 17)), strict=True)
    },
    ("6", "Figure06-ComparisonDensityVSModulation.pdf", 13): {
        NAVY: [("1D", "density"), ("2D", "density"), ("3D", "density")],
        GOLD: [("1D", "lattice"), ("2D", "lattice"), ("3D", "lattice")],
    },
    ("7", "Figure07-ContinuumMergedim1.pdf", 13): {
        color: [("modes", K)] for color, K in zip((NAVY, OLIVE, ORANGE, PLUM), (1, 29, 59, 89), strict=True)
    },
    ("8", "Figure08-time-evolution.pdf", 13): {
        color: [("overlap", K)] for color, K in zip((NAVY, OLIVE, ORANGE, PLUM), (79, 119, 139, 199), strict=True)
    },
    ("9", "Figure09-Bogoliubov-excitations.pdf", 13): {
        BLACK: [("edges", "bog_np_min"), ("edges", "bog_2p_min"), ("edges", "bog_2p_max")],
        RED: [("edges", "bogoliubov")],
    },
    ("11", "Figure10-IteratedBogoliubov.pdf", 100): {
        BLACK: [("edges", "pair_max"), ("edges", "pair_min")],
        GREEN: [("edges", "goldstone")],
        BLUE: [("edges", "doublon")],
        VIOLET: [("edges", "iterated"), ("edges", "iterated_2p_min"), ("edges", "iterated_2p_max")],
    },
}  # fmt: skip


Curve = tuple[tuple[str, str, str | int], np.ndarray]  # figure, panel and name, and positions on the page


def distinct(paths: list[np.ndarray], shortest: int) -> list[np.ndarray]:
    """Lines with at least `shortest` corners. Some files draw a line twice."""
    found = []
    for path in paths:
        if len(path) >= shortest and not any(np.array_equal(path, other) for other in found):
            found.append(path)
    return found


def ground_state(figure: Path) -> Iterator[Curve]:
    """Lines and symbols of Fig. 1, whose panels are drawn in the order of `panels`."""
    panels = ("U=1", "inset", "U=20")
    found = strokes(figure, {"coherent": NAVY, "bogoliubov": GOLD, "gaussian": RED, "dmrg": BLACK})
    for curve in ("coherent", "bogoliubov"):
        paths = distinct(found[curve], 13)
        yield from ((("1", panel, curve), path) for panel, path in zip(panels, paths, strict=True))
    crosses = found["gaussian"][::2]  # one of the two strokes
    circles = [path for path in found["dmrg"] if len(path) == 10 and np.ptp(path[:, 0]) < 6]
    for curve, paths in (("gaussian", crosses), ("dmrg", circles)):
        centers = np.array([(path.min(axis=0) + path.max(axis=0)) / 2 for path in paths[-15:]])  # without the legend
        yield from ((("1", panel, curve), part) for panel, part in zip(panels, np.split(centers, (7, 8)), strict=True))


def lines(source: Path) -> Iterator[Curve]:
    for (figure, file, shortest), names in LINES.items():
        found = strokes(source / file, {color: color for color in names})
        for color, keys in names.items():
            for (panel, curve), path in zip(keys, distinct(found[color], shortest), strict=True):
                yield (figure, panel, curve), path[:, ::-1] if figure == "5" else path


def straight_lines(source: Path) -> Iterator[Curve]:
    """The asymptotes of Fig. 4 and the tops of the lines that stand for isolated modes in Fig. 7."""
    found = strokes(source / "Figure04-HiggsGap-dim1and2.pdf", {"black": BLACK})["black"]
    dashed = [path for path in found if len(path) == 2 and 60 < np.ptp(path[:, 0]) < 70]
    yield from ((("4", panel, "asymptote"), path) for panel, path in zip(("1D", "2D"), dashed, strict=True))
    file = "Figure07-ContinuumMergedim1.pdf"
    names = {color: K for color, [(_, K)] in LINES["7", file, 13].items()}
    for color, paths in strokes(source / file, {color: color for color in names}).items():
        tops = [path[path[:, 1].argmin()] for path in paths if len(path) == 2 and path[:, 1].max() > 400]
        yield ("7", "modes", f"{names[color]} isolated"), np.array(tops)


def curves(source: Path) -> pd.DataFrame:
    tables = []
    for (figure, panel, curve), path in (
        *ground_state(source / "Figure01-ComparisonDMRG.pdf"),
        *lines(source),
        *straight_lines(source),
    ):
        x, y = AXES[figure, panel].values(path).T
        order = np.argsort(x, kind="stable")
        x, y = x[order], y[order]
        if figure == "4":  # the axis is logarithmic
            x = 10**x
        if figure == "8":  # up to 23,593 corners
            times = np.arange(0, 500.5, 0.5)
            x, y = times, np.interp(times, x, y)
        tables.append(pd.DataFrame({"figure": figure, "panel": panel, "curve": curve, "x": x, "y": y}))
    return pd.concat(tables)


def levels(image: np.ndarray) -> np.ndarray:
    """Logarithm of the spectral function at the pixels of a map, from the nearest point of the color scale."""
    level, corners = np.array(list(SCALE)), 255 * np.array(list(SCALE.values()))
    along = np.diff(corners, axis=0)
    offset = image[..., None, :] - corners[:-1]
    part = np.clip((offset * along).sum(axis=-1) / (along**2).sum(axis=-1), 0, 1)
    nearest = np.linalg.norm(offset - part[..., None] * along, axis=-1).argmin(axis=-1)
    found = level[nearest] + np.take_along_axis(part, nearest[..., None], axis=-1)[..., 0] * np.diff(level)[nearest]
    return np.where((image == EMPTY).all(axis=-1), np.nan, found)


def maps(source: Path) -> xr.Dataset:
    """The bitmaps with one pixel for each momentum and each bin, whose upper end is the energy `omega`."""
    images = iter(embedded_images(source / "Figure05-SpectralFunctions.pdf"))
    variables, coords = {}, {"probe": ["density", "lattice"], "U": ("U", [0.1, 1.0], {"units": "J"})}
    for probe in range(2):
        for dim, (width, bins) in BINS.items():
            for U in range(2):
                found = levels(next(images)[::-1])  # the lowest energy first
                name, axes = f"log10_Z_{dim}d", ("probe", "U", f"omega_{dim}d", f"K_{dim}d")
                if name not in variables:
                    empty = np.full((2, 2, bins, found.shape[1]), np.nan, np.float32)
                    variables[name] = (axes, empty, {"units": "1", "long_name": "log10 of Z in units of 1/J"})
                    coords[axes[2]] = (axes[2], width * np.arange(1, bins + 1), {"units": "J"})
                    coords[axes[3]] = (axes[3], np.arange(found.shape[1]), {"units": f"2π/{2 * found.shape[1] - 1}"})
                variables[name][1][probe, U, : len(found)] = found
    files = {7: "Figure07-ContinuumMergedim1.pdf", 8: "Figure08-time-evolution.pdf"}
    for figure, (width, bins) in INSETS.items():
        (image,), energy = embedded_images(source / files[figure]), f"omega_fig{figure}"
        found = levels(image[::-1]).astype(np.float32)
        variables[f"log10_Z_fig{figure}"] = ((energy, "K_1d"), found, {"units": "1", "long_name": "log10 of Z"})
        coords[energy] = (energy, width * np.arange(1, bins + 1), {"units": "J"})
    return xr.Dataset(variables, coords, {"source": "arXiv:1907.04837v2, Figs. 5, 7 and 8"})


def main(source: Path) -> None:
    table = curves(source / "figures")
    rounded = {axis: [f"{value:.6g}" for value in table[axis].round(7) + 0.0] for axis in ("x", "y")}
    write_rows(HERE / "published_curves.csv", table.assign(**rounded))
    write_arrays(HERE / "published_maps.nc", maps(source / "figures"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
