r"""Read the published values of `arXiv:1805.05190` from the figures in its TeX source.

    curl -L https://arxiv.org/e-print/1805.05190v2 | tar -xz -C <source>
    python benchmarks/lgt/digitize_1805_05190.py <source>

Writes `data/published.csv` with the lines and markers of Figs. 1, 4, 5 and 6(d-f), and `data/published_flux.nc` with
the color maps of the electric flux in Figs. 2, 3 and 6(a-c). The lines of Fig. 6 have more than 9000 points, of which
the table holds every tenth, and their averages over short times. The maps are stored in the figures with one pixel per
link and 1250 or 1875 pixels for the times from 0 to 30, and the file takes one of them every 0.1. Needs the `digitize`
extra.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from gaussianx.experiment import write_arrays, write_rows
from gaussianx.experiment.digitize import Axes, calibrate, embedded_images, on_scale, strokes
from published_1805 import averaged

DATA = Path(__file__).with_name("data")
COLORS = {
    "black": (0, 0, 0),
    "red": (1, 0, 0),
    "green": (0, 1, 0),
    "blue": (0, 0, 1),
    "cyan": (0, 1, 1),
    "magenta": (1, 0, 1),
    "dark blue": (0, 0.43922, 0.74118),
    "orange": (0.85098, 0.31765, 0.0902),
    "yellow": (0.92157, 0.6902, 0.11765),
    "violet": (0.4902, 0.18039, 0.54902),
    "olive": (0.45882, 0.67059, 0.18039),
    "light blue": (0.29804, 0.74118, 0.93333),
}


def markers(shapes: list[np.ndarray], box: Axes, size: tuple[float, float], corners: int = 2) -> np.ndarray:
    """Values at the markers of a panel, in the order of the file.

    `size` is the extent on the page of one path of the marker, and `corners` its number of points. A cross has two
    diagonals and an asterisk four lines. The rising diagonal or the horizontal line stands for the marker, whose place
    is the mean of the corners.
    """
    chosen = [xy for xy in shapes if len(xy) == corners and np.allclose(np.ptp(xy, axis=0), size, atol=0.3)]
    if corners == 2:
        chosen = [xy for xy in chosen if np.prod(xy[1] - xy[0]) <= 0]
    centers = [np.unique(xy, axis=0).mean(axis=0) for xy in chosen]  # a closed path repeats its first corner
    return box.values(np.array([xy for xy in centers if box.hold(xy[None])]))


def line(shapes: list[np.ndarray], box: Axes) -> np.ndarray:
    """Values at the corners of the only line of a panel with one color."""
    (xy,) = [xy for xy in shapes if len(xy) > 12 and box.hold(xy)]
    return box.values(xy)


def at_odd_distances(points: np.ndarray, x: float) -> np.ndarray:
    """Corners of a line over L g = L / a / sqrt(x). They belong to odd distances L / a."""
    distance = 2 * np.rint((points[:, 0] * x**0.5 - 1) / 2) + 1
    return np.column_stack([distance / x**0.5, points[:, 1]])


def at_integers(points: np.ndarray) -> np.ndarray:
    return np.column_stack([np.rint(points[:, 0]), points[:, 1]])


def at_sites(points: np.ndarray, count: int) -> np.ndarray:
    """Values of a line at the first `count` sites or links. Its corners lie there, but not on straight parts."""
    sites = np.arange(1, count + 1)
    return np.column_stack([sites, np.interp(sites, *at_integers(points).T)])


def static_potential(source: Path):
    """Fig. 1: the potential between two static charges in the U(1) theory. The last marker belongs to the legend."""
    shapes = strokes(source / "fig1.pdf", COLORS)

    box = Axes((27.64, 191.65), (72.57, 204.34), (0, 15), (0, -4))
    curves = {
        "Gaussian, x = 100": at_odd_distances(line(shapes["red"], box), 100),
        "Gaussian, x = 400": at_odd_distances(line(shapes["blue"], box), 400),
        "MPS, x = 100": markers(shapes["green"], box, (4.9, 5.2))[:-1],
        "MPS, x = 400": markers(shapes["cyan"], box, (6.4, 0))[:-1],
    }
    for curve, points in curves.items():
        x, exponent = points.T
        yield "1a", curve, np.column_stack([x, 10**exponent])

    box = Axes((226.91, 391.61), (72.27, 203.66), (0, 15), (6, 0))
    masses = {0.125: "dark blue", 0.25: "orange", 0.5: "yellow", 0.75: "violet", 1: "olive", 2: "light blue"}
    crosses = markers(shapes["black"], box, (4.2, 4.4))[:-1].reshape(len(masses), -1, 2)
    for (mass, color), points in zip(masses.items(), crosses, strict=True):
        yield "1b", f"Gaussian, m/g = {mass}", at_odd_distances(line(shapes[color], box), 100)
        yield "1b", f"MPS, m/g = {mass}", points

    right = 592.4  # the frame ends behind the last tick
    box = Axes((428.31, right), (72.65, 204.01), (0, 10 * (right - 428.31) / (584.59 - 428.31)), (14, 0))
    charges = {1.75: "blue", 2.5: "red", 3.25: "green"}
    crosses = markers(shapes["black"], box, (4.2, 4.4))[:-1].reshape(len(charges), -1, 2)
    for (charge, color), points in zip(charges.items(), crosses, strict=True):
        yield "1c", f"Gaussian, Q/g = {charge}", at_odd_distances(line(shapes[color], box), 100)
        yield "1c", f"MPS, Q/g = {charge}", points


def static_su2(source: Path):
    """Figs. 4 and 5: potential, electric flux and correlations of two static color charges."""
    shapes = strokes(source / "fig4.pdf", COLORS)
    asterisk, circle = (5.65, 0), (5.0, 4.9)
    distances = (0, 24)
    potentials = {
        "4a": Axes((21.86, 178.38), (6.72, 129.22), distances, (3, 0)),
        "4b": Axes((226.28, 384.33), (2.09, 129.22), distances, (2, 0.5)),
        "4c": Axes((424.63, 582.31), (7.57, 123.41), distances, (2.5, 0.5)),
        "4j": Axes((21.31, 178.05), (466.19, 574.31), distances, (0, -0.75)),
        "4k": Axes((227.35, 384.63), (465.79, 573.66), distances, (0, -0.75)),
        "4l": Axes((422.84, 580.49), (465.18, 573.59), distances, (0, -0.75)),
    }
    for panel, box in potentials.items():
        yield panel, "Gaussian", at_integers(markers(shapes["blue"], box, asterisk))
        yield panel, "MPS", at_integers(markers(shapes["black"], box, circle, 13))
    box = potentials["4a"]
    yield "4a", "Gaussian, s1 = 1", at_integers(markers(shapes["red"], box, (5.8, 5.0), 4))
    signs = box._replace(y=(2.64, 129.22), y_values=(1, -1))
    yield "4a", "MPS, s1", at_integers(markers(shapes["green"], signs, (3.9, 3.9), 4))
    yield "4a", "MPS, s2", at_integers(markers(shapes["magenta"], signs, (4.1, 4.1)))

    fluxes = {
        "4d": Axes((21.71, 184.1), (152.18, 268.61), (0, 40), (0.9, 0.1)),
        "4e": Axes((225.81, 389.92), (150.5, 268.38), (0, 40), (0.9, 0.1)),
        "4f": Axes((424.36, 588.38), (150.39, 268.16), (0, 40), (0.6, 0.1)),
        "4g": Axes((23.89, 183.68), (306.93, 433.21), (0, 40), (0.22, 0.08)),
        "4h": Axes((225.11, 388.63), (306.22, 433.67), (0, 40), (0.3, 0.1)),
        "4i": Axes((424.13, 587.59), (305.56, 421.85), (0, 40), (0.18, 0.08)),
    }
    for panel, box in fluxes.items():
        yield panel, "Gaussian", at_sites(line(shapes["red"], box), 39)
        yield panel, "MPS", at_sites(line(shapes["black"], box), 39)

    shapes = strokes(source / "fig5.pdf", COLORS)
    correlations = {
        "5a": Axes((26.11, 279.0), (12.67, 208.54), (0, 40), (6e-3, -10e-3)),
        "5b": Axes((330.55, 585.87), (12.1, 208.47), (0, 40), (0.05, -0.2)),
    }
    for panel, box in correlations.items():
        yield panel, "x", at_sites(line(shapes["red"], box), 40)
        yield panel, "y", at_integers(markers(shapes["blue"], box, (5.5, 5.4), 11))
        yield panel, "z", at_integers(markers(shapes["black"], box, (4.1, 4.2)))[:-1]  # without that of the legend


def dynamics_su2(source: Path):
    """Fig. 6(d-f): the correlation of two static color charges in real time."""
    shapes = strokes(source / "fig6.pdf", COLORS)
    for panel, box in {
        "6d": Axes((20.56, 188.01), (151.59, 251.56), (0, 30), (0, -0.75)),
        "6e": Axes((219.44, 386.55), (151.15, 252.14), (0, 30), (0, -0.75)),
        "6f": Axes((418.18, 587.32), (151.33, 252.39), (0, 30), (0, -0.75)),
    }.items():
        points = line(shapes["dark blue"], box)
        yield panel, "Gaussian", points[::10]
        times = np.arange(2, 299) / 10
        yield panel, "Gaussian, averaged", np.column_stack([times, averaged(*points.T, times)])


def flux_maps(source: Path) -> xr.DataArray:
    """Figs. 2, 3 and 6(a-c): the electric flux as a function of time and link."""
    # Values and positions of the first and last labelled tick of each color bar, and positions of its ends
    whole = ((1, -1), (0, 1), (0, 1))
    bars = [whole] * 9 + [
        ((0.9, 0.2), (13.93, 105.32), (10.75, 117.68)),
        ((0.8, 0.1), (20.83, 111.20), (11.02, 117.36)),
        ((0.8, 0.1), (21.40, 111.20), (10.41, 117.65)),
    ]
    times = np.arange(301) / 10
    pictures = [picture for name in (2, 3, 6) for picture in embedded_images(source / f"fig{name}.pdf")]
    flux = []
    for image, bar, (labels, ticks, (top, bottom)) in zip(pictures[::3], pictures[1::3], bars, strict=True):
        columns = np.minimum(times / times[-1] * image.shape[1], image.shape[1] - 1).astype(int)
        position = top + (bottom - top) * on_scale(image[:, columns], bar[:, 0])
        flux.append(calibrate(ticks, labels)(position).T)
    panels = [f"{figure}{panel}" for figure, letters in ((2, "abc"), (3, "abcdef"), (6, "abc")) for panel in letters]
    return xr.DataArray(
        np.array(flux, np.float32),
        {"panel": panels, "time": ("time", times, {"units": "1/epsilon"}), "link": np.arange(1, 100)},
        ("panel", "time", "link"),
        attrs={"long_name": "electric flux <L_n> in Figs. 2 and 3 (cut off at -1 and 1), <L_n^2> in Fig. 6"},
    )


def main(source: Path) -> None:
    curves = [
        pd.DataFrame(points, columns=["x", "y"]).assign(figure=figure, curve=curve)
        for part in (static_potential, static_su2, dynamics_su2)
        for figure, curve, points in part(source)
    ]
    write_rows(DATA / "published.csv", pd.concat(curves), ["figure", "curve", "x", "y"], float_format="%.6g")
    write_arrays(DATA / "published_flux.nc", flux_maps(source).to_dataset(name="flux"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
