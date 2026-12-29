r"""Read Figs. 1 to 3, S1 and S2 of `arXiv:2010.03583` from the bitmaps in its TeX source.

    curl -L https://arxiv.org/e-print/2010.03583v3 | tar -xz -C <source>
    python benchmarks/cavity_qed/digitize_2010_03583.py <source>

Writes `data/published.csv`. Needs the `digitize` extra.
"""

import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, embedded_images, runs
from gaussianx.observable.spectra import maxima

DATA = Path(__file__).resolve().parent / "data"

# Columns and rows of two points on each axis, and the values there: exponents on logarithmic axes. The positions of the
# frames and of the ticks of Figs. 1 and 3 are rounded to steps of about four pixels, but those of the curves are not.
# In Fig. 3 the markers, which are equidistant, give the horizontal axis, and the vertical one has the same length,
# because the frames are squares. In Fig. 1 we choose the axes for which the curves agree best with ours. This moves
# them by up to four pixels.
WELLS = np.log10([3.7, 0.05])
AXES = {
    "1a": Axes((8.9, 2264.7), (455.3, 64.4), (-2, 2), (0, 0.4)),
    "1b": Axes((8.9, 2264.7), (458.9, 2263.7), (-2, 2), np.log10([5, 0.05])),
    # The ticks labelled with -pi/d and pi/d stand at the momenta -0.75 and 0.75. The bands end at pi/4 = pi/d.
    "2a": Axes((12.4, 542.7), (542.5, 29.5), (-1, 1), (0, 5)),
    "2b": Axes((12.4, 542.7), (542.5, 29.5), (-1, 1), (0, 5)),
    "2c": Axes((12.4, 542.7), (543.5, 30.5), (-1, 1), (0, 0.8)),
    "2d": Axes((12.4, 542.7), (542.5, 29.5), (-1, 1), (0, 0.1)),
    "2e": Axes((12.4, 542.7), (876, 173), (-1, 1), (0.1, 0.4)),
    "3a": Axes((14.05, 2241.07), (14.05, 2241.07), (-2, 2), WELLS),
    "3b": Axes((14.05, 2241.07), (9.73, 2236.76), (-2, 2), WELLS),
    "S1": Axes((28, 560), (270, 28), (-2, 2), (0, 0.5)),
    "S2 g=2": Axes((31, 558), (428, 12), (0, 100), (0, 3.5)),
    "S2 g=5": Axes((31, 558), (425, 12), (0, 100), (0, 1)),
    "S2 g=10": Axes((31, 558), (425.5, 12), (0, 100), (0, 0.5)),
    "S2 g=50": Axes((42, 558), (405, 12), (0, 100), (0, 0.2)),
}
LOGARITHMIC = {"1a": "x", "1b": "xy", "3a": "xy", "3b": "xy", "S1": "x"}
MOMENTA = {  # colors in Fig. 1 of the momenta in units of pi/d
    "0": (22, 0, 90), "0.25": (40, 101, 135), "0.5": (56, 161, 133), "0.75": (120, 202, 123), "1": (235, 230, 130),
}  # fmt: skip


def table(panel: str, curve: str, points: np.ndarray) -> pd.DataFrame:
    """Values at the positions `points` in the bitmap of the panel."""
    values = pd.DataFrame(AXES[panel].values(np.asarray(points, float)), columns=["x", "y"])
    logarithmic = list(LOGARITHMIC.get(panel, ""))
    values[logarithmic] = 10 ** values[logarithmic]
    return values.assign(panel=panel, curve=curve)[["panel", "curve", "x", "y"]]


def positions(panel: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Columns and rows of the values in the bitmap of the panel."""
    logarithmic = LOGARITHMIC.get(panel, "")
    values = [np.log10(v) if axis in logarithmic else v for axis, v in zip("xy", (x, y), strict=True)]
    return AXES[panel].positions(np.stack(np.broadcast_arrays(*values), axis=-1))


def blank(image: np.ndarray, rows: tuple[int, int], columns: tuple[int, int]) -> None:
    """Make everything white outside of the given rows and columns."""
    image[: rows[0]] = image[rows[1] :] = image[:, : columns[0]] = image[:, columns[1] :] = 255


def lines(
    image: np.ndarray, ink: np.ndarray, columns: Iterable[int], thickness: tuple[float, float], faint: float = 0.15
) -> np.ndarray:
    """Points `(column, row)` where a column of pixels crosses a line: the centers of mass of its ink.

    A slanted line has the thickness $v h/\\sqrt{v^2 + h^2}$, where $v$ and $h$ are the amounts of ink on the column and
    on the row through the point. Crossings with another `thickness` are left out, and so are lines without white pixels
    above and below them, which touch another line.
    """
    white, points = image.min(axis=-1) > 180, []
    for column in columns:
        for first, last in runs(ink[:, column] > faint):
            vertical = ink[first : last + 1, column]
            row = np.average(np.arange(first, last + 1), weights=vertical)
            across = ink[round(row)]
            horizontal = next(across[a : b + 1] for a, b in runs(across > faint) if a <= column <= b)
            free = white[max(first - 3, 0) : first, column].any() and white[last + 1 : last + 4, column].any()
            if free and thickness[0] < 1 / np.hypot(1 / vertical.sum(), 1 / horizontal.sum()) < thickness[1]:
                points.append((column, row))
    return np.array(points)


def rings(ink: np.ndarray, column: float, radius: float, width: float, similar: float) -> list[tuple[float, float]]:
    """Points `(column, row)` with a ring marker: maxima of the correlation of the pixels with the picture of a ring.

    The mean of every row is subtracted from both, so horizontal lines do not count.
    """
    reach = round(radius + width)
    offsets = np.arange(-reach, reach + 1)
    ring = np.exp(-(((np.hypot(offsets, offsets[:, None]) - radius) / width) ** 2))
    windows = np.lib.stride_tricks.sliding_window_view(ink[:, round(column) + offsets], len(offsets), axis=0)
    ring, windows = (a - a.mean(axis=-1, keepdims=True) for a in (ring, windows.swapaxes(-1, -2)))
    size = np.linalg.norm(windows, axis=(-2, -1)) * np.linalg.norm(ring)
    correlation = (windows * ring).sum(axis=(-2, -1)) / np.maximum(size, 1e-3 * size.max())
    rows = maxima(np.arange(len(correlation)) + reach, correlation, lowest=similar, separation=radius / 2)[0]
    return [(column, row) for row in rows]


def spectrum(source: Path) -> Iterator[pd.DataFrame]:
    """Fig. 1."""
    (image,) = embedded_images(source / "fig1.pdf")
    columns = range(35, 2240, 25)
    upper = image.copy()
    blank(upper, (14, 446), (14, 2256))
    yield table("1a", "xi", lines(upper, 1 - upper.max(axis=-1) / 255, columns, (4, 12), faint=0.5))
    image[480:880, 1590:2200] = image[1700:2110, 320:410] = 255  # the inset and the color bar
    blank(image, (475, 2245), (0, 2268))
    for momentum, color in MOMENTA.items():
        # The share of the color in pixels that mix it with white
        along = np.subtract(color, 255)
        share = (image - 255) @ along / (along @ along)
        rest = np.linalg.norm(image - 255 - share[..., None] * along, axis=-1)
        yield table("1b", momentum, lines(image, np.where(rest < 20, share, 0), columns, (5.5, 8)))


def bands(source: Path) -> Iterator[pd.DataFrame]:
    """Fig. 2."""
    images = embedded_images(source / "fig2.pdf", on_white=True)
    for panel, number in {"2a": 3, "2b": 0, "2c": 1, "2d": 2, "2e": 4}.items():
        image, columns = images[number], range(16, 542, 6)
        blank(image, (7, len(image) - 7), (11, 546))
        color = np.ptp(image, axis=-1) / 100
        red = (image[..., 0] - image[..., 1:].max(axis=-1)) / 200
        yield table(panel, "exact", lines(image, np.where(red > 0.1, 0, color), columns, (0.8, 3)))
        if panel in ("2a", "2b", "2c"):
            gray = np.where(ndimage.maximum_filter(color, (5, 1)) < 0.25, 1 - image.mean(axis=-1) / 255, 0)
            yield table(panel, "g=0", lines(image, gray, columns, (0.3, 0.8), faint=0.1))
        if panel == "2e":
            yield table(panel, "coulomb", lines(image, red, columns, (0.5, 3), faint=0.3))
            dashes, count = ndimage.label(image.max(axis=-1) < 40)
            whole = [i for i in range(1, count + 1) if 5 < np.count_nonzero(dashes == i) < 40]
            yield table(panel, "ad", np.array(ndimage.center_of_mass(dashes > 0, dashes, whole))[:, ::-1])


def wells(source: Path) -> Iterator[pd.DataFrame]:
    """Fig. 3: the ring markers at 31 couplings without the two on the frame, and the lines between them."""
    images = embedded_images(source / "fig3re.pdf", on_white=True)
    for panel, number in {"3a": 1, "3b": 0}.items():
        image = images[number]
        columns = np.linspace(*AXES[panel].x, 31)
        red = (image[..., 0] - image[..., 1:].mean(axis=-1)).clip(min=0)
        points = [point for column in columns[1:-1] for point in rings(red, column, 10, 4, 0.75)]
        yield table(panel, "pzw", points)
        blank(image, (18, 2230), (18, 2234))
        blue = np.where(red > 40, 0, 1 - image[..., :2].max(axis=-1) / 255)  # not where red dots cover the line
        between = np.round(np.add.outer((columns[:-1] + columns[1:]) / 2, (-12, 0, 12)).ravel()).astype(int)
        yield table(panel, "ad", lines(image, blue, between, (3, 6.4)))


def lengths(source: Path) -> Iterator[pd.DataFrame]:
    """Fig. S1."""
    (image,) = embedded_images(source / "fig1s.pdf")
    blank(image, (8, 267), (32, 557))
    red = (image[..., 0] - image[..., 1:].mean(axis=-1)) / 255
    black = np.where(red < 0.1, 1 - image.mean(axis=-1) / 255, 0)
    yield table("S1", "circular", lines(image, black, range(40, 556, 8), (0.8, 3), faint=0.3))
    yield table("S1", "linear", lines(image, red, range(40, 556), (0.8, 3), faint=0.3))


def cutoffs(source: Path) -> Iterator[pd.DataFrame]:
    """Fig. S2: the ring markers at even photon cutoffs without those on the frame, and the lines between them."""
    panels = [panel for panel in AXES if panel.startswith("S2")]
    for panel, image in zip(panels, embedded_images(source / "fig2s.pdf"), strict=True):
        bottom = round(AXES[panel].y[0])
        columns = np.linspace(*AXES[panel].x, 51)
        green = 1 - image[..., 1] / 255
        points = [point for column in columns[1:-1] for point in rings(green, column, 2.6, 1, 0.7)]
        yield table(panel, "pzw", [point for point in points if 17 < point[1] < bottom - 5])
        blank(image, (17, bottom - 3), (0, image.shape[1]))
        between = np.round((columns[:-1] + columns[1:]) / 2).astype(int)
        yield table(panel, "ad", lines(image, 1 - image[..., :2].max(axis=-1) / 255, between, (0.8, 3), faint=0.5))


if __name__ == "__main__":
    source = Path(sys.argv[1])
    figures = [*spectrum(source), *bands(source), *wells(source), *lengths(source), *cutoffs(source)]
    write_rows(DATA / "published.csv", pd.concat(figures), float_format="%.6g")
