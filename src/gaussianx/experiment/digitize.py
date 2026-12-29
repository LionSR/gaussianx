r"""Extract numerical data from published figures.

The points of a vector figure come from :func:`strokes` and :func:`glyphs`, which read the file with
`pdfplumber <https://github.com/jsvine/pdfplumber>`_. Bitmaps are read with
`pypdfium2 <https://pypdfium2.readthedocs.io>`_, and the other functions locate
their axes frame, ticks, and strokes. :func:`calibrate` turns positions into the
plotted values for both, and :class:`Axes` does so for the points of a panel.
Panel layouts, tick values, and color thresholds belong in the calling script.

A figure is a PDF or an EPS file, which Ghostscript converts. Images are
``(row, column, RGB)`` integer arrays on a 0-255 scale. Install the ``digitize``
extra for the PDF readers and SciPy.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.polynomial import Polynomial

__all__ = [
    "Axes",
    "calibrate",
    "centres",
    "contour_crossings",
    "dominant",
    "embedded_images",
    "frame",
    "glyphs",
    "jet",
    "misfit",
    "on_scale",
    "polyline_distance",
    "render",
    "runs",
    "strokes",
]


def _pdf(figure: str | Path) -> Path | BytesIO:
    """The file itself, or the PDF that Ghostscript makes of an EPS file, with its bitmaps unchanged."""
    figure = Path(figure)
    if figure.suffix.lower() != ".eps":
        return figure
    command = ["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dEPSCrop", "-sDEVICE=pdfwrite"]
    for channels in ("Color", "Gray"):
        command += [f"-dAutoFilter{channels}Images=false", f"-d{channels}ImageFilter=/FlateEncode"]
        command += [f"-dDownsample{channels}Images=false"]
    command += ["-sstdout=%stderr", "-sOutputFile=-", str(figure)]
    return BytesIO(subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True).stdout)


def strokes(
    figure: str | Path, colors: Mapping[str, Sequence[float]], page: int = 1, *, fills: bool = False
) -> dict[str, list[np.ndarray]]:
    """Lines, rectangles and curves of a vector figure that are drawn with one of the given colors.

    A color has the components that the file states: one for gray, three for RGB and four for CMYK. For every name in
    ``colors`` the result has a list of paths, whose rows are the points ``(x, y)`` on the page from its top left
    corner. With ``fills`` it also has the areas that are filled with the color and have no outline.
    """
    import pdfplumber

    found = {name: [] for name in colors}
    with pdfplumber.open(_pdf(figure)) as document:
        sheet = document.pages[page - 1]
        for item in (*sheet.lines, *sheet.rects, *sheet.curves):
            if not (item["stroke"] or fills):
                continue
            color = np.ravel(item["stroking_color"] if item["stroke"] else item["non_stroking_color"])
            if color.dtype.kind not in "iuf":  # the name of a pattern
                continue
            for name, components in colors.items():
                if len(color) == len(components) and np.allclose(color, components, atol=1e-3):
                    found[name].append(np.array(item["pts"]))
    return found


def glyphs(figure: str | Path, characters: str, page: int = 1) -> dict[str, np.ndarray]:
    """Places of single characters on a page, among them the plot markers of Mathematica, which are text.

    For every character the result has the rows ``(x, y, size)`` with the middle of the character and its base line,
    from the top left corner of the page, and the size of the font as the file states it.
    """
    import pdfplumber

    found = {character: [] for character in characters}
    with pdfplumber.open(_pdf(figure)) as document:
        for item in document.pages[page - 1].chars:
            if item["text"] in found:
                base_line = item["bottom"] + item["y0"] - item["matrix"][5]
                found[item["text"]].append(((item["x0"] + item["x1"]) / 2, base_line, item["size"]))
    return {character: np.reshape(rows, (-1, 3)) for character, rows in found.items()}


def _rgb(bitmap) -> np.ndarray:
    return np.asarray(bitmap.to_pil().convert("RGB")).astype(np.int32)


def embedded_images(figure: str | Path, page: int = 1, *, on_white: bool = False) -> list[np.ndarray]:
    """Bitmaps stored on one page, at native resolution and in drawing order.

    By default, transparent pixels have their stored color, which is often black. With ``on_white``, they show white.
    This option is wrong for bitmaps that a clip path of the page cuts.
    """
    import pypdfium2
    from PIL import Image

    def picture(image) -> np.ndarray:
        stored = image.get_bitmap()
        if not on_white:
            return _rgb(stored)
        # Only rendering applies the transparency. This matrix keeps every pixel in its place.
        image.set_matrix(pypdfium2.PdfMatrix(stored.width, 0, 0, stored.height, 0, 0))
        layer = image.get_bitmap(render=True, scale_to_original=False).to_pil().convert("RGBA")
        white = Image.new("RGBA", layer.size, "white")
        return np.asarray(Image.alpha_composite(white, layer).convert("RGB")).astype(np.int32)

    with pypdfium2.PdfDocument(_pdf(figure)) as document:
        images = document[page - 1].get_objects(filter=[pypdfium2.raw.FPDF_PAGEOBJ_IMAGE])
        return [picture(image) for image in images]


def render(figure: str | Path, dpi: int, page: int = 1) -> np.ndarray:
    """Rasterize one page."""
    import pypdfium2

    with pypdfium2.PdfDocument(_pdf(figure)) as document:
        return _rgb(document[page - 1].render(scale=dpi / 72))


def runs(mask, gap: int = 0) -> list[tuple[int, int]]:
    """Inclusive (first, last) index pairs of the consecutive true entries.

    Runs separated by at most ``gap`` false entries are joined.
    """
    from scipy import ndimage

    mask = np.asarray(mask, bool)
    joined = ndimage.binary_closing(np.pad(mask, gap), np.ones(gap + 1))[gap : gap + mask.size]
    return [(s.start, s.stop - 1) for (s,) in ndimage.find_objects(ndimage.label(joined)[0])]


def centres(mask, gap: int = 0) -> np.ndarray:
    """Midpoints of the :func:`runs` of a mask."""
    return np.array([(first + last) / 2 for first, last in runs(mask, gap)])


def frame(dark, cover: float = 0.5) -> tuple[float, float, float, float]:
    """Centers (left, right, top, bottom) of the lines of the leftmost axes frame.

    A frame line is a run of columns or rows whose dark share exceeds
    ``cover``. The first two vertical lines bound the axes, so a color bar to
    their right is ignored.
    """
    dark = np.asarray(dark)
    columns, rows = centres(dark.mean(axis=0) > cover), centres(dark.mean(axis=1) > cover)
    if len(columns) < 2 or len(rows) < 2:
        raise ValueError(f"No axes frame: {len(columns)} vertical, {len(rows)} horizontal lines.")
    return columns[0], columns[1], rows[0], rows[-1]


def dominant(image, channel: str, by: float) -> np.ndarray:
    """Mask where one of "red", "green", "blue" exceeds both others by more than ``by``."""
    k = ("red", "green", "blue").index(channel)
    others = np.delete(image[..., :3], k, axis=-1).max(axis=-1)
    return np.subtract(image[..., k], others, dtype=np.result_type(image.dtype, np.int16)) > by


def jet(position) -> np.ndarray:
    """RGB colors of MATLAB's map "jet" on a 0-255 scale, at positions between 0 and 1.

    The map of the same name in Matplotlib has its corners at other positions.
    """
    corners = 4 * np.asarray(position)[..., None] - np.array([3, 2, 1])
    return 255 * np.clip(1.5 - np.abs(corners), 0, 1)


def on_scale(pixels, scale, tolerance: float = np.inf) -> np.ndarray:
    """Positions of colors on a color bar, from 0 at its first to 1 at its last end.

    ``pixels`` has the RGB components on its last axis, and ``scale`` is a row or column of pixels along the bar. A
    color gets the mean position of the pixels of the bar that are closest to it. The distance of two colors is the
    sum of the absolute differences of their components, and colors farther than ``tolerance`` from the whole bar are
    NaN.
    """
    pixels, scale = np.asarray(pixels, float), np.asarray(scale, float)
    colors, index = np.unique(pixels.reshape(-1, 3), axis=0, return_inverse=True)
    distance = np.abs(colors[:, None] - scale).sum(axis=-1)
    nearest = distance == distance.min(axis=1, keepdims=True)
    position = nearest @ (np.arange(len(scale)) + 0.5) / nearest.sum(axis=1) / len(scale)
    return np.where(distance.min(axis=1) > tolerance, np.nan, position)[index].reshape(pixels.shape[:-1])


def contour_crossings(line, colors, shortest: int = 9, widest: int = 4) -> list[tuple[float, int]]:
    """Contour lines that one row or column of pixels of a filled contour plot crosses.

    ``line`` has one color per pixel, and ``colors`` lists the colors of the
    areas from the lowest to the highest. Returns the position of every
    crossing in pixels and the index of the contour line between the areas
    ``index`` and ``index + 1``. Pieces of one color with fewer than
    ``shortest`` pixels are ignored, because a drawn contour line that is
    nearly parallel to the row looks like one. The pixels between two areas,
    which belong to a drawn contour line, are at most ``widest``.
    """
    area = ((np.asarray(line, float)[:, None] - np.asarray(colors)) ** 2).sum(axis=-1).argmin(axis=-1)
    pieces = sorted((*piece, i) for i in range(len(colors)) for piece in runs(area == i))
    pieces = [(first, last, i) for first, last, i in pieces if last - first >= shortest - 1]
    return [
        ((last + first) / 2, min(i, j))
        for (_, last, i), (first, _, j) in pairwise(pieces)
        if abs(i - j) == 1 and first - last - 1 <= widest
    ]


def calibrate(positions, values) -> Polynomial:
    """Least-squares line from pixel or page positions to the plotted values.

    The result is callable and ``abs(axis.coef[1])`` is the size of one pixel
    in data units. Calibrate a logarithmic axis on the exponents of its ticks.
    """
    return Polynomial.fit(positions, values, 1).convert()


class Axes(NamedTuple):
    """Positions of two ticks of each axis on the page or in pixels, and the values of these ticks.

    The values of a logarithmic axis are the exponents. Points are rows of two coordinates.
    """

    x: tuple[float, float]
    y: tuple[float, float]
    x_values: tuple[float, float]
    y_values: tuple[float, float]

    def values(self, points: np.ndarray) -> np.ndarray:
        """Plotted values at positions."""
        scales = calibrate(self.x, self.x_values), calibrate(self.y, self.y_values)
        return np.stack([scale(position) for scale, position in zip(scales, points.T, strict=True)], axis=-1)

    def positions(self, values: np.ndarray) -> np.ndarray:
        """Positions of plotted values."""
        return Axes(self.x_values, self.y_values, self.x, self.y).values(values)

    def hold(self, points: np.ndarray) -> bool:
        """Whether all positions lie between the ticks, up to a distance of one."""
        low, high = np.sort(np.transpose([self.x, self.y]), axis=0) + [[-1], [1]]
        return bool(np.all((points > low) & (points < high)))


def misfit(axis: Polynomial, positions, values) -> float:
    """Largest distance of the calibration marks from the line, in pixels."""
    return float(abs(axis(np.asarray(positions, float)) - values).max() / abs(axis.coef[1]))


def polyline_distance(points: np.ndarray, corners: np.ndarray, pixel=(1.0, 1.0)) -> np.ndarray:
    """Distance in pixels between every point and the nearest segment of a polyline.

    Points and corners are rows of two coordinates, and `pixel` is the size of a pixel in units of these coordinates.
    """
    points, corners = points / np.asarray(pixel), corners / np.asarray(pixel)
    start, along = corners[:-1], np.diff(corners, axis=0)
    offset, length = points[:, None] - start, (along**2).sum(-1)
    position = np.clip((offset * along).sum(-1) / np.where(length > 0, length, 1), 0, 1)
    return np.linalg.norm(offset - position[..., None] * along, axis=-1).min(axis=1)
