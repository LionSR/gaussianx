r"""Extract numerical data from published figures.

PDFs are opened with `pypdfium2 <https://pypdfium2.readthedocs.io>`_, and the
strokes of a vector figure come directly from
`pdfplumber <https://github.com/jsvine/pdfplumber>`_ (``page.curves``,
``page.lines``) without additional helpers. The functions below cover what is
needed for a bitmap: locating the axes frame, ticks, and strokes, and calibrating
pixels against tick values. Panel layouts, tick values, and color thresholds
belong in the calling script.

Images are ``(row, column, RGB)`` integer arrays on a 0-255 scale. Install the
``digitize`` extra for the PDF readers and SciPy.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

__all__ = [
    "calibrate",
    "centres",
    "contour_crossings",
    "dominant",
    "embedded_images",
    "frame",
    "jet",
    "misfit",
    "polyline_distance",
    "render",
    "runs",
]


def _rgb(bitmap) -> np.ndarray:
    return np.asarray(bitmap.to_pil().convert("RGB")).astype(np.int32)


def embedded_images(pdf: str | Path, page: int = 1) -> list[np.ndarray]:
    """Bitmaps stored on one page of a PDF, at native resolution and in drawing order."""
    import pypdfium2

    with pypdfium2.PdfDocument(pdf) as document:
        images = document[page - 1].get_objects(filter=[pypdfium2.raw.FPDF_PAGEOBJ_IMAGE])
        return [_rgb(image.get_bitmap()) for image in images]


def render(pdf: str | Path, dpi: int, page: int = 1) -> np.ndarray:
    """Rasterize one page of a PDF."""
    import pypdfium2

    with pypdfium2.PdfDocument(pdf) as document:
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


def misfit(axis: Polynomial, positions, values) -> float:
    """Largest distance of the calibration marks from the line, in pixels."""
    return float(abs(axis(np.asarray(positions, float)) - values).max() / abs(axis.coef[1]))


def polyline_distance(points: np.ndarray, corners: np.ndarray, pixel=(1.0, 1.0)) -> np.ndarray:
    """Distance in pixels between every point and the nearest segment of a polyline.

    Points and corners are rows of two coordinates, and `pixel` is the size of a pixel in units of these coordinates.
    """
    points, corners = points / np.asarray(pixel), corners / np.asarray(pixel)
    start, along = corners[:-1], np.diff(corners, axis=0)
    offset = points[:, None] - start
    position = np.clip((offset * along).sum(-1) / (along**2).sum(-1), 0, 1)
    return np.linalg.norm(offset - position[..., None] * along, axis=-1).min(axis=1)
