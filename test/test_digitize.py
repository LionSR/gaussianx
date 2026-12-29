"""Figure digitization: recover known data from raster and vector figures."""

import shutil

import numpy as np
import pytest

from gaussianx.experiment.digitize import (
    Axes,
    calibrate,
    centres,
    contour_crossings,
    dominant,
    embedded_images,
    frame,
    glyphs,
    ink,
    jet,
    line_crossings,
    misfit,
    on_scale,
    polyline_distance,
    render,
    resemblance,
    runs,
    strokes,
)


def test_runs_join_gaps():
    mask = [1, 1, 0, 1, 0, 0, 0, 1]
    assert runs(mask) == [(0, 1), (3, 3), (7, 7)]
    assert runs(mask, gap=1) == [(0, 3), (7, 7)]
    assert centres(mask, gap=3).tolist() == [3.5]
    assert runs(np.zeros(4)) == [] and centres(np.zeros(4)).size == 0


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.float32])
def test_colour_difference_has_a_sign(dtype):
    # For bytes, 20 - 200 wraps to 76 unless the subtraction promotes the input.
    image = np.array([[[20, 30, 200], [100, 30, 20], [101, 30, 20]]], dtype=dtype)
    np.testing.assert_array_equal(dominant(image, "red", 70), [[False, False, True]])
    np.testing.assert_array_equal(dominant(image, "blue", 70), [[True, False, False]])


def test_lines_and_markers_of_one_color():
    # A blue line of thickness 3 with smooth edges, an open square around column 90 and row 40, and a gray line.
    rows, columns = np.mgrid[:80, :120]
    share = (2 - np.abs(rows - 20 - 0.3 * columns) / np.hypot(1, 0.3)).clip(0, 1) * (columns < 60)
    corners = [(-5, -5), (5, -5), (5, 5), (-5, 5), (-5, -5)]
    square = (1.5 - polyline_distance(np.mgrid[-7:8, -7:8].reshape(2, -1).T, corners)).clip(0, 1).reshape(15, 15)
    share[33:48, 83:98] = square
    blue = np.array([0, 114, 189])
    image = 255 + share[..., None] * (blue - 255.0)
    image[:, 110] = 128
    found = ink(image, blue, 45)
    np.testing.assert_allclose(found, share, atol=1e-12)

    line = [[10, 23], [30, 29], [50, 35]]
    np.testing.assert_allclose(line_crossings(image, found, [10, 30, 50, 70], (2.5, 3.5)), line, atol=0.02)
    assert line_crossings(image, found, [10, 30, 50], (3.5, 5)).shape == (0, 2)

    exact, near = (resemblance(found, square, [89, 90, 91], within) for within in (0, 1))
    np.testing.assert_array_equal(near.argmax(axis=1), 40)
    np.testing.assert_allclose(near.max(axis=1), 1)
    np.testing.assert_allclose(exact[1, 40], 1)
    assert exact[[0, 2]].max() < 0.7
    found[43, 80:100] += 1  # a horizontal line across the square
    assert resemblance(found, square, [90])[0, 40] < 0.9
    np.testing.assert_allclose(resemblance(found, square, [90], skip_lines=True)[0, 40], 1)


def test_contour_lines_between_filled_areas():
    np.testing.assert_array_equal(jet([0, 0.5, 1]), [[0, 0, 127.5], [127.5, 255, 127.5], [127.5, 0, 0]])
    colors, black = jet(np.linspace(0, 1, 4)), np.zeros(3)
    # Two contour lines, the first of them drawn in black.
    pieces = [(colors[1], 20), (black, 2), (colors[2], 20), (colors[3], 20)]
    # No contour lines: a narrow piece, a jump over one area, and a wide black bar.
    pieces += [(colors[2], 5), (colors[3], 20), (colors[1], 20), (black, 6), (colors[2], 20)]
    row = np.concatenate([np.tile(color, (size, 1)) for color, size in pieces])
    assert contour_crossings(row, colors) == [(20.5, 1), (41.5, 2)]
    # The pixels of a bitmap are unsigned 8-bit integers.
    gray = np.array([0, 128, 1, 127], np.uint8)[:, None].repeat(3, axis=1)
    assert contour_crossings(gray[2:].repeat(20, axis=0), gray[:2]) == [(19.5, 0)]


def test_positions_on_a_color_bar():
    # A bar of four colors with three pixels each. The pixels of a bitmap are unsigned 8-bit integers.
    bar = np.array([[255, 255, 255], [200, 100, 0], [0, 100, 200], [0, 0, 0]], np.uint8).repeat(3, axis=0)
    pixels = np.array([[[255, 255, 255], [0, 99, 201]], [[0, 0, 0], [0, 255, 0]]], np.uint8)
    np.testing.assert_allclose(on_scale(pixels, bar), [[0.125, 0.625], [0.875, 0.875]])
    np.testing.assert_allclose(on_scale(pixels, bar, tolerance=10), [[0.125, 0.625], [0.875, np.nan]])


def test_read_a_raster_panel():
    # Two-pixel frame around x in [0, 4], y in [-1, 1], with a line y = x/2 - 1
    # and the frame of a colour bar on the right.
    image = np.full((104, 260, 3), 255)
    for j in (10, 210, 230, 250):
        image[:, j : j + 2] = 0
    image[:2] = image[-2:] = 0
    x = np.arange(20, 200)
    image[np.round(102.5 - 102 * (x - 10.5) / 200).astype(int), x] = (220, 20, 30)

    left, right, top, bottom = frame(image.max(axis=-1) < 90)
    assert (left, right, top, bottom) == (10.5, 210.5, 0.5, 102.5)
    to_x, to_y = calibrate((left, right), (0, 4)), calibrate((bottom, top), (-1, 1))
    rows, columns = np.nonzero(dominant(image, "red", 70))
    assert len(rows) == len(x) and not dominant(image, "blue", 70).any()
    assert abs(to_y(rows) - (to_x(columns) / 2 - 1)).max() <= 0.51 * abs(to_y.coef[1])
    assert misfit(to_x, (left, right, 12.5), (0, 4, 0)) == pytest.approx(2)
    with pytest.raises(ValueError, match="No axes frame"):
        frame(np.zeros((5, 5), bool))


def test_distance_from_a_polyline():
    # Beside a segment, before the first corner, on the corner and nearer to the second segment.
    points = np.array([[2.0, 1.0], [-3.0, 4.0], [4.0, 0.0], [5.0, 2.0]])
    corners = np.array([[0, 0], [4, 0], [4, 0], [4, 3]])  # with a repeated corner
    np.testing.assert_allclose(polyline_distance(points, corners), [1, 5, 0, 1])
    pixel = np.array([0.1, 20])
    np.testing.assert_allclose(polyline_distance(points * pixel, corners * pixel, pixel), [1, 5, 0, 1])


@pytest.mark.parametrize("suffix", ["pdf", "eps"])
def test_read_a_figure_file(tmp_path, suffix):
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("pdfplumber")
    if suffix == "eps" and shutil.which("gs") is None:
        pytest.skip("needs Ghostscript")
    from matplotlib.figure import Figure

    file = tmp_path / f"figure.{suffix}"
    x, y = np.linspace(0, 3, 40), np.sin(np.linspace(0, 3, 40))
    pixels = np.random.default_rng(0).integers(0, 256, (6, 5, 3), dtype=np.uint8)
    figure = Figure(figsize=(4, 3))
    axes = figure.add_axes((0.2, 0.2, 0.6, 0.6), xlim=(0, 3), ylim=(-0.5, 1.5))
    axes.plot(x, y, color=(0.8, 0.1, 0.2))
    axes.fill([1, 2, 2], [0, 0, 1], color=(0.1, 0.8, 0.2), linewidth=0)
    axes.fill([0, 1, 1], [1, 1, 1.4], facecolor="none", linewidth=0, hatch="//")  # a pattern has no color
    figure.figimage(pixels, 5, 5)
    cover = np.linspace(0, 1, 30).reshape(6, 5, 1)
    figure.figimage(np.dstack([pixels, 255 * cover]).round().astype(np.uint8), 100, 5)
    figure.text(0.5, 0.9, "◆", ha="center", va="baseline")
    with matplotlib.rc_context({"path.simplify": False, "image.composite_image": False}):
        figure.savefig(file)

    colors = {"curve": (0.8, 0.1, 0.2), "area": (0.1, 0.8, 0.2), "gray": (0.8,)}
    found = strokes(file, colors)
    (points,) = found["curve"]
    assert not found["area"] and not found["gray"]
    assert len(strokes(file, colors, fills=True)["area"]) == 1
    # The page is 288 x 216 points with the origin at the top left.
    plot = Axes((57.6, 230.4), (172.8, 43.2), (0, 3), (-0.5, 1.5))
    np.testing.assert_allclose(plot.values(points), np.stack([x, y], axis=-1), atol=1e-4)
    np.testing.assert_allclose(plot.positions(plot.values(points)), points, atol=1e-9)
    assert plot.hold(points) and not plot.hold(points + [2, 0])

    marks = glyphs(file, "◆●")
    np.testing.assert_allclose(marks["◆"][:, :2], [[144, 21.6]], atol=0.01)
    assert marks["●"].shape == (0, 3)

    for on_white in (False, True):
        assert any(np.array_equal(image, pixels) for image in embedded_images(file, on_white=on_white))
    if suffix == "pdf":  # EPS files have no transparency.
        blend = 255 + cover * (pixels - 255.0)
        assert any(np.abs(image - blend).max() < 2 for image in embedded_images(file, on_white=True))
    assert render(file, dpi=72).shape == (216, 288, 3)
