"""Read Figs. 2 to 24 of `arXiv:1005.5284v2` from the graphics files in its TeX source.

    curl -sL https://arxiv.org/e-print/1005.5284v2 | tar -xz -C <source>
    python benchmarks/kraus_hubbard/digitize_1005_5284.py <source>

Positions are in points and count from the upper left corner. The files round them to 1/12 point. The reading error of
a symbol is 0.13 point, for the rounding of the symbol and of the axis, and for a line half of its width is added.
Needs the extra `digitize`.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pdfplumber
from matplotlib.path import Path as Polygon
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate

HERE = Path(__file__).resolve().parent
RED, GREEN, BLUE = (1, 0, 0), (0, 1, 0), (0, 0, 1)
CYAN, MAGENTA, YELLOW, BLACK = (0, 1, 1), (1, 0, 1), (1, 1, 0), 0
ROUNDING = 0.13
TRAPS = (0.0, 0.05, 0.1, 0.25)
PATH = [(i, 0) for i in range(5)] + [(5, i) for i in range(5)] + [(i, i) for i in range(5, -1, -1)]  # Figs. 10, 11


def edges(item) -> np.ndarray:
    return np.array([item[name] for name in ("x0", "top", "x1", "bottom")])


def lies_in(inner, outer, margin: float = 0.2) -> bool:
    return bool(np.all((inner - outer) * [1, 1, -1, -1] >= -margin))


def boxes(page) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Edges of the panels, and of the legends and insets in them. All of them are drawn as white rectangles."""
    found = [edges(item).round(3) for item in page.rects if item["stroke"] and item["stroking_color"] == 1]
    found.sort(key=lambda box: (round(box[1] / 10), box[0]))
    inner = [a for a in found if any(lies_in(a, b) and not lies_in(b, a) for b in found)]
    return [a for a in found if not any(a is b for b in inner)], inner


# ---------------------------------------------------------------------------
# Symbols
# ---------------------------------------------------------------------------


def symbols(page):
    """Color, shape and center of the symbols."""
    items = [item for item in page.curves + page.rects if item["width"] < 10 and item["height"] < 11]
    # The stars of Fig. 7 consist of lines. The horizontal ones are 7 points long.
    items += [item for item in page.lines if item["stroking_color"] == CYAN and abs(item["width"] - 7) < 0.1]
    for item in items:
        shape = "square" if item["object_type"] == "rect" else "other"
        center = (item["x0"] + item["x1"]) / 2, (item["top"] + item["bottom"]) / 2
        if item["object_type"] == "curve" and len(item["pts"]) == 4:
            shape, center = "triangle", np.mean(item["pts"][:3], axis=0)
        yield item["stroking_color"], shape, center


def series(color, shape) -> int:
    """Interaction of a curve in Figs. 8, 10 and 11."""
    return 1 + (YELLOW, GREEN, BLUE, RED, CYAN).index(color) + (0 if shape == "square" else 5)


# File, abscissas and ordinates at the edges of the frame, spacing of the abscissas, and quantity, size, u and V_t.
SYMBOLS = {
    2: ("Plot_E_all_final", (-10, 10), (-150, -300), 1, lambda color, shape, x: ("E", 10, x, "")),
    3: ("Energy_mu", (0, 5), None, 0.5, lambda color, _, x: ("E", 10, {RED: -2, MAGENTA: -6}.get(color, -10), "")),
    4: (
        "Free_Energy_final1", (0.4, 1.6), (0, -400), 0.1,
        lambda color, shape, x: (
            "F", 10, -2 * (RED, GREEN, MAGENTA, CYAN, BLACK).index(color) - (1 if shape == "triangle" else 2), "",
        ),
    ),
    7: (
        "Compare_GS_energy_QMC", (0, 10), (0.1, 0), 1,
        lambda color, shape, x: ("relative_error", {MAGENTA: 8, BLUE: 10, CYAN: 12}[color], x, ""),
    ),
    8: ("Momentum_Distribution_final", (0, 30), (1, 0), 1, lambda *key: ("n_k", 10, series(*key[:2]), "")),
    9: (
        "Spin_Spin_C0_final", (0, 10), (1, 0.5), 1,
        lambda _, shape, x: ("C0" if shape == "square" else "C0_QMC", 10, x, ""),
    ),
    10: ("Spin_Spin_Cd_final", (0, 15), (1, -1), 1, lambda *key: ("C", 10, series(*key[:2]), "")),
    11: ("Magnetic_Structure_final", (0, 15), (80, 0), 1, lambda *key: ("S", 10, series(*key[:2]), "")),
    12: ("Density_mu_final", (-2, 2), None, 0.5, lambda *_: ("n", 10, 6, "")),
    18: (
        "Pairing_trap_T0_final", (-10, 10), (0.6, 0), 1,
        lambda color, _, x: ("P", 10, x, dict(zip((RED, GREEN, BLUE, CYAN), TRAPS))[color]),
    ),
}
# All ticks of an axis, where the paper has no labels at the ends or the ticks are not equidistant after the rounding.
TICKS = {
    3: ((11.5, 69.583, 127.583, 185.667), (0, -400, -800, -1200)),
    10: ((11.0, 62.0, 113.083, 164.167, 215.167), (1, 0.5, 0, -0.5, -1)),
    11: ((11.0, 62.0, 113.083, 164.167, 215.167), (80, 60, 40, 20, 0)),
    12: ((47.667, 120.667, 193.583), (1.25, 1.0, 0.75)),
}


def read_symbols(source: Path, figure: int):
    name, x_values, y_values, step, key = SYMBOLS[figure]
    with pdfplumber.open(source / f"{name}.pdf") as document:
        page = document.pages[0]
        (left, top, right, bottom), *_ = boxes(page)[0]
        abscissa = calibrate((left, right), x_values)
        ordinate = calibrate(*TICKS.get(figure, ((top, bottom), y_values)))
        seen = []
        for color, shape, (x, y) in symbols(page):
            index = round(abscissa(x) / step)
            if abs(abscissa(x) / step - index) > 0.05:  # a symbol of the legend
                continue
            quantity, size, u, V_t = key(color, shape, index)
            row = {"figure": figure, "quantity": quantity, "L": size, "u": u, "V_t": V_t}
            row |= {"x": float(round(index * step, 8)), "published": round(ordinate(y), 10)}
            row |= {"dx": 0.0, "dy": round(ROUNDING * abs(ordinate.deriv()(0)), 10)}
            if row not in seen:  # Fig. 4 contains every symbol twice
                seen.append(row)
    return seen


# ---------------------------------------------------------------------------
# Lines
# ---------------------------------------------------------------------------


def read_line(items, panel, inner, color, x_values, y_values, places, keep=lambda item: True):
    """Ordinates of a line at the given abscissas, with the reading errors of both coordinates."""
    left, top, right, bottom = panel
    pieces = [
        item
        for item in items
        if item["stroking_color"] == color
        and item["pts"][0] != item["pts"][-1]
        and lies_in(edges(item), panel)
        and not any(lies_in(edges(item), box) for box in inner if box is not panel)
        and keep(item)
    ]
    x, y = np.array(sorted({point for item in pieces for point in item["pts"]})).T
    columns, inverse = np.unique(x, return_inverse=True)
    middle = np.bincount(inverse, weights=y) / np.bincount(inverse)
    half = ROUNDING + max(item["linewidth"] for item in pieces) / 2
    abscissa, ordinate = calibrate(x_values, (left, right)), calibrate((top, bottom), y_values)
    values = ordinate(np.interp(abscissa(places), columns, middle))
    dx, dy = half / abs(abscissa.deriv()(0)), half * abs(ordinate.deriv()(0))
    return [
        {"x": round(float(place), 9), "published": round(value, 10) + 0.0, "dx": round(dx, 10), "dy": round(dy, 10)}
        for place, value in zip(places, values)
    ]


def read_lines(source: Path, figure: int):
    """Figs. 5, 14 and 19."""
    colors = {
        5: dict(zip((RED, GREEN, BLUE, CYAN, MAGENTA, BLACK), range(-5, -11, -1), strict=True)),
        14: {MAGENTA: "A", CYAN: "O_M"},
        19: dict(zip((RED, GREEN, BLUE, CYAN), TRAPS, strict=True)),
    }
    name, panels_u, x_values, y_values, places = {
        5: ("Pairing_finite_T_final", (None,), (0, 1.2), (0.5, 0), np.arange(21, 121) / 100),
        14: ("Mott_AF", (25, 50, 75, 100), (0, 0.4), (0.5, 0), np.arange(1, 101) / 250),
        19: ("Pairing_trap_therm_5_10_final", (-10, -5), (0, 2), (0.6, 0), np.arange(1, 101) / 50),
    }[figure]
    with pdfplumber.open(source / f"{name}.pdf") as document:
        page = document.pages[0]
        panels, inner = boxes(page)
        for u, panel in zip(panels_u, panels, strict=True):
            for color, meaning in colors[figure].items():
                key = {"figure": figure, "quantity": meaning if figure == 14 else "P", "L": 10}
                key |= {"u": meaning if figure == 5 else u, "V_t": meaning if figure == 19 else ""}
                if figure == 5:  # an open circle marks the first temperature with pairing
                    (center,) = [center for ink, _, center in symbols(page) if ink == color]
                    axes = calibrate(panel[::2], x_values), calibrate(panel[1::2], y_values)
                    x, y = (round(axis(place), rounding) for axis, place, rounding in zip(axes, center, (9, 10)))
                    dx, dy = (round(ROUNDING * abs(axis.deriv()(0)), 10) for axis in axes)
                    yield key | {"quantity": "beta_circle", "x": x, "published": y, "dx": dx, "dy": dy}
                items = page.curves + (page.lines if figure != 5 else [])  # the axes of Fig. 5 have the color of a line
                for row in read_line(items, panel, inner, color, x_values, y_values, places):
                    yield key | row


def read_ramps(source: Path):
    """Figs. 21 to 24."""

    def lines(figure, direction, T_f, *arguments, **options):
        key = {"figure": figure, "direction": direction, "T_f": T_f}
        return [key | row for row in read_line(*arguments, **options)]

    with pdfplumber.open(source / "Crossover_inset.pdf") as document:
        page = document.pages[0]
        (panel,), inner = boxes(page)
        _, *insets = inner
        frames = {"ground": (panel, (-7, 7), (-80, -250))}
        frames |= {f"ground_{name}": (box, (-2, 2), (-158, -164)) for name, box in zip("ab", insets, strict=True)}
        for name, (box, x_values, y_values) in frames.items():
            axes = calibrate(box[::2], x_values), calibrate(box[1::2], y_values)
            heights = {}
            for item in page.curves:
                x, y = np.mean(item["pts"][:3], axis=0)
                size = 8 if name == "ground" else 4.5
                if item["stroking_color"] == BLACK and len(item["pts"]) == 4 and abs(item["width"] - size) < 0.02:
                    if box[1] < y < box[3] and abs(axes[0](x) - round(axes[0](x))) < 0.01 and abs(axes[0](x)) < 7.5:
                        heights[round(axes[0](x))] = y
            for u, y in sorted(heights.items()):
                error = round(ROUNDING * abs(axes[1].deriv()(0)), 10)
                key = {"figure": 21, "direction": name, "T_f": "", "x": float(u)}
                yield key | {"published": round(axes[1](y), 10), "dx": 0.0, "dy": error}
        items = page.curves + page.lines
        for T_f, color in ((1, YELLOW), (10, MAGENTA), (100, CYAN)):
            box, *values = frames["ground"]
            yield from lines(21, "main", T_f, items, box, inner, color, *values, np.linspace(-7, 7, 71))
        for T_f, color in ((100, CYAN), (250, RED)):
            for direction, name in (("fwd", "ground_a"), ("rev", "ground_b")):
                box, *values = frames[name]
                yield from lines(21, direction, T_f, items, box, inner, color, *values, np.linspace(-2, 2, 41))
    with pdfplumber.open(source / "Crossover_Pairing_final.pdf") as document:
        page = document.pages[0]
        (panel,), inner = boxes(page)
        for T_f, color in ((100, CYAN), (250, RED)):
            for direction in ("fwd", "rev"):  # the pairing is zero in the ramps from 2 to -2

                def keep(item, zero=direction == "rev"):
                    return (item["top"] > panel[3] - 1) == zero

                yield from lines(
                    22, direction, T_f, page.curves + page.lines, panel, inner, color, (-2, 2), (0.01, 0),
                    np.linspace(-2, 2, 41), keep=keep,
                )
    for figure, name, limits in ((23, "energy", (-300, -600)), (24, "pairing", (0.5, 0.2))):
        with pdfplumber.open(source / f"Dynamic_trap_{name}.pdf") as document:
            page = document.pages[0]
            panels, inner = boxes(page)
            for T_f, panel in zip((100, 200), panels, strict=True):
                for direction, color in (("inc", CYAN), ("dec", MAGENTA)):
                    yield from lines(
                        figure, direction, T_f, page.curves + page.lines, panel, inner, color, (0.1, 0.25), limits,
                        np.linspace(0.1, 0.25, 61),
                    )


# ---------------------------------------------------------------------------
# Maps and surfaces
# ---------------------------------------------------------------------------


def picture(page) -> np.ndarray:
    """The bitmap of Fig. 6, which the file holds in horizontal strips."""
    strips = [
        np.frombuffer(image["stream"].get_data(), dtype=np.uint8).reshape((*image["srcsize"][::-1], 3))
        for image in page.images
    ]
    return np.concatenate(strips)


def read_pairing(page):
    """Fig. 6: range of the pairing in the patches of 5 x 5 pixels around the points of the grid."""
    pixels = picture(page)
    bar = pixels[49:585, 746]
    ticks = np.flatnonzero(pixels[49:585, 725].max(axis=1) == 0) + 49
    axis = calibrate(ticks, np.arange(8, 0, -1) / 20)
    classes = {}
    for index, color in enumerate(dict.fromkeys(map(tuple, bar[::-1]))):
        rows = 49 + np.flatnonzero((bar == color).all(axis=1))
        low = 0.0 if rows[-1] == 584 else max(0.0, axis(rows[-1] + 1))  # one pixel for the rounding of the ticks
        classes[color] = low, 0.5 if rows[0] == 49 else axis(rows[0] - 1), index  # the pairing is at most 1/2
    for i, j in np.ndindex(10, 11):
        x = np.clip(round(114 + 598 * i / 9), 115, 711)
        y = np.clip(round(583 - 534 * j / 10), 50, 582)
        patch = pixels[max(49, y - 2) : min(584, y + 3), max(114, x - 2) : min(713, x + 3)]
        found = [classes[color] for color in map(tuple, patch.reshape(-1, 3)) if color in classes]
        (low, _, first), (_, high, last) = np.min(found, axis=0), np.max(found, axis=0)
        row = {"u": i - 10, "mu": j / 2, "lower": low, "upper": high, "pixels": len(found)}
        yield row | {"colour_min": int(first), "colour_max": int(last)}


def triangles(page) -> tuple[np.ndarray, np.ndarray]:
    """Corners of the triangles of a surface, from the clip paths of their images, and the three of every triangle."""
    content = page.page_obj.attrs["Contents"].resolve().get_data()
    assert content.startswith(b"q 0.1 0 0 0.1 0 0 cm")
    number = rb"([\d.]+) ([\d.]+) "
    paths = re.findall(number + rb"m\s+" + number + rb"l\s+" + number + rb"l\s+h\s+W n", content)
    assert len(paths) == len(page.images)
    points, members = np.unique(np.array(paths, float).reshape(-1, 2), axis=0, return_inverse=True)
    return points * [0.1, -0.1] + [0, page.height], members.reshape(-1, 3)


class Projection:
    """Heights on a surface in three dimensions, from the ends of the axes and grid lines on the page.

    A coordinate has an error of 0.045 point, half of 1/12 point and the rounding of the decimals. With the
    pseudoinverse B of the matrix of the known points, a perturbation of all coordinates bounds the error of a height.
    """

    def __init__(self, ticks):
        known, positions = map(np.array, zip(*ticks, strict=True))
        self.inverse = np.linalg.pinv(known)
        self.map = self.inverse @ positions
        assert abs(known @ self.map - positions).max() < 0.05

    def __call__(self, position, x, y) -> dict[str, float]:
        point = np.array([1.0, x, y, 0.0])
        point[-1] = (position[1] - (point @ self.map)[1]) / self.map[-1, 1]
        assert abs(position[0] - (point @ self.map)[0]) < 0.12
        slope = abs(self.map[-1, 1]) - 0.045 * abs(self.inverse[-1]).sum()
        error = 0.045 * (1 + abs(point @ self.inverse).sum()) / slope
        return {"published": round(point[-1], 8), "dy": round(error, 8)}


def read_antiferromagnet(page):
    """Fig. 13: correlations of the sites 1 to 10 for the inverse temperatures 0.01 to 1."""
    points, members = triangles(page)
    # Successive points of one site are less than 2 points apart horizontally, those of neighbors at least 17.
    i, j = members.ravel(), np.roll(members, 1, axis=1).ravel()
    near = abs(points[i, 0] - points[j, 0]) < 4
    links = coo_array((np.ones(near.sum()), (i[near], j[near])), shape=(len(points), len(points)))
    count, site = connected_components(links, directed=False)
    curves = sorted((points[site == k] for k in range(count)), key=lambda curve: curve[0, 0])
    lines, ticks = [line["pts"] for line in page.lines], []
    for d in range(0, 11, 2):
        ticks += [((1, d, 0, 0), lines[d][0]), ((1, d, 1, 0), lines[d][1]), ((1, d, 1, 1), lines[d + 1][1])]
    for k in range(6):
        a, b = lines[18 + 2 * k : 20 + 2 * k]
        ticks += [((1, 0, 0, k / 5), a[0]), ((1, 0, 1, k / 5), a[1]), ((1, 10, 1, k / 5), b[1])]
    height = Projection(ticks)
    for d, curve in enumerate(curves, 1):
        for k, position in enumerate(curve, 1):
            yield {"d": d, "beta": k / 100} | height(position, d, k / 100)


def read_density(page):
    """Fig. 16: densities on the lattice for four traps. Every site has its own abscissa on the page."""
    points, _ = triangles(page)
    for k, V_t in enumerate((0.01, 0.05, 0.1, 0.25)):
        lines = [line["pts"] for line in page.lines[30 * k : 30 * (k + 1)]]
        ticks = [((1, 0, 0, 0), lines[0][0]), ((1, 5, 0, 0), lines[2][0]), ((1, 0, 5, 0), lines[8][0])]
        for m, (h, v) in enumerate(((0, 10), (5, 10), (10, 10), (10, 0), (10, 5))):
            ticks += [((1, h, v, z), position) for z, position in enumerate(lines[2 * m + 1])]
        for m, (h, v) in enumerate(((0, 10), (10, 10), (10, 0))):
            ticks.append(((1, h, v, 0.5), lines[14 + (m == 2)][int(m > 0)]))
        height = Projection(ticks)
        sites = np.indices((10, 10)).reshape(2, -1).T + 1
        abscissas = height.map[0, 0] + sites @ height.map[1:3, 0]
        panel = points[(points[:, 0] > 190) + 2 * (points[:, 1] > 147) == k]
        nearest = abs(abscissas[:, None] - panel[:, 0]).argmin(axis=1)
        assert len(set(nearest)) == len(panel) == 100
        for (h, v), position in zip(sites, panel[nearest], strict=True):
            yield {"V_t": V_t, "h": h, "v": v} | height(position, h, v)


def scale(page):
    """Function that returns the place of the color of an area on the color bar with 64 colors."""
    (bar,) = page.images
    colors = np.frombuffer(bar["stream"].get_data(), dtype=np.uint8).reshape(64, 3)[::-1] / 255

    def place(item) -> int:
        distance = abs(colors - item["non_stroking_color"]).max(axis=1)
        assert distance.min() < 1 / 255 + 0.0002
        return int(distance.argmin())

    return place


def areas(page):
    """Trap, frame and filled areas of the four panels of a figure."""
    frames = [item for item in page.rects if item["stroke"] and item["stroking_color"] == 1 and item["width"] > 100]
    frames.sort(key=lambda item: (round(item["top"] / 10), item["x0"]))
    for V_t, frame in zip(TRAPS, frames, strict=True):
        yield V_t, frame, [item for item in page.curves if item["fill"] and lies_in(edges(item), edges(frame))]


def read_central_density(page):
    """Fig. 15: two triangles of the same color for every cell of the grid."""
    place = scale(page)
    for V_t, frame, items in areas(page):
        left, top, right, bottom = edges(frame)
        cells = {}
        for item in items:
            x, y = (item["x0"] + item["x1"]) / 2, (item["top"] + item["bottom"]) / 2
            cell = int((bottom - y) * 20 / (bottom - top)), int((x - left) * 20 / (right - left))
            cells.setdefault(cell, []).append(place(item))
        assert len(cells) == 400
        for (i, j), (color, other) in sorted(cells.items()):
            assert color == other
            row = {"V_t": V_t, "u_left": j - 10, "mu_low": i / 2 - 5, "bin": color}
            yield row | {"lower": color / 32, "upper": (color + 1) / 32}


def read_trap_pairing(page):
    """Fig. 17: range of the pairing at the points of the grid.

    The contours have the spacing 0.01, and an area has the color of its lower contour. The range covers all areas
    within the reading error of the point.
    """
    place, steps = scale(page), np.linspace(-ROUNDING, ROUNDING, 5)
    for V_t, frame, items in areas(page):
        left, top, right, bottom = edges(frame)
        assert [place(item) for item in items[:12]] == [64 * k // 100 for k in range(12)]
        row, column = np.indices((11, 11))
        x, y = left + column * (right - left) / 10, bottom - row * (bottom - top) / 10
        points = [(x.clip(left + 0.1, right - 0.1), y.clip(top + 0.1, bottom - 0.1))]
        for dx, dy in np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2):
            points.append(((x + dx).clip(left + 0.01, right - 0.01), (y + dy).clip(top + 0.01, bottom - 0.01)))
        points = np.moveaxis(points, 1, -1)
        colors = np.full(points.shape[:-1], -1)
        for item in items:
            covered = Polygon(np.array(item["pts"])).contains_points(points.reshape(-1, 2))
            colors[covered.reshape(colors.shape)] = place(item)
        for j, i in np.ndindex(11, 11):
            found = colors[:, j, i]
            row = {"V_t": V_t, "u": i - 10, "mu": j / 2, "bin": found[0], "lower": found[found >= 0].min() / 64}
            yield row | {"upper": min(1.0, (found.max() + 1) / 64 + 0.01)}


def read_particles(page):
    """Fig. 17: vertices of the lines for 0, 50, 100 and 150 particles, which lie on the lines of the grid.

    The printed numbers interrupt the lines. The first vertices next to them do not lie on the grid.
    """
    pieces = ((10, 16, 17, 17), (12, 18, 16, 12), (13, 18, 12, 9), (15, 10, 4))
    for (V_t, frame, _), lengths in zip(areas(page), pieces, strict=True):
        left, top, right, bottom = box = edges(frame)
        white = [line["pts"] for line in page.lines if line["stroking_color"] == 1 and lies_in(edges(line), box)]
        assert len(white) == sum(lengths)
        cell = np.array([(right - left) / 10, (bottom - top) / 10])
        du, dmu = (0.25 + ROUNDING) / cell * [1, 0.5]
        for k, (length, end) in enumerate(zip(lengths, np.cumsum(lengths), strict=True)):
            points = (np.array(white[end - length : end]).reshape(-1, 2) - [left, bottom]) / (cell * [1, -1])
            on_grid = abs(points - points.round()) < 0.012
            points = np.where(on_grid, points.round(), points)[on_grid.any(axis=1)]
            for x, y in np.unique(points.round(5), axis=0):
                yield {"V_t": V_t, "N": 50 * k, "u": round(x - 10, 5), "mu": y / 2, "du": du, "dmu": dmu}


def read_pair_function(page):
    """Fig. 20: vertices of the contours on the lines of the grid. The paper does not give their levels."""
    for V_t, frame, items in areas(page):
        origin, size = np.array([frame["x0"], frame["bottom"]]), np.array([frame["width"], frame["height"]])
        dx, dy = (0.25 + ROUNDING) * 9 / size
        for level, item in enumerate(items[1:], 1):
            red = float(item["non_stroking_color"][0])  # grows linearly along the color map
            points = (np.unique(np.array(item["pts"]), axis=0) - origin) / (size / [9, -9])
            # An area at the edge of the panel is closed along the edge.
            points = points[(points.min(axis=1) > 0.02) & (points.max(axis=1) < 8.98)]
            for x, y in points:
                key = {"V_t": V_t, "level": level, "red": red, "colour": round(63 * red)}
                yield key | {"kx": x + 1, "ky": y + 1, "dx": dx, "dy": dy}


MAPS = {
    "6": ("Pairing_all", read_pairing),
    "13": ("Antiferro", read_antiferromagnet),
    "15": ("Density_trap_mu_u", read_central_density),
    "16": ("Density_profile_10minusu15", read_density),
    "17": ("Pairing_trap", read_trap_pairing),
    "17_particles": ("Pairing_trap", read_particles),
    "20": ("Symmetry_wave", read_pair_function),
}


def main(source: Path, folder: Path = HERE) -> None:
    order = (2, 3, 4, 5, 7, 8, 9, 12, 14, 18, 19)
    equilibrium = [row for n in order for row in (read_symbols if n in SYMBOLS else read_lines)(source, n)]
    write_rows(folder / "published_1005_5284_equilibrium.csv", equilibrium)
    magnetic = []
    for figure in (10, 11):
        for row in sorted(read_symbols(source, figure), key=lambda row: (row["u"], row["x"])):
            x, y = PATH[round(row["x"])]
            key = {name: row[name] for name in ("figure", "quantity", "u")}
            magnetic.append(key | {"x": x, "y": y, "value": f"{row['published']:.5f}"})
    write_rows(folder / "published_1005_5284_fig10_11.csv", magnetic)
    write_rows(folder / "published_1005_5284_ramps.csv", list(read_ramps(source)))
    for figure, (name, read) in MAPS.items():
        with pdfplumber.open(source / f"{name}.pdf") as document:
            write_rows(folder / f"published_1005_5284_fig{figure}.csv", list(read(document.pages[0])))


if __name__ == "__main__":
    main(Path(sys.argv[1]), *map(Path, sys.argv[2:]))
