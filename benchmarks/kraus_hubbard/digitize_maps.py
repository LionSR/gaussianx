r"""Read the maps and three-dimensional surfaces of arXiv:1005.5284v2.

Use the figure files in the TeX source. Figure 6 is an RGB image with
a labelled bar. Figures 13 and 16 consist of triangular image patches.
Their clipping paths give the projected vertices independently of the
painted colours. Figures 15, 17 and 20 retain the vector polygons.
No calculated ordinates enter the extraction.
"""

from itertools import pairwise
from pathlib import Path
import re
import sys

from matplotlib.path import Path as Polygon
import numpy as np
import pdfplumber
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from gaussianx.experiment import write_arrays, write_rows
from gaussianx.experiment.digitize import calibrate

OUT = Path(__file__).parent
TRAPS = (0.0, 0.05, 0.1, 0.25)


def raster(page):
    """The source is split horizontally into four losslessly encoded strips."""
    data = np.concatenate(
        [
            np.frombuffer(i["stream"].get_data(), dtype=np.uint8).reshape(
                (*i["srcsize"][::-1], 3)
            )
            for i in page.images
        ]
    )
    if data.shape != (657, 875, 3):
        raise ValueError("Unexpected Fig. 6 raster")
    return data


def palette_colours(data):
    """The lower end of the bar is blue, the upper end red."""
    colours = list(dict.fromkeys(map(tuple, data[49:585, 746][::-1])))
    if len(colours) != 64:
        raise ValueError("Unexpected Fig. 6 palette.")
    return colours


def palette_indices(page, folder):
    """Keep the colour index of every pixel in the frame, masking the contour labels."""
    import xarray as xr

    data = raster(page)
    colors = palette_colours(data)
    field = data[49:584, 114:713]
    index = np.full(field.shape[:2], -1, dtype=np.int16)
    for k, color in enumerate(colors):
        index[np.all(field == color, axis=2)] = k
    ticks = np.where(data[49:585, 725].max(axis=1) == 0)[0] + 49
    if len(ticks) != 8:
        raise ValueError("Unexpected Fig. 6 colour scale.")
    ds = xr.Dataset(
        data_vars={
            "band": (
                ("y", "x"),
                index,
                {
                    "units": "1",
                    "description": "Colour index from 0 to 63. A value of -1 masks the axes, white curves and text.",
                },
            ),
            "tick_y": (
                "pairing",
                ticks,
                {
                    "units": "pixel",
                    "description": "Row in the full raster of the published colour bar.",
                },
            ),
        },
        coords={
            "x": ("x", np.arange(599), {"units": "pixel"}),
            "y": ("y", np.arange(535), {"units": "pixel"}),
            "pairing": ("pairing", np.arange(8, 0, -1) / 20, {"units": "1"}),
        },
        attrs={
            "source": "arXiv:1005.5284v2, Fig. 6, Pairing_all.pdf",
            "description": "Grid corners (0,0) and (598,534) give (u/t, mu/t) = (-10,5) and (-1,0). The full raster starts 114 pixels to the left and 49 pixels above the frame.",
        },
    )
    write_arrays(folder / "published_1005_5284_fig6_palette.nc", ds)


def profiles(page):
    data = raster(page)
    column = data[:, 725].max(axis=1)
    ticks = np.where(column[49:585] == 0)[0] + 49
    axis = calibrate(ticks, np.arange(8, 0, -1) / 20)
    # A palette band can represent a range of pairing amplitudes. Take
    # every data colour in the small patch around the grid point and
    # allow one pixel on each edge of its interval for tick rounding.
    bar = data[49:585, 746]
    intervals = {}
    for k, rgb in enumerate(palette_colours(data)):
        y = 49 + np.flatnonzero((bar == rgb).all(axis=1))
        # Outside the printed scale the same end colours are shown.
        # The physical range is [0,1/2] by the covariance bound.
        intervals[rgb] = (
            0.0 if y[-1] == 584 else max(0.0, axis(y[-1] + 1)),
            0.5 if y[0] == 49 else axis(y[0] - 1),
            k,
        )
    for j in range(10):
        for i in range(11):
            x = np.clip(round(114 + (712 - 114) * j / 9), 115, 711)
            y = np.clip(round(583 - (583 - 49) * i / 10), 50, 582)
            # Retain exactly the pixels inside the stored panel.
            patch = data[
                max(49, y - 2) : min(584, y + 3), max(114, x - 2) : min(713, x + 3)
            ]
            levels = [
                intervals[tuple(c)]
                for c in patch.reshape(-1, 3)
                if tuple(c) in intervals
            ]
            lo, _, first = np.min(levels, axis=0)
            _, hi, last = np.max(levels, axis=0)
            yield dict(
                u=-10 + j,
                mu=i / 2,
                lower=lo,
                upper=hi,
                pixels=len(levels),
                colour_min=int(first),
                colour_max=int(last),
            )


def uniform_contours(page):
    """Thin white lines in the 598 by 534 pixel extent of Fig. 6.

    Number the 8-connected white components in scan order, including
    the printed numerals. The contour labels identify the adjoining
    segments. The intervals in the last two columns mask out the text.
    """
    from scipy.ndimage import label

    data = raster(page)
    white = data[49:584, 114:713].min(axis=2) > 247
    labels, count = label(white, np.ones((3, 3)))
    if count != 25:
        raise ValueError("Unexpected white paths in Fig. 6")
    paths = {
        50: [(2, 55, 195), (8, 225, 375), (14, 405, 563), (17, 593, 598)],
        100: [(1, 0, 13), (4, 55, 182), (10, 225, 352), (16, 395, 523), (23, 566, 598)],
        150: [(5, 0, 18), (7, 60, 184), (13, 224, 345), (20, 386, 502), (25, 544, 548)],
    }
    # Allow one pixel of coordinate rounding and half a pixel for
    # the stroke. Pixel positions along a line are highly correlated.
    for N, segments in paths.items():
        for segment, lo, hi in segments:
            y, x = np.nonzero(labels == segment)
            for i, j in zip(x, y, strict=True):
                if lo <= i <= hi:
                    yield dict(
                        N=N,
                        segment=segment,
                        x=i,
                        y=j,
                        u=-10 + 9 * i / 598,
                        mu=5 - 5 * j / 534,
                        du=1.5 * 9 / 598,
                        dmu=1.5 * 5 / 534,
                    )


def surface(page, size):
    contents = page.page_obj.attrs["Contents"].resolve().get_data()
    if not contents.startswith(b"q 0.1 0 0 0.1 0 0 cm"):
        raise ValueError("Unknown PDF coordinate transform")
    coords = re.findall(
        rb"([\d.]+) ([\d.]+) m\s+([\d.]+) ([\d.]+) l\s+([\d.]+) ([\d.]+) l\s+h\s+W n",
        contents,
    )
    if len(coords) != size or len(page.images) != size:
        raise ValueError("Incomplete surface")
    points, ids = np.unique(
        np.array(coords, float).reshape((-1, 2)), axis=0, return_inverse=True
    )
    points *= 0.1
    points[:, 1] = page.height - points[:, 1]
    return points, ids.reshape(-1, 3)


def projection(ticks):
    """Recover a height and propagate coordinate errors through the affine fit.

    Each coordinate is rounded on a 1/12 point grid. Use 0.045 points
    for half a grid interval and the decimal rounding of PDF coordinates.
    If B is the pseudoinverse of the design matrix and z solves
    y = (1,i,j,z) B y_ticks, perturbing both y and y_ticks gives the
    bound below by moving the term proportional to the unknown error
    in z to the left-hand side.
    """
    design, xy = map(np.array, zip(*ticks))
    B = np.linalg.pinv(design)
    A = B @ xy
    if np.max(abs(design @ A - xy)) > 0.05:
        raise ValueError("Inconsistent axis calibration")

    def read(q, i, j):
        r = np.array([1.0, i, j, 0.0])
        r[-1] = (q[1] - (r @ A)[1]) / A[-1, 1]
        if abs(q[0] - (r @ A)[0]) > 0.12:
            raise ValueError("Vertex at an unexpected abscissa")
        error = (
            0.045
            * (1 + np.sum(abs(r @ B)))
            / (abs(A[-1, 1]) - 0.045 * np.sum(abs(B[-1])))
        )
        return dict(published=round(r[-1], 8), dy=round(error, 8))

    return read


def antiferro(page):
    pts, cells = surface(page, 1782)
    # Every beta edge moves by less than 2 points horizontally.
    # An edge between different sites moves by at least 17 points.
    i, j = cells.ravel(), np.roll(cells, 1, axis=1).ravel()
    mask = abs(pts[i, 0] - pts[j, 0]) < 4
    graph = csr_matrix((np.ones(mask.sum()), (i[mask], j[mask])), shape=(len(pts),) * 2)
    count, labels = connected_components(graph, directed=False)
    strips = sorted((pts[labels == k] for k in range(count)), key=lambda row: row[0, 0])
    if np.shape(strips) != (10, 100, 2):
        raise ValueError("Expected ten 100-point temperature strips")
    lines = [q["pts"] for q in page.lines]
    ticks = []
    for d in range(0, 11, 2):
        ticks += [
            ([1, d, 0, 0], lines[d][0]),
            ([1, d, 1, 0], lines[d][1]),
            ([1, d, 1, 1], lines[d + 1][1]),
        ]
    for k in range(6):
        a, b = lines[18 + 2 * k : 20 + 2 * k]
        ticks += [
            ([1, 0, 0, k / 5], a[0]),
            ([1, 0, 1, k / 5], a[1]),
            ([1, 10, 1, k / 5], b[1]),
        ]
    read = projection(ticks)
    for d, row in enumerate(strips, 1):
        for k, q in enumerate(row, 1):
            yield dict(d=d, beta=k / 100, **read(q, d, k / 100))


def density(page):
    points, _ = surface(page, 648)
    h, v = np.indices((10, 10)) + 1
    for k, trap in enumerate((0.01, 0.05, 0.1, 0.25)):
        lines = [q["pts"] for q in page.lines[30 * k : 30 * (k + 1)]]
        ticks = [
            ([1, 0, 0, 0], lines[0][0]),
            ([1, 5, 0, 0], lines[2][0]),
            ([1, 0, 5, 0], lines[8][0]),
        ]
        for m, (i, j) in enumerate(((0, 10), (5, 10), (10, 10), (10, 0), (10, 5))):
            for z, pt in enumerate(lines[2 * m + 1]):
                ticks.append(([1, i, j, z], pt))
        for m, (i, j) in enumerate(((0, 10), (10, 10), (10, 0))):
            ticks.append(([1, i, j, 0.5], lines[14 + (m == 2)][int(m > 0)]))
        read = projection(ticks)
        X = np.array([a[:3] for a, _ in ticks])
        coeff = np.linalg.pinv(X) @ np.array([b[0] for _, b in ticks])
        projected = coeff[0] + coeff[1] * h + coeff[2] * v
        if min(np.diff(np.sort(projected.ravel()))) < 0.24:
            raise ValueError("Ambiguous projected grid")
        rows = {}
        for x, y in points:
            if k != int(x > 190) + 2 * int(y > 147):
                continue
            index = np.argmin(abs(projected - x))
            i, j = h.flat[index], v.flat[index]
            rows[i, j] = dict(V_t=trap, h=i, v=j, **read((x, y), i, j))
        if len(rows) != 100:
            raise ValueError("Missing or repeated lattice sites")
        for key in sorted(rows):
            yield rows[key]


def frames(page):
    boxes = [r for r in page.rects if r["width"] > 100][2::2]
    if len(boxes) != 4:
        raise ValueError("Expected four panels")
    for vt, box in zip(TRAPS, boxes, strict=True):
        yield vt, box


def palette(page):
    (bar,) = page.images
    colors = (
        np.frombuffer(bar["stream"].get_data(), dtype=np.uint8).reshape((64, 3))[::-1]
        / 255.0
    )

    def color(q):
        rgb = np.array(q["non_stroking_color"])
        distance = np.max(abs(colors - rgb), axis=1)
        if distance.min() > 1 / 255 + 0.0002:
            raise ValueError("Colour absent from the printed scale")
        return int(np.argmin(distance))

    return color


def inside(q, f):
    return (
        q["x0"] >= f["x0"] - 0.2
        and q["x1"] <= f["x1"] + 0.2
        and q["top"] >= f["top"] - 0.2
        and q["bottom"] <= f["bottom"] + 0.2
    )


def centre_map(page):
    read = palette(page)
    for vt, panel in frames(page):
        cells = {}
        for q in page.curves:
            if not inside(q, panel):
                continue
            x, y = (q["x0"] + q["x1"]) / 2, (q["top"] + q["bottom"]) / 2
            j = int((x - panel["x0"]) * 20 / panel["width"])
            i = int((panel["bottom"] - y) * 20 / panel["height"])
            cells.setdefault((i, j), []).append(read(q))
        if len(cells) != 400:
            raise ValueError("Incomplete panel in Fig. 15")
        for (i, j), shades in sorted(cells.items()):
            if len(shades) != 2 or shades[0] != shades[1]:
                raise ValueError("Expected two identically coloured triangles")
            yield dict(
                V_t=vt,
                u_left=j - 10,
                mu_low=i / 2 - 5,
                bin=shades[0],
                lower=shades[0] / 32,
                upper=(shades[0] + 1) / 32,
            )


def trap_boundaries(page):
    """Interior contour vertices on the normalized 11 by 11 grid in Fig. 17.

    A level k/100 has index floor(64*k/100) in the colour bar. A hole
    is painted in the colour below the boundary. Keep the orientation
    and check the initial sequence before any component splits.
    """
    read = palette(page)
    for vt, frame in frames(page):
        unit = np.array([frame["width"], frame["height"]]) / 10
        curves = [q for q in page.curves if inside(q, frame)]
        if [read(q) for q in curves[:49]] != [64 * k // 100 for k in range(49)]:
            raise ValueError(f"Unexpected first 48 contours at V_t={vt}.")
        for j, q in enumerate(curves[1:], 1):
            xy = (np.array(q["pts"]) - [frame["x0"], frame["bottom"]]) / [
                unit[0],
                -unit[1],
            ]
            x, y = xy.T
            hole = (x @ np.roll(y, -1) - y @ np.roll(x, -1)) > 0
            if j <= 48 and hole:
                raise ValueError("A hole interrupts the initial contour sequence.")
            for a, b in np.unique(xy, axis=0):
                # Closing segments of filled polygons can lie on the axes.
                if min(a, b) <= 0.02 or max(a, b) >= 9.98:
                    continue
                dx, dy = 0.13 / unit
                if abs(a - round(a)) > dx and abs(b - round(b)) > dy:
                    raise ValueError(f"Off-grid vertex on path {j} at V_t={vt}.")
                yield dict(
                    V_t=vt,
                    path=j,
                    colour=read(q),
                    hole=int(hole),
                    x=a,
                    y=b,
                    dx=dx,
                    dy=dy,
                )


def contour_heights(points):
    """Infer Fig. 17 heights from the palette and adjacent crossings.

    Each component has constant height. Two successive crossings of
    the same mesh edge must differ by one level under linear interpolation.
    Retain this constraint only for separated coordinate intervals.
    """
    choices, edges = {}, {}
    for p in points:
        key = p["V_t"], p["path"]
        if key not in choices:
            choices[key] = {
                j
                for j in range(1, 101)
                if min(63, 64 * (j - p["hole"]) // 100) == p["colour"]
            }
        p["choices"] = len(choices[key])
        x, y = p["x"], p["y"]
        on_x = abs(x - round(x)) <= p["dx"]
        on_y = abs(y - round(y)) <= p["dy"]
        if on_x == on_y:
            continue
        if on_x:
            a = round(x) + 11 * int(y)
            edge, t, err = (p["V_t"], a, a + 11), y - int(y), p["dy"]
        else:
            a = int(x) + 11 * round(y)
            edge, t, err = (p["V_t"], a, a + 1), x - int(x), p["dx"]
        edges.setdefault(edge, []).append((t, err, key))
    neighbours = []
    for cuts in edges.values():
        cuts.sort()
        for (s, ds, a), (t, dt, b) in pairwise(cuts):
            if s + ds < t - dt:
                neighbours.append((a, b))
    changed = True
    while changed:
        changed = False
        for a, b in neighbours:
            for v, w in ((a, b), (b, a)):
                remaining = {j for j in choices[v] if {j - 1, j + 1} & choices[w]}
                if remaining != choices[v]:
                    changed = True
                    choices[v] = remaining
    if not all(len(c) == 1 for c in choices.values()):
        raise ValueError("The colours and successive crossings do not fix every level.")
    levels = {key: next(iter(c)) for key, c in choices.items()}
    for p in points:
        j = levels[p["V_t"], p["path"]]
        if p["path"] <= 48 and p["path"] != j:
            raise ValueError("The first 48 levels are out of sequence.")
        p["level"] = j / 100
    # Check also the crossings omitted from the propagation step.
    for cuts in edges.values():
        diff = np.diff([levels[key] for t, err, key in cuts])
        if not (np.all(diff == 1) or np.all(diff == -1)):
            raise ValueError("Nonconsecutive crossings on a mesh edge.")
    return {
        edge: [(t, err, levels[k] / 100) for t, err, k in cuts]
        for edge, cuts in edges.items()
    }


def contour_mesh(colours, edges):
    """Project the common system of edge inequalities onto each ordinate.

    At a rising crossing of height h in [s,t], linear interpolation gives
    P(s) <= h <= P(t). Reverse the inequalities at a falling crossing.
    For one crossing with unknown direction use it only if a colour bound
    determines which end is higher. The projection uses no calculated states.
    """
    from scipy.optimize import linprog

    for vt in TRAPS:
        cells = sorted(
            (p for p in colours if p["V_t"] == vt), key=lambda p: (p["mu"], p["u"])
        )
        if len(cells) != 121:
            raise ValueError("Expected an 11 by 11 panel.")
        bounds = [(r["lower"], r["upper"]) for r in cells]
        row, col, value, rhs = [], [], [], []
        counts = np.zeros(121, dtype=int)
        for (panel, a, b), cuts in edges.items():
            if panel != vt:
                continue
            h = cuts[0][2]
            if len(cuts) > 1:
                sign = 1 if h < cuts[-1][2] else -1
            elif bounds[a][0] > h or bounds[b][1] < h:
                sign = -1
            elif bounds[a][1] < h or bounds[b][0] > h:
                sign = 1
            else:
                continue
            counts[[a, b]] += len(cuts)
            for t, err, height in cuts:
                for side in (-1, 1):
                    s = t + side * err
                    weight = -side * sign
                    row.extend([len(rhs)] * 2)
                    col.extend([a, b])
                    value.extend([weight * (1 - s), weight * s])
                    rhs.append(weight * height)
        A = csr_matrix((value, (row, col)), shape=(len(rhs), 121))
        rhs = np.asarray(rhs)

        def minimum(c):
            fit = linprog(
                c,
                A_ub=A,
                b_ub=rhs,
                bounds=bounds,
                method="highs",
                options=dict(
                    primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10
                ),
            )
            if not fit.success or np.max(A @ fit.x - rhs) > 1e-9:
                raise ArithmeticError(f"Contour constraints at V_t={vt}: {fit.message}")
            return fit.fun

        for i, c in enumerate(np.eye(121)):
            lo, hi = bounds[i]
            if counts[i]:
                # Allow 1e-8 for floating-point optimization and round outwards.
                lo = max(lo, np.floor((minimum(c) - 1e-8) * 1e9) / 1e9)
                hi = min(hi, np.ceil((-minimum(-c) + 1e-8) * 1e9) / 1e9)
            if lo > hi:
                raise ArithmeticError("Empty projected interval.")
            p = cells[i]
            yield dict(
                V_t=vt, u=p["u"], mu=p["mu"], crossings=counts[i], lower=lo, upper=hi
            )


def trap_map(page):
    read = palette(page)
    u, mu = np.meshgrid(np.arange(-10, 1), np.arange(11) / 2)
    for vt, f in frames(page):
        # Sample a 0.13 point neighbourhood for path and axis rounding.
        # At a boundary sample only the portion inside the panel. Keep
        # the nominal reading 0.1 points inside the frame separately.
        x0, y0 = f["x0"], f["bottom"]
        x1, y1 = f["x1"], f["top"]
        a = x0 + (u + 10) * (x1 - x0) / 10
        b = y0 + mu * (y1 - y0) / 5
        dx, dy = np.meshgrid(*([np.linspace(-0.13, 0.13, 5)] * 2))
        x = np.concatenate(
            [
                np.clip(a, x0 + 0.1, x1 - 0.1)[..., None],
                np.clip(a[..., None] + dx.ravel(), x0 + 0.01, x1 - 0.01),
            ],
            axis=-1,
        )
        y = np.concatenate(
            [
                np.clip(b, y1 + 0.1, y0 - 0.1)[..., None],
                np.clip(b[..., None] + dy.ravel(), y1 + 0.01, y0 - 0.01),
            ],
            axis=-1,
        )
        colors = np.full(x.shape, -1)
        curves = [q for q in page.curves if inside(q, f)]
        if [read(q) for q in curves[:12]] != [int(0.64 * k) for k in range(12)]:
            raise ValueError("Unexpected contour spacing in Fig. 17")
        for q in curves:
            mask = Polygon(np.array(q["pts"])).contains_points(
                np.column_stack([x.ravel(), y.ravel()])
            )
            colors[mask.reshape(colors.shape)] = read(q)
        if colors[..., 0].min() < 0:
            raise ValueError("Unpainted node")
        # A colour identifies the lower contour level up to 1/64.
        # The next contour is 0.01 higher (inferred from the palette sequence).
        for i, j in np.ndindex(u.shape):
            bins = colors[i, j]
            shade = int(bins[0])
            yield dict(
                V_t=vt,
                u=u[i, j],
                mu=mu[i, j],
                bin=shade,
                lower=int(bins[bins >= 0].min()) / 64,
                upper=min(1.0, (int(bins.max()) + 1) / 64 + 0.01),
            )


def particle_lines(page):
    # The white curves are separated by their printed labels. Entries
    # count consecutive segments at N=0,50,100,150 in each panel. Use
    # only vertices on grid edges, excluding cuts next to text labels.
    counts = ((10, 16, 17, 17), (12, 18, 16, 12), (13, 18, 12, 9), (15, 10, 4))
    for k, (vt, f) in enumerate(frames(page)):
        segments = [
            q["pts"] for q in page.lines if q["stroking_color"] == 1.0 and inside(q, f)
        ]
        if len(segments) != sum(counts[k]):
            raise ValueError("Changed particle contours")
        begin = 0
        for n, length in enumerate(counts[k]):
            pts = np.array(segments[begin : begin + length]).reshape(-1, 2)
            begin += length
            xy = (pts - [f["x0"], f["bottom"]]) / [f["width"] / 10, -f["height"] / 10]
            # Half the stroke, with tick and vertex rounding, in grid units.
            dx, dy = (0.25 + 0.13) * 10 / np.array([f["width"], f["height"]])
            mask = abs(xy - np.rint(xy)) < 0.012
            xy = np.where(mask, np.rint(xy), xy)[mask.any(axis=1)]
            for a, b in np.unique(xy.round(5), axis=0):
                yield dict(
                    V_t=vt, N=50 * n, u=round(a - 10, 5), mu=b / 2, du=dx, dmu=dy / 2
                )


def pair_contours(page):
    # No intensity scale is printed. Keep the nesting order and all
    # interior intersections with grid lines. Panel edges can be closing
    # segments of a clipped region, so omit them.
    for vt, f in frames(page):
        curves = [q for q in page.curves if q["fill"] and inside(q, f)]
        for k, q in enumerate(curves[1:], 1):
            # The panels use the same 64 colours. The red channel
            # increases linearly from 0 to 1 in steps of 1/63.
            red = float(q["non_stroking_color"][0])
            if abs(63 * red - round(63 * red)) > 0.1:
                raise ValueError(f"Unknown colour on contour {k} at V_t={vt}.")
            points = np.unique(np.array(q["pts"]), axis=0)
            a = (points - [f["x0"], f["bottom"]]) / [f["width"] / 9, -f["height"] / 9]
            a = a[(np.min(a, axis=1) > 0.02) & (np.max(a, axis=1) < 8.98)]
            # Keep raw coordinates. Test both mesh lines when both
            # lie inside the coordinate box.
            for x, y in a:
                yield dict(
                    V_t=vt,
                    level=k,
                    red=red,
                    colour=round(63 * red),
                    kx=x + 1,
                    ky=y + 1,
                    dx=0.38 * 9 / f["width"],
                    dy=0.38 * 9 / f["height"],
                )


def main(source: Path, folder: Path = OUT):
    for name, prefix, extract in (
        ("Pairing_all", "6", profiles),
        ("Pairing_all", "6_particles", uniform_contours),
        ("Antiferro", "13", antiferro),
        ("Density_trap_mu_u", "15", centre_map),
        ("Density_profile_10minusu15", "16", density),
        ("Pairing_trap", "17", trap_map),
        ("Pairing_trap", "17_boundaries", trap_boundaries),
        ("Pairing_trap", "17_particles", particle_lines),
        ("Symmetry_wave", "20", pair_contours),
    ):
        with pdfplumber.open(source / (name + ".pdf")) as doc:
            if prefix == "6":
                palette_indices(doc.pages[0], folder)
            rows = list(extract(doc.pages[0]))
            if prefix == "17_boundaries":
                edges = contour_heights(rows)
                cells = list(trap_map(doc.pages[0]))
                write_rows(
                    folder / "published_1005_5284_fig17_mesh.csv",
                    list(contour_mesh(cells, edges)),
                )
            write_rows(
                folder / f"published_1005_5284_fig{prefix}.csv",
                rows,
                lineterminator="\n",
            )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
