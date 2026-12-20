"""Read the equilibrium plots in the TeX source of arXiv:1005.5284v2.

All coordinates below are PDF points, with the origin at top left. Use the
labelled frame and the marked ticks for the affine maps. The vector file
rounds vertices to 1/12 point. For an isolated marker use 0.13 point for
the combined rounding of the markers and frame. On a continuous line
include half its stroke in each coordinate. Record only what is visible.
The published QMC symbols in Figs. 7 and 9 are comparisons.
"""

from pathlib import Path
import sys

import numpy as np
import pdfplumber

from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import calibrate

OUT = Path(__file__).parent
R, G, B, C, M, Y, K = (
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (0, 1, 1),
    (1, 0, 1),
    (1, 1, 0),
    0.0,
)
FILES = {
    2: "Plot_E_all_final",
    3: "Energy_mu",
    4: "Free_Energy_final1",
    5: "Pairing_finite_T_final",
    7: "Compare_GS_energy_QMC",
    8: "Momentum_Distribution_final",
    9: "Spin_Spin_C0_final",
    12: "Density_mu_final",
    14: "Mott_AF",
    18: "Pairing_trap_T0_final",
    19: "Pairing_trap_therm_5_10_final",
}


def centre(q):
    if q["object_type"] == "curve" and len(q["pts"]) == 4:
        return np.mean(q["pts"][:3], axis=0)
    return (q["x0"] + q["x1"]) / 2, (q["top"] + q["bottom"]) / 2


def symbols(page):
    return [q for q in page.curves + page.rects if q["width"] < 10 and q["height"] < 11]


def tick(x, step=1.0):
    index = round(x / step)
    if abs(x / step - index) > 0.025:
        raise ValueError(f"Marker off the grid at {x}")
    return round(step * index, 8)


def record(fig, quantity, x, value, dx, dy, *, u="", trap="", L=10):
    return dict(
        figure=fig,
        quantity=quantity,
        L=L,
        u=u,
        V_t=trap,
        x=round(float(x), 9),
        published=round(float(value), 10),
        dx=round(float(dx), 10),
        dy=round(float(dy), 10),
    )


FIG12_AXES = ((41.25, 388.417), (-2, 2), (47.667, 120.667, 193.583), (1.25, 1.0, 0.75))


def fig12_abscissae(page):
    """Keep the original horizontal coordinates before assigning a half-step."""
    abscissa = calibrate(*FIG12_AXES[:2])
    for q in symbols(page):
        x, _ = centre(q)
        raw = float(abscissa(x))
        yield dict(
            x=tick(raw, 0.5),
            x_pdf=float(x),
            reading=raw,
            dx=0.13 * abs(float(abscissa.deriv()(0))),
        )


def markers(page, fig):
    axes = {
        2: ((46.167, 393.417), (-10, 10), (10.917, 215.167), (-150, -300)),
        3: (
            (59.917, 405.417),
            (0, 5),
            (11.5, 69.583, 127.583, 185.667),
            (0, -400, -800, -1200),
        ),
        4: ((46.25, 393.417), (0.4, 1.6), (10.917, 215.167), (0, -400)),
        7: ((42.333, 444.167), (0, 10), (11.083, 247.333), (0.1, 0)),
        8: ((47.167, 394.417), (0, 30), (10.917, 215.167), (1, 0)),
        9: ((57.167, 404.417), (0, 10), (11.0, 215.167), (1, 0.5)),
        12: FIG12_AXES,
        18: ((38.167, 385.417), (-10, 10), (11.0, 215.167), (0.6, 0)),
    }
    px, vx, py, vy = axes[fig]
    abscissa, ordinate = calibrate(px, vx), calibrate(py, vy)
    dy = 0.13 * abs(ordinate.deriv()(0))
    items = symbols(page)
    if fig == 7:
        # The cyan stars have a horizontal diameter of seven points.
        items.extend(
            q
            for q in page.lines
            if q["stroking_color"] == C
            and q["height"] < 0.001
            and abs(q["width"] - 7) < 0.1
        )
    seen = set()
    for q in items:
        x, y = centre(q)
        colour = q["stroking_color"]
        triangle = len(q["pts"]) == 4 and q["object_type"] == "curve"
        square = q["object_type"] == "rect"
        if fig == 2:
            if x < 94 and y < 74:
                continue
            u = tick(abscissa(x))
            row = record(fig, "E", u, ordinate(y), 0, dy, u=int(u))
        elif fig == 3:
            if 326 < x < 401 and y > 164:
                continue
            u = -2 if colour == R else -6 if colour == M else -10
            row = record(fig, "E", tick(abscissa(x), 0.5), ordinate(y), 0, dy, u=u)
        elif fig == 4:
            u = -2 * (R, G, M, C, K).index(colour) - (1 if triangle else 2)
            row = record(fig, "F", tick(abscissa(x), 0.1), ordinate(y), 0, dy, u=u)
        elif fig == 7:
            if 364 < x < 440 and y < 84:
                continue
            u = tick(abscissa(x))
            row = record(
                fig,
                "relative_error",
                u,
                ordinate(y),
                0,
                dy,
                u=int(u),
                L={M: 8, B: 10, C: 12}[colour],
            )
        elif fig == 8:
            if 324 < x < 390 and 85 < y < 211:
                continue
            u = 1 + (Y, G, B, R, C).index(colour) + (0 if square else 5)
            row = record(fig, "n_k", tick(abscissa(x)), ordinate(y), 0, dy, u=u)
        elif fig == 9:
            if 62 < x < 137 and y < 53:
                continue
            u = tick(abscissa(x))
            row = record(
                fig,
                "C0" if square else "C0_QMC",
                u,
                ordinate(y),
                0,
                dy,
                u=int(u),
                L=10,  # Varney et al., Phys. Rev. B 80, 075116, p. 4, Fig. 4.
            )
        elif fig == 12:
            row = record(fig, "n", tick(abscissa(x), 0.5), ordinate(y), 0, dy, u=6)
        else:
            if 298 < x < 381 and 78 < y < 149:
                continue
            u = tick(abscissa(x))
            row = record(
                fig,
                "P",
                u,
                ordinate(y),
                0,
                dy,
                u=int(u),
                trap={R: 0.0, G: 0.05, B: 0.1, C: 0.25}[colour],
            )
        # The vector source overlays two identical sets of markers in Fig. 4.
        key = tuple(row.values())
        if key not in seen:
            seen.add(key)
            yield row


def path_points(items, col, box):
    x0, x1, y0, y1 = box
    lines = [
        q
        for q in items
        if q["stroking_color"] == col
        and x0 - 0.1 <= q["x0"]
        and x1 + 0.1 >= q["x1"]
        and y0 - 0.1 <= q["top"]
        and y1 + 0.1 >= q["bottom"]
    ]
    pts = sorted({xy for q in lines for xy in q["pts"]})
    x, y = np.array(pts).T
    return x, y, max(q["linewidth"] for q in lines)


def sampled(items, col, box, extent, xs):
    x0, x1, y0, y1 = box
    a, b, c, d = extent
    x, y, width = path_points(items, col, box)
    pos, inv = np.unique(x, return_inverse=True)
    mid = np.bincount(inv, weights=y) / np.bincount(inv)
    half = 0.13 + width / 2
    for v in xs:
        xx = x0 + (x1 - x0) * (v - a) / (b - a)
        if not x[0] - 0.12 <= xx <= x[-1] + 0.12:
            raise ValueError(f"{col} path missing near x={xx} in {box}")
        yy = np.interp(xx, pos, mid)
        yield (
            v,
            c + (yy - y0) * (d - c) / (y1 - y0),
            half * abs((b - a) / (x1 - x0)),
            half * abs((d - c) / (y1 - y0)),
        )


def fig5_vertices(page):
    """Retain the vertices in the source drawing, including the flat part.

    The labelled frame is 347.167 by 204.167 points. A vertex identifies
    an abscissa on the stated 0.01 mesh. Only the coordinate precision
    matters here, as distinct from the area painted by the stroke.
    """
    for g, col in enumerate((R, G, B, C, M, K), 5):
        (line,) = [
            q for q in page.curves if q["width"] > 200 and q["stroking_color"] == col
        ]
        for x, y in sorted(line["pts"]):
            bx = (x - 34.25) * 1.2 / 347.167
            dx = 0.13 * 1.2 / 347.167
            if abs(bx - round(bx, 2)) > dx:
                raise ValueError("A Fig. 5 vertex is off the inverse-temperature mesh.")
            yield dict(
                u=-g,
                beta=round(bx, 2),
                x=bx,
                dx=dx,
                published=(215.167 - y) * 0.5 / 204.167,
                dy=0.13 * 0.5 / 204.167,
            )


def mott_panels(page):
    """The colour and panel identify the observable and the interaction."""
    items = page.curves + [
        q for q in page.lines if not (290 < q["x0"] < 291 and q["width"] > 25)
    ]
    for i, u in enumerate((25, 50, 75, 100)):
        x = (59.167, 209.167) if i % 2 == 0 else (209.5, 359.417)
        y = (11.333, 99.583) if i < 2 else (100.0, 188.25)
        for col, name in ((M, "A"), (C, "O_M")):
            yield u, name, items, col, (*x, *y)


def fig14_vertices(page):
    """Recover the surviving knots of the 0.001 mesh in Mott_AF.pdf.

    A plotted segment may replace several collinear edges. Do not count
    intervening mesh points as independent readings of the ordinate.
    """
    for u, name, items, col, box in mott_panels(page):
        x0, x1, y0, y1 = box
        x, y, _ = path_points(items, col, box)
        bx = (x - x0) * 0.4 / (x1 - x0)
        dx = 0.13 * 0.4 / (x1 - x0)
        steps = np.rint(1000 * bx).astype(int)
        if (
            np.any(abs(bx - steps / 1000) > dx)
            or np.any(np.diff(steps) <= 0)
            or steps[0] != 1
            or steps[-1] != 400
        ):
            raise ValueError(f"Unexpected Fig. 14 mesh for {name} at u={u}.")
        for i, j in enumerate(steps):
            yield dict(
                u=u,
                quantity=name,
                beta=j / 1000,
                x=bx[i],
                dx=dx,
                published=(y1 - y[i]) * 0.5 / (y1 - y0),
                dy=0.13 * 0.5 / (y1 - y0),
            )


def curves(page, fig):
    if fig == 5:
        for i, col in enumerate((R, G, B, C, M, K)):
            u = -5 - i
            # Open circles identify the first resolved paired point.
            (marker,) = [q for q in symbols(page) if q["stroking_color"] == col]
            x, y = centre(marker)
            box = (34.25, 381.417, 11.0, 215.167)
            yield record(
                fig,
                "beta_circle",
                (x - 34.25) * 1.2 / 347.167,
                (215.167 - y) * 0.5 / 204.167,
                0.13 * 1.2 / 347.167,
                0.13 * 0.5 / 204.167,
                u=u,
            )
            large = [q for q in page.curves if q["width"] > 200]
            for x, y, dx, dy in sampled(
                large, col, box, (0.0, 1.2, 0.5, 0.0), np.arange(21, 121) / 100
            ):
                yield record(fig, "P", x, y, dx, dy, u=u)
    elif fig == 14:
        for u, name, items, col, box in mott_panels(page):
            for v, z, dx, dy in sampled(
                items, col, box, (0.0, 0.4, 0.5, 0.0), np.arange(1, 101) / 250
            ):
                yield record(fig, name, v, z, dx, dy, u=u)
    elif fig == 19:
        items = page.curves + [q for q in page.lines if q["width"] < 10]
        for u, y0, y1 in ((-10, 10.5, 125.167), (-5, 125.417, 240.0)):
            for col, v in ((R, 0.0), (G, 0.05), (B, 0.1), (C, 0.25)):
                for x, y, dx, dy in sampled(
                    items,
                    col,
                    (30.417, 225.167, y0, y1),
                    (0.0, 2.0, 0.6, 0.0),
                    np.arange(1, 101) / 50,
                ):
                    yield record(fig, "P", x, y, dx, dy, u=u, trap=v)


def main(source: Path, folder: Path = OUT):
    table = []
    for fig, name in FILES.items():
        with pdfplumber.open(source / (name + ".pdf")) as doc:
            extract = curves if fig in (5, 14, 19) else markers
            rows = list(extract(doc.pages[0], fig))
            print(fig, len(rows))
            table.extend(rows)
            if fig == 12:
                write_rows(
                    folder / "published_1005_5284_fig12_abscissae.csv",
                    list(fig12_abscissae(doc.pages[0])),
                    lineterminator="\n",
                )
            if fig in (5, 14):
                vertices = fig5_vertices if fig == 5 else fig14_vertices
                write_rows(
                    folder / f"published_1005_5284_fig{fig}_vertices.csv",
                    list(vertices(doc.pages[0])),
                    lineterminator="\n",
                )
    write_rows(
        folder / "published_1005_5284_equilibrium.csv", table, lineterminator="\n"
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
