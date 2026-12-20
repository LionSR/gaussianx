"""Read the Hubbard cuts in Phys. Rev. B 88, 195126, p. 4 (2013).

The journal and preprint have different axes and figure numbers.
Use the centre of each marker and the vertices of the lines in Fig. 4c.
Calibration from the adjacent ticks contributes to the 0.06 pt bound,
about three coordinate increments in the original PDF. On polylines
include half the line width. The surfaces have a separate table of visible outlines.
"""

from pathlib import Path
import sys

import pdfplumber

from gaussianx.experiment import write_rows

if __package__:
    from .journal_surfaces import outlines
else:
    from journal_surfaces import outlines


def journal(page):
    # panel, horizontal endpoints, value at the lower end of the y
    # axis, y coordinate of that end and height of a unit interval.
    for panel, x0, x1, base, lower, scale in (
        ("2a", 58.099, 124.493, 0, 101.847, 25.531),
        ("2b", 129.844, 197.391, 0, 101.702, 25.991),
        ("4a", 319.781, 381.658, 0, 126.044, 23.809),
        ("3a", 337.446, 431.876, .115, 659.599, 73.352 / .01),
        ("3c", 338.077, 432.511, .075, 571.248, 75.321 / .05),
        ("3b", 459.434, 551.433, -.02, 659.866, 73.434 / .06),
        ("3d", 459.864, 551.863, -.02, 570.439, 77.269 / .05),
    ):
        for q in [*page.curves, *page.rects]:
            x = (q["x0"] + q["x1"]) / 2
            y = (q["y0"] + q["y1"]) / 2
            if not (x0 - .1 < x < x1 + .1 and lower - .1 < y < lower + 80):
                continue
            if panel.startswith("3"):
                if not (1.9 < q["width"] < 2.9 and 1.9 < q["height"] < 2.9):
                    continue
                symbol = "Ss" if q["object_type"] == "rect" else ("Delta" if panel in ("3a", "3c") else "Sz")
                i = 1 + 14 * (x - x0) / (x1 - x0)
            else:
                if not (1.3 < q["width"] < 1.7 and 1.3 < q["height"] < 1.7):
                    continue
                symbol = "E"
                i = 31 * (x - x0) / (x1 - x0)
            assert abs(i - round(i)) < .015
            yield row(panel, symbol, round(i), base + (y - lower) / scale, .06 / scale)

    for q in page.curves:
        if q["x0"] > 484 and q["y1"] < 181 and len(q["pts"]) == 31:
            mu = -3 if q["dash"][0] else 0
            for i, (x, y) in enumerate(q["pts"], 1):
                assert abs(31 * (x - 485.072) / 70.018 - i) < .02
                yield row("4c", f"mu={mu}", i, (page.height - y - 173.844) / 32.271,
                          (.06 + .5 * q["linewidth"]) / 32.271)


def row(panel, quantity, i, y, dy):
    return dict(panel=panel, quantity=quantity, i=i, value=f"{y:.9f}", bound=f"{dy:.9f}")


if __name__ == "__main__":
    with pdfplumber.open(sys.argv[1]) as doc:
        data = sorted(journal(doc.pages[3]), key=lambda r: (r["panel"], r["quantity"], r["i"]))
    assert len(data) == 5 * 31 + 6 * 15
    assert len({(r["panel"], r["quantity"], r["i"]) for r in data}) == len(data)
    write_rows(Path(__file__).with_name("published_prb_88_195126.csv"), data, list(data[0]), lineterminator="\n")
    write_rows(Path(__file__).with_name("published_prb_88_195126_outlines.csv"), outlines(sys.argv[1]), lineterminator="\n")
