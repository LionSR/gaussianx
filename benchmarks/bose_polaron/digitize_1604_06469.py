"""Read the published curves of arXiv:1604.06469v1 from the vector figures in its TeX source.

    curl -L https://arxiv.org/e-print/1604.06469v1 | tar -xz -C <source>
    python benchmarks/bose_polaron/digitize_1604_06469.py <source>

Writes `published_1604_06469.npz` beside this script: the spectra of Fig. 2, the phonon
numbers of Fig. 3 and the lines of Fig. 1, in the units of the axes. Each axis is calibrated
on two of its labelled major ticks, read from the same PDF. Needs `pdftocairo` (Poppler).
"""

import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

NUMBER = r"-?\d*\.?\d+(?:e-?\d+)?"
XLINK = "{http://www.w3.org/1999/xlink}href"
DARK, GOLD, RED, GREEN, GREY = "rgb(1.91", "rgb(83.85", "rgb(90.99", "rgb(21.10", "rgb(61.42"


def matrix(transform: str | None) -> np.ndarray:
    if not transform:
        return np.eye(3)
    a, b, c, d, e, f = map(float, re.findall(NUMBER, transform))
    return np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]])


def vertices(d: str) -> np.ndarray:
    """End points of the move, line and Bézier segments of an absolute SVG path."""
    points, command = [], ""
    tokens = re.findall(r"[MLCZ]|" + NUMBER, d)
    i = 0
    while i < len(tokens):
        if tokens[i] in "MLCZ":
            command, i = tokens[i], i + 1
            continue
        skip = 4 if command == "C" else 0
        points.append((float(tokens[i + skip]), float(tokens[i + skip + 1])))
        i += skip + 2
    return np.array(points)


def strokes(pdf: Path) -> list[tuple[str, np.ndarray]]:
    """Stroke colour and page coordinates of every drawn path, following `<use>` references."""
    with tempfile.TemporaryDirectory() as tmp:
        svg = Path(tmp) / "figure.svg"
        subprocess.run(["pdftocairo", "-svg", str(pdf), str(svg)], check=True)
        root = ET.parse(svg).getroot()
    by_id = {node.get("id"): node for node in root.iter() if node.get("id")}
    found = []

    def walk(node, frame):
        tag = node.tag.rpartition("}")[2]
        if tag in {"defs", "clipPath", "mask", "symbol"}:
            return
        frame = frame @ matrix(node.get("transform"))
        if tag == "use":
            target = node.get(XLINK, "")[1:]
            if target in by_id and not target.startswith("glyph"):
                shift = np.eye(3)
                shift[:2, 2] = float(node.get("x", 0)), float(node.get("y", 0))
                walk(by_id[target], frame @ shift)
            return
        if tag == "path" and node.get("stroke", "none") != "none":
            xy = vertices(node.get("d"))
            found.append((node.get("stroke"), (np.c_[xy, np.ones(len(xy))] @ frame.T)[:, :2]))
        for child in node:
            walk(child, frame)

    walk(root, np.eye(3))
    return found


def curves(paths, colour: str, min_points: int = 30) -> list[np.ndarray]:
    """Curves of one colour from top to bottom of the page; repeated strokes are kept once."""
    chosen = {}
    for stroke, xy in paths:
        if stroke.startswith(colour) and len(xy) >= min_points:
            chosen.setdefault(xy.tobytes(), xy)
    return sorted(chosen.values(), key=lambda xy: (xy[:, 1].max(), xy[:, 0].min()))


def axis(page_a: float, value_a: float, page_b: float, value_b: float):
    return lambda page: value_a + (page - page_a) * (value_b - value_a) / (page_b - page_a)


def main(source: Path) -> None:
    out = {}
    # Fig. 2: ticks at omega = -30 and 20; A = 0 and the top label of each panel.
    paths = strokes(source / "Figure2VersionA.pdf")
    omega = axis(53.94, -30.0, 372.56, 20.0)
    heights = [axis(102.65, 0.0, 7.82, 0.8), axis(197.45, 0.0, 102.63, 0.10),
               axis(292.12, 0.0, 197.30, 0.20), axis(386.94, 0.0, 292.11, 0.8)]  # fmt: skip
    for panel, height, xy in zip("abcd", heights, curves(paths, DARK, 100), strict=True):
        out[f"fig2{panel}"] = np.c_[omega(xy[:, 0]), height(xy[:, 1])]
    # Fig. 3: ticks at t = 0 and 5; N_ph = 0 and the top label of each panel.
    paths = strokes(source / "Figure4VersionA.pdf")
    time = axis(43.09, 0.0, 378.12, 5.0)
    numbers = [axis(97.29, 0.0, 7.54, 1.5), axis(193.14, 0.0, 116.56, 4.0), axis(288.86, 0.0, 209.09, 2.5)]
    for name, colour in (("coherent", GOLD), ("single", RED)):
        for panel, number, xy in zip("abc", numbers, curves(paths, colour, 100), strict=True):
            out[f"fig3{panel}_{name}"] = np.c_[time(xy[:, 0]), number(xy[:, 1])]
    # Fig. 1: ticks at 1/a = -4 and 6 and at omega = 20 and -20.
    paths = strokes(source / "Figure1VersionA.pdf")
    inv_a, energy = axis(41.98, -4.0, 368.07, 6.0), axis(7.03, 20.0, 208.32, -20.0)
    lines = {"polaron": curves(paths, GREEN), "dimer": curves(paths, GREY), "bound": curves(paths, "rgb(94.35")}
    for name, group in lines.items():
        for index, xy in enumerate(sorted(group, key=lambda xy: -xy[:, 0].max())):
            out[f"fig1_{name}{index}"] = np.c_[inv_a(xy[:, 0]), energy(xy[:, 1])]
    np.savez_compressed(Path(__file__).with_name("published_1604_06469.npz"), **out)
    for key, value in out.items():
        print(f"{key:18s} {len(value):5d} points  x {value[:, 0].min():8.3f} … {value[:, 0].max():8.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
