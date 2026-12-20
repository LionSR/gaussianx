"""Extract Figs. 2–3 marker centres from arXiv:2006.03032v3 (Poppler)."""

from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from gaussianx.experiment import write_rows


def markers(pdf, page):
    with tempfile.TemporaryDirectory() as tmp:
        svg = Path(tmp) / "page.svg"
        subprocess.run(
            ["pdftocairo", "-f", str(page), "-l", str(page), "-svg", pdf, svg],
            check=True,
        )
        paths = [p for p in ET.parse(svg).iter() if "stroke" in p.attrib]
    grid = next(p for p in paths if p.get("stroke-opacity") == "0.14902")

    def transform(p):
        return np.fromstring(p.get("transform")[7:-1], sep=",")

    sx, _, _, sy, x0, y0 = transform(grid)
    groups = {}
    for p in paths:
        groups.setdefault(p.get("stroke"), []).append(transform(p)[-2:])
    # Draw order is different on the two pages. Each series ends with its legend symbol.
    a, b, c = [np.array(v[:-1]) for v in groups.values() if len(v) == 51]
    np.testing.assert_allclose(a[:, 0], b[:, 0], atol=0.001)
    np.testing.assert_allclose(a[:, 0], c[:, 0], atol=0.001)
    center = 388 if page == 6 else 369
    energy = ((a[:, 0] - x0) / sx - center) * 60 / 620
    y = (np.array([c, b, a])[:, :, 1] - y0) / sy
    values = 10 ** ((15 - y) * 4 / 382) if page == 6 else (221 - y) * 0.016 / 382
    return np.column_stack((energy, values.T))


if __name__ == "__main__":
    data = np.column_stack([markers(sys.argv[1], page) for page in (6, 7)])
    write_rows(
        Path(__file__).with_name("paper.csv"),
        data.tolist(),
        ["E2", "D", "D_r1", "D_r04", "E3", "shift1", "shift1_r1", "shift01"],
        lineterminator="\n",
    )
