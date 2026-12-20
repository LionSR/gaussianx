r"""Read Figs. 1(a), inset and 3(c,d) of arXiv:1912.11907v1.

Supply the directory containing the source figures fig0.pdf and fig2.pdf.
The original path for the staggered gap includes flat segments. Mark the
grid points inside those segments separately from the vertices.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pdfplumber
from gaussianx.experiment.digitize import calibrate, misfit


def axis(page, first, component, labels):
    pos = [q["pts"][0][component] for q in page.lines[first : first + len(labels)]]
    scale = calibrate(pos, labels)
    return scale, (misfit(scale, pos, labels) + 0.005) * abs(scale.coef[1])


def digitize(folder):
    with pdfplumber.open(folder / "fig0.pdf") as pdf:
        page = pdf.pages[0]
        mu, dm = axis(page, 336, 0, np.arange(5) / 2 - 6)
        nu, dn = axis(page, 348, 1, np.arange(3) / 2)
        pieces = [page.curves[i]["pts"] for i in range(5521, 5525)]
        x, y = np.array(pieces[0] + pieces[1][1:] + pieces[2] + pieces[3][1:]).T
        grid = np.arange(101) / 100
        np.testing.assert_allclose(nu(y), grid, atol=dn, rtol=0.0)
        rows = pd.DataFrame(
            dict(nu=grid, mu_inset=mu(x), dmu_inset=dm, nu_inset=nu(y), dnu_inset=dn)
        )
        # The disconnected horizontal stroke spans another interval at exactly half filling.
        points = np.asarray(page.lines[354]["pts"])
        np.testing.assert_allclose(nu(points[:, 1]), 0.5, atol=dn, rtol=0.0)
        rows["bar_left"] = np.where(grid == 0.5, mu(points[0, 0]), np.nan)
        rows["bar_right"] = np.where(grid == 0.5, mu(points[1, 0]), np.nan)
    with pdfplumber.open(folder / "fig2.pdf") as pdf:
        page = pdf.pages[0]
        for name, path, i, j, labels in [
            ("Delta_0", 432, 50, 64, np.arange(4) - 1),
            ("Delta_pi", 433, 50, 64, np.arange(4) - 1),
            ("f_s", 492, 76, 89, (np.arange(4) - 3) / 5),
            ("mu", 493, 76, 94, 0.8 * np.arange(4) - 6.4),
        ]:
            nu, dn = axis(page, i, 0, np.arange(6) / 5)
            val, dv = axis(page, j, 1, labels)
            x, y = np.array(page.curves[path]["pts"]).T
            indices = np.rint(nu(x) * 100).astype(int)
            np.testing.assert_allclose(nu(x), grid[indices], atol=dn, rtol=0.0)
            if indices[0] != 0 or indices[-1] != 100 or np.any(np.diff(indices) <= 0):
                raise ValueError(f"Unexpected sequence in path {path}.")
            if name == "Delta_pi":
                rows["pi_vertex"] = np.isin(np.arange(101), indices)
            elif len(x) != 101:
                raise ValueError("Incomplete filling grid.")
            rows[name] = np.interp(grid, grid[indices], val(y))
            rows["d" + name] = dv
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    digitize(parser.parse_args().folder).to_csv(
        Path(__file__).with_name("published_filling.csv"), index=False
    )
