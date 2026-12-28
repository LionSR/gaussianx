"""Compare Fig. 2 of `arXiv:1308.0316` with the state and the parent Hamiltonian that the paper defines.

    python benchmarks/gfpeps/check_wahl_fig2.py 1308.0316v3.pdf

The published correlations are those of `published.csv`. The inset is a bitmap in the PDF of version 3
(https://arxiv.org/pdf/1308.0316v3), which is read with the `digitize` extra. The upper edge of its mesh is compared
with the energies from the polynomials of versions 1 and 3. A small distance does not prove which formula was drawn.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from figures_gfpeps import parent_energies
from gaussianx.experiment.digitize import embedded_images
from reproduce_gfpeps import slope

HERE = Path(__file__).resolve().parent


def compare_correlations() -> None:
    """Published values and our trace norms times the 500² sites, at n steps along an axis and along the diagonal."""
    published = pd.read_csv(HERE / "published.csv", dtype={"curve": str})
    norms = 500**2 * pd.read_csv(HERE / "wahl_1308_analytical_decay.csv", index_col="d")
    table = {}
    for curve, column in (("axis", "corr_x"), ("diag", "corr_diag")):
        points = published[(published["figure"] == "1308 2") & (published["curve"] == curve)]
        table |= {f"published {curve}": points["y"].set_axis(range(1, 251)), f"ours {curve}": norms[column]}
    table = pd.DataFrame(table).dropna()
    print(table.loc[[2, 5, 10, 20, 50, 100, 200]].to_string(float_format="{:.4g}".format))
    steps = table.index.to_numpy()
    for name, values in table.items():
        print(f"slope of {name} from 5 to 60 steps: {slope(steps, values.to_numpy(), 5, 60):.3f}")
    # A block of the covariance in momentum space has a trace norm of at most 4. Another choice of two of them, for
    # example where the denominator vanishes, changes every value by at most 2 * (4 + 4).
    axis, diagonal = table.loc[10, ["ours axis", "ours diag"]]
    ratio = table.loc[10, "published axis"] / table.loc[10, "published diag"]
    bound = (axis + 16) / (diagonal - 16)
    print(f"axis / diagonal at 10 steps: published {ratio:.2f}, ours {axis / diagonal:.2f}, at most {bound:.2f}")


def upper_edge(columns: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Topmost row of the lines of a mesh in every column of the bitmap."""
    lines = zip([*x, *x.T], [*y, *y.T])
    return np.min([np.interp(columns, *line, left=np.inf, right=np.inf) for line in lines], axis=0)


def compare_insets(pdf: str) -> None:
    """Distance of the upper edge of the published mesh from those of both polynomials, in pixels of the bitmap."""
    (image,) = [image for image in embedded_images(pdf, page=3) if image.shape[:2] == (6694, 9847)]
    columns, top = np.arange(3100, 5240), 3400
    observed = top + (np.ptp(image[top:5310, columns, :3], axis=2) > 64).argmax(axis=0)  # colors, but no gray axes
    # Corners of the plane E = 0 at (k_x, k_y) = (-π, π), (-π, -π) and (π, -π), and the length of the energy axis.
    left, front, right = np.array([[3057.5, 4752.0], [4022.0, 5281.0], [5278.0, 4876.0]])
    pixels = (4752 - 3594) / 20
    u = np.linspace(0, 1, 51)
    x, y = (a + u * (b - a) + u[:, None] * (c - b) for a, b, c in zip(left, front, right))
    energies = parent_energies()
    energies["Version 3 with the reduced polynomial"] = np.sqrt(energies["Version 3"] / 2)
    for name, energy in energies.items():
        # The published mesh has 50 momenta on each axis and leaves out equivalent ones.
        error = np.abs(upper_edge(columns, x[:-1, 1:], (y - pixels * energy)[:-1, 1:]) - observed)
        print(f"{name}: median {np.median(error):.1f}, largest {error.max():.1f} pixels in {len(columns)} columns")


if __name__ == "__main__":
    compare_correlations()
    compare_insets(sys.argv[1])
