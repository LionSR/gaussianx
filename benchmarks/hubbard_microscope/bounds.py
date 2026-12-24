"""Check necessary conditions for spin correlations in Gaussian mixtures against three experiments."""

import argparse
from itertools import product
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from gaussianx.lattice import square_disk_cover
from gaussianx.observable.microscope import gaussian_spin_form_lower_bound

HERE = Path(__file__).resolve().parent
KERNEL = {1: 24, 2: 16, 4: 6, 5: 4, 8: 1}


def square_weights():
    """Autocorrelation of a 3 by 3 mask on the 145 sites in Chalopin et al."""
    grid = np.mgrid[-7:8, -7:8].reshape(2, -1).T
    sites = grid[(grid**2).sum(axis=1) < 49]
    # Include every translate that meets the region, even at the boundary.
    distance = abs(grid[:, None] - sites[None, :])
    w = np.maximum(2 - distance, 0).prod(axis=-1)
    n = len(sites)
    d2 = ((sites[:, None] - sites[None, :])**2).sum(axis=-1)
    expected = 36 * np.eye(n, dtype=int)
    weights = {}
    for d, coefficient in KERNEL.items():
        expected[d2 == d] = coefficient
        weights[d] = coefficient * np.count_nonzero(d2 == d) / (36 * n)
    np.testing.assert_array_equal(w.T @ w, expected)
    with jax.enable_x64():
        bound = float(gaussian_spin_form_lower_bound(w)) / (36 * n)
    np.testing.assert_equal(bound, -1 / 3)
    return pd.Series(weights), bound


def square_profiles():
    data = pd.read_csv(HERE / "square/measurements.csv")
    weights, bound = square_weights()
    wide = data[data.d2.isin(weights.index)].pivot(
        index=["T", "delta"], columns="d2", values=["row", "value", "err_ssFlip"]
    )
    if wide.isna().any().any() or len(wide) != 119:
        raise ValueError("Expected five signed correlations per temperature and density")
    result = pd.DataFrame({
        "first_row": wide["row"][1].astype(int),
        "B": wide["value"] @ weights,
        "width": wide["err_ssFlip"] @ weights,
    })
    result["upper"] = result.B + result.width
    result["below_bound"] = result.upper < bound
    for factor in (0, 1, 2):
        count = (result.B + factor * result.width < bound).sum()
        print(f"Bloch, widths × {factor}: {count}/{len(result)} below −1/3")
    return result.reset_index()


def denominators(sites, axial, diagonal):
    """Reciprocal weights of directed bonds in C10 + C11/2. Zero means absent."""
    delta = sites[:, None] - sites[None, :]
    d2 = (delta**2).sum(axis=-1)
    den = np.zeros_like(d2)
    for k, by_direction, split in [(1, axial, delta[..., 0] == 0),
                                   (2, diagonal, delta[..., 0] == delta[..., 1])]:
        shell = d2 == k
        groups = [shell & split, shell & ~split] if by_direction else [shell]
        for group in groups:
            den[group] = k * len(groups) * group.sum()
    return den


def certify(den, a):
    """Certify nA + (a/1000)I positive and 3nA_ij <= 2a/1000, in integers."""
    n = len(den)
    scale = 2**22
    # The proposal can vary with the platform. Only the integer test is decisive.
    edges = den > 0
    if n > 145 or (3_000 * n > 2 * a * den[edges]).any():
        raise ValueError("Check window size or maximal bond weight")
    matrix = n * edges / np.maximum(1, den) + a / 1000 * np.eye(n)
    trial = np.linalg.cholesky(matrix - 0.0002 * np.eye(n))
    if not np.isfinite(trial).all() or np.max(np.abs(trial)) > 1:
        raise ArithmeticError("Invalid trial factor")
    # Even 2 * 145**2 * scale**2 fits in a signed 64-bit integer.
    factor = np.rint(scale * trial).astype(np.int64)
    lower = np.zeros_like(den, dtype=np.int64)
    lower[edges] = (scale**2 * n) // den[edges]
    np.fill_diagonal(lower, (scale**2 * a) // 1000)
    residual = lower - factor @ factor.T
    diagonal = np.diag(residual).copy()
    np.fill_diagonal(residual, 0)
    # Each nonzero off-diagonal entry was rounded down by less than one unit.
    if (diagonal <= np.abs(residual).sum(axis=1) + edges.sum(axis=1)).any():
        raise ArithmeticError("The exact residual is not strictly diagonally dominant")


def certify_disks(radius, a):
    """Certify Q >= -a/3000 for every disk and both ways to weight the directions of a shell."""
    windows = list(square_disk_cover(radius))
    for sites in windows:
        for axial, diagonal in product((False, True), repeat=2):
            certify(denominators(sites, axial, diagonal), a)
    print(f"r = {radius}, {len(windows)} windows, Q ≥ −{a}/3000")
    return -a / 3000


def cooling_bounds():
    data = pd.read_csv(HERE / "cooling/source.csv")
    rows = data[data.series == "radial"].set_index("d2").loc[[1, 2]]
    q = rows.value @ np.array([-1, 0.5])  # Undo the staggered sign.
    upper = q + rows.loc[1, "err_lo"] + rows.loc[2, "err_hi"] / 2
    print(f"Greiner, Q = {q:.9f}, upper endpoint {upper:.9f}")
    # Fig. 3 uses radius 5 in the preprint and Methods. Also check the
    # smaller window stated in the journal caption.
    for radius, a in [(5, 571), (3, 613)]:
        if upper >= certify_disks(radius, a):
            raise ValueError("The measurement box intersects the allowed half-space")


def kinetic_bounds():
    """Settings of the t-t' experiment whose upper corner stays below the bound for its disk of radius 6.5."""
    data = pd.read_csv(HERE / "kinetic_magnetism/measured.csv")
    axial, diagonal = (data[data.panel == p].sort_values("doping").reset_index() for p in ("2A", "2B"))
    q = axial.value + diagonal.value / 2
    upper = q + axial.value_err + diagonal.value_err / 2
    below = upper < certify_disks(6.5, 561)
    print(f"Bloch with diagonal hopping: {below.sum()}/{len(q)} settings below the bound")
    print(pd.DataFrame({"doping": axial.doping, "Q": q, "upper": upper})[below].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the saved profile table")
    args = parser.parse_args()
    profiles = square_profiles()
    output = HERE / "square/bounds.csv"
    if args.check:
        pd.testing.assert_frame_equal(pd.read_csv(output), profiles, rtol=0, atol=1e-14)
    else:
        profiles.to_csv(output, index=False, float_format="%.15g")
    cooling_bounds()
    kinetic_bounds()
