"""At g=4.3 follow both checkerboard origins into a uniform solution at T=.50."""

import csv
from pathlib import Path

import jax
import numpy as np
from cuts import solver
from jax.flatten_util import ravel_pytree
from numpy.testing import assert_allclose

from flowngs import holstein, two_sublattice


def trace():
    """Solve without a source: choose staggered density instead of filling."""
    model = holstein.nearest_neighbor((50, 50), 10.0, 4.3)
    T, mu = 0.5, -3.51

    def seed(r):
        y = two_sublattice.initial_state(model, mu, pairing=1.0, staggered=4 * r)
        return ravel_pytree((y, mu))[0]

    solve = solver((two_sublattice.initial_state(model, mu), mu))
    rows = []

    def record(x, q, coordinate, label):
        z, row = solve(x, model, T, q, coordinate=coordinate)
        rows.append({"branch": label, **row})
        return z, row

    roots = []
    for sign, label in [(1, "A"), (-1, "B")]:
        x = seed(0.12 * sign)
        arm = []
        for r in (
            0.12,
            0.10,
            0.08,
            0.06,
            0.04,
            0.036,
            0.02,
            0.01,
            0.005,
            0.0025,
            0.00125,
        ):
            x, row = record(x, r * sign, "rho_s", label)
            if sign == 1 and r == 0.12:
                # Continue from a verified mixed root, not the initial onsite fields.
                anchor = x
            if row["filling"] <= 0.5 or abs(row["Delta_0"]) < 0.1:
                raise RuntimeError("Lost electron-side paired solution")
            arm.append(
                [
                    r**2,
                    row["filling"],
                    row["mu"],
                    row["Delta_0"],
                    sign * row["Delta_pi"],
                ]
            )
        roots.append(np.array(arm))
    assert_allclose(roots[0], roots[1], rtol=0, atol=2e-9)
    arm = roots[0]

    def intercept(n):
        return np.polynomial.polynomial.polyfit(arm[-n:, 0], arm[-n:, 1:4], deg=2)[0]

    nu, u, d = intercept(4)
    assert_allclose(intercept(3), [nu, u, d], atol=2e-8, rtol=0)
    x = seed(0.0)
    endpoints = {}
    for density in (0.59, 0.60, nu):
        _, row = record(x, density, "filling", "uniform")
        if abs(row["rho_s"]) > 1e-6:
            raise RuntimeError("Lost uniform branch")
        endpoints[density] = row["mu"]
    assert_allclose([row["mu"], row["Delta_0"]], [u, d], rtol=0, atol=2e-8)
    _, left = record(anchor, 0.59, "filling", "mixed")
    if left["rho_s"] < 0.1:
        raise RuntimeError("Lost mixed branch")
    print(f"Merger estimate: ν={nu:.8f} μ={u:.8f} Δ0={d:.8f}")
    print("μ(.60)−μ(.59), uniform only:", endpoints[0.6] - endpoints[0.59])
    print("μ(.60)−μ(.59), from mixed:", endpoints[0.6] - left["mu"])
    return rows


if __name__ == "__main__":
    with jax.enable_x64():
        rows = trace()
    with Path(__file__).with_suffix(".csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
