"""Fig. 1(a): where a CDW–uniform common tangent ends at ν = 0.60."""

import csv
from functools import cache
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import brentq

from benchmarks.coexistence.cuts import NU
from benchmarks.temperature.cuts import solve
from flowngs import dynamics
from flowngs.models import holstein
from flowngs.models.holstein import two_sublattice as two
from flowngs.observable import coexistence

HERE = Path(__file__).parent


def blue(fixed, value):
    """Interpolate a single digitized stroke; no continuation beyond its ends."""
    with (HERE / "fig1_blue.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for branch in ("blue_upper", "blue_lower") if fixed == "T" else ("blue_upper",):
        xy = [(float(r["g_t"]), float(r["T_t"])) for r in rows if r["branch"] == branch]
        if fixed == "T":
            xy = [(t, g) for g, t in xy]
        x, y = zip(*sorted(xy), strict=True)
        if x[0] <= value <= x[-1]:
            return float(np.interp(value, x, y))
    return None


@jax.jit
def charge_seed(model, T, mu):
    # Only a warm start: the checked Krylov solve below determines the root.
    start = two.initial_state(model, mu, pairing=0.0, staggered=1.0)
    return dynamics.fixed_point(two.correction, start, 0.6, 1e-10, 100, model, T, mu)[0]


def trial(g, T, branch, offset):
    model = holstein.nearest_neighbor((50, 50), 10.0, g)
    mu0 = -2 * g**2 / model.omega_b + offset
    uniform = two.initial_state(model, mu0, pairing=1.0 if branch == "SC" else 0.0)
    b, u = solve((uniform, mu0), model, T, NU)
    mu = u["mu"]
    a, c = solve((charge_seed(model, T, mu), mu), model, T, mu, coordinate="mu")
    if not (
        c["filling"] < u["filling"]
        and c["rho_s"] > 0.01
        and max(
            abs(c["Delta_0"]), abs(c["Delta_pi"]), abs(u["rho_s"]), abs(u["Delta_pi"])
        )
        < 1e-8
        and (u["Delta_0"] > 0.01 if branch == "SC" else abs(u["Delta_0"]) < 1e-8)
    ):
        raise RuntimeError(f"Lost CDW/{branch} branches at {g=} {T=}: {c}, {u}")
    return model, (a, b), (c, u)


def gap(mu, points):
    c, u = [
        coexistence.grand_potential(mu, p["filling"], p["free_energy"]) for p in points
    ]
    return u - c


def boundary(fixed, value, lo, hi, branch):
    def coordinates(x):
        return (x, value) if fixed == "T" else (value, x)

    @cache
    def evaluate(x):
        return trial(*coordinates(x), branch, 0.20 if fixed == "T" else 0.15)

    def mismatch(x):
        _, _, points = evaluate(x)
        return gap(points[1]["mu"], points)

    sign = 1 if fixed == "T" else -1
    if not sign * mismatch(lo) < 0 < sign * mismatch(hi):
        raise RuntimeError(f"Unexpected crossing direction at {fixed}={value}")
    root = brentq(mismatch, lo, hi, xtol=1e-10 if fixed == "T" else 2e-11)
    g, T = coordinates(root)
    model, states, center = evaluate(root)
    c, u = center
    mu = u["mu"]
    error = abs(gap(mu, center))
    if not error < 1e-10:
        raise RuntimeError(f"Unresolved crossing: {g=} {T=} {error=}")

    # Release both fillings and follow each stationary branch on both sides.
    h = 2e-4 if fixed == "T" else 2e-5
    probes = []
    for du in (-h, h):
        pair = [solve(s, model, T, mu + du, coordinate="mu")[1] for s in states]
        for p, q in zip(center, pair, strict=True):
            if (
                not max(
                    abs(p[k] - q[k])
                    for k in ("filling", "rho_s", "Delta_0", "Delta_pi")
                )
                < 0.01
            ):
                raise RuntimeError(f"Discontinuous branch at {g=} {T=} {du=}")
        if not du * gap(mu + du, pair) < 0:
            raise RuntimeError(f"No exchange of grand potentials at {g=} {T=}")
        probes.append(pair)
    chi = [
        (b["filling"] - a["filling"]) / (2 * h) for a, b in zip(*probes, strict=True)
    ]
    if not min(chi) > 0:
        raise RuntimeError(f"Nonpositive density response: {g=} {T=} {chi=}")
    ref = blue(fixed, value)
    return {
        "fixed": fixed,
        "g": g,
        "T": T,
        "uniform": branch,
        "blue": ref,
        "root_minus_blue": None if ref is None else root - ref,
        "mu": mu,
        "nu_CDW": c["filling"],
        "nu_uniform": u["filling"],
        "rho_CDW": c["rho_s"],
        "Delta_0_uniform": u["Delta_0"],
        "chi_CDW": chi[0],
        "chi_uniform": chi[1],
        "abs_dOmega": error,
        "max_residual": max(p["residual"] for pair in [center, *probes] for p in pair),
    }


def main():
    rows = [
        boundary("T", 0.2, 3.7, 4.1, "SC"),
        boundary("T", 0.5, 4.05, 4.2, "SC"),
        boundary("g", 4.3, 0.63, 0.64, "SC"),
        boundary("g", 4.7, 0.86, 0.863, "normal"),
        boundary("g", 5.0, 1.034, 1.035, "normal"),
    ]
    with (HERE / "boundaries.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with jax.enable_x64():
        main()
