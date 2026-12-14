"""One-cell SC cuts and the half-filled CDW common tangent, 1912.11907 Figs 1,3."""

import argparse
import csv
from functools import cache, lru_cache
from pathlib import Path

import jax
from scipy.optimize import brentq

from flowngs.models import holstein
from flowngs.models.holstein import cdw, filling


@lru_cache(maxsize=3)
def model(g):
    return holstein.nearest_neighbor((50, 50), omega_b=10.0, g=g)


@cache
def sc(g, T, nu):
    m = model(g)
    state, mu, steps, residual = filling.solve(m, T, nu, tol=1.0e-9)
    mu, data = jax.device_get((mu, filling.observables(state, m, T)))
    obs = {key: float(v) for key, v in data.items()}
    if abs(obs["filling"] - nu) > 1e-8:
        raise RuntimeError("Density constraint not satisfied")
    return {
        "g": g,
        "T": T,
        "nu": nu,
        "mu": float(mu),
        **obs,
        "iterations": steps,
        "residual": residual,
    }


def cut(g, T, nu, delta=0.001):
    a, b = sc(g, T, round(nu - delta, 7)), sc(g, T, round(nu + delta, 7))
    kappa = (b["mu"] - a["mu"]) / (2 * delta)
    mu_fd = (b["free_energy"] - a["free_energy"]) / (4 * delta)
    return {**sc(g, T, nu), "kappa": kappa, "mu_fd": mu_fd}


def coexistence(g=5.0, T=0.2):
    m = model(g)
    state, _, _ = cdw.solve(m, T)
    f_cdw = float(cdw.observables(state, m, T)["free_energy"])

    def mismatch(nu):
        data = sc(g, T, nu)
        return data["free_energy"] - f_cdw - (2 * nu - 1) * data["mu"]

    nu = brentq(mismatch, 0.501, 0.85, xtol=1e-9)
    mu = sc(g, T, nu)["mu"]
    print(
        f"CDW f={f_cdw:.10f}, SC endpoint ν={nu:.9f}, μ={mu:.9f}, mismatch={mismatch(nu):.2e}"
    )
    for value in (0.56, 0.60):
        fraction = (value - 0.5) / (nu - 0.5)
        print(
            f"ν={value}: SC fraction={fraction:.6f}, f_mix={f_cdw + mu * (2 * value - 1):.10f}, f_SC={sc(g, T, value)['free_energy']:.10f}"
        )
    return nu, mu, f_cdw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Run all three temperature cuts and the density scan",
    )
    args = parser.parse_args()
    coexistence()
    points = [(g, 0.2, 0.6) for g in (4.3, 4.7, 5.0)]
    if args.grid:
        points.extend((5.0, 0.2, i / 100) for i in range(30, 71, 2) if i != 60)
        points.extend(
            (g, i / 10, 0.6) for g in (4.3, 4.7, 5.0) for i in range(1, 13) if i != 2
        )
    path = Path(__file__).with_name("grid.csv" if args.grid else "cuts.csv")
    with path.open("w", newline="") as fp:
        columns = [
            "g",
            "T",
            "nu",
            "mu",
            "energy",
            "entropy",
            "free_energy",
            "pair",
            "doublon",
            "displacement",
            "filling",
            "f_s",
            "Delta_dressed",
            "Delta_0",
            "iterations",
            "residual",
            "kappa",
            "mu_fd",
        ]
        writer = csv.DictWriter(fp, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for point in points:
            row = cut(*point)
            writer.writerow(row)
            fp.flush()
            print(point, "μ=", row["mu"], "μ − μ_fd=", row["mu"] - row["mu_fd"])


if __name__ == "__main__":
    with jax.enable_x64():
        main()
