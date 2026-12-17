"""Where is the SSH band minimum? Continuous momentum, ring momenta and independent starts."""

from pathlib import Path

import jax
import numpy as np
import pandas as pd
import tyro

from benchmarks.polaron import ground
from benchmarks.polaron.published.grid import LATTICE, random_seed, sweep
from vargaussx import operator, solvers
from vargaussx.models import polaron as llp

HERE = Path(__file__).parent
slope = jax.jit(jax.grad(llp.stationary_energy, argnums=1))


def minimum(n, g, bracket, seed):
    """Zero of dE/dk along the reoptimized branch (Hellmann–Feynman slope)."""
    z = seed

    def derivative(k):
        nonlocal z
        H = operator.Polaron(float(k), g, True)
        z, *_ = ground.solve(H, {"continued": z})
        return float(slope(z, float(k), g, True))

    # Each slope is a checked minimization continued from the last: on the host.
    k, _, _ = solvers.zero(solvers.host(derivative), *bracket, xtol=1e-10)
    H = operator.Polaron(float(k), g, True)
    _, values, _ = ground.solve(H, {"continued": z})
    return k, values


def main(
    n: int = 50,
    g: float = 1.0,
    starts: int = 6,
    extra: tuple[float, ...] = (),
    write: bool = False,
):
    """Scan 0.60 ≤ k ≤ 1.05 and the neighbouring ring momenta.

    Args:
        n: Ring size.
        g: SSH coupling.
        starts: Independent random starts at each probed momentum.
        extra: Further momenta for random starts only (no continued reference).
        write: Regenerate `minimum.csv` (only meaningful for n=50, g=1).
    """
    fine = np.round(np.arange(0.60, 1.0501, 0.01), 2)
    momenta = sorted({*fine, *LATTICE[4:10]})
    sectors = [operator.Polaron(float(k), g, True) for k in momenta]
    table, best = sweep(n, sectors, keep=sectors)
    band = table.loc[table.groupby("k").E.idxmin()].reset_index(drop=True)
    lowest = band.loc[band.E.idxmin()]
    lo, hi = band.k[band.E.idxmin() - 1], band.k[band.E.idxmin() + 1]
    k_min, values = minimum(n, g, (lo, hi), best[sectors[momenta.index(lowest.k)]])
    print(f"continuous minimum k*={k_min:.8f} E={values[0]:.12f} Z={values[1]:.10f}")

    rng = np.random.default_rng(1707)
    probes = []
    for k in (LATTICE[6], k_min, LATTICE[7], *extra):
        H = operator.Polaron(float(k), g, True)
        seeds = {f"random{i}": random_seed(n, rng) for i in range(starts)}
        _, row, _ = ground.solve(H, seeds)
        reference = values[0] if k == k_min else np.nan
        if k != k_min and abs(band.k - k).min() < 1e-9:
            reference = band.E[np.argmin(abs(band.k - k))]
        probes.append((k, row[0], row[-1], row[0] - reference))
        print(
            f"k={k:.6f}: {starts} random starts, lowest E={row[0]:.12f}, "
            f"spread={row[-1]:.3g}, lowest − continued={row[0] - reference:.3g}"
        )
    ring = band[np.isin(band.k, LATTICE)]
    print(ring[["k", "E", "Z", "hessian_min", "seed_spread"]].to_string(index=False))
    j = ring.E.idxmin()
    print(
        f"lowest ring momentum k={band.k[j]:.6f} (j={round(band.k[j] * 25 / np.pi)}), "
        f"E(0.88) − E(k*) = {float(band.E[band.k == 0.88].iloc[0]) - values[0]:.3g}"
    )
    if write:
        band = band.drop(columns=["direction", "winner"])
        band["on_ring"] = np.isin(band.k, LATTICE)
        continuous = pd.DataFrame(
            [["SSH", g, k_min, n, *map(float, values), False]], columns=band.columns
        )
        pd.concat([band, continuous]).sort_values("k").to_csv(
            HERE / "minimum.csv",
            index=False,
            lineterminator="\n",
            float_format="%.12g",
        )
    return k_min, band, probes


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
