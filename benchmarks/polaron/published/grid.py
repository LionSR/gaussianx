"""Stationary LLP sectors on the momenta and couplings plotted in 1707.05902v1 Figs. 1–4."""

from pathlib import Path

import jax
import numpy as np
import pandas as pd
import tyro

from benchmarks.polaron import ground
from gaussianx import operator
from gaussianx.models import polaron as llp

SITES = 50  # the published ring; its momenta 2πj/50 are also used at other sizes
LATTICE = 2 * np.pi * np.arange(SITES // 2 + 1) / SITES
COUPLINGS = (0.5, 1.0, 1.5, 2.0)
# Panels with a spatial profile: published labels and the neighbouring ring momenta.
PROFILES = {
    False: {1.0: (0.0, LATTICE[12], np.pi / 2, LATTICE[13])},
    True: {0.5: (0.0,), 1.0: (LATTICE[6], LATTICE[7], 0.88)},
}


def random_seed(n, rng):
    """Displaced and squeezed chart point far from the vacuum."""
    z = np.asarray(llp.stationary_seed(n)).copy()
    z[:n] = rng.normal(scale=0.5, size=n)
    z[n:] = rng.normal(scale=0.15, size=z.size - n)
    return z


def sweep(n, sectors, *, newton=True, keep=(), starts=0):
    """Continue along a list of sectors in both directions.

    Forward starts: vacuum, the Holstein atomic displacement, the previous
    winner and `starts` random points. Backward starts: the next winner only.
    Every start must pass `ground.solve`; one row per sector and direction,
    and the chart coordinates of the lower direction for the sectors in `keep`.
    """
    rows, best = [], {}
    rng = np.random.default_rng(1707)
    for direction in ("forward", "backward"):
        previous = None
        for H in sectors if direction == "forward" else sectors[::-1]:
            seeds = {}
            if direction == "forward":
                seeds["vacuum"] = llp.stationary_seed(n)
                if not H.ssh:
                    seeds["atomic"] = llp.stationary_seed(n, atomic_g=H.g)
                seeds |= {f"random{i}": random_seed(n, rng) for i in range(starts)}
            if previous is not None:
                seeds["continued"] = previous
            if not seeds:
                seeds["vacuum"] = llp.stationary_seed(n)
            previous, values, energies = ground.solve(H, seeds, newton=newton)
            winner = min(energies, key=lambda start: start[1])[0]
            rows.append(
                ["SSH" if H.ssh else "Holstein", H.g, H.k, n, direction, winner]
                + [float(v) for v in values]
            )
            if H in keep and (H not in best or values[0] < best[H][0]):
                best[H] = values[0], previous
    columns = ["model", "g", "k", "N", "direction", "winner"]
    table = pd.DataFrame(rows, columns=[*columns, *ground.COLUMNS, "seed_spread"])
    return table, {H: params for H, (_, params) in best.items()}


def main(
    output: Path,
    n: int = SITES,
    newton: bool = True,
    starts: int = 3,
    pilot: bool = False,
):
    """Write bands, the Holstein coupling scan and the cloud profiles.

    Args:
        output: Directory for `bands_N<n>.csv`, `coupling_N<n>.csv`, `profiles_N<n>.csv`.
        n: Ring size. The electron momenta stay those of the 50-site ring.
        newton: Polish with dense Newton steps (unaffordable well beyond n=50).
        starts: Random starts per sector in the forward pass.
        pilot: Only g=1, every fourth momentum and eight couplings.
    """
    output.mkdir(parents=True, exist_ok=True)
    bands, profiles = [], []
    for ssh in (False, True):
        for g in (1.0,) if pilot else COUPLINGS:
            wanted = PROFILES[ssh].get(g, ())
            momenta = sorted({*(LATTICE[::4] if pilot else LATTICE), *wanted})
            sectors = [operator.Polaron(float(k), g, ssh) for k in momenta]
            keep = [operator.Polaron(float(k), g, ssh) for k in wanted]
            table, best = sweep(n, sectors, newton=newton, keep=keep, starts=starts)
            bands.append(table)
            for H, params in best.items():
                d, G = jax.device_get(ground.profile(params, ssh))
                for i in range(-(n // 2), n - n // 2):
                    j = i % n
                    profiles.append(
                        [table.model[0], g, H.k, n, i, d[j], d[n + j], G[j, j]]
                    )
    step = 4 if pilot else 1
    scan = [operator.Polaron(0.0, j / 16) for j in range(step, 33, step)]
    coupling, _ = sweep(n, scan, newton=newton, starts=starts)

    def save(name, table):
        table.to_csv(
            output / f"{name}_N{n}.csv",
            index=False,
            lineterminator="\n",
            float_format="%.12g",
        )

    save("bands", pd.concat(bands))
    save("coupling", coupling)
    columns = ["model", "g", "k", "N", "i", "x", "p", "var_x"]
    save("profiles", pd.DataFrame(profiles, columns=columns))


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
