"""Which quantity is the pair map of 1912.11907 Fig. 1(b)? Candidates on re-solved states.

sites.csv keeps the onsite gap and the dressed pair amplitude but not the
anomalous density of the Gaussian factor, so the states are converged again.
"""

from itertools import product
from pathlib import Path

import jax
import pandas as pd
import tyro

from vargaussx.models.holstein import sublattice as sub

from .snapshots import Kind, T, converge, measure

HERE = Path(__file__).parent
CASE = ["size", "filling", "seed", "rng"]
# Stored name in sites.csv of each map, where there is one.
MAPS = {
    "density": "density",
    "onsite_gap": "gap",
    "anomalous_density": None,
    "pair_amplitude": "pair",
}
SHOWN = 20  # The lattice of the published panels.


def candidates(size, filling, kind, stored, *, rng_seed=0):
    """Range of each candidate map on one converged state.

    `stored` is the largest deviation from the six digits kept in sites.csv.
    """
    model, state, mu, _, residual, _ = converge(size, filling, kind, rng_seed=rng_seed)
    obs = jax.device_get(measure(state, model, T, mu))
    label = dict(zip(CASE, (size, filling, kind, rng_seed), strict=True))
    kept = stored.merge(pd.DataFrame([label]))
    maps = {
        "density": obs["density"],
        "onsite_gap": abs(obs["Delta_site"]),
        "anomalous_density": abs(obs["anomalous"]),
        "pair_amplitude": abs(obs["pair"]),
    }
    rows = [
        {
            "candidate": name,
            "min": values.min(),
            "max": values.max(),
            "stored": abs(values - kept[MAPS[name]].abs()).max()
            if MAPS[name]
            else None,
        }
        for name, values in maps.items()
    ]
    # One number for the lattice, not a map.
    gap = float(sub.correction(state, model, T, mu)[2])
    rows.append({"candidate": "quasiparticle_gap", "min": gap, "max": gap})
    common = label | {"mu": mu, "free_energy": float(obs["free_energy"])}
    return pd.DataFrame(rows).assign(residual=residual, **common)


def estimates(table, stored, bars):
    """Largest F_ii of the stored domain states on the published lattice.

    An estimate: F_ii = gap / |V_ii|, with every |V_ii| replaced by the median
    over the re-solved domain states of the ratio of the largest gap to the
    largest F_ii. `above_top` is the share of sites above the published pair bar.
    """
    exact = table.query("seed != 'uniform'").pivot(
        index=CASE, columns="candidate", values="max"
    )
    ratio = (exact["onsite_gap"] / exact["anomalous_density"]).median()
    top = bars.set_index("quantity").loc["pair", "high"]
    domains = stored.query("size == @SHOWN and seed != 'uniform'")
    return (
        domains.assign(F=domains["gap"].abs() / ratio)
        .groupby(CASE)["F"]
        .agg(anomalous_density_max="max", above_top=lambda f: (f >= top).mean())
        .reset_index()
        .merge(exact["anomalous_density"].rename("exact").reset_index(), how="left")
        .assign(ratio=ratio)
    )


def main(
    sizes: tuple[int, ...] = (8, 12),
    fillings: tuple[float, ...] = (0.56, 0.60),
    kinds: tuple[Kind, ...] = ("uniform", "stripe", "diamond"),
):
    """Replace these sizes and fillings in gaps.csv; seeds must be in sites.csv.

    Args:
        sizes: Lattice lengths.
        fillings: Mean fillings per spin.
        kinds: Seeds to converge again.
    """
    path = HERE / "gaps.csv"
    stored = pd.read_csv(HERE / "sites.csv")
    drop = "size in @sizes and filling in @fillings"
    kept = pd.read_csv(path).query(f"not ({drop})") if path.exists() else None
    frames = []
    for size, filling, kind in product(sizes, fillings, kinds):
        frames.append(candidates(size, filling, kind, stored))
        print(frames[-1].to_string(index=False), flush=True)
    table = pd.concat(frames)
    table = table[[*CASE, "mu", "free_energy", "residual", *table.columns[:4]]]
    table = pd.concat([kept, table]).sort_values(CASE[:2], kind="stable")
    table.to_csv(path, index=False, lineterminator="\n")
    guess = estimates(table, stored, pd.read_csv(HERE / "fig1b_bars.csv"))
    guess.to_csv(HERE / "estimates.csv", index=False, lineterminator="\n")
    print(guess.to_string(index=False))


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
