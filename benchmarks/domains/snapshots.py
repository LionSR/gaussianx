"""1912.11907 Fig. 1(b): unrestricted real-space states at fixed mean filling."""

import time
from itertools import product
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro

from gaussianx.models import holstein
from gaussianx.models.holstein import sublattice as sub

HERE = Path(__file__).parent
G, OMEGA, T = 5.0, 10.0, 0.2  # The point P of Fig. 1(a).
MU = -4.70102  # Near the bulk common tangent; only a seed.
# Bulk CDW and SC fillings on that tangent, ../coexistence/README.md.
NU_CDW, NU_SC = 0.500004712, 0.686336015
measure = jax.jit(sub.observables)
type Kind = Literal["uniform", "stripe", "diamond", "random"]


def seed(model, kind: Kind, filling, rng):
    """Onsite pairing and staggered-potential seeds; no field is kept.

    'uniform' is a homogeneous superconductor. 'stripe' and 'diamond' put a
    superconducting slab or a diamond with diagonal walls, of the lever-rule
    area, into a checkerboard. 'random' has independent site values.
    """
    length = model.hopping.shape[0]
    x, y = np.indices(model.hopping.shape).reshape(2, -1)
    fraction = (filling - NU_CDW) / (NU_SC - NU_CDW)
    match kind:
        case "uniform":
            pairing = np.ones(x.size)
        case "stripe":
            pairing = (x < round(length * fraction)).astype(float)
        case "diamond":
            distance = abs(x - length // 2) + abs(y - length // 2)
            pairing = (distance < np.quantile(distance, fraction)).astype(float)
        case "random":
            pairing = rng.uniform(0, 1, x.size)
    staggered = rng.uniform(-1, 1, x.size) if kind == "random" else 1 - pairing
    return sub.initial_state(
        model, MU, pairing=jnp.asarray(pairing), staggered=jnp.asarray(staggered)
    )


def converge(size, filling, kind, *, rng_seed=0):
    """Converge one seed; return model, state, μ, steps, residual and seconds."""
    model = holstein.nearest_neighbor((size, size), OMEGA, G)
    start = seed(model, kind, filling, np.random.default_rng(rng_seed))
    clock = time.perf_counter()
    found = sub.solve_at_filling(
        model, T, filling, start=(start, MU), max_steps=40_000
    ).checked()
    seconds = time.perf_counter() - clock
    state, mu = found.value
    return model, state, float(mu), found.steps, found.residual, seconds


def solve(size, filling, kind, *, rng_seed=0):
    """Converge one seed; return summary row and site-resolved fields."""
    model, state, mu, steps, residual, seconds = converge(
        size, filling, kind, rng_seed=rng_seed
    )
    obs = jax.device_get(measure(state, model, T, mu))
    row = {
        "size": size,
        "filling": filling,
        "seed": kind,
        "rng": rng_seed,
        "mu": mu,
        **{k: float(obs[k]) for k in ("free_energy", "energy", "entropy")},
        "density_min": float(obs["density"].min()),
        "density_max": float(obs["density"].max()),
        "gap_min": float(abs(obs["Delta_site"]).min()),
        "gap_max": float(abs(obs["Delta_site"]).max()),
        "steps": steps,
        "residual": residual,
        "seconds_per_step": seconds / steps,
    }
    return row, {
        "density": obs["density"],
        "gap": obs["Delta_site"],
        "pair": obs["pair"],
        "displacement": obs["displacement"],
    }


def main(
    sizes: tuple[int, ...] = (8, 12, 16, 20, 24, 32),
    fillings: tuple[float, ...] = (0.56, 0.60),
    kinds: tuple[Kind, ...] = ("uniform", "stripe", "diamond", "random"),
    random: int = 3,
    output: Path = HERE,
):
    """Converge every kind of seed for every size and filling.

    Each case is appended to states.csv and sites.csv as it converges; one
    that does not is reported and skipped.

    Args:
        sizes: Lattice lengths.
        fillings: Mean fillings per spin.
        kinds: Seeds to try.
        random: Random seeds per case.
        output: Directory for the two tables.
    """
    seeds = [(k, i) for k in kinds for i in range(random if k == "random" else 1)]
    tables = output / "states.csv", output / "sites.csv"
    for path in tables:
        path.unlink(missing_ok=True)
    for size, filling, (kind, rng_seed) in product(sizes, fillings, seeds):
        try:
            row, fields = solve(size, filling, kind, rng_seed=rng_seed)
        except RuntimeError as error:
            print(size, filling, kind, rng_seed, error, flush=True)
            continue
        label = {k: row[k] for k in ("size", "filling", "seed", "rng")}
        x, y = np.indices((size, size)).reshape(2, -1)
        local = pd.DataFrame(label | {"x": x, "y": y} | fields)
        for path, frame, digits in zip(
            tables, (pd.DataFrame([row]), local), (None, "%.6g"), strict=True
        ):
            frame.to_csv(
                path,
                mode="a",
                header=not path.exists(),
                index=False,
                lineterminator="\n",
                float_format=digits,
            )
        print(row, flush=True)


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
