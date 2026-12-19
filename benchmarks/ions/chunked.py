"""All Slater starts of one point in one vmapped, checkpointed L-BFGS run.

The starts are those of `ground.main` (same order, same random draws), optionally
restricted with `only` and extended by a warm start from a neighbouring point's
.npz. They advance together in chunks of `chunk` steps; after every chunk the
carry is saved to <tag>_<label>.partial.npz and one trace row per start is
appended to <tag>_<label>_trace.csv (steps, energy, largest gradient component,
wall time). A rerun with the same arguments continues from the saved carry. At
the end <tag>_<label>.csv holds one row per start as in `ground.main`, and with
`states` the .npz of the lowest converged start, which a neighbour can use as
`warm`.
"""

from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro

from . import ground, resumable, solve


def _parse(only: tuple[str, ...]) -> set[tuple[str, float]]:
    return {(seed, float(fraction)) for seed, fraction in (item.split(":") for item in only)}


@jax.enable_x64()
def main(
    N: int,
    N_e: int,
    xi: float,
    F_z: float,
    output: Path,
    label: str = "chunked",
    seeds: tuple[str, ...] = ("free", "cdw", "ps", "half"),
    fractions: tuple[float, ...] = (1.0, 0.5),
    only: tuple[str, ...] = (),
    warm: Path | None = None,
    gtol: float = 1e-6,
    maxiter: int = 10000,
    chunk: int = 500,
    states: bool = False,
    random_seed: int = 0,
) -> None:
    """Run the starts of one point; `only` takes "seed:fraction" items, e.g. "cdw:0.5"."""
    H = solve.model(N, xi, F_z)
    charts = ground.initial_charts(H, N_e, seeds, fractions, np.random.default_rng(random_seed), warm)
    if only:
        charts = {k: v for k, v in charts.items() if k in _parse(only) or k[0] == "warm"}
    keys = list(charts)
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *charts.values())
    args = (H, None, 0.0, 0.0)
    fun = solve._objective

    output.mkdir(parents=True, exist_ok=True)
    name = f"{ground.tag(N, N_e, xi, F_z, solve.HOPPING, solve.COEFFICIENT)}_{label}"
    checkpoint = output / f"{name}.partial.npz"
    trace_path = output / f"{name}_trace.csv"

    begin = jax.vmap(lambda x: resumable.start(fun, x, *args, memory=30))
    step = jax.vmap(
        lambda c, until: resumable.advance(fun, c, *args, gtol=gtol, until=until, memory=30), in_axes=(0, None)
    )
    t0 = perf_counter()
    carry = begin(stacked)
    elapsed = 0.0
    if checkpoint.exists():
        carry, extra = resumable.load(checkpoint, carry)
        elapsed = float(extra["elapsed"])
        print(f"resumed {checkpoint} at steps {np.asarray(carry.steps).tolist()}", flush=True)
    jax.block_until_ready(carry)
    print(f"start {perf_counter() - t0:.1f} s", flush=True)

    done = jax.vmap(lambda c: resumable.stopped(c, gtol, maxiter))
    while not bool(np.all(np.asarray(done(carry)))):
        until = min(maxiter, (int(np.asarray(carry.steps).max()) // chunk + 1) * chunk)
        t = perf_counter()
        carry = jax.block_until_ready(step(carry, until))
        dt = perf_counter() - t
        elapsed += dt
        resumable.save(checkpoint, carry, elapsed=elapsed)
        gradient = np.asarray(jax.vmap(lambda g: solve.max_abs(g))(carry.grad))
        rows = [
            {"seed": s, "fraction": f, "steps": int(n), "energy": float(e), "gradient": float(g),
             "searched": bool(ok), "chunk_seconds": dt, "elapsed": elapsed}
            for (s, f), n, e, g, ok in zip(keys, np.asarray(carry.steps), np.asarray(carry.value), gradient,
                                           np.asarray(carry.searched))
        ]
        pd.DataFrame(rows).to_csv(trace_path, mode="a", header=not trace_path.exists(), index=False)
        print(f"until {until}: {dt:.1f} s, steps {np.asarray(carry.steps).tolist()}", flush=True)

    found = jax.vmap(lambda c: resumable.minimum(c, gtol))(carry)
    rows, best = [], None
    for i, (seed, fraction) in enumerate(keys):
        one = jax.tree.map(lambda leaf: leaf[i], found)
        state = solve.state_of(H, one.x, None)
        seen = solve.observables(H, state)
        n = np.asarray(seen["density"])
        rows.append({
            "N": N, "N_e": N_e, "xi": xi, "F_z": F_z, "seed": seed, "fraction": fraction,
            "energy": float(one.value), "gradient": float(one.gradient), "iterations": int(one.steps),
            "converged": bool(one.converged), "cdw": float(seen["cdw"]),
            "adjacency": float(n[:-1] @ n[1:] / n.sum()),
            "contrast": float(abs(n[: N // 2].mean() - n[N // 2 :].mean())),
            "seconds": elapsed,
        })
        if bool(one.converged) and (best is None or float(one.value) < best[0]):
            best = float(one.value), one.x
    pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False, lineterminator="\n")
    if states and best is not None:
        np.savez(output / f"{name}.npz", energy=best[0], **{k: np.asarray(v) for k, v in best[1].items()})
    print(f"wrote {output / f'{name}.csv'}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
