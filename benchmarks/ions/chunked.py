"""The Slater starts of one point as checkpointed L-BFGS runs, one after the other.

The starts are those of `ground.main` (same order, same random draws), optionally
restricted with `only` and extended by a warm start from a neighbouring point's
.npz. Each advances in chunks of `chunk` steps; after every chunk the carries
are saved to <tag>_<label>.partial.npz and a trace row is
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
    slow: float | None = None,
) -> None:
    """Run the starts of one point; `only` takes "seed:fraction" items, e.g. "cdw:0.5".

    With `slow`, a chunk that takes more than this many seconds per step ends the run after its
    checkpoint (exit code 75), so a job on an overloaded node can be resubmitted elsewhere."""
    H = solve.model(N, xi, F_z)
    charts = ground.initial_charts(H, N_e, seeds, fractions, np.random.default_rng(random_seed), warm)
    if only:
        charts = {k: v for k, v in charts.items() if k in _parse(only) or k[0] == "warm"}
    keys = list(charts)
    args = (H, None, 0.0, 0.0)
    fun = solve._objective

    output.mkdir(parents=True, exist_ok=True)
    name = f"{ground.tag(N, N_e, xi, F_z, solve.HOPPING, solve.COEFFICIENT)}_{label}"
    checkpoint = output / f"{name}.partial.npz"
    trace_path = output / f"{name}_trace.csv"

    # One start at a time, not vmapped: on a CPU the batched loop is several times slower per start.
    stack = lambda trees: jax.tree.map(lambda *leaves: jnp.stack(leaves), *trees)  # noqa: E731
    t0 = perf_counter()
    carries = [resumable.start(fun, x, *args, memory=30) for x in charts.values()]
    elapsed = np.zeros(len(keys))
    if checkpoint.exists():
        stored, extra = resumable.load(checkpoint, stack(carries))
        carries = [jax.tree.map(lambda leaf: leaf[i], stored) for i in range(len(keys))]
        elapsed = np.broadcast_to(extra["elapsed"], len(keys)).astype(float)
        print(f"resumed {checkpoint} at steps {[int(c.steps) for c in carries]}", flush=True)
    print(f"start {perf_counter() - t0:.1f} s", flush=True)

    for i, (seed, fraction) in enumerate(keys):
        while not bool(resumable.stopped(carries[i], gtol, maxiter)):
            before = int(carries[i].steps)
            until = min(maxiter, (before // chunk + 1) * chunk)
            t = perf_counter()
            c = carries[i] = jax.block_until_ready(
                resumable.advance(fun, carries[i], *args, gtol=gtol, until=until, memory=30)
            )
            dt = perf_counter() - t
            elapsed[i] += dt
            resumable.save(checkpoint, stack(carries), elapsed=elapsed)
            row = {"seed": seed, "fraction": fraction, "steps": int(c.steps), "energy": float(c.value),
                   "gradient": float(solve.max_abs(c.grad)), "searched": bool(c.searched),
                   "chunk_seconds": dt, "elapsed": elapsed[i]}
            pd.DataFrame([row]).to_csv(trace_path, mode="a", header=not trace_path.exists(), index=False)
            print(f"{seed}:{fraction} until {until}: {dt:.1f} s", flush=True)
            if slow is not None and dt > slow * max(int(c.steps) - before, 1):
                raise SystemExit(75)

    rows, best = [], None
    for i, (seed, fraction) in enumerate(keys):
        one = resumable.minimum(carries[i], gtol)
        state = solve.state_of(H, one.x, None)
        seen = solve.observables(H, state)
        n = np.asarray(seen["density"])
        rows.append({
            "N": N, "N_e": N_e, "xi": xi, "F_z": F_z, "seed": seed, "fraction": fraction,
            "energy": float(one.value), "gradient": float(one.gradient), "iterations": int(one.steps),
            "converged": bool(one.converged), "cdw": float(seen["cdw"]),
            "adjacency": float(n[:-1] @ n[1:] / n.sum()),
            "contrast": float(abs(n[: N // 2].mean() - n[N // 2 :].mean())),
            "seconds": elapsed[i],
        })
        if bool(one.converged) and (best is None or float(one.value) < best[0]):
            best = float(one.value), one.x
    pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False, lineterminator="\n")
    if states and best is not None:
        np.savez(output / f"{name}.npz", energy=best[0], **{k: np.asarray(v) for k, v in best[1].items()})
    print(f"wrote {output / f'{name}.csv'}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
