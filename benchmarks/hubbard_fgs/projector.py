r"""Independent projector calculations for two square-lattice Hubbard comparisons.

The attractive model is spin balanced. At half filling the particle–hole
transformation on one spin also gives the repulsive energy and local moment.
See Shi et al., arXiv:2308.06700, Figs. 4–5, and Kraus and Cirac,
arXiv:1005.5284, Figs. 7 and 9. There is no input from a published curve.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, run_cli, sweep, write_rows
from gaussianx.lattice import rectangular_hopping
from gaussianx.models.hubbard_projector import project

OUT = Path(__file__).resolve().parent


class Chain(Config):
    shape: tuple[int, ...]
    n: int
    g: float
    dt: float
    length: float
    warmup: int
    samples: int
    seed: int
    split: float = 0.05
    stabilize: int = 6

    @property
    def slices(self):
        return round(self.length / self.dt)


class Options(Config):
    """Project from a real spin-balanced determinant on a periodic lattice."""

    root: Path = Path("runs/hubbard_projector")
    grid: Literal["rings", "pilot", "squares", "sizes", "tail", "limits", "strong"] = (
        "rings"
    )
    dt: float = 0.05
    length: float = 16.0
    warmup: int = 256
    samples: int = 1024
    seeds: int = 4
    offset: int = 0
    split: float = 0.05
    shard: tuple[int, int] | None = None
    point: int | None = None


def systems(grid):
    if grid == "sizes":
        return [s for s in systems("squares") if s[0][0] <= 10]
    if grid == "tail":
        return [s for s in systems("squares") if s[0][0] == 12]
    if grid == "strong":
        return [s for s in systems("sizes") if s[2] >= 10]
    if grid == "limits":
        return [s for s in systems("sizes") if s[2] in (1, 2, 4, 8, 12)]
    if grid == "rings":
        return [((2,), 1, 4), ((4,), 2, 4)]
    if grid == "pilot":
        return [
            ((L, L), L**2 // d, g)
            for L in (4, 8)
            for d in (4, 2)
            for g in (1, 4, 8, 12)
        ] + [((L, L), L**2 // 2, g) for L in (6, 10, 12) for g in (2, 8)]
    return [
        ((L, L), L**2 // d, g)
        for L in (4, 6, 8, 10)
        for d in (4, 2)
        for g in range(1, 13)
    ] + [((12, 12), 72, g) for g in (2, 4, 8, 10)]


def grid(opts: Options):
    return [
        Chain(
            shape=shape,
            n=n,
            g=float(g),
            dt=opts.dt,
            length=opts.length,
            warmup=opts.warmup,
            samples=opts.samples,
            seed=seed,
            split=opts.split,
        )
        for shape, n, g in systems(opts.grid)
        for seed in range(opts.offset, opts.offset + opts.seeds)
    ]


def path_key(seed, run_id):
    """Reconstruct a chain from the seed and the configuration digest."""
    return jax.random.fold_in(jax.random.key(seed), int(run_id[:8], 16))


def starting_frame(key, h, n, split):
    """Split an open shell in the trial determinant only."""
    k1, k2 = jax.random.split(key)
    random = jax.random.normal(k1, (h.shape[0],), dtype=h.dtype)
    trial = jnp.linalg.eigh(h + split * jnp.diag(random))[1][:, :n]
    return trial, k2


def windows(width):
    distance = np.abs(np.arange(1, width + 1) - width / 2)
    return distance < width / 4, distance <= width / 8


STRIDE = 4


@partial(jax.jit, static_argnames=("shape", "n", "slices", "sweeps", "stabilize"))
def simulate(key, g, dt, split, *, shape, n, slices, sweeps, stabilize):
    h = rectangular_hopping(shape, pbc=True)
    trial, k2 = starting_frame(key, h, n, split)
    return project(
        k2,
        h,
        trial,
        g,
        dt,
        slices=slices,
        sweeps=sweeps,
        stabilize=stabilize,
        stride=STRIDE,
    )


def compute(c: Chain, run: Run):
    start = perf_counter()
    if not np.isclose(c.dt * c.slices, c.length) or c.slices % 16:
        raise ValueError("Path length must be an integer multiple of 16 time steps.")
    if c.samples < 32 or c.warmup < 0 or c.samples % 32 or c.warmup % 32:
        raise ValueError("Use full blocks of 32 sweeps.")
    key = path_key(c.seed, run.id)
    x = jax.device_get(
        simulate(
            key,
            c.g,
            c.dt,
            c.split,
            shape=c.shape,
            n=c.n,
            slices=c.slices,
            sweeps=c.samples + c.warmup,
            stabilize=c.stabilize,
        )
    )
    if not all(np.isfinite(v).all() for v in x) or x.trace_error.max() > 1e-5:
        raise ArithmeticError(f"Unstable orbitals in {run.id}: {x.trace_error.max()}")
    width = x.kinetic.shape[1]
    bulk, core = windows(width)
    profiles = {"e": x.kinetic - c.g * x.double, "d": x.double}
    values = {"flipped": x.flipped}
    for k, y in profiles.items():
        values[k] = y[:, bulk].mean(axis=1)
        values[k + "_inner"] = y[:, core].mean(axis=1)
        values[k + "_edge"] = y[:, -1]
    blocks = {k: v.reshape(-1, 32).mean(axis=-1) for k, v in values.items()}
    blocks["trace_error"] = x.trace_error.reshape(-1, 32).max(axis=-1)
    arrays = blocks | {
        k + "_profile": v[c.warmup :].mean(axis=0) for k, v in profiles.items()
    }
    means = {k: float(v[c.warmup :].mean()) for k, v in values.items()}
    seconds = perf_counter() - start
    print(
        f"{run.id} {c.shape} n={c.n} U={-c.g} seed={c.seed} "
        f"E/V={means['e']:.7f} d={means['d']:.7f} flips={means['flipped']:.3f} "
        f"trace={x.trace_error.max():.1e} time={seconds:.2f}",
        flush=True,
    )
    return means | dict(trace=float(x.trace_error.max()), seconds=seconds), arrays


def collect(runs: list[Run], path: Path):
    rows = []
    for run in runs:
        c = run.load_config(Chain)
        blocks = run.load_arrays()
        y = {
            k: v[c.warmup // 32 :]
            for k, v in blocks.items()
            if not k.endswith("_profile")
        }
        start = dict(
            run=run.id,
            L=c.shape[0],
            dim=len(c.shape),
            n=c.n,
            U=-c.g,
            length=c.length,
            dt=c.dt,
            seed=c.seed,
            split=c.split,
            warmup=c.warmup,
            sweeps=c.samples,
        )
        rows.append(
            start
            | {k: float(v.mean()) for k, v in y.items()}
            | dict(
                trace_error=float(y["trace_error"].max()),
                e_first=float(y["e"][: len(y["e"]) // 2].mean()),
                d_first=float(y["d"][: len(y["d"]) // 2].mean()),
            )
        )
    write_rows(path, rows, lineterminator="\n")


def main(opts: Options):
    cases = grid(opts)
    if opts.point is not None:
        if opts.shard is not None or not 0 <= opts.point < len(cases):
            raise ValueError("Select one valid point or a shard of the grid.")
        cases = [cases[opts.point]]
    with jax.enable_x64():
        results = sweep(cases, compute, root=opts.root, shard=opts.shard)
    if opts.shard is None and opts.point is None:
        collect(results, OUT / f"projector_{opts.grid}.csv")


if __name__ == "__main__":
    run_cli(Options, main)
