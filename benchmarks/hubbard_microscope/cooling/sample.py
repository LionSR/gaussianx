r"""Generate the shared Heisenberg equilibrium data for Xu et al., Fig. 3."""

from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import subprocess

import jax
import numpy as np
import pandas as pd

from gaussianx import experiment as ex
from gaussianx.lattice import rectangular_hopping
from gaussianx.observable.sampling import estimate_chains

from compare import (
    D2,
    DISK,
    HERE,
    RADIAL,
    SCAN,
    SHELLS,
    TEMPERATURES,
    THEORIES,
    U,
    WEDGE,
    X,
    Y,
    moments,
    spin_maps,
)

SCRIPT = HERE / "loops.jl"


class Chain(ex.Config):
    cells: int
    temperature: float
    seed: int
    warmup: int
    script_sha256: str
    u_over_t: float = U
    blocks: int = 32
    width: int = 128


class Options(ex.Config):
    """Sample the declared temperature and volume grid, optionally collecting all chains."""

    root: Path = Path("runs/cooling")
    shard: tuple[int, int] = (0, 1)
    output: Path | None = None


def grid():
    """The four radial profiles use both volumes. Other temperatures use 2,048 spins."""
    checksum = sha256(SCRIPT.read_bytes()).hexdigest()
    for t in SCAN:
        if t in TEMPERATURES:
            sizes = (16, 32)
            warmup = 1024
        else:
            sizes = (32,)
            warmup = 4096 if t <= 0.04 else 2048 if t <= 0.08 else 1024
        for size in sizes:
            base = (
                97100000 + 10 * size + TEMPERATURES.index(t)
                if t in TEMPERATURES
                else 97200000 + round(100 * t)
            )
            for seed in range(base, base + 8000, 1000):
                yield Chain(
                    cells=size,
                    temperature=t,
                    seed=seed,
                    warmup=warmup,
                    script_sha256=checksum,
                )


def compute(cfg, run, worker):
    """Use one independent Julia seed and cache consecutive block means."""
    import xarray as xr

    tj = cfg.temperature * cfg.u_over_t / 4
    args = (cfg.cells, cfg.seed, cfg.warmup, cfg.blocks, cfg.width, tj, 10)
    worker.stdin.write((" ".join(map(str, args)) + "\n").encode())
    worker.stdin.flush()
    n = cfg.blocks * (2 * len(X) + 1)
    table = np.frombuffer(worker.stdout.read(8 * n), dtype=np.float64).reshape(
        cfg.blocks, -1
    )
    spin = table[:, :-1].reshape(cfg.blocks, 2, len(X))
    if (
        not np.isfinite(table).all()
        or np.max(abs(spin)) > 1
        or (spin[:, 1] * (-1) ** D2 < 0).any()
        or (spin[:, :, D2 == 0] != 1).any()
    ):
        raise ArithmeticError("Invalid spin products.")
    coords = np.arange(-10, 11)
    ds = xr.Dataset(
        data_vars={
            "spin": (
                ("block", "estimator", "dy", "dx"),
                spin.reshape(cfg.blocks, 2, 21, 21),
                {"units": "4 Sz Sz"},
            ),
            "energy": ("block", table[:, -1], {"units": "J per spin"}),
        },
        coords={
            "block": np.arange(cfg.blocks),
            "estimator": ["direct", "loop"],
            "dx": coords,
            "dy": coords,
        },
        attrs={"T_over_J": tj},
    )
    ex.write_arrays(run.arrays_path, ds)
    return {"energy_per_spin_J": float(table[:, -1].mean())}


def radial_statistics(samples):
    """Square symmetry and thermal averages are taken at fixed size."""
    a = samples.reshape(8, 2, 16, 2, 21, 21).mean(axis=2)
    a = (a + a[..., ::-1]) / 2
    a = (a + a[..., ::-1, :]) / 2
    a = (a + a.swapaxes(-1, -2)) / 2
    a = a.reshape(8, 2, 2, -1)
    radial = spin_maps(a) @ RADIAL
    direct, loop = radial[:, :, 0], radial[:, :, 1]
    means = loop.mean(axis=1)
    stats = dict(
        mean=means.mean(axis=0),
        mc_se=means.std(axis=0, ddof=1) / np.sqrt(8),
        shift=(loop[:, 1] - loop[:, 0]).mean(axis=0),
        direct=(direct - loop).mean(axis=(0, 1)),
    )
    return a[:, :, 1].mean(axis=(0, 1)), stats


def disk_statistics(sums):
    """Keep the contact contribution inside each block before estimating errors."""
    m = moments(sums)
    info = estimate_chains(m[:, :, 1].swapaxes(-1, -2))
    direct = (m[:, :, 0] - m[:, :, 1]).mean(axis=(0, 1))
    row = dict(
        zip(
            ("moment", "shifted", "nearest"),
            sums[:, :, 1].mean(axis=(0, 1)),
            strict=True,
        )
    )
    for k, theory in enumerate(THEORIES):
        row.update(
            {
                theory + "_se": info.se[k],
                theory + "_shift": info.half_shift[k],
                theory + "_direct": direct[k],
                theory + "_rhat": info.rhat[k],
                theory + "_share": info.variance_share[k],
            }
        )
    return row


def export(folder, profiles, scan):
    maps, errors = [], []
    for t in TEMPERATURES:
        c, stats = profiles[t, 32]
        stats["size"] = stats["mean"] - profiles[t, 16][1]["mean"]
        maps.append(pd.DataFrame(dict(T=t, dx=X[WEDGE], dy=Y[WEDGE], C=c[WEDGE])))
        for k, theory in enumerate(THEORIES):
            errors.append(
                pd.DataFrame(
                    dict(
                        T=t,
                        theory=theory,
                        d2=SHELLS,
                        **{
                            key: vals[k] for key, vals in stats.items() if key != "mean"
                        },
                    )
                )
            )
    ex.write_rows(folder / "spin.csv", pd.concat(maps, ignore_index=True))
    ex.write_rows(folder / "errors.csv", pd.concat(errors, ignore_index=True))
    ex.write_rows(folder / "thermometer.csv", [dict(T=t, **scan[t]) for t in SCAN])


def collect(runs, folder):
    records = pd.DataFrame(ex.records(runs))
    if len(records) != 240 or not records.seed.is_unique:
        raise ValueError("Expected 240 independent chains.")
    with jax.enable_x64():
        h = np.asarray(rectangular_hopping((21, 21)))
    weights = np.stack((DISK, h**2 @ DISK / 4, (D2 == 1) / 4), axis=1)
    profiles, scan = {}, {}
    for (t, size), indices in records.groupby(["temperature", "cells"]).indices.items():
        spin = np.stack([runs[i].load_arrays()["spin"] for i in indices]).reshape(
            8, 32, 2, -1
        )
        if t in TEMPERATURES:
            profiles[t, size] = radial_statistics(spin)
        if size == 32:
            scan[t] = disk_statistics(spin @ weights)
    export(folder, profiles, scan)


def main(opt):
    if opt.output is not None and opt.shard != (0, 1):
        raise ValueError("Collect the full grid without sharding.")
    worker = None
    with ExitStack() as stack:

        def evaluate(cfg, run):
            nonlocal worker
            if worker is None:
                cmd = [
                    "julia",
                    "--startup-file=no",
                    "--threads=1",
                    "--heap-size-hint=1G",
                    str(SCRIPT),
                ]
                worker = stack.enter_context(
                    subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                )
            return compute(cfg, run, worker)

        runs = ex.sweep(grid(), evaluate, root=opt.root, shard=opt.shard)
    if opt.output is not None:
        collect(runs, opt.output)


if __name__ == "__main__":
    ex.run_cli(Options, main)
