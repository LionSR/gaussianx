r"""Occupation snapshots of the thermal Slater ensemble on the triangular-lattice geometry.

The chain of `sample.py` visits initial Fock states with probability proportional to the
squared norm of their evolved determinant. The initial state is not a measurement. A
snapshot is a second draw, from the occupations of the normalized evolved determinant.
Together the two draws sample the diagonal of the approximate thermal density matrix, so
averages over snapshots must agree with the longitudinal correlations in `estimates.csv`.
"""

from math import ceil, log
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from compare import L, PARAMETERS
from sample import BONDS, Point

import gaussianx as ng
from gaussianx import experiment as ex
from gaussianx.gaussian.fock_slater import sample_occupations
from gaussianx.models import hubbard_sampling, hubbard_thermal


class Shots(ex.Config):
    tp: float
    U: float
    T: float
    seed: int
    L: int = L
    dt: float = 1 / 32
    burn: int = 4096
    gap: int = 256
    """Proposals between snapshots of one chain."""
    shots: int = 32
    chains: int = 2


class Options(ex.Config):
    root: Path = ex.data_root("xu-snapshots")
    shard: tuple[int, int] = (0, 1)
    output: Path | None = None
    """Write the snapshots and their correlations from the complete set of runs."""


def grid():
    for i, (tp, (U, T)) in enumerate(PARAMETERS.items()):
        for j in range(12):
            yield Shots(tp, U, T, seed=835001 + 10_000 * i + j)


@jax.jit
def draw(keys, H, occupations, steps, counts):
    """One snapshot of the evolved determinant of each initial Fock state."""

    def one(key, x):
        P0 = jax.vmap(jnp.diag)(x.astype(H.hopping.dtype))
        (P, _), _ = hubbard_thermal.imaginary_path(H, P0, steps, counts=counts, observe=lambda _: None)
        return jax.vmap(sample_occupations)(jax.random.split(key), P)

    return jax.vmap(one)(keys, occupations)


def compute(cfg, run):
    lattice = ng.lattice.PeriodicLattice.square(cfg.L, cfg.L)
    H = ng.operator.Hubbard.triangular(lattice, U=cfg.U, t_prime=cfg.tp, t=1.0)
    sites = hubbard_thermal.Neighborhood.create(lattice, BONDS, square=False)
    x = hubbard_sampling.initial_occupations(lattice.sublattice_signs(), cfg.L**2, cfg.chains, cfg.seed)
    n = ceil(0.5 / (cfg.T * cfg.dt))
    steps, counts = jnp.full((1, n), 0.5 / (cfg.T * n)), jnp.array([n], dtype=jnp.int32)
    walk, measure = jax.random.split(jax.random.key(cfg.seed))
    if cfg.burn % cfg.gap or cfg.gap % 2:
        raise ValueError("The burn-in must be a multiple of an even gap.")
    burn, shots = cfg.burn // cfg.gap, []
    chain = Point(cfg.tp, cfg.U, cfg.T, cfg.seed)  # The proposals of sample.py.
    for i in range(burn + cfg.shots):
        out = hubbard_sampling.sample(
            jax.random.fold_in(walk, i), H, x, sites, steps, counts, burn=0, half=cfg.gap // 2, moves=chain.moves,
            exchange=0.72 / (cfg.U * cfg.T), penalty=2 * log(cfg.U) + 1.2,
            pair_probability=chain.pair_probability, cluster_probability=chain.cluster_probability,
            staggered_probability=chain.staggered_probability,
        )
        x = out.final_state
        if not np.all(out.finite):
            raise ArithmeticError("Nonfinite weights.")
        if i >= burn:
            keys = jax.random.split(jax.random.fold_in(measure, i), cfg.chains)
            shots.append(np.asarray(draw(keys, H, x, steps, counts)))
    shots = np.stack(shots, axis=1)
    if not (shots.sum(axis=(2, 3)) == np.asarray(x).sum(axis=(1, 2))[:, None]).all():
        raise ArithmeticError("A snapshot changed the particle number.")
    dims = ("chain", "shot", "spin", "x", "y")
    data = xr.Dataset(
        {"occupation": (dims, shots.reshape(*shots.shape[:3], cfg.L, cfg.L).astype(np.int8))},
        coords={"spin": ["down", "up"]}, attrs={"units": "particles per site and spin"},
    )
    ex.write_arrays(run.arrays_path, data)
    return dict(shots=shots.shape[0] * shots.shape[1])


def export(runs, folder):
    records = ex.records(runs)
    maps, rows = [], []
    for tp, (U, T) in PARAMETERS.items():
        # Chains, not successive shots, are independent.
        n = np.concatenate([
            run.load_arrays()["occupation"] for run, row in zip(runs, records, strict=True) if row["tp"] == tp
        ])
        maps.append(n)
        m = n[:, :, 1].astype(float) - n[:, :, 0]
        for dx, dy in BONDS:
            axes = [np.mean(m * np.roll(m, (-a, -b), axis=(2, 3)), axis=(1, 2, 3)) for a, b in ((dx, dy), (dy, dx))]
            values = np.mean(axes, axis=0)  # One value per chain.
            rows.append(dict(tp=tp, U=U, T=T, dx=dx, dy=dy, prediction=values.mean(),
                             mc_se=values.std(ddof=1) / np.sqrt(len(values)), chains=len(values)))
    ex.write_rows(folder / "snapshot_correlations.csv", rows)
    dims = ("tp", "chain", "shot", "spin", "x", "y")
    ex.write_arrays(folder / "snapshots.nc", xr.Dataset(
        {"occupation": (dims, np.stack(maps))},
        coords={"tp": list(PARAMETERS), "spin": ["down", "up"], "x": np.arange(L), "y": np.arange(L)},
        attrs={"units": "particles per site and spin; t = 1"},
    ))


def main(opt):
    if opt.output and opt.shard != (0, 1):
        raise ValueError("Collect the snapshots with the complete scan.")
    with jax.enable_x64():
        runs = ex.sweep(grid(), compute, root=opt.root, shard=opt.shard)
        if opt.output:
            export(runs, opt.output)


if __name__ == "__main__":
    ex.run_cli(Options, main)
