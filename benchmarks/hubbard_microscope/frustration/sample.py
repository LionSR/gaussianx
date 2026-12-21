r"""Canonical occupation sampling for Fig. 2 of Xu, Kendrick et al. (2023).

The longitudinal and rotation-averaged spin products are evaluated on each
of the same collinear Slater determinants. Both use a fixed total particle
number, with all spin populations allowed.
"""

from math import ceil, log
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from compare import CUTS, L, MAPS, PARAMETERS, PATH, THEORIES, Z, orbit, transform

import gaussianx as ng
from gaussianx import experiment as ex
from gaussianx.models import hubbard_sampling, hubbard_thermal
from gaussianx.observable import sampling

# Only inversion and exchange of the two axes preserve a single hopping diagonal.
BONDS = (
    (1, 0),
    (1, 1),
    (2, 0),
    (2, 1),
    (1, -1),
    (2, 2),
    *((x, y) for x in range(3, L // 2 + 1) for y in range(x + 1)),
    *((x, -y) for x in range(2, L // 2 + 1) for y in range(1, x + 1)),
)
NAMES = [f"{kind}_{x}_{y}" for kind in THEORIES for x, y in BONDS] + [
    "single",
    "staggered",
    "energy",
    "log_weight",
    "initial_doubles",
    "imbalance_squared",
]


class Point(ex.Config):
    tp: float
    U: float
    T: float
    seed: int
    L: int = L
    dt: float = 1 / 32
    burn: int = 4096
    half: int = 8192
    chains: int = 2
    block: int = 16
    moves: int = 24
    pair_probability: float = 0.25
    cluster_probability: float = 0.25
    staggered_probability: float = 0.10


class Options(ex.Config):
    root: Path = ex.data_root("xu-fig2")
    shard: tuple[int, int] = (0, 1)
    output: Path | None = None
    """Write the two numerical summaries from the complete set of runs."""


def grid():
    # The setting used only in panel b has the last seed range.
    for i, tp in enumerate((*MAPS, 0.26)):
        for j in range(12):
            yield Point(tp, *PARAMETERS[tp], seed=735001 + 10_000 * i + j)


def compute(cfg, run):
    """Use a separate key per block and checkpoint each 1,024 proposals."""
    lattice = ng.lattice.PeriodicLattice.square(cfg.L, cfg.L)
    H = ng.operator.Hubbard.triangular(lattice, U=cfg.U, t_prime=cfg.tp, t=1.0)
    sites = hubbard_thermal.Neighborhood.create(lattice, BONDS, square=False)
    initial = hubbard_sampling.initial_occupations(lattice.sublattice_signs(), cfg.L**2, cfg.chains, cfg.seed)
    n = ceil(0.5 / (cfg.T * cfg.dt))
    steps = jnp.full((1, max(n, ceil(10 / cfg.dt))), 0.5 / (cfg.T * n))
    counts = jnp.array([n], dtype=jnp.int32)
    key = jax.random.key(cfg.seed)
    chunk = 1024
    if cfg.burn % chunk or cfg.half % chunk or chunk % cfg.block or cfg.block % 2:
        raise ValueError("Check the divisibility of measurement and burn-in blocks.")
    n_burn, n_measure = cfg.burn // chunk, 2 * cfg.half // chunk
    shape = (n_measure, cfg.chains, 2, len(NAMES))
    blank = sampling.ChainSummary(
        np.zeros(shape),
        np.zeros(shape),
        np.zeros(shape[:3]),
        np.ones(shape[:2], dtype=bool),
        np.zeros((n_measure, *initial.shape), dtype=initial.dtype),
    )

    def advance(state):
        i, occupations, collected = state
        parts = []
        for j in range(i * chunk // cfg.block, (i + 1) * chunk // cfg.block):
            out = hubbard_sampling.sample(
                jax.random.fold_in(key, j),
                H,
                occupations,
                sites,
                steps,
                counts,
                burn=0,
                half=cfg.block // 2,
                moves=cfg.moves,
                exchange=0.72 / (cfg.U * cfg.T),
                penalty=2 * log(cfg.U) + 1.2,
                pair_probability=cfg.pair_probability,
                cluster_probability=cfg.cluster_probability,
                staggered_probability=cfg.staggered_probability,
            )
            occupations = out.final_state
            parts.append(out)
        group = sampling.merge_blocks(jax.tree.map(lambda *xs: np.stack(xs), *parts), cfg.block // 2)
        if not group.finite.all() or not (group.final_state.sum(axis=(1, 2)) == cfg.L**2).all():
            raise ArithmeticError("Nonfinite weights or a change in total particle number.")
        if i >= n_burn:
            for field, part in zip(collected, group, strict=True):
                field[i - n_burn] = part
        return i + 1, group.final_state, collected

    _, _, chunks = run.checkpointed((0, initial, blank), advance, lambda s: s[0] == n_burn + n_measure)
    out = sampling.merge_blocks(chunks, chunk // 2)
    dims = ("chain", "half", "observable")
    dataset = xr.Dataset(
        {"mean": (dims, out.mean), "variance": (dims, out.variance)},
        coords={"chain": np.arange(cfg.chains), "half": [1, 2], "observable": NAMES},
        attrs={"units": "t = 1, total energy, spin products in units of (2 S^z)^2"},
    )
    ex.write_arrays(run.arrays_path, dataset)
    return dict(n_steps=n, move_rate=float(out.move_rate.mean()))


def summaries(tp, chain_means, max_rhat, spin_explored):
    """Transform individual maps before computing the standard errors in panel d."""
    U, T = PARAMETERS[tp]
    n = len(chain_means)
    if n != 24 or not np.isfinite(chain_means).all() or not np.isfinite(max_rhat):
        raise ValueError("Check the chain statistics.")
    grid = range(-L // 2, L // 2)
    sites = np.array([(x, y) for y in grid for x in grid])
    pairs = [orbit(*xy) for xy in sites]
    estimates, cuts = [], []
    for k, theory in enumerate(THEORIES):
        columns = {xy: k * len(BONDS) + i for i, xy in enumerate(BONDS)}
        columns[0, 0] = NAMES.index("single")
        maps = chain_means[:, [columns[xy] for xy in pairs]]
        if theory == "longitudinal":
            peak = maps @ (-1.0) ** sites.sum(axis=1)
            np.testing.assert_allclose(peak, chain_means[:, NAMES.index("staggered")], atol=3e-9, rtol=0.0)
        for x, y in sorted(set(pairs)):
            values = chain_means[:, columns[x, y]]
            estimates.append(
                dict(
                    theory=theory,
                    tp=tp,
                    U=U,
                    T=T,
                    dx=x,
                    dy=y,
                    prediction=values.mean(),
                    mc_se=values.std(ddof=1) / np.sqrt(n),
                    chains=n,
                    max_rhat=max_rhat,
                    spin_explored=spin_explored,
                )
            )
        if tp in CUTS:
            curve = transform(sites, maps, PATH, periodic=True)
            cuts.extend(
                dict(
                    theory=theory, tp=tp, z=z, prediction=values.mean(), mc_se=values.std(ddof=1) / np.sqrt(n)
                )
                for z, values in zip(Z, curve.T, strict=True)
            )
    return estimates, cuts


def export(runs, folder):
    records = ex.records(runs)
    estimates, cuts = [], []
    for tp in PARAMETERS:
        data = [run.load_arrays() for run, row in zip(runs, records, strict=True) if row["tp"] == tp]
        mean, var = (np.concatenate([a[k] for a in data]) for k in ("mean", "variance"))
        max_rhat = sampling.split_rhat(mean, var, records[0]["half"]).max()
        # The first chain of each pair starts ordered and the second disordered.
        imbalance = mean[..., NAMES.index("imbalance_squared")] > 0
        explored = min(imbalance[j::2].sum(axis=0).min() for j in (0, 1)) >= 2
        a, b = summaries(tp, mean.mean(axis=1), max_rhat, explored)
        estimates.extend(a)
        cuts.extend(b)
    ex.write_rows(folder / "estimates.csv", estimates)
    ex.write_rows(folder / "cuts.csv", cuts)


def main(opt):
    if opt.output and opt.shard != (0, 1):
        raise ValueError("Collect the estimates with the complete scan.")
    with jax.enable_x64():
        runs = ex.sweep(grid(), compute, root=opt.root, shard=opt.shard)
        if opt.output:
            export(runs, opt.output)


if __name__ == "__main__":
    ex.run_cli(Options, main)
