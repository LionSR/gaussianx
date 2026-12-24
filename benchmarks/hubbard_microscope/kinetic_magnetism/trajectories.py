r"""The same correlation functions without signs, from variational Gaussian trajectories.

Eq. (13) of Cruz, Cirac and Wild, arXiv:2611.19313, replaces the evolution of
every Fock state to half the inverse temperature by the best Slater determinant.
The squared norms are positive weights, so there is no sign problem, and the
result is approximate. The particle number is fixed. The Fock states have
their spins along z, which breaks the spin symmetry of the thermal state. We
restore it by averaging the mixture over spin rotations.
"""

from math import ceil, log
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng
from gaussianx import experiment as ex
from gaussianx.models import hubbard_sampling, hubbard_thermal

from observables import observables
from sample import HERE


class Trajectories(ex.Config):
    """Independent chains at fixed particle number."""

    particles: int
    T: float
    seed: int
    size: int = 8
    u: float = 11.2
    diagonal: float = 0.14
    second: float = -0.027
    dt: float = 1 / 32
    burn: int = 2048
    half: int = 4096
    chains: int = 2


class Options(ex.Config):
    """Sample one shard. `plan` lists particle numbers, temperatures and the number of seeds."""

    plan: Path = HERE / "trajectories.csv"
    root: Path = Path("runs/kinetic-magnetism-trajectories")
    shard: tuple[int, int] = (0, 1)
    workers: int = 1


def grid(plan):
    for row in ex.read_rows(plan, default=float):
        for seed in range(int(row["seeds"])):
            yield Trajectories(particles=int(row["particles"]), T=row["T"], seed=seed)


def compute(cfg, run):
    with jax.enable_x64():
        lattice = ng.lattice.PeriodicLattice.square(cfg.size, cfg.size)
        links = {(1, 0): 1.0, (0, 1): 1.0, (1, 1): cfg.diagonal, (1, -1): cfg.diagonal, (2, 0): cfg.second, (0, 2): cfg.second}
        H = ng.operator.Hubbard(sum(lattice.displaced_hopping(d, t) for d, t in links.items()), cfg.u)
        sites = hubbard_thermal.Neighborhood.create(lattice, ((1, 0), (1, 1)))
        steps = ceil(0.5 / (cfg.T * cfg.dt))
        seed = int(ex.digest(cfg, 8), 16)
        initial = hubbard_sampling.initial_occupations(lattice.sublattice_signs(), cfg.particles, cfg.chains, seed)
        observe = observables(cfg.size, isotropic=True)
        out = hubbard_sampling.sample(
            jax.random.key(seed), H, jnp.asarray(initial), sites, jnp.full((1, steps), 0.5 / (cfg.T * steps)), jnp.array([steps], jnp.int32),
            burn=cfg.burn, half=cfg.half, moves=24, exchange=0.72 / (cfg.u * cfg.T), penalty=2 * log(cfg.u) + 1.2,
            pair_probability=0.25, cluster_probability=0.25, staggered_probability=0.10, extra_observe=observe)
    if not np.asarray(out.finite).all():
        raise ArithmeticError("Nonfinite weights.")
    # The sampler puts energy, log weight and two diagnostics after the entries of `extra_observe`.
    mean = np.asarray(out.mean)[..., -4 - len(observe.names):-4]
    values = np.concatenate([np.ones((*mean.shape[:2], 1)), mean], axis=-1)
    run.save_arrays({"signed": values, "observable": np.array(["sign", *observe.names])},
                    dims={"signed": ("chain", "bin", "observable"), "observable": ("observable",)})
    return {"moves": float(np.mean(out.move_rate)), "steps": steps}


def main(options: Options):
    for run in ex.sweep(grid(options.plan), compute, shard=options.shard, root=options.root, workers=options.workers):
        print(run.path, run.metrics, flush=True)


if __name__ == "__main__":
    ex.run_cli(Options, main)
