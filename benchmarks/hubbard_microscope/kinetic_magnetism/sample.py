r"""Sample the thermal t-t' Hubbard model as a signed sum of Gaussian operators.

`plan.csv` lists the lattices, temperatures, chemical potentials and time
steps with the number of batches for each. One batch is one cached run of
independent chains. More batches for a point leave the earlier ones valid.
"""

from functools import partial
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import msgspec
import numpy as np

from gaussianx import experiment as ex
from gaussianx.lattice import PeriodicLattice, twist_vector
from gaussianx.models import hubbard_paths as hp

from observables import observables

HERE = Path(__file__).parent
SEGMENT = 50


class Batch(ex.Config):
    """Independent chains at one point, in units of the nearest-neighbour hopping."""

    size: int
    beta: float
    mu: float
    dt: float
    sweeps: int
    """Sweeps of each chain after the warm-up, a multiple of `bins * SEGMENT`."""
    seed: int
    u: float = 11.2
    diagonal: float = 0.14
    second: float = 0.0
    refresh: float = 0.5
    """Imaginary time between two refreshes, which are also the measurements."""
    warmup: int = 500
    bins: int = 10
    chains: int = 72


class Options(ex.Config):
    """Sample one shard of the plan."""

    plan: Path = HERE / "plan.csv"
    root: Path = Path("runs/kinetic-magnetism")
    shard: tuple[int, int] = (0, 1)
    workers: int = 1


def grid(plan):
    for row in ex.read_rows(plan):
        for seed in range(int(row.pop("batches"))):
            yield msgspec.convert({**row, "seed": seed}, Batch, strict=False)


def one_body(batch, twist):
    """Real hopping matrix with periodic (0) or antiperiodic (1) boundaries along each axis."""
    lattice = PeriodicLattice.square(batch.size, batch.size)
    A = twist_vector(batch.size * np.eye(2, dtype=int), np.array(twist), 2)
    h = -batch.mu * np.eye(lattice.n_sites, dtype=complex)
    for t, steps in ((1.0, ((1, 0), (0, 1))), (batch.diagonal, ((1, 1), (1, -1))), (batch.second, ((2, 0), (0, 2)))):
        for d in steps:
            h += np.asarray(lattice.displaced_hopping(d, t * np.exp(1j * A @ d)))
    # A gauge transformation moves the phase of every bond to the bonds across the boundary.
    phase = np.empty(lattice.n_sites, complex)
    for r in np.ndindex(batch.size, batch.size):
        phase[lattice.translate(r)[0]] = np.exp(1j * A @ r)
    h = phase.conj()[:, None] * h * phase
    if np.abs(h.imag).max() > 1e-12:
        raise ArithmeticError("The gauge transformation should leave a real matrix.")
    return jnp.asarray(h.real)


@partial(jax.jit, static_argnames="observe")
def segment(key, prop, path, observe):
    """Means of the sign and of sign times observable, the acceptance and the drift of a few sweeps."""
    path, out = hp.sample(key, prop, path, sweeps=SEGMENT, observe=observe)
    row = jnp.concatenate([out.sign.mean()[None], out.signed.mean(0)])
    return path, (row, out.accepted.mean(), out.drift.max())


def chain(batch, index):
    """One Markov chain. The four boundary conditions alternate between the chains."""
    slices, blocks = round(batch.refresh / batch.dt), round(batch.beta / batch.refresh)
    warmup, per_bin = batch.warmup // SEGMENT, batch.sweeps // (batch.bins * SEGMENT)
    fits = np.isclose([slices * batch.dt, blocks * batch.refresh], [batch.refresh, batch.beta]).all()
    if not fits or per_bin * batch.bins * SEGMENT != batch.sweeps:
        raise ValueError("The time steps, refreshes and sweeps of a batch must fit into each other.")
    with jax.enable_x64():
        observe = observables(batch.size)
        prop = hp.propagators(one_body(batch, (index % 2, index // 2 % 2)), batch.u, batch.dt)
        # The digest gives every point and seed its own random numbers.
        key = jax.random.fold_in(jax.random.key(int(ex.digest(batch, 8), 16)), index)
        first, *keys = jax.random.split(key, 1 + warmup + batch.bins * per_bin)
        path = hp.start(first, prop, blocks=blocks, slices=slices)
        for now in keys[:warmup]:
            path, _ = segment(now, prop, path, observe)
        begin, out = time.perf_counter(), []
        for now in keys[warmup:]:
            path, last = segment(now, prop, path, observe)
            out.append(jax.device_get(last))
        seconds = (time.perf_counter() - begin) / batch.sweeps
    rows, accepted, drift = map(np.array, zip(*out))
    return rows.reshape(batch.bins, per_bin, -1).mean(1), accepted.mean(), drift.max(), seconds


def compute(batch, run, workers=1):
    """Store the bins of all chains, with the sign as the first entry."""
    chains = ex.process_map(partial(chain, batch), range(batch.chains), workers=workers)
    rows, accepted, drift, seconds = map(np.array, zip(*chains))
    run.save_arrays({"signed": rows, "observable": np.array(["sign", *observables(batch.size).names])},
                    dims={"signed": ("chain", "bin", "observable"), "observable": ("observable",)})
    sign, density = rows[..., 0].mean(1), rows[..., 1].mean(1)
    return {"sign": sign.mean(), "sign_error": sign.std(ddof=1) / np.sqrt(len(sign)), "density": density.sum() / sign.sum(),
            "accepted": accepted.mean(), "drift": drift.max(), "seconds_per_sweep": seconds.mean()}


def main(options: Options):
    for run in ex.sweep(grid(options.plan), partial(compute, workers=options.workers), shard=options.shard, root=options.root):
        print(run.path, run.metrics, flush=True)


if __name__ == "__main__":
    ex.run_cli(Options, main)
