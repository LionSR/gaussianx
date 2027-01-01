"""Time of the amplitudes of walkers after moves of fermions, by updates and by new factorizations.

python moves.py --figures A100     # on every device: cpu, P100, V100 or A100
python moves.py --stage collect    # writes the tables and the figure from the runs of all devices
"""

from copy import replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import NullFormatter

from gaussianx import plotting
from gaussianx.driver.mcmc import metropolis_scan
from gaussianx.experiment import Config, SweepOptions, draw_figures, make_files, records, run_cli, timed
from gaussianx.gaussian.fermions import nambu_hamiltonian
from gaussianx.gaussian.low_rank import hop, inverse_error, occupy
from gaussianx.gaussian.pfaffian import det_smooth, pf
from gaussianx.lattice import Lattice, PeriodicLattice
from gaussianx.vqs import FermionGaussian

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def table_of(L: int, paired: bool, dtype: str) -> jax.Array:
    """Occupied orbitals `(L², L²/2)` of free fermions, or the pair function `(L², L²)` of a p-wave superconductor."""
    lattice = Lattice.rectangular((L, L))
    x = lattice.positions[:, 0]
    seam = np.where(abs(x[:, None] - x) > 1, -1.0, 1.0)  # antiperiodic along x, so that no level lies at zero
    h = lattice.hopping_matrix() * seam
    if paired:
        pairs = lattice.pairing_matrix(lattice.bond_vectors[:, 0]) * seam
        table = FermionGaussian.ground_state_bdg(nambu_hamiltonian(h, pairs)).thouless_matrix()
    else:
        table = jnp.linalg.eigh(h)[1][:, : L * L // 2]
    if dtype == "complex128":  # the same state in another gauge
        phases = jnp.exp(1j * jnp.arange(L * L))
        table = phases[:, None] * table * (phases if paired else 1)
    return table


def amplitude(table: jax.Array, occ: jax.Array, paired: bool) -> jax.Array:
    """Amplitude up to the sign of the order of `occ`, without the inverse."""
    return pf(table[occ][:, occ]) if paired else det_smooth(table[occ])


@partial(jax.jit, static_argnames=("paired", "inverse"))
def factorize(table, occ, paired: bool, inverse: bool):
    """Amplitudes for the occupied sites `(rounds, walkers, n)`, if `inverse` with the inverse matrices."""
    return jax.lax.map(
        jax.vmap(lambda o: occupy(table, o, paired=paired) if inverse else amplitude(table, o, paired)), occ
    )


@partial(jax.jit, static_argnames="update")
def move(table, walkers, slots, sites, update: bool):
    """Ratios after the moves of the fermions `slots` to the `sites` `(rounds, walkers, k)`, all from `walkers`."""
    return jax.lax.map(lambda hops: jax.vmap(partial(hop, table, update=update))(walkers, *hops), (slots, sites))


@partial(jax.jit, static_argnames="update")
def chain(table, neighbors, walkers, keys, update: bool):
    """Let one fermion of every walker hop to a neighboring site for every row of `keys` `(steps, walkers)`."""

    def propose(state, key):
        key, accept = jax.random.split(key)
        slot, direction = jax.random.randint(key, 2, 0, jnp.array([state.occ.size, 4]))
        site = neighbors[state.occ[slot], direction]
        if update:
            ratio, trial = hop(table, state, slot, site, update=True)
        else:
            occ = state.occ.at[slot].set(site)
            trial = replace(state, occ=occ, amplitude=amplitude(table, occ, state.paired))
            ratio = trial.amplitude / state.amplitude
        log_ratio = jnp.where(jnp.any(state.occ == site), -jnp.inf, 2 * jnp.log(jnp.abs(ratio)))
        return trial, log_ratio, jnp.log(jax.random.uniform(accept)), None

    return metropolis_scan(walkers, keys, propose=jax.vmap(propose), measure=lambda _, accepted, __: accepted)


class Walkers(Config):
    """Walkers with L²/2 fermions on L x L sites, in a Fermi sea (determinants) or in a superconductor (Pfaffians)."""

    device: str
    paired: bool
    dtype: str
    L: int

    def compute(self, run):
        """Times in microseconds per amplitude, and errors after 1000 steps without a new factorization."""
        gpu = jax.devices()[0].platform == "gpu"
        if self.device not in (jax.devices()[0].device_kind if gpu else "cpu"):
            raise RuntimeError(f"this run needs a {self.device}, not a {jax.devices()[0].device_kind}")
        number, n = 256 if gpu else 64, self.L**2 // 2
        table = table_of(self.L, self.paired, self.dtype)
        lattice = PeriodicLattice.square(self.L, self.L)
        neighbors, even = jnp.asarray(lattice.neighbors), np.flatnonzero(lattice.sublattice_signs() > 0)
        keys = jax.random.split(jax.random.key(0), (2, 1000, number))
        begin = jax.jit(jax.vmap(partial(occupy, table, paired=self.paired)))
        walkers, _ = chain(table, neighbors, begin(jnp.broadcast_to(even, (number, n))), keys[0], True)
        walkers = begin(walkers.occ)

        def microseconds(rounds, f, *args):
            result, ms = timed(5, f, *args)
            return result, 1000 * ms / (rounds * number)

        rounds = max(1, 288 // n)  # one call takes at least 0.1 ms on a GPU, more than the work for small matrices
        rng = np.random.default_rng(0)
        empty = np.stack([np.setdiff1d(np.arange(2 * n), occ) for occ in np.asarray(walkers.occ)])
        occ, slots, sites = (
            jnp.asarray(rng.permuted(np.broadcast_to(x, (rounds, number, n)), axis=-1))
            for x in (walkers.occ, np.arange(n), empty)
        )
        metrics, arrays, k = {}, {}, [2**i for i in range(n.bit_length() - 1)]
        for name, inverse in ("value", False), ("inverse", True):
            metrics[name] = microseconds(rounds, factorize, table, occ, self.paired, inverse)[1]
        for name, update in ("ratio", False), ("update", True):
            arrays[name] = [
                microseconds(rounds, move, table, walkers, slots[..., :j], sites[..., :j], update)[1] for j in k
            ]

        (new, _), metrics["chain_new"] = microseconds(
            20, chain, table, neighbors, replace(walkers, inverse=None), keys[1, :20], False
        )
        again, _ = chain(table, neighbors, walkers, keys[1, :20], True)
        if not jnp.array_equal(new.occ, again.occ):
            raise RuntimeError("the two chains differ")
        (last, accepted), time = microseconds(1000, chain, table, neighbors, walkers, keys[1], True)
        exact = begin(last.occ).amplitude
        metrics |= {
            "chain_update": time,
            "accepted": float(accepted.mean()),
            "amplitude_error": float(jnp.max(jnp.abs(last.amplitude / exact - 1))),
            "inverse_error": float(jnp.max(jax.vmap(partial(inverse_error, table))(last))),
            "value_error": float(reference_error(table, walkers, self.paired)),
        }
        return metrics, {"k": k} | arrays


def reference_error(table, walkers, paired: bool) -> float:
    """Largest relative error of four amplitudes against PFAPACK or LAPACK."""
    from pfapack.pfaffian import pfaffian

    table, errors = np.asarray(table), []
    for occ, value in zip(np.sort(walkers.occ[:4]), walkers.amplitude[:4]):
        exact = pfaffian(table[np.ix_(occ, occ)], method="P") if paired else np.linalg.det(table[occ])
        errors.append(abs(value / exact - 1))
    return max(errors)


DEVICES = {"cpu": "CPU core", "P100": "P100", "V100": "V100", "A100": "A100"}
RUNS = {
    device: [
        Walkers(device=device, paired=paired, dtype=dtype, L=L)
        for paired in (False, True)
        for dtype in ("float64", "complex128")
        for L in (4, 8, 16, 24)
    ]
    for device in DEVICES
}


def rounded(frame: pd.DataFrame) -> pd.DataFrame:
    """Three digits of every measured number."""
    return frame.map(lambda x: float(f"{x:.3g}") if isinstance(x, float) else x)


def walkers_table(runs: dict) -> pd.DataFrame:
    table = pd.DataFrame(records(sum(runs.values(), [])))
    table["n"] = table.L**2 // 2
    times = ["value", "inverse", "chain_new", "chain_update"]
    errors = ["accepted", "value_error", "amplitude_error", "inverse_error"]
    return rounded(table[["device", "paired", "dtype", "n", *times, *errors]])


def moves_table(runs: dict) -> pd.DataFrame:
    frames = []
    for run in sum(runs.values(), []):
        c = run.config
        settings = {"device": c.device, "paired": c.paired, "dtype": c.dtype, "n": c.L**2 // 2}
        frames.append(pd.DataFrame(settings | run.load_arrays()))
    return rounded(pd.concat(frames, ignore_index=True))


def draw(walkers: pd.DataFrame, moves: pd.DataFrame):
    """Times of updates and of new factorizations, both with the new inverse, for complex matrices."""
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.9), sharex=True, sharey=True, layout="constrained")
    colors = [plotting.BLUE, plotting.TEAL, plotting.GOLD, plotting.RUST]
    for column, (device, title) in zip(axes.T, DEVICES.items()):
        column[0].set_title(title)
        column[1].set_xlabel("$k/n$")
        for ax, paired in zip(column, (False, True)):
            where = "device == @device and paired == @paired and dtype == 'complex128'"
            full = walkers.query(where).set_index("n").inverse
            for color, (n, some) in zip(colors, moves.query(where).groupby("n")):
                ax.loglog(some.k / n, some["update"], "o-", color=color, markersize=3, label=f"$n={n}$")
                ax.axhline(full[n], color=color, linestyle="--", linewidth=0.8)
            ax.set_xlim(0.0025, 0.7)
            ax.xaxis.set_minor_formatter(NullFormatter())
    for ax, name in zip(axes[:, 0], ("determinant", "Pfaffian")):
        ax.set_ylabel(f"{name}\ntime per walker (µs)")
    axes[0, -1].legend(fontsize=6, handlelength=1.5, loc="upper left")
    return fig


FILES = {"walkers.csv": (RUNS, walkers_table), "moves.csv": (RUNS, moves_table)}
FIGURES = {"moves": (draw, "walkers.csv", "moves.csv")}


def main(options: SweepOptions) -> None:
    plot = partial(draw_figures, FIGURES, DATA, HERE / "{}.pdf", HERE / "{}.webp")
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
