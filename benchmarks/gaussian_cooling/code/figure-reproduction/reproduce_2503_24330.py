#!/usr/bin/env python3
r"""Multifrequency cooling of a fermion chain, Figs. 3 to 12 (Sec. V) of arXiv:2503.24330v2.

Every panel uses the same protocol: $L$ sweeps over $R$ bath frequencies $\Delta_r=\epsilon(\pi r/(R+1))$
with cycle times drawn uniformly from $[0, 2t]$. The paper does not publish its random times, so each
point is computed for several independent draws, whose spread shows what a single draw can decide.

The frequencies are used in turn with increasing $k_r$, so that each sweep runs from the top of the band to the
bottom. The grids `3-scripts`, `11-scripts` and `12-scripts` use the settings in the authors' scripts, which differ from
the captions or the text. `10a-scripts` and `11-coupling` test two more of these settings, the number of cycles in
Fig. 10 and the coupling in Fig. 11.

Run from the repository root::

    python benchmarks/gaussian_cooling/code/figure-reproduction/reproduce_2503_24330.py --stage run --workers 8
    python benchmarks/gaussian_cooling/code/figure-reproduction/reproduce_2503_24330.py --stage run --shard 0 48   # one of 48 jobs
    python benchmarks/gaussian_cooling/code/figure-reproduction/reproduce_2503_24330.py --stage collect            # write data/2503_24330/
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from gaussianx.experiment import Config, Run, SweepOptions, make_files, run_cli
from gaussianx.gaussian import lindblad
from gaussianx.geometry import eigh
from gaussianx.models import gaussian_cooling as gc

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/2503_24330"
THIRD = float(np.pi / 3)
# Momentum blocks (frequencies times modes) diagonalized at once, about 50 MB.
BLOCKS = 200_000


class Point(Config):
    """One protocol. `modes="pair"` keeps only the momenta N/8 and N/4.

    `script=True` is the protocol in the authors' scripts for Figs. 10 and 12: `L` is the total number of cycles, so that the
    last sweep can be incomplete, and the noise acts on the chain before each cycle but not on the bath.
    """

    g: float
    t: float
    theta: float = THIRD
    N: int = 200
    R: int = 1
    kappa: float = 0.0
    L: int = 100
    random: bool = True
    modes: Literal["all", "pair"] = "all"
    seeds: int = 20
    script: bool = False

    @property
    def slug(self) -> str:
        return f"cool-N{self.N}-R{self.R}-g{self.g:g}-t{self.t:g}-k{self.kappa:g}"

    @property
    def momenta(self) -> np.ndarray:
        r"""Momenta $2\pi k/N$ with $k = 0, \dots, N/2$, or the pair of Fig. 10(b)."""
        if self.modes == "pair":
            return np.array([np.pi / 4, np.pi / 2])
        return gc.half_momenta(self.N)[0]

    @property
    def frequencies(self) -> jax.Array:
        return gc.dispersion(self.theta, jnp.pi * jnp.arange(1, self.R + 1) / (self.R + 1))

    def cycle_times(self, seed: int) -> jax.Array:
        """Times of one draw, shape `(L, R)`: random between 0 and `2 t`, or all equal to `t`."""
        shape = (self.L, self.R)
        return self.t * (2 * jax.random.uniform(jax.random.key(seed), shape) if self.random else jnp.ones(shape))

    def solve(self, times: jax.Array, q: jax.Array) -> dict[str, jax.Array]:
        """Steady state of the modes with the momenta `q`, its rate per cycle and the energy after the first pass."""
        if self.script:
            channel = script_channel(self.theta, self.g, self.frequencies, times.reshape(-1)[: self.L], q, self.kappa)
        else:
            channel = gc.cooling_channel(self.theta, self.g, self.frequencies, times, q, self.kappa)
        Gamma, decay = channel.steady_state(), channel.decay_rate()
        return {
            "E": gc.energy(self.theta, q, Gamma),
            "alpha": decay / (self.L if self.script else self.L * self.R),
            "E_first_pass": gc.energy(self.theta, q, channel(gc.highest_state(self.theta, q))),
            # The error of the steady state is about the change in one more pass divided by the decay per pass.
            "residual": jnp.linalg.norm(channel(Gamma) - Gamma, axis=(-2, -1)) / -jnp.expm1(-decay),
        }

    def compute(self, run: Run):
        q, size = self.momenta, max(1, BLOCKS // self.R)
        blocks = [jnp.asarray(q[i : i + size]) for i in range(0, len(q), size)]
        parts = [self.solve(times, k) for times in map(self.cycle_times, range(self.seeds)) for k in blocks]
        draws = {name: np.concatenate([part[name] for part in parts]).reshape(self.seeds, -1) for name in parts[0]}
        eps, residual = np.asarray(gc.dispersion(self.theta, jnp.asarray(q))), draws.pop("residual").max()
        # The modes 0 and N/2 have no partner, so they count half.
        weight = gc.half_momenta(self.N)[1] / 2 if self.modes == "all" else np.full(len(q), np.nan)
        metrics = {
            "e": ((weight * (draws["E"] + eps)).sum(1) / (weight * eps).sum()).tolist(),
            # The rate is not resolved where one pass already contracts below the smallest double.
            "alpha": [float(x) if np.isfinite(x) else None for x in draws["alpha"].min(1)],
            "residual": float(residual),
            "converged": bool(residual < 1e-6),
        }
        return metrics, {"q": q, "epsilon": eps, **draws}


# Theta of Figs. 5 and 6: 53 points in steps of 0.03, read from the published abscissae.
THETAS = [round(0.03 * i, 2) for i in range(53)]
FREQUENCIES = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 150, 200, 250]


def grid() -> dict[str, list[Point]]:
    """Points of each figure, keyed by its number and variant."""
    single = {"g": 1e-4, "t": 20.0}
    noisy = [
        (g, t, kappa)
        for g, t, kappas in (
            (1e-3, 50.0, (0.0, 3e-7, 1e-6)),
            (1e-2, 50.0, (0.0, 3e-5, 1e-4)),
            (1e-1, 10.0, (0.0, 1e-3, 3e-3)),
        )
        for kappa in kappas
    ]

    return {
        "3": [Point(g=0.01, t=10.0, L=n, random=False, seeds=1) for n in (10, 100, 1000)],
        "3-scripts": [Point(g=0.01, t=20.0, L=n, random=False, seeds=1) for n in (10, 100, 1000)],
        "4": [Point(**single)],
        "5": [Point(**single, theta=x) for x in THETAS],
        "6": [Point(g=g, t=20.0, theta=x) for g in (1e-3, 1e-2, 1e-1) for x in THETAS],
        "7": [Point(g=1e-4, t=50.0, R=3)],
        "8": [Point(g=1e-4, t=t, R=9) for t in (50.0, 200.0)],
        "9": [Point(g=g, t=50.0, N=1000, R=R, seeds=5) for g in (1e-1, 1e-2, 1e-3) for R in FREQUENCIES],
        "10a": [
            Point(g=g, t=t, N=N, R=N // 5, seeds=2)
            for g, t in ((1e-2, 10.0), (1e-2, 20.0), (1e-3, 20.0), (1e-3, 50.0), (1e-3, 200.0))
            for N in range(100, 5000, 200)
        ],
        "10a-scripts": [
            Point(g=g, t=t, N=N, R=N // 5, L=max(100, N // 5), seeds=4, script=True)
            for g, t in ((1e-2, 10.0), (1e-2, 20.0), (1e-3, 20.0), (1e-3, 50.0), (1e-3, 200.0))
            for N in (300, 900, 1900)
        ],
        "10b": [
            Point(g=g, t=0.025 / g, N=N, R=N // 5, modes="pair", seeds=3)
            for g in (1e-2, 5e-3, 1e-3) for N in range(100, 100_101, 5000)
        ],
        "11": [Point(**single, kappa=x * 1e-8) for x in (0.0, 0.03, 0.1, 0.3, 1.0)],
        "11-scripts": [Point(g=1e-4, t=50.0, kappa=x * 1e-8) for x in (0.0, 0.1, 0.3, 1.0)],
        "11-coupling": [Point(g=1e-2, t=50.0, kappa=x * 1e-4) for x in (0.0, 0.1, 0.3, 1.0)],
        "12": [Point(g=g, t=t, R=R, kappa=kappa) for g, t, kappa in noisy for R in (1, 11, 21)],
        "12-scripts": [Point(g=g, t=t, R=R, kappa=kappa, script=True) for g, t, kappa in noisy for R in (1, 11, 21)],
    }


@jax.jit
def script_channel(
    theta: float, g: float, Deltas: jax.Array, times: jax.Array, q: jax.Array, kappa: float
) -> lindblad.GaussianChannel:
    """Channel of the cycles of `times`, shape `(L,)`, with noise on the chain only, before each cycle."""
    E, U = eigh(gc.bloch_hamiltonian(theta, g, Deltas, q))
    vacuum = gc.bath_covariance(0.0).astype(U.dtype)

    def cycle(step):
        r, t = step
        noise = lindblad.depolarizing_channel(kappa * t, 1)
        return noise.then(lindblad.spectral_channel(E[r], U[r], t).reset([gc.SYSTEM], vacuum))

    return lindblad.compose(cycle, (jnp.arange(len(times)) % len(Deltas), times))


def totals(run: Run) -> Iterator[dict[str, str]]:
    """Relative energy of the chain and slowest rate per cycle in every draw."""
    for e, alpha in zip(run.metrics["e"], run.metrics["alpha"]):
        yield {"e": f"{e:.6g}", "alpha": "" if alpha is None else f"{alpha:.6g}"}


def pairs(run: Run) -> Iterator[dict[str, str]]:
    """Relative energies of the modes N/8 and N/4 in every draw."""
    a = run.load_arrays()
    for e in a["E"] / a["epsilon"] + 1:
        yield {"e_N8": f"{e[0]:.6g}", "e_N4": f"{e[1]:.6g}"}


def table(columns: Callable[[Run], Iterator[dict[str, str]]]) -> Callable[[dict[str, list[Run]]], Iterator[dict]]:
    """The function that writes `columns` of every draw beside the settings and the accuracy of its point."""

    def rows(figures: dict[str, list[Run]]) -> Iterator[dict]:
        for figure, runs in figures.items():
            for index, run in enumerate(runs):
                settings = {name: getattr(run.config, name) for name in ("theta", "N", "R", "g", "t", "kappa", "L")}
                accuracy = {"residual": f"{run.metrics['residual']:.1e}", "converged": run.metrics["converged"]}
                for seed, values in enumerate(columns(run)):
                    yield {"figure": figure, "index": index, **settings, "seed": seed, **values, **accuracy}

    return rows


def modes(figures: dict[str, list[Run]]) -> xr.Dataset:
    """Results for every mode of the chains of 200 sites. Points with fewer than 20 draws are filled up with NaN."""
    results = {f"{figure}/{i}": run.load_arrays() for figure, runs in figures.items() for i, run in enumerate(runs)}

    def draws(name, long_name):
        values = np.full((len(results), 20, 101), np.nan, np.float32)
        for row, arrays in zip(values, results.values()):
            row[: len(arrays[name])] = arrays[name]
        return ("run", "seed", "k"), values, {"long_name": long_name, "units": "1"}

    return xr.Dataset(
        {
            "E": draws("E", "steady-state energy of the modes k and -k"),
            "alpha": draws("alpha", "decay rate per elementary cycle"),
            "E_first_pass": draws("E_first_pass", "energy after one pass of L R cycles from the highest state"),
        },
        {"k": np.arange(101), "seed": np.arange(20), "run": list(results)},
    )


def files() -> dict[str, tuple]:
    """For every file of `data/2503_24330/` its runs and the function that evaluates them."""
    points = grid()
    chains_of_200 = ("3", "3-scripts", "4", "7", "8", "11", "11-scripts", "12", "12-scripts")
    return {
        "totals.csv": ({figure: points[figure] for figure in points if figure != "10b"}, table(totals)),
        "modes.nc": ({figure: points[figure] for figure in chains_of_200}, modes),
        "pairs.csv": ({"10b": points["10b"]}, table(pairs)),
    }


def main(options: SweepOptions) -> None:
    make_files(files(), DATA, options, root=HERE / "runs")


if __name__ == "__main__":
    run_cli(SweepOptions, main)
