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

from pathlib import Path
from time import perf_counter
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.dynamics import record_steps
from gaussianx.experiment import Config, Run, run_cli, sweep, write_arrays, write_rows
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


def momenta(point: Point) -> np.ndarray:
    """Momenta $2\\pi k/N$ with $k = 0, \\dots, N/2$, or the pair of Fig. 10(b)."""
    if point.modes == "pair":
        return np.array([np.pi / 4, np.pi / 2])
    return 2 * np.pi * np.arange(point.N // 2 + 1) / point.N


def frequencies(point: Point) -> jax.Array:
    return gc.dispersion(point.theta, jnp.pi * jnp.arange(1, point.R + 1) / (point.R + 1))


@jax.jit
def script_channel(
    theta: float, g: float, Deltas: jax.Array, times: jax.Array, q: jax.Array, kappa: float
) -> lindblad.GaussianChannel:
    """Channel of the cycles of `times`, shape `(L,)`, with noise on the chain only, before each cycle."""
    E, U = eigh(gc.bloch_hamiltonian(theta, g, Deltas, q))
    vacuum = jnp.diag(jnp.array([1.0, 0.0], dtype=U.dtype))

    def cycle(done, inputs):
        r, t = inputs
        noisy = done.then(lindblad.depolarizing_channel(kappa * t, 1))
        return noisy.then(lindblad.spectral_channel(E[r], U[r], t).reset([gc.SYSTEM], vacuum))

    eye = jnp.broadcast_to(jnp.eye(2, dtype=U.dtype), (len(q), 2, 2))
    inputs = (jnp.arange(len(times))[None] % len(Deltas), times[None])
    return record_steps(cycle, lindblad.GaussianChannel(eye, jnp.zeros_like(eye)), inputs, lambda _: ())[0]


def compute(point: Point, _run: Run):
    start = perf_counter()
    with jax.enable_x64():
        q, Deltas = momenta(point), frequencies(point)
        size = max(1, BLOCKS // point.R)
        shape = (point.L, point.R)
        first_pass, steady, rate, residual = [], [], [], []
        for seed in range(point.seeds):
            uniform = 2 * jax.random.uniform(jax.random.key(seed), shape) if point.random else jnp.ones(shape)
            for i in range(0, len(q), size):
                k = jnp.asarray(q[i : i + size])
                times = point.t * uniform
                if point.script:
                    channel = script_channel(point.theta, point.g, Deltas, times.reshape(-1)[: point.L], k, point.kappa)
                else:
                    channel = gc.cooling_channel(point.theta, point.g, Deltas, times, k, point.kappa)
                Gamma, decay = channel.steady_state(), channel.decay_rate()
                # The error of the steady state is about the residual divided by the decay per repetition.
                change = jnp.linalg.norm(channel(Gamma) - Gamma, axis=(-2, -1)) / -jnp.expm1(-decay)
                first_pass.append(gc.energy(point.theta, k, channel(gc.highest_state(point.theta, k))))
                steady.append(gc.energy(point.theta, k, Gamma))
                rate.append(decay / (point.L if point.script else point.L * point.R))
                residual.append(change)
        final, E, rate, residual = (
            np.concatenate(x).reshape(point.seeds, -1) for x in (first_pass, steady, rate, residual)
        )
        eps = np.asarray(gc.dispersion(point.theta, jnp.asarray(q)))
    # The modes 0 and N/2 have no partner, so they count half.
    weight = np.full(len(q), 1.0 if point.modes == "all" else np.nan)
    weight[[0, -1]] *= 0.5
    e = (weight * (E + eps)).sum(1) / (weight * eps).sum()
    slowest = rate.min(1)
    metrics = {
        "e": e.tolist(),
        # The rate is not resolved where one pass already contracts below the smallest double.
        "alpha": [float(x) if np.isfinite(x) else None for x in slowest],
        "residual": float(residual.max()),
        "converged": bool(residual.max() < 1e-6),
        "seconds": perf_counter() - start,
    }
    return metrics, {"q": q, "epsilon": eps, "E": E, "alpha": rate, "E_first_pass": final}


def collect(root: Path) -> None:
    """Write `totals.csv`, `modes.nc` (200 sites) and `pairs.csv` (Fig. 10b)."""
    import xarray as xr

    totals, pairs, sets = [], [], []
    for figure, points in grid().items():
        for index, point in enumerate(points):
            run = Run.of(point, root)
            m, a = run.metrics, run.load_arrays()
            head = {"figure": figure, "index": index} | {
                x: getattr(point, x) for x in ("theta", "N", "R", "g", "t", "kappa", "L")
            }
            state = {"residual": f"{m['residual']:.1e}", "converged": m["converged"]}
            for seed in range(point.seeds):
                if point.modes == "all":
                    totals.append(head | {"seed": seed, "e": f"{m['e'][seed]:.6g}",
                                          "alpha": "" if m["alpha"][seed] is None else f"{m['alpha'][seed]:.6g}"} | state)
                else:
                    e = a["E"][seed] / a["epsilon"] + 1
                    pairs.append(head | {"seed": seed, "e_N8": f"{e[0]:.6g}", "e_N4": f"{e[1]:.6g}"} | state)
            if figure in ("3", "3-scripts", "4", "7", "8", "11", "11-scripts", "12", "12-scripts"):
                pad = np.full((20 - point.seeds, len(a["q"])), np.nan)
                fields = {x: (("run", "seed", "k"), np.concatenate([a[x], pad])[None].astype(np.float32))
                          for x in ("E", "alpha", "E_first_pass")}
                sets.append(xr.Dataset(
                    fields, coords={"k": np.arange(101), "seed": np.arange(20), "run": [f"{figure}/{index}"]},
                ))
    modes = xr.concat(sets, "run")
    modes["E"].attrs = {"long_name": "steady-state energy of the modes k and -k", "units": "1"}
    modes["alpha"].attrs = {"long_name": "decay rate per elementary cycle", "units": "1"}
    modes["E_first_pass"].attrs = {"long_name": "energy after one pass of L R cycles from the highest state", "units": "1"}
    write_rows(DATA / "totals.csv", totals)
    write_rows(DATA / "pairs.csv", pairs)
    write_arrays(DATA / "modes.nc", modes)
    unconverged = [r for r in totals + pairs if not r["converged"]]
    print(f"{len(totals)} totals, {len(pairs)} pairs, {len(unconverged)} rows above the residual tolerance")


class Options(Config):
    stage: Literal["run", "collect"] = "run"
    figures: tuple[str, ...] = ()
    root: Path = Path("runs/gaussian_cooling")
    shard: tuple[int, int] | None = None
    workers: int = 1


def main(options: Options) -> None:
    if options.stage == "collect":
        return collect(options.root)
    points = [p for name, row in grid().items() if not options.figures or name in options.figures for p in row]
    done = sweep(points, compute, root=options.root, shard=options.shard, workers=options.workers)
    print(f"{len(done)} points, {sum(r.metrics['seconds'] for r in done):.0f} s of computation")


if __name__ == "__main__":
    run_cli(Options, main)
