#!/usr/bin/env python3
r"""Adiabatic preparation, QAOA and optimized cooling with noise: Figs. 1, 2, 4, 5, 6 and 11 of arXiv:2606.20551v1.

The unitary protocols act on the covariance of every pair of momenta with `lindblad.driven_channel`. Depolarizing
noise commutes with them and multiplies $1-e$ by $e^{-2\kappa T}$, where $T$ is the total time. Optimized cooling
repeats two cycles with their own couplings, frequency and time. As in arXiv:2503.24330 its energy is the one at weak
coupling, with the largest coupling of each cycle equal to $g$. The paper states neither this formula nor $g$; the
published surface of Fig. 6 has the shape that they give. `ExactCooling` minimizes the energy of the exact steady state
instead. It needs an upper bound on the couplings, because without one the best cycles become ever shorter and stronger.
The multifrequency cooling of Figs. 1 and 4 is in `reproduce_2606_20551.py`.

Run from the repository root::

    python benchmarks/gaussian_cooling/code/figure-reproduction/reproduce_2606_20551_circuits.py --stage run --workers 8
    python benchmarks/gaussian_cooling/code/figure-reproduction/reproduce_2606_20551_circuits.py --stage collect
"""

from copy import replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from gaussianx.experiment import Config, Run, run_cli, sweep, write_arrays, write_rows
from gaussianx.gaussian import lindblad
from gaussianx.minimizers import lbfgs, over_starts
from gaussianx.models import gaussian_cooling as gc

from reproduce_2503_24330_variational import random_starts, split

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/2606_20551"
PRODUCT = float(np.pi / 2)  # theta of the initial product state
G = 0.1  # coupling of the optimized cooling, the value of arXiv:2503.24330
BOUND = 0.3  # largest coupling in the minimization of the exact energy, chosen to give the published order of magnitude
STEP = 0.1  # longest time step of the ramp
THETAS = [float(x) for x in np.pi * np.linspace(0.01, 0.49, 25)]
KAPPAS = [float(x) for x in np.logspace(-5, -2, 13)]
DEVIATIONS = (0.0, 0.02, 0.05)


class Ramp(Config):
    """Noiseless energy after the linear ramp from pi/2 to `theta`, for all total times of a grid."""

    theta: float
    N: int
    times: Literal["integer", "geometric"] = "geometric"

    @property
    def slug(self) -> str:
        return f"ramp-{self.times}-N{self.N}-theta{self.theta:.3f}"


class Variational(Config):
    """Best energy of one protocol with `parameters` free parameters, and its mean under random deviations."""

    protocol: Literal["cooling", "qaoa"]
    parameters: int
    theta: float
    kappa: float
    N: int = 20
    starts: int = 128
    realizations: int = 100

    @property
    def slug(self) -> str:
        return f"{self.protocol}{self.parameters}-theta{self.theta:.3f}-k{self.kappa:.2g}"


class ExactCooling(Variational):
    """The same for the exact steady state of cooling, with all couplings between `-bound` and `bound`."""

    bound: float = BOUND

    @property
    def slug(self) -> str:
        return f"{super().slug}-g{self.bound:g}"


def grid() -> dict[str, list]:
    out = {
        "4": [Ramp(theta=float(np.pi / n), N=100) for n in (3, 6, 8, 10)],
        "5": [Ramp(theta=float(np.pi / 10), N=N) for N in (20, 50, 100, 1000)],
        "11": [Ramp(theta=float(np.pi / n), N=20, times="integer") for n in (8, 3)],
    }
    for figure, parameters in (("2-12", 12), ("2-20", 20)):  # Fig. 6 shows the data of Fig. 2(d)
        out[figure] = [Variational(protocol=p, parameters=parameters, theta=th, kappa=k)
                       for p in ("cooling", "qaoa") for th in THETAS for k in KAPPAS]
        out[f"exact-{parameters}"] = [ExactCooling(protocol="cooling", parameters=parameters, theta=th, kappa=k)
                                      for th in (*THETAS, PRODUCT) for k in KAPPAS]
    out["bounds"] = [ExactCooling(protocol="cooling", parameters=n, theta=th, kappa=KAPPAS[-1], bound=b)
                     for n in (12, 20) for th in THETAS[2::5] for b in (0.1, 0.2, 0.3, 0.4, 1.0)]
    return out


def relative_energy(theta, N, Gamma):
    q, count = gc.half_momenta(N)
    return gc.chain_energy(theta, q, count, gc.relative_energy(theta, jnp.asarray(q), Gamma))


@partial(jax.jit, static_argnums=(1, 2))
def ramp(theta, N, steps, T):
    r"""Relative energy after $H(s) = (1-s) H_S(\pi/2) + s H_S(\theta)$ with $s = t/T$."""
    q = jnp.asarray(gc.half_momenta(N)[0])
    first, last = gc.system_hamiltonian(PRODUCT, q), gc.system_hamiltonian(theta, q)
    s = (jnp.arange(steps) + 0.5) / steps
    channel = lindblad.driven_channel(lambda s: (1 - s) * first + s * last, s, T / steps)
    return relative_energy(theta, N, channel(gc.bath_covariance(0.0)))


def ramp_energies(c: Ramp):
    times = np.arange(1.0, 101.0) if c.times == "integer" else np.geomspace(1, 2e4, 120)
    steps = [2 ** max(6, int(np.ceil(np.log2(T / STEP)))) for T in times]
    return {"T": times, "e": np.array([ramp(c.theta, c.N, n, T) for n, T in zip(steps, times)])}


def qaoa_energy(x, theta, N):
    r"""Relative energy without noise, and the total time $\sum_l |\beta_l| + |\gamma_l|$."""
    q = jnp.asarray(gc.half_momenta(N)[0])
    # Each layer evolves with H_M = H_S(pi/2), then with H_P = H_S(0). The first evolution leaves the product state
    # unchanged; the published energies near theta = 0 are those of this order.
    generators = jnp.stack([gc.system_hamiltonian(PRODUCT, q), gc.system_hamiltonian(0.0, q)])
    order = jnp.tile(jnp.arange(2), len(x) // 2)
    channel = lindblad.driven_channel(lambda i: generators[i], order, x)
    return relative_energy(theta, N, channel(gc.bath_covariance(0.0))), jnp.abs(x).sum()


def noisy_qaoa_energy(x, theta, kappa, N):
    """The initial state is mixed: `collect` multiplies 1 - e of the circuit by 1 - e of that state."""
    e, time = qaoa_energy(x, theta, N)
    return 1 - jnp.exp(-2 * kappa * time) * (1 - e)


def weak_cooling_energy(x, theta, kappa, N):
    q, count = (jnp.asarray(v) for v in gc.half_momenta(N))
    cooling = heating = 0.0
    for y in x.reshape(2, -1):
        rungs, Delta, t = split(y)
        rates = gc.cycle_rates(theta, 1.0, Delta, t, q, kappa / G**2, rungs)
        cooling, heating = cooling + rates[0], heating + rates[1]
    return gc.chain_energy(theta, q, count, 2 * heating / (cooling + heating))


def exact_cooling_energy(x, theta, kappa, N):
    """Energy of the exact steady state for the physical parameters `x` of the two cycles."""
    q, channel = jnp.asarray(gc.half_momenta(N)[0]), None
    for y in x.reshape(2, -1):
        # A negative time is a positive one.
        cycle = gc.cooling_channel(theta, 1.0, y[-2:-1], jnp.abs(y[-1:, None]), q, kappa, rungs=y[:-2].reshape(2, -1))
        channel = cycle if channel is None else channel.then(cycle)
    return relative_energy(theta, N, channel.steady_state())


ENERGIES = {"qaoa": noisy_qaoa_energy, "cooling": weak_cooling_energy, "exact": exact_cooling_energy}


def bounded(x, bound):
    """Physical parameters of the two cycles from free variables, with all couplings between `-bound` and `bound`."""
    cycles = x.reshape(2, -1)
    return cycles.at[:, :-2].set(bound * jnp.sin(cycles[:, :-2])).ravel()


def at_coupling_g(x):
    """Physical parameters of the two cycles from the free variables of `weak_cooling_energy`."""
    cycles = [split(y) for y in x.reshape(2, -1)]
    return jnp.concatenate([jnp.concatenate([G * rungs.ravel(), jnp.ravel(Delta), jnp.ravel(t)]) for rungs, Delta, t in cycles])


def starting_points(c: Variational):
    rng = np.random.default_rng((c.parameters, c.protocol == "qaoa"))
    if c.protocol == "qaoa":
        return rng.uniform(0, 1.5, (c.starts, c.parameters))
    couplings = c.parameters // 2 - 2
    if not isinstance(c, ExactCooling):
        return np.concatenate([random_starts(rng, c.starts, couplings) for _ in range(2)], axis=1)
    low, high = [-np.pi / 2] * couplings + [0.3, 0.5], [np.pi / 2] * couplings + [1.6, 8.0]
    return rng.uniform(2 * low, 2 * high, (c.starts, c.parameters))


@partial(jax.jit, static_argnums=(0, 1))
def minimize(energy, N, theta, kappa, bound, starts):
    """Minimize from every start. For `energy="exact"` the result holds the physical parameters."""
    physical = partial(bounded, bound=bound) if energy == "exact" else (lambda x: x)

    def loss(x):
        return jnp.log(ENERGIES[energy](physical(x), theta, kappa, N) + 1e-14)

    result = over_starts(lambda x: lbfgs(loss, x, gtol=1e-6, max_steps=500), starts)
    return replace(result, value=jax.vmap(physical)(result.value))


@partial(jax.jit, static_argnums=(1, 2))
def perturbed(x, energy, N, theta, kappa, shifts):
    """Mean energy when every parameter changes by a random relative amount, for all sizes of the deviation."""
    one = partial(ENERGIES[energy], theta=theta, kappa=kappa, N=N)
    return jnp.stack([jax.vmap(lambda u: one(x * (1 + d * u)))(shifts).mean() for d in DEVIATIONS])


def optimize(c: Variational):
    energy, bound = ("exact", c.bound) if isinstance(c, ExactCooling) else (c.protocol, None)
    result = minimize(energy, c.N, c.theta, c.kappa, bound, jnp.asarray(starting_points(c)))
    values = np.where(np.isfinite(result.objective), np.exp(result.objective), np.inf)
    order = np.argsort(values)
    x = np.asarray(result.value)[order]
    shifts = np.random.default_rng(c.parameters).uniform(-1, 1, (c.realizations, c.parameters))
    mean = perturbed(jnp.asarray(x[0]), energy, c.N, c.theta, c.kappa, jnp.asarray(shifts))
    return {"x": x, "value": values[order], "steps": np.asarray(result.steps)[order], "converged": np.asarray(result.converged)[order],
            "mean": np.asarray(mean)}


def compute(c, _run: Run):
    start = perf_counter()
    with jax.enable_x64():
        arrays = ramp_energies(c) if isinstance(c, Ramp) else optimize(c)
    return {"seconds": perf_counter() - start}, arrays


def collect(root: Path) -> None:
    configs = grid()
    rows = []
    for figure in ("4", "5", "11"):
        for c in configs[figure]:
            a = Run.of(c, root).load_arrays()
            rows += [{"figure": figure, "theta": c.theta, "N": c.N, "T": f"{T:.8g}", "e": f"{e:.8g}"} for T, e in zip(a["T"], a["e"])]
    write_rows(DATA / "ramps.csv", rows)
    axes, protocols = ("parameters", "theta", "kappa"), ("cooling", "qaoa", "exact")
    shape = (2, len(THETAS), len(KAPPAS))
    e = {name: np.zeros((*shape, len(DEVIATIONS))) for name in protocols}
    agreeing, converged = np.zeros((3, *shape), int), np.zeros((3, *shape), int)
    x, channel, exact_initial = np.full((3, *shape, 20), np.nan), np.zeros(shape), np.zeros((2, len(KAPPAS)))
    for i, parameters in enumerate(("12", "20")):
        for c in configs[f"2-{parameters}"] + configs[f"exact-{parameters}"]:
            a, name = Run.of(c, root).load_arrays(), "exact" if isinstance(c, ExactCooling) else c.protocol
            if c.theta == PRODUCT:
                exact_initial[i, KAPPAS.index(c.kappa)] = a["value"][0]
                continue
            at, n = (i, THETAS.index(c.theta), KAPPAS.index(c.kappa)), protocols.index(name)
            e[name][at], best = a["mean"], jnp.asarray(a["x"][0])
            if name == "cooling":
                best = at_coupling_g(best)
                channel[at] = exact_cooling_energy(best, c.theta, c.kappa, c.N)
            agreeing[n][at], converged[n][at] = (a["value"] < 1.05 * a["value"][0]).sum(), a["converged"][0]
            x[n][at][: c.parameters] = best
    # QAOA starts from the state cooled near pi/2. At pi/2 all modes have the same energy, so at weak coupling the best
    # cycle time is infinite and the energy zero. The last angle of the grid replaces it.
    initial = e["cooling"][:, -1:, :, :1]
    write_arrays(DATA / "variational.nc", xr.Dataset(
        {"e_cooling": ((*axes, "delta"), e["cooling"]), "e_circuit": ((*axes, "delta"), e["qaoa"]),
         "e_qaoa": ((*axes, "delta"), 1 - (1 - initial) * (1 - e["qaoa"])),
         "e_cooling_channel": (axes, channel), "e_exact": ((*axes, "delta"), e["exact"]), "e_exact_initial": (("parameters", "kappa"), exact_initial),
         "starts_near_best": (("protocol", *axes), agreeing), "converged": (("protocol", *axes), converged),
         "x": (("protocol", *axes, "index"), x)},
        {"parameters": [12, 20], "theta": THETAS, "kappa": KAPPAS, "delta": list(DEVIATIONS), "protocol": list(protocols)},
        {"content": "mean relative energy over 100 random relative deviations up to delta, N = 20; e_cooling at weak coupling with g = 0.1, "
                    "e_cooling_channel the exact energy for the same parameters, e_exact the minimum of the exact energy with couplings up to 0.3; "
                    "x holds the best parameters, for cooling g lambda_j, g mu_j, Delta and t of each cycle, for QAOA beta_l and gamma_l in turn"}))
    write_rows(DATA / "coupling_bounds.csv", [
        {"parameters": c.parameters, "theta": f"{c.theta:.6g}", "kappa": f"{c.kappa:g}", "bound": c.bound,
         "e": f"{Run.of(c, root).load_arrays()['value'][0]:.6g}"} for c in configs["bounds"]])
    print(f"{len(rows)} ramps")


class Options(Config):
    stage: Literal["run", "collect"] = "run"
    figures: tuple[str, ...] = ()
    root: Path = Path("runs/noisy_circuits")
    shard: tuple[int, int] | None = None
    workers: int = 1


def main(options: Options) -> None:
    if options.stage == "collect":
        with jax.enable_x64():
            return collect(options.root)
    points = [c for name, row in grid().items() if not options.figures or name in options.figures for c in row]
    done = sweep(points, compute, root=options.root, shard=options.shard, workers=options.workers)
    print(f"{len(done)} runs, {sum(r.metrics['seconds'] for r in done):.0f} s of computation")


if __name__ == "__main__":
    run_cli(Options, main)
