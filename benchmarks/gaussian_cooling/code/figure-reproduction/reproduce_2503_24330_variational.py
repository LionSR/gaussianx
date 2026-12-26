#!/usr/bin/env python3
r"""Optimized cooling and dissipative state preparation (DSP): Figs. 2 and 13 to 23 of arXiv:2503.24330v2.

One cycle with fixed $\Delta$ and $t$ is repeated to its steady state. The couplings $\lambda_j, \mu_j$ to
$m = 2\,nn + 1$ bath cells, $\Delta$ and $t$ minimize the relative energy at weak coupling (`gc.cycle_rates`),
at one $\theta$ or averaged over a phase. L-BFGS starts from many random points, and all distinct minima are kept
in the run folder. The energies of the optima are also calculated with the exact channel at finite $g$.

Run from the repository root::

    python benchmarks/gaussian_cooling/code/figure-reproduction/reproduce_2503_24330_variational.py --stage run --workers 8
    python benchmarks/gaussian_cooling/code/figure-reproduction/reproduce_2503_24330_variational.py --stage collect
"""

from collections.abc import Iterator
from functools import cache, partial
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from gaussianx.dynamics import record_steps
from gaussianx.experiment import Config, Run, SweepOptions, make_files, replace, run_cli
from gaussianx.minimizers import lbfgs, over_starts
from gaussianx.models import gaussian_cooling as gc

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/2503_24330"
QUARTER = float(np.pi / 4)
ANGLES = 51  # values of theta per phase, as in the published curves
ENVIRONMENT_GAP = 1e-5  # Delta_E / Delta of Figs. 21 and 22
# Fig. 18 and its caption need four times the noise rate of the caption in Eq. 19.
NOISE_FACTOR = 4.0
# lambda_0, mu_0, Delta and t that give the curves of Fig. 13 (fitted, residual 1e-4); the paper does not state them.
PUBLISHED_13 = (1.0, 0.0, 0.9908, 3.27)
# Where a mode is neither cooled nor heated, its energy at weak coupling is 0/0 and can take any value. `minima`
# skips those in which the two rates of some mode of nonzero energy add up to less than this multiple of g^2 per cycle.
SLOWEST = 1e-3
# Table I, (nn, phase): Delta, t, lambda_j, mu_j for j in increasing order.
TABLE = {
    (0.0, 1): (0.925, 3.05, [1.0], [1.0]), (0.0, 2): (0.744, 3.33, [1.0], [0.0]),
    (0.5, 1): (0.688, 3.67, [1.0, 1.0], [0.53, -0.53]), (0.5, 2): (0.793, 3.12, [1.0, 0.34], [0.03, 0.14]),
    (1.0, 1): (0.693, 3.70, [0.01, 1.0, 0.97], [0.05, 0.47, -0.51]),
    (1.0, 2): (0.700, 3.71, [0.27, 1.0, 0.27], [-0.15, 0.0, 0.15]),
}


class Optimum(Config):
    """One minimization. `phase` 0 optimizes at the single angle `theta`, 1 and 2 average over a phase."""

    protocol: Literal["cooling", "dsp"]
    nn: float
    phase: int = 0
    theta: float = 0.0
    N: int = 20
    kappa: float = 0.0  # kappa / g^2 of the depolarizing noise
    environment: float = 0.0  # kappa' / g of the finite environment
    start: Literal["random", "table"] = "random"
    starts: int = 1024
    longest: float = 16.0  # largest cycle time of the starting points

    @property
    def slug(self) -> str:
        where = f"theta{self.theta:.3f}" if self.phase == 0 else f"phase{self.phase}"
        return f"{self.protocol}-nn{self.nn:g}-{where}-k{self.kappa:g}-e{self.environment:g}-{self.start}"

    @property
    def angles(self) -> np.ndarray:
        """`theta`, or the angles of the phase."""
        return np.array([self.theta]) if self.phase == 0 else QUARTER * (self.phase - 1 + np.linspace(0, 1, ANGLES))

    def compute(self, run: Run):
        # The loss reads the angles from `thetas`. Without `theta` in the static argument, all angles share one program.
        result = minimize(replace(self, theta=0.0), jnp.asarray(starting_points(self)), self.angles)
        values = np.asarray(jax.vmap(lambda x: curve(x, self, self.angles).mean())(result.value))
        order = np.argsort(np.where(np.isfinite(values), values, np.inf))
        x = np.asarray(result.value)[order]
        return {"e": float(values[order[0]])}, {
            "x": x, "value": values[order], "converged": np.asarray(result.converged)[order], "theta": self.angles,
            "e": np.asarray(curve(x[0], self, self.angles)),
        }


def grid() -> dict[str, list[Optimum]]:
    """Optimizations of each figure and of Table I."""
    cooling, dsp = (partial(Optimum, protocol=protocol) for protocol in ("cooling", "dsp"))
    chain = partial(cooling, nn=0, theta=float(np.pi / 3), N=200)

    def at_single_angles(protocol):
        return [protocol(nn=nn, theta=float(x)) for nn in (0, 1, 2) for x in np.linspace(0, np.pi / 2, 41)]

    def averaged(protocol):
        return [protocol(nn=nn, phase=phase) for nn in (0.0, 0.5, 1.0, 1.5, 2.0) for phase in (1, 2)]

    def with_environment(protocol):
        return [protocol(nn=1, phase=phase, environment=x) for x in (0.01, 0.04, 0.10) for phase in (1, 2)]

    return {
        "13": [chain()],
        "14": at_single_angles(cooling),
        "15": at_single_angles(dsp),
        "16": averaged(cooling),
        "17": averaged(dsp),
        "table": [cooling(nn=nn, phase=phase, start="table", starts=1) for nn, phase in TABLE],
        "18": [chain(kappa=NOISE_FACTOR * x) for x in (0.01, 0.03, 0.1, 0.3)],
        "19": [cooling(nn=2, theta=1.0)],
        "20": [dsp(nn=2, theta=1.0)],
        "21": with_environment(dsp),
        "22": with_environment(cooling),
    }


def split(x):
    """Couplings with the largest one normalized to 1, bath frequency and cycle time."""
    rungs = x[:-2].reshape(2, -1)
    # A negative time is a positive one. Without the absolute value the noise would amplify.
    return rungs / jnp.abs(rungs).max(), x[-2], jnp.abs(x[-1])


def mode_energies(x, theta, q, system, kappa=0.0, environment=None):
    r"""Relative energy $e_k$ at weak coupling. `environment` holds $(\kappa'/g, \Delta_E/\Delta, p_E)$ of Appendix H."""
    rungs, Delta, t = split(x)
    cooling, heating = gc.cycle_rates(theta, 1.0, Delta, t, q, kappa, rungs, system)
    if environment is not None:
        strength, gap, p = environment
        # The environment is a second bath with the coupling lambda_0 = 1, mu_0 = 0 and occupation (1 - p) / 2.
        down, up = gc.cycle_rates(theta, strength, gap * Delta, t, q, 0.0, jnp.array([[1.0], [0.0]]), system)
        cooling, heating = cooling + (1 + p) / 2 * down + (1 - p) / 2 * up, heating + (1 + p) / 2 * up + (1 - p) / 2 * down
    return 2 * heating / (cooling + heating)


def energy(x, theta, N, system, **noise):
    q, count = (jnp.asarray(v) for v in gc.half_momenta(N))
    return gc.chain_energy(theta, q, count, mode_energies(x, theta, q, system, **noise))


def exact_channel(x, theta, N, g, kappa=0.0):
    r"""One cooling cycle without expansion in $g$. `kappa` is $\kappa/g^2$."""
    rungs, Delta, t = split(x)
    q = jnp.asarray(gc.half_momenta(N)[0])
    return gc.cooling_channel(theta, g, Delta[None], t[None, None], q, kappa * g**2, None, rungs)


def system_factor(c: Optimum) -> float:
    return 1.0 if c.protocol == "cooling" else 0.0


def curve(x, c: Optimum, thetas):
    noise = {"kappa": c.kappa, "environment": (c.environment, ENVIRONMENT_GAP, 1.0) if c.environment else None}
    return jax.vmap(lambda th: energy(x, th, c.N, system_factor(c), **noise))(jnp.asarray(thetas))


def random_starts(rng, starts, couplings, longest=8.0):
    """Random couplings, bath frequency and time of one cycle, one row per start."""
    return np.concatenate([rng.uniform(-1, 1, (starts, couplings)), rng.uniform(0.3, 1.6, (starts, 1)),
                           rng.uniform(2, longest, (starts, 1))], axis=1)


def starting_points(c: Optimum):
    m = round(2 * c.nn) + 1
    if c.start == "table":
        Delta, t, lam, mu = TABLE[c.nn, c.phase]
        # The printed times are half of t, and the printed mu of the first phase has the opposite sign.
        return np.array([[*lam, *(np.array(mu) * (-1) ** c.phase), Delta, 2 * t]])
    return random_starts(np.random.default_rng((m, c.phase, round(1e4 * c.theta))), c.starts, 2 * m, c.longest)


@partial(jax.jit, static_argnums=0)
def minimize(c: Optimum, starts, thetas):
    def loss(x):
        mean = curve(x, c, thetas).mean()
        # The energies at single angles span many decades.
        return jnp.log(mean + 1e-14) if c.phase == 0 else mean

    return over_starts(lambda x: lbfgs(loss, x, gtol=1e-8, max_steps=400), starts)


@partial(jax.jit, static_argnums=1)
def slowest_rates(xs, c: Optimum, thetas):
    r"""Smallest $(\gamma^c_k + \gamma^h_k)/g^2$ of all modes of nonzero energy and all angles, for every row of `xs`."""
    q = jnp.asarray(gc.half_momenta(c.N)[0])

    def rates(x, theta):
        rungs, Delta, t = split(x)
        total = sum(gc.cycle_rates(theta, 1.0, Delta, t, q, c.kappa, rungs, system_factor(c)))
        return jnp.where(gc.dispersion(theta, q) > 1e-6, total, jnp.inf)

    return jax.vmap(lambda x: jax.vmap(lambda th: rates(x, th))(thetas).min())(xs)


@cache
def minima(run: Run) -> tuple[jax.Array, np.ndarray, np.ndarray]:
    """Parameters, energies and convergence flags of the minima that `SLOWEST` accepts, from the lowest on."""
    c, a = run.config, run.load_arrays()
    rates = slowest_rates(jnp.asarray(a["x"]), replace(c, theta=0.0), jnp.asarray(c.angles))
    accepted = np.asarray(rates) > SLOWEST
    return jnp.asarray(a["x"][accepted]), a["value"][accepted], a["converged"][accepted]


def optima(figures: dict[str, list[Run]]) -> Iterator[dict[str, Any]]:
    """The lowest minimum of every optimization."""
    for figure, runs in figures.items():
        for run in runs:
            c, (x, values, converged) = run.config, minima(run)
            rungs, Delta, t = (np.asarray(v) for v in split(x[0]))
            # The overall sign of the couplings, and that of Delta with the couplings to the pairs, are free. The
            # largest lambda is made positive.
            rungs = rungs * np.sign(rungs[0, np.abs(rungs[0]).argmax()])
            yield {
                "figure": figure, "protocol": c.protocol, "nn": c.nn, "phase": c.phase,
                "theta": f"{c.theta:.6g}" if c.phase == 0 else "",
                "kappa_over_g2": f"{c.kappa:g}", "environment_over_g": c.environment, "start": c.start,
                "e": f"{values[0]:.6g}",
                "starts_at_minimum": int((values < values[0] * 1.001 + 1e-13).sum()), "starts": c.starts,
                "converged": bool(converged[0]), "Delta": f"{Delta:.12g}", "t": f"{t:.12g}",
                "lambda": " ".join(f"{v:.12g}" for v in rungs[0]), "mu": " ".join(f"{v:.12g}" for v in rungs[1]),
            }


# The functions of the figures yield the figure, the name, the abscissae and the ordinates of every curve.
type Curve = tuple[str, str, Any, Any]


def product_states() -> Iterator[Curve]:
    """Fig. 2: product states, the best that DSP with local couplings can reach, and the ground state."""
    theta, k = np.linspace(0, np.pi / 2, 101), np.linspace(0, np.pi, 4001)
    epsilon = np.sqrt(np.maximum(1 + np.sin(2 * theta)[:, None] * np.cos(k), 0))
    ground, product = -np.trapezoid(epsilon, k, axis=1) / (2 * np.pi), -np.sin(theta) / 2
    yield "2", "DSP", theta / np.pi, product
    yield "2", "GS", theta / np.pi, ground
    yield "2-inset", "DSP", theta / np.pi, 1 - product / ground


def cycles(run: Run) -> Iterator[Curve]:
    """Fig. 13: energies of the modes after some cycles and in the steady state, exact for g = 0.1."""
    c, q = run.config, jnp.asarray(gc.half_momenta(run.config.N)[0])
    highest, modes, counts = gc.highest_state(c.theta, q), range(len(q)), np.array([5, 10, 40])
    yield "13a", "initial", modes, gc.energy(c.theta, q, highest)
    for figure, x in (("13-optimum", minima(run)[0][0]), ("13", jnp.asarray(PUBLISHED_13))):
        channel = exact_channel(x, c.theta, c.N, 0.1)
        _, energies = record_steps(
            lambda Gamma, _: channel(Gamma), highest, None, partial(gc.energy, c.theta, q),
            counts=np.diff(counts, prepend=0),
        )
        for n, e in zip(counts, energies[1:]):  # the first sample is the initial state
            yield f"{figure}a", f"n{n}", modes, e
        yield f"{figure}b", "steady", modes, gc.relative_energy(c.theta, q, channel.steady_state())


def noisy_modes(run: Run) -> Iterator[Curve]:
    """Fig. 18: energies of the modes and of the chain in the steady state with noise, exact for g = 0.1."""
    c, (q, count) = run.config, (jnp.asarray(v) for v in gc.half_momenta(run.config.N))
    kappa = c.kappa / NOISE_FACTOR
    Gamma = exact_channel(minima(run)[0][0], c.theta, c.N, 0.1, c.kappa).steady_state()
    total = gc.chain_energy(c.theta, q, count, gc.relative_energy(c.theta, q, Gamma))
    yield "18", f"k{kappa:g}", range(len(q)), gc.energy(c.theta, q, Gamma)
    yield "18-total", f"k{kappa:g}", [kappa], [total]


def over_phase(figure: str, name: str, run: Run, **changes) -> Curve:
    """Energy of the lowest minimum of `run` at all angles of its phase, also for a changed noise or size."""
    c = replace(run.config, **changes)
    return figure, f"{name}:phase{c.phase}", c.angles / np.pi, curve(minima(run)[0][0], c, c.angles)


def all_curves(runs: dict[str, list[Run]]) -> Iterator[Curve]:
    """The curves of `variational.csv`, in its order."""
    yield from product_states()
    yield from cycles(*runs["13"])
    for figure in ("14", "15"):
        for nn in (0, 1, 2):
            group = [run for run in runs[figure] if run.config.nn == nn]
            theta = [run.config.theta / np.pi for run in group]
            yield figure, f"nn{nn}", theta, [minima(run)[1][0] for run in group]
    for figure, name in (("16", "16"), ("17", "17"), ("table", "16-table")):
        for run in runs[figure]:
            yield over_phase(name, f"nn{run.config.nn:g}", run)
    for run in runs["18"]:
        yield from noisy_modes(run)

    noiseless = {(run.config.protocol, run.config.phase): run for run in runs["16"] + runs["17"] if run.config.nn == 1}
    for figure in ("21", "22"):
        for run in runs[figure]:
            c, e = run.config, run.config.environment
            yield over_phase(figure, f"reoptimized:e{e:g}", run)
            yield over_phase(figure, f"noiseless:e{e:g}", noiseless[c.protocol, c.phase], environment=e)
    for phase in (1, 2):
        # In DSP every mode energy lies between those with the bath alone and with the environment alone.
        yield over_phase("21", "environment-only", noiseless["dsp", phase], environment=1e8)
    for phase in (1, 2):
        for N in (20, 200, 2000):
            # The caption states nn = 2, but the published curve for N = 20 is that of nn = 1 in Fig. 16.
            yield over_phase("23", f"N{N}", noiseless["cooling", phase], N=N)


def curves(runs: dict[str, list[Run]]) -> Iterator[dict[str, str]]:
    for figure, name, xs, ys in all_curves(runs):
        for x, y in zip(np.asarray(xs), np.asarray(ys)):
            yield {"figure": figure, "curve": name, "x": f"{x:.8g}", "y": f"{y:.6g}"}


def environment(runs: dict[str, list[Run]]) -> xr.Dataset:
    """Figs. 19 and 20: energy against the gap and the polarization of the environment."""
    gaps, p = np.linspace(0.02, 5.9, 148), np.linspace(-1, 1, 41)

    def contour(run):
        c, x = run.config, minima(run)[0][0]

        def point(gap, p):
            return energy(x, c.theta, c.N, system_factor(c), environment=(0.04, gap, p))

        values = jax.vmap(jax.vmap(point, (0, None)), (None, 0))(jnp.asarray(gaps), jnp.asarray(p))
        return ("p", "gap"), np.asarray(values)

    return xr.Dataset(
        {run.config.protocol: contour(run) for run in runs["19"] + runs["20"]},
        {"gap": ("gap", gaps, {"units": "Delta"}), "p": ("p", p)},
        {"content": "relative energy e at theta = 1.0, N = 20, nn = 2, kappa'/g = 0.04"},
    )


def files() -> dict[str, tuple]:
    """For every file of `data/2503_24330/` its runs and the function that evaluates them."""
    configs = grid()
    contours = {figure: configs[figure] for figure in ("19", "20")}
    return {
        "variational.csv": ({figure: configs[figure] for figure in configs if figure not in contours}, curves),
        "optima.csv": (configs, optima),
        "environment.nc": (contours, environment),
    }


def main(options: SweepOptions) -> None:
    make_files(files(), DATA, options, root=HERE / "runs")


if __name__ == "__main__":
    run_cli(SweepOptions, main)
