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

from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from gaussianx.experiment import Config, Run, replace, run_cli, sweep, write_arrays, write_rows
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
# Where a mode is neither cooled nor heated, its energy at weak coupling is 0/0 and can take any value. `collect`
# skips minima in which the sum of the two rates of some mode is below this multiple of g^2 per cycle.
SLOWEST = 1e-3
# Table II, (nn, phase): Delta, t, lambda_j, mu_j for j in increasing order.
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


def grid() -> dict[str, list[Optimum]]:
    third, levels = float(np.pi / 3), (0.01, 0.04, 0.10)
    specific = [float(x) for x in np.linspace(0, np.pi / 2, 41)]
    averaged = (0.0, 0.5, 1.0, 1.5, 2.0)
    out = {"13": [Optimum(protocol="cooling", nn=0, theta=third, N=200)],
           "18": [Optimum(protocol="cooling", nn=0, theta=third, N=200, kappa=NOISE_FACTOR * k) for k in (0.01, 0.03, 0.1, 0.3)],
           "table": [Optimum(protocol="cooling", nn=nn, phase=p, start="table", starts=1) for nn, p in TABLE]}
    for specific_figure, averaged_figure, contour, noisy, protocol in (("14", "16", "19", "22", "cooling"), ("15", "17", "20", "21", "dsp")):
        out[specific_figure] = [Optimum(protocol=protocol, nn=nn, theta=x) for nn in (0, 1, 2) for x in specific]
        out[averaged_figure] = [Optimum(protocol=protocol, nn=nn, phase=p) for nn in averaged for p in (1, 2)]
        out[contour] = [Optimum(protocol=protocol, nn=2, theta=1.0)]
        out[noisy] = [Optimum(protocol=protocol, nn=1, phase=p, environment=e) for e in levels for p in (1, 2)]
    return out


def split(x):
    """Couplings with the largest one normalized to 1, bath frequency and cycle time."""
    rungs = x[:-2].reshape(2, -1)
    # A negative time is a positive one. Without the absolute value the noise would amplify.
    return rungs / jnp.abs(rungs).max(), x[-2], jnp.abs(x[-1])


def mode_energies(x, theta, q, system, kappa=0.0, environment=(0.0, ENVIRONMENT_GAP, 1.0)):
    r"""Relative energy $e_k$ at weak coupling. `environment` is $(\kappa'/g, \Delta_E/\Delta, p_E)$ of Appendix G."""
    rungs, Delta, t = split(x)
    cooling, heating = gc.cycle_rates(theta, 1.0, Delta, t, q, kappa, rungs, system)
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


def angles(c: Optimum):
    return np.array([c.theta]) if c.phase == 0 else QUARTER * (c.phase - 1 + np.linspace(0, 1, ANGLES))


def curve(x, c: Optimum, thetas, N=None):
    noise = {"kappa": c.kappa, "environment": (c.environment, ENVIRONMENT_GAP, 1.0)}
    return jax.vmap(lambda th: energy(x, th, N or c.N, system_factor(c), **noise))(jnp.asarray(thetas))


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


def compute(c: Optimum, _run: Run):
    start = perf_counter()
    with jax.enable_x64():
        thetas = angles(c)
        # The loss reads the angles from `thetas`. Without `theta` in the static argument, all angles share one program.
        result = minimize(replace(c, theta=0.0), jnp.asarray(starting_points(c)), thetas)
        values = np.array([curve(x, c, thetas).mean() for x in result.value])
        order = np.argsort(np.where(np.isfinite(values), values, np.inf))
        x = np.asarray(result.value)[order]
        arrays = {"x": x, "value": values[order], "converged": np.asarray(result.converged)[order], "theta": thetas,
                  "e": np.asarray(curve(x[0], c, thetas))}
    return {"seconds": perf_counter() - start, "e": float(values[order[0]])}, arrays


@partial(jax.jit, static_argnums=1)
def slowest_rates(xs, c: Optimum, thetas):
    r"""Smallest $(\gamma^c_k + \gamma^h_k)/g^2$ of all modes and angles, for every row of `xs`."""
    q = jnp.asarray(gc.half_momenta(c.N)[0])

    def rates(x, theta):
        rungs, Delta, t = split(x)
        return sum(gc.cycle_rates(theta, 1.0, Delta, t, q, c.kappa, rungs, system_factor(c)))

    return jax.vmap(lambda x: jax.vmap(lambda th: rates(x, th))(thetas).min())(xs)


def collect(root: Path) -> None:
    curves, optima, arrays = [], [], {}
    configs = grid()

    def load(c):
        """Parameters of the lowest minimum, and the energies and convergence flags of all accepted starts."""
        a = Run.of(c, root).load_arrays()
        accepted = np.asarray(slowest_rates(jnp.asarray(a["x"]), replace(c, theta=0.0), jnp.asarray(angles(c)))) > SLOWEST
        return jnp.asarray(a["x"][accepted][0]), a["value"][accepted], a["converged"][accepted]

    def add(figure, name, x, y):
        curves.extend({"figure": figure, "curve": name, "x": f"{a:.8g}", "y": f"{b:.6g}"} for a, b in zip(np.asarray(x), np.asarray(y)))

    def add_phase(figure, name, x, c, N=None):
        add(figure, f"{name}:phase{c.phase}", angles(c) / np.pi, curve(x, c, angles(c), N))

    def optimum(figure, c):
        x, values, converged = load(c)
        rungs, Delta, t = (np.asarray(v) for v in split(x))
        # Overall signs of the couplings and of Delta with the couplings to the pairs are free; lambda is made positive.
        rungs = rungs * np.sign(rungs[0, np.abs(rungs[0]).argmax()])
        row = {"figure": figure, "protocol": c.protocol, "nn": c.nn, "phase": c.phase, "theta": f"{c.theta:.6g}" if c.phase == 0 else "",
               "kappa_over_g2": f"{c.kappa:g}", "environment_over_g": c.environment, "start": c.start, "e": f"{values[0]:.6g}",
               "starts_at_minimum": int((values < values[0] * 1.001 + 1e-13).sum()), "starts": c.starts if c.start == "random" else 1,
               "converged": bool(converged[0]), "Delta": f"{Delta:.12g}", "t": f"{t:.12g}",
               "lambda": " ".join(f"{v:.12g}" for v in rungs[0]), "mu": " ".join(f"{v:.12g}" for v in rungs[1])}
        optima.append(row)
        return x, values[0]

    with jax.enable_x64():
        # Fig. 2: product states, the best that DSP with local couplings can reach.
        theta = np.linspace(0, np.pi / 2, 101)
        fine = np.linspace(0, np.pi, 4001)
        density = -np.trapezoid(np.sqrt(np.maximum(1 + np.sin(2 * theta)[:, None] * np.cos(fine), 0)), fine, axis=1) / (2 * np.pi)
        add("2", "DSP", theta / np.pi, -np.sin(theta) / 2)
        add("2", "GS", theta / np.pi, density)
        add("2-inset", "DSP", theta / np.pi, 1 + np.sin(theta) / 2 / density)

        # Fig. 13: g = 0.1, exact in g.
        (c,) = configs["13"]
        x, _ = optimum("13", c)
        q = jnp.asarray(gc.half_momenta(c.N)[0])
        add("13a", "initial", range(len(q)), gc.energy(c.theta, q, gc.highest_state(c.theta, q)))
        for figure, x in (("13-optimum", x), ("13", jnp.asarray(PUBLISHED_13))):
            channel, Gamma = exact_channel(x, c.theta, c.N, 0.1), gc.highest_state(c.theta, q)
            for n in range(1, 41):
                Gamma = channel(Gamma)
                if n in (5, 10, 40):
                    add(f"{figure}a", f"n{n}", range(len(q)), gc.energy(c.theta, q, Gamma))
            add(f"{figure}b", "steady", range(len(q)), gc.relative_energy(c.theta, q, channel.steady_state()))

        for figure in ("14", "15"):
            for nn in (0, 1, 2):
                group = [c for c in configs[figure] if c.nn == nn]
                found = [optimum(figure, c)[1] for c in group]
                add(figure, f"nn{nn}", [c.theta / np.pi for c in group], found)
        for figure in ("16", "17", "table"):
            for c in configs[figure]:
                x, _ = optimum(figure, c)
                name = "16-table" if figure == "table" else figure
                add_phase(name, f"nn{c.nn:g}", x, c)

        for c in configs["18"]:
            x, _ = optimum("18", c)
            q, count = (jnp.asarray(v) for v in gc.half_momenta(c.N))
            name = f"k{c.kappa / NOISE_FACTOR:g}"
            Gamma = exact_channel(x, c.theta, c.N, 0.1, c.kappa).steady_state()
            add("18", name, range(len(q)), gc.energy(c.theta, q, Gamma))
            total = gc.chain_energy(c.theta, q, count, gc.relative_energy(c.theta, q, Gamma))
            add("18-total", name, [c.kappa / NOISE_FACTOR], [float(total)])

        gaps, p = np.linspace(0.02, 5.9, 148), np.linspace(-1, 1, 41)
        for figure in ("19", "20"):
            (c,) = configs[figure]
            x, _ = optimum(figure, c)
            cell = lambda gap, p: energy(x, c.theta, c.N, system_factor(c), environment=(0.04, gap, p))
            arrays[c.protocol] = (("p", "gap"), np.asarray(jax.vmap(jax.vmap(cell, (0, None)), (None, 0))(jnp.asarray(gaps), jnp.asarray(p))))

        noiseless = {(c.protocol, c.phase): c for f in ("16", "17") for c in configs[f] if c.nn == 1}
        for figure in ("21", "22"):
            for c in configs[figure]:
                add_phase(figure, f"reoptimized:e{c.environment:g}", optimum(figure, c)[0], c)
                add_phase(figure, f"noiseless:e{c.environment:g}", load(noiseless[c.protocol, c.phase])[0], c)
        # In DSP every mode energy lies between those with the bath alone and with the environment alone.
        for phase in (1, 2):
            c = noiseless["dsp", phase]
            add_phase("21", "environment-only", load(c)[0], replace(c, environment=1e8))

        for phase in (1, 2):
            # The caption states nn = 2, but the published curve for N = 20 is that of nn = 1 in Fig. 16.
            c = noiseless["cooling", phase]
            x = load(c)[0]
            for N in (20, 200, 2000):
                add_phase("23", f"N{N}", x, c, N)
    write_rows(DATA / "variational.csv", curves)
    write_rows(DATA / "optima.csv", optima)
    write_arrays(DATA / "environment.nc", xr.Dataset(arrays, {"gap": ("gap", gaps, {"units": "Delta"}), "p": ("p", p)},
                                                     {"content": "relative energy e at theta = 1.0, N = 20, nn = 2, kappa'/g = 0.04"}))
    print(f"{len(curves)} points, {len(optima)} optima")


class Options(Config):
    stage: Literal["run", "collect"] = "run"
    figures: tuple[str, ...] = ()
    root: Path = Path("runs/variational_cooling")
    shard: tuple[int, int] | None = None
    workers: int = 1


def main(options: Options) -> None:
    if options.stage == "collect":
        return collect(options.root)
    points = [c for name, row in grid().items() if not options.figures or name in options.figures for c in row]
    done = sweep(points, compute, root=options.root, shard=options.shard, workers=options.workers)
    print(f"{len(done)} optima, {sum(r.metrics['seconds'] for r in done):.0f} s of computation")


if __name__ == "__main__":
    run_cli(Options, main)
