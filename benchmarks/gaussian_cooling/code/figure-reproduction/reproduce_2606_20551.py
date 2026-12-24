#!/usr/bin/env python3
r"""Randomized multifrequency cooling of a fermion chain: arXiv:2606.20551v1, Figs. 1, 4 and 8 to 10, and its scaling with N.

Every cycle draws its time from $[0, 2t]$ and its frequency from $R$ equidistant values in
$[\epsilon_m-\delta, \epsilon_M+\delta]$, independently of the other cycles. `mean_cycle` averages one
cycle exactly, so its steady state is the mean over all random sequences. `draws` are single sequences,
whose spread shows what one run of the protocol gives. The adiabatic, QAOA and optimized results of the
paper are in `reproduce_2606_20551_circuits.py`.

Run from the repository root::

    python benchmarks/gaussian_cooling/code/figure-reproduction/reproduce_2606_20551.py --stage run --workers 8
    python benchmarks/gaussian_cooling/code/figure-reproduction/reproduce_2606_20551.py --stage collect
"""

from pathlib import Path
from time import perf_counter
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.dynamics import record_steps
from gaussianx.experiment import Config, Run, run_cli, sweep, write_rows
from gaussianx.gaussian.lindblad import MeanChannel
from gaussianx.models import gaussian_cooling as gc

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/2606_20551"
ETA = 0.5  # g t in the optimizations
BLOCKS = 40_000  # momentum blocks (frequencies times modes) treated at once
# The published abscissae of Fig. 9 give these couplings; the caption rounds them.
COUPLINGS = [float(10.0**x) for x in (-2.5, -2.3, -1.9, -1.6)]


class Curve(Config):
    """One curve. `kind` selects the abscissa: noise, spacing x, optimum over t against the noise, N, or total time."""

    kind: Literal["noise", "spacing", "optimum", "energy", "pair", "time"]
    theta: float
    N: int
    t: float = 0.0
    g: float = 0.0
    window: float = 0.1  # delta
    kappas: tuple[float, ...] = ()
    protocol: Literal["random", "in turn", "in turn, same coupling"] = "random"
    seeds: int = 20

    @property
    def slug(self) -> str:
        return f"{self.kind.replace(' ', '')}-N{self.N}-theta{self.theta:.3f}-t{self.t:g}-g{self.g:.2g}"


def window_function(theta: float) -> float:
    r"""$f(\theta)$, the distance of the outer frequencies from the band in Fig. 10."""
    return float((np.tanh(20 * theta - 1) - np.tanh(20 * theta - 10 * np.pi + 1)) / 20)


def grid() -> dict[str, list[Curve]]:
    third, eighth = float(np.pi / 3), float(np.pi / 8)
    fig4 = tuple(float(10.0**x) for x in np.arange(-35, -9) / 5)
    fig10 = tuple(float(10.0**x) for x in np.linspace(-9, -2 - 0.4375, 15))
    fig9 = tuple(float(10.0**x) for x in np.arange(-25, -9) / 5)
    return {
        # Fig. 1, in the two phases of its panels.
        "1": [Curve(kind="optimum", theta=float(theta), N=100, window=window_function(theta), kappas=tuple(float(x) for x in np.logspace(-7, -2, 21)), seeds=0)
              for low, high in ((0.005, 0.22), (0.28, 0.5)) for theta in np.pi * np.linspace(low, high, 45)[::2]],
        # The state cooled at pi/2 starts the realistic adiabatic protocol. The band is flat there, and the published
        # energies follow the law for one frequency, which needs the narrow window of Fig. 10.
        "4": [Curve(kind="optimum", theta=float(np.pi / n), N=100, window=window_function(np.pi / 2) if n == 2 else 0.4, kappas=fig4, seeds=0)
              for n in (2, 3, 6, 8, 10)],
        "8": [Curve(kind="spacing", theta=eighth, N=20, t=t, g=1e-3, kappas=(1e-7,)) for t in (50.0, 200.0)],
        "9": [Curve(kind="noise", theta=eighth, N=20, t=t, g=g, kappas=fig9) for t in (10.0, 50.0, 100.0) for g in COUPLINGS],
        "10": [
            Curve(kind="optimum", theta=float(np.pi / n), N=100, window=window_function(np.pi / n), kappas=fig10, seeds=0)
            for n in (1000, 100, 50, 20)
        ],
        # Scaling with N. The settings of the first two are those of Fig. 10 of arXiv:2503.24330.
        "N-total": [
            Curve(kind="energy", theta=third, N=N, g=g, t=t)
            for g, t in ((1e-2, 10.0), (1e-2, 20.0), (1e-3, 20.0), (1e-3, 50.0), (1e-3, 200.0))
            for N in range(100, 5000, 800)
        ],
        "N-pair": [
            Curve(kind="pair", theta=third, N=N, g=g, t=0.025 / g) for g in (1e-2, 5e-3, 1e-3) for N in range(100, 100_101, 10_000)
        ],
        "N-time": [
            Curve(kind="time", theta=third, N=N, protocol=protocol)
            for protocol, top in (("random", 640), ("in turn", 160), ("in turn, same coupling", 160)) for N in (10, 20, 40, 80, 160, 320, 640) if N <= top
        ],
    }


def number_of_frequencies(width: float, t: float) -> int:
    return int(np.sqrt(2 / 3) * width * t) + 1


def equidistant(theta: float, window: float, R: int) -> np.ndarray:
    low, high = np.sqrt(1 - np.sin(2 * theta)) - window, np.sqrt(1 + np.sin(2 * theta)) + window
    return np.linspace(low, high, R) if R > 1 else np.array([(low + high) / 2])


def band_width(theta: float, window: float) -> float:
    return float(np.ptp(equidistant(theta, window, 2)))


def momenta(N: int) -> np.ndarray:
    return gc.half_momenta(N)[0]


def total(theta, q, e):
    """Relative energy of the chain. The paper counts the modes $k=0$ and $N/2$ in full, although they have no partner."""
    return np.asarray(gc.chain_energy(theta, q, np.ones(len(q)), np.asarray(e)))


def padded(Deltas):
    """Frequencies extended to a power of two, which keeps the number of compiled shapes small, and their weights."""
    R = len(Deltas)
    unused = 2 ** int(np.ceil(np.log2(R))) - R
    return jnp.asarray(np.pad(Deltas, (0, unused), mode="edge")), jnp.asarray(np.pad(np.full(R, 1 / R), (0, unused)))


@jax.jit
def mean_energies(theta, g, Deltas, weights, t, q, kappas):
    """Relative energy (noise, mode) of the mean steady state, with the probability `weights` of each frequency."""

    def one(kappa):
        cycles = jax.vmap(lambda Delta: gc.mean_cycle(theta, g, Delta[None], t, q, kappa))(Deltas)
        mean = jax.tree.map(lambda x: jnp.tensordot(weights, x, 1), cycles)
        return gc.relative_energy(theta, q, mean.steady_state())

    return jax.vmap(one)(kappas)


@jax.jit
def rate_energies(theta, g, Deltas, weights, t, q, kappas):
    """The same at weak coupling, from the Lorentzian rates of Eq. 56 and the noise of Eq. 23."""
    eps = gc.dispersion(theta, q)
    cooling = (2 * g**2 / ((Deltas - eps[:, None]) ** 2 + 1.5 / t**2)) @ weights
    heating = (2 * g**2 / ((Deltas + eps[:, None]) ** 2 + 1.5 / t**2)) @ weights
    noise = kappas[:, None] * t
    return 2 * (heating + noise) / (cooling + heating + 2 * noise)


@jax.jit
def _sequences(theta, g, Deltas, q, kappas, times, order):
    def one(times, order, kappa):
        return gc.relative_energy(theta, q, gc.cooling_channel(theta, g, Deltas, times, q, kappa, order).steady_state())

    return jax.vmap(jax.vmap(one, (0, 0, None)), (None, None, 0))(times, order, kappas)


def sequence_energies(theta, g, Deltas, t, q, kappas, seeds, cycles, stream=0):
    """Relative energy (noise, draw, mode) after repeating one random sequence of at least `cycles` cycles."""
    R = len(Deltas)
    rng = np.random.default_rng((stream, R))
    shape = (seeds, 1, 2 ** int(np.ceil(np.log2(cycles))))
    return np.asarray(_sequences(theta, g, padded(Deltas)[0], jnp.asarray(q), kappas,
                                 jnp.asarray(2 * t * rng.random(shape)), jnp.asarray(rng.integers(0, R, shape))))


def noise_curve(c: Curve):
    q, kappas = momenta(c.N), jnp.asarray(c.kappas)
    Deltas = equidistant(c.theta, c.window, number_of_frequencies(band_width(c.theta, c.window), c.t))
    mean = total(c.theta, q, mean_energies(c.theta, c.g, *padded(Deltas), c.t, jnp.asarray(q), kappas))
    draws = total(c.theta, q, sequence_energies(c.theta, c.g, Deltas, c.t, q, kappas, c.seeds, 4000))
    return {"x": np.log10(np.asarray(c.kappas) / c.g**2), "mean": mean, "draws": draws}


def spacing_curve(c: Curve):
    r"""Frequencies with the exact spacing $x\gamma_0$, centered in the window, as the published curve requires."""
    q, kappas = jnp.asarray(momenta(c.N)), jnp.asarray(c.kappas)
    low, high = equidistant(c.theta, c.window, 2)
    # The 119 published abscissae: equidistant between 1/sqrt(6) and 20/sqrt(6).
    x = np.linspace(1, 20, 119) / np.sqrt(6)
    spacing = x * np.sqrt(3 / 2) / c.t
    counts = np.floor((high - low) / spacing).astype(int) + 1
    sets = [(low + high) / 2 + d * (np.arange(R) - (R - 1) / 2) for d, R in zip(spacing, counts)]
    mean = [total(c.theta, q, mean_energies(c.theta, c.g, *padded(D), c.t, q, kappas))[0] for D in sets]
    draws = [total(c.theta, q, sequence_energies(c.theta, c.g, D, c.t, q, kappas, c.seeds, 16000))[0] for D in sets]
    return {"x": x, "R": counts, "mean": np.array(mean), "draws": np.array(draws)}


def optimum_curve(c: Curve):
    """Smallest energy over the mean cycle time at fixed g t, for the mean channel, the rates and single sequences."""
    q, kappas, width = momenta(c.N), jnp.asarray(c.kappas), band_width(c.theta, c.window)
    guess = (ETA**2 / np.asarray(c.kappas)) ** (1 / 3)
    ts = np.geomspace(0.2 * guess.min(), 3 * guess.max(), 120)
    mean, rates, draws = [], [], []
    for i, t in enumerate(ts):
        Deltas = equidistant(c.theta, c.window, number_of_frequencies(width, t))
        g = ETA / t
        mean.append(total(c.theta, q, mean_energies(c.theta, g, *padded(Deltas), t, jnp.asarray(q), kappas)))
        rates.append(total(c.theta, q, rate_energies(c.theta, g, *padded(Deltas), t, jnp.asarray(q), kappas)))
        if c.seeds:
            draws.append(total(c.theta, q, sequence_energies(c.theta, g, Deltas, t, q, kappas, c.seeds, max(64, 20 * t), i)))
    mean, rates = np.array(mean), np.array(rates)
    out = {"x": np.log10(np.asarray(c.kappas)), "mean": mean.min(0), "t_opt": ts[mean.argmin(0)], "rates": rates.min(0)}
    if c.seeds:
        out["draws"] = np.array(draws).min(0)
    return out


def chunked_cycle(theta, g, Deltas, t, q) -> MeanChannel:
    n = max(1, BLOCKS // len(Deltas))
    filled = np.concatenate([q, np.zeros(-len(q) % n)])
    parts = [gc.mean_cycle(theta, g, jnp.asarray(Deltas), t, jnp.asarray(filled[i : i + n])) for i in range(0, len(filled), n)]
    return MeanChannel(*(jnp.concatenate(x)[: len(q)] for x in zip(*parts)))


@jax.jit
def mean_sweep(theta, g, Deltas, t, q) -> MeanChannel:
    """Mean of one sweep that uses the frequencies in turn, each for a random time."""

    def step(done, Delta):
        return done.then(gc.mean_cycle(theta, g, Delta[None], t, q))

    eye = jnp.broadcast_to(jnp.eye(4, dtype=complex), (len(q), 4, 4))
    identity = MeanChannel(eye, jnp.zeros((len(q), 2, 2), dtype=complex))
    return record_steps(step, identity, Deltas[None], lambda _: ())[0]


def energy_at_size(c: Curve):
    """Relative energy with the R = N/5 frequencies of arXiv:2503.24330, drawn at random in every cycle."""
    R = c.N // 5
    Deltas = np.asarray(gc.dispersion(c.theta, np.pi * np.arange(1, R + 1) / (R + 1)))
    q = np.array([np.pi / 4, np.pi / 2]) if c.kind == "pair" else momenta(c.N)
    e = np.asarray(gc.relative_energy(c.theta, jnp.asarray(q), chunked_cycle(c.theta, c.g, Deltas, c.t, q).steady_state()))
    return {"x": np.array([c.N]), "mean": e if c.kind == "pair" else np.array([gc.chain_energy(c.theta, *gc.half_momenta(c.N), e)])}


def total_time(c: Curve, infidelity=0.1):
    r"""Total time $T=Mt$ until the mean number of excitations is `infidelity`, which bounds $1-F$ from above.

    The time $t$ is chosen so that the steady state has half as many. The random protocol has $g=\eta/t$. Used in
    turn, the frequencies need $g=\eta/(Rt)$ for weak coupling of a whole sweep (arXiv:2503.24330, Sec. V.D).
    The third protocol uses them in turn with the coupling of the random one.
    """
    q, width, t = momenta(c.N), band_width(c.theta, c.window), 4.0 * c.N
    weight = gc.half_momenta(c.N)[1] / 2

    def excitations(Gamma):
        return float((weight * np.asarray(gc.relative_energy(c.theta, jnp.asarray(q), Gamma))).sum())

    for _ in range(8):
        R = number_of_frequencies(width, t)
        Deltas = equidistant(c.theta, c.window, R)
        if c.protocol == "random":
            channel, cycles = chunked_cycle(c.theta, ETA / t, Deltas, t, q), 1
        else:
            g = ETA / t / (R if c.protocol == "in turn" else 1)
            channel, cycles = mean_sweep(c.theta, g, jnp.asarray(Deltas[::-1]), t, jnp.asarray(q)), R
        steady = channel.steady_state()
        reached = excitations(steady) / (infidelity / 2)
        if abs(reached - 1) < 0.01:
            break
        t *= reached
    else:
        raise RuntimeError(f"N={c.N}: the steady state has {reached} times the target number of excitations")
    start = np.asarray(gc.highest_state(c.theta, jnp.asarray(q)) - steady).reshape(len(q), 4, 1)
    values, vectors = np.linalg.eig(np.asarray(channel.S))
    start = np.linalg.solve(vectors, start)

    def after(M):
        return excitations(steady + jnp.asarray((vectors @ (values[..., None] ** M * start)).reshape(len(q), 2, 2)))

    low, high = 0, 1
    while after(high) > infidelity:
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if after(middle) > infidelity else (low, middle)
    return {"x": np.array([c.N]), "t": np.array([t]), "R": np.array([R]), "cycles": np.array([high * cycles]),
            "mean": np.array([high * cycles * t]), "steady": np.array([excitations(steady)])}


COMPUTE = {"noise": noise_curve, "spacing": spacing_curve, "optimum": optimum_curve, "energy": energy_at_size,
           "pair": energy_at_size, "time": total_time}


def compute(curve: Curve, _run: Run):
    start = perf_counter()
    with jax.enable_x64():
        arrays = {k: np.asarray(v) for k, v in COMPUTE[curve.kind](curve).items()}
    return {"seconds": perf_counter() - start}, arrays


def collect(root: Path) -> None:
    curves, sizes = [], []
    for figure, configs in grid().items():
        for c in configs:
            a = Run.of(c, root).load_arrays()
            head = {"figure": figure, "theta": c.theta, "N": c.N, "t": c.t, "g": c.g, "window": c.window}
            if c.kind in ("energy", "pair"):
                names = ("e_N8", "e_N4") if c.kind == "pair" else ("e",)
                sizes += [head | {"R": c.N // 5, "protocol": c.protocol, "quantity": n, "value": f"{v:.6g}", "cycles": ""}
                          for n, v in zip(names, a["mean"])]
            elif c.kind == "time":
                sizes.append(head | {"t": f"{a['t'][0]:.6g}", "R": int(a["R"][0]), "protocol": c.protocol,
                                     "g": f"{ETA / a['t'][0] / (a['R'][0] if c.protocol == 'in turn' else 1):.6g}",
                                     "quantity": "total time", "value": f"{a['mean'][0]:.6g}", "cycles": int(a["cycles"][0])})
            else:
                for i, x in enumerate(a["x"]):
                    row = head | {"x": f"{x:.6g}", "mean": f"{a['mean'][i]:.6g}"}
                    row["rates"] = f"{a['rates'][i]:.6g}" if "rates" in a else ""
                    row["t_opt"] = f"{a['t_opt'][i]:.6g}" if "t_opt" in a else ""
                    row["R"] = int(a["R"][i]) if "R" in a else ""
                    d = a["draws"][i] if "draws" in a else None
                    for name, f in (("draw_min", np.min), ("draw_median", np.median), ("draw_max", np.max)):
                        row[name] = "" if d is None else f"{f(d):.6g}"
                    curves.append(row | {"draws": c.seeds})
    write_rows(DATA / "curves.csv", curves)
    write_rows(DATA / "sizes.csv", sizes)
    print(f"{len(curves)} points, {len(sizes)} sizes")


class Options(Config):
    stage: Literal["run", "collect"] = "run"
    figures: tuple[str, ...] = ()
    root: Path = Path("runs/randomized_cooling")
    shard: tuple[int, int] | None = None
    workers: int = 1


def main(options: Options) -> None:
    if options.stage == "collect":
        return collect(options.root)
    curves = [c for name, row in grid().items() if not options.figures or name in options.figures for c in row]
    done = sweep(curves, compute, root=options.root, shard=options.shard, workers=options.workers)
    print(f"{len(done)} curves, {sum(r.metrics['seconds'] for r in done):.0f} s of computation")


if __name__ == "__main__":
    run_cli(Options, main)
