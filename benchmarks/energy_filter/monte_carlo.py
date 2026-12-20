"""Lu, Bañuls & Cirac, Figs. 4–6. Independently seeded Markov chains per symbol."""

from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.special import expit

from gaussianx import solvers
from gaussianx.experiment import Config, records, run_cli, sweep
from gaussianx.gaussian.fermions import fock_pair_table
from gaussianx.lattice import PeriodicLattice
from gaussianx.models.filter_sampling import sample_chains
from gaussianx.models.ising_filter import momentum_modes
from gaussianx.observable.mcmc import diagnostics
from gaussianx.observable.spectra import cosine_filter, cosine_power

HERE = Path(__file__).resolve().parent


class Settings(Config):
    figures: tuple[int, ...] = (4, 5, 6)
    seed: int = 200603032
    chains: int = 4
    draws: int = 25000
    warmup: int = 5000
    x: float = 3.0
    floor: float = 0.0
    window: float = 0.0  # Canonical half-width; zero keeps the full grid.
    output: Path = HERE
    shard: tuple[int, int] | None = None


class Point(Config):
    figure: int
    panel: str
    delta: float
    coordinate: float
    cutoff: float
    seed: int
    chains: int
    draws: int
    warmup: int
    x: float
    floor: float
    power: int


class WindowPoint(Point):
    window: float


@lru_cache(maxsize=12)
def blocks(n, g, h, delta, x):
    chain = PeriodicLattice.chain(n)
    normal, pairing = momentum_modes(chain, g, h)
    times, w = cosine_filter(n, delta, x=x)
    pairs, amplitudes = fock_pair_table(normal, pairing, chain.q_neg_idx, times)
    return tuple(map(np.asarray, (normal, pairing, pairs, amplitudes, times, w)))


def _tilt_residual(b, normal, center):
    return -0.5 * jnp.dot(normal, jnp.tanh(0.5 * b * normal)) - center


def start(p, rng, normal, pairing, pairs, amplitudes, kernels, energies):
    # Independent draws tilted toward the requested energy, used ONLY as starts.
    # Include the diagonal energy minimizer if the target is deep in a tail.
    n = len(normal)
    canonical = p.figure == 6
    if canonical:
        gap = np.hypot(normal, pairing)
        center = (
            -0.5 * (gap @ np.tanh(p.coordinate * gap / 2)) - p.coordinate * p.delta**2
        )
        theta = p.coordinate
    else:
        center = p.coordinate
        if -0.5 * (normal @ np.tanh(50.0 * normal)) < center:
            theta = solvers.zero(
                _tilt_residual, 0.0, 100.0, normal, center, xtol=1e-12
            )[0]
        else:
            theta = 100.0
    bits = rng.random((max(64, p.chains), n)) < expit(-theta * normal)
    bits[-1] = normal < 0
    codes = bits[:, pairs[:, 0]] + 2 * bits[:, pairs[:, 1]]
    index = np.argmin(abs(energies - center))
    factors = amplitudes[np.arange(len(pairs)), codes]
    d = (factors.prod(axis=1) * kernels[index]).real.sum(axis=1)
    threshold = max(p.cutoff, p.floor, 1e-12)
    valid = np.flatnonzero(d > threshold)
    if canonical and not valid.size:
        # For a hard cutoff initialize closer to the sampled diagonal energy.
        index = np.argmin(abs(energies - ((bits[0].astype(float) - 0.5) @ normal)))
        d = (factors.prod(axis=1) * kernels[index]).real.sum(axis=1)
        valid = np.flatnonzero(d > threshold)
    if not valid.size:
        raise ValueError(f"No valid start: {p}, largest D={d.max()}")
    return codes[np.resize(valid, p.chains)], np.full(p.chains, index)


def compute(p, run):
    rng = np.random.default_rng(p.seed)
    canonical = p.figure == 6
    window = p.window if isinstance(p, WindowPoint) else 0.0
    n = 20 if p.figure == 4 else 100
    g, h = (((0.3, 0.8), (0.4, 0.4)) if canonical else ((1.0, 2.0), (2.0, 1.0)))[
        p.panel == "b"
    ]
    normal, pairing, pairs, amp, t, w = blocks(n, g, h, p.delta, p.x)
    energies = np.arange(-n, n + 0.25, 0.5) if canonical else np.array([p.coordinate])
    if canonical and window:
        gap = np.hypot(normal, pairing)
        beta = p.coordinate
        # Mean Gibbs energy plus the mode of the Boltzmann-weighted filter lobe.
        peak = -0.5 * (gap @ np.tanh(beta * gap / 2)) - n * np.arctan(
            beta * n / p.power
        )
        center = 0.5 * round(peak / 0.5)
        energies = energies[np.abs(energies - center) <= window]
    kernels = np.exp(1j * energies[:, None] * t) * w
    codes, idx = start(p, rng, normal, pairing, pairs, amp, kernels, energies)
    shape = (p.chains, p.draws + p.warmup)
    moves = rng.integers(n, size=shape)
    if canonical:
        moves = np.where(
            rng.random(shape) < 0.5, moves, n + rng.integers(2, size=shape)
        )
    result, error = sample_chains(
        amp,
        kernels,
        energies,
        codes,
        idx,
        moves,
        np.log(rng.random(shape)),
        float(p.coordinate if canonical else 0),
        float(max(p.cutoff, p.floor)),
    )
    count, labels, accept, trial = (np.asarray(a)[:, p.warmup :] for a in result)
    stats = diagnostics(count / n)
    stats.update(
        acceptance=float(accept.mean()),
        negative=int((trial < 0).sum()),
        drift=float(np.max(error)),
        min_E=float(energies[labels.min()]),
        max_E=float(energies[labels.max()]),
        n=n,
        g=g,
        h=h,
    )
    if window:
        stats.update(grid_min=float(energies[0]), grid_max=float(energies[-1]))
    if canonical:
        stats.update(
            {"energy_" + k: v for k, v in diagnostics(energies[labels]).items()}
        )
    stats["mixed"] = all(
        stats[prefix + "rhat"] < 1.01 and stats[prefix + "ess"] >= 1000
        for prefix in (("", "energy_") if canonical else ("",))
    )
    return stats, dict(
        initial=codes,
        initial_index=idx,
        count=count.astype("uint8"),
        index=labels.astype("uint16"),
        accepted=accept,
    )


def points(cfg):
    source = pd.read_csv(HERE / "published.csv")
    selected = source[source.kind.isin(["mc", "cutoff"])].sort_values(
        ["figure", "panel", "delta", "coordinate", "kind"]
    )
    for i, r in enumerate(selected.itertuples()):
        if (
            r.figure in cfg.figures
            and (not cfg.window or r.figure == 6)
            and not (cfg.floor and r.kind == "cutoff")
        ):
            fields = dict(
                figure=r.figure,
                panel=r.panel,
                delta=float(r.delta),
                coordinate=float(r.coordinate),
                cutoff=0.01 if r.kind == "cutoff" else 0.0,
                seed=cfg.seed + i,
                chains=cfg.chains,
                draws=cfg.draws,
                warmup=cfg.warmup,
                x=cfg.x,
                floor=cfg.floor,
                power=cosine_power(20 if r.figure == 4 else 100, r.delta),
            )
            yield (
                WindowPoint(**fields, window=cfg.window)
                if cfg.window
                else Point(**fields)
            )


def main(cfg: Settings):
    if cfg.window and (
        not np.isfinite(cfg.window) or cfg.window < 0.5 or cfg.floor or cfg.x != 3
    ):
        raise ValueError(
            "Window variant requires a finite half-width >= 0.5, x=3 and no numerical floor"
        )
    with jax.enable_x64():
        runs = sweep(points(cfg), compute, root=cfg.output / "runs", shard=cfg.shard)
    if cfg.shard is None:
        df = pd.DataFrame(records(runs))
        for fig, rows in df.groupby("figure"):
            name = (
                "window"
                if cfg.window
                else "refine"
                if cfg.floor and cfg.x == 5
                else ("guard" if cfg.floor else "mc")
            )
            rows.to_csv(
                cfg.output / f"{name}{fig}.csv", index=False, float_format="%.12g"
            )
            print(
                fig, len(rows), rows.mixed.sum(), "mixed; max drift", rows.drift.max()
            )


if __name__ == "__main__":
    run_cli(Settings, main)
