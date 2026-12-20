"""Independent, positive spectral estimates for all unthresholded symbols."""

from pathlib import Path

import jax
import numpy as np
import pandas as pd

from gaussianx.experiment import Config, records, run_cli, sweep
from gaussianx.models.ising_filter import quasiparticle_modes
from gaussianx.observable.mcmc import importance_statistics
from gaussianx.observable.tilted_filter import spectral_draws

HERE = Path(__file__).resolve().parent


class Settings(Config):
    samples: int = 100000
    seed: int = 203210
    figures: tuple[int, ...] = (4, 5, 6)


class SpectralPoint(Config):
    figure: int
    panel: str
    delta: int
    coordinate: float
    seed: int
    samples: int


def compute(p, run):
    n = 20 if p.figure == 4 else 100
    g, h = (((0.3, 0.8), (0.4, 0.4)) if p.figure == 6 else ((1.0, 2.0), (2.0, 1.0)))[
        p.panel == "b"
    ]
    target = {"beta" if p.figure == 6 else "energy": p.coordinate}
    values, lw = spectral_draws(
        *quasiparticle_modes(n, g, h),
        np.random.default_rng(p.seed),
        p.samples,
        delta=p.delta,
        **target,
    )
    return importance_statistics(values, lw)


def main(cfg: Settings):
    symbols = pd.read_csv(HERE / "published.csv").query('kind=="mc"')
    points = [
        SpectralPoint(
            figure=r.figure,
            panel=r.panel,
            delta=r.delta,
            coordinate=r.coordinate,
            seed=cfg.seed + i,
            samples=cfg.samples,
        )
        for i, r in enumerate(symbols.itertuples())
        if r.figure in cfg.figures
    ]
    with jax.enable_x64():
        df = pd.DataFrame(records(sweep(points, compute, root=HERE / "runs")))
    for fig, rows in df.groupby("figure"):
        rows.to_csv(HERE / f"positive{fig}.csv", index=False, float_format="%.12g")
        print(fig, len(rows), rows.ess.min())


if __name__ == "__main__":
    run_cli(Settings, main)
