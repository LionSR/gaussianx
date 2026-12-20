"""Full deterministic magnetization curves, Lu et al., Figs. 4 and 5."""

from pathlib import Path

import jax
import numpy as np

from gaussianx.experiment import Config, records, run_cli, sweep, write_rows
from gaussianx.models.ising_filter import quasiparticle_modes
from gaussianx.observable.tilted_filter import cosine_trace


class Settings(Config):
    digits: int = 64


class Curve(Config):
    figure: int
    panel: str
    delta: int
    digits: int


def compute(cfg: Curve, run):
    n, start = (20, -30) if cfg.figure == 4 else (100, -110)
    g, h = (1, 2) if cfg.panel == "a" else (2, 1)
    import pandas as pd

    data = pd.read_csv(Path(__file__).with_name("published.csv"))
    coords = data[
        (data.figure == cfg.figure)
        & (data.panel == cfg.panel)
        & (data.delta == cfg.delta)
    ].coordinate
    energy = np.union1d(np.arange(4 * start, 1) / 4, coords)
    with jax.enable_x64():
        modes = quasiparticle_modes(n, g, h)
    m, mass = cosine_trace(*modes, energy, cfg.delta, digits=cfg.digits)
    if not ((m >= 0) & (m <= 1) & (mass > 0) & (mass <= 1)).all():
        raise ArithmeticError("unphysical trace or magnetization")
    return {"min_mass": float(mass.min())}, {"coordinate": energy, "magnetization": m}


def main(settings: Settings):
    grid = [
        Curve(figure=f, panel=p, delta=d, digits=settings.digits)
        for f in (4, 5)
        for p in ("a", "b")
        for d in (1, 4)
    ]
    columns = ("figure", "panel", "delta", "coordinate", "magnetization")
    root = Path(__file__).with_name("runs")
    runs = sweep(grid, compute, root=root)
    rows = []
    for record, run in zip(records(runs), runs, strict=True):
        arrays = run.load_arrays()
        key = tuple(record[k] for k in columns[:3])
        print(*key, "minimum normalized mass", record["min_mass"])
        rows.extend(
            (*key, e, m)
            for e, m in zip(arrays["coordinate"], arrays["magnetization"], strict=True)
        )
    write_rows(Path(__file__).with_suffix(".csv"), rows, columns, lineterminator="\n")


if __name__ == "__main__":
    run_cli(Settings, main)
