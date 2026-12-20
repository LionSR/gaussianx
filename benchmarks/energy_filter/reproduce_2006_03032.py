"""Lu, Bañuls & Cirac (2021), Figs. 2–3. Run without arguments for the published settings."""

from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

from gaussianx import plotting
from gaussianx.experiment import Config, Run, run_cli, sweep, write_rows
from gaussianx.lattice import PeriodicLattice
from gaussianx.models.ising_filter import filter_fock, momentum_modes
from gaussianx.observable.spectra import cosine_filter

HERE = Path(__file__).resolve().parent


class Settings(Config):
    seed: int = 200603032
    output: Path = HERE


class Point(Config):
    seed: int
    delta: float
    scale: float


def compute(p: Point, run: Run):
    chain = PeriodicLattice.chain(100)
    bits = np.random.default_rng(p.seed).integers(2, size=(50, chain.n_sites))
    t, w = cosine_filter(p.scale, p.delta)
    mean, d, e = filter_fock(
        bits, *momentum_modes(chain, 1.0, 2.0), chain.q_neg_idx, t, w
    )
    if not np.all(np.isfinite(e)):
        raise ArithmeticError("Unresolved energy ratio")
    run.save_arrays(
        dict(mean=mean, density=d, shift=e - mean / chain.n_sites, bits=bits)
    )
    run.save_metrics(dict(R=t.size - 1, t_max=float(t[-1]), min_weight=float(d.min())))


@plotting.style()
def plot(rows, path):
    fig, axes = plt.subplots(
        2, 2, figsize=(8, 5), sharex=True, sharey="row", layout="constrained"
    )
    paper = np.genfromtxt(HERE / "paper.csv", delimiter=",", names=True)
    for (top, bottom), data, title in zip(
        axes.T, (paper, rows), ("Paper (digitized)", "GaussianX (fresh sample)")
    ):
        top.set_title(title)
        for name, fmt, label in [
            ("D", "o", "Original"),
            ("D_r1", "+", "r = 1"),
            ("D_r04", "x", "r = 0.4"),
        ]:
            top.semilogy(data["E2"], data[name], fmt, mfc="none", ms=5, label=label)
        for name, fmt, label in [
            ("shift01", "^", "0.1"),
            ("shift1", "o", "1"),
            ("shift1_r1", "+", "1, r = 1"),
        ]:
            bottom.plot(data["E3"], data[name], fmt, mfc="none", ms=5, label=label)
        bottom.set_xlabel("Mean energy (total)")
        bottom.axhline(0, color="0.8", lw=0.6, zorder=-1)
    axes[0, 0].set_ylabel("Filter weight (δ = 0.1)")
    axes[1, 0].set_ylabel("Energy shift per site")
    axes[0, 1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    axes[1, 1].legend(title="δ", loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(cfg: Settings):
    grid = [
        Point(seed=cfg.seed, delta=d, scale=s)
        for d, s in [(0.1, 100.0), (0.1, 10.0), (0.1, 4.0), (1.0, 100.0), (1.0, 10.0)]
    ]
    with jax.enable_x64():
        runs = sweep(grid, compute, root=cfg.output / "runs")
    a, b, c, u, v = [r.load_arrays() for r in runs]
    rows = dict(
        E2=a["mean"],
        D=a["density"],
        D_r1=b["density"],
        D_r04=c["density"],
        E3=a["mean"],
        shift1=u["shift"],
        shift1_r1=v["shift"],
        shift01=a["shift"],
        occupation=["".join(map(str, n)) for n in a["bits"]],
    )
    write_rows(
        cfg.output / "filter.csv", zip(*rows.values()), list(rows), lineterminator="\n"
    )
    plot(rows, cfg.output / "filter.png")
    for run in runs:
        print(run.metrics)


if __name__ == "__main__":
    run_cli(Settings, main)
