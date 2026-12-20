"""Deterministic lines only, Lu et al. (2006.03032), Figs. 4–6.

Use the panel captions for (g, h). Stop at total energies -24 and -60:
further into the tails the oscillatory trace loses precision in float64
and division amplifies the Fourier truncation error. No extrapolation,
explicit state-sum extension (Fig. 4), inset detrending or MC estimates.
"""

from pathlib import Path

import jax
import numpy as np
import pandas as pd

from gaussianx import plotting
from gaussianx.experiment import Config, cache_or_run, run_cli
from gaussianx.models.ising_filter import (
    canonical_magnetization,
    filtered_magnetization,
)


class Ensemble(Config):
    """Magnetization per site, energy-filtered and canonical."""

    points: int = 121
    rounding: str = "ties_up"
    x: float = 3.0

    def __post_init__(self):
        if self.points < 2 or self.x < 3:
            raise ValueError("Require at least two points and Fourier cutoff x >= 3")


def curves(cfg: Ensemble):
    frames = []
    for fig, n, start in ((4, 20, -24), (5, 100, -60)):
        energy = np.linspace(start, 0, cfg.points)
        for g, h in ((1, 2), (2, 1)):
            for delta in (4, 1):
                m, trace = filtered_magnetization(n, g, h, energy, delta, x=cfg.x)
                frames.append(
                    pd.DataFrame(
                        dict(
                            figure=fig,
                            n=n,
                            g=g,
                            h=h,
                            delta=delta,
                            x=cfg.x,
                            energy_total=energy,
                            trace_over_dim=trace,
                            magnetization=m,
                        )
                    )
                )
    beta = np.linspace(0, 5, cfg.points)
    for g, h in ((0.4, 0.4), (0.3, 0.8)):
        m = canonical_magnetization(100, g, h, beta)
        frames.append(
            pd.DataFrame(dict(figure=6, n=100, g=g, h=h, beta=beta, magnetization=m))
        )
    df = pd.concat(frames, ignore_index=True)
    if not df.magnetization.between(0, 1).all():
        raise ArithmeticError("Unresolved magnetization; reduce the energy range")
    return {"min_trace": float(df.trace_over_dim.min())}, {
        k: v.to_numpy() for k, v in df.items()
    }


@plotting.style()
def plot(df):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplot_mosaic("ace;bde", figsize=(9, 4.7))
    for key, ((number, g, h), panel) in zip(
        "abcd", df[df.figure != 6].groupby(["figure", "g", "h"]), strict=True
    ):
        ax = axes[key]
        for delta, line in panel.groupby("delta", sort=False):
            ax.plot(line.energy_total, line.magnetization, label=rf"$\delta={delta:g}$")
        ax.set(
            title=f"Fig. {number}   N={panel.n.iloc[0]}, g={g:g}, h={h:g}",
            xlabel="Total energy E",
            ylabel=r"$M_\delta(E)$",
        )
        ax.legend()
    for (g, h), line in df[df.figure == 6].groupby(["g", "h"], sort=False):
        axes["e"].plot(line.beta, line.magnetization, label=f"g={g}, h={h}")
    axes["e"].set(
        title="Fig. 6   N=100",
        xlabel=r"Inverse temperature $\beta$",
        ylabel=r"$M(\beta)$",
    )
    axes["e"].legend()
    fig.savefig(Path(__file__).with_suffix(".png"))
    plt.close(fig)


def main(cfg: Ensemble):
    with jax.enable_x64():
        run = cache_or_run(
            cfg, lambda _: curves(cfg), root=Path(__file__).with_name("runs")
        )
    df = pd.DataFrame(run.load_arrays())
    df.to_csv(Path(__file__).with_suffix(".csv"), index=False, float_format="%.12g")
    plot(df)
    print(
        f"{len(df)} points; minimum normalized filter trace {run.metrics['min_trace']:.4g}"
    )


if __name__ == "__main__":
    run_cli(Ensemble, main)
