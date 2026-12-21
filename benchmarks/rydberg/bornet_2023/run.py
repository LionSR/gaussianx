"""Ideal open dipolar XY quench, Bornet et al. arXiv:2303.08053v2, Fig. A2.

Each invocation computes one size and one prescription; times are in microseconds.
The result is a discrete grid optimum, not a fit to experimental shots.
"""

from pathlib import Path
from typing import Literal

import jax
import numpy as np

from gaussianx import lattice
from gaussianx.experiment import Config, Resources, Run, cache_or_run, run_cli
from gaussianx.models import conditional_xy


class Quench(Config):
    """An ideal open square with initial polarization along x."""

    side: int = 3
    dt_us: float = 0.005
    samples: int = 121
    variant: Literal["full", "no_f", "no_B", "frozen", "rotor"] = "full"
    cutoff: int | None = None
    resources: Resources = Resources()

    @property
    def slug(self) -> str:
        return f"bornet-xy-L{self.side}-{self.variant}"


def calculate(cfg: Quench, run: Run):
    if cfg.side < 2 or cfg.dt_us <= 0 or cfg.samples < 2:
        raise ValueError("side and samples must be at least two, dt_us positive")
    with jax.enable_x64():
        grid = lattice.Lattice.rectangular((cfg.side, cfg.side), pbc=False)
        n = grid.n_sites
        coupling = lattice.power_law_coupling(
            grid, exponent=3.0, strength=2 * np.pi * 0.25
        )
        obs = conditional_xy.trajectory_grid(
            coupling, cfg.dt_us, cfg.samples, dmax=cfg.cutoff, variant=cfg.variant
        )
        pol, vy, yz, xi, pops, missing = jax.device_get(obs)
    if not np.all(np.isfinite(xi)) or xi.min() <= 0:
        raise FloatingPointError("nonphysical or unresolved squeezing")
    np.testing.assert_allclose(pops.sum(-1), 1.0, atol=1e-10, rtol=0)
    np.testing.assert_allclose([pol[0], vy[0], yz[0], xi[0]], [1, 1, 0, 1], atol=1e-10)
    t = cfg.dt_us * np.arange(cfg.samples)
    db = 10 * np.log10(xi)
    i = int(np.argmin(db))
    arrays = dict(
        t_us=t,
        M=pol,
        var_y=vy,
        cov_yz=yz,
        V=xi * pol**2,
        xi2=xi,
        dB=db,
        populations=pops,
        missing=missing,
    )
    metrics = dict(
        atoms=n,
        min_dB=float(db[i]),
        t_us=float(t[i]),
        polarization=float(pol[i]),
        number_tail=float(missing[i]),
        optimum_at_edge=i in (0, len(t) - 1),
    )
    return metrics, arrays


def main(cfg: Quench):
    run = cache_or_run(
        cfg, lambda target: calculate(cfg, target), root=Path(__file__).parent / "runs"
    )
    print(run.id, run.metrics)


if __name__ == "__main__":
    run_cli(Quench, main)
