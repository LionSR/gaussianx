r"""Fig. 6 of `arXiv:1805.05190`: evolution of a color flux string between two static charges in an SU(2) gauge theory.

    python benchmarks/lgt/reproduce_su2_dynamics.py --workers 3      # compute the evolutions
    python benchmarks/lgt/reproduce_su2_dynamics.py --stage collect  # write the tables and draw

`README.md` explains the settings. Energies are in units of the hopping.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

from figures_1805 import draw_fig6
from gaussianx import driver
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_arrays, run_cli
from gaussianx.models import lgt
from published_1805 import averaged, compare_in_time, compare_maps, published
from reproduce_su2_static import gauge_theory, vacuum

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SITES, SAMPLES = 100, 3000  # length of the chain, and number of intervals of 0.01 between the samples


def observe(state, H, initial) -> dict:
    static = H.static_correlations(state)
    return {"C2": jnp.sum(static.mutual), "flux": H.color_flux_sq(state), "energy": H.energy(state)}


class String(Config):
    """Evolution from the vacuum with two static charges in a singlet at the distance `L` in the middle of the chain."""

    m: float
    g: float
    L: int
    steps: int  # in the time 0.01

    def compute(self, run: Run) -> tuple[dict, dict]:
        first = (SITES - self.L) // 2  # counted from zero, as in the library
        s1, s2 = lgt.su2_singlet_sector(SITES)
        H = gauge_theory(SITES, self.m, self.g, n1=first, n2=first + self.L, s1=s1, s2=s2)
        evolution = driver.RealTime(H, vacuum(SITES, self.m, self.g, SITES).value, dt=0.01 / self.steps)
        steps = SAMPLES * self.steps
        return {}, run.trajectory(evolution, steps, observe, stride=self.steps, every=steps // 60)[1]


STRINGS = [
    String(m=0.5, g=1, L=25, steps=12),
    String(m=0.75, g=1.5, L=25, steps=30),
    String(m=0.75, g=1.5, L=15, steps=30),
]


def strings(runs: list[Run]) -> xr.Dataset:
    """The panels (a) to (c) with the flux, and below them (d) to (f) with the correlation C2 of the static charges."""
    configs, data = [run.config for run in runs], [run.results() for run in runs]
    fine = np.arange(SAMPLES + 1) / 100
    settings = {
        name: ("panel", [getattr(config, name) for config in configs], {"units": unit})
        for name, unit in (("m", "epsilon"), ("g", "epsilon"), ("L", "sites"))
    }
    return xr.Dataset(
        {
            "flux": (
                ("panel", "time", "link"),
                np.array([values["flux"][::10] for values in data], np.float32),
                {"long_name": "squared electric flux <L_n^2>"},
            ),
            "C2": (("panel", "fine_time"), np.array([values["C2"] for values in data]), {"long_name": "<q1 . q2>"}),
            "energy": (("panel", "fine_time"), np.array([values["energy"] for values in data]), {"units": "epsilon"}),
        },
        {
            "panel": ["6a", "6b", "6c"],
            "time": ("time", fine[::10], {"units": "1/epsilon"}),
            "fine_time": ("fine_time", fine, {"units": "1/epsilon"}),
            "link": ("link", np.arange(1, SITES), {"long_name": "number of the site to the left"}),
            **settings,
        },
    )


def agreement() -> pd.DataFrame:
    """Small differences grow in time, so that the windows are compared one by one."""
    data, windows = read_arrays(DATA / "fig6.nc"), [(0, 5), (5, 10), (10, 20), (20, 25), (25, 30)]
    times, rows = data["fine_time"].values, []
    for (figure, curve), points in published().query("figure.str.startswith('6')").groupby(["figure", "curve"]):
        ours = data["C2"].sel(panel={"6d": "6a", "6e": "6b", "6f": "6c"}[figure]).values
        if curve == "Gaussian, averaged":
            ours = averaged(times, ours, times)
        found = compare_in_time(times, ours, points["x"].values, points["y"].values, windows)
        rows += [{"figure": figure, "curve": curve, **row} for row in found]
    return pd.concat([compare_maps(data["flux"], windows), pd.DataFrame(rows)])


FILES = {"fig6.nc": (STRINGS, strings), "agreement_su2_dynamics.csv": (None, agreement)}


def plot() -> None:
    draw_fig6(read_arrays(DATA / "fig6.nc"), HERE / "fig6_su2_dynamics.pdf")


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
