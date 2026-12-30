r"""Figs. 1 to 3 of `arXiv:1805.05190`: string breaking in the Schwinger model with Gaussian states.

    python benchmarks/lgt/reproduce_u1.py --workers 6      # compute the energies and evolutions
    python benchmarks/lgt/reproduce_u1.py --stage collect  # write the tables and draw

`README.md` explains the settings. Sites are counted from one, as in the paper. In Fig. 1 energies and masses are in
units of the coupling, in Figs. 2 and 3 in units of the hopping.
"""

from copy import replace
from math import pi, sqrt
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

from figures_1805 import draw_fig1, draw_fig2_3
from gaussianx import driver, minimizers
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_arrays, run_cli
from gaussianx.models import lgt
from gaussianx.operator import Schwinger1D
from gaussianx.results import SolveResult
from gaussianx.transformations.gauge_1d import staggered_chain
from gaussianx.vqs import SlaterKet
from published_1805 import compare_curves, compare_maps, published

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def vacuum(H: Schwinger1D) -> SolveResult:
    """The ground state without static charges."""
    start = SlaterKet.fermi_sea(staggered_chain(H.N, H.eps, H.mass), H.N // 2)
    return minimizers.minimize(H, start, tol=1e-10, max_steps=2000).checked()


def with_charges(H: Schwinger1D, Q: float, n1: int, n2: int) -> Schwinger1D:
    """Add the static charges Q on the site `n1` and -Q on the site `n2`."""
    return replace(H, q_ext=jnp.zeros(H.N).at[jnp.array([n1 - 1, n2 - 1])].set(jnp.array([Q, -Q])))


# ---------------------------------------------------------------------------
# Static potential, Fig. 1
# ---------------------------------------------------------------------------


@jax.jit
def lowest(H: Schwinger1D, starts: SlaterKet) -> SolveResult:
    return minimizers.minimize_multistart(H, starts, tol=1e-9, max_steps=2000)


class Potential(Config):
    """Energy of the static charges Q and -Q at all odd distances from `shortest` to `longest`."""

    x: float  # 1 / (a g)**2 for the lattice spacing a and the coupling g
    m: float
    Q: float
    N: int  # length of the chain
    n1: int  # site of the charge Q
    shortest: int = 1
    longest: int = 149

    def compute(self, run: Run) -> tuple[dict, dict]:
        H = Schwinger1D(self.N, sqrt(self.x) / 2, self.m, self.x**-0.25)
        bare = vacuum(H)
        distances, last, results = np.arange(self.shortest, self.longest + 1, 2), bare.value, []
        for L in distances:
            n1, n2 = self.n1, self.n1 + int(L)
            screened = [lgt.u1_screened_charges(self.N, n1 - 1, n2 - 1, pairs) for pairs in range(1, int(self.Q) + 1)]
            starts = jax.tree.map(lambda *kets: jnp.stack(kets), bare.value, last, *screened)
            found = lowest(with_charges(H, self.Q, n1, n2), starts).checked()
            last = found.value
            results.append((found.objective - bare.objective, found.residual))
        V, residual = map(np.array, zip(*results, strict=True))
        return {"energy": bare.objective}, {"L": distances, "V": V, "residual": residual}


POTENTIALS = {
    # README.md explains how the lengths of the chains follow from the published lines.
    "1a": [
        Potential(x=100, m=0, Q=1, N=350, n1=100),
        Potential(x=400, m=0, Q=1, N=440, n1=180, longest=91),
        Potential(x=400, m=0, Q=1, N=510, n1=180, shortest=93, longest=151),
        Potential(x=400, m=0, Q=1, N=600, n1=180, shortest=153, longest=241),
        Potential(x=400, m=0, Q=1, N=700, n1=200, shortest=243, longest=299),
    ],
    "1b": [Potential(x=100, m=m, Q=1, N=350, n1=100) for m in (0.125, 0.25, 0.5, 0.75, 1, 2)],
    "1c": [Potential(x=100, m=1, Q=Q, N=350, n1=100, longest=103) for Q in (1.75, 2.5, 3.25)],
}


def potentials(runs: dict[str, list[Run]]) -> pd.DataFrame:
    """The curves of Fig. 1, with the distance L g in the column x.

    In (a) y is the deviation of V / g from its value far apart in the continuum, else y = V / g.
    """
    tables = []
    for panel, group in runs.items():
        for c, data in ((run.config, run.results()) for run in group):
            name = {"1a": f"x = {c.x:g}", "1b": f"m/g = {c.m:g}", "1c": f"Q/g = {c.Q:g}"}[panel]
            V = data["V"]
            curve = {"x": data["L"] / sqrt(c.x), "y": abs(sqrt(pi) / 2 - V) if panel == "1a" else V}
            solve = {"V": V, "N": c.N, "residual": data["residual"]}
            tables.append(pd.DataFrame({"figure": panel, "curve": f"Gaussian, {name}", **curve, **solve}))
    return pd.concat(tables)


# ---------------------------------------------------------------------------
# Electric flux in real time, Figs. 2 and 3
# ---------------------------------------------------------------------------

SITES, N1, N2 = 100, 40, 59
PANELS = ["2a", "2b", "2c", "3a", "3b", "3c", "3d", "3e", "3f"]


class Flux(Config):
    """Electric flux of a string between the sites 40 and 59 of 100 until the time 30.

    The string ends at static charges in the vacuum, or a fermion moves from one of these sites to the other in the
    vacuum or in the bare vacuum, the ground state without hopping.
    """

    string: Literal["static", "vacuum", "bare vacuum"]
    m: float
    g: float
    steps: int  # in the time 0.1

    def compute(self, run: Run) -> tuple[dict, dict]:
        H = Schwinger1D(SITES, 1.0, self.m, self.g)
        state = lgt.u1_bare_vacuum(SITES) if self.string == "bare vacuum" else vacuum(H).value
        if self.string == "static":
            H = with_charges(H, 1.0, N1, N2)
        else:
            state = lgt.u1_string(state, N1 - 1, N2 - 1)

        def observe(state, H, initial):
            return {"flux": H.electric_flux(state), "energy": H.energy(state)}

        evolution = driver.RealTime(H, state, dt=0.1 / self.steps)
        return {}, evolution.trajectory(300 * self.steps, observe, stride=self.steps)[1]


FLUXES = [
    Flux(string=string, m=m, g=g, steps=steps)
    for string in ("static", "vacuum", "bare vacuum")
    for m, g, steps in ((0, 0, 5), (0.1, 1, 20), (3, 3.5, 50))
]


def fluxes(runs: list[Run]) -> xr.Dataset:
    configs, data = [run.config for run in runs], [run.results() for run in runs]
    flux = np.array([values["flux"] for values in data], np.float32)
    return xr.Dataset(
        {
            "flux": (("panel", "time", "link"), flux, {"long_name": "electric flux <L_n>"}),
            "energy": (("panel", "time"), np.array([values["energy"] for values in data]), {"units": "epsilon"}),
        },
        {
            "panel": PANELS,
            "string": ("panel", [config.string for config in configs], {"long_name": "ends or background"}),
            "time": ("time", np.arange(301) / 10, {"units": "1/epsilon"}),
            "link": ("link", np.arange(1, SITES), {"long_name": "number of the site to the left"}),
            "m": ("panel", [config.m for config in configs], {"units": "epsilon"}),
            "g": ("panel", [config.g for config in configs], {"units": "epsilon"}),
        },
    )


# ---------------------------------------------------------------------------


def agreement() -> pd.DataFrame:
    """Differences from the published curves of Fig. 1 and maps of Figs. 2 and 3.

    The published colors end at -1 and 1, so our flux is cut there.
    """
    flux = read_arrays(DATA / "fig2_3.nc")["flux"].clip(-1, 1)
    return pd.concat([compare_curves(pd.read_csv(DATA / "fig1.csv")), compare_maps(flux, [(0, 30)])])


FILES = {
    "fig1.csv": (POTENTIALS, potentials),
    "fig2_3.nc": (FLUXES, fluxes),
    "agreement_u1.csv": (None, agreement),
}


def plot() -> None:
    draw_fig1(pd.read_csv(DATA / "fig1.csv"), published(), HERE / "fig1_u1_potential.pdf")
    draw_fig2_3(read_arrays(DATA / "fig2_3.nc")["flux"], HERE / "fig2_3_u1_dynamics.pdf")


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
