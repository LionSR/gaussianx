r"""Figures of Qu, Dolgirev, Demler and Shi, `arXiv:2209.10998v1`: an impurity in a two-dimensional Fermi gas.

`gaussianx.models.fermi_polaron` explains the model, whose states are Slater determinants in the frame of the impurity:
a polaron, or a molecule that binds one fermion. Momenta are in units of $k_F$, energies in units of $E_F$, and $x$
stands for $1 / (k_F a_{\mathrm{2D}})$. Run from the repository root::

    python benchmarks/fermi_polaron/reproduce_2d_figures.py --workers 4        # all runs
    python benchmarks/fermi_polaron/reproduce_2d_figures.py --figures fig2_3_radial
    python benchmarks/fermi_polaron/reproduce_2d_figures.py --stage collect    # the data files and the figures

A name after `--figures` is that of a data file in `data_2209/`. `--stage plot` only draws the figures
(`figures_2209.py`). Fig. 4 of the paper is a sketch.
"""

import math
from collections.abc import Sequence
from copy import replace
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
from figures_2209 import FIGURES
from jax import Array

from gaussianx import plotting
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli
from gaussianx.models import fermi_polaron as fp
from gaussianx.observable import spectra

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_2209"
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/dolgirev_qu_fermi_polaron"
UNITS = {"units": "k_F = 2 m = E_F = hbar = 1"}
SOLVER = {"tol": 1e-7, "max_steps": 2000}

STRENGTHS = np.r_[  # 1 / (k_F a_2D) in Figs. 2 and 3
    0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8,
    2.0, 2.15, 2.25, 2.4, 2.6, 2.8, 3.0, 3.25, 3.5, 3.75, 4.0,
]  # fmt: skip
TOTAL_MOMENTA = np.linspace(0.0, 1.5, 13)  # in Fig. 1


# --- Runs ---


class HeavyImpurity(Config):
    """Impurity with M = 5 m and a total momentum from 0 to 1.5 on the square grid of the paper.

    The polaron is continued from the Fermi sea at K = 0, and the molecule from K = 1 to both sides.
    """

    x: float

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        H = fp.FermiPolaron2DCartesian.box(self.x, m_imp=5.0, dp_over_kF=1.0 / 8.0, k_lam_over_kF=5.0)
        models = [H.with_params(K0=(K, 0.0)) for K in TOTAL_MOMENTA]
        follow, sea = partial(fp.follow_ground_state, **SOLVER), H.fermi_sea()
        _, molecule = models[8].starts()
        above = follow(models[8:], molecule)
        below = follow(models[7::-1], above[0].value)
        branches = follow(models, sea), below[::-1] + above
        return {}, {
            "energy": np.array([[ground.objective / H.E_F for ground in branch] for branch in branches]),
            "residue": np.array([[fp.residue(ground.value, sea) for ground in branch] for branch in branches]),
            "residual": np.array([[ground.residual for ground in branch] for branch in branches]),
        }


class RadialScan(Config):
    """Polaron and molecule at K = 0 on the grid p < `cutoff`, each continued along `STRENGTHS`."""

    cutoff: float
    modes_per_kF: int

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        grid = fp.FermiPolaron2DRadial.from_scattering(
            STRENGTHS[0], dp_over_kF=1.0 / self.modes_per_kF, k_lam_over_kF=self.cutoff
        )
        seas = grid.fermi_sea(), grid.fermi_sea(extra=1)
        models = [grid.with_scattering(x) for x in STRENGTHS]
        # The molecule has one more fermion, which would otherwise fill the next mode above the Fermi sea.
        reference = [grid.E_FS, grid.E_FS + float(grid.p[grid.N_F]) ** 2 / (2.0 * grid.m)]
        rows = []
        for H, *states in zip(models, *(fp.follow_ground_state(models, sea, **SOLVER) for sea in seas)):
            E_polaron, E_molecule = (
                (ground.objective - energy + H.E_B) / H.E_F for ground, energy in zip(states, reference)
            )
            polaron, molecule = (ground.value for ground in states)
            rows.append({
                "E_polaron": E_polaron,
                "E_molecule": E_molecule,
                "Z_polaron": fp.residue(polaron, seas[0]),
                "Z_molecule": fp.residue(molecule, seas[1]),
                "Z_B": fp.residue(molecule, fp.molecular_wavefunction_radial(H, kind="B", inv_kFa_X=4.0)),
                "Z_M": fp.residue(molecule, fp.molecular_wavefunction_radial(H, kind="M")),
                "residual": max(ground.residual for ground in states),
            })
        return {}, {name: np.array([float(row[name]) for row in rows]) for name in rows[0]}


class Quench(Config):
    """Evolution with the interaction `x` for the time 25 from the Fermi sea or from the molecule B.

    For x = 4, where the ground state is a molecule, the Fermi sea has one more fermion.
    """

    x: float
    start: Literal["sea", "molecule"]
    dt: float

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, Array]]:
        H = fp.FermiPolaron2DRadial.from_scattering(self.x, dp_over_kF=1.0 / 20.0, k_lam_over_kF=20.0)
        extra = 1 if self.start == "molecule" or self.x == 4.0 else 0
        state = fp.molecular_wavefunction_radial(H) if self.start == "molecule" else H.fermi_sea(extra)
        r = np.linspace(0.0, 0.3 if self.start == "molecule" else 0.2, 61)
        evolution = fp.evolve_ramsey(
            H, state, self.dt / H.E_F, round(25.0 / self.dt), order=2, n_fp=5,
            E_ref=H.E_FS + extra * H.E_F, observer=fp.density_profile_radial(H, r),
        )
        metrics = {"energy_drift": evolution.energy_drift, "unitarity_error": evolution.unitarity_error}
        return metrics, {"S": evolution.S, "r": r, "density": evolution.observed}


class CollectiveModes(Config):
    """Collective modes of the ground state for ten modes below k_F, with 45 empty orbitals in every channel."""

    state: Literal["free", "polaron", "molecule"]

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        x = 4.0 if self.state == "molecule" else 1.0
        H = fp.FermiPolaron2DRadial.from_scattering(x, dp_over_kF=0.1, k_lam_over_kF=10.0, n_lam=10)
        if self.state == "free":
            H = replace(H, g=0.0)
        ground = fp.ground_state(H, H.fermi_sea(extra=int(self.state == "molecule")), **SOLVER).checked()
        modes = fp.collective_modes(H, ground.value, max_empty=45) / H.E_F
        return {"residual": ground.residual}, {"modes": modes}


# --- Files ---


def heavy_impurity(runs: Sequence[Run]) -> xr.Dataset:
    """Fig. 1: energies and residues of both branches."""
    arrays = [run.load_arrays() for run in runs]
    data = {name: (("x", "branch", "K"), np.stack([a[name] for a in arrays])) for name in arrays[0]}
    coords = {"x": [run.config.x for run in runs], "branch": ["polaron", "molecule"], "K": TOTAL_MOMENTA}
    return xr.Dataset(data, coords, UNITS)


def radial_scans(runs: Sequence[Run]) -> pd.DataFrame:
    r"""Figs. 2 and 3: $E - E_{\mathrm{FS}} + E_B$ and residues, and the residues without cutoff and spacing.

    These follow from an expansion to first order in 1 / cutoff and in the spacing 1 / modes_per_kF.
    """
    grids = {(run.config.cutoff, run.config.modes_per_kF): pd.DataFrame(run.load_arrays()) for run in runs}
    limit = 3.0 * grids[40.0, 40] - grids[40.0, 20] - grids[20.0, 40]
    residues = [name for name in limit if name.startswith("Z_")]
    grids[math.inf, math.inf] = limit[residues].clip(0.0, 1.0)
    table = pd.concat(grids, names=["cutoff", "modes_per_kF"]).droplevel(-1).reset_index()
    names = ["E_polaron", "E_molecule", *residues, "residual"]
    return table.assign(x=np.tile(STRENGTHS, len(grids)))[["cutoff", "modes_per_kF", "x", *names]]


def quench(run: Run, omega: np.ndarray, eta: float, last: float) -> xr.Dataset:
    """Figs. 5 and 6: overlap, spectrum with the damping `eta`, and change of the density up to the time `last`.

    The paper does not give its damping.
    """
    S, r, density = (run.load_arrays()[name] for name in ("S", "r", "density"))
    t = run.config.dt * np.arange(len(S))
    A = np.asarray(spectra.absorption(S, t, omega, eta=eta))
    shown = slice(round(last / run.config.dt) + 1)
    change = (density[shown] - density[0]).astype(np.float32)
    data = {"S": ("t", S), "A": ("omega", A), "change": (("t_density", "r"), change)}
    coords = {"t": t, "omega": omega, "t_density": t[shown], "r": r}
    errors = {name: run.metrics[name] for name in ("energy_drift", "unitarity_error")}
    return xr.Dataset(data, coords, UNITS | {"x": run.config.x, "eta": eta} | errors)


def densities_of_states(runs: Sequence[Run]) -> xr.Dataset:
    """Fig. 7: density of the collective modes, broadened by Gaussians. The paper does not give their width."""
    omega, widths = np.linspace(0.0, 40.0, 801), [0.28, 0.22, 0.22]
    nu = [spectra.broadened_dos(run.load_arrays()["modes"], omega, width=s) for run, s in zip(runs, widths)]
    coords = {"state": [run.config.state for run in runs], "omega": omega, "width": ("state", widths)}
    data = {"nu": (("state", "omega"), nu), "residual": ("state", [run.metrics["residual"] for run in runs])}
    return xr.Dataset(data, coords, UNITS)


def files() -> dict[str, tuple]:
    """Runs of every data file, and the function that makes the file of them."""
    weak, strong = partial(Quench, x=1.0, dt=0.02), partial(Quench, x=4.0, dt=0.008)
    return {
        "fig1_heavy.nc": ([HeavyImpurity(x=x) for x in (1.1, 1.2, 1.3, 1.37, 1.4, 1.5)], heavy_impurity),
        "fig2_3_radial.csv": (
            [RadialScan(cutoff=k, modes_per_kF=n) for k, n in ((40.0, 20), (20.0, 40), (40.0, 40))], radial_scans
        ),
        "fig5_x1.nc": (
            weak(start="sea"), partial(quench, omega=np.linspace(-10.0, 40.0, 1501), eta=0.2, last=20.0)
        ),
        "fig5_x4.nc": (
            strong(start="sea"), partial(quench, omega=np.linspace(-40.0, 10.0, 1501), eta=0.14, last=4.0)
        ),
        "fig6_x1.nc": (
            weak(start="molecule"), partial(quench, omega=np.linspace(-10.0, 20.0, 1201), eta=0.14, last=2.5)
        ),
        "fig6_x4.nc": (
            strong(start="molecule"), partial(quench, omega=np.linspace(-40.0, -10.0, 1201), eta=0.14, last=2.5)
        ),
        "fig7_dos.nc": ([CollectiveModes(state=s) for s in ("free", "polaron", "molecule")], densities_of_states),
    }


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        pdf, webp = HERE / f"repro_2209_{name}.pdf", ASSETS / f"repro_2209_{name}.webp"
        plotting.savefig(draw(*(read_data(DATA / source) for source in sources)), pdf, webp=webp, close=True)


def main(options: SweepOptions) -> None:
    make_files(files(), DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
