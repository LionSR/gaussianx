r"""Table I and Figs. 2–4 and 6–9 of Christianen, Cirac and Schmidt, `arXiv:2108.03175`: polarons and clusters.

A light impurity attracts bosons by a contact interaction with the scattering length $a < 0$ and the momentum cutoff
$\Lambda$. `gaussianx.models.bose_polaron.spherical` explains the model and its Gaussian states. Units are those of
$\Lambda = m = 1$ with the mass $m$ of a boson, and `spacing` stands for $n_0^{-1/3}$. Run from the repository root::

    python benchmarks/bose_polaron/reproduce_2108_03175.py --workers 4        # all runs
    python benchmarks/bose_polaron/reproduce_2108_03175.py --figures clusters
    python benchmarks/bose_polaron/reproduce_2108_03175.py --stage collect    # the data files and the figures

A name after `--figures` is that of a data file in `data_2108/`. `--stage plot` only draws the figures
(`figures_2108.py`). Fig. 1 of the paper is a sketch, and Fig. 5 is about the dynamical instability of the polaron,
which is not computed here.
"""

from collections.abc import Sequence
from copy import replace
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from figures_2108 import FIGURES

from gaussianx import plotting
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli
from gaussianx.models import bose_polaron as bp

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_2108"
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/christianen_bose_polaron"
UNITS = {"units": "Lambda = m = hbar = 1"}

LI_CS, LI_NA = 6.0 / 133.0, 6.0 / 23.0  # mass of the impurity over that of a boson
TABLE_I = {168: -5.20, 133: -5.69, 87: -6.91, 41: -11.1, 23: -19.0, 7: -135.0}  # mass number of the boson, a_-
# Rounded numbers give the runs the same names on every machine.
NUMBERS = [round(0.5 * 2.0 ** (k / 3), 4) for k in range(-7, 21)]  # bosons in a cluster, with all powers of two
SPACINGS = np.geomspace(2.0, 400.0, 31).round(2).tolist()
WIDE_SPACINGS = np.geomspace(5.0, 1000.0, 31).round(2).tolist()


# --- Runs ---


class Trimer(Config):
    """Threshold of the trimer of a Li atom and two bosons, with all partial waves and with those up to l = 10."""

    boson: int

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        M = 6.0 / self.boson
        up_to_10 = bp.efimov_trimer_threshold(M, l_max=10)
        return {"a_minus": bp.efimov_trimer_threshold(M), "a_minus_lmax10": up_to_10}, {}


class Cluster(Config):
    """Cluster of `N` bosons around a Li atom in Cs, from a = -8 to the weakest attraction that binds it."""

    N: float

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre((0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0))
        critical, _ = bp.vacuum_cluster_critical_a(LI_CS, self.N, grid)
        lengths = -np.geomspace(8.0, -critical, 33)
        lengths[-1] = critical
        found = [bp.solve_vacuum_cluster(LI_CS, a, self.N, grid) for a in lengths]
        arrays = {name: np.array([cluster.aux[name] for cluster in found]) for name in found[0].aux}
        return {}, {"a": lengths, "E": np.array([cluster.objective for cluster in found]), **arrays}


class Polaron(Config):
    """Stationary states of an impurity in a condensate, from a weak attraction to the breakdown of the polaron."""

    M_over_m: float
    a_B: float
    spacing: float
    l_max: int = 9

    def model(self) -> bp.SphericalBosePolaron:
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(n_per_segment=4)
        return bp.SphericalBosePolaron(self.M_over_m, -1.0, self.spacing**-3, self.a_B, grid, self.l_max)

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        curve = self.model().stationary_states(growth=1.05).checked()
        return {"residual": max(curve.residual)}, curve.aux


# --- Files ---


def trimers(runs: Sequence[Run]) -> pd.DataFrame:
    r"""Table I, and the limit $a_c$ of the scattering length that binds a cluster of very many bosons."""
    table = pd.DataFrame([run.metrics for run in runs])[["a_minus", "a_minus_lmax10"]]
    table.insert(0, "boson", [run.config.boson for run in runs])
    table.insert(1, "M_over_m", 6.0 / table["boson"])
    return table.assign(a_minus_paper=table["boson"].map(TABLE_I), a_c_limit=-0.5 * math.pi * table["M_over_m"])


def clusters(runs: Sequence[Run]) -> xr.Dataset:
    r"""Figs. 2–4: energies and radii of the clusters. The last scattering length of each is the critical one."""
    arrays = [run.load_arrays() for run in runs]
    data = {name: (("N", "point"), np.stack([a[name] for a in arrays])) for name in arrays[0]}
    return xr.Dataset(data, {"N": [run.config.N for run in runs]}, UNITS | {"M_over_m": LI_CS})


def polaron_and_mean_field(run: Run, n: int, a_max: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The polaron up to its breakdown, and coherent states at these scattering lengths and at 60 up to `a_max`."""
    states = bp.stable_branches(**run.load_arrays())[0].sample(n)
    states["a"] = np.concatenate([1.0 / states.pop("inv_a"), np.linspace(0.0, a_max, 61)[1:]])
    model = run.config.model()
    coherent = jax.vmap(lambda a: replace(model, a=a).mean_field())(jnp.asarray(states["a"]))
    return states, jax.device_get(coherent)


def phase_map(runs: Sequence[Run]) -> xr.Dataset:
    """Figs. 6, 8 and 9: the free impurity and 80 states of the polaron up to its breakdown, for every density.

    `a_all` is a grid of scattering lengths beyond the breakdown, too, for the residue of the coherent states.
    """
    first, columns = runs[0].config, {name: [] for name in ("a", "Z", "N_ex", "E", "E_MF", "Z_MF")}
    a_max = -6.0 if first.M_over_m == LI_CS else -20.0
    for run in runs:
        states, coherent = polaron_and_mean_field(run, 80, a_max)
        for name, free in (("a", 0.0), ("Z", 1.0), ("N_ex", 0.0), ("E", 0.0)):
            columns[name].append(np.concatenate([[free], states[name][:80]]))
        columns["E_MF"].append(np.concatenate([[0.0], coherent["E"][:80]]))
        columns["Z_MF"].append(np.concatenate([[1.0], coherent["Z"][80:]]))
    data = {name: (("spacing", "point"), np.stack(values)) for name, values in columns.items() if name != "Z_MF"}
    data["Z_MF"] = ("spacing", "a_all"), np.stack(columns["Z_MF"])
    coords = {"spacing": [run.config.spacing for run in runs], "a_all": np.linspace(0.0, a_max, 61)}
    return xr.Dataset(data, coords, UNITS | {"M_over_m": first.M_over_m, "a_B": first.a_B})


def excitations(runs: Sequence[Run]) -> pd.DataFrame:
    r"""Fig. 7: number of excitations of the polaron up to its breakdown, and of the coherent states up to a = -6."""
    tables = []
    for run in runs:
        states, coherent = polaron_and_mean_field(run, 120, -6.0)
        N_ex = np.full(len(states["a"]), math.nan)
        N_ex[:120] = states["N_ex"]
        table = pd.DataFrame({"a": states["a"], "N_ex": N_ex, "N_ex_MF": coherent["N_ex"]})
        table = table[np.isfinite(N_ex) | (table["a"] < states["a"][119])]
        table.insert(0, "a_B", run.config.a_B)
        table.insert(1, "spacing", run.config.spacing)
        tables.append(table)
    return pd.concat(tables)


def files() -> dict[str, tuple]:
    """Runs of every data file, and the function that makes the file of them."""
    return {
        "table1_trimers.csv": ([Trimer(boson=boson) for boson in TABLE_I], trimers),
        "clusters.nc": ([Cluster(N=N) for N in NUMBERS], clusters),
        "li_cs_weak.nc": ([Polaron(M_over_m=LI_CS, a_B=0.01, spacing=s) for s in SPACINGS], phase_map),
        "li_cs_strong.nc": ([Polaron(M_over_m=LI_CS, a_B=0.1, spacing=s) for s in SPACINGS], phase_map),
        "li_na.nc": ([Polaron(M_over_m=LI_NA, a_B=0.1, spacing=s, l_max=6) for s in WIDE_SPACINGS], phase_map),
        "fig7_excitations.csv": (
            [
                Polaron(M_over_m=LI_CS, a_B=a_B, spacing=s)
                for a_B in (0.01, 0.1)
                for s in (5.0, 10.0, 20.0, 50.0, 100.0)
            ],
            excitations,
        ),
    }


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        pdf, webp = HERE / f"fig_2108_{name}.pdf", ASSETS / f"repro_2108_fig{name}.webp"
        plotting.savefig(draw(*(read_data(DATA / source) for source in sources)), pdf, webp=webp, close=True)


def main(options: SweepOptions) -> None:
    make_files(files(), DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
