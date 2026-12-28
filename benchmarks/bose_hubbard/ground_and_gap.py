r"""Ground-state energies and the gap at zero momentum: the data of Figs. 1 and 4 of `arXiv:1907.04837`.

    python benchmarks/bose_hubbard/ground_and_gap.py --stage run --workers 4
    python benchmarks/bose_hubbard/ground_and_gap.py --stage collect  # only the tables

`plot_gallery_figures.py` draws the figures. The DMRG energies of Fig. 1 need the `tn` extra.
"""

import math
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from gaussianx.experiment import Config, SweepOptions, make_files, run_cli
from gaussianx.lattice import Lattice, dispersion_cubic
from gaussianx.models import bose_hubbard as bh
from gaussianx.observable.low_rank import bh_isolated_modes
from gaussianx.operator import BoseHubbard
from pair_modes import response

HERE = Path(__file__).resolve().parent

SITES, COUPLINGS = 501, (1.0, 20.0)
SYMBOLS = tuple(np.round(-1.95 + 2 * np.arange(7), 2).tolist())  # chemical potentials of the symbols in Fig. 1

LATTICES = [(L,) for L in (101, 201, 501, 1001)] + [(L, L) for L in (11, 21, 51, 101)]
POINTS = 10 ** (0.1 + 0.2 * np.arange(19))  # values of 1/U at the corners of the lines in Fig. 4


class Chain(Config):
    """Ground-state energy of an open chain from the density-matrix renormalization group."""

    U: float
    mu: float
    sites: int
    bond_dimension: int = 48

    def compute(self, run) -> dict:
        from gaussianx import tn

        density = (self.mu + 2) / self.U  # of the coherent state from which the sweeps start
        cutoff = round(density + 4 * math.sqrt(density) + 4)
        numbers = np.arange(cutoff + 1)
        coherent = np.sqrt([density**n / math.factorial(n) for n in numbers])
        chain = Lattice.from_unit_cell([[1.0]], (self.sites,), pbc=False)
        sites = [tn.BosonSite(cutoff)] * self.sites
        found = tn.solve_dmrg2(
            BoseHubbard.from_lattice(chain, U=self.U, mu=self.mu),
            sites,
            p0=tn.product_state_mps(sites, [coherent] * self.sites),
            bond_dims=[8, 16, 32, self.bond_dimension],
            tol=1e-4,
            max_sweeps=20,
        ).checked()
        return {"energy": found.objective, "sweeps": found.steps, "cutoff": cutoff}


class EqualNorms(Config):
    """Gap at zero momentum if the pair of two quasiparticles without momentum has the norm of the other pairs."""

    shape: tuple[int, ...]

    def compute(self, run) -> tuple[dict, dict]:
        gaps = []
        for inverse_U in POINTS:
            state, _ = bh.solve_bloch_fixed_density(self.shape, 1 / inverse_U)
            gaps.append(np.nanmin(response(state, 1 / inverse_U, 0, published=True).omega) * inverse_U)
        return {}, {"gap": np.array(gaps)}


def energies(points) -> pd.DataFrame:
    """Energies per site of the coherent state, of the Bogoliubov theory and of the Gaussian state at pairs (U, μ)."""
    rows = []
    for U, mu in points:
        eps = dispersion_cubic((SITES,), mu=mu, J=1.0)
        state, bogoliubov = bh.solve_bloch(eps, (SITES,), U=U), bh.bogoliubov_ground_state(eps, U)
        rows.append(
            {
                "U": U,
                "mu": mu,
                "E_coh_per_site": float(bogoliubov["E_coh_per_site"]),
                "E_bog_per_site": float(bogoliubov["E_bog_per_site"]),
                "E_g_per_site": float(state.energy_from_dispersion(eps, U)) / SITES,
                "n0": float(state.beta0) ** 2 / SITES,
                "density": float(state.density),
            }
        )
    return pd.DataFrame(rows)


def symbols(runs) -> pd.DataFrame:
    """Energies per site at the symbols of Fig. 1.

    The difference of two open chains is the energy of a long chain without its ends. Together with the longer of both
    chains it also gives the energy of 100 sites, to which the published circles belong.
    """
    points = list(product(COUPLINGS, SYMBOLS))
    energy = {(run.config.U, run.config.mu, run.config.sites): run.metrics["energy"] for run in runs}
    half, whole = (np.array([energy[*point, sites] for point in points]) for sites in (24, 48))
    bulk = (whole - half) / 24
    return energies(points)[["U", "mu", "E_g_per_site"]].assign(
        E_dmrg_per_site=bulk, E_dmrg_100_sites=(whole + 52 * bulk) / 100
    )


def gaps(inverse_U) -> pd.DataFrame:
    """Lower edge of the pair continuum and lowest mode at zero momentum for one boson per site."""
    rows = []
    for shape in LATTICES:
        N = math.prod(shape)
        for x in inverse_U:
            state, mu = bh.solve_bloch_fixed_density(shape, 1 / x)
            modes = bh_isolated_modes(state, 1 / x, (0,) * len(shape))
            rows.append(
                {
                    "dim": len(shape),
                    "L": shape[0],
                    "N": N,
                    "inv_U": x,
                    "U": 1 / x,
                    "mu": mu,
                    "two_E0_over_U": modes["continuum_min"] * x,
                    "omega1_over_U": modes["omega_lowest_positive"] * x,
                    "asymptote": 2 * (2 / N) ** (1 / 3),  # Eq. (15)
                }
            )
    return pd.DataFrame(rows)


def published_gaps(runs) -> pd.DataFrame:
    table = gaps(POINTS)[["dim", "L", "inv_U", "two_E0_over_U", "omega1_over_U"]]
    return table.assign(equal_norms_over_U=np.concatenate([run.load_arrays()["gap"] for run in runs]))


FILES = {
    "fig1_ground.csv": (None, lambda: energies(product(COUPLINGS, np.linspace(-2, 10, 61)))),
    "fig1_symbols.csv": (
        [Chain(U=U, mu=mu, sites=sites) for U, mu, sites in product(COUPLINGS, SYMBOLS, (24, 48))],
        symbols,
    ),
    "fig4_higgs.csv": (
        None,
        lambda: gaps(np.union1d(np.geomspace(1.2, 5000, 38), [5, 10, 50, 100, 500, 1000])),
    ),
    "fig4_equal_norms.csv": ([EqualNorms(shape=shape) for shape in LATTICES], published_gaps),
}


def main(options: SweepOptions) -> None:
    make_files(FILES, HERE, options, root=HERE / "runs")


if __name__ == "__main__":
    run_cli(SweepOptions, main)
