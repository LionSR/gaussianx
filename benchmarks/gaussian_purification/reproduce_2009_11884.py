r"""Compute Tables V and VI of `arXiv:2009.11884` and the four examples in its notebook.

    python benchmarks/gaussian_purification/reproduce_2009_11884.py    # one minute

Writes the tables in `data`. Entropies are in nats.
"""

import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array
from jax.scipy.linalg import block_diag

from gaussianx import fock, vqs
from gaussianx.experiment import SweepOptions, make_files, read_data, run_cli
from gaussianx.gaussian import fermions, metaplectic
from gaussianx.lattice import circulant_matrix
from gaussianx.observable import purification as pur
from gaussianx.results import SolveResult

DATA = Path(__file__).resolve().parent / "data"

SITES = 100
DISTANCES = np.array([10, 30, 50, 70, 90])
SPLITS = {  # modes in A and in B: modes in A' and in B'
    (1, 1): ((1, 1), (2, 2)),  # the second pair is not in the paper
    (1, 2): ((1, 2), (2, 1)),
    (1, 3): ((1, 3), (2, 2), (3, 1)),
    (2, 2): ((1, 3), (2, 2), (3, 1)),
}


def scalar_field(mass: float = 0.1) -> Array:
    """Vacuum of the Klein-Gordon field on the ring, with the lattice spacing 1."""
    omega = np.sqrt(mass**2 + 4 * np.sin(np.pi * np.arange(SITES) / SITES) ** 2)
    return block_diag(*(circulant_matrix(np.fft.ifft(w).real) for w in (1 / omega, omega)))


def spin_chain(J: float, h: float, parity: int = 1) -> Array:
    """Lowest state of the transverse-field Ising ring with an even (1) or odd (-1) number of fermions."""
    shift = jnp.eye(SITES, k=-1).at[0, -1].set(-parity)
    return fermions.bipartite_ground_state(h * jnp.eye(SITES) - J * shift, parity=parity)


def table_v_state() -> Array:
    r"""State behind Table V (inferred), which is not a ground state.

    The notebook builds the critical state of odd parity with a phase that belongs to even parity. This
    multiplies its correlations over $r$ sites by $\cos(\pi r / N)$.
    """
    sites = np.arange(SITES)
    return spin_chain(1.0, 1.0, parity=-1) * np.tile(np.cos(np.pi * (sites[:, None] - sites) / SITES), (2, 2))


def intervals(state: Array, n_A: int, n_B: int, distance: int) -> Array:
    """The first `n_A` sites, and `n_B` sites that begin `distance` sites further."""
    start = n_A + distance
    return metaplectic.restrict_covariance(state, (*range(n_A), *range(start, start + n_B)))


def over_distances(function: Callable, state: Array, n_A: int, n_B: int):
    return jax.vmap(function)(jnp.stack([intervals(state, n_A, n_B, d) for d in DISTANCES]))


def all_purifications(state: Array) -> SolveResult:
    """Minima for two sites over all purifications with two modes, not only Gaussian ones."""
    pairs = [vqs.FermionGaussian(fermions.nambu_covariance(intervals(state, 1, 1, d))) for d in DISTANCES]
    rho = jnp.stack([fock.density_matrix(pair, fock.FermionFock(2)) for pair in pairs])
    return jax.vmap(partial(pur.exact_eop_fermion, n_A=1, n_B=1))(rho)


def minima() -> pd.DataFrame:
    """Entanglement of purification over the distance, with two bounds, and the spread between the starts."""
    curves = []

    def add(panel: str, curve: str, values, **columns) -> None:
        curves.append(pd.DataFrame({"panel": panel, "curve": curve, "x": DISTANCES, "y": values} | columns))

    def add_minima(panel: str, curve: str, found: SolveResult) -> None:
        starts = np.asarray(found.aux["start_objectives"])
        add(panel, curve, found.checked().objective, spread=np.ptp(starts, axis=1))

    critical, table_v = spin_chain(1.0, 1.0), table_v_state()
    add_minima("V", "non-Gaussian", all_purifications(table_v))
    add_minima("V", "Gaussian", over_distances(partial(pur.gaussian_eop_fermion, n_A=1, n_B=1), table_v, 1, 1))
    for panel, state, solve, bounds in (
        ("VI field", scalar_field(), pur.gaussian_eop_boson, pur.eop_analytical_bounds_boson),
        ("VI chain", critical, pur.gaussian_eop_fermion, pur.eop_analytical_bounds_fermion),
    ):
        for (n_A, n_B), ancillas in SPLITS.items():
            for n_Ap, n_Bp in ancillas:
                found = over_distances(partial(solve, n_A=n_A, n_B=n_B, n_Ap=n_Ap, n_Bp=n_Bp), state, n_A, n_B)
                add_minima(panel, f"{n_A}+{n_B} with {n_Ap}+{n_Bp}", found)
            limits = over_distances(partial(bounds, n_A=n_A, n_B=n_B), state, n_A, n_B)
            add(panel, f"{n_A}+{n_B} half mutual information", limits["mutual_info_half"])
            add(panel, f"{n_A}+{n_B} reflected entropy", limits["reflected"])
    add_minima("VI chain", "1+1 non-Gaussian", all_purifications(critical))
    return pd.concat(curves).round({"y": 12, "spread": 12})


def notebook() -> pd.DataFrame:
    """Minima for the examples in the notebook, and the limits of its convergence curves."""
    near_field = intervals(scalar_field(), 1, 3, 5)
    found = {
        "field entanglement": pur.gaussian_eop_boson(near_field, 1, 3),
        "field complexity": pur.gaussian_cop_boson(near_field),
        "chain entanglement": pur.gaussian_eop_fermion(intervals(spin_chain(1.7, 1.0), 1, 3, 1), 1, 3),
        "chain complexity": pur.gaussian_cop_fermion(intervals(spin_chain(2.5, 2.0), 1, 3, 5)),
    }
    published = read_data(DATA / "published.csv")
    rows = []
    for example, result in found.items():
        curve = published.loc[(published["panel"] == "notebook") & (published["curve"] == example), "y"].to_numpy()
        a, b, c = curve[-3:]
        # The notebook takes the real part of sqrt(i tr(ln^2 Delta) / 8), which is Eq. (180) divided by sqrt(2).
        minimum = result.checked().objective / (math.sqrt(2) if example == "chain complexity" else 1)
        limit = c - (c - b) ** 2 / (c - 2 * b + a)  # of a geometric series
        rows.append({  # the first value of the curve belongs to the start
            "example": example, "minimum": float(minimum), "iterations": len(curve) - 1, "published": c,
            "ratio": (c - b) / (b - a), "limit": limit,
        })
    return pd.DataFrame(rows).round({"minimum": 12, "published": 12, "ratio": 4, "limit": 12})


def agreement() -> pd.DataFrame:
    """Smallest and largest difference of the published values from ours."""
    published, ours = (read_data(DATA / name) for name in ("published.csv", "minima.csv"))
    both = published.merge(ours, on=["panel", "curve", "x"], suffixes=("_published", ""))
    difference = (both["y_published"] - both["y"]).groupby([both["panel"], both["curve"]], sort=False)
    return difference.agg(values="size", smallest="min", largest="max").round(11).reset_index()


FILES = {"minima.csv": (None, minima), "notebook.csv": (None, notebook), "agreement.csv": (None, agreement)}


class Options(SweepOptions):
    stage: Literal["run", "collect", "plot"] = "collect"  # everything is fast, and no run is kept


def main(options: Options) -> None:
    make_files(FILES, DATA, options)


if __name__ == "__main__":
    run_cli(Options, main)
