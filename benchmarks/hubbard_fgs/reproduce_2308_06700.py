r"""Figs. 1 to 6 of `arXiv:2308.06700`: Gaussian states of the Hubbard model on rings and squares.

    python benchmarks/hubbard_fgs/reproduce_2308_06700.py --workers 4      # compute the states of Fig. 6
    python benchmarks/hubbard_fgs/reproduce_2308_06700.py --stage collect  # compute the others, write tables, draw

`README.md` explains the settings. Energies are in units of the hopping. The filling `rho` counts the electrons per site
and spin, and the interaction `U` is negative for attraction.
"""

from copy import replace
from functools import partial
from math import gcd
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from figures_2308 import draw
from gaussianx.experiment import Config, Run, SweepOptions, make_files, run_cli
from gaussianx.gaussian import fermions
from gaussianx.lattice import Lattice, dispersion_cubic
from gaussianx.minimizers import ImaginaryTimeFlow, ManifoldProblem, minimize
from gaussianx.models.hubbard_equilibrium import fixed_filling
from gaussianx.models.hubbard_fgs import (
    exact_1d_attractive_bethe_ansatz,
    exact_two_body_binding_energy_1d,
    exact_two_body_binding_energy_2d,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RINGS, SQUARES = (20, 40, 60), (4, 6, 8, 10)  # sites of a ring, and along the side of a square
COUPLINGS = np.arange(-12.0, 1)
CURVE = ["panel", "method", "L", "rho"]  # names a curve, as in the table of the published ones


def curve(panel: str, method: str, L: int, rho: float, U, value) -> pd.DataFrame:
    return pd.DataFrame({"panel": panel, "method": method, "L": L, "rho": rho, "U": U, "value": np.asarray(value)})


def band(L: int, dim: int) -> jax.Array:
    return dispersion_cubic((L,) * dim, double_bonds=False)


# ---------------------------------------------------------------------------
# Equal numbers of both spins, Figs. 1 to 5
# ---------------------------------------------------------------------------


def paired(L: int, dim: int, rho: float, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Energy per site and double occupancy of the lowest Gaussian state."""
    states, _ = jax.vmap(lambda u: fixed_filling(band(L, dim), u, rho))(jnp.asarray(U))
    return np.asarray(states.energy) / L**dim, np.asarray(states.double_occupancy)


def bethe_ansatz(L: int, up: int, down: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact energy per site and double occupancy of a ring, in place of the published MPS results."""
    states = [exact_1d_attractive_bethe_ansatz(L, up, down, U) for U in COUPLINGS]
    return np.array([state.energy_per_site for state in states]), np.array([state.double_occupancy for state in states])


def monte_carlo(L: int, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """Energy per site and double occupancy of a square from `projector_analysis.py`, with free electrons for U = 0."""
    table = pd.read_csv(HERE / "projector_production.csv").query("L == @L and rho == @rho").sort_values("U")
    energy, double = paired(L, 2, rho, np.zeros(1))
    return np.append(table["e"], energy), np.append(table["d"], double)


def two_electrons() -> pd.DataFrame:
    """Binding energies of Fig. 1."""
    curves, U = [], np.arange(-10.0, 1)
    for panel, dim, sizes, exact, end in (
        ("1a", 1, RINGS, exact_two_body_binding_energy_1d, -9.95),
        ("1b", 2, SQUARES, exact_two_body_binding_energy_2d, -9.9),
    ):
        for L in sizes:
            energy, _ = paired(L, dim, 1 / L**dim, U)
            binding = -(L**dim * energy + 4 * dim)
            curves.append(curve(panel, "FGS", L, np.nan, U, binding))
            # The lines of the published inset join the integer couplings.
            curves.append(curve(panel, "inset", L, np.nan, [-10, end], np.interp([-10, end], U, binding)))
        halves = np.arange(-20, 1) / 2
        curves.append(curve(panel, "infinite", 0, np.nan, halves, [exact(u) for u in halves]))
    return pd.concat(curves)


def equal_fillings() -> pd.DataFrame:
    """Energies, double occupancies and errors of Figs. 2 to 5."""
    curves = []
    for rho, energies, errors in ((0.25, "a", "c"), (0.5, "b", "d")):
        for dim, sizes, (first, second), method in ((1, RINGS, "23", "exact"), (2, SQUARES, "45", "QMC")):
            for L in sizes:
                energy, double = paired(L, dim, rho, COUPLINGS)
                n = round(rho * L)
                reference, reference_double = bethe_ansatz(L, n, n) if dim == 1 else monte_carlo(L, rho)
                if L == sizes[-1]:
                    curves.append(curve(first + energies, "FGS", L, rho, COUPLINGS, energy))
                    curves.append(curve(first + energies, method, L, rho, COUPLINGS, reference))
                curves.append(curve(first + errors, "error", L, rho, COUPLINGS, abs(energy / reference - 1)))
                curves.append(curve(second + energies, "FGS", L, rho, COUPLINGS, double))
                curves.append(curve(second + energies, method, L, rho, COUPLINGS, reference_double))
    for rho in np.arange(1, 9) / 20:
        U = COUPLINGS[:11]
        curves.append(curve("5c", "FGS", 10, rho, U, paired(10, 2, rho, U)[1]))
        curves.append(curve("5c", "limit", 10, rho, [-np.inf, 0], [rho, rho**2]))
    return pd.concat(curves)


# ---------------------------------------------------------------------------
# Different numbers of both spins, Fig. 6
# ---------------------------------------------------------------------------

STARTS = 8


def unit_cells(L: int, dim: int, period: int) -> Lattice:
    """The ring or the square as a lattice of unit cells with `period` sites along each side."""
    sites = np.array(list(np.ndindex((period,) * dim)))
    return Lattice.from_unit_cell(period * np.eye(dim), (L // period,) * dim, basis=sites / period)


def plane_waves(h: jax.Array, n: int) -> jax.Array:
    """Density matrices at all reduced momenta with `n` electrons of each spin, which fill one band after the other."""
    levels, waves = jnp.linalg.eigh(h)
    bands = np.broadcast_to(np.arange(levels.shape[1]), levels.shape)
    filled = np.zeros(levels.size)
    filled[np.lexsort((np.ravel(levels), bands.ravel()))[:n]] = 1
    return jnp.kron(jnp.eye(2), (waves * filled.reshape(levels.shape)[:, None]) @ waves.conj().mT)


def double_occupancy(C: jax.Array) -> jax.Array:
    """Of every site in the unit cell, from the density matrix of its two spins and Wick's theorem."""
    cells, sites = len(C), C.shape[1] // 2
    spins = jnp.einsum("ksxtx->xst", C.reshape(cells, 2, sites, 2, sites)) / cells
    return (spins[:, 0, 0] * spins[:, 1, 1] - spins[:, 0, 1] * spins[:, 1, 0]).real


def total_energy(C: jax.Array, h: jax.Array, U) -> jax.Array:
    return jnp.sum(jnp.kron(jnp.eye(2), h) * C.mT).real + len(C) * U * jnp.sum(double_occupancy(C))


def velocity(C: jax.Array, h: jax.Array, U) -> jax.Array:
    """Imaginary-time evolution with the mean-field Hamiltonian, which is the derivative of the energy."""
    return fermions.imaginary_time_rhs(C, -jax.grad(total_energy)(C, h, U).conj())


def purify(C: jax.Array) -> jax.Array:
    """Remove the numerical errors of a projector to first order."""
    return C @ C @ (3 * jnp.eye(C.shape[-1]) - 2 * C)


def relax(key, U, h: jax.Array, waves: jax.Array, mixed: bool) -> dict:
    """Rotate the plane waves at random by a small angle and follow the imaginary-time evolution until it stops."""
    cells, sites = h.shape[:2]
    if mixed:
        turn = fermions.small_unitary_rotation(2 * sites, key, h.dtype, 0.01, batch_shape=(cells,))
    else:
        blocks = fermions.small_unitary_rotation(sites, key, h.dtype, 0.01, batch_shape=(2, cells))
        turn = fermions.spin_block_orbitals(*blocks)
    start = turn @ waves @ turn.conj().mT
    problem = replace(
        ManifoldProblem.from_state(partial(total_energy, h=h, U=U), start), flow_fn=partial(velocity, h=h, U=U)
    )
    end = minimize(problem, start, ImaginaryTimeFlow(0.1, 1e-7, 20000, retract_every=1, retract_fn=purify))
    return {
        "energy": end.objective / (cells * sites),
        "double_occupancy": jnp.mean(double_occupancy(end.value)),
        "residual": end.residual,
        "plane_waves": total_energy(waves, h, U) / (cells * sites),
    }


class Waves(Config):
    """States of the repulsive model with `n` electrons of each spin, from several starts for U = 1, ..., 12."""

    L: int
    dim: int
    n: int

    def compute(self, run: Run) -> tuple[dict, dict]:
        # On a ring, the unit cell is the shortest one that contains whole periods of a wave with the momentum 2 k_F.
        period = self.L // gcd(self.L, self.n) if self.dim == 1 else 2
        lattice = unit_cells(self.L, self.dim, period)
        h = lattice.bloch_hopping(lattice.momenta)
        start, U = (axis.ravel() for axis in np.mgrid[:STARTS, 1:13])
        keys = jax.random.split(jax.random.key(0), len(U))
        solve = partial(relax, h=h, waves=plane_waves(h, self.n), mixed=self.dim == 2)
        ends = jax.jit(lambda *grid: jax.lax.map(lambda point: solve(*point), grid))(keys, U.astype(float))
        return {"period": period}, {"U": U, "start": start, **ends}


WAVES = [
    *(Waves(L=L, dim=1, n=n) for L, n in ((40, 5), (60, 15), (40, 15), (60, 30))),
    *(Waves(L=10, dim=2, n=n) for n in (5, 13, 25, 50)),
]


def waves(runs: list[Run]) -> pd.DataFrame:
    columns = "dim", "L", "n", "period", "U", "start", "energy", "double_occupancy", "residual", "plane_waves"
    return pd.concat(pd.DataFrame({name: data[name] for name in columns}) for data in map(Run.results, runs))


def different_fillings() -> pd.DataFrame:
    """Curves of Fig. 6 from the lowest state for every coupling, with free electrons for U = 0."""
    table, curves = pd.read_csv(DATA / "waves.csv"), []
    lowest = table.loc[table.groupby(["dim", "L", "n", "U"])["energy"].idxmin()]
    for (dim, L, n), states in lowest.groupby(["dim", "L", "n"]):
        rho = n / L**dim
        U = np.append(0.0, states["U"])
        repulsive = np.append(2 * np.sort(band(L, dim))[:n].sum() / L**dim, states["energy"])
        energy = (repulsive - rho * U)[::-1]  # of the attractive model with n and L**dim - n electrons of the two spins
        curves.append(curve("6a" if dim == 1 else "6c", "FGS", L, rho, COUPLINGS, energy))
        if dim == 1:
            exact, _ = bethe_ansatz(L, n, L - n)
            curves.append(curve("6a", "exact", L, rho, COUPLINGS, exact))
            curves.append(curve("6b", "error", L, rho, COUPLINGS, abs(energy / exact - 1)))
        elif rho == 0.5:
            curves.append(curve("6d", "FGS", L, rho, U, np.append(rho**2, states["double_occupancy"])))
    return pd.concat(curves)


# ---------------------------------------------------------------------------
# Tables and figures
# ---------------------------------------------------------------------------


def figures() -> pd.DataFrame:
    return pd.concat([two_electrons(), equal_fillings(), different_fillings()])


def agreement() -> pd.DataFrame:
    """Distances of the published points from ours in the units of the figures, and how many are within the reading."""
    ours = pd.read_csv(DATA / "figures.csv").replace({"method": {"exact": "MPS"}})
    points = pd.read_csv(HERE / "published_2308_06700.csv").merge(ours, "left", [*CURVE, "U"], validate="one_to_one")
    if points["value"].isna().any():
        raise ValueError("a published point has no counterpart")
    distance = abs(points["value"] - points["published"])
    points = points.assign(distance=distance, square=distance**2, agree=distance <= points["reading"])
    table = points.groupby(CURVE, sort=False, dropna=False).agg(
        points=("U", "size"), agree=("agree", "sum"), rms=("square", "mean"), largest=("distance", "max")
    )
    return table.assign(rms=np.sqrt(table["rms"])).reset_index()


FILES = {"waves.csv": (WAVES, waves), "figures.csv": (None, figures), "agreement.csv": (None, agreement)}


def plot() -> None:
    draw(pd.read_csv(DATA / "figures.csv"), HERE)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
