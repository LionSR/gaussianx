r"""Self-bound dipolar condensates in Gaussian states: data and figures of `arXiv:2002.11298`.

    python benchmarks/dipolar_bec/reproduce_2002_11298.py --stage run --workers 4
    python benchmarks/dipolar_bec/reproduce_2002_11298.py --stage collect  # the tables and the figures
    python benchmarks/dipolar_bec/reproduce_2002_11298.py --stage plot     # only the figures

Y. Wang, L. Guo, S. Yi, and T. Shi, *Theory for self-bound states of dipolar Bose–Einstein condensates*, Phys. Rev.
Research **2**, 043074 (2020). `figures_2002.py` draws the figures from the files in `data/`.
`digitize_2002_11298.py` reads the published values, which `agreement.csv` compares with ours.

The numbers depend on the grid, on the mass and on the angular momenta of the squeezed modes, which the paper does not
state. The choices below follow from its numbers (README.md).
"""

import copy
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from jax import Array
from scipy.optimize import bisect

from figures_2002 import FIGURES, boundary
from gaussianx import plotting
from gaussianx.experiment import Config, SweepOptions, make_files, read_data, records, run_cli, stacked
from gaussianx.geometry.tangent import symmetric_function
from gaussianx.models import dipolar_bec as db
from gaussianx.observable.spectra import first_downward_zero
from gaussianx.results import SolveResult

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

PROTON_MASS = 1.67262192369e-27  # kg
DY164 = db.DipolarSpecies.from_moment(164 * PROTON_MASS, 9.93)
DY162 = db.DipolarSpecies(162 * PROTON_MASS, 129.0)
DY162_EGPE = db.DipolarSpecies(162 * db.ATOMIC_MASS, 131.0)

# The spacing of the nodes follows the cloud: the box has these multiples of the root mean squares of ρ and z.
NODES, BOX = (16, 20), np.array([7.5, 5.4])
EGPE_NODES, EGPE_BOX = (20, 28), np.array([8.0, 6.0])

# Coherent fraction and lengths in µm of a Gaussian cloud of 1000 atoms, from which a minimization starts.
LIQUID, GAS = (0.92, 0.075, 0.8), (0.45, 0.12, 1.1)

RATIOS = np.r_[1 / 2.4, np.arange(84, 125) / 200, np.arange(63, 84) / 100]  # a_s / a_dd of the published points
EPS_DD = tuple((1 / RATIOS).round(6).tolist())
UNITS = {
    "f_c": "1",
    "log10_n_peak": "decimal logarithm of the density in m^-3",
    "sigma_rho": "µm",
    "modes": "1",
    "kinetic": "1e-6 ħ^2 / (M a_B^2) per atom",
    "two_body": "1e-6 ħ^2 / (M a_B^2) per atom",
    "three_body": "1e-6 ħ^2 / (M a_B^2) per atom",
}


# ---------------------------------------------------------------------------
# Bound states
# ---------------------------------------------------------------------------


class Cloud(NamedTuple):
    grid: db.CylindricalDipolarGrid
    state: db.DipolarGSTState
    energies: np.ndarray | None = None  # kinetic, two-body and three-body, unknown for a start

    @property
    def energy(self) -> float:
        return float(np.sum(self.energies))

    @property
    def is_liquid(self) -> bool:
        """The coherent fraction is below 0.65 in the gas and above 0.8 in the liquid."""
        return bool(self.state.coherent_fraction() > 0.72)


def fit_box(
    solve: Callable[[db.CylindricalDipolarGrid, Any], SolveResult],
    atoms: Callable[[Any], Array],
    multiples: np.ndarray,
    grid: db.CylindricalDipolarGrid,
    start: Any,
) -> tuple[db.CylindricalDipolarGrid, SolveResult] | None:
    """Solve until the box has the size `multiples` times the root mean squares of ρ and z, within 1%.

    Every solution is the start of the next one in the box that fits it. A cloud without a bound state expands several
    times in every round. The result is `None` as soon as its box is ten times as large as the first one.
    """
    first = box = np.array([grid.R_max, grid.Z_max])
    for i in range(20):
        found = solve(grid, start).checked()
        fitting = multiples * np.asarray(grid.spread(atoms(found.value)))
        if np.allclose(fitting, box, rtol=0.01, atol=0):
            return grid, found
        if np.max(fitting / first) > 10:
            return None
        # Next to the transition full steps can go back and forth between two boxes.
        box = fitting if i < 3 else np.sqrt(box * fitting)
        grid = db.CylindricalDipolarGrid.create(grid.rho.size, grid.z.size, *box)
        start = found.value
    raise RuntimeError(f"The box did not settle: {box} and {fitting} µm.")


def guess(N: float, f_c: float, sigma_rho: float, sigma_z: float) -> Cloud:
    """Gaussian cloud in a box that fits it. The lengths are those of 1000 atoms at the same density."""
    sigma = np.array([sigma_rho, sigma_z]) * (N / 1000) ** (1 / 3)
    grid = db.CylindricalDipolarGrid.create(*NODES, *(BOX * sigma / [1, np.sqrt(2)]))
    return Cloud(grid, db.DipolarGSTState.gaussian(grid, N, f_c=f_c, sigma_r=sigma[0], sigma_z=sigma[1]))


def relax(species: db.DipolarSpecies, eps_dd: float, N: float, start: Cloud) -> Cloud | None:
    """Bound state next to `start`, or `None` if the cloud expands without limit."""
    couplings = species.couplings(eps_dd)

    def solve(grid, state):
        return db.solve_dipolar_gst(grid, state, N, *couplings, gtol=2e-4, max_steps=3000)

    if (bound := fit_box(solve, db.DipolarGSTState.atoms, BOX, start.grid, start.state)) is None:
        return None
    grid, found = bound
    return Cloud(grid, found.value, np.asarray(db.gst_energies(grid, found.value, *couplings)))


def lowest(species: db.DipolarSpecies, eps_dd: float, N: float) -> Cloud | None:
    """Bound state of lowest energy from a start in each phase."""
    clouds = [relax(species, eps_dd, N, guess(N, *start)) for start in (LIQUID, GAS)]
    return min(filter(None, clouds), key=lambda cloud: cloud.energy, default=None)


def ground_states(species: db.DipolarSpecies, points: Sequence[tuple[float, float]]) -> list[Cloud | None]:
    """Bound states of lowest energy at the points (eps_dd, N) of a line, which starts in the liquid if it crosses it.

    Next to the transition both phases are stable. So the line is followed from the liquid until no cloud is bound, and
    from the gas back into the liquid.
    """
    found = [None] * len(points)
    cloud = guess(points[0][1], *LIQUID)
    for i, point in enumerate(points):
        found[i] = cloud = relax(species, *point, cloud)
        if cloud is None:
            break
    gas = next((i for i, cloud in enumerate(found) if cloud and not cloud.is_liquid), 0)
    cloud = found[gas]
    for i in reversed(range(gas)):
        cloud = relax(species, *points[i], cloud)
        if cloud is None or cloud.is_liquid:
            break
        found[i] = min(found[i], cloud, key=lambda cloud: cloud.energy)
    return found


def published_units(energies: np.ndarray, N: float) -> np.ndarray:
    return np.asarray(energies) * db.BOHR_RADIUS**2 * 1e6 / N


def observables(cloud: Cloud | None, N: float) -> dict[str, float]:
    """Quantities of Figs. 2, 3 and 5. Density and 1/e² radius are those of all atoms in the plane z = 0."""
    if cloud is None:
        return dict.fromkeys(UNITS, np.nan)
    grid, state, energies = cloud
    rho = np.linspace(0, 3 * float(grid.spread(state.atoms())[0]), 601)
    density = 1e18 * db.densities(grid, state, rho, 0.0).sum(axis=0)
    occupations = np.asarray(state.squeezed_occupations())
    return {
        "f_c": float(state.coherent_fraction()),
        "log10_n_peak": np.log10(density[0]),
        "sigma_rho": first_downward_zero(rho, density, density[0] * np.exp(-2)),
        "modes": np.sum(occupations >= 0.005 * occupations.sum()),
        **dict(zip(("kinetic", "two_body", "three_body"), published_units(energies, N), strict=True)),
    }


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


class Line(Config):
    """Bound states of 164Dy along a line of the phase diagram (Figs. 2, 3 and 5)."""

    eps_dd: tuple[float, ...]
    N: tuple[int, ...]

    def compute(self, run) -> tuple[dict, dict]:
        clouds = ground_states(DY164, list(zip(self.eps_dd, self.N, strict=True)))
        rows = [observables(cloud, N) for cloud, N in zip(clouds, self.N, strict=True)]
        return {}, {name: np.array([row[name] for row in rows], float) for name in UNITS}


class Profile(Config):
    """Densities of the condensate and of the squeezed modes along both axes (Fig. 6)."""

    eps_dd: float
    N: int = 700

    def compute(self, run) -> tuple[dict, dict]:
        cloud = lowest(DY164, self.eps_dd, self.N)
        rho, z = np.linspace(0, 0.4, 201), np.linspace(0, 3, 301)
        radial = 1e18 * db.densities(cloud.grid, cloud.state, rho, 0.0)
        axial = 1e18 * db.densities(cloud.grid, cloud.state, 0.0, z)
        profiles = {"n_c_rho": radial[0], "n_s_rho": radial[1], "n_c_z": axial[0], "n_s_z": axial[1]}
        return observables(cloud, self.N), {"rho": rho, "z": z, **profiles}


class Distribution(Config):
    """Distribution of the number of atoms in bins of 50 (Fig. 1).

    In the ground state, the mode with most of the squeezed atoms has a positive eigenvalue of the squeezing matrix, and
    the other modes have negative ones. The squeezing operator of Eq. (9) of the paper makes all of them negative.
    """

    ratio: float  # a_s / a_dd
    N: int = 790

    def compute(self, run) -> tuple[dict, dict]:
        cloud = lowest(DY164, 1 / self.ratio, self.N)
        negative = -symmetric_function(jnp.abs, cloud.state.S)[1]
        bins = np.arange(300, 1501, 50)
        found = {"n": bins}
        for name, S in (("equation_9", negative), ("ground_state", cloud.state.S)):
            P = db.particle_number_distribution(copy.replace(cloud.state, S=S))
            found[name] = np.array([P[n - 25 : n + 25].sum() for n in bins])
        return {"f_c": float(cloud.state.coherent_fraction())}, found


class CriticalNumber(Config):
    """Smallest number of 162Dy atoms with a liquid ground state (Fig. 4)."""

    a_s: float  # Bohr radii

    def compute(self, run) -> dict:
        def excess(log_N):
            cloud = lowest(DY162, DY162.a_dd / self.a_s, np.exp(log_N))
            return 1 if cloud and cloud.is_liquid else -1

        return {"N": np.exp(bisect(excess, np.log(1000), np.log(20_000), xtol=0.004))}


class SmallestDroplet(Config):
    """Smallest number of 162Dy atoms with a bound state of the extended Gross–Pitaevskii equation (Fig. 4)."""

    a_s: float  # Bohr radii

    def compute(self, run) -> dict:
        eps_dd = DY162_EGPE.a_dd / self.a_s
        g0, c_dd, _ = DY162_EGPE.couplings(eps_dd)
        gamma = DY162_EGPE.lhy_coupling(eps_dd)

        def droplet(N, grid, phi):
            """Bound state of N atoms, whose chemical potential is negative."""

            def solve(grid, phi):
                return db.solve_egpe(grid, phi, N, g0, c_dd, gamma, max_steps=2000)

            bound = fit_box(solve, jnp.square, EGPE_BOX, grid, phi)
            return (bound[0], bound[1].value) if bound and bound[1].aux["mu"] < 0 else None

        N, factor = 30_000.0, 0.8  # more atoms than needed at all scattering lengths of the figure
        sigma = np.array([0.6, 6.0])
        grid = db.CylindricalDipolarGrid.create(*EGPE_NODES, *(EGPE_BOX * sigma / [1, np.sqrt(2)]))
        cloud = droplet(N, grid, grid.gaussian(*sigma))
        # Take atoms away until the droplet is lost, then try half of the last step.
        while factor < 0.997:
            smaller = droplet(factor * N, *cloud)
            if smaller is None:
                factor = factor**0.5
            else:
                N, cloud = factor * N, smaller
        return {"N": N}


class Refinement(Config):
    """1000 atoms on other grids, with more angular momenta or with a single squeezed mode."""

    ratio: float  # a_s / a_dd
    refinement: float = 1.0  # factor of the number of nodes in the same box
    box: float = 1.0  # factor of the size of the box with the same distance between the nodes
    m_max: int = 0
    single_mode: bool = False
    N: int = 1000

    def compute(self, run) -> dict:
        couplings = DY164.couplings(1 / self.ratio)
        cloud = lowest(DY164, 1 / self.ratio, self.N)
        nodes = [round(self.refinement * self.box * n) for n in NODES]
        size = self.box * cloud.grid.R_max, self.box * cloud.grid.Z_max
        grid = db.CylindricalDipolarGrid.create(*nodes, *size, m_max=self.m_max)
        sigma = np.asarray(cloud.grid.spread(cloud.state.atoms())) * [1, np.sqrt(2)]
        f_c = cloud.state.coherent_fraction()
        if self.single_mode:
            psi = grid.gaussian(*sigma)
            start = jnp.sqrt(f_c * self.N) * psi, jnp.sqrt((1 - f_c) * self.N) * psi
            found = db.solve_squeezed_coherent_gpe(grid, start, self.N, *couplings, max_steps=4000).checked()
            phi, squeezed = found.value
            S = jnp.zeros_like(grid.K).at[0, 0].set(jnp.outer(squeezed, squeezed) / jnp.linalg.norm(squeezed))
            state = db.DipolarGSTState(phi, S)
        else:
            start = db.DipolarGSTState.gaussian(grid, self.N, f_c=f_c, sigma_r=sigma[0], sigma_z=sigma[1])
            state = db.solve_dipolar_gst(grid, start, self.N, *couplings, gtol=2e-4, max_steps=5000).checked().value
        kinetic, two_body, three_body = published_units(db.gst_energies(grid, state, *couplings), self.N)
        return {
            "f_c": float(state.coherent_fraction()),
            "kinetic": kinetic,
            "two_body": two_body,
            "three_body": three_body,
            "virial": 2 * kinetic + 3 * two_body + 6 * three_body,
        }


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


ONE = {"units": "1"}


def phase_diagram(runs) -> xr.Dataset:
    values = stacked(runs, *UNITS)
    return xr.Dataset(
        {name: (("N", "eps_dd"), values[name], {"units": unit}) for name, unit in UNITS.items()},
        coords={"N": ("N", [run.config.N[0] for run in runs], ONE), "eps_dd": ("eps_dd", list(EPS_DD), ONE)},
        attrs={"description": "Bound states of 164Dy atoms of lowest energy, NaN without a bound state"},
    )


def cut(run) -> pd.DataFrame:
    return pd.DataFrame({"N": run.config.N} | run.load_arrays())


def profiles(runs) -> xr.Dataset:
    values = stacked(runs, "eps_dd", "rho", "z", "n_c_rho", "n_s_rho", "n_c_z", "n_s_z")
    names = {f"n_{part}_{axis}": (("eps_dd", axis), {"units": "m^-3"}) for part in "cs" for axis in ("rho", "z")}
    axes = {axis: (axis, values[axis][0], {"units": "µm"}) for axis in ("rho", "z")}
    return xr.Dataset(
        {name: (dims, values[name], attrs) for name, (dims, attrs) in names.items()},
        coords={"eps_dd": ("eps_dd", values["eps_dd"], ONE), **axes},
        attrs={"description": "Densities of the condensate (c) and of the squeezed modes (s) of 700 atoms of 164Dy"},
    )


def misfit(run) -> dict[str, float]:
    """Root mean square distances of both distributions from the published one."""
    published = published_curve("1", "calculated").y.to_numpy()
    values = run.load_arrays()
    return {sign: np.sqrt(np.mean((values[sign] - published) ** 2)) for sign in ("equation_9", "ground_state")}


def distribution_fits(runs) -> pd.DataFrame:
    rows = [{"ratio": r.config.ratio, "eps_dd": 1 / r.config.ratio, "f_c": r.metrics["f_c"]} | misfit(r) for r in runs]
    return pd.DataFrame(rows)


def distribution(runs) -> pd.DataFrame:
    """The distribution that is closest to the published one."""
    return pd.DataFrame(min(runs, key=lambda run: misfit(run)["equation_9"]).load_arrays())


def critical_numbers(runs) -> pd.DataFrame:
    columns = [
        pd.Series({run.config.a_s: run.metrics["N"] for run in kind}, name=name) for name, kind in runs.items()
    ]
    return pd.concat(columns, axis=1).rename_axis("a_s").reset_index()


def refinements(runs) -> pd.DataFrame:
    return pd.DataFrame(records(runs)).drop(columns=["run", "N", "seconds"])


# ---------------------------------------------------------------------------
# Comparison with the published values
# ---------------------------------------------------------------------------


def published_curve(figure: str, curve: str) -> pd.DataFrame:
    table = read_data(DATA / "published_curves.csv")
    return table[(table["figure"] == figure) & (table["curve"] == curve)].drop_duplicates("x").sort_values("x")


def agreement() -> pd.DataFrame:
    """Differences of our values from the published ones.

    They are relative to the published value in Fig. 4 and to the maximum of the curve in Fig. 6.
    """
    data, numbers = read_data(DATA / "phase_diagram.nc"), read_data(DATA / "critical_numbers.csv")
    bins = read_data(DATA / "distribution.csv")["equation_9"].to_numpy()
    differences = {("1", "probability"): bins - published_curve("1", "calculated")["y"]}

    for name, level in (("gas-liquid", 0.72), ("vacuum-coherent", 1e-3)):
        eps_dd, N = boundary(data["f_c"], level)
        line = published_curve("2a", name)
        differences["2a", name] = N - np.interp(eps_dd, line["x"], line["y"], left=np.nan, right=np.nan)
    maps = read_data(DATA / "published_maps.csv")
    points = {axis: xr.DataArray(maps[axis], dims="point") for axis in ("N", "eps_dd")}
    ours = data.sel(points, method="nearest")
    levels = np.unique(maps["modes"])  # an area of Fig. 5 holds all numbers of modes from one level to the next one
    ours["modes"] = ours["modes"].where(ours["modes"].isnull(), levels[np.digitize(ours["modes"], levels) - 1])
    for name, figure in (("f_c", "2a"), ("log10_n_peak", "3a"), ("sigma_rho", "3b"), ("modes", "5")):
        differences[figure, name] = ours[name].to_numpy() - maps[name].to_numpy()

    row = data.sel(N=1000).sortby("eps_dd")
    line = read_data(DATA / "atom_number_cut.csv").sort_values("N")
    for name, x, y in (("N = 1000", row["eps_dd"], row["f_c"]), ("eps_dd = 1.92", line["N"], line["f_c"])):
        points = published_curve("2b", name)
        differences["2b", name] = np.interp(points["x"], x, y) - points["y"]
    energies = []
    for name, y in (("kinetic", row["kinetic"]), ("two-body", -row["two_body"]), ("three-body", row["three_body"])):
        points = published_curve("2c", name)
        energies.append(np.interp(points["x"], row["eps_dd"], y) - points["y"])
    differences["2c", "energies"] = np.concatenate(energies)

    for name, column in (("Gaussian", "N_gaussian"), ("eGPE", "N_egpe")):
        points, line = published_curve("4", name), numbers.dropna(subset=column)
        inside = points[(points["x"] > line["a_s"].min() - 0.1) & (points["x"] < line["a_s"].max() + 0.1)]
        differences["4", name] = np.interp(inside["x"], line["a_s"], line[column]) / inside["y"] - 1

    shapes, densities = read_data(DATA / "profiles.nc"), []
    for panel, name in zip("abcd", ("n_c_rho", "n_c_z", "n_s_rho", "n_s_z")):
        for eps_dd in shapes["eps_dd"].to_numpy():
            points, ours = published_curve(f"6{panel}", str(eps_dd)), shapes[name].sel(eps_dd=eps_dd)
            if ours.max() > 1e19:  # there is no condensate at eps_dd = 1.33
                values = np.interp(points["x"], shapes[name.rpartition("_")[2]], ours)
                densities.append((values - points["y"]) / points["y"].max())
    differences["6", "densities"] = np.concatenate(densities)

    rows = []
    for (figure, name), values in sorted(differences.items(), key=lambda item: item[0][0]):
        size = np.abs(np.asarray(values)[np.isfinite(values)])
        statistics = {"median": np.median(size), "rms": np.sqrt(np.mean(size**2)), "largest": size.max()}
        rows.append({"figure": figure, "quantity": name, "points": len(size)} | statistics)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------

ROWS = [Line(eps_dd=EPS_DD, N=(N,) * len(EPS_DD)) for N in range(400, 1401, 25)]
FITS = [Distribution(ratio=ratio) for ratio in (0.49, 0.495, 0.4985, 0.5, 0.505, 0.51)]
FILES = {
    "phase_diagram.nc": (ROWS, phase_diagram),
    "atom_number_cut.csv": (Line(eps_dd=(1.92,) * 101, N=tuple(range(1400, 399, -10))), cut),
    "profiles.nc": ([Profile(eps_dd=eps_dd) for eps_dd in (2.08, 1.92, 1.67, 1.33)], profiles),
    "distribution_fits.csv": (FITS, distribution_fits),
    "distribution.csv": (FITS, distribution),
    "critical_numbers.csv": (
        {
            "N_gaussian": [CriticalNumber(a_s=round(1.29 * i, 2)) for i in range(62, 83)],
            "N_egpe": [SmallestDroplet(a_s=round(1.29 * i, 2)) for i in range(62, 80)],
        },
        critical_numbers,
    ),
    "refinement.csv": (
        [
            Refinement(ratio=ratio, **options)
            for ratio in (0.45, 0.7)
            for options in (
                *({"refinement": r} for r in (0.75, 1.0, 1.25, 1.5)),
                {"box": 1.5},
                *({"m_max": m} for m in (1, 2)),
                *({"refinement": r, "single_mode": True} for r in (0.75, 1.5)),
            )
        ],
        refinements,
    ),
    "agreement.csv": (None, agreement),
}


def plot() -> None:
    for name, (draw, size, files) in FIGURES.items():
        with plotting.style():
            fig = plt.figure(figsize=size)
            draw(fig, *(read_data(DATA / file) for file in files))
            plotting.savefig(fig, HERE / f"{name}.pdf", close=True)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
