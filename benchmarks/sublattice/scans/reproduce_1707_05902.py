r"""Superconductor and charge-density wave of the Holstein model: Figs. 12 and 13 of `arXiv:1707.05902v1`.

    python benchmarks/sublattice/scans/reproduce_1707_05902.py                  # all runs
    python benchmarks/sublattice/scans/reproduce_1707_05902.py --stage collect  # the data files and the figures
    python benchmarks/sublattice/scans/reproduce_1707_05902.py --stage plot     # only the figures

`figures_1707.py` draws the figures from the files, and a name after `--figures` is that of a data file.
`digitize_1707_05902.py` reads the published values. The hopping amplitude is the unit of energy, energies are per
site, and fillings are per spin.
"""

from collections.abc import Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from contourpy import contour_generator

from figures_1707 import FIGURES, LEVELS, MAPS, PANELS, lower_phase, samples
from gaussianx import minimizers, plotting
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, records, run_cli
from gaussianx.experiment.digitize import polyline_distance
from gaussianx.models import holstein
from gaussianx.models.holstein import branch
from gaussianx.models.holstein import two_sublattice as two
from gaussianx.observable import coexistence
from gaussianx.results import SolveResult

HERE = Path(__file__).resolve().parent

OMEGA, T = 10.0, 0.0
# Each start has the symmetry of one phase, which the equations preserve.
STARTS = {"SC": {"pairing": 1.0}, "CDW": {"pairing": 0.0, "staggered": 1.0}}


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def lattice(size: int, g: float) -> holstein.Model:
    return holstein.nearest_neighbor((size, size), OMEGA, g)


def solve(model: holstein.Model, mu: float, phase: str) -> tuple[SolveResult, dict]:
    """The stationary state of one phase and its observables. Near the onset of the pairing this takes 10^5 steps."""
    found = two.solve(model, T, mu, **STARTS[phase], max_steps=1_000_000)
    return found, two.observables(found.value, model, T, mu)


class Scan(Config):
    """Both phases at `points` chemical potentials."""

    g: float
    first: float
    step: float
    points: int
    size: int = 10

    def compute(self, run: Run) -> tuple[dict, dict]:
        model = lattice(self.size, self.g)
        mu = jnp.asarray((self.first + self.step * np.arange(self.points)).round(6))
        arrays = {"mu": mu}
        for phase in STARTS:
            found, seen = minimizers.over_starts(lambda mu: solve(model, mu, phase), mu)
            found.checked()
            names = ("grand_potential", "filling", "Delta_0", "rho_s")
            arrays |= {f"{name}_{phase}": seen[name] for name in names}
        return {}, arrays


class Edge(Config):
    """The chemical potential at which both phases have the same grand potential, and the state between them."""

    g: float
    size: int = 10

    def compute(self, run: Run) -> tuple[dict, dict]:
        model = lattice(self.size, self.g)
        symmetric = -2 * self.g**2 / OMEGA

        def point(mu, phase):
            found, seen = solve(model, mu, phase)
            return seen["filling"], jnp.where(found.converged, seen["free_energy"], jnp.nan)

        def branches(mu):
            return point(mu, "SC"), point(mu, "CDW")

        # `crossing` needs different fillings in the whole interval. At the symmetric point both phases are half filled.
        line = coexistence.crossing(branches, (symmetric - 0.4, symmetric - 0.1), xtol=1e-12)
        (paired, SC), (charge, CDW) = (solve(model, line.mu, phase) for phase in STARTS)
        mixture = jax.tree.map(lambda a, b: 0.3 * a + 0.7 * b, paired.checked().value, charge.checked().value)
        _, saddle = branch.root((mixture, line.mu), model, T, line.mu, coordinate="mu", max_steps=80)
        if branch.order(saddle) != "mixed":
            raise RuntimeError(f"The search between the phases ended in one of them: {saddle}")
        excess = coexistence.grand_potential(line.mu, saddle["filling"], saddle["free_energy"]) - line.grand_potential
        return {
            "mu": line.mu,
            "omega": line.grand_potential,
            "filling_SC": SC["filling"],
            "Delta": SC["Delta_0"],
            "gap_SC": paired.aux["gap"],
            "rho_s": CDW["rho_s"],
            "gap_CDW": charge.aux["gap"],
            "saddle_excess": excess,
            "saddle_filling": saddle["filling"],
            "saddle_Delta": saddle["Delta_0"],
            "saddle_rho_s": saddle["rho_s"],
        }, {}


class Maps(Config):
    """Pair field, displacements and covariances of the phonons for g = 5."""

    size: int = 10

    def compute(self, run: Run) -> tuple[dict, dict]:
        model = lattice(self.size, 5.0)
        states, seen = {}, {}
        for phase, mu in (("SC", -5.3), ("CDW", -5.0)):
            found, seen[phase] = solve(model, mu, phase)
            states[phase] = found.checked().value
        X = {phase: two.phonon_variances(state, model, T)[0] for phase, state in states.items()}
        blocks = {"Delta_k": states["SC"].Delta, "X_SC": X["SC"], "X_CDW": X["CDW"]}
        # From the order of the Fourier transform to increasing momenta 2πn/L in (−π, π].
        arrays = {name: np.roll(two.zone(a)[0], self.size // 2 - 1, axis=(0, 1)) for name, a in blocks.items()}
        x, y = np.indices((self.size, self.size))
        # The sublattice with more electrons gets the sites with odd x + y, as in the paper.
        arrays["displacement"] = np.asarray(seen["CDW"]["displacement"])[1 - (x + y) % 2]
        scalars = {"filling": seen["SC"]["filling"], "Delta": seen["SC"]["Delta_0"]}
        return scalars, arrays


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def scan(runs: Sequence[Run]) -> pd.DataFrame:
    """Both phases along the scans."""
    tables = []
    for run in runs:
        data = run.load_arrays()
        columns = {
            "mu": data["mu"],
            "omega_SC": data["grand_potential_SC"],
            "omega_CDW": data["grand_potential_CDW"],
            "filling_SC": data["filling_SC"],
            "filling_CDW": data["filling_CDW"],
            "Delta": data["Delta_0_SC"],
            "rho_s": data["rho_s_CDW"],
        }
        tables.append(pd.DataFrame({"g": run.config.g, **columns}))
    return pd.concat(tables).round(9)


def edges(runs: Sequence[Run]) -> pd.DataFrame:
    return pd.DataFrame(records(runs)).drop(columns=["run", "seconds"]).round(9)


def sizes(runs: Sequence[Run]) -> pd.DataFrame:
    """Largest changes of the curves in Fig. 12 between the lattice of 10 x 10 sites and larger ones."""
    small = lower_phase(pd.read_csv(HERE / "scan.csv")).set_index(["g", "mu"])
    rows = []
    for run in runs:
        large = lower_phase(scan([run])).set_index(["g", "mu"])
        change = (large - small.loc[large.index]).abs().max()
        rows.append({"g": run.config.g, "size": run.config.size, **change})
    return pd.DataFrame(rows).round(9)


def maps(run: Run) -> xr.Dataset:
    data, size = run.load_arrays(), run.config.size
    momenta = 2 * np.pi * np.arange(1 - size // 2, size // 2 + 1) / size
    coords = {"k_x": momenta, "k_y": momenta, "x": np.arange(1, size + 1), "y": np.arange(1, size + 1)}
    dims = {name: ("x", "y") if name == "displacement" else ("k_x", "k_y") for name in data}
    attrs = {
        "units": "Delta_k in units of the hopping amplitude, momenta in radians, positions in lattice constants",
        "quadratures": "x = b + b^dagger; displacement is <x>, and the variances X_SC and X_CDW are 1 in the vacuum",
    }
    return xr.Dataset({name: (dims[name], values) for name, values in data.items()}, coords, attrs)


def ranges(runs: Sequence[Run]) -> pd.DataFrame:
    """Smallest and largest values of the maps in Fig. 13 on lattices of several sizes."""
    rows = []
    for run in runs:
        data = run.load_arrays()
        rows += [(panel, run.config.size, data[name].min(), data[name].max()) for panel, name in MAPS.items()]
    return pd.DataFrame(rows, columns=["panel", "size", "low", "high"]).sort_values(["panel", "size"]).round(9)


def spacing() -> pd.DataFrame:
    """Distances between the published gap and lines through points with several spacings."""
    curves, published = lower_phase(pd.read_csv(HERE / "scan.csv")), pd.read_csv(HERE / "published_curves.csv")
    rows = []
    for panel, (g, *_) in PANELS.items():
        points = published[(published["panel"] == panel) & (published["series"] == "Delta")]
        fine = curves[curves["g"] == g]
        for step in (0.2, 0.1, 0.05, 0.04, 0.03, 0.025, 0.02):
            line = fine[samples(fine["mu"], g, step)]
            pixels = distance(points[["mu", "value"]], line[["mu", "Delta"]], points[["mu_pixel", "value_pixel"]])
            rows.append((g, step, np.mean(pixels > 4), pixels.max()))
    return pd.DataFrame(rows, columns=["g", "step", "share_beyond_4", "max_pixels"]).round(3)


def distance(points: pd.DataFrame, line: pd.DataFrame | np.ndarray, pixel: pd.DataFrame) -> np.ndarray:
    return polyline_distance(points.to_numpy(), np.asarray(line), pixel.iloc[0].to_numpy())


def agreement() -> pd.DataFrame:
    """Distances in pixels between the published lines and ours, and between the ends of the color bars."""
    curves, data = lower_phase(pd.read_csv(HERE / "scan.csv")), read_data(HERE / "maps.nc")
    found = []
    for (panel, series), points in pd.read_csv(HERE / "published_curves.csv").groupby(["panel", "series"]):
        g, *_, step = PANELS[panel]
        fine = curves[curves["g"] == g]
        line = fine[samples(fine["mu"], g, step)]
        pixel = points[["mu_pixel", "value_pixel"]]
        found.append((panel, series, distance(points[["mu", "value"]], line[["mu", series]], pixel)))
    for (panel, level), points in pd.read_csv(HERE / "published_contours.csv").groupby(["panel", "level"]):
        lines = contour_generator(data["k_x"], data["k_y"], data[MAPS[panel]].T).lines(level)
        pixel = points[["x_pixel", "y_pixel"]]
        pixels = [distance(points[["k_x", "k_y"]], line, pixel) for line in lines]
        found.append((panel, f"{level:g}", np.min(pixels, axis=0)))
    for panel, low, high, pixel in pd.read_csv(HERE / "published_bars.csv").itertuples(index=False):
        ours = data[MAPS[panel]].min().item(), LEVELS[panel][-1]
        found.append((panel, "bar", np.abs(np.subtract(ours, (low, high))) / pixel))
    rows = [(panel, series, d.size, np.sqrt(np.mean(d**2)), d.max()) for panel, series, d in found]
    return pd.DataFrame(rows, columns=["panel", "series", "points", "pixels", "largest"]).round(2)


FINE = [
    Scan(g=g, first=low, step=0.005, points=round((high - low) / 0.005) + 1)
    for g, (low, high), *_ in PANELS.values()
]
LARGE = [
    Scan(g=g, first=low, step=step, points=round((-(g**2) / 5 - low) / step) + 1, size=size)
    for g, (low, _), *_, step in PANELS.values()
    for size in (20, 50)
]
EDGES = [Edge(g=g, size=size) for g, *_ in PANELS.values() for size in (10, 20, 50)]
FILES = {
    "scan.csv": (FINE, scan),
    "edges.csv": (EDGES, edges),
    "sizes.csv": (LARGE, sizes),
    "maps.nc": (Maps(), maps),
    "ranges.csv": ([Maps(size=size) for size in (10, 20, 50)], ranges),
    "spacing.csv": (None, spacing),
    "agreement.csv": (None, agreement),
}


@plotting.style()
def plot() -> None:
    for name, (draw, file) in FIGURES.items():
        plotting.savefig(draw(read_data(HERE / file)), HERE / f"repro_1707_{name}.pdf")


def main(options: SweepOptions) -> None:
    make_files(FILES, HERE, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
