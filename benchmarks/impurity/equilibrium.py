r"""Spin–boson model and Kondo impurity in imaginary time: Figs. 8–10 of Shi, Demler and Cirac, `arXiv:1707.05902v1`.

    python benchmarks/impurity/equilibrium.py                  # all runs, on a GPU if there is one
    python benchmarks/impurity/equilibrium.py --stage collect  # the files in `data/` and the figures
    python benchmarks/impurity/equilibrium.py --stage plot     # only the figures

`figures_1707.py` draws the figures from the files, and a name after `--figures` is that of a data file.
`digitize_1707_05902.py` reads the published values. The cutoff $\omega_c$ of the oscillators is the unit of energy.

The published states are not the ground states. They belong to an evolution in imaginary time that starts from the
vacuum of the oscillators and ends at the time `STOP`. The files contain these states and those of lowest energy, which
the evolution reaches at the time `inf`.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from contourpy import contour_generator

from figures_1707 import EQUILIBRIUM
from gaussianx import driver, minimizers, operator, plotting, vqs
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli
from gaussianx.experiment.digitize import polyline_distance
from gaussianx.models import impurity
from gaussianx.results import SolveResult

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

STOP = 500.0
SAMPLE = 25.0  # time between two samples of an evolution
RADIUS = np.arange(201) / 2


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def observe_spin(state: vqs.BosonGaussian, H: operator.SpinBoson, _) -> dict:
    return {
        "energy": H.energy(state),
        "m_x": impurity.magnetization(state),
        "error": impurity.projection_error(state, H.Delta),
        "squeezing": state.Gamma_b.diagonal()[: H.k.size // 10] - 1,
    }


def observe_cloud(state: vqs.BosonGaussian, H: operator.SpinBoson, _) -> dict:
    return {"density": impurity.spin_density(state, H.k, RADIUS)}


def relax(H: operator.SpinBoson, observe: Callable, dt: float, duration: float) -> tuple[dict, SolveResult]:
    """Observables every `SAMPLE` in imaginary time, starting from the vacuum, and at the minimum of the energy."""
    evolution = driver.ImaginaryTime(H, vqs.BosonGaussian.vacuum(H.k.size), dt=dt)
    last, samples = evolution.trajectory(round(duration / dt), observe, stride=round(SAMPLE / dt))
    minimum = minimizers.minimize(H, last, tol=1e-9, max_steps=2000)
    end = observe(minimum.value, H, None)
    return jax.tree.map(lambda path, value: jnp.concatenate([path, value[None]]), samples, end), minimum


def times(config: Config) -> np.ndarray:
    return np.append(np.arange(0, config.duration + 1, SAMPLE), np.inf)


class Cut(Config):
    """Spin–boson model for one tunneling amplitude and equally spaced couplings 0 ≤ α ≤ 1 (Figs. 8 and 9)."""

    Delta: float
    couplings: int = 101
    modes: int = 200
    dt: float = 1.0
    duration: float = 600.0

    def compute(self, run: Run) -> tuple[dict, dict]:
        def solve(alpha):
            return relax(impurity.ohmic(self.modes, alpha, self.Delta), observe_spin, self.dt, self.duration)

        alpha = jnp.linspace(0, 1, self.couplings)
        samples, minima = minimizers.over_starts(solve, alpha)
        minima.checked()
        samples = {name: values.swapaxes(0, 1) for name, values in samples.items()}  # time first, as in `Cloud`
        return {"residual": float(minima.residual.max())}, {"alpha": alpha, "tau": times(self), **samples}


class Cloud(Config):
    """Spin density around a Kondo impurity (Fig. 10)."""

    J_perp: float
    J_parallel: float
    modes: int = 200
    dt: float = 1.0
    duration: float = 600.0

    def compute(self, run: Run) -> tuple[dict, dict]:
        H, _ = impurity.kondo(self.modes, self.J_perp, self.J_parallel)
        samples, minimum = relax(H, observe_cloud, self.dt, self.duration)
        return {"residual": minimum.checked().residual}, {"tau": times(self), **samples}


DELTAS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, *(np.arange(4, 41) / 40).tolist())
CUTS = {Delta: Cut(Delta=Delta) for Delta in DELTAS}
CLOUDS = {
    "10b": Cloud(J_perp=0.1, J_parallel=0.2),
    "10c": Cloud(J_perp=0.1, J_parallel=-0.2),
    "10d": Cloud(J_perp=1.0, J_parallel=-0.2),
}
# Δ of every published curve that is a cut through the plane of Δ and α.
PUBLISHED_CUTS = {
    ("8c", "Delta = 0.01"): 0.01,
    ("8c", "Delta = 0.1"): 0.1,
    ("8c", "Delta = 1"): 1.0,
    ("9a", "S_X"): 0.01,
    ("9b", "S_X"): 0.1,
}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def at(run: Run, name: str) -> np.ndarray:
    """One observable at the time `STOP` and in the state of lowest energy."""
    arrays = run.load_arrays()
    return np.stack([arrays[name][arrays["tau"] == tau][0] for tau in (STOP, np.inf)])


def plane(runs: Sequence[Run]) -> xr.Dataset:
    """Energy, magnetization and projection error for all α and Δ."""
    return xr.Dataset(
        {
            name: (("tau", "Delta", "alpha"), np.stack([at(run, name) for run in runs], axis=1))
            for name in ("energy", "m_x", "error")
        },
        {"tau": [STOP, np.inf], "Delta": [run.config.Delta for run in runs], "alpha": runs[0].load_arrays()["alpha"]},
        {"title": "Spin-boson model with 200 oscillators, evolved from the vacuum to the imaginary time tau"},
    ).astype("float32", keep_attrs=True)


def squeezing(runs: Sequence[Run]) -> xr.Dataset:
    """S_X = ⟨x²⟩ − ⟨x⟩² − 1 of the slowest oscillators."""
    values = np.stack([at(run, "squeezing") for run in runs], axis=1)
    return xr.Dataset(
        {"S_X": (("tau", "Delta", "alpha", "k"), values.astype("float32"))},
        {
            "tau": [STOP, np.inf],
            "Delta": [run.config.Delta for run in runs],
            "alpha": runs[0].load_arrays()["alpha"],
            "k": np.arange(1, values.shape[-1] + 1) / runs[0].config.modes,
        },
        {"title": "Squeezing of the slowest oscillators of the spin-boson model"},
    )


def clouds(runs: Sequence[Run]) -> pd.DataFrame:
    """Spin density at the distance `radius` from an impurity with spin up."""
    tables = []
    for panel, run in zip(CLOUDS, runs, strict=True):
        stopped, lowest = at(run, "density")
        tables.append(pd.DataFrame({"panel": panel, "radius": RADIUS, "stopped": stopped, "lowest": lowest}))
    return pd.concat(tables).round(9)


def stopping(runs: dict[str, dict]) -> pd.DataFrame:
    """Root-mean-square distance in pixels between every published curve and the calculated one at every time."""
    published = pd.read_csv(DATA / "published_curves.csv").groupby(["panel", "series"])
    rows = []

    def compare(panel, series, tau, x, curves):
        points = published.get_group((panel, series))
        places, pixel = points[["x", "y"]].to_numpy(), points[["x_pixel", "y_pixel"]].iloc[0]
        row = {"panel": panel, "series": series}
        for time, y in zip(tau, curves, strict=True):
            if time >= 200:
                distance = polyline_distance(places, np.stack([x, y], axis=1), pixel)
                row[f"{time:g}"] = np.sqrt(np.mean(distance**2)).round(2)
        rows.append(row)

    for (panel, series), Delta in PUBLISHED_CUTS.items():
        arrays = runs["cuts"][str(Delta)].load_arrays()
        curves = arrays["squeezing"][:, :, 0] if series == "S_X" else np.log10(arrays["m_x"])
        compare(panel, series, arrays["tau"], arrays["alpha"], curves)
    for panel, run in runs["clouds"].items():
        arrays = run.load_arrays()
        compare(panel, "rho_plus", arrays["tau"], RADIUS, arrays["density"])
    return pd.DataFrame(rows)


def contours() -> pd.DataFrame:
    """Distances in pixels between the published contour lines in Fig. 8 and those of the calculated planes."""
    published, planes = pd.read_csv(DATA / "published_contours.csv"), read_data(DATA / "plane.nc")
    rows = []
    for (panel, level), points in published.groupby(["panel", "level"]):
        name = {"8a": "energy", "8b": "m_x", "8d": "error"}[panel]
        places, pixel = points[["alpha", "Delta"]].to_numpy(), points[["x_pixel", "y_pixel"]].iloc[0]
        found = []
        for tau in planes["tau"].to_numpy():
            values = planes[name].sel(tau=tau).to_numpy()
            lines = contour_generator(planes["alpha"], planes["Delta"], values).lines(level)
            found.append(np.min([polyline_distance(places, line, pixel) for line in lines], axis=0))
        rms = np.sqrt(np.mean(np.square(found), axis=1))
        rows.append((panel, level, len(points), rms[0], found[0].max(), rms[1]))
    columns = ["panel", "level", "points", "pixels", "largest", "pixels_lowest"]
    return pd.DataFrame(rows, columns=columns).round({"level": 3, "pixels": 2, "largest": 2, "pixels_lowest": 2})


COMPARED = {
    "cuts": {str(Delta): CUTS[Delta] for Delta in PUBLISHED_CUTS.values()},
    "clouds": CLOUDS,
}
FILES = {
    "plane.nc": ([*CUTS.values()], plane),
    "squeezing.nc": ([CUTS[0.01], CUTS[0.1]], squeezing),
    "clouds.csv": ([*CLOUDS.values()], clouds),
    "stopping.csv": (COMPARED, stopping),
    "contours.csv": (None, contours),
}


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in EQUILIBRIUM.items():
        fig = draw(*(read_data(DATA / source) for source in sources))
        plotting.savefig(fig, HERE / f"repro_1707_{name}.pdf", close=True)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
