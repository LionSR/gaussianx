r"""Spin–boson model and Kondo impurity after a quench: Fig. 11 of Shi, Demler and Cirac, `arXiv:1707.05902v1`.

    python benchmarks/impurity/quench.py                  # all runs, on a GPU if there is one
    python benchmarks/impurity/quench.py --stage collect  # the files in `quench/` and the figure
    python benchmarks/impurity/quench.py --stage plot     # only the figure

`figures_1707.py` draws the figure from the files, and a name after `--figures` is that of a data file. The cutoff
$\omega_c$ of the oscillators is the unit of energy. At the time 0 the spin points along $-x$, and the oscillators are
in their vacuum (spin–boson model) or in the state of a free Fermi sea (Kondo impurity).
"""

from collections.abc import Sequence
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

from figures_1707 import QUENCH
from gaussianx import driver, operator, plotting, vqs
from gaussianx.experiment import Choice, Config, Run, SweepOptions, make_files, read_data, run_cli
from gaussianx.experiment.digitize import polyline_distance
from gaussianx.gaussian import bosons
from gaussianx.models import impurity

HERE = Path(__file__).resolve().parent
TABLES = HERE / "quench"
PUBLISHED = HERE / "data"

RADIUS = np.arange(101.0)


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def observe_spin(state: vqs.BosonGaussian, H: operator.SpinBoson, _) -> dict:
    return {
        "energy": H.energy(state),
        "m_x": impurity.magnetization(state),
        "error": impurity.projection_error(state, H.Delta),
    }


def observe_cloud(state: vqs.BosonGaussian, H: operator.SpinBoson, _) -> dict:
    return observe_spin(state, H, _) | {"density": impurity.spin_density(state, H.k, RADIUS)}


class Ohmic(Choice):
    """Spin–boson model whose oscillators start in their vacuum."""

    alpha: float
    Delta: float = 0.01

    def setup(self, modes: int):
        return impurity.ohmic(modes, self.alpha, self.Delta), vqs.BosonGaussian.vacuum(modes)


class Kondo(Choice):
    """Kondo impurity that starts in a free Fermi sea."""

    J_perp: float
    J_parallel: float

    def setup(self, modes: int):
        return impurity.kondo(modes, self.J_perp, self.J_parallel)


class Quench(Config):
    model: Ohmic | Kondo
    modes: int = 200
    dt: float = 0.125
    duration: float = 30.0
    sample: float = 0.25

    def compute(self, run: Run) -> tuple[dict, dict]:
        observe = observe_cloud if isinstance(self.model, Kondo) else observe_spin
        evolution = driver.RealTime(*self.model.setup(self.modes), dt=self.dt)
        steps, stride = round(self.duration / self.dt), round(self.sample / self.dt)
        last, samples = evolution.trajectory(steps, observe, stride=stride)
        metrics = {
            "energy_drift": float(jnp.ptp(samples.pop("energy"))),
            "purity_defect": float(bosons.purity_defect(last.Gamma_b)),
        }
        return metrics, {"t": np.arange(steps // stride + 1) * self.sample, **samples}


PANELS = {
    "11a": {"model": Ohmic(alpha=0.1)},
    "11b": {"model": Ohmic(alpha=0.5)},
    "11c": {"model": Ohmic(alpha=1.0)},
    "11d": {"model": Kondo(J_perp=0.1, J_parallel=0.2)},
    "11e": {"model": Kondo(J_perp=0.1, J_parallel=-0.2)},
    "11f": {"model": Kondo(J_perp=1.0, J_parallel=-0.2), "duration": 300.0, "sample": 2.5},
}
CANDIDATES = [Quench(model=Ohmic(alpha=alpha, Delta=Delta)) for alpha in (0.1, 0.5, 1.0, 1.2) for Delta in (0.01, 0.1)]
MAPS = {panel: Quench(**settings) for panel, settings in PANELS.items() if panel in ("11d", "11e", "11f")}
STEPS = {panel: [Quench(**settings, dt=dt) for dt in (0.25, 0.125, 0.0625)] for panel, settings in PANELS.items()}
SIZES = {panel: [Quench(**settings, modes=n) for n in (50, 100, 200, 400, 800)] for panel, settings in PANELS.items()}
STRONG = PANELS["11f"]["model"]
CROSSOVER = [Quench(model=STRONG, modes=n, duration=float(n), sample=1.0) for n in (50, 100, 200, 400, 800, 1600)]
RECURRENCE = [
    Quench(model=model, modes=n, duration=10.0 * n, sample=0.5)
    for model in (Ohmic(alpha=0.5), Ohmic(alpha=1.0), MAPS["11d"].model, STRONG)
    for n in (25, 50, 100, 200)
]


# ---------------------------------------------------------------------------
# Fig. 11
# ---------------------------------------------------------------------------


def traces(runs: Sequence[Run]) -> pd.DataFrame:
    """Magnetization and projection error for all couplings and tunneling amplitudes that the paper may have used."""
    tables = []
    for run in runs:
        arrays, model = run.load_arrays(), run.config.model
        table = pd.DataFrame({name: arrays[name] for name in ("t", "m_x", "error")})
        tables.append(table.assign(alpha=model.alpha, Delta=model.Delta))
    return pd.concat(tables)[["alpha", "Delta", "t", "m_x", "error"]].round({"m_x": 9, "error": 15})


def candidates() -> pd.DataFrame:
    """Distances in pixels between the published curves in Fig. 11(a–c) and the calculated ones after the time 3.

    Here the projection error is multiplied by 100. `ratio` is the mean ratio of the published to the calculated
    values after the time 10.
    """
    published = pd.read_csv(PUBLISHED / "published_curves.csv")
    published = published[published["panel"].str.startswith("11") & (published["x"] >= 3)]
    rows = []
    for (alpha, Delta), run in pd.read_csv(TABLES / "traces.csv").groupby(["alpha", "Delta"]):
        curves = {"m_x": run["m_x"], "error": 100 * run["error"]}
        for (panel, series), points in published.groupby(["panel", "series"]):
            y = np.log10(curves[series].clip(1e-12))
            line, pixel = np.stack([run["t"], y], axis=1), points[["x_pixel", "y_pixel"]].iloc[0]
            distance = polyline_distance(points[["x", "y"]].to_numpy(), line, pixel)
            late = points[points["x"] >= 10]
            ratio = 10 ** np.mean(late["y"] - np.interp(late["x"], run["t"], y))
            rows.append((panel, series, alpha, Delta, np.sqrt(np.mean(distance**2)), ratio))
    table = pd.DataFrame(rows, columns=["panel", "series", "alpha", "Delta", "pixels", "ratio"])
    return table.sort_values(["panel", "series", "alpha", "Delta"]).round({"pixels": 2, "ratio": 3})


def density(runs: Sequence[Run]) -> xr.Dataset:
    """Spin density around a Kondo impurity with spin up, at 121 times."""
    arrays = [run.load_arrays() for run in runs]
    return xr.Dataset(
        {"density": (("panel", "sample", "radius"), np.array([a["density"] for a in arrays], dtype="float32"))},
        {"panel": [*MAPS], "t": (("panel", "sample"), np.array([a["t"] for a in arrays])), "radius": RADIUS},
        {"title": "Spin density around a Kondo impurity after a quench from the free Fermi sea"},
    )


def without_spin_flips(J_parallel: float, t: np.ndarray, radius: np.ndarray, modes: int) -> np.ndarray:
    r"""Exact spin density for $J_\perp = 0$, where every oscillator is driven by a constant force."""
    k = np.arange(1, modes + 1) / modes

    def wave(x):
        return np.cos(np.multiply.outer(x, k)).mean(axis=-1)

    return -J_parallel / (4 * np.pi**2) * (wave(radius) - wave(radius - t[:, None]))


def maps() -> pd.DataFrame:
    """The published maps in Fig. 11(d–f) and the maps without spin flips next to the calculated ones.

    `shift` is the number of units by which the published map lies farther outside.
    """
    ours, published = read_data(TABLES / "density.nc"), read_data(PUBLISHED / "published_maps.nc")
    rows = []
    for panel, config in MAPS.items():
        own, printed = ours.sel(panel=panel).set_index(sample="t"), published.sel(panel=panel).set_index(block="time")
        exact = without_spin_flips(config.model.J_parallel, own["sample"].to_numpy(), RADIUS, config.modes)
        largest = np.abs(own["density"]).max().item()
        change = np.abs(own["density"].to_numpy() - exact).max() / largest
        inside = printed["density"].sel(radius=slice(1, None))
        for shift in (0.0, 0.5, 1.0, 1.5):
            values = own["density"].interp(sample=inside["block"], radius=inside["radius"] - shift).to_numpy()
            correlation = np.corrcoef(inside.to_numpy().ravel(), values.ravel())[0, 1]
            rms = np.sqrt(np.mean((inside.to_numpy() - values) ** 2)) / largest
            rows.append((panel, largest, change, shift, correlation, rms))
    columns = ["panel", "largest_density", "change_without_flips", "shift", "correlation", "relative_rms"]
    return pd.DataFrame(rows, columns=columns).round(5)


# ---------------------------------------------------------------------------
# Errors of the calculation
# ---------------------------------------------------------------------------


def errors(runs: dict[str, list[Run]], name: str, reference) -> pd.DataFrame:
    """Largest relative changes of the results against the run whose setting `name` is `reference`."""
    rows = []
    for panel, group in runs.items():
        best = next(run.load_arrays() for run in group if getattr(run.config, name) == reference)
        for run in group:
            arrays = run.load_arrays()
            if panel in MAPS:
                change = np.abs(arrays["density"] - best["density"]).max() / np.abs(best["density"]).max()
            else:
                change = np.abs(arrays["m_x"] / best["m_x"] - 1).max()
            rows.append((panel, getattr(run.config, name), change, run.metrics["energy_drift"]))
    table = pd.DataFrame(rows, columns=["panel", name, "relative_error", "energy_drift"])
    return table.round({"relative_error": 8, "energy_drift": 11})


def steps(runs: dict[str, list[Run]]) -> pd.DataFrame:
    return errors(runs, "dt", 0.0625)


def sizes(runs: dict[str, list[Run]]) -> pd.DataFrame:
    return errors(runs, "modes", 800)


def crossover(runs: Sequence[Run]) -> pd.DataFrame:
    """Time at which the spin density at the impurity changes its sign for the parameters of Fig. 11(f)."""
    rows = []
    for run in runs:
        arrays = run.load_arrays()
        t, center = arrays["t"], arrays["density"][:, 0]
        i = np.flatnonzero((center[1:-1] > 0) & (center[2:] <= 0))[0] + 1
        time = t[i] + (t[i + 1] - t[i]) * center[i] / (center[i] - center[i + 1])
        rows.append((run.config.modes, time, center[: i + 1].max(), center[-1]))
    table = pd.DataFrame(rows, columns=["modes", "time", "largest_before", "at_the_end"])
    return table.round({"time": 1, "largest_before": 6, "at_the_end": 6})


def recurrence(runs: Sequence[Run]) -> pd.DataFrame:
    """Magnetization, or spin density at a Kondo impurity, after one period 2πN of all oscillators.

    `value` is the largest one within 5% of the period, at the time `t`, and `half` the one after half a period.
    """
    rows = []
    for run in runs:
        arrays, config, period = run.load_arrays(), run.config, 2 * np.pi * run.config.modes
        kondo = isinstance(config.model, Kondo)
        values = arrays["density"][:, 0] if kondo else arrays["m_x"]
        near = np.flatnonzero(np.abs(arrays["t"] - period) < 0.05 * period)
        i = near[np.argmax(values[near])]
        half = values[np.argmin(np.abs(arrays["t"] - period / 2))]
        model = {name: getattr(config.model, name, None) for name in ("alpha", "Delta", "J_perp", "J_parallel")}
        row = {"modes": config.modes, "period": period, "t": arrays["t"][i], "value": values[i], "half": half}
        rows.append(model | row)
    return pd.DataFrame(rows).round({"period": 1, "value": 8, "half": 8})


FILES = {
    "traces.csv": (CANDIDATES, traces),
    "candidates.csv": (None, candidates),
    "density.nc": ([*MAPS.values()], density),
    "maps.csv": (None, maps),
    "steps.csv": (STEPS, steps),
    "sizes.csv": (SIZES, sizes),
    "crossover.csv": (CROSSOVER, crossover),
    "recurrence.csv": (RECURRENCE, recurrence),
}


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in QUENCH.items():
        fig = draw(*(read_data(TABLES / source) for source in sources))
        plotting.savefig(fig, HERE / f"repro_1707_{name}.pdf", close=True)


def main(options: SweepOptions) -> None:
    make_files(FILES, TABLES, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
