r"""One electron coupled to phonons: Figs. 1–7 of Shi, Demler and Cirac, `arXiv:1707.05902v1`.

    python benchmarks/polaron/reproduce_1707_05902.py --workers 8      # all runs
    python benchmarks/polaron/reproduce_1707_05902.py --stage collect  # the data files and the figures
    python benchmarks/polaron/reproduce_1707_05902.py --stage plot     # only the figures

`figures_1707.py` draws the figures from the files in `data/`, and a name after `--figures` is that of a data file.
`digitize_1707_05902.py` reads the published values, and `limits.py` compares with perturbation theory. The hopping
$t_0$ is the unit of energy, the phonon frequency is $\omega_0 = 0.5$, and $x_j = b_j + b_j^\dagger$. Sites are counted
from the electron.
"""

from collections.abc import Sequence
from copy import replace
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

from figures_1707 import FIGURES
from gaussianx import driver, minimizers, operator, plotting, polaron, solvers, vqs
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli
from gaussianx.experiment.digitize import polyline_distance
from gaussianx.gaussian import bosons
from gaussianx.observable import spectra
from gaussianx.results import SolveResult

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OVERLAP = HERE.parent / "overlap"

RING = 2 * np.pi / 50 * np.arange(26)  # momenta of 50 sites between 0 and π
MOMENTA = tuple(np.sort([*RING, np.pi / 2, 0.88]).round(12).tolist())  # with the two that the captions name
SAMPLE = 0.05  # time between two samples of an evolution
Model = Literal["Holstein", "SSH"]


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def minimize(H: operator.Polaron, start: vqs.BosonGaussian) -> SolveResult:
    return minimizers.minimize(H, start, tol=1e-9, max_steps=3000)


def lowest_states(line: Sequence[operator.Polaron], n: int) -> list[SolveResult]:
    """The lowest state found for each Hamiltonian of a line of parameters.

    Every minimization starts from the vacuum of the phonons, from the best state without squeezing, and in the Holstein
    model from the state without hopping. Then the state of every point is also a start for its neighbors, until no
    energy falls.
    """
    vacuum = vqs.BosonGaussian.vacuum(n)
    found = {}
    for i, H in enumerate(line):
        coherent = minimizers.minimize(H, vqs.Coherent(vacuum.Delta_R)).value
        starts = [vacuum, replace(vacuum, Delta_R=coherent.Delta_R)]
        if not H.ssh:
            starts.append(polaron.localized(n, H.g, H.omega))
        found[i] = solvers.lowest([minimize(H, start) for start in starts])
    found = solvers.lowest_from_neighbors(
        found, lambda i: [j for j in (i - 1, i + 1) if j in found], lambda i, start: minimize(line[i], start)
    )
    return [result.checked() for result in found.values()]


def describe(results: Sequence[SolveResult]) -> dict:
    """Energy, weight of the bare electron, and phonons in squeezed pairs."""
    states = jax.tree.map(lambda *leaves: jnp.stack(leaves), *(result.value for result in results))
    n = states.Delta_R.shape[-1] // 2
    return {
        "energy": np.array([result.objective for result in results]),
        "residue": jax.vmap(polaron.residue)(states),
        "squeezed": (jnp.trace(states.Gamma_b, axis1=1, axis2=2) - 2 * n) / 4,
        "residual": np.array([result.residual for result in results]),
    }


class Band(Config):
    """Lowest states of one model at the `MOMENTA` (Figs. 1(a, b), 2, 3 and 4)."""

    model: Model
    g: float
    n: int = 50

    def compute(self, run: Run) -> tuple[dict, dict]:
        line = [operator.Polaron(k, self.g, self.model == "SSH") for k in MOMENTA]
        results = lowest_states(line, self.n)
        # A minimization that starts from the state of the next larger momentum can stay in a higher minimum.
        followed = [results[-1]]
        for H in reversed(line[:-1]):
            followed.insert(0, minimize(H, followed[0].value).checked())
        above, clouds = describe(followed), [polaron.cloud(result.value) for result in results]
        return {}, {
            "k": np.array(MOMENTA),
            **describe(results),
            **{f"{name}_followed": above[name] for name in ("energy", "residue")},
            "mean": jnp.stack([cloud.Delta_R for cloud in clouds]),
            "covariance": jnp.stack([cloud.Gamma_b for cloud in clouds]),
        }


class Crossover(Config):
    """Lowest states of the Holstein model at zero momentum for the couplings of Fig. 1(c, d)."""

    n: int = 50

    def compute(self, run: Run) -> tuple[dict, dict]:
        g = np.arange(1, 41) / 20
        return {}, {"g": g, **describe(lowest_states([operator.Polaron(0.0, x) for x in g.tolist()], self.n))}


class Injection(Config):
    """Evolution after one electron with the momentum `k` is added to the vacuum of the phonons (Figs. 5 to 7).

    `gram` holds the overlaps of the states at all pairs of times 0, 0.2, 0.4, ...
    """

    model: Model
    g: float
    k: float
    n: int = 50
    dt: float = 0.005
    duration: float = 100.0

    def compute(self, run: Run) -> tuple[dict, dict]:
        def observe(ket, H, initial):
            cloud = polaron.cloud(ket.state)
            samples = {
                "overlap": initial.overlap(ket),
                "x": cloud.Delta_R[: self.n],
                "p": cloud.Delta_R[self.n :],
                "variance": jnp.diag(cloud.Gamma_b)[: self.n],
                "energy": ket.state.expect(H),
                "purity": bosons.purity_defect(ket.state.Gamma_b),
            }
            return samples, ket

        H = operator.Polaron(self.k, self.g, self.model == "SSH")
        evolution = driver.RealTime(H, vqs.BosonKet(vqs.BosonGaussian.vacuum(self.n)), dt=self.dt)
        steps, stride = round(self.duration / self.dt), round(SAMPLE / self.dt)
        _, (samples, kets) = evolution.trajectory(steps, observe, stride=stride)
        some = jax.tree.map(lambda leaf: leaf[:: round(0.2 / SAMPLE)], kets)
        gram = jax.lax.map(lambda bra: jax.vmap(bra.overlap)(some), some)
        energy, purity = samples.pop("energy"), samples.pop("purity")
        metrics = {"energy_drift": float(np.ptp(energy)), "purity_defect": float(purity.max())}
        return metrics, {**samples, "gram": gram}


COUPLINGS = (0.5, 1.0, 1.5, 2.0)
BANDS = [Band(model=model, g=g, n=n) for model in ("Holstein", "SSH") for g in COUPLINGS for n in (25, 50, 100)]
CROSSOVERS = [Crossover(n=n) for n in (25, 50, 100)]
# The model, coupling and momentum of every curve of Fig. 5 and of every row of Figs. 6 and 7.
SPECTRA = {
    "HB": ("Holstein", 0.5, 0.0),
    "HR": ("Holstein", 1.0, 0.0),
    "SB": ("SSH", 0.5, 0.0),
    "SR": ("SSH", 1.0, 0.88),
}
MAPS = {
    "6abc": ("Holstein", 1.0, 0.0),
    "6def": ("Holstein", 1.0, round(np.pi / 2, 12)),
    "7abc": ("SSH", 1.0, 0.0),
    "7def": ("SSH", 1.0, 0.88),
}
CASES = [*dict.fromkeys([*SPECTRA.values(), *MAPS.values()])]
INJECTIONS = {
    case: [Injection(model=case[0], g=case[1], k=case[2], dt=dt) for dt in (0.005, 0.01)] for case in CASES
}


# ---------------------------------------------------------------------------
# States: Figs. 1–4
# ---------------------------------------------------------------------------


def bands(runs: Sequence[Run]) -> pd.DataFrame:
    names = ("k", "energy", "residue", "squeezed", "residual", "energy_followed", "residue_followed")
    tables = []
    for run in runs:
        arrays = run.load_arrays()
        table = pd.DataFrame({name: arrays[name] for name in names})
        tables.append(table.assign(model=run.config.model, g=run.config.g, n=run.config.n))
    return pd.concat(tables)[["model", "g", "n", *names]]


def crossover(runs: Sequence[Run]) -> pd.DataFrame:
    tables = [pd.DataFrame(run.load_arrays()).assign(n=run.config.n) for run in runs]
    return pd.concat(tables)[["n", "g", "energy", "residue", "squeezed", "residual"]]


CLOUDS = {  # the momentum of every cloud in Figs. 2 and 4, and the run that has it
    "2ac": (0.0, Band(model="Holstein", g=1.0)),
    "2bd": (np.pi / 2, Band(model="Holstein", g=1.0)),
    "4ac": (0.0, Band(model="SSH", g=0.5)),
    "4bd": (0.88, Band(model="SSH", g=1.0)),
}


def clouds(runs: Sequence[Run]) -> xr.Dataset:
    """Means and covariance of the phonons around the electron, at the sites −25 to 24."""
    order = np.arange(-25, 25)
    mean, covariance = [], []
    for (k, _), run in zip(CLOUDS.values(), runs, strict=True):
        i = int(np.argmin(np.abs(np.array(MOMENTA) - k)))
        arrays = run.load_arrays()
        mean.append(arrays["mean"][i].reshape(2, 50)[:, order])
        covariance.append(arrays["covariance"][i].reshape(2, 50, 2, 50)[:, :, [0, 1], :].diagonal(axis1=0, axis2=2))
    blocks = np.moveaxis(np.array(covariance), -1, 1)[:, :, order][:, :, :, order]
    return xr.Dataset(
        {
            "mean": (("panels", "quadrature", "site"), np.array(mean)),
            "covariance": (("panels", "quadrature", "site", "other_site"), blocks),
        },
        {"panels": [*CLOUDS], "quadrature": ["x", "p"], "site": order, "other_site": order},
        {"title": "Phonons around the electron in Figs. 2 and 4 of arXiv:1707.05902v1"},
    ).astype("float32", keep_attrs=True)


def agreement() -> pd.DataFrame:
    """Largest and root-mean-square distance of the published points in Figs. 1–4 from the calculated curves.

    The curves are straight lines between the momenta of the ring, the couplings 0.1, 0.2, ... or the sites. `within`
    counts the points that are not farther away than the error of the reading, which is `value_error` and the slope of
    the curve times `x_error`. The published SSH bands at g = 2 are also compared with the followed states.
    """
    published = pd.read_csv(DATA / "published_curves.csv")
    band, coupling = pd.read_csv(DATA / "bands.csv"), pd.read_csv(DATA / "crossover.csv").query("n == 50")[1::2]
    cloud = read_data(DATA / "clouds.nc")["mean"]
    on_ring = band[(band["n"] == 50) & np.isclose(band["k"].to_numpy()[:, None], RING).any(axis=1)]
    rows = []
    for (panel, series), points in published.groupby(["panel", "series"], sort=False):
        quantity = {"a": "energy", "b": "residue", "c": "energy", "d": "residue"}[panel[1]]
        if panel in ("1c", "1d"):
            curves = {series: (2 * coupling["g"] ** 2, coupling[quantity])}
        elif panel[0] in "13":
            model = {"1": "Holstein", "3": "SSH"}[panel[0]]
            curve = on_ring[(on_ring["model"] == model) & (on_ring["g"] == float(series.removeprefix("g = ")))]
            curves = {series: (curve["k"], curve[quantity])}
            if model == "SSH" and series == "g = 2":
                curves[f"{series}, followed"] = curve["k"], curve[f"{quantity}_followed"]
        else:
            profile = cloud.sel(panels=panel + {"a": "c", "b": "d"}[panel[1]], quadrature=series)
            curves = {series: (profile["site"], profile)}
        for name, (x, y) in curves.items():
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            difference = points["value"] - np.interp(points["x"], x, y)
            slope = np.interp(points["x"], (x[1:] + x[:-1]) / 2, np.abs(np.diff(y) / np.diff(x)))
            within = int((difference.abs() <= points["value_error"] + slope * points["x_error"]).sum())
            rms, reading = np.sqrt((difference**2).mean()), points["value_error"].iloc[0]
            rows.append((panel, name, len(points), within, difference.abs().max(), rms, reading))
    return pd.DataFrame(rows, columns=["panel", "series", "points", "within", "largest", "rms", "value_error"])


# ---------------------------------------------------------------------------
# Evolution after the electron is added: Figs. 5–7
# ---------------------------------------------------------------------------


def injection(runs: Sequence[Run]) -> xr.Dataset:
    """Overlaps with the initial state every 0.05 for Fig. 5, and the maps of Figs. 6 and 7 every 0.25."""
    arrays = {(run.config.model, run.config.g, run.config.k): run.load_arrays() for run in runs}
    order, times = np.arange(-25, 25), np.arange(2001) * SAMPLE
    maps = {
        name: (("panels", "time", "site"), np.array([arrays[case][name][::5][:, order] for case in MAPS.values()]))
        for name in ("x", "p", "variance")
    }
    overlap = np.array([arrays[case]["overlap"] for case in SPECTRA.values()], dtype="complex64")
    return xr.Dataset(
        {"overlap": (("curve", "fine_time"), overlap), **{k: (d, v.astype("float32")) for k, (d, v) in maps.items()}},
        {"curve": [*SPECTRA], "panels": [*MAPS], "fine_time": times, "time": times[::5], "site": order},
        {"title": "Evolution after one electron is added to the vacuum of the phonons"},
    )


def limits(runs: Sequence[Run]) -> pd.DataFrame:
    """Smallest and largest values of the maps in Figs. 6 and 7 next to the ends of the published color bars.

    The published maps of the means show half of ⟨x⟩ and ⟨p⟩, so the calculated values are halved here as well.
    """
    published = pd.read_csv(DATA / "published_limits.csv", index_col="panel")
    rows = []
    for run in runs:
        config, arrays = run.config, run.load_arrays()
        for panels, case in MAPS.items():
            if case != (config.model, config.g, config.k):
                continue
            for letter, name, scale in zip(panels[1:], ("x", "p", "variance"), (0.5, 0.5, 1.0), strict=True):
                values, panel = scale * arrays[name], panels[0] + letter
                printed = published.loc[panel]
                rows.append((panel, name, config.dt, values.min(), printed["lower"], values.max(), *printed[1:]))
    columns = ["panel", "quantity", "dt", "smallest", "published_lower", "largest", "published_upper", "reading_error"]
    return pd.DataFrame(rows, columns=columns).sort_values(["dt", "panel"])


def map_agreement() -> pd.DataFrame:
    """Correlation of every published map with the calculated map of the same panel and of the other momentum."""
    published = read_data(DATA / "published_maps.nc")["value"]
    calculated = read_data(DATA / "injection.nc").sel(site=published["site"])
    names = dict(zip("abcdef", ("x", "p", "variance") * 2, strict=True))
    row = {"a": "abc", "b": "abc", "c": "abc", "d": "def", "e": "def", "f": "def"}
    rows = []
    for panel in published["panel"].to_numpy():
        name, own = names[panel[1]], panel[0] + row[panel[1]]
        found = []
        for panels in (own, panel[0] + {"abc": "def", "def": "abc"}[own[1:]]):
            values = calculated[name].sel(panels=panels)[:-1].to_numpy().reshape(100, 4, -1).mean(axis=1)
            found.append(np.corrcoef(published.sel(panel=panel).to_numpy().ravel(), values.T.ravel())[0, 1])
        rows.append((panel, name, *found))
    first, second = (published.sel(panel=panel).to_numpy().ravel() for panel in ("7a", "7d"))
    rows.append(("7a", "published 7d", np.corrcoef(first, second)[0, 1], np.nan))
    return pd.DataFrame(rows, columns=["panel", "quantity", "correlation", "correlation_other_momentum"])


def spectrum(overlap: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray]:
    r"""$A(\omega) = \pi^{-1} \mathrm{Re} \int_0^T e^{i\omega t} C(t) dt$ at multiples of $2\pi/T$ in [−4.5, 0.5]."""
    m = round(duration / SAMPLE)
    samples = np.append((overlap[0] + overlap[m]) / 2, overlap[1:m])  # trapezoids; the phase is the same at both ends
    omega = np.fft.fftshift(2 * np.pi * np.fft.fftfreq(m, SAMPLE))
    A = np.fft.fftshift(duration / np.pi * np.fft.ifft(samples).real)
    shown = (omega >= -4.5) & (omega <= 0.5)
    return omega[shown], A[shown]


def durations() -> pd.DataFrame:
    """Duration T for which `spectrum`, joined by straight lines, fits the points read from every curve of Fig. 5.

    `rms` and `largest` are the distances of the points from this line in pixels of the published figure. `second` is
    the best duration that differs by more than 3 from the first one.
    """
    points = pd.read_csv(OVERLAP / "fig5" / "digitized.csv").query("frame == 0")
    # Pixels per unit of ω and of A in the two panels.
    scale = {"Holstein": (107.5, 13.95), "SSH": (103.2, 15.55)}
    overlap = read_data(DATA / "injection.nc")["overlap"]
    trials = np.arange(400, 2001) * SAMPLE
    rows = []
    for curve, (model, *_) in SPECTRA.items():
        pixels = np.array(scale[model])
        read = points[points["series"] == curve][["omega_t0", "A_plot"]].to_numpy() * pixels
        distances = []
        for duration in trials:
            omega, A = spectrum(overlap.sel(curve=curve).to_numpy(), duration)
            # The figure ends at A = 0.
            distances.append(polyline_distance(read, np.stack([omega, np.maximum(A, 0)], axis=1) * pixels))
        rms = np.sqrt(np.mean(np.square(distances), axis=1))
        best = int(np.argmin(rms))
        far = np.where(np.abs(trials - trials[best]) > 3, rms, np.inf)
        second = int(np.argmin(far))
        largest = distances[best].max()
        rows.append((curve, len(read), trials[best], rms[best], largest, trials[second], rms[second]))
    columns = ["curve", "points", "duration", "rms", "largest", "second_duration", "second_rms"]
    return pd.DataFrame(rows, columns=columns)


def spectral_lines() -> pd.DataFrame:
    """The curves of Fig. 5: `spectrum` for the durations that fit them."""
    overlap = read_data(DATA / "injection.nc")["overlap"]
    tables = []
    for _, row in pd.read_csv(DATA / "durations.csv").iterrows():
        omega, A = spectrum(overlap.sel(curve=row["curve"]).to_numpy(), row["duration"])
        tables.append(pd.DataFrame({"curve": row["curve"], "omega": omega, "A": A}))
    return pd.concat(tables)


def two_times(runs: Sequence[Run]) -> pd.DataFrame:
    """Errors of every evolution, and the overlaps G of the states at two times compared with C(t − t').

    One Hamiltonian that acts exactly gives G(t', t) = C(t − t'), and both matrices are positive. The equations of
    motion of the variational state do not have this property. Eigenvalues are divided by the number of times.
    """
    rows = []
    for run in runs:
        config, gram = run.config, jnp.asarray(run.load_arrays()["gram"])
        returns = spectra.lag_matrix(gram[0])
        eigenvalues = jnp.linalg.eigvalsh(returns) / len(gram)
        omega, A = spectra.fejer(returns, 0.2, n_fft=16384)
        rows.append(
            {
                **{name: getattr(config, name) for name in ("model", "g", "k", "dt")},
                "energy_drift": run.metrics["energy_drift"],
                "purity_defect": run.metrics["purity_defect"],
                "least_eigenvalue": float(eigenvalues[0]),
                "negative_eigenvalues": float(jnp.minimum(eigenvalues, 0).sum()),
                "largest_difference": float(jnp.abs(gram - returns).max()),
                "least_A": float(A.min()),
                "negative_area": float(jnp.maximum(-A, 0).sum() * (omega[1] - omega[0])),
            }
        )
    return pd.DataFrame(rows).sort_values(["dt", "model", "g", "k"])


def two_time_spectra(runs: Sequence[Run]) -> xr.Dataset:
    """Spectra with a triangular window from C(t) and from the overlaps at two times, for T = 100."""
    curves = []
    for run in runs:
        gram = jnp.asarray(run.load_arrays()["gram"])
        omega, from_returns = spectra.fejer(spectra.lag_matrix(gram[0]), 0.2, n_fft=16384)
        curves.append((from_returns, spectra.fejer(gram, 0.2, n_fft=16384)[1]))
    shown = np.asarray((omega >= -4.5) & (omega <= 0.5))
    return xr.Dataset(
        {"A": (("curve", "matrix", "omega"), np.array(curves)[..., shown].astype("float32"))},
        {"curve": [*SPECTRA], "matrix": ["returns", "two times"], "omega": np.asarray(omega)[shown]},
        {"title": "Spectra after one electron is added, with the window 1 - t/100"},
    )


def lines() -> pd.DataFrame:
    """The fourteen maxima that are visible in Fig. 5, and the nearest maxima of the calculated spectra."""
    published = pd.read_csv(OVERLAP / "fig5" / "peaks.csv")
    sampled, smooth = pd.read_csv(DATA / "spectral_lines.csv"), read_data(DATA / "two_time_spectra.nc")["A"]
    rows = []
    for _, line in published.iterrows():
        curve, omega = line["series"], line["omega_t0"]
        own = sampled[sampled["curve"] == curve]
        # The largest of the points next to the published maximum.
        near = own[(own["omega"] - omega).abs() < 0.15]
        top = near.loc[near["A"].idxmax()]
        nearest = []
        for matrix in smooth["matrix"].to_numpy():
            position, _ = spectra.maxima(smooth["omega"].to_numpy(), smooth.sel(curve=curve, matrix=matrix).to_numpy())
            nearest.append(position[np.argmin(np.abs(position - omega))])
        rows.append((curve, omega, line["dw"], top["omega"], line["A_plot"], line["dA"], top["A"], *nearest))
    columns = ["curve", "published_omega", "omega_error", "omega", "published_A", "A_error", "A"]
    return pd.DataFrame(rows, columns=[*columns, "omega_returns", "omega_two_times"])


FINE = [INJECTIONS[case][0] for case in CASES]
FILES = {
    "bands.csv": (BANDS, bands),
    "crossover.csv": (CROSSOVERS, crossover),
    "clouds.nc": ([band for _, band in CLOUDS.values()], clouds),
    "agreement.csv": (None, agreement),
    "injection.nc": (FINE, injection),
    "limits.csv": ([run for case in MAPS.values() for run in INJECTIONS[case]], limits),
    "map_agreement.csv": (None, map_agreement),
    "durations.csv": (None, durations),
    "spectral_lines.csv": (None, spectral_lines),
    "two_times.csv": ([run for runs in INJECTIONS.values() for run in runs], two_times),
    "two_time_spectra.nc": ([INJECTIONS[case][0] for case in SPECTRA.values()], two_time_spectra),
    "lines.csv": (None, lines),
}


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        fig = draw(*(read_data(DATA / source) for source in sources))
        plotting.savefig(fig, HERE / f"repro_1707_{name}.pdf", close=True)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
