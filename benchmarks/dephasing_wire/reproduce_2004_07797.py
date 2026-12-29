r"""Compute Figs. 2, 3, 5 and S3 of `arXiv:2004.07797`, a ring of fermions with dephasing at one site.

    python benchmarks/dephasing_wire/reproduce_2004_07797.py --workers 3      # compute the runs
    python benchmarks/dephasing_wire/reproduce_2004_07797.py --stage collect  # the tables and the figures
    python benchmarks/dephasing_wire/reproduce_2004_07797.py --stage plot     # only the figures

The hopping $J$ is the unit of energy. Every ring starts from the Fermi sea with the momenta $|k| \le \pi/4$, and the
runs store samples at intervals of $0.1/J$.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from digitize_2004_07797 import PANELS, RATES
from figures_2004 import draw
from gaussianx.experiment import Config, Run, SweepOptions, make_files, records, run_cli
from gaussianx.gaussian import fermions
from gaussianx.models import dephasing_wire as wire

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

SITES = np.arange(-5, 6)  # with the density correlations of Figs. 5 and S3


def extrapolated(solve: Callable[[float], dict], dt: float) -> tuple[dict, float]:
    """Results of `solve` without their error of order dt^2, and the largest such error with the step dt / 2."""
    coarse, fine = solve(dt), solve(dt / 2)
    result = jax.tree.map(lambda a, b: (4.0 * b - a) / 3.0, coarse, fine)
    return result, max(float(jnp.max(jnp.abs(result[name] - fine[name]))) for name in result)


class Ring(Config):
    """Two-point function of N sites from Eq. (3).

    `removed` is the fraction of the fermions that left the momenta of the Fermi sea, and `excess` the density at site 0
    minus its value in the steady state of the infinite chain, both at the end.
    """

    N: int
    gamma: float
    time: float
    dt: float = 0.02

    def compute(self, run: Run):
        sea = wire.fermi_sea(self.N)

        def solve(dt):
            _, n0, C = wire.evolve_local_dephasing_momentum_strang(self.N, self.gamma, dt, round(self.time / dt))
            momentum = jnp.diagonal(jnp.fft.fft(jnp.fft.ifft(C, axis=0), axis=1)).real
            removed = 1.0 - jnp.vdot(sea, C).real / jnp.trace(sea).real
            return {"n0": n0[:: round(0.1 / dt)], "density": wire.density(C), "momentum": momentum, "removed": removed}

        arrays, step_error = extrapolated(solve, self.dt)
        excess = arrays["n0"][-1] - wire.steady_density(0, self.gamma)
        metrics = {"removed": arrays.pop("removed"), "excess": excess, "step_error": step_error}
        return {name: float(value) for name, value in metrics.items()}, arrays


class Correlations(Config):
    """Exact two-point function C and density covariance D on the sites |x| <= 5 of a ring."""

    N: int
    gamma: float
    time: float
    dt: float = 0.1

    def compute(self, run: Run):
        def solve(dt):
            steps, stride = round(self.time / dt), round(0.1 / dt)
            _, C, D = wire.evolve_local_dephasing_pairs(self.N, self.gamma, dt, steps, stride=stride)
            return {"C": C, "D": D}

        arrays, step_error = extrapolated(solve, self.dt)
        return {"step_error": step_error}, arrays


class Noise(Config):
    """Averages of C and D over realizations of the noise in Eq. (4), and the density n0 at site 0 in the first ones."""

    N: int
    gamma: float
    time: float
    realizations: int
    seed: int
    stored: int = 0
    dt: float = 0.05

    def compute(self, run: Run):
        settings = {"stride": round(0.1 / self.dt), "chunk_size": 1000, "n_store_trajs": self.stored, "seed": self.seed}
        steps = round(self.time / self.dt)
        _, C, D, n0 = wire.evolve_local_dephasing_sse(self.N, self.gamma, self.dt, steps, self.realizations, **settings)
        return {}, {"C": C, "D": D, "n0": n0}


# ---------------------------------------------------------------------------
# Curves in the coordinates of the figures
# ---------------------------------------------------------------------------


def across(covariance: np.ndarray) -> np.ndarray:
    """Covariance of the particle numbers on the five sites to the left and on the five to the right of site 0."""
    return covariance[..., SITES < 0, :][..., SITES > 0].sum(axis=(-2, -1))


def difference(covariance: np.ndarray) -> np.ndarray:
    """Variance of the difference of these two particle numbers."""
    return np.einsum("i,...ij,j", np.sign(SITES), covariance, np.sign(SITES))


def gaussian(C: np.ndarray) -> np.ndarray:
    """Density covariance of the Gaussian state with the two-point function C."""
    return np.asarray(fermions.density_correlations(fermions.normal_covariance(C))[1])


def thermal(temperatures: np.ndarray) -> np.ndarray:
    """`difference` in equilibrium at the density 1/4, on 1000 sites."""
    k = 2 * np.pi * np.arange(1000) / 1000
    waves = np.cos(np.multiply.outer(SITES[:, None] - SITES, k)) / len(k)

    def at(T: float) -> float:
        def filling(mu):
            return expit((mu + 2 * np.cos(k)) / T)

        return difference(gaussian(waves @ filling(brentq(lambda mu: filling(mu).mean() - 0.25, -4, 4))))

    return np.array([at(T) for T in temperatures])


def spectrum(gamma: float) -> Callable[[np.ndarray], np.ndarray]:
    """Local density of states at site 0 of the infinite chain."""
    return lambda omega: -np.asarray(wire.local_dephasing_retarded_greens(omega, gamma).imag) / np.pi


FORMULAS = {
    ("2a inset", "steady state"): lambda x: wire.steady_density(x.astype(int), 1.0),
    ("3b", "infinite chain"): lambda gamma: wire.steady_density(0, gamma),
    ("3c", "0"): spectrum(0.0),
    ("3c", "1"): spectrum(1.0),
    ("5d inset", "thermal"): thermal,
}


def line(panel: str, curve: str, x, y=None) -> pd.DataFrame:
    """Rows of a curve. Without `y`, one of `FORMULAS` gives it."""
    return pd.DataFrame({"panel": panel, "curve": curve, "x": x, "y": FORMULAS[panel, curve](x) if y is None else y})


def fig2(runs: tuple[Sequence[Run], Sequence[Run]]) -> pd.DataFrame:
    early, long = runs
    x = np.arange(121)
    rows = [line("2a", f"{run.config.time:g}", x, run.load_arrays()["density"][x]) for run in early]
    rows.append(line("2a inset", "steady state", np.arange(41, 201)))
    for run in long:
        gamma = run.config.gamma
        excess = run.load_arrays()["n0"][::2] - float(wire.steady_density(0, gamma))
        t = np.arange(len(excess)) / 5
        if gamma == 1:
            rows.append(line("2b", "1", np.log(t[1:]), np.log(excess[1:])))
            continue
        if gamma == 15:
            rows.append(line("2c", "15", t[200:], excess[200:]))
        rows.append(line("2c inset", f"{gamma:g}", t[25:126], np.log(excess[25:126])))
    return pd.concat(rows)


def fig3(runs: Sequence[Sequence[Run]]) -> pd.DataFrame:
    rows = [line("3a", str(rings[0].config.N), RATES, [run.metrics["removed"] for run in rings]) for rings in runs]
    arrays = [run.load_arrays() for run in runs[1]]  # 500 sites
    k = np.fft.fftshift(np.fft.fftfreq(500)) * 2
    rows.append(line("3a inset", "1", k, np.fft.fftshift(arrays[RATES.tolist().index(1.0)]["momentum"])))
    rows.append(line("3b", "ring", RATES, [run["n0"][2000] for run in arrays]))  # at the time 200
    rows.append(line("3b", "infinite chain", np.linspace(0, 1, 201) ** 2 * 42))
    omega = (np.arange(1000) - 499.5) / 100  # avoids the edges -2 and 2 of the band
    return pd.concat([*rows, line("3c", "0", omega), line("3c", "1", omega)])


def fig5(runs: tuple[Sequence[Run], Run]) -> pd.DataFrame:
    rings, singles = [run.load_arrays() for run in runs[0]], runs[1].load_arrays()["n0"]
    late = [run["D"][300:] for run in rings]  # the times from 30 to 90
    C, D = (rings[RATES_5.index(1.0)][name][:601] for name in "CD")
    t = np.arange(601) / 10
    temperatures = np.append(0.001, np.arange(1, 81) / 100)
    return pd.concat(
        [
            *(line("5a", str(number), t, n0 - C[:, 5, 5].real) for number, n0 in enumerate(singles, 1)),
            line("5b", "1", t, 1 - across(gaussian(C)) / across(D)),
            line("5c", "LR", RATES_5, [across(covariance).mean() for covariance in late]),
            line("5d", "total", RATES_5, [difference(covariance).mean() for covariance in late]),
            line("5d", "Fermi sea", [0, 6], difference(D[0])),
            line("5d inset", "thermal", temperatures),
        ]
    )


def fig_s3(runs: tuple[Run, Sequence[Run]]) -> pd.DataFrame:
    exact = runs[0].load_arrays()
    averages = {f"1e{round(np.log10(run.config.realizations))}": run.load_arrays() for run in runs[1]}
    t = np.arange(81) / 10
    rows = [line("S3a", name, t, (run["C"] - exact["C"][:81])[:, 5, 5].real) for name, run in averages.items()]
    for name, run in {**averages, "exact": exact}.items():
        excess = run["D"][:81] - gaussian(run["C"][:81])
        rows.append(line("S3b", name, t, np.linalg.norm(excess, 2, axis=(1, 2))))
    last = exact["D"][100] - gaussian(exact["C"][100])  # at the time 10
    return pd.concat([*rows, *(line("S3c", str(j), SITES, last[j + 5]) for j in SITES[::-1])])


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv", dtype={"panel": str, "curve": str})


def agreement() -> pd.DataFrame:
    """Differences of the published curves from ours, and the height of their axes.

    The random numbers in Figs. 5(a) and S3(a) cannot be compared one by one. Those in Fig. S3(b) are averages, which
    are compared with the exact values.
    """
    ours = pd.concat([read(name) for name in FIGURES]).set_index(["panel", "curve"])
    published, compared = read("published"), []
    for (panel, curve), points in published[~published["panel"].isin(["5a", "S3a"])].groupby(["panel", "curve"]):
        x = points["x"].to_numpy()
        if (panel, curve) in FORMULAS:
            computed = np.asarray(FORMULAS[panel, curve](x))
        else:
            known = ours.loc[[(panel, "exact" if panel == "S3b" else curve)]]
            computed = np.interp(x, known["x"], known["y"])
        compared.append(points.assign(curve="all" if panel == "S3c" else curve, difference=points["y"] - computed))
    differences = pd.concat(compared).sort_index().groupby(["panel", "curve"], sort=False)["difference"]
    table = differences.agg(points="size", rms=lambda d: np.sqrt(np.mean(d**2)), largest=lambda d: d.abs().max())
    heights = {name: np.ptp(panel.axes.y_values) for name, panel in PANELS.items()} | {"3a inset": 1.1, "S3c": 0.015}
    table["height"] = table.index.get_level_values("panel").map(heights)
    return table.reset_index()


def summary(runs: Sequence[Sequence[Run]]) -> pd.DataFrame:
    """Numbers of the runs without noise, with the error of the time step before the extrapolation and the wall time."""
    rows = [record for group in runs for record in records(group)]
    return pd.DataFrame(rows)[["N", "gamma", "time", "dt", "removed", "excess", "step_error", "seconds"]]


FIG_2A = [Ring(N=500, gamma=1.0, time=t) for t in (2.0, 10.0, 25.0, 50.0)]
FIG_2BC = [Ring(N=500, gamma=gamma, time=200.0, dt=0.01) for gamma in (1.0, 15.0, 30.0, 45.0)]
FIG_3 = [[Ring(N=N, gamma=gamma, time=0.478 * N) for gamma in RATES.tolist()] for N in (250, 500, 1000)]
STATED = [Ring(N=N, gamma=2.0, time=N / 4) for N in (250, 500, 1000)]  # the time in the caption of Fig. 3
RATES_5 = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
FIG_5 = [Correlations(N=200, gamma=gamma, time=90.0) for gamma in RATES_5]
SINGLE = Noise(N=200, gamma=1.0, time=60.0, realizations=3, seed=0, stored=3)
FIG_S3 = Correlations(N=20, gamma=1.0, time=10.0)
AVERAGES = [Noise(N=20, gamma=1.0, time=8.0, realizations=10**power, seed=power) for power in (4, 5, 6)]

FIGURES = {
    "fig2": ((FIG_2A, FIG_2BC), fig2),
    "fig3": (FIG_3, fig3),
    "fig5": ((FIG_5, SINGLE), fig5),
    "figS3": ((FIG_S3, AVERAGES), fig_s3),
}
FILES = {f"{name}.csv": content for name, content in FIGURES.items()}
FILES |= {
    "runs.csv": ((FIG_2A, FIG_2BC, *FIG_3, STATED, FIG_5, [FIG_S3]), summary),
    "agreement.csv": (None, agreement),
}


def plot() -> None:
    draw({name: read(name) for name in FIGURES}, HERE)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
