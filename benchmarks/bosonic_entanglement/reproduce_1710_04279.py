r"""Compute Figs. 1 to 7 of `arXiv:1710.04279`, the growth of the entanglement between two bosonic modes.

    python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --workers 3      # compute the runs
    python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --stage collect  # the tables and the figures
    python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --stage plot     # only the figures

The states are superpositions of the pair states |n, n>. A space of T states holds those with n < T.
"""

from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array
from jax.scipy.special import entr
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import least_squares

from digitize_1710_04279 import PANELS
from figures_1710 import draw
from gaussianx.experiment import Config, Run, SweepOptions, cache_or_run, make_files, records, run_cli
from gaussianx.models import bosonic_instability as model
from gaussianx.observable.entanglement import boson_gaussian_entanglement_trajectory

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv", dtype={"panel": str, "curve": str})


def gaussian_entropy(coeffs: Array, delta: float, times: Array) -> Array:
    """Entropy of one mode at U = 0 for the Gaussian state with the covariance matrix of sum_n c_n |n, n>."""
    covariance, generator = model.pair_covariance(coeffs), model.quadratic_generator(delta)
    return boson_gaussian_entanglement_trajectory(covariance, generator, times, [0]).von_neumann


class Quench(Config):
    """Entropy of one mode while |n, n>, or the random state if `n` is missing, evolves in a space of `states` states.

    `edge` is the total probability of the last 5% of these states, at the time where it is largest. The truncation
    matters unless it is tiny.
    """

    delta: float
    U: float
    states: int
    n: int | None
    first: float
    last: float
    step: float

    def times(self) -> np.ndarray:
        return self.first + self.step * np.arange(round((self.last - self.first) / self.step) + 1)

    def compute(self, run: Run):
        p = model.pair_probabilities(self.delta, self.U, initial_state(run), self.times(), self.states)
        edge = p[:, int(0.95 * self.states) :].sum(axis=1).max()
        return {"edge": float(edge)}, {"entropy": entr(p).sum(axis=1)}


# ---------------------------------------------------------------------------
# The random state of Eq. (82), whose 101 coefficients the paper does not list
# ---------------------------------------------------------------------------


def amplitudes(quench: Quench, times: np.ndarray) -> np.ndarray:
    """Real and imaginary part of <n| exp(iHt) |m> for m <= 100, with the axes time, part, n, m."""
    diag, offdiag = map(np.asarray, model.pair_matrix(quench.delta, quench.U, quench.states))
    energies, vectors = eigh_tridiagonal(diag, offdiag)
    occupied = np.max(vectors[:101] ** 2, axis=0) > 1e-20
    energies, vectors = energies[occupied], vectors[:, occupied]
    parts = [[(vectors * wave(t * energies)) @ vectors[:101].T for wave in (np.cos, np.sin)] for t in times]
    return np.array(parts, np.float32)  # half a gigabyte for the four panels


def pair_entropy(coeffs: Array, amplitudes: Array) -> Array:
    """Entropy of one mode at the time of these amplitudes."""
    c = coeffs.astype(amplitudes.dtype)
    return jnp.sum(entr(jnp.sum((amplitudes @ c) ** 2, axis=0) / (c @ c) + 1e-30))


def deviations() -> Callable[[tuple[float, ...]], tuple[np.ndarray, np.ndarray]]:
    """Function of the coefficients that gives the deviations from published entropies, and their derivatives.

    The data are the entropies in the smallest space of every panel of Figs. 3 and 7, and every tenth point of the two
    lines in Fig. 3.
    """
    published = read("published").set_index(["panel", "curve"])
    numerical = jax.jit(jax.vmap(jax.value_and_grad(pair_entropy), (None, 0)))
    data = []
    for panel in ("3a", "3b", "7a", "7b"):
        curve = PANELS[panel].curves[-1]
        points = published.loc[(panel, curve)]
        data.append((numerical, (amplitudes(QUENCHES[panel][curve], points["x"]),), points["y"].to_numpy()))
    line = jax.jit(lambda *args: (gaussian_entropy(*args), jax.jacrev(gaussian_entropy)(*args)))
    for panel, delta in (("3a", 1.5), ("3b", 1.0)):
        points = published.loc[(panel, "Gaussian")][::10]
        data.append((line, (delta, points["x"].to_numpy()), points["y"].to_numpy()))

    @lru_cache(maxsize=1)  # The solver asks for the deviations and for their derivatives one after the other.
    def evaluate(coeffs: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
        found = [(*function(np.array(coeffs), *args), entropies) for function, args, entropies in data]
        differences = [values - entropies for values, _, entropies in found]
        return np.concatenate(differences), np.concatenate([slopes for _, slopes, _ in found]).astype(float)

    return evaluate


class RandomState(Config):
    """Normalized coefficients of the random state from least-squares fits to published entropies.

    The fits start from `starts` sets of random numbers between 0 and 1. The array `fits` holds the root mean square
    deviation of each and the overlap of its state with the best one.
    """

    starts: int

    def compute(self, run: Run):
        evaluate = deviations()
        settings = {"bounds": (0, np.inf), "max_nfev": 800, "ftol": 1e-7, "xtol": 1e-9, "gtol": 1e-12}
        starts = [np.random.default_rng(seed).random(101) for seed in range(self.starts)]
        fits = [
            least_squares(lambda c: evaluate(tuple(c))[0], start, lambda c: evaluate(tuple(c))[1], **settings)
            for start in starts
        ]
        states = np.array([fit.x / np.linalg.norm(fit.x) for fit in fits])
        rms = np.array([np.sqrt(np.mean(fit.fun**2)) for fit in fits])
        best = np.argmin(rms)
        # Standard errors for independent deviations. The data do not depend on the norm of the coefficients, which
        # leaves 100 free parameters.
        slopes = fits[best].jac * np.linalg.norm(fits[best].x)
        variance = np.sum(fits[best].fun ** 2) / (len(fits[best].fun) - 100)
        errors = np.sqrt(variance * np.diag(np.linalg.pinv(slopes.T @ slopes, rcond=1e-10)))
        overlaps = states @ states[best]
        arrays = {"coefficients": states[best], "errors": errors, "fits": np.column_stack([rms, overlaps])}
        return {"rms": float(rms[best])}, arrays


def initial_state(run: Run) -> np.ndarray:
    """Coefficients of the initial state of a quench."""
    if run.config.n is None:
        return cache_or_run(RANDOM, RANDOM.compute, root=run.path.parent).load_arrays()["coefficients"]
    return np.eye(1, run.config.n + 1, run.config.n)[0]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

Panels = Mapping[str, Mapping[str, Run]]  # the runs of every curve


def random_state(run: Run) -> pd.DataFrame:
    arrays = run.load_arrays()
    return pd.DataFrame({"n": range(101), "coefficient": arrays["coefficients"], "error": arrays["errors"]})


def fits(run: Run) -> pd.DataFrame:
    return pd.DataFrame(run.load_arrays()["fits"], columns=["rms", "overlap"]).rename_axis("start").reset_index()


def first_maximum(run: Run) -> float:
    entropy = run.load_arrays()["entropy"]
    return entropy[np.flatnonzero(np.diff(entropy) < 0)[0]]


def curves(panels: Panels) -> pd.DataFrame:
    """Entropy over the time, and in the insets of Fig. 5 its first maximum over U."""
    tables = {}
    for panel, runs in panels.items():
        if "inset" in panel:
            tables[panel, "maximum"] = [run.config.U for run in runs.values()], [*map(first_maximum, runs.values())]
            continue
        axes, _, _, lines, logarithmic = PANELS[panel]
        t = np.linspace(*axes.x_values, 201)
        t = np.exp(t) if logarithmic else t
        for curve, run in zip(lines, runs.values(), strict=False):  # A single line belongs to all runs.
            tables[panel, curve] = t, gaussian_entropy(initial_state(run), run.config.delta, t)
        for curve, run in runs.items():
            tables[panel, curve] = run.config.times(), run.load_arrays()["entropy"]
    rows = [pd.DataFrame({"panel": p, "curve": curve, "x": x, "y": y}) for (p, curve), (x, y) in tables.items()]
    return pd.concat(rows)


def agreement(panels: Panels) -> pd.DataFrame:
    """Differences of the published curves from ours, which belong to spaces of `states` states."""
    published = {key: rows[["x", "y"]].to_numpy().T for key, rows in read("published").groupby(["panel", "curve"])}
    rows = []

    def compare(panel: str, curve: str, states: int | None, differences: Array) -> None:
        rms, largest = np.sqrt(np.mean(differences**2)), np.abs(differences).max()
        rows.append((panel, curve, states, len(differences), float(rms), float(largest)))

    for panel, runs in panels.items():
        if "inset" in panel:
            compare(panel, "maximum", None, published[panel, "maximum"][1] - [*map(first_maximum, runs.values())])
            continue
        for curve, run in zip(PANELS[panel].lines, runs.values(), strict=False):
            t, entropy = published[panel, curve]
            compare(panel, curve, None, entropy - gaussian_entropy(initial_state(run), run.config.delta, t))
        for curve, run in runs.items():
            t, entropy = published[panel, curve.removesuffix(STATED)]
            ours = np.interp(t, run.config.times(), run.load_arrays()["entropy"])
            compare(panel, curve, run.config.states, entropy - ours)
    table = pd.DataFrame(rows, columns=["panel", "curve", "states", "points", "rms", "largest"])
    return table.astype({"states": "Int64"})


def summary(panels: Panels) -> pd.DataFrame:
    """Settings, weight at the end of the space and wall time of every run."""
    runs = {run.id: run for group in panels.values() for run in group.values()}  # Some belong to two curves.
    table = pd.DataFrame(records(runs.values())).astype({"n": "Int64"})
    return table[["delta", "U", "n", "states", "first", "last", "step", "edge", "seconds"]]


# ---------------------------------------------------------------------------
# Settings of the figures
# ---------------------------------------------------------------------------


def quench(delta: float, U: float, states: int, n: int | None, last: float, step: float, first: float = 0.0) -> Quench:
    return Quench(delta=delta, U=U, states=states, n=n, first=first, last=last, step=step)


RANDOM = RandomState(starts=8)
STATED = " as stated"  # curves with the number of states in the caption where the published ones belong to another
QUENCHES = {
    "1a": {
        "1.5": quench(1.5, 0.0, 50_000, 0, 4.2, 0.1),
        "1.0": quench(1.0, 0.0, 50_000, 0, 8.0, 0.1),
        "0.5": quench(0.5, 0.0, 50_000, 0, 8.0, 0.1),
    },
    "1b": {
        "1.5": quench(1.5, 0.0, 50_000, 1, 4.2, 0.1),
        "1.0": quench(1.0, 0.0, 50_000, 1, 8.0, 0.1),
        "0.5": quench(0.5, 0.0, 50_000, 1, 8.0, 0.1),
    },
    "2a": {str(n): quench(1.5, 0.0, 50_000, n, 2.5, 0.05) for n in (50, 10, 1)},
    "2b": {str(n): quench(1.0, 0.0, 100_000, n, 20.0, 1.0, first=1.0) for n in (50, 10, 1)},
    "3a": {str(T): quench(1.5, 0.0, T, None, 2.5, 0.05) for T in (25_000, 10_000, 5_000)},
    "3b": {str(T): quench(1.0, 0.0, T, None, 20.0, 1.0, first=1.0) for T in (25_000, 10_000, 5_000)},
    "4a": {str(T): quench(1.5, 1e-4, T, 0, 5.0, 0.1) for T in (20_000, 10_000, 1_000)},
    "4b": {str(T): quench(1.0, 1e-6, T, 0, 51.0, 2.0, first=1.0) for T in (10_000, 3_000, 500)},
    "5a": {
        "1e-4": quench(1.5, 1e-4, 10_000, 0, 5.6, 0.1),
        "1e-3": quench(1.5, 1e-3, 50_000, 0, 5.0, 0.1),
        "1e-2": quench(1.5, 1e-2, 50_000, 0, 4.0, 0.1),
        "1e-4" + STATED: quench(1.5, 1e-4, 50_000, 0, 5.6, 0.1),
    },
    "5b": {
        "1e-6": quench(1.0, 1e-6, 50_000, 0, 135.0, 1.0, first=1.0),
        "1e-5": quench(1.0, 1e-5, 50_000, 0, 55.0, 1.0, first=1.0),
        "1e-4": quench(1.0, 1e-4, 50_000, 0, 40.0, 1.0, first=1.0),
    },
    "6a": {
        **{str(n): quench(1.5, 1e-4, 10_000, n, 5.0, 0.1) for n in (50, 10, 1)},
        **{str(n) + STATED: quench(1.5, 1e-4, 50_000, n, 5.0, 0.1) for n in (50, 10, 1)},
    },
    "6b": {str(n): quench(1.0, 1e-6, 50_000, n, 49.0, 2.0, first=1.0) for n in (50, 10, 1)},
    "7a": {
        "20000": quench(1.5, 1e-4, 20_000, None, 5.0, 0.1),
        "10000": quench(1.5, 1e-4, 20_000, None, 5.0, 0.1),
        "3000": quench(1.5, 1e-4, 3_000, None, 5.0, 0.1),
        "10000" + STATED: quench(1.5, 1e-4, 10_000, None, 5.0, 0.1),
    },
    "7b": {str(T): quench(1.0, 1e-6, T, None, 48.0, 2.0, first=2.0) for T in (30_000, 20_000, 5_000)},
}
QUENCHES["5a inset"] = {U: QUENCHES["5a"][U] for U in ("1e-4", "1e-3", "1e-2")}
QUENCHES["5a inset"]["1e-1"] = quench(1.5, 0.1, 50_000, 0, 3.0, 0.01)
QUENCHES["5b inset"] = {U: QUENCHES["5b"][U] for U in ("1e-6", "1e-5", "1e-4")}
QUENCHES["5b inset"]["1e-3"] = quench(1.0, 1e-3, 50_000, 0, 20.0, 0.1)

FIGURES = {f"fig{i}": {panel: runs for panel, runs in QUENCHES.items() if panel[0] == str(i)} for i in range(1, 8)}
FILES = {"random_state.csv": (RANDOM, random_state), "fits.csv": (RANDOM, fits)}
FILES |= {f"{name}.csv": (panels, curves) for name, panels in FIGURES.items()}
FILES |= {"runs.csv": (QUENCHES, summary), "agreement.csv": (QUENCHES, agreement)}


def plot() -> None:
    draw({name: read(name) for name in FIGURES}, HERE)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
