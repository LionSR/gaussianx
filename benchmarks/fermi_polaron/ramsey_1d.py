r"""Fig. 3 of `arXiv:2008.02416v5`: the Fermi sea after the impurity is switched on, and the absorption spectra.

`reproduce_1d_figures.py` explains the units and draws the figure from the files that this script writes to
`data_2008/`. An evolution takes 0.4 to 3.5 hours on one core. Run from the repository root::

    python benchmarks/fermi_polaron/ramsey_1d.py --workers 19        # all runs
    python benchmarks/fermi_polaron/ramsey_1d.py --stage collect     # the data files
    python benchmarks/fermi_polaron/reproduce_1d_figures.py --stage plot
"""

from functools import partial
from typing import Any

import jax
import numpy as np
import pandas as pd
from reproduce_1d_figures import DATA, HERE, SOLVER, GroundState, Quench, ring, times

from gaussianx.experiment import Config, Run, SweepOptions, make_files, run_cli
from gaussianx.models import fermi_polaron as fp
from gaussianx.observable import spectra
from gaussianx.vqs import SlaterKet

GAMMA = 5.0
OMEGA = np.linspace(-0.5, 4.0, 1126)  # relative to the ground state
ETA = 0.008  # damping of the spectra. The paper does not give its window.

Point = dict[str, Run]  # the runs with the names of `point`


class Starts(Config):
    """Ground state at Q = 1 from that at Q = 0, from the same state with noise, and from the Fermi sea."""

    N: int = 251

    def compute(self, run: Run) -> dict[str, dict[str, float]]:
        H = ring(self.N, GAMMA, Q=1.0)
        sea, X = H.fermi_sea(), fp.ground_state(H.with_Q(0.0), **SOLVER).checked().value.orbitals
        noise = 1e-12 * jax.random.normal(jax.random.key(0), X.shape, X.dtype)
        rows = {}
        for name, start in {"warm": SlaterKet(X), "warm_perturbed": SlaterKet(X + noise), "fermi_sea": sea}.items():
            ground = fp.ground_state(H, start, **SOLVER).checked()
            rows[name] = {
                "residue": float(fp.residue(ground.value, sea)),
                "energy_over_EF": ground.objective / H.E_F,
                "residual": ground.residual,
                "iters": ground.steps,
            }
        return rows


def point(N: int, Q: float, dt: float = 0.05, cutoff: float = 5.0) -> dict[str, Config]:
    """Evolution of the Fermi sea with the total momentum `Q`, and the ground states at Q = 0 and at `Q`."""
    ground = partial(GroundState, gamma=GAMMA, N=N, cutoff=cutoff)
    evolution = Quench(gamma=GAMMA, Q=Q, T=140.0, N=N, cutoff=cutoff, dt=dt)
    return {"rest": ground(Q=0.0), "ground": ground(Q=Q), "evolution": evolution}


def frequency(runs: Point) -> float:
    """Energy of the ground state relative to the initial state without interaction, which has the energy Q^2."""
    return runs["ground"].metrics["energy"] - runs["ground"].config.Q ** 2


def spectrum(runs: Point, eta: float = ETA) -> np.ndarray:
    evolution = runs["evolution"]
    S = evolution.load_arrays()["S"]
    return np.asarray(spectra.absorption(S, times(evolution), OMEGA + frequency(runs), eta=eta))


def peaks(runs: Point, eta: float = ETA) -> dict[str, dict[str, float]]:
    """Highest points of the spectrum: at Q = 1 one at the threshold and one of the collective mode."""
    A = spectrum(runs, eta)
    ranges = {"peak": (-0.5, 4.0)}
    if runs["ground"].config.Q:
        ranges = {"threshold_peak": (-0.5, 0.35), "collective_peak": (0.35, 1.5)}
    found = {}
    for name, (low, high) in ranges.items():
        i = np.argmax(np.where((OMEGA >= low) & (OMEGA < high), A, -np.inf))
        found[name] = {"omega": float(OMEGA[i]), "height": float(A[i])}
    return found


def row(runs: Point) -> dict[str, Any]:
    """Settings, ground state, errors and peaks of a point."""
    ground, evolution = runs["ground"], runs["evolution"]
    config = evolution.config
    values = {
        "N": config.N,
        "Q_over_kF": config.Q,
        "dt_tF": config.dt,
        "lambda_over_kF": config.cutoff,
        "residue": ground.metrics["residue"],
        "residual": ground.metrics["residual"],
        "w_gs": frequency(runs),
        "energy_drift": evolution.metrics["energy_drift"],
        "unitarity_error": evolution.metrics["unitarity_error"],
        "modes": ground.config.model().n_modes,
        "seconds": evolution.metrics["seconds"],
        "abs_S_end": float(abs(evolution.load_arrays()["S"][-1])),
    }
    if config.Q:  # distance to the plasmon, which has the energy E_F at Q = 1
        values["w_pm"] = 1.0 - (ground.metrics["energy"] - runs["rest"].metrics["energy"])
    return values | peaks(runs)


def summary(points: dict[str, Point]) -> dict[str, Any]:
    shown = {"Q0": "N251-Q0-dt0.05-lam5", "QkF": "N251-Q1-dt0.05-lam5"}
    return {
        "target": {"N": 251, "T_tF": 140.0, **shown},
        "eta": ETA,
        "points": {label: row(runs) for label, runs in points.items()},
        "window": {f"{eta:g}": {p: peaks(points[p], eta) for p in shown.values()} for eta in (0.0, 0.004, ETA)},
    }


def traces(shown: dict[str, Point]) -> pd.DataFrame:
    columns = {"t_tF": times(shown["Q0"]["evolution"])}
    for name, runs in shown.items():
        S = runs["evolution"].load_arrays()["S"]
        columns |= {f"re_S_{name}": S.real, f"im_S_{name}": S.imag}
    return pd.DataFrame(columns).round(7)


def absorption(shown: dict[str, Point]) -> pd.DataFrame:
    return pd.DataFrame({"omega_tF": OMEGA} | {f"A_{name}": spectrum(runs) for name, runs in shown.items()}).round(6)


def starts(run: Run) -> dict[str, Any]:
    return {name: ground for name, ground in run.metrics.items() if name != "seconds"}


def files() -> dict[str, tuple]:
    """Runs of every data file, and the function that makes the file of them."""
    settings = [{"N": N} for N in (151, 201, 251)] + [{"N": 251, "dt": 0.025}, {"N": 251, "cutoff": 10.0}]
    points = [point(Q=Q, **setting) for setting in settings for Q in (0.0, 1.0)]
    names = [f"N{p.N}-Q{p.Q:g}-dt{p.dt:g}-lam{p.cutoff:g}" for p in (runs["evolution"] for runs in points)]
    shown = {"Q0": point(251, 0.0), "QkF": point(251, 1.0)}
    return {
        "fig3_ramsey.json": (dict(zip(names, points)), summary),
        "fig3_ramsey_traces.csv": (shown, traces),
        "fig3_ramsey_spectra.csv": (shown, absorption),
        "fig3_sensitivity.json": (Starts(), starts),
    }


def main(options: SweepOptions) -> None:
    make_files(files(), DATA, options, root=HERE / "runs")


if __name__ == "__main__":
    run_cli(SweepOptions, main)
