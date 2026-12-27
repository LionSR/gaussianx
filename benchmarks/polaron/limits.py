r"""The Gaussian states against perturbation theory in the coupling and in the hopping, and the minimum of an SSH band.

    python benchmarks/polaron/limits.py    # about a minute

Writes `weak.csv`, `atomic.csv` and `minimum.csv` in `data/`. The ring has 50 sites and $\omega_0 = 0.5$.
"""

from itertools import product
from pathlib import Path
from typing import Literal

import jax
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from gaussianx import operator, polaron, vqs
from gaussianx.experiment import SweepOptions, make_files, run_cli
from reproduce_1707_05902 import RING, minimize

DATA = Path(__file__).resolve().parent / "data"
N = 50
VACUUM = vqs.BosonGaussian.vacuum


def weak() -> pd.DataFrame:
    """Difference from the second order in the coupling, in units of g⁴."""
    rows = []
    for ssh, k, g in product((False, True), RING[[0, 3, 5]].tolist(), (0.0625, 0.125, 0.25, 0.5)):
        H = operator.Polaron(k, g, ssh)
        best = minimize(H, VACUUM(N)).checked()
        E2, Z2 = map(float, polaron.weak_coupling(H, N))
        E, Z = float(best.objective), float(polaron.residue(best.value))
        rows.append(("SSH" if ssh else "Holstein", k, g, E, E2, (E - E2) / g**4, Z, Z2, (Z - Z2) / g**4))
    columns = ["model", "k", "g", "E", "E_second_order", "dE_over_g4", "Z", "Z_second_order", "dZ_over_g4"]
    return pd.DataFrame(rows, columns=columns)


def atomic() -> pd.DataFrame:
    """Expansion of the Holstein model in the hopping: `captured` is the part of the second order that E contains."""
    rows = []
    for (g, t0), k in product([(1.5, 1.0), (2.0, 1.0), (1.0, 0.05), (1.0, 0.1), (1.0, 0.2)], (0.0, np.pi / 2, np.pi)):
        H = operator.Polaron(k, g, t0=t0)
        best = minimize(H, polaron.localized(N, g)).checked()
        first, second, Z0 = map(float, polaron.strong_coupling(H))
        E = float(best.objective)
        captured, Z = (E - first) / (second - first), float(polaron.residue(best.value))
        rows.append((g, t0, k, E, first, second, captured, Z, Z0))
    columns = ["g", "t0", "k", "E", "E_first_order", "E_second_order", "captured", "Z", "Z_zeroth_order"]
    return pd.DataFrame(rows, columns=columns)


def minimum() -> pd.DataFrame:
    """The SSH band at g = 1 near its minimum, where dE/dk = 0 for the state that minimizes the energy at each k."""

    def state(k):
        return minimize(operator.Polaron(k, 1.0, True), VACUUM(N)).checked()

    slope = jax.grad(lambda k, state: operator.Polaron(k, 1.0, True).energy(state))
    lowest = brentq(lambda k: float(slope(k, state(k).value)), 0.75, 0.88, xtol=1e-10)
    rows = []
    points = {"ring, j = 6": RING[6], "minimum": lowest, "ring, j = 7": RING[7], "caption of Fig. 4": 0.88}
    for name, k in points.items():
        best = state(float(k))
        rows.append((name, k, float(best.objective), float(polaron.residue(best.value))))
    return pd.DataFrame(rows, columns=["momentum", "k", "E", "Z"])


class Options(SweepOptions):
    stage: Literal["run", "collect", "plot"] = "collect"  # no run is kept


def main(options: Options) -> None:
    make_files({"weak.csv": (None, weak), "atomic.csv": (None, atomic), "minimum.csv": (None, minimum)}, DATA, options)


if __name__ == "__main__":
    run_cli(Options, main)
