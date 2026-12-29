r"""Figs. 2 to 4 of `arXiv:2404.14148`: a Kondo impurity in an electron gas that couples to a cavity mode.

    python benchmarks/cavity_kondo/reproduce_2404_14148.py --workers 3      # compute the ground states
    python benchmarks/cavity_kondo/reproduce_2404_14148.py --stage collect  # write the tables and draw the figures

`README.md` explains the settings. Units are $\hbar = k_B = m = \omega_c = 1$.
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import entropy

from digitize_2404_14148 import PANELS
from figures_2404 import draw
from gaussianx import minimizers
from gaussianx.experiment import Config, Run, SweepOptions, make_files, records, run_cli
from gaussianx.models.cavity_kondo import (
    CavityKondoHamiltonian,
    cumulative_kondo_screening,
    poor_mans_kondo_temperature,
)
from gaussianx.models.kondo_parity import kondo_singlet_seed
from gaussianx.observable.spectra import first_downward_zero
from gaussianx.transformations import ad_frame_params

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

ETA = np.r_[0:0.51:0.05, 0.6:1.01:0.1, 1.2:3.01:0.2].round(2)  # collective light-matter couplings


class Ring(Config):
    r"""Slater determinants of lowest energy on a ring for all couplings `ETA`.

    The momenta $2\pi n / L$, $|n| \le N_e / 2$, hold $N_e$ electrons and one more that screens the impurity. There are
    two states for each coupling. The first ones are symmetric under $k \to -k$ and start from the Fermi sea without the
    cavity. The second ones may have a total momentum and are followed back from the strongest coupling.
    """

    n_electrons: int
    j: float
    length: float  # circumference
    momentum_exchange: bool = False  # Eq. (A18) in place of a constant exchange

    def compute(self, run: Run) -> tuple[dict, dict]:
        model = partial(
            CavityKondoHamiltonian.from_ring, self.n_electrons // 2, self.n_electrons, self.j,
            L=self.length, include_momentum_exchange=self.momentum_exchange,
        )  # fmt: skip
        bath = model().kondo
        start, sector = kondo_singlet_seed(bath.h_bath, bath.contacts[0])
        field = 2.5e-5 * bath.h_bath.max()
        solve = partial(minimizers.minimize, tol=1e-10)

        def follow(state, eta, saddle_checks):
            H, H_field = (model(eta, hz=hz, sigma_x_imp=sector) for hz in (0.0, field))
            ground = solve(H, state, saddle_checks=saddle_checks)
            polarized = solve(H_field, ground.value)
            return ground.value, {
                "T_K": field / (4 * H.kondo.impurity_sz(polarized.value)),  # 1 / (4 chi) from the linear response
                "momentum": jnp.tile(H.k_vec, 2) @ jnp.sum(ground.value.orbitals**2, axis=1),
                "momentum_squared": H.total_momentum_squared(ground.value),
                "correlations": H.momentum_spin_correlations(ground.value),
                "energy": ground.objective,
                "steps": ground.steps + polarized.steps,
                "residual": jnp.maximum(ground.residual, polarized.residual),
                "converged": ground.converged & polarized.converged,
            }

        eta = jnp.asarray(ETA)
        strongest, symmetric = jax.lax.scan(partial(follow, saddle_checks=0), start, eta)
        # The symmetric state at the strongest coupling is a saddle point. The search leaves it along a total momentum.
        _, lowest = jax.lax.scan(partial(follow, saddle_checks=1), strongest, eta, reverse=True)
        found = {name: np.concatenate([values, lowest[name]]) for name, values in symmetric.items()}
        correlations, distances = found.pop("correlations"), np.linspace(0, 0.5, 4001)
        # Within xi_K, the electrons screen 97% of the spin: the integral is -(3 / 4) (1 - 0.03).
        found["xi_K"] = [
            first_downward_zero(distances, 1 + cumulative_kondo_screening(chi, distances) / 0.75, level=0.03)
            for chi in correlations
        ]
        found["spin_sum"] = np.trace(correlations, axis1=1, axis2=2)
        return {}, {"eta": np.tile(ETA, 2), "symmetric": np.repeat([True, False], len(ETA))} | found


RUNS = [
    *(Ring(n_electrons=70, j=j, length=71.0) for j in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)),
    *(Ring(n_electrons=70, j=j, length=90.0, momentum_exchange=True) for j in (0.6, 0.7, 0.8)),
    *(Ring(n_electrons=122, j=j, length=123.0) for j in (0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)),
]


def ground_states(runs: list[Run]) -> pd.DataFrame:
    """One row for each run and coupling, and a second one where a state with a total momentum has a lower energy."""
    settings = "n_electrons", "j", "length", "momentum_exchange", "eta", "symmetric"
    results = "T_K", "xi_K", "momentum", "momentum_squared", "spin_sum", "energy", "steps", "residual", "converged"
    order = {"by": ["eta", "symmetric"], "ascending": [True, False]}
    table = pd.concat([pd.DataFrame(run.results()).sort_values(**order) for run in runs])[[*settings, *results]]
    return table[table["symmetric"] | (table["energy"].diff() < -1e-9)]


def times(runs: list[Run]) -> pd.DataFrame:
    settings = ["n_electrons", "j", "length", "momentum_exchange"]
    return pd.DataFrame(records(runs))[[*settings, "seconds"]].round({"seconds": 1})


# ---------------------------------------------------------------------------
# Curves in the settings of the published figures, which `README.md` explains
# ---------------------------------------------------------------------------


class Setting(NamedTuple):
    n_electrons: int
    momentum_exchange: bool = False
    reference: float = 0.0  # coupling at which T_K0 and xi_K0 are taken
    photon_factor: bool = False  # the factor omega_c / Omega of Eq. (24)
    symmetric: bool = True  # False for the states of lowest energy


SETTINGS = {  # The first one of each panel is that of our figures.
    "2a": [
        Setting(70, True, 0.1),
        Setting(70, True),
        Setting(70, False, 0.1),
        Setting(70),
        Setting(70, True, 0.1, symmetric=False),
    ],
    "2b": [Setting(122), Setting(70), Setting(122, symmetric=False)],
    "2c": [Setting(70), Setting(122)],
    "2d": [Setting(122), Setting(70)],
    "3a": [Setting(70), Setting(122), Setting(70, photon_factor=True), Setting(122, photon_factor=True)],
    "3b": [Setting(122), Setting(70), Setting(122, symmetric=False)],
}
OVER_COUPLING = {"2c": 122, "2d": 122, "3a": 70}  # panels over g / T_K0, with the N_e of g = eta / sqrt(N_e)


def published() -> pd.DataFrame:
    return pd.read_csv(DATA / "published.csv", dtype={"panel": str, "curve": str})


def states(n_electrons: int, j: float, momentum_exchange: bool = False, symmetric: bool = True) -> pd.DataFrame:
    """The symmetric states of one run, or those of lowest energy, with the couplings as index."""
    table = pd.read_csv(DATA / "ground_states.csv")
    run = (table["n_electrons"] == n_electrons) & (table["j"] == j) & (table["momentum_exchange"] == momentum_exchange)
    if symmetric:
        return table[run & table["symmetric"]].set_index("eta")
    return table[run].drop_duplicates("eta", keep="last").set_index("eta")  # the lowest state is the last one


def axis_temperature(j: float) -> float:
    """T_K0 on the published axes: four times that of 70 electrons."""
    return 4 * states(70, j)["T_K"][0.0]


def photon_number(state: pd.DataFrame) -> pd.Series:
    r"""The product $\xi_g^2 \langle \hat{P}_e^2 \rangle$, which is Eq. (24) without the factor $\omega_c / \Omega$."""
    xi_g = np.asarray(ad_frame_params(state.index.to_numpy()).xi_g)
    return xi_g**2 / state["n_electrons"] * state["momentum_squared"]


def ordinate(panel: str, state: pd.DataFrame, setting: Setting, T_K0: float) -> pd.Series:
    match panel:
        case "2a" | "2c":
            return state["T_K"] / state["T_K"][setting.reference]
        case "2b" | "2d":
            return state["xi_K"] / state["xi_K"][setting.reference]
        case "3a":
            eta = state.index
            return photon_number(state) / T_K0 / (np.sqrt(1 + 2 * eta**2) if setting.photon_factor else 1)
        case "3b":
            root = np.sqrt(1 - 4 * photon_number(state))  # Eqs. (26) and (27)
            return pd.Series(entropy([(1 + root) / 2, (1 - root) / 2]), state.index)


def our_curves(panel: str, setting: Setting) -> pd.DataFrame:
    """Values of a panel at the couplings of the published markers."""
    tables = []
    for curve in PANELS[panel].curves:
        j = float(curve)
        state = states(setting.n_electrons, j, setting.momentum_exchange, setting.symmetric)
        T_K0 = axis_temperature(j)
        y = ordinate(panel, state, setting, T_K0)
        eta = PANELS[panel].eta if panel in ("2a", "3a") else np.r_[0, PANELS[panel].eta]  # the curves reach the axis
        y = y[y.index.isin(eta)].reset_index(name="y")
        x = y["eta"] / (np.sqrt(OVER_COUPLING[panel]) * T_K0 if panel in OVER_COUPLING else 1)
        tables.append(y.assign(panel=panel, curve=curve, x=x))
    return pd.concat(tables)[["panel", "curve", "eta", "x", "y"]]


def scaling(n_electrons: int) -> pd.DataFrame:
    """Poor person's scaling of Fig. 4 with T_K0 = D exp(-1 / j), where D is four times the largest band energy."""
    D = 4 * (2 * np.pi * (n_electrons // 2) / (n_electrons + 1)) ** 2 / 2
    eta, tables = np.linspace(0, 1.5, 76), []
    for curve in PANELS["2c"].curves:
        j = float(curve)
        x = eta / (np.sqrt(n_electrons) * D * np.exp(-1 / j))
        y = np.asarray(poor_mans_kondo_temperature(eta, j, n_electrons))
        tables.append(pd.DataFrame({"panel": "4", "curve": curve, "eta": eta, "x": x, "y": y}))
    return pd.concat(tables)


def figures() -> pd.DataFrame:
    """Our curves. Fig. 4 repeats those of Fig. 2(c), so that its rows are the ones of poor person's scaling."""
    return pd.concat([*(our_curves(panel, settings[0]) for panel, settings in SETTINGS.items()), scaling(122)])


def agreement() -> pd.DataFrame:
    """Vertical distances of the published points from our curves in pixels of the published bitmaps."""
    points, rows = published(), []

    def compare(panel: str, axes, difference: pd.Series, **settings) -> None:
        pixels = difference * abs(np.ptp(axes.y) / np.ptp(axes.y_values))
        rms, largest = np.sqrt(np.mean(pixels**2)), pixels.abs().max()
        rows.append({"panel": panel, **settings, "points": len(pixels), "rms": rms, "largest": largest})

    for panel, settings in SETTINGS.items():
        for setting in settings:
            both = points.merge(our_curves(panel, setting), on=["panel", "curve", "eta"], suffixes=("", "_ours"))
            compare(panel, PANELS[panel].axes, both["y"] - both["y_ours"], **setting._asdict())
    for n_electrons in (122, 70):
        ours = dict(iter(scaling(n_electrons).groupby("curve")))
        lines = points[points["panel"] == "4"].groupby("curve")
        differences = [line["y"] - np.interp(line["x"], ours[c]["x"], ours[c]["y"]) for c, line in lines]
        compare("4", PANELS["2c"].axes, pd.concat(differences), n_electrons=n_electrons)
    return pd.DataFrame(rows).round(2)


def temperatures() -> pd.DataFrame:
    """T_K0 on the horizontal axes, from the distances between the markers, and four times ours for 70 electrons."""
    rows = []
    for (panel, curve), markers in published().query("panel in @OVER_COUPLING").groupby(["panel", "curve"]):
        last = markers.iloc[-1]
        T_K0 = last["eta"] / (np.sqrt(OVER_COUPLING[panel]) * last["x"])
        rows.append((panel, curve, T_K0, axis_temperature(float(curve))))
    return pd.DataFrame(rows, columns=["panel", "curve", "published", "ours"]).round(3)


def ring_length() -> pd.DataFrame:
    """Circumference of the ring with which Eq. (A18) agrees best with each curve of Fig. 2(a).

    Linear regression, since the momentum dependence of the exchange changes T_K in proportion to 1 / L^2.
    """
    table = published()
    for name, exchange in (("constant", False), ("corrected", True)):
        ours = our_curves("2a", Setting(70, exchange, 0.1))[["panel", "curve", "eta", "y"]]
        table = table.merge(ours.rename(columns={"y": name}), on=["panel", "curve", "eta"])
    rows = []
    for curve, points in table.groupby("curve"):
        change, wanted = points["corrected"] - points["constant"], points["y"] - points["constant"]
        rows.append((curve, len(points), 90 / np.sqrt(change @ wanted / (change @ change))))
    return pd.DataFrame(rows, columns=["curve", "points", "length"]).round(1)


FILES = {
    "ground_states.csv": (RUNS, ground_states),
    "runs.csv": (RUNS, times),
    "figures.csv": (None, figures),
    "agreement.csv": (None, agreement),
    "temperatures.csv": (None, temperatures),
    "ring_length.csv": (None, ring_length),
}


def plot() -> None:
    draw(pd.read_csv(DATA / "figures.csv", dtype={"panel": str, "curve": str}), HERE)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
