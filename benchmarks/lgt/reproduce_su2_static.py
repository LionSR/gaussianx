r"""Table I and Figs. 4 and 5 of `arXiv:1805.05190`: two static color charges in the vacuum of an SU(2) gauge theory.

    python benchmarks/lgt/reproduce_su2_static.py --workers 6      # compute the states with static charges
    python benchmarks/lgt/reproduce_su2_static.py --stage collect  # compute Table I, write the tables and draw

`README.md` explains the settings. Sites are counted from one, as in the paper. Energies are in units of the hopping.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from figures_1805 import draw_fig4, draw_fig5
from gaussianx import minimizers
from gaussianx.experiment import Config, Run, SweepOptions, make_files, run_cli
from gaussianx.models import lgt
from gaussianx.operator import SU2Gauge1D
from gaussianx.results import SolveResult
from gaussianx.transformations.gauge_1d import staggered_chain
from gaussianx.vqs import SlaterKet
from published_1805 import compare_curves, published

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SITES, FIRST = 40, 8  # length of the chain, and site of the first static charge
DISTANCES = np.arange(1, 25)


def gauge_theory(N: int, m: float, g: float, **charges) -> SU2Gauge1D:
    """The Hamiltonian of the published data. README.md explains the constant `penalty` in the interaction."""
    return SU2Gauge1D(N, 1.0, m, g, kernel="neutral_sym", penalty=0.5, **charges)


def vacuum(N: int, m: float, g: float, fermions: int) -> SolveResult:
    """The lowest state without static charges."""
    start = SlaterKet.fermi_sea(jnp.kron(jnp.eye(2), staggered_chain(N, 1.0, m)), fermions)
    return minimizers.minimize(gauge_theory(N, m, g), start, tol=1e-10, max_steps=2000).checked()


# ---------------------------------------------------------------------------
# Vacuum energies, Table I
# ---------------------------------------------------------------------------

TABLE1 = {  # published energies of the Gaussian and of the matrix product state for m and g
    (1, 1): (-64.2559, -64.2760),
    (0.5, 1): (-51.9578, -52.0270),
    (0.75, 1.5): (-54.6641, -54.7920),
    (0.5, 1.5): (-48.2457, -48.4827),
    (0.5, 2): (-43.9929, -44.4673),
    (0.5, 3): (-36.1139, -36.8746),
}


def table1() -> pd.DataFrame:
    rows = []
    for (m, g), energies in TABLE1.items():
        found = vacuum(SITES, m, g, SITES)
        rows.append((m, g, float(found.objective), float(found.residual), *energies))
    return pd.DataFrame(rows, columns=["m", "g", "energy", "residual", "published", "published MPS"])


# ---------------------------------------------------------------------------
# States with static charges, Figs. 4 and 5
# ---------------------------------------------------------------------------


@jax.jit
def lowest(H: SU2Gauge1D, starts: SlaterKet) -> SolveResult:
    return minimizers.minimize_multistart(H, starts, tol=1e-9, max_steps=2000, saddle_checks=3)


@jax.jit
def observables(H: SU2Gauge1D, state: SlaterKet) -> dict:
    """<q1 . q2>, the square of the total color charge, <L_n^2> on all links and <q1^a Q_n^a> for a = x, y, z."""
    static = H.static_correlations(state)
    return {
        "C2": jnp.sum(static.mutual),
        "total_charge_squared": jnp.sum(H.charge_correlations(state)),
        "flux": H.color_flux_sq(state),
        "correlations": static.first,
    }


class Charges(Config):
    """Lowest states with static charges on the sites 8 and 8 + L of 40, for a number of fermions and L = 1 to 24.

    The minimization starts from the state without static charges, from the state in which every static charge forms a
    singlet with one fermion, and from the solution at the previous distance.
    """

    m: float
    g: float
    fermions: int

    def compute(self, run: Run) -> tuple[dict, dict]:
        bare = vacuum(SITES, self.m, self.g, SITES).objective
        string = last = vacuum(SITES, self.m, self.g, self.fermions).value
        s1, s2 = lgt.su2_singlet_sector(self.fermions)
        results = []
        for L in DISTANCES:
            H = gauge_theory(SITES, self.m, self.g, n1=FIRST - 1, n2=FIRST - 1 + int(L), s1=s1, s2=s2)
            screened = lgt.su2_screened_charges(H, self.fermions)
            found = lowest(H, jax.tree.map(lambda *kets: jnp.stack(kets), string, screened, last)).checked()
            last = found.value
            energies = {"V": found.objective - bare, "starts": found.aux - bare}
            results.append({**energies, "residual": found.residual, **observables(H, last)})
        return {}, {name: np.stack([result[name] for result in results]) for name in results[0]}


COLUMNS = ((1, 1), (0.5, 1), (0.75, 1.5))  # m and g in Fig. 4
OTHER = (0.5, 1.5)  # agrees with the correlations in Fig. 4(l)
NUMBERS = (38, 40, 42)  # of fermions
CHARGES = [Charges(m=m, g=g, fermions=number) for m, g in (*COLUMNS, OTHER) for number in NUMBERS]


def minimizations(runs: list[Run]) -> pd.DataFrame:
    """Excess energy V over the vacuum, correlation of the static charges and square of the total color charge.

    The last columns are the values of V from the three starts.
    """
    tables = []
    for run in runs:
        config, data = run.config, run.results()
        results = {name: data[name] for name in ("V", "C2", "total_charge_squared", "residual")}
        starts = dict(zip(("vacuum", "screened", "previous"), data["starts"].T, strict=True))
        settings = {"m": config.m, "g": config.g, "fermions": config.fermions, "L": DISTANCES}
        tables.append(pd.DataFrame({**settings, **results, **starts}))
    return pd.concat(tables)


def curves(runs: list[Run]) -> pd.DataFrame:
    """The curves over the distance L, the link or the site."""
    results = {(run.config.m, run.config.g, run.config.fermions): run.results() for run in runs}
    tables = []

    def add(figure: str, curve: str, x, y) -> None:
        tables.append(pd.DataFrame({"figure": figure, "curve": curve, "x": x, "y": y}))

    def ground_state(m: float, g: float, name: str) -> np.ndarray:
        """A result for the number of fermions with the lowest energy at every distance."""
        sectors = [results[m, g, number] for number in NUMBERS]
        return np.choose(np.argmin([data["V"] for data in sectors], axis=0), [data[name] for data in sectors])

    even, first = DISTANCES % 2 == 0, COLUMNS[0]
    add("4a", "Gaussian", DISTANCES, results[*first, 40]["V"])
    add("4a", "Gaussian, s1 = 1", DISTANCES[even], results[*first, 42]["V"][even])
    add("4b", "Gaussian", DISTANCES, ground_state(*COLUMNS[1], "V"))
    add("4c", "Gaussian", DISTANCES, ground_state(*COLUMNS[2], "V"))
    for panel, column, L in zip("defghi", 2 * COLUMNS, (5, 5, 3, 23, 23, 23), strict=True):
        add("4" + panel, "Gaussian", np.arange(1, SITES), results[*column, 40]["flux"][L - 1])
    for panel, column in zip("jkl", COLUMNS, strict=True):
        add("4" + panel, "Gaussian", DISTANCES, ground_state(*column, "C2"))
    add("4l", "Gaussian, m = 0.5", DISTANCES, ground_state(*OTHER, "C2"))
    for panel, L in (("5a", 5), ("5b", 23)):
        for name, values in zip("xyz", results[*first, 40]["correlations"][L - 1], strict=True):
            add(panel, name, np.arange(1, SITES + 1), values)
    return pd.concat(tables)


# ---------------------------------------------------------------------------


def agreement() -> pd.DataFrame:
    table, name = pd.read_csv(DATA / "fig4_5.csv"), "Gaussian, m = 0.5"
    other = table[table["curve"] == name].assign(curve="Gaussian")
    return pd.concat([compare_curves(table), compare_curves(other).assign(curve=name)])


FILES = {
    "table1.csv": (None, table1),
    "su2_static.csv": (CHARGES, minimizations),
    "fig4_5.csv": (CHARGES, curves),
    "agreement_su2_static.csv": (None, agreement),
}


def plot() -> None:
    table = pd.concat([pd.read_csv(DATA / "fig4_5.csv"), published().query("curve.str.startswith('MPS')")])
    draw_fig4(table, HERE / "fig4_su2_static.pdf")
    draw_fig5(table, HERE / "fig5_su2_correlations.pdf")


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
