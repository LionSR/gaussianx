r"""Figs. 1 to 3 of `arXiv:1912.11907`: Holstein and Hubbard models at finite temperature.

    python benchmarks/holstein/reproduce_1912_11907.py --workers 3      # compute the flows, lines and domains
    python benchmarks/holstein/reproduce_1912_11907.py --stage collect  # compute Fig. 2, write the tables and draw

`README.md` explains the settings. Energies are in units of the hopping, and fillings are per site and spin.
"""

from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.interpolate import griddata

from digitize_1912_11907 import SITES
from figures_1912 import draw
from gaussianx import driver, dynamics, solvers
from gaussianx.experiment import Config, Run, SweepOptions, make_files, records, run_cli, stacked
from gaussianx.gaussian import fermions
from gaussianx.geometry import eigh
from gaussianx.lattice import Lattice
from gaussianx.models import holstein
from gaussianx.models.holstein import branch, flow, sublattice
from gaussianx.models.holstein import two_sublattice as two
from gaussianx.observable import mean_field

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# ---------------------------------------------------------------------------
# Holstein model, Figs. 1 and 3
# ---------------------------------------------------------------------------

TIME = 200  # length of the flows in Fig. 3
FIELD = 0.085  # of the pairing and of the staggered potential in their first state
QUANTITIES = ("Delta_0", "Delta_pi", "rho_s", "free_energy", "mu")


def lattice(g: float, size: int = 50) -> holstein.Model:
    return holstein.nearest_neighbor((size, size), omega_b=10.0, g=g)


@jax.jit
def relax(model, T, filling, pairing, staggered):
    """Mean fields and chemical potential after a flow of length 220, and the observables at 0, 10, ..., 220."""
    start = flow.initial_state(model, T, filling, pairing=pairing, staggered=staggered)
    end, path = driver.FreeEnergy(model, start, dt=0.1, T=T).trajectory(
        2200, lambda state, H, _: flow.observables(state, H, T), stride=100
    )
    return flow.mean_fields(end, model, T), {name: path[name] for name in QUANTITIES}


class Flow(Config):
    """Free-energy flow of a lattice with two sublattices, and the stationary state next to its end."""

    g: float
    T: float
    filling: float
    pairing: float = FIELD
    staggered: float = -FIELD

    def compute(self, run: Run) -> tuple[dict, dict]:
        model = lattice(self.g)
        end, path = relax(model, self.T, self.filling, self.pairing, self.staggered)
        _, stationary = branch.root(end, model, self.T, self.filling)
        return {f"stationary_{name}": stationary[name] for name in QUANTITIES}, {"time": np.arange(0, 221, 10), **path}


def equal_potentials(x, model, T):
    """States with 0.59 and 0.60 electrons per spin that have the same chemical potential at the coupling g."""
    less, more, mu, g = x
    model = model._replace(g=g)
    step_less, error_less = two.at_filling((less, mu), model, T, 0.59)
    step_more, error_more = two.at_filling((more, mu), model, T, 0.6)
    return step_less, step_more, error_less, error_more


def onset(x, model, g):
    """State with the filling 0.60 and a gap of 0.005 at the temperature T, which is 3e-5 below the transition."""
    state, mu, T = x
    model = model._replace(g=g)
    step, error = two.at_filling((state, mu), model, T, 0.6)
    return step, error, model.hopping.size**0.5 * (0.005 - two.observables(state, model, T, mu)["Delta_0"])


def follow(equations, x, model, values: np.ndarray) -> Iterator[float]:
    """The last unknown of the equations along a line."""
    for value in values.tolist():
        x, _ = solvers.root(equations, x, model, value, atol=1e-10, max_steps=60)
        yield float(x[-1])


class Line(Config):
    """A line of Fig. 1(a) from the stationary equations and one more condition."""

    kind: Literal["phase separation", "pairing"]

    def compute(self, run: Run) -> tuple[dict, dict]:
        def state(model, T, filling):
            end, _ = relax(model, T, filling, FIELD, -FIELD)
            return branch.root(end, model, T, filling)[0]

        if self.kind == "pairing":
            model, g = lattice(3.0), np.arange(30, 61) / 10
            start = *state(model, 0.1, 0.6), jnp.asarray(0.1)
            return {}, {"g": g, "T": list(follow(onset, start, model, g))}
        model, T = lattice(4.33), np.arange(99) / 100
        (less, _), (more, mu) = state(model, 0.2, 0.59), state(model, 0.2, 0.6)
        start = less, more, mu, jnp.asarray(model.g)
        cold, warm = (list(follow(equal_potentials, start, model, part)) for part in (T[20::-1], T[21:]))
        return {}, {"g": cold[::-1] + warm, "T": T}


class Domains(Config):
    """Stationary state of 20 x 20 sites that an iteration reaches from the published maps of Fig. 1(b)."""

    filling: float

    def compute(self, run: Run) -> tuple[dict, dict]:
        table = published_maps().query("filling == @self.filling")
        sites = table[["x", "y"]].to_numpy()
        # The color bars give the values of the lowest and of the highest color. The contour lines leave most densities
        # inside the superconductor open: we take one value for all of them.
        density = 0.07996 + 0.84012 * table["density"].to_numpy()
        known = np.isfinite(density)
        density = np.where(known, density, (len(table) * self.filling - np.nansum(density)) / np.sum(~known))
        known = np.isfinite(table["pair"])
        pair = 0.42181 * griddata(sites[known], table["pair"][known], sites, method="nearest")
        # At a stationary point the local fields are -5 n and -5 F, since 2 g**2 / omega_b = 5.
        parity = 1 - 2 * (np.sum(sites, axis=1) % 2)
        model, T, mu = lattice(5.0, SITES), 0.2, -4.7
        start = sublattice.initial_state(model, mu, pairing=5 * pair, staggered=parity * (5 * density - 2.5))
        found = sublattice.solve_at_filling(model, T, self.filling, start=(start, mu)).checked()
        state, mu = found.value
        end = sublattice.observables(state, model, T, mu)
        metrics = {"mu": mu, "free_energy": end["free_energy"], "steps": found.steps, "residual": found.residual}
        maps = {"density": end["density"], "pair": jnp.abs(end["anomalous"])}
        return metrics, {"x": sites[:, 0], "y": sites[:, 1], **maps}


COUPLINGS = 4.3, 4.7, 5.0  # of Fig. 3(a, b)
COLD = 0.02  # temperature of Fig. 3(c, d) and of the inset of Fig. 1(a), for which the paper states 0.2
# The first and last published gaps belong to these fillings, and not to 0 and 1. The chemical potential jumps at half
# filling, where the published one is that of slightly more electrons.
FILLINGS = [0.00055, *(np.arange(1, 50) / 100).tolist(), 0.5 + 1e-9, *(np.arange(51, 100) / 100).tolist(), 0.99945]
FLOWS = [
    *(Flow(g=g, T=n / 100, filling=filling) for g in COUPLINGS for filling in (0.59, 0.6) for n in range(1, 111)),
    *(Flow(g=5.0, T=T, filling=filling) for T in (COLD, 0.2) for filling in FILLINGS),
]
# Points of Fig. 3(a) at which the gaps depend most on the length and on the first state of the flow
SENSITIVE = [
    *((4.3, T) for T in (0.2, 0.53, 0.62, 0.65)), *((4.7, T) for T in (0.02, 0.2, 0.41, 0.86)), (5.0, 0.35),
]  # fmt: skip
FIELDS = [(0.085, 0.085), (0.075, 0.085), (0.095, 0.085), (0.085, 0.075), (0.085, 0.095)]
STARTS = [
    [Flow(g=g, T=T, filling=0.6, pairing=pairing, staggered=-staggered) for g, T in SENSITIVE]
    for pairing, staggered in FIELDS
]
LINES = [Line(kind="phase separation"), Line(kind="pairing")]
DOMAINS = [Domains(filling=0.56), Domains(filling=0.6)]


def published() -> pd.DataFrame:
    return pd.read_csv(DATA / "published.csv")


def published_maps() -> pd.DataFrame:
    return pd.read_csv(DATA / "published_maps.csv")


def flows(runs: list[Run]) -> pd.DataFrame:
    """Observables at the end of the flows of Fig. 3, and with the time inf those of the stationary states."""
    data = stacked(runs)
    settings = pd.DataFrame({name: data[name] for name in ("g", "T", "filling")})
    stopped = {name: data[name][:, TIME // 10] for name in QUANTITIES}
    stationary = {name: data[f"stationary_{name}"] for name in QUANTITIES}
    table = pd.concat([settings.assign(time=TIME, **stopped), settings.assign(time=np.inf, **stationary)])
    return table.drop_duplicates(["g", "T", "filling", "time"])


def starts(runs: list[list[Run]]) -> pd.DataFrame:
    """Distances of the published gaps in Fig. 3(a) from flows with other lengths and first states."""
    points, rows = published(), []
    wanted = {
        (g, gap): points[points["curve"] == f"{gap} {g:g}"].set_index("x")["y"]
        for g in COUPLINGS
        for gap in ("Delta_0", "Delta_pi")
    }
    for fields, group in zip(FIELDS, runs, strict=True):
        ends = [run.results() for run in group]
        for time in (TIME - 10, TIME, TIME + 10):
            differences = [
                end[gap][time // 10] - wanted[end["g"], gap][end["T"]]
                for end in ends
                for gap in ("Delta_0", "Delta_pi")
                if end["T"] in wanted[end["g"], gap].index
            ]
            rows.append((*fields, time, *spread(differences)))
    return pd.DataFrame(rows, columns=["pairing", "staggered", "time", "points", "rms", "largest"])


def spread(differences) -> tuple[int, float, float]:
    """Number, root mean square and largest magnitude."""
    values = np.asarray(differences)
    return len(values), np.sqrt(np.mean(values**2)), np.max(np.abs(values))


def lines(runs: list[Run]) -> pd.DataFrame:
    return pd.concat(pd.DataFrame({name: data[name] for name in ("kind", "g", "T")}) for data in map(Run.results, runs))


def maps(runs: list[Run]) -> pd.DataFrame:
    columns = "filling", "x", "y", "density", "pair"
    return pd.concat(pd.DataFrame({name: data[name] for name in columns}) for data in map(Run.results, runs))


def domains(runs: list[Run]) -> pd.DataFrame:
    return pd.DataFrame(records(runs)).drop(columns="run")


# ---------------------------------------------------------------------------
# Hubbard model with the attraction U = -2 at half filling, Fig. 2
# ---------------------------------------------------------------------------

U = -2.0
TAU_X, TAU_Z = np.array([[0.0, 1.0], [1.0, 0.0]]), np.diag([1.0, -1.0])


def band(size: int) -> np.ndarray:
    return np.ravel(Lattice.rectangular((size, size)).dispersion())


def energies(size: int) -> tuple[jax.Array, jax.Array]:
    """Different energies of the band and their weights. States of equal energy have the same flow."""
    xi, counts = np.unique(band(size).round(12), return_counts=True)
    return jnp.asarray(xi), jnp.asarray(counts / counts.sum())


def correlations(Omega, weights):
    r"""Levels and vectors of the generators $\Omega_k$, the matrices $\tanh(\Omega_k / 2)$, and the pair amplitude."""
    levels, vectors = eigh(Omega)
    G = (vectors * jnp.tanh(levels / 2)[..., None, :]) @ vectors.mT
    return levels, vectors, G, weights @ G[:, 0, 1] / 2


def velocity(Omega, xi, weights, T, field):
    """Free-energy flow of the generators in an external pairing field."""
    levels, vectors, _, pair = correlations(Omega, weights)
    mean_fields = xi[:, None, None] * TAU_Z + (field - U * pair) * TAU_X
    return fermions.generator_rhs(levels, vectors, mean_fields - T * Omega)


def gap_and_energy(Omega, xi, weights, T):
    """Gap, and free energy per site without the constant U / 4."""
    levels, _, G, pair = correlations(Omega, weights)
    energy = U * pair**2 - weights @ (xi * G[:, 0, 0])
    return jnp.abs(U * pair), energy - 2 * T * weights @ fermions.mode_entropy(levels[:, 1])


@jax.jit
def end_of_flow(T, xi, weights):
    """Free-energy flow of the length 200 from a state without kinetic energy that has the pairing field 0.425."""
    step = lambda Omega, _: dynamics.rk4_step(velocity, Omega, 0.2, xi, weights, T, 0.0)
    start = jnp.broadcast_to(0.425 * TAU_X, (len(xi), 2, 2))
    Omega, _ = dynamics.record_steps(step, start, jnp.zeros((1, 1000)), lambda _: 0.0)
    return gap_and_energy(Omega, xi, weights, T)


@jax.jit
def cooling(T, xi, weights, field, grid, counts):
    """Imaginary-time evolution in a pairing field from infinite temperature to the temperatures T."""
    step = lambda Omega, x: dynamics.rk4_step(velocity, Omega, x[1], xi, weights, 0.0, field)
    start = jnp.zeros((len(xi), 2, 2))
    _, states = dynamics.record_steps(step, start, grid, lambda Omega: Omega, counts=counts)
    return jax.vmap(gap_and_energy, (0, None, None, 0))(states[1:], xi, weights, T)


@jax.jit
def mean_field_theory(T, xi):
    beta = 1 / T
    gap = mean_field.thermal_gap(xi, -U / 2, beta)
    E = jnp.hypot(xi, gap)
    return gap, -(gap**2) / U - jnp.mean(E + 2 * T * jnp.log1p(jnp.exp(-beta * E)))


WARM, COOL = np.arange(61) / 200, np.arange(500, 9, -1) / 10000  # temperatures of the panels and of their insets
SIZES = {"flow": 50, "mean field": 100}  # On 100 x 100 sites, gap and energy are those of the thermodynamic limit.


def both_panels(name: str, T: np.ndarray, gap_and_energy, place: str = "") -> pd.DataFrame:
    return pd.concat(curve(f"2{letter}{place}", name, T, y) for letter, y in zip("ab", gap_and_energy, strict=True))


def hubbard() -> pd.DataFrame:
    """Curves of Fig. 2."""
    curves = []
    for name, size in SIZES.items():
        xi, weights = energies(size)
        curves.append(both_panels(name, WARM, jax.lax.map(partial(end_of_flow, xi=xi, weights=weights), WARM)))
    grid, counts = dynamics.substeps(np.r_[0, 0.5 / COOL], 0.05)
    for n in (8, 12):
        curves.append(both_panels(f"1e-{n}", COOL, cooling(COOL, *energies(50), 10.0**-n, grid, counts), " inset"))
    return pd.concat(curves)


def gap_equation() -> pd.DataFrame:
    """Stationary states in the main panels of Fig. 2."""
    return pd.concat(
        both_panels(name, WARM, jax.lax.map(partial(mean_field_theory, xi=band(size)), WARM))
        for name, size in SIZES.items()
    )


# ---------------------------------------------------------------------------
# Curves of the figures
# ---------------------------------------------------------------------------


def curve(panel: str, name: str, x, y) -> pd.DataFrame:
    return pd.DataFrame({"panel": panel, "curve": name, "x": np.asarray(x), "y": np.asarray(y)})


def over_temperature(time: float) -> pd.DataFrame:
    """Curves of Fig. 3(a, b)."""
    table = pd.read_csv(DATA / "flows.csv").query("time == @time")
    curves = []
    for g in COUPLINGS:
        less, more = (table[(table["g"] == g) & (table["filling"] == nu)] for nu in (0.59, 0.6))
        curves += [curve("3a", f"{gap} {g:g}", more["T"], more[gap]) for gap in ("Delta_0", "Delta_pi")]
        curves.append(curve("3b", f"{g:g}", more["T"], more["mu"].to_numpy() - less["mu"].to_numpy()))
    return pd.concat(curves)


def over_filling(T: float, time: float) -> pd.DataFrame:
    """Curves of Fig. 3(c, d) and of the inset of Fig. 1(a)."""
    table = pd.read_csv(DATA / "flows.csv").query("g == 5 and T == @T and time == @time").sort_values("filling")
    filling, mu = table["filling"].round(2), table["mu"]  # The published curves have the nominal fillings.
    # Between the extrema of the chemical potential, the states separate into two phases.
    left, right = mu[filling < 0.5].idxmax(), mu[filling > 0.5].idxmin()
    mixed = filling.between(filling[left], filling[right])
    return pd.concat([
        curve("1a inset", "stable", mu.where(~mixed | mu.index.isin([left, right])), filling),
        curve("1a inset", "unstable, nu < 1/2", mu[mixed & (filling < 0.5)], filling[mixed & (filling < 0.5)]),
        curve("1a inset", "unstable, nu >= 1/2", mu[mixed & (filling >= 0.5)], filling[mixed & (filling >= 0.5)]),
        curve("1a inset", "half filling", mu[[left, right]], [0.5, 0.5]),
        curve("3c", "Delta_0", filling, table["Delta_0"]),
        curve("3c", "Delta_pi", filling, table["Delta_pi"]),
        curve("3d f_s", "f_s", filling, table["free_energy"] + 10 * filling),  # 4 g**2 / omega_b = 10
        curve("3d mu", "mu", filling, mu),
    ])  # fmt: skip


def figures() -> pd.DataFrame:
    table = pd.read_csv(DATA / "boundaries.csv")
    boundaries = [curve("1a", kind, line["g"], line["T"]) for kind, line in table.groupby("kind")]
    return pd.concat([*boundaries, over_filling(COLD, TIME), hubbard(), over_temperature(TIME)])


def agreement() -> pd.DataFrame:
    """Distances of the published points from our curves in the units of the figures."""
    drawn = pd.read_csv(DATA / "figures.csv")
    compared = {
        "figures": drawn,
        "T = 0.2": over_filling(0.2, TIME),
        "stationary states": pd.concat([gap_equation(), over_temperature(np.inf), over_filling(COLD, np.inf)]),
    }
    rows = []
    for (panel, name), points in published().groupby(["panel", "curve"], sort=False):
        if name == "half filling":  # joins the ends of the stable curves
            continue
        # The line of phase separation has two temperatures for some couplings.
        x, y = ("y", "x") if panel == "1a inset" or name == "phase separation" else ("x", "y")
        for setting, curves in compared.items():
            ours = curves[(curves["panel"] == panel) & (curves["curve"] == name)].dropna().sort_values(x)
            if len(ours):
                differences = np.interp(points[x], ours[x], ours[y]) - points[y]
                rows.append((panel, name, setting, *spread(differences)))
    ours = pd.read_csv(DATA / "maps.csv").groupby("filling")
    for filling, points in published_maps().groupby("filling"):
        for quantity in ("density", "pair"):
            values = ours.get_group(filling)[quantity].to_numpy()
            values = (values - values.min()) / np.ptp(values)  # as in the table of the published values
            differences = (values - points[quantity].to_numpy())[points[quantity].notna()]
            rows.append(("1b", f"{quantity} {filling:g}", "figures", *spread(differences)))
    return pd.DataFrame(rows, columns=["panel", "curve", "ours", "points", "rms", "largest"])


FILES = {
    "flows.csv": (FLOWS, flows),
    "starts.csv": (STARTS, starts),
    "boundaries.csv": (LINES, lines),
    "maps.csv": (DOMAINS, maps),
    "domains.csv": (DOMAINS, domains),
    "figures.csv": (None, figures),
    "agreement.csv": (None, agreement),
}


def plot() -> None:
    draw(pd.read_csv(DATA / "figures.csv"), pd.read_csv(DATA / "maps.csv"), HERE)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
