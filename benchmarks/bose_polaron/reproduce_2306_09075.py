r"""Figs. 1–13 of Christianen, Cirac and Schmidt, `arXiv:2306.09075`: the transition from a polaron to a cluster.

An impurity attracts the bosons of a condensate, and the bosons repel each other, both with Gaussian potentials of the
ranges $L_g$ and $L_U$. `gaussianx.models.bose_polaron.beyond_bogoliubov` explains this model and its states, and
`landau` the simpler one of Figs. 9–12. Units are those of $m = L_g = 1$ with the mass $m$ of a boson, and `inv_a`
stands for the inverse scattering length of the impurity and a boson. Run from the repository root::

    python benchmarks/bose_polaron/reproduce_2306_09075.py --workers 8        # all runs
    python benchmarks/bose_polaron/reproduce_2306_09075.py --figures spectra
    python benchmarks/bose_polaron/reproduce_2306_09075.py --stage collect    # the data files and the figures

A name after `--figures` is that of a data file in `data_2306/`. `--stage plot` only draws the figures
(`figures_2306.py`). The paper does not state its highest partial wave. We use $\ell \le 4$, for which the scattering
lengths of the instability agree with those of its Fig. 6 to a few percent, and `convergence.csv` shows how they depend
on this choice.
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
import math
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
from figures_2306 import FIGURES
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from gaussianx import plotting
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, replace, run_cli
from gaussianx.models import bose_polaron as bp

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_2306"
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/christianen_bose_polaron"
UNITS = {"units": "L_g = m = hbar = 1"}
LANDAU_UNITS = {"units": "sigma_g = m = hbar = 1"}

LI_CS = 6.0 / 133.0  # mass of the impurity over that of a boson
STATES = ["density", "inv_a", "E", "N_ex", "Z"]  # along a curve of stationary states

# Rounded numbers give the runs the same names on every machine.
SPECTRUM = np.linspace(-0.70, 0.50, 121).round(4).tolist()
DENSITIES = [float(f"{10.0 ** (-6.0 + k / 4.0):.4g}") for k in range(18)]
MASSES = np.geomspace(0.016, 1.8, 14).round(4).tolist()
REPULSIONS = [0.05, *np.linspace(0.15, 1.80, 12).round(4).tolist()]


# --- Runs ---


class Gas(Config, kw_only=True):
    """An impurity in a gas with the density `n0`, by default a Li atom in Cs."""

    a_B: float
    n0: float = 1e-5
    M_over_m: float = LI_CS
    L_U: float = 2.3
    l_max: int = 4
    n_grid: int = 24

    def model(self, k_min: float | None = None) -> bp.BeyondBogoliubovBosePolaron:
        return bp.BeyondBogoliubovBosePolaron.create(
            self.M_over_m, 0.0, self.n0, self.a_B, L_U=self.L_U, l_max=self.l_max, n_grid=self.n_grid, k_min=k_min
        )


class Spectrum(Gas):
    """Stationary Gaussian states up to the last value of `inv_a`, and the two other kinds of states at all of them."""

    inv_a: tuple[float, ...]

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        model = self.model()
        curve = model.stationary_states(self.inv_a[-1]).checked()
        coherent = double = None
        energies = []
        for inv_a in self.inv_a:
            at = model.with_params(inv_a_IB=inv_a)
            found = at.solve_coherent(init=coherent), at.solve_double_excitation(init=double)
            coherent, double = (state.value for state in found)
            energies.append([state.objective for state in found])
        E_CS, E_DE = np.transpose(energies)
        return {"residual": max(curve.residual)}, curve.aux | {"E_CS": E_CS, "E_DE": E_DE}


class Transition(Gas):
    """Stationary Gaussian states up to 1/a = `stop` for several values of one parameter, and the end of the transition.

    The `values` rise. A root search finds the critical one, at which the smallest slope of the curve vanishes, and its
    curves are kept with the others. Without `crossover` the values behind the critical one are left out.
    """

    along: Literal["M_over_m", "a_B", "n0"]
    values: tuple[float, ...]
    stop: float = 0.05
    crossover: bool = False

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        model = replace(self, **{self.along: self.values[0]}).model()
        curves, turning, residuals = {}, {}, []

        def slope(value: float) -> float:
            if value not in curves:
                found = model.with_params(**{self.along: value}).stationary_states(self.stop).checked()
                curves[value] = found.aux
                turning[value] = bp.smallest_slope(found.aux["density"], found.aux["inv_a"])
                residuals.append(max(found.residual))
            return turning[value][0]

        last = beyond = None
        for value in self.values:
            if slope(value) < 0.0:
                last = value
            elif beyond is None:
                beyond = value
                if not self.crossover:
                    break
        metrics = {}
        if last is not None and beyond is not None:
            critical = brentq(slope, last, beyond, xtol=0.01 * last)
            metrics = {"critical": critical, "critical_inv_a": turning[critical][1]}
        values = sorted(curves)
        arrays = {name: np.concatenate([curves[value][name] for value in values]) for name in STATES}
        arrays["value"] = np.repeat(values, [len(curves[value]["E"]) for value in values])
        return metrics | {"residual": max(residuals)}, arrays


class HeavyImpurity(Config):
    """All variational states for an immobile impurity at the density 1e-5, with a_B = L_U = 1 (Figs. 2 and 13)."""

    n_grid: int = 40

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        n0 = 1e-5
        k_n = (6.0 * math.pi**2 * n0) ** (1.0 / 3.0)
        # The small momenta resolve the profile at distances up to 60 / k_n.
        model = bp.BeyondBogoliubovBosePolaron.create(
            math.inf, 0.0, n0, 1.0, L_U=1.0, l_max=4, n_grid=self.n_grid, k_min=0.01
        )
        r, couplings = np.geomspace(1e-2, 60.0, 220) / k_n, np.linspace(-5.0, 5.0, 21)
        energies, profiles = [], []
        for coupling in couplings:
            at = model.with_params(inv_a_IB=coupling * k_n)
            found = [
                at.solve_gaussian(),
                *(at.solve_coherent(mode=mode) for mode in ("CS1", "CS2", "CS3")),
                at.solve_gaussian(mode="GSU"),
                at.solve_double_excitation(),
            ]
            energies.append([state.objective / (0.5 * k_n**2) for state in found])
            if coupling in (-2.0, 0.0, 2.0):
                profiles.append([at.radial_density(r, state.aux["mean"], state.aux["G"]) for state in found])
        rho, dN_dR = np.moveaxis(np.asarray(profiles), 2, 0)
        return {}, {"inv_akn": couplings, "Rkn": r * k_n, "E": energies, "rho": rho / n0, "dN_dR": dN_dR / k_n}


class Vacuum(Gas, kw_only=True):
    """Bound states without a condensate, from the strongest attraction in `inv_a` to the weakest.

    The paper calls the Gaussian state without a displacement (`E_squeezed`) cluster 1, and the one with a displacement
    (`E_displaced`) cluster 2. Their numbers of bosons are not well defined: at the lowest energy another boson far from
    the impurity costs nothing.
    """

    inv_a: tuple[float, ...]
    n0: float = 0.0

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        clusters, molecules = self.model(), self.model(k_min=0.01)
        r = np.geomspace(1e-2, 50.0, 240)
        rows, profiles = [], []
        pair = with_mean = without_mean = None
        for inv_a in self.inv_a:
            at = molecules.with_params(inv_a_IB=inv_a)
            dimer = at.solve_double_excitation(sector="single")
            trimer = at.solve_double_excitation(sector="pair", init=pair)
            at = clusters.with_params(inv_a_IB=inv_a)
            displaced = at.solve_gaussian(init=with_mean)
            phi, eta = displaced.value
            squeezed = at.solve_gaussian(init=without_mean or (0.0 * phi, eta))
            pair, with_mean, without_mean = trimer.value, displaced.value, squeezed.value
            profiles.append(at.radial_density(r, displaced.aux["mean"], displaced.aux["G"])[1])
            rows.append({
                "inv_a": inv_a,
                "E_dimer": dimer.objective,
                "E_trimer": trimer.objective,
                "E_squeezed": squeezed.objective,
                "E_displaced": displaced.objective,
            })
        arrays = {name: np.array([row[name] for row in rows]) for name in rows[0]}
        return {}, arrays | {"r": r, "dN_dR": np.stack(profiles)}


# --- Files ---


def branches_of(states: Mapping[str, np.ndarray]) -> list[bp.Branch]:
    """The polaron and, if it does not turn into the cluster smoothly, the cluster, from the arrays of a `Spectrum`."""
    return bp.stable_branches(**{name: states[name] for name in STATES})


def curves(run: Run) -> Iterator[tuple[float, dict[str, np.ndarray]]]:
    """The values of the parameter of a `Transition`, and the curve of stationary states at each of them."""
    for value, states in pd.DataFrame(run.load_arrays()).groupby("value"):
        yield value, {name: states[name].to_numpy() for name in STATES}


def transition_line(run: Run) -> pd.DataFrame:
    """Largest 1/a of a polaron and the 1/a at which polaron and cluster have the same energy.

    The last row is the critical end point, where both agree. Values without a transition are left out.
    """
    rows, critical = [], run.metrics.get("critical", math.inf)
    for value, states in curves(run):
        branches = bp.stable_branches(**states)
        if len(branches) > 1 and value < critical:
            polaron, cluster = branches[0], branches[-1]
            rows.append((value, float(polaron.end["inv_a"]), bp.first_order_point(polaron, cluster)))
    if critical < math.inf:
        rows.append((critical, *2 * [run.metrics["critical_inv_a"]]))
    return pd.DataFrame(rows, columns=["value", "inv_a_c", "inv_a_first"])


def energy_map(states: Iterable[tuple[float, dict]], lower: float, upper: float, n: int = 60) -> xr.Dataset:
    """Energies of the polaron from 1/a = `lower` to its instability, and of the cluster from there to `upper`.

    Behind the critical end point the 1/a of the smallest slope takes the place of the instability.
    """
    columns, middle = [], lower
    for value, curve in states:
        branches = bp.stable_branches(**curve)
        if len(branches) > 1:
            middle = float(branches[0].end["inv_a"])
        elif math.isfinite(turning := bp.smallest_slope(curve["density"], curve["inv_a"])[1]):
            middle = turning
        last = min(upper, float(branches[-1].end["inv_a"]))
        inv_a = np.linspace([lower, middle], [middle, last], n, axis=1)
        E = np.stack([branch(x)["E"] for branch, x in zip((branches[0], branches[-1]), inv_a)])
        columns.append((value, inv_a, E))
    values, inv_a, E = map(np.stack, zip(*columns))
    dims = ("value", "state", "point")
    return xr.Dataset({"inv_a": (dims, inv_a), "E": (dims, E)}, {"value": values, "state": ["polaron", "cluster"]})


def spectra(runs: Sequence[Run]) -> pd.DataFrame:
    """Figs. 1(a), 3, 5: energies of all states.

    Where polaron and cluster are two branches, further rows without `E_CS` and `E_DE` resolve their ends.
    """
    tables = []
    for run in runs:
        states, config = run.load_arrays(), run.config
        table = pd.DataFrame({"inv_a": config.inv_a, "E_CS": states["E_CS"], "E_DE": states["E_DE"]})
        polaron, *clusters = branches_of(states)
        if clusters:
            ends = [branch.sample(80)["inv_a"] for branch in (polaron, *clusters)]
            table = pd.concat([table, pd.DataFrame({"inv_a": np.concatenate(ends)})])
        table = table[table["inv_a"].between(config.inv_a[0], config.inv_a[-1])].sort_values("inv_a")
        table["E_polaron"] = polaron(table["inv_a"])["E"]
        table["E_cluster"] = clusters[-1](table["inv_a"])["E"] if clusters else math.nan
        for column, name in enumerate(("M_over_m", "a_B", "n0")):
            table.insert(column, name, getattr(config, name))
        tables.append(table)
    return pd.concat(tables)


def convergence(runs: Sequence[Run]) -> pd.DataFrame:
    """Largest 1/a of the polaron, 1/a of the first-order transition, and energy at unitarity, for several grids."""
    rows = []
    for run in runs:
        polaron, cluster = branches_of(run.load_arrays())
        rows.append({
            "l_max": run.config.l_max,
            "n_grid": run.config.n_grid,
            "inv_a_c": float(polaron.end["inv_a"]),
            "inv_a_first": bp.first_order_point(polaron, cluster),
            "E_unitarity": float(cluster(0.0)["E"]),
        })
    return pd.DataFrame(rows)


def stability(runs: Sequence[Run]) -> pd.DataFrame:
    """Figs. 1(b) and 7: largest 1/a of a polaron from the weakest repulsion to the critical one, for every mass.

    The last mass of every density is the one for which the weakest repulsion is the critical one.
    """
    tables = []
    for run in runs:
        config, line = run.config, transition_line(run)
        if config.along == "M_over_m":
            mass, a_B, inv_a_c = run.metrics["critical"], np.full(30, config.a_B), run.metrics["critical_inv_a"]
        elif len(line) > 1:
            mass, a_B = config.M_over_m, np.linspace(line["value"].iloc[0], line["value"].iloc[-1], 30)
            inv_a_c = CubicSpline(line["value"], line["inv_a_c"])(a_B)
        else:
            continue
        tables.append(pd.DataFrame({"n0": config.n0, "M_over_m": mass, "a_B": a_B, "inv_a_c": inv_a_c}))
    return pd.concat(tables).sort_values(["n0", "M_over_m"], kind="stable")


def phase_lines(runs: Sequence[Run]) -> pd.DataFrame:
    """Fig. 6(a): `transition_line` over the density for every repulsion."""
    lines = [transition_line(run).assign(a_B=run.config.a_B) for run in runs]
    return pd.concat(lines).rename(columns={"value": "n0"})[["a_B", "n0", "inv_a_c", "inv_a_first"]]


def phase_map(run: Run) -> xr.Dataset:
    """Figs. 6(b) and (c): the lines of a transition and the energies above and below the instability."""
    lines = transition_line(run).set_index("value").add_prefix("line_").to_xarray()
    return energy_map(curves(run), -0.95, 0.0).merge(lines.rename(value="line")).assign_attrs(UNITS)


def heavy_impurity(run: Run) -> xr.Dataset:
    """Figs. 2 and 13: energies, and profiles for three scattering lengths, in units of k_n^2 / 2m, 1 / k_n and n_0."""
    data, dims = run.load_arrays(), ("coupling", "state", "Rkn")
    names = {"state": ["GS", "CS1", "CS2", "CS3", "GSU", "DE"], "coupling": [-2.0, 0.0, 2.0]}
    arrays = {"E": (("inv_akn", "state"), data["E"]), "rho": (dims, data["rho"]), "dN_dR": (dims, data["dN_dR"])}
    units = {"units": "k_n^3 = 6 pi^2 n_0 = 1 for lengths, k_n^2 / 2 m = 1 for energies, rho over n_0"}
    return xr.Dataset(arrays, names | {"inv_akn": data["inv_akn"], "Rkn": data["Rkn"]}, units)


def clusters_at_unitarity(runs: Sequence[Run]) -> xr.Dataset:
    """Fig. 4: energies and profiles of clusters without a condensate."""
    arrays = [run.load_arrays() for run in runs]
    data = {
        "E": ("a_B", np.concatenate([a["E_displaced"] for a in arrays])),
        "dN_dR": (("a_B", "r"), np.concatenate([a["dN_dR"] for a in arrays])),
    }
    return xr.Dataset(data, {"a_B": [run.config.a_B for run in runs], "r": arrays[0]["r"]}, UNITS)


def vacuum(runs: Sequence[Run]) -> pd.DataFrame:
    """Fig. 5: energies of the bound states without a condensate. Empty cells stand for states that are not bound."""
    tables = []
    for run in runs:
        table = pd.DataFrame({name: a for name, a in run.load_arrays().items() if a.ndim == 1 and name != "r"})
        energies = table.filter(like="E_")
        table[energies.columns] = energies.where(energies < -1e-6)
        table.insert(0, "a_B", run.config.a_B)
        tables.append(table)
    return pd.concat(tables)


def gaussian_and_double(runs: Sequence[Run]) -> xr.Dataset:
    """Fig. 8: energies of the lowest Gaussian state and of the double excitation."""
    rows = []
    for run in runs:
        states, inv_a = run.load_arrays(), np.array(run.config.inv_a)
        E_GS = np.fmin.reduce([branch(inv_a)["E"] for branch in branches_of(states)])
        index = {"M_over_m": run.config.M_over_m, "a_B": run.config.a_B, "inv_a": inv_a}
        rows.append(pd.DataFrame(index | {"E_GS": E_GS, "E_DE": states["E_DE"]}))
    return pd.concat(rows).set_index(["M_over_m", "a_B", "inv_a"]).to_xarray().assign_attrs(UNITS)


# --- The model of Figs. 9–12, whose energies take milliseconds ---


def landau_without_repulsion() -> xr.Dataset:
    """Fig. 9: energies of coherent and Gaussian states over the displacement, in units of n0^(2/3) / mu_r."""
    model, n0 = bp.LandauBosePolaron(LI_CS), 1.25e-5
    x, lengths = np.linspace(0.0, 1.0, 401), np.arange(-6.0, -11.0, -1.0)
    data = {}
    for name, energy in (("E_coherent", model.energy_coherent), ("E_gaussian", model.energy_zero_repulsion)):
        E = np.stack([energy(x, a, n0) for a in lengths]) * model.mu_r * n0 ** (-2.0 / 3.0)
        data[name] = ("a_eff", "phi_norm"), E
    return xr.Dataset(data, {"a_eff": lengths, "phi_norm": x}, LANDAU_UNITS)


def landau_with_repulsion() -> xr.Dataset:
    """Fig. 10: the same with a repulsion of range 4.5, for three of its strengths.

    The energy has no lower bound beyond the threshold `a_eff_minus` of the trimer, where it is NaN.
    """
    n0, x, lengths = 1.25e-5, np.linspace(0.0, 3.5, 701), np.linspace(-17.0, -8.0, 19)
    energies, thresholds = [], []
    for repulsion in (0.7, 0.9, 1.1):
        model = bp.LandauBosePolaron(LI_CS, repulsion, L_U=4.5)
        E = np.stack([model.energy(x, a, n0) for a in lengths]) * model.mu_r * n0 ** (-2.0 / 3.0)
        energies.append(np.where(lengths[:, None] > model.a_eff_minus, E, math.nan))
        thresholds.append(model.a_eff_minus)
    dims = ("aB_over_LU", "a_eff", "phi_norm")
    data = {"E": (dims, np.stack(energies)), "a_eff_minus": ("aB_over_LU", thresholds)}
    return xr.Dataset(data, {"aB_over_LU": [0.7, 0.9, 1.1], "a_eff": lengths, "phi_norm": x}, LANDAU_UNITS)


def landau_phase_diagram() -> xr.Dataset:
    """Fig. 11: energies and lines of the transition over the strength of the repulsion."""
    n0 = 2.5e-5
    critical, inv_a = bp.LandauBosePolaron(LI_CS).critical_point(n0)
    strengths = np.sort([*np.linspace(0.02, 1.5, 75), critical])
    models = [bp.LandauBosePolaron(LI_CS, strength) for strength in strengths]
    states = [model.stationary_states(n0) for model in models]
    data = energy_map(zip(strengths, states), -0.22, -0.05)
    lines = pd.DataFrame([model.phase_boundaries(n0) for model in models], index=pd.Index(strengths, name="value"))
    lines.loc[critical, ["inv_a_first_order", "inv_a_instability"]] = inv_a
    return data.merge(lines.to_xarray()).assign_attrs(LANDAU_UNITS, critical=critical, critical_inv_a=inv_a)


def landau_stability() -> pd.DataFrame:
    """Fig. 12: largest 1/a of a polaron from a weak repulsion to the critical one, for every mass."""
    n0, tables = 1.25e-5, []
    for mass in np.geomspace(0.016, 1.9, 52):
        critical, inv_a = bp.LandauBosePolaron(mass).critical_point(n0)
        strengths = np.linspace(0.01, critical, 30)
        models = [bp.LandauBosePolaron(mass, strength) for strength in strengths[:-1]]
        lines = [*(model.phase_boundaries(n0)["inv_a_instability"] for model in models), inv_a]
        tables.append(pd.DataFrame({"M_over_m": mass, "aB_over_LU": strengths, "inv_a_c": lines}))
    return pd.concat(tables)


def files() -> dict[str, tuple]:
    """Runs of every data file, and the function that makes the file of them."""
    sketch = np.linspace(-0.4, 0.2, 61).round(4).tolist()
    masses = [0.4, 0.6, 0.9, 1.3, 2.0, 3.0]
    density_scan = {"along": "n0", "values": DENSITIES, "stop": 0.0}
    strong, weak = SPECTRUM[::-1], [1.5, 2.7]
    lines = [Transition(a_B=a_B, crossover=a_B == 1.2, **density_scan) for a_B in (0.6, 0.9, 1.2, 1.5, 1.8, 2.1)]
    repulsion_scan = np.linspace(0.35, 2.75, 25).round(4).tolist()
    return {
        "spectra.csv": (
            [
                Spectrum(M_over_m=0.068, a_B=0.5, L_U=1.0, inv_a=sketch),
                Spectrum(M_over_m=0.45, a_B=1.25, L_U=1.0, inv_a=sketch),
                *(
                    Spectrum(a_B=a_B, n0=n0, inv_a=SPECTRUM)
                    for a_B in weak
                    for n0 in (3.162e-6, 1e-5, 3.162e-5, 1e-4, 3.162e-4, 1e-3)
                ),
            ],
            spectra,
        ),
        "convergence.csv": (
            [Spectrum(a_B=1.5, l_max=l_max, inv_a=[0.0]) for l_max in (2, 3, 4, 5, 6, 8, 10, 12)]
            + [Spectrum(a_B=1.5, n_grid=n_grid, inv_a=[0.0]) for n_grid in (12, 16, 20, 32, 40)],
            convergence,
        ),
        "stability.csv": (
            [
                *(
                    Transition(M_over_m=mass, a_B=0.0, n0=n0, L_U=1.0, along="a_B", values=REPULSIONS)
                    for n0 in (1e-6, 1e-5, 1e-4)
                    for mass in MASSES
                ),
                *(
                    Transition(a_B=REPULSIONS[0], n0=n0, L_U=1.0, along="M_over_m", values=masses)
                    for n0 in (1e-6, 1e-5, 1e-4)
                ),
            ],
            stability,
        ),
        "fig2_13_heavy.nc": (HeavyImpurity(), heavy_impurity),
        "fig4_clusters.nc": (
            [Vacuum(a_B=a_B, inv_a=[0.0]) for a_B in (0.9, 1.2, 1.5, 1.8, 2.1)],
            clusters_at_unitarity,
        ),
        "fig5_vacuum.csv": ([Vacuum(a_B=a_B, inv_a=strong) for a_B in weak], vacuum),
        "fig6_lines.csv": (lines, phase_lines),
        "fig6_density.nc": (lines[2], phase_map),
        "fig6_repulsion.nc": (
            Transition(a_B=0.0, n0=3.162e-5, along="a_B", values=repulsion_scan, stop=0.0, crossover=True),
            phase_map,
        ),
        "fig8_energies.nc": (
            [
                Spectrum(M_over_m=mass, a_B=a_B, L_U=1.0, inv_a=[-0.05, 0.0, 0.05])
                for mass in np.geomspace(0.02, 100.0, 25).round(4).tolist()
                for a_B in np.linspace(0.1, 1.9, 25).round(4).tolist()
            ],
            gaussian_and_double,
        ),
        "fig9_landau.nc": (None, landau_without_repulsion),
        "fig10_landau.nc": (None, landau_with_repulsion),
        "fig11_landau.nc": (None, landau_phase_diagram),
        "fig12_landau.csv": (None, landau_stability),
    }


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        figure = draw(*(read_data(DATA / source) for source in sources))
        for ax in figure.axes:
            plotting.box_spines(ax)
        pdf, webp = HERE / f"fig_2306_{name}.pdf", ASSETS / f"repro_2306_fig{name}.webp"
        plotting.savefig(figure, pdf, webp=webp, close=True)


def main(options: SweepOptions) -> None:
    make_files(files(), DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
