r"""Calculations of the two papers on Kondo impurities by Ashida, Shi, Bañuls, Cirac and Demler.

One spin 1/2 couples to free electrons, at the center of a chain or between the ends of two leads. A unitary
transformation decouples it (`gaussianx.models.kondo_parity`), and a Slater determinant describes the electrons. The
scripts `reproduce_1801_05825.py` and `reproduce_1802_03861.py` declare their runs with the classes of this module.

Energies are in units of the hopping. A coupling `j` stands for the exchange $J = 2\pi j$, which makes it the product of
$J$ and the density of states at the Fermi energy.
"""

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx import lattice, minimizers, plotting
from gaussianx.driver import RealTime
from gaussianx.experiment import Config, Run, finished, read_arrays, sweep_cli, write_arrays, write_rows
from gaussianx.models import kondo_parity as kp

HERE = Path(__file__).parent
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "ashida_2018_kondo"

# Rounded Kondo temperatures 1 / (4 chi_0) for L = 200. They only set the grids of the fields and biases.
T_K = {0.35: 0.199, 0.4: 0.342, 0.45: 0.503, 0.5: 0.675}


# --- Calculations ---


def chain_observables(state, H, initial=None) -> dict[str, jax.Array]:
    """Spin of the impurity, energy, and correlations of the impurity with the electrons.

    `sigma_af` sums the correlations over all sites at even distances, and `chi_z` holds those of the sites 0 to 100.
    """
    spin = H.spin_correlations(state)
    return {
        "mz": H.impurity_mz(state),
        "energy": H.energy(state),
        "sigma_af": spin.chi[::2].sum(),
        "chi_z": kp.unfold_spin_correlations(spin.chi_z)[:101],
    }


def junction_observables(state, H, initial=None) -> dict[str, jax.Array]:
    """Current from the left to the right lead in units of $e t_h / h$, spin of the impurity, and energy."""
    current = 2.0 * math.pi * H.junction_current(state, H.n_sites // 2)
    return {"current": current, "mz": H.impurity_mz(state), "energy": H.energy(state)}


def junction_profiles(state, H, initial=None) -> dict[str, jax.Array]:
    """The same, and at every site the change of the density and the correlation with the impurity."""
    profiles = {"density": sum(H.local_densities(state)) - 1.0, "chi_z": H.spin_correlations(state).chi_z}
    return junction_observables(state, H) | profiles


def evolve(run: Run, evolution: RealTime, time: float, observe) -> tuple[dict[str, Any], dict[str, Any]]:
    """Observables after every second step until `time`, and the largest change of the energy."""
    step = float(evolution.dt)
    steps = round(time / step) // 2 * 2
    _, out = run.trajectory(evolution, steps, observe, stride=2)
    drift = abs(out["energy"] - out["energy"][0]).max()
    return {"max_energy_drift": drift}, {"t": step * np.arange(0, steps + 1, 2)} | out


class Chain(Config):
    """Impurity at the center of a chain of `2 L + 1` sites, which is folded to its `L + 1` even orbitals."""

    L: int
    j_par: float
    j_perp: float

    def hopping(self) -> jax.Array:
        return lattice.even_folded_chain_hopping(self.L)

    def hamiltonian(self, sigma_x: float, hz: float = 0.0) -> kp.ParityKondoHamiltonian:
        exchange = 2.0 * math.pi * self.j_perp, 2.0 * math.pi * self.j_par
        return kp.folded_kondo_chain(self.L, *exchange, hz=hz, sigma_x_imp=sigma_x)


class GroundState(Chain):
    """Ground state in the field `hz` on the impurity: the lower one of two minima."""

    hz: float = 0.0

    def compute(self, run: Run) -> tuple[dict[str, Any], dict[str, Any]]:
        # One start is almost a state with the impurity along z, the other one almost a singlet.
        seeds = [kp.kondo_singlet_seed(self.hopping(), theta=angle * math.pi) for angle in (0.05, 0.24)]
        starts = jax.tree.map(lambda *leaves: jnp.stack(leaves), *(seed for seed, _ in seeds))
        H = self.hamiltonian(seeds[0][1], self.hz)
        result = minimizers.minimize_multistart(H, starts, tol=1e-8, max_steps=4000).checked()
        spin = H.spin_correlations(result.value)
        metrics = {
            "E": result.objective,
            "m": H.impurity_sz(result.value),
            "sum_chi": spin.sum_chi,
            "residual": result.residual,
            "steps": result.steps,
            "spread": jnp.ptp(result.aux),  # difference between the energies of the two minima
        }
        return metrics, {"chi": spin.chi, "chi_z": spin.chi_z}


class Quench(Chain):
    """Evolution of the Fermi sea after it is coupled to an impurity with its spin up."""

    time: float
    step: float = 0.05

    def compute(self, run: Run) -> tuple[dict[str, Any], dict[str, Any]]:
        sea, sigma_x = kp.kondo_fermi_sea_seed(self.hopping())
        return evolve(run, RealTime(self.hamiltonian(sigma_x), sea, dt=self.step), self.time, chain_observables)


class Junction(Config):
    """Evolution of two leads of `L` sites with the bias `V` after they are coupled to an impurity with its spin up."""

    L: int
    j: float
    V: float
    time: float
    hz: float = 0.0
    step: float = 0.08
    profiles: bool = False  # also store the observables of every site

    def compute(self, run: Run) -> tuple[dict[str, Any], dict[str, Any]]:
        sea, sigma_x = kp.two_lead_fermi_sea_seed(self.L, folded=True)
        J = math.pi * self.j  # with each lead, so that their even combination has the exchange 2 pi j
        H = kp.two_lead_kondo_chain(self.L, J, J, V_bias=self.V, hz=self.hz, folded=True, sigma_x_imp=sigma_x)
        observe = junction_profiles if self.profiles else junction_observables
        return evolve(run, RealTime(H, sea, dt=self.step), self.time, observe)


def compute(config: GroundState | Quench | Junction, run: Run) -> tuple[dict[str, Any], dict[str, Any]]:
    begin = perf_counter()
    with jax.enable_x64():
        metrics, arrays = jax.device_get(config.compute(run))
    return {"seconds": perf_counter() - begin} | metrics, arrays


# --- Results ---


def loaded(config: Config, root: Path) -> dict[str, Any]:
    """Settings and results of one run."""
    run = Run.of(config, root)
    return run.raw_config | run.metrics | run.load_arrays()


def stacked(configs: Sequence[Config], root: Path) -> dict[str, np.ndarray]:
    """The same for several runs, along the first axis."""
    runs = [loaded(config, root) for config in configs]
    return {name: np.stack([run[name] for run in runs]) for name in runs[0]}


def field_scan(L: int, j: float, fields: Sequence[float] = ()) -> list[GroundState]:
    """Ground states without a field, in a weak one, and in `fields` in units of about the Kondo temperature."""
    return [GroundState(L=L, j_par=j, j_perp=j, hz=hz) for hz in (0.0, 1e-3, *(T_K[j] * x for x in fields))]


def magnetization(scan: Sequence[GroundState], root: Path) -> tuple[float, np.ndarray, np.ndarray]:
    r"""Kondo temperature $1 / 4\chi_0$ from the weak field, the other fields in its units, and the impurity spins."""
    out = stacked(scan, root)
    hz, m = out["hz"], abs(out["m"])
    temperature = (hz[1] - hz[0]) / (4.0 * abs(out["m"][1] - out["m"][0]))
    return temperature, np.delete(hz, 1) / temperature, np.delete(m, 1)


def steady(configs: Sequence[Junction], root: Path, window: tuple[float, float]) -> tuple[np.ndarray, ...]:
    """Biases, average currents, and their errors if currents at times 0.64 apart are independent.

    The `window` of times is in units of `L`. At the time `L` the front of the current returns from the ends.
    """
    out = stacked(configs, root)
    t = out["t"][0]
    current = out["current"][:, (t / out["L"][0] >= window[0]) & (t / out["L"][0] <= window[1])]
    independent = current.shape[1] * (t[1] - t[0]) / 0.64
    return out["V"], current.mean(axis=1), current.std(axis=1) / math.sqrt(independent)


def conductance(
    high: Sequence[Junction], low: Sequence[Junction] | None, root: Path, window: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    r"""Difference quotients of the current in units of $e^2 / h$, and their errors.

    The current vanishes without a bias, so `low` can be `None`.
    """
    V, current, error = steady(high, root, window)
    if low is not None:
        V_low, current_low, error_low = steady(low, root, window)
        V, current, error = V - V_low, current - current_low, np.hypot(error, error_low)
    return current / V, error / V


def log_fit(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    r"""Fit of $\ln y$ = `slope` $x$ + `intercept`, with standard errors."""
    fit, covariance = np.polyfit(x, np.log(y), 1, cov=True)
    slope_err, intercept_err = np.sqrt(np.diag(covariance))
    return {"slope": fit[0], "slope_err": slope_err, "intercept": fit[1], "intercept_err": intercept_err}


# --- Command line ---

Collector = Callable[[Any, Path], pd.DataFrame | xr.Dataset | dict[str, Any]]

# Units of the stored arrays. All others have none.
UNITS = {"t": "1/t_h", "energy": "t_h", "hz": "t_h", "V": "t_h/e", "current": "e t_h/h", "plateau": "e t_h/h"}


def command_line(
    paper: str, files: Mapping[str, tuple[Any, Collector]], figures: Mapping[str, tuple], arguments: Sequence[str]
) -> None:
    """Compute the runs, write the files of `data_<paper>/`, or draw the figures (`gaussianx.experiment.sweep_cli`).

    `files` holds the runs of every file, in lists and dictionaries, and the function that makes its content of them.
    `figures` holds the function that draws a figure, and the files that it takes.
    """
    data = HERE / f"data_{paper}"
    grid = {name: jax.tree.leaves(runs) for name, (runs, _) in files.items()}

    def collect(root: Path) -> None:
        for name, _ in finished(grid, root):
            runs, collector = files[name]
            with jax.enable_x64():
                content = collector(runs, root)
            if isinstance(content, pd.DataFrame):
                write_rows(data / f"{name}.csv", content)
            elif isinstance(content, xr.Dataset):
                for key, variable in content.variables.items():
                    if unit := UNITS.get(key.split("_")[0]):
                        variable.attrs["units"] = unit
                write_arrays(data / f"{name}.nc", content)
            else:
                (data / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")

    def read(name: str) -> pd.DataFrame | xr.Dataset:
        table = data / f"{name}.csv"
        return pd.read_csv(table) if table.exists() else read_arrays(data / f"{name}.nc")

    @plotting.style()
    def plot() -> None:
        for name, (draw, *sources) in figures.items():
            pdf, webp = HERE / f"fig_{paper}_{name}.pdf", ASSETS / f"repro_{paper}_fig{name}.webp"
            plotting.savefig(draw(*map(read, sources)), pdf, webp=webp, close=True)

    sweep_cli(grid, compute, collect, HERE / "runs", plot=plot, argv=arguments)
