r"""Figures of T. Shi, J. I. Cirac and E. Demler, `arXiv:1904.00932`: a molecule between two leads in a terahertz pulse.

The molecule is an Anderson impurity whose charge displaces one vibration (`gaussianx.models.anderson_holstein`). A
unitary transformation decouples its spin from the leads, a second one with variational parameters binds a cloud of
phonons to its charge, and a Gaussian state describes the rest. The ground states minimize the energy, and the
time-dependent variational principle gives the dynamics under a voltage on the right lead. Energies are in units of
the hopping in the leads.

Run from the repository root::

    python benchmarks/parity_impurity/reproduce_1904_00932.py --workers 6         # all runs
    python benchmarks/parity_impurity/reproduce_1904_00932.py --figures fig3 fig5
    python benchmarks/parity_impurity/reproduce_1904_00932.py --stage collect     # `data_1904/` and the figures

A name after `--figures` is that of a file in `data_1904/`. `--profile full` takes leads of 100 sites for Figs. 7 to 11
and the time 100 for Figs. 8 to 11, also in `--stage collect`. The default is 48 sites for Fig. 7, and 60 sites and the
time 50 for the others, so that the current does not return from the ends of the leads. Ground states, spectra and
Fig. 12 always have the size of the paper. `--stage plot` only draws the figures (`figures_1904.py`).
"""

import math
from argparse import ArgumentParser
from collections.abc import Callable, Mapping
from functools import cache, partial
from pathlib import Path
from time import perf_counter
from typing import Any

import figures_1904
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from gaussianx import dynamics, lattice, minimizers, plotting
from gaussianx.driver import RealTime
from gaussianx.experiment import Config, Run, finished, records, replace, sweep_cli, write_arrays
from gaussianx.models import anderson_holstein as ah
from gaussianx.models import kondo_parity as kp
from gaussianx.vqs import NonGaussian

HERE = Path(__file__).parent
DATA = HERE / "data_1904"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "shi_2019_anderson_holstein"

OMEGA = np.linspace(-4.0, 4.0, 1601)
TRACES = (0.5, 1.0, 1.5, 2.0)  # amplitudes of the pulses that the figures show against time


# --- Calculations ---


def observables(state, H, initial=None) -> dict[str, jax.Array]:
    """Energy, molecule, leads, phonon and polaron. Without a phonon the last two are zero.

    `RealTime` also passes the initial state, which is not used.
    """
    phonon = dict.fromkeys(("x", "p", "n_b", "huang_rhys"), jnp.zeros(())) | {"w": jnp.zeros(2)}
    if isinstance(state, NonGaussian):
        phonon["w"] = state.transformation.w
    return phonon | H.observables(state)._asdict()


def convergence(result) -> dict[str, Any]:
    """Residual and steps of the lowest state, and the range of the energies that the starts have reached."""
    return {"residual": result.residual, "steps": result.steps, "spread": jnp.ptp(result.aux)}


class GroundState(Config):
    """Singlet ground state of a molecule with the hybridization `Gamma` between two leads of `sites` sites.

    By default the model contains only the even combination of the leads, because the odd one is decoupled.
    """

    sites: int
    U: float
    Gamma: float
    g: float = 0.0
    eps_d: float = -0.5
    hz: float = 0.0
    folded: bool = True
    penalty: float = 0.0  # strength that suppresses fluctuations of the numbers of electrons (Eq. (60))

    def model(self):
        """Hamiltonian, and starts with 0, 1 and 2 electrons on the molecule, stacked along the first axis."""
        parameters = (self.sites, self.eps_d, self.U, math.sqrt(self.Gamma))
        if self.folded:
            H = kp.anderson_chain(*parameters, hz=self.hz, folded=True)
        else:
            H = kp.anderson_two_leads(*parameters, hz=self.hz)
        seed = kp.anderson_seed
        if self.g:
            H, seed = ah.AndersonHolsteinHamiltonian.create(H, g=self.g), ah.anderson_holstein_seed
        starts = [seed(H, charge) for charge in range(3)]
        if self.penalty:
            # The starts agree in the numbers of electrons with both spins.
            H = kp.SpinNumberPenalty(H, jnp.asarray(self.penalty), jnp.round(H.spin_number_moments(starts[0])[0]))
        return H, jax.tree.map(lambda *leaves: jnp.stack(leaves), *starts)

    def lowest(self, H, starts):
        """The lowest state that a minimization from one of the starts reaches."""
        size = self.sites * (1 if self.folded else 2)
        tol = minimizers.float_floor_tol(2.5 * size)  # the energy is about -2.5 for every site
        return minimizers.minimize_multistart(H, starts, tol=tol, max_steps=3000).checked()

    @cache  # evolutions with different voltages start from the same state
    def solve(self):
        H, starts = self.model()
        return H, self.lowest(H, starts)

    def compute(self, run: Run) -> tuple[dict[str, Any], dict[str, Any]]:
        H, result = self.solve()
        spin = H.spin_correlations(result.value)
        # Each lead has half of the correlations with the even combination of both.
        share = 0.5 if self.folded else 1.0
        correlations = {f"C_{axis}": share * getattr(spin, f"chi_{axis}") for axis in "xyz"}
        return convergence(result), observables(result.value, H) | correlations


class Spectrum(Config):
    """Spectral function of the molecule in its ground state."""

    start: GroundState

    def compute(self, run: Run) -> tuple[dict[str, Any], dict[str, Any]]:
        H, result = self.start.solve()
        spectrum = partial(H.spectral_function, result.value, OMEGA, delta=0.01, t_max=300.0, n_t=3000)
        A = np.asarray(spectrum())
        arrays = observables(result.value, H) | {"A": A, "norm": np.trapezoid(A, OMEGA)}
        if self.start.g:
            omega_re, alpha = H.phonon_parameters(result.value)
            # Without phonons in the final state the weight must be exp(-alpha).
            weight = np.trapezoid(spectrum(n_ph_max=1), OMEGA)
            arrays |= {"omega_re": omega_re, "alpha": alpha, "norm_n0": weight}
        return convergence(result), arrays


def pulsed(H, V: jax.Array, t: jax.Array):
    """The Hamiltonian with the voltage of Eq. (54) on the right lead."""
    return H.with_bias(0.0, ah.thz_voltage_pulse(t, V0=V))


class Evolution(Config):
    """Dynamics of a ground state under a pulse of the amplitude `V` or, without `pulse`, a constant voltage."""

    start: GroundState
    V: float
    time: float
    step: float
    stride: int  # steps between two stored times
    pulse: bool = True

    def begin(self):
        """Hamiltonian without voltage, and the initial state."""
        H, result = self.start.solve()
        return H, result.value

    def compute(self, run: Run) -> tuple[dict[str, Any], dict[str, Any]]:
        H, state = self.begin()
        H = jax.tree_util.Partial(pulsed, H, self.V) if self.pulse else H.with_bias(0.0, self.V)
        steps = round(self.time / self.step) // self.stride * self.stride
        evolution = RealTime(H, state, dt=self.step)
        _, out = run.trajectory(evolution, steps, observables, stride=self.stride)
        return {}, {"t": self.step * np.arange(0, steps + 1, self.stride)} | out


@jax.jit
def resonant_level(hopping: jax.Array, orbitals: jax.Array, V: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Current into the left lead at the times 0, 0.2, ..., 100 for a pulse on the right lead, and its integral."""
    dt, site = 0.04, hopping.shape[0] // 2

    def inflow(orbitals):
        return 2.0 * hopping[site - 1, site] * jnp.vdot(orbitals[site - 1], orbitals[site]).imag

    def velocity(state, t):
        orbitals, _ = state
        right = ah.thz_voltage_pulse(t, V0=V) * orbitals[site + 1 :]
        return -1j * (hopping @ orbitals).at[site + 1 :].add(-right), inflow(orbitals)

    def step(state, k):
        return dynamics.rk4_step_t(velocity, state, k * dt, dt)

    steps, _ = dynamics.strided(2500, 5)
    start = orbitals.astype(complex), jnp.zeros(())
    return dynamics.record_steps(step, start, steps, lambda state: (inflow(state[0]), state[1]))[1]


class ResonantLevel(Config):
    """Appendix E: electrons without spin and interaction, for a level at `eps_d` between two leads of 100 sites."""

    eps_d: float
    V: float
    zero_mode: bool = True  # fill the level of zero energy that exists for `eps_d = 0`

    def compute(self, run: Run) -> tuple[dict[str, Any], dict[str, Any]]:
        hopping = np.array(lattice.open_chain_hopping(201))
        hopping[100, 100] = self.eps_d
        for contact in (99, 101):
            hopping[contact, 100] = hopping[100, contact] = 0.5
        energies, modes = np.linalg.eigh(hopping)
        filled = energies < (1e-12 if self.zero_mode else -1e-12)
        current, charge = resonant_level(hopping, modes[:, filled], self.V)
        return {"N_tran": -charge[-1]}, {"t": 0.2 * np.arange(current.size), "current": current}


def compute(config: GroundState | Spectrum | Evolution | ResonantLevel, run: Run) -> tuple[dict[str, Any], Any]:
    begin = perf_counter()
    with jax.enable_x64():
        metrics, arrays = jax.device_get(config.compute(run))
    return {"seconds": perf_counter() - begin} | metrics, arrays


# --- Data of the figures ---

Groups = Mapping[str, list[Config]]


def loaded(config: Config, root: Path) -> dict[str, Any]:
    """Settings, convergence and results of one run."""
    run = Run.of(config, root)
    [row] = records([run])
    return {name.removeprefix("start."): value for name, value in row.items()} | run.load_arrays()


def stacked(configs: list[Config], root: Path) -> dict[str, np.ndarray]:
    """The same for several runs, along the first axis."""
    runs = [loaded(config, root) for config in configs]
    return {name: np.stack([run[name] for run in runs]) for name in runs[0]}


def correlations(groups: Groups, root: Path) -> xr.Dataset:
    """Fig. 3: spin correlations of the molecule with one lead, and a control in a field, where C_y and C_z differ."""
    data = {}
    for key, [config] in groups.items():
        out = loaded(config, root)
        data |= {f"{key}_c{axis}": ("site", out[f"C_{axis}"]) for axis in "xyz"}
        data |= {f"{key}_{name}": out[name] for name in ("residual", "steps")}
        data[f"{key}_meta"] = ("meta", [out[name] for name in ("U", "Gamma", "n_d", "m_z")])
    data |= {"control_hz": out["hz"], "control_mz": out["m_z"]}
    data |= {"N_bath": out["sites"], "sites": ("site", np.arange(1, out["sites"] + 1))}
    return xr.Dataset(data, attrs={"meta": "U, Gamma, n_d, m_z"})


def spectra(groups: Groups, root: Path, *, meta: tuple[str, ...]) -> xr.Dataset:
    """Figs. 4 and 6."""
    data = {"omega": ("omega", OMEGA)}
    for key, [config] in groups.items():
        out = loaded(config, root)
        data |= {f"{key}_Aw": ("omega", out["A"]), f"{key}_meta": ("meta", [out[name] for name in meta])}
        data |= {f"{key}_{name}": out[name] for name in ("residual", "steps", "norm_n0") if name in out}
    attrs = {"meta": ", ".join(meta), "norm": "integral of A over omega", "norm_n0": "the same without phonons"}
    return xr.Dataset(data | {"N_bath": out["sites"]}, attrs=attrs)


def equilibrium(groups: Groups, root: Path) -> xr.Dataset:
    """Fig. 5: charge of the molecule and position of the phonon against g, and correlations for three couplings."""
    data = {"sites": ("site", np.arange(1, 101))}
    for key in ("kondo", "do"):
        out = stacked(groups[key], root)
        names = {"g": "g", "nd": "n_d", "x": "x", "mz": "m_z", "residual": "residual", "steps": "steps"}
        data |= {f"{name}_{key}": (f"g_{key}", out[source]) for name, source in names.items()}
    for key in ("k", "d"):
        out = stacked(groups[key], root)
        data |= {f"{key}_c_{round(10 * g):02d}": ("site", C[:100]) for g, C in zip(out["g"], out["C_x"])}
        names = {"mz": "m_z", "residual": "residual", "steps": "steps"}
        data |= {f"{key}_corr_{name}": ("g_corr", out[source]) for name, source in names.items()}
    return xr.Dataset(data | {"g_corr": ("g_corr", out["g"])})


def conductance(groups: Groups, root: Path) -> xr.Dataset:
    """Fig. 7: averages before the front of the current returns from the ends of the leads."""
    data = {}
    for key, configs in groups.items():
        out = stacked(configs, root)
        t, L, V = out["t"][0], out["sites"][0], out["V"]
        window = (t >= 0.42 * L) & (t <= 0.82 * L)
        current = 0.5 * (out["currents"][:, window, 1] - out["currents"][:, window, 0]).mean(axis=1)
        sigma = 2.0 * math.pi * np.gradient(current, V, edge_order=2)
        curves = {"Ve": V, "I": current, "nd": out["n_d"][:, window].mean(axis=1), "sigma": sigma}
        data |= {f"{name}_{key}": (f"Ve_{key}", values) for name, values in curves.items()}
    units = "sigma in e^2/h, I = (I_L + I_R) / 2 averaged over the window"
    return xr.Dataset(data | {"L_lead": L}, attrs={"units": units})


def traces(groups: Groups, root: Path) -> xr.Dataset:
    """Figs. 8 and 10: charge, phonon and current for four amplitudes, and tests of all runs."""
    data = {"V0_traces": ("trace", list(TRACES))}
    for key, configs in groups.items():
        out = stacked(configs, root)
        t, shown = out["t"][0], np.isin(out["V"], TRACES)
        current, number = out["currents"][:, :, 0], out["n_d"] + out["lead_numbers"].sum(axis=2)
        curves = {"I": current, "nd": out["n_d"]} | ({"x": out["x"], "p": out["p"]} if out["g"][0] else {})
        data |= {f"{name}_{key}": (("trace", f"t_{key}"), values[shown]) for name, values in curves.items()}
        tests = {
            "dN": abs(number - number[:, :1]).max(axis=1),
            "pre_pulse_I": abs(current[:, t < 3.0]).max(axis=1),
            "E_drift_after_pulse": np.ptp(out["energy"][:, t >= 12.0], axis=1),
        }
        data |= {f"{name}_{key}": ("V0_scan", values) for name, values in tests.items()}
        data |= {f"t_{key}": (f"t_{key}", t), "V0_scan": ("V0_scan", out["V"]), "L_lead": out["sites"][0]}
    attrs = {
        "units": "hbar = 1, lead hopping = 1; currents are the paper's I = -I_L",
        "quality": "largest drift of the number, largest current for t < 3, range of the energy for t >= 12",
    }
    return xr.Dataset(data, attrs=attrs)


def transferred(out: Mapping[str, np.ndarray]) -> np.ndarray:
    """Electrons that have left the left lead at every time."""
    return out["lead_numbers"][:, :1, 0] - out["lead_numbers"][:, :, 0]


def against_amplitude(values: np.ndarray) -> tuple[str, np.ndarray]:
    """Results for all amplitudes, and zero without a pulse."""
    return "V0_all", np.r_[0.0, values]


def transferred_charge(groups: Groups, root: Path) -> xr.Dataset:
    """Fig. 9: electrons that a pulse has moved from the left lead until the time 42."""
    data = {}
    for key, configs in groups.items():
        out = stacked(configs, root)
        end = np.flatnonzero(out["t"][0] <= 42.0 + 1e-6)[-1]
        data |= {f"Ntr_{key}": against_amplitude(transferred(out)[:, end]), "V0": against_amplitude(out["V"])}
    return xr.Dataset(data | {"L_lead": out["sites"][0]})


def averaged_charge(groups: Groups, root: Path) -> xr.Dataset:
    """Fig. 11: the same against time, and its average over three periods of the phonon."""
    data = {"V0_traces": ("trace", list(TRACES))}
    for key, configs in groups.items():
        out = stacked(configs, root)
        t, charge = out["t"][0], transferred(out)

        def average(end: float) -> tuple[str, np.ndarray]:
            window = (t >= max(20.0, end - 6.0 * math.pi)) & (t <= end)
            return against_amplitude(charge[:, window].mean(axis=1))

        data |= {
            f"t_{key}": (f"t_{key}", t),
            f"Q_{key}_t": (("trace", f"t_{key}"), charge[np.isin(out["V"], TRACES)]),
            f"Ntr_{key}_avg": average(min(44.0, t[-1])),
            f"Ntr_{key}_avg_end": average(t[-1]),
            "V0": against_amplitude(out["V"]),
        }
    attrs = {"averages": "Ntr_*_avg: three periods ending at t = 44 (plotted); Ntr_*_avg_end: at the last time"}
    return xr.Dataset(data | {"L_lead": out["sites"][0]}, attrs=attrs)


def resonant_levels(groups: Groups, root: Path) -> xr.Dataset:
    """Fig. 12."""
    data = {"L_lead": 100, "V0_traces": ("trace", list(TRACES))}
    for key, configs in groups.items():
        out = stacked(configs, root)
        data |= {f"Ntr_{key}": ("V0", out["N_tran"]), "V0_sweep": ("V0", out["V"]), "t": ("t", out["t"][0])}
        if key != "0_empty":
            data[f"I_{key}"] = (("trace", "t"), out["current"][np.isin(out["V"], TRACES)])
    zero_mode = "Ntr_0 fills the level of zero energy at eps_d = 0, as in the published curve; Ntr_0_empty does not"
    return xr.Dataset(data, attrs={"zero_mode": zero_mode})


Collector = Callable[[Groups, Path], xr.Dataset]


def files(full: bool) -> dict[str, tuple[Groups, Collector]]:
    """Runs of every file in `data_1904/`, grouped by the names of its variables, and the function that writes it."""
    screened = GroundState(sites=101, U=1.0, Gamma=0.16)
    kondo = GroundState(sites=101, U=1.0, Gamma=0.04)
    mixed = GroundState(sites=101, U=0.25, Gamma=0.04)
    double = GroundState(sites=101, U=0.05, Gamma=0.04)
    sweep = np.unique(np.r_[np.linspace(0.0, 0.44, 12), np.linspace(0.46, 0.56, 16), np.linspace(0.58, 1.0, 12)])
    even = replace(double, sites=100)

    def coupled(state: GroundState, couplings) -> list[GroundState]:
        return [replace(state, g=float(g)) for g in couplings]

    def dc(state: GroundState, voltages: tuple[float, ...]) -> list[Evolution]:
        L = 100 if full else 48
        start = replace(state, sites=L, folded=False)
        return [Evolution(start=start, V=V, time=0.85 * L, step=0.08, stride=4, pulse=False) for V in voltages]

    def pulses(state: GroundState, g: float, **options) -> list[Evolution]:
        L, time = (100, 100.0) if full else (60, 50.0)
        start = replace(state, sites=L, folded=False, g=g)
        return [Evolution(start=start, V=0.25 * k, time=time, **options) for k in range(1, 9)]

    def both(g: float) -> Groups:
        """Pulses on a doubly occupied molecule and on a singlet with the leads, whose electron numbers would drift."""
        held = replace(kondo, penalty=3.5)
        return {"do": pulses(double, g, step=0.1, stride=2), "k": pulses(held, g, step=0.06, stride=4)}

    def level(eps_d: float, zero_mode: bool = True) -> list[ResonantLevel]:
        return [ResonantLevel(eps_d=eps_d, V=0.1 * k, zero_mode=zero_mode) for k in range(21)]

    in_field = replace(screened, hz=0.05)
    spectrum = {key: [Spectrum(start=state)] for key, state in {"a": kondo, "b": double}.items()}
    with_phonon = {"a": (kondo, 0.3), "b": (double, 0.3), "c": (kondo, 0.8), "d": (double, 0.8)}
    dressed = {key: [Spectrum(start=replace(state, g=g))] for key, (state, g) in with_phonon.items()}
    return {
        "fig3": (
            {"a": [screened], "b": [kondo], "c": [mixed], "d": [double], "control": [in_field]}, correlations
        ),
        "fig4": (spectrum, partial(spectra, meta=("U", "Gamma", "n_d", "norm"))),
        "fig5": (
            {
                "kondo": coupled(screened, np.linspace(0.0, 1.0, 31)),
                "do": coupled(even, sweep),
                "k": coupled(screened, (0.1, 0.5, 0.9)),
                "d": coupled(even, (0.1, 0.5, 0.9)),
            },
            equilibrium,
        ),
        "fig6": (dressed, partial(spectra, meta=("U", "g", "n_d", "m_z", "x", "omega_re", "alpha", "norm"))),
        "fig7": (
            {
                "a": dc(screened, (-0.5, -0.4, -0.3, -0.2, -0.1, -0.04, 0.0, 0.04, 0.1, 0.2, 0.3, 0.4, 0.5)),
                "b": dc(double, (-0.2, -0.05, 0.1, 0.22, 0.3, 0.36, 0.4, 0.44, 0.48, 0.52, 0.58, 0.68, 0.8)),
            },
            conductance,
        ),
        "fig8": (both(0.0), traces),
        "fig9": (both(0.0), transferred_charge),
        "fig10": (both(0.2), traces),
        "fig11": (both(0.2), averaged_charge),
        "fig12": ({"m05": level(-0.5), "0": level(0.0), "0_empty": level(0.0, zero_mode=False)}, resonant_levels),
    }


def collect(entries: Mapping[str, tuple[Groups, Collector]], grid: Mapping[str, list[Config]], root: Path) -> None:
    for name, _ in finished(grid, root):
        groups, collector = entries[name]
        source = f"arXiv:1904.00932 Fig. {name.removeprefix('fig')}, reproduce_1904_00932.py"
        write_arrays(DATA / f"{name}.nc", collector(groups, root).assign_attrs(source=source))


@plotting.style()
def plot() -> None:
    for name, figure in figures_1904.draw(DATA):
        asset = ASSETS / f"{name.replace('fig_1904_', 'repro_1904_fig')}.webp"
        plotting.savefig(figure, HERE / f"{name}.pdf", webp=asset, close=True)


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--profile", choices=("local", "full"), default="local")
    options, others = parser.parse_known_args()
    entries = files(options.profile == "full")
    grid = {name: [config for group in groups.values() for config in group] for name, (groups, _) in entries.items()}
    sweep_cli(grid, compute, partial(collect, entries, grid), HERE / "runs", plot=plot, argv=others)
