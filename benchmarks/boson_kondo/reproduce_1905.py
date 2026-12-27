r"""Figures of Ashida et al., `arXiv:1905.08523` (the letter) and `arXiv:1905.09615` (the long paper).

A Rydberg atom is excited in a condensate, and its electron couples to the spins of all atoms inside its orbit.
`gaussianx.models.boson_kondo` explains the model and its Gaussian states. Densities are in $10^{12}\,$cm$^{-3}$,
energies in kHz, times in ms and radii in Bohr radii. Run from the repository root::

    python benchmarks/boson_kondo/reproduce_1905.py --workers 8        # all runs
    python benchmarks/boson_kondo/reproduce_1905.py --stage collect    # the data files and the figures

A name after `--figures` is that of a data file in `data/`. `--stage plot` only draws the figures (`figures_1905.py`).
"""

from collections.abc import Sequence
import math
from pathlib import Path

from figures_1905 import FIGURES, frame
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx import fock, minimizers, plotting
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, replace, run_cli, stacked
from gaussianx.models import boson_kondo as bk
from gaussianx.observable import spectra
from gaussianx.vqs import BosonGaussian, BosonKet

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "ashida_2019_boson_kondo"

XXZ = math.sqrt(2.0)  # ratio of the transverse to the longitudinal exchange; SU(2) has the ratio 1
SU2_DENSITIES, XXZ_DENSITIES = (0.6, 1.2, 1.8, 3.0, 4.5, 6.0), (0.6, 1.2, 1.8, 2.4, 3.0)
SU2_FIELDS, XXZ_FIELDS = np.arange(-120.0, 121.0, 30.0).tolist(), (-62.0, -41.0, -21.0, 0.0, 21.0, 41.0, 62.0)
STEP = 4e-4  # between two output times
T, OMEGA, FREQUENCY = STEP * np.arange(2501), np.arange(-600.0, 100.5, 0.5), np.arange(0.0, 901.0)  # axes of the files


# --- Runs ---


def evolve(H: bk.BosonicKondoHamiltonian, start: BosonKet, samples: int, refine: int = 1) -> tuple[dict, dict]:
    """Magnetization and Ramsey amplitude at the output times, and the drift of the conserved spin and energy."""
    stride = refine * math.ceil(STEP * max(5000.0, float(H.lam) / 0.114))  # a stable step for the penalty
    path = bk.evolve_bosonic_kondo(H, start, STEP / stride, stride * (samples - 1), stride=stride)
    metrics = {
        "spin_drift": float(jnp.max(jnp.abs(path.S_tot_z - 1.0))),
        "energy_drift": float(jnp.max(jnp.abs(path.E - path.E[0]))),
    }
    return metrics, {"mz": path.mz, "S": path.S}


class Quench(Config):
    r"""Evolution of the Gaussian state for 1 ms after the excitation of the atom.

    The penalty $\lambda$ keeps the total spin constant. The papers do not give its strength.
    """

    density: float
    penalty: float
    anisotropy: float = 1.0
    field: float = 0.0
    n_modes: int = 160
    n_grid: int = 4800
    refine: int = 1  # divides the time step
    perturbation: float = 0.0  # random displacement of the initial state, relative to its largest component

    def compute(self, run: Run) -> tuple[dict, dict]:
        bath = bk.build_rydberg_bath(self.n_modes, n_grid=self.n_grid)
        H = bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=self.anisotropy, hz=self.field, lam=self.penalty)
        start = bk.initial_state(bath, 1e12 * self.density)
        if self.perturbation:
            d = start.state.Delta_R
            noise = np.random.default_rng(0).standard_normal(d.shape)
            shifted = d + self.perturbation * jnp.max(jnp.abs(d)) * noise
            start = BosonKet(BosonGaussian(shifted, start.state.Gamma_b))
        return evolve(H, start, T.size, self.refine)


class StaticAtoms(Config):
    """Exact average over random positions of infinitely heavy atoms. The lines have a half width of 2 kHz."""

    density: float
    anisotropy: float = 1.0
    n_samples: int = 100_000

    def compute(self, run: Run) -> tuple[dict, dict]:
        bath = bk.build_rydberg_bath(1, n_grid=4800)  # only its potentials are used
        t, omega = STEP * jnp.arange(1251), jnp.arange(-800.0, 101.0)
        key = jax.random.key(9)  # the first three samples, which Fig. 5(b) shows, have different frequencies
        settings = {"gamma": 2.0, "anisotropy": self.anisotropy, "n_samples": self.n_samples}
        mean = bk.static_central_spin_mc(key, bath, 1e12 * self.density, t, omega, **settings)
        metrics = {"mean_omega": float(mean.mean_omega)}
        return metrics, {"mz": mean.mz_mean, "samples": mean.mz_samples, "A": mean.A_omega}


class HeavyAtoms(Config):
    r"""The Gaussian state of infinitely heavy atoms, whose exact magnetization `StaticAtoms` gives.

    Without kinetic energy the atoms stay in their shell around the Rydberg atom, so every shell is one mode. The
    coherent state is the condensate: the numbers of atoms in the shells have independent Poisson distributions.
    """

    density: float
    penalty: float
    n_shells: int = 200

    def compute(self, run: Run) -> tuple[dict, dict]:
        edges = np.linspace(2200.0, 18000.0, self.n_shells + 1)
        V_T, V_S = bk.rb87_potentials(0.5 * (edges[1:] + edges[:-1]))
        atoms = 4.0 * math.pi / 3.0 * np.diff(edges**3) * 1e12 * self.density * bk.BOHR_CM**3
        g = jnp.diag(jnp.asarray(V_T - V_S))
        H = bk.BosonicKondoHamiltonian(jnp.tile(jnp.asarray(0.25 * (3.0 * V_T + V_S)), 2), g, g, g, 0.0, self.penalty)
        start = BosonGaussian.coherent(jnp.concatenate([jnp.zeros(atoms.size), jnp.sqrt(jnp.asarray(atoms))]))
        return evolve(H, BosonKet(start), 751)


FOCK = fock.ProductSpace((fock.SpinFock(1), fock.BosonFock(4, 7, total_cutoff=True)))  # for two spatial modes


def exact_mz(psi: jax.Array) -> jax.Array:
    up, down = jnp.sum(jnp.abs(psi.reshape(2, -1)) ** 2, axis=1)
    return up - down


class TwoModeQuench(Config):
    """Quench of two spatial modes, with the Gaussian state and exactly with at most 7 bosons."""

    def compute(self, run: Run) -> tuple[dict, dict]:
        g = jnp.array([[-0.55, 0.18], [0.18, -0.35]])
        H = bk.BosonicKondoHamiltonian(jnp.array([1.2, 2.3, 1.2, 2.3]), g, g, g, hz=0.4)
        start = BosonKet(BosonGaussian.coherent(jnp.array([0.0, 0.0, 0.60, -0.42])))
        path = bk.evolve_bosonic_kondo(H, start, 0.01, 1200, stride=5)
        psi = jnp.kron(jnp.array([1.0, 0.0]), fock.state_vector(start, FOCK.factors[1], normalize=True))
        exact_H = fock.compile_operator(H.to_operator_sum(), FOCK)
        mz, S = fock.evolve(exact_H, psi, path.t, lambda later: (exact_mz(later), jnp.vdot(psi, later)))
        arrays = {"t": path.t, "mz": path.mz, "S": path.S, "exact_mz": mz, "exact_S": S}
        return {"energy_drift": float(jnp.max(jnp.abs(path.E - path.E[0])))}, arrays


class TwoModeGroundState(Config):
    """Ground state of two spatial modes: the lower one of the two parity sectors, and the exact one."""

    anisotropy: float
    field: float

    def compute(self, run: Run) -> tuple[dict, dict]:
        eps, g = jnp.array([0.40, 1.15, 0.85, 1.60]), jnp.array([[-1.05, 0.22], [0.22, -0.45]])
        g_perp = self.anisotropy * g
        start = BosonGaussian.coherent(jnp.array([0.35, -0.08, 0.25, -0.08]))
        flow = minimizers.ImaginaryTimeFlow(dt=0.06, tol=1e-5, max_steps=12000)
        found = []
        for sector in (1.0, -1.0):
            H = bk.BosonicKondoHamiltonian(eps, g_perp, g_perp, g, self.field, 0.25, sector)
            state = minimizers.minimize(H, start, flow).checked().value
            found.append((float(H.energy(state)), float(H.magnetization(state))))
        # The operator is in the original frame, so it does not depend on the sector.
        E, psi = fock.ground_state(fock.compile_operator(H.to_operator_sum(), FOCK))
        E_gaussian, mz = min(found)
        return {"E": E_gaussian, "exact_E": float(E), "mz": mz, "exact_mz": float(exact_mz(psi))}, {}


# --- Files ---


def penalty(density: float, anisotropy: float = 1.0) -> float:
    r"""Our choice of $\lambda$, which grows with the density like the precession frequency in the papers."""
    return round(400.0 * anisotropy * math.sqrt(density / 0.6), 2)


def quench(density: float, anisotropy: float = 1.0, *, factor: float = 1.0, **settings) -> Quench:
    """A run with `factor` times the usual penalty."""
    strength = factor * penalty(density, anisotropy)
    return Quench(density=density, anisotropy=anisotropy, penalty=strength, **settings)


def absorption(S: np.ndarray) -> np.ndarray:
    return np.asarray(spectra.absorption(S, T, OMEGA, eta=4.0))


def mz_spectrum(mz: np.ndarray) -> np.ndarray:
    """Spectrum of the magnetization in its first 0.2 ms, before its revivals split the line of the precession."""
    early = T < 0.2001
    return np.asarray(bk.magnetization_spectrum(T[early], mz[early], FREQUENCY))


def precession(mz: np.ndarray) -> float:
    """Frequency of the highest line of the magnetization above 80 kHz."""
    positions, heights = spectra.maxima(FREQUENCY, mz_spectrum(mz - mz[T < 0.2001].mean()))
    fast = positions > 80.0
    return positions[fast][np.argmax(heights[fast])] if fast.any() else math.nan


def revivals(S: np.ndarray) -> np.ndarray:
    """Times and heights of the first four revivals of the Ramsey amplitude."""
    found = np.array(spectra.maxima(T, np.abs(S), separation=0.06))
    return np.pad(found, ((0, 0), (0, 4)), constant_values=math.nan)[:, :4]


def bath() -> xr.Dataset:
    """Mean-field potential around the Rydberg atom and its bound states."""
    modes = bk.build_rydberg_bath(160, n_grid=4800)
    near = modes.r_grid < 20000.0
    data = {
        "V_mean": ("r", modes.V_mean[near]),
        "u": (("state", "r"), modes.bound_wavefunctions_mean[near].T),
        "E": ("state", modes.bound_energies_mean),
    }
    return xr.Dataset(data, {"r": modes.r_grid[near]}, {"units": "r in Bohr radii, V_mean and E in kHz"})


def trajectories(runs: Sequence[Run]) -> xr.Dataset:
    """Magnetization, Ramsey amplitude and their spectra along the density or the field."""
    first, last = runs[0].config, runs[-1].config
    axis = "density" if first.density != last.density else "field"
    values = stacked(runs, "density", "field", "penalty", "mz", "S")
    # The dynamics leaves out the two inner bound states of the potential, whose energies depend on its cutoff.
    # The shift of the letter's Fig. 2(a) includes them.
    all_modes = bk.build_rydberg_bath(160, n_grid=4800, drop_inner=0)
    unit = bk.mean_field_ramsey(all_modes, 1e12, T[:1])[1]
    data = {
        "penalty": (axis, values["penalty"]),
        "mean_field_shift": (axis, unit * values["density"] + 0.5 * values["field"]),
        "mz": ((axis, "t"), values["mz"].astype(np.float32)),
        "S": ((axis, "t"), values["S"].astype(np.complex64)),
        "A": ((axis, "omega"), [absorption(S) for S in values["S"]]),
        "mz_spectrum": ((axis, "frequency"), [mz_spectrum(mz) for mz in values["mz"]]),
        "precession": (axis, [precession(mz) for mz in values["mz"]]),
    }
    coords = {axis: values[axis], "t": T, "omega": OMEGA, "frequency": FREQUENCY}
    fixed = {"anisotropy": first.anisotropy, "n_modes": first.n_modes}
    fixed |= {"density": first.density} if axis == "field" else {"field": first.field}
    units = "density in 1e12 cm^-3, t and A in ms, all others in kHz"
    about = "A with the broadening exp(-4 t), mz_spectrum of the first 0.2 ms with a Hann window"
    return xr.Dataset(data, coords, fixed | {"units": units, "spectra": about})


def static_atoms(runs: Sequence[Run]) -> xr.Dataset:
    """Exact spectra and magnetizations of infinitely heavy atoms, and the magnetization for three random positions."""
    values = stacked(runs)
    data = {
        "anisotropy": ("run", values["anisotropy"]),
        "density": ("run", values["density"]),
        "mean_omega": ("run", values["mean_omega"]),
        "A": (("run", "omega"), values["A"].astype(np.float32)),
        "mz": (("run", "t"), values["mz"].astype(np.float32)),
        "samples": (("run", "sample", "t"), values["samples"].astype(np.float32)),
    }
    coords = {"omega": np.arange(-800.0, 101.0), "t": STEP * np.arange(values["mz"].shape[1])}
    return xr.Dataset(data, coords, {"units": "density in 1e12 cm^-3, t in ms, omega in kHz, A in ms"})


def autocorrelation(runs: Sequence[Run]) -> xr.Dataset:
    """Autocorrelation of the spectra, and the distance of their lines, with and without the transverse exchange."""
    values = stacked(runs, "density", "S")
    modes = bk.build_rydberg_bath(160, n_grid=4800)
    A_MF = absorption(bk.mean_field_ramsey(modes, 3e12, T)[0])
    curves = [bk.spectral_autocorrelation(OMEGA, A) for A in (*map(absorption, values["S"]), A_MF)]
    distances = []
    for nu, C in curves:
        positions, heights = spectra.maxima(nu, C)
        near = (positions > 16.0) & (positions < 40.0)
        distances.append(positions[near][np.argmax(heights[near])])
    C = np.array([C[nu <= 105.0] for nu, C in curves])
    data = {
        "C": (("density", "nu"), C[:-1]),
        "omega_s": ("density", distances[:-1]),
        "C_MF": ("nu", C[-1]),
        "omega_b": ((), distances[-1]),
        "A_MF": ("omega", A_MF),
    }
    coords = {"density": values["density"], "nu": nu[nu <= 105.0], "omega": OMEGA}
    return xr.Dataset(data, coords, {"units": "density in 1e12 cm^-3, A_MF in ms, all others in kHz"})


def heavy_atoms(runs: Sequence[Run]) -> xr.Dataset:
    """Magnetization and spectrum of infinitely heavy atoms in the Gaussian state."""
    values, t = stacked(runs), T[:751]
    data = {name: ("run", values[name]) for name in ("density", "penalty", "spin_drift")}
    data["mz"] = ("run", "t"), values["mz"].astype(np.float32)
    data["A"] = ("run", "omega"), [spectra.absorption(S, t, OMEGA, eta=8.0) for S in values["S"]]
    units = "density in 1e12 cm^-3, t and A in ms, penalty and omega in kHz"
    return xr.Dataset(data, {"t": t, "omega": OMEGA}, {"units": units, "spectra": "A with the broadening exp(-8 t)"})


def bases(runs: Sequence[Sequence[Run]]) -> xr.Dataset:
    """Magnetization and Ramsey amplitude of three quenches for different numbers of radial modes."""
    values = stacked(runs, "mz", "S")
    data = {
        "mz": (("quench", "n_modes", "t"), values["mz"].astype(np.float32)),
        "S_abs": (("quench", "n_modes", "t"), np.abs(values["S"]).astype(np.float32)),
        "density": ("quench", [row[0].config.density for row in runs]),
        "anisotropy": ("quench", [row[0].config.anisotropy for row in runs]),
    }
    coords = {"n_modes": [run.config.n_modes for run in runs[0]], "t": T}
    return xr.Dataset(data, coords, {"units": "density in 1e12 cm^-3, t in ms"})


def summary(runs: Sequence[Run]) -> pd.DataFrame:
    """One row per run. `mz_change` is the largest distance of m_z(t) from the run with the usual numerical settings."""
    arrays = {run.config: run.load_arrays() for run in runs}
    rows = []
    for run in runs:
        config, mz, S = run.config, arrays[run.config]["mz"], arrays[run.config]["S"]
        usual = arrays[replace(config, n_modes=160, n_grid=4800, refine=1, perturbation=0.0)]
        times, heights = revivals(S)
        row = run.results()
        del row["mz"], row["S"], row["seconds"]
        row |= {
            "precession": precession(mz),
            "mz_min": mz[T < 0.5001].min(),
            "mz_change": np.abs(mz - usual["mz"]).max(),
            "S_change": np.abs(S - usual["S"]).max(),
        }
        row |= {f"revival_{k + 1}_t": times[k] for k in range(4)} | {f"revival_{k + 1}": heights[k] for k in range(4)}
        rows.append(row)
    return pd.DataFrame(rows).round(12)


def two_modes(run: Run) -> pd.DataFrame:
    values = run.load_arrays()
    return pd.DataFrame({name: np.abs(x) if name in ("S", "exact_S") else x for name, x in values.items()})


def two_modes_ground(runs: Sequence[Run]) -> pd.DataFrame:
    return pd.DataFrame([run.results() for run in runs]).drop(columns="seconds")


def files() -> dict[str, tuple]:
    """The runs of every data file, and the function that makes the file of them."""
    su2_densities = [quench(density) for density in SU2_DENSITIES]
    xxz_densities = [quench(density, XXZ) for density in XXZ_DENSITIES]
    su2_fields = [quench(1.8, field=field) for field in SU2_FIELDS]
    xxz_fields = [quench(0.6, XXZ, field=field) for field in XXZ_FIELDS]
    weak_penalty = [replace(run, penalty=120.0) for run in xxz_fields]
    typical = [quench(0.6, XXZ), quench(1.2, XXZ), quench(1.8)]
    basis = [[replace(run, n_modes=n) for n in (64, 80, 96, 128, 160, 192, 256)] for run in typical]
    finer = ({"n_grid": 9600}, {"refine": 2}, {"perturbation": 1e-12})
    numerical = [replace(run, **change) for run in typical for change in finer]
    # The papers do not give the penalty: other strengths, and one strength for all densities.
    other_penalties = [
        *(quench(density, factor=0.0) for density in SU2_DENSITIES),
        *(quench(1.8, field=field, factor=factor) for factor in (0.25, 0.5) for field in SU2_FIELDS),
        *weak_penalty,
        *(replace(run, penalty=strength) for strength in (400.0, 800.0) for run in (*su2_densities, *xxz_densities)),
    ]
    quenches = [*su2_densities, *su2_fields, *xxz_densities, *xxz_fields]
    quenches += [*sum(basis, []), *numerical, *other_penalties]
    static = [StaticAtoms(density=density) for density in (1.8, 3.0, 6.0)] + [StaticAtoms(density=6.0, anisotropy=XXZ)]
    heavy = [HeavyAtoms(density=density, penalty=penalty(density)) for density in (1.8, 3.0, 6.0)]
    heavy += [HeavyAtoms(density=1.8, penalty=factor * penalty(1.8)) for factor in (0.0, 0.25, 4.0)]
    ground = [TwoModeGroundState(anisotropy=a, field=round(0.2 * k, 1)) for a in (0.0, 1.0, XXZ) for k in range(-5, 8)]
    return {
        "bath.nc": (None, bath),
        "su2_densities.nc": (su2_densities, trajectories),
        "su2_fields.nc": (su2_fields, trajectories),
        "xxz_densities.nc": (xxz_densities, trajectories),
        "xxz_fields.nc": (xxz_fields, trajectories),
        "xxz_fields_weak_penalty.nc": (weak_penalty, trajectories),
        "autocorrelation.nc": (su2_densities[1:], autocorrelation),
        "static_atoms.nc": (static, static_atoms),
        "heavy_atoms.nc": (heavy, heavy_atoms),
        "basis.nc": (basis, bases),
        "quenches.csv": (list(dict.fromkeys(quenches)), summary),
        "two_modes.csv": (TwoModeQuench(), two_modes),
        "two_modes_ground.csv": (ground, two_modes_ground),
    }


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        fig = draw(*(read_data(DATA / source) for source in sources))
        frame(fig)
        # The page has no figure of the heavy atoms yet.
        webp = None if name == "heavy_atoms" else ASSETS / f"repro_{name}.webp"
        plotting.savefig(fig, HERE / f"repro_{name}.pdf", webp=webp, close=True)


def main(options: SweepOptions) -> None:
    make_files(files(), DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
