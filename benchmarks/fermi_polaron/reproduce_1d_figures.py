r"""Figures of Dolgirev, Qu, Zvonarev, Shi and Demler, `arXiv:2008.02416v5`: an impurity in a one-dimensional Fermi gas.

`gaussianx.models.fermi_polaron` explains the model, whose states are Slater determinants in the frame of the impurity.
Momenta are in units of $k_F$, energies in units of $E_F$ and times in units of $t_F = 1 / E_F$. Run from the
repository root::

    python benchmarks/fermi_polaron/reproduce_1d_figures.py --workers 4        # all runs
    python benchmarks/fermi_polaron/reproduce_1d_figures.py --figures fig2_quench fig5_pairs
    python benchmarks/fermi_polaron/reproduce_1d_figures.py --stage collect    # the data files and the figures

A name after `--figures` is that of a data file in `data_2008/`. `--stage plot` only draws the figures
(`figures_2008.py`). The evolutions of Fig. 3 take hours and are in `ramsey_1d.py`.
"""

import math
from collections.abc import Iterable, Sequence
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from figures_2008 import FIGURES, MASS_MOMENTUM, PROBE_POSITION
from jax import Array
from jax.tree_util import Partial

from gaussianx import plotting
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli
from gaussianx.models import fermi_polaron as fp
from gaussianx.observable import spectra
from gaussianx.vqs import SlaterKet

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_2008"
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/dolgirev_qu_fermi_polaron"
UNITS = {"units": "k_F = E_F = hbar = 1"}
SOLVER = {"tol": 1e-10, "max_steps": 4000}

BRANCH_MOMENTA = {  # of Figs. 1(a) and 4, for either number of fermions
    51: np.linspace(0.0, 2.0, 41),
    101: np.r_[np.linspace(0.0, 0.8, 9), np.linspace(0.85, 1.15, 7), np.linspace(1.2, 2.0, 9)],
}
MOMENTA = np.linspace(0.0, 2.0, 31)  # of the maps in Figs. 1(b) and 9
FREQUENCIES = np.linspace(0.0, 3.0, 601)  # of the cuts in Figs. 1(c, d) and 9, and of the peaks in Fig. 1(e)
DISTANCES = np.linspace(-2.5, 2.5, 101)  # from the impurity, in Fig. 2
# Gaussian widths of the densities of states in the maps and in the cuts. The paper does not give its widths.
MAP_WIDTH, CUT_WIDTH = 0.045, 0.032


# --- Runs ---


def ring(N: int, gamma: float, Q: float = 0.0, cutoff: float = 5.0, M: float = 1.0) -> fp.FermiPolaron1D:
    """Ring of `N` fermions with the momenta |k| <= `cutoff`, the total momentum `Q` and the mass ratio M / m."""
    H = fp.FermiPolaron1D.ring(N, gamma, M=M, lam_mult=cutoff)
    return H.with_Q(Q * H.k_F)


class GroundState(Config):
    """Ground state at Q = 0, or the state that continues it to the momentum `Q`."""

    gamma: float
    N: int = 51
    Q: float = 0.0
    cutoff: float = 5.0
    static: bool = False  # an impurity of infinite mass

    def model(self) -> fp.FermiPolaron1D:
        return ring(self.N, self.gamma, self.Q, self.cutoff, math.inf if self.static else 1.0)

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, Array]]:
        H = self.model()
        _, ground = fp.follow_ground_state([H.with_Q(0.0), H], H.fermi_sea(), **SOLVER)
        metrics = {
            "energy": (ground.objective - H.E_FS) / H.E_F,
            "residue": float(fp.residue(ground.value, H.fermi_sea())),
            "residual": ground.residual,
        }
        return metrics, {"orbitals": ground.value.orbitals}


class Dispersion(Config):
    """Energies of the branch from Q = 0 and, with attraction, of the one from Q = 2, which crosses it near Q = 1."""

    gamma: float
    N: int
    cutoff: float = 10.0

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, Array]]:
        H = ring(self.N, self.gamma, cutoff=self.cutoff)
        rest, Q = fp.ground_state(H, **SOLVER).checked(), BRANCH_MOMENTA[self.N]
        branches = [(0.0, rest.value, Q if self.gamma > 0.0 else Q[Q <= 1.16])]
        if self.gamma < 0.0:
            shifted = SlaterKet(jnp.roll(H.fermi_sea().orbitals, 1, axis=0))  # the Fermi sea at Q = 2
            branches.append((2.0, shifted, Q[Q >= 0.89][::-1]))
        rows = [
            (first, q, (ground.objective - rest.objective) / H.E_F, ground.residual)
            for first, state, momenta in branches
            for q, ground in zip(momenta, follow(H, state, momenta))
        ]
        return {}, dict(zip(("first_Q", "Q", "energy", "residual"), np.array(rows).T))


class Interactions(Config):
    """Energies and effective masses against the interaction, continued from gamma = 0 to both sides."""

    cutoff: float

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, Array]]:
        rows, q = [], MASS_MOMENTUM
        for strengths in (np.linspace(0.0, 10.0, 13), np.linspace(0.0, -10.0, 13)[1:]):
            models = [ring(51, gamma, cutoff=self.cutoff) for gamma in strengths]
            ground = fp.follow_ground_state(models, models[0].fermi_sea(), **SOLVER)
            for gamma, H, rest in zip(strengths, models, ground):
                (moving,) = follow(H, rest.value, [q])
                mass = q**2 * H.E_F / (moving.objective - rest.objective)
                rows.append((gamma, (rest.objective - H.E_FS) / H.E_F, mass, max(rest.residual, moving.residual)))
        return {}, dict(zip(("gamma", "energy", "mass", "residual"), np.array(sorted(rows)).T))


class MovingModes(Config):
    """Collective modes at the total momenta `MOMENTA` for the mass ratio `M`."""

    M: float

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, Array]]:
        H = ring(51, 5.0, M=self.M)
        ground = follow(H, H.fermi_sea(), MOMENTA)
        modes = [collective_modes(H, q, state.value) for q, state in zip(MOMENTA, ground)]
        return {"residual": max(state.residual for state in ground)}, {"modes": np.stack(modes)}


class RestingModes(Config):
    """Collective modes at Q = 0 and at the momentum Q* near k_F at which the impurity is at rest."""

    M: float

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, Array]]:
        H = ring(51, 5.0, M=self.M)
        rest = fp.ground_state(H, **SOLVER).checked()
        Q, turning = fp.find_zero_velocity_momentum(
            H, rest.value, lo_over_kF=0.99, hi_over_kF=1.08, q_tol=1e-6, **SOLVER
        )
        Q_star = Q / H.k_F
        metrics = {
            "Q_star": Q_star,
            "omega_pm": 1.0 - (turning.objective - rest.objective) / H.E_F,  # the plasmon has the energy E_F
            "residual": max(rest.residual, turning.residual),
        }
        modes = {"0": collective_modes(H, 0.0, rest.value), "star": collective_modes(H, Q_star, turning.value)}
        return metrics, modes


class Quench(Config):
    """Evolution for the time `T` from the Fermi sea, or from the ground state with the interaction `gamma_0`."""

    gamma: float
    Q: float
    T: float
    gamma_0: float = 0.0
    N: int = 51
    cutoff: float = 10.0
    dt: float = 0.025

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, Array]]:
        before, H = (ring(self.N, gamma, self.Q, self.cutoff) for gamma in (self.gamma_0, self.gamma))
        start = fp.ground_state(before, **SOLVER).checked().value if self.gamma_0 else H.fermi_sea()
        evolution = fp.evolve_ramsey(
            H, start, self.dt * H.t_F, round(self.T / self.dt), order=2, observer=Partial(observe, H, DISTANCES / H.k_F)
        )
        metrics = {"energy_drift": evolution.energy_drift, "unitarity_error": evolution.unitarity_error}
        n = jnp.sum(jnp.abs(evolution.state.orbitals) ** 2, axis=1)
        return metrics, {"S": evolution.S, "k": H.k[0] / H.k_F, "n": n, **evolution.observed}


def follow(H: fp.FermiPolaron1D, state: SlaterKet, momenta: Iterable[float]) -> list:
    return fp.follow_ground_state([H.with_Q(q * H.k_F) for q in momenta], state, **SOLVER)


def collective_modes(H: fp.FermiPolaron1D, Q: float, state: SlaterKet) -> np.ndarray:
    """Frequencies of the collective modes with the 46 lowest of the 204 empty orbitals."""
    return fp.collective_modes(H.with_Q(Q * H.k_F), state, 46) / H.E_F


def observe(H: fp.FermiPolaron1D, x: Array, state: SlaterKet) -> dict[str, Array]:
    """Correlations of the impurity with the fermions at the distances `x`, and its momentum."""
    return {"G2": fp.pair_correlator_1d(H, state, x), "P": (H.Q - H.momentum(state)[0]) / H.k_F}


# --- Files ---


def dispersions(runs: Sequence[Run]) -> pd.DataFrame:
    """Figs. 1(a) and 4: energies relative to Q = 0, one row for every ground state."""
    table = pd.concat([pd.DataFrame({"N": run.config.N, **run.load_arrays()}) for run in runs])
    return table[["N", "first_Q", "Q", "energy", "residual"]]


def density_of_states(modes: np.ndarray, omega: np.ndarray, width: float) -> np.ndarray:
    return np.asarray(spectra.broadened_dos(modes, omega, width=width))


def peak(nu: np.ndarray) -> float:
    """Frequency omega_kF of the peak at Q*, by its height above the neighborhood."""
    return spectra.extract_dos_peak(FREQUENCIES, nu, w_lo=0.35, w_hi=1.15, half_window=16)


def response(runs: Sequence[tuple[Run, Run]]) -> xr.Dataset:
    """Figs. 1(b-d) and 9: density of states against the momentum, and its cuts at Q = 0 and Q*."""
    omega = np.linspace(0.0, 2.5, 251)
    maps = [[density_of_states(modes, omega, MAP_WIDTH) for modes in run.load_arrays()["modes"]] for run, _ in runs]
    cuts = [[density_of_states(run.load_arrays()[Q], FREQUENCIES, CUT_WIDTH) for Q in ("0", "star")] for _, run in runs]
    data = {
        "nu": (("M", "Q", "omega"), maps),
        "nu_cut": (("M", "cut", "omega_cut"), cuts),
        "omega_kF": ("M", [peak(nu) for _, nu in cuts]),
        "Q_star": ("M", [run.metrics["Q_star"] for _, run in runs]),
        "residual": ("M", [max(run.metrics["residual"] for run in pair) for pair in runs]),
    }
    coords = {"M": [run.config.M for run, _ in runs], "Q": MOMENTA, "omega": omega}
    return xr.Dataset(data, coords | {"cut": ["Q = 0", "Q = Q*"], "omega_cut": FREQUENCIES}, UNITS)


def masses(runs: Sequence[Run]) -> pd.DataFrame:
    """Fig. 1(e): distance of the plasmon and the magnon at Q*, and the frequency of the peak there."""
    return pd.DataFrame([
        {
            "M": run.config.M,
            "omega_pm": run.metrics["omega_pm"],
            "omega_kF": peak(density_of_states(run.load_arrays()["star"], FREQUENCIES, CUT_WIDTH)),
            "Q_star": run.metrics["Q_star"],
            "residual": run.metrics["residual"],
        }
        for run in runs
    ])


def mass_map(runs: Sequence[Run]) -> xr.Dataset:
    """Fig. 10: density of states at Q*."""
    omega = np.linspace(0.0, 1.5, 151)
    nu = [density_of_states(run.load_arrays()["star"], omega, MAP_WIDTH) for run in runs]
    return xr.Dataset({"nu": (("M", "omega"), nu)}, {"M": [run.config.M for run in runs], "omega": omega}, UNITS)


def soft_quench(run: Run) -> xr.Dataset:
    """Fig. 2: change of the correlations, and the size of its Fourier transform at `PROBE_POSITION` about the mean."""
    G2, t = run.load_arrays()["G2"], times(run)
    change = xr.DataArray(G2 - G2[0], {"t": t, "x": DISTANCES}, ("t", "x"))
    cut = change.sel(x=PROBE_POSITION, method="nearest").values
    omega, eta = np.linspace(0.0, 2.0 * math.pi, 401), 0.08
    spectrum = np.abs(spectra.transform(cut - cut.mean(), t, omega, eta=eta))
    data = {"change": change, "spectrum": ("omega", spectrum / spectrum.max(), {"damping": eta})}
    return xr.Dataset(data, {"omega": omega}, UNITS | {"Q": run.config.Q})


def times(run: Run) -> np.ndarray:
    return run.config.dt * np.arange(len(run.load_arrays()["S"]))


def pairs(runs: Sequence[Run]) -> xr.Dataset:
    """Fig. 5: correlations of the impurity with the fermions."""
    x, models = np.linspace(0.0, 2.0 * math.pi, 241), [run.config.model() for run in runs]
    G2 = [fp.pair_correlator_1d(H, orbitals(run), x / H.k_F) for H, run in zip(models, runs)]
    return xr.Dataset({"G2": (("run", "x"), G2)}, settings(runs) | {"x": x}, UNITS)


def momenta(runs: Sequence[Run]) -> xr.Dataset:
    """Fig. 6: momentum distribution of the impurity against k - Q, whose values are the same in all runs."""
    models = [run.config.model() for run in runs]
    k, n = zip(*(fp.momentum_distribution_1d(H, orbitals(run)) for H, run in zip(models, runs)))
    k_minus_Q = k[0] / models[0].k_F - runs[0].config.Q
    data = xr.Dataset({"n": (("run", "k_minus_Q"), np.stack(n))}, settings(runs) | {"k_minus_Q": k_minus_Q}, UNITS)
    return data.sel(k_minus_Q=slice(-4.0, 4.0))


def orbitals(run: Run) -> SlaterKet:
    return SlaterKet(jnp.asarray(run.load_arrays()["orbitals"]))


def settings(runs: Sequence[Run]) -> dict[str, tuple]:
    """Interactions and momenta of the runs, as coordinates of the dimension `run`."""
    return {name: ("run", [getattr(run.config, name) for run in runs]) for name in ("gamma", "Q")}


def flutter(runs: Sequence[Run]) -> xr.Dataset:
    """Fig. 7(a): momentum of the impurity after it enters the Fermi sea."""
    P = [run.load_arrays()["P"] for run in runs]
    return xr.Dataset({"P": (("run", "t"), P)}, settings(runs) | {"t": times(runs[0])}, UNITS)


def gas(runs: Sequence[Run]) -> xr.Dataset:
    r"""Fig. 7(b, c): change of the momentum distribution of the gas times $L / 2\pi$, for $k_F = \pi / 2$."""
    k, N = runs[0].load_arrays()["k"], runs[0].config.N
    change = [(run.load_arrays()["n"] - (np.abs(k) < 1.0)) * N / math.pi for run in runs]
    return xr.Dataset({"change": (("t", "k"), change)}, {"t": [run.config.T for run in runs], "k": k}, UNITS)


def residues(runs: Sequence[Run]) -> pd.DataFrame:
    r"""Fig. 8, left: overlap with the Fermi sea against the length, for $k_F = \pi / 2$."""
    return pd.DataFrame([
        {
            "M": math.inf if run.config.static else 1.0,
            "N": run.config.N,
            "L": run.config.model().L,
            "residue": run.metrics["residue"],
            "residual": run.metrics["residual"],
        }
        for run in runs
    ])


def interactions(runs: Sequence[Run]) -> pd.DataFrame:
    """Fig. 8, right: energy and effective mass at Q = 0 against the interaction."""
    table = pd.concat([pd.DataFrame({"cutoff": run.config.cutoff, **run.load_arrays()}) for run in runs])
    return table[["cutoff", "gamma", "energy", "mass", "residual"]]


def files() -> dict[str, tuple]:
    """Runs of every data file, and the function that makes the file of them."""
    correlated = partial(GroundState, cutoff=15.0)
    return {
        "fig1_dispersion.csv": ([Dispersion(gamma=5.0, N=N) for N in (51, 101)], dispersions),
        "fig1_dos.nc": ([(MovingModes(M=1.0), RestingModes(M=1.0))], response),
        "fig1_masses.csv": ([RestingModes(M=M) for M in np.linspace(0.5, 2.25, 8).tolist()], masses),
        # The paper has Q = 1. The impurity of this ring is at rest at Q* = 1.036, and Q = 1.06 was set by hand.
        "fig2_quench.nc": (Quench(gamma=5.0, gamma_0=6.0, Q=1.06, T=25.0, cutoff=5.0, dt=0.05), soft_quench),
        "fig4_dispersion.csv": ([Dispersion(gamma=-5.0, N=N) for N in (51, 101)], dispersions),
        "fig5_pairs.nc": (
            [correlated(gamma=gamma, Q=Q) for gamma, Q in ((10.0, 0.0), (10.0, 1.0), (-10.0, 0.0))], pairs
        ),
        "fig6_momenta.nc": ([correlated(gamma=gamma, Q=Q) for gamma in (10.0, -10.0) for Q in (0.0, 0.8)], momenta),
        "fig7_impurity.nc": ([Quench(gamma=10.0, Q=Q, T=20.0) for Q in (1.0, 1.25, 1.6)], flutter),
        "fig7_gas.nc": ([Quench(gamma=5.0, Q=1.35, T=T, N=31) for T in (5.0, 25.0)], gas),
        "fig8_residues.csv": (
            [GroundState(gamma=5.0, N=N, static=static) for static in (False, True) for N in (25, 51, 101, 201)],
            residues,
        ),
        "fig8_interactions.csv": ([Interactions(cutoff=cutoff) for cutoff in (5.0, 10.0)], interactions),
        "fig9_dos.nc": ([(MovingModes(M=M), RestingModes(M=M)) for M in (0.5, 2.0)], response),
        "fig10_dos.nc": ([RestingModes(M=M) for M in np.linspace(0.5, 2.0, 21).tolist()], mass_map),
    }


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        pdf, webp = HERE / f"repro_2008_{name}.pdf", ASSETS / f"repro_2008_{name}.webp"
        plotting.savefig(draw(*(read_data(DATA / source) for source in sources)), pdf, webp=webp, close=True)


def main(options: SweepOptions) -> None:
    make_files(files(), DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
