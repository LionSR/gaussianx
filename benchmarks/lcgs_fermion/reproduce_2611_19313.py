r"""Figures 1–14 of E. Cruz, J. I. Cirac and D. S. Wild, `arXiv:2611.19313`.

Spinless fermions at half filling on a periodic $L \times L$ lattice with the hopping $J = 1$ and the repulsion $V$
between neighbors. $V = 1$ in all figures except 12–14, where $V = 2$.

- Figs. 1 and 2: Slater determinants with a small variance of the energy.
- Figs. 3, 4 and 8–10: superpositions of the determinants along a real-time trajectory.
- Figs. 5, 6 and 11–14: order parameter at finite temperature in mean-field theory and from sampling with
  imaginary-time evolution.
- Fig. 7: the same for $L = 4$, with exact results and with sampling from real-time trajectories.

Run from the repository root (needs `gaussianx[benchmarks]`, and `[quspin]` for the eigenstates with $L = 4$)::

    python benchmarks/lcgs_fermion/reproduce_2611_19313.py --workers 4
    python benchmarks/lcgs_fermion/reproduce_2611_19313.py --stage collect  # `data_2611/` and the figures

`--figures` selects the calculations for some files of `data_2611/`, and `--shard I N` computes one of N parts of them
in a job array. `--stage plot` only draws the figures (`figures_2611.py`).

The sampling stops at $L = 10$ after a few hundred steps. With `--cluster` it reaches $L = 18$ with 20,000 steps in
every chain. These results are only collected if all chains are in equilibrium. `igasampling_equilibration.json`
compares the chains with different starts for every point that has been computed.
"""

import math
import sys
import zlib
from collections.abc import Iterable
from functools import cache, partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from figures_2611 import FIGURES

from gaussianx import fock, plotting, solvers
from gaussianx.ed import to_quspin_hamiltonian
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli, stacked, write_data
from gaussianx.gaussian import fermions
from gaussianx.models.tv_beyond_mf import (
    TVLatticeSpec,
    binder_cumulant,
    build_krylov_gram_matrices,
    igasampling_tv,
    krylov_subspace_dimension,
    minimize_variance,
    orbitals_from_1rdm,
    random_half_filled_slater,
    rgasampling_tv_exact_or_mcmc,
    select_krylov_orbitals,
    solve_krylov_from_matrices,
    tdvp_imag_time_1rdm,
    tdvp_real_time_orbitals,
    thermal_mf_tv,
    tv_energy_and_mf,
    tv_staggered_moments,
    tv_variance_pure,
)
from gaussianx.observable import mcmc
from gaussianx.observable.spectra import first_downward_zero
from gaussianx.observable.thermal import Trace, level_trace, replicate_trace
from gaussianx.vqs import SlaterKet

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_2611"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "cruz_2026_beyond_mf"

SMALL = TVLatticeSpec(4, 4)
SPACE = fock.FermionFock(16, 8)  # Fock space for `SMALL`
ENERGIES = np.linspace(-16.0, 12.0, 400)  # of the local density of states


def plaquette(L: int) -> np.ndarray:
    """Four sites of the subsystem in Figs. 2 and 4."""
    return np.array([0, 1, L, L + 1])


def lowest_determinant(spec: TVLatticeSpec) -> jax.Array:
    """Projector of the determinant of lowest energy, from mean-field theory at a very low temperature."""
    return thermal_mf_tv(spec, 1e3).checked().value


@cache
def cooled_determinant(spec: TVLatticeSpec, seed: int, tau: float) -> jax.Array:
    """Projector of a random determinant after the imaginary time `tau`."""
    U = random_half_filled_slater(spec.n_sites, seed=seed)
    return tdvp_imag_time_1rdm(U @ U.conj().T, spec, tau_final=tau, n_steps=100)[0]


# --- Exact eigenstates for L = 4 ---


@cache
def momentum_sectors() -> list[tuple[Any, np.ndarray, np.ndarray]]:
    """For every total momentum the map to `SPACE`, the energies and the eigenvectors (in columns)."""
    sites = np.arange(16).reshape(4, 4)
    shift_x, shift_y = (np.roll(sites, -1, axis).ravel() for axis in (0, 1))
    sectors = []
    for kx, ky in np.ndindex(4, 4):
        H = to_quspin_hamiltonian(
            SMALL.as_operator_sum(),
            spinful=False,
            n_particles=8,
            blocks={"kx": (shift_x, kx), "ky": (shift_y, ky)},
            dtype=np.complex128,
        )
        sectors.append((H.basis.get_proj(np.complex128, pcon=True), *H.eigh()))
    return sectors


@jax.jit
def plaquette_entropies(states: jax.Array) -> jax.Array:
    """Von Neumann entropies of the `plaquette` for the many-body states in the rows of `states`."""

    def entropy(state):
        return fock.vn_entropy(fock.partial_trace(state, SPACE, tuple(plaquette(4))))

    return jax.lax.map(entropy, states, batch_size=64)


def order_and_entropy(states: np.ndarray) -> np.ndarray:
    r"""$M_2$ (first row) and the entropy of the `plaquette` (second row) for the normalized rows of `states`."""
    m = np.asarray(SPACE.occupations) @ SMALL.signs / 16
    return np.array([np.abs(states) ** 2 @ m**2, plaquette_entropies(states)])


def density_of_states(states: np.ndarray, width: float = 0.4) -> np.ndarray:
    """Local density of states at `ENERGIES`: weights on the eigenstates, broadened by Gaussians."""
    density = np.zeros((len(states), len(ENERGIES)))
    for embedding, levels, vectors in momentum_sectors():
        weights = np.abs(states.conj() @ embedding @ vectors) ** 2
        distance = (ENERGIES - levels[:, None]) / width
        density += weights @ np.exp(-0.5 * distance**2) / (math.sqrt(2 * math.pi) * width)
    return density


class ExactSpectrum(Config):
    r"""Energies, $M_2$ and entropies of the `plaquette` for all eigenstates with $L = 4$."""

    def compute(self, run: Run) -> tuple[dict, dict]:
        energies = np.concatenate([levels for _, levels, _ in momentum_sectors()])
        values = [order_and_entropy((embedding @ vectors).T) for embedding, _, vectors in momentum_sectors()]
        order = np.argsort(energies)
        m2, entropy = np.concatenate(values, axis=1)[:, order]
        return {}, {"evals": energies[order], "m2": m2, "sub_entropy": entropy}


# --- Calculations ---


class MinimumVariance(Config):
    """Determinant of small variance with the energy of a random determinant after the imaginary time `tau`.

    The minimization starts from this determinant and from a copy that is rotated by about 1e-6 (random numbers from
    the seed `noise`), because a start with symmetries can end at a saddle point. The lower variance counts.
    """

    L: int
    seed: int
    tau: float
    noise: int
    max_steps: int = 20_000

    def compute(self, run: Run) -> tuple[dict, dict]:
        spec = TVLatticeSpec(self.L, self.L)
        start = cooled_determinant(spec, self.seed, self.tau)
        noise = np.random.default_rng(self.noise).normal(size=start.shape) * 1e-6
        rotation = jax.scipy.linalg.expm(1j * jnp.asarray(noise + noise.T))
        starts = start, rotation @ start @ rotation.conj().T
        results = [minimize_variance(P, spec, max_steps=self.max_steps) for P in starts]
        best = solvers.lowest(results)
        corner = plaquette(self.L)
        metrics = {
            "E_init": tv_energy_and_mf(start, spec)[0],
            "V_init": tv_variance_pure(start, spec),
            "E": best.aux["energy"],
            "V": best.objective,
            "converged": best.converged,
            "M2": tv_staggered_moments(best.value, spec)[0],
            "S_A": fermions.entropy(fermions.normal_covariance(best.value[corner][:, corner])),
        }
        return metrics, {"P": best.value, "starts": [(r.objective, r.steps, r.converged) for r in results]}


class Krylov(Config, kw_only=True):
    r"""States $|\mu_\Psi\rangle$ of Eq. (10) for real-time trajectories of the lengths `times`.

    They minimize $\langle (H - E)^2 \rangle$, where $E$ is the energy of the initial state, in the span of at most
    `cap` states along the trajectory with the time step `dt`.

    The initial state is a random determinant after the imaginary time `tau`. If `q` is given, it is one of the states
    after the times $0, \tau, ..., 60 \tau$ or the determinant of lowest energy $E_{G0}$, namely the one whose
    $q_E = (E - E_{G0}) / (E_{\max} - E_{G0})$ is closest to `q`. $E_{\max}$ is the energy of the random determinant.
    """

    L: int
    seed: int
    tau: float
    q: float | None = None
    times: tuple[float, ...]
    dt: float
    cap: int

    def start(self, spec: TVLatticeSpec) -> jax.Array:
        if self.q is None:
            return cooled_determinant(spec, self.seed, self.tau)
        states = [cooled_determinant(spec, self.seed, number * self.tau) for number in range(61)]
        states.append(lowest_determinant(spec))
        energies = np.array([tv_energy_and_mf(P, spec)[0] for P in states])
        q = (energies - energies[-1]) / (energies[0] - energies[-1])
        return states[np.argmin(np.abs(q - self.q))]

    def compute(self, run: Run) -> tuple[dict, dict]:
        spec = TVLatticeSpec(self.L, self.L)
        steps = np.array([round(t / self.dt) for t in self.times])
        start = self.start(spec)
        orbitals = orbitals_from_1rdm(start, spec.n_occ)
        trajectory = tdvp_real_time_orbitals(orbitals, spec, dt=self.dt, n_steps=int(max(steps)), sub_steps=2)
        kept, indices = select_krylov_orbitals(trajectory, max_dim=self.cap)
        kept = kept[indices < len(trajectory)]
        moments = build_krylov_gram_matrices(kept, spec, chunk_size=16)
        states = solve_krylov_from_matrices(moments, np.searchsorted(indices, steps, side="right"))
        arrays = {
            "E_start": tv_energy_and_mf(start, spec)[0],
            "E": states.energy,
            "variance": states.variance,
            "dimension": krylov_subspace_dimension(trajectory, steps),
        }
        if self.L == 4:
            basis = jax.lax.map(lambda U: fock.state_vector(SlaterKet(U), SPACE), kept)
            vectors = np.asarray(states.coefficients @ basis)
            arrays |= zip(("M2", "S_A"), order_and_entropy(vectors))
            arrays["density_of_states"] = density_of_states(vectors)
        return {"kept": len(kept)}, arrays


class MeanField(Config):
    """Order parameter in mean-field theory for a list of temperatures."""

    V: float
    L: int
    temperatures: tuple[float, ...]

    def compute(self, run: Run) -> tuple[dict, dict]:
        spec = TVLatticeSpec(self.L, self.L, V=self.V)
        results = [thermal_mf_tv(spec, 1.0 / T).checked() for T in self.temperatures]
        moments = np.array([result.aux["moments"] for result in results])
        solution = {"residual": [r.residual for r in results], "n_iter": [r.steps for r in results]}
        return {}, {"M2": moments[:, 0], "U4": np.asarray(binder_cumulant(moments)), **solution}


class Chains(Config, kw_only=True):
    r"""Markov chains of `igasampling_tv` at one temperature.

    The averages of $m^2$ and $m^4$ over every `block` steps are stored. The first `burn` steps do not enter the
    results. Each `shard` has other random numbers.
    """

    V: float
    L: int
    T: float
    chains: int
    steps: int
    burn: int
    block: int
    shard: int = 0

    def compute(self, run: Run) -> tuple[dict, dict]:
        name = f"2611-V{self.V:g}-L{self.L}-T{self.T:.3f}-s{self.shard}"
        moments, accepted = igasampling_tv(
            TVLatticeSpec(self.L, self.L, V=self.V),
            1.0 / self.T,
            n_chains=self.chains,
            n_blocks=self.steps // self.block,
            block=self.block,
            seed=zlib.crc32(name.encode()) % 2**31,
        )
        return {"accepted": accepted.mean()}, {"moments": moments}


class Subspaces(Config):
    r"""$M_2$ for $L = 4$ from `rgasampling_tv_exact_or_mcmc`, for trajectories of different lengths."""

    temperatures: tuple[float, ...]
    times: tuple[float, ...]
    samples: int

    def compute(self, run: Run) -> tuple[dict, dict]:
        betas = 1.0 / np.array(self.temperatures)
        options = {"t_max_list": self.times, "n_fock_samples": self.samples, "seed": 42}
        return {}, {"M2": rgasampling_tv_exact_or_mcmc(SMALL, betas, **options)}


# --- Parameters of the figures ---

# Temperatures for both values of V: "wide" for Figs. 5 and 12, "crit" for Figs. 6, 11, 13 and 14, and "fine" for the
# crossing points in mean-field theory
MEAN_FIELD = {
    1.0: {
        "wide": (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.64, 0.66, 0.67, 0.68, 0.72, 0.8, 0.9, 1.05, 1.25),
        "crit": tuple(T / 100 for T in range(52, 75)),
        "fine": tuple(T / 1000 for T in range(640, 701)),
    },
    2.0: {
        "wide": (0.5, 0.65, 0.8, 0.95, 1.1, 1.25, 1.4, 1.55, 1.65, 1.72, 1.76, 1.8, 1.9, 2.05),
        "crit": tuple(T / 10_000 for T in range(12_500, 20_001, 375)),
        "fine": tuple(T / 1000 for T in range(1700, 1801)),
    },
}
SAMPLING = {
    1.0: {
        "wide": (0.2, 0.26, 0.32, 0.36, 0.4, 0.45, 0.52, 0.62, 0.78, 1.0, 1.25),
        "crit": (0.28, 0.31, 0.34, 0.36, 0.38, 0.4, 0.43),
    },
    2.0: {
        "wide": (0.5, 0.65, 0.8, 0.9, 0.96, 1.05, 1.15, 1.3, 1.5, 1.75),
        "crit": (0.65, 0.78, 0.88, 0.94, 0.97, 1.0, 1.08, 1.2, 1.35),
    },
}
MEAN_FIELD_SIDES, CROSSING_SIDES = range(4, 20, 2), (16, 18)
LARGEST_RHAT = 1.05  # of chains in equilibrium

# Largest number of states in a superposition for each side
CAPS = {4: 160, 6: 80, 8: 64}
# Lengths of the trajectories in the figures
FIG3_TIMES, INSET_TIMES = (0.8, 2.0, 4.0, 40.0), (0.1, 0.3, 0.8, 1.5, 2.5, 4.0, 6.0, 8.0, 10.0)
FIG4_TIMES = (0.1, 0.5, 2.0, 10.0, 20.0)
FIG8_TIMES = (0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
FIG9_TIMES = (0.1, 0.5, 1.0, 2.0, 4.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
FIG10_TIMES = {6: (0.1, 0.3, 0.5, 1.0, 2.0, 4.0, 10.0, 20.0), 8: (0.1, 0.3, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0)}

FIG7_TEMPERATURES = (0.2, 0.25, 0.33, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.5)
FIG7_CHAINS = [Chains(V=1.0, L=4, T=T, chains=16, steps=560, burn=160, block=10) for T in FIG7_TEMPERATURES]
FIG7_SUBSPACES = Subspaces(FIG7_TEMPERATURES, times=(4.0, 8.0, 16.0, 32.0), samples=200)


def minimizations(L: int) -> list[MinimumVariance]:
    """Starts for Fig. 1, and for $L = 4$ also for Fig. 2."""
    taus = (0.0, 0.08, 0.2, 0.45, 0.9, 1.8, 3.2)
    if L == 4:
        taus = (0.0, 0.05, 0.12, 0.25, 0.45, 0.75, 1.2, 2.0, 3.5)
    first, number = {4: (10, 14), 6: (600, 5), 8: (800, 4), 10: (1000, 3)}[L]
    starts = [(first + 17 * k, tau) for k in range(number) for tau in taus]
    return [MinimumVariance(L, seed, tau, noise=1000 * L + k) for k, (seed, tau) in enumerate(starts)]


def trajectories() -> dict[str, list[Krylov]]:
    """Trajectories for the figures.

    "long" is for Figs. 3 and 9, "many" for Fig. 4, "L4", "L6" and "L8" for Figs. 8 and 10, and "L6_t4" and "L8_t4" for
    Fig. 4(a).
    """
    small = {"L": 4, "dt": 0.05, "cap": CAPS[4]}
    times = tuple(sorted({*FIG3_TIMES, *INSET_TIMES, *FIG9_TIMES}))
    taus = (0.0, 0.04, 0.1, 0.18, 0.3, 0.45, 0.65, 0.95, 1.4, 2.2, 3.5)
    groups = {
        "long": [Krylov(**small, seed=21, tau=0.05, q=q, times=times) for q in (0.8, 0.6, 0.25, 0.06)],
        "many": [Krylov(**small, seed=77 + 17 * k, tau=tau, times=FIG4_TIMES) for k in range(4) for tau in taus],
    }
    for L, dt in ((4, 0.05), (6, 0.04), (8, 0.04)):
        system = {"L": L, "seed": 300 + L, "tau": 0.06, "dt": dt}
        times = tuple(sorted({*FIG8_TIMES, *FIG10_TIMES.get(L, ())}))
        groups[f"L{L}"] = [Krylov(**system, q=q, times=times, cap=CAPS[L]) for q in (0.8, 0.6, 0.2, 0.0)]
        if L > 4:
            energies = np.linspace(0.0, 0.95, 8).tolist()
            groups[f"L{L}_t4"] = [Krylov(**system, q=q, times=(4.0,), cap=32) for q in energies]
    return groups


def shards(V: float, L: int, T: float, window: str, cluster: bool) -> list[Chains]:
    """All chains for a point of Figs. 5, 6, 12 or 14."""
    point = {"V": V, "L": L, "T": T}
    if not cluster:
        steps, burn = (440, 120) if window == "wide" else (580, 160)
        return [Chains(**point, chains=12, steps=steps, burn=burn, block=10)]
    # Up to L = 12 a shard is a task for one CPU core, above for a GPU.
    chains, number = (8, 8 if T in SAMPLING[V]["crit"] else 2) if L <= 12 else (64, 1)
    return [Chains(**point, chains=chains, steps=20_000, burn=10_000, block=100, shard=k) for k in range(number)]


def sampling(cluster: bool) -> dict[str, dict[str, list[list[Chains]]]]:
    """Chains for Figs. 5, 6, 12 and 14: for every window and side a list for each temperature."""
    return {
        f"{window}_V{V:g}": {
            f"L{L}": [shards(V, L, T, window, cluster) for T in temperatures]
            for L in range(4, 20 if cluster else 12, 2)
        }
        for V, windows in SAMPLING.items()
        for window, temperatures in windows.items()
    }


# --- Files of `data_2611/` ---


def exact_arrays(run: Run) -> xr.Dataset:
    return xr.Dataset({name: ("eigenstate", values) for name, values in run.load_arrays().items()})


def minvar_arrays(runs: dict[str, list[Run]]) -> xr.Dataset:
    r"""States of small variance, and for $L = 4$ the weights in Fock space of one with $E \approx -0.5$ and of the
    eigenstate that is closest in energy."""
    out = {}
    for group in runs.values():
        L = group[0].config.L
        spec, state = TVLatticeSpec(L, L), f"state_L{L}"
        names = {"E_init": f"E{L}_init", "V_init": f"V{L}_init", "E": f"E{L}_opt", "V": f"V{L}_opt"}
        names |= {"converged": f"converged{L}", "M2": f"M2_{L}", "S_A": f"SA_{L}"}
        results = stacked(group, *names, "starts")
        out |= {new: (state, results[name]) for name, new in names.items()}
        out[f"starts{L}"] = (state, "start", "start_field"), results["starts"]
        out[f"EG0_{L}"] = tv_energy_and_mf(lowest_determinant(spec), spec)[0]
    run = min(runs["L4"], key=lambda run: abs(run.metrics["E"] + 0.5))
    E, P = run.metrics["E"], run.load_arrays()["P"]
    determinant = fock.state_vector(SlaterKet(orbitals_from_1rdm(P, SMALL.n_occ)), SPACE)
    embedding, levels, vectors = min(momentum_sectors(), key=lambda sector: np.abs(sector[1] - E).min())
    eigenstate = embedding @ vectors[:, np.argmin(np.abs(levels - E))]
    for name, vector in (("g", determinant), ("ed", eigenstate)):
        weights = np.abs(vector) ** 2
        out |= {f"{name}_fock_probs": ("fock", weights), f"{name}_ipr": np.sum(weights**2)}
    return xr.Dataset(out)


def krylov_arrays(runs: dict[str, list[Run]]) -> xr.Dataset:
    r"""States $|\mu_\Psi\rangle$ from all trajectories."""
    results = {name: stacked(group) for name, group in runs.items()}

    def at(name, times):
        return [runs[name][0].config.times.index(t) for t in times]

    long, many = results["long"], results["many"]
    out = {
        "e_grid": ("e_grid", ENERGIES),
        "t_max_ldos": ("t_max_ldos", list(FIG3_TIMES)),
        "t_max_inset": ("t_max_inset", list(INSET_TIMES)),
        "t_f4_list": ("t_f4_list", list(FIG4_TIMES)),
        "t_fig8": ("t_fig8", list(FIG8_TIMES)),
        "t_max_fig9": ("t_max_fig9", list(FIG9_TIMES)),
        "fig3_E0": ("q_fig3", long["E_start"]),
        "fig3_ldos": (("q_fig3", "t_max_ldos", "e_grid"), long["density_of_states"][:, at("long", FIG3_TIMES)]),
        "fig3_var_in": (("q_fig3", "t_max_inset"), long["variance"][:, at("long", INSET_TIMES)]),
        "fig9_var": (("q_fig9", "t_max_fig9"), long["variance"][:3, at("long", FIG9_TIMES)]),
        "fig9_dim": (("q_fig9", "t_max_fig9"), long["dimension"][:3, at("long", FIG9_TIMES)]),
    }
    names = {"f4_E": "E", "f4_Var": "variance", "f4_M2": "M2", "f4_SA": "S_A"}
    out |= {new: (("t_f4_list", "state_fig4"), many[name].T) for new, name in names.items()}
    for L in CAPS:
        spec, group = TVLatticeSpec(L, L), results[f"L{L}"]
        lowest = tv_energy_and_mf(lowest_determinant(spec), spec)[0]
        out[f"var8_L{L}"] = ("q_fig8", "t_fig8"), group["variance"][:, at(f"L{L}", FIG8_TIMES)] / L**2
        if L == 4:
            out["EG0_4"] = lowest
            continue
        axis, chosen = f"t10_L{L}", at(f"L{L}", FIG10_TIMES[L])
        out[axis] = axis, list(FIG10_TIMES[L])
        out[f"var10_L{L}"] = ("q_fig10", axis), group["variance"][:3, chosen]
        out[f"dim10_L{L}"] = ("q_fig10", axis), group["dimension"][:3, chosen]
        out[f"f4_edens_L{L}"] = "q_fig4a", (results[f"L{L}_t4"]["E"][:, 0] - lowest) / L**2
        out[f"f4_vdens_L{L}"] = "q_fig4a", results[f"L{L}_t4"]["variance"][:, 0] / L**2
    return xr.Dataset(out)


def krylov_settings(runs: dict[str, list[Run]]) -> dict[str, Any]:
    """Settings of the trajectories, for the text of the benchmark page."""
    caps = {name: runs[name][0].config.cap for name in ("L4", "L6", "L8")}
    settings = {"caps": ", ".join(map(str, caps.values())), "caps_L6_L8": f"{caps['L6']}, {caps['L8']}"}
    return settings | {"cap_L4": caps["L4"], "t_max_L4": round(max(runs["long"][0].config.times))}


def mean_field_arrays(runs: dict[str, list[Run]]) -> xr.Dataset:
    """Mean-field results on the fine temperature grid."""
    out = {"L": ("L", list(CROSSING_SIDES))}
    for V, group in runs.items():
        out[f"T_{V}"] = f"T_{V}", list(group[0].config.temperatures)
        results = stacked(group, "M2", "U4", "n_iter", "residual")
        out |= {f"{name}_{V}": (("L", f"T_{V}"), values) for name, values in results.items()}
    return xr.Dataset(out)


def blocks(chains: list[Run]) -> np.ndarray:
    r"""Averages of $m^2$ and $m^4$ after the burn-in with the shape (chains, blocks, 2)."""
    return np.concatenate([run.load_arrays()["moments"][:, run.config.burn // run.config.block :] for run in chains])


def order_and_binder(moments: jax.Array) -> jax.Array:
    return jnp.stack([moments[..., 0], binder_cumulant(moments)], axis=-1)


def split_rhat(m2: np.ndarray) -> float:
    r"""Split $\hat R$ of the block averages of $m^2$, which have the shape (chains, blocks)."""
    halves = m2.reshape(len(m2), 2, -1, 1)
    return float(mcmc.split_rhat(halves.mean(axis=2), halves.var(axis=2, ddof=1), halves.shape[2])[0])


def average(chains: list[Run]) -> dict[str, float]:
    r"""$M_2$ and $U_4$ with their standard errors from the scatter of the chains, and the split $\hat R$ of $m^2$."""
    moments = blocks(chains)
    pooled = replicate_trace(Trace(jnp.zeros(len(moments)), moments.mean(axis=1)), statistic=order_and_binder)
    (M2, U4), (M2_error, U4_error) = pooled.trace.moments, pooled.se
    return {"M2": M2, "M2e": M2_error, "U4": U4, "U4e": U4_error, "rhat": split_rhat(moments[..., 0])}


def thermal_arrays(runs: dict[str, Any], largest_rhat: float) -> xr.Dataset:
    r"""Thermal averages from all methods. No split $\hat R$ of the chains may be larger than `largest_rhat`."""
    out = {"L_mc_list": ("L_mc", [points[0][0].config.L for points in runs["sampling"]["wide_V1"].values()])}
    for name, curves in runs["mean_field"].items():
        axis = f"T_mf_{name}"
        out[axis] = axis, list(curves[0].config.temperatures)
        for run in curves:
            results = run.load_arrays()
            out |= {f"mf_{quantity}_{name}_L{run.config.L}": (axis, results[quantity]) for quantity in ("M2", "U4")}
        axis, sides = f"T_mc_{name}", runs["sampling"][name]
        out[axis] = axis, [chains[0].config.T for chains in sides["L4"]]
        for L, points in sides.items():
            results = [average(chains) for chains in points]
            if max(result["rhat"] for result in results) > largest_rhat:
                raise ValueError(f"The chains of {name} with {L} are not in equilibrium at every temperature.")
            out |= {f"mc_{key}_{name}_{L}": (axis, [result[key] for result in results]) for key in results[0]}
    axis = "T_fig7"
    fig7, levels = runs["fig7"], runs["exact"].load_arrays()
    temperatures, times = fig7["mean_field"].config.temperatures, fig7["subspaces"].config.times
    exact = level_trace(levels["evals"], levels["m2"][:, None], 1.0 / np.array(temperatures))
    out |= {
        axis: (axis, list(temperatures)),
        "fig7_ed": (axis, exact.moments[:, 0]),
        "fig7_mf": (axis, fig7["mean_field"].load_arrays()["M2"]),
        "fig7_iga": (axis, [average([run])["M2"] for run in fig7["chains"]]),
        "t_rga_list": ("t_rga", list(times)),
    }
    M2 = fig7["subspaces"].load_arrays()["M2"]
    return xr.Dataset(out | {f"fig7_rga_{t}": (axis, curve) for t, curve in zip(times, M2)})


def equilibration(runs: Iterable[Run]) -> dict[str, dict[str, Any]]:
    """Compare the chains that start from a checkerboard with those from random states, for all points with results."""
    points = {}
    for run in runs:
        if run.complete:
            points.setdefault((run.config.V, run.config.L, run.config.T), []).append(run)
    out = {}
    for (V, L, T), group in sorted(points.items()):
        m2 = blocks(group)[..., 0]
        first = group[0].config
        ordered = np.tile(np.arange(first.chains) < first.chains // 2, len(group))
        texts = (
            f"{means.mean():.4f} ± {means.std(ddof=1) / math.sqrt(means.size):.4f}"
            for means in (m2[ordered].mean(axis=1), m2[~ordered].mean(axis=1))
        )
        out[f"V{V:g}_L{L}_T{T:.3f}_steps{first.steps}"] = {
            "chains": len(m2),
            "sweeps": round(first.steps / L**2, 1),
            **dict(zip(("M2_ordered", "M2_random"), texts)),
            "R_hat": round(split_rhat(m2), 3),
        }
    return out


def crossing(T: np.ndarray, smaller: np.ndarray, larger: np.ndarray, *errors: np.ndarray) -> dict[str, float] | None:
    r"""First temperature where the curve of the larger lattice falls below that of the smaller one, as in the paper.

    With the errors of both curves, `err` is half the distance between the 16th and the 84th percentile over random
    curves within these errors, and `found` is the fraction of them that cross. `None` if the curves do not cross.
    """
    difference = larger - smaller
    T_c = first_downward_zero(T, difference)
    if np.isnan(T_c):
        return None
    result = {"Tc": round(T_c, 4)}
    if errors:
        noise = np.random.default_rng(0).standard_normal((4000, len(T)))
        samples = np.array([first_downward_zero(T, curve) for curve in difference + np.hypot(*errors) * noise])
        low, high = np.nanpercentile(samples, [16, 84])
        result |= {"err": round((high - low) / 2, 4), "found": round(float(np.isfinite(samples).mean()), 3)}
    return result


def crossing_points() -> dict[str, Any]:
    r"""Crossing points of $L^{2 \beta / \nu} M_2$ and $U_4$ for the two largest lattices (Figs. 6, 11, 13 and 14).

    $\beta / \nu$ is 1 in mean-field theory and 1/8 for the Ising model in two dimensions. The curves are those of the
    present files.
    """
    names = "mf_crossing_grid.nc", "canonical_figs5_6_7_11_12_13_14.nc"
    mean_field, thermal = (read_data(DATA / name, as_dict=True) for name in names)
    out = {}
    for V in ("V1", "V2"):
        T = mean_field[f"T_{V}"]
        field = {"L": list(CROSSING_SIDES), "resolution": round(np.max(np.diff(T)), 4)}
        sides = thermal["L_mc_list"][-2:].tolist()
        sampled = {"L": sides}
        for name, quantity, power in (("scaled_M2", "M2", 2.0), ("U4", "U4", 0.0)):
            field[name] = crossing(T, *(L**power * M for L, M in zip(CROSSING_SIDES, mean_field[f"{quantity}_{V}"])))
            values, errors = (
                [L ** (power / 8) * thermal[f"mc_{key}_crit_{V}_L{L}"] for L in sides]
                for key in (quantity, f"{quantity}e")
            )
            sampled[name] = crossing(thermal[f"T_mc_crit_{V}"], *values, *errors)
        rhat = [np.max(thermal.get(f"mc_rhat_crit_{V}_L{L}", np.inf)) for L in sides]
        out[V] = {"mean_field": field, "sampling": sampled | {"converged": bool(max(rhat) <= LARGEST_RHAT)}}
    return out


def files(cluster: bool) -> dict[str, tuple]:
    """For each file of `data_2611/` its calculations and the function that evaluates them."""
    groups = trajectories()
    fine = {f"V{V:g}": [MeanField(V, L, windows["fine"]) for L in CROSSING_SIDES] for V, windows in MEAN_FIELD.items()}
    curves = {
        f"{window}_V{V:g}": [MeanField(V, L, windows[window]) for L in MEAN_FIELD_SIDES]
        for V, windows in MEAN_FIELD.items()
        for window in ("wide", "crit")
    }
    fig7 = {"mean_field": MeanField(1.0, 4, FIG7_TEMPERATURES), "chains": FIG7_CHAINS, "subspaces": FIG7_SUBSPACES}
    thermal = {"exact": ExactSpectrum(), "mean_field": curves, "sampling": sampling(cluster), "fig7": fig7}
    return {
        "ed_4x4_V1.nc": (ExactSpectrum(), exact_arrays),
        "minvar_figs1_2.nc": ({f"L{L}": minimizations(L) for L in (4, 6, 8, 10)}, minvar_arrays),
        "krylov_figs3_4_8_9_10.nc": (groups, krylov_arrays),
        "krylov_settings.json": (groups, krylov_settings),
        "mf_crossing_grid.nc": (fine, mean_field_arrays),
        "canonical_figs5_6_7_11_12_13_14.nc": (
            thermal, partial(thermal_arrays, largest_rhat=LARGEST_RHAT if cluster else math.inf)
        ),
        "crossings.json": (None, crossing_points),
    }


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        pdf, webp = HERE / f"fig_2611_{name}.pdf", ASSETS / f"repro_2611_fig{name}.webp"
        plotting.savefig(
            draw(*(read_data(DATA / source, as_dict=True) for source in sources)), pdf, webp=webp, close=True
        )


class Options(SweepOptions):
    cluster: bool = False  # sampling up to L = 18 with long chains


def main(options: Options) -> None:
    root = options.root or HERE / "runs"
    if options.cluster and options.stage == "collect":
        chains = dict.fromkeys(jax.tree.leaves(sampling(options.cluster)))  # each once
        if checks := equilibration(Run.of(chain, root) for chain in chains):
            write_data(DATA / "igasampling_equilibration.json", checks)
    make_files(files(options.cluster), DATA, options, root=root, plot=plot)


# Options that the benchmark page names
SHORT_FORMS = {
    "--minvar-shard": ["--figures", "minvar_figs1_2", "--shard"],
    "--minvar-collect": ["--stage", "collect"],
    "--krylov-only": ["--figures", "krylov_figs3_4_8_9_10"],
    "--iga-shard": ["--cluster", "--figures", "sampling", "--shard"],
    "--iga-summary": ["--cluster", "--stage", "collect"],
}

if __name__ == "__main__":
    run_cli(Options, main, argv=[part for word in sys.argv[1:] for part in SHORT_FORMS.get(word, [word])])
