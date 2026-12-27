r"""Quantum emitters in a topological waveguide: Figs. 2-5 and S2-S5 of `arXiv:1811.04390`.

    python benchmarks/topological_wqed/reproduce_1811_04390.py --workers 8      # the runs of Figs. 3(B) and 4
    python benchmarks/topological_wqed/reproduce_1811_04390.py --stage collect  # the data files and the figures
    python benchmarks/topological_wqed/reproduce_1811_04390.py --stage plot     # only the figures

`figures_1811.py` draws the figures from the files in `data/`, and a name after `--figures` is that of a data file.
`digitize_1811_04390.py` reads the published values. Energies are in units of the hopping $J$ of the photons and times
in units of $1/J$.
"""

from collections.abc import Sequence
from functools import partial
from math import sqrt
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

from figures_1811 import FIGURES
from gaussianx import fock, plotting, solvers
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, records, run_cli, stacked
from gaussianx.models.topological_wqed import SSHBath, dipolar_spin_chain, scattering, ssh_hamiltonian
from gaussianx.observable import resolvent

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "bello_2019_topological_wqed"

OUTER = 0.92 * sqrt(5)  # detuning whose upper bound state falls off as fast as the middle one at zero detuning
WIDTHS = (0.7, 0.5, 0.3, 0.1, 0.05)  # values of |delta| in Fig. 2
ONE_EMITTER = {  # values of alpha and delta of the curves for one emitter in Fig. 5(B)
    "alpha = 0": (0.0, 0.5),
    "alpha = 0.3, delta = 0.5": (0.3, 0.5),
    "alpha = 0.3, delta = -0.5": (0.3, -0.5),
}


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


class Localization(Config):
    r"""Inverse localization length of the bound state of one emitter in disordered waveguides (Fig. 3(B)).

    It is the slope of a straight line through $-\ln\sqrt{|C_{j,a}|^2 + |C_{j,b}|^2}$ in the cells $j$ to the right of
    the emitter, its own included, in which this amplitude is larger than `cutoff`.
    """

    disorder: Literal["bonds", "onsite"]
    detuning: float
    w: float
    n_samples: int = 10_000
    n_cells: int = 51
    cutoff: float = 1e-10

    def compute(self, run: Run) -> tuple[dict, dict]:
        bath, middle = SSHBath(delta=0.5), self.n_cells // 2

        def inverse_length(key):
            noise = self.w * jax.random.uniform(key, 2 * self.n_cells, minval=-0.5, maxval=0.5)
            emitter = (2 * middle, self.detuning, 0.4)
            states = jnp.linalg.eigh(ssh_hamiltonian(bath, self.n_cells, [emitter], **{self.disorder: noise}))[1]
            bound = states[:, jnp.argmax(jnp.abs(states[0]))]
            amplitude = jnp.linalg.norm(bound[1:].reshape(-1, 2)[middle:], axis=1)
            used = amplitude > self.cutoff
            distance = jnp.arange(amplitude.size, dtype=float)
            slope, _ = jnp.polyfit(distance, jnp.log(jnp.where(used, amplitude, 1.0)), 1, w=used.astype(float))
            return -slope, used.sum()

        keys = jax.random.split(jax.random.key(0), self.n_samples)
        lengths, cells = jax.lax.map(inverse_length, keys, batch_size=250)
        return {"mean": float(lengths.mean()), "std": float(lengths.std()), "cells": float(cells.mean())}, {}


class SpinChain(Config):
    r"""Lowest state of twenty emitters for every magnetization, if photons of the gap couple them (Fig. 4).

    The coupling falls off over the length $\xi$, and that of neighbours is the unit of energy. Correlations are those
    of the spin `site`, counted from zero, with itself and with the spins to its right: $C_z = \langle\sigma_z\sigma_z'
    \rangle - \langle\sigma_z\rangle\langle\sigma_z'\rangle$ and $C_x = 2\langle\sigma_-\sigma_+'\rangle$.
    """

    xi: float
    n_cells: int = 10
    site: int = 8

    def compute(self, run: Run) -> tuple[dict, dict]:
        n, site, delta = self.n_cells, self.site, np.tanh(0.5 / self.xi)
        H = dipolar_spin_chain(SSHBath(delta=delta), n, sqrt(1 + delta))
        found = []
        for n_up in range(n, 2 * n + 1):
            space = fock.SpinFock(2 * n, n_up)
            energy, state = fock.ground_state(fock.compile_operator(H, space), tol=1e-10)
            weight, spins = np.asarray(state) ** 2, 1 - 2 * space.digits
            mean = weight @ spins
            along_z = (weight * spins[:, site]) @ spins[:, site:] - mean[site] * mean[site:]
            full = np.zeros(4**n)
            full[space.states] = state
            full = full.reshape(2 * n * (2,))
            # Turning two opposite spins exchanges them, and turning two equal ones leaves the sector.
            exchange = [np.vdot(full, np.flip(full, (site, other))) for other in range(site + 1, 2 * n)]
            found.append((energy, along_z, [1 - mean[site], *exchange]))
        return {}, dict(zip(("energy", "C_z", "C_x"), map(np.stack, zip(*found, strict=True)), strict=True))


XIS = [round(0.05 * i, 2) for i in range(2, 61)]
LOCALIZATION = [
    Localization(disorder=disorder, detuning=detuning, w=round(largest * i / 9, 6), n_samples=10_000 if i else 1)
    for disorder, largest in (("bonds", 1.0), ("onsite", 4.0))
    for detuning in (OUTER, 0.0)
    for i in range(10)
]


# ---------------------------------------------------------------------------
# Main text
# ---------------------------------------------------------------------------


def excitation(delta: float, t: np.ndarray) -> jax.Array:
    """Probability that an emitter in the middle of the gap is excited, for g = 0.4."""
    return jnp.abs(resolvent.decompose(SSHBath(delta=delta), 0.0, 0.4).amplitude(t)) ** 2


def decay() -> pd.DataFrame:
    """One emitter in the middle of gaps of different width (Fig. 2)."""
    t = np.linspace(0, 100, 1001)
    table = {f"pop_delta{delta:g}": excitation(delta, t) for delta in WIDTHS}
    return pd.DataFrame({"tJ": t} | table).round(9)


def bound_states() -> pd.DataFrame:
    """Light around an emitter long after its excitation, without disorder and for one example of it (Fig. 3(A))."""
    bath, g, n, j, rows = SSHBath(delta=0.2), 0.4, 81, np.arange(-8, 9), []
    noise = np.random.default_rng(1811).uniform(-0.25, 0.25, (2, n)).T.ravel()
    for gap, detuning in enumerate((-2.2, 0.0, 2.2)):
        # The light is the photon in the bound state times the overlap of this state with the excited emitter.
        energies, residues = resolvent.bound_states(bath, detuning, g)
        photon = residues[gap] * g * np.stack(bath.greens(energies[gap] + 0j, j, 2 * gap)).real
        rows.append((detuning, "none", energies[gap], photon))
        for disorder in ("bonds", "onsite"):
            H = ssh_hamiltonian(bath, n, [(n - 1, detuning, g)], **{disorder: noise})
            energies, states = np.linalg.eigh(H)
            bound = np.argmax(np.abs(states[0]))
            photon = states[0, bound] * states[1:, bound].reshape(n, 2)[n // 2 + j].T
            rows.append((detuning, disorder, energies[bound], photon))
    tables = [
        pd.DataFrame({"detuning": detuning, "disorder": disorder, "energy": energy, "j": j, "C_a": a, "C_b": b})
        for detuning, disorder, energy, (a, b) in rows
    ]
    return pd.concat(tables).round(12)


def localization(runs: Sequence[Run]) -> pd.DataFrame:
    """Mean and standard deviation of the inverse length, and mean number of cells in the fit (Fig. 3(B))."""
    return pd.DataFrame(records(runs))[["disorder", "detuning", "w", "mean", "std", "cells"]].round(6)


def exact_coupling(x: int, delta: np.ndarray) -> jax.Array:
    r"""Coupling $|J_{12}|J/g^2$ of two emitters in the middle of the gap, for $g = 0.4J$.

    It is half the difference of the energies of their symmetric and antisymmetric bound state.
    """

    def energy(delta, parity):
        return resolvent.bound_states(SSHBath(1.0, delta, x, parity), 0.0, 0.4)[0][1]

    even, odd = (jax.vmap(energy, (0, None))(delta, parity) for parity in (1, -1))
    return jnp.abs(even - odd) / (2 * 0.4**2)


def critical_detunings(delta, x: int, g: float):
    """Detunings at which the symmetric state of two emitters enters the middle gap and the upper one (S19 and S18)."""
    width = 2 * (1 - delta**2)
    middle = (-1) ** x * (2 * delta + g**2 * ((2 * x + 1) * delta - 1) / width)
    return middle, 2 - g**2 * (2 * x + 1 - delta) / width


def dipolar_coupling() -> pd.DataFrame:
    """Exact coupling of two emitters (Fig. 3(C)). For delta > 0 it starts where the two states leave the bands."""
    tables = []
    for x in range(4):
        first, _, _ = solvers.bracketed(lambda delta: critical_detunings(delta, x, 0.4)[0], 0.0, 0.1)
        delta = np.r_[np.linspace(-0.99, -0.01, 50), np.linspace(first + 1e-6, 0.99, 49)]
        tables.append(pd.DataFrame({"x12": x, "delta": delta, "coupling": exact_coupling(x, delta)}))
    return pd.concat(tables).round(9)


def spin_sectors(runs: Sequence[Run]) -> pd.DataFrame:
    """Lowest energy of the twenty emitters for every length and number of excited emitters (Fig. 4(A))."""
    energies = stacked(runs, "energy")["energy"]
    xi, n_up = np.meshgrid(XIS, np.arange(10, 21), indexing="ij")
    return pd.DataFrame({"xi": xi.ravel(), "n_up": n_up.ravel(), "energy": energies.ravel()}).round(9)


def spin_correlations(runs: Sequence[Run]) -> pd.DataFrame:
    """Correlations of the ninth emitter with itself and with those to its right (Fig. 4(B))."""
    tables = []
    for run in runs:
        found = run.results()
        n_up, r = np.meshgrid(np.arange(10, 21), np.arange(12), indexing="ij")
        columns = {"n_up": n_up, "r": r, "C_z": found["C_z"], "C_x": found["C_x"]}
        tables.append(pd.DataFrame({"xi": found["xi"]} | {name: x.ravel() for name, x in columns.items()}))
    return pd.concat(tables).round(9)


def transmitted(delta: float, energy: np.ndarray, detuning: float, coupling, x: int = 0) -> jax.Array:
    """Probability that a photon with this energy in the upper band passes the emitters, for |delta| = 0.5."""
    k = jnp.arccos((energy**2 - 2.5) / 1.5)
    return jnp.abs(scattering(SSHBath(delta=delta, separation=x), k, detuning, coupling)[0]) ** 2


def one_emitter(alpha: float, delta: float, energy: np.ndarray) -> jax.Array:
    """Transmission at an emitter that is coupled to both cavities of a cell."""
    return transmitted(delta, energy, 1.5, [[0.4 * alpha, 0.4 * (1 - alpha)]])


def two_emitters(delta: float, energy: np.ndarray, detuning: float) -> jax.Array:
    """Transmission at two emitters on different sublattices, two cells apart."""
    return transmitted(delta, energy, detuning, 0.1 * jnp.eye(2), 2)


def transmission() -> xr.Dataset:
    """Transmission of a photon at one and at two emitters (Fig. 5(B)).

    The detuning of the two emitters is the energy at which one of their two states does not decay for delta > 0.
    """
    bath = SSHBath(delta=0.5)
    energy = jnp.abs(bath.bloch(np.linspace(0, np.pi, 1001)[1:-1]))
    one = [one_emitter(*settings, energy) for settings in ONE_EMITTER.values()]

    k, _, _ = solvers.bracketed(lambda k: jnp.sin(2 * k - jnp.angle(bath.bloch(k))), 1.2, 1.6)
    detuning = jnp.abs(bath.bloch(k))
    rate = -2 * 0.1**2 * resolvent.retarded(bath, detuning).imag
    x = np.linspace(-2, 2, 801)
    two = [two_emitters(delta, detuning + rate * x, detuning) for delta in (0.5, -0.5)]
    # Shift and decay of the two states of the pair. Between their energies the two scattered waves cancel each other.
    even, odd = (0.1**2 * resolvent.retarded(SSHBath(1.0, -0.5, 2, parity), detuning) for parity in (1, -1))
    transparency = (even.real * odd.imag - odd.real * even.imag) / (odd.imag - even.imag) / rate
    return xr.Dataset(
        {
            "one": (("curve", "energy"), jnp.stack(one)),
            "two": (("delta", "x"), jnp.stack(two)),
            "detuning": detuning,
            "decay_rate": rate,
            "transparency": transparency,
        },
        {
            "curve": list(ONE_EMITTER),
            "energy": energy,
            "delta": [0.5, -0.5],
            "x": x,
        },
        {"x": "energy of the photon minus the detuning of the two emitters, in units of decay_rate"},
    )


def agreement() -> pd.DataFrame:
    """Differences from the published curves, bars and markers of `published.csv`."""
    light, lengths = read_data(DATA / "bound_states.csv"), read_data(DATA / "localization.csv")
    pair = read_data(DATA / "transmission.nc")
    detuning, rate = float(pair["detuning"]), float(pair["decay_rate"])

    def bar(column, detuning, x):
        state = light[(light["disorder"] == "none") & (light["detuning"] == detuning)]
        return np.interp(x, state["j"] + (0.5 if column == "C_b" else 0.0), state[column])

    def length(column, disorder, outer, x):
        case = lengths[(lengths["disorder"] == disorder) & ((lengths["detuning"] > 0) == outer)]
        return np.interp(x, case["w"], case[column])

    curves = {("2", f"delta = {delta}"): partial(excitation, delta) for delta in WIDTHS}
    for value in (2.2, 0.0, -2.2):
        curves |= {("3A", f"{column}, Delta = {value}"): partial(bar, column, value) for column in ("C_a", "C_b")}
    for column in ("mean", "std"):
        for disorder in ("bonds", "onsite"):
            for outer, state in ((True, "outer"), (False, "middle")):
                curves[f"3B, {column}", f"{disorder}, {state}"] = partial(length, column, disorder, outer)
    curves |= {("3C", f"x12 = {x}"): partial(exact_coupling, x) for x in range(4)}
    for name, settings in ONE_EMITTER.items():
        curves["5B, one emitter", name] = lambda x, s=settings: one_emitter(*s, np.clip(1.5 + x, 1 + 1e-9, 2 - 1e-9))
    for delta in (0.5, -0.5):
        curves["5B, two emitters", f"delta = {delta}"] = (
            lambda x, d=delta: two_emitters(d, detuning + rate * x, detuning)
        )

    rows = []
    for (figure, curve), points in read_data(DATA / "published.csv").groupby(["figure", "curve"]):
        difference = np.abs(curves[figure, curve](points["x"].to_numpy()) - points["y"].to_numpy())
        rms = jnp.sqrt(jnp.mean(difference**2))
        rows.append((figure, curve, len(points), float(difference.max()), float(rms)))
    return pd.DataFrame(rows, columns=["figure", "curve", "points", "largest", "rms"]).round(5)


# ---------------------------------------------------------------------------
# Supplementary material
# ---------------------------------------------------------------------------


def contour_parts() -> pd.DataFrame:
    """Weights of the poles and branch cuts at time zero and decay rates for one emitter (Fig. S2)."""
    detuning = np.linspace(-3.475, 3.475, 140)  # none of them at a band edge, where the parts are not defined
    parts = jax.vmap(resolvent.decompose, (None, 0, None))(SSHBath(delta=0.5), detuning, 0.4)
    cuts = jax.vmap(lambda part: part.cuts(0.0))(parts)
    names = ("lower_state", "lower_pole", "middle_state", "upper_pole", "upper_state")
    table = {"detuning": detuning} | dict(zip(names, jnp.abs(parts.residues).T, strict=True))
    table |= {f"cut_{edge + 1}": weight for edge, weight in enumerate(jnp.abs(cuts).T)}
    table |= {"lower_rate": -2 * parts.poles[:, 1].imag, "upper_rate": -2 * parts.poles[:, 3].imag}
    return pd.DataFrame(table).round(9)


def band_edge() -> pd.DataFrame:
    """Decaying part of the excitation of an emitter at the lower band edge (Fig. S3)."""
    t = np.geomspace(10, 1000, 1201)
    parts = resolvent.decompose(SSHBath(delta=0.5), -2.0, 0.2)
    bound = jnp.exp(-1j * t[:, None] * parts.poles[::2]) @ parts.residues[::2]
    table = pd.DataFrame({"tJ": t, "decaying_part": jnp.abs(parts.amplitude(t) - bound) ** 2})
    return table.map(lambda x: float(f"{x:.7g}"))


def pair_states() -> xr.Dataset:
    """Energies of the bound states of two emitters in the same cell with the coupling 0.8 (Fig. S4)."""
    deltas, detuning, g = np.array([-0.5, 0.5]), np.linspace(-4, 4, 641), 0.8

    def energies(delta, parity):
        return jax.vmap(resolvent.bound_states, (None, 0, None))(SSHBath(delta=delta, parity=parity), detuning, g)[0].T

    energy = np.stack([[energies(delta, parity) for parity in (1, -1)] for delta in deltas])
    return xr.Dataset(
        {
            "energy": (("delta", "parity", "gap", "detuning"), energy),
            "critical": (("entered", "delta"), np.stack(critical_detunings(deltas, 0, g))),
        },
        {
            "delta": deltas,
            "parity": [1, -1],
            "gap": ["lower", "middle", "upper"],
            "detuning": detuning,
            "entered": ["middle", "upper"],
        },
    )


def populations(H: jax.Array, n_emitters: int, t: np.ndarray) -> tuple[jax.Array, jax.Array]:
    """Probability to find the excitation in every emitter and in every cavity, if it starts in the first emitter."""
    amplitudes = fock.evolve(H, jnp.zeros(len(H), complex).at[0].set(1.0), t)
    return tuple(jnp.split(jnp.abs(amplitudes) ** 2, [n_emitters], axis=1))


def edge_states() -> xr.Dataset:
    """One and two emitters in short open waveguides, which have edge states for negative delta (Fig. S5)."""
    baths = [SSHBath(delta=delta) for delta in (-0.3, 0.3)]

    def edge(n_cells, site, g):
        """Energy of the upper edge state and its coupling to an emitter at this cavity."""
        energies, states = np.linalg.eigh(ssh_hamiltonian(baths[0], n_cells))
        return energies[n_cells], g * abs(states[site, n_cells])

    t, g, site = np.linspace(0, 2e7, 2001), 0.2, 39
    chains = [ssh_hamiltonian(bath, 40, [(site, 0.0, g)]) for bath in baths]
    one, light = zip(*(populations(H, 1, t) for H in chains), strict=True)
    # The emitter in its bound state exchanges the photon with the edge states. This is the pole of Eq. (S22), whose
    # self-energy is linear at energies this far below those of the bands.
    energy, coupling = edge(40, site, g)
    residue = resolvent.bound_states(baths[0], 0.0, g)[1][1]
    frequency = [jnp.sqrt(energy**2 + 2 * residue * coupling**2), jnp.linalg.eigvalsh(chains[0])[41]]

    t_pair, g, sites = np.linspace(0, 5000, 5001), 0.1, (6, 13)
    chains = [ssh_hamiltonian(bath, 10, [(site, 0.0, g) for site in sites]) for bath in baths]
    two = [populations(H, 2, t_pair)[0] for H in chains]
    energy, coupling = edge(10, sites[0], g)
    even = SSHBath(delta=-0.3, separation=3, parity=1)

    def denominator(z):
        """Of the Green's function of the symmetric state (S26)."""
        return (z - g**2 * even.green(z + 0j, 2).real) * (z + energy) - 2 * coupling**2

    poles = [jnp.abs(solvers.bracketed(denominator, *interval)[0]) for interval in ((0.0, 0.1), (-0.1, 0.0))]
    levels = jnp.linalg.eigvalsh(jnp.stack(chains))
    return xr.Dataset(
        {
            "one": (("delta", "t"), jnp.stack(one)[..., 0]),
            "light": (("delta", "t_light", "site"), jnp.stack(light)[:, 1:].reshape(2, 100, 20, 80).mean(axis=2)),
            "two": (("delta", "t_pair", "emitter"), jnp.stack(two)),
            "frequency": ("method", jnp.stack(frequency)),
            "pair_frequencies": (("method", "pole"), jnp.stack([jnp.stack(poles), levels[0, 11:13]])),
            "pair_coupling": levels[1, 11],
        },
        {
            "delta": [-0.3, 0.3],
            "t": t,
            "t_light": t[1:].reshape(100, 20).mean(axis=1),
            "t_pair": t_pair,
            "method": ["Green's function", "exact"],
        },
        {
            "light": "probability in every cavity, averaged over twenty of the times t",
            "frequency": "of the amplitudes, for delta = -0.3",
            "pair_coupling": "of the two emitters, for delta = 0.3",
        },
    ).astype("float32", keep_attrs=True)


FILES = {
    "decay.csv": (None, decay),
    "bound_states.csv": (None, bound_states),
    "localization.csv": (LOCALIZATION, localization),
    "dipolar_coupling.csv": (None, dipolar_coupling),
    "spin_sectors.csv": ([SpinChain(xi=xi) for xi in XIS], spin_sectors),
    "spin_correlations.csv": ([SpinChain(xi=xi) for xi in (0.1, 1.5, 5.0)], spin_correlations),
    "transmission.nc": (None, transmission),
    "contour_parts.csv": (None, contour_parts),
    "band_edge.csv": (None, band_edge),
    "pair_states.nc": (None, pair_states),
    "edge_states.nc": (None, edge_states),
    "agreement.csv": (None, agreement),
}


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        fig = draw(*(read_data(DATA / source) for source in sources))
        plotting.savefig(fig, HERE / f"repro_1811_{name}.pdf", webp=ASSETS / f"repro_1811_{name}.webp", close=True)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
