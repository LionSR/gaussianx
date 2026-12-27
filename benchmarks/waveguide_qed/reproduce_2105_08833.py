r"""An emitter in an array of cavities at any light-matter coupling: Figs. 2-7, 9 and 10 of `arXiv:2105.08833`.

    python benchmarks/waveguide_qed/reproduce_2105_08833.py                  # the runs with large photon cutoffs
    python benchmarks/waveguide_qed/reproduce_2105_08833.py --stage collect  # the data files and the figures
    python benchmarks/waveguide_qed/reproduce_2105_08833.py --stage plot     # only the figures

`figures_2105.py` draws the figures from the files in `data/`, and a name after `--figures` is that of a data file.
`digitize_2105_08833.py` reads the published values. Energies are in units of the cavity frequency $\omega_c$, and the
mass of the emitter is one.
"""

from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

from figures_2105 import FIGURES
from gaussianx import fock, plotting, quadrature
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli
from gaussianx.models import waveguide_qed as wq
from gaussianx.transformations import gaussian_convolved_potential

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "ashida_2022_waveguide_qed"

RANKS = (0, *range(5, 40, 5), 39)  # modes in Fig. 2(a, b), counted from the largest value at every coupling
SEPARATIONS = (1.0, 0.6)  # distances d of the wells in the two panels of Fig. 4
COUPLINGS = (0.1, 0.5, 1.0, 5.0, 10.0, 50.0)  # the panels of Fig. 10


class Protocol(NamedTuple):
    """A change of the distance of the wells in Fig. 6, and the truncation that fits its published traces."""

    g: float
    J: float
    v: float
    before: float
    after: float
    n_modes: int
    n_levels: int
    x_max: float
    t_map: float
    t_trace: float


PROTOCOLS = {
    "a": Protocol(1.2, 0.1, 0.5, 0.6, 0.87, 20, 11, 4.2, 200.0, 21.0),
    "b": Protocol(1.3, 0.2, 1.0, 0.9, 2.7, 20, 10, 5.5, 100.0, 50.0),
    "c": Protocol(5.0, 0.1, 1.0, 2.0, 2.5, 10, 20, 5.0, 200.0, 100.0),
}


def scan(fn: Callable, xs: Sequence[float]) -> Any:
    """`fn` at all `xs`, compiled once."""
    return jax.tree.map(np.asarray, jax.jit(partial(jax.lax.map, fn))(jnp.asarray(xs)))


def sectors(array: wq.WaveguideQEDParams, **settings) -> list[wq.WaveguideQEDState]:
    """Even and odd spectrum with the truncation of the paper: at most two photons in the matrix of the displacement."""
    settings = {"truncate": "displacement", "n_grid": 141, "x_max": 3.2} | settings
    return [wq.solve_waveguide_qed_ground(array, parity=parity, **settings) for parity in (0, 1)]


def excitations(states: list[wq.WaveguideQEDState], n: int) -> jax.Array:
    """The `n` lowest excitation energies of both parities together."""
    energies = jnp.sort(jnp.concatenate([state.energies for state in states]))
    return energies[1 : n + 1] - energies[0]


# ---------------------------------------------------------------------------
# Static properties
# ---------------------------------------------------------------------------


def dressed_modes(n_modes: int, g: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Frequencies and displacements of the dressed modes: first the dominant one, then the others in falling order."""
    frame = wq.cavity_array(n_modes, g, 0.2, wq.double_well(0.5, 1.2)).ad_frame()
    return tuple(jnp.r_[x[:1], jnp.sort(x[1:], descending=True)] for x in (frame.omega_dressed, frame.xi))


def modes() -> xr.Dataset:
    """Dressed frequencies and displacements of forty modes (Fig. 2(a, b))."""
    g = np.geomspace(0.1, 30, 301)
    frequency, displacement = scan(lambda g: dressed_modes(40, g), g)
    ranks = list(RANKS)
    return xr.Dataset(
        {"frequency": (("g", "rank"), frequency[:, ranks]), "displacement": (("g", "rank"), displacement[:, ranks])},
        {"g": g, "rank": ranks},
        {"rank": "0 is the dominant mode; the others are sorted from the largest to the smallest value at every g"},
    )


def photons() -> pd.DataFrame:
    """Photons of the two lowest states in the decoupled frame and in the Coulomb gauge (Fig. 2(c))."""

    def numbers(g):
        states = sectors(wq.cavity_array(10, g, 0.2, wq.double_well(0.5, 1.2)), n_levels=14)
        return [state.photon_number_ad for state in states] + [state.mode_occupations.sum() for state in states]

    g = np.geomspace(0.1, 30, 61).round(6)
    names = ("dressed_ground", "dressed_excited", "coulomb_ground", "coulomb_excited")
    return pd.DataFrame({"g": g} | dict(zip(names, scan(numbers, g), strict=True))).round(9)


def spectrum() -> xr.Dataset:
    """The 42 lowest excitations with their parity, and those of the emitter alone (Fig. 3)."""

    def point(g):
        states = sectors(wq.cavity_array(10, g, 0.1, wq.double_well(0.5, 0.87)), n_levels=28)
        energy, last = jnp.stack([state.energies[:43] for state in states]), excitations(states, 42)[-1]
        energy, emitter = energy - energy[0, 0], states[0].matter_energies
        return jnp.where(energy <= last, energy, jnp.nan), emitter[1:] - emitter[0]

    grids = np.geomspace(0.1, 15, 101), np.linspace(1, 1.35, 36), np.linspace(1.75, 2.2, 46)
    g = np.unique(np.concatenate(grids).round(4))
    energy, emitter = scan(point, g)
    variables = {"energy": (("g", "parity", "level"), energy), "emitter": (("g", "emitter_level"), emitter)}
    return xr.Dataset(variables, {"g": g, "parity": [1, -1]}).astype("float32")


def barrier() -> pd.DataFrame:
    """Barrier between the wells of the dressed potential (Fig. 4)."""
    g = np.geomspace(0.01, 30, 241).round(6)
    xi_sq = scan(lambda g: jnp.sum(wq.cavity_array(10, g, 0.1, wq.double_well(0.5, 1.0)).ad_frame().xi ** 2), g)
    heights = {f"d{d:g}": np.asarray(wq.double_well_effective_barrier(0.5, d, xi_sq)[0]) for d in SEPARATIONS}
    return pd.DataFrame({"g": g, "xi_sq": xi_sq} | heights).round(9)


def wells() -> pd.DataFrame:
    """Dressed potentials in the insets of Fig. 4, above their minimum."""
    Q, tables = np.linspace(-1.6, 1.6, 161), []
    for d in SEPARATIONS:
        for g in (0.05, 1.0, 20.0):
            xi_sq = jnp.sum(wq.cavity_array(10, g, 0.1, wq.double_well(0.5, d)).ad_frame().xi ** 2)
            V = gaussian_convolved_potential(lambda q, d=d: 0.5 * (1 - (q / d) ** 2) ** 2, Q, xi_sq)
            tables.append(pd.DataFrame({"d": d, "g": g, "Q": Q, "V": V - V.min()}))
    return pd.concat(tables).round(6)


def two_level() -> pd.DataFrame:
    """First excitation energy, exact and in the models that keep two levels of the emitter (Fig. 5)."""

    def point(g):
        states = sectors(wq.cavity_array(10, g, 0.1, wq.double_well(0.5, 0.87)), n_levels=14)
        models = wq.solve_waveguide_two_level_models(states[0])
        return excitations(states, 1)[0], models.jaynes_cummings, models.rabi, models.coulomb

    g = np.geomspace(0.1, 16, 111).round(6)
    names = ("exact", "rotating_wave", "rabi", "coulomb")
    table = pd.DataFrame({"g": g} | dict(zip(names, scan(point, g), strict=True)))
    return table.map(lambda x: float(f"{x:.8g}"))


def two_emitters() -> pd.DataFrame:
    """Coupling of the momenta of two emitters, and their effective mass (Fig. 7)."""
    r = np.linspace(0, 5, 101)
    table = {"r": r}
    for g in (0.5, 2.0, 5.0):
        coupling, mass = wq.two_emitter_waveguide_parameters(r, g=g, J=0.2)
        table |= {f"coupling_g{g:g}": coupling, f"mass_g{g:g}": mass}
    return pd.DataFrame(table).round(8)


def phase_boundary() -> pd.DataFrame:
    """Inverse barrier below which the junction is localized, for the charging energies 1 and 2 (Fig. 9)."""
    eta = np.arange(1, 81) / 50
    return pd.DataFrame(
        {"eta": eta} | {f"E_C={e_c}": wq.circuit_qed_phase_boundary(eta, e_c=float(e_c)) for e_c in (1, 2)}
    ).round(6)


# ---------------------------------------------------------------------------
# Photon cutoff and dynamics
# ---------------------------------------------------------------------------


class Levels(Config):
    """Seven lowest excitations at the couplings of Fig. 10 for one photon cutoff."""

    n_photons: int
    truncate: wq.Truncation

    def compute(self, run: Run) -> tuple[dict, dict]:
        def point(g):
            array = wq.cavity_array(10, g, 0.2, wq.double_well(0.5, 0.87))
            return excitations(sectors(array, n_levels=10, n_photon_cutoff=self.n_photons, truncate=self.truncate), 7)

        return {}, {"energy": scan(point, COUPLINGS)}


LEVELS = [Levels(n_photons=n, truncate=truncate) for truncate in ("displacement", "hamiltonian") for n in range(5)]


def levels(runs: Sequence[Run]) -> pd.DataFrame:
    """Seven lowest excitations for photon cutoffs of up to four, with both truncations (Fig. 10)."""
    tables = []
    for run in runs:
        energies = pd.DataFrame(run.load_arrays()["energy"], columns=[f"E{i}" for i in range(1, 8)])
        settings = {"truncate": run.config.truncate, "n_photons": run.config.n_photons, "g": COUPLINGS}
        tables.append(pd.concat([pd.DataFrame(settings), energies], axis=1))
    return pd.concat(tables).round(9)


def prepare(
    name: str, *, n_modes: int, n_photons: int, n_levels: int, truncate: wq.Truncation
) -> wq.WaveguideQuench:
    protocol = PROTOCOLS[name]
    before, after = (wq.double_well(protocol.v, d) for d in (protocol.before, protocol.after))
    return wq.waveguide_quench(
        wq.cavity_array(n_modes, protocol.g, protocol.J, after),
        before,
        n_photon_cutoff=n_photons,
        n_levels=n_levels,
        n_grid=161,
        x_max=protocol.x_max,
        truncate=truncate,
    )


def quench(name: str) -> xr.Dataset:
    """Photons in every cavity after the quench, and the weights of the eigenstates (one column of Fig. 6)."""
    protocol = PROTOCOLS[name]
    q = prepare(
        name, n_modes=protocol.n_modes, n_photons=2, n_levels=protocol.n_levels, truncate="displacement"
    )
    t_map, t = np.linspace(0, protocol.t_map, 201), np.linspace(0, protocol.t_trace, 2001)
    energies, weights = fock.spectral_weights(q.hamiltonian, q.psi0)
    energies = energies - energies[0]
    times = np.concatenate([t_map, t])
    n = fock.evolve(q.hamiltonian, q.psi0, times, q.occupations, dense_threshold=q.hamiltonian.dim)
    maps, traces = np.split(n, [t_map.size])
    visible = (weights > 1e-10) & (energies < 1.6)
    return xr.Dataset(
        {
            "photons": (("t_map", "x"), maps),
            "trace": ("t", traces[:, q.x_sites == 0][:, 0]),
            "weight": ("state", jnp.sqrt(weights[visible])),
            "energy": ("state", energies[visible]),
        },
        {"t_map": t_map, "x": q.x_sites, "t": t},
        {"weight": "absolute value of the overlap of the initial state with an eigenstate"},
    ).astype("float32", keep_attrs=True)


class Trace(Config):
    """Photons at the emitter after a quench of Fig. 6, for a larger photon cutoff.

    The array has eleven modes. In the published time windows no light comes back from its ends.
    """

    protocol: Literal["a", "b", "c"]
    n_photons: int
    truncate: wq.Truncation = "hamiltonian"
    n_modes: int = 11
    n_levels: int = 24
    dt: float = 0.05

    def compute(self, run: Run) -> tuple[dict, dict]:
        settings = {"n_modes": self.n_modes, "n_photons": self.n_photons, "n_levels": self.n_levels}
        q = prepare(self.protocol, truncate=self.truncate, **settings)
        t = self.dt * np.arange(round(PROTOCOLS[self.protocol].t_trace / self.dt) + 1)
        n = fock.evolve(q.hamiltonian, q.psi0, t, lambda psi: q.occupations(psi)[self.n_modes - 1], m=16)
        return {"initial_norm": float(q.initial_norm)}, {"trace": n}


TRACES = [
    Trace(protocol=protocol, n_photons=n, truncate=truncate)
    for truncate, largest in (("hamiltonian", (10, 8, 6)), ("displacement", (6, 6, 6)))
    for protocol, last in zip("abc", largest, strict=True)
    for n in range(2, last + 1, 2)
]


def quench_cutoffs(runs: Sequence[Run]) -> xr.Dataset:
    """Photons at the emitter for every photon cutoff."""
    traces = []
    for run in runs:
        trace = run.load_arrays()["trace"]
        traces.append(xr.DataArray(trace, {"t": run.config.dt * np.arange(len(trace))}).round(7).astype("float32"))
    names = ("protocol", "n_photons", "truncate")
    settings = {name: ("run", [getattr(run.config, name) for run in runs]) for name in names}
    return xr.Dataset({"photons": xr.concat(traces, "run", join="outer")}, settings)


# ---------------------------------------------------------------------------
# Comparison with the published figures
# ---------------------------------------------------------------------------


def calculated(figure: str, curve: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Our values at the published positions `x`. Where a panel shows levels, they are those next to `y`."""

    def read(name: str):
        return read_data(DATA / name)

    def curve_on(grid, values, logarithmic=True):
        if logarithmic:
            return np.exp(np.interp(np.log(x), np.log(grid), np.log(values)))
        return np.interp(x, grid, values)

    def next_level(levels: np.ndarray, value: float) -> float:
        return levels[np.nanargmin(np.abs(levels - value))]

    match figure.split(",")[0]:
        case "2a" | "2b":
            data = read("modes.nc").sel(rank=int(curve.split()[1]))
            return curve_on(data["g"], data["frequency" if figure == "2a" else "displacement"])
        case "2c":
            return curve_on(read("photons.csv")["g"], read("photons.csv")[curve])
        case "3a" | "3b":
            levels = read("spectrum.nc")["energy"].interp(g=x).to_numpy().reshape(len(x), -1)
            return np.array([next_level(*pair) for pair in zip(levels, y, strict=True)])
        case "4a" | "4b":
            table = read("barrier.csv")
            return curve_on(table["g"], table["d1" if figure == "4a" else "d0.6"], logarithmic=False)
        case "5a" | "5b":
            table = read("two_level.csv")
            table = table[table[curve] > 0]
            return curve_on(table["g"], table[curve])
        case "6":
            data = read(f"quench_{figure[-1]}.nc")
            if "trace" in figure:  # the published curves show exp(log10(n)) in place of n
                return curve_on(data["t"], data["trace"], logarithmic=False) ** np.log10(np.e)
            energy, weight = data["energy"].to_numpy(), data["weight"].to_numpy()
            distance = (energy - x[:, None]) ** 2 + (0.1 * np.log(weight / y[:, None])) ** 2
            return weight[distance.argmin(axis=1)]
        case "7a" | "7b":
            table = read("two_emitters.csv")
            return curve_on(table["r"], table[("coupling_" if figure == "7a" else "mass_") + curve], logarithmic=False)
        case "9":
            return curve_on(read("phase_boundary.csv")["eta"], read("phase_boundary.csv")["E_C=2"], logarithmic=False)
        case "10":
            table = read("levels.csv").set_index(["truncate", "g", "n_photons"]).loc["displacement"]
            levels = table.loc[float(curve.removeprefix("g = "))]
            return np.array([next_level(np.r_[0, levels.loc[n]], e) for n, e in zip(x, y, strict=True)])
    raise ValueError(figure)


def agreement() -> pd.DataFrame:
    """Differences from the published values, relative ones where the published axis is logarithmic."""
    rows = []
    for (figure, curve), points in read_data(DATA / "published.csv").groupby(["figure", "curve"], sort=False):
        x, y = points["x"].to_numpy(), points["y"].to_numpy()
        relative = figure not in ("4a", "4b", "7a", "9", "10") and "trace" not in figure
        difference = np.abs(calculated(figure, curve, x, y) - y) / (y if relative else 1)
        rows.append((figure, curve, len(x), relative, difference.max(), np.sqrt(np.mean(difference**2))))
    return pd.DataFrame(rows, columns=["figure", "curve", "points", "relative", "largest", "rms"]).round(5)


# ---------------------------------------------------------------------------
# Not in the paper: scattering of one photon, and a continuous bath
# ---------------------------------------------------------------------------


def scattering() -> xr.Dataset:
    """Transmission of a photon in both two-level models, and the linewidth at the band centre."""

    def scatter(g, frequency):
        array = wq.cavity_array(15, g, 0.3, wq.double_well(0.5, 0.87))
        return wq.waveguide_single_photon_scattering(
            wq.solve_waveguide_qed_ground(array, n_photon_cutoff=0, x_max=3.8), frequency
        )

    frequency, g = jnp.linspace(0.71, 1.29, 301), np.array([0.05, 0.35, 0.8])
    g_width = np.geomspace(0.02, 5, 45)
    spectra = scan(lambda g: [model.T for model in scatter(g, frequency)], g)
    widths = scan(lambda g: [model.linewidth[0] for model in scatter(g, jnp.ones(1))], g_width)
    return xr.Dataset(
        {
            "transmission": (("frame", "g", "frequency"), np.stack(spectra)),
            "linewidth": (("frame", "g_width"), np.stack(widths)),
        },
        {"frame": ["decoupled", "Coulomb"], "g": g, "frequency": frequency, "g_width": g_width},
    )


def continuum() -> pd.DataFrame:
    """Displacements of 200 modes of a bath with a linear spectral density, from the frame and optimized."""
    grid, tables = quadrature.QuadratureGrid.gauss_legendre(200, 0.04, 4.0), []
    frequency = jnp.asarray(grid.nodes)
    settings = {"n_levels": 6, "n_grid": 101, "x_max": 3.8}
    for alpha in (0.15, 0.5, 1.2):
        bath = wq.WaveguideQEDParams(
            frequency, jnp.sqrt(alpha * grid.nodes * grid.weights), wq.double_well(0.5, 1.0)
        )
        best = wq.solve_waveguide_polaron(bath, **settings).checked().value
        columns = {
            "frequency": frequency,
            "dressed_frequency": best.frame.omega_dressed,
            "xi_frame": bath.ad_frame().xi,
            "xi_optimized": best.frame.xi,
            "photons": best.mode_occupations,
        }
        tables.append(pd.DataFrame({"alpha": alpha} | columns))
    return pd.concat(tables).map(lambda x: float(f"{x:.7g}"))


FILES = {
    "modes.nc": (None, modes),
    "photons.csv": (None, photons),
    "spectrum.nc": (None, spectrum),
    "barrier.csv": (None, barrier),
    "wells.csv": (None, wells),
    "two_level.csv": (None, two_level),
    "quench_a.nc": (None, lambda: quench("a")),
    "quench_b.nc": (None, lambda: quench("b")),
    "quench_c.nc": (None, lambda: quench("c")),
    "quench_cutoffs.nc": (TRACES, quench_cutoffs),
    "two_emitters.csv": (None, two_emitters),
    "phase_boundary.csv": (None, phase_boundary),
    "levels.csv": (LEVELS, levels),
    "scattering.nc": (None, scattering),
    "continuum.csv": (None, continuum),
    "agreement.csv": (None, agreement),
}


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        fig = draw(*(read_data(DATA / source) for source in sources))
        plotting.savefig(fig, HERE / f"repro_2105_{name}.pdf", webp=ASSETS / f"repro_2105_{name}.webp", close=True)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
