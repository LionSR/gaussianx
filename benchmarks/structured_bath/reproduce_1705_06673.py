r"""Quantum emitters in a square photonic lattice: all figures of `arXiv:1705.06673` and `arXiv:1705.06677`.

    python benchmarks/structured_bath/reproduce_1705_06673.py                         # all data files and figures
    python benchmarks/structured_bath/reproduce_1705_06673.py --figures square_pairs  # one data file, then the figures
    python benchmarks/structured_bath/reproduce_1705_06673.py --stage plot            # only the figures

`figures_1705.py` draws the figures from the files in `data/`. Energies are in units of the hopping $J$ of the light and
times in units of $1/J$. The figure numbers are those of the long paper, `1705.06677`, unless the letter is named.
"""

from collections.abc import Callable
from math import exp, sqrt
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

from figures_1705 import FIGURES
from gaussianx import plotting
from gaussianx.experiment import SweepOptions, make_files, read_data, run_cli
from gaussianx.models import structured_bath as sb
from gaussianx.observable import resolvent, spectra

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "gonzalez_tudela_2017_structured_bath"

CHAIN, SQUARE = (512,), (512, 512)  # the papers do not state the sizes of their lattices
SIDES = (256, 512, 1024, 2048)  # Figs. 13 and 14 on square lattices of different size
COUPLINGS = np.array([0.035, 0.04, 0.05, 0.075, 0.1])  # Fig. 14(b), and two weaker couplings


# ---------------------------------------------------------------------------
# Emitters on a finite lattice
# ---------------------------------------------------------------------------


def row(shape: tuple[int, ...], n_emitters: int) -> tuple[np.ndarray, np.ndarray]:
    """Sites and amplitudes of emitters in phase, at the distances (2, 2) on the diagonal through the middle."""
    steps = 2 * np.arange(n_emitters) - (n_emitters - 1)
    return np.array(shape) // 2 + steps[:, None], np.full(n_emitters, n_emitters**-0.5)


def pair(shape: tuple[int, ...], separation: int, parity: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Sites and amplitudes of $(|eg\rangle \pm |ge\rangle)/\sqrt2$, `separation` sites apart along every axis."""
    first = np.array(shape) // 2 - separation // 2
    return np.stack([first, first + separation]), np.array([1, parity]) / sqrt(2)


def tilted_square(shape: tuple[int, ...], n: int, parity: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Sites and amplitudes of $|\Phi_{4,\pm}\rangle$: four emitters `2 n` sites from the middle."""
    corners = 2 * n * np.array([(0, -1), (-1, 0), (0, 1), (1, 0)])
    return np.array(shape) // 2 + corners, np.array([1, parity, 1, parity]) / 2


def population(emitters: sb.EmitterTrajectory) -> jax.Array:
    """Probability to find the emitters in their initial state, after every step."""
    C = emitters.amplitudes
    return jnp.abs(C @ C[0].conj()) ** 2


def compact(field: jax.Array) -> np.ndarray:
    """Modulus in single precision, rounded to about three digits of the largest value, which compresses well."""
    field = np.abs(field)
    unit = 2.0 ** np.floor(np.log2(field.max() / 1000))
    return (unit * np.round(field / unit)).astype(np.float32)


# ---------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------


def contour_parts() -> pd.DataFrame:
    """Weights of the poles and cuts at time zero and decay rates of the unstable poles (Figs. 3, 4, 7 and 9)."""
    chain, square, square_pair = np.linspace(-4, 4, 81), np.linspace(-6, 6, 121), np.linspace(-6, 6, 96)
    # The parts are not defined for an emitter at a band edge.
    chain[np.isclose(np.abs(chain), 2)] += 1e-3
    square[np.isclose(np.abs(square), 4)] += 1e-3
    pairs = [(n, parity) for n in (1, 2) for parity in (1, -1)]
    cases = [("chain", (0, 0), 0, sb.ChainBath(), 0.4, chain)]
    cases += [("chain", (n, 0), p, sb.ChainBath(separation=n, parity=p), 0.4, chain) for n, p in pairs]
    cases += [("square", (0, 0), 0, sb.SquareBath(), 1.0, square)]
    cases += [("square", (1, 0), p, sb.SquareBath(parity=p), 1.0, square_pair) for p in (-1, 1)]
    cases += [("square", (1, 1), p, sb.SquareBath(diagonal=1, parity=p), 1.0, square_pair) for p in (-1, 1)]
    tables = []
    for lattice, (n_x, n_y), parity, bath, g, Delta in cases:
        parts = jax.vmap(resolvent.decompose, (None, 0, None))(bath, Delta, g)
        cuts = jax.vmap(lambda part: part.cuts(0.0))(parts)
        poles, edges = ["LBS", "UPII", "UPIII", "UBS"], ["LBC", "MBC", "UBC"]
        if lattice == "chain":
            poles.remove("UPIII")
            edges.remove("MBC")
        table = {"lattice": lattice, "n_x": n_x, "n_y": n_y, "parity": parity, "g": g, "Delta": Delta}
        table |= dict(zip(poles, np.abs(parts.residues).T, strict=True))
        table["BC"] = np.abs(cuts.sum(axis=1))
        if (lattice, n_x + n_y) not in (("chain", 2), ("square", 2)):  # there each cut alone diverges at time zero
            table |= dict(zip(edges, np.abs(cuts).T, strict=True))
        table |= {f"rate_{poles[band][2:]}": -2 * parts.poles[:, band].imag for band in bath.bands}
        tables.append(pd.DataFrame(table))
    return pd.concat(tables).round(12)


def chain_decay() -> pd.DataFrame:
    """One emitter coupled to a chain (Fig. 2)."""
    table = {}
    for Delta in (-3.0, -2.0, -1.0, 0.0):
        emitter = sb.evolve_emitters(CHAIN, *row(CHAIN, 1), 0.4, detuning=Delta, dt=0.05, n_steps=800)
        table |= {"tJ": emitter.times[::4], f"pop_Delta{Delta:g}": population(emitter)[::4]}
    return pd.DataFrame(table).round(12)


def chain_pairs() -> xr.Dataset:
    """Subradiant pairs on a chain, and the light around the two emitters that are 42 sites apart (Fig. 5)."""

    def evolve(separation, parity, Delta, n_steps):
        state = pair(CHAIN, separation, parity)
        return sb.evolve_emitters(CHAIN, *state, 0.1, detuning=Delta, dt=0.05, n_steps=n_steps)

    # The light at the detuning 0 or -sqrt(2) has the wavelength of 4 or 8 sites.
    near, far = 2 + 8 * np.arange(6), 8 + 8 * np.arange(6)
    centre = [evolve(n, 1, 0.0, 800) for n in near]
    detuned = [evolve(n, -1, -sqrt(2), 1600) for n in far]
    steps, sites = np.arange(0, 801, 4), np.arange(52)
    window = centre[-1].positions[0, 0] + sites
    light = [np.abs(centre[-1].bath(step)[window]) ** 2 for step in steps]
    return xr.Dataset(
        {
            "population_a": (("separation_a", "t_a"), [population(pair)[::4] for pair in centre]),
            "population_c": (("separation_c", "t_c"), [population(pair)[::5] for pair in detuned]),
            "light": (("t_a", "site"), np.float32(light)),
        },
        {"separation_a": near, "separation_c": far, "t_a": 0.05 * steps, "t_c": 0.25 * np.arange(321), "site": sites},
        {"units": "times in 1/J, sites counted from the first emitter", "light": "probabilities, detuning zero"},
    )


def infinite_square(t: np.ndarray, Delta: np.ndarray, g: np.ndarray) -> jax.Array:
    """Population of one emitter in the infinite square lattice, for every detuning and its coupling."""

    def curve(case):
        Delta, g = case
        return jnp.abs(resolvent.decompose(sb.SquareBath(), Delta, g).amplitude(t)) ** 2

    # One after the other: the branch cuts of all cases at once need about a gigabyte.
    return jax.lax.map(curve, (Delta, g))


def square_decay() -> pd.DataFrame:
    """One emitter in the infinite square lattice at eleven detunings (Fig. 2(a) of the letter and Fig. 6(a))."""
    t, Delta = np.linspace(0, 400, 401), np.linspace(-5, 0, 11)
    curves = dict(zip(map("pop_Delta{:g}".format, Delta), infinite_square(t, Delta, np.full(11, 0.1)), strict=True))
    return pd.DataFrame({"tJ": t} | curves).round(12)


def van_hove_decay() -> pd.DataFrame:
    """One emitter at the Van Hove singularity (inset of Fig. 2(a) of the letter, and Fig. 8)."""
    t, g = np.geomspace(0.1, 1e4, 501), np.array([0.1, 0.2, 0.3])
    curves = dict(zip(map("pop_g{:g}".format, g), infinite_square(t, np.zeros(3), g), strict=True))
    return pd.DataFrame({"tJ": t} | curves).map(lambda x: float(f"{x:.9g}"))


def emission() -> xr.Dataset:
    """Light of one emitter at the time 100 in real space and in momentum space (Fig. 2 of the letter and Fig. 6)."""
    # The modulus has the symmetry of the square, and one quadrant is enough.
    middle, quadrant = SQUARE[0] // 2, np.arange(SQUARE[0] // 2 + 1)
    x, y = np.meshgrid(quadrant, quadrant)
    far = x**2 + y**2 >= 20**2
    diagonal = far & (np.abs(x - y) <= np.tan(np.radians(15)) * (x + y))
    copies = np.where((quadrant == 0) | (quadrant == middle), 1, 2)
    detunings, columns = [-3.0, -2.0, -1.0, 0.0], []
    for Delta in detunings:
        emitter = sb.evolve_emitters(SQUARE, *row(SQUARE, 1), 0.1, detuning=Delta, dt=0.2, n_steps=500)
        light = emitter.bath(500)
        waves = jnp.fft.fft2(light, norm="ortho")
        light = light[np.ix_(*2 * [(middle + quadrant) % SQUARE[0]])]
        weight = np.abs(light) ** 2 * copies * copies[:, None]
        share = weight[diagonal].sum() / weight[far].sum()
        columns.append((compact(light), compact(waves[np.ix_(quadrant, quadrant)]), population(emitter)[-1], share))
    names = ("light", "waves", "population", "diagonal_share")
    dims = (("Delta", "x", "y"), ("Delta", "kx", "ky"), "Delta", "Delta")
    values = map(np.stack, zip(*columns, strict=True))
    return xr.Dataset(
        dict(zip(names, zip(dims, values, strict=True), strict=True)),
        {"Delta": detunings, "x": quadrant, "y": quadrant, **{k: np.pi / middle * quadrant for k in ("kx", "ky")}},
        {
            "light": "|C_n| at tJ = 100 against the distance from the emitter, on 512 x 512 sites with g = 0.1 J",
            "diagonal_share": "share of the light within 15 degrees of the diagonals, beyond 20 sites from the emitter",
        },
    )


def square_pairs() -> xr.Dataset:
    """Two emitters on a diagonal at the Van Hove singularity, and the light of those with n = 4 (Fig. 10)."""
    separations, light = [2, 4, 6, 8, 10], []
    curves = np.empty((2, 5, 501))
    for i, parity in enumerate((-1, 1)):
        for j, n in enumerate(separations):
            emitters = sb.evolve_emitters(SQUARE, *pair(SQUARE, n, parity), 0.1, dt=0.2, n_steps=500)
            curves[i, j] = population(emitters)
            if n == 4:
                light.append(compact(emitters.bath(500)))
    return xr.Dataset(
        {"population": (("parity", "n", "t"), curves), "light": (("parity", "x", "y"), np.stack(light))},
        {"parity": [-1, 1], "n": separations, "t": 0.2 * np.arange(501)},
        {"light": "|C_n| at tJ = 100 for n = 4, on 512 x 512 sites with g = 0.1 J"},
    )


def collective_states() -> xr.Dataset:
    """Two emitters at the distance (6, 6) and four on the tilted square with n = 3 (Fig. 3 of the letter)."""
    states = {"2+": pair(SQUARE, 6, 1), "2-": pair(SQUARE, 6, -1)}
    states |= {"4+": tilted_square(SQUARE, 3, 1), "4-": tilted_square(SQUARE, 3, -1)}
    runs = [sb.evolve_emitters(SQUARE, *state, 0.05, dt=0.25, n_steps=800) for state in states.values()]
    return xr.Dataset(
        {
            "population": (("state", "t"), [population(run)[::4] for run in runs]),
            "light": (("state", "x", "y"), np.stack([compact(run.bath(800)) for run in runs])),
        },
        {"state": list(states), "t": np.arange(201.0)},
        {"light": "|C_n| at tJ = 200, on 512 x 512 sites with g = 0.05 J"},
    )


def pole(g: jax.Array, n: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """Unstable pole at zero detuning and its residue, for one emitter or the superradiant pair at an odd (n, n)."""
    return resolvent.unstable_pole(sb.SquareBath() if n is None else sb.SquareBath(diagonal=n, parity=-1), 0.0, g, 1)


def pole_rates() -> pd.DataFrame:
    """Super- and subradiant poles of two emitters at the distance (n, n), relative to one emitter (Fig. 11)."""
    g, n = (x.ravel() for x in np.meshgrid(np.geomspace(5e-4, 1e-1, 8), np.arange(1, 26, 2), indexing="ij"))
    one = jax.vmap(pole)(g)[0]
    bright, bright_residue = jax.vmap(pole)(g, n)
    rate, residue = jax.vmap(sb.subradiant_pole_2d_diagonal)(n, g)
    table = {
        "g": g,
        "n": n,
        "superradiant_rate": bright.imag / one.imag,
        "subradiant_rate": rate / (-2 * one.imag),
        "superradiant_shift": bright.real / one.real,
        "superradiant_loss": 1 - np.abs(bright_residue),
        "subradiant_loss": 1 - residue,
    }
    return pd.DataFrame(table).map(lambda x: float(f"{x:.9g}"))


def subradiant_scaling() -> pd.DataFrame:
    """Subradiant rate of two emitters at the distance (2n, 2n) and its asymptotic form, Eq. (49) (Fig. 12)."""
    distances = np.unique(np.r_[1, 3, 6, 9, 13, 17, 21, 25, np.round(np.geomspace(26, 150, 24))])
    g, n = (x.ravel() for x in np.meshgrid([1e-4, 1e-3, 1e-2, 1e-1], distances, indexing="ij"))
    one = -2 * jax.vmap(pole)(g)[0].imag
    table = {
        "g_over_J": g,
        "two_n": (2 * n).astype(int),
        "gamma_sb_exact_over_Ge": jax.vmap(sb.subradiant_pole_2d_diagonal)((2 * n).astype(int), g)[0] / one,
        "gamma_sb_asymp_over_Ge": sb.subradiant_rate_2d_asymptotic(n, g) / one,
    }
    return pd.DataFrame(table).round(8)


def four_emitters() -> xr.Dataset:
    """The subradiant state of four emitters on lattices of different size, and its light for n = 8 (Fig. 13)."""
    distances, curves, light = np.arange(1, 9), [], []
    for side in SIDES:
        shape = (side, side)
        runs = [
            sb.evolve_emitters(shape, *tilted_square(shape, n, -1), 0.05, dt=0.25, n_steps=4000) for n in distances
        ]
        curves.append([population(run)[::16] for run in runs])
        if side <= SQUARE[0]:
            window = side // 2 + np.arange(-50, 50)
            light.append(compact(runs[-1].bath(4000)[np.ix_(window, window)]))
    return xr.Dataset(
        {"population": (("side", "n", "t"), np.array(curves)), "light": (("light_side", "x", "y"), np.stack(light))},
        {"side": list(SIDES), "light_side": list(SIDES[:2]), "n": distances, "t": 4.0 * np.arange(251)},
        {"light": "|C_n| at tJ = 1000 for n = 8 in the middle of the lattice, with g = 0.05 J"},
    )


def four_emitter_limits() -> pd.DataFrame:
    """Population of the subradiant state at the time 1000: lattice, infinite lattice and limit of Eq. (62)."""
    lattice = read_data(DATA / "four_emitters.nc")["population"].isel(t=-1)
    rows = []
    for n in range(1, 9):
        exact = jnp.abs(sb.evolve_four_emitter_subradiant_exact(n, 0.05, np.array([1000.0]))[0]) ** 2
        limit = sb.four_emitter_subradiant_steady_amplitude(n, 0.05) ** 2
        rows += [(side, n, lattice.sel(side=side, n=n).item(), float(exact), float(limit)) for side in SIDES]
    columns = ["lattice_side", "n", "lattice_t1000", "resolvent_t1000", "eq62_R4_sq"]
    return pd.DataFrame(rows, columns=columns).sort_values(["lattice_side", "n"]).round(8)


def symmetric_state(side: int, n_emitters: int, n_steps: int) -> jax.Array:
    """Population of the symmetric state of a row of emitters for all couplings, at times that are 0.25 apart."""
    shape = (side, side)

    def curve(g):
        return population(sb.evolve_emitters(shape, *row(shape, n_emitters), g, dt=0.25, n_steps=n_steps))

    return jax.vmap(curve)(COUPLINGS)


def many_emitter_decay() -> pd.DataFrame:
    """Populations of the symmetric states of 1 to 15 emitters with the coupling 0.1 (Fig. 14(a))."""
    curves = {f"pop_{n}": symmetric_state(SIDES[-1], n, 200)[-1] for n in range(1, 16)}
    return pd.DataFrame({"tJ": 0.25 * np.arange(201)} | curves).round(12)


def many_emitter_rates() -> pd.DataFrame:
    """Times at which the populations fall to 1/e, and their ratios to that of one emitter (Fig. 14(b))."""
    t, rows = 0.25 * np.arange(1441), []

    def crossing(curves):
        return [spectra.first_downward_zero(t, curve, exp(-1)) for curve in curves]

    infinite = crossing(infinite_square(t, np.zeros(5), COUPLINGS))
    for side in SIDES:
        times = np.array([crossing(symmetric_state(side, n, 1440)) for n in range(1, 16)])
        for g, single, column in zip(COUPLINGS, infinite, times.T, strict=True):
            rows += [(side, g, n + 1, time, column[0] / time, single / time) for n, time in enumerate(column)]
    columns = ["lattice_side", "g_over_J", "N_e", "crossing_time", "rate_ratio", "rate_ratio_contour_single"]
    return pd.DataFrame(rows, columns=columns).round(6)


def bath_loss() -> pd.DataFrame:
    """Decay of the subradiant state of four emitters with n = 1 in a bath with loss (Fig. 15(b))."""
    t, g = np.geomspace(0.01, 1e4, 241), 0.1
    table = {"tJ": t}
    for ratio in (0, 0.01, 0.02, 0.05, 0.1):
        amplitude = sb.evolve_four_emitter_subradiant_exact(1, g, t, kappa=ratio * g)
        table[f"loss_{ratio:g}"] = 1 - jnp.abs(amplitude) ** 2
    return pd.DataFrame(table).map(lambda x: float(f"{x:.6g}"))


FILES: dict[str, tuple[None, Callable]] = {
    "contour_parts.csv": (None, contour_parts),
    "chain_decay.csv": (None, chain_decay),
    "chain_pairs.nc": (None, chain_pairs),
    "square_decay.csv": (None, square_decay),
    "van_hove_decay_2d.csv": (None, van_hove_decay),
    "emission.nc": (None, emission),
    "square_pairs.nc": (None, square_pairs),
    "collective_states.nc": (None, collective_states),
    "pole_rates.csv": (None, pole_rates),
    "two_qe_subradiant_scaling.csv": (None, subradiant_scaling),
    "four_emitters.nc": (None, four_emitters),
    "four_qe_subradiance.csv": (None, four_emitter_limits),
    "many_emitter_decay.csv": (None, many_emitter_decay),
    "many_qe_superradiance.csv": (None, many_emitter_rates),
    "bath_loss.csv": (None, bath_loss),
}


class Options(SweepOptions):
    stage: Literal["run", "collect", "plot"] = "collect"  # everything is fast, and no run is kept


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        fig = draw(*(read_data(DATA / source) for source in sources))
        plotting.savefig(fig, HERE / f"repro_{name}.pdf", webp=ASSETS / f"repro_{name}.webp", close=True)


def main(options: Options) -> None:
    make_files(FILES, DATA, options, plot=plot)


if __name__ == "__main__":
    run_cli(Options, main)
