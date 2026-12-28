r"""Differences between the calculated tables and the published figures of `arXiv:1907.04837`.

    python benchmarks/bose_hubbard/compare.py

Writes `agreement.csv` with the number of compared values, the number of values that only the calculation or only the
figure has (`unpaired`), and the median, the root mean square and the maximum of the absolute differences. They are in
the units of the axes, or in powers of ten for the logarithmic axes of Figs. 5 and 7. "Published form" and "exact form"
stand for the two forms of the equations in `pair_modes.py`. Two groups of rows compare calculations with each
other: the modes of the library with the explicit matrices, and the responses of 3 x 3 sites with real space.
"""

from collections.abc import Iterator
from itertools import product
from pathlib import Path
from typing import Literal

import jax
import numpy as np
import pandas as pd
import xarray as xr

from digitize_1907_04837 import BINS, PANELS
from dispersion_and_spectra import CHAIN, CUBE, FORMS, PROBES, SQUARE, ground_state, pair_edges
from gaussianx.experiment import SweepOptions, make_files, read_data, run_cli
from gaussianx.lattice import Lattice
from gaussianx.observable.tangent import linearize, real_chart
from gaussianx.operator import BoseHubbard
from ground_and_gap import energies
from pair_modes import response

HERE = Path(__file__).resolve().parent

Line = tuple[np.ndarray, np.ndarray]
Lines = dict[tuple[int, str, str], Line]  # by figure, panel and curve
Difference = tuple[int, str, np.ndarray]  # figure, quantity and differences

# Below this momentum in units of π, Figs. 2, 3 and 11 show the Bogoliubov dispersion in place of the Goldstone mode.
SMALLEST = 0.045

NAMES = {
    "goldstone": "Goldstone mode",
    "doublon": "doublon mode",
    "pair_min": "lowest pair mode",
    "pair_max": "highest pair mode",
    "bogoliubov": "Bogoliubov dispersion",
    "bog_np_min": "smallest energy of any number of Bogoliubov quasiparticles",
    "bog_2p_min": "smallest energy of two Bogoliubov quasiparticles",
    "bog_2p_max": "largest energy of two Bogoliubov quasiparticles",
    "iterated": "quasiparticle of the iterated theory",
    "iterated_2p_min": "smallest energy of two quasiparticles of the iterated theory",
    "iterated_2p_max": "largest energy of two quasiparticles of the iterated theory",
    "density": "response to the density",
    "lattice": "response to the hopping",
}


def published() -> Lines:
    groups = read_data(HERE / "published_curves.csv").groupby(["figure", "panel", "curve"])
    return {key: (table["x"].to_numpy(), table["y"].to_numpy()) for key, table in groups}


def difference(line: Line, x, y) -> np.ndarray:
    """Difference of a drawn line from calculated points."""
    return np.interp(x, *line, left=np.nan, right=np.nan) - np.asarray(y)


def in_either(calculated, drawn) -> np.ndarray:
    """Differences of two arrays with gaps, without the places that are empty in both."""
    calculated, drawn = np.asarray(calculated), np.asarray(drawn)
    return (calculated - drawn)[np.isfinite(calculated) | np.isfinite(drawn)]


def logarithm(name: str) -> xr.Dataset:
    values = read_data(HERE / name)
    return np.log10(values.where(values > 0))


def energies_of_ground_states(lines: Lines) -> Iterator[Difference]:
    symbols = read_data(HERE / "fig1_symbols.csv")
    for U in (1, 20):
        panel, table = f"U={U}", symbols.query("U == @U")
        for name, curve, column in (
            ("coherent state", "coherent", "E_coh_per_site"),
            ("Bogoliubov theory", "bogoliubov", "E_bog_per_site"),
        ):
            mu, energy = lines[1, panel, curve]
            yield 1, f"{name}, {panel}", energies(product([float(U)], mu))[column] - energy
        crosses, circles = lines[1, panel, "gaussian"][1], lines[1, panel, "dmrg"][1]
        yield 1, f"crosses, {panel}, from the Gaussian state", table["E_g_per_site"] - crosses
        if U == 1:
            yield 1, f"crosses, {panel}, from DMRG", table["E_dmrg_per_site"] - crosses
        yield 1, f"circles, {panel}, from DMRG", table["E_dmrg_per_site"] - circles
        yield 1, f"circles, {panel}, from DMRG for 100 sites", table["E_dmrg_100_sites"] - circles
    center = symbols.query("U == 1 and mu == 4.05")
    yield 1, "cross in the inset, from the Gaussian state", center["E_g_per_site"] - lines[1, "inset", "gaussian"][1]
    yield 1, "circle in the inset, from DMRG", center["E_dmrg_per_site"] - lines[1, "inset", "dmrg"][1]


def dispersions(lines: Lines) -> Iterator[Difference]:
    modes, library = read_data(HERE / "fig2_3_modes.csv"), read_data(HERE / "fig2_dispersion.csv")
    form = modes[modes["form"] == "published"]
    for name, table, column, label in (
        *((name, form, name, NAMES[name]) for name in ("goldstone", "doublon", "pair_min", "pair_max")),
        ("pair_max", library, "continuum_max", "largest energy of two quasiparticles without their interaction"),
        ("bogoliubov", library, "E_c_k", NAMES["bogoliubov"]),
    ):
        parts = []
        for panel, (shape, U) in zip(PANELS, product((CHAIN, SQUARE, CUBE), (0.1, 1)), strict=True):
            rows = table[(table["dim"] == len(shape)) & (table["U"] == U)]
            if name == "goldstone":
                rows = rows[2 * rows["kx"] / shape[0] > SMALLEST]
            parts.append(difference(lines[2, panel, name], 2 * rows["kx"] / shape[0], rows[column]))
        yield 2, label, np.concatenate(parts)
    both = modes[modes["form"] == "exact"].merge(library, on=["dim", "U", "kx"])
    explicit, found = both[["goldstone", "doublon"]].to_numpy(), both[["omega_G", "omega_D"]].to_numpy()
    yield 2, "isolated modes of the library from those of the explicit matrices", found - explicit


def merging(lines: Lines) -> Iterator[Difference]:
    modes, edges = read_data(HERE / "fig2_3_modes.csv").query("U == 0.01"), read_data(HERE / "fig3_bogoliubov.csv")
    x, energy = 2 * edges["kx"] / 501, edges["E_c_k"].to_numpy()
    for form in FORMS:
        table = modes[modes["form"] == form].reset_index(drop=True)
        for name, panel, zero in (
            ("goldstone", "difference", energy),
            ("pair_min", "difference", energy),
            ("pair_max", "Gaussian", 0),
            ("doublon", "Gaussian", 0),
        ):
            found = difference(lines[3, panel, name], x, table[name] - zero)
            yield 3, f"{NAMES[name]}, {form} form", found[x > SMALLEST] if name == "goldstone" else found
    for name in ("bog_2p_min", "bog_np_min"):
        yield 3, NAMES[name], difference(lines[3, "difference", name], x, edges[name] - energy)
    yield 3, NAMES["bog_2p_max"], difference(lines[3, "Bogoliubov", "bog_2p_max"], x, edges["bog_2p_max"])


def gaps(lines: Lines) -> Iterator[Difference]:
    table = read_data(HERE / "fig4_equal_norms.csv")
    drawn = np.concatenate([lines[4, f"{dim}D", f"{L}"][1] for (dim, L), _ in table.groupby(["dim", "L"], sort=False)])
    yield 4, "gap, published form", table["equal_norms_over_U"] - drawn
    yield 4, "gap, exact form", table["omega1_over_U"] - drawn
    ends = read_data(HERE / "fig4_higgs.csv").query("N in (1001, 10201)").groupby("dim")["asymptote"].first()
    yield 4, "asymptote", np.array([ends[dim] - lines[4, f"{dim}D", "asymptote"][1] for dim in (1, 2)])


def spectral_functions(lines: Lines) -> Iterator[Difference]:
    """Maps and sections. The exact density response vanishes at K = 0, so the first column of its maps is left out."""
    maps, ours = read_data(HERE / "published_maps.nc"), logarithm("fig5_maps.nc")
    for probe, form in product(PROBES, FORMS):
        pixels, sections, first = [], [], 1 if (probe, form) == ("density", "exact") else 0
        for dim, (width, number) in BINS.items():
            momentum = f"K_{dim}d"
            calculated, drawn = ours[f"Z_{dim}d"].sel(probe=probe, form=form), maps[f"log10_Z_{dim}d"].sel(probe=probe)
            pixels.append(in_either(calculated[..., first:], drawn[..., first:]))
            for (figure, panel, K), (omega, value) in lines.items():
                if (figure, panel) == (5, f"{probe} {dim}D"):
                    section, bins = calculated.sel({"U": 0.1, momentum: int(K)}), np.rint(omega / width).astype(int) - 1
                    value = np.where(value > -14, value, np.nan)[bins < number]  # empty bins are drawn at -15
                    sections.append(in_either(section[bins[bins < number]], value))
        yield 5, f"{NAMES[probe]}, maps, {form} form", np.concatenate(pixels)
        yield 5, f"{NAMES[probe]}, sections, {form} form", np.concatenate(sections)


def small_torus(_: Lines) -> Iterator[Difference]:
    """Responses of 3 x 3 sites for the momentum indices 0 and 1, compared with the equations of motion in real space.

    The unit is the largest value of the response.
    """
    U, lattice = 1.0, Lattice.rectangular((3, 3))
    state = ground_state((3, 3), U)
    real = state.to_real_space()
    linear, (x0, restore) = linearize(BoseHubbard.from_lattice(lattice, U=U), real), real_chart(real)
    z = np.array([0.4 + 0.15j, 1.7 + 0.2j, 4.2 + 0.25j, 7.5 + 0.3j])

    def in_real_space(probe: str, K: int) -> np.ndarray:
        cosine, bonds = np.cos(2 * np.pi * K * lattice.positions[:, 0] / 3), np.zeros((9, 9))
        bonds[lattice.sources, lattice.targets] = cosine[lattice.sources]
        operator = BoseHubbard(np.diag(cosine) if probe == "density" else bonds + bonds.T, 0.0)
        gradient = linear.basis.T @ jax.grad(lambda x: operator.energy(restore(x)))(x0)
        return np.asarray(linear.susceptibility(gradient, gradient, z))

    def from_modes(probe: str, K: int, form: str) -> np.ndarray:
        modes = response(state, U, K, published=form == "published")
        found = np.isfinite(modes.omega)
        omega, weight = modes.omega[found], getattr(modes, probe)[found]
        return (1 / (z[:, None] - omega) - 1 / (z[:, None] + omega)) @ weight * (2 if K == 0 else 1)

    for probe in PROBES:
        expected = np.array([in_real_space(probe, K) for K in (0, 1)])
        for form in FORMS:
            found = np.array([from_modes(probe, K, form) for K in (0, 1)])
            yield 5, f"{NAMES[probe]}, 3 x 3 sites, {form} form", (found - expected) / np.abs(expected).max()


def zero_momentum(lines: Lines) -> Iterator[Difference]:
    table = read_data(HERE / "fig6_zero_momentum.csv")
    for probe, powers in (("density", (5, 7, 9)), ("lattice", (-2, -3, -4))):
        for form in FORMS:
            parts = []
            for dim, power in zip((1, 2, 3), powers, strict=True):
                rows, (omega, value) = table.query("dim == @dim"), lines[6, f"{dim}D", probe]
                bins = np.rint(omega / rows["omega"].iloc[0]).astype(int) - 1
                parts.append(10.0**power * rows[f"{probe}_{form}"].to_numpy()[bins] - value)
            yield 6, f"{NAMES[probe]}, {form} form", np.concatenate(parts)


def merged_modes(lines: Lines) -> Iterator[Difference]:
    table = read_data(HERE / "fig7_modes.csv")
    for form in FORMS:
        parts = []
        for K, kind in product((1, 29, 59, 89), ("", " isolated")):
            modes, (omega, value) = table.query("form == @form and K == @K"), lines[7, "modes", f"{K}{kind}"]
            nearest = np.abs(omega[:, None] - modes["omega"].to_numpy()).argmin(axis=1)
            weights = np.log10(modes["lattice"].to_numpy()[nearest])
            parts.append((weights - value)[value > -4.9])  # the lines begin and end on the lower axis
        yield 7, f"{NAMES['lattice']}, {form} form", np.concatenate(parts)
    drawn = read_data(HERE / "published_maps.nc")["log10_Z_fig7"]
    yield 7, "inset, published form", in_either(logarithm("fig7_8_insets.nc")["weight_fig7"], drawn)


def overlaps(lines: Lines) -> Iterator[Difference]:
    table = read_data(HERE / "fig8_overlaps.csv")
    yield 8, "overlap", np.concatenate([table[f"K{K}"] - lines[8, "overlap", f"{K}"][1] for K in (79, 119, 139, 199)])
    drawn = read_data(HERE / "published_maps.nc")["log10_Z_fig8"]
    yield 8, "inset, published form", in_either(logarithm("fig7_8_insets.nc")["Z_fig8"], drawn)


def bogoliubov_edges(lines: Lines) -> Iterator[Difference]:
    table = read_data(HERE / "fig9_bogoliubov.csv").rename(columns={"E_c_k": "bogoliubov"})
    for name in ("bogoliubov", "bog_np_min", "bog_2p_min", "bog_2p_max"):
        yield 9, NAMES[name], difference(lines[9, "edges", name], 2 * table["kx"] / 501, table[name])


def iterated_bogoliubov(lines: Lines) -> Iterator[Difference]:
    modes = read_data(HERE / "fig2_3_modes.csv").query("dim == 1 and U == 1 and form == 'published'")
    for name in ("goldstone", "doublon", "pair_min", "pair_max"):
        rows = modes[2 * modes["kx"] / 501 > SMALLEST] if name == "goldstone" else modes
        yield 11, NAMES[name], difference(lines[11, "edges", name], 2 * rows["kx"] / 501, rows[name])
    table = read_data(HERE / "fig11_iterated_bogoliubov.csv")
    columns = {"iterated": "E_g_1p", "iterated_2p_min": "ibog_2p_min", "iterated_2p_max": "ibog_2p_max"}
    for name, column in columns.items():
        yield 11, NAMES[name], difference(lines[11, "edges", name], 2 * table["kx"] / 501, table[column])
    # The lines of the iterated theory agree with a chain of 101 sites, if its momenta are one or two steps smaller.
    energy, K = np.asarray(ground_state((101,), 1.0).E_k), np.arange(4, 51)
    low, high = pair_edges(energy, np.arange(51))
    for name, values, step in (("iterated", energy, 1), ("iterated_2p_min", low, 2), ("iterated_2p_max", high, 1)):
        found = difference(lines[11, "edges", name], 2 * K / 101, values[K - step])
        yield 11, f"{NAMES[name]}, 101 sites, K - {step} in place of K for K ≥ 4", found


def agreement() -> pd.DataFrame:
    lines, rows = published(), []
    for compare in (
        energies_of_ground_states, dispersions, merging, gaps, spectral_functions, small_torus, zero_momentum,
        merged_modes, overlaps, bogoliubov_edges, iterated_bogoliubov,
    ):  # fmt: skip
        for figure, quantity, differences in compare(lines):
            found = np.abs(np.ravel(differences))
            unpaired = np.isnan(found)
            row = {"figure": figure, "quantity": quantity, "points": (~unpaired).sum(), "unpaired": unpaired.sum()}
            found = found[~unpaired]
            sizes = {"median": np.median(found), "rms": np.sqrt(np.mean(found**2)), "largest": found.max()}
            rows.append(row | {name: f"{size:.2g}" for name, size in sizes.items()})
    return pd.DataFrame(rows)


class Options(SweepOptions):
    stage: Literal["run", "collect", "plot"] = "collect"


if __name__ == "__main__":
    run_cli(Options, lambda options: make_files({"agreement.csv": (None, agreement)}, HERE, options))
