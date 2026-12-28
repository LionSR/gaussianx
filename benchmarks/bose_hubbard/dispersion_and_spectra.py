r"""Excitation spectra of the Bose–Hubbard model: the data of Figs. 2, 3, 5 to 9 and 11 of `arXiv:1907.04837`.

    python benchmarks/bose_hubbard/dispersion_and_spectra.py --stage run --workers 2
    python benchmarks/bose_hubbard/dispersion_and_spectra.py --stage collect  # only the tables

The chemical potential is μ = 0 unless stated. `plot_gallery_figures.py` draws the figures. The files
`fig_thermal_*.csv` extend the paper to finite temperature.
"""

from functools import partial
from itertools import batched, product
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

from digitize_1907_04837 import BINS, INSETS
from gaussianx.experiment import Config, SweepOptions, make_files, run_cli
from gaussianx.lattice import dispersion_cubic
from gaussianx.models import bose_hubbard as bh
from gaussianx.observable import low_rank
from pair_modes import Response, along_x, response, spectral_function

HERE = Path(__file__).resolve().parent

CHAIN, SQUARE, CUBE = (501,), (101, 101), (41, 41, 41)
FORMS, PROBES = ("published", "exact"), ("density", "lattice")


def ground_state(shape: tuple[int, ...], U: float, mu: float = 0.0, T: float = 0.0):
    return bh.solve_bloch(dispersion_cubic(shape, mu=mu, J=1.0), shape, U=U, T=T)


class Spectrum(Config):
    """All modes with the momenta (K, 0, ...), and their weights in the responses to the probes of the paper.

    The library finds the modes outside of the pair continuum. `pair_modes.py` finds all modes in both forms.
    """

    shape: tuple[int, ...]
    U: float

    def compute(self, run) -> tuple[dict, dict]:
        state, momenta = ground_state(self.shape, self.U), range(self.shape[0] // 2 + 1)
        isolated = [low_rank.bh_isolated_modes(state, self.U, along_x(self.shape, K)) for K in momenta]
        arrays = {name: np.array([modes[name] for modes in isolated]) for name in isolated[0]}
        for form in FORMS:
            sectors = [response(state, self.U, K, published=form == "published") for K in momenta]
            arrays |= {f"{form}_{name}": np.array([getattr(s, name) for s in sectors]) for name in Response._fields}
        return {}, arrays


# ---------------------------------------------------------------------------
# Dispersion relations (Figs. 2, 3, 9 and 11)
# ---------------------------------------------------------------------------


def bogoliubov(shape: tuple[int, ...] = CHAIN, mu: float = 0.0) -> np.ndarray:
    """Dispersion of the Bogoliubov theory for the momenta (K, 0, ...). It does not depend on U."""
    energy = bh.bogoliubov_ground_state(dispersion_cubic(shape, mu=mu, J=1.0), 1.0)["E_c_k"]
    return np.asarray(energy).reshape(shape)[:, *[0] * (len(shape) - 1)]


def pair_edges(energy: np.ndarray, momenta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smallest and largest energy of two independent quasiparticles of the chain with the given total momentum."""
    p = np.arange(len(energy))
    pairs = energy + energy[(np.asarray(momenta)[:, None] - p) % len(energy)]
    return pairs.min(axis=1), pairs.max(axis=1)


def angles(shape: tuple[int, ...], momenta) -> np.ndarray:
    return 2 * np.pi * np.asarray(momenta) / shape[0]


def library_modes(run, step: int) -> pd.DataFrame:
    """Isolated modes and pair continuum from the library at every `step`-th momentum."""
    shape, arrays = run.config.shape, run.load_arrays()
    K = np.arange(0, shape[0] // 2 + 1, step)
    columns = {name: arrays[name][K] for name in ("omega_G", "continuum_min", "continuum_max", "omega_D")}
    return pd.DataFrame({"kx": K, "theta": angles(shape, K), "E_c_k": bogoliubov(shape)[K]} | columns)


def dispersions(runs) -> pd.DataFrame:
    tables = []
    for run in runs:
        shape, table = run.config.shape, library_modes(run, 5 if run.config.shape == CHAIN else 1)
        for i, (name, value) in enumerate({"dim": len(shape), "N": np.prod(shape), "U": run.config.U}.items()):
            table.insert(i, name, value)
        tables.append(table)
    return pd.concat(tables)


def linearized_modes(runs) -> pd.DataFrame:
    """Isolated modes, and the lowest and the highest mode of the pair continuum, for both forms of the equations."""
    tables = []
    for run, form in product(runs, FORMS):
        arrays = run.load_arrays()
        omega = arrays[f"{form}_omega"]
        merged = omega[:, 0] >= arrays["continuum_min"]  # no mode below the continuum
        columns = {
            "goldstone": np.where(merged, np.nan, omega[:, 0]),
            "pair_min": np.where(merged, omega[:, 0], omega[:, 1]),
            "pair_max": omega[:, -2],
            "doublon": omega[:, -1],
        }
        point = {"dim": len(run.config.shape), "U": run.config.U, "kx": np.arange(len(omega)), "form": form}
        tables.append(pd.DataFrame(point | columns))
    return pd.concat(tables)


def merging(run) -> pd.DataFrame:
    """The dispersions of Fig. 3, with the lower edges of the Bogoliubov theory for two and any number of particles."""
    table = library_modes(run, 2)
    return table.assign(
        bog_2p_min=pair_edges(bogoliubov(), table["kx"])[0],
        bog_np_min=np.minimum(table["E_c_k"], 2 * table["theta"]),
    )


def bogoliubov_edges(mu: float) -> pd.DataFrame:
    energy, momenta = bogoliubov(mu=mu), np.arange(251)
    low, high = pair_edges(energy, momenta)
    theta = angles(CHAIN, momenta)
    return pd.DataFrame(
        {
            "kx": momenta,
            "theta": theta,
            "E_c_k": energy[momenta],
            "bog_2p_min": low,
            "bog_2p_max": high,
            "bog_np_min": np.minimum(energy[momenta], np.sqrt(4 + 2 * mu) * theta),  # many phonons, Eq. (A15)
        }
    )


def iterated_bogoliubov(run) -> pd.DataFrame:
    """Quasiparticles of the Gaussian ground state without interaction, and the modes of the linearized flow."""
    table = library_modes(run, 5)
    energy = np.asarray(ground_state(CHAIN, run.config.U).E_k)
    low, high = pair_edges(energy, table["kx"])
    return table[["kx", "theta"]].assign(
        E_g_1p=energy[table["kx"]],
        ibog_2p_min=low,
        ibog_2p_max=high,
        tdvp_cmin=table["continuum_min"],
        tdvp_cmax=table["continuum_max"],
        tdvp_omega_G=table["omega_G"],
        tdvp_omega_D=table["omega_D"],
    )


# ---------------------------------------------------------------------------
# Linear response (Figs. 5 to 8)
# ---------------------------------------------------------------------------


def spectral_map(arrays: dict, form: str, probe: str, width: float, bins: int) -> np.ndarray:
    """Spectral function with the axes energy and momentum."""
    sectors = zip(arrays[f"{form}_omega"], arrays[f"{form}_{probe}"], strict=True)
    return np.stack([spectral_function(omega, weight, width, bins) for omega, weight in sectors], axis=1)


def maps(runs) -> xr.Dataset:
    """Spectral functions of Fig. 5. The coordinate `omega` is the upper end of a bin."""
    couplings = ("U", [run.config.U for run in runs[:2]], {"units": "J"})
    variables, coords = {}, {"form": list(FORMS), "probe": list(PROBES), "U": couplings}
    for pair in batched(runs, 2):
        dim, side = len(pair[0].config.shape), pair[0].config.shape[0]
        width, bins = BINS[dim]
        arrays = [run.load_arrays() for run in pair]
        values = [[[spectral_map(a, form, probe, width, bins) for a in arrays] for probe in PROBES] for form in FORMS]
        momentum, energy = f"K_{dim}d", f"omega_{dim}d"
        variables[f"Z_{dim}d"] = (("form", "probe", "U", energy, momentum), np.array(values), {"units": "1/J"})
        coords[energy] = (energy, width * np.arange(1, bins + 1), {"units": "J"})
        coords[momentum] = (momentum, np.arange(side // 2 + 1), {"units": f"2π/{side}"})
    note = "Spectral functions at μ = 0. A bin with a single mode has its weight, which is not divided by the width"
    return xr.Dataset(variables, coords, {"description": note})


def insets(run) -> xr.Dataset:
    """Maps in the insets of Figs. 7 and 8 in the published form.

    That of Fig. 7 shows the total weight of the modes in a bin in the response to the lattice modulation, that of
    Fig. 8 the spectral function for the creation of a quasiparticle.
    """
    arrays, L = run.load_arrays(), run.config.shape[0]
    edges = {figure: width * np.arange(bins + 1) for figure, (width, bins) in INSETS.items()}
    sectors = zip(arrays["published_omega"], arrays["published_lattice"], strict=True)
    weights = np.stack([np.histogram(omega, edges[7], weights=weight)[0] for omega, weight in sectors], axis=1)
    spectra = spectral_map(arrays, "published", "particle", *INSETS[8])
    return xr.Dataset(
        {
            "weight_fig7": (("omega_fig7", "K"), weights, {"units": "1"}),
            "Z_fig8": (("omega_fig8", "K"), spectra, {"units": "1/J"}),
        },
        {
            "K": ("K", np.arange(L // 2 + 1), {"units": f"2π/{L}"}),
            "omega_fig7": ("omega_fig7", edges[7][1:], {"units": "J"}),
            "omega_fig8": ("omega_fig8", edges[8][1:], {"units": "J"}),
        },
        {"description": f"Chain of {L} sites for μ = 0 and U = {run.config.U}"},
    )


def zero_momentum(runs) -> pd.DataFrame:
    """Spectral functions of Fig. 6, with wider bins than in Fig. 5."""
    tables = []
    for run in runs:
        dim, arrays = len(run.config.shape), run.load_arrays()
        width, bins = {1: (0.5, 26), 2: (1.0, 26), 3: (1.0, 38)}[dim]
        columns = {"dim": dim, "omega": width * np.arange(1, bins + 1)}
        for probe, form in product(PROBES, FORMS):
            omega, weight = arrays[f"{form}_omega"][0], arrays[f"{form}_{probe}"][0]
            columns[f"{probe}_{form}"] = spectral_function(omega, weight, width, bins)
        tables.append(pd.DataFrame(columns))
    return pd.concat(tables)


def modes_of_sectors(run) -> pd.DataFrame:
    """Frequency and weights of every mode at the momenta of Fig. 7."""
    arrays, tables = run.load_arrays(), []
    for K, form in product((1, 29, 59, 89), FORMS):
        columns = {name: arrays[f"{form}_{name}"][K] for name in ("omega", "density", "lattice")}
        tables.append(pd.DataFrame({"form": form, "K": K} | columns))
    return pd.concat(tables)


def overlaps(U: float = 0.02, sites: int = 801) -> pd.DataFrame:
    """Overlap of a quasiparticle with its initial state (Fig. 8)."""
    state, times = ground_state((sites,), U), np.arange(0, 500.5, 0.5)
    survival = {K: low_rank.bh_beliaev_survival(state, U, K, times) for K in (79, 119, 139, 199)}
    return pd.DataFrame({"t": times} | {f"K{K}": np.sqrt(probability) for K, probability in survival.items()})


# ---------------------------------------------------------------------------
# Finite temperature
# ---------------------------------------------------------------------------


def free_energies(shape: tuple[int, ...], T: float) -> tuple[dict, dict[str, float]]:
    """Superfluid and normal solutions for U = 1 and μ = 0 as far as they exist, and their free energies per site."""
    eps = dispersion_cubic(shape, mu=0.0, J=1.0)
    branches = bh.solve_bloch_branches(eps, shape, U=1.0, T=T)
    return branches, {name: float(state.free_energy(eps, 1.0, T)) / eps.size for name, state in branches.items()}


def thermal_branches() -> pd.DataFrame:
    rows = []
    for T in np.union1d(np.linspace(0, 3.5, 71), np.linspace(2, 2.6, 31)):
        branches, free = free_energies((101,), T)
        condensate = {name: float(state.beta0) ** 2 / 101 for name, state in branches.items()}
        stable = min(free, key=free.get)
        rows.append(
            {
                "T": T,
                "F_sf_per_site": free.get("superfluid", np.nan),
                "F_normal_per_site": free.get("normal", np.nan),
                "n0_sf": condensate.get("superfluid", np.nan),
                "eq_phase": stable,
                "eq_n0": condensate[stable],
            }
        )
    return pd.DataFrame(rows)


THERMAL = {(201,): (30, 12.5, 0.015), (51, 51): (8, 24.0, 0.018)}  # momentum, largest frequency, broadening
TEMPERATURES = (0.0, 0.5, 1.5, 4.0)


def thermal_selection() -> pd.DataFrame:
    rows = []
    for shape in THERMAL:
        for T in TEMPERATURES:
            _, free = free_energies(shape, T)
            for name, value in free.items():
                row = {"dim": len(shape), "L": shape[0], "T": T, "branch": name, "F_per_site": value}
                rows.append(row | {"selected": value == min(free.values())})
    return pd.DataFrame(rows)


def thermal_spectra() -> pd.DataFrame:
    """Density response at finite temperature, where quasiparticles can also be scattered."""
    tables = []
    for shape, (K, top, broadening) in THERMAL.items():
        omega = np.linspace(0.04, top, 480)[::2]
        for T in TEMPERATURES:
            state = ground_state(shape, 1.0, T=T)
            z = jnp.asarray(omega + 1j * broadening)
            chi = low_rank.bh_woodbury_susceptibility(state, 1.0, along_x(shape, K), z)
            E_p = np.asarray(state.E_k)
            E_q = np.roll(E_p.reshape(shape), K, axis=0).ravel()  # equal to E(k - p), since E is even
            tables.append(
                pd.DataFrame(
                    {
                        "dim": len(shape),
                        "T": T,
                        "phase": state.phase,
                        "omega": omega,
                        "Z_density": np.maximum(-np.asarray(chi).imag / np.pi, 1e-10),
                        "landau_max": np.max(np.abs(E_p - E_q)),
                        "pair_min": np.min(E_p + E_q),
                        "pair_max": np.max(E_p + E_q),
                    }
                )
            )
    return pd.concat(tables)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

SPECTRA = [Spectrum(shape=shape, U=U) for shape, U in product((CHAIN, SQUARE, CUBE), (0.1, 1.0))]
MERGING = Spectrum(shape=CHAIN, U=0.01)
FILES = {
    "fig2_dispersion.csv": (SPECTRA, dispersions),
    "fig2_3_modes.csv": ([MERGING, *SPECTRA], linearized_modes),
    "fig3_merge_zoom.csv": (MERGING, merging),
    "fig3_bogoliubov.csv": (None, partial(bogoliubov_edges, 0.0)),
    "fig5_maps.nc": (SPECTRA, maps),
    "fig6_zero_momentum.csv": (SPECTRA[::2], zero_momentum),
    "fig7_modes.csv": (MERGING, modes_of_sectors),
    "fig7_8_insets.nc": (MERGING, insets),
    "fig8_overlaps.csv": (None, overlaps),
    "fig9_bogoliubov.csv": (None, partial(bogoliubov_edges, -0.5)),
    "fig11_iterated_bogoliubov.csv": (SPECTRA[1], iterated_bogoliubov),
    "fig_thermal_branches.csv": (None, thermal_branches),
    "fig_thermal_landau.csv": (None, thermal_spectra),
    "fig_thermal_selection.csv": (None, thermal_selection),
}


def main(options: SweepOptions) -> None:
    make_files(FILES, HERE, options, root=HERE / "runs")


if __name__ == "__main__":
    run_cli(SweepOptions, main)
