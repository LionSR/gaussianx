r"""Figs. 1 to 3, S1 and S2 of `arXiv:2010.03583`: a charge and one cavity mode at any coupling strength.

    python benchmarks/cavity_qed/reproduce_2010_03583.py --workers 3      # compute the levels of the double wells
    python benchmarks/cavity_qed/reproduce_2010_03583.py --stage collect  # compute the rest and draw the figures

`README.md` explains the settings. Units are $\hbar = m = \omega_c = 1$.
"""

from functools import partial
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from jax import Array
from scipy.spatial.distance import cdist

from digitize_2010_03583 import MOMENTA, positions
from figures_2010 import COUPLINGS, draw
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_arrays, records, run_cli, stacked
from gaussianx.experiment.digitize import polyline_distance
from gaussianx.models.cavity_qed import (
    double_well_cavity_spectrum,
    periodic_cavity_spectrum,
    periodic_tight_binding_band,
)
from gaussianx.transformations import ad_frame_params

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

PERIOD = 4.0
DEPTH = 5 / PERIOD**2  # The captions say 5. See README.md.
UNITS = {"g": "omega_c", "k": "pi/d", "energy": "hbar omega_c", "xi": "sqrt(hbar/(m omega_c))"}


def dataset(arrays: dict[str, tuple], coordinates: dict[str, Any]) -> xr.Dataset:
    """Arrays with units, which follow from the first part of their names."""
    data = xr.Dataset(arrays, coordinates)
    for name in data.variables:
        data[name].attrs["units"] = UNITS.get(name.partition("_")[0], "1")
    return data


# ---------------------------------------------------------------------------
# The cosine lattice
# ---------------------------------------------------------------------------


def lattice_levels(g: Array, k: Array, depth: float = DEPTH, *, n_states: int) -> Array:
    """Lowest energies `[g, k, level]` at the crystal momenta `k`, in units of pi/d."""
    spectrum = partial(periodic_cavity_spectrum, v=depth, d=PERIOD, n_states=n_states, m_cut=128)
    return jax.lax.map(lambda g: jax.vmap(lambda k: spectrum(jnp.pi / PERIOD * k, g))(k), g)


def fig1() -> xr.Dataset:
    """The length of Eq. (3), that of Eq. (S5) for circular polarization, and the 25 lowest levels at five momenta."""
    g, k = np.logspace(-2, 2, 161), np.linspace(0, 1, 5)
    arrays = {f"xi_{name}": ("g", ad_frame_params(g, polarization=name).xi_g) for name in ("linear", "circular")}
    arrays["energy"] = ("g", "k", "level"), lattice_levels(g, k, n_states=25)
    return dataset(arrays, {"g": g, "k": k, "level": range(25)})


def fig2(depth: float = DEPTH) -> xr.Dataset:
    """Bands without coupling and at the four couplings of (a) to (d), and lowest bands of the three models in (e)."""
    g, g_lowest, k = np.array([0, 0.1, 1, 10, 100]), np.array([0.1, 1, 2, 10]), np.linspace(-1, 1, 161)

    def model(frame: str) -> Array:
        band = partial(periodic_tight_binding_band, jnp.pi / PERIOD * k, v=depth, d=PERIOD, frame=frame)
        return jax.vmap(band)(g_lowest)

    lowest = [lattice_levels(g_lowest, k, depth, n_states=1)[..., 0], model("ad"), model("coulomb")]
    arrays = {
        "energy": (("g", "k", "level"), lattice_levels(g, k, depth, n_states=20)),
        "energy_lowest": (("model", "g_lowest", "k"), np.array(lowest)),
    }
    models = ["exact", "ad", "coulomb"]
    return dataset(arrays, {"g": g, "k": k, "level": range(20), "model": models, "g_lowest": g_lowest})


# ---------------------------------------------------------------------------
# The double wells
# ---------------------------------------------------------------------------


class Well(Config):
    """A dipole in the potential `-lam x^2 / 2 + mu x^4 / 4`, with `matter` states in the basis of the frame."""

    lam: float
    mu: float
    frame: Literal["ad", "pzw"]
    matter: int

    def excitations(self, g: Array | float, cutoff: int) -> Array:
        """The seven lowest excitation energies with up to `cutoff` photons."""
        settings = {"frame": self.frame, "n_states": 8, "n_matter": self.matter, "n_c": cutoff}
        energies = double_well_cavity_spectrum(g, lam=self.lam, mu=self.mu, **settings)
        return energies[1:] - energies[0]


class Couplings(Well):
    """Excitation energies at `points` couplings from 0.01 to 100."""

    points: int
    cutoff: int

    def compute(self, run: Run) -> tuple[dict, dict]:
        g = jnp.logspace(-2, 2, self.points)
        return {}, {"energy": jax.lax.map(lambda g: self.excitations(g, self.cutoff), g)}


class Cutoffs(Well):
    """Excitation energies for the photon cutoffs 0, 2, ..., 100."""

    g: float

    def compute(self, run: Run) -> tuple[dict, dict]:
        return {}, {"energy": np.array([self.excitations(self.g, cutoff) for cutoff in range(0, 101, 2)])}


def fig3(runs: dict[str, dict[str, Run]]) -> xr.Dataset:
    arrays, coordinates = {}, {"well": ["deep", "shallow"], "level": range(1, 8)}
    for frame, wells in runs.items():
        energy = stacked(wells.values(), "energy")["energy"]
        arrays[f"energy_{frame}"] = ("well", f"g_{frame}", "level"), energy
        coordinates[f"g_{frame}"] = np.logspace(-2, 2, energy.shape[1])
    return dataset(arrays, coordinates)


def figS2(runs: dict[str, list[Run]]) -> xr.Dataset:
    energy = stacked(runs.values(), "energy")["energy"]
    coordinates = {"frame": [*runs], "g": [run.config.g for run in runs["ad"]], "cutoff": range(0, 101, 2)}
    return dataset({"energy": (("frame", "g", "cutoff", "level"), energy)}, coordinates | {"level": range(1, 8)})


def summary(runs: list[Run]) -> pd.DataFrame:
    """Settings and wall times."""
    table = pd.DataFrame(records(runs)).astype({"points": "Int64", "cutoff": "Int64"})
    return table[["frame", "lam", "mu", "matter", "points", "cutoff", "g", "seconds"]]


# ---------------------------------------------------------------------------
# Comparison with the published points
# ---------------------------------------------------------------------------


def published() -> pd.DataFrame:
    return pd.read_csv(DATA / "published.csv", dtype={"panel": str, "curve": str})


def our_curves() -> dict[tuple[str, str], xr.DataArray]:
    """Our values for every curve of `published.csv`. Their first dimension is that of the horizontal axis."""
    fig1, fig2, fig3, figS2 = (read_arrays(DATA / f"{name}.nc") for name in ("fig1", "fig2", "fig3", "figS2"))
    ours = {("1a", "xi"): fig1.xi_linear, ("S1", "linear"): fig1.xi_linear, ("S1", "circular"): fig1.xi_circular}
    ours |= {("1b", momentum): fig1.energy.sel(k=float(momentum)) for momentum in MOMENTA}
    for panel, g in COUPLINGS.items():
        ours |= {(panel, "exact"): fig2.energy.sel(g=g), (panel, "g=0"): fig2.energy.sel(g=0)}
    ours |= {("2e", model): fig2.energy_lowest.sel(model=model).T for model in ("exact", "ad", "coulomb")}
    for frame in ("ad", "pzw"):
        energy = fig3[f"energy_{frame}"]
        ours |= {("3a", frame): energy.sel(well="deep"), ("3b", frame): energy.sel(well="shallow")}
        ours |= {(f"S2 g={g}", frame): figS2.energy.sel(frame=frame, g=g) for g in (2, 5, 10, 50)}
    return ours


def agreement() -> pd.DataFrame:
    """Distances of the published points from our curves, in pixels of the published bitmaps.

    The markers of the PZW frame are compared with our values, and all other points with straight lines between them.
    """
    ours, rows = our_curves(), []
    for (panel, curve), points in published().groupby(["panel", "curve"], sort=False):
        values = ours[panel, curve]
        x, lines = values[values.dims[0]].to_numpy(), values.to_numpy().reshape(len(values), -1).T
        here = positions(panel, points["x"], points["y"])
        there = [positions(panel, x, line.clip(1e-9)) for line in lines]
        if curve == "pzw":
            pixels = cdist(here, np.concatenate(there)).min(axis=1)
        else:
            pixels = np.min([polyline_distance(here, line) for line in there], axis=0)
        rows.append((panel, curve, len(points), np.sqrt(np.mean(pixels**2)), pixels.max()))
    return pd.DataFrame(rows, columns=["panel", "curve", "points", "rms", "largest"])


def lattice_depth() -> pd.DataFrame:
    """Depth of the lattice for which the exact bands agree best with each of the panels (a) to (d) of Fig. 2.

    One step of least squares from `DEPTH`, since the energies are linear in such a small change.
    """
    rows = []
    for panel, points in published().query("curve == 'exact' and panel != '2e'").groupby("panel"):
        k, column = np.unique(points["x"], return_inverse=True)
        bands = partial(lattice_levels, jnp.array([COUPLINGS[panel]]), k, n_states=20)
        energies, slopes = (np.asarray(a)[0, column] for a in jax.jvp(bands, (DEPTH,), (1.0,)))
        differences = points["y"].to_numpy()[:, None] - energies
        nearest = np.arange(len(points)), np.abs(differences).argmin(axis=1)
        change = slopes[nearest] @ differences[nearest] / np.sum(slopes[nearest] ** 2)
        rows.append((panel, len(points), DEPTH + change))
    return pd.DataFrame(rows, columns=["panel", "points", "depth"])


def grid_spacing() -> pd.DataFrame:
    r"""Shift of the published lines of the deep well against ours at strong coupling, and its possible cause.

    There the levels are those of an oscillator in each well, with the quantum number $n$. On a grid with the spacing
    $h$, a difference formula of second order in place of $p^2$ lowers them by $\lambda h^2 n (n + 1) / 8$ relative to
    $n = 0$. The last column is the spacing that explains the shift.
    """
    points = published().query("panel == '3a' and curve == 'ad' and x > 20")
    ours, n = our_curves()["3a", "ad"].sel(level=[2, 4, 6]), np.arange(1, 4)
    lines = np.stack([np.interp(np.log(points["x"]), np.log(ours.g_ad), line) for line in ours.T], axis=-1)
    differences = points["y"].to_numpy()[:, None] - lines
    nearest = np.abs(differences).argmin(axis=1)
    shifts = pd.Series(differences[np.arange(len(points)), nearest]).groupby(n[nearest])
    table = shifts.agg(points="size", shift="mean", spread="std").rename_axis("n").reset_index()
    return table.assign(spacing=np.sqrt(-8 * table["shift"] / (DEEP["lam"] * n * (n + 1))))


# ---------------------------------------------------------------------------
# Settings of the figures
# ---------------------------------------------------------------------------

DEEP, SHALLOW = {"lam": 50.0, "mu": 95.0}, {"lam": 3.0, "mu": 3.85}
LEVELS = {
    "ad": {
        "deep": Couplings(**DEEP, frame="ad", matter=128, points=241, cutoff=28),
        "shallow": Couplings(**SHALLOW, frame="ad", matter=48, points=241, cutoff=28),
    },
    "pzw": {
        "deep": Couplings(**DEEP, frame="pzw", matter=32, points=31, cutoff=100),
        "shallow": Couplings(**SHALLOW, frame="pzw", matter=32, points=31, cutoff=100),
    },
}
CUTOFFS = {
    frame: [Cutoffs(**SHALLOW, frame=frame, matter=matter, g=g) for g in (2.0, 5.0, 10.0, 50.0)]
    for frame, matter in (("ad", 48), ("pzw", 32))
}
RUNS = [run for wells in LEVELS.values() for run in wells.values()] + CUTOFFS["ad"] + CUTOFFS["pzw"]
FILES = {
    "fig1.nc": (None, fig1),
    "fig2.nc": (None, fig2),
    "fig2_stated_depth.nc": (None, partial(fig2, depth=5.0)),
    "fig3.nc": (LEVELS, fig3),
    "figS2.nc": (CUTOFFS, figS2),
    "runs.csv": (RUNS, summary),
    "agreement.csv": (None, agreement),
    "lattice_depth.csv": (None, lattice_depth),
    "grid_spacing.csv": (None, grid_spacing),
}


def plot() -> None:
    draw({path.stem: read_arrays(path) for path in DATA.glob("*.nc")}, HERE)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
