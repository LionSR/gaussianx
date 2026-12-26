r"""Figures of Schmidt, Knap, Ivanov, You, Cetina and Demler, `arXiv:1702.08587v2`: a static impurity in a Fermi sea.

`gaussianx.models.fermi_polaron.heavy_fda` explains the model, whose overlaps are determinants. Energies are in units
of $\epsilon_F$, momenta in units of $k_F$ and times in units of $1 / \epsilon_F$. Run from the repository root::

    python benchmarks/fermi_polaron/reproduce_1702_08587.py --workers 4        # all runs
    python benchmarks/fermi_polaron/reproduce_1702_08587.py --figures fig5 fig7
    python benchmarks/fermi_polaron/reproduce_1702_08587.py --stage collect    # the data files and the figures

A name after `--figures` is that of a data file. These are in `data_1702/`, except for the tables
`fig11_thermal_weights.csv` and `fig13_high_t_decoherence.csv`. `--stage plot` only draws the figures
(`figures_1702.py`). Figs. 1, 2, 6 and 21 of the paper are sketches.
"""

import itertools
import math
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
from figures_1702 import FIGURES, branch_weights, exponent, exponential_fit
from jax import Array

from gaussianx import plotting
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli
from gaussianx.models.fermi_polaron import heavy_fda as fp
from gaussianx.observable import spectra

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/schmidt_2018_fermi_fda"

SIGNALS = {
    "ramsey": fp.heavy_polaron_ramsey,
    "spin_echo": fp.heavy_polaron_spin_echo,
    "standard": fp.heavy_polaron_standard_ramsey,
}


class Overlap(Config):
    """Overlap of the Fermi sea at `steps + 1` times after a change of the interaction with the impurity.

    The box has the radius `R`, and the first reflection from its wall returns at the time `R`.
    """

    inv_a: float
    r_star: float
    T: float
    t_max: float
    steps: int
    R: float = 300.0
    k_dense: float = 2.3
    k_max: float = 1500.0
    n_uv: int = 80
    signal: Literal["ramsey", "spin_echo", "standard"] = "ramsey"
    inv_a_init: float | None = None  # no interaction at first

    def times(self) -> np.ndarray:
        return np.linspace(0.0, self.t_max, self.steps + 1)

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, Array]]:
        grid = fp.build_radial_box_grid(box_radius=self.R, k_dense=self.k_dense, k_max=self.k_max, n_uv=self.n_uv)
        initial = {} if self.inv_a_init is None else {"inv_a_init": self.inv_a_init}
        return {}, {"S": SIGNALS[self.signal](grid, self.inv_a, self.r_star, self.T, self.times(), **initial)}


# --- Files ---


def dataset(runs: Sequence[Run], data: Mapping[str, tuple], coords: Mapping[str, np.ndarray]) -> xr.Dataset:
    """Data of `runs` with their settings. An impurity without interaction at first has 1 / (k_F a_i) = -inf."""
    configs = [run.config for run in runs]
    settings = {name: [getattr(config, name) for config in configs] for name in ("inv_a", "r_star", "T", "signal")}
    settings["inv_a_init"] = [-math.inf if config.inv_a_init is None else config.inv_a_init for config in configs]
    settings = {name: ("run", values) for name, values in settings.items()}
    return xr.Dataset(data, settings | coords, {"units": "hbar = 2m = k_F = epsilon_F = 1"})


def overlaps(runs: Sequence[Run]) -> xr.Dataset:
    """Overlaps against time."""
    S = np.stack([run.load_arrays()["S"] for run in runs])
    return dataset(runs, {"S": (("run", "t"), S)}, {"t": runs[0].config.times()})


def spectrum(run: Run, omega: np.ndarray, **width: float) -> np.ndarray:
    """Spectrum with the area pi of an overlap divided by S(0), which is below one if there are molecules."""
    S = run.load_arrays()["S"]
    return math.pi * np.asarray(spectra.absorption(S / S[0], run.config.times(), omega, **width))


def cuts(omega: np.ndarray, widths: Sequence[Mapping[str, float]], runs: Sequence[Run]) -> xr.Dataset:
    """Spectra of the runs, each with the width of its lines, and S(0)."""
    A = [spectrum(run, omega, **width) for run, width in zip(runs, widths, strict=True)]
    S_0 = [run.load_arrays()["S"][0].real for run in runs]
    return dataset(runs, {"A": (("run", "omega"), A)}, {"omega": omega, "S_0": ("run", S_0)})


def tail(run: Run) -> pd.DataFrame:
    """Fig. 19. The width grows with the frequency, as the distance of the levels in the box does."""
    omega = np.r_[np.linspace(-1.0, 2.0, 301), np.geomspace(2.0, 190.0, 200)[1:]]
    A = [spectrum(run, np.array([w]), sigma=max(0.1, 0.03 * w))[0] for w in omega]
    return pd.DataFrame({"omega": omega, "A": A})


def thermal_weights(scans: Mapping[str, Sequence[Run]]) -> pd.DataFrame:
    """Fig. 11(d-f): weights of the branches, and for (d) also the amplitude of an exponential fit."""
    rows = []
    for runs in zip(*scans.values()):
        T, S = runs[0].config.T, dict(zip(scans, overlaps(runs)["S"]))
        last = min(215.0, max(45.0, 4.0 / max(T, 0.01)))
        first_envelope = min(130.0, max(18.0, 1.1 / T))
        envelope = first_envelope, min(215.0, max(first_envelope + 45.0, 3.5 / T))
        weights = {name: abs(branch_weights(overlap, 15.0, last)) for name, overlap in S.items()}
        rows.append({
            "T": T,
            "CA_d_contact": weights["contact"][0],
            "CA_d_contact_envelope": exponential_fit(S["contact"], *envelope)[1],
            "CA_d_two_channel": weights["two_channel"][0],
            "CA_d_two_channel_envelope": exponential_fit(S["two_channel"], *envelope)[1],
            **dict(zip(("CA_e", "CB_e"), weights["mixed"])),
            **dict(zip(("CA1_f", "CB1_f", "CB2_f"), weights["repulsive"])),
        })
    return pd.DataFrame(rows)


def high_temperature_rates(runs: Sequence[Run]) -> pd.DataFrame:
    """Fig. 13: rates from a fit to the overlap, from the Toeplitz determinant and from bosonization."""
    rows = []
    for S in overlaps(runs)["S"]:
        inv_a, r_star, T = (float(S[name]) for name in ("inv_a", "r_star", "T"))
        first = max(12.0, 1.5 / T)
        rows.append({
            "inv_kFa": inv_a,
            "T_over_TF": T,
            "gamma_fda": exponential_fit(S, first, min(115.0, max(first + 25.0, 5.0 / T)))[0],
            "gamma_toeplitz": fp.toeplitz_rates(inv_a, r_star, T).gamma_leading,
            "gamma_bosonization": math.pi * T * exponent(inv_a, r_star),
        })
    return pd.DataFrame(rows)


def fitted_rates(runs: Sequence[Run]) -> pd.DataFrame:
    """Fig. 15: rates from a fit at late times, which begins later in the mixed regime with its two rates."""
    S = overlaps(runs)["S"]
    first = [120.0 if -0.8 < overlap["inv_a"] <= 0.0 else 60.0 for overlap in S]
    gamma = [exponential_fit(overlap, start, 215.0)[0] for overlap, start in zip(S, first)]
    return pd.DataFrame({"inv_a": S["inv_a"], "gamma": gamma})


# --- Runs ---


def files() -> dict[str, tuple]:
    """Runs of every data file, and the function that makes the file of them."""
    rf = partial(Overlap, t_max=240.0, steps=1200, R=240.0, k_dense=2.4, k_max=2000.0, n_uv=96)  # Figs. 4, 5 and 18
    long = partial(Overlap, t_max=220.0, steps=440, R=560.0, k_dense=2.2)  # Fig. 11
    dip = partial(Overlap, inv_a=-0.61)  # Figs. 10 and 20
    experiment = partial(Overlap, r_star=0.7)  # Fig. 17
    temperatures = np.geomspace(0.006, 0.28, 16).tolist()
    scans = {"contact": (-0.1, 0.0), "two_channel": (-2.0, 0.8), "mixed": (-0.5, 0.8), "repulsive": (0.1, 0.0)}
    cases = [*itertools.product((-0.91, -0.1, 1.0), (0.01, 0.16)), (0.1, 0.16)]  # 1 / (k_F a) and T in Figs. 5 and 7
    standard = partial(Overlap, t_max=90.0, steps=9000, R=160.0, k_dense=2.6, k_max=15.0, n_uv=90, signal="standard")
    return {
        "data_1702/fig4.nc": (
            [rf(inv_a=x, r_star=0.71, T=0.16) for x in np.linspace(-2.2, 2.2, 89).tolist()],
            partial(cuts, np.linspace(-1.6, 0.8, 321), [{"eta": 0.012}] * 89),
        ),
        "data_1702/fig5.nc": (
            [rf(inv_a=x, r_star=0.71, T=T) for x, T in cases],
            partial(cuts, np.linspace(-1.7, 0.7, 601), [
                {"sigma": x} for x in (0.014, 0.008, 0.014, 0.008, 0.022, 0.016, 0.008)
            ]),
        ),
        "data_1702/fig7.nc": (
            [standard(inv_a=x, r_star=0.71, T=T) for x, T in cases[:6]],
            partial(cuts, np.linspace(-0.5, 3.0, 526), [{"sigma": 0.038}, {"sigma": 0.022}] * 3),
        ),
        "data_1702/fig8.nc": (
            [
                Overlap(inv_a=-1 / 1.1, r_star=0.8, T=0.01, t_max=250.0, steps=500, R=460.0, k_dense=2.0, k_max=1200.0,
                        n_uv=75, signal=signal)
                for signal in ("ramsey", "spin_echo")
            ],
            overlaps,
        ),
        "data_1702/fig10.nc": (
            [dip(r_star=0.8, T=0.1, t_max=500.0, steps=500, R=720.0, k_dense=2.1, k_max=2000.0, n_uv=90)], overlaps
        ),
        "data_1702/fig11.nc": (
            [long(inv_a=x, r_star=r_star, T=0.012) for x, r_star in ((-0.1, 0.0), (-0.5, 0.8), (0.5, 0.0))], overlaps
        ),
        "fig11_thermal_weights.csv": (
            {name: [long(inv_a=x, r_star=r_star, T=T) for T in temperatures] for name, (x, r_star) in scans.items()},
            thermal_weights,
        ),
        "data_1702/fig12.nc": (
            [Overlap(inv_a=-1 / 1.1, r_star=0.8, T=T, t_max=200.0, steps=1000) for T in (0.0, 0.01, 0.05, 0.1, 0.2)],
            overlaps,
        ),
        "fig13_high_t_decoherence.csv": (
            [
                Overlap(inv_a=x, r_star=0.8, T=T, t_max=120.0, steps=300, R=160.0, k_dense=3.4)
                for x, T in itertools.product((-1.5, 0.5), np.linspace(0.04, 0.8, 20).tolist())
            ],
            high_temperature_rates,
        ),
        "data_1702/fig15.csv": (
            [Overlap(inv_a=x, r_star=0.8, T=0.1, t_max=220.0, steps=440) for x in np.linspace(-4.0, 4.0, 33).tolist()],
            fitted_rates,
        ),
        "data_1702/fig17b.nc": (
            [experiment(inv_a=-2.1, T=0.16, t_max=250.0, steps=300, signal=x) for x in ("ramsey", "spin_echo")],
            overlaps,
        ),
        "data_1702/fig17c.nc": (
            [
                experiment(inv_a=-0.15, T=0.2, t_max=40.0, steps=320, signal="spin_echo", inv_a_init=x)
                for x in (None, -3.0)
            ],
            overlaps,
        ),
        "data_1702/fig18.nc": (
            [rf(inv_a=0.05, r_star=0.8, T=0.1, inv_a_init=x) for x in (None, -6.0, -2.0, -0.05, 2.0)],
            partial(cuts, np.linspace(-1.5, 2.0, 701), [
                {"eta": 0.005}, *({"sigma": x} for x in (0.01, 0.01, 0.025, 0.025))
            ]),
        ),
        "data_1702/fig19.csv": (
            Overlap(inv_a=-4.0, r_star=0.0, T=0.01, t_max=40.0, steps=10000, R=120.0, k_dense=16.5, k_max=2000.0,
                    n_uv=60, inv_a_init=-0.5),
            tail,
        ),
        "data_1702/fig20.nc": (
            [dip(r_star=1.1, T=0.2, t_max=100.0, steps=400, R=240.0, k_dense=2.5, k_max=1800.0)], overlaps
        ),
    }


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        pdf, webp = HERE / f"repro_1702_{name}.pdf", ASSETS / f"repro_1702_{name}.webp"
        plotting.savefig(draw(*(read_data(HERE / source) for source in sources)), pdf, webp=webp, close=True)


def main(options: SweepOptions) -> None:
    make_files(files(), HERE, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
