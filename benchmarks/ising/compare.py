"""Compare states of netketx with the exact Gibbs and Rényi-2 states of the open Ising chain.

`spin.py` writes `vmc.csv` in the environment of netketx. The packages share only this table.
"""

from functools import partial
from pathlib import Path
from typing import Literal

import jax
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaussianx import plotting
from gaussianx.experiment import SweepOptions, make_files, run_cli
from gaussianx.models.ising import OpenIsingChain, at_energy, gibbs_observables, renyi2_observables

HERE = Path(__file__).resolve().parent
CHAIN = OpenIsingChain(L=8, J=1.0, h=1.0)
BETAS = np.r_[np.arange(81) / 10, 8 * 2 ** (np.arange(1, 7) / 2), np.inf]
ENSEMBLES = {"gibbs": gibbs_observables, "renyi2": renyi2_observables}
ENTROPY = {"gibbs": "entropy", "renyi2": "renyi2"}  # the entropy in the free energy of each ensemble


def ground_energy() -> float:
    return -float(CHAIN.singular_values().mean())


def exact(ensemble: str) -> pd.DataFrame:
    """Averages of one ensemble at all inverse temperatures."""
    return pd.DataFrame(ENSEMBLES[ensemble](CHAIN, BETAS)).round(12).replace(-0.0, 0.0)


def agreement() -> pd.DataFrame:
    """The errors of the trained states: variational, against both ensembles at equal energy, and of the sampling."""
    states = pd.read_csv(HERE / "vmc.csv")
    table = states[["ensemble", "beta", "seed", "energy"]].copy()
    # beta (f - f_exact), for the ground state the error of the energy
    table["excess"] = states["energy"] - ground_energy()
    for name, entropy in ENTROPY.items():
        rows = states[states["ensemble"] == name]
        best = pd.DataFrame(ENSEMBLES[name](CHAIN, rows["beta"].to_numpy()), index=rows.index)
        excess = rows["beta"] * (rows["energy"] - best["energy"]) - (rows[entropy] - best[entropy])
        table.loc[rows.index, "excess"] = excess
    for name, observables in ENSEMBLES.items():
        same_energy = pd.DataFrame(at_energy(observables, CHAIN, states["energy"].to_numpy()))
        for average in ("mx", "zz", "renyi2"):
            table[f"{average}_minus_{name}"] = states[average] - same_energy[average]
    for average in ("energy", "mx", "zz"):  # sampled minus exact, in standard errors
        table[f"{average}_sigmas"] = (states[f"{average}_sampled"] - states[average]) / states[f"{average}_error"]
    return table.round(8)


def plot() -> None:
    states = pd.read_csv(HERE / "vmc.csv")
    looks = {"gibbs": (plotting.BLUE, "-", "o", "Gibbs"), "renyi2": (plotting.RUST, "--", "s", "Rényi-2")}
    with jax.enable_x64(), plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.5), sharex=True)
        lowest = ground_energy()
        above = np.geomspace(3e-3, -lowest, 800)
        gibbs = at_energy(gibbs_observables, CHAIN, lowest + above)
        for name, (color, line, marker, label) in looks.items():
            curve = at_energy(ENSEMBLES[name], CHAIN, lowest + above)
            points = states[states["ensemble"] == name]
            gibbs_at_points = at_energy(gibbs_observables, CHAIN, points["energy"].to_numpy())
            exact_style = dict(ls=line, color=color, label=f"{label}, exact")
            trained_style = dict(ls="none", marker=marker, ms=4, color=color, mfc="white", label=f"{label}, trained")
            for ax, average, reference in (
                (axes[0], "mx", 0.0),
                (axes[0], "zz", 0.0),
                (axes[1], "mx", 1.0),
                (axes[2], "renyi2", 1.0),
            ):
                ax.plot(above, curve[average] - reference * gibbs[average], **exact_style)
                difference = points[average] - reference * gibbs_at_points[average]
                ax.plot(points["energy"] - lowest, difference, **trained_style)
        axes[0].text(4e-3, 0.65, "$m_x$")
        axes[0].text(4e-3, 0.47, "$C_{zz}$")
        axes[0].set(title="Averages", xscale="log")
        axes[1].set(title="$m_x$ minus Gibbs", xlabel="Energy above the ground state $(E - E_0) / L$")
        axes[2].set(title="$S_2 / L$ minus Gibbs")
        fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=4)
        plotting.savefig(fig, HERE / "comparison.pdf", close=True)


FILES = {
    "gibbs.csv": (None, partial(exact, "gibbs")),
    "renyi.csv": (None, partial(exact, "renyi2")),
    "agreement.csv": (None, agreement),
}


class Options(SweepOptions):
    stage: Literal["run", "collect", "plot"] = "collect"


def main(options: Options) -> None:
    make_files(FILES, HERE, options, plot=plot)


if __name__ == "__main__":
    run_cli(Options, main)
