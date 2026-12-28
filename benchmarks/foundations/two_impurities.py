r"""Two spins in one chain: a singlet of the two spins, or screening of each of them by the electrons.

    python benchmarks/foundations/two_impurities.py                  # 72 ground states, two minutes
    python benchmarks/foundations/two_impurities.py --stage collect  # the tables and the figure

This is not a published calculation. It uses the decoupling of two spins from `arXiv:1805.05190` in the baths of
`arXiv:1801.05825` (free electrons) and `arXiv:2501.05562` (electrons with an attraction).
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaussianx import lattice, minimizers, plotting
from gaussianx.experiment import Config, SweepOptions, make_files, read_data, records, run_cli
from gaussianx.models.kondo_parity import TwoImpurityKondoHamiltonian, two_impurity_kondo_seed

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/foundations_u3"

# Attraction U and exchange J. A single spin in the attractive chain is screened above J = 1.91.
COUPLINGS = [(0.0, 1.4), (0.0, 2.0), (2.0, 1.4), (2.0, 2.6)]
DISTANCES = range(1, 17)
PROFILES = 5  # distance of the spins in the table of profiles


class Pair(Config):
    """Lowest state of the ansatz for two spins at the distance R around the middle of a half-filled chain."""

    U: float
    J: float
    R: int
    shift: int = 0  # of both spins to the right
    L: int = 60

    @property
    def sites(self) -> tuple[int, int]:
        left = (self.L - 1 - self.R) // 2 + self.shift
        return left, left + self.R

    def compute(self, run):
        hopping = lattice.open_chain_hopping(self.L)
        bath = hopping + 0.5 * self.U * jnp.eye(self.L)  # the attraction shifts the levels away from half filling
        # Its default sector holds all states of total spin zero and none of total spin one.
        H = TwoImpurityKondoHamiltonian(bath, jnp.array(self.sites), jnp.array(self.J), jnp.array(self.U))

        j = np.arange(self.L)
        reversed_between = np.sign((j - self.sites[0]) * (j - self.sites[1]))  # -1 between the spins, 0 at them
        gap = 0.4 if self.U > 0 else 0.05
        starts = [two_impurity_kondo_seed(hopping, self.sites, delta0=gap * sign) for sign in (1, reversed_between)]
        starts = jax.tree.map(lambda *leaves: jnp.stack(leaves), *starts)
        found = minimizers.minimize_multistart(H, starts, tol=1e-7, max_steps=3000).checked()

        electrons, pairing = H.spin_correlations(found.value).chi, H.pairing_profile(found.value)
        metrics = {
            "energy": found.objective,
            "other_spin": H.impurity_correlation(found.value),
            "all_electrons": electrons.sum(),
            "residual": found.residual,
        }
        profiles = {"electrons": electrons, "pairing": pairing * jnp.sign(pairing[0])}  # the total sign is arbitrary
        return {name: float(value) for name, value in metrics.items()}, profiles


PAIRS = [Pair(U, J, R) for U, J in COUPLINGS for R in DISTANCES]
# At odd distances the spins sit symmetrically about the middle. One site away their surroundings differ.
SHIFTED = [Pair(0.0, 1.4, R, shift=1) for R in DISTANCES if R % 2]


def correlations(runs) -> pd.DataFrame:
    """Correlations of the first spin with the other one and with all electrons. In a singlet they add up to -3/4."""
    table = pd.DataFrame(records(runs))
    table["sum"] = table["other_spin"] + table["all_electrons"]
    table = table[["U", "J", "R", "shift", "energy", "other_spin", "all_electrons", "sum", "residual"]]
    return table.round({"energy": 10, "other_spin": 8, "all_electrons": 8, "sum": 8, "residual": 12})


def profiles(runs) -> pd.DataFrame:
    """Correlation of the first spin with the electrons on every site, counted from this spin, and the pairing there."""
    rows = []
    for run in runs:
        site = np.arange(run.config.L) - run.config.sites[0]
        rows.append(pd.DataFrame({"U": run.config.U, "J": run.config.J, "site": site} | run.load_arrays()))
    return pd.concat(rows).round(8)


@plotting.style()
def plot() -> None:
    table, profile = read_data(HERE / "two_impurities.csv"), read_data(HERE / "two_impurity_profiles.csv")
    panels, line = [[0, 1, "profiles"], [2, 3, "profiles"]], {"ms": 2.5, "lw": 1}
    fig, axes = plt.subplot_mosaic(panels, figsize=(6.3, 3.4), width_ratios=(1, 1, 1.5))
    for k, (U, J) in enumerate(COUPLINGS):
        ax, rows = axes[k], table[(table["U"] == U) & (table["J"] == J)]
        ax.axhline(-0.75, color=plotting.GRAY, ls=":", lw=0.8)
        middle, moved = rows[rows["shift"] == 0], rows[rows["shift"] == 1]
        ax.plot(middle["R"], middle["other_spin"], "-o", color=plotting.BLUE, **line, label="with the other spin")
        ax.plot(middle["R"], middle["all_electrons"], "-s", color=plotting.RUST, **line, label="with all electrons")
        ax.plot(moved["R"], moved["other_spin"], "x", color=plotting.BLUE, ms=4, label="both spins one site further")
        ax.plot(moved["R"], moved["all_electrons"], "x", color=plotting.RUST, ms=4)
        ax.set(title=f"$U = {U:g}$, $J = {J}$", ylim=(-0.85, 0.1), xticks=(1, 6, 11, 16))
        ax.tick_params(labelbottom=k > 1, labelleft=k % 2 == 0)
    axes[2].set_xlabel("distance $R$"), axes[3].set_xlabel("distance $R$")
    fig.supylabel("correlation of the first spin", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower left", ncols=3, fontsize=6.5)

    ax = axes["profiles"]
    for (U, J), color, marker in zip(COUPLINGS[1:], (plotting.BLUE, plotting.TEAL, plotting.RUST), "o^s", strict=True):
        rows = profile[(profile["U"] == U) & (profile["J"] == J)]
        label = f"$U = {U:g}$, $J = {J}$"
        ax.plot(rows["site"], rows["electrons"], color=color, marker=marker, **line, label=label)
    # The pairing for the last of these couplings.
    ax.plot(rows["site"], rows["pairing"], ":", color=plotting.INK, lw=1, label=f"pairing, {label}")
    ax.set(title=f"with each site, $R = {PROFILES}$", xlabel="site, from the first spin", xlim=(-6.5, 11.5))
    ax.legend(fontsize=6)
    page = ASSETS / "repro_fig2_two_impurity_kondo_joint.webp"
    plotting.savefig(fig, HERE / "fig2_two_impurity_kondo_joint.pdf", webp=page, close=True)


FILES = {
    "two_impurities.csv": (PAIRS + SHIFTED, correlations),
    "two_impurity_profiles.csv": ([Pair(U, J, PROFILES) for U, J in COUPLINGS[1:]], profiles),
}


def main(options: SweepOptions) -> None:
    make_files(FILES, HERE, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
