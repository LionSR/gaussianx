r"""Figs. 2 to 6 of `arXiv:2006.03032`: filtered energies and magnetization of a fermion Ising chain.

    python benchmarks/energy_filter/reproduce_2006_03032.py --workers 6      # sample the magnetization
    python benchmarks/energy_filter/reproduce_2006_03032.py --stage collect  # write the tables and draw

`README.md` explains the settings. Energies are those of the whole chain, and the magnetization is per site.
"""

from functools import partial, reduce
from math import pi, sqrt
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from figures_2006 import draw_fig2, draw_fig3, draw_fig4, draw_fig5, draw_fig6
from gaussianx.experiment import Config, Run, SweepOptions, make_files, run_cli
from gaussianx.gaussian.fermions import fock_pair_table
from gaussianx.lattice import PeriodicLattice
from gaussianx.models.filter_sampling import filter_state, sample_chains
from gaussianx.models.ising_filter import (
    canonical_magnetization,
    filter_fock,
    filtered_magnetization,
    momentum_modes,
    quasiparticle_modes,
)
from gaussianx.observable.mcmc import diagnostics
from gaussianx.observable.spectra import cosine_filter, cosine_power

HERE = Path(__file__).resolve().parent
MODELS = {  # sites N, coupling g and field h
    (4, "a"): (20, 1.0, 2.0),
    (4, "b"): (20, 2.0, 1.0),
    (5, "a"): (100, 1.0, 2.0),
    (5, "b"): (100, 2.0, 1.0),
    (6, "a"): (100, 0.3, 0.8),
    (6, "b"): (100, 0.4, 0.4),
}


# ---------------------------------------------------------------------------
# Random states, Figs. 2 and 3
# ---------------------------------------------------------------------------


def random_states() -> pd.DataFrame:
    """Weight and energy shift per site of 50 random momentum states under the filters of both figures."""
    N = 100
    occupations = np.random.default_rng(200603032).integers(2, size=(50, N))

    def filtered(delta, r=None):
        scale = None if r is None else r * sqrt(N)
        mean, weight, energy = filter_fock(occupations, 1.0, 2.0, delta, scale=scale)
        return mean, weight, energy - mean / N

    mean, D, shift01 = filtered(0.1)
    columns = {"E2": mean, "D": D, "D_r1": filtered(0.1, r=1)[1], "D_r04": filtered(0.1, r=0.4)[1], "E3": mean}
    columns |= {"shift1": filtered(1.0)[2], "shift1_r1": filtered(1.0, r=1)[2], "shift01": shift01}
    return pd.DataFrame(columns | {"occupation": ["".join(map(str, bits)) for bits in occupations]})


# ---------------------------------------------------------------------------
# Magnetization, Figs. 4 to 6
# ---------------------------------------------------------------------------

CHAINS, MOVES = 16, 400_000


class Sampling(Config):
    """Metropolis sampling of the magnetization over momentum states. D is the weight of a state under the filter.

    At a fixed `energy` E of the filter the probability of a state is proportional to D. At an inverse temperature
    `beta` it is proportional to exp(-beta E) D, and the energies E from -N to N in steps of 0.5 are sampled as well.
    A move changes one occupation number, or in half of the cases at a given `beta` the energy by one step.
    """

    N: int
    g: float
    h: float
    delta: float
    smallest: float  # states with a smaller D are rejected
    seed: int
    energy: float | None = None
    beta: float | None = None
    chains: int = CHAINS
    warmup: int = MOVES // 10
    moves: int = MOVES

    def compute(self, run: Run) -> dict:
        rng = np.random.default_rng(self.seed)
        lattice = PeriodicLattice.chain(self.N)
        normal, pairing = momentum_modes(lattice, self.g, self.h)
        times, weights = cosine_filter(self.N, self.delta)
        modes, table = fock_pair_table(normal, pairing, lattice.q_neg_idx, times)
        thermal = self.beta is not None
        energies = np.arange(-self.N, self.N + 0.5, 0.5) if thermal else np.array([self.energy])
        kernels = weights * jnp.exp(1j * energies[:, None] * times)

        # Every chain starts from the one of 256 random states with the largest weight. Their occupations are those of
        # a Gibbs state without pairing, at the inverse temperature `beta` or at the one with the mean energy `energy`.
        tilt = self.beta
        if not thermal:
            tilts = np.linspace(0, 10, 1001)
            tilt = np.interp(-self.energy, 0.5 * np.tanh(0.5 * np.outer(tilts, normal)) @ normal, tilts)
        shape = (self.chains, 256)
        occupied = rng.random((*shape, self.N)) * (1 + np.exp(tilt * normal)) < 1
        index = abs(energies - ((occupied - 0.5) @ normal)[..., None]).argmin(axis=-1)
        codes = occupied[..., np.asarray(modes)] @ np.array([1, 2])
        states = codes.reshape(-1, len(modes)), index.ravel()
        D = jax.lax.map(lambda state: filter_state(table, kernels, *state).mass, states)
        first = np.arange(self.chains), np.asarray(D).reshape(shape).argmax(axis=1)

        shape = (self.chains, self.warmup + self.moves)
        moves = rng.integers(self.N, size=shape)
        if thermal:
            moves = np.where(rng.random(shape) < 0.5, moves, self.N + rng.integers(2, size=shape))
        series, drift = sample_chains(
            table, kernels, energies, codes[first], index[first], moves, np.log(rng.random(shape)),
            self.beta if thermal else 0.0, self.smallest,
        )  # fmt: skip
        particles, steps, accepted = (np.asarray(values)[:, self.warmup :] for values in series[:3])
        found = diagnostics(particles / self.N)
        return {
            "magnetization": found.pop("mean"),
            **found,
            "accepted": accepted.mean(),
            "energy": energies[steps].mean(),
            "drift": drift.max(),
        }


CURVE = ["figure", "panel", "kind", "delta"]
PUBLISHED = pd.read_csv(HERE / "published.csv")
SYMBOLS = PUBLISHED[PUBLISHED["kind"].isin(["mc", "cutoff"])]
SYMBOLS = SYMBOLS.assign(smallest=np.where(SYMBOLS["kind"] == "cutoff", 1e-2, 1e-8))
ORDINARY = SYMBOLS[SYMBOLS["kind"] == "mc"]
SCAN = pd.concat([ORDINARY.assign(smallest=smallest) for smallest in (0, 1e-2, 1e-4, 1e-5, 1e-6, 1e-7)])


def chains(symbols: pd.DataFrame) -> list[Sampling]:
    """The sampling for every symbol. Its row in the published table is the seed."""
    configs = []
    for row in symbols.itertuples():
        N, g, h = MODELS[row.figure, row.panel]
        place = {"beta" if row.figure == 6 else "energy": row.coordinate}
        configs.append(Sampling(N=N, g=g, h=h, delta=row.delta, smallest=row.smallest, seed=row.Index, **place))
    return configs


def sampled(symbols: pd.DataFrame, runs: list[Run]) -> pd.DataFrame:
    """The symbols with the results of the sampling.

    `mcse` is the statistical error of the magnetization, `ess` the effective number of samples, and `rhat` the
    Gelman-Rubin ratio of the chains. `accepted` is the fraction of accepted moves, `energy` the mean of the energy E,
    and `drift` the largest rounding error of the amplitudes, which every accepted move updates.
    """
    names = ("magnetization", "mcse", "ess", "rhat", "accepted", "energy", "drift")
    return symbols.assign(**{name: [run.metrics[name] for run in runs] for name in names})


def all_sums(values) -> np.ndarray:
    """The sums of plus or minus half of every value, for all choices of the signs."""
    return reduce(lambda sums, value: np.concatenate([sums - value / 2, sums + value / 2]), values, np.zeros(1))


def over_levels(panel: str, energies, weight) -> np.ndarray:
    """Magnetization of 20 sites as a sum over all 2^20 eigenstates, whose weight is a function of H - E."""
    N, g, h = MODELS[4, panel]
    gap, direction = quasiparticle_modes(N, g, h)
    levels, magnetization = all_sums(gap), 0.5 + all_sums(direction) / N
    weights = weight(levels - np.asarray(energies)[:, None])
    return weights @ magnetization / weights.sum(axis=1)


def exact(figure: int, panel: str, delta: float, places) -> np.ndarray:
    """Magnetization of all eigenstates under the filter at the given energies, or of the Gibbs states in Fig. 6."""
    if figure == 6:
        return np.asarray(canonical_magnetization(*MODELS[figure, panel], places))
    return np.asarray(filtered_magnetization(*MODELS[figure, panel], places, float(delta))[0])


def magnetization(runs: list[Run]) -> pd.DataFrame:
    """Our values for the rows of `published.csv`, and for the symbols also the exact values.

    The rows of the kind `lobe` belong to a check of the squares in Fig. 4. They leave out the states for which the
    argument of the cosine in the filter lies outside of the interval from -pi / 2 to pi / 2.
    """
    parts = []
    symbols = sampled(SYMBOLS, runs)
    for (figure, panel, kind, delta), rows in PUBLISHED.groupby(CURVE, sort=False):
        places = rows["coordinate"].values
        if kind == "line":
            rows = rows.assign(magnetization=exact(figure, panel, delta, places))
        elif kind == "dotted":
            rows = rows.assign(magnetization=over_levels(panel, places, lambda x: np.exp(-(x**2) / 2)))
        else:
            rows = symbols.loc[rows.index].assign(exact=exact(figure, panel, delta, places))
        parts.append(rows)
        if (figure, kind, delta) == (4, "mc", 4):
            one = over_levels(panel, places, lambda x: (np.cos(x / 20) * (abs(x) < 10 * pi)) ** cosine_power(20, 4))
            parts.append(rows[[*CURVE, "coordinate"]].assign(kind="lobe", magnetization=one))
    return pd.concat(parts)


# ---------------------------------------------------------------------------
# Agreement and figures
# ---------------------------------------------------------------------------


def root_mean_square(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def spread() -> pd.DataFrame:
    """Root mean squares over the 50 states of Figs. 2 and 3, whose published states are not the same as ours."""
    quantities = ["D_r1 - D", "D_r04 - D", "shift01", "shift1", "shift1_r1 - shift1"]
    tables = {"published": pd.read_csv(HERE / "paper.csv"), "calculated": pd.read_csv(HERE / "filter.csv")}
    columns = {name: [root_mean_square(table.eval(q)) for q in quantities] for name, table in tables.items()}
    return pd.DataFrame({"quantity": quantities, **columns})


def agreement() -> pd.DataFrame:
    """Differences of our values from the published ones in every curve, for every smallest weight.

    `chi2` is the mean square in units of the statistical error of the difference. The error of our values is the
    `mcse` in `magnetization.csv`, for every smallest weight. A published symbol has 10^5 samples, and we take its error
    to be that of one of our chains with this length.
    """
    place, curve = [*CURVE, "coordinate"], [*CURVE, "smallest"]
    ours, scan = (pd.read_csv(HERE / name) for name in ("magnetization.csv", "thresholds.csv"))
    published = PUBLISHED.merge(ours[[*place, "mcse"]], on=place)
    table = pd.concat([ours, scan]).merge(published, on=place, suffixes=("", "_published"))
    table["difference"] = table["magnetization"] - table["magnetization_published"]
    table["ratio"] = table["difference"] / (table["mcse_published"] * sqrt(1 + CHAINS * MOVES / 1e5))
    return pd.DataFrame(
        {
            **dict(zip(curve, key, strict=True)),
            "points": len(rows),
            "rms": root_mean_square(rows["difference"]),
            "largest": rows["difference"].abs().max(),
            "chi2": root_mean_square(rows["ratio"]) ** 2,
        }
        for key, rows in table.groupby(curve, sort=False, dropna=False)
    )


def plot() -> None:
    states, table = pd.read_csv(HERE / "filter.csv"), pd.read_csv(HERE / "magnetization.csv")
    for number, draw, data in (
        (2, draw_fig2, states),
        (3, draw_fig3, states),
        (4, draw_fig4, table),
        (5, draw_fig5, table),
        (6, draw_fig6, table),
    ):
        draw(data, HERE / f"figures/fig{number}.pdf")


FILES = {
    "filter.csv": (None, random_states),
    "magnetization.csv": (chains(SYMBOLS), magnetization),
    "thresholds.csv": (chains(SCAN), partial(sampled, SCAN)),
    "spread.csv": (None, spread),
    "agreement.csv": (None, agreement),
}


def main(options: SweepOptions) -> None:
    make_files(FILES, HERE, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
