r"""Fig. 2 and Theorem 1 of `arXiv:1206.3102`: spin flips on a ring of four sites, exactly and with Gaussian states.

    python benchmarks/kraus_hubbard/reproduce_1206_3102.py --stage collect  # write the tables and draw, 20 seconds
    python benchmarks/kraus_hubbard/reproduce_1206_3102.py --stage plot     # draw from the tables

`README.md` explains the method and the settings. The hopping is the unit of energy, and the modes of the down spins
come before those of the up spins. The tables use the names of `published_1206_3102_fig2.csv`: `dG_fro` and `drho_fro`
are the distances of the covariance matrices and of the states, `pur` is a purity, `nup` and `ndn` are the numbers of
up spins and of down spins, and `ex` and `fgs` stand for the exact and the Gaussian state.
"""

from functools import cache, partial
from math import inf, sqrt
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import qutip
from scipy.linalg import block_diag
from scipy.sparse import csr_array, csr_matrix
from scipy.sparse.linalg import expm_multiply

from digitize_1206_3102 import interval
from figures_1206 import draw_fig2
from gaussianx import dynamics, fock
from gaussianx.experiment import SweepOptions, draw_figures, make_files, run_cli
from gaussianx.lattice import rectangular_hopping
from gaussianx.operator import Hubbard

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_1206"
SITES, U, MU, KAPPA = 4, 4.0, -2.0, 1.0
LAST = 416  # time of the last published point


def model(space: fock.FermionFock) -> tuple[np.ndarray, csr_array]:
    """Hamiltonian of a ring, and the generator that acts on density matrices whose columns are stacked."""
    sites = space.n_modes // 2
    hopping = rectangular_hopping((sites,), t=-1.0, pbc=True) + MU * jnp.eye(sites)
    hamiltonian = np.asarray(fock.to_dense(Hubbard(hopping, U), space))
    annihilate, create = map(np.asarray, space.fermion_ops())
    flips = sqrt(KAPPA) * create[sites:] @ annihilate[:sites]
    H, *jumps = (qutip.Qobj(csr_matrix(matrix)) for matrix in (hamiltonian, *flips))
    return hamiltonian, qutip.liouvillian(H, jumps).data.as_scipy()


# ---------------------------------------------------------------------------
# Evolution on the ring
# ---------------------------------------------------------------------------


class Ring:
    """Density matrices that connect only states with equal numbers of down spins and equal numbers of up spins.

    The generator keeps the other entries at zero. They are left out, and a density matrix is a vector of the 4,900
    others. `exact` holds the evolution of the ground state at the times 0, 1, ..., `LAST`. `waves` holds the states
    with fixed occupation numbers of all momenta, one in every column, and `weights` their probabilities in the exact
    states. The Gaussian states in this problem are mixtures of the same states. The mean occupation numbers of the
    momenta determine them.
    """

    def __init__(self):
        self.space = space = fock.FermionFock(2 * SITES, spinful=True)
        self.occupied = np.asarray(space.occupations)
        spins = self.occupied.reshape(-1, 2, SITES).sum(axis=-1)
        row, column = np.nonzero((spins[:, None] == spins).all(axis=-1))
        self.diagonal = row == column

        hamiltonian, generator = model(space)
        kept = row + space.dim * column
        self.generator = generator[kept][:, kept]
        ground = np.linalg.eigh(hamiltonian)[1][:, 0]
        start = ground[row] * ground[column].conj()
        self.exact = expm_multiply(self.generator, start, start=0, stop=LAST, num=LAST + 1)

        fourier = np.fft.fft(np.eye(SITES)) / sqrt(SITES)
        lift = np.asarray(fock.orbital_lift(jnp.asarray(block_diag(fourier, fourier)), space))
        self.waves = lift[row] * lift[column].conj()
        self.weights = self.probabilities(self.exact)
        self.momenta = self.weights @ self.occupied
        self.purity = (abs(self.exact) ** 2).sum(axis=-1)

    def probabilities(self, states: np.ndarray) -> np.ndarray:
        """Probabilities of the states with fixed occupation numbers of all momenta."""
        return (states @ self.waves.conj()).real

    def gaussian(self, steps: float) -> np.ndarray:
        """Mean occupation numbers of the momenta in the Gaussian states at the times 1, 2, ..., `LAST`.

        A state evolves exactly during the time 1 / `steps`. Then the Gaussian state with the same occupation numbers
        takes its place. The second axis stands for two initial states: the ground state, and the Gaussian state with
        its occupation numbers. For infinitely many steps, both lead to the solution that `README.md` derives.
        """
        start = self.momenta[0]
        if steps == inf:
            final = np.repeat([0.0, 1.0], SITES)
            decay = 2 / (2 + KAPPA * np.arange(1, LAST + 1))
            return final + (np.stack([start, start]) - final) * decay[:, None, None]
        after = self.probabilities(expm_multiply(self.generator / steps, self.waves).T) @ self.occupied

        def step(occupation, _=None):
            return fock.occupation_probabilities(occupation, self.space) @ after

        begin = self.probabilities(expm_multiply(self.generator / steps, self.exact[0])) @ self.occupied
        times = dynamics.strided(LAST * steps - 1)[0]
        _, samples = dynamics.record_steps(step, jnp.stack([begin, step(start)]), times, lambda occupation: occupation)
        return np.asarray(samples[steps - 1 :: steps])

    def compare(self, occupation: np.ndarray) -> pd.DataFrame:
        """Distances of Gaussian states from the exact ones, and their purities and numbers of spins.

        Every row of `occupation` has the mean occupation numbers of the momenta at one time, the last row at `LAST`.
        """
        times = slice(LAST + 1 - len(occupation), LAST + 1)
        purity = (occupation**2 + (1 - occupation) ** 2).prod(axis=-1)
        weights = np.asarray(fock.occupation_probabilities(occupation, self.space))
        down, up = occupation.reshape(-1, 2, SITES).sum(axis=-1).T
        curves = {
            "dG_fro": np.sqrt(8 * ((occupation - self.momenta[times]) ** 2).sum(axis=-1)),
            "drho_fro": np.sqrt(self.purity[times] + purity - 2 * (weights * self.weights[times]).sum(axis=-1)),
            "pur_fgs": purity,
            "nup_fgs": up,
            "ndn_fgs": down,
        }
        return pd.DataFrame(curves, index=pd.RangeIndex(times.start, times.stop, name="t"))


ring = cache(Ring)


# ---------------------------------------------------------------------------
# Fig. 2
# ---------------------------------------------------------------------------

STEPS = 20  # steps per unit of time in the published curves
PUBLISHED = pd.read_csv(HERE / "published_1206_3102_fig2.csv")
LATER = PUBLISHED[PUBLISHED["elapsed"] > 0].astype({"elapsed": int})


def correlations() -> pd.DataFrame:
    """Mean of n_up on the first site times n_down on the site x in the ground state (`af_init`), and of n_up on the
    first site times n_up on the site x at the time `LAST` (`fm_final`)."""
    down, up = ring().occupied.reshape(-1, 2, SITES).swapaxes(0, 1)
    first, last = ring().exact[[0, -1]][:, ring().diagonal].real * up[:, 0]
    return pd.DataFrame({"x": range(1, SITES + 1), "af_init": first @ down, "fm_final": last @ up})


def evolution() -> pd.DataFrame:
    """The curves of the panels (b) to (d). The Gaussian state at t = 0 is the maximally mixed one."""
    down, up = ring().momenta.reshape(-1, 2, SITES).sum(axis=-1).T
    gaussian = np.vstack([np.full(2 * SITES, 0.5), ring().gaussian(STEPS)[:, 0]])
    return ring().compare(gaussian).assign(pur_ex=ring().purity, nup_ex=up, ndn_ex=down).reset_index()


def rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def time_steps() -> pd.DataFrame:
    """Root mean square of the differences from the published curves for several numbers of steps per unit of time.

    The column `first` names the initial state, which is the ground state ("exact") or its Gaussian state ("gaussian").
    """
    rows = []
    for steps in (1, 2, 5, 10, 15, 18, 19, 20, 21, 22, 25, 30, 50, 100, inf):
        for first, occupation in zip(("exact", "gaussian"), ring().gaussian(steps).swapaxes(0, 1)):
            ours = ring().compare(occupation)
            groups = LATER[LATER["quantity"].isin(ours.columns)].groupby("quantity", sort=False)
            errors = {name: rms(ours.loc[xy["elapsed"], name] - xy["published"].values) for name, xy in groups}
            rows.append({"steps": steps, "first": first, **errors})
    return pd.DataFrame(rows)


def agreement() -> pd.DataFrame:
    """Differences from the published points without t = 0, and the value of 1/12 point, to which they are rounded."""
    curves = pd.read_csv(DATA / "evolution.csv", index_col="t")
    sites = pd.read_csv(DATA / "correlations.csv", index_col="x")
    later = PUBLISHED[PUBLISHED["elapsed"] != 0]  # with the points of panel (a), which have no time
    rows = []
    for (panel, name), points in later.groupby(["panel", "quantity"], sort=False):
        ours = sites.loc[points["x"], name] if panel == "a" else curves.loc[points["elapsed"], name]
        difference = ours.values - points["published"]
        rows.append((panel, name, len(points), rms(difference), abs(difference).max(), interval(panel, 1 / 12)))
    return pd.DataFrame(rows, columns=["panel", "quantity", "points", "rms", "largest", "spacing"])


# ---------------------------------------------------------------------------
# Theorem 1
# ---------------------------------------------------------------------------


def metrics() -> pd.DataFrame:
    """Largest error in the rates of all mean values <c_k c_l> after the projection with the metric `alpha`.

    The density matrix of two sites is proportional to exp(-K), and its rate of change is projected on the derivatives
    with respect to the coefficients of the products i c_k c_l of two Majorana operators in K. In the column `gaussian`
    the operator K contains only such products, and in the column `interacting` also an interaction.
    """
    space = fock.FermionFock(4, spinful=True)
    generator = model(space)[1]
    majorana = np.concatenate([np.asarray(operators) for operators in space.majorana_ops()])
    first, second = np.triu_indices(len(majorana), 1)
    products = 1j * majorana[first] @ majorana[second]
    down, up = np.asarray(space.occupations).reshape(-1, 2, 2).swapaxes(0, 1)
    doublons = np.diag((down * up).sum(axis=-1))
    coefficients = np.random.default_rng(7).normal(size=len(products)) / 4

    def density(coefficients, strength):
        matrix = jax.scipy.linalg.expm(-jnp.tensordot(coefficients, products, axes=1) - strength * doublons)
        return matrix / jnp.trace(matrix).real

    table = {"alpha": [0.0, 0.25, 0.5], "gaussian": [], "interacting": []}
    for name, strength in (("gaussian", 0.0), ("interacting", 0.5)):
        rho = np.asarray(density(coefficients, strength))
        change = (generator @ rho.T.ravel()).reshape(rho.shape).T
        tangent = np.moveaxis(jax.jacfwd(density)(coefficients, strength), -1, 0)
        weight, vectors = np.linalg.eigh(rho)
        rotated, target = (vectors.conj().T @ matrix @ vectors for matrix in (tangent, change))
        for alpha in table["alpha"]:
            metric = np.outer(weight**-alpha, weight ** (alpha - 1))
            dual = rotated.conj() * (metric + metric.T) / 2
            gram = np.einsum("aij,bij->ab", dual, rotated).real
            rates = np.linalg.solve(gram, np.einsum("aij,ij->a", dual, target).real)
            error = np.tensordot(rates, tangent, axes=1) - change
            table[name].append(abs(np.einsum("aij,ji->a", products, error)).max())
    return pd.DataFrame(table)


FILES = {
    "correlations.csv": (None, correlations),
    "evolution.csv": (None, evolution),
    "time_steps.csv": (None, time_steps),
    "agreement.csv": (None, agreement),
    "metrics.csv": (None, metrics),
}
FIGURES = {"fig2": (draw_fig2, "correlations.csv", "evolution.csv")}
plot = partial(draw_figures, FIGURES, DATA, HERE / "repro_1206_{}.pdf")


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
