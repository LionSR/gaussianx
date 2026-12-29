r"""Compute Figs. 1 and 2 of `arXiv:1609.00735` and the ground energies in its Eq. (175).

    python benchmarks/bravyi_gosset/reproduce_1609_00735.py --workers 3      # compute the runs
    python benchmarks/bravyi_gosset/reproduce_1609_00735.py --stage collect  # the tables and the figures
    python benchmarks/bravyi_gosset/reproduce_1609_00735.py --stage plot     # only the figures

Needs the extra `tn` for the exact energies.
"""

from collections.abc import Iterator, Sequence
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.special import ellipj, ellipk

from digitize_1609_00735 import COUPLINGS, DEGREES, SIZES
from gaussianx import minimizers, operator, plotting, tn, vqs
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, records, run_cli
from gaussianx.results import SolveResult

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


# ---------------------------------------------------------------------------
# Fig. 1: rational approximations of the square root
# ---------------------------------------------------------------------------


def published_error(omega: float, degree: int) -> float:
    r"""Largest relative error on $[\omega, 1]$ of an approximation of $\sqrt{x}$ by $x P(x) / Q(x)$, Eq. (69).

    The roots of the two polynomials follow from elliptic functions, Eqs. (67) and (68). In the published curves
    their parameter $m$ is $\mu = \sqrt{1 - \omega}$, the modulus, and not its square. The factor in front of
    $P(x)$ makes the errors at both ends of the interval equal in size.
    """
    m = np.sqrt(1 - omega)
    sn, cn, _, _ = ellipj(np.arange(1, 2 * degree + 1) * ellipk(m) / (2 * degree + 1), m)
    roots = omega * (sn / cn) ** 2
    x = np.geomspace(omega, 1, 4001)[:, None]
    ratio = np.prod((x + roots[1::2]) / (x + roots[::2]), axis=1) * np.sqrt(x[:, 0])
    return np.abs(2 * ratio / (ratio[0] + ratio[-1]) - 1).max()


def optimal_error(omega: float, degree: int) -> float:
    r"""The same error for $m = \mu^2$, Zolotarev's approximation, in a closed form without rounding errors."""
    m, order = 1 - omega, 2 * degree + 1
    sn = ellipj(np.arange(1, order, 2) * ellipk(m) / order, m)[0]
    modulus = m ** (order / 2) * np.prod(sn**4)
    return (modulus / (1 + np.sqrt(1 - modulus**2))) ** 2


def square_root() -> pd.DataFrame:
    """Errors as published, and with the right parameter of the elliptic functions (`optimal`)."""
    omega = np.geomspace(1e-6, 1e-2, 81)
    return pd.concat(
        pd.DataFrame({"panel": "1", "curve": f"d={d}{name}", "x": omega, "y": [error(end, d) for end in omega]})
        for name, error in (("", published_error), (" optimal", optimal_error))
        for d in DEGREES
    )


# ---------------------------------------------------------------------------
# Fig. 2 and Eq. (175): ground energies of a Majorana ring with an impurity
# ---------------------------------------------------------------------------


def impurity_ring(n: int, U: float | jax.Array) -> operator.OperatorSum:
    r"""$i \sum_j c_j c_{j+1} + U a_0^\dagger a_0 a_1^\dagger a_1$ on a ring of $2n$ Majorana modes.

    Each fermionic mode $a_r$ consists of $c_{2r+1} = a_r + a_r^\dagger$ and $c_{2r+2} = -i (a_r - a_r^\dagger)$.
    """
    right = jnp.roll(jnp.eye(n), 1, axis=1)  # from mode r to r + 1
    W = jnp.zeros((n, n)).at[jnp.array([0, 1]), jnp.array([1, 0])].set(U)
    return (
        operator.fermion_quadratic_word(2 * jnp.eye(n) - right - right.T)
        + operator.fermion_quadratic_word(right.T - right, kind="fermion_pairing")
        + operator.fermion_density_density_word(W)
        - float(n)
    )


@partial(jax.jit, static_argnames="n")
def gaussian_energies(n: int, U: float, seeds: jax.Array) -> tuple[SolveResult, SolveResult]:
    """Minimize the energy of one Gaussian state, and of two from every seed."""
    H = impurity_ring(n, U)
    one = minimizers.minimize(H, vqs.HFBKet.vacuum(n), tol=1e-9, max_steps=1000)
    first = vqs.GaussianSum.from_branches(jnp.ones(1), [one.value])
    settings = {"strategy": "boutin_bauer", "target_branches": 2, "tol": 1e-9, "max_steps": 20_000}
    two = jax.lax.map(lambda seed: minimizers.minimize_gaussian_sum(H, first, seed=seed, **settings), seeds)
    return one, two


class Ring(Config):
    """Ground energy from DMRG with two bond dimensions, and lowest energies of one and of two Gaussian states.

    The second state starts as a random rotation of the first. We keep the lowest result of `starts` such rotations.
    `spread` is the difference between the highest and the lowest energy of two states that they give, and `converged`
    the number of starts that reach the tolerance.
    """

    n: int
    U: float
    bonds: tuple[int, int] = (96, 144)
    starts: int = 3

    def compute(self, run: Run) -> dict[str, float]:
        n, row, psi = self.n, {}, None
        folded = [site % n for r in range(n) for site in (1 + r, -r)][:n]  # keeps neighbors on the ring close
        for bond, name in zip(self.bonds, ("coarse", "exact"), strict=True):
            settings = {"max_bond": bond, "cutoffs": 1e-15, "tol": 1e-11, "max_sweeps": 20, "site_order": folded}
            found = tn.solve_dmrg2(impurity_ring(n, self.U), [tn.SpinlessFermionSite()] * n, p0=psi, **settings)
            psi, row[name] = found.value, found.checked().objective

        one, two = gaussian_energies(n, self.U, jnp.arange(self.starts))
        lowest = jax.tree.map(lambda x: x[jnp.argmin(two.objective)], two).checked()
        row |= {"one_state": one.checked().objective, "two_states": lowest.objective}
        row |= {"spread": jnp.ptp(two.objective), "converged": two.converged.sum()}
        row |= {"gradient": lowest.residual, "steps": lowest.steps}
        return {name: float(value) for name, value in row.items()}


def energies(runs: Sequence[Run]) -> pd.DataFrame:
    """The energies next to the published ones."""
    table = pd.DataFrame(records(runs))[["n", "U", "exact", "one_state", "two_states"]]
    published = read_data(DATA / "published.csv").query("panel == 'eq175'")
    listed = {(row.x, row.curve): row.y for row in published.itertuples()}
    return table.assign(published=[listed.get((n, f"U={U:g}")) for n, U in zip(table["n"], table["U"], strict=True)])


def distances(runs: Sequence[Run]) -> pd.DataFrame:
    """Distances of the lowest energies of one and of two Gaussian states from the ground energy."""
    table = pd.DataFrame(records(runs))
    return pd.concat(
        pd.DataFrame({"panel": "2", "curve": f"chi={chi} U={U:g}", "x": ring["n"], "y": ring[name] - ring["exact"]})
        for chi, name in ((1, "one_state"), (2, "two_states"))
        for U, ring in table.groupby("U", sort=False)
    )


def convergence(runs: Sequence[Run]) -> pd.DataFrame:
    table = pd.DataFrame(records(runs))
    table["coarse"] -= table["exact"]
    columns = ["n", "U", "coarse", "spread", "converged", "gradient", "steps", "seconds"]
    return table[columns].astype({"converged": int, "steps": int})


def agreement() -> pd.DataFrame:
    """Published values divided by ours, which are interpolated between the points of Fig. 1 on logarithmic axes.

    The point for one state, n = 40 and U = 1 has a row of its own.
    """

    def rows() -> Iterator[tuple]:
        published = read_data(DATA / "published.csv").query("panel != 'eq175'")
        apart = published.eval("curve == 'chi=1 U=1' and x == 40")
        ours = pd.concat([read_data(DATA / f"fig{i}.csv") for i in (1, 2)]).groupby("curve")
        for (panel, name, _), points in published.groupby(["panel", "curve", apart], sort=False):
            x, y = ours.get_group(name)[["x", "y"]].to_numpy().T
            ratio = points["y"] / np.exp(CubicSpline(np.log(x), np.log(y))(np.log(points["x"])))
            yield panel, name, len(points), ratio.min(), ratio.median(), ratio.max()

    return pd.DataFrame(rows(), columns=["panel", "curve", "points", "smallest", "median", "largest"])


# ---------------------------------------------------------------------------
# Figures in the layout and the colors of the paper
# ---------------------------------------------------------------------------


def shade(color: tuple[int, int, int]) -> np.ndarray:
    return np.divide(color, 255)


def draw_errors(curves) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    for degree, color in DEGREES.items():
        for name, look in (("", {"lw": 0.9, "label": f"$d={degree}$"}), (" optimal", {"lw": 0.7, "ls": "--"})):
            ax.loglog(*curves.get_group(f"d={degree}{name}")[["x", "y"]].to_numpy().T, color=shade(color), **look)
    ax.set(xlim=(1e-6, 1e-2), ylim=(1e-15, 1), xlabel=r"$\omega$", ylabel=r"$r(\omega, d)$")
    ax.set_yticks([1, 1e-5, 1e-10, 1e-14])
    ax.legend(loc="lower left", bbox_to_anchor=(0.08, 0.07), frameon=True, fancybox=False, edgecolor="black")
    return fig


def draw_distances(curves) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.9, 3.6))
    for chi, marker in ((1, "d"), (2, (8, 2, 0))):
        for U, color in COUPLINGS.items():
            look = {"ls": "none", "marker": marker, "mfc": "none", "mec": shade(color), "ms": 5.5, "mew": 0.8}
            points = curves.get_group(f"chi={chi} U={U}")[["x", "y"]].to_numpy().T
            ax.semilogy(*points, **look, label=rf"$\chi={chi},\ U={U}$")
    ax.set(xlim=(7, 41), ylim=(1e-11, 0.2), xticks=SIZES, xlabel="$n$", ylabel=r"$E_\chi - e_g$")
    ax.set_yticks(10.0 ** np.arange(-11, 0))
    ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=True, fancybox=False, edgecolor="black")
    return fig


def plot() -> None:
    with plotting.style():
        for draw, output in ((draw_errors, "fig1_zolotarev"), (draw_distances, "fig2_variational")):
            fig = draw(read_data(DATA / f"{output[:4]}.csv").groupby("curve"))
            plotting.box_axes(fig.axes)
            plotting.savefig(fig, HERE / f"{output}.pdf", close=True)


RINGS = [Ring(n=n, U=float(U)) for U in COUPLINGS for n in SIZES]
FILES = {
    "fig1.csv": (None, square_root),
    "fig2.csv": (RINGS, distances),
    "energies.csv": (RINGS, energies),
    "runs.csv": (RINGS, convergence),
    "agreement.csv": (None, agreement),
}


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
