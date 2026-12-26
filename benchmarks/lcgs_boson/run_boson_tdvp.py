r"""Time evolution of a Kerr oscillator and a Bose-Hubbard dimer with superpositions of Gaussian states.

The time-dependent variational principle (`driver.RealTime`) evolves a `GaussianSum` with $M$ coherent or squeezed
branches. Every run is compared with the exact evolution in a truncated Fock space, and gives a row of `summary.csv`
and three columns of `kerr_trajectories.csv` or `bose_hubbard_trajectories.csv`. The last two tables are drawn in
`fig1_boson_multi_gaussian_tdvp.pdf`.

Run from the repository root (needs `gaussianx[benchmarks]`)::

    python benchmarks/lcgs_boson/run_boson_tdvp.py --workers 4      # about two minutes
    python benchmarks/lcgs_boson/run_boson_tdvp.py --stage collect  # the tables and the figure
"""

import math
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaussianx import driver, fock, plotting
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli
from gaussianx.gaussian.bosons import purity_defect
from gaussianx.operator import BoseHubbard, boson_linear_word, boson_quadratic_word
from gaussianx.vqs import BosonGaussian, Coherent, GaussianSum

HERE = Path(__file__).resolve().parent


class Evolution(Config, kw_only=True):
    r"""Bosons on the sites of `hopping` with the interaction $\frac{U}{2} \sum_i n_i (n_i - 1)$.

    The start is the coherent state with the amplitudes `alpha`. The trial state is the closest superposition of
    `branches` coherent states on circles around `alpha`: on site $j = 0, 1$, branch $m$ has the amplitude
    $\alpha_j + r_j\,\exp(i [(j + 1)\,2\pi m / M + j\,\varphi])$ with the `radii` $r_j$ and the `phase` $\varphi$.
    """

    hopping: tuple[tuple[float, ...], ...]
    U: float
    alpha: tuple[float, ...]
    cutoff: int
    dt: float
    stride: int
    intervals: int
    branches: int
    radii: tuple[float, ...]
    phase: float = 0.0
    squeezed: bool = False

    @property
    def label(self) -> str:
        return f"M{self.branches}_{'sq' if self.squeezed else 'coh'}"

    def start(self) -> GaussianSum:
        def coherent(alpha):
            return Coherent(2.0 * jnp.concatenate([alpha.real, alpha.imag], axis=-1))

        alpha = jnp.array(self.alpha)
        site = jnp.arange(len(alpha))
        angle = 2.0 * jnp.pi * jnp.arange(self.branches)[:, None] / self.branches
        circles = coherent(alpha + jnp.array(self.radii) * jnp.exp(1j * ((site + 1) * angle + site * self.phase)))

        superposition = GaussianSum(jnp.ones(self.branches, complex), circles)
        overlaps = superposition.gram_matrix() + 1e-10 * jnp.eye(self.branches)
        coeffs = jnp.linalg.solve(overlaps, superposition.row_overlap(coherent(alpha)))
        if self.squeezed:
            vacuum = jnp.broadcast_to(jnp.eye(2 * len(alpha)), (self.branches, 2 * len(alpha), 2 * len(alpha)))
            circles = BosonGaussian(circles.Delta_R, vacuum)
        return GaussianSum(coeffs, circles).normalize()

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        sites = len(self.alpha)
        H = BoseHubbard(jnp.array(self.hopping), jnp.full(sites, self.U))
        x = [boson_linear_word(row) for row in jnp.eye(2 * sites)[:sites]]
        n = [boson_quadratic_word(jnp.diag(row)) for row in jnp.eye(sites)]

        def observe(state, H, _):
            covariances = state.branches.Gamma_b if self.squeezed else jnp.eye(2 * sites)
            return {
                "energy": state.expect(H),
                "x": jnp.array([state.expect(word) for word in x]),
                "n": jnp.array([state.expect(word) for word in n]),
                "norm": state.norm_squared(),
                "purity_defect": jnp.max(purity_defect(covariances)),
            }, state

        evolution = driver.RealTime(H, self.start(), dt=self.dt, integrator="gl4")
        begin = perf_counter()
        steps = self.intervals * self.stride
        out, states = jax.block_until_ready(evolution.trajectory(steps, observe, stride=self.stride)[1])
        seconds = perf_counter() - begin

        space = fock.BosonFock(sites, self.cutoff)
        operators = [fock.compile_operator(word, space) for word in x + n]
        times = self.dt * self.stride * np.arange(self.intervals + 1)
        ket = fock.state_vector(Coherent(2.0 * jnp.array([*self.alpha, *[0.0] * sites])), space)
        exact = fock.evolve(fock.compile_operator(H, space), ket, times)
        values = jax.vmap(lambda ket: jnp.array([jnp.vdot(ket, op(ket)).real for op in operators]))(exact)
        kets = jax.jit(jax.vmap(partial(fock.state_vector, space=space, normalize=True)))(states)

        out = jax.device_get(out) | {"t": times, "x_exact": values[:, :sites], "n_exact": values[:, sites:]}
        return {"seconds": seconds}, out | {"fidelity": jnp.abs(jnp.sum(exact.conj() * kets, axis=1)) ** 2}


def grid() -> dict[str, list[Evolution]]:
    # The circles were chosen by hand; other radii and phases were not tried systematically.
    options = {"cutoff": 30, "dt": 0.0008, "stride": 62, "intervals": 253}
    kerr = partial(Evolution, hopping=((1.0,),), U=0.5, alpha=(1.2,), **options)
    options = {"cutoff": 12, "dt": 0.005, "stride": 10, "intervals": 200}
    dimer = partial(Evolution, hopping=((0.0, -1.0), (-1.0, 0.0)), U=0.8, alpha=(1.2, 0.0), **options)
    narrow = {"radii": (0.42, 0.34), "phase": 0.35}
    return {
        "kerr": [kerr(branches=M, radii=(radius,)) for M, radius in ((1, 0.0), (4, 0.5), (6, 0.5), (8, 0.72))],
        "bose_hubbard": [
            dimer(branches=1, radii=(0.0, 0.0)),
            dimer(branches=4, **narrow),
            dimer(branches=8, radii=(0.5, 0.45), phase=0.7),
            dimer(branches=4, squeezed=True, **narrow),
        ],
    }


# --- Tables ---


def position(x: np.ndarray, n: np.ndarray) -> np.ndarray:
    return x[:, 0]


def imbalance(x: np.ndarray, n: np.ndarray) -> np.ndarray:
    return n[:, 0] - n[:, 1]


OBSERVABLES = {"kerr": ("x", position), "bose_hubbard": ("imbalance", imbalance)}


def series(model: str, run: Run) -> dict[str, np.ndarray]:
    """The observable of the model from the superposition and from the exact state, and the errors of the state."""
    observable, data = OBSERVABLES[model][1], run.load_arrays()
    return data | {
        "values": observable(data["x"], data["n"]),
        "exact": observable(data["x_exact"], data["n_exact"]),
        "drift": abs(data["energy"] - data["energy"][0]),
    }


def trajectories(model: str, runs: Sequence[Run]) -> pd.DataFrame:
    name, table = OBSERVABLES[model][0], {}
    for run in runs:
        out, label = series(model, run), run.config.label
        table |= {"t": out["t"], f"{name}_ed": out["exact"]}
        table |= {f"{name}_{label}": out["values"], f"fid_{label}": out["fidelity"], f"dE_{label}": out["drift"]}
    return pd.DataFrame(table).map("{:.10g}".format)


def summary(runs: Mapping[str, Sequence[Run]]) -> list[dict]:
    rows = []
    for model, group in runs.items():
        for run in group:
            out = series(model, run)
            rows.append({
                "model": model,
                "branches": run.config.branches,
                "squeezed": run.config.squeezed,
                "energy": out["energy"][0],
                "energy_drift": out["drift"].max(),
                "norm_drift": abs(out["norm"] - 1.0).max(),
                "purity_defect": out["purity_defect"].max(),
                "observable_error": abs(out["values"] - out["exact"]).max(),
                "number_error": abs((out["n"] - out["n_exact"]).sum(axis=1)).max(),
                "initial_fidelity": out["fidelity"][0],
                "min_fidelity": out["fidelity"].min(),
                "final_fidelity": out["fidelity"][-1],
                "seconds": run.metrics["seconds"],
            })
    return rows


# --- Figure ---

STYLES = {
    "M1_coh": ("$M = 1$", plotting.GRAY, "--"),
    "M4_coh": ("$M = 4$", plotting.GOLD, "-"),
    "M6_coh": ("$M = 6$", plotting.RUST, "-"),
    "M8_coh": ("$M = 8$", plotting.BLUE, "-"),
    "M4_sq": ("$M = 4$, squeezed", plotting.TEAL, "-."),
}


@plotting.style()
def plot() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(8.8, 6.0), layout="constrained")
    lines = {}
    for (left, right), (model, (name, _)) in zip(axes, OBSERVABLES.items()):
        table = read_data(HERE / f"{model}_trajectories.csv")
        t = table.t / (4.0 * math.pi) if model == "kerr" else table.t
        lines["Exact"] = left.plot(t, table[f"{name}_ed"], color=plotting.INK, lw=1.7)[0]
        for key, (label, color, line) in STYLES.items():
            if f"fid_{key}" in table:
                lines[label] = left.plot(t, table[f"{name}_{key}"], color=color, ls=line, lw=1.2)[0]
                right.semilogy(t, 1.0 - table[f"fid_{key}"], color=color, ls=line, lw=1.2)
        right.set_ylabel(r"Infidelity $1 - |\langle\Psi_\mathrm{exact}|\Psi\rangle|^2$")
    (a, b), (c, d) = axes
    time = r"Time $t / T_\mathrm{rev}$, with the revival time $T_\mathrm{rev} = 2\pi / U$"
    a.set(title="(a) Kerr oscillator, position", xlabel=time, ylabel=r"$\langle x \rangle$")
    b.set(title="(b) Kerr oscillator, error of the state", xlabel=time)
    c.set(title="(c) Bose-Hubbard dimer, imbalance", xlabel="Time $J t$", ylabel=r"$\langle n_0 - n_1 \rangle$")
    d.set(title="(d) Bose-Hubbard dimer, error of the state", xlabel="Time $J t$")
    figure.legend(lines.values(), lines, loc="outside lower center", ncols=len(lines))
    plotting.savefig(figure, HERE / "fig1_boson_multi_gaussian_tdvp.pdf", close=True)


def main(options: SweepOptions) -> None:
    runs = grid()
    files = {f"{model}_trajectories.csv": (group, partial(trajectories, model)) for model, group in runs.items()}
    make_files(files | {"summary.csv": (runs, summary)}, HERE, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
