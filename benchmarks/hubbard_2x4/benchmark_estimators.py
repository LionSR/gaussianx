r"""Lowest states and gradient estimators of a spin-controlled rotation on the open 2 × 4 Hubbard ladder.

    python benchmarks/hubbard_2x4/benchmark_estimators.py                  # all runs
    python benchmarks/hubbard_2x4/benchmark_estimators.py --stage collect  # the tables in `data/`

With four electrons of each spin, all sums over configurations can be done. The free energy is therefore minimized with
exact gradients, and the estimators that a larger lattice needs are compared with the exact gradient.

Needs `gaussianx[benchmarks,quspin]`.
"""

from collections.abc import Sequence
from copy import replace
from functools import partial
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.flatten_util import ravel_pytree

from gaussianx import ed, minimizers, operator, reference, vqs
from gaussianx.experiment import Config, Run, SweepOptions, cache_or_run, make_files, records, run_cli, timed
from gaussianx.gaussian import fock_slater
from gaussianx.observable import fock_estimators as estimators
from gaussianx.operator import fock_hubbard
from gaussianx.transformations import SpinControlledRotation

HERE = Path(__file__).resolve().parent
SITES, ELECTRONS = 8, 4  # electrons of each spin
POINTS = [(4.0, 0.0), (4.0, 1.0), (8.0, 0.0), (8.0, 1.0)]  # U and T in units of the hopping
CHARTS = ("linear", "conditional_permutation")
ESTIMATORS = ("covariance", "connected_ket", "full_fock", "down_marginal")


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------


def ladder(U: float) -> tuple[operator.Hubbard, np.ndarray]:
    """Hamiltonian and its ten bonds."""
    H = operator.Hubbard.square((2, 4), U=U, pbc=False)
    return H, np.argwhere(np.triu(np.asarray(H.hopping), k=1))


def exact_energy(U: float) -> jax.tree_util.Partial:
    """Energy of a state as a sum over the 70 configurations of the down electrons."""
    H, bonds = ladder(U)
    return jax.tree_util.Partial(fock_hubbard.enumerated_energy, H, edges=jnp.asarray(bonds))


def mean_field(U: float, T: float) -> vqs.SpinSlater | vqs.CanonicalSpinSlater:
    """Slater determinant, or canonical ensemble at T > 0, with the lowest free energy near an antiferromagnet."""
    H, _ = ladder(U)
    x, y = np.indices((2, 4))
    field = jnp.diag(jnp.asarray(1.5 * (-1.0) ** (x + y)).ravel())
    levels, orbitals = zip(*(jnp.linalg.eigh(H.hopping + sign * field) for sign in (1, -1)), strict=True)
    if T == 0:
        start = vqs.SpinSlater(*(V[:, :ELECTRONS] for V in orbitals))
    else:
        start = vqs.CanonicalSpinSlater(*orbitals, *(e / T for e in levels), ELECTRONS, ELECTRONS)
    return minimizers.minimize(H, start, T=T or None, max_steps=20_000).checked().value


def atomic_limit(U: float, T: float) -> vqs.SpinSlater | vqs.CanonicalSpinSlater:
    """Reference for the rotations that first move the up electrons to the sites without a down electron."""
    H, _ = ladder(U)
    if T == 0:
        return vqs.SpinSlater(jnp.linalg.eigh(H.hopping)[1][:, :ELECTRONS], jnp.eye(SITES)[:, ELECTRONS:])
    return fock_hubbard.atomic_mott_reference(H, ELECTRONS, ELECTRONS, T)[0]


def probabilities(state: vqs.NonGaussian) -> tuple[estimators.FockSamples, jax.Array]:
    """All 4,900 configurations and their probabilities."""
    support = estimators.enumerate_fock_support(SITES, ELECTRONS, ELECTRONS)
    sites = support.s_dn_idx, support.s_up_idx
    return support, state.transformation.collapsed_density_element(state.reference, *sites, *sites).real


def largest_covariance(products: np.ndarray, means: np.ndarray) -> float:
    r"""Largest $\langle d_i d_j \rangle - \langle d_i \rangle \langle d_j \rangle$ of down electrons on two sites."""
    covariance = np.asarray(products) - np.outer(means, means)
    return float(np.max(covariance[~np.eye(SITES, dtype=bool)]))


def properties(state: vqs.NonGaussian, U: float, T: float) -> dict[str, float]:
    r"""Energies, entropy, double occupancy, the mean of $S^z_i S^z_j$ over the bonds, and `largest_covariance`."""
    bonds = ladder(U)[1]
    support, p = probabilities(state)
    down, up = (fock_slater.indices_to_bits(sites, SITES) for sites in (support.s_dn_idx, support.s_up_idx))
    spin = 0.5 * (up - down)
    energy, entropy = float(exact_energy(U)(state)), float(state.entropy()) if T else 0.0
    return {
        "free_energy": energy - T * entropy,
        "energy": energy,
        "entropy": entropy,
        "double_occupancy": float(p @ jnp.mean(up * down, axis=1)),
        "spin_correlation": float(p @ jnp.mean(spin[:, bonds[:, 0]] * spin[:, bonds[:, 1]], axis=1)),
        "down_covariance": largest_covariance((down.T * p) @ down, p @ down),
    }


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


class Minimum(Config):
    """Minimization of the free energy from the reference of a chart, after a random rotation unless `seed` is 0."""

    U: float
    T: float
    chart: Literal["linear", "conditional_permutation"]
    seed: int

    def start(self) -> vqs.NonGaussian:
        reference = (mean_field if self.chart == "linear" else atomic_limit)(self.U, self.T)
        rotation = SpinControlledRotation.zero(SITES, mode=self.chart)
        if self.seed:
            rotation = rotation.perturb(jax.random.key(self.seed), 0.3)
        return vqs.NonGaussian(reference, rotation)

    def compute(self, run: Run) -> dict:
        result = minimizers.minimize(exact_energy(self.U), self.start(), T=self.T or None, tol=1e-6, max_steps=20_000)
        run.save_state(result.value)
        return {"free_energy": result.objective, "steps": result.steps, "converged": result.converged}


def minimizations(U: float, T: float) -> list[Minimum]:
    return [Minimum(U=U, T=T, chart=chart, seed=seed) for chart in CHARTS for seed in range(8)]


def lowest(runs: Sequence[Run]) -> tuple[Minimum, vqs.NonGaussian]:
    """The minimization with the lowest free energy, and its state."""
    best = min(runs, key=lambda run: run.metrics["free_energy"])
    minimum = best.load_config(Minimum)
    return minimum, best.load_state(minimum.start())


def down_and_up(state: vqs.NonGaussian) -> tuple:
    """Parameters of the down orbitals, and those of the up orbitals with their rotation."""
    start, rotation = state.reference, state.transformation
    if isinstance(start, vqs.SpinSlater):
        return start.down, (start.up, rotation)
    return (start.V_dn, start.x_dn), (start.V_up, start.x_up, rotation)


class Estimate(Config):
    """Errors of energy gradients from samples, for the reference of the best minimization or for the lowest state."""

    U: float
    T: float
    state: Literal["reference", "lowest"]
    samples: tuple[int, ...] = (256, 4096)
    draws: int = 16

    def compute(self, run: Run) -> dict:
        minima = [cache_or_run(m, m.compute, root=run.path.parent) for m in minimizations(self.U, self.T)]
        minimum, state = lowest(minima)
        if self.state == "reference":
            state = replace(minimum, seed=0).start()

        # The gradient refers to the coordinates of the minimizer, whose origin is the state itself.
        H, bonds = ladder(self.U)
        energy, chart = exact_energy(self.U), state.thermal_chart() if self.T else state.tangent_chart()
        origin = jax.tree.map(jnp.zeros_like, state)
        exact, milliseconds = timed(9, jax.jit(jax.grad(lambda x: energy(chart(x)))), origin)

        def errors(gradient: vqs.NonGaussian) -> list[jax.Array]:
            parts = down_and_up(jax.tree.map(jnp.subtract, gradient, exact))
            return [jnp.linalg.norm(ravel_pytree(part)[0]) for part in parts]

        functions = (
            estimators.fock_covariance_force,
            partial(estimators.fock_connected_ket_force, mode="sampled"),
            partial(estimators.fock_collapsed_kernel_force, kernel="full_fock"),
            partial(estimators.fock_collapsed_kernel_force, kernel="down_marginal"),
        )
        estimates = [jax.jit(partial(function, H, chart, origin, edges=bonds)) for function in functions]
        table = {name: {} for name in ESTIMATORS}
        for n in self.samples:
            keys = jax.random.split(jax.random.key(n), self.draws)
            draws = [state.transformation.sample_joint(key, state.reference, n) for key in keys]
            for name, estimate in zip(ESTIMATORS, estimates, strict=True):
                results = [estimate(samples) for samples in draws]
                down, up = np.median([errors(result.force) for result in results], axis=0)
                table[name] |= {
                    f"down_error_{n}": down,
                    f"up_error_{n}": up,
                    "energy_variance": np.mean([result.second_moment - result.energy**2 for result in results]),
                    "us_per_sample": 1e3 / n * timed(3, estimate, draws[0])[1],
                }
        return {"exact_ms": milliseconds, "estimators": table}


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def exact_properties(U: float, T: float) -> dict[str, float]:
    problem = reference.Problem(
        model=reference.Hubbard(U=U),
        lattice=reference.Lattice.square(2, 4, "open"),
        sector=reference.Sector(n_dn=ELECTRONS, n_up=ELECTRONS),
        target="thermal",
    )
    exact = ed.exact(problem).thermal(1 / T if T else np.inf)
    i, j = ladder(U)[1].T
    return {
        "free_energy": float(exact["energy"] - T * exact["entropy"]),
        "energy": float(exact["energy"]),
        "entropy": float(exact["entropy"]),
        "double_occupancy": float(exact["double_occupancy"]),
        "spin_correlation": float(exact["szsz"][i, j].mean()),
        "down_covariance": largest_covariance(exact["nn"] / 4 + exact["szsz"], np.full(SITES, 0.5)),
    }


def states(runs: dict[tuple[float, float], list[Run]]) -> pd.DataFrame:
    """Exact values, the first start in each chart, and the lowest state of every point."""
    rows = []
    for (U, T), minima in runs.items():
        found = {
            "exact": exact_properties(U, T),
            "mean field": properties(Minimum(U=U, T=T, chart="linear", seed=0).start(), U, T),
            "atomic limit": properties(Minimum(U=U, T=T, chart="conditional_permutation", seed=0).start(), U, T),
            "lowest": properties(lowest(minima)[1], U, T),
        }
        rows += [{"U": U, "T": T, "state": name} | values for name, values in found.items()]
    return pd.DataFrame(rows).round(6)


def minima_table(runs: dict[tuple[float, float], list[Run]]) -> pd.DataFrame:
    table = pd.DataFrame(records([run for minima in runs.values() for run in minima]))
    return table[["U", "T", "chart", "seed", "free_energy", "steps", "converged"]].round(6)


def estimator_table(runs: list[Run]) -> pd.DataFrame:
    rows = []
    for run in runs:
        point = run.load_config(Estimate)
        for name in ESTIMATORS:
            values = run.metrics["estimators"][name] | {"exact_ms": run.metrics["exact_ms"]}
            row = {"U": point.U, "T": point.T, "state": point.state, "estimator": name}
            rows.append(row | {key: float(f"{round(value, 6) + 0.0:.3g}") for key, value in values.items()})
    return pd.DataFrame(rows)


def main(options: SweepOptions) -> None:
    minima = {point: minimizations(*point) for point in POINTS}
    estimates = [Estimate(U=U, T=T, state=state) for U, T in POINTS for state in ("reference", "lowest")]
    files = {
        "minima.csv": (minima, minima_table),
        "states.csv": (minima, states),
        "estimators.csv": (estimates, estimator_table),
    }
    make_files(files, HERE / "data", options, root=HERE / "runs")


if __name__ == "__main__":
    run_cli(SweepOptions, main)
