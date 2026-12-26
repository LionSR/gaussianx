r"""Ground states of quantum impurities as sums of Slater determinants (`arXiv:2105.01088`), shared by these scripts.

A `Chain` is a sequence of minimizations, its `Stage`s. Each of them starts from the result of the one before, at
another coupling or with more determinants. The result of every stage is stored in `runs/`, so that chains with the same
beginning share it and an interrupted chain continues after its last finished stage.

Needs `gaussianx[benchmarks]`.
"""

from copy import replace
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, ClassVar, Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, cache_or_run
from gaussianx.lattice import open_chain_hopping
from gaussianx.minimizers import minimize_gaussian_sum, perturb_sites
from gaussianx.models import lcgs_impurity
from gaussianx.observable.entanglement import gaussian_sum_renyi2_profile
from gaussianx.operator import Hubbard, contraction
from gaussianx.vqs import GaussianSum, SlaterKet, SpinSlater

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


class Stage(Config):
    r"""Minimization with `rank` determinants in at most `steps` steps.

    The `coupling` is $U / \Gamma$ in the Anderson model and $g = J / 4t$ in the two-channel Kondo model. The `variance`
    of the energy and the Rényi-2 `entropy` of the first $l$ sites for all $l$ are computed if asked for.
    """

    coupling: float
    rank: int
    steps: int
    variance: bool = False
    entropy: bool = False


class Chain(Config):
    r"""Successive minimizations for one of two models with an impurity on site 0.

    - `"anderson"`: the impurity with the repulsion `U` couples with the hopping $\sqrt\Gamma$ to the end of an open
      chain with the hopping 1. The last `wilson` bonds are weaker, each by a factor of 1.2 than the one before.
    - `"kondo"`: the impurity spin couples to both neighbors in a ring with the hopping 1/2.

    Determinants are added as described in `grow`, with random rotations from the `seed`.
    """

    strategy: ClassVar[str] = "boutin_bauer"

    model: Literal["anderson", "kondo"]
    sites: int
    stages: tuple[Stage, ...]
    seed: int
    U: float = 1.0
    wilson: int = 0
    pairs: bool = True

    @property
    def beginnings(self) -> list["Chain"]:
        """The chain up to each of its stages."""
        return [replace(self, stages=self.stages[:number]) for number in range(1, len(self.stages) + 1)]

    def hamiltonian(self) -> tuple[np.ndarray, Any]:
        """Hopping matrix and Hamiltonian of the last stage."""
        coupling = self.stages[-1].coupling
        if self.model == "kondo":
            hopping = lcgs_impurity.two_channel_kondo_hopping(self.sites // 2)
            return hopping, lcgs_impurity.two_channel_kondo(hopping, 2.0 * coupling)
        hopping, U = lcgs_impurity.siam_chain(self.sites - self.wilson, self.U, coupling, L_wilson=self.wilson)
        return hopping, Hubbard(jnp.asarray(hopping), jnp.asarray(U))

    def grow(self, state: GaussianSum) -> GaussianSum:
        """Add determinants up to the rank of the last stage. All coefficients are one afterwards.

        The second determinant is the first one with exchanged spins. Every further one is the determinant with the
        largest coefficient in `state` after a small random rotation, here of the first 16 sites (Sec. III C of the
        paper). With `pairs`, each of these is followed by its copy with exchanged spins, which leads to lower energies
        in most cases.
        """
        rank = self.stages[-1].rank
        largest = state.branch(int(np.argmax(np.abs(state.coeffs))))
        keys = np.random.default_rng(self.seed).integers(0, 2**31 - 1, size=max(rank - 2, 0))
        for number in range(state.n_branches, rank):
            if number == 1 or (self.pairs and number % 2):
                last = state.branch(number - 1)
                new = SpinSlater(down=last.up, up=last.down)
            else:
                new = perturb_sites(largest, slice(0, 16), jax.random.key(int(keys[number - 2])))
            state = GaussianSum.from_branches(jnp.ones(number + 1), [*map(state.branch, range(number)), new])
        return state

    def compute(self, run: Run) -> tuple[dict, dict]:
        """Results of the last stage. The earlier ones are computed first if they are missing."""
        stage = self.stages[-1]
        hopping, H = self.hamiltonian()
        if len(self.stages) > 1:
            earlier = self.beginnings[-2]
            start = self.grow(result(cache_or_run(earlier, earlier.compute, root=run.path.parent)).state)
        elif self.model == "kondo":
            start = lcgs_impurity.two_channel_kondo_seed(hopping, stage.rank, self.seed)
        else:
            start = self.grow(lcgs_impurity.siam_seed(hopping))
        # At 500 sites the variance needs about 0.5 GB for each pair of determinants.
        chunk = 16 if self.sites < 400 else 4
        begin = perf_counter()
        metrics, arrays = jax.block_until_ready(
            minimize(H, start, stage.steps, self.strategy, chunk, variance=stage.variance, entropy=stage.entropy)
        )
        return metrics | {"seconds": perf_counter() - begin}, arrays  # without the earlier stages


@partial(jax.jit, static_argnames=("strategy", "chunk", "variance", "entropy"))
def minimize(H, start: GaussianSum, steps: int, strategy: str, chunk: int, *, variance: bool, entropy: bool):
    """Minimize the energy and measure the resulting state, with `chunk` pairs of determinants at a time."""
    result = minimize_gaussian_sum(
        H, start, strategy=strategy, max_steps=steps, tol=1e-10, lr=0.25, chunk_size=chunk
    )
    state = result.value
    metrics = {
        "E": result.objective,
        "steps": result.steps,
        "residual": result.residual,
        "converged": result.converged,
    }
    if variance:
        metrics["variance"] = contraction.energy_variance(H, state, chunk_size=chunk)
    arrays = {
        "C": contraction.spin_spin_correlations(state, chunk_size=chunk),
        "coeffs": state.coeffs,
        "down": state.branches.down,
        "up": state.branches.up,
    }
    if entropy:
        arrays["S2"] = gaussian_sum_renyi2_profile(state, jnp.arange(1, state.branches.down.shape[-2]))
    return metrics, arrays


def result(run: Run) -> SimpleNamespace:
    r"""Stored results of the last stage: the `state`, its energy `E`, the correlations `C` of the impurity spin, ...

    $C(r) = \langle \mathbf{S}_0 \cdot \mathbf{S}_r \rangle$ (Eq. 22) is stored for all sites $r$.
    """
    chain, arrays = run.config, run.load_arrays()
    coeffs, down, up = (jnp.asarray(arrays.pop(name)) for name in ("coeffs", "down", "up"))
    state = GaussianSum(coeffs, SpinSlater(down=down, up=up))
    return SimpleNamespace(chain=chain, stage=chain.stages[-1], state=state, **run.metrics, **arrays)


def results(run: Run) -> list[SimpleNamespace]:
    """The `result` of every stage of a chain."""
    return [result(Run.of(part, run.path.parent)) for part in run.config.beginnings]


def screening_cloud(C: np.ndarray) -> np.ndarray:
    r"""$\Sigma(x) = 1 + \sum_{r=1}^{x} C(r) / C(0)$ (Eq. 24), which vanishes at the end of the system in a singlet."""
    return np.cumsum(C, axis=-1) / C[..., :1]


def channel_correlations(C: np.ndarray) -> np.ndarray:
    r"""$K(r) = \langle \mathbf{S}_0 \cdot (\mathbf{S}_1(r) + \mathbf{S}_2(r)) \rangle$ (Eq. 34) at $r = 1, 2, ...$."""
    L = len(C) // 2
    return C[1:L] + C[L:-1]


def open_chain_entropy(L: int) -> np.ndarray:
    r"""Rényi-2 entropy of the first $l = 1, ..., L - 1$ sites of a half-filled open chain without an impurity."""
    orbitals = SlaterKet.fermi_sea(open_chain_hopping(L), L // 2).orbitals
    return np.asarray(gaussian_sum_renyi2_profile(SpinSlater(down=orbitals, up=orbitals), jnp.arange(1, L)))
