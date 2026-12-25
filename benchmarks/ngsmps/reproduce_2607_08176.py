r"""Open chains and ladders with the couplings of `arXiv:2607.08176` and matrix-product states for the electrons.

- `repro_2607_fig1_chains.csv`: the chain of Fig. 1 with $u = 8$, $\omega = 0.12t$ and the coupling
  $g_{lj} = g_0 / \sqrt{1 + (l - j)^2}$ up to the distance $r_g$, where $\lambda = g_0^2 / (\omega t)$. It has 8 sites,
  where the electrons are also solved exactly, or 16. The paper uses rings of 16 sites and open chains of 80 sites.
- `repro_2607_fig3_ladders.csv`: the half-filled model of Fig. 3 with $u = 4$ and $\omega = 5t$ around $u = 2\lambda$
  on $2 \times 4$ and $2 \times 6$ sites. The paper uses a $48 \times 4$ cylinder.

Run from the repository root::

    python benchmarks/ngsmps/reproduce_2607_08176.py --stage run --workers 8
    python benchmarks/ngsmps/reproduce_2607_08176.py --stage collect
"""

from functools import partial
from math import sqrt
from pathlib import Path

import numpy as np
import run_ngsmps
from run_ngsmps import HERE, Ladder, with_each_solver

from gaussianx.experiment import Config, Run, records, sweep_cli, write_rows
from gaussianx.lattice import open_chain_hopping
from gaussianx.models.ngsed import RealSpaceNGSState, solve_ngsmps_realspace_ground
from gaussianx.results import SolveResult
from gaussianx.tn import QuimbMPSConfig


class Chain(Config):
    """Open chain of `L` sites with `n` electrons of each spin and coupling up to the distance `r_g`."""

    L: int
    n: int
    r_g: int
    lam: float
    max_bond: int
    U: float = 8.0
    omega: float = 0.12

    @property
    def coupling(self) -> np.ndarray:
        """Coupling of the displacement of site `l` to the density of site `j`."""
        distance = np.abs(np.subtract.outer(np.arange(self.L), np.arange(self.L)))
        return np.where(distance <= self.r_g, sqrt(self.lam * self.omega) / np.sqrt(1.0 + distance**2), 0.0)

    @property
    def slug(self) -> str:
        return f"chain-L{self.L}-n{self.n}-rg{self.r_g}-lam{self.lam:.2f}-chi{self.max_bond}"


GRID = {
    "chains": [
        *(Chain(L=8, n=3, r_g=r_g, lam=0.15, max_bond=64) for r_g in (0, 1, 2, 4)),
        *(Chain(L=16, n=6, r_g=r_g, lam=lam, max_bond=48) for r_g in (0, 1, 2, 4) for lam in (0.05, 0.15, 0.25)),
        *(Chain(L=16, n=6, r_g=4, lam=lam, max_bond=48) for lam in (0.35, 0.45)),
        *(Chain(L=16, n=7, r_g=r_g, lam=0.15, max_bond=48) for r_g in (0, 2, 4)),
    ],
    "ladders": [
        Ladder(Lx=Lx, U=4.0, omega=5.0, lam=lam, max_bond=max_bond)
        for Lx, max_bond in ((4, 96), (6, 48))
        for lam in (0.5, 1.5, 1.9, 2.0, 2.1, 2.5, 3.0)
    ],
}


def solve(task: Chain, backend, tol: float) -> SolveResult:
    g, hopping = task.coupling, open_chain_hopping(task.L)
    return solve_ngsmps_realspace_ground(hopping, task.U, g, task.omega, backend, tol=tol, squeezing="full")


def measure(task: Chain, state: RealSpaceNGSState, _backend) -> dict[str, float]:
    r"""Energy, double occupancy, density profile, reduction of the hopping and interaction between neighbors.

    `V_inst` and `V_ret` are the parts $-2 g^T g / \omega$ and $2 \tilde g^T \tilde g / \omega$ of Eq. (10), where
    $\tilde g = g - \omega W_x$, averaged over the three central bonds. A constant added to a row of $W_x$ changes both
    but not the state. The paper does not state its choice. Here the mean of each row over the sites at a distance of
    at least half the chain vanishes.
    """
    L, g, W, density = task.L, task.coupling, np.asarray(state.weyl.W_x), np.asarray(state.moments.density)
    far = np.abs(np.subtract.outer(np.arange(L), np.arange(L))) >= L // 2
    rest = g - task.omega * (W - np.mean(W, axis=1, where=far, keepdims=True))
    dressing = state.weyl.hopping_dressing(state.bosons.Delta_R, state.bosons.Gamma_b)
    center = np.arange(L // 2 - 2, L // 2 + 1)
    V_inst, V_ret = (factor / task.omega * (G.T @ G)[center, center + 1] for factor, G in ((-2.0, g), (2.0, rest)))
    return {
        "E_per_site": state.energy / L,
        "V_inst": np.mean(V_inst),
        "V_ret": np.mean(V_ret),
        "V": np.mean(V_inst + V_ret),
        "t_eff_ratio": np.mean(np.abs(np.diag(dressing, 1))),
        "n_d": state.moments.double_occ,
        "density_range": np.ptp(density),
        "density_std": np.std(density[2:-2]),
    }


def compute(task: Chain | Ladder, run: Run) -> dict[str, float]:
    if isinstance(task, Ladder):
        return run_ngsmps.compute(task, run)
    config = QuimbMPSConfig(max_bond=task.max_bond)
    return with_each_solver(partial(solve, task), partial(measure, task), task.L, task.n, config)


def collect(root: Path) -> None:
    chains, ladders = (records(Run.of(task, root) for task in tasks) for tasks in GRID.values())
    common = ["max_bond", "E_per_site", "E_per_site_ed", "number_var", "iters", "wall_s"]
    write_rows(HERE / "repro_2607_fig1_chains.csv", chains, [
        "L", "n", "r_g", "lam", "U", "omega", *common,
        "V_inst", "V_ret", "V", "V_ed", "t_eff_ratio", "t_eff_ratio_ed", "n_d", "density_range", "density_std",
    ], extras="ignore")
    write_rows(HERE / "repro_2607_fig3_ladders.csv", ladders, [
        "Lx", "lam", "U", "omega", *common, "N_pi", "N_pi_ed", "S_pi", "S_pi_ed", "P_s", "P_s_ed", "n_d", "t_eff_ratio",
    ], extras="ignore")


if __name__ == "__main__":
    sweep_cli(GRID, compute, collect, HERE / "runs")
