r"""Sums and mixtures of 1, 2, 4 and 8 Slater determinants, compared with exact diagonalization.

The panels of `fig1_fermion_lcgs.pdf` and their tables:

- (a) `tv_ground_state.csv`: ground states of the half-filled t-V ring, with the error and the variance of the energy.
- (b) `tv_thermal.csv`: states of the ring with the lowest free energy, for the von Neumann or the Rényi-2 entropy.
- (c, d) `hubbard_2d.csv`: ground states of the half-filled Hubbard model, with and without projection onto momentum
  zero.
- `hubbard4x4_fed.csv`, not drawn: up to 16 determinants with the full symmetry of the $4 \times 4$ lattice, from the
  method of `reproduce_1408_2567.py`.

Run from the repository root (needs `gaussianx[benchmarks,quspin]`)::

    python benchmarks/lcgs_fermion/run_fermion_lcgs.py --workers 4
    python benchmarks/lcgs_fermion/run_fermion_lcgs.py --stage collect  # the tables and the figure

`--stage plot` only draws the figure.
"""

from functools import partial
from itertools import combinations
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from reproduce_1408_2567 import EXACT, Basis, compute, load
from scipy.special import logsumexp

from gaussianx import ed, plotting
from gaussianx.experiment import Config, Run, finished, sweep_cli, write_rows
from gaussianx.lattice import space_group_irrep
from gaussianx.minimizers import (
    minimize_gaussian_mixture,
    minimize_gaussian_sum,
    minimize_projected_gaussian_sum,
    over_starts,
)
from gaussianx.operator.contraction import energy_variance, projected_energy_variance
from gaussianx.reference import Hubbard, Lattice, Problem, Sector, SpinlessTV
from gaussianx.vqs import GaussianMixture, GaussianSum, SlaterKet, SpinSlater

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
ASSET = HERE.parents[1] / "docs/assets/benchmarks/lcgs/repro_fig1_fermion_lcgs.webp"
SIZES = (1, 2, 4, 8)
TEMPERATURES = (0.2, 0.4, 0.7, 1.0, 1.5, 2.0)


def ring(L: int, V: float) -> Problem:
    return Problem(model=SpinlessTV(V=V), lattice=Lattice.chain(L), sector=Sector(n=L // 2), target="thermal")


def torus(Lx: int, Ly: int, U: float) -> Problem:
    half = Lx * Ly // 2
    return Problem(model=Hubbard(U=U), lattice=Lattice.square(Lx, Ly), sector=Sector(n_dn=half, n_up=half))


def first_determinant(problem: Problem) -> SlaterKet | SpinSlater:
    """Ground state of the hopping in a staggered potential, which is opposite for the two spins."""
    lattice = problem.lattice
    hopping, staggered = -lattice.bonds(), np.diag((-1.0) ** lattice.positions.sum(axis=1))
    sea = lambda field: SlaterKet.fermi_sea(jnp.asarray(hopping + field * staggered), lattice.n_sites // 2)
    if isinstance(problem.model, Hubbard):
        return SpinSlater(down=sea(0.8).orbitals, up=sea(-0.8).orbitals)
    return sea(0.3)


def concatenate(*batches):
    return jax.tree.map(lambda *arrays: jnp.concatenate(arrays), *batches)


def one_after_the_other(minimize, H, state: GaussianSum, seed) -> GaussianSum:
    """Twice as many determinants, each minimized alone from a rotated copy of the one before."""
    options = {"strategy": "greedy_fed", "target_branches": 2 * state.n_branches, "freeze_init": True, "max_steps": 300}
    return minimize(H, state, seed=seed, perturb_scale=1.0, **options).value


def all_at_once(minimize, H, state: GaussianSum, seed) -> GaussianSum:
    """Twice as many determinants: the old ones and a rotated copy of each, not yet minimized."""
    rotate = lambda ket, key: ket.perturb(key, scale=1.0, unitary=True)
    copies = jax.vmap(rotate)(state.branches, jax.random.split(jax.random.key(seed), state.n_branches))
    return GaussianSum(jnp.ones(2 * state.n_branches), concatenate(state.branches, copies))


def lowest(results):
    """The result with the lowest objective of a batch, and statistics of all of them."""
    best = jax.tree.map(lambda a: a[jnp.nanargmin(results.objective)], results)
    spread = jnp.nanmax(results.objective) - best.objective
    count = {"n_starts": results.objective.size, "n_converged": results.converged.sum()}
    return best, {"start_spread": spread, **count}


class GroundStates(Config):
    """Ground states of `problem` as sums of 1, 2, 4 and 8 determinants, `projected` onto momentum zero or not.

    Six chains of minimizations start from the same determinant and double their sum again and again, three of them
    with each way to add determinants. For every size the lowest result is minimized further.
    """

    problem: Problem
    projected: bool = False

    def compute(self, run: Run) -> tuple[dict, dict]:
        H = self.problem.hamiltonian()
        options = {"tol": 1e-7, "lr": 0.2, "saddle_checks": 2}
        minimize, variance = partial(minimize_gaussian_sum, **options), energy_variance
        state = GaussianSum.from_branches(jnp.ones(1), [first_determinant(self.problem)])
        best = minimize(H, state, max_steps=20_000)
        if self.projected:
            perms, _ = space_group_irrep(*self.problem.lattice.shape, point_group=False)
            minimize = partial(minimize_projected_gaussian_sum, perms=perms, **options)
            variance = partial(projected_energy_variance, perms=perms)
            best = minimize(H, best.value, max_steps=20_000)

        def chain(add, seed):
            state, results = best.value, []
            for M in SIZES[1:]:
                results.append(minimize(H, add(minimize, H, state, 100 * M + seed), max_steps=3_000))
                state = results[-1].value
            return results

        rules = one_after_the_other, all_at_once
        chains = concatenate(*(over_starts(partial(chain, add), jnp.arange(3)) for add in rules))
        results = [(best, {"start_spread": 0.0, "n_starts": 1, "n_converged": best.converged})]
        for candidates in chains:
            start, statistics = lowest(candidates)
            results.append((minimize(H, start.value, max_steps=20_000), statistics))
        rows = [
            {"M": M, "E": result.objective, "variance": variance(H, result.value), "residual": result.residual}
            | {"converged": result.converged, **statistics}
            for M, (result, statistics) in zip(SIZES, results)
        ]
        return {}, {name: np.stack([row[name] for row in rows]) for name in rows[0]}


class Mixtures(Config):
    """Mixtures of `M` determinants with the lowest free energy at every temperature.

    The minimizations start from equal weights and the lowest states of the hopping with a weak random perturbation.
    """

    problem: Problem
    objective: Literal["vn", "renyi2"]
    M: int

    def compute(self, run: Run) -> tuple[dict, dict]:
        H, L = self.problem.hamiltonian(), self.problem.lattice.n_sites

        def start(seed: int) -> np.ndarray:
            noise = 0.02 * np.random.default_rng(seed).normal(size=(L, L))
            levels, orbitals = np.linalg.eigh(-self.problem.lattice.bonds() + noise + noise.T)
            energy = lambda occupied: levels[list(occupied)].sum()
            occupied = sorted(combinations(range(L), L // 2), key=energy)[: self.M]
            return np.moveaxis(orbitals[:, occupied], 1, 0)

        starts = jnp.asarray(np.stack([start(seed) for seed in range(8)]))
        options = {"objective": self.objective, "tol": 1e-8, "max_steps": 20_000, "lr": 0.25, "saddle_checks": 2}

        def solve(T):
            mixture = lambda orbitals: GaussianMixture(jnp.zeros(self.M), SlaterKet(orbitals))
            minimize = lambda orbitals: minimize_gaussian_mixture(H, mixture(orbitals), T, **options)
            best, statistics = lowest(over_starts(minimize, starts))
            state = best.value
            observables = {"E": state.expect(H), "S_vn": state.entropy(), "S_2": state.renyi2_entropy()}
            observables |= {"variance": energy_variance(H, state), "residual": best.residual}
            return {"T": T, **observables, "converged": best.converged, **statistics}

        return {}, over_starts(solve, jnp.asarray(TEMPERATURES))


def grid() -> dict[str, list[Config]]:
    """Calculations for every table."""
    clusters = [torus(*shape, U) for shape in ((2, 4), (4, 4)) for U in (4.0, 8.0)]
    options = {"n_electrons": 16, "n_det": 16, "n_beta": 6, "max_iter": 20_000}
    return {
        "tv_ground_state": [GroundStates(ring(L, V)) for L in (8, 10) for V in (1.5, 2.5)],
        "tv_thermal": [Mixtures(ring(8, 1.5), objective, M) for objective in ("renyi2", "vn") for M in SIZES],
        "hubbard_2d": [GroundStates(problem, projected) for problem in clusters for projected in (False, True)],
        "hubbard4x4_fed": [Basis(U=U, seed=seed, **options) for U in (4, 8) for seed in range(3)],
    }


# --- Tables ---


def per_site(task: Config, root: Path) -> pd.DataFrame:
    """Results of one calculation, with energies and variances per site."""
    table, n_sites = pd.DataFrame(load(task, root)), task.problem.lattice.n_sites
    names = {"E": "E_per_site", "variance": "var_per_site"}
    return table.assign(**{name: table[name] / n_sites for name in (*names, "start_spread")}).rename(columns=names)


def ring_table(tasks: list[GroundStates], root: Path) -> pd.DataFrame:
    tables = []
    for task in tasks:
        L, exact = task.problem.lattice.n_sites, ed.exact(task.problem).energy
        table = per_site(task, root).assign(L=L, V=task.problem.model.V, E_ED_per_site=exact / L)
        tables.append(table.assign(err_per_site=table.E_per_site - table.E_ED_per_site))
    return pd.concat(tables)


def mixture_table(tasks: list[Mixtures], root: Path) -> pd.DataFrame:
    """Free energies of the mixtures, of the Gibbs state and of the state with the lowest Rényi-2 free energy.

    `F_rank_M_ED` is the lowest von Neumann free energy of any state of rank `M`.
    """
    tables = []
    for task in tasks:
        L, exact = task.problem.lattice.n_sites, ed.exact(task.problem)
        levels = np.sort(np.repeat(exact.arrays["energy"], exact.arrays["multiplicity"]))
        references = []
        for T in TEMPERATURES:
            gibbs, optimum = exact.thermal(1 / T), exact.renyi2(1 / T)
            free = {"F_ED": gibbs["free_energy"], "F_rank_M_ED": -T * logsumexp(-levels[: task.M] / T)}
            free |= {"F_2_opt_ED": optimum["free_energy"], "F_2_Gibbs": gibbs["energy"] - T * gibbs["renyi2"]}
            references.append({f"{name}_per_site": value / L for name, value in free.items()})
        table = per_site(task, root).assign(L=L, V=task.problem.model.V, M=task.M, objective=task.objective)
        table["F_vn_per_site"] = table.E_per_site - table["T"] * table.S_vn / L
        table["F_2_per_site"] = table.E_per_site - table["T"] * table.S_2 / L
        tables.append(pd.concat([table, pd.DataFrame(references)], axis=1))
    return pd.concat(tables)


def recovery(table: pd.DataFrame) -> pd.Series:
    """Recovered part of the correlation energy in %, that is of the exact energy minus the one of one determinant."""
    return 100 * (table.E_UHF_per_site - table.E_per_site) / (table.E_UHF_per_site - table.E_ED_per_site)


def hubbard_table(tasks: list[GroundStates], root: Path) -> pd.DataFrame:
    tables = []
    for task in tasks:
        (Lx, Ly), U = task.problem.lattice.shape, task.problem.model.U
        exact = EXACT[U] if Lx == 4 else ed.exact(task.problem).energy / 8
        single = load(GroundStates(task.problem), root)["E"][0] / (Lx * Ly)
        table = per_site(task, root).assign(Lx=Lx, Ly=Ly, U=U, projected=task.projected)
        table = table.assign(E_ED_per_site=exact, E_UHF_per_site=single)
        tables.append(table.assign(err_per_site=table.E_per_site - exact, corr_recovery_pct=recovery(table)))
    return pd.concat(tables)


def symmetric_table(tasks: list[Basis], root: Path) -> pd.DataFrame:
    """Lowest energy of the three starts with `M` determinants."""
    rows = []
    for U in (4, 8):
        bases = {task.seed: load(task, root) for task in tasks if task.U == U}
        single = load(GroundStates(torus(4, 4, U)), root)["E"][0] / 16
        for M in (1, 2, 4, 8, 12, 16):
            energies = {seed: basis["energies"][M - 1] / 16 for seed, basis in bases.items()}
            seed = min(energies, key=energies.get)
            row = {"U": U, "M": M, "E_per_site": energies[seed], "converged": bases[seed]["converged"][:M].all()}
            row |= {"E_ED_per_site": EXACT[U], "E_UHF_per_site": single, "seed": seed, "n_starts": len(bases)}
            rows.append(row | {"start_spread": max(energies.values()) - energies[seed]})
    table = pd.DataFrame(rows)
    return table.assign(corr_recovery_pct=recovery(table))


_STARTS = ["residual", "converged", "n_starts", "n_converged", "start_spread"]
_FREE = ["F_vn", "F_2", "E", "S_vn", "S_2", "var", "F_ED", "F_rank_M_ED", "F_2_opt_ED", "F_2_Gibbs"]
_ENERGIES = ["E_per_site", "E_ED_per_site"]
TABLES = {
    "tv_ground_state": (ring_table, ["L", "V", "M", *_ENERGIES, "err_per_site", "var_per_site", *_STARTS]),
    "tv_thermal": (
        mixture_table,
        ["L", "V", "objective", "M", "T", *(q if q in ("S_vn", "S_2") else f"{q}_per_site" for q in _FREE), *_STARTS],
    ),
    "hubbard_2d": (
        hubbard_table,
        ["Lx", "Ly", "U", "projected", "M", *_ENERGIES, "err_per_site", "corr_recovery_pct", "var_per_site", *_STARTS],
    ),
    "hubbard4x4_fed": (
        symmetric_table,
        ["U", "M", *_ENERGIES, "corr_recovery_pct", "converged", "seed", "n_starts", "start_spread"],
    ),
}


def collect(points: dict[str, list[Config]], root: Path) -> None:
    """Write the tables whose calculations are complete."""
    with jax.enable_x64():
        for name, tasks in finished(points, root):
            table, columns = TABLES[name]
            write_rows(HERE / f"{name}.csv", table(tasks, root)[columns].to_dict("records"))


# --- Figure ---


def curves(table: pd.DataFrame, columns: list[str]):
    """Rows with equal `columns`, and the style of their curve."""
    colors = (plotting.BLUE, plotting.RUST, plotting.TEAL, plotting.GOLD)
    for (key, rows), color, marker in zip(table.groupby(columns), colors, "os^D"):
        yield key, rows, {"color": color, "marker": marker}


def legends(ax, colors: str, lines: str, solid: str, dashed: str) -> None:
    """A legend for the colors and one for the two kinds of lines, at the given places."""
    first = ax.legend(loc=colors, fontsize=7.4, handlelength=1.4, frameon=True, framealpha=1, edgecolor="none")
    style = {"color": plotting.INK, "marker": "o"}
    handles = [Line2D([], [], label=solid, **style), Line2D([], [], label=dashed, ls="--", mfc="white", **style)]
    ax.legend(handles=handles, loc=lines, fontsize=7.4, handlelength=1.8)
    ax.add_artist(first)


@plotting.style()
def plot() -> None:
    names = ("tv_ground_state", "tv_thermal", "hubbard_2d")
    rings, mixtures, hubbard = (pd.read_csv(HERE / f"{name}.csv") for name in names)
    figure, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(9.6, 7.2))
    open_line = {"ls": "--", "mfc": "white", "lw": 1.0}

    for (L, V), rows, style in curves(rings, ["L", "V"]):
        a.plot(rows.M, rows.err_per_site.clip(1e-12), label=f"$L={L},\\ V/t={V}$", **style)
        a.plot(rows.M, rows.var_per_site.clip(1e-12), **style, **open_line)
    a.set(title="(a) Ground state of the $t$-$V$ ring", yscale="log", ylabel="Error and variance of the energy")
    legends(a, "lower left", "upper right", r"$(E_M - E_\mathrm{ED})/L$", r"$\mathrm{Var}_M(H)/L$")

    neumann, renyi = mixtures[mixtures.objective == "vn"], mixtures[mixtures.objective == "renyi2"]
    exact = neumann[neumann.M == 1]
    b.plot(exact["T"], exact.F_ED_per_site, color=plotting.INK, label="Gibbs state")
    b.plot(exact["T"], exact.F_2_opt_ED_per_site, ":", color=plotting.GRAY, label=r"Lowest $F_2$")
    for (M,), rows, style in curves(neumann, ["M"]):
        b.plot(rows["T"], rows.F_vn_per_site, label=rf"$F_\mathrm{{vN}}$, $M={M}$", **style)
    rows = renyi[renyi.M == 8]
    b.plot(rows["T"], rows.F_2_per_site, "D", color=plotting.PLUM, label="$F_2$, $M=8$", **open_line)
    b.set(title="(b) Mixtures, $L=8$, $V/t=1.5$", xlabel="Temperature $T/t$", ylabel="Free energy per site / $t$")
    b.legend(loc="lower left", fontsize=7.4, ncols=2)

    for (Lx, Ly, U), rows, style in curves(hubbard, ["Lx", "Ly", "U"]):
        label = rf"${Lx}\times{Ly},\ U/t={U:g}$"
        for projected, line, name in ((True, {}, label), (False, open_line, None)):
            part = rows[rows.projected == projected]
            c.plot(part.M, part.corr_recovery_pct, label=name, **style, **line)
            d.plot(part.var_per_site, part.err_per_site, label=name, **style, **line)
    c.axhline(100, color=plotting.GRAY, ls=":", lw=0.9)
    c.set(title="(c) Correlation energy of the Hubbard model", ylabel="Recovered part (%)")
    d.set(title="(d) Hubbard model", xlabel=r"Variance $\mathrm{Var}_M(H)/N$ ($t^2$)", xlim=(0, None), ylim=(0, 0.125))
    d.set_ylabel(r"Error $\Delta E/N$ ($t$)")
    for ax in (c, d):
        legends(ax, "upper left", "lower right", r"Projected onto $\mathbf{k}=0$", "Not projected")
    for ax in (a, c):
        ax.set_xscale("log", base=2)
        ax.set(xlabel="Slater determinants $M$", xticks=SIZES, xticklabels=SIZES)
    plotting.savefig(figure, HERE / "fig1_fermion_lcgs.pdf", webp=ASSET, close=True)


if __name__ == "__main__":
    points = grid()
    sweep_cli(points, compute, partial(collect, points), RUNS, plot=plot)
