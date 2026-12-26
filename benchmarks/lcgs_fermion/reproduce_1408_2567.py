r"""Tables I and II and Figs. 2–9 of R. Rodríguez-Guzmán, C. A. Jiménez-Hoyos and G. E. Scuseria, `arXiv:1408.2567`.

Ground states of the Hubbard model on periodic lattices as sums of Slater determinants with exact spin and space-group
symmetry. The determinants are added one after the other (`gaussianx.models.hubbard_fed`).

- Figs. 2, 6 and 7: energies, momentum distribution and spin correlations on $4 \times 4$ sites.
- Fig. 3: correlation energy of half-filled $6 \times 6$ and $8 \times 8$ lattices.
- Figs. 4, 5, 8 and 9: densities of single determinants and correlations for 56 electrons on $16 \times 4$ sites.
- Tables I and II: energies on $4 \times 4$ sites with the numbers of determinants in the paper.

Run from the repository root (needs `gaussianx[benchmarks]`)::

    python benchmarks/lcgs_fermion/reproduce_1408_2567.py --workers 3
    python benchmarks/lcgs_fermion/reproduce_1408_2567.py --stage collect  # `data_1408/` and the figures

`--stage plot` only draws the figures (`figures_1408.py`).

The figures use up to 6 real collinear determinants, and each minimization stops after 35 or 45 iterations. With
`--cluster` they use up to 20 determinants and 120 iterations, and the bases of the tables with up to 160 determinants
are computed as well. `--basis-row I` computes only the basis `I` of the tables (0 to 21), best on a GPU; when all 22 are
there, `--cluster --stage collect` writes `published_basis.csv`. Every determinant is stored as soon as it is found, so a
repeated command continues an interrupted calculation.
"""

import json
from argparse import ArgumentParser
from copy import replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import figures_1408
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx import plotting
from gaussianx.experiment import Config, Run, cache_or_run, finished, read_arrays, sweep_cli, write_arrays, write_rows
from gaussianx.minimizers import solve_generalized_eigen
from gaussianx.models.hubbard_fed import (
    FEDResult,
    HubbardFEDSpec,
    fed_intrinsic_densities,
    fed_projected_observables,
    greedy_fed_hubbard,
)

HERE = Path(__file__).resolve().parent
DATA, RUNS = HERE / "data_1408", HERE / "runs"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "rodriguez_guzman_2014_fed"

# Energies as printed, per site in Table I and total in Table II. The number of digits gives the rounding.
PRINTED = pd.read_csv(DATA / "published_tables.csv", dtype={"E": str})
# Exact energies per site of the half-filled 4 x 4 lattice for the interactions `U` in Fig. 2, from `gaussianx.ed.exact`
EXACT = {2: -1.126098, 4: -0.851366, 8: -0.529305, 12: -0.374514, 16: -0.288241}
# Energies at half filling and U = 4t from quantum Monte Carlo, which the paper uses as exact ones in Eq. (7)
QUANTUM_MONTE_CARLO = {6: -30.89, 8: -55.09}


class Basis(Config, kw_only=True):
    """Determinants that are added one after the other, with at most `max_iter` iterations for each of them.

    `n_beta` is the number of nodes for the spin projection. The default is exact.
    """

    Lx: int = 4
    Ly: int = 4
    n_electrons: int
    U: int
    irrep: str = "A1"
    ansatz: Literal["uhf", "ghf"] = "uhf"
    n_det: int
    n_beta: int | None = None
    max_iter: int
    seed: int

    @property
    def spec(self) -> HubbardFEDSpec:
        return HubbardFEDSpec(self.Lx, self.Ly, self.n_electrons, U=self.U)

    def grow(self, fixed=(), on_step=None) -> FEDResult:
        """Add determinants to the `fixed` ones. If these are all, only the coefficients are computed again."""
        return greedy_fed_hubbard(
            self.spec,
            n_det=self.n_det,
            ansatz=self.ansatz,
            irrep=self.irrep,
            n_beta=self.n_beta,
            max_opt_iter=self.max_iter,
            chunk_size=256,
            seed=self.seed,
            fixed=fixed,
            on_step=on_step,
        )

    def compute(self, run: Run) -> tuple[dict, None]:
        """Store the result after every new determinant, and continue from what is already stored in `run`."""
        done = run.load_arrays() if run.arrays_path.is_file() else {"orbitals": (), "iterations": (), "converged": ()}
        known = len(done["orbitals"])

        def save(result: FEDResult) -> None:
            if len(result.energies) > known:
                run.save_arrays(
                    {
                        "orbitals": result.state.branches.orbitals,
                        "overlap": result.overlap,
                        "hamiltonian": result.hamiltonian,
                        "energies": result.energies,
                        "overlap_cut": result.overlap_cut,
                        "iterations": [*done["iterations"], *result.iterations[known:]],
                        "converged": [*done["converged"], *result.converged[known:]],
                    }
                )

        return {"E": self.grow(done["orbitals"], save).energies[-1]}, None


def load(task: Config, root: Path) -> dict[str, np.ndarray]:
    """Stored results of a calculation, which is done first if they are missing."""
    return cache_or_run(task, partial(compute, task), root=root).load_arrays()


class Replay(Config):
    """The last determinant of a basis again with the limit `max_iter`, to see how much the first limit costs."""

    basis: Basis
    max_iter: int

    def compute(self, run: Run) -> tuple[dict, dict]:
        earlier = load(self.basis, run.path.parent)["orbitals"][:-1]
        result = replace(self.basis, max_iter=self.max_iter).grow(earlier)
        names = ("energies", "overlap_cut", "iterations", "converged")
        return {}, {name: getattr(result, name)[-1:] for name in names}


class Correlations(Config):
    """Momentum distribution and correlations of the state in a basis."""

    basis: Basis

    def compute(self, run: Run) -> tuple[dict, dict]:
        result = self.basis.grow(load(self.basis, run.path.parent)["orbitals"])
        return {}, fed_projected_observables(self.basis.spec, result.state, result.projector)


def compute(task: Config, run: Run) -> tuple[dict, dict | None]:
    start = perf_counter()
    with jax.enable_x64():
        metrics, arrays = task.compute(run)
    return metrics | {"seconds": perf_counter() - start}, arrays


def printed_basis(index: int) -> list[Config]:
    """A row of Table I or a collinear basis of Table II, and a replay that tests the limit of 200 iterations.

    Row 3 ($U = 4t$, $N_e = 8$) is also computed from another start with up to 1000 iterations.
    """
    row = PRINTED[(PRINTED.table == "I") | (PRINTED.ansatz == "uhf")].iloc[index]
    U, Ne = int(row.U), int(row.Ne)
    options = {"irrep": row.irrep, "ansatz": row.ansatz, "n_det": int(row.n)}
    basis = Basis(n_electrons=Ne, U=U, max_iter=200, seed=100 * U + Ne, **options)
    other_start = [replace(basis, max_iter=1000, seed=basis.seed + 1)] if index == 3 else []
    return [basis, *other_start, Replay(basis, 1000)]


def grid(large: bool) -> dict[str, list[Config]]:
    """Calculations for every file in `data_1408/`."""
    small = []
    for row in PRINTED[PRINTED.table == "I"].itertuples():
        n_det = 1 if row.Ne == 4 else (10 if large else 6) if row.Ne == 16 else (12 if large else 4)
        small.append((row.U, row.Ne, row.irrep, n_det, 100 * row.U + row.Ne))
    small += [(U, 16, "A1", 10 if large else 6, 500 + U) for U in (2, 16)]
    energies = [
        Basis(n_electrons=Ne, U=U, irrep=irrep, n_det=n, n_beta=6, max_iter=120 if large else 45, seed=seed)
        for U, Ne, irrep, n, seed in small
    ]
    options = {"U": 4, "n_beta": 6, "max_iter": 90 if large else 35}
    squares = [
        Basis(Lx=6, Ly=6, n_electrons=36, irrep="B1", n_det=20 if large else 4, seed=806, **options),
        Basis(Lx=8, Ly=8, n_electrons=64, irrep="A1", n_det=16 if large else 3, seed=808, **options),
    ]
    options = {"n_electrons": 56, "n_beta": 8, "n_det": 12 if large else 3, "max_iter": 80 if large else 35}
    long = [Basis(Lx=16, Ly=4, U=U, seed=1600 + U, **options) for U in (2, 4, 8, 12)]
    points = {
        "table1_4x4": energies,
        "hubbard_4x4_figs67": [Correlations(basis) for basis in energies if basis.n_electrons == 14],
        "fig3_kappa_6x6_8x8": squares,
        "hubbard_16x4_figs4589": [Correlations(basis) for basis in long],
    }
    if large:
        points["published_basis"] = [task for index in range(22) for task in printed_basis(index)]
    return points


# --- Tables and data files ---


def energy_table(bases: list[Basis], root: Path) -> list[dict[str, Any]]:
    """Energies with one and with all determinants."""
    table = PRINTED[PRINTED.table == "I"]
    exact = dict(zip(zip(table.U, table.Ne), table.E_ED)) | {(U, 16): energy for U, energy in EXACT.items()}
    rows = []
    for basis in bases:
        energies = load(basis, root)["energies"] / 16
        rows.append(
            {
                "U": basis.U,
                "Ne": basis.n_electrons,
                "irrep": basis.irrep,
                "E_SR_per_site": energies[0],
                "E_FED_per_site": energies[-1],
                "n_det": basis.n_det,
                "E_ED_per_site": exact[basis.U, basis.n_electrons],
            }
        )
    return rows


def correlation_energies(bases: list[Basis], root: Path) -> dict[str, Any]:
    r"""Energies and $\kappa$ (Eq. 7), the part of the correlation energy that they contain, in %."""
    out = {}
    for basis in bases:
        L, spec, energies = basis.Lx, basis.spec, load(basis, root)["energies"]
        levels = np.linalg.eigvalsh(spec.hopping_matrix())
        restricted = 2 * levels[: spec.n_electrons // 2].sum() + spec.U * spec.n_electrons**2 / (4 * spec.n_sites)
        kappa = 100 * (restricted - energies) / (restricted - QUANTUM_MONTE_CARLO[L])
        out |= {f"E_L{L}": (f"n_det_L{L}", energies), f"kappa_L{L}": (f"n_det_L{L}", kappa), f"e_rhf_L{L}": restricted}
    return out


def correlation_arrays(tasks: list[Correlations], root: Path) -> dict[str, Any]:
    """For every `U` the energies `E`, spin and charge densities `sd` and `cd`, and the correlations.

    The densities are those of the first three determinants. The correlations have the names of
    `fed_projected_observables`.
    """
    out = {}
    for task in tasks:
        basis = load(task.basis, root)
        shape = (-1, task.basis.Lx, task.basis.Ly)
        spin, charge = zip(*map(fed_intrinsic_densities, basis["orbitals"][:3]))
        arrays = {
            "E": ("n_det", basis["energies"]),
            "sd": (("determinant", "x", "y"), np.reshape(spin, shape)),
            "cd": (("determinant", "x", "y"), np.reshape(charge, shape)),
            **{name: (("qx", "qy"), values) for name, values in load(task, root).items()},
        }
        out |= {f"{name}_U{task.basis.U}": array for name, array in arrays.items()}
    return out


def printed_basis_tables(tasks: list[Config], root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Energies after every determinant, and final energies with smaller cuts of the overlap eigenvalues."""
    # Table I has energies per site and Table II total energies. The noncollinear rows of Table II are also in Table I,
    # which comes first.
    printed = {}
    for row in PRINTED.itertuples():
        printed.setdefault((row.ansatz, row.U, row.Ne), (float(row.E), row.E_ED, 1 if row.table == "I" else 16))
    rows, cuts = [], []
    for task in tasks:
        basis = task.basis if isinstance(task, Replay) else task
        name = {"ansatz": basis.ansatz, "U": basis.U, "Ne": basis.n_electrons, "irrep": basis.irrep}
        E, E_ED, size = printed[basis.ansatz, basis.U, basis.n_electrons]
        kind = "replay" if isinstance(task, Replay) else "grow" if task.max_iter == 200 else "check"
        arrays = load(task, root)
        steps = zip(*(arrays[key] for key in ("energies", "iterations", "converged", "overlap_cut")))
        first = basis.n_det - len(arrays["energies"]) + 1
        for n, (energy, iterations, converged, cut) in enumerate(steps, first):
            rows.append(
                name
                | {"run": kind, "seed": basis.seed, "max_iter": task.max_iter, "n_published": basis.n_det, "n": n}
                | {"E_per_site": energy / 16, "iterations": iterations, "converged": bool(converged)}
                | {"overlap_cut": cut, "E_published": E / size, "E_ED": E_ED / size}
            )
        if kind == "grow":
            H, S = jnp.asarray(arrays["hamiltonian"]), jnp.asarray(arrays["overlap"])
            final = {
                f"E_per_site_cut_{cut:g}": float(solve_generalized_eigen(H, S, rtol=cut)[0]) / 16
                for cut in (1e-9, 1e-11, 1e-13)
            }
            cuts.append(name | {"n": basis.n_det} | final)
    return rows, cuts


def collect(points: dict[str, list[Config]], root: Path) -> None:
    """Write the files whose calculations are complete."""
    arrays = {"fig3_kappa_6x6_8x8": correlation_energies}
    arrays |= dict.fromkeys(("hubbard_4x4_figs67", "hubbard_16x4_figs4589"), correlation_arrays)
    with jax.enable_x64():
        for name, tasks in finished(points, root):
            if name in arrays:
                write_arrays(DATA / f"{name}.nc", xr.Dataset(arrays[name](tasks, root)))
            elif name == "table1_4x4":
                write_rows(DATA / f"{name}.csv", energy_table(tasks, root))
            else:
                rows, cuts = printed_basis_tables(tasks, root)
                write_rows(DATA / f"{name}.csv", rows)
                write_rows(DATA / f"{name}_cuts.csv", cuts)
                most = PRINTED.groupby("ansatz").n.max()
                summary = {"determinants": f"GHF ≤{most.ghf}, UHF ≤{most.uhf}"}
                text = json.dumps(summary, ensure_ascii=False, indent=1) + "\n"
                (DATA / f"{name}.json").write_text(text, encoding="utf-8")


@plotting.style()
def plot() -> None:
    small, squares, long = (
        read_arrays(DATA / f"{name}.nc", as_dict=True)
        for name in ("hubbard_4x4_figs67", "fig3_kappa_6x6_8x8", "hubbard_16x4_figs4589")
    )
    figures = {
        "fig2_4x4_err": figures_1408.fig2(pd.read_csv(DATA / "table1_4x4.csv")),
        "fig3_kappa": figures_1408.fig3(squares),
        "fig4_stripes_u8": figures_1408.stripes(long, 8),
        "fig5_stripes_u2": figures_1408.stripes(long, 2),
        "fig6_nk_4x4": figures_1408.fig6(small),
        "fig7_sq_4x4": figures_1408.fig7(small),
        "fig8_16x4_corr": figures_1408.fig8(long),
        "fig9_16x4_pair": figures_1408.fig9(long),
        "tables_basis": figures_1408.tables(pd.read_csv(DATA / "published_basis.csv"), PRINTED),
    }
    for name, figure in figures.items():
        pdf = HERE / f"fig_1408_{name.removeprefix('fig')}.pdf"
        plotting.savefig(figure, pdf, webp=ASSETS / f"repro_1408_{name}.webp", close=True)


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--cluster", action="store_true")
    parser.add_argument("--basis-row", type=int)
    options, others = parser.parse_known_args()
    points = grid(options.cluster)
    selected = points if options.basis_row is None else {"published_basis": printed_basis(options.basis_row)}
    sweep_cli(selected, compute, partial(collect, points), RUNS, plot=plot, argv=others)
