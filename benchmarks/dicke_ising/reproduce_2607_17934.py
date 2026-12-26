r"""Data of Figs. 2 to 8 of Mendonça, Wang and Jachymski (arXiv:2607.17934v1): Dicke and Dicke–Ising ground states.

The variational method of the paper (NGS), `gaussianx.models.dicke_ising.solve_dicke_ising_ngs`, is compared with a
reference: the exact ground state of one spin $N/2$ for $J = 0$, and DMRG of the spins and the photon mode otherwise.
Energies and photon numbers are per spin, except for the total energies of Figs. 5(b) and 6.

Run from the repository root::

    python benchmarks/dicke_ising/reproduce_2607_17934.py --workers 8 \
        --figures fig2_dicke fig3a_phase_diagram cuts_multi_N fig5b fig6_truncation
    python benchmarks/dicke_ising/reproduce_2607_17934.py --stage collect  # tables and figures

`cuts_multi_N` are the scans over $g$ behind Figs. 3(b-e), 4, 5(a), 7 and 8. The timed runs of Fig. 5(c), `fig5c`, take
about 135 core-hours on two threads each. Run them on idle cores, for example as task `i` of a job array::

    OMP_NUM_THREADS=2 python benchmarks/dicke_ising/reproduce_2607_17934.py --figures fig5c --shard i 100
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import functools
import itertools
import math
from pathlib import Path
from time import perf_counter
from typing import Any

from figures import FIG5_G, FIGURES, SIZES, product_state
import jax
import numpy as np
import xarray as xr

from gaussianx import plotting
from gaussianx.experiment import Choice, Run, SweepOptions, make_files, read_data, run_cli, stacked
from gaussianx.models import dicke_ising as di
from gaussianx.results import SolveResult
from gaussianx.tn import dicke_ising as dmrg

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/mendonca_2026_dicke_ising"


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def row(result: SolveResult, N: int) -> dict[str, Any]:
    """Energy and photon number divided by `N`, the other observables, and the convergence of one solve."""
    aux = result.aux
    out = {"e": result.objective / N, "converged": result.converged}
    if "n_photons" in aux:
        out["n"] = aux["n_photons"] / N
    if isinstance(result.value, di.DickeIsingNGS):
        out |= {"lam": result.value.lam, "xi": result.value.xi}
    names = {"mz": "mz", "ms2": "ms2", "max_bond": "chi", "cutoff_tail": "tail", "spins_converged": "spins_converged"}
    return out | {short: aux[name] for name, short in names.items() if name in aux}


def columns(rows: Sequence[dict[str, Any]], suffix: str = "") -> dict[str, np.ndarray]:
    return {name + suffix: np.array([r[name] for r in rows]) for name in rows[0]}


Solve = Callable[[int, Any], tuple[Any, dict[str, Any]]]


def lower_of_two_sweeps(
    x: np.ndarray, window: tuple[float, float], upward: tuple[Solve, Any], downward: tuple[Solve, Any]
) -> list[dict[str, Any]]:
    """The row of lower energy at every point of `x`, from a sweep in each direction.

    One sweep goes up from the first point to the end of the window, the other down from the last point to its start.
    Each is given by `solve(k, state)`, which returns the new state and the row at `x[k]`, and by its first state. Every
    solve starts from the state before, so a sweep stays in its phase beyond a first-order transition.
    """
    best = [{"e": math.inf}] * len(x)
    up, down = np.flatnonzero(x <= window[1] + 1e-9), np.flatnonzero(x >= window[0] - 1e-9)[::-1]
    for points, (solve, state) in ((up, upward), (down, downward)):
        for k in points:
            state, new = solve(k, state)
            if new["e"] < best[k]["e"]:
                best[k] = new
    return best


class Dicke(Choice):
    """Fig. 2 for one size. The spins form one spin N/2."""

    N: int
    n_max: int
    g: tuple[float, ...]

    def arrays(self) -> dict[str, np.ndarray]:
        models = [di.DickeIsingModel(self.N, g=g) for g in self.g]
        spins, options = di.exact_dicke_spin_solver(self.N), dict(tol=1e-14, x_tol=1e-5, max_steps=80)
        ngs = [row(di.solve_dicke_ising_ngs(m, spins, **options).checked(), self.N) for m in models]
        exact = [row(di.solve_dicke_exact(m, n_max=self.n_max), self.N) for m in models]
        return columns(ngs, "_ngs") | columns(exact, "_ref")


class DickeDMRG(Choice):
    """One point of Fig. 2 with DMRG of all spins."""

    N: int
    n_max: int
    g: float

    def arrays(self) -> dict[str, np.ndarray]:
        model, options = di.DickeIsingModel(self.N, g=self.g), dict(cutoffs=1e-11, tol=1e-10)
        spins = dmrg.make_dicke_ising_dmrg_spin_solver(self.N, max_bond=32, max_sweeps=20, **options)
        ngs = di.solve_dicke_ising_ngs(model, spins, tol=1e-11).checked()
        exact = dmrg.solve_dicke_ising_reference_dmrg(model, n_max=self.n_max, max_bond=64, max_sweeps=25, **options)
        return columns([row(ngs, self.N)], "_ngs") | columns([row(exact.checked(), self.N)], "_ref")


class IsingRing(Choice):
    r"""Ring in the fields $\varepsilon/2$ along $z$ and `h` along $x$, which photons without correlations exert."""

    J: float
    N: int
    h: tuple[float, ...]

    def arrays(self) -> dict[str, np.ndarray]:
        def solve(k: int, spins: Any) -> tuple[Any, dict[str, Any]]:
            options = dict(max_bond=48, cutoffs=1e-9, tol=1e-9, max_sweeps=14)
            result = dmrg.solve_ising_mixed_field_dmrg(self.N, self.J, self.h[k], p0=spins, **options)
            return result.value, row(result, self.N)

        normal = dmrg.make_spin_seed_mps(self.N, "afm" if self.J < -0.25 else "fm")
        polarized = dmrg.make_spin_seed_mps(self.N, "sx_plus")
        h = np.array(self.h)
        return columns(lower_of_two_sweeps(h, (h[0], h[-1]), (solve, normal), (solve, polarized)))


class Ring(Choice):
    """The variational method with DMRG for the spins, and the reference DMRG, against g."""

    J: float
    N: int
    g: tuple[float, ...]
    window: tuple[float, float]  # couplings around the transition, computed from both phases
    normal: str  # spins of the normal phase
    n_max: int
    ngs_bond: int
    reference_bond: int

    def arrays(self) -> dict[str, np.ndarray]:
        N, g, sweeps = self.N, np.array(self.g), dict(cutoffs=1e-8, tol=1e-8)
        models = [di.DickeIsingModel(N, g=x, J=self.J) for x in self.g]
        spins = dmrg.make_dicke_ising_dmrg_spin_solver(N, max_bond=self.ngs_bond, max_sweeps=8, **sweeps)

        def variational(k: int, state: di.DickeIsingNGS) -> tuple[di.DickeIsingNGS, dict[str, Any]]:
            result = di.solve_dicke_ising_ngs(models[k], spins, state, tol=1e-8 / N, x_tol=1e-3, max_steps=15)
            return result.value, row(result, N)

        normal = di.DickeIsingNGS(0.35, 0.05, 0.0, dmrg.make_spin_seed_mps(N, self.normal))
        superradiant = di.DickeIsingNGS(0.2, 0.02, 0.45 * N, dmrg.make_spin_seed_mps(N, "sx_plus"))
        ngs = lower_of_two_sweeps(g, self.window, (variational, normal), (variational, superradiant))

        def reference(k: int, state: Any) -> tuple[Any, dict[str, Any]]:
            options = dict(max_bond=self.reference_bond, max_sweeps=10, seed=42 + k, **sweeps)
            result = dmrg.solve_dicke_ising_reference_dmrg(models[k], n_max=self.n_max, p0=state, **options)
            return result.value, row(result, N)

        def reference_upward(k: int, state: Any) -> tuple[Any, dict[str, Any]]:
            # On a small ring near the transition the ground state is even under a -> -a, and a random start finds it.
            random = N <= 20 and self.window[0] <= g[k] <= self.window[1]
            return reference(k, None if random else state)

        alpha = -math.sqrt(max(0.05, ngs[-1]["n"]) * N)
        normal = dmrg.make_spin_boson_seed_mps(N, self.n_max, self.normal)
        superradiant = dmrg.make_spin_boson_seed_mps(N, self.n_max, "sx_plus", alpha=alpha)
        exact = lower_of_two_sweeps(g, self.window, (reference_upward, normal), (reference, superradiant))
        return columns(ngs, "_ngs") | columns(exact, "_ref")


class Truncation(Choice):
    """Total energy of the reference against g for one largest photon number (Fig. 6)."""

    J: float
    N: int
    g: tuple[float, ...]
    window: tuple[float, float]
    n_max: int

    def arrays(self) -> dict[str, np.ndarray]:
        def solve(k: int, state: Any) -> tuple[Any, dict[str, Any]]:
            model = di.DickeIsingModel(self.N, g=self.g[k], J=self.J)
            options = dict(max_bond=96, cutoffs=1e-12, tol=1e-11, max_sweeps=18)
            result = dmrg.solve_dicke_ising_reference_dmrg(model, n_max=self.n_max, p0=state, **options)
            return result.value, row(result, 1)

        normal = dmrg.make_spin_boson_seed_mps(self.N, self.n_max)
        superradiant = dmrg.make_spin_boson_seed_mps(self.N, self.n_max, "sx_plus", alpha=-math.sqrt(1.25 * self.N))
        return columns(lower_of_two_sweeps(np.array(self.g), self.window, (solve, normal), (solve, superradiant)))


class Trace(Choice):
    """Total energy after every step of the variational method from a poor start (Fig. 5(b))."""

    g: float
    lam: float
    Sx: float  # per spin
    spins: str
    J: float = -0.8
    N: int = 100

    def arrays(self) -> dict[str, np.ndarray]:
        spins = dmrg.make_dicke_ising_dmrg_spin_solver(self.N, max_bond=96, cutoffs=1e-8, tol=1e-9, max_sweeps=15)
        start = di.DickeIsingNGS(self.lam, 0.0, self.Sx * self.N, dmrg.make_spin_seed_mps(self.N, self.spins))
        model = di.DickeIsingModel(self.N, g=self.g, J=self.J)
        options = dict(tol=1e-9 / self.N, x_tol=3e-4, max_steps=22, accelerate=False)
        return {"energies": di.solve_dicke_ising_ngs(model, spins, start, **options).checked().aux["history"]}


# Footnote 1 of the paper: random starts, cutoff and tolerance 1e-8, at least ten sweeps. quimb counts each direction.
MIN_SWEEPS = 20
MAX_STEPS = 20
TIMED = dict(cutoffs=1e-8, tol=1e-8, max_sweeps=60, threads=None)  # as many threads as the environment sets


def timed(solve: Callable[..., SolveResult], N: int, *args: Any) -> dict[str, Any]:
    start = perf_counter()
    result = solve(N, *args)
    return {"seconds": perf_counter() - start, "steps": result.steps} | row(result, N)


class TimedNGS(Choice):
    """Timed runs of the variational method, each from a random spin state (Fig. 5(c))."""

    g: float
    lam: tuple[float, ...]
    Sx: tuple[float, ...]  # per spin
    seeds: tuple[int, ...]
    J: float = -0.8
    N: int = 100

    def arrays(self) -> dict[str, np.ndarray]:
        def solve(N: int, lam: float, Sx: float, seed: int) -> SolveResult:
            first, later = (
                dmrg.make_dicke_ising_dmrg_spin_solver(N, min_sweeps=n, max_bond=128, seed=seed, **TIMED)
                for n in (MIN_SWEEPS, 2)
            )

            def spins(coefficients: dict[str, float], state: Any) -> SolveResult:
                return (first if state is None else later)(coefficients, state)

            model, start = di.DickeIsingModel(N, g=self.g, J=self.J), di.DickeIsingNGS(lam, 0.0, Sx * N)
            options = dict(tol=1e-8 / N, x_tol=1e-3, max_steps=MAX_STEPS, accelerate=False)  # the paper's iteration
            return di.solve_dicke_ising_ngs(model, spins, start, **options)

        solve(10, 0.3, 0.2, 0)  # compiles
        return columns([timed(solve, self.N, *start) for start in zip(self.lam, self.Sx, self.seeds, strict=True)])


class TimedReference(Choice):
    """Timed runs of the reference, from random states or from a coherent state of `photons` per spin (Fig. 5(c))."""

    g: float
    photons: float | None
    seeds: tuple[int, ...]
    n_max: int = 350  # as in the paper
    J: float = -0.8
    N: int = 100

    def arrays(self) -> dict[str, np.ndarray]:
        def solve(N: int, seed: int) -> SolveResult:
            state = None
            if self.photons is not None:
                state = dmrg.make_spin_boson_seed_mps(N, self.n_max, "sx_plus", alpha=-math.sqrt(self.photons * N))
            model = di.DickeIsingModel(N, g=self.g, J=self.J)
            options = dict(max_bond=200, min_sweeps=MIN_SWEEPS, seed=seed, **TIMED)
            return dmrg.solve_dicke_ising_reference_dmrg(model, n_max=self.n_max, p0=state, **options)

        solve(10, 0)  # compiles
        return columns([timed(solve, self.N, seed) for seed in self.seeds])


def compute(config: Any, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    return {}, config.arrays()


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


def linspaces(*parts: tuple[float, float, int]) -> tuple[float, ...]:
    """Equidistant values from `first` to `last` for every part `(first, last, count)`."""
    return tuple(itertools.chain.from_iterable(np.linspace(*part).tolist() for part in parts))


DICKE_G = linspaces((0.2, 0.8, 31))
DICKE = [Dicke(N=N, n_max=n, g=DICKE_G) for N, n in zip(SIZES, (40, 40, 60, 60, 80, 100, 140), strict=True)]
DICKE_DMRG = DickeDMRG(N=10, n_max=40, g=DICKE_G[20])

# The boundaries of Fig. 3(a) without a closed form, by the name of their axis, and the curves of Figs. 3(b-e).
BOUNDARIES = {
    axis: [IsingRing(J=J, N=60, h=linspaces(*parts)) for J in couplings]
    for axis, couplings, parts in (
        (
            "J_fm_fo",
            (0.52, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00),
            ((0, 0, 1), (0.05, 0.30, 6), (0.40, 2.20, 19)),
        ),
        (
            "J_afm_coarse",
            (-1.00, -0.90, -0.80, -0.70, -0.60, -0.50, -0.45, -0.40),
            ((0, 0, 1), (0.05, 0.45, 7), (0.55, 1.85, 14)),
        ),
        (
            "J_inset",
            (-0.38, -0.36, -0.34, -0.33, -0.32, -0.31, -0.30, -0.29, -0.28, -0.27, -0.26),
            ((0, 0.24, 25), (0.28, 0.88, 13)),
        ),
    )
}
CUTS = {
    "cut_Jp0d4": IsingRing(J=0.4, N=100, h=linspaces((0, 0.30, 13), (0.35, 3.00, 28))),
    "cut_Jp0d8": IsingRing(J=0.8, N=100, h=linspaces((0, 0.25, 8), (0.35, 3.00, 28))),
    "cut_Jm0d8": IsingRing(J=-0.8, N=100, h=linspaces((0, 0.25, 8), (0.35, 1.90, 24))),
    "cut_Jm0d3": IsingRing(J=-0.3, N=100, h=linspaces((0, 0.24, 25), (0.28, 0.85, 16))),
}


def scan(
    J: float,
    g: tuple[float, float],
    window: tuple[float, float],
    normal: str,
    n_max: Iterable[int],
    bonds: tuple[int, int],
) -> list[Ring]:
    """Rings of all sizes at 21 couplings, of which 10 lie in the window."""
    (first, last), (lower, upper) = g, window
    couplings = np.concatenate(
        [
            np.linspace(first, lower, 6, endpoint=False),
            np.linspace(lower, upper, 9, endpoint=False),
            np.linspace(upper, last, 6),
        ]
    )
    shared = dict(J=J, g=tuple(couplings.round(6).tolist()), window=window, normal=normal)
    return [
        Ring(N=N, n_max=n, ngs_bond=bonds[0], reference_bond=bonds[1], **shared)
        for N, n in zip(SIZES, n_max, strict=True)
    ]


RINGS = {
    "J0p4": scan(0.4, (0.4, 1.2), (0.72, 0.90), "fm", (40, 60, 80, 110, 150, 190, 230), (64, 128)),
    "J0p8": scan(0.8, (0.8, 1.2), (0.98, 1.07), "fm", (40, 60, 80, 110, 150, 190, 230), (64, 128)),
    "Jm0p3": scan(-0.3, (0.25, 0.40), (0.295, 0.345), "afm", (20, 24, 28, 32, 40, 48, 56), (80, 192)),
    "Jm0p8": scan(-0.8, (0.7, 0.9), (0.76, 0.83), "afm", (30, 60, 80, 120, 140, 160, 180), (64, 160)),
}

TRACES = [
    Trace(g=0.7, lam=0.6, Sx=0.05, spins="afm"),
    Trace(g=0.8, lam=0.55, Sx=0.35, spins="sx_plus"),
    Trace(g=0.9, lam=0.7, Sx=0.15, spins="sx_plus"),
]


def tens(values: np.ndarray) -> list[tuple[Any, ...]]:
    """Ten values for every task."""
    return list(itertools.batched(values.tolist(), 10))


def timed_ngs(count: int, windows: Sequence[tuple[float, float]]) -> list[list[TimedNGS]]:
    r"""`count` runs for every g, from random $\lambda \in [0.15, 0.55]$ and $\langle S^x \rangle / N$ in a window.

    The paper does not give its starts.
    """
    u = np.random.default_rng(500).random((len(FIG5_G), count, 2))
    bars = []
    for i, (g, (low, high)) in enumerate(zip(FIG5_G, windows, strict=True)):
        lam, Sx = 0.15 + 0.4 * u[i, :, 0], low + (high - low) * u[i, :, 1]
        starts = zip(tens(lam), tens(Sx), tens(700 + 10_000 * i + np.arange(count)), strict=True)
        bars.append([TimedNGS(g=g, lam=lam, Sx=Sx, seeds=seeds) for lam, Sx, seeds in starts])
    return bars


def timed_reference(photons: Sequence[float | None]) -> list[list[TimedReference]]:
    return [
        [TimedReference(g=g, photons=n, seeds=seeds) for seeds in tens(700 + 10_000 * i + np.arange(500))]
        for i, (g, n) in enumerate(zip(FIG5_G, photons, strict=True))
    ]


# The bars of Fig. 5(c) by the prefix of their columns and the method: tasks for each g. At g = 0.7 both references
# start from the same random states, so they share their runs.
TIMINGS = {
    ("", "ngs"): timed_ngs(500, [(0.0, 0.5)] * 3),
    ("phase_", "ngs"): timed_ngs(100, [(0.0, 0.15), (0.30, 0.48), (0.30, 0.48)]),  # windows that suit the phase at g
    ("", "ref"): timed_reference([None, 0.48, 0.68]),
    ("random_", "ref"): timed_reference([None, None, None]),  # as in the paper
}
TRUNCATION = [
    Truncation(J=0.8, N=40, g=linspaces((0.8, 1.2, 33)), window=(0.98, 1.06), n_max=n)
    for n in (40, 60, 80, 100, 120, 160)
]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def with_wall_time(table: Callable[[Any], xr.Dataset]) -> Callable[[Any], xr.Dataset]:
    """Add the wall time of all runs to the `table`, and print how many solves stopped at a cap."""

    @functools.wraps(table)
    def content(runs: Any) -> xr.Dataset:
        different = {run.path: run for run in jax.tree.leaves(runs)}.values()  # some bars of Fig. 5(c) share runs
        flags = [x for run in different for name, x in run.load_arrays().items() if name.startswith("converged")]
        capped, solves = sum(np.sum(~x) for x in flags), sum(x.size for x in flags)
        seconds = sum(run.metrics["seconds"] for run in different)
        print(f"{table.__name__}: {len(different)} runs, {seconds:.0f} s, {capped} of {solves} solves stopped at a cap")
        return table(runs).assign(wall_time=seconds)

    return content


def by_size(runs: Iterable[Run], names: str, axis: str, prefix: str = "") -> dict[str, Any]:
    """Arrays of the runs for all sizes, with the couplings `axis` as their second dimension."""
    return {prefix + name: (("sizes", axis), values) for name, values in stacked(runs, *names.split()).items()}


@with_wall_time
def fig2(runs: dict[str, Any]) -> xr.Dataset:
    table = by_size(runs["sizes"], "e_ngs n_ngs mz_ngs lam_ngs xi_ngs e_ref n_ref mz_ref tail_ref", "g_grid")
    limit = di.dicke_mft_observables(np.array(DICKE_G))
    table |= {name: ("g_grid", np.asarray(x)) for name, x in zip(("e_gs", "n_gs", "mz_gs"), limit, strict=True)}
    one_spin, all_spins, k = runs["sizes"][0].load_arrays(), runs["dmrg"].load_arrays(), DICKE_G.index(DICKE_DMRG.g)
    table |= {f"dmrg_check_{m}_diff": abs(all_spins[f"e_{m}"][0] - one_spin[f"e_{m}"][k]) for m in ("ngs", "ref")}
    return xr.Dataset(table, {"sizes": list(SIZES), "g_grid": list(DICKE_G)})


@with_wall_time
def fig3a(runs: dict[str, Any]) -> xr.Dataset:
    boundaries, g = runs["boundaries"], np.linspace(0.005, 1.25, 2500)

    def onset(axis: str, beyond: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
        """For every ring of a boundary, the first coupling where `beyond(photons, staggered order)` holds."""
        points = []
        for run in boundaries[axis]:
            arrays = run.load_arrays()
            where = beyond(*product_state(np.array(run.config.h), arrays["e"], arrays["ms2"], g))
            points.append(g[np.argmax(where)] if where.any() else math.nan)
        return np.array(points)

    axes: dict[str, Any] = {axis: [run.config.J for run in group] for axis, group in boundaries.items()}
    disordered = onset("J_inset", lambda photons, ms2: ms2 < 0.30)
    table = {
        "N_pd": boundaries["J_inset"][0].config.N,
        "gc_fm_fo": ("J_fm_fo", onset("J_fm_fo", lambda photons, ms2: photons > 1e-4)),
        "gc_afm_coarse": ("J_afm_coarse", onset("J_afm_coarse", lambda photons, ms2: photons > 1e-4)),
        "inset_g_low": ("J_inset", np.fmin(di.dicke_ising_afm_spinodal_g(np.array(axes["J_inset"])), disordered)),
        "inset_g_high": ("J_inset", disordered),
    }
    for name, run in runs["cuts"].items():
        axes[f"{name}_hx"], arrays = list(run.config.h), run.load_arrays()
        table |= {f"{name}_{column}": (f"{name}_hx", arrays[column]) for column in ("e", "mz", "ms2")}
    return xr.Dataset(table, axes)


@with_wall_time
def multi_N(runs: dict[str, list[Run]]) -> xr.Dataset:
    ngs, reference = "e_ngs n_ngs mz_ngs ms2_ngs chi_ngs lam_ngs xi_ngs", "e_ref n_ref mz_ref ms2_ref chi_ref tail_ref"
    table, axes = {}, {"sizes": list(SIZES)}
    for regime, group in runs.items():
        table |= by_size(group, f"{ngs} {reference}", f"{regime}_g", f"{regime}_")
        axes[f"{regime}_g"] = list(group[0].config.g)
    return xr.Dataset(table, axes)


@with_wall_time
def fig5(runs: dict[str, Any]) -> xr.Dataset:
    names = {
        "ngs": dict(t_ngs="seconds", e_ngs="e", chi_ngs="chi", ngs_iters="steps")
        | dict(ngs_converged="converged", ngs_spin_converged="spins_converged"),
        "ref": dict(t_ref="seconds", e_ref="e", chi_ref="chi", ref_converged="converged"),
    }
    table: dict[str, Any] = {"min_half_sweeps": MIN_SWEEPS}
    for (prefix, method), bars in runs["fig5c"].items():
        rows = [[run.load_arrays() for run in tasks] for tasks in bars]
        for name, column in names[method].items():
            values = np.array([np.concatenate([row[column] for row in tasks]) for tasks in rows], dtype=float)
            table[prefix + name] = (("gs", f"{prefix}trial"), values)
    for run in runs["fig5b"]:
        name = f"trace_g{run.config.g}".replace(".", "p")
        table[name] = (f"{name}_iteration", np.abs(np.diff(run.load_arrays()["energies"])))
    return xr.Dataset(table, {"gs": list(FIG5_G)})


@with_wall_time
def fig6(runs: list[Run]) -> xr.Dataset:
    axes = {"nmax_list": [run.config.n_max for run in runs], "g_grid": list(runs[0].config.g)}
    return xr.Dataset({"energies": (("nmax_list", "g_grid"), stacked(runs, "e")["e"])}, axes)


def summary() -> dict[str, Any]:
    """Numbers of the tables that the README and the record quote."""
    names = ("fig2_dicke", "fig3a_phase_diagram", "cuts_multi_N", "fig5_conv_runtime", "fig6_truncation")
    dicke, phases, cuts, cost, cutoffs = (read_data(DATA / f"{name}.nc", as_dict=True) for name in names)
    errors = {}
    for regime in RINGS:
        error = np.abs(cuts[f"{regime}_e_ngs"] - cuts[f"{regime}_e_ref"])
        errors[regime] = {f"max_{x}": cuts[f"{regime}_{x}"].max() for x in ("chi_ngs", "chi_ref", "tail_ref")}
        for N, e in (("N10", error[0]), ("N100", error[-1])):
            errors[regime] |= {f"{N}_max": e.max(), f"{N}_lo": e[0], f"{N}_hi": e[-1]}

    ground = cost["e_ref"].min(axis=1, keepdims=True)  # the best energy known at each g
    runtime: dict[str, Any] = {"gs": cost["gs"], "min_half_sweeps": cost["min_half_sweeps"]}
    for name, values in cost.items():
        if name.endswith(("t_ngs", "t_ref")):  # the times have long tails
            quartiles = np.percentile(values, (25, 50, 75), axis=1)
            runtime |= {f"{name}_{q}": x for q, x in zip(("q25", "median", "q75"), quartiles, strict=True)}
        elif name.endswith(("e_ngs", "e_ref")):
            runtime[f"{name}_ground_branch_fraction"] = np.mean(values - ground < 1e-3, axis=1)
            runtime[f"{name}_above_ground_min"] = np.min(values - ground, axis=1)
            runtime[f"{name}_above_ground_max"] = np.max(values - ground, axis=1)
        elif name.endswith("converged"):
            runtime[f"{name}_fraction"] = np.mean(values == 1, axis=1)
        elif name.endswith("ngs_iters"):
            capped = (values == MAX_STEPS) & (cost[name.replace("iters", "converged")] == 0)
            runtime[name.replace("iters", "at_iteration_cap")] = capped.sum(axis=1)

    at_largest_g, n_max = cutoffs["energies"][:, -1], cutoffs["nmax_list"]
    pairs = itertools.pairwise(range(len(n_max)))
    return {
        "fig2_dicke": {f"{name}_g0p8": dicke[name][-1] for name in ("e_gs", "n_gs", "mz_gs")}
        | {
            "max_var_violation": np.max(dicke["e_ref"] - dicke["e_ngs"]),
            "n100_max_err_per_spin": np.max(np.abs(dicke["e_ngs"] - dicke["e_ref"])[-1]),
            "n10_g0p6_quimb_ngs_diff": dicke["dmrg_check_ngs_diff"],
            "n10_g0p6_quimb_ref_diff": dicke["dmrg_check_ref_diff"],
        },
        "fig3_phase_diagram": {
            "gc_J0p8_gs": phases["gc_fm_fo"][6],
            "gc_Jm0p8_gs": phases["gc_afm_coarse"][2],
            "afm_sp_Jm0p30": [phases["inset_g_low"][6], phases["inset_g_high"][6]],
        },
        "multi_N_errors": errors,
        "fig5_runtime": runtime,
        "fig6_truncation": {
            f"diff_{n_max[a]}_{n_max[b]}_g1p2": abs(at_largest_g[a] - at_largest_g[b]) for a, b in pairs
        },
    }


FILES = {
    "fig2_dicke.nc": ({"sizes": DICKE, "dmrg": DICKE_DMRG}, fig2),
    "fig3a_phase_diagram.nc": ({"boundaries": BOUNDARIES, "cuts": CUTS}, fig3a),
    "cuts_multi_N.nc": (RINGS, multi_N),
    "fig5_conv_runtime.nc": ({"fig5b": TRACES, "fig5c": TIMINGS}, fig5),
    "fig6_truncation.nc": (TRUNCATION, fig6),
    "summary.json": (None, summary),
}


@plotting.style()
@jax.enable_x64()
def plot() -> None:
    for number, (draw, *sources) in FIGURES.items():
        name = f"repro_2607_fig{number}"
        figure = draw(*(read_data(DATA / source, as_dict=True) for source in sources))
        plotting.savefig(figure, HERE / f"{name}.pdf", webp=ASSETS / f"{name}.webp", close=True)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", compute=compute, plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
