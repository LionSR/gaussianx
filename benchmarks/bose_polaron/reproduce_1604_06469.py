r"""Figures of Shchadilova, Schmidt, Grusdt and Demler, `arXiv:1604.06469v1`: quench of an impurity in a condensate.

At $t = 0$ an impurity starts to attract the bosons. `gaussianx.models.bose_polaron.quench_dynamics` evolves a coherent
state of phonons, and gives the spectra of states with at most one phonon and of two T-matrices. Lengths are in units of
$n^{-1/3}$ and energies in units of $\hbar^2 n^{2/3} / m$. Run from the repository root::

    python benchmarks/bose_polaron/reproduce_1604_06469.py                    # nine runs, about nine minutes
    python benchmarks/bose_polaron/reproduce_1604_06469.py --stage collect    # the data files and the figures

`--stage plot` only draws the figures (`figures_1604.py`). The tables compare with the published curves, which
`digitize_1604_06469.py` has read from the figures of the paper: at the stated scattering lengths, and with $1 / a$
raised by an amount that all panels of a figure share. The paper does not state the broadening of its spectra, and
`ETA` reproduces the heights of the peaks in Fig. 2(d).
"""

from collections.abc import Callable, Mapping, Sequence
import math
from pathlib import Path
from typing import Literal

from figures_1604 import FIGURES
import jax
from jax import Array
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import xarray as xr

from gaussianx import plotting
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli
from gaussianx.models.bose_polaron import quench_dynamics as qd
from gaussianx.observable import spectra

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/shchadilova_2016_bose_polaron_dynamics"

A_BB = 0.05  # scattering length of the bosons in Figs. 1 to 3
ETA = 0.25
INV_A, OMEGA = np.linspace(-4.0, 6.0, 201), np.linspace(-20.0, 20.0, 401)  # axes of the maps
OMEGA_CUT, TIMES = np.linspace(-30.0, 20.0, 2001), np.linspace(0.0, 5.0, 2001)  # abscissae of Figs. 2 and 3
CUTS, QUENCHES = (-2.0, 0.0, 2.5, 4.5), (-2.0, -1.0, 4.0)  # 1/a in the panels of Figs. 2 and 3
SHIFTS = np.linspace(0.0, 0.05, 11).round(3)  # of 1/a


def quench_model(a_BB: float, n_k: int = 240) -> qd.BosePolaronQuenchModel:
    return qd.BosePolaronQuenchModel.build(a_bb=a_BB, cutoff=20.0, n_k=n_k)


def batched(function: Callable[[Array], Array], inv_a: np.ndarray) -> np.ndarray:
    """Values of `function` for all scattering lengths."""
    return np.asarray(jax.lax.map(function, jnp.asarray(inv_a), batch_size=25))


def coherent_spectra(model: qd.BosePolaronQuenchModel, inv_a: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Absorption spectra of the coherent state. The overlap has decayed to 5e-5 at the last time."""

    def spectrum(x):
        quench = qd.coherent_quench(model, x, t_max=40.0, n_steps=8000)
        return spectra.absorption(quench.overlap, quench.times, omega, eta=ETA)

    return batched(spectrum, inv_a)


# --- Runs ---


class SpectralMap(Config):
    """Absorption spectra for all scattering lengths of Figs. 1 and 4.

    The method `single` allows one phonon at most, `bare_tmatrix` is the T-matrix of a free impurity, and
    `sct_first_iteration` that of an impurity dressed by the former, the first iteration of the self-consistent one.
    """

    method: Literal["coherent", "single", "bare_tmatrix", "sct_first_iteration"]
    a_BB: float = 0.0
    n_k: int = 240

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        model = quench_model(self.a_BB, self.n_k)

        def single(x):
            energies, weights = qd.chevy_levels(model, x)
            return (ETA / math.pi / ((OMEGA[:, None] - energies) ** 2 + ETA**2)) @ weights

        if self.method == "coherent":
            A = coherent_spectra(model, INV_A, OMEGA)
        elif self.method == "single":
            A = batched(single, INV_A)
        else:
            dressed = self.method == "sct_first_iteration"
            A = qd.tmatrix_spectra(model, INV_A, OMEGA, eta=ETA, self_consistent=dressed, batch_size=8)
        return {}, {"A": np.asarray(A)}


class ShiftedCurves(Config):
    """Spectra of Fig. 2 and phonon numbers of Fig. 3, with 1/a raised by every number in `SHIFTS`."""

    def compute(self, run: Run) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        model = quench_model(A_BB)
        cuts, quenches = np.add.outer(SHIFTS, CUTS), np.add.outer(SHIFTS, QUENCHES)

        def phonon_numbers(x):
            coherent = qd.coherent_quench(model, x, t_max=TIMES[-1], n_steps=len(TIMES) - 1)
            return jnp.stack([coherent.phonon_number, qd.chevy_quench(model, x, TIMES).phonon_number])

        numbers = batched(phonon_numbers, quenches.ravel()).reshape(*quenches.shape, 2, -1)
        return {}, {
            "cuts": coherent_spectra(model, cuts.ravel(), OMEGA_CUT).reshape(*cuts.shape, -1),
            "coherent": numbers[:, :, 0],
            "single": numbers[:, :, 1],
        }


# --- Files ---


def lines(model: qd.BosePolaronQuenchModel, inv_a: np.ndarray) -> np.ndarray:
    """Energies of the polaron (Eq. 4), of a phonon bound to it (Eq. 7), and of the dimer."""
    x = jnp.asarray(inv_a)
    return np.stack([model.polaron_energy(x), jax.vmap(model.bound_state_energy)(x), jax.vmap(model.dimer_energy)(x)])


def quench_data(runs: Mapping[str, Run]) -> xr.Dataset:
    """Figs. 1 to 3, and Fig. 4(a, c). The dimension `line` counts the energies of `lines`."""
    model, curves = quench_model(A_BB), runs["curves"].load_arrays()
    maps = {name: run.load_arrays()["A"].astype(np.float32) for name, run in runs.items() if name != "curves"}
    return xr.Dataset(
        {
            "times": ("time", TIMES),
            "shifts": ("shift", SHIFTS),
            "a0_inv": float(model.a0_inv()),
            **{name: (("inv_a", "omega_map"), A) for name, A in maps.items()},
            "lines_bec": (("line", "inv_a"), lines(model, INV_A)),
            "lines_ideal": (("line", "inv_a"), lines(quench_model(0.0), INV_A)),
            "cuts": (("shift", "cut", "omega_cut"), curves["cuts"]),
            "coherent": (("shift", "quench", "time"), curves["coherent"]),
            "single": (("shift", "quench", "time"), curves["single"]),
        },
        {"inv_a": INV_A, "omega_map": OMEGA, "omega_cut": OMEGA_CUT},
    )


def tmatrix_data(runs: Mapping[str, Run | Sequence[Run]]) -> xr.Dataset:
    """Fig. 4(b) with the finest momentum grid, and the largest change from every coarser one."""
    *coarse, finest = (run.load_arrays()["A"] for run in runs["grids"])
    A = ("inv_a", "omega")
    return xr.Dataset(
        {
            "sct": (A, finest.astype(np.float32)),
            "sct_change": ("radial_coarse", [np.abs(other - finest).max() for other in coarse]),
            "nsct": (A, runs["bare"].load_arrays()["A"].astype(np.float32)),
        },
        {"inv_a": INV_A, "omega": OMEGA, "radial": [run.config.n_k for run in runs["grids"]]},
    )


def published() -> dict[str, np.ndarray]:
    return read_data(HERE / "published_1604_06469.nc", as_dict=True)


def compare_lines() -> pd.DataFrame:
    """Fig. 1: largest distance between the published lines and the formulas, for energies between -19 and 19."""
    model, rows = quench_model(A_BB), []
    for name in ("polaron0", "polaron1", "dimer0", "bound0", "bound1", "bound2"):
        curve = published()[f"fig1_{name}"]
        x, energy = curve[np.abs(curve[:, 1]) < 19.0].T
        polaron, phonon, dimer = lines(model, x)
        ours = {"p": polaron, "d": dimer, "b": polaron + (int(name[-1]) + 1) * phonon}[name[0]]
        rows.append((f"fig1_{name}", np.isfinite(ours).sum(), np.nanmax(np.abs(ours - energy)).round(4)))
    return pd.DataFrame(rows, columns=["published_line", "points", "max_abs_difference"])


def compare_shifts(run: Run) -> pd.DataFrame:
    """Root-mean-square distances from the published curves of Figs. 2 and 3 for every shift of 1/a.

    Those of the spectra are in units of the published maximum.
    """
    curves, paper, table = run.load_arrays(), published(), {"shift": SHIFTS}

    def distances(x, ours, name):
        curve = paper[name]
        return np.sqrt([np.mean((np.interp(curve[:, 0], x, y) - curve[:, 1]) ** 2) for y in ours])

    for p, panel in enumerate("abcd"):
        name = f"fig2{panel}"
        table[f"{name}_rms_over_max"] = distances(OMEGA_CUT, curves["cuts"][:, p], name) / paper[name][:, 1].max()
    for method in ("coherent", "single"):
        for p, panel in enumerate("abc"):
            table[f"fig3{panel}_{method}_rms"] = distances(TIMES, curves[method][:, p], f"fig3{panel}_{method}")
    return pd.DataFrame(table).round(4)


def stated_and_shifted(run: Run, figure: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Distances of `compare_shifts`, and the rows without a shift and with the one that fits a figure best."""
    table = compare_shifts(run)
    return table, {"stated": 0, "shifted": int(table.filter(like=figure).sum(axis=1).idxmin())}


def peaks(omega: np.ndarray, A: np.ndarray, lowest: float) -> list[tuple[float, float]]:
    """Positions and heights of the maxima above `lowest` times the highest, from parabolas through three points."""
    order = np.argsort(omega)
    omega, A = omega[order], A[order]
    i = find_peaks(A, height=lowest * A.max())[0]
    left, mid, right = A[i - 1], A[i], A[i + 1]
    offset = 0.5 * (left - right) / (left - 2.0 * mid + right)
    return list(zip(omega[i] + offset * (omega[i + 1] - omega[i]), mid - 0.25 * (left - right) * offset))


def compare_cuts(run: Run) -> pd.DataFrame:
    """Peaks of Fig. 2 next to the published ones."""
    (table, chosen), cuts, paper, rows = stated_and_shifted(run, "fig2"), run.load_arrays()["cuts"], published(), []
    for p, (panel, x) in enumerate(zip("abcd", CUTS)):
        for setting, s in chosen.items():
            distance = table[f"fig2{panel}_rms_over_max"][s]
            pairs = zip(peaks(OMEGA_CUT, cuts[s, p], 0.12), peaks(*paper[f"fig2{panel}"].T, 0.12))
            for (omega, A), (paper_omega, paper_A) in pairs:
                peak = round(omega, 3), round(paper_omega, 3), round(A, 4), round(paper_A, 4)
                rows.append((panel, x, setting, SHIFTS[s], *peak, distance))
    names = ["peak_omega", "published_peak_omega", "peak_A", "published_peak_A", "rms_over_published_max"]
    return pd.DataFrame(rows, columns=["panel", "inv_a_ib", "setting", "shift", *names])


def compare_phonon_numbers(run: Run) -> pd.DataFrame:
    """Phonon numbers of Fig. 3 at the last time next to the published ones."""
    (table, chosen), curves, paper, rows = stated_and_shifted(run, "fig3"), run.load_arrays(), published(), []
    for p, (panel, x) in enumerate(zip("abc", QUENCHES)):
        for setting, s in chosen.items():
            row = {"panel": panel, "inv_a_ib": x, "setting": setting, "shift": SHIFTS[s]}
            for method in ("coherent", "single"):
                row[f"{method}_t5"] = curves[method][s, p, -1]
                row[f"published_{method}_t5"] = paper[f"fig3{panel}_{method}"][-1, 1]
                row[f"{method}_rms"] = table[f"fig3{panel}_{method}_rms"][s]
            rows.append(row)
    return pd.DataFrame(rows).round(4)


def compare_methods(runs: Mapping[str, Run]) -> pd.DataFrame:
    """Fig. 4: attractive branch, weight between it and zero frequency, and height of the repulsive peak."""
    maps, rows = {name: run.load_arrays()["A"] for name, run in runs.items()}, []

    def branch(A):
        """Position of the highest peak at negative frequencies."""
        below = [(height, omega) for omega, height in peaks(OMEGA, A, 0.05) if omega < 0.0]
        return max(below)[1] if below else math.nan

    def weight_above(A):
        gap = (OMEGA > branch(A) + 1.5) & (OMEGA < 0.0)
        return np.trapezoid(np.where(gap, A, 0.0), OMEGA)

    def leaves_frame(A):
        positions = np.array([branch(spectrum) for spectrum in A])
        return INV_A[np.argmax((INV_A > 0.0) & ~(positions > -19.5))]

    for x in (-2.0, 0.0, 2.0):
        at_x = {name: A[np.argmin(np.abs(INV_A - x))] for name, A in maps.items()}
        for quantity, value in (("attractive_peak", branch), ("weight_between_branch_plus_1.5_and_zero", weight_above)):
            rows.append({"quantity": quantity, "inv_a_ib": x} | {name: value(A) for name, A in at_x.items()})
    rows.append({"quantity": "branch_leaves_frame"} | {n: leaves_frame(A) for n, A in maps.items() if n != "coherent"})
    heights = {name: A[np.argmin(np.abs(INV_A - 5.0)), OMEGA > 0.0].max() for name, A in maps.items()}
    return pd.DataFrame([*rows, {"quantity": "repulsive_peak_height", "inv_a_ib": 5.0} | heights]).round(4)


def compare_grids(runs: Sequence[Run]) -> pd.DataFrame:
    """Largest change of Fig. 4(b) from every momentum grid to the finest one."""
    *coarse, finest = (run.load_arrays()["A"] for run in runs)
    change = [float(f"{np.abs(A - finest).max():.2e}") for A in coarse]
    return pd.DataFrame({"radial_nodes": [run.config.n_k for run in runs[:-1]], "max_abs_change_to_finest": change})


def files() -> dict[str, tuple]:
    """Runs of every data file, and the function that makes the file of them."""
    single, coherent = SpectralMap(method="single"), SpectralMap(method="coherent")
    bare = SpectralMap(method="bare_tmatrix", n_k=3840)
    grids = [SpectralMap(method="sct_first_iteration", n_k=n) for n in (480, 960, 1920, 3840)]
    condensate = SpectralMap(method="coherent", a_BB=A_BB)
    maps = {"map_bec": condensate, "map_ideal": coherent, "map_ideal_single": single}
    methods = {"single": single, "bare_tmatrix": bare, "sct_first_iteration": grids[-1], "coherent": coherent}
    return {
        "data_1604_06469.nc": (maps | {"curves": ShiftedCurves()}, quench_data),
        "data_1604_06469_tmatrix.nc": ({"grids": grids, "bare": bare}, tmatrix_data),
        "fig1_1604_lines.csv": (None, compare_lines),
        "shift_1604_scan.csv": (ShiftedCurves(), compare_shifts),
        "fig2_1604_cuts_summary.csv": (ShiftedCurves(), compare_cuts),
        "fig3_1604_phonon_number.csv": (ShiftedCurves(), compare_phonon_numbers),
        "fig4_1604_tmatrix.csv": (methods, compare_methods),
        "fig4_1604_tmatrix_convergence.csv": (grids, compare_grids),
    }


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        figure = draw(*(read_data(HERE / source) for source in sources))
        for ax in figure.axes:
            plotting.box_spines(ax)
        pdf, webp = HERE / f"repro_1604_{name}.pdf", ASSETS / f"repro_1604_{name}.webp"
        plotting.savefig(figure, pdf, webp=webp, close=True)


def main(options: SweepOptions) -> None:
    make_files(files(), HERE, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
