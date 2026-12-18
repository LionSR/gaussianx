r"""Reproduce Figs. 1–7 of Hackl, Bianchi, Modak & Rigol, Phys. Rev. A 97, 032321 (2018), arXiv:1710.04279.

Lines are Gaussian entropies from `observable.entanglement`. Symbols are
pair-sector evolutions from `models.bosonic_instability` at the published
truncations. Every trajectory is cached by `gaussianx.experiment`.

    python benchmarks/bosonic_entanglement/reproduce_1710_04279.py
    python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --plot-only
    python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --skip-plots --check-dt
"""

from __future__ import annotations

import copy
import csv
import json
import math
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np

import gaussianx as ng
from gaussianx.experiment import Choice, Config, Resources, Run, cache_or_run, run_cli
from gaussianx.models import bosonic_instability as bi
from gaussianx.observable import entanglement as ent

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
ASSETS_DIR = HERE.parents[1] / "docs/assets/benchmarks/hackl_2018_entanglement_production"
SEED = 1710
SCAN_SEEDS = (1, 2, 3, 4, 5, 6, 7)


class InitialStateChoice(Choice):
    """Tagged union base for pair-sector initial states."""


class FockPair(InitialStateChoice):
    r"""Two-mode twin-Fock initial state $|n, n\rangle$."""

    n_fock: int


class RandomPair(InitialStateChoice):
    r"""Normalized random pair-sector state $|\mathrm{ran}\rangle \propto \sum_{n=0}^{n_{\max}} c_n |n, n\rangle$."""

    n_max: int = 100
    seed: int = 1710


type AnyInitialState = FockPair | RandomPair


class TrajectorySpec(Config):
    """Content-addressed specification for one exact pair-sector trajectory."""

    delta: float
    U: float
    truncation: int
    state: AnyInitialState
    t_min: float
    t_max: float
    n_points: int
    log_grid: bool = False
    max_dt: float = 0.02
    pade_order: int = 4
    resources: Resources = Resources()

    @property
    def slug(self) -> str:
        st_tag = (
            f"n{self.state.n_fock}"
            if isinstance(self.state, FockPair)
            else f"ran{self.state.n_max}-s{self.state.seed}"
        )
        grid = "log" if self.log_grid else "lin"
        return f"d{self.delta:g}-U{self.U:.1e}-T{self.truncation}-{st_tag}-{grid}-{self.t_max:g}"


class ReproConfig(Config):
    """Figures to run and how to treat the trajectory cache."""

    figures: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
    plot_only: bool = False
    skip_plots: bool = False
    check_dt: bool = False
    force: bool = False
    runs_dir: str = str(HERE / "runs")
    resources: Resources = Resources()


def initial_vector(state: AnyInitialState, truncation: int) -> np.ndarray:
    if isinstance(state, RandomPair):
        return bi.random_pair_state(n_max=state.n_max, truncation=truncation, seed=state.seed)
    psi0 = np.zeros(truncation + 1, dtype=np.complex128)
    psi0[state.n_fock] = 1.0
    return psi0


def time_grid(t_min: float, t_max: float, n_points: int, log_grid: bool) -> np.ndarray:
    return (np.geomspace if log_grid else np.linspace)(t_min, t_max, n_points)


def trajectory(spec: TrajectorySpec, cfg: ReproConfig) -> Run:
    """Load one pair-sector trajectory, computing it first unless `plot_only` is set."""
    if cfg.plot_only:
        run = Run.of(spec, root=cfg.runs_dir)
        if not run.complete:
            raise FileNotFoundError(f"No cached run for {spec.slug}; rerun without --plot-only.")
        return run

    def compute(_run: Run):
        start = time.perf_counter()
        with jax.enable_x64():
            res = bi.evolve_pair_sector_trajectory(
                spec.delta,
                spec.U,
                spec.truncation,
                initial_vector(spec.state, spec.truncation),
                time_grid(spec.t_min, spec.t_max, spec.n_points, spec.log_grid),
                max_dt=spec.max_dt,
                pade_order=spec.pade_order,
            )
        arrays = {
            name: np.asarray(getattr(res, name))
            for name in ("times", "entropies", "renyi2", "mean_n", "boundary_weight")
        }
        metrics = {
            "wall_s": time.perf_counter() - start,
            "max_norm_defect": res.max_norm_defect,
            "s_final": float(arrays["entropies"][-1]),
            "s_max": float(arrays["entropies"].max()),
            "max_boundary_weight": float(arrays["boundary_weight"].max()),
        }
        return metrics, arrays

    return cache_or_run(spec, compute, root=cfg.runs_dir, force=cfg.force)


def gaussian_entropy(delta: float, state: AnyInitialState, times: np.ndarray) -> np.ndarray:
    r"""Entropy of the Gaussian state $\varrho_{|\psi\rangle}$ with the covariance of `state` under $\hat{H}(\Delta, 0)$."""
    with jax.enable_x64():
        n_max = state.n_max if isinstance(state, RandomPair) else state.n_fock + 1
        Gamma0 = bi.pair_sector_gaussian_covariance(initial_vector(state, n_max))
        K = bi.two_site_bose_hubbard_quadratic(delta)[1]
        return np.asarray(ent.boson_gaussian_entanglement_trajectory(Gamma0, K, times, [0]).von_neumann)


# ---------------------------------------------------------------------------
# Figure declarations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Panel:
    """One panel: Gaussian lines `(label, delta, state)` and numerical series `(label, spec)`."""

    tag: str
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    lines: tuple[tuple[str, float, AnyInitialState], ...]
    series: tuple[tuple[str, TrajectorySpec], ...]
    xticks: tuple[int, ...] = ()  # Set for a logarithmic time axis.
    fill: bool = False
    dotted: bool = False
    legend: tuple[tuple[str, object], ...] = (("loc", "upper left"),)
    inset: tuple[TrajectorySpec, ...] = ()
    inset_ylim: tuple[float, float] = (0.0, 1.0)


VACUUM, RANDOM = FockPair(n_fock=0), RandomPair(n_max=100, seed=SEED)
FOCKS = (50, 10, 1)
# Larger occupations carry a wider energy distribution and need a smaller step.
FOCK_DT = {1.5: {1: 0.03, 10: 0.015, 50: 0.008}, 1.0: {1: 0.12, 10: 0.05, 50: 0.025}}
TWO_COLUMNS = (("loc", "upper left"), ("ncol", 2), ("columnspacing", 1.0))
LOWER_RIGHT = (("loc", "lower right"),)
# The random state has an energy spread near 100, and a step of 0.025 shifts its entropy by 0.08 nats.
RANDOM_DT = (0.006, 0.0125)
UNSTABLE, METASTABLE = r"(a) $\;\;\Delta = 1.5$", r"(b) $\;\;\Delta = 1.0$"


def ket(state: AnyInitialState) -> str:
    return r"|\mathrm{ran}\rangle" if isinstance(state, RandomPair) else rf"|{state.n_fock},{state.n_fock}\rangle"


def rho(state: AnyInitialState) -> str:
    return rf"\varrho_{{{ket(state)}}}"


def power(U: float) -> str:
    return rf"U=10^{{{round(math.log10(U))}}}"


def spec(delta, U, T, state, t_min, t_max, n_points, max_dt, pade_order, log_grid=False):
    return TrajectorySpec(
        delta=delta,
        U=U,
        truncation=T,
        state=state,
        t_min=t_min,
        t_max=t_max,
        n_points=n_points,
        log_grid=log_grid,
        max_dt=max_dt,
        pade_order=pade_order,
    )


def figure1() -> tuple[Panel, Panel]:
    def panel(tag, state, line_label, fill):
        return Panel(
            tag,
            (0.0, 8.0),
            (-0.4, 16.0),
            tuple((rf"${line_label},\,\Delta={d}$", d, state) for d in (1.5, 1.0, 0.5)),
            # The published symbols for Delta = 1.5 stop at t = 4.2.
            tuple(
                (
                    rf"${ket(state)},\,\Delta={d}$",
                    spec(d, 0.0, 50_000, state, 0.0, *((4.2, 36, 0.04) if d == 1.5 else (8.0, 65, 0.06)), 4),
                )
                for d in (1.5, 1.0, 0.5)
            ),
            fill=fill,
            legend=TWO_COLUMNS,
        )

    one = FockPair(n_fock=1)
    return panel("(a)", VACUUM, ket(VACUUM), False), panel("(b)", one, rho(one), True)


def fock_panels(U_a: float, U_b: float, T_b: int, t_a: float, t_b: float, n_a: int, n_b: int, ylims):
    """Figs. 2 and 6: twin-Fock states against their Gaussian parts."""
    panels = []
    for tag, delta, U, T, (t_min, t_max, n_points), xticks, ylim in (
        (UNSTABLE, 1.5, U_a, 50_000, (0.0, t_a, n_a), (), ylims[0]),
        (METASTABLE, 1.0, U_b, T_b, (1.0, t_b, n_b), tuple(x for x in (1, 2, 5, 10, 20, 50) if x <= t_b), ylims[1]),
    ):
        suffix = rf",\,{power(U)}" if U else ""
        states = [FockPair(n_fock=n) for n in FOCKS]
        panels.append(
            Panel(
                tag,
                (t_min, t_max),
                ylim,
                tuple((rf"${rho(s)}{r',\,U=0' if U else ''}$", delta, s) for s in states),
                tuple(
                    (
                        rf"${ket(s)}{suffix}$",
                        spec(delta, U, T, s, t_min, t_max, n_points, FOCK_DT[delta][s.n_fock], 5),
                    )
                    for s in states
                ),
                xticks=xticks,
                fill=not U,
                legend=TWO_COLUMNS,
            )
        )
    return tuple(panels)


def truncation_panels(state, U_a, U_b, Ts_a, Ts_b, t_a, t_b, n_a, n_b, dts, pade_order, ylims, fill=False):
    """Figs. 3, 4 and 7: one state at three truncations against the quadratic Gaussian curve."""
    panels = []
    for tag, delta, U, Ts, (t_min, t_max, n_points), max_dt, ylim in (
        (UNSTABLE, 1.5, U_a, Ts_a, (0.0, t_a, n_a), dts[0], ylims[0]),
        (METASTABLE, 1.0, U_b, Ts_b, (1.0, t_b, n_b), dts[1], ylims[1]),
    ):
        name = rho(state) if isinstance(state, RandomPair) else ket(state)
        suffix = rf",\,{power(U)}" if U else ""
        panels.append(
            Panel(
                tag,
                (t_min, t_max),
                ylim,
                ((rf"${name}{r',\,U=0' if U else ''}$", delta, state),),
                tuple(
                    (
                        rf"${ket(state)}{suffix},\,T={T}$",
                        spec(delta, U, T, state, t_min, t_max, n_points, max_dt, pade_order),
                    )
                    for T in Ts
                ),
                xticks=tuple(x for x in (1, 2, 5, 10, 20, 50) if x <= t_max) if delta == 1.0 else (),
                fill=fill,
            )
        )
    return tuple(panels)


def figure5() -> tuple[Panel, Panel]:
    def inset(delta, U_grid):
        specs = []
        for U in map(float, U_grid):
            if delta == 1.5:
                # Truncations with no weight at the boundary. The peak time grows as ln(1 / U).
                T = 25_000 if U < 5e-4 else 10_000 if U < 5e-3 else 3_000
                t_end = min(5.5, max(2.2, 0.55 * math.log(1.0 / U) + 0.8))
                specs.append(spec(delta, U, T, VACUUM, 0.0, round(t_end, 3), 100, 0.04, 4))
            else:
                T = 20_000 if U < 5e-6 else 8_000 if U < 5e-5 else 3_000
                t_end = min(55.0, max(7.0, 1.55 * U**-0.25))
                specs.append(spec(delta, U, T, VACUUM, 0.5, round(t_end, 3), 100, 0.15, 5))
        return tuple(specs)

    def main(delta, runs, **grid):
        return tuple(
            (rf"${ket(VACUUM)},\,{power(U)}$", spec(delta, U, 50_000, VACUUM, grid["t_min"], t_end, n, grid["dt"], grid["p"], grid["log"]))
            for U, t_end, n in runs
        )

    line = rf"${ket(VACUUM)},\,U=0$"
    return (
        Panel(
            UNSTABLE,
            (0.0, 6.0),
            (-0.5, 13.8),
            ((line, 1.5, VACUUM),),
            main(1.5, ((1e-4, 5.6, 120), (1e-3, 5.0, 110), (1e-2, 4.0, 90)), t_min=0.0, dt=0.04, p=4, log=False),
            dotted=True,
            legend=LOWER_RIGHT,
            inset=inset(1.5, np.geomspace(1e-4, 1e-1, 25)),
            inset_ylim=(2.0, 10.0),
        ),
        Panel(
            METASTABLE,
            (1.0, 250.0),
            (1.1, 11.6),
            ((line, 1.0, VACUUM),),
            main(1.0, ((1e-6, 140.0, 140), (1e-5, 55.0, 100), (1e-4, 42.0, 90)), t_min=1.0, dt=0.18, p=5, log=True),
            xticks=(1, 2, 5, 10, 20, 50, 100, 200),
            dotted=True,
            legend=LOWER_RIGHT,
            inset=inset(1.0, np.geomspace(1e-6, 1e-3, 25)),
            inset_ylim=(3.8, 8.2),
        ),
    )


FIGURES = {
    1: figure1,
    2: lambda: fock_panels(0.0, 0.0, 100_000, 2.5, 20.0, 42, 20, ((-0.4, 13.0), (1.0, 13.0))),
    3: lambda: truncation_panels(
        RANDOM, 0.0, 0.0, (25_000, 10_000, 5_000), (25_000, 10_000, 5_000), 2.5, 20.0, 42, 20,
        RANDOM_DT, 5, ((3.5, 11.2), (5.4, 11.8)), fill=True,
    ),
    4: lambda: truncation_panels(
        VACUUM, 1e-4, 1e-6, (20_000, 10_000, 1_000), (10_000, 3_000, 500), 5.0, 50.0, 51, 26,
        (0.04, 0.12), 4, ((-0.5, 11.2), (1.1, 8.9)),
    ),
    5: figure5,
    6: lambda: fock_panels(1e-4, 1e-6, 50_000, 5.0, 50.0, 51, 26, ((-0.5, 18.2), (1.3, 14.8))),
    7: lambda: truncation_panels(
        RANDOM, 1e-4, 1e-6, (20_000, 10_000, 3_000), (30_000, 20_000, 5_000), 5.0, 50.0, 51, 26,
        RANDOM_DT, 5, ((3.5, 18.2), (5.0, 15.0)),
    ),
}


# ---------------------------------------------------------------------------
# Numbers quoted on the benchmark page
# ---------------------------------------------------------------------------


def entropy_gap(a: Run, b: Run) -> float:
    return float(np.max(np.abs(a.load_arrays()["entropies"] - b.load_arrays()["entropies"])))


def inset_peaks(panel: Panel, cfg: ReproConfig) -> np.ndarray:
    """Rows `(t_max, S_max)` of the first entropy maximum for each inset trajectory."""
    return np.array(
        [
            bi.find_first_entropy_maximum(*(trajectory(s, cfg).load_arrays()[k] for k in ("times", "entropies")))
            for s in panel.inset
        ]
    )


def figure_numbers(number: int, panels, runs, cfg: ReproConfig) -> dict:
    """Per-figure checks. `runs[i][j]` is series `j` of panel `i`."""
    data = [[run.load_arrays() for run in row] for row in runs]

    def by_delta(i):
        return {str(s.delta): d for (_, s), d in zip(panels[i].series, data[i], strict=True)}

    def by_label(i, key=None):
        """Key panel `i` by a spec field such as `truncation`, or by the Fock occupation."""
        return {
            str(getattr(s, key) if key else s.state.n_fock): d
            for (_, s), d in zip(panels[i].series, data[i], strict=True)
        }

    if number == 1:
        excess = [
            {d: v["entropies"] - gaussian_entropy(float(d), panels[i].lines[0][2], v["times"]) for d, v in by_delta(i).items()}
            for i in (0, 1)
        ]
        return {
            "max_err_00_vs_analytic": {d: float(np.max(np.abs(e))) for d, e in excess[0].items()},
            "max_bound_excess_11": {d: float(np.max(e)) for d, e in excess[1].items()},
        }
    if number == 2:

        def late(v, t0, x):
            keep = v["times"] >= t0
            return float(np.polyfit(x(v["times"][keep]), v["entropies"][keep], 1)[0])

        return {
            "linear_slopes_a": {n: late(v, 1.5, np.asarray) for n, v in by_label(0).items()},
            "log_slopes_b": {n: late(v, 10.0, np.log) for n, v in by_label(1).items()},
        }
    if number == 3:
        Gamma0 = np.asarray(bi.pair_sector_gaussian_covariance(initial_vector(RANDOM, RANDOM.n_max)))
        return {
            "ran_n_bar": float(0.5 * (Gamma0[0, 0] - 1.0)),
            "ran_mu": float(0.5 * Gamma0[0, 1]),
            "s_sat_a": {T: float(v["entropies"].max()) for T, v in by_label(0, "truncation").items()},
            "s_sat_b": {T: float(v["entropies"].max()) for T, v in by_label(1, "truncation").items()},
        }
    if number in (4, 7):
        out = {
            "max_diff_two_largest_T_a": entropy_gap(*runs[0][:2]),
            "max_diff_two_largest_T_b": entropy_gap(*runs[1][:2]),
            "peak_a": float(data[0][0]["entropies"].max()),
            "peak_b": float(data[1][0]["entropies"].max()),
        }
        if number == 7:
            # The published coefficients are unknown: repeat the panel (a) comparison for other draws.
            large, small = (s for _, s in panels[0].series[:2])
            out["max_diff_two_largest_T_a_by_seed"] = {
                str(seed): entropy_gap(
                    *(trajectory(copy.replace(s, state=RandomPair(n_max=100, seed=seed)), cfg) for s in (large, small))
                )
                for seed in SCAN_SEEDS
            }
        return out
    if number == 5:
        out, rows = {}, []
        for tag, panel in zip("ab", panels, strict=True):
            peaks = inset_peaks(panel, cfg)
            U = np.array([s.U for s in panel.inset])
            rows += [(panel.inset[0].delta, f"{u:.6e}", f"{t:.6f}", f"{s:.6f}") for u, (t, s) in zip(U, peaks, strict=True)]
            out[f"smax_{tag}_endpoints"] = [float(peaks[0, 1]), float(peaks[-1, 1])]
            out[f"log_slope_dSmax_dlnU_{tag}"] = float(np.polyfit(np.log(U), peaks[:, 1], 1)[0])
        with (DATA_DIR / "fig5_smax_vs_U.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows([("delta", "U", "t_max", "S_A_max"), *rows])
        return out
    return {f"max_{tag}": {n: float(v["entropies"].max()) for n, v in by_label(i).items()} for i, tag in enumerate("ab")}


def lyapunov_table() -> list[dict]:
    """Exponents, growth coefficients and a short-time comparison with the two-mode Fock space."""
    rows = []
    with jax.enable_x64():
        times = np.array([0.0, 0.2, 0.4])
        for delta in (1.5, 1.0, 0.5):
            rate = ent.subsystem_lyapunov_rate(bi.two_site_bose_hubbard_quadratic(delta)[1], [0])
            fock_entropy = np.asarray(bi.two_site_full_fock_quench(delta, 0.0, 24, times)[0])
            rows.append(
                {
                    "delta": delta,
                    "classification": rate.spectrum.classification,
                    "ks_rate": rate.ks_rate,
                    "lambda_A": rate.lambda_A,
                    "log_coeff_A": rate.log_coeff_A,
                    "metastable_dim": rate.spectrum.metastable_dim,
                    "fock_max_diff": float(np.max(np.abs(gaussian_entropy(delta, VACUUM, times) - fock_entropy))),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot(number: int, panels, runs, cfg: ReproConfig) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter
    from PIL import Image

    colors = (ng.plotting.BLUE, ng.plotting.RUST, ng.plotting.GOLD)
    with ng.plotting.style():
        fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.8), constrained_layout=False)
        fig.subplots_adjust(hspace=0.0, left=0.12, right=0.97, top=0.88, bottom=0.11)
        for ax, panel, row in zip(axes, panels, runs, strict=True):
            ax.set(xlim=panel.xlim, ylim=panel.ylim, xlabel=r"$t$", ylabel=r"$S_A(t)$")
            ax.tick_params(direction="in", which="both", top=True)
            for spine in ax.spines.values():
                spine.set(visible=True, linewidth=0.75, color=ng.plotting.INK)
            if panel.xticks:
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(FixedLocator(panel.xticks))
                ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")
                ax.xaxis.set_minor_formatter(NullFormatter())
            dense = time_grid(*panel.xlim, 400, bool(panel.xticks))
            handles = []
            for k, (label, delta, state) in enumerate(panel.lines):
                color = colors[k] if len(panel.lines) > 1 else ng.plotting.GRAY
                curve = gaussian_entropy(delta, state, dense)
                handles += ax.plot(dense, curve, color=color, lw=1.35, label=label)
                if panel.fill:
                    ax.fill_between(dense, panel.ylim[0], curve, color=color, alpha=0.06, lw=0)
            for k, ((label, _), run) in enumerate(zip(panel.series, row, strict=True)):
                arrays = run.load_arrays()
                # A larger middle marker stays visible under an overlapping first series.
                style = (
                    {"ls": (0, (1.5, 1.2)), "lw": 1.7}
                    if panel.dotted
                    else {"ls": "none", "marker": "Dos"[k], "ms": 4.6 if k == 1 else 3.1, "markeredgecolor": "none"}
                )
                handles += ax.plot(arrays["times"], arrays["entropies"], color=colors[k], zorder=5 - k, label=label, **style)
            ax.legend(handles=handles, fontsize=7.5, handletextpad=0.5, **dict(panel.legend))
            ax.text(0.57, 0.85, panel.tag, transform=ax.transAxes, fontsize=9.5)
            if panel.inset:
                peaks = inset_peaks(panel, cfg)[:, 1]
                U = [s.U for s in panel.inset]
                ins = ax.inset_axes([0.09, 0.56, 0.32, 0.37])
                ins.plot(U, peaks, color=ng.plotting.GRAY, ls=(0, (1.5, 1.2)), lw=1.8)
                ins.set(xscale="log", xlim=(U[0], U[-1]), ylim=panel.inset_ylim)
                ins.xaxis.set_minor_formatter(NullFormatter())
                ins.set_xlabel(r"$U$", fontsize=7.2, labelpad=1)
                ins.set_ylabel(r"$S_A^{\mathrm{max}}$", fontsize=7.2, labelpad=2)
                ins.tick_params(labelsize=6.6, direction="in")
                for spine in ins.spines.values():
                    spine.set(visible=True, linewidth=0.55, color=ng.plotting.INK)
        axes[0].xaxis.set_label_position("top")
        axes[0].tick_params(axis="x", labeltop=True, labelbottom=False)

        pdf = HERE / f"repro_1710_fig{number}.pdf"
        ng.plotting.savepdf(fig, pdf)
        plt.close(fig)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile", pdf, f"{tmp}/page"], check=True)
        with Image.open(f"{tmp}/page.png") as image:
            image.save(ASSETS_DIR / f"{pdf.stem}.webp", "WEBP", quality=92)


def main(cfg: ReproConfig) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"backend": jax.default_backend(), "precision": "float64", "seed": SEED, "lyapunov_audit": lyapunov_table(), "figures": {}}
    halving = []
    for number in cfg.figures:
        panels = FIGURES[number]()
        specs = [s for panel in panels for s in (*(s for _, s in panel.series), *panel.inset)]
        runs = [[trajectory(s, cfg) for _, s in panel.series] for panel in panels]
        every = [trajectory(s, cfg) for s in specs]
        summary["figures"][str(number)] = {
            "compute_s": sum(run.metrics["wall_s"] for run in every),
            "max_norm_defect": max(run.metrics["max_norm_defect"] for run in every),
            "max_boundary_weight_largest_T": max(run.metrics["max_boundary_weight"] for run in (*[r[0] for r in runs], *(trajectory(s, cfg) for panel in panels for s in panel.inset))),
            **figure_numbers(number, panels, runs, cfg),
        }
        if cfg.check_dt:
            halving += [
                (number, s.slug, s.max_dt, f"{entropy_gap(run, trajectory(copy.replace(s, max_dt=s.max_dt / 2), cfg)):.3e}")
                for s, run in zip(specs, every, strict=True)
            ]
        if not cfg.skip_plots:
            plot(number, panels, runs, cfg)
        print(f"[fig {number}] {json.dumps(summary['figures'][str(number)])}", flush=True)

    if cfg.check_dt:
        with (DATA_DIR / "dt_convergence.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows([("figure", "trajectory", "max_dt", "max_abs_dS_at_half_dt"), *halving])
    if set(cfg.figures) == set(FIGURES):
        (DATA_DIR / "summary_1710_04279.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_cli(ReproConfig, main, prog="reproduce_1710_04279.py")
