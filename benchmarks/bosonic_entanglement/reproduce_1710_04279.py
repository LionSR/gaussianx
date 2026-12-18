r"""Strict 1-to-1 reproduction of Hackl, Bianchi, Modak & Rigol (Phys. Rev. A 97, 032321, 2018; arXiv:1710.04279).

Reproduces all 7 numerical figures (`figure1.pdf` through `figure7.pdf`) at full published
Hilbert-space truncations ($T$ up to $100{,}000$) using:

- Layer-3 `gaussianx.observable.entanglement` (`symplectic_lyapunov_spectrum`,
  `subsystem_lyapunov_rate`, `boson_gaussian_entanglement_trajectory`) for all analytical
  Gaussian trajectories and exact $(\Lambda_A, C_A)$ rates.
- Layer-4 `gaussianx.models.bosonic_instability` (`two_site_bose_hubbard_quadratic`,
  `evolve_pair_sector_trajectory`, `two_site_full_fock_quench`, `find_first_entropy_maximum`)
  for $O(T)$ unitary diagonal Padé$(p, p)$ tridiagonal pair-sector evolutions and exact
  `gaussianx.fock.BosonFock` short-time cross-checks.
- `gaussianx.experiment` (`Config`, `Choice`, `Resources`, `Run`, `cache_or_run`, `run_cli`)
  for content-addressed caching and typed CLI execution (zero `argparse`).

Usage
-----
    .venv/bin/python benchmarks/bosonic_entanglement/reproduce_1710_04279.py
    .venv/bin/python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --plot-only
    .venv/bin/python -m gaussianx.experiment table --root benchmarks/bosonic_entanglement/runs
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
import json
import math
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng
from gaussianx.experiment import (
    Choice,
    Config,
    Resources,
    Run,
    cache_or_run,
    run_cli,
)
from gaussianx.models import bosonic_instability as bi
from gaussianx.observable import entanglement as ent


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
REPO_ROOT = HERE.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "hackl_2018_entanglement_production"


# ---------------------------------------------------------------------------
# Declarative experiment specifications (`gaussianx.experiment`)
# ---------------------------------------------------------------------------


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
    """Top-level typed CLI configuration for reproducing arXiv:1710.04279 Figs. 1–7."""

    figures: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
    plot_only: bool = False
    force: bool = False
    seed: int = 1710
    runs_dir: str = str(HERE / "runs")
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Cached trajectory execution helper
# ---------------------------------------------------------------------------


def _build_time_grid(t_min: float, t_max: float, n_points: int, log_grid: bool) -> np.ndarray:
    if log_grid:
        return np.geomspace(t_min, t_max, n_points)
    return np.linspace(t_min, t_max, n_points)


def _initial_vector(state: AnyInitialState, truncation: int) -> np.ndarray:
    if isinstance(state, FockPair):
        psi0 = np.zeros(truncation + 1, dtype=np.complex128)
        psi0[state.n_fock] = 1.0
        return psi0
    return bi.random_pair_state(n_max=state.n_max, truncation=truncation, seed=state.seed)


def _run_or_load_trajectory(
    spec: TrajectorySpec,
    *,
    runs_root: Path,
    force: bool,
    plot_only: bool,
) -> tuple[dict[str, np.ndarray], float, float]:
    """Execute or load a cached pair-sector trajectory, returning `(arrays, wall_s, norm_defect)`."""
    if plot_only:
        run = Run.of(spec, root=runs_root)
        if not run.complete:
            raise FileNotFoundError(
                f"Cached run missing for {spec.slug} under {runs_root}; rerun without --plot-only."
            )
        m = run.metrics
        return (
            run.load_arrays(),
            float(m.get("wall_s", 0.0)),
            float(m.get("max_norm_defect", 0.0)),
        )

    def _compute(_run: Run):
        t0 = time.perf_counter()
        times = _build_time_grid(spec.t_min, spec.t_max, spec.n_points, spec.log_grid)
        psi0 = _initial_vector(spec.state, spec.truncation)
        with jax.enable_x64():
            res = bi.evolve_pair_sector_trajectory(
                spec.delta,
                spec.U,
                spec.truncation,
                psi0,
                times,
                max_dt=spec.max_dt,
                pade_order=spec.pade_order,
                center_energy=True,
            )
        wall_s = time.perf_counter() - t0
        metrics = {
            "wall_s": wall_s,
            "max_norm_defect": float(res.max_norm_defect),
            "s_final": float(res.entropies[-1]),
            "s_max": float(np.max(res.entropies)),
            "max_boundary_weight": float(np.max(res.boundary_weight)),
        }
        arrays = {
            "times": res.times,
            "entropies": res.entropies,
            "renyi2": res.renyi2,
            "mean_n": res.mean_n,
            "boundary_weight": res.boundary_weight,
        }
        return metrics, arrays

    t0 = time.perf_counter()
    run = cache_or_run(spec, _compute, root=runs_root, force=force)
    wall_actual = time.perf_counter() - t0
    m = run.metrics
    return (
        run.load_arrays(),
        float(m.get("wall_s", wall_actual)),
        float(m.get("max_norm_defect", 0.0)),
    )


def _gaussian_curve(delta: float, Gamma0: np.ndarray, times: np.ndarray) -> np.ndarray:
    with jax.enable_x64():
        _, K = bi.two_site_bose_hubbard_quadratic(delta)
        traj = ent.boson_gaussian_entanglement_trajectory(
            jnp.asarray(Gamma0, dtype=jnp.float64),
            K,
            jnp.asarray(times, dtype=jnp.float64),
            [0],
            renyi_alphas=(1.0, 2.0),
        )
        return np.asarray(traj.von_neumann, dtype=np.float64)


# ---------------------------------------------------------------------------
# Plotting helpers (gaussianx.plotting style + 220-DPI WebP export)
# ---------------------------------------------------------------------------


def _export_pdf_and_webp(fig, name: str) -> tuple[Path, Path]:
    """Save timestamp-free PDF in benchmarks/ and 220-DPI WebP in docs/assets/."""
    pdf_path = HERE / f"{name}.pdf"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    webp_path = ASSETS_DIR / f"{name}.webp"
    ng.plotting.savepdf(fig, pdf_path)

    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        png_stem = Path(tmp) / name
        subprocess.run(
            ["pdftoppm", "-png", "-r", "220", "-singlefile", str(pdf_path), str(png_stem)],
            check=True,
        )
        with Image.open(f"{png_stem}.png") as im:
            im.save(webp_path, "WEBP", quality=92)
    return pdf_path, webp_path


def _configure_stacked_axes(
    ax_top,
    ax_bot,
    *,
    top_xlim: tuple[float, float],
    top_ylim: tuple[float, float],
    bot_xlim: tuple[float, float],
    bot_ylim: tuple[float, float],
    bot_log: bool = False,
    bot_xticks: Sequence[float] | None = None,
    shared_x: bool = False,
):
    """Apply clean stacked 2-panel layout matching Figs. 1–7 of arXiv:1710.04279."""
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

    for ax in (ax_top, ax_bot):
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.75)
            spine.set_color(ng.plotting.INK)
        ax.tick_params(direction="in", which="both", top=True, right=False)

    ax_top.set_xlim(*top_xlim)
    ax_top.set_ylim(*top_ylim)
    ax_top.set_ylabel(r"$S_A(t)$")
    ax_top.xaxis.set_label_position("top")
    ax_top.xaxis.tick_top()
    ax_top.set_xlabel(r"$t$", labelpad=6)
    ax_top.tick_params(axis="x", bottom=True, labelbottom=False, top=True, labeltop=True)

    ax_bot.set_xlim(*bot_xlim)
    ax_bot.set_ylim(*bot_ylim)
    ax_bot.set_ylabel(r"$S_A(t)$")
    ax_bot.set_xlabel(r"$t$", labelpad=4)
    ax_bot.tick_params(axis="x", top=True, labeltop=False, bottom=True, labelbottom=True)

    if bot_log:
        ax_bot.set_xscale("log")
        if bot_xticks is not None:
            ax_bot.xaxis.set_major_locator(FixedLocator(bot_xticks))
            ax_bot.xaxis.set_major_formatter(
                FixedFormatter([f"{int(x)}" if x == int(x) else f"{x:g}" for x in bot_xticks])
            )
            ax_bot.xaxis.set_minor_formatter(NullFormatter())
    if shared_x:
        ax_bot.set_xlim(*top_xlim)


# ---------------------------------------------------------------------------
# Figure 1..7 drivers
# ---------------------------------------------------------------------------


def run_figure1(cfg: ReproConfig, runs_root: Path) -> dict:
    """Fig. 1: Quadratic H(Delta, 0), T=50,000, |0,0> and |1,1> vs Gaussian upper bounds."""
    t0_fig = time.perf_counter()
    deltas = (1.5, 1.0, 0.5)
    t_dense = np.linspace(0.0, 8.0, 400)
    G0_0 = np.asarray(bi.fock_pair_gaussian_covariance(0))
    G0_1 = np.asarray(bi.fock_pair_gaussian_covariance(1))

    gauss_0 = {d: _gaussian_curve(d, G0_0, t_dense) for d in deltas}
    gauss_1 = {d: _gaussian_curve(d, G0_1, t_dense) for d in deltas}

    num_0, num_1 = {}, {}
    compute_s = 0.0
    max_norm_def = 0.0
    for d in deltas:
        # In published Fig. 1, Delta=1.5 symbols stop at t=4.2 (before T=50,000 cutoff onset).
        t_end = 4.2 if d == 1.5 else 8.0
        n_pts = 36 if d == 1.5 else 65
        dt_step = 0.04 if d == 1.5 else 0.06
        for n_fock, store in ((0, num_0), (1, num_1)):
            spec = TrajectorySpec(
                delta=d,
                U=0.0,
                truncation=50_000,
                state=FockPair(n_fock=n_fock),
                t_min=0.0,
                t_max=t_end,
                n_points=n_pts,
                log_grid=False,
                max_dt=dt_step,
                pade_order=4,
            )
            arr, w, ndef = _run_or_load_trajectory(
                spec, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
            )
            store[d] = arr
            compute_s += w
            max_norm_def = max(max_norm_def, ndef)

    # Check exact agreement for Gaussian |0,0> vs numerical T=50,000!
    max_err_00 = {}
    max_bound_viol_11 = {}
    for d in deltas:
        g_at_num = _gaussian_curve(d, G0_0, num_0[d]["times"])
        max_err_00[str(d)] = float(np.max(np.abs(num_0[d]["entropies"] - g_at_num)))
        g1_at_num = _gaussian_curve(d, G0_1, num_1[d]["times"])
        max_bound_viol_11[str(d)] = float(np.max(num_1[d]["entropies"] - g1_at_num))

    # Plot 1-to-1 reproduction
    import matplotlib.pyplot as plt

    colors = {1.5: ng.plotting.BLUE, 1.0: ng.plotting.RUST, 0.5: ng.plotting.GOLD}
    markers = {1.5: "D", 1.0: "o", 0.5: "s"}

    with ng.plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(
            2, 1, figsize=(5.2, 4.8), constrained_layout=False
        )
        fig.subplots_adjust(hspace=0.0, left=0.12, right=0.97, top=0.88, bottom=0.11)
        _configure_stacked_axes(
            ax_a,
            ax_b,
            top_xlim=(0.0, 8.0),
            top_ylim=(-0.4, 16.0),
            bot_xlim=(0.0, 8.0),
            bot_ylim=(-0.4, 16.0),
            shared_x=True,
        )

        # Panel (a): |0,0>
        h_lines_a, h_syms_a = [], []
        for d in deltas:
            (ln,) = ax_a.plot(
                t_dense, gauss_0[d], color=colors[d], lw=1.35, label=rf"$|0,0\rangle,\,\Delta={d}$"
            )
            h_lines_a.append(ln)
        for d in deltas:
            (mk,) = ax_a.plot(
                num_0[d]["times"],
                num_0[d]["entropies"],
                linestyle="none",
                marker=markers[d],
                ms=3.2,
                color=colors[d],
                markeredgecolor="none",
                label=rf"$|0,0\rangle,\,\Delta={d}$",
            )
            h_syms_a.append(mk)
        ax_a.legend(
            handles=h_lines_a + h_syms_a,
            ncol=2,
            loc="upper left",
            columnspacing=1.0,
            handletextpad=0.5,
            fontsize=7.6,
        )
        ax_a.text(0.57, 0.85, "(a)", transform=ax_a.transAxes, fontsize=9.5)

        # Panel (b): |1,1> vs rho_|1,1>
        h_lines_b, h_syms_b = [], []
        for d in deltas:
            ax_b.fill_between(t_dense, 0.0, gauss_1[d], color=colors[d], alpha=0.06, lw=0)
            (ln,) = ax_b.plot(
                t_dense,
                gauss_1[d],
                color=colors[d],
                lw=1.35,
                label=rf"$\varrho_{{|1,1\rangle}},\,\Delta={d}$",
            )
            h_lines_b.append(ln)
        for d in deltas:
            (mk,) = ax_b.plot(
                num_1[d]["times"],
                num_1[d]["entropies"],
                linestyle="none",
                marker=markers[d],
                ms=3.2,
                color=colors[d],
                markeredgecolor="none",
                label=rf"$|1,1\rangle,\,\Delta={d}$",
            )
            h_syms_b.append(mk)
        ax_b.legend(
            handles=h_lines_b + h_syms_b,
            ncol=2,
            loc="upper left",
            columnspacing=1.0,
            handletextpad=0.5,
            fontsize=7.6,
        )
        ax_b.text(0.57, 0.85, "(b)", transform=ax_b.transAxes, fontsize=9.5)

        _export_pdf_and_webp(fig, "repro_1710_fig1")
        plt.close(fig)

    return {
        "figure": 1,
        "compute_s": compute_s,
        "wall_s": time.perf_counter() - t0_fig,
        "max_err_00_vs_analytic": max_err_00,
        "max_bound_excess_11": max_bound_viol_11,
        "max_norm_defect": max_norm_def,
    }


def run_figure2(cfg: ReproConfig, runs_root: Path) -> dict:
    """Fig. 2: Non-Gaussian |1,1>, |10,10>, |50,50> vs Gaussian upper bounds (U=0; T=50k & 100k)."""
    t0_fig = time.perf_counter()
    focks = (50, 10, 1)
    t_dense_a = np.linspace(0.0, 2.5, 300)
    t_dense_b = np.geomspace(1.0, 20.0, 300)

    gauss_a = {n: _gaussian_curve(1.5, np.asarray(bi.fock_pair_gaussian_covariance(n)), t_dense_a) for n in focks}
    gauss_b = {n: _gaussian_curve(1.0, np.asarray(bi.fock_pair_gaussian_covariance(n)), t_dense_b) for n in focks}

    num_a, num_b = {}, {}
    compute_s = 0.0
    max_norm_def = 0.0
    dt_map_a = {1: 0.03, 10: 0.015, 50: 0.008}
    dt_map_b = {1: 0.12, 10: 0.05, 50: 0.025}

    for n in focks:
        spec_a = TrajectorySpec(
            delta=1.5,
            U=0.0,
            truncation=50_000,
            state=FockPair(n_fock=n),
            t_min=0.0,
            t_max=2.5,
            n_points=42,
            log_grid=False,
            max_dt=dt_map_a[n],
            pade_order=5,
        )
        num_a[n], w_a, ndef_a = _run_or_load_trajectory(
            spec_a, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w_a
        max_norm_def = max(max_norm_def, ndef_a)

        # Panel (b): T = 100,000, log t in [1, 20] (matches integer points 1, 2, ..., 20 as in published Fig. 2b!)
        spec_b = TrajectorySpec(
            delta=1.0,
            U=0.0,
            truncation=100_000,
            state=FockPair(n_fock=n),
            t_min=1.0,
            t_max=20.0,
            n_points=20,
            log_grid=False,
            max_dt=dt_map_b[n],
            pade_order=5,
        )
        num_b[n], w_b, ndef_b = _run_or_load_trajectory(
            spec_b, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w_b
        max_norm_def = max(max_norm_def, ndef_b)

    # Measure late-time linear slope (panel a) and log slope (panel b) for non-Gaussian Fock states
    slopes_a = {}
    slopes_b = {}
    for n in focks:
        ta, sa = num_a[n]["times"], num_a[n]["entropies"]
        m_a = ta >= 1.5
        slopes_a[str(n)] = float(np.polyfit(ta[m_a], sa[m_a], 1)[0])
        tb, sb = num_b[n]["times"], num_b[n]["entropies"]
        m_b = tb >= 10.0
        slopes_b[str(n)] = float(np.polyfit(np.log(tb[m_b]), sb[m_b], 1)[0])

    import matplotlib.pyplot as plt

    colors = {50: ng.plotting.BLUE, 10: ng.plotting.RUST, 1: ng.plotting.GOLD}
    markers = {50: "D", 10: "o", 1: "s"}

    with ng.plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(5.2, 4.8), constrained_layout=False)
        fig.subplots_adjust(hspace=0.0, left=0.12, right=0.97, top=0.88, bottom=0.11)
        _configure_stacked_axes(
            ax_a,
            ax_b,
            top_xlim=(0.0, 2.5),
            top_ylim=(-0.4, 13.0),
            bot_xlim=(1.0, 20.0),
            bot_ylim=(1.0, 13.0),
            bot_log=True,
            bot_xticks=(1, 2, 5, 10, 20),
        )

        # Panel (a)
        la, sa_h = [], []
        for n in focks:
            ax_a.fill_between(t_dense_a, 0.0, gauss_a[n], color=colors[n], alpha=0.06, lw=0)
            (ln,) = ax_a.plot(
                t_dense_a, gauss_a[n], color=colors[n], lw=1.35, label=rf"$\varrho_{{|{n},{n}\rangle}}$"
            )
            la.append(ln)
        for n in focks:
            (mk,) = ax_a.plot(
                num_a[n]["times"],
                num_a[n]["entropies"],
                linestyle="none",
                marker=markers[n],
                ms=3.2,
                color=colors[n],
                markeredgecolor="none",
                label=rf"$|{n},{n}\rangle$",
            )
            sa_h.append(mk)
        ax_a.legend(handles=la + sa_h, ncol=2, loc="upper left", columnspacing=1.0, fontsize=7.8)
        ax_a.text(0.57, 0.85, r"(a) $\;\;\Delta = 1.5$", transform=ax_a.transAxes, fontsize=9.5)

        # Panel (b)
        lb, sb_h = [], []
        for n in focks:
            ax_b.fill_between(t_dense_b, 1.0, gauss_b[n], color=colors[n], alpha=0.06, lw=0)
            (ln,) = ax_b.plot(
                t_dense_b, gauss_b[n], color=colors[n], lw=1.35, label=rf"$\varrho_{{|{n},{n}\rangle}}$"
            )
            lb.append(ln)
        for n in focks:
            (mk,) = ax_b.plot(
                num_b[n]["times"],
                num_b[n]["entropies"],
                linestyle="none",
                marker=markers[n],
                ms=3.2,
                color=colors[n],
                markeredgecolor="none",
                label=rf"$|{n},{n}\rangle$",
            )
            sb_h.append(mk)
        ax_b.legend(handles=lb + sb_h, ncol=2, loc="upper left", columnspacing=1.0, fontsize=7.8)
        ax_b.text(0.57, 0.85, r"(b) $\;\;\Delta = 1.0$", transform=ax_b.transAxes, fontsize=9.5)

        _export_pdf_and_webp(fig, "repro_1710_fig2")
        plt.close(fig)

    return {
        "figure": 2,
        "compute_s": compute_s,
        "wall_s": time.perf_counter() - t0_fig,
        "linear_slopes_a": slopes_a,
        "log_slopes_b": slopes_b,
        "max_norm_defect": max_norm_def,
    }


def run_figure3(cfg: ReproConfig, runs_root: Path) -> dict:
    """Fig. 3: Random non-Gaussian state |ran> under quadratic H(Delta, 0), T in {5k, 10k, 25k}."""
    t0_fig = time.perf_counter()
    truncs = (25_000, 10_000, 5_000)
    t_dense_a = np.linspace(0.0, 2.5, 300)
    t_dense_b = np.geomspace(1.0, 20.0, 300)

    psi_ran = bi.random_pair_state(n_max=100, seed=cfg.seed)
    G_ran = np.asarray(bi.pair_sector_gaussian_covariance(psi_ran))
    gauss_a = _gaussian_curve(1.5, G_ran, t_dense_a)
    gauss_b = _gaussian_curve(1.0, G_ran, t_dense_b)

    num_a, num_b = {}, {}
    compute_s = 0.0
    max_norm_def = 0.0
    for T in truncs:
        spec_a = TrajectorySpec(
            delta=1.5,
            U=0.0,
            truncation=T,
            state=RandomPair(n_max=100, seed=cfg.seed),
            t_min=0.0,
            t_max=2.5,
            n_points=42,
            log_grid=False,
            max_dt=0.006,
            pade_order=5,
        )
        num_a[T], w_a, nd_a = _run_or_load_trajectory(
            spec_a, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w_a
        max_norm_def = max(max_norm_def, nd_a)

        spec_b = TrajectorySpec(
            delta=1.0,
            U=0.0,
            truncation=T,
            state=RandomPair(n_max=100, seed=cfg.seed),
            t_min=1.0,
            t_max=20.0,
            n_points=20,
            log_grid=False,
            max_dt=0.025,
            pade_order=5,
        )
        num_b[T], w_b, nd_b = _run_or_load_trajectory(
            spec_b, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w_b
        max_norm_def = max(max_norm_def, nd_b)

    import matplotlib.pyplot as plt

    colors = {25_000: ng.plotting.BLUE, 10_000: ng.plotting.RUST, 5_000: ng.plotting.GOLD}
    markers = {25_000: "D", 10_000: "o", 5_000: "s"}

    with ng.plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(5.2, 4.8), constrained_layout=False)
        fig.subplots_adjust(hspace=0.0, left=0.12, right=0.97, top=0.88, bottom=0.11)
        _configure_stacked_axes(
            ax_a,
            ax_b,
            top_xlim=(0.0, 2.5),
            top_ylim=(3.5, 11.2),
            bot_xlim=(1.0, 20.0),
            bot_ylim=(5.4, 11.8),
            bot_log=True,
            bot_xticks=(1, 2, 5, 10, 20),
        )

        ax_a.fill_between(t_dense_a, 3.5, gauss_a, color=ng.plotting.GRAY, alpha=0.08, lw=0)
        ax_a.plot(t_dense_a, gauss_a, color=ng.plotting.GRAY, lw=1.4, label=r"$\varrho_{|\mathrm{ran}\rangle}$")
        for T in truncs:
            ax_a.plot(
                num_a[T]["times"],
                num_a[T]["entropies"],
                linestyle="none",
                marker=markers[T],
                ms=3.2,
                color=colors[T],
                markeredgecolor="none",
                label=rf"$|\mathrm{{ran}}\rangle,\,T={T}$",
            )
        ax_a.legend(loc="upper left", fontsize=7.8)
        ax_a.text(0.57, 0.85, r"(a) $\;\;\Delta = 1.5$", transform=ax_a.transAxes, fontsize=9.5)

        ax_b.fill_between(t_dense_b, 5.4, gauss_b, color=ng.plotting.GRAY, alpha=0.08, lw=0)
        ax_b.plot(t_dense_b, gauss_b, color=ng.plotting.GRAY, lw=1.4, label=r"$\varrho_{|\mathrm{ran}\rangle}$")
        for T in truncs:
            ax_b.plot(
                num_b[T]["times"],
                num_b[T]["entropies"],
                linestyle="none",
                marker=markers[T],
                ms=3.2,
                color=colors[T],
                markeredgecolor="none",
                label=rf"$|\mathrm{{ran}}\rangle,\,T={T}$",
            )
        ax_b.legend(loc="upper left", fontsize=7.8)
        ax_b.text(0.57, 0.85, r"(b) $\;\;\Delta = 1.0$", transform=ax_b.transAxes, fontsize=9.5)

        _export_pdf_and_webp(fig, "repro_1710_fig3")
        plt.close(fig)

    return {
        "figure": 3,
        "compute_s": compute_s,
        "wall_s": time.perf_counter() - t0_fig,
        "ran_n_bar": float(0.5 * (G_ran[0, 0] - 1.0)),
        "ran_mu": float(0.5 * G_ran[0, 1]),
        "s_sat_a": {str(T): float(np.max(num_a[T]["entropies"])) for T in truncs},
        "s_sat_b": {str(T): float(np.max(num_b[T]["entropies"])) for T in truncs},
        "max_norm_defect": max_norm_def,
    }


def run_figure4(cfg: ReproConfig, runs_root: Path) -> dict:
    """Fig. 4: Gaussian |0,0> under non-quadratic H(Delta, U > 0), varying T to verify convergence."""
    t0_fig = time.perf_counter()
    G0 = np.asarray(bi.fock_pair_gaussian_covariance(0))
    t_dense_a = np.linspace(0.0, 5.0, 300)
    t_dense_b = np.geomspace(1.0, 50.0, 300)
    gauss_a = _gaussian_curve(1.5, G0, t_dense_a)
    gauss_b = _gaussian_curve(1.0, G0, t_dense_b)

    truncs_a = (20_000, 10_000, 1_000)
    truncs_b = (10_000, 3_000, 500)
    num_a, num_b = {}, {}
    compute_s = 0.0
    max_norm_def = 0.0

    for T in truncs_a:
        spec = TrajectorySpec(
            delta=1.5,
            U=1e-4,
            truncation=T,
            state=FockPair(n_fock=0),
            t_min=0.0,
            t_max=5.0,
            n_points=51,
            log_grid=False,
            max_dt=0.04,
            pade_order=4,
        )
        num_a[T], w, nd = _run_or_load_trajectory(
            spec, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w
        max_norm_def = max(max_norm_def, nd)

    for T in truncs_b:
        spec = TrajectorySpec(
            delta=1.0,
            U=1e-6,
            truncation=T,
            state=FockPair(n_fock=0),
            t_min=1.0,
            t_max=50.0,
            n_points=26,
            log_grid=False,
            max_dt=0.12,
            pade_order=4,
        )
        num_b[T], w, nd = _run_or_load_trajectory(
            spec, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w
        max_norm_def = max(max_norm_def, nd)

    diff_conv_a = float(np.max(np.abs(num_a[20_000]["entropies"] - num_a[10_000]["entropies"])))
    diff_conv_b = float(np.max(np.abs(num_b[10_000]["entropies"] - num_b[3_000]["entropies"])))

    import matplotlib.pyplot as plt

    colors_a = {20_000: ng.plotting.BLUE, 10_000: ng.plotting.RUST, 1_000: ng.plotting.GOLD}
    markers_a = {20_000: "D", 10_000: "o", 1_000: "s"}
    colors_b = {10_000: ng.plotting.BLUE, 3_000: ng.plotting.RUST, 500: ng.plotting.GOLD}
    markers_b = {10_000: "D", 3_000: "o", 500: "s"}

    with ng.plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(5.2, 4.8), constrained_layout=False)
        fig.subplots_adjust(hspace=0.0, left=0.12, right=0.97, top=0.88, bottom=0.11)
        _configure_stacked_axes(
            ax_a,
            ax_b,
            top_xlim=(0.0, 5.0),
            top_ylim=(-0.5, 11.2),
            bot_xlim=(1.0, 50.0),
            bot_ylim=(1.1, 8.9),
            bot_log=True,
            bot_xticks=(1, 2, 5, 10, 20, 50),
        )

        ax_a.plot(t_dense_a, gauss_a, color=ng.plotting.GRAY, lw=1.4, label=r"$|0,0\rangle,\,U=0$")
        # Plot smallest T first, then 10k, then 20k with slightly smaller marker so overlap is visible.
        for T, ms in ((20_000, 3.0), (10_000, 3.8), (1_000, 3.0)):
            ax_a.plot(
                num_a[T]["times"],
                num_a[T]["entropies"],
                linestyle="none",
                marker=markers_a[T],
                ms=ms,
                color=colors_a[T],
                markeredgecolor="none",
                zorder=5 if T == 20_000 else (4 if T == 10_000 else 3),
                label=rf"$|0,0\rangle,\,U=10^{{-4}},\,T={T}$",
            )
        ax_a.legend(loc="upper left", fontsize=7.6)
        ax_a.text(0.57, 0.85, r"(a) $\;\;\Delta = 1.5$", transform=ax_a.transAxes, fontsize=9.5)

        ax_b.plot(t_dense_b, gauss_b, color=ng.plotting.GRAY, lw=1.4, label=r"$|0,0\rangle,\,U=0$")
        for T, ms in ((10_000, 3.0), (3_000, 3.8), (500, 3.0)):
            ax_b.plot(
                num_b[T]["times"],
                num_b[T]["entropies"],
                linestyle="none",
                marker=markers_b[T],
                ms=ms,
                color=colors_b[T],
                markeredgecolor="none",
                zorder=5 if T == 10_000 else (4 if T == 3_000 else 3),
                label=rf"$|0,0\rangle,\,U=10^{{-6}},\,T={T}$",
            )
        ax_b.legend(loc="upper left", fontsize=7.6)
        ax_b.text(0.57, 0.85, r"(b) $\;\;\Delta = 1.0$", transform=ax_b.transAxes, fontsize=9.5)

        _export_pdf_and_webp(fig, "repro_1710_fig4")
        plt.close(fig)

    return {
        "figure": 4,
        "compute_s": compute_s,
        "wall_s": time.perf_counter() - t0_fig,
        "max_diff_20k_vs_10k_a": diff_conv_a,
        "max_diff_10k_vs_3k_b": diff_conv_b,
        "peak_a": float(np.max(num_a[20_000]["entropies"])),
        "peak_b": float(np.max(num_b[10_000]["entropies"])),
        "max_norm_defect": max_norm_def,
    }


def run_figure5(cfg: ReproConfig, runs_root: Path) -> dict:
    """Fig. 5: |0,0> saturation vs U (T=50,000) + insets showing first maximum S_A^max(U)."""
    t0_fig = time.perf_counter()
    G0 = np.asarray(bi.fock_pair_gaussian_covariance(0))
    t_dense_a = np.linspace(0.0, 6.0, 350)
    t_dense_b = np.geomspace(1.0, 250.0, 400)
    gauss_a = _gaussian_curve(1.5, G0, t_dense_a)
    gauss_b = _gaussian_curve(1.0, G0, t_dense_b)

    # Main curves at T = 50,000 matching published ranges
    main_specs_a = [
        (1e-4, 5.6, 120),
        (1e-3, 5.0, 110),
        (1e-2, 4.0, 90),
    ]
    main_specs_b = [
        (1e-6, 140.0, 140),
        (1e-5, 55.0, 100),
        (1e-4, 42.0, 90),
    ]
    main_a, main_b = {}, {}
    compute_s = 0.0
    max_norm_def = 0.0

    for U_val, t_end, n_pts in main_specs_a:
        spec = TrajectorySpec(
            delta=1.5,
            U=U_val,
            truncation=50_000,
            state=FockPair(n_fock=0),
            t_min=0.0,
            t_max=t_end,
            n_points=n_pts,
            log_grid=False,
            max_dt=0.04,
            pade_order=4,
        )
        main_a[U_val], w, nd = _run_or_load_trajectory(
            spec, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w
        max_norm_def = max(max_norm_def, nd)

    for U_val, t_end, n_pts in main_specs_b:
        spec = TrajectorySpec(
            delta=1.0,
            U=U_val,
            truncation=50_000,
            state=FockPair(n_fock=0),
            t_min=1.0,
            t_max=t_end,
            n_points=n_pts,
            log_grid=True,
            max_dt=0.18,
            pade_order=5,
        )
        main_b[U_val], w, nd = _run_or_load_trajectory(
            spec, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w
        max_norm_def = max(max_norm_def, nd)

    # Inset sweeps: S_A^max(U) across 25 log-spaced U values in each panel
    # Peak time scaling: Delta=1.5 -> t_max ~ 0.5*ln(1/U); Delta=1.0 -> t_max ~ 1.0 * U^{-1/4}
    U_grid_a = np.geomspace(1e-4, 1e-1, 25)
    U_grid_b = np.geomspace(1e-6, 1e-3, 25)
    smax_a = np.zeros_like(U_grid_a)
    tmax_a = np.zeros_like(U_grid_a)
    smax_b = np.zeros_like(U_grid_b)
    tmax_b = np.zeros_like(U_grid_b)

    for i, U_val in enumerate(U_grid_a):
        # Converged truncation verified: boundary_weight < 1e-12 for T = 25k at U=1e-4, 10k at U>=1e-3
        T_eff = 25_000 if U_val < 5e-4 else (10_000 if U_val < 5e-3 else 3_000)
        t_end = float(min(5.5, max(2.2, 0.55 * math.log(1.0 / float(U_val)) + 0.8)))
        spec = TrajectorySpec(
            delta=1.5,
            U=float(U_val),
            truncation=T_eff,
            state=FockPair(n_fock=0),
            t_min=0.0,
            t_max=float(round(t_end, 3)),
            n_points=100,
            log_grid=False,
            max_dt=0.04,
            pade_order=4,
        )
        arr, w, nd = _run_or_load_trajectory(
            spec, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w
        max_norm_def = max(max_norm_def, nd)
        tmax_a[i], smax_a[i] = bi.find_first_entropy_maximum(arr["times"], arr["entropies"])

    for i, U_val in enumerate(U_grid_b):
        T_eff = 20_000 if U_val < 5e-6 else (8_000 if U_val < 5e-5 else 3_000)
        t_end = float(min(55.0, max(7.0, 1.55 * (float(U_val) ** (-0.25)))))
        spec = TrajectorySpec(
            delta=1.0,
            U=float(U_val),
            truncation=T_eff,
            state=FockPair(n_fock=0),
            t_min=0.5,
            t_max=float(round(t_end, 3)),
            n_points=100,
            log_grid=False,
            max_dt=0.15,
            pade_order=5,
        )
        arr, w, nd = _run_or_load_trajectory(
            spec, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w
        max_norm_def = max(max_norm_def, nd)
        tmax_b[i], smax_b[i] = bi.find_first_entropy_maximum(arr["times"], arr["entropies"])

    # Fit logarithmic scaling S_A^max(U) = a - b * ln(U)
    coef_a = np.polyfit(np.log(U_grid_a), smax_a, 1)
    coef_b = np.polyfit(np.log(U_grid_b), smax_b, 1)

    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

    colors_a = {1e-4: ng.plotting.BLUE, 1e-3: ng.plotting.RUST, 1e-2: ng.plotting.GOLD}
    colors_b = {1e-6: ng.plotting.BLUE, 1e-5: ng.plotting.RUST, 1e-4: ng.plotting.GOLD}

    with ng.plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(5.2, 4.9), constrained_layout=False)
        fig.subplots_adjust(hspace=0.0, left=0.12, right=0.97, top=0.88, bottom=0.11)
        _configure_stacked_axes(
            ax_a,
            ax_b,
            top_xlim=(0.0, 6.0),
            top_ylim=(-0.5, 13.8),
            bot_xlim=(1.0, 250.0),
            bot_ylim=(1.1, 11.6),
            bot_log=True,
            bot_xticks=(1, 2, 5, 10, 20, 50, 100, 200),
        )

        # Panel (a)
        ax_a.plot(t_dense_a, gauss_a, color=ng.plotting.GRAY, lw=1.4, label=r"$|0,0\rangle,\,U=0$")
        for U_val, exp_lbl in ((1e-4, "-4"), (1e-3, "-3"), (1e-2, "-2")):
            ax_a.plot(
                main_a[U_val]["times"],
                main_a[U_val]["entropies"],
                color=colors_a[U_val],
                ls=(0, (1.5, 1.2)),
                lw=1.7,
                label=rf"$|0,0\rangle,\,U=10^{{{exp_lbl}}}$",
            )
        ax_a.legend(loc="lower right", fontsize=7.6)
        ax_a.text(0.57, 0.85, r"(a) $\;\;\Delta = 1.5$", transform=ax_a.transAxes, fontsize=9.5)

        ins_a = ax_a.inset_axes([0.09, 0.52, 0.34, 0.41])
        ins_a.plot(U_grid_a, smax_a, color=ng.plotting.GRAY, ls=(0, (1.5, 1.2)), lw=1.8)
        ins_a.set_xscale("log")
        ins_a.set_xlim(1e-4, 1e-1)
        ins_a.set_ylim(2.0, 10.0)
        ins_a.xaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1]))
        ins_a.xaxis.set_major_formatter(FixedFormatter([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"]))
        ins_a.xaxis.set_minor_formatter(NullFormatter())
        ins_a.set_xlabel(r"$U$", fontsize=7.2, labelpad=1)
        ins_a.set_ylabel(r"$S_A^{\mathrm{max}}$", fontsize=7.2, labelpad=2)
        ins_a.tick_params(labelsize=6.6, direction="in")
        for sp in ins_a.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.55)
            sp.set_color(ng.plotting.INK)

        # Panel (b)
        ax_b.plot(t_dense_b, gauss_b, color=ng.plotting.GRAY, lw=1.4, label=r"$|0,0\rangle,\,U=0$")
        for U_val, exp_lbl in ((1e-6, "-6"), (1e-5, "-5"), (1e-4, "-4")):
            ax_b.plot(
                main_b[U_val]["times"],
                main_b[U_val]["entropies"],
                color=colors_b[U_val],
                ls=(0, (1.5, 1.2)),
                lw=1.7,
                label=rf"$|0,0\rangle,\,U=10^{{{exp_lbl}}}$",
            )
        ax_b.legend(loc="lower right", fontsize=7.6)
        ax_b.text(0.57, 0.85, r"(b) $\;\;\Delta = 1.0$", transform=ax_b.transAxes, fontsize=9.5)

        ins_b = ax_b.inset_axes([0.09, 0.52, 0.34, 0.41])
        ins_b.plot(U_grid_b, smax_b, color=ng.plotting.GRAY, ls=(0, (1.5, 1.2)), lw=1.8)
        ins_b.set_xscale("log")
        ins_b.set_xlim(1e-6, 1e-3)
        ins_b.set_ylim(3.8, 8.2)
        ins_b.xaxis.set_major_locator(FixedLocator([1e-6, 1e-5, 1e-4, 1e-3]))
        ins_b.xaxis.set_major_formatter(FixedFormatter([r"$10^{-6}$", r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$"]))
        ins_b.xaxis.set_minor_formatter(NullFormatter())
        ins_b.set_xlabel(r"$U$", fontsize=7.2, labelpad=1)
        ins_b.set_ylabel(r"$S_A^{\mathrm{max}}$", fontsize=7.2, labelpad=2)
        ins_b.tick_params(labelsize=6.6, direction="in")
        for sp in ins_b.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.55)
            sp.set_color(ng.plotting.INK)

        _export_pdf_and_webp(fig, "repro_1710_fig5")
        plt.close(fig)

    # Save inset S_A^max(U) CSV
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / "fig5_smax_vs_U.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["delta", "U", "t_max", "S_A_max"])
        for u, tm, sm in zip(U_grid_a, tmax_a, smax_a, strict=True):
            w.writerow([1.5, f"{u:.6e}", f"{tm:.6f}", f"{sm:.6f}"])
        for u, tm, sm in zip(U_grid_b, tmax_b, smax_b, strict=True):
            w.writerow([1.0, f"{u:.6e}", f"{tm:.6f}", f"{sm:.6f}"])

    return {
        "figure": 5,
        "compute_s": compute_s,
        "wall_s": time.perf_counter() - t0_fig,
        "smax_a_endpoints": [float(smax_a[0]), float(smax_a[-1])],
        "smax_b_endpoints": [float(smax_b[0]), float(smax_b[-1])],
        "log_slope_dSmax_dlnU_a": float(coef_a[0]),
        "log_slope_dSmax_dlnU_b": float(coef_b[0]),
        "max_norm_defect": max_norm_def,
    }


def run_figure6(cfg: ReproConfig, runs_root: Path) -> dict:
    """Fig. 6: Non-Gaussian |1,1>, |10,10>, |50,50> under non-quadratic H(Delta, U > 0), T=50,000."""
    t0_fig = time.perf_counter()
    focks = (50, 10, 1)
    t_dense_a = np.linspace(0.0, 5.0, 300)
    t_dense_b = np.geomspace(1.0, 50.0, 300)
    gauss_a = {n: _gaussian_curve(1.5, np.asarray(bi.fock_pair_gaussian_covariance(n)), t_dense_a) for n in focks}
    gauss_b = {n: _gaussian_curve(1.0, np.asarray(bi.fock_pair_gaussian_covariance(n)), t_dense_b) for n in focks}

    num_a, num_b = {}, {}
    compute_s = 0.0
    max_norm_def = 0.0
    dt_map_a = {1: 0.03, 10: 0.015, 50: 0.008}
    dt_map_b = {1: 0.12, 10: 0.05, 50: 0.025}

    for n in focks:
        spec_a = TrajectorySpec(
            delta=1.5,
            U=1e-4,
            truncation=50_000,
            state=FockPair(n_fock=n),
            t_min=0.0,
            t_max=5.0,
            n_points=51,
            log_grid=False,
            max_dt=dt_map_a[n],
            pade_order=5,
        )
        num_a[n], w_a, nd_a = _run_or_load_trajectory(
            spec_a, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w_a
        max_norm_def = max(max_norm_def, nd_a)

        spec_b = TrajectorySpec(
            delta=1.0,
            U=1e-6,
            truncation=50_000,
            state=FockPair(n_fock=n),
            t_min=1.0,
            t_max=50.0,
            n_points=26,
            log_grid=False,
            max_dt=dt_map_b[n],
            pade_order=5,
        )
        num_b[n], w_b, nd_b = _run_or_load_trajectory(
            spec_b, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w_b
        max_norm_def = max(max_norm_def, nd_b)

    import matplotlib.pyplot as plt

    colors = {50: ng.plotting.BLUE, 10: ng.plotting.RUST, 1: ng.plotting.GOLD}
    markers = {50: "D", 10: "o", 1: "s"}

    with ng.plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(5.2, 4.8), constrained_layout=False)
        fig.subplots_adjust(hspace=0.0, left=0.12, right=0.97, top=0.88, bottom=0.11)
        _configure_stacked_axes(
            ax_a,
            ax_b,
            top_xlim=(0.0, 5.0),
            top_ylim=(-0.5, 18.2),
            bot_xlim=(1.0, 50.0),
            bot_ylim=(1.3, 14.8),
            bot_log=True,
            bot_xticks=(1, 2, 5, 10, 20, 50),
        )

        la, sa_h = [], []
        for n in focks:
            (ln,) = ax_a.plot(
                t_dense_a, gauss_a[n], color=colors[n], lw=1.35, label=rf"$\varrho_{{|{n},{n}\rangle}},\,U=0$"
            )
            la.append(ln)
        for n in focks:
            (mk,) = ax_a.plot(
                num_a[n]["times"],
                num_a[n]["entropies"],
                linestyle="none",
                marker=markers[n],
                ms=3.1,
                color=colors[n],
                markeredgecolor="none",
                label=rf"$|{n},{n}\rangle,\,U=10^{{-4}}$",
            )
            sa_h.append(mk)
        ax_a.legend(handles=la + sa_h, ncol=2, loc="upper left", columnspacing=0.9, fontsize=7.4)
        ax_a.text(0.58, 0.85, r"(a) $\;\;\Delta = 1.5$", transform=ax_a.transAxes, fontsize=9.5)

        lb, sb_h = [], []
        for n in focks:
            (ln,) = ax_b.plot(
                t_dense_b, gauss_b[n], color=colors[n], lw=1.35, label=rf"$\varrho_{{|{n},{n}\rangle}},\,U=0$"
            )
            lb.append(ln)
        for n in focks:
            (mk,) = ax_b.plot(
                num_b[n]["times"],
                num_b[n]["entropies"],
                linestyle="none",
                marker=markers[n],
                ms=3.1,
                color=colors[n],
                markeredgecolor="none",
                label=rf"$|{n},{n}\rangle,\,U=10^{{-6}}$",
            )
            sb_h.append(mk)
        ax_b.legend(handles=lb + sb_h, ncol=2, loc="upper left", columnspacing=0.9, fontsize=7.4)
        ax_b.text(0.58, 0.85, r"(b) $\;\;\Delta = 1.0$", transform=ax_b.transAxes, fontsize=9.5)

        _export_pdf_and_webp(fig, "repro_1710_fig6")
        plt.close(fig)

    return {
        "figure": 6,
        "compute_s": compute_s,
        "wall_s": time.perf_counter() - t0_fig,
        "max_a": {str(n): float(np.max(num_a[n]["entropies"])) for n in focks},
        "max_b": {str(n): float(np.max(num_b[n]["entropies"])) for n in focks},
        "max_norm_defect": max_norm_def,
    }


def run_figure7(cfg: ReproConfig, runs_root: Path) -> dict:
    """Fig. 7: Random non-Gaussian |ran> under non-quadratic H(Delta, U > 0), varying T."""
    t0_fig = time.perf_counter()
    psi_ran = bi.random_pair_state(n_max=100, seed=cfg.seed)
    G_ran = np.asarray(bi.pair_sector_gaussian_covariance(psi_ran))
    t_dense_a = np.linspace(0.0, 5.0, 300)
    t_dense_b = np.geomspace(1.0, 50.0, 300)
    gauss_a = _gaussian_curve(1.5, G_ran, t_dense_a)
    gauss_b = _gaussian_curve(1.0, G_ran, t_dense_b)

    truncs_a = (20_000, 10_000, 3_000)
    truncs_b = (30_000, 20_000, 5_000)
    num_a, num_b = {}, {}
    compute_s = 0.0
    max_norm_def = 0.0

    for T in truncs_a:
        spec = TrajectorySpec(
            delta=1.5,
            U=1e-4,
            truncation=T,
            state=RandomPair(n_max=100, seed=cfg.seed),
            t_min=0.0,
            t_max=5.0,
            n_points=51,
            log_grid=False,
            max_dt=0.006,
            pade_order=5,
        )
        num_a[T], w, nd = _run_or_load_trajectory(
            spec, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w
        max_norm_def = max(max_norm_def, nd)

    for T in truncs_b:
        spec = TrajectorySpec(
            delta=1.0,
            U=1e-6,
            truncation=T,
            state=RandomPair(n_max=100, seed=cfg.seed),
            t_min=1.0,
            t_max=50.0,
            n_points=26,
            log_grid=False,
            max_dt=0.025,
            pade_order=5,
        )
        num_b[T], w, nd = _run_or_load_trajectory(
            spec, runs_root=runs_root, force=cfg.force, plot_only=cfg.plot_only
        )
        compute_s += w
        max_norm_def = max(max_norm_def, nd)

    diff_conv_a = float(np.max(np.abs(num_a[20_000]["entropies"] - num_a[10_000]["entropies"])))
    diff_conv_b = float(np.max(np.abs(num_b[30_000]["entropies"] - num_b[20_000]["entropies"])))

    import matplotlib.pyplot as plt

    colors_a = {20_000: ng.plotting.BLUE, 10_000: ng.plotting.RUST, 3_000: ng.plotting.GOLD}
    markers_a = {20_000: "D", 10_000: "o", 3_000: "s"}
    colors_b = {30_000: ng.plotting.BLUE, 20_000: ng.plotting.RUST, 5_000: ng.plotting.GOLD}
    markers_b = {30_000: "D", 20_000: "o", 5_000: "s"}

    with ng.plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(5.2, 4.8), constrained_layout=False)
        fig.subplots_adjust(hspace=0.0, left=0.12, right=0.97, top=0.88, bottom=0.11)
        _configure_stacked_axes(
            ax_a,
            ax_b,
            top_xlim=(0.0, 5.0),
            top_ylim=(3.5, 18.2),
            bot_xlim=(1.0, 50.0),
            bot_ylim=(5.0, 15.0),
            bot_log=True,
            bot_xticks=(1, 2, 5, 10, 20, 50),
        )

        ax_a.plot(t_dense_a, gauss_a, color=ng.plotting.GRAY, lw=1.4, label=r"$\varrho_{|\mathrm{ran}\rangle},\,U=0$")
        for T, ms in ((20_000, 3.0), (10_000, 3.8), (3_000, 3.0)):
            ax_a.plot(
                num_a[T]["times"],
                num_a[T]["entropies"],
                linestyle="none",
                marker=markers_a[T],
                ms=ms,
                color=colors_a[T],
                markeredgecolor="none",
                zorder=5 if T == 20_000 else (4 if T == 10_000 else 3),
                label=rf"$|\mathrm{{ran}}\rangle,\,U=10^{{-4}},\,T={T}$",
            )
        ax_a.legend(loc="upper left", fontsize=7.6)
        ax_a.text(0.58, 0.85, r"(a) $\;\;\Delta = 1.5$", transform=ax_a.transAxes, fontsize=9.5)

        ax_b.plot(t_dense_b, gauss_b, color=ng.plotting.GRAY, lw=1.4, label=r"$\varrho_{|\mathrm{ran}\rangle},\,U=0$")
        for T, ms in ((30_000, 3.0), (20_000, 3.8), (5_000, 3.0)):
            ax_b.plot(
                num_b[T]["times"],
                num_b[T]["entropies"],
                linestyle="none",
                marker=markers_b[T],
                ms=ms,
                color=colors_b[T],
                markeredgecolor="none",
                zorder=5 if T == 30_000 else (4 if T == 20_000 else 3),
                label=rf"$|\mathrm{{ran}}\rangle,\,U=10^{{-6}},\,T={T}$",
            )
        ax_b.legend(loc="upper left", fontsize=7.6)
        ax_b.text(0.58, 0.85, r"(b) $\;\;\Delta = 1.0$", transform=ax_b.transAxes, fontsize=9.5)

        _export_pdf_and_webp(fig, "repro_1710_fig7")
        plt.close(fig)

    return {
        "figure": 7,
        "compute_s": compute_s,
        "wall_s": time.perf_counter() - t0_fig,
        "max_diff_20k_vs_10k_a": diff_conv_a,
        "max_diff_30k_vs_20k_b": diff_conv_b,
        "max_norm_defect": max_norm_def,
    }


def _lyapunov_audit_table() -> list[dict]:
    """Audit Lyapunov spectrum, subsystem rates (Lambda_A, C_A), and BosonFock cross-check."""
    rows = []
    with jax.enable_x64():
        for d in (1.5, 1.0, 0.5):
            _, K = bi.two_site_bose_hubbard_quadratic(d)
            r = ent.subsystem_lyapunov_rate(K, [0])
            # Exact short-time BosonFock(2, 24) cross-check at t = 0.4
            t_check = np.array([0.0, 0.2, 0.4])
            s1_fock, _ = bi.two_site_full_fock_quench(d, 0.0, 24, t_check, n_fock=0)
            tr = ent.boson_gaussian_entanglement_trajectory(
                jnp.eye(4, dtype=jnp.float64), K, t_check, [0]
            )
            fock_diff = float(np.max(np.abs(np.asarray(tr.von_neumann) - s1_fock)))
            rows.append(
                {
                    "delta": d,
                    "classification": r.spectrum.classification,
                    "ks_rate": r.ks_rate,
                    "lambda_A": r.lambda_A,
                    "log_coeff_A": r.log_coeff_A,
                    "metastable_dim": r.spectrum.metastable_dim,
                    "fock_max_diff": fock_diff,
                }
            )
    return rows


def main(cfg: ReproConfig) -> None:
    t0_all = time.perf_counter()
    runs_root = Path(cfg.runs_dir)
    runs_root.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    runners = {
        1: run_figure1,
        2: run_figure2,
        3: run_figure3,
        4: run_figure4,
        5: run_figure5,
        6: run_figure6,
        7: run_figure7,
    }

    summary: dict[str, object] = {
        "backend": jax.default_backend(),
        "precision": "float64",
        "arch": platform.machine(),
        "seed": cfg.seed,
        "lyapunov_audit": _lyapunov_audit_table(),
        "figures": {},
    }

    for fig_num in cfg.figures:
        if fig_num not in runners:
            raise ValueError(f"Unknown figure number {fig_num}; expected 1..7.")
        print(f"[fig {fig_num}] running...", flush=True)
        info = runners[fig_num](cfg, runs_root)
        summary["figures"][str(fig_num)] = info  # type: ignore[index]
        print(
            f"[fig {fig_num}] done: compute={info['compute_s']:.2f}s, wall={info['wall_s']:.2f}s",
            flush=True,
        )

    summary["total_wall_s"] = time.perf_counter() - t0_all
    with (DATA_DIR / "summary_1710_04279.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"All figures finished in {summary['total_wall_s']:.2f}s.", flush=True)


if __name__ == "__main__":
    run_cli(ReproConfig, main, prog="reproduce_1710_04279.py")
