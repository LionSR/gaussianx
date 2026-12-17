r"""Reproduction of Mei et al., *Experimental Realization of the Rabi–Hubbard Model with Trapped Ions* (`arXiv:2110.03227`, PRL 128, 160504, 2022).

Uses `gaussianx.models.rabi_hubbard` (calibrated $^{171}\mathrm{Yb}^+$ Coulomb
chains, exact `gaussianx.fock` references, and $4N \times 4N$ Holstein–Primakoff
linear dynamics) together with `gaussianx.tn.spin_boson` (`quimb.tensor.DMRG2` +
`tdvp2_step` + conditional-Weyl BosonGaussian NGSMPS and real-time moving-frame
TD-NGSMPS with zero phonon Fock truncation), orchestrated through
`gaussianx.experiment` typed `Config` / `Choice` / `Resources` / `cache_or_run` /
`run_cli`.

Suites
------
- `exact`: $N=2, 4$ exact `gaussianx.fock` vs NGSMPS equilibrium QPT, exact
  real-time dynamics (`Fig. 3(a–g)` & `Fig. S7`), and $4N\times 4N$
  Holstein–Primakoff linear benchmark & parametric instability (`Fig. S8`).
- `qpt`: Uniform inverse-cube chain finite-size scaling collapse (`Fig. S6`,
  $N \in \{4, 8, 12, 16, 20\}$) and calibrated experimental QPT chains
  (`Fig. 2(a–f)`, $N \in \{2, 6, 10, 14, 16\}$ including $\pm 300\,\mathrm{Hz}$
  trap-frequency drift sensitivity bands for $N=10$).
- `dynamics`: Real-time moving-frame TD-NGSMPS for calibrated $N=2, 4$
  (`Fig. 3(a–g)`) and the $N=16$ unbounded-phonon ion chain (`Fig. 3(h–i)`,
  producing the missing theoretical spin trajectories, collective mode
  populations $\bar{n}_k(t)$, and spin entanglement entropy $S_{\mathrm{spin}}(t)$).
- `plot`: Render 3 publication PDFs in `benchmarks/rabi_hubbard/` and 220-DPI
  WebPs in `docs/assets/benchmarks/mei_2022_rabi_hubbard/` from the saved CSVs.

Run from the repository root::

    python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite exact
    python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite qpt
    python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite dynamics
    python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite plot
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import sys
import time
from typing import Any, Literal

import jax
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "mei_2022_rabi_hubbard"
RUNS_ROOT = BENCH_DIR / "runs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gaussianx import plotting
from gaussianx.experiment import Choice, Config, Resources, cache_or_run, run_cli
from gaussianx.models import rabi_hubbard as rh
from gaussianx.tn import (
    evolve_spin_boson_td_ngsmps,
    solve_spin_boson_ngsmps_ground,
    spin_boson_observables,
    z2_projected_observables,
)

TWO_PI = rh.TWO_PI
BETA_OVER_NU = 1.0 / 8.0  # Ising 2*beta/nu = 1/4


# ---------------------------------------------------------------------------
# Typed experiment configurations (gaussianx.experiment)
# ---------------------------------------------------------------------------


class RabiHubbardTask(Choice):
    """Tagged union base for arXiv:2110.03227 reproduction tasks."""


class ExactQPTCheckTask(RabiHubbardTask):
    """N=2, 4 exact `gaussianx.fock` vs NGSMPS equilibrium QPT verification."""

    n_sites: int = 2
    g_ratios: tuple[float, ...] = (0.4, 0.7, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0)
    max_bond: int = 16

    @property
    def slug(self) -> str:
        return f"exact-qpt-N{self.n_sites}-m{len(self.g_ratios)}"


class ExactDynamicsTask(RabiHubbardTask):
    """Exact `gaussianx.fock` real-time dynamics for calibrated N=2 or N=4 chains."""

    n_sites: int = 2
    g_khz: float = 7.0
    t_max: float = 0.4
    n_steps: int = 200
    mode_basis: str = "local"
    mode_cutoffs: tuple[int, ...] = (12, 12)
    compute_entanglement: bool = True

    @property
    def slug(self) -> str:
        cuts_tag = "x".join(str(c) for c in self.mode_cutoffs)
        return f"exact-dyn-N{self.n_sites}-g{self.g_khz:.1f}-{self.mode_basis}-{cuts_tag}"


class HolsteinPrimakoffTask(RabiHubbardTask):
    """Exact 4N x 4N Holstein–Primakoff dynamics & stability diagnostics (SM Fig. S8)."""

    n_sites: int = 4
    g_khz: float = 1.0
    t_max: float = 0.4
    n_steps: int = 200

    @property
    def slug(self) -> str:
        return f"hp-N{self.n_sites}-g{self.g_khz:.1f}-n{self.n_steps}"


class UniformQPTChainTask(RabiHubbardTask):
    """Uniform inverse-cube chain scaling scan for Fig. S6 (SM Sec. V.B)."""

    n_sites: int = 8
    g_ratios: tuple[float, ...] = (
        0.4, 0.6, 0.8, 0.9, 0.96, 1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06,
        1.08, 1.12, 1.20, 1.30, 1.40, 1.50, 1.60,
    )
    z2_symmetric: bool = False
    max_bond: int = 24

    @property
    def slug(self) -> str:
        tag = "z2sym" if self.z2_symmetric else "proj"
        return f"uniform-qpt-N{self.n_sites}-{tag}-chi{self.max_bond}"


class CalibratedQPTN10Task(RabiHubbardTask):
    """Calibrated N=10 experimental QPT scan for Fig. 2(a-e) with trap-frequency shift."""

    g_khz_grid: tuple[float, ...] = (
        0.5, 1.5, 2.5, 3.2, 3.8, 4.1, 4.4, 4.6, 4.75, 4.9, 5.05, 5.2, 5.4, 5.6, 5.8, 6.0,
    )
    trap_shift_khz: float = 0.0
    max_bond: int = 24

    @property
    def slug(self) -> str:
        return f"qpt-exp-N10-shift{self.trap_shift_khz:+.2f}-chi{self.max_bond}"


class CalibratedQPTSizeTask(RabiHubbardTask):
    """Calibrated experimental QPT scan for Fig. 2(f) (N in {2, 6, 10, 14, 16})."""

    n_sites: int = 10
    g_ratios: tuple[float, ...] = (
        0.2, 0.5, 0.75, 0.90, 0.98, 1.02, 1.05, 1.08, 1.12, 1.16, 1.22, 1.30, 1.40,
    )
    max_bond: int = 24

    @property
    def slug(self) -> str:
        return f"qpt-exp-size-N{self.n_sites}-chi{self.max_bond}"


class TDNGSMPSDynamicsTask(RabiHubbardTask):
    """Real-time moving-frame TD-NGSMPS trajectory for calibrated N=2, 4, or 16 chain."""

    n_sites: int = 4
    g_khz: float = 6.0
    t_max: float = 0.4
    n_steps: int = 200
    max_bond: int = 24
    boson_substeps: int = 4
    integrator: str = "strang"
    mpo_cutoff: float = 1e-9
    tdvp_cutoff: float = 1e-10

    @property
    def slug(self) -> str:
        return (
            f"td-ngsmps-N{self.n_sites}-g{self.g_khz:.1f}-{self.integrator}"
            f"-n{self.n_steps}-chi{self.max_bond}"
        )


class TaskConfig(Config):
    """Single cached experiment configuration for `cache_or_run`."""

    task: RabiHubbardTask
    resources: Resources = Resources()


class SuiteConfig(Config):
    """Top-level CLI configuration for `reproduce_2110_03227.py`."""

    suite: Literal["all", "exact", "qpt", "dynamics", "plot"] = "all"
    force: bool = False
    n16_max_bond: int = 24
    n16_steps: int = 200
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# CSV utilities
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path, str_cols: set[str] | None = None) -> list[dict[str, Any]]:
    str_cols = str_cols or set()
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    k: (v if k in str_cols else (float(v) if v != "" else float("nan")))
                    for k, v in row.items()
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Task runners
# ---------------------------------------------------------------------------


def _run_exact_qpt(task: ExactQPTCheckTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    N = task.n_sites
    base = (
        rh.rabi_hubbard_qpt_experiment(2, 0.0)
        if N == 2
        else rh.rabi_hubbard_uniform_chain(N, 0.0)
    )
    gc = base.g_c_mf
    rows: list[dict[str, Any]] = []
    for ratio in task.g_ratios:
        sys_rh = base.with_g(ratio * gc)
        cuts = (56, 8) if N == 2 else (24, 4, 4, 4)
        ex = rh.exact_rabi_hubbard_fock_ground(
            sys_rh, mode_basis="collective", mode_cutoffs=cuts
        )
        st_ng = solve_spin_boson_ngsmps_ground(
            sys_rh,
            max_bond=task.max_bond,
            z2_symmetric=False,
            multi_start=True,
            tol=1e-7,
        )
        obs_ev, ov = z2_projected_observables(st_ng, sys_rh)
        mid_l, mid_r = N // 2 - 1, N // 2
        rows.append(
            {
                "n_sites": N,
                "g_over_gc": float(ratio),
                "g_khz": float(ratio * gc / TWO_PI),
                "E_fock": float(ex.energy),
                "E_ngsmps_sb": float(st_ng.energy),
                "E_ngsmps_even": float(obs_ev.energy),
                "rel_err_E": float(abs(obs_ev.energy - ex.energy) / abs(ex.energy)),
                "C_center_fock": float(
                    abs(ex.corr_xx[mid_l, mid_r] + ex.sigma_x[mid_l] * ex.sigma_x[mid_r])
                ),
                "C_center_ngsmps": float(abs(obs_ev.corr_xx[mid_l, mid_r])),
                "sz_mean_fock": float(np.mean(np.asarray(ex.sigma_z))),
                "sz_mean_ngsmps": float(np.mean(np.asarray(obs_ev.sigma_z))),
                "n_col0_fock": float(ex.n_collective[0]),
                "n_col0_ngsmps": float(obs_ev.n_collective[0]),
                "fock_tail": float(ex.cutoff_tail),
                "parity_overlap": float(ov),
            }
        )
    return {"rows": rows, "wall_s": time.perf_counter() - t0}


def _run_exact_dynamics(task: ExactDynamicsTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    sys_rh = rh.rabi_hubbard_dynamics_experiment(task.n_sites, TWO_PI * task.g_khz)
    res = rh.exact_rabi_hubbard_fock_dynamics(
        sys_rh,
        t_max=task.t_max,
        n_steps=task.n_steps,
        mode_basis=task.mode_basis,
        mode_cutoffs=task.mode_cutoffs,
        krylov_m=28,
        compute_entanglement=task.compute_entanglement,
    )
    times_us = np.asarray(res.times) * 1e3
    sz = np.asarray(res.sigma_z)
    nloc = np.asarray(res.n_local)
    ncol = np.asarray(res.n_collective)
    energy = np.asarray(res.energy)
    tail = np.asarray(res.cutoff_tail)
    ent = (
        np.asarray(res.entanglement_bits)
        if res.entanglement_bits is not None
        else None
    )
    N = task.n_sites
    mid = N // 2 - 1 if N >= 2 else 0
    rows: list[dict[str, Any]] = []
    for k in range(times_us.size):
        row: dict[str, Any] = {
            "n_sites": N,
            "g_khz": float(task.g_khz),
            "mode_basis": task.mode_basis,
            "t_us": float(times_us[k]),
            "sz_edge": float(sz[k, 0]),
            "sz_mid": float(sz[k, mid]),
            "n_loc_edge": float(nloc[k, 0]),
            "n_loc_mid": float(nloc[k, mid]),
            "S_bits": None if ent is None else float(ent[k]),
            "energy": float(energy[k]),
            "cutoff_tail": float(tail[k]),
        }
        for m in range(N):
            row[f"n_col_{m}"] = float(ncol[k, m])
        rows.append(row)
    return {
        "rows": rows,
        "dim": int(res.space.dim),
        "max_tail": float(np.max(tail)),
        "max_dE": float(np.max(np.abs(energy - energy[0]))),
        "wall_s": time.perf_counter() - t0,
    }


def _run_hp(task: HolsteinPrimakoffTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    sys_rh = rh.rabi_hubbard_dynamics_experiment(task.n_sites, TWO_PI * task.g_khz)
    times = np.linspace(0.0, task.t_max, task.n_steps + 1)
    res = rh.holstein_primakoff_dynamics(sys_rh, times)
    sz = np.asarray(res.sigma_z)
    nloc = np.asarray(res.n_local)
    N = task.n_sites
    mid = N // 2 - 1
    rows: list[dict[str, Any]] = []
    for k in range(times.size):
        rows.append(
            {
                "n_sites": N,
                "g_khz": float(task.g_khz),
                "t_us": float(times[k] * 1e3),
                "sz_edge": float(sz[k, 0]),
                "sz_mid": float(sz[k, mid]),
                "n_loc_edge": float(nloc[k, 0]),
                "n_loc_mid": float(nloc[k, mid]),
                "max_real_eig": float(res.max_real_eig),
                "unstable": int(res.unstable),
            }
        )
    return {
        "rows": rows,
        "max_real_eig": float(res.max_real_eig),
        "unstable": bool(res.unstable),
        "wall_s": time.perf_counter() - t0,
    }


def _run_uniform_qpt(task: UniformQPTChainTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    N = task.n_sites
    u = rh.rabi_hubbard_uniform_chain(N, 0.0)
    gc = u.g_c_mf
    scale = float(N) ** (2.0 * BETA_OVER_NU)
    mid_l, mid_r = N // 2 - 1, N // 2
    q_l1, q_r1 = max(0, N // 4 - 1), min(N - 1, 3 * N // 4 - 1)
    q_l2, q_r2 = N // 4, min(N - 1, 3 * N // 4)
    rows: list[dict[str, Any]] = []
    prev_sym = None
    for ratio in task.g_ratios:
        sys_rh = u.with_g(ratio * gc)
        if task.z2_symmetric:
            st = solve_spin_boson_ngsmps_ground(
                sys_rh,
                max_bond=task.max_bond,
                z2_symmetric=True,
                init_state=prev_sym,
                tol=1e-7,
            )
            prev_sym = st
            obs = spin_boson_observables(st, sys_rh)
            ov = 1.0
        else:
            st = solve_spin_boson_ngsmps_ground(
                sys_rh,
                max_bond=task.max_bond,
                z2_symmetric=False,
                multi_start=True,
                tol=1e-7,
            )
            obs, ov = z2_projected_observables(st, sys_rh)
        c_center = float(abs(obs.corr_xx[mid_l, mid_r]))
        c_half = 0.5 * (
            float(abs(obs.corr_xx[q_l1, q_r1])) + float(abs(obs.corr_xx[q_l2, q_r2]))
        )
        rows.append(
            {
                "n_sites": N,
                "branch": "z2_sym" if task.z2_symmetric else "proj",
                "g_over_gc": float(ratio),
                "g_khz": float(ratio * gc / TWO_PI),
                "gc_mf_khz": float(gc / TWO_PI),
                "energy": float(obs.energy),
                "sz_mean": float(np.mean(np.asarray(obs.sigma_z))),
                "C_center": c_center,
                "C_center_scaled": c_center * scale,
                "C_half": c_half,
                "C_half_scaled": c_half * scale,
                "n_col0": float(obs.n_collective[0]),
                "parity_overlap": float(ov),
            }
        )
    return {"rows": rows, "wall_s": time.perf_counter() - t0}


def _run_qpt_exp_n10(task: CalibratedQPTN10Task) -> dict[str, Any]:
    t0 = time.perf_counter()
    base = rh.rabi_hubbard_qpt_experiment(10, 0.0, trap_shift_khz=task.trap_shift_khz)
    gc = base.g_c_mf
    # Exact Fig. 2(a-e) 0-based ion pairs for N=10
    pairs = ((4, 5), (3, 5), (3, 6), (2, 6), (2, 7))
    rows: list[dict[str, Any]] = []
    for g_khz in task.g_khz_grid:
        sys_rh = base.with_g(TWO_PI * g_khz)
        st = solve_spin_boson_ngsmps_ground(
            sys_rh,
            max_bond=task.max_bond,
            z2_symmetric=False,
            multi_start=True,
            tol=1e-7,
        )
        obs, ov = z2_projected_observables(st, sys_rh)
        row: dict[str, Any] = {
            "trap_shift_khz": float(task.trap_shift_khz),
            "g_khz": float(g_khz),
            "g_over_gc": float((TWO_PI * g_khz) / gc),
            "gc_mf_khz": float(gc / TWO_PI),
            "energy": float(obs.energy),
            "sz_mean": float(np.mean(np.asarray(obs.sigma_z))),
            "parity_overlap": float(ov),
        }
        for dist_idx, (i, j) in enumerate(pairs, start=1):
            row[f"C_d{dist_idx}"] = float(abs(obs.corr_xx[i, j]))
        rows.append(row)
    return {"rows": rows, "wall_s": time.perf_counter() - t0}


def _run_qpt_exp_size(task: CalibratedQPTSizeTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    N = task.n_sites
    base = rh.rabi_hubbard_qpt_experiment(N, 0.0)
    gc = base.g_c_mf
    scale = float(N) ** (2.0 * BETA_OVER_NU)
    mid_l, mid_r = N // 2 - 1, N // 2
    rows: list[dict[str, Any]] = []
    for ratio in task.g_ratios:
        sys_rh = base.with_g(ratio * gc)
        st = solve_spin_boson_ngsmps_ground(
            sys_rh,
            max_bond=task.max_bond,
            z2_symmetric=False,
            multi_start=True,
            tol=1e-7,
        )
        obs, ov = z2_projected_observables(st, sys_rh)
        c_mid = float(abs(obs.corr_xx[mid_l, mid_r]))
        rows.append(
            {
                "n_sites": N,
                "g_over_gc": float(ratio),
                "g_khz": float(ratio * gc / TWO_PI),
                "gc_mf_khz": float(gc / TWO_PI),
                "energy": float(obs.energy),
                "sz_mean": float(np.mean(np.asarray(obs.sigma_z))),
                "C_center": c_mid,
                "C_center_scaled": c_mid * scale,
                "n_col0": float(obs.n_collective[0]),
                "parity_overlap": float(ov),
            }
        )
    return {"rows": rows, "wall_s": time.perf_counter() - t0}


def _run_td_ngsmps(task: TDNGSMPSDynamicsTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    sys_rh = rh.rabi_hubbard_dynamics_experiment(task.n_sites, TWO_PI * task.g_khz)
    res = evolve_spin_boson_td_ngsmps(
        sys_rh,
        t_max=task.t_max,
        n_steps=task.n_steps,
        max_bond=task.max_bond,
        boson_substeps=task.boson_substeps,
        integrator=task.integrator,
        mpo_cutoff=task.mpo_cutoff,
        tdvp_cutoff=task.tdvp_cutoff,
        z2_symmetric=True,
    )
    times_us = np.asarray(res.times) * 1e3
    sz = np.asarray(res.sigma_z)
    nloc = np.asarray(res.n_local)
    ncol = np.asarray(res.n_collective)
    energy = np.asarray(res.energy)
    ent = np.asarray(res.spin_entropy_bits)
    chi = np.asarray(res.max_bond)
    pur = np.asarray(res.purity_defect)

    N = task.n_sites
    mid = N // 2 - 1 if N >= 2 else 0
    rows: list[dict[str, Any]] = []
    col_rows: list[dict[str, Any]] = []
    for k in range(times_us.size):
        row: dict[str, Any] = {
            "n_sites": N,
            "g_khz": float(task.g_khz),
            "max_bond_cap": int(task.max_bond),
            "t_us": float(times_us[k]),
            "sz_edge": float(sz[k, 0]),
            "sz_mid": float(sz[k, mid]),
            "sz_mean": float(np.mean(sz[k])),
            "n_loc_edge": float(nloc[k, 0]),
            "n_loc_mid": float(nloc[k, mid]),
            "n_loc_mean": float(np.mean(nloc[k])),
            "n_tot": float(np.sum(nloc[k])),
            "S_spin_bits": float(ent[k]),
            "chi_mps": int(chi[k]),
            "energy": float(energy[k]),
            "purity_defect": float(pur[k]),
        }
        if N <= 4:
            for m in range(N):
                row[f"n_col_{m}"] = float(ncol[k, m])
        rows.append(row)
        if N == 16:
            crow: dict[str, Any] = {
                "g_khz": float(task.g_khz),
                "max_bond_cap": int(task.max_bond),
                "t_us": float(times_us[k]),
            }
            for m in range(16):
                crow[f"n_col_{m}"] = float(ncol[k, m])
            col_rows.append(crow)

    return {
        "rows": rows,
        "col_rows": col_rows,
        "max_dE": float(np.max(np.abs(energy - energy[0]))),
        "max_pur": float(np.max(pur)),
        "max_chi": int(np.max(chi)),
        "max_n_col": [float(v) for v in np.max(ncol, axis=0)],
        "wall_s": time.perf_counter() - t0,
    }


def _execute_task(cfg: TaskConfig) -> dict[str, Any]:
    with jax.enable_x64():
        t = cfg.task
        if isinstance(t, ExactQPTCheckTask):
            return _run_exact_qpt(t)
        if isinstance(t, ExactDynamicsTask):
            return _run_exact_dynamics(t)
        if isinstance(t, HolsteinPrimakoffTask):
            return _run_hp(t)
        if isinstance(t, UniformQPTChainTask):
            return _run_uniform_qpt(t)
        if isinstance(t, CalibratedQPTN10Task):
            return _run_qpt_exp_n10(t)
        if isinstance(t, CalibratedQPTSizeTask):
            return _run_qpt_exp_size(t)
        if isinstance(t, TDNGSMPSDynamicsTask):
            return _run_td_ngsmps(t)
        raise TypeError(f"Unsupported task type {type(t).__name__}.")


# ---------------------------------------------------------------------------
# Publication Figure Rendering (PDF + 220-DPI WebP)
# ---------------------------------------------------------------------------


def _save_pdf_and_webp(fig: Any, pdf_name: str, webp_name: str) -> None:
    import matplotlib.pyplot as plt
    from docs.scripts.render_figure import render_figure_to_webp

    pdf_path = BENCH_DIR / pdf_name
    webp_path = ASSETS_DIR / webp_name
    plotting.savepdf(fig, pdf_path)
    plt.close(fig)
    render_figure_to_webp(pdf_path, webp_path, dpi=220, max_width=1500)
    print(f"  saved {pdf_path.name} + {webp_path.relative_to(REPO_ROOT)}", flush=True)


def plot_all_figures() -> None:
    """Render all 3 publication PDFs and 220-DPI gallery WebPs from saved CSVs."""
    import matplotlib.pyplot as plt

    # ------------------------------------------------------------------
    # Figure 1: Equilibrium QPT Scaling Collapse (Fig. S6) & Calibrated Fig. 2(a-f)
    # ------------------------------------------------------------------
    unif_rows = _read_csv(BENCH_DIR / "qpt_uniform_scaling.csv", str_cols={"branch"})
    n10_rows = _read_csv(BENCH_DIR / "qpt_exp_n10_pairs.csv")
    size_rows = _read_csv(BENCH_DIR / "qpt_exp_sizes.csv")

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2))
        ax_a, ax_b, ax_c, ax_d = axes.ravel()

        # (a) Fig. S6(b, e) critical crossing zoom on smooth Z2-symmetric branch
        sizes_u = sorted({int(r["n_sites"]) for r in unif_rows if r["branch"] == "z2_sym"})
        colors_u = [plotting.GRAY, plotting.BLUE, plotting.TEAL, plotting.GOLD, plotting.RUST]
        markers_u = ["o", "s", "^", "D", "v"]
        for idx, N in enumerate(sizes_u):
            sub = [
                r
                for r in unif_rows
                if r["branch"] == "z2_sym"
                and int(r["n_sites"]) == N
                and 0.995 <= r["g_over_gc"] <= 1.065
            ]
            sub.sort(key=lambda r: r["g_over_gc"])
            xs = [r["g_over_gc"] for r in sub]
            ys = [r["C_center_scaled"] for r in sub]
            ax_a.semilogy(
                xs,
                ys,
                f"{markers_u[idx % len(markers_u)]}-",
                color=colors_u[idx % len(colors_u)],
                ms=3.8,
                lw=1.25,
                label=rf"$N={N}$",
            )
        ax_a.axvline(1.038, color=plotting.INK, ls="--", lw=0.95, alpha=0.8)
        ax_a.text(
            1.0395,
            0.048,
            r"$g_c / g_c^{\mathrm{mf}} \approx 1.038$",
            fontsize=7.8,
            color=plotting.INK,
        )
        ax_a.set_xlabel(r"$g / g_c^{\mathrm{mf}}$")
        ax_a.set_ylabel(r"$|C_{\mathrm{center}}|\,N^{2\beta/\nu}$")
        ax_a.set_title(r"(a) Uniform chain crossing ($\beta=1/8,\; \nu=1$; Fig. S6e)")
        ax_a.set_xlim(0.998, 1.062)
        ax_a.legend(loc="upper left", ncol=2, fontsize=7.4, columnspacing=0.9)

        # (b) Fig. S6(c) scaling collapse across N=4..20 vs N^{1/nu}(g - g_c)/g_c^mf
        gc_ratio = 1.038
        for idx, N in enumerate(sizes_u):
            sub = [r for r in unif_rows if r["branch"] == "z2_sym" and int(r["n_sites"]) == N]
            sub.sort(key=lambda r: r["g_over_gc"])
            xs = [N * (r["g_over_gc"] - gc_ratio) for r in sub]
            ys = [max(r["C_half_scaled"], 1e-6) for r in sub]
            ax_b.semilogy(
                xs,
                ys,
                f"{markers_u[idx % len(markers_u)]}-",
                color=colors_u[idx % len(colors_u)],
                ms=3.3,
                lw=1.15,
                label=rf"$N={N}$",
            )
        ax_b.axvline(0.0, color=plotting.INK, ls="--", lw=0.85, alpha=0.75)
        ax_b.set_xlim(-6.0, 5.0)
        ax_b.set_ylim(1e-4, 2.5)
        ax_b.set_xlabel(r"$N^{1/\nu}(g - g_c) / g_c^{\mathrm{mf}}$")
        ax_b.set_ylabel(r"$|C_{N/4,\,3N/4}|\,N^{2\beta/\nu}$")
        ax_b.set_title(r"(b) Half-chain scaling collapse (Fig. S6c)")
        ax_b.legend(loc="lower right", ncol=2, fontsize=7.4, columnspacing=0.9)

        # (c) Fig. 2(a-e) calibrated N=10 correlations across distances d=1..5 with ±300 Hz drift band
        nom = sorted(
            [r for r in n10_rows if abs(r["trap_shift_khz"]) < 1e-9],
            key=lambda r: r["g_khz"],
        )
        lo = sorted(
            [r for r in n10_rows if r["trap_shift_khz"] < -0.1],
            key=lambda r: r["g_khz"],
        )
        hi = sorted(
            [r for r in n10_rows if r["trap_shift_khz"] > 0.1],
            key=lambda r: r["g_khz"],
        )
        gx = np.array([r["g_khz"] for r in nom])
        gc10 = nom[0]["gc_mf_khz"]
        pair_meta = [
            ("C_d1", r"$(5,6),\; d=1$", plotting.BLUE),
            ("C_d2", r"$(4,6),\; d=2$", plotting.TEAL),
            ("C_d3", r"$(4,7),\; d=3$", plotting.GOLD),
            ("C_d4", r"$(3,7),\; d=4$", plotting.PLUM),
            ("C_d5", r"$(3,8),\; d=5$", plotting.RUST),
        ]
        for key, lbl, col in pair_meta:
            y_nom = np.array([r[key] for r in nom])
            y_lo = np.array([r[key] for r in lo])
            y_hi = np.array([r[key] for r in hi])
            ax_c.fill_between(
                gx,
                np.minimum(y_lo, y_hi),
                np.maximum(y_lo, y_hi),
                color=col,
                alpha=0.14,
                lw=0.0,
            )
            ax_c.plot(gx, y_nom, "-", color=col, lw=1.35, label=lbl)
        ax_c.axvline(1.03 * gc10, color=plotting.RUST, ls="--", lw=1.0)
        ax_c.text(
            1.03 * gc10 - 0.12,
            0.62,
            r"$1.03\,g_c^{\mathrm{mf}}$",
            ha="right",
            fontsize=7.6,
            color=plotting.RUST,
        )
        ax_c.set_xlim(0.4, 6.0)
        ax_c.set_ylim(-0.02, 0.72)
        ax_c.set_xlabel(r"$g / 2\pi$ [kHz]")
        ax_c.set_ylabel(r"$|C_{ij}|$")
        ax_c.set_title(r"(c) Calibrated $N=10$ pairs ($\pm 300\,\mathrm{Hz}$ band; Fig. 2a–e)")
        ax_c.legend(loc="upper left", fontsize=7.3)

        # (d) Fig. 2(f) calibrated N=2, 6, 10, 14, 16 scaled NN correlation & magnetization inset
        sizes_exp = sorted({int(r["n_sites"]) for r in size_rows})
        cols_exp = [plotting.RUST, plotting.GOLD, plotting.BLUE, plotting.INK, plotting.PLUM]
        for idx, N in enumerate(sizes_exp):
            sub = sorted(
                [r for r in size_rows if int(r["n_sites"]) == N],
                key=lambda r: r["g_over_gc"],
            )
            xs = [r["g_over_gc"] for r in sub]
            ys = [r["C_center_scaled"] for r in sub]
            ax_d.plot(
                xs,
                ys,
                "-",
                color=cols_exp[idx % len(cols_exp)],
                lw=1.35,
                label=rf"$N={N}$",
            )
        ax_d.axvline(1.03, color=plotting.GRAY, ls="--", lw=0.9)
        ax_d.set_xlim(0.2, 1.42)
        ax_d.set_ylim(-0.03, 1.50)
        ax_d.set_xlabel(r"$g / g_c^{\mathrm{mf}}$")
        ax_d.set_ylabel(r"$|C_{\mathrm{center}}|\,N^{2\beta/\nu}$")
        ax_d.set_title(r"(d) Calibrated $N=2\text{–}16$ transition (Fig. 2f)")
        ax_d.legend(loc="upper left", ncol=2, fontsize=7.2, columnspacing=0.8)

        # Inset: average magnetization <sigma_z> across N=2..16 (Fig. S4 equilibrium curve)
        ax_in = ax_d.inset_axes([0.16, 0.17, 0.42, 0.44])
        ax_in.set_facecolor("white")
        for idx, N in enumerate(sizes_exp):
            sub = sorted(
                [r for r in size_rows if int(r["n_sites"]) == N],
                key=lambda r: r["g_over_gc"],
            )
            ax_in.plot(
                [r["g_over_gc"] for r in sub],
                [r["sz_mean"] for r in sub],
                "-",
                color=cols_exp[idx % len(cols_exp)],
                lw=1.0,
            )
        ax_in.axvline(1.03, color=plotting.GRAY, ls="--", lw=0.7)
        ax_in.set_xlim(0.4, 1.4)
        ax_in.set_ylim(-1.05, -0.35)
        ax_in.set_ylabel(r"$\langle\overline{\sigma_z}\rangle$", fontsize=7.0, labelpad=1.0)
        ax_in.set_xlabel(r"$g / g_c^{\mathrm{mf}}$", fontsize=7.0, labelpad=1.0)
        ax_in.tick_params(labelsize=6.6)

        _save_pdf_and_webp(fig, "fig1_qpt_scaling.pdf", "repro_fig1_qpt_scaling.webp")

    # ------------------------------------------------------------------
    # Figure 2: Real-Time Dynamics for N=2, N=4 (vs exact Fock) & N=16 (Fig. 3)
    # ------------------------------------------------------------------
    ex2_rows = _read_csv(BENCH_DIR / "exact_dynamics_n2.csv", str_cols={"mode_basis"})
    ex4_rows = _read_csv(BENCH_DIR / "exact_dynamics_n4.csv", str_cols={"mode_basis"})
    td2_rows = _read_csv(BENCH_DIR / "td_ngsmps_n2.csv")
    td4_rows = _read_csv(BENCH_DIR / "td_ngsmps_n4.csv")
    td16_rows = _read_csv(BENCH_DIR / "td_ngsmps_n16.csv")

    with plotting.style():
        fig, axes = plt.subplots(3, 3, figsize=(11.2, 8.6))
        (a0, a1, a2), (b0, b1, b2), (c0, c1, c2) = axes

        # Row 1: N = 2 (g = 2 kHz red/rust, g = 7 kHz blue) — Fig. 3(a-c)
        for g_val, col, lbl in ((2.0, plotting.RUST, r"$g=2\,\mathrm{kHz}$"), (7.0, plotting.BLUE, r"$g=7\,\mathrm{kHz}$")):
            ex = [r for r in ex2_rows if abs(r["g_khz"] - g_val) < 0.05]
            td = [r for r in td2_rows if abs(r["g_khz"] - g_val) < 0.05]
            t_ex = [r["t_us"] for r in ex]
            t_td = [r["t_us"] for r in td]
            a0.plot(t_ex, [r["sz_edge"] for r in ex], "-", color=col, lw=1.35, label=f"Fock {lbl}")
            a0.plot(t_td, [r["sz_edge"] for r in td], "--", color=col, lw=1.15, alpha=0.9, label=f"TD-NGSMPS {lbl}")
            a1.plot(t_ex, [r["S_bits"] for r in ex], "-", color=col, lw=1.3, label=lbl)
            a2.plot(t_ex, [r["n_loc_edge"] for r in ex], "-", color=col, lw=1.35, label=f"Fock {lbl}")
            a2.plot(t_td, [r["n_loc_edge"] for r in td], "--", color=col, lw=1.15, alpha=0.9)
        a0.set_ylim(-1.08, 1.10)
        a0.set_ylabel(r"$\langle\sigma_z^1\rangle$")
        a0.set_title(r"(a) $N=2$ spin dynamics (Fig. 3a)")
        a0.legend(
            loc="lower center",
            fontsize=6.4,
            ncol=2,
            columnspacing=0.6,
            handlelength=1.4,
            frameon=True,
            framealpha=0.88,
            edgecolor="none",
        )
        a1.axhline(1.0, color=plotting.GRAY, ls=":", lw=0.85)
        a1.set_ylim(-0.05, 1.78)
        a1.set_ylabel(r"$S(t)$ [bits]")
        a1.set_title(r"(b) $N=2$ exact entropy $S > N/2$ (Fig. 3b)")
        a1.legend(loc="upper right", ncol=2, fontsize=7.0, columnspacing=0.8)
        a2.set_ylim(-0.01, 0.285)
        a2.set_ylabel(r"$\langle a_1^\dagger a_1\rangle$")
        a2.set_title(r"(c) $N=2$ local phonon number (Fig. 3c)")
        a2.legend(loc="upper right", ncol=2, fontsize=6.8, columnspacing=0.8)

        # Row 2: N = 4 (g = 1 kHz rust, g = 6 kHz blue) — Fig. 3(d, e, g)
        for g_val, col, lbl in ((1.0, plotting.RUST, r"$g=1\,\mathrm{kHz}$"), (6.0, plotting.BLUE, r"$g=6\,\mathrm{kHz}$")):
            ex_c = [r for r in ex4_rows if abs(r["g_khz"] - g_val) < 0.05 and r["mode_basis"] == "collective"]
            td = [r for r in td4_rows if abs(r["g_khz"] - g_val) < 0.05]
            t_ex = [r["t_us"] for r in ex_c]
            t_td = [r["t_us"] for r in td]
            b0.plot(t_ex, [r["sz_edge"] for r in ex_c], "-", color=col, lw=1.35, label=f"Fock {lbl}")
            b0.plot(t_td, [r["sz_edge"] for r in td], "--", color=col, lw=1.15, alpha=0.9, label=f"TD-NGSMPS {lbl}")
            b1.plot(t_ex, [r["sz_mid"] for r in ex_c], "-", color=col, lw=1.35, label=f"Fock {lbl}")
            b1.plot(t_td, [r["sz_mid"] for r in td], "--", color=col, lw=1.15, alpha=0.9)
            b2.plot(t_ex, [r["n_loc_edge"] for r in ex_c], "-", color=col, lw=1.3, label=f"Fock edge {lbl}" if g_val > 2 else None)
            b2.plot(t_td, [r["n_loc_edge"] for r in td], "--", color=col, lw=1.15, label="TD-NGSMPS edge" if g_val > 2 else None)
            if g_val > 2.0:
                b2.plot(t_ex, [r["n_loc_mid"] for r in ex_c], ":", color=plotting.TEAL, lw=1.25, label=r"Fock center")
                b2.plot(t_td, [r["n_loc_mid"] for r in td], "-.", color=plotting.TEAL, lw=1.05, label=r"TD-NGSMPS center")
        b0.set_ylim(-0.46, 1.10)
        b0.set_ylabel(r"$\langle\sigma_z^{\mathrm{edge}}\rangle$")
        b0.set_title(r"(d) $N=4$ edge spin $i=1$ (Fig. 3d)")
        b0.legend(loc="lower right", fontsize=6.5, ncol=2, columnspacing=0.6, handlelength=1.4)
        b1.set_ylim(-0.46, 1.10)
        b1.set_ylabel(r"$\langle\sigma_z^{\mathrm{center}}\rangle$")
        b1.set_title(r"(e) $N=4$ central spin $i=2$ (Fig. 3e)")
        b2.set_ylabel(r"$\langle a_i^\dagger a_i\rangle$")
        b2.set_title(r"(f) $N=4$ local phonons (Fig. 3g)")
        b2.legend(loc="upper left", fontsize=6.8)

        # Row 3: N = 16 unbounded-phonon TD-NGSMPS predictions — Fig. 3(h, i) + spin entropy & phonons
        for g_val, col, lbl in ((1.0, plotting.RUST, r"$g=1\,\mathrm{kHz}$"), (6.0, plotting.BLUE, r"$g=6\,\mathrm{kHz}$")):
            td = [r for r in td16_rows if abs(r["g_khz"] - g_val) < 0.05]
            t_td = [r["t_us"] for r in td]
            c0.plot(t_td, [r["sz_edge"] for r in td], "-", color=col, lw=1.4, label=lbl)
            c1.plot(t_td, [r["sz_mid"] for r in td], "-", color=col, lw=1.4, label=lbl)
            c2.plot(t_td, [r["S_spin_bits"] for r in td], "-", color=col, lw=1.35, label=rf"$S_{{\mathrm{{spin}}}}$ ({lbl})")
        c0.set_ylim(-0.25, 1.08)
        c0.set_ylabel(r"$\langle\sigma_z^{1}\rangle$")
        c0.set_title(r"(g) $N=16$ edge spin prediction (Fig. 3h)")
        c0.legend(loc="lower left", fontsize=7.4)
        c1.set_ylim(-0.25, 1.08)
        c1.set_ylabel(r"$\langle\sigma_z^{8}\rangle$")
        c1.set_title(r"(h) $N=16$ central spin prediction (Fig. 3i)")
        c1.legend(loc="center right", fontsize=7.4)
        c2.set_ylim(-0.15, 5.75)
        c2.set_ylabel(r"$S_{\mathrm{spin}}(t)$ [bits]")
        c2.set_title(r"(i) $N=16$ spin-MPS entropy & total $\langle N_{\mathrm{ph}}\rangle$")

        td16_6 = [r for r in td16_rows if abs(r["g_khz"] - 6.0) < 0.05]
        c2_r = c2.twinx()
        c2_r.spines["top"].set_visible(False)
        c2_r.spines["right"].set_visible(True)
        c2_r.spines["right"].set_color(plotting.TEAL)
        (l_ph,) = c2_r.plot(
            [r["t_us"] for r in td16_6],
            [r["n_tot"] for r in td16_6],
            "--",
            color=plotting.TEAL,
            lw=1.25,
            label=r"$\sum_i\langle a_i^\dagger a_i\rangle$ ($6\,\mathrm{kHz}$)",
        )
        c2_r.set_ylim(-0.5, 21.0)
        c2_r.set_ylabel(r"Total phonons $\sum_i \langle a_i^\dagger a_i\rangle$", color=plotting.TEAL)
        c2_r.tick_params(axis="y", colors=plotting.TEAL, labelsize=8)
        h_l, lab_l = c2.get_legend_handles_labels()
        c2.legend(
            handles=h_l + [l_ph],
            labels=lab_l + [l_ph.get_label()],
            loc="upper left",
            ncol=2,
            fontsize=6.3,
            columnspacing=0.6,
            handlelength=1.4,
        )

        for ax in axes.ravel():
            ax.set_xlim(0.0, 400.0)
            ax.set_xlabel(r"$t\;[\mu\mathrm{s}]$")

        _save_pdf_and_webp(fig, "fig2_dynamics_n2_n4_n16.pdf", "repro_fig2_dynamics_n2_n4_n16.webp")

    # ------------------------------------------------------------------
    # Figure 3: Holstein–Primakoff Breakdown (Fig. S8) & Collective Phonons (Fig. S7 + N=16)
    # ------------------------------------------------------------------
    hp_rows = _read_csv(BENCH_DIR / "hp_dynamics_n4_n16.csv")
    n16_col_rows = _read_csv(BENCH_DIR / "td_ngsmps_n16_collective.csv")

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.2))
        ax_a, ax_b, ax_c, ax_d = axes.ravel()

        # (a) Fig. S8(a): N=4 weak coupling g=1 kHz — Exact Fock vs TD-NGSMPS vs HP
        ex4_1 = [r for r in ex4_rows if abs(r["g_khz"] - 1.0) < 0.05 and r["mode_basis"] == "collective"]
        td4_1 = [r for r in td4_rows if abs(r["g_khz"] - 1.0) < 0.05]
        hp4_1 = [r for r in hp_rows if int(r["n_sites"]) == 4 and abs(r["g_khz"] - 1.0) < 0.05]
        ax_a.plot([r["t_us"] for r in ex4_1], [r["sz_edge"] for r in ex4_1], "-", color=plotting.BLUE, lw=1.45, label=r"Fock edge")
        ax_a.plot([r["t_us"] for r in td4_1], [r["sz_edge"] for r in td4_1], ":", color=plotting.INK, lw=1.25, label=r"TD-NGSMPS edge")
        ax_a.plot([r["t_us"] for r in hp4_1], [r["sz_edge"] for r in hp4_1], "--", color=plotting.BLUE, lw=1.05, alpha=0.85, label=r"HP edge")
        ax_a.plot([r["t_us"] for r in ex4_1], [r["sz_mid"] for r in ex4_1], "-", color=plotting.RUST, lw=1.45, label=r"Fock center")
        ax_a.plot([r["t_us"] for r in td4_1], [r["sz_mid"] for r in td4_1], "-.", color=plotting.GOLD, lw=1.10, label=r"TD-NGSMPS center")
        ax_a.plot([r["t_us"] for r in hp4_1], [r["sz_mid"] for r in hp4_1], "--", color=plotting.RUST, lw=1.05, alpha=0.85, label=r"HP center")
        ax_a.set_xlim(0.0, 400.0)
        ax_a.set_ylim(0.885, 1.007)
        ax_a.set_xlabel(r"$t\;[\mu\mathrm{s}]$")
        ax_a.set_ylabel(r"$\langle\sigma_z^i\rangle$")
        ax_a.set_title(r"(a) $N=4$ weak coupling $g=1\,\mathrm{kHz}$ (Fig. S8a)")
        ax_a.legend(loc="lower right", fontsize=6.8, ncol=2, columnspacing=0.7)

        # (b) Fig. S8(b): N=4 strong coupling g=6 kHz — HP parametric blowup vs Fock & TD-NGSMPS
        ex4_6 = [r for r in ex4_rows if abs(r["g_khz"] - 6.0) < 0.05 and r["mode_basis"] == "collective" and r["t_us"] <= 100.5]
        td4_6 = [r for r in td4_rows if abs(r["g_khz"] - 6.0) < 0.05 and r["t_us"] <= 100.5]
        hp4_6 = [r for r in hp_rows if int(r["n_sites"]) == 4 and abs(r["g_khz"] - 6.0) < 0.05 and r["t_us"] <= 34.5]
        ax_b.plot([r["t_us"] for r in ex4_6], [r["sz_edge"] for r in ex4_6], "-", color=plotting.BLUE, lw=1.45, label=r"Fock edge")
        ax_b.plot([r["t_us"] for r in td4_6], [r["sz_edge"] for r in td4_6], ":", color=plotting.INK, lw=1.35, label=r"TD-NGSMPS edge")
        ax_b.plot([r["t_us"] for r in hp4_6], [r["sz_edge"] for r in hp4_6], "--", color=plotting.BLUE, lw=1.15, label=r"HP edge (unstable)")
        ax_b.plot([r["t_us"] for r in ex4_6], [r["sz_mid"] for r in ex4_6], "-", color=plotting.RUST, lw=1.45, label=r"Fock center")
        ax_b.plot([r["t_us"] for r in td4_6], [r["sz_mid"] for r in td4_6], "-.", color=plotting.GOLD, lw=1.15, label=r"TD-NGSMPS center")
        ax_b.plot([r["t_us"] for r in hp4_6], [r["sz_mid"] for r in hp4_6], "--", color=plotting.RUST, lw=1.15, label=r"HP center")
        ax_b.axhline(-1.0, color=plotting.GRAY, ls=":", lw=0.85)
        ax_b.text(44.0, -1.35, r"HP: $\max\mathrm{Re}\,\lambda = 31.3\,\mathrm{ms}^{-1}$", fontsize=7.6, color=plotting.RUST)
        ax_b.set_xlim(0.0, 100.0)
        ax_b.set_ylim(-1.75, 1.28)
        ax_b.set_xlabel(r"$t\;[\mu\mathrm{s}]$")
        ax_b.set_ylabel(r"$\langle\sigma_z^i\rangle$")
        ax_b.set_title(r"(b) $N=4$ strong coupling $g=6\,\mathrm{kHz}$ (Fig. S8b)")
        ax_b.legend(loc="upper right", fontsize=6.8, ncol=2, columnspacing=0.6)

        # (c) Fig. S7: N=4 collective phonon modes n_k(t) (Fock vs TD-NGSMPS)
        ex4_full = [r for r in ex4_rows if abs(r["g_khz"] - 6.0) < 0.05 and r["mode_basis"] == "collective"]
        td4_full = [r for r in td4_rows if abs(r["g_khz"] - 6.0) < 0.05]
        s4_ref = rh.rabi_hubbard_dynamics_experiment(4, TWO_PI * 6.0)
        dk4 = np.asarray(s4_ref.delta_k_khz)
        mode_cols4 = [plotting.BLUE, plotting.RUST, plotting.TEAL, plotting.GOLD]
        for k in range(4):
            lbl = rf"$k={k}$ ($\delta_k={dk4[k]:+.1f}\,\mathrm{{kHz}}$)"
            ax_c.plot([r["t_us"] for r in ex4_full], [r[f"n_col_{k}"] for r in ex4_full], "-", color=mode_cols4[k], lw=1.4, label=lbl)
            ax_c.plot([r["t_us"] for r in td4_full], [r[f"n_col_{k}"] for r in td4_full], "--", color=mode_cols4[k], lw=1.1, alpha=0.85)
        ax_c.set_xlim(0.0, 400.0)
        ax_c.set_ylim(-0.3, 9.2)
        ax_c.set_xlabel(r"$t\;[\mu\mathrm{s}]$")
        ax_c.set_ylabel(r"$\langle b_k^\dagger b_k\rangle$")
        ax_c.set_title(r"(c) $N=4$ collective modes: Fock vs TD-NGSMPS (Fig. S7)")
        ax_c.legend(loc="upper left", fontsize=7.0)

        # (d) N=16 collective phonon modes n_k(t) at g=6 kHz (unbounded TD-NGSMPS!)
        n16_6 = [r for r in n16_col_rows if abs(r["g_khz"] - 6.0) < 0.05]
        s16_ref = rh.rabi_hubbard_dynamics_experiment(16, TWO_PI * 6.0)
        dk16 = np.asarray(s16_ref.delta_k_khz)
        t16 = [r["t_us"] for r in n16_6]
        highlight = [
            (5, plotting.RUST, 1.65, rf"$k=5$ ($\delta_5={dk16[5]:+.1f}\,\mathrm{{kHz}}$)"),
            (6, plotting.BLUE, 1.45, rf"$k=6$ ($\delta_6={dk16[6]:+.1f}\,\mathrm{{kHz}}$)"),
            (4, plotting.TEAL, 1.25, rf"$k=4$ ($\delta_4={dk16[4]:+.1f}\,\mathrm{{kHz}}$)"),
            (7, plotting.GOLD, 1.20, rf"$k=7$ ($\delta_7={dk16[7]:+.1f}\,\mathrm{{kHz}}$)"),
        ]
        # Background non-resonant modes in light gray
        hl_set = {m for m, *_ in highlight}
        for k in range(16):
            if k not in hl_set:
                ax_d.plot(t16, [r[f"n_col_{k}"] for r in n16_6], "-", color=plotting.GRAY, lw=0.65, alpha=0.35)
        for k, col, lw_v, lbl in highlight:
            ax_d.plot(t16, [r[f"n_col_{k}"] for r in n16_6], "-", color=col, lw=lw_v, label=lbl)
        ax_d.set_xlim(0.0, 400.0)
        ax_d.set_ylim(-0.4, 12.6)
        ax_d.set_xlabel(r"$t\;[\mu\mathrm{s}]$")
        ax_d.set_ylabel(r"$\langle b_k^\dagger b_k\rangle$")
        ax_d.set_title(r"(d) $N=16$ collective modes ($g=6\,\mathrm{kHz}$, TD-NGSMPS)")
        ax_d.legend(loc="upper left", fontsize=7.0)

        _save_pdf_and_webp(fig, "fig3_hp_and_collective.pdf", "repro_fig3_hp_and_collective.webp")


# ---------------------------------------------------------------------------
# Suite orchestration
# ---------------------------------------------------------------------------


def _run_cached(task: RabiHubbardTask, cfg: SuiteConfig) -> dict[str, Any]:
    tcfg = TaskConfig(task=task, resources=cfg.resources)
    run = cache_or_run(
        tcfg,
        lambda _run: _execute_task(tcfg),
        root=RUNS_ROOT,
        slug=task.slug,
        force=cfg.force,
    )
    return run.metrics


def run_suite(cfg: SuiteConfig) -> None:
    t_start = time.perf_counter()
    do_exact = cfg.suite in ("all", "exact")
    do_qpt = cfg.suite in ("all", "qpt")
    do_dyn = cfg.suite in ("all", "dynamics")
    do_plot = cfg.suite in ("all", "plot")

    if do_exact:
        print("=== Running Suite: exact ===", flush=True)
        qpt_rows: list[dict[str, Any]] = []
        for task in (
            ExactQPTCheckTask(n_sites=2, g_ratios=(0.4, 0.7, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0)),
            ExactQPTCheckTask(n_sites=4, g_ratios=(0.5, 0.8, 1.0, 1.04, 1.2, 1.4)),
        ):
            res = _run_cached(task, cfg)
            qpt_rows.extend(res["rows"])
            print(f"  {task.slug} done ({res['wall_s']:.2f}s)", flush=True)
        _write_csv(BENCH_DIR / "exact_qpt_n2_n4.csv", qpt_rows)

        ex2_rows: list[dict[str, Any]] = []
        for g_khz, cut in ((2.0, 8), (7.0, 12)):
            task = ExactDynamicsTask(
                n_sites=2, g_khz=g_khz, t_max=0.4, n_steps=200,
                mode_basis="local", mode_cutoffs=(cut, cut), compute_entanglement=True,
            )
            res = _run_cached(task, cfg)
            ex2_rows.extend(res["rows"])
            print(f"  {task.slug} done ({res['wall_s']:.2f}s, tail={res['max_tail']:.1e})", flush=True)
        _write_csv(BENCH_DIR / "exact_dynamics_n2.csv", ex2_rows)

        ex4_rows: list[dict[str, Any]] = []
        for g_khz, cuts in ((1.0, (4, 8, 5, 4)), (6.0, (5, 28, 7, 5))):
            task = ExactDynamicsTask(
                n_sites=4, g_khz=g_khz, t_max=0.4, n_steps=200,
                mode_basis="collective", mode_cutoffs=cuts, compute_entanglement=False,
            )
            res = _run_cached(task, cfg)
            ex4_rows.extend(res["rows"])
            print(f"  {task.slug} done ({res['wall_s']:.2f}s, dim={res['dim']}, tail={res['max_tail']:.1e})", flush=True)
        _write_csv(BENCH_DIR / "exact_dynamics_n4.csv", ex4_rows)

        hp_rows: list[dict[str, Any]] = []
        for N in (4, 16):
            for g_khz in (1.0, 6.0):
                task = HolsteinPrimakoffTask(n_sites=N, g_khz=g_khz, t_max=0.4, n_steps=200)
                res = _run_cached(task, cfg)
                hp_rows.extend(res["rows"])
                print(
                    f"  {task.slug} done (max_re={res['max_real_eig']:.3f}, unstable={res['unstable']})",
                    flush=True,
                )
        _write_csv(BENCH_DIR / "hp_dynamics_n4_n16.csv", hp_rows)

    if do_qpt:
        print("=== Running Suite: qpt ===", flush=True)
        unif_rows: list[dict[str, Any]] = []
        for N in (4, 8, 12, 16, 20):
            # Smooth Z2-symmetric branch for exact Fig. S6 crossing & scaling collapse
            t_sym = UniformQPTChainTask(n_sites=N, z2_symmetric=True, max_bond=24)
            res_s = _run_cached(t_sym, cfg)
            unif_rows.extend(res_s["rows"])
            print(f"  {t_sym.slug} done ({res_s['wall_s']:.2f}s)", flush=True)
        _write_csv(BENCH_DIR / "qpt_uniform_scaling.csv", unif_rows)

        n10_rows: list[dict[str, Any]] = []
        for shift in (-0.3, 0.0, +0.3):
            t_n10 = CalibratedQPTN10Task(trap_shift_khz=shift, max_bond=24)
            res = _run_cached(t_n10, cfg)
            n10_rows.extend(res["rows"])
            print(f"  {t_n10.slug} done ({res['wall_s']:.2f}s)", flush=True)
        _write_csv(BENCH_DIR / "qpt_exp_n10_pairs.csv", n10_rows)

        size_rows: list[dict[str, Any]] = []
        for N in (2, 6, 10, 14, 16):
            t_sz = CalibratedQPTSizeTask(n_sites=N, max_bond=24)
            res = _run_cached(t_sz, cfg)
            size_rows.extend(res["rows"])
            print(f"  {t_sz.slug} done ({res['wall_s']:.2f}s)", flush=True)
        _write_csv(BENCH_DIR / "qpt_exp_sizes.csv", size_rows)

    if do_dyn:
        print("=== Running Suite: dynamics ===", flush=True)
        td2_rows: list[dict[str, Any]] = []
        for g_khz in (2.0, 7.0):
            t2 = TDNGSMPSDynamicsTask(
                n_sites=2, g_khz=g_khz, t_max=0.4, n_steps=200,
                max_bond=8, boson_substeps=4, integrator="midpoint", mpo_cutoff=1e-11,
            )
            res = _run_cached(t2, cfg)
            td2_rows.extend(res["rows"])
            print(
                f"  {t2.slug} done ({res['wall_s']:.2f}s, max|dE|={res['max_dE']:.2e}, max_pur={res['max_pur']:.1e})",
                flush=True,
            )
        _write_csv(BENCH_DIR / "td_ngsmps_n2.csv", td2_rows)

        td4_rows: list[dict[str, Any]] = []
        for g_khz in (1.0, 6.0):
            t4 = TDNGSMPSDynamicsTask(
                n_sites=4, g_khz=g_khz, t_max=0.4, n_steps=200,
                max_bond=16, boson_substeps=4, integrator="midpoint", mpo_cutoff=1e-11,
            )
            res = _run_cached(t4, cfg)
            td4_rows.extend(res["rows"])
            print(
                f"  {t4.slug} done ({res['wall_s']:.2f}s, max|dE|={res['max_dE']:.2e}, max_n_col={np.round(res['max_n_col'], 2)})",
                flush=True,
            )
        _write_csv(BENCH_DIR / "td_ngsmps_n4.csv", td4_rows)

        td16_rows: list[dict[str, Any]] = []
        td16_col_rows: list[dict[str, Any]] = []
        for g_khz, mb in ((1.0, 16), (6.0, int(cfg.n16_max_bond))):
            t16 = TDNGSMPSDynamicsTask(
                n_sites=16,
                g_khz=g_khz,
                t_max=0.4,
                n_steps=int(cfg.n16_steps),
                max_bond=mb,
                boson_substeps=4,
                integrator="strang",
                mpo_cutoff=1e-8,
                tdvp_cutoff=1e-9,
            )
            res = _run_cached(t16, cfg)
            td16_rows.extend(res["rows"])
            td16_col_rows.extend(res["col_rows"])
            print(
                f"  {t16.slug} done ({res['wall_s']:.1f}s, max|dE|={res['max_dE']:.2e}, max_chi={res['max_chi']}, max_n_col5={res['max_n_col'][5]:.2f})",
                flush=True,
            )
        _write_csv(BENCH_DIR / "td_ngsmps_n16.csv", td16_rows)
        _write_csv(BENCH_DIR / "td_ngsmps_n16_collective.csv", td16_col_rows)

    if do_plot:
        print("=== Running Suite: plot ===", flush=True)
        with jax.enable_x64():
            plot_all_figures()

    print(f"Finished suite={cfg.suite!r} in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    run_cli(SuiteConfig, run_suite)
