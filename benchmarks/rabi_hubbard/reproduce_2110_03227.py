r"""1-to-1 reproduction of Mei et al., *Experimental Realization of the Rabi–Hubbard Model with Trapped Ions* (`arXiv:2110.03227`, PRL 128, 160504, 2022).

Uses `gaussianx.models.rabi_hubbard` (calibrated $^{171}\mathrm{Yb}^+$ Coulomb
chains, exact `gaussianx.fock` references, and $4N \times 4N$ Holstein–Primakoff
linear dynamics) together with `gaussianx.tn.spin_boson` (`quimb.tensor.DMRG2` +
`tdvp2_step` + conditional-Weyl BosonGaussian NGSMPS and real-time moving-frame
TD-NGSMPS with zero phonon Fock truncation), orchestrated through
`gaussianx.experiment` typed `Config` / `Choice` / `Resources` / `cache_or_run` /
`run_cli`.

Covers all 9 numerical/theoretical figures of `arXiv:2110.03227` (Main Figs. 2–3;
SM Figs. S2, S5–S10) with strict 1-to-1 published-vs-reproduced layout:

- `exact`: $N=2, 4$ exact `gaussianx.fock` vs NGSMPS equilibrium QPT, exact
  real-time dynamics (`Fig. 3(a–g)` & `SM Fig. S9`), and $4N\times 4N$
  Holstein–Primakoff linear benchmark & parametric instability (`SM Fig. S10`).
- `uniform`: Uniform inverse-cube chain finite-size scaling collapse (`SM Fig. S5`,
  $N \in \{2, 4, 6, 8, 10, 12, 16, 20, 24, 30\}$), a bond-dimension check on the
  longest chain and the crossings of consecutive sizes; also run by `qpt` and `supplement`.
- `qpt`: Calibrated experimental QPT
  chains (`Fig. 2(a–f)` & `SM Fig. S6`, $N \in \{2, 6, 10, 14, 16\}$ with
  $\pm 300\,\mathrm{Hz}$ trap-frequency drift bands).
- `dynamics`: Real-time moving-frame TD-NGSMPS for calibrated $N=2, 4$
  (`Fig. 3(a–g)`) and the $N=16$ unbounded-phonon ion chain (`Fig. 3(h–i)`,
  supplying the missing theoretical spin trajectories, collective mode
  populations $\bar{n}_k(t)$, and spin entanglement entropy $S_{\mathrm{spin}}(t)$).
- `supplement`: Additional calculations for the SM figures — `SM Fig. S2`
  ($N=6$ collective phonon mode calibration), `SM Fig. S6`
  $\pm 300\,\mathrm{Hz}$ trap-drift bands for $N=2, 6, 10, 14, 16$, `SM Fig. S7`
  adiabatic forward-and-reverse slow quench ($\langle\overline{\sigma_z}\rangle$
  instantaneous GS + exact $N=2$ Fock ramp), and `Fig. 3(f)` + `SM Fig. S8`
  exact local-basis $N=4$ bipartite entropy $S(t)$ and cutoff convergence
  ($n_{\mathrm{cut}} = 6, 8, 10$ plus a collective-mode truncation over
  $t \in [0, 500]\,\mu\mathrm{s}$).
- `plot`: Render all 9 dedicated 1-to-1 publication PDFs in
  `benchmarks/rabi_hubbard/` and 240-DPI WebPs in
  `docs/assets/benchmarks/mei_2022_rabi_hubbard/` from the saved CSVs.

Run from the repository root::

    python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite exact
    python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite qpt
    python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite dynamics
    python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite supplement
    python benchmarks/rabi_hubbard/reproduce_2110_03227.py --suite plot
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "mei_2022_rabi_hubbard"
RUNS_ROOT = BENCH_DIR / "runs"

from calibrated_chains import rabi_hubbard_dynamics_experiment, rabi_hubbard_qpt_experiment

from gaussianx import dynamics, fock, plotting
from gaussianx.experiment import Choice, Config, Resources, cache_or_run, read_rows, run_cli, write_rows
from gaussianx.models import rabi_hubbard as rh
from gaussianx.observable.spectra import first_downward_zero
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
        ent_tag = "-ent" if self.compute_entanglement else ""
        return (
            f"exact-dyn-N{self.n_sites}-g{self.g_khz:.1f}-{self.mode_basis}"
            f"-{cuts_tag}-t{int(round(self.t_max * 1e3))}{ent_tag}"
        )


class HolsteinPrimakoffTask(RabiHubbardTask):
    """Exact 4N x 4N Holstein–Primakoff dynamics & stability diagnostics (SM Fig. S10)."""

    n_sites: int = 4
    g_khz: float = 1.0
    t_max: float = 0.4
    n_steps: int = 200

    @property
    def slug(self) -> str:
        return f"hp-N{self.n_sites}-g{self.g_khz:.1f}-n{self.n_steps}"


DEFAULT_MAX_ITER = 200  # library default; runs at this cap keep their stored slugs


class UniformQPTChainTask(RabiHubbardTask):
    """Uniform inverse-cube chain scaling scan for SM Fig. S5 (SM Sec. V.B)."""

    n_sites: int = 8
    g_ratios: tuple[float, ...] = (
        0.2, 0.4, 0.6, 0.8, 0.9, 0.96, 1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06,
        1.08, 1.12, 1.20, 1.30, 1.40, 1.50, 1.60,
    )
    z2_symmetric: bool = True
    max_bond: int = 24
    seed: int = 42  # random MPS that starts the first coupling
    max_iter: int = DEFAULT_MAX_ITER  # outer iterations of the alternating DMRG/phonon loop

    @property
    def slug(self) -> str:
        tag = "z2sym" if self.z2_symmetric else "proj"
        cap = "" if self.max_iter == DEFAULT_MAX_ITER else f"-it{self.max_iter}"
        return f"uniform-qpt-N{self.n_sites}-{tag}-chi{self.max_bond}-m{len(self.g_ratios)}-s{self.seed}{cap}"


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
    """Calibrated experimental QPT scan for Fig. 2(f) & SM Fig. S6 (N in {2, 6, 10, 14, 16})."""

    n_sites: int = 10
    g_ratios: tuple[float, ...] = (
        0.2, 0.5, 0.75, 0.90, 0.98, 1.02, 1.05, 1.08, 1.12, 1.16, 1.22, 1.30, 1.40,
    )
    trap_shift_khz: float = 0.0
    max_bond: int = 24

    @property
    def slug(self) -> str:
        return (
            f"qpt-exp-size-N{self.n_sites}-shift{self.trap_shift_khz:+.2f}"
            f"-chi{self.max_bond}-m{len(self.g_ratios)}"
        )


class AdiabaticQuenchGSTask(RabiHubbardTask):
    """Instantaneous ground-state magnetization along SM Fig. S7 forward-reverse ramp."""

    n_sites: int = 2
    g_peak_khz: float = 5.4
    trap_shift_khz: float = 0.0
    n_grid: int = 14
    max_bond: int = 24

    @property
    def slug(self) -> str:
        return (
            f"adiabatic-gs-N{self.n_sites}-gp{self.g_peak_khz:.2f}"
            f"-shift{self.trap_shift_khz:+.2f}-m{self.n_grid}"
        )


class AdiabaticQuenchN2FockTask(RabiHubbardTask):
    """Exact `gaussianx.fock` time-dependent forward-reverse ramp for SM Fig. S7(a) (N=2)."""

    g_peak_khz: float = 5.4
    trap_shift_khz: float = 0.0
    t_total_ms: float = 2.0
    tau_ms: float = 1.0
    n_steps: int = 200
    mode_cutoffs: tuple[int, int] = (48, 8)

    @property
    def slug(self) -> str:
        return (
            f"adiabatic-fock-N2-gp{self.g_peak_khz:.2f}"
            f"-shift{self.trap_shift_khz:+.2f}-n{self.n_steps}"
        )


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


UNIFORM_SIZES = (2, 4, 6, 8, 10, 12, 16, 20, 24, 30)
UNIFORM_SEED_CHECK = 7  # second random start for the sensitivity check of the largest chain
UNIFORM_RERUN_MAX_ITER = 1000  # cap for projected points that stopped at DEFAULT_MAX_ITER
UNIFORM_WINDOW = (0.9, 0.96, 1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.08, 1.12)


class TaskConfig(Config):
    """Single cached experiment configuration for `cache_or_run`."""

    task: RabiHubbardTask
    resources: Resources = Resources()


class SuiteConfig(Config):
    """Top-level CLI configuration for `reproduce_2110_03227.py`."""

    suite: Literal["all", "exact", "qpt", "uniform", "dynamics", "supplement", "plot"] = "all"
    force: bool = False
    uniform_sizes: tuple[int, ...] = UNIFORM_SIZES
    """Uniform-chain sizes to complete at bond dimension 24 (SM Fig. S5)."""
    bond_check: tuple[int, ...] = (32, 48)
    """Larger bond dimensions repeated near the crossing on the largest uniform chain."""
    n16_max_bond: int = 24
    n16_steps: int = 200
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# CSV utilities
# ---------------------------------------------------------------------------


def _read_csv(path: Path) -> list[dict[str, Any]]:
    """Rows of a saved CSV; a column is numeric when every non-empty entry parses (empty -> nan)."""

    def number(v: str) -> float | int:
        if v == "":
            return float("nan")
        return int(v) if v.lstrip("-").isdigit() else float(v)

    rows = read_rows(path)
    numeric = set(rows[0]) if rows else set()
    for row in rows:
        for k in list(numeric):
            try:
                number(row[k])
            except ValueError:
                numeric.discard(k)
    return [{k: number(v) if k in numeric else v for k, v in row.items()} for row in rows]


# ---------------------------------------------------------------------------
# Task runners
# ---------------------------------------------------------------------------


def _run_exact_qpt(task: ExactQPTCheckTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    N = task.n_sites
    base = (
        rabi_hubbard_qpt_experiment(2, 0.0)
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
        ).checked().value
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
                # The archive records the raw pair moment. Only the even
                # variational state is guaranteed to have vanishing one-point means.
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
    sys_rh = rabi_hubbard_dynamics_experiment(task.n_sites, TWO_PI * task.g_khz)
    res = rh.exact_rabi_hubbard_fock_dynamics(
        sys_rh,
        t_max=task.t_max,
        n_steps=task.n_steps,
        mode_basis=task.mode_basis,
        mode_cutoffs=task.mode_cutoffs,
        krylov_m=24 if task.mode_basis == "local" and task.n_sites == 4 else 28,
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
    cuts_tag = "x".join(str(c) for c in task.mode_cutoffs)
    n_cut_local = int(task.mode_cutoffs[0] - 1) if task.mode_basis == "local" else -1
    rows: list[dict[str, Any]] = []
    for k in range(times_us.size):
        row: dict[str, Any] = {
            "n_sites": N,
            "g_khz": float(task.g_khz),
            "mode_basis": task.mode_basis,
            "cutoffs": cuts_tag,
            "n_cut": n_cut_local,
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
    sys_rh = rabi_hubbard_dynamics_experiment(task.n_sites, TWO_PI * task.g_khz)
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
    if N == 2:
        half_pairs = ((0, 1),)
    elif N % 4 == 0:
        half_pairs = ((N // 4 - 1, 3 * N // 4 - 1), (N // 4, 3 * N // 4))
    else:
        # N = 6, 10, ... : exact symmetric half-chain pair separated by N // 2
        d = N // 2
        left = (N - d) // 2
        right = left + d
        mirror_l = N - 1 - right
        mirror_r = N - 1 - left
        half_pairs = ((left, right),) if left == mirror_l else ((left, right), (mirror_l, mirror_r))

    rows: list[dict[str, Any]] = []
    prev_sym = None
    for ratio in task.g_ratios:
        sys_rh = u.with_g(ratio * gc)
        if task.z2_symmetric:
            result = solve_spin_boson_ngsmps_ground(
                sys_rh,
                max_bond=task.max_bond,
                z2_symmetric=True,
                init_state=prev_sym,
                max_iter=task.max_iter,
                tol=1e-7,
                seed=task.seed,
            )
            st = prev_sym = result.value
            obs = spin_boson_observables(st, sys_rh)
            ov = 1.0
        else:
            result = solve_spin_boson_ngsmps_ground(
                sys_rh,
                max_bond=task.max_bond,
                z2_symmetric=False,
                multi_start=True,
                max_iter=task.max_iter,
                tol=1e-7,
                seed=task.seed,
            )
            st = result.value
            obs, ov = z2_projected_observables(st, sys_rh)
        c_center = float(abs(obs.corr_xx[mid_l, mid_r]))
        c_half = float(np.mean([abs(obs.corr_xx[i, j]) for i, j in half_pairs]))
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
                "iterations": int(result.steps),
                "converged": int(bool(result.converged)),
                "residual": float(result.residual),
            }
        )
    return {"rows": rows, "wall_s": time.perf_counter() - t0}


def _run_qpt_exp_n10(task: CalibratedQPTN10Task) -> dict[str, Any]:
    t0 = time.perf_counter()
    base = rabi_hubbard_qpt_experiment(10, 0.0, trap_shift_khz=task.trap_shift_khz)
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
        ).checked().value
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
    base_nom = rabi_hubbard_qpt_experiment(N, 0.0, trap_shift_khz=0.0)
    gc_nom = base_nom.g_c_mf
    base = rabi_hubbard_qpt_experiment(N, 0.0, trap_shift_khz=task.trap_shift_khz)
    scale = float(N) ** (2.0 * BETA_OVER_NU)
    mid_l, mid_r = N // 2 - 1, N // 2
    rows: list[dict[str, Any]] = []
    for ratio in task.g_ratios:
        # Keep physical g identical to nominal g/g_c_mf_nom when computing ±300 Hz trap-shift bands!
        sys_rh = base.with_g(ratio * gc_nom)
        st = solve_spin_boson_ngsmps_ground(
            sys_rh,
            max_bond=task.max_bond,
            z2_symmetric=False,
            multi_start=True,
            tol=1e-7,
        ).checked().value
        obs, ov = z2_projected_observables(st, sys_rh)
        c_mid = float(abs(obs.corr_xx[mid_l, mid_r]))
        rows.append(
            {
                "n_sites": N,
                "trap_shift_khz": float(task.trap_shift_khz),
                "g_over_gc": float(ratio),
                "g_khz": float(ratio * gc_nom / TWO_PI),
                "gc_mf_khz": float(gc_nom / TWO_PI),
                "energy": float(obs.energy),
                "sz_mean": float(np.mean(np.asarray(obs.sigma_z))),
                "C_center": c_mid,
                "C_center_scaled": c_mid * scale,
                "n_col0": float(obs.n_collective[0]),
                "parity_overlap": float(ov),
            }
        )
    return {"rows": rows, "wall_s": time.perf_counter() - t0}


def _run_adiabatic_gs(task: AdiabaticQuenchGSTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    N = task.n_sites
    base = rabi_hubbard_qpt_experiment(N, 0.0, trap_shift_khz=task.trap_shift_khz)
    tau = 1.0
    norm_e = 1.0 - np.exp(-1.0)
    # Sample dense times near the critical region and peak (0..1000 us)
    t_fwd_ms = np.linspace(0.0, 1.0, int(task.n_grid))
    g_khz_grid = task.g_peak_khz * (1.0 - np.exp(-t_fwd_ms / tau)) / norm_e
    rows: list[dict[str, Any]] = []
    for t_ms, g_khz in zip(t_fwd_ms, g_khz_grid, strict=True):
        if g_khz < 1e-9:
            sz_mean = -1.0
            n0 = 0.0
            energy = float(-0.5 * np.sum(np.asarray(base.omega_0)))
        else:
            sys_rh = base.with_g(TWO_PI * float(g_khz))
            st = solve_spin_boson_ngsmps_ground(
                sys_rh,
                max_bond=task.max_bond,
                z2_symmetric=False,
                multi_start=True,
                tol=1e-7,
            ).checked().value
            obs, _ = z2_projected_observables(st, sys_rh)
            sz_mean = float(np.mean(np.asarray(obs.sigma_z)))
            n0 = float(obs.n_collective[0])
            energy = float(obs.energy)
        rows.append(
            {
                "n_sites": N,
                "g_peak_khz": float(task.g_peak_khz),
                "trap_shift_khz": float(task.trap_shift_khz),
                "t_fwd_us": float(t_ms * 1e3),
                "g_khz": float(g_khz),
                "gc_mf_khz": float(base.g_c_mf_khz),
                "sz_mean": sz_mean,
                "n_col0": n0,
                "energy": energy,
            }
        )
    return {"rows": rows, "wall_s": time.perf_counter() - t0}


def _run_adiabatic_n2_fock(task: AdiabaticQuenchN2FockTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    s2_base = rabi_hubbard_qpt_experiment(2, 0.0, trap_shift_khz=task.trap_shift_khz)
    cuts = tuple(int(c) for c in task.mode_cutoffs)
    space, H0_op, _, V_modes = rh.rabi_hubbard_fock_operator(
        s2_base.with_g(0.0), mode_basis="collective", mode_cutoffs=cuts
    )
    _, H1_op, _, _ = rh.rabi_hubbard_fock_operator(
        s2_base.with_g(1.0), mode_basis="collective", mode_cutoffs=cuts
    )
    d_spin, d_bos = 4, cuts[0] * cuts[1]
    psi = jnp.zeros((d_spin, d_bos), dtype=jnp.complex128).at[3, 0].set(1.0).reshape(-1)

    dt_step = float(task.t_total_ms) / int(task.n_steps)
    norm_e = 1.0 - np.exp(-1.0)
    t_half = 0.5 * float(task.t_total_ms)
    g_peak = TWO_PI * float(task.g_peak_khz)

    def g_of_t(t_ms: float) -> float:
        teff = t_ms if t_ms <= t_half else (float(task.t_total_ms) - t_ms)
        return g_peak * (1.0 - np.exp(-teff / float(task.tau_ms))) / norm_e

    H0_mv = H0_op.matvec
    H1_mv = H1_op.matvec

    def step_g(p: jax.Array, g_val: jax.Array) -> jax.Array:
        op = fock.FockOperator(
            space=space,
            matvec=lambda x: H0_mv(x) + g_val * (H1_mv(x) - H0_mv(x)),
            dtype=jnp.complex128,
        )
        p_new = fock.expm_step(op, p, dt_step, imag=True, m=24, dense_threshold=0)
        return p_new / jnp.linalg.norm(p_new)

    def observe(p: jax.Array):
        sz, _, _, _, ncol, tail, _ = rh.rabi_hubbard_fock_observables(p, 2, cuts, V_modes, "collective")
        return jnp.mean(sz), ncol[0], tail

    # Each step holds the coupling at its midpoint time.
    g_mid = np.array([g_of_t((k + 0.5) * dt_step) for k in range(int(task.n_steps))])
    _, (sz_mean, n_col0, tails) = jax.jit(
        lambda p, g: dynamics.record_steps(step_g, p, g[:, None], observe)
    )(psi, jnp.asarray(g_mid))
    rows = [
        {
            "n_sites": 2,
            "g_peak_khz": float(task.g_peak_khz),
            "trap_shift_khz": float(task.trap_shift_khz),
            "t_us": float(k * dt_step * 1e3),
            "g_khz": float(g_of_t(k * dt_step) / TWO_PI),
            "sz_mean": float(sz_mean[k]),
            "n_col0": float(n_col0[k]),
            "cutoff_tail": float(tails[k]),
        }
        for k in range(int(task.n_steps) + 1)
    ]
    max_tail = float(np.max(tails))
    return {"rows": rows, "max_tail": max_tail, "wall_s": time.perf_counter() - t0}


def _run_td_ngsmps(task: TDNGSMPSDynamicsTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    sys_rh = rabi_hubbard_dynamics_experiment(task.n_sites, TWO_PI * task.g_khz)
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
        if isinstance(t, AdiabaticQuenchGSTask):
            return _run_adiabatic_gs(t)
        if isinstance(t, AdiabaticQuenchN2FockTask):
            return _run_adiabatic_n2_fock(t)
        if isinstance(t, TDNGSMPSDynamicsTask):
            return _run_td_ngsmps(t)
        raise TypeError(f"Unsupported task type {type(t).__name__}.")


def _build_mode_calibration_s2() -> list[dict[str, Any]]:
    """Compute theoretical collective x-mode frequencies for SM Fig. S2 (N=6) & QPT N=6."""
    dz_s2 = (5.910, 5.142, 4.983, 5.142, 5.910)
    wx_s2 = 2.47244  # COM peak frequency read from SM Fig. S2(c)
    _, Om_2nd, lab_2nd = rh.calibrated_ion_chain_phonon_matrix(
        dz_s2, wx_s2, 0.0, 0.0, second_order_rwa=True
    )
    _, _, lab_1st = rh.calibrated_ion_chain_phonon_matrix(
        dz_s2, wx_s2, 0.0, 0.0, second_order_rwa=False
    )
    _, V_modes = np.linalg.eigh(np.asarray(Om_2nd))
    s6_qpt = rabi_hubbard_qpt_experiment(6, 0.0)
    rows: list[dict[str, Any]] = []
    for k in range(6):
        rows.append(
            {
                "mode_idx": k,
                "s2_freq_2nd_mhz": float(lab_2nd[k]),
                "s2_freq_1st_mhz": float(lab_1st[k]),
                "s2_rwa_shift_khz": float((lab_2nd[k] - lab_1st[k]) * 1e3),
                "s2_com_weight": float((np.sum(V_modes[:, k]) ** 2) / 6.0),
                "qpt_n6_lab_mhz": float(s6_qpt.lab_modes_mhz[k]),
                "qpt_n6_meas_mhz": float(s6_qpt.measured_modes_mhz[k]),
                "qpt_n6_resid_khz": float(
                    (s6_qpt.lab_modes_mhz[k] - s6_qpt.measured_modes_mhz[k]) * 1e3
                ),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Published figures and supplementary comparisons from the saved trajectories
# ---------------------------------------------------------------------------


def _draw_ion_chain_badge(
    ax: Any,
    n_ions: int,
    highlight: tuple[int, ...],
    *,
    x0: float = 0.14,
    x1: float = 0.62,
    y: float = 0.58,
    ms: float = 5.0,
) -> None:
    """Draw a miniature horizontal ion-chain badge matching published Figs. 2 & 3."""
    xs = np.linspace(x0, x1, n_ions)
    hl = set(highlight)
    for idx, xv in enumerate(xs):
        col = "#2E8B57" if idx in hl else "#9B59B6"
        ax.plot(
            [xv],
            [y],
            "o",
            transform=ax.transAxes,
            color=col,
            ms=ms,
            mec="white",
            mew=0.45,
            zorder=5,
        )


def _save_pdf_and_webp(fig: Any, pdf_name: str, webp_name: str) -> None:
    webp_path = plotting.savefig(
        fig, BENCH_DIR / pdf_name, webp=ASSETS_DIR / webp_name, dpi=240, max_width=1500, close=True
    )
    print(f"  saved {pdf_name} + {webp_path.relative_to(REPO_ROOT)}", flush=True)


def _save_alternative(fig: Any, name: str) -> None:
    """Save an alternative view at the same resolution as the main comparison."""
    plotting.savefig(fig, webp=ASSETS_DIR / name, dpi=240, max_width=1500, close=True)


def _plot_quench(
    view: Literal["both", "fock", "td"],
    ex2_rows: list[dict[str, Any]],
    ex4_rows: list[dict[str, Any]],
    ex4_cut_rows: list[dict[str, Any]],
    td2_rows: list[dict[str, Any]],
    td4_rows: list[dict[str, Any]],
    td16_rows: list[dict[str, Any]],
) -> None:
    """Keep the axes and the observables of Fig. 3 fixed across the three views."""
    import matplotlib.pyplot as plt

    def trace(ax, rows, key, color, ls="-", label=None, *, lw=1.35):
        ax.plot([r["t_us"] for r in rows], [r[key] for r in rows], ls, color=color, lw=lw, label=label)

    def unavailable(ax, explanation):
        ax.text(
            0.5, 0.5, explanation, transform=ax.transAxes, ha="center", va="center",
            fontsize=9, linespacing=1.5, color=plotting.GRAY,
        )

    red, blue = "#C0392B", "#1F4E9E"
    with plotting.style():
        fig, axes = plt.subplots(3, 3, figsize=(11.2, 8.2))
        (a, b, c), (d, e, f), (g, h, i) = axes
        for ax, title in (
            (a, r"(a) $N=2$ spin dynamics"),
            (b, r"(b) $N=2$ entanglement entropy $S(t)$"),
            (c, r"(c) $N=2$ local phonon number"),
            (d, r"(d) $N=4$ edge spin ($i=1$)"),
            (e, r"(e) $N=4$ central spin ($i=2$)"),
            (f, r"(f) $N=4$ entanglement entropy $S(t)$"),
            (g, r"(g) $N=4$ local phonon number"),
            (h, r"(h) $N=16$ edge spin ($i=1$)"),
            (i, r"(i) $N=16$ central spin ($i=8$)"),
        ):
            ax.set_title(title, fontsize=8.8)
            ax.set_xlim(0, 400)
            ax.set_xlabel(r"$t\;(\mu\mathrm{s})$")
        for ax in (a, d, e, h, i):
            ax.set_ylim(-1.05, 1.08)
            ax.set_ylabel(r"$\langle\sigma_z\rangle$")
        for ax, ymax in ((b, 1.72), (f, 5.85)):
            ax.set_ylim(0, ymax)
            ax.set_ylabel(r"$S$ [bits]")
        for ax, ymax in ((c, 0.255), (g, 2.55)):
            ax.set_ylim(0, ymax)
            ax.set_ylabel(r"$\langle a_i^\dagger a_i\rangle$")

        _draw_ion_chain_badge(a, 2, (0,), x0=0.06, x1=0.17, y=0.14, ms=6.2)
        _draw_ion_chain_badge(d, 4, (0,), x0=0.05, x1=0.25, y=0.14, ms=5.2)
        _draw_ion_chain_badge(e, 4, (1,), x0=0.24, x1=0.48, y=0.14, ms=5.5)

        for method, two, four in (("Fock", ex2_rows, ex4_rows), ("TD-NGSMPS", td2_rows, td4_rows)):
            if (method == "Fock" and view == "td") or (method == "TD-NGSMPS" and view == "fock"):
                continue
            ls = "--" if method == "TD-NGSMPS" and view == "both" else "-"
            for freq, color in ((2, red), (7, blue)):
                rows = [r for r in two if r["g_khz"] == freq]
                trace(a, rows, "sz_edge", color, ls, f"{method} {freq} kHz")
                trace(c, rows, "n_loc_edge", color, ls)
                if method == "Fock":
                    trace(b, rows, "S_bits", color)
            for freq, color in ((1, red), (6, blue)):
                rows = [r for r in four if r["g_khz"] == freq]
                trace(d, rows, "sz_edge", color, ls, f"{method} {freq} kHz")
                trace(e, rows, "sz_mid", color, ls)
                if view == "both" and method == "TD-NGSMPS":
                    if freq == 6:
                        trace(g, rows, "n_loc_mid", plotting.TEAL, "-.", "TD-NGSMPS center", lw=1.1)
                    continue
                trace(g, rows, "n_loc_mid", color, "-", f"{freq} kHz center")
                trace(g, rows, "n_loc_edge", color, "--", f"{freq} kHz edge", lw=1.15)

        for ax in (a, d):
            ax.legend(loc="lower right", fontsize=6.1, ncol=2, columnspacing=0.5, handlelength=1.25)
        if view == "td":
            # The spin MPS entropy omits the phonons on both sides of the cut.
            for ax in (b, f):
                unavailable(ax, "Spin–phonon entropy unavailable\nOnly the spin MPS entropy was saved")
        else:
            b.axhline(1, color=plotting.GRAY, ls=":", lw=0.85)
            f.axhline(2, color=plotting.GRAY, ls=":", lw=0.85)
            for freq, cutoff, color, ls in ((1, 6, red, "-"), (6, 8, blue, "-"), (6, 6, blue, ":")):
                rows = [
                    r for r in ex4_cut_rows
                    if r["g_khz"] == freq and r["n_cut"] == cutoff and r["t_us"] <= 400
                ]
                trace(f, rows, "S_bits", color, ls, rf"{freq} kHz ($n_{{\mathrm{{cut}}}}={cutoff}$)")
                if cutoff == 8:
                    trace(g, rows, "n_loc_mid", plotting.INK, ":", r"Local $n_{\mathrm{cut}}=8$ center", lw=1.15)
            f.legend(loc="center right", bbox_to_anchor=(1, 0.50), fontsize=6.7)
        g.legend(loc="upper left", fontsize=6.0, ncol=2, columnspacing=0.5, handlelength=1.35)

        if view == "fock":
            for ax in (h, i):
                unavailable(ax, "No Fock calculation for 16 ions")
        else:
            for freq, color in ((1, red), (6, blue)):
                rows = [r for r in td16_rows if r["g_khz"] == freq]
                trace(h, rows, "sz_edge", color, "-", f"TD-NGSMPS {freq} kHz")
                trace(i, rows, "sz_mid", color)
            for ax, ion in ((h, 0), (i, 7)):
                _draw_ion_chain_badge(ax, 16, (ion,), x0=0.06, x1=0.92, y=0.14, ms=3.5)
                ax.text(0.06, 0.23, "Prediction", transform=ax.transAxes, fontsize=7.6, color=plotting.GRAY)
            h.legend(loc="center left", bbox_to_anchor=(0.03, 0.41), fontsize=6.8)

        if view == "both":
            _save_pdf_and_webp(fig, "fig_main3_dynamics.pdf", "repro_2110_fig3.webp")
        else:
            _save_alternative(fig, f"repro_2110_fig3_{view}.webp")


def _plot_uniform_scaling(unif_rows: list[dict[str, Any]], *, symmetric_only: bool) -> None:
    """Isolate in Fig. S5 the effect of allowing the projected variational state."""
    import matplotlib.pyplot as plt

    with plotting.style():
        fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2))
        ax_a, ax_b, ax_c, ax_d, ax_e, ax_leg = axes.ravel()
        sizes_u = sorted({int(r["n_sites"]) for r in unif_rows if r["branch"] == "z2_sym"})
        # Match published FigS_DMRG colors where sizes coincide
        palette_s5 = {
            2: "#1C1C1C",
            4: "#7F8C8D",
            6: "#1F4E9E",
            8: "#F39C12",
            10: "#8E44AD",
            12: "#2E8B57",
            16: "#E74C3C",
            20: "#17A2B8",
            24: "#8B0000",
            30: "#A0522D",
        }
        summary = json.loads((BENCH_DIR / "qpt_uniform_summary.json").read_text())
        gc_half, gc_center = summary["crossing_half"], summary["crossing_center"]
        # Fix both guides and the collapse origin when changing the variational state.
        if symmetric_only:
            unif_rows = [r for r in unif_rows if r["branch"] == "z2_sym"]
            variant = r"($\mathbb{Z}_2$-symmetric NGSMPS only, $\chi=24$)"
        else:
            unif_rows = _lowest(unif_rows)
            variant = r"(lower of $\mathbb{Z}_2$-sym. and projected NGSMPS, $\chi=24$)"
        handles_s5 = []
        labels_s5 = []
        for N_u in sizes_u:
            col = palette_s5.get(N_u, plotting.BLUE)
            sub = sorted(
                [r for r in unif_rows if int(r["n_sites"]) == N_u],
                key=lambda r: r["g_over_gc"],
            )
            xs = [r["g_over_gc"] for r in sub]
            yh = [r["C_half_scaled"] for r in sub]
            yc = [r["C_center_scaled"] for r in sub]

            (line_h,) = ax_a.plot(xs, yh, "o-", color=col, ms=2.6, lw=1.15, label=rf"$N={N_u}$")
            handles_s5.append(line_h)
            labels_s5.append(rf"$N={N_u}$")
            ax_d.plot(xs, yc, "o-", color=col, ms=2.6, lw=1.15)

            sub_z = [r for r in sub if 0.995 <= r["g_over_gc"] <= 1.065]
            ax_b.semilogy([r["g_over_gc"] for r in sub_z], [max(r["C_half_scaled"], 1e-6) for r in sub_z], "o-", color=col, ms=2.8, lw=1.2)
            ax_e.semilogy([r["g_over_gc"] for r in sub_z], [max(r["C_center_scaled"], 1e-6) for r in sub_z], "o-", color=col, ms=2.8, lw=1.2)

            x_col = [N_u * (r["g_over_gc"] - gc_half) for r in sub]
            ax_c.semilogy(x_col, [max(r["C_half_scaled"], 1e-7) for r in sub], "o-", color=col, ms=2.5, lw=1.1)

        ax_a.set_xlim(0.18, 1.62)
        ax_a.set_ylim(-0.04, 2.0)
        ax_a.set_xlabel(r"$g / g_c^{\mathrm{mf}}$")
        ax_a.set_ylabel(r"$|C_{N/4,\,3N/4}|\,N^{2\beta/\nu}$")
        ax_a.set_title(r"(a) Half-chain correlation", fontsize=8.6)

        ax_b.axvline(gc_half, color=plotting.INK, ls="--", lw=0.85, alpha=0.75)
        ax_b.set_xlim(0.998, 1.062)
        ax_b.set_ylim(0.005, 0.28)
        ax_b.set_xlabel(r"$g / g_c^{\mathrm{mf}}$")
        ax_b.set_ylabel(r"$|C_{N/4,\,3N/4}|\,N^{2\beta/\nu}$")
        if symmetric_only:
            ax_b.set_title(rf"(b) Fixed guide at $g / g_c^{{\mathrm{{mf}}}} = {gc_half:.4f}$", fontsize=8.6)
        else:
            ax_b.set_title(rf"(b) Semi-log crossing ($g_c \approx {gc_half:.3f}\,g_c^{{\mathrm{{mf}}}}$)", fontsize=8.6)

        ax_c.axvline(0.0, color=plotting.INK, ls="--", lw=0.8, alpha=0.7)
        ax_c.set_xlim(-26.0, 18.0)
        ax_c.set_ylim(1e-7, 3.0)
        ax_c.set_xlabel(r"$N^{1/\nu}(g - g_c) / g_c^{\mathrm{mf}}$")
        ax_c.set_ylabel(r"$|C_{N/4,\,3N/4}|\,N^{2\beta/\nu}$")
        ax_c.set_title(r"(c) Scaling collapse ($\beta=1/8,\;\nu=1$)", fontsize=8.6)

        ax_d.set_xlim(0.18, 1.62)
        ax_d.set_ylim(-0.04, 2.2)
        ax_d.set_xlabel(r"$g / g_c^{\mathrm{mf}}$")
        ax_d.set_ylabel(r"$|C_{\mathrm{center}}|\,N^{2\beta/\nu}$")
        ax_d.set_title(r"(d) Central NN correlation", fontsize=8.6)

        ax_e.axvline(gc_center, color=plotting.INK, ls="--", lw=0.85, alpha=0.75)
        ax_e.set_xlim(0.998, 1.062)
        ax_e.set_ylim(0.04, 0.55)
        ax_e.set_xlabel(r"$g / g_c^{\mathrm{mf}}$")
        ax_e.set_ylabel(r"$|C_{\mathrm{center}}|\,N^{2\beta/\nu}$")
        ax_e.set_title(r"(e) Semi-log central crossing", fontsize=8.6)

        ax_leg.axis("off")
        leg = ax_leg.legend(
            handles_s5,
            labels_s5,
            loc="center",
            ncol=3,
            fontsize=8.2,
            frameon=True,
            fancybox=True,
            edgecolor=plotting.INK,
            facecolor="white",
            title=r"Uniform chain size $N$" + "\n" + variant,
            title_fontsize=8.4,
            columnspacing=1.0,
            handlelength=1.8,
        )
        leg.get_frame().set_linewidth(1.1)

        if symmetric_only:
            _save_alternative(fig, "repro_2110_figS5_symmetric.webp")
        else:
            _save_pdf_and_webp(fig, "fig_s5_dmrg_scaling.pdf", "repro_2110_figS5.webp")


def plot_all_figures() -> None:
    """Render the nine figure comparisons and the individual methods from saved data."""
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    # Load saved CSV datasets
    n10_rows = _read_csv(BENCH_DIR / "qpt_exp_n10_pairs.csv")
    size_band_rows = _read_csv(BENCH_DIR / "qpt_exp_sizes_bands.csv")
    unif_rows = _read_csv(BENCH_DIR / "qpt_uniform_scaling.csv")
    s2_rows = _read_csv(BENCH_DIR / "mode_calibration_s2.csv")
    s7_gs_rows = _read_csv(BENCH_DIR / "adiabatic_quench_s7.csv")
    s7_n2_rows = _read_csv(BENCH_DIR / "adiabatic_quench_n2_fock.csv")
    ex2_rows = _read_csv(BENCH_DIR / "exact_dynamics_n2.csv")
    ex4_rows = _read_csv(BENCH_DIR / "exact_dynamics_n4.csv")
    ex4_cut_rows = _read_csv(BENCH_DIR / "exact_dynamics_n4_cutoff_s8.csv")
    td2_rows = _read_csv(BENCH_DIR / "td_ngsmps_n2.csv")
    td4_rows = _read_csv(BENCH_DIR / "td_ngsmps_n4.csv")
    td16_rows = _read_csv(BENCH_DIR / "td_ngsmps_n16.csv")
    hp_rows = _read_csv(BENCH_DIR / "hp_dynamics_n4_n16.csv")

    # ------------------------------------------------------------------
    # 1. Main Fig. 2 — 2x3 Equilibrium QPT (a-e: N=10 pairs; f: N=2..16)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, axes = plt.subplots(2, 3, figsize=(11.0, 5.8))
        axs = axes.ravel()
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
        gx = np.array([0.0] + [r["g_khz"] for r in nom])
        gc10 = nom[0]["gc_mf_khz"]
        pairs_meta = [
            ("(a)", "C_d1", (4, 5), r"Pair $(5,6)$, $d=1$"),
            ("(b)", "C_d2", (3, 5), r"Pair $(4,6)$, $d=2$"),
            ("(c)", "C_d3", (3, 6), r"Pair $(4,7)$, $d=3$"),
            ("(d)", "C_d4", (2, 6), r"Pair $(3,7)$, $d=4$"),
            ("(e)", "C_d5", (2, 7), r"Pair $(3,8)$, $d=5$"),
        ]
        for idx, (tag, key, hl, subtitle) in enumerate(pairs_meta):
            ax = axs[idx]
            y_nom = np.array([0.0] + [r[key] for r in nom])
            y_lo = np.array([0.0] + [r[key] for r in lo])
            y_hi = np.array([0.0] + [r[key] for r in hi])
            ax.fill_between(
                gx,
                np.minimum(y_lo, y_hi),
                np.maximum(y_lo, y_hi),
                color="#B8C4D4",
                alpha=0.45,
                lw=0.0,
            )
            ax.plot(gx, y_lo, "--", color=plotting.BLUE, lw=0.85, alpha=0.8)
            ax.plot(gx, y_hi, "--", color=plotting.BLUE, lw=0.85, alpha=0.8)
            ax.plot(gx, y_nom, "-", color=plotting.BLUE, lw=1.45, label=r"NGSMPS ($\mathbb{Z}_2$)")
            ax.axvline(1.03 * gc10, color=plotting.RUST, ls="--", lw=1.05)
            _draw_ion_chain_badge(ax, 10, hl, x0=0.14, x1=0.60, y=0.62, ms=4.5)
            ax.text(
                0.04,
                0.91,
                f"{tag} {subtitle}",
                transform=ax.transAxes,
                fontsize=8.0,
                fontweight="bold",
                color=plotting.INK,
            )
            ax.set_xlim(0.0, 6.0)
            ax.set_ylim(0.0, 0.72)
            ax.set_xlabel(r"$g / 2\pi\;(\mathrm{kHz})$")
            ax.set_ylabel(r"$|C_{ij}|$")

        # Panel (f): N = 2, 6, 10, 14, 16 scaled central correlations (published colors & ranges)
        ax_f = axs[5]
        size_styles = [
            (2, "#D62728", 1.50),
            (6, "#F39C12", 1.40),
            (10, "#1F4E9E", 1.30),
            (14, "#1C1C1C", 1.18),
            (16, "#8E44AD", 1.18),
        ]
        for N_s, col, xmax in size_styles:
            sub = sorted(
                [
                    r
                    for r in size_band_rows
                    if int(r["n_sites"]) == N_s
                    and abs(r["trap_shift_khz"]) < 1e-9
                    and r["g_over_gc"] <= xmax + 0.025
                ],
                key=lambda r: r["g_over_gc"],
            )
            xs = [0.0] + [r["g_over_gc"] for r in sub]
            ys = [0.0] + [r["C_center_scaled"] for r in sub]
            ax_f.plot(xs, ys, "-", color=col, lw=1.5, label=rf"{N_s} ion")
        ax_f.axvline(1.03, color=plotting.GRAY, ls=":", lw=0.9)
        ax_f.text(
            0.04,
            0.91,
            r"(f) $N = 2\text{–}16$",
            transform=ax_f.transAxes,
            fontsize=8.0,
            fontweight="bold",
            color=plotting.INK,
        )
        ax_f.set_xlim(0.0, 1.50)
        ax_f.set_ylim(0.0, 1.28)
        ax_f.set_xlabel(r"$g / g_c^{\mathrm{mf}}$")
        ax_f.set_ylabel(r"$|C_{ij}\,N^{2\beta/\nu}|$")
        ax_f.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.4, frameon=False)
        _save_pdf_and_webp(fig, "fig_main2_qpt.pdf", "repro_2110_fig2.webp")

    # ------------------------------------------------------------------
    # 2. Main Fig. 3 — 3x3 Real-time dynamics (a-c: N=2, d-g: N=4, h-i: N=16)
    # ------------------------------------------------------------------
    for view in ("both", "fock", "td"):
        _plot_quench(view, ex2_rows, ex4_rows, ex4_cut_rows, td2_rows, td4_rows, td16_rows)

    # ------------------------------------------------------------------
    # 3. SM Fig. S2 — Collective x-mode calibration (N=6)
    # ------------------------------------------------------------------
    with plotting.style():
        fig = plt.figure(figsize=(8.6, 6.4))
        gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.35, 1.0])
        ax_top = fig.add_subplot(gs[0, :])
        ax_bl = fig.add_subplot(gs[1, 0])
        ax_br = fig.add_subplot(gs[1, 1])

        f2 = np.array([r["s2_freq_2nd_mhz"] for r in s2_rows])
        f1 = np.array([r["s2_freq_1st_mhz"] for r in s2_rows])
        f_grid = np.linspace(2.340, 2.480, 1400)
        # Synthesize narrow Lorentzian guide peaks at the exact 2nd-order RWA mode frequencies
        gamma = 0.00055
        spec = np.zeros_like(f_grid)
        for fk in f2:
            spec += 1.0 / (1.0 + ((f_grid - fk) / gamma) ** 2)
        ax_top.plot(f_grid, spec, "-", color=plotting.BLUE, lw=1.2, label=r"Schematic guide at computed Eq. (S3) mode frequencies")
        for idx, (fk2, fk1) in enumerate(zip(f2, f1, strict=True)):
            ax_top.axvline(
                fk2,
                ymax=0.75,
                color="#D62728",
                ls="--",
                lw=1.1,
                label=r"2nd-order RWA $\omega_k/2\pi$" if idx == 0 else None,
            )
            ax_top.text(
                fk2,
                1.07,
                rf"$k={idx}$" + "\n" + f"{fk2:.4f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=plotting.INK,
            )
        ax_top.set_xlim(2.340, 2.482)
        ax_top.set_ylim(0.0, 1.38)
        ax_top.set_xlabel(r"$f\;(\mathrm{MHz})$")
        ax_top.set_ylabel(r"Schematic guide (arb.)")
        ax_top.set_title(
            r"(a) $N=6$ collective $x$-modes from $\Delta z = (5.910, 5.142, 4.983, 5.142, 5.910)\,\mu\mathrm{m}$",
            fontsize=8.8,
        )
        ax_top.legend(loc="lower center", ncol=2, fontsize=7.2, frameon=True, framealpha=0.9)

        # (b) Lowest zigzag mode zoom (k=0) — exact 2nd-order vs 1st-order RWA
        fb = np.linspace(2.3490, 2.3530, 500)
        sinc_b = np.sinc((fb - f2[0]) / 0.0009) ** 2
        ax_bl.plot(fb, 0.62 * sinc_b, "-", color="#D62728", lw=1.35, label=rf"2nd-order: ${f2[0]:.5f}\,\mathrm{{MHz}}$")
        ax_bl.axvline(f2[0], ymax=0.76, color="#D62728", ls="--", lw=1.05)
        ax_bl.axvline(f1[0], ymax=0.76, color=plotting.BLUE, ls=":", lw=1.15, label=rf"1st-order: ${f1[0]:.5f}\,\mathrm{{MHz}}$")
        ax_bl.set_xlim(2.3490, 2.3530)
        ax_bl.set_ylim(0.0, 0.86)
        ax_bl.set_xlabel(r"$f\;(\mathrm{MHz})$")
        ax_bl.set_ylabel(r"Schematic guide (arb.)")
        ax_bl.set_title(r"(b) Lowest mode $k=0$ zoom ($\Delta_{\mathrm{RWA}} = -0.52\,\mathrm{kHz}$)", fontsize=8.2)
        ax_bl.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.92)

        # (c) Highest COM mode zoom (k=5) + calibrated QPT N=6 residuals note
        fc = np.linspace(2.4700, 2.4750, 500)
        sinc_c = np.sinc((fc - f2[-1]) / 0.00105) ** 2
        ax_br.plot(fc, 0.50 * sinc_c, "-", color="#D62728", lw=1.35, label=rf"2nd-order COM: ${f2[-1]:.5f}\,\mathrm{{MHz}}$")
        ax_br.axvline(f2[-1], ymax=0.74, color="#D62728", ls="--", lw=1.05)
        ax_br.axvline(f1[-1], ymax=0.74, color=plotting.BLUE, ls=":", lw=1.15, label=rf"1st-order: ${f1[-1]:.5f}\,\mathrm{{MHz}}$")
        max_res = max(abs(r["qpt_n6_resid_khz"]) for r in s2_rows)
        ax_br.text(
            0.04,
            0.66,
            r"SM Sec. V.C $N=6$:" + "\n" + rf"$\max|\Delta f_k| = {max_res:.2f}\,\mathrm{{kHz}}$",
            transform=ax_br.transAxes,
            fontsize=6.8,
            color=plotting.INK,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=plotting.GRAY, alpha=0.85),
        )
        ax_br.set_xlim(2.4700, 2.4750)
        ax_br.set_ylim(0.0, 0.72)
        ax_br.set_xlabel(r"$f\;(\mathrm{MHz})$")
        ax_br.set_ylabel(r"Schematic guide (arb.)")
        ax_br.set_title(r"(c) Highest mode $k=5$ zoom ($\Delta_{\mathrm{RWA}} = -0.64\,\mathrm{kHz}$)", fontsize=8.2)
        ax_br.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.92)

        _save_pdf_and_webp(fig, "fig_s2_mode_calibration.pdf", "repro_2110_figS2.webp")

    # ------------------------------------------------------------------
    # 4. SM Fig. S5 — Uniform inverse-cube chain DMRG/NGSMPS scaling (2x3)
    # ------------------------------------------------------------------
    _plot_uniform_scaling(unif_rows, symmetric_only=False)
    _plot_uniform_scaling(unif_rows, symmetric_only=True)

    # ------------------------------------------------------------------
    # 5. SM Fig. S6 — Individual Fig. 2(f) curves with ±300 Hz bands (3+2)
    # ------------------------------------------------------------------
    with plotting.style():
        fig = plt.figure(figsize=(10.6, 5.8))
        gs = gridspec.GridSpec(2, 6, figure=fig)
        ax_slots = [
            fig.add_subplot(gs[0, 0:2]),
            fig.add_subplot(gs[0, 2:4]),
            fig.add_subplot(gs[0, 4:6]),
            fig.add_subplot(gs[1, 1:3]),
            fig.add_subplot(gs[1, 3:5]),
        ]
        s6_meta = [
            ("(a)", 2, "#D62728", 1.50, 1.05),
            ("(b)", 6, "#F39C12", 1.40, 1.38),
            ("(c)", 10, "#1F4E9E", 1.30, 1.44),
            ("(d)", 14, "#1C1C1C", 1.18, 1.36),
            ("(e)", 16, "#8E44AD", 1.18, 1.36),
        ]
        for ax, (tag, N_s, col, xmax, ymax) in zip(ax_slots, s6_meta, strict=True):
            nom_s = sorted(
                [r for r in size_band_rows if int(r["n_sites"]) == N_s and abs(r["trap_shift_khz"]) < 1e-9],
                key=lambda r: r["g_over_gc"],
            )
            lo_s = sorted(
                [r for r in size_band_rows if int(r["n_sites"]) == N_s and r["trap_shift_khz"] < -0.1],
                key=lambda r: r["g_over_gc"],
            )
            hi_s = sorted(
                [r for r in size_band_rows if int(r["n_sites"]) == N_s and r["trap_shift_khz"] > 0.1],
                key=lambda r: r["g_over_gc"],
            )
            xs = np.array([0.0] + [r["g_over_gc"] for r in nom_s])
            y_n = np.array([0.0] + [r["C_center_scaled"] for r in nom_s])
            y_l = np.array([0.0] + [r["C_center_scaled"] for r in lo_s])
            y_h = np.array([0.0] + [r["C_center_scaled"] for r in hi_s])
            ax.fill_between(xs, np.minimum(y_l, y_h), np.maximum(y_l, y_h), color=col, alpha=0.14, lw=0.0)
            ax.plot(xs, y_l, "--", color=col, lw=0.85, alpha=0.85)
            ax.plot(xs, y_h, "--", color=col, lw=0.85, alpha=0.85)
            ax.plot(xs, y_n, "-", color=col, lw=1.55)
            ax.text(
                0.06,
                0.86,
                rf"{tag}  $N = {N_s}$",
                transform=ax.transAxes,
                fontsize=9.5,
                fontweight="bold",
                color=plotting.INK,
            )
            ax.set_xlim(0.0, xmax)
            ax.set_ylim(0.0, ymax)
            ax.set_xlabel(r"$g / g_c^{\mathrm{mf}}$")
            ax.set_ylabel(r"$|C_{ij}\,N^{2\beta/\nu}|$")
        _save_pdf_and_webp(fig, "fig_s6_individual_sizes.pdf", "repro_2110_figS6.webp")

    # ------------------------------------------------------------------
    # 6. SM Fig. S7 — Adiabaticity test under forward-reverse slow quench
    # ------------------------------------------------------------------
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8))
        s7_meta = [
            ("(a)", 2, 5.40, (-1.03, -0.35)),
            ("(b)", 6, 5.20, (-1.005, -0.92)),
            ("(c)", 10, 5.18, (-1.005, -0.88)),
            ("(d)", 16, 5.06, (-1.003, -0.978)),
        ]
        tau = 1.0
        norm_e = 1.0 - np.exp(-1.0)
        for ax, (tag, N_s, gp, ylims) in zip(axes.ravel(), s7_meta, strict=True):
            # Build symmetric forward (0..1000 us) + reverse (1000..2000 us) ground-state curves
            def _sym_curve(shift_val: float) -> tuple[np.ndarray, np.ndarray]:
                sub = sorted(
                    [
                        r
                        for r in s7_gs_rows
                        if int(r["n_sites"]) == N_s and abs(r["trap_shift_khz"] - shift_val) < 0.05
                    ],
                    key=lambda r: r["t_fwd_us"],
                )
                tf = np.array([r["t_fwd_us"] for r in sub])
                zf = np.array([r["sz_mean"] for r in sub])
                t_full = np.concatenate([tf, 2000.0 - tf[-2::-1]])
                z_full = np.concatenate([zf, zf[-2::-1]])
                return t_full, z_full

            t_nom, z_nom = _sym_curve(0.0)
            _, z_lo = _sym_curve(-0.3)
            _, z_hi = _sym_curve(+0.3)
            ax.fill_between(
                t_nom,
                np.minimum(z_lo, z_hi),
                np.maximum(z_lo, z_hi),
                color=plotting.BLUE,
                alpha=0.16,
                lw=0.0,
                label=r"Inst. GS ($\pm 300\,\mathrm{Hz}$)" if N_s == 2 else r"$\pm 300\,\mathrm{Hz}$ band",
            )
            ax.plot(t_nom, z_nom, "-", color=plotting.BLUE, lw=1.45, label=r"Inst. GS (NGSMPS)")
            if N_s == 2:
                fock_nom = sorted(
                    [r for r in s7_n2_rows if abs(r["trap_shift_khz"]) < 0.05],
                    key=lambda r: r["t_us"],
                )
                ax.plot(
                    [r["t_us"] for r in fock_nom],
                    [r["sz_mean"] for r in fock_nom],
                    "--",
                    color=plotting.RUST,
                    lw=1.35,
                    label=r"Exact Fock ramp",
                )
            ax.axvline(1000.0, color=plotting.BLUE, ls="--", lw=0.95, alpha=0.8)
            ax.set_xlim(0.0, 2000.0)
            ax.set_ylim(*ylims)
            ax.set_ylabel(r"$\langle\overline{\sigma_z}\rangle$")
            # Bottom axis displays g(t)/2pi at t = 0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000 us
            tick_t = np.array([0.0, 250.0, 500.0, 750.0, 1000.0, 1250.0, 1500.0, 1750.0, 2000.0])
            tick_lbls = []
            for tv in tick_t:
                teff = tv / 1e3 if tv <= 1000.0 else (2000.0 - tv) / 1e3
                gv = gp * (1.0 - np.exp(-teff / tau)) / norm_e
                tick_lbls.append("0" if gv < 1e-6 else f"{gv:.2f}")
            ax.set_xticks(tick_t)
            ax.set_xticklabels(tick_lbls, fontsize=7.2)
            ax.set_xlabel(r"$g / 2\pi\;(\mathrm{kHz})$")

            ax_top = ax.twiny()
            ax_top.spines["right"].set_visible(False)
            ax_top.set_xlim(0.0, 2000.0)
            ax_top.set_xticks([0, 500, 1000, 1500, 2000])
            ax_top.tick_params(labelsize=7.5)
            ax_top.set_xlabel(r"$t\;(\mu\mathrm{s})$", fontsize=8.0, labelpad=3.0)

            ax.text(
                0.03,
                0.88,
                rf"{tag} $N={N_s}$ ($g_{{\mathrm{{peak}}}}/2\pi={gp:.2f}\,\mathrm{{kHz}}$)",
                transform=ax.transAxes,
                fontsize=8.2,
                fontweight="bold",
                color=plotting.INK,
            )
            ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.88)

        _save_pdf_and_webp(fig, "fig_s7_adiabatic_quench.pdf", "repro_2110_figS7.webp")

    # ------------------------------------------------------------------
    # 7. SM Fig. S8 — Local phonon cutoff convergence for N=4 (t=0..500 us)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.2, 3.8))
        cut_styles = [
            ("local", 6, "#1F4E9E", "-", 1.30, r"Local $n_{\mathrm{cut}}=6$ ($d_b=7$)"),
            ("local", 8, "#D62728", "-", 1.35, r"Local $n_{\mathrm{cut}}=8$ ($d_b=9$)"),
            ("local", 10, "#1C1C1C", "-", 1.40, r"Local $n_{\mathrm{cut}}=10$ ($d_b=11$)"),
            ("collective", -1, plotting.TEAL, "--", 1.25, r"Collective $(5,28,7,5)$"),
        ]
        for basis, ncut, col, ls, lw, lbl in cut_styles:
            sub = [
                r
                for r in ex4_cut_rows
                if abs(r["g_khz"] - 6.0) < 0.05
                and r["mode_basis"] == basis
                and int(r["n_cut"]) == ncut
            ]
            sub.sort(key=lambda r: r["t_us"])
            if not sub:
                continue
            ts = [r["t_us"] for r in sub]
            ax_a.plot(ts, [r["sz_edge"] for r in sub], ls=ls, color=col, lw=lw, label=lbl)
            ax_b.plot(ts, [r["sz_mid"] for r in sub], ls=ls, color=col, lw=lw, label=lbl)

        for ax, tag, ylab in (
            (ax_a, r"(a) Edge ion ($i=1$)", r"$\langle\sigma_z^1\rangle$"),
            (ax_b, r"(b) Central ion ($i=2$)", r"$\langle\sigma_z^2\rangle$"),
        ):
            ax.set_xlim(0.0, 500.0)
            ax.set_ylim(-0.22, 1.05)
            ax.set_xlabel(r"$t\;(\mu\mathrm{s})$")
            ax.set_ylabel(ylab)
            ax.set_title(tag, fontsize=9.0)
        ax_a.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.9)
        ax_b.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.9)
        _save_pdf_and_webp(fig, "fig_s8_cutoff_convergence.pdf", "repro_2110_figS8.webp")

    # ------------------------------------------------------------------
    # 8. SM Fig. S9 — Collective phonon occupations for N=4 (single panel)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, ax = plt.subplots(1, 1, figsize=(6.4, 4.4))
        ex4_full = [r for r in ex4_rows if abs(r["g_khz"] - 6.0) < 0.05 and r["mode_basis"] == "collective"]
        td4_full = [r for r in td4_rows if abs(r["g_khz"] - 6.0) < 0.05]
        s4_ref = rabi_hubbard_dynamics_experiment(4, TWO_PI * 6.0)
        dk4 = np.asarray(s4_ref.delta_k_khz)
        # Exact published FigS_collective color order: blue, orange, green, red (ascending frequency)
        cols_s9 = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728"]
        for k in range(4):
            lbl = rf"$k={k}$ ($\delta_k/2\pi = {dk4[k]:+.1f}\,\mathrm{{kHz}}$)"
            ax.plot([r["t_us"] for r in ex4_full], [r[f"n_col_{k}"] for r in ex4_full], "-", color=cols_s9[k], lw=1.7, label=lbl)
            ax.plot([r["t_us"] for r in td4_full], [r[f"n_col_{k}"] for r in td4_full], "--", color=cols_s9[k], lw=1.2, alpha=0.85)
        ax.plot([], [], "-", color=plotting.INK, lw=1.5, label="Exact Fock (5,28,7,5)")
        ax.plot([], [], "--", color=plotting.INK, lw=1.15, label=r"Zero-cutoff TD-NGSMPS ($\chi=16$)")
        ax.set_xlim(0.0, 400.0)
        ax.set_ylim(-0.25, 8.8)
        ax.set_xlabel(r"$t\;(\mu\mathrm{s})$")
        ax.set_ylabel(r"$\langle b_k^\dagger b_k\rangle$")
        ax.set_title(r"$N=4$ collective phonon occupations ($g/2\pi = 6\,\mathrm{kHz}$)", fontsize=9.2)
        ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.9)
        _save_pdf_and_webp(fig, "fig_s9_collective_modes.pdf", "repro_2110_figS9.webp")

        # Match the basis used in the paper. All saved local cutoffs are below its cutoff of 14.
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        cutoffs = ((6, ":", 1.15), (8, "--", 1.25), (10, "-", 1.65))
        for cutoff, ls, lw in cutoffs:
            local = [
                r for r in ex4_cut_rows
                if r["g_khz"] == 6 and r["n_cut"] == cutoff and r["t_us"] <= 400
            ]
            for k, color in enumerate(cols_s9):
                ax.plot(
                    [r["t_us"] for r in local], [r[f"n_col_{k}"] for r in local],
                    ls=ls, color=color, lw=lw, label=rf"$k={k}$" if cutoff == 10 else None,
                )
        for cutoff, ls, lw in cutoffs:
            ax.plot([], [], ls=ls, color=plotting.INK, lw=lw, label=rf"Local $n_{{\mathrm{{cut}}}}={cutoff}$")
        ax.set_xlim(0, 400)
        ax.set_ylim(-0.25, 8.8)
        ax.set_xlabel(r"$t\;(\mu\mathrm{s})$")
        ax.set_ylabel(r"$\langle b_k^\dagger b_k\rangle$")
        ax.set_title(r"$N=4$ collective phonon occupations ($g/2\pi = 6\,\mathrm{kHz}$)", fontsize=9.2)
        ax.legend(loc="upper left", ncol=2, fontsize=7.6, columnspacing=1.2)
        _save_alternative(fig, "repro_2110_figS9_local.webp")

    # ------------------------------------------------------------------
    # 9. SM Fig. S10 — Holstein–Primakoff approximation vs exact (N=4)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.2, 4.0))
        ex4_1 = [r for r in ex4_rows if abs(r["g_khz"] - 1.0) < 0.05 and r["mode_basis"] == "collective"]
        td4_1 = [r for r in td4_rows if abs(r["g_khz"] - 1.0) < 0.05]
        hp4_1 = [r for r in hp_rows if int(r["n_sites"]) == 4 and abs(r["g_khz"] - 1.0) < 0.05]

        ax_a.plot([r["t_us"] for r in ex4_1], [r["sz_edge"] for r in ex4_1], "-", color="#0000FF", lw=1.65, label=r"Exact edge")
        ax_a.plot([r["t_us"] for r in hp4_1], [r["sz_edge"] for r in hp4_1], "--", color="#0000FF", lw=1.25, label=r"HP edge")
        ax_a.plot([r["t_us"] for r in td4_1], [r["sz_edge"] for r in td4_1], ":", color=plotting.INK, lw=1.15, label=r"TD-NGSMPS edge")
        ax_a.plot([r["t_us"] for r in ex4_1], [r["sz_mid"] for r in ex4_1], "-", color="#E31A1C", lw=1.65, label=r"Exact center")
        ax_a.plot([r["t_us"] for r in hp4_1], [r["sz_mid"] for r in hp4_1], "--", color="#E31A1C", lw=1.25, label=r"HP center")
        ax_a.plot([r["t_us"] for r in td4_1], [r["sz_mid"] for r in td4_1], "-.", color=plotting.GOLD, lw=1.05, label=r"TD-NGSMPS center")
        ax_a.set_xlim(0.0, 400.0)
        ax_a.set_ylim(0.890, 1.006)
        ax_a.set_xlabel(r"$t\;(\mu\mathrm{s})$")
        ax_a.set_ylabel(r"$\langle\sigma_z^i\rangle$")
        ax_a.set_title(r"(a) Weak coupling $g/2\pi = 1\,\mathrm{kHz}$ (HP stable)", fontsize=9.0)
        ax_a.legend(loc="lower right", fontsize=6.6, ncol=2, columnspacing=0.6, frameon=True, framealpha=0.9)

        ex4_6 = [r for r in ex4_rows if abs(r["g_khz"] - 6.0) < 0.05 and r["mode_basis"] == "collective" and r["t_us"] <= 100.5]
        td4_6 = [r for r in td4_rows if abs(r["g_khz"] - 6.0) < 0.05 and r["t_us"] <= 100.5]
        hp4_6 = [r for r in hp_rows if int(r["n_sites"]) == 4 and abs(r["g_khz"] - 6.0) < 0.05 and r["t_us"] <= 34.5]

        ax_b.plot([r["t_us"] for r in ex4_6], [r["sz_edge"] for r in ex4_6], "-", color="#0000FF", lw=1.65, label=r"Exact edge")
        ax_b.plot([r["t_us"] for r in hp4_6], [r["sz_edge"] for r in hp4_6], "--", color="#0000FF", lw=1.30, label=r"HP edge (unstable)")
        ax_b.plot([r["t_us"] for r in td4_6], [r["sz_edge"] for r in td4_6], ":", color=plotting.INK, lw=1.20, label=r"TD-NGSMPS edge")
        ax_b.plot([r["t_us"] for r in ex4_6], [r["sz_mid"] for r in ex4_6], "-", color="#E31A1C", lw=1.65, label=r"Exact center")
        ax_b.plot([r["t_us"] for r in hp4_6], [r["sz_mid"] for r in hp4_6], "--", color="#E31A1C", lw=1.30, label=r"HP center")
        ax_b.plot([r["t_us"] for r in td4_6], [r["sz_mid"] for r in td4_6], "-.", color=plotting.GOLD, lw=1.10, label=r"TD-NGSMPS center")
        ax_b.axhline(-1.0, color=plotting.GRAY, ls=":", lw=0.85)
        ax_b.text(42.0, -1.35, r"HP: $\max\mathrm{Re}\,\lambda = 31.34\,\mathrm{ms}^{-1}$", fontsize=7.6, color="#E31A1C")
        ax_b.set_xlim(0.0, 100.0)
        ax_b.set_ylim(-1.75, 1.18)
        ax_b.set_xlabel(r"$t\;(\mu\mathrm{s})$")
        ax_b.set_ylabel(r"$\langle\sigma_z^i\rangle$")
        ax_b.set_title(r"(b) Strong coupling $g/2\pi = 6\,\mathrm{kHz}$ (HP unstable)", fontsize=9.0)
        ax_b.legend(loc="upper right", fontsize=6.5, ncol=2, columnspacing=0.6, frameon=True, framealpha=0.9)

        _save_pdf_and_webp(fig, "fig_s10_holstein_primakoff.pdf", "repro_2110_figS10.webp")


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


def _lowest(rows: list[dict[str, Any]], *keys: str) -> list[dict[str, Any]]:
    """The lowest-energy row per (n_sites, g_over_gc, *keys) over the Z2-symmetric and projected branches."""
    best: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        k = (int(r["n_sites"]), round(float(r["g_over_gc"]), 6), *(r[key] for key in keys))
        if k not in best or float(r["energy"]) < float(best[k]["energy"]):
            best[k] = r
    return sorted(best.values(), key=lambda r: (int(r["n_sites"]), float(r["g_over_gc"])))


def _projected_lower_from(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Per chain length, the smallest coupling where the projected branch is lower by more than 1e-9 relative."""
    energy = {(int(r["n_sites"]), round(float(r["g_over_gc"]), 6), r["branch"]): float(r["energy"]) for r in rows}
    onset: dict[str, float] = {}
    for (N, g, branch), e in sorted(energy.items()):
        z2 = energy.get((N, g, "z2_sym"))
        if branch == "proj" and z2 is not None and e < z2 - 1e-9 * abs(z2):
            onset.setdefault(str(N), g)
    return onset


def _uniform_branches(cfg: SuiteConfig, **task: Any) -> list[dict[str, Any]]:
    """Rows of both NGSMPS branches: the Z2-symmetric frame (warm-started along g) and the
    symmetry-broken multi-start frame projected onto the Z2-even sector."""
    rows = []
    for z2 in (True, False):
        t = UniformQPTChainTask(z2_symmetric=z2, **task)
        rows.extend({**r, "seed": t.seed} for r in _run_cached(t, cfg)["rows"])
        print(f"  {t.slug} done", flush=True)
    return rows


def _rerun_capped(cfg: SuiteConfig, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows with each projected point that stopped at the iteration cap solved again with a cap of
    UNIFORM_RERUN_MAX_ITER. A projected point is an independent multi-start solve, so it can be redone
    alone; a Z2-symmetric point is warm-started along g and stays flagged instead."""
    out = []
    for r in rows:
        if r["branch"] == "proj" and not int(r["converged"]):
            t = UniformQPTChainTask(
                n_sites=int(r["n_sites"]),
                g_ratios=(float(r["g_over_gc"]),),
                z2_symmetric=False,
                max_bond=int(r.get("max_bond", UniformQPTChainTask().max_bond)),
                seed=int(r["seed"]),
                max_iter=UNIFORM_RERUN_MAX_ITER,
            )
            (new,) = _run_cached(t, cfg)["rows"]
            r = {**r, **new}
            print(f"  {t.slug} done", flush=True)
        out.append(r)
    return out


def _uniform_scaling(cfg: SuiteConfig) -> None:
    """SM Fig. S5: complete the uniform chains, check the bond dimension, locate the crossings."""
    path = BENCH_DIR / "qpt_uniform_scaling.csv"
    rows = _read_csv(path) if path.exists() else []
    have = {(int(r["n_sites"]), round(float(r["g_over_gc"]), 6), r["branch"]) for r in rows}
    full_grid = UniformQPTChainTask().g_ratios
    for N in cfg.uniform_sizes:
        # An incomplete chain is redone over the whole grid: the Z2-symmetric frame is warm-started along g.
        if any({(N, round(g, 6), b) for b in ("z2_sym", "proj")} - have for g in full_grid):
            rows = [r for r in rows if int(r["n_sites"]) != N]
            rows.extend(_uniform_branches(cfg, n_sites=N, g_ratios=full_grid, max_bond=24))
    rows = _rerun_capped(cfg, rows)
    rows.sort(key=lambda r: (int(r["n_sites"]), float(r["g_over_gc"]), r["branch"]))
    write_rows(path, rows)
    lowest = _lowest(rows)

    # The largest chain again at larger bond dimensions and from another random start; runs already
    # in the saved check file are reused.
    N_max = max(cfg.uniform_sizes)
    window = {round(g, 6) for g in UNIFORM_WINDOW}
    base = UniformQPTChainTask().seed
    check_path = BENCH_DIR / "qpt_uniform_bond_check.csv"
    stored = _read_csv(check_path) if check_path.exists() else []

    def check(max_bond: int, seed: int) -> list[dict[str, Any]]:
        have = [r for r in stored if (int(r["n_sites"]), int(r["max_bond"]), int(r["seed"])) == (N_max, max_bond, seed)]
        if len(have) == 2 * len(window):
            return have
        return [{**r, "max_bond": max_bond} for r in _uniform_branches(cfg, n_sites=N_max, g_ratios=UNIFORM_WINDOW, max_bond=max_bond, seed=seed)]

    check_rows = [
        {**r, "max_bond": 24}
        for r in rows
        if int(r["n_sites"]) == N_max and round(float(r["g_over_gc"]), 6) in window
    ]
    for chi in cfg.bond_check:
        check_rows.extend(check(chi, base))
    check_rows.extend(check(24, UNIFORM_SEED_CHECK))
    check_rows = _rerun_capped(cfg, check_rows)
    write_rows(check_path, check_rows)
    checks = _lowest(check_rows, "max_bond", "seed")

    # Crossings of consecutive sizes from N = 6 on, inside the window of panels (b, e).
    def series(N: int, key: str) -> tuple[np.ndarray, np.ndarray]:
        sub = sorted((float(r["g_over_gc"]), float(r[key])) for r in lowest if int(r["n_sites"]) == N)
        g, y = np.array([p for p in sub if 0.995 <= p[0] <= 1.065]).T
        return g, y

    sizes = sorted({int(r["n_sites"]) for r in lowest if int(r["n_sites"]) >= 6})
    cross_rows = []
    for small, large in zip(sizes, sizes[1:]):
        row = {"n_small": small, "n_large": large}
        for key in ("C_center_scaled", "C_half_scaled"):
            g, y_small = series(small, key)
            g_large, y_large = series(large, key)
            assert np.allclose(g, g_large), (small, large)
            # first coupling where the larger chain's scaled correlation overtakes the smaller one's
            row[key.removesuffix("_scaled")] = first_downward_zero(g, np.log(y_small) - np.log(y_large))
        cross_rows.append(row)
    write_rows(BENCH_DIR / "qpt_uniform_crossings.csv", cross_rows)

    chi_max = max(int(r["max_bond"]) for r in checks)
    center = {
        (int(r["max_bond"]), int(r["seed"]), round(float(r["g_over_gc"]), 6)): float(r["C_center_scaled"])
        for r in checks
    }
    rel = [abs(c / center[24, base, g] - 1.0) for (chi, seed, g), c in center.items() if chi == chi_max]
    rel_seed = [abs(c / center[24, base, g] - 1.0) for (chi, seed, g), c in center.items() if seed == UNIFORM_SEED_CHECK]
    last = cross_rows[-1]
    summary = {
        "largest_ions": N_max,
        "crossing_center": round(last["C_center"], 4),
        "crossing_half": round(last["C_half"], 4),
        "crossing_center_spread": round(
            float(np.ptp([r["C_center"] for r in cross_rows if r["n_small"] >= 8])), 4
        ),
        "bond_check_max_bond": chi_max,
        "bond_check_center_rel": float(f"{max(rel):.2g}"),
        "seed_check_center_rel": float(f"{max(rel_seed):.2g}"),
        "projected_lower_from": _projected_lower_from(rows),
        "max_iterations": max(int(r["iterations"]) for r in [*rows, *check_rows]),
        "unconverged_points": sum(not r["converged"] for r in [*rows, *check_rows]),
    }
    (BENCH_DIR / "qpt_uniform_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  S5 summary: {summary}", flush=True)
    for name in ("qpt_uniform_scaling.csv", "qpt_uniform_bond_check.csv", "qpt_uniform_crossings.csv", "qpt_uniform_summary.json"):
        print(f"  wrote {BENCH_DIR / name}", flush=True)


def run_suite(cfg: SuiteConfig) -> None:
    t_start = time.perf_counter()
    do_exact = cfg.suite in ("all", "exact")
    do_uniform = cfg.suite in ("all", "qpt", "uniform", "supplement")
    do_qpt = cfg.suite in ("all", "qpt")
    do_dyn = cfg.suite in ("all", "dynamics")
    do_supp = cfg.suite in ("all", "supplement")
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
        write_rows(BENCH_DIR / "exact_qpt_n2_n4.csv", qpt_rows)

        ex2_rows: list[dict[str, Any]] = []
        for g_khz, cut in ((2.0, 8), (7.0, 12)):
            task = ExactDynamicsTask(
                n_sites=2, g_khz=g_khz, t_max=0.4, n_steps=200,
                mode_basis="local", mode_cutoffs=(cut, cut), compute_entanglement=True,
            )
            res = _run_cached(task, cfg)
            ex2_rows.extend(res["rows"])
            print(f"  {task.slug} done ({res['wall_s']:.2f}s, tail={res['max_tail']:.1e})", flush=True)
        write_rows(BENCH_DIR / "exact_dynamics_n2.csv", ex2_rows)

        ex4_rows: list[dict[str, Any]] = []
        for g_khz, cuts in ((1.0, (4, 8, 5, 4)), (6.0, (5, 28, 7, 5))):
            task = ExactDynamicsTask(
                n_sites=4, g_khz=g_khz, t_max=0.4, n_steps=200,
                mode_basis="collective", mode_cutoffs=cuts, compute_entanglement=False,
            )
            res = _run_cached(task, cfg)
            ex4_rows.extend(res["rows"])
            print(f"  {task.slug} done ({res['wall_s']:.2f}s, dim={res['dim']}, tail={res['max_tail']:.1e})", flush=True)
        write_rows(BENCH_DIR / "exact_dynamics_n4.csv", ex4_rows)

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
        write_rows(BENCH_DIR / "hp_dynamics_n4_n16.csv", hp_rows)

    if do_uniform:
        print("=== Running Suite: uniform (SM Fig. S5) ===", flush=True)
        _uniform_scaling(cfg)

    if do_qpt:
        print("=== Running Suite: qpt ===", flush=True)
        n10_rows: list[dict[str, Any]] = []
        for shift in (-0.3, 0.0, +0.3):
            t_n10 = CalibratedQPTN10Task(trap_shift_khz=shift, max_bond=24)
            res = _run_cached(t_n10, cfg)
            n10_rows.extend(res["rows"])
            print(f"  {t_n10.slug} done ({res['wall_s']:.2f}s)", flush=True)
        write_rows(BENCH_DIR / "qpt_exp_n10_pairs.csv", n10_rows)

        size_rows: list[dict[str, Any]] = []
        for N in (2, 6, 10, 14, 16):
            g_grid = (
                (0.2, 0.5, 0.75, 0.90, 0.98, 1.02, 1.05, 1.08, 1.12, 1.16, 1.22, 1.30, 1.40, 1.50)
                if N == 2
                else (0.2, 0.5, 0.75, 0.90, 0.98, 1.02, 1.05, 1.08, 1.12, 1.16, 1.22, 1.30, 1.40)
            )
            t_sz = CalibratedQPTSizeTask(n_sites=N, g_ratios=g_grid, trap_shift_khz=0.0, max_bond=24)
            res = _run_cached(t_sz, cfg)
            size_rows.extend(res["rows"])
            print(f"  {t_sz.slug} done ({res['wall_s']:.2f}s)", flush=True)
        write_rows(BENCH_DIR / "qpt_exp_sizes.csv", size_rows)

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
        write_rows(BENCH_DIR / "td_ngsmps_n2.csv", td2_rows)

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
        write_rows(BENCH_DIR / "td_ngsmps_n4.csv", td4_rows)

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
        write_rows(BENCH_DIR / "td_ngsmps_n16.csv", td16_rows)
        write_rows(BENCH_DIR / "td_ngsmps_n16_collective.csv", td16_col_rows)

    if do_supp:
        print("=== Running Suite: supplement ===", flush=True)
        # 1. SM Fig. S2 mode calibration (< 0.1 s)
        with jax.enable_x64():
            s2_rows = _build_mode_calibration_s2()
        write_rows(BENCH_DIR / "mode_calibration_s2.csv", s2_rows)
        print("  mode_calibration_s2.csv written", flush=True)

        # 2. SM Fig. S6 & Fig. 2(f): ±300 Hz trap-shift bands for N in {2, 6, 10, 14, 16}
        existing_sizes = (
            _read_csv(BENCH_DIR / "qpt_exp_sizes.csv")
            if (BENCH_DIR / "qpt_exp_sizes.csv").exists()
            else []
        )
        band_rows: list[dict[str, Any]] = []
        have_nom: set[tuple[int, float]] = set()
        for r in existing_sizes:
            r_copy = dict(r)
            r_copy["trap_shift_khz"] = 0.0
            band_rows.append(r_copy)
            have_nom.add((int(r["n_sites"]), round(float(r["g_over_gc"]), 6)))

        for N in (2, 6, 10, 14, 16):
            g_grid = (
                (0.2, 0.5, 0.75, 0.90, 0.98, 1.02, 1.05, 1.08, 1.12, 1.16, 1.22, 1.30, 1.40, 1.50)
                if N == 2
                else (0.2, 0.5, 0.75, 0.90, 0.98, 1.02, 1.05, 1.08, 1.12, 1.16, 1.22, 1.30, 1.40)
            )
            missing_nom = tuple(g for g in g_grid if (N, round(g, 6)) not in have_nom)
            if missing_nom:
                t_nom = CalibratedQPTSizeTask(n_sites=N, g_ratios=missing_nom, trap_shift_khz=0.0, max_bond=24)
                res_n = _run_cached(t_nom, cfg)
                band_rows.extend(res_n["rows"])
                print(f"  {t_nom.slug} done ({res_n['wall_s']:.2f}s)", flush=True)
            for shift in (-0.3, +0.3):
                t_b = CalibratedQPTSizeTask(n_sites=N, g_ratios=g_grid, trap_shift_khz=shift, max_bond=24)
                res_b = _run_cached(t_b, cfg)
                band_rows.extend(res_b["rows"])
                print(f"  {t_b.slug} done ({res_b['wall_s']:.2f}s)", flush=True)
        band_rows.sort(key=lambda r: (int(r["n_sites"]), float(r["trap_shift_khz"]), float(r["g_over_gc"])))
        write_rows(BENCH_DIR / "qpt_exp_sizes_bands.csv", band_rows)

        # 3. SM Fig. S7: adiabatic forward-reverse quench GS (±300 Hz) + exact N=2 Fock ramp
        s7_gs_rows: list[dict[str, Any]] = []
        for N, gp in ((2, 5.40), (6, 5.20), (10, 5.18), (16, 5.06)):
            for shift in (-0.3, 0.0, +0.3):
                t_ad = AdiabaticQuenchGSTask(
                    n_sites=N, g_peak_khz=gp, trap_shift_khz=shift, n_grid=14, max_bond=24
                )
                res_ad = _run_cached(t_ad, cfg)
                s7_gs_rows.extend(res_ad["rows"])
                print(f"  {t_ad.slug} done ({res_ad['wall_s']:.2f}s)", flush=True)
        write_rows(BENCH_DIR / "adiabatic_quench_s7.csv", s7_gs_rows)

        s7_n2_rows: list[dict[str, Any]] = []
        for shift in (-0.3, 0.0, +0.3):
            t_f = AdiabaticQuenchN2FockTask(g_peak_khz=5.40, trap_shift_khz=shift, n_steps=200)
            res_f = _run_cached(t_f, cfg)
            s7_n2_rows.extend(res_f["rows"])
            print(f"  {t_f.slug} done ({res_f['wall_s']:.2f}s, tail={res_f['max_tail']:.1e})", flush=True)
        write_rows(BENCH_DIR / "adiabatic_quench_n2_fock.csv", s7_n2_rows)

        # 4. Fig. 3(f) + SM Fig. S8: N=4 local cutoff convergence (n_cut=6, 8, 10) & exact S(t)
        s8_rows: list[dict[str, Any]] = []
        s8_tasks = [
            ExactDynamicsTask(
                n_sites=4, g_khz=1.0, t_max=0.4, n_steps=200,
                mode_basis="local", mode_cutoffs=(7, 7, 7, 7), compute_entanglement=True,
            ),
            ExactDynamicsTask(
                n_sites=4, g_khz=6.0, t_max=0.5, n_steps=250,
                mode_basis="local", mode_cutoffs=(7, 7, 7, 7), compute_entanglement=True,
            ),
            ExactDynamicsTask(
                n_sites=4, g_khz=6.0, t_max=0.5, n_steps=250,
                mode_basis="local", mode_cutoffs=(9, 9, 9, 9), compute_entanglement=True,
            ),
            ExactDynamicsTask(
                n_sites=4, g_khz=6.0, t_max=0.5, n_steps=250,
                mode_basis="local", mode_cutoffs=(11, 11, 11, 11), compute_entanglement=False,
            ),
            ExactDynamicsTask(
                n_sites=4, g_khz=6.0, t_max=0.5, n_steps=250,
                mode_basis="collective", mode_cutoffs=(5, 28, 7, 5), compute_entanglement=False,
            ),
        ]
        for task in s8_tasks:
            res = _run_cached(task, cfg)
            s8_rows.extend(res["rows"])
            print(
                f"  {task.slug} done ({res['wall_s']:.2f}s, dim={res['dim']}, tail={res['max_tail']:.1e})",
                flush=True,
            )
        write_rows(BENCH_DIR / "exact_dynamics_n4_cutoff_s8.csv", s8_rows)

    if do_plot:
        print("=== Running Suite: plot ===", flush=True)
        with jax.enable_x64():
            plot_all_figures()

    print(f"Finished suite={cfg.suite!r} in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    run_cli(SuiteConfig, run_suite)
