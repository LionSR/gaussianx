r"""1-to-1 reproduction of Mendonça, Wang & Jachymski (arXiv:2607.17934, 2026).

*Variational non-Gaussian approach to interacting spin-boson models*

Reproduces 100% of the numerical figures (Figs. 2–8; Fig. 1 is a schematic):
  - Fig. 2: Pure Dicke model (J = 0, N in {10, 20, 30, 40, 60, 80, 100}, g in [0.2, 0.8])
    comparing GS, NGS, and exact/reference spin-boson solvers.
  - Fig. 3: Dicke–Ising Gaussian-limit phase diagram (a) with AFM-SP coexistence inset
    (J in [-0.38, -0.28], g in [0.26, 0.46]) and N = 100 observable cuts at
    (b) J = 0.4, (c) J = 0.8, (d) J = -0.8, and (e) J = -0.3.
  - Fig. 4: Quantitative NGS-DMRG accuracy at J = -0.8 across N = 10..100:
    (a) per-spin energy error vs g, (b) algebraic 1/N scaling vs N, (c) <n>/N vs g.
  - Fig. 5: Computational cost comparison at J = -0.8:
    (a) max MPS bond dimension chi vs g (N = 10..100),
    (b) exponential outer-loop convergence |E_i - E_{i+1}| at N = 100 (g = 0.7, 0.8, 0.9),
    (c) matched wall-time comparison (NGS-DMRG vs Reference DMRG, N = 100).
  - Fig. 6: Boson Fock truncation convergence |E_{n1} - E_{n2}| for Reference DMRG
    at N = 40, J = 0.8, g in [0.8, 1.2], n_max in {40, 60, 80, 100, 120, 160}.
  - Fig. 7: Expanded maximum MPS bond dimension chi vs g across all four regimes
    (a) J = 0.4, (b) J = 0.8, (c) J = -0.3, (d) J = -0.8 and N = 10..100.
  - Fig. 8: Expanded per-spin energy error |E_0 - E_0^ref| / N vs N across all four regimes.

Usage:
  OMP_NUM_THREADS=2 python benchmarks/dicke_ising/reproduce_2607_17934.py
  OMP_NUM_THREADS=2 python benchmarks/dicke_ising/reproduce_2607_17934.py --plot-only
  OMP_NUM_THREADS=2 python benchmarks/dicke_ising/reproduce_2607_17934.py --stages 1,2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
import platform
import time
from typing import Any

import jax
import numpy as np

import gaussianx as ng
from gaussianx.experiment import read_arrays, write_arrays
from gaussianx.models import dicke_ising as di
from gaussianx.tn import dicke_ising as tn_di


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
REPO_ROOT = HERE.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "mendonca_2026_dicke_ising"
ORIG_SRC_DIR = (
    Path(os.environ["GAUSSIANX_PAPERS_DIR"]) / "2607.17934"
    if os.environ.get("GAUSSIANX_PAPERS_DIR")
    else HERE / "_orig_paper_src"
)

# Published system sizes across Figs. 2, 4, 5, 7, 8
SIZES: tuple[int, ...] = (10, 20, 30, 40, 60, 80, 100)
FIG2_NMAX: dict[int, int] = {10: 40, 20: 40, 30: 60, 40: 60, 60: 80, 80: 100, 100: 140}

# Regime specifications matching Figs. 3(b-e), 4, 5, 7, 8
REGIME_SPECS: dict[str, dict[str, Any]] = {
    "J0p4": {
        "J": 0.4,
        "g_min": 0.4,
        "g_max": 1.2,
        "g_win": (0.72, 0.90),
        "g_lo_err": 0.4,
        "g_hi_err": 1.2,
        "n_max_by_N": {10: 40, 20: 60, 30: 80, 40: 110, 60: 150, 80: 190, 100: 230},
        "ref_max_bond": 128,
        "ngs_max_bond": 64,
        "normal_seed": "fm",
    },
    "J0p8": {
        "J": 0.8,
        "g_min": 0.8,
        "g_max": 1.2,
        "g_win": (0.98, 1.07),
        "g_lo_err": 0.8,
        "g_hi_err": 1.2,
        "n_max_by_N": {10: 40, 20: 60, 30: 80, 40: 110, 60: 150, 80: 190, 100: 230},
        "ref_max_bond": 128,
        "ngs_max_bond": 64,
        "normal_seed": "fm",
    },
    "Jm0p3": {
        "J": -0.3,
        "g_min": 0.25,
        "g_max": 0.40,
        "g_win": (0.295, 0.345),
        "g_lo_err": 0.25,
        "g_hi_err": 0.40,
        "n_max_by_N": {10: 20, 20: 24, 30: 28, 40: 32, 60: 40, 80: 48, 100: 56},
        "ref_max_bond": 192,
        "ngs_max_bond": 80,
        "normal_seed": "afm",
    },
    "Jm0p8": {
        "J": -0.8,
        "g_min": 0.7,
        "g_max": 0.9,
        "g_win": (0.76, 0.83),
        "g_lo_err": 0.7,
        "g_hi_err": 0.9,
        "n_max_by_N": {10: 30, 20: 60, 30: 80, 40: 120, 60: 140, 80: 160, 100: 180},
        "ref_max_bond": 160,
        "ngs_max_bond": 64,
        "normal_seed": "afm",
    },
}


def _make_regime_g_grid(spec: dict[str, Any]) -> np.ndarray:
    """Build a 21-point g grid including exact endpoints and dense coverage near g_c."""
    g_lo, g_hi = float(spec["g_min"]), float(spec["g_max"])
    w_lo, w_hi = float(spec["g_win"][0]), float(spec["g_win"][1])
    left = np.linspace(g_lo, w_lo, 6, endpoint=False)
    mid = np.linspace(w_lo, w_hi, 9, endpoint=False)
    right = np.linspace(w_hi, g_hi, 6)
    grid = np.unique(np.round(np.concatenate([left, mid, right]), 6))
    return grid


# Cached stage files.
CACHE_FILES = (
    "fig2_dicke.nc",
    "fig3a_phase_diagram.nc",
    "cuts_multi_N.nc",
    "fig5_conv_runtime.nc",
    "fig6_truncation.nc",
)
# N = 100 Gaussian-limit cuts of Fig. 3(b-e), by the name of their saved arrays
FIG3_CUTS = {"cut_Jp0d4": 0.4, "cut_Jp0d8": 0.8, "cut_Jm0d8": -0.8, "cut_Jm0d3": -0.3}
REGIME_FIELDS = (
    "e_ngs", "n_ngs", "mz_ngs", "ms2_ngs", "chi_ngs", "lam_ngs", "xi_ngs",
    "e_ref", "n_ref", "mz_ref", "ms2_ref", "chi_ref", "tail_ref",
)  # fmt: skip
# Dimension names of the cached arrays; each grid is the coordinate of the dimension it names.
# Arrays left out (wall times, N_pd and the DMRG cross-checks) are scalars.
FIG2_DIMS = (
    {"sizes": ("sizes",)}
    | {name: ("g_grid",) for name in ("g_grid", "e_gs", "n_gs", "mz_gs")}
    | {
        name: ("sizes", "g_grid")
        for name in ("e_ngs", "n_ngs", "mz_ngs", "lam_ngs", "xi_ngs", "e_ref", "n_ref", "mz_ref", "tail_ref")
    }
)
FIG3A_DIMS = (
    {name: ("J_fm_fo",) for name in ("J_fm_fo", "gc_fm_fo")}
    | {name: ("J_afm_coarse",) for name in ("J_afm_coarse", "gc_afm_coarse")}
    | {name: ("J_inset",) for name in ("J_inset", "inset_g_low", "inset_g_high")}
    | {f"{cut}_{field}": (f"{cut}_hx",) for cut in FIG3_CUTS for field in ("hx", "e", "mz", "ms2")}
)
MULTI_N_DIMS = (
    {"sizes": ("sizes",)}
    | {f"{rk}_g": (f"{rk}_g",) for rk in REGIME_SPECS}
    | {f"{rk}_{field}": ("sizes", f"{rk}_g") for rk in REGIME_SPECS for field in REGIME_FIELDS}
)
FIG6_DIMS = {"nmax_list": ("nmax_list",), "g_grid": ("g_grid",), "energies": ("nmax_list", "g_grid")}


# ---------------------------------------------------------------------------
# Stage 1: Fig. 2 — Pure Dicke model (N = 10..100, J = 0)
# ---------------------------------------------------------------------------


def run_stage1_fig2(*, force: bool = False) -> dict[str, Any]:
    """Compute Stage 1 (Fig. 2: pure Dicke model, exact S=N/2 NGS + Exact + MFT + DMRG check)."""
    out_path = DATA_DIR / "fig2_dicke.nc"
    if out_path.exists() and not force:
        d = read_arrays(out_path, as_dict=True)
        return {"wall_time": float(d["wall_time"]), "cached": True}

    t0 = time.perf_counter()
    g_grid = np.linspace(0.2, 0.8, 31)
    n_sizes = len(SIZES)
    n_g = len(g_grid)

    e_ngs = np.zeros((n_sizes, n_g), dtype=np.float64)
    n_ngs = np.zeros((n_sizes, n_g), dtype=np.float64)
    mz_ngs = np.zeros((n_sizes, n_g), dtype=np.float64)
    lam_ngs = np.zeros((n_sizes, n_g), dtype=np.float64)
    xi_ngs = np.zeros((n_sizes, n_g), dtype=np.float64)

    e_ref = np.zeros((n_sizes, n_g), dtype=np.float64)
    n_ref = np.zeros((n_sizes, n_g), dtype=np.float64)
    mz_ref = np.zeros((n_sizes, n_g), dtype=np.float64)
    tail_ref = np.zeros((n_sizes, n_g), dtype=np.float64)

    with jax.enable_x64():
        e_gs_arr, n_gs_arr, mz_gs_arr = di.dicke_mft_observables(g_grid, omega=1.0, eps=1.0)
        e_gs = np.asarray(e_gs_arr, dtype=np.float64)
        n_gs = np.asarray(n_gs_arr, dtype=np.float64)
        mz_gs = np.asarray(mz_gs_arr, dtype=np.float64)

        for iN, N in enumerate(SIZES):
            spin_solver = di.exact_dicke_spin_solver(N)
            n_max = FIG2_NMAX[N]
            for ig, g in enumerate(g_grid):
                m = di.DickeIsingModel(n_sites=N, g=float(g), J=0.0, omega=1.0, eps=1.0)
                r_ngs = di.solve_dicke_ising_ngs(
                    m, spin_solver, mode="ngs", multi_start=True, tol=1e-12, max_iter=80
                )
                r_ex = di.solve_dicke_exact(N, float(g), omega=1.0, eps=1.0, n_max=n_max)
                e_ngs[iN, ig] = r_ngs.aux["energy_per_spin"]
                n_ngs[iN, ig] = r_ngs.aux["n_per_spin"]
                mz_ngs[iN, ig] = r_ngs.aux["mz"]
                lam_ngs[iN, ig] = r_ngs.value["lam"]
                xi_ngs[iN, ig] = r_ngs.value["xi"]
                e_ref[iN, ig] = r_ex.energy_per_spin
                n_ref[iN, ig] = r_ex.n_per_spin
                mz_ref[iN, ig] = r_ex.mz
                tail_ref[iN, ig] = r_ex.cutoff_tail

        # Cross-check N=10 at g=0.6 with actual quimb DMRG2 (NGS-DMRG and Reference DMRG)
        m10 = di.DickeIsingModel(n_sites=10, g=0.6, J=0.0, omega=1.0, eps=1.0)
        dmrg_ngs10 = di.solve_dicke_ising_ngs(
            m10,
            tn_di.make_dicke_ising_dmrg_spin_solver(10, pbc=True, max_bond=32, cutoff=1e-11, tol=1e-10),
            mode="ngs",
            multi_start=True,
            tol=1e-10,
        )
        dmrg_ref10 = tn_di.solve_dicke_ising_reference_dmrg(
            10, g=0.6, J=0.0, n_max=40, pbc=True, max_bond=64, cutoff=1e-11, tol=1e-10
        )
        ig06 = int(np.argmin(np.abs(g_grid - 0.6)))
        dmrg_check_ngs_diff = abs(dmrg_ngs10.aux["energy_per_spin"] - e_ngs[0, ig06])
        dmrg_check_ref_diff = abs(dmrg_ref10.energy_per_spin - e_ref[0, ig06])

    wall = time.perf_counter() - t0
    data = dict(
        sizes=np.array(SIZES, dtype=np.int64),
        g_grid=g_grid,
        e_gs=e_gs,
        n_gs=n_gs,
        mz_gs=mz_gs,
        e_ngs=e_ngs,
        n_ngs=n_ngs,
        mz_ngs=mz_ngs,
        lam_ngs=lam_ngs,
        xi_ngs=xi_ngs,
        e_ref=e_ref,
        n_ref=n_ref,
        mz_ref=mz_ref,
        tail_ref=tail_ref,
        dmrg_check_ngs_diff=np.array(dmrg_check_ngs_diff),
        dmrg_check_ref_diff=np.array(dmrg_check_ref_diff),
        wall_time=np.array(wall),
    )
    write_arrays(out_path, data, FIG2_DIMS)
    print(
        f"[Stage 1: Fig. 2 Dicke] done in {wall:.2f}s | max tail={np.max(tail_ref):.2e} | "
        f"N=10 g=0.6 quimb-vs-sym diff: NGS={dmrg_check_ngs_diff:.2e}, Ref={dmrg_check_ref_diff:.2e}",
        flush=True,
    )
    return {
        "wall_time": wall,
        "cached": False,
        "max_tail": float(np.max(tail_ref)),
        "dmrg_check_ngs_diff": float(dmrg_check_ngs_diff),
        "dmrg_check_ref_diff": float(dmrg_check_ref_diff),
    }


# ---------------------------------------------------------------------------
# Stage 2: Fig. 3(a) — Gaussian-limit Dicke–Ising phase diagram & inset
# ---------------------------------------------------------------------------


def _solve_phase_slice_worker(task: tuple[float, int, np.ndarray]) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Worker: compute mixed-field Ising e_spin(h_x; J), mz(h_x), ms2(h_x) on a PBC ring."""
    J_val, N, hxs = task
    es = np.empty(len(hxs), dtype=np.float64)
    mzs = np.empty(len(hxs), dtype=np.float64)
    ms2s = np.empty(len(hxs), dtype=np.float64)
    # Warm-start in two directions (small hx from AFM/FM, large hx from sx_plus) and pick min E
    p_up = tn_di.make_spin_seed_mps(N, "afm" if J_val < -0.25 else "fm")
    e_up = np.empty(len(hxs), dtype=np.float64)
    mz_up = np.empty(len(hxs), dtype=np.float64)
    ms2_up = np.empty(len(hxs), dtype=np.float64)
    for i, hx in enumerate(hxs):
        r = tn_di.solve_ising_mixed_field_dmrg(
            N,
            J=float(J_val),
            h_x=float(hx),
            eps=1.0,
            pbc=True,
            max_bond=48,
            cutoff=1e-9,
            tol=1e-9,
            max_sweeps=14,
            p0=p_up,
            return_mps=True,
        )
        p_up = r.mps
        e_up[i], mz_up[i], ms2_up[i] = r.energy_per_spin, r.mz, r.ms2

    p_dn = tn_di.make_spin_seed_mps(N, "sx_plus")
    for i in range(len(hxs) - 1, -1, -1):
        hx = hxs[i]
        r = tn_di.solve_ising_mixed_field_dmrg(
            N,
            J=float(J_val),
            h_x=float(hx),
            eps=1.0,
            pbc=True,
            max_bond=48,
            cutoff=1e-9,
            tol=1e-9,
            max_sweeps=14,
            p0=p_dn,
            return_mps=True,
        )
        p_dn = r.mps
        if r.energy_per_spin < e_up[i]:
            es[i], mzs[i], ms2s[i] = r.energy_per_spin, r.mz, r.ms2
        else:
            es[i], mzs[i], ms2s[i] = e_up[i], mz_up[i], ms2_up[i]
    return float(J_val), es, mzs, ms2s


def run_stage2_phase_diagram(*, workers: int = 4, force: bool = False) -> dict[str, Any]:
    """Compute Stage 2 (Fig. 3a Gaussian-limit phase diagram + AFM-SP inset + N=100 GS cuts)."""
    out_path = DATA_DIR / "fig3a_phase_diagram.nc"
    if out_path.exists() and not force:
        d = read_arrays(out_path, as_dict=True)
        return {"wall_time": float(d["wall_time"]), "cached": True}

    t0 = time.perf_counter()
    N_pd = 60

    # 1. FM first-order side: J in (0.5, 1.0]
    J_fm_fo = np.array([0.52, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    hx_fm = np.concatenate([[0.0], np.linspace(0.05, 0.30, 6), np.linspace(0.40, 2.20, 19)])

    # 2. AFM coarse side: J in [-1.0, -0.40]
    J_afm_coarse = np.array([-1.00, -0.90, -0.80, -0.70, -0.60, -0.50, -0.45, -0.40])
    hx_afm_coarse = np.concatenate([[0.0], np.linspace(0.05, 0.45, 7), np.linspace(0.55, 1.85, 14)])

    # 3. AFM-SP coexistence inset window: J in [-0.38, -0.26]
    J_inset = np.array([-0.38, -0.36, -0.34, -0.33, -0.32, -0.31, -0.30, -0.29, -0.28, -0.27, -0.26])
    hx_inset = np.concatenate([np.linspace(0.0, 0.24, 25), np.linspace(0.28, 0.88, 13)])

    # 4. Also compute high-resolution N=100 GS mixed-field curves for the 4 Fig. 3(b-e) cuts!
    J_cuts = list(FIG3_CUTS.values())
    hx_cuts = {
        0.4: np.concatenate([np.linspace(0.0, 0.30, 13), np.linspace(0.35, 3.00, 28)]),
        0.8: np.concatenate([np.linspace(0.0, 0.25, 8), np.linspace(0.35, 3.00, 28)]),
        -0.8: np.concatenate([np.linspace(0.0, 0.25, 8), np.linspace(0.35, 1.90, 24)]),
        -0.3: np.concatenate([np.linspace(0.0, 0.24, 25), np.linspace(0.28, 0.85, 16)]),
    }

    tasks: list[tuple[str, float, int, np.ndarray]] = []
    for Jv in J_fm_fo:
        tasks.append(("fm_fo", float(Jv), N_pd, hx_fm))
    for Jv in J_afm_coarse:
        tasks.append(("afm_c", float(Jv), N_pd, hx_afm_coarse))
    for Jv in J_inset:
        tasks.append(("inset", float(Jv), N_pd, hx_inset))
    for Jv in J_cuts:
        tasks.append(("cut100", float(Jv), 100, hx_cuts[Jv]))

    worker_args = [(t[1], t[2], t[3]) for t in tasks]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_solve_phase_slice_worker, worker_args))
    else:
        results = [_solve_phase_slice_worker(a) for a in worker_args]

    with jax.enable_x64():
        from scipy.interpolate import CubicSpline

        g_scan = np.linspace(0.005, 1.25, 2500)
        fm_fo_gc = []
        afm_c_gc = []
        inset_g_low = []
        inset_g_high = []
        cut_data: dict[str, dict[str, np.ndarray]] = {}

        for (tag, Jv, _, hxs), (_, es, mzs, ms2s) in zip(tasks, results):
            if tag == "cut100":
                key = next(name for name, J in FIG3_CUTS.items() if J == Jv)
                cut_data[key] = {"hx": hxs, "e": es, "mz": mzs, "ms2": ms2s}
                continue

            # Even-symmetric CubicSpline in u = h_x^2 preserves exact de/dh_x = 0 at h_x = 0
            hx_fine = np.linspace(float(hxs[0]), float(hxs[-1]), 1601)
            cs_e = CubicSpline(hxs**2, es)
            es_fine = cs_e(hx_fine**2)
            ms2_fine = np.interp(hx_fine, hxs, ms2s)

            idx, hx_opt, _, n_opt = di.gaussian_effective_energy_curve(hx_fine, es_fine, g_scan)
            idx_np = np.asarray(idx, dtype=np.int64)
            n_np = np.asarray(n_opt, dtype=np.float64)
            ms2_g = ms2_fine[idx_np]

            sp_idx = np.where(n_np > 1e-4)[0]
            g_sp = float(g_scan[sp_idx[0]]) if sp_idx.size > 0 else float("nan")

            if tag == "fm_fo":
                fm_fo_gc.append(g_sp)
            elif tag == "afm_c":
                afm_c_gc.append(g_sp)
            elif tag == "inset":
                g_spinodal = float(di.dicke_ising_afm_spinodal_g(Jv))
                pm_idx = np.where(ms2_g < 0.30)[0]
                g_pm = float(g_scan[pm_idx[0]]) if pm_idx.size > 0 else g_sp
                inset_g_low.append(min(g_spinodal, g_pm))
                inset_g_high.append(g_pm)

    wall = time.perf_counter() - t0
    save_dict: dict[str, Any] = {
        "N_pd": np.array(N_pd),
        "J_fm_fo": J_fm_fo,
        "gc_fm_fo": np.array(fm_fo_gc, dtype=np.float64),
        "J_afm_coarse": J_afm_coarse,
        "gc_afm_coarse": np.array(afm_c_gc, dtype=np.float64),
        "J_inset": J_inset,
        "inset_g_low": np.array(inset_g_low, dtype=np.float64),
        "inset_g_high": np.array(inset_g_high, dtype=np.float64),
        "wall_time": np.array(wall),
    }
    for key, sub in cut_data.items():
        for field in ("hx", "e", "mz", "ms2"):
            save_dict[f"{key}_{field}"] = sub[field]
    write_arrays(out_path, save_dict, FIG3A_DIMS)
    print(
        f"[Stage 2: Fig. 3a Phase Diagram] done in {wall:.2f}s | "
        f"J=+0.8 gc={fm_fo_gc[6]:.4f}, J=-0.8 gc={afm_c_gc[2]:.4f}, "
        f"J=-0.30 AFM-SP=[{inset_g_low[6]:.4f}, {inset_g_high[6]:.4f}]",
        flush=True,
    )
    return {
        "wall_time": wall,
        "cached": False,
        "gc_J0p8": float(fm_fo_gc[6]),
        "gc_Jm0p8": float(afm_c_gc[2]),
        "afm_sp_Jm0p30": [float(inset_g_low[6]), float(inset_g_high[6])],
    }


# ---------------------------------------------------------------------------
# Stage 3: Unified Multi-N Dicke–Ising Sweep (Figs. 3(b-e), 4, 5a, 7, 8)
# ---------------------------------------------------------------------------


def _run_regime_size_worker(task: tuple[str, int]) -> tuple[str, int, dict[str, np.ndarray]]:
    """Worker: run full g-sweep of NGS-DMRG and Reference DMRG for one (regime, N)."""
    reg_key, N = task
    spec = REGIME_SPECS[reg_key]
    J_val = float(spec["J"])
    g_grid = _make_regime_g_grid(spec)
    w_lo, w_hi = float(spec["g_win"][0]), float(spec["g_win"][1])
    n_max = int(spec["n_max_by_N"][N])
    ref_mb = int(spec["ref_max_bond"])
    ngs_mb = int(spec["ngs_max_bond"])
    norm_seed = str(spec["normal_seed"])
    n_g = len(g_grid)

    e_ngs = np.full(n_g, np.inf, dtype=np.float64)
    n_ngs = np.zeros(n_g, dtype=np.float64)
    mz_ngs = np.zeros(n_g, dtype=np.float64)
    ms2_ngs = np.zeros(n_g, dtype=np.float64)
    chi_ngs = np.zeros(n_g, dtype=np.int64)
    lam_ngs = np.zeros(n_g, dtype=np.float64)
    xi_ngs = np.zeros(n_g, dtype=np.float64)

    e_ref = np.full(n_g, np.inf, dtype=np.float64)
    n_ref = np.zeros(n_g, dtype=np.float64)
    mz_ref = np.zeros(n_g, dtype=np.float64)
    ms2_ref = np.zeros(n_g, dtype=np.float64)
    chi_ref = np.zeros(n_g, dtype=np.int64)
    tail_ref = np.zeros(n_g, dtype=np.float64)

    with jax.enable_x64():
        # --- 1. NGS-DMRG: upward (normal branch) + downward (superradiant branch) ---
        # Upward branch covers g <= w_hi
        psi_up = tn_di.make_spin_seed_mps(N, norm_seed)
        lam_up, xi_up, sx_up = 0.35, 0.05, 0.0
        for ig, g in enumerate(g_grid):
            if g > w_hi + 1e-9:
                break
            m = di.DickeIsingModel(n_sites=N, g=float(g), J=J_val, omega=1.0, eps=1.0, pbc=True)
            solver = tn_di.make_dicke_ising_dmrg_spin_solver(
                N, pbc=True, max_bond=ngs_mb, cutoff=1e-8, tol=1e-8, max_sweeps=8
            )
            r = di.solve_dicke_ising_ngs(
                m,
                solver,
                mode="ngs",
                lam_init=lam_up,
                xi_init=xi_up,
                Sx_init=sx_up,
                init_spin_state=psi_up,
                tol=1e-8,
                max_iter=15,
            )
            psi_up, lam_up, xi_up, sx_up = r.value["spin_state"], r.value["lam"], r.value["xi"], r.aux["Sx_s"]
            if r.aux["energy_per_spin"] < e_ngs[ig]:
                e_ngs[ig] = r.aux["energy_per_spin"]
                n_ngs[ig] = r.aux["n_per_spin"]
                mz_ngs[ig] = r.aux["mz"]
                ms2_ngs[ig] = r.aux["ms2"]
                chi_ngs[ig] = r.aux["max_bond"]
                lam_ngs[ig] = r.value["lam"]
                xi_ngs[ig] = r.value["xi"]

        # Downward branch covers g >= w_lo
        psi_dn = tn_di.make_spin_seed_mps(N, "sx_plus")
        lam_dn, xi_dn, sx_dn = 0.2, 0.02, 0.45 * N
        for ig in range(n_g - 1, -1, -1):
            g = g_grid[ig]
            if g < w_lo - 1e-9:
                break
            m = di.DickeIsingModel(n_sites=N, g=float(g), J=J_val, omega=1.0, eps=1.0, pbc=True)
            solver = tn_di.make_dicke_ising_dmrg_spin_solver(
                N, pbc=True, max_bond=ngs_mb, cutoff=1e-8, tol=1e-8, max_sweeps=8
            )
            r = di.solve_dicke_ising_ngs(
                m,
                solver,
                mode="ngs",
                lam_init=lam_dn,
                xi_init=xi_dn,
                Sx_init=sx_dn,
                init_spin_state=psi_dn,
                tol=1e-8,
                max_iter=15,
            )
            psi_dn, lam_dn, xi_dn, sx_dn = r.value["spin_state"], r.value["lam"], r.value["xi"], r.aux["Sx_s"]
            if r.aux["energy_per_spin"] < e_ngs[ig]:
                e_ngs[ig] = r.aux["energy_per_spin"]
                n_ngs[ig] = r.aux["n_per_spin"]
                mz_ngs[ig] = r.aux["mz"]
                ms2_ngs[ig] = r.aux["ms2"]
                chi_ngs[ig] = r.aux["max_bond"]
                lam_ngs[ig] = r.value["lam"]
                xi_ngs[ig] = r.value["xi"]

        # --- 2. Reference Spin-Boson DMRG: upward + downward across transition window ---
        p_sb_up = tn_di.make_spin_boson_seed_mps(N, n_max, kind=norm_seed)
        for ig, g in enumerate(g_grid):
            if g > w_hi + 1e-9:
                break
            # Use random seed on small N (N<=30) to capture exact Z2-even ground state & entanglement cusp
            use_p0 = None if (N <= 20 and w_lo <= g <= w_hi) else p_sb_up
            r = tn_di.solve_dicke_ising_reference_dmrg(
                N,
                g=float(g),
                J=J_val,
                n_max=n_max,
                pbc=True,
                max_bond=ref_mb,
                cutoff=1e-8,
                tol=1e-8,
                max_sweeps=10,
                p0=use_p0,
                seed=42 + ig,
                return_mps=True,
            )
            p_sb_up = r.mps
            if r.energy_per_spin < e_ref[ig]:
                e_ref[ig] = r.energy_per_spin
                n_ref[ig] = r.n_per_spin
                mz_ref[ig] = r.mz
                ms2_ref[ig] = r.ms2
                chi_ref[ig] = r.max_bond
                tail_ref[ig] = r.cutoff_tail

        # Downward branch seeded from superradiant coherent state at g_max
        alpha_est = -math.sqrt(max(0.05, float(n_ngs[-1])) * N)
        p_sb_dn = tn_di.make_spin_boson_seed_mps(N, n_max, kind="superradiant", alpha=alpha_est)
        for ig in range(n_g - 1, -1, -1):
            g = g_grid[ig]
            if g < w_lo - 1e-9:
                break
            r = tn_di.solve_dicke_ising_reference_dmrg(
                N,
                g=float(g),
                J=J_val,
                n_max=n_max,
                pbc=True,
                max_bond=ref_mb,
                cutoff=1e-8,
                tol=1e-8,
                max_sweeps=10,
                p0=p_sb_dn,
                seed=142 + ig,
                return_mps=True,
            )
            p_sb_dn = r.mps
            if r.energy_per_spin < e_ref[ig]:
                e_ref[ig] = r.energy_per_spin
                n_ref[ig] = r.n_per_spin
                mz_ref[ig] = r.mz
                ms2_ref[ig] = r.ms2
                chi_ref[ig] = r.max_bond
                tail_ref[ig] = r.cutoff_tail

    return (
        reg_key,
        N,
        {
            "g_grid": g_grid,
            "e_ngs": e_ngs,
            "n_ngs": n_ngs,
            "mz_ngs": mz_ngs,
            "ms2_ngs": ms2_ngs,
            "chi_ngs": chi_ngs,
            "lam_ngs": lam_ngs,
            "xi_ngs": xi_ngs,
            "e_ref": e_ref,
            "n_ref": n_ref,
            "mz_ref": mz_ref,
            "ms2_ref": ms2_ref,
            "chi_ref": chi_ref,
            "tail_ref": tail_ref,
        },
    )


def run_stage3_multi_N(*, workers: int = 4, force: bool = False) -> dict[str, Any]:
    """Compute Stage 3: Unified multi-N Dicke–Ising sweep across all 4 regimes & 7 sizes."""
    out_path = DATA_DIR / "cuts_multi_N.nc"
    if out_path.exists() and not force:
        d = read_arrays(out_path, as_dict=True)
        return {"wall_time": float(d["wall_time"]), "cached": True}

    t0 = time.perf_counter()
    # Order largest N first so parallel workers load-balance optimally
    tasks = [(rk, N) for N in reversed(SIZES) for rk in REGIME_SPECS]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_run_regime_size_worker, tasks))
    else:
        results = [_run_regime_size_worker(t) for t in tasks]

    # Assemble structured arrays per regime
    save_dict: dict[str, Any] = {"sizes": np.array(SIZES, dtype=np.int64)}
    by_key = {(rk, N): payload for rk, N, payload in results}
    max_tail_all = 0.0
    for rk in REGIME_SPECS:
        g_grid = _make_regime_g_grid(REGIME_SPECS[rk])
        save_dict[f"{rk}_g"] = g_grid
        for field in REGIME_FIELDS:
            arr = np.stack([by_key[(rk, N)][field] for N in SIZES], axis=0)
            save_dict[f"{rk}_{field}"] = arr
            if field == "tail_ref":
                max_tail_all = max(max_tail_all, float(np.max(arr)))

    wall = time.perf_counter() - t0
    save_dict["wall_time"] = np.array(wall)
    write_arrays(out_path, save_dict, MULTI_N_DIMS)
    print(
        f"[Stage 3: Multi-N 4-Regime Sweep] done in {wall:.2f}s | max Fock tail={max_tail_all:.2e}",
        flush=True,
    )
    return {"wall_time": wall, "cached": False, "max_tail": max_tail_all}


# ---------------------------------------------------------------------------
# Stage 4: Fig. 5(b, c) — Outer-loop convergence & matched runtime benchmark
# ---------------------------------------------------------------------------


# Published Fig. 5(c) protocol: N = 100, J = -0.8, three couplings, 500 random realizations per bar.
FIG5_N, FIG5_J, FIG5_GS, FIG5_TRIALS = 100, -0.8, (0.7, 0.8, 0.9), 500
FIG5_SHARD_DIR = DATA_DIR / "fig5_runtime_shards"
# Footnote 1: at least ten DMRG sweeps; quimb counts one sweep per direction.
FIG5_MIN_HALF_SWEEPS, FIG5_MAX_HALF_SWEEPS = 20, 60
FIG5_DMRG = dict(cutoff=1e-8, tol=1e-8, max_sweeps=FIG5_MAX_HALF_SWEEPS)
FIG5_NGS_MAX_ITER = 20
# Saved columns of a timing shard; flags are 1.0 (converged), 0.0 (stopped at a cap) or nan (not reported).
FIG5_NGS_COLUMNS = ("t_ngs", "e_ngs", "chi_ngs", "ngs_converged", "ngs_spin_converged", "ngs_iters")
FIG5_REF_COLUMNS = ("t_ref", "e_ref", "chi_ref", "ref_converged")


@dataclass(frozen=True)
class Fig5Runs:
    """One kind of timed Fig. 5(c) run: saved-key prefix, columns, realizations per g and job-array shards."""

    prefix: str
    columns: tuple[str, ...]
    trials: int
    shards: int


# "uniform": NGS-DMRG from one start window at every g, paired with the seeded reference;
# "random": the reference from a random MPS (the paper's Footnote 1);
# "phase": NGS-DMRG from a start window informed by the phase at each g (the paper gives none).
FIG5_RUNS = {
    "uniform": Fig5Runs("", FIG5_NGS_COLUMNS + FIG5_REF_COLUMNS, FIG5_TRIALS, 150),
    "random": Fig5Runs("random_", FIG5_REF_COLUMNS, FIG5_TRIALS, 50),
    "phase": Fig5Runs("phase_", FIG5_NGS_COLUMNS, 100, 30),
}


def _trace_key(g: float) -> str:
    return f"trace_g{g:.1f}".replace(".", "p")


# Dimension names of the cached arrays: each kind of run has its own realizations and each
# convergence trace its own number of outer iterations. The other arrays are scalars.
FIG5_DIMS = (
    {"gs": ("gs",)}
    | {runs.prefix + name: ("gs", runs.prefix + "trial") for runs in FIG5_RUNS.values() for name in runs.columns}
    | {key: (f"{key}_iteration",) for key in map(_trace_key, FIG5_GS)}
)


def _flag(value: bool | None) -> float:
    return np.nan if value is None else float(value)


def _fig5_seed(ig: int, tr: int) -> int:
    return 700 + 10_000 * ig + tr


def _fig5_ngs_trial(ig: int, tr: int, l0: float, sx0: float, n_sites: int = FIG5_N) -> tuple[float, ...]:
    """One timed NGS-DMRG run from the start `(l0, sx0)`, in `FIG5_NGS_COLUMNS` order.

    Footnote 1 protocol: random initial MPS, cutoff = tol = 1e-8 and at least
    `FIG5_MIN_HALF_SWEEPS` half-sweeps on the first DMRG solve; warm-started later solves run at
    least one full sweep so that each reports convergence.
    """
    N, g = n_sites, FIG5_GS[ig]
    m = di.DickeIsingModel(n_sites=N, g=g, J=FIG5_J, omega=1.0, eps=1.0, pbc=True)
    opts = FIG5_DMRG | dict(max_bond=128, seed=_fig5_seed(ig, tr))
    first_solve = tn_di.make_dicke_ising_dmrg_spin_solver(N, min_sweeps=FIG5_MIN_HALF_SWEEPS, **opts)
    warm_solve = tn_di.make_dicke_ising_dmrg_spin_solver(N, min_sweeps=2, **opts)

    def _timed_spin_solver(eff: Any, prev_state: Any = None) -> tn_di.DickeIsingMPSMoments:
        return (first_solve if prev_state is None else warm_solve)(eff, prev_state)

    t_ngs0 = time.perf_counter()
    r_ngs = di.solve_dicke_ising_ngs(
        m, _timed_spin_solver, mode="ngs", lam_init=l0, xi_init=0.0, Sx_init=sx0, tol=1e-8,
        max_iter=FIG5_NGS_MAX_ITER,
    )
    t_ngs = time.perf_counter() - t_ngs0
    return (
        t_ngs, r_ngs.aux["energy_per_spin"], r_ngs.aux["max_bond"], _flag(r_ngs.converged),
        _flag(r_ngs.aux["spin_solves_converged"]), r_ngs.steps,
    )


def _fig5_reference_trial(ig: int, tr: int, n_sites: int = FIG5_N, *, seeded: bool) -> tuple[float, ...]:
    """Timed Reference DMRG at the published N = 100 cutoff n_max = 350, in `FIG5_REF_COLUMNS` order.

    `seeded=False` starts from a random MPS as in the paper's Footnote 1; `seeded=True` starts
    the superradiant couplings (g >= 0.8) from a symmetry-broken coherent seed.
    """
    N, g = n_sites, FIG5_GS[ig]
    p0_ref = None
    if seeded and g >= 0.8:
        a_val = -math.sqrt((0.48 if g == 0.8 else 0.68) * N)
        p0_ref = tn_di.make_spin_boson_seed_mps(N, 350, kind="superradiant", alpha=a_val)
    r_ref = tn_di.solve_dicke_ising_reference_dmrg(
        N, g=g, J=FIG5_J, n_max=350, pbc=True, max_bond=200, min_sweeps=FIG5_MIN_HALF_SWEEPS,
        p0=p0_ref, seed=_fig5_seed(ig, tr), **FIG5_DMRG,
    )
    return r_ref.wall_time, r_ref.energy_per_spin, r_ref.max_bond, _flag(r_ref.converged)


def _fig5_initial_guesses(kind: str, trials: int) -> np.ndarray:
    """Random (lambda, S^x) starts of every (g, realization), the same stream for any sharding.

    lambda is drawn from [0.15, 0.55]. In the "phase" window S^x is drawn from [0, 0.15 N] at
    g = 0.7 and from [0.30 N, 0.48 N] at g = 0.8, 0.9, that is, near the known order parameter of
    each phase; otherwise it is drawn from [0, N/2] at every g.
    """
    u = np.random.default_rng(500).random((len(FIG5_GS), trials, 2))
    if kind == "phase":
        lo, hi = np.array([[0.0, 0.15] if g == 0.7 else [0.30, 0.48] for g in FIG5_GS]).T[..., None]
    else:
        lo, hi = 0.0, 0.5
    return np.stack([0.15 + 0.4 * u[..., 0], FIG5_N * (lo + (hi - lo) * u[..., 1])], axis=-1).reshape(-1, 2)


def _fig5_shard_path(kind: str, shard: int) -> Path:
    runs = FIG5_RUNS[kind]
    name = f"{kind}_hs{FIG5_MIN_HALF_SWEEPS}_trials{runs.trials}_shard{shard:04d}of{runs.shards}.npz"
    return FIG5_SHARD_DIR / name


def _fig5_row(kind: str, k: int, starts: np.ndarray) -> tuple[float, ...]:
    ig, tr = divmod(int(k), FIG5_RUNS[kind].trials)
    if kind == "random":
        return _fig5_reference_trial(ig, tr, seeded=False)
    ngs = _fig5_ngs_trial(ig, tr, *starts[k])
    return ngs + _fig5_reference_trial(ig, tr, seeded=True) if kind == "uniform" else ngs


def run_fig5_runtime_shard(kind: str, shard: int) -> Path:
    """Time every `shards`-th (g, realization) run of one `FIG5_RUNS` kind and save the rows; skip if saved."""
    path = _fig5_shard_path(kind, shard)
    if path.exists():
        return path
    runs = FIG5_RUNS[kind]
    flat = np.arange(shard, len(FIG5_GS) * runs.trials, runs.shards)
    starts = _fig5_initial_guesses(kind, runs.trials)
    with jax.enable_x64():
        # Warm up the JAX and quimb/numba compilation (N = 10) before the timed trials of each shard.
        for ig in range(len(FIG5_GS)):
            _fig5_ngs_trial(ig, 0, 0.3, 2.0, n_sites=10)
            _fig5_reference_trial(ig, 0, n_sites=10, seeded=False)
        rows = np.array([_fig5_row(kind, k, starts) for k in flat])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, flat=flat, rows=rows)
    return path


def _fig5_convergence_traces() -> dict[str, np.ndarray]:
    """Fig. 5(b): outer-loop energy differences from moderate non-optimal starts at N = 100."""
    N, traces = FIG5_N, {}
    with jax.enable_x64():
        for ig, g in enumerate(FIG5_GS):
            m = di.DickeIsingModel(n_sites=N, g=g, J=FIG5_J, omega=1.0, eps=1.0, pbc=True)
            # At g=0.8 (just above first-order gc=0.791), start near superradiant phase so trace
            # tracks true ground-state convergence; at g=0.7 normal, at g=0.9 superradiant.
            init_sx = 0.05 * N if g == 0.7 else (0.35 * N if g == 0.8 else 0.15 * N)
            init_lam = 0.6 if g == 0.7 else (0.55 if g == 0.8 else 0.7)
            init_psi = tn_di.make_spin_seed_mps(N, "afm" if g == 0.7 else "sx_plus")
            solver_tr = tn_di.make_dicke_ising_dmrg_spin_solver(
                N, pbc=True, max_bond=96, cutoff=1e-8, tol=1e-9, max_sweeps=15, seed=200 + ig
            )
            res_tr = di.solve_dicke_ising_ngs(
                m, solver_tr, mode="ngs", lam_init=init_lam, xi_init=0.0, Sx_init=init_sx,
                init_spin_state=init_psi, tol=1e-9, max_iter=22,
            )
            traces[_trace_key(g)] = np.array(res_tr.aux["delta_energy_history"], dtype=np.float64)
    return traces


def run_stage4_fig5_bench(*, force: bool = False) -> dict[str, Any]:
    """Compute Stage 4: Fig. 5(b) outer-loop convergence & Fig. 5(c) matched runtime at N=100, J=-0.8.

    Each kind of timed run in `FIG5_RUNS` is split into checkpoint files (a job array runs
    `--fig5-runs KIND --fig5-shard i`); missing shards are computed here. The convergence
    traces of an existing file are kept unless `force`.
    """
    out_path = DATA_DIR / "fig5_conv_runtime.nc"
    old = read_arrays(out_path, as_dict=True) if out_path.exists() else {}
    if not force and old.get("min_half_sweeps") == FIG5_MIN_HALF_SWEEPS and "phase_t_ngs" in old:
        return {"wall_time": float(old["wall_time"]), "cached": True}

    t0 = time.perf_counter()
    traces = {} if force else {k: v for k, v in old.items() if k.startswith("trace_")}
    traces = traces or _fig5_convergence_traces()
    trace_wall = time.perf_counter() - t0

    def _table(kind: str) -> dict[str, np.ndarray]:
        runs = FIG5_RUNS[kind]
        flat, rows = [], []
        for shard in range(runs.shards):
            with np.load(run_fig5_runtime_shard(kind, shard)) as d:
                flat.append(d["flat"])
                rows.append(d["rows"])
        table = np.empty((len(FIG5_GS) * runs.trials, len(runs.columns)))
        table[np.concatenate(flat)] = np.concatenate(rows)
        table = table.reshape(len(FIG5_GS), runs.trials, -1)
        return {runs.prefix + name: table[..., i] for i, name in enumerate(runs.columns)}

    data = {k: v for kind in FIG5_RUNS for k, v in _table(kind).items()}
    # Serial compute time of the stage: traces (if recomputed here) plus every timed trial.
    wall = trace_wall + float(sum(data[k].sum() for k in ("t_ngs", "t_ref", "random_t_ref", "phase_t_ngs")))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stored = dict(gs=np.array(FIG5_GS), min_half_sweeps=np.array(FIG5_MIN_HALF_SWEEPS), wall_time=np.array(wall))
    write_arrays(out_path, stored | data | traces, FIG5_DIMS)
    medians = {k: np.median(data[k], axis=1).round(2) for k in ("t_ngs", "phase_t_ngs", "t_ref", "random_t_ref")}
    print(f"[Stage 4: Fig. 5b/c Bench] median times {medians}", flush=True)
    return {"wall_time": wall, "cached": False}


# ---------------------------------------------------------------------------
# Stage 5: Fig. 6 — Boson truncation convergence (N = 40, J = 0.8)
# ---------------------------------------------------------------------------


def _run_truncation_worker(n_max: int) -> tuple[int, np.ndarray]:
    """Worker: compute Reference DMRG ground energy vs g in [0.8, 1.2] for fixed n_max at N=40, J=0.8."""
    N = 40
    J = 0.8
    g_grid = np.linspace(0.8, 1.2, 33)
    es = np.full(len(g_grid), np.inf, dtype=np.float64)

    # Upward (FM normal) up to g = 1.06
    p_up = tn_di.make_spin_boson_seed_mps(N, n_max, kind="fm")
    for ig, g in enumerate(g_grid):
        if g > 1.06:
            break
        r = tn_di.solve_dicke_ising_reference_dmrg(
            N,
            g=float(g),
            J=J,
            n_max=n_max,
            pbc=True,
            max_bond=96,
            cutoff=1e-12,
            tol=1e-11,
            max_sweeps=18,
            p0=p_up,
            return_mps=True,
        )
        p_up = r.mps
        if r.energy < es[ig]:
            es[ig] = r.energy

    # Downward (superradiant) from g = 1.2 down to g = 0.98
    p_dn = tn_di.make_spin_boson_seed_mps(N, n_max, kind="superradiant", alpha=-math.sqrt(1.25 * N))
    for ig in range(len(g_grid) - 1, -1, -1):
        g = g_grid[ig]
        if g < 0.98:
            break
        r = tn_di.solve_dicke_ising_reference_dmrg(
            N,
            g=float(g),
            J=J,
            n_max=n_max,
            pbc=True,
            max_bond=96,
            cutoff=1e-12,
            tol=1e-11,
            max_sweeps=18,
            p0=p_dn,
            return_mps=True,
        )
        p_dn = r.mps
        if r.energy < es[ig]:
            es[ig] = r.energy

    return int(n_max), es


def run_stage5_fig6_truncation(*, workers: int = 4, force: bool = False) -> dict[str, Any]:
    """Compute Stage 5: Fig. 6 boson cutoff convergence at N = 40, J = 0.8."""
    out_path = DATA_DIR / "fig6_truncation.nc"
    if out_path.exists() and not force:
        d = read_arrays(out_path, as_dict=True)
        return {"wall_time": float(d["wall_time"]), "cached": True}

    t0 = time.perf_counter()
    nmax_list = (40, 60, 80, 100, 120, 160)
    g_grid = np.linspace(0.8, 1.2, 33)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(nmax_list))) as ex:
            results = list(ex.map(_run_truncation_worker, nmax_list))
    else:
        results = [_run_truncation_worker(nm) for nm in nmax_list]

    by_nm = dict(results)
    energies = np.stack([by_nm[nm] for nm in nmax_list], axis=0)
    wall = time.perf_counter() - t0
    data = dict(
        nmax_list=np.array(nmax_list, dtype=np.int64),
        g_grid=g_grid,
        energies=energies,
        wall_time=np.array(wall),
    )
    write_arrays(out_path, data, FIG6_DIMS)
    print(
        f"[Stage 5: Fig. 6 Truncation] done in {wall:.2f}s | "
        f"|E40-E60|(g=1.2)={abs(energies[0,-1]-energies[1,-1]):.3e}, "
        f"|E120-E160|(g=1.2)={abs(energies[4,-1]-energies[5,-1]):.3e}",
        flush=True,
    )
    return {"wall_time": wall, "cached": False}


# ---------------------------------------------------------------------------
# Plotting helpers & matched 1-to-1 figure generation (Figs. 2–8)
# ---------------------------------------------------------------------------


def _export_original_webps() -> None:
    """Convert original arXiv:2607.17934 fig2.jpg..fig8.jpg into docs assets as RGB WebP."""
    from PIL import Image

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for k in range(2, 9):
        src = ORIG_SRC_DIR / f"fig{k}.jpg"
        dst = ASSETS_DIR / f"orig_2607_fig{k}.webp"
        if src.exists():
            with Image.open(src) as im:
                im.convert("RGB").save(dst, format="WEBP", quality=92, method=4)


def plot_all_figures() -> dict[str, Any]:
    """Generate all 7 matched-layout reproduction PDFs, PNGs, and WebP assets."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    t0 = time.perf_counter()
    _export_original_webps()

    d2 = read_arrays(DATA_DIR / "fig2_dicke.nc", as_dict=True)
    d3 = read_arrays(DATA_DIR / "fig3a_phase_diagram.nc", as_dict=True)
    dm = read_arrays(DATA_DIR / "cuts_multi_N.nc", as_dict=True)
    d5 = read_arrays(DATA_DIR / "fig5_conv_runtime.nc", as_dict=True)
    d6 = read_arrays(DATA_DIR / "fig6_truncation.nc", as_dict=True)

    sizes = [int(s) for s in d2["sizes"]]
    ms_sizes = np.linspace(3.0, 8.2, len(sizes))
    gray_shades = np.linspace(0.72, 0.08, len(sizes))
    blue_shades = plt.cm.Blues(np.linspace(0.35, 0.88, len(sizes)))
    red_shades = plt.cm.Reds(np.linspace(0.35, 0.88, len(sizes)))

    # =========================================================================
    # Fig. 2 — Pure Dicke model (N = 10..100)
    # =========================================================================
    with ng.plotting.style():
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 5.8), sharex=True)
        g2 = d2["g_grid"]

        # Panel (a): E_0 / N
        ax1.plot(g2, d2["e_gs"], color="black", lw=2.0, marker=".", ms=4.5, zorder=10, label="GS")
        for iN, N in enumerate(sizes):
            c = str(gray_shades[iN])
            ax1.plot(
                g2,
                d2["e_ref"][iN],
                linestyle="none",
                marker="s",
                ms=ms_sizes[iN],
                color=c,
                alpha=0.85,
                zorder=2 + iN,
            )
            ax1.plot(
                g2,
                d2["e_ngs"][iN],
                linestyle="none",
                marker="o",
                ms=ms_sizes[iN],
                mfc="white",
                mec=c,
                mew=1.1,
                zorder=3 + iN,
            )
        ax1.set_ylabel(r"$E_0 / N$")
        ax1.set_ylim(-0.75, -0.495)
        ax1.set_xlim(0.2, 0.8)
        ax1.grid(True, alpha=0.3)
        ax1.text(-0.15, 1.02, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=11)

        # Compact table-style legend matching published Fig. 2(a)
        handles = [
            Line2D([], [], linestyle="none", label=""),
            Line2D([], [], linestyle="none", label="NGS"),
            Line2D([], [], linestyle="none", label="Exact/Ref"),
        ]
        for iN, N in enumerate(sizes):
            c = str(gray_shades[iN])
            handles.extend(
                [
                    Line2D([], [], linestyle="none", label=f"N={N}"),
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        marker="o",
                        ms=ms_sizes[iN],
                        mfc="white",
                        mec=c,
                        mew=1.1,
                        label="",
                    ),
                    Line2D(
                        [],
                        [],
                        linestyle="none",
                        marker="s",
                        ms=ms_sizes[iN],
                        color=c,
                        label="",
                    ),
                ]
            )
        # Simpler crisp 2-column legend for clarity
        leg_handles = [
            Line2D([0], [0], color="black", lw=1.8, marker=".", ms=5, label="GS (MFT)"),
            Line2D([0], [0], linestyle="none", marker="o", mfc="white", mec="0.2", ms=6, label=r"NGS ($N = 10\text{–}100$)"),
            Line2D([0], [0], linestyle="none", marker="s", color="0.3", ms=6, label=r"Exact / Ref ($N = 10\text{–}100$)"),
        ]
        ax1.legend(handles=leg_handles, loc="lower left", frameon=True, framealpha=0.92, fontsize=8.5)

        # Panel (b): <n>/N and |<m_z>|
        ax2_r = ax2.twinx()
        ax2.plot(g2, d2["n_gs"], color="#1f5aa6", lw=1.8, zorder=10)
        ax2_r.plot(g2, np.abs(d2["mz_gs"]), color="#c0392b", lw=1.8, zorder=10)
        for iN, N in enumerate(sizes):
            ax2.plot(
                g2,
                d2["n_ref"][iN],
                linestyle="none",
                marker="s",
                ms=ms_sizes[iN],
                color=blue_shades[iN],
                alpha=0.85,
                zorder=2 + iN,
            )
            ax2.plot(
                g2,
                d2["n_ngs"][iN],
                linestyle="none",
                marker="o",
                ms=ms_sizes[iN],
                mfc="white",
                mec=blue_shades[iN],
                mew=1.1,
                zorder=3 + iN,
            )
            ax2_r.plot(
                g2,
                np.abs(d2["mz_ref"][iN]),
                linestyle="none",
                marker="s",
                ms=ms_sizes[iN],
                color=red_shades[iN],
                alpha=0.85,
                zorder=2 + iN,
            )
            ax2_r.plot(
                g2,
                np.abs(d2["mz_ngs"][iN]),
                linestyle="none",
                marker="o",
                ms=ms_sizes[iN],
                mfc="white",
                mec=red_shades[iN],
                mew=1.1,
                zorder=3 + iN,
            )
        ax2.set_xlabel(r"$g$")
        ax2.set_ylabel(r"$\langle n \rangle / N$", color="#1f5aa6")
        ax2_r.set_ylabel(r"$|\langle m_z \rangle|$", color="#c0392b")
        ax2.tick_params(axis="y", colors="#1f5aa6")
        ax2_r.tick_params(axis="y", colors="#c0392b")
        ax2.set_ylim(-0.02, 0.62)
        ax2_r.set_ylim(-0.015, 0.52)
        ax2.grid(True, alpha=0.3)
        ax2.text(-0.15, 1.02, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=11)

        pdf2 = HERE / "repro_2607_fig2.pdf"
        ng.plotting.savefig(fig, pdf2, webp=ASSETS_DIR / "repro_2607_fig2.webp", close=True)

    # =========================================================================
    # Fig. 3 — Dicke–Ising Phase Diagram (a) + N=100 Cuts (b–e)
    # =========================================================================
    with ng.plotting.style():
        fig = plt.figure(figsize=(7.2, 6.9), layout="none")
        gs_lay = fig.add_gridspec(
            3,
            2,
            height_ratios=[1.55, 1.0, 1.0],
            left=0.10,
            right=0.90,
            top=0.96,
            bottom=0.07,
            hspace=0.40,
            wspace=0.42,
        )
        ax_pd = fig.add_subplot(gs_lay[0, :])
        ax_b = fig.add_subplot(gs_lay[1, 0])
        ax_c = fig.add_subplot(gs_lay[1, 1])
        ax_d = fig.add_subplot(gs_lay[2, 0])
        ax_e = fig.add_subplot(gs_lay[2, 1])

        # Build continuous phase-boundary curves from Stage 2 data
        with jax.enable_x64():
            J_fm_cont = np.linspace(-0.25, 0.50, 151)
            gc_fm_cont = np.asarray(di.dicke_ising_fm_critical_g(J_fm_cont), dtype=np.float64)
        J_fm_all = np.concatenate([J_fm_cont, d3["J_fm_fo"]])
        gc_fm_all = np.concatenate([gc_fm_cont, d3["gc_fm_fo"]])

        J_ins = d3["J_inset"]
        g_ins_lo = d3["inset_g_low"]
        g_ins_hi = d3["inset_g_high"]

        J_afm_left = np.concatenate([d3["J_afm_coarse"], J_ins, [-0.25]])
        g_afm_lo_all = np.concatenate([d3["gc_afm_coarse"], g_ins_lo, [0.0]])
        g_afm_hi_all = np.concatenate([d3["gc_afm_coarse"], g_ins_hi, [0.0]])

        J_full = np.concatenate([J_afm_left[:-1], J_fm_all])
        g_lo_full = np.concatenate([g_afm_lo_all[:-1], gc_fm_all])
        g_hi_full = np.concatenate([g_afm_hi_all[:-1], gc_fm_all])

        ax_pd.fill_between(J_full, 0.0, g_lo_full, color="#f4a4a4", alpha=0.85, zorder=1)
        ax_pd.fill_between(J_full, g_hi_full, 1.25, color="#a2a8d3", alpha=0.85, zorder=1)
        ax_pd.fill_between(J_ins, g_ins_lo, g_ins_hi, color="#f39237", alpha=0.95, zorder=2)
        # Boundaries located numerically (solid, with the scanned J values as markers): the AFM line,
        # the upper edge of the coexistence window and the first-order FM line. The continuous FM line
        # g_c = sqrt(1/4 + J) and the AFM spinodal (lower edge of the coexistence window, wherever it lies
        # below the numerical paramagnetic onset) are closed-form expressions and are drawn dashed.
        with jax.enable_x64():
            g_spin_ins = np.array([float(di.dicke_ising_afm_spinodal_g(float(Jv))) for Jv in J_ins])
        lo_is_analytic = np.isclose(g_ins_lo, g_spin_ins, rtol=0.0, atol=1e-12)
        num_kw = dict(color="black", lw=1.0, marker="o", ms=2.6, mfc="white", mec="black", mew=0.7, zorder=3)
        ana_kw = dict(color="black", lw=1.3, ls=(0, (4, 2)), zorder=3)
        ax_pd.plot(
            np.concatenate([d3["J_afm_coarse"], J_ins]), np.concatenate([d3["gc_afm_coarse"], g_ins_hi]), **num_kw
        )
        ax_pd.plot(d3["J_fm_fo"], d3["gc_fm_fo"], **num_kw)
        ax_pd.plot(J_fm_cont, gc_fm_cont, **ana_kw)
        ax_pd.plot(J_ins[lo_is_analytic], g_ins_lo[lo_is_analytic], **ana_kw)

        J_tri, g_tri = di.dicke_ising_tricritical_point()
        ax_pd.plot([J_tri, J_tri], [0.0, g_tri], "--", color="0.35", lw=0.9, zorder=4)
        ax_pd.plot([-1.0, J_tri], [g_tri, g_tri], "--", color="0.35", lw=0.9, zorder=4)
        ax_pd.plot(
            J_tri, g_tri, marker="*", ms=12, color="#f7df1e", mec="black", mew=0.8, zorder=10
        )

        # Cut markers along J-axis
        for J_mark in (-0.8, -0.3, 0.4, 0.8):
            ax_pd.plot(J_mark, 0.015, marker="^", ms=6.5, color="black", zorder=11, clip_on=False)

        ax_pd.set_xlim(-1.0, 1.0)
        ax_pd.set_ylim(0.0, 1.2)
        ax_pd.set_xlabel(r"spin-spin interaction $J$")
        ax_pd.set_ylabel(r"spin-photon coupling $g$")
        ax_pd.text(-0.10, 1.02, "(a)", transform=ax_pd.transAxes, fontweight="bold", fontsize=11)

        pd_handles = [
            Patch(facecolor="#f4a4a4", label="Normal Phase (AFM/FM-NP)"),
            Patch(facecolor="#f39237", label="Coexistence Phase (AFM-SP)"),
            Patch(facecolor="#a2a8d3", label="Superradiant Phase (PM-SP)"),
            Line2D([0], [0], linestyle="none", marker="*", ms=10, color="#f7df1e", mec="black", label="Tricritical point (analytic)"),
            Line2D([0], [0], color="black", lw=1.0, marker="o", ms=2.6, mfc="white", mec="black", label="Boundary located numerically"),
            Line2D([0], [0], color="black", lw=1.3, ls=(0, (4, 2)), label=r"Analytic: $g_c=\sqrt{1/4+J}$, AFM spinodal"),
        ]
        ax_pd.legend(handles=pd_handles, loc="upper center", ncol=2, fontsize=7.4, frameon=True, framealpha=0.92, columnspacing=1.0)

        # Inset zoom on AFM-SP coexistence window J in [-0.38, -0.28], g in [0.24, 0.465]
        # Place clean white backing so dashed guide lines sit cleanly behind inset frame
        ax_ins = ax_pd.inset_axes([0.62, 0.17, 0.34, 0.37], zorder=15)
        ax_ins.set_facecolor("white")
        ax_ins.fill_between(J_ins, 0.20, g_ins_lo, color="#f4a4a4", alpha=0.88)
        ax_ins.fill_between(J_ins, g_ins_hi, 0.50, color="#a2a8d3", alpha=0.88)
        ax_ins.fill_between(J_ins, g_ins_lo, g_ins_hi, color="#f39237", alpha=0.95)
        ax_ins.plot(J_ins[lo_is_analytic], g_ins_lo[lo_is_analytic], **ana_kw)
        ax_ins.plot(J_ins, g_ins_hi, color="black", lw=1.0, marker="o", ms=3.0, mfc="white", mec="black")
        ax_ins.set_xlim(-0.38, -0.28)
        ax_ins.set_ylim(0.24, 0.465)
        ax_ins.set_xticks([-0.38, -0.33, -0.28])
        ax_ins.set_yticks([0.26, 0.36, 0.46])
        ax_ins.set_xlabel(r"$J$", fontsize=8, labelpad=1)
        ax_ins.set_ylabel(r"$g$", fontsize=8, labelpad=1)
        ax_ins.tick_params(labelsize=7.5)
        for sp in ax_ins.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("black")
            sp.set_linewidth(0.8)

        # Panels (b)-(e): N=100 cuts
        i100 = sizes.index(100)
        panel_cfg = [
            (ax_b, "(b)", "J0p4", "cut_Jp0d4", (0.4, 1.2), (0.0, 1.5), (0.0, 0.52), "mz", [math.sqrt(0.65)]),
            (ax_c, "(c)", "J0p8", "cut_Jp0d8", (0.8, 1.2), (0.0, 1.3), (0.0, 0.52), "mz", [float(d3["gc_fm_fo"][6])]),
            (ax_d, "(d)", "Jm0p8", "cut_Jm0d8", (0.7, 0.9), (0.0, 0.8), (0.0, 1.04), "ms2", [float(d3["gc_afm_coarse"][2])]),
            (
                ax_e,
                "(e)",
                "Jm0p3",
                "cut_Jm0d3",
                (0.25, 0.40),
                (0.0, 0.105),
                (0.0, 1.04),
                "ms2",
                [float(d3["inset_g_low"][6]), float(d3["inset_g_high"][6])],
            ),
        ]
        with jax.enable_x64():
            from scipy.interpolate import CubicSpline

            for ax, plab, rk, cpref, xlim, ylim_l, ylim_r, obs_r, vlines in panel_cfg:
                g_arr = dm[f"{rk}_g"]
                # GS curve from N=100 mixed-field sweep (even CubicSpline in u = hx^2)
                hx_c = d3[f"{cpref}_hx"]
                e_c = d3[f"{cpref}_e"]
                mz_c = d3[f"{cpref}_mz"]
                ms2_c = d3[f"{cpref}_ms2"]
                hx_f = np.linspace(float(hx_c[0]), float(hx_c[-1]), 1601)
                e_f = CubicSpline(hx_c**2, e_c)(hx_f**2)
                mz_f = np.interp(hx_f, hx_c, mz_c)
                ms2_f = np.interp(hx_f, hx_c, ms2_c)
                g_fine = np.linspace(xlim[0], xlim[1], 401)
                idx_f, _, _, n_f = di.gaussian_effective_energy_curve(hx_f, e_f, g_fine)
                idx_f_np = np.asarray(idx_f, dtype=np.int64)
                n_gs_c = np.asarray(n_f, dtype=np.float64)
                r_gs_c = np.abs(mz_f[idx_f_np]) if obs_r == "mz" else ms2_f[idx_f_np]

                ax_r = ax.twinx()
                ax.plot(g_fine, n_gs_c, color="#2980b9", lw=1.6, zorder=2, label="GS")
                ax.plot(
                    g_arr,
                    dm[f"{rk}_n_ngs"][i100],
                    linestyle="none",
                    marker="s",
                    ms=5.2,
                    color="#5dade2",
                    alpha=0.85,
                    zorder=3,
                    label="NGS-DMRG",
                )
                ax.plot(
                    g_arr,
                    dm[f"{rk}_n_ref"][i100],
                    linestyle="none",
                    marker="o",
                    ms=5.2,
                    mfc="white",
                    mec="#1b4f72",
                    mew=1.1,
                    zorder=4,
                    label="DMRG",
                )

                r_ngs_v = np.abs(dm[f"{rk}_mz_ngs"][i100]) if obs_r == "mz" else dm[f"{rk}_ms2_ngs"][i100]
                r_ref_v = np.abs(dm[f"{rk}_mz_ref"][i100]) if obs_r == "mz" else dm[f"{rk}_ms2_ref"][i100]
                ax_r.plot(g_fine, r_gs_c, color="#c0392b", lw=1.6, zorder=2)
                ax_r.plot(
                    g_arr,
                    r_ngs_v,
                    linestyle="none",
                    marker="s",
                    ms=5.2,
                    color="#ec7063",
                    alpha=0.85,
                    zorder=3,
                )
                ax_r.plot(
                    g_arr,
                    r_ref_v,
                    linestyle="none",
                    marker="o",
                    ms=5.2,
                    mfc="white",
                    mec="#922b21",
                    mew=1.1,
                    zorder=4,
                )

                for xv in vlines:
                    ax.axvline(xv, ls="--", color="black", lw=0.95, zorder=1)
                ax.set_xlim(xlim)
                ax.set_ylim(ylim_l)
                ax_r.set_ylim(ylim_r)
                ax.set_xlabel(r"$g$")
                ax.set_ylabel(r"$\langle n \rangle / N$", color="#1b4f72")
                ax_r.set_ylabel(
                    r"$|\langle m_z \rangle|$" if obs_r == "mz" else r"$\langle m_s^2 \rangle$",
                    color="#922b21",
                )
                ax.tick_params(axis="y", colors="#1b4f72")
                ax_r.tick_params(axis="y", colors="#922b21")
                ax.grid(True, alpha=0.25)
                ax.text(-0.24, 1.06, plab, transform=ax.transAxes, fontweight="bold", fontsize=10.5)
                if plab == "(c)":
                    ax.legend(loc="center left", fontsize=7.8, frameon=True, framealpha=0.92)

        pdf3 = HERE / "repro_2607_fig3.pdf"
        ng.plotting.savefig(fig, pdf3, webp=ASSETS_DIR / "repro_2607_fig3.webp", close=True)

    # =========================================================================
    # Fig. 4 — Quantitative Accuracy at J = -0.8
    # =========================================================================
    with ng.plotting.style():
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(5.6, 7.5))
        g8 = dm["Jm0p8_g"]
        err8 = np.maximum(np.abs(dm["Jm0p8_e_ngs"] - dm["Jm0p8_e_ref"]), 1e-12)

        for iN, N in enumerate(sizes):
            c = str(gray_shades[iN])
            ax1.semilogy(
                g8,
                err8[iN],
                color=c,
                lw=1.1,
                marker="o",
                ms=ms_sizes[iN],
                mfc="white",
                mec=c,
                mew=1.0,
                zorder=2 + iN,
            )
        ax1.set_xlim(0.7, 0.9)
        ax1.set_ylim(1e-5, 2e-2)
        ax1.set_xlabel(r"$g$")
        ax1.set_ylabel(r"$|E_0 - E_0^{\mathrm{ref}}| / N$")
        ax1.grid(True, which="major", alpha=0.3)
        ax1.text(-0.17, 1.02, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=11)

        # Panel (b): log-log scaling vs N
        err_max = np.max(err8, axis=1)
        err_lo = err8[:, 0]
        err_hi = err8[:, -1]
        ax2.loglog(sizes, err_max, "--o", color="#e67e22", mec="black", ms=6.2, lw=1.6, label="max")
        ax2.loglog(sizes, err_lo, "--^", color="#2980b9", mec="black", ms=6.2, lw=1.6, label=r"$g = 0.7$")
        ax2.loglog(sizes, err_hi, "--s", color="#27ae60", mec="black", ms=5.8, lw=1.6, label=r"$g = 0.9$")
        ax2.set_xlim(10, 100)
        ax2.set_ylim(1e-5, 2e-2)
        ax2.set_xlabel(r"$N$")
        ax2.set_ylabel(r"$|E_0 - E_0^{\mathrm{ref}}| / N$")
        ax2.grid(True, which="major", alpha=0.3)
        ax2.legend(loc="upper right", ncol=3, fontsize=8.2, frameon=True, framealpha=0.9)
        ax2.text(-0.17, 1.02, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=11)

        # Panel (c): <n>/N vs g
        for iN, N in enumerate(sizes):
            ax3.plot(
                g8,
                dm["Jm0p8_n_ref"][iN],
                linestyle="none",
                marker="s",
                ms=ms_sizes[iN],
                color=blue_shades[iN],
                alpha=0.8,
                zorder=2 + iN,
            )
            ax3.plot(
                g8,
                dm["Jm0p8_n_ngs"][iN],
                linestyle="none",
                marker="o",
                ms=ms_sizes[iN],
                mfc="white",
                mec=blue_shades[iN],
                mew=1.1,
                zorder=3 + iN,
            )
        ax3.set_xlim(0.7, 0.9)
        ax3.set_ylim(-0.02, 0.80)
        ax3.set_xlabel(r"$g$")
        ax3.set_ylabel(r"$\langle n \rangle / N$")
        ax3.grid(True, alpha=0.3)
        leg3 = [
            Line2D([0], [0], linestyle="none", marker="o", mfc="white", mec="#1b4f72", ms=6, label=r"NGS-DMRG ($N = 10\text{–}100$)"),
            Line2D([0], [0], linestyle="none", marker="s", color="#2980b9", ms=6, label=r"DMRG ($N = 10\text{–}100$)"),
        ]
        ax3.legend(handles=leg3, loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)
        ax3.text(-0.17, 1.02, "(c)", transform=ax3.transAxes, fontweight="bold", fontsize=11)

        pdf4 = HERE / "repro_2607_fig4.pdf"
        ng.plotting.savefig(fig, pdf4, webp=ASSETS_DIR / "repro_2607_fig4.webp", close=True)

    # =========================================================================
    # Fig. 5 — Computational Cost at J = -0.8
    # =========================================================================
    with ng.plotting.style():
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(5.6, 7.6))
        g8 = dm["Jm0p8_g"]
        for iN, N in enumerate(sizes):
            ax1.plot(
                g8,
                dm["Jm0p8_chi_ref"][iN],
                linestyle="none",
                marker="s",
                ms=ms_sizes[iN],
                color=red_shades[iN],
                alpha=0.85,
                zorder=2 + iN,
            )
            ax1.plot(
                g8,
                dm["Jm0p8_chi_ngs"][iN],
                linestyle="none",
                marker="o",
                ms=ms_sizes[iN],
                mfc="white",
                mec=red_shades[iN],
                mew=1.1,
                zorder=3 + iN,
            )
        ax1.set_xlim(0.7, 0.9)
        ymax_c = max(60, int(np.max(dm["Jm0p8_chi_ref"]) * 1.15))
        ax1.set_ylim(0, ymax_c)
        ax1.set_xlabel(r"$g$")
        ax1.set_ylabel(r"$\chi$")
        ax1.grid(True, alpha=0.3)
        leg5a = [
            Line2D([0], [0], linestyle="none", marker="o", mfc="white", mec="#922b21", ms=6, label=r"NGS-DMRG ($N = 10\text{–}100$)"),
            Line2D([0], [0], linestyle="none", marker="s", color="#c0392b", ms=6, label=r"DMRG ($N = 10\text{–}100$)"),
        ]
        ax1.legend(handles=leg5a, loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
        ax1.text(-0.17, 1.02, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=11)

        # Panel (b): exponential convergence
        tr_cfg = [
            ("trace_g0p7", r"$g = 0.7$", "#2980b9", "^"),
            ("trace_g0p8", r"$g = 0.8$", "#e67e22", "o"),
            ("trace_g0p9", r"$g = 0.9$", "#27ae60", "s"),
        ]
        for key, lbl, col, mk in tr_cfg:
            tr = np.maximum(d5[key], 1e-13)
            steps = np.arange(1, len(tr) + 1)
            ax2.semilogy(steps, tr, linestyle="--", marker=mk, ms=6.0, color=col, mec="black", lw=1.4, label=lbl)
        ax2.axhline(1e-8, ls="--", color="0.45", lw=1.1)
        ax2.set_xlim(0, 20)
        ax2.set_ylim(1e-13, 1e2)
        ax2.set_xlabel(r"Iteration Step $i$")
        ax2.set_ylabel(r"$|E_i - E_{i+1}|$")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper right", fontsize=8.2, frameon=True, framealpha=0.92)
        ax2.text(-0.17, 1.02, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=11)

        # Panel (c): runtime bars (median with interquartile range over the realizations)
        gs5 = d5["gs"]
        x = np.arange(len(gs5))
        w = 0.2
        bar_cols = ["#2980b9", "#e67e22", "#27ae60"]
        bars = (
            ("phase_t_ngs", dict(edgecolor="black"), "NGS-DMRG, start window set by the phase"),
            ("t_ngs", dict(alpha=0.7, edgecolor="black", hatch="xx"), "NGS-DMRG, one start window"),
            ("random_t_ref", dict(alpha=0.45, edgecolor="0.3", hatch="//"), "Ref DMRG, random start"),
            ("t_ref", dict(alpha=0.25, edgecolor="0.3", hatch=".."), "Ref DMRG, symmetry-broken seed"),
        )
        quartiles = {field: np.percentile(d5[field], [25, 50, 75], axis=1) for field, _, _ in bars}
        for k, (field, style, _) in enumerate(bars):
            q25, q50, q75 = quartiles[field]
            ax3.bar(x + (k - 1.5) * w, q50, width=w, color=bar_cols, lw=1.0,
                    yerr=[q50 - q25, q75 - q50], capsize=3, **style)
        ax3.set_xticks(x)
        ax3.set_xticklabels([f"{g:.1f}" for g in gs5])
        ax3.set_xlabel(r"$g$")
        ax3.set_ylabel("Runtime (s, quimb)")
        top = max(float(np.max(q[2])) for q in quartiles.values())
        ax3.set_ylim(0.0, top * 1.45)
        ax3.grid(True, axis="y", alpha=0.3)
        leg5c = [Patch(facecolor="0.6", lw=1.0, label=label, **style) for _, style, label in bars]
        ax3.legend(handles=leg5c, loc="upper left", fontsize=7.0, frameon=True, framealpha=0.92)
        ax3.text(-0.17, 1.02, "(c)", transform=ax3.transAxes, fontweight="bold", fontsize=11)

        pdf5 = HERE / "repro_2607_fig5.pdf"
        ng.plotting.savefig(fig, pdf5, webp=ASSETS_DIR / "repro_2607_fig5.webp", close=True)

    # =========================================================================
    # Fig. 6 — Boson Truncation Convergence (N = 40, J = 0.8)
    # =========================================================================
    with ng.plotting.style():
        fig, ax = plt.subplots(figsize=(6.2, 3.1))
        g6 = d6["g_grid"]
        nms = [int(v) for v in d6["nmax_list"]]
        e6 = d6["energies"]
        cols6 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
        for k in range(len(nms) - 1):
            diff = np.maximum(np.abs(e6[k] - e6[k + 1]), 1e-12)
            ax.semilogy(
                g6,
                diff,
                linestyle=":",
                marker="o",
                ms=4.8,
                color=cols6[k],
                lw=1.3,
                label=rf"$|E_{{{nms[k]}}} - E_{{{nms[k+1]}}}|$",
            )
        ax.set_xlim(0.8, 1.2)
        ax.set_ylim(1e-12, 1e2)
        ax.set_xlabel(r"$g$")
        ax.set_ylabel(r"$|\Delta E|$")
        ax.grid(True, which="major", alpha=0.35, ls="--")
        ax.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92)
        pdf6 = HERE / "repro_2607_fig6.pdf"
        ng.plotting.savefig(fig, pdf6, webp=ASSETS_DIR / "repro_2607_fig6.webp", close=True)

    # =========================================================================
    # Fig. 7 — Expanded Max Bond Dimension chi across all 4 regimes
    # =========================================================================
    with ng.plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.6))
        cfg7 = [
            (axes[0, 0], "(a)", "J0p4", r"$J = 0.4$"),
            (axes[0, 1], "(b)", "J0p8", r"$J = 0.8$"),
            (axes[1, 0], "(c)", "Jm0p3", r"$J = -0.3$"),
            (axes[1, 1], "(d)", "Jm0p8", r"$J = -0.8$"),
        ]
        for ax, plab, rk, jlbl in cfg7:
            g_a = dm[f"{rk}_g"]
            for iN, N in enumerate(sizes):
                ax.plot(
                    g_a,
                    dm[f"{rk}_chi_ref"][iN],
                    linestyle="none",
                    marker="s",
                    ms=ms_sizes[iN] * 0.9,
                    color=red_shades[iN],
                    alpha=0.85,
                    zorder=2 + iN,
                )
                ax.plot(
                    g_a,
                    dm[f"{rk}_chi_ngs"][iN],
                    linestyle="none",
                    marker="o",
                    ms=ms_sizes[iN] * 0.9,
                    mfc="white",
                    mec=red_shades[iN],
                    mew=1.0,
                    zorder=3 + iN,
                )
            ax.set_xlim(float(g_a[0]), float(g_a[-1]))
            ymax = max(25, int(np.max(dm[f"{rk}_chi_ref"]) * 1.15))
            ax.set_ylim(0, ymax)
            ax.grid(True, alpha=0.3)
            ax.text(0.93, 0.92, f"{plab} {jlbl}", transform=ax.transAxes, ha="right", va="top", fontsize=9.2, fontweight="bold")
        axes[0, 0].set_ylabel(r"$\chi$")
        axes[1, 0].set_ylabel(r"$\chi$")
        axes[1, 0].set_xlabel(r"$g$")
        axes[1, 1].set_xlabel(r"$g$")
        leg7 = [
            Line2D([0], [0], linestyle="none", marker="o", mfc="white", mec="#922b21", ms=5.5, label="NGS-DMRG"),
            Line2D([0], [0], linestyle="none", marker="s", color="#c0392b", ms=5.5, label="DMRG"),
        ]
        axes[0, 0].legend(handles=leg7, loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)
        pdf7 = HERE / "repro_2607_fig7.pdf"
        ng.plotting.savefig(fig, pdf7, webp=ASSETS_DIR / "repro_2607_fig7.webp", close=True)

    # =========================================================================
    # Fig. 8 — Expanded Energy Error vs N across all 4 regimes
    # =========================================================================
    with ng.plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.6))
        cfg8 = [
            (axes[0, 0], "(a)", "J0p4", r"$g = 0.4$", r"$g = 1.2$", (1e-8, 1e-2)),
            (axes[0, 1], "(b)", "J0p8", r"$g = 0.8$", r"$g = 1.2$", (1e-7, 1e-2)),
            (axes[1, 0], "(c)", "Jm0p3", r"$g = 0.25$", r"$g = 0.4$", (1e-5, 1e-2)),
            (axes[1, 1], "(d)", "Jm0p8", r"$g = 0.7$", r"$g = 0.9$", (1e-5, 1e-2)),
        ]
        for ax, plab, rk, l_lo, l_hi, ylim in cfg8:
            err = np.maximum(np.abs(dm[f"{rk}_e_ngs"] - dm[f"{rk}_e_ref"]), 1e-12)
            ax.loglog(sizes, np.max(err, axis=1), "--o", color="#e67e22", mec="black", ms=5.8, lw=1.5, label="max")
            ax.loglog(sizes, err[:, 0], "--^", color="#2980b9", mec="black", ms=5.8, lw=1.5, label=l_lo)
            ax.loglog(sizes, err[:, -1], "--s", color="#27ae60", mec="black", ms=5.4, lw=1.5, label=l_hi)
            ax.set_xlim(10, 100)
            ax.set_ylim(ylim)
            ax.grid(True, which="major", alpha=0.3)
            ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.9)
            ax.text(0.93, 0.93, plab, transform=ax.transAxes, ha="right", va="top", fontsize=10.5, fontweight="bold")
        axes[0, 0].set_ylabel(r"$|E_0 - E_0^{\mathrm{ref}}| / N$")
        axes[1, 0].set_ylabel(r"$|E_0 - E_0^{\mathrm{ref}}| / N$")
        axes[1, 0].set_xlabel(r"$N$")
        axes[1, 1].set_xlabel(r"$N$")
        pdf8 = HERE / "repro_2607_fig8.pdf"
        ng.plotting.savefig(fig, pdf8, webp=ASSETS_DIR / "repro_2607_fig8.webp", close=True)

    plot_wall = time.perf_counter() - t0
    print(f"[Plotting Figs. 2-8 + WebP export] done in {plot_wall:.2f}s", flush=True)
    return {"plot_wall_time": plot_wall}


# ---------------------------------------------------------------------------
# Summary table writer & CLI entry point
# ---------------------------------------------------------------------------


def _mean_and_se(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error of the mean along axis 1."""
    return x.mean(axis=1), x.std(axis=1, ddof=1) / np.sqrt(x.shape[1])


def write_summary(stage_stats: dict[str, Any]) -> None:
    """Compute quantitative verification summary across all datasets and save JSON."""
    d2 = read_arrays(DATA_DIR / "fig2_dicke.nc", as_dict=True)
    d3 = read_arrays(DATA_DIR / "fig3a_phase_diagram.nc", as_dict=True)
    dm = read_arrays(DATA_DIR / "cuts_multi_N.nc", as_dict=True)
    d5 = read_arrays(DATA_DIR / "fig5_conv_runtime.nc", as_dict=True)
    d6 = read_arrays(DATA_DIR / "fig6_truncation.nc", as_dict=True)

    with jax.enable_x64():
        gc_j0p4_exact = float(di.dicke_ising_fm_critical_g(0.4))
    summary: dict[str, Any] = {
        "hardware": f"{platform.processor() or platform.machine()} ({platform.system()})",
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "stages": stage_stats,
        "fig2_dicke": {
            "e_gs_g0p8": float(d2["e_gs"][-1]),
            "n_gs_g0p8": float(d2["n_gs"][-1]),
            "mz_gs_g0p8": float(d2["mz_gs"][-1]),
            "max_var_violation": float(np.max(d2["e_ref"] - d2["e_ngs"])),
            "n100_max_err_per_spin": float(np.max(np.abs(d2["e_ngs"][-1] - d2["e_ref"][-1]))),
            "n10_g0p6_quimb_ngs_diff": float(d2["dmrg_check_ngs_diff"]),
            "n10_g0p6_quimb_ref_diff": float(d2["dmrg_check_ref_diff"]),
        },
        "fig3_phase_diagram": {
            "tricritical_point": list(di.dicke_ising_tricritical_point()),
            "gc_J0p4_analytic": gc_j0p4_exact,
            "gc_J0p8_gs": float(d3["gc_fm_fo"][6]),
            "gc_Jm0p8_gs": float(d3["gc_afm_coarse"][2]),
            "afm_sp_Jm0p30": [float(d3["inset_g_low"][6]), float(d3["inset_g_high"][6])],
        },
        "multi_N_errors": {},
        "fig5_runtime": {
            "gs": d5["gs"].tolist(),
            "min_half_sweeps": int(d5["min_half_sweeps"]),
            "trials": {kind: runs.trials for kind, runs in FIG5_RUNS.items()},
            # Wall times have long tails, so medians and quartiles; means with standard errors too.
            **{
                f"{key}_{stat}": value.tolist()
                for key in ("t_ngs", "phase_t_ngs", "t_ref", "random_t_ref")
                for stat, value in zip(("median", "q25", "q75"), np.percentile(d5[key], [50, 25, 75], axis=1))
            },
            **{
                f"{key}_{stat}": value.tolist()
                for key in ("t_ngs", "phase_t_ngs", "t_ref", "random_t_ref", "chi_ngs", "chi_ref")
                for stat, value in zip(("mean", "se"), _mean_and_se(d5[key]))
            },
            # Fraction of runs that converged before their caps (NGS outer loop, every inner DMRG solve, references)
            **{
                f"{key}_fraction": np.mean(d5[key] == 1.0, axis=1).tolist()
                for key in (
                    "ngs_converged", "ngs_spin_converged", "phase_ngs_converged", "phase_ngs_spin_converged",
                    "ref_converged", "random_ref_converged",
                )
            },
            # NGS runs that stopped at the outer-iteration cap without converging
            **{
                f"{prefix}ngs_at_iteration_cap": np.sum(
                    (d5[f"{prefix}ngs_converged"] == 0.0) & (d5[f"{prefix}ngs_iters"] == FIG5_NGS_MAX_ITER), axis=1
                ).tolist()
                for prefix in ("", "phase_")
            },
            # Runs within 1e-3 per spin of the seeded reference, i.e. in its (ground-state) branch
            **{
                f"{key}_ground_branch_fraction": np.mean(d5[key] - d5["e_ref"].min(axis=1, keepdims=True) < 1e-3, axis=1).tolist()
                for key in ("e_ngs", "phase_e_ngs", "random_e_ref")
            },
            "ngs_minus_ref_per_spin_min": np.min(d5["e_ngs"] - d5["e_ref"], axis=1).tolist(),
            # Lowest energy per spin over every NGS start (both windows) and over every reference run
            "ngs_lowest_energy_per_spin": np.minimum(d5["e_ngs"].min(axis=1), d5["phase_e_ngs"].min(axis=1)).tolist(),
            "ref_lowest_energy_per_spin": np.minimum(d5["e_ref"].min(axis=1), d5["random_e_ref"].min(axis=1)).tolist(),
            # Energy per spin of the random-start reference above the seeded one (metastable branch if > 0)
            "random_ref_excess_per_spin_max": np.max(d5["random_e_ref"] - d5["e_ref"].min(axis=1, keepdims=True), axis=1).tolist(),
        },
        "fig6_truncation": {
            "diff_40_60_g1p2": float(abs(d6["energies"][0, -1] - d6["energies"][1, -1])),
            "diff_60_80_g1p2": float(abs(d6["energies"][1, -1] - d6["energies"][2, -1])),
            "diff_80_100_g1p2": float(abs(d6["energies"][2, -1] - d6["energies"][3, -1])),
            "diff_100_120_g1p2": float(abs(d6["energies"][3, -1] - d6["energies"][4, -1])),
            "diff_120_160_g1p2": float(abs(d6["energies"][4, -1] - d6["energies"][5, -1])),
        },
    }
    for rk in REGIME_SPECS:
        err = np.abs(dm[f"{rk}_e_ngs"] - dm[f"{rk}_e_ref"])
        summary["multi_N_errors"][rk] = {
            "N10_max": float(np.max(err[0])),
            "N10_lo": float(err[0, 0]),
            "N10_hi": float(err[0, -1]),
            "N100_max": float(np.max(err[-1])),
            "N100_lo": float(err[-1, 0]),
            "N100_hi": float(err[-1, -1]),
            "max_chi_ngs": int(np.max(dm[f"{rk}_chi_ngs"])),
            "max_chi_ref": int(np.max(dm[f"{rk}_chi_ref"])),
            "max_tail": float(np.max(dm[f"{rk}_tail_ref"])),
        }

    total_compute = sum(float(d["wall_time"]) for d in (d2, d3, dm, d5, d6))
    summary["total_compute_wall_s"] = total_compute
    summary["plot_wall_s"] = float(stage_stats.get("plot", {}).get("plot_wall_time", 0.0))
    summary["total_wall_s"] = total_compute + summary["plot_wall_s"]

    (DATA_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce arXiv:2607.17934 (Figs. 2-8).")
    parser.add_argument("--plot-only", action="store_true", help="Skip compute and re-render figures from the cached data files.")
    parser.add_argument("--stages", type=str, default="1,2,3,4,5", help="Comma-separated stages to run (1..5).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes for Stages 2, 3, 5.")
    parser.add_argument("--force", action="store_true", help="Recompute even if the cached data file exists.")
    parser.add_argument("--fig5-runs", choices=FIG5_RUNS, default="uniform", help="Kind of Fig. 5(c) timing run.")
    parser.add_argument("--fig5-shard", type=int, help="Only time this shard of --fig5-runs (for a job array), then exit.")
    args = parser.parse_args()
    if args.fig5_shard is not None:
        print("wrote", run_fig5_runtime_shard(args.fig5_runs, args.fig5_shard), flush=True)
        return

    stage_stats: dict[str, Any] = {}
    if not args.plot_only:
        chosen = {int(s.strip()) for s in args.stages.split(",") if s.strip()}
        if 1 in chosen:
            stage_stats["stage1_fig2"] = run_stage1_fig2(force=args.force)
        if 2 in chosen:
            stage_stats["stage2_fig3a"] = run_stage2_phase_diagram(workers=args.workers, force=args.force)
        if 3 in chosen:
            stage_stats["stage3_multi_N"] = run_stage3_multi_N(workers=args.workers, force=args.force)
        if 4 in chosen:
            stage_stats["stage4_fig5"] = run_stage4_fig5_bench(force=args.force)
        if 5 in chosen:
            stage_stats["stage5_fig6"] = run_stage5_fig6_truncation(workers=args.workers, force=args.force)

    all_cached = all((DATA_DIR / fn).exists() for fn in CACHE_FILES)
    if all_cached:
        stage_stats["plot"] = plot_all_figures()
        write_summary(stage_stats)


if __name__ == "__main__":
    main()
