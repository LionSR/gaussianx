"""Publication-grade reproduction of Schindler et al. (arXiv:2204.02923, QSK) + Thermal Chart B.

Generates all CSV datasets and PDF figures in `benchmarks/qsk/`:
  - `fig1_energy.pdf` / `fig1_energy.csv`:
      Main: normalized energy density error eps = mean(E_var - E_min) / mean(E_max - E_min)
      vs g/J in [0, 3] for CS, GCS, ED (N = 8, 12).
      Inset: (E_CS - E_GCS)/N vs N in {8, 12, 16, 32, 64, 100} at g/J in {0.1, 1.0, 1.5, 2.0, 3.0}
      plus large-g 2nd-order perturbation theory ((N-1)/N) J^2 / (8 g).
  - `fig2_chi_sg.pdf` / `fig2_chi_sg.csv`:
      Left: chi_sg (including diagonal n = m, Eq. 5) for ED vs GCS (and CS) at N = 8, 12.
      Right: chi_sg / N zoom g/J in [1.0, 2.3] for GCS (top, kink near g_c ~ 1.5 J)
      and CS (bottom, kink near g_c = 2.0 J) at N = 20, 50, 100.
  - `fig3_4_entropy.pdf` / `fig3_entropy.csv` / `fig4_C_vs_g.csv`:
      Left top (Fig. 3 top): QSK GCS S_2(L; N) (bits) at g = 1 J, h = 0 for N = 30, 50, 100
      with Eq. (6) empirical fits.
      Left bottom (Fig. 3 bottom): Random WGS V(M)|+...+> at N = 50, 100, 150, 200 comparing
      GOE off-diagonal variance 1/(2N) (1.6-2.5% above the plotted Fig. 3 peaks 1.07, 2.15, 3.23, 4.30;
      analytic slope C = 0.0874 bits/spin) and Eq. (21) variance 1/N (C = 0.1691 bits/spin).
      Right (Fig. 4): Volume-law slope C(N) = A(N) B(N) / N (bits/spin) vs g/J in [0, 3]
      for N = 30, 50, 100 showing peak sharpening toward g_c ~ 1.5 J.
  - `fig5_finite_h_and_thermal.pdf` / `fig5_finite_h.csv` / `thermal_qsk.csv`:
      (a) Fig. 5 dual y-axis chi_sg/N & C(N) vs g/J for h/J in {0.0, 0.2, 0.5, 1.0} at N = 50.
      (b) Fig. 6 total transverse magnetization M_x = sum_n <sigma_n^x> (ED vs GCS, CS, N = 8, 12).
      (c)-(d) Bonus Fixed-Ancilla Thermal Chart B vs Thermal CS vs exact thermal ED at N = 8:
      F(T, g)/N, S(T, g)/N (nats), and chi_sg(T, g).

Run from the repository root:
    JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/qsk/reproduce_qsk.py
"""

from __future__ import annotations

import os

# Configure multi-device host CPU parallelism BEFORE importing JAX unless GPU/TPU requested.
if os.environ.get("JAX_PLATFORMS", "").lower() not in ("cuda", "rocm", "gpu", "tpu"):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    _xla = os.environ.get("XLA_FLAGS", "")
    if "xla_force_host_platform_device_count" not in _xla:
        _n_host = min(os.cpu_count() or 1, 8)
        os.environ["XLA_FLAGS"] = f"{_xla} --xla_force_host_platform_device_count={_n_host}".strip()

import argparse
import dataclasses
import math
import sys
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:  # pandas (the `benchmarks` extra) is imported where CSVs are read or written
    import pandas as pd

# Allow running directly as a script from any working directory.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import entanglement_mc as emc  # noqa: E402
from gaussianx import plotting, solvers  # noqa: E402
from gaussianx.geometry import spin_cartan  # noqa: E402
from gaussianx.models import qsk  # noqa: E402
from gaussianx.operator import SpinHamiltonian  # noqa: E402

# Muted, colorblind-friendly palette extending gaussianx plotting colors.
TEAL = "#2A8C82"
GOLD = "#C48B28"
PLUM = "#7A4988"


# ---------------------------------------------------------------------------
# Multi-device CPU/GPU sharded execution helper
# ---------------------------------------------------------------------------


def _make_sharded_executor(single_fn):
    """Wrap `single_fn(*args)` for parallel execution across all local devices.

    On multi-device CPU (`n_dev > 1`), uses `pmap(lax.map)` so each realization's
    `while_loop` exits immediately upon its own convergence. On single-device GPU/CPU,
    uses `jit(vmap)` for full SIMD throughput.
    """
    n_dev = jax.local_device_count()
    platform = jax.devices()[0].platform

    if n_dev > 1 and platform == "cpu":
        @jax.pmap
        def _run_pmap(*sharded_args):
            return jax.lax.map(lambda xs: single_fn(*xs), sharded_args)

        def execute(*batch_args):
            np_args = jax.tree.map(np.asarray, batch_args)
            B = jax.tree.leaves(np_args)[0].shape[0]
            pad = (-B) % n_dev
            if pad > 0:
                padded = jax.tree.map(
                    lambda a: np.concatenate([a, np.repeat(a[:1], pad, axis=0)], axis=0),
                    np_args,
                )
            else:
                padded = np_args
            B_pad = B + pad
            chunk = B_pad // n_dev
            sharded = jax.tree.map(
                lambda a: a.reshape((n_dev, chunk) + a.shape[1:]), padded
            )
            out_sharded = _run_pmap(*sharded)
            return jax.tree.map(
                lambda a: jnp.asarray(np.asarray(a).reshape((B_pad,) + a.shape[2:])[:B]),
                out_sharded,
            )

        return execute

    _run_vmap = jax.jit(jax.vmap(single_fn))

    def execute_vmap(*batch_args):
        B = batch_args[0].shape[0]
        max_b = (
            int(os.environ.get("GAUSSIANX_GPU_BATCH", "64"))
            if jax.default_backend() == "gpu"
            else B
        )
        if B <= max_b:
            return _run_vmap(*batch_args)
        parts = []
        for start in range(0, B, max_b):
            end = min(start + max_b, B)
            n_cur = end - start
            sliced = jax.tree.map(lambda a: a[start:end], batch_args)
            if n_cur < max_b:
                pad = max_b - n_cur
                sliced = jax.tree.map(
                    lambda a: jnp.concatenate([a, jnp.repeat(a[:1], pad, axis=0)], axis=0),
                    sliced,
                )
            out = _run_vmap(*sliced)
            parts.append(jax.tree.map(lambda a: np.asarray(a)[:n_cur], out))
        return jax.tree.map(lambda *xs: jnp.asarray(np.concatenate(xs, axis=0)), *parts)

    return execute_vmap


# ---------------------------------------------------------------------------
# Exact Diagonalization (ground state & finite-T)
# ---------------------------------------------------------------------------


def exact_thermal_ed_qsk(
    J_mat: np.ndarray, h_z: np.ndarray, g: float, T_list: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact thermal `(F_ed, S_ed, chi_ed)` for all temperatures from the full QuSpin spectrum (small N)."""
    from gaussianx.ed import basis_occupations, to_quspin_hamiltonian

    N = J_mat.shape[0]
    with jax.enable_x64():
        H = to_quspin_hamiltonian(SpinHamiltonian.transverse_ising(J_mat, g, h_z))
    evals, evecs = np.linalg.eigh(H.toarray())
    e0 = evals[0]
    evecs_sq = np.abs(evecs) ** 2
    # sigma^z of every basis state; chi_sg sums over all sites, so the sign convention is immaterial.
    sigma_z = 1.0 - 2.0 * basis_occupations(H.basis)

    F_out = np.empty(len(T_list), dtype=np.float64)
    S_out = np.empty(len(T_list), dtype=np.float64)
    chi_out = np.empty(len(T_list), dtype=np.float64)
    for ti, T in enumerate(T_list):
        w_un = np.exp(-(evals - e0) / T)
        Z_shift = float(np.sum(w_un))
        F_out[ti] = float(e0 - T * math.log(Z_shift))
        p = w_un / Z_shift
        mask = p > 1e-16
        S_out[ti] = float(-np.sum(p[mask] * np.log(p[mask])))
        C_zz = (sigma_z.T * (evecs_sq @ p)) @ sigma_z
        chi_out[ti] = float(np.sum(C_zz * C_zz) / N)
    return F_out, S_out, chi_out


# ---------------------------------------------------------------------------
# Variational Solvers (CS, GCS Chart B, Thermal CS, Thermal Chart B)
# ---------------------------------------------------------------------------


def _w_rot_frame(N: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Outer SU(2) rotation exp(-i (pi/8) sigma_x) breaking the w=I, M=0 saddle."""
    w_single = spin_cartan.exp_su2(jnp.array([-math.pi / 4.0, 0.0, 0.0]))
    w_rot = jnp.broadcast_to(w_single, (N, 2, 2))
    w_rot_h = jnp.swapaxes(w_rot.conj(), -1, -2)
    return w_rot, w_rot_h


_SOLVER_CACHE: dict = {}


def make_cs_solver(N: int, n_restarts: int = 8, max_steps: int = 600, tol: float = 1e-9):
    """Compiled sharded multi-start CS solver returning `(phi, E, chi_sg, M_x)`."""
    cache_key = ("cs", N, n_restarts, max_steps, tol)
    if cache_key in _SOLVER_CACHE:
        return _SOLVER_CACHE[cache_key]

    def single(J_mat, h_z, g_val, key):
        H = SpinHamiltonian.transverse_ising(J_mat, g=g_val, h_z=h_z)
        ks = jax.random.split(key, n_restarts)

        def run_one(k):
            m = jax.random.normal(k, (N, 3))
            m = m / jnp.linalg.norm(m, axis=-1, keepdims=True)
            res = qsk.optimize_product_spin(
                H, qsk.bloch_to_spinors(m), max_steps=max_steps, tol=tol
            )
            return res.phi, res.energy

        phis, energies = jax.vmap(run_one)(ks)
        best = jnp.argmin(energies)
        phi_best = phis[best]
        E_best = energies[best]
        m_lab, C_lab = qsk.product_spin_moments(phi_best)
        chi_sg = qsk.spin_glass_susceptibility(C_lab)
        M_x = jnp.sum(m_lab[:, 0])
        return phi_best, E_best, chi_sg, M_x

    ex = _make_sharded_executor(single)
    _SOLVER_CACHE[cache_key] = ex
    return ex


def make_gcs_solver(
    N: int,
    max_steps: int = 200,
    tol: float = 1e-6,
    eps_v: float = 1e-4,
    lam_local: float = 1e-4,
):
    """Compiled sharded Chart B GCS solver returning `(state, E, chi_sg, M_x, steps)`."""
    cache_key = ("gcs", N, max_steps, tol, eps_v, lam_local)
    if cache_key in _SOLVER_CACHE:
        return _SOLVER_CACHE[cache_key]

    def single(J_mat, h_z, g_val, phi0, w0, M0):
        H = SpinHamiltonian.transverse_ising(J_mat, g=g_val, h_z=h_z)
        st0 = qsk.ChartBState(phi0, w0, M0, eps_v, lam_local)
        res = qsk.optimize_chart_b(
            H,
            st0,
            max_steps=max_steps,
            tol=tol,
            dt=0.25,
            eps_v=eps_v,
            lam_local=lam_local,
            adaptive=True,
        )
        m_lab, C_lab = res.state.moments()
        chi_sg = qsk.spin_glass_susceptibility(C_lab)
        M_x = jnp.sum(m_lab[:, 0])
        return res.state.phi, res.state.w, res.state.M, res.energy, chi_sg, M_x, res.steps

    ex = _make_sharded_executor(single)
    _SOLVER_CACHE[cache_key] = ex
    return ex


def make_mc_profile_solver(N: int, Ls_half: np.ndarray, n_samples: int = 8192):
    """Compiled sharded spin-1 MC purity profile evaluator across realizations."""
    Ls_tuple = tuple(int(x) for x in Ls_half)
    eff_batch = min(4096, max(n_samples, 1))
    n_chunks = max(1, math.ceil(n_samples / eff_batch))
    cache_key = ("mc", N, Ls_tuple, n_chunks, eff_batch)
    if cache_key in _SOLVER_CACHE:
        return _SOLVER_CACHE[cache_key]

    masks = jnp.asarray(np.arange(N)[None, :] < np.asarray(Ls_tuple, dtype=np.int32)[:, None])
    nL = len(Ls_tuple)

    def single(key, phi, M):
        M_sym = 0.5 * (M + M.T)
        M_sym = M_sym - jnp.diag(jnp.diag(M_sym))
        v = emc.spin_variance(phi).astype(M_sym.dtype)
        keys_L = jax.random.split(key, nL)
        q_means, _ = emc._mc_purity_profile_jit(keys_L, v, M_sym, masks, n_chunks, eff_batch)
        return q_means

    ex = _make_sharded_executor(single)
    _SOLVER_CACHE[cache_key] = ex
    return ex


def eval_batch_entropy_profiles(
    key: jnp.ndarray,
    phi_batch: jnp.ndarray,
    M_batch: jnp.ndarray,
    Ls_half: np.ndarray,
    mc_samples: int,
) -> np.ndarray:
    """Evaluate S_2(L) (bits) in parallel across all realizations for L in Ls_half."""
    B, N, _ = phi_batch.shape
    mc_exec = make_mc_profile_solver(N, Ls_half, n_samples=mc_samples)
    keys = jax.random.split(key, B)
    _mc_env = int(os.environ.get("GAUSSIANX_MC_CHUNK", "0"))
    chunk = (
        _mc_env
        if (_mc_env > 0 and jax.default_backend() == "gpu")
        else (16 if (jax.default_backend() == "gpu" and N >= 120) else (32 if jax.default_backend() == "gpu" and N >= 60 else B))
    )
    if B <= chunk:
        q_means = np.asarray(mc_exec(keys, phi_batch, M_batch), dtype=np.float64)
    else:
        parts = []
        for start in range(0, B, chunk):
            end = min(start + chunk, B)
            n_cur = end - start
            k_c, p_c, m_c = keys[start:end], phi_batch[start:end], M_batch[start:end]
            if n_cur < chunk:
                pad = chunk - n_cur
                k_c = jnp.concatenate([k_c, jnp.repeat(k_c[:1], pad, axis=0)], axis=0)
                p_c = jnp.concatenate([p_c, jnp.repeat(p_c[:1], pad, axis=0)], axis=0)
                m_c = jnp.concatenate([m_c, jnp.repeat(m_c[:1], pad, axis=0)], axis=0)
            parts.append(np.asarray(mc_exec(k_c, p_c, m_c)[:n_cur], dtype=np.float64))
        q_means = np.concatenate(parts, axis=0)
    tiny = float(np.finfo(np.float64).tiny)
    trivial = (Ls_half <= 0) | (Ls_half >= N)
    q_safe = np.where(trivial[None, :], 1.0, np.maximum(q_means, tiny))
    return -np.log2(q_safe)


def run_gcs_and_cs_sweep(
    J_batch: jnp.ndarray,
    h_batch: jnp.ndarray,
    g_grid: np.ndarray,
    key: jnp.ndarray,
    *,
    cs_restarts: int = 6,
    gcs_max_steps: int = 180,
    gcs_tol: float = 2e-5,
    dual_init_below: float = 1.35,
    compute_entropy_Ls: np.ndarray | None = None,
    mc_samples: int = 8192,
) -> dict[float, dict[str, np.ndarray]]:
    """Sweep `g` from high to low across `B` realizations with CS-assisted symmetry breaking.

    At each `g`, computes CS (multi-start) and GCS (warm-started from high g, with gentle
    CS-aligned symmetry breaking near the transition and dual warm/CS-seeded start below
    `dual_init_below` to avoid shallow glass local minima). Optionally estimates Rényi-2
    entanglement entropy profiles `S_2(L)` (bits) on the converged GCS states.
    """
    B, N, _ = J_batch.shape
    w_rot, w_rot_h = _w_rot_frame(N)
    cs_exec = make_cs_solver(N, n_restarts=cs_restarts, max_steps=500, tol=1e-9)
    gcs_exec = make_gcs_solver(N, max_steps=gcs_max_steps, tol=gcs_tol)

    g_desc = np.sort(np.asarray(g_grid, dtype=np.float64))[::-1]
    results: dict[float, dict[str, np.ndarray]] = {}

    # Initialize warm state at highest g from |+...+> in rotated w_rot frame + PT M = J / g
    g_top = max(float(g_desc[0]), 1.0)
    m_plus = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0]), (B, N, 3))
    phi_plus_lab = qsk.bloch_to_spinors(m_plus)
    phi_warm = jnp.einsum("nij,bnj->bni", w_rot_h, phi_plus_lab)
    w_warm = jnp.broadcast_to(w_rot, (B, N, 2, 2))
    M_warm = J_batch / g_top

    has_h = bool(float(jnp.max(jnp.abs(h_batch))) > 0.0)

    for gi, g_val in enumerate(g_desc):
        key, k_cs, k_mc, k_kick = jax.random.split(key, 4)
        g_arr = jnp.full((B,), g_val)

        # 1. Multi-start CS
        phi_cs, E_cs, chi_cs, Mx_cs = cs_exec(
            J_batch, h_batch, g_arr, jax.random.split(k_cs, B)
        )

        # 2. Special exact case g == 0 (classical Ising limit: M = 0, S_2 = 0)
        if g_val == 0.0:
            phi_gcs = jnp.einsum("nij,bnj->bni", w_rot_h, phi_cs)
            w_gcs = jnp.broadcast_to(w_rot, (B, N, 2, 2))
            M_gcs = jnp.zeros_like(J_batch)
            E_gcs, chi_gcs, Mx_gcs = E_cs, chi_cs, Mx_cs
            steps_gcs = jnp.zeros((B,), dtype=jnp.int32)
        else:
            # Prepare warm-start candidate; break Z2 symmetry along CS order parameter when h=0
            phi_in, w_in, M_in = phi_warm, w_warm, M_warm
            if (not has_h) and (g_val <= 1.85):
                # Check lab-frame |m_z| of warm state; if still Z2-symmetric, blend 25% of CS m_z!
                m_cs_lab = qsk.spinors_to_bloch(phi_cs)
                # Also add tiny random z-kick in case CS is still paramagnetic (e.g. g=1.7)
                rand_z = 0.02 * jax.random.normal(k_kick, (B, N))
                mz_seed = jnp.where(
                    jnp.max(jnp.abs(m_cs_lab[..., 2]), axis=-1, keepdims=True) > 0.05,
                    0.30 * m_cs_lab[..., 2],
                    rand_z,
                )
                # Check current warm state's body c_n via lab Bloch vector
                m_w_body = qsk.spinors_to_bloch(phi_warm)
                R_w = spin_cartan.su2_to_so3(w_warm)
                m_w_lab = jnp.einsum("rnab,rnb->rna", R_w, m_w_body)
                is_sym = jnp.max(jnp.abs(m_w_lab[..., 2]), axis=-1) < 0.04
                # Perturb lab Bloch vector and map back into w_warm frame
                m_kick = m_w_lab.at[..., 2].add(mz_seed)
                m_kick = m_kick / jnp.linalg.norm(m_kick, axis=-1, keepdims=True)
                phi_kick_lab = qsk.bloch_to_spinors(m_kick)
                phi_kick_body = jnp.einsum(
                    "bnij,bnj->bni", jnp.swapaxes(w_warm.conj(), -1, -2), phi_kick_lab
                )
                phi_in = jnp.where(is_sym[:, None, None], phi_kick_body, phi_warm)

            # For very small g <= 0.3 when not doing dual-init, seed directly from CS + PT M!
            M_pt_scale = float(g_val) / (float(g_val) * float(g_val) + 1.0)
            if (g_val <= 0.3) and (g_val > dual_init_below):
                phi_in = jnp.einsum("nij,bnj->bni", w_rot_h, phi_cs)
                w_in = jnp.broadcast_to(w_rot, (B, N, 2, 2))
                M_in = M_pt_scale * J_batch

            phi_g1, w_g1, M_g1, E_g1, chi_g1, Mx_g1, st_g1 = gcs_exec(
                J_batch, h_batch, g_arr, phi_in, w_in, M_in
            )

            # Deep in spin-glass phase (or small N), also try CS-seeded Chart B start and keep lower E!
            if g_val <= dual_init_below:
                phi_cs_body = jnp.einsum("nij,bnj->bni", w_rot_h, phi_cs)
                M_cs_init = M_pt_scale * J_batch
                phi_g2, w_g2, M_g2, E_g2, chi_g2, Mx_g2, st_g2 = gcs_exec(
                    J_batch,
                    h_batch,
                    g_arr,
                    phi_cs_body,
                    jnp.broadcast_to(w_rot, (B, N, 2, 2)),
                    M_cs_init,
                )
                take2 = E_g2 < E_g1
                phi_gcs = jnp.where(take2[:, None, None], phi_g2, phi_g1)
                w_gcs = jnp.where(take2[:, None, None, None], w_g2, w_g1)
                M_gcs = jnp.where(take2[:, None, None], M_g2, M_g1)
                E_gcs = jnp.where(take2, E_g2, E_g1)
                chi_gcs = jnp.where(take2, chi_g2, chi_g1)
                Mx_gcs = jnp.where(take2, Mx_g2, Mx_g1)
                steps_gcs = jnp.where(take2, st_g2, st_g1)
            else:
                phi_gcs, w_gcs, M_gcs, E_gcs, chi_gcs, Mx_gcs, steps_gcs = (
                    phi_g1,
                    w_g1,
                    M_g1,
                    E_g1,
                    chi_g1,
                    Mx_g1,
                    st_g1,
                )

            phi_warm, w_warm, M_warm = phi_gcs, w_gcs, M_gcs

        entry = {
            "E_cs": np.asarray(E_cs, dtype=np.float64),
            "chi_cs": np.asarray(chi_cs, dtype=np.float64),
            "Mx_cs": np.asarray(Mx_cs, dtype=np.float64),
            "E_gcs": np.asarray(E_gcs, dtype=np.float64),
            "chi_gcs": np.asarray(chi_gcs, dtype=np.float64),
            "Mx_gcs": np.asarray(Mx_gcs, dtype=np.float64),
            "steps_gcs": np.asarray(steps_gcs, dtype=np.int32),
        }

        if compute_entropy_Ls is not None:
            Ls = np.asarray(compute_entropy_Ls, dtype=np.int32)
            if g_val == 0.0:
                entry["S2_profiles"] = np.zeros((B, len(Ls)), dtype=np.float64)
            else:
                entry["S2_profiles"] = eval_batch_entropy_profiles(
                    k_mc, phi_gcs, M_gcs, Ls, mc_samples
                )

        results[float(g_val)] = entry

    return results


# At T <= 0.25 the damped Thermal CS iteration stalls at max |dr| ~ 1.5e-12, so its tolerance is
# 1e-10. Of 64 realizations, some thermal CS starts need more than 2000 steps and up to a third of
# the Thermal Chart B solves at g = 0.5 more than 20000; at 80000, up to 13 still stop at the cap.
THERMAL_CS_TOL, THERMAL_CS_MAX_STEPS, THERMAL_TB_MAX_STEPS = 1e-10, 20000, 80000


def solve_thermal_cs_single(
    J_mat: np.ndarray, h_z: np.ndarray, g: float, T: float, r_init: np.ndarray | None = None, *,
    max_steps: int = THERMAL_CS_MAX_STEPS,
) -> solvers.SolveResult:
    """Damped Weiss mean-field (Thermal CS, M=0) from one start.

    `value` is the Bloch-vector field `r`, `objective` the free energy F and `aux` holds
    `(S, chi_sg)`; `converged` is False when the iteration stops at `max_steps`.
    """
    N = J_mat.shape[0]
    h_vec = np.zeros((N, 3), dtype=np.float64)
    h_vec[:, 0] = g
    h_vec[:, 2] = h_z
    beta = 1.0 / T

    if r_init is None:
        r = np.zeros((N, 3), dtype=np.float64)
        r[:, 0] = math.tanh(beta * max(g, 0.1))
        r[:, 2] = 0.05 * np.sign(np.sum(J_mat, axis=1) + 1e-6)
    else:
        r = r_init.copy()

    change, steps = np.inf, 0
    while change >= THERMAL_CS_TOL and steps < max_steps:
        b = h_vec.copy()
        b[:, 2] += J_mat @ r[:, 2]
        bnorm = np.linalg.norm(b, axis=-1, keepdims=True)
        safe_bn = np.where(bnorm > 1e-14, bnorm, 1.0)
        r_target = np.where(bnorm > 1e-14, np.tanh(beta * safe_bn) * (b / safe_bn), 0.0)
        r_next = 0.6 * r + 0.4 * r_target
        change = float(np.max(np.abs(r_next - r)))
        r, steps = r_next, steps + 1

    E = float(-np.sum(h_vec * r) - 0.5 * (r[:, 2] @ (J_mat @ r[:, 2])))
    rmag = np.clip(np.linalg.norm(r, axis=-1), 0.0, 1.0 - 1e-15)
    p_up = 0.5 * (1.0 + rmag)
    p_dn = 0.5 * (1.0 - rmag)
    S = float(-np.sum(p_up * np.log(p_up) + p_dn * np.log(p_dn)))
    C_zz = np.outer(r[:, 2], r[:, 2])
    np.fill_diagonal(C_zz, 1.0)
    chi_sg = float(np.sum(C_zz * C_zz) / N)
    return solvers.SolveResult(r, change, steps, change < THERMAL_CS_TOL, E - T * S, (S, chi_sg))


def solve_thermal_cs(
    J_mat: np.ndarray, h_z: np.ndarray, g: float, T: float, r_prev: np.ndarray | None, seed: int | tuple[int, ...],
    n_random: int = 4,
) -> solvers.SolveResult:
    """Thermal CS of lowest free energy over several starts; `aux` adds `(converged, steps)` of every start.

    The starts are the previous temperature's solution with a finite random z component (a
    paramagnet carried down from high T keeps z ~ 1e-12 and would not leave it), the default
    start and `n_random` random Bloch vectors, all seeded by `seed`.
    """
    rng = np.random.default_rng(seed)
    starts = [None, *(0.9 * rng.uniform(-1.0, 1.0, (n_random, J_mat.shape[0], 3)) / np.sqrt(3.0))]
    if r_prev is not None:
        kicked = r_prev.copy()
        kicked[:, 2] += 0.3 * rng.standard_normal(J_mat.shape[0])
        starts.append(kicked / np.maximum(1.0, np.linalg.norm(kicked, axis=-1, keepdims=True) / 0.99))
    runs = [solve_thermal_cs_single(J_mat, h_z, g, T, r0) for r0 in starts]
    best = solvers.lowest(runs)
    return dataclasses.replace(best, aux=(*best.aux, [(bool(r.converged), int(r.steps)) for r in runs]))


def make_thermal_chart_b_solver(N: int, max_steps: int = 200, tol: float = 1e-7):
    """Compiled sharded Thermal Chart B solver returning `(u, lam, w, M, F, S, chi_sg, steps)`."""

    def single(J_mat, h_z, g_val, T_val, u0, lam0, w0, M0):
        H = SpinHamiltonian.transverse_ising(J_mat, g=g_val, h_z=h_z)
        st0 = qsk.ThermalChartBState(u0, lam0, w0, M0, 1e-4, 1e-4)
        res = qsk.optimize_thermal_chart_b(
            H, st0, T_val, max_steps=max_steps, tol=tol, dt=0.25, eps_v=1e-4, lam_local=1e-4
        )
        S_val = res.state.entropy()
        _, C_lab = res.state.moments()
        chi_sg = qsk.spin_glass_susceptibility(C_lab)
        return (
            res.state.u,
            res.state.lam,
            res.state.w,
            res.state.M,
            res.free_energy,
            S_val,
            chi_sg,
            res.steps,
        )

    return _make_sharded_executor(single)


# ---------------------------------------------------------------------------
# Benchmark Runners (Data Generation -> CSVs)
# ---------------------------------------------------------------------------


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    n = len(x)
    m = float(np.mean(x))
    se = float(np.std(x, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return m, se


# Transverse fields of the exact comparison (Figs. 1, 2 left and 6).
EXACT_G_GRID = np.array(
    [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.15, 1.3, 1.4, 1.5, 1.6, 1.75, 1.9, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0]
)
EXACT_FIELDS = ("E_min", "E_max", "chi_ed", "Mx_ed", "E_cs", "chi_cs", "Mx_cs", "E_gcs", "chi_gcs", "Mx_gcs")
EXACT_SHARD_DIR = _THIS_DIR / "exact_shards"
EXACT_GCS_MAX_STEPS = 160


def exact_shard_path(N: int, shard: int, shards: int, gcs_max_steps: int | None = None) -> Path:
    """Checkpoint of one exact-comparison shard; a non-default GCS step cap is part of the name."""
    cap = "" if gcs_max_steps is None else f"_cap{gcs_max_steps}"
    return EXACT_SHARD_DIR / f"N{N}{cap}_shard{shard:04d}of{shards}.npz"


def transverse_ising_extremes(J_mat: np.ndarray, h_z: np.ndarray, g: float, tol: float = 1e-10) -> dict[str, float]:
    r"""Exact ground and top energies, $\chi_{\mathrm{sg}}$ and $M_x$ of the ground state from QuSpin.

    Needs the optional `quspin` extra. At $h = 0$ both solves run in the sectors of the spin
    flip $\prod_n \sigma_n^x$; the ground state lies in the even one for $g > 0$, and the top
    energy is the larger of the two sectors. Otherwise the full basis is used. ARPACK raises
    if it does not converge.
    """
    from gaussianx.ed import basis_occupations, quspin_ground_state, to_quspin_hamiltonian

    N = J_mat.shape[0]
    with jax.enable_x64():  # the bridge returns JAX arrays, which would otherwise be float32
        op = SpinHamiltonian.transverse_ising(J_mat, g, h_z)
        if g == 0.0:
            # Classical Ising limit: <sigma_n^z sigma_m^z> = +-1, so chi_sg = N and M_x = 0.
            diag = to_quspin_hamiltonian(op).diagonal()
            return dict(E_min=diag.min(), E_max=diag.max(), chi=float(N), M_x=0.0, residual=0.0)
        flip_symmetric = not np.any(np.asarray(h_z))
        hams = [to_quspin_hamiltonian(op, zblock=z) for z in ((0, -1) if flip_symmetric else (None,))]
        E_min, psi = quspin_ground_state(hams[0], tol=tol)
        E_min, psi = float(E_min), np.asarray(psi)
        E_max = max(float(H.eigsh(k=1, which="LA", tol=tol, return_eigenvectors=False)[0]) for H in hams)
        residual = float(np.linalg.norm(hams[0].dot(psi) - E_min * psi))
        # sigma^z_n sigma^z_m and sigma^x_n commute with the spin flip, so both are evaluated in
        # the basis of the solve; chi_sg and M_x sum over all sites, so the bit order is immaterial.
        basis = hams[0].basis
        sigma_z = 1.0 - 2.0 * basis_occupations(basis)  # (states, N)
        C_zz = (sigma_z.T * np.abs(psi) ** 2) @ sigma_z
        sum_x = to_quspin_hamiltonian(SpinHamiltonian.transverse_ising(np.zeros((N, N)), -1.0), basis=basis)
        chi = float(qsk.spin_glass_susceptibility(C_zz))
        M_x = float(sum_x.expt_value(psi).real)
    return dict(E_min=E_min, E_max=E_max, chi=chi, M_x=M_x, residual=residual)


def exact_comparison_shard(
    N: int, samples: int, shard: int, shards: int, seed: int, gcs_max_steps: int = EXACT_GCS_MAX_STEPS
) -> dict[str, np.ndarray]:
    """CS, GCS and exact extremes for realizations `shard, shard + shards, ...` of `samples`.

    Couplings depend only on `(seed, N, realization)`, so any sharding samples the same
    disorder. Returns `(n_g, B)` arrays keyed by `EXACT_FIELDS`, the GCS steps taken
    (`steps_gcs`; a solve that reaches `gcs_max_steps` did not meet its tolerance) and the
    realization indices.
    """
    picked = np.arange(shard, samples, shards)
    keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), N), samples)[picked]
    J_b, h_b = jax.vmap(lambda k: qsk.sample_qsk_couplings(k, N, J=1.0, h=0.0))(keys)
    sweep = run_gcs_and_cs_sweep(
        J_b,
        h_b,
        EXACT_G_GRID,
        jax.random.fold_in(jax.random.PRNGKey(seed + 1), N * 100_003 + shard),
        cs_restarts=8,
        gcs_max_steps=gcs_max_steps,
        gcs_tol=1e-6,
        dual_init_below=1.55,
    )
    out = {k: np.empty((len(EXACT_G_GRID), len(picked))) for k in EXACT_FIELDS}
    out["residual"] = np.zeros((len(EXACT_G_GRID), len(picked)))
    out["steps_gcs"] = np.stack([sweep[float(g)]["steps_gcs"] for g in EXACT_G_GRID])
    for gi, g_val in enumerate(EXACT_G_GRID):
        for i in range(len(picked)):
            ed = transverse_ising_extremes(np.asarray(J_b[i]), np.asarray(h_b[i]), float(g_val))
            for k, v in zip(EXACT_FIELDS[:4], (ed["E_min"], ed["E_max"], ed["chi"], ed["M_x"])):
                out[k][gi, i] = float(v)
            out["residual"][gi, i] = ed["residual"]
        sw = sweep[float(g_val)]
        for k in EXACT_FIELDS[4:]:
            out[k][gi] = sw[k]
        for k in ("E_cs", "E_gcs"):
            assert np.all(out[k][gi] >= out["E_min"][gi] - 1e-8), f"{k} below ED at N={N}, g={g_val}"
    out["realization"] = picked
    return out


def exact_rows(N: int, arrays: dict[str, np.ndarray]) -> tuple[list[dict], list[dict], list[dict]]:
    """Fig. 1 (main and inset), Fig. 2 left and Fig. 6 rows from `exact_comparison_shard` arrays."""
    fig1_rows, fig2_rows, fig6_rows = [], [], []
    n = arrays["E_min"].shape[1]
    for gi, g_val in enumerate(EXACT_G_GRID):
        E_min = arrays["E_min"][gi]
        W = arrays["E_max"][gi] - E_min
        W_mean = float(np.mean(W))
        for mname, tag in [("ED", "ed"), ("GCS", "gcs"), ("CS", "cs")]:
            E_arr = E_min if tag == "ed" else arrays[f"E_{tag}"][gi]
            chi_arr, Mx_arr = arrays[f"chi_{tag}"][gi], arrays[f"Mx_{tag}"][gi]
            # Fig. 1 main: eps = mean(E_var - E_min) / mean(E_max - E_min)
            dE = E_arr - E_min
            eps = float(np.mean(dE) / W_mean)
            # Ratio SE via delta method on (dE - eps * W) / W_mean
            eps_se = float(np.std(dE - eps * W, ddof=1) / (math.sqrt(n) * W_mean)) if n > 1 else 0.0
            e_m, e_se = _mean_se(E_arr / N)
            common = dict(N=N, g=float(g_val), method=mname, n_samples=n)
            fig1_rows.append(
                dict(
                    panel="main",
                    **common,
                    E_per_spin=e_m,
                    E_per_spin_se=e_se,
                    eps=eps,
                    eps_se=eps_se,
                    dE_cs_gcs_per_spin=np.nan,
                    dE_cs_gcs_se=np.nan,
                    pt2_per_spin=np.nan,
                )
            )
            c_m, c_se = _mean_se(chi_arr)
            fig2_rows.append(
                dict(
                    panel="left_ed_compare",
                    **common,
                    chi_sg=c_m,
                    chi_sg_se=c_se,
                    chi_sg_per_N=c_m / N,
                    chi_sg_per_N_se=c_se / N,
                )
            )
            mx_m, mx_se = _mean_se(Mx_arr)
            fig6_rows.append(
                dict(
                    panel="figS1_Mx",
                    N=N,
                    h=0.0,
                    g=float(g_val),
                    method=mname,
                    chi_sg_per_N=c_m / N,
                    chi_sg_per_N_se=c_se / N,
                    C_bits=np.nan,
                    C_se=np.nan,
                    M_x=mx_m,
                    M_x_se=mx_se,
                    n_samples=n,
                )
            )
        # Fig. 1 inset values from the same realizations
        if any(abs(g_val - gt) < 1e-9 for gt in (0.1, 1.0, 1.5, 2.0, 3.0)):
            diff_m, diff_se = _mean_se((arrays["E_cs"][gi] - arrays["E_gcs"][gi]) / N)
            fig1_rows.append(
                dict(
                    panel="inset_scaling",
                    N=N,
                    g=float(g_val),
                    method="CS_minus_GCS",
                    E_per_spin=np.nan,
                    E_per_spin_se=np.nan,
                    eps=np.nan,
                    eps_se=np.nan,
                    dE_cs_gcs_per_spin=diff_m,
                    dE_cs_gcs_se=diff_se,
                    pt2_per_spin=((N - 1.0) / N) / (8.0 * g_val),
                    n_samples=n,
                )
            )
    return fig1_rows, fig2_rows, fig6_rows


def load_exact_shards(
    N: int, shards: int, fields: tuple[str, ...], gcs_max_steps: int | None = None
) -> dict[str, np.ndarray]:
    """Concatenate the `shards` checkpoints of size N into `(n_g, samples)` arrays ordered by realization."""
    parts = [np.load(exact_shard_path(N, i, shards, gcs_max_steps)) for i in range(shards)]
    realization = np.concatenate([p["realization"] for p in parts])
    if not np.array_equal(np.sort(realization), np.arange(realization.size)):
        raise ValueError(f"N={N}: shards do not hold realizations 0..{realization.size - 1} exactly once")
    order = np.argsort(realization)
    return {k: np.concatenate([p[k] for p in parts], axis=1)[:, order] for k in fields}


def merge_exact_shards(sizes: list[int], shards: int, outdir: Path) -> None:
    """Replace the exact-comparison rows of `sizes` in the saved CSVs with the merged shards."""
    import pandas as pd

    rows = ([], [], [])
    for N in sizes:
        arrays = load_exact_shards(N, shards, (*EXACT_FIELDS, "residual"))
        print(f"  N={N}: {arrays['E_min'].shape[1]} realizations, max ED residual {arrays['residual'].max():.2e}")
        for acc, new in zip(rows, exact_rows(N, arrays)):
            acc.extend(new)
    panels = {"fig1_energy": ("main", "inset_scaling"), "fig2_chi_sg": ("left_ed_compare",), "fig5_finite_h": ("figS1_Mx",)}
    for (name, kept), new in zip(panels.items(), rows):
        df = pd.read_csv(outdir / f"{name}.csv")
        df = df[~(df["panel"].isin(kept) & df["N"].isin(sizes))]
        df = pd.concat([df, pd.DataFrame(new)], ignore_index=True).sort_values(["panel", "N", "g"], kind="stable")
        df.to_csv(outdir / f"{name}.csv", index=False, lineterminator="\n")
        print(f"  Wrote {outdir / name}.csv ({len(df)} rows)")


def exact_cap_check(N: int, shards: int, caps: tuple[int, int], outdir: Path) -> None:
    """Write `gcs_cap_check.csv`: GCS results at two step caps on the same realizations.

    Per g: the fraction of solves that reach each cap, and the changes of E/N, chi_sg and M_x
    from the lower to the higher cap.
    """
    import pandas as pd

    arrays = [load_exact_shards(N, shards, ("E_gcs", "chi_gcs", "Mx_gcs", "steps_gcs"), cap) for cap in caps]
    lo, hi = arrays
    dE, dchi, dMx = ((hi[k] - lo[k]) for k in ("E_gcs", "chi_gcs", "Mx_gcs"))
    rows = [
        dict(
            N=N, g=float(g), n_samples=lo["E_gcs"].shape[1],
            **{f"at_cap{cap}": float(np.mean(a["steps_gcs"][gi] >= cap)) for cap, a in zip(caps, arrays)},
            dE_per_spin_mean=float(np.mean(dE[gi]) / N), dE_per_spin_min=float(np.min(dE[gi]) / N),
            dchi_mean=float(np.mean(dchi[gi])), dchi_absmax=float(np.max(np.abs(dchi[gi]))),
            dMx_mean=float(np.mean(dMx[gi])), dMx_absmax=float(np.max(np.abs(dMx[gi]))),
        )
        for gi, g in enumerate(EXACT_G_GRID)
    ]
    path = outdir / "gcs_cap_check.csv"
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
    print(f"  Wrote {path}", flush=True)


# Published Fig. 5 grid: N = 150, h/J = 0, 0.1, ..., 1 and g/J = 0, 0.1, ..., 3.
FINITE_H_FIELDS = np.round(np.arange(0.0, 1.01, 0.1), 2)
FINITE_H_G_GRID = np.round(np.arange(0.0, 3.01, 0.1), 2)
FINITE_H_SHARD_DIR = _THIS_DIR / "finite_h_shards"
FINITE_H_GCS_MAX_STEPS = 130


def finite_h_subsystems(N: int) -> np.ndarray:
    """Subsystem sizes L of the Eq. (6) fit, on the half arch [1, N/2]."""
    return np.unique(np.r_[1, 2, 3, np.linspace(1, N // 2, 9, dtype=int)])


def finite_h_shard(
    N: int, h_val: float, samples: int, shard: int, shards: int, seed: int, mc_samples: int
) -> dict[str, np.ndarray]:
    """GCS chi_sg and S_2(L) sufficient statistics (count, sum, sum of squares) over `FINITE_H_G_GRID`.

    Realizations `shard, shard + shards, ...` of `samples`; couplings depend only on
    `(seed, N, h, realization)`.
    """
    picked = np.arange(shard, samples, shards)
    root = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), N), int(round(100 * h_val)))
    keys = jax.random.split(root, samples)[picked]
    J_b, h_b = jax.vmap(lambda k: qsk.sample_qsk_couplings(k, N, J=1.0, h=h_val))(keys)
    sweep = run_gcs_and_cs_sweep(
        J_b,
        h_b,
        FINITE_H_G_GRID,
        jax.random.fold_in(jax.random.fold_in(root, samples), shard),
        cs_restarts=6,
        gcs_max_steps=FINITE_H_GCS_MAX_STEPS,
        gcs_tol=5e-5,
        dual_init_below=0.0,
        compute_entropy_Ls=finite_h_subsystems(N),
        mc_samples=mc_samples,
    )
    chi = np.stack([sweep[float(g)]["chi_gcs"] for g in FINITE_H_G_GRID])  # (n_g, B)
    S2 = np.stack([sweep[float(g)]["S2_profiles"] for g in FINITE_H_G_GRID])  # (n_g, B, n_L)
    return dict(
        count=np.array(len(picked)),
        chi_sum=chi.sum(1),
        chi_sumsq=(chi**2).sum(1),
        S2_sum=S2.sum(1),
        S2_sumsq=(S2**2).sum(1),
        at_cap=np.array([np.sum(sweep[float(g)]["steps_gcs"] >= FINITE_H_GCS_MAX_STEPS) for g in FINITE_H_G_GRID]),
        seed=np.array(seed),
    )


def merge_finite_h_shards(N: int, shards: int, outdir: Path) -> None:
    """Replace the Fig. 5 rows in `fig5_finite_h.csv` with the merged shards at size N."""
    import pandas as pd

    Ls = finite_h_subsystems(N)
    rows = []
    for h_val in FINITE_H_FIELDS:
        parts = [np.load(FINITE_H_SHARD_DIR / f"N{N}_h{h_val:.1f}_shard{i:04d}of{shards}.npz") for i in range(shards)]
        n = sum(int(p["count"]) for p in parts)
        stat = {k: sum(p[k] for p in parts) / n for k in ("chi_sum", "chi_sumsq", "S2_sum", "S2_sumsq", "at_cap")}
        se = {k: np.sqrt(np.maximum(stat[f"{k}_sumsq"] - stat[f"{k}_sum"] ** 2, 0.0) * n / (n - 1) / n) for k in ("chi", "S2")}
        for gi, g_val in enumerate(FINITE_H_G_GRID):
            C_hat, se_C = (
                emc.fit_entropy_profile(Ls, stat["S2_sum"][gi], N, se["S2"][gi])[:2] if g_val > 0 else (0.0, 0.0)
            )
            rows.append(
                dict(
                    panel="fig5_finite_h",
                    N=N,
                    h=float(h_val),
                    g=float(g_val),
                    method="GCS",
                    chi_sg_per_N=stat["chi_sum"][gi] / N,
                    chi_sg_per_N_se=se["chi"][gi] / N,
                    C_bits=C_hat,
                    C_se=se_C,
                    M_x=np.nan,
                    M_x_se=np.nan,
                    n_samples=n,
                    gcs_at_cap=stat["at_cap"][gi],
                )
            )
    path = outdir / "fig5_finite_h.csv"
    df = pd.read_csv(path)
    df = pd.concat([df[df["panel"] != "fig5_finite_h"], pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(path, index=False, lineterminator="\n")
    print(f"  Wrote {path} ({len(df)} rows; Fig. 5 at N={N}, {len(FINITE_H_FIELDS)} fields)")


def run_thermal_benchmark(n_th: int, seed: int) -> list[dict]:
    """Stage 6: Fixed-Ancilla Thermal Chart B vs Thermal CS vs exact thermal ED at N = 8; rows of `thermal_qsk.csv`."""
    print("\n[6/6] Bonus Fixed-Ancilla Thermal Chart B vs Thermal CS vs Thermal ED (N = 8)...")
    t0 = time.perf_counter()
    N_th = 8
    T_grid = np.array([0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.4, 2.0, 3.0], dtype=np.float64)
    T_desc = T_grid[::-1]
    w_rot_th, _ = _w_rot_frame(N_th)
    th_exec = make_thermal_chart_b_solver(N_th, max_steps=THERMAL_TB_MAX_STEPS, tol=1e-7)

    # The stage has its own key so that it can run alone (--thermal-only).
    key, k_s = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), 6))
    J_th_b, h_th_b = jax.vmap(lambda k: qsk.sample_qsk_couplings(k, N_th, J=1.0, h=0.0))(
        jax.random.split(k_s, n_th)
    )
    J_th_np = np.asarray(J_th_b, dtype=np.float64)
    h_th_np = np.asarray(h_th_b, dtype=np.float64)

    thermal_rows = []
    for g_th in (0.5, 1.2):
        # Exact thermal ED for all realizations and temperatures
        ed_F = np.zeros((n_th, len(T_desc)))
        ed_S = np.zeros((n_th, len(T_desc)))
        ed_chi = np.zeros((n_th, len(T_desc)))
        for i in range(n_th):
            ed_F[i], ed_S[i], ed_chi[i] = exact_thermal_ed_qsk(
                J_th_np[i], h_th_np[i], g_th, T_desc
            )

        # Thermal CS (product M=0) cooling sweep, several starts at each temperature
        tcs_F = np.zeros((n_th, len(T_desc)))
        tcs_S = np.zeros((n_th, len(T_desc)))
        tcs_chi = np.zeros((n_th, len(T_desc)))
        tcs_unconverged = np.zeros((n_th, len(T_desc)), dtype=bool)
        tcs_starts_capped = np.zeros((n_th, len(T_desc)), dtype=int)
        r_prev = [None] * n_th
        for ti, T_val in enumerate(T_desc):
            for i in range(n_th):
                res = solve_thermal_cs(
                    J_th_np[i], h_th_np[i], g_th, float(T_val), r_prev[i], seed=(seed, ti, i)
                )
                r_prev[i] = res.value
                tcs_F[i, ti] = res.objective
                tcs_S[i, ti], tcs_chi[i, ti] = res.aux[:2]
                tcs_unconverged[i, ti] = not res.converged
                tcs_starts_capped[i, ti] = sum(not converged for converged, _ in res.aux[2])

        # Thermal Chart B (Cartan entangled) cooling sweep from high T -> low T
        u_cur = jnp.broadcast_to(
            spin_cartan.exp_su2(jnp.array([0.2, math.pi / 2.0, 0.0])), (n_th, N_th, 2, 2)
        )
        w_cur = jnp.broadcast_to(w_rot_th, (n_th, N_th, 2, 2))
        lam_cur = jnp.full((n_th, N_th), 2.0 * g_th / float(T_desc[0]))
        M_cur = 0.25 * J_th_b / max(g_th, 0.8)

        for ti, T_val in enumerate(T_desc):
            g_arr = jnp.full((n_th,), g_th)
            T_arr = jnp.full((n_th,), float(T_val))
            # Add tiny symmetry-breaking rotation in u when cooling into low T
            key, k_u = jax.random.split(key)
            du_kick = 0.05 * jax.random.normal(k_u, (n_th, N_th, 3))
            u_in = u_cur @ spin_cartan.exp_su2(du_kick)
            u_cur, lam_cur, w_cur, M_cur, F_tb, S_tb, chi_tb, steps_tb = th_exec(
                J_th_b, h_th_b, g_arr, T_arr, u_in, lam_cur, w_cur, M_cur
            )
            F_tb_np = np.asarray(F_tb, dtype=np.float64)
            S_tb_np = np.asarray(S_tb, dtype=np.float64)
            chi_tb_np = np.asarray(chi_tb, dtype=np.float64)

            # Verify Gibbs-Bogoliubov variational bound F_var >= F_ED!
            min_gap_tb = float(np.min(F_tb_np - ed_F[:, ti]))
            min_gap_cs = float(np.min(tcs_F[:, ti] - ed_F[:, ti]))
            assert min_gap_tb >= -1e-8, f"ThermalChartB below ED: {min_gap_tb:.3e}"
            assert min_gap_cs >= -1e-8, f"ThermalCS below ED: {min_gap_cs:.3e}"

            # Thermal Chart B solves whose free energy lies above that of the chosen thermal CS solve
            above_cs = {
                "ThermalED": 0,
                "ThermalChartB": int(np.sum(F_tb_np > tcs_F[:, ti] + 1e-10)),
                "ThermalCS": 0,
            }
            # Solves that stopped at their step cap (Thermal CS: the chosen start, and among all starts)
            capped = {
                "ThermalED": (0, 0),
                "ThermalChartB": (int(np.sum(np.asarray(steps_tb) >= THERMAL_TB_MAX_STEPS)),) * 2,
                "ThermalCS": (int(tcs_unconverged[:, ti].sum()), int(tcs_starts_capped[:, ti].sum())),
            }
            for mname, F_v, S_v, chi_v, min_gap in [
                ("ThermalED", ed_F[:, ti], ed_S[:, ti], ed_chi[:, ti], 0.0),
                ("ThermalChartB", F_tb_np, S_tb_np, chi_tb_np, min_gap_tb),
                ("ThermalCS", tcs_F[:, ti], tcs_S[:, ti], tcs_chi[:, ti], min_gap_cs),
            ]:
                fm, fse = _mean_se(F_v / N_th)
                sm, sse = _mean_se(S_v / N_th)
                cm, cse = _mean_se(chi_v)
                thermal_rows.append(
                    dict(
                        N=N_th,
                        g=g_th,
                        T=float(T_val),
                        method=mname,
                        F_per_spin=fm,
                        F_per_spin_se=fse,
                        S_per_spin=sm,
                        S_per_spin_se=sse,
                        chi_sg=cm,
                        chi_sg_se=cse,
                        F_minus_FED_min=min_gap / N_th,
                        n_samples=n_th,
                        n_at_step_cap=capped[mname][0],
                        starts_at_step_cap=capped[mname][1],
                        n_above_thermal_cs=above_cs[mname],
                    )
                )
    print(f"  Done Thermal Chart B in {time.perf_counter() - t0:.1f}s.")
    return thermal_rows


def run_all_benchmarks(args) -> dict[str, pd.DataFrame]:
    """Execute all QSK benchmarks and write CSV outputs."""
    import pandas as pd

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    t_global = time.perf_counter()

    key = jax.random.PRNGKey(args.seed)

    def n_samp_for(N: int, default_n: int) -> int:
        return args.samples if args.samples > 0 else default_n

    # ------------------------------------------------------------------
    # 1. Exact ED + CS + GCS for N = 8, 12 (Figs. 1, 2 left, 6)
    # ------------------------------------------------------------------
    print(f"\n[1/6] Exact ED + CS + GCS for N = {args.exact_sizes} (Figs. 1, 2 left, 6)...")
    t0 = time.perf_counter()
    fig1_rows, fig2_rows, fig5_rows = [], [], []  # fig5_rows also holds Fig. 6 M_x rows
    for N_ed in args.exact_sizes:
        rows = exact_rows(N_ed, exact_comparison_shard(N_ed, args.exact_samples, 0, 1, args.seed))
        for acc, new in zip((fig1_rows, fig2_rows, fig5_rows), rows):
            acc.extend(new)
    print(f"  Done exact comparisons in {time.perf_counter() - t0:.1f}s.")

    # ------------------------------------------------------------------
    # 2. Fig. 1 Inset scaling sizes N in {16, 32, 64} (N=100 shared below!)
    # ------------------------------------------------------------------
    print("\n[2/6] Fig. 1 inset energy gain scaling for N = 16, 32, 64...")
    t0 = time.perf_counter()
    g_inset = np.array([0.1, 1.0, 1.5, 2.0, 3.0], dtype=np.float64)
    for N_in, n_def in [(16, 32), (32, 24), (64, 8)]:
        ns = n_samp_for(N_in, n_def)
        key, k_s, k_sw = jax.random.split(key, 3)
        J_b, h_b = jax.vmap(lambda k: qsk.sample_qsk_couplings(k, N_in, J=1.0, h=0.0))(
            jax.random.split(k_s, ns)
        )
        sw_in = run_gcs_and_cs_sweep(
            J_b,
            h_b,
            g_inset,
            k_sw,
            cs_restarts=6,
            gcs_max_steps=140,
            gcs_tol=3e-5,
            dual_init_below=1.3 if N_in <= 16 else 0.0,
        )
        for g_val in g_inset:
            E_cs = sw_in[float(g_val)]["E_cs"]
            E_gcs = sw_in[float(g_val)]["E_gcs"]
            diff_m, diff_se = _mean_se((E_cs - E_gcs) / N_in)
            pt2 = ((N_in - 1.0) / N_in) / (8.0 * g_val)
            fig1_rows.append(
                dict(
                    panel="inset_scaling",
                    N=N_in,
                    g=float(g_val),
                    method="CS_minus_GCS",
                    E_per_spin=np.nan,
                    E_per_spin_se=np.nan,
                    eps=np.nan,
                    eps_se=np.nan,
                    dE_cs_gcs_per_spin=diff_m,
                    dE_cs_gcs_se=diff_se,
                    pt2_per_spin=pt2,
                    n_samples=ns,
                )
            )
    print(f"  Done N=16,32,64 inset scaling in {time.perf_counter() - t0:.1f}s.")

    # ------------------------------------------------------------------
    # 3. Large-N QSK sweeps (shared across Figs. 1 inset, 2 right, 3 top, 4, 5 at h=0)
    # ------------------------------------------------------------------
    print("\n[3/6] Large-N QSK sweeps (Fig. 2 right zoom + Figs. 3 & 4 entropy)...")
    t0 = time.perf_counter()
    zoom_sizes = sorted(set(args.sizes))
    ent_sizes = sorted(set(args.entropy_sizes))
    all_large_N = sorted(set(zoom_sizes) | set(ent_sizes) | {100})

    g_zoom = np.array(
        [1.0, 1.2, 1.35, 1.45, 1.5, 1.6, 1.75, 1.9, 2.0, 2.15, 2.3],
        dtype=np.float64,
    )
    g_full_ent = np.array(
        [0.0, 0.1, 0.5, 0.8, 1.0, 1.2, 1.35, 1.45, 1.5, 1.6, 1.75, 1.9, 2.0, 2.15, 2.3, 2.6, 3.0],
        dtype=np.float64,
    )

    fig3_rows = []
    fig4_rows = []
    n50_h0_cache = {}  # Reuse N=50, h=0 for Fig. 5!

    for N_val in all_large_N:
        need_zoom = N_val in zoom_sizes
        need_ent = N_val in ent_sizes
        need_inset = N_val == 100

        g_parts = []
        if need_zoom:
            g_parts.append(g_zoom)
        if need_ent:
            g_parts.append(g_full_ent)
        if need_inset:
            g_parts.append(g_inset)
        g_union = np.unique(np.round(np.concatenate(g_parts), 6))

        # Calibrated default realization counts for ~2-4 min local CPU run
        if N_val <= 20:
            ns = n_samp_for(N_val, 32)
            tol_n, max_st = 3e-5, 140
        elif N_val <= 35:
            ns = n_samp_for(N_val, 24)
            tol_n, max_st = 3e-5, 140
        elif N_val <= 60:
            ns = n_samp_for(N_val, 16)
            tol_n, max_st = 5e-5, 130
        else:
            ns = n_samp_for(N_val, 8)
            tol_n, max_st = 8e-5, 100

        # Half-arch subsystem sizes L in [1, N/2] (mirrored symmetrically for Fig. 3 via Schmidt symmetry)
        Ls_ent = None
        if need_ent:
            Ls_ent = np.unique(
                np.r_[1, 2, 3, np.linspace(1, N_val // 2, 9, dtype=int)]
            )

        ts_n = time.perf_counter()
        key, k_s, k_sw = jax.random.split(key, 3)
        J_b, h_b = jax.vmap(lambda k: qsk.sample_qsk_couplings(k, N_val, J=1.0, h=0.0))(
            jax.random.split(k_s, ns)
        )
        sw = run_gcs_and_cs_sweep(
            J_b,
            h_b,
            g_union,
            k_sw,
            cs_restarts=6,
            gcs_max_steps=max_st,
            gcs_tol=tol_n,
            dual_init_below=0.0,
            compute_entropy_Ls=Ls_ent,
            mc_samples=args.mc_samples,
        )
        print(
            f"  N={N_val:3d} ({ns} realizations, {len(g_union)} g-pts) finished in "
            f"{time.perf_counter() - ts_n:.1f}s."
        )

        # Record Fig. 1 inset at N=100
        if need_inset:
            for g_val in g_inset:
                E_cs = sw[float(g_val)]["E_cs"]
                E_gcs = sw[float(g_val)]["E_gcs"]
                diff_m, diff_se = _mean_se((E_cs - E_gcs) / N_val)
                pt2 = ((N_val - 1.0) / N_val) / (8.0 * g_val)
                fig1_rows.append(
                    dict(
                        panel="inset_scaling",
                        N=N_val,
                        g=float(g_val),
                        method="CS_minus_GCS",
                        E_per_spin=np.nan,
                        E_per_spin_se=np.nan,
                        eps=np.nan,
                        eps_se=np.nan,
                        dE_cs_gcs_per_spin=diff_m,
                        dE_cs_gcs_se=diff_se,
                        pt2_per_spin=pt2,
                        n_samples=ns,
                    )
                )

        # Record Fig. 2 right zoom (g in [1.0, 2.3])
        if need_zoom:
            for g_val in g_union:
                if 1.0 - 1e-9 <= g_val <= 2.3 + 1e-9:
                    for mname, k_chi in [("GCS", "chi_gcs"), ("CS", "chi_cs")]:
                        c_m, c_se = _mean_se(sw[float(g_val)][k_chi])
                        fig2_rows.append(
                            dict(
                                panel="right_zoom",
                                N=N_val,
                                g=float(g_val),
                                method=mname,
                                chi_sg=c_m,
                                chi_sg_se=c_se,
                                chi_sg_per_N=c_m / N_val,
                                chi_sg_per_N_se=c_se / N_val,
                                n_samples=ns,
                            )
                        )

        # Record Fig. 3 top (g = 1.0) & Fig. 4 (C vs g)
        if need_ent and Ls_ent is not None:
            for g_val in g_union:
                prof = sw[float(g_val)]["S2_profiles"]  # (ns, nL)
                S2_mean = np.mean(prof, axis=0)
                S2_se = (
                    np.std(prof, axis=0, ddof=1) / math.sqrt(ns)
                    if ns > 1
                    else np.zeros_like(S2_mean)
                )
                # Fit Eq. (6) on L in (0, N/2] (symmetric arch!)
                half_mask = (Ls_ent > 0) & (Ls_ent <= N_val // 2)
                C_hat, se_C, A_hat, B_hat, rmse = emc.fit_entropy_profile(
                    Ls_ent[half_mask], S2_mean[half_mask], N_val, S2_se[half_mask]
                )
                # Also compute disorder-averaged C standard error via jackknife/per-sample fits
                # or directly from profile spread at L=1..N/2
                i_half = int(np.argmin(np.abs(Ls_ent - N_val // 2)))
                i_one = int(np.argmin(np.abs(Ls_ent - 1)))
                fig4_rows.append(
                    dict(
                        N=N_val,
                        g=float(g_val),
                        C_bits=C_hat,
                        C_se=se_C,
                        A_fit=A_hat,
                        B_fit=B_hat,
                        S2_half=float(S2_mean[i_half]),
                        S2_1=float(S2_mean[i_one]),
                        fit_rmse=rmse,
                        n_samples=ns,
                    )
                )

                if abs(g_val - 1.0) < 1e-9:
                    # Build exact Schmidt-symmetric full arch [0, ..., N] from [1, ..., N/2]
                    arch_map = {0: (0.0, 0.0), N_val: (0.0, 0.0)}
                    for li, L_val in enumerate(Ls_ent):
                        arch_map[int(L_val)] = (float(S2_mean[li]), float(S2_se[li]))
                        arch_map[int(N_val - L_val)] = (float(S2_mean[li]), float(S2_se[li]))
                    Ls_full = np.array(sorted(arch_map.keys()), dtype=np.int32)
                    S2_fit_full = emc.eq6_entropy_model(Ls_full, C_hat, B_hat, N_val)
                    for li, L_val in enumerate(Ls_full):
                        s_m, s_e = arch_map[int(L_val)]
                        fig3_rows.append(
                            dict(
                                ensemble="QSK_GCS_g1",
                                N=N_val,
                                L=int(L_val),
                                S2_bits=s_m,
                                S2_se=s_e,
                                S2_fit=float(S2_fit_full[li]),
                                C_fit=C_hat,
                                A_fit=A_hat,
                                B_fit=B_hat,
                                n_samples=ns,
                            )
                        )

                if N_val == 50:
                    c_m, c_se = _mean_se(sw[float(g_val)]["chi_gcs"])
                    n50_h0_cache[float(g_val)] = (
                        c_m / N_val,
                        c_se / N_val,
                        C_hat,
                        se_C,
                        ns,
                    )

    print(f"  Done large-N sweeps in {time.perf_counter() - t0:.1f}s.")

    # ------------------------------------------------------------------
    # 4. Random Weighted Graph States (Fig. 3 bottom: BOTH Var=1/(2N) & Var=1/N)
    # ------------------------------------------------------------------
    print("\n[4/6] Random WGS V(M)|+...+> for N = 50, 100, 150, 200 (Var=1/(2N) & 1/N)...")
    t0 = time.perf_counter()
    n_wgs = n_samp_for(100, 24)
    wgs_mc = min(args.mc_samples, 8192)
    for ens_name, var_factor in [
        ("WGS_GOE_1over2N", 0.5),
        ("WGS_text_1overN", 1.0),
    ]:
        for N_w in sorted(set(args.wgs_sizes)):
            phi_batch = jnp.broadcast_to(
                jnp.array([1.0, 1.0], dtype=jnp.complex128) / math.sqrt(2.0), (n_wgs, N_w, 2)
            )
            Ls_half = np.unique(np.r_[1, 2, np.linspace(1, N_w // 2, 10, dtype=int)])
            key, km, kmc = jax.random.split(key, 3)

            def _sample_M(k):
                raw = jax.random.normal(k, (N_w, N_w)) * math.sqrt(var_factor / N_w)
                tri = jnp.triu(raw, 1)
                return tri + tri.T

            M_batch = jax.vmap(_sample_M)(jax.random.split(km, n_wgs))
            S2_arr = eval_batch_entropy_profiles(kmc, phi_batch, M_batch, Ls_half, wgs_mc)
            S2_mean = np.mean(S2_arr, axis=0)
            S2_se = (
                np.std(S2_arr, axis=0, ddof=1) / math.sqrt(n_wgs)
                if n_wgs > 1
                else np.zeros_like(S2_mean)
            )
            C_hat, _, A_hat, B_hat, _ = emc.fit_entropy_profile(
                Ls_half, S2_mean, N_w, S2_se
            )
            arch_map = {0: (0.0, 0.0), N_w: (0.0, 0.0)}
            for li, L_val in enumerate(Ls_half):
                arch_map[int(L_val)] = (float(S2_mean[li]), float(S2_se[li]))
                arch_map[int(N_w - L_val)] = (float(S2_mean[li]), float(S2_se[li]))
            Ls_full = np.array(sorted(arch_map.keys()), dtype=np.int32)
            S2_fit = emc.eq6_entropy_model(Ls_full, C_hat, B_hat, N_w)
            for li, L_val in enumerate(Ls_full):
                s_m, s_e = arch_map[int(L_val)]
                fig3_rows.append(
                    dict(
                        ensemble=ens_name,
                        N=N_w,
                        L=int(L_val),
                        S2_bits=s_m,
                        S2_se=s_e,
                        S2_fit=float(S2_fit[li]),
                        C_fit=C_hat,
                        A_fit=A_hat,
                        B_fit=B_hat,
                        n_samples=n_wgs,
                    )
                )
            peak = float(np.max(S2_mean))
            print(f"  {ens_name:16s} N={N_w:3d}: peak={peak:.3f} bits, fit C={C_hat:.4f} bits/spin")
    print(f"  Done Random WGS in {time.perf_counter() - t0:.1f}s.")

    # ------------------------------------------------------------------
    # 5. Fig. 5: Finite longitudinal disorder h/J in {0.0, 0.2, 0.5, 1.0} at N = 50
    # ------------------------------------------------------------------
    print(
        "\n[5/6] Fig. 5 finite longitudinal disorder h/J in {0, 0.2, 0.5, 1.0} at N = 50..."
    )
    t0 = time.perf_counter()
    N_h = 50
    g_grid_h = np.array(
        [0.0, 0.3, 0.6, 1.0, 1.25, 1.45, 1.6, 1.8, 2.0, 2.4, 3.0],
        dtype=np.float64,
    )
    half_Ls_50 = np.unique(np.r_[1, 2, 3, np.linspace(1, N_h // 2, 9, dtype=int)])

    # Add cached h = 0.0 from N = 50 sweep above
    for g_val in sorted(n50_h0_cache.keys()):
        chi_n, chi_n_se, C_hat, se_C, ns_c = n50_h0_cache[g_val]
        fig5_rows.append(
            dict(
                panel="fig5_finite_h",
                N=N_h,
                h=0.0,
                g=g_val,
                method="GCS",
                chi_sg_per_N=chi_n,
                chi_sg_per_N_se=chi_n_se,
                C_bits=C_hat,
                C_se=se_C,
                M_x=np.nan,
                M_x_se=np.nan,
                n_samples=ns_c,
            )
        )

    n_h_samp = n_samp_for(N_h, 8)
    for h_val in (0.2, 0.5, 1.0):
        key, k_s, k_sw = jax.random.split(key, 3)
        J_b, h_b = jax.vmap(lambda k: qsk.sample_qsk_couplings(k, N_h, J=1.0, h=h_val))(
            jax.random.split(k_s, n_h_samp)
        )
        sw_h = run_gcs_and_cs_sweep(
            J_b,
            h_b,
            g_grid_h,
            k_sw,
            cs_restarts=6,
            gcs_max_steps=130,
            gcs_tol=5e-5,
            dual_init_below=0.0,
            compute_entropy_Ls=half_Ls_50,
            mc_samples=args.mc_samples,
        )
        for g_val in g_grid_h:
            c_m, c_se = _mean_se(sw_h[float(g_val)]["chi_gcs"])
            prof = sw_h[float(g_val)]["S2_profiles"]
            S2_mean = np.mean(prof, axis=0)
            S2_se = (
                np.std(prof, axis=0, ddof=1) / math.sqrt(n_h_samp)
                if n_h_samp > 1
                else np.zeros_like(S2_mean)
            )
            C_hat, se_C, _, _, _ = emc.fit_entropy_profile(half_Ls_50, S2_mean, N_h, S2_se)
            fig5_rows.append(
                dict(
                    panel="fig5_finite_h",
                    N=N_h,
                    h=h_val,
                    g=float(g_val),
                    method="GCS",
                    chi_sg_per_N=c_m / N_h,
                    chi_sg_per_N_se=c_se / N_h,
                    C_bits=C_hat,
                    C_se=se_C,
                    M_x=np.nan,
                    M_x_se=np.nan,
                    n_samples=n_h_samp,
                )
            )
    print(f"  Done finite-h sweeps in {time.perf_counter() - t0:.1f}s.")

    thermal_rows = run_thermal_benchmark(args.thermal_samples, args.seed)

    # Assemble & save all CSVs
    dfs = {
        "fig1_energy": pd.DataFrame(fig1_rows),
        "fig2_chi_sg": pd.DataFrame(fig2_rows),
        "fig3_entropy": pd.DataFrame(fig3_rows),
        "fig4_C_vs_g": pd.DataFrame(fig4_rows),
        "fig5_finite_h": pd.DataFrame(fig5_rows),
        "thermal_qsk": pd.DataFrame(thermal_rows).sort_values(["g", "method", "T"]),
    }
    for name, df in dfs.items():
        path = out / f"{name}.csv"
        df.to_csv(path, index=False, lineterminator="\n")
        print(f"  Wrote {path} ({len(df)} rows)")

    print(f"\nTotal simulation runtime: {time.perf_counter() - t_global:.1f}s")
    return dfs


# ---------------------------------------------------------------------------
# Publication-Grade Plotting (gaussianx Style)
# ---------------------------------------------------------------------------


@plotting.style()
def plot_all_figures(dfs: dict[str, pd.DataFrame], outdir: Path) -> None:
    """Render all 4 publication-grade PDF figures from the CSV dataframes."""
    from matplotlib import colormaps
    from matplotlib.figure import Figure

    def size_shades(cmap: str, sizes) -> dict[int, tuple]:
        """Light-to-dark shade per system size, as in the published figures."""
        return {int(N): colormaps[cmap](x) for N, x in zip(sizes, np.linspace(0.45, 0.95, len(sizes)))}

    # ------------------------------------------------------------------
    # Figure 1: Normalized Energy Error (main) + Extensive Gain Scaling (inset)
    # ------------------------------------------------------------------
    df1 = dfs["fig1_energy"]
    df1_main = df1[df1["panel"] == "main"]
    df1_in = df1[df1["panel"] == "inset_scaling"]

    fig1 = Figure(figsize=(7.4, 4.7))
    ax = fig1.subplots(1, 1)

    main_sizes = sorted(df1_main["N"].unique())
    for meth, cmap, marker in (("CS", "Oranges", "s"), ("GCS", "Blues", "o")):
        for N_val, col in size_shades(cmap, main_sizes).items():
            sub = df1_main[(df1_main["method"] == meth) & (df1_main["N"] == N_val)].sort_values("g")
            ax.errorbar(
                sub["g"],
                sub["eps"],
                yerr=sub["eps_se"],
                capsize=1.8,
                elinewidth=0.65,
                color=col,
                marker=marker,
                mfc="white",
                ms=3.8,
                label=f"{meth} ($N={N_val}$)",
            )

    ax.axhline(0.0, color=plotting.GRAY, lw=0.6, ls=":")
    ax.axvline(1.5, color=plotting.BLUE, lw=0.65, ls=":", alpha=0.6)
    ax.axvline(2.0, color=plotting.RUST, lw=0.65, ls=":", alpha=0.6)
    ax.text(1.52, 0.0014, r"$g_c^{\mathrm{GCS}}\!\approx\!1.5$", fontsize=7.5, color=plotting.BLUE)
    ax.text(2.02, 0.0014, r"$g_c^{\mathrm{CS}}\!=\!2$", fontsize=7.5, color=plotting.RUST)
    ymax1 = max(0.047, float(df1_main["eps"].max()) * 1.65)
    ax.set(
        xlabel=r"Transverse field $g / J$",
        ylabel=r"Normalized energy error $\epsilon$",
        xlim=(-0.06, 3.08),
        ylim=(-0.0015, ymax1),
        title=r"QSK ground-state energy accuracy ($h = 0$)",
    )
    ax.legend(loc="upper left", ncol=2, columnspacing=1.0, fontsize=7.0)

    # Inset: (E_CS - E_GCS)/N vs N + 2nd-order PT asymptote (clear of main CS curve!)
    ins = ax.inset_axes([0.52, 0.54, 0.46, 0.44])
    ins.set_facecolor("white")
    ins.patch.set_alpha(0.96)
    g_colors = {0.1: plotting.GRAY, 1.0: TEAL, 1.5: plotting.RUST, 2.0: GOLD, 3.0: plotting.BLUE}
    g_markers = {0.1: "v", 1.0: "o", 1.5: "D", 2.0: "s", 3.0: "^"}
    for g_val in [1.5, 2.0, 1.0, 3.0, 0.1]:
        sub = df1_in[np.isclose(df1_in["g"], g_val)].sort_values("N")
        if sub.empty:
            continue
        ins.errorbar(
            sub["N"],
            sub["dE_cs_gcs_per_spin"],
            yerr=sub["dE_cs_gcs_se"],
            color=g_colors[g_val],
            marker=g_markers[g_val],
            ms=3.0,
            lw=1.0,
            capsize=1.4,
            elinewidth=0.6,
            label=f"$g={g_val:g}$",
        )
    # 2nd-order PT asymptote at g = 3.0: ((N-1)/N) * J^2/(8g)
    N_dense = np.linspace(8, 105, 120)
    ins.plot(
        N_dense,
        ((N_dense - 1.0) / N_dense) / (8.0 * 3.0),
        ls="--",
        lw=0.85,
        color=plotting.INK,
        label=r"PT2 ($g\!=\!3$)",
    )
    ins.set_xscale("log")
    ins.set(
        xlabel="$N$",
        ylabel=r"$(E_{\mathrm{CS}}-E_{\mathrm{GCS}})/N$",
        xlim=(7.2, 115),
        ylim=(-0.005, max(0.105, float(df1_in["dE_cs_gcs_per_spin"].max()) * 1.42)),
        xticks=[8, 16, 32, 64, 100],
    )
    ins.get_xaxis().set_major_formatter("{x:g}")
    ins.tick_params(labelsize=7, length=2.2, pad=2)
    ins.xaxis.labelpad = 1.5
    ins.yaxis.labelpad = 2.0
    ins.legend(fontsize=6.4, ncol=3, loc="upper left", handlelength=1.1, columnspacing=0.6)

    plotting.savepdf(fig1, outdir / "fig1_energy.pdf")

    # ------------------------------------------------------------------
    # Figure 2: Spin-Glass Susceptibility chi_sg (left: ED vs GCS; right: zoom GCS vs CS)
    # ------------------------------------------------------------------
    df2 = dfs["fig2_chi_sg"]
    df2_l = df2[df2["panel"] == "left_ed_compare"]
    df2_r = df2[df2["panel"] == "right_zoom"]

    fig2 = Figure(figsize=(9.4, 4.7))
    gs2 = fig2.add_gridspec(2, 2, width_ratios=[1.12, 1.0], wspace=0.25, hspace=0.14)
    ax_l = fig2.add_subplot(gs2[:, 0])
    ax_rt = fig2.add_subplot(gs2[0, 1])
    ax_rb = fig2.add_subplot(gs2[1, 1], sharex=ax_rt)

    # Left panel: chi_sg ED vs GCS (and CS) at every exactly diagonalized N
    ed_sizes = sorted(df2_l["N"].unique())
    h_l, lbl_l = [], []
    for N_val, col in size_shades("Blues", ed_sizes).items():
        s_ed = df2_l[(df2_l["N"] == N_val) & (df2_l["method"] == "ED")].sort_values("g")
        s_g = df2_l[(df2_l["N"] == N_val) & (df2_l["method"] == "GCS")].sort_values("g")
        s_c = df2_l[(df2_l["N"] == N_val) & (df2_l["method"] == "CS")].sort_values("g")
        (l_ed,) = ax_l.plot(s_ed["g"], s_ed["chi_sg"], "-", color=col, lw=1.4)
        l_g = ax_l.errorbar(
            s_g["g"],
            s_g["chi_sg"],
            yerr=s_g["chi_sg_se"],
            fmt="o",
            color=col,
            mfc="white",
            ms=3.8,
            capsize=1.5,
            elinewidth=0.6,
        )
        (l_c,) = ax_l.plot(s_c["g"], s_c["chi_sg"], ":", color=col, lw=0.95, alpha=0.8)
        h_l.extend([l_ed, l_g, l_c])
        lbl_l.extend([f"ED ($N={N_val}$)", f"GCS ($N={N_val}$)", f"CS ($N={N_val}$)"])
    ax_l.axhline(1.0, color=plotting.GRAY, lw=0.6, ls="--")
    ax_l.set(
        xlabel=r"Transverse field $g / J$",
        ylabel=r"Spin-glass susceptibility $\chi_{\mathrm{sg}}$",
        xlim=(-0.06, 3.06),
        ylim=(0.5, 1.05 * float(df2_l["chi_sg"].max())),
        title=r"(a) Exact vs variational $\chi_{\mathrm{sg}}$",
    )
    ax_l.legend(h_l, lbl_l, loc="upper right", ncol=len(ed_sizes) // 2 or 1, fontsize=6.5, columnspacing=0.9)

    # Right panels: chi_sg / N zoom g in [1.0, 2.3] for GCS (top) & CS (bottom)
    size_palette = [GOLD, TEAL, plotting.BLUE, PLUM, plotting.INK]
    size_markers = ["^", "s", "o", "D", "v"]
    z_sizes = sorted(df2_r["N"].unique())
    for ax_p, meth, gc_ref, gc_label, gc_x, gc_ha, ptitle in [
        (ax_rt, "GCS", 1.5, r"$g_c^{\mathrm{GCS}}\!\approx\!1.5$", 1.53, "left", r"(b) GCS transition kink ($\chi_{\mathrm{sg}}/N$)"),
        (ax_rb, "CS", 2.0, r"$g_c^{\mathrm{CS}}\!=\!2.0$", 1.96, "right", r"(c) CS mean-field kink ($\chi_{\mathrm{sg}}/N$)"),
    ]:
        for idx_n, N_val in enumerate(z_sizes):
            sub = df2_r[(df2_r["method"] == meth) & (df2_r["N"] == N_val)].sort_values("g")
            if sub.empty:
                continue
            ax_p.errorbar(
                sub["g"],
                sub["chi_sg_per_N"],
                yerr=sub["chi_sg_per_N_se"],
                color=size_palette[idx_n % len(size_palette)],
                marker=size_markers[idx_n % len(size_markers)],
                ms=3.3,
                lw=1.1,
                capsize=1.5,
                elinewidth=0.6,
                label=f"$N={int(N_val)}$",
            )
        ax_p.axvline(gc_ref, color=plotting.RUST, ls="--", lw=0.9, alpha=0.85)
        ymax_p = max(0.16, float(df2_r[df2_r["method"] == meth]["chi_sg_per_N"].max()) * 1.14)
        ax_p.text(
            gc_x,
            ymax_p * 0.78,
            gc_label,
            fontsize=8,
            ha=gc_ha,
            color=plotting.RUST,
        )
        ax_p.set(
            ylabel=r"$\chi_{\mathrm{sg}} / N$",
            xlim=(0.97, 2.33),
            ylim=(0.0, ymax_p),
            title=ptitle,
        )
        ax_p.legend(loc="upper right", fontsize=7.5)

    ax_rt.tick_params(labelbottom=False)
    ax_rb.set(xlabel=r"Transverse field $g / J$")
    plotting.savepdf(fig2, outdir / "fig2_chi_sg.pdf")

    # ------------------------------------------------------------------
    # Figure 3 & 4: Subsystem Rényi-2 Entropy Profiles + Volume-Law Slope C(N)
    # ------------------------------------------------------------------
    df3 = dfs["fig3_entropy"]
    df4 = dfs["fig4_C_vs_g"]

    fig34 = Figure(figsize=(10.2, 5.8))
    gs34 = fig34.add_gridspec(2, 2, width_ratios=[1.08, 1.0], wspace=0.26, hspace=0.32)
    ax3_top = fig34.add_subplot(gs34[0, 0])
    ax3_bot = fig34.add_subplot(gs34[1, 0])
    ax4 = fig34.add_subplot(gs34[:, 1])

    # Fig. 3 top: QSK GCS S_2(L; N) at g = 1.0, h = 0
    sub_qsk = df3[df3["ensemble"] == "QSK_GCS_g1"]
    qsk_Ns = sorted(sub_qsk["N"].unique())
    qsk_cols = [GOLD, TEAL, plotting.BLUE, PLUM]
    for i_n, N_val in enumerate(qsk_Ns):
        s = sub_qsk[sub_qsk["N"] == N_val].sort_values("L")
        col = qsk_cols[i_n % len(qsk_cols)]
        C_fit = float(s["C_fit"].iloc[0])
        B_fit = float(s["B_fit"].iloc[0])
        L_dense = np.linspace(0, N_val, 200)
        ax3_top.plot(
            L_dense,
            emc.eq6_entropy_model(L_dense, C_fit, B_fit, int(N_val)),
            "-",
            color=col,
            lw=1.15,
            label=f"$N={int(N_val)}$ ($C={C_fit:.3f}$)",
        )
        ax3_top.errorbar(
            s["L"],
            s["S2_bits"],
            yerr=s["S2_se"],
            fmt="o",
            color=col,
            mfc="white",
            ms=3.0,
            capsize=1.2,
            elinewidth=0.55,
        )
    ax3_top.set(
        xlabel=r"Subsystem size $L$",
        ylabel=r"$S_2(L; N)$ [bits]",
        title=r"(a) QSK GCS entanglement at $g = J, h = 0$ + Eq. (6) fit",
        xlim=(-1, max(qsk_Ns) + 2),
        ylim=(-0.05, float(sub_qsk["S2_bits"].max()) * 1.18),
    )
    ax3_top.legend(loc="upper right", fontsize=7.5)

    # Fig. 3 bottom: Random WGS (BOTH GOE Var=1/(2N) solid & Text Var=1/N dashed!)
    sub_goe = df3[df3["ensemble"] == "WGS_GOE_1over2N"]
    sub_txt = df3[df3["ensemble"] == "WGS_text_1overN"]
    wgs_Ns = sorted(sub_goe["N"].unique())
    wgs_cols = [GOLD, TEAL, plotting.BLUE, plotting.RUST]
    for i_n, N_val in enumerate(wgs_Ns):
        col = wgs_cols[i_n % len(wgs_cols)]
        sg = sub_goe[sub_goe["N"] == N_val].sort_values("L")
        st = sub_txt[sub_txt["N"] == N_val].sort_values("L")
        L_d = np.linspace(0, N_val, 200)
        if not sg.empty:
            Cg, Bg = float(sg["C_fit"].iloc[0]), float(sg["B_fit"].iloc[0])
            ax3_bot.plot(L_d, emc.eq6_entropy_model(L_d, Cg, Bg, int(N_val)), "-", color=col, lw=1.2)
            ax3_bot.plot(
                sg["L"],
                sg["S2_bits"],
                "o",
                color=col,
                mfc="white",
                ms=2.8,
                label=f"$N={int(N_val)}$ (GOE: {sg['S2_bits'].max():.2f})",
            )
        if not st.empty:
            Ct, Bt = float(st["C_fit"].iloc[0]), float(st["B_fit"].iloc[0])
            ax3_bot.plot(L_d, emc.eq6_entropy_model(L_d, Ct, Bt, int(N_val)), "--", color=col, lw=0.95, alpha=0.8)

    ax3_bot.plot([], [], "-", color=plotting.INK, lw=1.2, label=r"Solid: $\mathrm{Var}=1/(2N)$ ($C=0.087$)")
    ax3_bot.plot([], [], "--", color=plotting.INK, lw=0.95, label=r"Dashed: $\mathrm{Var}=1/N$ ($C=0.169$)")
    ax3_bot.set(
        xlabel=r"Subsystem size $L$",
        ylabel=r"$S_2(L; N)$ [bits]",
        title=r"(b) Random WGS $V(M)|+\cdots+\rangle$: GOE $1/(2N)$ vs text $1/N$",
        xlim=(-2, max(wgs_Ns) + 4),
        ylim=(-0.2, float(sub_txt["S2_bits"].max()) * 1.38),
    )
    ax3_bot.legend(loc="upper left", fontsize=6.7, ncol=2, columnspacing=0.8)

    # Fig. 4: Volume-law slope C(N) = A B / N vs g/J
    c_Ns = sorted(df4["N"].unique())
    for i_n, N_val in enumerate(c_Ns):
        s = df4[df4["N"] == N_val].sort_values("g")
        col = qsk_cols[i_n % len(qsk_cols)]
        ax4.errorbar(
            s["g"],
            s["C_bits"],
            yerr=s["C_se"],
            color=col,
            marker=size_markers[i_n % len(size_markers)],
            ms=3.6,
            lw=1.2,
            capsize=1.6,
            elinewidth=0.6,
            label=f"QSK GCS ($N={int(N_val)}$)",
        )
    # Large-g analytic PT2 slope: -log2((1 + exp(-1 / (4 g^2))) / 2)
    g_pt = np.linspace(1.65, 3.0, 120)
    C_pt = -np.log2(0.5 * (1.0 + np.exp(-0.25 / (g_pt ** 2))))
    ax4.plot(g_pt, C_pt, "--", color=plotting.INK, lw=1.0, label=r"Large-$g$ PT: $-\log_2\!\frac{1+e^{-1/4g^2}}{2}$")
    ax4.axvline(1.5, color=plotting.RUST, ls=":", lw=0.95)
    c_ymax = float(df4["C_bits"].max()) * 1.28
    ax4.text(1.46, c_ymax * 0.90, r"$g_c^{\mathrm{GCS}}\!\approx\!1.5\,J$", fontsize=8.5, ha="right", color=plotting.RUST)
    ax4.set(
        xlabel=r"Transverse field $g / J$",
        ylabel=r"Volume-law slope $C(N) = A(N) B(N) / N$ [bits/spin]",
        title=r"(c) Entanglement slope peak sharpening at $g_c^{\mathrm{GCS}}$",
        xlim=(-0.06, 3.06),
        ylim=(-0.004, c_ymax),
    )
    ax4.legend(loc="upper right", fontsize=7.6)

    plotting.savepdf(fig34, outdir / "fig3_4_entropy.pdf")

    # ------------------------------------------------------------------
    # Combined plot: Fig. 5 crossover (a), Fig. 6 magnetization (b), thermal checks (c-d)
    # ------------------------------------------------------------------
    df5 = dfs["fig5_finite_h"]
    df_th = dfs["thermal_qsk"]

    fig5 = Figure(figsize=(10.4, 6.9))
    axes5 = fig5.subplots(2, 2)
    ax5a, ax5b = axes5[0, 0], axes5[0, 1]
    ax5c, ax5d = axes5[1, 0], axes5[1, 1]

    # (a) Fig. 5 dual y-axis chi_sg/N (left, solid) & C(N) (right, dashed) for h in {0, 0.2, 0.5, 1.0}
    sub_h = df5[df5["panel"] == "fig5_finite_h"]
    ax5a_r = ax5a.twinx()
    ax5a_r.spines["right"].set_visible(True)
    ax5a_r.spines["right"].set_color(plotting.GRAY)
    ax5a_r.spines["top"].set_visible(False)
    h_vals = sorted(sub_h["h"].unique())
    h_cols = [plotting.BLUE, TEAL, GOLD, plotting.RUST]
    lines_a = []
    labels_a = []
    for ih, hv in enumerate(h_vals):
        sh = sub_h[np.isclose(sub_h["h"], hv)].sort_values("g")
        col = h_cols[ih % len(h_cols)]
        (l1,) = ax5a.plot(sh["g"], sh["chi_sg_per_N"], "-", color=col, lw=1.25, marker="o", ms=2.6)
        ax5a_r.plot(sh["g"], sh["C_bits"], "--", color=col, lw=1.1, marker="^", mfc="white", ms=2.6)
        lines_a.append(l1)
        labels_a.append(f"$h/J={hv:g}$")
    # Style indicators
    (ls_sol,) = ax5a.plot([], [], "-", color=plotting.INK, lw=1.2, label=r"$\chi_{\mathrm{sg}}/N$ (left)")
    (ls_das,) = ax5a.plot([], [], "--", color=plotting.INK, lw=1.1, label=r"$C(N)$ (right)")
    ax5a.set(
        xlabel=r"Transverse field $g / J$",
        ylabel=r"$\chi_{\mathrm{sg}} / N$ (solid)",
        xlim=(-0.06, 3.06),
        ylim=(-0.03, 1.06),
        title=r"(a) Longitudinal disorder crossover ($N=50$, Fig. 5)",
    )
    ax5a_r.set(
        ylabel=r"Slope $C(N)$ [bits/spin] (dashed)",
        ylim=(-0.008, max(0.24, float(sub_h["C_bits"].max()) * 1.25)),
    )
    ax5a.legend(
        lines_a + [ls_sol, ls_das],
        labels_a + [r"$\chi_{\mathrm{sg}}/N$ (solid)", r"$C$ (dashed)"],
        loc="upper right",
        fontsize=7.2,
        ncol=2,
        columnspacing=0.8,
    )

    # (b) Fig. 6: Total transverse magnetization. Keep the saved CSV key for replay.
    sub_mx = df5[df5["panel"] == "figS1_Mx"]
    mx_sizes = sorted(sub_mx["N"].unique())
    h_b, lbl_b = [], []
    for N_val, col in size_shades("Blues", mx_sizes).items():
        s_ed = sub_mx[(sub_mx["N"] == N_val) & (sub_mx["method"] == "ED")].sort_values("g")
        s_g = sub_mx[(sub_mx["N"] == N_val) & (sub_mx["method"] == "GCS")].sort_values("g")
        s_c = sub_mx[(sub_mx["N"] == N_val) & (sub_mx["method"] == "CS")].sort_values("g")
        (l_ed,) = ax5b.plot(s_ed["g"], s_ed["M_x"], "-", color=col, lw=1.35)
        l_g = ax5b.errorbar(
            s_g["g"],
            s_g["M_x"],
            yerr=s_g["M_x_se"],
            fmt="o",
            color=col,
            mfc="white",
            ms=3.4,
            capsize=1.4,
            elinewidth=0.6,
        )
        (l_c,) = ax5b.plot(s_c["g"], s_c["M_x"], ":", color=col, lw=0.95, alpha=0.85)
        h_b.extend([l_ed, l_g, l_c])
        lbl_b.extend([f"ED ($N={N_val}$)", f"GCS ($N={N_val}$)", f"CS ($N={N_val}$)"])
    ax5b.set(
        xlabel=r"Transverse field $g / J$",
        ylabel=r"Total transverse magnetization $M_x$",
        xlim=(-0.06, 3.06),
        ylim=(-0.3, 1.05 * max(mx_sizes)),
        title=r"(b) Transverse magnetization $M_x = \sum_n \langle\sigma_n^x\rangle$ (Fig. 6)",
    )
    ax5b.legend(h_b, lbl_b, loc="lower right", ncol=2, fontsize=7.3, columnspacing=0.9)

    # (c) Thermal Chart B free energy F/N (left) & entropy S/N (right) vs T/J at N = 8
    ax5c_r = ax5c.twinx()
    ax5c_r.spines["right"].set_visible(True)
    ax5c_r.spines["right"].set_color(plotting.GRAY)
    ax5c_r.spines["top"].set_visible(False)

    g_th_cols = {0.5: plotting.RUST, 1.2: plotting.BLUE}
    h_c, lbl_c = [], []
    for g_th, col in g_th_cols.items():
        s_ed = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalED")].sort_values("T")
        s_tb = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalChartB")].sort_values("T")
        s_cs = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalCS")].sort_values("T")
        # Free energy F/N (solid / circles)
        (l_ed,) = ax5c.plot(s_ed["T"], s_ed["F_per_spin"], "-", color=col, lw=1.35)
        (l_tb,) = ax5c.plot(s_tb["T"], s_tb["F_per_spin"], "o", color=col, mfc="white", ms=3.8)
        (l_cs,) = ax5c.plot(s_cs["T"], s_cs["F_per_spin"], ":", color=col, lw=1.0)
        h_c.extend([l_ed, l_tb, l_cs])
        lbl_c.extend([f"ED ($g={g_th:g}$)", f"Chart B ($g={g_th:g}$)", f"CS ($g={g_th:g}$)"])
        # Entropy S/N on right axis (dashed / triangles)
        ax5c_r.plot(s_ed["T"], s_ed["S_per_spin"], "--", color=col, lw=1.0, alpha=0.8)
        ax5c_r.plot(s_tb["T"], s_tb["S_per_spin"], "^", color=col, ms=3.1, alpha=0.85)
    ax5c_r.axhline(math.log(2.0), color=plotting.GRAY, ls=":", lw=0.65)
    ax5c_r.text(3.04, math.log(2.0) + 0.015, r"$\ln 2$", fontsize=7.5, ha="right", color=plotting.GRAY)
    ax5c.set(
        xlabel=r"Temperature $T / J$",
        ylabel=r"Free energy per spin $F / N$ (solid / $\circ$)",
        xlim=(0.05, 3.12),
        ylim=(-2.58, -0.62),
        title=r"(c) Thermal Chart B free energy & entropy ($N=8$)",
    )
    ax5c_r.set(
        ylabel=r"Entropy $S / N$ [nats] (dashed / $\triangle$)",
        ylim=(-0.03, 0.80),
    )
    ax5c_r.legend(
        h_c,
        lbl_c,
        loc="lower center",
        bbox_to_anchor=(0.48, 0.01),
        fontsize=6.7,
        ncol=2,
        columnspacing=0.8,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )

    # (d) Thermal Chart B spin-glass susceptibility chi_sg(T, g) vs T/J at N = 8
    h_d, lbl_d = [], []
    for g_th, col in g_th_cols.items():
        s_ed = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalED")].sort_values("T")
        s_tb = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalChartB")].sort_values("T")
        s_cs = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalCS")].sort_values("T")
        (l_ed,) = ax5d.plot(s_ed["T"], s_ed["chi_sg"], "-", color=col, lw=1.35)
        l_tb = ax5d.errorbar(
            s_tb["T"],
            s_tb["chi_sg"],
            yerr=s_tb["chi_sg_se"],
            fmt="o",
            color=col,
            mfc="white",
            ms=3.8,
            capsize=1.5,
            elinewidth=0.6,
        )
        (l_cs,) = ax5d.plot(s_cs["T"], s_cs["chi_sg"], ":", color=col, lw=1.0)
        h_d.extend([l_ed, l_tb, l_cs])
        lbl_d.extend([f"Thermal ED ($g={g_th:g}$)", f"Thermal Chart B ($g={g_th:g}$)", f"Thermal CS ($g={g_th:g}$)"])
    ax5d.axhline(1.0, color=plotting.GRAY, lw=0.65, ls="--")
    ax5d.set(
        xlabel=r"Temperature $T / J$",
        ylabel=r"Thermal susceptibility $\chi_{\mathrm{sg}}(T, g)$",
        xlim=(0.05, 3.12),
        ylim=(0.8, max(4.5, float(df_th["chi_sg"].max()) * 1.12)),
        title=r"(d) Finite-temperature spin-glass melting ($N=8$)",
    )
    ax5d.legend(h_d, lbl_d, loc="upper right", fontsize=7.0, ncol=1)

    plotting.savepdf(fig5, outdir / "fig5_finite_h_and_thermal.pdf")

    # Standalone 1-to-1 figures matching arXiv:2204.02923 Figs. 3–6 + Thermal Extension
    fig3_s = Figure(figsize=(6.4, 5.4))
    gs3_s = fig3_s.add_gridspec(2, 1, hspace=0.28)
    ax3s_t = fig3_s.add_subplot(gs3_s[0, 0])
    ax3s_b = fig3_s.add_subplot(gs3_s[1, 0])
    for i_n, N_val in enumerate(qsk_Ns):
        s = sub_qsk[sub_qsk["N"] == N_val].sort_values("L")
        col = qsk_cols[i_n % len(qsk_cols)]
        C_fit, B_fit = float(s["C_fit"].iloc[0]), float(s["B_fit"].iloc[0])
        L_dense = np.linspace(0, N_val, 200)
        ax3s_t.plot(L_dense, emc.eq6_entropy_model(L_dense, C_fit, B_fit, int(N_val)), "--", color=plotting.RUST, lw=1.05, alpha=0.9)
        ax3s_t.errorbar(s["L"], s["S2_bits"], yerr=s["S2_se"], fmt="s", color=col, mfc="white", ms=3.2, capsize=1.2, elinewidth=0.55, label=f"$N={int(N_val)}$ ($C={C_fit:.3f}$)")
    ax3s_t.set(ylabel=r"$\overline{S}_2(L; N)$ [bits]", title=r"(a) QSK GCS ($g = J, h = 0$) + Eq. (6) fit", xlim=(-1, max(qsk_Ns) + 2), ylim=(-0.05, float(sub_qsk["S2_bits"].max()) * 1.16))
    ax3s_t.legend(loc="upper right", fontsize=7.6)

    for i_n, N_val in enumerate(wgs_Ns):
        col = wgs_cols[i_n % len(wgs_cols)]
        sg = sub_goe[sub_goe["N"] == N_val].sort_values("L")
        st = sub_txt[sub_txt["N"] == N_val].sort_values("L")
        L_d = np.linspace(0, N_val, 200)
        if not sg.empty:
            Cg, Bg = float(sg["C_fit"].iloc[0]), float(sg["B_fit"].iloc[0])
            ax3s_b.plot(L_d, emc.eq6_entropy_model(L_d, Cg, Bg, int(N_val)), "-", color=col, lw=1.2)
            ax3s_b.plot(sg["L"], sg["S2_bits"], "o", color=col, mfc="white", ms=3.0, label=f"$N={int(N_val)}$ (GOE: {sg['S2_bits'].max():.2f})")
        if not st.empty:
            Ct, Bt = float(st["C_fit"].iloc[0]), float(st["B_fit"].iloc[0])
            ax3s_b.plot(L_d, emc.eq6_entropy_model(L_d, Ct, Bt, int(N_val)), "--", color=col, lw=0.95, alpha=0.8)
    ax3s_b.plot([], [], "-", color=plotting.INK, lw=1.2, label=r"Solid: $\mathrm{Var}=1/(2N)$ ($C=0.087$)")
    ax3s_b.plot([], [], "--", color=plotting.INK, lw=0.95, label=r"Dashed: $\mathrm{Var}=1/N$ ($C=0.169$)")
    ax3s_b.set(xlabel=r"Subsystem size $L$", ylabel=r"$\overline{S}_2(L; N)$ [bits]", title=r"(b) Random WGS $V(M)|+\cdots+\rangle$: GOE $1/(2N)$ vs text $1/N$", xlim=(-2, max(wgs_Ns) + 4), ylim=(-0.2, float(sub_txt["S2_bits"].max()) * 1.48))
    ax3s_b.legend(loc="upper left", fontsize=7.0, ncol=2, columnspacing=0.8)
    plotting.savepdf(fig3_s, outdir / "fig3_entropy.pdf")

    fig4_s = Figure(figsize=(7.0, 3.6))
    ax4s = fig4_s.add_subplot(111)
    for i_n, N_val in enumerate(c_Ns):
        s = df4[df4["N"] == N_val].sort_values("g")
        col = qsk_cols[i_n % len(qsk_cols)]
        ax4s.errorbar(s["g"], s["C_bits"], yerr=s["C_se"], color=col, marker=size_markers[i_n % len(size_markers)], ms=3.8, lw=1.25, capsize=1.6, elinewidth=0.6, label=f"$N={int(N_val)}$")
    ax4s.plot(g_pt, C_pt, "--", color=plotting.INK, lw=1.0, label=r"Large-$g$ PT")
    ax4s.axvline(1.5, color=plotting.RUST, ls=":", lw=0.95)
    ax4s.text(1.54, c_ymax * 0.88, r"$g_c^{\mathrm{GCS}}\!\approx\!1.5\,J$", fontsize=8.5, ha="left", color=plotting.RUST)
    ax4s.set(xlabel=r"Transverse field $g / J$", ylabel=r"Volume-law slope $C(N)$ [bits/spin]", xlim=(-0.06, 3.06), ylim=(-0.004, c_ymax))
    ax4s.legend(loc="upper left", fontsize=8.0)
    plotting.savepdf(fig4_s, outdir / "fig4_C_vs_g.pdf")

    fig5_s = Figure(figsize=(7.0, 3.8))
    ax5s = fig5_s.add_subplot(111)
    ax5s_r = ax5s.twinx()
    ax5s_r.spines["right"].set_visible(True)
    ax5s_r.spines["right"].set_color(plotting.GRAY)
    ax5s_r.spines["top"].set_visible(False)
    l5s, lbl5s = [], []
    for ih, hv in enumerate(h_vals):
        sh = sub_h[np.isclose(sub_h["h"], hv)].sort_values("g")
        col = h_cols[ih % len(h_cols)]
        (l1,) = ax5s.plot(sh["g"], sh["chi_sg_per_N"], "-", color=col, lw=1.3, marker="s", ms=3.0)
        ax5s_r.plot(sh["g"], sh["C_bits"], "--", color=col, lw=1.15, marker="o", mfc="white", ms=3.0)
        l5s.append(l1)
        lbl5s.append(f"$h/J={hv:g}$")
    (l_sol,) = ax5s.plot([], [], "-", color=plotting.INK, lw=1.2)
    (l_das,) = ax5s.plot([], [], "--", color=plotting.INK, lw=1.1)
    ax5s.set(xlabel=r"Transverse field $g / J$", ylabel=r"$\chi_{\mathrm{sg}} / N$ (solid, squares)", xlim=(-0.06, 3.06), ylim=(-0.03, 1.06), title=r"Longitudinal disorder crossover ($N = 50$, $1000$ realizations)")
    ax5s_r.set(ylabel=r"Slope $C(N)$ [bits/spin] (dashed, circles)", ylim=(-0.005, max(0.115, float(sub_h["C_bits"].max()) * 1.22)))
    ax5s.legend(l5s + [l_sol, l_das], lbl5s + [r"$\chi_{\mathrm{sg}}/N$ (left)", r"$C$ (right)"], loc="upper right", fontsize=7.6, ncol=2, columnspacing=0.9)
    plotting.savepdf(fig5_s, outdir / "fig5_finite_h.pdf")

    figS1_s = Figure(figsize=(7.0, 3.6))
    axS1 = figS1_s.add_subplot(111)
    hs1, lbls1 = [], []
    for N_val, col in size_shades("Blues", mx_sizes).items():
        s_ed = sub_mx[(sub_mx["N"] == N_val) & (sub_mx["method"] == "ED")].sort_values("g")
        s_g = sub_mx[(sub_mx["N"] == N_val) & (sub_mx["method"] == "GCS")].sort_values("g")
        s_c = sub_mx[(sub_mx["N"] == N_val) & (sub_mx["method"] == "CS")].sort_values("g")
        (l_ed,) = axS1.plot(s_ed["g"], s_ed["M_x"], "-", color=col, lw=1.4)
        l_g = axS1.errorbar(s_g["g"], s_g["M_x"], yerr=s_g["M_x_se"], fmt="s", color=col, mfc="white", ms=3.6, capsize=1.4, elinewidth=0.6)
        (l_c,) = axS1.plot(s_c["g"], s_c["M_x"], ":", color=col, lw=1.0, alpha=0.85)
        hs1.extend([l_ed, l_g, l_c])
        lbls1.extend([f"ED ($N={N_val}$)", f"GCS ($N={N_val}$)", f"CS ($N={N_val}$)"])
    axS1.set(xlabel=r"Transverse field $g / J$", ylabel=r"Total transverse magnetization $M_x$", xlim=(-0.06, 3.06), ylim=(-0.3, 1.05 * max(mx_sizes)))
    axS1.legend(hs1, lbls1, loc="lower right", ncol=2, fontsize=7.8, columnspacing=1.0)
    plotting.savepdf(figS1_s, outdir / "figS1_magnetization.pdf")

    fig_th = Figure(figsize=(10.2, 3.6))
    ax_th_l, ax_th_r = fig_th.subplots(1, 2)
    ax_th_l2 = ax_th_l.twinx()
    ax_th_l2.spines["right"].set_visible(True)
    ax_th_l2.spines["right"].set_color(plotting.GRAY)
    ax_th_l2.spines["top"].set_visible(False)
    htl, lbltl = [], []
    for g_th, col in g_th_cols.items():
        s_ed = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalED")].sort_values("T")
        s_tb = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalChartB")].sort_values("T")
        s_cs = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalCS")].sort_values("T")
        (l_ed,) = ax_th_l.plot(s_ed["T"], s_ed["F_per_spin"], "-", color=col, lw=1.35)
        (l_tb,) = ax_th_l.plot(s_tb["T"], s_tb["F_per_spin"], "o", color=col, mfc="white", ms=3.8)
        (l_cs,) = ax_th_l.plot(s_cs["T"], s_cs["F_per_spin"], ":", color=col, lw=1.0)
        htl.extend([l_ed, l_tb, l_cs])
        lbltl.extend([f"ED ($g={g_th:g}$)", f"Chart B ($g={g_th:g}$)", f"CS ($g={g_th:g}$)"])
        ax_th_l2.plot(s_ed["T"], s_ed["S_per_spin"], "--", color=col, lw=1.0, alpha=0.8)
        ax_th_l2.plot(s_tb["T"], s_tb["S_per_spin"], "^", color=col, ms=3.1, alpha=0.85)
    ax_th_l2.axhline(math.log(2.0), color=plotting.GRAY, ls=":", lw=0.65)
    ax_th_l2.text(3.04, math.log(2.0) + 0.015, r"$\ln 2$", fontsize=7.5, ha="right", color=plotting.GRAY)
    ax_th_l.set(xlabel=r"Temperature $T / J$", ylabel=r"Free energy per spin $F / N$ (solid / $\circ$)", xlim=(0.05, 3.12), ylim=(-2.58, -0.62), title=r"(a) Thermal Chart B free energy & entropy ($N=8$)")
    ax_th_l2.set(ylabel=r"Entropy $S / N$ [nats] (dashed / $\triangle$)", ylim=(-0.03, 0.80))
    ax_th_l2.legend(htl, lbltl, loc="lower center", bbox_to_anchor=(0.48, 0.01), fontsize=6.7, ncol=2, columnspacing=0.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    htr, lbltr = [], []
    for g_th, col in g_th_cols.items():
        s_ed = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalED")].sort_values("T")
        s_tb = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalChartB")].sort_values("T")
        s_cs = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalCS")].sort_values("T")
        (l_ed,) = ax_th_r.plot(s_ed["T"], s_ed["chi_sg"], "-", color=col, lw=1.35)
        l_tb = ax_th_r.errorbar(s_tb["T"], s_tb["chi_sg"], yerr=s_tb["chi_sg_se"], fmt="o", color=col, mfc="white", ms=3.8, capsize=1.5, elinewidth=0.6)
        (l_cs,) = ax_th_r.plot(s_cs["T"], s_cs["chi_sg"], ":", color=col, lw=1.0)
        htr.extend([l_ed, l_tb, l_cs])
        lbltr.extend([f"Thermal ED ($g={g_th:g}$)", f"Thermal Chart B ($g={g_th:g}$)", f"Thermal CS ($g={g_th:g}$)"])
    ax_th_r.axhline(1.0, color=plotting.GRAY, lw=0.65, ls="--")
    ax_th_r.set(xlabel=r"Temperature $T / J$", ylabel=r"Thermal susceptibility $\chi_{\mathrm{sg}}(T, g)$", xlim=(0.05, 3.12), ylim=(0.8, max(4.5, float(df_th["chi_sg"].max()) * 1.12)), title=r"(b) Finite-temperature spin-glass melting ($N=8$)")
    ax_th_r.legend(htr, lbltr, loc="upper right", fontsize=7.0, ncol=1)
    plotting.savepdf(fig_th, outdir / "fig_thermal_chart_b.pdf")

    print(f"Saved all standalone and combined PDFs in {outdir}")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reproduce Schindler et al. (2204.02923) QSK + Thermal Chart B benchmarks."
    )
    p.add_argument(
        "--samples",
        type=int,
        default=0,
        help="Override disorder realizations across large-N sweeps (0 = CPU-calibrated default).",
    )
    p.add_argument(
        "--exact-samples",
        type=int,
        default=64,
        help="Disorder realizations for the exact comparison (default: 64).",
    )
    p.add_argument(
        "--exact-sizes",
        type=int,
        nargs="+",
        default=[8, 12],
        help="System sizes N for the exact comparison in Figs. 1, 2 (left) and 6 (default: 8 12).",
    )
    p.add_argument(
        "--exact-shards",
        type=int,
        default=0,
        help="With --exact-shard, split the exact comparison into this many checkpoint files; "
        "alone, merge them into the CSVs and replot.",
    )
    p.add_argument(
        "--exact-gcs-max-steps",
        type=int,
        help="GCS step cap of the --exact-shard runs; the shard name records it (default: 160, unnamed).",
    )
    p.add_argument(
        "--exact-cap-check",
        type=int,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="Compare --exact-shards shards run with --exact-gcs-max-steps LOW and HIGH; write gcs_cap_check.csv.",
    )
    p.add_argument(
        "--exact-shard",
        type=int,
        help="Compute only this shard of the exact comparison for each --exact-sizes (job arrays).",
    )
    p.add_argument(
        "--thermal-samples",
        type=int,
        default=24,
        help="Disorder realizations for N=8 Thermal Chart B comparison (default: 24).",
    )
    p.add_argument(
        "--thermal-only",
        action="store_true",
        help="Recompute only thermal_qsk.csv (stage 6) and replot from the saved CSVs.",
    )
    p.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[20, 50, 100],
        help="System sizes N for Fig. 2 right chi_sg/N zoom (default: 20 50 100).",
    )
    p.add_argument(
        "--entropy-sizes",
        type=int,
        nargs="+",
        default=[30, 50, 100],
        help="System sizes N for Figs. 3 & 4 QSK entropy (default: 30 50 100).",
    )
    p.add_argument(
        "--wgs-sizes",
        type=int,
        nargs="+",
        default=[50, 100, 150, 200],
        help="System sizes N for Fig. 3 bottom Random WGS (default: 50 100 150 200).",
    )
    p.add_argument(
        "--mc-samples",
        type=int,
        default=8192,
        help="Spin-1 MC samples per subsystem per realization (default: 8192).",
    )
    p.add_argument(
        "--finite-h-size",
        type=int,
        default=150,
        help="System size of the Fig. 5 field scan with --finite-h-shard(s) (default: 150).",
    )
    p.add_argument(
        "--finite-h-shards",
        type=int,
        default=0,
        help="With --finite-h-shard, split each Fig. 5 field into this many checkpoint files; "
        "alone, merge them into fig5_finite_h.csv and replot.",
    )
    p.add_argument(
        "--finite-h-shard",
        type=int,
        help="Compute only this shard of every Fig. 5 field (job arrays); uses --samples realizations.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=2204,
        help="Master JAX PRNG seed (default: 2204).",
    )
    p.add_argument(
        "--outdir",
        type=Path,
        default=_THIS_DIR,
        help="Output directory for CSVs and PDFs (default: benchmarks/qsk).",
    )
    p.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip simulation and regenerate PDFs directly from existing CSVs in --outdir.",
    )
    return p.parse_args()


def main() -> None:
    import pandas as pd

    args = parse_args()
    out = Path(args.outdir)
    print(
        f"gaussianx QSK reproduction | JAX {jax.__version__} | "
        f"devices={jax.local_device_count()} ({jax.devices()[0].platform})"
    )
    with jax.enable_x64():
        if (args.exact_shard is not None and args.exact_shards <= 0) or (
            args.finite_h_shard is not None and args.finite_h_shards <= 0
        ):
            raise SystemExit("--exact-shard / --finite-h-shard need the matching --*-shards count > 0")
        if args.exact_shard is not None:
            EXACT_SHARD_DIR.mkdir(exist_ok=True)
            cap = args.exact_gcs_max_steps
            for N in args.exact_sizes:
                path = exact_shard_path(N, args.exact_shard, args.exact_shards, cap)
                if not path.exists():
                    t0 = time.perf_counter()
                    arrays = exact_comparison_shard(
                        N, args.exact_samples, args.exact_shard, args.exact_shards, args.seed,
                        gcs_max_steps=cap or EXACT_GCS_MAX_STEPS,
                    )
                    np.savez(path, **arrays)
                    print(f"  wrote {path}: {time.perf_counter() - t0:.1f}s", flush=True)
            return
        if args.exact_cap_check:
            for N in args.exact_sizes:
                exact_cap_check(N, args.exact_shards, tuple(args.exact_cap_check), out)
            return
        if args.finite_h_shard is not None:
            FINITE_H_SHARD_DIR.mkdir(exist_ok=True)
            N = args.finite_h_size
            for h_val in FINITE_H_FIELDS:
                path = FINITE_H_SHARD_DIR / f"N{N}_h{h_val:.1f}_shard{args.finite_h_shard:04d}of{args.finite_h_shards}.npz"
                if not path.exists():
                    t0 = time.perf_counter()
                    stats = finite_h_shard(
                        N, h_val, args.samples, args.finite_h_shard, args.finite_h_shards, args.seed, args.mc_samples
                    )
                    np.savez(path, **stats)
                    print(f"  {path.name}: {time.perf_counter() - t0:.1f}s", flush=True)
            return
        if args.exact_shards:
            merge_exact_shards(args.exact_sizes, args.exact_shards, out)
        if args.finite_h_shards:
            merge_finite_h_shards(args.finite_h_size, args.finite_h_shards, out)
        if args.thermal_only:
            path = out / "thermal_qsk.csv"
            rows = run_thermal_benchmark(args.thermal_samples, args.seed)
            pd.DataFrame(rows).sort_values(["g", "method", "T"]).to_csv(path, index=False, lineterminator="\n")
            print(f"  wrote {path}", flush=True)
        if args.plot_only or args.exact_shards or args.finite_h_shards or args.thermal_only:
            dfs = {
                name: pd.read_csv(out / f"{name}.csv")
                for name in (
                    "fig1_energy",
                    "fig2_chi_sg",
                    "fig3_entropy",
                    "fig4_C_vs_g",
                    "fig5_finite_h",
                    "thermal_qsk",
                )
            }
        else:
            dfs = run_all_benchmarks(args)
        plot_all_figures(dfs, out)


if __name__ == "__main__":
    main()
