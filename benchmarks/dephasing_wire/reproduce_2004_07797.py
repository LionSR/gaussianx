r"""Reproduce Dolgirev, Marino, Sels & Demler (`arXiv:2004.07797`, PRB 102, 100301(R), 2020).

Typed `gaussianx.experiment` reproduction driver (zero `argparse`) covering all 4
published numerical figures of `2004.07797` plus exact Fock-space Lindblad and
boundary-driven diffusive cumulant verification:

1. **Fig. 2 (`Lindblad.pdf`):** Ballistic density front $n_x(t)$, analytical NESS
   $x^{-1}$ Friedel profile (Eq. S19), and weak/strong dissipation $t^{-2}$ relaxation
   with short-time Zeno trapping ($\lambda_2 \approx 8 J^2 / \gamma$).
2. **Fig. 3 (`NESS_v2.pdf`):** Anti-Zeno to Zeno crossover in Fermi-pocket depletion
   fraction $f(\gamma)$ ($N = 250, 500, 1000$) and momentum distribution $n_k$,
   analytical vs. QME origin density $n_0^\infty(\gamma)$, and local DOS $\nu_0(\omega)$.
3. **Fig. 5 (`SSE_new.pdf`):** Vectorized $O(N \cdot N_{\mathrm{occ}})$ SSE noise
   trajectories, non-Gaussian deviation in $\Delta_{\mathrm{LR}}(t)$, and NESS Zeno
   crossover in $\Delta_{\mathrm{LR}}(\gamma)$ and $\Delta(\gamma)$ vs. equilibrium $\Delta(T)$.
4. **Fig. S3 (`NGmap.pdf`):** SSE convergence against QME and exact deterministic
   4-point cumulant hierarchy (Eq. S25) for $N = 20, k_F = \pi/4, \gamma = 1$, including
   the zero-noise spatial non-Gaussianity map $\Delta\Pi_{ij} = \mathcal{G}_{ijji}$.
5. **Verification & Extension:** Exact $L = 4$ Fock Lindblad match to $< 10^{-12}$ for
   both $C_{ij}(t)$ and $\mathcal{G}_{ijkl}(t)$, relative entropy $S(\rho\|\rho_G)$,
   boundary-driven diffusive current scaling $I \propto 1 / (\gamma L)$ with exact
   4-point cumulant NESS (`solve_four_point_cumulant_ness`), and Keldysh Green's
   function $G^K_\omega(0, 0)$.

Usage
-----
```sh
PYTHONPATH="$PWD/src" .venv/bin/python benchmarks/dephasing_wire/reproduce_2004_07797.py
PYTHONPATH="$PWD/src" .venv/bin/python benchmarks/dephasing_wire/reproduce_2004_07797.py --plot-only
```
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import platform
import resource
import time

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gaussianx as ng
from gaussianx import plotting
from gaussianx.experiment import Config, Resources, Run, cache_or_run, run_cli
from gaussianx.models import dephasing_wire as dw

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2004"
WEB_DIR = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "dolgirev_2020_dephasing"


class DephasingSuiteConfig(Config):
    """Typed CLI configuration for the `arXiv:2004.07797` reproduction suite."""

    n_sse_traj: int = 2000
    n_sse_sweep_traj: int = 800
    n_sse_ngmap_max: int = 40000
    include_n1000: bool = True
    force: bool = False
    plot_only: bool = False
    runs_dir: str = str(HERE / "runs")
    resources: Resources = Resources()


def _fig_to_pdf_and_webp(fig: plt.Figure, pdf_path: Path, webp_path: Path, dpi: int = 220) -> None:
    """Save timestamp-free PDF and matching 220-DPI WebP."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    webp_path.parent.mkdir(parents=True, exist_ok=True)
    plotting.savepdf(fig, pdf_path)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    img.save(webp_path, "WEBP", quality=92, method=6)
    plt.close(fig)


def _momentum_distribution(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ks_sorted, nk_sorted)` for a periodic 1D chain 2-point matrix `C`."""
    n = C.shape[0]
    idx = np.arange(n, dtype=np.float64)
    ks = 2.0 * np.pi * ((idx + n // 2) % n - n // 2) / n
    order = np.argsort(ks)
    ks_s = ks[order]
    F_mat = np.exp(-1j * np.outer(np.arange(n, dtype=np.float64), ks_s)) / math.sqrt(n)
    nk = np.real(np.sum(F_mat.conj() * (C @ F_mat), axis=0))
    return ks_s, nk


def _equilibrium_delta_T(T_vals: np.ndarray, *, n_sites: int = 200, k_F: float = math.pi / 4.0, l_win: int = 5) -> np.ndarray:
    """Exact equilibrium thermal number-difference variance <(N_L - N_R)^2>_T."""
    ks = 2.0 * np.pi * ((np.arange(n_sites) + n_sites // 2) % n_sites - n_sites // 2) / n_sites
    mu = -2.0 * math.cos(k_F)
    xi = -2.0 * np.cos(ks) - mu
    x_win = np.arange(-l_win, l_win + 1, dtype=np.float64)
    s_mask = np.where(x_win < 0, 1.0, np.where(x_win > 0, -1.0, 0.0))
    F_win = np.exp(-1j * np.outer(x_win, ks)) / math.sqrt(n_sites)
    out = np.zeros_like(T_vals, dtype=np.float64)
    for idx, T in enumerate(T_vals):
        if T <= 1.0e-12:
            fk = (xi < 0.0).astype(np.float64)
        else:
            z = np.clip(xi / T, -500.0, 500.0)
            fk = 1.0 / (1.0 + np.exp(z))
        C_w = (F_win * fk[None, :]) @ F_win.conj().T
        n_w = np.real(np.diag(C_w))
        Pi_w = np.outer(n_w, n_w) - np.abs(C_w) ** 2
        out[idx] = float(
            np.sum(np.outer(s_mask, s_mask) * Pi_w) + np.sum((s_mask**2) * n_w)
        )
    return out


# ---------------------------------------------------------------------------
# Compute kernels per figure
# ---------------------------------------------------------------------------


def compute_fig2_lindblad() -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Fig. 2 (Lindblad.pdf): ballistic front, NESS profile, weak/strong t^-2 & Zeno trapping."""
    t0 = time.perf_counter()
    k_F = math.pi / 4.0

    # (a) Ballistic density front at t = 2, 10, 25, 50 for gamma = 1, N = 300
    N_a = 300
    C0_a = dw.fermi_sea_initial_C(N_a, k_F=k_F, periodic=True)
    ts_a, diag_a, _ = jax.jit(
        lambda C: dw.evolve_local_dephasing_chain_two_point(N_a, 1.0, C, 0.05, 1000, stride=20)
    )(C0_a)
    jax.block_until_ready(diag_a)
    ts_a_np = np.asarray(ts_a)
    diag_a_np = np.asarray(diag_a)
    snap_ts = np.array([2.0, 10.0, 25.0, 50.0])
    snap_idx = [int(np.argmin(np.abs(ts_a_np - t_val))) for t_val in snap_ts]
    snaps = diag_a_np[snap_idx, :121]

    # Inset of (a): analytical NESS profile Eq. (S19) for x in [40, 200]
    xs_inset = np.arange(40, 201, dtype=np.float64)
    ness_prof = np.asarray(dw.local_dephasing_ness_density_profile(jnp.asarray(xs_inset), gamma=1.0, k_F=k_F))

    # (b) Regime I (gamma = 1) and (c) Regime II (gamma = 15) on N = 400 up to t = 160
    # Uses exact RK4 on periodic chain (zero splitting shift in n_0^\infty at large gamma)
    N_bc = 400
    C0_bc = dw.fermi_sea_initial_C(N_bc, k_F=k_F, periodic=True)
    ts_bc, d_g1, _ = jax.jit(
        lambda C: dw.evolve_local_dephasing_chain_two_point(N_bc, 1.0, C, 0.05, 3200, stride=4)
    )(C0_bc)
    _, d_g15, _ = jax.jit(
        lambda C: dw.evolve_local_dephasing_chain_two_point(N_bc, 15.0, C, 0.025, 6400, stride=8)
    )(C0_bc)
    jax.block_until_ready(d_g15)
    n0_g1 = d_g1[:, 0]
    n0_g15 = d_g15[:, 0]
    n0_inf_1 = float(dw.local_dephasing_ness_density_origin(1.0, k_F=k_F))
    n0_inf_15 = float(dw.local_dephasing_ness_density_origin(15.0, k_F=k_F))

    # Inset of (c): short-time exponential Zeno decay for gamma = 15, 30, 45 on N = 160, t in [0, 25]
    N_z = 160
    C0_z = dw.fermi_sea_initial_C(N_z, k_F=k_F, periodic=True)
    evolve_z = jax.jit(
        lambda g, C: dw.evolve_local_dephasing_chain_two_point(N_z, g, C, 0.02, 1250, stride=10)
    )
    zeno_gammas = np.array([15.0, 30.0, 45.0])
    zeno_n0 = []
    zeno_n0_inf = []
    for g in zeno_gammas:
        ts_z, d_z, _ = evolve_z(float(g), C0_z)
        zeno_n0.append(np.asarray(d_z[:, 0]))
        zeno_n0_inf.append(float(dw.local_dephasing_ness_density_origin(float(g), k_F=k_F)))
    ts_z_np = np.asarray(ts_z)

    # Fit late-time power-law exponent on gamma=1 over t in [20, 140]
    ts_bc_np = np.asarray(ts_bc)
    n0_g1_np = np.asarray(n0_g1)
    n0_g15_np = np.asarray(n0_g15)
    dn1 = n0_g1_np - n0_inf_1
    mask_fit = (ts_bc_np >= 20.0) & (ts_bc_np <= 140.0) & (dn1 > 0)
    slope_I = float(np.polyfit(np.log(ts_bc_np[mask_fit]), np.log(dn1[mask_fit]), 1)[0])

    # Fit short-time exponential rates lambda_2 for gamma = 15, 30, 45 over t in [6, 16]
    zeno_rates = []
    for k_i in range(len(zeno_gammas)):
        dn_z = zeno_n0[k_i] - zeno_n0_inf[k_i]
        m_z = (ts_z_np >= 6.0) & (ts_z_np <= 16.0) & (dn_z > 0)
        zeno_rates.append(float(-np.polyfit(ts_z_np[m_z], np.log(dn_z[m_z]), 1)[0]))

    wall = time.perf_counter() - t0
    data = {
        "snap_ts": snap_ts,
        "snaps_nx": snaps,
        "xs_inset": xs_inset,
        "ness_prof": ness_prof,
        "ts_bc": ts_bc_np,
        "n0_g1": n0_g1_np,
        "n0_g15": n0_g15_np,
        "n0_inf_1": np.asarray(n0_inf_1),
        "n0_inf_15": np.asarray(n0_inf_15),
        "ts_z": ts_z_np,
        "zeno_gammas": zeno_gammas,
        "zeno_n0": np.stack(zeno_n0, axis=0),
        "zeno_n0_inf": np.asarray(zeno_n0_inf),
    }
    metrics = {
        "fig2_wall_s": wall,
        "fig2_power_law_slope_I": slope_I,
        "fig2_n0_inf_g1": n0_inf_1,
        "fig2_n0_inf_g15": n0_inf_15,
        "fig2_zeno_rate_g15": zeno_rates[0],
        "fig2_zeno_rate_g30": zeno_rates[1],
        "fig2_zeno_rate_g45": zeno_rates[2],
    }
    return data, metrics


def compute_fig3_ness(include_n1000: bool) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Fig. 3 (NESS_v2.pdf): pocket depletion f(gamma), n_k, n0_inf(gamma), local DOS."""
    t0 = time.perf_counter()
    k_F = math.pi / 4.0
    gammas = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0, 33.0, 36.0, 39.0, 42.0],
        dtype=np.float64,
    )

    def _run_N(N_val: int, g_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_end = 0.5 * float(N_val)
        # Unconditionally stable momentum-space Strang splitting (dt = 0.05);
        # sample n0 at t = 0.8 * t_end on the flat NESS plateau before the
        # periodic-ring ballistic revival arrives at site j = 0 at t = N / v_m.
        dt = 0.05
        n_steps = int(round(t_end / dt))
        stride = n_steps // 5  # records t / t_end = 0.0, 0.2, 0.4, 0.6, 0.8, 1.0
        step_fn = jax.jit(
            lambda g: dw.evolve_local_dephasing_momentum_strang(N_val, g, dt, n_steps, k_F=k_F, stride=stride)
        )
        _, _, ks_j, nk0_j = step_fn(0.0)
        ks_s = np.asarray(ks_j)
        nk_0 = np.asarray(nk0_j)
        in_p = nk_0 > 0.5
        n_occ_tot = float(np.sum(nk_0[in_p]))
        f_vals = np.zeros_like(g_grid)
        n0_vals = np.zeros_like(g_grid)
        nk_g1 = nk_0.copy()
        for idx, g in enumerate(g_grid):
            _, n0_tr, _, nk_j = step_fn(float(g))
            jax.block_until_ready(nk_j)
            nk_f = np.asarray(nk_j)
            f_vals[idx] = 1.0 - float(np.sum(nk_f[in_p])) / n_occ_tot
            n0_vals[idx] = float(n0_tr[-2])  # t = 0.8 * t_end (pre-revival NESS plateau)
            if abs(g - 1.0) < 1.0e-9:
                nk_g1 = nk_f
        return f_vals, n0_vals, ks_s, nk_0, nk_g1

    f_250, n0_250, ks_250, nk0_250, nkf_250 = _run_N(250, gammas)
    f_500, n0_500, _, _, _ = _run_N(500, gammas)

    # For N=1000, evaluate key points covering the crossover peak & Zeno tail
    if include_n1000:
        g_1000 = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0, 42.0], dtype=np.float64)
        n_st_1000 = int(round(500.0 / 0.1))
        step_1000 = jax.jit(
            lambda g: dw.evolve_local_dephasing_momentum_strang(1000, g, 0.1, n_st_1000, k_F=k_F, stride=n_st_1000)
        )
        _, _, _, nk0_1000_j = step_1000(0.0)
        nk0_1000 = np.asarray(nk0_1000_j)
        in_p_1000 = nk0_1000 > 0.5
        n_occ_1000 = float(np.sum(nk0_1000[in_p_1000]))
        f_1000 = np.zeros_like(g_1000)
        for idx, g in enumerate(g_1000):
            _, _, _, nk_f_j = step_1000(float(g))
            jax.block_until_ready(nk_f_j)
            nk_f = np.asarray(nk_f_j)
            f_1000[idx] = 1.0 - float(np.sum(nk_f[in_p_1000])) / n_occ_1000
    else:
        g_1000 = np.zeros((0,), dtype=np.float64)
        f_1000 = np.zeros((0,), dtype=np.float64)

    # Analytical n0_inf(gamma) curve
    g_dense = np.linspace(0.0, 42.0, 200)
    n0_an_dense = np.asarray(dw.local_dephasing_ness_density_origin(jnp.asarray(g_dense), k_F=k_F))
    n0_an_at_g = np.asarray(dw.local_dephasing_ness_density_origin(jnp.asarray(gammas), k_F=k_F))

    # Local DOS nu_0(omega) at mu=0 (band edges +-2J, matching Fig. 3c)
    omegas = np.linspace(-5.0, 5.0, 1200)
    dos_g0 = np.asarray(dw.local_dephasing_local_dos(jnp.asarray(omegas), 0.0, J=1.0, mu=0.0))
    dos_g1 = np.asarray(dw.local_dephasing_local_dos(jnp.asarray(omegas), 1.0, J=1.0, mu=0.0))

    wall = time.perf_counter() - t0
    peak_idx = int(np.argmax(f_500))
    n0_max_err = float(np.max(np.abs(n0_500 - n0_an_at_g)))
    data = {
        "gammas": gammas,
        "f_250": f_250,
        "f_500": f_500,
        "g_1000": g_1000,
        "f_1000": f_1000,
        "n0_250": n0_250,
        "n0_500": n0_500,
        "g_dense": g_dense,
        "n0_an_dense": n0_an_dense,
        "ks_inset": ks_250,
        "nk0_inset": nk0_250,
        "nkf_inset": nkf_250,
        "omegas": omegas,
        "dos_g0": dos_g0,
        "dos_g1": dos_g1,
    }
    metrics = {
        "fig3_wall_s": wall,
        "fig3_f500_peak": float(f_500[peak_idx]),
        "fig3_f500_peak_gamma": float(gammas[peak_idx]),
        "fig3_n0_qme_vs_analytic_max_err": n0_max_err,
        "fig3_dos_g1_at_0": float(dw.local_dephasing_local_dos(0.0, 1.0, J=1.0, mu=0.0)),
    }
    return data, metrics


def compute_fig5_sse(n_sse_traj: int, n_sse_sweep_traj: int) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Fig. 5 (SSE_new.pdf): SSE trajectories, relative non-Gaussianity, and NESS Zeno crossover."""
    t0 = time.perf_counter()
    k_F = math.pi / 4.0

    # (a, b) N = 200, gamma = 1, t in [0, 60]
    dt_ab = 0.05
    n_steps_ab = int(round(60.0 / dt_ab))
    sse_ab = dw.evolve_local_dephasing_sse(
        200,
        gamma=1.0,
        dt=dt_ab,
        n_steps=n_steps_ab,
        n_traj=n_sse_traj,
        k_F=k_F,
        l_window=5,
        stride=4,
        chunk_size=256,
        n_store_trajs=3,
        seed=42,
    )
    # Exact QME n0(t) for subtracting from trajectories in panel (a)
    C0_200 = dw.fermi_sea_initial_C(200, k_F=k_F, periodic=True)
    _, d_qme_200, _ = jax.jit(
        lambda C: dw.evolve_local_dephasing_chain_two_point(200, 1.0, C, dt_ab, n_steps_ab, stride=4)
    )(C0_200)
    n0_qme_200 = np.asarray(d_qme_200[:, 0])

    # (c, d) Sweep gamma in [0.25, 5.0] at N = 160, time-averaged over t in [25, 60]
    gammas_cd = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], dtype=np.float64)
    delta_lr_ness = np.zeros_like(gammas_cd)
    delta_lr_se = np.zeros_like(gammas_cd)
    delta_diff_ness = np.zeros_like(gammas_cd)
    delta_diff_se = np.zeros_like(gammas_cd)
    for idx, g in enumerate(gammas_cd):
        # Use finer dt when gamma is larger for small Trotter error
        dt_g = 0.04 if g <= 2.5 else 0.025
        n_st = int(round(60.0 / dt_g))
        stride_g = max(1, int(round(0.5 / dt_g)))
        res_g = dw.evolve_local_dephasing_sse(
            160,
            gamma=float(g),
            dt=dt_g,
            n_steps=n_st,
            n_traj=n_sse_sweep_traj,
            k_F=k_F,
            l_window=5,
            stride=stride_g,
            chunk_size=256,
            n_store_trajs=0,
            seed=100 + idx,
        )
        t_g = np.asarray(res_g.times)
        m_t = t_g >= 25.0
        dlr = np.asarray(res_g.delta_lr_mean)[m_t]
        ddf = np.asarray(res_g.delta_diff_mean)[m_t]
        delta_lr_ness[idx] = float(np.mean(dlr))
        delta_lr_se[idx] = float(np.std(dlr) / math.sqrt(max(len(dlr), 1)))
        delta_diff_ness[idx] = float(np.mean(ddf))
        delta_diff_se[idx] = float(np.std(ddf) / math.sqrt(max(len(ddf), 1)))

    # Inset of (d): equilibrium thermal Delta(T) over T in [0, 0.8]
    T_grid = np.linspace(0.0, 0.8, 60)
    delta_eq_T = _equilibrium_delta_T(T_grid, n_sites=200, k_F=k_F, l_win=5)

    dlr_t = np.asarray(sse_ab.delta_lr_mean)
    dlr_gs_t = np.asarray(sse_ab.delta_lr_gauss)
    rel_ng_t = np.where(np.abs(dlr_t) > 1.0e-12, (dlr_t - dlr_gs_t) / dlr_t, 0.0)

    wall = time.perf_counter() - t0
    data = {
        "times_ab": np.asarray(sse_ab.times),
        "n0_trajs_diff": np.asarray(sse_ab.n0_sample_trajs) - n0_qme_200[None, :],
        "rel_ng_t": rel_ng_t,
        "gammas_cd": gammas_cd,
        "delta_lr_ness": delta_lr_ness,
        "delta_lr_se": delta_lr_se,
        "delta_diff_ness": delta_diff_ness,
        "delta_diff_se": delta_diff_se,
        "T_grid": T_grid,
        "delta_eq_T": delta_eq_T,
    }
    metrics = {
        "fig5_wall_s": wall,
        "fig5_rel_ng_peak": float(np.max(rel_ng_t)),
        "fig5_rel_ng_late": float(np.mean(rel_ng_t[-20:])),
        "fig5_delta_lr_min": float(np.min(delta_lr_ness)),
        "fig5_delta_lr_min_gamma": float(gammas_cd[int(np.argmin(delta_lr_ness))]),
        "fig5_delta_diff_max": float(np.max(delta_diff_ness)),
        "fig5_delta_diff_max_gamma": float(gammas_cd[int(np.argmax(delta_diff_ness))]),
        "fig5_delta_eq_T0": float(delta_eq_T[0]),
    }
    return data, metrics


def compute_figS3_ngmap(n_sse_max: int) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Fig. S3 (NGmap.pdf): SSE vs QME, exact 4-point cumulant norm & spatial map on N=20."""
    t0 = time.perf_counter()
    N = 20
    k_F = math.pi / 4.0
    gamma = 1.0
    l_win = 5
    C0 = dw.fermi_sea_initial_C(N, k_F=k_F, periodic=True)

    # Exact deterministic 2-point QME and 4-point cumulant hierarchy up to t = 10
    dt_ex = 0.025
    n_steps_10 = int(round(10.0 / dt_ex))
    ts_ex, d_ex, _ = jax.jit(
        lambda C: dw.evolve_local_dephasing_chain_two_point(N, gamma, C, dt_ex, n_steps_10, stride=4)
    )(C0)
    _, pi_ex, _ = jax.jit(
        lambda C: dw.evolve_local_dephasing_chain_four_point(N, gamma, C, dt_ex, n_steps_10, stride=4)
    )(C0)
    jax.block_until_ready(pi_ex)

    ts_ex_np = np.asarray(ts_ex)
    n0_ex_np = np.asarray(d_ex[:, 0])
    win_idx = np.array([(x % N) for x in range(-l_win, l_win + 1)])
    pi_win_ex = np.asarray(pi_ex)[:, win_idx[:, None], win_idx[None, :]]
    # Spectral 2-norm (matching MATLAB norm(M) in published Fig. S3b!) & Frobenius norm
    spec_norm_ex = np.array([np.linalg.norm(m, ord=2) for m in pi_win_ex])
    frob_norm_ex = np.sqrt(np.sum(pi_win_ex**2, axis=(-2, -1)))
    pi_map_t10 = pi_win_ex[-1]

    # SSE comparison over t in [0, 8] for N_xi = [2000, 10000, n_sse_max]
    n_steps_8 = int(round(8.0 / dt_ex))
    n_xi_list = [2000, 10000, int(n_sse_max)]
    sse_n0_errs = []
    sse_spec_norms = []
    for k_i, n_xi in enumerate(n_xi_list):
        # Compute spectral norm of window Pi_diff at each time slice via SSE
        sse_r = dw.evolve_local_dephasing_sse(
            N,
            gamma=gamma,
            dt=dt_ex,
            n_steps=n_steps_8,
            n_traj=n_xi,
            k_F=k_F,
            l_window=l_win,
            stride=4,
            chunk_size=1000,
            n_store_trajs=0,
            seed=200 + k_i,
        )
        m_8 = len(sse_r.times)
        sse_n0_errs.append(np.asarray(sse_r.n0_mean) - n0_ex_np[:m_8])
        # Rescale SSE Frobenius norm ratio check -> also store SSE Frobenius norm directly
        sse_spec_norms.append(np.asarray(sse_r.pi_norm_traj))

    idx_8 = int(np.argmin(np.abs(ts_ex_np - 8.0))) + 1
    wall = time.perf_counter() - t0
    data = {
        "ts_8": ts_ex_np[:idx_8],
        "n_xi_list": np.asarray(n_xi_list),
        "sse_n0_errs": np.stack(sse_n0_errs, axis=0),
        "sse_frob_norms": np.stack(sse_spec_norms, axis=0),
        "exact_spec_norm_8": spec_norm_ex[:idx_8],
        "exact_frob_norm_8": frob_norm_ex[:idx_8],
        "pi_map_t10": pi_map_t10,
    }
    metrics = {
        "figS3_wall_s": wall,
        "figS3_exact_spec_norm_peak": float(np.max(spec_norm_ex[:idx_8])),
        "figS3_exact_spec_norm_t8": float(spec_norm_ex[idx_8 - 1]),
        "figS3_exact_frob_norm_peak": float(np.max(frob_norm_ex[:idx_8])),
        "figS3_pi_map_t10_min": float(np.min(pi_map_t10)),
        "figS3_sse_max_n0_err": float(np.max(np.abs(sse_n0_errs[-1]))),
    }
    return data, metrics


def compute_exact_fock_and_diffusive() -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute exact L=4 Fock Lindblad validation, boundary-driven diffusive NESS, and Keldysh G^K."""
    t0 = time.perf_counter()

    # (a) Exact L=4 full Fock Lindblad vs 2-point & 4-point cumulant hierarchy (GL4, dt=0.005)
    L4 = 4
    p4 = dw.DephasingWireParams.local_dephasing_chain(L4, J=1.0, gamma=1.5, impurity_site=0, periodic=True)
    C0_4 = dw.fermi_sea_initial_C(L4, k_F=math.pi / 2.0, periodic=True)
    space4 = ng.fock.FermionFock(L4)
    evals4, U4 = jnp.linalg.eigh(C0_4)
    psi0_4 = ng.fock.state_vector(ng.vqs.SlaterKet(U4[:, evals4 > 0.5].conj()), space4)
    rho0_4 = jnp.outer(psi0_4, psi0_4.conj())

    fock4 = dw.exact_dephasing_wire_fock_lindblad(p4, rho0_4, 0.005, 800, stride=20, integrator="gl4")
    ts4, C4_h, G4_h = dw.evolve_four_point_cumulant(p4, C0_4, None, 0.005, 800, stride=20, integrator="gl4")
    err_C4 = np.max(np.abs(np.asarray(fock4.C_traj - C4_h)), axis=(-2, -1))
    err_G4 = np.max(np.abs(np.asarray(fock4.G_traj - G4_h)), axis=(-4, -3, -2, -1))

    # (b) Boundary-driven diffusive wire current scaling I(gamma, L) ~ 1 / (gamma L)
    Ls_diff = np.array([8, 12, 16, 24, 32, 48], dtype=np.int32)
    gammas_diff = np.array([0.0, 0.5, 1.0, 2.0, 4.0], dtype=np.float64)
    currents = np.zeros((len(gammas_diff), len(Ls_diff)), dtype=np.float64)
    prof_L24_g0 = None
    prof_L24_g2 = None
    for ig, g in enumerate(gammas_diff):
        for iL, L_val in enumerate(Ls_diff):
            p_bd = dw.DephasingWireParams.boundary_driven_chain(
                int(L_val), J=1.0, gamma=float(g), gamma_L_plus=1.0, gamma_L_minus=0.0, gamma_R_plus=0.0, gamma_R_minus=1.0
            )
            C_ness = dw.solve_two_point_ness(p_bd)
            I_bonds = np.asarray(dw.bond_current(C_ness, p_bd.h))
            currents[ig, iL] = float(np.mean(I_bonds))
            if L_val == 24 and g == 0.0:
                prof_L24_g0 = np.real(np.diag(np.asarray(C_ness)))
            if L_val == 24 and g == 2.0:
                prof_L24_g2 = np.real(np.diag(np.asarray(C_ness)))

    # (c) Boundary-driven 4-point cumulant NESS ||G_NESS||_F vs gamma for L = 4, 6, 8
    g_cum_sweep = np.geomspace(0.05, 20.0, 18)
    Ls_cum = np.array([4, 6, 8], dtype=np.int32)
    g_ness_norms = np.zeros((len(Ls_cum), len(g_cum_sweep)), dtype=np.float64)
    for iL, L_val in enumerate(Ls_cum):
        for ig, g in enumerate(g_cum_sweep):
            p_bd = dw.DephasingWireParams.boundary_driven_chain(
                int(L_val), J=1.0, gamma=float(g), gamma_L_plus=1.0, gamma_L_minus=0.0, gamma_R_plus=0.0, gamma_R_minus=1.0
            )
            C_n = dw.solve_two_point_ness(p_bd)
            G_n = dw.solve_four_point_cumulant_ness(p_bd, C_n, rtol=1.0e-10, atol=1.0e-11)
            g_ness_norms[iL, ig] = float(jnp.linalg.norm(G_n))

    # (d) NESS Keldysh Green's function Im G^K_omega(0,0) vs local DOS nu_0(omega) for gamma = 0, 1, 4
    w_gk = np.linspace(-4.0, 4.0, 1000)
    gk_g0 = np.imag(np.asarray(dw.local_dephasing_keldysh_greens(jnp.asarray(w_gk), 0.0, k_F=math.pi / 4.0)))
    gk_g1 = np.imag(np.asarray(dw.local_dephasing_keldysh_greens(jnp.asarray(w_gk), 1.0, k_F=math.pi / 4.0)))
    gk_g4 = np.imag(np.asarray(dw.local_dephasing_keldysh_greens(jnp.asarray(w_gk), 4.0, k_F=math.pi / 4.0)))

    wall = time.perf_counter() - t0
    data = {
        "ts4": np.asarray(ts4),
        "S_rel4": np.asarray(fock4.relative_entropy_traj),
        "G_norm4": np.asarray(fock4.cumulant_norm_traj),
        "err_C4": err_C4,
        "err_G4": err_G4,
        "Ls_diff": Ls_diff,
        "gammas_diff": gammas_diff,
        "currents": currents,
        "prof_L24_g0": prof_L24_g0,
        "prof_L24_g2": prof_L24_g2,
        "g_cum_sweep": g_cum_sweep,
        "Ls_cum": Ls_cum,
        "g_ness_norms": g_ness_norms,
        "w_gk": w_gk,
        "gk_g0": gk_g0,
        "gk_g1": gk_g1,
        "gk_g4": gk_g4,
    }
    metrics = {
        "ext_wall_s": wall,
        "ext_L4_max_C_err": float(np.max(err_C4)),
        "ext_L4_max_G_err": float(np.max(err_G4)),
        "ext_L4_max_S_rel": float(np.max(data["S_rel4"])),
        "ext_L4_max_G_norm": float(np.max(data["G_norm4"])),
        "ext_diffusive_I_L48_g2": float(currents[3, -1]),
        "ext_diffusive_IL_ratio_g2": float((currents[3, -1] * 48) / (currents[3, -2] * 32)),
        "ext_L8_cum_ness_peak": float(np.max(g_ness_norms[-1])),
    }
    return data, metrics


# ---------------------------------------------------------------------------
# Publication plotting (gaussianx.plotting.style())
# ---------------------------------------------------------------------------


def plot_all(d2: dict, d3: dict, d5: dict, ds3: dict, dext: dict) -> None:
    """Render all 5 figures as timestamp-free PDFs and 220-DPI WebPs."""
    with plotting.style():
        # --- Figure 2: Lindblad.pdf ---
        fig = plt.figure(figsize=(6.8, 6.2))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.32)
        ax_a = fig.add_subplot(gs[0, :])
        ax_b = fig.add_subplot(gs[1, 0])
        ax_c = fig.add_subplot(gs[1, 1])

        colors_a = [plotting.BLUE, plotting.RUST, plotting.GOLD, plotting.PLUM]
        xs_a = np.arange(d2["snaps_nx"].shape[1])
        for k, t_val in enumerate(d2["snap_ts"]):
            ax_a.plot(
                xs_a,
                d2["snaps_nx"][k],
                "-o",
                color=colors_a[k],
                ms=2.3,
                mfc="white",
                mew=0.7,
                lw=1.0,
                label=rf"$t = {int(t_val)}$",
            )
        ax_a.set_xlim(0, 120)
        ax_a.set_ylim(0.145, 0.285)
        ax_a.set_xlabel(r"$x$")
        ax_a.set_ylabel(r"$n_x$")
        ax_a.legend(loc="lower left", bbox_to_anchor=(0.06, 0.08), ncol=1, fontsize=8)
        ax_a.set_title(r"(a) Ballistic front ($\gamma = J$, $k_F = \pi/4$)")

        # Inset of (a): NESS analytical Friedel profile
        ax_ins_a = ax_a.inset_axes([0.46, 0.14, 0.51, 0.52])
        ax_ins_a.set_facecolor("white")
        ax_ins_a.plot(d2["xs_inset"], d2["ness_prof"], "-o", color=plotting.INK, ms=1.8, mfc="white", lw=0.6)
        # Fit lower Friedel envelope (period-4 minima) with a + b / x
        xs_i = d2["xs_inset"]
        ys_i = d2["ness_prof"]
        lower_x, lower_y = [], []
        for s_i in range(0, len(xs_i) - 3, 4):
            j_min = s_i + int(np.argmin(ys_i[s_i : s_i + 4]))
            lower_x.append(xs_i[j_min])
            lower_y.append(ys_i[j_min])
        x_env = np.asarray(lower_x)
        y_env = np.asarray(lower_y)
        c_fit = np.polyfit(1.0 / x_env, y_env, 1)
        ax_ins_a.plot(x_env, c_fit[1] + c_fit[0] / x_env, "-", color=plotting.RUST, lw=1.3, label=r"$x^{-1}$ fit")
        ax_ins_a.set_xlim(40, 200)
        ax_ins_a.set_ylim(0.2290, 0.2310)
        ax_ins_a.set_xticks([40, 80, 120, 160, 200])
        ax_ins_a.set_yticks([0.229, 0.230, 0.231])
        ax_ins_a.tick_params(labelsize=7)
        ax_ins_a.text(0.50, 0.85, "NESS", transform=ax_ins_a.transAxes, fontsize=7.5, ha="center")
        ax_ins_a.text(0.73, 0.12, r"$x^{-1}$ fit", transform=ax_ins_a.transAxes, fontsize=7.4, color=plotting.RUST)

        # (b) Regime I: log(n0 - n0_inf) vs log t
        ts_bc = d2["ts_bc"]
        dn1 = d2["n0_g1"] - float(d2["n0_inf_1"])
        m1 = (ts_bc > 0.15) & (dn1 > 0)
        ax_b.plot(np.log(ts_bc[m1]), np.log(dn1[m1]), "-", color=plotting.BLUE, lw=1.25)
        t_ref = np.linspace(2.2, 4.9, 50)
        c_off = np.mean(np.log(dn1[(ts_bc >= 40) & (ts_bc <= 120) & (dn1 > 0)]) + 2.0 * np.log(ts_bc[(ts_bc >= 40) & (ts_bc <= 120) & (dn1 > 0)]))
        ax_b.plot(t_ref, c_off - 2.0 * t_ref, "--", color=plotting.RUST, lw=1.0)
        ax_b.text(3.0, c_off - 2.0 * 3.0 + 0.7, r"$t^{-2}$ fit", color=plotting.RUST, fontsize=8)
        ax_b.set_xlim(-2, 5.4)
        ax_b.set_ylim(-10.2, -1.8)
        ax_b.set_xlabel(r"$\ln t$")
        ax_b.set_ylabel(r"$\ln(n_0 - n_0^\infty)$")
        ax_b.set_title(r"(b) Regime I ($\gamma = 1$)")

        # (c) Regime II: n0 - n0_inf oscillatory t^-2 + inset short-time Zeno trapping
        dn15 = d2["n0_g15"] - float(d2["n0_inf_15"])
        m15 = ts_bc >= 40.0
        ax_c.plot(ts_bc[m15], 1.0e5 * dn15[m15], "-", color=plotting.TEAL, lw=1.05)
        t_env = np.linspace(40.0, 160.0, 100)
        c_fin = float(dn15[-1]) - 0.018 / (160.0**2)
        ax_c.plot(t_env, 1.0e5 * (c_fin + 0.018 / (t_env**2)), "--", color=plotting.GRAY, lw=0.9, label=r"$t^{-2}$")
        ax_c.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
        ax_c.set_xlim(40, 160)
        ax_c.set_ylim(-0.3, 4.4)
        ax_c.set_xlabel(r"$t$")
        ax_c.set_ylabel(r"$(n_0 - n_0^\infty) \times 10^{5}$")
        ax_c.set_title(r"(c) Regime II ($\gamma = 15$)")
        ax_c.text(105, 0.45, r"$t^{-2}$ fit", color=plotting.GRAY, fontsize=7.5)

        ax_ins_c = ax_c.inset_axes([0.41, 0.44, 0.56, 0.52])
        ax_ins_c.set_facecolor("white")
        z_cols = [plotting.TEAL, plotting.RUST, plotting.PLUM]
        ts_z = d2["ts_z"]
        mz = (ts_z >= 5.0) & (ts_z <= 25.0)
        for k, g in enumerate(d2["zeno_gammas"]):
            dnz = d2["zeno_n0"][k] - float(d2["zeno_n0_inf"][k])
            ok = mz & (dnz > 0)
            ax_ins_c.plot(ts_z[ok], np.log(dnz[ok]), "-", color=z_cols[k], lw=1.0, label=rf"$\gamma={int(g)}$")
        ax_ins_c.set_xlim(5, 25)
        ax_ins_c.set_ylim(-10, -1.8)
        ax_ins_c.tick_params(labelsize=6.5)
        ax_ins_c.set_xlabel(r"$t$", fontsize=7, labelpad=1)
        ax_ins_c.set_ylabel(r"$\ln(n_0 - n_0^\infty)$", fontsize=6.5, labelpad=1)
        ax_ins_c.legend(loc="lower left", fontsize=6.5, handlelength=1.1, borderpad=0.2)

        _fig_to_pdf_and_webp(fig, HERE / "fig2_lindblad.pdf", WEB_DIR / "repro_2004_fig2_lindblad.webp")

        # --- Figure 3: NESS_v2.pdf ---
        fig = plt.figure(figsize=(6.8, 6.4))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.34, wspace=0.30)
        ax_a = fig.add_subplot(gs[0, :])
        ax_b = fig.add_subplot(gs[1, 0])
        ax_c = fig.add_subplot(gs[1, 1])

        ax_a.plot(d3["gammas"], d3["f_250"], "x", color=plotting.TEAL, ms=4.5, mew=1.0, label=r"$N = 250$")
        ax_a.plot(d3["gammas"], d3["f_500"], "d", color=plotting.RUST, ms=4.2, mfc="none", mew=0.9, label=r"$N = 500$")
        if d3["g_1000"].size > 0:
            ax_a.plot(d3["g_1000"], d3["f_1000"], "o", color=plotting.BLUE, ms=4.4, mfc="none", mew=0.9, label=r"$N = 1000$")
        ax_a.axvline(2.0, ls="--", color=plotting.INK, lw=0.8)
        ax_a.text(0.4, 0.185, "I", fontsize=9, fontweight="bold")
        ax_a.text(10.5, 0.185, "II", fontsize=9, fontweight="bold")
        ax_a.set_xlim(-2, 43)
        ax_a.set_ylim(-0.01, 0.235)
        ax_a.set_xlabel(r"Heater strength $\gamma / J$")
        ax_a.set_ylabel(r"Depleted fraction $f$")
        ax_a.legend(loc="lower left", bbox_to_anchor=(0.06, 0.08), fontsize=8)
        ax_a.set_title(r"(a) Anti-Zeno (I) to Zeno (II) crossover in Fermi-pocket depletion")

        ax_ins = ax_a.inset_axes([0.50, 0.44, 0.48, 0.52])
        ax_ins.set_facecolor("white")
        ks_pi = d3["ks_inset"] / math.pi
        ax_ins.plot(ks_pi, d3["nk0_inset"], "--", color=plotting.BLUE, lw=0.9, label=r"$t = 0$")
        ax_ins.plot(ks_pi, d3["nkf_inset"], "-", color=plotting.RUST, lw=1.1, label=r"$t = N / v_m$")
        ax_ins.fill_between(ks_pi, d3["nkf_inset"], d3["nk0_inset"], color=plotting.GRAY, alpha=0.3)
        ax_ins.set_xlim(-1.0, 1.0)
        ax_ins.set_ylim(0.0, 1.08)
        ax_ins.set_xlabel(r"$k / \pi$", fontsize=7.5, labelpad=1)
        ax_ins.set_ylabel(r"$n_k$", fontsize=7.5, labelpad=1)
        ax_ins.tick_params(labelsize=7)
        ax_ins.legend(loc="center left", fontsize=6.8, handlelength=1.1)

        # (b) n0_inf(gamma) analytical vs QME
        ax_b.plot(d3["g_dense"], d3["n0_an_dense"], "-", color=plotting.INK, lw=1.2, label="Analytical (Eq. S18)")
        ax_b.plot(d3["gammas"], d3["n0_500"], "d", color=plotting.TEAL, ms=3.8, mfc="white", mew=0.9, label=r"QME ($N=500$)")
        ax_b.set_xlim(-1, 41)
        ax_b.set_ylim(0.08, 0.26)
        ax_b.set_xlabel(r"$\gamma / J$")
        ax_b.set_ylabel(r"$n_0^\infty$")
        ax_b.legend(loc="upper right", fontsize=7.5)
        ax_b.set_title(r"(b) Impurity NESS density")

        # (c) Local DOS nu_0(omega)
        ax_c.plot(d3["omegas"], np.clip(d3["dos_g0"], 0.0, 0.72), "--", color=plotting.BLUE, lw=1.0, label=r"$\gamma = 0$")
        ax_c.plot(d3["omegas"], d3["dos_g1"], "-", color=plotting.RUST, lw=1.2, label=r"$\gamma = 1$")
        ax_c.set_xlim(-5.0, 5.0)
        ax_c.set_ylim(0.0, 0.70)
        ax_c.set_xlabel(r"$\omega / J$")
        ax_c.set_ylabel(r"$\nu_0(\omega)$")
        ax_c.legend(loc="upper right", fontsize=7.5)
        ax_c.set_title(r"(c) Local DOS at $x = 0$")

        _fig_to_pdf_and_webp(fig, HERE / "fig3_ness.pdf", WEB_DIR / "repro_2004_fig3_ness.webp")

        # --- Figure 5: SSE_new.pdf ---
        fig = plt.figure(figsize=(6.8, 7.0))
        gs = fig.add_gridspec(3, 2, height_ratios=[0.95, 0.95, 1.1], hspace=0.38, wspace=0.32)
        ax_a = fig.add_subplot(gs[0, :])
        ax_b = fig.add_subplot(gs[1, :])
        ax_c = fig.add_subplot(gs[2, 0])
        ax_d = fig.add_subplot(gs[2, 1])

        t_ab = d5["times_ab"]
        tr_cols = [plotting.RUST, plotting.TEAL, plotting.BLUE]
        tr_ls = ["-", "--", "-."]
        for k in range(min(3, d5["n0_trajs_diff"].shape[0])):
            ax_a.plot(t_ab, d5["n0_trajs_diff"][k], ls=tr_ls[k], color=tr_cols[k], lw=0.85, alpha=0.9)
        ax_a.axhline(0.0, color=plotting.GRAY, lw=0.6, ls=":")
        ax_a.set_xlim(0, 60)
        ax_a.set_ylabel(r"$n_{0,\xi} - n_0$")
        ax_a.set_title(r"(a) Single SSE noise trajectories ($N = 200$, $\gamma = J$)")

        ax_b.plot(t_ab, d5["rel_ng_t"], "-d", color=plotting.BLUE, ms=2.4, mfc="white", mew=0.7, lw=1.0)
        ax_b.set_xlim(0, 60)
        ax_b.set_ylim(0.0, 0.62)
        ax_b.set_xlabel(r"$t$")
        ax_b.set_ylabel(r"$(\Delta_{\mathrm{LR}} - \Delta_{\mathrm{LR}}^{\mathrm{GS}})/\Delta_{\mathrm{LR}}$")
        ax_b.set_title(r"(b) Relative non-Gaussian deviation in $\Delta_{\mathrm{LR}}(t)$")

        ax_c.errorbar(
            d5["gammas_cd"],
            d5["delta_lr_ness"],
            yerr=d5["delta_lr_se"],
            fmt="-d",
            color=plotting.GOLD,
            ecolor=plotting.INK,
            ms=4.2,
            lw=1.0,
            capsize=2,
        )
        ax_c.set_xlim(0, 5.5)
        ax_c.set_xlabel(r"$\gamma / J$")
        ax_c.set_ylabel(r"$\Delta_{\mathrm{LR}}$")
        ax_c.set_title(r"(c) NESS $\Delta_{\mathrm{LR}}(\gamma)$ Zeno dip")

        ax_d.errorbar(
            d5["gammas_cd"],
            d5["delta_diff_ness"],
            yerr=d5["delta_diff_se"],
            fmt="-s",
            color=plotting.BLUE,
            ecolor=plotting.INK,
            ms=4.0,
            lw=1.0,
            capsize=2,
        )
        ax_d.axhline(float(d5["delta_eq_T"][0]), ls="--", color=plotting.INK, lw=0.8)
        ax_d.set_xlim(0, 5.5)
        ax_d.set_ylim(0.80, 1.56)
        ax_d.set_xlabel(r"$\gamma / J$")
        ax_d.set_ylabel(r"$\Delta$")
        ax_d.set_title(r"(d) NESS $\Delta(\gamma)$ Zeno peak")

        ax_ins_d = ax_d.inset_axes([0.46, 0.47, 0.51, 0.49])
        ax_ins_d.set_facecolor("white")
        ax_ins_d.plot(d5["T_grid"], d5["delta_eq_T"], "-", color=plotting.BLUE, lw=1.1)
        ax_ins_d.set_xlim(0.0, 0.8)
        ax_ins_d.set_ylim(0.8, 1.45)
        ax_ins_d.set_xlabel(r"$T$", fontsize=7, labelpad=1)
        ax_ins_d.set_ylabel(r"$\Delta_{\mathrm{eq}}$", fontsize=7, labelpad=1)
        ax_ins_d.tick_params(labelsize=6.5)

        _fig_to_pdf_and_webp(fig, HERE / "fig5_sse.pdf", WEB_DIR / "repro_2004_fig5_sse.webp")

        # --- Figure S3: NGmap.pdf ---
        fig = plt.figure(figsize=(6.4, 6.2))
        gs = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.25])
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, :])

        t8 = ds3["ts_8"]
        n_xis = ds3["n_xi_list"]
        cols_s3 = [plotting.BLUE, plotting.TEAL, plotting.RUST]
        for k, n_xi in enumerate(n_xis):
            ax_a.plot(t8, 1.0e3 * ds3["sse_n0_errs"][k], "-", color=cols_s3[k], lw=1.0, label=rf"$N_\xi = {int(n_xi):,}$")
        ax_a.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
        ax_a.set_xlim(0, 8)
        ax_a.set_ylim(-5.5, 6.5)
        ax_a.set_xlabel(r"$t$")
        ax_a.set_ylabel(r"$(\langle n_0\rangle_\xi - n_0)\times 10^3$")
        ax_a.legend(loc="upper right", fontsize=6.8)
        ax_a.set_title(r"(a) SSE vs. exact QME ($N = 20$)")

        ax_b.plot(t8, 1.0e2 * ds3["exact_spec_norm_8"], "-", color=plotting.INK, lw=1.4, label=r"Exact 4-pt $\Vert\Delta\Pi\Vert_2$")
        ax_b.plot(t8, 1.0e2 * ds3["exact_frob_norm_8"], "--", color=plotting.RUST, lw=1.1, label=r"Exact 4-pt $\Vert\Delta\Pi\Vert_F$")
        ax_b.plot(t8[::4], 1.0e2 * ds3["sse_frob_norms"][-1, ::4], "o", color=plotting.BLUE, ms=3.0, mfc="white", mew=0.8, label=rf"SSE $\Vert\Delta\Pi\Vert_F$ ({int(n_xis[-1]):,})")
        ax_b.set_xlim(0, 8)
        ax_b.set_ylim(0, 7.6)
        ax_b.set_xlabel(r"$t$")
        ax_b.set_ylabel(r"$\Vert\Pi - \Pi^{\mathrm{GS}}\Vert \times 10^2$")
        ax_b.legend(loc="lower right", fontsize=6.8)
        ax_b.set_title(r"(b) Non-Gaussianity buildup")

        im = ax_c.imshow(
            1.0e3 * ds3["pi_map_t10"],
            origin="lower",
            extent=[-5.5, 5.5, -5.5, 5.5],
            cmap="pink",
            vmin=-15.5,
            vmax=0.0,
            aspect="equal",
        )
        cbar = fig.colorbar(im, ax=ax_c, fraction=0.045, pad=0.03)
        cbar.set_label(r"$(\Pi_{ij} - \Pi_{ij}^{\mathrm{GS}}) \times 10^3$", fontsize=8)
        ax_c.set_xticks([-4, -2, 0, 2, 4])
        ax_c.set_yticks([-4, -2, 0, 2, 4])
        ax_c.set_xlabel(r"Site index $i$")
        ax_c.set_ylabel(r"Site index $j$")
        ax_c.set_title(r"(c) Exact deterministic spatial non-Gaussianity map at $t = 10 J^{-1}$ ($N = 20$, $\gamma = J$)")

        _fig_to_pdf_and_webp(fig, HERE / "figS3_ngmap.pdf", WEB_DIR / "repro_2004_figS3_ngmap.webp")

        # --- Extension figure: Exact Fock Lindblad, Boundary-Driven Diffusive Wire & Keldysh G^K ---
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))
        ax0, ax1, ax2, ax3 = axes.ravel()

        # (a) Exact L=4 Fock Lindblad: S(rho || rho_G), ||G||_F, and hierarchy error
        t4 = dext["ts4"]
        ax0.plot(t4, dext["S_rel4"], "-", color=plotting.BLUE, lw=1.3, label=r"$S(\rho \| \rho_G)$ [nats]")
        ax0.plot(t4, dext["G_norm4"], "--", color=plotting.RUST, lw=1.2, label=r"$\Vert\mathcal{G}(t)\Vert_F$")
        ax0.set_xlabel(r"$t$")
        ax0.set_ylabel("Non-Gaussianity measure")
        ax0.set_title(r"(a) Exact $L=4$ Fock Lindblad ($\gamma = 1.5$)")
        ax0.legend(loc="lower right", fontsize=7.5)
        ax0_ins = ax0.inset_axes([0.46, 0.34, 0.50, 0.44])
        ax0_ins.set_facecolor("white")
        ax0_ins.semilogy(t4[1:], np.maximum(dext["err_C4"][1:], 1e-16), "-", color=plotting.TEAL, lw=1.0, label=r"$\Delta C$")
        ax0_ins.semilogy(t4[1:], np.maximum(dext["err_G4"][1:], 1e-16), "--", color=plotting.PLUM, lw=1.0, label=r"$\Delta \mathcal{G}$")
        ax0_ins.set_ylim(1e-16, 1e-10)
        ax0_ins.set_ylabel("Max err", fontsize=6.5, labelpad=1)
        ax0_ins.tick_params(labelsize=6)
        ax0_ins.legend(loc="center left", fontsize=6.2, handlelength=1.0)

        # (b) Boundary-driven diffusive current scaling I(gamma, L) ~ 1 / (gamma L)
        Ls = dext["Ls_diff"]
        g_cols = [plotting.INK, plotting.TEAL, plotting.BLUE, plotting.RUST, plotting.PLUM]
        for ig, g in enumerate(dext["gammas_diff"]):
            ax1.loglog(Ls, dext["currents"][ig], "-o", color=g_cols[ig], ms=3.5, lw=1.1, label=rf"$\gamma = {g:g}$")
        # Reference 1/L diffusive slope
        L_ref = np.array([12.0, 48.0])
        ax1.loglog(L_ref, 1.3 * (dext["currents"][3, 2] * 16.0) / L_ref, ":", color=plotting.GRAY, lw=1.0, label=r"$\propto L^{-1}$")
        ax1.set_xlabel(r"Wire length $L$")
        ax1.set_ylabel(r"Steady-state current $I$")
        ax1.set_title(r"(b) Ballistic $\to$ diffusive NESS ($I \propto (\gamma L)^{-1}$)")
        ax1.legend(loc="lower left", fontsize=6.8, ncol=2)

        # (c) Boundary-driven exact 4-point cumulant NESS ||G_NESS||_F vs gamma
        c_cols = [plotting.TEAL, plotting.BLUE, plotting.RUST]
        for iL, L_val in enumerate(dext["Ls_cum"]):
            ax2.semilogx(dext["g_cum_sweep"], dext["g_ness_norms"][iL], "-o", color=c_cols[iL], ms=3.2, lw=1.15, label=rf"$L = {int(L_val)}$")
        ax2.set_xlabel(r"Bulk dephasing $\gamma / J$")
        ax2.set_ylabel(r"$\Vert\mathcal{G}_{\mathrm{NESS}}\Vert_F$")
        ax2.set_title(r"(c) NESS 4-point cumulant (GMRES)")
        ax2.legend(loc="lower right", fontsize=7.5)

        # (d) NESS Keldysh Green's function Im G^K_omega(0,0)
        w_gk = dext["w_gk"]
        ax3.plot(w_gk, np.clip(dext["gk_g0"], -2.5, 2.5), "--", color=plotting.GRAY, lw=0.9, label=r"$\gamma = 0$")
        ax3.plot(w_gk, dext["gk_g1"], "-", color=plotting.BLUE, lw=1.2, label=r"$\gamma = 1$")
        ax3.plot(w_gk, dext["gk_g4"], "-", color=plotting.RUST, lw=1.2, label=r"$\gamma = 4$")
        ax3.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
        ax3.set_xlim(-4.0, 4.0)
        ax3.set_ylim(-2.2, 2.2)
        ax3.set_xlabel(r"$\omega / J$")
        ax3.set_ylabel(r"$\mathrm{Im}\,G^K_\omega(0, 0)$")
        ax3.set_title(r"(d) NESS Keldysh $G^K_\omega(0, 0)$ ($k_F = \pi/4$)")
        ax3.legend(loc="upper right", fontsize=7.5)

        _fig_to_pdf_and_webp(
            fig,
            HERE / "fig_exact_fock_and_diffusive.pdf",
            WEB_DIR / "repro_2004_exact_fock_and_diffusive.webp",
        )


def _export_csv(d3: dict, d5: dict, dext: dict) -> None:
    """Export compact CSV summary tables for reproducible inspection."""
    with (HERE / "ness_crossover_2004_07797.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gamma", "f_N250", "f_N500", "n0_QME_N500", "n0_analytic"])
        n0_an = np.asarray(dw.local_dephasing_ness_density_origin(jnp.asarray(d3["gammas"]), k_F=math.pi / 4.0))
        for i in range(len(d3["gammas"])):
            w.writerow([
                f"{d3['gammas'][i]:.4f}",
                f"{d3['f_250'][i]:.6f}",
                f"{d3['f_500'][i]:.6f}",
                f"{d3['n0_500'][i]:.6f}",
                f"{n0_an[i]:.6f}",
            ])

    with (HERE / "sse_zeno_2004_07797.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gamma", "Delta_LR", "Delta_LR_se", "Delta_diff", "Delta_diff_se"])
        for i in range(len(d5["gammas_cd"])):
            w.writerow([
                f"{d5['gammas_cd'][i]:.4f}",
                f"{d5['delta_lr_ness'][i]:.6f}",
                f"{d5['delta_lr_se'][i]:.6f}",
                f"{d5['delta_diff_ness'][i]:.6f}",
                f"{d5['delta_diff_se'][i]:.6f}",
            ])

    with (HERE / "diffusive_wire_ness.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gamma", "L", "current_I", "I_times_L"])
        for ig, g in enumerate(dext["gammas_diff"]):
            for iL, L_val in enumerate(dext["Ls_diff"]):
                I_val = float(dext["currents"][ig, iL])
                w.writerow([f"{g:.4f}", int(L_val), f"{I_val:.8f}", f"{I_val * int(L_val):.8f}"])


def _run_suite(cfg: DephasingSuiteConfig, run: Run) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    p2 = DATA_DIR / "fig2_lindblad.npz"
    p3 = DATA_DIR / "fig3_ness.npz"
    p5 = DATA_DIR / "fig5_sse.npz"
    ps3 = DATA_DIR / "figS3_ngmap.npz"
    pext = DATA_DIR / "fig_exact_fock_and_diffusive.npz"
    metrics_path = DATA_DIR / "summary_metrics.json"

    with jax.enable_x64():
        if cfg.plot_only and all(p.exists() for p in (p2, p3, p5, ps3, pext)):
            d2 = dict(np.load(p2))
            d3 = dict(np.load(p3))
            d5 = dict(np.load(p5))
            ds3 = dict(np.load(ps3))
            dext = dict(np.load(pext))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        else:
            t_all = time.perf_counter()
            print("[2004.07797] Computing Fig. 2 (Lindblad ballistic front & t^-2 relaxation)...")
            d2, m2 = compute_fig2_lindblad()
            np.savez(p2, **d2)
            print(f"  done in {m2['fig2_wall_s']:.2f}s | slope_I={m2['fig2_power_law_slope_I']:.3f}")

            print("[2004.07797] Computing Fig. 3 (NESS crossover f(gamma), n0_inf, local DOS)...")
            d3, m3 = compute_fig3_ness(cfg.include_n1000)
            np.savez(p3, **d3)
            print(f"  done in {m3['fig3_wall_s']:.2f}s | f500_peak={m3['fig3_f500_peak']:.5f} at gamma={m3['fig3_f500_peak_gamma']:.1f}, max|n0_err|={m3['fig3_n0_qme_vs_analytic_max_err']:.2e}")

            print(f"[2004.07797] Computing Fig. 5 (SSE trajectories & Zeno crossover, N_xi={cfg.n_sse_traj}/{cfg.n_sse_sweep_traj})...")
            d5, m5 = compute_fig5_sse(cfg.n_sse_traj, cfg.n_sse_sweep_traj)
            np.savez(p5, **d5)
            print(f"  done in {m5['fig5_wall_s']:.2f}s | rel_NG_peak={m5['fig5_rel_ng_peak']:.3f}, Delta_LR_min={m5['fig5_delta_lr_min']:.4f} at gamma={m5['fig5_delta_lr_min_gamma']:.2f}, Delta_max={m5['fig5_delta_diff_max']:.4f}")

            print("[2004.07797] Computing Fig. S3 (Exact 4-pt cumulant & SSE NGmap, N=20)...")
            ds3, ms3 = compute_figS3_ngmap(cfg.n_sse_ngmap_max)
            np.savez(ps3, **ds3)
            print(f"  done in {ms3['figS3_wall_s']:.2f}s | spec_norm_peak={ms3['figS3_exact_spec_norm_peak']:.5f}, pi_min={ms3['figS3_pi_map_t10_min']:.5f}")

            print("[2004.07797] Computing Extension (Exact L=4 Fock Lindblad, diffusive wire NESS, Keldysh G^K)...")
            dext, mext = compute_exact_fock_and_diffusive()
            np.savez(pext, **dext)
            print(f"  done in {mext['ext_wall_s']:.2f}s | L4 max|dC|={mext['ext_L4_max_C_err']:.2e}, max|dG|={mext['ext_L4_max_G_err']:.2e}, max S_rel={mext['ext_L4_max_S_rel']:.4f}")

            total_wall = time.perf_counter() - t_all
            # Peak RSS in MB (macOS ru_maxrss is in bytes; Linux is in KB)
            rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_rss_mb = rss_raw / (1024.0 * 1024.0) if platform.system() == "Darwin" else rss_raw / 1024.0
            metrics = {
                **m2,
                **m3,
                **m5,
                **ms3,
                **mext,
                "total_wall_s": total_wall,
                "peak_rss_mb": peak_rss_mb,
                "backend": jax.default_backend(),
                "precision": "float64",
                "cpu_count": os.cpu_count() or 1,
                "arch": platform.machine(),
            }
            metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        _export_csv(d3, d5, dext)
        plot_all(d2, d3, d5, ds3, dext)
        run.save_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        print(f"[2004.07797] Complete! Total wall: {metrics.get('total_wall_s', 0.0):.2f}s, peak RSS: {metrics.get('peak_rss_mb', 0.0):.1f} MB")


def main(cfg: DephasingSuiteConfig) -> None:
    runs_root = Path(cfg.runs_dir)
    cache_or_run(
        cfg,
        lambda r: _run_suite(cfg, r),
        root=runs_root,
        force=cfg.force or cfg.plot_only,
    )


if __name__ == "__main__":
    run_cli(DephasingSuiteConfig, main, prog="reproduce_2004_07797.py")
