r"""Reproduce Dolgirev, Marino, Sels & Demler (`arXiv:2004.07797`, PRB 102, 100301(R), 2020).

Stages, each saved to `data_2004/` and replotted from there:

- `fig2`: ballistic density front, steady-state Friedel profile (Eq. S19), and the relaxation of the
  density at the dephasing site for weak and strong dephasing.
- `fig3`: fraction $f(\gamma)$ of fermions removed from the Fermi pocket at $t = N / 2 v_m$ and at
  $t = N / v_m$, the momentum distribution, the steady-state density at the origin and the local
  density of states.
- `fig5`: stochastic Schrödinger trajectories, the non-Gaussian part of $\Delta_{\mathrm{LR}}(t)$ and the
  steady-state number statistics against $\gamma$.
- `figS3`: trajectory average against the master equation and the exact four-point cumulant for
  $N = 20$, $k_F = \pi/4$, $\gamma = 1$.
- `ext`: exact Fock-space Lindblad check for four sites and a boundary-driven wire. Not in the paper.

```sh
python benchmarks/dephasing_wire/reproduce_2004_07797.py
python benchmarks/dephasing_wire/reproduce_2004_07797.py --stages fig3 fig5
python benchmarks/dephasing_wire/reproduce_2004_07797.py --plot-only
```
"""

from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import qutip
from scipy.special import expit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gaussianx as ng
from gaussianx import plotting
from gaussianx.experiment import Config, Resources, Run, cache_or_run, read_arrays, run_cli, write_arrays, write_rows, peak_rss_bytes
from gaussianx.gaussian import fermions
from gaussianx.models import dephasing_wire as dw
from gaussianx.observable.non_gaussianity import fock_non_gaussianity_diagnostics

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2004"
WEB_DIR = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "dolgirev_2020_dephasing"


STAGES = ("fig2", "fig3", "fig5", "figS3", "ext")
K_F = math.pi / 4.0  # Fermi momentum of the initial state in all figures of the paper
V_MAX = 2.0  # maximum group velocity 2J at J = 1
L_WINDOW = 5  # the number statistics count the sites |x| <= 5

# Dimension names of the saved arrays, per stage; arrays not listed are scalars. The `fig3` arrays
# of each ring size have their own grid of rates and are named in `_stage_dims`.
STAGE_DIMS = {
    "fig2": {"snap_ts": ("t_snap",), "snaps_nx": ("t_snap", "site"), "ts_z": ("t_zeno",), "zeno_n0": ("gamma_zeno", "t_zeno")}
    | {name: ("x_inset",) for name in ("xs_inset", "ness_prof")}
    | {name: ("t",) for name in ("ts_bc", "n0_g1", "n0_g15")}
    | {name: ("gamma_zeno",) for name in ("zeno_gammas", "zeno_n0_inf")},
    "fig3": {"gammas": ("gamma",), "sizes": ("size",)}
    | {name: ("k",) for name in ("ks_inset", "nk0_inset", "nk_half_inset", "nk_full_inset")}
    | {name: ("gamma_dense",) for name in ("g_dense", "n0_an_dense")}
    | {name: ("omega",) for name in ("omegas", "dos_g0", "dos_g1")},
    "fig5": {"n0_trajs_diff": ("trajectory", "t")}
    | {name: ("t",) for name in ("times_ab", "rel_ng_t")}
    | {name: ("gamma",) for name in ("gammas_cd", "delta_lr_ness", "delta_lr_se", "delta_diff_ness", "delta_diff_se")}
    | {name: ("T",) for name in ("T_grid", "delta_eq_T")},
    "figS3": {"n_xi_list": ("n_xi",), "pi_map_t10": ("site_i", "site_j")}
    | {name: ("t",) for name in ("ts_8", "exact_spec_norm_8", "exact_frob_norm_8")}
    | {name: ("n_xi", "t") for name in ("sse_n0_errs", "sse_frob_norms")},
    "ext": {"Ls_diff": ("L",), "gammas_diff": ("gamma",), "currents": ("gamma", "L")}
    | {"g_cum_sweep": ("gamma_cum",), "Ls_cum": ("L_cum",), "g_ness_norms": ("L_cum", "gamma_cum")}
    | {name: ("t",) for name in ("ts4", "S_rel4", "G_norm4", "err_C4", "err_G4")}
    | {name: ("site",) for name in ("prof_L24_g0", "prof_L24_g2")}
    | {name: ("omega",) for name in ("w_gk", "gk_g0", "gk_g1", "gk_g4")},
}


def _stage_dims(stage: str, data: dict) -> dict[str, tuple[str, ...]]:
    """Dimension names of the arrays of one stage."""
    dims = dict(STAGE_DIMS[stage])
    if stage == "fig3":
        for size in data["sizes"]:
            dims |= {f"{name}_{size}": (f"gamma_{size}",) for name in ("g", "f_half", "f_full", "n0")}
    return dims


class DephasingSuiteConfig(Config):
    """Typed CLI configuration for the `arXiv:2004.07797` reproduction suite.

    The trajectory counts default to the published ones. `stages` lists the figures to recompute.
    Every other figure is read from its saved data.
    """

    n_sse_traj: int = 10_000
    n_sse_sweep_traj: int = 1_000
    n_sse_ngmap_max: int = 1_000_000
    n_relax: int = 1000
    crossover_sizes: tuple[int, ...] = (250, 500, 1000)
    stages: tuple[str, ...] = STAGES
    force: bool = False
    plot_only: bool = False
    runs_dir: str = str(HERE / "runs")
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Compute kernels per figure
# ---------------------------------------------------------------------------


def ring_density(N: int, gamma: float, dt: float, n_steps: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Times and densities on a ring of `N` sites, from the Fermi sea on, by RK4 for the two-point function."""
    wire = dw.DephasingWireParams.local_dephasing_chain(N, gamma=gamma)
    times, n, _ = dw.evolve(wire, dw.fermi_sea(N, k_F=K_F), dt, n_steps, stride=stride)
    return np.asarray(times), np.asarray(n)


def compute_fig2_lindblad(n_relax: int) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Fig. 2 (Lindblad.pdf): ballistic front, NESS profile, weak/strong t^-2 & Zeno trapping."""
    t0 = time.perf_counter()

    # (a) Ballistic density front at t = 2, 10, 25, 50 for gamma = 1, N = 300
    ts_a, n_a = ring_density(300, 1.0, 0.05, 1000, stride=20)
    snap_ts = np.array([2.0, 10.0, 25.0, 50.0])
    snaps = n_a[[int(np.argmin(np.abs(ts_a - t))) for t in snap_ts], :121]

    # Inset of (a): steady state of the infinite chain, Eq. (S19), for x in [40, 200]
    xs_inset = np.arange(40, 201)
    ness_prof = np.asarray(dw.steady_density(xs_inset, 1.0, k_F=K_F))

    # (b) Regime I (gamma = 1) and (c) Regime II (gamma = 15) up to t = 200, the published time axis.
    # The paper does not state the ring size. The ring must exceed 400 sites to keep the revival out,
    # and the late-time offset of n_0 from the infinite-chain value falls as 1 / N^2.
    # RK4 on the ring has no splitting shift in n_0^\infty at large gamma.
    ts_bc, n_g1 = ring_density(n_relax, 1.0, 0.05, 4000, stride=4)
    _, n_g15 = ring_density(n_relax, 15.0, 0.025, 8000, stride=8)
    n0_g1, n0_g15 = n_g1[:, 0], n_g15[:, 0]
    n0_inf_1, n0_inf_15 = np.asarray(dw.steady_density(0, np.array([1.0, 15.0]), k_F=K_F))

    # Inset of (c): short-time exponential Zeno decay for gamma = 15, 30, 45 on N = 160, t in [0, 25]
    zeno_gammas = np.array([15.0, 30.0, 45.0])
    zeno_runs = [ring_density(160, gamma, 0.02, 1250, stride=10) for gamma in zeno_gammas]
    ts_z = zeno_runs[0][0]
    zeno_n0 = np.stack([n[:, 0] for _, n in zeno_runs])
    zeno_n0_inf = np.asarray(dw.steady_density(0, zeno_gammas, k_F=K_F))

    # Late-time power law for gamma = 1 over t in [20, 140], and exponential rates over t in [6, 16]
    dn = n0_g1 - n0_inf_1
    fit = (ts_bc >= 20.0) & (ts_bc <= 140.0) & (dn > 0)
    slope_I = np.polyfit(np.log(ts_bc[fit]), np.log(dn[fit]), 1)[0]
    zeno_rates = []
    for dn in zeno_n0 - zeno_n0_inf[:, None]:
        fit = (ts_z >= 6.0) & (ts_z <= 16.0) & (dn > 0)
        zeno_rates.append(-np.polyfit(ts_z[fit], np.log(dn[fit]), 1)[0])

    data = {
        "n_relax": np.asarray(n_relax),
        "snap_ts": snap_ts,
        "snaps_nx": snaps,
        "xs_inset": xs_inset.astype(float),
        "ness_prof": ness_prof,
        "ts_bc": ts_bc,
        "n0_g1": n0_g1,
        "n0_g15": n0_g15,
        "n0_inf_1": n0_inf_1,
        "n0_inf_15": n0_inf_15,
        "ts_z": ts_z,
        "zeno_gammas": zeno_gammas,
        "zeno_n0": zeno_n0,
        "zeno_n0_inf": zeno_n0_inf,
    }
    metrics = {
        "fig2_wall_s": time.perf_counter() - t0,
        "fig2_power_law_slope_I": float(slope_I),
        "fig2_n_relax": float(n_relax),
        "fig2_g15_offset_t150_t190": float(np.mean((n0_g15 - n0_inf_15)[(ts_bc >= 150.0) & (ts_bc <= 190.0)])),
        "fig2_n0_inf_g1": float(n0_inf_1),
        "fig2_n0_inf_g15": float(n0_inf_15),
    } | {f"fig2_zeno_rate_g{gamma:.0f}": float(rate) for gamma, rate in zip(zeno_gammas, zeno_rates)}
    return data, metrics


def local_dos(omega, gamma: float) -> np.ndarray:
    """Local density of states at the dephased site for zero chemical potential, Eq. (S12)."""
    return -np.asarray(dw.local_dephasing_retarded_greens(omega, gamma).imag) / math.pi


def compute_fig3_ness(sizes: tuple[int, ...]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Fig. 3 (NESS_v2.pdf): pocket depletion f(gamma), n_k, n0_inf(gamma), local DOS.

    The paper evaluates f at t = N / 2 v_m with v_m = 2J. The depletion grows linearly in time, so the
    evaluation time sets the scale of f. Both t = N / 2 v_m and t = N / v_m are stored.
    """
    t0 = time.perf_counter()
    gammas = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0, 33.0, 36.0, 39.0, 42.0],
        dtype=np.float64,
    )
    # The largest ring covers the peak and the Zeno tail on a coarser grid.
    gammas_large = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0, 42.0], dtype=np.float64)
    dt = 0.025  # Strang error in f at gamma = 42 is about 1% here and 3.5% at dt = 0.05
    n_samples = 10  # t / t_end = 0, 0.1, ..., 1 with t_end = N / v_m
    i_half, i_plateau, i_full = n_samples // 2, 4 * n_samples // 5, n_samples

    data: dict[str, np.ndarray] = {"gammas": gammas, "sizes": np.asarray(sizes)}
    for N in sizes:
        grid = gammas_large if N >= 1000 else gammas
        stride = round(N / V_MAX / dt / n_samples)
        _, n0, ks, nk = jax.vmap(
            lambda gamma: dw.evolve_local_dephasing_momentum_strang(N, gamma, dt, n_samples * stride, k_F=K_F, stride=stride)
        )(jnp.asarray(grid))
        nk = np.asarray(nk)  # (gamma, sample, k)
        pocket = nk[0, 0] > 0.5
        f = 1.0 - nk[:, :, pocket].sum(axis=-1) / nk[0, 0, pocket].sum()
        data |= {
            f"g_{N}": grid,
            f"f_half_{N}": f[:, i_half],
            f"f_full_{N}": f[:, i_full],
            # The density at the origin is read on the plateau, before the revival returns at t = N / v_m.
            f"n0_{N}": np.asarray(n0)[:, i_plateau],
        }
        if N == sizes[0]:
            n_t = nk[int(np.argmin(np.abs(grid - 1.0)))]
            data |= {
                "ks_inset": np.asarray(ks)[0],
                "nk0_inset": n_t[0],
                "nk_half_inset": n_t[i_half],
                "nk_full_inset": n_t[i_full],
            }
    N_ref = sizes[min(1, len(sizes) - 1)]

    g_dense = np.linspace(0.0, 42.0, 200)
    omegas = np.linspace(-5.0, 5.0, 1200)
    data |= {
        "n0_ref_size": np.asarray(N_ref),
        "g_dense": g_dense,
        "n0_an_dense": np.asarray(dw.steady_density(0, g_dense, k_F=K_F)),
        "omegas": omegas,
        "dos_g0": local_dos(omegas, 0.0),
        "dos_g1": local_dos(omegas, 1.0),
    }
    n0_an_ref = np.asarray(dw.steady_density(0, data[f"g_{N_ref}"], k_F=K_F))
    metrics = {
        "fig3_wall_s": time.perf_counter() - t0,
        "fig3_n0_qme_vs_analytic_max_err": float(np.max(np.abs(data[f"n0_{N_ref}"] - n0_an_ref))),
        "fig3_dos_g1_at_0": float(local_dos(0.0, 1.0)),
    }
    for N in sizes:
        for label in ("half", "full"):
            f = data[f"f_{label}_{N}"]
            metrics |= {
                f"fig3_f_{label}_{N}_peak": float(f.max()),
                f"fig3_f_{label}_{N}_peak_gamma": float(data[f"g_{N}"][int(np.argmax(f))]),
                f"fig3_f_{label}_{N}_g42": float(f[-1]),
            }
    return data, metrics


def number_statistics(C, D) -> dict[str, np.ndarray]:
    r"""Fluctuations of the particle numbers $N_L$ and $N_R$ on the two sides of the dephased site.

    `C` and `D` are the two-point function and the density covariance on the sites $|x| \le$ `L_WINDOW`, with
    any batch axes. Returns `lr`, the covariance $\Delta_{\mathrm{LR}}$ of $N_L$ and $N_R$; `lr_gauss`, its value
    in the Gaussian state with the same `C`; `diff`, the second moment $\Delta = \langle(N_L - N_R)^2\rangle$; and
    `excess`, the part of `D` that Wick's theorem does not give.
    """
    side = np.sign(np.arange(-L_WINDOW, L_WINDOW + 1))
    left, right = (side < 0).astype(float), (side > 0).astype(float)
    n, D_gauss = fermions.density_correlations(fermions.normal_covariance(jnp.asarray(C)))
    statistics = {
        "lr": D @ right @ left,
        "lr_gauss": D_gauss @ right @ left,
        "diff": D @ (left - right) @ (left - right) + (n @ (left - right)) ** 2,
        "excess": D - D_gauss,
    }
    return {name: np.asarray(value) for name, value in statistics.items()}


def equilibrium_number_variance(T_grid: np.ndarray, N: int) -> np.ndarray:
    r"""Second moment $\Delta$ of `number_statistics` on a ring of `N` sites in thermal equilibrium."""
    k = 2.0 * np.pi * np.arange(N) / N
    xi = 2.0 * (math.cos(K_F) - np.cos(k))
    # At T = 0, the two levels at the chemical potential of a ring with N / 8 integer are empty.
    filling = np.stack([expit(-xi / T) if T > 0 else xi < -1.0e-12 for T in T_grid]).astype(float)
    waves = np.exp(1j * np.outer(k, np.arange(-L_WINDOW, L_WINDOW + 1))) / math.sqrt(N)
    C = np.einsum("tk,ki,kj->tij", filling, waves.conj(), waves)
    D = fermions.density_correlations(fermions.normal_covariance(jnp.asarray(C)))[1]
    return number_statistics(C, D)["diff"]


def compute_fig5_sse(n_sse_traj: int, n_sse_sweep_traj: int) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Fig. 5 (SSE_new.pdf): SSE trajectories, relative non-Gaussianity, and NESS Zeno crossover."""
    t0 = time.perf_counter()

    # (a, b) N = 200, gamma = 1, t in [0, 60]; (a) shows deviations of single trajectories from the master equation
    times_ab, C, D, n0 = dw.evolve_local_dephasing_sse(
        200, 1.0, 0.05, 1200, n_sse_traj, k_F=K_F, l_window=L_WINDOW, stride=4, chunk_size=256, n_store_trajs=3, seed=42
    )
    n0_trajs_diff = np.asarray(n0) - ring_density(200, 1.0, 0.05, 1200, stride=4)[1][:, 0]
    ab = number_statistics(C, D)
    correlated = np.abs(ab["lr"]) > 1.0e-12
    rel_ng_t = np.divide(ab["lr"] - ab["lr_gauss"], ab["lr"], out=np.zeros_like(ab["lr"]), where=correlated)

    # (c, d) Sweep gamma in [0.25, 5.0] at N = 160, averaged over t in [25, 60]
    gammas_cd = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], dtype=np.float64)
    late = []
    for i, gamma in enumerate(gammas_cd):
        times, C, D, _ = dw.evolve_local_dephasing_sse(
            160, gamma, 0.025, 2400, n_sse_sweep_traj, k_F=K_F, l_window=L_WINDOW, stride=20, chunk_size=256, seed=100 + i
        )
        cd = number_statistics(C, D)
        late.append([cd[name][np.asarray(times) >= 25.0] for name in ("lr", "diff")])
    late = np.array(late)  # (gamma, statistic, time)
    delta_lr_ness, delta_diff_ness = late.mean(axis=-1).T
    delta_lr_se, delta_diff_se = late.std(axis=-1).T / math.sqrt(late.shape[-1])

    # Inset of (d): thermal equilibrium
    T_grid = np.linspace(0.0, 0.8, 60)
    delta_eq_T = equilibrium_number_variance(T_grid, 200)

    data = {
        "times_ab": np.asarray(times_ab),
        "n0_trajs_diff": n0_trajs_diff,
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
        "fig5_wall_s": time.perf_counter() - t0,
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
    N, gamma, dt = 20, 1.0, 0.025

    # Two-point function and connected four-point function up to t = 10
    start = dw.fermi_sea(N, k_F=K_F), jnp.zeros((N,) * 4)
    ts, (n, excess), _ = dw.evolve(
        dw.DephasingWireParams.local_dephasing_chain(N, gamma=gamma),
        start,
        dt,
        400,
        observe=lambda state: (dw.density(state), dw.density_cumulant(state)),
        stride=4,
    )
    window = np.arange(-L_WINDOW, L_WINDOW + 1) % N
    excess = np.asarray(excess)[:, window[:, None], window]
    # Spectral norm (MATLAB's norm(M), as in the published Fig. S3b) and Frobenius norm
    spec_norm = np.linalg.norm(excess, ord=2, axis=(-2, -1))
    frob_norm = np.linalg.norm(excess, axis=(-2, -1))

    # Trajectories over t in [0, 8] at three trajectory counts up to n_sse_max
    n_xi_list = [max(1, n_sse_max // 100), max(1, n_sse_max // 10), n_sse_max]
    sse_n0_errs, sse_frob_norms = [], []
    for i, n_xi in enumerate(n_xi_list):
        ts_8, C, D, _ = dw.evolve_local_dephasing_sse(
            N, gamma, dt, 320, n_xi, k_F=K_F, l_window=L_WINDOW, stride=4, chunk_size=1000, seed=200 + i
        )
        sse_n0_errs.append(np.asarray(dw.density(C)[:, L_WINDOW] - n[: len(ts_8), 0]))
        sse_frob_norms.append(np.linalg.norm(number_statistics(C, D)["excess"], axis=(-2, -1)))
    m_8 = len(ts_8)

    data = {
        "ts_8": np.asarray(ts[:m_8]),
        "n_xi_list": np.asarray(n_xi_list),
        "sse_n0_errs": np.stack(sse_n0_errs),
        "sse_frob_norms": np.stack(sse_frob_norms),
        "exact_spec_norm_8": spec_norm[:m_8],
        "exact_frob_norm_8": frob_norm[:m_8],
        "pi_map_t10": excess[-1],
    }
    metrics = {
        "figS3_wall_s": time.perf_counter() - t0,
        "figS3_exact_spec_norm_peak": float(np.max(spec_norm[:m_8])),
        "figS3_exact_spec_norm_t8": float(spec_norm[m_8 - 1]),
        "figS3_exact_frob_norm_peak": float(np.max(frob_norm[:m_8])),
        "figS3_pi_map_t10_min": float(np.min(excess[-1])),
        "figS3_sse_max_n0_err": float(np.max(np.abs(sse_n0_errs[-1]))),
    }
    return data, metrics


def compute_exact_fock_and_diffusive() -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute exact L=4 Fock Lindblad validation, boundary-driven diffusive NESS, and Keldysh G^K."""
    t0 = time.perf_counter()

    # (a) Ring of four sites: master equation in Fock space against the two- and four-point equations
    L = 4
    wire = dw.DephasingWireParams.local_dephasing_chain(L, gamma=1.5)
    C0 = dw.fermi_sea(L, k_F=math.pi / 2.0)
    space = ng.fock.FermionFock(L)
    sea = jnp.linalg.eigh(C0)[1][:, L // 2 :]
    psi0 = ng.fock.state_vector(ng.vqs.SlaterKet(sea.conj()), space)
    H, jumps = wire.lindblad_operators([qutip.fdestroy(L, j) for j in range(L)])
    exact = qutip.mesolve(
        H,
        qutip.Qobj(np.asarray(jnp.outer(psi0, psi0.conj())), dims=H.dims),
        0.1 * np.arange(41),
        jumps,
        options={"method": "vern9", "atol": 1e-14, "rtol": 1e-13},
    )
    fock_4 = [fock_non_gaussianity_diagnostics(jnp.asarray(rho.full()), space) for rho in exact.states]
    ts4, (C, G), _ = dw.evolve(
        wire, (C0, jnp.zeros((L,) * 4)), 0.005, 800, observe=lambda state: state, integrator="gl4", stride=20
    )
    err_C4 = np.max(np.abs(np.stack([d.two_pt for d in fock_4]) - C), axis=(-2, -1))
    err_G4 = np.max(np.abs(np.stack([d.cumulant for d in fock_4]) - G), axis=(-4, -3, -2, -1))

    # (b) Open wire between a source and a drain: current I(gamma, L) ~ 1 / (gamma L)
    Ls_diff = np.array([8, 12, 16, 24, 32, 48], dtype=np.int32)
    gammas_diff = np.array([0.0, 0.5, 1.0, 2.0, 4.0], dtype=np.float64)
    currents = np.zeros((len(gammas_diff), len(Ls_diff)))
    profiles = {}
    for (ig, gamma), (iL, L) in itertools.product(enumerate(gammas_diff), enumerate(Ls_diff.tolist())):
        wire = dw.DephasingWireParams.boundary_driven_chain(L, gamma=gamma)
        C = dw.solve_two_point_ness(wire)
        currents[ig, iL] = dw.bond_current(C, wire)[:-1].mean()
        if L == 24 and gamma in (0.0, 2.0):
            profiles[f"prof_L24_g{gamma:.0f}"] = np.asarray(dw.density(C))

    # (c) Norm of the connected four-point function in the steady state of the same wire
    g_cum_sweep = np.geomspace(0.05, 20.0, 18)
    Ls_cum = np.array([4, 6, 8], dtype=np.int32)
    g_ness_norms = np.zeros((len(Ls_cum), len(g_cum_sweep)))
    for (iL, L), (ig, gamma) in itertools.product(enumerate(Ls_cum.tolist()), enumerate(g_cum_sweep)):
        wire = dw.DephasingWireParams.boundary_driven_chain(L, gamma=gamma)
        G = dw.solve_four_point_cumulant_ness(wire, dw.solve_two_point_ness(wire), rtol=1.0e-10, atol=1.0e-11)
        g_ness_norms[iL, ig] = jnp.linalg.norm(G)

    # (d) Keldysh Green's function Im G^K_omega(0, 0) in the steady state of the infinite chain
    w_gk = np.linspace(-4.0, 4.0, 1000)
    keldysh = {f"gk_g{g}": np.asarray(dw.local_dephasing_keldysh_greens(w_gk, float(g), k_F=K_F).imag) for g in (0, 1, 4)}

    data = {
        "ts4": np.asarray(ts4),
        "S_rel4": np.stack([d.relative_entropy for d in fock_4]),
        "G_norm4": np.stack([jnp.linalg.norm(d.cumulant) for d in fock_4]),
        "err_C4": err_C4,
        "err_G4": err_G4,
        "Ls_diff": Ls_diff,
        "gammas_diff": gammas_diff,
        "currents": currents,
        "g_cum_sweep": g_cum_sweep,
        "Ls_cum": Ls_cum,
        "g_ness_norms": g_ness_norms,
        "w_gk": w_gk,
    }
    data |= profiles | keldysh
    metrics = {
        "ext_wall_s": time.perf_counter() - t0,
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
        # Stop the guide before the revival at t = N / v_m, which reaches the origin for rings near 400 sites.
        t_last = min(200.0, 0.95 * float(d2.get("n_relax", 400)) / V_MAX)
        t_env = np.linspace(40.0, t_last, 100)
        c_fin = float(dn15[np.searchsorted(ts_bc, t_last) - 1]) - 0.018 / t_last**2
        ax_c.plot(t_env, 1.0e5 * (c_fin + 0.018 / (t_env**2)), "--", color=plotting.GRAY, lw=0.9, label=r"$t^{-2}$")
        ax_c.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
        ax_c.set_xlim(40, 200)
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

        plotting.savefig(fig, HERE / "fig2_lindblad.pdf", webp=WEB_DIR / "repro_2004_fig2_lindblad.webp", close=True)

        # --- Figure 3: NESS_v2.pdf ---
        fig = plt.figure(figsize=(6.8, 6.4))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.34, wspace=0.30)
        ax_a = fig.add_subplot(gs[0, :])
        ax_b = fig.add_subplot(gs[1, 0])
        ax_c = fig.add_subplot(gs[1, 1])

        styles = [("x", plotting.TEAL), ("d", plotting.RUST), ("o", plotting.BLUE)]
        for (marker, color), N_val in zip(styles, d3["sizes"]):
            grid = d3[f"g_{N_val}"]
            ax_a.plot(grid, d3[f"f_full_{N_val}"], marker, color=color, ms=4.4, mfc="none", mew=0.9, label=rf"$N = {N_val}$")
            ax_a.plot(grid, d3[f"f_half_{N_val}"], marker, color=color, ms=3.0, mfc="none", mew=0.6, alpha=0.55)
        ax_a.plot([], [], "s", color=plotting.GRAY, ms=4.4, mfc="none", mew=0.9, label=r"$t = N / v_m$")
        ax_a.plot([], [], "s", color=plotting.GRAY, ms=3.0, mfc="none", mew=0.6, alpha=0.55, label=r"$t = N / 2 v_m$ (stated)")
        ax_a.axvline(2.0, ls="--", color=plotting.INK, lw=0.8)
        ax_a.text(0.4, 0.215, "I", fontsize=9, fontweight="bold")
        ax_a.text(2.6, 0.215, "II", fontsize=9, fontweight="bold")
        ax_a.set_xlim(-2, 43)
        ax_a.set_ylim(-0.01, 0.235)
        ax_a.set_xlabel(r"Heater strength $\gamma / J$")
        ax_a.set_ylabel(r"Depleted fraction $f$")
        ax_a.legend(loc="upper left", bbox_to_anchor=(0.13, 1.0), fontsize=7.5, ncol=2, columnspacing=0.8, handletextpad=0.3)
        ax_a.set_title(r"(a) Anti-Zeno (I) to Zeno (II) crossover in Fermi-pocket depletion")

        ax_ins = ax_a.inset_axes([0.50, 0.44, 0.48, 0.52])
        ax_ins.set_facecolor("white")
        ks_pi = d3["ks_inset"] / math.pi
        ax_ins.plot(ks_pi, d3["nk0_inset"], "--", color=plotting.BLUE, lw=0.9, label=r"$t = 0$")
        ax_ins.plot(ks_pi, d3["nk_half_inset"], "-", color=plotting.GOLD, lw=1.0, label=r"$t = N / 2 v_m$")
        ax_ins.plot(ks_pi, d3["nk_full_inset"], "-", color=plotting.RUST, lw=1.1, label=r"$t = N / v_m$")
        ax_ins.fill_between(ks_pi, d3["nk_full_inset"], d3["nk0_inset"], color=plotting.GRAY, alpha=0.3)
        ax_ins.set_xlim(-1.0, 1.0)
        ax_ins.set_ylim(0.0, 1.08)
        ax_ins.set_xlabel(r"$k / \pi$", fontsize=7.5, labelpad=1)
        ax_ins.set_ylabel(r"$n_k$", fontsize=7.5, labelpad=1)
        ax_ins.tick_params(labelsize=7)
        ax_ins.legend(loc="center left", fontsize=6.8, handlelength=1.1)

        # (b) n0_inf(gamma) analytical vs QME
        ax_b.plot(d3["g_dense"], d3["n0_an_dense"], "-", color=plotting.INK, lw=1.2, label="Analytical (Eq. S18)")
        N_ref = int(d3["n0_ref_size"])
        ax_b.plot(d3[f"g_{N_ref}"], d3[f"n0_{N_ref}"], "d", color=plotting.TEAL, ms=3.8, mfc="white", mew=0.9, label=rf"QME ($N={N_ref}$)")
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

        plotting.savefig(fig, HERE / "fig3_ness.pdf", webp=WEB_DIR / "repro_2004_fig3_ness.webp", close=True)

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

        plotting.savefig(fig, HERE / "fig5_sse.pdf", webp=WEB_DIR / "repro_2004_fig5_sse.webp", close=True)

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

        plotting.savefig(fig, HERE / "figS3_ngmap.pdf", webp=WEB_DIR / "repro_2004_figS3_ngmap.webp", close=True)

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

        plotting.savefig(
            fig,
            HERE / "fig_exact_fock_and_diffusive.pdf",
            webp=WEB_DIR / "repro_2004_exact_fock_and_diffusive.webp",
            close=True,
        )


def _export_csv(d3: dict, d5: dict, dext: dict) -> None:
    """Export compact CSV summary tables for reproducible inspection."""
    rows = []
    for N_val in d3["sizes"]:
        grid = d3[f"g_{N_val}"]
        n0_an = np.asarray(dw.steady_density(0, grid, k_F=K_F))
        rows += [
            [
                int(N_val),
                f"{g:.4f}",
                f"{d3[f'f_half_{N_val}'][i]:.6f}",
                f"{d3[f'f_full_{N_val}'][i]:.6f}",
                f"{d3[f'n0_{N_val}'][i]:.6f}",
                f"{n0_an[i]:.6f}",
            ]
            for i, g in enumerate(grid)
        ]
    write_rows(
        HERE / "ness_crossover_2004_07797.csv",
        rows,
        ["N", "gamma", "f_at_N_over_2vm", "f_at_N_over_vm", "n0_QME", "n0_analytic"],
    )

    rows = [
        [
            f"{d5['gammas_cd'][i]:.4f}",
            f"{d5['delta_lr_ness'][i]:.6f}",
            f"{d5['delta_lr_se'][i]:.6f}",
            f"{d5['delta_diff_ness'][i]:.6f}",
            f"{d5['delta_diff_se'][i]:.6f}",
        ]
        for i in range(len(d5["gammas_cd"]))
    ]
    write_rows(
        HERE / "sse_zeno_2004_07797.csv",
        rows,
        ["gamma", "Delta_LR", "Delta_LR_se", "Delta_diff", "Delta_diff_se"],
    )

    rows = []
    for ig, g in enumerate(dext["gammas_diff"]):
        for iL, L_val in enumerate(dext["Ls_diff"]):
            I_val = float(dext["currents"][ig, iL])
            rows.append([f"{g:.4f}", int(L_val), f"{I_val:.8f}", f"{I_val * int(L_val):.8f}"])
    write_rows(HERE / "diffusive_wire_ness.csv", rows, ["gamma", "L", "current_I", "I_times_L"])


def _run_suite(cfg: DephasingSuiteConfig, run: Run) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = {
        "fig2": "fig2_lindblad",
        "fig3": "fig3_ness",
        "fig5": "fig5_sse",
        "figS3": "figS3_ngmap",
        "ext": "fig_exact_fock_and_diffusive",
    }
    kernels = {
        "fig2": lambda: compute_fig2_lindblad(cfg.n_relax),
        "fig3": lambda: compute_fig3_ness(cfg.crossover_sizes),
        "fig5": lambda: compute_fig5_sse(cfg.n_sse_traj, cfg.n_sse_sweep_traj),
        "figS3": lambda: compute_figS3_ngmap(cfg.n_sse_ngmap_max),
        "ext": compute_exact_fock_and_diffusive,
    }
    if unknown := set(cfg.stages) - set(STAGES):
        raise ValueError(f"unknown stages {sorted(unknown)}; choose from {STAGES}")
    metrics_path = DATA_DIR / "summary_metrics.json"
    saved = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics = {k: v for k, v in saved.items() if k.startswith(tuple(f"{stage}_" for stage in STAGES))}
    data = {}

    with jax.enable_x64():
        for stage in STAGES:
            path = DATA_DIR / f"{files[stage]}.nc"
            if cfg.plot_only or stage not in cfg.stages:
                data[stage] = read_arrays(path, as_dict=True)
                continue
            print(f"[2004.07797] Computing {stage}...", flush=True)
            data[stage], stage_metrics = kernels[stage]()
            write_arrays(path, data[stage], _stage_dims(stage, data[stage]))
            prefix = stage + "_"
            metrics = {k: v for k, v in metrics.items() if not k.startswith(prefix)} | stage_metrics
            metrics |= {
                f"{stage}_peak_rss_mb": peak_rss_bytes() / 2**20,
                f"{stage}_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1,
                "backend": jax.default_backend(),
                "precision": "float64",
            }
            metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print("  " + ", ".join(f"{k}={v:.6g}" for k, v in stage_metrics.items()), flush=True)

        _export_csv(data["fig3"], data["fig5"], data["ext"])
        plot_all(*(data[stage] for stage in STAGES))
        run.save_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})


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
