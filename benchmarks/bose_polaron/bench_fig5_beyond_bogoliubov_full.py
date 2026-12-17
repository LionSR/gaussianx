"""Reproduce 2306.09075 Figs. 1–8 & verify zero-density H_1 (+) H_2 tangent equivalence (paper_coverage.md §5).

Side-by-side comparison on the EXACT same continuum spherical-wave momentum quadrature basis
and finite-range V_IB / V_BB Hamiltonian (`vargaussx.models.bose_polaron.BeyondBogoliubovBosePolaron`):
  (i)   Coherent-state (mean-field Gross–Pitaevskii, CS1),
  (ii)  Correlated Gaussian state (displaced + squeezed BosonGaussian, polaron & cluster branches),
  (iii) 0/1/2-excitation correlated superposition (Chevy-2 / truncated-Fock + coherent shift, DE),
plus the exact zero-density `T_0 M_Gaussian = H_1 (+) H_2` tangent-vs-ED survival amplitude theorem.

CLI usage:
  Fast local test:
    PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/bose_polaron/bench_fig5_beyond_bogoliubov_full.py --n-grid 24
  Cluster full-scale run (tqog01):
    PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/bose_polaron/bench_fig5_beyond_bogoliubov_full.py --n-grid 64
  Re-plot from CSVs:
    PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/bose_polaron/bench_fig5_beyond_bogoliubov_full.py --plot-only
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np

from vargaussx import plotting
from vargaussx.models import bose_polaron as bp
from vargaussx.operator import BosePolaronRecoil


DEFAULT_OUTDIR = Path(__file__).resolve().parent
TEAL = "#1F7A6B"


def _build_inv_a_grid(n_grid: int) -> np.ndarray:
    """Graded inverse scattering length grid `L_g / a_IB` dense around instability & unitarity."""
    if n_grid >= 48:
        left = np.linspace(-0.45, -0.25, 7, endpoint=False)
        mid = np.linspace(-0.25, 0.05, 17, endpoint=False)
        right = np.linspace(0.05, 0.40, 11)
    else:
        left = np.linspace(-0.45, -0.25, 5, endpoint=False)
        mid = np.linspace(-0.25, 0.05, 13, endpoint=False)
        right = np.linspace(0.05, 0.40, 8)
    grid = np.concatenate([left, mid, right])
    # Guarantee exact unitarity a_IB^{-1} = 0.0 is present:
    if np.min(np.abs(grid)) > 1e-12:
        grid = np.sort(np.append(grid, 0.0))
    return grid


def _sweep_regime(
    label: str,
    M_over_m: float,
    a_B: float,
    inv_a_grid: np.ndarray,
    *,
    n0: float = 1e-5,
    L_g: float = 1.0,
    L_U: float = 2.3,
    n_grid: int = 24,
    l_max: int = 3,
    track_cluster_branch: bool = False,
) -> list[dict[str, float | str]]:
    """Run warm-started CS1, GS (polaron + optional cluster branch), and DE sweep across `inv_a_grid`."""
    t0 = time.perf_counter()
    n_pts = inv_a_grid.size
    kn = (6.0 * (math.pi**2) * n0) ** (1.0 / 3.0)
    En = 0.5 * kn * kn
    n0_13 = n0 ** (1.0 / 3.0)

    # Share a single momentum + radial quadrature grid across the whole sweep for exact consistency:
    ref_mod = bp.BeyondBogoliubovBosePolaron.create(
        M_over_m, 0.0, n0, a_B, L_g=L_g, L_U=L_U, n_grid=n_grid, l_max=l_max
    )
    shared_k_grid = ref_mod.grid
    shared_r_grid = ref_mod.r_grid

    cs_list = []
    gs_pol_list = []
    de_list = []

    prev_cs_phi = None
    prev_gs_pol = None
    prev_de_vec = None
    gs_max_it = 450 if n_grid <= 32 else 550

    for inv_a in inv_a_grid:
        mod = bp.BeyondBogoliubovBosePolaron.create(
            M_over_m,
            float(inv_a),
            n0,
            a_B,
            L_g=L_g,
            L_U=L_U,
            n_grid=n_grid,
            l_max=l_max,
            grid=shared_k_grid,
            r_grid=shared_r_grid,
        )
        cs = mod.solve_coherent(mode="CS1", init_phi=prev_cs_phi)
        prev_cs_phi = cs["phi"]

        de = mod.solve_double_excitation(init_vec=prev_de_vec, max_iter=110, tol=1e-9)
        prev_de_vec = de["vec"]

        gs = mod.solve_gaussian(init=prev_gs_pol, branch="polaron", max_iter=gs_max_it, tol=1e-7)
        prev_gs_pol = gs["state"]

        cs_list.append(cs)
        de_list.append(de)
        gs_pol_list.append(gs)

    # Optional backward cluster branch sweep starting from unitarity cluster minimum:
    gs_clu_E = np.full(n_pts, np.nan, dtype=np.float64)
    gs_clu_Z = np.full(n_pts, np.nan, dtype=np.float64)
    gs_clu_Nex = np.full(n_pts, np.nan, dtype=np.float64)
    gs_clu_dN = np.full(n_pts, np.nan, dtype=np.float64)
    if track_cluster_branch:
        # Locate jump index on forward polaron sweep:
        e_pol_abs = np.array([abs(g["E"]) for g in gs_pol_list], dtype=np.float64)
        ratios = e_pol_abs[1:] / np.maximum(e_pol_abs[:-1], 1e-30)
        jump_i = int(np.argmax(ratios)) if np.max(ratios) > 5.0 else -1
        idx_start = (jump_i + 1) if jump_i >= 0 else int(np.argmin(np.abs(inv_a_grid)))
        seed_clu = gs_pol_list[idx_start]["state"] if gs_pol_list[idx_start]["N_ex"] > 5.0 else None
        for idx in range(idx_start, -1, -1):
            mod = bp.BeyondBogoliubovBosePolaron.create(
                M_over_m,
                float(inv_a_grid[idx]),
                n0,
                a_B,
                L_g=L_g,
                L_U=L_U,
                n_grid=n_grid,
                l_max=l_max,
                grid=shared_k_grid,
                r_grid=shared_r_grid,
            )
            res_c = mod.solve_gaussian(init=seed_clu, branch="cluster", max_iter=gs_max_it, tol=1e-7)
            seed_clu = res_c["state"]
            if res_c["N_ex"] <= 4.0:
                break
            # Record cluster branch in the metastable coexistence window (before the instability jump)
            # whenever the cluster lies strictly below the metastable polaron branch:
            if idx <= jump_i and res_c["E"] < gs_pol_list[idx]["E"] * 1.02:
                gs_clu_E[idx] = res_c["E"]
                gs_clu_Z[idx] = res_c["Z"]
                gs_clu_Nex[idx] = res_c["N_ex"]
                gs_clu_dN[idx] = res_c["Delta_N"]
            elif idx == jump_i + 1:
                gs_clu_E[idx] = res_c["E"]
                gs_clu_Z[idx] = res_c["Z"]
                gs_clu_Nex[idx] = res_c["N_ex"]
                gs_clu_dN[idx] = res_c["Delta_N"]
            elif idx <= jump_i:
                break

    rows: list[dict[str, float | str]] = []
    for i, inv_a in enumerate(inv_a_grid):
        rows.append(
            {
                "regime": label,
                "M_over_m": M_over_m,
                "a_B_Lg": a_B,
                "a_B_n13": a_B * n0_13,
                "n0_Lg3": n0,
                "inv_a_Lg": float(inv_a),
                "inv_a_n13": float(inv_a) / n0_13,
                "E_CS_En": cs_list[i]["E"] / En,
                "E_GS_En": gs_pol_list[i]["E"] / En,
                "E_GS_clu_En": float(gs_clu_E[i] / En) if np.isfinite(gs_clu_E[i]) else float("nan"),
                "E_DE_En": de_list[i]["E"] / En,
                "E_CS_M": cs_list[i]["E"] * M_over_m,
                "E_GS_M": gs_pol_list[i]["E"] * M_over_m,
                "E_GS_clu_M": float(gs_clu_E[i] * M_over_m) if np.isfinite(gs_clu_E[i]) else float("nan"),
                "E_DE_M": de_list[i]["E"] * M_over_m,
                "Z_CS": cs_list[i]["Z"],
                "Z_GS": gs_pol_list[i]["Z"],
                "Z_DE": de_list[i]["Z"],
                "N_ex_CS": cs_list[i]["N_ex"],
                "N_ex_GS": gs_pol_list[i]["N_ex"],
                "N_ex_DE": de_list[i]["N_ex"],
                "Delta_N_CS": cs_list[i]["Delta_N"],
                "Delta_N_GS": gs_pol_list[i]["Delta_N"],
                "Delta_N_GS_clu": float(gs_clu_dN[i]) if np.isfinite(gs_clu_dN[i]) else float("nan"),
                "Delta_N_DE": de_list[i]["Delta_N"],
            }
        )

    dt = time.perf_counter() - t0
    idx0 = int(np.argmin(np.abs(inv_a_grid)))
    print(
        f"  [{label:18s}] {n_pts} pts in {dt:5.2f}s | unitarity E/E_n: "
        f"CS={rows[idx0]['E_CS_En']:+.3f}, GS={rows[idx0]['E_GS_En']:+.3f}, DE={rows[idx0]['E_DE_En']:+.3f}"
    )
    return rows


def _eval_smooth_profiles(
    mod: bp.BeyondBogoliubovBosePolaron,
    r_eval: np.ndarray,
    cs: dict,
    gs: dict,
    de: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate smooth radial bath densities `rho(r)` and `dN/dR` on arbitrary `r_eval` from solved states."""
    kr = np.outer(r_eval, mod.k)
    sinc_env = np.sinc(np.outer(r_eval, mod.w) / (2.0 * math.pi))
    jl = bp._sph_bessel_j(mod.l_max, kr)
    T_ev = jl * (np.sqrt(2.0 * mod.w / math.pi) * mod.k)[None, None, :] * sinc_env[None, :, :]
    T_phi = T_ev[0] / math.sqrt(4.0 * math.pi)
    sn0 = math.sqrt(mod.n0)

    # Coherent state:
    phi_cs_r = T_phi @ cs["phi"]
    rho_cs = (sn0 + phi_cs_r) ** 2

    # Gaussian state:
    phi_gs_r = T_phi @ gs["phi"]
    TG = np.matmul(T_ev, gs["G"])
    g_diag = np.sum(TG * T_ev, axis=2)  # (L+1, Nr_eval)
    fluct_gs = np.sum((mod.mult[:, None] / (4.0 * math.pi)) * g_diag, axis=0)
    rho_gs = (sn0 + phi_gs_r) ** 2 + fluct_gs

    # Double-excitation state:
    mean_k = float(de["b0"]) * de["b1"] + math.sqrt(2.0) * (de["a2"][0] @ de["b1"])
    mean_r = T_phi @ mean_k
    beta_r = T_phi @ de["b1"]
    a2_sq = np.matmul(de["a2"], de["a2"])
    Ta2 = np.matmul(T_ev, a2_sq)
    diag_2b = np.sum(Ta2 * T_ev, axis=(0, 2)) / (2.0 * math.pi)
    rho_de = mod.n0 + 2.0 * sn0 * mean_r + beta_r * beta_r + diag_2b

    fac = 4.0 * math.pi * (r_eval**2)
    return (
        rho_cs,
        rho_gs,
        rho_de,
        fac * (rho_cs - mod.n0),
        fac * (rho_gs - mod.n0),
        fac * (rho_de - mod.n0),
    )


def _compute_radial_profiles(
    *,
    n0: float = 1e-5,
    L_g: float = 1.0,
    L_U: float = 2.3,
    n_grid: int = 24,
    l_max: int = 3,
) -> list[dict[str, float | str]]:
    """Compute radial bath density profiles `rho(r)/n0` and `dN/dR` at unitarity for CS, GS, and DE."""
    M_lics = 6.0 / 133.0
    r_eval = np.geomspace(0.04 * L_g, 130.0 * L_g, 140)
    rows: list[dict[str, float | str]] = []
    configs = [
        ("crossover_aB2.7", M_lics, 0.0, 2.7, L_U, "polaron"),
        ("cluster_aB1.5", M_lics, 0.0, 1.5, L_U, "cluster"),
        ("heavy_Minf", float("inf"), 0.0, 1.0, 1.0, "polaron"),
    ]
    for label, M_over_m, inv_a, a_B, lu_val, branch in configs:
        mod = bp.BeyondBogoliubovBosePolaron.create(
            M_over_m, inv_a, n0, a_B, L_g=L_g, L_U=lu_val, n_grid=n_grid, l_max=l_max
        )
        cs = mod.solve_coherent(mode="CS1")
        gs = mod.solve_gaussian(branch=branch, max_iter=550, tol=1e-7)
        de = mod.solve_double_excitation(max_iter=120, tol=1e-9)
        rho_cs, rho_gs, rho_de, dN_cs, dN_gs, dN_de = _eval_smooth_profiles(mod, r_eval, cs, gs, de)
        print(
            f"  [profile {label:15s}] rho(0)/n0: CS={rho_cs[0]/n0:8.1f}, "
            f"GS={rho_gs[0]/n0:10.1f}, DE={rho_de[0]/n0:8.1f} | "
            f"Delta N: CS={cs['Delta_N']:.2f}, GS={gs['Delta_N']:.2f}, DE={de['Delta_N']:.2f}"
        )
        for idx_r in range(r_eval.size):
            rows.append(
                {
                    "profile": label,
                    "r_Lg": float(r_eval[idx_r] / L_g),
                    "rho_n0_CS": float(rho_cs[idx_r] / n0),
                    "rho_n0_GS": float(rho_gs[idx_r] / n0),
                    "rho_n0_DE": float(rho_de[idx_r] / n0),
                    "dNdR_CS": float(dN_cs[idx_r]),
                    "dNdR_GS": float(dN_gs[idx_r]),
                    "dNdR_DE": float(dN_de[idx_r]),
                }
            )
    return rows


def _run_zero_density_tangent_check() -> tuple[dict, list[dict[str, float]]]:
    """Run exact zero-density `T_0 M_Gaussian = H_1 (+) H_2` survival-amplitude verification (paper_coverage.md §5)."""
    # 5-mode momentum basis with realistic light-impurity LLP recoil W_{kq} = (k · q) / M
    # and attractive s-wave scattering V_{kq} supporting both bound and scattering states:
    k_vec = np.array([-1.35, -0.55, 0.15, 0.85, 1.55], dtype=np.float64)
    m_B = 1.0
    M_imp = 0.5
    mu_r = (m_B * M_imp) / (m_B + M_imp)
    omega = (k_vec**2) / (2.0 * mu_r) + 0.25
    u_sw = np.exp(-0.35 * k_vec**2)
    u_sw /= np.linalg.norm(u_sw)
    V_mat = -2.4 * np.outer(u_sw, u_sw) + 0.08 * np.diag(np.cos(k_vec))
    W_rec = np.outer(k_vec, k_vec) / M_imp
    H_vac = BosePolaronRecoil(
        omega=jnp.asarray(omega, dtype=jnp.float64),
        V=jnp.asarray(V_mat, dtype=jnp.float64),
        W=jnp.asarray(W_rec, dtype=jnp.float64),
    )

    times = np.linspace(0.0, 10.0, 161, dtype=np.float64)
    res = bp.verify_zero_density_tangent_equivalence(H_vac, times=times)
    print(
        f"  [zero-density H1+H2] dim(H1)={res['dim_H1']}, dim(H2)={res['dim_H2']}, "
        f"dim_tan(G)={res['dim_tan_gaussian']}, dim_tan(C)={res['dim_tan_coherent']}"
    )
    print(
        f"    freq_err={res['freq_err_gaussian']:.3e}, weight_err=({res['weight_err_g1']:.3e}, {res['weight_err_g2']:.3e}), "
        f"surv_err_G=(1b:{res['surv_err_g1']:.3e}, 2b:{res['surv_err_g2']:.3e}, mix:{res['surv_err_gmix']:.3e})"
    )
    print(
        f"    pair_weight: Gaussian={res['pair_weight_captured_gaussian']:.12f}, "
        f"Coherent={res['pair_weight_captured_coherent']:.12f} (surv_err_C2={res['surv_err_c2']:.3f})"
    )
    if res["max_gaussian_err"] >= 1e-11:
        raise RuntimeError(
            f"Zero-density tangent equivalence exceeded 1e-11: max_err={res['max_gaussian_err']:.3e}"
        )

    t_rows = []
    for i, t_val in enumerate(times):
        t_rows.append(
            {
                "t": float(t_val),
                "abs_ed_1": float(abs(res["surv_ed_1"][i])),
                "abs_g_1": float(abs(res["surv_g1"][i])),
                "abs_c_1": float(abs(res["surv_c1"][i])),
                "abs_ed_2": float(abs(res["surv_ed_2"][i])),
                "abs_g_2": float(abs(res["surv_g2"][i])),
                "abs_c_2": float(abs(res["surv_c2"][i])),
                "abs_ed_mix": float(abs(res["surv_ed_mix"][i])),
                "abs_g_mix": float(abs(res["surv_gmix"][i])),
                "abs_c_mix": float(abs(res["surv_cmix"][i])),
                "err_g_1": float(abs(res["surv_g1"][i] - res["surv_ed_1"][i])),
                "err_g_2": float(abs(res["surv_g2"][i] - res["surv_ed_2"][i])),
                "err_g_mix": float(abs(res["surv_gmix"][i] - res["surv_ed_mix"][i])),
                "err_c_2": float(abs(res["surv_c2"][i] - res["surv_ed_2"][i])),
                "err_c_mix": float(abs(res["surv_cmix"][i] - res["surv_ed_mix"][i])),
                "pair_weight_g": float(res["pair_weight_captured_gaussian"]),
                "pair_weight_c": float(res["pair_weight_captured_coherent"]),
                "max_gaussian_err": float(res["max_gaussian_err"]),
            }
        )
    return res, t_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _plot_figure(
    curve_rows: list[dict],
    prof_rows: list[dict],
    tan_rows: list[dict],
    out_pdf: Path,
) -> None:
    """Render 4-panel publication-grade PDF (`fig5_beyond_bogoliubov_full.pdf`)."""

    def _by_regime(name: str) -> dict[str, np.ndarray]:
        sub = [r for r in curve_rows if r["regime"] == name]
        keys = [
            "inv_a_n13",
            "inv_a_Lg",
            "E_CS_En",
            "E_GS_En",
            "E_GS_clu_En",
            "E_DE_En",
            "Z_CS",
            "Z_GS",
            "Z_DE",
            "N_ex_CS",
            "N_ex_GS",
            "N_ex_DE",
            "Delta_N_CS",
            "Delta_N_GS",
            "Delta_N_GS_clu",
            "Delta_N_DE",
        ]
        return {k: np.array([float(r[k]) for r in sub], dtype=np.float64) for k in keys}

    def _by_profile(name: str) -> dict[str, np.ndarray]:
        sub = [r for r in prof_rows if r["profile"] == name]
        keys = ["r_Lg", "rho_n0_CS", "rho_n0_GS", "rho_n0_DE", "dNdR_CS", "dNdR_GS", "dNdR_DE"]
        return {k: np.array([float(r[k]) for r in sub], dtype=np.float64) for k in keys}

    d_inst = _by_regime("LiCs_aB1.5")
    d_xover = _by_regime("LiCs_aB2.7")
    d_eqm = _by_regime("EqMass_aB1.5")

    p_xover = _by_profile("crossover_aB2.7")
    p_clu = _by_profile("cluster_aB1.5")

    t_arr = np.array([float(r["t"]) for r in tan_rows], dtype=np.float64)
    ed_1 = np.array([float(r["abs_ed_1"]) for r in tan_rows], dtype=np.float64)
    g_1 = np.array([float(r["abs_g_1"]) for r in tan_rows], dtype=np.float64)
    c_1 = np.array([float(r["abs_c_1"]) for r in tan_rows], dtype=np.float64)
    ed_2 = np.array([float(r["abs_ed_2"]) for r in tan_rows], dtype=np.float64)
    g_2 = np.array([float(r["abs_g_2"]) for r in tan_rows], dtype=np.float64)
    c_2 = np.array([float(r["abs_c_2"]) for r in tan_rows], dtype=np.float64)
    err_g1 = np.maximum(np.array([float(r["err_g_1"]) for r in tan_rows], dtype=np.float64), 1e-16)
    err_g2 = np.maximum(np.array([float(r["err_g_2"]) for r in tan_rows], dtype=np.float64), 1e-16)
    err_c2 = np.maximum(np.array([float(r["err_c_2"]) for r in tan_rows], dtype=np.float64), 1e-16)
    max_g_err = float(tan_rows[0]["max_gaussian_err"])

    with plotting.style():
        fig = plt.figure(figsize=(11.0, 8.4), constrained_layout=False)
        gs = GridSpec(2, 2, figure=fig, left=0.07, right=0.98, top=0.94, bottom=0.07, wspace=0.28, hspace=0.33)

        # ------------------------------------------------------------------
        # Panel (a): Polaron energy |E| / E_n (inverted log scale, 2306 Fig. 3 style!)
        #            Nested 1x2: (a1) Instability regime vs (a2) Crossover & mass control
        # ------------------------------------------------------------------
        gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], wspace=0.14)
        ax_a1 = fig.add_subplot(gs_a[0, 0])
        ax_a2 = fig.add_subplot(gs_a[0, 1], sharey=ax_a1)

        # Detect discontinuous jump index in GS instability curve:
        x_i = d_inst["inv_a_n13"]
        e_gs_i = np.abs(d_inst["E_GS_En"])
        jump_ratios = e_gs_i[1:] / np.maximum(e_gs_i[:-1], 1e-30)
        j_idx = int(np.argmax(jump_ratios)) if np.max(jump_ratios) > 5.0 else -1

        ax_a1.plot(x_i, np.abs(d_inst["E_CS_En"]), color=plotting.INK, ls="--", lw=1.25, label="CS (GPE)")
        ax_a1.plot(x_i, np.abs(d_inst["E_DE_En"]), color=plotting.BLUE, ls="-.", lw=1.45, label="DE (0/1/2)")
        if j_idx >= 0:
            ax_a1.plot(x_i[: j_idx + 1], e_gs_i[: j_idx + 1], color=plotting.RUST, ls="-", lw=1.7, label="GS (polaron)")
            ax_a1.plot(x_i[j_idx + 1 :], e_gs_i[j_idx + 1 :], color=plotting.RUST, ls="-", lw=1.7)
            ax_a1.plot(
                [x_i[j_idx], x_i[j_idx + 1]],
                [e_gs_i[j_idx], e_gs_i[j_idx + 1]],
                color=plotting.RUST,
                ls=":",
                lw=1.3,
            )
            ax_a1.scatter(
                [x_i[j_idx], x_i[j_idx + 1]],
                [e_gs_i[j_idx], e_gs_i[j_idx + 1]],
                color=plotting.RUST,
                s=22,
                zorder=6,
            )
        else:
            ax_a1.plot(x_i, e_gs_i, color=plotting.RUST, ls="-", lw=1.7, label="GS")

        clu_mask = np.isfinite(d_inst["E_GS_clu_En"])
        if np.any(clu_mask):
            ax_a1.plot(
                x_i[clu_mask],
                np.abs(d_inst["E_GS_clu_En"][clu_mask]),
                color=plotting.RUST,
                ls="--",
                lw=1.15,
                alpha=0.85,
                label="GS (cluster)",
            )

        ax_a1.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.7, alpha=0.6)
        ax_a1.set_yscale("log")
        ax_a1.set_ylim(3e5, 6e-2)  # Inverted log scale so deeper binding goes downward (2306 Fig. 3!)
        ax_a1.set_xlim(-21.0, 18.5)
        ax_a1.set_xlabel(r"$(a_{IB} n_0^{1/3})^{-1}$")
        ax_a1.set_ylabel(r"$-E / E_n$")
        ax_a1.set_title(r"(a) Instability ($a_B n_0^{1/3}=0.032$)", fontsize=9.0, loc="left")
        ax_a1.legend(loc="lower left", fontsize=6.6, handlelength=1.4)

        # (a2) Crossover regime (stronger a_B=2.7) + equal-mass M/m=1.0 control (a_B=1.5):
        x_x = d_xover["inv_a_n13"]
        ax_a2.plot(x_x, np.abs(d_xover["E_CS_En"]), color=plotting.INK, ls="--", lw=1.2, label="CS")
        ax_a2.plot(x_x, np.abs(d_xover["E_DE_En"]), color=plotting.BLUE, ls="-.", lw=1.45, label="DE")
        ax_a2.plot(x_x, np.abs(d_xover["E_GS_En"]), color=plotting.RUST, ls="-", lw=1.65, label="GS ($a_B=2.7$)")
        ax_a2.plot(
            d_eqm["inv_a_n13"],
            np.abs(d_eqm["E_GS_En"]),
            color=TEAL,
            ls="-",
            lw=1.3,
            alpha=0.9,
            label="GS ($M/m=1$)",
        )
        ax_a2.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.7, alpha=0.6)
        ax_a2.set_xlim(-21.0, 18.5)
        ax_a2.set_xlabel(r"$(a_{IB} n_0^{1/3})^{-1}$")
        ax_a2.set_title(r"Crossover ($a_B n_0^{1/3}=0.058$, $M/m=1$)", fontsize=8.4, loc="left")
        plt.setp(ax_a2.get_yticklabels(), visible=False)
        ax_a2.legend(loc="lower left", fontsize=6.5, handlelength=1.35)

        # ------------------------------------------------------------------
        # Panel (b): Quasiparticle residue Z (top) & excess boson number Delta N (bottom)
        # ------------------------------------------------------------------
        gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.14)
        ax_b1 = fig.add_subplot(gs_b[0, 0])
        ax_b2 = fig.add_subplot(gs_b[1, 0], sharex=ax_b1)

        # Top: Z across instability (a_B=1.5) vs crossover (a_B=2.7):
        ax_b1.plot(x_i, d_inst["Z_CS"], color=plotting.INK, ls="--", lw=1.1, label=r"CS ($a_B=1.5$)")
        ax_b1.plot(x_i, d_inst["Z_DE"], color=plotting.BLUE, ls="-.", lw=1.35, label=r"DE ($a_B=1.5$)")
        if j_idx >= 0:
            ax_b1.plot(x_i[: j_idx + 1], d_inst["Z_GS"][: j_idx + 1], color=plotting.RUST, ls="-", lw=1.6, label=r"GS ($a_B=1.5$, jump)")
            ax_b1.plot(x_i[j_idx + 1 :], d_inst["Z_GS"][j_idx + 1 :], color=plotting.RUST, ls="-", lw=1.6)
            ax_b1.plot([x_i[j_idx], x_i[j_idx + 1]], [d_inst["Z_GS"][j_idx], d_inst["Z_GS"][j_idx + 1]], color=plotting.RUST, ls=":", lw=1.2)
        else:
            ax_b1.plot(x_i, d_inst["Z_GS"], color=plotting.RUST, ls="-", lw=1.6, label=r"GS ($a_B=1.5$)")
        ax_b1.plot(x_x, d_xover["Z_GS"], color=TEAL, ls="-", lw=1.35, label=r"GS ($a_B=2.7$, smooth)")
        ax_b1.plot(x_x, d_xover["Z_DE"], color=plotting.BLUE, ls=":", lw=1.15, alpha=0.85, label=r"DE ($a_B=2.7$)")
        ax_b1.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.7, alpha=0.6)
        ax_b1.set_ylim(-0.04, 1.05)
        ax_b1.set_xlim(-21.0, 18.5)
        ax_b1.set_ylabel(r"Residue $Z$")
        ax_b1.set_title(r"(b) Quasiparticle residue $Z$ and excess bosons $\Delta N$", fontsize=9.2, loc="left")
        plt.setp(ax_b1.get_xticklabels(), visible=False)
        ax_b1.legend(loc="upper right", fontsize=6.6, ncol=2, columnspacing=0.9, handlelength=1.4)

        # Bottom: Excess bath boson number Delta N (log scale):
        ax_b2.plot(x_i, np.maximum(d_inst["Delta_N_CS"], 1e-3), color=plotting.INK, ls="--", lw=1.1, label="CS")
        ax_b2.plot(x_i, np.maximum(d_inst["Delta_N_DE"], 1e-3), color=plotting.BLUE, ls="-.", lw=1.35, label="DE")
        if j_idx >= 0:
            ax_b2.plot(x_i[: j_idx + 1], np.maximum(d_inst["Delta_N_GS"][: j_idx + 1], 1e-3), color=plotting.RUST, ls="-", lw=1.6)
            ax_b2.plot(x_i[j_idx + 1 :], np.maximum(d_inst["Delta_N_GS"][j_idx + 1 :], 1e-3), color=plotting.RUST, ls="-", lw=1.6)
            ax_b2.plot(
                [x_i[j_idx], x_i[j_idx + 1]],
                [max(d_inst["Delta_N_GS"][j_idx], 1e-3), max(d_inst["Delta_N_GS"][j_idx + 1], 1e-3)],
                color=plotting.RUST,
                ls=":",
                lw=1.2,
            )
        else:
            ax_b2.plot(x_i, np.maximum(d_inst["Delta_N_GS"], 1e-3), color=plotting.RUST, ls="-", lw=1.6)
        ax_b2.plot(x_x, np.maximum(d_xover["Delta_N_GS"], 1e-3), color=TEAL, ls="-", lw=1.35)
        ax_b2.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.7, alpha=0.6)
        ax_b2.set_yscale("log")
        ax_b2.set_ylim(0.5, 1.5e3)
        ax_b2.set_xlabel(r"$(a_{IB} n_0^{1/3})^{-1}$")
        ax_b2.set_ylabel(r"Excess $\Delta N$")

        # ------------------------------------------------------------------
        # Panel (c): Radial bath density profile rho(r)/n0 at unitarity (a_IB^{-1} = 0)
        # ------------------------------------------------------------------
        ax_c = fig.add_subplot(gs[1, 0])
        r_x = p_xover["r_Lg"]
        r_c = p_clu["r_Lg"]
        ax_c.plot(r_c, p_clu["rho_n0_GS"], color=plotting.RUST, ls="-", lw=1.7, label=r"GS cluster ($a_B=1.5$)")
        ax_c.plot(r_c, p_clu["rho_n0_DE"], color=plotting.BLUE, ls="-.", lw=1.45, label=r"DE trimer ($a_B=1.5$)")
        ax_c.plot(r_c, p_clu["rho_n0_CS"], color=plotting.INK, ls="--", lw=1.15, label=r"CS GPE ($a_B=1.5$)")
        ax_c.plot(r_x, p_xover["rho_n0_GS"], color=TEAL, ls="-", lw=1.4, label=r"GS crossover ($a_B=2.7$)")
        ax_c.plot(r_x, p_xover["rho_n0_DE"], color=plotting.BLUE, ls=":", lw=1.25, label=r"DE crossover ($a_B=2.7$)")
        ax_c.axhline(1.0, color=plotting.GRAY, ls=":", lw=0.75)
        ax_c.set_xscale("log")
        ax_c.set_yscale("log")
        ax_c.set_xlim(4e-2, 1.5e2)
        ax_c.set_ylim(0.6, 5e6)
        ax_c.set_xlabel(r"Distance from impurity $r / L_g$")
        ax_c.set_ylabel(r"Bath density $\rho(r) / n_0$")
        ax_c.set_title(r"(c) Radial bath density profile at unitarity ($a_{IB}^{-1} = 0$)", fontsize=9.2, loc="left")
        ax_c.legend(loc="upper right", fontsize=7.0, handlelength=1.5)

        # ------------------------------------------------------------------
        # Panel (d): Exact zero-density H_1 (+) H_2 tangent-vs-ED equivalence (paper_coverage.md §5)
        # ------------------------------------------------------------------
        gs_d = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], height_ratios=[0.66, 0.34], hspace=0.14)
        ax_d1 = fig.add_subplot(gs_d[0, 0])
        ax_d2 = fig.add_subplot(gs_d[1, 0], sharex=ax_d1)

        # Top: |<s|exp(-it(H-E_0))|s>| for 1-boson |s1> and 2-boson pair |s2>:
        ax_d1.plot(t_arr, ed_1, color=plotting.INK, ls="-", lw=1.35, label=r"ED $|s_1\rangle \in \mathcal{H}_1$")
        ax_d1.plot(t_arr[::6], g_1[::6], color=plotting.BLUE, ls="none", marker="o", ms=3.2, label=r"Gauss $T_0\mathcal{M}$ ($|s_1\rangle$)")
        ax_d1.plot(t_arr[::10], c_1[::10], color=plotting.GRAY, ls="none", marker="x", ms=3.5, label=r"Coherent ($|s_1\rangle$)")
        ax_d1.plot(t_arr, ed_2, color=plotting.RUST, ls="-", lw=1.45, label=r"ED $|s_2\rangle \in \mathcal{H}_2$ (pair)")
        ax_d1.plot(t_arr[::6], g_2[::6], color=TEAL, ls="none", marker="^", ms=3.5, label=r"Gauss $T_0\mathcal{M}$ ($|s_2\rangle$)")
        ax_d1.plot(t_arr, c_2, color=plotting.GRAY, ls="--", lw=1.3, label=r"Coherent ($|s_2\rangle$: $0$ wt)")
        ax_d1.set_ylim(-0.08, 1.46)
        ax_d1.set_yticks([0.0, 0.5, 1.0])
        ax_d1.set_xlim(t_arr[0], t_arr[-1])
        ax_d1.set_ylabel(r"$|\langle s|e^{-it(H-E_0)}|s\rangle|$")
        exp_i = int(math.floor(math.log10(max(max_g_err, 1e-30))))
        mant = max_g_err / (10.0**exp_i)
        ax_d1.set_title(
            rf"(d) Zero-density $T_0\mathcal{{M}}=\mathcal{{H}}_1\oplus\mathcal{{H}}_2$ check (max err $= {mant:.1f}\times 10^{{{exp_i}}}$)",
            fontsize=8.8,
            loc="left",
        )
        plt.setp(ax_d1.get_xticklabels(), visible=False)
        ax_d1.legend(loc="upper center", fontsize=6.3, ncol=3, columnspacing=0.75, handlelength=1.25)

        # Bottom: Pointwise complex amplitude error |A_tan(t) - A_ED(t)| (log scale):
        ax_d2.semilogy(t_arr, err_g1, color=plotting.BLUE, lw=1.1, label=r"Gauss $|s_1\rangle$")
        ax_d2.semilogy(t_arr, err_g2, color=TEAL, lw=1.1, label=r"Gauss $|s_2\rangle$")
        ax_d2.semilogy(t_arr, err_c2, color=plotting.RUST, ls="--", lw=1.2, label=r"Coh $|s_2\rangle$ (missed)")
        ax_d2.axhline(1e-11, color=plotting.GRAY, ls=":", lw=0.75)
        ax_d2.set_ylim(1e-16, 4.0)
        ax_d2.set_yticks([1e-15, 1e-10, 1e-5, 1.0])
        ax_d2.set_xlabel(r"Time $t$")
        ax_d2.set_ylabel(r"$|\Delta A(t)|$")
        ax_d2.legend(loc="center right", fontsize=6.4, ncol=3, columnspacing=0.7, handlelength=1.2)

        plotting.savepdf(fig, out_pdf)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Beyond-Bogoliubov Bose polaron (2306.09075 Figs. 1–8) & zero-density tangent equivalence."
    )
    parser.add_argument("--n-grid", type=int, default=24, help="Radial momentum quadrature nodes (24 local, 64 cluster).")
    parser.add_argument("--l-max", type=int, default=3, help="Angular momentum cutoff l_max (default 3).")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR, help="Output directory for CSVs and PDF.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render PDF directly from existing CSV files.")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    curves_csv = outdir / "fig5_beyond_bogoliubov_curves.csv"
    profiles_csv = outdir / "fig5_beyond_bogoliubov_profiles.csv"
    tangent_csv = outdir / "fig5_zero_density_tangent.csv"
    out_pdf = outdir / "fig5_beyond_bogoliubov_full.pdf"

    t_start = time.perf_counter()
    if args.plot_only:
        curve_rows = _read_csv(curves_csv)
        prof_rows = _read_csv(profiles_csv)
        tan_rows = _read_csv(tangent_csv)
        _plot_figure(curve_rows, prof_rows, tan_rows, out_pdf)
        print(f"Re-rendered {out_pdf} from CSVs in {time.perf_counter() - t_start:.2f} s.")
        return

    with jax.enable_x64():
        print(f"=== Beyond-Bogoliubov Full Benchmark (n_grid={args.n_grid}, l_max={args.l_max}) ===")
        inv_a_grid = _build_inv_a_grid(args.n_grid)
        M_lics = 6.0 / 133.0

        # 1. Energy, Z, and Delta N sweeps across repulsion & mass ratio:
        rows_inst = _sweep_regime(
            "LiCs_aB1.5",
            M_lics,
            1.5,
            inv_a_grid,
            n_grid=args.n_grid,
            l_max=args.l_max,
            track_cluster_branch=True,
        )
        rows_xover = _sweep_regime(
            "LiCs_aB2.7",
            M_lics,
            2.7,
            inv_a_grid,
            n_grid=args.n_grid,
            l_max=args.l_max,
            track_cluster_branch=False,
        )
        rows_eqm = _sweep_regime(
            "EqMass_aB1.5",
            1.0,
            1.5,
            inv_a_grid,
            n_grid=args.n_grid,
            l_max=args.l_max,
            track_cluster_branch=False,
        )
        curve_rows = rows_inst + rows_xover + rows_eqm

        # 2. Radial density profiles at unitarity (a_IB^{-1} = 0):
        prof_rows = _compute_radial_profiles(n_grid=args.n_grid, l_max=args.l_max)

        # 3. Zero-density H_1 (+) H_2 tangent-vs-ED survival amplitude verification:
        _, tan_rows = _run_zero_density_tangent_check()

        # Save CSVs:
        _write_csv(curves_csv, curve_rows)
        _write_csv(profiles_csv, prof_rows)
        _write_csv(tangent_csv, tan_rows)

        # Render publication PDF:
        _plot_figure(curve_rows, prof_rows, tan_rows, out_pdf)

    print(f"Saved {out_pdf} + 3 CSVs in {time.perf_counter() - t_start:.2f} s total.")


if __name__ == "__main__":
    main()
