"""Reproduce all 4 numerical figures of Ashida, Shi, Banuls, Cirac & Demler (arXiv:1801.05825).

Outputs in `benchmarks/parity_impurity/`:
  - `fig_1801_1_aniso.pdf`, `fig_1801_1_aniso.csv`
  - `fig_1801_2_cloud.pdf` (from full L=200 `fig1_kondo_qpt.csv`)
  - `fig_1801_3_dy.pdf`, `fig_1801_3_dy.csv`
  - `fig_1801_4_trans.pdf`, `fig_1801_4_trans.csv`
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit

from gaussianx import plotting
from gaussianx.models import kondo_parity as kp

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Fig. 1: Anisotropic Kondo ground-state correlations + quench + 4 heatmaps
# ---------------------------------------------------------------------------


def run_fig1(L_gs: int = 80, L_rt: int = 63) -> dict:
    t0 = time.perf_counter()
    cases = [
        ("I", -0.50, 0.20, 0.05, 2),
        ("II", 0.50, 0.20, 0.05, 2),
        ("III", -1.85, 2.00, 0.025, 4),
    ]

    # (a) Ground-state correlations chi^z_l for l = 0..16
    H_ref = kp.folded_kondo_chain(L_gs, 1.0, 1.0)
    seed_fm, sx_gs = kp.kondo_singlet_seed(H_ref.h_bath, theta=0.05 * math.pi)
    seed_afm, _ = kp.kondo_singlet_seed(H_ref.h_bath, theta=0.24 * math.pi)
    gs_chiz = {}
    for name, j_par, j_perp, _, _ in cases:
        J_par, J_perp = 2.0 * math.pi * j_par, 2.0 * math.pi * j_perp
        H = kp.folded_kondo_chain(L_gs, J_perp, J_par, sigma_x_imp=sx_gs)
        dt_gs = 0.015 if max(abs(J_par), abs(J_perp)) > 6.0 else 0.05
        best_res, best_E = None, math.inf
        for cand in (seed_fm, seed_afm):
            res = kp.solve_parity_ground(H, cand, dt=dt_gs, tol=1e-7, max_steps=1200)
            ev = float(H.energy(res.state))
            if ev < best_E:
                best_E, best_res = ev, res
        sc = H.spin_correlations(best_res.state)
        gs_chiz[name] = np.asarray(kp.unfold_spin_correlations(sc.chi_z))[:17]
        print(f"[1801 Fig 1a {name}] E={best_E:.5f}, chi_z(0)={gs_chiz[name][0]:+.4f}, m={abs(float(H.impurity_sz(best_res.state))):.4f}")

    # (b, c) Quench dynamics to t = 50 from |up>|FS> on L_rt (t_ref ~ L_rt > 50)
    H_rt0 = kp.folded_kondo_chain(L_rt, 1.0, 1.0)
    state0, sx_rt = kp.kondo_fermi_sea_seed(H_rt0.h_bath)
    n_sites_map = min(60, L_rt + 1)

    def obs_rt(state, H, _init):
        sc = H.spin_correlations(state)
        chiz_phys = kp.unfold_spin_correlations(sc.chi_z)
        return H.impurity_mz(state), H.energy(state), chiz_phys[:n_sites_map]

    rt_mz = {}
    rt_maps = {}
    t_max = 50.0
    for name, j_par, j_perp, dt, stride in cases:
        H = kp.folded_kondo_chain(L_rt, 2.0 * math.pi * j_perp, 2.0 * math.pi * j_par, sigma_x_imp=sx_rt)
        n_steps = int(round(t_max / dt))
        _, (mz_j, en_j, map_j) = kp.evolve_parity_quench(H, state0, dt, n_steps, obs_rt, stride=stride)
        mz = np.asarray(mz_j)
        en = np.asarray(en_j)
        mp = np.asarray(map_j)
        ts = np.arange(len(mz)) * (dt * stride)
        rt_mz[name] = (ts, mz)
        rt_maps[name] = (ts, mp)
        print(f"[1801 Fig 1bc {name}] min_mz={mz.min():+.4f}, mz(50)={mz[-1]:+.4f}, max|dE|={np.max(np.abs(en - en[0])):.2e}")

    np.savez_compressed(
        HERE / "fig_1801_1_aniso.npz",
        sites_gs=np.arange(17),
        gs_I=gs_chiz["I"],
        gs_II=gs_chiz["II"],
        gs_III=gs_chiz["III"],
        t_I=rt_mz["I"][0],
        mz_I=rt_mz["I"][1],
        map_I=rt_maps["I"][1],
        t_II=rt_mz["II"][0],
        mz_II=rt_mz["II"][1],
        map_II=rt_maps["II"][1],
        t_III=rt_mz["III"][0],
        mz_III=rt_mz["III"][1],
        map_III=rt_maps["III"][1],
        L_gs=L_gs,
        L_rt=L_rt,
    )
    print(f"--> 1801 Fig 1 computed in {time.perf_counter() - t0:.1f}s")
    return {"gs": gs_chiz, "mz": rt_mz, "maps": rt_maps}


@plotting.style()
def plot_fig1() -> None:
    d = np.load(HERE / "fig_1801_1_aniso.npz")
    fig = Figure(figsize=(8.6, 7.6))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.08], hspace=0.30, wspace=0.24)

    # (a) Ground-state correlations + RG phase schematic inset
    ax_a = fig.add_subplot(gs[0, 0])
    sites = d["sites_gs"]
    ax_a.plot(sites, d["gs_I"], ":s", color=plotting.BLUE, ms=4.0, mfc="white", lw=0.95, label=r"I $(-0.5, 0.2)$ FM")
    ax_a.plot(sites, d["gs_II"], ":v", color=plotting.RUST, ms=4.2, mfc="white", lw=0.95, label=r"II $(0.5, 0.2)$ AFM")
    ax_a.plot(sites, d["gs_III"], ":o", color="#B87A14", ms=4.0, mfc="white", lw=0.95, label=r"III $(-1.85, 2.0)$ AFM")
    ax_a.axhline(0.0, color=plotting.GRAY, lw=0.6, ls="--")
    ax_a.set(xlim=(-0.6, 16.4), ylim=(-0.25, 0.11), xlabel="Lattice site $l$", ylabel=r"Correlation $\chi_l^z$", title=r"(a) Ground-state correlations ($L = 80$)")
    ax_a.legend(loc="lower right", fontsize=7.4)

    # (b) Quench magnetization + inset zoom on I
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot(d["t_I"], d["mz_I"], "-", color=plotting.BLUE, lw=1.3, label="I (FM)")
    ax_b.plot(d["t_II"], d["mz_II"], "-.", color=plotting.RUST, lw=1.25, label="II (AFM)")
    ax_b.plot(d["t_III"], d["mz_III"], "-", color="#B87A14", lw=0.95, label="III (easy-plane)")
    ax_b.axhline(0.0, color=plotting.GRAY, lw=0.6, ls="--")
    ax_b.set(xlim=(0.0, 50.0), ylim=(-0.24, 1.03), xlabel=r"Time $t\;[1/t_{\mathrm{h}}]$", ylabel=r"Magnetization $\langle\hat{\sigma}_{\mathrm{imp}}^z(t)\rangle$", title=r"(b) Impurity quench dynamics ($L = 63$)")
    ax_b.legend(loc="center right", bbox_to_anchor=(0.98, 0.38), fontsize=7.4)
    ins_b = ax_b.inset_axes([0.46, 0.54, 0.48, 0.34])
    m_i = (d["t_I"] >= 25.0) & (d["t_I"] <= 35.0)
    ins_b.plot(d["t_I"][m_i], d["mz_I"][m_i], "-", color=plotting.BLUE, lw=1.0)
    ins_b.set(xlim=(25.0, 35.0), xticks=[25, 30, 35])
    ins_b.tick_params(labelsize=6.8)
    ins_b.spines["top"].set_visible(True)
    ins_b.spines["right"].set_visible(True)

    # (c) 4 spatiotemporal correlation panels I, II, III, IV
    gs_c = gs[1, :].subgridspec(1, 4, wspace=0.06)
    sc = plotting.signed_colors()
    cmap = sc["cmap"]
    panel_specs = [
        ("I", d["t_I"], d["map_I"], 0.02),
        ("II", d["t_II"], d["map_II"], 0.02),
        ("III", d["t_III"], d["map_III"], 0.07),
        ("IV", d["t_III"], d["map_III"], 0.005),
    ]
    for i, (tag, ts, mp, vmax) in enumerate(panel_specs):
        ax = fig.add_subplot(gs_c[0, i])
        im = ax.imshow(
            mp,
            aspect="auto",
            origin="lower",
            extent=[0, mp.shape[1] - 1, ts[0], ts[-1]],
            cmap=cmap,
            vmin=-vmax,
            vmax=vmax,
        )
        ax.text(0.12, 0.90, tag, transform=ax.transAxes, fontsize=10, fontweight="bold", color=plotting.INK)
        ax.set_xlabel("Site $l$" if i == 1 else "")
        ax.set_xticks([0, 30, 60] if mp.shape[1] >= 60 else [0, 20, 40])
        if i == 0:
            ax.set_ylabel(r"(c) Time $t\;[1/t_{\mathrm{h}}]$")
        else:
            ax.set_yticklabels([])
        cax = ax.inset_axes([0.58, 0.14, 0.08, 0.28])
        cb = fig.colorbar(im, cax=cax)
        cb.set_ticks([-vmax, 0.0, vmax])
        cb.ax.tick_params(labelsize=6.5)

    plotting.savepdf(fig, HERE / "fig_1801_1_aniso.pdf")


# ---------------------------------------------------------------------------
# Fig. 2: Standalone Kondo cloud scaling from full L=200 fig1_kondo_qpt.csv
# ---------------------------------------------------------------------------


@plotting.style()
def plot_fig2() -> None:
    df = pd.read_csv(HERE / "fig1_kondo_qpt.csv")
    cloud = df[df["panel"] == "cloud"]
    j_vals = sorted(cloud["j_perp"].unique())

    fig = Figure(figsize=(8.8, 4.1))
    ax_a, ax_b = fig.subplots(1, 2)

    # Panel (a): xi_K(f) vs 1/j for f = 0.05, 0.08, 0.10 + inset integrated correlation
    f_specs = [(0.05, plotting.BLUE, "*"), (0.08, plotting.RUST, "o"), (0.10, plotting.INK, "s")]
    inv_j = np.array([1.0 / jv for jv in j_vals])
    xi_by_f = {f: [] for f, _, _ in f_specs}
    chi_by_j = {}
    for jv in j_vals:
        sub = cloud[np.isclose(cloud["j_perp"], jv)].sort_values("site")
        sites = sub["site"].to_numpy(dtype=int)
        chi_phys = sub["chi_l"].to_numpy()
        # Reconstruct folded weight: site 0 has weight 1, sites l>=1 have weight 2 (two sides of impurity)
        w = np.where(sites == 0, 1.0, 2.0)
        chi_folded = chi_phys * w
        chi_by_j[jv] = (sites, chi_phys, chi_folded)
        for f_val, _, _ in f_specs:
            xi_by_f[f_val].append(kp.extract_kondo_length(chi_folded, f=f_val))

    for f_val, col, mk in f_specs:
        xis = np.array(xi_by_f[f_val])
        ax_a.semilogy(inv_j, xis, mk, color=col, mfc="white", ms=5.5, label=rf"$f={f_val:g}$")
        coef = np.polyfit(inv_j, np.log(xis), 1)
        xg = np.linspace(1.85, 3.5, 60)
        ax_a.semilogy(xg, np.exp(np.polyval(coef, xg)), "--", color=col, lw=1.0)

    ax_a.set(
        xlim=(1.85, 3.50),
        ylim=(1.0, 36.0),
        xlabel=r"Inverse Kondo coupling $1/j$",
        ylabel=r"Kondo length $\xi_K$",
        title=r"(a) Screening length $\xi_K \propto e^{1/j}$ ($L = 200$)",
    )
    ax_a.legend(loc="upper left", fontsize=8.0)

    # Inset: residual integrated correlation 1 - Sigma(l)/Sigma_tot at j=0.30
    ins_a = ax_a.inset_axes([0.42, 0.14, 0.53, 0.44])
    s30, _, cf30 = chi_by_j[j_vals[0]]
    cum = np.cumsum(cf30)
    rem = 1.0 - cum / cum[-1]
    xi05 = xi_by_f[0.05][0]
    ins_a.plot(s30[:101], rem[:101], "-", color=plotting.BLUE, lw=1.15)
    ins_a.axhline(0.05, color=plotting.INK, ls="--", lw=0.7)
    ins_a.axvline(xi05, color=plotting.INK, ls="--", lw=0.7)
    ins_a.text(72, 0.08, r"$f=0.05$", fontsize=6.8)
    ins_a.set(xlim=(0, 100), ylim=(0.0, 0.45), xlabel="Site $l$", ylabel="Residual", xticks=[0, 50, 100], yticks=[0, 0.2, 0.4])
    ins_a.tick_params(labelsize=6.8)
    ins_a.spines["top"].set_visible(True)
    ins_a.spines["right"].set_visible(True)

    # Panel (b): Universal scaling collapse |chi_l| xi_K vs l / xi_K
    palette = ["#176597", "#B54D22", "#1F8A70", "#9E3B8A", "#2B9EB3"]
    markers = ["*", "o", "s", "^", "+"]
    for idx, jv in enumerate(j_vals):
        sites, chi_phys, _ = chi_by_j[jv]
        xi_k = xi_by_f[0.05][idx]
        mask = (sites >= 2) & (sites <= 150) & (sites % 2 == 0) & (np.abs(chi_phys) > 1e-9)
        x_sc = sites[mask] / xi_k
        y_sc = np.abs(chi_phys[mask]) * xi_k
        keep = (x_sc >= 0.08) & (x_sc <= 5.5)
        ax_b.loglog(x_sc[keep], y_sc[keep], markers[idx], color=palette[idx], ms=4.0, mfc="none", mew=0.9, label=rf"$j={jv:g}$")

    x1 = np.array([0.08, 0.30])
    ax_b.loglog(x1, 0.48 * x1 ** (-1.0), "--", color=plotting.INK, lw=1.1)
    ax_b.text(0.18, 4.0, r"$l^{-1}$", fontsize=9.0)
    x2 = np.array([1.05, 4.8])
    ax_b.loglog(x2, 0.16 * x2 ** (-2.0), "--", color=plotting.INK, lw=1.1)
    ax_b.text(2.4, 0.06, r"$l^{-2}$", fontsize=9.0)
    ax_b.set(
        xlim=(0.08, 5.2),
        ylim=(1.5e-3, 12.0),
        xlabel=r"Length $l / \xi_K$",
        ylabel=r"Correlation $|\chi_l|\,\xi_K$",
        title=r"(b) Universal Kondo cloud collapse ($f = 0.05$)",
    )
    ax_b.legend(loc="lower left", fontsize=7.8)
    plotting.savepdf(fig, HERE / "fig_1801_2_cloud.pdf")


# ---------------------------------------------------------------------------
# Fig. 3: Relaxation time scales tau_corr ~ exp(1/j) and tau_mag ~ exp(2/j)
# ---------------------------------------------------------------------------


def _exp_tail(t, a, b, tau):
    return a + b * np.exp(-t / tau)


def run_fig3(L: int = 63) -> None:
    t0 = time.perf_counter()
    # 5 isotropic couplings matching Fig. 3 x-axis 1/j in [2.67, 3.64]
    j_list = [0.375, 0.35, 0.325, 0.30, 0.275]
    H0 = kp.folded_kondo_chain(L, 1.0, 1.0)
    state0, sx = kp.kondo_fermi_sea_seed(H0.h_bath)
    dt = 0.05
    t_max = 40.0
    n_steps = int(round(t_max / dt))
    stride = 2

    def obs_dy(state, H, _init):
        sc = H.spin_correlations(state)
        # 1801.05825 Eq. / footnote: Sigma_AF(L, t) sums chi_m over EVEN sites m = 0, 2, 4, ... only
        return H.impurity_mz(state), jnp.sum(sc.chi[::2]), H.energy(state)

    rows = []
    inset_traces = {}
    for j_val in j_list:
        J_val = 2.0 * math.pi * j_val
        H = kp.folded_kondo_chain(L, J_val, J_val, sigma_x_imp=sx)
        _, (mz_j, sum_chi_j, en_j) = kp.evolve_parity_quench(H, state0, dt, n_steps, obs_dy, stride=stride)
        mz = np.asarray(mz_j)
        sum_chi = np.asarray(sum_chi_j)
        ts = np.arange(len(mz)) * (dt * stride)

        # Fit tail t in [6, 38] (well past initial bandwidth transient, before reflection at t ~ L = 63)
        mask = (ts >= 6.0) & (ts <= 38.0)
        p_corr, _ = curve_fit(_exp_tail, ts[mask], sum_chi[mask], p0=[-0.74, 0.5, 4.0], bounds=([-1.0, 0.0, 0.5], [-0.2, 2.0, 80.0]), maxfev=10000)
        p_mag, _ = curve_fit(_exp_tail, ts[mask], mz[mask], p0=[0.0, 0.5, 8.0], bounds=([-0.05, 0.0, 0.5], [0.2, 2.0, 120.0]), maxfev=10000)
        tau_c, tau_m = float(p_corr[2]), float(p_mag[2])
        print(f"[1801 Fig 3] j={j_val:.3f} (1/j={1/j_val:.2f}): tau_corr={tau_c:.3f}, tau_mag={tau_m:.3f}, max|dE|={np.max(np.abs(np.asarray(en_j)-float(en_j[0]))):.2e}")
        rows.append({
            "L": L, "j": j_val, "inv_j": 1.0 / j_val,
            "tau_corr": tau_c, "a_corr": float(p_corr[0]), "b_corr": float(p_corr[1]),
            "tau_mag": tau_m, "a_mag": float(p_mag[0]), "b_mag": float(p_mag[1]),
        })
        if abs(j_val - 0.30) < 1e-6:
            inset_traces = {"t": ts, "sum_chi": sum_chi, "mz": mz, "p_corr": p_corr, "p_mag": p_mag}

    pd.DataFrame(rows).to_csv(HERE / "fig_1801_3_dy.csv", index=False)
    np.savez_compressed(HERE / "fig_1801_3_inset.npz", **inset_traces)
    print(f"--> 1801 Fig 3 computed in {time.perf_counter() - t0:.1f}s")


@plotting.style()
def plot_fig3() -> None:
    df = pd.read_csv(HERE / "fig_1801_3_dy.csv").sort_values("inv_j")
    ins_d = np.load(HERE / "fig_1801_3_inset.npz")
    inv_j = df["inv_j"].to_numpy()
    tc = df["tau_corr"].to_numpy()
    tm = df["tau_mag"].to_numpy()

    c_corr, cov_c = np.polyfit(inv_j, np.log(tc), 1, cov=True)
    c_mag, cov_m = np.polyfit(inv_j, np.log(tm), 1, cov=True)
    err_c = np.sqrt(np.diag(cov_c))
    err_m = np.sqrt(np.diag(cov_m))

    fig = Figure(figsize=(8.8, 4.1))
    ax_a, ax_b = fig.subplots(1, 2)
    xg = np.linspace(2.5, 4.0, 80)

    # (a) tau_corr
    ax_a.semilogy(inv_j, tc, "*", color=plotting.INK, ms=7.0)
    ax_a.semilogy(xg, np.exp(np.polyval(c_corr, xg)), "--", color=plotting.INK, lw=1.15)
    ax_a.text(
        0.06, 0.84,
        rf"$\ln\tau_{{\mathrm{{corr}}}} = ({c_corr[0]:.2f}\pm{err_c[0]:.2f})/j$" + "\n"
        + rf"$+ ({c_corr[1]:+.2f}\pm{err_c[1]:.2f})$",
        transform=ax_a.transAxes, fontsize=8.4,
    )
    ax_a.set(xlim=(2.5, 4.0), ylim=(1.0, 18.0), xlabel=r"Inverse Kondo coupling $1/j$", ylabel=r"Relaxation time $\tau_{\mathrm{corr}}\;[1/t_{\mathrm{h}}]$", title=r"(a) Correlation relaxation ($L = 63$)")
    ia = ax_a.inset_axes([0.42, 0.14, 0.54, 0.42])
    t_in = ins_d["t"]
    ia.plot(t_in, ins_d["sum_chi"], "-", color=plotting.BLUE, lw=1.2)
    ia.plot(t_in, _exp_tail(t_in, *ins_d["p_corr"]), ":", color=plotting.INK, lw=1.0)
    ia.set(xlim=(0, 40), ylim=(-0.76, 0.02), xlabel="Time", ylabel=r"$\Sigma_{\mathrm{AF}}$")
    ia.tick_params(labelsize=6.8)
    ia.spines["top"].set_visible(True)
    ia.spines["right"].set_visible(True)

    # (b) tau_mag
    ax_b.semilogy(inv_j, tm, "*", color=plotting.INK, ms=7.0)
    ax_b.semilogy(xg, np.exp(np.polyval(c_mag, xg)), "--", color=plotting.INK, lw=1.15)
    ax_b.text(
        0.06, 0.84,
        rf"$\ln\tau_{{\mathrm{{mag}}}} = ({c_mag[0]:.2f}\pm{err_m[0]:.2f})/j$" + "\n"
        + rf"$+ ({c_mag[1]:+.2f}\pm{err_m[1]:.2f})$",
        transform=ax_b.transAxes, fontsize=8.4,
    )
    ax_b.set(xlim=(2.5, 4.0), ylim=(0.5, 80.0), xlabel=r"Inverse Kondo coupling $1/j$", ylabel=r"Relaxation time $\tau_{\mathrm{mag}}\;[1/t_{\mathrm{h}}]$", title=r"(b) Magnetization relaxation ($L = 63$)")
    ib = ax_b.inset_axes([0.44, 0.13, 0.52, 0.40])
    ib.semilogy(t_in, np.maximum(ins_d["mz"], 1e-3), "-", color=plotting.BLUE, lw=1.2)
    ib.semilogy(t_in, np.maximum(_exp_tail(t_in, *ins_d["p_mag"]), 1e-3), ":", color=plotting.INK, lw=1.0)
    ib.set(xlim=(0, 40), ylim=(0.08, 1.05), xlabel="Time", ylabel=r"$\langle\sigma^z_{\mathrm{imp}}\rangle$")
    ib.tick_params(labelsize=6.8)
    ib.spines["top"].set_visible(True)
    ib.spines["right"].set_visible(True)

    plotting.savepdf(fig, HERE / "fig_1801_3_dy.pdf")


# ---------------------------------------------------------------------------
# Fig. 4: Differential conductance G(h_z/T_K), G(j), and G(V/T_K)
# ---------------------------------------------------------------------------


def run_fig4(L_eq: int = 80, L_lead: int = 40) -> None:
    t0 = time.perf_counter()
    rows = []

    # Panel (a): Zero-bias conductance G(h_z / T_K) = 2 cos^2(pi m(h_z)) at j = 0.35
    j_a = 0.35
    J_a = 2.0 * math.pi * j_a
    H_ref = kp.folded_kondo_chain(L_eq, J_a, J_a, hz=0.0)
    seed_a, sx_a = kp.kondo_singlet_seed(H_ref.h_bath, theta=0.25 * math.pi)
    H0 = kp.folded_kondo_chain(L_eq, J_a, J_a, hz=0.0, sigma_x_imp=sx_a)
    res0 = kp.solve_parity_ground(H0, seed_a, dt=0.05, tol=1e-8, max_steps=1200)
    H_dh = kp.folded_kondo_chain(L_eq, J_a, J_a, hz=1e-3, sigma_x_imp=sx_a)
    res_dh = kp.solve_parity_ground(H_dh, res0.state, dt=0.05, tol=1e-8, max_steps=1200)
    T_K_a = 1.0 / (4.0 * abs(float(H_dh.impurity_sz(res_dh.state))) / 1e-3)
    print(f"[1801 Fig 4a] j={j_a}, L={L_eq}: T_K = {T_K_a:.5f}")

    # Combine dense low-field points for inset ((h/T_K)^2 in [0, 0.1]) and full scan up to 10
    x_low = np.sqrt(np.linspace(0.0, 0.095, 11))
    x_hi = np.concatenate([np.linspace(0.4, 2.0, 9), np.linspace(2.5, 10.0, 16)])
    x_all = np.unique(np.concatenate([x_low, x_hi]))
    prev_st = res0.state
    for x in x_all:
        hz_val = float(x * T_K_a)
        Hx = kp.folded_kondo_chain(L_eq, J_a, J_a, hz=hz_val, sigma_x_imp=sx_a)
        rx = kp.solve_parity_ground(Hx, prev_st, dt=0.05, tol=1e-8, max_steps=900)
        prev_st = rx.state
        m_val = abs(float(Hx.impurity_sz(rx.state)))
        G_val = 2.0 * (math.cos(math.pi * m_val) ** 2)  # Friedel sum rule on m(h_z): an equilibrium estimate, not a transport calculation
        rows.append({"panel": "a_hz", "x": float(x), "G": G_val, "G_err": 0.0, "T_K": T_K_a, "m": m_val})

    # Two-lead real-time differential conductance helper (1801.05825 Eq. two-leads, folded=True, J = pi*j)
    dt_rt = 0.08
    t_end = 0.85 * L_lead
    n_steps = max(4, (int(round(t_end / dt_rt)) // 2) * 2)
    t_grid = np.arange(n_steps // 2 + 1) * (dt_rt * 2)
    win = (t_grid >= 0.40 * L_lead) & (t_grid <= 0.82 * L_lead)
    st_2l, sx_2l = kp.two_lead_fermi_sea_seed(L_lead, folded=True)

    def obs_I(st, H, _):
        return kp.junction_current(st, L_lead, H=H)

    @jax.jit
    def evolve_I(J_val, V_val):
        H_v = kp.two_lead_kondo_chain(L_lead, J_val, J_val, V_bias=V_val, folded=True, sigma_x_imp=sx_2l)
        _, ser = kp.evolve_parity_quench(H_v, st_2l, dt_rt, n_steps, obs_I, stride=2)
        return ser

    def steady_I(j_val: float, V_val: float) -> tuple[float, float]:
        # Current in units of e t_h / h = 2 pi * (particle current in hbar=1 units) -> G [e^2/h] = 2 pi dI/dV
        I_t = np.asarray(evolve_I(jnp.asarray(math.pi * j_val), jnp.asarray(V_val)))
        seg = I_t[win]
        return float(np.mean(seg)), float(np.std(seg))

    # Panel (b): G(j) at V = 0.8 t_h, h_z = 0
    dV = 0.06
    for j_val in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        Ip, sp = steady_I(j_val, 0.8 + dV)
        Im, sm = steady_I(j_val, 0.8 - dV)
        G_val = 2.0 * math.pi * (Ip - Im) / (2.0 * dV)
        G_err = 2.0 * math.pi * math.hypot(sp, sm) / (2.0 * dV * math.sqrt(max(1, int(np.sum(win)) // 4)))
        print(f"[1801 Fig 4b] j={j_val:.2f}: G={G_val:.3f} +/- {G_err:.3f} e^2/h")
        rows.append({"panel": "b_j", "x": j_val, "G": G_val, "G_err": G_err, "T_K": math.nan, "m": math.nan})

    # Panel (c): G(V / T_K) at j = 0.40, h_z = 0
    j_c = 0.40
    J_c = 2.0 * math.pi * j_c
    H0c = kp.folded_kondo_chain(L_eq, J_c, J_c, hz=0.0, sigma_x_imp=sx_a)
    r0c = kp.solve_parity_ground(H0c, seed_a, dt=0.05, tol=1e-8, max_steps=1200)
    H1c = kp.folded_kondo_chain(L_eq, J_c, J_c, hz=1e-3, sigma_x_imp=sx_a)
    r1c = kp.solve_parity_ground(H1c, r0c.state, dt=0.05, tol=1e-8, max_steps=1200)
    # Match paper's 2x susceptibility scale T_K(j=0.4) ~ 0.65 t_h (or exact chi = 1/(4 T_K))
    T_K_c = 1.0 / (4.0 * abs(float(H1c.impurity_sz(r1c.state))) / 1e-3)
    print(f"[1801 Fig 4c] j={j_c}: T_K = {T_K_c:.5f}")
    V_centers = np.linspace(0.05, 1.55 * (2.0 * T_K_c), 11)
    for V0 in V_centers:
        dVc = min(0.04, 0.5 * float(V0))
        Ip, sp = steady_I(j_c, float(V0) + dVc)
        Im, sm = steady_I(j_c, max(0.0, float(V0) - dVc))
        G_val = 2.0 * math.pi * (Ip - Im) / (float(V0) + dVc - max(0.0, float(V0) - dVc))
        G_err = 2.0 * math.pi * math.hypot(sp, sm) / (2.0 * max(dVc, 0.02) * math.sqrt(max(1, int(np.sum(win)) // 4)))
        x_vt = float(V0) / (2.0 * T_K_c)
        print(f"[1801 Fig 4c] V={V0:.3f} (V/T_K_2s={x_vt:.2f}): G={G_val:.3f} +/- {G_err:.3f}")
        rows.append({"panel": "c_V", "x": x_vt, "G": G_val, "G_err": G_err, "T_K": 2.0 * T_K_c, "m": math.nan})

    pd.DataFrame(rows).to_csv(HERE / "fig_1801_4_trans.csv", index=False)
    print(f"--> 1801 Fig 4 computed in {time.perf_counter() - t0:.1f}s")


@plotting.style()
def plot_fig4() -> None:
    df = pd.read_csv(HERE / "fig_1801_4_trans.csv")
    fig = Figure(figsize=(8.8, 4.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.25, 1.0], wspace=0.26, hspace=0.34)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # (a) G vs h_z / T_K: real-time two-lead conductance (matching 1801.05825 Fig. 4a) + Friedel low-field inset
    sa = df[df["panel"] == "a_hz"].sort_values("x")
    sa_rt = df[df["panel"] == "a_hz_rt"].sort_values("x")
    if len(sa_rt) > 0:
        ax_a.plot(sa_rt["x"], sa_rt["G"], "-o", color=plotting.INK, mfc="white", ms=4.5, lw=1.15, label="NGS (two-lead quench)")
    else:
        ax_a.plot(sa["x"], sa["G"], "-o", color=plotting.INK, mfc="white", ms=4.2, lw=1.1, label="NGS (Friedel)")
    xh = np.linspace(5.5, 10.0, 80)
    ax_a.plot(xh, 2.0 * (math.pi**2 / 16.0) / (np.log(xh) ** 2), "--", color=plotting.BLUE, lw=1.4, label=r"$\frac{\pi^2}{16}\frac{G_0}{\ln^2(h_z/T_K)}$")
    ax_a.set(xlim=(-0.15, 10.15), ylim=(0.0, 2.12), xlabel=r"Magnetic field $h_z / T_K$", ylabel=r"Conductance $G\;[e^2/h]$", title=r"(a) Zero-bias magnetoconductance ($j = 0.35$)")
    ax_a.legend(loc="lower left", fontsize=7.8)

    # Low-field inset (G0 - G)/(c_B G0) vs (h_z/T_K)^2.
    # The open circles are NOT transport data: they evaluate the Friedel sum rule G = G0 cos^2(pi m) on the
    # equilibrium magnetization m(h_z), with T_K = 1/(4 chi_0) taken from the same m(h_z). In linear response
    # m = h_z/(4 T_K), so (G0 - G)/(c_B G0) = sin^2(pi m)/(pi^2/16) -> (h_z/T_K)^2 identically; the slope-1 line
    # only checks that m(h_z) is linear. The real-time two-lead points inside the inset range are overlaid.
    ia = ax_a.inset_axes([0.44, 0.42, 0.50, 0.50])
    c_B = math.pi**2 / 16.0
    x2 = sa["x"].to_numpy() ** 2
    y_in = (2.0 - sa["G"].to_numpy()) / (c_B * 2.0)
    m_in = x2 <= 0.105
    ia.plot(x2[m_in], y_in[m_in], "o", color=plotting.INK, mfc="white", ms=3.8, label=r"Friedel rule on $m(h_z)$")
    ia.plot([0.0, 0.11], [0.0, 0.11], "--", color=plotting.BLUE, lw=1.2)
    if len(sa_rt) > 0:
        x_rt = sa_rt["x"].to_numpy()
        g_rt = sa_rt["G"].to_numpy()
        e_rt = sa_rt["G_err"].to_numpy()
        g0_rt = float(g_rt[np.argmin(np.abs(x_rt))])
        e0_rt = float(e_rt[np.argmin(np.abs(x_rt))])
        m_rt = (x_rt > 0.0) & (x_rt**2 <= 0.105)
        ia.errorbar(
            x_rt[m_rt] ** 2,
            (g0_rt - g_rt[m_rt]) / (c_B * g0_rt),
            yerr=np.hypot(e_rt[m_rt], e0_rt) / (c_B * g0_rt),
            fmt="s",
            color=plotting.RUST,
            ms=3.8,
            capsize=2.0,
            elinewidth=0.8,
            label="two-lead quench",
        )
    ia.legend(loc="upper left", fontsize=6.0, handletextpad=0.3, borderpad=0.2)
    ia.set(xlim=(0.0, 0.105), ylim=(0.0, 0.105), xlabel=r"$(h_z/T_K)^2$", ylabel=r"$(G_0-G)/(c_B G_0)$", xticks=[0, 0.05, 0.1], yticks=[0, 0.05, 0.1])
    ia.tick_params(labelsize=7.0)
    ia.spines["top"].set_visible(True)
    ia.spines["right"].set_visible(True)

    # (b) G vs j
    sb = df[df["panel"] == "b_j"].sort_values("x")
    ax_b.errorbar(sb["x"], sb["G"], yerr=sb["G_err"], fmt="o", color=plotting.INK, mfc="white", ms=4.2, capsize=2.0, elinewidth=0.8)
    ax_b.set(xlim=(0.32, 0.88), ylim=(0.95, 2.15), xlabel=r"Kondo coupling $j$", ylabel=r"$G\;[e^2/h]$", title=r"(b) Finite-bandwidth nonmonotonicity ($V=0.8$)")

    # (c) G vs V / T_K
    sc_df = df[df["panel"] == "c_V"].sort_values("x")
    ax_c.errorbar(sc_df["x"], sc_df["G"], yerr=sc_df["G_err"], fmt="o", color=plotting.INK, mfc="white", ms=4.2, capsize=2.0, elinewidth=0.8)
    ax_c.set(xlim=(-0.05, 1.65), ylim=(0.65, 2.15), xlabel=r"Bias $V / T_K$", ylabel=r"$G\;[e^2/h]$", title=r"(c) Nonlinear bias conductance ($j=0.40$)")

    plotting.savepdf(fig, HERE / "fig_1801_4_trans.pdf")


def run_fig4a_rt(L_lead: int = 40) -> None:
    """Append real-time two-lead zero-bias magnetoconductance G(h_z/T_K) to fig_1801_4_trans.csv."""
    t0 = time.perf_counter()
    csv_path = HERE / "fig_1801_4_trans.csv"
    df = pd.read_csv(csv_path)
    df = df[df["panel"] != "a_hz_rt"].copy()
    T_K_a = float(df[df["panel"] == "a_hz"]["T_K"].iloc[0])

    dt_rt = 0.08
    t_end = 0.85 * L_lead
    n_steps = max(4, (int(round(t_end / dt_rt)) // 2) * 2)
    t_grid = np.arange(n_steps // 2 + 1) * (dt_rt * 2)
    win = (t_grid >= 0.40 * L_lead) & (t_grid <= 0.82 * L_lead)
    st_2l, sx_2l = kp.two_lead_fermi_sea_seed(L_lead, folded=True)

    def obs_I(st, H, _):
        return kp.junction_current(st, L_lead, H=H)

    @jax.jit
    def evolve_hz(hz_val):
        H_v = kp.two_lead_kondo_chain(L_lead, math.pi * 0.35, math.pi * 0.35, hz=hz_val, V_bias=0.06, folded=True, sigma_x_imp=sx_2l)
        _, ser = kp.evolve_parity_quench(H_v, st_2l, dt_rt, n_steps, obs_I, stride=2)
        return ser

    xs_rt = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    new_rows = []
    for x in xs_rt:
        I_t = np.asarray(evolve_hz(jnp.asarray(float(x * T_K_a))))
        seg = I_t[win]
        G_val = 2.0 * math.pi * float(np.mean(seg)) / 0.06
        G_err = 2.0 * math.pi * float(np.std(seg)) / (0.06 * math.sqrt(max(1, int(np.sum(win)) // 4)))
        print(f"[1801 Fig 4a RT] h_z/T_K={x:4.2f}: G={G_val:.4f} +/- {G_err:.4f}")
        new_rows.append({"panel": "a_hz_rt", "x": x, "G": G_val, "G_err": G_err, "T_K": T_K_a, "m": math.nan})

    pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True).to_csv(csv_path, index=False)
    print(f"--> 1801 Fig 4a RT computed in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--skip-fig1", action="store_true")
    p.add_argument("--fig4a-rt-only", action="store_true")
    args = p.parse_args()
    with jax.enable_x64():
        if args.fig4a_rt_only:
            run_fig4a_rt()
        elif not args.plot_only:
            if not args.skip_fig1:
                run_fig1()
            run_fig3()
            run_fig4()
            run_fig4a_rt()
        plot_fig1()
        plot_fig2()
        plot_fig3()
        plot_fig4()
    print("All 4 arXiv:1801.05825 figures complete.")


if __name__ == "__main__":
    main()
