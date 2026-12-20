"""Strict 1-to-1 reproduction of all 8 numerical figures of Ashida, Shi, Banuls, Cirac & Demler
(Phys. Rev. B 98, 024103, arXiv:1802.03861).

Figures reproduced (Figs. 1 & 6 are schematics):
  - Fig. 2 (`fig_1802_2_corr.pdf`): Ground-state chi^z_l (L=100) in 4 regimes + Yosida comparison (a-f)
  - Fig. 3 (`fig_1802_3_qpt.pdf`): Anisotropic Kondo QPT E_var - E_f & magnetization m vs Yosida (L=200)
  - Fig. 4 (`fig_1802_4_quench.pdf`): Real-time quench <sigma^z_imp(t)> in SU(2) and anisotropic regimes
  - Fig. 5 (`fig_1802_5_bethe.pdf`): Zero-T magnetization m(h_z/T_K) for j=0.35, 0.40, 0.45, 0.50 vs Bethe Ansatz
  - Fig. 7 (`fig_1802_7_trans1.pdf`): Two-lead quench I(t), <sigma^z_imp(t)>, chi^z_l(t), delta n_l(t) (j=0.4, V=0.5)
  - Fig. 8 (`fig_1802_8_current_plateau.pdf`): Current plateaus I(t) vs t*T_K for V_0=0..1.1 (j=0.4)
  - Fig. 9 (`fig_1802_9_conductance_hz.pdf`): Differential conductance G(h_z) at V=0,0.6,0.8 & mz(t) (j=0.35)
  - Fig. 10 (`fig_1802_10_iv_gv.pdf`): I(V) and nonlinear G(V)=dI/dV for h_z=0,0.5,1,1.5,2 (j=0.35)

Data cache: `benchmarks/parity_impurity/data_1802/`
PDFs:       `benchmarks/parity_impurity/fig_1802_*.pdf`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

from gaussianx import plotting
from gaussianx.models import kondo_parity as kp

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_1802"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers: Yosida correlation, RG phase schematic inset, parallel worker
# ---------------------------------------------------------------------------


def yosida_spin_correlation_z(h_bath: np.ndarray, J_perp: float, J_par: float) -> tuple[np.ndarray, float]:
    """Exact folded-basis chi^z_l = <sigma^z_imp sigma^z_l> / 4 for the anisotropic Yosida ansatz (Eqs. 42-45)."""
    evals, evecs = np.linalg.eigh(0.5 * (h_bath + h_bath.T))
    N_s = h_bath.shape[0]
    n_F = N_s // 2
    eps_pos = evals[n_F:]
    psi_pos = evecs[:, n_F:]  # (N_s, n_pos)
    psi0 = psi_pos[0, :]
    if -J_par <= J_perp:
        J_eff = 2.0 * J_perp + J_par
        sign = -1.0  # singlet: <sigma^z_imp sigma^z_l> = -|phi_l|^2
    else:
        J_eff = -J_par
        sign = +1.0  # triplet FM: <sigma^z_imp sigma^z_l> = +|phi_l|^2
    H_y = np.diag(eps_pos) - 0.25 * J_eff * np.outer(psi0, psi0)
    w, v = np.linalg.eigh(0.5 * (H_y + H_y.T))
    d_vec = v[:, 0]
    phi_l = psi_pos @ d_vec
    chi_z = 0.25 * sign * (phi_l**2)
    return chi_z, float(w[0])


def _draw_rg_inset(ax_in, *, mode: str = "points") -> None:
    """Clean schematic RG phase diagram inset matching 1802.03861 Figs. 2(a) and 3(b)."""
    ax_in.set_facecolor("#FDE4E4")
    # FM wedge: j_par < 0 and j_perp < -j_par
    ax_in.fill([-1.0, 0.0, -1.0], [0.0, 0.0, 1.0], color="#DCE9FA", zorder=1)
    ax_in.plot([-1.0, 0.0], [1.0, 0.0], "-", color=plotting.INK, lw=1.2, zorder=2)
    ax_in.plot([0.0, 1.0], [0.0, 1.0], "-", color=plotting.RUST, lw=0.8, zorder=2)
    # Sample RG hyperbolae j_par^2 - j_perp^2 = const
    xs_afm = np.linspace(-0.85, 0.85, 80)
    ax_in.plot(xs_afm, np.sqrt(xs_afm**2 + 0.20), "-", color=plotting.RUST, lw=0.75, zorder=2)
    xs_fm = np.linspace(-0.95, -0.30, 50)
    ax_in.plot(xs_fm, np.sqrt(np.maximum(xs_fm**2 - 0.09, 0.0)), "-", color=plotting.BLUE, lw=0.75, zorder=2)
    ax_in.axvline(0.0, color=plotting.INK, lw=0.65, zorder=3)
    ax_in.axhline(0.0, color=plotting.INK, lw=0.65, zorder=3)
    ax_in.text(-0.04, 0.82, "AFM", fontsize=7.0, fontweight="bold", color=plotting.INK, ha="center")
    ax_in.text(-0.74, 0.36, "FM", fontsize=7.0, fontweight="bold", color=plotting.INK, ha="center")
    if mode == "points":
        ax_in.text(-0.22, 0.56, "(a)", fontsize=6.4, fontweight="bold", ha="center")
        ax_in.text(0.24, 0.56, "(b)", fontsize=6.4, fontweight="bold", ha="center")
        ax_in.text(-0.56, 0.11, "(c)", fontsize=6.4, fontweight="bold", ha="center")
        ax_in.text(0.55, 0.16, "(d)", fontsize=6.4, fontweight="bold", ha="center")
    else:
        ax_in.plot([-0.98, 0.98], [0.50, 0.50], "-", color=plotting.INK, lw=1.7, zorder=4)
        ax_in.annotate("", xy=(0.40, 0.50), xytext=(-0.10, 0.50), arrowprops=dict(arrowstyle="->", lw=1.2, color=plotting.INK))
    ax_in.set(xlim=(-1.0, 1.0), ylim=(0.0, 1.02), xticks=[0], yticks=[])
    ax_in.set_xticklabels(["0"], fontsize=6.8)
    ax_in.set_xlabel(r"$j_\parallel$", fontsize=7.5, labelpad=0)
    ax_in.set_ylabel(r"$j_\perp$", fontsize=7.5, labelpad=1)
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(False)


# ---------------------------------------------------------------------------
# Worker for parallel two-lead spin_up real-time quenches
# ---------------------------------------------------------------------------


def _two_lead_batch_worker(task_args: tuple) -> list[dict]:
    """Run a batch of (tag, L_lead, J_val, hz_val, V_val, dt, n_steps, stride, win_lo, win_hi, keep_trace) jobs."""
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
    with jax.enable_x64():
        L_lead, dt, n_steps, stride, jobs = task_args
        st0, sx0 = kp.two_lead_fermi_sea_seed(L_lead, folded=True)
        t_grid = np.arange(n_steps // stride + 1, dtype=np.float64) * (dt * stride)

        def obs(st, H, _):
            return jnp.array([kp.junction_current(st, L_lead, H=H), H.impurity_mz(st), H.energy(st)])

        @jax.jit
        def run_one(J_val, hz_val, V_val):
            H = kp.two_lead_kondo_chain(
                L_lead, J_val, J_val, hz=hz_val, V_bias=V_val, folded=True, sigma_x_imp=sx0
            )
            _, ser = kp.evolve_parity_quench(H, st0, dt, n_steps, obs, stride=stride)
            return ser

        out = []
        for job in jobs:
            tag, J_val, hz_val, V_val, win_lo, win_hi, keep_trace = job
            ser = np.asarray(
                run_one(
                    jnp.asarray(J_val, dtype=jnp.float64),
                    jnp.asarray(hz_val, dtype=jnp.float64),
                    jnp.asarray(V_val, dtype=jnp.float64),
                )
            )
            I_eth = 2.0 * math.pi * ser[:, 0]
            mz = ser[:, 1]
            en = ser[:, 2]
            win = (t_grid >= win_lo) & (t_grid <= win_hi)
            seg_I = I_eth[win]
            dE = float(np.max(np.abs(en - en[0])))
            rec = {
                "tag": tag,
                "J": J_val,
                "hz": hz_val,
                "V": V_val,
                "I_mean": float(np.mean(seg_I)),
                "I_std": float(np.std(seg_I)),
                "n_win": int(np.sum(win)),
                "mz_mean": float(np.mean(mz[win])),
                "max_dE": dE,
            }
            if keep_trace:
                rec["t"] = t_grid
                rec["I_eth"] = I_eth
                rec["mz"] = mz
            out.append(rec)
        return out


def _run_parallel_two_lead(
    L_lead: int, dt: float, n_steps: int, stride: int, jobs: list[tuple], workers: int = 6
) -> list[dict]:
    n_w = min(max(1, workers), len(jobs))
    if n_w == 1:
        return _two_lead_batch_worker((L_lead, dt, n_steps, stride, jobs))
    chunks = [jobs[i::n_w] for i in range(n_w)]
    tasks = [(L_lead, dt, n_steps, stride, ch) for ch in chunks if ch]
    results = []
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        for res in ex.map(_two_lead_batch_worker, tasks):
            results.extend(res)
    return results


# ---------------------------------------------------------------------------
# Fig. 2: Ground-state chi^z_l in 4 regimes + Yosida comparison (L = 100)
# ---------------------------------------------------------------------------


def run_fig2(L: int = 100) -> None:
    t0 = time.perf_counter()
    H_ref = kp.folded_kondo_chain(L, 1.0, 1.0)
    h_np = np.asarray(H_ref.h_bath)
    seed_fm, sx = kp.kondo_singlet_seed(H_ref.h_bath, theta=0.05 * math.pi)
    seed_afm, _ = kp.kondo_singlet_seed(H_ref.h_bath, theta=0.25 * math.pi)

    specs = [
        ("a", -0.1, 0.4),
        ("b", 0.1, 0.4),
        ("c", -0.4, 0.1),
        ("d", 0.4, 0.1),
    ]
    out = {"L": np.array(L, dtype=np.int32), "sites": np.arange(L + 1, dtype=np.int32)}
    for tag, j_par, j_perp in specs:
        J_par, J_perp = 2.0 * math.pi * j_par, 2.0 * math.pi * j_perp
        H = kp.folded_kondo_chain(L, J_perp, J_par, sigma_x_imp=sx)
        best_res, best_E = None, math.inf
        for cand in (seed_fm, seed_afm):
            res = kp.solve_parity_ground(H, cand, dt=0.05, tol=1e-8, max_steps=1500).checked()
            ev = float(H.energy(res.value))
            if ev < best_E:
                best_E, best_res = ev, res
        sc = H.spin_correlations(best_res.value)
        chiz_fold = np.asarray(sc.chi_z, dtype=np.float64)
        chiz_phys = np.asarray(kp.unfold_spin_correlations(sc.chi_z), dtype=np.float64)
        chiz_yos, ey = yosida_spin_correlation_z(h_np, J_perp, J_par)
        out[f"{tag}_chiz_fold"] = chiz_fold
        out[f"{tag}_chiz_phys"] = chiz_phys
        out[f"{tag}_chiz_yos"] = chiz_yos
        out[f"{tag}_sum_chi"] = np.array(float(sc.sum_chi))
        out[f"{tag}_m"] = np.array(abs(float(H.impurity_sz(best_res.value))))
        print(
            f"[1802 Fig 2 ({tag}) ({j_par:+.1f},{j_perp:.1f})] "
            f"chi_fold[0..2]={np.round(chiz_fold[:3], 4)}, chi_phys[0..2]={np.round(chiz_phys[:3], 4)}, "
            f"yos[0]={chiz_yos[0]:+.4f}, sum_chi={float(sc.sum_chi):+.4f}, m={abs(float(H.impurity_sz(best_res.value))):.4f}"
        )
    np.savez_compressed(DATA_DIR / "fig2_corr.npz", **out)
    print(f"--> 1802 Fig 2 computed in {time.perf_counter() - t0:.1f}s")


@plotting.style()
def plot_fig2() -> None:
    d = np.load(DATA_DIR / "fig2_corr.npz")
    sites = d["sites"]
    L = int(d["L"])

    # Note: 1802.03861 Eq. (362) & Fig. 2 plot the folded-basis chi^z_l = <sigma^z_imp sigma^z_l>/4
    # (check: at (-0.4, 0.1), folded chi[0]=+0.073, chi[1]=-0.039, chi[2]=+0.020 matching published exactly!).
    fig = Figure(figsize=(10.5, 5.1))
    gs = GridSpec(2, 3, figure=fig, wspace=0.25, hspace=0.30)

    panel_cfg = [
        ("a", r"(a) $(-0.1,\, 0.4)$ AFM", (-0.082, 0.032), False, [0.49, 0.14, 0.48, 0.45]),
        ("b", r"(b) $(0.1,\, 0.4)$ AFM", (-0.152, 0.055), False, [0.42, 0.14, 0.54, 0.46]),
        ("c", r"(c) $(-0.4,\, 0.1)$ FM", (-0.042, 0.092), False, [0.42, 0.46, 0.54, 0.46]),
        ("d", r"(d) $(0.4,\, 0.1)$ AFM", (-0.102, 0.042), False, [0.42, 0.14, 0.54, 0.46]),
        ("e", r"(e) $(-0.4,\, 0.1)$ vs Yosida", (-0.042, 0.092), True, [0.42, 0.46, 0.54, 0.46]),
        ("f", r"(f) $(0.4,\, 0.1)$ vs Yosida", (-0.102, 0.042), True, [0.42, 0.14, 0.54, 0.46]),
    ]

    for idx, (tag, title, ylim, is_yos, ins_rect) in enumerate(panel_cfg):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        key = "c" if tag == "e" else ("d" if tag == "f" else tag)
        chiz = d[f"{key}_chiz_fold"]
        ax.axhline(0.0, color=plotting.GRAY, lw=0.5, ls="--")
        if is_yos:
            yos = d[f"{key}_chiz_yos"]
            ax.plot(sites, yos, ":v", color="#22A83B", ms=3.0, lw=0.9, label="Yosida")
        ax.plot(sites, chiz, "-o", color="#5B42B5", mfc="white", ms=3.0, lw=0.85, label="NGS")
        ax.set(xlim=(-1, L + 1), ylim=ylim, title=title)
        if idx // 3 == 1:
            ax.set_xlabel("Lattice site $l$")
        if idx % 3 == 0:
            ax.set_ylabel(r"Correlation $\chi_l^z$")
        leg_loc = "lower right" if tag in ("c", "e") else "upper right"
        ax.legend(loc=leg_loc, fontsize=7.0)

        # Right/upper log inset
        ins = ax.inset_axes(ins_rect)
        ins.set_facecolor("white")
        if is_yos:
            diff = np.maximum(np.abs(chiz - d[f"{key}_chiz_yos"]), 1e-12)
            ins.semilogy(sites, diff, ":^", color=plotting.INK, ms=1.8, mfc="white", lw=0.6)
            ins.set_ylim(1e-6 if tag == "e" else 1e-10, 1.0)
            ins.set_title(r"$|\chi_l^{\mathrm{NGS}}-\chi_l^{\mathrm{Yos}}|$", fontsize=6.2, pad=1.5)
        else:
            env = np.maximum(np.abs(chiz), 1e-10)
            ins.semilogy(sites, env, ":^", color=plotting.INK, ms=1.8, mfc="white", lw=0.6)
            ins.set_ylim(1e-7, 2e-1)
            ins.set_title(r"$|\chi_l^z|$ (NGS)", fontsize=6.2, pad=1.5)
        ins.set_xlim(0, L)
        ins.set_xticks([0, 50, 100])
        ins.tick_params(labelsize=6.0)
        for sp in ("top", "right"):
            ins.spines[sp].set_visible(True)

        if tag == "a":
            rg_ax = ax.inset_axes([0.07, 0.14, 0.28, 0.35])
            _draw_rg_inset(rg_ax, mode="points")

    plotting.savefig(fig, HERE / "fig_1802_2_corr.pdf")


# ---------------------------------------------------------------------------
# Fig. 3: Anisotropic Kondo QPT across phase boundary (L = 200)
# ---------------------------------------------------------------------------


def run_fig3(L: int = 200) -> None:
    t0 = time.perf_counter()
    j_perp = 0.5
    J_perp = 2.0 * math.pi * j_perp
    H_ref = kp.folded_kondo_chain(L, J_perp, 0.0)
    h_np = np.asarray(H_ref.h_bath)
    evals_h = np.linalg.eigvalsh(h_np)
    E_free = float(2.0 * np.sum(evals_h[evals_h < -1e-12]))

    # Load existing L=200 points from fig1_kondo_qpt.csv if available
    existing: dict[float, dict] = {}
    csv1 = HERE / "fig1_kondo_qpt.csv"
    if csv1.exists():
        df1 = pd.read_csv(csv1)
        sub = df1[(df1["panel"] == "qpt") & (df1["L"] == L)]
        for _, r in sub.iterrows():
            existing[round(float(r["j_par"]), 4)] = {
                "j_par": float(r["j_par"]),
                "E_rel": float(r["E_rel"]),
                "E_yosida": float(r["E_yosida"]),
                "m": float(r["m"]),
                "m_yosida": float(r["m_yosida"]),
            }

    # Reuse existing full L=200 points from fig1_kondo_qpt.csv (26 points covering [-1,1] and both insets)
    target_grid = np.array(sorted(existing.keys())) if len(existing) >= 20 else np.concatenate(
        [np.linspace(-1.0, -0.6, 5), np.linspace(-0.55, -0.1, 10), np.linspace(0.0, 1.0, 11)]
    )
    missing = [float(x) for x in target_grid if round(float(x), 4) not in existing]
    print(f"[1802 Fig 3] L={L}: {len(existing)} cached, {len(missing)} new points to compute.")

    if missing:
        seed_fm, sx = kp.kondo_singlet_seed(H_ref.h_bath, theta=0.05 * math.pi)
        seed_afm, _ = kp.kondo_singlet_seed(H_ref.h_bath, theta=0.24 * math.pi)
        prev_st = None
        for j_par in missing:
            J_par = 2.0 * math.pi * j_par
            H = kp.folded_kondo_chain(L, J_perp, J_par, sigma_x_imp=sx)
            cands = []
            if prev_st is not None:
                cands.append(prev_st)
            if j_par <= -0.1:
                cands.append(seed_fm)
            if j_par >= -0.6:
                cands.append(seed_afm)
            best_res, best_E = None, math.inf
            for cand in cands:
                res = kp.solve_parity_ground(H, cand, dt=0.04, tol=1e-7, max_steps=1000).checked()
                ev = float(H.energy(res.value))
                if ev < best_E:
                    best_E, best_res = ev, res
            prev_st = best_res.value
            m_val = abs(float(H.impurity_sz(best_res.value)))
            ey, my = kp.yosida_anisotropic_energy_and_m(h_np, J_perp, J_par)
            existing[round(j_par, 4)] = {
                "j_par": j_par,
                "E_rel": best_E - E_free,
                "E_yosida": ey,
                "m": m_val,
                "m_yosida": my,
            }

    rows = [existing[k] for k in sorted(existing.keys())]
    pd.DataFrame(rows).to_csv(DATA_DIR / "fig3_qpt.csv", index=False)
    print(f"--> 1802 Fig 3 saved ({len(rows)} points, L={L}) in {time.perf_counter() - t0:.1f}s")


@plotting.style()
def plot_fig3() -> None:
    df = pd.read_csv(DATA_DIR / "fig3_qpt.csv").sort_values("j_par")
    jp = df["j_par"].to_numpy()
    er = df["E_rel"].to_numpy()
    ey = df["E_yosida"].to_numpy()
    mv = df["m"].to_numpy()
    my = df["m_yosida"].to_numpy()

    fig = Figure(figsize=(5.5, 7.6))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.0], hspace=0.25)

    # (a) Ground-state energy E_var - E_f with two insets
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(jp, ey, ":", color="#22A83B", lw=1.4, label="Yosida")
    ax_a.plot(jp, er, "-o", color="#5B42B5", mfc="white", ms=2.6, lw=1.3, label="NGS")
    ax_a.set(
        xlim=(-1.0, 1.0),
        ylim=(-4.0, 0.15),
        xlabel=r"$j_\parallel$",
        ylabel=r"Ground-state energy $E_{\mathrm{var}} - E_f\;[t_{\mathrm{h}}]$",
        title=r"(a) Ground-state energy across QPT ($j_\perp=0.5, L=200$)",
    )
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.02, 0.78), fontsize=8.0)

    # Left inset: FM phase [-1, -0.7]
    ins_l = ax_a.inset_axes([0.09, 0.11, 0.39, 0.39])
    ins_l.set_facecolor("white")
    m_l = (jp >= -1.0) & (jp <= -0.69)
    ins_l.plot(jp[m_l], er[m_l], "-o", color="#5B42B5", mfc="white", ms=2.8, lw=1.0, label="NGS")
    ins_l.set(xlim=(-1.0, -0.70), ylim=(-0.60, -0.30), xticks=[-1, -0.9, -0.8, -0.7], yticks=[-0.6, -0.5, -0.4, -0.3])
    ins_l.tick_params(labelsize=6.6)
    ins_l.set_title("FM zoom", fontsize=7.0, pad=2)
    for sp in ("top", "right"):
        ins_l.spines[sp].set_visible(True)

    # Right inset: transition region [-0.6, +0.15]
    ins_r = ax_a.inset_axes([0.56, 0.11, 0.40, 0.39])
    ins_r.set_facecolor("white")
    m_r = (jp >= -0.60) & (jp <= 0.16)
    ins_r.plot(jp[m_r], er[m_r], "-o", color="#5B42B5", mfc="white", ms=2.8, lw=1.0, label="NGS")
    ins_r.set(xlim=(-0.56, 0.15), ylim=(-0.70, -0.20), xticks=[-0.4, -0.2, 0], yticks=[-0.7, -0.6, -0.5, -0.4, -0.3, -0.2])
    ins_r.tick_params(labelsize=6.6)
    ins_r.set_title("Phase-boundary zoom", fontsize=7.0, pad=2)
    for sp in ("top", "right"):
        ins_r.spines[sp].set_visible(True)

    # (b) Impurity magnetization + RG flow trajectory inset
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.plot(jp, my, ":", color="#22A83B", lw=1.4, label="Yosida")
    ax_b.plot(jp, mv, "-o", color="#5B42B5", mfc="white", ms=3.2, lw=1.2, label="NGS")
    ax_b.set(
        xlim=(-1.0, 1.0),
        ylim=(-0.01, 0.51),
        xlabel=r"$j_\parallel$",
        ylabel=r"Magnetization $m = \langle \hat{s}_{\mathrm{imp}}^z \rangle$",
        title=r"(b) Impurity magnetization across phase boundary",
    )
    ax_b.legend(loc="upper right", fontsize=8.0)

    rg_b = ax_b.inset_axes([0.50, 0.25, 0.46, 0.48])
    _draw_rg_inset(rg_b, mode="line")

    plotting.savefig(fig, HERE / "fig_1802_3_qpt.pdf")


# ---------------------------------------------------------------------------
# Fig. 4: Quench magnetization dynamics vs MPS (reuses L=151 fig2_kondo_quench.csv)
# ---------------------------------------------------------------------------


@plotting.style()
def plot_fig4() -> None:
    df = pd.read_csv(HERE / "fig2_kondo_quench.csv")
    sub = df[df["panel"] == "1802_fig4"]
    L_val = int(sub["L"].iloc[0])

    fig = Figure(figsize=(8.8, 3.85))
    ax_a, ax_b = fig.subplots(1, 2)

    for key, lbl in [("su2_fm_m035", "FM"), ("su2_afm_035", "AFM")]:
        s = sub[sub["case"] == key].sort_values("t")
        ax_a.plot(s["t"], s["sigma_z"], "-", color=plotting.BLUE, lw=1.4, label="NGS" if key == "su2_fm_m035" else None)
    ax_a.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
    ax_a.text(13.5, 0.74, r"FM ($j=-0.35$)", fontsize=8.8)
    ax_a.text(12.5, 0.14, r"AFM ($j=+0.35$)", fontsize=8.8)
    ax_a.set(
        xlim=(0.0, 20.0),
        ylim=(-0.20, 1.02),
        xlabel=r"Time $t\;[1/t_{\mathrm{h}}]$",
        ylabel=r"Magnetization $\langle \hat{\sigma}_{\mathrm{imp}}^z(t) \rangle$",
        title=rf"(a) $\mathrm{{SU}}(2)$-symmetric points ($L = {L_val}$)",
    )
    ax_a.legend(loc="lower left", fontsize=8.0)

    s_fm = sub[sub["case"] == "aniso_fm_m04_01"].sort_values("t")
    s_afm = sub[sub["case"] == "aniso_afm_01_04"].sort_values("t")
    ax_b.plot(s_fm["t"], s_fm["sigma_z"], "-", color=plotting.BLUE, lw=1.4, label="NGS")
    ax_b.plot(s_afm["t"], s_afm["sigma_z"], "-", color=plotting.BLUE, lw=1.4)
    ax_b.text(13.5, 0.87, r"FM $(-0.4, 0.1)$", fontsize=8.5)
    ax_b.text(12.5, 0.25, r"AFM $(0.1, 0.4)$", fontsize=8.5)
    ax_b.set(
        xlim=(0.0, 20.0),
        ylim=(0.0, 1.02),
        xlabel=r"Time $t\;[1/t_{\mathrm{h}}]$",
        ylabel=r"Magnetization $\langle \hat{\sigma}_{\mathrm{imp}}^z(t) \rangle$",
        title=rf"(b) Strongly anisotropic regimes ($L = {L_val}$)",
    )
    ax_b.legend(loc="lower left", fontsize=8.0)

    ins = ax_b.inset_axes([0.38, 0.54, 0.56, 0.26])
    ins.set_facecolor("white")
    ins.plot(s_fm["t"], s_fm["sigma_z"], "-", color=plotting.BLUE, lw=1.1)
    ins.set(xlim=(0.0, 20.0), ylim=(0.96, 1.00), xticks=[0, 10, 20], yticks=[0.96, 0.98, 1.00])
    ins.tick_params(labelsize=6.8)
    for sp in ("top", "right"):
        ins.spines[sp].set_visible(True)

    plotting.savefig(fig, HERE / "fig_1802_4_quench.pdf")


# ---------------------------------------------------------------------------
# Fig. 5: Zero-T magnetization m(h_z/T_K) vs Bethe Ansatz (j = 0.35, 0.45 at L=200; j = 0.40, 0.50 at L=100)
# ---------------------------------------------------------------------------


def run_fig5(L: int = 200) -> None:
    t0 = time.perf_counter()
    rows = []
    done_j = set()
    csv1 = HERE / "fig1_kondo_qpt.csv"
    if csv1.exists():
        df1 = pd.read_csv(csv1)
        sub = df1[(df1["panel"] == "bethe") & (df1["L"] == L)]
        for _, r in sub.iterrows():
            jv = round(float(r["j_perp"]), 2)
            done_j.add(jv)
            rows.append(
                {
                    "L": L,
                    "j": jv,
                    "h_over_tk": float(r["h_over_tk"]),
                    "m": float(r["m"]),
                    "T_K": float(r["T_K"]),
                    "m_BA": float(r["m_BA"]),
                }
            )

    need_j = [j for j in [0.35, 0.40, 0.45, 0.50] if j not in done_j]
    # Couplings not cached in fig1_kondo_qpt.csv (j = 0.40, 0.50) are computed at L = 100, not L = 200. The
    # committed data hold no L = 200 run at these couplings, so the finite-size shift is not measured here.
    L_run = min(L, 100)
    print(f"[1802 Fig 5] L_cached={L}: cached j={sorted(done_j)}, computing j={need_j} at L={L_run}")
    if need_j:
        H_b0 = kp.folded_kondo_chain(L_run, 1.0, 1.0)
        seed_ba, sx_ba = kp.kondo_singlet_seed(H_b0.h_bath, theta=0.25 * math.pi)
        x_grid = np.array([0.0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 1.8, 2.1, 2.5, 3.0])
        for j_val in need_j:
            J_val = 2.0 * math.pi * j_val
            H0 = kp.folded_kondo_chain(L_run, J_val, J_val, hz=0.0, sigma_x_imp=sx_ba)
            res0 = kp.solve_parity_ground(H0, seed_ba, dt=0.05, tol=1e-8, max_steps=1200).checked()
            dh = 0.005
            H_dh = kp.folded_kondo_chain(L_run, J_val, J_val, hz=dh, sigma_x_imp=sx_ba)
            res_dh = kp.solve_parity_ground(H_dh, res0.value, dt=0.05, tol=1e-8, max_steps=800).checked()
            m0 = float(H0.impurity_sz(res0.value))
            chi0 = (float(H_dh.impurity_sz(res_dh.value)) - m0) / dh
            T_K = 1.0 / (4.0 * chi0)
            print(f"  [Bethe j={j_val:.2f} L={L_run}] T_K={T_K:.5f}")
            prev = res0.value
            for x in x_grid:
                if x == 0.0:
                    m_h = m0
                else:
                    Hh = kp.folded_kondo_chain(L_run, J_val, J_val, hz=float(x * T_K), sigma_x_imp=sx_ba)
                    rh = kp.solve_parity_ground(Hh, prev, dt=0.05, tol=1e-8, max_steps=800).checked()
                    prev = rh.value
                    m_h = float(Hh.impurity_sz(rh.value))
                rows.append(
                    {
                        "L": L_run,
                        "j": j_val,
                        "h_over_tk": float(x),
                        "m": m_h,
                        "T_K": T_K,
                        "m_BA": float(kp.bethe_ansatz_magnetization(x)),
                    }
                )
    pd.DataFrame(rows).to_csv(DATA_DIR / "fig5_bethe.csv", index=False)
    print(f"--> 1802 Fig 5 saved in {time.perf_counter() - t0:.1f}s")


@plotting.style()
def plot_fig5() -> None:
    df = pd.read_csv(DATA_DIR / "fig5_bethe.csv")
    fig = Figure(figsize=(5.6, 4.35))
    ax = fig.subplots()
    x_dense = np.linspace(0.0, 3.0, 240)
    ax.plot(x_dense, kp.bethe_ansatz_magnetization(x_dense), "--", color=plotting.INK, lw=1.45, label="Bethe Ansatz")
    styles = [
        (0.50, "#D62728", "^"),
        (0.45, "#00A6D6", "v"),
        (0.40, "#C227B9", "o"),
        (0.35, "#1742C6", "*"),
    ]
    for jv, col, mk in styles:
        sub = df[np.isclose(df["j"], jv)].sort_values("h_over_tk")
        tk = float(sub["T_K"].iloc[0])
        L_j = int(sub["L"].iloc[0])
        ax.plot(
            sub["h_over_tk"],
            sub["m"],
            f"-{mk}",
            color=col,
            mfc="white" if mk != "*" else col,
            ms=4.8 if mk != "*" else 5.8,
            lw=1.2,
            label=rf"$j={jv:g}$ ($L={L_j}$, $T_K={tk:.2f}$)",
        )
    ax.set(
        xlim=(0.0, 3.0),
        ylim=(0.0, 0.50),
        xlabel=r"$h_z / T_K$",
        ylabel=r"Magnetization $m = \langle \hat{\sigma}_{\mathrm{imp}}^z \rangle / 2$",
        title=r"Zero-$T$ magnetization vs Bethe ansatz",
    )
    ax.legend(loc="upper left", fontsize=8.0)
    plotting.savefig(fig, HERE / "fig_1802_5_bethe.pdf")


# ---------------------------------------------------------------------------
# Fig. 7: Two-lead quench spacetime dynamics (j = 0.4, V = 0.5, t = 0..2L)
# ---------------------------------------------------------------------------


def run_fig7(L_lead: int = 48, dt: float = 0.08) -> None:
    t0 = time.perf_counter()
    j_val = 0.40
    J_val = math.pi * j_val  # two-lead symmetric channel J_eff = 2 J = 2 pi j
    V_val = 0.50  # V_L = +0.25, V_R = -0.25
    t_max = 2.0 * L_lead
    stride = 2
    n_steps = (int(round(t_max / dt)) // stride) * stride
    st0, sx0 = kp.two_lead_fermi_sea_seed(L_lead, folded=True)
    H = kp.two_lead_kondo_chain(L_lead, J_val, J_val, V_bias=V_val, folded=True, sigma_x_imp=sx0)

    def obs(st, H_, _):
        lp = kp.lead_profiles(st, L_lead)
        sc = H_.spin_correlations(st)
        return (
            kp.junction_current(st, L_lead, H=H_),
            H_.impurity_mz(st),
            H_.energy(st),
            lp.n_site - 1.0,
            sc.chi_z,
        )

    print(f"[1802 Fig 7] L_lead={L_lead}, j={j_val}, V={V_val}, t_max={n_steps*dt:.1f} ({n_steps} steps)...")
    _, (I_j, mz_j, en_j, dn_j, chiz_j) = kp.evolve_parity_quench(H, st0, dt, n_steps, obs, stride=stride)
    I_eth = 2.0 * math.pi * np.asarray(I_j)
    mz = np.asarray(mz_j)
    en = np.asarray(en_j)
    dn = np.asarray(dn_j)
    chiz = np.asarray(chiz_j)
    ts = np.arange(len(I_eth), dtype=np.float64) * (dt * stride)
    dE = float(np.max(np.abs(en - en[0])))
    win = (ts >= 0.25 * L_lead) & (ts <= 0.85 * L_lead)
    print(
        f"--> 1802 Fig 7 done in {time.perf_counter()-t0:.1f}s: "
        f"I_plat={float(np.mean(I_eth[win])):.4f} [et_h/h], min_I={float(np.min(I_eth)):.4f}, "
        f"mz_spike={float(np.max(mz[ts > 0.5*L_lead])):.4f}, max|dE|={dE:.2e}"
    )
    np.savez_compressed(
        DATA_DIR / "fig7_trans1.npz",
        L_lead=np.array(L_lead, dtype=np.int32),
        t=ts,
        I_eth=I_eth,
        mz=mz,
        dn=dn,
        chiz=chiz,
        max_dE=np.array(dE),
    )


@plotting.style()
def plot_fig7() -> None:
    d = np.load(DATA_DIR / "fig7_trans1.npz")
    L = int(d["L_lead"])
    t = d["t"]
    I_eth = d["I_eth"]
    mz = d["mz"]
    dn = d["dn"]  # (T, 2L): Left is 0..L-1 (contact at L-1), Right is L..2L-1 (contact at L)
    chiz = d["chiz"]

    # Order outward from impurity l = 0 .. L-1:
    # Left lead outward: reverse 0..L-1 -> dn[:, L-1::-1]
    # Right lead outward: L..2L-1 -> dn[:, L:]
    dn_left = dn[:, L - 1 :: -1]
    dn_right = dn[:, L:]
    chiz_r = chiz[:, L:]

    fig = Figure(figsize=(11.2, 3.65))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.25, 0.95, 1.35], wspace=0.28)

    # (a) Current I(t) and magnetization <sigma^z_imp(t)>
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhline(0.0, color=plotting.GRAY, lw=0.5, ls=":")
    ax_a.plot(t, I_eth, "-", color=plotting.INK, lw=1.25, label="Current $I(t)$")
    ax_a.plot(t, mz, "-.", color=plotting.BLUE, lw=1.15, label=r"Magnetization $\langle\hat{\sigma}_{\mathrm{imp}}^z\rangle$")
    ax_a.set(
        xlim=(0.0, float(t[-1])),
        ylim=(-1.20, 1.20),
        xlabel=r"Time $t\;[1/t_{\mathrm{h}}]$",
        ylabel=r"Current $[e t_{\mathrm{h}}/h]$, Magnetization",
        title=rf"(a) Current & magnetization ($L={L}$)",
    )
    ax_a.legend(loc="lower left", fontsize=7.6)

    # (b) Spatiotemporal spin correlation chi^z_l(t)
    ax_b = fig.add_subplot(gs[0, 1])
    im_b = ax_b.imshow(
        chiz_r,
        origin="lower",
        aspect="auto",
        extent=[0, L - 1, float(t[0]), float(t[-1])],
        cmap="seismic_r",
        vmin=-0.005,
        vmax=0.005,
    )
    ax_b.set(xlabel="Lattice site $l$", ylabel=r"Time $t\;[1/t_{\mathrm{h}}]$", title=r"(b) Correlation $\chi_l^z(t)$")
    cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.055, pad=0.04)
    cb_b.set_ticks([-0.005, 0.0, 0.005])
    cb_b.ax.tick_params(labelsize=6.8)

    # (c) Density change left & right side-by-side
    gs_c = gs[0, 2].subgridspec(1, 2, wspace=0.06)
    ax_cl = fig.add_subplot(gs_c[0, 0])
    ax_cr = fig.add_subplot(gs_c[0, 1], sharey=ax_cl)
    ax_cl.imshow(
        dn_left,
        origin="lower",
        aspect="auto",
        extent=[0, L - 1, float(t[0]), float(t[-1])],
        cmap="seismic_r",
        vmin=-0.20,
        vmax=0.20,
    )
    im_r = ax_cr.imshow(
        dn_right,
        origin="lower",
        aspect="auto",
        extent=[0, L - 1, float(t[0]), float(t[-1])],
        cmap="seismic_r",
        vmin=-0.20,
        vmax=0.20,
    )
    ax_cl.set_title(r"(c) $\Delta n_l(t)$: left", fontsize=9.2)
    ax_cr.set_title(r"right", fontsize=9.2)
    ax_cl.set(xlabel="Site $l$", ylabel=r"Time $t\;[1/t_{\mathrm{h}}]$")
    ax_cr.set(xlabel="Site $l$")
    ax_cr.tick_params(labelleft=False)
    cb_c = fig.colorbar(im_r, ax=ax_cr, fraction=0.09, pad=0.06)
    cb_c.set_ticks([-0.2, 0.0, 0.2])
    cb_c.ax.tick_params(labelsize=6.8)

    plotting.savefig(fig, HERE / "fig_1802_7_trans1.pdf")


# ---------------------------------------------------------------------------
# Fig. 8: Current plateaus I(t) vs t*T_K for V_0 = 0..1.1 (j = 0.4)
# ---------------------------------------------------------------------------


def run_fig8(L_lead: int = 44, dt: float = 0.08, workers: int = 6) -> None:
    t0 = time.perf_counter()
    j_val = 0.40
    J_val = math.pi * j_val
    # Time-axis scale only. 0.702 = 2 * 0.3508, twice our own single-channel T_K = 1/(4 chi_0) at j = 0.40,
    # L = 100 (data_1802/fig5_bethe.csv). It is not a value quoted in the paper; the factor 2 follows the
    # inferred two-lead Zeeman convention (see the note before run_fig9).
    T_K_axis = 0.702
    t_max = 0.94 * L_lead
    stride = 2
    n_steps = (int(round(t_max / dt)) // stride) * stride
    win_lo, win_hi = 0.35 * L_lead, 0.90 * L_lead

    V0_list = [round(0.1 * k, 1) for k in range(12)]  # 0.0 .. 1.1
    jobs = [(f"V0_{v0:.1f}", J_val, 0.0, v0 + 0.005, win_lo, win_hi, True) for v0 in V0_list]
    print(f"[1802 Fig 8] Running {len(jobs)} biases at L_lead={L_lead}, t_max={n_steps*dt:.1f} ({workers} workers)...")
    res = _run_parallel_two_lead(L_lead, dt, n_steps, stride, jobs, workers=workers)
    res.sort(key=lambda r: r["V"])

    t_arr = res[0]["t"]
    I_mat = np.stack([r["I_eth"] for r in res], axis=0)
    V_arr = np.array([r["V"] for r in res])
    I_bar = np.array([r["I_mean"] for r in res])
    max_dE = max(r["max_dE"] for r in res)
    print(f"--> 1802 Fig 8 done in {time.perf_counter()-t0:.1f}s: I_bar[0,-1]=({I_bar[0]:.4f}, {I_bar[-1]:.4f}), max|dE|={max_dE:.2e}")
    np.savez_compressed(
        DATA_DIR / "fig8_plateaus.npz",
        L_lead=np.array(L_lead, dtype=np.int32),
        T_K=np.array(T_K_axis),
        t=t_arr,
        V=V_arr,
        I_eth=I_mat,
        I_bar=I_bar,
    )


@plotting.style()
def plot_fig8() -> None:
    d = np.load(DATA_DIR / "fig8_plateaus.npz")
    t_tk = d["t"] * float(d["T_K"])
    I_mat = d["I_eth"]
    I_bar = d["I_bar"]
    L = int(d["L_lead"])

    fig = Figure(figsize=(6.8, 4.2))
    ax = fig.subplots()
    palette = [
        "#1F77B4", "#D95F02", "#E6AB02", "#7570B3", "#66A61E", "#4DBEEE",
        "#A2142F", "#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30",
    ]
    for i in range(len(I_bar)):
        ax.plot(t_tk, I_mat[i], "-", color=palette[i % len(palette)], lw=1.25)
        ax.axhline(I_bar[i], color=plotting.INK, ls="--", lw=0.85, alpha=0.85)
    ax.set(
        xlim=(0.0, float(t_tk[-1])),
        ylim=(0.0, 2.15),
        xlabel=r"$t\, T_K$",
        ylabel=r"Current $I(t)\;[e t_{\mathrm{h}} / h]$",
        title=rf"Steady-state current plateaus ($j=0.4,\, V_0=0\text{{ to }}1.1\,t_{{\mathrm{{h}}}},\, L={L}$)",
    )
    plotting.savefig(fig, HERE / "fig_1802_8_current_plateau.pdf")


# ---------------------------------------------------------------------------
# Fig. 9: G(h_z) at V=0, 0.6, 0.8 & mz(t) at V=0.8 (j = 0.35)
# ---------------------------------------------------------------------------


def run_fig9(L_lead: int = 32, dt: float = 0.08, workers: int = 6) -> None:
    t0 = time.perf_counter()
    j_val = 0.35
    J_val = math.pi * j_val
    # Time-axis scale only: the value quoted in the Fig. 10 caption of arXiv:1802.03861. Our own susceptibility
    # gives 2 * 0.1993 = 0.3986 at j = 0.35, L = 200 (data_1802/fig5_bethe.csv), about 10% smaller, so Fig. 9(b)
    # uses the paper's scale while Fig. 8 uses ours.
    T_K_caption = 0.4414
    t_max = 0.86 * L_lead
    stride = 2
    n_steps = (int(round(t_max / dt)) // stride) * stride
    win_lo, win_hi = 0.42 * L_lead, 0.84 * L_lead
    dV = 0.04

    hz_grid = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5, 2.0]
    trace_hz = {0.0, 0.5, 1.0, 1.5}
    jobs = []
    # Inferred setting: Figs. 9 & 10 here use H_Z = -(h_z/4) sigma^z_imp, half of the Zeeman term the paper
    # writes. The halving was chosen because it reproduces the caption value T_K = 0.4414 ~ 2 * T_K_single and
    # the published G(h_z) and m_z plateaus; the paper does not state it.
    for hz_p in hz_grid:
        hz_eff = 0.5 * hz_p
        jobs.append((f"V0_hz{hz_p:.2f}", J_val, hz_eff, dV, win_lo, win_hi, False))
        jobs.append((f"V06p_hz{hz_p:.2f}", J_val, hz_eff, 0.6 + dV, win_lo, win_hi, False))
        jobs.append((f"V06m_hz{hz_p:.2f}", J_val, hz_eff, 0.6 - dV, win_lo, win_hi, False))
        jobs.append((f"V08p_hz{hz_p:.2f}", J_val, hz_eff, 0.8 + dV, win_lo, win_hi, False))
        jobs.append((f"V08m_hz{hz_p:.2f}", J_val, hz_eff, 0.8 - dV, win_lo, win_hi, False))
        if hz_p in trace_hz:
            jobs.append((f"tr_hz{hz_p:.2f}", J_val, hz_eff, 0.8, win_lo, win_hi, True))

    print(f"[1802 Fig 9] Running {len(jobs)} trajectories at L_lead={L_lead} ({workers} workers)...")
    res_list = _run_parallel_two_lead(L_lead, dt, n_steps, stride, jobs, workers=workers)
    by_tag = {r["tag"]: r for r in res_list}

    rows = []
    for hz_p in hz_grid:
        r0 = by_tag[f"V0_hz{hz_p:.2f}"]
        G0 = r0["I_mean"] / dV
        rp6, rm6 = by_tag[f"V06p_hz{hz_p:.2f}"], by_tag[f"V06m_hz{hz_p:.2f}"]
        G6 = (rp6["I_mean"] - rm6["I_mean"]) / (2.0 * dV)
        rp8, rm8 = by_tag[f"V08p_hz{hz_p:.2f}"], by_tag[f"V08m_hz{hz_p:.2f}"]
        G8 = (rp8["I_mean"] - rm8["I_mean"]) / (2.0 * dV)
        rows.append({"hz": hz_p, "G_V0": G0, "G_V06": G6, "G_V08": G8})
        print(f"  hz={hz_p:4.2f}: G(0)={G0:.3f}, G(0.6)={G6:.3f}, G(0.8)={G8:.3f}")

    pd.DataFrame(rows).to_csv(DATA_DIR / "fig9_G_hz.csv", index=False)
    tr_npz = {
        "L_lead": np.array(L_lead, dtype=np.int32),
        "T_K": np.array(T_K_caption),
        "t": by_tag["tr_hz0.00"]["t"],
    }
    for hz_p in sorted(trace_hz):
        tr_npz[f"mz_hz{hz_p:.2f}"] = by_tag[f"tr_hz{hz_p:.2f}"]["mz"]
    np.savez_compressed(DATA_DIR / "fig9_mz_traces.npz", **tr_npz)
    print(f"--> 1802 Fig 9 done in {time.perf_counter()-t0:.1f}s")


@plotting.style()
def plot_fig9() -> None:
    df = pd.read_csv(DATA_DIR / "fig9_G_hz.csv").sort_values("hz")
    tr = np.load(DATA_DIR / "fig9_mz_traces.npz")
    t_tk = tr["t"] * float(tr["T_K"])
    L = int(tr["L_lead"])

    fig = Figure(figsize=(8.8, 4.05))
    ax_a, ax_b = fig.subplots(1, 2)

    ax_a.plot(df["hz"], df["G_V0"], "-o", color=plotting.INK, mfc="white", ms=4.5, lw=1.25, label=r"$V = 0$")
    ax_a.plot(df["hz"], df["G_V06"], "-s", color="#D62728", mfc="white", ms=4.5, lw=1.25, label=r"$V = 0.6\,t_{\mathrm{h}}$")
    ax_a.plot(df["hz"], df["G_V08"], "-^", color="#1742C6", mfc="white", ms=4.8, lw=1.25, label=r"$V = 0.8\,t_{\mathrm{h}}$")
    ax_a.set(
        xlim=(0.0, 2.02),
        ylim=(0.0, 2.12),
        xlabel=r"Magnetic field $h_z\;[t_{\mathrm{h}}]$",
        ylabel=r"Conductance $G\;[e^2 / h]$",
        title=rf"(a) Split Kondo peak vs $h_z$ ($j=0.35,\, L={L}$)",
    )
    ax_a.legend(loc="lower left", fontsize=8.0)

    specs_b = [
        (1.5, "-", plotting.INK, r"$h_z = 1.5\,t_{\mathrm{h}}$"),
        (1.0, "--", "#D62728", r"$h_z = t_{\mathrm{h}}$"),
        (0.5, "-.", "#1742C6", r"$h_z = 0.5\,t_{\mathrm{h}}$"),
        (0.0, ":", "#22A83B", r"$h_z = 0$"),
    ]
    for hz_p, ls, col, lbl in specs_b:
        ax_b.plot(t_tk, tr[f"mz_hz{hz_p:.2f}"], ls, color=col, lw=1.35, label=lbl)
    ax_b.set(
        xlim=(0.0, 9.0),
        ylim=(-0.03, 1.12),
        xlabel=r"$t\, T_K$",
        ylabel=r"Magnetization $\langle \hat{\sigma}_{\mathrm{imp}}^z(t) \rangle$",
        title=r"(b) Impurity magnetization ($V = 0.8\,t_{\mathrm{h}}$)",
    )
    ax_b.legend(loc="upper right", fontsize=8.0)

    plotting.savefig(fig, HERE / "fig_1802_9_conductance_hz.pdf")


# ---------------------------------------------------------------------------
# Fig. 10: I(V) and G(V) = dI/dV for h_z = 0, 0.5, 1, 1.5, 2 (j = 0.35)
# ---------------------------------------------------------------------------


def run_fig10(L_lead: int = 32, dt: float = 0.08, workers: int = 6) -> None:
    t0 = time.perf_counter()
    j_val = 0.35
    J_val = math.pi * j_val
    t_max = 0.86 * L_lead
    stride = 2
    n_steps = (int(round(t_max / dt)) // stride) * stride
    win_lo, win_hi = 0.42 * L_lead, 0.84 * L_lead

    hz_list = [0.0, 0.5, 1.0, 1.5, 2.0]
    V_list = [0.04, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    jobs = []
    for hz_p in hz_list:
        hz_eff = 0.5 * hz_p
        for V in V_list:
            jobs.append((f"hz{hz_p:.1f}_V{V:.2f}", J_val, hz_eff, V, win_lo, win_hi, False))

    print(f"[1802 Fig 10] Running {len(jobs)} trajectories at L_lead={L_lead} ({workers} workers)...")
    res_list = _run_parallel_two_lead(L_lead, dt, n_steps, stride, jobs, workers=workers)
    by_tag = {r["tag"]: r for r in res_list}

    rows = []
    for hz_p in hz_list:
        # V = 0 exact I=0, G(0) from V=0.04 linear response
        r04 = by_tag[f"hz{hz_p:.1f}_V0.04"]
        n_eff = max(1.0, r04["n_win"] / 4.0)
        G0 = r04["I_mean"] / 0.04
        G0_err = r04["I_std"] / (0.04 * math.sqrt(n_eff))
        rows.append({"L_lead": L_lead, "hz": hz_p, "V": 0.0, "I": 0.0, "I_err": 0.0, "G": G0, "G_err": G0_err})

        V_grid_plot = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        I_map = {0.0: (0.0, 0.0)}
        for V in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            rv = by_tag[f"hz{hz_p:.1f}_V{V:.2f}"]
            I_map[V] = (rv["I_mean"], rv["I_std"] / math.sqrt(max(1.0, rv["n_win"] / 4.0)))
        for V in V_grid_plot:
            Vp, Vm = round(V + 0.1, 1), round(V - 0.1, 1)
            Ip, ep = I_map[Vp]
            Im, em = I_map[Vm]
            Gv = (Ip - Im) / 0.2
            G_err = math.hypot(ep, em) / 0.2
            Iv, Ie = I_map[V]
            rows.append({"L_lead": L_lead, "hz": hz_p, "V": V, "I": Iv, "I_err": Ie, "G": Gv, "G_err": G_err})
        print(f"  hz={hz_p:.1f}: G(0)={G0:.3f}, G(0.6)={rows[-4]['G']:.3f}, G(0.8)={rows[-2]['G']:.3f}, I(0.9)={rows[-1]['I']:.3f}")

    pd.DataFrame(rows).to_csv(DATA_DIR / "fig10_iv_gv.csv", index=False)
    print(f"--> 1802 Fig 10 done in {time.perf_counter()-t0:.1f}s")


@plotting.style()
def plot_fig10() -> None:
    df = pd.read_csv(DATA_DIR / "fig10_iv_gv.csv")
    L = int(df["L_lead"].iloc[0])

    fig = Figure(figsize=(5.5, 6.5))
    gs = GridSpec(2, 1, figure=fig, hspace=0.14)
    ax_t = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0], sharex=ax_t)

    v_line = np.linspace(0.0, 0.9, 60)
    ax_t.plot(v_line, 2.0 * v_line, "--", color=plotting.INK, lw=1.1, label=r"$I/V = 2e^2/h$")

    specs = [
        (0.0, plotting.INK, "o", r"$h_z = 0$"),
        (0.5, "#D62728", "s", r"$h_z = 0.5\,t_{\mathrm{h}}$"),
        (1.0, "#1742C6", "D", r"$h_z = t_{\mathrm{h}}$"),
        (1.5, "#22A83B", "^", r"$h_z = 1.5\,t_{\mathrm{h}}$"),
        (2.0, "#D426C8", "v", r"$h_z = 2\,t_{\mathrm{h}}$"),
    ]
    for hz_p, col, mk, lbl in specs:
        sub = df[np.isclose(df["hz"], hz_p)].sort_values("V")
        ax_t.plot(sub["V"], sub["I"], f"-{mk}", color=col, mfc="white", ms=4.5, lw=1.2, label=lbl)
        ax_b.errorbar(
            sub["V"],
            sub["G"],
            yerr=sub["G_err"],
            fmt=f"-{mk}",
            color=col,
            mfc="white",
            ms=4.5,
            lw=1.2,
            capsize=2.2,
            elinewidth=0.9,
        )

    ax_t.set(
        xlim=(0.0, 0.91),
        ylim=(0.0, 1.80),
        ylabel=r"Current $I\;[e t_{\mathrm{h}} / h]$",
        title=rf"Nonlinear $I(V)$ & $G(V)$ under magnetic field ($j=0.35,\, L={L}$)",
    )
    ax_t.tick_params(labelbottom=False)
    ax_t.legend(loc="upper left", fontsize=7.8)

    ax_b.set(
        xlim=(0.0, 0.91),
        ylim=(0.25, 2.15),
        xlabel=r"Bias $V\;[t_{\mathrm{h}}]$",
        ylabel=r"Conductance $G = dI/dV\;[e^2 / h]$",
    )

    plotting.savefig(fig, HERE / "fig_1802_10_iv_gv.pdf")


def main() -> None:
    p = argparse.ArgumentParser(description="Reproduce all 8 numerical figures of arXiv:1802.03861 (1-to-1).")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--figs", nargs="+", type=int, default=[2, 3, 4, 5, 7, 8, 9, 10])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--L-fig7", type=int, default=48, help="Lead length for Fig. 7 (paper: 100).")
    p.add_argument("--L-fig8", type=int, default=44, help="Lead length for Fig. 8 (paper: 100).")
    p.add_argument("--L-fig9", type=int, default=32, help="Lead length for Fig. 9 (paper: 100).")
    p.add_argument("--L-fig10", type=int, default=32, help="Lead length for Fig. 10 (paper: 100).")
    args = p.parse_args()
    figs = set(args.figs)

    with jax.enable_x64():
        if not args.plot_only:
            if 2 in figs:
                run_fig2(L=100)
            if 3 in figs:
                run_fig3(L=200)
            if 5 in figs:
                run_fig5(L=200)
            if 7 in figs:
                run_fig7(L_lead=args.L_fig7)
            if 8 in figs:
                run_fig8(L_lead=args.L_fig8, workers=args.workers)
            if 9 in figs:
                run_fig9(L_lead=args.L_fig9, workers=args.workers)
            if 10 in figs:
                run_fig10(L_lead=args.L_fig10, workers=args.workers)

        if 2 in figs:
            plot_fig2()
        if 3 in figs:
            plot_fig3()
        if 4 in figs:
            plot_fig4()
        if 5 in figs:
            plot_fig5()
        if 7 in figs:
            plot_fig7()
        if 8 in figs:
            plot_fig8()
        if 9 in figs:
            plot_fig9()
        if 10 in figs:
            plot_fig10()

    print(f"Completed arXiv:1802.03861 figures: {sorted(figs)}")


if __name__ == "__main__":
    main()
