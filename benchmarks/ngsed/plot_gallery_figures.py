"""Generate clean 1-to-1 gallery WebP figures for wang_2020_ngsed.md from saved CSVs.

Reads:
  - benchmarks/ngsed/fig1_holstein.csv
  - benchmarks/ngsed/fig2_hh_phase_diagram.csv
  - benchmarks/ngsed/fig3_td_ngsed_pump.csv

Writes (under docs/assets/benchmarks/wang_2020_ngsed/):
  - repro_1910_fig2_convergence.webp   (1910.01792 Fig. 2 + 2x2 Fock ED validation)
  - repro_1910_fig3_holstein.webp      (1910.01792 Fig. 3 pure Holstein crossover)
  - repro_fig2_hh_phase_diagram.webp   (1910.01792 Fig. 8 phase diagram & hero thumbnail)
  - repro_1910_fig6_vq.webp            (1910.01792 Fig. 6 momentum-resolved screening)
  - repro_2101_fig5_edbenchmark.webp   (2101.03495 Fig. 5 pump benchmark vs Fock ED)
  - repro_2101_fig2_dynamics.webp      (2101.03495 Fig. 2 CDW melting & fluctuating pairing)
"""

from __future__ import annotations

import csv
import math
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "wang_2020_ngsed"


def _load_csv(path: Path, int_cols: set[str], str_cols: set[str]) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", newline="") as fh:
        for row in csv.DictReader(fh):
            parsed: dict = {}
            for k, v in row.items():
                if k in str_cols:
                    parsed[k] = v
                elif k in int_cols:
                    parsed[k] = int(v)
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows


def _save_webp(fig: plt.Figure, dst: Path) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / f"{dst.stem}.pdf"
        plotting.savepdf(fig, pdf_path)
        plt.close(fig)
        render_figure_to_webp(pdf_path, dst, dpi=220, max_width=1400)


def plot_1910_fig2(rows: list[dict]) -> None:
    """arXiv:1910.01792 Fig. 2 — NGSED convergence and 2x2 exact Fock ED validation."""
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4))
        ax_a, ax_b, ax_c, ax_d = axes.ravel()

        u_styles = [
            (10.0, plotting.BLUE, "^", r"$u = 10$ (AFM)"),
            (5.0, plotting.GOLD, "s", r"$u = 5$ (crossover)"),
            (0.0, plotting.RUST, "o", r"$u = 0$ (CDW)"),
        ]

        # (a) Ground energy per site vs outer iteration (direct analog of Fig. 2a)
        for u_val, col, mk, lbl in u_styles:
            sub = [r for r in rows if r["panel"] == "b_convergence" and abs(r["u"] - u_val) < 1e-9]
            ks = [r["iter"] for r in sub]
            es = [r["E_per_site"] for r in sub]
            ax_a.plot(ks, es, f"-{mk}", color=col, ms=3.8, label=lbl)
        ax_a.set_xlabel(r"NGSED outer iteration $k$")
        ax_a.set_ylabel(r"Ground energy $E / (N t)$")
        ax_a.set_title(r"(a) Energy evolution ($8$-site, $\lambda=2, \omega=5t$)")
        ax_a.set_xlim(0.5, 13.5)
        ax_a.set_ylim(-4.65, -2.25)
        ax_a.legend(loc="center right", fontsize=7.6)

        # (b) Monotone convergence residual on log scale
        for u_val, col, mk, lbl in u_styles:
            sub = [r for r in rows if r["panel"] == "b_convergence" and abs(r["u"] - u_val) < 1e-9]
            ks = [r["iter"] for r in sub if r["dE_iter"] > 1e-14]
            des = [r["dE_iter"] for r in sub if r["dE_iter"] > 1e-14]
            if ks:
                ax_b.semilogy(ks, des, f"-{mk}", color=col, ms=3.8, label=lbl)
        ax_b.set_xlabel(r"NGSED outer iteration $k$")
        ax_b.set_ylabel(r"$(E^{(k)} - E^*) / (N t)$")
        ax_b.set_title(r"(b) Monotone variational convergence")
        ax_b.set_xlim(0.5, 11.5)
        ax_b.set_ylim(1e-13, 1.0)
        ax_b.legend(loc="upper right", fontsize=7.6)

        # (c) Exact coupled Fock ED vs NGSED energy on 2x2 (u = 2)
        pal_om = {0.5: plotting.RUST, 1.0: plotting.GOLD, 5.0: plotting.BLUE}
        for om, lbl in [(0.5, r"$\omega=0.5t$"), (1.0, r"$\omega=t$"), (5.0, r"$\omega=5t$")]:
            sub4 = [r for r in rows if r["panel"] == "a_ed_2x2" and abs(r["omega"] - om) < 1e-9]
            lams = [r["lambda"] for r in sub4]
            col = pal_om[om]
            ax_c.plot(lams, [r["E_per_site"] for r in sub4], "-", color=col, label=f"NGSED {lbl}")
            ax_c.plot(
                lams,
                [r["E_ed_per_site"] for r in sub4],
                "o",
                color=col,
                mfc="white",
                ms=4.5,
                mew=1.0,
                label=f"ED {lbl}",
            )
        ax_c.set_xlabel(r"$\lambda = g^2 / (t \omega)$")
        ax_c.set_ylabel(r"Ground energy $E / (N t)$")
        ax_c.set_title(r"(c) Exact Fock ED vs. NGSED ($2\times 2$, $u=2$)")
        ax_c.legend(ncol=2, loc="lower left", fontsize=7.1, columnspacing=0.9, handlelength=1.4)

        # (d) Exact Fock ED vs NGSED dressed pairing on 2x2 (omega = 5t)
        sub_hi = [r for r in rows if r["panel"] == "a_ed_2x2" and abs(r["omega"] - 5.0) < 1e-9]
        l_hi = [r["lambda"] for r in sub_hi]
        ax_d.plot(l_hi, [r["P_s"] for r in sub_hi], "-", color=plotting.BLUE, lw=1.3, label=r"NGSED $P_s$")
        ax_d.plot(
            l_hi,
            [r["P_s_ed"] for r in sub_hi],
            "o",
            color=plotting.BLUE,
            mfc="white",
            ms=4.6,
            mew=1.0,
            label=r"Fock ED $P_s$",
        )
        ax_d.plot(l_hi, [r["P_d"] for r in sub_hi], "-", color=plotting.RUST, lw=1.3, label=r"NGSED $P_d$")
        ax_d.plot(
            l_hi,
            [r["P_d_ed"] for r in sub_hi],
            "s",
            color=plotting.RUST,
            mfc="white",
            ms=4.6,
            mew=1.0,
            label=r"Fock ED $P_d$",
        )
        ax_d.set_xlabel(r"$\lambda = g^2 / (t \omega)$")
        ax_d.set_ylabel(r"Dressed pairing $P_s,\; P_d$")
        ax_d.set_title(r"(d) Dressed pairing validation ($2\times 2$, $\omega=5t$)")
        ax_d.set_ylim(-0.15, 4.35)
        ax_d.legend(loc="center right", fontsize=7.6)

        _save_webp(fig, ASSETS_DIR / "repro_1910_fig2_convergence.webp")


def plot_1910_fig3(rows: list[dict]) -> None:
    """arXiv:1910.01792 Fig. 3 — Pure Holstein (u = 0) CDW order and energy vs lambda."""
    with plotting.style():
        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(5.8, 6.8), sharex=True)

        pal_om = {
            0.2: plotting.PLUM,
            0.5: plotting.RUST,
            1.0: plotting.GOLD,
            5.0: plotting.BLUE,
            -1.0: plotting.INK,
        }
        om_labels = [
            (0.2, r"$\omega = 0.2t$", "-"),
            (0.5, r"$\omega = 0.5t$", "-"),
            (1.0, r"$\omega = t$", "-"),
            (5.0, r"$\omega = 5t$", "-"),
            (-1.0, r"$\omega = \infty$ (attr. Hubbard)", "--"),
        ]

        sub10_1 = [r for r in rows if r["panel"] == "cd_holstein_10site" and abs(r["omega"] - 1.0) < 1e-9]
        sub10_5 = [r for r in rows if r["panel"] == "cd_holstein_10site" and abs(r["omega"] - 5.0) < 1e-9]

        # (a) Charge structure factor N(pi, pi) / N (matches published Fig. 3a on top)
        for om, lbl, ls in om_labels:
            sub = [r for r in rows if r["panel"] == "cd_holstein_main" and abs(r["omega"] - om) < 1e-9]
            lams = [r["lambda"] for r in sub]
            ax_top.plot(lams, [r["N_pi"] / r["N"] for r in sub], ls, color=pal_om[om], lw=1.35, label=lbl)
        if sub10_1:
            ax_top.plot(
                [r["lambda"] for r in sub10_1],
                [r["N_pi"] / r["N"] for r in sub10_1],
                "o",
                color=pal_om[1.0],
                mfc="white",
                ms=4.8,
                mew=1.1,
                label=r"10-site ($\omega=t$)",
            )
        if sub10_5:
            ax_top.plot(
                [r["lambda"] for r in sub10_5],
                [r["N_pi"] / r["N"] for r in sub10_5],
                "s",
                color=pal_om[5.0],
                mfc="white",
                ms=4.8,
                mew=1.1,
                label=r"10-site ($\omega=5t$)",
            )
        ax_top.set_ylabel(r"CDW order parameter $N(\pi,\pi) / N$")
        ax_top.set_title(r"(a) Charge structure factor ($u = 0$, $8$- & $10$-site)")
        ax_top.set_ylim(-0.03, 1.05)
        ax_top.legend(loc="lower right", ncol=2, fontsize=7.4, columnspacing=0.9)

        # (b) Average energy per site E / (N t) (matches published Fig. 3b on bottom)
        for om, lbl, ls in om_labels:
            sub = [r for r in rows if r["panel"] == "cd_holstein_main" and abs(r["omega"] - om) < 1e-9]
            lams = [r["lambda"] for r in sub]
            ax_bot.plot(lams, [r["E_per_site"] for r in sub], ls, color=pal_om[om], lw=1.35, label=lbl)
        if sub10_1:
            ax_bot.plot(
                [r["lambda"] for r in sub10_1],
                [r["E_per_site"] for r in sub10_1],
                "o",
                color=pal_om[1.0],
                mfc="white",
                ms=4.8,
                mew=1.1,
                label=r"10-site ($\omega=t$)",
            )
        if sub10_5:
            ax_bot.plot(
                [r["lambda"] for r in sub10_5],
                [r["E_per_site"] for r in sub10_5],
                "s",
                color=pal_om[5.0],
                mfc="white",
                ms=4.8,
                mew=1.1,
                label=r"10-site ($\omega=5t$)",
            )
        ax_bot.set_xlabel(r"$\lambda = g^2 / (t \omega)$")
        ax_bot.set_ylabel(r"Average energy $E / (N t)$")
        ax_bot.set_title(r"(b) Pure Holstein ground-state energy ($u = 0$)")
        ax_bot.legend(loc="lower left", fontsize=7.4)

        _save_webp(fig, ASSETS_DIR / "repro_1910_fig3_holstein.webp")


def plot_1910_fig8_hero(rows: list[dict]) -> None:
    """arXiv:1910.01792 Fig. 8 — Phase diagram, AFM-CDW crossings, and pairing peak.

    Saved at the canonical hero path ``repro_fig2_hh_phase_diagram.webp``.
    """
    with plotting.style():
        fig = plt.figure(figsize=(8.4, 6.4))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0])
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, :])

        # --- (a) 2D phase map of [N(pi,pi) - S(pi,pi)] / N at omega = 5t ---
        sub_a = [r for r in rows if r["panel"] == "a_map_w5"]
        us = np.array(sorted({r["u"] for r in sub_a}))
        lams = np.array(sorted({r["lambda"] for r in sub_a}))
        u_idx = {val: i for i, val in enumerate(us)}
        l_idx = {val: i for i, val in enumerate(lams)}
        diff_mat = np.zeros((len(lams), len(us)))
        sum_mat = np.zeros((len(lams), len(us)))
        for r in sub_a:
            i, j = l_idx[r["lambda"]], u_idx[r["u"]]
            diff_mat[i, j] = (r["N_pi"] - r["S_pi"]) / r["N"]
            sum_mat[i, j] = max(r["N_pi"], r["S_pi"]) / r["N"]

        im = ax_a.pcolormesh(us, lams, diff_mat, shading="gouraud", **plotting.signed_colors())
        cbar = fig.colorbar(im, ax=ax_a, pad=0.02, shrink=0.94)
        cbar.set_label(r"$[N(\pi,\pi) - S(\pi,\pi)] / N$", fontsize=8)
        cbar.ax.tick_params(labelsize=7.5)

        lam_line = np.linspace(lams[0], lams[-1], 100)
        ax_a.plot(2.0 * lam_line, lam_line, "--", color=plotting.INK, lw=1.1, label=r"$u = 2\lambda$ ($\omega\to\infty$)")
        ax_a.contour(us, lams, diff_mat, levels=[0.0], colors=[plotting.INK], linewidths=[1.4])
        ax_a.plot([], [], "-", color=plotting.INK, lw=1.4, label=r"$N(\pi,\pi) = S(\pi,\pi)$")
        ax_a.contour(us, lams, sum_mat, levels=[0.16], colors=[plotting.TEAL], linestyles=[":"], linewidths=[1.25])
        ax_a.plot([], [], ":", color=plotting.TEAL, lw=1.25, label=r"Crossover window")

        ax_a.text(1.2, 3.85, "CDW", color="white", fontsize=9.5, fontweight="bold")
        ax_a.text(7.3, 2.35, "AFM", color=plotting.INK, fontsize=9.5, fontweight="bold")
        ax_a.set_xlim(us[0], us[-1])
        ax_a.set_ylim(lams[0], lams[-1])
        ax_a.set_xlabel(r"$u = U / t$")
        ax_a.set_ylabel(r"$\lambda = g^2 / (t \omega)$")
        n_sites = int(sub_a[0]["N"])
        bc_lbl = "APBC" if "apbc" in str(sub_a[0]["lattice"]).lower() else "PBC"
        ax_a.set_title(rf"(a) Phase diagram (${n_sites}$-site {bc_lbl}, $\omega = 5t$)")
        ax_a.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

        # --- (b) AFM-CDW crossings shifted strictly below u = 2*lambda ---
        cut_pal = {
            (5.0, 1.0): (plotting.BLUE, r"$\lambda=1, \omega=5t$"),
            (5.0, 2.0): (plotting.TEAL, r"$\lambda=2, \omega=5t$"),
            (5.0, 4.0): (plotting.RUST, r"$\lambda=4, \omega=5t$"),
            (1.0, 2.0): (plotting.PLUM, r"$\lambda=2, \omega=t$"),
        }
        ax_b.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.9)
        for (om_c, lam_c), (col, lbl) in cut_pal.items():
            tag = "bc_cut_w5" if om_c > 2.0 else "bc_cut_w1"
            sub = [r for r in rows if r["panel"] == tag and abs(r["lambda"] - lam_c) < 1e-9]
            x = [r["u"] - 2.0 * lam_c for r in sub]
            ax_b.plot(x, [r["N_pi"] / r["N"] for r in sub], "-", color=col, label=lbl)
            ax_b.plot(x, [r["S_pi"] / r["N"] for r in sub], "--", color=col)
        ax_b.plot([], [], "-", color=plotting.INK, label=r"$N(\pi,\pi)/N$ (solid)")
        ax_b.plot([], [], "--", color=plotting.INK, label=r"$S(\pi,\pi)/N$ (dashed)")
        ax_b.set_xlim(-4.2, 2.6)
        ax_b.set_ylim(0.0, 0.92)
        ax_b.set_xlabel(r"$u - 2\lambda$")
        ax_b.set_ylabel(r"Structure factor $/ N$")
        ax_b.set_title(r"(b) AFM–CDW crossings below $u = 2\lambda$")
        ax_b.legend(loc="upper right", fontsize=6.9)

        # --- (c) Full-width non-local dressed pairing & metallic excitation gap ---
        ax_c2 = ax_c.twinx()
        ax_c2.spines["top"].set_visible(False)
        ax_c2.spines["right"].set_visible(True)
        ax_c2.spines["right"].set_color(plotting.GRAY)
        ax_c2.spines["right"].set_linewidth(0.55)
        ax_c.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.9)

        for om_c, lam_c in [(5.0, 1.0), (5.0, 2.0), (5.0, 4.0), (1.0, 2.0)]:
            col, lbl = cut_pal[(om_c, lam_c)]
            tag = "bc_cut_w5" if om_c > 2.0 else "bc_cut_w1"
            sub = [r for r in rows if r["panel"] == tag and abs(r["lambda"] - lam_c) < 1e-9]
            x = [r["u"] - 2.0 * lam_c for r in sub]
            ax_c.plot(x, [r["P_s_nonlocal"] for r in sub], "-o", color=col, ms=3.0, label=lbl)
            ax_c2.plot(x, [r["gap_per_site"] for r in sub], "--", color=col, lw=1.05, alpha=0.85)
        ax_c.plot([], [], "--", color=plotting.INK, lw=1.05, label=r"$\Delta E / (N t)$ (right axis)")
        ax_c.set_xlim(-6.8, 2.6)
        ax_c.set_ylim(0.01, 0.315)
        ax_c2.set_ylim(0.0, 0.235)
        ax_c.set_xlabel(r"$u - 2\lambda$")
        ax_c.set_ylabel(r"Non-local dressed pairing $P_s - \langle n_d \rangle$")
        ax_c2.set_ylabel(r"Excitation gap $\Delta E / (N t)$", color=plotting.GRAY)
        ax_c2.tick_params(axis="y", labelsize=8, colors=plotting.GRAY)
        ax_c.set_title(r"(c) Non-local $s$-wave pairing peak & metallic excitation gap across the crossover")
        ax_c.set_zorder(ax_c2.get_zorder() + 1)
        ax_c.patch.set_visible(False)
        ax_c.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True, facecolor="white", framealpha=0.94, edgecolor="none")

        _save_webp(fig, ASSETS_DIR / "repro_fig2_hh_phase_diagram.webp")


def plot_1910_fig6(rows: list[dict]) -> None:
    """arXiv:1910.01792 Fig. 6 — Momentum-resolved screening lambda_q and U_eff(q)."""
    with plotting.style():
        fig = plt.figure(figsize=(7.8, 6.5))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15])
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, :])

        sub_d = [r for r in rows if r["panel"] == "d_momentum"]
        q_ticks = [0, 1, 2, 3]
        q_labels = [r"$(0,0)$", r"$(\frac{\pi}{2},\frac{\pi}{2})$", r"$(\pi,0)$", r"$(\pi,\pi)$"]
        d_styles = [
            ((5.0, 2.0, 0.0), plotting.RUST, "o", "-", r"$\omega=5t, u=0$ (CDW)"),
            ((5.0, 2.0, 3.4), plotting.TEAL, "s", "-", r"$\omega=5t, u=3.4$ (window)"),
            ((5.0, 2.0, 6.5), plotting.BLUE, "^", "-", r"$\omega=5t, u=6.5$ (AFM)"),
            ((1.0, 2.0, 2.0), plotting.PLUM, "d", "--", r"$\omega=t, u=2.0$ (window)"),
        ]

        # (a) Momentum-resolved screening ratio lambda_q / (g / omega)
        for (om_m, lam_m, u_m), col, mk, ls, lbl in d_styles:
            matches = [
                r
                for r in sub_d
                if abs(r["omega"] - om_m) < 1e-9 and abs(r["lambda"] - lam_m) < 1e-9 and abs(r["u"] - u_m) < 1e-9
            ]
            if not matches:
                continue
            r = matches[0]
            lam_lf = math.sqrt(lam_m / om_m)
            lq_norm = [r["lam_gamma"] / lam_lf, r["lam_nodal"] / lam_lf, r["lam_x"] / lam_lf, r["lam_pi"] / lam_lf]
            ueff_shift = [
                r["Ueff_gamma"] - (u_m - 2.0 * lam_m),
                r["Ueff_nodal"] - (u_m - 2.0 * lam_m),
                r["Ueff_x"] - (u_m - 2.0 * lam_m),
                r["Ueff_pi"] - (u_m - 2.0 * lam_m),
            ]
            ax_a.plot(q_ticks, lq_norm, f"{ls}{mk}", color=col, ms=4.5, label=lbl)
            ax_b.plot(q_ticks, ueff_shift, f"{ls}{mk}", color=col, ms=4.5, label=lbl)

        ax_a.axhline(1.0, color=plotting.GRAY, ls=":", lw=0.8)
        ax_a.set_xticks(q_ticks)
        ax_a.set_xticklabels(q_labels)
        ax_a.set_ylim(0.0, 1.09)
        ax_a.set_xlabel(r"Momentum $\mathbf{q}$")
        ax_a.set_ylabel(r"$\lambda_{\mathbf{q}} / (g / \omega)$")
        ax_a.set_title(r"(a) Polaron screening ratio ($\lambda = 2$)")

        # (b) Retarded interaction shift delta U_eff(q) = U_eff(q) - (U - 2 lambda t)
        ax_b.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.8)
        ax_b.set_xticks(q_ticks)
        ax_b.set_xticklabels(q_labels)
        ax_b.set_ylim(-0.12, 2.58)
        ax_b.set_xlabel(r"Momentum $\mathbf{q}$")
        ax_b.set_ylabel(r"$U_{\mathrm{eff}}(\mathbf{q}) - (U - 2\lambda t)$ [$t$]")
        ax_b.set_title(r"(b) Finite-$\mathbf{q}$ retardation shift ($\lambda = 2$)")
        ax_b.legend(
            loc="center",
            bbox_to_anchor=(0.51, 0.56),
            fontsize=6.9,
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            edgecolor="none",
        )

        # (c) Distribution of U_eff(q) vs u at lambda = 4, omega = 5t (direct analog of published Fig. 6c)
        sub_c = [r for r in rows if r["panel"] == "bc_cut_w5" and abs(r["lambda"] - 4.0) < 1e-9]
        ax_c.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.8)
        ax_c.axvline(8.0, color=plotting.GRAY, ls="--", lw=1.0, label=r"Anti-adiabatic $u = 2\lambda = 8$")
        q_keys = ["Ueff_gamma", "Ueff_nodal", "Ueff_pi"]
        neg_u, neg_v, pos_u, pos_v = [], [], [], []
        for r in sub_c:
            for k in q_keys:
                val = r[k]
                if val > 0.0:
                    pos_u.append(r["u"])
                    pos_v.append(val)
                else:
                    neg_u.append(r["u"])
                    neg_v.append(val)
        ax_c.plot(pos_u, pos_v, "_", color=plotting.RUST, ms=10.5, mew=2.0, label=r"$U_{\mathrm{eff}}(\mathbf{q}) > 0$")
        ax_c.plot(neg_u, neg_v, "_", color=plotting.BLUE, ms=10.5, mew=2.0, label=r"$U_{\mathrm{eff}}(\mathbf{q}) < 0$")
        # Subtle guide curve for q = (0,0) = u - 2*lambda (always lowest bar)
        u_vals = np.array([r["u"] for r in sub_c])
        ax_c.plot(u_vals, u_vals - 8.0, "-", color=plotting.GRAY, lw=0.65, alpha=0.6)
        ax_c.text(2.05, -6.7, r"$\mathbf{q}=(0,0)$ lowest bar: $u - 2\lambda$", fontsize=7.6, color=plotting.GRAY)
        ax_c.set_xlim(0.6, 10.4)
        ax_c.set_ylim(-7.6, 4.4)
        ax_c.set_xlabel(r"$u = U / t$")
        ax_c.set_ylabel(r"$U_{\mathrm{eff}}(\mathbf{q})$ [$t$]")
        ax_c.set_title(r"(c) Momentum-resolved effective interaction $U_{\mathrm{eff}}(\mathbf{q})$ vs. $u$ ($\lambda = 4, \omega = 5t$, 10-site)")
        ax_c.legend(loc="upper left", fontsize=7.6)

        _save_webp(fig, ASSETS_DIR / "repro_1910_fig6_vq.webp")


def plot_2101_fig5(rows: list[dict]) -> None:
    """arXiv:2101.03495 Fig. 5 — 10-site pump benchmark and 2x2 exact Fock ED check."""
    with plotting.style():
        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(6.4, 6.2), height_ratios=[1.15, 1.0])

        # (a) 10-site tilted Fig. 5 pump benchmark
        sub_a = [r for r in rows if r["panel"] == "a_fig5_benchmark"]
        n_a = int(sub_a[0]["N"])
        ts_a = np.array([r["t"] for r in sub_a])
        s_a = np.array([r["S_pi"] for r in sub_a])
        pd_a = np.array([r["P_d"] for r in sub_a])
        ps_a = np.array([r["P_s"] for r in sub_a])
        ds_a, dpd_a, dps_a = s_a - s_a[0], pd_a - pd_a[0], ps_a - ps_a[0]
        ya_lo = min(float(np.min(ds_a)), float(np.min(dpd_a)), -1.75) - 0.12
        ya_hi = max(float(np.max(dps_a)), 0.35) + 0.18

        env_a = np.exp(-0.5 * (ts_a / 2.5) ** 2)
        ax_top.fill_between(ts_a, ya_lo, ya_lo + (ya_hi - ya_lo) * env_a, color=plotting.GRAY, alpha=0.11, lw=0)
        ax_top.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
        ax_top.plot(ts_a, ds_a, "-", color=plotting.BLUE, lw=1.3, label=rf"$\Delta S(\pi,\pi)$ ($S_0 = {s_a[0]:.2f}$)")
        ax_top.plot(ts_a, dpd_a, "-", color=plotting.RUST, lw=1.2, label=rf"$\Delta P^{{(d)}}$ ($P^{{(d)}}_0 = {pd_a[0]:.3f}$)")
        ax_top.plot(ts_a, dps_a, "--", color=plotting.TEAL, lw=1.2, label=rf"$\Delta P^{{(s)}}$ ($P^{{(s)}}_0 = {ps_a[0]:.3f}$)")
        ax_top.set_xlim(ts_a[0], ts_a[-1])
        ax_top.set_ylim(ya_lo, ya_hi)
        ax_top.set_xlabel(r"Time $t \, [t_h^{-1}]$")
        ax_top.set_ylabel(r"Change from equilibrium $\Delta O(t)$")
        ax_top.set_title(rf"(a) Pump dynamics (${n_a}$-site, $U=8t, \omega_0=5t, g=t, A_0=0.4, \Omega=5t$)")
        ax_top.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        # (b) 2x2 exact coupled electron-phonon Fock ED vs Kählerized TD-NGSED
        sub_4 = [r for r in rows if r["panel"] == "a_2x2_ed_vs_tdngsed"]
        sub_c = [r for r in rows if r["panel"] == "a_energy_conservation"]
        t4 = np.array([r["t"] for r in sub_4])
        s4_ng = np.array([r["S_pi"] for r in sub_4])
        s4_ed = np.array([r["E_per_site"] for r in sub_4])
        max_ds = float(np.max(np.abs(s4_ng - s4_ed)))
        max_de_c = float(np.max(np.abs(np.array([r["E_per_site"] for r in sub_c]) - sub_c[0]["E_per_site"])))

        env_4 = np.exp(-0.5 * ((t4 - 2.5) / 1.5) ** 2)
        yb_lo, yb_hi = float(np.min(s4_ng)) - 0.008, float(np.max(s4_ng)) + 0.009
        ax_bot.fill_between(t4, yb_lo, yb_lo + (yb_hi - yb_lo) * env_4, color=plotting.GRAY, alpha=0.11, lw=0)
        ax_bot.plot(t4, s4_ng, "-", color=plotting.BLUE, lw=1.35, label="Kählerized TD-NGSED")
        ax_bot.plot(t4, s4_ed, "o", color=plotting.RUST, mfc="white", ms=4.5, mew=1.0, label="Exact Fock ED")
        ax_bot.set_xlim(t4[0], t4[-1])
        ax_bot.set_ylim(yb_lo, yb_hi)
        ax_bot.set_xlabel(r"Time $t \, [t_h^{-1}]$")
        ax_bot.set_ylabel(r"Spin structure factor $S(\pi,\pi)(t)$")
        ax_bot.set_title(r"(b) $2\times 2$ exact Fock ED validation (Fig. 5 parameters)")
        ax_bot.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
        exp_s = int(math.floor(math.log10(max(max_ds, 1e-16))))
        mant_s = max_ds / (10.0**exp_s)
        exp_e = int(math.floor(math.log10(max(max_de_c, 1e-16))))
        mant_e = max_de_c / (10.0**exp_e)
        ax_bot.text(
            0.98,
            0.07,
            rf"$\max|\Delta S(\pi,\pi)| = {mant_s:.2f}\times 10^{{{exp_s}}}$"
            + "\n"
            + rf"Undriven $\max|\Delta E|/N = {mant_e:.1f}\times 10^{{{exp_e}}}$",
            transform=ax_bot.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.3,
            color=plotting.INK,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none", "pad": 2.0},
        )

        _save_webp(fig, ASSETS_DIR / "repro_2101_fig5_edbenchmark.webp")


def plot_2101_fig2(rows: list[dict]) -> None:
    """arXiv:2101.03495 Fig. 2 — Light-driven CDW melting and fluctuating d-wave pairing."""
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.8))
        ax_a, ax_b, ax_c, ax_d = axes.ravel()

        def _get_doped(a0_v: float, om_v: float):
            sub = [
                r
                for r in rows
                if r["panel"].startswith("bcd_doped_")
                and abs(r["A0"] - a0_v) < 1e-9
                and abs(r["Omega"] - om_v) < 1e-9
            ]
            return np.array([r["t"] for r in sub]), sub

        curves = [
            (0.2, 4.0, plotting.GRAY, "-", r"$A_0=0.2, \Omega=4t$"),
            (0.5, 4.0, plotting.RUST, "-", r"$A_0=0.5, \Omega=4t$"),
            (0.8, 4.0, plotting.INK, "-", r"$A_0=0.8, \Omega=4t$"),
            (0.5, 2.0, plotting.BLUE, "--", r"$A_0=0.5, \Omega=2t$"),
            (0.5, 8.0, plotting.TEAL, ":", r"$A_0=0.5, \Omega=8t$"),
        ]

        t_ref, sub_ref = _get_doped(0.5, 4.0)
        n_d = int(sub_ref[0]["N"])
        env_p = np.exp(-0.5 * (t_ref / 2.5) ** 2)

        # (a) CDW melting N(pi, pi)(t)
        all_npi: list[float] = []
        for a0_v, om_v, col, ls, lbl in curves:
            ts, sub = _get_doped(a0_v, om_v)
            vals = [r["N_pi"] for r in sub]
            all_npi.extend(vals)
            ax_a.plot(ts, vals, ls, color=col, lw=1.25, label=lbl)
        ya_lo = min(all_npi) - 0.08 * (max(all_npi) - min(all_npi))
        ya_hi = max(all_npi) + 0.08 * (max(all_npi) - min(all_npi))
        ax_a.fill_between(t_ref, ya_lo, ya_lo + (ya_hi - ya_lo) * env_p, color=plotting.GRAY, alpha=0.10, lw=0)
        ax_a.set_xlim(t_ref[0], t_ref[-1])
        ax_a.set_ylim(ya_lo, ya_hi)
        ax_a.set_xlabel(r"Time $t \, [t_h^{-1}]$")
        ax_a.set_ylabel(r"$N(\pi,\pi)(t)$")
        ax_a.set_title(rf"(a) Light-induced CDW melting (doped ${n_d}$-site, $\omega_0=t$)")
        ax_a.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        # (b) Dressed d-wave pairing enhancement P^{(d)}(t)
        all_pd: list[float] = []
        for a0_v, om_v, col, ls, lbl in curves:
            ts, sub = _get_doped(a0_v, om_v)
            vals = [r["P_d"] for r in sub]
            all_pd.extend(vals)
            ax_b.plot(ts, vals, ls, color=col, lw=1.25, label=lbl)
        ts_opt, sub_opt = _get_doped(0.5, 4.0)
        bare_opt = [r["P_d_bare"] for r in sub_opt]
        all_pd.extend(bare_opt)
        ax_b.plot(ts_opt, bare_opt, "-.", color=plotting.RUST, alpha=0.65, lw=1.0, label=r"Bare $P^{(d)}$ ($0.5, 4t$)")
        yb_span = max(all_pd) - min(all_pd)
        yb_lo = max(0.0, min(all_pd) - 0.10 * yb_span)
        yb_hi = max(all_pd) + 0.12 * yb_span
        ax_b.fill_between(t_ref, yb_lo, yb_lo + (yb_hi - yb_lo) * env_p, color=plotting.GRAY, alpha=0.10, lw=0)
        ax_b.set_xlim(t_ref[0], t_ref[-1])
        ax_b.set_ylim(yb_lo, yb_hi)
        ax_b.set_xlabel(r"Time $t \, [t_h^{-1}]$")
        ax_b.set_ylabel(r"Dressed $d$-wave pairing $P^{(d)}(t)$")
        ax_b.set_title(r"(b) Resonant enhancement of $P^{(d)}(t)$ ($U=2t, \lambda=2.6$)")
        ax_b.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        # (c) Pairing correlation length xi_d(t) (clean, no overlapping inset!)
        all_xi: list[float] = []
        for a0_v, om_v, col, ls, lbl in curves:
            ts, sub = _get_doped(a0_v, om_v)
            vals = [r["xi_d"] for r in sub]
            all_xi.extend(vals)
            ax_c.plot(ts, vals, ls, color=col, lw=1.25, label=lbl)
        yc_span = max(all_xi) - min(all_xi)
        yc_lo = min(all_xi) - 0.14 * yc_span
        yc_hi = max(all_xi) + 0.10 * yc_span
        ax_c.fill_between(t_ref, yc_lo, yc_lo + (yc_hi - yc_lo) * env_p, color=plotting.GRAY, alpha=0.10, lw=0)
        ax_c.set_xlim(t_ref[0], t_ref[-1])
        ax_c.set_ylim(yc_lo, yc_hi)
        ax_c.set_xlabel(r"Time $t \, [t_h^{-1}]$")
        ax_c.set_ylabel(r"Correlation length $\xi_d(t)$")
        ax_c.set_title(r"(c) Coherence suppression during resonant drive")
        ax_c.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        # (d) Promoted from inset: P^{(d)}(0)/P_0 vs P^{(d)}(delta k)/P_{delta k, 0}
        pd0 = np.array([r["P_d"] for r in sub_opt])
        pddq = np.array([r["P_d_dq"] for r in sub_opt])
        yd_lo = 0.90
        yd_hi = max(float(np.max(pd0 / pd0[0])), float(np.max(pddq / pddq[0]))) + 0.15
        ax_d.fill_between(t_ref, yd_lo, yd_lo + (yd_hi - yd_lo) * env_p, color=plotting.GRAY, alpha=0.10, lw=0)
        ax_d.axhline(1.0, color=plotting.GRAY, ls=":", lw=0.7)
        ax_d.plot(ts_opt, pd0 / pd0[0], "-", color=plotting.RUST, lw=1.35, label=r"$P^{(d)}(\mathbf{0}) / P_0$")
        ax_d.plot(
            ts_opt,
            pddq / pddq[0],
            "--",
            color=plotting.BLUE,
            lw=1.35,
            label=r"$P^{(d)}(\delta\mathbf{k}) / P_{\delta\mathbf{k},0}$",
        )
        ax_d.set_xlim(t_ref[0], t_ref[-1])
        ax_d.set_ylim(yd_lo, yd_hi)
        ax_d.set_xlabel(r"Time $t \, [t_h^{-1}]$")
        ax_d.set_ylabel(r"Relative pairing growth")
        ax_d.set_title(r"(d) Fluctuating pairs: $\mathbf{k}=\mathbf{0}$ vs. $\delta\mathbf{k}$ ($A_0=0.5, \Omega=4t$)")
        ax_d.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        _save_webp(fig, ASSETS_DIR / "repro_2101_fig2_dynamics.webp")


def main() -> None:
    rows1 = _load_csv(BENCH_DIR / "fig1_holstein.csv", {"N", "iter"}, {"panel", "lattice"})
    rows2 = _load_csv(BENCH_DIR / "fig2_hh_phase_diagram.csv", {"N"}, {"panel", "lattice"})
    rows3 = _load_csv(BENCH_DIR / "fig3_td_ngsed_pump.csv", {"N", "n_up", "n_dn"}, {"panel", "lattice"})

    plot_1910_fig2(rows1)
    plot_1910_fig3(rows1)
    plot_1910_fig8_hero(rows2)
    plot_1910_fig6(rows2)
    plot_2101_fig5(rows3)
    plot_2101_fig2(rows3)
    print(f"Rendered 6 NGSED/TD-NGSED gallery figures to {ASSETS_DIR}")


if __name__ == "__main__":
    main()
