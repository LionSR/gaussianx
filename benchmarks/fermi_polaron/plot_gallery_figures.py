"""Generate 1-to-1 gallery figures for the 1D and 2D Fermi polaron benchmarks.

Reads the saved benchmark CSVs in ``benchmarks/fermi_polaron/`` (supplemented by
two lightweight <10 s CPU computations for the attractive 1D momentum distribution
and the full-resolution 2D molecular RF zoom) and writes spacious WebP figures to
``docs/assets/benchmarks/dolgirev_qu_fermi_polaron/``.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import tempfile

import jax
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting
from gaussianx.models import fermi_polaron as fp

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "dolgirev_qu_fermi_polaron"


def _save_webp(fig: plt.Figure, name: str) -> Path:
    dst = ASSETS_DIR / name
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / f"{Path(name).stem}.pdf"
        plotting.savepdf(fig, pdf_path)
        plt.close(fig)
        render_figure_to_webp(pdf_path, dst, dpi=220, max_width=1400)
    return dst


def _load_fig1_csv() -> dict[tuple[str, str], list[tuple[float, float, float | None]]]:
    groups: dict[tuple[str, str], list[tuple[float, float, float | None]]] = {}
    with (HERE / "fig1_1d_dispersion.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["section"], row["param"])
            y2 = float(row["y2"]) if row["y2"] != "" else None
            groups.setdefault(key, []).append((float(row["x"]), float(row["y1"]), y2))
    return groups


def _load_fig2_csv() -> dict[tuple[str, str], list[tuple[float, float, float | None]]]:
    groups: dict[tuple[str, str], list[tuple[float, float, float | None]]] = {}
    with (HERE / "fig2_1d_ramsey.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["section"], row["series"])
            y2 = float(row["y2"]) if row["y2"] != "" else None
            groups.setdefault(key, []).append((float(row["x"]), float(row["y1"]), y2))
    return groups


def _load_fig3_csv() -> dict[tuple[str, str], list[list[float | None]]]:
    groups: dict[tuple[str, str], list[list[float | None]]] = {}
    with (HERE / "fig3_2d_polaron_molecule.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["section"], row["param"])
            vals = [
                float(row[col]) if row[col] != "" else None
                for col in ("x", "y1", "y2", "y3", "y4")
            ]
            groups.setdefault(key, []).append(vals)
    return groups


def _load_fig4_csv() -> dict[tuple[str, str], list[tuple[float, float, float | None]]]:
    groups: dict[tuple[str, str], list[tuple[float, float, float | None]]] = {}
    with (HERE / "fig4_2d_ramsey_rf.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["section"], row["regime"])
            y2 = float(row["y2"]) if row["y2"] != "" else None
            groups.setdefault(key, []).append((float(row["x"]), float(row["y1"]), y2))
    return groups


def plot_2008_fig1_and_fig4() -> None:
    """Split 1D dispersion + RPA collective mode into Fig. 1 (repulsive + RPA) and Fig. 4 (attractive)."""
    g1 = _load_fig1_csv()
    q_ba = np.array([r[0] for r in g1[("ba_plasmon", "inf")]])
    ba_pos = np.array([r[1] for r in g1[("ba_plasmon", "inf")]])
    ba_neg = np.array([r[2] for r in g1[("ba_plasmon", "inf")]])
    pl_ba = np.array([r[1] for r in g1[("plasmon", "free")]])

    q_grid = np.array([r[0] for r in g1[("dispersion", "gamma=+5_N=51")]])
    em_p5_51 = np.array([r[1] for r in g1[("dispersion", "gamma=+5_N=51")]])
    em_p5_101 = np.array([r[1] for r in g1[("dispersion", "gamma=+5_N=101")]])
    em_m5_51 = np.array([r[1] for r in g1[("dispersion", "gamma=-5_N=51")]])
    em_m5_101 = np.array([r[1] for r in g1[("dispersion", "gamma=-5_N=101")]])

    dos_grid = np.array([r[0] for r in g1[("rpa_dos", "M=1_N=51_lam=5")]])
    dos_q0 = np.array([r[1] for r in g1[("rpa_dos", "M=1_N=51_lam=5")]])
    dos_qkf = np.array([r[2] for r in g1[("rpa_dos", "M=1_N=51_lam=5")]])

    mass_ratios = np.array([r[0] for r in g1[("mass_scan", "gamma=5_N=51")]])
    omega_rpa = np.array([r[1] for r in g1[("mass_scan", "gamma=5_N=51")]])
    omega_pm = np.array([r[2] for r in g1[("mass_scan", "gamma=5_N=51")]])

    # --- arXiv:2008.02416 Fig. 1 (1x3 horizontal layout) ---
    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.10, wspace=0.06)

        ax = axes[0]
        ax.plot(q_ba, pl_ba, "--", color=plotting.GRAY, lw=1.25, label=r"Plasmon $E_p(Q)$")
        ax.plot(q_ba, ba_pos, "-", color=plotting.INK, lw=1.3, label=r"McGuire BA ($N=\infty$)")
        ax.plot(
            q_grid,
            em_p5_51,
            "o",
            ms=3.6,
            mfc="white",
            color=plotting.BLUE,
            label=r"NGS $N=51$",
        )
        ax.plot(
            q_grid,
            em_p5_101,
            "-",
            lw=1.35,
            color=plotting.BLUE,
            label=r"NGS $N=101$",
        )
        idx_kf = int(np.argmin(np.abs(q_grid - 1.0)))
        ax.annotate(
            "",
            xy=(1.0, 0.99),
            xytext=(1.0, em_p5_101[idx_kf] + 0.02),
            arrowprops={"arrowstyle": "<->", "color": plotting.RUST, "lw": 1.1},
        )
        ax.text(1.06, 0.72, r"$\omega_{\mathrm{pm}}$", color=plotting.RUST, fontsize=9.0, va="center")
        ax.set_xlim(0.0, 2.02)
        ax.set_ylim(0.0, 1.32)
        ax.set_xlabel(r"$Q / k_F$")
        ax.set_ylabel(r"$E_m(Q)\, t_F$")
        ax.set_title(r"(a) Repulsive magnon ($\gamma=+5,\,M=m$)")
        ax.legend(
            loc="upper center",
            ncol=2,
            fontsize=7.0,
            columnspacing=0.8,
            handlelength=1.35,
        )

        ax = axes[1]
        norm = float(np.max(dos_qkf))
        ax.plot(dos_grid, dos_q0 / norm, "--", color=plotting.BLUE, lw=1.2, label=r"$Q = 0$")
        ax.plot(
            dos_grid,
            dos_qkf / norm,
            "-",
            color=plotting.RUST,
            lw=1.35,
            label=r"$Q = Q^* \approx k_F$",
        )
        w_m1 = float(omega_rpa[np.argmin(np.abs(mass_ratios - 1.0))])
        ax.axvline(w_m1, color=plotting.INK, ls=":", lw=1.0)
        ax.text(w_m1 + 0.07, 0.92, rf"$\omega_{{k_F}} t_F = {w_m1:.2f}$", fontsize=8.2, color=plotting.INK)
        ax.set_xlim(0.0, 2.2)
        ax.set_ylim(0.0, 1.08)
        ax.set_xlabel(r"$\omega\, t_F$")
        ax.set_ylabel(r"Normalized RPA DOS $\nu_\omega$")
        ax.set_title(r"(b) RPA collective mode ($\gamma=5,\,N=51$)")
        ax.legend(loc="lower right", fontsize=7.8)

        ax = axes[2]
        ax.plot(
            mass_ratios,
            omega_rpa,
            "s-",
            color=plotting.RUST,
            ms=4.8,
            lw=1.3,
            label=r"RPA peak $\omega_{k_F} t_F$",
        )
        ax.plot(
            mass_ratios,
            omega_pm,
            "D--",
            color=plotting.BLUE,
            mfc="white",
            ms=4.5,
            lw=1.15,
            label=r"$[E_p(k_F) - E_m(Q^*)]\, t_F$",
        )
        ax.set_xlim(0.4, 2.35)
        ax.set_ylim(0.36, 0.96)
        ax.set_xlabel(r"Mass ratio $M / m$")
        ax.set_ylabel(r"Frequency $\omega\, t_F$")
        ax.set_title(r"(c) Collective mode vs. $M/m$ ($\gamma=5$)")
        ax.legend(loc="lower right", fontsize=7.6)

        _save_webp(fig, "repro_2008_fig1_repulsive_rpa.webp")

    # --- arXiv:2008.02416 Fig. 4 (single spacious panel: attractive dispersion) ---
    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.8, 4.1))
        ax.plot(q_ba, ba_neg, "-", color=plotting.INK, lw=1.45, label=r"McGuire BA ($N=\infty$)")
        ax.plot(
            q_grid,
            em_m5_51,
            "D-",
            ms=3.8,
            mfc="white",
            color=plotting.BLUE,
            lw=1.0,
            label=r"NGS $N=51$",
        )
        ax.plot(
            q_grid,
            em_m5_101,
            "s-",
            ms=3.4,
            mfc="white",
            color=plotting.RUST,
            lw=1.25,
            label=r"NGS $N=101$",
        )
        ax.set_xlim(0.0, 2.02)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel(r"$Q / k_F$")
        ax.set_ylabel(r"$E_m(Q)\, t_F$")
        ax.set_title(r"Attractive 1D magnon dispersion ($\gamma=-5,\,M=m,\,\Lambda=10 k_F$)")
        ax.legend(loc="upper left", fontsize=8.2)
        ax.text(
            1.48,
            0.84,
            "Cusp at $Q = k_F$\n"
            rf"NGS ($N=101$): ${em_m5_101[10]:.3f}$" "\n"
            rf"BA ($N=\infty$): ${ba_neg[100]:.3f}$",
            fontsize=7.8,
            color=plotting.INK,
            ha="center",
            va="top",
        )
        _save_webp(fig, "repro_2008_fig4_attr_dispersion.webp")


def plot_2008_fig5_fig6_fig8_fig3() -> None:
    """Split 1D correlations, momentum distribution, orthogonality catastrophe, and Ramsey/RF."""
    g2 = _load_fig2_csv()

    # --- arXiv:2008.02416 Fig. 5: Pair correlator G2(x) in 1x2 matched layout ---
    xkF = np.array([r[0] for r in g2[("G2", "rep_Q0_QkF_att_Q0")]])
    g2_rep0 = np.array([r[1] for r in g2[("G2", "rep_Q0_QkF_att_Q0")]])
    g2_repk = np.array([r[2] for r in g2[("G2", "rep_Q0_QkF_att_Q0")]])
    g2_att0 = np.array([r[1] for r in g2[("G2_att", "gamma=-10_Q0")]])

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.10, wspace=0.08)

        ax = axes[0]
        ax.axhline(1.0, color=plotting.GRAY, ls=":", lw=0.75, alpha=0.7)
        ax.plot(xkF, g2_rep0, "-", color=plotting.BLUE, lw=1.4, label=r"NGS: $Q = 0$")
        ax.plot(xkF, g2_repk, "--", color=plotting.RUST, lw=1.4, label=r"NGS: $Q = k_F$")
        ax.set_xlim(0.0, 2.0 * math.pi)
        ax.set_ylim(0.0, 1.12)
        ax.set_xticks([0.0, math.pi, 2.0 * math.pi])
        ax.set_xticklabels([r"$0$", r"$\pi$", r"$2\pi$"])
        ax.set_xlabel(r"$x k_F$")
        ax.set_ylabel(r"$G_2(x)$")
        ax.set_title(r"(a) Repulsive pair correlator ($\gamma = +10,\,N = 51$)")
        ax.legend(loc="lower right", fontsize=8.0)

        ax = axes[1]
        ax.axhline(1.0, color=plotting.GRAY, ls=":", lw=0.75, alpha=0.7)
        ax.plot(xkF, g2_att0, "-", color=plotting.RUST, lw=1.45, label=r"NGS: $Q = 0$")
        ax.set_xlim(0.0, 2.0 * math.pi)
        ax.set_ylim(0.85, 4.55)
        ax.set_xticks([0.0, math.pi, 2.0 * math.pi])
        ax.set_xticklabels([r"$0$", r"$\pi$", r"$2\pi$"])
        ax.set_xlabel(r"$x k_F$")
        ax.set_ylabel(r"$G_2(x)$")
        ax.set_title(r"(b) Attractive pair correlator ($\gamma = -10,\,N = 51$)")
        ax.legend(loc="upper right", fontsize=8.0)
        ax.text(
            0.35,
            4.18,
            rf"$G_2(0) = {g2_att0[0]:.2f}$",
            fontsize=8.0,
            color=plotting.INK,
        )

        _save_webp(fig, "repro_2008_fig5_g2.webp")

    # --- arXiv:2008.02416 Fig. 6: Momentum distribution n_k(Q) (repulsive CSV + attractive 3.7s run) ---
    k_rep0 = np.array([r[0] for r in g2[("nk", "gamma=+10_Q=0")]])
    nk_rep0 = np.array([r[1] for r in g2[("nk", "gamma=+10_Q=0")]])
    k_rep08 = np.array([r[0] for r in g2[("nk", "gamma=+10_Q=0.8kF")]])
    nk_rep08 = np.array([r[1] for r in g2[("nk", "gamma=+10_Q=0.8kF")]])

    with jax.enable_x64():
        H_att0 = fp.FermiPolaron1D.ring(N=51, gamma=-10.0, M=1.0, lam_mult=15.0, Q=0.0)
        kF_a = H_att0.k_F
        sol_a0 = fp.solve_1d_polaron(H_att0, tol=1e-8, max_iter=350)
        sol_a08 = fp.solve_1d_polaron(H_att0.with_Q(0.8 * kF_a), X_init=sol_a0.X, tol=1e-8, max_iter=350)
        k_a0, nk_a0 = fp.momentum_distribution_1d(sol_a0.X, H_att0.k, 0.0, float(H_att0.L))
        k_a08, nk_a08 = fp.momentum_distribution_1d(sol_a08.X, H_att0.k, 0.8 * kF_a, float(H_att0.L))
        k_att0 = np.asarray(k_a0 / kF_a)
        nk_att0 = np.asarray(nk_a0)
        k_att08 = np.asarray(k_a08 / kF_a)
        nk_att08 = np.asarray(nk_a08)
        m_a0 = np.abs(k_att0) <= 3.1
        m_a08 = np.abs(k_att08) <= 3.1

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.10, wspace=0.08)

        ax = axes[0]
        ax.plot(k_rep0, nk_rep0, "-", color=plotting.BLUE, lw=1.35, label=r"$Q = 0$")
        ax.plot(k_rep08, nk_rep08, "-", color=plotting.RUST, lw=1.35, label=r"$Q = 0.8\,k_F$")
        ax.set_xlim(-3.0, 3.0)
        ax.set_ylim(0.0, 0.105)
        ax.set_xlabel(r"$k / k_F$")
        ax.set_ylabel(r"Impurity distribution $n_k(Q)$")
        ax.set_title(r"(a) Repulsive $n_k(Q)$ ($\gamma = +10,\,N = 51$)")
        ax.legend(loc="upper left", fontsize=8.0)

        ax = axes[1]
        ax.plot(k_att0[m_a0], nk_att0[m_a0], "-", color=plotting.BLUE, lw=1.35, label=r"$Q = 0$")
        ax.plot(k_att08[m_a08], nk_att08[m_a08], "-", color=plotting.RUST, lw=1.35, label=r"$Q = 0.8\,k_F$")
        ax.set_xlim(-3.0, 3.0)
        ax.set_ylim(0.0, 0.105)
        ax.set_xlabel(r"$k / k_F$")
        ax.set_ylabel(r"Impurity distribution $n_k(Q)$")
        ax.set_title(r"(b) Attractive $n_k(Q)$ ($\gamma = -10,\,N = 51$)")
        ax.legend(loc="upper left", fontsize=8.0)

        _save_webp(fig, "repro_2008_fig6_nk.webp")

    # --- arXiv:2008.02416 Fig. 8: Anderson orthogonality catastrophe ---
    Ls_oc = np.array([r[0] for r in g2[("orthogonality", "M=m_vs_inf")]])
    R_mob = np.array([r[1] for r in g2[("orthogonality", "M=m_vs_inf")]])
    R_sta = np.array([r[2] for r in g2[("orthogonality", "M=m_vs_inf")]])
    logL = np.log(Ls_oc)
    p_mob = np.polyfit(logL, np.log(R_mob), 1)
    p_sta = np.polyfit(logL, np.log(R_sta), 1)
    x_fit = np.linspace(logL.min() - 0.08, logL.max() + 0.08, 100)

    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.8, 4.2))
        ax.plot(x_fit, np.polyval(p_mob, x_fit), "-", color=plotting.RUST, lw=1.35)
        ax.plot(
            logL,
            np.log(R_mob),
            "o",
            color=plotting.RUST,
            ms=5.5,
            label=rf"$M = m$ (slope $-\alpha = {p_mob[0]:.4f}$)",
        )
        ax.plot(x_fit, np.polyval(p_sta, x_fit), "-", color=plotting.BLUE, lw=1.35)
        ax.plot(
            logL,
            np.log(R_sta),
            "s",
            color=plotting.BLUE,
            ms=5.2,
            label=rf"$M = \infty$ (slope $-\alpha = {p_sta[0]:.4f}$)",
        )
        ax.set_xlim(3.78, 6.12)
        ax.set_ylim(-0.74, -0.22)
        ax.set_xlabel(r"$\ln L$  ($N \in \{25, 51, 101, 201\}$)")
        ax.set_ylabel(r"$\ln R_0$")
        ax.set_title(r"Orthogonality catastrophe scaling ($\gamma = 5,\,\Lambda = 5 k_F$)")
        ax.legend(loc="lower left", fontsize=8.2)
        _save_webp(fig, "repro_2008_fig8_residue.webp")

    # --- arXiv:2008.02416 Fig. 3: Real-time Ramsey S(t) and RF spectra A_w (2x2 layout) ---
    t_q0 = np.array([r[0] for r in g2[("ramsey_S_Q0", "abs_re")]])
    abs_q0 = np.array([r[1] for r in g2[("ramsey_S_Q0", "abs_re")]])
    re_q0 = np.array([r[2] for r in g2[("ramsey_S_Q0", "abs_re")]])
    t_qk = np.array([r[0] for r in g2[("ramsey_S_QkF", "abs_re")]])
    abs_qk = np.array([r[1] for r in g2[("ramsey_S_QkF", "abs_re")]])
    re_qk = np.array([r[2] for r in g2[("ramsey_S_QkF", "abs_re")]])

    w_ram = np.array([r[0] for r in g2[("ramsey_A", "Q0_vs_QkF")]])
    A0_ram = np.array([r[1] for r in g2[("ramsey_A", "Q0_vs_QkF")]])
    Ak_ram = np.array([r[2] for r in g2[("ramsey_A", "Q0_vs_QkF")]])

    # Verified ground-state residues & omega_pm from benchmarks/fermi_polaron/README.md
    R0_val = 0.6613
    w_pm_val = 0.586

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.8))
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.12, wspace=0.08, hspace=0.10)

        ax = axes[0, 0]
        ax.plot(t_q0, re_q0, "--", color=plotting.BLUE, lw=0.95, alpha=0.85, label=r"$\mathrm{Re}\,\mathcal{S}(t)$")
        ax.plot(t_q0, abs_q0, "-", color=plotting.RUST, lw=1.45, label=r"$|\mathcal{S}(t)|$")
        ax.axhline(R0_val, color=plotting.GRAY, ls=":", lw=0.9, label=rf"$R_0 = {R0_val:.2f}$")
        ax.set_xlim(0.0, t_q0[-1])
        ax.set_ylim(-1.08, 1.08)
        ax.set_xlabel(r"$t / t_F$")
        ax.set_ylabel(r"$\mathcal{S}(t)$")
        ax.set_title(r"(a) Ramsey signal at $Q = 0$ ($\gamma = 5,\,N = 101$)")
        ax.legend(loc="lower right", ncol=3, fontsize=7.2, columnspacing=0.7, handlelength=1.35)

        ax = axes[0, 1]
        ax.plot(w_ram, A0_ram, "-", color=plotting.BLUE, lw=1.35)
        ax.fill_between(w_ram, 0.0, np.maximum(A0_ram, 0.0), color=plotting.BLUE, alpha=0.18)
        ax.axvline(0.0, color=plotting.INK, ls=":", lw=0.85)
        ax.set_xlim(-0.4, 2.5)
        ax.set_ylim(0.0, float(np.max(A0_ram)) * 1.12)
        ax.set_xlabel(r"$(\omega - \omega_{\mathrm{GS}})\, t_F$")
        ax.set_ylabel(r"$\mathcal{A}_\omega E_F$")
        ax.set_title(rf"(b) RF absorption at $Q = 0$ ($R_0 = {R0_val:.2f}$)")

        ax = axes[1, 0]
        ax.plot(t_qk, re_qk, "--", color=plotting.BLUE, lw=0.95, alpha=0.85, label=r"$\mathrm{Re}\,\mathcal{S}(t)$")
        ax.plot(t_qk, abs_qk, "-", color=plotting.RUST, lw=1.45, label=r"$|\mathcal{S}(t)|$")
        ax.set_xlim(0.0, t_qk[-1])
        ax.set_ylim(-0.38, 1.08)
        ax.set_xlabel(r"$t / t_F$")
        ax.set_ylabel(r"$\mathcal{S}(t)$")
        ax.set_title(r"(c) Ramsey signal at $Q = k_F$ ($\gamma = 5,\,N = 101$)")
        ax.legend(loc="upper right", fontsize=7.6)

        ax = axes[1, 1]
        ax.plot(w_ram, Ak_ram, "-", color=plotting.RUST, lw=1.35)
        ax.fill_between(w_ram, 0.0, np.maximum(Ak_ram, 0.0), color=plotting.RUST, alpha=0.20)
        ax.axvline(0.0, color=plotting.INK, ls=":", lw=0.85, label=r"$\omega_{\mathrm{GS}}$")
        ax.axvline(
            w_pm_val,
            color=plotting.BLUE,
            ls="--",
            lw=1.2,
            label=rf"$\omega_{{\mathrm{{pm}}}} t_F = {w_pm_val:.3f}$",
        )
        ax.set_xlim(-0.4, 2.5)
        ax.set_ylim(0.0, float(np.max(Ak_ram)) * 1.18)
        ax.set_xlabel(r"$(\omega - \omega_{\mathrm{GS}})\, t_F$")
        ax.set_ylabel(r"$\mathcal{A}_\omega E_F$")
        ax.set_title(r"(d) RF absorption at $Q = k_F$ ($R_{k_F} = 1.1\times 10^{-2}$)")
        ax.legend(loc="upper right", fontsize=7.6)

        _save_webp(fig, "repro_2008_fig3_ramsey.webp")


def plot_2209_fig2_fig3_fig1() -> None:
    """Split 2D equal-mass crossing (Fig. 2), residues (Fig. 3), and heavy-impurity jump (Fig. 1)."""
    g3 = _load_fig3_csv()

    rad_e = g3[("radial_energy", "dp=kF/20_nlam=8")]
    xs_rad = np.array([r[0] for r in rad_e])
    E_pol = np.array([r[1] for r in rad_e])
    E_mol = np.array([r[2] for r in rad_e])

    rad_f = g3[("radial_fine", "dp=kF/40_nlam=8")]
    fx = np.array([r[0] for r in rad_f])
    fp_val = np.array([r[1] for r in rad_f])
    fm_val = np.array([r[2] for r in rad_f])

    rad_z = g3[("radial_residue", "dp=kF/20_nlam=8")]
    Z_pol = np.array([r[1] for r in rad_z])
    Z_mol = np.array([r[2] for r in rad_z])
    Z_B = np.array([r[3] for r in rad_z])
    Z_M = np.array([r[4] for r in rad_z])

    diff = E_mol - E_pol
    ic = int(np.where(diff < 0)[0][0])
    x_cross = float(
        xs_rad[ic - 1] + (xs_rad[ic] - xs_rad[ic - 1]) * diff[ic - 1] / (diff[ic - 1] - diff[ic])
    )
    e_cross = float(
        E_pol[ic - 1]
        + (E_pol[ic] - E_pol[ic - 1]) * (x_cross - xs_rad[ic - 1]) / (xs_rad[ic] - xs_rad[ic - 1])
    )

    # --- arXiv:2209.10998 Fig. 2: Equal-mass polaron-to-molecule crossing ---
    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.8, 4.4))
        ax.plot(xs_rad, E_pol, "-", color=plotting.BLUE, lw=1.6, label=r"NGS polaron ($N_f$)")
        ax.plot(xs_rad, E_mol, "-", color=plotting.RUST, lw=1.6, label=r"NGS molecule ($N_f + 1$)")
        ax.plot(
            fx,
            fp_val,
            "o",
            ms=4.6,
            mfc="white",
            color=plotting.BLUE,
            label=r"$\delta_p = k_F / 40$ check",
        )
        ax.plot(fx, fm_val, "o", ms=4.6, mfc="white", color=plotting.RUST)
        ax.axvline(x_cross, color=plotting.GRAY, ls=":", lw=0.95)
        ax.plot([x_cross], [e_cross], "*", color=plotting.INK, ms=8.0, zorder=6)
        ax.annotate(
            rf"$x_c = {x_cross:.2f},\ E = {e_cross:.2f}\,E_F$",
            xy=(x_cross, e_cross),
            xytext=(x_cross + 0.16, e_cross + 0.22),
            fontsize=8.2,
            color=plotting.INK,
            arrowprops={"arrowstyle": "->", "color": plotting.GRAY, "lw": 0.9},
        )
        ax.set_xlim(0.0, 4.08)
        ax.set_ylim(-0.82, 0.50)
        ax.set_xlabel(r"$(k_F a_{\mathrm{2D}})^{-1}$")
        ax.set_ylabel(r"$(E - E_{\mathrm{FS}} + E_B) / E_F$")
        ax.set_title(r"2D polaron–molecule crossing ($m_{\mathrm{imp}} = m_b,\,k_\Lambda = 20 k_F$)")
        ax.legend(loc="upper right", fontsize=8.0)
        _save_webp(fig, "repro_2209_fig2_crossing.webp")

    # --- arXiv:2209.10998 Fig. 3: Quasiparticle & molecular residues (1x2 matching Fig. 3a-b) ---
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9))
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.10, wspace=0.08)

        ax = axes[0]
        ax.plot(xs_rad, Z_pol, "-", color=plotting.BLUE, lw=1.55, label=r"Polaronic branch $\mathcal{Z}$")
        ax.plot(xs_rad, Z_mol, "--", color=plotting.RUST, lw=1.45, label=r"Molecular branch $\mathcal{Z}_{\mathrm{mol}}$")
        ax.axvline(x_cross, color=plotting.GRAY, ls=":", lw=0.95)
        ax.text(x_cross + 0.08, 0.92, rf"$x_c = {x_cross:.2f}$", fontsize=7.8, color=plotting.GRAY)
        ax.set_xlim(0.0, 4.05)
        ax.set_ylim(0.0, 1.04)
        ax.set_xlabel(r"$(k_F a_{\mathrm{2D}})^{-1}$")
        ax.set_ylabel(r"Quasiparticle residue $\mathcal{Z}$")
        ax.set_title(r"(a) Quasiparticle residues ($m_{\mathrm{imp}} = m_b$)")
        ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), fontsize=7.8)

        ax = axes[1]
        mask_m = xs_rad >= 0.99
        ax.plot(
            xs_rad[mask_m],
            Z_B[mask_m],
            "-",
            color=plotting.RUST,
            lw=1.55,
            label=r"Molecular $\mathcal{Z}_B$ ($(k_F a_X)^{-1} = 4$)",
        )
        ax.plot(
            xs_rad[mask_m],
            Z_M[mask_m],
            "--",
            color=plotting.INK,
            lw=1.45,
            label=r"Yosida $\mathcal{Z}_M$",
        )
        ax.axvline(x_cross, color=plotting.GRAY, ls=":", lw=0.95)
        ax.set_xlim(0.95, 4.05)
        ax.set_ylim(0.28, 0.92)
        ax.set_xlabel(r"$(k_F a_{\mathrm{2D}})^{-1}$")
        ax.set_ylabel(r"Molecular overlap $\mathcal{Z}_B,\,\mathcal{Z}_M$")
        ax.set_title(r"(b) Molecular residues ($m_{\mathrm{imp}} = m_b$)")
        ax.legend(loc="lower right", fontsize=7.8)

        _save_webp(fig, "repro_2209_fig3_residues.webp")

    # --- arXiv:2209.10998 Fig. 1: Heavy impurity (m_imp = 5 m_b) matching exact (a)+(b,c) layout ---
    xs_cart = [1.20, 1.35, 1.45, 1.55, 1.70]
    jump_rows = g3[("cartesian_jump", "m_imp=5_dp=kF/6")]
    x_j = np.array([r[0] for r in jump_rows])
    dE_kF = np.array([r[1] for r in jump_rows])
    Z0_j = np.array([r[2] for r in jump_rows])
    ZkF_j = np.array([r[3] for r in jump_rows])

    i_neg = int(np.where(dE_kF < 0)[0][0])
    x_c_cart = float(
        x_j[i_neg - 1]
        + (x_j[i_neg] - x_j[i_neg - 1]) * dE_kF[i_neg - 1] / (dE_kF[i_neg - 1] - dE_kF[i_neg])
    )

    with plotting.style():
        fig = plt.figure(figsize=(8.4, 5.2))
        gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.42, 1.0], wspace=0.08, hspace=0.10)
        ax_a = fig.add_subplot(gs[:, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, 1])

        colors = [plotting.BLUE, plotting.TEAL, plotting.GOLD, plotting.RUST, plotting.PLUM]
        markers = ["o", "s", "D", "^", "v"]
        for xv, col, mk in zip(xs_cart, colors, markers):
            disp_rows = g3[("cartesian_disp", f"x={xv:.2f}")]
            k0 = np.array([r[0] for r in disp_rows])
            de = np.array([r[1] for r in disp_rows]) * 1e2
            ax_a.plot(
                k0,
                de,
                f"{mk}-",
                color=col,
                ms=4.5,
                lw=1.3,
                label=rf"$(k_F a_{{\mathrm{{2D}}}})^{{-1}} = {xv:.2f}$",
            )
        ax_a.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.8)
        ax_a.set_xlim(-0.02, 1.54)
        ax_a.set_ylim(-2.1, 5.2)
        ax_a.set_xlabel(r"$K_0 / k_F$")
        ax_a.set_ylabel(r"$[E(K_0) - E(0)] / E_F \times 10^2$")
        ax_a.set_title(r"(a) Heavy-impurity dispersion ($m_{\mathrm{imp}} = 5 m_b$)")
        ax_a.legend(loc="upper left", fontsize=7.6)

        ax_b.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.8)
        ax_b.plot(x_j, dE_kF * 1e2, "o-", color=plotting.RUST, ms=4.5, lw=1.45)
        ax_b.plot([x_c_cart], [0.0], "*", color=plotting.INK, ms=8.0, zorder=6)
        ax_b.text(x_c_cart + 0.025, 0.75, rf"$x_c = {x_c_cart:.2f}$", fontsize=8.0, ha="left", color=plotting.INK)
        ax_b.set_xlim(1.16, 1.74)
        ax_b.set_ylim(-2.2, 5.4)
        ax_b.set_ylabel(r"$[E(k_F) - E(0)]/E_F \times 10^2$")
        ax_b.set_title(r"(b) First-order transition")

        ax_c.plot(x_j, Z0_j, "o-", color=plotting.BLUE, ms=4.4, lw=1.4, label=r"$K_0 = 0$")
        ax_c.plot(x_j, ZkF_j, "s-", color=plotting.TEAL, ms=4.2, lw=1.4, label=r"$K_0 = k_F$")
        ax_c.axvline(x_c_cart, color=plotting.GRAY, ls=":", lw=0.9)
        ax_c.set_xlim(1.16, 1.74)
        ax_c.set_ylim(0.0, 0.36)
        ax_c.set_xlabel(r"$(k_F a_{\mathrm{2D}})^{-1}$")
        ax_c.set_ylabel(r"Residue $\mathcal{Z}$")
        ax_c.set_title(r"(c) Quasiparticle residue")
        ax_c.legend(loc="center left", fontsize=7.8)

        _save_webp(fig, "repro_2209_fig1_heavy.webp")


def plot_2209_fig5_and_fig6() -> None:
    """Split 2D Polaronic Ramsey (Fig. 5) and Molecular RF (Fig. 6) into matched 2x2 grids."""
    g4 = _load_fig4_csv()

    t1 = np.array([r[0] for r in g4[("S_pol", "x=1")]])
    sp1_abs = np.array([r[1] for r in g4[("S_pol", "x=1")]])
    sp1_re = np.array([r[2] for r in g4[("S_pol", "x=1")]])

    t4 = np.array([r[0] for r in g4[("S_pol", "x=4")]])
    sp4_abs = np.array([r[1] for r in g4[("S_pol", "x=4")]])
    sp4_re = np.array([r[2] for r in g4[("S_pol", "x=4")]])

    sb1_abs = np.array([r[1] for r in g4[("S_mol", "x=1")]])
    sb1_re = np.array([r[2] for r in g4[("S_mol", "x=1")]])

    w_x1 = np.array([r[0] for r in g4[("A_x1", "pol_vs_mol")]])
    Ap1 = np.array([r[1] for r in g4[("A_x1", "pol_vs_mol")]])
    Ab1 = np.array([r[2] for r in g4[("A_x1", "pol_vs_mol")]])

    w_x4 = np.array([r[0] for r in g4[("A_pol_x4", "x=4")]])
    Ap4 = np.array([r[1] for r in g4[("A_pol_x4", "x=4")]])

    w_b4 = np.array([r[0] for r in g4[("A_mol_x4", "x=4")]])
    Ab4 = np.array([r[1] for r in g4[("A_mol_x4", "x=4")]])

    # Compute full-resolution (dt=0.008) zoom for Molecular RF at x=4 on t in [0, 4] (~8.7 s CPU)
    with jax.enable_x64():
        H4 = fp.FermiPolaron2DRadial.from_scattering(
            inv_kFa=4.0, m_imp=1.0, m_b=1.0, k_F=1.0, dp_over_kF=1.0 / 20.0, k_lam_over_kF=20.0, n_lam=6
        )
        EF = H4.E_F
        dt4_EF = 0.008
        n_steps_zoom = int(round(4.0 / dt4_EF))
        X0_B4, Xr_B4 = fp.molecular_wavefunction_radial(H4, kind="B", inv_kFa_X=4.0)
        ram_b4_zoom = fp.evolve_2d_radial_ramsey(
            H4, X0_B4, Xr_B4, dt4_EF / EF, n_steps_zoom, extra_n0=1, order=2, n_fp=4
        )
        t4_zoom = np.asarray(ram_b4_zoom.t * EF)
        sb4_zoom_abs = np.abs(np.asarray(ram_b4_zoom.S))
        sb4_zoom_re = np.real(np.asarray(ram_b4_zoom.S))

    # --- arXiv:2209.10998 Fig. 5: Polaronic Ramsey (2x2: col0=x=1, col1=x=4; row0=S(t), row1=A(w)) ---
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.0))
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.12, wspace=0.08, hspace=0.10)

        ax = axes[0, 0]
        ax.plot(t1, sp1_abs, "-", color=plotting.RUST, lw=1.35, label=r"$|S(t)|$")
        ax.plot(t1, sp1_re, "-", color=plotting.BLUE, lw=0.95, alpha=0.88, label=r"$\mathrm{Re}\,S(t)$")
        ax.set_xlim(0.0, 18.0)
        ax.set_ylim(-1.12, 1.08)
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$S(t)$")
        ax.set_title(r"(a) Polaronic G.S.: $(k_F a_{\mathrm{2D}})^{-1} = 1$")
        ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        ax = axes[0, 1]
        ax.plot(t4, sp4_abs, "-", color=plotting.RUST, lw=1.1, label=r"$|S(t)|$")
        ax.plot(t4, sp4_re, "-", color=plotting.BLUE, lw=0.85, alpha=0.88, label=r"$\mathrm{Re}\,S(t)$")
        ax.set_xlim(0.0, 18.0)
        ax.set_ylim(-1.12, 1.08)
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$S(t)$")
        ax.set_title(r"(c) Molecular G.S.: $(k_F a_{\mathrm{2D}})^{-1} = 4$")
        ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        ax = axes[1, 0]
        ax.plot(w_x1, Ap1, "-", color=plotting.RUST, lw=1.3)
        ax.fill_between(w_x1, 0.0, np.maximum(Ap1, 0.0), color=plotting.RUST, alpha=0.16)
        ax.set_xlim(-10.0, 20.0)
        ax.set_ylim(0.0, 0.42)
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathcal{A}(\omega) E_F$")
        ax.set_title(r"(b) Polaronic spectrum ($x = 1$)")

        ax = axes[1, 1]
        ax.plot(w_x4, Ap4, "-", color=plotting.RUST, lw=1.3)
        ax.fill_between(w_x4, 0.0, np.maximum(Ap4, 0.0), color=plotting.RUST, alpha=0.16)
        ax.set_xlim(-38.0, 8.0)
        ax.set_ylim(0.0, 0.42)
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathcal{A}(\omega) E_F$")
        ax.set_title(r"(d) Polaronic spectrum ($x = 4$)")

        _save_webp(fig, "repro_2209_fig5_pol_ramsey.webp")

    # --- arXiv:2209.10998 Fig. 6: Molecular RF (2x2: col0=x=1, col1=x=4; row0=S_B(t), row1=A_B(w)) ---
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.0))
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.12, wspace=0.08, hspace=0.10)

        ax = axes[0, 0]
        ax.plot(t1, sb1_abs, "-", color=plotting.RUST, lw=1.35, label=r"$|S_B(t)|$")
        ax.plot(t1, sb1_re, "-", color=plotting.BLUE, lw=0.95, alpha=0.88, label=r"$\mathrm{Re}\,S_B(t)$")
        ax.set_xlim(0.0, 18.0)
        ax.set_ylim(-1.12, 1.08)
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$S_B(t)$")
        ax.set_title(r"(a) Molecular RF: $(k_F a_{\mathrm{2D}})^{-1} = 1$")
        ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        ax = axes[0, 1]
        ax.plot(t4_zoom, sb4_zoom_abs, "-", color=plotting.RUST, lw=1.35, label=r"$|S_B(t)|$")
        ax.plot(t4_zoom, sb4_zoom_re, "-", color=plotting.BLUE, lw=0.95, alpha=0.88, label=r"$\mathrm{Re}\,S_B(t)$")
        ax.set_xlim(0.0, 4.0)
        ax.set_ylim(-1.12, 1.08)
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$S_B(t)$")
        ax.set_title(r"(c) Molecular RF: $(k_F a_{\mathrm{2D}})^{-1} = 4$ (zoom)")
        ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        ax = axes[1, 0]
        ax.plot(w_x1, Ab1, "-", color=plotting.BLUE, lw=1.3)
        ax.fill_between(w_x1, 0.0, np.maximum(Ab1, 0.0), color=plotting.BLUE, alpha=0.16)
        ax.set_xlim(-10.0, 20.0)
        ax.set_ylim(0.0, 0.42)
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathcal{A}_B(\omega) E_F$")
        ax.set_title(r"(b) Molecular spectrum ($x = 1$)")

        ax = axes[1, 1]
        ax.plot(w_b4, Ab4, "-", color=plotting.BLUE, lw=1.3)
        ax.fill_between(w_b4, 0.0, np.maximum(Ab4, 0.0), color=plotting.BLUE, alpha=0.16)
        ax.set_xlim(-38.0, -24.0)
        ax.set_ylim(0.0, 0.42)
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathcal{A}_B(\omega) E_F$")
        ax.set_title(r"(d) Molecular spectrum ($x = 4$)")

        _save_webp(fig, "repro_2209_fig6_mol_rf.webp")


def main() -> None:
    plot_2008_fig1_and_fig4()
    plot_2008_fig5_fig6_fig8_fig3()
    plot_2209_fig2_fig3_fig1()
    plot_2209_fig5_and_fig6()
    print(f"Generated 11 gallery figures in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
