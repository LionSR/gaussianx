"""Render individual 1-to-1 gallery WebP figures for Kraus–Cirac–Osborne Hubbard benchmarks.

Splits the previously packed 4-panel figures for arXiv:1005.5284 and arXiv:1305.4577
into spacious, uncrowded WebP assets under ``docs/assets/benchmarks/kraus_hubbard/``,
reading from the saved CSVs in ``benchmarks/kraus_hubbard/``:
  - ``repro_1005_fig2_half_filling_gs.webp`` (1-to-1 with 1005.5284 Fig. 2)
  - ``repro_1005_fig3_doped_attractive.webp`` (standalone validation of 1005.5284 Fig. 3)
  - ``repro_1005_fig4_free_energy.webp`` (1-to-1 with 1005.5284 Fig. 4)
  - ``repro_1005_fig5_pairing_T.webp`` (1-to-1 with 1005.5284 Fig. 5)
  - ``repro_1005_fig8_nk.webp`` (1-to-1 with 1005.5284 Fig. 8)
  - ``repro_1005_fig14_afm_mott.webp`` (1-to-1 with 1005.5284 Fig. 14)
  - ``repro_1005_fig16_trap_density.webp`` (1-to-1 with 1005.5284 Fig. 16)
  - ``repro_1005_fig21_bec_bcs_ramp.webp`` (1-to-1 with 1005.5284 Fig. 21 + Fig. 22 inset)
  - ``repro_1305_fig2_correlations.webp`` (1-to-1 3-panel layout matching 1305.4577 Fig. 2)
  - ``repro_1305_table1_energy_pairing.webp`` (standalone 1305.4577 Table I summary)
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import jax
import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

matplotlib.use("Agg")

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting
from gaussianx.models import kraus_hubbard as kh

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ASSET_DIR = REPO / "docs" / "assets" / "benchmarks" / "kraus_hubbard"
SHAPE = (10, 10)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save_fig_to_webp(fig: Figure, dst_name: str, *, dpi: int = 220, max_width: int = 1400) -> Path:
    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / "fig.pdf"
        plotting.savepdf(fig, pdf_path)
        return render_figure_to_webp(
            pdf_path, ASSET_DIR / dst_name, dpi=dpi, max_width=max_width
        )


@plotting.style()
def render_1005_fig2() -> Path:
    rows = _read_csv(HERE / "1005_5284_half_filling_gs.csv")
    us = np.array([float(r["u"]) for r in rows])
    es = np.array([float(r["E_num"]) for r in rows])

    u_dense = np.linspace(-10.0, 10.0, 81)
    e_dense = [kh.exact_homogeneous_ghft_2d(SHAPE, u=float(u), mu=0.0).energy for u in u_dense]

    fig = Figure(figsize=(6.0, 4.1))
    ax = fig.subplots(1, 1)
    ax.plot(u_dense, e_dense, color=plotting.BLUE, lw=1.8, label="Exact gHFT (Bach–Lieb–Solovej)")
    ax.scatter(us, es, s=36, color=plotting.RUST, zorder=4, label=r"gaussianx Cayley-BB ($10\times 10$)")
    ax.set_xlim(-10.4, 10.4)
    ax.set_ylim(-298.0, -152.0)
    ax.set_xlabel(r"Interaction $u / t$")
    ax.set_ylabel(r"Ground-state energy $E_0 / t$")
    ax.set_title(r"Half-filled $10\times 10$ ground-state energy ($\mu = 0$)")
    ax.legend(loc="lower center", fontsize=8.2, handlelength=1.6)
    return _save_fig_to_webp(fig, "repro_1005_fig2_half_filling_gs.webp")


@plotting.style()
def render_1005_fig3() -> Path:
    rows = _read_csv(HERE / "1005_5284_doped_attractive.csv")
    colors = {-2.0: plotting.BLUE, -6.0: plotting.RUST, -10.0: plotting.PLUM}

    fig = Figure(figsize=(6.0, 4.1))
    ax = fig.subplots(1, 1)
    mu_fine = np.linspace(0.0, 4.0, 65)
    for u in (-2.0, -6.0, -10.0):
        sub = [r for r in rows if abs(float(r["u"]) - u) < 1e-6]
        mus = np.array([float(r["mu"]) for r in sub])
        es = np.array([float(r["E_num"]) for r in sub])
        e_fine = [kh.exact_homogeneous_ghft_2d(SHAPE, u=u, mu=float(m)).energy for m in mu_fine]
        ax.plot(mu_fine, e_fine, ls="--", color=colors[u], lw=1.45)
        ax.scatter(mus, es, s=32, color=colors[u], zorder=4, label=rf"$u = {u:.0f}$")

    ax.plot([], [], ls="--", color=plotting.INK, lw=1.3, label="Dashed: exact gHFT")
    ax.set_xlim(-0.15, 4.15)
    ax.set_ylim(-300.0, -35.0)
    ax.set_xlabel(r"Shifted chemical potential $\mu / t$")
    ax.set_ylabel(r"Ground-state energy $E_0 / t$")
    ax.set_title(r"Doped attractive $10\times 10$ ground-state energy (Eq. 27)")
    ax.legend(loc="lower right", ncol=2, fontsize=8.0, columnspacing=1.0, handlelength=1.5)
    return _save_fig_to_webp(fig, "repro_1005_fig3_doped_attractive.webp")


@plotting.style()
def render_1005_fig4() -> Path:
    rows = _read_csv(HERE / "1005_5284_thermal_free_energy.csv")
    c_u = {
        -2.0: plotting.TEAL,
        -4.0: plotting.GOLD,
        -6.0: plotting.PLUM,
        -8.0: plotting.RUST,
        -10.0: plotting.BLUE,
    }

    fig = Figure(figsize=(6.0, 4.1))
    ax = fig.subplots(1, 1)
    for u in (-2.0, -4.0, -6.0, -8.0, -10.0):
        sub = sorted([r for r in rows if abs(float(r["u"]) - u) < 1e-6], key=lambda r: float(r["beta"]))
        betas = np.array([float(r["beta"]) for r in sub])
        f_num = np.array([float(r["F_num"]) for r in sub])
        f_ex = np.array([float(r["F_exact_gHFT"]) for r in sub])
        shift = 0.25 * u * 100.0
        ax.plot(betas, f_ex - shift, color=c_u[u], lw=1.5)
        ax.scatter(betas, f_num - shift, s=30, color=c_u[u], zorder=4, label=rf"$u = {u:.0f}$")

    ax.set_xlim(0.37, 1.63)
    ax.set_ylim(-355.0, -10.0)
    ax.set_xlabel(r"Inverse temperature $\beta t$")
    ax.set_ylabel(r"Free energy $F(\beta) - uN/4$ ($t$)")
    ax.set_title(r"Half-filled finite-$T$ free energy vs exact gHFT ($10\times 10$)")
    ax.legend(loc="lower right", ncol=2, fontsize=8.0, columnspacing=1.0)
    return _save_fig_to_webp(fig, "repro_1005_fig4_free_energy.webp")


@plotting.style()
def render_1005_fig5() -> Path:
    rows = _read_csv(HERE / "1005_5284_pairing_vs_T.csv")

    # Compute exact Tc and gamma fits from exact_homogeneous_ghft_2d (matching reproduce_1005_5284.py)
    specs = [
        (-4.0, 1.2, plotting.GOLD),
        (-6.0, 1.8, plotting.PLUM),
        (-8.0, 2.3, plotting.RUST),
        (-10.0, 2.8, plotting.BLUE),
    ]

    fig = Figure(figsize=(6.0, 4.1))
    ax = fig.subplots(1, 1)
    for u, T_max, col in specs:
        sub = [r for r in rows if abs(float(r["u"]) - u) < 1e-6]
        betas = np.array([1.0 / float(r["T"]) for r in sub])
        p_num = np.array([float(r["P_num"]) for r in sub])
        order = np.argsort(betas)

        lo, hi = 0.05, T_max + 0.5
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if kh.exact_homogeneous_ghft_2d(SHAPE, u=u, mu=0.0, beta=1.0 / mid).pairing > 1e-10:
                lo = mid
            else:
                hi = mid
        Tc = 0.5 * (lo + hi)
        T_near = Tc * (1.0 - np.geomspace(1e-3, 0.08, 12))
        P_near = np.array(
            [kh.exact_homogeneous_ghft_2d(SHAPE, u=u, mu=0.0, beta=1.0 / float(tv)).pairing for tv in T_near]
        )
        gamma = float(np.polyfit(np.log(Tc - T_near), np.log(P_near), 1)[0])

        ax.plot(
            betas[order],
            p_num[order],
            "o-",
            ms=3.6,
            lw=1.5,
            color=col,
            label=rf"$u={u:.0f}$ ($\beta_c={1.0 / Tc:.2f},\; \gamma={gamma:.2f}$)",
        )
        ax.scatter([1.0 / Tc], [0.0], s=48, facecolors="none", edgecolors=col, lw=1.6, zorder=5)

    ax.set_xlim(0.25, 1.55)
    ax.set_ylim(-0.02, 0.48)
    ax.set_xlabel(r"Inverse temperature $\beta t$")
    ax.set_ylabel(r"Pairing $P$")
    ax.set_title(r"Thermal pairing transition $P(\beta)$ and critical $\beta_c$")
    ax.legend(loc="upper left", fontsize=7.8, handlelength=1.5)
    return _save_fig_to_webp(fig, "repro_1005_fig5_pairing_T.webp")


@plotting.style()
def render_1005_fig8() -> Path:
    rows = _read_csv(HERE / "1005_5284_repulsive_nk.csv")
    specs = [
        (1.0, plotting.TEAL),
        (2.0, plotting.BLUE),
        (4.0, plotting.GOLD),
        (6.0, plotting.PLUM),
        (10.0, plotting.RUST),
    ]

    fig = Figure(figsize=(6.2, 4.1))
    ax = fig.subplots(1, 1)
    for u, col in specs:
        sub = sorted([r for r in rows if abs(float(r["u"]) - u) < 1e-6], key=lambda r: int(r["path_idx"]))
        idx = np.array([int(r["path_idx"]) for r in sub])
        nk = np.array([float(r["n_k"]) for r in sub])
        c00 = float(sub[0]["C00"])
        ax.plot(
            idx,
            nk,
            "o-",
            ms=3.8,
            lw=1.45,
            color=col,
            label=rf"$u={u:.0f}$ ($C_{{00}}={c00:.2f}$)",
        )

    ax.axhline(0.5, color=plotting.GRAY, ls=":", lw=0.75, zorder=0)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xticklabels([r"$(0,0)$", r"$(\pi,\pi)$", r"$(\pi,0)$", r"$(0,0)$"])
    ax.set_xlim(-0.3, 15.3)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel(r"Brillouin-zone path $\mathbf{k}$")
    ax.set_ylabel(r"Momentum distribution $n(\mathbf{k})$")
    ax.set_title(r"Repulsive Fermi-surface broadening ($10\times 10$, half-filling)")
    ax.legend(loc="upper center", ncol=1, fontsize=7.8, handlelength=1.5, bbox_to_anchor=(0.48, 0.99))
    return _save_fig_to_webp(fig, "repro_1005_fig8_nk.webp")


@plotting.style()
def render_1005_fig14() -> Path:
    rows = _read_csv(HERE / "1005_5284_repulsive_thermal.csv")
    s10 = sorted([r for r in rows if abs(float(r["u"]) - 10.0) < 1e-6], key=lambda r: float(r["beta"]))
    s25 = sorted([r for r in rows if abs(float(r["u"]) - 25.0) < 1e-6], key=lambda r: float(r["beta"]))

    fig = Figure(figsize=(6.0, 4.1))
    ax = fig.subplots(1, 1)
    ax.plot(
        [float(r["beta"]) for r in s10],
        [float(r["A_nn"]) for r in s10],
        "o-",
        ms=3.8,
        color=plotting.PLUM,
        lw=1.55,
        label=r"$A(1)$ ($u = 10$)",
    )
    ax.plot(
        [float(r["beta"]) for r in s10],
        [float(r["O_M"]) for r in s10],
        "s--",
        ms=3.6,
        color=plotting.BLUE,
        lw=1.5,
        label=r"$O_M$ ($u = 10$)",
    )
    ax.plot(
        [float(r["beta"]) for r in s25],
        [float(r["A_nn"]) for r in s25],
        "^-",
        ms=3.8,
        color=plotting.RUST,
        lw=1.55,
        label=r"$A(1)$ ($u = 25$)",
    )
    ax.plot(
        [float(r["beta"]) for r in s25],
        [float(r["O_M"]) for r in s25],
        "v--",
        ms=3.6,
        color=plotting.TEAL,
        lw=1.5,
        label=r"$O_M$ ($u = 25$)",
    )
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(0.0, 0.53)
    ax.set_xlabel(r"Inverse temperature $\beta t$")
    ax.set_ylabel(r"Order parameter $A(1),\; O_M$")
    ax.set_title(r"Finite-$T$ AFM order and absence of a Mott pseudogap")
    ax.legend(loc="center right", fontsize=8.0, handlelength=1.6)
    return _save_fig_to_webp(fig, "repro_1005_fig14_afm_mott.webp")


@plotting.style()
def render_1005_fig16() -> Path:
    rows = _read_csv(HERE / "1005_5284_trap_density_u5.csv")
    vts = [0.01, 0.05, 0.1, 0.25]
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]

    fig = Figure(figsize=(6.4, 5.4))
    axes = fig.subplots(2, 2, sharex=True, sharey=True)

    im = None
    for idx, (Vt, tag) in enumerate(zip(vts, panel_tags)):
        ax = axes[idx // 2, idx % 2]
        mat = np.zeros((10, 10), dtype=np.float64)
        for r in rows:
            if abs(float(r["V_trap"]) - Vt) < 1e-6:
                mat[int(r["x"]) - 1, int(r["y"]) - 1] = float(r["density"])
        im = ax.imshow(
            mat,
            origin="lower",
            extent=[0.5, 10.5, 0.5, 10.5],
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        n_tot = float(np.sum(mat))
        ax.set_title(rf"{tag} $V_t = {Vt:g}$ ($N_{{\mathrm{{tot}}}} = {n_tot:.1f}$)", fontsize=9.0)
        ax.set_xticks([1, 5, 10])
        ax.set_yticks([1, 5, 10])
        if idx // 2 == 1:
            ax.set_xlabel(r"Site $h$")
        if idx % 2 == 0:
            ax.set_ylabel(r"Site $v$")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.03)
        cbar.set_label(r"Local density $n_{h,v}$ ($u = -5$, center half-filled)", fontsize=8.5)

    return _save_fig_to_webp(fig, "repro_1005_fig16_trap_density.webp")


@plotting.style()
def render_1005_fig21() -> Path:
    rows21 = _read_csv(HERE / "1005_5284_ramp_bec_bcs.csv")
    rows22 = _read_csv(HERE / "1005_5284_ramp_pairing_u2.csv")

    u_ref = np.linspace(-7.0, 7.0, 57)
    e_ref = [kh.exact_homogeneous_ghft_2d(SHAPE, u=float(u), mu=0.0).energy for u in u_ref]

    fig = Figure(figsize=(6.2, 4.2))
    ax = fig.subplots(1, 1)

    ax.plot(u_ref, e_ref, "k--", lw=1.45, label=r"Instantaneous GS $E_0(u)$")
    for T_f, col in [(1.0, plotting.RUST), (10.0, plotting.GOLD), (100.0, plotting.BLUE)]:
        sub = [r for r in rows21 if abs(float(r["T_f"]) - T_f) < 1e-6]
        uv = np.array([float(r["u"]) for r in sub])
        ev = np.array([float(r["E"]) for r in sub])
        ax.plot(uv, ev, lw=1.65, color=col, label=rf"$T_f = {T_f:.0f}$")

    ax.axvline(0.0, ls=":", color=plotting.GRAY, lw=0.9)
    ax.set_xlim(-7.2, 7.2)
    ax.set_ylim(-234.0, -104.0)
    ax.set_xlabel(r"Instantaneous interaction $u(t) / t$")
    ax.set_ylabel(r"Energy $E(t) / t$")
    ax.set_title(r"BEC–BCS linear interaction ramp $u = -7 \to +7$ ($10\times 10$)")
    ax.legend(loc="upper left", fontsize=8.0, handlelength=1.6)

    # Inset: Fig. 22 pairing survival across u = -2 -> +2
    ins = ax.inset_axes([0.36, 0.11, 0.44, 0.36], facecolor="white")
    ins.set_zorder(6)
    for T_f, col in [(5.0, plotting.RUST), (20.0, plotting.GOLD), (50.0, plotting.BLUE)]:
        sub = [r for r in rows22 if abs(float(r["T_f"]) - T_f) < 1e-6]
        uv = np.array([float(r["u"]) for r in sub])
        pv = np.array([float(r["P_per_particle"]) for r in sub])
        ins.plot(uv, pv, lw=1.25, color=col)
    ins.axvline(0.0, ls=":", color=plotting.GRAY, lw=0.75)
    ins.set_xlabel(r"$u$", fontsize=7.2, labelpad=1)
    ins.set_ylabel(r"$P / N$", fontsize=7.2, labelpad=1)
    ins.text(0.95, 0.90, "Fig. 22", transform=ins.transAxes, ha="right", va="top", fontsize=7.2)
    ins.tick_params(labelsize=6.8)
    ins.spines["top"].set_visible(True)
    ins.spines["right"].set_visible(True)

    return _save_fig_to_webp(fig, "repro_1005_fig21_bec_bcs_ramp.webp")


@plotting.style()
def render_1305_fig2() -> Path:
    rows = _read_csv(HERE / "1305_4577_fig2_corr.csv")
    C_y = np.zeros((10, 10), dtype=np.float64)
    A_y = np.zeros((10, 10), dtype=np.float64)
    S_k = np.zeros((10, 10), dtype=np.float64)
    for r in rows:
        ix, iy = int(r["ix"]), int(r["iy"])
        C_y[ix, iy] = float(r["C_y"])
        A_y[ix, iy] = float(r["A_y"])
        S_k[ix, iy] = float(r["S_k"])

    fig = Figure(figsize=(8.0, 5.4))
    gs = GridSpec(2, 4, figure=fig)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[1, 1:3])

    path_y = (
        [(i, 0) for i in range(6)]
        + [(5, j) for j in range(1, 6)]
        + [(5 - i, 5 - i) for i in range(1, 6)]
    )
    c_vals = [C_y[ix % 10, iy % 10] for ix, iy in path_y]
    ax_a.plot(range(len(c_vals)), c_vals, "s:", color=plotting.BLUE, ms=4.5, lw=1.45)
    ax_a.axhline(0.0, ls=":", color=plotting.GRAY, lw=0.8)
    ax_a.set_xticks([0, 5, 10, 15])
    ax_a.set_xticklabels(["(0,0)", "(5,0)", "(5,5)", "(0,0)"])
    ax_a.set_xlabel(r"Displacement $\mathbf{y}$")
    ax_a.set_ylabel(r"$C(\mathbf{y})$")
    ax_a.set_title(r"(a) Spin–spin correlation $C(\mathbf{y})$ at $(6, -1.5)$")

    s_vals = [S_k[ix % 10, iy % 10] for ix, iy in path_y]
    ax_b.plot(range(len(s_vals)), s_vals, "s:", color=plotting.RUST, ms=4.5, lw=1.45)
    ax_b.set_xticks([0, 5, 10, 15])
    ax_b.set_xticklabels(["(0,0)", r"$(\pi,0)$", r"$(\pi,\pi)$", "(0,0)"])
    ax_b.set_xlabel(r"Momentum $\mathbf{k}$")
    ax_b.set_ylabel(r"$S(\mathbf{k})$")
    ax_b.set_title(rf"(b) Structure factor $S(\mathbf{{k}})$ ($S(\pi,\pi) = {S_k[5, 5]:.1f}$)")

    ys = np.arange(1, 10)
    a_vals = [A_y[0, j] for j in ys]
    ax_c.plot(ys + 1, a_vals, "s:", color=plotting.BLUE, ms=5.0, lw=1.45)
    ax_c.set_xticks([2, 6, 10])
    ax_c.set_xticklabels(["(1,2)", "(1,6)", "(1,10)"])
    ax_c.set_xlabel(r"Site $(1, y)$")
    ax_c.set_ylabel(r"$A(\mathbf{y}) = \langle n_{0\uparrow} n_{\mathbf{y}\downarrow} \rangle$")
    ax_c.set_title(r"(c) Antiferromagnetic order $A(\mathbf{y})$")

    return _save_fig_to_webp(fig, "repro_1305_fig2_correlations.webp")


@plotting.style()
def render_1305_table1() -> Path:
    rows = _read_csv(HERE / "1305_4577_table1.csv")
    labels = [rf"$({float(r['U']):.0f}, {float(r['mu']):.1f})$" for r in rows]
    x = np.arange(len(rows))
    w = 0.25

    ref_gain = [float(r["ref_E_gHFT"]) - float(r["ref_E_FSBS4"]) for r in rows]
    gx_doped_gain = [float(r["E_gHFT_matchedN"]) - float(r["E_FSBS4_doped"]) for r in rows]
    gx_best_gain = [float(r["E_gHFT_matchedN"]) - float(r["E_FSBS4_best"]) for r in rows]
    m_vals = [float(r["M_FSBS4_best"]) for r in rows]

    fig = Figure(figsize=(6.4, 4.1))
    ax = fig.subplots(1, 1)
    ax.bar(x - w, ref_gain, width=w, color=plotting.GRAY, label="Paper Table I")
    ax.bar(x, gx_doped_gain, width=w, color=plotting.BLUE, label=r"gaussianx (matched $N$)")
    ax.bar(x + w, gx_best_gain, width=w, color=plotting.RUST, label="gaussianx (best GC)")

    for i in range(len(rows)):
        top = max(ref_gain[i], gx_doped_gain[i], gx_best_gain[i])
        ax.text(
            i,
            top + 0.16,
            rf"$\mathcal{{M}} = {m_vals[i]:.2f}$",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color=plotting.INK,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, max(max(ref_gain), max(gx_doped_gain), max(gx_best_gain)) * 1.28)
    ax.set_xlabel(r"$(U, \mu)$ on $10\times 10$ PBC repulsive Hubbard")
    ax.set_ylabel(r"Energy lowering $E_{\mathrm{gHFT}} - E_{\mathrm{FSBS}_4}$ ($t$)")
    ax.set_title(r"Table I quartet energy gain and certified pairing $\mathcal{M}(\rho) > 1$")
    ax.legend(loc="upper right", fontsize=8.0, handlelength=1.4)

    return _save_fig_to_webp(fig, "repro_1305_table1_energy_pairing.webp")


def main() -> None:
    with jax.enable_x64():
        outs = [
            render_1005_fig2(),
            render_1005_fig3(),
            render_1005_fig4(),
            render_1005_fig5(),
            render_1005_fig8(),
            render_1005_fig14(),
            render_1005_fig16(),
            render_1005_fig21(),
            render_1305_fig2(),
            render_1305_table1(),
        ]
    for p in outs:
        print(f"Wrote {p.relative_to(REPO)} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
