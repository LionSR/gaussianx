"""Render split 1-to-1 gallery WebP figures for Schindler et al. (arXiv:2204.02923).

Splits the previously combined Figs. 3&4 and Figs. 5/S1/Thermal into five spacious,
uncrowded WebP figures under ``docs/assets/benchmarks/schindler_2022_qsk/``, reading
directly from the saved full-scale CSV datasets in ``benchmarks/qsk/``:
  - ``repro_fig3_entropy_fit.webp`` (2x1 vertical stack matching published Fig. 3)
  - ``repro_fig4_entropy_C.webp`` (1-panel landscape matching published Fig. 4)
  - ``repro_fig5_finite_h.webp`` (1-panel dual-axis landscape matching published Fig. 5)
  - ``repro_figS1_magnetization.webp`` (1-panel landscape matching published Fig. S1)
  - ``repro_thermal_chart_b.webp`` (1x2 standalone Thermal Chart B extension)
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

matplotlib.use("Agg")

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting
from gaussianx.observable.entanglement import eq6_entropy_model

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ASSET_DIR = REPO / "docs" / "assets" / "benchmarks" / "schindler_2022_qsk"

TEAL = plotting.TEAL
GOLD = plotting.GOLD
PLUM = plotting.PLUM


def _save_fig_to_webp(fig: Figure, dst_name: str, *, dpi: int = 220, max_width: int = 1400) -> Path:
    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / "fig.pdf"
        plotting.savepdf(fig, pdf_path)
        return render_figure_to_webp(
            pdf_path, ASSET_DIR / dst_name, dpi=dpi, max_width=max_width
        )


@plotting.style()
def render_fig3_entropy() -> Path:
    df3 = pd.read_csv(HERE / "fig3_entropy.csv")

    fig = Figure(figsize=(6.4, 6.3))
    ax_top, ax_bot = fig.subplots(2, 1)

    # Top panel: QSK GCS S_2(L; N) at g = J, h = 0
    sub_qsk = df3[df3["ensemble"] == "QSK_GCS_g1"]
    qsk_Ns = sorted(sub_qsk["N"].unique())
    qsk_cols = [GOLD, TEAL, plotting.BLUE, PLUM]
    for i_n, N_val in enumerate(qsk_Ns):
        s = sub_qsk[sub_qsk["N"] == N_val].sort_values("L")
        col = qsk_cols[i_n % len(qsk_cols)]
        C_fit = float(s["C_fit"].iloc[0])
        B_fit = float(s["B_fit"].iloc[0])
        L_dense = np.linspace(0, N_val, 220)
        ax_top.plot(
            L_dense,
            eq6_entropy_model(L_dense, C_fit, B_fit, int(N_val)),
            "-",
            color=col,
            lw=1.25,
            label=f"$N={int(N_val)}$ ($C={C_fit:.3f}$)",
        )
        ax_top.errorbar(
            s["L"],
            s["S2_bits"],
            yerr=s["S2_se"],
            fmt="o",
            color=col,
            mfc="white",
            ms=3.2,
            capsize=1.3,
            elinewidth=0.6,
        )
    ax_top.set(
        xlabel=r"Subsystem size $L$",
        ylabel=r"$S_2(L; N)$ [bits]",
        title=r"(a) QSK GCS entanglement at $g = J,\; h = 0$ + Eq. (6) fit",
        xlim=(-2, max(qsk_Ns) + 4),
        ylim=(-0.06, float(sub_qsk["S2_bits"].max()) * 1.32),
    )
    ax_top.legend(loc="upper center", ncol=2, fontsize=7.6, columnspacing=1.2, handlelength=1.5)

    # Bottom panel: Random WGS (GOE Var=1/(2N) solid & Text Var=1/N dashed)
    sub_goe = df3[df3["ensemble"] == "WGS_GOE_1over2N"]
    sub_txt = df3[df3["ensemble"] == "WGS_text_1overN"]
    wgs_Ns = sorted(sub_goe["N"].unique())
    wgs_cols = [GOLD, TEAL, plotting.BLUE, plotting.RUST]
    for i_n, N_val in enumerate(wgs_Ns):
        col = wgs_cols[i_n % len(wgs_cols)]
        sg = sub_goe[sub_goe["N"] == N_val].sort_values("L")
        st = sub_txt[sub_txt["N"] == N_val].sort_values("L")
        L_d = np.linspace(0, N_val, 220)
        if not sg.empty:
            Cg, Bg = float(sg["C_fit"].iloc[0]), float(sg["B_fit"].iloc[0])
            ax_bot.plot(L_d, eq6_entropy_model(L_d, Cg, Bg, int(N_val)), "-", color=col, lw=1.3)
            ax_bot.plot(
                sg["L"],
                sg["S2_bits"],
                "o",
                color=col,
                mfc="white",
                ms=3.0,
                label=f"$N={int(N_val)}$ (GOE: {sg['S2_bits'].max():.2f})",
            )
        if not st.empty:
            Ct, Bt = float(st["C_fit"].iloc[0]), float(st["B_fit"].iloc[0])
            ax_bot.plot(
                L_d, eq6_entropy_model(L_d, Ct, Bt, int(N_val)), "--", color=col, lw=1.0, alpha=0.82
            )

    ax_bot.plot([], [], "-", color=plotting.INK, lw=1.25, label=r"Solid: $\mathrm{Var}=1/(2N)$ ($C=0.087$)")
    ax_bot.plot([], [], "--", color=plotting.INK, lw=1.0, label=r"Dashed: $\mathrm{Var}=1/N$ ($C=0.169$)")
    ax_bot.set(
        xlabel=r"Subsystem size $L$",
        ylabel=r"$S_2(L; N)$ [bits]",
        title=r"(b) Random WGS $V(M)|{+}\cdots{+}\rangle$: GOE $1/(2N)$ vs text $1/N$",
        xlim=(-2, max(wgs_Ns) + 4),
        ylim=(-0.2, float(sub_txt["S2_bits"].max()) * 1.42),
    )
    ax_bot.legend(loc="upper left", fontsize=7.0, ncol=2, columnspacing=0.9, handlelength=1.4)

    return _save_fig_to_webp(fig, "repro_fig3_entropy_fit.webp")


@plotting.style()
def render_fig4_entropy_C() -> Path:
    df4 = pd.read_csv(HERE / "fig4_C_vs_g.csv")

    fig = Figure(figsize=(6.4, 3.9))
    ax = fig.subplots(1, 1)

    qsk_cols = [GOLD, TEAL, plotting.BLUE, PLUM]
    size_markers = ["^", "s", "o", "D", "v"]
    c_Ns = sorted(df4["N"].unique())
    for i_n, N_val in enumerate(c_Ns):
        s = df4[df4["N"] == N_val].sort_values("g")
        col = qsk_cols[i_n % len(qsk_cols)]
        ax.errorbar(
            s["g"],
            s["C_bits"],
            yerr=s["C_se"],
            color=col,
            marker=size_markers[i_n % len(size_markers)],
            ms=3.8,
            lw=1.3,
            capsize=1.7,
            elinewidth=0.65,
            label=f"QSK GCS ($N={int(N_val)}$)",
        )
    g_pt = np.linspace(1.65, 3.0, 120)
    C_pt = -np.log2(0.5 * (1.0 + np.exp(-0.25 / (g_pt**2))))
    ax.plot(
        g_pt,
        C_pt,
        "--",
        color=plotting.INK,
        lw=1.1,
        label=r"Large-$g$ PT: $-\log_2\!\frac{1+e^{-1/4g^2}}{2}$",
    )
    ax.axvline(1.5, color=plotting.RUST, ls=":", lw=1.0)
    c_ymax = float(df4["C_bits"].max()) * 1.24
    ax.text(
        1.45,
        c_ymax * 0.90,
        r"$g_c^{\mathrm{GCS}}\!\approx\!1.5\,J$",
        fontsize=8.6,
        ha="right",
        color=plotting.RUST,
    )
    ax.set(
        xlabel=r"Transverse field $g / J$",
        ylabel=r"Volume-law slope $C(N) = A(N)B(N)/N$ [bits/spin]",
        title=r"Entanglement slope peak sharpening at $g_c^{\mathrm{GCS}}$ ($h = 0$)",
        xlim=(-0.06, 3.06),
        ylim=(-0.004, c_ymax),
    )
    ax.legend(loc="upper right", fontsize=7.8, handlelength=1.55)

    return _save_fig_to_webp(fig, "repro_fig4_entropy_C.webp")


@plotting.style()
def render_fig5_finite_h() -> Path:
    df5 = pd.read_csv(HERE / "fig5_finite_h.csv")
    sub_h = df5[df5["panel"] == "fig5_finite_h"]

    fig = Figure(figsize=(6.4, 3.9))
    ax = fig.subplots(1, 1)
    ax_r = ax.twinx()
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(plotting.GRAY)
    ax_r.spines["top"].set_visible(False)

    h_vals = sorted(sub_h["h"].unique())
    h_cols = [plotting.BLUE, TEAL, GOLD, plotting.RUST]
    lines_a = []
    labels_a = []
    for ih, hv in enumerate(h_vals):
        sh = sub_h[np.isclose(sub_h["h"], hv)].sort_values("g")
        col = h_cols[ih % len(h_cols)]
        (l1,) = ax.plot(sh["g"], sh["chi_sg_per_N"], "-", color=col, lw=1.35, marker="o", ms=3.0)
        ax_r.plot(
            sh["g"],
            sh["C_bits"],
            "--",
            color=col,
            lw=1.2,
            marker="^",
            mfc="white",
            ms=3.0,
        )
        lines_a.append(l1)
        labels_a.append(f"$h/J={hv:g}$")

    (ls_sol,) = ax.plot([], [], "-", color=plotting.INK, lw=1.3)
    (ls_das,) = ax.plot([], [], "--", color=plotting.INK, lw=1.15)
    ax.set(
        xlabel=r"Transverse field $g / J$",
        ylabel=r"$\chi_{\mathrm{sg}} / N$ (solid)",
        xlim=(-0.06, 3.06),
        ylim=(-0.03, 1.07),
        title=r"Longitudinal disorder crossover ($N = 50$, 1000 realizations)",
    )
    ax_r.set(
        ylabel=r"Slope $C(N)$ [bits/spin] (dashed)",
        ylim=(-0.006, max(0.145, float(sub_h["C_bits"].max()) * 1.48)),
    )
    ax.legend(
        lines_a + [ls_sol, ls_das],
        labels_a + [r"$\chi_{\mathrm{sg}}/N$ (solid)", r"$C$ (dashed)"],
        loc="upper right",
        fontsize=7.6,
        ncol=2,
        columnspacing=0.9,
        handlelength=1.5,
    )

    return _save_fig_to_webp(fig, "repro_fig5_finite_h.webp")


@plotting.style()
def render_figS1_magnetization() -> Path:
    df5 = pd.read_csv(HERE / "fig5_finite_h.csv")
    sub_mx = df5[df5["panel"] == "figS1_Mx"]

    fig = Figure(figsize=(6.4, 3.9))
    ax = fig.subplots(1, 1)

    h_b, lbl_b = [], []
    for N_val, col in [(8, TEAL), (12, plotting.BLUE)]:
        s_ed = sub_mx[(sub_mx["N"] == N_val) & (sub_mx["method"] == "ED")].sort_values("g")
        s_g = sub_mx[(sub_mx["N"] == N_val) & (sub_mx["method"] == "GCS")].sort_values("g")
        s_c = sub_mx[(sub_mx["N"] == N_val) & (sub_mx["method"] == "CS")].sort_values("g")
        (l_ed,) = ax.plot(s_ed["g"], s_ed["M_x"], "-", color=col, lw=1.45)
        l_g = ax.errorbar(
            s_g["g"],
            s_g["M_x"],
            yerr=s_g["M_x_se"],
            fmt="o",
            color=col,
            mfc="white",
            ms=3.8,
            capsize=1.5,
            elinewidth=0.65,
        )
        (l_c,) = ax.plot(s_c["g"], s_c["M_x"], ":", color=col, lw=1.05, alpha=0.88)
        h_b.extend([l_ed, l_g, l_c])
        lbl_b.extend([f"ED ($N={N_val}$)", f"GCS ($N={N_val}$)", f"CS ($N={N_val}$)"])

    ax.set(
        xlabel=r"Transverse field $g / J$",
        ylabel=r"Total transverse magnetization $M_x$",
        xlim=(-0.06, 3.06),
        ylim=(-0.3, 12.6),
        title=r"Transverse magnetization $M_x = \sum_n \overline{\langle\sigma_n^x\rangle}$ ($h = 0$)",
    )
    ax.legend(h_b, lbl_b, loc="lower right", ncol=2, fontsize=7.8, columnspacing=1.0)

    return _save_fig_to_webp(fig, "repro_figS1_magnetization.webp")


@plotting.style()
def render_thermal_chart_b() -> Path:
    df_th = pd.read_csv(HERE / "thermal_qsk.csv")

    fig = Figure(figsize=(9.6, 4.05))
    ax_c, ax_d = fig.subplots(1, 2)

    # Panel (a): Free energy F/N (left) & entropy S/N (right)
    ax_cr = ax_c.twinx()
    ax_cr.spines["right"].set_visible(True)
    ax_cr.spines["right"].set_color(plotting.GRAY)
    ax_cr.spines["top"].set_visible(False)

    g_th_cols = {0.5: plotting.RUST, 1.2: plotting.BLUE}
    h_c, lbl_c = [], []
    for g_th, col in g_th_cols.items():
        s_ed = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalED")].sort_values("T")
        s_tb = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalChartB")].sort_values("T")
        s_cs = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalCS")].sort_values("T")
        (l_ed,) = ax_c.plot(s_ed["T"], s_ed["F_per_spin"], "-", color=col, lw=1.45)
        (l_tb,) = ax_c.plot(s_tb["T"], s_tb["F_per_spin"], "o", color=col, mfc="white", ms=4.0)
        (l_cs,) = ax_c.plot(s_cs["T"], s_cs["F_per_spin"], ":", color=col, lw=1.1)
        h_c.extend([l_ed, l_tb, l_cs])
        lbl_c.extend([f"ED ($g={g_th:g}$)", f"Chart B ($g={g_th:g}$)", f"CS ($g={g_th:g}$)"])
        ax_cr.plot(s_ed["T"], s_ed["S_per_spin"], "--", color=col, lw=1.05, alpha=0.82)
        ax_cr.plot(s_tb["T"], s_tb["S_per_spin"], "^", color=col, ms=3.3, alpha=0.88)

    ax_cr.axhline(math.log(2.0), color=plotting.GRAY, ls=":", lw=0.7)
    ax_cr.text(3.04, math.log(2.0) + 0.015, r"$\ln 2$", fontsize=7.8, ha="right", color=plotting.GRAY)
    ax_c.set(
        xlabel=r"Temperature $T / J$",
        ylabel=r"Free energy per spin $F / N$ (solid / $\circ$)",
        xlim=(0.05, 3.12),
        ylim=(-2.58, -0.62),
        title=r"(a) Thermal Chart B free energy & entropy ($N = 8$)",
    )
    ax_cr.set(
        ylabel=r"Entropy $S / N$ [nats] (dashed / $\triangle$)",
        ylim=(-0.03, 0.80),
    )
    ax_cr.legend(
        h_c,
        lbl_c,
        loc="lower center",
        bbox_to_anchor=(0.48, 0.01),
        fontsize=7.0,
        ncol=2,
        columnspacing=0.85,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )

    # Panel (b): Thermal spin-glass susceptibility chi_sg(T, g)
    h_d, lbl_d = [], []
    for g_th, col in g_th_cols.items():
        s_ed = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalED")].sort_values("T")
        s_tb = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalChartB")].sort_values("T")
        s_cs = df_th[(np.isclose(df_th["g"], g_th)) & (df_th["method"] == "ThermalCS")].sort_values("T")
        (l_ed,) = ax_d.plot(s_ed["T"], s_ed["chi_sg"], "-", color=col, lw=1.45)
        l_tb = ax_d.errorbar(
            s_tb["T"],
            s_tb["chi_sg"],
            yerr=s_tb["chi_sg_se"],
            fmt="o",
            color=col,
            mfc="white",
            ms=4.0,
            capsize=1.6,
            elinewidth=0.65,
        )
        (l_cs,) = ax_d.plot(s_cs["T"], s_cs["chi_sg"], ":", color=col, lw=1.1)
        h_d.extend([l_ed, l_tb, l_cs])
        lbl_d.extend(
            [f"Thermal ED ($g={g_th:g}$)", f"Thermal Chart B ($g={g_th:g}$)", f"Thermal CS ($g={g_th:g}$)"]
        )
    ax_d.axhline(1.0, color=plotting.GRAY, lw=0.7, ls="--")
    ax_d.set(
        xlabel=r"Temperature $T / J$",
        ylabel=r"Thermal susceptibility $\chi_{\mathrm{sg}}(T, g)$",
        xlim=(0.05, 3.12),
        ylim=(0.8, max(4.5, float(df_th["chi_sg"].max()) * 1.12)),
        title=r"(b) Finite-temperature spin-glass melting ($N = 8$)",
    )
    ax_d.legend(h_d, lbl_d, loc="upper right", fontsize=7.4, ncol=1)

    return _save_fig_to_webp(fig, "repro_thermal_chart_b.webp")


def main() -> None:
    outs = [
        render_fig3_entropy(),
        render_fig4_entropy_C(),
        render_fig5_finite_h(),
        render_figS1_magnetization(),
        render_thermal_chart_b(),
    ]
    for p in outs:
        print(f"Wrote {p.relative_to(REPO)} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
