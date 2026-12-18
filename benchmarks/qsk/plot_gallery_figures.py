"""Render the gallery WebP figures for Schindler et al. (arXiv:2204.02923).

Writes two figures under ``docs/assets/benchmarks/schindler_2022_qsk/`` from
``benchmarks/qsk/fig5_finite_h.csv``:
  - ``repro_fig5_finite_h.webp`` (1-panel dual-axis landscape matching published Fig. 5)
  - ``repro_figS1_magnetization.webp`` (1-panel landscape matching published Fig. 6)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

matplotlib.use("Agg")

from gaussianx import plotting

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ASSET_DIR = REPO / "docs" / "assets" / "benchmarks" / "schindler_2022_qsk"

TEAL = plotting.TEAL
GOLD = plotting.GOLD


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

    return plotting.savefig(fig, webp=ASSET_DIR / "repro_fig5_finite_h.webp")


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

    return plotting.savefig(fig, webp=ASSET_DIR / "repro_figS1_magnetization.webp")


def main() -> None:
    outs = [
        render_fig5_finite_h(),
        render_figS1_magnetization(),
    ]
    for p in outs:
        print(f"Wrote {p.relative_to(REPO)} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
