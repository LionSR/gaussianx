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

from benchmarks.qsk.reproduce_qsk import plot_finite_h_panel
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
    N_h, n_h = int(sub_h["N"].iloc[0]), int(sub_h["n_samples"].iloc[0])

    fig = Figure(figsize=(6.4, 3.9))
    plot_finite_h_panel(
        fig.subplots(1, 1),
        sub_h,
        title=rf"Longitudinal disorder crossover ($N = {N_h}$, {n_h} realizations)",
        ms=3.1,
        lw=1.2,
    )
    return plotting.savefig(fig, webp=ASSET_DIR / "repro_fig5_finite_h.webp")


@plotting.style()
def render_figS1_magnetization() -> Path:
    from matplotlib import colormaps

    df5 = pd.read_csv(HERE / "fig5_finite_h.csv")
    sub_mx = df5[df5["panel"] == "figS1_Mx"]
    mx_sizes = sorted(int(v) for v in sub_mx["N"].unique())
    shades = colormaps["Blues"](np.linspace(0.45, 0.95, len(mx_sizes)))

    fig = Figure(figsize=(6.4, 3.9))
    ax = fig.subplots(1, 1)

    h_b, lbl_b = [], []
    for N_val, col in zip(mx_sizes, shades):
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
        ylim=(-0.3, 1.05 * max(mx_sizes)),
        title=r"Transverse magnetization $M_x = \sum_n \overline{\langle\sigma_n^x\rangle}$ ($h = 0$)",
    )
    ax.legend(h_b, lbl_b, loc="lower right", ncol=2, fontsize=7.5, columnspacing=0.9)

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
