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
    from matplotlib import colormaps

    df5 = pd.read_csv(HERE / "fig5_finite_h.csv")
    sub_h = df5[df5["panel"] == "fig5_finite_h"]
    N_h = int(sub_h["N"].iloc[0])
    n_h = int(sub_h["n_samples"].iloc[0])

    fig = Figure(figsize=(6.4, 3.9))
    ax = fig.subplots(1, 1)
    ax_r = ax.twinx()
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["top"].set_visible(False)

    h_vals = sorted(float(v) for v in sub_h["h"].unique())
    n_fields = len(h_vals)
    shades = [0.85] if n_fields == 1 else list(np.linspace(0.92, 0.30, n_fields))
    green_dark = colormaps["Greens"](0.88)
    blue_dark = colormaps["Blues"](0.88)
    for ih, (hv, sh_val) in enumerate(zip(h_vals, shades)):
        sh = sub_h[np.isclose(sub_h["h"], hv)].sort_values("g")
        z = 2 + (n_fields - ih)
        ax.plot(
            sh["g"],
            sh["chi_sg_per_N"],
            "-",
            color=colormaps["Greens"](sh_val),
            lw=1.2,
            marker="s",
            mfc="white",
            ms=3.1,
            mew=0.85,
            zorder=z,
        )
        ax_r.plot(
            sh["g"],
            sh["C_bits"],
            "-",
            color=colormaps["Blues"](sh_val),
            lw=1.2,
            marker="o",
            mfc="white",
            ms=3.1,
            mew=0.85,
            zorder=z,
        )

    ax.spines["left"].set_color(green_dark)
    ax.tick_params(axis="y", colors=green_dark)
    ax.yaxis.label.set_color(green_dark)
    ax_r.spines["right"].set_color(blue_dark)
    ax_r.tick_params(axis="y", colors=blue_dark)
    ax_r.yaxis.label.set_color(blue_dark)

    if n_fields > 4 and np.allclose(np.diff(h_vals), h_vals[1] - h_vals[0], atol=1e-9):
        h_label = rf"$h/J = {h_vals[0]:g}, {h_vals[1]:g}, \dots, {h_vals[-1]:g}$ (dark $\to$ light)"
    else:
        h_label = rf"$h/J \in \{{{', '.join(f'{hv:g}' for hv in h_vals)}\}}$ (dark $\to$ light)"

    ax.set(
        xlabel=r"Transverse field $g / J$",
        ylabel=r"$\chi_{\mathrm{sg}} / N$",
        xlim=(-0.06, 3.06),
        ylim=(-0.03, 1.07),
        title=rf"Longitudinal disorder crossover ($N = {N_h}$, {n_h} realizations)",
    )
    ax_r.set(
        ylabel=r"Entropy slope $C(N)$ [bits/spin]",
        ylim=(-0.004, max(0.05, float(sub_h["C_bits"].max()) * 1.16)),
    )
    (h_chi,) = ax.plot([], [], "-", color=green_dark, lw=1.25, marker="s", mfc="white", ms=3.5, mew=0.9)
    (h_ent,) = ax.plot([], [], "-", color=blue_dark, lw=1.25, marker="o", mfc="white", ms=3.5, mew=0.9)
    leg = ax_r.legend(
        [h_chi, h_ent],
        [r"$\chi_{\mathrm{sg}}/N$ (left)", r"$C(N)$ (right)"],
        title=h_label,
        loc="upper right",
        fontsize=7.5,
        title_fontsize=7.2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )
    leg._legend_box.align = "left"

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
