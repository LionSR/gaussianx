"""Render the two-impurity Kondo gallery WebP figure for foundations_u3.md.

Writes ``docs/assets/benchmarks/foundations_u3/repro_fig2_two_impurity_kondo_joint.webp``
(1x3 panel with inset) from ``fig2_two_impurity_kondo_R.csv`` and
``fig2_two_impurity_kondo_profiles.csv``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

matplotlib.use("Agg")

from gaussianx import plotting
from gaussianx.experiment import read_rows

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ASSET_DIR = REPO / "docs" / "assets" / "benchmarks" / "foundations_u3"


@plotting.style()
def render_two_impurity_kondo_polished() -> Path:
    s_rows = read_rows(HERE / "fig2_two_impurity_kondo_R.csv")
    p_rows = read_rows(HERE / "fig2_two_impurity_kondo_profiles.csv")
    L_val = int(s_rows[0]["L"])

    def _get(tag: str):
        sub = sorted([r for r in s_rows if r["regime"] == tag], key=lambda r: int(r["R"]))
        R = np.array([int(r["R"]) for r in sub])
        s12 = np.array([float(r["S1S2"]) for r in sub])
        chi = np.array([float(r["sum_chi1"]) for r in sub])
        tot = np.array([float(r["total_sum"]) for r in sub])
        err = np.array([float(r["sum_err"]) for r in sub])
        return R, s12, chi, tot, err

    fig = Figure(figsize=(11.4, 3.8))
    axes = fig.subplots(1, 3)

    # Panel (a): Normal 1D Metal Bath (U = 0)
    ax = axes[0]
    ax.axhline(-0.75, color=plotting.GRAY, ls="--", lw=0.85, label=r"Singlet sum $-3/4$")
    ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
    R_n1, s12_n1, chi_n1, _, _ = _get("normal_J1.4")
    R_n2, s12_n2, chi_n2, tot_n2, err_n2 = _get("normal_J2.0")
    ax.plot(R_n1, s12_n1, "--o", color=plotting.BLUE, mfc="none", ms=3.8, lw=1.0, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=1.4$)")
    ax.plot(R_n1, chi_n1, "--s", color=plotting.RUST, mfc="none", ms=3.5, lw=1.0, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=1.4$)")
    ax.plot(R_n2, s12_n2, "-o", color=plotting.BLUE, ms=4.0, lw=1.35, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=2.0$)")
    ax.plot(R_n2, chi_n2, "-s", color=plotting.RUST, ms=3.8, lw=1.35, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=2.0$)")
    ax.plot(R_n2, tot_n2, "-", color=plotting.INK, lw=1.25, label=r"Sum ($J=2.0$)")
    ax.set_xlabel(r"Impurity separation $R$")
    ax.set_ylabel(r"Spin correlation")
    ax.set_title(rf"(a) Normal 1D bath ($U=0,\; L={L_val}$)")
    ax.set_xlim(0.6, float(np.max(R_n2)) + 0.4)
    ax.set_ylim(-0.84, 0.36)
    ax.legend(
        loc="upper center",
        ncol=2,
        fontsize=6.1,
        columnspacing=0.65,
        handlelength=1.35,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )

    # Panel (b): Attractive SC Bath (U = 2.0)
    ax = axes[1]
    ax.axhline(-0.75, color=plotting.GRAY, ls="--", lw=0.85, label=r"Singlet sum $-3/4$")
    ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
    R_s1, s12_s1, chi_s1, _, err_s1 = _get("sc_J1.4")
    R_s2, s12_s2, chi_s2, tot_s2, err_s2 = _get("sc_J2.6")
    ax.plot(R_s1, s12_s1, "--o", color=plotting.BLUE, mfc="none", ms=3.8, lw=1.05, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=1.4 < J_c$)")
    ax.plot(R_s1, chi_s1, "--s", color=plotting.RUST, mfc="none", ms=3.5, lw=1.05, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=1.4$)")
    ax.plot(R_s2, s12_s2, "-o", color=plotting.BLUE, ms=4.0, lw=1.35, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=2.6 > J_c$)")
    ax.plot(R_s2, chi_s2, "-s", color=plotting.RUST, ms=3.8, lw=1.35, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=2.6$)")
    ax.plot(R_s2, tot_s2, "-", color=plotting.INK, lw=1.25, label=r"Sum ($J=2.6$)")
    ax.set_xlabel(r"Impurity separation $R$")
    ax.set_ylabel(r"Spin correlation")
    ax.set_title(rf"(b) Attractive SC bath ($U=2.0,\; L={L_val}$)")
    ax.set_xlim(0.6, float(np.max(R_s2)) + 0.4)
    ax.set_ylim(-0.84, 0.08)
    ax.legend(loc="center right", fontsize=6.5, handlelength=1.4)

    # Panel (c): Screening cloud + SC pairing + clean inset
    ax = axes[2]
    ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6, zorder=0)
    R_prof = int(p_rows[0]["R"])
    ax.axvline(0, color=plotting.GRAY, ls="--", lw=0.75, zorder=0)
    ax.axvline(R_prof, color=plotting.GRAY, ls="--", lw=0.75, zorder=0)
    for tag, col, mk, lbl in [
        ("normal_J2.0", plotting.BLUE, "o", r"Normal $\chi_{1,j}$ ($J=2.0$)"),
        ("sc_J1.4", plotting.TEAL, "^", r"SC $\chi_{1,j}$ ($J=1.4 < J_c$)"),
        ("sc_J2.6", plotting.RUST, "s", r"SC $\chi_{1,j}$ ($J=2.6 > J_c$)"),
    ]:
        sub = sorted([r for r in p_rows if r["regime"] == tag], key=lambda r: int(r["rel_site"]))
        x_rel = np.array([int(r["rel_site"]) for r in sub])
        chi1 = np.array([float(r["chi1"]) for r in sub])
        ax.plot(x_rel, chi1, f"-{mk}", color=col, mfc="none" if mk == "^" else col, ms=3.3, lw=1.15, label=lbl)

    sub_sc2 = sorted([r for r in p_rows if r["regime"] == "sc_J2.6"], key=lambda r: int(r["rel_site"]))
    x_sc2 = np.array([int(r["rel_site"]) for r in sub_sc2])
    d_sc2 = np.array([float(r["Delta_j"]) for r in sub_sc2])
    ax.plot(x_sc2, d_sc2, ":", color=plotting.INK, lw=1.25, label=r"SC $\Delta_j$ ($J=2.6$, $\pi$-domain)")
    ax.set_xlabel(r"Relative site $j - j_1$ ($j_2 - j_1 = " + str(R_prof) + r"$)")
    ax.set_ylabel(r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle,\;\Delta_j$")
    ax.set_title(rf"(c) Screening cloud & pairing ($R={R_prof}$)")
    ax.set_xlim(-6.5, R_prof + 6.5)
    ax.set_ylim(-0.52, 0.80)
    ax.legend(loc="lower right", fontsize=6.2, handlelength=1.35)

    # Inset: sum-rule residual cleanly positioned in upper-right with non-overlapping legend
    ax_in = ax.inset_axes([0.55, 0.54, 0.42, 0.41])
    ax_in.set_facecolor("white")
    ax_in.set_zorder(6)
    ax_in.semilogy(R_n2, err_n2, "-o", color=plotting.BLUE, ms=2.4, lw=0.9, label="Norm")
    ax_in.semilogy(R_s1, err_s1, "-^", color=plotting.TEAL, ms=2.4, lw=0.9, label=r"SC$<$")
    ax_in.semilogy(R_s2, err_s2, "-s", color=plotting.RUST, ms=2.4, lw=0.9, label=r"SC$>$")
    ax_in.set_ylim(2.5e-5, 4.5e-2)
    ax_in.set_xlabel(r"$R$", fontsize=6.4, labelpad=1)
    ax_in.set_ylabel(r"$|\Sigma_1 + \frac{3}{4}|$", fontsize=6.4, labelpad=1)
    ax_in.tick_params(labelsize=5.8)
    ax_in.legend(loc="upper right", ncol=3, fontsize=4.8, columnspacing=0.45, handlelength=0.85, borderpad=0.15)

    return plotting.savefig(fig, webp=ASSET_DIR / "repro_fig2_two_impurity_kondo_joint.webp")


def main() -> None:
    out = render_two_impurity_kondo_polished()
    print(f"Wrote {out.relative_to(REPO)} ({out.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
