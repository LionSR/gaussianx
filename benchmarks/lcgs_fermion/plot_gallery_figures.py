"""Generate 1-to-1 gallery figures for the fermionic LCGS benchmarks.

Reads the saved CSV tables in ``benchmarks/lcgs_fermion/`` (``tv_ground_state.csv``,
``tv_thermal.csv``, ``hubbard_2d.csv``, ``hubbard4x4_hpc.csv``) and writes spacious
WebP figures to ``docs/assets/benchmarks/lcgs/``.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "lcgs"


def _save_webp(fig: plt.Figure, name: str) -> Path:
    dst = ASSETS_DIR / name
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / f"{Path(name).stem}.pdf"
        plotting.savepdf(fig, pdf_path)
        plt.close(fig)
        render_figure_to_webp(pdf_path, dst, dpi=220, max_width=1400)
    return dst


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _as_bool(val: str) -> bool:
    return val.strip().lower() == "true"


def plot_2611_tv_ground_and_mixture() -> None:
    """1x2 figure for 1D t-V ground state and canonical GaussianMixture (arXiv:2611.19313)."""
    tv_gs = _read_csv(HERE / "tv_ground_state.csv")
    tv_th = _read_csv(HERE / "tv_thermal.csv")

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1))
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.10, wspace=0.08)
        ax_a, ax_b = axes

        tv_specs = [
            (8, 1.5, plotting.BLUE, "o", r"$L=8,\ V/t=1.5$"),
            (8, 2.5, plotting.RUST, "s", r"$L=8,\ V/t=2.5$"),
            (10, 1.5, plotting.TEAL, "^", r"$L=10,\ V/t=1.5$"),
            (10, 2.5, plotting.GOLD, "D", r"$L=10,\ V/t=2.5$"),
        ]
        for L, V, color, marker, label in tv_specs:
            sub = [
                r for r in tv_gs if int(r["task.L"]) == L and math.isclose(float(r["task.V"]), V)
            ]
            Ms = np.array([int(r["task.M"]) for r in sub])
            errs = np.maximum(np.array([float(r["err_per_site"]) for r in sub]), 1e-12)
            vars_ = np.maximum(np.array([float(r["var_per_site"]) for r in sub]), 1e-12)
            ax_a.plot(Ms, errs, color=color, marker=marker, ls="-", lw=1.45, ms=4.8, label=label)
            ax_a.plot(
                Ms,
                vars_,
                color=color,
                marker=marker,
                ls="--",
                lw=1.05,
                ms=4.2,
                mfc="white",
                alpha=0.88,
            )

        ax_a.set_xscale("log", base=2)
        ax_a.set_yscale("log")
        ax_a.set_xticks([1, 2, 4, 8])
        ax_a.set_xticklabels(["1", "2", "4", "8"])
        ax_a.set_ylim(7.0e-7, 2.6e-1)
        ax_a.set_xlabel(r"Slater branches $M$")
        ax_a.set_ylabel(r"Error $\Delta E/L$ (solid), $\mathrm{Var}(H)/L$ (dashed)")
        ax_a.set_title(r"(a) 1D $t\mathrm{-}V$ ground state & exact variance")
        leg_a1 = ax_a.legend(loc="lower left", fontsize=7.8, handlelength=1.45)
        style_handles = [
            Line2D([0], [0], color=plotting.INK, ls="-", marker="o", ms=4.2, label=r"$(E_M - E_{\mathrm{ED}})/L$"),
            Line2D(
                [0],
                [0],
                color=plotting.INK,
                ls="--",
                marker="o",
                mfc="white",
                ms=4.2,
                label=r"$\mathrm{Var}_M(H)/L$",
            ),
        ]
        ax_a.legend(handles=style_handles, loc="upper right", fontsize=7.6, handlelength=1.8)
        ax_a.add_artist(leg_a1)

        vn_rows = [r for r in tv_th if r["task.objective"] == "vn"]
        r2_rows = [r for r in tv_th if r["task.objective"] == "renyi2"]
        Ts_all = sorted({float(r["task.T"]) for r in vn_rows})
        F_ed = [
            float(next(r for r in vn_rows if math.isclose(float(r["task.T"]), tval))["F_ed_per_site"])
            for tval in Ts_all
        ]
        F2_opt = [
            float(
                next(r for r in vn_rows if math.isclose(float(r["task.T"]), tval))[
                    "F2_opt_ed_per_site"
                ]
            )
            for tval in Ts_all
        ]
        ax_b.plot(Ts_all, F_ed, color=plotting.INK, lw=1.7, ls="-", label=r"Exact Gibbs $F_{\mathrm{ED}}/L$")
        ax_b.plot(
            Ts_all,
            F2_opt,
            color=plotting.GRAY,
            lw=1.3,
            ls=":",
            label=r"Exact Rényi-2 min $F_2^*/L$",
        )
        m_colors = {1: plotting.GRAY, 2: plotting.GOLD, 4: plotting.TEAL, 8: plotting.BLUE}
        m_markers = {1: "v", 2: "s", 4: "^", 8: "o"}
        for M in (1, 2, 4, 8):
            sub = sorted(
                [r for r in vn_rows if int(r["task.M"]) == M],
                key=lambda r: float(r["task.T"]),
            )
            ax_b.plot(
                [float(r["task.T"]) for r in sub],
                [float(r["F_vn_per_site"]) for r in sub],
                color=m_colors[M],
                marker=m_markers[M],
                ls="-",
                lw=1.25,
                ms=4.2,
                label=rf"$F_{{\mathrm{{vN}}}}$ ($M={M}$)",
            )
        sub_r2 = sorted(
            [r for r in r2_rows if int(r["task.M"]) == 8],
            key=lambda r: float(r["task.T"]),
        )
        ax_b.plot(
            [float(r["task.T"]) for r in sub_r2],
            [float(r["F_2_per_site"]) for r in sub_r2],
            color=plotting.RUST,
            marker="D",
            mfc="white",
            ls="--",
            lw=1.35,
            ms=4.4,
            label=r"$F_2$ ($M=8$)",
        )
        ax_b.set_xlabel(r"Temperature $T/t$")
        ax_b.set_ylabel(r"Free energy per site $F(T)/L$ ($t$)")
        ax_b.set_title(r"(b) 1D $t\mathrm{-}V$ canonical mixture ($L=8,\ V/t=1.5$)")
        ax_b.legend(loc="lower left", fontsize=7.3, ncol=2, columnspacing=0.9, handlelength=1.45)

        _save_webp(fig, "repro_2611_tv_ground_and_mixture.webp")


def plot_1408_hubbard_figures() -> None:
    """Split 2D repulsive Hubbard into Fig. 2 (error vs variance) and Fig. 3 (correlation recovery)."""
    hub_2d = _read_csv(HERE / "hubbard_2d.csv")
    hub_hpc = _read_csv(HERE / "hubbard4x4_hpc.csv")

    hub_specs = [
        (2, 4, 4.0, plotting.BLUE, "o", r"$2\times 4,\ U/t=4$"),
        (2, 4, 8.0, plotting.RUST, "s", r"$2\times 4,\ U/t=8$"),
        (4, 4, 4.0, plotting.TEAL, "^", r"$4\times 4,\ U/t=4$"),
        (4, 4, 8.0, plotting.GOLD, "D", r"$4\times 4,\ U/t=8$"),
    ]
    hpc_specs = [
        (4.0, plotting.TEAL, "*", r"$4\times 4,\ U/t=4$ ($|G|=256$)"),
        (8.0, plotting.GOLD, "P", r"$4\times 4,\ U/t=8$ ($|G|=256$)"),
    ]

    # --- arXiv:1408.2567 Fig. 2: Energy error vs exact variance (including |G|=256 4x4 VAP) ---
    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.3, 4.8))

        for Lx, Ly, U, color, marker, label in hub_specs:
            sub_p = [
                r
                for r in hub_2d
                if int(r["task.Lx"]) == Lx
                and int(r["task.Ly"]) == Ly
                and math.isclose(float(r["task.U"]), U)
                and _as_bool(r["task.projected"])
            ]
            sub_u = [
                r
                for r in hub_2d
                if int(r["task.Lx"]) == Lx
                and int(r["task.Ly"]) == Ly
                and math.isclose(float(r["task.U"]), U)
                and not _as_bool(r["task.projected"])
            ]
            ax.plot(
                [float(r["var_per_site"]) for r in sub_p],
                [float(r["err_per_site"]) for r in sub_p],
                color=color,
                marker=marker,
                ls="-",
                lw=1.35,
                ms=4.6,
                label=label,
            )
            ax.plot(
                [float(r["var_per_site"]) for r in sub_u],
                [float(r["err_per_site"]) for r in sub_u],
                color=color,
                marker=marker,
                mfc="white",
                ls="--",
                lw=0.95,
                ms=3.8,
                alpha=0.75,
            )

        # Overlay full space-group + spin-flip |G|=256 VAP on 4x4 (M=1..16)
        for U, color, marker, _ in hpc_specs:
            sub_h = sorted(
                [r for r in hub_hpc if math.isclose(float(r["U"]), U)],
                key=lambda r: int(r["M"]),
            )
            vx = [float(r["var_per_site"]) for r in sub_h]
            ey = [float(r["E_per_site"]) - float(r["E_ed_per_site"]) for r in sub_h]
            ax.plot(
                vx,
                ey,
                color=color,
                marker=marker,
                ls="-.",
                lw=1.45,
                ms=6.4 if marker == "*" else 5.2,
                mec=plotting.INK,
                mew=0.5,
                zorder=5,
            )
            if math.isclose(U, 4.0):
                ax.annotate(
                    r"$|G|=256,\ M=16$" "\n" r"($0.57\%$ err)",
                    xy=(vx[-1], ey[-1]),
                    xytext=(0.145, 0.004),
                    fontsize=7.4,
                    color=plotting.INK,
                    va="bottom",
                    arrowprops={
                        "arrowstyle": "->",
                        "color": plotting.GRAY,
                        "lw": 0.9,
                        "connectionstyle": "arc3,rad=-0.10",
                    },
                )

        ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.8)
        ax.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.8)
        ax.set_xlim(0.0, 0.395)
        ax.set_ylim(0.0, 0.125)
        ax.set_xlabel(r"Exact energy variance per site $\mathrm{Var}_M(H)/N$ ($t^2$)")
        ax.set_ylabel(r"Energy error $(E_M - E_{\mathrm{ED}})/N$ ($t$)")
        ax.set_title(r"2D repulsive Hubbard: exact variance vs. energy error")
        leg1 = ax.legend(loc="upper left", fontsize=7.6, handlelength=1.4)
        proj_handles = [
            Line2D(
                [0],
                [0],
                color=plotting.INK,
                ls="-.",
                marker="*",
                ms=6.2,
                label=r"$|G|=256$ VAP ($4\times 4,\,M\leq 16$)",
            ),
            Line2D([0], [0], color=plotting.INK, ls="-", marker="o", ms=4.2, label=r"$\hat{P}_{\mathbf{k}=0}$ VAP ($M\leq 8$)"),
            Line2D(
                [0],
                [0],
                color=plotting.INK,
                ls="--",
                marker="o",
                mfc="white",
                ms=4.0,
                label=r"Unprojected ($M\leq 8$)",
            ),
        ]
        ax.legend(handles=proj_handles, loc="lower right", fontsize=7.3, handlelength=1.75)
        ax.add_artist(leg1)
        _save_webp(fig, "repro_1408_fig2_hubbard_error_var.webp")

    # --- arXiv:1408.2567 Fig. 3: Correlation-energy recovery vs branch count M ---
    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.3, 4.8))

        for Lx, Ly, U, color, marker, label in hub_specs:
            sub_p = [
                r
                for r in hub_2d
                if int(r["task.Lx"]) == Lx
                and int(r["task.Ly"]) == Ly
                and math.isclose(float(r["task.U"]), U)
                and _as_bool(r["task.projected"])
            ]
            sub_u = [
                r
                for r in hub_2d
                if int(r["task.Lx"]) == Lx
                and int(r["task.Ly"]) == Ly
                and math.isclose(float(r["task.U"]), U)
                and not _as_bool(r["task.projected"])
            ]
            ax.plot(
                [int(r["task.M"]) for r in sub_p],
                [float(r["corr_recovery_pct"]) for r in sub_p],
                color=color,
                marker=marker,
                ls="-",
                lw=1.4,
                ms=4.6,
                label=label,
            )
            ax.plot(
                [int(r["task.M"]) for r in sub_u],
                [float(r["corr_recovery_pct"]) for r in sub_u],
                color=color,
                marker=marker,
                mfc="white",
                ls="--",
                lw=0.95,
                ms=3.8,
                alpha=0.75,
            )

        for U, color, marker, _ in hpc_specs:
            sub_h = sorted(
                [r for r in hub_hpc if math.isclose(float(r["U"]), U)],
                key=lambda r: int(r["M"]),
            )
            Ms_h = [int(r["M"]) for r in sub_h]
            rec_h = [float(r["corr_recovery_pct"]) for r in sub_h]
            ax.plot(
                Ms_h,
                rec_h,
                color=color,
                marker=marker,
                ls="-.",
                lw=1.55,
                ms=6.6 if marker == "*" else 5.2,
                mec=plotting.INK,
                mew=0.5,
                zorder=5,
            )
            ax.text(
                Ms_h[-1] * 1.04,
                rec_h[-1],
                rf"${rec_h[-1]:.1f}\%$",
                fontsize=7.6,
                color=plotting.INK,
                va="center",
            )

        ax.axhline(100.0, color=plotting.GRAY, ls=":", lw=0.9)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 12, 16])
        ax.set_xticklabels(["1", "2", "4", "8", "12", "16"])
        ax.set_xlim(0.92, 23.0)
        ax.set_ylim(-3.0, 106.0)
        ax.set_xlabel(r"SpinSlater branches $M$")
        ax.set_ylabel(r"Correlation recovery $(E_{\mathrm{UHF}} - E_M)/(E_{\mathrm{UHF}} - E_{\mathrm{ED}})$ (%)")
        ax.set_title(r"2D Hubbard correlation-energy recovery")
        leg1 = ax.legend(loc="upper left", fontsize=7.6, handlelength=1.4)
        proj_handles = [
            Line2D([0], [0], color=plotting.INK, ls="-.", marker="*", ms=6.2, label=r"$|G|=256$ VAP ($4\times 4$)"),
            Line2D([0], [0], color=plotting.INK, ls="-", marker="o", ms=4.2, label=r"$\hat{P}_{\mathbf{k}=0}$ VAP"),
            Line2D([0], [0], color=plotting.INK, ls="--", marker="o", mfc="white", ms=4.0, label="Unprojected"),
        ]
        ax.legend(handles=proj_handles, loc="lower right", fontsize=7.4, handlelength=1.75)
        ax.add_artist(leg1)
        _save_webp(fig, "repro_1408_fig3_hubbard_recovery.webp")


def main() -> None:
    plot_2611_tv_ground_and_mixture()
    plot_1408_hubbard_figures()
    print(f"Generated 3 fermionic LCGS gallery figures in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
