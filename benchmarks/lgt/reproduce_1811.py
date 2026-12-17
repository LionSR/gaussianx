"""Generate standalone 1-to-1 figures for arXiv:1811.04899 (Sala et al., PoS LATTICE2018).

Reads the verified CSV datasets already produced by ``reproduce_u1.py``,
``reproduce_su2_static.py``, and ``reproduce_su2_dynamics.py`` (without modifying
any ``1805.05190`` PDFs) and renders exact 1-to-1 layouts matching:

- ``fig1_1811_u1.pdf``: 1x4 horizontal layout matching arXiv:1811.04899 Fig. 1(a-d).
- ``fig2_1811_su2.pdf``: 1x3 horizontal layout matching arXiv:1811.04899 Fig. 2(a, c, d).

Note on published source errata in arXiv:1811.04899:
- Fig. 1(c) caption misprints ``g = 0.1`` whereas the plotted flux data are ``m = 0.1, g = 1``
  (identical to arXiv:1805.05190 Fig. 3(b, e)).
- Fig. 2(a) caption misprints ``m = 0.5, g = 1`` whereas the plotted static potential
  (plateau ~ 2.76, sharp breaking at L/a = 8, C_2 jump from -0.75 to 0, even/odd s_1 flip)
  is ``m = 1, g = 1`` (identical to arXiv:1805.05190 Fig. 4(a, j)), and the caption labels
  the three panels ``(a)``, ``(c)``, ``(d)`` (omitting ``(b)``).
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gaussianx import plotting

OUT_DIR = Path(__file__).resolve().parent


def _read_csv(name: str) -> list[dict[str, str]]:
    with (OUT_DIR / name).open(newline="") as f:
        return list(csv.DictReader(f))


def plot_1811_fig1() -> None:
    pot_rows = _read_csv("fig1_u1_potential.csv")
    dyn_rows = _read_csv("fig2_3_u1_dynamics.csv")

    with plotting.style():
        fig, axes = plt.subplots(
            1,
            4,
            figsize=(12.2, 2.75),
            gridspec_kw={"width_ratios": [1.0, 1.0, 1.12, 1.12]},
        )

        # (a) Massive U(1) static potential, Q/g = 1, x = 100
        ax = axes[0]
        masses = [0.125, 0.25, 0.5, 0.75, 1.0, 2.0]
        colors_a = [
            plotting.BLUE,
            plotting.RUST,
            plotting.GOLD,
            plotting.PLUM,
            plotting.TEAL,
            plotting.INK,
        ]
        for mg, col in zip(masses, colors_a):
            sub = [
                r
                for r in pot_rows
                if r["panel"] == "b" and abs(float(r["m_over_g"]) - mg) < 1e-9
            ]
            sub.sort(key=lambda r: float(r["Lg"]))
            ax.plot(
                [float(r["Lg"]) for r in sub],
                [float(r["V_over_g"]) for r in sub],
                color=col,
                lw=1.5,
                label=f"{mg:g}",
            )
        ax.set_xlim(0.0, 15.0)
        ax.set_ylim(0.0, 6.0)
        ax.set_xticks([0, 3, 6, 9, 12, 15])
        ax.set_xlabel(r"$L \times g$")
        ax.set_ylabel(r"$V_q(L)/g$")
        ax.legend(title=r"$m/g$", loc="upper left", fontsize=7.5, title_fontsize=7.5)
        ax.text(0.95, 0.94, "(a)", transform=ax.transAxes, ha="right", va="top", fontweight="bold")

        # (b) Partial string breaking, m/g = 1, x = 100
        ax = axes[1]
        qs = [1.75, 2.5, 3.25]
        colors_b = [plotting.BLUE, plotting.RUST, plotting.TEAL]
        for qg, col in zip(qs, colors_b):
            sub = [
                r
                for r in pot_rows
                if r["panel"] == "c" and abs(float(r["Q_over_g"]) - qg) < 1e-9
            ]
            sub.sort(key=lambda r: float(r["Lg"]))
            ax.plot(
                [float(r["Lg"]) for r in sub],
                [float(r["V_over_g"]) for r in sub],
                color=col,
                lw=1.5,
                label=f"{qg:g}",
            )
        ax.set_xlim(0.0, 10.5)
        ax.set_ylim(0.0, 14.0)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_xlabel(r"$L \times g$")
        ax.set_ylabel(r"$V_q(L)/g$")
        ax.legend(title=r"$q/g$", loc="lower right", fontsize=7.5, title_fontsize=7.5)
        ax.text(0.95, 0.94, "(b)", transform=ax.transAxes, ha="right", va="top", fontweight="bold")

        # (c) & (d) U(1) free-string flux dynamics, m = 0.1, g = 1, L/a = 19, N = 100
        sub = [r for r in dyn_rows if r["regime"] == "m0.1_g1"]
        ts = sorted({float(r["t"]) for r in sub})
        links = sorted({int(r["link"]) for r in sub})
        t_idx = {t: i for i, t in enumerate(ts)}
        l_idx = {lk: i for i, lk in enumerate(links)}
        cmap = plotting.signed_colors()["cmap"]

        for ax, key, panel_lbl in [
            (axes[2], "flux_free_int", "(c)"),
            (axes[3], "flux_free_bare", "(d)"),
        ]:
            mat = np.zeros((len(links), len(ts)))
            for r in sub:
                mat[l_idx[int(r["link"])], t_idx[float(r["t"])]] = float(r[key])
            im = ax.imshow(
                np.clip(mat, -1.0, 1.0),
                aspect="auto",
                origin="upper",
                extent=[ts[0], ts[-1], links[-1], links[0]],
                cmap=cmap,
                vmin=-1.0,
                vmax=1.0,
            )
            ax.set_xlim(0.0, 30.0)
            ax.set_xticks([5, 10, 15, 20, 25, 30])
            ax.set_yticks([10, 20, 30, 40, 50, 60, 70, 80, 90])
            ax.set_xlabel(r"$t$")
            ax.set_ylabel(r"$n$")
            ax.text(
                0.93,
                0.94,
                panel_lbl,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontweight="bold",
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 1.2},
            )
            cbar = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03)
            cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
            cbar.ax.set_title(r"$\langle L_n \rangle$", fontsize=8.5, pad=4)

        plotting.savepdf(fig, OUT_DIR / "fig1_1811_u1.pdf")
        plt.close(fig)


def plot_1811_fig2() -> None:
    static_rows = _read_csv("fig4_su2_static.csv")
    flux_rows = _read_csv("fig6_su2_flux.csv")
    c2_rows = _read_csv("fig6_su2_dynamics.csv")

    with plotting.style():
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(11.6, 3.05),
            gridspec_kw={"width_ratios": [1.18, 1.25, 1.0]},
        )

        # (a) SU(2) static potential + sector signs + C_2(L) inset (actual plotted data: m=1, g=1)
        ax = axes[0]
        sub = [r for r in static_rows if r["col"] == "m1_g1"]
        sub.sort(key=lambda r: int(r["L"]))
        Ls = np.array([int(r["L"]) for r in sub])
        V_m1m1 = np.array([float(r["V_m1m1"]) for r in sub])
        L_p1 = np.array([int(r["L"]) for r in sub if r["V_p1m1"] != ""])
        V_p1m1 = np.array([float(r["V_p1m1"]) for r in sub if r["V_p1m1"] != ""])
        C2_gs = np.array([float(r["C2_gs"]) for r in sub])
        s1_gs = np.array([int(r["s1_gs"]) for r in sub])
        s2_gs = np.array([int(r["s2_gs"]) for r in sub])

        ax.plot(Ls, V_m1m1, "*", color=plotting.BLUE, ms=6.0, label=r"$s_1=s_2=-1$")
        ax.plot(L_p1, V_p1m1, "^", color=plotting.RUST, mfc="none", ms=5.5, mew=1.1, label=r"$-s_1=s_2=-1$")
        ax.set_xlim(0, 25)
        ax.set_ylim(0.0, 3.15)
        ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
        ax.set_xlabel(r"$L/a$")
        ax.set_ylabel(r"$V_q(L)/\varepsilon$", color=plotting.BLUE)
        ax.tick_params(axis="y", colors=plotting.BLUE)
        ax.set_title(r"(a) $m=1,\; g=1$ (printed as $m=0.5$)", fontsize=8.5)

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.plot(Ls, s1_gs, "s", color=plotting.TEAL, mfc="none", ms=4.5, mew=1.0, label=r"$s_1$")
        ax_r.plot(Ls, s2_gs, "x", color=plotting.PLUM, ms=4.5, mew=1.0, label=r"$s_2$")
        ax_r.set_ylim(-1.05, 1.05)
        ax_r.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax_r.tick_params(axis="y", colors=plotting.RUST)

        # Inset: C_2(L)
        ins = ax.inset_axes([0.39, 0.15, 0.58, 0.54])
        ins.set_facecolor("white")
        for sp in ("top", "right"):
            ins.spines[sp].set_visible(True)
        ins.plot(Ls, C2_gs, "o", color=plotting.BLUE, mfc=plotting.BLUE, ms=2.8)
        ins.set_xlim(0, 25)
        ins.set_ylim(-0.79, 0.06)
        ins.set_xticks([0, 4, 8, 12, 16, 20, 24])
        ins.set_yticks([-0.75, -0.6, -0.45, -0.3, -0.15, 0])
        ins.tick_params(labelsize=6.5)
        ins.set_xlabel(r"$L/a$", fontsize=7, labelpad=1)
        ins.set_ylabel(r"$C_2(L)$", fontsize=7, labelpad=1)

        # (c) SU(2) real-time color-flux profile, m=0.75, g=1.5, L/a=25
        ax = axes[1]
        f_sub = [r for r in flux_rows if r["config"] == "m0.75_g1.5_L25"]
        ts = sorted({float(r["t"]) for r in f_sub})
        links = sorted({int(r["link"]) for r in f_sub})
        t_idx = {t: i for i, t in enumerate(ts)}
        l_idx = {lk: i for i, lk in enumerate(links)}
        mat = np.zeros((len(links), len(ts)))
        for r in f_sub:
            mat[l_idx[int(r["link"])], t_idx[float(r["t"])]] = float(r["L2_sq"])
        im = ax.imshow(
            mat,
            aspect="auto",
            origin="upper",
            extent=[ts[0], ts[-1], links[-1], links[0]],
            cmap="turbo",
        )
        ax.set_xlim(0.0, 30.0)
        ax.set_xticks([3, 6, 9, 12, 15, 18, 21, 24, 27, 30])
        ax.set_yticks([10, 20, 30, 40, 50, 60, 70, 80, 90])
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$n$")
        ax.set_title(r"(c) $m=0.75,\; g=1.5,\; L/a=25$", fontsize=8.5)
        cbar = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.03)
        cbar.ax.set_title(r"$\langle \mathbf{L}_n^2 \rangle$", fontsize=8.5, pad=4)

        # (d) Corresponding correlation function C_2(t)
        ax = axes[2]
        c_sub = [r for r in c2_rows if r["config"] == "m0.75_g1.5_L25"]
        t_c = np.array([float(r["t"]) for r in c_sub])
        c2 = np.array([float(r["C2"]) for r in c_sub])
        ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
        ax.axhline(-0.75, color=plotting.GRAY, ls=":", lw=0.7)
        ax.plot(t_c, c2, color=plotting.BLUE, lw=1.35)
        ax.set_xlim(0.0, 30.0)
        ax.set_ylim(-0.76, 0.06)
        ax.set_xticks([5, 10, 15, 20, 25, 30])
        ax.set_yticks([-0.75, -0.6, -0.45, -0.3, -0.15, 0])
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$C_2(t)$")
        ax.set_title(r"(d) External-charge $C_2(t)$", fontsize=8.5)

        plotting.savepdf(fig, OUT_DIR / "fig2_1811_su2.pdf")
        plt.close(fig)


def main() -> None:
    plot_1811_fig1()
    plot_1811_fig2()
    print("Wrote fig1_1811_u1.pdf and fig2_1811_su2.pdf")


if __name__ == "__main__":
    main()
