"""Plot clean standalone 1-to-1 FlowNGS reproductions of Shi, Demler & Cirac (1707.05902) Figs. 1 & 3.

Reads the already computed N=50 LLP polaron CSV datasets in ``benchmarks/polaron/published/``
and renders standalone figures in ``flowngs.plotting.style()`` matching the panel structure
and axis ranges of Figs. 1 and 3 of arXiv:1707.05902 (no digitized overlay markers).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from flowngs import plotting

ROOT = Path(__file__).resolve().parent
PUB = ROOT / "published"


def _lowest_branch(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.groupby(["model", "g", "k"])["E"].idxmin()
    return df.loc[idx].sort_values(["model", "g", "k"]).reset_index(drop=True)


def main() -> None:
    bands = _lowest_branch(pd.read_csv(PUB / "bands_N50.csv"))
    coupling = pd.read_csv(PUB / "coupling_N50.csv")
    coupling = (
        coupling.loc[coupling.groupby(["model", "g"])["E"].idxmin()]
        .sort_values("g")
        .reset_index(drop=True)
    )

    g_styles = [
        (0.5, plotting.BLUE, "-", None, r"$g=0.5$"),
        (1.0, plotting.RUST, "-", "^", r"$g=1.0$"),
        (1.5, plotting.INK, "-", "o", r"$g=1.5$"),
        (2.0, plotting.TEAL, "-", "s", r"$g=2.0$"),
    ]

    with plotting.style():
        # --- Fig. 1: 2x2 Holstein polaron dispersion, residue, and coupling crossover ---
        fig1, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
        hol = bands[bands["model"] == "Holstein"]

        for g_val, col, ls, mk, lbl in g_styles:
            sub = hol[np.isclose(hol["g"], g_val)]
            kw = dict(color=col, linestyle=ls, label=lbl, markevery=2 if mk else None)
            if mk:
                kw.update(marker=mk, markersize=3.4, markerfacecolor="white", markeredgewidth=0.9)
            axes[0, 0].plot(sub["k"], sub["E"], **kw)
            axes[0, 1].plot(sub["k"], sub["Z"], **kw)

        axes[0, 0].set_title(r"(a) Holstein dispersion $E_k$")
        axes[0, 0].set_xlabel(r"$k$")
        axes[0, 0].set_ylabel(r"$E_k$")
        axes[0, 0].set_xlim(0.0, np.pi)
        axes[0, 0].set_ylim(-10.0, 0.0)
        axes[0, 0].legend(loc="center right", bbox_to_anchor=(0.99, 0.37), ncol=2, columnspacing=0.9)

        axes[0, 1].set_title(r"(b) Quasiparticle residue $Z_k$")
        axes[0, 1].set_xlabel(r"$k$")
        axes[0, 1].set_ylabel(r"$Z_k$")
        axes[0, 1].set_xlim(0.0, np.pi)
        axes[0, 1].set_ylim(0.0, 1.0)
        axes[0, 1].legend(loc="upper right")

        c_hol = coupling[coupling["model"] == "Holstein"]
        lam = (c_hol["g"].to_numpy() ** 2) / 0.5  # g^2 / (omega_0 * t_0), omega_0 = 0.5, t_0 = 1
        axes[1, 0].plot(lam, c_hol["E"], color=plotting.BLUE)
        axes[1, 0].set_title(r"(c) Ground-state energy $E_0$")
        axes[1, 0].set_xlabel(r"$g^2 / (\omega_0 t_0)$")
        axes[1, 0].set_ylabel(r"$E_0$")
        axes[1, 0].set_xlim(0.0, 8.0)
        axes[1, 0].set_ylim(-8.0, -2.0)

        axes[1, 1].plot(lam, c_hol["Z"], color=plotting.BLUE)
        axes[1, 1].set_title(r"(d) Ground-state residue $Z_0$")
        axes[1, 1].set_xlabel(r"$g^2 / (\omega_0 t_0)$")
        axes[1, 1].set_ylabel(r"$Z_0$")
        axes[1, 1].set_xlim(0.0, 8.0)
        axes[1, 1].set_ylim(0.0, 1.0)

        plotting.savepdf(fig1, ROOT / "fig1_holstein.pdf")
        plt.close(fig1)

        # --- Fig. 3: 1x2 SSH polaron dispersion and residue ---
        fig3, axes3 = plt.subplots(1, 2, figsize=(7.2, 3.0))
        ssh = bands[bands["model"] == "SSH"]

        for g_val, col, ls, mk, lbl in g_styles:
            sub = ssh[np.isclose(ssh["g"], g_val)]
            kw = dict(color=col, linestyle=ls, label=lbl, markevery=2 if mk else None)
            if mk:
                kw.update(marker=mk, markersize=3.4, markerfacecolor="white", markeredgewidth=0.9)
            axes3[0].plot(sub["k"], sub["E"], **kw)
            axes3[1].plot(sub["k"], sub["Z"], **kw)

        axes3[0].set_title(r"(a) SSH dispersion $E_k$")
        axes3[0].set_xlabel(r"$k$")
        axes3[0].set_ylabel(r"$E_k$")
        axes3[0].set_xlim(0.0, np.pi)
        axes3[0].set_ylim(-10.0, 0.0)

        axes3[1].set_title(r"(b) Quasiparticle residue $Z_k$")
        axes3[1].set_xlabel(r"$k$")
        axes3[1].set_ylabel(r"$Z_k$")
        axes3[1].set_xlim(0.0, np.pi)
        axes3[1].set_ylim(0.0, 1.0)
        axes3[1].legend(loc="upper right")

        plotting.savepdf(fig3, ROOT / "fig3_ssh.pdf")
        plt.close(fig3)


if __name__ == "__main__":
    main()
