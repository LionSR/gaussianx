"""Static charges in SU(2) lattice gauge theory, arXiv:1805.05190 Figs. 4 and 5."""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaussianx import plotting

GREEN, PURPLE = "#2E7D32", "#9C27B0"


def plot_sectors(ax, rows):
    """Both parity sectors and the signs (s1, s2) of the lower one."""
    ax.plot(rows.L, rows.V_m1m1, "*", color=plotting.BLUE, ms=4.5, label=r"$(s_1,s_2)=(-1,-1)$")
    even = rows.dropna(subset="V_p1m1")
    ax.plot(even.L, even.V_p1m1, "^", color=plotting.RUST, ms=4.0, label=r"$(s_1,s_2)=(+1,-1)$")
    ax.plot(rows.L, rows.V_gs, "o", mfc="none", mec=plotting.INK, ms=5.0, lw=0.8, label="Global GS")
    signs = ax.twinx()
    signs.spines["right"].set_visible(True)
    signs.spines["right"].set_color(plotting.GRAY)
    signs.plot(rows.L, rows.s1_gs, "s", mfc="none", mec=GREEN, ms=3.5, label=r"$s_1$ (GS)")
    signs.plot(rows.L, rows.s2_gs, "x", color=PURPLE, ms=3.5, label=r"$s_2$ (GS)")
    signs.set(ylim=(-1.15, 1.15), yticks=[-1, 0, 1])
    signs.set_ylabel(r"$s_1,\; s_2$", fontsize=8)
    handles, labels = (
        a + b for a, b in zip(ax.get_legend_handles_labels(), signs.get_legend_handles_labels())
    )
    ax.legend(handles, labels, loc="center right", fontsize=6.5)


@plotting.style()
def plot_fig4(potential, flux, path):
    fig, axes = plt.subplots(4, 3, figsize=(10.8, 10.6))
    limits = [(0.0, 3.15), (0.5, 2.05), (0.5, 2.65)]
    for i, (name, rows) in enumerate(potential.groupby("col", sort=False)):
        top, string, broken, static = axes[:, i]
        letters = [f"({'abcdefghijkl'[3 * k + i]})" for k in range(4)]
        if i == 0:
            plot_sectors(top, rows)
        else:
            top.plot(rows.L, rows.V_gs, "*", color=plotting.BLUE, ms=4.8, label="Non-Gaussian GS")
            top.legend(loc="lower right", fontsize=7.5)
        m, g = rows.m.iloc[0], rows.g.iloc[0]
        top.set(ylim=limits[i], xlim=(0.5, 24.5), xlabel=r"$L/a$")
        top.set_title(rf"{letters[0]} $m={m:g},\; g={g:g}$")
        for ax, regime, letter, title in (
            (string, "string", letters[1], "String"),
            (broken, "broken", letters[2], "Broken string"),
        ):
            profile = flux[(flux.col == name) & (flux.regime == regime)]
            ax.plot(profile.link, profile.L2_sq, color=plotting.RUST, lw=1.35)
            ax.set(xlim=(1, 39), xlabel=r"link $n$")
            ax.set_title(rf"{letter} {title} ($L/a={profile.L.iloc[0]}$)")
        for level in (0.0, -0.75):
            static.axhline(level, color=plotting.GRAY, ls=":", lw=0.7)
        static.plot(rows.L, rows.C2_gs, "*", color=plotting.BLUE, ms=4.8)
        static.set(xlim=(0.5, 24.5), ylim=(-0.78, 0.05), xlabel=r"$L/a$")
        static.set_title(f"{letters[3]} Static correlation")
    flux_label = r"$\langle \mathbf{L}_n^2 \rangle$"
    for ax, label in zip(axes[:, 0], (r"$V_Q(L)/\varepsilon$", flux_label, flux_label, r"$C_2(L)$")):
        ax.set_ylabel(label)
    plotting.savepdf(fig, path)


@plotting.style()
def plot_fig5(correlations, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    titles = (
        r"(a) String regime ($L/a={},\; n_1=8$)",
        r"(b) Broken string ($L/a={},\; n_1=8$)",
    )
    for ax, title, (L, rows) in zip(axes, titles, correlations.groupby("L")):
        ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
        for a, fmt, style in (
            ("x", "--", dict(color=plotting.RUST, lw=1.35)),
            ("y", "o", dict(mfc="none", mec=plotting.BLUE, ms=4.5)),
            ("z", "x", dict(color=plotting.INK, ms=4.0)),
        ):
            label = rf"$C_{{\mathrm{{dyn}}}}^{a}$"
            ax.plot(rows.site, rows[f"C_dyn_{a}"], fmt, label=label, **style)
        ax.set(xlim=(0.5, 40.5), xlabel=r"site $n$")
        ax.set_ylabel(r"$C_{\mathrm{dyn}}^\alpha(n_1, n)$")
        ax.set_title(title.format(L))
        ax.legend(loc="lower right", fontsize=8)
    plotting.savepdf(fig, path)


if __name__ == "__main__":
    potential, flux, correlations, fig4, fig5 = sys.argv[1:]
    plot_fig4(pd.read_csv(potential), pd.read_csv(flux), fig4)
    plot_fig5(pd.read_csv(correlations), fig5)
