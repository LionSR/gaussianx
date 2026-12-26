r"""Figures 2–9 of `arXiv:1408.2567` in the layout of the paper, and the energies of its Tables I and II.

The functions take the tables in `data_1408/` as data frames and the arrays of its NetCDF files as dictionaries. They
return the figure. `FIGURES` holds the function and the file for each figure of the paper.
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable

from gaussianx.plotting import BLUE, INK, PLUM, RUST, TEAL

# Errors in % of variational Monte Carlo with a CPS-Pfaffian ansatz, read from Fig. 2 of the paper
VMC_ERRORS = {2: 0.24, 4: 0.69, 8: 0.93, 12: 0.45, 16: 0.41}


def fig2(energies):
    r"""Relative errors of the energy on the half-filled $4 \times 4$ lattice."""
    rows = energies[energies.Ne == 16].sort_values("U")
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot(*zip(*VMC_ERRORS.items()), "-D", color=INK, label="VMC, CPS-Pfaffian (from the paper)")
    for name, color, n in (("E_SR_per_site", BLUE, 1), ("E_FED_per_site", RUST, rows.n_det.max())):
        ax.plot(rows.U, 100 * (1 - rows[name] / rows.E_ED_per_site), "-D", color=color, label=f"UHF-FED, $n = {n}$")
    ax.set(xlabel=r"$U/t$", ylabel=r"$100 \times (E_{\mathrm{exact}} - E) / E_{\mathrm{exact}}$")
    ax.set_ylim(bottom=0)
    ax.legend()
    return fig


def fig3(data):
    r"""Correlation energy (Eq. 7) of the half-filled $6 \times 6$ and $8 \times 8$ lattices at $U = 4t$."""
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for L, color, irrep in ((6, RUST, "B_1"), (8, BLUE, "A_1")):
        kappa = data[f"kappa_L{L}"]
        label = rf"${L} \times {L}$ UHF-FED ($^1{irrep}$)"
        ax.plot(1 / np.arange(1, len(kappa) + 1), kappa, "-o", color=color, label=label)
    ax.set(xlabel=r"$1/n$", ylabel=r"$\kappa\,(\%)$", xlim=(0, 1.02))
    ax.legend(title="$U = 4t$")
    return fig


def stripes(data, U):
    r"""Figs. 4 ($U = 8t$) and 5 ($2t$): spin and charge densities of three determinants on $16 \times 4$ sites.

    The areas of the circles are proportional to the densities. Blue is positive and red is negative.
    """
    fig, axes = plt.subplots(3, 2, figsize=(10.4, 6.2), sharex=True, sharey=True)
    titles = {"sd": r"spin $\xi^r(\mathbf{i})$", "cd": r"charge $\xi^r_{\mathrm{ch}}(\mathbf{i})$"}
    for column, (name, title) in zip(axes.T, titles.items()):
        densities = data[f"{name}_U{U}"]
        for ax, density in zip(column, densities):
            area = 260 * np.abs(density) / np.abs(densities).max()
            colors = np.where(density >= 0, BLUE, RUST)
            ax.scatter(*np.indices(density.shape) + 1, s=area, c=colors.ravel(), linewidths=0)
        column[0].set_title(title, loc="center")
        column[-1].set_xlabel("$i_x$")
    for ax, letter in zip(axes.T.flat, "abcdef"):
        ax.text(0.0, 1.03, f"({letter})", transform=ax.transAxes)
    for ax in axes[:, 0]:
        ax.set_ylabel("$i_y$")
    axes[0, 0].set(xlim=(0.4, 16.6), ylim=(0.4, 4.6), xticks=range(2, 17, 2), yticks=range(1, 5))
    return fig


def along(ax, values, path):
    r"""Values on a path through the momenta of the $4 \times 4$ lattice, which are given in units of $\pi/2$."""
    ax.plot([values[q] for q in path], "-D", color=INK)
    ax.set_xticks(range(len(path)), [f"({qx},{qy})" for qx, qy in path])


def fig6(data):
    r"""Momentum distribution of 14 electrons on $4 \times 4$ sites at $U = 8t$."""
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    along(ax, data["nk_U8"], [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (1, 1), (0, 0)])
    ax.set(xlabel=r"$q_x, q_y$ (in units of $\pi/2$)", ylabel="$n(q_x, q_y)$", ylim=(0, 2), title="UHF-FED, $U = 8t$")
    return fig


def fig7(data):
    r"""Spin structure factor of 14 electrons on $4 \times 4$ sites."""
    fig, axes = plt.subplots(3, 1, figsize=(5.8, 8.6), sharex=True, sharey=True)
    for ax, letter, U in zip(axes, "cba", (12, 8, 4)):
        along(ax, data[f"S_q_U{U}"], [(0, 0), (1, 1), (2, 2), (3, 3), (2, 3), (1, 3), (0, 3), (0, 2), (0, 1)])
        ax.set(ylabel="$S(q_x, q_y)$", title=f"({letter}) UHF-FED, $U = {U}t$")
    axes[0].set_ylim(bottom=0)
    axes[-1].set_xlabel(r"$q_x, q_y$ (in units of $\pi/2$)")
    return fig


def bars(ax, blocks, label):
    r"""One block of bars for each name: the values for $0 \leq q_x, q_y \leq \pi$ on the $16 \times 4$ lattice."""
    blocks = {name: values[:9, :3] for name, values in blocks.items()}
    lowest, highest = min(0, *map(np.min, blocks.values())), max(map(np.max, blocks.values()))
    colors = ScalarMappable(plt.Normalize(lowest, highest), "viridis")
    first = 4.6 * np.arange(len(blocks))  # position of each block along q_y
    ax.computed_zorder = False  # draw in the order below, from back to front
    for y, (name, values) in reversed([*zip(first, blocks.items())]):
        qx, qy = np.indices(values.shape).reshape(2, -1)
        shades = colors.to_rgba(values.ravel())
        ax.bar3d(qx, y + qy, 0, 0.85, 0.85, values.ravel(), color=shades, edgecolor="0.15", linewidth=0.35)
        box = {"facecolor": "white", "alpha": 0.8, "linewidth": 0, "pad": 1}
        ax.text(3.8, y + 1.2, 1.08 * highest, name, ha="center", va="bottom", bbox=box)
    ax.set(xlabel=r"$8 q_x / \pi$", ylabel=r"$2 q_y / \pi$", zlabel=label, zlim=(lowest, 1.14 * highest))
    ax.set_yticks(np.add.outer(first, [0.4, 2.4]).ravel(), ["0", "2"] * len(blocks))
    ax.view_init(elev=25, azim=-46)
    ax.figure.colorbar(colors, ax=ax, shrink=0.65, pad=0.08)


def fig8(data):
    r"""Momentum distribution, spin and charge correlations of 56 electrons on $16 \times 4$ sites."""
    fig, axes = plt.subplots(3, 1, figsize=(6.8, 12.2), subplot_kw={"projection": "3d"})
    panels = {"nk": "$n(q_x, q_y)$", "S_q": "$S(q_x, q_y)$", "D_q": "$D(q_x, q_y)$"}
    for ax, (name, label) in zip(axes, panels.items()):
        order = (12, 8, 4, 2) if name == "nk" else (2, 4, 8, 12)
        bars(ax, {f"$U = {U}t$": data[f"{name}_U{U}"] for U in order}, label)
    return fig


def fig9(data):
    r"""Pair correlations of 56 electrons on $16 \times 4$ sites at $U = 12t$ with and without vertex corrections."""
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 8.6), subplot_kw={"projection": "3d"})
    for ax, pair in zip(axes, ("2s", "2d")):
        blocks = {"v.c.": data[f"M{pair}_vc_q_U12"], "non v.c.": data[f"M{pair}_q_U12"]}
        bars(ax, blocks, rf"$M_{{{pair}}}(q_x, q_y)$")
    axes[0].set_title("$U = 12t$")
    return fig


def tables(bases, printed):
    """Differences from the printed energies of Table I, and energies of Table II against the number of determinants."""
    grown = bases[bases.run == "grow"]
    fig, (ax_1, ax_2) = plt.subplots(1, 2, figsize=(10.4, 4.2), width_ratios=[1.5, 1])
    first = printed[printed.table == "I"].merge(grown, on=["ansatz", "U", "Ne", "n"])
    difference = 1e4 * (first.E_per_site - first.E_published)
    rounding = [0.5 * 10.0 ** (4 - len(E.partition(".")[2])) for E in first.E]  # half of the last printed digit
    label = "gaussianx $-$ paper, with the rounding of the paper"
    ax_1.errorbar(first.index, difference, rounding, fmt="D", capsize=2.5, color=RUST, label=label)
    ax_1.axhline(0, color="0.5", lw=0.7)
    ax_1.set_xticks(first.index, [f"{row.U}/{row.Ne}/{row.n}" for row in first.itertuples()], rotation=60)
    ax_1.set_xlabel("Rows of Table I, $U/t$ / $N_e$ / $n$")
    ax_1.set_ylabel(r"$10^4 \times (E - E_{\mathrm{paper}}) / N$ (in units of $t$), GHF-FED")
    ax_1.set_ylim(top=1.25)
    ax_1.legend()

    colors = {(4, 12): BLUE, (8, 12): RUST, (4, 14): TEAL, (8, 14): PLUM}
    for row in printed[printed.table == "II"].astype({"E": float}).itertuples():
        steps = grown[(grown.ansatz == row.ansatz) & (grown.U == row.U) & (grown.Ne == row.Ne)]
        color, collinear = colors[row.U, row.Ne], row.ansatz == "uhf"
        label = f"{row.ansatz.upper()}, $U = {row.U}t$, $N_e = {row.Ne}$"
        ax_2.loglog(steps.n, 16 * steps.E_per_site - row.E_ED, "-" if collinear else "--", color=color, label=label)
        ax_2.plot(row.n, row.E - row.E_ED, "*", ms=9, color=color, mfc=color if collinear else "none")
    ax_2.set_xlabel("Number of determinants $n$")
    ax_2.set_ylabel(r"$E - E_{\mathrm{ED}}$ (in units of $t$), stars: Table II")
    ax_2.legend(fontsize=7)
    return fig


FIGURES = {
    "fig2_4x4_err": (fig2, "table1_4x4.csv"),
    "fig3_kappa": (fig3, "fig3_kappa_6x6_8x8.nc"),
    "fig4_stripes_u8": (partial(stripes, U=8), "hubbard_16x4_figs4589.nc"),
    "fig5_stripes_u2": (partial(stripes, U=2), "hubbard_16x4_figs4589.nc"),
    "fig6_nk_4x4": (fig6, "hubbard_4x4_figs67.nc"),
    "fig7_sq_4x4": (fig7, "hubbard_4x4_figs67.nc"),
    "fig8_16x4_corr": (fig8, "hubbard_16x4_figs4589.nc"),
    "fig9_16x4_pair": (fig9, "hubbard_16x4_figs4589.nc"),
}
