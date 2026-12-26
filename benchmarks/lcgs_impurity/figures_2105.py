r"""Figures 1–7 of `arXiv:2105.01088` in the layout of the paper, drawn from the arrays in `data_2105/`.

The functions `fig1` to `fig7` take the arrays of a file as attributes of `d`. They return the figure and the numbers of
this figure for `data_2105/summary_metrics.json`. `FIGURES` holds the function and the files for each figure.
"""

import math

import matplotlib.pyplot as plt
import numpy as np
from impurity import screening_cloud
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

COLORS = plt.get_cmap("tab10").colors
NOTE = "#444444"


def tag(ax, x, y, text, size=10.5, **style):
    """Write `text` at the position `(x, y)` in units of the axes."""
    ax.text(x, y, text, transform=ax.transAxes, fontsize=size, **style)


def multiples(power: int) -> FuncFormatter:
    r"""Tick labels $m \times 10^\mathrm{power}$."""

    def label(value, _):
        factor = round(value / 10.0**power, 1)
        return rf"${factor:g}\times 10^{{{power}}}$" if factor else "$0$"

    return FuncFormatter(label)


def power_law(x, y) -> tuple[float, float]:
    r"""Exponent and amplitude of the fit $y = a x^{-\nu}$."""
    slope, offset = np.polyfit(np.log(x), np.log(y), 1)
    return -slope, math.exp(offset)


def fig1(d):
    """Variance of the energy for sums of Slater determinants, and the extrapolation of the energy to zero variance."""
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(4.9, 4.9), layout="none", gridspec_kw={"hspace": 0.44})
    offset = round(float(d.E_star), 3)
    energies, window = d.E_grid - offset, np.array([0.0, 1e-4])
    near = d.var_grid <= window[1]
    for color, n, variance, energy, shown in zip(COLORS, d.n_list, d.var_grid, energies, near):
        ax_a.loglog(d.R_vals, variance, color=color, lw=2.0, label=rf"$n={n}$")
        ax_b.scatter(variance[shown], energy[shown], color=color, s=20, zorder=3)
    line = d.E_star - offset + d.slope_fit * window
    power = math.floor(math.log10(d.sigma_E_star))
    error = rf"{d.sigma_E_star / 10.0**power:.1f}\times 10^{{{power}}}"
    ax_b.plot(window, line, "k--", lw=1.6, zorder=4, label=rf"$E^* = {d.E_star:.6f} \pm {error}$")

    ax_a.set(xlabel="Ansatz Rank ($R$)", ylabel=r"$\delta_H^2$", xlim=(0.88, d.R_vals[-1] * 1.12))
    ax_a.set_ylim(max(0.55 * d.var_grid.min(), 1e-7), 0.12)
    ax_a.legend(loc="upper right", ncol=2, frameon=False, fontsize=8.0, columnspacing=1.0)
    tag(ax_a, 0.04, 1.04, "(a)", fontweight="bold")
    tag(ax_a, 0.03, 0.09, rf"$L={d.L},\ U/\Gamma=5$", 8.0, color=NOTE)

    low, high = min(energies[near].min(), line[0]), max(energies[near].max(), line[1])
    margin = max(0.16 * (high - low), 1e-5)
    ax_b.set(xlabel=r"$\delta_H^2$", ylabel=r"$E_0$", xlim=window, ylim=(low - margin, high + margin))
    ax_b.set_xticks(np.linspace(*window, 6))
    ax_b.xaxis.set_major_formatter(multiples(-5))
    ax_b.yaxis.set_major_formatter(multiples(-4))
    ax_b.legend(loc="lower right", frameon=False, fontsize=7.6)
    tag(ax_b, 0.0, 1.04, rf"${offset:+.3f}$", 8.8, color="#222222")
    tag(ax_b, 0.04, 0.84, "(b)", fontweight="bold")
    fig.subplots_adjust(left=0.20, right=0.96, top=0.93, bottom=0.11)
    names = ("L", "E_star", "sigma_E_star", "E_dmrg_ref", "E_rhf", "var_rhf", "E_uhf", "var_uhf")
    return fig, {"min_var": d.var_grid.min()} | {name: getattr(d, name) for name in names}


def fig2(d):
    """Energies of matrix-product states and of sums of Slater determinants relative to the extrapolated energy.

    The logarithmic axes only show those above it. The summary counts the others.
    """
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(5.8, 3.6), sharey=True, gridspec_kw={"wspace": 0.14})
    dmrg, sums = d.dmrg_E - d.E_star, d.E_grid - d.E_star
    ax_a.semilogy(d.dmrg_bonds[dmrg > 0], dmrg[dmrg > 0], "o", color=COLORS[0], ms=5.5)
    lowest = dmrg[dmrg > 0].min()
    for color, n, energy in zip(COLORS, d.n_list, sums):
        above = energy > 0
        ax_b.semilogy(d.R_vals[above], energy[above], "o", color=color, ms=3.8, label=rf"$n={n}$")
    ax_b.axhline(lowest, color="k", ls="--", lw=1.1)
    ax_a.set(xlabel="$m$", ylabel=r"$E_0 - E^*$")
    ax_a.set_ylim(max(0.4 * min(sums[sums > 0].min(), lowest), 5e-7), 0.12)
    ax_b.set(xlabel="$R$", xticks=[4, 8, 12, 16])
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.80), frameon=False, fontsize=7.0, handletextpad=0.3)
    tag(ax_a, 0.28, 0.85, "(a) DMRG")
    tag(ax_a, 0.06, 0.06, rf"$L={d.L},\ U/\Gamma=5$", 7.8, color=NOTE)
    tag(ax_b, 0.45, 0.85, "(b) SGS")
    return fig, {
        "best_dmrg_bond": d.dmrg_bonds[-1],
        "best_dmrg_dE": dmrg[-1],
        "best_sgs_dE": sums.min(),
        "n_sgs_at_or_below_E_star": (sums <= 0).sum(),
        "n_dmrg_at_or_below_E_star": (dmrg <= 0).sum(),
    }


def fig3(d):
    """Correlations of the impurity spin at odd and even distances, and the screening cloud."""
    fig, axes = plt.subplots(3, 1, figsize=(5.0, 7.1), layout="none", sharex=True, gridspec_kw={"hspace": 0.14})
    ax_a, ax_b, ax_c = axes
    r = np.arange(1, d.L)
    odd, even = r[::2], r[1::2]
    curves = {rf"$R={R}$": getattr(d, f"C_sgs_R{R}") for R in d.sgs_plot_ranks}
    states = {rf"$m={m}$": getattr(d, f"C_dmrg_m{m}") for m in d.dmrg_plot_bonds}
    handles = [[], []]
    for group, line, width, colors in ((curves, "-", 1.7, COLORS), (states, "--", 1.6, COLORS[4:])):
        for color, (label, C) in zip(colors, group.items()):
            style = {"ls": line, "color": color, "lw": width}
            handles[group is states] += ax_a.loglog(odd, np.abs(C[odd]), label=label, **style)
            if label != "$R=1$":  # zero at even distances
                ax_b.loglog(even, np.abs(C[even]), **style)
            ax_c.semilogx(r, screening_cloud(C)[1:], **style)
    ax_a.set(ylabel=r"$|C^o(r)|$", ylim=(1e-4, 4e-1))
    ax_b.set(ylabel=r"$|C^e(r)|$", ylim=(1e-7, 4e-2))
    ax_c.set(ylabel=r"$\Sigma(j)$", xlabel=r"Distance from impurity ($j$)", ylim=(0.0, 0.80), xlim=(0.8, 1.15 * d.L))
    ax_c.axhline(0.25, color="k", ls=":", lw=1.0)
    for ax, letter in zip(axes, "abc"):
        tag(ax, 0.88, 0.82, f"({letter})")
    tag(ax_a, 0.04, 0.10, rf"$L={d.L},\ U/\Gamma=5$", 8.0, color=NOTE)
    titles = [Line2D([], [], color="none", label=text) for text in ("SGS Ansatz", "DMRG")]
    fig.legend(
        handles=[titles[0], *handles[0], titles[1], *handles[1]], loc="upper center", bbox_to_anchor=(0.53, 0.995),
        ncol=4, fontsize=7.8, frameon=True, columnspacing=0.9, handlelength=1.8,
    )
    fig.subplots_adjust(top=0.86, left=0.16, right=0.97, bottom=0.08)
    return fig, {
        "max_Ce_R1": np.abs(d.C_sgs_R1[even]).max(),
        "Sigma_end_Rmax": screening_cloud(getattr(d, f"C_sgs_R{d.sgs_plot_ranks[-1]}"))[-1],
        "dmrg_Ce_mins": {int(m): getattr(d, f"C_dmrg_m{m}")[even].min() for m in d.dmrg_plot_bonds},
    }


def fig4(d, entropy):
    r"""Correlations at odd distances, their scaling collapse, and the screening lengths for several $\Gamma$.

    The third length comes from the collapse of the impurity `entropy` in Fig. 5.
    """
    fig, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, figsize=(5.0, 7.3), layout="none", gridspec_kw={"hspace": 0.40})
    couplings, middle = d.ug_list, list(d.ug_list).index(5.0)
    odd = np.arange(1, d.L_uni, 2)
    for color, coupling in zip(COLORS, (1.0, 5.0, 10.0)):
        C = d.C_all[list(couplings).index(coupling), odd]
        ax_a.loglog(odd, -C, "o-", color=color, lw=1.6, ms=3.0, label=rf"$1/\Gamma={coupling:g}$")
    ax_a.set(xlabel=r"Distance from impurity ($r$)", ylabel=r"$-C^o(r)$")
    ax_a.legend(loc="lower left", frameon=False, fontsize=8.5)
    tag(ax_a, 0.88, 0.82, "(a)")
    tag(ax_a, 0.52, 0.08, rf"$L={d.L_uni}+L_W={d.L_wilson},\ R={d.R}$", 7.6, color=NOTE)

    # The crossover between both power laws is near r = xi_K in the paper. Here it is where the slope of a cubic fit to
    # the logarithms is -1.35.
    lengths = d.xi_K[:, None]
    x, y = d.r_odd / lengths, -d.C_all[:, d.r_odd] * lengths
    slope = np.polyder(np.polyfit(np.log(x).ravel(), np.log(y).ravel(), 3))
    positions = np.linspace(np.log(x.min()), np.log(x.max()), 400)
    crossover = math.exp(positions[np.argmin(np.abs(np.polyval(slope, positions) + 1.35))])
    x, y = x / crossover, y * crossover
    for color, coupling, x_k, y_k in zip(COLORS, couplings, x, y):
        ax_b.loglog(x_k, y_k, "o", color=color, ms=3.2, label=rf"${coupling:g}$")
    (nu_short, short), (nu_long, long) = (power_law(x[part], y[part]) for part in (x < 0.5, x > 5.0))
    for ends, nu, amplitude, line in (
        (np.array([x.min(), min(3.0, x.max())]), nu_short, short, "k:"),
        (np.array([max(0.5, x.min()), x.max()]), nu_long, long, "k--"),
    ):
        ax_b.loglog(ends, amplitude * ends**-nu, line, lw=1.4)
    ax_b.set(xlabel=r"$r/\xi_K(\Gamma)$", ylabel=r"$-C^o(r)\,\xi_K(\Gamma)$")
    ax_b.legend(
        title=r"$1/\Gamma=$", title_fontsize=7.5, loc="lower left", ncol=4, frameon=False, fontsize=7.2,
        columnspacing=0.6, handletextpad=0.2,
    )
    exponents = rf"$\nu_{{\mathrm{{short}}}}={nu_short:.2f},\ \nu_{{\mathrm{{long}}}}={nu_long:.2f}$"
    tag(ax_b, 0.88, 0.82, "(b)")
    tag(ax_b, 0.46, 0.84, exponents, 7.6, color="#222222")

    # U = 1. All three lengths are equal at U / Gamma = 5.
    scaled = d.xi_K / np.sqrt(couplings)
    ax_c.semilogy(couplings, scaled, "o", color=COLORS[0], ms=5.0, label=r"$\xi_K(\Gamma)$")
    ax_c.semilogy(
        couplings, d.xi_01 / np.sqrt(couplings), "x", color=COLORS[1], ms=5.5, mew=1.5, label=r"$\xi_{0.1}(\Gamma)$"
    )
    entropic = entropy.xi_KS_unit * d.xi_01[middle] / np.sqrt(entropy.ug_list)
    ax_c.semilogy(entropy.ug_list, entropic, "s", color=COLORS[2], ms=4.6, label=r"$\xi_{K,S}(\Gamma)$")
    fitted = (couplings >= 2.0) & (couplings <= 8.0)
    amplitude = math.exp(np.mean(np.log(scaled[fitted]) - math.pi * couplings[fitted] / 8.0))
    ends = couplings[[0, -1]]
    ax_c.semilogy(ends, amplitude * np.exp(math.pi * ends / 8.0), "k--", lw=1.4)
    ax_c.set(xlabel=r"$U/\Gamma$", ylabel=r"$\sqrt{U\Gamma}\,\xi_K(\Gamma)$")
    ax_c.legend(loc="lower right", frameon=False, fontsize=8.0)
    tag(ax_c, 0.05, 0.84, "(c)")
    fig.subplots_adjust(left=0.17, right=0.96, top=0.96, bottom=0.07)
    return fig, {
        "L_uni": d.L_uni,
        "L_wilson": d.L_wilson,
        "R": d.R,
        "nu_short": nu_short,
        "nu_long": nu_long,
        "xi_K_norm_at_1_5_10": d.xi_K[[0, middle, -1]],
        "A_exp_fit": amplitude,
        "collapse_mse": d.collapse_mse,
    }


def fig5(d):
    r"""Rényi-2 entropy of the first $l$ sites, the part that the impurity adds, and its scaling collapse."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, figsize=(5.0, 7.6), layout="none", gridspec_kw={"hspace": 0.36})
    couplings, strongest = list(d.ug_list), list(d.ug_list).index(12.0)
    inside = (d.l_all >= 3) & (d.l_all <= d.L - 3)
    l = d.l_all[inside]
    ax_a.plot(d.l_all, d.S2_raw[strongest], "o", color=COLORS[0], ms=3.5, label=r"$S_2(l, \Gamma)$")
    ax_a.plot(d.l_all, d.S2_free, "x", color=COLORS[1], ms=3.8, mew=1.2, label=r"$S_2^0(l)$")
    ax_a.plot(l, d.S2_U[strongest, inside], "-", color=COLORS[2], lw=2.0, label=r"$S_2^U(l, \Gamma)$")
    ax_a.plot(l, d.S2_free_U[inside], "-", color=COLORS[3], lw=2.0, label=r"$S_2^{0,U}(l)$")
    ax_a.set_ylabel(r"Rényi entropy $S_2$")
    ax_a.set_xticklabels([])
    ax_a.legend(loc="lower center", ncol=2, frameon=False, fontsize=8.0, columnspacing=0.9)
    tag(ax_a, 0.99, 1.04, rf"$L={d.L},\ \Gamma=1/12,\ R={d.R}$", 8.0, ha="right", color=NOTE)

    for color, coupling, line in zip(COLORS, (2.0, 4.0, 8.0, 12.0), ("-", "-", "-", "--")):
        S_imp = d.S_imp_over_ln2[couplings.index(coupling), inside]
        ax_b.plot(l, S_imp, ls=line, color=color, lw=2.0, label=rf"$1/\Gamma={coupling:g}$")
    ax_b.set(xlabel=r"Subsystem size ($l$)", ylabel=r"$S_{\mathrm{imp}}(l, L)/\ln(2)$", ylim=(-0.04, 1.02))
    ax_b.legend(loc="upper right", frameon=True, fontsize=8.2)

    # As in the paper, the entropy is ln(2) / 4 at l = xi_K.
    x, y = d.l_col / d.xi_KS_unit[:, None], d.S_imp_over_ln2[:, d.l_col - 1]
    x = x / x.ravel()[np.argmin(np.abs(y - 0.25))]
    for color, coupling, x_k, y_k in zip(COLORS * 2, couplings, x, y):
        marker = "x-" if coupling >= 11.0 else "o-"
        ax_c.semilogx(x_k, y_k, marker, color=color, lw=1.5, ms=3.5, alpha=0.85, label=rf"$1/\Gamma={coupling:g}$")
    ax_c.set(xlabel=r"$l/\xi_K$", ylabel=r"$S_{\mathrm{imp}}(l, L)/\ln(2)$", ylim=(-0.04, 1.02))
    ax_c.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.2, columnspacing=0.8, handlelength=1.4)
    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        tag(ax, 0.02, 1.04, f"({letter})")
    fig.subplots_adjust(left=0.16, right=0.96, top=0.95, bottom=0.07)
    return fig, {
        "L": d.L,
        "R": d.R,
        "S_imp_l3_over_ln2_UG12": d.S_imp_over_ln2[strongest, 2],
        "S_imp_l2_over_ln2_UG12": d.S_imp_over_ln2[strongest, 1],
        "collapse_mse": d.collapse_mse,
    }


def fig6(d):
    r"""Uniform part of the correlations in the two-channel Kondo model, which changes its sign near $g = 0.7$."""
    large = d.L_ch >= 40
    bulk = d.r_vals >= (6 if large else 5)  # closer to the impurity its first bond disturbs the interpolation
    linear = 1e-5 if large else 3e-4  # the vertical axis is linear up to this value
    fig, ax = plt.subplots(figsize=(5.8, 4.8), layout="none")
    r = d.r_vals[bulk]
    for color, g, K_U in zip(plt.get_cmap("viridis")(np.linspace(0.0, 1.0, len(d.g_list))), d.g_list, d.K_U_all):
        ax.plot(r, K_U[bulk], color=color, lw=1.8, label=rf"$g={g:g}$")
    ax.axhline(0.0, color="k", ls="--", lw=0.9)
    ax.axhspan(-linear, linear, color="#e8e8e8", alpha=0.65, zorder=0)
    ax.set(xlabel=r"Distance from impurity ($r$)", ylabel=r"$K_U(r)$", xscale="log", xlim=r[[0, -1]])
    ax.set_yscale("symlog", linthresh=linear)
    if not large:
        ax.set_ylim(-1.6e-2, 5.5e-2)
    ax.set_xticks([6, 10, 20, 50, 100, 200] if large else [5, 6, 8, 10, 12, 15])
    ax.xaxis.set_major_formatter(plt.ScalarFormatter())
    tag(ax, 0.97, 0.04, rf"$2L={2 * d.L_ch},\ t=0.5,\ R={d.R}$", 8.0, ha="right", color=NOTE)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=5, fontsize=7.2, frameon=True, columnspacing=0.8,
        handlelength=1.4,
    )
    fig.subplots_adjust(top=0.80, left=0.16, right=0.97, bottom=0.13)
    K_U = dict(zip(d.g_list.tolist(), d.K_U_all[:, list(d.r_vals).index(6)]))
    return fig, {"2L": 2 * d.L_ch, "R": d.R, "K_U_r6": K_U, "linthresh": linear}


def fig7(d):
    r"""Scaling collapse of the $2k_F$ part of the correlations in the two-channel Kondo model, and its length."""
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(5.4, 5.5), layout="none", gridspec_kw={"hspace": 0.36})
    couplings, lengths = d.g_list[d.weak_idx], d.xi_2ck[:, None]
    x, y = d.r_col / lengths, d.K_2kf_all[np.ix_(d.weak_idx, np.isin(d.r_vals, d.r_col))] * lengths
    curves = []
    for color, g, x_k, y_k in zip(COLORS * 2, couplings, x, y):
        curves += ax_a.loglog(x_k, y_k, "o-", color=color, lw=1.3, ms=3.2, label=rf"$g={g:g}$")
    (nu_short, short), (nu_long, long) = (power_law(x[part], y[part]) for part in (x < 1.0, x > 2.0))
    ends, fits = np.array([x.min(), x.max()]), []
    for nu, amplitude, line, width, where in (
        (nu_short, short, "k:", 1.5, "<"), (nu_long, long, "k--", 1.6, r"\gg"),
    ):
        label = rf"Fit $r {where} \xi_{{2CK}}$ ($\nu={nu:.2f}$)"
        fits += ax_a.loglog(ends, amplitude * ends**-nu, line, lw=width, label=label)
    ax_a.set(xlabel=r"$r/\xi_{2CK}$", ylabel=r"$\xi_{2CK}\,K_{2k_F}(r)$")
    ax_a.add_artist(ax_a.legend(handles=fits, loc="upper right", frameon=False, fontsize=7.8))
    ax_a.legend(
        handles=curves, loc="lower left", ncol=3, frameon=False, fontsize=6.8, columnspacing=0.6, handlelength=1.2
    )
    tag(ax_a, 0.01, 1.03, "(a)", 10.0)

    inverse, lengths = 1.0 / couplings[::-1], d.xi_2ck[::-1]
    ax_b.semilogy(inverse, lengths, "o-", color=COLORS[0], lw=1.7, ms=5.0, label=r"$\xi_{2CK}(g)$")
    exponential = lengths[0] * np.exp(inverse - inverse[0])
    ax_b.semilogy(inverse, exponential, "-", color=COLORS[1], lw=1.7, label=r"$\propto e^{1/g}$")
    ax_b.set(xlabel=r"$1/g$", ylabel=r"$\xi_{2CK}$")
    ax_b.legend(loc="upper left", frameon=False, fontsize=8.5)
    tag(ax_b, 0.01, 1.03, "(b)", 10.0)
    tag(ax_b, 0.97, 0.08, rf"$2L={2 * d.L_ch},\ R={d.R}$", 7.8, ha="right", color=NOTE)
    fig.subplots_adjust(left=0.16, right=0.96, top=0.94, bottom=0.10)
    return fig, {
        "2L": 2 * d.L_ch,
        "R": d.R,
        "nu_short": nu_short,
        "nu_long": nu_long,
        "xi_2ck_min_max": [d.xi_2ck.min(), d.xi_2ck.max()],
        "collapse_mse": d.collapse_mse,
    }


FIGURES = {
    "fig1_2105_convergence": (fig1, "figs123_L500.nc"),
    "fig2_2105_benchmark": (fig2, "figs123_L500.nc"),
    "fig3_2105_spinspin": (fig3, "figs123_L500.nc"),
    "fig4_2105_k1_collapse": (fig4, "fig4_L60_W20_R10.nc", "fig5_L40_R8.nc"),
    "fig5_2105_entropy": (fig5, "fig5_L40_R8.nc"),
    "fig6_2105_2ck_ku": (fig6, "figs67_2L32_R14.nc"),
    "fig7_2105_2ck_xi": (fig7, "figs67_2L32_R14.nc"),
}
