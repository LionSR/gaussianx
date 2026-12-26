r"""Figures 1–14 of `arXiv:2611.19313` in the layout of the paper, drawn from the files in `data_2611/`.

The functions take the arrays of these files as dictionaries: `exact` from `ed_4x4_V1.nc`, `minvar` from
`minvar_figs1_2.nc`, `krylov` from `krylov_figs3_4_8_9_10.nc`, `thermal` from `canonical_figs5_6_7_11_12_13_14.nc`,
`crossings` from `crossings.json`, and `published` with the rows of `published_tc.csv`. They return the figure.
`FIGURES` holds the function and the files for each of them.
"""

from functools import partial
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np

BLUE, GREEN = "#1f77b4", "#1b9e77"
SIDES = {4: "#f4a582", 6: "#e66101", 8: "#ca0020", 10: "#5e175b"}
THERMAL_SIDES = {L: plt.get_cmap("magma_r")(0.15 + 0.78 * i / 7) for i, L in enumerate(range(4, 20, 2))}
TIMES = ["#f69c25", "#c93b52", "#6d1b9c", "#110a7a"]
STARTS = [("-o", "#f69c25"), ("-s", "#b63679"), ("-^", "#110a7a")]


def tag(ax, letter, x=-0.14, y=1.03):
    """Name of a panel."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=11, fontweight="bold")


def eigenstates(ax, exact, name, gridsize, alpha, highest=np.inf):
    """Density of the exact eigenstates with energies up to `highest`."""
    shown = exact["evals"] <= highest
    ax.hexbin(exact["evals"][shown], exact[name][shown], gridsize=gridsize, cmap="Greys", mincnt=1, alpha=alpha)


def fig1(minvar, exact):
    """Energy variance before and after the minimization, and per site for several lattice sizes."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="tight")
    ax_a.axvspan(*exact["evals"][:2], color="0.90", zorder=0)
    ax_a.scatter(minvar["E4_init"], minvar["V4_init"], s=10, color=BLUE, label="Initial Gaussian states", alpha=0.85)
    label = "Min. variance Gaussian states"
    ax_a.scatter(minvar["E4_opt"], minvar["V4_opt"], s=10, color=GREEN, label=label, alpha=0.9)
    ax_a.annotate("", xy=(-7.0, 1.5), xytext=(-7.0, 11.5), arrowprops={"arrowstyle": "->", "color": "k", "lw": 1.2})
    ax_a.set(xlabel=r"$E$", ylabel=r"$\mathrm{Var}(H)$", xlim=(-15.8, 1.5), ylim=(-0.5, 24.0))
    ax_a.legend(loc="upper left", frameon=False, fontsize=8.5)
    tag(ax_a, "a", y=0.96)

    bins = np.linspace(0.0, 0.95, 22)
    for L, color in SIDES.items():
        energy = (minvar[f"E{L}_opt"] - minvar[f"EG0_{L}"]) / L**2
        variance = minvar[f"V{L}_opt"] / L**2
        ax_b.scatter(energy, variance, s=6, color=color, alpha=0.22)
        groups = [((low + high) / 2, variance[(low <= energy) & (energy < high)]) for low, high in pairwise(bins)]
        lowest = np.array([(center, group.min()) for center, group in groups if group.size])
        ax_b.plot(*lowest.T, lw=1.5, color=color, label=rf"$L={L}$")
    ax_b.set(xlabel=r"$(E - E_{\mathrm{G0}})/N$", ylabel=r"$\mathrm{Var}(H)/N$")
    ax_b.set(xlim=(-0.03, 1.05), ylim=(0.015, 0.135))
    ax_b.legend(loc="upper right", frameon=False, fontsize=8.5)
    tag(ax_b, "b", -0.16, 0.96)
    return fig


def fig2(minvar, exact):
    r"""$M_2$ and entropy of $2 \times 2$ sites for the states of small variance and for the exact eigenstates."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="tight")
    rings = {"s": 14, "facecolors": "none", "edgecolors": GREEN, "lw": 1.0}
    eigenstates(ax_a, exact, "m2", 55, 0.85, highest=0.2)
    ax_a.scatter(minvar["E4_opt"], minvar["M2_4"], **rings, label="Min. variance Gaussian")
    ax_a.scatter([], [], s=14, color="0.4", label="Eigenstates (ED)")
    ax_a.set(xlabel=r"$E$", ylabel=r"$M_2$", xlim=(-15.5, 0.2), ylim=(0.0, 0.15))
    ax_a.legend(loc="upper right", frameon=False, fontsize=8.5)
    tag(ax_a, "a", -0.15, 0.96)

    eigenstates(ax_b, exact, "sub_entropy", 60, 0.85)
    ax_b.scatter(minvar["E4_opt"], minvar["SA_4"], **rings)
    ax_b.set(xlabel=r"$E$", ylabel=r"$S_A$", xlim=(-16.5, 13.0), ylim=(0.3, 2.95))
    tag(ax_b, "b", y=0.96)
    for name, bottom, color in (("ed", 0.48, "0.15"), ("g", 0.12, GREEN)):
        inset = ax_b.inset_axes([0.66, bottom, 0.31, 0.22])
        inset.plot(minvar[f"{name}_fock_probs"][::4], lw=0.4, color=color)
        inset.text(0.04, 0.78, f"IPR={minvar[f'{name}_ipr']:.1e}", transform=inset.transAxes, fontsize=6.5)
        inset.set_xticks([])
        inset.tick_params(labelsize=6)
        inset.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        inset.yaxis.get_offset_text().set_fontsize(5.5)
    return fig


def fig3(krylov, exact):
    r"""Local density of states of $|\mu_\Psi\rangle$ for four initial states."""
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.0), sharey=True, layout="tight")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.90))
    for ax, curves, variance in zip(axes, krylov["fig3_ldos"], krylov["fig3_var_in"]):
        ax.axvline(exact["evals"][0], ls=":", color="0.3", lw=1.0, label="Ground state")
        for color, t, curve in zip(TIMES, krylov["t_max_ldos"], curves):
            ax.plot(krylov["e_grid"], curve, color=color, lw=1.2, label=rf"$Jt_{{\max}}={t:g}$")
        ax.set(xlabel=r"$E$", xlim=(-17.0, 11.0), ylim=(-0.04, 1.05))
        inset = ax.inset_axes([0.52, 0.50, 0.44, 0.44])
        inset.plot(krylov["t_max_inset"], variance, "-o", ms=2.2, lw=1.0, color="k")
        inset.set_xlabel(r"$Jt_{\max}$", fontsize=6.5, labelpad=1)
        inset.set_ylabel(r"$\mathrm{Var}(H)$", fontsize=6.5, labelpad=1)
        inset.tick_params(labelsize=6)
    axes[0].set_ylabel("LDOS")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.03))
    return fig


def fig4(krylov, exact):
    r"""Variance, $M_2$ and entropy of $|\mu_\Psi\rangle$ for many initial states."""
    margins = {"hspace": 0.42, "wspace": 0.36, "left": 0.07, "right": 0.98, "top": 0.91, "bottom": 0.14}
    fig, axes = plt.subplot_mosaic(
        "abd;acd", figsize=(11.4, 4.0), layout="none", width_ratios=[1.15, 0.9, 1.25], gridspec_kw=margins
    )
    energy, variance = (krylov["f4_E"][-1] - krylov["EG0_4"]) / 16, krylov["f4_Var"][-1] / 16
    order = np.argsort(energy)
    curves = {4: (energy[order], variance[order])}
    curves |= {L: (krylov[f"f4_edens_L{L}"], krylov[f"f4_vdens_L{L}"]) for L in (6, 8)}
    for L, curve in curves.items():
        size = {"ms": 3, "lw": 1.2} if L == 4 else {"ms": 3.2, "lw": 1.4}
        axes["a"].plot(*curve, "-o", **size, color=SIDES[L], label=rf"$L={L}$")
    highest = max(curve[1].max() for curve in curves.values())
    axes["a"].set(xlabel=r"$(E - E_{\mathrm{G0}})/N$", ylabel=r"$\mathrm{Var}(H)/N$")
    axes["a"].set(xlim=(-0.03, 1.0), ylim=(0.01, max(0.16, 1.08 * highest)))
    axes["a"].legend(loc="lower right", frameon=False, fontsize=8)

    for name, row, color, x in (("b", 0, TIMES[0], 0.42), ("c", -1, TIMES[-1], 0.45)):
        ax = axes[name]
        eigenstates(ax, exact, "m2", 45, 0.8, highest=0.2)
        ax.scatter(krylov["f4_E"][row], krylov["f4_M2"][row], s=14, marker="+", color=color)
        ax.set(ylabel=r"$M_2$", xlim=(-15.5, 0.2), ylim=(0.0, 0.13))
        ax.text(x, 0.80, rf"$Jt_{{\max}}={krylov['t_f4_list'][row]:g}$", transform=ax.transAxes, fontsize=8)
    axes["c"].set_xlabel(r"$E$")

    eigenstates(axes["d"], exact, "sub_entropy", 55, 0.8)
    colors = [TIMES[0], "#d95f3c", "#982568", "#51127c", TIMES[-1]]
    for color, t, energies, entropies in zip(colors, krylov["t_f4_list"], krylov["f4_E"], krylov["f4_SA"]):
        axes["d"].scatter(energies, entropies, s=12, marker="+", color=color, label=rf"$Jt_{{\max}}={t:g}$")
    axes["d"].set(xlabel=r"$E$", ylabel=r"$S_A$", xlim=(-16.0, 12.0), ylim=(1.1, 2.85))
    axes["d"].legend(loc="lower right", frameon=False, fontsize=7.5)
    for name, x, y in (("a", -0.14, 1.03), ("b", -0.22, 1.05), ("c", -0.22, 1.05), ("d", -0.12, 1.03)):
        tag(axes[name], name, x, y)
    return fig


def mean_field_transition(crossings) -> tuple[float, str]:
    r"""Mean of the temperatures where $L^2 M_2$ and $U_4$ of the two largest lattices cross, as far as they do."""
    found = [crossings["mean_field"][name] for name in ("scaled_M2", "U4")]
    T = np.mean([crossing["Tc"] for crossing in found if crossing])
    return T, rf"mean field ($L=16,18$): $T_c/J={T:.3f}$"


def printed(published, V, method, observable) -> list[float]:
    """Transition temperatures in the paper."""
    rows = published[published.V_over_J == int(V.removeprefix("V"))]
    return rows.Tc_over_J[(rows.method == method) & (rows.observable == observable)].tolist()


def sampled_transition(V, crossings, published) -> tuple[float, str]:
    r"""Our critical temperature if the chains are in equilibrium and both quantities agree, else that of the paper."""
    ours = crossings[V]["sampling"]
    first, second = ours["scaled_M2"], ours["U4"]
    if ours["converged"] and first and second:
        if abs(first["Tc"] - second["Tc"]) < 2 * np.hypot(first["err"], second["err"]):
            T = (first["Tc"] + second["Tc"]) / 2
            return T, rf"ours ($L={ours['L'][0]},{ours['L'][1]}$): $T_c/J={T:.3f}$"
    (T,) = printed(published, V, "sampling", "combined")
    return T, rf"paper: $T_c/J \approx {T:.2f}$"


def order_parameter(V, thermal, crossings, published):
    r"""Figs. 5 (`V` "V1") and 12 ("V2"): $M_2$ against the temperature in mean-field theory and from sampling."""
    xlim, ylim = {"V1": ((0.18, 1.28), (-0.004, 0.128)), "V2": ((0.48, 2.06), (-0.005, 0.20))}[V]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True, layout="tight")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.91))
    for L, color in THERMAL_SIDES.items():
        curve = thermal[f"mf_M2_wide_{V}_L{L}"]
        ax_a.plot(thermal[f"T_mf_wide_{V}"], curve, "-s", ms=3, lw=1.2, color=color, label=rf"$L={L}$")
    for L in thermal["L_mc_list"]:
        curve, error = thermal[f"mc_M2_wide_{V}_L{L}"], thermal[f"mc_M2e_wide_{V}_L{L}"]
        style = {"fmt": "-o", "ms": 3.2, "lw": 1.2, "capsize": 2, "color": THERMAL_SIDES[L]}
        ax_b.errorbar(thermal[f"T_mc_wide_{V}"], curve, yerr=error, **style)
    T_mean_field, _ = mean_field_transition(crossings[V])
    T_sampled, label = sampled_transition(V, crossings, published)
    for ax, T in ((ax_a, T_mean_field), (ax_b, T_sampled)):
        for reference in printed(published, V, "qmc", "reference"):
            ax.axvline(reference, ls="--", color="0.2", lw=1.0)
        ax.axvline(T, ls=":", color="k", lw=1.2)
        ax.set(xlabel=r"$T/J$", xlim=xlim, ylim=ylim)
    ax_a.set_ylabel(r"$M_2$")
    ax_a.text(0.55, 0.84, f"Mean-field:\n$T_c/J = {T_mean_field:.2f}$", transform=ax_a.transAxes, fontsize=8.5)
    ax_b.text(0.45, 0.84, f"iGasampling, line:\n{label}", transform=ax_b.transAxes, fontsize=8.5)
    tag(ax_a, "a")
    tag(ax_b, "b", -0.08)
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=8, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 1.02))
    return fig


def collapse(V, method, thermal, crossings, published):
    r"""Figs. 6 and 14 (`method` "mc") and Figs. 11 and 13 ("mf"): scaled $M_2$ and $U_4$ around the transition.

    The insets use the critical exponents of the Ising model in two dimensions ($\beta = 1/8$, $\nu = 1$) and of
    mean-field theory ($\beta = \nu = 1/2$).
    """
    sampled, T = method == "mc", thermal[f"T_{method}_crit_{V}"]
    T_c, label = sampled_transition(V, crossings, published) if sampled else mean_field_transition(crossings[V])
    sides, power, inverse_nu = (thermal["L_mc_list"], 0.25, 1) if sampled else (range(8, 20, 2), 2.0, 2)
    size = {"ms": 3, "capsize": 2} if sampled else {"ms": 2.5}
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.8, 3.8), layout="tight")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.91))
    insets = [
        ax_a.inset_axes([0.12, 0.14, 0.48, 0.44] if sampled else [0.46, 0.34, 0.50, 0.46]),
        ax_b.inset_axes([0.14, 0.16, 0.48, 0.44]),
    ]
    for ax, inset, name, exponent in zip((ax_a, ax_b), insets, ("M2", "U4"), (power, 0.0)):
        for L in sides:
            scale = float(L) ** exponent
            curve, color = scale * thermal[f"{method}_{name}_crit_{V}_L{L}"], THERMAL_SIDES[L]
            error = scale * thermal[f"{method}_{name}e_crit_{V}_L{L}"] if sampled else None
            ax.errorbar(T, curve, yerr=error, fmt="-o", lw=1.2, color=color, label=rf"$L={L}$", **size)
            inset.plot(float(L) ** inverse_nu * (T - T_c) / T_c, curve, "o", ms=2.2, color=color)
        ax.axvline(T_c, ls=":", color="0.4", lw=1.0)
        ax.set_xlabel(r"$T/J$")
        inset.set_xlabel(r"$L^2(T-T_c)/T_c$" if inverse_nu == 2 else r"$L(T-T_c)/T_c$", fontsize=6.5, labelpad=1)
        inset.tick_params(labelsize=6)
    ax_a.set_ylabel(r"$L^{1/4} M_2$" if sampled else r"$L^2 M_2$")
    ax_b.set_ylabel(r"$U_4$")
    ax_b.text(0.98, 0.97, f"line and insets: {label}", transform=ax_b.transAxes, ha="right", va="top", fontsize=7.5)
    tag(ax_a, "a", -0.15, 0.96)
    tag(ax_b, "b", -0.15, 0.96)
    handles, labels = ax_a.get_legend_handles_labels()
    style = {"loc": "upper center", "ncol": len(sides), "frameon": False, "fontsize": 8}
    fig.legend(handles, labels, bbox_to_anchor=(0.5, 1.02), **style)
    return fig


def fig7(thermal):
    r"""$M_2$ on the $4 \times 4$ lattice from four methods."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="tight")
    T = thermal["T_fig7"]
    ax.plot(T, thermal["fig7_ed"], "k-", lw=1.8, label="ED")
    label = "Imaginary-time TDVP sampling (iGasampling)"
    ax.plot(T, thermal["fig7_iga"], "-.", color="#5c7080", lw=1.4, label=label)
    for color, t in zip([*TIMES[:2], "#8e119b", TIMES[3]], thermal["t_rga_list"]):
        label = rf"TDVP-subspace sampling $Jt_{{\max}}={t:g}$"
        ax.plot(T, thermal[f"fig7_rga_{float(t)}"], color=color, lw=1.4, label=label)
    ax.plot(T, thermal["fig7_mf"], "k--", lw=1.3, label="Mean-field")
    ax.set(xlabel=r"$T/J$", ylabel=r"$M_2$", xlim=(0.20, 1.50), ylim=(0.015, 0.13))
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    return fig


def fig8(krylov):
    r"""Variance per site of $|\mu_\Psi\rangle$ at short times."""
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), layout="tight")
    for row, (ax, letter, q) in enumerate(zip(axes.flat, "abcd", ("0.8", "0.6", "0.2", "0"))):
        for L in (4, 6, 8):
            ax.plot(krylov["t_fig8"], krylov[f"var8_L{L}"][row], "-o", ms=3, lw=1.3, color=SIDES[L], label=rf"$L={L}$")
        ax.set(xlabel=r"$Jt_{\max}$", ylabel=r"$\mathrm{Var}(H)/N$", xlim=(0.0, 5.1))
        ax.text(0.76, 0.86, rf"$q_E = {q}$", transform=ax.transAxes, fontsize=9.5)
        tag(ax, letter, -0.16, 0.96)
    axes[0, 0].legend(loc="upper center", ncol=2, frameon=False, fontsize=8.5)
    return fig


def variance_and_dimension(axes, times, variances, dimensions, energies, fontsize):
    r"""Variance of $|\mu_\Psi\rangle$ and dimension of the span of the trajectory for several initial energies."""
    for ax, curves, name in zip(axes, (variances, dimensions), (r"$\mathrm{Var}(H)$", r"$\dim V_\Psi$")):
        for (style, color), curve, q in zip(STARTS, curves, energies):
            ax.loglog(times, curve, style, ms=3.2, lw=1.3, color=color, label=rf"$q_E = {q}$")
        ax.set(xlabel=r"$Jt_{\max}$", ylabel=name)
    axes[0].legend(loc="upper right", frameon=False, fontsize=fontsize)


def fig9(krylov):
    r"""Long trajectories for $L = 4$."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), layout="tight")
    curves = krylov["t_max_fig9"], krylov["fig9_var"], krylov["fig9_dim"]
    variance_and_dimension(axes, *curves, ("0.8", "0.6", "0.25"), 8.5)
    for ax, letter in zip(axes, "ab"):
        tag(ax, letter)
    return fig


def fig10(krylov):
    r"""Trajectories for $L = 6$ and 8. Their initial states have $q_E = 0.8$, 0.6 and 0.2."""
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), layout="tight")
    for row, L in zip(axes, (6, 8)):
        curves = (krylov[f"{name}10_L{L}"] for name in ("t", "var", "dim"))
        variance_and_dimension(row, *curves, ("0.8", "0.6", "0.2"), 8)
        row[1].text(0.06, 0.88, rf"$L={L}$", transform=row[1].transAxes, fontsize=10)
    for ax, letter in zip(axes.flat, "abcd"):
        tag(ax, letter, -0.15)
    return fig


EXACT, MINVAR, KRYLOV = "ed_4x4_V1.nc", "minvar_figs1_2.nc", "krylov_figs3_4_8_9_10.nc"
THERMAL = "canonical_figs5_6_7_11_12_13_14.nc"
TRANSITIONS = "crossings.json", "published_tc.csv"
FIGURES = {
    "1_minvar": (fig1, MINVAR, EXACT),
    "2_obs_entropy": (fig2, MINVAR, EXACT),
    "3_ldos": (fig3, KRYLOV, EXACT),
    "4_krylov": (fig4, KRYLOV, EXACT),
    "5_igasampling_v1": (partial(order_parameter, "V1"), THERMAL, *TRANSITIONS),
    "6_collapse_v1": (partial(collapse, "V1", "mc"), THERMAL, *TRANSITIONS),
    "7_methods_ed": (fig7, THERMAL),
    "8_shorttime": (fig8, KRYLOV),
    "9_l4_vardim": (fig9, KRYLOV),
    "10_l6l8_vardim": (fig10, KRYLOV),
    "11_mf_collapse_v1": (partial(collapse, "V1", "mf"), THERMAL, *TRANSITIONS),
    "12_igasampling_v2": (partial(order_parameter, "V2"), THERMAL, *TRANSITIONS),
    "13_mf_collapse_v2": (partial(collapse, "V2", "mf"), THERMAL, *TRANSITIONS),
    "14_collapse_v2": (partial(collapse, "V2", "mc"), THERMAL, *TRANSITIONS),
}
