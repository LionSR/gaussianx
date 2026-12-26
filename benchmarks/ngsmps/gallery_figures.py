"""Figures 1–11 of `arXiv:2607.08176` in the layout of the paper, drawn from the arrays in `data_2607/`.

The functions `fig1` to `fig11` take the arrays of one file as attributes of `d` and return the figure.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from gaussianx.plotting import GRAY

PURPLE, INDIGO, LAVENDER, VIOLET = "#6d28d9", "#6366f1", "#818cf8", "#8b5cf6"
BLUE, ORANGE, AMBER, SLATE = "#2563eb", "#ea580c", "#d97706", "#374151"
CASES = (("o", "#4b5563"), ("s", "#60a5fa"), ("^", "#f97316"))  # the three models of Figs. 5 and 7
MODELS = (r"$\lambda=0$", r"$\lambda=1,\ \omega=0.2t$", r"$\lambda=1,\ \omega=t$")


def tag(ax, x, y, text, size=8.0, weight="bold", **style):
    """Write `text` at the position `(x, y)` in units of the axes."""
    ax.text(x, y, text, transform=ax.transAxes, fontsize=size, fontweight=weight, **style)


def scale_on_the_right(ax, label="", *, left=True):
    """Move ticks and label of the y axis to the right side, and keep the line on the `left` side or not."""
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.spines["right"].set_visible(True)
    ax.spines["left"].set_visible(left)
    ax.set_ylabel(label)


def power_law(ax, r, values, marker="o", color=INDIGO, fit=LAVENDER, line="-", **style):
    """Plot `values` and the fitted power law on logarithmic scales, and return its exponent."""
    slope, offset = np.polyfit(np.log(r), np.log(values), 1)
    ax.loglog(r, values, f"{marker}:", color=color, mfc="white", **{"ms": 4.5, "lw": 1.1, **style})
    ends = r[[0, -1]].astype(float)
    ax.loglog(ends, np.exp(offset) * ends**slope, line, color=fit, lw=1.3)
    ax.set_xticks(r)
    ax.xaxis.set_major_formatter(plt.ScalarFormatter())
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    return -slope


def exponential(ax, r, values, marker, color, name, symbol, **style):
    """Plot `values` and the fitted exponential, unless its decay length exceeds 50, and return the label."""
    slope, offset = np.polyfit(r, np.log(values), 1)
    decays = slope < -0.02
    label = rf"{name} (${symbol} {-1.0 / slope:.2f}$)" if decays else name
    ax.semilogy(r, values, f"{marker}:", color=color, mfc="white", label=label, **style)
    if decays:
        ends = r[[0, -1]].astype(float)
        ax.semilogy(ends, np.exp(offset + slope * ends), "-", color=color, lw=1.2)
    return label


def density_map(fig, ax, values, colors, limits, label, ticks=None, form=None):
    """Show `values[x, y]` on the sites of a lattice with a color bar."""
    Lx, Ly = values.shape
    low, high = limits
    image = ax.imshow(
        values.T, origin="lower", aspect="auto", extent=(0.5, Lx + 0.5, 0.5, Ly + 0.5), vmin=low, vmax=high,
        cmap=LinearSegmentedColormap.from_list("density", colors),
    )
    bar = fig.colorbar(image, ax=ax, pad=0.02, ticks=ticks or (low, (low + high) / 2, high), format=form)
    bar.set_label(label)
    ax.set(xticks=range(1, Lx + 1), yticks=range(1, Ly + 1), ylabel=r"$i_y$")


def fig1(d):
    """Attraction between neighbors on rings and open chains for couplings of the range $r_g$."""
    fig, axes = plt.subplots(
        2, 2, figsize=(9.2, 5.2), sharex=True, layout="none", gridspec_kw={"hspace": 0.14, "wspace": 0.14}
    )
    markers = "os^Dv"
    for column, (doping, letters) in enumerate((("12.5%", "ab"), ("25%", "cd"))):
        top, bottom = axes[:, column]
        top.axhspan(0.95, 1.05, color="#cbd5e1", alpha=0.6, lw=0)
        top.text(1.18, 1.09, "Exp.", fontsize=7.5, color="#334155")
        for marker, ring, chain, spread in zip(markers, d.V_pbc[column], d.V_obc[column], d.nstd_obc[column]):
            top.plot(d.lams, ring, f"{marker}-", color=PURPLE, mfc="white", ms=4.5, lw=1.15)
            bottom.plot(d.lams, ring, f"{marker}--", color=PURPLE, mfc="white", ms=4.2, lw=1.0)
            mixed = spread <= 0.15  # the paper leaves out open chains whose electrons gather in one part
            bottom.plot(d.lams[mixed], chain[mixed], f"{marker}-", color=ORANGE, mfc="white", ms=4.2, lw=1.15)
        top.set(xlim=(0.0, 1.42), ylim=(0.0, 1.25))
        bottom.set(ylim=(0.0, 0.38), xlabel=r"$\lambda$")
        tag(top, 0.03, 0.89, rf"({letters[0]}) {doping} doping ($L_{{\mathrm{{PBC}}}}={d.L_pbc}$)")
        tag(bottom, 0.03, 0.86, rf"({letters[1]}) $L_{{\mathrm{{OBC}}}}={d.L_obc}$ (PS omitted)", 7.6)
    for left, right in axes:
        left.set_ylabel(r"$|V_{\mathrm{nn}}/t|$")
        right.tick_params(labelleft=False)
    handles = [
        Line2D([], [], marker=marker, color="black", mfc="white", ls="none", ms=5.0, label=rf"$r_g={r_g}$")
        for r_g, marker in enumerate(markers)
    ]
    handles += [
        Line2D([], [], color=PURPLE, lw=1.4, label=rf"NGSMPS ($L={d.L_pbc}$ PBC)"),
        Line2D([], [], color=PURPLE, ls="--", lw=1.3, label="same PBC data (zoom)"),
        Line2D([], [], color=ORANGE, lw=1.4, label=rf"NGSMPS ($L={d.L_obc}$ OBC)"),
    ]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.81, 0.5), fontsize=7.0, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.79, top=0.95, bottom=0.11)
    return fig


def fig2(d):
    """Density of an open chain with few holes, and power laws of the correlations with more holes."""
    fig = plt.figure(figsize=(9.8, 3.9))
    left, right = fig.add_gridspec(1, 2, width_ratios=[1.0, 2.0], wspace=0.22)
    ax = fig.add_subplot(left)
    ax.plot(np.arange(1, d.L + 1), d.n_prof, "o-", color=SLATE, ms=4.2, lw=1.4)
    ax.axhline(0.85, color=GRAY, ls=":", lw=1.0)
    ax.set(xlim=(0.5, d.L + 0.5), ylim=(min(0.65, d.n_prof.min() - 0.05), 1.04))
    ax.set(xlabel=r"$i$", ylabel=r"$\langle n_i\rangle$")
    tag(ax, 0.05, 0.08, rf"(a) $L={d.L},\ E/N={d.E_ps:.3f}t$", 7.8)

    panels = right.subgridspec(2, 2, hspace=0.14, wspace=0.16)
    names = (("b", "c", d.Fc), ("c", r"\rho", d.Frho), ("d", r"\sigma", d.Fsig), ("e", "s*", d.Fsstar))
    for i, (letter, name, values) in enumerate(names):
        row, column = i % 2, i // 2
        ax = fig.add_subplot(panels[row, column])
        tag(ax, 0.06, 0.10, rf"({letter}) $K_{{{name}}}$ $= {power_law(ax, d.rs, values):.2f}$")
        if column == 1:
            scale_on_the_right(ax, r"$F_\beta(r)$", left=False)
        if row == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(r"$r$")
        if i == 2:
            tag(ax, 0.50, 0.84, r"$F_\beta(r)\sim r^{-K_\beta}$", 7.5, "normal")
    return fig


def fig3(d):
    """Charge order, antiferromagnetism and what lies between them for a half-filled cylinder."""
    fig, ax = plt.subplots(figsize=(5.8, 4.1))
    contrast = (d.N_pi - d.S_pi) / np.maximum(d.N_pi + d.S_pi, 1e-6)
    colors = LinearSegmentedColormap.from_list("phases", ["#fb923c", "#cbd5e1", "#93c5fd"])
    ax.pcolormesh(d.us, d.lams, contrast, shading="auto", cmap=colors, vmin=-0.85, vmax=0.85)

    # Triangles mark the points between the two orders. In every row a circle marks the last point with charge order
    # and a square the first one with antiferromagnetism.
    charge, spin = contrast >= 0.25, contrast <= -0.25
    last, first = np.zeros_like(charge), np.zeros_like(spin)
    last[:, 1:-1] = charge[:, :-2] & charge[:, 1:-1] & ~charge[:, 2:]
    first[:, 1:] = ~spin[:, :-1] & spin[:, 1:]
    u, lam = np.meshgrid(d.us, d.lams)
    ax.plot(u[~charge & ~spin], lam[~charge & ~spin], "^", color="#64748b", mfc="white", ms=4.2, mew=0.9)
    ax.plot(u[last], lam[last], "o", color=BLUE, mfc="white", ms=4.5, mew=1.0)
    ax.plot(u[first], lam[first], "s", color=ORANGE, mfc="white", ms=4.2, mew=1.0)
    ax.plot([0, 8], [0, 4], ":", color="black", lw=1.4)  # u = 2 lambda
    ax.contour(d.us, d.lams, contrast, levels=[-0.25, 0.25], colors="black", linestyles="--", linewidths=1.1)

    ax.text(1.5, 3.2, "CDW", fontsize=11, fontweight="bold", color="#1e3a8a")
    ax.text(6.4, 1.0, "AFM", fontsize=11, fontweight="bold", color="#9a3412")
    ax.text(3.3, 1.55, "LL / crossover", fontsize=8.5, fontweight="bold", color="#1f2937")
    ax.set(xlim=(0.0, 9.0), ylim=(0.0, 4.0), xticks=[0, 3, 6, 9], yticks=[0, 1, 2, 3, 4])
    ax.set(xlabel=r"$u = U / t$", ylabel=r"$\lambda = g^2 / (\omega t)$")
    ax.set_title(rf"Half-filled HH ($\omega=5t$, ${d.Lx}\times{d.Ly}$ cylinder)", fontsize=8.5)
    return fig


def fig4(d):
    r"""Power laws along a half-filled cylinder at $u=0$ and their exponents at $\lambda=1$."""
    fig = plt.figure(figsize=(10.2, 4.0))
    left, right = fig.add_gridspec(1, 2, width_ratios=[1.85, 1.15], wspace=0.22)
    panels = left.subgridspec(2, 2, hspace=0.14, wspace=0.12)

    ax = fig.add_subplot(panels[0, 0])
    tag(ax, 0.05, 0.10, rf"(a) $K_c = {power_law(ax, d.rs, d.Fc):.2f}$")
    ax.set_ylabel(r"$F_\beta(r_x)$")
    ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(panels[1, 0])
    K_rho = power_law(ax, d.rs, d.Frho, "s", fit=INDIGO)
    K_s = power_law(ax, d.rs, d.Fs, "o", VIOLET, VIOLET, "--", ms=4.2, lw=1.0)
    ax.legend(
        ax.lines[::2], [rf"$K_\rho={K_rho:.2f}$", rf"$K_s={K_s:.2f}$"], loc="upper right", fontsize=6.6, frameon=False
    )
    ax.set(xlabel=r"$r_x$", ylabel=r"$F_\beta(r_x)$")
    tag(ax, 0.05, 0.10, r"(b) $K_\rho, K_s$")

    ax = fig.add_subplot(panels[0, 1])
    tag(ax, 0.05, 0.10, rf"(c) $K_\sigma = {power_law(ax, d.rs, d.Fsig):.2f}$")
    tag(ax, 0.45, 0.82, r"$F_\beta(r_x)\sim r_x^{-K_\beta}$", 7.2, "normal")
    scale_on_the_right(ax, left=False)
    ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(panels[1, 1])
    tag(ax, 0.05, 0.10, rf"(d) $K_{{d,\mathrm{{plaq}}}} = {power_law(ax, d.rs, d.Fd_plaq):.2f}$")
    scale_on_the_right(ax, left=False)
    ax.set_xlabel(r"$r_x$")

    ax = fig.add_subplot(right)
    for K, color, name in (
        (d.K_rho_e, "#3b82f6", r"$K_\rho$"),
        (d.K_sig_e, ORANGE, r"$K_\sigma$"),
        (d.K_d_e, "#4b5563", r"$K_{d,\mathrm{plaq}}$"),
    ):
        ax.plot(d.us_e, K, "^-", color=color, mfc="white", ms=5.5, lw=1.4, label=name)
    ax.set_xlabel(r"$u = U/t$")
    scale_on_the_right(ax, r"$K_\beta$")
    tag(ax, 0.05, 0.07, rf"(e) $\lambda=1$ (${d.Lx}\times{d.Ly}$)")
    ax.legend(loc="upper center", ncol=3, fontsize=7.0, frameon=False)
    return fig


def three_models(ax, x, values, ms=4.8, lw=1.25):
    for (marker, color), line in zip(CASES, values):
        ax.plot(x, line, f"{marker}-", color=color, mfc="white", ms=ms, lw=lw)


def legend_of_models(fig, names):
    """Name the three models of `CASES` above the panels."""
    handles = [
        Line2D([], [], marker=marker, color=color, mfc="white", ms=5, lw=1.4, label=name)
        for (marker, color), name in zip(CASES, names)
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.99), fontsize=7.6, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.89, top=0.90, bottom=0.10)


def fig5(d):
    """Density, spin correlations and double occupancy of a doped cylinder without and with phonons."""
    fig, ((a, b), (c, e)) = plt.subplots(
        2, 2, figsize=(9.0, 6.2), layout="none", gridspec_kw={"hspace": 0.28, "wspace": 0.22}
    )
    x = np.arange(1, d.Lx + 1)
    three_models(a, x, d.n_ax)
    a.set(xlabel=r"$i_x$", ylabel=r"$\langle n_{i_x}\rangle$")
    names = [
        exponential(b, d.rs, values, marker, color, name, r"\xi_\sigma\approx", ms=4.8, lw=1.1)
        for (marker, color), values, name in zip(CASES, d.F_sig_r, MODELS)
    ]
    b.set_xlabel(r"$r_x$")
    scale_on_the_right(b, r"$F_\sigma(r_x)\sim\exp(-r_x/\xi_\sigma)$")
    three_models(c, d.kx_grid / np.pi, d.S_kx_pi, ms=3.2, lw=1.15)
    c.axvline(1.0, color=GRAY, ls=":", lw=0.9)
    c.set(xlim=(0.0, 2.0), xlabel=r"$k_x / \pi$", ylabel=r"$S_\sigma(k_x, \pi)$")
    three_models(e, x, d.nd_ax)
    e.set_xlabel(r"$i_x$")
    scale_on_the_right(e, r"$\langle n_{i_x\uparrow} n_{i_x\downarrow}\rangle$")
    for ax, letter in zip((a, b, c, e), "abcd"):
        tag(ax, 0.92, 0.88, f"({letter})", 9)
    legend_of_models(fig, names)
    return fig


def fig6(d):
    """Density of a doped cylinder with charge order and the interaction of the marked site with the others."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(5.8, 5.2), sharex=True, gridspec_kw={"hspace": 0.14})
    colors = ["#0284c7", "#38bdf8", AMBER, "#be185d"]
    density_map(fig, top, d.n_map, colors, (0.0, 2.0), r"$\langle n_{i_x, i_y}\rangle$", (0.1, 0.7, 1.3, 1.9))
    top.set_title(rf"Doped CDW ($\lambda=2, u=2, \omega=t$, ${d.Lx}\times{d.Ly}$ cylinder)", fontsize=8.4)
    top.add_patch(Rectangle((1.5, 0.5), 2, d.Ly, fill=False, edgecolor="black", ls="--", lw=1.4))  # unit cell
    largest = max(0.04, np.abs(d.V_map).max())
    colors = ["#0369a1", "#bae6fd", "#ffffff", "#f9a8d4", "#9d174d"]
    density_map(
        fig, bottom, d.V_map, colors, (-largest, largest), r"$V_{\mathbf{i}_c, \mathbf{i}}$", form="%.2f"
    )
    bottom.plot(d.ic_x + 1, d.ic_y + 1, marker=(6, 1, 0), color="black", ms=11, zorder=5)
    bottom.set_xlabel(r"$i_x$")
    tag(top, -0.14, 0.88, "(a)", 9.5)
    tag(bottom, -0.14, 0.88, "(b)", 9.5)
    return fig


def fig7(d):
    """Double occupancy of the models of Fig. 5 as a virtual process, and the parts of this estimate."""
    fig, ((a, b), (c, e)) = plt.subplots(
        2, 2, figsize=(9.0, 6.0), layout="none", gridspec_kw={"hspace": 0.20, "wspace": 0.22}
    )
    sites = np.arange(1, d.Lx + 1)
    bonds = sites[:-1] + 0.5
    three_models(a, sites, d.nd_est_ax)
    a.set_ylabel(r"$\langle n_{i_x\uparrow}n_{i_x\downarrow}\rangle_{\mathrm{Est.}}$")
    three_models(b, bonds, d.P_sing_ax)
    scale_on_the_right(b, r"$\langle \mathcal{P}^S_{i_x, i_x+1}\rangle$")
    three_models(c, bonds, d.t_over_dE)
    c.set(xlabel=r"$i_x$", ylabel=r"$\tilde{t}_{i_x, i_x+1} / \Delta E_{i_x, i_x+1}$")
    three_models(e, bonds, d.t2_over_dE)
    e.set_xlabel(r"$i_x$")
    scale_on_the_right(e, r"$\tilde{t}^2_{i_x, i_x+1} / \Delta E_{i_x, i_x+1}$")
    for ax in (a, b):
        ax.tick_params(labelbottom=False)
    for ax, letter in zip((a, b, c, e), "abcd"):
        tag(ax, 0.47 if letter == "b" else 0.04, 0.89, f"({letter})", 9)
    legend_of_models(fig, (r"$\lambda=0$ (Hubbard limit)", *MODELS[1:]))
    return fig


def fig8(d):
    """Energy per hole on rings with the coupling of Fig. 2, and in the inset with the coupling to one site."""
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    deltas, energies = d.deltas_ext, d.ehole_ext
    ten = np.isclose(10 * deltas, np.round(10 * deltas))  # rings of ten sites
    ax.plot(deltas[ten], energies[ten], "o-", color=INDIGO, mfc="white", ms=5.8, mew=1.3, lw=1.6,
            label=r"$L=10$ PBC, $g_{lj}=0.3\delta_{lj}+0.15\delta_{l,j\pm 1}$")
    ax.plot(deltas[~ten], energies[~ten], "D", color="#4338ca", mfc="white", ms=5.2, mew=1.2,
            label=r"$L=8, 12$ PBC ($4n$ shell, $\Delta N_e=2$)")
    lowest, delta = min(zip(energies[ten], deltas[ten]))
    ax.axvline(delta, color=INDIGO, ls=":", lw=1.0, alpha=0.7)
    ax.annotate(rf"$\delta^* = {delta:.2f}$", xy=(delta, lowest), xytext=(delta + 0.04, lowest - 0.035),
                arrowprops=dict(arrowstyle="->", color="#4338ca", lw=0.9), fontsize=7.8, color="#4338ca")
    ax.set(xlim=(0.08, 0.43), ylim=(min(energies.min() - 0.03, 1.68), energies.max() + 0.03))
    ax.set(xlabel=r"$\delta$", ylabel=r"$\mathcal{E}(\delta) = [E(\delta) - E(0)] / (N\delta)$")
    ax.set_title(r"1D Maxwell construction ($u=8,\ \omega=0.2t$, PBC)", fontsize=8.4)
    ax.legend(loc="lower left", fontsize=6.5, frameon=True, facecolor="white")

    inset = ax.inset_axes([0.56, 0.11, 0.40, 0.35], facecolor="white")
    inset.spines[:].set(visible=True, linewidth=0.6, color="#475569")
    inset.plot(d.deltas_loc, d.ehole_loc, "s--", color="#dc2626", mfc="white", ms=3.8, lw=1.1)
    inset.set_title(r"Onsite $\lambda=1$ (no PS)", fontsize=6.4, pad=2, color="#b91c1c")
    inset.set_xlabel(r"$\delta$", fontsize=6.2, labelpad=1)
    inset.set_ylabel(r"$\mathcal{E}$", fontsize=6.2, labelpad=1)
    inset.tick_params(labelsize=6.0)
    return fig


def fig9(d):
    """Orders and pairs on a torus with phonon parameters for every site and with translation-invariant ones."""
    fig, axes = plt.subplots(3, 1, figsize=(5.4, 7.8), sharex=True, layout="none", gridspec_kw={"hspace": 0.14})
    for ax, panel in zip(axes, "ab"):
        right = ax.twinx()
        right.spines["top"].set_visible(False)
        right.spines["right"].set(visible=True, color=AMBER)
        right.tick_params(axis="y", colors=AMBER)
        right.set_ylabel(r"$P_0$", color=AMBER)
        ax.set_ylabel(r"$S(\pi,\pi)$")
        for side, quantity, light, color in (
            (ax, "Srho", "#3b82f6", BLUE), (ax, "Ssig", "#f97316", ORANGE), (right, "P0", "#f59e0b", AMBER)
        ):
            u, momentum, real = (getattr(d, name) for name in (
                f"us_{panel}", f"{quantity}_{panel}_ed", f"{quantity}_{panel}_mps"))
            side.plot(u, momentum, "s--", color=light, mfc="white", ms=5.0, lw=1.2)
            side.plot(u, real, "o-", color=color, ms=4.0, lw=1.2)
    tag(axes[0], 0.97, 0.86, r"(a) $\omega=5t,\ \lambda=2$ (half-filled)", ha="right")
    tag(axes[1], 0.04, 0.18, r"(b) $\omega=5t,\ \lambda=4$ (half-filled)")

    ax = axes[2]
    ax.plot(d.us_c, d.mz2_c_ed, "s--", color="black", mfc="white", ms=5.2, lw=1.3)
    ax.plot(d.us_c, d.mz2_c_mps, "o-", color=SLATE, ms=4.0, lw=1.3)
    crystal = ~(d.E_c_mps <= d.E_c_low + 1e-6)  # also where no uniform solution exists
    ax.plot(d.us_c[crystal], d.mz2_c_low[crystal], "^", color="#9333ea", mfc="none", ms=5.0,
            label="NGSMPS crystal (lower energy)")
    ax.legend(loc="center right", fontsize=7.0, frameon=False)
    ax.set(xlim=(1.8, 10.2), xlabel=r"$u$", ylabel=r"$\langle m_z^2\rangle$")
    tag(ax, 0.04, 0.85, rf"(c) $\omega=t,\ \lambda=4$ (doped, $N={d.N}$ torus)")

    methods = [
        Line2D([], [], color="black", ls="--", marker="s", mfc="white", ms=5, label="NGS-ED"),
        Line2D([], [], color="black", ls="-", marker="o", ms=4.5, label="Real-space NGSMPS"),
    ]
    quantities = [
        Line2D([], [], color=color, lw=4, label=label)
        for color, label in (
            (BLUE, r"$S_\rho(\pi,\pi)$"), (ORANGE, r"$S_\sigma(\pi,\pi)$"), (AMBER, r"$P_0$"),
            ("black", r"$\langle m_z^2\rangle$"),
        )
    ]
    style = dict(loc="upper center", frameon=False)
    fig.legend(handles=methods, ncol=2, bbox_to_anchor=(0.5, 0.99), fontsize=7.6, **style)
    fig.legend(handles=quantities, ncol=4, bbox_to_anchor=(0.5, 0.945), fontsize=7.2, handlelength=1.2, **style)
    fig.subplots_adjust(left=0.13, right=0.87, top=0.89, bottom=0.07)
    return fig


def fig10(d):
    """Decay of singlet pairs along a cylinder, and the density of an open ladder with charge order."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(5.6, 5.4), gridspec_kw={"hspace": 0.24})
    exponential(top, d.rs_bond, d.Fxx, "o", INDIGO, "$F_{xx}$", r"\xi_{xx}=", ms=5.5, lw=1.2)
    exponential(top, d.rs_bond, d.Fxy, "s", VIOLET, "$F_{xy}$", r"\xi_{xy}=", ms=5.2, lw=1.2)
    top.set_xticks(d.rs_bond)
    top.set_xlabel(r"$r_x$")
    top.xaxis.set_label_position("top")
    top.xaxis.tick_top()
    top.spines["top"].set_visible(True)
    scale_on_the_right(top, r"$F_\beta(r_x)\sim\exp(-r_x/\xi_\beta)$")
    top.legend(loc="upper right", fontsize=7.6, frameon=False)

    colors = ["#0369a1", "#60a5fa", "#a855f7", "#be185d"]
    largest = max(0.05, np.abs(d.n_lad - 1.0).max())
    limits = (1.0 - largest, 1.0 + largest)
    density_map(fig, bottom, d.n_lad, colors, limits, r"$\langle n_{i_x, i_y}\rangle$", form="%.2f")
    bottom.set_xlabel(r"$i_x$")
    Lx, Ly = d.n_lad.shape
    title = rf"Open ${Lx}\times{Ly}$ ladder ($u=0,\ \lambda=0.4,\ N(\pi,\pi)={d.Npi_lad:.2f}$)"
    bottom.set_title(title, fontsize=8.0, pad=3)
    tag(top, -0.10, 0.90, "(a)", 9.5)
    tag(bottom, -0.10, 0.90, "(b)", 9.5)
    return fig


def between_orders(lams, doublons):
    """First and last coupling where the double occupancy lies between those of antiferromagnetism and charge order.

    The limits 0.10 and 0.35 are our choice. If fewer than two points lie between them, the interval extends by 0.4 to
    both sides of the point closest to 0.25.
    """
    inside = lams[(doublons > 0.10) & (doublons < 0.35)]
    if len(inside) >= 2:
        return inside[0], inside[-1]
    middle = lams[np.argmin(np.abs(doublons - 0.25))]
    return max(1.0, middle - 0.4), min(7.0, middle + 0.4)


def fig11(d):
    """Phases of cylinders of odd and even width, and correlations on a cylinder of width three."""
    fig = plt.figure(figsize=(10.4, 8.0))
    left, right = fig.add_gridspec(1, 2, width_ratios=[1.20, 1.0], wspace=0.34)
    upper, lower = left.subgridspec(2, 1, height_ratios=[0.8, 1.25], hspace=0.20)

    ax = fig.add_subplot(upper)
    for width, doublons, name, color, size in (
        (4, d.nd_4, "LL", "#9ca3af", 8.0), (3, d.nd_3, r"LL$^*$", "#c4b5fd", 8.5)
    ):
        first, last = between_orders(d.lams_scan, doublons)
        for start, end, phase, fill, fontsize in (
            (1.0, first, "AFM", "#fb923c", 8.5), (first, last, name, color, size), (last, 7.0, "CDW", "#93c5fd", 8.5)
        ):
            ax.barh(width, end - start, left=start, height=0.92, color=fill, edgecolor="black", lw=1.0)
            ax.text((start + end) / 2, width, phase, ha="center", va="center", fontsize=fontsize, fontweight="bold")
    ax.set(xlim=(1.0, 7.0), ylim=(2.54, 4.46), xlabel=r"$\lambda$", ylabel="Width")
    ax.set_yticks([3, 4], ["3 (3x3)", "even (4x2)"])
    tag(ax, -0.12, 0.94, "(a)", 9.5)

    ax = fig.add_subplot(lower, projection="3d")
    for Qy, S, line in zip(d.Qy_vals, d.S_3d, (":", "--", "-")):
        ax.plot(d.Qx_vals, np.full_like(d.Qx_vals, Qy), S, "o-", color=ORANGE, mfc="#fed7aa", ms=3.5, lw=1.0)
        for Qx, height in zip(d.Qx_vals[::4], S[::4]):
            ax.plot([Qx, Qx], [Qy, Qy], [0.0, height], line, color="#fb923c", lw=0.8)
    ax.set_xlabel(r"$Q_x$", labelpad=4)
    ax.set_ylabel(r"$Q_y$", labelpad=4)
    ax.set_xticks([np.pi / 2, np.pi, 3 * np.pi / 2], [r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
    ax.set_yticks(d.Qy_vals, [r"$2\pi/3$", r"$4\pi/3$", r"$2\pi$"])
    ax.view_init(elev=24, azim=-50)
    ax.text2D(0.01, 0.78, r"$S_\sigma(Q_x, Q_y)$", transform=ax.transAxes, fontsize=8.0)
    ax.text2D(0.02, 0.94, rf"(b) ${d.Lx3}\times{d.Ly3}$ cylinder ($\lambda=4, u=10$)", transform=ax.transAxes,
              fontsize=8.5, fontweight="bold")

    panels = right.subgridspec(4, 1, hspace=0.12)
    for i, (r, values, symbol) in enumerate(
        ((d.rs_bond, d.Fxy, "xy"), (d.rs_bond, d.Fxx, "xx"), (d.rs, d.Fsig, r"\sigma"), (d.rs, d.Frho, r"\rho"))
    ):
        ax = fig.add_subplot(panels[i])
        K = power_law(ax, r, np.abs(values), ms=5.0, lw=1.15)
        text, label = rf"({'cdef'[i]}) $K_{{{symbol}}}$ $= {K:.2f}$", rf"F_{{{symbol}}}(r_x)"
        if i < 2:  # these two have a sign
            text += " (sgn $<0$)" if values[0] < 0 else " (sgn $>0$)"
            label = f"|{label}|"
        tag(ax, 0.04, 0.12, text)
        scale_on_the_right(ax, f"${label}$")
        if i < 3:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(r"$r_x$")
        if i == 0:
            tag(ax, 0.62, 0.80, r"$F_\beta(r_x)\sim r_x^{-K_\beta}$", 7.5, "normal")
    return fig


# File name of every figure, the function that draws it and the name of its data
FIGURES = {
    "fig1_2607_1d_vnn": (fig1, "fig1"),
    "fig2_2607_1d_ps_corrs": (fig2, "fig2"),
    "fig3_2607_2d_phase_diagram": (fig3, "fig3"),
    "fig4_2607_2d_corrs_ks": (fig4, "fig4_tables"),
    "fig5_2607_doped_afm_stripe": (fig5, "fig5_7"),
    "fig6_2607_bipolaronic_stripe": (fig6, "fig6"),
    "fig7_2607_effective_theory": (fig7, "fig5_7"),
    "fig8_2607_maxwell": (fig8, "fig8"),
    "fig9_2607_torus_benchmark": (fig9, "fig9"),
    "fig10_2607_supplemental_4leg": (fig10, "fig10"),
    "fig11_2607_ny3_frustration": (fig11, "fig11"),
}
