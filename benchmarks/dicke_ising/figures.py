r"""Draw Figs. 2 to 8 of arXiv:2607.17934v1 from the tables in `data/`, which `reproduce_2607_17934.py` writes.

Run from the repository root::

    python benchmarks/dicke_ising/figures.py

Every figure becomes a PDF next to this script and a WebP image for the website. As in the paper, the markers grow with
the number of spins. Circles are the variational method (NGS) and squares the reference, except in Fig. 3.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import jax
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from reproduce_2607_17934 import DATA, FIG5_G, SIZES, product_state

from gaussianx import plotting
from gaussianx.experiment import read_arrays
from gaussianx.models import dicke_ising as di

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/mendonca_2026_dicke_ising"

MARKER_SIZES = np.linspace(3.0, 8.2, len(SIZES))
GRAYS = [str(x) for x in np.linspace(0.72, 0.08, len(SIZES))]
BLUES, REDS = (colors(np.linspace(0.35, 0.88, len(SIZES))) for colors in (plt.cm.Blues, plt.cm.Reds))
BLUE, ORANGE, GREEN = "#2980b9", "#e67e22", "#27ae60"
ERROR = r"$|E_0 - E_0^{\mathrm{ref}}| / N$"
ALL_SIZES = r"($N = 10\text{–}100$)"
BOX = dict(frameon=True, framealpha=0.92)
Tables = dict[str, np.ndarray]


def compare(
    ax: Axes, x: np.ndarray, reference: np.ndarray, ngs: np.ndarray, colors: Any, *, scale=1.0, alpha=0.85, mew=1.1
):
    """Both methods against `x`, one row of the arrays for each size."""
    for k, (color, size) in enumerate(zip(colors, scale * MARKER_SIZES, strict=True)):
        style = dict(linestyle="none", ms=size)
        ax.plot(x, reference[k], marker="s", color=color, alpha=alpha, zorder=2 + k, **style)
        ax.plot(x, ngs[k], marker="o", mfc="white", mec=color, mew=mew, zorder=3 + k, **style)


def key(circle: str, square: str, names: tuple[str, str], ms: float = 6) -> list[Line2D]:
    """Legend entries for the markers of `compare`."""
    style = dict(linestyle="none", ms=ms)
    return [
        Line2D([0], [0], marker="o", mfc="white", mec=circle, label=names[0], **style),
        Line2D([0], [0], marker="s", color=square, label=names[1], **style),
    ]


def energy_difference(d: Tables, regime: str) -> np.ndarray:
    """Distance of the energies of the two methods, for every size and coupling. The floor is for logarithmic axes."""
    return np.maximum(np.abs(d[f"{regime}_e_ngs"] - d[f"{regime}_e_ref"]), 1e-12)


def errors(ax: Axes, d: Tables, regime: str, ends: tuple[str, str], *, ms: float, lw: float):
    """Largest energy difference of the two methods in a scan over g, and those at both ends, against N."""
    error = energy_difference(d, regime)
    style = dict(mec="black", lw=lw)
    ax.loglog(SIZES, error.max(axis=1), "--o", color=ORANGE, ms=ms, label="max", **style)
    ax.loglog(SIZES, error[:, 0], "--^", color=BLUE, ms=ms, label=ends[0], **style)
    ax.loglog(SIZES, error[:, -1], "--s", color=GREEN, ms=ms - 0.4, label=ends[1], **style)
    ax.set_xlim(10, 100)
    ax.grid(True, which="major", alpha=0.3)


def letter(ax: Axes, text: str, x: float = -0.17, y: float = 1.02, size: float = 11, **options: Any):
    ax.text(x, y, text, transform=ax.transAxes, fontweight="bold", fontsize=size, **options)


def fig2(d: Tables) -> plt.Figure:
    fig, (top, left) = plt.subplots(2, 1, figsize=(5.8, 5.8), sharex=True)
    g = d["g_grid"]
    top.plot(g, d["e_gs"], color="black", lw=2.0, marker=".", ms=4.5, zorder=10)
    compare(top, g, d["e_ref"], d["e_ngs"], GRAYS)
    top.set(ylabel=r"$E_0 / N$", xlim=(0.2, 0.8), ylim=(-0.75, -0.495))
    top.grid(True, alpha=0.3)
    letter(top, "(a)", -0.15)
    limit = Line2D([0], [0], color="black", lw=1.8, marker=".", ms=5, label="GS (MFT)")
    names = f"NGS {ALL_SIZES}", f"Exact / Ref {ALL_SIZES}"
    top.legend(handles=[limit, *key("0.2", "0.3", names)], loc="lower left", fontsize=8.5, **BOX)

    right = left.twinx()
    for ax, name, label, color, shades in (
        (left, "n", r"$\langle n \rangle / N$", "#1f5aa6", BLUES),
        (right, "mz", r"$|\langle m_z \rangle|$", "#c0392b", REDS),
    ):
        ax.plot(g, np.abs(d[f"{name}_gs"]), color=color, lw=1.8, zorder=10)
        compare(ax, g, np.abs(d[f"{name}_ref"]), np.abs(d[f"{name}_ngs"]), shades)
        ax.set_ylabel(label, color=color)
        ax.tick_params(axis="y", colors=color)
    left.set(xlabel=r"$g$", ylim=(-0.02, 0.62))
    right.set_ylim(-0.015, 0.52)
    left.grid(True, alpha=0.3)
    letter(left, "(b)", -0.15)
    return fig


def phase_diagram(ax: Axes, d: Tables):
    normal, coexistence, superradiant = "#f4a4a4", "#f39237", "#a2a8d3"
    J_fm = np.linspace(-0.25, 0.50, 151)
    fm = np.asarray(di.dicke_ising_fm_critical_g(J_fm))
    J, low, high = d["J_inset"], d["inset_g_low"], d["inset_g_high"]
    J_all = np.concatenate([d["J_afm_coarse"], J, J_fm, d["J_fm_fo"]])
    below, above = (np.concatenate([d["gc_afm_coarse"], g, fm, d["gc_fm_fo"]]) for g in (low, high))
    ax.fill_between(J_all, 0.0, below, color=normal, alpha=0.85, zorder=1)
    ax.fill_between(J_all, above, 1.25, color=superradiant, alpha=0.85, zorder=1)
    ax.fill_between(J, low, high, color=coexistence, alpha=0.95, zorder=2)

    # Solid with markers: found numerically. Dashed: closed forms, among them the lower edge of the coexistence region
    # wherever the staggered order survives the onset of photons.
    line = dict(color="black", lw=1.0, marker="o", ms=2.6, mfc="white", mec="black")
    formula = dict(color="black", lw=1.3, ls=(0, (4, 2)))
    spinodal = np.isclose(low, di.dicke_ising_afm_spinodal_g(J), rtol=0.0, atol=1e-12)
    J_afm, afm = np.concatenate([d["J_afm_coarse"], J]), np.concatenate([d["gc_afm_coarse"], high])
    ax.plot(J_afm, afm, mew=0.7, zorder=3, **line)
    ax.plot(d["J_fm_fo"], d["gc_fm_fo"], mew=0.7, zorder=3, **line)
    ax.plot(J_fm, fm, zorder=3, **formula)
    ax.plot(J[spinodal], low[spinodal], zorder=3, **formula)

    J_tri, g_tri = di.dicke_ising_tricritical_point()
    ax.plot([J_tri, J_tri], [0.0, g_tri], "--", color="0.35", lw=0.9, zorder=4)
    ax.plot([-1.0, J_tri], [g_tri, g_tri], "--", color="0.35", lw=0.9, zorder=4)
    star = dict(marker="*", color="#f7df1e", mec="black")
    ax.plot(J_tri, g_tri, ms=12, mew=0.8, zorder=10, **star)
    for J_cut in (-0.8, -0.3, 0.4, 0.8):
        ax.plot(J_cut, 0.015, marker="^", ms=6.5, color="black", zorder=11, clip_on=False)
    ax.set(xlabel=r"spin-spin interaction $J$", ylabel=r"spin-photon coupling $g$", xlim=(-1.0, 1.0), ylim=(0.0, 1.2))
    letter(ax, "(a)", -0.10)
    handles = [
        Patch(facecolor=normal, label="Normal Phase (AFM/FM-NP)"),
        Patch(facecolor=coexistence, label="Coexistence Phase (AFM-SP)"),
        Patch(facecolor=superradiant, label="Superradiant Phase (PM-SP)"),
        Line2D([0], [0], linestyle="none", ms=10, label="Tricritical point (analytic)", **star),
        Line2D([0], [0], label="Boundary located numerically", **line),
        Line2D([0], [0], label=r"Analytic: $g_c=\sqrt{1/4+J}$, AFM spinodal", **formula),
    ]
    ax.legend(handles=handles, loc="upper center", ncol=2, fontsize=7.4, columnspacing=1.0, **BOX)

    inset = ax.inset_axes([0.62, 0.17, 0.34, 0.37], zorder=15)
    inset.set_facecolor("white")
    inset.fill_between(J, 0.20, low, color=normal, alpha=0.88)
    inset.fill_between(J, high, 0.50, color=superradiant, alpha=0.88)
    inset.fill_between(J, low, high, color=coexistence, alpha=0.95)
    inset.plot(J[spinodal], low[spinodal], zorder=3, **formula)
    inset.plot(J, high, **line | dict(ms=3.0))
    inset.set(xlim=(-0.38, -0.28), ylim=(0.24, 0.465), xticks=[-0.38, -0.33, -0.28], yticks=[0.26, 0.36, 0.46])
    inset.set_xlabel(r"$J$", fontsize=8, labelpad=1)
    inset.set_ylabel(r"$g$", fontsize=8, labelpad=1)
    inset.tick_params(labelsize=7.5)
    plotting.box_spines(inset, color="black", linewidth=0.8)


def fig3(phases: Tables, scans: Tables) -> plt.Figure:
    fig = plt.figure(figsize=(7.2, 6.9), layout="none")
    margins = dict(left=0.10, right=0.90, top=0.96, bottom=0.07, hspace=0.40, wspace=0.42)
    cells = fig.add_gridspec(3, 2, height_ratios=[1.55, 1.0, 1.0], **margins)
    phase_diagram(fig.add_subplot(cells[0, :]), phases)
    axes = [fig.add_subplot(cells[k]) for k in ((1, 0), (1, 1), (2, 0), (2, 1))]
    fm, afm = phases["gc_fm_fo"][6], phases["gc_afm_coarse"][2]
    low, high = phases["inset_g_low"][6], phases["inset_g_high"][6]
    panels = (
        ("(b)", "J0p4", "cut_Jp0d4", "mz", (0.4, 1.2), 1.5, [math.sqrt(0.65)]),
        ("(c)", "J0p8", "cut_Jp0d8", "mz", (0.8, 1.2), 1.3, [fm]),
        ("(d)", "Jm0p8", "cut_Jm0d8", "ms2", (0.7, 0.9), 0.8, [afm]),
        ("(e)", "Jm0p3", "cut_Jm0d3", "ms2", (0.25, 0.40), 0.105, [low, high]),
    )
    labels = {"n": r"$\langle n \rangle / N$", "mz": r"$|\langle m_z \rangle|$", "ms2": r"$\langle m_s^2 \rangle$"}
    for ax, (text, regime, cut, order, limits, top, transitions) in zip(axes, panels, strict=True):
        right = ax.twinx()
        g = np.linspace(*limits, 401)
        curves = product_state(*(phases[f"{cut}_{name}"] for name in ("hx", "e", order)), g)
        colors = (BLUE, "#5dade2", "#1b4f72"), ("#c0392b", "#ec7063", "#922b21")
        for side, name, curve, (light, middle, dark) in zip((ax, right), ("n", order), curves, colors, strict=True):
            ngs, reference = (np.abs(scans[f"{regime}_{name}_{method}"][-1]) for method in ("ngs", "ref"))
            points = dict(linestyle="none", ms=5.2)
            square = dict(marker="s", color=middle, alpha=0.85)
            circle = dict(marker="o", mfc="white", mec=dark, mew=1.1)
            side.plot(g, np.abs(curve), color=light, lw=1.6, zorder=2, label="GS")
            side.plot(scans[f"{regime}_g"], ngs, zorder=3, label="NGS-DMRG", **square, **points)
            side.plot(scans[f"{regime}_g"], reference, zorder=4, label="DMRG", **circle, **points)
            side.set_ylabel(labels[name], color=dark)
            side.tick_params(axis="y", colors=dark)
        for x in transitions:
            ax.axvline(x, ls="--", color="black", lw=0.95, zorder=1)
        ax.set(xlabel=r"$g$", xlim=limits, ylim=(0.0, top))
        right.set_ylim(0.0, 0.52 if order == "mz" else 1.04)
        ax.grid(True, alpha=0.25)
        letter(ax, text, -0.24, 1.06, 10.5)
    axes[1].legend(loc="center left", fontsize=7.8, **BOX)
    return fig


def fig4(d: Tables) -> plt.Figure:
    fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(5.6, 7.5))
    g = d["Jm0p8_g"]
    error = energy_difference(d, "Jm0p8")
    for k, color in enumerate(GRAYS):
        style = dict(marker="o", ms=MARKER_SIZES[k], mfc="white", mec=color, mew=1.0)
        top.semilogy(g, error[k], color=color, lw=1.1, zorder=2 + k, **style)
    top.set(xlabel=r"$g$", ylabel=ERROR, xlim=(0.7, 0.9), ylim=(1e-5, 2e-2))
    top.grid(True, which="major", alpha=0.3)

    errors(middle, d, "Jm0p8", (r"$g = 0.7$", r"$g = 0.9$"), ms=6.2, lw=1.6)
    middle.set(xlabel=r"$N$", ylabel=ERROR, ylim=(1e-5, 2e-2))
    middle.legend(loc="upper right", ncol=3, fontsize=8.2, frameon=True, framealpha=0.9)

    compare(bottom, g, d["Jm0p8_n_ref"], d["Jm0p8_n_ngs"], BLUES, alpha=0.8)
    bottom.set(xlabel=r"$g$", ylabel=r"$\langle n \rangle / N$", xlim=(0.7, 0.9), ylim=(-0.02, 0.80))
    bottom.grid(True, alpha=0.3)
    names = f"NGS-DMRG {ALL_SIZES}", f"DMRG {ALL_SIZES}"
    bottom.legend(handles=key("#1b4f72", BLUE, names), loc="upper left", fontsize=8.2, **BOX)
    for ax, text in ((top, "(a)"), (middle, "(b)"), (bottom, "(c)")):
        letter(ax, text)
    return fig


def fig5(d: Tables, cost: Tables) -> plt.Figure:
    fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(5.6, 7.6))
    compare(top, d["Jm0p8_g"], d["Jm0p8_chi_ref"], d["Jm0p8_chi_ngs"], REDS)
    highest = max(60, int(d["Jm0p8_chi_ref"].max() * 1.15))
    top.set(xlabel=r"$g$", ylabel=r"$\chi$", xlim=(0.7, 0.9), ylim=(0, highest))
    top.grid(True, alpha=0.3)
    names = f"NGS-DMRG {ALL_SIZES}", f"DMRG {ALL_SIZES}"
    top.legend(handles=key("#922b21", "#c0392b", names), loc="upper right", fontsize=8.0, **BOX)

    colors = [BLUE, ORANGE, GREEN]
    for g, color, marker in zip(FIG5_G, colors, "^os", strict=True):
        changes = np.maximum(cost[f"trace_g{g}".replace(".", "p")], 1e-13)
        style = dict(linestyle="--", marker=marker, ms=6.0, mec="black", lw=1.4)
        middle.semilogy(np.arange(1, len(changes) + 1), changes, color=color, label=f"$g = {g}$", **style)
    middle.axhline(1e-8, ls="--", color="0.45", lw=1.1)
    middle.set(xlabel=r"Iteration Step $i$", ylabel=r"$|E_i - E_{i+1}|$", xlim=(0, 20), ylim=(1e-13, 1e2))
    middle.grid(True, alpha=0.3)
    middle.legend(loc="upper right", fontsize=8.2, **BOX)

    # Medians of the run times, with the interquartile range as error bars.
    bars = (
        ("phase_t_ngs", "NGS-DMRG, start window set by the phase", dict(edgecolor="black")),
        ("t_ngs", "NGS-DMRG, one start window", dict(alpha=0.7, edgecolor="black", hatch="xx")),
        ("random_t_ref", "Ref DMRG, random start", dict(alpha=0.45, edgecolor="0.3", hatch="//")),
        ("t_ref", "Ref DMRG, symmetry-broken seed", dict(alpha=0.25, edgecolor="0.3", hatch="..")),
    )
    x, width, highest = np.arange(len(FIG5_G)), 0.2, 0.0
    for k, (name, _, style) in enumerate(bars):
        lower, median, upper = np.percentile(cost[name], [25, 50, 75], axis=1)
        spread = [median - lower, upper - median]
        bottom.bar(x + (k - 1.5) * width, median, width=width, color=colors, lw=1.0, yerr=spread, capsize=3, **style)
        highest = max(highest, upper.max())
    bottom.set_xticks(x, [str(g) for g in FIG5_G])
    bottom.set(xlabel=r"$g$", ylabel="Runtime (s, quimb)", ylim=(0.0, highest * 1.45))
    bottom.grid(True, axis="y", alpha=0.3)
    handles = [Patch(facecolor="0.6", lw=1.0, label=label, **style) for _, label, style in bars]
    bottom.legend(handles=handles, loc="upper left", fontsize=7.0, **BOX)
    for ax, text in ((top, "(a)"), (middle, "(b)"), (bottom, "(c)")):
        letter(ax, text)
    return fig


def fig6(d: Tables) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    n_max, energies = d["nmax_list"], d["energies"]
    for k, color in enumerate(("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")):
        change = np.maximum(np.abs(energies[k] - energies[k + 1]), 1e-12)
        label = f"$|E_{{{n_max[k]}}} - E_{{{n_max[k + 1]}}}|$"
        ax.semilogy(d["g_grid"], change, linestyle=":", marker="o", ms=4.8, color=color, lw=1.3, label=label)
    ax.set(xlabel=r"$g$", ylabel=r"$|\Delta E|$", xlim=(0.8, 1.2), ylim=(1e-12, 1e2))
    ax.grid(True, which="major", alpha=0.35, ls="--")
    ax.legend(loc="upper left", fontsize=8.5, **BOX)
    return fig


def fig7(d: Tables) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.6))
    panels = (("(a)", "J0p4", 0.4), ("(b)", "J0p8", 0.8), ("(c)", "Jm0p3", -0.3), ("(d)", "Jm0p8", -0.8))
    for ax, (text, regime, J) in zip(axes.flat, panels, strict=True):
        g, reference = d[f"{regime}_g"], d[f"{regime}_chi_ref"]
        compare(ax, g, reference, d[f"{regime}_chi_ngs"], REDS, scale=0.9, mew=1.0)
        ax.set(xlim=(g[0], g[-1]), ylim=(0, max(25, int(reference.max() * 1.15))))
        ax.grid(True, alpha=0.3)
        letter(ax, f"{text} $J = {J}$", 0.93, 0.92, 9.2, ha="right", va="top")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\chi$")
    for ax in axes[1]:
        ax.set_xlabel(r"$g$")
    handles = key("#922b21", "#c0392b", ("NGS-DMRG", "DMRG"), ms=5.5)
    axes[0, 0].legend(handles=handles, loc="upper left", fontsize=7.8, **BOX)
    return fig


def fig8(d: Tables) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.6))
    panels = (
        ("(a)", "J0p4", ("$g = 0.4$", "$g = 1.2$"), 1e-8),
        ("(b)", "J0p8", ("$g = 0.8$", "$g = 1.2$"), 1e-7),
        ("(c)", "Jm0p3", ("$g = 0.25$", "$g = 0.4$"), 1e-5),
        ("(d)", "Jm0p8", ("$g = 0.7$", "$g = 0.9$"), 1e-5),
    )
    for ax, (text, regime, ends, lowest) in zip(axes.flat, panels, strict=True):
        errors(ax, d, regime, ends, ms=5.8, lw=1.5)
        ax.set_ylim(lowest, 1e-2)
        ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.9)
        letter(ax, text, 0.93, 0.93, 10.5, ha="right", va="top")
    for ax in axes[:, 0]:
        ax.set_ylabel(ERROR)
    for ax in axes[1]:
        ax.set_xlabel(r"$N$")
    return fig


@plotting.style()
def main():
    names = ("fig2_dicke", "fig3a_phase_diagram", "cuts_multi_N", "fig5_conv_runtime", "fig6_truncation")
    dicke, phases, scans, cost, truncation = (read_arrays(DATA / f"{name}.nc", as_dict=True) for name in names)
    with jax.enable_x64():
        figures = {
            2: fig2(dicke),
            3: fig3(phases, scans),
            4: fig4(scans),
            5: fig5(scans, cost),
            6: fig6(truncation),
            7: fig7(scans),
            8: fig8(scans),
        }
    for number, fig in figures.items():
        name = f"repro_2607_fig{number}"
        plotting.savefig(fig, HERE / f"{name}.pdf", webp=ASSETS / f"{name}.webp", close=True)


if __name__ == "__main__":
    main()
