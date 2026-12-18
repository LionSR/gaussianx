"""Fig. 4 of arXiv:2004.01015, its diagnostics, and the partially Kähler and dimer results."""

import json
import sys

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from gaussianx import plotting

ORANGE, BLUE, INK, GRAY = plotting.RUST, plotting.BLUE, plotting.INK, plotting.GRAY
TEAL = "#1F7A6E"
DASHED, DOTTED, SHORT = (0, (4.2, 2.2)), (0, (1.6, 1.4)), (0, (1.8, 1.3))
TITLES = {
    "a": "Non-Kähler, coupled",
    "b": "Non-Kähler, uncoupled",
    "c": "Kähler, coupled",
    "d": "Kähler, uncoupled",
}
ARROW_TIMES = (1.5, 3.0, 4.5)


def arrows(ax, t, q, p, color, zorder):
    """Arrowheads along the velocity, with the tips at ARROW_TIMES."""
    for mark in ARROW_TIMES:
        i = int(np.argmin(np.abs(t - mark)))
        before, after = max(i - 1, 0), min(i + 1, len(t) - 1)
        step = np.array([q[after] - q[before], p[after] - p[before]])
        tip = np.array([q[i], p[i]])
        tail = tip - 0.045 * step / np.hypot(*step)
        style = dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.26",
            lw=0.0,
            facecolor=color,
            edgecolor=color,
            shrinkA=0,
            shrinkB=0,
        )
        ax.annotate("", xy=tuple(tip), xytext=tuple(tail), arrowprops=style, zorder=zorder)


def cross(ax):
    ax.axhline(0.0, color=GRAY, lw=0.45, alpha=0.5, zorder=0)
    ax.axvline(0.0, color=GRAY, lw=0.45, alpha=0.5, zorder=0)


@plotting.style()
def plot_principles(table, path):
    """Phase-space trajectories from (1, 0), with the labels of the published figure corrected."""
    fig = Figure(figsize=(10.2, 3.05))
    axes = fig.subplots(1, 4, sharex=True, sharey=True)
    curves = (
        ("exact", "Exact", INK, "-"),
        ("lagrangian", "Lagrangian (conserves $E$)", ORANGE, "-"),
        ("mclachlan", r"McLachlan (conserves $\langle\hat{N}\rangle$)", BLUE, DASHED),
    )
    for ax, (name, rows) in zip(axes, table.groupby("panel")):
        cross(ax)
        rows = rows.reset_index()
        for k, (key, label, color, ls) in enumerate(curves):
            # All three curves coincide in (d).
            lw = 2.2 if (name, key) == ("d", "exact") else 1.35
            q, p = rows[f"q_{key}"], rows[f"p_{key}"]
            ax.plot(q, p, color=color, lw=lw, ls=ls, label=label, zorder=2 + k)
        for k, (key, _, color, _) in enumerate(curves):
            arrows(ax, rows.t, rows[f"q_{key}"], rows[f"p_{key}"], color, 5 + k)
        ax.set_title(f"({name}) {TITLES[name]}", loc="left", fontsize=9.2, pad=5)
        values = rf"$r={rows.r[0]:g},\ \phi={rows.phi[0]:g}$"
        corner = dict(transform=ax.transAxes, ha="right", va="top")
        ax.text(0.96, 0.95, values, fontsize=7.8, color=GRAY, **corner)
        ticks = [-1.0, -0.5, 0.0, 0.5, 1.0]
        ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), xticks=ticks, yticks=ticks)
        ax.set_xlabel(r"$\tilde{q}$")
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["top", "right"]].set_visible(True)
    axes[0].set_ylabel(r"$\tilde{p}$")
    top = dict(loc="outside upper center", frameon=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, fontsize=8.5, columnspacing=1.8, handlelength=2.2, **top)
    plotting.savepdf(fig, path)


@plotting.style()
def plot_diagnostics(table, path):
    """Energy, particle number, local error and phase in panel (a) of Fig. 4."""
    rows = table[table.panel == "a"]
    t, t_end = rows.t, rows.t.max()
    fig = Figure(figsize=(10.2, 3.35))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.08], height_ratios=[1.0, 1.0])
    energy, number = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[:, 1])
    error = fig.add_subplot(grid[0, 2])
    phase = fig.add_subplot(grid[1, 2], sharex=error)
    small = dict(fontsize=7.6)

    energy.plot(t, rows.E_exact, color=INK, lw=2.2, label="Exact", zorder=2)
    energy.plot(t, rows.E_lagrangian, color=ORANGE, lw=1.35, label="Lagrangian", zorder=3)
    style = dict(color=TEAL, lw=1.35, ls=DOTTED)
    energy.plot(t, rows.E_mcl_conserve_E, label="McLachlan (conserve $E$)", zorder=4, **style)
    energy.plot(t, rows.E_mclachlan, color=BLUE, lw=1.35, ls=DASHED, label="McLachlan", zorder=5)
    energy.set_title("(a) Energy $E(t)$", loc="left", fontsize=9.2)
    energy.set(xlabel="$t$", ylabel=r"$E(t)$", xlim=(0.0, t_end), ylim=(0.56, 0.80))
    bottom = dict(xy=(2.2, 0.5929), xytext=(2.2, 0.568), ha="center", color=ORANGE)
    energy.annotate(r"$E_0 = 0.5929$", **bottom, **small)
    peak = dict(xy=(1.84, 0.7726), xytext=(2.75, 0.778), ha="left", color=BLUE)
    energy.annotate(r"$E_{\max} = 0.7726$", **peak, **small)

    number.plot(t, rows.N_exact, color=INK, lw=2.2, zorder=2)
    number.plot(t, rows.N_mclachlan, color=BLUE, lw=1.35, ls=DASHED, zorder=4)
    number.plot(t, rows.N_lagrangian, color=ORANGE, lw=1.35, zorder=3)
    number.plot(t, rows.N_mcl_conserve_E, zorder=5, **style)
    label = r"$\langle\hat{N}(t)\rangle$"
    number.set_title(f"(b) Particle number {label}", loc="left", fontsize=9.2)
    number.set(xlabel="$t$", ylabel=label, xlim=(0.0, t_end), ylim=(0.43, 0.625))
    top = dict(xy=(2.25, 0.5927), xytext=(2.25, 0.604), ha="center", color=BLUE)
    number.annotate(r"$N_0 = \frac{1}{2}\cosh 2r = 0.5927$", **top, **small)

    error.plot(t, rows.err_lagrangian, color=ORANGE, lw=1.35)
    error.plot(t, rows.err_at_lag_mcl_conserve_E, **style)
    error.plot(t, rows.err_at_lag_mclachlan, color=BLUE, lw=1.35, ls=DASHED)
    title = r"(c) Local error at $\tilde{z}_{\mathrm{Lag}}(t)$ & phase"
    error.set_title(title, loc="left", fontsize=9.2)
    error.set(ylabel=r"$\|(\partial_t+i\hat{H})|\psi\rangle\|$", xlim=(0.0, t_end), ylim=(0.34, 0.94))
    error.set_yticks([0.4, 0.6, 0.8])
    error.tick_params(labelbottom=False)

    phase.axhline(0.0, color=GRAY, lw=0.45, alpha=0.5, zorder=0)
    phase.plot(t, rows.phi_geom_lagrangian, color=ORANGE, lw=1.25)
    phase.plot(t, rows.phi_geom_mclachlan, color=BLUE, lw=1.25, ls=DASHED)
    phase.plot(t, rows.phi_total_lagrangian, color=ORANGE, lw=1.0, alpha=0.75, ls=":")
    phase.plot(t, rows.phi_total_mclachlan, color=BLUE, lw=1.15, alpha=0.9, ls="-.")
    for x, y, text, size, color in (
        (2.55, 2.15, r"$\varphi_{\mathrm{geom}}$ (Lag)", 7.2, ORANGE),
        (3.75, 1.05, r"$\varphi_{\mathrm{geom}}$ (McL)", 7.2, BLUE),
        (3.65, 0.16, r"$\varphi_{\mathrm{tot}}=0$ (Lag)", 7.1, ORANGE),
        (3.25, -1.48, r"$\varphi_{\mathrm{tot}}$ (McL)", 7.2, BLUE),
    ):
        phase.text(x, y, text, fontsize=size, color=color, ha="center")
    phase.set(xlabel="$t$", ylabel="Phase (rad)", xlim=(0.0, t_end), ylim=(-1.75, 3.1))
    phase.set_yticks([-1.0, 0.0, 1.0, 2.0, 3.0])

    above = dict(loc="outside upper center", frameon=False)
    handles, labels = energy.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, fontsize=8.3, columnspacing=1.5, handlelength=2.1, **above)
    plotting.savepdf(fig, path)


def plot_planes(fig, cell, table):
    """(a, b) Motion in and out of the Kähler plane, and the energy."""
    plane = fig.add_subplot(cell[0])
    cross(plane)
    styles = {
        "exact": ("Exact (3-mode)", dict(color=INK, lw=1.25, alpha=0.85)),
        "lagrangian": ("Lagrangian", dict(color=ORANGE, lw=1.35)),
        "mclachlan": ("McLachlan", dict(color=BLUE, lw=1.35, ls=DASHED)),
        "kahlerized": (r"Kählerized ($c=1$)", dict(color=TEAL, lw=1.55, ls=SHORT)),
    }
    for key, (label, style) in styles.items():
        plane.plot(table[f"q_K_{key}"], table[f"p_K_{key}"], label=label, **style)
    handles, labels = plane.get_legend_handles_labels()
    plane.plot(table.q_K_exact[0], table.p_K_exact[0], "o", color=INK, ms=3.5, zorder=6)
    title = dict(loc="left", fontsize=9.3, pad=6)
    plane.set_title(r"(a) 4D partially Kähler manifold: $c=1$ plane", **title)
    plane.set(xlabel=r"$\tilde{q}_K$", ylabel=r"$\tilde{p}_K$", xlim=(-1.95, 1.35), ylim=(-1.55, 1.55))
    plane.set_aspect("equal", adjustable="box")
    above = dict(loc="outside upper center", ncol=4, frameon=False)
    fig.legend(handles, labels, fontsize=8.3, columnspacing=1.6, handlelength=2.1, **above)

    stack = cell[1].subgridspec(2, 1, hspace=0.14)
    outside = fig.add_subplot(stack[0])
    energy = fig.add_subplot(stack[1], sharex=outside)
    times = (0.0, table.t.max())
    for key, (_, style) in styles.items():
        outside.plot(table.t, table[f"q_NK_{key}"], **style | ({"lw": 1.2} if key == "exact" else {}))
    outside.text(3.85, 1.08, r"Kählerized freezes $c<1$", fontsize=7.5, color=TEAL, ha="center")
    heading = r"(b) Non-Kähler sector ($c=\mathrm{sech}\,2r=0.698$) & energy"
    outside.set_title(heading, **title)
    outside.set(ylabel=r"$\tilde{q}_{NK}(t)$", xlim=times, ylim=(-1.28, 1.42))
    outside.set_yticks([-1.0, 0.0, 1.0])
    outside.tick_params(labelbottom=False)
    energy.plot(table.t, table.E_exact, color=INK, lw=2.1, alpha=0.8)
    energy.plot(table.t, table.E_lagrangian, color=ORANGE, lw=1.35)
    energy.plot(table.t, table.E_kahlerized, color=TEAL, lw=1.45, ls=SHORT)
    energy.plot(table.t, table.E_mclachlan, color=BLUE, lw=1.35, ls=DASHED)
    value = rf"$E_{{\mathrm{{Lag}}}}=E_{{\mathrm{{Kah}}}}=E_0={table.E_exact[0]:.3f}$"
    energy.text(4.35, 1.535, value, ha="center", fontsize=7.4, color=ORANGE)
    energy.set(xlabel="$t$", ylabel=r"$E(t)$", xlim=times, ylim=(1.18, 1.63))
    energy.set_yticks([1.2, 1.35, 1.5])


BOX = dict(frameon=True, facecolor="white", edgecolor="none", handlelength=1.8)


def plot_spectrum(ax, modes, dimer):
    """(c) Excitation energies across the mean-field transition."""
    critical = np.sqrt(dimer["omega"] * dimer["hop"] / 2)
    ax.axvline(critical, color=GRAY, lw=0.75, ls=":", zorder=0)
    ax.text(critical + 0.025, 2.74, r"$g_c=\sqrt{\omega t/2}$", fontsize=7.6, color=GRAY)
    for zorder, (key, label, style) in enumerate(
        (
            ("exact", "Exact Fock gaps", dict(color=GRAY, lw=0.85, alpha=0.75)),
            ("qp", "Frozen quasiparticles", dict(color=TEAL, lw=1.1, ls=":")),
            ("proj", "Projected Ritz", dict(color=ORANGE, lw=1.3, ls="--")),
            ("tdvp", "Linearized TDVP", dict(color=BLUE, lw=1.45)),
        ),
        1,
    ):
        for k in (1, 2, 3):
            name = label if k == 1 else None
            ax.plot(modes.g, modes[f"{key}_{k}"], label=name, zorder=zorder, **style)
    title = r"(c) Holstein dimer spectra: TDVP vs Ritz vs quasiparticles"
    ax.set_title(title, loc="left", fontsize=9.3, pad=6)
    ax.set(xlabel=r"Coupling $g/\omega_b$", ylabel=r"Excitation energy $/\,\omega_b$")
    ax.set(xlim=(0.0, 1.3), ylim=(0.0, 3.0))
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.9, **BOX)


def plot_response(ax, response, modes, dimer):
    """(d) The absorption spectrum below the transition and the poles of each approximation."""
    g, eta = dimer["response"]["g"], dimer["response"]["eta"]
    poles = modes[np.isclose(modes.g, g)].iloc[0]
    tangent = r"Tangent resolvent $\chi_{xx}(\omega+i\eta)$"
    ax.plot(response.w, response.A_tangent, color=BLUE, lw=1.55, label=tangent, zorder=3)
    some = response[::9]
    marks = dict(color=INK, mfc="none", ms=3.5, mew=0.85, zorder=4)
    ax.plot(some.w, some.A_kick, "o", label=r"Real-time weak kick ($\epsilon=10^{-6}$)", **marks)
    for key, label, style in (
        ("tdvp", None, dict(color=BLUE, lw=0.7, ls="-", alpha=0.45)),
        ("proj", "Projected Ritz poles", dict(color=ORANGE, lw=0.85, ls="--", alpha=0.75)),
        ("qp", "Frozen QP energies", dict(color=TEAL, lw=0.85, ls=":", alpha=0.85)),
    ):
        for k in (1, 2):
            ax.axvline(poles[f"{key}_{k}"], label=label if k == 1 else None, zorder=1, **style)
    arrow = dict(arrowstyle="-|>", lw=0.65, color=BLUE)
    for k, height, place in ((1, 5.25, (0.73, 4.75)), (2, 1.07, (1.63, 1.95))):
        w = poles[f"tdvp_{k}"]
        text = rf"$\omega_{k}^{{\mathrm{{TDVP}}}}={w:.3f}$"
        ax.annotate(text, xy=(w, height), xytext=place, fontsize=7.5, color=BLUE, arrowprops=arrow)
    title = rf"(d) Linear response at $g={g:g}$ ($\eta={eta:g}$)"
    ax.set_title(title, loc="left", fontsize=9.3, pad=6)
    ax.set(xlabel=r"Frequency $\omega/\omega_b$")
    ax.set_ylabel(r"$-\frac{1}{\pi}\mathrm{Im}\,\chi_{xx}(\omega+i\eta)$")
    ax.set(xlim=(0.0, 2.2), ylim=(0.0, 6.0))
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.92, **BOX)


@plotting.style()
def plot_kahlerized_and_modes(planes, modes, response, dimer, path):
    fig = Figure(figsize=(9.8, 6.7))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.05], hspace=0.22, wspace=0.14)
    plot_planes(fig, (grid[0, 0], grid[0, 1]), planes)
    plot_spectrum(fig.add_subplot(grid[1, 0]), modes, dimer)
    plot_response(fig.add_subplot(grid[1, 1]), response, modes, dimer)
    plotting.savepdf(fig, path)


if __name__ == "__main__":
    dimer, *paths = sys.argv[1:]
    fig4, planes, modes, response = (pd.read_csv(path) for path in paths[:4])
    principles_pdf, diagnostics_pdf, modes_pdf = paths[4:]
    plot_principles(fig4, principles_pdf)
    plot_diagnostics(fig4, diagnostics_pdf)
    plot_kahlerized_and_modes(planes, modes, response, json.loads(dimer), modes_pdf)
