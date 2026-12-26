r"""Figures of `arXiv:1802.03861` with the panels of the paper.

`FIGURES` names the function that draws a figure and the files of `data_1802/` that this function takes.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from gaussianx import plotting
from gaussianx.models import kondo_parity as kp
from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST, TEAL

GUIDE = {"color": GRAY, "lw": 0.6, "ls": "--"}
NGS = {"color": PLUM, "marker": "o", "mfc": "white", "ms": 3.0, "lw": 0.9, "label": "NGS"}
YOSIDA = {"color": TEAL, "ls": ":", "lw": 1.2, "label": "Yosida"}

TIME = r"Time $t$ [$1 / t_{\mathrm{h}}$]"
MAGNETIZATION = r"Magnetization $\langle \hat\sigma^z_{\mathrm{imp}} \rangle$"
CURRENT = r"Current $I$ [$e t_{\mathrm{h}} / h$]"
CONDUCTANCE = "Conductance $G$ [$e^2 / h$]"
FIELD = r"$h_z = {:g}$"


# --- Chains ---


def phase_diagram(ax: Axes, bounds: tuple[float, float, float, float]) -> Axes:
    r"""Sketch of the phases, and lines of constant $j_\parallel^2 - j_\perp^2$, on which the couplings flow."""
    small = ax.inset_axes(bounds, facecolor="#FDE4E4", xlim=(-1, 1), ylim=(0, 1), xticks=(), yticks=())
    small.fill((-1, 0, -1), (0, 0, 1), color="#DCE9FA")
    x = np.linspace(-1.0, 1.0, 401)
    for constant, color in ((-0.2, RUST), (0.0, INK), (0.09, BLUE)):
        shown = (x**2 >= constant) & ((x < 0) | (constant <= 0))
        small.plot(x[shown], np.sqrt(x[shown] ** 2 - constant), color=color, lw=0.8)
    small.axvline(0.0, color=INK, lw=0.6)
    small.text(-0.05, 0.8, "AFM", ha="right", fontsize=7)
    small.text(-0.95, 0.3, "FM", fontsize=7)
    small.set_xlabel(r"$j_\parallel$", fontsize=7.5, labelpad=1)
    small.set_ylabel(r"$j_\perp$", fontsize=7.5, labelpad=1)
    return small


def correlations(data: xr.Dataset) -> Figure:
    """Fig. 2. The panels (e) and (f) compare the states of (c) and (d) with those of Yosida."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.4))
    limits = {"a": (-0.082, 0.032), "b": (-0.152, 0.055), "c": (-0.042, 0.092), "d": (-0.102, 0.042)}
    points = {"color": INK, "ls": ":", "marker": "^", "ms": 1.8, "mfc": "white", "lw": 0.6}
    for letter, case, ax in zip("abcdef", "abcdcd", axes.flat):
        state = data.sel(case=case)
        site, chi, yosida = state["site"], state["chi_z"], state["chi_z_yosida"]
        phase, bottom = ("FM", 0.47) if case == "c" else ("AFM", 0.13)
        logarithmic = plotting.inset(ax, (0.44, bottom, 0.53, 0.44), xlim=(0, site[-1]), yscale="log")
        if letter in "ef":
            ax.plot(site, yosida, marker="v", ms=3.0, **YOSIDA)
            logarithmic.plot(site, abs(chi - yosida), **points)
            logarithmic.set(ylim=(1e-6 if case == "c" else 1e-10, 1), ylabel="Difference")
        else:
            logarithmic.plot(site, abs(chi), **points)
            logarithmic.set(ylim=(1e-7, 0.2), ylabel=r"$|\chi^z_l|$")
        ax.plot(site, chi, **NGS)
        ax.axhline(0.0, **GUIDE)
        title = rf"({letter}) $({state['j_par']:g}, {state['j_perp']:g})$, {phase}"
        ax.set(xlim=(-1, site[-1] + 1), ylim=limits[case], title=title)
        ax.legend(loc="lower right" if case == "c" else "upper right", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Correlation $\chi^z_l$")
    for ax in axes[1]:
        ax.set_xlabel("Site $l$")
    phase_diagram(axes[0, 0], (0.07, 0.14, 0.2, 0.35))
    return fig


def phase_transition(table: pd.DataFrame) -> Figure:
    """Fig. 3."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(5.5, 7.4))
    curves = (
        (top, "E_rel", "E_yosida", (-4.0, 0.15), r"Energy $E - E_{\mathrm{F}}$ [$t_{\mathrm{h}}$]"),
        (bottom, "m", "m_yosida", (-0.01, 0.51), r"Magnetization $m = \langle \hat s^z_{\mathrm{imp}} \rangle$"),
    )
    for ax, ngs, yosida, limits, label in curves:
        ax.plot(table["j_par"], table[yosida], **YOSIDA)
        ax.plot(table["j_par"], table[ngs], **NGS)
        ax.set(xlim=(-1, 1), ylim=limits, xlabel=r"$j_\parallel$", ylabel=label)
    top.set_title(r"(a) $j_\perp = 0.5$")
    bottom.set_title("(b)")
    top.legend(loc="center left", bbox_to_anchor=(0.02, 0.68))
    bottom.legend()
    for left, xlim, ylim in ((0.1, (-1.0, -0.7), (-0.6, -0.3)), (0.57, (-0.56, 0.15), (-0.7, -0.2))):
        small = plotting.inset(top, (left, 0.1, 0.39, 0.39), xlim=xlim, ylim=ylim)
        small.plot(table["j_par"], table["E_rel"], **NGS)
    diagram = phase_diagram(bottom, (0.5, 0.25, 0.46, 0.48))
    diagram.annotate("", (0.98, 0.5), (-0.98, 0.5), arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.4})
    return fig


def relaxation(data: xr.Dataset) -> Figure:
    """Fig. 4."""
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.85))
    panels = (("(a) Isotropic couplings", (0, 1), -0.2), ("(b) Anisotropic couplings", (2, 3), 0.0))
    for ax, (title, cases, bottom) in zip(axes, panels):
        for case, phase, color in zip(cases, ("FM", "AFM"), (BLUE, RUST)):
            quench = data.isel(case=case)
            label = rf"{phase} $({quench['j_par']:g}, {quench['j_perp']:g})$"
            ax.plot(quench["t"], quench["mz"], color=color, lw=1.4, label=label)
        ax.axhline(0.0, **GUIDE)
        ax.set(xlim=(0, 20), ylim=(bottom, 1.02), xlabel=TIME, ylabel=MAGNETIZATION, title=title)
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.47))
    small = plotting.inset(axes[1], (0.4, 0.52, 0.56, 0.28), xlim=(0, 20), ylim=(0.96, 1.0))
    small.plot(data["t"], data["mz"].isel(case=2), color=BLUE, lw=1.1)
    return fig


def bethe_ansatz(table: pd.DataFrame) -> Figure:
    """Fig. 5."""
    fig, ax = plt.subplots(figsize=(5.6, 4.35))
    x = np.linspace(0.0, 3.0, 241)
    ax.plot(x, kp.bethe_ansatz_magnetization(x), "--", color=INK, lw=1.4, label="Bethe ansatz")
    for (j, scan), color, marker in zip(table.groupby("j"), (BLUE, PLUM, TEAL, RUST), "*ov^"):
        label = rf"$j = {j:g}$ ($L = {scan['L'].iloc[0]}$, $T_{{\mathrm{{K}}}} = {scan['T_K'].iloc[0]:.2f}$)"
        ax.plot(scan["h_over_tk"], scan["m"], color=color, marker=marker, mfc="white", ms=4.8, label=label)
    ylabel = r"Magnetization $m = \langle \hat s^z_{\mathrm{imp}} \rangle$"
    ax.set(xlim=(0, 3), ylim=(0, 0.5), xlabel=r"$h_z / T_{\mathrm{K}}$", ylabel=ylabel)
    ax.legend(loc="upper left")
    return fig


# --- Junctions ---


def profiles(data: xr.Dataset) -> Figure:
    """Fig. 7."""
    fig = plt.figure(figsize=(11.2, 3.7))
    axes = fig.subplot_mosaic("abcd", width_ratios=(1.35, 0.95, 0.7, 0.8))
    L, t = data.attrs["L"], data["t"]
    ax = axes["a"]
    ax.axhline(0.0, **GUIDE)
    ax.plot(t, data["current"], color=INK, lw=1.25, label=CURRENT)
    ax.plot(t, data["mz"], "-.", color=BLUE, label=MAGNETIZATION)
    ax.set(xlim=(0, t[-1]), ylim=(-1.2, 1.2), xlabel=TIME, title=f"(a) $L = {L}$")
    ax.legend(loc="lower left")

    left, right = slice(L - 1, None, -1), slice(L, None)  # sites of a lead in the order of their distance
    maps = (
        ("b", "chi_z", right, 0.005, r"(b) $\chi^z_l$, right lead"),
        ("c", "density", left, 0.2, r"(c) $\Delta n_l$, left lead"),
        ("d", "density", right, 0.2, "right lead"),
    )
    for letter, name, lead, limit, title in maps:
        ax, options = axes[letter], {"cmap": plotting.signed_colors()["cmap"], "vmin": -limit, "vmax": limit}
        extent = (-0.5, L - 0.5, 0, t[-1])
        image = ax.imshow(data[name][:, lead], origin="lower", aspect="auto", extent=extent, **options)
        ax.set(xlabel="Site $l$", title=title)
        if letter == "d":
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(TIME)
        if letter != "c":
            fig.colorbar(image, ax=ax, ticks=(-limit, 0, limit)).ax.tick_params(labelsize=7)
    return fig


def plateaus(data: xr.Dataset) -> Figure:
    """Fig. 8."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    x = data["t"] * data.attrs["T_K"]
    for current, plateau, color in zip(data["current"], data["plateau"], 2 * (BLUE, RUST, TEAL, GOLD, PLUM, GRAY)):
        ax.plot(x, current, color=color)
        ax.axhline(plateau, color=INK, ls="--", lw=0.8)
    V = data["V"]
    title = f"$j = 0.4$, $L = {data.attrs['L']}$, bias $V = {V[0]:g}$ to ${V[-1]:g}$"
    ax.set(xlim=(0, x[-1]), ylim=(0, 2.15), xlabel=r"$t T_{\mathrm{K}}$", ylabel=CURRENT, title=title)
    return fig


def split_peak(table: pd.DataFrame, data: xr.Dataset) -> Figure:
    """Fig. 9."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 4.05))
    for (name, V), color, marker in zip({"G_V0": 0, "G_V06": 0.6, "G_V08": 0.8}.items(), (INK, RUST, BLUE), "os^"):
        left.plot(table["hz"], table[name], color=color, marker=marker, mfc="white", ms=4.5, label=f"$V = {V}$")
    title = f"(a) $j = 0.35$, $L = {data.attrs['L']}$"
    left.set(xlim=(0, 2.02), ylim=(0, 2.12), xlabel=r"Field $h_z$ [$t_{\mathrm{h}}$]", ylabel=CONDUCTANCE, title=title)
    left.legend(loc="lower left")
    for hz, color, style in zip(data["hz"][::-1], (INK, RUST, BLUE, TEAL), ("-", "--", "-.", ":")):
        mz = data["mz"].sel(hz=hz)
        right.plot(data["t"] * data.attrs["T_K"], mz, color=color, ls=style, lw=1.35, label=FIELD.format(hz))
    right.set(xlim=(0, 9), ylim=(-0.03, 1.12), xlabel=r"$t T_{\mathrm{K}}$", ylabel=MAGNETIZATION)
    right.set_title("(b) $V = 0.8$")
    right.legend(loc="upper right")
    return fig


def current_voltage(table: pd.DataFrame) -> Figure:
    """Fig. 10."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(5.5, 6.5), sharex=True)
    top.plot((0, 0.9), (0, 1.8), "--", color=INK, lw=1.1, label="$I = 2 e^2 V / h$")
    for (hz, scan), color, marker in zip(table.groupby("hz"), (INK, RUST, BLUE, TEAL, PLUM), "osD^v"):
        style = {"color": color, "marker": marker, "mfc": "white", "ms": 4.5}
        top.plot(scan["V"], scan["I"], label=FIELD.format(hz), **style)
        bottom.errorbar(scan["V"], scan["G"], yerr=scan["G_err"], capsize=2.2, elinewidth=0.9, **style)
    top.set(ylim=(0, 1.8), ylabel=CURRENT, title=f"$j = 0.35$, $L = {table['L_lead'].iloc[0]}$")
    top.legend(loc="upper left")
    bottom.set(xlim=(0, 0.91), ylim=(0.25, 2.15), xlabel=r"Bias $V$ [$t_{\mathrm{h}} / e$]", ylabel=CONDUCTANCE)
    return fig


FIGURES = {
    "2_corr": (correlations, "fig2_corr.nc"),
    "3_qpt": (phase_transition, "fig3_qpt.csv"),
    "4_quench": (relaxation, "fig4_quench.nc"),
    "5_bethe": (bethe_ansatz, "fig5_bethe.csv"),
    "7_trans1": (profiles, "fig7_trans1.nc"),
    "8_current_plateau": (plateaus, "fig8_plateaus.nc"),
    "9_conductance_hz": (split_peak, "fig9_G_hz.csv", "fig9_mz_traces.nc"),
    "10_iv_gv": (current_voltage, "fig10_iv_gv.csv"),
}
