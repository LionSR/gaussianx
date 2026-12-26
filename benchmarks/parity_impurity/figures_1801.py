r"""Figures of `arXiv:1801.05825` with the panels of the paper.

`FIGURES` names the function that draws a figure and the files of `data_1801/` that this function takes.
"""

import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from kondo_chains import log_fit
from matplotlib.figure import Figure

from gaussianx import plotting
from gaussianx.models import kondo_parity as kp
from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST, TEAL

GUIDE = {"color": GRAY, "lw": 0.6, "ls": "--"}
TIME = r"Time $t$ [$1 / t_{\mathrm{h}}$]"
CONDUCTANCE = "Conductance $G$ [$e^2 / h$]"


def anisotropic(data: xr.Dataset) -> Figure:
    """Fig. 1. The panels III and IV show the same correlations with different scales of color."""
    fig = plt.figure(figsize=(8.6, 7.6))
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1.08))
    states, quenches = top.subplots(1, 2)
    styles = {"I": (BLUE, "s", "FM"), "II": (RUST, "v", "AFM"), "III": (GOLD, "o", "AFM")}
    for name, (j_par, j_perp, _) in json.loads(data.attrs["cases"]).items():
        color, marker, phase = styles[name]
        label = rf"{name} $({j_par:g}, {j_perp:g})$, {phase}"
        points = {"ls": ":", "marker": marker, "ms": 4, "mfc": "white", "lw": 0.95}
        states.plot(data["site"], data[f"gs_{name}"], color=color, label=label, **points)
        quenches.plot(data[f"t_{name}"], data[f"mz_{name}"], color=color, label=name)
    correlation = r"Correlation $\chi^z_l$"
    states.set(xlim=(-0.6, 16.4), ylim=(-0.25, 0.11), xlabel="Site $l$", ylabel=correlation)
    states.set_title(f"(a) Ground states, $L = {data.attrs['L']}$")
    states.legend(loc="lower right")
    quenches.set(xlim=(0, 50), ylim=(-0.24, 1.03), xlabel=TIME, ylabel=r"$\langle \hat\sigma^z_{\mathrm{imp}} \rangle$")
    quenches.set_title("(b) After the coupling to the impurity")
    quenches.legend(loc="center right", bbox_to_anchor=(1.0, 0.4))
    for ax in (states, quenches):
        ax.axhline(0.0, **GUIDE)
    late = data["mz_I"].sel(t_I=slice(25, 35))
    plotting.inset(quenches, (0.46, 0.55, 0.48, 0.33), xlim=(25, 35)).plot(late["t_I"], late, color=BLUE, lw=1)

    axes = bottom.subplots(1, 4, sharey=True)
    maps = (("I", "I", 0.02), ("II", "II", 0.02), ("III", "III", 0.07), ("IV", "III", 0.005))
    for ax, (panel, name, limit) in zip(axes, maps):
        values = data[f"map_{name}"]
        extent = (-0.5, values.shape[1] - 0.5, 0, data[f"t_{name}"][-1])
        colors = {"cmap": plotting.signed_colors()["cmap"], "vmin": -limit, "vmax": limit}
        image = ax.imshow(values, origin="lower", aspect="auto", extent=extent, **colors)
        ax.text(0.12, 0.9, panel, transform=ax.transAxes, fontsize=10, fontweight="bold")
        ax.set(xlabel="Site $l$", xticks=(0, 50, 100))
        bar = fig.colorbar(image, cax=ax.inset_axes((0.56, 0.14, 0.08, 0.28)), ticks=(-limit, 0, limit))
        bar.ax.tick_params(labelsize=6.5)
    axes[0].set(ylabel=TIME, title=f"(c) {correlation}")
    return fig


def clouds(table: pd.DataFrame, data: xr.Dataset) -> Figure:
    r"""Fig. 2. Beyond the length $\xi_{\mathrm{K}}$ lies the fraction `f` of the correlations at even distances."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 4.1))
    x = np.array([1.85, 3.5])
    for f, color, marker in ((0.05, BLUE, "*"), (0.08, RUST, "o"), (0.1, INK, "s")):
        length = table[f"xi_{f:g}"]
        fit = log_fit(1.0 / table["j"], length)
        left.plot(1.0 / table["j"], length, marker, color=color, mfc="white", ms=5.5, label=f"$f = {f:g}$")
        left.plot(x, np.exp(fit["slope"] * x + fit["intercept"]), "--", color=color, lw=1)
    left.set(xlim=x, ylim=(1, 36), yscale="log", xlabel="$1 / j$", ylabel=r"Kondo length $\xi_{\mathrm{K}}$")
    left.set_title(f"(a) $L = {data.attrs['L']}$")
    left.legend(loc="upper left")

    lengths = table.set_index("j")["xi_0.05"]
    even = data["chi"][:, ::2]
    beyond = 1.0 - even.sel(j=0.3).cumsum() / even.sel(j=0.3).sum()
    settings = {"xlim": (0, 100), "ylim": (0, 0.45), "xlabel": "Site $l$, $j = 0.3$", "ylabel": "Beyond $l$"}
    small = plotting.inset(left, (0.53, 0.13, 0.44, 0.27), **settings)
    small.plot(even["site"], beyond, color=BLUE)
    small.axhline(0.05, color=INK, ls="--", lw=0.7)
    small.axvline(lengths[0.3], color=INK, ls="--", lw=0.7)

    for j, color, marker in zip((0.3, 0.35, 0.4, 0.45, 0.5), (BLUE, RUST, TEAL, PLUM, GOLD), "*os^+"):
        chi = abs(np.asarray(kp.unfold_spin_correlations(even.sel(j=j).to_numpy())))[1:]
        distance = even["site"][1:] / lengths[j]
        right.loglog(distance, chi * lengths[j], marker, color=color, ms=4, mfc="none", mew=0.9, label=f"$j = {j:g}$")
    for ends, factor, power, x, y in (((0.08, 0.3), 0.48, -1, 0.18, 4.0), ((1.05, 4.8), 0.16, -2, 2.4, 0.06)):
        right.loglog(ends, factor * np.array(ends) ** power, "--", color=INK, lw=1.1)
        right.text(x, y, f"$l^{{{power}}}$")
    right.set(xlim=(0.08, 5.2), ylim=(1.5e-3, 12), xlabel=r"$l / \xi_{\mathrm{K}}$")
    right.set(ylabel=r"$|\chi_l| \, \xi_{\mathrm{K}}$", title="(b) Correlations at even distances, $f = 0.05$")
    right.legend(loc="lower left")
    return fig


def relaxation(table: pd.DataFrame, data: xr.Dataset) -> Figure:
    """Fig. 3. The dotted curves are the fits to the times from 6 to 40."""
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.1))
    fitted = table.set_index("j").loc[0.3]
    t, x = data["t"], np.array([2.5, 4.0])
    panels = (
        ("(a)", "corr", "sigma_af", (1, 18), {"ylim": (-0.76, 0.02)}),
        ("(b)", "mag", "mz", (0.5, 80), {"ylim": (0.01, 1.05), "yscale": "log"}),
    )
    for ax, (letter, kind, name, limits, settings) in zip(axes, panels):
        tau = table[f"tau_{kind}_6_40"]
        fit = log_fit(table["inv_j"], tau)
        ax.plot(table["inv_j"], tau, "*", color=INK, ms=7)
        ax.plot(x, np.exp(fit["slope"] * x + fit["intercept"]), "--", color=INK)
        symbol = rf"\tau_{{\mathrm{{{kind}}}}}"
        slope = rf"$\ln {symbol} = ({fit['slope']:.2f} \pm {fit['slope_err']:.2f}) / j$"
        intercept = rf"$+ \, ({fit['intercept']:.2f} \pm {fit['intercept_err']:.2f})$"
        ax.text(0.06, 0.84, f"{slope}\n{intercept}", transform=ax.transAxes, fontsize=8.4)
        ylabel = rf"Relaxation time ${symbol}$ [$1 / t_{{\mathrm{{h}}}}$]"
        ax.set(xlim=x, ylim=limits, yscale="log", xlabel="$1 / j$", ylabel=ylabel)
        ax.set_title(f"{letter} $L = {data.attrs['L']}$")

        small = plotting.inset(ax, (0.46, 0.13, 0.51, 0.36), xlim=(0, 40), xlabel="Time, $j = 0.3$", **settings)
        small.plot(t, data[name].sel(j=0.3), color=BLUE)
        a, b, tau = (fitted[f"{symbol}_{kind}_6_40"] for symbol in ("a", "b", "tau"))
        small.plot(t, a + b * np.exp(-t / tau), ":", color=INK, lw=1)
    return fig


def transport(table: pd.DataFrame) -> Figure:
    r"""Fig. 4.

    The circles in the inset are no transport data. They come from the magnetization $m$ of the ground state and the sum
    rule $G = G_0 \cos^2(\pi m)$. For a small field, $m = h_z / 4 T_{\mathrm{K}}$ by the definition of the Kondo
    temperature, so they must lie on the line.
    """
    L = table["L"].max()
    panels = dict(tuple(table.groupby("panel")))
    fig = plt.figure(figsize=(8.8, 4.4))
    axes = fig.subplot_mosaic("ab;ac", width_ratios=(1.25, 1))

    ax, field = axes["a"], panels["a_hz"]
    ax.plot(field["x"], field["G"], "-o", color=INK, mfc="white", ms=4.5, label="evolution of two leads")
    x = np.linspace(5.5, 10, 91)
    limit = r"$\frac{\pi^2}{16} \, G_0 / \ln^2(h_z / T_{\mathrm{K}})$"
    ax.plot(x, math.pi**2 / 8 / np.log(x) ** 2, "--", color=BLUE, lw=1.4, label=limit)
    ax.set(xlim=(-0.15, 10.15), ylim=(0, 2.12), xlabel=r"$h_z / T_{\mathrm{K}}$", ylabel=CONDUCTANCE)
    ax.set_title(f"(a) $V \\to 0$, $j = 0.35$, $L = {L}$")
    ax.legend(loc="lower left")

    ticks = (0, 0.05, 0.1)
    settings = {"xlim": (0, 0.105), "ylim": (0, 0.105), "xticks": ticks, "yticks": ticks}
    small = plotting.inset(ax, (0.44, 0.42, 0.52, 0.52), xlabel=r"$(h_z / T_{\mathrm{K}})^2$", **settings)
    small.set_ylabel(r"$\frac{16}{\pi^2} (1 - G / G_0)$", fontsize=7.5, labelpad=1)
    small.plot(ticks, ticks, "--", color=BLUE)
    for part, G_0, style in (
        (panels["a_friedel"], 2.0, {"color": INK, "marker": "o", "mfc": "white", "label": "sum rule"}),
        (field, field["G"].iloc[0], {"color": RUST, "marker": "s", "label": "evolution"}),
    ):
        part = part[(part["x"] > 0) & (part["x"] <= 0.33)]
        reduction = 16 / math.pi**2 * (1.0 - part["G"] / G_0)
        small.plot(part["x"] ** 2, reduction, ls="", ms=3.8, **style)
    small.legend(loc="upper left", fontsize=6.5)

    circles = {"fmt": "o", "color": INK, "mfc": "white", "ms": 4.2, "capsize": 2, "elinewidth": 0.8}
    for letter, name in (("b", "b_j"), ("c", "c_V")):
        part = panels[name][panels[name]["L"] == L]
        axes[letter].errorbar(part["x"], part["G"], yerr=part["G_err"], label=f"$L = {L}$", **circles)
    shorter = panels["b_j"][panels["b_j"]["L"] < L]
    axes["b"].plot(shorter["x"], shorter["G"], "x", color=RUST, ms=4.5, label=f"$L = {L // 2}$")
    axes["b"].legend(loc="lower right")
    axes["b"].set(xlim=(0.32, 0.88), xlabel="Coupling $j$", title="(b) $V = 0.8$, $h_z = 0$")
    axes["c"].set(xlim=(-0.05, 1.65), xlabel=r"$V / 2 T_{\mathrm{K}}$", title="(c) $j = 0.4$, $h_z = 0$")
    for letter in "bc":
        axes[letter].set(ylim=(0.65, 2.15), ylabel="$G$ [$e^2 / h$]")
    return fig


FIGURES = {
    "1_aniso": (anisotropic, "fig1_aniso.nc"),
    "2_cloud": (clouds, "fig2_cloud.csv", "fig2_chi.nc"),
    "3_dy": (relaxation, "fig3_relaxation.csv", "fig3_traces.nc"),
    "4_trans": (transport, "fig4_transport.csv"),
}
