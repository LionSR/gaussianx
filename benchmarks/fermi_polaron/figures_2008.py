r"""Figures of `arXiv:2008.02416v5` with the panels of the paper.

`FIGURES` names the function that draws a figure and the files of `data_2008/` that this function takes. The exact
curves are those of McGuire's Bethe ansatz for equal masses and an infinite ring.
"""

import math
from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from gaussianx import plotting
from gaussianx.models import fermi_polaron as fp
from gaussianx.plotting import BLUE, GRAY, INK, RUST, TEAL

PROBE_POSITION = -1.5  # x_0 in Fig. 2
MASS_MOMENTUM = 0.04  # total momentum of the energy that gives the effective mass in Fig. 8(c)

GUIDE = {"color": GRAY, "lw": 0.8, "ls": "--"}
OURS, EXACT = {"color": RUST, "lw": 1.5}, {"color": INK, "lw": 1.3}
SIZES = {51: {"color": BLUE, "marker": "D"}, 101: {"color": TEAL, "marker": "s"}}

MOMENTUM = "$Q / k_F$"
ENERGY = "$E / E_F$"
FREQUENCY = r"$\omega / E_F$"
DENSITY = r"$\nu_\omega$ (arb. u.)"
PEAK = r"$\omega_{k_F}$"
GAP = r"$\omega_{\mathrm{pm}}$"
TIME = "$t / t_F$"
INTERACTION = r"$\gamma$"


def setting(name: str, value: float, unit: str) -> str:
    r"""Label such as $Q = 0$, $Q = k_F$ or $Q = 0.8\, k_F$."""
    if value in (0.0, 1.0):
        return f"${name} = {unit if value else 0}$"
    return f"${name} = {value:g}\\, {unit}$"


def arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.annotate("", end, start, arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.9})


def dispersion(ax: Axes, table: pd.DataFrame, gamma: float) -> None:
    """Lowest energies of a table of branches, and the exact curve."""
    for N, style in SIZES.items():
        energy = table[table["N"] == N].groupby("Q")["energy"].min()
        ax.plot(energy.index, energy, mfc="white", ms=3.0, lw=0.8, label=f"$N = {N}$", **style)
    Q = np.linspace(0.0, 2.0, 201)
    ax.plot(Q, fp.mcguire_1d_dispersion(Q, gamma), label=r"Exact, $N = \infty$", **EXACT)
    ax.set(xlim=(0, 2), xlabel=MOMENTUM, ylabel=ENERGY)


def density_map(ax: Axes, nu: xr.DataArray) -> None:
    """Density of states in units of its 99th percentile, with the frequency on the vertical axis."""
    x, omega = (nu[name].values for name in nu.dims)
    options = {"origin": "lower", "aspect": "auto", "interpolation": "bilinear", "vmin": 0.0, "vmax": 1.0}
    image = ax.imshow(nu.T / np.percentile(nu, 99.0), extent=(x[0], x[-1], omega[0], omega[-1]), **options)
    ax.figure.colorbar(image, ax=ax, ticks=(0.0, 0.5, 1.0), label=DENSITY)
    ax.set_ylabel(FREQUENCY)


def response(axes: Sequence[Axes], letters: str, data: xr.Dataset, last: float) -> None:
    """Density of states for one mass of the impurity: the map, and the cuts at Q = 0 and Q* up to `last`."""
    omega_kF = float(data["omega_kF"])
    density_map(axes[0], data["nu"])
    axes[0].axhline(omega_kF, color="white", ls="--", lw=1.0)
    axes[0].text(0.06, omega_kF + 0.05, PEAK, color="white")
    axes[0].set(xlabel=MOMENTUM, title=f"({letters[0]}) {setting('M', float(data['M']), 'm')}")
    shown = data["nu_cut"].sel(omega_cut=slice(0.0, last))
    for ax, letter, nu, label in zip(axes[1:], letters[1:], shown, ("$Q = 0$", r"$Q = Q^* \approx k_F$")):
        ax.plot(nu["omega_cut"], nu, **OURS)
        ax.set(xlim=(0, last), ylim=(0, None), yticks=[], title=f"({letter}) {label}")
    axes[1].tick_params(labelbottom=False)
    axes[2].axvline(omega_kF, **GUIDE)
    axes[2].text(omega_kF + 0.03 * last, 0.2 * float(shown[1].max()), PEAK)
    axes[2].set_xlabel(FREQUENCY)


def main_results(table: pd.DataFrame, data: xr.Dataset, masses: pd.DataFrame) -> Figure:
    """Fig. 1, for gamma = 5."""
    fig, axes = plt.subplot_mosaic("abce;abde", figsize=(13.0, 3.6), width_ratios=(1.15, 1.35, 0.75, 1.0))
    ax = axes["a"]
    dispersion(ax, table, 5.0)
    Q = np.linspace(0.0, 2.0, 201)
    ax.plot(Q, fp.plasmon_1d_dispersion(Q), color=BLUE, ls="--")
    arrow(ax, (1.0, 0.45), (1.0, 1.0))
    ax.text(1.05, 0.72, GAP)
    ax.text(0.16, 0.55, "plasmon", rotation=63)
    ax.text(0.62, 0.12, "magnon")
    ax.set(ylim=(0, 1.25), title="(a)")
    ax.legend(loc="upper right")
    response([axes[letter] for letter in "bcd"], "bcd", data.isel(M=0), 3.0)
    axes["e"].plot(masses["M"], masses["omega_pm"], "d", color=INK, label=GAP)
    axes["e"].plot(masses["M"], masses["omega_kF"], "s", color=RUST, label=PEAK)
    axes["e"].set(xlabel="$M / m$", ylabel=FREQUENCY, title="(e)")
    axes["e"].legend(loc="lower right")
    return fig


def soft_quench(data: xr.Dataset, response: xr.Dataset) -> Figure:
    """Fig. 2, from gamma = 6 to gamma = 5."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True)
    t, x, change = data["t"], data["x"], 1e3 * data["change"]
    image = top.contourf(t, x, change.T, levels=np.linspace(-6.0, 6.0, 17), extend="both")
    fig.colorbar(image, ax=top, ticks=(-5, 0, 5), label=r"$\delta G_2 \times 10^3$")
    top.axhline(PROBE_POSITION, color="white", ls="--")
    top.text(0.6, PROBE_POSITION + 0.1, "$x_0$", color="white")
    top.set(ylabel="$x\\, k_F$", title="(a)")
    bottom.plot(t, 0.1 * change.sel(x=PROBE_POSITION, method="nearest"), color=BLUE)
    bottom.set(xlim=(0, 25), ylim=(-0.8, 1.8), xlabel=TIME, ylabel=r"$\delta G_2(x_0, t) \times 10^2$", title="(b)")
    small = plotting.inset(bottom, (0.55, 0.55, 0.42, 0.42), xlim=(0, 1), ylim=(0, 1.12), yticks=[])
    small.plot(data["omega"] / (2.0 * math.pi), data["spectrum"], color=RUST)
    small.axvline(float(response["omega_kF"][0]) / (2.0 * math.pi), **GUIDE)
    small.set(xlabel=r"$\omega\, t_F / 2 \pi$", ylabel="Spectrum (arb. u.)")
    return fig


def ramsey(traces: pd.DataFrame, spectra: pd.DataFrame, summary: dict[str, Any]) -> Figure:
    """Fig. 3(c-f), for N = 251 and gamma = 5. Frequencies are relative to the ground state."""
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.2), sharex="col")
    gap = summary["points"][summary["target"]["QkF"]]["w_pm"]
    names = (("Q0", "$Q = 0$", 25.0), ("QkF", "$Q = k_F$", 1.6))
    for (left, right), letters, (name, label, top) in zip(axes, ("ce", "df"), names):
        S = traces[f"re_S_{name}"] + 1j * traces[f"im_S_{name}"]
        left.plot(traces["t_tF"], np.real(S), color=BLUE, ls="--", lw=1.0, label=r"$\mathrm{Re}\, S$")
        left.plot(traces["t_tF"], np.abs(S), label="$|S|$", **OURS)
        left.set(xlim=(0, 140), title=f"({letters[0]}) {label}")
        omega, A = spectra["omega_tF"], spectra[f"A_{name}"]
        right.plot(omega, A, **OURS)
        right.fill_between(omega, 0.0, A.clip(lower=0.0), color=RUST, alpha=0.25)
        right.set(xlim=(-0.5, 4), ylim=(0, top), ylabel=r"$A_\omega E_F$", title=f"({letters[1]}) {label}")
        right.text(0.97, 0.9, rf"$\eta = {summary['eta']}\, E_F$", ha="right", transform=right.transAxes)
    bottom = axes[1, 1]
    bottom.axvline(0.0, color=INK, lw=0.8)
    bottom.axvline(gap, **GUIDE)
    arrow(bottom, (0.0, 1.4), (gap, 1.4))
    bottom.text(0.5 * gap, 1.42, GAP, ha="center")
    axes[1, 0].set_xlabel(TIME)
    bottom.set_xlabel(FREQUENCY)
    axes[1, 0].legend(loc="upper right")
    return fig


def attraction(table: pd.DataFrame) -> Figure:
    """Fig. 4, for gamma = -5."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    dispersion(ax, table, -5.0)
    ax.set(ylim=(0, 1), title=r"$\gamma = -5$")
    ax.legend(loc="upper left")
    return fig


def contact(gamma: float, step: float = 1e-4) -> float:
    r"""Exact $G_2(0) = (\pi^2 / 2)\, \mathrm{d}E_0 / \mathrm{d}\gamma$ (Hellmann-Feynman theorem)."""
    above, below = (fp.mcguire_1d_ground_energy(gamma + change) for change in (step, -step))
    return 0.5 * math.pi**2 * (above - below) / (2.0 * step)


def pairs(data: xr.Dataset) -> Figure:
    """Fig. 5."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for ax, gamma, bottom, legend in zip(axes, (10.0, -10.0), (0.0, 0.85), ("lower right", "upper right")):
        for G2 in data["G2"]:
            if G2["gamma"] == gamma:
                Q = float(G2["Q"])
                ax.plot(data["x"], G2, label=setting("Q", Q, "k_F"), **OURS | {"ls": "-." if Q else "-"})
        ax.plot(0.0, contact(gamma), "o", color=INK, clip_on=False, label="Exact, $Q = 0$")
        ax.set_xticks([0.0, math.pi, 2.0 * math.pi], ["0", r"$\pi$", r"$2\pi$"])
        ax.set(xlim=(0, 2 * math.pi), ylim=(bottom, None), xlabel="$x\\, k_F$", title=rf"$\gamma = {gamma:g}$")
        ax.legend(loc=legend)
    axes[0].set_ylabel("$G_2(x)$")
    return fig


def impurity_momenta(data: xr.Dataset) -> Figure:
    """Fig. 6."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True)
    for ax, gamma in zip(axes, (10.0, -10.0)):
        for n in data["n"]:
            if n["gamma"] == gamma:
                Q = float(n["Q"])
                ax.plot(data["k_minus_Q"] + Q, 10.0 * n, color=BLUE if Q else RUST, label=setting("Q", Q, "k_F"))
        ax.set(xlim=(-3, 3), ylim=(-0.04, 1.02), xlabel="$k / k_F$", title=rf"$\gamma = {gamma:g}$")
    axes[0].set_ylabel(r"$n_k \times 10$")
    axes[0].legend(loc="upper left")
    return fig


def flutter(impurity: xr.Dataset, gas: xr.Dataset) -> Figure:
    """Fig. 7: (a) for gamma = 10, and (b, c) for gamma = 5, N = 31 and Q = 1.35 k_F."""
    fig, axes = plt.subplot_mosaic("aa;bc", figsize=(6.8, 6.2))
    for P, color in zip(impurity["P"], (TEAL, BLUE, RUST)):
        axes["a"].plot(impurity["t"], P, color=color, label=setting("Q", float(P["Q"]), "k_F"))
    axes["a"].set(xlim=(0, 20), xlabel=TIME, ylabel=r"$P_{\mathrm{imp}} / k_F$", title="(a)")
    axes["a"].legend(loc="upper right")
    for letter, change in zip("bc", gas["change"]):
        shown = change.sel(k=slice(-2.05, 2.05))
        axes[letter].plot(shown["k"], shown, "s-", color=BLUE, ms=3.0, lw=1.0)
        axes[letter].axhline(0.0, **GUIDE)
        axes[letter].set(xlim=(-2, 2), ylim=(-3.1, 3.1), xticks=range(-2, 3), xlabel="$k / k_F$")
        axes[letter].set_title(f"({letter}) {setting('t', float(change['t']), 't_F')}")
    axes["b"].set_ylabel(r"$[n_k(t) - n_k(0)]\, L / 2\pi$")
    axes["c"].tick_params(labelleft=False)
    return fig


def interaction_scan(residues: pd.DataFrame, scan: pd.DataFrame) -> Figure:
    """Fig. 8."""
    fig, axes = plt.subplot_mosaic("ab;ac", figsize=(10.2, 4.7))
    left = axes["a"]
    for (_, table), color, marker, label in zip(residues.groupby("M"), (RUST, BLUE), "xs", ("m", r"\infty")):
        L, R = np.log(table["L"]), np.log(table["residue"])
        left.plot(L, R, color=color, marker=marker, mfc="white", label=f"$M = {label}$")
    left.set(xlabel=r"$\log\, L$", ylabel=r"$\log\, R$", title=r"$\gamma = 5$")
    gamma, q = np.linspace(-10.0, 10.0, 81), MASS_MOMENTUM
    energy = [fp.mcguire_1d_ground_energy(x) for x in gamma]
    mass = [q**2 / fp.mcguire_1d_dispersion(q, x) for x in gamma]
    for letter, name, exact in (("b", "energy", energy), ("c", "mass", mass)):
        for (cutoff, table), ls in zip(scan.groupby("cutoff"), ("-.", "-")):
            label = rf"$\Lambda = {cutoff:g}\, k_F$"
            axes[letter].plot(table["gamma"], table[name], label=label, **OURS | {"ls": ls})
        axes[letter].plot(gamma, exact, "--", label="Exact", **EXACT)
        axes[letter].axvline(0.0, color=GRAY, lw=0.8)
        axes[letter].set_xlim(-10, 10)
    axes["b"].axhline(0.0, color=GRAY, lw=0.8)
    axes["b"].set(ylim=(-5.8, 2.0), ylabel="$E_0 / E_F$")
    axes["b"].tick_params(labelbottom=False)
    axes["c"].set(ylim=(0.96, 1.82), xlabel=INTERACTION, ylabel=r"$m_{\mathrm{eff}} / m$")
    left.legend(loc="upper right")
    axes["b"].legend(loc="lower right")
    return fig


def light_and_heavy(data: xr.Dataset) -> Figure:
    """Fig. 9."""
    fig, axes = plt.subplot_mosaic("abde;acdf", figsize=(12.2, 3.6), width_ratios=(1.3, 0.72, 1.3, 0.72))
    for index, letters in enumerate(("abc", "def")):
        response([axes[letter] for letter in letters], letters, data.isel(M=index), 2.0)
    return fig


def mass_map(data: xr.Dataset) -> Figure:
    """Fig. 10."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    density_map(ax, data["nu"])
    ax.set(xlabel="$M / m$", title="$Q = Q^*$")
    return fig


FIGURES = {
    "fig1_main": (main_results, "fig1_dispersion.csv", "fig1_dos.nc", "fig1_masses.csv"),
    "fig2_soft_quench": (soft_quench, "fig2_quench.nc", "fig1_dos.nc"),
    "fig3_ramsey": (ramsey, "fig3_ramsey_traces.csv", "fig3_ramsey_spectra.csv", "fig3_ramsey.json"),
    "fig4_attr": (attraction, "fig4_dispersion.csv"),
    "fig5_g2": (pairs, "fig5_pairs.nc"),
    "fig6_nk": (impurity_momenta, "fig6_momenta.nc"),
    "fig7_dynamics": (flutter, "fig7_impurity.nc", "fig7_gas.nc"),
    "fig8_residue": (interaction_scan, "fig8_residues.csv", "fig8_interactions.csv"),
    "fig9_dos_masses": (light_and_heavy, "fig9_dos.nc"),
    "fig10_dos_mass_map": (mass_map, "fig10_dos.nc"),
}
