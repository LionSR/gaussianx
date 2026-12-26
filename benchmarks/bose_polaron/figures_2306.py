r"""Figures of `arXiv:2306.09075` with the panels of the paper.

`FIGURES` names the function that draws a figure and the files of `data_2306/` that this function takes. In these,
`inv_a` is $L_g / a$, and energies are in units of $\hbar^2 / m L_g^2$ for the mass $m$ of a boson. In Figs. 9–12,
$\sigma_g^{1/2}$ takes the place of $L_g$, and the energies of Figs. 9 and 10 are in units of
$\hbar^2 n_0^{2/3} / \mu_r$.
"""

import math

from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx.plotting import INK

LI_CS = 6.0 / 133.0
RED, DEEP_BLUE = "#DC2626", "#1D4ED8"
RAINBOW = ("#C2185B", "#8B1EBC", "#1D28D8", "#0E87C9", "#18B488", "#22C522")  # from red to green
LENGTHS = ("#C62828", "#C2185B", "#AB19B5", "#512DA8", "#1E40AF", "#0284C7", "#14B8A6")  # for a_eff in Figs. 9 and 10
DENSITY = r"$n_0 L_g^3$"
INVERSE_LENGTH = "$a^{-1} L_g$"
PROFILE = r"$\partial N / \partial R$"


def letter(ax: Axes, text: str, x: float = 0.95, color: str = INK) -> None:
    """Name of a panel in one of its upper corners."""
    ax.text(x, 0.95, text, c=color, ha="right" if x > 0.5 else "left", va="top", transform=ax.transAxes)


def negative_energies(ax: Axes, lowest: float, highest: float) -> None:
    """Logarithmic axis for the absolute values of negative energies, with the lowest energy at the bottom."""
    ax.set(yscale="log", ylim=(lowest, highest))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda E, _: f"$-10^{{{round(math.log10(E))}}}$"))


def polaron_and_cluster(ax: Axes, spectrum: pd.DataFrame, unit: float, metastable: str | None = None, **style) -> None:
    """Energy of the polaron up to its instability, and of the cluster from there on.

    `metastable` is the line style of the cluster where the polaron exists, but has the higher energy.
    """
    x, polaron, cluster = spectrum["inv_a"], unit * spectrum["E_polaron"], unit * spectrum["E_cluster"]
    ax.plot(x, -polaron, **style)
    if cluster.isna().all():
        return
    end, style = polaron.last_valid_index(), style | {"label": None}
    ax.plot(x[end:], -cluster[end:], **style)
    ax.plot([x[end], x[end]], [-polaron[end], -cluster[end]], **style | {"ls": ":"}, marker="o", ms=5)
    if metastable:
        lower = (cluster <= polaron).to_numpy() & (spectrum.index <= end)
        ax.plot(x[lower], -cluster[lower], **style | {"ls": metastable})


def select(table: pd.DataFrame, **values: float) -> pd.DataFrame:
    """Rows with the given values, numbered from zero."""
    chosen = np.all([np.isclose(table[name], value) for name, value in values.items()], axis=0)
    return table[chosen].reset_index(drop=True)


def stability_panel(ax: Axes, table: pd.DataFrame, x: np.ndarray, inv_a: np.ndarray, **style) -> QuadMesh:
    """Largest 1/a of a polaron over its repulsion `x` and mass, up to the critical repulsion."""
    shape = table["M_over_m"].nunique(), -1
    x, mass, inv_a = (np.asarray(values).reshape(shape) for values in (x, table["M_over_m"], inv_a))
    ax.set(yscale="log", ylim=(mass[0, 0], 2.0))
    return ax.pcolormesh(x, mass, inv_a, shading="gouraud", cmap="Reds_r", rasterized=True, **style)


def energy_panel(ax: Axes, data: xr.Dataset, unit: float, **style) -> QuadMesh:
    """Energies of the polaron and of the cluster on both sides of the instability."""
    for state in ("polaron", "cluster"):
        part = data.sel(state=state)
        x = np.broadcast_to(part["value"].values[:, None], part["E"].shape)
        image = ax.pcolormesh(x, part["inv_a"], -unit * part["E"], shading="gouraud", rasterized=True, **style)
    return image


def overview(spectra: pd.DataFrame, stability: pd.DataFrame) -> Figure:
    """Fig. 1: energies with and without a transition, and the region with a transition. Here L_vdw = L_g / 2."""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.9))
    light, heavy = (select(spectra, M_over_m=M).eval("inv_a = 0.5 * inv_a") for M in (0.068, 0.45))
    polaron_and_cluster(axes[0], light, 0.25 * 0.068 / 1.068, metastable="-.", color="black")
    axes[0].plot(heavy["inv_a"], -0.25 * 0.45 / 1.45 * heavy["E_DE"], color="black", ls="--")
    negative_energies(axes[0], 0.26, 2.5e-6)
    axes[0].set(xlim=(-0.2, 0.1), xlabel=r"$L_{\mathrm{vdw}} / a$")
    axes[0].set_ylabel(r"Energy ($\mu_r^{-1} L_{\mathrm{vdw}}^{-2}$)")
    end = light["inv_a"][light["E_polaron"].last_valid_index()]
    arrow = {"arrowstyle": "->", "lw": 1.3}
    axes[0].annotate("", (end + 0.006, 1.5e-2), (end + 0.004, 1.2e-4), arrowprops=arrow | {
        "color": RED, "connectionstyle": "arc3,rad=-0.25"})
    axes[0].annotate("", (0.012, 3e-4), (-0.09, 5e-5), arrowprops=arrow | {"connectionstyle": "arc3,rad=-0.12"})
    for x, y, text in (
        (-0.145, 9e-6, "polaron"), (-0.065, 4.5e-5, "crossover"), (0.03, 2.5e-4, "molecule"),
        (-0.187, 1.2e-2, "cluster"), (end - 0.026, 0.16, "$a_c^{-1}$"),
    ):  # fmt: skip
        axes[0].text(x, y, text)
    axes[0].text(end + 0.028, 1.4e-3, "instability", color=RED)

    table = select(stability, n0=1e-5)
    image = stability_panel(axes[1], table, 2.0 * table["a_B"], 0.5 * table["inv_a_c"], vmin=-0.21, vmax=-0.005)
    for x, y, color, line in ((1.0, 0.068, "white", "-"), (2.5, 0.45, "black", "--")):
        axes[1].plot(x, y, marker="x", color=color, ms=6)
        axes[1].scatter(x, y, s=130, facecolors="none", edgecolors=color, ls=line)
    axes[1].text(2.4, 0.22, "crossover regime", ha="center")
    axes[1].text(1.2, 0.03, "instability regime", ha="center", color="white")
    axes[1].set(xlim=(0.1, 3.6), xlabel=r"$a_B / L_{\mathrm{vdw}}$", ylabel="mass ratio $M / m$")
    fig.colorbar(image, ax=axes[1], ticks=(-0.15, -0.1, -0.05), label=r"$L_{\mathrm{vdw}} / a_c$")
    letter(axes[0], "a)")
    letter(axes[1], "b)")
    return fig


def heavy_impurity(data: xr.Dataset) -> Figure:
    """Fig. 2: energies and densities around an immobile impurity."""
    fig, axes = plt.subplot_mosaic("ac;ac;ad;bd;be;be", figsize=(7.2, 6.6))
    lines = {"GS": "-", "CS1": "--", "CS2": "-.", "CS3": ":"}
    for state, line in lines.items():
        axes["a"].plot(data["inv_akn"], -data["E"].sel(state=state), color="black", ls=line, label=state)
    negative_energies(axes["a"], 38.0, 2.5e-2)
    axes["a"].set(xlabel="$(a k_n)^{-1}$", ylabel="Energy ($k_n^2 / 2m$)")
    axes["a"].legend(loc="lower left")
    for coupling, name, color, top in ((2, "c", "#C2185B", 1.5), (0, "d", "#5B21B6", 0.6), (-2, "e", "#0284C7", 0.3)):
        at = data.sel(coupling=coupling)
        axes["b"].plot(data["Rkn"], at["rho"].sel(state="GS"), color=color, label=f"${coupling}$")
        for state, line in lines.items():
            axes[name].plot(data["Rkn"], at["dN_dR"].sel(state=state), color=color, ls=line)
        axes[name].set(xscale="log", xlim=(1e-2, 50.0), ylim=(0.0, top), ylabel=f"{PROFILE} ($k_n$)")
    axes["b"].set(xscale="log", yscale="log", xlim=(1e-2, 50.0), xlabel="$R k_n$", ylabel=r"$\rho / n_0$")
    axes["b"].legend(title="$(a k_n)^{-1} =$", loc="center right")
    axes["e"].set_xlabel("$R k_n$")
    for name, ax in axes.items():
        letter(ax, f"{name})")
    return fig


def variational_states(spectra: pd.DataFrame) -> Figure:
    """Fig. 3: coherent states (CS), double excitations (DE) and Gaussian states (GS)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9), sharey=True)
    for ax, a_B, name in zip(axes, (1.5, 2.7), "ab"):
        table = select(spectra, a_B=a_B, n0=1e-5)
        others = table.dropna(subset="E_CS")
        ax.plot(others["inv_a"], -LI_CS * others["E_CS"], color="black", ls="--", label="CS")
        ax.plot(others["inv_a"], -LI_CS * others["E_DE"], color=DEEP_BLUE, ls="-.", label="DE")
        polaron_and_cluster(ax, table, LI_CS, metastable="--", color=RED, label="GS")
        ax.set(xlim=(-0.5, 0.5), xlabel=INVERSE_LENGTH, title=f"$a_B = {a_B}\\,L_g$")
        letter(ax, f"{name})")
    negative_energies(axes[0], 5.0, 1e-4)
    axes[0].set_ylabel("Energy ($M^{-1} L_g^{-2}$)")
    handles = [*axes[0].get_legend_handles_labels()[0], Line2D([], [], color=RED, ls="--", label="GS (cluster)")]
    fig.legend(handles=handles, loc="outside upper center", ncols=4)
    return fig


def clusters(data: xr.Dataset) -> Figure:
    """Fig. 4: density of the bosons around the impurity in clusters without a condensate, at unitarity."""
    fig, ax = plt.subplots(figsize=(5.7, 3.9))
    for a_B, color in zip(data["a_B"].values, RAINBOW[1:]):
        ax.plot(data["r"], data["dN_dR"].sel(a_B=a_B), color=color, label=f"{a_B:.2f}")
    ax.set(xscale="log", xlim=(1e-2, 50.0), xlabel="$R L_g^{-1}$", ylabel=f"{PROFILE} ($L_g^{{-1}}$)")
    ax.legend(title="$a_B L_g^{-1} =$", loc="upper right")
    return fig


def densities(spectra: pd.DataFrame, vacuum: pd.DataFrame) -> Figure:
    """Fig. 5: energies for six densities, with those of dimers, trimers and clusters without a condensate."""
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 4.2), sharey=True)
    colors = ("#22C55E", "#0EA5E9", DEEP_BLUE, "#7E22CE", "#C2185B", "#C2610C")
    bound = {
        "E_dimer": {"label": "dimer", "ls": "--", "lw": 1.2},
        "E_trimer": {"label": "trimer", "ls": "--", "lw": 1.2, "marker": "v", "ms": 4, "markevery": 4},
        "E_squeezed": {"label": "cluster 1", "lw": 1.0},
        "E_displaced": {"label": "cluster 2", "lw": 2.3},
    }
    for k, (ax, a_B) in enumerate(zip(axes, (1.5, 2.7, 1.5, 2.7))):
        states = select(vacuum, a_B=a_B)
        for name, style in bound.items():
            ax.plot(states["inv_a"], -LI_CS * states[name], color="black", **style)
        table = spectra[(spectra["a_B"] == a_B)]
        for (n0, curve), color in zip(table.groupby("n0"), colors):
            curve, label = curve.reset_index(drop=True), rf"{DENSITY} $= 10^{{{math.log10(n0):.1f}}}$"
            if k < 2:
                polaron_and_cluster(ax, curve, LI_CS, color=color, label=label)
            else:
                curve = curve.dropna(subset="E_DE")
                ax.plot(curve["inv_a"], -LI_CS * curve["E_DE"], color=color, ls="-.")
        kind = "Gaussian state" if k < 2 else "Double excitation"
        ax.set(xlim=(-0.7, 0.2) if a_B == 1.5 else (-0.4, 0.5), xlabel=INVERSE_LENGTH)
        ax.set_title(f"{kind}\n$a_B = {a_B}\\,L_g$")
        letter(ax, f"{'abcd'[k]})")
    negative_energies(axes[0], 4.5, 2e-5)
    axes[0].set_ylabel("Energy ($M^{-1} L_g^{-2}$)")
    fig.legend(handles=axes[0].get_legend_handles_labels()[0], loc="outside upper center", ncols=5)
    return fig


def phase_diagram(lines: pd.DataFrame, density: xr.Dataset, repulsion: xr.Dataset) -> Figure:
    """Fig. 6: instability of the polaron over the density and the repulsion, and energies for two cuts."""
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.8), sharey=True)
    for (a_B, line), color in zip(lines.groupby("a_B"), RAINBOW):
        axes[0].plot(line["n0"], line["inv_a_c"], color=color, label=f"{a_B}")
        axes[0].plot(*line.iloc[-1][["n0", "inv_a_c"]], color=color, marker="s", ms=5)
    axes[0].legend(title="$a_B L_g^{-1} =$", loc="upper left", bbox_to_anchor=(0.0, 0.93))
    for ax, data in zip(axes[1:], (density, repulsion)):
        image = energy_panel(ax, data, LI_CS, cmap="viridis", norm=LogNorm(1e-6, 1e2, clip=True))
        ax.plot(data["line"], data["line_inv_a_first"], color="white", ls=":")
        ax.plot(data["line"], data["line_inv_a_c"], color="red", lw=2.2)
        ax.plot(data["line"][-1], data["line_inv_a_c"][-1], color="red", marker="s", ms=6)
    for k, x, y, text, color in (
        (1, 3e-5, -0.72, "polaron", "white"), (1, 5e-6, -0.34, "metastable", "white"),
        (1, 3e-5, -0.19, "instability", "red"), (1, 3e-5, -0.06, "cluster", "black"),
        (1, 3.5e-3, -0.60, "crossover", "black"), (2, 1.55, -0.72, "polaron", "white"),
        (2, 0.8, -0.38, "metastable", "white"), (2, 0.75, -0.22, "instability", "red"),
        (2, 1.0, -0.06, "cluster", "black"), (2, 2.3, -0.30, "crossover", "white"),
    ):  # fmt: skip
        axes[k].text(x, y, text, color=color, ha="center")
    axes[1].annotate("", (3.5e-3, -0.34), (3.5e-3, -0.58), arrowprops={"arrowstyle": "-|>", "color": "black"})
    axes[2].annotate("", (2.3, -0.06), (2.3, -0.28), arrowprops={"arrowstyle": "-|>", "color": "white"})
    axes[0].set(ylim=(0.0, -0.95), ylabel=INVERSE_LENGTH)
    for ax, name, color in zip(axes, "abc", (INK, "white", "white")):
        ax.set(xlabel=DENSITY, xscale="log", xlim=(1e-6, 1.78e-2))
        letter(ax, f"{name})", 0.95 if name == "c" else 0.04, color)
    axes[2].set(xscale="linear", xlim=repulsion["value"].values[[0, -1]], xlabel="$a_B L_g^{-1}$")
    fig.colorbar(image, ax=axes, label="$-$Energy ($M^{-1} L_g^{-2}$)")
    return fig


def stability(table: pd.DataFrame) -> Figure:
    """Fig. 7: largest 1/a of a polaron for two densities, where the transition is of first order."""
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.9), sharey=True)
    for ax, exponent, name, color in zip(axes, (-6, -4), "ab", ("black", "white")):
        half = select(table, n0=10.0**exponent)
        image = stability_panel(ax, half, half["a_B"], half["inv_a_c"], vmin=-0.6, vmax=-0.01)
        letter(ax, rf"{name}) {DENSITY} $= 10^{{{exponent}}}$")
        ax.text(1.2, 0.35, "crossover\nregime", ha="center")
        ax.text(0.45, 0.022, "instability\nregime", ha="center", color=color)
        ax.set(xlim=(0.05, 1.8), xlabel="$a_B / L_U$")
    axes[0].set_ylabel("$M / m$")
    fig.colorbar(image, ax=axes, label="$L_g / a_c$")
    return fig


def gaussian_and_double(data: xr.Dataset) -> Figure:
    """Fig. 8: energies of Gaussian states and of double excitations, and their ratio, for three 1/a."""
    fig, axes = plt.subplots(3, 3, figsize=(6.2, 8.4), sharex=True, sharey=True)
    reduced = data["M_over_m"] / (1.0 + data["M_over_m"])
    energy = {"cmap": "Spectral_r", "norm": LogNorm(5e-4, 1.0, clip=True)}
    ratio = {"cmap": "bwr", "norm": LogNorm(0.1, 10.0, clip=True)}
    for i, (row, inv_a) in enumerate(zip(axes, data["inv_a"].values)):
        at = data.sel(inv_a=inv_a)
        panels = (-reduced * at["E_GS"], energy), (-reduced * at["E_DE"], energy), (at["E_GS"] / at["E_DE"], ratio)
        for j, (ax, (values, style)) in enumerate(zip(row, panels)):
            style = style | {"shading": "gouraud", "rasterized": True}
            image = ax.pcolormesh(data["a_B"], data["M_over_m"], values.transpose("M_over_m", "a_B"), **style)
            letter(ax, f"{'abcdefghi'[3 * i + j]})", color="black" if j == 2 else "white")
            ax.set_title(("Gaussian state", "Double excitation", "ratio")[j], style="italic", size="medium")
            if i == 0 and j > 0:
                label = r"$|E|\,\mu_r L_g^2$" if j == 1 else r"$E_{\mathrm{GS}} / E_{\mathrm{DE}}$"
                fig.colorbar(image, ax=axes[:, :2] if j == 1 else axes[:, 2], location="top", extend="max", label=label)
        row[0].set(yscale="log", yticks=(1.0, 100.0), ylabel=f"$a^{{-1}} L_g = {inv_a:g}$\n\n$M / m$")
    for ax in axes[-1]:
        ax.set_xlabel("$a_B / L_U$")
    return fig


def landau_without_repulsion(data: xr.Dataset) -> Figure:
    """Fig. 9: energy over the displacement, for coherent states and for Gaussian states."""
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    for a, color in zip(data["a_eff"].values, [LENGTHS[k] for k in (6, 5, 3, 2, 1)]):
        ax.plot(data["phi_norm"], data["E_coherent"].sel(a_eff=a), color=color, ls="--", lw=1.2)
        ax.plot(data["phi_norm"], data["E_gaussian"].sel(a_eff=a), color=color, label=f"${a:.0f}$")
    ax.set(xlim=(0.0, 1.0), ylim=(-3.0, 3.0), xlabel=r"$\phi \sqrt{S_0}$", ylabel=r"$E \mu_r n_0^{-2/3}$")
    ax.legend(title=r"$a_{\mathrm{eff}} \sigma_g^{-1/2} =$", loc="upper right")
    return fig


def landau_with_repulsion(data: xr.Dataset) -> Figure:
    """Fig. 10: energy over the displacement for three strengths of the repulsion."""
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.9), sharey=True)
    colors, lengths = LinearSegmentedColormap.from_list("lengths", LENGTHS, N=18), Normalize(-17.0, -8.0)
    titles = "1st order transition", "critical point", "crossover"
    for ax, repulsion, end, title, name in zip(axes, data["aB_over_LU"].values, (3.5, 2.5, 1.5), titles, "abc"):
        for a, E in zip(data["a_eff"].values, data["E"].sel(aB_over_LU=repulsion).values):
            ax.plot(data["phi_norm"], E, color=colors(lengths(a)), lw=1.1)
        ax.set(xlim=(0.0, end), ylim=(-5.5, 3.5), xlabel=r"$\phi \sqrt{S_0}$", title=title)
        letter(ax, f"{name})", 0.05)
    axes[0].set_ylabel(r"$E \mu_r n_0^{-2/3}$")
    bar = plt.cm.ScalarMappable(lengths, colors)
    fig.colorbar(bar, ax=axes, location="top", aspect=40, label=r"$a_{\mathrm{eff}} \sigma_g^{-1/2}$")
    return fig


def landau_phase_diagram(data: xr.Dataset) -> Figure:
    """Fig. 11: energies over the repulsion. The model has no ground state in the grey region."""
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.set_facecolor("#D3D3D3")
    image = energy_panel(ax, data, LI_CS, cmap="viridis", norm=LogNorm(2.5e-4, 1.6, clip=True))
    ax.plot(data["value"], data["inv_a_first_order"], color="white", ls=":")
    ax.plot(data["value"], data["inv_a_instability"], color="red")
    ax.plot(data.attrs["critical"], data.attrs["critical_inv_a"], color="white", marker="s", ms=7)
    for x, y, text, color, angle in (
        (0.95, -0.18, "polaron", "white", 0), (0.35, -0.092, "cluster", "black", 0),
        (0.33, -0.128, "instability", "red", -5), (0.55, -0.156, "1st order transition", "white", -48),
        (1.1, -0.092, "crit. point", "white", 0),
    ):  # fmt: skip
        ax.text(x, y, text, color=color, rotation=angle, ha="center", va="center")
    ax.set(xlim=(0.05, 1.5), ylim=(-0.05, -0.22), xlabel="$a_B / L_U$")
    ax.set_ylabel(r"$\sigma_g^{1/2} a_{\mathrm{eff}}^{-1}$")
    fig.colorbar(image, ax=ax, label=r"$-$Energy ($M^{-1} \sigma_g^{-1}$)")
    return fig


def landau_stability(table: pd.DataFrame) -> Figure:
    """Fig. 12: largest 1/a of a polaron, and the critical repulsion."""
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    image = stability_panel(ax, table, table["aB_over_LU"], table["inv_a_c"], vmin=-0.125, vmax=-0.025)
    critical = table.groupby("M_over_m")["aB_over_LU"].last()
    ax.plot(critical, critical.index, color="black", ls="--", lw=1.8)
    ax.text(1.2, 0.5, "crossover regime", ha="center")
    ax.text(0.1, 0.026, "instability regime\n(first order)", color="white")
    ax.text(0.82, 0.13, "critical boundary (second order)", rotation=-42, ha="center", va="center")
    ax.set(xlim=(0.05, 1.7), xlabel="$a_B / L_U$", ylabel="$M / m$")
    fig.colorbar(image, ax=ax, ticks=(-0.1, -0.05), label=r"$\sigma_g^{1/2} / a_c$")
    return fig


def heavy_profiles(data: xr.Dataset) -> Figure:
    """Fig. 13: densities around an immobile impurity at (a k_n)^-1 = -2 for five kinds of states."""
    fig, ax = plt.subplots(figsize=(5.3, 4.2))
    at = data["dN_dR"].sel(coupling=-2.0)
    for state, color, line in (
        ("GS", RED, "-"), ("GSU", RED, "-."), ("CS1", "black", "--"), ("CS3", "black", ":"), ("DE", DEEP_BLUE, "--"),
    ):  # fmt: skip
        ax.plot(data["Rkn"], at.sel(state=state), color=color, ls=line, label=state)
    ax.set(xscale="log", xlim=(1e-2, 50.0), ylim=(0.0, 0.3), xlabel="$R k_n$", ylabel=f"{PROFILE} ($k_n$)")
    ax.legend(loc="upper left")
    return fig


FIGURES = {
    "1_overview": (overview, "spectra.csv", "stability.csv"),
    "2_infmass": (heavy_impurity, "fig2_13_heavy.nc"),
    "3_ansatz_cmp": (variational_states, "spectra.csv"),
    "4_clusterwf": (clusters, "fig4_clusters.nc"),
    "5_cs_gs_de": (densities, "spectra.csv", "fig5_vacuum.csv"),
    "6_lics_phase": (phase_diagram, "fig6_lines.csv", "fig6_density.nc", "fig6_repulsion.nc"),
    "7_stab_diag": (stability, "stability.csv"),
    "8_gs_vs_de": (gaussian_and_double, "fig8_energies.nc"),
    "9_landau_noU": (landau_without_repulsion, "fig9_landau.nc"),
    "10_landau_U": (landau_with_repulsion, "fig10_landau.nc"),
    "11_phasediag": (landau_phase_diagram, "fig11_landau.nc"),
    "12_massdiag": (landau_stability, "fig12_landau.csv"),
    "13_app_wf": (heavy_profiles, "fig2_13_heavy.nc"),
}
