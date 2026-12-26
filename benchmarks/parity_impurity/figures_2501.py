r"""Figures of `arXiv:2501.05562`, drawn from the files of `data_2501/`.

Every function draws one figure. Its argument `load` reads a file by its name, a table as a data frame and arrays as a
dictionary.
"""

import math
from collections.abc import Callable, Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

from gaussianx import plotting
from gaussianx.experiment import read_arrays
from gaussianx.observable import spectra
from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST

Load = Callable[[str], pd.DataFrame | dict[str, np.ndarray]]

GUIDE = {"color": GRAY, "lw": 0.8, "ls": "--"}
OPEN = {"mfc": "white", "ms": 4.2, "lw": 1.25}


# --- Parts of figures ---


def shades(name: str, count: int) -> np.ndarray:
    """Colors from light to dark."""
    return colormaps[name](np.linspace(0.4, 0.95, count))


def inset(ax: Axes, bounds: tuple[float, float, float, float], **settings) -> Axes:
    small = ax.inset_axes(bounds, facecolor="white")
    plotting.box_spines(small)
    small.tick_params(labelsize=6.5)
    small.set(**settings)
    for axis in (small.xaxis, small.yaxis):
        axis.label.set_size(7.5)
        axis.labelpad = 1.0
    return small


def two_scales(ax: Axes, x, left, right, labels: tuple[str, str], fmt: str = "--o") -> Axes:
    """Two quantities against `x`, each with a vertical axis of its own. Returns the axes of the second one."""
    twin = ax.twinx()
    for axes, y, label, color in ((ax, left, labels[0], BLUE), (twin, right, labels[1], RUST)):
        axes.plot(x, y, fmt, color=color, mfc="white", ms=4.0, lw=1.1)
        axes.set_ylabel(label, color=color)
        axes.tick_params(axis="y", labelcolor=color)
    twin.spines["right"].set(visible=True, color=RUST)
    return twin


def image(ax: Axes, values, extent, limits, label: str, cmap: str = "seismic", **options) -> None:
    """Values on a grid with a color bar. The first axis of `values` is the horizontal one."""
    low, high = limits
    picture = ax.imshow(values.T, extent=extent, cmap=cmap, vmin=low, vmax=high, **options)
    bar = ax.figure.colorbar(picture, ax=ax, pad=0.02).ax
    bar.tick_params(labelsize=6.8)
    bar.set_title(label, fontsize=8, loc="center")


def junction_map(ax: Axes, t, values, limits, label: str, cmap: str = "seismic", *, width: int | None = None) -> None:
    """Observable at every site of a junction against time, up to `width` sites from the impurity."""
    leads = values.shape[1] // 2
    width = min(width or leads, leads)
    shown = values[:, leads - width : leads + width]
    image(ax, shown, (t[0], t[-1], width, -width), limits, label, cmap, aspect="auto")
    ax.set(xlabel="Time $t$", ylabel="Site $j$")


def diagonal_map(ax: Axes, t, orbits, limits, label: str, cmap: str) -> None:
    """Observable on the diagonal of the square lattice against time, given from the center to the corner."""
    end = orbits.shape[1] - 0.5
    both_sides = np.concatenate([orbits[:, :0:-1], orbits], axis=1)
    image(ax, both_sides, (t[0], t[-1], -end, end), limits, label, cmap, aspect="auto", origin="lower")
    ax.set(xlabel="Time $t$", ylabel="Site $j_x = j_y$")


def level_crossing(ax: Axes, curves: pd.DataFrame, crossings: pd.DataFrame, title: str) -> None:
    ax.axhline(0.0, **GUIDE)
    for (U, curve), color in zip(curves.groupby("U"), shades("Blues", curves["U"].nunique())):
        ax.plot(curve["J"], curve["dE_over_Delta"], "-o", color=color, label=f"$U = {U:g}$", **OPEN)
    ax.set(ylim=(-1.02, 1.02), xlabel="$J$", ylabel=r"$(E_s - E_d) / \Delta$", title=title)
    ax.set_xlim(left=0.0)
    ax.legend(loc="lower left")
    small = inset(ax, (0.61, 0.61, 0.37, 0.36), xlabel="$U$", ylabel="$J_c$")
    small.plot(*crossings.sort_values("U")[["U", "J_c"]].to_numpy().T, "-o", color=BLUE, ms=3.0, lw=1.1)


def order_parameters(ax: Axes, table: pd.DataFrame, x: str, bounds: tuple[float, ...], title: str) -> None:
    """Correlations and their radius against J or U, and the pairing at the impurity as an inset."""
    table = table.sort_values(x)
    gap = table["E_s"] - table["E_d"]
    crossing = spectra.first_downward_zero(table[x], gap if x == "J" else -gap)
    twin = two_scales(ax, table[x], table["sum_chi"], table["xi"], (r"$\Sigma_\chi$", r"$\xi$"))
    for axes in (ax, twin):
        axes.margins(y=0.13)  # leaves a line for the names of the states above the curves
    ax.set(yticks=(-0.75, -0.5, -0.25, 0.0), xlabel=f"${x}$", title=title)
    small = inset(ax, bounds, xlabel=f"${x}$", ylabel=r"$\Delta_0$")
    small.plot(table[x], table["Delta_0"], "--o", color=GOLD, ms=2.5, lw=0.9)
    for axes in (ax, small):
        axes.axvline(crossing, **GUIDE)
    names = ("Doublet", "Singlet") if x == "J" else ("Singlet", "Doublet")
    for name, side, shift in zip(names, ("right", "left"), (-5, 5)):
        place = {"xytext": (shift, -3), "textcoords": "offset points", "ha": side, "va": "top"}
        ax.annotate(name, (crossing, 1.0), xycoords=ax.get_xaxis_transform(), fontsize=8, **place)


def near_impurity(ax: Axes, table: pd.DataFrame, width: int, bounds: tuple[float, ...]) -> None:
    """Pairing at the sites around the impurity, and the correlations on one side of it as an inset."""
    ax.axvline(0.0, **GUIDE)
    ax.axhline(0.0, **GUIDE)
    small = inset(ax, bounds, xlabel="$|j|$", ylabel=r"$\chi_j$")
    for (sector, rows), color, marker, face in zip(table.groupby("sector"), (BLUE, RUST), "ox", ("white", RUST)):
        style = {"color": color, "marker": marker, "mfc": face}
        rows = rows[rows["site"].abs() <= width]
        label = f"{sector.capitalize()}, $J = {rows['J'].iloc[0]:g}$"
        ax.plot(rows["site"], rows["Delta_j"], ms=4.2, lw=1.2, label=label, **style)
        side = rows[rows["site"] >= 0]
        small.plot(side["site"], side["chi_j"], ms=2.8, lw=0.9, **style)
    ax.set(xlabel="Site $j$", ylabel=r"$\Delta_j$")
    ax.legend(loc="upper right")


# --- Ground states ---


def level_crossings(load: Load) -> Figure:
    """Fig. 1(d, e)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), layout="constrained")
    chain, square = load("fig1_1d_ysr"), load("fig1_2d_ysr")
    level_crossing(axes[0], chain, load("fig1_1d_jc"), f"(d) Chain, $N = {chain['N'].iloc[0]}$")
    size = square["size"].iloc[0]
    level_crossing(axes[1], square, load("fig1_2d_jc"), rf"(e) Square lattice, ${size} \times {size}$")
    return fig


def ground_states(load: Load) -> Figure:
    """Fig. 2."""
    layout = [["a", [["b1", "b2"], ["b3", "b4"]]], ["c", "d"]]
    fig, axes = plt.subplot_mosaic(layout, figsize=(10.5, 7.6), layout="constrained")
    profile, maps, against_J, against_U = map(load, ("fig2_a_profile", "fig2_b_maps", "fig2_2d_Jscan", "fig2_2d_Uscan"))
    near_impurity(axes["a"], profile, 9, (0.14, 0.13, 0.34, 0.34))
    axes["a"].set(title=f"(a) Chain, $N = {profile['N'].iloc[0]}$, $U = 2$", ylim=(-0.5, 0.5))
    near = abs(maps["x"]) <= 3
    for ax, name, sector, limits, cmap in (
        (axes["b1"], "pairing", 0, (0.32, 0.38), "Blues_r"),
        (axes["b2"], "pairing", 1, (-0.06, 0.38), "Blues_r"),
        (axes["b3"], "chi", 0, (-0.11, 0.11), "seismic"),
        (axes["b4"], "chi", 1, (-0.52, 0.02), "Blues_r"),
    ):
        image(ax, maps[name][sector][np.ix_(near, near)], (-3.5, 3.5) * 2, limits, "", cmap, origin="lower")
        symbol = {"pairing": r"\Delta", "chi": r"\chi"}[name]
        state = f"{('doublet', 'singlet')[sector]}, $J = {maps['J'][sector]:g}$"
        ax.set(title=rf"(b) ${symbol}_\mathbf{{j}}$, {state}", xticks=(-2, 0, 2), yticks=(-2, 0, 2))
    size = against_J["size"].iloc[0]
    order_parameters(axes["c"], against_J, "J", (0.62, 0.42, 0.35, 0.4), rf"(c) ${size} \times {size}$, $U = 2$")
    size = against_U["size"].iloc[0]
    order_parameters(axes["d"], against_U, "U", (0.6, 0.3, 0.37, 0.4), rf"(d) ${size} \times {size}$, $J = 3$")
    return fig


def junction_ground_states(load: Load) -> Figure:
    """Fig. 5."""
    fig, axes = plt.subplots(2, 1, figsize=(4.9, 6.2), layout="constrained", height_ratios=(0.8, 1.2))
    crossings, profile = load("fig5_2l_jc").sort_values("U"), load("fig5_b_profile")
    axes[0].plot(crossings["U"], crossings["J_c"], "-o", color=BLUE, ms=3.8)
    title = rf"(a) Phase boundary, $N = 2 \times {crossings['L_lead'].iloc[0]}$"
    axes[0].set(xlabel="$U$", ylabel="$J_c$", title=title)
    near_impurity(axes[1], profile, 10, (0.13, 0.13, 0.34, 0.34))
    title = rf"(b) Junction, $N = 2 \times {profile['N'].iloc[0] // 2}$, $U = 2$"
    axes[1].set(ylim=(-0.55, 0.7), title=title)
    return fig


def scales(load: Load) -> Figure:
    """Fig. A1."""
    fig, axes = plt.subplot_mosaic("acd\nbcd", figsize=(11.4, 3.85), layout="constrained", width_ratios=(3, 4, 4))
    temperatures, gaps = load("fig11_a_TK"), load("fig11_b_gap")
    for geom, color in (("1D", BLUE), ("2D", RUST), ("2leads", GOLD)):
        rows = temperatures[temperatures["geom"] == geom]
        axes["a"].plot(rows["J_K"], rows["T_K"], "-o", color=color, ms=3.0, label=geom.replace("2leads", "Two leads"))
        rows = gaps[gaps["geom"] == geom]
        axes["b"].plot(rows["U"], rows["Delta"], "-o", color=color, ms=3.0)
    axes["a"].set(xlabel="$J_K$", ylabel="$T_K$", title="(a) Kondo temperature")
    axes["a"].legend(loc="upper left")
    axes["b"].set(xlabel="$U$", ylabel=r"$\Delta$", title="(b) Pairing of the bath")
    against_J, against_U = load("fig11_c_1dJ"), load("fig11_d_1dU")
    N = against_J["N"].iloc[0]
    order_parameters(axes["c"], against_J, "J", (0.17, 0.2, 0.36, 0.4), f"(c) Chain, $N = {N}$, $U = 2.4$")
    order_parameters(axes["d"], against_U, "U", (0.57, 0.3, 0.4, 0.4), f"(d) Chain, $N = {N}$, $J = 2.2$")
    return fig


# --- Quenches of the square lattice ---


def quench(data: dict[str, np.ndarray], U: float, J: float) -> dict[str, np.ndarray]:
    """Observables of one quench at the times at which they are known: some of the stored quenches end earlier."""
    run = np.flatnonzero((data["U"] == U) & (data["J"] == J))[0]
    known = np.isfinite(data["sum_chi"][run])
    return {"t": data["t"][known]} | {name: data[name][run, known] for name in ("sum_chi", "magnetization", "pairing")}


def square_quench(load: Load) -> Figure:
    """Fig. 3."""
    data, decay = load("fig3_12_2d_quench"), load("fig3_c_decay")
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6), layout="constrained")
    size = data["x"].size
    for J, color in zip((1, 2, 3, 4), shades("Blues", 4)):
        run = quench(data, 2.0, J)
        axes[0].plot(run["t"], run["sum_chi"], "-o", color=color, ms=2.4, lw=1.2, label=f"$J = {J}$")
    axes[0].axhline(-0.75, **GUIDE)
    axes[0].set(xlabel="Time $t$", ylabel=r"$\Sigma_\chi$", ylim=(-0.8, 0.02))
    axes[0].set_title(rf"(a) ${size} \times {size}$, $U = 2$")
    axes[0].legend(loc="center right", ncols=2)

    run = quench(data, 1.6, 4)
    t, magnetization = run["t"], run["magnetization"]
    # Before the pulse returns from the edge
    k = np.argmin(abs(t - (8.0 if size >= 35 else 5.6)))
    extent = (-size / 2, size / 2) * 2
    image(axes[1], magnetization[k][data["orbit_of_site"]], extent, (-0.008, 0.008), r"$m_\mathbf{j}$", origin="lower")
    axes[1].set(xlabel="$j_x$", ylabel="$j_y$", title=f"(b) $U = 1.6$, $J = 4$, $t = {t[k]:.1f}$")
    diagonal_map(axes[2], t, magnetization[:, data["diagonal"]], (-0.03, 0.03), r"$m_\mathbf{j}$", "seismic")
    axes[2].set_title("(c) $U = 1.6$, $J = 4$")
    small = inset(axes[2], (0.16, 0.65, 0.4, 0.32), xlabel="$U$", ylabel=r"$\gamma$")
    small.plot(decay["U"], decay["gamma"], "--o", color=BLUE, ms=3.0, lw=1.0, label="separate windows")
    small.plot(decay["U"], decay["gamma_common"], ":s", color=RUST, mfc="white", ms=2.8, lw=1.0, label=r"$t \leq 5$")
    small.set_ylim(0.0, 3.4)
    small.legend(loc="upper left", fontsize=6)
    return fig


def square_quench_details(load: Load) -> Figure:
    """Fig. A2."""
    data, decay = load("fig3_12_2d_quench"), load("fig3_c_decay").set_index("U")
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.5), layout="constrained")
    diagonal, size = data["diagonal"], data["x"].size
    for U, color in zip((1.6, 2.4, 3.2), shades("Blues", 3)):
        run, fit = quench(data, U, 4), decay.loc[U]
        fitted = (run["t"] >= fit["t_min"] - 1e-9) & (run["t"] <= fit["t_max"] + 1e-9)
        t, peak = run["t"][fitted], run["magnetization"][fitted][:, diagonal[1:]].max(axis=1)
        axes[0].semilogy(t, peak, "o", color=color, ms=3.2, label=rf"$U = {U:g}$, $\gamma = {fit['gamma']:.2f}$")
        axes[0].semilogy(t, fit["m_0"] * np.exp(-fit["gamma"] * t), color=color)
    axes[0].set(xlabel="Time $t$", ylabel=r"Largest $m_\mathbf{j}$ on the diagonal")
    axes[0].set_title(rf"(a) ${size} \times {size}$, $J = 4$")
    axes[0].legend(loc="upper right")
    for ax, letter, U, limits in ((axes[1], "b", 0.8, (-0.005, 0.08)), (axes[2], "c", 1.6, (-0.05, 0.3))):
        run = quench(data, U, 4)
        diagonal_map(ax, run["t"], run["pairing"][:, diagonal], limits, r"$\Delta_\mathbf{j}$", "Blues")
        ax.set_title(f"({letter}) $U = {U:g}$, $J = 4$")
    return fig


# --- Junctions with a bias ---


def before_reflection(t: np.ndarray, leads: int) -> np.ndarray:
    """Times before the current that the ends of the leads reflect is back, shortly after `t = L_lead`."""
    return t <= 1.15 * leads


def charge_peak(t: np.ndarray, current: np.ndarray, leads: int) -> int:
    """Index of the largest current in regime II, which follows its first oscillations."""
    return np.argmax(np.where((t >= 35.0) & before_reflection(t, leads), current, -math.inf))


def regimes(load: Load) -> Figure:
    """Fig. 4(c)."""
    data = load("fig4c_regimes")
    t, last = data["t"], 88.0
    fig, ax = plt.subplots(figsize=(5.8, 4.1), layout="constrained")
    runs = zip(("I", "II", "III", "IV"), data["J"], data["L_lead"], data["current"], (BLUE, RUST, GOLD, PLUM))
    for name, J, leads, current, color in runs:
        shown = before_reflection(t, leads)
        size = "" if leads == data["L_lead"][0] else rf", $N = 2 \times {leads}$"
        ax.plot(t[shown], current[shown], color=color, lw=1.2, label=f"{name}, $J = {J:g}${size}")
        if name == "II":
            peak = charge_peak(t, current, leads)
            arrow = {"arrowstyle": "->", "color": INK}
            place = {"xytext": (0, 30), "textcoords": "offset points", "ha": "center", "arrowprops": arrow}
            ax.annotate(f"$t = {t[peak]:.1f}$", (t[peak], current[peak]), **place)
        if name == "IV" and t[shown][-1] < last:
            window = t[shown & (t >= 0.5 * leads)]
            mean = current[np.isin(t, window)].mean()
            label = rf"IV, mean for ${window[0]:.0f} \leq t \leq {window[-1]:.0f}$"
            ax.plot((window[-1], last), (mean, mean), "--", color=color, lw=1.0, label=label)
    title = rf"(c) $U = 2$, $V = 0.6$, $N = 2 \times {data['L_lead'][0]}$"
    ax.set(xlim=(0.0, last), ylim=(-0.035, 0.34), xlabel="Time $t$", ylabel="Current $I$", title=title)
    ax.legend(loc="upper right", ncols=2)
    return fig


def ac_josephson(load: Load) -> Figure:
    """Fig. 6."""
    fig, axes = plt.subplot_mosaic("aaabbb\nccddee", figsize=(10.4, 6.9), layout="constrained")
    data, density = load("fig6_a_traces"), load("fig6_e_density")
    against_V, against_J, onset = map(load, ("fig6_b_Vscan", "fig6_c_Jscan", "fig6_d_Vth"))
    for J, V, current, color in zip(data["J"], data["V"], data["current"], (BLUE, RUST, GOLD)):
        axes["a"].plot(data["t"], 1e3 * current, color=color, label=f"$J = {J:g}$, $V = {V:g}$")
    title = rf"(a) $U = 2$, $N = 2 \times {data['L_lead'][0]}$"
    axes["a"].set(xlabel="Time $t$", ylabel=r"$10^3\, I$", ylim=(-5.6, 4.4), title=title)
    axes["a"].legend(loc="lower right", ncols=3)

    V = against_V["V"]
    two_scales(axes["b"], V, against_V["omega"], 1e3 * against_V["I_DC"], (r"$\omega$", r"$10^3\, I_\mathrm{DC}$"))
    axes["b"].plot((0.0, V.max()), (0.0, 2.0 * V.max()), color=BLUE, lw=1.0, label=r"$\omega = 2V$")
    axes["b"].set(xlabel="Bias $V$", title="(b) $U = 2$, $J = 0.1$")
    axes["b"].legend(loc="upper left")

    J_squared, amplitude = against_J["J"] ** 2, 1e2 * against_J["I_AC"]
    line = np.array([0.0, J_squared.max()])
    axes["c"].plot(J_squared, amplitude, "o", color=BLUE, ms=4.0)
    axes["c"].plot(line, np.polyval(np.polyfit(J_squared, amplitude, 1), line), color=BLUE, lw=1.0)
    axes["c"].set(xlabel="$J^2$", ylabel=r"$10^2\, I_\mathrm{AC}$", title="(c) $U = 2$, $V = 0.2$")

    axes["d"].plot(onset["U"], onset["V_th"], "--o", color=BLUE, ms=3.8, label=r"$V_\mathrm{th}$")
    axes["d"].plot(onset["U"], onset["two_Delta"], "--s", color=RUST, ms=3.8, label=r"$2 \Delta$")
    axes["d"].set(xlabel="$U$", ylabel="Bias $V$", title=r"(d) Onset of $I_\mathrm{DC}$, $J = 0.1$")
    axes["d"].legend(loc="upper left")
    junction_map(axes["e"], density["t"], density["density"] - 1.0, (-0.01, 0.01), r"$\langle n_j \rangle - 1$")
    axes["e"].set_title(f"(e) $J = {density['J']:g}$, $V = {density['V']:g}$")
    return fig


def couplings(data: dict[str, np.ndarray]) -> str:
    return rf"$U = {data['U']:g}$, $J = {data['J']:g}$, $V = {data['V']:g}$, $N = 2 \times {data['L_lead']}$"


def junction_maps(axes: dict[str, Axes], letters: str, data: dict, charge: float, correlation: float) -> None:
    """Density, pairing, correlations and magnetization against time in the panels with these letters."""
    t = data["t"]
    density, pairing, chi, magnetization = (axes[letter] for letter in letters)
    junction_map(density, t, data["density"] - 1.0, (-charge, charge), r"$\langle n_j \rangle - 1$")
    junction_map(pairing, t, abs(data["pairing"]), (0.0, 0.55), r"$|\Delta_j|$", "Blues")
    # The stored correlations have times of their own.
    junction_map(chi, data.get("t_chi", t), data["chi"], (correlation, 0.01), r"$\chi_j$", "viridis", width=48)
    junction_map(magnetization, t, data["magnetization"], (-0.03, 0.03), "$m_j$", width=48)
    for letter in letters:
        axes[letter].set(xlim=(0.0, min(88.0, t[-1])), title=f"({letter})")


def charge_order(load: Load) -> Figure:
    """Fig. 7."""
    data = load("fig7_reg2")
    fig, axes = plt.subplot_mosaic("ab\nab\ncd\nce", figsize=(10.6, 7.4), layout="constrained")
    junction_maps(axes, "bcde", data, 0.5, -0.15)
    t, right = data["t"], np.flatnonzero(data["site"] == 1)[0]
    peak = t[charge_peak(t, data["current"], data["L_lead"])]
    for label, times, values, color in (
        (r"$|\Delta_1|$", t, abs(data["pairing"][:, right]), BLUE),
        ("$I$", t, data["current"], RUST),
        (r"$|\chi_1|$", data.get("t_chi", t), abs(data["chi"][:, right]), GOLD),
        (r"$|\langle n_1 \rangle - 1|$", t, abs(data["density"][:, right] - 1.0), PLUM),
    ):
        axes["a"].plot(times, values / abs(values).max(), color=color, label=label)
    for ax in axes.values():
        ax.axvline(peak, **GUIDE)
    axes["a"].set(xlim=axes["b"].get_xlim(), ylim=(-0.35, 1.2), xlabel="Time $t$", ylabel="Value / maximum")
    axes["a"].set_title(f"(a) {couplings(data)}")
    axes["a"].legend(loc="lower center", ncols=4)
    return fig


def oscillations(load: Load) -> Figure:
    """Fig. 8."""
    data = load("fig8_reg3")
    fig, axes = plt.subplot_mosaic("abc\nabd", figsize=(12.0, 3.8), layout="constrained")
    junction_maps(axes, "abcd", data, 0.4, -0.2)
    axes["a"].set_title(f"(a) {couplings(data)}")
    return fig


def dc_transport(load: Load) -> Figure:
    """Fig. 9."""
    data, conductance, small_bias = map(load, ("fig9_a_traces", "fig9_b_GV", "fig9_c_GU"))
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    for U, name in ((0.0, "Blues"), (2.0, "Reds")):
        runs = np.flatnonzero(data["U"] == U)
        for run, color in zip(runs, shades(name, runs.size)):
            label = f"$U = {U:g}$, $V = {data['V'][run]:g}$"
            axes[0].plot(data["t"], data["current"][run], color=color, label=label)
    axes[0].set(xlabel="Time $t$", ylabel="Current $I$", title="(a) $J = 2$", ylim=(0.0, 0.6))
    axes[0].legend(loc="upper right", ncols=2)

    deviation = inset(axes[1], (0.2, 0.13, 0.4, 0.38), xlabel="$V$", ylabel="$2 - G$", xscale="log", yscale="log")
    for (U, J), rows in conductance.groupby(["U", "J"]):
        style = {"color": BLUE if U == 0 else RUST, **({"ls": "--", "marker": "s"} if J == 2 else {"marker": "o"})}
        axes[1].plot(rows["V"], rows["G"], mfc="white", ms=3.6, label=f"$U = {U:g}$, $J = {J:g}$", **style)
        if U == 0:
            rows = rows[rows["V"].between(0.2, 1.6)]
            deviation.plot(rows["V"], 2.0 - rows["G"], mfc="white", ms=2.6, lw=1.0, **style)
    deviation.set_xticks((0.2, 0.4, 0.8, 1.6), ("0.2", "0.4", "0.8", "1.6"))
    deviation.xaxis.set_minor_formatter(NullFormatter())
    axes[1].set(xlabel="Bias $V$", ylabel="$G$ ($e^2 / h$)", ylim=(0.2, 2.8), title="(b) Stationary conductance")
    axes[1].legend(loc="upper right", ncols=2)

    for column, color, label in (
        ("G_hubbard", BLUE, "Whole interaction"),
        ("G_bcs", RUST, "Pairing term alone"),
        ("G_corrected", GOLD, r"Bias $V + U \delta n$"),
    ):
        axes[2].plot(small_bias["U"], small_bias[column], "-o", color=color, label=label, **OPEN)
    axes[2].set(xlabel="$U$", ylabel="$G$ ($e^2 / h$)", ylim=(1.5, 3.0), title="(c) $J = 2.5$, $V = 0.01$")
    axes[2].legend(loc="center right")
    for ax in axes[1:]:
        ax.axhline(2.0, **GUIDE)
    return fig


def phases(load: Load) -> Figure:
    """Fig. 10."""
    data, scan = load("fig10_ab"), load("fig10_c_Jscan")
    fig, axes = plt.subplots(3, 1, figsize=(5.1, 7.2), layout="constrained", height_ratios=(1.0, 1.0, 1.3))
    t, near = data["t"], abs(data["site"]) <= 20
    contacts = abs(data["site"][near]) == 1
    # Longer leads allow a later last time, before the reflections arrive.
    for time, color, marker in zip((3.6, 7.2, 28.0 if data["L_lead"] <= 40 else t[-1]), shades("Greens", 3), "xos"):
        k = np.argmin(abs(t - time))
        pairing = data["pairing"][k, near]
        phase = np.unwrap(np.angle(pairing)) / math.pi
        style = {"color": color, "marker": marker, "mfc": "none", "ms": 3.5, "lw": 0.9, "label": f"$t = {t[k]:.1f}$"}
        axes[0].plot(data["site"][near], phase - phase[contacts].mean(), **style)
        axes[1].plot(data["site"][near], abs(pairing), **style)
    axes[0].set(ylabel=r"$\phi_j / \pi$", ylim=(-0.55, 0.55), title=f"(a) {couplings(data)}")
    axes[1].set(xlabel="Site $j$", ylabel=r"$|\Delta_j|$", ylim=(0.0, 0.45), title="(b)")
    axes[0].legend(loc="upper right", ncols=3)
    two_scales(axes[2], scan["J"], scan["I_AC"], scan["I_DC"], (r"$I_\mathrm{AC}$", r"$I_\mathrm{DC}$"), "-o")
    crossing = load("fig5_2l_jc").set_index("U").loc[2.0, "J_c"]
    axes[2].axvline(crossing, **GUIDE)
    for name, J in (("Doublet", 0.4), ("Singlet", 1.2)):
        axes[2].text(J, 0.8, name, transform=axes[2].get_xaxis_transform(), ha="center", fontsize=8)
    axes[2].set(xlabel="$J$", title="(c) $U = 2$, $V = 0.2$")
    return fig


def bias_scan(load: Load) -> Figure:
    """Fig. A3."""
    data = load("fig13_bias_scan")
    fig, ax = plt.subplots(figsize=(5.5, 4.2), layout="constrained")
    ax.axhline(0.0, **GUIDE)
    for regime, V, current, color in zip(("I", "II", "III"), data["V"], data["current"], (BLUE, RUST, GOLD)):
        ax.plot(data["t"], current, color=color, label=f"{regime}, $V = {V:g}$")
    title = rf"$U = 2$, $J = {data['J'][0]:g}$, $N = 2 \times {data['L_lead'][0]}$"
    ax.set(xlabel="Time $t$", ylabel="Current $I$", title=title)
    ax.set_xlim(0.0, data["t"][-1])
    ax.legend(loc="upper right", ncols=3)
    return fig


def preparations(load: Load) -> Figure:
    """Junctions that start as disconnected leads (`arXiv:1802.03861`) or in equilibrium (`arXiv:2501.05562`)."""
    table, data, front = map(load, ("preparations", "preparations_currents", "preparations_front"))
    fig, axes = plt.subplot_mosaic("aabc\ndeff", figsize=(12.4, 7.0), layout="constrained")
    t, labels = front["t"], (r"$2 \pi I$", r"$\langle \sigma^z_\mathrm{imp} \rangle$")
    twin = two_scales(axes["a"], t, 2.0 * math.pi * front["current"], front["impurity_mz"], labels, "-")
    axes["a"].axhline(2.0 * front["V"], **GUIDE)
    axes["a"].axvline(front["L_lead"], **GUIDE)
    axes["a"].set(xlabel="Time $t$", title=f"(a) {couplings(front)}", ylim=(-2.2, 2.2))
    twin.set_ylim(-1.1, 1.1)
    junction_map(axes["b"], t, front["density"] - 1.0, (-0.2, 0.2), r"$\langle n_j \rangle - 1$")
    junction_map(axes["c"], t, front["chi_z"], (-0.005, 0.005), r"$\chi^z_j$")
    axes["b"].set_title("(b)")
    axes["c"].set_title("(c)")

    starts = {0.0: ("disconnected", BLUE, "--"), 2.0: ("equilibrium", RUST, "-")}
    for letter, U in (("d", 0.0), ("e", 2.0)):
        for J_initial, (start, color, _) in starts.items():
            rows = table[(table["U"] == U) & (table["J"] == 2.0) & (table["J_initial"] == J_initial)]
            axes[letter].plot(rows["V"], rows["G"], "-o", color=color, ms=3.4, label=rf"$2 \pi I / V$, {start}")
            label = rf"$2 \pi\, dI / dV$, {start}"
            axes[letter].plot(rows["V"], rows["dI_dV"], "--^", color=color, mfc="white", ms=3.4, label=label)
        axes[letter].axhline(2.0, **GUIDE)
        axes[letter].set(xlabel="Bias $V$", ylabel="Conductance ($e^2 / h$)", ylim=(0.0, 3.6))
        axes[letter].set_title(f"({letter}) $U = {U:g}$, $J = 2$")
        axes[letter].legend(loc="upper right")
    axes["e"].axvline(load("fig6_d_Vth").set_index("U").loc[2.0, "two_Delta"], **GUIDE)

    ax, t = axes["f"], data["t"]
    small = inset(ax, (0.62, 0.62, 0.36, 0.34), xlabel=r"$\omega / 2V$", ylabel="Spectrum")
    for U, J_initial, J, V, current in zip(*(data[name] for name in ("U", "J_initial", "J", "V", "current"))):
        if V != 0.6 or (U == 0.0 and J_initial == 0.0):
            continue
        start, _, line = starts.get(J_initial, starts[2.0])
        color = GRAY if U == 0.0 else {0.25: BLUE, 0.65: RUST}.get(J, PLUM)
        factor, scaled = (10.0, r", $\times 10$") if J == 0.25 else (1.0, "")
        ax.plot(t, factor * current, line, color=color, lw=1.15, label=f"$U = {U:g}$, $J = {J:g}$, {start}{scaled}")
        if J < 1.0:
            omega, amplitude = spectra.hann_amplitude(current[t >= 2.0], t[1] - t[0], n_fft=4096)
            small.plot(omega / (2.0 * V), amplitude / amplitude.max(), color=color, lw=1.0)
    small.set_xlim(0.0, 2.5)
    small.axvline(1.0, **GUIDE)
    ax.set(xlabel="Time $t$", ylabel="Current $I$", ylim=(-0.12, 0.75), title="(f) $V = 0.6$")
    ax.legend(loc="upper left")
    return fig


FIGURES = {
    "fig_2501_1_ysr": level_crossings,
    "fig_2501_2_order": ground_states,
    "fig_2501_3_2d_quench": square_quench,
    "fig_2501_4_regimes": regimes,
    "fig_2501_5_twolead": junction_ground_states,
    "fig_2501_6_ac_josephson": ac_josephson,
    "fig_2501_7_reg2_cdw": charge_order,
    "fig_2501_8_reg3_osc": oscillations,
    "fig_2501_9_reg4_dc": dc_transport,
    "fig_2501_10_reg4_ac": phases,
    "fig_2501_11_app_scales": scales,
    "fig_2501_12_app_2d_quench": square_quench_details,
    "fig_2501_13_app_bias_scan": bias_scan,
    "fig6_two_lead_transport": preparations,
}


def draw(folder: Path) -> Iterator[tuple[str, Figure]]:
    """Name and picture of every figure."""

    def load(name: str) -> pd.DataFrame | dict[str, np.ndarray]:
        table = folder / f"{name}.csv"
        return pd.read_csv(table) if table.exists() else read_arrays(folder / f"{name}.nc", as_dict=True)

    for name, figure in FIGURES.items():
        yield name, figure(load)
