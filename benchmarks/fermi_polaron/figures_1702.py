r"""Figures of `arXiv:1702.08587v2` with the panels of the paper, and the fits that they show.

`FIGURES` names the function that draws a figure and the data files that this function takes. Figs. 3, 9, 14 and 16
follow from the scattering phase shift alone and need no data.
"""

import math
from collections.abc import Callable
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure

from gaussianx import plotting
from gaussianx.models.fermi_polaron import heavy_fda as fp
from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST, TEAL

GUIDE = {"color": GRAY, "lw": 0.8, "ls": "--"}
SOLID, DASHED, DOTTED = {"lw": 1.8}, {"lw": 1.6, "ls": "--"}, {"lw": 1.6, "ls": ":"}

INTERACTION, INITIAL = r"$1 / (k_F a)$", r"$1 / (k_F a_i)$"
RANGE = "$k_F r^*$"
TEMPERATURE = r"$T / T_F$"
FREQUENCY = r"$\omega / \epsilon_F$"
SPECTRUM = r"$A(\omega)$"
TIME = r"$t\, \epsilon_F$"
OVERLAP = "$|S(t)|$"
RATE = r"$\gamma / \epsilon_F$"
REGIMES = ("attractive", "mixed", "repulsive")


def at(label: str, value: float) -> str:
    """`label` with a value, in one formula."""
    return f"{label[:-1]} = {value:g}$"


# --- Rates, and fits to an overlap S(t), which carries its settings as coordinates ---


def rates(inv_a: np.ndarray, r_star: float, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leading and subleading rate of the Toeplitz determinant along `inv_a` or `T`."""
    results = [fp.toeplitz_rates(*map(float, point)) for point in np.broadcast(inv_a, r_star, T)]
    return np.array([x.gamma_leading for x in results]), np.array([x.gamma_subleading for x in results])


def settings(S: xr.DataArray) -> tuple[float, float, float]:
    """Interaction 1 / (k_F a), range k_F r* and temperature of an overlap."""
    return float(S["inv_a"]), float(S["r_star"]), float(S["T"])


def exponent(inv_a: float, r_star: float, n: int = 0) -> float:
    r"""Exponent $(\delta_F / \pi - n)^2$ of a branch, which also gives its rate $\pi T (\delta_F / \pi - n)^2$."""
    return (float(fp.scattering_phase_shift(1.0, inv_a, r_star)) / math.pi - n) ** 2


def exponential_fit(S: xr.DataArray, first: float, last: float) -> tuple[float, float]:
    r"""Rate and amplitude of $C e^{-\gamma t}$, fitted to $|S(t)|$ between two times."""
    shown = abs(S.sel(t=slice(first, last)))
    slope, offset = np.polyfit(shown["t"], np.log(shown), 1)
    return -float(slope), math.exp(offset)


def branches(t: np.ndarray, inv_a: float, r_star: float, T: float) -> np.ndarray:
    r"""Branches of the overlap at long times in the columns: A and B, or A1, B1 and B2 for $a > 0$.

    The part of the Fermi surface tends to $e^{-\gamma t - i\omega t}$, so that a fit gives the thermal weight
    $\tilde{C}$. The factor 4 of the bottom of the band only brings the weights to the scale of Fig. 11(e), so that
    their dependence on the temperature can be compared and not their size.
    """
    delta, energy = float(fp.scattering_phase_shift(1.0, inv_a, r_star)), fp.fumi_energy(inv_a, r_star)

    def surface(n: int) -> np.ndarray:
        branch = fp.bosonization_fs_branch(t, delta, energy, T, n_shift=n)
        return branch / (2.0 * math.pi * T) ** exponent(inv_a, r_star, n)

    bottom = 4.0 * fp.bosonization_fb_integral(t, inv_a, r_star)
    if inv_a < 0.0:
        return np.stack([surface(0), surface(1) * bottom], axis=1)
    bound = np.exp(-1j * fp.bound_state_energy(inv_a, r_star) * t)
    return np.stack([surface(-1) * bound, surface(0), surface(0) * bound * bottom], axis=1)


def branch_weights(S: xr.DataArray, first: float, last: float) -> np.ndarray:
    """Weights of the `branches` from a least-squares fit between two times."""
    shown = S.sel(t=slice(first, last))
    return np.linalg.lstsq(branches(shown["t"].values, *settings(S)), shown.values)[0]


def through(S: xr.DataArray, t: float, shape: Callable) -> Callable:
    """`shape` with the factor that makes it equal to |S| at the time `t`."""
    factor = np.interp(t, S["t"], abs(S)) / shape(t)
    return lambda x: factor * shape(x)


# --- Spectra ---


def regimes(ax: Axes, r_star: float, y: float, start: float = 0.0) -> None:
    """Lines between the attractive, the mixed and the repulsive regime, and their names at the height `y`.

    The lines begin at the fraction `start` of the axis.
    """
    left, right = ax.get_xlim()
    for x in (-r_star, 0.0):
        ax.axvline(x, start, **GUIDE)
    for x, name in zip((0.5 * (left - r_star), -0.5 * r_star, 0.5 * right), REGIMES):
        ax.text(x, y, name, ha="center", fontsize=8)


def phase_shifts() -> Figure:
    """Fig. 3."""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.0))
    k = np.linspace(0.0, 1.35, 600)
    panels = zip(axes, "abc", REGIMES, (-2.0, -0.01, 0.01), ((0.0, 2.3), (0.0, 2.6), (-2.1, 0.2)))
    for ax, letter, regime, inv_a, limits in panels:
        ax.plot(k, fp.scattering_phase_shift(k, inv_a), color=BLUE, label=at(RANGE, 0), **DASHED)
        ax.plot(k, fp.scattering_phase_shift(k, inv_a, 0.8), color=RUST, label=at(RANGE, 0.8), **SOLID)
        ax.plot(1.0, fp.scattering_phase_shift(1.0, inv_a, 0.8), "o", color=INK)
        resonant, label = (-math.pi / 2, r"$-\pi / 2$") if inv_a > 0.0 else (math.pi / 2, r"$\pi / 2$")
        ax.axvline(1.0, **GUIDE)
        ax.axhline(resonant, **GUIDE)
        ax.set_xticks([1.0], ["$k_F$"])
        ax.set_yticks([0.0, resonant], ["0", label])
        ax.set(xlim=(0, 1.35), ylim=limits, xlabel="$k$", ylabel=r"$\delta_k$", title=f"({letter}) {regime} regime")
    axes[0].legend(loc="upper left")
    return fig


def spectrum_map(data: xr.Dataset) -> Figure:
    """Fig. 4, with the thresholds from Fumi's theorem."""
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    inv_a, omega, r_star, T = data["inv_a"].values, data["omega"], float(data["r_star"][0]), float(data["T"][0])
    A = data["A"].clip(0.0)
    norm, extent = PowerNorm(0.7, 0.0, np.percentile(A, 99.5)), (inv_a[0], inv_a[-1], omega[0], omega[-1])
    options = {"origin": "lower", "aspect": "auto", "interpolation": "bilinear", "cmap": "magma_r"}
    fig.colorbar(ax.imshow(A.T, extent=extent, norm=norm, **options), ax=ax, label=SPECTRUM)
    ground = [fp.fumi_energy(x, r_star, include_bound_state=True) for x in inv_a]
    excited = [fp.fumi_energy(x, r_star) + (x <= 0.0) if x > -r_star else np.nan for x in inv_a]
    ax.plot(inv_a, ground, color=BLUE, label="Attractive polaron or molecule", **DASHED)
    ax.plot(inv_a, excited, "-.", color=TEAL, label="Bottom of the band or repulsive polaron")
    ax.set(xlim=extent[:2], ylim=extent[2:], xlabel=INTERACTION, ylabel=FREQUENCY)
    ax.set_title(f"{at(TEMPERATURE, T)}, {at(RANGE, r_star)}")
    regimes(ax, r_star, 0.7, start=0.11)  # above the legend
    ax.legend(loc="lower left")
    return fig


def spectrum_cuts(tops: tuple[float, ...], legend: str, data: xr.Dataset) -> Figure:
    """Figs. 5 and 7. In Fig. 5(b) the published curve is that of 1 / (k_F a) = +0.1, and its caption gives -0.1."""
    fig, axes = plt.subplots(3, 1, figsize=(6.2, 6.8), sharex=True)
    for ax, letter, regime, inv_a, top in zip(axes, "abc", REGIMES, (-0.91, -0.1, 1.0), tops):
        for A in data["A"]:
            label = at(TEMPERATURE, A["T"])
            if A["S_0"] < 0.999:
                label += f", $S(0) = {A['S_0']:.2f}$"
            if A["inv_a"] == inv_a:
                cold = A["T"] < 0.1
                ax.plot(data["omega"], A, color=BLUE if cold else RUST, label=label, **(DASHED if cold else SOLID))
            elif A["inv_a"] == -inv_a:
                ax.plot(data["omega"], A, color=INK, label=f"{label}, {at(INTERACTION, A['inv_a'])}", **DOTTED)
        ax.axvline(0.0, **GUIDE)
        ax.set(xlim=data["omega"][[0, -1]], ylim=(-0.02 * top, top), ylabel=SPECTRUM)
        ax.set_title(f"({letter}) {regime} regime, {at(INTERACTION, inv_a)}")
        ax.legend(loc=legend)
    axes[-1].set_xlabel(FREQUENCY)
    return fig


def mixed_spectra(data: xr.Dataset) -> Figure:
    """Fig. 18. The interaction changes from 1 / (k_F a_i) to 0.05."""
    fig, axes = plt.subplots(4, 1, figsize=(6.2, 6.8), sharex=True)
    free, *interacting = data["A"]
    axes[0].plot(data["omega"], free, color=BLUE, label="Without initial interaction", **DASHED)
    for ax, letter, A in zip(axes, "abcd", interacting):
        ax.plot(data["omega"], A, color=RUST, label=at(INITIAL, A["inv_a_init"]), **SOLID)
        ax.set(xlim=data["omega"][[0, -1]], ylim=(-0.2, 10.2), ylabel=SPECTRUM, title=f"({letter})")
        ax.legend(loc="upper left" if letter == "d" else "upper right")
    axes[-1].set_xlabel(FREQUENCY)
    return fig


def spectrum_tail(table: pd.DataFrame) -> Figure:
    """Fig. 19, from 1 / (k_F a_i) = -0.5 to 1 / (k_F a) = -4 with contact interactions."""
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.loglog(table["omega"], table["A"].clip(lower=1e-8), color=BLUE, label="Exact", **SOLID)
    omega = np.geomspace(0.45, 200.0, 200)
    law, crossover = fp.tan_ope_rf_tail(omega, -0.5, -4.0), 16.0  # 1 / (k_F a)^2
    ax.loglog(omega, law, color=RUST, label="Contact, Eq. (44)", **DASHED)
    ax.loglog(omega, law * (1.0 + omega / crossover), color=INK, label=r"$\omega^{-3/2}$", **DOTTED)
    high = omega > 1.4
    ax.loglog(omega[high], (law * (1.0 + crossover / omega))[high], "-.", color=TEAL, label=r"$\omega^{-5/2}$")
    ax.axvline(crossover, **GUIDE)
    ax.set(xlim=(0.45, 200), ylim=(5e-6, 1.8), xlabel=FREQUENCY, ylabel=SPECTRUM)
    ax.legend(loc="upper right")
    small = plotting.inset(ax, (0.11, 0.13, 0.38, 0.38), xlim=(-1, 2), ylim=(-0.4, 15.5))
    small.plot(table["omega"], table["A"], color=BLUE, lw=1.2)
    return fig


# --- Overlaps against time ---


def decoherence(data: xr.Dataset) -> Figure:
    r"""Fig. 8. The lines have the slopes of the theory, $t^{-\alpha}$, $t^{-3\alpha}$ and $e^{-\gamma t}$."""
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    inv_a, r_star, T = settings(data["S"][0])
    alpha, rate = exponent(inv_a, r_star), fp.toeplitz_rates(inv_a, r_star, T).gamma_leading
    curves = (
        ("Ramsey", RUST, alpha, 30.0, (2.0, 85.0), 15.0),
        ("Spin echo", TEAL, 3.0 * alpha, 50.0, (3.0, 150.0), 50.0),
    )
    for S, (name, color, power, fixed, (first, last), start) in zip(data["S"], curves):
        ax.semilogy(data["t"], abs(S), color=color, label=name, **SOLID)
        t = np.linspace(first, last, 200)
        ax.semilogy(t, through(S, fixed, lambda x: x**-power)(t), color=GRAY, **DASHED)
        t = np.array([start, 250.0])
        ax.semilogy(t, through(S, 180.0, lambda x: np.exp(-rate * x))(t), color=INK, **DOTTED)
    ax.plot([], [], color=GRAY, label=r"$t^{-\alpha}$ and $t^{-3\alpha}$", **DASHED)
    ax.plot([], [], color=INK, label=r"$e^{-\gamma t}$", **DOTTED)
    ax.axvline(1.0 / T, **GUIDE)
    ax.text(45.0, 0.013, "quantum dominated", ha="center")
    ax.text(165.0, 0.013, "thermally dominated", ha="center")
    ax.set(xlim=(0, 250), ylim=(0.01, 1.05), xlabel=TIME, ylabel=OVERLAP)
    ax.legend(loc="upper right")
    return fig


def crossover(times: tuple[float, float], last: float, bottom: float, data: xr.Dataset) -> Figure:
    """Figs. 10 and 20: a fast decay turns into a slow one. The lines go through the overlap at `times`."""
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    S = data["S"][0]
    inv_a, r_star, T = settings(S)
    ax.semilogy(data["t"], abs(S), color=BLUE, label="Exact", **SOLID)
    lines = (("Subleading", times[0], RUST, DOTTED, last), ("Leading", times[1], INK, DASHED, float(data["t"][-1])))
    for n, (name, fixed, color, style, end) in enumerate(lines):
        rate, t = math.pi * T * exponent(inv_a, r_star, n), np.array([0.0, end])
        line = through(S, fixed, lambda x: np.exp(-rate * x))
        ax.semilogy(t, line(t), color=color, label=rf"{name}, $e^{{-\gamma_{n} t}}$", **style)
    title = f"{at(TEMPERATURE, T)}, {at(INTERACTION, inv_a)}, {at(RANGE, r_star)}"
    ax.set(xlim=(0, data["t"][-1]), ylim=(bottom, 2), xlabel=TIME, ylabel=OVERLAP, title=title)
    ax.legend(loc="upper right")
    return fig


def bosonization(data: xr.Dataset, table: pd.DataFrame) -> Figure:
    """Fig. 11. The caption gives 1 / (k_F a) = 2 for panel (c), and the published curve is that of k_F a = 2."""
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 5.6))
    for ax, letter, regime, S in zip(axes[0], "abc", REGIMES, data["S"]):
        inv_a, r_star, T = settings(S)
        t = np.linspace(12.0, 150.0, 1000)
        fit = branches(t, inv_a, r_star, T) @ branch_weights(S, 15.0, 150.0)
        for part, name, color, marker in ((np.real, "Re", BLUE, "s"), (np.imag, "Im", RUST, "o")):
            label = rf"$\mathrm{{{name}}}\, S(t)$"
            ax.plot(S["t"][::3], part(S)[::3], marker, color=color, mfc="none", ms=3.5, label=label)
            ax.plot(t, part(fit), color=color, lw=1.2)
        ax.set(xlim=(0, 150), xlabel=TIME, title=rf"({letter}) {regime}, $({inv_a:g}, {r_star:g})$")
    axes[0, 0].set_ylabel(r"$S(t)$")
    axes[0, 0].legend(loc="lower right")

    # Interaction and range of every curve of the lower panels, its number n, and the row that the power law meets
    weights = (
        ("d", (0.25, 1.05), "attractive", (
            ("CA_d_contact", r"$\tilde{C}_A$, $(-0.1, 0)$", (-0.1, 0.0, 0), 2, INK, "o"),
            ("CA_d_two_channel", r"$\tilde{C}_A$, $(-2, 0.8)$", (-2.0, 0.8, 0), 2, RUST, "s"),
        )),
        ("e", (0.03, 3.0), "mixed", (
            ("CA_e", r"$\tilde{C}_A$", (-0.5, 0.8, 0), 4, BLUE, "o"),
            ("CB_e", r"$\tilde{C}_B$", (-0.5, 0.8, 1), 4, RUST, "s"),
        )),
        ("f", (0.015, 4.0), "repulsive", (
            ("CA1_f", r"$\tilde{C}_{A1}$", (0.1, 0.0, -1), 2, RUST, "s"),
            ("CB1_f", r"$\tilde{C}_{B1}$", (0.1, 0.0, 0), 2, INK, "o"),
            ("CB2_f", r"$\tilde{C}_{B2}$", (0.1, 0.0, 0), 2, BLUE, "^"),
        )),
    )
    T = table["T"]
    for ax, (letter, limits, regime, curves) in zip(axes[1], weights):
        for column, label, branch, row, color, marker in curves:
            ax.loglog(T, table[column], marker, color=color, ms=4.0, label=label)
            ax.loglog(T, table[column][row] * (T / T[row]) ** exponent(*branch), color=color, lw=1.2)
            if (envelope := f"{column}_envelope") in table:
                ax.loglog(T, table[envelope], marker, color=color, mfc="none", ms=5.0)
        ax.set(ylim=limits, xlabel=TEMPERATURE, ylabel="Thermal weight", title=f"({letter}) {regime}")
        ax.legend(loc="lower right" if letter != "f" else "upper left")
    return fig


def thermal_decay(data: xr.Dataset) -> Figure:
    """Fig. 12. The thermal weight is the value of the fitted exponential at t = 0."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    windows = (None, (110.0, 195.0), (20.0, 48.0), (10.0, 35.0), (10.0, 17.5))
    for S, window, color in zip(data["S"], windows, (BLUE, PLUM, TEAL, GOLD, RUST)):
        ax.semilogy(data["t"], abs(S), color=color, label=at(TEMPERATURE, S["T"]), **SOLID)
        if window:
            rate, weight = exponential_fit(S, *window)
            ax.semilogy(data["t"], weight * np.exp(-rate * data["t"]), color=INK, lw=1.0, ls="--")
            ax.plot(0.0, weight, "o", color=color, ms=6, clip_on=False, zorder=6)
    ax.axhline(0.16, **GUIDE)
    ax.text(0.8, 0.153, "mobile impurity\n(level copied\nfrom the paper)", va="top", fontsize=8)
    ax.set(xlim=(0, 50), ylim=(0.08, 1.05), xlabel=TIME, ylabel=OVERLAP)
    ax.legend(loc="upper right")
    return fig


def experiment(ramsey_and_echo: xr.Dataset, echoes: xr.Dataset) -> Figure:
    """Fig. 17, the curves of the theory for the parameters of the experiment."""
    fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(6.0, 8.6))
    inv_a, r_star, T = np.linspace(-3.5, 2.2, 121), 0.7, 0.16
    leading, subleading = rates(inv_a, r_star, T)
    top.semilogy(inv_a, leading, color=BLUE, label="Leading", **SOLID)
    shown = inv_a >= -r_star
    top.semilogy(inv_a[shown], subleading[shown], color=INK, label="Subleading", **DASHED)
    top.set(xlim=(-3.6, 2.2), ylim=(0.004, 0.9), xlabel=INTERACTION, ylabel=RATE)
    top.set_title(f"(a) {at(TEMPERATURE, T)}, {at(RANGE, r_star)}")
    regimes(top, r_star, 0.005)

    small = plotting.inset(bottom, (0.56, 0.56, 0.41, 0.39), xlim=(0, 7), ylim=(0, 1.05))
    panels = (
        (middle, "b", ramsey_and_echo, ("Ramsey", "Spin echo"), (0.004, 1.15)),
        (bottom, "c", echoes, ("Spin echo", f"Spin echo, {at(INITIAL, -3)}"), (2e-5, 1.5)),
    )
    for ax, letter, data, labels, limits in panels:
        for S, label, color, style in zip(data["S"], labels, (BLUE, TEAL), (DASHED, SOLID)):
            ax.semilogy(data["t"], abs(S), color=color, label=label, **style)
            if ax is bottom:
                small.plot(data["t"], abs(S), color=color, **style)
        inv_a, _, T = settings(data["S"][0])
        ax.set(xlim=(0, data["t"][-1]), ylim=limits, xlabel=TIME, ylabel=OVERLAP)
        ax.set_title(f"({letter}) {at(INTERACTION, inv_a)}, {at(TEMPERATURE, T)}")
    bottom.fill_between(echoes["t"], *abs(echoes["S"]), color=TEAL, alpha=0.2)
    for ax, place in ((top, "upper left"), (middle, "upper right"), (bottom, "lower left")):
        ax.legend(loc=place)
    return fig


# --- Rates ---


def decoherence_rates() -> Figure:
    """Fig. 9. The points of panel (a) have the interactions of panel (b), in pairs with the same phase shift."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 3.5))
    inv_a, T = np.linspace(-3.1, 2.1, 161), np.linspace(0.005, 0.32, 64)
    for r_star, points, style in ((0.0, (-0.72, 1.28), DASHED), (0.8, (-1.5, 0.5), SOLID)):
        label = at(RANGE, r_star)
        left.semilogy(inv_a, rates(inv_a, r_star, 0.1)[0], color=TEAL, label=label, **style)
        for x, color, marker in zip(points, (BLUE, RUST), "o*"):
            left.plot(x, rates(x, r_star, 0.1)[0], marker, color=INK, mfc="white", ms=8, zorder=6)
            right.plot(T, rates(x, r_star, T)[0], color=color, label=f"{at(INTERACTION, x)}, {label}", **style)
    left.axhline(math.pi * 0.1 / 4.0, **GUIDE)
    left.text(1.55, 0.087, r"$\pi T / 4$", ha="center")
    left.axvline(0.0, **GUIDE)
    left.set(xlim=(-3.1, 2.1), ylim=(0.0025, 0.22), xlabel=INTERACTION, ylabel=RATE)
    left.set_title(f"(a) {at(TEMPERATURE, 0.1)}")
    right.set(xlim=(0, 0.32), ylim=(0, 0.083), xlabel=TEMPERATURE, ylabel=RATE, title="(b)")
    left.legend(loc="upper left")
    right.legend(loc="upper left")
    return fig


def high_temperature(table: pd.DataFrame) -> Figure:
    """Fig. 13."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    T = np.linspace(0.005, 0.8, 80)
    for (inv_a, scan), color in zip(table.groupby("inv_kFa"), (BLUE, RUST)):
        ax.plot(scan["T_over_TF"], scan["gamma_fda"], color=color, label=at(INTERACTION, inv_a), **SOLID)
        ax.plot(T, rates(inv_a, 0.8, T)[0], color=color, **DASHED)
        ax.plot(T, math.pi * T * exponent(inv_a, 0.8), color=color, **DOTTED)
    for style, label in ((SOLID, "Fit to the overlap"), (DASHED, "Toeplitz determinant"), (DOTTED, "Bosonization")):
        ax.plot([], [], color=INK, label=label, **style)
    ax.set(xlim=(0, 0.8), ylim=(0, 0.215), xlabel=TEMPERATURE, ylabel=RATE)
    ax.legend(loc="upper left")
    return fig


def symbol_phase() -> Figure:
    """Fig. 14."""
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    energy, model = np.linspace(0.0, 1.65, 1000), (-0.5, 0.8, 0.114)
    principal = np.angle(fp.toeplitz_symbol(energy, *model))
    principal[:-1][abs(np.diff(principal)) > math.pi] = np.nan  # no line across the jump
    continued = fp.toeplitz_log_symbol_unwrapped(energy, *model).imag
    ax.axhspan(-math.pi, math.pi, color=GRAY, alpha=0.15, lw=0)
    ax.axhline(0.0, **GUIDE)
    ax.plot(energy, continued, color=INK, label="Continued from high energies", **SOLID)
    ax.plot(energy, principal, color=BLUE, label="Principal branch", **DASHED)
    ax.set(xlim=(0, 1.65), ylim=(-6.9, 4.1), xlabel=r"$E / \epsilon_F$", ylabel=r"$\mathrm{Im} \ln \sigma(E)$")
    ax.legend(loc="lower right")
    return fig


def leading_and_subleading(table: pd.DataFrame) -> Figure:
    """Fig. 15."""
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    inv_a = np.linspace(-4.0, 4.0, 161)
    leading, subleading = rates(inv_a, 0.8, 0.1)
    ax.semilogy(inv_a, leading, color=RUST, label="Leading", **SOLID)
    ax.semilogy(inv_a, subleading, color=RUST, label="Subleading", **DASHED)
    ax.semilogy(table["inv_a"], table["gamma"], "s", color=BLUE, mfc="none", ms=5, label="Fit to the overlap")
    ax.set(xlim=(-4.1, 4.1), ylim=(0.001, 1.3), xlabel=INTERACTION, ylabel=RATE)
    ax.set_title(f"{at(TEMPERATURE, 0.1)}, {at(RANGE, 0.8)}")
    regimes(ax, 0.8, 0.0013)
    ax.legend(loc="center right")
    return fig


def universal_relation() -> Figure:
    r"""Fig. 16. The axis of the paper is labeled with $\epsilon_F$ in place of its square root."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    T = np.linspace(0.002, 0.51, 80)
    ax.plot(T, np.sqrt(math.pi * T), color=INK, label=r"Bosonization, $\sqrt{\pi T}$", **SOLID)
    for inv_a, color, style in ((-1.5, BLUE, DOTTED), (-0.5, TEAL, {"ls": "-."}), (0.5, RUST, DASHED)):
        ax.plot(T, np.sqrt(rates(inv_a, 0.8, T)).sum(axis=0), color=color, label=at(INTERACTION, inv_a), **style)
    label = r"$(\sqrt{\gamma_L} + \sqrt{\gamma_{SL}}) / \sqrt{\epsilon_F}$"
    ax.set(xlim=(0, 0.51), ylim=(0, 1.38), xlabel=TEMPERATURE, ylabel=label)
    ax.legend(loc="lower right")
    return fig


FIGURES = {
    "fig03_phaseshift": (phase_shifts,),
    "fig04_inv_spec_map": (spectrum_map, "data_1702/fig4.nc"),
    "fig05_inverse_rf": (partial(spectrum_cuts, (15.0, 10.0, 3.0), "upper left"), "data_1702/fig5.nc"),
    "fig07_standard_rf": (partial(spectrum_cuts, (15.0, 8.0, 5.0), "center right"), "data_1702/fig7.nc"),
    "fig08_decoherence_rt": (decoherence, "data_1702/fig8.nc"),
    "fig09_decoherence_rates": (decoherence_rates,),
    "fig10_crossover": (partial(crossover, (80.0, 450.0), 320.0, 1e-19), "data_1702/fig10.nc"),
    "fig11_bosonization": (bosonization, "data_1702/fig11.nc", "fig11_thermal_weights.csv"),
    "fig12_thermal_weights": (thermal_decay, "data_1702/fig12.nc"),
    "fig13_high_t_comparison": (high_temperature, "fig13_high_t_decoherence.csv"),
    "fig14_toeplitz_branch": (symbol_phase,),
    "fig15_leading_subleading": (leading_and_subleading, "data_1702/fig15.csv"),
    "fig16_universal_scaling": (universal_relation,),
    "fig17_exp_comparison": (experiment, "data_1702/fig17b.nc", "data_1702/fig17c.nc"),
    "fig18_mixed_rf": (mixed_spectra, "data_1702/fig18.nc"),
    "fig19_high_freq_tail": (spectrum_tail, "data_1702/fig19.csv"),
    "fig20_higher_contrast": (partial(crossover, (15.0, 90.0), 65.0, 1e-7), "data_1702/fig20.nc"),
}
