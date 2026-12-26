r"""Figures of `arXiv:1904.00932`, drawn from the files of `data_1904/` with the panels and the axes of the paper.

Every function in `FIGURES` draws one figure from the arrays of its file.
"""

import math
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from gaussianx.experiment import read_arrays, read_rows
from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST

Data = Mapping[str, np.ndarray]

GUIDE = {"color": GRAY, "lw": 0.8}
PUBLISHED = {"color": GRAY, "ls": ":", "lw": 1.4, "label": "published"}
RING = {"color": RUST, "ls": "", "marker": "o", "ms": 3.4, "mfc": "none", "mew": 0.9}
LINE_AND_RING = {"color": BLUE, "marker": "o", "ms": 3.5, "mfc": "white", "lw": 1.4}
MOLECULE = {"do": r"$U = 0.05$, $\Gamma = 0.04$", "k": r"$U = 1$, $\Gamma = 0.04$"}
AMPLITUDES = (
    {"color": BLUE, "ls": "-", "lw": 1.3},
    {"color": RUST, "ls": ":", "lw": 1.5},
    {"color": GOLD, "ls": "-", "lw": 1.0, "marker": "o", "ms": 2.6, "mfc": "none", "mew": 0.8},
    {"color": PLUM, "ls": "--", "lw": 0.9, "marker": "+", "ms": 3.2, "mew": 0.8},
)


# --- Parts of figures ---


def grid(columns: int, width: float, height: float, rows: int = 2) -> tuple[Figure, np.ndarray]:
    fig, axes = plt.subplots(rows, columns, figsize=(width, height), layout="constrained")
    return fig, axes.ravel()


def scientific(ax: Axes) -> None:
    """One power of ten above the vertical axis."""
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)


def pulses(ax: Axes, t: np.ndarray, curves: np.ndarray, amplitudes: np.ndarray, **axis) -> None:
    """One curve against time for every amplitude of the pulse."""
    for V, curve, style in zip(amplitudes, curves, AMPLITUDES):
        ax.plot(t, curve, label=f"$V_{{e,0}} = {V:g}$", markevery=max(1, t.size // 55), **style)
    ax.set(xlim=(0, round(t[-1])), xlabel="Time $t$", **axis)
    ax.legend(loc="lower right", fontsize=7.5)


def published(name: str, quantity: str) -> np.ndarray:
    """Abscissas and values of a published curve, read by `digitize_1904_00932.py`."""
    table = Path(__file__).parent / "data_1904" / "published_1904_00932.csv"
    rows = read_rows(table, types={"x": float, "value": float})
    curve = [row for row in rows if row["figure"] + row["panel"] == name and row["quantity"] == quantity]
    return np.array(sorted((row["x"], row["value"]) for row in curve)).T


# --- Ground states and spectra ---


def correlations(data: Data) -> Figure:
    """Fig. 3."""
    fig, axes = grid(2, 7.6, 6.4)
    limits = ((-0.05, 0.002), (-0.03, 0.0012), (-8.8e-3, 3.5e-4), (-5.35e-3, 2.5e-4))
    styles = {
        "x": {"color": BLUE, "lw": 1.25},
        "y": {**RING, "color": INK},
        "z": {"color": RUST, "ls": "", "marker": "+", "ms": 3.6},
    }
    for letter, ax, ylim in zip("abcd", axes, limits):
        U, Gamma = data[f"{letter}_meta"][:2]
        for axis, style in styles.items():
            ax.plot(data["sites"], data[f"{letter}_c{axis}"], label=f"$C_{axis}$", **style)
        ax.set(xlim=(0, 100), ylim=ylim, xlabel="Site", title=rf"({letter}) $U = {U:g}$, $\Gamma = {Gamma:g}$")
        scientific(ax)
        ax.legend(loc="center right")
    return fig


def spectra(data: Data) -> Figure:
    """Fig. 4."""
    fig, axes = grid(2, 8.4, 3.4, rows=1)
    for letter, ax, top in zip("ab", axes, (4.2, 7.0)):
        U, Gamma = data[f"{letter}_meta"][:2]
        ax.plot(data["omega"], data[f"{letter}_Aw"], color=BLUE, lw=1.25)
        ax.set(xlim=(-4, 4), ylim=(0, top), xlabel=r"$\omega$", title=rf"({letter}) $U = {U:g}$, $\Gamma = {Gamma:g}$")
    axes[0].set_ylabel(r"$\mathcal{A}(\omega)$")
    return fig


def equilibrium(data: Data) -> Figure:
    """Fig. 5."""
    fig, axes = grid(2, 7.6, 6.6)
    cases = (("kondo", "k", r"$U = 1$, $\Gamma = 0.16$", -0.05), ("do", "d", r"$U = 0.05$, $\Gamma = 0.04$", -0.01))
    for (key, short, title, bottom), letters, (left, right) in zip(cases, ("ab", "cd"), axes.reshape(2, 2)):
        left.plot(data[f"g_{key}"], data[f"nd_{key}"], color=BLUE, lw=1.4, label="$n_d$")
        left.plot(data[f"g_{key}"], data[f"x_{key}"], label="$x_0$", **RING)
        left.set(xlim=(0, 1), ylim=(-4, 2), xlabel="$g$", title=f"({letters[0]}) {title}")
        left.legend(loc="upper right")
        styles = ({"color": BLUE, "lw": 1.25}, RING, {"color": INK, "ls": "", "marker": "*", "ms": 3.4})
        for g, style in zip((0.1, 0.5, 0.9), styles):
            right.plot(data["sites"], data[f"{short}_c_{round(10 * g):02d}"], label=f"$g = {g}$", **style)
        right.set(xlim=(0, 100), ylim=(bottom, -0.04 * bottom), xlabel="Site", ylabel="Spin correlation")
        right.set_title(f"({letters[1]}) {title}")
        right.legend(loc="center right")
    return fig


def spectra_with_phonon(data: Data) -> Figure:
    """Fig. 6, with the boxes that mark the first phonon sidebands in the paper."""
    fig, axes = grid(2, 8.2, 6.4)
    boxes = {
        "a": (5.7, [(-1.30, 0.50, 0.52), (0.85, 0.50, 0.52)]),
        "b": (6.9, [(-1.62, 0.52, 0.72)]),
        "c": (8.2, [(2.54, 0.52, 0.76)]),
        "d": (8.2, [(2.54, 0.52, 0.76)]),
    }
    for ax, (letter, (top, marks)) in zip(axes, boxes.items()):
        U, g = data[f"{letter}_meta"][:2]
        ax.plot(data["omega"], data[f"{letter}_Aw"], color=BLUE, lw=1.2)
        for x, width, height in marks:
            box = ax.add_patch(Rectangle((x, 0.0), width, height, ls=":", ec=INK, fc="none"))
        ax.set(xlim=(-4, 4), ylim=(0, top), xlabel=r"$\omega$", title=f"({letter}) $U = {U:g}$, $g = {g:g}$")
        if letter in "ac":
            ax.set_ylabel(r"$\mathcal{A}(\omega)$")
    axes[0].legend([box], ["boxes of the paper"], loc="upper right")
    return fig


# --- Transport ---


def conductance(data: Data) -> Figure:
    """Fig. 7. The slopes belong to the centers between two voltages."""
    fig, axes = grid(2, 8.2, 3.6, rows=1)
    panels = {
        "a": ((-0.5, 0.5), (0.72, 2.12), r"$U = 1$, $\Gamma = 0.16$"),
        "b": ((-0.2, 0.8), (0.0, 2.05), MOLECULE["do"]),
    }
    for ax, (letter, (xlim, ylim, title)) in zip(axes, panels.items()):
        V, current = data[f"Ve_{letter}"], data[f"I_{letter}"]
        sigma = 2.0 * math.pi * np.diff(current) / np.diff(V)
        ax.plot(0.5 * (V[1:] + V[:-1]), sigma, color=BLUE, lw=1.45, label=r"$\sigma_c$")
        ax.plot(V, data[f"nd_{letter}"], label="$n_d$", **RING)
        ax.set(xlim=xlim, ylim=ylim, xlabel="$V_e$", title=f"({letter}) {title}")
        ax.legend(loc="upper right")
    return fig


def pulse_responses(data: Data) -> Figure:
    """Fig. 8."""
    fig, axes = grid(2, 7.8, 6.6)
    panels = (
        ("a", "I", "do", (-4.9e-3, 1.3e-3)),
        ("b", "nd", "do", (1.85, 1.93)),
        ("c", "I", "k", (-0.024, 0.015)),
        ("d", "nd", "k", (0.93, 1.08)),
    )
    for ax, (letter, name, key, ylim) in zip(axes, panels):
        label = {"I": "Current", "nd": "$n_d$"}[name]
        curves, title = data[f"{name}_{key}"], f"({letter}) {MOLECULE[key]}"
        pulses(ax, data[f"t_{key}"], curves, data["V0_traces"], ylim=ylim, ylabel=label, title=title)
    scientific(axes[0])
    return fig


def transferred_charge(data: Data) -> Figure:
    """Fig. 9."""
    fig, axes = grid(2, 8.2, 3.5, rows=1)
    for letter, ax, key in zip("ab", axes, ("do", "k")):
        ax.plot(data["V0"], data[f"Ntr_{key}"], **LINE_AND_RING)
        ax.set(xlim=(0, 2), xlabel="$V_{e,0}$", title=f"({letter}) {MOLECULE[key]}")
        ax.set_ylim(bottom=0.0)
        scientific(ax)
    axes[0].set_ylabel(r"$N_{\mathrm{tran}}$")
    return fig


def pulse_responses_with_phonon(data: Data) -> Figure:
    """Fig. 10."""
    fig = plt.figure(figsize=(10.6, 6.8), layout="constrained")
    axes = fig.subplot_mosaic("abc;aBc;def;dEf")
    panels = {
        "a": ("nd", "do", "$n_d$", (1.84, 1.924)),
        "b": ("x", "do", "$x_0$", (-0.09, 0.042)),
        "B": ("p", "do", "$p_0$", (-0.052, 0.052)),
        "c": ("I", "do", "Current", (-5e-3, 2e-3)),
        "d": ("nd", "k", "$n_d$", (0.88, 1.048)),
        "e": ("x", "k", "$x_0$", (-0.5, -0.25)),
        "E": ("p", "k", "$p_0$", (-0.1, 0.1)),
        "f": ("I", "k", "Current", (-0.025, 0.012)),
    }
    for letter, (name, key, label, ylim) in panels.items():
        ax = axes[letter]
        pulses(ax, data[f"t_{key}"], data[f"{name}_{key}"], data["V0_traces"], ylim=ylim, ylabel=label)
        if letter.islower():
            ax.set_title(f"({letter}) {MOLECULE[key]}")
        if name in "xp":
            ax.get_legend().remove()
        if name == "x":
            ax.set_xlabel("")
    scientific(axes["c"])
    return fig


def averaged_charge(data: Data) -> Figure:
    """Fig. 11."""
    fig, axes = grid(2, 7.8, 6.8)
    for letters, key, top, (left, right) in zip(("ab", "cd"), ("do", "k"), (0.025, 0.06), axes.reshape(2, 2)):
        curves, label = data[f"Q_{key}_t"], r"$N_{\mathrm{tran}}$"
        pulses(left, data[f"t_{key}"], curves, data["V0_traces"], ylim=(0, top), ylabel=label)
        left.set_title(f"({letters[0]}) {MOLECULE[key]}")
        left.legend(loc="upper right", ncols=2, fontsize=7.5)
        right.plot(data["V0"], data[f"Ntr_{key}_avg"], **LINE_AND_RING)
        right.set(xlim=(0, 2), xlabel="$V_{e,0}$", title=f"({letters[1]}) {MOLECULE[key]}")
        right.set_ylabel(r"$\overline{N}_{\mathrm{tran}}$")
        right.set_ylim(bottom=0.0)
        for ax in (left, right):
            scientific(ax)
    return fig


def resonant_levels(data: Data) -> Figure:
    """Fig. 12. The paper draws (c) and (d) against the index 1, ..., 101 of the amplitude."""
    fig, axes = grid(2, 7.8, 6.8)
    for letter, ax, key, ylim in zip("ab", axes, ("m05", "0"), ((-0.049, 0.030), (-0.054, 0.042))):
        curves, title = data[f"I_{key}"], rf"({letter}) $\varepsilon_d = {'-0.5' if key == 'm05' else '0'}$"
        pulses(ax, data["t"], curves, data["V0_traces"], ylim=ylim, ylabel="Current", title=title)

    def charge(ax: Axes, letter: str, curves: Mapping[str, dict]) -> None:
        for name, style in curves.items():
            ax.plot(data["V0_sweep"], data[name], lw=1.4, **style)
        index, values = published(f"12{letter}", "N_tran")
        ax.plot((index - 1) / 50, values, **PUBLISHED)

    filled = {"color": BLUE, "label": "gaussianx"}
    charge(axes[2], "c", {"Ntr_m05": filled})
    axes[2].set(ylim=(0, 0.035), ylabel=r"$N_{\mathrm{tran}}$", title=r"(c) $\varepsilon_d = -0.5$")
    axes[2].legend(loc="lower right")
    levels = {
        "Ntr_0": {"color": BLUE, "label": "zero mode filled"},
        "Ntr_0_empty": {"color": RUST, "ls": "--", "label": "zero mode empty"},
    }
    small = axes[3].inset_axes([0.13, 0.33, 0.36, 0.3])
    for ax in (axes[3], small):
        ax.axhline(0.0, **GUIDE)
        charge(ax, "d", levels)
        scientific(ax)
    small.set(xlim=(0, 1), ylim=(-1.2e-4, 5e-4))
    small.tick_params(labelsize=7)
    axes[3].set(ylim=(-2.5e-4, 4e-3), title=r"(d) $\varepsilon_d = 0$")
    axes[3].legend(loc="upper left")
    for ax in axes[2:]:
        ax.set(xlim=(0, 2), xlabel="$V_{e,0}$")
    return fig


FIGURES: dict[str, tuple[str, Callable[[Data], Figure]]] = {
    "fig_1904_3_corr_g0": ("fig3", correlations),
    "fig_1904_4_sf_g0": ("fig4", spectra),
    "fig_1904_5_eq_phonon": ("fig5", equilibrium),
    "fig_1904_6_sf_phonon": ("fig6", spectra_with_phonon),
    "fig_1904_7_dc_g0": ("fig7", conductance),
    "fig_1904_8_pulse_g0": ("fig8", pulse_responses),
    "fig_1904_9_ntr_g0": ("fig9", transferred_charge),
    "fig_1904_10_pulse_phonon": ("fig10", pulse_responses_with_phonon),
    "fig_1904_11_ntr_phonon": ("fig11", averaged_charge),
    "fig_1904_12_rlm_tb": ("fig12", resonant_levels),
}


def draw(folder: Path) -> Iterator[tuple[str, Figure]]:
    """Name and picture of every figure."""
    for name, (file, figure) in FIGURES.items():
        yield name, figure(read_arrays(folder / f"{file}.nc", as_dict=True))
