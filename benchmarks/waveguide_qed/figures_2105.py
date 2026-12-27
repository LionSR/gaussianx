r"""Figures of `arXiv:2105.08833` with their panels and colors.

`FIGURES` names the function that draws a figure and the files of `data/` that this function takes.
"""

from collections.abc import Iterable, Sequence

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator, NullFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx.plotting import BLUE, INK, PLUM, RUST, TEAL, box_spines

NAVY, RED, GREEN, BAND = "#1a2faa", "#dc0f50", "#0f7d12", "#ebf2fe"
PHOTONS = LinearSegmentedColormap.from_list(
    "photons",
    ["#352a87", "#0363e1", "#1485d4", "#06a7c6", "#38b99e", "#92bf73", "#d9ba56", "#fcce2e", "#f9fb0e"],
)
SHADE = LinearSegmentedColormap.from_list("shade", ["white", "#e2e6fb"])
COUPLING = r"$g/\omega_c$"
EXCITATION = r"$E - E_\mathrm{GS}$"


# Panels of Fig. 6: color scale, limits and ticks of the photon number, a period with its height, limits of the weights,
# energies of the scattering states, and labels of the eigenstates.
QUENCH_PANELS = (
    {
        "largest": 1e-2,
        "n": (0.025, 0.6),
        "ticks": (0.05, 0.1, 0.2, 0.3, 0.5),
        "period": (r"\mathrm{BIC}", 3.1, 9.6, 0.44),
        "E": (-0.1, 1.6),
        "c": (1e-4, 1.7),
        "bands": ((0.9, 1.1), (1.33, 1.545)),
        "names": (("GS", 0.03, 0.25), ("BIC", 0.9, 0.03), ("BS\n +\nSca.", 1.34, 0.02)),
    },
    {
        "largest": 1e-1,
        "n": (0.2, 1.0),
        "ticks": (0.25, 0.4, 0.6, 0.8, 1),
        "period": (r"\mathrm{qBIC-BS}_2", 21.5, 40.0, 0.82),
        "E": (-0.05, 1.25),
        "c": (2e-3, 1),
        "bands": ((0.8, 1.2),),
        "names": (
            ("GS", 0.0, 0.04),
            ("BS$_1$", 0.33, 0.18),
            ("BS$_2$", 0.6, 0.3),
            ("qBIC", 1.02, 0.35),
            ("Sca.", 1.05, 0.025),
        ),
    },
    {
        "largest": 1e-2,
        "n": (1.325, 1.493),
        "ticks": (1.35, 1.4, 1.45),
        "period": (r"\mathrm{osc}", 43.5, 85.0, 1.468),
        "E": (-0.05, 1.3),
        "c": (3e-3, 1),
        "bands": ((0.9, 1.1),),
        "names": (("BS\nladder", 0.45, 0.17),),
    },
)


def frame(axes: Iterable[Axes]) -> None:
    for ax in axes:
        box_spines(ax)
        ax.tick_params(which="both", direction="in", top=True, right=True)


def plain(ax: Axes, x: Sequence[float] = (), y: Sequence[float] = ()) -> None:
    """Label these ticks of the logarithmic axes with plain numbers, and no others."""
    if x:
        ax.set_xticks(x, [f"{tick:g}" for tick in x])
        ax.xaxis.set_minor_formatter(NullFormatter())
    if y:
        ax.set_yticks(y, [f"{tick:g}" for tick in y])
        ax.yaxis.set_minor_formatter(NullFormatter())


def stacked(rows: int, columns: int = 1, **settings) -> tuple[Figure, np.ndarray]:
    """Panels that touch each other vertically."""
    grid = {"hspace": 0, "wspace": 0.3}
    fig, axes = plt.subplots(rows, columns, sharex=True, layout="none", gridspec_kw=grid, **settings)
    return fig, axes


def dressed_modes(modes: xr.Dataset, photons: pd.DataFrame) -> Figure:
    """Fig. 2: (a) frequencies and (b) displacements of the dressed modes, (c) photons of the two lowest states."""
    fig, axes = stacked(3, figsize=(4.2, 4.5))
    for ax, name in zip(axes[:2], ("frequency", "displacement"), strict=True):
        symbol = r"\Omega" if name == "frequency" else r"\xi"
        others = ax.plot(modes["g"], modes[name][:, 1:], "--", color=NAVY, lw=0.7)
        (dominant,) = ax.plot(modes["g"], modes[name][:, 0], color=RED)
        ax.legend([dominant, others[0]], [rf"${symbol}_{{n=0}}$", rf"${symbol}_{{n\neq 0}}$"], loc="center right")
        ax.set_ylabel(rf"${symbol}_n$")
    for state in ("excited", "ground"):
        axes[2].plot(photons["g"], photons[f"coulomb_{state}"], "--", color=NAVY, label="Coulomb gauge")
        axes[2].plot(photons["g"], photons[f"dressed_{state}"], color=RED, label="AD frame")
    axes[2].legend(*(part[:2] for part in axes[2].get_legend_handles_labels()), loc="center right")
    axes[2].set(xlabel=COUPLING, ylabel="photon number")
    for ax, letter, limits in zip(axes, "abc", ((0.5, 50), (0.005, 0.5), (1e-4, 10)), strict=True):
        box = {"extent": (0, 1, 0, 1), "transform": ax.transAxes, "aspect": "auto"}
        ax.imshow([[0, 1]], cmap=SHADE, interpolation="bilinear", **box)
        ax.set(xscale="log", yscale="log", xlim=(0.1, 30), ylim=limits)
        ax.text(0.02, 0.86, f"({letter})", transform=ax.transAxes)
    for ax, x, y, power in (
        (axes[0], 8.5, 22, ""),
        (axes[1], 13, 0.24, "^{-1/2}"),
        (axes[1], 2.6, 0.02, "^{-1}"),
        (axes[2], 14, 1.6, ""),
        (axes[2], 7, 6e-4, "^{-3}"),
    ):
        ax.text(x, y, rf"$\propto g{power}$")
    for x, regime in ((0, "USC"), (0.37, "DSC"), (0.67, "ESC")):
        axes[0].text(x, 1.04, regime, transform=axes[0].transAxes)
    plain(axes[0], (0.1, 0.5, 1, 5, 10), (1, 5, 10, 50))
    fig.align_ylabels()
    frame(axes)
    return fig


def spectrum(data: xr.Dataset) -> Figure:
    """Fig. 3: lowest excitations, and close-ups of two of them that cross the band of the photons."""
    fig = plt.figure(figsize=(6.3, 2.6))
    main, right = fig.subfigures(1, 2, width_ratios=(2.3, 1))
    ax, close = main.subplots(), right.subplots(2, 1)
    levels = data["energy"].stack(line=("parity", "level"))
    for axes, width in ((ax, 0.4), (close[0], 0.7), (close[1], 0.7)):
        axes.plot(data["g"], levels, color=NAVY, lw=width)
        axes.set(xscale="log", yscale="log")
    ax.plot(data["g"], data["emitter"].where(data["emitter"] < 0.89), "--", color=RED, lw=0.7)
    ax.plot([], [], color=NAVY, lw=0.6, label="ED (AD frame)")
    ax.plot([], [], "--", color=RED, lw=0.7, label="decoupled excitations")
    ax.legend(loc="lower left")
    ax.text(11.7, 0.165, r"$\propto g^{-1}$", ha="center", fontsize=8)
    ax.set(xlim=(0.1, 15), ylim=(0.15, 2), xlabel=COUPLING, ylabel=EXCITATION)
    plain(ax, (0.1, 0.5, 1, 5, 10), (0.2, 0.5, 1, 2))
    windows = {"a": (0.96, 1.4), "b": (1.6, 2.33)}
    for (letter, (left, end)), text in zip(windows.items(), ("BIC", "quasi BIC"), strict=True):
        ax.add_patch(Rectangle((left, 0.85), end - left, 0.25, fill=False, ls=":", lw=0.7, zorder=3))
        ax.text(np.sqrt(left * end), 0.76, f"({letter})", ha="center", fontsize=7)
        closeup = close["ab".index(letter)]
        closeup.text(-0.32, 1.0, f"({letter})", transform=closeup.transAxes)
        closeup.text(0.96, 0.88, text, transform=closeup.transAxes, ha="right", backgroundcolor="white", fontsize=7)
        closeup.set(ylim=(0.853, 1.1), ylabel=EXCITATION)
    close[0].set_xlim(1, 1.35)
    close[1].set(xlim=(1.75, 2.2), xlabel=COUPLING)
    plain(close[0], (1, 1.1, 1.2, 1.3), (0.9, 1, 1.1))
    plain(close[1], (1.8, 1.9, 2, 2.1), (0.9, 1, 1.1))
    for axes in close:
        axes.minorticks_off()
    for (low, high), text in (((0.153, 0.88), "BS"), ((0.905, 1.1), "BIC"), ((1.13, 2), "BIC,\nBS")):
        ax.annotate(
            "", (1.015, low), (1.015, high), ("axes fraction", "data"), ("axes fraction", "data"),
            {"arrowstyle": "-[,widthB=0,lengthB=0.3", "lw": 0.6}, annotation_clip=False,
        )
        ax.text(1.035, np.sqrt(low * high), text, transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    frame([ax, *close])
    return fig


def barrier(heights: pd.DataFrame, wells: pd.DataFrame) -> Figure:
    """Fig. 4: height of the barrier of the dressed potential, with its shape at three couplings."""
    fig, axes = stacked(2, figsize=(3.6, 3.6))
    corners = {1.0: ((0.03, 0.1), (0.5, 0.41), (0.79, 0.1)), 0.6: ((0.0, 0.1), (0.49, 0.27), (0.83, 0.1))}
    arrows = {1.0: ((0.27, 0.45), (0.48, 0.61), (0.68, 0.62), (0.79, 0.46))}
    arrows[0.6] = ((0.2, 0.3), (0.52, 0.47), (0.66, 0.47), (0.86, 0.29))
    for ax, (d, places), letter in zip(axes, corners.items(), "ab", strict=True):
        ax.semilogx(heights["g"], heights[f"d{d:g}"], color=NAVY)
        ax.text(0.02, 0.88, f"({letter})", transform=ax.transAxes)
        for place, (_, well) in zip(places, wells[wells["d"] == d].groupby("g"), strict=True):
            sketch = ax.inset_axes((*place, 0.19, 0.38))
            sketch.plot(well["Q"], well["V"], color=INK, lw=0.9)
            sketch.set(xlim=(-1.6, 1.6), ylim=(-0.02, 0.75))
            sketch.axis("off")
        start, up, down, end = arrows[d]
        for tail, tip in ((start, up), (down, end)):
            ax.annotate("", tip, tail, "axes fraction", "axes fraction", {"arrowstyle": "->", "ls": "--", "lw": 0.7})
        ax.set(xlim=(0.01, 30), ylim=(0, 0.502), ylabel=r"$v_\mathrm{eff}$", yticks=np.arange(5) / 10)
    first = axes[0].child_axes[0]
    first.hlines((0, 0.495), (0.9, 0), 2.4, color=INK, ls="--", lw=0.6, clip_on=False)
    first.annotate("", (2.0, 0), (2.0, 0.495), arrowprops={"arrowstyle": "<->", "lw": 0.6}, annotation_clip=False)
    first.text(2.2, 0.25, r"$v_\mathrm{eff}$", va="center")
    axes[0].set_yticks(np.arange(6) / 10)
    axes[1].set_xlabel(COUPLING)
    fig.align_ylabels()
    frame(axes)
    return fig


def two_level_models(table: pd.DataFrame) -> Figure:
    """Fig. 5: first excitation energy, exact and with two levels of the emitter."""
    fig, axes = plt.subplots(2, 1, figsize=(4.0, 5.0))
    circles = {"color": GREEN, "mfc": "#e0fbe0", "ms": 6, "mew": 1.4, "ls": "none", "marker": "o"}
    g = table["g"]
    for ax in axes:
        ax.plot(g, table["exact"], color=NAVY, label="ED (AD frame)")
    axes[0].plot(g, table["rotating_wave"], markevery=8, label="RWA (AD frame)", **circles)
    fine = np.linspace(0.1, 1.6, 3001)
    coulomb = np.interp(fine, g, table["coulomb"])  # it falls to zero between two points of the table
    axes[0].plot(fine[coulomb > 0], coulomb[coulomb > 0], "--", color=RED, lw=0.9, label="RWA (Coulomb gauge)")
    axes[1].plot(g, table["rabi"], markevery=6, label="Rabi (AD frame)", **circles)
    axes[0].set(xlim=(0.1, 5), ylim=(0.01, 1))
    axes[1].set(xlim=(0.1, 21), ylim=(1e-10, 1))
    for ax, letter in zip(axes, "ab", strict=True):
        ax.set(xscale="log", yscale="log", xlabel=COUPLING, ylabel=EXCITATION)
        ax.legend(loc="lower left")
        ax.text(-0.17, 0.95, f"({letter})", transform=ax.transAxes)
    plain(axes[0], (0.1, 0.2, 0.5, 1, 2, 5), (0.01, 0.05, 0.1, 0.5, 1))
    plain(axes[1], (0.1, 0.5, 1, 5, 10))
    frame(axes)
    return fig


def quenches(*columns: xr.Dataset) -> Figure:
    r"""Fig. 6: light after a change of the potential, photons at the emitter, and weights of the eigenstates.

    The published panels (d-f) show $\exp(\log_{10} n)$. Here the ticks give the photon number $n$, and the axes are
    stretched so that the curves have the published shape.
    """
    fig, axes = plt.subplots(3, 3, figsize=(6.3, 4.6), height_ratios=(1.35, 1, 1))
    for data, rows, settings in zip(columns, axes.T, QUENCH_PANELS, strict=True):
        light_map(rows[0], data, settings["largest"])
        emitter_trace(rows[1], data, settings["n"], settings["ticks"], settings["period"])
        rows[2].semilogy(data["energy"], data["weight"], "o", color=RED, mfc="none", ms=2.5, mew=0.6)
        rows[2].set(xlabel=EXCITATION, ylabel="$|c_i|$", xlim=settings["E"], ylim=settings["c"])
        for low, high in settings["bands"]:
            rows[2].axvspan(low, high, color=BAND, lw=0, zorder=0)
        for label, x, y in settings["names"]:
            rows[2].text(x, y, label, fontsize=6, linespacing=0.95)
    for ax, letter in zip(axes.flat, "abcdefghi", strict=True):
        ax.tick_params(labelsize=6.5)
        ax.text(-0.42, 1.0, f"({letter})", transform=ax.transAxes)
    frame(axes.flat)
    return fig


def light_map(ax: Axes, data: xr.Dataset, largest: float) -> None:
    """Photons in every cavity against time, with the logarithmic colors of the paper."""
    norm = LogNorm(10**-4.5, largest)
    photons = data["photons"].clip(norm.vmin)
    image = ax.pcolormesh(data["x"], data["t_map"], photons, cmap=PHOTONS, norm=norm, rasterized=True)
    width, end = (10 if len(data["x"]) < 21 else 20), float(data["t_map"][-1])
    ax.set(xlabel="$x$", ylabel="$t$", xlim=(-width, width), xticks=(-width, 0, width), yticks=(0, end / 2, end))
    bar = ax.figure.colorbar(image, cax=ax.inset_axes((1.03, 0, 0.05, 0.16)))
    bar.set_ticks([norm.vmin, largest], labels=["$10^{-4.5}$", f"$10^{{{np.log10(largest):.0f}}}$"])
    bar.ax.minorticks_off()
    bar.ax.tick_params(labelsize=5, length=0)
    bar.ax.set_title("$n_x$", fontsize=7, loc="center")


def emitter_trace(ax: Axes, data: xr.Dataset, limits: Sequence[float], ticks: Sequence[float], period: tuple) -> None:
    """Photons at the emitter on an axis that is linear in exp(log10(n)), with an arrow over one period."""
    power, (name, start, end, height) = np.log10(np.e), period
    ax.set_yscale("function", functions=(lambda n: np.abs(n) ** power, lambda y: np.abs(y) ** (1 / power)))
    ax.plot(data["t"], data["trace"], color=NAVY, lw=0.5)
    ax.set(xlabel="$t$", ylabel="$n_{x=0}$", xlim=(0, float(data["t"][-1])), ylim=limits)
    ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
    ax.minorticks_off()
    ax.annotate("", (start, height), (end, height), arrowprops={"arrowstyle": "<->", "lw": 0.5, "color": "0.4"})
    middle, above = ((start + end) / 2, height), (0, 2)
    ax.annotate(f"$T_{{{name}}}$", middle, above, textcoords="offset points", ha="center", va="bottom", fontsize=6)


def two_emitters(table: pd.DataFrame) -> Figure:
    """Fig. 7: coupling of the momenta of two emitters, and their effective mass, against the distance."""
    fig, axes = stacked(2, figsize=(3.8, 3.7))
    for ax, name in zip(axes, ("coupling", "mass"), strict=True):
        for g, color, line in ((5, "#cdaf2d", "--"), (2, "#25b8a4", ":"), (0.5, NAVY, "-")):
            ax.plot(table["r"], table[f"{name}_g{g:g}"], line, color=color, label=rf"$g/\omega_c = {g:g}$")
        ax.legend(loc="lower right", bbox_to_anchor=(1, 0.12 if name == "mass" else 0))
    axes[0].set(ylabel=r"$\mu_{21}$", ylim=(-0.5, 0.1), xlim=(0, 5))
    axes[1].set(ylabel=r"$m_\mathrm{eff}$", yscale="log", ylim=(1, 75), xlabel="$|x_1 - x_2|$")
    plain(axes[1], y=(1, 5, 10, 50))
    axes[0].text(0.02, 0.88, "(a)", transform=axes[0].transAxes)
    axes[1].text(0.02, 0.88, "(b)", transform=axes[1].transAxes)
    fig.align_ylabels()
    frame(axes)
    return fig


def phase_boundary(table: pd.DataFrame) -> Figure:
    r"""Fig. 9: localized and delocalized ground states of a resistively shunted junction.

    The solid line, with half of the kinetic term, is the published one up to $\eta = 1$. The dashed line has the
    kinetic term of the Hamiltonian.
    """
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    ax.set(xlim=(0, 1.5), ylim=(0, 220), xlabel=r"$\eta = \alpha E_\mathrm{C}/(\pi W)$", ylabel="$1/v$")
    ax.set_facecolor("#ffe5e5")
    ax.fill_between(table["eta"], table["E_C=2"], color="#e5e5ff", lw=0)
    ax.plot(table["eta"], table["E_C=2"], color="green", label="half of the\nkinetic term")
    ax.plot(table["eta"], table["E_C=1"], "--", color=INK, lw=0.9, label="exact\nkinetic term")
    ax.axvline(1, color=INK, ls=":", lw=0.8)
    ax.text(0.03, 110, "delocalized", color="red")
    ax.text(0.76, 12, "localized", color="blue", fontsize=7)
    ax.legend(loc="center right", fontsize=7)
    frame([ax])
    return fig


def photon_cutoffs(table: pd.DataFrame) -> Figure:
    """Fig. 10: lowest excitations with at most $N_c$ photons, in the truncation of the paper."""
    fig, axes = stacked(2, 3, figsize=(6.3, 2.9))
    limits = ((0.75, 1.1), (0.6, 1.1), (0.3, 1.1), (-0.1, 0.9), (-0.05, 0.45), (-0.02, 0.1))
    steps = (0.1, 0.2, 0.2, 0.4, 0.2, 0.04)
    table = table[table["truncate"] == "displacement"]
    for ax, (g, levels), window, step in zip(axes.flat, table.groupby("g"), limits, steps, strict=True):
        energies = levels.set_index("n_photons").filter(like="E").assign(E0=0.0)
        ax.plot(energies, ":", color="#d8285f", lw=0.8, marker="o", mfc="#f9dbe5", ms=3, mew=0.7)
        ax.set(xlim=(-0.1, 4.5), ylim=window, xticks=range(5))
        ax.yaxis.set_major_locator(MultipleLocator(step))
        height = 0.16 if g in (5, 10) else 0.03
        ax.text(0.97, height, rf"$g/\omega_c = {g:g}$", ha="right", transform=ax.transAxes, fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("$N_c$")
    for ax in axes[:, 0]:
        ax.set_ylabel(EXCITATION)
    fig.align_ylabels()
    frame(axes.flat)
    return fig


def quench_cutoffs(data: xr.Dataset) -> Figure:
    """Photons at the emitter for growing photon cutoffs, with both ways to truncate the Hamiltonian."""
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.3), sharex="col", sharey="col")
    colors = {2: "0.65", 4: TEAL, 6: BLUE, 8: PLUM, 10: RUST}
    rows = zip(axes, (("displacement", "truncated $\\Xi$"), ("hamiltonian", "truncated $H_U$")), strict=True)
    for row, (truncate, label) in rows:
        for ax, protocol in zip(row, "abc", strict=True):
            runs = np.flatnonzero((data["protocol"] == protocol) & (data["truncate"] == truncate))
            for run in runs:
                trace, n = data["photons"][run].dropna("t"), int(data["n_photons"][run])
                ax.plot(trace["t"], trace, color=colors[n], lw=0.6, label=f"$N_c = {n}$")
            ax.set_xlim(0, trace["t"][-1])
        row[0].set_ylabel(f"$n_{{x=0}}$, {label}")
    for ax, title in zip(axes[0], ("$g = 1.2$", "$g = 1.3$", "$g = 5$"), strict=True):
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel("$t$")
    legend = fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    for line in legend.get_lines():
        line.set_linewidth(1.5)
    frame(axes.flat)
    return fig


def scattering_and_continuum(scattering: xr.Dataset, continuum: pd.DataFrame) -> Figure:
    """Not in the paper: one photon that passes the emitter, and an emitter in a bath of 200 modes."""
    fig, ((spectra, width), (dressing, light)) = plt.subplots(2, 2, figsize=(6.3, 4.4))
    colors = (BLUE, TEAL, RUST)
    for g, color in zip(scattering["g"].to_numpy(), colors, strict=True):
        curves = scattering["transmission"].sel(g=g)
        spectra.plot(scattering["frequency"], curves.sel(frame="decoupled"), color=color, label=f"$g = {g:g}$")
        spectra.plot(scattering["frequency"], curves.sel(frame="Coulomb"), ":", color=color)
    spectra.set(xlabel=r"frequency $\omega/\omega_c$", ylabel="transmission", ylim=(0, 1.02), xlim=(0.71, 1.29))
    spectra.plot([], [], ":", color=INK, label="Coulomb gauge")
    for name, line, color in (("decoupled", "-", RUST), ("Coulomb", ":", INK)):
        width.loglog(scattering["g_width"], scattering["linewidth"].sel(frame=name), line, color=color, label=name)
    width.set(xlabel=COUPLING, ylabel=r"linewidth $\Gamma(\omega_c)/\omega_c$", ylim=(1e-4, 10), xlim=(0.02, 5))
    for (alpha, bath), color in zip(continuum.groupby("alpha"), colors, strict=True):
        inside = bath[bath["dressed_frequency"] < 4]
        frequency, label = inside["dressed_frequency"], rf"$\alpha = {alpha:g}$"
        dressing.semilogy(frequency, inside["xi_optimized"], color=color, label=label)
        dressing.semilogy(frequency, inside["xi_frame"], "--", color=color, lw=0.8)
        light.semilogy(bath["frequency"], bath["photons"], color=color)
    dressing.plot([], [], "--", color=INK, lw=0.8, label="not optimized")
    dressing.set(xlabel=r"mode frequency $\Omega_n$", ylabel=r"displacement $\xi_n$", ylim=(1e-3, 0.5), xlim=(0, 4))
    light.set(xlabel=r"mode frequency $\omega_k$", ylabel="photons per mode", ylim=(1e-6, 1e-2), xlim=(0, 4))
    for ax, letter in zip((spectra, width, dressing, light), "abcd", strict=True):
        ax.set_title(f"({letter})")
        if letter != "d":
            ax.legend(fontsize=7)
    frame((spectra, width, dressing, light))
    return fig


FIGURES = {
    "fig_xi": (dressed_modes, "modes.nc", "photons.csv"),
    "fig_sp": (spectrum, "spectrum.nc"),
    "fig_veff": (barrier, "barrier.csv", "wells.csv"),
    "fig_rwa_rev": (two_level_models, "two_level.csv"),
    "fig_quench": (quenches, "quench_a.nc", "quench_b.nc", "quench_c.nc"),
    "fig_G12": (two_emitters, "two_emitters.csv"),
    "fig_frg": (phase_boundary, "phase_boundary.csv"),
    "fig_nc": (photon_cutoffs, "levels.csv"),
    "quench_cutoff": (quench_cutoffs, "quench_cutoffs.nc"),
    "scattering_continuum": (scattering_and_continuum, "scattering.nc", "continuum.csv"),
}
