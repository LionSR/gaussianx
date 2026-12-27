r"""Figures of `arXiv:1905.08523` (the letter) and `arXiv:1905.09615` (the long paper) with their panels, and checks.

`FIGURES` names the function that draws a figure and the files of `data/` that this function takes.
"""

from collections.abc import Iterable

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx.plotting import BLUE, GRAY, INK, RUST, box_spines, inset

TIME, FREQUENCY, SHIFT = "$t$ (ms)", r"$\omega$ (kHz)", r"$\delta\omega$ (kHz)"
FIELD, DENSITY = "$h_z$ (kHz)", r"$\rho$ ($10^{12}$ cm$^{-3}$)"
ABSORPTION, MZ, MZ_SPECTRUM = r"$A(\omega)$ (MHz$^{-1}$)", "$m_z(t)$", r"$\tilde{m}_z(\omega)$"
HEAVY = r"$m \to \infty$"
LETTER = {1.8: ("green", "-"), 3.0: ("dodgerblue", "--"), 6.0: ("deepskyblue", ":")}  # colors and lines of its Fig. 2
LONG = {0.6: "royalblue", 1.2: "yellowgreen", 3.0: "crimson"}  # colors of Fig. 3 of the long paper
MARKER = {"ls": "none", "marker": "o", "color": "green", "mfc": "lightgreen", "mew": 1.5, "ms": 6}
OPAQUE = {"frameon": True, "framealpha": 1.0, "facecolor": "white", "edgecolor": "none"}  # legend over dashed lines


def name(density: float) -> str:
    number, power = (density, 12) if density >= 1.0 else (10.0 * density, 11)
    return rf"$\rho = {number:g} \times 10^{{{power}}}$ cm$^{{-3}}$"


def pick(static: xr.Dataset, density: float, anisotropy: float = 1.0) -> xr.Dataset:
    """Run of `static` with this density and an anisotropy near the given one."""
    found = (static["density"] == density) & (abs(static["anisotropy"] - anisotropy) < 0.1)
    return static.isel(run=int(np.flatnonzero(found)[0]))


def root_law(densities: np.ndarray, frequencies: np.ndarray) -> float:
    r"""Factor $a$ of the least-squares fit $\omega = a \sqrt{\rho}$."""
    return float(np.sum(np.sqrt(densities) * frequencies) / np.sum(densities))


def filled(ax: Axes, x: np.ndarray, y: np.ndarray, color: str, **style) -> None:
    ax.plot(x, y, color=color, **style)
    ax.fill_between(x, 0.0, y, color=color, alpha=0.18, lw=0.0)


def histogram(ax: Axes, static: xr.Dataset, color: str, **style) -> None:
    """Spectrum averaged over bins of 10 kHz, and its mean frequency."""
    bins = static["A"].coarsen(omega=10, boundary="trim").mean()
    edges = np.append(bins["omega"] - 5.0, bins["omega"][-1] + 5.0)
    ax.stairs(1e3 * bins, edges, color=color, fill=True, alpha=0.18, lw=0.0)
    ax.stairs(1e3 * bins, edges, color=color, **style)
    ax.axvline(static["mean_omega"], color=color, ls="--", lw=1.0)


def corner(ax: Axes, text: str) -> None:
    ax.text(0.97, 0.93, text, ha="right", va="top", transform=ax.transAxes)


def panel(ax: Axes, letter: str) -> None:
    ax.text(-0.2, 1.0, f"({letter})", va="top", transform=ax.transAxes)


def stack(axes: Iterable[Axes], letter: str) -> None:
    """Common labels of panels that stand on top of each other without a gap."""
    first, *_, last = axes = list(axes)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    panel(first, letter)
    axes[len(axes) // 2].set_ylabel(MZ)
    last.set_xlabel(TIME)


def mobile_and_static(mobile: xr.Dataset, static: xr.Dataset) -> Figure:
    """Fig. 2 of the letter: spectra and magnetizations of rubidium and of infinitely heavy atoms."""
    rows = [["a", "b0"], ["a", "b1"], ["a", "b2"], ["c", "d0"], ["c", "d1"], ["c", "d2"]]
    fig, axes = plt.subplot_mosaic(rows, figsize=(6.3, 5.6))
    fig.get_layout_engine().set(h_pad=0.0, hspace=0.0)
    for k, (density, (color, ls)) in enumerate(LETTER.items()):
        run, heavy = mobile.sel(density=density), pick(static, density)
        filled(axes["a"], run["omega"], 1e3 * run["A"], color, ls=ls, label=name(density))
        axes["a"].axvline(run["mean_field_shift"], color=color, ls="--", lw=1.0)
        histogram(axes["c"], heavy, color, ls=ls, label=name(density))
        axes[f"b{k}"].plot(run["t"], run["mz"], color=color)
        axes[f"d{k}"].plot(heavy["t"], heavy["mz"], color=color)
        axes[f"b{k}"].set(xlim=(0.0, 0.3), ylim=(0.55, 1.15), yticks=(0.6, 0.8, 1.0))
        axes[f"d{k}"].set(xlim=(0.0, 0.3), ylim=(-0.2, 1.2), yticks=(0.0, 0.5, 1.0))
        corner(axes[f"b{k}"], name(density))
        corner(axes[f"d{k}"], f"{HEAVY},  {name(density)}")
    for letter in "ac":
        axes[letter].set(xlim=(-540, 10), ylim=(0.0, None), ylabel=ABSORPTION)
        axes[letter].legend(loc="upper left", title=HEAVY if letter == "c" else None, alignment="left", **OPAQUE)
        panel(axes[letter], letter)
    axes["a"].tick_params(labelbottom=False)
    axes["c"].set_xlabel(FREQUENCY)
    stack([axes[f"b{k}"] for k in range(3)], "b")
    stack([axes[f"d{k}"] for k in range(3)], "d")
    axes["b2"].set_xlabel(None)
    axes["b2"].tick_params(labelbottom=False)
    return fig


def autocorrelation(data: xr.Dataset, bath: xr.Dataset) -> Figure:
    """Fig. 3 of the letter: autocorrelation of the spectra, with multiples of the binding energy of the outer state."""
    fig, ax = plt.subplots(figsize=(6.3, 3.5))
    ax.plot(data["nu"], data["C"].sel(density=3.0), color="mediumblue", label=name(3.0))
    ax.plot(data["nu"], data["C"].sel(density=1.2), color="dodgerblue", ls="--", label=name(1.2))
    ax.plot(data["nu"], data["C_MF"], color="red", ls=":", label=r"$C_{\mathrm{MF}}(\nu)$")
    distance = float(data["omega_b"])
    for k in range(1, 5):
        ax.axvline(k * distance, color="red", ls="--", lw=0.8)
        ax.text(k * distance + 1.0, -0.97, rf"${k if k > 1 else ''}\omega_\mathrm{{b}}$")
    ax.set(xlim=(0, 100), ylim=(-1, 2), yticks=(-1, 0, 1, 2), xlabel=r"$\nu$ (kHz)", ylabel=r"$C(\nu) / C(0)$")
    fig.legend(loc="outside right center")

    sketch = ax.inset_axes((0.02, 0.66, 0.36, 0.32), facecolor="white")
    u, E = bath["u"].sel(state=0) ** 2, float(bath["E"][0])
    sketch.plot(bath["r"], bath["V_mean"], color=INK, lw=0.7)
    filled_state = E + 60.0 * u / u.max()
    sketch.plot(bath["r"], filled_state, color="mediumblue", lw=0.9)
    sketch.fill_between(bath["r"], E, filled_state, color="mediumblue", alpha=0.25, lw=0.0)
    arrow = {"arrowstyle": "<->", "lw": 0.8, "shrinkA": 0, "shrinkB": 0}
    sketch.annotate("", (16500, E), (16500, 0.0), arrowprops=arrow)
    sketch.text(16900, 0.5 * E, r"$\omega_\mathrm{b}$", va="center", size=8)
    sketch.text(6200, 20, r"$V_\mathrm{mean}(r)$", size=8)
    sketch.set(xlim=(6000, 19000), ylim=(-75, 50), xticks=(), yticks=())
    difference = r"$\omega_\mathrm{s} - \omega_\mathrm{b}$ (kHz)"
    small = inset(ax, (0.64, 0.68, 0.34, 0.3), xlim=(0, 7), xlabel=DENSITY, ylabel=difference)
    small.plot(data["density"], data["omega_s"] - data["omega_b"], **MARKER | {"ms": 4, "mew": 1.0})
    return fig


def waterfall(ax: Axes, x: np.ndarray, data: xr.Dataset, axis: str, marks: np.ndarray, top: float) -> None:
    """Spectra below the height `top`, from the front to the back along `axis`, with marks at the peaks on the floor."""
    colors = LinearSegmentedColormap.from_list("depth", ["cyan", "mediumseagreen", "darkgreen"])
    shades = colors(np.linspace(0.0, 1.0, data.sizes[axis]))
    for place, spectrum, mark, color in zip(data[axis].values, data["mz_spectrum"].values, marks, shades):
        shown = spectrum < top
        curve = x[shown], np.full(shown.sum(), place), spectrum[shown]
        ax.plot(*curve, color=color, lw=1.1)
        ax.fill_between(*curve, *curve[:2], 0.0, color="steelblue", alpha=0.12, lw=0.0)
        ax.plot([mark], [place], [0.0], **MARKER | {"ms": 5})
    ax.set_zlim(0.0, top)
    ax.locator_params(axis="z", nbins=4)
    ax.set_box_aspect((1.7, 1.2, 0.6), zoom=1.1)
    ax.view_init(elev=32, azim=-72)
    for side in (ax.xaxis, ax.yaxis, ax.zaxis):
        side.pane.fill = False


def precession(densities: xr.Dataset, fields: xr.Dataset) -> Figure:
    """Fig. 4 of the letter: spectra of the magnetization for different densities and fields."""
    with plt.rc_context({"grid.linestyle": ":", "grid.linewidth": 0.5}):
        fig, axes = plt.subplots(2, 1, figsize=(5.2, 7.2), subplot_kw={"projection": "3d"})
    shown = densities.sel(density=slice(None, 1.0, -1))
    highest = float(shown["mz_spectrum"].sel(frequency=slice(100, None)).max())
    waterfall(axes[0], shown["frequency"].values, shown, "density", shown["precession"], 1.4 * highest)
    rho = np.linspace(0.0, 6.5, 200)
    factor = root_law(shown["density"].values, shown["precession"].values)
    axes[0].plot(factor * np.sqrt(rho), rho, 0.0, color=GRAY, ls="--")
    axes[0].set(xlim=(800, 0), ylim=(6.5, 0), xlabel=FREQUENCY, ylabel=DENSITY, zlabel=MZ_SPECTRUM, title="(a)")

    middle = float(fields["precession"].sel(field=0.0))
    near = fields.sel(frequency=slice(middle - 200, middle + 200))
    highest = float(near["mz_spectrum"].max())
    waterfall(axes[1], near["frequency"].values - middle, near, "field", near["precession"] - middle, 1.4 * highest)
    line = np.array([-100.0, 100.0])
    axes[1].plot(-line, line, 0.0, color=GRAY, ls="--")
    axes[1].set(xlim=(200, -200), ylim=(-130, 130), xlabel=SHIFT, ylabel=FIELD, zlabel=MZ_SPECTRUM, title="(b)")
    return fig


def anisotropic(densities: xr.Dataset, usual: xr.Dataset, weak: xr.Dataset) -> Figure:
    """Fig. 5 of the letter: frequency of the precession with the anisotropic exchange."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    rho = np.linspace(0.0, 3.5, 200)
    factor = root_law(densities["density"].values, densities["precession"].values)
    axes[0].plot(rho, factor * np.sqrt(rho), color=INK, ls="--")
    axes[0].plot(densities["density"], densities["precession"], **MARKER)
    axes[0].set(xlim=(-0.1, 3.6), ylim=(-30, None), xlabel=DENSITY, ylabel=FREQUENCY, title="(a)")
    line = np.array([-50.0, 50.0])
    axes[1].plot(line, -line, color=INK, ls="--", label=r"$\delta\omega = -h_z$")
    for data, style in ((weak, {"color": RUST, "marker": "s", "mfc": "white"}), (usual, {})):
        shift = data["precession"] - data["precession"].sel(field=0.0)
        axes[1].plot(data["field"], shift, **MARKER | style, label=rf"$\lambda = {float(data['penalty'][0]):.0f}$ kHz")
    axes[1].set(xlim=(-72, 72), ylim=(-75, 100), xlabel=FIELD, ylabel=SHIFT, title="(b)")
    axes[1].legend(loc="upper right")
    return fig


def ramsey(data: xr.Dataset) -> Figure:
    """Fig. 1 of the long paper: Ramsey amplitudes and absorption spectra with the anisotropic exchange."""
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.6))
    for column, density, floor, left in zip(axes.T, LONG, (1e-3, 1e-6, 1e-11), (-300, -300, -600)):
        run = data.sel(density=density)
        column[0].plot(run["t"], run["S"].real, color="mediumblue", label=r"$\mathrm{Re}\, S(t)$")
        column[0].plot(run["t"], run["S"].imag, color="red", ls="--", label=r"$\mathrm{Im}\, S(t)$")
        column[0].set(xlim=(0, 1), ylim=(-0.75, 1.9), yticks=(-0.5, 0.0, 0.5, 1.0), xlabel=TIME, title=name(density))
        small = inset(column[0], (0.3, 0.65, 0.62, 0.29), yscale="log", xlim=(0, 1), ylim=(floor, 1.0))
        small.plot(run["t"], abs(run["S"]), color=INK, lw=0.8)
        small.text(0.05, 0.1, "$|S(t)|$", transform=small.transAxes, size=7)
        filled(column[1], run["omega"], 1e3 * run["A"], "royalblue")
        column[1].axvline(run["mean_field_shift"], color="royalblue", ls="--", lw=1.0)
        column[1].set(xlim=(left, 50), ylim=(0, None), xlabel=FREQUENCY)
    axes[0, 0].set_ylabel("$S(t)$")
    axes[1, 0].set_ylabel(ABSORPTION)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    return fig


def noninteracting(data: xr.Dataset, lines: xr.Dataset) -> Figure:
    """Fig. 2 of the long paper: spectra with and without the transverse exchange."""
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    filled(ax, data["omega"], 1e3 * data["A"].sel(density=3.0), "royalblue", label="interacting")
    ax.plot(lines["omega"], 1e3 * lines["A_MF"], color="red", ls="--", label="noninteracting")
    ax.set(xlim=(-400, 50), ylim=(0, None), xlabel=FREQUENCY, ylabel=ABSORPTION)
    ax.legend(loc="upper left")
    return fig


def spin_dynamics(data: xr.Dataset) -> Figure:
    """Fig. 3 of the long paper: magnetization with the anisotropic exchange, and its spectrum."""
    fig, axes = plt.subplot_mosaic([["a0"], ["a1"], ["a2"], ["b"]], figsize=(4.6, 6.4), height_ratios=(1, 1, 1, 3))
    fig.get_layout_engine().set(hspace=0.0, h_pad=0.01)
    shown = data.sel(density=list(LONG))
    factor = root_law(shown["density"].values, shown["precession"].values)
    frequency = np.concatenate([-data["frequency"].values[:0:-1], data["frequency"].values])
    for k, ((density, color), number) in enumerate(zip(LONG.items(), ("(i)", "(ii)", "(iii)"))):
        run, ax = shown.sel(density=density), axes[f"a{k}"]
        ax.plot(run["t"], run["mz"], color=color)
        ax.set(xlim=(0, 0.5), ylim=(0.62, 1.12), yticks=(0.7, 0.8, 0.9, 1.0))
        corner(ax, f"{number}  {name(density)}")
        spectrum = np.concatenate([run["mz_spectrum"].values[:0:-1], run["mz_spectrum"].values])
        axes["b"].plot(frequency, spectrum, color=color)
        axes["b"].fill_between(frequency, 1e-4, spectrum, color=color, alpha=0.18, lw=0.0)
        for sign in (-1.0, 1.0):
            axes["b"].axvline(sign * factor * np.sqrt(density), color=color, ls="--", lw=1.0)
        axes["b"].text(factor * np.sqrt(density) + 12.0, 0.5, number)
    stack([axes[f"a{k}"] for k in range(3)], "a")
    axes["b"].set(yscale="log", xlim=(-900, 900), ylim=(1e-3, 1), xlabel=FREQUENCY, ylabel=MZ_SPECTRUM)
    panel(axes["b"], "b")
    return fig


def zeeman(data: xr.Dataset) -> Figure:
    """Fig. 4 of the long paper: precession in a magnetic field with the anisotropic exchange."""
    fig, axes = plt.subplots(2, 1, figsize=(4.6, 5.6))
    middle = float(data["precession"].sel(field=0.0))
    data = data.sel(frequency=slice(middle - 130, middle + 130))
    colors = dict(zip((62.0, 21.0, 0.0, -21.0, -62.0), ("royalblue", "steelblue", "teal", "seagreen", "limegreen")))
    for field, color in colors.items():
        run, style = data.sel(field=field), {"ls": "-" if field == 0.0 else "--", "label": f"$h_z = {field:g}$ kHz"}
        filled(axes[0], run["frequency"] - middle, run["mz_spectrum"], color, **style)
        axes[0].axvline(-field, color=color, ls="--", lw=0.8)
        if field in (62.0, 0.0, -62.0):
            axes[1].plot(run["t"], run["mz"], color=color, **style)
    axes[0].set(xlim=(-130, 130), ylim=(0, None), xlabel=SHIFT, ylabel=MZ_SPECTRUM, title="(a)")
    axes[1].set(xlim=(0, 0.5), ylim=(0.6, 1.1), xlabel=TIME, ylabel=MZ, title="(b)")
    axes[0].legend(loc="upper right")
    axes[1].legend(loc="upper right", ncols=3)
    return fig


def static_atoms(data: xr.Dataset) -> Figure:
    """Fig. 5 of the long paper: infinitely heavy atoms with the anisotropic exchange."""
    fig, axes = plt.subplots(2, 1, figsize=(4.6, 5.4))
    run = pick(data, 6.0, 1.4)
    histogram(axes[0], run, "mediumblue")
    axes[0].set(xlim=(-800, 10), ylim=(0, None), xlabel=FREQUENCY, ylabel=ABSORPTION, title="(a)")
    for sample, color in zip(run["samples"], ("red", "navy", "limegreen")):
        axes[1].plot(run["t"], sample, color=color, ls="--", lw=0.8)
    axes[1].plot(run["t"], run["mz"], color="mediumblue", lw=2.5)
    axes[1].set(xlim=(0, 0.5), ylim=(-1.1, 1.1), xlabel=TIME, ylabel=MZ, title="(b)")
    return fig


def bound_states(data: xr.Dataset) -> Figure:
    """Figure of Appendix B of the long paper: the three bound states of an atom in the mean-field potential."""
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    right = ax.twinx()
    right.plot(data["r"], data["V_mean"], color=INK, ls="--", lw=0.6)
    right.set(ylim=(-80, 80), yticks=(-50, 0, 50), ylabel=r"$V_\mathrm{mean}(r)$ (kHz)")
    places = ((13600, 15800, 0.8), (9400, 10600, 0.85), (7700, 4200, 0.8))
    for state, (color, (peak, text, height)) in enumerate(zip(("mediumblue", "seagreen", "limegreen"), places)):
        u = 1e2 * data["u"].sel(state=state)
        filled(ax, data["r"], u, color, lw=1.0)
        tip, arrow = float(u.interp(r=peak)), {"arrowstyle": "->", "lw": 0.8}
        ax.annotate(rf"$\nu = {state + 1}$", (peak, tip), (text, 2.6 * height), arrowprops=arrow)
    ax.set(xlim=(0, 20000), ylim=(-2.6, 2.6), xlabel="$r$ (Bohr radii)", ylabel=r"$u(r)$ ($10^{-2}$ $a_0^{-1/2}$)")
    ax.set_zorder(right.get_zorder() + 1)
    ax.patch.set_visible(False)
    return fig


def radial_modes(data: xr.Dataset) -> Figure:
    """The same evolutions with different numbers of radial modes."""
    fig, axes = plt.subplots(3, 1, figsize=(6.0, 6.4))
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, data.sizes["n_modes"]))
    for ax, quench, quantity, end in zip(axes, range(3), ("S_abs", "mz", "mz"), (1.0, 0.5, 0.25)):
        run = data.isel(quench=quench)
        for n, color in zip(run["n_modes"].values, colors):
            ax.plot(run["t"], run[quantity].sel(n_modes=n), color=color, lw=1.0, label=f"{n}")
        exchange = "SU(2)" if run["anisotropy"] == 1.0 else "XXZ"
        ax.set(xlim=(0, end), ylabel=MZ, title=f"{exchange}, {name(float(run['density']))}")
    axes[0].set(yscale="log", ylabel="$|S(t)|$")
    axes[-1].set_xlabel(TIME)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center", title="radial modes")
    return fig


def two_modes(quench: pd.DataFrame, ground: pd.DataFrame) -> Figure:
    """The Gaussian state of two spatial modes against the exact solution."""
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.7))
    for column, color, label in (("mz", BLUE, MZ), ("S", RUST, "$|S(t)|$")):
        axes[0].plot(quench["t"], quench[f"exact_{column}"], color=color, label=f"{label}, exact")
        axes[0].plot(quench["t"], quench[column], color=color, ls="--", label=f"{label}, Gaussian")
    axes[0].set(xlim=(0, 12), ylim=(0.3, 1.05), xlabel="time", title="(a)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=4)
    labels = (r"$g^\perp = 0$", r"$g^\perp = g^\parallel$", r"$g^\perp = \sqrt{2} g^\parallel$")
    for (_, rows), color, label in zip(ground.groupby("anisotropy"), (GRAY, RUST, BLUE), labels):
        for ax, column in zip(axes[1:], ("E", "mz")):
            ax.plot(rows["field"], rows[column], color=color, label=label)
            ax.plot(rows["field"], rows[f"exact_{column}"], color=color, ls="none", marker="o", mfc="none")
    axes[1].set(xlabel="$h_z$", ylabel="ground-state energy", title="(b) circles: exact")
    axes[2].set(xlabel="$h_z$", ylabel=r"$\langle \sigma_z \rangle$", title="(c) circles: exact")
    axes[1].legend(loc="lower right", fontsize=6.5)
    return fig


def heavy_atoms(gaussian: xr.Dataset, static: xr.Dataset, mobile: xr.Dataset) -> Figure:
    """Infinitely heavy atoms in the Gaussian state and exactly, beside rubidium in the Gaussian state."""
    rows = [["a0", "b"], ["a0", "b"], ["a1", "b"], ["a1", "c"], ["a2", "c"], ["a2", "c"]]
    fig, axes = plt.subplot_mosaic(rows, figsize=(6.3, 5.0))
    others = plt.cm.cool(np.linspace(0.0, 1.0, 3))
    for k, (density, (color, _)) in enumerate(LETTER.items()):
        exact, runs = pick(static, density), gaussian.isel(run=np.flatnonzero(gaussian["density"] == density))
        usual, ax = runs.isel(run=0), axes[f"a{k}"]
        ax.plot(exact["t"], exact["mz"], color=INK, lw=1.8, label=f"{HEAVY}, exact")
        ax.plot(usual["t"], usual["mz"], color=color, label=f"{HEAVY}, Gaussian state")
        ax.plot(mobile["t"], mobile["mz"].sel(density=density), color=color, ls=":", label="rubidium, Gaussian state")
        ax.set(xlim=(0, 0.1), ylim=(-0.15, 1.05), ylabel=MZ, title=name(density))
        axes["c"].plot(usual["omega"], 1e3 * usual["A"], color=color)
        axes["c"].plot(exact["omega"], 1e3 * exact["A"], color=color, ls="--")
        if density == 1.8:
            for run, shade in zip((runs.isel(run=j) for j in range(1, 4)), others):
                axes["b"].plot(run["t"], run["mz"], color=shade, label=rf"$\lambda = {float(run['penalty']):.0f}$ kHz")
            axes["b"].plot(exact["t"], exact["mz"], color=INK, lw=1.8, label="exact")
    fig.legend(*axes["a0"].get_legend_handles_labels(), loc="outside upper left", ncols=3)
    axes["a2"].set_xlabel(TIME)
    axes["b"].set(xlim=(0, 0.1), ylim=(-0.5, 1.05), xlabel=TIME, ylabel=MZ, title=f"other penalties, {name(1.8)}")
    axes["b"].legend(loc="lower right", ncols=2)
    axes["c"].set(xlim=(-600, 50), ylim=(0, None), xlabel=FREQUENCY, ylabel=ABSORPTION, title="dashed: exact")
    return fig


FIGURES = {
    "1905_08523_fig2_mobile_vs_static": (mobile_and_static, "su2_densities.nc", "static_atoms.nc"),
    "1905_08523_fig3_autocorr": (autocorrelation, "autocorrelation.nc", "bath.nc"),
    "1905_08523_fig4_mz_spectrum": (precession, "su2_densities.nc", "su2_fields.nc"),
    "1905_08523_fig5_aniso_scaling": (anisotropic, "xxz_densities.nc", "xxz_fields.nc", "xxz_fields_weak_penalty.nc"),
    "1905_09615_fig1_ramsey_spectra": (ramsey, "xxz_densities.nc"),
    "1905_09615_fig2_rev_compare": (noninteracting, "su2_densities.nc", "autocorrelation.nc"),
    "1905_09615_fig3_spin_density": (spin_dynamics, "xxz_densities.nc"),
    "1905_09615_fig4_zeeman": (zeeman, "xxz_fields.nc"),
    "1905_09615_fig5_static_mc": (static_atoms, "static_atoms.nc"),
    "1905_09615_appfig1_bath": (bound_states, "bath.nc"),
    "basis_convergence": (radial_modes, "basis.nc"),
    "fig4_validation_and_ground": (two_modes, "two_modes.csv", "two_modes_ground.csv"),
    "heavy_atoms": (heavy_atoms, "heavy_atoms.nc", "static_atoms.nc", "su2_densities.nc"),
}


def frame(fig: Figure) -> None:
    """Closed frames with ticks inside, as in the papers."""
    for ax in fig.axes:
        if ax.name != "3d":
            box_spines(ax)
            ax.tick_params(direction="in", top=True, right=ax.get_yaxis().get_label_position() == "left")
