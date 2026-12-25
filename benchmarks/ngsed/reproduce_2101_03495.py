r"""The numerical figures (2 to 8) of `2101.03495`: light pulses on the doped Hubbard–Holstein model.

The paper removes two electrons from $4 \times 4$ sites (1.31e8 electronic states). Here two electrons are removed from
8 sites (3,136 states), and Fig. 5 is for 8 sites at half filling. The pulses act on the solution with charge order at
$(\pi, \pi)$. It is not the lowest state of this cluster, from which `pump_start_2101.pdf` shows the same pulses.

Writes the arrays in `data_2101/`, the figures `fig*_2101_*.pdf` and the pictures of the documentation. The paper does
not give the width of the pulse in Fig. 5, and `--check-fig5-widths` only prints what three widths lead to. Run from
the repository root::

    python benchmarks/ngsed/reproduce_2101_03495.py --workers 8
    python benchmarks/ngsed/reproduce_2101_03495.py --stage collect
    python benchmarks/ngsed/reproduce_2101_03495.py --check-fig5-widths
"""

from copy import replace
from itertools import product
import sys

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
import xarray as xr

from gaussianx import plotting
from gaussianx.experiment import Run, read_arrays, sweep_cli, write_arrays
from gaussianx.observable.spectra import hann_amplitude

from hubbard_holstein import HERE, RUNS, Point, Pulse, cluster, compute, save_figures, table

DATA = HERE / "data_2101"
FILES = {  # of the pulses with several amplitudes and frequencies, by the start of the ground state
    "cdw": ("pump_sweep_tilted_8", "fig4_freq_tilted_8"),
    "search": ("pump_lowest_tilted_8", "fig4_freq_lowest_tilted_8"),
}
U, LAMBDA = np.linspace(0.0, 10.0, 11).tolist(), np.linspace(0.0, 5.0, 11).tolist()
CUT = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.5, 6.0, 6.2, 6.4, 6.6, 6.8, 6.9, 7.0, 7.1, 7.2, 7.4, 7.6, 8.0, 8.5, 9.0, 10.0]
PUMPED = (6.6, 7.0)
AMPLITUDES = [k / 10 for k in range(1, 11)]
FREQUENCIES = [float(k) for k in range(1, 11)]


def doped(u: float, lam: float = 4.0, start: str = "search") -> Point:
    return Point(n_up=3, n_dn=3, u=u, lam=lam, omega=1.0, start=start)


def pulse(u: float, start: str, A0: float, Omega: float, end: float) -> Pulse:
    grid = dict(begin=-10.0, dt=0.025, steps=round((end + 10.0) / 0.025), stride=8)
    return Pulse(initial=doped(u, start=start), A0=A0, Omega=Omega, **grid)


def amplitudes(start: str) -> list[Pulse]:
    return [pulse(u, start, A0, 4.0, end=50.0) for u, A0 in product(PUMPED, AMPLITUDES)]


def frequencies(start: str) -> list[Pulse]:
    return [pulse(7.0, start, 0.8, Omega, end=40.0) for Omega in FREQUENCIES]


half_filled = Point(u=8.0, lam=0.2, omega=5.0)  # g = 1
eight_sites = Pulse(initial=half_filled, begin=-14.0, dt=0.02, steps=1500, stride=2, A0=0.4, Omega=5.0)
four_sites = Pulse(
    initial=replace(half_filled, cluster="square_2x2", n_up=2, n_dn=2),
    begin=0.0, dt=0.02, steps=350, stride=5, A0=0.4, Omega=5.0, sigma=1.5, center=3.5,
)  # fmt: skip
exact_phonons = replace(four_sites, initial=replace(four_sites.initial, max_phonons=5))
jump = Pulse(initial=replace(half_filled, u=6.0), u=8.0, begin=0.0, dt=0.01, steps=200, stride=5)
GRID = {
    "fig2a": [doped(u, lam) for lam, u in product(LAMBDA, U)],
    "fig2b": [doped(u, start=start) for start in FILES for u in CUT],
    "amplitudes": [run for start in FILES for run in amplitudes(start)],
    "frequencies": [run for start in FILES for run in frequencies(start)],
    "fig5": [eight_sites, four_sites, exact_phonons, jump],
}

# Arrays. The paper does not normalize the pairs of `P_d` as singlets, which halves their correlations.


def equilibrium_arrays(root) -> xr.Dataset:
    columns = {"m_z2": "mz2", "n_d": "nd", "E_per_site": "e"}
    plane = table(GRID["fig2a"], root).pivot(index="lambda", columns="u", values=[*columns])
    cuts = table(GRID["fig2b"], root).pivot(index="start", columns="u", values=[*columns])
    arrays = {"us_map": ("u", U), "lams_map": ("lam", LAMBDA), "us_cut": ("u_cut", CUT)}
    for column, name in columns.items():
        arrays[f"{name}_map"] = (("lam", "u"), plane[column].to_numpy())
        arrays[f"{name}_cut_cdw"] = ("u_cut", cuts[column].loc["cdw"].to_numpy())
        arrays[f"{name}_cut_gl"] = ("u_cut", cuts[column].loc["search"].to_numpy())
    return xr.Dataset(arrays)


def amplitude_arrays(start: str, root) -> xr.Dataset:
    lattice = cluster("tilted_8")
    runs = [Run.of(pulse, root).load_arrays() for pulse in amplitudes(start)]

    def stack(name: str) -> np.ndarray:
        return np.stack([run[name] for run in runs]).reshape(len(PUMPED), len(AMPLITUDES), *runs[0][name].shape)

    def charge_length(N_q):
        return lattice.correlation_length(N_q, lattice.q_idx_pi)

    def at_distance(P_q):
        return lattice.momentum_to_real_matrix(P_q)[:, 0].real

    times, shown, moments = runs[0]["t"], (0.5, 1.0), (-10.0, -3.0, 0.0, 3.0)
    pairs = stack("P_d_k")[:, [AMPLITUDES.index(A0) for A0 in shown]] / 2
    pairs = pairs[:, :, [np.abs(times - t).argmin() for t in moments]]
    at_time, at_momentum = ("u", "A0", "t"), ("u", "A0", "t", "q")
    return xr.Dataset({
        "u_sets": ("u", [*PUMPED]),
        "A0_list": ("A0", AMPLITUDES),
        "times": ("t", times),
        "q_grid": (("q", "xy"), lattice.q_grid),
        "e0": ("u", stack("E_per_site")[:, 0, 0]),
        "N_q": (at_momentum, stack("N_q")),
        "S_q": (at_momentum, stack("S_q")),
        "P_d": (at_time, stack("P_d") / 2),
        "xi_d": (at_time, stack("xi_d")),
        "xi_c": (at_time, jnp.vectorize(charge_length, signature="(q)->()")(stack("N_q"))),
        "snap_A0s": ("snap_A0", [*shown]),
        "snap_times": ("snap_t", [*moments]),
        "real_snaps": (("u", "snap_A0", "snap_t", "site"), jnp.vectorize(at_distance, signature="(q)->(r)")(pairs)),
    })


def frequency_arrays(start: str, root) -> xr.Dataset:
    runs = [Run.of(pulse, root).load_arrays() for pulse in frequencies(start)]
    scales = {"N_pi": 1.0, "P_d": 0.5, "xi_d": 1.0}
    arrays = {name: (("Omega", "t"), scale * np.stack([run[name] for run in runs])) for name, scale in scales.items()}
    return xr.Dataset(arrays | {"Omegas": ("Omega", FREQUENCIES), "times": ("t", runs[0]["t"])})


def check_arrays(root) -> xr.Dataset:
    eight, four, exact, quench = (Run.of(run, root).load_arrays() for run in GRID["fig5"])
    energies = quench["E_per_site"]
    arrays = {"ts8": ("t8", eight["t"]), "ts4": ("t4", four["t"]), "E8": ("t8", eight["E_per_site"])}
    for label, axis, run in (("8", "t8", eight), ("4_ng", "t4", four), ("4_ed", "t4", exact)):
        for name, values in (("Npi", run["N_pi"]), ("Spi", run["S_pi"]), ("Pd", run["P_d"] / 2), ("Ps", run["P_s"])):
            arrays[name + label] = (axis, values)
    return xr.Dataset(arrays | {"max_dE_undriven": np.abs(energies - energies[0]).max()})


def collect(root) -> None:
    with jax.enable_x64():
        files = {"fig2_eq_tilted_8": equilibrium_arrays(root), "fig5_ed_benchmark": check_arrays(root)}
        for start, (by_amplitude, by_frequency) in FILES.items():
            files[by_amplitude], files[by_frequency] = amplitude_arrays(start, root), frequency_arrays(start, root)
    for name, arrays in files.items():
        write_arrays(DATA / f"{name}.nc", arrays)


def check_fig5_widths() -> None:
    """Extrema and late-time pair correlations of the pulse of Fig. 5 for three widths and two time steps."""
    print("sigma  dt    max N    min S    max Pd   max Ps   Ps span [8, 15.5]")
    for sigma, dt in ((2.0, 0.02), (2.5, 0.02), (3.0, 0.02), (3.0, 0.01)):
        _, run = compute(replace(eight_sites, sigma=sigma, dt=dt, steps=round(30.0 / dt)), None)
        late = run["P_s"][(run["t"] >= 8.0) & (run["t"] <= 15.5)]
        values = (run["N_pi"].max(), run["S_pi"].min(), run["P_d"].max() / 2, run["P_s"].max(), np.ptp(late))
        print(f"{sigma:.1f}    {dt:.2f}  " + "  ".join(f"{value:.5f}" for value in values), flush=True)


# Figures

N_PI, S_PI, P_D = r"$N(\pi,\pi)$", r"$S(\pi,\pi)$", r"$P^{(d)}$"
SHADES = {name: plt.get_cmap(name)(np.linspace(0.22, 0.95, len(AMPLITUDES))) for name in ("Blues", "Reds", "Greens")}
SLATE = "#334155"


def read(name: str) -> dict[str, np.ndarray]:
    return read_arrays(DATA / f"{name}.nc", as_dict=True)


def waveform(ax, start: float, end: float, center: float, height: float, Omega: float = 4.0) -> None:
    """The light pulse between two times, drawn around the ordinate `center` with an arrow at its end."""
    t = np.linspace(start, end - 0.04 * (end - start), 400)
    wave = center + height * np.exp(-0.5 * (t / 2.5) ** 2) * np.cos(Omega * t)
    ax.plot(t, wave, color="#556B70", lw=1.05, clip_on=False)
    arrow = dict(arrowstyle="-|>", color="#556B70", lw=1.0, mutation_scale=8)
    tail = (end - 0.06 * (end - start), center)
    ax.annotate("", xy=(end, center), xytext=tail, arrowprops=arrow, annotation_clip=False)


def by_amplitude(ax, times, curves, colors) -> None:
    """One curve per amplitude, with those for 0.5 and 1 stronger."""
    for k, (curve, color) in enumerate(zip(curves, colors)):
        ax.plot(times, curve, color=color, lw=1.25 if k in (4, 9) else 0.85)
    ax.set_xlim(-10, 50)


def amplitude_key(ax, position, colors) -> None:
    """Colors of the amplitudes in a small box."""
    box = ax.inset_axes(position)
    box.set(facecolor="white", xlim=(0, 1.15), ylim=(-0.15, 1.15), xticks=[], yticks=[])
    for y, color in zip(np.linspace(0.0, 1.0, len(colors)), colors):
        box.plot([0.08, 0.36], [y, y], color=color, lw=1.3)
    for x, y, text in ((0.42, 0.92, "$A_0=1$"), (0.55, 0.50, r"$\vdots$"), (0.42, 0.06, "$A_0=0.1$")):
        box.text(x, y, text, fontsize=6.5, va="center")
    plotting.box_spines(box, color=SLATE, linewidth=0.6)


def fig2():
    states, pumps = read("fig2_eq_tilted_8"), read("pump_sweep_tilted_8")
    fig = plt.figure(figsize=(10.2, 5.5))
    left, right = GridSpec(1, 2, width_ratios=[1.05, 2.25], wspace=0.22, figure=fig)
    ax_a, ax_b = left.subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.14).subplots(sharex=True)
    green, orange, red, blue = "#52796f", "#9a3412", "#b91c1c", "#1d4ed8"

    free = 0.75 * (1.0 - 0.75 / 2)  # moment of free electrons with 0.75 electrons per site
    moments = states["mz2_map"] - free
    moments[0, 0] = np.nan  # not fixed at u = lambda = 0, where the free electrons have a degenerate ground state
    colors = plt.get_cmap("coolwarm").with_extremes(bad="0.55")
    image = ax_a.imshow(
        moments, origin="lower", aspect="auto", extent=[-0.5, 10.5, -0.25, 5.25], cmap=colors, norm=Normalize(-0.5, 0.5)
    )
    for u, color in zip(PUMPED, ("#7da69e", "#c86d51")):
        ax_a.scatter([u], [4.0], s=32, facecolor=color, edgecolor="black", lw=0.8, zorder=5)
    ax_a.set(xlim=(0, 10), ylim=(0, 5), ylabel=r"$\lambda$")
    ax_a.text(0.04, 0.90, "(a)", transform=ax_a.transAxes, color="white", fontweight="bold", fontsize=9.5)
    ax_a.text(0.00, 1.08, r"$\langle m_z^2\rangle - \langle m_z^2\rangle_0$", transform=ax_a.transAxes, fontsize=7.8)
    bar = ax_a.inset_axes([0.50, 1.07, 0.48, 0.065])
    fig.colorbar(image, cax=bar, orientation="horizontal", ticks=[-0.5, 0.0, 0.5])
    bar.tick_params(labelsize=6.8, pad=1)

    u = states["us_cut"]
    near = (u > 5.9) & (u < 7.3)
    for name, marker, size, color, label in (
        ("mz2", "o", 3.4, red, r"$\langle m_z^2\rangle$ (global)"),
        ("nd", "s", 3.2, blue, r"$\langle n_d\rangle$ (global)"),
    ):
        lowest = dict(color=color, ms=size, mfc="white", mew=0.9, lw=1.1, label=label)
        ax_b.plot(u, states[f"{name}_cut_gl"], f"{marker}-", **lowest)
    for name, marker, color, label in (("mz2", "o", red, "CDW branch"), ("nd", "s", blue, None)):
        branch = dict(color=color, ms=2.8, lw=0.9, alpha=0.75, label=label)
        ax_b.plot(u[near], states[f"{name}_cut_cdw"][near], f"{marker}--", **branch)
    ax_b.axhline(free, color="#7f1d1d", ls=":", lw=0.9)
    ax_b.text(8.1, free - 0.08, r"$\langle m_z^2\rangle_0$", color="#7f1d1d", fontsize=7.5)
    for number, pumped, x, color in zip("12", PUMPED, (6.15, 7.25), (green, orange)):
        ax_b.axvline(pumped, color=color, ls="--", lw=0.9)
        circle = dict(boxstyle="circle,pad=0.15", fc="white", ec=color, lw=0.7)
        ax_b.text(x, 0.72, number, fontsize=7.5, color=color, bbox=circle)
    ax_b.set(ylim=(-0.02, 0.85), xlabel=r"$u$", ylabel=r"$\langle m_z^2\rangle,\ \langle n_d\rangle$")
    ax_b.text(0.04, 0.89, r"(b) $\lambda=4$", transform=ax_b.transAxes, fontsize=8.5, fontweight="bold")
    ax_b.legend(loc="center left", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.9)

    axes = right.subgridspec(3, 2, hspace=0.10, wspace=0.08).subplots(sharex=True, sharey="row")
    pi = cluster("tilted_8").q_idx_pi
    for row, tag, values, name, label in zip(
        axes, "cde", (pumps["N_q"][..., pi], pumps["S_q"][..., pi], pumps["P_d"]), SHADES, (N_PI, S_PI, P_D)
    ):
        low, high = values.min(), values.max()
        margin = max(high - low, 0.05)
        low, high = max(0.0, low - 0.12 * margin), high + 0.18 * margin
        for number, (ax, u, curves) in enumerate(zip(row, PUMPED, values), start=1):
            by_amplitude(ax, pumps["times"], curves, SHADES[name])
            height = 0.08 if tag == "c" else 0.86
            ax.text(0.03, height, f"({tag}{number})", transform=ax.transAxes, fontsize=8.5, fontweight="bold")
            if tag == "c":
                ax.text(0.97, 0.88, rf"$u={u:g},\ \lambda=4$", transform=ax.transAxes, ha="right", fontsize=8)
                waveform(ax, -10, 50, high + 0.09 * (high - low), 0.07 * (high - low))
        row[0].set(ylim=(low, high), ylabel=label)
        amplitude_key(row[1], [0.74, 0.25 if tag == "c" else 0.08, 0.23, 0.42], SHADES[name])
    for ax in axes[-1]:
        ax.set_xlabel(r"time $[t_h^{-1}]$")
    return fig


def plus_signs(ax, correlations, largest: float):
    """Correlations of d-wave pairs with a pair at the center, as one plus sign for each distance."""
    lattice = cluster("tilted_8")
    colors = ["#081d58", "#225ea8", "#6baed6", "#ffffff", "#f4a582", "#ca0020", "#4a0000"]
    scale = plt.cm.ScalarMappable(Normalize(-largest, largest), LinearSegmentedColormap.from_list("pairs", colors))
    w, L = 0.17, 0.47
    plus = np.array([(-w, -L), (w, -L), (w, -w), (L, -w), (L, w), (w, w),
                     (w, L), (-w, L), (-w, w), (-L, w), (-L, -w), (-w, -w)])  # fmt: skip
    ax.set_facecolor("#e9ecef")
    for distance in product(range(-2, 3), repeat=2):
        color = scale.to_rgba(correlations[lattice.translate(distance)[0]])
        ax.add_patch(Polygon(plus + distance, facecolor=color, edgecolor="#333333", lw=0.45))
    ax.set(xlim=(-2.55, 2.55), ylim=(-2.55, 2.55), aspect="equal", xticks=[], yticks=[])
    plotting.box_spines(ax, color=SLATE, linewidth=0.65)
    return scale


def fig3():
    pumps = read("pump_sweep_tilted_8")
    fig = plt.figure(figsize=(10.6, 5.8))
    left, right = GridSpec(1, 2, width_ratios=[1.15, 1.55], wspace=0.18, figure=fig)
    axes = left.subgridspec(2, 1, hspace=0.22).subplots(sharex=True)
    for ax, tag, u, lengths in zip(axes, "ab", PUMPED, pumps["xi_d"]):
        by_amplitude(ax, pumps["times"], lengths / lengths[0, 0], SHADES["Greens"])
        ax.set(ylim=(0.0, 1.18), ylabel=r"$\xi / \xi_0$")
        title = rf"({tag}) $u={u:g},\ \lambda=4$"
        ax.text(0.03, 0.89, title, transform=ax.transAxes, fontsize=8.5, fontweight="bold")
    waveform(axes[0], -10, 50, -0.11, 0.07)
    axes[1].set_xlabel(r"time $[t_h^{-1}]$")
    amplitude_key(axes[1], [0.74, 0.06, 0.23, 0.36], SHADES["Greens"])

    largest = np.percentile(np.abs(pumps["real_snaps"]), 99)
    largest = np.clip(np.round(1.1 * largest, 2), 0.06, 0.20)
    for part, tag, u, snapshots in zip(right.subgridspec(2, 1, hspace=0.22), "cd", PUMPED, pumps["real_snaps"]):
        cells = part.subgridspec(2, 4, width_ratios=[1.1, 1.0, 1.0, 1.0], wspace=0.12, hspace=0.24)
        ax = fig.add_subplot(cells[:, 0])
        scale = plus_signs(ax, snapshots[0, 0], largest)
        ax.set_title("equilibrium", fontsize=7.5, pad=3)
        ax.set(xticks=range(-2, 3), yticks=range(-2, 3))
        ax.tick_params(labelsize=6.5)
        label = r"$\langle\Delta^{(d)\dagger}_\mathbf{r}\Delta^{(d)}_\mathbf{0}\rangle$"
        title = f"({tag}) {label} ($u={u:g}$)"
        ax.text(-0.08, 1.24, title, transform=ax.transAxes, fontsize=8, fontweight="bold")
        for row, (A0, in_time) in enumerate(zip(("0.5", "1.0"), snapshots)):
            times = (r"-3\,t_h^{-1}", "0", r"3\,t_h^{-1}")
            for column, (t, correlations) in enumerate(zip(times, in_time[1:]), start=1):
                cell = fig.add_subplot(cells[row, column])
                plus_signs(cell, correlations, largest)
                if row == 0:
                    cell.set_xlabel(f"$t={t}$", fontsize=6.8, labelpad=2)
                if column == 1:
                    cell.set_ylabel(f"$A_0={A0}$", fontsize=7.0, labelpad=2)
    bar = ax.inset_axes([0.05, -0.34, 0.90, 0.08])
    fig.colorbar(scale, cax=bar, orientation="horizontal", ticks=[-largest, 0.0, largest])
    bar.tick_params(labelsize=6.5, pad=1)
    return fig


def fig4():
    runs = read("fig4_freq_tilted_8")
    times, late = runs["times"], (runs["times"] >= 10.0) & (runs["times"] <= 30.0)
    styles = [
        ("#ef4444", "--", 1.05), ("#dc2626", ":", 1.1), ("#d97706", ":", 1.15), ("#78350f", "-", 1.8),
        ("#4d7c0f", "-", 1.35), ("#15803d", "-", 1.15), ("#06b6d4", "-", 1.0), ("#3b82f6", "-", 0.95),
        ("#2563eb", "-", 0.9), ("#1e3a8a", "-", 0.85),
    ]  # fmt: skip
    fig = plt.figure(figsize=(10.2, 5.1))
    left, middle, right = GridSpec(1, 3, width_ratios=[1.45, 1.0, 1.0], wspace=0.28, figure=fig)
    axes = left.subgridspec(3, 1, hspace=0.12).subplots(sharex=True)
    for ax, tag, height, label, curves in (
        (axes[0], "a", 0.84, N_PI, runs["N_pi"]),
        (axes[1], "b", 0.84, P_D, runs["P_d"]),
        (axes[2], "c", 0.08, r"$\xi / \xi_0$", runs["xi_d"] / runs["xi_d"][0, 0]),
    ):
        for curve, (color, style, width) in zip(curves, styles):
            ax.plot(times, curve, color=color, ls=style, lw=width)
        ax.set_ylabel(label)
        ax.text(0.03, height, f"({tag})", transform=ax.transAxes, fontweight="bold", fontsize=9)
    largest = runs["N_pi"].max()
    waveform(axes[0], -10, 40, 1.12 * largest, 0.08 * largest)
    axes[0].set(xlim=(-10, 40), ylim=(0.0, 1.24 * largest))
    axes[2].set(ylim=(0.0, 1.15), xlabel=r"time $[t_h^{-1}]$")

    ax_d, ax_e = fig.add_subplot(middle), fig.add_subplot(right)
    ax_d.axhline(1.0, color=plotting.GRAY, ls="--", lw=1.0)
    for ax, name, marker, size, label, title in (
        (ax_d, "P_d", "o", 5.5, r"$P^{(d)} / P_0^{(d)}$", "(d) SC enhancement"),
        (ax_e, "xi_d", "s", 5.0, r"$\xi / \xi_0$", r"(e) $\xi$ reduction"),
    ):
        ratio = runs[name][:, late].mean(axis=1) / runs[name][:, 0]
        for k, (color, _, _) in enumerate(styles):
            ax.plot(FREQUENCIES[k : k + 2], ratio[k : k + 2], ":", color=color, lw=1.3)
            ax.plot(FREQUENCIES[k], ratio[k], marker, color=color, ms=size, zorder=4)
        ax.set(xlim=(0.2, 10.6), xlabel=r"pump frequency $\Omega\ [t_h]$", ylabel=label)
        ax.text(0.04, 0.93, title, transform=ax.transAxes, fontweight="bold", fontsize=8.5)
        volts = ax.twiny()  # for a hopping of 0.35 eV
        volts.set(xlim=(0.2 * 0.35, 10.6 * 0.35), xlabel=r"pump frequency $\Omega\ [\mathrm{eV}]$")
        volts.spines["top"].set_visible(True)
        if ax is ax_d:
            top = max(2.2, 1.18 * ratio.max())
            ax.set_ylim(0.0, top)
            for name, k, x, position, color in (
                ("800 nm", 3, 4.4, (5.2, min(0.85 * top, ratio[3] + 0.42)), "#78350f"),
                ("400 nm", 8, 8.9, (7.2, min(0.75 * top, ratio[8] + 0.45)), "#2563eb"),
            ):
                arrow = dict(arrowstyle="->", color=color, lw=1.0)
                ax.annotate(name, xy=(x, ratio[k]), xytext=position, arrowprops=arrow, fontsize=7.2, color=color)
    ax_e.set_ylim(0.0, 1.05)
    handles = [
        Line2D([], [], color=color, ls=style, lw=1.4, marker="s", ms=3.5, label=rf"$\Omega={Omega:g}t_h$")
        for Omega, (color, style, _) in zip(FREQUENCIES, styles)
    ]
    small = dict(ncol=2, fontsize=6.0, handlelength=1.4, columnspacing=0.6)
    ax_e.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", **small)
    return fig


def fig5():
    runs = read("fig5_ed_benchmark")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(5.8, 5.8), sharex=True, gridspec_kw={"hspace": 0.20})
    box = dict(frameon=True, facecolor="white")
    for ax, legend, *curves in (
        (
            top, "center right",
            ("Npi8", N_PI, "#1d4ed8", (0.1, 0.5), [0.1, 0.2, 0.3, 0.4, 0.5]),
            ("Spi8", S_PI, "#b91c1c", (2.4, 3.6), [2.4, 2.8, 3.2, 3.6]),
        ),
        (
            bottom, "upper left",
            ("Pd8", P_D, "#15803d", (0.60, 0.80), [0.6, 0.7, 0.8]),
            ("Ps8", r"$P^{(s)}$", "#9a3412", (0.0, 0.125), [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]),
        ),
    ):  # fmt: skip
        handles = []
        for side, axis, (name, label, color, limits, ticks) in zip(("left", "right"), (ax, ax.twinx()), curves):
            handles += axis.plot(runs["ts8"], runs[name], color=color, lw=1.15, label=f"TD-NGSED {label}")
            axis.set(ylim=limits, yticks=ticks)
            axis.set_ylabel(label, color=color)
            axis.tick_params(axis="y", colors=color)
            axis.spines[side].set(visible=True, color=color)
        ax.legend(handles=handles, loc=legend, fontsize=7.0, **box)
    top.set_xlim(-14, 16)
    top.set_title(r"8-site half-filled ($U=8t_h,\ \omega_0=5t_h,\ g=t_h,\ A_0=0.4,\ \Omega=5t_h$)", fontsize=8.2)
    waveform(top, -13.5, 15.5, 0.055, 0.032, Omega=5.0)
    bottom.set_xlabel(r"time $[t_h^{-1}]$")

    inset = bottom.inset_axes([0.55, 0.65, 0.42, 0.32], facecolor="white", zorder=10)
    plotting.box_spines(inset, color="#475569", linewidth=0.6)
    state, exact = runs["Spi4_ng"], runs["Spi4_ed"]
    inset.plot(runs["ts4"], state, color="#b91c1c", lw=1.1, label="TD-NGSED")
    inset.plot(runs["ts4"][::3], exact[::3], "o", color="#1d4ed8", mfc="white", ms=2.6, mew=0.8, label="Fock ED")
    difference = np.abs(state - exact).max()
    inset.set_title(rf"$2\times 2\ S(\pi,\pi)$ ($\max|\Delta|={difference:.1e}$)", fontsize=6.1, pad=2)
    inset.tick_params(labelsize=5.9)
    inset.set_xlabel(r"$t$", fontsize=5.9, labelpad=1)
    inset.legend(loc="lower right", fontsize=5.6, handlelength=1.0, framealpha=0.95, **box)
    return fig


def fig6():
    pumps, lattice = read("pump_sweep_tilted_8"), cluster("tilted_8")
    momenta = {
        r"(\pi/2,\pi/2)": (0.5, 0.5), r"(\pi,0)": (1.0, 0.0), r"(\pi/2,-\pi/2)": (0.5, -0.5), r"(0,\pi)": (0.0, 1.0),
    }  # fmt: skip
    indices = [lattice.momentum_index(np.pi * np.array(q)) for q in momenta.values()]
    spacing = {"hspace": 0.10, "wspace": 0.08}
    fig, axes = plt.subplots(4, 4, figsize=(10.5, 6.8), sharex=True, sharey=True, gridspec_kw=spacing)
    largest = max(1.0, 1.12 * pumps["N_q"][..., indices].max())
    rows = product(enumerate(PUMPED), (("N", "Blues"), ("S", "Reds")))
    for number, (row, ((set_, u), (name, colors))) in enumerate(zip(axes, rows)):
        for ax, q in zip(row, indices):
            by_amplitude(ax, pumps["times"], pumps[f"{name}_q"][set_, :, :, q], SHADES[colors])
        row[0].set_ylabel(rf"${name}_{{\mathbf{{q}}}}$")
        side = dict(transform=row[3].transAxes, rotation=90, va="center", ha="left", fontsize=8)
        row[3].text(1.04, 0.5, rf"$u={u:g},\ \lambda=4$", **side)
        if number >= 2:
            amplitude_key(row[3], [0.68, 0.52 if number == 2 else 0.06, 0.29, 0.44], SHADES[colors])
    axes[0, 0].set_ylim(0.0, largest)
    for ax, q in zip(axes[0], momenta):
        ax.set_title(rf"$\mathbf{{q}}={q}$", fontsize=8.5, pad=20)
        waveform(ax, -10, 50, 1.08 * largest, 0.045 * largest)
    for ax in axes[-1]:
        ax.set_xlabel(r"time $[t_h^{-1}]$")
    return fig


def fig7():
    pumps = read("pump_sweep_tilted_8")
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 4.7), sharex=True, gridspec_kw={"hspace": 0.10})
    for ax, u, lengths in zip(axes, PUMPED, pumps["xi_c"]):
        by_amplitude(ax, pumps["times"], lengths / lengths[0, 0], SHADES["Blues"])
        ax.set(ylim=(0.0, 1.20), ylabel=r"$\xi / \xi_0$")
        ax.text(0.03, 0.88, rf"$u={u:g},\ \lambda=4$", transform=ax.transAxes, fontsize=8.8, fontweight="bold")
    waveform(axes[0], -10, 50, 0.14, 0.08)
    axes[1].set_xlabel(r"time $[t_h^{-1}]$")
    amplitude_key(axes[1], [0.78, 0.07, 0.19, 0.42], SHADES["Blues"])
    return fig


def fig8():
    """Fourier amplitudes after the pulse, normalized such that an oscillation of unit amplitude gives 1."""
    pumps, pi = read("pump_sweep_tilted_8"), cluster("tilted_8").q_idx_pi
    after = pumps["times"] >= 5.0
    step, weight = pumps["times"][1] - pumps["times"][0], np.hanning(after.sum()).sum() / 2
    fig = plt.figure(figsize=(6.4, 4.6))
    grid = GridSpec(1, 5, width_ratios=[1.0, 1.0, 0.36, 1.0, 1.0], wspace=0.12, figure=fig)
    panels = product(enumerate(PUMPED), (("N_q", "charge"), ("S_q", "spin")))
    for column, ((set_, u), (name, label)) in zip((0, 1, 3, 4), panels):
        ax = fig.add_subplot(grid[column])
        omega, spectrum = hann_amplitude(jnp.asarray(pumps[name][set_, ..., pi][:, after]), step)
        shown = omega <= 10.0
        image = ax.imshow(
            spectrum[:, shown].T / weight, origin="lower", aspect="auto", extent=[0.05, 1.05, 0.0, omega[shown][-1]],
            cmap="hot_r", vmin=0.0, vmax=0.06, interpolation="nearest",
        )  # fmt: skip
        ax.spines[:].set(visible=True, linewidth=0.7)
        ax.set(xlim=(0.05, 1.05), ylim=(0.0, 10.0), xlabel=r"$A_0$")
        ax.set_xticks([0.5, 1.0], ["0.5", "1"])
        ax.tick_params(labelleft=column == 0)
        ax.text(0.06, 0.92, label, transform=ax.transAxes, fontsize=8.5, fontweight="bold")
        ax.set_title(f"$u={u:g}$", fontsize=8.0, pad=3)
    fig.axes[0].set_ylabel(r"$\omega\ [t_h]$")
    ax = fig.add_subplot(grid[2])
    ax.axis("off")
    bar = fig.colorbar(image, cax=ax.inset_axes([0.15, 0.44, 0.25, 0.50]), ticks=[0.0, 0.06])
    bar.ax.set_yticklabels(["0", "0.06"])
    bar.ax.tick_params(labelsize=7.5)
    arrow = dict(arrowstyle="-|>", color="#15803d", lw=1.4)  # at the frequency of the phonons
    ax.annotate("", xy=(0.02, 0.10), xytext=(0.45, 0.10), xycoords="axes fraction", arrowprops=arrow)
    vertical = dict(rotation=90, va="center", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(0.68, 0.12, "phonon", color="#15803d", transform=ax.transAxes, **vertical)
    return fig


@plotting.style()
def plot_starts() -> None:
    """Pulses on the solution with charge order (dashed) and on the lowest state of Fig. 2(b)."""
    cdw, lowest = (read(by_amplitude) for by_amplitude, _ in FILES.values())
    pi = cluster("tilted_8").q_idx_pi
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.6), sharex=True, layout="tight")
    for set_, (row, u, energy) in enumerate(zip(axes, PUMPED, lowest["e0"])):
        for ax, name, label in zip(row, ("N_q", "S_q", "P_d"), (N_PI, S_PI, P_D)):
            for A0, color in ((0.5, "#93c5fd"), (0.8, "#3b82f6"), (1.0, "#1e3a8a")):
                for data, line in ((cdw, dict(ls="--", lw=1.0)), (lowest, dict(lw=1.2, label=f"$A_0 = {A0:g}$"))):
                    curve = data[name][set_, AMPLITUDES.index(A0)]
                    ax.plot(data["times"], curve[:, pi] if curve.ndim == 2 else curve, color=color, **line)
            ax.set_ylabel(label)
        row[0].set_title(rf"$u = {u:g}$, $\lambda = 4$, lowest-state $E/N = {energy:.5f}$", fontsize=8, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel(r"time [$t_h^{-1}$]")
    axes[0, 0].plot([], [], "k--", lw=1.0, label="CDW-seeded start")
    axes[0, 0].plot([], [], "k-", lw=1.2, label="lowest state")
    axes[0, 0].legend(fontsize=7, frameon=False)
    plotting.savefig(fig, HERE / "pump_start_2101.pdf", close=True)


def plot() -> None:
    save_figures({
        "fig2_2101_dynamics": fig2,
        "fig3_2101_coherence": fig3,
        "fig4_2101_freq_dep": fig4,
        "fig5_2101_ed_benchmark": fig5,
        "fig6_2101_all_momenta": fig6,
        "fig7_2101_charge_coherence": fig7,
        "fig8_2101_fourier_spec": fig8,
    })
    plot_starts()


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-fig5-widths"]:
        check_fig5_widths()
    else:
        sweep_cli(GRID, compute, collect, RUNS, plot=plot)
