r"""Figures 1–6 of `arXiv:2204.02923` and the thermal states, drawn from the tables of this folder.

Every panel is a function of its axes and a table, a data frame with the columns of the CSV file. `FILES` and `PICTURES`
arrange them.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps

from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST, TEAL

SIZES = {20: (GOLD, "^"), 30: (GOLD, "^"), 50: (TEAL, "s"), 100: (BLUE, "o"), 150: (RUST, "v"), 200: (PLUM, "D")}
GAIN_FIELDS = {1.5: (RUST, "D"), 2.0: (GOLD, "s"), 1.0: (TEAL, "o"), 3.0: (BLUE, "^"), 0.1: (GRAY, "v")}
THERMAL_FIELDS = {0.5: RUST, 1.2: BLUE}
FIELD = r"Transverse field $g / J$"
OPEN = {"mfc": "white", "ms": 3.8, "capsize": 1.5, "elinewidth": 0.6}
FILLED = {"ms": 3.3, "lw": 1.15, "capsize": 1.5, "elinewidth": 0.6}


def entropy_profile(L, N, C, B):
    r"""Eq. (6), $S_2 = A \ln(1 + B \sin(\pi L / N) / \pi)$ with $A = C N / B$. Its slope at small $L / N$ is $C$."""
    return C * N / B * np.log1p(B * np.sin(np.pi * np.asarray(L) / N) / np.pi)


def shades(name, values):
    """Colors from light to dark."""
    return dict(zip(values, colormaps[name](np.linspace(0.45, 0.95, len(values)))))


def groups(table, key):
    return ((value, part.sort_values("g")) for value, part in table.groupby(key))


def transition(ax, g, method, relation, y, side="left", height=1.0):
    """Mark the field below which the spins of a method order along z, up to a `height` in units of the panel."""
    ax.axvline(g, ymax=height, color=RUST, lw=0.9, ls="--", alpha=0.8)
    text = rf"$g_c^{{\mathrm{{{method}}}}} {relation} {g:g}$"
    ax.text(g + (0.03 if side == "left" else -0.03), y, text, fontsize=8, ha=side, color=RUST)


def compare(ax, table, x, y, key, colors, methods=("ED", "GCS", "CS")):
    """Exact results as lines, GCS as symbols and CS as dotted lines, with one color for every value of `key`."""
    for value, color in colors.items():
        rows = table[table[key] == value].sort_values(x)
        exact, dressed, product = (rows[rows["method"] == method] for method in methods)
        ax.plot(exact[x], exact[y], color=color, lw=1.4, label=f"${key} = {value:g}$")
        ax.errorbar(dressed[x], dressed[y], dressed[f"{y}_se"], fmt="o", color=color, **OPEN)
        ax.plot(product[x], product[y], ":", color=color, lw=1.0)
    ax.plot([], [], color=INK, lw=1.4, label="ED")
    ax.plot([], [], "o", color=INK, mfc="white", ms=3.8, label="GCS")
    ax.plot([], [], ":", color=INK, lw=1.0, label="CS")


# --- Ground states ---


def energy_errors(ax, table):
    """Fig. 1."""
    main = table[table["panel"] == "main"]
    sizes = sorted(main["N"].unique())
    for method, colors, marker in (("CS", "Oranges", "s"), ("GCS", "Blues", "o")):
        for N, color in shades(colors, sizes).items():
            rows = main[(main["method"] == method) & (main["N"] == N)].sort_values("g")
            label = f"{method}, $N = {N}$"
            ax.errorbar(rows["g"], rows["eps"], rows["eps_se"], color=color, marker=marker, label=label, **OPEN)
    ax.axhline(0, color=GRAY, lw=0.6, ls=":")
    transition(ax, 1.5, "GCS", r"\approx", 0.0014, height=0.5)
    transition(ax, 2.0, "CS", "=", 0.0014, height=0.5)
    ax.set(xlabel=FIELD, ylabel=r"Energy error $\epsilon$")
    ax.set(xlim=(-0.06, 3.08), ylim=(-0.0015, 1.65 * main["eps"].max()))
    ax.legend(loc="upper left", ncol=2, columnspacing=1.0, fontsize=7)

    inset = ax.inset_axes([0.53, 0.54, 0.46, 0.44])
    gain = table[table["panel"] == "inset_scaling"].sort_values("N")
    for g, (color, marker) in GAIN_FIELDS.items():
        rows = gain[gain["g"] == g]
        y, error = rows["dE_cs_gcs_per_spin"], rows["dE_cs_gcs_se"]
        inset.errorbar(rows["N"], y, error, color=color, marker=marker, label=f"$g = {g:g}$", ms=3, lw=1.0)
    N = np.linspace(8, 105, 100)
    inset.plot(N, (N - 1) / N / 24, "--", lw=0.85, color=INK, label="PT, $g = 3$")
    inset.set_xscale("log")
    inset.set(xlabel="$N$", ylabel=r"$(E_{\mathrm{CS}} - E_{\mathrm{GCS}}) / N$", xlim=(7.2, 115))
    inset.set(ylim=(-0.005, 1.45 * gain["dE_cs_gcs_per_spin"].max()), xticks=[8, 16, 32, 64, 100])
    inset.xaxis.set_major_formatter("{x:g}")
    inset.xaxis.set_minor_formatter("")
    inset.tick_params(labelsize=7)
    inset.legend(fontsize=6.4, ncol=3, loc="upper left", handlelength=1.1, columnspacing=0.6)


def susceptibility(ax, table):
    """Fig. 2, left."""
    rows = table[table["panel"] == "left_ed_compare"]
    sizes = sorted(rows["N"].unique())
    compare(ax, rows, "g", "chi_sg", "N", shades("Blues", sizes))
    ax.axhline(1, color=GRAY, lw=0.6, ls="--")
    ax.set(xlabel=FIELD, ylabel=r"Susceptibility $\chi_{\mathrm{sg}}$", xlim=(-0.06, 3.06))
    ax.set(ylim=(0.5, 1.05 * rows["chi_sg"].max()))
    ax.legend(loc="upper right", ncol=2, fontsize=8)


def susceptibility_per_spin(ax, table, method):
    """Fig. 2, right."""
    rows = table[(table["panel"] == "right_zoom") & (table["method"] == method)]
    for N, part in groups(rows, "N"):
        color, marker = SIZES[N]
        y, error = part["chi_sg_per_N"], part["chi_sg_per_N_se"]
        ax.errorbar(part["g"], y, error, color=color, marker=marker, label=f"$N = {N}$", **FILLED)
    top = 1.14 * rows["chi_sg_per_N"].max()
    if method == "GCS":
        transition(ax, 1.5, "GCS", r"\approx", 0.8 * top)
    else:
        transition(ax, 2.0, "CS", "=", 0.8 * top, side="right")
        ax.set_xlabel(FIELD)
    ax.set(ylabel=r"$\chi_{\mathrm{sg}} / N$", xlim=(0.97, 2.33), ylim=(0, top))
    ax.legend(loc="upper right", fontsize=7.5)


def entropy(ax, table):
    """Fig. 3, top: GCS at g = 1."""
    rows = table[table["ensemble"] == "QSK_GCS_g1"]
    for N, part in rows.groupby("N"):
        C, B = part[["C_fit", "B_fit"]].iloc[0]
        L = np.linspace(0, N, 200)
        color, label = SIZES[N][0], f"$N = {N}$, $C = {C:.3f}$"
        ax.plot(L, entropy_profile(L, N, C, B), color=color, lw=1.15)
        ax.errorbar(part["L"], part["S2_bits"], part["S2_se"], fmt="o", color=color, label=label, **OPEN | {"ms": 3})
    ax.set(xlabel="Subsystem size $L$", ylabel="$S_2(L; N)$ [bits]")
    ax.set(xlim=(-1, rows["N"].max() + 2), ylim=(-0.05, 1.18 * rows["S2_bits"].max()))
    ax.legend(loc="upper right", fontsize=7.5)


def graph_state_entropy(ax, table):
    """Fig. 3, bottom: random graph states with the variance 1/(2N) of the figure and 1/N of the text."""
    styles = {"WGS_GOE_1over2N": ("-", 1.2, "1/(2N)"), "WGS_text_1overN": ("--", 0.95, "1/N")}
    for ensemble, (style, width, variance) in styles.items():
        rows = table[table["ensemble"] == ensemble]
        for N, part in rows.groupby("N"):
            C, B = part[["C_fit", "B_fit"]].iloc[0]
            L = np.linspace(0, N, 200)
            ax.plot(L, entropy_profile(L, N, C, B), style, color=SIZES[N][0], lw=width)
            if style == "-":
                ax.plot(part["L"], part["S2_bits"], "o", color=SIZES[N][0], mfc="white", ms=2.8, label=f"$N = {N}$")
        C = rows.loc[rows["N"].idxmax(), "C_fit"]
        ax.plot([], [], style, color=INK, lw=width, label=f"variance ${variance}$, $C = {C:.3f}$")
    ax.set(xlabel="Subsystem size $L$", ylabel="$S_2(L; N)$ [bits]")
    ax.set(xlim=(-2, rows["N"].max() + 4), ylim=(-0.2, 1.4 * rows["S2_bits"].max()))
    ax.legend(loc="upper left", fontsize=6.7, ncol=2, columnspacing=0.8)


def entropy_slope(ax, table):
    """Fig. 4."""
    for N, rows in groups(table, "N"):
        color, marker = SIZES[N]
        ax.errorbar(rows["g"], rows["C_bits"], rows["C_se"], color=color, marker=marker, label=f"$N = {N}$", **FILLED)
    g = np.linspace(1.65, 3.0, 100)
    ax.plot(g, -np.log2((1 + np.exp(-0.25 / g**2)) / 2), "--", color=INK, lw=1.0, label="Strong field")
    top = 1.28 * table["C_bits"].max()
    transition(ax, 1.5, "GCS", r"\approx", 0.9 * top, side="right")
    ax.set(xlabel=FIELD, ylabel="Entropy slope $C(N)$ [bits/spin]", xlim=(-0.06, 3.06), ylim=(-0.004, top))
    ax.legend(loc="upper right", fontsize=7.6)


def second_axis(ax, color):
    """Axis on the right side."""
    right = ax.twinx()
    right.spines["right"].set(visible=True, color=color)
    return right


def longitudinal_fields(ax, table):
    """Fig. 5: susceptibility (left axis) and slope of the entropy (right axis)."""
    rows = table[table["panel"] == "fig5_finite_h"]
    fields = sorted(rows["h"].unique())
    colors = colormaps["Greens"](0.88), colormaps["Blues"](0.88)
    axes = ax, second_axis(ax, colors[1])
    curves = (("chi_sg_per_N", "s", "Greens"), ("C_bits", "o", "Blues"))
    labels = r"$\chi_{\mathrm{sg}} / N$", "Entropy slope $C(N)$ [bits/spin]"
    for axis, (column, marker, name), color, label in zip(axes, curves, colors, labels):
        style = {"marker": marker, "mfc": "white", "ms": 3, "mew": 0.85, "lw": 1.15}
        for h, shade in zip(fields, np.linspace(0.92, 0.3, len(fields))):
            part = rows[rows["h"] == h].sort_values("g")
            axis.plot(part["g"], part[column], color=colormaps[name](shade), zorder=3 - h, **style)
        axis.set_ylabel(label, color=color)
        axis.tick_params(axis="y", colors=color)
    ax.spines["left"].set_color(colors[0])
    ax.set(xlabel=FIELD, xlim=(-0.06, 3.06), ylim=(-0.03, 1.07))
    axes[1].set_ylim(-0.004, 1.16 * rows["C_bits"].max())
    axes[1].text(0.97, 0.95, rf"$h / J = {fields[0]:g}$ (dark) to ${fields[-1]:g}$ (light)", ha="right", va="top",
                 fontsize=7.5, transform=ax.transAxes)


def magnetization(ax, table):
    """Fig. 6."""
    rows = table[table["panel"] == "figS1_Mx"]
    sizes = sorted(rows["N"].unique())
    compare(ax, rows, "g", "M_x", "N", shades("Blues", sizes))
    ax.set(xlabel=FIELD, ylabel="Transverse magnetization $M_x$", xlim=(-0.06, 3.06), ylim=(-0.3, 1.05 * max(sizes)))
    ax.legend(loc="lower right", ncol=2, fontsize=8)


# --- Thermal states ---

THERMAL_METHODS = ("ThermalED", "ThermalChartB", "ThermalCS")


def free_energy(ax, table):
    """Free energy (left axis) and entropy (right axis) of eight spins."""
    compare(ax, table, "T", "F_per_spin", "g", THERMAL_FIELDS, THERMAL_METHODS)
    right = second_axis(ax, GRAY)
    for g, color in THERMAL_FIELDS.items():
        rows = table[table["g"] == g].sort_values("T")
        exact, dressed = (rows[rows["method"] == method] for method in THERMAL_METHODS[:2])
        right.plot(exact["T"], exact["S_per_spin"], "--", color=color, lw=1.0, alpha=0.8)
        right.plot(dressed["T"], dressed["S_per_spin"], "^", color=color, ms=3.1, alpha=0.85)
    right.axhline(np.log(2), color=GRAY, ls=":", lw=0.65)
    right.text(3.04, np.log(2) + 0.015, r"$\ln 2$", fontsize=7.5, ha="right", color=GRAY)
    right.set(ylabel=r"Entropy $S / N$ (dashed, $\triangle$)", ylim=(-0.03, 0.8))
    ax.set(xlabel="Temperature $T / J$", ylabel=r"Free energy $F / N$ (solid, $\circ$)", xlim=(0.05, 3.12))
    ax.set_ylim(-2.58, -0.62)
    ax.legend(loc="lower center", fontsize=7.5, ncol=2)


def thermal_susceptibility(ax, table):
    compare(ax, table, "T", "chi_sg", "g", THERMAL_FIELDS, THERMAL_METHODS)
    ax.axhline(1, color=GRAY, lw=0.65, ls="--")
    ax.set(xlabel="Temperature $T / J$", ylabel=r"Susceptibility $\chi_{\mathrm{sg}}$", xlim=(0.05, 3.12))
    ax.set_ylim(0.8, 1.12 * table["chi_sg"].max())
    ax.legend(loc="upper right", fontsize=7.5)


# --- Arrangement ---

# A panel is a function, the name of its table and further arguments.
SUSCEPTIBILITY_PANELS = [
    (susceptibility, "fig2_chi_sg"),
    (susceptibility_per_spin, "fig2_chi_sg", "GCS"),
    (susceptibility_per_spin, "fig2_chi_sg", "CS"),
]
ENTROPY_PANELS = [(entropy, "fig3_entropy"), (graph_state_entropy, "fig3_entropy")]
SLOPE_PANELS = [(entropy_slope, "fig4_C_vs_g")]
FIELD_PANELS = [(longitudinal_fields, "fig5_finite_h"), (magnetization, "fig5_finite_h")]
THERMAL_PANELS = [(free_energy, "thermal_qsk"), (thermal_susceptibility, "thermal_qsk")]

# Panels a, b, ... and arguments of `plt.subplot_mosaic` for the figures in this folder and the pictures of the website
SHARED = {
    "fig1_energy": ([(energy_errors, "fig1_energy")], {"mosaic": "a", "figsize": (7.4, 4.7)}),
    "fig2_chi_sg": (SUSCEPTIBILITY_PANELS, {"mosaic": "ab;ac", "figsize": (9.4, 4.7), "width_ratios": [1.12, 1]}),
}
FILES = SHARED | {
    "fig3_4_entropy": (ENTROPY_PANELS + SLOPE_PANELS, {"mosaic": "ac;bc", "figsize": (10.2, 5.8)}),
    "fig5_finite_h_and_thermal": (FIELD_PANELS + THERMAL_PANELS, {"mosaic": "ab;cd", "figsize": (10.4, 6.9)}),
}
PICTURES = SHARED | {
    "fig3_entropy": (ENTROPY_PANELS, {"mosaic": "a;b", "figsize": (6.4, 5.4)}),
    "fig4_C_vs_g": (SLOPE_PANELS, {"mosaic": "a", "figsize": (7.0, 3.6)}),
    "fig5_finite_h": (FIELD_PANELS[:1], {"mosaic": "a", "figsize": (6.4, 3.9)}),
    "figS1_magnetization": (FIELD_PANELS[1:], {"mosaic": "a", "figsize": (6.4, 3.9)}),
    "fig_thermal_chart_b": (THERMAL_PANELS, {"mosaic": "ab", "figsize": (10.2, 3.6)}),
}


def draw(figures, tables):
    """Yield the name and the figure for every entry of `FILES` or `PICTURES` whose tables are all there."""
    for name, (panels, layout) in figures.items():
        if missing := {table for _, table, *_ in panels} - set(tables):
            print(f"{name}: no table {', '.join(sorted(missing))}")
            continue
        fig, axes = plt.subplot_mosaic(**layout)
        for letter, (draw_panel, table, *arguments) in zip("abcd", panels):
            draw_panel(axes[letter], tables[table], *arguments)
            if len(axes) > 1:
                axes[letter].set_title(f"({letter})", loc="left", fontsize=10)
        yield name, fig
