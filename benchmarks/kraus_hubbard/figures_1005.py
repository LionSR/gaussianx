"""Figs. 2 to 24 of `arXiv:1005.5284` with the shapes, places, limits, symbols and colors of the published figures.

The places of the frames are in points: left, upper, right and lower edges.
"""

from functools import partial

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from gaussianx import plotting

TRAP_LABELS = {V_t: rf"$V_t = {V_t:g}$" for V_t in (0.0, 0.05, 0.1, 0.25)}
INTERACTION_COLORS = dict(zip(range(1, 11), 2 * ["yellow", "lime", "blue", "red", "cyan"]))  # Figs. 8, 10, 11
MARKS = {"mfc": "none", "clip_on": False, "zorder": 3}


def page(width: float, height: float):
    """A figure with the shape of a published one, and a function that adds axes at the place of a published frame."""
    shape = (0, 0, width, height)
    fig = plotting.page_figure(shape, width=min(6.3, 1.12 * width / 72))
    return fig, partial(plotting.framed_axes, fig, page=shape)


def panel(add_axes, edges, xlabel="", ylabel="", size=13, **settings):
    """Labelled axes at the place of a published frame."""
    ax = add_axes(edges, **settings)
    ax.tick_params(labelsize=size, pad=3)
    ax.xaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_major_formatter("{x:g}")
    ax.set_xlabel(xlabel, fontsize=size + 1, labelpad=1)
    ax.set_ylabel(ylabel, fontsize=size + 1, labelpad=1, rotation=0, ha="right", va="center")
    return ax


def interaction(u: float) -> str:
    return f"u={u:g}".replace("-", "\N{MINUS SIGN}")


def legend(ax, corner, place, size=9, **settings):
    """Legend in a black frame."""
    box = ax.legend(
        loc=corner, bbox_to_anchor=place, borderaxespad=0, fontsize=size, frameon=True, fancybox=False, framealpha=1,
        edgecolor="black", **settings,
    )
    box.get_frame().set_linewidth(0.6)
    ax.add_artist(box)
    return box


def draw_fig2(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(405, 251)
    ax = panel(
        add_axes, (46.2, 10.9, 393.4, 215.2), "u", "E", xlim=(-10, 10), ylim=(-300, -150), xticks=range(-10, 11, 5),
        yticks=range(-300, -149, 50),
    )
    ax.plot("u", "exact", "-.", data=table, color="blue", lw=2, label=r"$E_\mathrm{exact}$")
    ax.plot("u", "descent", "^", data=table, color="magenta", ms=8, mew=0.7, label=r"$E_\mathrm{num}$", **MARKS)
    legend(ax, "upper left", (0.015, 0.98), 13, handlelength=2.6)
    return fig


def draw_fig3(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(417, 251)
    ax = panel(
        add_axes, (59.9, 11.5, 405.4, 214.7), r"$\mu$", r"$E(\mu)$",
        xlim=(0, 5), ylim=(-1400, 0), yticks=range(-1200, 1, 400),
    )
    styles = {-2: ("cyan", "red", "^"), -6: ("blue", "magenta", "v"), -10: ("black", "darkorange", "d")}
    symbols = []
    for u, (color, edge, marker) in styles.items():
        curve = table[table["u"] == u]
        ax.plot("mu", "exact", "--", data=curve, color=color, lw=2)
        style = {"color": edge, "ms": 8, "mew": 1.8, "label": interaction(u)}
        symbols += ax.plot("mu", "descent", marker, data=curve.dropna()[1:], **style, **MARKS)
    legend(ax, "lower right", (0.985, 0.025), 11, handles=symbols)
    return fig


def draw_fig4(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(407, 254)
    ax = panel(
        add_axes, (46.2, 10.9, 393.4, 215.2), r"$\beta$", "F",
        xlim=(0.4, 1.6), ylim=(-400, 0), yticks=range(-400, 1, 100),
    )
    lines = []
    for u, curve in reversed([*table.groupby("u")]):
        color = ("red", "lime", "magenta", "cyan", "black")[(-u - 1) // 2]
        dashes, marker = (":", "d") if u % 2 == 0 else ("-", "^")
        lines += ax.plot("beta", "exact", dashes, data=curve, color=color, lw=0.8, label=interaction(u))
        ax.plot("beta", "iterated", marker, data=curve[::10], color=color, ms=6, mew=0.7, **MARKS)
    legend(ax, "lower right", (0.78, 0.02), 10, handles=lines[:5], handlelength=3)
    legend(ax, "lower right", (0.99, 0.02), 10, handles=lines[5:], handlelength=3)
    return fig


def draw_fig5(table: pd.DataFrame, critical: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(388, 254)
    ax = panel(
        add_axes, (34.2, 11, 381.4, 215.2), r"$\beta$", "P", xlim=(0, 1.2), ylim=(0, 0.5), xticks=np.arange(6) / 5
    )
    colors = {-5: "red", -6: "lime", -7: "blue", -8: "cyan", -9: "magenta", -10: "black"}
    for (u, color), beta_c in zip(colors.items(), critical["beta_c"], strict=True):
        ax.plot("beta", "iterated", data=table[table["u"] == u], color=color, lw=1.8, label=interaction(u))
        ax.plot(beta_c, 0, "o", color=color, ms=7, mew=1.5, **MARKS)
    legend(ax, "lower left", (0.014, 0.02), 13, handles=ax.lines[::2])
    return fig


def grid(table: pd.DataFrame, value: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The interactions, the potentials and the values of a map."""
    values = table.pivot(index="mu", columns="u", values=value)
    return values.columns.values, values.index.values, values.values


def filled(ax, x, y, values, levels, cmap):
    """Filled contours without gaps between the bands."""
    bands = ax.contourf(x, y, values, levels, cmap=cmap)
    bands.set(edgecolor="face", linewidth=0.2)
    return bands


def color_bar(add_axes, colors, edges, ticks, size) -> None:
    axes = add_axes(edges)
    bar = axes.figure.colorbar(colors, cax=axes, format="{x:g}")
    bar.set_ticks(ticks)
    bar.ax.tick_params(labelsize=size)


def particle_lines(ax, x, y, particles, levels, size) -> None:
    lines = ax.contour(x, y, particles, levels, colors="white", linewidths=0.7)
    ax.clabel(lines, fmt="%d", fontsize=size)


def draw_fig6(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(366, 301)
    ax = panel(
        add_axes, (26.8, 11.1, 313.9, 267.5), "u", r"$\mu$", xlim=(-10, -1), ylim=(0, 5), xticks=range(-10, -1, 2)
    )
    u, mu, pairing = grid(table, "pairing")
    colors = filled(ax, u, mu, pairing, np.linspace(0, pairing.max(), 65), "jet")
    particle_lines(ax, *grid(table, "particles"), [50, 100, 150], 10)
    color_bar(add_axes, colors, (318.5, 11.1, 339.4, 267.5), np.arange(1, 9) / 20, 10)
    return fig


def draw_fig7(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(457, 278)
    ax = panel(
        add_axes, (42.3, 11.1, 444.2, 247.3), "u", "e(u)", 11, xlim=(0, 10), ylim=(0, 0.1), xticks=[2, 4, 8, 10],
        yticks=[0, 0.05, 0.1],
    )
    ax.yaxis.set_label_coords(-0.03, 0.62)
    for length, marker, color in ((8, "^", "magenta"), (10, "v", "blue"), (12, "o", "cyan")):
        face = {"mfc": color} if length == 12 else {}
        ax.plot(
            "u", "error", marker, data=table[table["L"] == length], color=color, ms=6 if face else 8, mew=1.5,
            label=f"$e_{{N_h = {length}}}$", **MARKS | face,
        )
    legend(ax, "upper right", (0.985, 0.98), 11)
    return fig


def interaction_lines(ax, table, value) -> None:
    """The ten curves of Figs. 8, 10 and 11."""
    for u, curve in table.groupby("u"):
        style = {"color": INTERACTION_COLORS[u], "marker": "s" if u < 6 else "d", "ms": 5 if u < 6 else 6}
        ax.plot("point", value, data=curve, ls=(0, (6, 5)), lw=0.7, mew=0.8, label=interaction(u), **style, **MARKS)


def draw_fig8(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(423, 235)
    ax = panel(add_axes, (47.2, 10.9, 394.4, 215.2), "", "n(k)", xlim=(0, 30), ylim=(0, 1), xticks=[0, 10, 20, 30])
    ax.set_xticklabels(["(0,0)", r"($\pi$,$\pi$)", r"($\pi$,0)", "(0,0)"])
    interaction_lines(ax, table, "n")
    legend(ax, "lower right", (0.985, 0.025), 9, handlelength=2.8)
    return fig


def draw_fig9(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(418, 254)
    ax = panel(add_axes, (57.2, 11, 404.4, 215.2), "u", "C(0)", xlim=(0, 10), ylim=(0.5, 1))
    ax.plot("u", "moment", "s--", data=table, color="magenta", lw=1.8, ms=7, mew=1.5, label="gFT", **MARKS)
    ax.plot("u", "monte_carlo", "d", data=table, color="blue", ms=8, mew=1.8, label="QMC", **MARKS)
    legend(ax, "upper left", (0.015, 0.975), 12, handlelength=3)
    return fig


def draw_fig10(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(421, 232)
    ax = panel(
        add_axes, (51.1, 10.9, 398.4, 215.2), "", "C(d)", xlim=(0, 15), ylim=(-1, 1), yticks=np.arange(-2, 3) / 2
    )
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xticklabels(["(0,0)", "(5,0)", "(5,5)", "(0,0)"])
    interaction_lines(ax, table, "C")
    legend(ax, "lower right", (0.985, 0.025), 9, handlelength=2.8)
    return fig


def draw_fig11(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(420, 237)
    ax = panel(add_axes, (49.9, 10.9, 397.2, 215.2), "", "S(k)", xlim=(0, 15), ylim=(0, 80), yticks=range(0, 81, 20))
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xticklabels(["(0,0)", r"($\pi$,0)", r"($\pi$,$\pi$)", "(0,0)"])
    ax.yaxis.set_label_coords(-0.06, 0.54)
    interaction_lines(ax, table, "S")
    legend(ax, "upper left", (0.015, 0.8), 9, handlelength=2.8)
    return fig


def draw_fig12(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(400, 245)
    ax = panel(
        add_axes, (41.2, 11, 388.4, 215.2), r"$\mu$", "n", xlim=(-2, 2), ylim=(0.7, 1.3755), xticks=range(-2, 3),
        yticks=[0.75, 1, 1.25],
    )
    ax.plot("x", "mean", "s:", data=table, color="magenta", lw=1.5, ms=7, mew=1.8, **MARKS)
    return fig


def refined(x, values) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation of rows of values to about 200 points."""
    parts = 200 // (len(x) - 1)
    fine = np.arange(parts * (len(x) - 1) + 1) / parts
    return np.interp(fine, range(len(x)), x), np.array([np.interp(fine, range(len(x)), row) for row in values])


def surface(fig, bounds, table, cmap, view, **settings):
    """A surface with linear colors between the points, from 0 to the largest value, and the vertical axis at the left.

    The columns of the table belong to the x axis and its rows to the y axis.
    """
    x, z = refined(table.columns, table.values)
    y, z = refined(table.index, z.T)
    with plt.rc_context({"grid.linestyle": ":", "grid.linewidth": 0.6, "axes.grid": True}):
        ax = fig.add_axes(bounds, projection="3d", proj_type="ortho", box_aspect=(4, 4, 2.7), **settings)
    colors = plt.get_cmap(cmap)((z[1:, 1:] + z[:-1, :-1]).T / 2 / z.max())
    style = {"rstride": 1, "cstride": 1, "shade": False, "lw": 0, "antialiased": False, "rasterized": True}
    ax.plot_surface(*np.meshgrid(x, y), z.T, facecolors=colors, **style)
    ax.view_init(20, view)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
        axis.set_major_formatter("{x:g}")
    ax.tick_params(labelsize=9, pad=-1)
    ax.zaxis.set_ticks_position("lower" if view > -90 else "upper")
    return ax


def draw_fig13(table: pd.DataFrame) -> plt.Figure:
    fig, _ = page(372, 303)
    ax = surface(
        fig, (0.05, 0, 0.93, 1), table.pivot(index="beta", columns="site", values="A"), "jet", -55,
        xlim=(0, 10), ylim=(0, 1), zlim=(0, 1), xticks=range(0, 11, 2), yticks=[0.5, 1], zticks=np.arange(6) / 5,
    )
    ax.set_xlabel("d", fontsize=12)
    ax.set_ylabel(r"$\beta$", fontsize=12)
    ax.text2D(-0.05, 0.53, "A", transform=ax.transAxes, fontsize=12)
    return fig


def draw_fig14(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(373, 225)
    frames = [(x, y, x + 150, y + 88.3) for y in (11.3, 100) for x in (59.2, 209.4)]
    for (u, curve), edges in zip(table.groupby("u"), frames, strict=True):
        left, lower = edges[0] < 100, edges[1] > 50
        ax = panel(add_axes, edges, r"$\beta$" if lower else "", xlim=(0, 0.4), ylim=(0, 0.5))
        ax.set_xticks([0, 0.2] if left else [0, 0.2, 0.4], None if lower else [])
        ax.set_yticks([0, 0.25] if lower else [0, 0.25, 0.5], None if left else [])
        if left:
            ax.set_ylabel(r"$A_{1,2} / O_M$", fontsize=11, rotation=90, ha="center", va="bottom")
        ax.plot("beta", "A", data=curve, color="magenta", lw=1.5, label="AF")
        ax.plot("beta", "O_M", "-.", data=curve, color="cyan", lw=1.5, label="Mott")
        ax.text(0.73, 0.7, interaction(u), transform=ax.transAxes, fontsize=11, ha="center", va="center", bbox=BOX)
    legend(ax, "lower right", (0.97, 0.05), 10, handlelength=3)
    return fig


BOX = {"boxstyle": "square,pad=0.2", "fc": "white", "ec": "black", "lw": 1.5}
PLAIN = BOX | {"lw": 0}


def draw_fig15(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(639, 390)
    frames = [(x, y, x + 219.8, y + 136.3) for y in (33.3, 222.4) for x in (65.9, 354.9)]
    for (V_t, values), edges, letter in zip(table.groupby("V_t"), frames, "abcd", strict=True):
        ax = panel(add_axes, edges, "u", r"$\mu$", 9, xticks=range(-10, 11, 5), yticks=[-5, 0, 5])
        u, mu, density = grid(values, "density")
        cells = ax.pcolormesh(u, mu, density[:-1, :-1], cmap="jet", vmin=0, vmax=2, edgecolor="black", lw=0.3)
        ax.set_title(f"{letter}) {TRAP_LABELS[V_t]}", fontsize=9)
    color_bar(add_axes, cells, (598, 35.2, 617.7, 360), np.arange(11) / 5, 9)
    return fig


def draw_fig16(table: pd.DataFrame) -> plt.Figure:
    fig, _ = page(387, 295)
    for (V_t, values), letter, place in zip(table.groupby("V_t"), "abcd", np.ndindex(2, 2), strict=True):
        bounds = (0.04 + 0.49 * place[1], 0.5 - 0.5 * place[0], 0.46, 0.5)
        ax = surface(
            fig, bounds, values.pivot(index="v", columns="h", values="density"), "winter", -130,
            xlim=(0, 10), ylim=(0, 10), zlim=(0, 1), xticks=[0, 5, 10], yticks=[0, 5, 10], zticks=[0, 0.5, 1],
        )
        ax.set_xlabel("h", labelpad=-3)
        ax.set_ylabel("v", labelpad=-3)
        ax.text2D(-0.09, 0.56, "n", transform=ax.transAxes)
        ax.text2D(0.02, 0.92, f"{letter}) $V_t = {V_t:g}$", transform=ax.transAxes)
    return fig


def draw_fig17(table: pd.DataFrame) -> plt.Figure:
    """The horizontal axis is -2 mu and the vertical one -u/2 for the parameters u and mu of the calculation."""
    fig, add_axes = page(379, 273)
    frames = [(x, y, x + 150, y + 114.8) for y in (10.4, 125.9) for x in (20.9, 171.6)]
    levels = np.arange(101) / 100
    for (V_t, values), edges in zip(table.groupby("V_t"), frames, strict=True):
        left, lower = edges[0] < 100, edges[1] > 50
        ax = panel(add_axes, edges, "u" if lower else "", r"$\mu$" if left else "", 10, xlim=(-10, 0), ylim=(0, 5))
        ax.set_xticks([-8, -4] if left else [-8, -4, 0], None if lower else [])
        ax.set_yticks([0, 2, 4], None if left else [])
        exchanged = values.assign(u=-2 * values["mu"], mu=-values["u"] / 2)
        colors = filled(ax, *grid(exchanged, "pairing"), levels, "jet")
        particle_lines(ax, *grid(exchanged, "particles"), [1e-6, 50, 100, 150], 9)
        ax.text(0.28, 0.12, TRAP_LABELS[V_t], transform=ax.transAxes, fontsize=10, ha="center", va="center", bbox=PLAIN)
    color_bar(add_axes, colors, (337.9, 126.5, 358.8, 240.7), [0, 0.5, 1], 10)
    return fig


def draw_fig18(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(397, 252)
    ax = panel(
        add_axes, (38.2, 11, 385.4, 215.2), "u", "P", xlim=(-10, 10), ylim=(0, 0.6), xticks=range(-10, 11, 5),
        yticks=np.arange(4) / 5,
    )
    styles = zip(("red", "lime", "blue", "cyan"), "^vsd")
    for (V_t, curve), (color, marker) in zip(table.groupby("V_t"), styles, strict=True):
        style = {"color": color, "lw": 0.7, "ms": 6, "mew": 0.7, "label": TRAP_LABELS[V_t]}
        ax.plot("u", "pairing", marker + ":", data=curve, **style, **MARKS)
    legend(ax, "center right", (0.985, 0.5), 11, handlelength=3)
    return fig


def draw_fig19(table: pd.DataFrame) -> plt.Figure:
    """The labels of the curves are twice the curvatures of the calculation."""
    fig, add_axes = page(232, 273)
    for u, edges in ((-10, (30.4, 10.5, 225.2, 125.2)), (-5, (30.4, 125.4, 225.2, 240))):
        ax = panel(add_axes, edges, r"$\beta$" if u == -5 else "", "P", xlim=(0, 2), ylim=(0, 0.6))
        ax.set_xticks(np.arange(5) / 2, None if u == -5 else [])
        ax.set_yticks(np.arange(3 if u == -5 else 4) / 5)
        for V_t, color in zip(TRAP_LABELS, ("red", "lime", "blue", "cyan"), strict=True):
            curve = table[(table["u"] == u) & (table["V_t"] == V_t)]
            style = {"ls": ":", "lw": 2} if V_t == 0 else {"lw": 0.9}
            ax.plot("beta", "pairing", data=curve, color=color, label=TRAP_LABELS[V_t], **style)
        ax.text(0.05, 0.88, interaction(u), transform=ax.transAxes, fontsize=11, va="center", bbox=BOX)
    legend(ax, "lower left", (0.03, 0.05), 10, handlelength=3)
    return fig


def draw_fig20(table: pd.DataFrame) -> plt.Figure:
    """The number of lines is that of the published panels. The paper does not state their levels."""
    fig, add_axes = page(453, 301)
    frames = [(x, y, x + 180.7, y + 108.5) for y in (8.5, 161) for x in (25.5, 263.3)]
    for (V_t, values), edges, lines in zip(table.groupby("V_t"), frames, (10, 5, 5, 11), strict=True):
        ax = panel(add_axes, edges, "$k_x$", "$k_y$", 9, xticks=range(2, 11, 2), yticks=range(2, 11, 2))
        intensity = values.pivot(index="ky", columns="kx", values="intensity")
        levels = np.linspace(intensity.values.min(), intensity.values.max(), lines + 2)
        filled(ax, intensity.columns, intensity.index, intensity, levels, "summer")
        ax.contour(intensity.columns, intensity.index, intensity, levels[1:-1], colors="black", linewidths=0.6)
        ax.text(0.03, 0.9, TRAP_LABELS[V_t], transform=ax.transAxes, fontsize=8, va="center", bbox=PLAIN)
    return fig


def draw_fig21(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(409, 259)
    ground = table[np.isinf(table["T_f"])]
    colors = {1: "yellow", 10: "magenta", 100: "cyan", 250: "red"}
    ax = panel(
        add_axes, (54.2, 11.7, 401.4, 222.4), "u", "E", xlim=(-7, 7), ylim=(-250, -80), xticks=range(-6, 7, 2),
        yticks=range(-250, -99, 50),
    )
    for T_f, color in colors.items():
        curve = table[(table["panel"] == "main") & (table["T_f"] == T_f)]
        ax.plot(curve["u"], curve["energy"], color=color, lw=0.9, label=f"$T_f$={T_f}")
    ax.plot("u", "energy", "k^", data=ground[1:], ms=6, clip_on=False, label=r"$T_f = \infty$")
    legend(ax, "upper left", (0.014, 0.975), 9, handlelength=3)
    for name, edges, place in (("a", (128.7, 149.9, 212.6, 200.2), 0.08), ("b", (245.2, 149.9, 329.1, 200.2), 0.82)):
        ax = panel(add_axes, edges, "", "", 7, xlim=(-2, 2), ylim=(-164, -158), yticks=[-164, -160])
        for T_f in (100, 250):
            curve = table[(table["panel"] == name) & (table["T_f"] == T_f)]
            ax.plot(curve["u"], curve["energy"], color=colors[T_f], lw=0.9)
        ax.plot("u", "energy", "k^", data=ground[abs(ground["u"]) < 3], ms=3.5, clip_on=False)
        ax.text(place, 0.75, f"{name})", transform=ax.transAxes, fontsize=8)
    return fig


def draw_fig22(table: pd.DataFrame) -> plt.Figure:
    fig, add_axes = page(404, 251)
    ax = panel(
        add_axes, (49.2, 10.9, 396.4, 215.2), "u", "P", xlim=(-2, 2), ylim=(0, 0.01), xticks=range(-2, 3),
        yticks=[0, 0.005, 0.01],
    )
    ax.yaxis.set_label_coords(-0.11, 0.53)
    for (start, T_f), curve in table.groupby(["start", "T_f"]):
        label, dashes = (f"T = {T_f}", "-") if start < 0 else ("_", "--")
        ax.plot("u", "pairing", dashes, data=curve, color="cyan" if T_f == 100 else "red", lw=1.8, label=label)
    legend(ax, "lower center", (0.5, 0.025), 12, handlelength=2.6)
    return fig


def trap_ramps(table, value, frames, size, ylabel, limits, ticks, corner) -> plt.Figure:
    """The two panels of Figs. 23 and 24."""
    fig, add_axes = page(*size)
    for (T_f, path), edges in zip(table.groupby("T_f"), frames, strict=True):
        left = edges[0] < 100
        ax = panel(add_axes, edges, "$V_t$", ylabel if left else "", 8, xlim=(0.1, 0.25), ylim=limits)
        ax.set_xticks([0.1, 0.15, 0.2] if left else [0.1, 0.15, 0.2, 0.25])
        ax.set_yticks(ticks, None if left else [])
        for direction, color, dashes in (("increase", "cyan", "-"), ("decrease", "magenta", (0, (4, 2)))):
            style = {"ls": dashes, "lw": 2} if value == "energy" else {"lw": 0.8}
            curve = path[path["direction"] == direction]
            ax.plot("V_t", value, data=curve, color=color, label=f"{direction} $V_t$", **style)
        box = BOX | {"lw": 0.6}
        ax.text(0.95, 0.85, f"T = {T_f:g}", transform=ax.transAxes, fontsize=8, ha="right", va="center", bbox=box)
        legend(ax, "lower left", corner, 8, handlelength=3)
    return fig


def draw_fig23(table: pd.DataFrame) -> plt.Figure:
    frames = [(35.9, 11.4, 218.5, 102.7), (219, 11.4, 401.7, 102.7)]
    return trap_ramps(table, "energy", frames, (415, 134), "E", (-600, -300), range(-600, -299, 100), (0.03, 0.06))


def draw_fig24(table: pd.DataFrame) -> plt.Figure:
    frames = [(27.2, 11.2, 177.2, 101), (177.4, 11.2, 326.4, 101)]
    return trap_ramps(table, "pairing", frames, (340, 133), "P", (0.2, 0.5), np.arange(2, 6) / 10, (0.03, 0.05))
