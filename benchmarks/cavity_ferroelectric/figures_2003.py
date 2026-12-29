"""Figs. 3(c), 4, 6 to 12 and 14 of `arXiv:2003.13695` from the tables `figures.csv` and `boundaries.csv`.

The panels have the places, limits and colors of the published ones, except that the inset of Fig. 3(c) and Fig. 8(b)
extend to lower r, where our transitions lie.
"""

from itertools import product
from pathlib import Path

import digitize_2003_13695 as digitize
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from gaussianx import plotting

# Edges of the frames on the published pages, 200 pixels per inch: left, top, right, bottom
PAGES = {
    "3": (250, 1400, 2412, 3528),
    "4": (0, 0, 831, 831),
    "6": (0, 0, 2556, 1817),
    "7": (0, 0, 798, 553),
    "8": (0, 0, 812, 1831),
    "9": (0, 0, 4628, 1856),
    "10": (0, 0, 1370, 862),
    "11": (0, 0, 1509, 1125),
    "12": (0, 0, 875, 1150),
    "14": (0, 0, 725, 603),
}
FRAMES = {
    "3c": (514, 1462, 2313, 3256),
    "3c inset": (1730, 1518, 2228, 2520),
    "4": (106, 24, 816, 730),
    "6a": (126, 88, 835, 796),
    "6b": (981, 88, 1691, 794),
    "6c": (1837, 87, 2544, 792),
    "6d": (126, 1010, 830, 1715),
    "6e": (1002, 1016, 1699, 1716),
    "6f": (1844, 1015, 2548, 1717),
    "7a": (87, 43, 381, 484),
    "7b": (494, 42, 788, 485),
    "8a r=-20": (155, 6, 771, 314),
    "8a r=-40": (155, 320, 771, 629),
    "8a r=-60": (155, 634, 771, 943),
    "8b U=1": (112, 1052, 805, 1282),
    "8b U=2": (112, 1282, 805, 1513),
    "8b U=3": (112, 1513, 805, 1744),
    "11a": (126, 86, 745, 705),
    "11b": (884, 86, 1502, 703),
    "11c": (148, 864, 723, 1038),
    "11d": (921, 865, 1475, 1032),
    "12 g=0.5": (182, 4, 870, 350),
    "12 g=1.5": (182, 353, 870, 698),
    "12 g=4": (182, 702, 870, 1046),
    "14": (92, 6, 720, 506),
}
for column, (left, right) in enumerate(((168, 1165), (1327, 2322), (2486, 3477), (3634, 4621))):
    for row, mode in enumerate(digitize.FAMILIES[column // 2]):
        FRAMES[f"9 {mode} {('low', 'high')[column % 2]}"] = (left, 124 + 319 * row, right, 418 + 319 * row)
for column, (left, right) in enumerate(((77, 671), (760, 1352))):
    for row, mode in enumerate((("TE1", "TE0", "RTE5", "RTE4"), ("RTE3", "RTE2", "RTE1", "RTE0"))[column]):
        FRAMES[f"10 {mode}"] = (left, 12 + 191 * row, right, 190 + 191 * row)

MARKER = {"marker": "o", "ls": "none", "mfc": "#9be59b", "mec": "#0a640a", "zorder": 3}
UNIT = r"$\Omega/c$"


def shades(colors: dict[str, tuple[int, int, int]]) -> dict[str, tuple[float, ...]]:
    """The colors of the published lines for Matplotlib."""
    return {name: tuple(np.divide(color, 255)) for name, color in colors.items()}


COMPONENTS = shades({"out-of-plane": digitize.OUT_OF_PLANE, "in-plane": digitize.IN_PLANE})


def label(mode: str) -> str:
    return r"SS $(=\mathrm{TM}_0)$" if mode == "SS" else rf"$\mathrm{{{mode[:-1]}}}_{mode[-1]}$"


class Page:
    """A published figure with our curves."""

    def __init__(self, number: str, width: float, table: pd.DataFrame):
        left, top, right, bottom = self.page = PAGES[number]
        self.fig = plt.figure(figsize=(width, width * (bottom - top) / (right - left)), layout="none")
        self.curves = {key: rows[["x", "y"]].to_numpy().T for key, rows in table.groupby(["panel", "curve"])}

    def panel(self, name: str, text: str = "", **settings) -> plt.Axes:
        """Axes at the place of the panel, with its letter in the margin."""
        ax = plotting.framed_axes(self.fig, FRAMES[name], self.page, **settings)
        ax.tick_params(labelsize=7)
        ax.text(-0.02, 1.02, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=10)
        return ax

    @staticmethod
    def name_mode(ax: plt.Axes, mode: str, height: float) -> None:
        ax.text(0.97, height, label(mode), transform=ax.transAxes, ha="right", va="center", fontsize=8)

    def lines(self, ax: plt.Axes, panel: str, colors: dict[str, str | tuple[float, ...]], **style) -> None:
        for curve, color in colors.items():
            ax.plot(*self.curves[panel, curve], color=color, **{"lw": 1, **style})


def draw_fig3(page: Page, boundaries: pd.DataFrame) -> None:
    """Panel (c), with the boundary of Fig. 8(b) for U = 1. The panels (a) and (b) are sketches."""
    for name, source, column, limits, ticks in (
        ("3c", "8b U=1", "d", ((-257, 107), (-0.3, 5.8)), (range(-200, 101, 100), range(6))),
        ("3c inset", "3c inset", "omega_p", ((-215, 6), (3.9, 26)), ((-200, 0), range(5, 26, 5))),
    ):
        ax = page.panel(name, xlim=limits[0], ylim=limits[1], xticks=ticks[0], yticks=ticks[1])
        slabs = boundaries.query("panel == @source and curve == 'slab'").sort_values(column)
        y, r = np.meshgrid(np.linspace(*limits[1], 201), np.linspace(*limits[0], 301), indexing="ij")
        distance = r - np.interp(y, slabs[column], slabs["ours"])
        shade = np.sign(distance) * np.exp(-abs(distance) / (0.2 * np.ptp(limits[0])))
        ax.imshow(shade, extent=(*limits[0], *limits[1]), aspect="auto", alpha=0.3, **plotting.signed_colors())
        ax.plot(slabs["ours"], slabs[column], **MARKER, ms=6, mew=1.6)
        if name == "3c":
            (bulk,) = boundaries.query("panel == @source and curve == 'bulk'")["ours"]
            ax.axvline(bulk, color="black", ls="--", lw=1.2)
            ax.set(xlabel="Order tuning parameter $r$", ylabel="Thickness $d$")
            ax.text(-235, 1.2, "FE", fontsize=12)
            ax.text(10, 1.2, "PE", fontsize=12)
        else:
            ax.set_xlabel("$r$", labelpad=-6)
            ax.set_ylabel(r"$\omega_p$", labelpad=1)
            ax.text(0.5, 0.92, "$d=1$", transform=ax.transAxes, fontsize=8)


def draw_fig4(page: Page) -> None:
    ax = page.panel("4", xlim=(0, 7), ylim=(0, 7), xlabel=rf"$k$ [{UNIT}]", ylabel=r"$\omega$ [$\Omega$]")
    page.lines(ax, "4", dict.fromkeys(("upper", "longitudinal", "lower"), "black"))
    ax.plot((0, 7), (0, 7), ":", color="black", lw=1)
    ax.axhline(1, ls=":", color="black", lw=1)


def draw_fig6(page: Page) -> None:
    even, odd, te = ["RTM0", "RTM2", "RTM4"], ["RTM1", "RTM3", "RTM5"], [f"RTE{n}" for n in range(6)]
    whole, padded = {"xlim": (0, 7), "ylim": (0, 7), "yticks": range(8)}, (-0.14, 7.14)
    panels = {
        "6a": (whole, r"(TM, +),  (L, $\pm$)", ["TM2", "SS", "L", *even], {
            "TM2": (1.5, 4.65), "SS": (3.4, 4.5), r"$\mathrm{L}_\pm$": (3.4, 3.15),
            r"$\mathrm{RTM}_{n\in\mathrm{even}}$": (3.4, 1.3)}),
        "6b": (whole, "(TM, −)", ["TM1", "AS2", "AS1", *odd], {
            "TM1": (5.1, 5.35), "AS2": (4.5, 4.5), "AS1": (4.5, 0.25),
            r"$\mathrm{RTM}_{n\in\mathrm{odd}}$": (4.5, 1.25)}),
        "6c": (whole, r"(TE, $\pm$)", ["TE1", "TE0", *te], {
            "TE1": (0.6, 5.4), "TE0": (0.6, 4.55), r"$\mathrm{RTE}_n$": (0.6, 1.35)}),
        "6d": ({"xlim": (0, 7), "ylim": (0.5, 1)}, r"(TM, +),  $\mathrm{RTM}_{n\in\mathrm{even}}$", even, {
            "RTM4": (0.5, 0.936), "RTM2": (0.5, 0.868), "RTM0": (0.5, 0.608)}),
        "6e": ({"xlim": padded, "ylim": (0.683, 1.017)}, r"(TM, −),  $\mathrm{RTM}_{n\in\mathrm{odd}}$", odd, {
            "RTM5": (0.35, 0.96), "RTM3": (0.35, 0.916), "RTM1": (0.35, 0.782)}),
        "6f": ({"xlim": padded, "ylim": (0.473, 1.027)}, r"(TE, $\pm$),  $\mathrm{RTE}_n$", te, {
            "RTE2": (0.2, 0.86), "RTE1": (0.2, 0.76), "RTE0": (0.2, 0.505)}),
    }  # fmt: skip
    for name, (limits, title, modes, labels) in panels.items():
        ax = page.panel(name, f"({name[1]})", **limits, xticks=range(8), xlabel=rf"$q$ [{UNIT}]")
        ax.set_ylabel(r"$\omega$ [$\Omega$]", labelpad=1)
        ax.set_title(title, loc="center", fontsize=9)
        colors = {mode: digitize.ORANGE if mode in ("RTM0", "SS") else digitize.PURPLE for mode in modes}
        page.lines(ax, "6", shades(colors))
        page.lines(ax, "4", {"upper": "black", "lower": "black"}, ls=":")
        for mode, place in labels.items():
            ax.text(*place, mode if mode.startswith("$") else label(mode), fontsize=8)


def draw_fig7(page: Page) -> None:
    for name, part, limits, step, arrow, place in (
        ("7a", "Re", (-0.03, 0.58), 0.1, ((0.72, 0.49), (0.45, 0.01)), (0.14, 0.43)),
        ("7b", "Im", (-0.0845, 0.002), 0.02, ((0.56, -0.054), (0.78, -0.003)), (0.02, -0.049)),
    ):
        ax = page.panel(name, f"({name[1]})", xlim=(-0.022, 1.02), ylim=limits, xticks=np.arange(6) / 5)
        ax.set(xlabel=r"Loss rate $\gamma$", yticks=np.arange(np.ceil(limits[0] / step), limits[1] / step) * step)
        ax.set_ylabel(rf"{part}[$\omega(q=0)$]", labelpad=1)
        ax.set_title(label("RTM0"), loc="center", fontsize=9)
        page.lines(ax, name, shades(digitize.LOSS), lw=0.8)
        ax.annotate("", arrow[1], arrow[0], arrowprops={"arrowstyle": "->", "lw": 0.8})
        ax.text(*place, r"$\Omega$ decrease", fontsize=7)


def draw_fig8(page: Page, boundaries: pd.DataFrame) -> None:
    limits = {-20: (-1.06, 0.05), -40: (-4.12, -1.96), -60: (-9.3, -2.9)}
    for r, ylim in limits.items():
        ax = page.panel(f"8a r={r}", "(a)" if r == -20 else "", xlim=(-0.2, 10.2), ylim=ylim)
        for d, color in shades(digitize.ENERGY).items():
            r_eff, F = page.curves[f"8a r={r}", d]
            ax.plot(r_eff, F / 100, color=color, lw=0.9, label=d if d == "bulk" else f"$d={d}$")
        ax.text(0.97, 0.88, f"$r={r}$", transform=ax.transAxes, ha="right", va="center", fontsize=7)
        if r == -20:
            ax.legend(loc="lower left", fontsize=6.5)
        if r == -40:
            ax.set_ylabel(r"$F_v$ [$\times 10^2$]")
        if r != -60:
            ax.tick_params(labelbottom=False)
    ax.set_xlabel(r"$r_\mathrm{eff}$", labelpad=1)
    for U in (1, 2, 3):
        name = f"8b U={U}"
        ax = page.panel(name, "(b)" if U == 1 else "", xlim=(-560, 10), ylim=(-0.3, 5.7), yticks=range(6))
        rows = boundaries[boundaries["panel"] == name]
        slabs, bulk = rows[rows["curve"] == "slab"].sort_values("d"), rows.loc[rows["curve"] == "bulk", "ours"].item()
        ax.axvline(bulk, color="black", ls="--", lw=0.9)
        ax.axvline(0, color="red", ls="--", lw=0.9)
        ax.plot(slabs["ours"], slabs["d"], ":", color="#325b06", lw=1.3)
        ax.plot(slabs["ours"], slabs["d"], **MARKER, ms=4, mew=1)
        ax.text(0.2, 0.85, f"$U={U}$", transform=ax.transAxes, va="center", fontsize=8)
        ax.text(bulk - 55, 2.5, "FE", fontsize=8)
        ax.text(-60, 2.5, "PE", fontsize=8)
        if U == 2:
            ax.set_ylabel("$d$")
        if U < 3:
            ax.tick_params(labelbottom=False)
    ax.set_xlabel("$r$", labelpad=1)


def draw_mode(page: Page, name: str, colors: dict[str, tuple[float, ...]] = COMPONENTS, **settings) -> plt.Axes:
    """The components of a mode function across the slab, in arbitrary units."""
    ax = page.panel(name, **settings)
    ax.axhline(0, color=plotting.GRAY, lw=0.4)
    ax.axvline(0, color=plotting.GRAY, lw=0.4)
    for face in (-0.5, 0.5):
        ax.axvline(face, color="black", ls="--", lw=0.8)
    for curve, color in colors.items():
        z, component = page.curves[name, curve]
        for i, part in enumerate((z < -0.5, abs(z) <= 0.5, z > 0.5)):
            ax.plot(z[part], component[part], color=color, lw=0.9, label=None if i else curve)
    ax.margins(y=0.02)
    ax.set_xlim(digitize.PROFILE_LIMITS[0])
    ax.tick_params(labelleft=False)
    return ax


def draw_fig9(page: Page) -> None:
    for modes, q in product(digitize.FAMILIES, ("low", "high")):
        for row, mode in enumerate(modes):
            ax = draw_mode(page, f"9 {mode} {q}")
            above = mode.startswith("RTM") or mode in ("SS", "AS2", "AS1") or (mode, q) == ("TM1", "high")
            page.name_mode(ax, mode, 0.78 if above else 0.22)
            if row == 0:
                ax.set_title(f"{q} $q$", loc="center", fontsize=9)
                ax.legend(loc="upper left", fontsize=5.5, handlelength=1.2, borderaxespad=0.2)
            if row == 2:
                ax.set_ylabel("field [a.u.]")
            if row < 4:
                ax.tick_params(labelbottom=False)
        ax.set_xlabel("$z$ [$d$]", labelpad=1)


def draw_fig10(page: Page) -> None:
    for mode in ("TE1", "TE0", "RTE5", "RTE4", "RTE3", "RTE2", "RTE1", "RTE0"):
        ax = draw_mode(page, f"10 {mode}", {"in-plane": COMPONENTS["in-plane"]})
        page.name_mode(ax, mode, 0.25 if mode == "TE1" else 0.75)
        if mode in ("TE1", "RTE3"):
            ax.legend(loc="upper left", fontsize=6.5)
        if mode in ("RTE4", "RTE0"):
            ax.set_xlabel("$z$ [$d$]", labelpad=1)
        else:
            ax.tick_params(labelbottom=False)
        if mode in ("RTE5", "RTE1"):
            ax.set_ylabel("field [a.u.]", y=1.05)


def draw_fig11(page: Page) -> None:
    r"""The field is $E_x = \cos(qx) u_x(z)$, $E_z = \sin(qx) u_z(z)$ with the components of (c) and (d)."""
    x = np.linspace(-2 * np.pi, 2 * np.pi, 201)
    for name, below, momentum, scale in (("11a", "11c", "low", 3), ("11b", "11d", "high", 1)):
        ax = page.panel(name, f"({name[-1]})", xlabel="$x$ [$1/q$]", ylabel="$z$ [$d$]")
        ax.set_title(rf"{label('RTM0')}   {momentum} $q$", loc="center", fontsize=9)
        z, u_x = page.curves[below, "in-plane"]
        _, u_z = page.curves[below, "out-of-plane"]
        limit = scale * abs(u_z).max()
        for part in (z < -0.5, abs(z) <= 0.5, z > 0.5):
            heights = np.linspace(*z[part][[0, -1]], 101)
            E_x, E_z = (np.outer(np.interp(heights, z, u), wave(x)) for u, wave in ((u_x, np.cos), (u_z, np.sin)))
            box = (x[0], x[-1], heights[0], heights[-1])
            # Red is a field along -z, as in the published figure.
            look = {"cmap": "turbo_r", "vmin": -limit, "vmax": limit, "alpha": 0.8}
            ax.imshow(E_z, extent=box, origin="lower", aspect="auto", **look)
            ax.streamplot(x, heights, E_x, E_z, color="black", linewidth=0.7, arrowsize=0.7, density=(0.9, 0.35))
        for face in (-0.5, 0.5):
            ax.axhline(face, color="black", lw=3.5)
        ax.set(xlim=(-2 * np.pi, 2 * np.pi), ylim=(-1, 1))
        ax = draw_mode(page, below, text=f"({below[-1]})", xlabel="$z$ [$d$]", ylabel="field")
        ax.legend(loc="upper left" if below == "11c" else "lower left", fontsize=6)


def draw_fig12(page: Page) -> None:
    limits = {"0.5": (0.9341, 0.9412, 0.005), "1.5": (0.7071, 0.7312, 0.01), "4": (0.3812, 0.4106, 0.01)}
    for g, (low, high, step) in limits.items():
        ax = page.panel(f"12 g={g}", xlim=(-0.1, 5.1), ylim=(low, high))
        ax.set_yticks(np.arange(np.ceil(low / step), high / step) * step)
        page.lines(ax, f"12 g={g}", shades({"RTM0": digitize.PURPLE}), lw=1.3)
        ax.text(0.07, 0.83, rf"$g/\Omega={g}$", transform=ax.transAxes, va="center", fontsize=9)
        if g != "4":
            ax.tick_params(labelbottom=False)
        if g == "1.5":
            ax.set_ylabel(r"$\omega$ [$\Omega$]")
    ax.set_xlabel(rf"$q$ [{UNIT}]")


def draw_fig14(page: Page) -> None:
    ax = page.panel("14", xlim=(-0.14, 7.14), ylim=(-0.11, 2.21), xlabel="$q$", ylabel=r"$\omega$")
    page.lines(ax, "14", shades(digitize.THICKNESS), lw=1.2)
    page.lines(ax, "14", {"bulk": "black"}, ls="--", lw=1.2)
    ax.annotate("", (5.7, -0.02), (5.7, 1.75), arrowprops={"arrowstyle": "->", "lw": 1})
    ax.text(2.85, 1.45, "$d$  decrease", fontsize=9)


def draw(table: pd.DataFrame, boundaries: pd.DataFrame, folder: Path) -> None:
    figures = {
        "3": ("phase_diagram", 3.6, lambda page: draw_fig3(page, boundaries)),
        "4": ("bulk", 3.2, draw_fig4),
        "6": ("dispersions", 7, draw_fig6),
        "7": ("loss", 4, draw_fig7),
        "8": ("free_energy", 3.6, lambda page: draw_fig8(page, boundaries)),
        "9": ("tm_modes", 9, draw_fig9),
        "10": ("te_modes", 5.5, draw_fig10),
        "11": ("soft_mode", 6, draw_fig11),
        "12": ("minimum", 3.6, draw_fig12),
        "14": ("softening", 3.4, draw_fig14),
    }
    with plotting.style(), plt.rc_context({"patch.linewidth": 0.5}):
        for number, (title, width, fill) in figures.items():
            page = Page(number, width, table)
            fill(page)
            plotting.savefig(page.fig, folder / f"fig{number}_{title}.pdf", close=True)
