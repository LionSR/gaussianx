r"""Spin correlations at half filling, with the layout of Xu et al. (2023), Fig. 2.

Positions are measured in points from the upper left of the published page.
The measured inputs come from the authors’ numerical tables.
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from compare import HERE, MAPS, PARAMETERS, THEORIES, load, transform
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

import gaussianx as ng
from gaussianx import experiment as ex

MAGENTA, ORANGE, BLUE = "#B12286", "#FF6D22", "#2191FB"
GREY = "#777777"
DOT = (0, (0.5, 2.45))
HOPPING = r"$t'/t$"
SCALE = 1.65
FACE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.labelsize": 6.25 * SCALE,
    "axes.labelpad": 1.8 * SCALE,
    "axes.unicode_minus": True,
    "axes.formatter.use_mathtext": False,
    "savefig.bbox": None,
    "mathtext.fontset": "dejavusans",
}


class Options(ex.Config):
    folder: Path = HERE
    output: Path = HERE / "figures"
    assets: Path = HERE.parents[2] / "docs/assets/benchmarks/hubbard_microscope"


class Page:
    """Place the plot frames in the same proportions as their source panels."""

    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0 = x0, y0
        self.width, self.height = x1 - x0, y1 - y0
        self.fig = Figure(
            figsize=(self.width * SCALE / 72, self.height * SCALE / 72), layout="none", facecolor="white"
        )

    def position(self, x, y):
        return (x - self.x0) / self.width, 1 - (y - self.y0) / self.height

    def text(self, x, y, label, size=6.32, **kwargs):
        self.fig.text(*self.position(x, y), label, fontsize=size * SCALE, **kwargs)

    def panel(self, x, y, letter):
        self.text(x, y, letter, size=7.22, weight="bold")

    def axes(self, x0, y0, x1, y1):
        ax = self.fig.add_axes([*self.position(x0, y1), (x1 - x0) / self.width, (y1 - y0) / self.height])
        ng.plotting.box_spines(ax, color="black", linewidth=0.72 * SCALE)
        ax.tick_params(
            direction="out",
            colors="black",
            width=0.72 * SCALE,
            length=3.15 * SCALE,
            labelsize=6.0 * SCALE,
            pad=2.75 * SCALE,
        )
        return ax


def bond_diagram(ax):
    """Three displacements from one site of the triangular lattice."""
    origin = np.array([0.830, 0.142])
    e1, e2 = np.array([[0.047, -0.086], [0.047, 0.086]])
    grey = dict(color=GREY, transform=ax.transAxes, lw=0.85 * SCALE)
    for y in (-1, 0, 1):
        x = np.arange(2 if y == 0 else 3) - abs(y) / 2
        h = origin + np.c_[x * 0.094, np.full(len(x), y * 0.086)]
        ax.plot(*h.T, ls=DOT, **grey)
        ax.scatter(*h.T, color=GREY, transform=ax.transAxes, s=(2.65 * SCALE) ** 2, lw=0.0, zorder=4)
    for start in (origin, origin + e1 + e2):
        for d in (e1, e2):
            ax.plot(*np.array([start - d, start + d]).T, **grey)
    for d, color in [(e2, BLUE), (e1 + e2, MAGENTA), (2 * e1 + e2, ORANGE)]:
        ax.plot(
            *np.array([origin, origin + d]).T, color=color, transform=ax.transAxes, lw=1.38 * SCALE, zorder=3
        )
    for x, y, word in [(0.767, 0.088, "$t$"), (0.827, 0.059, "$t'$")]:
        ax.text(x, y, word, transform=ax.transAxes, ha="center", color=GREY, size=4.75 * SCALE)


def bonds(page, data):
    """Tabulated measurements and calculated bond averages at the five settings."""
    page.panel(410.16, 81.66, "b")
    ax = page.axes(434.87, 73.92, 527.35, 159.62)
    ax.set(xlim=(0.0, 1.0), ylim=(-0.32, 0.15), xlabel=HOPPING, ylabel=r"Spin correlation $C_{\mathbf{d}}$")
    ax.set_xticks(np.arange(5) / 4, ["0.0", "0.25", "0.5", "0.75", "1.0"])
    ax.set_yticks([-0.3, -0.2, -0.1, 0, 0.1])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.xaxis.set_minor_locator(MultipleLocator(0.125))
    ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax.tick_params(direction="in", labelsize=5.28 * SCALE, pad=2.45 * SCALE)
    ax.tick_params(which="minor", direction="in", length=1.8 * SCALE, width=0.48 * SCALE)
    ax.axhline(0, lw=0.66 * SCALE, ls=(0, (3.7, 1.6)), color="black", zorder=1)

    for x, y, color in [(1, 0, BLUE), (1, 1, MAGENTA), (2, 1, ORANGE)]:
        ref = data[(data.panel == "b") & (data.dx == x) & (data.dy == y)].sort_values("tp")
        np.testing.assert_array_equal(ref.tp, sorted(PARAMETERS))
        pale = 0.32 + 0.68 * np.asarray(mpl.colors.to_rgb(color))
        u, v, err = ref.tp, ref.prediction, ref.mc_se
        ax.fill_between(u, v - err, v + err, color=pale, alpha=0.3, lw=0, zorder=1.7)
        ax.plot(u, v, lw=1.13 * SCALE, color=pale, solid_capstyle="round", zorder=2)
        for mask, marker, level in [(v > 0.15, "^", 1.022), (v < -0.32, "v", 0.029)]:
            if mask.any():
                ax.plot(
                    u[mask],
                    np.full(mask.sum(), level),
                    marker,
                    transform=ax.get_xaxis_transform(),
                    color=pale,
                    ms=3.12 * SCALE,
                    mew=0.21 * SCALE,
                    mec="white",
                    zorder=6,
                    clip_on=False,
                )
        ax.plot(u, ref.value, "o", ms=4.12 * SCALE, mec=color, mew=0.08 * SCALE, mfc=color, zorder=4)
        ax.errorbar(
            u,
            ref.value,
            yerr=ref.err_lo,
            fmt="none",
            ecolor="white",
            zorder=5,
            elinewidth=0.23 * SCALE,
            capsize=0.66 * SCALE,
            capthick=0.24 * SCALE,
        )
    bond_diagram(ax)


def correlations(page, sets):
    """The same 37 displacements in the four distortions of Fig. 2a."""
    page.panel(84.56, 79.8, "a")
    page.text(255.0, 80.82, "Increasing frustration", 6.1, ha="center")
    page.text(402.0, 81.0, HOPPING, 4.7, ha="center")
    arrow = FancyArrowPatch(
        page.position(116.0, 83.0),
        page.position(404.0, 83.0),
        arrowstyle="->",
        lw=0.8 * SCALE,
        color="k",
        mutation_scale=3.35 * SCALE,
        transform=page.fig.transFigure,
    )
    page.fig.add_artist(arrow)
    ax = page.axes(110, 90, 407, 143)
    ax.set(xlim=(110, 407), ylim=(143, 90))
    ax.set_axis_off()
    signed = ng.plotting.signed_colors()
    palette = signed["cmap"]
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "bonds",
        ["#062b55", palette(0.02), palette(0.34), "white", palette(0.66), palette(0.98), "#710025"],
        N=257,
    )
    norm = mpl.colors.SymLogNorm(0.04, vmin=-0.32, vmax=0.32, clip=True)
    cb = page.axes(103.67, 93.89, 106.84, 142.66)
    page.fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cb)
    ticks = [-0.32, -0.16, -0.04, 0.0, 0.04, 0.16, 0.32]
    cb.set_yticks(ticks, [f"{val:.2f}" for val in ticks])
    cb.yaxis.tick_left()
    cb.tick_params(labelsize=4.4 * SCALE, length=3 * SCALE, pad=2.4 * SCALE)
    cb.minorticks_off()
    records = [
        (157.376, 6.748, "0.0265(3)", "0.26(1)", "9.7(6)"),
        (241.963, 5.147, "0.57(3)", "0.34(2)", "8.2(2)"),
        (313.389, 4.554, "0.75(3)", "0.32(3)", "8.2(3)"),
        (378.257, 4.054, "0.97(4)", "0.39(4)", "9.2(5)"),
    ]
    for data, (x, step, tp, temp, U) in zip(sets, records, strict=True):
        group = data.loc[np.maximum.reduce([abs(data.dx), abs(data.dy), abs(data.dx - data.dy)]) <= 3]
        if len(group) != 37:
            raise ValueError("Check Fig. 2a displacements.")
        np.testing.assert_allclose(data.tp, float(tp.split("(")[0]))
        np.testing.assert_allclose(data["T"], float(temp.split("(")[0]))
        np.testing.assert_allclose(data.U, float(U.split("(")[0]))
        px, py = x + step * (group.dx + group.dy), 116.339 + 6.855 * (group.dx - group.dy)
        d = group[["dx", "dy"]].to_numpy()
        difference = d[:, None] - d[None, :]
        for offset in [(1, 0), (0, 1), (1, 1)]:
            diagonal = offset == (1, 1)
            if diagonal and data.tp.iloc[0] < 0.1:
                continue
            a, b = np.where((difference == offset).all(axis=2))
            style = (0, (1.3, 1.3)) if diagonal and data.tp.iloc[0] < 0.9 else "-"
            ax.plot(
                np.stack([px.iloc[a], px.iloc[b]]),
                np.stack([py.iloc[a], py.iloc[b]]),
                color="#303030",
                ls=style,
                lw=0.45 * SCALE,
                zorder=1,
            )

        ax.scatter(
            px,
            py,
            c=group.prediction,
            cmap=cmap,
            norm=norm,
            s=(5.88 * SCALE) ** 2,
            edgecolors="k",
            linewidths=0.48 * SCALE,
            zorder=2,
        )
        for y, quantity, label in [(146.5, HOPPING, tp), (153.41, "$T/t$", temp), (160.45, "$U/t$", U)]:
            page.text(x, y, f"{quantity} = {label}", 5.3, ha="center")


def momentum_map(group, square, points=193):
    """Use the Cartesian primitive vectors of the experimental Methods."""
    c, s = (1 / np.sqrt(2),) * 2 if square else (0.5, np.sqrt(3) / 2)
    axes = np.array([[c, -s], [c, s]])
    p = 2 * np.pi * np.linspace(-1, 1, points)
    q = np.stack(np.meshgrid(p, p), axis=-1) @ axes.T
    d = group[["dx", "dy"]].to_numpy()

    return transform(d, group.prediction.to_numpy(), q, periodic=True)


def reciprocal(page, sets):
    """Plot all five frames of Fig. 2c without changing their colour limits."""
    page.panel(84.56, 171.43, "c")
    gamma = np.arange(7) * np.pi / 3
    h = np.stack([np.cos(gamma), np.sin(gamma)]) * 2 / 3
    diamond = np.array([[0, 1, 0, -1, 0], [1, 0, -1, 0, 1]]) / np.sqrt(2)
    limits = (5.1, 5.1, 2.4, 1.8, 1.5)
    for i, (tag, limit) in enumerate(zip(("i", "ii", "iii", "iv", "v"), limits, strict=True)):
        start = 87.98 + 66.19 * i
        ax = page.axes(start, 181.666, start + 59.1, 240.766)
        group = sets[max(i - 1, 0)]
        values = momentum_map(group, i == 0)
        print(f"Fig. 2c ({tag}) range {values.min():.6f} .. {values.max():.6f}")
        ax.imshow(
            values,
            extent=(-1, 1, -1, 1),
            origin="lower",
            cmap="magma",
            interpolation="bilinear",
            vmin=0.0,
            vmax=limit,
        )
        style = dict(color="white", lw=0.72 * SCALE)
        ax.plot(*(diamond if i == 0 else h), **style)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[], yticks=[])
        page.text(start + 0.9, 187.28, "(" + tag + ")", 5.2, color="white")
        if i < 2:
            ax.text(0, 0, r"$\Gamma$", color="white", ha="center", va="center", size=5.28 * SCALE)
        if i == 0:
            # The dashed hexagon is expressed in the square embedding.
            ax.plot(*(np.array([[1.0], [np.sqrt(3)]]) * h / np.sqrt(2)), ls=(0, (3, 1.75)), **style)
            page.text(132.59, 221.03, r"$(\pi,\pi)$", 5.15, color="white")
        elif i == 1:
            ax.plot(
                [-1, 0, 1, 0, -1], [0, 1 / np.sqrt(3), 0, -1 / np.sqrt(3), 0], ls=(0, (3.0, 1.75)), **style
            )
            ax.plot(
                [0, -1 / 3, 1 / 3, 0],
                [0, 1 / np.sqrt(3), 1 / np.sqrt(3), 0],
                color="#f36a91",
                ls=(0, (2.75, 2)),
                lw=1.0 * SCALE,
            )
            for x, label in [(171.3, "$K$"), (183.7, "$M$"), (194.55, "$K'$")]:
                page.text(x, 191.76, label, 5.25, color="white", ha="center")
        cb = page.axes(start, 243.72, start + 59.1, 247.86)
        cb.imshow(np.linspace(0, 1, 256)[None], extent=(0, limit, 0, 1), aspect="auto", cmap="magma")
        cb.set(yticks=[], xticks=[0, limit], xticklabels=[])
        for x, word, align in [(start, "0.0", "left"), (start + 59.1, f"{limit:.1f}", "right")]:
            page.text(x, 254.52, word, 5.28, ha=align)
        page.text(start + 29.55, 262.03, r"$S^{zz}(\mathbf{q})$", 6.12, ha="center")


def profiles(page, table):
    page.panel(409.98, 171.14, "d")
    for j, (tp, color, limit) in enumerate([(0.0265, "#38126e", 6.15), (0.97, "#d92f52", 12 / 7)]):
        x = (434.871, 483.01)[j]
        ax = page.axes(x, 181.85, x + 44.338, 247.73)

        values = table[table.tp == tp]
        z, y, se = (values[k].to_numpy() for k in ("z", "prediction", "mc_se"))
        ax.fill_between(z, y - se, y + se, color=color, alpha=0.27, lw=0)
        ax.plot(z, y, lw=0.92 * SCALE, color=color)
        ax.plot(z, values.value, "o", ms=2.06 * SCALE, mfc="white", mec=color, mew=0.47 * SCALE)
        for mask, mark, level in [(y > limit, "^", 1.017), (y < 0.0, "v", 0.023)]:
            if mask.any():
                ax.plot(
                    z[mask],
                    np.full(mask.sum(), limit * level),
                    mark,
                    color=color,
                    ms=1.27 * SCALE,
                    mew=0.0,
                    clip_on=False,
                )
        ax.set(
            xlim=(0.0, 1.0),
            ylim=(0.0, limit),
            xticks=np.arange(4) / 3,
            xticklabels=[r"$\Gamma$", "$K$", "$K'$", r"$\Gamma$"],
        )
        ax.set_yticks(np.arange(4) * (0.5 if j else 1.5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        if j:
            ax.yaxis.tick_right()
        else:
            ax.set_ylabel(r"Structure factor $S^{zz}(\mathbf{q})$", labelpad=1.6 * SCALE)
        ax.tick_params(direction="in", labelsize=5.28 * SCALE, pad=1.75 * SCALE)
        ax.xaxis.set_minor_locator(MultipleLocator(1 / 6))
        ax.tick_params(which="minor", direction="in", length=1.8 * SCALE, width=0.48 * SCALE)
        page.text(x + 22.169, 259.22, r"$\mathbf{q}$", 6.16, ha="center")
        top = ((y > limit * 0.84) & (z > 0.12) & (z < 0.88)).any()

        page.text(
            x + 22.169, 178.26 if top else 187.05, rf"$t'/t = {tp:.2f}$", 5.25, color=color, ha="center"
        )
        print(
            f"Fig. 2d, {tp=}: {y.min():.6f} .. {y.max():.6f}, "
            f"outside frame {((y > limit) | (y < 0)).sum()}, max SE {se.max():.6f}"
        )


def main(opt):
    data, cells, cuts = load(opt.folder)
    if data.finding.eq("inconclusive").any():
        raise ValueError("Check inconclusive estimates before drawing the numerical curves.")
    opt.assets.mkdir(parents=True, exist_ok=True)
    opt.output.mkdir(parents=True, exist_ok=True)
    for theory in THEORIES:
        with ng.plotting.style(), mpl.rc_context(FACE):
            page = Page(80, 69, 544, 265)
            sets = [cells[(cells.theory == theory) & (cells.tp == tp)] for tp in MAPS]
            correlations(page, sets)
            bonds(page, data[data.theory == theory])
            reciprocal(page, sets)
            profiles(page, cuts[cuts.theory == theory])
            stem = f"xu23_fig2_{theory}"
            ng.plotting.savefig(
                page.fig,
                opt.output / f"{stem}.pdf",
                webp=opt.assets / f"{stem}.webp",
                dpi=400,
                max_width=3100,
                close=True,
            )


if __name__ == "__main__":
    ex.run_cli(Options, main)
