r"""Xu et al., Fig. 3c–f. Frame positions use points on page 3 of arXiv:2502.00095v2."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib import font_manager
import numpy as np
import pandas as pd

from gaussianx import experiment as ex, plotting

from compare import HERE, TEMPERATURES, data, maps

INK = "#3b486e"
GREY = "#81929d"
COLORS = ("#4292c3", "#94cce9", "#f7b190", "#d65f4d")


class Options(ex.Config):
    """Render the two theory comparisons from the aggregate tables."""

    folder: Path = HERE
    assets: Path = HERE.parents[2] / "docs/assets/benchmarks/hubbard_microscope"
    pdf: Path | None = None


def curve(ax, x, y, color, se=None, label=None):
    """Keep the original range and mark off-scale predictions at its edge."""
    ax.plot(x, y, color=color, lw=0.51, label=label)
    if se is not None:
        ax.fill_between(x, y - se, y + se, fc=color, alpha=0.3, lw=0)
    lo, hi = ax.get_ylim()
    for symbol, values, edge in (("^", x[y > hi], hi), ("v", x[y < lo], lo)):
        ax.plot(
            values,
            np.full(len(values), edge),
            symbol,
            ms=2.4,
            mew=0,
            color=color,
            clip_on=False,
            zorder=6,
        )


def figure(ref, theory, c, radial, scan):
    width, height = 243, 188
    fig = Figure(figsize=(width / 72, height / 72), layout="none", facecolor="white")

    def frame(x, y, w, h):
        return fig.add_axes(
            [(x - 318) / width, (285 - y - h) / height, w / width, h / height]
        )

    def text(x, y, txt, **kw):
        fig.text((x - 318) / width, (285 - y) / height, txt, va="center", **kw)

    for x, y, letter in [
        (321, 103.3, "c"),
        (455.5, 103.3, "d"),
        (321, 206.2, "e"),
        (483.5, 206.2, "f"),
    ]:
        text(x, y, letter, size=7.6, weight="bold")
    spatial, momentum = maps(c)
    a = frame(366.08, 108.75, 77.1, 77.1)
    # The paper places 0, 0.1, 0.2 and 0.4 at equal distances on its color scale.
    scale = plotting.signed_colors()
    scale.update(
        cmap=mpl.colors.LinearSegmentedColormap.from_list(
            "spin",
            [
                "#0b1936",
                "#1b2b4a",
                "#354565",
                "#52617e",
                "#727e96",
                "#919bad",
                "#b3bbcc",
                "#d9dde5",
                "#ffffff",
            ],
            257,
        ),
        norm=mpl.colors.SymLogNorm(0.1, linscale=0.5, base=2, vmin=-0.4, vmax=0.4),
    )
    image = a.imshow(spatial, origin="upper", **scale)
    a.set_facecolor("#e3e3e3")
    for axis in (a.xaxis, a.yaxis):
        axis.set_ticks([0, 8, 16], labels=["−8", "0", "8"])
    a.set(xlabel=r"Bond $d_x$", ylabel=r"Bond $d_y$")
    bar = fig.colorbar(image, cax=frame(337.67, 114.41, 4.13, 66.09))
    ticks = [-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4]
    bar.set_ticks(ticks, labels=[f"{t:.1f}" for t in ticks])
    bar.ax.minorticks_off()
    bar.ax.tick_params(labelsize=5.65, direction="out")
    bar.ax.yaxis.tick_left()
    text(339.75, 186.9, r"$C_{\mathbf{d}}^{zz}$", ha="center")

    d = frame(479.10, 108.75, 77.1, 77.1)
    d.set(
        xlim=(0.8, 9.2),
        ylim=(-0.03, 0.39),
        xticks=[2, 4, 6, 8],
        yticks=[0.0, 0.1, 0.2, 0.3],
        xlabel=r"Bond distance $d$",
        ylabel=r"$(-1)^{|d_x+d_y|} C_d^{zz}$",
    )
    d.axhline(0.0, color=".5", lw=0.48)
    d.errorbar(
        radial.x,
        radial.value,
        yerr=radial.err_lo,
        fmt="o",
        ms=1.95,
        mec=INK,
        ecolor=INK,
        mfc="#7c85a1",
        elinewidth=0.46,
        mew=0.47,
        capsize=0,
        zorder=5,
    )
    line = radial.dropna(subset=["curve_x"])
    for t, color in zip(TEMPERATURES, COLORS, strict=True):
        label = f"{t:.3f}" if t == TEMPERATURES[0] else f"{t:.2f}"
        curve(
            d,
            line.curve_x,
            line[t] * (-1.0) ** line.d2,
            color,
            line[f"se_{t}"],
            r"$T/t=" + label + "$",
        )
    d.legend(
        loc="upper right",
        handlelength=2.05,
        fontsize=4.8,
        handletextpad=0.55,
        labelspacing=0.36,
        borderpad=0.05,
        borderaxespad=0.42,
    )

    e = frame(342.80, 214.44, 49.57, 49.57)
    peak = ref.loc[ref.series == "peak", "value"].item()
    e.imshow(
        momentum,
        extent=(-1 / 64, 2 - 1 / 64, -1 / 64, 2 - 1 / 64),
        cmap="Blues",
        vmin=0.0,
        vmax=peak,
        origin="upper",
        interpolation="bilinear",
    )
    # Panel e's tabulated cut is the array diagonal, one pixel from the peak.
    e.plot([0, 63 / 32], [63 / 32, 0], color=".5", lw=0.48, ls="--")
    for axis in (e.xaxis, e.yaxis):
        axis.set_ticks([0, 1, 2], labels=["0", r"$\pi$", r"$2\pi$"])
    e.set(xlabel=r"Quasi-momentum $q_x$", ylabel=r"Quasi-momentum $q_y$")
    e.text(0.06, 1.52, r"$\Gamma$", color=".5", fontsize=6.1)
    e.text(1.09, 1.22, r"$M$", color=".5", fontsize=6.1)
    cut = frame(421.13, 214.44, 49.57, 49.57)
    cut.set(
        xlim=(-3.15, 66.15),
        ylim=(-2.115, 31.50),
        yticks=[0, 10, 20, 30],
        ylabel=r"Structure factor $S(\mathbf{q})$",
    )
    cut.set_xticks([0, 32, 64], labels=[r"$\Gamma$", r"$M$", r"$\Gamma$"])
    section = ref[ref.series == "cut"]
    cut.plot(section.x, section.value, lw=0.51, color=GREY, ls="--")
    curve(cut, section.x, np.diag(momentum), INK)

    f = frame(506.28, 214.44, 49.57, 49.57)
    f.set(
        xlim=(0.0, 0.25),
        ylim=(0.04, 0.19),
        xticks=[0.0, 0.1, 0.2],
        yticks=[0.05, 0.10, 0.15],
        xlabel=r"Temperature $T/t$",
        ylabel=r"Magnetization $(m^z)^2$",
    )
    f.grid(color="#b0b0b0", lw=0.43)
    moment = ref[ref.series == "moment"].iloc[0]
    f.axhspan(
        moment.value - moment.err_lo,
        moment.value + moment.err_hi,
        fc="#124b90",
        alpha=0.14,
        lw=0.0,
    )
    f.axhline(moment.value, color="#124b90", lw=0.47)
    f.axvline(moment.x, color="#124b90", ls="--", lw=0.47)
    f.text(0.175, 0.169, "exp.", color="#124b90", fontsize=5.1, va="bottom")
    published = ref[ref.series == "calibration"]
    f.plot(published.x, published.value, color=GREY, lw=0.5, ls="--")
    curve(f, scan["T"], scan[theory], INK, scan[theory + "_se"])
    return fig


def main(opt):
    ref = pd.read_csv(opt.folder / "source.csv")
    opt.assets.mkdir(parents=True, exist_ok=True)
    if opt.pdf is not None:
        opt.pdf.mkdir(parents=True, exist_ok=True)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in fonts)
    rc = {
        "font.family": family,
        "font.size": 5.85,
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.48,
        "axes.labelpad": 1.65,
        "figure.constrained_layout.use": False,
        "savefig.pad_inches": 0.0275,
    }
    for a in ("xtick", "ytick"):
        rc.update(
            {
                f"{a}.color": "black",
                f"{a}.labelsize": 5.75,
                f"{a}.direction": "in",
                f"{a}.major.size": 2.2,
                f"{a}.major.width": 0.48,
                f"{a}.major.pad": 2.55,
            }
        )
    with plotting.style(), mpl.rc_context(rc):
        for theory, c, radial, scan, _ in data(opt.folder, ref):
            fig = figure(ref, theory, c, radial, scan)
            stem = "xu25_fig3_" + theory
            target = opt.pdf / (stem + ".pdf") if opt.pdf is not None else None
            plotting.savefig(
                fig,
                target,
                webp=opt.assets / (stem + ".webp"),
                dpi=800,
                max_width=3100,
                close=True,
            )


if __name__ == "__main__":
    ex.run_cli(Options, main)
