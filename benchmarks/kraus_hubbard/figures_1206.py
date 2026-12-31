"""Fig. 2 of `arXiv:1206.3102` with the shape, places, limits, symbols and colors of the published panels."""

import pandas as pd
from matplotlib import pyplot as plt

from gaussianx import plotting

# Left, upper, right and lower edges of the picture and of its panels in points
PAGE = (0, 0, 777.2, 538.9)
FRAMES = {
    "a": (45.8, 18.1, 389.9, 220.4),
    "b": (422.3, 16.0, 769.6, 220.2),
    "c": (48.3, 281.9, 395.6, 486.1),
    "d": (422.3, 282.9, 769.6, 487.1),
}
DASHED = (0, (5, 1.5, 1.2, 1.5))
TIME = {"xlim": (0, 417), "xticks": [0, 200, 400]}


def draw_fig2(correlations: pd.DataFrame, evolution: pd.DataFrame) -> plt.Figure:
    fig = plotting.page_figure(PAGE, width=6.3)

    def panel(name, letter, ticks, xlabel="t", **settings):
        ax = plotting.framed_axes(fig, FRAMES[name], PAGE, yticks=ticks, yticklabels=map(str, ticks), **settings)
        ax.tick_params(labelsize=11, pad=4)
        ax.set_xlabel(xlabel, fontsize=11, labelpad=0)
        ax.text(*letter, f"{name})", transform=ax.transAxes, family="serif", fontsize=13, va="center")
        return ax

    def lines(ax, *curves):
        return [
            ax.plot("t", name, data=evolution, color=color, ls=dashes, lw=1.2, label=label)[0]
            for name, color, dashes, label in curves
        ]

    def legend(ax, corner, place, handles=None):
        box = ax.legend(
            handles=handles or ax.lines,
            loc=corner,
            bbox_to_anchor=place,
            borderaxespad=0,
            fontsize=10,
            frameon=True,
            fancybox=False,
            framealpha=1,
            edgecolor="black",
        )
        box.get_frame().set_linewidth(0.5)
        ax.add_artist(box)

    ax = panel("a", (0.92, 0.9), [0.25, 0.5, 0.75, 1], xlabel="site x", xlim=(1, 4), ylim=(0, 1), xticks=range(1, 5))
    symbols = {"data": correlations, "mfc": "none", "mew": 1.2, "clip_on": False, "zorder": 3}
    ax.plot("x", "af_init", "ks:", ms=5.5, lw=1.2, label=r"$\rho_0$ AF", **symbols)
    ax.plot("x", "fm_final", "ro", ms=7, label=r"$\rho_s$ FM", **symbols)
    legend(ax, "upper left", (0.014, 0.965))

    ax = panel("b", (0.035, 0.9), [0, 1, 2, 3], ylim=(0, 3), **TIME)
    lines(ax, ("dG_fro", "black", "-", r"d$\Gamma$"), ("drho_fro", "red", DASHED, r"d$\rho$"))
    legend(ax, "upper right", (0.986, 0.975))

    ax = panel("c", (0.92, 0.88), [0, 0.5, 1], ylim=(0, 1), **TIME)
    lines(ax, ("pur_ex", "black", "-", r"p$_\rho$"), ("pur_fgs", "red", DASHED, r"p$_{\rho_G}$"))
    legend(ax, "lower left", (0.394, 0.024))

    ax = panel("d", (0.93, 0.86), [0, 1, 2, 3, 4], ylim=(0, 4), **TIME)
    arrow = {"arrowstyle": "-|>", "color": "black", "shrinkA": 0, "shrinkB": 0}
    for spin, sign, color, upper_edge, tip, tail in (
        ("nup", r"\uparrow", "black", 0.972, (51.5, 3.83), (121, 3.17)),
        ("ndn", r"\downarrow", "red", 0.446, (51.5, 0.16), (121, 0.82)),
    ):
        exact = f"{spin}_ex", color, "-", rf"$n_{sign}^{{(\rho)}}$"
        gaussian = f"{spin}_fgs", color, DASHED, rf"$n_{sign}^{{(\rho_G)}}$"
        legend(ax, "upper left", (0.292, upper_edge), lines(ax, exact, gaussian))
        ax.annotate("", tip, tail, arrowprops=arrow)
    return fig
