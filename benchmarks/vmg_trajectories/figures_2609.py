"""Figs. 2, 3 and A1 of `arXiv:2609.30225` with the places, limits, symbols and colors of the published panels.

`curves` holds abscissas, values and standard errors by panel and name, as made by `reproduce_2609_30225.py`.
"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import LogLocator

from gaussianx import plotting

# Left, upper, right and lower edges of the pictures and of their panels, in points
PAGES = {"2": (0, 0, 985.7, 501.7), "3": (0, 0, 942.9, 290.2), "A": (0, 0, 474.8, 300.9)}
FRAMES = {
    "2a": (66.8, 12.8, 321.3, 217.9),
    "2b": (66.8, 245.4, 321.3, 450.5),
    "2c": (395.4, 12.8, 649.9, 217.9),
    "2d": (395.4, 245.4, 649.9, 450.5),
    "2e": (724.0, 12.8, 978.5, 217.9),
    "2f": (724.0, 245.4, 978.5, 450.5),
    "3a": (42.9, 7.2, 352.9, 118.1),
    "3a, sites": (67.1, 34.8, 346.1, 42.6),
    "3b": (42.9, 129.2, 352.9, 240.0),
    "3b, sites": (290.5, 129.5, 338.4, 177.4),
    "3c": (434.1, 7.2, 678.8, 240.0),
    "3d": (691.0, 7.2, 935.7, 240.0),
    "A1": (65.8, 13.1, 467.6, 252.6),
}
BLUE, ORANGE, NAVY = "#1f77b4", "#ff7f0e", "#08306b"
PACKETS = {1: "#d6e6f4", 2: "#abd0e6", 4: "#3787c0", 6: NAVY}  # colors of the numbers of packets in Fig. 2(b)
SYMBOLS = {  # marker and color of the scales in Fig. 2(e, f) and of the lattices in Fig. 3(c, d)
    "8": (">", "#79d6ae"),
    "16": ("8", "#40b7ad"),
    "32": ("s", "#3496a9"),
    "64": ("p", "#3573a1"),
    "128": ("*", "#3e5095"),
    "256": ("h", "#3d3164"),
    "512": ("H", "#291a31"),
    "1024": ("D", "#0b0405"),
    "4x1": (">", "#7cd6af"),
    "8x1": ("8", "#3fb5ad"),
    "16x1": ("s", "#347fa4"),
    "32x1": ("p", "#3e3469"),
    "2x2": (">", "#7cd6af"),
    "4x4": ("<", "#347fa4"),
    "6x6": ("^", "#372851"),
}
POPULATION = r"\langle \hat{n}_\pi \rangle"
DASHED = {"color": "k", "ls": "--", "lw": 0.9, "label": "MF"}


def panel(fig: plt.Figure, name: str, title: str, **settings) -> plt.Axes:
    """Axes at the place of a panel, with ticks on the outer side."""
    ax = plotting.framed_axes(fig, FRAMES[name], PAGES[name[0]], **settings)
    ax.spines[:].set_linewidth(0.6)
    ax.tick_params(which="both", direction="out", top=False, right=False, labelsize=7, width=0.5, pad=2)
    ax.tick_params(which="major", length=2.5)
    ax.tick_params(which="minor", length=1.3)
    for axis in (ax.xaxis, ax.yaxis):
        axis.label.set_size(8)
        axis.labelpad = 2
    ax.text(0.04, 0.96, title, transform=ax.transAxes, va="top", fontsize=8)
    return ax


def legend(ax: plt.Axes, place: tuple[float, float], fontsize: float = 7, **settings) -> None:
    """Legend with its upper left corner at a place in units of the axes."""
    pads = {"handlelength": 1.8, "handletextpad": 0.6, "labelspacing": 0.3, "borderpad": 0, "borderaxespad": 0}
    ax.legend(loc="upper left", bbox_to_anchor=place, fontsize=fontsize, title_fontsize=fontsize, **pads | settings)


def symbols(ax: plt.Axes, curve: tuple, marker: str, color: str, label: str, **style) -> None:
    """Symbols on a line, with error bars where the errors are known."""
    x, values, errors = curve
    ax.plot(x, values, marker=marker, color=color, label=label, **{"ms": 2.8, "mew": 0, "lw": 0.8, **style})
    ax.errorbar(x, values, errors, fmt="none", ecolor=color, elinewidth=0.6)


def dimer(shared: dict, curves: dict) -> plt.Figure:
    """Fig. 2."""
    fig = plotting.page_figure(PAGES["2"], 6.3)
    dotted = {"color": "k", "ls": (0, (1, 1.2)), "label": "Exact"}

    times = {"xlim": (-0.5, 10.5), "xticks": (0, 5, 10)}
    ax = panel(fig, "2a", "(a)", ylim=(-0.05, 1.14), ylabel=f"${POPULATION}(t)$", xticklabels=[], **times)
    ax.plot(shared["ts"], shared["npi_nc4"], color=BLUE, lw=0.9, label="sVMG")
    ax.plot(shared["ts"], shared["npi_exact"], lw=0.7, **dotted)
    legend(ax, (0.42, 0.21))

    settings = {"yscale": "log", "ylim": (1e-9, 10**0.5), "xlabel": r"$\gamma t$", **times}
    ax = panel(fig, "2b", "  (b)", ylabel=f"$|$Relative error in ${POPULATION}(t)|$", **settings)
    ax.set_yticks((1e-9, 1e-6, 1e-3, 1))
    ax.yaxis.set_minor_locator(LogLocator(subs=range(2, 10), numticks=99))
    for components, color in PACKETS.items():
        ax.plot(shared["ts"], shared[f"err_nc{components}"], color=color, lw=0.8, label=str(components))
    legend(ax, (0.42, 0.31), ncols=2, title="$N_c$")

    drives = {"xlim": (1.35, 4.65), "xticks": (2, 3, 4)}
    settings = {"ylim": (0, 0.9), "yticks": np.arange(5) / 5, "ylabel": rf"$\overline{{{POPULATION}}}$"}
    ax = panel(fig, "2c", "(c)", xticklabels=[], **drives, **settings)
    settings = {"ylim": (0.015, 0.09), "yticks": np.arange(1, 5) / 50, "ylabel": r"$\overline{S_2}$"}
    for name, ax in (("2c", ax), ("2d", panel(fig, "2d", "(d)", xlabel=r"$F / \gamma$", **drives, **settings))):
        ax.plot(*curves[name, "exact"][:2], lw=1, **dotted)
        symbols(ax, curves[name, "sVMG"], "*", NAVY, "sVMG", ms=5.5, ls="none")
        for method, marker in (("GTA", "o"), ("TWA", "^")):
            if (name, method) in curves:
                ax.plot(*curves[name, method][:2], marker, mfc="none", mec="0.5", ms=3.7, mew=0.5, label=method)
        legend(ax, (0.04, 0.85) if name == "2c" else (0.62, 0.5))

    drives = {"xlim": (0.8, 5.2), "xticks": range(1, 6)}
    settings = {"ylim": (-0.012, 0.2703), "yticks": np.arange(6) / 20, "xticklabels": []}  # up to 0.25 in the paper
    ax = panel(fig, "2e", "", ylabel=rf"$\overline{{{POPULATION}}} / \mathcal{{N}}$", **drives, **settings)
    settings = {"ylim": (-0.0033, 0.1289), "yticks": 0.03 * np.arange(5), "xlabel": r"$F / \gamma$"}
    for name, ax in (("2e", ax), ("2f", panel(fig, "2f", "", ylabel=r"$\overline{S_2}$", **drives, **settings))):
        ax.text(0.96, 0.96, f"({name[1]})", transform=ax.transAxes, ha="right", va="top", fontsize=8)
        for scale in ("8", "16", "32", "64", "128", "256", "512", "1024"):
            symbols(ax, curves[name, scale], *SYMBOLS[scale], scale)
        ax.plot(*curves[name, "MF"][:2], **DASHED)
        if name == "2e":
            legend(ax, (0.03, 0.97), 6, title=r"$\mathcal{N}$", labelspacing=0.2, handlelength=1.6)
    return fig


def lattices(examples: dict, curves: dict) -> plt.Figure:
    """Fig. 3."""
    fig = plotting.page_figure(PAGES["3"], 6.3)
    settings = {"xlim": (-3, 63), "xticks": (0, 20, 40, 60), "ylim": (-0.1, 3.2), "yticks": (0, 2)}
    for name, dim, shape, height in (("3a", "1d", r"36 \times 1", 0.667), ("3b", "2d", r"6 \times 6", 0.545)):
        title = f"({name[1]}) {dim.upper()}: $N = {shape}$"
        ax = panel(fig, name, title, ylabel=r"$\langle \hat{n}_i \rangle(t)$", **settings)
        for i, color, label in ((0, BLUE, r"$i \in A$"), (2, ORANGE, r"$i \in B$")):
            mean, deviation = examples[f"stats_{dim}"][:, i : i + 2].T
            ax.fill_between(examples["ts"], mean - deviation, mean + deviation, color=color, alpha=0.3, lw=0)
            ax.plot(examples["ts"], mean, color=color, lw=0.8, label=label)
        ax.axvline(50, ymax=height, color="k", ls=":", lw=0.8)
        inset = plotting.framed_axes(fig, FRAMES[f"{name}, sites"], PAGES["3"])
        inset.imshow(np.atleast_2d(examples[f"snap_{dim}_t50"]), cmap="Blues", aspect="auto")
        inset.set(xticks=(), yticks=())
    ring, _, square, _ = fig.axes
    ring.set_xticklabels([])
    square.set_xlabel(r"$\gamma t$")
    legend(square, (0.57, 0.92), handlelength=1.4)

    settings = {"xlim": (0.7, 7.3), "xticks": (2, 4, 6), "ylim": (-0.0142, 0.2973), "yticks": (0, 0.1, 0.2)}
    for name, dim, shapes in (("3c", "1D", ("4x1", "8x1", "16x1", "32x1")), ("3d", "2D", ("2x2", "4x4", "6x6"))):
        ax = panel(fig, name, f"({name[1]}) {dim}", xlabel=r"$F / \gamma$", **settings)
        for shape in shapes:
            symbols(ax, curves[name, shape], *SYMBOLS[shape], f"${shape.replace('x', r' \times ')}$")
        ax.plot(*curves[name, "MF"][:2], **DASHED)
        legend(ax, (0.05, 0.87), 6.5, handlelength=1.6)
    *_, rings, squares = fig.axes
    rings.set_ylabel(rf"$\overline{{{POPULATION}}} / N$")
    squares.set_yticklabels([])
    return fig


def convergence(curves: dict) -> plt.Figure:
    """Fig. A1."""
    fig = plotting.page_figure(PAGES["A"], 3.4)
    settings = {"xlim": (0.85, 4.15), "xlabel": "$N_c$", "ylim": (0.05, 0.25), "yticks": np.arange(1, 6) / 20}
    ax = panel(fig, "A1", "", ylabel=rf"$\overline{{{POPULATION}}} / N$", **settings)
    for shape, color in (("6x6", BLUE), ("32x1", ORANGE)):
        label = f"$N = {shape.replace('x', r' \times ')}$"
        symbols(ax, curves["A1", shape], SYMBOLS[shape][0], color, label, ms=5, lw=1)
    ax.text(0.76, 0.97, "$F = 3.8\\gamma$\n$K = 2$", transform=ax.transAxes, va="top", fontsize=8)
    legend(ax, (0.64, 0.47), fontsize=8)
    return fig
