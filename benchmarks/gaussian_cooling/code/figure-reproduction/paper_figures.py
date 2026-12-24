"""Layout, colors and comparisons shared by the figure scripts of arXiv:2503.24330 and arXiv:2606.20551."""

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

import gaussianx as ng
from gaussianx.experiment import read_rows as rows

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[3] / "docs/assets/benchmarks"
COOLING_DATA, RANDOMIZED_DATA = (HERE.parents[1] / "data" / paper for paper in ("2503_24330", "2606_20551"))


def curves(path):
    """Curves of a table with the columns figure, curve, x and y, as arrays `(x, y)`."""
    found = defaultdict(list)
    for r in rows(path):
        found[r["figure"], r["curve"]].append((float(r["x"]), float(r["y"])))
    return {key: np.array(value).T for key, value in found.items()}


def second_of_pairs(x):
    """The increasing `x`, with the second of two equal values moved up by 1e-5."""
    x = np.asarray(x, float)
    return x + 1e-5 * (np.diff(x, prepend=x[0] - 1) < 1e-6)


class Comparison:
    """Collects the published numerical points beside the draws of a run."""

    def __init__(self):
        self.points, self.summary = [], []

    def add(self, figure, curve, run, quantity, xp, yp, x, draws):
        """Compare published `(xp, yp)` with `draws` (draw, point) at `x`, matching the nearest abscissa.

        Where two phases meet, both curves have the same abscissa twice, first for the phase on the left.
        """
        near = np.abs(second_of_pairs(xp)[:, None] - second_of_pairs(x)[None]).argmin(1)
        ours = draws[:, near]
        low, mid, high = ours.min(0), np.median(ours, 0), ours.max(0)
        for a, b, lo, m, hi in zip(x[near], yp, low, mid, high):
            self.points.append({
                "figure": figure, "curve": curve, "run": run, "quantity": quantity, "x": f"{a:.6g}",
                "published": f"{b:.5g}", "median": f"{m:.5g}", "min": f"{lo:.5g}", "max": f"{hi:.5g}",
                "difference": f"{m - b:.3g}",
            })
        # The file resolves about 1e-3 of an axis; without draws the range has no width.
        slack = 1e-3 * np.ptp(yp)
        self.summary.append({
            "figure": figure, "curve": curve, "run": run, "quantity": quantity, "points": len(yp),
            "draws": len(draws), "within_draws": int(np.sum((yp >= low - slack) & (yp <= high + slack))),
            "median_difference": f"{np.median(mid - yp):.3g}",
            "median_absolute_difference": f"{np.median(np.abs(mid - yp)):.3g}",
            "largest_absolute_difference": f"{np.abs(mid - yp).max():.3g}",
            "median_ratio": f"{np.median(mid / yp):.4g}",
            "median_half_range": f"{np.median((high - low) / 2):.3g}",
        })


def rgb(*percent):
    return tuple(x / 100 for x in percent)


# Colors of the published figures.
ORANGE, BLUE, GREEN, PURPLE = rgb(85, 33, 10), rgb(22, 49, 72), rgb(47, 67, 19), rgb(49, 18, 56)
YELLOW, RED, SKY, VIOLET = rgb(93, 69, 13), rgb(84, 24, 31), rgb(20, 60, 86), rgb(46, 44, 70)
PURE_BLUE, GRAY, RESONANCE = rgb(0, 0, 100), rgb(50, 50, 50), rgb(60, 25, 28)


# Fonts, frames and ticks of the published figures.
PAPER = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 9, "axes.labelsize": 11, "axes.titlesize": 10, "axes.titlelocation": "center", "legend.fontsize": 8,
    "legend.frameon": False, "legend.edgecolor": "black", "legend.fancybox": False, "legend.framealpha": 1,
    "figure.constrained_layout.use": False, "axes.linewidth": 1.1, "axes.edgecolor": "black", "text.color": "black",
    "axes.labelcolor": "black", "axes.titlecolor": "black",
    "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
} | {f"{a}tick.{key}": value for a in "xy" for key, value in (
    ("direction", "in"), ("color", "black"), ("labelcolor", "black"), ("minor.visible", True),
    ("major.width", 0.9), ("minor.width", 0.6), ("major.size", 3.5), ("minor.size", 2),
)} | {"xtick.top": True, "ytick.right": True}


def dots(ax, xy, color, marker="o", every=1, label=None):
    """Published points, with the symbol of the paper."""
    ax.plot(xy[0][::every], xy[1][::every], marker, mfc="none", mec=color, ms=3, mew=0.6, label=label)


def page(width, height):
    """A figure of the size of the published one in pixels, and a function that adds a panel at its position there."""
    fig = plt.figure(figsize=(width / 167, height / 167))  # 167 published pixels per inch

    def panel(left, top, right, bottom, **settings):
        ax = fig.add_axes((left / width, 1 - bottom / height, (right - left) / width, (bottom - top) / height))
        ax.set(**settings)
        if ax.get_yscale() == "linear":
            ax.yaxis.set_major_formatter(lambda y, _: f"${y:g}$")
        return ax

    return fig, panel


def scientific(axis, power):
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((power, power))
    axis.set_major_formatter(formatter)


def save(fig, name, record, prefix=""):
    """Write `figures/<prefix><name>.pdf` and the image of the website page `record`."""
    ng.plotting.savefig(fig, HERE / f"figures/{prefix}{name}.pdf", webp=ASSETS / record / f"{name}.webp", close=True)
