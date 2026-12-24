#!/usr/bin/env python3
r"""Compare the saved runs with the published curves of arXiv:2503.24330v2 and draw both.

Reads `data/2503_24330/{totals.csv,pairs.csv,modes.nc,published.csv}`. Writes `comparison.csv`
(every published numerical point with the range of our draws) and `summary.csv` (one row per curve)
beside them, and the figures into `figures/`. Run from the repository root::

    python benchmarks/gaussian_cooling/code/figure-reproduction/figures_2503_24330.py
"""

from collections import defaultdict
import csv
from pathlib import Path

import jax
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import xarray as xr

import gaussianx as ng
from gaussianx.experiment import write_rows
from gaussianx.models import gaussian_cooling as gc

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/2503_24330"
ASSETS = HERE.parents[3] / "docs/assets/benchmarks/molpeceres_2025_cooling"
THIRD = np.pi / 3
K = np.arange(101)
EPS = np.sqrt(1 + np.sin(2 * THIRD) * np.cos(2 * np.pi * K / 200))


def rows(name):
    with open(DATA / name, newline="") as stream:
        return list(csv.DictReader(stream))


def published():
    curves = defaultdict(list)
    for r in rows("published.csv"):
        curves[r["figure"], r["curve"]].append((float(r["x"]), float(r["y"])))
    return {key: np.array(value).T for key, value in curves.items()}


def scan(table, figure, x, y, **match):
    """Abscissae and an array (draws, points) of the rows of `figure` with the given settings."""
    out = defaultdict(list)
    for r in table:
        if r["figure"] == figure and all(np.isclose(float(r[k]), v) for k, v in match.items()):
            out[float(r[x])].append(float(r[y] or "nan"))
    xs = np.array(sorted(out))
    return xs, np.array([out[a] for a in xs]).T


class Comparison:
    """Collects the published numerical points beside the draws of a run."""

    def __init__(self):
        self.points, self.summary = [], []

    def add(self, figure, curve, run, quantity, xp, yp, x, draws):
        """Compare published `(xp, yp)` with `draws` (draw, point) at `x`, matching the nearest abscissa."""
        near = np.abs(xp[:, None] - x[None]).argmin(1)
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
HALF, FIFTH = (0, 50, 100), (0, 20, 40, 60, 80, 100)


def band(ax, x, draws, color, label=None, **style):
    """Median of the draws as a line and their full range as a band."""
    ax.plot(x, np.median(draws, 0), color=color, label=label, **{"lw": 1.0} | style)
    if len(draws) > 1:
        ax.fill_between(x, draws.min(0), draws.max(0), color=color, alpha=0.2, lw=0)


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


def resonances(ax, R):
    for r in range(1, R + 1):
        ax.axvline(100 * r / (R + 1), ls=":", color=RESONANCE, lw=0.8, zorder=0)


def analytical(theta, g, t, R=1, kappa=0.0):
    """Relative energy and rate per cycle of every mode at weak coupling (Eqs. 44, 45 and 52)."""
    with jax.enable_x64():
        eps = gc.dispersion(theta, 2 * np.pi * K / 200)
        Deltas = gc.dispersion(theta, np.pi * np.arange(1, R + 1) / (R + 1))
        cooling, heating = (np.asarray(x) for x in gc.averaged_rates(eps, g, Deltas, t, kappa))
    return 2 * heating / (cooling + heating), cooling + heating


def save(fig, name):
    ng.plotting.savefig(fig, HERE / f"figures/{name}.pdf", webp=ASSETS / f"{name}.webp", close=True)


def main():
    P, totals, pairs, modes = published(), rows("totals.csv"), rows("pairs.csv"), xr.open_dataset(DATA / "modes.nc")
    compare = Comparison()

    def mode(run, field="E"):
        """Draws (draw, k) of a run on 200 sites."""
        a = modes[field].sel(run=run).values.astype(float)
        return a[~np.isnan(a).all(1)]

    def relative(run):
        return mode(run) / EPS + 1

    with ng.plotting.style(), plt.rc_context(PAPER):
        # Fig. 3: fixed cycle time, drawn at the t = 20 of the scripts. The stated t = 10 is compared in the tables.
        fig, panel = page(1400, 442)
        a = panel(85, 16, 661, 352, xlim=(0, 100), ylim=(-2, 2), yticks=(-2, -1, 0, 1, 2), xlabel="$k$", ylabel="$E_k$")
        b = panel(805, 16, 1378, 352, xlim=(0, 100), ylim=(0, 2), yticks=(0, 0.5, 1, 1.5, 2), xlabel="$k$", ylabel="$e_k$")
        a.plot(K, EPS, color=YELLOW, lw=1)
        dots(a, P["3a", "initial"], YELLOW, every=3)
        a.plot(K, -EPS, color=GRAY, lw=1)
        a.text(58, 0.97, "Initial", color=YELLOW)
        a.text(66, -1.12, "GS", color=GRAY)
        for i, (n, color, marker) in enumerate(((10, RED, "s"), (100, SKY, "D"), (1000, VIOLET, "^"))):
            for name in ("3", "3-scripts"):
                compare.add("3a", f"n={n}", name, "E_k", *P["3a", f"n{n}"], K, mode(f"{name}/{i}", "E_first_pass"))
            band(a, K, mode(f"3-scripts/{i}", "E_first_pass"), color)
            dots(a, P["3a", f"n{n}"], color, marker, every=3)
            a.plot([], [], marker=marker, mfc="none", color=color, ms=3, lw=1, label=f"$n=10^{{{i + 1}}}$" if i else "$n=10$")
        a.legend(loc="lower center", ncols=3)
        for name in ("3", "3-scripts"):
            compare.add("3b", "n1000", name, "e_k, steady state", *P["3b", "n1000"], K, relative(f"{name}/2"))
        band(b, K, relative("3-scripts/2"), VIOLET)
        dots(b, P["3b", "n1000"], VIOLET, "^")
        for ax in (a, b):
            resonances(ax, 1)
        save(fig, "fig3_single_time")

        # Figs. 4, 7, 8: energies and rates for one, three and nine frequencies.
        fig, panel = page(1400, 1264)
        for run, t, R, box, inset, ylim, ylim_inset, rate_box, rate_max, rate_step, names in (
            ("4/0", 20, 1, (109, 16, 668, 349), (185, 39, 481, 153), (-1.5, 0), (0, 0.4),
             (815, 16, 1378, 349), 600, 200, "4"),
            ("7/0", 50, 3, (109, 467, 670, 800), (185, 479, 482, 593), (-1.5, -0.3), (0, 0.2),
             (832, 470, 1378, 801), 4000, 1000, "7"),
            ("8/0", 50, 9, None, (105, 939, 337, 1179), None, (0, 0.04), (443, 939, 674, 1179), 6e3, 2e3, "8ab"),
            ("8/1", 200, 9, None, (814, 939, 1045, 1179), None, (0, 0.04), (1151, 939, 1382, 1179), 6e4, 2e4, "8cd"),
        ):
            relative_panel, rate_panel = (f"{names}a-inset", f"{names}b") if box else (f"8{names[1]}", f"8{names[2]}")
            e, alpha = relative(run), mode(run, "alpha") / 1e-8
            e_line, rate_line = analytical(THIRD, 1e-4, t, R)
            if box:
                ax = panel(*box, xlim=(0, 100), ylim=ylim, yticks=[y for y in (-1.5, -1, -0.5, 0) if y <= ylim[1]],
                           xlabel="$k$", ylabel="$E_k$")
                band(ax, K, mode(run), ORANGE, "Calculated")
                ax.plot(K, EPS * (e_line - 1), "--", color=ORANGE, lw=1, label="Analytical")
                ax.plot(K, -EPS, "-.", color=GRAY, lw=1, label="GS")
                dots(ax, P[f"{names}a", "numerical"], ORANGE, every=4, label="Published")
                ax.legend(loc="lower right")
                if R > 1:
                    resonances(ax, R)
            ax = panel(*inset, xlim=(0, 100), ylim=ylim_inset, xticks=HALF, yticks=(0, ylim_inset[1] / 2, ylim_inset[1]),
                       ylabel="$e_k$")
            rate_ax = panel(*rate_box, xlim=(0, 100), ylim=(0, rate_max), xticks=FIFTH if box else HALF,
                            yticks=np.arange(0, rate_max + 1, rate_step),
                            xlabel="$k$", ylabel=r"$\alpha_k/g^2$")
            for axis, values, line, color, name in (
                (ax, e, e_line, ORANGE, relative_panel), (rate_ax, alpha * R, rate_line * R / 1e-8, BLUE, rate_panel),
            ):
                band(axis, K, values, color, "Calculated")
                axis.plot(K, line, "--", color=color, lw=1, label="Analytical")
                dots(axis, P[name, "numerical"], color, every=(6 if axis is ax else 2) if box else 1, label="Published")
                resonances(axis, R)
            if box:
                ax.tick_params(labelsize=7.5)
                ax.set_xlabel("$k$", fontsize=8, labelpad=0)
                ax.yaxis.label.set_size(8)
                if R == 1:
                    rate_ax.legend(loc="upper right")
            else:
                ax.set_xlabel("$k$")
                scientific(rate_ax.yaxis, 3 if t == 50 else 4)
            compare.add(relative_panel, "numerical", run, "e_k", *P[relative_panel, "numerical"], K, e)
            compare.add(rate_panel, "numerical", run, "alpha_k/g^2 per elementary cycle", *P[rate_panel, "numerical"], K, alpha)
            if R > 1:
                compare.add(rate_panel, "numerical", run, "R alpha_k/g^2", *P[rate_panel, "numerical"], K, alpha * R)
        save(fig, "fig4_7_8_frequencies")

        # Figs. 5 and 6: scan of theta. The full Fock map also has the eigenvalue exp(-alpha/2).
        fig, panel = page(1400, 359)
        weight = np.where(np.isin(K, (0, 100)), 0.5, 1.0)
        for figure, g, energy, rate, left, right, marker, e_max, limits in (
            ("5", 1e-4, "5a", "5b", 69, 418, "o", 0.066, (0, 560)), ("6", 1e-3, "6a", "6d", 527, 767, "o", 0.066, (3, 600)),
            ("6", 1e-2, "6b", "6e", 840, 1080, "s", 0.066, (1, 500)), ("6", 1e-1, "6c", "6f", 1154, 1394, "D", 0.1, (0.8, 500)),
        ):
            x, e = scan(totals, figure, "theta", "e", g=g)
            _, alpha = scan(totals, figure, "theta", "alpha", g=g)
            lines = [analytical(theta, g, 20) for theta in x]
            weights = [weight * np.asarray(gc.dispersion(theta, 2 * np.pi * K / 200)) for theta in x]
            x = x / np.pi
            xlim = (0, 0.5) if figure == "5" else (-0.02, 0.52)
            top, bottom = ((28, 143), (188, 303)) if figure == "5" else ((36, 142), (184, 291))
            ax = panel(left, top[0], right, top[1], xlim=xlim, ylim=(0, e_max), yticks=(0, 0.05, 0.1)[: 2 + (e_max == 0.1)], title=f"$g=10^{{{round(np.log10(g))}}}$")
            band(ax, x, e, ORANGE, "Calculated")
            ax.plot(x, [np.average(line[0], weights=w) for line, w in zip(lines, weights)], "--", color=ORANGE, lw=1,
                    label="Analytical")
            dots(ax, P[energy, "numerical"], ORANGE, marker, label="Published")
            compare.add(energy, "numerical", figure, "e", *P[energy, "numerical"], x, e)
            rate_ax = panel(left, bottom[0], right, bottom[1], xlim=xlim, ylim=limits, xlabel=r"$\theta/\pi$",
                            yscale="linear" if figure == "5" else "log")
            if figure == "5":
                rate_ax.set_yticks((0, 500))
            for power, color, label in ((1, BLUE, r"$(1-e^{-L\alpha})/L$"), (0.5, GRAY, r"$(1-e^{-L\alpha/2})/L$")):
                contraction = -np.expm1(-100 * power * alpha) / (100 * g**2)
                band(rate_ax, x, contraction, color, label)
                compare.add(rate, "numerical", figure, f"[1-exp(-L alpha{'' if power == 1 else '/2'})]/(L g^2)",
                            *P[rate, "numerical"], x, contraction)
            rate_ax.plot(x, [line[1].min() / g**2 for line in lines], "--", color=BLUE, lw=1)
            compare.add(rate, "numerical", figure, "alpha/g^2", *P[rate, "numerical"], x, alpha / g**2)
            dots(rate_ax, P[rate, "numerical"], BLUE, marker)
            if left < 600:
                ax.set_ylabel("$e$")
                rate_ax.set_ylabel(r"$\alpha/g^2$")
            if figure == "5":
                ax.legend(loc="lower center", fontsize=6, labelspacing=0.2)
                rate_ax.legend(loc="upper center", fontsize=6)
        save(fig, "fig5_6_theta")

        # Figs. 9 and 10: many frequencies.
        fig, panel = page(1400, 313)
        ax = panel(66, 10, 371, 262, xlim=(0, 250), xticks=range(0, 251, 50), yscale="log", ylim=(3.8e-3, 1), xlabel="$R$", ylabel="$e$")
        for g, color, marker in ((1e-1, ORANGE, "o"), (1e-2, BLUE, "s"), (1e-3, GREEN, "D")):
            x, e = scan(totals, "9", "R", "e", g=g)
            band(ax, x, e, color)
            dots(ax, P["9", f"g{g:g}"], color, marker)
            ax.plot([], [], marker=marker, mfc="none", color=color, ms=3, lw=1, label=f"$g=10^{{{round(np.log10(g))}}}$")
            compare.add("9", f"g={g:g}", "9", "e", *P["9", f"g{g:g}"], x, e)
        ax.legend(loc="center right", bbox_to_anchor=(1, 0.47), fontsize=6.5, frameon=True)
        ax = panel(477, 12, 872, 249, xlim=(0, 5000), ylim=(0, 0.04), yticks=(0, 0.01, 0.02, 0.03, 0.04), xlabel="$N$", ylabel="$e$")
        for name, g, t, color, marker in (
            ("purple-x", 1e-2, 10, PURPLE, "x"), ("yellow-o", 1e-2, 20, YELLOW, "o"), ("orange-plus", 1e-3, 20, ORANGE, "+"),
            ("blue-star", 1e-3, 50, rgb(0, 45, 74), "*"), ("green-o", 1e-3, 200, GREEN, "o"),
        ):
            x, e = scan(totals, "10a", "N", "e", g=g, t=t)
            band(ax, x, e, color)
            dots(ax, P["10a", name], color, marker)
            compare.add("10a", f"g={g:g}, t={t}", "10a", "e", *P["10a", name], x, e)
        ax = panel(991, 10, 1387, 249, xlim=(0, 1e5), ylim=(0, 0.25), yticks=(0, 0.05, 0.1, 0.15, 0.2),
                   xticks=range(0, 100_001, 20_000), xlabel="$N$", ylabel="$e_k$")
        for solid, dashed, g, color in (("solid:2", "dashed-top", 1e-2, rgb(30, 75, 93)),
                                        ("solid:1", "dashed-middle", 5e-3, GREEN), ("solid:0", "dashed-bottom", 1e-3, PURPLE)):
            for curve, field, ls, k, c in ((solid, "e_N8", "-", "N/8", PURE_BLUE), (dashed, "e_N4", "--", "N/4", color)):
                x, e = scan(pairs, "10b", "N", field, g=g)
                band(ax, x, e, c, ls=ls)
                dots(ax, P["10b", curve], c)
                compare.add("10b", f"g={g:g}, k={k}", "10b", "e_k", *P["10b", curve], x, e)
        scientific(ax.xaxis, 4)
        save(fig, "fig9_10_many_frequencies")

        # Fig. 11: noise with one frequency, at the settings of the scripts (t = 50).
        fig, panel = page(642, 767)
        axes = (
            panel(91, 17, 621, 305, xlim=(0, 100), ylim=(-1.5, 0), yticks=(-1.5, -1, -0.5, 0), xlabel="$k$", ylabel="$E_k$"),
            panel(91, 378, 321, 683, xlim=(0, 100), ylim=(0, 1), xticks=HALF, yticks=(0, 0.5, 1), xlabel="$k$", ylabel="$e_k$"),
            panel(393, 378, 621, 683, xlim=(0, 100), ylim=(0, 3.1e5), xticks=HALF, yticks=(0, 1e5, 2e5, 3e5), xlabel="$k$", ylabel=r"$\alpha_k/g^2$"),
        )
        axes[0].plot(K, -EPS, "--", color=GRAY, lw=1)
        for i, (name, ratio, color, marker) in enumerate((("orange", 0, ORANGE, "+"), ("blue", 0.1, BLUE, "x"),
                                                          ("green", 0.3, GREEN, "+"), ("purple", 1, PURPLE, "o"))):
            run, stated = f"11-scripts/{i}", f"11/{(0, 2, 3, 4)[i]}"
            e_line, rate_line = analytical(THIRD, 1e-4, 50, kappa=ratio * 1e-8)
            for ax, letter, quantity, line, value in (
                (axes[0], "11a", "E_k", EPS * (e_line - 1), mode), (axes[1], "11b", "e_k", e_line, relative),
                (axes[2], "11c", "L alpha_k/g^2", 100 * rate_line / 1e-8, lambda run: 100 * mode(run, "alpha") / 1e-8),
            ):
                band(ax, K, value(run), color)
                ax.plot(K, line, "--", color=color, lw=0.8)
                symbols = P[letter, f"{name}-symbol"]
                dots(ax, symbols, color, marker, every=2)
                compare.add(letter, f"{name}, numerical", run, quantity, *symbols, K, value(run))
                compare.add(letter, f"{name}, analytical", run, quantity, *P[letter, name], K, value(run))
                # The stated settings: t = 20 and the same noise strength.
                compare.add(letter, f"{name}, numerical", stated, quantity, *symbols, K, value(stated))
        for ax in axes:
            resonances(ax, 1)
        scientific(axes[2].yaxis, 5)
        save(fig, "fig11_noise")

        # Fig. 12: noise and many frequencies, with 100 cycles in total and noise on the chain only, as in the scripts.
        fig, panel = page(1220, 1142)
        for i in range(9):
            row, column = divmod(i, 3)
            left, right = ((101, 402), (498, 801), (896, 1199))[column]
            top, bottom = ((41, 309), (414, 684), (788, 1057))[row]
            r = next(r for r in totals if r["figure"] == "12" and int(r["index"]) == 3 * i)
            kappa = float(r["kappa"])
            power = int(np.floor(np.log10(kappa))) if kappa else 0
            digit = round(kappa / 10**power)
            noise = f"{digit}\\times" * (digit > 1) + f"10^{{{power}}}" if kappa else "0"
            ax = panel(left, top, right, bottom, xlim=(0, 100), ylim=(-1.5, 0 if column else -0.3),
                       xticks=HALF, yticks=(-1.5, -1, -0.5, 0)[: 4 if column else 3])
            ax.set_title(rf"({'abcdefghi'[i]}) $g={float(r['g']):g}$, $\kappa={noise}$")
            for j, (R, color, ls) in enumerate(((1, PURE_BLUE, "-"), (11, ORANGE, "--"), (21, YELLOW, "-."))):
                xy = P[f"12{'abcdefghi'[i]}", f"R{R}"]
                for name in ("12-scripts", "12"):  # then the protocol of the text, 100 sweeps with noise on both legs
                    compare.add(f"12{'abcdefghi'[i]}", f"R={R}", name, "E_k", *xy, K, mode(f"{name}/{3 * i + j}"))
                band(ax, K, mode(f"12-scripts/{3 * i + j}"), color, ls=ls)
                dots(ax, xy, color)
            ax.plot(K[1::10], -EPS[1::10], "+", color=PURPLE, ms=5, mew=1)
            if row == 2:
                ax.set_xlabel("$k$")
            if column == 0:
                ax.set_ylabel("$E_k$")
        save(fig, "fig12_noise_many_frequencies")

    write_rows(DATA / "comparison.csv", compare.points)
    write_rows(DATA / "summary.csv", compare.summary)
    print(f"{len(compare.points)} points of {len(compare.summary)} curves")


if __name__ == "__main__":
    main()
