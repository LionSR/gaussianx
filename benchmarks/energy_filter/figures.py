"""Render Lu, Bañuls & Cirac (2021), Figs. 2–6, from existing CSVs.

Run with Python and Poppler's pdftoppm on PATH. No simulation or redigitization
is performed, and the input tables are not modified.
"""

import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

from gaussianx import plotting

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
DELTA = {1: plotting.RUST, 4: plotting.BLUE}
COUPLING = {"a": plotting.TEAL, "b": plotting.PLUM}
GUARDED = r"Fock Metropolis, guarded ($D\geq10^{-8}$)"
PAPER = "Paper MC (digitized)"
GUARD_NOTE = r"The guard changes the target; raw $x=3$ ordinary MC is not shown."


def export(fig, number):
    pdf = OUT / f"fig{number}.pdf"
    plotting.savefig(fig, pdf)
    plt.close(fig)
    subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-r",
            "150",
            "-singlefile",
            str(pdf),
            str(pdf.with_suffix("")),
        ],
        check=True,
    )


def sample_figure(number, published, independent):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.85), sharey=True)
    if number == 2:
        title = r"Filter weight  |  $N=100,\ g=1,\ h=2,\ \delta=0.1,\ x=3$"
        ylabel = r"Filter weight $D_{\delta,k}(E_k)$"
        variants = (
            ("D", "o", plotting.INK, "Original"),
            ("D_r1", "+", plotting.BLUE, r"Optimized, $r=1$"),
            ("D_r04", "x", plotting.RUST, r"Optimized, $r=0.4$"),
        )
    else:
        title = r"Filtered energy  |  $N=100,\ g=1,\ h=2,\ x=3$"
        ylabel = "Energy shift per site"
        variants = (
            ("shift01", "^", plotting.TEAL, r"Original, $\delta=0.1$"),
            ("shift1", "o", plotting.INK, r"Original, $\delta=1$"),
            ("shift1_r1", "+", plotting.RUST, r"Optimized, $\delta=1,\ r=1$"),
        )
    for ax, data, name in zip(
        axes,
        (published, independent),
        ("(a) Paper (digitized)", "(b) Independent random sample"),
    ):
        for col, marker, color, label in variants:
            ax.plot(
                data[f"E{number}"],
                data[col],
                marker,
                mfc="none",
                color=color,
                ms=4.2,
                label=label,
            )
        ax.set(title=name, xlabel=r"Total mean energy $E_k$", xlim=(-31, 31))
        if number == 2:
            ax.set(yscale="log", ylim=(1e-4, 1))
        else:
            ax.axhline(0, color="0.8", lw=0.7, zorder=0)
            ax.set(ylim=(-0.009, 0.009), yticks=[-0.008, -0.004, 0, 0.004, 0.008])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    return fig


def key(label, *, color=plotting.INK, marker=None, linestyle="None"):
    return Line2D(
        [],
        [],
        label=label,
        color=color,
        marker=marker,
        mfc="none",
        ms=4.6,
        linestyle=linestyle,
    )


def trace(ax, frame, color, offset, *, kind="line"):
    data = frame[frame.kind == kind].sort_values("coordinate")
    ax.plot(
        data.coordinate,
        data.trace - offset(data.coordinate),
        color=color,
        ls=":" if kind == "dotted" else "-",
        zorder=2.1 if kind == "dotted" else 2,
    )


def estimate(ax, data, col, color, marker, offset, *, small=False):
    y = data[col] - offset(data.coordinate)
    ax.plot(
        data.coordinate,
        y,
        marker,
        mfc="none",
        color=color,
        ms=3.5 if small else 4.7,
        zorder=4 if col == "paper" else 5,
    )
    if col != "paper":
        mixed = data[f"{col}_mixed"].eq(True) & data[f"{col}_mcse"].notna()
        if mixed.any():
            ax.errorbar(
                data.coordinate[mixed],
                y[mixed],
                yerr=data.loc[mixed, f"{col}_mcse"],
                fmt="none",
                ecolor=color,
                elinewidth=0.6,
                alpha=0.7,
                capsize=1.2,
                zorder=3,
            )


def no_offset(energy):
    return 0


def magnetization(
    ax, frame, color, ordinary, *, offset=no_offset, cutoff=False, small=False
):
    trace(ax, frame, color, offset)
    if frame.kind.eq("dotted").any():
        trace(ax, frame, color, offset, kind="dotted")
    if ordinary:
        data = frame[frame.kind == "mc"]
        estimate(ax, data, "paper", color, "o", offset, small=small)
        estimate(ax, data, ordinary, color, "x", offset, small=small)
    if cutoff:
        data = frame[frame.kind == "cutoff"]
        estimate(ax, data, "paper", color, "D", offset, small=small)
        estimate(ax, data, "mc", color, "+", offset, small=small)


def inset(ax, bounds):
    small = ax.inset_axes(bounds, zorder=8)
    plotting.box_spines(small, color=plotting.GRAY, linewidth=0.55)
    small.tick_params(labelsize=7, length=2, pad=2)
    return small


def residual(energy):
    # The source artwork subtracts 0.5 + 0.004 E, despite E/N in the caption.
    return 0.5 + 0.004 * energy


def microcanonical(number, frame):
    raw = number == 4
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.7), layout="none")
    fig.subplots_adjust(
        left=0.085, right=0.985, top=0.725, bottom=0.18 if raw else 0.225, wspace=0.27
    )
    fig.suptitle(
        rf"Microcanonical magnetization  |  $N={20 if raw else 100},\ x=3$", y=0.98
    )
    for ax, (panel, data), coupling in zip(
        axes, frame.groupby("panel", sort=True), (r"$g=1,\ h=2$", r"$g=2,\ h=1$")
    ):
        for delta, series in data.groupby("delta"):
            magnetization(ax, series, DELTA[delta], "mc" if raw else "guard")
        ax.set(
            title=f"({panel})  {coupling}",
            xlabel=r"Total energy $E$",
            ylabel=r"Magnetization $M_\delta$",
            xlim=(-30.8 if raw else -103, 1.6),
        )
        if panel == "a":
            ax.set(ylim=(0, 0.54), yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5])
            if not raw:
                sub = inset(ax, [0.52, 0.12, 0.45, 0.29])
                sub.axhline(0, color="0.8", lw=0.55, zorder=0)
                for delta, series in data.groupby("delta"):
                    magnetization(
                        sub,
                        series,
                        DELTA[delta],
                        "guard",
                        offset=residual,
                        cutoff=True,
                        small=True,
                    )
                sub.set(
                    xlim=(-103, 3),
                    ylim=(-0.053, 0.053),
                    xticks=[-100, -50, 0],
                    yticks=[-0.04, 0, 0.04],
                )
                sub.set_title(r"$M_\delta-0.5-0.004E$", fontsize=8, loc="center", pad=2)
        else:
            ax.set_ylim((0.29, 0.52) if raw else (0.32, 0.52))
    handles = [
        key(rf"Trace, $\delta={d}$", color=DELTA[d], linestyle="-") for d in (1, 4)
    ]
    if raw:
        handles += [key(r"Full sum, $\delta=1$", color=DELTA[1], linestyle=":")]
    handles += [
        key(PAPER, marker="o"),
        key(r"Fock Metropolis, raw ($x=3$)" if raw else GUARDED, marker="x"),
    ]
    if not raw:
        handles += [
            key("Paper, cutoff", marker="D"),
            key("Fock Metropolis, cutoff", marker="+"),
        ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncols=3 if raw else 4,
        columnspacing=1.3,
    )
    note = "Bars: ±1 MCSE for independent estimates passing mixing checks."
    if not raw:
        note = GUARD_NOTE + r"  Cutoff symbols use $D\geq10^{-2}$." + "\n" + note
    fig.text(
        0.5, 0.012, note, ha="center", va="bottom", fontsize=7.5, color=plotting.GRAY
    )
    return fig


def canonical(frame):
    fig, ax = plt.subplots(figsize=(6.3, 4.15), layout="none")
    fig.subplots_adjust(left=0.105, right=0.98, top=0.77, bottom=0.215)
    fig.suptitle(r"Canonical magnetization  |  $N=100,\ \delta=1,\ x=3$", y=0.98)
    # The source overlays ordinary and cutoff symbols on one set of axes.
    for panel, series in frame.groupby("panel"):
        magnetization(ax, series, COUPLING[panel], "guard", cutoff=True)
    ax.set(
        xlabel=r"Inverse temperature $\beta$",
        ylabel=r"Magnetization $M(\beta)$",
        xlim=(-0.13, 5.13),
        ylim=(0, 0.525),
        xticks=range(6),
    )
    handles = [
        key(label, color=COUPLING[p], linestyle="-")
        for p, label in (
            ("a", r"Gibbs, $g=0.3,\ h=0.8$"),
            ("b", r"Gibbs, $g=h=0.4$"),
        )
    ]
    handles += [
        key(PAPER, marker="o"),
        key(GUARDED, marker="x"),
        key("Paper, cutoff", marker="D"),
        key("Fock Metropolis, cutoff", marker="+"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncols=3,
        columnspacing=1.1,
    )
    fig.text(
        0.5,
        0.028,
        GUARD_NOTE
        + r"  Cutoff symbols use $D\geq10^{-2}$."
        + "\nNo independent estimates passed mixing checks.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=plotting.GRAY,
    )
    return fig


@plotting.style()
def main():
    OUT.mkdir(exist_ok=True)
    published = pd.read_csv(HERE / "paper.csv")
    independent = pd.read_csv(HERE / "filter.csv")
    comparison = pd.read_csv(
        HERE / "comparison.csv",
        usecols=[
            "figure",
            "panel",
            "kind",
            "delta",
            "coordinate",
            "paper",
            "trace",
            "mc",
            "mc_mcse",
            "mc_mixed",
            "guard",
            "guard_mcse",
            "guard_mixed",
        ],
    )
    for number in (2, 3):
        export(sample_figure(number, published, independent), number)
    for number in (4, 5):
        export(microcanonical(number, comparison[comparison.figure == number]), number)
    export(canonical(comparison[comparison.figure == 6]), 6)


if __name__ == "__main__":
    main()
