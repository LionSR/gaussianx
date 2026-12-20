"""Pair Guo et al. v3 panels with the archived 60-ion GaussianX echoes."""

import argparse
import csv
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from gaussianx import plotting

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "docs/assets/benchmarks/guo_2026_dicke"
COLORS = {"x": "red", "y": "green", "z": "blue"}
STYLES = {1: "--", 2: "-", 3: ":"}
SITE = {"group3": "M=60 · phase means", "zero": "M=60 · zero phases"}


def style(m):
    return STYLES.get(m, "-")


# Poppler pixel coordinates at 288 dpi (4 px/pt), left, top, right, bottom.
CROPS = {
    "fig1cf": (2, (950, 214, 2240, 1068)),
    "fig1g": (2, (1278, 1068, 1940, 1510)),
    "fig8": (10, (1254, 200, 2268, 1644)),
}


def paper_panels(pdf):
    """Crop the cited PDF only. Never infer the published curves from our CSVs."""
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != (
        "00e549b7680d41fda81c8e99204d4690b12ed30d079e9a66f98c1c3188a6f91e"
    ):
        raise ValueError("Crops require the original arXiv:2603.27627v3 PDF")
    for number in (2, 10):
        data = subprocess.check_output(
            [
                "pdftoppm",
                "-png",
                "-singlefile",
                "-r",
                "288",
                "-f",
                str(number),
                "-l",
                str(number),
                str(pdf.resolve()),
            ]
        )
        with Image.open(BytesIO(data)) as page:
            for key, (source, box) in CROPS.items():
                if source != number:
                    continue
                crop = page.crop(box)
                if key == "fig1cf":
                    # The edge of the schematic (a) extends below the (d) label.
                    # Stop the left margin there; keep every plot and label intact.
                    crop.paste("white", (0, 490, 32, crop.height))
                crop.save(OUT / f"orig_{key}.webp", lossless=True)


def load(name):
    data = np.genfromtxt(
        HERE / name, names=True, delimiter=",", dtype=None, encoding="utf8"
    )
    rows = {}
    for state in "xy":
        for m in STYLES:
            trace = data[(data["initial"] == state) & (data["clusters"] == m)]
            np.testing.assert_array_equal(trace["time_ms"], np.arange(17) / 4)
            rows[state, m] = trace
    return rows


def site_traces(echo, ref):
    for variant in SITE:
        for state in "xy":
            path = HERE / "individual" / f"{variant}_{state}_b4_s4_k6_n17_dt0.25.csv"
            data = np.genfromtxt(
                path, names=True, delimiter=",", dtype=None, encoding="utf8"
            )
            np.testing.assert_array_equal(data["time_ms"], ref[state, 2]["time_ms"])
            trace = {k: data[k] for k in ("x", "y", "z", "s2", "time_ms")}
            for k in COLORS:
                trace["mean_" + k] = np.cumsum(data[k]) / np.arange(1, len(data) + 1)
            echo[state, variant] = trace


def points(name, echo, ref, choices):
    """Export the same raw observations for each theory; prefix means aren't new shots."""
    with (HERE / f"guo-{name}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator=chr(10))
        writer.writerow(
            "task theory id observable time_ms value err_lo err_hi prediction mc_se finding reason".split()
        )
        for m in choices:
            for state in "xy":
                exp = ref[state, 2]
                for k in ["s2"] if name == "fig1g" else COLORS:
                    label = "Normalized S²" if k == "s2" else "σ" + k
                    for i, t in enumerate(exp["time_ms"]):
                        y = exp[k][i]
                        pred = echo[state, m][k][i]
                        err = None if k == "s2" else exp["se_" + k][i]
                        if err is None:
                            finding, reason = (
                                "inconclusive",
                                "No error on the archived second moments",
                            )
                        elif m in SITE:
                            finding, reason = (
                                "inconclusive",
                                "Individual phases unavailable",
                            )
                        else:
                            finding = (
                                "within" if y - err <= pred <= y + err else "outside"
                            )
                            reason = ""
                        writer.writerow(
                            [
                                f"guo-{name}",
                                m if m in SITE else f"m{m}",
                                f"{state}-{k}-{i}",
                                f"{label} from −{state}",
                                t,
                                y,
                                err,
                                err,
                                pred,
                                None,
                                finding,
                                reason,
                            ]
                        )


def axes(fig, rect, letter, left, *, spin=False):
    ax = fig.add_axes(rect)
    plotting.box_spines(ax)
    ax.set(xlim=(0, 4), xticks=range(5), xlabel="t (ms)")
    ax.xaxis.labelpad = 1
    if spin:
        # The published window starts at 0.5. Show the entire prediction as well.
        ax.set(ylim=(0.18, 1.02), yticks=np.arange(1, 6) / 5)
    else:
        ax.set(ylim=(-1.05, 1.05), yticks=np.arange(-2, 3) / 2)
    ax.tick_params(labelsize=10, pad=2)
    fig.text(left, rect[1] + rect[3], f"({letter})", fontsize=12, va="center")
    return ax


def spin_components(ax, echo, ref, state, groups, *, cumulative=False):
    exp = ref[state, 2]  # The same measurements are repeated for each group count.
    t = exp["time_ms"]
    for key, color in COLORS.items():
        for m in groups:
            trace = echo[state, m]
            y = trace["mean_" + key] if cumulative else trace[key]
            ax.plot(t, y, style(m), color=color)
        y, err = exp[key], exp["se_" + key]
        if cumulative:
            # Original plotting convention: dataplotrecord.py, lines 266–269.
            n = np.arange(1, len(t) + 1)
            y = np.cumsum(y) / n
            err = np.cumsum(err) / n / np.sqrt(n)
        ax.errorbar(
            t,
            y,
            yerr=err,
            fmt="o",
            color=color,
            ms=2.8,
            capsize=2,
            elinewidth=0.85,
            clip_on=False,
        )


def key(ax, groups, *, spin=False):
    labels = (
        {s: rf"$|-{s}\rangle^{{\otimes N}}$" for s in "xy"}
        if spin
        else {s: rf"$\sigma_{s}$" for s in COLORS}
    )
    symbols = [
        Line2D([], [], color=COLORS[s], lw=2, label=label)
        for s, label in labels.items()
    ]
    samples = [
        Line2D([], [], color="black", ls=style(m), label=SITE.get(m, f"M={m}"))
        for m in groups
    ]
    samples.append(Line2D([], [], color="black", ls="none", marker="o", label="Exp."))
    opts = dict(
        fontsize=9,
        borderaxespad=0.2,
        columnspacing=0.7,
        handletextpad=0.3,
        handlelength=1.6,
        borderpad=0.15,
    )
    if spin:
        ax.add_artist(
            ax.legend(
                handles=symbols, loc="lower left", bbox_to_anchor=(0, 0.19), **opts
            )
        )
        ax.legend(handles=samples, ncols=2, loc="lower left", **opts)
    else:
        ax.add_artist(ax.legend(handles=symbols, ncols=3, loc="upper left", **opts))
        ax.legend(
            handles=samples,
            ncols=len(samples),
            loc="upper left",
            bbox_to_anchor=(0, 0.89),
            **opts,
        )


def magnetization(fig, echo, ref, groups=(1, 2)):
    for row, state in enumerate("xy"):
        for col, letter in enumerate(("ce", "df")[row]):
            ax = axes(
                fig,
                (0.15 + 0.493 * col, 0.588 - 0.495 * row, 0.335, 0.374),
                letter,
                0.01 + 0.51 * col,
            )
            spin_components(ax, echo, ref, state, groups, cumulative=bool(col))
            if letter == "c":
                key(ax, groups)
    for x, label in (
        (0.064, "Normalized value"),
        (0.56, "Cumulative time-averaged value"),
    ):
        fig.text(x, 0.52, label, rotation=90, ha="center", va="center", fontsize=11)


def total_spin(fig, echo, ref, groups=STYLES):
    ax = axes(fig, (0.28, 0.19, 0.67, 0.735), "g", 0.034, spin=True)
    ax.set_ylabel(r"Normalized $\langle S^2\rangle$", fontsize=11)
    # The two homogeneous predictions coincide exactly.
    uniform = echo["x", 1]
    np.testing.assert_allclose(uniform["s2"], echo["y", 1]["s2"], atol=1e-12, rtol=0)
    if 1 in groups:
        ax.plot(uniform["time_ms"], uniform["s2"], color=plotting.GRAY, ls=STYLES[1])
    for state in "xy":
        exp = ref[state, 2]
        t = exp["time_ms"]
        for m in groups:
            if m == 1:
                continue
            ax.plot(t, echo[state, m]["s2"], style(m), color=COLORS[state])
        # No error bars for these second moments in the archive.
        ax.plot(t, exp["s2"], "o", color=COLORS[state], ms=3.5, clip_on=False)
    key(ax, groups, spin=True)


def convergence(fig, echo, ref, groups=STYLES):
    for row, state in enumerate("xy"):
        ax = axes(fig, (0.204, 0.589 - 0.49 * row, 0.734, 0.388), "ab"[row], 0.025)
        spin_components(ax, echo, ref, state, groups)
        if row:
            key(ax, groups)


@plotting.style()
def main(pdf=None):
    OUT.mkdir(parents=True, exist_ok=True)
    if pdf is not None:
        paper_panels(pdf)
    echo, ref = load("echo.csv"), load("reference.csv")
    site_traces(echo, ref)
    with plt.rc_context({"figure.constrained_layout.use": False, "savefig.bbox": None}):
        for name, width, draw in (
            ("fig1cf", 7.6, magnetization),
            ("fig1g", 4.5, total_spin),
            ("fig8", 4.65, convergence),
        ):
            _, (x0, y0, x1, y1) = CROPS[name]
            fig = plt.figure(figsize=(width, width * (y1 - y0) / (x1 - x0)))
            draw(fig, echo, ref)
            fig.savefig(
                OUT / f"repro_{name}.webp", dpi=300, pil_kwargs={"lossless": True}
            )
            plt.close(fig)
            choices = (*SITE, 1, 2) if name == "fig1cf" else (*SITE, *STYLES)
            points(name, echo, ref, choices)
            for m in choices:
                fig = plt.figure(figsize=(width, width * (y1 - y0) / (x1 - x0)))
                draw(fig, echo, ref, (m,))
                key = m if m in SITE else f"m{m}"
                fig.savefig(
                    OUT / f"{name}_{key}.webp", dpi=300, pil_kwargs={"lossless": True}
                )
                plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paper", type=Path, help="Also crop the original arXiv v3 PDF with pdftoppm"
    )
    main(parser.parse_args().paper)
