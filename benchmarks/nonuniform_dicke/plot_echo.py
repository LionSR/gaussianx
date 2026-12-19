"""Plot the 60-ion echoes of Guo et al. (arXiv:2603.27627) from the two CSVs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gaussianx import plotting

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "docs/assets/benchmarks/guo_2026_dicke"
CURVES = {
    1: (plotting.BLUE, "--"),
    2: (plotting.RUST, "-"),
    3: (plotting.TEAL, "-."),
}


def load(name):
    data = np.genfromtxt(
        HERE / name, names=True, delimiter=",", dtype=None, encoding="utf8"
    )
    return {
        (state, m): data[(data["initial"] == state) & (data["clusters"] == m)]
        for state in "xy"
        for m in CURVES
    }


def panel(ax, echo, reference, state, key):
    # Measurements repeat for each M; only the archived theory depends on M.
    ref = reference[state, 2]
    t = ref["time_ms"]
    for m, (color, style) in CURVES.items():
        data = echo[state, m]
        np.testing.assert_array_equal(data["time_ms"], t)
        ax.plot(t, data[key], style, color=color, label=f"MPS + NGS, $M={m}$")

    if key == "s2":
        # Second moments give the central value, not its uncertainty.
        ax.plot(t, ref[key], "o", color=plotting.INK, label="Reconstructed experiment")
    else:
        ax.axhline(0, color=plotting.GRAY, lw=0.5, alpha=0.45, zorder=0)
        ax.plot(
            t,
            ref["theory_" + key],
            ":s",
            color=plotting.PLUM,
            ms=3,
            mfc="none",
            label="Archived theory, $M=2$",
        )
        ax.errorbar(
            t,
            ref[key],
            yerr=ref["se_" + key],
            fmt="o",
            color=plotting.INK,
            ms=2.7,
            capsize=1.8,
            elinewidth=0.8,
            label="Experiment ± SE",
        )
    ax.set_xticks(range(5))
    ax.margins(x=0.03, y=0.07)


def save(fig, name):
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncols=len(handles),
        columnspacing=1.3,
        handletextpad=0.5,
    )
    fig.savefig(OUT / name, dpi=220, pil_kwargs={"lossless": True})
    plt.close(fig)


@plotting.style()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    echo = load("echo.csv")
    reference = load("reference.csv")
    states = {"x": r"$|-x\rangle^{\otimes 60}$", "y": r"$|-y\rangle^{\otimes 60}$"}

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.1, 2.95))
    for ax, (state, ket) in zip(axes, states.items()):
        panel(ax, echo, reference, state, "s2")
        ax.set_title(f"Initial state  {ket}")
        ax.set_xlabel("Echo time (ms)")
    axes[0].set_ylabel(r"$\langle S^2\rangle / [30(30+1)]$")
    save(fig, "total_spin.webp")

    fig, axes = plt.subplots(2, 3, sharex=True, sharey="col", figsize=(9.4, 4.65))
    for row, (state, ket) in enumerate(states.items()):
        axes[row, 0].set_ylabel(f"Initial state  {ket}")
        for col, key in enumerate("xyz"):
            ax = axes[row, col]
            panel(ax, echo, reference, state, key)
            if row == 0:
                ax.set_title(rf"$\langle \sigma_{key}\rangle$", loc="center")
            else:
                ax.set_xlabel("Echo time (ms)")
    save(fig, "magnetization.webp")


if __name__ == "__main__":
    main()
