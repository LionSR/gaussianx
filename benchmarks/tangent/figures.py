"""Excitation energies and captured weights of the dressed bond."""

import sys

import pandas as pd
from matplotlib.figure import Figure

from gaussianx import plotting


@plotting.style()
def plot(frame, path):
    levels = len(frame.filter(regex=r"^exact_\d").columns)
    fig = Figure(figsize=(7.1, 3.0))
    left, right = fig.subplots(1, 2)
    g = frame["g"]
    for k in range(1, levels + 1):
        left.plot(
            g,
            frame[f"exact_{k}"],
            color=plotting.GRAY,
            lw=0.8,
            label="exact levels" if k == 1 else None,
        )
    for name, label, color, marker in (
        ("tdvp", "linearized flow", plotting.BLUE, "o"),
        ("quasiparticle", "quasiparticle sums", plotting.RUST, "x"),
    ):
        columns = frame.filter(regex=rf"^{name}_\d")
        for k, key in enumerate(columns):
            left.plot(
                g,
                frame[key],
                marker,
                color=color,
                mfc="none",
                label=label if k == 0 else None,
            )
    left.set(xlabel="$g$", ylabel=r"excitation energy $/\,\omega_b$")
    left.legend(loc="upper left")
    for group, label, color, ls in (
        ((1, 2), "exact levels 1, 2", plotting.BLUE, "-"),
        ((3, 4), "levels 3, 4", plotting.RUST, "-"),
        (range(5, levels + 1), f"levels 5, {levels}", plotting.GRAY, "--"),
    ):
        for k in group:
            right.plot(
                g,
                frame[f"captured_{k}"],
                color=color,
                ls=ls,
                label=label if k == group[0] else None,
            )
    right.legend(loc="lower left")
    right.set(
        xlabel="$g$",
        ylabel=r"weight in span$\{\Psi,\,$tangent$\}$",
        ylim=(0, 1.02),
    )
    plotting.savepdf(fig, path)


if __name__ == "__main__":
    data, path = sys.argv[1:]
    plot(pd.read_csv(data), path)
