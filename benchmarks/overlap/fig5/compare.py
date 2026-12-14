"""Compare N=50 vacuum injection with Shi, Demler & Cirac, arXiv:1707.05902v1 Fig. 5."""

import argparse
import csv
from itertools import pairwise
from pathlib import Path

import jax
import numpy as np
from numpy.testing import assert_allclose

from benchmarks.overlap import spectrum
from flowngs import operator, plotting

HERE = Path(__file__).parent
CASES = {
    "HB": ("hol05", operator.Polaron(0.0, 0.5)),
    "HR": ("hol10", operator.Polaron(0.0, 1.0)),
    "SB": ("ssh05", operator.Polaron(0.0, 0.5, ssh=True)),
    "SR": ("ssh10", operator.Polaron(0.88, 1.0, ssh=True)),
}


def read(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def fwhm(w, A):
    """Nearest crossings of half the tallest bin, measured from zero."""
    i = A.argmax()
    half = A[i] / 2

    def crossing(step):
        for j in range(i + step, len(A) if step > 0 else -1, step):
            if A[j] <= half:
                k = j - step
                return np.interp(half, [A[j], A[k]], [w[j], w[k]])
        raise ValueError("Unbracketed half height")

    return crossing(1) - crossing(-1)


def compare(peak, w, A):
    # The full signed grid contains both time directions without overlap.
    # Recover only the measured samples for the same window checks as injection.
    t = spectrum.TIMES
    dw = 2 * np.pi / (spectrum.N_FFT * spectrum.DT)
    assert len(A) == spectrum.N_FFT > 2 * (len(t) - 1)
    C = dw * np.fft.fft(np.fft.ifftshift(A))[: len(t)] * np.exp(spectrum.ETA * t)
    C[-1] *= 2  # undo the final trapezoid half-weight; zero already has both sides
    grid, _, replay = spectrum.transform(C)
    assert_allclose(grid, w, rtol=0, atol=1e-12)
    assert_allclose(replay, A, rtol=0, atol=1e-12)
    _, _, lower = spectrum.transform(C, eta=0.10)
    _, _, shorter = spectrum.transform(C[: 3 * (len(t) - 1) // 4 + 1])
    _, _, triangle = spectrum.transform(C * (1 - t / spectrum.T), eta=0)

    i = A.argmax()
    band = abs(w) <= 8
    printed = (w >= -4) & (w <= 0)
    return {
        "series": peak["series"],
        "model": peak["model"],
        "g_t0": peak["g_t0"],
        "k": peak["k"],
        "paper_omega": peak["omega_t0"],
        "dw_read": peak["dw"],
        "max_bin": w[i],
        "delta_omega": w[i] - float(peak["omega_t0"]),
        "paper_A": peak["A_plot"],
        "dA_read": peak["dA"],
        "max_A": A[i],
        "paper_FWHM": peak["FWHM_t0"],
        "dFWHM_read": peak["dFWHM"],
        "FWHM": fwhm(w, A),
        "min_A_m4_to_0": A[printed].min(),
        "min_A": A.min(),
        "omega_at_min": w[A.argmin()],
        "area": A.sum() * dw,
        "negative_area": np.maximum(-A, 0).sum() * dw,
        "min_triangular_A": triangle.min(),
        "shorter_A": abs(shorter[band] - A[band]).max(),
        "lower_eta_A": abs(lower[band] - A[band]).max(),
        "max_bin_eta010": w[lower.argmax()],
        "FWHM_eta010": fwhm(w, lower),
    }


@plotting.style()
def write(runs):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    with (HERE / "comparison.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=runs[0][0], lineterminator="\n")
        table.writeheader()
        table.writerows(row for row, _, _ in runs)

    strokes = read("digitized.csv")
    fig, axes = plt.subplots(2, 4, sharex=True, figsize=(7.4, 3.5))
    for (paper, calc), (row, w, A) in zip(axes.T, runs, strict=True):
        points = [p for p in strokes if p["series"] == row["series"]]
        edges = [
            [(float(p["omega_t0"]), float(p["A_plot"])) for p in (a, b)]
            for a, b in pairwise(points)
            if a["segment"] == b["segment"]
            and b["link"] in ("C", "D")
            and a["frame"] == b["frame"] == "0"
        ]
        paper.add_collection(LineCollection(edges, colors=plotting.RUST, linewidths=1))
        paper.errorbar(
            float(row["paper_omega"]),
            float(row["paper_A"]),
            xerr=float(row["dw_read"]),
            yerr=float(row["dA_read"]),
            fmt="none",
            capsize=1.5,
            color=plotting.INK,
        )
        paper.set_ylim(bottom=0)
        paper.set_title(
            f"{row['model']}   $g={row['g_t0']}$\n$k={row['k']}$", fontsize=9
        )
        visible = (w >= -4.5) & (w <= 0)
        calc.axhline(0, color=plotting.GRAY, lw=0.55)
        calc.plot(w[visible], A[visible], color=plotting.BLUE)
        calc.set(xlim=(-4.5, 0), xticks=[-4, -3, -2, -1, 0], xlabel=r"$\omega/t_0$")
    axes[0, 0].set_ylabel(r"Fig. 5    $t_0 A$")
    axes[1, 0].set_ylabel(r"FlowNGS    $t_0 A$")
    fig.suptitle(
        r"Shi, Demler & Cirac (2017)     $N=50$     $t_0=1$     $\omega_0=0.5$"
        rf"     FlowNGS: $T={spectrum.T}$, $\eta={spectrum.ETA}$",
        fontsize=9,
    )
    plotting.savepdf(fig, HERE / "comparison.pdf")
    plt.close(fig)


def main(from_npz):
    peaks = read("peaks.csv")
    runs = []
    for series, (name, H) in CASES.items():
        peak = max(
            (p for p in peaks if p["series"] == series),
            key=lambda p: float(p["A_plot"]),
        )
        assert (float(peak["k"]), float(peak["g_t0"]), peak["model"] == "SSH") == (
            H.k,
            H.g,
            H.ssh,
        )
        if from_npz is None:
            _, w, A = spectrum.injection(H, False, n=50)
        else:
            with np.load(from_npz / f"{name}.npz") as data:
                w, A = data["omega"], data["A"]
        runs.append((compare(peak, w, A), w, A))
    write(runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-npz",
        type=Path,
        help="test only: replay prior N=50 arrays from DIR",
        metavar="DIR",
    )
    with jax.enable_x64():
        main(parser.parse_args().from_npz)
