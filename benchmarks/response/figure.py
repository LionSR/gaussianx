"""Local response versus an equal-grand-potential construction."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from vargaussx import plotting

HERE = Path(__file__).parent


def data(file):
    return np.genfromtxt(HERE / file, delimiter=",", names=True)


@plotting.style()
def plot():
    curve = data("softening.csv")
    cuts = data("../coexistence/cuts.csv")
    local = data("../temperature/cuts.csv")
    local = local[(local["g"] == 4.3) & (local["T"] >= 0.2) & (local["T"] <= 0.63)]
    np.testing.assert_allclose(
        curve["dmu_dnu"][np.isin(curve["T"], local["T"])],
        local["kappa"],
        atol=2.0e-6,
        rtol=0,
    )

    fig = Figure(figsize=(9.4, 2.95))
    a, b, c = fig.subplots(1, 3)
    a.set_title("Checkerboard stiffness")
    a.plot(curve["T"], 1000 * curve["db_dr"])
    i = np.argmin(curve["db_dr"])
    p = curve["T"][i], curve["db_dr"][i] * 1000
    a.plot(*p, "o", color=plotting.RUST)
    a.annotate(
        f"{p[1]:.3f} at T = {p[0]:.3f}",
        p,
        xytext=(-24, 2),
        textcoords="offset points",
        ha="right",
        color=plotting.RUST,
        fontsize=8,
    )
    a.set(ylabel=r"$10^3\,(\partial b/\partial r)_\nu$", ylim=(0, 22))
    b.set_title("Filling response")
    b.axhline(0, color=plotting.GRAY, lw=0.5)
    b.plot(curve["T"], curve["dmu_dnu"], color=plotting.BLUE)
    b.plot(local["T"], local["dmu_01"] / 0.01, color=plotting.RUST)
    b.text(0.31, 2.26, "local slope", color=plotting.BLUE)
    b.text(0.31, -1.62, "secant from 0.59", color=plotting.RUST)
    b.set(ylabel=r"$\Delta\mu/\Delta\nu$", ylim=(-1.95, 2.8))
    for ax in (a, b):
        ax.set(
            xlabel=r"$T/t$  at $g/t=4.3$",
            xlim=(0.19, 0.645),
            xticks=[0.2, 0.3, 0.4, 0.5, 0.6],
        )
    c.set_title("Coexistence intervals")
    c.axvline(0.6, color=plotting.GRAY, lw=0.6, ls="--")
    for i, row in enumerate(cuts):
        pos = -(i + i // 2 * 0.55)
        c.plot([row["nu_CDW"], row["nu_SC"]], [pos] * 2, color=plotting.INK, lw=0.85)
        c.plot(row["nu_CDW"], pos, "s", color=plotting.RUST)
        c.plot(row["nu_SC"], pos, "o", color=plotting.BLUE)
    c.text(0.508, 0.72, "CDW", color=plotting.RUST, ha="center", fontsize=8)
    c.text(0.651, 0.72, "SC", color=plotting.BLUE, ha="center", fontsize=8)
    c.set(
        yticks=[-(i + i // 2 * 0.55) for i in range(len(cuts))],
        yticklabels=[f"{d['g']:.1f}, {d['T']:.1f}" for d in cuts],
        ylabel=r"$g/t,\ T/t$",
        xlabel=r"Filling per spin $\nu$",
        xlim=(0.49, 0.7),
        xticks=[0.50, 0.55, 0.60, 0.65, 0.70],
        ylim=(-6.7, 1.35),
    )
    plotting.savepdf(fig, HERE / "charge.pdf")


if __name__ == "__main__":
    plot()
