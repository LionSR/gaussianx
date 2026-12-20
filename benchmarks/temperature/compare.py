"""Compare stationary roots and independently calibrated Fig. 3(a,b) samples."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gaussianx import plotting

HERE = Path(__file__).parent


def matched(curve, points, series):
    """Use sampled vertices only; no interpolation across a phase change."""
    selected = points[points["series"] == series]
    i = np.searchsorted(curve["T"], selected["T"])
    np.testing.assert_array_equal(curve["T"][i], selected["T"])
    return i, selected["value"]


def check_identities(cuts, merger):
    """Check spin normalization, inverse response and sublattice exchange."""
    sampled = np.rint(100 * cuts["T"]).astype(int) % 10 == 0
    for suffix in ("", "_uniform"):
        mu = cuts["mu" + suffix]
        mu_fd = cuts["mu_fd" + suffix]
        np.testing.assert_allclose(mu_fd, mu, rtol=0, atol=1e-6, equal_nan=False)
        chi = cuts["chi" + suffix]
        kappa = cuts["kappa" + suffix]
        np.testing.assert_array_equal(np.isfinite(chi), sampled)
        np.testing.assert_allclose(chi[sampled] * kappa[sampled], 1, rtol=0, atol=1e-4)

    a, b = (merger[merger["branch"] == name] for name in ("A", "B"))
    for name in ("filling", "mu", "Delta_0", "free_energy", "gap", "rho_s", "Delta_pi"):
        sign = -1 if name in ("rho_s", "Delta_pi") else 1
        np.testing.assert_allclose(
            a[name], sign * b[name], rtol=0, atol=2e-9, equal_nan=False
        )

    # A missing spin factor, a response on the other branch and an unchanged
    # staggered gap must each fail away from the merger of the two branches.
    (point,) = cuts[(cuts["g"] == 5) & (cuts["T"] == 0.2)]
    assert abs(2 * point["mu_fd"] - point["mu"]) > 4
    assert point["chi_uniform"] * point["kappa"] < -4
    assert np.max(np.abs(a["Delta_pi"] - b["Delta_pi"])) > 0.23


@plotting.style()
def compare():
    """Separate the finite change of μ from its strictly local response."""
    readings = np.genfromtxt(HERE / "cuts.csv", names=True, delimiter=",")
    merger = np.genfromtxt(
        HERE / "merger.csv", names=True, delimiter=",", dtype=None, encoding="utf8"
    )
    check_identities(readings, merger)
    samples = np.genfromtxt(
        HERE / "fig3_samples.csv",
        names=True,
        delimiter=",",
        dtype=None,
        encoding="utf8",
    )
    fig, axes = plt.subplots(
        3, 3, figsize=(8.6, 6.1), sharex=True, sharey="row", layout="constrained"
    )
    for g, col in zip((4.3, 4.7, 5.0), axes.T, strict=True):
        data = readings[readings["g"] == g]
        points = samples[samples["g"] == g]
        t = data["T"]
        col[0].set_title(f"$g/t={g:g}$")
        for ax, series, y in zip(
            col,
            ("D0", "Dpi", "kappa"),
            (abs(data["Delta_0"]), abs(data["Delta_pi"]), data["dmu_01"]),
            strict=True,
        ):
            i, z = matched(data, points, series)
            (line,) = ax.plot(
                t, y, lw=1.35, color=plotting.BLUE, label="Stationary calculation"
            )
            (mark,) = ax.plot(
                t[i],
                z,
                "o",
                color=plotting.INK,
                ms=2.8,
                mfc="none",
                mew=0.55,
                label="Published vertices",
            )
            diff = abs(y[i] - z)
            print(
                f"g={g:g} {series}: n={len(i)}, median |δ|={np.median(diff):.3g}, max={max(diff):.3g} at T={t[i[diff.argmax()]]:.2f}"
            )
        ax = col[-1]
        ax.axhline(0, color=plotting.GRAY, zorder=0, lw=0.6, ls=":")
        local = 0.01 * data["kappa"]
        (slope,) = ax.plot(
            t,
            local,
            ls="--",
            color=plotting.RUST,
            lw=1.25,
            label=r"$0.01\,\partial_\nu\mu/t$",
        )
        print(
            f"  κ signs disagree: raw increment {np.count_nonzero(z * y[i] < 0)}, local derivative {np.count_nonzero(z * local[i] < 0)}"
        )
        ax.set(xlabel="$T/t$", xlim=(0.0, 1.2), xticks=[0, 0.3, 0.6, 0.9, 1.2])
    axes[0, 0].set_ylabel(r"$|\Delta_0|/t$")
    axes[1, 0].set_ylabel(r"$|\Delta_\pi|/t$")
    axes[2, 0].set_ylabel(r"$[\mu(.60)-\mu(.59)]/t$")
    fig.legend(
        handles=[mark, line, slope], loc="outside lower center", ncols=3, frameon=False
    )
    plotting.savefig(fig, HERE / "comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    compare()
