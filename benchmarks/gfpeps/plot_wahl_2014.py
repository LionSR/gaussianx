"""Render the individual numerical comparisons for Wahl et al., arXiv:1405.0447."""

from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from matplotlib.figure import Figure

from gaussianx import plotting


def fit_disorder_gap(nv: np.ndarray, means: np.ndarray) -> tuple[float, float, float]:
    """Fit a exp(-b N_v) + c to the mean gap at each torus size."""

    def fit_at(b):
        basis = np.column_stack([np.exp(-b * nv), np.ones_like(nv)])
        ac, *_ = np.linalg.lstsq(basis, means, rcond=None)
        error = np.sum((basis @ ac - means) ** 2)
        return error, (float(ac[0]), float(b), float(ac[1]))

    _, coefficients = min(fit_at(b) for b in np.linspace(0.005, 0.15, 300))
    return coefficients


def _panel(xlabel, ylabel, *, height=2.78):
    fig = Figure(figsize=(3.9, height))
    ax = fig.subplots()
    ax.set(xlabel=xlabel, ylabel=ylabel)
    return fig, ax


def _bulk(data):
    fig, ax = _panel(
        r"$|\mathbf{r}-\mathbf{r}'|$",
        r"$\|\gamma(\mathbf{r}-\mathbf{r}')\|_{\mathrm{tr}}$",
        height=3.18,
    )
    # The CSV stores the step along one lattice direction, also for (y, y).
    y = data["y"]
    ax.loglog(y, data["bulk_axis"], "+", color=plotting.BLUE, label="Axis", ms=5)
    ax.loglog(
        np.sqrt(2) * y,
        data["bulk_diag"],
        "*",
        color=plotting.TEAL,
        label="Diagonal",
        ms=4,
    )
    ax.legend(loc="upper right")
    return fig


def _dispersion():
    """Both bands of the parent at lambda=1/2, in the energy units of Fig. 3."""
    k = np.linspace(-np.pi, np.pi, 49)
    kx, ky = np.meshgrid(k, k)
    cx, cy = np.cos(kx), np.cos(ky)
    q = (3 - 2 * cx - 2 * cy + cx * cy) / 2
    fig = Figure(figsize=(3.9, 3.1), layout="none")
    ax = fig.add_subplot(projection="3d")
    colors = plotting.signed_colors()
    colors["norm"].autoscale(q)
    for band in (-q, q):
        ax.plot_surface(
            kx, ky, band, **colors, linewidth=0.18, edgecolor=to_rgba(plotting.INK, 0.5)
        )
    ticks = [-np.pi, 0, np.pi]
    labels = [r"$-\pi$", r"$0$", r"$\pi$"]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.set_zticks([-4, -2, 0, 2, 4])
    ax.set(xlim=(np.pi, -np.pi), ylim=(-np.pi, np.pi), zlim=(-4, 4))
    ax.set_xlabel(r"$k_x$", labelpad=-6)
    ax.set_ylabel(r"$k_y$", labelpad=-6)
    ax.set_zlabel(r"$E$", labelpad=-2)
    ax.tick_params(pad=0)
    ax.view_init(elev=8, azim=-45)
    ax.set_box_aspect((1, 1, 1), zoom=1.18)
    return fig


def _phases(data):
    fig, ax = _panel(r"$\mu_0$", r"$\nu_0$", height=2.55)
    mu, nu = data["mu0"], data["nu0"]
    # The shifted finite grid can return a spurious C on the gapless lines.
    # Place the cell boundaries at zero and show the analytic transitions.
    interior = (mu != 0) & (nu != 0)
    x, ix = np.unique(mu[interior], return_inverse=True)
    y, iy = np.unique(nu[interior], return_inverse=True)
    chern = np.full((len(y), len(x)), np.nan)
    chern[iy, ix] = data["chern"][interior]
    cmap = ListedColormap([plotting.RUST, plotting.TEAL, plotting.BLUE])
    ax.pcolormesh(
        x,
        y,
        chern,
        cmap=cmap,
        norm=BoundaryNorm([-2.5, -1.5, -0.5, 0.5], 3),
        shading="nearest",
        alpha=0.35,
    )
    ax.axvline(0, color=plotting.INK)
    ax.plot([0, x.max()], [0, 0], color=plotting.INK)
    ax.plot([x.min(), 0], [0, 0], "--", color=plotting.GRAY, lw=0.6)
    ax.annotate(
        "gapless",
        (0, 0.1),
        (-3, 0),
        textcoords="offset points",
        fontsize=8,
        ha="right",
        va="center",
        rotation=90,
    )
    ax.annotate(
        "gapless",
        (0.1, 0),
        (0, 3),
        textcoords="offset points",
        fontsize=8,
        ha="center",
        va="bottom",
    )
    for c in np.unique(chern[np.isfinite(chern)]):
        row, col = np.where(chern == c)
        ax.text(
            x[col].mean(),
            0.05 if c == -1 else y[row].mean(),
            rf"$C = {c:g}$",
            ha="center",
            va="center",
            fontsize=11,
        )
    ax.set(
        xlim=(x.min(), x.max()),
        ylim=(y.min(), y.max()),
        xticks=np.linspace(x.min(), x.max(), 5),
        yticks=np.linspace(y.min(), y.max(), 5),
    )
    return fig


def _gap(data):
    fig, ax = _panel(r"$N_v$", r"$\Delta$")
    nv = np.unique(data["Nv"])
    means = np.array([data["gap"][data["Nv"] == n].mean() for n in nv])
    a, b, c = fit_disorder_gap(nv, means)
    x = np.linspace(nv.min(), nv.max(), 160)
    ax.plot(
        data["Nv"],
        data["gap"],
        "o",
        ms=3,
        color=plotting.BLUE,
        alpha=0.5,
        markeredgewidth=0,
        label="Samples",
    )
    ax.plot(nv, means, "D", color=plotting.RUST, label="Mean", zorder=3)
    ax.plot(
        x, a * np.exp(-b * x) + c, "--", color=plotting.INK, label=rf"Fit ($c={c:.3f}$)"
    )
    ax.set(xticks=nv, ylim=(1.14, 1.36), yticks=np.linspace(1.15, 1.35, 5))
    ax.legend(loc="upper right")
    return fig


def _momentum_panel(ylabel, *, positive=False):
    fig, ax = _panel(r"$k_y$", ylabel)
    if positive:
        ax.set_xticks(
            np.arange(5) * np.pi / 2,
            [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"],
        )
        ax.set_xlim(0, 2 * np.pi)
    else:
        ax.set_xticks(
            np.arange(-2, 3) * np.pi / 2,
            [r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"],
        )
        ax.set_xlim(-np.pi, np.pi)
    ax.axhline(0, color=plotting.GRAY, lw=0.5, alpha=0.65)
    return fig, ax


def _boundary(data, ky, prefix, symbol, *, positive=False, limit=10):
    fig, ax = _momentum_panel(r"$-i\,\hat{H}^{R}_{\infty}(k_y)$", positive=positive)
    for suffix, fraction, color, ls in [
        ("0.25", "1/4", plotting.BLUE, "-"),
        ("0.50", "1/2", plotting.TEAL, "--"),
        ("0.75", "3/4", plotting.RUST, "-."),
    ]:
        ax.plot(
            data[ky],
            data[prefix + suffix],
            ls,
            color=color,
            label=rf"$\{symbol}={fraction}$",
        )
    ax.set_ylim(-limit, limit)
    if limit == 10:
        ax.set_yticks([-10, -5, 0, 5, 10])
    ax.legend(loc="upper left" if symbol == "mu" else "upper right")
    return fig


def _entropy(data):
    fig, ax = _panel(r"$N_v$", "Entropy (nats)")
    shown = data[data["Nv"] <= 12]
    # S_vN uses the entropy density at the largest computed circumference.
    slope = data["S_vN_per_Nv"][np.argmax(data["Nv"])]
    nv = np.array([0, 12])
    ax.plot(nv, slope * nv, color=plotting.BLUE)
    ax.plot(nv, np.log(2) * (nv - 1), "--", color=plotting.RUST)
    ax.plot(
        shown["Nv"],
        shown["S_vN"],
        "o",
        color=plotting.BLUE,
        label=r"$S_{\mathrm{vN}}$",
        zorder=3,
    )
    ax.plot(
        shown["Nv"],
        shown["S_0"],
        "s",
        mfc="white",
        ms=5,
        color=plotting.RUST,
        label=r"$S_0$",
    )
    ax.set(xlim=(0, 12.25), ylim=(-1, 8.1), xticks=np.arange(0, 13, 2))
    ax.legend(loc="upper left")
    return fig


def _hopping(data):
    fig, ax = _panel(r"$y$", r"$|[H_\infty^R]_{1,1+y}|$")
    ax.loglog(
        data["y"], data["hop_amp"], "o", color=plotting.BLUE, ms=2.6, markeredgewidth=0
    )
    ax.set_ylim(top=1.1)
    return fig


def _convergence(data, *, coupling=False):
    if coupling:
        fig, ax = _momentum_panel(r"$|\hat D_N^{RL}(k_y)|$")
        prefix = "DRL_N"
        ax.set_ylim(-0.035, 1.06)
    else:
        fig, ax = _momentum_panel(r"$-i\,\hat\Sigma_N^R(k_y)$")
        prefix = "sigmaR_N"
        ax.set_ylim(-1.17, 1.17)
    for n, color, ls in [
        (1, plotting.INK, "-"),
        (3, plotting.TEAL, "--"),
        (8, plotting.RUST, "-."),
        (100, plotting.BLUE, "-"),
    ]:
        ax.plot(data["ky"], data[f"{prefix}{n}"], ls, color=color, label=rf"$N={n}$")
    ax.legend(loc="upper center" if coupling else "upper right", ncols=2)
    return fig


def _chern_two(data):
    fig, ax = _momentum_panel(r"$\mathrm{spec}(-i\,\hat H_\infty^R(k_y))$")
    ky = data["ky"]
    # The eigenvalues are sorted pointwise. Follow each branch across the
    # other branch's pole, leaving its own discontinuity at ±1 unconnected.
    inner = np.abs(ky) < 1
    for pole, color, curve in [
        (-1, plotting.BLUE, np.where(inner, data["band0"], data["band1"])),
        (1, plotting.RUST, np.where(inner, data["band1"], data["band0"])),
    ]:
        for keep in (ky < pole, ky > pole):
            ax.plot(ky[keep], curve[keep], color=color)
        ax.axvline(pole, color=color, ls=":", lw=0.85)
    ax.set_xticks(
        [-np.pi, -1, 0, 1, np.pi], [r"$-\pi$", r"$-1$", r"$0$", r"$1$", r"$\pi$"]
    )
    ax.set(ylim=(-10, 10), yticks=[-10, -5, 0, 5, 10])
    return fig


def plot_wahl_2014(bench_dir: Path, assets_dir: Path) -> None:
    """Save a standalone WebP per quantitative figure or panel."""

    def read(name):
        return np.genfromtxt(
            bench_dir / f"wahl_1405_{name}.csv",
            delimiter=",",
            names=True,
            deletechars="",
        )

    def save(name, fig):
        fig.savefig(
            assets_dir / f"repro_1405_fig{name}.webp",
            pil_kwargs={"lossless": True, "method": 5},
        )

    assets_dir.mkdir(parents=True, exist_ok=True)
    with plotting.style():
        distances = read("boundary_hopping")
        spectra = read("boundary_spectra")
        cylinder = read("cylinder_convergence")
        save("2", _bulk(distances))
        save("3", _dispersion())
        save("4", _phases(read("phases")))
        save("5", _gap(read("disorder_gap")))
        save("7", _boundary(spectra, "ky_0_2pi", "sc_lam", "lambda", positive=True))
        save("8", _boundary(spectra, "ky_sym", "triv_mu", "mu", limit=5))
        save("9", _entropy(read("entropy")))
        save("10", _hopping(distances))
        save("12_top", _boundary(read("chern1_boundary"), "ky", "eta", "eta"))
        save("12_middle", _convergence(cylinder))
        save("12_bottom", _convergence(cylinder, coupling=True))
        save("13", _chern_two(read("chern2_spectrum")))


if __name__ == "__main__":
    bench = Path(__file__).resolve().parent
    plot_wahl_2014(
        bench, bench.parents[1] / "docs" / "assets" / "benchmarks" / "kraus_wahl_gfpeps"
    )
