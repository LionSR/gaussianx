"""Replot Kraus et al. (0904.4667) and Wahl et al. (1308.0316) from saved data."""

from pathlib import Path

import jax
import numpy as np
from matplotlib.figure import Figure

from gaussianx import plotting
from gaussianx.models import gfpeps


def _correlations(data):
    """Kraus Fig. 3(b). Lines are Appendix B predictions, symbols are finite-grid data."""
    fig = Figure(figsize=(4.15, 4.12))
    axes = fig.subplots(2, 1, sharex=True)
    for ax, kind, directions in [
        (axes[0], "p", [("1", ":"), ("n1+1", "-."), ("2n1", "-")]),
        (axes[1], "q", [("1", "-"), ("n1", ":"), ("2n1", "-.")]),
    ]:
        for (direction, ls), marker, color in zip(
            directions, ("o", "^", "s"), (plotting.RUST, plotting.TEAL, plotting.BLUE)
        ):
            # The allowed parities depend on both the component and the direction.
            select = (data["kind"] == kind) & (data["direction"] == "n2=" + direction)
            rows = data[select]
            label = rf"$n_2 = {direction.replace('n1', 'n_1')}$"
            ax.loglog(rows["n1"], rows["asymptotic"], ls, color=color)
            ax.loglog(
                rows["n1"],
                rows["exact"],
                marker,
                color=color,
                mfc="none",
                ms=4.2,
                mew=1,
                label=label,
            )
        ax.set(
            xlim=(0.8, 1300),
            ylim=(1e-10, 1),
            yticks=[1, 1e-3, 1e-6, 1e-9],
            ylabel=rf"$|{kind}_{{n_1,n_2}}|$",
        )
        ax.legend(loc="lower left", labelspacing=0.25, handletextpad=0.15)
    axes[1].set_xlabel(r"$n_1$")
    return fig


def _crossover(data):
    fig = Figure(figsize=(3.9, 2.78))
    ax = fig.subplots()
    for field, mass, style, color in [
        ("m0_critical", "0", "o-", plotting.INK),
        ("m0.2", "0.2", "s--", plotting.BLUE),
        ("m0.5", "0.5", "^-.", plotting.TEAL),
        ("m1.0", "1", "d:", plotting.RUST),
    ]:
        ax.semilogy(data["r"], data[field], style, color=color, label=f"$m={mass}$")
    ax.set(
        xlabel=r"Axis separation $r$",
        ylabel=r"$\|\Gamma_{\mathrm{out}}(r,0)\|_{\mathrm{tr}}$",
        xticks=[1, 10, 20, 30, 39],
        yticks=[1, 1e-4, 1e-8, 1e-12, 1e-16],
    )
    ax.legend(loc="lower left")
    return fig


def _variational(data):
    fig = Figure(figsize=(3.9, 2.78))
    ax = fig.subplots()
    chis, errors = data["chi"], data["rel_err"]
    ax.semilogy(chis, errors, "o-", color=plotting.BLUE, ms=5)
    for chi, err in zip(chis, errors):
        ax.annotate(
            f"{err:.3g}",
            (chi, err),
            xytext=(0, 10 if chi in (chis[0], chis[-1]) else -16),
            ha="center",
            textcoords="offset points",
            fontsize=8,
        )
    ax.set(
        xlabel=r"Virtual Majorana modes per bond $\chi$",
        ylabel=r"$(E_{\mathrm{GfPEPS}}-E_{\mathrm{ex}})/|E_{\mathrm{ex}}|$",
        xticks=chis,
        xlim=(min(chis) - 0.25, max(chis) + 0.25),
        ylim=(min(errors) * 0.65, max(errors) * 2.5),
    )
    return fig


def parent_gaps():
    """Compute the v1 (p. 3) and v3 (pp. 2–3) predictions on a common momentum mesh."""
    k = np.linspace(-1, 1, 51)
    x, y = np.meshgrid(k, k)
    kx, ky = np.pi * x, np.pi * y
    lam = 1 / np.sqrt(2)
    cx, cy = np.cos(kx), np.cos(ky)
    # The earlier version gives q explicitly for its complex representation.
    q_v1 = (1 + cx) * (1 + cy) * (1 - 2 * lam) + 2 * lam**2 * (
        3 + 2 * cy + cx * (2 + cy)
    )
    # In v3 q = det(D-G_in). The reduced denominator q-tilde below Eq. (5)
    # instead satisfies q = 4 q-tilde² for this state.
    with jax.enable_x64():
        state = gfpeps.wahl_analytical_chiral_gfpeps(lam)
        q_v3, _, _ = state.parent_dispersion(kx, ky)
    return x, y, 2 * q_v1, 2 * np.asarray(q_v3)


def _surface(ax, x, y, gap, *, inset=False):
    """Use one view of the Brillouin zone for the paper inset and both revisions."""
    zmax = 20 if inset else 14
    ax.plot_surface(
        x,
        y,
        gap,
        cmap="viridis",
        vmin=0,
        vmax=14,
        rstride=2,
        cstride=2,
        linewidth=0.22,
        edgecolor=(1, 1, 1, 0.45),
    )
    ax.set(
        xlim=(-1, 1),
        ylim=(-1, 1),
        zlim=(0, zmax),
        xticks=[-1, 0, 1],
        yticks=[-1, 0, 1],
        zticks=[0, zmax / 2, zmax],
    )
    ax.set_proj_type("ortho")
    ax.view_init(elev=22, azim=-128)
    ax.set_box_aspect((1, 1, 0.82), zoom=1.1)
    ax.grid(False)
    ax.tick_params(pad=-5 if inset else -2, labelsize=6 if inset else 8)
    size = 7 if inset else 9
    ax.set_xlabel(r"$k_x/\pi$", labelpad=-8 if inset else -5, fontsize=size)
    ax.set_ylabel(r"$k_y/\pi$", labelpad=-8 if inset else -5, fontsize=size)
    ax.xaxis.get_major_ticks()[0].label1.set_ha("left")
    ax.yaxis.get_major_ticks()[0].label1.set_ha("right")
    if inset:
        ax.patch.set_visible(False)
        ax.tick_params(axis="z", pad=-3)
        ax.tick_params(axis="y", pad=-3)
        ax.text2D(
            -0.13,
            0.59,
            r"$\delta E$",
            transform=ax.transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=size,
        )
    else:
        ax.set_zlabel(r"$\delta E$", labelpad=-3, fontsize=size)


def _analytical(data, x, y, gap):
    """Wahl Fig. 2. Keep the normalized trace norm, including the first site."""
    fig = Figure(figsize=(4.6, 3.92))
    ax = fig.subplots()
    shown = data[data["d"] <= 200]
    # The x and y trace norms coincide by fourfold symmetry.
    for direction in ("x", "y"):
        ax.loglog(
            shown["r_axis"],
            shown[f"corr_{direction}"],
            "+",
            color=plotting.BLUE,
            ms=5.5,
            label="Axes" if direction == "x" else None,
        )
    ax.loglog(
        shown["r_diag"],
        shown["corr_diag"],
        "*",
        color=plotting.TEAL,
        ms=4.4,
        label="Diagonal",
    )
    ax.set(
        xlabel=r"$|\mathbf{r}-\mathbf{r}'|$",
        ylabel=r"$\|\Gamma_{\mathrm{out}}(\mathbf{r}-\mathbf{r}')\|_{\mathrm{tr}}$",
        xlim=(0.9, 320),
        ylim=(2e-8, 2),
    )
    ax.legend(loc="upper right")
    inset = ax.inset_axes([0.10, 0.055, 0.38, 0.45], projection="3d")
    _surface(inset, x, y, gap, inset=True)
    return fig


def _revision_check(x, y, gap_v1, gap_v3):
    fig = Figure(figsize=(6.1, 3.05), layout="none")
    fig.subplots_adjust(wspace=0.36)
    center = len(x) // 2
    for pos, version, gap in [(1, "v1", gap_v1), (2, "v3", gap_v3)]:
        ax = fig.add_subplot(1, 2, pos, projection="3d")
        _surface(ax, x, y, gap)
        ax.set_title(
            rf"{version}   $\delta E(0,0)={gap[center, center]:.2f}$",
            loc="center",
        )
    return fig


def _numerics(fits, thermal, scan):
    """Wahl Fig. 3 in the published clockwise order, with no interpolation across Chern sectors."""
    fig = Figure(figsize=(6.65, 5.08))
    (fit, hall), (transition, free) = fig.subplots(2, 2)
    for panel, ax in zip("abcd", (fit, hall, free, transition)):
        ax.text(0.94, 0.96, f"({panel})", transform=ax.transAxes, ha="right", va="top")

    for field, style, color, label in [
        ("delta_complex_tr", "o-", plotting.BLUE, r"$\delta_{\mathbb{C}}$"),
        ("S_gfpeps", "x-", plotting.RUST, r"$S_{\mathrm{GfPEPS}}/N^2$"),
        ("hall_err", "*-", plotting.TEAL, "Hall error"),
    ]:
        fit.semilogy(
            fits["chi"],
            fits[field],
            style,
            color=color,
            mfc="none" if field == "delta_complex_tr" else color,
            ms=5,
            label=label,
        )
    fit.set(
        xlabel=r"$\chi$",
        ylabel="Error or entropy per site",
        xlim=(0, 10),
        ylim=(1e-5, 2),
        xticks=fits["chi"],
    )
    fit.legend(loc="lower left", labelspacing=0.2)

    # The saved Hall values use the Chern-number sign convention (-1 in the ground state).
    entropy = thermal["S_ex"]
    hall.plot(entropy, -thermal["hall_gfpeps"], color=plotting.TEAL, label="GfPEPS")
    hall.plot(entropy, -thermal["hall_ex"], "--", color=plotting.BLUE, label="Exact")
    hall.set(ylabel=r"$\sigma_{xy}/(2\pi)$", ylim=(0, 1.02))
    hall.legend(loc="lower left")
    free.plot(entropy, thermal["rel_F_err"], color=plotting.BLUE)
    free.set(ylim=(0, 0.05))
    for ax in (hall, free):
        ax.set(xlabel=r"$S_{\mathrm{ex}}/N^2$", xlim=(0, 1.4), xticks=[0, 0.5, 1])
    for c, style, color in [(0, "+-", plotting.TEAL), (-1, "o-", plotting.BLUE)]:
        branch = scan[scan["chern"] == c]
        transition.plot(
            branch["e_S"],
            branch["rel_E_err"],
            style,
            ms=5,
            color=color,
            mfc="none",
            label=rf"$C={c}$",
        )
    transition.set(xlabel=r"$e_S$", xlim=(-1.1, 1.1), ylim=(0.01, 0.06))
    transition.legend(loc="lower center", ncols=2, columnspacing=0.8)
    for ax in (free, transition):
        ax.set_ylabel(r"$\Delta F / |F_{\mathrm{ex}}|$")
    return fig


def plot_kraus_wahl(bench_dir: Path, assets_dir: Path) -> None:
    """Save three paper comparisons and their separate numerical diagnostics."""

    def read(name):
        return np.genfromtxt(
            bench_dir / f"{name}.csv",
            delimiter=",",
            names=True,
            dtype=None,
            encoding="utf-8",
            deletechars="",
        )

    def save(name, fig):
        fig.savefig(
            assets_dir / f"repro_{name}.webp",
            pil_kwargs={"lossless": True, "method": 5},
        )

    assets_dir.mkdir(parents=True, exist_ok=True)
    with plotting.style():
        save("0904_fig3b", _correlations(read("kraus_0904_correlations")))
        save("0904_crossover", _crossover(read("kraus_0904_gapped_decay")))
        save("0904_variational", _variational(read("kraus_0904_var_chi")))
        x, y, v1, v3 = parent_gaps()
        save("1308_fig2", _analytical(read("wahl_1308_analytical_decay"), x, y, v3))
        save("1308_inset", _revision_check(x, y, v1, v3))
        save(
            "1308_fig3",
            _numerics(
                read("wahl_1308_chi_convergence"),
                read("wahl_1308_thermal"),
                read("wahl_1308_es_scan"),
            ),
        )


if __name__ == "__main__":
    bench = Path(__file__).resolve().parent
    plot_kraus_wahl(
        bench, bench.parents[1] / "docs" / "assets" / "benchmarks" / "kraus_wahl_gfpeps"
    )
