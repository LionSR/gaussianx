r"""Ground states in Figs. 1–6 of Shi et al., arXiv:2308.06700v1.

The uniform gap and number equations and imaginary-time evolution are
computed independently in balanced.py. The imbalanced calculation uses the
particle–hole dual and compares random real and complex orbital evolution
with variational minimization. Energies exclude the chemical potential.
For the comparison with published values the drawing uncertainty, sampling
error and discretization error are kept separate.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

from gaussianx import plotting
from gaussianx.models import hubbard_fgs as hf
from gaussianx.experiment import Config, run_cli, write_rows

if __package__:
    from . import balanced, spin_scan, spin_waves, compare_branches
    from .compare_2308_06700 import compare, published
else:
    import balanced, spin_scan, spin_waves, compare_branches
    from compare_2308_06700 import compare, published

OUT_DIR = Path(__file__).resolve().parent
PDF_DIR = OUT_DIR / "figs_2308"
WEB_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "shi_2023_hubbard_fgs"

U_INT_GRID = np.arange(-12, 1, dtype=np.float64)


class Options(Config):
    root: Path = Path("runs")
    plot_only: bool = False
    summarize: bool = False
    compute: bool = False


def inputs():
    """Index the independent states by dimension, length, filling and coupling."""
    import pandas as pd

    data = pd.read_csv(OUT_DIR / "2308_06700_balanced.csv")
    index = ["dim", "L", "rho", "U"]
    if data.duplicated(index).any() or not data.converged.all():
        raise ValueError("Check for duplicates or unconverged states.")
    np.testing.assert_allclose(data.flow_density, data.rho, atol=1e-9, rtol=0)
    np.testing.assert_allclose(data.flow_energy, data.energy, atol=1e-7, rtol=0)

    def series(dim, L, rho, us):
        mask = (data.dim == dim) & (data.L == L) & np.isclose(data.rho, rho)
        selected = data[mask].set_index("U").loc[us]
        if len(selected) != len(us):
            raise ValueError(f"Incomplete coupling grid at L={L}, rho={rho}")
        return selected

    return series


def save(name, table):
    import pandas as pd

    frame = pd.DataFrame(table)
    write_rows(
        OUT_DIR / f"2308_06700_{name}.csv",
        frame.itertuples(index=False, name=None),
        frame.columns,
        lineterminator="\n",
    )


def two_body(series, write):
    """Shift the bottom of the two-particle band by 4dt in dimension d."""
    grid = balanced.TWO
    a = dict(u_dense=grid, u_exact_pts=grid[::2])
    table = dict(U=grid)
    for dim, lengths, formula in (
        (1, balanced.CHAINS, hf.exact_two_body_binding_energy_1d),
        (2, balanced.SQUARES, hf.exact_two_body_binding_energy_2d),
    ):
        zoom = balanced.ZOOM[dim]
        exact = np.array([formula(u) for u in grid])
        table[f"Eb_{dim}D_exact"] = exact
        a[f"u_zoom_{dim}d"] = zoom
        a[f"eb_{dim}d_exact_pts"] = exact[::2]
        a[f"eb_{dim}d_exact_zoom"] = np.array([formula(u) for u in zoom])
        for L in lengths:
            for tag, us in [("", grid), ("zoom_", zoom)]:
                row = series(dim, L, 1 / L**dim, us)
                energy = -row.energy.to_numpy() - 4 * dim
                a[f"eb_{dim}d_{tag}L{L}"] = energy
                if not tag:
                    table[f"Eb_{dim}D_L{L}"] = energy
    if write:
        save("fig1_two_body", table)
    return a


def rings(series, write):
    import pandas as pd

    if not write:
        stored = pd.read_csv(OUT_DIR / "2308_06700_fig2_3_1d.csv")
    a = dict(U=U_INT_GRID)
    rows = []
    for rho, tag in [(0.25, "qtr"), (0.5, "half")]:
        for L in balanced.CHAINS:
            n = int(rho * L)
            key = f"{tag}_L{L}"
            s = series(1, L, rho, U_INT_GRID)
            e, d = s.energy.to_numpy() / L, s.double_occupancy.to_numpy()
            pair = s.pair_correlation.to_numpy()
            if write:
                ref = [
                    hf.exact_1d_attractive_bethe_ansatz(L, n, n, u) for u in U_INT_GRID
                ]
                eb, db, residual = (
                    np.array([getattr(r, k) for r in ref])
                    for k in ("energy_per_site", "double_occupancy", "max_residual")
                )
            else:
                q = stored[(stored.L == L) & (stored.rho == rho)].sort_values("U")
                np.testing.assert_array_equal(q.U, U_INT_GRID)
                eb, db, residual = (
                    q.E_BA_per_site.to_numpy(),
                    q.d_BA.to_numpy(),
                    q.BA_residual.to_numpy(),
                )
            err = abs(1 - e / eb)
            a.update(
                {
                    f"{k}_{key}": values
                    for k, values in [
                        ("e_gs", e),
                        ("d_gs", d),
                        ("cp_gs", pair),
                        ("e_ba", eb),
                        ("d_ba", db),
                        ("err", err),
                    ]
                }
            )
            for i, u in enumerate(U_INT_GRID):
                rows.append(
                    dict(
                        rho=rho,
                        L=L,
                        U=u,
                        E_GS_per_site=e[i],
                        E_BA_per_site=eb[i],
                        rel_err_pct=100 * err[i],
                        d_GS=d[i],
                        d_BA=db[i],
                        Cp_GS=pair[i],
                        BA_residual=residual[i],
                    )
                )
    if write:
        save("fig2_3_1d", rows)
    return a


def squares(series, write):
    a = dict(U=U_INT_GRID)
    rows = []
    paper = published()
    for rho, tag, panel in [(0.25, "qtr", "5a"), (0.5, "half", "5b")]:
        for L in balanced.SQUARES:
            key = f"{tag}_L{L}"
            s = series(2, L, rho, U_INT_GRID)
            e, d = s.energy.to_numpy() / (L * L), s.double_occupancy.to_numpy()
            u_ref, qmc, _ = paper[panel, "QMC", L, rho]
            np.testing.assert_array_equal(u_ref, U_INT_GRID)
            a.update({f"e_gs_{key}": e, f"d_gs_{key}": d, f"d_qmc_{key}": qmc})
            for i, u in enumerate(U_INT_GRID):
                rows.append(
                    dict(
                        rho=rho,
                        L=L,
                        U=u,
                        E_GS_per_site=e[i],
                        d_GS=d[i],
                        d_QMC_ref=qmc[i],
                    )
                )
    us = U_INT_GRID[:-2]
    a.update(
        rhos_5c=balanced.DENSITIES,
        u_5c=us,
        d_5c=np.array(
            [
                series(2, 10, rho, us).double_occupancy.to_numpy()
                for rho in balanced.DENSITIES
            ]
        ),
    )
    if write:
        save("fig4_5_2d", rows)
    return a


def summarize(write=True):
    series = inputs()
    return (
        two_body(series, write),
        rings(series, write),
        squares(series, write),
        spin_scan.curves(OUT_DIR),
    )


COLORS = (plotting.BLUE, plotting.RUST, plotting.TEAL, plotting.PLUM)
DARK = plotting.INK


def key(label, color=DARK, style="-", mark=None, *, filled=False):
    return Line2D(
        [],
        [],
        label=label,
        color=color,
        ls=style,
        marker=mark,
        mfc=color if filled else "white",
        ms=4,
    )


def legend(fig, handles, columns=None):
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncols=columns or len(handles),
        columnspacing=1.6,
        handletextpad=0.5,
        fontsize=8,
    )


def panel(ax, title, *, xlabel=True):
    ax.set_title(title, pad=7)
    ax.set_xticks(np.arange(-12, 1, 2))
    ax.set_xlim(-12.2, 0.2)
    if xlabel:
        ax.set_xlabel(r"$U/t$")


def finish(fig, i):
    plotting.savefig(
        fig,
        PDF_DIR / f"repro_2308_fig{i}.pdf",
        webp=WEB_DIR / f"repro_2308_fig{i}.webp",
        close=True,
    )


def points(ax, x, y, color, marker="o", size=3.9, **kwargs):
    ax.plot(x, y, marker, ls="none", mfc="none", ms=size, color=color, **kwargs)


def projector_points(ax, rows, color, scale=1.0):
    y = rows.calculated.to_numpy()
    errors = np.stack((y - rows.lower95.to_numpy(), rows.upper95.to_numpy() - y))
    ax.errorbar(
        rows.U,
        scale * y,
        yerr=scale * np.maximum(errors, 0),
        fmt="o",
        color=color,
        mfc="white",
        ms=3.4,
        elinewidth=0.8,
        capsize=1.3,
        capthick=0.65,
        zorder=4,
    )


def split(rows, panel, L=None, rho=None):
    sel = rows.panel == panel
    if L is not None:
        sel &= rows.L == L
    if rho is not None:
        sel &= rows.rho == rho
    return rows[sel].sort_values("U")


def plot_fig1(s1, paper):
    """Put both narrow coupling intervals on their own axes."""
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.85, 5.25), height_ratios=[1.35, 1])
        for col, (dim, sizes, title) in enumerate(
            (
                (1, balanced.CHAINS, "(a)   Periodic chain"),
                (2, balanced.SQUARES, "(b)   Periodic square"),
            )
        ):
            tag = "1a" if dim == 1 else "1b"
            broad, zoom = axes[:, col]
            broad.set_title(title)
            u = s1["u_dense"]
            v = s1[f"u_zoom_{dim}d"]
            for L, color in zip(sizes, COLORS):
                y = s1[f"eb_{dim}d_L{L}"]
                broad.plot(u, y, c=color, label=f"$L={L}$")
                x, y_ref, _ = paper[tag, "FGS", L, 0.0]
                points(broad, x, y_ref, color)
                zoom.plot(v, s1[f"eb_{dim}d_zoom_L{L}"], c=color, lw=1.2)
                zoom.plot(v, np.interp(v, u[::4], y[::4]), ls=":", color=color, lw=1.0)
                x, y_ref, _ = paper[tag, "inset", L, 0.0]
                points(zoom, x, y_ref, color, "s", 4)
            broad.plot(
                s1["u_exact_pts"],
                s1[f"eb_{dim}d_exact_pts"],
                "--",
                c=DARK,
                label=r"$L=\infty$",
            )
            x, z, _ = paper[tag, "infinite", 0, 0.0]
            points(broad, x, z, DARK, "o", 3.9)
            zoom.plot(v, s1[f"eb_{dim}d_exact_zoom"], "--", c=DARK, lw=1.1)
            broad.legend(loc="upper right", labelspacing=0.38)
            broad.set_xlim(-10.2, 0.2)
            broad.set_ylim(bottom=-0.1)
            zoom.set_xlim(v[0] - 0.035 * np.ptp(v), v[-1] + 0.035 * np.ptp(v))
            zoom.set_xticks(np.linspace(v[0], v[-1], 3))
            zoom.ticklabel_format(useOffset=False)
            zoom.set_xlabel(r"$U/t$")
            if col == 0:
                for ax in (broad, zoom):
                    ax.set_ylabel(r"Binding energy $E_b/t$")
        legend(
            fig,
            [
                key("Gaussian state"),
                key("Published", "0.2", "none", "o"),
                key("Published inset ends", "0.2", "none", "s"),
                key("Integer-grid interpolation", style=":"),
            ],
        )
        finish(fig, 1)


def plot_fig2(s2, paper, comparison):
    import pandas as pd

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.85, 5.75), sharex=True)
        for col, (name, rho, tag, letter1, letter2) in enumerate(
            (("qtr", 0.25, "1/4", "a", "c"), ("half", 0.5, "1/2", "b", "d"))
        ):
            energy, ratio = axes[:, col]
            panel(energy, f"({letter1})   " + rf"$L=60,\quad \rho={tag}$", xlabel=False)
            panel(ratio, f"({letter2})   Relative error")
            u = s2["U"]
            ref, ref_e, _ = paper["2" + letter1, "MPS", 60, rho]
            energy.plot(u, s2[f"e_gs_{name}_L60"], color=plotting.BLUE)
            energy.plot(u, s2[f"e_ba_{name}_L60"], "--", color=DARK)
            points(energy, ref, ref_e, DARK, "o", 4.2)
            pubx, puby, _ = paper["2" + letter1, "FGS", 60, rho]
            points(energy, pubx, puby, plotting.BLUE, "+", 5.3)
            for L, color in zip(balanced.CHAINS, COLORS):
                x, y, _ = paper["2" + letter2, "error", L, rho]
                ratio.plot(
                    u, 100 * s2[f"err_{name}_L{L}"], "--", color=color, label=f"$L={L}$"
                )
                points(ratio, x, 100 * y, color, "+", 5.3)
            p = split(comparison, "2" + letter2, 60, rho)
            p = p[p.calculation == "FGS / published MPS"]
            ratio.errorbar(
                p.U,
                100 * p.calculated,
                yerr=100 * p.reading,
                fmt="o",
                mfc="white",
                color=COLORS[2],
                ms=3.6,
                capsize=1.5,
                elinewidth=0.8,
            )
            ratio.set_ylim(bottom=-0.15)
            if col == 0:
                energy.set_ylabel(r"Energy per site $E/(Lt)$")
                ratio.set_ylabel(r"$100\,|1-E_{\rm G}/E_{\rm ref}|$  (%)")
                ratio.legend(loc="upper left")
            else:
                checks = pd.read_csv(OUT_DIR / "2308_06700_shared_ring.csv")
                alt = checks[
                    (checks.gaussian_source == "calculated")
                    & (checks.mps_source == "6a")
                ]
                ratio.plot(
                    alt.U,
                    100 * alt.ratio,
                    ls="none",
                    marker="s",
                    mfc="none",
                    color=COLORS[3],
                    ms=6.9,
                    mew=0.85,
                    label=r"MPS from Fig. 6(a), $L=60$",
                )
                ratio.legend(loc="upper left")
        legend(
            fig,
            [
                key("Gaussian", plotting.BLUE),
                key("Bethe reference", style="--"),
                key(r"MPS from Fig. 2 ($L=60$)", DARK, "none", "o"),
                key("Published Gaussian or error", DARK, "none", "+"),
            ],
        )
        finish(fig, 2)


def plot_fig3(s2, paper):
    with plotting.style():
        fig, axes = plt.subplots(
            2, 2, figsize=(7.85, 5.3), sharex=True, height_ratios=[1.6, 1]
        )
        for col, (name, rho, tag, letter) in enumerate(
            (("qtr", 0.25, "1/4", "a"), ("half", 0.5, "1/2", "b"))
        ):
            occ, res = axes[:, col]
            panel(occ, f"({letter})   " + rf"Ring, $\rho={tag}$", xlabel=False)
            panel(res, "Gaussian minus reference")
            res.axhline(0, color=plotting.GRAY, lw=0.6)
            for L, color in zip(balanced.CHAINS, COLORS):
                x, y, _ = paper["3" + letter, "MPS", L, rho]
                pubx, puby, _ = paper["3" + letter, "FGS", L, rho]
                d = s2[f"d_gs_{name}_L{L}"]
                exact = s2[f"d_ba_{name}_L{L}"]
                np.testing.assert_array_equal(x, s2["U"])
                occ.plot(x, d, c=color, label=f"$L={L}$")
                occ.plot(x, exact, "--", c=color, lw=1.0)
                points(occ, pubx, puby, color, "+", 4.6)
                points(occ, x, y, color, "o", 3.9)
                res.plot(x, 1000 * (d - exact), "--", c=color, lw=1.0)
                points(res, x, 1000 * (d - y), color, "o", 3.9)
            if col == 0:
                occ.set_ylabel(r"Double occupancy $d$")
                res.set_ylabel(r"$10^3(d_{\rm G}-d_{\rm ref})$")
                occ.legend(loc="lower left", ncols=1)
        legend(
            fig,
            [
                key("Gaussian"),
                key("Bethe reference", style="--"),
                key("Published MPS reference", DARK, "none", "o"),
                key("Published Gaussian", DARK, "none", "+"),
            ],
        )
        finish(fig, 3)


def plot_fig4(s3, projector):
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.85, 5.55), sharex=True)
        for col, (name, tag, letter1, letter2) in enumerate(
            (("qtr", "1/4", "a", "c"), ("half", "1/2", "b", "d"))
        ):
            energy, ratio = axes[:, col]
            panel(
                energy,
                f"({letter1})   " + rf"$10\times10,\quad\rho={tag}$",
                xlabel=False,
            )
            panel(ratio, f"({letter2})   Relative error")
            p = split(projector, "4" + letter1)
            energy.plot(s3["U"], s3[f"e_gs_{name}_L10"], c=plotting.BLUE)
            projector_points(energy, p, DARK)
            points(energy, p.U, p.published, plotting.RUST, "+", 5.3, zorder=6)
            for L, color in zip(balanced.SQUARES, COLORS, strict=True):
                p = split(projector, "4" + letter2, L)
                ratio.plot(p.U, 100 * p.calculated, color=color, label=f"$L={L}$")
                projector_points(ratio, p, color, 100)
                points(ratio, p.U, 100 * p.published, color, "+", 5, zorder=6)
            ratio.set_ylim(bottom=-0.15)
            if col == 0:
                energy.set_ylabel(r"Energy per site $E/(L^2t)$")
                ratio.set_ylabel(r"$100\,|1-E_{\rm G}/E_{\rm MC}|$  (%)")
                ratio.legend(loc="upper left", ncols=2)
        legend(
            fig,
            [
                key("Gaussian energy", plotting.BLUE),
                key("Projector estimate with 95% interval", DARK, "none", "o"),
                key("Published energy or ratio", DARK, "none", "+"),
            ],
        )
        finish(fig, 4)


def plot_fig5(s3, projector, paper):
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.85, 6.15))
        for col, (name, tag, letter) in enumerate(
            (("qtr", "1/4", "a"), ("half", "1/2", "b"))
        ):
            ax = axes[0, col]
            panel(ax, f"({letter})   " + rf"Square, $\rho={tag}$")
            for L, color in zip(balanced.SQUARES, COLORS, strict=True):
                ax.plot(
                    s3["U"], s3[f"d_gs_{name}_L{L}"], c=color, lw=1.1, label=f"$L={L}$"
                )
                p = split(projector, "5" + letter, L)
                projector_points(ax, p, color)
                points(ax, p.U, p.published, color, "+", 5, zorder=6)
            if col == 0:
                ax.legend(loc="lower left", labelspacing=0.32)
                ax.set_ylabel(r"Double occupancy $d$")
        legend(
            fig,
            [
                key("Gaussian"),
                key("Projector, 95% interval", DARK, "none", "o"),
                key("Published QMC", DARK, "none", "+"),
            ],
        )
        scan, delta = axes[1]
        scan.set_title(r"(c)   $L=10$, fillings $0.05,\ldots,0.40$")
        delta.set_title("Difference from published curve in (c)")
        delta.axhline(0, color=plotting.GRAY, lw=0.6)
        rhos = s3["rhos_5c"]
        colors = plt.get_cmap("viridis")(np.linspace(0.1, 0.77, len(rhos)))
        for i, (rho, color) in enumerate(zip(rhos, colors, strict=True)):
            x = s3["u_5c"]
            y = s3["d_5c"][i]
            scan.plot(x, y, ".-", c=color, lw=1.0, ms=3.0)
            points(scan, [-14.0], [rho], color, "s", 3.9)
            points(scan, [0], [rho * rho], color, "o", 3.9)
            u, ref, _ = paper["5c", "FGS", 10, round(rho, 2)]
            np.testing.assert_array_equal(x, u)
            points(scan, u, ref, color, "+", 4.6)
            delta.plot(
                x, 1000 * (y - ref), ".-", c=color, lw=0.9, ms=3.4, label=f"{rho:.2f}"
            )
        scan.set_xticks([-14, -12, -8, -4, 0], [r"$-\infty$", "−12", "−8", "−4", "0"])
        scan.set_xlabel(r"$U/t$")
        scan.set_ylabel(r"Double occupancy $d$")
        scan.legend(
            handles=[
                key("Published Gaussian", DARK, "none", "+"),
                key(r"$d=\rho$", DARK, "none", "s"),
                key(r"$d=\rho^2$, $U=0$", DARK, "none", "o"),
            ],
            loc="upper right",
            labelspacing=0.28,
            fontsize=7,
        )
        delta.set_ylabel(r"$10^3\Delta d$")
        delta.set_xticks(range(-12, -1, 2))
        delta.set_xlabel(r"$U/t$")
        delta.legend(
            loc="upper center",
            ncol=2,
            fontsize=7,
            title=r"$\rho$",
            title_fontsize=8,
            columnspacing=1.0,
            handlelength=1.2,
        )
        finish(fig, 5)


def plot_fig6(s4, branches, ratios):
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.25))
        a, b, c, d = axes.ravel()
        panel(a, "(a)   Chain energy")
        panel(b, "(b)   Error relative to MPS")
        panel(c, r"(c)   $10\times10$ energy")
        d.set_title(r"(d)   Repulsive $10\times10$ square")
        for ax, tag, labels in (
            (a, "6a", ("1/8", "1/4", "3/8", "1/2")),
            (c, "6c", ("0.05", "0.13", "0.25", "0.50")),
        ):
            ax.set_ylabel(r"$E/(Vt)$")
            for (rho, f), color, label in zip(
                branches[branches.panel == tag].groupby("rho"),
                COLORS,
                labels,
                strict=True,
            ):
                ax.plot(f.U, f.mixed, c=color, label=label, lw=1.4)
                ax.plot(f.U, f.trial, c=color, lw=1.0, ls="--")
                points(ax, f.U, f.published, color, "+", 5.1)
                if tag == "6a":
                    p = ratios[ratios.rho == rho].sort_values("U")
                    ax.plot(p.U, p.mps, ls=":", color=color)
                    b.plot(p.U, 100 * p.mixed_ratio, color=color)
                    b.plot(p.U, 100 * p.trial_ratio, color=color, ls="--")
                    points(b, p.U, 100 * p.ratio, color, "+", 5.3)
            ax.legend(
                loc="lower right",
                title=r"$\rho_\uparrow$",
                title_fontsize=8,
                ncol=2,
                handlelength=1.25,
                columnspacing=0.8,
                fontsize=7.6,
            )
        b.set_ylabel(r"$100\,|1-E_{\rm G}/E_{\rm MPS}|$  (%)")
        d.plot(s4["u_rep_6d"], s4["d_rep_half_6d"], c=DARK, label="Gaussian")
        u, ref, _ = published()["6d", "FGS", 10, 0.5]
        np.testing.assert_array_equal(u, s4["u_rep_6d"])
        points(d, u, ref, DARK, "+", 5.1, label="Published Gaussian")
        d.set_xlabel(r"$\tilde U/t$")
        d.set_ylabel(r"$\tilde d$")
        d.legend(loc="upper right", fontsize=7.5)
        legend(
            fig,
            [
                key("Spin mixing allowed"),
                key("Inferred branch", style="--"),
                key("Published MPS", style=":"),
                key("Published Gaussian", DARK, "none", "+"),
            ],
        )
        finish(fig, 6)


def plot_exact_check(rows):
    r"""Compare the two published references with independent $4\times4$ results."""
    with plotting.style():
        fig, (left, right) = plt.subplots(1, 2, figsize=(8.1, 3.55))
        keys = []
        for ax, title in zip((left, right), ("Fig. 4(c,d)   Relative error", "Fig. 5(a,b)   Double occupancy")):
            panel(ax, title)
            ax.set_xlim(-12.4, -0.6)
            ax.set_xticks(np.arange(-12, 0))
            ax.axhline(0, color=DARK, ls=":", lw=1.0, zorder=1)
        for n, label, color, marker, sign in [
            (4, r"$\rho=1/4$", COLORS[0], "o", -1),
            (8, r"$\rho=1/2$", COLORS[1], "s", 1),
        ]:
            f = rows[rows.n == n].sort_values("U")
            np.testing.assert_array_equal(f.U, np.arange(-12, 0))
            keys.append(key(label, color, "none", marker))
            # Separate coincident symbols without connecting different couplings.
            for ax, delta, width in (
                (left, f.published_error - f.error_with_ed, f.error_reading),
                (right, f.published_d - f.ed_d, f.d_reading),
            ):
                ax.errorbar(
                    f.U + 0.11 * sign, 1000 * delta, 1000 * width,
                    fmt=marker, mfc="white", ms=3.6, color=color, lw=0.9,
                    capsize=1.9, zorder=2,
                )
        left.set_ylabel(r"$10^3\,(r_{\rm pub}-r_{\rm ED})$")
        right.set_ylabel(r"$10^3\,(d_{\rm pub}-d_{\rm ED})$")
        legend(fig, keys)
        finish(fig, "5_exact")


def plot_spin_energies(branches, uniform, conical, examples):
    r"""Resolve the differences hidden by the vertical scale of Fig. 6(c)."""
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.1, 4.04), sharey=True)
        for ax, n, color in zip(axes, (13, 25), COLORS[1:3], strict=True):
            f = branches[(branches.panel == "6c") & (branches.N_up == n)].sort_values("U")
            if n == 13:
                ref = uniform[uniform.n == n].sort_values("U")
                np.testing.assert_array_equal(ref.U, f.U)
                theory = ref.real_space.to_numpy()
                baseline = f.set_index("U").mixed
                line = conical.sort_values("U")
                delta = line.real_space.to_numpy() - baseline.loc[line.U].to_numpy()
                ax.plot(
                    line.U, 1000 * delta, "^-", c=COLORS[3], ms=6.2,
                    mfc="white", lw=1.1, zorder=2,
                )
                point = examples[examples.example == "polarized"]
                assert len(point) == 1
                ax.plot(
                    point.U, 1000 * (point.energy - point.mixed), "s",
                    c=COLORS[0], ms=7.1, mfc="white", mew=1.3, zorder=2,
                )
            else:
                # The zero-coupling limit of this branch is the excited shell.
                theory = f.two_q.fillna(f.promoted)
            panel(ax, rf"$\rho_\uparrow={n / 100:g}$")
            ax.axhline(0, color=DARK, ls=":", lw=1.0, zorder=1)
            ax.plot(f.U, 1000 * (theory - f.mixed), color=color, lw=1.55)
            ax.errorbar(
                f.U, 1000 * (f.published - f.mixed), 1000 * f.reading,
                fmt="o", mfc="white", mec=DARK, ms=3.5, color=DARK, lw=0.8,
                capsize=2, zorder=3,
            )
        axes[0].set_ylabel(r"$10^3\,(E-E_{\rm mix})/(Vt)$")
        legend(
            fig,
            [
                key("Published Gaussian", DARK, "none", "o"),
                key("Spin-mixed search", DARK, ":"),
                key("Uniform spin", COLORS[1]),
                key("Two spin waves", COLORS[2]),
                key("Conical spiral", COLORS[3], "-", "^"),
                key("Polarized excitation", COLORS[0], "none", "s"),
            ],
            columns=3,
        )
        finish(fig, "6_states")


def main(opts: Options):
    """Use the archived tables unless new Gaussian calculations are requested."""
    import jax
    import pandas as pd

    if opts.compute:
        if opts.plot_only or opts.summarize:
            raise ValueError("Use --compute alone to run all Gaussian searches.")
        balanced.main(balanced.Options(root=opts.root / "hubbard_balanced"))
        spin_scan.main(spin_scan.Options(root=opts.root / "hubbard_spin"))
        spin_waves.main(spin_waves.Options(root=opts.root / "hubbard_waves"))
    s1, s2, s3, s4 = summarize(write=not opts.plot_only)
    if not opts.plot_only:
        with jax.enable_x64():
            compare_branches.imbalanced(OUT_DIR)
        compare(s1, s2, s3, s4)
    if opts.summarize:
        return
    PDF_DIR.mkdir(exist_ok=True, parents=True)
    WEB_DIR.mkdir(exist_ok=True, parents=True)

    def table(name):
        return pd.read_csv(OUT_DIR / f"2308_06700_{name}.csv")

    comparison = table("comparison")
    projector = table("projector")
    if len(projector) != 234:
        raise ValueError("Incomplete projector tables.")
    paper = published()
    plot_fig1(s1, paper)
    plot_fig2(s2, paper, comparison)
    plot_fig3(s2, paper)
    plot_fig4(s3, projector)
    plot_fig5(s3, projector, paper)
    plot_exact_check(table("ed_comparison"))
    plot_fig6(s4, table("branches"), table("ratios"))
    plot_spin_energies(
        table("branches"), table("uniform_spin"), table("conical"), table("square_examples")
    )


if __name__ == "__main__":
    run_cli(Options, main)
