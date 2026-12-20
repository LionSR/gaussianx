r"""Equilibrium and time-dependent Gaussian theory in arXiv:1005.5284v2.

Use --plot-only with the archived numerical tables. The calculation
runs the independent stages in order, reusing completed experiment runs.
The auxiliary-field comparisons in Figs. 7 and 9 have their own run grid
in ../hubbard_fgs/projector.py. See README.md for the two workflows.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from gaussianx import plotting as gp
from gaussianx.experiment import Config, run_cli

if __package__:
    from . import kraus_data as kd
    from . import (
        compare_equilibrium,
        compare_maps,
        ramps,
        trap_scan,
        trap_thermal,
        uniform,
    )
else:
    import kraus_data as kd
    import compare_equilibrium, compare_maps, ramps, trap_scan, trap_thermal, uniform

OUT = Path(__file__).resolve().parent
DATA = OUT / "data_1005"
VT = (0.0, 0.05, 0.1, 0.25)
BLUE, RUST, TEAL, GOLD, PLUM, INK, GRAY = gp.PALETTE
BETA = r"$\beta t$"
U = "$u/t$"
MU = r"$\mu/t$"
ENERGY = "$E/t$"
TRAP = "$V_t/t$"


class Options(Config):
    root: Path = Path("runs")
    plot_only: bool = False


def save(fig, number):
    name = f"repro_1005_fig{number}"
    gp.savefig(
        fig,
        OUT / "figs_1005" / f"{name}.pdf",
        webp=OUT.parents[1] / "docs/assets/benchmarks/kraus_hubbard" / f"{name}.webp",
        close=True,
    )


def contrast(contour):
    """Keep contours and labels legible at both ends of a colour scale."""
    contour.set_path_effects([pe.withStroke(linewidth=1.8, foreground=INK)])
    for label in contour.labelTexts:
        label.set_path_effects([pe.withStroke(linewidth=2.1, foreground=INK)])


def markers(ax, x, y, color=INK, marker="o", label=None, *, every=1):
    """Use open symbols exclusively for published data."""
    ax.plot(
        np.asarray(x)[::every],
        np.asarray(y)[::every],
        ls="none",
        marker=marker,
        mfc="white",
        mec=color,
        mew=0.8,
        ms=3.6,
        zorder=4,
        label=label,
    )


def line(color, text, style="-"):
    return Line2D([], [], color=color, ls=style, label=text)


def symbol(text="Published", color=INK, shape="o"):
    return Line2D([], [], ls="none", marker=shape, mfc="white", mec=color, label=text)


def key(fig, handles, ncol=None):
    fig.legend(
        handles=handles,
        ncols=ncol or len(handles),
        loc="outside lower center",
        columnspacing=1.5,
        handletextpad=0.5,
    )


def indexed(k, n=10):
    return plt.get_cmap("viridis")(0.05 + 0.81 * (k - 1) / max(1, n - 1))


def groups(values, *, letter="u", colors=gp.PALETTE):
    return [line(col, f"${letter}={x:g}$") for x, col in zip(values, colors)]


def uniform_ground(a, comp):
    fig, ax = plt.subplots(figsize=(6.1, 3.5))
    ax.plot(
        a["u_dense_fig2"], a["E_dense_fig2"], color=BLUE, lw=1.45, label="Gap equation"
    )
    ax.plot(
        a["us_gs"],
        a["E_num_gs"],
        color=RUST,
        marker=".",
        ls="none",
        ms=4.5,
        zorder=5,
        label="Imaginary time",
    )
    t = comp[comp.figure == 2]
    markers(ax, t.x, t.published, label="Published", marker="s")
    ax.set(xlabel=U, ylabel=ENERGY, xticks=range(-10, 11, 2))
    ax.legend(loc="lower center", ncols=1)
    save(fig, 2)

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), sharey=True)
    colors = gp.PALETTE[:3]
    for j, u in enumerate(a["us_fig3"]):
        t = comp[(comp.figure == 3) & (comp.u == u)]
        for ax, model in zip(axes, ("Eq. (27)", "shifted potential"), strict=True):
            z = t[t.model == model]
            if model == "Eq. (27)":
                ax.plot(z.x, z.calculated, color=colors[j])
            else:
                ax.plot(a["mus_fig3_ex"], a["E_fig3_ex"][j], color=colors[j])
            markers(ax, z.x, z.published, colors[j])
    axes[0].set(title="Potential in Eq. (27)", ylabel=ENERGY)
    axes[1].set_title("Shifted potential")
    for ax in axes:
        ax.set(xlabel=MU, xticks=range(6))
    key(fig, groups(a["us_fig3"]) + [symbol()])
    save(fig, 3)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True)
    for i, u in enumerate(a["us_fig4"]):
        f = a["F_fig4_num"][i]
        c = indexed(-u)
        t = comp[(comp.figure == 4) & (comp.u == u) & (comp.model == "Eq. (27)")]
        for j, ax in enumerate(axes):
            ax.plot(a["betas_fig4_num"], f - j * 25 * u, color=c)
            markers(ax, t.x, t.published, c, every=2)
    axes[0].set(title="Eq. (27)", ylabel="$F/t$")
    axes[1].set(title="Constant removed", ylabel="$(F-25u)/t$")
    for ax in axes:
        ax.set(xlabel=BETA)
    key(fig, [line(indexed(j), f"$u={-j}$") for j in (1, 4, 7, 10)] + [symbol()])
    save(fig, 4)

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8), width_ratios=(1.03, 1.03, 1))
    axes[1].sharey(axes[0])
    axes[1].tick_params(labelleft=False)
    for j, model in enumerate(("uniform BCS", "direction from Fig. 18")):
        ax = axes[j]
        for u in (-5, -6, -7, -8, -9, -10):
            t = comp[
                (comp.figure == 5) & (comp.u == u) & (comp.model == model)
            ].sort_values("x")
            c = indexed(-u - 4, 6)
            ax.plot(t.x, t.calculated, color=c)
            markers(ax, t.x, t.published, c, every=9)
            ax.plot(a["beta_c_fig5"][-u - 5], 0.0, marker="|", ms=9, color=c)
        ax.set(xlabel=BETA, xlim=(0.19, 1.22))
    axes[0].set(title="Uniform paired state", ylabel="Pairing per site")
    axes[1].set_title("Direction inferred from Fig. 18")
    # Resolve differences smaller than the width of the line in Fig. 5.
    # This panel compares the coordinates of the actual vertices at u=-6.
    verts = pd.read_csv(OUT / "1005_5284_fig5_vertices.csv")
    v = verts[(verts.u == -6) & verts.beta.between(0.75, 0.81)]
    exact = v[v.steps == 0].set_index("beta")
    limited = v[v.steps == 100].set_index("beta")
    if len(exact) != 7 or not exact.index.equals(limited.index):
        raise ValueError("Missing or unequal inverse-temperature grids.")
    ax = axes[2]
    ax.axhline(0, color=GRAY, lw=0.9, ls="--", label="Equilibrium")
    ax.plot(
        exact.index,
        1e3 * (limited.predicted - exact.predicted),
        c=RUST,
        label="100 updates",
    )
    ax.errorbar(
        exact.index,
        -1e3 * exact.difference,
        yerr=1e3 * exact.dy,
        fmt="o",
        mfc="white",
        mec=INK,
        color=INK,
        ms=4,
        capsize=2,
        lw=0.8,
        label="Published vertices",
    )
    ax.set(
        title=r"Near the transition, $u=-6t$",
        xlabel=BETA,
        ylabel=r"$10^3(P-P_{\mathrm{eq}})$",
        xticks=(0.75, 0.77, 0.79, 0.81),
    )
    ax.set_ylim(-0.6, 6)
    ax.legend(loc="upper right", fontsize=7.6)
    key(fig, [line(indexed(j, 6), f"$u={-4 - j}$") for j in range(1, 7)] + [symbol()])
    save(fig, 5)

    fig, ax = plt.subplots(figsize=(6.1, 3.7))
    x, y = a["us_fig6"], a["mus_fig6"]
    mesh = ax.pcolormesh(
        x, y, a["P_fig6"], shading="nearest", rasterized=True, cmap="viridis"
    )
    cs = ax.contour(
        x[::4],
        y[::4],
        a["N_fig6"][::4, ::4],
        [50, 100, 150],
        colors="white",
        linewidths=1,
    )
    contours = pd.read_csv(OUT / "published_1005_5284_fig6_particles.csv")
    samples = contours.iloc[::15]
    ax.scatter(
        samples.u,
        samples.mu,
        s=6,
        c=INK,
        linewidths=0,
        zorder=4,
        label="Published contours",
    )
    fig.legend(loc="outside lower center", fontsize=8)
    ax.clabel(cs, fmt="%d", fontsize=8, manual=[(-7.3, 4.65), (-5, 2.5), (-7.3, 2.35)])
    contrast(cs)
    ax.set(xlabel=U, ylabel=MU, xlim=(-10, -1), ylim=(0, 5))
    fig.colorbar(mesh, ax=ax, label="Pairing per site")
    save(fig, 6)


def projector_controls(a):
    rows = pd.read_csv(OUT / "1005_5284_projector.csv")
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.55), sharey=True)
    for ax, L in zip(axes, (8, 10, 12), strict=True):
        t = rows[(rows.figure == 7) & (rows.L == L)]
        hist = t.dropna(subset=["hirsch"])
        ax.errorbar(
            t.u, t.projector, yerr=t.se, color=BLUE, marker=".", ms=6, capsize=2
        )
        ax.plot(hist.u, hist.historical_ratio, color=RUST, marker="s", ms=3.4, ls="--")
        markers(ax, t.u, t.published)
        ax.set(title=f"$L={L}$", xlabel=U, xticks=[2, 4, 6, 8, 10], ylim=(0, 0.145))
    axes[0].set_ylabel(r"$|E_{\rm G}-E_{\rm ref}|/|E_{\rm ref}|$")
    key(
        fig,
        [
            line(BLUE, "Independent projector (1 s.e.)"),
            line(RUST, "Hirsch extrapolation", "--"),
            symbol("Published ratio"),
        ],
    )
    save(fig, 7)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    t = rows[rows.figure == 9]
    literature = pd.read_csv(OUT / "1005_5284_fig9_references.csv")
    ax.plot(np.arange(11), a["C0_gs"][10:], lw=1.5, color=BLUE, label="Gaussian theory")
    ax.errorbar(
        t.u,
        t.projector,
        yerr=t.se,
        ms=5,
        capsize=2,
        color=TEAL,
        marker=".",
        label="Finite projection (1 s.e.)",
    )
    q = pd.read_csv(OUT / "published_1005_5284_equilibrium.csv")
    z = q[q.quantity == "C0"]
    markers(ax, z.x, z.published, BLUE, "s", "Published Gaussian")
    markers(ax, t.u, t.published, INK, "D", "Published QMC")
    for b, col in zip((4, 12, 24), (RUST, GOLD, PLUM), strict=True):
        w = literature[literature.beta == b]
        markers(ax, w.u, w.varney, col, "o", rf"Varney, $\beta t={b}$")
    ax.set(xlabel=U, ylabel=r"$C(0,0)$", xticks=range(11))
    ax.legend(loc="lower right", fontsize=7.6, ncol=1)
    save(fig, 9)


def spin_correlations(a, comp):
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for j in range(10):
        c = indexed(j + 1)
        w = comp[(comp.figure == 8) & (comp.u == j + 1)]
        ax.plot(a["nk31_rep"][j], color=c)
        markers(ax, w.x, w.published, c, every=3)
    gamma, x, m = r"$\Gamma$", r"$(\pi,0)$", r"$(\pi,\pi)$"
    ax.set_xticks([0, 10, 20, 30], [gamma, m, x, gamma])
    ax.set_ylabel(r"$n_\sigma(\mathbf{k})$")
    key(fig, [line(indexed(j), f"$u={j}$") for j in (1, 4, 7, 10)] + [symbol()])
    save(fig, 8)

    rows = pd.read_csv(OUT / "1005_5284_fig10_11_comparison.csv")
    for number, name, ylabel, ticks in (
        (10, "C", r"$C(\mathbf{r})$", ["$(0,0)$", "$(5,0)$", "$(5,5)$", "$(0,0)$"]),
        (11, "S", r"$S(\mathbf{k})$", [gamma, x, m, gamma]),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.7), sharey=True)
        for ax, field in zip(axes, ("collinear", "inferred"), strict=True):
            for j in range(1, 11):
                z = rows[(rows.u == j) & (rows.quantity == name)].sort_values("index")
                ax.plot(z["index"], z[field], color=indexed(j))
                markers(
                    ax,
                    z["index"],
                    z.published,
                    indexed(j),
                    every=1 if number == 11 else 2,
                )
            ax.set_xticks([0, 5, 10, 15], ticks)
        axes[0].set(title="Collinear Néel state", ylabel=ylabel)
        axes[1].set_title(
            "Axis fitted to Fig. 10" if number == 10 else "Axis from Fig. 10"
        )
        key(fig, [line(indexed(j), f"$u={j}$") for j in (1, 4, 7, 10)] + [symbol()])
        save(fig, number)

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8), width_ratios=(1.15, 1, 1))
    for field, text, c in (
        ("C_z", "Collinear", BLUE),
        ("C_xy", "Transverse", TEAL),
        ("C_iso", "Axis average", GOLD),
        ("C_inferred", "Fitted direction", RUST),
    ):
        axes[0].plot(a["u"], a[field][:, 10], color=c, label=text)
    z = rows[(rows.quantity == "C") & (rows["index"] == 10)]
    markers(axes[0], z.u, z.published, label="Published")
    axes[0].set(xlabel=U, ylabel="$C(5,5)$", xticks=range(1, 11))
    axes[0].legend(loc="upper left", fontsize=7.6)
    bounds = pd.read_csv(OUT / "1005_5284_spin_intervals.csv")
    axes[1].plot(a["u"], a["cos2"], color=RUST, marker=".", label="Fit to Fig. 10")
    axes[1].plot(
        bounds.u,
        bounds.cos2_from_peak,
        color=BLUE,
        ls="none",
        marker="o",
        mfc="none",
        ms=6,
        label="Peak in Fig. 11",
    )
    axes[1].axhline(1 / 3, ls=":", lw=1.2, color=GOLD, label="Axis average")
    axes[1].legend(loc="lower right", fontsize=7.6)
    axes[1].set(
        xlabel=U, ylabel=r"$\cos^2\theta$", xticks=range(1, 11), ylim=(-0.02, 1.02)
    )
    centre = (bounds.imbalance2_low + bounds.imbalance2_high) / 2
    axes[2].errorbar(
        bounds.u, centre, yerr=bounds.imbalance2_high-centre, color=TEAL,
        fmt="o", ms=3, capsize=3, label="Figs. 10 and 11",
    )
    axes[2].axhline(0, color=GRAY, ls="--", label="Fixed equal numbers")
    axes[2].set(
        xlabel=U, ylabel=r"$\langle(N_\uparrow-N_\downarrow)^2\rangle$",
        xticks=range(1, 11), ylim=(-0.7, 20)
    )
    axes[2].legend(loc="upper right", fontsize=7.6)
    save(fig, "10_axis")


def magnetism(comp):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), width_ratios=(1.12, 1, 1))
    v = pd.read_csv(OUT / "1005_5284_fig12_sectors.csv")
    rev = v[v.coefficient == -1]
    direct = v[v.coefficient == 1]
    r = comp[(comp.figure == 12)].drop_duplicates("x")
    ax = axes[0]
    ax.plot(
        [-1.5, 1.5], [1, 1], lw=7, color="#e8b640", alpha=0.65,
        solid_capstyle="butt", label="Exact Gaussian plateau",
    )
    ax.plot(
        rev.mu, rev.n, color=BLUE, lw=2.2, label=r"$-\mu N$, fixed equal populations"
    )
    ax.plot(rev.mu, rev.n_mean, color=TEAL, ls="--", label=r"$-\mu N$, equal means")
    ax.plot(
        direct.mu,
        direct.n,
        color=RUST,
        ls=":",
        label=r"$+\mu N$, fixed equal populations",
    )
    markers(ax, r.x, r.published, label="Published")
    ax.set(xlabel=MU, ylabel="Density per site", ylim=(0.68, 1.42), xticks=range(-2, 3))
    ax.legend(fontsize=7.25, loc="upper left")
    data = pd.read_csv(DATA / "number_sectors.csv")
    ax = axes[1]
    flow = pd.read_csv(OUT / "1005_5284_fig12_flow.csv")
    fixed = flow[
        (flow.spin_variance.abs() < 1e-8)
        & (flow.imbalance.abs() < 1e-8)
        & flow.converged
    ]
    observations = (
        fixed.groupby(["mu", fixed.N_tot.round().astype(int)])
        .size()
        .reset_index(name="count")
    )
    ax.scatter(
        -observations.mu,
        observations.N_tot / 100,
        s=6 + observations["count"] * 2.7,
        c=TEAL,
        alpha=0.72,
        label="Stationary states",
    )
    markers(ax, r.x, r.published, label="Published")
    ax.set(
        xlabel=MU,
        ylim=(0.62, 1.38),
        xticks=range(-2, 3),
        title=r"Imaginary time, $-\mu N$",
    )
    ax.legend(fontsize=7.5, loc="upper left")
    # At mu=-2 in the increasing-density convention compare every
    # converged determinant and its particle–hole conjugate.
    mask = (data["u"] == 6) & (data["V_t"] == 0) & data["converged"] & data["balanced"]
    n, e = data["N"][mask], data["energy"][mask]
    e = np.r_[e, e + 6 * (100 - n)]
    n = np.r_[n, 200 - n]
    omega = e - n + 150
    near = np.arange(70, 101, 2)
    gap = np.array([omega[n == k].min() for k in near]) - omega[n == 100].min()
    bounds = pd.read_csv(OUT / "1005_5284_fig12_symmetry.csv")
    envelope = bounds.groupby("d").excess_lower.min()
    ax = axes[2]
    ax.axhline(0, color=GRAY, lw=0.7)
    ax.plot(near, gap, marker=".", color=BLUE, label="Trial determinants")
    ax.plot(
        near[:-1],
        envelope.loc[100 - near[:-1]],
        ls="none",
        color=RUST,
        marker="^",
        ms=4.2,
        label="Spin rotations, lower bound",
    )
    ax.scatter([80], [gap[near == 80].item()], color=BLUE, marker="D", s=18, zorder=3)
    ax.set(
        xlabel="Particle number",
        ylabel=r"$(\Omega_N-\Omega_{100})/t$",
        title=r"$u=6t,\quad H=H_0+2tN$",
        ylim=(-0.24, 3.78),
    )
    ax.legend(loc="upper right", fontsize=7.4)
    save(fig, 12)

    z = pd.read_csv(OUT / "1005_5284_fig13_comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.75), sharex=True, sharey=True)
    for ax, k, title in zip(
        axes,
        ("published", "printed_distance", "one_update_index"),
        ("Published", "Gibbs, distance $d$", "One update, site $d$"),
        strict=True,
    ):
        table = z.pivot(index="d", columns="beta", values=k)
        mesh = ax.pcolormesh(
            table.columns,
            table.index,
            table,
            shading="nearest",
            rasterized=True,
            cmap="viridis",
            vmin=0,
            vmax=1,
        )
        ax.set(title=title, xlabel=BETA, yticks=(1, 3, 5, 7, 9), xticks=[0, 0.5, 1.0])
    axes[0].set_ylabel("Index $d$")
    fig.colorbar(mesh, ax=axes, label=r"$A(d)$")
    save(fig, 13)

    knots = pd.read_csv(OUT / "1005_5284_fig14_vertices.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.9), sharey=True, sharex=True)
    for ax, u in zip(axes.flat, (25, 50, 75, 100), strict=True):
        t = comp[(comp.figure == 14) & (comp.u == u)]
        for model, c, ls in (
            ("origin average", GRAY, "--"),
            ("direction from beta=0.4", BLUE, "-"),
            ("number variance", RUST, "-"),
        ):
            z = t[t.model == model].sort_values("x")
            ax.plot(z.x, z.calculated, color=c, ls=ls)
            if c != GRAY:
                markers(ax, z.x, z.published, c, "o" if c == BLUE else "s", every=6)
        ax.set(title=f"$u={u}t$", xticks=[0, 0.1, 0.2, 0.3, 0.4])
        # The small tail above the transition is invisible on the main scale.
        # Compare actual knots at beta <= beta_c, including the last warm point.
        schedule = "200" if u == 25 else "200 then 1"
        p = knots[(knots.u == u) & (knots.quantity == "A") & (knots.method == schedule)]
        end = np.floor(1000 * p.beta_c.iloc[0]) / 1000
        start = end - 0.016
        p = p[p.beta.between(start - 1e-8, end + 1e-8)]
        left, width = (0.117, 0.345) if u == 25 else (0.52, 0.41)
        sub = ax.inset_axes([left, 0.19, width, 0.26])
        sub.axhline(0.25, color=BLUE)
        sub.plot(p.beta, p.calculated, color=PLUM)
        markers(sub, p.beta, p.published, color=INK, every=2)
        sub.set(
            xlim=(start - 0.0005, end + 0.0005),
            ylim=(0.248, 0.263),
            xticks=[start, end],
            yticks=[0.25, 0.26],
        )
        sub.tick_params(labelsize=7, length=2, pad=2)
    for ax in axes[-1]:
        ax.set_xlabel(BETA)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$A_{1,2},\ O_M$")
    key(
        fig,
        [
            line(BLUE, r"$A_{1,2}$, inferred direction"),
            line(GRAY, r"Mean over origins, $z=1$", "--"),
            line(RUST, r"$O_M$"),
            line(PLUM, r"$A_{1,2}$, finite iteration"),
            symbol("Published"),
        ],
    )
    save(fig, 14)


def trap_fields(a, b):
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.85), sharex=True, sharey=True)
    rows = pd.read_csv(OUT / "1005_5284_fig15_comparison.csv")
    for j, ax in enumerate(axes.flat):
        mesh = ax.pcolormesh(
            a["us"],
            a["mus"],
            a["n_center"][j, :-1, :-1],
            shading="flat",
            rasterized=True,
            cmap="cividis",
            vmin=0,
            vmax=2,
        )
        r = rows[(rows.V_t == VT[j]) & ~rows.corner_00_overlap]
        ax.scatter(
            r.u_left + 0.5,
            r.mu_low + 0.25,
            s=7,
            linewidths=0.55,
            color=np.where(r.corner_00 > 1, INK, "white"),
            marker="x",
        )
        ax.set(title=f"$V_t={VT[j]:g}t$", xticks=[-10, -5, 0, 5, 10], yticks=[-5, 0, 5])
    for ax in axes[-1]:
        ax.set_xlabel(U)
    for ax in axes[:, 0]:
        ax.set_ylabel(MU)
    fig.colorbar(mesh, ax=axes, label="Central density")
    key(
        fig,
        [
            Line2D(
                [],
                [],
                marker="x",
                ls="none",
                color=GRAY,
                label="Outside the published colour interval",
            )
        ],
    )
    save(fig, 15)

    fig, axes = plt.subplots(2, 4, figsize=(9.2, 5.1), sharex=True, sharey=True)
    for j, v in enumerate(b["Vts_fig16"]):
        for i, k in enumerate(("profiles_fig16", "profiles_fig16_nominal")):
            ax = axes[i, j]
            mesh = ax.imshow(
                b[k][j].T,
                origin="lower",
                extent=(0.5, 10.5, 0.5, 10.5),
                vmin=0,
                vmax=1.2,
                cmap="viridis",
            )
            if i == 0:
                ax.set_title(f"$V_t={v:g}t$")
            ax.set(xticks=[1, 5, 10], yticks=[1, 5, 10])
    axes[0, 0].set_ylabel("Unit centre\n$y$")
    axes[1, 0].set_ylabel("Fixed potential\n$y$")
    for ax in axes[1]:
        ax.set_xlabel("$x$")
    fig.colorbar(mesh, ax=axes, label="Site density", shrink=0.8)
    save(fig, 16)

    # Show each computed value, including weak pairing in the dilute limit.
    # Overlay the published particle contours after interchanging the axes.
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.85), sharex=True, sharey=True)
    rows = pd.read_csv(OUT / "published_1005_5284_fig17_particles.csv")
    intervals = pd.read_csv(OUT / "1005_5284_fig17_mesh_comparison.csv")
    x, y = a["us"][:11], a["mus"][10:]
    for j, ax in enumerate(axes.flat):
        mesh = ax.pcolormesh(
            x,
            y,
            a["P_pp"][j, 10:, :11],
            shading="nearest",
            rasterized=True,
            cmap="viridis",
            vmin=0,
            vmax=1,
        )
        contour = ax.contour(
            x,
            y,
            a["N_tot"][j, 10:, :11],
            levels=(50, 100, 150),
            colors="white",
            linewidths=0.95,
        )
        # Label between consecutive samples so the symbols remain legible.
        misses = intervals[(intervals.V_t == VT[j]) & ~intervals.exchanged_overlap]
        for level, segs in zip(contour.levels, contour.allsegs, strict=True):
            pts = np.concatenate([(seg[1:] + seg[:-1]) / 2 for seg in segs])
            if not len(pts):
                continue
            xx, yy = pts.T
            clear = np.all(
                ((xx[:, None] - np.asarray(misses.exchanged_u)) / 0.53) ** 2
                + ((yy[:, None] - np.asarray(misses.exchanged_mu)) / 0.29) ** 2
                > 1,
                axis=1,
            )
            rank = (xx + 5) ** 2 / 4 + (yy - 2.5) ** 2 + 5 * ~clear
            x0, y0 = pts[np.argmin(rank)]
            if -9.35 < x0 < -0.65 and 0.2 < y0 < 4.8:
                ax.clabel(
                    contour, levels=[level], fmt="%d", fontsize=7, manual=[(x0, y0)]
                )
        contrast(contour)
        r = rows[(rows.V_t == VT[j]) & (rows.N > 0)]
        ax.scatter(
            -2 * r.mu,
            -r.u / 2,
            s=12,
            facecolors="none",
            edgecolors="white",
            linewidths=0.6,
        )
        # Use the same axis exchange as for the white particle contours.
        # Neither the direction from Fig. 18 nor a display cutoff enters.
        crosses = ax.scatter(
            misses.exchanged_u,
            misses.exchanged_mu,
            s=12,
            color="white",
            marker="x",
            linewidths=0.85,
            zorder=5,
        )
        crosses.set_path_effects([pe.withStroke(linewidth=1.95, foreground=INK)])
        ax.set(
            title=f"$V_t={VT[j]:g}t$",
            xticks=range(-10, 1, 2),
            xlim=(-10.5, 0.5),
            ylim=(-0.25, 5.25),
        )
    for ax in axes[-1]:
        ax.set_xlabel(U)
    for ax in axes[:, 0]:
        ax.set_ylabel(MU)
    fig.colorbar(mesh, ax=axes, label="Pairing per particle")
    key(
        fig,
        [
            symbol("Published $N=50,100,150$ with axes exchanged"),
            symbol("Pairing outside the contour interval", shape="x"),
        ],
    )
    save(fig, 17)


def trapped_thermal(a, comp):
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.75), sharey=True)
    t = comp[comp.figure == 18].drop_duplicates(["u", "V_t"])
    for ax, k, title in zip(
        axes,
        ("P_fig18", "P_fig18_nominal"),
        ("Unit density at the centre", "Fixed potential"),
        strict=True,
    ):
        for j, vt in enumerate(VT):
            c = gp.PALETTE[j]
            z = t[t.V_t == vt]
            ax.plot(a["us_fig18"], a[k][j], color=c)
            markers(ax, z.u, z.published, c)
        ax.set(title=title, xlabel=U, xticks=[-10, -5, 0, 5, 10])
    axes[0].set_ylabel("Pairing per particle")
    key(fig, groups(VT, letter="V_t") + [symbol()])
    save(fig, 18)

    weights = pd.read_csv(OUT / "1005_5284_directions.csv").set_index("u").weight
    fig, axes = plt.subplots(2, 2, figsize=(8.65, 5.65), sharey=True, sharex=True)
    for i, u in enumerate(a["us_fig19"]):
        t = comp[(comp.figure == 19) & (comp.u == u)].drop_duplicates(["V_t", "x"])
        for j, field in enumerate(("P_fig19_nominal", "P_fig19_half_curvature")):
            ax = axes[i, j]
            for k, vt in enumerate(VT):
                z = t[t.V_t == vt]
                c = gp.PALETTE[k]
                p = a[field][i, k]
                if vt == 0 and j:
                    p = a["P_fig19_nominal"][i, 0] * weights[u]
                ax.plot(a["betas_fig19"], p, color=c)
                markers(ax, z.x, z.published, c, every=9)
            ax.set(xlim=(-0.02, 2.03), xticks=[0, 0.5, 1, 1.5, 2])
        axes[i, 0].set_ylabel(f"$u={u:g}t$" + "\nPairing per particle")
    axes[0, 0].set_title("Listed curvature")
    axes[0, 1].set_title("Half curvature and axis from Fig. 18")
    for ax in axes[1]:
        ax.set_xlabel(BETA)
    key(fig, groups(VT, letter="V_t") + [symbol()])
    save(fig, 19)

    pts = pd.read_csv(OUT / "published_1005_5284_fig20.csv")
    ratios = pd.read_csv(OUT / "1005_5284_fig20_momenta.csv")
    summary = pd.read_csv(OUT / "1005_5284_fig20_comparison.csv")
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 6.95), height_ratios=(1, 1, 0.6))
    g = np.arange(1, 11)
    for i, vt in enumerate(VT):
        panel = pts[pts.V_t == vt]
        ratios_i = ratios[(ratios.condition == "half_curvature") & (ratios.V_t == vt)]
        weighted = ratios_i.pivot(index="ky", columns="kx", values="projected")
        for j, field in enumerate((a["phi2_fig20_nominal"][i].T, weighted.to_numpy())):
            ax = axes[j, i]
            mesh = ax.contourf(
                g, g, field / field.max(), levels=np.linspace(0, 1, 11), cmap="viridis"
            )
            ax.scatter(
                panel.kx,
                panel.ky,
                marker="o",
                s=5,
                linewidths=0.36,
                edgecolors=INK,
                facecolors="white",
            )
            ax.set_aspect("equal")
            ax.set(
                xticks=(1, 3, 6, 9),
                yticks=(1, 3, 6, 9),
                xlim=(1, 10),
                ylim=(1, 10),
            )
            ax.tick_params(labelleft=i == 0, labelbottom=j == 1)
            if j == 0:
                ax.set_title(f"$V_t/t={vt:g}$")
            else:
                ax.set_xlabel("Momentum index $i$")
        ax = axes[2, i]
        ax.axhline(0, color=GRAY, lw=0.7)
        for field, mode, color, marker in (
            ("phi2", "fixed_mu", BLUE, "o"),
            ("weighted", "half_curvature", RUST, "x"),
        ):
            s = summary[
                (summary.V_t == vt)
                & (summary.quantity == field)
                & (summary.condition == mode)
            ]
            width = 100 * (s.upper - s.lower) / s.peak
            ax.plot(s.level, width, color=color, marker=marker, ms=4, mfc="white", lw=1)
        ax.set(
            ylim=(-2, 2.1),
            yticks=(-2, 0, 2),
            xticks=np.arange(1, s.level.max() + 1, 2),
            xlabel="Contour index",
        )
        ax.tick_params(labelleft=i == 0)
    axes[0, 0].set_ylabel("Marginal\nMomentum index $j$")
    axes[1, 0].set_ylabel("Projection\nMomentum index $j$")
    axes[2, 0].set_ylabel("Overlap (% of peak)")
    fig.colorbar(
        mesh, ax=axes, label="Intensity relative to the panel maximum", shrink=0.7
    )
    key(
        fig,
        [
            symbol("Published vertices"),
            Line2D(
                [], [], color=BLUE, marker="o", mfc="white", label=r"Marginal, $V_t$"
            ),
            Line2D(
                [], [], color=RUST, marker="x", label=r"Weighted projection, $V_t/2$"
            ),
        ],
    )
    save(fig, 20)


def time_evolution(a):
    rows = pd.read_csv(OUT / "1005_5284_ramp_comparison.csv")
    v = rows[rows.figure == 21]
    fig, axes = plt.subplots(2, 2, figsize=(8.9, 6.1))
    for j, prefix in enumerate(("", "rate_")):
        ax = axes[0, j]
        for t, c in zip((1, 10, 100), (RUST, TEAL, BLUE), strict=True):
            ax.plot(a[f"{prefix}r21_u_{t}"], a[f"{prefix}r21_E_{t}"], color=c)
            r = v[(v.direction == "main") & (v.T_f == t)]
            markers(ax, r.x, r.published, c, every=5)
        ax.plot(a["r21_u_ref"], a["r21_E_ref"], color=GRAY, ls=":")
        r = v[v.direction == "ground"]
        markers(ax, r.x, r.published, INK, "s")
        ax.set(
            xlim=(-7.14, 7.14),
            ylim=(-236, -80),
            ylabel=ENERGY,
            xlabel=U,
            title=("Stated ramp from $-7t$", "Inferred ramp from $-10t$")[j],
        )
    for j, direction in enumerate(("fwd", "rev")):
        ax = axes[1, j]
        for t, c in ((100, BLUE), (250, GOLD)):
            for prefix, ls in (("", "--"), ("rate_", "-")):
                tag = f"{prefix}r22_{direction}"
                ax.plot(a[f"{tag}_u_{t}"], a[f"{tag}_E_{t}"], ls=ls, color=c)
            r = v[(v.direction == direction) & (v.T_f == t)]
            markers(ax, r.x, r.published, c, every=4)
        r = v[v.direction == ("ground_a", "ground_b")[j]]
        markers(ax, r.x, r.published, INK, "s")
        ax.set(
            xlim=(-2.04, 2.04),
            xlabel=U,
            ylabel=ENERGY,
            title=(
                "Inset a, increasing interaction",
                "Inset b, decreasing interaction",
            )[j],
        )
    key(
        fig,
        groups((1, 10, 100, 250), letter="T_f", colors=(RUST, TEAL, BLUE, GOLD))
        + [
            line(GRAY, "Inset, stated rate", "--"),
            line(INK, "Inset, inferred rate"),
            symbol("Published evolution"),
            symbol("Published ground state", shape="s"),
        ],
        ncol=4,
    )
    save(fig, 21)

    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.8))
    for t, c in ((100, BLUE), (250, GOLD)):
        for direction in ("fwd", "rev"):
            r = rows[
                (rows.figure == 22) & (rows.direction == direction) & (rows.T_f == t)
            ]
            tag = f"r22_{direction}"
            k = float(a["weight18"]) if direction == "fwd" else 1.0
            axes[0].plot(a[f"{tag}_u_{t}"], a[f"{tag}_P_{t}"], color=c)
            if direction == "fwd":
                axes[1].plot(a[f"{tag}_u_{t}"], k * a[f"{tag}_P_{t}"], color=c, ls="--")
                v = a[f"rate_{tag}_P_{t}"]
                dy = float(a["error18"])
                axes[1].fill_between(
                    a[f"rate_{tag}_u_{t}"],
                    (k - dy) * v,
                    (k + dy) * v,
                    color=c,
                    alpha=0.16,
                    lw=0,
                )
                axes[1].plot(
                    a[f"rate_{tag}_u_{t}"], k * a[f"rate_{tag}_P_{t}"], color=c
                )
            markers(axes[0], r.x, r.published, c, every=4)
            if direction == "fwd":
                markers(axes[1], r.x, r.published, c, every=4)
    for ax in axes:
        ax.set(xlabel=U, ylabel="Pairing per site", xlim=(-2.04, 2.04))
    axes[0].set_title("Uniform start, both directions")
    axes[1].set_title("Direction from Fig. 18")
    key(
        fig,
        [
            line(BLUE, "$T_f=100$"),
            line(GOLD, "$T_f=250$"),
            line(GRAY, "Rotated, stated rate", "--"),
            line(INK, "Rotated, inferred rate"),
            symbol(),
        ],
    )
    save(fig, 22)

    for number, observable, label in (
        (23, "E", r"$(E-\mathrm{tr}(H)/\dim\mathcal{H})/t$"),
        (24, "P", "Pairing per particle"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), sharey=True)
        for ax, t in zip(axes, (100, 200), strict=True):
            for d, c, ls, m in (("inc", BLUE, "-", "o"), ("dec", RUST, "--", "s")):
                ax.plot(
                    a[f"trap_Vt_{d}_{t}"],
                    a[f"trap_{observable}_{d}_{t}"],
                    color=c,
                    ls=ls,
                )
                r = rows[
                    (rows.figure == number) & (rows.direction == d) & (rows.T_f == t)
                ]
                markers(ax, r.x, r.published, c, m, every=5)
            ax.set(title=f"$T_f={t}$", xlabel=TRAP, xticks=[0.1, 0.15, 0.2, 0.25])
        axes[0].set_ylabel(label)
        key(
            fig,
            [
                line(BLUE, "Increasing"),
                line(RUST, "Decreasing", "--"),
                symbol("Published, increasing", BLUE),
                symbol("Published, decreasing", RUST, "s"),
            ],
        )
        save(fig, number)


def plot_all_figures():
    data = {}
    for key in (
        "stage1_homogeneous",
        "stage2_trap_maps",
        "stage3_trapped",
        "stage4_ramps",
        "fig10_spin_axis",
    ):
        data[key] = kd.load(DATA / (key + ".nc"))
    comp = pd.read_csv(OUT / "1005_5284_equilibrium_comparison.csv")
    with gp.style():
        uniform_ground(data["stage1_homogeneous"], comp)
        projector_controls(data["stage1_homogeneous"])
        spin_correlations(data["stage1_homogeneous"] | data["fig10_spin_axis"], comp)
        magnetism(comp)
        trap_fields(data["stage2_trap_maps"], data["stage3_trapped"])
        trapped_thermal(data["stage3_trapped"], comp)
        time_evolution(data["stage4_ramps"])


def main(opts: Options):
    if not opts.plot_only:
        for stage in (uniform, trap_scan, trap_thermal, ramps):
            stage.main(stage.Options(root=opts.root / stage.Options().root.name))
        compare_equilibrium.compare()
        compare_maps.compare()
    plot_all_figures()


if __name__ == "__main__":
    run_cli(Options, main)
