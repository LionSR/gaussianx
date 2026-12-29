r"""The numerical figures (2 to 17) of `1910.01792`, on smaller clusters than the $4 \times 4$ sites of the paper.

The model is solved on 8 sites (4,900 electronic states) at half filling, for the binding energy of Fig. 7 also with one
and two holes, and for Fig. 10 on 10 sites with two holes. The Gaussian states of Figs. 11 and 15 and one of the
mean-field curves of Fig. 12 are for the $4 \times 4$ lattice.

Writes the tables in `data_1910/`, the figures `fig*_1910_*.pdf` and the pictures of the documentation. Fig. 8 also
shows ten sites from the table of `fig2_hh_phase_diagram.py`. Run from the repository root::

    python benchmarks/ngsed/reproduce_1910_01792_full.py --workers 8
    python benchmarks/ngsed/reproduce_1910_01792_full.py --stage collect
"""

from copy import replace
from functools import partial
from itertools import product
from math import sqrt

import jax
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd

from gaussianx.experiment import SweepOptions, make_files, read_data, run_cli
from gaussianx.models import holstein, ngsed
from gaussianx.models.holstein import two_sublattice as two
from gaussianx.plotting import BLUE, GRAY, INK

from hubbard_holstein import HERE, RUNS, Point, cluster, save_figures, table

DATA = HERE / "data_1910"
LAMBDA, U = np.linspace(0.5, 5.0, 10).tolist(), np.linspace(0.0, 10.0, 11).tolist()


def points(omegas, lams, us, **options) -> list[Point]:
    return [Point(u=u, lam=lam, omega=omega, **options) for omega, lam, u in product(omegas, lams, us)]


def tenths(first: int, last: int, step: int = 1, *, coarse: int = 10) -> list[float]:
    """Interactions from 0 to 10 in steps of `coarse` tenths, and of `step` tenths between `first` and `last`."""
    return [u / 10 for u in sorted({*range(0, 101, coarse), *range(first, last + 1, step)})]


# Tables


def convergence_table():
    r"""Observables after each of the alternating steps at $\lambda = 2$, $\omega = 5$. The electrons start in their
    ground state without phonons (step 0, one of several degenerate states at $u = 0$), and the phonons from 0.05
    times the Lang–Firsov displacements."""
    for u in (10.0, 5.0, 0.0):
        point = Point(u=u, lam=2.0, omega=5.0)
        step = partial(point.solve, max_iter=1, tol=0.0)
        state = replace(point, lam=0.0).solve().checked().value
        for k in range(19):
            if k > 0:
                state = (step(init_lam_frac=0.05) if k == 1 else step(init_state=state)).value
            observables = point.observables(state)
            yield {"u": u, "iter": k} | {name: float(observables[name]) for name in ("E_per_site", "N_pi", "S_pi")}


def gaussian_state(omega: float, lam: float, T: float = 0.0) -> dict[str, float]:
    r"""Energy and charge order of the Gaussian state on the $4 \times 4$ lattice at $U = 0$ and temperature $T$.

    The iteration starts without the Lang–Firsov displacement. From the full one it ends for slow phonons
    ($\omega = 0.2$) in localized electrons of higher free energy.
    """
    model = holstein.nearest_neighbor((4, 4), omega_b=omega, g=sqrt(lam * omega), t=1.0)
    half_filling = -2.0 * lam
    start = two.initial_state(model, half_filling, pairing=0.0, staggered=0.05)
    start = replace(start, lam=0 * start.lam)
    found = two.solve(model, T, half_filling, start=start, mixing=0.2, tol=1e-5, max_steps=12000).checked()
    observables = two.observables(found.value, model, T, half_filling)
    return {"E_per_site": float(observables["energy"]), "N_pi": float(observables["N_pi"])}


def mean_field(lams: np.ndarray, momenta: np.ndarray, beta: float) -> pd.DataFrame:
    """Charge order with static phonons for electrons at these momenta."""
    bands = -2.0 * np.cos(momenta).sum(axis=-1)
    solutions = [ngsed.adiabatic_mft_solve(lam, bands, beta=beta) for lam in lams]
    return pd.DataFrame(solutions, columns=["Delta", "N_pi", "E_per_site"]).assign(**{"lambda": lams})


def holstein_table(runs) -> pd.DataFrame:
    """Fast phonons have the frequency -1, static ones 0."""
    clusters = table(runs)
    gaussian = [
        {"omega": omega, "lambda": lam} | gaussian_state(omega, lam)
        for omega, lam in product((0.2, 0.5, 1.0, 5.0), LAMBDA)
    ]
    static = mean_field(np.linspace(0.0, 5.0, 51), cluster("tilted_8").q_grid, beta=100.0)
    rows = pd.concat([
        clusters.assign(method="ngsed_8", omega=clusters.omega.fillna(-1.0)),
        pd.DataFrame(gaussian).assign(method="ngs_gs_4x4"),
        static.assign(method="mft_8", omega=0.0),
    ])
    return rows[["method", "omega", "lambda", "E_per_site", "N_pi"]]


def cuts_table(runs) -> pd.DataFrame:
    cuts = table(runs)
    cuts = cuts.assign(P_d=cuts.P_d / 2, P_sstar=cuts.P_sstar / 2)  # normalization of Eq. (E5)
    columns = ["lambda", "u", "E_per_site", "N_pi", "S_pi", "gap_per_site", "P_s", "P_d", "P_sstar"]
    spectra = {"lam": "u_q", "Ueff": "U_eff_q", "N": "N_q", "S": "S_q", "Ps": "P_s_q"}
    at_momenta = {f"{name}_q{k}": cuts[spectrum].str[k] for name, spectrum in spectra.items() for k in range(8)}
    return pd.concat([cuts[columns], pd.DataFrame(at_momenta)], axis=1)


def binding_table(runs) -> pd.DataFrame:
    half_filled, one_hole, two_holes = map(table, runs)
    half_filled["E_bd"] = half_filled.E + two_holes.E - 2.0 * one_hole.E
    return half_filled[["lambda", "u", "E_bd", "N_pi", "S_pi"]]


def temperature_table(runs) -> pd.DataFrame:
    r"""Gaussian states on the $4 \times 4$ lattice at $\lambda = 1$, beside the ground state on 8 sites, whose charge
    structure factor is doubled because it grows with the number of sites."""
    clusters = table(runs)
    ground = clusters[clusters["lambda"] == 1.0].set_index("omega")
    return pd.DataFrame(
        {"omega": omega, "beta": beta} | gaussian_state(omega, 1.0, T=1.0 / beta)
        | {"E_ngsed_8": ground.E_per_site[omega], "N_pi_ngsed_8_scaled": 2.0 * ground.N_pi[omega]}
        for omega, beta in product((0.2, 1.0, 5.0), (1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0))
    )  # fmt: skip


def adiabatic_table() -> pd.DataFrame:
    lams = np.linspace(0.0, 1.4, 71)
    small, large = (2.0 * np.pi / L * np.stack(np.indices((L, L)), axis=-1).reshape(-1, 2) for L in (4, 64))
    gaps = {"Delta_4x4": mean_field(lams, small, 100.0).Delta, "Delta_tdl": mean_field(lams, large, 200.0).Delta}
    return pd.DataFrame({"lambda": lams} | gaps)


def warm_up_table(runs) -> pd.DataFrame:
    warm, weak = (rows.assign(E=rows.E_per_site) for rows in map(table, runs))
    observables = {f"{name}_{label}": part[name]
                   for label, part in (("warm", warm), ("nowarm", weak)) for name in ("E", "N_pi", "S_pi")}  # fmt: skip
    interactions = {f"Ueff_q{k}": warm.U_eff_q.str[k] for k in range(8)}
    return warm[["lambda", "u"]].assign(**observables, **interactions)


HOLSTEIN = points((0.2, 0.5, 1.0, 5.0, None), LAMBDA, (0.0,))
FILES = {
    "fig2_conv.csv": (None, convergence_table),
    "fig3_15_holstein.csv": (HOLSTEIN, holstein_table),
    "fig5_6_8_17_cuts_w5.csv": (
        [
            *points((5.0,), (1.0,), tenths(12, 24)),
            *points((5.0,), (2.0,), tenths(30, 44)),
            *points((5.0,), (3.0,), tenths(50, 62)),
            *points((5.0,), (4.0,), tenths(68, 82, coarse=5)),
        ],
        cuts_table,
    ),
    "fig5_8_map_w5.csv": (
        points((5.0,), LAMBDA, U),
        lambda runs: table(runs)[["omega", "lambda", "u", "N_pi", "S_pi", "P_s"]],
    ),
    "fig7_binding.csv": (
        [
            [
                *points((5.0,), (2.0,), tenths(28, 42, 2), n_up=n_up, n_dn=n_dn),
                *points((5.0,), (4.0,), tenths(66, 80, 2), n_up=n_up, n_dn=n_dn),
            ]
            for n_up, n_dn in ((4, 4), (4, 3), (3, 3))
        ],
        binding_table,
    ),
    "fig9ab_freq_u8.csv": (
        points(
            (1.0, 2.0, 4.0, 8.0, 16.0), (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.8, 4.0, 4.1, 4.2, 4.3, 4.5, 5.0), (8.0,)
        ),
        lambda runs: table(runs)[["omega", "lambda", "N_pi", "S_pi"]],
    ),
    "fig9cd_map_w1.csv": (
        points((1.0,), LAMBDA, U),
        lambda runs: table(runs)[["omega", "lambda", "u", "N_pi", "S_pi"]],
    ),
    "fig10_doped.csv": (
        points(
            (5.0,), (2.0, 4.0), (0.0, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0),
            cluster="tilted_10",
        ),
        lambda runs: table(runs).assign(doping=0.2)[["lambda", "u", "N", "doping", "N_pi", "S_pi"]],
    ),
    "fig11_T0_extrap.csv": (HOLSTEIN, temperature_table),
    "fig12_adiabatic_gap.csv": (None, adiabatic_table),
    "fig13_14_w1.csv": ([points((1.0,), (2.0, 4.0), U, start=start) for start in ("warm_up", "weak")], warm_up_table),
}  # fmt: skip


# Figures

CHARGE, SPIN, BROWN = "#2E5A9C", "#A62828", "#5C4033"
PHASES = [
    ("CDW (degenerate)", CHARGE, CHARGE), ("Interm. A", "#2F855A", "white"), ("Interm. B", "#6B7280", "white"),
    ("AFM phase", SPIN, SPIN),
]  # fmt: skip
N_PI, S_PI, U_EFF = r"$N(\pi,\pi)$", r"$S(\pi,\pi)$", r"$U_{\mathbf{q}}^{(\mathrm{eff})}"


def read(name: str, *keys: str):
    """A table, or a dictionary of its parts with equal values of `keys`."""
    rows = read_data(DATA / f"{name}.csv")
    return dict(list(rows.groupby(*keys))) if keys else rows


def phases(cut: pd.DataFrame) -> np.ndarray:
    """Number in `PHASES`: degenerate charge order, more charge or spin correlations, antiferromagnetic order."""
    charge = cut.N_pi > cut.S_pi
    order = [~charge & (cut.S_pi > 1.2), (cut.N_pi > 1.5) & (cut.gap_per_site < 1e-4), charge]
    return np.select(order, [3, 0, 1], 2)


def order_map(ax, rows: pd.DataFrame, column: str, title: str) -> None:
    """Structure factor against coupling and interaction, with the line of equal order for fast phonons."""
    color, largest = {"N_pi": (["#9EB9D9", "#1E3A7A"], 7.5), "S_pi": (["#D89A9A", "#8B1D1D"], 4.5)}[column]
    colors = LinearSegmentedColormap.from_list(column, ["#FFFFFF", *color])
    grid = rows.pivot(index="u", columns="lambda", values=column)
    image = ax.pcolormesh(grid.columns, grid.index, grid, shading="nearest", cmap=colors, vmin=0.0, vmax=largest)
    ax.plot([0, 5], [0, 10], "--", color=GRAY, lw=1.0)
    ax.set(xlim=(0.25, 5.25), ylim=(-0.5, 10.5), ylabel=r"$u$", title=title)
    ax.figure.colorbar(image, ax=ax, pad=0.03, fraction=0.06).ax.tick_params(labelsize=7.0)


def brillouin_zone(ax, values, **options):
    """Color each wavevector by the value at the nearest momentum of the cluster."""
    k = np.linspace(-np.pi, np.pi, 121)
    offsets = np.stack(np.meshgrid(k, k), axis=-1)[:, :, None] - cluster("tilted_8").q_grid
    nearest = np.linalg.norm((offsets + np.pi) % (2.0 * np.pi) - np.pi, axis=-1).argmin(axis=-1)
    return ax.imshow(np.asarray(values)[nearest], origin="lower", extent=2 * (-np.pi, np.pi), **options)


def interactions(ax, cut: pd.DataFrame, width: float) -> None:
    """Bars at the effective interactions of all momenta, colored by their sign."""
    values = cut[[f"Ueff_q{k}" for k in range(8)]].to_numpy()
    u = np.broadcast_to(cut.u.to_numpy()[:, None], values.shape)
    colors = np.select([values > 1e-4, values < -1e-4], [SPIN, CHARGE], INK).ravel()
    ax.hlines(values, u - width, u + width, colors=colors, lw=1.5, capstyle="projecting")
    for color, sign in ((SPIN, ">"), (INK, "="), (CHARGE, "<")):
        ax.plot([], [], color=color, lw=1.5, label=f"{U_EFF} {sign} 0$")


def pairs(ax, cut: pd.DataFrame, column: str, size: float) -> None:
    """Pair correlations with blue circles for charge order, red ones for antiferromagnetism, open ones between."""
    phase = phases(cut)
    color, fill = np.array([(CHARGE, CHARGE), ("#6B7280", "white"), ("#6B7280", "white"), (SPIN, SPIN)])[phase].T
    ax.plot(cut.u, cut[column], color=INK, lw=1.0)
    ax.scatter(cut.u, cut[column], s=size**2, facecolors=fill, edgecolors=color, linewidths=0.9, zorder=2)
    ax.set(xlim=(0, 10), ylim=(0.0, 0.85))


def fig2():
    rows = read("fig2_conv", "u")
    layout = dict(width_ratios=[1.15, 1.0], gridspec_kw=dict(wspace=0.28, hspace=0.22))
    fig, ax = plt.subplot_mosaic("ab;ac", figsize=(7.6, 5.2), **layout)
    for u, color in ((10, SPIN), (5, "#5B2C6F"), (0, CHARGE)):
        line = dict(color=INK, mfc=color, mec=INK, ms=4.5, lw=1.1)
        ax["a"].plot(rows[u].iter, rows[u].E_per_site, "-s", **line, label=f"$u={u}$")
    ax["a"].set(xlim=(-0.4, 18.6), ylim=(-5.0, 0.0), xlabel="# iteration", ylabel=r"$E / N\;[t]$")
    ax["a"].set_title(r"(a) Energy convergence ($8$-site, $\lambda=2, \omega=5t$)")
    ax["a"].legend(loc="upper right", fontsize=8.0)
    for panel, u, order in (("b", 10, "AFM"), ("c", 0, "CDW")):
        ax[panel].plot(rows[u].iter, rows[u].N_pi, "o", color=CHARGE, ms=4.5, label=N_PI)
        ax[panel].plot(rows[u].iter, rows[u].S_pi, "o", color=SPIN, ms=4.5, label=S_PI)
        ax[panel].set(xlim=(-0.4, 18.6), ylim=(-0.2, 7.6), ylabel="Structure factor")
        ax[panel].set_title(f"({panel}) $u={u}$ ({order})")
    ax["b"].legend(loc="upper right", fontsize=8.0)
    ax["c"].set_xlabel("# iteration")
    return fig


def fig3():
    rows = read("fig3_15_holstein", ["method", "omega"])
    static, fast = rows["mft_8", 0.0], rows["ngsed_8", -1.0]
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.8, 7.0), sharex=True)
    ax_a.plot(static["lambda"], static.N_pi, "--", color=GRAY, lw=1.3, label=r"MFT $\omega=0$ ($8$-site)")
    ax_b.plot(static["lambda"], static.E_per_site, "--", color=GRAY, lw=1.3, label=r"MFT $\omega=0$")
    ax_a.plot(fast["lambda"], fast.N_pi, ":", color=INK, lw=1.4, label=r"$\omega=\infty$ (attr. Hubbard)")
    for omega, name, size, color in (
        (5.0, "5t", 6.2, "#1F4E8C"), (1.0, "t", 5.0, "#3A6EA5"), (0.5, "0.5t", 4.0, "#648BB5"),
        (0.2, "0.2t", 3.0, "#8DA8C7"),
    ):  # fmt: skip
        part, options = rows["ngsed_8", omega], dict(mfc="none", label=rf"NGSED $\omega={name}$")
        ax_a.plot(part["lambda"], part.N_pi, "o", color=color, ms=size, mew=1.25, **options)
        ax_b.plot(part["lambda"], part.E_per_site, "s", color=BROWN, ms=0.9 * size, mew=1.1, **options)
    ax_a.set(xlim=(0.0, 5.15), ylim=(0.0, 8.4), ylabel=r"$N(\pi,\pi)$ ($N=8$)")
    ax_a.set_title(r"(a) Charge structure factor ($u=0$, $8$-site PBC)")
    ax_a.legend(loc="lower right", fontsize=7.6, ncol=2)
    ax_b.set(ylim=(-11.5, 0.0), xlabel=r"$\lambda = g^2/(t\omega)$", ylabel=r"$E / N\;[t]$")
    ax_b.set_title(r"(b) Average ground-state energy ($u=0$)")
    ax_b.legend(loc="lower left", fontsize=7.6)
    return fig


def fig4():
    r"""The momenta of the cluster and their copies with components from 0 to $2 \pi$, without the origin."""
    cut, lattice = read("fig5_6_8_17_cuts_w5", "lambda")[4.0].set_index("u"), cluster("tilted_8")
    multiples = [(x, y) for x, y in product(range(5), repeat=2) if (x - y) % 2 == 0 and (x % 4 or y % 4)]
    x, y = np.pi / 2 * np.transpose(multiples)
    momenta = [lattice.momentum_index(q) for q in zip(x, y)]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.8), subplot_kw=dict(projection="3d"))
    panels = product((10, 0), (("S", SPIN), ("N", CHARGE)))
    for ax, tag, (u, (name, color)) in zip(axes.flat, "abcd", panels):
        z = cut.loc[u, [f"{name}_q{k}" for k in momenta]].to_numpy()
        for stem in zip(x, y, z):
            ax.plot(*zip((*stem[:2], 0.0), stem), color=color, lw=1.2)
        ax.scatter(x, y, z, color=color, edgecolor=INK, s=26, depthshade=False)
        ax.set(xlim=(0, 2 * np.pi), ylim=(0, 2 * np.pi), zlim=(0, 8.2))
        ax.set_xticks([0, np.pi, 2 * np.pi], [r"$0$", r"$\pi$", r"$2\pi$"], fontsize=7.5)
        ax.set_yticks([0, np.pi, 2 * np.pi], [r"$0$", r"$\pi$", r"$2\pi$"], fontsize=7.5)
        ax.set_zlabel(rf"${name}(\mathbf{{q}})$", fontsize=8.5, labelpad=2)
        ax.set_title(rf"({tag}) $u={u}, \lambda=4$", fontsize=9.0, pad=2)
        ax.view_init(elev=25, azim=-52)
    return fig


def fig5():
    cuts, rows = read("fig5_6_8_17_cuts_w5", "lambda"), read("fig5_8_map_w5")
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.4), gridspec_kw=dict(wspace=0.30, hspace=0.32))
    for (order, _, gap), lam, left, right in zip(axes, (2, 4), "ab", "ef"):
        cut = cuts[lam]
        phase = phases(cut)
        for name, color, ordered, label in (("N_pi", CHARGE, 0, N_PI), ("S_pi", SPIN, 3, S_PI)):
            order.plot(cut.u, cut[name], color=color, lw=1.0)
            fill = np.where(phase == ordered, color, "white")
            order.scatter(cut.u, cut[name], s=4.2**2, facecolors=fill, edgecolors=color, linewidths=0.9, zorder=2.1)
            order.plot([], [], "o", color=color, ms=4.2, label=label)
        order.axvline(2.0 * lam, color=GRAY, ls="--", lw=0.8)
        order.set(xlim=(0, 10), ylim=(-0.2, 8.2), ylabel="Structure factor")
        order.set_title(rf"({left}) $\lambda={lam}$ ($\omega=5t$)")
        for number, part in cut.groupby(phase):
            label, color, fill = PHASES[number]
            gap.plot(part.u, part.gap_per_site, "s", color=color, mfc=fill, ms=4.2, mew=0.9, label=label)
        gap.set(xlim=(0, 10), ylim=(-0.002, 0.032), ylabel=r"$\Delta E / N\;[t]$", title=rf"({right}) $\lambda={lam}$")
    axes[0, 0].legend(loc="upper right", fontsize=7.6)
    axes[0, 2].legend(loc="upper left", fontsize=7.0)
    order_map(axes[0, 1], rows, "N_pi", f"(c) {N_PI}")
    order_map(axes[1, 1], rows, "S_pi", f"(d) {S_PI}")
    for ax, label in zip(axes[1], (r"$u$", r"$\lambda$", r"$u$")):
        ax.set_xlabel(label)
    return fig


def fig6():
    cut = read("fig5_6_8_17_cuts_w5", "lambda")[4.0]
    layout = [[f"{row}{j}" for j in range(5)] for row in "ab"] + [["c"] * 5]
    fig, ax = plt.subplot_mosaic(
        layout, figsize=(8.0, 6.6), height_ratios=[1.0, 1.0, 2.2], gridspec_kw=dict(wspace=0.14, hspace=0.35)
    )
    for row, name, label, colors in (
        ("a", "lam", r"(a) $\lambda_{\mathbf{q}}$", dict(cmap="afmhot_r", vmin=0.55, vmax=0.92)),
        ("b", "Ueff", f"(b) {U_EFF}$", dict(cmap="RdBu_r", norm=TwoSlopeNorm(0.0, vmin=-4.0, vmax=4.0))),
    ):
        for j, u in enumerate((6, 7, 7.5, 8, 9)):
            values = cut.set_index("u").loc[u, [f"{name}_q{k}" for k in range(8)]]
            image = brillouin_zone(ax[f"{row}{j}"], values, **colors)
            ax[f"{row}{j}"].set(xticks=[], yticks=[])
            if row == "a":
                ax[f"a{j}"].set_title(f"$u={u}$", fontsize=8.4)
        ax[f"{row}0"].set_ylabel(label, fontsize=8.5)
        bar = fig.colorbar(image, ax=[ax[f"{row}{j}"] for j in range(5)], shrink=0.85, pad=0.02, aspect=14)
        bar.ax.tick_params(labelsize=7.0)
    interactions(ax["c"], cut[np.isclose(2 * cut.u % 1, 0)], 0.17)
    ax["c"].axvline(8.0, color=GRAY, ls="--", lw=1.0)
    ax["c"].set(xlim=(-0.4, 10.4), ylim=(-9.2, 5.2), xlabel=r"$u$", ylabel=rf"{U_EFF}\;[t]$")
    ax["c"].set_title(rf"(c) Momentum distribution of {U_EFF}$ ($\lambda=4, \omega=5t$)")
    ax["c"].legend(loc="upper left", fontsize=8.0)
    return fig


def fig7():
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.8), sharex=True)
    for ax, tag, (lam, cut) in zip(axes, "ab", read("fig7_binding", "lambda").items()):
        ax.plot(cut.u, cut.E_bd, color=INK, lw=1.0)
        charge = cut.N_pi > cut.S_pi
        for part, color, label in ((cut[charge], CHARGE, "CDW regime"), (cut[~charge], SPIN, "AFM regime")):
            ax.plot(part.u, part.E_bd, "s", color=color, ms=4.5, label=label)
        ax.axhline(0.0, color=GRAY, ls=":", lw=0.8)
        ax.set(xlim=(-0.2, 10.2), ylabel=r"$E_{\mathrm{bd}}\;[t]$", title=rf"({tag}) $\lambda={lam:g}, \omega=5t$")
    axes[0].legend(loc="lower right", fontsize=8.0)
    axes[1].set_xlabel(r"$u$")
    return fig


def fig8():
    ten_sites = read_data(HERE / "fig2_hh_phase_diagram.csv")
    ten_sites = ten_sites[ten_sites.panel == "bc_cut_w5"]
    fig, ax = plt.subplot_mosaic(
        "ab;cd;ee", figsize=(6.8, 9.2), height_ratios=[1.0, 1.0, 1.55], gridspec_kw=dict(wspace=0.22, hspace=0.30)
    )
    for panel, (lam, cut) in zip("abcd", read("fig5_6_8_17_cuts_w5", "lambda").items()):
        pairs(ax[panel], cut, "P_s", 4.0)
        other = ten_sites[ten_sites["lambda"] == lam]
        ax[panel].plot(other.u, other.P_s, "--", color="#047857", lw=1.1, label="10-site closed-shell")
        ax[panel].set_title(rf"({panel}) $\lambda={lam:g}$")
    ax["a"].set_ylabel(r"$s$-wave pairing $P_s$")
    ax["c"].set_ylabel(r"$s$-wave pairing $P_s$")
    ax["c"].set_xlabel(r"$u$")
    ax["d"].set_xlabel(r"$u$")
    ax["a"].legend(loc="upper right", fontsize=6.8)
    rows = read("fig5_8_map_w5")
    charge, spin = (rows.pivot(index="u", columns="lambda", values=name) / 8 for name in ("N_pi", "S_pi"))
    lam, u = charge.columns, charge.index
    colors = dict(shading="gouraud", cmap="RdBu", vmin=-0.55, vmax=0.85)
    image = ax["e"].pcolormesh(lam, u, charge - spin, **colors)
    ax["e"].contour(lam, u, charge - spin, levels=[0.0], colors=[INK], linewidths=[1.4])
    ax["e"].plot([0, 5], [0, 10], "--", color=INK, lw=1.1, label=r"$u = 2\lambda$ ($\omega\to\infty$)")
    ax["e"].text(1.1, 7.6, "AFM phase", color="white", fontsize=9.5, fontweight="bold")
    ax["e"].text(3.3, 2.2, "CDW phase", color="white", fontsize=9.5, fontweight="bold")
    ax["e"].set(xlim=(0.5, 5.0), ylim=(0.0, 10.0), xlabel=r"$\lambda$", ylabel=r"$u$")
    ax["e"].set_title(r"(e) Phase diagram of 2D Hubbard–Holstein ($\omega=5t$, $8$-site PBC)")
    ax["e"].legend(loc="upper left", fontsize=8.0)
    bar = fig.colorbar(image, ax=ax["e"], pad=0.02, shrink=0.92)
    bar.set_label(r"$[N(\pi,\pi)-S(\pi,\pi)]/N$", fontsize=8.0)
    return fig


def fig9():
    rows, u8 = read("fig9cd_map_w1"), read("fig9ab_freq_u8", "omega")
    fig, ((ax_a, ax_c), (ax_b, ax_d)) = plt.subplots(2, 2, figsize=(8.2, 6.0))
    for (omega, part), size, blue, red in zip(
        u8.items(),
        (3.0, 4.0, 5.0, 6.0, 7.0),
        ("#9EB9D9", "#6E95C2", "#4574AB", "#2B568E", "#193968"),
        ("#D89A9A", "#C46D6D", "#AF4646", "#962929", "#741515"),
    ):
        line = dict(ms=0.8 * size, lw=1.1, label=r"$\omega=t$" if omega == 1 else rf"$\omega={omega:g}t$")
        ax_a.plot(part["lambda"], part.N_pi, "-o", color=blue, **line)
        ax_b.plot(part["lambda"], part.S_pi, "-o", color=red, **line)
    ax_a.set(xlim=(0.3, 5.1), ylim=(-0.2, 7.8), ylabel=N_PI, title=f"(a) {N_PI} at $u=8$")
    ax_b.set(xlim=(0.3, 5.1), ylim=(-0.1, 4.0), xlabel=r"$\lambda$", ylabel=S_PI, title=f"(b) {S_PI} at $u=8$")
    for ax, corner in ((ax_a, "upper left"), (ax_b, "lower left")):
        ax.axvline(4.0, color=GRAY, ls="--", lw=0.9)
        ax.legend(loc=corner, fontsize=7.2)
    order_map(ax_c, rows, "N_pi", rf"(c) {N_PI} ($\omega=t$)")
    order_map(ax_d, rows, "S_pi", rf"(d) {S_PI} ($\omega=t$)")
    ax_d.set_xlabel(r"$\lambda$")
    return fig


def fig10():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
    for ax, tag, (lam, cut) in zip(axes, "ab", read("fig10_doped", "lambda").items()):
        ax.plot(cut.u, cut.N_pi, color=CHARGE, lw=1.5, label=N_PI)
        ax.plot(cut.u, cut.S_pi, color=SPIN, lw=1.5, label=S_PI)
        ax.set(xlim=(0, 10), ylim=(-0.1, 5.8), xlabel=r"$u$")
        ax.set_title(rf"({tag}) $\lambda={lam:g}$ ($10$-site, $2$-hole)")
    axes[0].set_ylabel(f"{N_PI} or {S_PI}")
    axes[1].legend(loc="upper right", fontsize=8.0)
    return fig


def fig11():
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.8, 3.9))
    colors = {0.2: ("0.2t", "#6B4C9A"), 1.0: ("t", "#2F7D57"), 5.0: ("5t", "#5B9BD5")}
    for omega, part in read("fig11_T0_extrap", "omega").items():
        name, color = colors[omega]
        line = dict(color=color, mfc="white", ms=4.5, lw=1.1, label=rf"$\omega={name}$")
        ax_a.plot(part.beta, part.E_per_site, "-o", **line)
        ax_b.plot(part.beta, part.N_pi, "-o", **line)
        ax_a.axhline(part.E_ngsed_8.iloc[0], color=color, ls=":", lw=0.9, alpha=0.8)
    ax_a.plot([], [], ":", color=INK, lw=0.9, label=r"$T=0$ NGSED")
    ax_a.set(xlim=(0, 30), ylim=(-3.2, -0.4), xlabel=r"$\beta\;[t^{-1}]$", ylabel=r"$E/N\;[t]$")
    ax_a.set_title(r"(a) Finite-$T$ FEFVM energy ($4\times 4, \lambda=1$)")
    ax_b.set(xlim=(0, 30), ylim=(0, 16.0), xlabel=r"$\beta\;[t^{-1}]$", ylabel=N_PI)
    ax_b.set_title(rf"(b) Finite-$T$ FEFVM {N_PI} ($4\times 4, \lambda=1$)")
    ax_a.legend(loc="upper right", fontsize=7.6)
    return fig


def fig12():
    rows = read("fig12_adiabatic_gap")
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.plot(rows["lambda"], rows.Delta_4x4, color=INK, lw=1.6, label=r"$4\times 4$ ($\beta=100$)")
    ax.plot(rows["lambda"], rows.Delta_tdl, "--", color=BLUE, lw=1.2, label=r"$64\times 64$ (TDL)")
    ax.set(xlim=(0.0, 1.4), ylim=(0.0, 2.05), xlabel=r"$\lambda$", ylabel=r"$\Delta\;[t]$")
    ax.set_title(r"Adiabatic ($\omega=0$) MFT CDW gap — Eq. (B7)")
    ax.legend(loc="upper left", fontsize=8.2)
    return fig


def fig13():
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.2), sharex=True)
    for (energy, order), tags, (lam, cut) in zip(axes.T, ("ab", "cd"), read("fig13_14_w1", "lambda").items()):
        cold = dict(color="#D97706", mfc="#F59E0B", mec=INK, ms=4.2, lw=1.1)
        energy.plot(cut.u, cut.E_nowarm, "--s", **cold, label="without warm up")
        energy.plot(cut.u, cut.E_warm, "-s", color=INK, ms=4.2, lw=1.2, label="with warm up")
        energy.set(xlim=(-0.2, 10.2), title=rf"({tags[0]}) $\lambda={lam:g}$ ($\omega=t$)")
        for start, style, label in (
            ("nowarm", dict(ls="--", mfc="white", ms=3.8, lw=0.9), "no warm-up"),
            ("warm", dict(ms=4.2, lw=1.3), "warm-up"),
        ):
            order.plot(cut.u, cut[f"N_pi_{start}"], marker="o", color=CHARGE, **style, label=f"{N_PI} {label}")
            order.plot(cut.u, cut[f"S_pi_{start}"], marker="o", color=SPIN, **style, label=f"{S_PI} {label}")
        order.set(ylim=(-0.2, 8.2), xlabel=r"$u$", title=rf"({tags[1]}) $\lambda={lam:g}$")
    axes[0, 0].set_ylabel(r"$E/N\;[t]$")
    axes[0, 0].legend(loc="lower right", fontsize=7.6)
    axes[1, 0].set_ylabel(f"{N_PI} or {S_PI}")
    axes[1, 0].legend(loc="upper right", fontsize=6.6)
    return fig


def fig14():
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    for ax, tag, (lam, cut) in zip(axes, "ab", read("fig13_14_w1", "lambda").items()):
        interactions(ax, cut, 0.22)
        ax.axvline(2.0 * lam, color=GRAY, ls="--", lw=1.0)
        ax.set(xlim=(-0.5, 10.5), ylim=(-9.5, 10.2), xlabel=r"$u$", title=rf"({tag}) $\lambda={lam:g}, \omega=t$")
    axes[0].set_ylabel(rf"{U_EFF}\;[t]$")
    axes[0].legend(loc="lower right", fontsize=7.6)
    return fig


def fig15():
    rows = read("fig3_15_holstein", ["method", "omega"])
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4), sharex=True, sharey=True)
    for ax, tag, (omega, name) in zip(axes.flat, "abcd", ((0.2, "0.2t"), (0.5, "0.5t"), (1.0, "t"), (5.0, "5t"))):
        small, gaussian = rows["ngsed_8", omega], rows["ngs_gs_4x4", omega]
        ax.plot(small["lambda"], small.E_per_site, color=BROWN, lw=1.5, label="NGSED ($8$-site)")
        ax.plot(gaussian["lambda"], gaussian.E_per_site, "s", color="#2C3E7A", ms=4.5, label=r"NGS+GS ($4\times 4$)")
        ax.set(xlim=(0.0, 5.15), ylim=(-11.5, 0.0), title=rf"({tag}) $\omega={name}$")
    axes[0, 0].legend(loc="lower left", fontsize=7.8)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$E/N\;[t]$")
    for ax in axes[1]:
        ax.set_xlabel(r"$\lambda$")
    return fig


def fig16():
    r"""Pairs at the last interaction of every cut with more charge than spin correlations. The average over the
    lattice of the correlations between sites follows from $P_q$, and is the same in all states of the CDW."""
    lattice, shifts = cluster("tilted_8"), list(product(range(-2, 3), repeat=2))
    sites = [int(lattice.translate(shift)[0]) for shift in shifts]
    fig, axes = plt.subplots(2, 4, figsize=(8.6, 4.8), gridspec_kw=dict(wspace=0.28, hspace=0.40))
    for (ax, below), (lam, cut) in zip(axes.T, read("fig5_6_8_17_cuts_w5", "lambda").items()):
        last = cut[cut.N_pi > cut.S_pi].iloc[-1]
        values = last[[f"Ps_q{k}" for k in range(8)]].to_numpy()
        image = brillouin_zone(ax, values, cmap="afmhot_r", vmin=0.0, vmax=0.75)
        ax.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"], fontsize=7.2)
        ax.set_yticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"], fontsize=7.2)
        ax.set_title(rf"$\lambda={lam:g}, u={last.u:g}$", fontsize=8.4)
        ax.set_xlabel(r"$q_x$", fontsize=7.6)
        with jax.enable_x64():
            correlations = np.asarray(lattice.momentum_to_real_matrix(values))[sites, 0].real
        colors = dict(cmap="RdBu_r", vmin=-0.5, vmax=0.5, edgecolors="none")
        dots = below.scatter(*zip(*shifts), c=correlations, s=48, **colors)
        below.set(xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), xticks=[-2, 0, 2], yticks=[-2, 0, 2], aspect="equal")
        below.set_xlabel(r"$\Delta r_x$", fontsize=7.6)
        below.tick_params(labelsize=7.2)
    axes[0, 0].set_ylabel(r"(a) $P_{\mathbf{q}}^{(s)}$ ($q_y$)", fontsize=8.0)
    axes[1, 0].set_ylabel(r"(b) $\Delta r_y$", fontsize=8.0)
    for scale, row in ((image, axes[0]), (dots, axes[1])):
        fig.colorbar(scale, ax=row, pad=0.02, shrink=0.85).ax.tick_params(labelsize=7.0)
    return fig


def fig17():
    fig, axes = plt.subplots(2, 4, figsize=(10.2, 4.9), sharex=True, sharey=True)
    for column, (lam, cut) in enumerate(read("fig5_6_8_17_cuts_w5", "lambda").items()):
        for ax, tag, name in zip(axes[:, column], "ab", ("P_d", "P_sstar")):
            pairs(ax, cut, name, 3.8)
            ax.set_title(rf"({tag}{column + 1}) $\lambda={lam:g}$")
        axes[1, column].set_xlabel(r"$u$")
    axes[0, 0].set_ylabel(r"$d$-wave pairing $P_d$")
    axes[1, 0].set_ylabel(r"ex-$s$-wave pairing $P_{s^*}$")
    return fig


def plot() -> None:
    save_figures({
        "fig2_1910_convergence": fig2,
        "fig3_1910_holstein": fig3,
        "fig4_1910_nqsq_bz": fig4,
        "fig5_1910_phase_full": fig5,
        "fig6_1910_vq_w5": fig6,
        "fig7_1910_binding": fig7,
        "fig8_1910_pairing_phase": fig8,
        "fig9_1910_other_freq": fig9,
        "fig10_1910_doping": fig10,
        "fig11_1910_T0_extrap": fig11,
        "fig12_1910_adiabatic_gap": fig12,
        "fig13_1910_relaxation_w1": fig13,
        "fig14_1910_vq_w1": fig14,
        "fig15_1910_ngs_vs_ngsed": fig15,
        "fig16_1910_fflo_pair": fig16,
        "fig17_1910_d_exs_pairing": fig17,
    })


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=RUNS, plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
