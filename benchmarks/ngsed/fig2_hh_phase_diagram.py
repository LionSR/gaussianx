r"""Phase diagram of the half-filled Hubbard–Holstein model on ten sites, as in Figs. 5, 6, 8 and 9 of `1910.01792`.

- (a) Charge order against antiferromagnetism at $\omega = 5$.
- (b) Both structure factors along cuts at fixed $\lambda$. They cross below $u = 2 \lambda$, where fast phonons would.
- (c) Pair correlations between different sites and excitation gap of the electrons along the cuts at $\lambda \ge 2$.
- (d) Displacements $\lambda_q$ of the phonons and effective interaction at four momenta.

Writes `fig2_hh_phase_diagram.csv` and `fig2_hh_phase_diagram.pdf`. Run from the repository root::

    python benchmarks/ngsed/fig2_hh_phase_diagram.py --workers 8
    python benchmarks/ngsed/fig2_hh_phase_diagram.py --stage collect
"""

from functools import partial
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaussianx import plotting
from gaussianx.experiment import SweepOptions, make_files, read_data, run_cli
from gaussianx.observable.spectra import first_downward_zero

from hubbard_holstein import HERE, RUNS, Point, cluster, table

TABLE = HERE / "fig2_hh_phase_diagram.csv"
MOMENTA = {
    "gamma": ((0.0, 0.0), r"$(0,0)$"),
    "nodal": ((np.pi / 2, np.pi / 2), r"$(\frac{\pi}{2},\frac{\pi}{2})$"),
    "x": ((np.pi, 0.0), r"$(\pi,0)$"),
    "pi": ((np.pi, np.pi), r"$(\pi,\pi)$"),
}  # the cluster has only the first and the last, and the nearest momenta stand for the others
COLUMNS = [
    "panel", "lattice", "N", "omega", "lambda", "u", "E_per_site", "N_pi", "S_pi", "m_z2", "n_d", "P_s",
    "P_s_nonlocal", "P_d", "gap_per_site", *(f"{name}_{q}" for name in ("lam", "Ueff") for q in MOMENTA),
]  # fmt: skip

ten_sites = partial(Point, cluster="tilted_10", n_up=5, n_dn=5)
GRID = {
    "a_map_w5": [
        ten_sites(u=u, lam=lam, omega=5.0)
        for lam, u in product(np.linspace(0.5, 4.5, 13).tolist(), np.linspace(0.0, 10.0, 17).tolist())
    ],
    "bc_cut_w5": [
        ten_sites(u=u, lam=lam, omega=5.0)
        for lam, first, last, n in ((1.0, 0.0, 4.5, 19), (2.0, 0.0, 6.5, 21), (4.0, 1.0, 10.0, 23))
        for u in np.linspace(first, last, n).tolist()
    ],
    "bc_cut_w1": [ten_sites(u=u, lam=2.0, omega=1.0) for u in np.linspace(0.0, 5.5, 21).tolist()],
    "d_momentum": [
        ten_sites(u=u, lam=2.0, omega=omega) for omega, u in ((5.0, 0.0), (5.0, 3.4), (5.0, 6.5), (1.0, 2.0))
    ],
}


def phase_diagram(runs) -> pd.DataFrame:
    rows = pd.concat([table(points).assign(panel=panel) for panel, points in runs.items()])
    rows["P_s_nonlocal"] = rows.P_s - rows.n_d
    for name, (q, _) in MOMENTA.items():
        k = cluster("tilted_10").momentum_index(q)
        rows[f"lam_{name}"], rows[f"Ueff_{name}"] = rows.u_q.str[k], rows.U_eff_q.str[k]
    for (omega, lam), cut in rows[rows.panel.str.startswith("bc_cut")].groupby(["omega", "lambda"]):
        u = first_downward_zero(cut.u, cut.N_pi - cut.S_pi)
        print(f"omega = {omega:g}, lambda = {lam:g}: N(pi, pi) = S(pi, pi) at u = {u:.3f}")
    return rows[COLUMNS]


def right_axis(ax, label: str, **options):
    """Second vertical axis, drawn behind `ax`."""
    right = ax.twinx()
    right.spines["right"].set(visible=True, color=plotting.GRAY, linewidth=0.55)
    right.set_ylabel(label, color=plotting.GRAY, **options)
    right.tick_params(axis="y", labelsize=8, colors=plotting.GRAY)
    ax.set_zorder(right.get_zorder() + 1)
    ax.patch.set_visible(False)
    return right


@plotting.style()
def plot() -> None:
    panels = dict(list(read_data(TABLE).groupby("panel")))
    green, violet = "#047857", "#7C3AED"
    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(2, 2, figsize=(8.6, 6.5))

    charge, spin = (
        panels["a_map_w5"].pivot(index="lambda", columns="u", values=name) / 10 for name in ("N_pi", "S_pi")
    )
    u, lam = charge.columns, charge.index
    image = ax_a.pcolormesh(u, lam, charge - spin, shading="gouraud", **plotting.signed_colors())
    bar = fig.colorbar(image, ax=ax_a, pad=0.02, shrink=0.92)
    bar.set_label(r"$[N(\pi,\pi) - S(\pi,\pi)] / N$", fontsize=8)
    bar.ax.tick_params(labelsize=7.5)
    ax_a.plot(2.0 * lam, lam, "--", color=plotting.INK, lw=1.1, label=r"$u = 2\lambda$ ($\omega\to\infty$)")
    ax_a.contour(u, lam, charge - spin, levels=[0.0], colors=[plotting.INK], linewidths=[1.4])
    ax_a.plot([], [], color=plotting.INK, lw=1.4, label=r"$N(\pi,\pi) = S(\pi,\pi)$")
    larger = np.maximum(charge, spin)  # below 0.16 neither order is developed
    ax_a.contour(u, lam, larger, levels=[0.16], colors=[green], linestyles=[":"], linewidths=[1.15])
    ax_a.plot([], [], ":", color=green, lw=1.15, label="Crossover window")
    ax_a.text(1.3, 3.85, "CDW", color="white", fontsize=9.5, fontweight="bold")
    ax_a.text(7.4, 2.35, "AFM", color=plotting.INK, fontsize=9.5, fontweight="bold")
    ax_a.set(xlim=(u[0], u[-1]), ylim=(lam[0], lam[-1]), xlabel=r"$u = U / t$", ylabel=r"$\lambda = g^2 / (t \omega)$")
    ax_a.set_title(r"(a) Phase diagram ($10$-site PBC, $\omega = 5t$)")
    ax_a.legend(loc="lower right", fontsize=6.9)

    gap = right_axis(ax_c, r"Excitation gap $\Delta E / (N t)$")
    for (panel, lam), color, label in (
        (("bc_cut_w5", 1.0), plotting.BLUE, r"$\lambda=1, \omega=5t$"),
        (("bc_cut_w5", 2.0), green, r"$\lambda=2, \omega=5t$"),
        (("bc_cut_w5", 4.0), plotting.RUST, r"$\lambda=4, \omega=5t$"),
        (("bc_cut_w1", 2.0), violet, r"$\lambda=2, \omega=t$"),
    ):
        cut = panels[panel][panels[panel]["lambda"] == lam]
        x = cut.u - 2.0 * lam
        ax_b.plot(x, cut.N_pi / cut.N, color=color, label=label)
        ax_b.plot(x, cut.S_pi / cut.N, "--", color=color)
        if lam > 1.0:
            ax_c.plot(x, cut.P_s_nonlocal, "-o", color=color, ms=2.6, label=label)
            gap.plot(x, cut.gap_per_site, "--", color=color, lw=1.0, alpha=0.85)
    for ax in (ax_b, ax_c):
        ax.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.9, zorder=1)
        ax.set_xlabel(r"$u - 2\lambda$")
    ax_b.plot([], [], color=plotting.INK, label=r"$N(\pi,\pi)/N$ (solid)")
    ax_b.plot([], [], "--", color=plotting.INK, label=r"$S(\pi,\pi)/N$ (dashed)")
    ax_b.set(xlim=(-4.2, 2.6), ylim=(0.0, 0.92), ylabel="Structure factor $/ N$")
    ax_b.set_title(r"(b) AFM–CDW boundary shifted strictly below $u = 2\lambda$")
    ax_b.legend(loc="upper right", fontsize=6.7)
    box = dict(fontsize=6.5, frameon=True, facecolor="white", edgecolor="none")
    ax_c.plot([], [], "--", color=plotting.INK, lw=1.0, label=r"$\Delta E/(Nt)$ (right)")
    ax_c.set(xlim=(-6.8, 2.6), ylim=(0.015, 0.295), ylabel=r"Non-local dressed pairing $P_s - \langle n_d\rangle$")
    gap.set_ylim(0.0, 0.49)
    ax_c.set_title("(c) Pairing peak & metallic gap in crossover window")
    ax_c.legend(loc="upper left", framealpha=0.96, **box)

    label = r"$\delta U_{\mathrm{eff}}(\mathbf{q}) = U_{\mathrm{eff}}(\mathbf{q}) - (U - 2\lambda t)$"
    interaction = right_axis(ax_d, label, fontsize=7.6)
    for (_, row), color, style, label in zip(
        panels["d_momentum"].iterrows(),
        (plotting.RUST, green, plotting.BLUE, violet),
        ("-o", "-s", "-^", "--d"),
        (r"5t, u=0$ (CDW)", r"5t, u=3.4$ (window)", r"5t, u=6.5$ (AFM)", r"t, u=2.0$ (window)"),
    ):
        lam_q, u_q = (row[[f"{name}_{q}" for q in MOMENTA]].to_numpy(float) for name in ("lam", "Ueff"))
        ax_d.plot(lam_q * np.sqrt(row.omega / row["lambda"]), style, color=color, ms=4.0, label=rf"$\omega={label}")
        interaction.plot(u_q - row.u + 2.0 * row["lambda"], ":", color=color, lw=1.0, alpha=0.8)
    ax_d.plot([], [], ":", color=plotting.INK, lw=1.0, label=r"$\delta U_{\mathrm{eff}}(\mathbf{q})$ (right)")
    ax_d.set_xticks(range(len(MOMENTA)), [name for _, name in MOMENTA.values()])
    ax_d.set_ylim(0.0, 1.08)
    ax_d.set(xlabel=r"Momentum $\mathbf{q}$", ylabel=r"Screening $\lambda_{\mathbf{q}} / (g / \omega)$")
    ax_d.set_title(r"(d) Momentum-resolved screening ($\lambda = 2$)")
    ax_d.legend(loc="lower left", framealpha=0.97, **box)
    plotting.savefig(fig, HERE / "fig2_hh_phase_diagram.pdf", close=True)


def main(options: SweepOptions) -> None:
    make_files({TABLE.name: (GRID, phase_diagram)}, HERE, options, root=RUNS, plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
