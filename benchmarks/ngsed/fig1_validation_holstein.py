r"""Checks of the variational ground state: exact phonons, convergence, and the Holstein model.

- (a) Energies and pairs at $U = 2$ on the dimer and on $2 \times 2$ sites, also with exact phonons.
- (b) Energy after each of the alternating steps of `1910.01792` at half filling (its Fig. 2 has other starts).
- (c, d) Energy and charge order at $U = 0$ on 8 and 10 sites, from slow to infinitely fast phonons (its Fig. 3).

Writes `fig1_holstein.csv` and `fig1_validation_and_holstein.pdf`. Run from the repository root::

    python benchmarks/ngsed/fig1_validation_holstein.py --workers 4
    python benchmarks/ngsed/fig1_validation_holstein.py --stage collect
"""

from copy import replace
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaussianx import plotting
from gaussianx.experiment import SweepOptions, make_files, read_data, run_cli

from hubbard_holstein import HERE, RUNS, Point, table

TABLE = HERE / "fig1_holstein.csv"
COLUMNS = [
    "panel", "lattice", "N", "u", "omega", "lambda", "iter", "E_per_site", "E_ed_per_site", "dE_iter",
    "N_pi", "N_pi_ed", "S_pi", "P_s", "P_s_ed", "P_d", "P_d_ed",
]  # fmt: skip

EXACT = [
    Point(cluster=cluster, n_up=n, n_dn=n, u=2.0, lam=lam, omega=omega, max_phonons=quanta)
    for cluster, n, omega, quanta, largest in (
        ("dimer_2", 1, 0.5, 32, 3.0),
        ("square_2x2", 2, 0.5, 10, 2.0),
        ("dimer_2", 1, 1.0, 32, 3.0),
        ("square_2x2", 2, 1.0, 10, 3.0),
        ("dimer_2", 1, 5.0, 32, 3.0),
        ("square_2x2", 2, 5.0, 8, 3.0),
    )
    for lam in np.arange(0.0, largest + 0.25, 0.5).tolist()
]
GRID = {
    "exact": EXACT,
    "small": [replace(point, max_phonons=None) for point in EXACT],
    "holstein": [
        Point(u=0.0, lam=lam, omega=omega)
        for omega, lam in product((0.2, 0.5, 1.0, 5.0, None), np.linspace(0.5, 4.5, 17).tolist())
    ],
    "10_sites": [
        Point(cluster="tilted_10", n_up=5, n_dn=5, u=0.0, lam=lam, omega=omega)
        for omega, lam in product((1.0, 5.0), (0.5, 1.5, 2.5, 3.5, 4.5))
    ],
}


def convergence(u: float) -> pd.DataFrame:
    r"""Energies of the alternating steps at $\lambda = 2$, $\omega = 5$, from half the Lang–Firsov displacements."""
    point = Point(u=u, lam=2.0, omega=5.0)
    history = point.solve(init_lam_frac=0.5, max_iter=50, tol=1e-13, accelerate=False).aux["history"]
    energies = np.array(history) / point.lattice.n_sites
    return pd.DataFrame({
        "panel": "b_convergence", "lattice": point.cluster, "N": point.lattice.n_sites, "u": u, "omega": point.omega,
        "lambda": point.lam, "iter": 1 + np.arange(len(energies)), "E_per_site": energies,
        "dE_iter": np.maximum(energies - energies[-1], 1e-15),
    })  # fmt: skip


def validation(runs) -> pd.DataFrame:
    exact, small, holstein, ten_sites = map(table, runs.values())
    small = small.assign(
        panel=small.lattice.map({"dimer_2": "a_ed_dimer", "square_2x2": "a_ed_2x2"}),
        **{"E_ed_per_site": exact.E_per_site, "N_pi_ed": exact.N_pi, "P_s_ed": exact.P_s, "P_d_ed": exact.P_d},
    )
    excess = small.E_per_site - small.E_ed_per_site
    print(f"variational minus exact energy per site: {excess.min():.1e} to {excess.max():.1e}")
    steps = [convergence(u) for u in (0.0, 5.0, 10.0)]
    holstein = holstein.assign(panel="cd_holstein_main", omega=holstein.omega.fillna(np.inf))
    rows = pd.concat([small, *steps, holstein, ten_sites.assign(panel="cd_holstein_10site")])
    return rows.reindex(columns=COLUMNS).astype({"iter": "Int64"})


@plotting.style()
def plot() -> None:
    panels = dict(list(read_data(TABLE).groupby("panel")))
    names = {
        0.2: r"$\omega = 0.2t$", 0.5: r"$\omega = 0.5t$", 1.0: r"$\omega = t$", 5.0: r"$\omega = 5t$",
        np.inf: r"$\omega = \infty$ (attr. Hubbard)",
    }  # fmt: skip
    colors = dict(zip(names, ("#7C3AED", plotting.RUST, "#D97706", plotting.BLUE, plotting.INK)))
    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(2, 2, figsize=(8.2, 6.2))

    for omega, rows in panels["a_ed_2x2"].groupby("omega"):
        ax_a.plot(rows["lambda"], rows.E_per_site, color=colors[omega], label=f"NGSED {names[omega]}")
        open_circles = dict(color=colors[omega], mfc="white", ms=4.2, mew=1.0)
        ax_a.plot(rows["lambda"], rows.E_ed_per_site, "o", **open_circles, label=f"ED {names[omega]}")
    ax_a.set(xlabel=r"$\lambda = g^2 / (t \omega)$", ylabel=r"Ground energy $E / (N t)$")
    ax_a.set_title(r"(a) Exact Fock ED vs. NGSED ($2\times 2$, $u=2$)")
    ax_a.legend(ncol=2, loc="lower left", fontsize=7.0, columnspacing=0.9, handlelength=1.4)
    inset = ax_a.inset_axes([0.55, 0.59, 0.42, 0.36])
    for name, color, marker in (("P_s", plotting.BLUE, "o"), ("P_d", plotting.RUST, "s")):  # of the last, omega = 5
        inset.plot(rows["lambda"], rows[name], color=color, lw=1.0, label=f"${name}$")
        inset.plot(rows["lambda"], rows[f"{name}_ed"], marker, color=color, mfc="white", ms=3.0)
    inset.set_title(r"Dressed pairing ($\omega=5t$)", fontsize=7.0, loc="left", pad=2)
    inset.tick_params(labelsize=6.5)
    inset.set_xlabel(r"$\lambda$", fontsize=6.5, labelpad=1)
    inset.legend(fontsize=6.5, loc="upper left", handlelength=1.1)

    styles = ((plotting.RUST, "o", "(CDW)"), ("#D97706", "s", "(crossover)"), (plotting.BLUE, "^", "(AFM)"))
    for (u, rows), (color, marker, order) in zip(panels["b_convergence"].groupby("u"), styles):
        rows = rows[rows.dE_iter > 1e-14]
        ax_b.semilogy(rows.iter, rows.dE_iter, f"-{marker}", color=color, ms=3.2, label=f"$u = {u:g}$ {order}")
    ax_b.set(xlabel="NGSED outer iteration $k$", ylabel=r"$(E^{(k)} - E^*) / (N t)$", ylim=(1e-13, 1.0))
    ax_b.set_title(r"(b) Monotone convergence ($8$-site tilted, $\lambda=2, \omega=5t$)")
    ax_b.legend(loc="upper right")

    for omega, rows in panels["cd_holstein_main"].groupby("omega", sort=False):
        line = dict(color=colors[omega], ls="--" if np.isinf(omega) else "-", label=names[omega])
        ax_c.plot(rows["lambda"], rows.E_per_site, **line)
        ax_d.plot(rows["lambda"], rows.N_pi / rows.N, **line)
    for (omega, rows), marker in zip(panels["cd_holstein_10site"].groupby("omega"), "os"):
        points = dict(marker=marker, ls="", color=colors[omega], mfc="white", ms=4.3, mew=1.0)
        ax_c.plot(rows["lambda"], rows.E_per_site, **points, label=r"10-site ($\omega=t, 5t$)" if omega == 1 else None)
        ax_d.plot(rows["lambda"], rows.N_pi / rows.N, **points, label=f"10-site ({names[omega]})")
    ax_c.set(xlabel=r"$\lambda = g^2 / (t \omega)$", ylabel=r"Ground energy $E / (N t)$")
    ax_c.set_title(r"(c) Pure Holstein ($u=0$): energy vs. $\lambda$ ($8$- & $10$-site)")
    ax_c.legend(loc="lower left", fontsize=7.2)
    ax_d.set(xlabel=r"$\lambda = g^2 / (t \omega)$", ylabel=r"CDW order parameter $N(\pi,\pi) / N$", ylim=(-0.03, 1.05))
    ax_d.set_title(r"(d) Adiabatic-to-antiadiabatic CDW crossover ($u=0$)")
    ax_d.legend(loc="lower right", fontsize=7.0, ncol=2, columnspacing=0.8)
    plotting.savefig(fig, HERE / "fig1_validation_and_holstein.pdf", close=True)


def main(options: SweepOptions) -> None:
    make_files({TABLE.name: (GRID, validation)}, HERE, options, root=RUNS, plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
