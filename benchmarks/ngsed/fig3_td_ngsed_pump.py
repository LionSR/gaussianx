r"""Light pulses on ten sites, compared with Figs. 2 to 5 of `2101.03495`, and two checks of the evolution.

- (a) The pulse of its Fig. 5 at half filling. The inset compares $2 \times 2$ sites with exact phonons for a shorter
  pulse, and its title gives the largest change of the energy after a jump of $U$ from 6 to 8, which should vanish.
- (b, c, d) Charge order, $d$-wave pairs and their correlation length in the doped cluster. The pulses act on the
  solution with charge order at $(\pi, \pi)$, 0.043 per site above the lowest state found, which has no such order.

Writes `fig3_td_ngsed_pump.csv` and `fig3_td_ngsed_pump.pdf`. Run from the repository root::

    python benchmarks/ngsed/fig3_td_ngsed_pump.py --workers 4
    python benchmarks/ngsed/fig3_td_ngsed_pump.py --stage collect
"""

from copy import replace

import jax
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaussianx import plotting
from gaussianx.experiment import Run, SweepOptions, make_files, read_data, run_cli

from hubbard_holstein import HERE, RUNS, Point, Pulse

TABLE = HERE / "fig3_td_ngsed_pump.csv"
COLUMNS = [
    "panel", "lattice", "N", "n_up", "n_dn", "U", "omega", "g", "A0", "Omega", "t", "A_t", "E_per_site", "N_pi",
    "S_pi", "P_s", "P_d", "P_d_bare", "P_d_dq", "xi_d", "n_ph",
]  # fmt: skip

half_filled = Point(cluster="tilted_10", n_up=5, n_dn=5, u=8.0, lam=0.2, omega=5.0)  # g = 1
doped = Point(cluster="tilted_10", n_up=4, n_dn=4, u=2.0, lam=2.6, omega=1.0, start="cdw")
small = Pulse(
    initial=replace(half_filled, cluster="square_2x2", n_up=2, n_dn=2),
    begin=0.0, dt=0.02, steps=250, stride=10, A0=0.4, Omega=5.0, sigma=1.5, center=2.5,
)  # fmt: skip
GRID = {
    "a_fig5_benchmark": [Pulse(initial=half_filled, begin=-7.5, dt=0.02, steps=1250, stride=5, A0=0.4, Omega=5.0)],
    "a_energy_conservation": [
        Pulse(initial=replace(half_filled, u=6.0), u=8.0, begin=0.0, dt=0.008, steps=250, stride=5)
    ],
    "a_2x2_tdngsed": [small],
    "a_2x2_exact": [replace(small, initial=replace(small.initial, max_phonons=4))],
    "bcd_doped": [
        Pulse(initial=doped, begin=-7.5, dt=0.025, steps=1000, stride=5, A0=A0, Omega=Omega)
        for A0, Omega in ((0.2, 4.0), (0.5, 4.0), (0.8, 4.0), (0.5, 2.0), (0.5, 8.0))
    ],
}


def rows(panel: str, run: Run) -> pd.DataFrame:
    """Observables against time. `A_t` is the vector potential along the diagonal of the lattice, and `P_d_dq` the
    correlation of $d$-wave pairs at the smallest nonzero momenta."""
    pulse, data = run.config, run.load_arrays()
    point = pulse.initial
    data["A_t"] = np.sqrt(2.0) * jax.vmap(pulse.field)(data["t"])[:, 0]
    if "P_d_k" in data:
        data["P_d_dq"] = data["P_d_k"][:, list(point.lattice.smallest_q_indices)].mean(axis=1)
    data |= dict(panel=panel, lattice=point.cluster, N=point.lattice.n_sites, n_up=point.n_up, n_dn=point.n_dn)
    data |= pulse.model | dict(A0=pulse.A0, Omega=pulse.Omega)
    return pd.DataFrame({name: data.get(name) for name in COLUMNS})


def pumps(runs) -> pd.DataFrame:
    return pd.concat([rows(panel, run) for panel, pulses in runs.items() for run in pulses])


def frame(ax, t, values, below: float, above: float) -> None:
    """Leave these fractions of the range of `values` free, and shade the envelope of the pulse."""
    low, high = np.min(values), np.max(values)
    low, high = low - below * (high - low), high + above * (high - low)
    envelope = np.exp(-0.5 * (t / 2.5) ** 2)
    ax.fill_between(t, low, low + (high - low) * envelope, color=plotting.GRAY, alpha=0.10, lw=0)
    ax.set(xlim=(t.iloc[0], t.iloc[-1]), ylim=(low, high), xlabel=r"Time $t \, [t_h^{-1}]$")


@plotting.style()
def plot() -> None:
    panels = dict(list(read_data(TABLE).groupby("panel")))
    green, box = "#047857", dict(frameon=True, facecolor="white", edgecolor="none")
    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(2, 2, figsize=(8.6, 6.4))

    run, start = panels["a_fig5_benchmark"], panels["a_fig5_benchmark"].iloc[0]
    changes = run[["S_pi", "P_d", "P_s"]] - start[["S_pi", "P_d", "P_s"]]
    frame(ax_a, run.t, changes, 0.19, 0.38)
    for name, color, style, label in (
        ("S_pi", plotting.BLUE, "-", rf"$\Delta S(\pi,\pi)$ ($S_0={start.S_pi:.2f}$)"),
        ("P_d", plotting.RUST, "-", rf"$\Delta P^{{(d)}}$ ($P^{{(d)}}_0={start.P_d:.3f}$)"),
        ("P_s", green, "--", rf"$\Delta P^{{(s)}}$ ($P^{{(s)}}_0={start.P_s:.3f}$)"),
    ):
        ax_a.plot(run.t, changes[name], style, color=color, label=label)
    ax_a.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
    ax_a.set_ylabel(r"Change from equilibrium $\Delta O(t)$")
    ax_a.set_title(r"(a) 2101.03495 Fig. 5 ($10$-site, $U=8, \omega_0=5, g=1$)")
    ax_a.legend(loc="upper right", fontsize=6.7, framealpha=0.92, **box)
    inset = ax_a.inset_axes([0.51, 0.08, 0.46, 0.29])
    state, exact = panels["a_2x2_tdngsed"], panels["a_2x2_exact"][::2]
    inset.plot(state.t, state.S_pi, color=plotting.BLUE, lw=1.0, label="TD-NGSED")
    inset.plot(exact.t, exact.S_pi, "o", color=plotting.RUST, mfc="white", ms=2.8, mew=0.8, label="Fock ED")
    energies = panels["a_energy_conservation"].E_per_site
    digits, power = f"{np.abs(energies - energies.iloc[0]).max():.1e}".split("e")
    drift = rf"$\Delta E_{{A=0}}/N={digits}\!\times\!10^{{{int(power)}}}$"
    inset.set_title(rf"$2\times 2\ S(\pi,\pi)$ ({drift})", fontsize=5.9, loc="left", pad=2)
    inset.tick_params(labelsize=6.1)
    inset.set_xlabel("$t$", fontsize=6.1, labelpad=1)
    inset.legend(fontsize=5.9, loc="lower left", handlelength=1.0, framealpha=0.90, **box)

    runs = dict(list(panels["bcd_doped"].groupby(["A0", "Omega"])))
    middle = runs[0.5, 4.0]
    styles = {
        (0.2, 4.0): (plotting.GRAY, "-"), (0.5, 4.0): (plotting.RUST, "-"), (0.8, 4.0): (plotting.INK, "-"),
        (0.5, 2.0): (plotting.BLUE, "--"), (0.5, 8.0): (green, ":"),
    }  # fmt: skip
    for ax, name in ((ax_b, "N_pi"), (ax_c, "P_d"), (ax_d, "xi_d")):
        for (A0, Omega), (color, style) in styles.items():
            run = runs[A0, Omega]
            ax.plot(run.t, run[name], style, color=color, label=rf"$A_0={A0}, \Omega={Omega:g}t$")
    label = r"Bare $P^{(d)}$ ($A_0=0.5, \Omega=4t$)"
    ax_c.plot(middle.t, middle.P_d_bare, "-.", color=plotting.RUST, alpha=0.65, lw=0.95, label=label)
    frame(ax_b, middle.t, panels["bcd_doped"].N_pi, 0.08, 0.08)
    frame(ax_c, middle.t, [*panels["bcd_doped"].P_d, *middle.P_d_bare], 0.12, 0.12)
    frame(ax_d, middle.t, panels["bcd_doped"].xi_d, 0.42, 0.12)
    ax_b.set_ylabel(r"CDW structure factor $N(\pi,\pi)(t)$")
    ax_b.set_title(r"(b) Light-induced CDW melting (doped $10$-site, $\omega_0=t$)")
    ax_b.legend(loc="lower left", fontsize=6.9, framealpha=0.92, **box)
    ax_c.set_ylabel(r"Dressed $d$-wave pairing $P^{(d)}(t)$")
    ax_c.set_title(r"(c) Resonant enhancement of $P^{(d)}(t)$ ($U=2t, \lambda=2.6$)")
    ax_c.legend(loc="upper left", fontsize=6.5, framealpha=0.92, **box)
    ax_d.set_ylabel(r"Pairing correlation length $\xi_d(t)$")
    ax_d.set_title("(d) Coherence suppression: fluctuating $d$-wave pairs")
    ax_d.legend(loc="lower right", fontsize=6.5, framealpha=0.92, **box)
    inset = ax_d.inset_axes([0.08, 0.09, 0.38, 0.30])
    for name, color, style, label in (
        ("P_d", plotting.RUST, "-", r"$P^{(d)}(0)/P_0$"),
        ("P_d_dq", plotting.BLUE, "--", r"$P^{(d)}(\delta\mathbf{k})/P_{\delta\mathbf{k},0}$"),
    ):
        inset.plot(middle.t, middle[name] / middle[name].iloc[0], style, color=color, lw=1.0, label=label)
    inset.tick_params(labelsize=6.1)
    inset.legend(fontsize=5.8, loc="upper left", handlelength=1.0)
    plotting.savefig(fig, HERE / "fig3_td_ngsed_pump.pdf", close=True)


def main(options: SweepOptions) -> None:
    make_files({TABLE.name: (GRID, pumps)}, HERE, options, root=RUNS, plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
