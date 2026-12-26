r"""Tests of the moving polaron beyond the figures of `arXiv:1904.00932` (`reproduce_1904_00932.py`).

(a) Charge of the molecule and position of the phonon against the coupling `g`. The inset shows, for leads of one site,
    how far the energies of the moving polaron and of a Gaussian state without polaron lie above the exact one.
(b, c) Response to a strong pulse for several `g`. The level and the interaction of the molecule grow with `g`, so that
    they are -0.5 and 0.05 after the shifts by the polaron.
(d) The response at `g = 0.9` also for a polaron that stays as in the ground state, and without polaron.

Run from the repository root::

    python benchmarks/parity_impurity/bench_fig7_anderson_holstein.py --workers 4       # all runs
    python benchmarks/parity_impurity/bench_fig7_anderson_holstein.py --stage collect   # runs -> table and figure

`--profile full` takes leads of 80 sites and the time 40, the default 24 sites and the time 20.
"""

import copy
from argparse import ArgumentParser
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reproduce_1904_00932 import ASSETS, HERE, Evolution, GroundState, compute, loaded

from gaussianx import fock, plotting
from gaussianx.experiment import Config, Run, replace, sweep_cli, write_rows
from gaussianx.models import anderson_holstein as ah
from gaussianx.plotting import BLUE, GRAY, INK, RUST, TEAL
from gaussianx.transformations import AndersonPolaron
from gaussianx.vqs import NonGaussian

NAME = "fig7_anderson_holstein"
COLORS = {0.0: GRAY, 0.3: TEAL, 0.6: BLUE, 0.9: RUST, 1.2: INK}


# --- Calculations ---


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class InPolaronFrame:
    """The Hamiltonian for Gaussian states of electrons and phonon in a polaron frame that does not change."""

    hamiltonian: ah.AndersonHolsteinHamiltonian
    polaron: AndersonPolaron
    sector = "bose_fermi"

    def with_bias(self, *mu):
        return copy.replace(self, hamiltonian=self.hamiltonian.with_bias(*mu))

    def energy(self, state):
        return self.hamiltonian.energy(NonGaussian(state, self.polaron))

    def observables(self, state):
        return self.hamiltonian.observables(NonGaussian(state, self.polaron))


def without_polaron(start: GroundState):
    """Hamiltonian, and its lowest product of Gaussian states of electrons and phonon."""
    H, starts = start.model()
    H = InPolaronFrame(H, AndersonPolaron(jnp.zeros(2)))
    return H, start.lowest(H, starts.reference)


class OneSite(Config):
    """Energies for leads of one site, with 16 states of the phonon in the exact solution."""

    g: float

    def compute(self, run: Run) -> tuple[dict[str, Any], None]:
        start = GroundState(sites=1, U=0.05, Gamma=0.0625, g=self.g)
        H, polaron = start.solve()
        space = fock.ProductSpace((fock.FermionFock(4, (1, 1)), fock.BosonFock(1, 16)))
        exact, _ = fock.ground_state(fock.compile_operator(H.laboratory_operator(), space))
        gaussian = without_polaron(start)[1]
        return {"ed_exact": exact, "ed_ngs": polaron.objective, "ed_gaussian": gaussian.objective}, None


class FixedPolaron(Evolution):
    """The same evolution with the polaron of the ground state at all times or, without `polaron`, with none."""

    polaron: bool = True

    def begin(self):
        if self.polaron:
            H, result = self.start.solve()
            return InPolaronFrame(H, result.value.transformation), result.value.reference
        H, result = without_polaron(self.start)
        return H, result.value


# --- Table and figure ---


def responses(panel: str, method: str, config: GroundState | Evolution, root: Path) -> pd.DataFrame:
    """One run in the columns of the table. A current or charge is positive for electrons that move to the right."""
    out = loaded(config, root)
    left, right = np.atleast_2d(out["lead_numbers"]).T
    into_left, into_right = np.atleast_2d(out["currents"]).T
    Q_L, Q_R = left[0] - left, right - right[0]
    table = {"panel": panel, "method": method, "L_lead": out["sites"], "g_over_w": out["g"], "t": out.get("t", np.nan)}
    table |= {name: out[name] for name in ("energy", "n_d", "docc", "x", "p", "n_b")}
    table |= {"I_L": -into_left, "I_R": into_right, "I_avg": 0.5 * (into_right - into_left)}
    table |= {"Q_L": Q_L, "Q_R": Q_R, "Q_avg": 0.5 * (Q_L + Q_R)}
    if method == "moving_ngs":
        table |= dict(zip(("lam_x", "lam_p"), -np.atleast_2d(out["w"]).T, strict=True))
    table |= {"fc_factor": np.exp(-0.5 * out["huang_rhys"]), "N_tot": out["n_d"] + left + right}
    return pd.DataFrame(table)


def files(full: bool) -> dict[str, list[Config]]:
    """Runs of every part of the table."""
    L, time = (80, 40.0) if full else (24, 20.0)
    ground = GroundState(sites=L, U=0.05, Gamma=0.04, folded=False)
    pulse = {"V": 1.6, "time": time, "step": 0.05, "stride": 4}

    def compensated(g: float) -> GroundState:
        return replace(ground, eps_d=-0.5 - 3.0 * g**2, U=0.05 + 2.0 * g**2, Gamma=0.0625, g=g)

    return {
        "eq_junction": [replace(ground, g=g) for g in (0.0, 0.15, 0.3, 0.4, 0.46, 0.5, 0.54, 0.6, 0.72, 0.85)],
        "ed_val": [OneSite(g=g) for g in (0.15, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)],
        "pulse_g_sweep": [Evolution(start=compensated(g), **pulse) for g in COLORS],
        "frame_compare": [FixedPolaron(start=compensated(0.9), polaron=polaron, **pulse) for polaron in (True, False)],
    }


def collect(grid: Mapping[str, list[Config]], root: Path) -> None:
    static, gaussian = grid["frame_compare"]
    parts = [responses("eq_junction", "moving_ngs", run, root) for run in grid["eq_junction"]]
    parts += [responses("pulse_g_sweep", "moving_ngs", run, root) for run in grid["pulse_g_sweep"]]
    parts.append(responses("frame_compare", "static_frame", static, root))
    parts.append(responses("frame_compare", "pure_gaussian", gaussian, root))
    for run in grid["ed_val"]:
        methods = ["ed_exact", "ed_ngs", "ed_gaussian"]
        energies = [Run.of(run, root).metrics[method] for method in methods]
        rows = {"panel": "ed_val", "method": methods, "L_lead": 1, "g_over_w": run.g, "energy": energies}
        parts.append(pd.DataFrame(rows))
    write_rows(HERE / f"{NAME}.csv", pd.concat(parts))


def draw(table: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(10.6, 7.6), layout="constrained")
    axes = fig.subplot_mosaic("ab;ab;ab;cd;cd;CD")
    panels = {name: part for name, part in table.groupby("panel")}
    pulses = {g: part for g, part in panels["pulse_g_sweep"].groupby("g_over_w")}

    ground, ax = panels["eq_junction"], axes["a"]
    ax.plot(ground["g_over_w"], ground["n_d"], "o-", color=BLUE, ms=3.8)
    ax.set(xlabel=r"$g / \omega_b$", ylim=(-0.08, 2.15), title="(a) Ground states")
    ax.set_ylabel("Charge $n_d$", color=BLUE)
    twin = ax.twinx()
    twin.plot(ground["g_over_w"], ground["x"], "s--", color=RUST, ms=3.5, mfc="white")
    twin.set_ylabel(r"Position $\langle x \rangle$", color=RUST)
    twin.spines["right"].set(visible=True, color=RUST)
    small = ax.inset_axes([0.72, 0.5, 0.27, 0.4], facecolor="white")
    energies = panels["ed_val"].pivot(index="g_over_w", columns="method", values="energy")
    for method, label, style in (("ed_gaussian", "no polaron", "x--"), ("ed_ngs", "polaron", "o-")):
        error = (energies[method] - energies["ed_exact"]).loc[0.1:]  # without coupling both are exact
        small.semilogy(error, style, color=GRAY if "--" in style else INK, ms=3.2, lw=1.1, label=label)
    small.set_title(r"$E - E_{\mathrm{exact}}$, one site per lead", fontsize=7, loc="right")
    small.set(yticks=(1e-6, 1e-4, 1e-2))
    small.tick_params(labelsize=6.5)
    small.legend(fontsize=6.5, loc="lower right")

    def change(rows: pd.DataFrame, name: str) -> pd.Series:
        return rows[name] - rows[name].iloc[0]

    ax, twin = axes["b"], axes["b"].twinx()
    for g in (0.3, 0.6, 0.9):
        ax.plot(pulses[g]["t"], change(pulses[g], "n_d"), color=COLORS[g], lw=1.25, label=f"$g = {g}$")
        twin.plot(pulses[g]["t"], change(pulses[g], "x"), "--", color=COLORS[g], lw=1.05)
    # Both axes have their zero at the same height.
    ax.set(ylim=(-0.084, 0.056), ylabel=r"$n_d(t) - n_d(0)$ (solid)", title="(b) Charge and phonon under a pulse")
    twin.set(ylim=(-0.140, 0.140 * 0.056 / 0.084), ylabel=r"$\langle x(t) \rangle - \langle x(0) \rangle$ (dashed)")
    twin.spines["right"].set_visible(True)
    ax.legend(loc="upper right", ncols=3)

    for g, rows in pulses.items():
        style = {"color": COLORS[g], "ls": "-" if g else ":", "lw": 1.2}
        axes["c"].plot(rows["t"], rows["I_avg"], label=f"$g = {g}$", **style)
        axes["C"].plot(rows["t"], change(rows, "n_b"), **style)
    axes["c"].set(ylabel="Current $I$", title="(c) Current and number of phonons")
    axes["C"].set(ylabel="$n_b(t) - n_b(0)$")
    axes["c"].legend(loc="upper right", ncols=2)

    fixed = {method: rows for method, rows in panels["frame_compare"].groupby("method")}
    curves = (
        (pulses[0.0], "$g = 0$", {"color": GRAY, "ls": ":"}),
        (pulses[0.9], "moving polaron", {"color": BLUE}),
        (fixed["static_frame"], "fixed polaron", {"color": RUST, "ls": "--"}),
        (fixed["pure_gaussian"], "no polaron", {"color": INK, "ls": "-."}),
    )
    for rows, label, style in curves:
        axes["d"].plot(rows["t"], rows["Q_avg"], label=label, **style)
    axes["d"].set(ylabel="Charge $Q$", title="(d) Transferred charge and polaron at $g = 0.9$")
    axes["d"].legend(loc="upper right", ncols=2)
    axes["D"].plot(pulses[0.9]["t"], change(pulses[0.9], "lam_x"), color=BLUE, label=r"$\lambda_x$")
    axes["D"].plot(pulses[0.9]["t"], change(pulses[0.9], "lam_p"), "--", color=RUST, label=r"$\lambda_p$")
    axes["D"].set(ylabel=r"$\lambda(t) - \lambda(0)$")
    axes["D"].legend(loc="upper right", ncols=2)

    for name in "bcCdD":
        axes[name].axhline(0.0, color=GRAY, lw=0.6, ls=":")
        axes[name].set(xlim=(0, pulses[0.0]["t"].max()), xlabel="" if name in "cd" else "Time $t$")
    return fig


@plotting.style()
def plot() -> None:
    figure = draw(pd.read_csv(HERE / f"{NAME}.csv"))
    plotting.savefig(figure, HERE / f"{NAME}.pdf", webp=ASSETS / f"repro_{NAME}.webp", close=True)


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--profile", choices=("local", "full"), default="local")
    options, others = parser.parse_known_args()
    grid = files(options.profile == "full")
    sweep_cli(grid, compute, partial(collect, grid), HERE / "runs", plot=plot, argv=others)
