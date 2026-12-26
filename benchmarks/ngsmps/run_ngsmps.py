r"""Half-filled open two-leg ladders of the Hubbard–Holstein model with matrix-product states for the electrons.

The phonons follow the electrons as in `gaussianx.models.ngsed.solve_ngsmps_realspace_ground` (`arXiv:2607.08176`),
here for $U = 3t$, $\omega_0 = 2t$ and $\lambda = g^2 / (t \omega_0)$. The script writes

- `exact_check_2x4.csv`: $2 \times 4$ sites, where the electrons are also solved exactly (4,900 states);
- `cylinder_2x6_crossover.csv`: $2 \times 6$ sites (853,776 states) from antiferromagnetic to charge order;
- `bond_convergence_2x6.csv`: both sides of this crossover against the bond dimension, and with the Lang–Firsov
  values of the phonon parameters, $W_x = g / \omega_0$ without squeezing;
- `fig1_ngsmps_cylinder.pdf`.

Run from the repository root::

    python benchmarks/ngsmps/run_ngsmps.py --stage run --workers 8
    python benchmarks/ngsmps/run_ngsmps.py --stage collect  # tables and figure; --stage plot draws only the figure
"""

from collections.abc import Callable, Sequence
from copy import replace
from math import sqrt
from pathlib import Path
from time import perf_counter
from typing import Literal

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaussianx.ed import QuSpinEDBackend
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, records, run_cli
from gaussianx.lattice import rectangular_hopping
from gaussianx.models.ngsed import RealSpaceNGSState, phonon_number, solve_ngsmps_realspace_ground
from gaussianx.observable.pairing import dressed_pair_correlations
from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST, TEAL, savefig, style
from gaussianx.results import SolveResult
from gaussianx.tn import QuimbMPSBackend, QuimbMPSConfig, snake_order_2d
from gaussianx.transformations import WeylLangFirsov
from gaussianx.vqs import BosonGaussian, EffectiveHubbardHamiltonian

HERE = Path(__file__).resolve().parent


def with_each_solver(task: Config, n_sites: int, n: int, config: QuimbMPSConfig) -> dict[str, float]:
    """Observables with matrix-product states and, on eight sites, also with exact electrons (names with `_ed`).

    There are `n` electrons of each spin. `task.solve(backend, tol)` returns the state, and
    `task.measure(state, backend)` its observables.
    """
    solvers = {"": (QuimbMPSBackend(n_sites, n, n, config=config), 1e-8 if n_sites == 8 else 1e-6)}
    if n_sites == 8:
        solvers["_ed"] = QuSpinEDBackend(n_sites, n, n), 1e-10
    row = {}
    for suffix, (backend, tol) in solvers.items():
        start = perf_counter()
        result = task.solve(backend, tol).checked()
        values = task.measure(result.value, backend) | {"iters": result.steps}
        if not suffix:
            values["number_var"] = sum(backend.number_variance(result.value.matter_state))
        values["wall_s"] = perf_counter() - start
        row |= {name + suffix: float(value) for name, value in values.items()}
    return row


class Ladder(Config):
    """Half-filled open ladder with `Lx` rungs and bond dimension `max_bond`."""

    Lx: int
    lam: float
    max_bond: int
    U: float = 3.0
    omega: float = 2.0
    ansatz: Literal["ngsmps", "full_lf"] = "ngsmps"

    @property
    def slug(self) -> str:
        return f"{self.ansatz}-2x{self.Lx}-U{self.U:g}-omega{self.omega:g}-lam{self.lam:.2f}-chi{self.max_bond}"

    def compute(self, run: Run) -> dict[str, float]:
        config = QuimbMPSConfig(max_bond=self.max_bond, site_order=snake_order_2d(self.Lx, 2))
        return with_each_solver(self, 2 * self.Lx, self.Lx, config)

    def solve(self, backend, tol: float) -> SolveResult:
        """State of lowest energy, or for `full_lf` the ground state of the electrons in the Lang–Firsov frame."""
        hopping, g = rectangular_hopping((self.Lx, 2)), sqrt(self.lam * self.omega)
        if self.ansatz == "ngsmps":
            return solve_ngsmps_realspace_ground(hopping, self.U, g, self.omega, backend, tol=tol)
        one = jnp.eye(2 * self.Lx)
        K, B = self.omega * one, g * one
        weyl = WeylLangFirsov(B / self.omega, 0.0 * one)
        bosons = BosonGaussian(jnp.zeros(4 * self.Lx), jnp.eye(4 * self.Lx))
        H = EffectiveHubbardHamiltonian.from_weyl(weyl, bosons.Delta_R, bosons.Gamma_b, hopping, K, K, B, U=self.U)
        electrons, moments = backend.solve_ground(replace(H, peierls_omega=None), tol=tol)
        energy = float(moments.energy)
        return SolveResult(RealSpaceNGSState(electrons, weyl, bosons, moments, energy), 0.0, 1, True, energy)

    def measure(self, state: RealSpaceNGSState, backend) -> dict[str, float]:
        r"""Energy, staggered structure factors of charge and spin ($n_\uparrow - n_\downarrow$), pairs and phonons.

        `P_s` is the structure factor of on-site pairs at $q = 0$ and `t_eff_ratio` the mean reduction of the hopping.
        The `w_*_ratio` are the mean diagonal of $W_x$ in units of $g / \omega_0$ on all sites, on the two end rungs
        and on the other rungs, and `s_mean` is the mean variance of the phonon momenta.
        """
        N, moments = 2 * self.Lx, state.moments
        x, y = np.indices((self.Lx, 2)).reshape(2, -1)
        stagger, ends = (-1.0) ** (x + y), (x == 0) | (x == self.Lx - 1)
        dressing = np.real(state.weyl.hopping_dressing(state.bosons.Delta_R, state.bosons.Gamma_b))
        bonds = np.nonzero(np.triu(rectangular_hopping((self.Lx, 2))))
        displacement = np.diag(state.weyl.W_x) * sqrt(self.omega / self.lam) if self.lam > 0.0 else np.zeros(N)
        pairs = dressed_pair_correlations(state.weyl, state.bosons, backend.pair_correlations(state.matter_state))
        return {
            "E_per_site": state.energy / N,
            "N_pi": stagger @ moments.density_density @ stagger / N,
            "S_pi": stagger @ moments.spin_spin @ stagger / N,
            "n_d": moments.double_occ,
            "P_s": jnp.sum(pairs.P_s_ij).real / N,
            "m_z2": jnp.mean(moments.density) - 2.0 * moments.double_occ,
            "n_ph": phonon_number(state.weyl, state.bosons, moments) / N,
            "t_eff_ratio": np.mean(dressing[bonds]),
            "w_loc_ratio": np.mean(displacement),
            "w_edge_ratio": np.mean(displacement[ends]),
            "w_bulk_ratio": np.mean(displacement[~ends]),
            "s_mean": jnp.mean(jnp.diag(state.bosons.Gamma_b)[N:]),
        }


def table(*columns: str) -> Callable[[Sequence[Run]], pd.DataFrame]:
    """The function that puts these settings and observables of the runs into a table."""
    return lambda runs: pd.DataFrame(records(runs))[list(columns)]


def exact_check(runs: Sequence[Run]) -> pd.DataFrame:
    rows = pd.DataFrame(records(runs))
    of_both = [name.removesuffix("_ed") for name in rows if name.endswith("_ed")]
    rows = rows.rename(columns={name: f"{name}_mps" for name in of_both})
    error = abs(rows["E_per_site_mps"] - rows["E_per_site_ed"])
    return rows.assign(abs_dE=8 * error, abs_dE_per_site=error)[[
        "lam", "U", "omega", "max_bond", "E_per_site_ed", "E_per_site_mps", "abs_dE", "abs_dE_per_site", "number_var",
        "N_pi_ed", "N_pi_mps", "S_pi_ed", "S_pi_mps", "n_d_ed", "n_d_mps",
        "n_ph_mps", "w_loc_ratio_mps", "t_eff_ratio_mps", "wall_s_ed", "wall_s_mps",
    ]]


FILES = {
    "exact_check_2x4.csv": (
        [Ladder(Lx=4, lam=lam, max_bond=192) for lam in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4)],
        exact_check,
    ),
    "cylinder_2x6_crossover.csv": (
        [Ladder(Lx=6, lam=lam, max_bond=64) for lam in (0.0, 0.4, 0.8, 1.2, 1.6, 1.9, 2.1, 2.4, 2.8)],
        table(
            "lam", "U", "omega", "max_bond", "E_per_site", "N_pi", "S_pi", "n_d", "m_z2", "n_ph", "t_eff_ratio",
            "w_loc_ratio", "w_edge_ratio", "w_bulk_ratio", "s_mean", "number_var", "iters", "wall_s",
        ),
    ),
    "bond_convergence_2x6.csv": (
        [
            Ladder(Lx=6, lam=lam, max_bond=max_bond, ansatz=ansatz)
            for ansatz, bonds in (("full_lf", (96,)), ("ngsmps", (16, 24, 32, 48, 64, 96)))
            for lam in (0.8, 2.4)
            for max_bond in bonds
        ],
        table(
            "ansatz", "lam", "max_bond", "E_per_site", "N_pi", "S_pi", "n_d", "n_ph", "w_loc_ratio", "number_var",
            "wall_s",
        ),
    ),
}


def plot() -> None:
    """Draw `fig1_ngsmps_cylinder.pdf` from the three tables."""
    exact, crossover, convergence = (read_data(HERE / name) for name in FILES)

    def right_axis(ax, x, y, color, marker, label, name, limits):
        right = ax.twinx()
        right.spines["top"].set_visible(False)
        right.spines["right"].set(visible=True, color=color)
        (curve,) = right.plot(x, y, ":", marker=marker, color=color, ms=3.6, lw=1.1, label=label)
        right.set_ylabel(name, color=color)
        right.tick_params(axis="y", colors=color, labelsize=8)
        right.set_ylim(*limits)
        return curve

    with style():
        fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.8, 5.9))
        coupling = r"$\lambda = g^2 / (t \omega_0)$"

        a.plot(exact.lam, exact.E_per_site_ed, "-", color=INK, lw=1.3, label=r"Exact NGSED ($D = 4{,}900$)")
        points = dict(ms=4.8, mfc="white", mew=1.2, label=r"NGSMPS ($\chi = 192$)")
        a.plot(exact.lam, exact.E_per_site_mps, "o", color=BLUE, **points)
        a.set(xlabel=coupling, ylabel=r"$E / N$ ($t$)")
        a.set_title(r"(a) $2\times 4$ exact cross-check ($U=3t,\ \omega_0=2t$)")
        a.legend(loc="lower left")
        inset = a.inset_axes([0.57, 0.56, 0.40, 0.39])
        inset.set_facecolor("white")
        inset.semilogy(exact.lam, exact.abs_dE_per_site.clip(1e-13), "s-", color=RUST, ms=3.0, lw=1.0)
        inset.set_ylabel(r"$|\Delta E|/N$", fontsize=7, labelpad=1.5)
        inset.set_xlabel(r"$\lambda$", fontsize=7, labelpad=1.0)
        inset.tick_params(labelsize=6.5)
        inset.set(ylim=(1e-13, 1e-6), yticks=[1e-12, 1e-9, 1e-6])

        lam = crossover.lam
        right = r"$n_d$ (right axis)", r"Double occupancy $n_d$", (0.0, 0.55)
        curves = [
            b.axvline(1.5, color=GRAY, ls="--", lw=0.9, label=r"$\lambda = U/(2t) = 1.5$"),
            *b.plot(lam, crossover.N_pi, "o-", color=RUST, ms=4.0, label=r"$N(\pi,\pi)$ (CDW)"),
            *b.plot(lam, crossover.S_pi, "s-", color=BLUE, ms=3.8, label=r"$S(\pi,\pi)$ (AFM)"),
            right_axis(b, lam, crossover.n_d, TEAL, "^", *right),
        ]
        b.set(xlabel=coupling, ylabel="Staggered structure factor")
        b.set_title(r"(b) $2\times 6$ cylinder crossover ($N=12,\ D=8.5\times 10^5$)")
        b.legend(handles=curves, loc="upper left", fontsize=7.4)

        c.axvline(1.5, color=GRAY, ls="--", lw=0.9)
        coupled = crossover[lam > 0.0]
        curves = [
            c.plot(rows.lam, rows[name], line, color=color, ms=size, label=label)[0]
            for name, rows, line, color, size, label in (
                ("w_bulk_ratio", coupled, "o-", BLUE, 3.8, r"$\langle W_{ii}\rangle_{\mathrm{bulk}} / (g/\omega_0)$"),
                ("w_edge_ratio", coupled, "d--", PLUM, 3.6, r"$\langle W_{ii}\rangle_{\mathrm{edge}} / (g/\omega_0)$"),
                ("t_eff_ratio", crossover, "s-", RUST, 3.6, r"$\langle t_{\mathrm{eff}}\rangle / t$"),
            )
        ]
        right = r"$n_{\mathrm{ph}}$ (right axis)", r"Phonon density $n_{\mathrm{ph}}$", (-0.1, 3.0)
        curves.append(right_axis(c, lam, crossover.n_ph, GOLD, "v", *right))
        c.set(xlabel=coupling, ylabel="Dressing / renormalization ratio")
        c.set_title(r"(c) Real-space polaron cloud & bandwidth ($2\times 6$)")
        c.set(ylim=(-0.04, 1.24), yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        opaque = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
        c.legend(handles=curves, loc="upper left", ncol=2, fontsize=6.9, columnspacing=0.9, **opaque)

        for value, color, marker, order in ((0.8, BLUE, "o", "AFM"), (2.4, RUST, "s", "CDW")):
            energies = convergence[convergence.lam == value].set_index(["ansatz", "max_bond"]).E_per_site
            E, name = energies["ngsmps"] - energies["ngsmps", 96], rf"($\lambda = {value}$)"
            d.semilogy(E.iloc[:-1], f"{marker}-", color=color, ms=4.2, label=f"NGSMPS {order} {name}")
            gap = energies["full_lf", 96] - energies["ngsmps", 96]
            d.axhline(gap, color=color, ls=":", lw=1.1, label=f"Static LF gap {name}")
        d.set(xlabel=r"MPS bond dimension $\chi$", ylabel=r"$(E(\chi) - E(\chi_{\max})) / N$ ($t$)", ylim=(4e-7, 40.0))
        d.set_title(r"(d) $2\times 6$ bond-dimension convergence ($\chi_{\max}=96$)")
        d.legend(loc="upper center", ncol=2, fontsize=6.9, columnspacing=0.9)

        savefig(fig, HERE / "fig1_ngsmps_cylinder.pdf")
        plt.close(fig)


def main(options: SweepOptions) -> None:
    make_files(FILES, HERE, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
