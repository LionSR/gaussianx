r"""Sums of Slater determinants for quantum impurities (`arXiv:2105.01088`) in small systems.

- (a) Anderson model with $U / \Gamma = 5$ on 16 sites. Up to 8 determinants are optimized together
  (`"boutin_bauer"`), or each of them is added with the others fixed (`"greedy_fed"`) before all are optimized
  (`"varpro"`).
- (b) Rényi-2 entropy due to the impurity for $U / \Gamma = 5, 10, 20$ on 16 sites.
- (c) Uniform part of the correlations in the two-channel Kondo model on 16 sites.
- (d) Errors on 6 sites, from exact diagonalization.

Run from the repository root::

    python benchmarks/lcgs_impurity/run_boutin_bauer.py --workers 4
    python benchmarks/lcgs_impurity/run_boutin_bauer.py --stage collect  # tables and figure

`--stage plot` only draws `fig1_boutin_bauer_impurity.pdf` from the tables. With `--cluster` the calculations are those
for `hpc_summary.csv` with 60 and 100 sites.
"""

import sys
from functools import partial
from pathlib import Path
from typing import ClassVar

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from impurity import (
    HERE,
    RUNS,
    Chain,
    Stage,
    channel_correlations,
    compute,
    load,
    open_chain_entropy,
    screening_cloud,
)
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from gaussianx import fock, plotting
from gaussianx.experiment import finished, sweep_cli, write_rows
from gaussianx.minimizers import minimize_gaussian_sum
from gaussianx.observable.spectra import sorensen_filter
from gaussianx.operator import fermion_spin_exchange_word
from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST, TEAL
from gaussianx.vqs import GaussianSum

KONDO = (0.25, 0.5, 0.7, 1.0, 1.5)  # couplings g


class GreedyChain(Chain):
    """Each determinant is added with the others fixed, and then all of them are optimized."""

    strategy: ClassVar[str] = "varpro"

    def grow(self, state: GaussianSum) -> GaussianSum:
        rank = self.stages[-1].rank
        if state.n_branches == rank:
            return state
        return minimize_gaussian_sum(
            self.hamiltonian()[1],
            state,
            strategy="greedy_fed",
            freeze_init=True,
            target_branches=rank,
            max_steps=120,
            tol=1e-10,
            seed=self.seed + rank,
        ).value


def anderson(kind, sites: int, coupling: float, ranks: tuple[int, ...], steps: int, **options) -> Chain:
    stages = tuple(Stage(coupling, rank, steps, variance=True, entropy=True) for rank in ranks)
    return kind("anderson", sites, stages, seed=42, **options)


def kondo(sites: int, coupling: float, rank: int, steps: int) -> Chain:
    return Chain("kondo", sites, (Stage(coupling, rank, steps),), seed=7)


def grid(large: bool) -> dict[str, list[Chain]]:
    """Calculations for every table."""
    if large:
        sums = [anderson(Chain, L, coupling, (1, 2, 4, 8, 16), 300) for L in (60, 100) for coupling in (5.0, 10.0)]
        return {"hpc_summary": [*sums, *(kondo(L, g, 24, 350) for L in (60, 100) for g in KONDO)]}
    ranks = (1, 2, 4, 8)
    sums = [anderson(Chain, 16, coupling, ranks, 200) for coupling in (5.0, 10.0, 20.0)]
    small = [anderson(Chain, 6, 2.0 / 0.36, (1, 2, 4, 8, 12), 260, U=2.0)]  # t' = 0.6
    return {
        "siam_convergence": [sums[0], anderson(GreedyChain, 16, 5.0, ranks, 200)],
        "siam_screening": sums[:1],
        "siam_entropy": sums,
        "two_channel_kondo": [kondo(16, g, 12, 260) for g in KONDO],
        "ed_verification": small + [kondo(6, 0.5, rank, 450) for rank in (2, 4, 8, 12, 16)],
    }


def exact(H) -> tuple[float, np.ndarray]:
    """Lowest energy with three electrons of each spin on 6 sites, and the correlations of the impurity spin."""
    space = fock.FermionFock(12, (3, 3))
    energy, psi = fock.ground_state(fock.compile_operator(H, space))
    C = []
    for site in np.eye(6):
        bond = np.outer(np.eye(6)[0], site)
        word = fermion_spin_exchange_word(jnp.asarray(bond + bond.T))
        C.append(float(fock.expect(fock.compile_operator(word, space), psi).real))
    return float(energy), np.array(C)


def impurity_entropy(S2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Entropy of the first $l = 0, 1, ...$ sites of an open chain, and the entropy due to the impurity (Eq. 29).

    The latter is the uniform part of the entropy of the impurity and $l$ sites of the bath, minus the one of the open
    chain. In Fig. 5 of `reproduce_2105_01088.py` as in the paper's, both systems have $l$ sites, impurity included.
    """
    free = np.append(0.0, open_chain_entropy(len(S2) + 1)[:-1])
    uniform, uniform_free = (sorensen_filter(values[1:], order=1) for values in (S2, free))
    return free, np.append(S2[0], uniform - uniform_free)


def uniform_correlations(C: np.ndarray) -> np.ndarray:
    r"""$K_U(r)$ at $r = 1, 2, ...$ in the two-channel Kondo model, minus the uniform part of $K(r)$ (Eq. 34)."""
    return -sorensen_filter(channel_correlations(C), order=1)


# One function for each table, which has the results of all stages of all chains


def siam_convergence(chains):
    return [
        {
            "method": method,
            "M": state.stage.rank,
            "E_total": state.E,
            "var_total": state.variance,
            "Sigma_end": screening_cloud(state.C)[-1],
            "steps": state.steps,
            "residual": state.residual,
        }
        for method, results in zip(("boutin_bauer", "greedy_fed + varpro"), chains)
        for state in results
    ]


def siam_screening(chains):
    return [
        {"M": state.stage.rank, "x": x, "C": C, "Sigma": Sigma}
        for state in chains[0]
        for x, (C, Sigma) in enumerate(zip(state.C, screening_cloud(state.C)))
    ]


def siam_entropy(chains):
    return [
        {
            "u_over_gamma": state.stage.coupling,
            "M": state.stage.rank,
            "l": l,
            "S2": S2,
            "S2_free": free,
            "S_imp": impurity,
            "residual": state.residual,
        }
        for *_, state in chains
        for l, (S2, free, impurity) in enumerate(zip(state.S2, *impurity_entropy(state.S2)))
    ]


def two_channel_kondo(chains):
    return [
        {
            "g": state.stage.coupling,
            "M": state.stage.rank,
            "r": r,
            "K": K,
            "K_U": K_U,
            "E_total": state.E,
            "charge": 1.0 - 4.0 / 3.0 * state.C[0],  # <(n_0 - 1)^2>
            "residual": state.residual,
        }
        for (state,) in chains
        for r, (K, K_U) in enumerate(zip(channel_correlations(state.C), uniform_correlations(state.C)), start=1)
    ]


def ed_verification(chains):
    rows = []
    for model, results in (("siam", chains[0]), ("2ck", [state for (state,) in chains[1:]])):
        E, C = exact(results[0].chain.hamiltonian()[1])
        for state in results:
            errors = {"error": state.E - E, "max_C_error": np.abs(state.C - C).max()}
            rows.append({"model": model, "M": state.stage.rank, "E_total": state.E, "E_ed": E} | errors)
    return rows


def hpc_summary(chains):
    rows = []
    for state in (state for results in chains for state in results):
        coupling, siam = state.stage.coupling, state.chain.model == "anderson"
        rows.append(
            {
                "model": "siam" if siam else "2ck",
                "size": state.chain.sites,
                "param": f"U/G={coupling}" if siam else f"g={coupling}",
                "M": state.stage.rank,
                "E_total": state.E,
                "var_total": state.variance if siam else None,
                "Sigma_end": screening_cloud(state.C)[-1] if siam else None,
                "K_U_r3": None if siam else uniform_correlations(state.C)[2],
                "S_imp_l1": impurity_entropy(state.S2)[1][1] if siam else None,
                "residual": state.residual,
                "wall_s": state.seconds,
            }
        )
    return rows


TABLES = {
    function.__name__: function
    for function in (siam_convergence, siam_screening, siam_entropy, two_channel_kondo, ed_verification, hpc_summary)
}


def collect(points: dict[str, list[Chain]], root: Path) -> None:
    """Write the tables whose calculations are complete."""
    for name, chains in finished(points, root):
        with jax.enable_x64():
            rows = TABLES[name]([[load(part, root) for part in chain.beginnings] for chain in chains])
        write_rows(HERE / f"{name}.csv", rows)


@plotting.style()
def plot() -> None:
    names = ("siam_convergence", "siam_screening", "siam_entropy", "two_channel_kondo", "ed_verification")
    convergence, screening, entropy, correlations, errors = (pd.read_csv(HERE / f"{name}.csv") for name in names)
    figure, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(2, 2, figsize=(10.4, 7.7))

    lowest = convergence.E_total.min()
    looks = (("Boutin–Bauer", BLUE, "o", "-"), ("Greedy FED + VarPro", RUST, "s", "--"))
    for (label, color, marker, line), (_, part) in zip(looks, convergence.groupby("method", sort=False)):
        style = {"color": color, "marker": marker}
        ax_a.plot(part.M, part.var_total, ls=line, lw=1.45, ms=4.8, label=rf"{label} ($\delta_H^2$)", **style)
        part = part[part.E_total > lowest + 1e-9]
        style |= {"mfc": "white", "alpha": 0.9, "label": rf"{label} ($E_M - E_{{\mathrm{{ref}}}}$)"}
        ax_a.plot(part.M, part.E_total - lowest, ls=":", lw=1.05, ms=4.3, **style)
    ax_a.set_xscale("log", base=2)
    ax_a.set_yscale("log")
    ax_a.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax_a.set_ylim(0.34 * convergence.var_total.min(), 0.35)
    ax_a.set_xlabel(r"Gaussian rank $M$")
    ax_a.set_ylabel(r"Variance $\delta_H^2$ (solid) & $E_M - E_{\mathrm{ref}}$ (dotted)")
    ax_a.set_title(r"(a) SIAM convergence & screening cloud ($L=16,\ U/\Gamma=5$)")
    ax_a.legend(loc="lower left", fontsize=6.9, handlelength=1.6)

    inset = inset_axes(ax_a, width="43%", height="38%", loc="upper right", borderpad=1.0)
    for rank, style in ((1, {"color": GRAY, "ls": "--", "lw": 1.05}), (8, {"color": BLUE, "lw": 1.35})):
        cloud = screening[screening.M == rank]
        inset.plot(cloud.x, cloud.Sigma, label=f"$M={rank}$", **style)
    inset.axhline(0.0, color=INK, ls=":", lw=0.75)
    inset.set_xticks([0, 5, 10, 15])
    inset.set_yticks([0.0, 0.5, 1.0])
    inset.set_xlabel("$x$", fontsize=7, labelpad=1)
    inset.set_ylabel(r"$\Sigma(x)$", fontsize=7, labelpad=1)
    inset.tick_params(labelsize=6.5)
    inset.set_ylim(-0.08, 1.08)
    inset.legend(loc="upper right", fontsize=6.5, handlelength=1.2)

    entropy = entropy[entropy.l > 0]
    for ((coupling, rank), part), color, marker in zip(
        entropy.groupby(["u_over_gamma", "M"]), (BLUE, TEAL, RUST), "os^"
    ):
        label = rf"$U/\Gamma = {coupling:g}$ ($M={rank}$)"
        ax_b.plot(part.l, part.S_imp, color=color, marker=marker, lw=1.4, ms=4.3, label=label)
    ax_b.axhline(np.log(2.0), color=INK, ls="--", lw=1.0, label=r"$\ln 2$ (Kondo singlet)")
    ax_b.axhline(0.0, color=GRAY, ls=":", lw=0.8)
    ax_b.set_xlim(0.7, 14.3)
    ax_b.set_ylim(-0.06, 0.78)
    ax_b.set_xlabel(r"Bath cut length $l$ (sites)")
    ax_b.set_ylabel(r"Impurity Rényi-2 entropy $S_{\mathrm{imp}}(l)$ (nats)")
    ax_b.set_title(r"(b) SIAM impurity Rényi-2 entropy ($L=16,\ U=t=1$)")
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=7.4)

    correlations = correlations[correlations.r >= 3]  # without the strong bond at the impurity
    looks = zip((BLUE, TEAL, GOLD, RUST, PLUM), "osD^v", ("-", "-", "--", "-", "-"))
    for (g, part), (color, marker, line) in zip(correlations.groupby("g"), looks):
        label = f"$g = {g:g}$" + (r" ($\approx g^*$)" if g == 0.7 else "")
        ax_c.plot(part.r, part.K_U, color=color, marker=marker, ls=line, lw=1.45, ms=4.8, label=label)
    ax_c.axhline(0.0, color=INK, ls=":", lw=0.9)
    ax_c.set_yscale("symlog", linthresh=0.01)
    ax_c.axhspan(-0.01, 0.01, color=GRAY, alpha=0.1, zorder=0)
    ax_c.set_ylim(-0.07, 0.36)
    ax_c.set_xticks([3, 4, 5, 6, 7])
    ax_c.set_xlabel("Distance from impurity $r$")
    ax_c.set_ylabel("Uniform spin correlation $K_U(r)$")
    ax_c.set_title(r"(c) 2CK sign reversal across $g^* \approx 0.7$ ($2L=16,\ M=12$)")
    ax_c.legend(loc="upper right", fontsize=7.2, ncol=2, columnspacing=0.8)
    ax_c.annotate("Weak ($g < g^*$): $K_U > 0$", xy=(3.05, 0.085), fontsize=7.2, color=BLUE)
    ax_c.annotate("Strong ($g > g^*$): $K_U < 0$", xy=(3.05, -0.052), fontsize=7.2, color=PLUM)

    looks = {
        "siam": {"color": BLUE, "marker": "o", "label": r"SIAM ($L=6,\ U=2,\ t'=0.6$)"},
        "2ck": {"color": RUST, "marker": "s", "label": r"2CK ($2L=6,\ t=0.5,\ J=1.0$)"},
    }
    for model, style in looks.items():
        part = errors[errors.model == model]
        ax_d.plot(part.M, part.error, lw=1.5, ms=5.0, **style)
    ax_d.set_yscale("log")
    ax_d.set_xticks([1, 2, 4, 8, 12, 16])
    ax_d.set_xlabel("Gaussian rank $M$")
    ax_d.set_ylabel(r"Ground-state energy error $E_M - E_{\mathrm{ED}}$")
    ax_d.set_title(r"(d) Exact Fock-ED verification ($\dim = 400$)")
    ax_d.legend(loc="upper right", fontsize=7.6)

    webp = HERE.parents[1] / "docs/assets/benchmarks/lcgs/repro_fig_boutin_bauer_impurity.webp"
    plotting.savefig(figure, HERE / "fig1_boutin_bauer_impurity.pdf", webp=webp, dpi=200, max_width=1650, close=True)


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if large := "--cluster" in arguments:
        arguments.remove("--cluster")
    points = grid(large)
    sweep_cli(points, compute, partial(collect, points), RUNS, plot=plot, argv=arguments)
