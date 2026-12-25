r"""Figures 1–7 of S. Boutin and B. Bauer, `arXiv:2105.01088`, Phys. Rev. Research 3, 033188 (2021).

- Figs. 1–3: Anderson model with $U / \Gamma = 5$. Energy, variance and correlations of sums of up to 16 Slater
  determinants, and matrix-product states for comparison (`gaussianx.tn`, `[tn]` extra).
- Fig. 4: correlations of the impurity spin for $U / \Gamma = 1, ..., 10$.
- Fig. 5: Rényi-2 entropy for $U / \Gamma = 1, ..., 12$.
- Figs. 6 and 7: correlations in the symmetric two-channel Kondo model.

The systems have 32 to 80 sites. With `--cluster` they have the sizes of the paper, except for 200 instead of 400 sites
in the two-channel model and a bond dimension of at most 128 instead of 3000.

Run from the repository root::

    python benchmarks/lcgs_impurity/reproduce_2105_01088.py --workers 4
    python benchmarks/lcgs_impurity/reproduce_2105_01088.py --stage collect  # `data_2105/` and the figures

`--figures` selects the calculations for some files of `data_2105/`, for example `--cluster --figures figs123_L500`.
`--seed-shift 3` repeats those of Figs. 1–3 with other random rotations, for `figs123_L40_seed3.nc`. `--stage plot`
only draws the figures (`figures_2105.py`).
"""

import json
from argparse import ArgumentParser
from collections.abc import Iterable
from copy import replace
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import figures_2105
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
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

from gaussianx import plotting, solvers, tn
from gaussianx.experiment import Config, Run, finished, read_arrays, sweep_cli, write_arrays
from gaussianx.models import lcgs_impurity
from gaussianx.observable.spectra import first_downward_zero, sorensen_filter
from gaussianx.operator import contraction, fermion_density_density_word, fermion_quadratic_word
from gaussianx.vqs import GaussianSum, SlaterKet, SpinSlater

DATA = HERE / "data_2105"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "boutin_bauer_2021_impurity"

# Figures on the benchmark page, and the files of `data_2105/` that they show
FIGURES = {
    "fig1_2105_convergence": ["figs123_L500"],
    "fig2_2105_benchmark": ["figs123_L500"],
    "fig3_2105_spinspin": ["figs123_L500"],
    "fig4_2105_k1_collapse": ["fig4_L60_W20_R10", "fig5_L40_R8"],
    "fig5_2105_entropy": ["fig5_L40_R8"],
    "fig6_2105_2ck_ku": ["figs67_2L32_R14"],
    "fig7_2105_2ck_xi": ["figs67_2L32_R14"],
}


class Dmrg(Config):
    r"""Matrix-product states of the Anderson model with $U / \Gamma = 5$ for increasing bond dimensions.

    The spins are unfolded: the chain begins and ends with the last site of the bath, for spin down and for spin up, and
    the impurity is in the middle. Each bond dimension starts from the state of the one before.
    """

    sites: int
    bonds: tuple[int, ...]
    tol: float

    def compute(self, root: Path) -> tuple[dict, dict]:
        L = self.sites
        hopping, U = lcgs_impurity.siam_chain(L, 1.0, 5.0)
        repulsion = np.zeros((2 * L, 2 * L))
        repulsion[0, L] = repulsion[L, 0] = U[0]
        H = fermion_quadratic_word(jnp.asarray(np.kron(np.eye(2), hopping)))
        H += fermion_density_density_word(jnp.asarray(repulsion))
        mpo = tn.build_mpo(H, [tn.SpinlessFermionSite()] * (2 * L), site_order=[*range(L)[::-1], *range(L, 2 * L)])
        psi, results = tn.random_mps([2] * (2 * L), bond_dim=8, seed=123), []
        for bond in self.bonds:
            begin = perf_counter()
            result = tn.solve_dmrg2(mpo, max_bond=bond, cutoffs=1e-14, tol=self.tol, p0=psi, max_sweeps=20)
            psi = result.value
            C = unfolded_correlations(psi)
            results.append((result.objective, perf_counter() - begin, psi.max_bond(), result.converged, C))
        arrays = dict(zip(("E", "wall", "max_bond", "converged", "C"), map(np.array, zip(*results))))
        return {"seconds": arrays["wall"].sum()}, arrays


def unfolded_correlations(psi) -> np.ndarray:
    r"""$\langle \mathbf{S}_0 \cdot \mathbf{S}_r \rangle$ for a real matrix-product state in the order of `Dmrg`."""
    site = tn.SpinlessFermionSite()
    n, sign, create, annihilate = (np.asarray(site.op(name)).real for name in ("n", "F", "c_dag", "c"))
    tensors = tn.extract_mps_arrays(psi, normalize=True)
    L = len(tensors) // 2

    def environments(tensors, far, near):
        """One spin, read from the end of the bath to the impurity: 1, n_0, and for r = 1, 2, ... n_r, n_r n_0, hop."""
        T = tn.MPSTransfer(tensors)
        density = hop = np.empty((0, *T.left[0].shape))
        for k in range(L - 1):
            density = np.concatenate([T.step_left(density, k), T.step_left(T.left[k], k, n)[None]])
            hop = np.concatenate([T.step_left(hop, k, sign), T.step_left(T.left[k], k, far)[None]])
        pairs = [T.step_left(E, L - 1, op)[::-1] for E, op in ((density, None), (density, n), (hop, near))]
        return T.left[L], T.step_left(T.left[L - 1], L - 1, n), *pairs

    def join(a, b):
        return np.sum(a * b, axis=(-2, -1))

    down = environments(tensors, create, annihilate)
    up = environments([tensor.transpose(2, 1, 0) for tensor in tensors[::-1]], annihilate, create)
    one, n_0, n_r, n_r_n_0, hop = zip(down, up)
    same = join(n_r_n_0[0], one[1]) + join(one[0], n_r_n_0[1])
    opposite = join(n_r[0], n_0[1]) + join(n_0[0], n_r[1])
    on_site = 0.75 * (join(n_0[0], one[1]) + join(one[0], n_0[1]) - 2.0 * join(n_0[0], n_0[1]))
    return np.array([on_site, *(0.25 * (same - opposite) - join(*hop))])


def follow(chain: Chain, couplings: Iterable[float], steps: int, **options) -> Chain:
    """Continue `chain` with `steps` steps at each of the `couplings`."""
    rank = chain.stages[-1].rank
    return replace(chain, stages=(*chain.stages, *(Stage(coupling, rank, steps, **options) for coupling in couplings)))


def growth(coupling: float, rank: int, steps: int) -> tuple[Stage, ...]:
    """Stages with 1, 2, 4, 6, ... determinants, and the last one with `rank` determinants and `steps` steps."""
    return *(Stage(coupling, number, 70) for number in (1, *range(2, rank, 2))), Stage(coupling, rank, steps)


def grid(published: bool, seed_shift: int = 0) -> dict[str, list[Config]]:
    """Calculations for every file in `data_2105/`.

    Those at several couplings consist of two chains. The first one goes to smaller couplings, the second one to larger
    ones, and both start from the same state (parallel processes may both compute it).
    """
    L, budgets = (500, (50, 75, 100, 150, 200, 250)) if published else (40, (10, 20, 35, 50, 75, 100))
    dmrg = Dmrg(L, (32, 48, 64, 96, 128), 1e-9) if published else Dmrg(L, (8, 12, 16, 20, 24, 28, 32, 64), 1e-10)
    sums = []
    for i, steps in enumerate(budgets):
        stages = (Stage(5.0, 1, 200, variance=True), *(Stage(5.0, rank, steps, variance=True) for rank in range(2, 17)))
        # as in the paper, all determinants after the second one are rotated ones
        sums.append(Chain("anderson", L, stages, seed=100 + 37 * ((i + seed_shift) % 6), pairs=False))
    if seed_shift:
        return {f"figs123_L{L}_seed{seed_shift}": [*sums, dmrg]}
    points = {f"figs123_L{L}": [*sums, dmrg]}

    L, rank, steps = (1000, 14, 200) if published else (60, 10, 120)
    start = Chain("anderson", L + 20, growth(5.0, rank, 140), seed=42, wilson=20)
    smaller, larger = (4.0, 3.0, 2.0, 1.0), (5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
    points[f"fig4_L{L}_W20_R{rank}"] = [follow(start, smaller, steps), follow(start, larger, steps)]

    L, rank, steps = (400, 8, 200) if published else (40, 8, 110)
    start = Chain("anderson", L, growth(6.0, rank, 120), seed=77)
    smaller, larger = (5.0, 4.0, 3.0, 2.0, 1.0), (6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0)
    points[f"fig5_L{L}_R{rank}"] = [follow(start, group, steps, entropy=True) for group in (smaller, larger)]

    L, rank, first, steps = (200, 25, 350, 220) if published else (32, 14, 220, 140)
    start = Chain("kondo", L, (Stage(0.5, rank, first),), seed=7)
    smaller, larger = (0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15), (0.55, 0.6, 0.65, 0.7, 0.75, 1.0, 1.5)
    points[f"figs67_2L{L}_R{rank}"] = [follow(start, smaller, steps), follow(start, larger, steps)]
    return points


def scan(chains: list[Chain], root: Path) -> list[SimpleNamespace]:
    """Results at all couplings, in increasing order. At the coupling of the growth it is the last one of `larger`."""
    parts = {part.stages[-1].coupling: part for chain in chains for part in chain.beginnings}
    return [load(parts[coupling], root) for coupling in sorted(parts)]


def minimizations(results: list[SimpleNamespace], axis: str) -> dict[str, Any]:
    """Energies and the record of the minimizations at the couplings on the `axis`."""
    names = ("E", "steps", "residual", "converged")
    record = {f"{name}_all": (axis, [getattr(state, name) for state in results]) for name in names}
    return {axis: (axis, [state.stage.coupling for state in results])} | record


def collapse(distances, curves, degree: int, exponent: int) -> tuple[np.ndarray, float]:
    r"""Lengths $\xi_k$ that bring the curves $f_k(r)$ onto one function of $r / \xi_k$ (footnote 2 of the paper).

    With the `exponent` $a$, the function describes $f_k(r) + a \ln \xi_k$. It is a polynomial of $\ln(r / \xi_k)$, and
    the lengths minimize the mean squared distance of all points to it, which is also returned. A common factor of the
    lengths is arbitrary.
    """

    def distance(log_xi):
        x = (jnp.log(distances) - log_xi[:, None]).ravel()
        y = (curves + exponent * log_xi[:, None]).ravel()
        basis, _ = jnp.linalg.qr(jnp.vander((x - x.mean()) / x.std(), degree + 1))
        return y - basis @ (basis.T @ y)

    log_xi, _, norm = solvers.least_squares(distance, jnp.zeros(len(curves)), max_steps=500)
    return np.exp(log_xi), norm**2 / curves.size


def figs123(points: list[Config], root: Path, published: bool) -> dict[str, Any]:
    """Figs. 1–3. The state at rank 1 is the paramagnetic mean field as in the paper.

    The growth starts from the magnetic mean field, which has a lower energy.
    """
    *sums, dmrg = points
    grown = [[load(part, root) for part in chain.beginnings] for chain in sums]
    magnetic = grown[0][0]
    if not magnetic.converged:
        raise RuntimeError("the magnetic mean field has not converged")
    hopping, H = sums[0].hamiltonian()
    mean_field = hopping.copy()
    mean_field[0, 0] = 0.0  # U / 2 from the other spin cancels the level -U / 2 of the impurity
    orbitals = SlaterKet.fermi_sea(mean_field, len(hopping) // 2).orbitals
    paramagnetic = GaussianSum.from_branches(jnp.ones(1), [SpinSlater(down=orbitals, up=orbitals)])
    E_rhf, var_rhf = float(paramagnetic.expect(H)), float(contraction.energy_variance(H, paramagnetic))

    def table(name, first):
        return np.array([[first, *(getattr(state, name) for state in row[1:])] for row in grown])

    axes = ("n_list", "R_vals")
    energy, variance = table("E", E_rhf), table("variance", var_rhf)
    threshold = 2e-5 if published else 4e-5
    fitted = variance < threshold
    (slope, E_star), covariance = np.polyfit(variance[fitted], energy[fitted], 1, cov=True)

    states = Run.of(dmrg, root).load_arrays()
    ranks, bonds = (4, 8, 16), (64, 96, 128) if published else (16, 24, 32)  # in Fig. 3
    return {
        "L": len(hopping),
        "R_vals": ("R_vals", np.arange(1, 17)),
        "n_list": ("n_list", [chain.stages[-1].steps for chain in sums]),
        "E_grid": (axes, energy),
        "var_grid": (axes, variance),
        "sgs_wall": (axes, table("seconds", 0.0)),
        "steps_grid": (axes, table("steps", 0)),
        "residual_grid": (axes, table("residual", 0.0)),
        "converged_grid": (axes, table("converged", False)),
        "E_rhf": E_rhf,
        "var_rhf": var_rhf,
        "E_uhf": magnetic.E,
        "var_uhf": magnetic.variance,
        "E_star": E_star,
        "sigma_E_star": np.sqrt(covariance[1, 1]),
        "slope_fit": slope,
        "fit_thresh": threshold,
        "dmrg_bonds": ("dmrg_bonds", list(dmrg.bonds)),
        **{f"dmrg_{name}": ("dmrg_bonds", states[name]) for name in ("E", "wall", "max_bond", "converged")},
        "dmrg_ref_bond": dmrg.bonds[-1],
        "E_dmrg_ref": states["E"][-1],
        "sgs_plot_ranks": ("sgs_plot_ranks", [1, *ranks]),
        "dmrg_plot_bonds": ("dmrg_plot_bonds", list(bonds)),
        "C_sgs_R1": ("site", np.asarray(contraction.spin_spin_correlations(paramagnetic))),
        **{f"C_sgs_R{rank}": ("site", grown[-1][rank - 1].C) for rank in ranks},
        **{f"C_dmrg_m{bond}": ("site", states["C"][dmrg.bonds.index(bond)]) for bond in bonds},
    }


def fig4(points: list[Config], root: Path, published: bool) -> dict[str, Any]:
    """Correlations of the impurity spin, and two screening lengths."""
    results = scan(points, root)
    C = np.array([state.C for state in results])
    Sigma = screening_cloud(C)
    L, middle = points[0].sites - points[0].wilson, [state.stage.coupling for state in results].index(5.0)
    r = np.arange(1, L - 4, 2)  # the weaker bonds behind these sites reflect the electrons
    lengths, misfit = collapse(r, np.log(-C[:, r]), degree=4, exponent=1)
    xi_01 = np.array([first_downward_zero(np.arange(Sigma.shape[1]), cloud, 0.1) for cloud in Sigma])
    return minimizations(results, "ug_list") | {
        "L_uni": L,
        "L_wilson": points[0].wilson,
        "R": results[0].stage.rank,
        "C_all": (("ug_list", "site"), C),
        "Sig_end": ("ug_list", Sigma[:, -1]),
        "r_odd": ("r_odd", r),
        "xi_01": ("ug_list", xi_01),
        "xi_K": ("ug_list", lengths * xi_01[middle] / lengths[middle]),
        "collapse_mse": misfit,
    }


def fig5(points: list[Config], root: Path, published: bool) -> dict[str, Any]:
    r"""Entropy of the first $l$ sites, impurity included, and its difference to an open chain of the same length."""
    results = scan(points, root)
    L, middle = points[0].sites, [state.stage.coupling for state in results].index(5.0)
    l = np.arange(1, L)
    free = open_chain_entropy(L)
    S2, free_uniform = np.array([state.S2 for state in results]), sorensen_filter(free, order=3)
    uniform = np.array([sorensen_filter(row, order=3) for row in S2])
    impurity = (uniform - free_uniform) / np.log(2.0)
    near = np.arange(3, 26 if published else 12)
    lengths, misfit = collapse(near, impurity[:, near - 1], degree=4, exponent=0)
    return minimizations(results, "ug_list") | {
        "L": L,
        "R": results[0].stage.rank,
        "l_all": ("l_all", l),
        "S2_free": ("l_all", free),
        "S2_free_U": ("l_all", free_uniform),
        "S2_raw": (("ug_list", "l_all"), S2),
        "S2_U": (("ug_list", "l_all"), uniform),
        "S_imp_over_ln2": (("ug_list", "l_all"), impurity),
        "l_col": ("l_col", near),
        "xi_KS_unit": ("ug_list", lengths / lengths[middle]),
        "collapse_mse": misfit,
    }


def figs67(points: list[Config], root: Path, published: bool) -> dict[str, Any]:
    r"""Correlations $K(r) = -K_U(r) + (-1)^r K_{2k_F}(r)$ in the two-channel Kondo model (Eq. 34).

    The paper has the other sign in front of the second part, but it shows positive values of $K_{2k_F}$. The
    interpolation for this part uses only the next sites, because it is needed close to the strong bond at $r = 1$.
    """
    results = scan(points, root)
    L = points[0].sites // 2
    r = np.arange(1, L)
    C = np.array([state.C for state in results])
    K = np.array([channel_correlations(row) for row in C])
    staggered = (-1.0) ** r * np.array([sorensen_filter(row, kind="staggered", order=1) for row in K])
    weak = np.flatnonzero([state.stage.coupling <= 0.75 for state in results])
    window = np.arange(6, L // 2 + 1) if published else np.arange(3, 10)
    lengths, misfit = collapse(window, np.log(staggered[weak][:, window - 1]), degree=2, exponent=1)
    axes = ("g_list", "r_vals")
    return minimizations(results, "g_list") | {
        "L_ch": L,
        "R": results[0].stage.rank,
        "r_vals": ("r_vals", r),
        "K_all": (axes, K),
        "K_U_all": (axes, -np.array([sorensen_filter(row, order=3) for row in K])),
        "K_2kf_all": (axes, staggered),
        "charge_all": ("g_list", 1.0 - 4.0 / 3.0 * C[:, 0]),  # <(n_0 - 1)^2>
        "weak_idx": ("weak", weak),
        "r_col": ("r_col", window),
        "xi_2ck": ("weak", lengths / lengths[-1]),
        "collapse_mse": misfit,
    }


def collect(points: dict[str, list[Config]], published: bool, root: Path) -> None:
    """Write the data files whose calculations are complete."""
    for name, group in finished(points, root):
        evaluate = {function.__name__: function for function in (figs123, fig4, fig5, figs67)}[name.partition("_")[0]]
        with jax.enable_x64():
            write_arrays(DATA / f"{name}.nc", xr.Dataset(evaluate(group, root, published)))


@plotting.style()
def plot() -> None:
    summary = {}
    for name, files in FIGURES.items():
        number, _, subject = name.split("_", 2)
        data = (SimpleNamespace(**read_arrays(DATA / f"{file}.nc", as_dict=True)) for file in files)
        figure, summary[number] = getattr(figures_2105, number)(*data)
        webp = ASSETS / f"repro_2105_{number}_{subject}.webp"
        plotting.savefig(figure, HERE / f"{name}.pdf", webp=webp, dpi=200, max_width=1650, close=True)
    text = json.dumps(summary, indent=2, default=lambda value: value.tolist())
    (DATA / "summary_metrics.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--cluster", action="store_true")
    parser.add_argument("--seed-shift", type=int, default=0)
    options, others = parser.parse_known_args()
    points = grid(options.cluster, options.seed_shift)
    sweep_cli(points, compute, partial(collect, points, options.cluster), RUNS, plot=plot, argv=others)
