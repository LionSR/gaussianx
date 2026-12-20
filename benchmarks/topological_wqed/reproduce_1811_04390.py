r"""Reproduction of Bello, Platero, Cirac & González-Tudela (arXiv:1811.04390, Sci. Adv. 5, eaaw0297).

*Unconventional quantum optics in topological waveguide QED*

Quantum emitters coupled to a photonic SSH waveguide, with all kernels from
`gaussianx.models.topological_wqed`:

  - Fig. 2: spontaneous emission $|C_e(t)|^2$ of one emitter in the middle of the gap.
  - Fig. 3: bound-state wavefunctions with and without disorder (A), disorder-averaged
    inverse localization length (B), and directional mid-gap dipolar coupling (C).
  - Fig. 4: magnetization phase diagram (A) and correlations (B) of the chiral
    dipolar XY chain with $N_e = 20$ spins by exact diagonalization.
  - Fig. 5B: single-photon transmission through one and two emitters.
  - Fig. S2: bound-state, unstable-pole, and branch-cut weights, and the decay rate.
  - Fig. S3: sub-exponential decay at a band edge.
  - Fig. S4: two-emitter bound-state energies and critical detunings.
  - Fig. S5: finite open baths with and without topological edge states.

Figs. 1, 5A and S1 are schematics and are not redrawn.

Usage:
  python benchmarks/topological_wqed/reproduce_1811_04390.py
  python benchmarks/topological_wqed/reproduce_1811_04390.py --figures 2,3,S4
  python benchmarks/topological_wqed/reproduce_1811_04390.py --plot-only
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng
from gaussianx.experiment import read_arrays, write_arrays
from gaussianx.models import topological_wqed as twq
from gaussianx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST, TEAL


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
ASSETS_DIR = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "bello_2019_topological_wqed"

FIG2_DELTAS = (0.7, 0.5, 0.3, 0.1, 0.05)
FIG3_DETUNINGS = (2.2, 0.0, -2.2)
FIG3_DISORDER_KINDS = ("off-diagonal", "diagonal")
FIG3B_CASES = ((2.06, False), (0.0, True))  # (Delta, one-sided fit)
FIG4_CELLS = 10
FIG4_REF_SITE = 8  # site 9 in the 1-based labelling of the paper
FIG4_XIS = (0.1, 1.5, 5.0)
SERIES_COLORS = (PLUM, BLUE, TEAL, GOLD, RUST)

# Dimension names of the arrays of each data/fig<name>.nc; an array left out is a scalar.
# `delta` runs over FIG2_DELTAS, `a_detuning` over FIG3_DETUNINGS, `a_disorder` over
# (none, *FIG3_DISORDER_KINDS), `b_case` over FIG3B_CASES, `b_stat` over (mean, standard deviation),
# `xi_cut` over FIG4_XIS, `r` over the distance from FIG4_REF_SITE, `k` over the photon momentum,
# `band` over (lower, upper), `bound_state` over (lower, middle, upper), `critical` over (outer, middle),
# `emitter` over the two emitters, `one_estimate` over (Green-function pole, exact, two-level formula),
# `two_method` over (analytic, exact) and `two_pole` over the two mid-gap poles.
DIMS = {
    "2": {"t": ("t",), "pop": ("delta", "t"), "t_check": ("t_check",), "contour": ("delta", "t_check")},
    "3": {
        "a_j": ("a_j",),
        "a_energy": ("a_detuning", "a_disorder"),
        "a_ca": ("a_detuning", "a_disorder", "a_j"),
        "a_cb": ("a_detuning", "a_disorder", "a_j"),
        **{f"b_w_{kind}": (f"b_w_{kind}",) for kind in FIG3_DISORDER_KINDS},
        **{f"b_stats_{kind}": ("b_case", f"b_w_{kind}", "b_stat") for kind in FIG3_DISORDER_KINDS},
        "c_delta": ("c_delta",),
        "c_x12": ("c_x12",),
        "c_exact": ("c_x12", "c_delta"),
        "c_markov": ("c_x12", "c_delta"),
    },
    "4": {
        "xi": ("xi",),
        "mu": ("mu",),
        "magnetization": ("mu", "xi"),
        "sector_energies": ("xi", "n_up"),
        "sector_residuals": ("xi", "n_up"),
        "n_up": ("n_up",),
        "cz_xi": ("xi_cut", "r"),
        "cx_xi": ("xi_cut", "r"),
        "residual_xi": ("xi_cut",),
        "e_sector": ("n_up",),
        "cz_sector": ("n_up", "r"),
        "cx_sector": ("n_up", "r"),
        "residual_sector": ("n_up",),
    },
    "5": {name: ("k",) for name in ("omega", "t1_single", "t1_trivial", "t1_topological", "t2_trivial", "t2_topological")},
    "S2": {
        "Delta": ("Delta",),
        "bound": ("Delta", "bound_state"),
        "unstable": ("Delta", "band"),
        "cut": ("Delta", "branch_cut"),
        "rate": ("Delta", "band"),
        "sum_rule": ("Delta",),
        "markov": ("Delta_markov",),
    },
    "S3": {
        "t": ("t",),
        "decay": ("t",),
        "t_check": ("t_check",),
        "contour": ("t_check",),
        "edge_cut": ("t_check",),
        "power_law": ("t",),
    },
    "S4": {
        "Delta": ("Delta",),
        **{f"{bath}_{sector}": ("Delta", "bound_state") for bath in ("topological", "trivial") for sector in ("sym", "anti")},
        "topological_critical": ("critical",),
        "trivial_critical": ("critical",),
    },
    "S5": {
        "one_t": ("one_t",),
        "one_topological_emitter": ("one_t",),
        "one_topological_bath": ("one_t", "one_cell"),
        "one_trivial_emitter": ("one_t",),
        "one_trivial_bath": ("one_t", "one_cell"),
        "one_frequencies": ("one_estimate",),
        "two_t": ("two_t",),
        "two_trivial": ("two_t", "emitter"),
        "two_topological": ("two_t", "emitter"),
        "two_coupling": ("two_method",),
        "two_poles": ("two_method", "two_pole"),
    },
}


def _disorder_kwargs(kind: str, noise: np.ndarray) -> dict[str, np.ndarray]:
    """Bath-Hamiltonian disorder arguments for the two channels `noise[0]`, `noise[1]` of one disorder kind."""
    names = ("eps_1", "eps_2") if kind == "off-diagonal" else ("eps_a", "eps_b")
    return dict(zip(names, noise, strict=True))


def _excited(dim: int) -> jnp.ndarray:
    return jnp.zeros((dim,), dtype=jnp.complex128).at[0].set(1.0)


# ---------------------------------------------------------------------------
# Compute stages (one cached .nc per figure)
# ---------------------------------------------------------------------------


def compute_fig2() -> dict[str, np.ndarray]:
    """One emitter at Delta = 0, g = 0.4 J on a periodic ring, checked against the infinite-bath contour."""
    n_cells, g = 512, 0.4
    ts = np.linspace(0.0, 100.0, 1001)
    t_check = np.array([5.0, 25.0, 100.0])
    pop, contour = [], []
    for delta in FIG2_DELTAS:
        H = twq.build_ssh_single_excitation_hamiltonian(n_cells, 1.0, delta, [(n_cells // 2, 0, 0.0, g)], periodic=True)
        pop.append(np.abs(np.asarray(ng.fock.evolve(H, _excited(2 * n_cells + 1), ts, dense_threshold=H.shape[0]))[:, 0]) ** 2)
        contour.append(
            [abs(twq.single_qe_contour_decomposition(0.0, delta=delta, g=g, t=float(t)).C_e) ** 2 for t in t_check]
        )
    return {"t": ts, "pop": np.array(pop), "t_check": t_check, "contour": np.array(contour), "g": np.array(g)}


def compute_fig3(*, n_instances: int = 10_000) -> dict[str, np.ndarray]:
    """Bound-state profiles, disorder-averaged localization length, and mid-gap dipolar coupling."""
    rng = np.random.default_rng(1811)
    out: dict[str, np.ndarray] = {}

    # (A) delta = 0.2, g = 0.4 J; analytic clean profile and one disorder realization of strength w = 0.5 J
    delta, g, n_cells, w = 0.2, 0.4, 81, 0.5
    c0 = n_cells // 2
    js = np.arange(-8, 9)
    noise = rng.uniform(-w / 2, w / 2, (2, n_cells))
    energies = np.zeros((3, 3))
    c_a, c_b = np.zeros((3, 3, js.size)), np.zeros((3, 3, js.size))
    for row, Delta in enumerate(FIG3_DETUNINGS):
        e_bs = float(twq.solve_single_qe_bound_states(Delta, delta=delta, g=g)[0][(2, 1, 0)[row]])
        bs = twq.single_qe_bound_state_wavefunction(e_bs, js, delta=delta, g=g)
        energies[row, 0], c_a[row, 0], c_b[row, 0] = e_bs, bs.C_a, bs.C_b
        for col, kind in enumerate(FIG3_DISORDER_KINDS, start=1):
            H = twq.build_ssh_single_excitation_hamiltonian(n_cells, 1.0, delta, [(c0, 0, Delta, g)], **_disorder_kwargs(kind, noise))
            evals, evecs = np.linalg.eigh(np.asarray(H))
            idx = np.argmax(np.abs(evecs[0]))
            vec = evecs[:, idx] * np.sign(evecs[0, idx])
            energies[row, col], c_a[row, col], c_b[row, col] = evals[idx], vec[1::2][c0 + js], vec[2::2][c0 + js]
    out |= {"a_j": js, "a_energy": energies, "a_ca": c_a, "a_cb": c_b}

    # (B) delta = 0.5, g = 0.4 J; mean and standard deviation of 1 / lambda_BS over disorder
    delta, n_cells, chunk = 0.5, 41, 2000
    c0 = n_cells // 2
    strengths = {"off-diagonal": np.linspace(0.0, 1.0, 10), "diagonal": np.linspace(0.0, 4.0, 10)}
    for kind, ws in strengths.items():
        stats = np.zeros((len(FIG3B_CASES), ws.size, 2))
        for i_case, (Delta, one_sided) in enumerate(FIG3B_CASES):
            for i_w, w in enumerate(ws):
                inv_len = []
                for start in range(0, n_instances, chunk):
                    noise = w * rng.uniform(-0.5, 0.5, (2, min(chunk, n_instances - start), n_cells))
                    H = twq.build_ssh_single_excitation_hamiltonian(n_cells, 1.0, delta, [(c0, 0, Delta, g)], **_disorder_kwargs(kind, noise))
                    inv_len.append(twq.disorder_bound_state_inv_length(H, c0, one_sided=one_sided)[1])
                inv_len = np.concatenate(inv_len)
                stats[i_case, i_w] = inv_len.mean(), inv_len.std()
        out |= {f"b_w_{kind}": ws, f"b_stats_{kind}": stats}
    out["b_instances"] = np.array(n_instances)

    # (C) Delta = 0, g = 0.4 J; Markov closed form and half the +/- bound-state splitting
    deltas = np.linspace(-0.995, 0.995, 200)
    x12 = np.arange(4)
    exact = jax.jit(jax.vmap(jax.vmap(lambda x, d: twq.exact_dipolar_coupling_midgap(x, delta=d, g=g), (None, 0)), (0, None)))
    markov = jax.vmap(lambda x: twq.markov_dipolar_midgap(x, delta=jnp.asarray(deltas), g=g))(jnp.asarray(x12))
    out |= {
        "c_delta": deltas,
        "c_x12": x12,
        "c_exact": np.asarray(exact(jnp.asarray(x12), jnp.asarray(deltas))) / g**2,
        "c_markov": np.abs(np.asarray(markov)) / g**2,
    }
    return out


def compute_fig4() -> dict[str, np.ndarray]:
    """Exact diagonalization of the chiral XY chain (delta > 0 ordering) with N_e = 2 * FIG4_CELLS spins."""
    lanczos = {"max_steps": 5000, "tol": 1e-9}
    xi_grid = np.linspace(0.1, 3.0, 59)
    mu_grid = np.linspace(0.0, 3.0, 301)
    diagram = twq.spin_chain_phase_diagram(FIG4_CELLS, xi_grid, mu_grid, **lanczos)

    def correlations(n_up: int, xi: float) -> tuple[float, np.ndarray, np.ndarray, float]:
        e0, psi, residual = twq.solve_spin_chain_u1_sector(FIG4_CELLS, n_up, xi, return_residual=True, **lanczos)
        _, cz, cx = twq.spin_chain_correlations_u1(psi, FIG4_CELLS, n_up, ref_site=FIG4_REF_SITE)
        return e0, cz, cx, residual

    at_mu0 = [correlations(FIG4_CELLS, xi) for xi in FIG4_XIS]
    n_ups = np.arange(FIG4_CELLS, 2 * FIG4_CELLS + 1)
    sectors = [correlations(int(k), FIG4_XIS[-1]) for k in n_ups]
    return {
        "xi": xi_grid,
        "mu": mu_grid,
        "magnetization": diagram.magnetization,
        "sector_energies": diagram.sector_energies,
        "sector_residuals": diagram.sector_residuals,
        "n_up": n_ups,
        "cz_xi": np.array([c[1] for c in at_mu0]),
        "cx_xi": np.array([c[2] for c in at_mu0]),
        "residual_xi": np.array([c[3] for c in at_mu0]),
        "e_sector": np.array([c[0] for c in sectors]),
        "cz_sector": np.array([c[1] for c in sectors]),
        "cx_sector": np.array([c[2] for c in sectors]),
        "residual_sector": np.array([c[3] for c in sectors]),
    }


def compute_fig5() -> dict[str, np.ndarray]:
    """Transmission through one emitter (g = 0.4 J, Delta = 1.5 J) and two emitters (g = 0.1 J, x12 = 2)."""
    ks = np.linspace(1e-4, math.pi - 1e-4, 6001)
    omega = np.asarray(twq.ssh_dispersion(ks, delta=0.5))
    one = {
        f"t1_{name}": np.abs(np.asarray(twq.scattering_1qe(ks, 1.5, delta=delta, g=0.4, alpha=alpha)[0])) ** 2
        for name, delta, alpha in (("single", 0.5, 0.0), ("trivial", 0.5, 0.3), ("topological", -0.5, 0.3))
    }
    subradiant = twq.find_subradiant_detunings(2, delta=0.5)
    Delta = float(subradiant[np.argmin(np.abs(subradiant - 1.65))])
    gamma_e = float(twq.markov_decay_rate_single(Delta, delta=0.5, g=0.1))
    two = {
        f"t2_{name}": np.abs(np.asarray(twq.scattering_2qe(ks, Delta, delta=delta, g=0.1, x12=2)[0])) ** 2
        for name, delta in (("trivial", 0.5), ("topological", -0.5))
    }
    eit = twq.two_qe_eit_frequency(Delta, 2, delta=-0.5, g=0.1)
    return {"omega": omega, **one, **two, "Delta2": np.array(Delta), "gamma_e": np.array(gamma_e), "eit": np.array(eit)}


def compute_figS2() -> dict[str, np.ndarray]:
    """Weights of the contour decomposition at t = 0 for delta = 0.5, g = 0.4 J."""
    detunings = np.linspace(-3.475, 3.475, 140)
    bound, cut = np.zeros((detunings.size, 3)), np.zeros((detunings.size, 4))
    unstable = np.full((detunings.size, 2), np.nan)  # lower band, upper band
    rate = np.full((detunings.size, 2), np.nan)
    sum_rule = np.zeros(detunings.size)
    for i, Delta in enumerate(detunings):
        dec = twq.single_qe_contour_decomposition(float(Delta), delta=0.5, g=0.4, t=0.0, n_quad=1024)
        bound[i], cut[i] = np.abs(dec.bs_residues), np.abs(dec.bc_contributions)
        for pole, residue in zip(dec.up_poles, dec.up_residues, strict=True):
            band = int(pole.real > 0.0)
            assert np.isnan(unstable[i, band]), "more than one unstable pole in a band"
            unstable[i, band], rate[i, band] = abs(residue), -2.0 * pole.imag
        sum_rule[i] = abs(dec.C_e - 1.0)
    markov = np.asarray(twq.markov_decay_rate_single(np.linspace(-3.5, 3.5, 2801), delta=0.5, g=0.4))
    return {"Delta": detunings, "bound": bound, "unstable": unstable, "cut": cut, "rate": rate, "sum_rule": sum_rule, "markov": markov}


def compute_figS3() -> dict[str, np.ndarray]:
    """Decaying part D(t) for Delta = -2 J (lower band edge), |delta| = 0.5, g = 0.2 J."""
    Delta, delta, g, n_cells = -2.0, 0.5, 0.2, 1200
    t_check = np.array([10.0, 30.0, 100.0, 300.0, 1000.0])
    ts = np.union1d(np.logspace(1.0, 3.0, 1200), t_check)
    H = twq.build_ssh_single_excitation_hamiltonian(n_cells, 1.0, delta, [(n_cells // 2, 0, Delta, g)], periodic=True)
    c_e = np.asarray(ng.fock.evolve(H, _excited(2 * n_cells + 1), ts, dense_threshold=H.shape[0]))[:, 0]
    energies, residues = map(np.asarray, twq.solve_single_qe_bound_states(Delta, delta=delta, g=g))
    decaying = c_e - np.exp(-1j * ts[:, None] * energies) @ residues
    contour, edge_cut = [], []
    for t in t_check:
        dec = twq.single_qe_contour_decomposition(Delta, delta=delta, g=g, t=float(t))
        contour.append(abs(dec.up_contributions.sum() + dec.bc_contributions.sum()) ** 2)
        edge_cut.append(abs(dec.bc_contributions[0]) ** 2)
    return {
        "t": ts,
        "decay": np.abs(decaying) ** 2,
        "t_check": t_check,
        "contour": np.array(contour),
        "edge_cut": np.array(edge_cut),
        "power_law": np.asarray(twq.asymptotic_band_edge_decay(ts, x0=Delta, delta=delta, g=g)),
    }


def compute_figS4() -> dict[str, np.ndarray]:
    """Two-emitter bound states for g = 0.8 J, x12 = 0 in the topological and trivial baths."""
    detunings = np.linspace(-4.0, 4.0, 641)
    out: dict[str, np.ndarray] = {"Delta": detunings}
    for name, delta in (("topological", -0.5), ("trivial", 0.5)):
        for sector, label in (("+", "sym"), ("-", "anti")):
            solve = jax.jit(jax.vmap(lambda D: twq.solve_two_qe_bound_states(D, 0, delta=delta, g=0.8, sector=sector)))
            out[f"{name}_{label}"] = np.asarray(solve(jnp.asarray(detunings)))
        out[f"{name}_critical"] = np.array(twq.two_qe_critical_detunings(0, delta=delta, g=0.8))
    return out


def compute_figS5() -> dict[str, np.ndarray]:
    """Open baths: one emitter in N = 40 cells (g = 0.2 J) and two emitters in N = 10 cells (g = 0.1 J)."""
    out: dict[str, np.ndarray] = {}
    n_cells, g, cell, sub = 40, 0.2, 19, 1
    ts = np.linspace(0.0, 2e7, 2001)
    for name, delta in (("topological", -0.3), ("trivial", 0.3)):
        H = twq.build_ssh_single_excitation_hamiltonian(n_cells, 1.0, delta, [(cell, sub, 0.0, g)])
        prob = np.abs(np.asarray(ng.fock.evolve(H, _excited(2 * n_cells + 1), ts, dense_threshold=H.shape[0]))) ** 2
        out |= {f"one_{name}_emitter": prob[:, 0], f"one_{name}_bath": prob[:, 1::2] + prob[:, 2::2]}
        if delta < 0:
            eps, g_tilde, omega_green = twq.extended_edge_green_poles_1qe(n_cells, 1.0, delta, g, cell, sub)
            omega_exact = np.sort(np.abs(np.linalg.eigvalsh(np.asarray(H))))[1]
            out["one_frequencies"] = np.array([omega_green, omega_exact, math.hypot(eps, math.sqrt(2.0) * g_tilde)])
    out["one_t"] = ts

    n_cells, g, x1, x2 = 10, 0.1, 3, 6
    ts = np.linspace(0.0, 5000.0, 5001)
    for name, delta in (("trivial", 0.3), ("topological", -0.3)):
        H = twq.build_ssh_single_excitation_hamiltonian(n_cells, 1.0, delta, [(x1, 0, 0.0, g), (x2, 1, 0.0, g)])
        prob = np.abs(np.asarray(ng.fock.evolve(H, _excited(2 * n_cells + 2), ts, dense_threshold=H.shape[0]))) ** 2
        out[f"two_{name}"] = prob[:, :2]
        midgap = np.linalg.eigvalsh(np.asarray(H))
        midgap = np.sort(np.abs(midgap[np.abs(midgap) < 0.3]))
        if delta > 0:
            out["two_coupling"] = np.array([abs(float(twq.markov_dipolar_midgap(x2 - x1, delta=delta, g=g))), midgap[-1]])
        else:
            _, _, z_minus, z_plus = twq.extended_edge_green_poles_2qe(n_cells, 1.0, delta, g, x1, x2)
            out["two_poles"] = np.array([[abs(z_minus), abs(z_plus)], [midgap[0], midgap[-1]]])
    out["two_t"] = ts
    return out


# ---------------------------------------------------------------------------
# Plots (each returns the numbers quoted in the README)
# ---------------------------------------------------------------------------


def plot_fig2(d, plt):
    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    g = float(d["g"])
    for delta, pop, color in zip(FIG2_DELTAS, d["pop"], SERIES_COLORS, strict=True):
        ax.plot(d["t"], pop, color=color, label=rf"$|\delta| = {delta}$")
        ax.axhline((1.0 + g**2 / (4.0 * delta)) ** -2, color=color, ls=":", lw=0.9)
    ax.set(xlabel=r"time $[J^{-1}]$", ylabel=r"$|C_e(t)|^2$", xlim=(0, 100), ylim=(0, 1.1))
    ax.legend(ncols=3, loc="lower center", columnspacing=1.0)
    k_check = np.searchsorted(d["t"], d["t_check"])
    return fig, {
        "max_abs_diff_ring_vs_contour": float(np.max(np.abs(d["pop"][:, k_check] - d["contour"]))),
        "late_time_mean_t_60_100": dict(zip(map(str, FIG2_DELTAS), d["pop"][:, d["t"] >= 60].mean(axis=1).tolist())),
        "bound_state_limit": {str(x): (1.0 + g**2 / (4.0 * x)) ** -2 for x in FIG2_DELTAS},
    }


def plot_fig3(d, plt):
    fig = plt.figure(figsize=(10.5, 5.4))
    left, right = fig.subfigures(1, 2, width_ratios=(1.25, 1.0))
    axes = left.subplots(3, 3, sharex=True, sharey="row")
    for row in range(3):
        for col, title in enumerate(("no disorder", *FIG3_DISORDER_KINDS)):
            ax = axes[row, col]
            ax.bar(d["a_j"], d["a_ca"][row, col], width=0.4, color=BLUE, label=r"$C_{j,a}$")
            ax.bar(d["a_j"] + 0.45, d["a_cb"][row, col], width=0.4, color=RUST, label=r"$C_{j,b}$")
            ax.axhline(0.0, color=GRAY, lw=0.4)
            ax.text(0.04, 0.06, rf"$E_{{\mathrm{{BS}}}} = {round(float(d['a_energy'][row, col]), 2) + 0.0:.2f}J$", transform=ax.transAxes, fontsize=8)
            if row == 0:
                ax.set_title(title)
    axes[0, 0].legend(loc="upper left", handlelength=0.8)
    axes[1, 0].set_ylabel(r"$C_{j,a}$, $C_{j,b}$")
    axes[2, 1].set_xlabel(r"$j$")
    left.suptitle(r"A   $\delta = 0.2$, $g = 0.4J$, $w = 0.5J$", x=0.02, ha="left")

    top, bottom = right.subfigures(2, 1, height_ratios=(1.0, 1.25))
    ax_b = top.subplots(1, 2, sharey=True)
    for ax, kind in zip(ax_b, FIG3_DISORDER_KINDS, strict=True):
        ws, stats = d[f"b_w_{kind}"], d[f"b_stats_{kind}"]
        shift = 0.012 * ws[-1]
        for (Delta, _), s, color, marker, dx in zip(FIG3B_CASES, stats, (PLUM, BLUE), ("^", "o"), (0.0, shift), strict=True):
            ax.errorbar(ws + dx, s[:, 0], yerr=s[:, 1], color=color, marker=marker, lw=1.0, label=rf"$\Delta = {Delta}J$")
        ax.set(title=kind, xlabel=r"$w/J$")
    ax_b[0].set_ylabel(r"$1/\lambda_{\mathrm{BS}}$", labelpad=8)
    ax_b[0].legend(loc="upper left")
    top.suptitle(rf"B   $\delta = 0.5$, {int(d['b_instances'])} realizations", x=0.02, ha="left")

    ax = bottom.subplots()
    for x, exact, markov, color in zip(d["c_x12"], d["c_exact"], d["c_markov"], SERIES_COLORS, strict=False):
        ax.plot(d["c_delta"], markov, color=color, label=rf"$x_{{12}} = {x}$")
        ax.plot(d["c_delta"], exact, "o", color=color, mfc="none", ms=3.0)
    ax.set(xlabel=r"$\delta$", ylabel=r"$|J^{AB}_{12}|\,J/g^2$", xlim=(-1.05, 1.05))
    ax.legend(loc="center left", title="Markov (lines), exact (circles)")
    bottom.suptitle(r"C   $\Delta = 0$, $g = 0.4J$", x=0.02, ha="left")

    exists = np.isfinite(d["c_exact"])
    positive = d["c_delta"] > 0
    i_half = np.argmin(np.abs(d["c_delta"] - 0.5))
    summary = {
        "a_bound_state_energies": d["a_energy"].round(4).tolist(),
        "a_max_abs_ca_middle_state": np.abs(d["a_ca"][1]).max(axis=-1).tolist(),
        "b_inverse_length_mean_std": {
            f"{kind}, Delta={Delta}": d[f"b_stats_{kind}"][i][[0, -1]].round(3).tolist()
            for kind in FIG3_DISORDER_KINDS
            for i, (Delta, _) in enumerate(FIG3B_CASES)
        },
        "c_max_exact_for_negative_delta": float(np.nanmax(d["c_exact"][:, ~positive])),
        "c_smallest_delta_with_bound_state": [float(d["c_delta"][positive & e].min()) for e in exists],
        "c_exact_over_markov_at_delta_0p5": (d["c_exact"][:, i_half] / d["c_markov"][:, i_half]).tolist(),
        "c_exact_maximum_and_delta": [[float(np.nanmax(e)), float(d["c_delta"][np.nanargmax(e)])] for e in d["c_exact"]],
    }
    return fig, summary


def plot_fig4(d, plt):
    fig = plt.figure(figsize=(10.5, 3.9))
    left, right = fig.subfigures(1, 2, width_ratios=(1.0, 1.25))
    ax = left.subplots()
    mesh = ax.pcolormesh(d["xi"], d["mu"], d["magnetization"], cmap="CMRmap", vmin=0.0, vmax=1.0, shading="nearest", rasterized=True)
    left.colorbar(mesh, ax=ax, label=r"$\langle \sum_n (\sigma_z^{n,A} + \sigma_z^{n,B}) \rangle / N_e$")
    ax.text(0.15, 0.45, "VBS", color="white")
    ax.text(2.3, 1.2, "DN", color="white")
    ax.set(xlabel=r"$\xi$", ylabel=r"$\mu / |J^{AB}_{nn}|$", title=rf"A   $N_e = {2 * FIG4_CELLS}$, $\delta > 0$")

    axes = right.subplots(2, 2, sharex=True, sharey="row")
    r = np.arange(d["cz_xi"].shape[1])
    for xi, cz, cx, color, marker in zip(FIG4_XIS, d["cz_xi"], d["cx_xi"], (PLUM, BLUE, TEAL), ("o", "s", "D"), strict=True):
        axes[0, 0].plot(r, cz, color=color, marker=marker, label=rf"$\xi = {xi}$")
        axes[1, 0].plot(r, cx, color=color, marker=marker)
    axes[1, 0].axhline(0.5, color=GOLD, ls="--", lw=0.9)
    cmap = plt.get_cmap("inferno")
    n_sec = len(d["n_up"])
    for i in range(n_sec):
        color = cmap(0.92 * i / (n_sec - 1))
        axes[0, 1].plot(r, d["cz_sector"][i], color=color, marker="o", ms=2.5)
        axes[1, 1].plot(r, d["cx_sector"][i], color=color, marker="o", ms=2.5)
    sm = plt.cm.ScalarMappable(cmap=cmap.resampled(n_sec), norm=plt.Normalize(-0.05, 1.05))
    right.colorbar(sm, ax=axes[:, 1], label="magnetization per spin", ticks=(0, 0.5, 1))
    axes[0, 0].legend(loc="center right", bbox_to_anchor=(1.0, 0.3))
    axes[0, 0].set(ylabel=r"$C_z(r)$", title=r"B   $\mu = 0$")
    axes[0, 1].set_title(rf"$\xi = {FIG4_XIS[-1]}$, all magnetization plateaus")
    axes[1, 0].set(ylabel=r"$C_x(r)$", xlabel=r"$r$", xticks=range(0, 12, 2))
    axes[1, 1].set_xlabel(r"$r$")

    xi, mu, mag = d["xi"], d["mu"], d["magnetization"]
    saturation = np.array([mu[np.argmax(col >= 1.0)] for col in mag.T])
    vbs_edge = np.array([mu[np.argmax(col > 0.0)] for col in mag.T])

    def quoted(boundary):
        return {f"xi={x:.1f}": float(b) for x, b in zip(xi, boundary, strict=True) if round(x, 2) in (0.1, 1.0, 2.0, 3.0)}

    summary = {
        "max_eigen_residual": float(max(d["sector_residuals"].max(), d["residual_xi"].max(), d["residual_sector"].max())),
        "saturation_mu": quoted(saturation),
        "vbs_upper_mu": quoted(vbs_edge),
        "cz_r1": dict(zip(map(str, FIG4_XIS), d["cz_xi"][:, 1].round(4).tolist())),
        "cx_r1_to_r4": {str(x): c[1:5].round(4).tolist() for x, c in zip(FIG4_XIS, d["cx_xi"], strict=True)},
        "xi5_plateau_mu_steps": np.diff(d["e_sector"]).round(4).tolist(),
    }
    return fig, summary


def plot_fig5(d, plt):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    x1 = d["omega"] - 1.5
    ax1.plot(x1, d["t1_single"], color=RUST, ls="--", label=r"$\alpha = 0$")
    ax1.plot(x1, d["t1_trivial"], color=PLUM, label=r"$\alpha = 0.3$, $\delta > 0$")
    ax1.plot(x1, d["t1_topological"], color=BLUE, label=r"$\alpha = 0.3$, $\delta < 0$")
    ax1.set(xlabel=r"$(\omega_k - \Delta)/J$", ylabel=r"$|t|^2$", xlim=(-0.52, 0.52), ylim=(0, 1.0), title=r"one emitter, $g = 0.4J$")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3, fontsize=7, columnspacing=1.0)
    x2 = (d["omega"] - d["Delta2"]) / d["gamma_e"]
    ax2.plot(x2, d["t2_trivial"], color=PLUM, label=r"$\delta > 0$")
    ax2.plot(x2, d["t2_topological"], color=BLUE, label=r"$\delta < 0$")
    eit = float((d["eit"] - d["Delta2"]) / d["gamma_e"])
    ax2.axvline(eit, color=INK, ls="--", lw=0.9)
    ax2.set(xlabel=r"$(\omega_k - \Delta)/\Gamma_e$", xlim=(-2, 2), title=r"two emitters, $g = 0.1J$, $x_{12} = 2$")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, fontsize=7)

    def dip(key):
        inside = np.abs(x1) < 0.4
        return float(x1[inside][np.argmin(d[key][inside])])

    window = np.abs(x2) < 2.0
    half = x2[window][d["t2_trivial"][window] < 0.5]
    return fig, {
        "one_emitter_dip_shift": {k: dip(f"t1_{k}") for k in ("single", "trivial", "topological")},
        "lamb_shift_g2_alpha_1_minus_alpha_over_J_1_plus_delta": {"trivial": 0.16 * 0.21 / 1.5, "topological": 0.16 * 0.21 / 0.5},
        "two_emitter_Delta": float(d["Delta2"]),
        "two_emitter_Gamma_e": float(d["gamma_e"]),
        "trivial_dip_full_width_at_half_maximum_over_Gamma_e": float(half.max() - half.min()),
        "eit_position_over_Gamma_e": eit,
        "topological_max_transmission_near_eit": float(d["t2_topological"][window & (np.abs(x2 - eit) < 0.3)].max()),
    }


def plot_figS2(d, plt):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.4, 4.6), sharex=True)
    for k, color in enumerate((BLUE, RUST, GOLD)):
        ax1.plot(d["Delta"], d["bound"][:, k], "o", mfc="none", ms=3, color=color, label="bound state" if k == 0 else None)
    for k, color in enumerate((PLUM, TEAL)):
        ax1.plot(d["Delta"], d["unstable"][:, k], "s", mfc="none", ms=3, color=color, label="unstable pole" if k == 0 else None)
        ax2.plot(d["Delta"], d["rate"][:, k], "D", mfc="none", ms=3, color=color, label=r"$-2\,\mathrm{Im}\,z_{\mathrm{UP}}$" if k == 0 else None)
    for k, color in enumerate((INK, TEAL, RUST, BLUE)):
        ax1.plot(d["Delta"], d["cut"][:, k], "x", ms=3, color=color, label="branch cut" if k == 0 else None)
    ax1.set(ylabel=r"$|R(z_j)|$, $|C_{j,\mathrm{BC}}(0)|$", ylim=(-0.02, 1.1), title=r"(a)   $\delta = 0.5$, $g = 0.4J$")
    ax1.legend(loc="center", fontsize=7, handletextpad=0.2)
    ax2.plot(np.linspace(-3.5, 3.5, d["markov"].size), d["markov"], color=INK, lw=0.7, label="Markov")
    ax2.set(xlabel=r"$\Delta/J$", ylabel=r"$\Gamma_e$", ylim=(0, 0.6), xlim=(-3.5, 3.5), title="(b)")
    ax2.legend(loc="upper center")
    rate = d["rate"][:, 1]
    return fig, {
        "max_sum_rule_violation": float(d["sum_rule"].max()),
        "unstable_pole_detuning_range_upper_band": [float(d["Delta"][np.isfinite(rate)].min()), float(d["Delta"][np.isfinite(rate)].max())],
        "exact_rate_range_upper_band": [float(np.nanmin(rate)), float(np.nanmax(rate))],
        "markov_rate_minimum": float(d["markov"][d["markov"] > 0].min()),
        "middle_bound_state_residue_at_Delta_0": float(d["bound"][np.argmin(np.abs(d["Delta"])), 1]),
    }


def plot_figS3(d, plt):
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    ax.loglog(d["t"], d["decay"], color=BLUE, label="ring of 1200 cells")
    late = d["t"] >= 30
    ax.loglog(d["t"][late], d["power_law"][late], color=RUST, label=r"$|K_0(t)|^2 \propto t^{-3}$")
    ax.loglog(d["t_check"], d["contour"], "o", color=INK, mfc="none", label="contour integral")
    ax.set(xlabel=r"time $[J^{-1}]$", ylabel=r"$|D(t)|^2$", xlim=(10, 1000), ylim=(1e-8, 2e-1))
    ax.legend(loc="lower left")
    window = (d["t"] >= 100) & (d["t"] <= 1000)
    slope = np.polyfit(np.log(d["t"][window]), np.log(d["decay"][window]), 1)[0]
    return fig, {
        "fitted_exponent_t_100_1000": float(slope),
        "mean_ratio_to_power_law_t_100_1000": float(np.mean(d["decay"][window] / d["power_law"][window])),
        "edge_cut_over_power_law_at_check_times": (d["edge_cut"] / d["power_law"][np.searchsorted(d["t"], d["t_check"])]).tolist(),
        "max_rel_diff_ring_vs_contour": float(np.max(np.abs(d["decay"][np.searchsorted(d["t"], d["t_check"])] / d["contour"] - 1.0))),
    }


def plot_figS4(d, plt):
    fig, axes = plt.subplots(2, 1, figsize=(4.4, 5.0), sharex=True)
    for ax, name, label in zip(axes, ("topological", "trivial"), (r"(a)   $\delta = -0.5$", r"(b)   $\delta = 0.5$"), strict=True):
        for lo, hi in ((-2, -1), (1, 2)):
            ax.axhspan(lo, hi, color=GRAY, alpha=0.25, lw=0)
        for gap, color in enumerate((BLUE, TEAL, GOLD)):
            ax.plot(d["Delta"], d[f"{name}_sym"][:, gap], color=color, label="symmetric" if gap == 0 else None)
            ax.plot(d["Delta"], d[f"{name}_anti"][:, gap], color=color, ls=":", label="antisymmetric" if gap == 0 else None)
        for crit, text in zip(d[f"{name}_critical"], (r"$\Delta_c^{\mathrm{out}}$", r"$\Delta_c^{\mathrm{mid}}$"), strict=True):
            ax.axvline(crit, color=RUST, lw=0.9)
            ax.text(crit + 0.08, -3.3, text, color=RUST, ha="left", va="center", fontsize=8)
        ax.set(ylabel=r"$E_{\mathrm{BS}}$ $[J]$", ylim=(-4, 4), xlim=(-4, 4), title=label)
    axes[0].legend(loc="upper left", fontsize=7)
    axes[1].set_xlabel(r"$\Delta$ $[J]$")

    def onset(name, gap):
        exists = np.isfinite(d[f"{name}_sym"][:, gap])
        edges = d["Delta"][np.flatnonzero(np.diff(exists.astype(int)))]
        return float(edges[0]) if edges.size else None

    return fig, {
        name: {
            "critical_out_mid_formula": d[f"{name}_critical"].tolist(),
            "last_grid_point_before_upper_state_changes": onset(name, 2),
            "last_grid_point_before_middle_state_changes": onset(name, 1),
        }
        for name in ("topological", "trivial")
    }


def plot_figS5(d, plt):
    from matplotlib.colors import LogNorm

    fig = plt.figure(figsize=(10.5, 4.6))
    left, right = fig.subfigures(1, 2)
    grid = left.add_gridspec(2, 2, height_ratios=(1.3, 1.0))
    t7 = d["one_t"] / 1e7
    for col, (name, label) in enumerate((("topological", r"(a) topological, $\delta = -0.3$"), ("trivial", r"(b) trivial, $\delta = 0.3$"))):
        ax = left.add_subplot(grid[0, col])
        bath = d[f"one_{name}_bath"]
        ax.pcolormesh(np.arange(bath.shape[1]), t7, bath, norm=LogNorm(bath.max() * 1e-3, bath.max()), cmap="viridis", shading="nearest", rasterized=True)
        ax.set(xlabel="unit cell", title=label)
        if col == 0:
            ax.set_ylabel(r"time $[10^7 J^{-1}]$")
    ax = left.add_subplot(grid[1, :])
    ax.plot(t7, d["one_trivial_emitter"], color=RUST, lw=0.6, label="trivial")
    ax.plot(t7, d["one_topological_emitter"], color=BLUE, lw=0.6, label="topological")
    omega_green, omega_exact, omega_three_level = d["one_frequencies"]
    ax.plot(t7, np.cos(omega_green * d["one_t"]) ** 2, color=INK, ls="--", lw=0.9, label=r"$\cos^2(\tilde\omega_0 t)$")
    ax.set(xlabel=r"time $[10^7 J^{-1}]$", ylabel=r"$|C_e(t)|^2$", xlim=(0, 2), ylim=(0, 1.05), title="(c)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncols=3, fontsize=7)

    axes = right.subplots(2, 1, sharex=True)
    t3 = d["two_t"] / 1e3
    for ax, name, label in zip(axes, ("trivial", "topological"), (r"(d) $\delta = 0.3$", r"(e) $\delta = -0.3$"), strict=True):
        ax.plot(t3, d[f"two_{name}"][:, 0], color=BLUE, lw=0.8, label=r"$|C_1|^2$")
        ax.plot(t3, d[f"two_{name}"][:, 1], color=RUST, lw=0.8, label=r"$|C_2|^2$")
        ax.set(ylabel=r"$|C_{1,2}(t)|^2$", ylim=(0, 1.05), xlim=(0, 5), title=label)
    z_green, z_exact = d["two_poles"]
    axes[1].plot(t3, 0.5 * (1.0 + np.cos((z_green[1] - z_green[0]) * d["two_t"])), color=INK, ls="--", lw=0.9, label=r"$[1 + \cos(\omega_- t)]/2$")
    axes[1].set_xlabel(r"time $[10^3 J^{-1}]$")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncols=3, fontsize=7)
    return fig, {
        "one_emitter_omega0_green_exact_three_level": [float(omega_green), float(omega_exact), float(omega_three_level)],
        "one_emitter_population_period": float(math.pi / omega_exact),
        "one_emitter_trivial_min_population": float(d["one_trivial_emitter"].min()),
        "one_emitter_topological_min_population": float(d["one_topological_emitter"].min()),
        "two_emitter_trivial_coupling_markov_exact": d["two_coupling"].tolist(),
        "two_emitter_trivial_max_transfer": float(d["two_trivial"][:, 1].max()),
        "two_emitter_topological_poles_green": z_green.tolist(),
        "two_emitter_topological_poles_exact": z_exact.tolist(),
        "two_emitter_topological_max_transfer": float(d["two_topological"][:, 1].max()),
    }


FIGURES = {
    "2": (compute_fig2, plot_fig2),
    "3": (compute_fig3, plot_fig3),
    "4": (compute_fig4, plot_fig4),
    "5": (compute_fig5, plot_fig5),
    "S2": (compute_figS2, plot_figS2),
    "S3": (compute_figS3, plot_figS3),
    "S4": (compute_figS4, plot_figS4),
    "S5": (compute_figS5, plot_figS5),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce arXiv:1811.04390 (Figs. 2-5, S2-S5).")
    parser.add_argument("--figures", default=",".join(FIGURES), help="Comma-separated subset of " + ",".join(FIGURES))
    parser.add_argument("--plot-only", action="store_true", help="Re-render figures from cached data/*.nc.")
    parser.add_argument("--compute-only", action="store_true", help="Write data/*.nc without rendering (no pdftoppm needed).")
    parser.add_argument("--force", action="store_true", help="Recompute even if cached data exists.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = DATA_DIR / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    with jax.enable_x64():
        for name in args.figures.split(","):
            compute, plot = FIGURES[name]
            data_path = DATA_DIR / f"fig{name}.nc"
            if not args.plot_only and (args.force or not data_path.exists()):
                t0 = time.perf_counter()
                write_arrays(data_path, compute(), DIMS[name])
                print(f"Fig. {name}: computed in {time.perf_counter() - t0:.1f} s", flush=True)
            if args.compute_only:
                continue
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            with ng.plotting.style():
                fig, summary[f"fig{name}"] = plot(read_arrays(data_path, as_dict=True), plt)
                ng.plotting.savefig(
                    fig,
                    HERE / f"repro_1811_fig{name}.pdf",
                    webp=ASSETS_DIR / f"repro_1811_fig{name}.webp",
                    dpi=180,
                    close=True,
                )
            print(f"Fig. {name}: {json.dumps(summary[f'fig{name}'])}", flush=True)
    if not args.compute_only:
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
