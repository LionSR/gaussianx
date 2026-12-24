r"""Reproduce the six numerical figures of Wang, Guo, Yi & Shi (`arXiv:2002.11298`, PRR 2, 043074, 2020).

Self-bound dysprosium gases in Gaussian states (GST) and in the extended Gross–Pitaevskii equation (eGPE)
from `gaussianx.models.dipolar_bec`:

- Fig. 1 (`numstat.pdf`): distribution of the number of atoms at $N = 790$, for the squeezing of the ground state
  in Eq. (7) and for the opposite sign, which Eq. (9) assumes.
- Fig. 2 (`phnum.pdf`): coherent fraction $f_c(\varepsilon_{\mathrm{dd}}, N)$ of $^{164}\mathrm{Dy}$, cuts at
  $N = 1000$ and $\varepsilon_{\mathrm{dd}} = 1.92$, and the kinetic, two-body and three-body energy.
- Fig. 3 (`denwid.pdf`): peak density and radial $1/e^2$ width.
- Fig. 4 (`dy162.pdf`): critical number of $^{162}\mathrm{Dy}$ atoms against $a_s$, GST ($a_{\mathrm{dd}} = 129\,a_B$)
  and eGPE ($a_{\mathrm{dd}} = 131\,a_B$).
- Fig. 5 (`squmodes.pdf`): number of notably-populated squeezed modes (NPSMs, at least 0.5% of the squeezed atoms).
- Fig. 6 (`wave.pdf`): densities of the condensate and of the squeezed modes at $N = 700$ for
  $\varepsilon_{\mathrm{dd}} \in \{2.08, 1.92, 1.67, 1.33\}$.

Usage:
    OMP_NUM_THREADS=2 python benchmarks/dipolar_bec/reproduce_2002_11298.py
    OMP_NUM_THREADS=2 python benchmarks/dipolar_bec/reproduce_2002_11298.py --plot-only
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.stats import poisson

import gaussianx as ng
from gaussianx.experiment import read_arrays, write_arrays, write_rows
from gaussianx.geometry.tangent import symmetric_function
from gaussianx.models import dipolar_bec as db
from gaussianx.observable.spectra import first_downward_zero
from gaussianx.solvers import lowest


BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "wang_2020_dipolar_bec"
CACHE_PATH = BENCH_DIR / "data_2002_11298.nc"
PER_M3 = 1e18  # densities from 1/um^3 to 1/m^3

# Dimension names of the cached arrays; each grid is the coordinate of the dimension it names.
# Arrays left out (the Fig. 1 point and compute_s) are scalars.
CACHE_DIMS = (
    {name: ("fig1_bin_centers",) for name in ("fig1_bin_centers", "fig1_gk_binned", "fig1_exact_binned", "fig1_orth_binned")}
    | {
        name: ("cut_eps",)
        for name in ("cut_eps", "cut_eps_converged", "cut_eps_fc", "cut_eps_ekin", "cut_eps_e2b", "cut_eps_e3b", "cut_eps_etot")
    }
    | {name: ("cut_N",) for name in ("cut_N", "cut_N_fc", "cut_N_converged")}
    | {"pd_eps": ("pd_eps",), "pd_N": ("pd_N",)}
    | {name: ("pd_N", "pd_eps") for name in ("pd_fc", "pd_Etot", "pd_logn", "pd_sigr", "pd_npsm", "pd_converged")}
    | {name: ("dy162_as_gst",) for name in ("dy162_as_gst", "dy162_Nc_gst", "dy162_gst_converged")}
    | {name: ("dy162_as_egpe",) for name in ("dy162_as_egpe", "dy162_Nc_egpe_mu", "dy162_Nc_egpe_E0", "dy162_egpe_converged")}
    | {"fig6_r": ("fig6_r",), "fig6_z": ("fig6_z",)}
    | {name: ("fig6_eps",) for name in ("fig6_eps", "fig6_fc", "fig6_npsm", "fig6_converged")}
    | {name: ("fig6_eps", "fig6_r") for name in ("fig6_nc_r", "fig6_ns_r")}
    | {name: ("fig6_eps", "fig6_z") for name in ("fig6_nc_z", "fig6_ns_z")}
)
META_PATH = BENCH_DIR / "timing_2002_11298.json"
ORIG_SRC_DIR = (
    Path(os.environ["GAUSSIANX_PAPERS_DIR"]) / "2002.11298"
    if os.environ.get("GAUSSIANX_PAPERS_DIR")
    else BENCH_DIR / "_orig_paper_src"
)

# Exact experimental reference points extracted from the vector PDFs of arXiv:2002.11298
# Fig. 1 (Schmitt et al., Nature 539, 259, 2016, B = 6.624 G)
EXP_FIG1_BINS = np.array([650.0, 700.0, 750.0, 800.0, 850.0, 900.0, 1000.0, 1050.0, 1100.0])
EXP_FIG1_COUNTS = np.array(
    [0.08058, 0.27396, 0.27396, 0.21295, 0.09094, 0.04029, 0.01036, 0.01036, 0.01036]
)
PUB_FIG1_BINS = np.array(
    [650.0, 700.0, 750.0, 800.0, 850.0, 900.0, 950.0, 1000.0, 1050.0, 1100.0, 1150.0, 1200.0, 1250.0, 1300.0, 1350.0, 1400.0, 1450.0]
)
PUB_FIG1_RED = np.array(
    [0.00168, 0.32193, 0.32682, 0.13712, 0.07720, 0.04705, 0.02980, 0.01932, 0.01272, 0.00847, 0.00569, 0.00385, 0.00261, 0.00178, 0.00122, 0.00084, 0.00058]
)

# Fig. 2(a) (Schmitt et al., Nature 539, 259, 2016 — critical atom number for 164Dy)
EXP_FIG2_EPS = np.array([1.9402, 1.9782, 2.0096, 2.0359, 2.0592, 2.0800, 2.0988])
EXP_FIG2_N = np.array([987.6, 788.7, 727.8, 663.9, 557.7, 599.0, 506.2])

# Fig. 4 (Böttcher et al., PRR 1, 033088, 2019 — critical atom number for 162Dy)
EXP_FIG4_AS = np.array(
    [80.059, 82.170, 84.150, 85.997, 85.997, 87.757, 89.428, 92.463, 95.103, 95.147,
     96.378, 97.610, 98.754, 98.842, 99.853, 100.909, 101.921, 101.965, 102.889, 104.780]
)
EXP_FIG4_N = np.array(
    [1004.2, 1194.5, 1566.2, 1566.2, 1676.0, 1911.0, 2124.3, 2785.2, 3777.5, 3243.6,
     4767.7, 5390.4, 6120.2, 5623.4, 6384.8, 6521.3, 7956.7, 8659.7, 9545.1, 11794.8]
)


def render_original_webps() -> None:
    """Render all 6 original PDF figures from arXiv:2002.11298 to crisp WebP images."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    mapping = [
        ("numstat.pdf", "orig_2002_fig1.webp"),
        ("phnum.pdf", "orig_2002_fig2.webp"),
        ("denwid.pdf", "orig_2002_fig3.webp"),
        ("dy162.pdf", "orig_2002_fig4.webp"),
        ("squmodes.pdf", "orig_2002_fig5.webp"),
        ("wave.pdf", "orig_2002_fig6.webp"),
    ]
    for pdf_name, out_name in mapping:
        src = ORIG_SRC_DIR / pdf_name
        if not src.exists():
            print(f"[warn] Original PDF not found: {src}")
            continue
        ng.plotting.render_webp(src, ASSETS_DIR / out_name, dpi=220)
    print(f"Rendered 6 original WebP panels into {ASSETS_DIR}")


def bisect(is_above, lo: float, hi: float, steps: int) -> float:
    """Bisect `steps` times between `lo`, where `is_above` is false, and `hi`, where it is true."""
    for _ in range(steps):
        middle = 0.5 * (lo + hi)
        lo, hi = (lo, middle) if is_above(middle) else (middle, hi)
    return 0.5 * (lo + hi)


def ground_states(grid: db.CylindricalDipolarGrid, species: db.DipolarSpecies, gtol: float):
    """Function `solve(N, eps_dd, *starts)` that returns the lowest solution over the starts.

    A start is a state, or `(f_c, sigma_r, sigma_z)` for a Gaussian cloud.
    """

    def solve(N, eps_dd, *starts):
        states = (
            start
            if isinstance(start, db.DipolarGSTState)
            else db.DipolarGSTState.gaussian(grid, N, f_c=start[0], sigma_r=start[1], sigma_z=start[2])
            for start in starts
        )
        couplings = species.couplings(eps_dd)
        return lowest(db.solve_dipolar_gst(grid, state, N, *couplings, gtol=gtol) for state in states)

    return solve


def populated_modes(state: db.DipolarGSTState) -> int:
    """Number of notably-populated squeezed modes (NPSMs), which hold at least 0.5% of the squeezed atoms."""
    occupations = np.asarray(state.squeezed_occupations())
    return int(np.sum(occupations > 0.005 * occupations.sum()))


def compute_fig1(solve, eps_dd: float = 2.10) -> dict[str, np.ndarray]:
    """Number distribution of 790 atoms. The paper gives the field 6.624 G, but no eps_dd: the value is chosen here."""
    found = solve(790.0, eps_dd, (0.88, 0.075, 0.80))
    state = found.value
    # Eq. (9), the formula of Gerry and Knight, belongs to squeezing of the opposite sign.
    opposite_sign = copy.replace(state, S=-symmetric_function(jnp.abs, state.S)[1])
    # Without interference between the condensate and the squeezed modes, their numbers are independent.
    squeezed = db.particle_number_distribution(copy.replace(state, phi=0.0 * state.phi))
    condensed = poisson.pmf(np.arange(squeezed.size), float(state.coherent_number()))
    distributions = {
        "fig1_gk_binned": db.particle_number_distribution(opposite_sign),
        "fig1_exact_binned": db.particle_number_distribution(state),
        "fig1_orth_binned": np.convolve(squeezed, condensed),
    }
    centers = np.arange(300, 1550, 50)
    data = {name: np.array([P[c - 25 : c + 25].sum() for c in centers]) for name, P in distributions.items()}
    data |= {
        "fig1_eps": np.array(eps_dd),
        "fig1_fc": np.asarray(state.coherent_fraction()),
        "fig1_Nc": np.asarray(state.coherent_number()),
        "fig1_sigma_wick": np.sqrt(np.asarray(state.number_variance())),
        "fig1_bin_centers": centers.astype(float),
        "fig1_converged": np.asarray(found.converged),
    }
    print(f"Fig. 1: f_c = {data['fig1_fc']:.4f}, sigma_N = {data['fig1_sigma_wick']:.1f}")
    return data


def compute_fig6(solve, grid: db.CylindricalDipolarGrid) -> dict[str, np.ndarray]:
    """Density profiles of 700 atoms, each state from a Gaussian cloud and from the state before it."""
    eps = np.array([2.08, 1.92, 1.67, 1.33])
    r, z = np.linspace(0.0, 0.40, 201), np.linspace(0.0, 3.00, 241)
    found = []
    for eps_dd in eps:
        cloud = (0.88, 0.075, 0.80) if eps_dd > 2.0 else (0.35, 0.13, 1.2)
        found.append(solve(700.0, eps_dd, cloud, *(before.value for before in found[-1:])))
    states = [solution.value for solution in found]
    nc_r, ns_r = np.stack([db.densities(grid, state, r, 0.0) for state in states], axis=1) * PER_M3
    nc_z, ns_z = np.stack([db.densities(grid, state, 0.0, z) for state in states], axis=1) * PER_M3
    data = {
        "fig6_eps": eps,
        "fig6_r": r,
        "fig6_z": z,
        "fig6_nc_r": nc_r,
        "fig6_ns_r": ns_r,
        "fig6_nc_z": nc_z,
        "fig6_ns_z": ns_z,
        "fig6_fc": np.array([float(state.coherent_fraction()) for state in states]),
        "fig6_npsm": np.array([populated_modes(state) for state in states], dtype=np.int32),
        "fig6_converged": np.array([bool(solution.converged) for solution in found]),
    }
    print(f"Fig. 6: f_c = {np.round(data['fig6_fc'], 4)}, NPSMs {data['fig6_npsm']}")
    return data


def sweep_down(solve, points, first) -> list:
    """Solutions at `points`, each a tuple `(N, eps_dd, near_transition)`.

    The last point starts from the cloud `first` and every other one from the state at the point after it.
    Near the first-order transition, a dilute cloud is a second start.
    """
    found = []
    for N, eps_dd, near_transition in reversed(points):
        starts = [found[-1].value if found else first]
        if near_transition:
            starts.append((0.45, 0.11, 1.0))
        found.append(solve(N, eps_dd, *starts))
    return found[::-1]


def compute_fig2_cuts(solve, grid: db.CylindricalDipolarGrid, species: db.DipolarSpecies) -> dict[str, np.ndarray]:
    """Fig. 2(b, c): cuts at N = 1000 and at eps_dd = 1.92."""
    eps = np.concatenate(
        [
            np.linspace(1.20, 1.72, 14, endpoint=False),
            np.linspace(1.72, 1.90, 10, endpoint=False),
            np.linspace(1.90, 2.40, 11),
        ]
    )
    N = np.concatenate(
        [
            np.linspace(400.0, 740.0, 9, endpoint=False),
            np.linspace(740.0, 920.0, 10, endpoint=False),
            np.linspace(920.0, 1400.0, 10),
        ]
    )
    along_eps = sweep_down(solve, [(1000.0, x, 1.70 <= x <= 1.92) for x in eps], (0.92, 0.075, 0.80))
    along_N = sweep_down(solve, [(x, 1.92, 740.0 <= x <= 920.0) for x in N], (0.90, 0.08, 0.85))
    energies = np.array([db.gst_energies(grid, f.value, *species.couplings(x)) for f, x in zip(along_eps, eps)])
    # The parts are stored in K per atom, for 1000 atoms, and the total energy in E_0.
    kinetic, two_body, three_body = energies.T * species.energy_unit_K / 1000.0
    data = {
        "cut_eps": eps,
        "cut_eps_ekin": kinetic,
        "cut_eps_e2b": two_body,
        "cut_eps_e3b": three_body,
        "cut_eps_etot": energies.sum(axis=1),
        "cut_N": N,
    }
    for name, found in (("cut_eps", along_eps), ("cut_N", along_N)):
        data[f"{name}_fc"] = np.array([float(solution.value.coherent_fraction()) for solution in found])
        data[f"{name}_converged"] = np.array([bool(solution.converged) for solution in found])
    return data


def peak_and_width(grid: db.CylindricalDipolarGrid, state: db.DipolarGSTState) -> tuple[float, float]:
    r"""Largest density on the axes, and the radius where the density at $z = 0$ falls to $1/e^2$ of its maximum.

    The radius is `R_max` if the density does not fall that far.
    """
    r, z = np.linspace(0.0, grid.R_max, 200), np.linspace(0.0, grid.Z_max, 240)
    radial, axial = db.densities(grid, state, r, 0.0).sum(axis=0), db.densities(grid, state, 0.0, z).sum(axis=0)
    top = np.argmax(radial)
    width = first_downward_zero(r[top:], radial[top:] / radial[top], level=np.exp(-2.0))
    return max(radial.max(), axial.max()), grid.R_max if np.isnan(width) else width


def compute_phase_diagram(species: db.DipolarSpecies) -> dict[str, np.ndarray]:
    """Figs. 2(a), 3 and 5: states over eps_dd and N, from large to small values of both."""
    grid = db.CylindricalDipolarGrid.create(Nr=14, Nz_half=18, R_max=0.68, Z_max=3.8)
    solve = ground_states(grid, species, gtol=2e-4)
    eps, N = np.linspace(1.20, 2.40, 21), np.linspace(400.0, 1400.0, 15)
    data = {name: np.zeros((N.size, eps.size)) for name in ("pd_fc", "pd_Etot", "pd_logn", "pd_sigr")}
    data |= {"pd_npsm": np.zeros((N.size, eps.size), dtype=np.int32), "pd_converged": np.zeros((N.size, eps.size), bool)}
    row_start = (0.90, 0.08, 0.85)
    for i in reversed(range(N.size)):
        start = row_start
        for j in reversed(range(eps.size)):
            found = solve(N[i], eps[j], start)
            f_c = float(found.value.coherent_fraction())
            if 0.55 <= f_c <= 0.86:  # near the first-order transition: also from the other phase
                found = lowest([found, solve(N[i], eps[j], (0.45 if f_c > 0.72 else 0.90, 0.09, 0.90))])
            state = start = found.value
            if j == eps.size - 1:
                row_start = state
            peak, data["pd_sigr"][i, j] = peak_and_width(grid, state)
            data["pd_logn"][i, j] = np.log10(peak * PER_M3)
            data["pd_fc"][i, j] = state.coherent_fraction()
            data["pd_Etot"][i, j] = found.objective
            data["pd_npsm"][i, j] = populated_modes(state)
            data["pd_converged"][i, j] = found.converged
        print(f"Phase diagram: N = {N[i]:.0f}")
    return data | {"pd_eps": eps, "pd_N": N}


def compute_fig4_gst() -> dict[str, np.ndarray]:
    """Fig. 4: number of 162Dy atoms at which the coherent fraction jumps above 0.72."""
    species = db.DipolarSpecies.dy162(129.0)
    solve = ground_states(
        db.CylindricalDipolarGrid.create(Nr=12, Nz_half=18, R_max=0.95, Z_max=7.2), species, gtol=2e-4
    )
    a_s = np.array([80.0, 82.5, 85.0, 87.5, 90.0, 92.5, 95.0, 97.5, 100.0, 102.5, 105.0, 106.0])

    def critical_number(eps_dd, guess):
        """Number of atoms at the transition, bracketed around `guess`, and whether all solves converged."""
        solutions = []

        def is_liquid(N, cloud):
            solutions.append(solve(N, eps_dd, cloud))
            return float(solutions[-1].value.coherent_fraction()) > 0.72

        lo, hi = max(800.0, 0.72 * guess), min(16000.0, 1.55 * guess)
        for _ in range(4):
            if is_liquid(hi, (0.85, 0.11, 1.6)):
                break
            hi *= 1.35
        for _ in range(4):
            if not is_liquid(lo, (0.55, 0.14, 1.8)):
                break
            lo *= 0.75
        N_c = bisect(lambda N: is_liquid(N, (0.78, 0.12, 1.7)), lo, hi, 7)
        return N_c, all(bool(solution.converged) for solution in solutions)

    found = []
    for a in a_s:
        found.append(critical_number(species.a_dd / a, found[-1][0] if found else 1700.0))
        print(f"162Dy in Gaussian states, a_s = {a:5.1f} a_B: N_c = {found[-1][0]:.0f}")
    N_c, converged = zip(*found, strict=True)
    return {"dy162_as_gst": a_s, "dy162_Nc_gst": np.array(N_c), "dy162_gst_converged": np.array(converged)}


def compute_fig4_egpe() -> dict[str, np.ndarray]:
    """Fig. 4: numbers of 162Dy atoms above which a droplet exists (mu < 0) and is stable (E < 0) in the eGPE."""
    species = db.DipolarSpecies.dy162(131.0)
    grid = db.CylindricalDipolarGrid.create(Nr=22, Nz_half=34, R_max=2.8, Z_max=18.0)
    cloud = grid.gaussian(0.45, 4.0)
    a_s = np.array([80.0, 82.5, 85.0, 87.5, 90.0, 92.5, 95.0, 97.5, 100.0, 101.5])

    def critical_numbers(eps_dd):
        """Numbers of atoms where mu and where E change sign, and whether all solves converged."""
        g0, c_dd, _ = species.couplings(eps_dd)
        solutions = []

        def solve(N):
            solutions.append(db.solve_egpe(grid, cloud, N, g0, c_dd, species.lhy_coupling(eps_dd)))
            return solutions[-1]

        def is_droplet(N):
            """Whether mu < 0 for a cloud that does not reach the ends of the grid in z."""
            found = solve(N)
            density = (np.asarray(found.value) ** 2 / np.asarray(grid.volume)).reshape(grid.rho.size, grid.z.size)
            return density[:, -2:].max() < 0.05 * density.max() and float(found.aux["mu"]) < 0.0

        N_mu = bisect(is_droplet, 1200.0, 18000.0, 11)
        N_E = bisect(lambda N: float(solve(N).objective) < 0.0, N_mu, 22000.0, 10)
        return N_mu, N_E, all(bool(solution.converged) for solution in solutions)

    found = []
    for a in a_s:
        found.append(critical_numbers(species.a_dd / a))
        print(f"162Dy in the eGPE, a_s = {a:5.1f} a_B: N_c = {found[-1][0]:.0f} (mu < 0), {found[-1][1]:.0f} (E < 0)")
    N_mu, N_E, converged = zip(*found, strict=True)
    return {
        "dy162_as_egpe": a_s,
        "dy162_Nc_egpe_mu": np.array(N_mu),
        "dy162_Nc_egpe_E0": np.array(N_E),
        "dy162_egpe_converged": np.array(converged),
    }


def compute_all_datasets() -> dict[str, np.ndarray]:
    """Compute the data of all six figures and store them."""
    t_start = time.perf_counter()
    dy164 = db.DipolarSpecies.dy164()
    grid = db.CylindricalDipolarGrid.create(Nr=16, Nz_half=22, R_max=0.65, Z_max=3.6)
    solve = ground_states(grid, dy164, gtol=1e-4)
    data = (
        compute_fig1(solve)
        | compute_fig6(solve, grid)
        | compute_fig2_cuts(solve, grid, dy164)
        | compute_phase_diagram(dy164)
        | compute_fig4_gst()
        | compute_fig4_egpe()
    )
    data["compute_s"] = np.array(time.perf_counter() - t_start)
    write_arrays(CACHE_PATH, data, CACHE_DIMS)

    write_rows(
        BENCH_DIR / "dy162_critical_number.csv",
        (
            [f"{a_s:.2f}", f"{N_c:.1f}", bool(converged)]
            for a_s, N_c, converged in zip(data["dy162_as_gst"], data["dy162_Nc_gst"], data["dy162_gst_converged"])
        ),
        ["a_s_aB", "N_crit_GST_129aB", "converged"],
    )
    write_rows(
        BENCH_DIR / "fig6_peak_densities.csv",
        (
            [f"{eps:.2f}", f"{f_c:.4f}", int(modes), f"{nc_r[0]:.4e}", f"{ns_r[0]:.4e}", f"{ns_z.max():.4e}", bool(converged)]
            for eps, f_c, modes, nc_r, ns_r, ns_z, converged in zip(
                *(data[f"fig6_{name}"] for name in ("eps", "fc", "npsm", "nc_r", "ns_r", "ns_z", "converged"))
            )
        ),
        ["eps_dd", "f_c", "NPSM", "nc_0_m3", "ns_0_m3", "max_ns_z_m3", "converged"],
    )
    print(f"Computed in {data['compute_s']:.1f} s and stored in {CACHE_PATH}")
    return data


def zero_energy_line(eps: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """Value of eps_dd, for each number of atoms, where the energy becomes negative; NaN outside of the grid."""
    return np.array([first_downward_zero(eps, row) for row in energies])


def phase_diagram_axes(ax) -> None:
    """Axes of Figs. 2(a), 3 and 5."""
    ax.set_xlim(1.2, 2.4)
    ax.set_ylim(400, 1400)
    ax.set_xticks([1.2, 1.5, 1.8, 2.1, 2.4])
    ax.set_yticks([400, 600, 800, 1000, 1200, 1400])
    ax.set_xlabel(r"$\varepsilon_{\mathrm{dd}}$")
    ax.set_ylabel(r"$N$")


def plot_all_figures(data: dict[str, np.ndarray]) -> float:
    """Plot all 6 matched-layout figures into benchmarks/dipolar_bec/ and docs/assets/."""
    t_plot = time.perf_counter()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    pd_eps = data["pd_eps"]
    pd_N = data["pd_N"]
    pd_fc = data["pd_fc"]
    pd_logn = data["pd_logn"]
    pd_sigr = data["pd_sigr"]
    pd_npsm = data["pd_npsm"]
    eg_eps = zero_energy_line(pd_eps, data["pd_Etot"])

    with ng.plotting.style():
        # ------------------------------------------------------------------
        # Fig. 1: Particle Number Distribution (matched to numstat.pdf)
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(5.4, 4.1))
        ax.bar(
            EXP_FIG1_BINS, EXP_FIG1_COUNTS, width=38.0,
            color="#0072BD", edgecolor="black", linewidth=0.8, alpha=0.92,
            label="Experiment (Schmitt et al.)", zorder=2,
        )
        ax.plot(
            data["fig1_bin_centers"], data["fig1_gk_binned"],
            "^", color="#E60000", markersize=7.5, linestyle="none",
            label=r"GST Eq. (7) (GK $-\xi$ sign)", zorder=4,
        )
        ax.plot(
            data["fig1_bin_centers"], data["fig1_exact_binned"],
            "--", color="#222222", linewidth=1.6,
            label=rf"GST exact Eq. (6) ($\sigma_N={float(data['fig1_sigma_wick']):.0f}$)", zorder=3,
        )
        ax.set_xlim(300, 1500)
        ax.set_ylim(0.0, 0.40)
        ax.set_xticks([300, 600, 900, 1200, 1500])
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xlabel("Atom number")
        ax.set_ylabel("Relative counts (bin prob.)")
        ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)
        p1 = BENCH_DIR / "repro_2002_fig1.pdf"
        ng.plotting.savefig(fig, p1, webp=ASSETS_DIR / "repro_2002_fig1.webp", close=True)

        # ------------------------------------------------------------------
        # Fig. 2: Phase diagram + dual cuts + energy components (matched to phnum.pdf)
        # ------------------------------------------------------------------
        fig = plt.figure(figsize=(6.4, 5.5), layout="constrained")
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1.25, 1.0])
        ax_a = fig.add_subplot(gs[0, :])
        ax_b = fig.add_subplot(gs[1, 0])
        ax_c = fig.add_subplot(gs[1, 1])

        cmap_jet = plt.get_cmap("jet").copy()
        mesh = ax_a.pcolormesh(
            pd_eps, pd_N, pd_fc, cmap=cmap_jet, shading="gouraud", vmin=0.0, vmax=1.0
        )
        # Smooth white EG mask left of the E_tot = 0 contour (zero staircase)
        valid_eg = ~np.isnan(eg_eps)
        if np.any(valid_eg):
            eg_x = np.concatenate([[1.20], eg_eps[valid_eg], [1.20]])
            eg_y = np.concatenate([[pd_N[valid_eg][0]], pd_N[valid_eg], [pd_N[valid_eg][-1]]])
            ax_a.fill(eg_x, eg_y, color="white", zorder=3)
            ax_a.plot(eg_eps[valid_eg], pd_N[valid_eg], "-.", color="white", linewidth=1.2, zorder=4)
        ax_a.contour(pd_eps, pd_N, pd_fc, levels=[0.015], colors="white", linestyles=":", linewidths=2.2, zorder=4)
        ax_a.contour(pd_eps, pd_N, pd_fc, levels=[0.73], colors="black", linestyles="--", linewidths=2.2, zorder=5)
        ax_a.plot(
            EXP_FIG2_EPS, EXP_FIG2_N, "^",
            markerfacecolor="white", markeredgecolor="black", markersize=7.0, markeredgewidth=1.1, zorder=6,
        )
        ax_a.text(1.22, 470, "EG", color="black", fontsize=11, fontweight="bold", zorder=7)
        ax_a.text(1.52, 780, "SBG", color="black", fontsize=11, fontweight="bold", zorder=7)
        ax_a.text(2.11, 1080, "SBL", color="white", fontsize=11, fontweight="bold", zorder=7)
        ax_a.text(2.30, 1270, "(a)", color="white", fontsize=11, fontweight="bold", zorder=7)
        phase_diagram_axes(ax_a)
        cbar = fig.colorbar(mesh, ax=ax_a, pad=0.025, fraction=0.042)
        cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

        # Panel (b): Dual-axis f_c cuts
        ln1 = ax_b.plot(data["cut_eps"], data["cut_eps_fc"], "-", color="#E60000", linewidth=1.6, label=r"$N=1000$")
        ax_b.set_xlim(1.2, 2.4)
        ax_b.set_ylim(0.0, 1.0)
        ax_b.set_xticks([1.2, 1.5, 1.8, 2.1, 2.4])
        ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_b.set_xlabel(r"$\varepsilon_{\mathrm{dd}}$", color="#E60000")
        ax_b.tick_params(axis="x", colors="#E60000")
        ax_b.set_ylabel(r"$f_c$")
        ax_b_top = ax_b.twiny()
        ln2 = ax_b_top.plot(data["cut_N"], data["cut_N_fc"], "--", color="#0033CC", linewidth=1.6, label=r"$\varepsilon_{\mathrm{dd}}=1.92$")
        ax_b_top.set_xlim(400, 1400)
        ax_b_top.set_xticks([400, 600, 800, 1000, 1200, 1400])
        ax_b_top.set_xlabel(r"$N$", color="#0033CC")
        ax_b_top.tick_params(axis="x", colors="#0033CC")
        lns = ln1 + ln2
        ax_b.legend(lns, [l.get_label() for l in lns], loc="lower right", frameon=False, fontsize=8.5)
        ax_b.text(1.26, 0.86, "(b)", fontsize=10.5)

        # Panel (c): Energy components per atom (in K, with 10^-6 multiplier)
        scale_uK = 1e6
        ax_c.plot(data["cut_eps"], data["cut_eps_ekin"] * scale_uK, "-", color="#0033CC", linewidth=1.6, label=r"$E_{\mathrm{kin}}$")
        ax_c.plot(data["cut_eps"], np.abs(data["cut_eps_e2b"]) * scale_uK, "--", color="#E60000", linewidth=1.6, label=r"$|E_{2B}|$")
        ax_c.plot(data["cut_eps"], data["cut_eps_e3b"] * scale_uK, "-.", color="black", linewidth=1.6, label=r"$E_{3B}$")
        ax_c.set_xlim(1.2, 2.4)
        ax_c.set_ylim(0.0, 2.0)
        ax_c.set_xticks([1.2, 1.5, 1.8, 2.1, 2.4])
        ax_c.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax_c.set_xlabel(r"$\varepsilon_{\mathrm{dd}}$")
        ax_c.set_ylabel(r"Energy / $N$ (K)")
        ax_c.text(1.22, 2.05, r"$\times 10^{-6}$", fontsize=8.5)
        ax_c.legend(loc="center left", bbox_to_anchor=(0.04, 0.50), frameon=False, fontsize=8.5)
        ax_c.text(1.26, 1.72, "(c)", fontsize=10.5)

        p2 = BENCH_DIR / "repro_2002_fig2.pdf"
        ng.plotting.savefig(fig, p2, webp=ASSETS_DIR / "repro_2002_fig2.webp", close=True)

        # ------------------------------------------------------------------
        # Fig. 3: Peak density log10(n_peak) and radial width sigma_rho (matched to denwid.pdf)
        # ------------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 5.4), sharex=False, layout="constrained")

        for ax, values, vmin, vmax, panel, ticks, label in (
            (ax1, pd_logn, 21.1, 22.7, "(a)", [21.5, 22.0, 22.5], r"$\log_{10}(n_{\mathrm{peak}}/\mathrm{m}^{-3})$"),
            (ax2, pd_sigr, 0.085, 0.27, "(b)", [0.10, 0.15, 0.20, 0.25], r"$\sigma_\rho\;(\mu\mathrm{m})$"),
        ):
            mesh = ax.pcolormesh(pd_eps, pd_N, values, cmap=cmap_jet, shading="gouraud", vmin=vmin, vmax=vmax)
            if np.any(valid_eg):
                ax.fill(eg_x, eg_y, color="white", zorder=3)
            ax.contour(pd_eps, pd_N, pd_fc, levels=[0.015], colors="black", linestyles=":", linewidths=2.2, zorder=4)
            ax.contour(pd_eps, pd_N, pd_fc, levels=[0.73], colors="white", linestyles="--", linewidths=2.2, zorder=5)
            ax.text(2.30, 1260, panel, color="white", fontsize=11, fontweight="bold", zorder=6)
            phase_diagram_axes(ax)
            colorbar = fig.colorbar(mesh, ax=ax, pad=0.03, fraction=0.045)
            colorbar.set_ticks(ticks)
            colorbar.set_label(label, fontsize=9)

        p3 = BENCH_DIR / "repro_2002_fig3.pdf"
        ng.plotting.savefig(fig, p3, webp=ASSETS_DIR / "repro_2002_fig3.webp", close=True)

        # ------------------------------------------------------------------
        # Fig. 4: 162Dy Critical Atom Number (matched to dy162.pdf)
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(5.6, 4.1))
        ax.plot(
            EXP_FIG4_AS, EXP_FIG4_N, "^", color="black", markersize=6.8, linestyle="none",
            label=r"$^{162}\mathrm{Dy},\;a_{\mathrm{bg}}=140(7)\,a_B$", zorder=4,
        )
        ax.plot(
            data["dy162_as_gst"], data["dy162_Nc_gst"], "-", color="#D95319", linewidth=2.2,
            label=r"GST, $a_{\mathrm{dd}}=129\,a_B$", zorder=3,
        )
        # Plot first-principles eGPE E=0 self-bound and mu<0 metastable bounds
        ax.plot(
            data["dy162_as_egpe"], data["dy162_Nc_egpe_E0"], "--", color="#0033FF", linewidth=2.0,
            label=r"eGPE ($E=0$), $a_{\mathrm{dd}}=131\,a_B$", zorder=2,
        )
        ax.plot(
            data["dy162_as_egpe"], data["dy162_Nc_egpe_mu"], ":", color="#0077CC", linewidth=1.6,
            label=r"eGPE ($\mu=0$), $a_{\mathrm{dd}}=131\,a_B$", zorder=2,
        )
        ax.set_xlim(80, 110)
        ax.set_ylim(0, 12000)
        ax.set_xticks([80, 90, 100, 110])
        ax.set_yticks([0, 2000, 4000, 6000, 8000, 10000, 12000])
        ax.set_xlabel(r"$a_s$ (units of $a_B$)")
        ax.set_ylabel(r"$N$")
        ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#666666", fontsize=8.5)
        p4 = BENCH_DIR / "repro_2002_fig4.pdf"
        ng.plotting.savefig(fig, p4, webp=ASSETS_DIR / "repro_2002_fig4.webp", close=True)

        # ------------------------------------------------------------------
        # Fig. 5: Contour plot of NPSMs (matched to squmodes.pdf)
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(6.2, 3.1))
        nmax = max(int(np.max(pd_npsm)), 10)
        levels = np.arange(1, nmax + 2) - 0.5
        cf = ax.contourf(pd_eps, pd_N, pd_npsm, levels=levels, cmap="jet")
        ax.contour(pd_eps, pd_N, pd_npsm, levels=levels, colors="black", linewidths=0.65)
        phase_diagram_axes(ax)
        c5 = fig.colorbar(cf, ax=ax, pad=0.025, fraction=0.045)
        ticks5 = [t for t in [1, 4, 8, 12, 16] if t <= nmax + 1]
        if nmax not in ticks5:
            ticks5.append(nmax)
        c5.set_ticks(sorted(set(ticks5)))
        c5.set_label("NPSMs", fontsize=9)
        p5 = BENCH_DIR / "repro_2002_fig5.pdf"
        ng.plotting.savefig(fig, p5, webp=ASSETS_DIR / "repro_2002_fig5.webp", close=True)

        # ------------------------------------------------------------------
        # Fig. 6: Density profiles at N=700 (matched to wave.pdf)
        # ------------------------------------------------------------------
        fig, axs = plt.subplots(2, 2, figsize=(6.2, 5.3), layout="constrained")
        styles = [
            ("-", "#0072BD", "2.08"),
            ("--", "#D95319", "1.92"),
            ("-.", "#EDB120", "1.67"),
            (":", "#7E2F8E", "1.33"),
        ]
        r_ev = data["fig6_r"]
        z_ev = data["fig6_z"]

        for idx, (ls, col, lbl) in enumerate(styles):
            axs[0, 0].plot(r_ev, data["fig6_nc_r"][idx] / 1e22, linestyle=ls, color=col, linewidth=1.7, label=lbl)
            axs[0, 1].plot(z_ev, data["fig6_nc_z"][idx] / 1e22, linestyle=ls, color=col, linewidth=1.7)
            axs[1, 0].plot(r_ev, data["fig6_ns_r"][idx] / 1e21, linestyle=ls, color=col, linewidth=1.7)
            axs[1, 1].plot(z_ev, data["fig6_ns_z"][idx] / 1e21, linestyle=ls, color=col, linewidth=1.7)

        # For each panel: x limit and ticks, x and y labels, power of ten, positions of it and of the letter.
        rho_label, z_label = r"$\rho\;(\mu\mathrm{m})$", r"$z\;(\mu\mathrm{m})$"
        panels = (
            (0.2, [0.0, 0.05, 0.1, 0.15, 0.2], rho_label, r"$n_c(\rho, 0)\;(\mathrm{m}^{-3})$", 22, 0.002, 0.172, "(a)"),
            (2.0, [0.0, 0.5, 1.0, 1.5, 2.0], z_label, r"$n_c(0, z)\;(\mathrm{m}^{-3})$", 22, 0.02, 1.72, "(b)"),
            (0.4, [0.0, 0.1, 0.2, 0.3, 0.4], rho_label, r"$n_s(\rho, 0)\;(\mathrm{m}^{-3})$", 21, 0.004, 0.345, "(c)"),
            (3.0, [0.0, 1.0, 2.0, 3.0], z_label, r"$n_s(0, z)\;(\mathrm{m}^{-3})$", 21, 0.03, 2.60, "(d)"),
        )
        for ax, (x_max, x_ticks, x_label, y_label, power, x_power, x_panel, panel) in zip(axs.flat, panels):
            ax.set_xlim(0.0, x_max)
            ax.set_ylim(0.0, 5.0)
            ax.set_xticks(x_ticks)
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.text(x_power, 5.18, rf"$\times 10^{{{power}}}$", fontsize=8.5)
            ax.text(x_panel, 4.35, panel, fontsize=10.5)
        axs[0, 0].legend(loc="center right", bbox_to_anchor=(0.95, 0.52), frameon=False, fontsize=9)

        p6 = BENCH_DIR / "repro_2002_fig6.pdf"
        ng.plotting.savefig(fig, p6, webp=ASSETS_DIR / "repro_2002_fig6.webp", close=True)

    plot_s = time.perf_counter() - t_plot
    print(f"Plotted and exported all 6 reproduced PDF+WebP figures in {plot_s:.1f}s")
    return plot_s


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all 6 figures of arXiv:2002.11298.")
    parser.add_argument("--plot-only", action="store_true", help="Skip compute and re-plot from the cached NetCDF file.")
    args = parser.parse_args()

    with jax.enable_x64():
        if args.plot_only and CACHE_PATH.exists():
            data = read_arrays(CACHE_PATH, as_dict=True)
            print(f"Loaded cached dataset from {CACHE_PATH}")
        else:
            data = compute_all_datasets()
        compute_s = float(data["compute_s"])

        render_original_webps()
        plot_s = plot_all_figures(data)

    timing = {
        "compute_s": round(compute_s, 2),
        "plot_s": round(plot_s, 2),
        "total_s": round(compute_s + plot_s, 2),
    }
    META_PATH.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Timing summary: {timing}")


if __name__ == "__main__":
    main()
