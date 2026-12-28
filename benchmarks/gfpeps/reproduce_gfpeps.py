r"""Gaussian fermionic projected entangled-pair states (PEPS): data and figures of three papers.

* C. V. Kraus, N. Schuch, F. Verstraete, and J. I. Cirac, *Fermionic Projected Entangled Pair States*,
  `arXiv:0904.4667`.
* T. B. Wahl, H.-H. Tu, N. Schuch, and J. I. Cirac, *Projected Entangled-Pair States Can Describe Chiral
  Topological States*, `arXiv:1308.0316`.
* T. B. Wahl, S. T. Haßler, H.-H. Tu, J. I. Cirac, and N. Schuch, *Symmetries and boundary theories for chiral
  Projected Entangled Pair States*, `arXiv:1405.0447`.

    python benchmarks/gfpeps/reproduce_gfpeps.py --stage run --workers 4
    python benchmarks/gfpeps/reproduce_gfpeps.py --stage collect  # the tables and the figures
    python benchmarks/gfpeps/reproduce_gfpeps.py --stage plot     # only the figures

`figures_gfpeps.py` draws the figures from the tables. `digitize_gfpeps.py` reads the published values, which
`agreement.csv` compares with ours.
"""

import copy
import math
from fractions import Fraction
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import t as student_t

from figures_gfpeps import AXES, FIGURES, SHEETS
from gaussianx import plotting, solvers
from gaussianx.experiment import Config, SweepOptions, make_files, read_data, records, run_cli
from gaussianx.experiment.digitize import polyline_distance
from gaussianx.models import gfpeps
from gaussianx.vqs import GaussianFPEPS, bloch_entropy, bloch_momenta, fhs_chern_number

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/kraus_wahl_gfpeps"
QUARTERS = (0.25, 0.5, 0.75)  # the values of λ, μ and η in the figures of arXiv:1405.0447
CHIRAL = partial(gfpeps.wahl_chiral_superconductor_gfpeps, 0.5)  # the state of its Figs. 2, 5, 9 and 10


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


class Superconductor(Config):
    """Lowest pure state of a chiral p-wave superconductor on 10 x 10 sites, from random starts."""

    chi: int
    starts: int = 20

    def compute(self, run) -> dict:
        momenta = bloch_momenta(10, 10, bc="APBC")
        H_bdg, hamiltonian = gfpeps.chiral_p_wave_hamiltonian_k(*momenta)
        exact = 0.5 * jnp.mean(jnp.linalg.eigvalsh(H_bdg)[..., 0])
        starts = [GaussianFPEPS.random(jax.random.key(seed), 1, self.chi) for seed in range(self.starts)]
        best = solvers.lowest(gfpeps.minimize_free_energy(hamiltonian, momenta, x, max_steps=2000) for x in starts)
        return {
            "E_gfpeps": best.objective,
            "E_exact": exact,
            "rel_err": (best.objective - exact) / abs(exact),
            "chern": round(float(best.value.chern_number(24))),
            "converged": best.converged,
        }


class Insulator(Config):
    """Lowest states of the Chern insulator on 10 x 10 sites, one for every Chern number that random starts reach."""

    chi: int = 2
    e_S: float = 1.0
    T: float = 0.0
    starts: int = 16

    def compute(self, run) -> dict:
        momenta = bloch_momenta(10, 10)
        _, hamiltonian = gfpeps.qwz_chern_hamiltonian_k(*momenta, e_S=self.e_S)
        exact = gfpeps.qwz_exact_observables(*momenta, e_S=self.e_S, T=self.T)
        F = exact["free_energy_per_site"]
        options = {"T": self.T, "symmetry": gfpeps.traceless_charge_symmetry(self.chi)}
        found = {}
        for seed in range(self.starts):
            start = GaussianFPEPS.random(jax.random.key(seed), 2, self.chi)
            result = gfpeps.minimize_free_energy(hamiltonian, momenta, start, max_steps=2000, **options)
            chern = round(float(result.value.chern_number(24, particle_conserving=True)))
            found.setdefault(chern, []).append(result)
        states = []
        for chern, results in sorted(found.items()):
            # Among equal minima, prefer one that the gradient confirms.
            best = min(results, key=lambda result: (round(result.objective, 10), not result.converged))
            states.append(
                {
                    "chern": chern,
                    "F_gfpeps": best.objective,
                    "rel_F_err": (best.objective - F) / abs(F),
                    "S_gfpeps": best.aux["entropy_per_site"],
                    "hall_gfpeps": best.value.hall_conductivity(200, particle_conserving=True),
                    "converged": best.converged,
                    "starts": len(results),
                }
            )
        return {"F_exact": F, "S_exact": exact["entropy_per_site"], "states": states}


class Fit(Config):
    r"""State that is close to the ground state of the Chern insulator at all momenta (Fig. 3a).

    The fit minimizes the $p$-th root of the mean of the $p$-th powers of the distances at the momenta, which is nearly
    the largest distance for a large $p$. It takes one value of $p$ in `exponents` after the other.
    """

    chi: int
    exponents: tuple[int, ...] = (12, 48, 192, 768)
    starts: int = 3

    def compute(self, run) -> dict:
        momenta = bloch_momenta(10, 10)
        target = gfpeps.qwz_exact_observables(*momenta)["G_exact_k"]
        symmetry = gfpeps.traceless_charge_symmetry(self.chi)

        def fit(seed):
            start = GaussianFPEPS.random(jax.random.key(seed), 2, self.chi)
            state = copy.replace(start, M=0.5 * start.M, pure=False)
            for p in self.exponents:
                result = gfpeps.fit_covariance(target, momenta, state, symmetry=symmetry, p=p, max_steps=10_000)
                state = result.value
            return result

        best = min(map(fit, range(self.starts)), key=lambda result: result.aux["trace_distance"])
        hall = best.value.hall_conductivity(200, particle_conserving=True)
        return {
            "distance": best.aux["trace_distance"] / 2,  # complex instead of Majorana modes
            "entropy": bloch_entropy(best.value.bloch_covariance(*momenta)),
            "hall_error": abs(1 + hall),
            "converged": best.converged,
        }


class Bulk(Config):
    """Correlations of the chiral superconductor on N x N sites between the origin and (r, 0) or (r, r)."""

    N: int

    def compute(self, run) -> tuple[dict, dict]:
        axis, diagonal = correlations_on_lines(CHIRAL(), self.N)
        return {}, {"axis": axis[: self.N // 2], "diag": diagonal[: self.N // 2]}


class Disorder(Config):
    """Gaps of the flat-band Hamiltonian of the chiral superconductor with random potentials on N_v x N_v sites."""

    N_v: int
    samples: int = 225
    method: str = "auto"

    def compute(self, run) -> tuple[dict, dict]:
        options = {"n_samples": self.samples, "seed": 1000 + self.N_v, "method": self.method}
        return {}, {"gap": gfpeps.flat_band_disorder_gap(CHIRAL(), self.N_v, **options)}


@partial(jax.jit, static_argnames="N")
def correlations_on_lines(state: GaussianFPEPS, N: int) -> tuple[jax.Array, jax.Array]:
    """Covariances between the origin and the sites (r, 0) and (r, r) of an antiperiodic torus with N x N sites.

    The sum over the momenta that a line does not resolve is taken first, so the plane is never stored.
    """
    (k,) = bloch_momenta(N, bc="APBC")
    along = 2 * jnp.pi * jnp.arange(N) / N  # sum of the two components
    axis = jax.lax.map(lambda k_x: state.bloch_covariance(k_x, k).mean(axis=0), k)
    diagonal = jax.lax.map(lambda total: state.bloch_covariance(k, total - k).mean(axis=0), along)
    phase = jnp.exp(1j * jnp.pi * jnp.arange(N) / N)[:, None, None]
    return (phase * jnp.fft.ifft(axis, axis=0)).real, jnp.fft.ifft(diagonal, axis=0).real


# ---------------------------------------------------------------------------
# arXiv:0904.4667
# ---------------------------------------------------------------------------

# Sites of the points in Fig. 3(b). Its abscissa, printed as n_1, is an index j that skips the vanishing correlations.
SITES = {
    ("p", "n2=1"): lambda j: (2 * j, np.ones_like(j)),
    ("p", "n2=n1+1"): lambda j: (j + 1, j + 2),
    ("p", "n2=2n1"): lambda j: (2 * j - 1, 4 * j - 2),
    ("q", "n2=1"): lambda j: (2 * j + 1, np.ones_like(j)),
    ("q", "n2=n1"): lambda j: (j, j),
    ("q", "n2=2n1"): lambda j: (2 * j, 4 * j),
}
PLOTTED = np.array([1, 3, 7, 15, 31, 63, 125, 251, 501, 1003])


def critical_correlation(kind: str, n1: int, n2: int, points: int = 2**16) -> float:
    r"""$|p|$ or $|q|$ of the critical state (`0904.4667` Eq. 9) between two sites of an infinite lattice.

    With $s = \sin k_x$ and $t = s / (1 + |\cos k_x|)$, the Fourier coefficients of $1 / (1 - s \sin k_y)$ are
    $t^{|n|} (-i)^n / |\cos k_x|$. This leaves an integral over $k_x = \theta + \sin(2 \theta) / 2$, which is a sum over
    midpoints in $\theta$. The weight $dk_x / d\theta$ vanishes where the integrand has a kink, at $\cos k_x = 0$.
    """
    theta = 2 * np.pi * (np.arange(points) + 0.5) / points
    k, weight = theta + np.sin(2 * theta) / 2, 1 + np.cos(2 * theta)
    s, c = np.sin(k), np.cos(k)
    below, here, above = (
        (s / (1 + abs(c))) ** abs(n) * (-1j) ** n / abs(c) for n in (-n2 - 1, -n2, -n2 + 1)
    )
    density = (below - above) / 2j - s * here if kind == "p" else -c * (below + above) / 2
    return abs(np.mean(weight * density * np.exp(1j * k * n1)))


def critical_law(kind: str, n1: np.ndarray, n2: np.ndarray) -> np.ndarray:
    p, q = gfpeps.kraus_critical_asymptotics(n1, n2)
    return np.abs(p if kind == "p" else q)


def critical_correlations() -> pd.DataFrame:
    tables = []
    for (kind, direction), sites in SITES.items():
        n1, n2 = sites(PLOTTED)
        exact = [critical_correlation(kind, *site) for site in zip(n1.tolist(), n2.tolist())]
        table = {"kind": kind, "direction": direction, "j": PLOTTED, "n1": n1, "n2": n2, "exact": exact}
        tables.append(pd.DataFrame(table | {"asymptotic": critical_law(kind, n1, n2)}))
    return pd.concat(tables)


def trace_norm(blocks: jax.Array) -> np.ndarray:
    return np.linalg.norm(blocks, "nuc", axis=(-2, -1))


def gapped_decay() -> pd.DataFrame:
    """Correlations along an axis of the critical state and of its deformations with a gap, on 129 x 129 sites."""
    r = np.arange(1, 41, 2)
    table = {"r": r}
    for name, mass in (("m0_critical", 0.0), ("m0.2", 0.2), ("m0.5", 0.5), ("m1.0", 1.0)):
        table[name] = trace_norm(gfpeps.kraus_gapped_gfpeps(mass).realspace_correlations(129, 129)[r, 0])
    return pd.DataFrame(table)


def superconductor(runs) -> pd.DataFrame:
    return pd.DataFrame(records(runs))[["chi", "E_gfpeps", "E_exact", "rel_err", "chern", "converged"]]


# ---------------------------------------------------------------------------
# arXiv:1308.0316
# ---------------------------------------------------------------------------

# Temperatures of Figs. 3(b, c), found from the entropies of the published points.
TEMPERATURES = [0.0, *(i / 20 for i in range(2, 21)), 1.1, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0]
TEMPERATURES += [50.0, 200.0]
# The values of e_S in Fig. 3(d), and three smaller ones, between which the lowest state changes its Chern number.
FIELDS = [-1.6, -1.4, -1.2, -1.0, -0.5, -0.2, -0.1, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]


def analytical_decay() -> pd.DataFrame:
    """Trace norms along both axes and the diagonal on 500 x 500 sites, for Fig. 2."""
    norms = trace_norm(gfpeps.wahl_analytical_chiral_gfpeps().realspace_correlations(500, 500))
    d = np.arange(1, 250)
    axes = {"d": d, "r_axis": 1.0 * d, "corr_x": norms[d, 0], "corr_y": norms[0, d]}
    return pd.DataFrame(axes | {"r_diag": math.sqrt(2) * d, "corr_diag": norms[d, d]})


def distances(runs) -> pd.DataFrame:
    table = pd.DataFrame(records(runs))[["chi", "exponents", "distance", "entropy", "hall_error", "converged"]]
    return table.assign(exponents=[" ".join(map(str, exponents)) for exponents in table["exponents"]])


def thermal(runs) -> pd.DataFrame:
    rows = []
    for run in records(runs):
        lowest = min(run["states"], key=lambda state: state["F_gfpeps"])
        hall = gfpeps.qwz_exact_observables(*bloch_momenta(400, 400), T=run["T"])["hall_conductivity"]
        rows.append({"T": run["T"], "S_ex": run["S_exact"], "F_ex": run["F_exact"], "hall_ex": hall} | lowest)
    columns = ["S_ex", "S_gfpeps", "F_ex", "F_gfpeps", "rel_F_err", "hall_ex", "hall_gfpeps", "converged"]
    return pd.DataFrame(rows)[["T", *columns]]


def ground_states(runs) -> pd.DataFrame:
    rows = [{"e_S": run["e_S"]} | state for run in records(runs) for state in run["states"]]
    return pd.DataFrame(rows)[["e_S", "chern", "rel_F_err", "starts", "converged"]]


# ---------------------------------------------------------------------------
# arXiv:1405.0447
# ---------------------------------------------------------------------------


def bulk(run) -> pd.DataFrame:
    """Frobenius norms of the correlations on 2000 x 2000 sites, the quantity of Fig. 2."""
    norms = {name: np.linalg.norm(blocks, axis=(-2, -1)) for name, blocks in run.load_arrays().items()}
    return pd.DataFrame({"r": np.arange(run.config.N // 2)} | norms)


def phases() -> pd.DataFrame:
    """Gap and Chern number of the parent Hamiltonian with two perturbations, for Fig. 4."""
    momenta = bloch_momenta(32, 32, bc="APBC")
    rows = []
    for mu in np.linspace(-0.2, 0.2, 21):
        for nu in np.linspace(-0.2, 0.2, 21):
            H, bands = gfpeps.wahl_frustration_free_hamiltonian_k(*momenta, mu0=mu, nu0=nu)
            closed = mu == 0 or (mu > 0 and nu == 0)  # at momenta that this grid does not contain
            chern = np.nan if closed else round(float(fhs_chern_number(1j * H)))
            rows.append({"mu0": mu, "nu0": nu, "gap": 2 * float(jnp.min(jnp.abs(bands))), "chern": chern})
    return pd.DataFrame(rows).astype({"chern": "Int64"})


def edge_band(state: GaussianFPEPS, ky: np.ndarray) -> np.ndarray:
    return np.asarray(state.cylinder_edge_spectra(ky)["hamiltonian"][:, 0])


def chern_two_bands(ky: np.ndarray) -> np.ndarray:
    return np.asarray(gfpeps.wahl_chern2_gfpeps().cylinder_edge_spectra(ky, n_cols=2**20)["hamiltonian"])


def edge_modes(columns: int, ky: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Covariance of the right edge of a cylinder, whose two bands are equal, and its coupling to the left edge."""
    spectra = gfpeps.wahl_analytical_chiral_gfpeps(0.5).cylinder_edge_spectra(ky, n_cols=columns)
    return np.asarray(spectra["covariance"][:, 0]), np.asarray(spectra["coupling"])


def boundary_spectra() -> pd.DataFrame:
    """Figs. 7 and 8."""
    positive, symmetric = np.linspace(0.015, 2 * np.pi - 0.015, 240), np.linspace(-np.pi + 0.015, np.pi - 0.015, 240)
    chiral = {f"sc_lam{x:.2f}": edge_band(gfpeps.wahl_chiral_superconductor_gfpeps(x), positive) for x in QUARTERS}
    trivial = {f"triv_mu{x:.2f}": edge_band(gfpeps.wahl_trivial_gfpeps(x), symmetric) for x in QUARTERS}
    return pd.DataFrame({"ky_0_2pi": positive, **chiral, "ky_sym": symmetric, **trivial})


def insulator_boundary() -> pd.DataFrame:
    """Top panel of Fig. 12. At ±π the two edges stay coupled, and there is no Hamiltonian of a single edge."""
    ky = np.arange(-239, 240) * (np.pi / 240)
    bands = {f"eta{x:.2f}": edge_band(gfpeps.wahl_analytical_chiral_gfpeps(x), ky) for x in QUARTERS}
    return pd.DataFrame({"ky": ky} | bands)


def cylinder_convergence() -> pd.DataFrame:
    """Middle and bottom panels of Fig. 12."""
    ky = np.linspace(-np.pi + 1e-4, np.pi - 1e-4, 240)
    table = {"ky": ky}
    for N in (1, 3, 8, 100):
        table[f"sigmaR_N{N}"], table[f"DRL_N{N}"] = edge_modes(N, ky)
    return pd.DataFrame(table)


def chern_two_spectrum() -> pd.DataFrame:
    """Fig. 13, without the momenta ±1, where one band diverges."""
    ky = np.r_[-np.pi:-1.015:80j, -0.985:0.985:100j, 1.015 : np.pi : 80j]
    bands = chern_two_bands(ky)
    return pd.DataFrame({"ky": ky, "band0": bands[:, 0], "band1": bands[:, 1]})


def entropies() -> pd.DataFrame:
    """Fig. 9, with the circumferences of its linear fits and a check of the small ones from the bulk correlations."""
    rows = []
    for N_v in (2, 4, 6, 8, 10, 12, 20, 40, 100, 500, *range(4000, 4601, 20)):
        S_vN, S_0 = map(float, CHIRAL().cylinder_entropies(N_v))
        check = float(CHIRAL().peschel_cylinder_entropy(40, N_v, 20)) if N_v <= 12 else np.nan
        rows.append({"Nv": N_v, "S_vN": S_vN, "S_0": S_0, "S_vN_per_Nv": S_vN / N_v, "S_peschel": check})
    return pd.DataFrame(rows)


def hopping(N_v: int = 20_000, bc: str = "PBC") -> np.ndarray:
    """Amplitudes of the boundary Hamiltonian for the distances 1 to 2000."""
    return np.asarray(gfpeps.boundary_hopping_amplitudes(CHIRAL(), N_v, bc=bc))[1:2001]


def boundary_hopping(run) -> pd.DataFrame:
    """Fig. 10, next to the trace norms of the bulk correlations."""
    y = pd.RangeIndex(1, 2001, name="y")
    table = pd.DataFrame({"hop_amp": hopping(), "hop_amp_apbc": hopping(bc="APBC")}, index=y)
    for name, blocks in run.load_arrays().items():
        table[f"bulk_{name}"] = pd.Series(trace_norm(blocks))  # by the distance, which ends at 999
    return table.reset_index()


def disorder_gaps(runs) -> pd.DataFrame:
    gaps = {run.config.N_v: run.load_arrays()["gap"] for run in runs}
    return pd.concat(pd.DataFrame({"Nv": N_v, "sample": range(len(gap)), "gap": gap}) for N_v, gap in gaps.items())


def slope(x: np.ndarray, values: np.ndarray, first: float, last: float) -> float:
    """Exponent of a power law between two distances."""
    use = (x >= first) & (x <= last)
    return np.polyfit(np.log(x[use]), np.log(values[use]), 1)[0]


def exponential_fit(N_v: np.ndarray, gap: np.ndarray, sigma: np.ndarray | None = None) -> dict[str, float]:
    """Least-squares fit of a exp(-b N_v) + c with 95% confidence intervals."""

    def model(x, a, b, c):
        return a * np.exp(-b * x) + c

    values, covariance = curve_fit(model, N_v, gap, p0=(0.1, 0.03, 1.2), sigma=sigma, xtol=1e-14, ftol=1e-14)
    interval = student_t.ppf(0.975, len(gap) - 3) * np.sqrt(np.diag(covariance))
    return dict(zip("abc", values)) | {f"{name}_ci95": half for name, half in zip("abc", interval)}


def bulk_slopes(run) -> dict[str, float]:
    """Slopes of the trace norms of the correlations on N x N sites from 10 to 80 and to N/4 sites."""
    N, r = run.config.N, np.arange(run.config.N // 2)
    norms = {name: trace_norm(blocks) for name, blocks in run.load_arrays().items()}
    slopes = {"grid": N}
    for last, label in ((80, "80"), (N // 4, "quarter")):
        slopes |= {f"{name}_10_{label}": slope(r, values, 10, last) for name, values in norms.items()}
    return slopes


def hopping_law() -> dict:
    """Decay of the hopping amplitudes, their fit to the law of Appendix C, and the effect of the boundary."""
    y, periodic, antiperiodic, longer = np.arange(1, 2001), hopping(), hopping(bc="APBC"), hopping(80_000)
    tail = y >= 100
    A, B = np.polyfit(np.log(y[tail]), y[tail] * periodic[tail], 1)
    law = (A * np.log(y[tail]) + B) / y[tail]

    def slopes(amplitudes):
        last = np.log2(amplitudes[-1] / amplitudes[999])
        return {"loglog_slope_100_ymax": slope(y, amplitudes, 100, 2000), "local_slope_ymax": last}

    return {
        "sites": 20_000,
        "bc_y": "PBC",
        "y_max": 2000,
        **slopes(periodic),
        "lny_over_y_A": A,
        "lny_over_y_B": B,
        "lny_over_y_max_rel_residual": np.max(np.abs(law / periodic[tail] - 1)),
        "apbc": slopes(antiperiodic),
        "apbc_max_rel_change": np.max(np.abs(antiperiodic / periodic - 1)),
        "four_times_sites": slopes(longer),
        "four_times_sites_max_rel_change": np.max(np.abs(longer / periodic - 1)),
    }


def entropy_lines() -> dict:
    """Straight lines through the entropies of 4000 to 4600 sites, and the change for 16 times as many columns."""
    table = read_data(HERE / "wahl_1405_entropy.csv").query("Nv >= 4000")
    S_vN, S_0 = (np.polyfit(table["Nv"], table[name], 1) for name in ("S_vN", "S_0"))
    longer, _ = CHIRAL().cylinder_entropies(4600, n_cols=2**22)
    lines = {"S_vN_slope": S_vN[0], "S_vN_intercept": S_vN[1], "S_0_slope": S_0[0], "S_0_intercept": S_0[1]}
    change = abs(float(longer) - table["S_vN"].iloc[-1])
    return {"points": len(table), "Nv_min": 4000, "Nv_max": 4600, **lines, "S_vN_doubling_change": change}


def disorder_fit(runs, dense) -> dict:
    """Fits to the gaps with equal weights, as in the paper, and with the spread of every size."""
    samples = disorder_gaps(runs)
    N_v, gap = samples["Nv"].to_numpy(float), samples["gap"].to_numpy()
    spread = samples.groupby("Nv")["gap"].transform("std").to_numpy()
    return {
        **exponential_fit(N_v, gap),
        "weighted": exponential_fit(N_v, gap, spread),
        "samples_per_size": dense.config.samples,
        "largest_size": 100,
        "dense_check_size": dense.config.N_v,
        "dense_check_max_change": np.max(np.abs(gap[N_v == dense.config.N_v] - dense.load_arrays()["gap"])),
    }


def fits(runs) -> dict:
    """Fits to Figs. 2, 10, 9 and 5."""
    return {
        "bulk": [bulk_slopes(run) for run in runs["bulk"]],
        "boundary_hopping": hopping_law(),
        "entropy": entropy_lines(),
        "disorder": disorder_fit(runs["gaps"], runs["dense"]),
    }


# ---------------------------------------------------------------------------
# Comparison with the published values
# ---------------------------------------------------------------------------


def nearest(name: str, key: str, column: str, x: np.ndarray, **selection) -> np.ndarray:
    """Entries of a column at the values of `key` closest to x, from the rows of a table with the selected values."""
    table = read_data(HERE / name)
    for field, value in selection.items():
        table = table[table[field] == value]
    return table[column].to_numpy()[np.abs(table[key].to_numpy()[:, None] - x).argmin(axis=0)]


def ours(figure: str, curve: str, x: np.ndarray) -> np.ndarray:
    """Our values of the published quantity at the abscissas x of its points."""
    n = np.rint(x).astype(int)
    match figure.split():
        case ["0904", "3b"]:
            kind, direction, drawn = curve.split()
            if drawn == "line":
                return critical_law(kind, *SITES[kind, direction](n))
            return nearest("kraus_0904_fig3b.csv", "j", "exact", x, kind=kind, direction=direction)
        case ["1308", "3a"]:
            return nearest("wahl_1308_fits.csv", "chi", curve.lower().replace(" ", "_"), x)
        case ["1308", "3b" | "3c" as panel]:  # in the order of the temperatures
            thermal = read_data(HERE / "wahl_1308_thermal.csv").iloc[: len(x)]
            hall = -thermal["hall_ex" if curve == "exact" else "hall_gfpeps"]
            return (hall if panel == "3b" else thermal["rel_F_err"]).to_numpy()
        case ["1308", "3d"]:
            chern = int(curve.removeprefix("C="))
            return nearest("wahl_1308_ground_states.csv", "e_S", "rel_F_err", x, chern=chern)
        case ["1405", "2"]:
            step = 1 if curve == "axis" else math.sqrt(2)
            return 2000**2 * nearest("wahl_1405_bulk.csv", "r", curve, x / step - 1)
        case ["1405", "5"]:
            return read_data(HERE / "wahl_1405_disorder_gap.csv").groupby("Nv")["gap"].mean().loc[n].to_numpy()
        case ["1405", "7"]:
            return edge_band(gfpeps.wahl_chiral_superconductor_gfpeps(float(Fraction(curve))), x)
        case ["1405", "8"]:
            return edge_band(gfpeps.wahl_trivial_gfpeps(float(Fraction(curve))), x)
        case ["1405", "9"]:
            return nearest("wahl_1405_entropy.csv", "Nv", curve, x)
        case ["1405", "10"]:
            return 20_000 * nearest("wahl_1405_boundary_hopping.csv", "y", "hop_amp", x - 1)
        case ["1405", "12", "top"]:
            return edge_band(gfpeps.wahl_analytical_chiral_gfpeps(float(Fraction(curve))), x)
        case ["1405", "12", panel]:
            return edge_modes(int(curve.removeprefix("N=")), x)[panel == "bottom"]
        case ["1405", "13"]:  # every band is followed through the pole of the other one
            lower, upper = chern_two_bands(x).T
            return np.where((np.abs(x) < 1) == (curve == "-1"), lower, upper)
    raise ValueError(f"no calculation for Fig. {figure}")


def in_frame(figure: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Positions in units of the width and of the height of the published frame."""
    axes, columns = AXES[figure], []
    for name, values in (("x", x), ("y", y)):
        scale = np.log10 if axes.get(f"{name}scale") == "log" else np.asarray
        low, high = scale(axes[f"{name}lim"])
        columns.append((scale(values) - low) / (high - low))
    return np.stack(columns, axis=1)


def agreement() -> pd.DataFrame:
    """Distances of the published points from ours, and of the published bands from ours, in units of the frame.

    Fig. 2 of `arXiv:1308.0316` is left to `check_wahl_fig2.py`, since its quantity is not known.
    """
    rows = []
    published = pd.read_csv(HERE / "published.csv", dtype={"curve": str})
    for (figure, curve), points in published[published["figure"] != "1308 2"].groupby(["figure", "curve"], sort=False):
        if curve == "samples":  # of random potentials: compare the means
            points = points.groupby("x", as_index=False)["y"].mean()
        x, y = points["x"].to_numpy(), points["y"].to_numpy()
        theirs, found = in_frame(figure, x, y), in_frame(figure, x, ours(figure, curve, x))
        steep = figure.split()[1] in ("7", "8", "12", "13")
        distance = polyline_distance(theirs, found) if steep else np.abs(theirs - found)[:, 1]
        rms = math.sqrt(np.mean(distance**2))
        rows.append({"figure": figure, "curve": curve, "points": len(x), "rms": rms, "largest": distance.max()})
    return pd.DataFrame(rows).round({"rms": 5, "largest": 5})


# ---------------------------------------------------------------------------
# Files and figures
# ---------------------------------------------------------------------------

GRIDS = [Bulk(N=N) for N in (500, 1000, 2000, 4000)]
GAPS = [Disorder(N_v=N_v) for N_v in range(10, 101, 10)]
FILES = {
    "kraus_0904_fig3b.csv": (None, critical_correlations),
    "kraus_0904_gapped_decay.csv": (None, gapped_decay),
    "kraus_0904_var_chi.csv": ([Superconductor(chi=chi) for chi in (1, 2, 3)], superconductor),
    "wahl_1308_analytical_decay.csv": (None, analytical_decay),
    "wahl_1308_fits.csv": ([*(Fit(chi=chi) for chi in (2, 4, 6, 8)), Fit(chi=2, exponents=(2, 768))], distances),
    "wahl_1308_thermal.csv": ([Insulator(T=T) for T in TEMPERATURES], thermal),
    "wahl_1308_ground_states.csv": ([Insulator(e_S=e_S) for e_S in FIELDS], ground_states),
    "wahl_1405_bulk.csv": (GRIDS[2], bulk),
    "wahl_1405_phases.csv": (None, phases),
    "wahl_1405_boundary_spectra.csv": (None, boundary_spectra),
    "wahl_1405_chern1_boundary.csv": (None, insulator_boundary),
    "wahl_1405_cylinder_convergence.csv": (None, cylinder_convergence),
    "wahl_1405_chern2_spectrum.csv": (None, chern_two_spectrum),
    "wahl_1405_entropy.csv": (None, entropies),
    "wahl_1405_boundary_hopping.csv": (GRIDS[2], boundary_hopping),
    "wahl_1405_disorder_gap.csv": (GAPS, disorder_gaps),
    "wahl_1405_fits.json": ({"bulk": GRIDS, "gaps": GAPS, "dense": Disorder(N_v=20, method="dense")}, fits),
    "agreement.csv": (None, agreement),
}


@plotting.style()
def plot() -> None:
    def draw(fig, name):
        function, _, *sources = FIGURES[name]
        function(fig, *(read_data(HERE / source) for source in sources))

    for name, (_, size, *_) in FIGURES.items():
        fig = plt.figure(figsize=size)
        draw(fig, name)
        plotting.savefig(fig, webp=ASSETS / f"repro_{name}.webp", close=True)
    for sheet, (size, rows) in SHEETS.items():
        page = plt.figure(figsize=size)
        for strip, names in zip(np.atleast_1d(page.subfigures(len(rows), 1)), rows):
            for part, name in zip(np.atleast_1d(strip.subfigures(1, len(names))), names):
                part.suptitle(name.split("_", 1)[1].replace("fig", "Fig. ").replace("_", ", "), fontsize=9)
                draw(part, name)
        plotting.savefig(page, HERE / f"{sheet}.pdf", close=True)


def main(options: SweepOptions) -> None:
    make_files(FILES, HERE, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
