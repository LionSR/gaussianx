r"""Figures of Ashida, Shi, Bañuls, Cirac and Demler, `arXiv:1801.05825`: a Kondo impurity in and out of equilibrium.

`kondo_chains.py` explains the model and the calculations. Run from the repository root::

    python benchmarks/parity_impurity/reproduce_1801_05825.py --workers 4         # all runs
    python benchmarks/parity_impurity/reproduce_1801_05825.py --figures fig2_cloud fig2_chi
    python benchmarks/parity_impurity/reproduce_1801_05825.py --stage collect     # `data_1801/` and the figures

A name after `--figures` is that of a file in `data_1801/`. The lengths `--L 400` of the chains and `--L-lead 200` of
the leads are those of the paper by default, and `--stage collect` needs the same options. `--stage plot` only draws
the figures (`figures_1801.py`).
"""

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import numpy as np
import pandas as pd
import xarray as xr
from figures_1801 import FIGURES
from kondo_chains import (
    T_K,
    GroundState,
    Junction,
    Quench,
    conductance,
    dataset,
    field_scan,
    log_fit,
    magnetization,
    make,
)
from scipy.optimize import curve_fit

from gaussianx.experiment import Run, SweepOptions, run_cli, stacked
from gaussianx.models import kondo_parity as kp

CASES = {"I": (-0.5, 0.2, 0.05), "II": (0.5, 0.2, 0.05), "III": (-1.85, 2.0, 0.025)}  # j_par, j_perp and time step
CLOUDS = (0.3, 0.325, 0.35, 0.375, 0.4, 0.425, 0.45, 0.475, 0.5)  # couplings of Fig. 2
FRACTIONS = (0.05, 0.08, 0.1)  # of the correlations beyond the Kondo length
QUENCHES = (0.375, 0.35, 0.325, 0.3, 0.275)  # couplings of Fig. 3
FITS = {"6_40": (6.0, 40.0), "10_78": (10.0, 78.0)}  # times of the fits
JUNCTIONS = (0.35, 0.375, *(k / 20 for k in range(8, 18)))  # couplings of Fig. 4(b)
FIELDS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)  # of Fig. 4(a), in units of T_K
WEAK_FIELDS = np.sqrt(np.linspace(0.0, 0.095, 11)[1:]).tolist()  # of the inset, for the ground states
STRONG_FIELDS = (*(k / 5 for k in range(2, 11)), *(k / 2 for k in range(5, 21)))
WINDOW = (0.4, 0.82)  # of the steady current, in units of the length of a lead
STEP = 0.04  # of the junctions. The error grows with the time, and with the coupling above j = 0.6.


# --- Chains ---


def anisotropic(runs: Mapping[str, Mapping[str, Run]]) -> xr.Dataset:
    """Fig. 1: correlations in the ground states and after quenches, on the sites 0 to 100 of the chain."""
    data = {}
    for name in CASES:
        state, quench = runs["states"][name].results(), runs["quenches"][name].results()
        chi_z = np.asarray(kp.unfold_spin_correlations(state["chi_z"]))
        data |= {
            f"gs_{name}": ("site", chi_z[: quench["chi_z"].shape[1]]),
            f"t_{name}": quench["t"],
            f"mz_{name}": (f"t_{name}", quench["mz"]),
            f"map_{name}": ((f"t_{name}", "site"), quench["chi_z"]),
        }
    data["site"] = np.arange(data["gs_I"][1].size)
    return dataset(data, L=state["L"], cases=json.dumps(CASES))


def cloud_lengths(states: Sequence[Run]) -> pd.DataFrame:
    """Fig. 2(a)."""
    out = stacked(states)
    lengths = {f"xi_{f:g}": [kp.extract_kondo_length(chi, f=f) for chi in out["chi"]] for f in FRACTIONS}
    columns = {"L": out["L"], "j": out["j_par"], "sum_chi": out["sum_chi"], "residual": out["residual"]}
    return pd.DataFrame(columns | lengths)


def clouds(states: Sequence[Run]) -> xr.Dataset:
    """Fig. 2(b): sums of the correlations at the distances `site` on both sides of the impurity."""
    out = stacked(states)
    coords = {"j": out["j_par"], "site": np.arange(out["chi"].shape[1])}
    return dataset({"chi": (("j", "site"), out["chi"])}, coords, L=out["L"][0])


def relaxation_fit(kind: str, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    r"""The numbers $a$, $b$ and $\tau$ of the best curve $a + b e^{-t / \tau}$."""
    start, bounds = {
        "corr": ((-0.74, 0.5, 4.0), ((-1.0, 0.0, 0.3), (-0.2, 2.0, 200.0))),
        "mag": ((0.0, 0.5, 8.0), ((-0.05, 0.0, 0.3), (0.2, 2.0, 400.0))),
    }[kind]
    fit, _ = curve_fit(lambda t, a, b, tau: a + b * np.exp(-t / tau), t, y, p0=start, bounds=bounds, maxfev=20000)
    lowest, highest = bounds[0][2], bounds[1][2]
    if not 1.01 * lowest < fit[2] < 0.99 * highest:
        raise RuntimeError(f"The fit of {kind} ends at the limit tau = {fit[2]:g} of the search.")
    return fit


def relaxation_times(quenches: Sequence[Run]) -> pd.DataFrame:
    """Fig. 3: fits to the correlations at even distances and to the spin of the impurity."""
    rows = []
    for out in map(Run.results, quenches):
        row = {"L": out["L"], "j": out["j_par"], "inv_j": 1.0 / out["j_par"]}
        row["max_energy_drift"] = out["max_energy_drift"]
        for window, (start, end) in FITS.items():
            inside = (out["t"] >= start) & (out["t"] <= end)
            for kind, name in (("corr", "sigma_af"), ("mag", "mz")):
                a, b, tau = relaxation_fit(kind, out["t"][inside], out[name][inside])
                row |= {f"tau_{kind}_{window}": tau, f"a_{kind}_{window}": a, f"b_{kind}_{window}": b}
        rows.append(row)
    return pd.DataFrame(rows)


def relaxation(quenches: Sequence[Run]) -> xr.Dataset:
    """Fig. 3: spin of the impurity and sum of the correlations at even distances."""
    out = stacked(quenches)
    data = {name: (("j", "t"), out[name]) for name in ("mz", "sigma_af")}
    return dataset(data, {"j": out["j_par"], "t": out["t"][0]}, L=out["L"][0])


# --- Junctions ---


def transport(runs: Mapping[str, Any]) -> pd.DataFrame:
    """Fig. 4: conductances against the field (a), the coupling (b) and the bias (c)."""
    (T_a, x, m), (T_c, _, _) = magnetization(runs["fields"]), magnetization(runs["weak_field"])
    sum_rule = 2.0 * np.cos(math.pi * m) ** 2
    L = runs["fields"][0].config.L
    parts = [{"panel": "a_friedel", "L": L, "x": x, "G": sum_rule, "G_err": 0.0, "T_K": T_a}]

    def add(panel: str, high: Sequence[Run], low: Sequence[Run] | None, x, temperature: float) -> None:
        G, error = conductance(high, low, WINDOW)
        parts.append({"panel": panel, "L": high[0].config.L, "x": x, "G": G, "G_err": error, "T_K": temperature})

    add("a_hz", runs["a_hz"], None, [run.config.hz / T_a for run in runs["a_hz"]], T_a)
    for high, low in runs["b_j"]:
        add("b_j", high, low, JUNCTIONS, math.nan)
    high, low = runs["c_V"]
    # The curve of the paper needs biases in units of twice this Kondo temperature, see the record.
    add("c_V", high, low, [(a.config.V + b.config.V) / (4.0 * T_c) for a, b in zip(high, low)], T_c)
    return pd.concat(map(pd.DataFrame, parts))


# --- Checks ---


def summary(runs: Mapping[str, Any]) -> dict[str, Any]:
    """Numbers quoted in the record: extrema, fits, and changes with the length and with the time step."""
    anisotropic = {}
    for name in CASES:
        state, quench = (runs["fig1_aniso"][kind][name].results() for kind in ("states", "quenches"))
        lowest = quench["mz"].argmin()
        anisotropic[name] = {
            "chi0": state["chi_z"][0],
            "residual": state["residual"],
            "mz_min": quench["mz"][lowest],
            "t_mz_min": quench["t"][lowest],
            "mz_t50": quench["mz"][-1],
            "max_energy_drift": quench["max_energy_drift"],
        }

    lengths = cloud_lengths(runs["fig2_cloud"])
    cloud = {f"xi_{f:g}": log_fit(1.0 / lengths["j"], lengths[f"xi_{f:g}"]) for f in FRACTIONS}
    cloud |= {"sum_chi_min": lengths["sum_chi"].min(), "sum_chi_max": lengths["sum_chi"].max()}

    def fits(quenches: Sequence[Run]) -> dict[str, dict[str, float]]:
        times = relaxation_times(quenches)
        names = [f"{kind}_{window}" for kind in ("corr", "mag") for window in FITS]
        return {name: log_fit(times["inv_j"], times[f"tau_{name}"]) for name in names}

    long, short = (stacked(runs[name]) for name in ("fig3_relaxation", "fig3_relaxation_half_length"))
    coarse, fine = map(Run.results, runs["time_steps"])
    # A front with the velocity 2 comes back from the end of the shorter chain after twice this time.
    before = short["t"][0] < 0.25 * long["L"][0]
    relaxation = {
        "fits": fits(runs["fig3_relaxation"]),
        "fits_half_length": fits(runs["fig3_relaxation_half_length"]),
        "max_energy_drift": long["max_energy_drift"].max(),
        "dt_halving": {name: abs(fine[name][::2] - coarse[name]).max() for name in ("mz", "sigma_af")},
        "size_mz_before_reflection": abs(long["mz"] - short["mz"])[:, before].max(),
    }

    junctions = {f"T_K_j0{100 * j:.0f}": magnetization(scan)[0] for j, scan in runs["fields"].items()}
    junctions["dt_halving_G_j085"] = {
        f"dt{high[0].config.step:g}": conductance(high, low, WINDOW)[0][0] for high, low in runs["junction_time_steps"]
    }
    states = pd.DataFrame(run.metrics for run in jax.tree.leaves(runs) if isinstance(run.config, GroundState))
    return {
        "fig1": anisotropic,
        "fig2": cloud,
        "fig3": relaxation,
        "fig4": junctions,
        "ground_states": states[["residual", "steps", "spread"]].max(skipna=False).to_dict(),
    }


# --- Runs ---


class Options(SweepOptions):
    L: int = 400  # sites of a chain
    L_lead: int = 200  # sites of a lead


def files(L: int, L_lead: int) -> dict[str, tuple]:
    """Runs of every file in `data_1801/`, and the function that makes the file of them."""

    def junction(j: float, V: float, L: int = L_lead, hz: float = 0.0, step: float = STEP) -> Junction:
        return Junction(L=L, j=j, V=round(V, 10), time=0.85 * L, hz=hz, step=step)

    def pair(couplings: Sequence[float], biases, **options) -> tuple[list[Junction], list[Junction]]:
        """Junctions whose biases lie symmetrically around the given ones, the higher biases first."""
        return tuple(
            [junction(j, V + sign * dV, **options) for j, (V, dV) in zip(couplings, biases)] for sign in (1, -1)
        )

    anisotropic_runs = {
        "states": {name: GroundState(L=L, j_par=a, j_perp=b) for name, (a, b, _) in CASES.items()},
        "quenches": {name: Quench(L=L, j_par=a, j_perp=b, time=50.0, step=dt) for name, (a, b, dt) in CASES.items()},
    }
    states = [GroundState(L=L, j_par=j, j_perp=j) for j in CLOUDS]
    long, short = ([Quench(L=length, j_par=j, j_perp=j, time=80.0) for j in QUENCHES] for length in (L, L // 2))
    transport_runs = {
        "fields": field_scan(L_lead, 0.35, (*WEAK_FIELDS, *STRONG_FIELDS)),
        "weak_field": field_scan(L_lead, 0.4),
        "a_hz": [junction(0.35, 0.06, hz=x * T_K[0.35]) for x in (0.0, *FIELDS)],
        "b_j": [pair(JUNCTIONS, 12 * [(0.8, 0.06)], L=length) for length in (L_lead, L_lead // 2)],
        "c_V": pair(11 * [0.4], [(V, min(0.04, V / 2)) for V in np.linspace(0.05, 1.06, 11).tolist()]),
    }
    checks = {
        "fig1_aniso": anisotropic_runs,
        "fig2_cloud": states,
        "fig3_relaxation": long,
        "fig3_relaxation_half_length": short,
        "time_steps": [Quench(L=L // 2, j_par=0.3, j_perp=0.3, time=80.0, step=dt) for dt in (0.05, 0.025)],
        "junction_time_steps": [pair(JUNCTIONS[-1:], [(0.8, 0.06)], L=L_lead // 2, step=dt) for dt in (STEP, STEP / 2)],
        "fields": {0.35: transport_runs["fields"], 0.4: transport_runs["weak_field"]},
    }
    return {
        "fig1_aniso.nc": (anisotropic_runs, anisotropic),
        "fig2_cloud.csv": (states, cloud_lengths),
        "fig2_chi.nc": (states, clouds),
        "fig3_relaxation.csv": (long, relaxation_times),
        "fig3_relaxation_half_length.csv": (short, relaxation_times),
        "fig3_traces.nc": (long, relaxation),
        "fig4_transport.csv": (transport_runs, transport),
        "summary.json": (checks, summary),
    }


def main(options: Options) -> None:
    make("1801", files(options.L, options.L_lead), FIGURES, options)


if __name__ == "__main__":
    run_cli(Options, main)
