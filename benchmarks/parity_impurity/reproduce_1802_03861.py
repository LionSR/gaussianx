r"""Figures of Ashida, Shi, Bañuls, Cirac and Demler, `arXiv:1802.03861`: a Kondo impurity in a chain and in a junction.

`kondo_chains.py` explains the model and the calculations. Run from the repository root::

    python benchmarks/parity_impurity/reproduce_1802_03861.py --workers 4         # all runs
    python benchmarks/parity_impurity/reproduce_1802_03861.py --figures fig3_qpt fig5_bethe
    python benchmarks/parity_impurity/reproduce_1802_03861.py --stage collect     # `data_1802/` and the figures

A name after `--figures` is that of a file in `data_1802/`. The chains of Figs. 2 and 3 have the sizes of the paper, and
that of Fig. 4 is longer (L = 151 instead of 100). The leads of the paper have 100 sites. Here they have the lengths
`--L-fig7 48 --L-fig8 44 --L-fig9 32 --L-fig10 32` by default, and `--stage collect` needs the same options.
`--stage plot` only draws the figures (`figures_1802.py`).
"""

import math
from argparse import ArgumentParser
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from figures_1802 import FIGURES
from kondo_chains import (
    Collector,
    GroundState,
    Junction,
    Quench,
    command_line,
    conductance,
    field_scan,
    loaded,
    magnetization,
    stacked,
    steady,
)

from gaussianx.models import kondo_parity as kp

LEADS = {"fig7": 48, "fig8": 44, "fig9": 32, "fig10": 32}
CASES = {"a": (-0.1, 0.4), "b": (0.1, 0.4), "c": (-0.4, 0.1), "d": (0.4, 0.1)}  # j_par and j_perp in Fig. 2
QUENCHES = ((-0.35, -0.35), (0.35, 0.35), (-0.4, 0.1), (0.1, 0.4))
PHASE_SCAN = (*np.arange(-20, -11, 2) / 20, *np.arange(-11, -1) / 20, *np.arange(11) / 10)
FIELDS = (0.0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 1.8, 2.1, 2.5, 3.0)  # in units of the Kondo temperature
WINDOW = (0.42, 0.84)  # of the steady current in Figs. 9 and 10, in units of the length of a lead

# The time axes of the paper are in units of a Kondo temperature that is about twice 1 / (4 chi_0). For j = 0.4 we take
# twice our value for L = 100, and for j = 0.35 the value in the caption of Fig. 10.
TIME_UNITS = {0.4: 0.702, 0.35: 0.4414}


# --- Chains ---


def correlations(states: Sequence[GroundState], root: Path) -> xr.Dataset:
    """Fig. 2: correlations of the impurity with the folded chain, and those in the state of Yosida."""
    out = stacked(states, root)
    yosida = [
        kp.yosida_spin_correlation_z(run.hopping(), 2 * math.pi * run.j_perp, 2 * math.pi * run.j_par)[0]
        for run in states
    ]
    data = {
        "chi_z": (("case", "site"), out["chi_z"]),
        "chi_z_yosida": (("case", "site"), np.stack(yosida)),
        "sum_chi": ("case", out["sum_chi"]),
        "m": ("case", abs(out["m"])),
    }
    cases = {name: ("case", out[name]) for name in ("j_par", "j_perp")}
    coords = {"case": list(CASES), "site": np.arange(out["chi_z"].shape[1])}
    return xr.Dataset(data, coords | cases, attrs={"L": states[0].L})


def phase_transition(states: Sequence[GroundState], root: Path) -> pd.DataFrame:
    """Fig. 3: energy relative to that of the Fermi sea and spin of the impurity, and those of the state of Yosida."""
    out = stacked(states, root)
    hopping = np.asarray(states[0].hopping())
    levels = np.linalg.eigvalsh(hopping)
    yosida = [
        kp.yosida_anisotropic_energy_and_m(hopping, 2 * math.pi * run.j_perp, 2 * math.pi * run.j_par)
        for run in states
    ]
    energy, m = np.transpose(yosida)
    return pd.DataFrame({
        "j_par": out["j_par"],
        "E_rel": out["E"] - 2.0 * levels[levels < 0].sum(),
        "E_yosida": energy,
        "m": abs(out["m"]),
        "m_yosida": m,
    })


def relaxation(quenches: Sequence[Quench], root: Path) -> xr.Dataset:
    """Fig. 4: spin of the impurity after a quench."""
    out = stacked(quenches, root)
    data = {name: (("case", "t"), out[name]) for name in ("mz", "energy")}
    cases = {name: ("case", out[name]) for name in ("j_par", "j_perp")}
    return xr.Dataset(data, {"t": out["t"][0]} | cases, attrs={"L": quenches[0].L})


def bethe_ansatz(scans: Mapping[float, Sequence[GroundState]], root: Path) -> pd.DataFrame:
    """Fig. 5: spin of the impurity in a field, and the exact result of the Bethe ansatz."""
    parts = []
    for j, scan in scans.items():
        T_K, x, m = magnetization(scan, root)
        columns = {"L": scan[0].L, "j": j, "h_over_tk": x, "m": m, "T_K": T_K}
        parts.append(pd.DataFrame(columns | {"m_BA": kp.bethe_ansatz_magnetization(x)}))
    return pd.concat(parts)


# --- Junctions ---


def profiles(junction: Junction, root: Path) -> xr.Dataset:
    """Fig. 7: current, impurity, density and correlations. The sites 0 to L - 1 are the left lead."""
    out = loaded(junction, root)
    data = {name: ("t", out[name]) for name in ("current", "mz")}
    data |= {name: (("t", "site"), out[name]) for name in ("density", "chi_z")}
    return xr.Dataset(data, {"t": out["t"]}, attrs={"L": junction.L, "max_energy_drift": out["max_energy_drift"]})


def plateaus(junctions: Sequence[Junction], root: Path) -> xr.Dataset:
    """Fig. 8: currents against time, and their averages."""
    out = stacked(junctions, root)
    data = {"current": (("V", "t"), out["current"]), "plateau": ("V", steady(junctions, root, (0.35, 0.9))[1])}
    attrs = {"L": junctions[0].L, "T_K": TIME_UNITS[junctions[0].j]}
    return xr.Dataset(data, {"V": out["V"], "t": out["t"][0]}, attrs=attrs)


def split_peak(scans: Mapping[str, tuple], root: Path) -> pd.DataFrame:
    """Fig. 9(a): conductance at three biases against the field."""
    columns = {name: conductance(high, low, root, WINDOW)[0] for name, (high, low) in scans.items()}
    fields = [2.0 * run.hz for run in scans["G_V0"][0]]
    return pd.DataFrame({"hz": fields} | columns)


def polarizations(junctions: Sequence[Junction], root: Path) -> xr.Dataset:
    """Fig. 9(b): spin of the impurity against time."""
    out = stacked(junctions, root)
    coords = {"hz": 2.0 * out["hz"], "t": out["t"][0]}
    return xr.Dataset(
        {"mz": (("hz", "t"), out["mz"])}, coords, attrs={"L": junctions[0].L, "T_K": TIME_UNITS[junctions[0].j]}
    )


def current_voltage(scans: Sequence[Sequence[Junction]], root: Path) -> pd.DataFrame:
    """Fig. 10: currents, and conductances from the currents at the bias before and after.

    The first bias of a scan only serves for the conductance at zero bias.
    """
    parts = []
    for scan in scans:
        V, current, error = (np.r_[0.0, values] for values in steady(scan, root, WINDOW))
        V0, I0, error0 = V[1], current[1], error[1]
        V, current, error = (np.delete(values, 1) for values in (V, current, error))
        parts.append(pd.DataFrame({
            "L_lead": scan[0].L,
            "hz": 2.0 * scan[0].hz,
            "V": V[:-1],
            "I": current[:-1],
            "I_err": error[:-1],
            "G": np.r_[I0 / V0, (current[2:] - current[:-2]) / (V[2:] - V[:-2])],
            "G_err": np.r_[error0 / V0, np.hypot(error[2:], error[:-2]) / (V[2:] - V[:-2])],
        }))
    return pd.concat(parts)


# --- Runs ---


def files(leads: Mapping[str, int]) -> dict[str, tuple[Any, Collector]]:
    """Runs of every file in `data_1802/`, and the function that collects them."""

    def biased(figure: str, j: float, V: float, time: float, **options) -> Junction:
        L = leads[figure]
        return Junction(L=L, j=j, V=V, time=time * L, **options)

    def in_field(figure: str, V: float, field: float) -> Junction:
        # The curves of the paper need half of the field that it writes in the Hamiltonian, see the record.
        return biased(figure, 0.35, V, 0.86, hz=0.5 * field)

    fields = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5, 2.0)
    scan = {V: [in_field("fig9", V, field) for field in fields] for V in (0.04, 0.56, 0.64, 0.76, 0.84)}
    peaks = {"G_V0": (scan[0.04], None), "G_V06": (scan[0.64], scan[0.56]), "G_V08": (scan[0.84], scan[0.76])}
    voltages = (0.04, *(k / 10 for k in range(1, 11)))
    return {
        "fig2_corr": ([GroundState(L=100, j_par=a, j_perp=b) for a, b in CASES.values()], correlations),
        "fig3_qpt": ([GroundState(L=200, j_par=float(j), j_perp=0.5) for j in PHASE_SCAN], phase_transition),
        "fig4_quench": ([Quench(L=151, j_par=a, j_perp=b, time=20.0) for a, b in QUENCHES], relaxation),
        "fig5_bethe": ({j: field_scan(200, j, FIELDS[1:]) for j in (0.35, 0.4, 0.45, 0.5)}, bethe_ansatz),
        "fig7_trans1": (biased("fig7", 0.4, 0.5, 2.0, profiles=True), profiles),
        "fig8_plateaus": ([biased("fig8", 0.4, 0.005 + 0.1 * k, 0.94) for k in range(12)], plateaus),
        "fig9_G_hz": (peaks, split_peak),
        "fig9_mz_traces": ([in_field("fig9", 0.8, field) for field in (0.0, 0.5, 1.0, 1.5)], polarizations),
        "fig10_iv_gv": (
            [[in_field("fig10", V, field) for V in voltages] for field in (0.0, 0.5, 1.0, 1.5, 2.0)],
            current_voltage,
        ),
    }


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)
    for figure, sites in LEADS.items():
        parser.add_argument(f"--L-{figure}", type=int, default=sites, dest=figure)
    options, others = parser.parse_known_args()
    command_line("1802", files(vars(options)), FIGURES, others)
