r"""Numerical figures of `arXiv:1507.08837`: gauged Gaussian fermionic PEPS on infinite cylinders.

    python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --stage run --shard 0 30 --workers 10
    python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --stage collect  # the tables and the figures
    python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --stage plot     # only the figures

E. Zohar, M. Burrello, T. B. Wahl, and J. I. Cirac, *Fermionic projected entangled pair states and local U(1) gauge
theories*, Ann. Phys. **363**, 385 (2015).

`digitize_1507_08837.py` reads the published figures, and `figures_1507.py` draws ours.
"""

from collections.abc import Callable
from functools import partial
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from figures_1507 import FIGURES
from gaussianx import plotting
from gaussianx.experiment import Config, SweepOptions, make_files, read_data, run_cli, stacked
from gaussianx.models.gauged_gfpeps import (
    GaugedCylinder,
    creutz_ratio,
    u1_bloch_components,
    u1_matter_gfpeps,
    u1_realspace_correlators,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# Points (y, z) in the four phases with a gap. Two figures show other points than the text.
PHASES = {"A": (0.0, 5.0), "B": (1.32, 1.77), "C": (0.1, 0.1), "D": (5.0, 0.1)}
FIG10 = {**PHASES, "A": (0.1, 4.0), "D": (3.5, 0.1)}
# The curves of Fig. 13 belong to √2 z = 5, 2.5, 0.1 and 0.1, which its legend gives as z = 5, 1.77, 0.1 and 0.1.
FIG13 = {"A": (0.0, 3.5355), "B": (1.32, 1.7678), "C": (0.1, 0.0707), "D": (5.0, 0.0707)}
# Points (y, z, L1) for the statements of the text on the Creutz ratio, and more in phase A
CREUTZ = {
    "A": [(0.32, 2.42, 6), (0.32, 2.42, 8), (0.32, 2.42, 9), (0.1, 4.0, 8), (0.1, 4.0, 9), (0.0, 5.0, 9)],
    "B": [(1.0, 1.0, 8), (1.0, 1.0, 9)],
    "C": [(0.1, 0.1, 9)],
}
# Points (y, z) of Fig. 5: on the lines without a gap A to C, at their crossings D and E, and between them
LINES = {
    "A": [(2, 3), (0.5, 1.5), (2, 1), (-0.5, 0.5), (0.5, -0.5), (-2, -1), (-0.5, -1.5), (-2, -3)],
    "B": [(-2, 3), (-0.5, 1.5), (-2, 1), (0.5, 0.5), (-0.5, -0.5), (2, -1), (0.5, -1.5), (2, -3)],
    "C": [(2, 3**0.5), (2, -(3**0.5)), (-2, 3**0.5), (-2, -(3**0.5))],
    "D": [(0, 1), (0, -1)],
    "E": [(1, 0), (-1, 0)],
    "gapped": [(0, 0), (0, 2.5), (2, 0.5), (1, 2**0.5)],
}

# The grid of Fig. 8 has steps of 0.05 in y and in √2 z. This is its quadrant y, z ≥ 0.
Y = np.arange(51) / 20
Z = Y / np.sqrt(2)
MATTER = np.arange(41) ** 3 / 1e4  # t in Fig. 13
HEIGHTS, LENGTHS = range(1, 21), range(1, 22, 2)
CUT, DIAGONAL = np.arange(61) / 20, np.arange(41) / 20  # y in Figs. 18 and 19


class GapLine(Config):
    """Gap for all `Z` at fixed `t` and `y` (Fig. 8)."""

    t: float
    y: float
    L1: int

    def compute(self, run):
        return {}, {"gap": np.array([GaugedCylinder(self.t, self.y, z, self.L1).gap(tol=1e-8) for z in Z])}


class GapAgainstMatter(Config):
    """Gap for all t in `MATTER` (Fig. 13)."""

    y: float
    z: float
    L1: int = 8

    def compute(self, run):
        return {}, {"gap": np.array([GaugedCylinder(t, self.y, self.z, self.L1).gap(tol=1e-8) for t in MATTER])}


class LoopCorrelator(Config):
    """Correlation of two non-contractible loops without matter (Fig. 10)."""

    y: float
    z: float
    L1: int

    def compute(self, run):
        _, correlator = GaugedCylinder(0.0, self.y, self.z, self.L1).loop_correlator(9)
        return {}, {"correlator": correlator}


class WilsonLoops(Config):
    """Wilson loops of all widths and heights (Figs. 12 and 16)."""

    t: float
    y: float
    z: float
    L1: int = 8

    def compute(self, run):
        cylinder = GaugedCylinder(self.t, self.y, self.z, self.L1)
        return {}, {"wilson": np.abs([cylinder.wilson_loops(l1, HEIGHTS) for l1 in range(1, self.L1)])}


class Strings(Config):
    """Meson strings and the horseshoe order parameter with matter (Figs. 14 and 17)."""

    y: float
    z: float
    L1: int = 8

    def compute(self, run):
        cylinder = GaugedCylinder(1.0, self.y, self.z, self.L1)
        _, _, rho = cylinder.horseshoe(LENGTHS)
        return {}, {"meson": np.abs(cylinder.meson_strings(LENGTHS)), "rho": rho}


class Cut(Config):
    """Gap, two loops and a meson string with matter for y from 0 to 3 (Fig. 18)."""

    z: float = 1.5
    L1: int = 6

    def compute(self, run):
        rows = []
        for y in CUT:
            cylinder = GaugedCylinder(1.0, y, self.z, self.L1)
            loops = cylinder.wilson_loops(3, [5])[0], cylinder.thooft_loop(3, 5)
            rows.append((cylinder.gap(), *loops, cylinder.meson_strings([5])[0]))
        return {}, dict(zip(("gap", "wilson", "thooft", "meson"), np.abs(rows).T, strict=True))


class DiagonalCut(Config):
    """Wilson loops of width 4 and 3 on the line z = 1/2 + 4y/3 with matter for y from 0 to 2 (Fig. 19)."""

    L1: int

    def compute(self, run):
        rows = []
        for y in DIAGONAL:
            cylinder = GaugedCylinder(1.0, y, 0.5 + 4 * y / 3, self.L1)
            rows.append((cylinder.wilson_loops(4, [3])[0], cylinder.wilson_loops(3, [4])[0]))
        return {}, dict(zip(("wilson_4x3", "wilson_3x4"), np.abs(rows).T, strict=True))


# At t = 0 the signs of y and z do not change the gap, and at t = 1 only their product does.
GAP_LINES = {
    f"t{t:.0f}": [[GapLine(t=t, y=y, L1=L1) for y in ys.tolist()] for L1 in (6, 8)]
    for t, ys in ((0.0, Y), (1.0, np.arange(-50, 51) / 20))
}


def bloch_components() -> xr.Dataset:
    """Fig. 4: R, I and P at the momenta (k1, k2) and at the rotated ones (-k2, k1)."""
    k = 2 * np.pi * np.arange(-100, 100) / 200
    k1, k2 = np.meshgrid(k, k, indexing="ij")
    state, values = u1_matter_gfpeps(0.2785, 0.5469, 0.9575), {}
    for name, momenta in (("", (k1, k2)), ("_rot", (-k2, k1))):
        R, P, I = u1_bloch_components(state, *momenta)
        values |= {f"R{name}": R, f"I{name}": I, f"P{name}": P}
    return xr.Dataset(
        {"value": (("panel", "k1", "k2"), np.stack(list(values.values())), {"units": "1"})},
        {"panel": list(values), "k1": ("k1", k, {"units": "1"}), "k2": ("k2", k, {"units": "1"})},
    )


def chern_numbers() -> pd.DataFrame:
    """Fig. 5: Chern numbers of the parent Hamiltonian of the matter at t = 1."""
    points = [(line, float(y), float(z)) for line, places in LINES.items() for y, z in places]
    chern = [float(u1_matter_gfpeps(1.0, y, z).chern_number(64)) for _, y, z in points]
    return pd.DataFrame(points, columns=["line", "y", "z"]).assign(chern=np.rint(chern).astype(int))


def correlations() -> xr.Dataset:
    """Fig. 6: absolute values of the correlators of the matter on a torus of 50 x 50 sites."""
    normal, pair = u1_realspace_correlators(u1_matter_gfpeps(0.6324, 1.0, 2**0.5), 50, 50)
    x = np.arange(50)
    return xr.Dataset(
        {name: (("x1", "x2"), np.abs(c), {"units": "1"}) for name, c in (("normal", normal), ("pair", pair))},
        {"x1": ("x1", x, {"units": "sites"}), "x2": ("x2", x, {"units": "sites"})},
    )


def gap_maps(lines) -> xr.Dataset:
    """Fig. 8: the whole plane, from the symmetries of the gap."""
    panels = []
    for name, circumferences in lines.items():
        for runs in circumferences:
            half = stacked(runs, "gap")["gap"]
            if name == "t0":
                half = np.concatenate([half[:0:-1], half])
            panels.append(np.concatenate([half[::-1, :0:-1], half], axis=1))
    y, z = (np.concatenate([-axis[:0:-1], axis]) for axis in (Y, Z))
    return xr.Dataset(
        {"gap": (("t", "L1", "y", "z"), np.reshape(panels, (2, 2, len(y), len(z))), {"units": "1"})},
        {
            "t": ("t", [0.0, 1.0], {"units": "1"}),
            "L1": ("L1", [6, 8], {"units": "sites"}),
            "y": ("y", y, {"units": "1"}),
            "z": ("z", z, {"units": "1"}),
        },
    )


def table(runs: dict, columns: Callable[[dict], dict]) -> pd.DataFrame:
    """The settings of all runs beside `columns(results)`. The runs are in lists by the name of the phase."""
    parts = []
    for phase, selection in runs.items():
        for row in (run.results() for run in selection):
            settings = {name: row[name] for name in ("t", "y", "z", "L1") if name in row}
            parts.append(pd.DataFrame({"phase": phase, **settings, **columns(row)}))
    return pd.concat(parts)


def wilson_loops(row: dict) -> dict:
    """Wilson loops, and the Creutz ratios with the next smaller ones."""
    l1, l2 = np.meshgrid(np.arange(1, row["L1"]), HEIGHTS, indexing="ij")
    ratio = np.pad(creutz_ratio(row["wilson"]), ((1, 0), (1, 0)), constant_values=np.nan)
    return {name: x.ravel() for name, x in (("l1", l1), ("l2", l2), ("wilson", row["wilson"]), ("creutz", ratio))}


def strings(runs: dict) -> pd.DataFrame:
    rows = {phase: run.results() for phase, run in runs.items()}
    values = {f"{name}_{phase}": row[name] for name in ("meson", "rho") for phase, row in rows.items()}
    return pd.DataFrame({"l": LENGTHS, **values})


def cut(runs: dict) -> pd.DataFrame:
    """Fig. 18. `gap_L8` is the gap of Fig. 8 for L1 = 8 at √2 z = 2.1, next to z = 1.5. It ends at y = 2.5."""
    row = runs["loops"].results()
    gap = pd.Series(stacked(runs["gap"], "gap")["gap"][:, np.searchsorted(Z, 1.5) - 1])
    values = {name: row[name] for name in ("wilson", "thooft", "meson", "gap")}
    return pd.DataFrame({"y": CUT, **values}).assign(gap_L8=gap)


def diagonal_cut(runs: list) -> pd.DataFrame:
    names = ("L1", "wilson_4x3", "wilson_3x4")
    return pd.concat(pd.DataFrame({"y": DIAGONAL, **{name: run.results()[name] for name in names}}) for run in runs)


def agreement() -> pd.DataFrame:
    """Our values minus the published ones, for the settings that the paper states and for those of its figures."""
    points, maps = read_data(DATA / "published_points.csv"), read_data(DATA / "published_maps.nc")
    differences = {}

    def compare(figure: str, curve: str, setting: str, x, y) -> None:
        """Our values `y` at the abscissas `x`, where the figure has a symbol."""
        shown = points[(points["figure"] == figure) & (points["curve"] == curve)]
        ours = pd.Series(np.asarray(y), np.round(np.asarray(x, float), 4))
        differences[figure, curve, setting] = (ours.reindex(shown["x"]).to_numpy() - shown["y"].to_numpy())

    bloch = read_data(DATA / "bloch.nc")["value"]
    low, high = bloch.min(("k1", "k2")), bloch.max(("k1", "k2"))
    colors = ((bloch - low) / (high - low)).sel(k1=maps["k1"], k2=maps["k2"], method="nearest")
    differences["4", "color", "stated"] = colors.to_numpy() - maps["fig4"].to_numpy()

    ours = read_data(DATA / "correlations.nc")
    for name in ("normal", "pair"):
        values, shown = ours[name], maps["fig6"].sel(correlator=name)
        scaled = xr.where((ours["x1"] == 0) & (ours["x2"] == 0), (1 - (1 - 2 * values) / 2500) / 2, values / 2500)
        for setting, form in (("stated", values), ("divided by 50 x 50", scaled)):
            differences["6", name, setting] = np.log(form.where(values > 1e-15)) - shown

    ours = read_data(DATA / "gap_maps.nc")["gap"]
    for t, L1 in product((0, 1), (6, 8)):
        shown = maps["gap"].sel(t=t, L1=L1).to_numpy()
        differences["8", f"t = {t}, L1 = {L1}", "steps of 0.05 in √2 z"] = ours.sel(t=t, L1=L1).to_numpy() - shown

    ours = read_data(DATA / "loop_correlator.csv")
    for phase in PHASES:
        for L1, shift, setting in ((6, 0, "stated"), (4, 1, "L1 = 4, l2 + 1 rows")):
            rows = ours[(ours["phase"] == phase) & (ours["L1"] == L1)]
            compare("10", phase, setting, rows["distance"] - shift, np.log10(rows["correlator"].abs()))

    ours = read_data(DATA / "wilson_loops.csv")
    for figure, t, phases in (("12", 0, "BCD"), ("16", 1, "ABCD")):
        for phase in phases:
            shown = points[(points["figure"] == figure) & (points["curve"] == phase)]
            both = shown.merge(ours[(ours["phase"] == phase) & (ours["t"] == t)], on=["l1", "l2"], how="left")
            differences[figure, phase, "stated"] = -np.log(both["wilson"]) - both["y_x"]

    ours = read_data(DATA / "gap_against_t.csv")
    for figure, phase in product(("13", "13 inset"), PHASES):
        for setting, (y, z) in (("stated", PHASES[phase]), (f"√2 z = {2**0.5 * FIG13[phase][1]:.1f}", FIG13[phase])):
            rows = ours[(ours["y"] == y) & (ours["z"] == z)]
            compare(figure, phase, setting, rows["t"], rows["gap"])

    ours = read_data(DATA / "strings.csv")
    for (figure, name), phase in product((("14", "meson"), ("17", "rho")), PHASES):
        compare(figure, phase, "stated", ours["l"], np.log(ours[f"{name}_{phase}"]))

    ours = read_data(DATA / "cut.csv")
    compare("18", "wilson", "stated", ours["y"], np.log10(ours["wilson"]))
    compare("18", "meson", "stated", ours["y"], np.log10(ours["meson"]))
    compare("18", "thooft", "stated", ours["y"], ours["thooft"])
    compare("18", "gap", "stated", ours["y"], ours["gap"])
    compare("18", "gap", "L1 = 8, √2 z = 2.1", ours["y"], ours["gap_L8"])

    ours = read_data(DATA / "diagonal_cut.csv")
    for L1, name in product((6, 8), ("4x3", "3x4")):
        rows = ours[ours["L1"] == L1]
        compare("19", "wilson", f"L1 = {L1}, {name}", rows["y"], rows[f"wilson_{name}"])

    rows = []
    for key, difference in differences.items():
        size = np.abs(np.asarray(difference)[np.isfinite(difference)])
        rows.append((*key, size.size, np.median(size), np.sqrt((size**2).mean()), size.max()))
    names = ["figure", "curve", "setting", "points", "median", "rms", "largest"]
    summary = pd.DataFrame(rows, columns=names)
    return summary.assign(**{name: summary[name].map("{:.3g}".format) for name in names[4:]})


FILES = {
    "bloch.nc": (None, bloch_components),
    "chern_numbers.csv": (None, chern_numbers),
    "correlations.nc": (None, correlations),
    "gap_maps.nc": (GAP_LINES, gap_maps),
    "loop_correlator.csv": (
        {phase: [LoopCorrelator(y=y, z=z, L1=L1) for L1 in (4, 6)] for phase, (y, z) in FIG10.items()},
        partial(table, columns=lambda row: {"distance": np.arange(10), "correlator": row["correlator"]}),
    ),
    "wilson_loops.csv": (
        {phase: [WilsonLoops(t=t, y=y, z=z) for t in (0.0, 1.0)] for phase, (y, z) in PHASES.items()},
        partial(table, columns=wilson_loops),
    ),
    "creutz_ratios.csv": (
        {phase: [WilsonLoops(t=0.0, y=y, z=z, L1=L1) for y, z, L1 in places] for phase, places in CREUTZ.items()},
        partial(table, columns=wilson_loops),
    ),
    "gap_against_t.csv": (
        {phase: [GapAgainstMatter(y=y, z=z) for y, z in (PHASES[phase], FIG13[phase])] for phase in PHASES},
        partial(table, columns=lambda row: {"t": MATTER, "gap": row["gap"]}),
    ),
    "strings.csv": ({phase: Strings(y=y, z=z) for phase, (y, z) in PHASES.items()}, strings),
    "cut.csv": ({"loops": Cut(), "gap": GAP_LINES["t1"][1][50:]}, cut),
    "diagonal_cut.csv": ([DiagonalCut(L1=L1) for L1 in (6, 8)], diagonal_cut),
    "agreement.csv": (None, agreement),
}


def plot() -> None:
    for name, (draw, size, files) in FIGURES.items():
        with plotting.style():
            fig = plt.figure(figsize=size)
            draw(fig, *(read_data(DATA / file) for file in files))
            plotting.savefig(fig, HERE / f"repro_1507_{name}.pdf", close=True)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
