r"""The half-filled maps and bond averages of Xu, Kendrick et al., Fig. 2."""

from hashlib import sha256
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from gaussianx import experiment as ex
from gaussianx.observable.microscope import structure_factor

HERE = Path(__file__).resolve().parent
SOURCE_HASH = "835da921c6e78fbcb517be7994e0badbdc0e20bb82056866279027a90bd7a337"
# Extended Data Tables 1 and 2, t'/t -> (U/t, T/t) for the half-filled sample.
PARAMETERS = {
    0.0265: (9.7, 0.26),
    0.26: (8.9, 0.33),
    0.57: (8.2, 0.34),
    0.75: (8.2, 0.32),
    0.97: (9.2, 0.39),
}
MAPS = (0.0265, 0.57, 0.75, 0.97)
CUTS = (MAPS[0], MAPS[-1])
THEORIES = ("longitudinal", "rotated")
L = 8
Z = np.arange(33) / 32
# The four vertices are in units of 2 pi in the reciprocal basis.
VERTICES = np.array([[0, 0], [-2, 1], [-1, 2], [0, 0]]) / 3
PATH = 2 * np.pi * np.stack([np.interp(Z, np.arange(4) / 3, v) for v in VERTICES.T], axis=1)


class Options(ex.Config):
    source: Path | None = None
    """Original Source Data Fig. 2 CSV, for reimport or verification."""
    folder: Path = HERE
    """Location of the measured data, numerical summaries and comparison."""
    write: bool = False
    """Regenerate the comparison and, if supplied, reimport the source."""


def observations(source):
    """Retain one copy per inversion pair and one-based source indices."""
    if sha256(source.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError("Check the Source Data Fig. 2 version and line endings.")
    raw = pd.read_csv(source, header=None, skiprows=2)
    rows = []
    for j, tp in enumerate(MAPS):
        block = raw.iloc[:, 5 * j : 5 * j + 4]
        table = {
            (-int(y), int(x)): (i + 3, value, err) for i, (x, y, value, err) in enumerate(block.to_numpy())
        }
        if set(table) != {(x, y) for x in range(-8, 9) for y in range(-8, 9)}:
            raise ValueError("Expected a complete 17 by 17 map.")
        for (x, y), (i, value, err) in table.items():
            k, opposite, width = table[-x, -y]
            if (value, err) != (opposite, width):
                raise ValueError(f"Inversion partners differ in rows {i} and {k}.")
            if x < 0 or (x == 0 and y < 0):
                continue
            # The two maps in panel d use a longer window than panel a.
            visible = max(abs(x), abs(y), abs(x - y)) <= 3
            if visible or (tp in CUTS and max(abs(x), abs(y)) <= (8 if tp == CUTS[0] else 5)):
                rows.append(
                    dict(
                        panel="a",
                        tp=tp,
                        dx=x,
                        dy=y,
                        row=i,
                        inverse_row=k,
                        column=5 * j + 3,
                        value=value,
                        error=err,
                    )
                )
    for i, row in raw.iloc[:, 54:61].dropna(how="all").iterrows():
        tp = row.iloc[-1]
        for j, (x, y) in enumerate([(1, 0), (1, 1), (2, 1)]):
            value, error = row.iloc[2 * j : 2 * j + 2]
            rows.append(
                dict(
                    panel="b",
                    tp=tp,
                    dx=x,
                    dy=y,
                    row=i + 3,
                    inverse_row=pd.NA,
                    column=55 + 2 * j,
                    value=value,
                    error=error,
                )
            )
    return pd.DataFrame(rows).astype({"inverse_row": "Int64"})


def orbit(x, y):
    """Average over translations, inversion and exchange of the lattice axes."""
    a, b = sorted((abs(x), abs(y)), reverse=True)
    return a, -b if x * y < 0 else b


def expand(data):
    """Recover the periodic cell from the symmetry-reduced predictions."""
    groups = []
    for (tp, theory), rows in data.groupby(["tp", "theory"]):
        U, T = PARAMETERS[tp]
        if not (rows.U.eq(U) & rows["T"].eq(T)).all():
            raise ValueError(f"Check the calibration at {tp}.")
        grid = range(-L // 2, L // 2)
        offsets = [(x, y) for y in grid for x in grid]
        keys = [orbit(*xy) for xy in offsets]
        table = rows.set_index(["dx", "dy"])
        if not table.index.is_unique or set(table.index) != set(keys):
            raise ValueError(f"Check the symmetry orbits for {theory} at {tp}.")
        groups.append(
            table.loc[keys]
            .reset_index(drop=True)
            .assign(dx=[x for x, _ in offsets], dy=[y for _, y in offsets])
        )
    return pd.concat(groups, ignore_index=True)


def transform(offsets, values, q, *, periodic):
    """Split the weight of each half-period equally between its images."""
    if periodic:
        sites, weights, cols = [], [], []
        for i, (x, y) in enumerate(offsets):
            for a in (x, -x) if x == -L // 2 else (x,):
                for b in (y, -y) if y == -L // 2 else (y,):
                    sites.append((a, b))
                    cols.append(i)
                    weights.append((0.5 if abs(a) == L // 2 else 1.0) * (0.5 if abs(b) == L // 2 else 1.0))
        np.testing.assert_array_equal(np.bincount(cols, weights), np.ones(L * L))
        offsets, values = np.asarray(sites), values[..., cols] * weights
    with jax.enable_x64():
        result = np.asarray(structure_factor(offsets, values, q))
    np.testing.assert_allclose(result.imag, 0.0, atol=2e-10)
    return result.real


def profiles(measured, cells, cuts):
    """Check all numerical Fourier means and transform the two experimental maps."""
    curves = []
    for tp in CUTS:
        ref = measured[(measured.panel == "a") & (measured.tp == tp)]
        other = ref[(ref.dx != 0) | (ref.dy != 0)]
        offsets = np.vstack([ref[["dx", "dy"]], -other[["dx", "dy"]]])
        if len(offsets) != (17 if tp == CUTS[0] else 11) ** 2:
            raise ValueError("Incomplete measured Fourier window.")
        values = np.r_[ref.value, other.value]
        signal = transform(offsets, values, PATH, periodic=False)
        for theory in THEORIES:
            group = cells[(cells.tp == tp) & (cells.theory == theory)]
            trace = cuts[(cuts.tp == tp) & (cuts.theory == theory)].sort_values("z")
            mean = transform(group[["dx", "dy"]].to_numpy(), group.prediction.to_numpy(), PATH, periodic=True)
            np.testing.assert_array_equal(trace.z, Z)
            np.testing.assert_allclose(trace.prediction, mean, rtol=0.0, atol=1e-12)
            if not (trace.mc_se.ge(0) & np.isfinite(trace.mc_se)).all():
                raise ValueError("Missing or invalid propagated sampling errors.")
            curves.append(trace.assign(value=signal))
    return pd.concat(curves, ignore_index=True)


def comparison(measured, cells):
    """Score the 76 map entries and 15 bond averages, without reusing the transforms."""
    visible = np.maximum.reduce([abs(measured.dx), abs(measured.dy), abs(measured.dx - measured.dy)]) <= 3
    data = measured[visible].copy()
    if data.groupby("panel").size().to_dict() != {"a": 76, "b": 15}:
        raise ValueError("Check Fig. 2a,b measurement counts.")
    data["id"] = [f"xu23-2{r.panel}-{r.row}-{r.column}" for r in data.itertuples()]
    data["task"] = "xu-frustration-half"
    data["observable"] = [
        "a · Spin correlations" if r.panel == "a" else f"b · Bond ({r.dx},{r.dy})" for r in data.itertuples()
    ]
    data["err_lo"] = data["err_hi"] = data.pop("error")
    rows = []
    for theory in THEORIES:
        table = data.merge(
            cells[cells.theory == theory], how="left", on=["tp", "dx", "dy"], validate="many_to_one"
        )
        if not np.isfinite(table[["prediction", "mc_se", "max_rhat"]]).all().all():
            raise ValueError(f"Missing prediction for {theory}.")
        if not (table.chains.eq(24) & table.mc_se.ge(0)).all():
            raise ValueError(f"Check the number of chains and uncertainties for {theory}.")
        table["reason"] = np.select(
            [~table.spin_explored | table.max_rhat.gt(1.05), table.mc_se.gt(table.err_lo)],
            ["chain_check", "sampling_error"],
            "",
        )
        table["residual"], table["finding"] = ex.compare_intervals(
            table.prediction, table.value, table.err_lo, eligible=table.reason.eq("")
        )
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def load(folder):
    measured = pd.read_csv(folder / "measurements.csv", dtype={"inverse_row": "Int64"})
    cells = expand(pd.read_csv(folder / "estimates.csv"))
    cuts = pd.read_csv(folder / "cuts.csv")
    return comparison(measured, cells), cells, profiles(measured, cells, cuts)


def main(opt):
    if opt.source:
        imported = observations(opt.source)
        if opt.write:
            ex.write_rows(opt.folder / "measurements.csv", imported)
        else:
            saved = pd.read_csv(opt.folder / "measurements.csv", dtype={"inverse_row": "Int64"})
            pd.testing.assert_frame_equal(imported, saved, check_exact=True)
    table, _, cuts = load(opt.folder)
    filename = opt.folder / "comparison.csv"
    if opt.write:
        ex.write_rows(filename, table)
    else:
        saved = pd.read_csv(filename, keep_default_na=False, dtype={"inverse_row": "Int64"})
        pd.testing.assert_frame_equal(table, saved, rtol=0, atol=1e-12)
    print(table.groupby(["theory", "panel", "finding"]).size().unstack())
    print(cuts.loc[cuts.z.eq(0.5), ["tp", "theory", "value", "prediction", "mc_se"]])


if __name__ == "__main__":
    ex.run_cli(Options, main)
