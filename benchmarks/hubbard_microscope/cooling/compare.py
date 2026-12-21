r"""Compare Fig. 3d at the measured temperature and keep the thermometer separate."""

from hashlib import sha256
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from gaussianx import experiment as ex
from gaussianx.lattice import rectangular_hopping
from gaussianx.models.hubbard_exchange import spin_products
from gaussianx.observable.microscope import structure_factor

HERE = Path(__file__).resolve().parent
WORKBOOK = "b0b31e29c6e58887396870852f7df38db978a6a6fc1e279428e2823d77560c6e"
THEORIES = ("heisenberg", "dressed")
U = 8.3
TEMPERATURES = (0.046, 0.1, 0.15, 0.25)
SCAN = sorted({i / 100 for i in range(1, 26)} | set(TEMPERATURES))
Y, X = (np.indices((21, 21)) - 10).reshape(2, -1)
D2 = X**2 + Y**2
WEDGE = (X >= Y) & (Y >= 0) & (D2 <= 100)
SHELLS = np.unique(D2[(D2 > 0) & (D2 <= 81)])
RADIAL = D2[:, None] == SHELLS
RADIAL = RADIAL / RADIAL.sum(axis=0)
DISK = np.where(D2 <= 36, (-1) ** D2, 0) / 113


class Options(ex.Config):
    """Rebuild or verify the measurement table, optionally from the original Fig. 3 workbook."""

    folder: Path = HERE
    workbook: Path | None = None
    check: bool = False


def source_rows(path):
    """Extract the workbook cells used as measurements or plot references."""
    from openpyxl import load_workbook

    if sha256(path.read_bytes()).hexdigest() != WORKBOOK:
        raise ValueError("Check the revision of the Fig. 3 workbook.")
    book = load_workbook(path, data_only=True)
    c, d, e, f = (book["Panel " + p] for p in "cdef")
    yield dict(series="on_site", cell="J10", value=c["J10"].value)
    # Averages of the separate real-space map are provenance checks.
    # Panel d and panel f supply the actual comparison and thermometer.
    disk = [(i*i+j*j, c.cell(row=10+i, column=10+j).value)
            for i in range(-6, 7) for j in range(-6, 7) if i*i+j*j <= 36]
    yield dict(series="map_axial_mean", cell="J9,I10,K10,J11",
               value=np.mean([v for d, v in disk if d == 1]))
    yield dict(series="map_staggered_moment", cell="D4:P16",
               value=np.mean([(-1)**d * v for d, v in disk]))
    # The paper gives the same 26 abscissae for the four numerical curves.
    points = [v.value for v in d["A"][2:] if v.value is not None]
    for col in ("E", "I", "M"):
        np.testing.assert_array_equal(
            points, [v.value for v in d[col][2:] if v.value is not None]
        )
    grid = {round(x * x): x for x in points}
    if len(grid) != 26 or d["Q1"].value != "Experiment":
        raise ValueError("Unexpected distance grid.")
    for x, y, error in d.iter_rows(min_row=3, min_col=17, max_col=19):
        d2 = round(x.value**2)
        if abs(np.sqrt(d2) - x.value) > 0.0005:
            raise ValueError(f"No integer squared distance for {x.value}.")
        yield dict(
            series="radial",
            cell=y.coordinate,
            x=x.value,
            value=y.value,
            err_lo=error.value,
            err_hi=error.value,
            d2=d2,
            curve_x=grid.get(d2),
        )
    yield dict(series="peak", cell="AG33", value=e["AG33"].value)
    for i, val in enumerate(e["BN"][1:]):
        np.testing.assert_allclose(
            val.value, e.cell(i + 2, i + 1).value, atol=1e-12, rtol=0
        )
        yield dict(series="cut", cell=val.coordinate, x=i, value=val.value)
    for x, y in f.iter_rows(min_row=2, max_col=2):
        yield dict(series="calibration", cell=y.coordinate, x=x.value, value=y.value)
    yield dict(
        series="moment",
        cell="E2",
        x=f["E4"].value,
        value=f["E2"].value,
        err_lo=f["E3"].value,
        err_hi=f["E3"].value,
    )
    yield dict(
        series="temperature",
        cell="E4",
        value=f["E4"].value,
        err_lo=-f["E5"].value,
        err_hi=f["F5"].value,
    )


def spin_maps(c):
    """Apply the equal-time operator to a 21 × 21 displacement window."""
    with jax.enable_x64():
        h = rectangular_hopping((21, 21)) / U
        corrected = spin_products(c, h, origin=len(D2) // 2).equal_time
        return np.stack((c, corrected), axis=-2)


def moments(sums):
    """Transform the disk sum, taking the contact contribution only once."""
    m, shifted, nearest = np.moveaxis(sums, -1, 0)
    return np.stack((m, m + (8 / U**2) * (shifted - m + (1 + nearest) / 113)), axis=-1)


def maps(c):
    """Return Fig. 3c and 3e arrays with the first row at the top."""
    valid = D2 < 81
    i, j = np.indices((64, 64))
    q = np.pi * np.stack((j, 63 - i), axis=-1) / 32
    with jax.enable_x64():
        s = np.asarray(
            structure_factor(np.stack((X[valid], Y[valid]), axis=-1), c[valid], q)
        )
    np.testing.assert_allclose(s.imag, 0.0, atol=1e-11)
    np.testing.assert_allclose(s.real[31, 32], c[valid] @ (-1) ** D2[valid], atol=1e-11)
    np.testing.assert_allclose(s.real.mean(), c[D2 == 0].item(), atol=1e-11)
    return np.where(valid, c, np.nan).reshape(21, 21)[2:-2, 2:-2], s.real


def data(folder, reference):
    """Reconstruct both predictions from the same translation-averaged spin data."""
    wedge = pd.read_csv(folder / "spin.csv").set_index(["T", "dx", "dy"]).C
    x, y = np.maximum(abs(X), abs(Y)), np.minimum(abs(X), abs(Y))
    idx = [
        (t, a, b) for t in TEMPERATURES for a, b in zip(x[WEDGE], y[WEDGE], strict=True)
    ]
    np.testing.assert_array_equal(wedge.index.to_list(), idx)
    # Inputs beyond radius 10 cannot enter an output at radius <= 9.
    c = np.zeros((len(TEMPERATURES), len(X)))
    valid = D2 <= 100
    c[:, valid] = [
        wedge.loc[[(t, a, b) for a, b in zip(x[valid], y[valid], strict=True)]]
        for t in TEMPERATURES
    ]
    np.testing.assert_array_equal(c[:, D2 == 0], 1)
    if not np.all((0 <= c * (-1) ** D2) & (c * (-1) ** D2 <= 1)):
        raise ValueError("Invalid checkerboard sign or normalization.")
    profiles = spin_maps(c)
    scan = pd.read_csv(folder / "thermometer.csv")
    np.testing.assert_allclose(scan["T"], SCAN, atol=1e-12, rtol=0)
    scan[list(THEORIES)] = moments(scan[["moment", "shifted", "nearest"]].to_numpy())
    np.testing.assert_allclose(
        scan[scan["T"].isin(TEMPERATURES)][list(THEORIES)],
        profiles @ DISK,
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        reference[reference.series == "temperature"].value, TEMPERATURES[0]
    )
    radial = reference[reference.series == "radial"].copy()
    np.testing.assert_array_equal(radial.d2, SHELLS)
    if radial.curve_x.count() != 26:
        raise ValueError("Expected 26 theory abscissae.")
    errors = (
        pd.read_csv(folder / "errors.csv").set_index(["T", "theory", "d2"]).sort_index()
    )
    if not errors.index.is_unique or len(errors) != len(THEORIES) * len(
        TEMPERATURES
    ) * len(SHELLS):
        raise ValueError("Check the sampling diagnostics for radial profiles.")
    for k, theory in enumerate(THEORIES):
        curves = radial.copy()
        for t, profile in zip(TEMPERATURES, profiles[:, k], strict=True):
            curves[t] = profile @ RADIAL
            curves[f"se_{t}"] = errors.loc[(t, theory)].reindex(SHELLS).mc_se.to_numpy()
        if curves[[f"se_{t}" for t in TEMPERATURES]].isna().any().any():
            raise ValueError("Missing sampling errors.")
        yield (
            theory,
            profiles[0, k],
            curves,
            scan,
            errors.loc[(TEMPERATURES[0], theory)],
        )


def comparison(folder, reference):
    """Check estimates at the experimental resolution before testing the intervals."""
    temp = TEMPERATURES[0]
    target = reference.loc[reference.series == "moment"].iloc[0]
    for theory, _, curves, scan, errors in data(folder, reference):
        radial = curves.assign(
            panel="3d",
            observable="d · Staggered correlation",
            prediction=curves[temp] * (-1.0) ** curves.d2,
            mc_se=curves[f"se_{temp}"],
            x_label="Distance (sites)",
        )
        stats = errors.reindex(SHELLS)
        stable = (
            stats.abs().max(axis=1, skipna=False).to_numpy() <= radial.err_lo.to_numpy()
        )
        good = (
            (scan[theory + "_rhat"] <= 1.05)
            & (scan[theory + "_share"] < 0.8)
            & (
                scan[[theory + k for k in ("_se", "_shift", "_direct")]]
                .abs()
                .max(axis=1, skipna=False)
                <= target.err_lo
            )
        )
        if not good.all():
            raise ValueError(f"Unresolved temperature curve for {theory}.")
        t0 = scan[scan["T"] == temp].iloc[0]
        m = reference[reference.series == "moment"].assign(
            panel="3f",
            observable="f · Squared moment (calibration)",
            prediction=t0[theory],
            mc_se=t0[theory + "_se"],
            x_label="T/t",
        )
        points = pd.concat([radial, m], ignore_index=True)
        parity = (-1.0) ** points.d2.fillna(0)
        residual, finding = ex.compare_intervals(
            points.prediction,
            points.value,
            points.err_lo,
            points.err_hi,
            eligible=np.r_[stable, False],
        )
        reason = np.where(finding == "inconclusive", "sampling_checks", "").astype(
            object
        )
        reason[-1] = "temperature_calibration"
        points["task"] = "xu-cold-spin"
        points["id"] = "xu25-" + points.panel + "-" + points.cell
        points["theory"] = theory
        points["T"] = temp
        points["raw_value"], points["raw_prediction"] = (
            points.value * parity,
            points.prediction * parity,
        )
        points["residual"], points["finding"], points["reason"] = (
            residual,
            finding,
            reason,
        )
        yield points[
            (
                "task theory id observable value err_lo err_hi prediction residual "
                "raw_value raw_prediction mc_se finding reason x x_label d2 T panel cell"
            ).split()
        ]


def save_or_check(frame, path, check):
    if check:
        actual = pd.read_csv(path)
        pd.testing.assert_frame_equal(
            frame.replace("", np.nan),
            actual,
            check_dtype=False,
            check_column_type=False,
            atol=1e-12,
            rtol=0,
        )
    else:
        ex.write_rows(path, frame)


def main(opt):
    path = opt.folder / "source.csv"
    if opt.workbook:
        save_or_check(pd.DataFrame(source_rows(opt.workbook)), path, opt.check)
    reference = pd.read_csv(path)
    points = pd.concat(comparison(opt.folder, reference), ignore_index=True)
    save_or_check(points, opt.folder / "comparison.csv", opt.check)
    print(points.groupby(["theory", "panel", "finding"]).size().to_string())


if __name__ == "__main__":
    ex.run_cli(Options, main)
