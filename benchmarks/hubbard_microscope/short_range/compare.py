"""Fit one chemical potential per theory and density, then compare both bonds."""
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from gaussianx import experiment as ex
from gaussianx.observable import thermal

HERE = Path(__file__).resolve().parent
METHODS = ("tdvp", "real20", "exchange", "ed")
L, U = 12, 6.5


class Options(ex.Config):
    """Compare the two bonds with each theory on the same measurement grid."""
    canonical: Path = HERE / "canonical.csv.gz"
    output: Path | None = None
    """Directory for regenerated CSVs. By default verify the two stored tables."""


def measurements():
    data = pd.read_csv(HERE.parent / "square/measurements.csv")
    pairs = data[data.d2.isin([1, 2])].sort_values(["T", "d2"]).reset_index(drop=True)
    if (len(pairs) != 238 or not pairs.id.is_unique or not pairs.row.is_unique
            or pairs["T"].nunique() != 119 or not pairs.err_ssFlip.gt(0).all()
            or not np.isfinite(pairs[["value", "err_ssFlip", "T", "delta"]]).all().all()):
        raise ValueError("Expected 119 measured profiles with two distinct short bonds each.")
    np.testing.assert_array_equal(pairs.d2, np.tile([1, 2], 119))
    coords = pairs[["T", "delta"]].to_numpy()
    np.testing.assert_array_equal(coords[::2], coords[1::2])
    return pairs


def compare(canonical, pairs):
    """Mix the 25 canonical traces before computing any errors."""
    temperatures, delta = pairs[["T", "delta"]].to_numpy()[::2].T
    charges = np.arange(2*L + 1)
    index = pd.MultiIndex.from_product(
        [METHODS, temperatures, charges], names=["method", "T", "particles"]
    )
    table = canonical.set_index(index.names)
    if not table.index.sort_values().equals(index.sort_values()):
        raise ValueError("The four methods must supply the same temperatures and particle sectors.")
    values = table.loc[index, ["log_z", "c10", "c11"]].to_numpy().reshape(-1, charges.size, 3)
    if not np.isfinite(values).all() or np.max(np.abs(values[..., 1:])) > 1 + 1e-9:
        raise ArithmeticError("Invalid thermal mass or spin correlation.")
    sectors = thermal.Trace(values[..., 0], values[..., 1:])
    targets = np.tile(L * (1 + delta), len(METHODS))
    with jax.enable_x64():
        mix = jax.vmap(thermal.match_charge, in_axes=(0, None, 0))(sectors, charges, targets)
        if not np.asarray(mix.converged).all():
            raise ArithmeticError("The chemical potential failed to reproduce the measured density.")
        residual = np.max(np.abs(np.asarray(mix.residual))) / L
        values = np.asarray(mix.trace.moments).reshape(len(METHODS), -1)
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite prediction.")
    predictions = pairs[["id", "row"]].copy()
    predictions[list(METHODS)] = values.T
    errors = abs(values - pairs.value.to_numpy())
    inside = (errors <= pairs.err_ssFlip.to_numpy()).sum(axis=1)
    exact_error = abs(values - predictions.ed.to_numpy()).mean(axis=1)
    summary = pd.DataFrame(dict(method=METHODS, points=len(pairs), mae_to_ed=exact_error,
                                mae=errors.mean(axis=1), within=inside))
    summary.loc[summary.method == "ed", "mae_to_ed"] = np.nan
    print(f"Maximum absolute density residual {residual:.3g}")
    print(summary.to_string(index=False))
    return predictions.sort_values("row").reset_index(drop=True), summary


def main(options: Options):
    predictions, summary = compare(pd.read_csv(options.canonical), measurements())
    for name, result in [("predictions.csv", predictions), ("summary.csv", summary)]:
        if options.output is None:
            pd.testing.assert_frame_equal(
                result, pd.read_csv(HERE / name), rtol=0, atol=1e-11
            )
        else:
            options.output.mkdir(parents=True, exist_ok=True)
            ex.write_rows(options.output / name, result, float_format="%.13g")


if __name__ == "__main__":
    ex.run_cli(Options, main)
