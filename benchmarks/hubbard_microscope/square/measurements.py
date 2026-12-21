"""Read the signed spin correlations in the Edmond release of Chalopin et al."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DIGEST = "6ac0ad8d810f260feeadc61a7a9af13ea5958b319a7ff49d63e1d9017ee063a9"
# First one-based line (including the header) of each profile in Fig. 2a,
# grouped by the three temperature columns, in decreasing |doping|.
PROFILES = ((706, 1366, 2334), (4226, 1454, 2466), (3522, 2554))
SHELLS = {1: "c10", 2: "c11", 4: "c20", 5: "c21", 8: "c2"}


def extract(path: Path) -> pd.DataFrame:
    """Keep five shells everywhere and the rest of the plotted points in Fig. 2a."""
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected rectifiedSpinCorrelations.csv from Edmond version 1.0")
    data = pd.read_csv(path)
    data["row"] = data.index + 2
    data["d2"] = np.rint(data.dist**2).astype(int)
    np.testing.assert_allclose(np.sqrt(data.d2), data.dist, atol=5e-5, rtol=0)
    # ssFlip is the staggered correlation, also when the input is negative.
    data["value"] = (-1)**data.d2 * data.ssFlip
    data["id"] = [
        f"chalopin-2-0-{SHELLS.get(d, 'c2')}-{r}" for d, r in zip(data.d2, data.row, strict=True)
    ]
    groups = data.groupby(["T", "delta"])
    first = groups.row.transform("min")
    shown = first.isin([r for column in PROFILES for r in column]) & (data.d2 <= 53)
    short = data.d2.isin(SHELLS)
    if (groups.ngroups != 119 or shown.sum() != 8 * 26
            or not data[short].groupby(["T", "delta"]).d2.agg(tuple).map(
                lambda ds: ds == tuple(SHELLS)
            ).all() or short.sum() != 119 * 5):
        raise ValueError("Inconsistent distances or source profiles")
    return data.loc[short | shown, [
        "id", "row", "T", "err_T", "delta", "err_delta", "dist", "d2", "ssFlip", "value", "err_ssFlip",
    ]].reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--check", action="store_true", help="Compare with the saved table")
    args = parser.parse_args()
    table = extract(args.source)
    output = HERE / "measurements.csv"
    if args.check:
        pd.testing.assert_frame_equal(pd.read_csv(output), table, check_exact=True)
    else:
        table.to_csv(output, index=False)
    print(f"{len(table)} signed correlations from {args.source.name}")
