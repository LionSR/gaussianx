"""Match every printed Fig. 5 feature to the undamped long-window spectra of `gram.py`."""

from pathlib import Path

import pandas as pd
import tyro

HERE = Path(__file__).parent


def main(n: int = 50, reach: float = 0.12, write: bool = False):
    """Nearest computed line to each printed feature, per spectral definition.

    Args:
        n: Ring size of `../peaks_N<n>.csv`.
        reach: Largest accepted frequency distance for a match, in t0.
        write: Regenerate `windows.csv`.
    """
    printed = pd.read_csv(HERE / "peaks.csv")
    computed = pd.read_csv(HERE.parent / f"peaks_N{n}.csv")
    rows = []
    for feature in printed.itertuples():
        for definition, lines in computed[computed.case == feature.series].groupby(
            "definition"
        ):
            line = lines.loc[(lines.omega - feature.omega_t0).abs().idxmin()]
            if abs(line.omega - feature.omega_t0) > reach:
                continue
            rows.append(
                {
                    "series": feature.series,
                    "feature": feature.feature,
                    "definition": definition,
                    "T": line["T"],
                    "paper_omega": feature.omega_t0,
                    "dw_read": feature.dw,
                    "omega": line.omega,
                    "delta_omega": line.omega - feature.omega_t0,
                    "position_within": abs(line.omega - feature.omega_t0) <= feature.dw,
                    "paper_A": feature.A_plot,
                    "dA_read": feature.dA,
                    "height": line.height,
                    "height_ratio": line.height / feature.A_plot,
                    "weight": line.weight,
                    "paper_FWHM": feature.FWHM_t0,
                    "FWHM": line.FWHM,
                }
            )
    table = pd.DataFrame(rows)
    summary = table.groupby("definition").agg(
        matched=("feature", "size"),
        positions_within=("position_within", "sum"),
        max_delta_omega=("delta_omega", lambda d: abs(d).max()),
        median_height_ratio=("height_ratio", "median"),
    )
    print(table.round(4).to_string(index=False))
    print(summary.round(4).to_string())
    if write:
        table.to_csv(
            HERE / "windows.csv", index=False, lineterminator="\n", float_format="%.6g"
        )


if __name__ == "__main__":
    tyro.cli(main)
