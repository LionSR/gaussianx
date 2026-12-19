"""Score the saved site-resolved traces against Guo's Fig. 1 source values."""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ref = np.genfromtxt(
        HERE / "reference.csv", names=True, dtype=None, encoding="utf8", delimiter=","
    )
    dest = HERE / "individual"
    rows = []
    for pattern in ("zero", "group3"):
        for axis in "xy":
            path = dest / f"{pattern}_{axis}_b4_s4_k6_n17_dt0.25.csv"
            data = np.genfromtxt(
                path, names=True, dtype=None, encoding="utf8", delimiter=","
            )
            # Experimental values repeat across M, not independent samples.
            obs = ref[(ref["initial"] == axis) & (ref["clusters"] == 2)]
            np.testing.assert_array_equal(data["time_ms"], obs["time_ms"])
            diff = np.stack([data[k] - obs[k] for k in "xyz"])
            se = np.stack([obs["se_" + k] for k in "xyz"])
            rows.append(
                [
                    pattern,
                    axis,
                    np.sum((diff / se) ** 2),
                    np.sqrt(np.mean(diff**2)),
                    np.sqrt(np.mean((data["s2"] - obs["s2"]) ** 2)),
                    data["s2"][-1],
                    data["run"][0],
                ]
            )
    with (dest / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator=chr(10))
        writer.writerow("pattern initial chi2 rms_pauli rms_s2 final_s2 run".split())
        writer.writerows(rows)


if __name__ == "__main__":
    main()
