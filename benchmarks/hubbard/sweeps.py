"""Check released NeuralHubbard Table S4 data; no weights or model required."""

import argparse
import csv
from decimal import Decimal
from pathlib import Path

import numpy as np


def energy_statistics(means, second_moments, sites):
    """Return (E/N, Var(H)/N) and maximum separate block-jackknife errors.

    Inputs are the two sweep means of total energy and its second moment.
    Recompute the nonlinear variance inside each delete-block replicate.
    Each block has 1, 2, 4 or 8 sweeps; at least eight blocks must remain.
    """
    data = np.stack((means, second_moments), axis=-1)

    def per_site(moments):
        m, q = moments.T
        return np.stack((m, q - m**2), axis=-1) / sites

    errors = []
    for length in (1, 2, 4, 8):
        count = len(means) // length
        if count < 8:
            break
        blocks = data[: count * length].reshape(count, length, 2).sum(axis=1)
        estimates = per_site((blocks.sum(axis=0) - blocks) / (length * (count - 1)))
        errors.append(np.sqrt(count - 1) * estimates.std(axis=0))
    return per_site(data.mean(axis=0)), np.max(errors, axis=0)


def check(directory):
    """Match all four published columns at each row's reported precision."""
    with Path(__file__).with_name("reference.csv").open() as fp:
        for row in csv.DictReader(fp):
            name = row["state"]
            with np.load(directory / f"{name}.npz", allow_pickle=False) as data:
                Lx, Ly = int(row["Lx"]), int(row["Ly"])
                assert (data["Lx"], data["Ly"], data["n_samples"]) == (Lx, Ly, 8192)
                mean, err = energy_statistics(data["E_mean"], data["E_sqr"], Lx * Ly)
            for k, value, se in zip(
                ("E_per_site", "VarH_per_site"), mean, err, strict=True
            ):
                precision = Decimal(row[k])
                assert Decimal(str(value)).quantize(precision) == precision, (
                    name,
                    k,
                    value,
                )
                assert Decimal(str(se)).quantize(precision) == Decimal(
                    row[k + "_SE"]
                ), (name, k, se)
            print(
                f"{name:24s} E/N={mean[0]:.9f} ± {err[0]:.8f}  Var/N={mean[1]:.9f} ± {err[1]:.8f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="directory containing the six NPZ files"
    )
    check(parser.parse_args().directory)
