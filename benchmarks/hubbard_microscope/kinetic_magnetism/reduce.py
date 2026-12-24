r"""Reduce the stored chains to the correlation functions of arXiv:2612.33146 with jackknife errors.

The longitudinal part $4\langle S^zS^z\rangle$ and the transverse part
$\langle S^+S^-+S^-S^+\rangle$ of $C^{(2)}$ are equal in the thermal state.
The table contains both and their average with inverse-variance weights. The
fields couple to $S^z$, so near half filling the longitudinal part relaxes
slowly and the transverse part has the smaller error.

The unsigned mixture breaks the spin symmetry. We average it over spin
rotations, which gives the parts the weights 1/3 and 2/3.

The column `halves` compares the first and the second half of all chains. It is
the squared difference in units of its jackknife variance, averaged over all
quantities, and lies near one for stationary chains.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np

from gaussianx import experiment as ex

from observables import ACROSS, BRIDGE, CHARGES, DIAMOND, DISTANCES, OPPOSITE, SQUARE
from sample import HERE, Batch
from trajectories import Trajectories

KEY = ("size", "beta", "mu", "dt", "u", "diagonal", "second")
CURVE = ("size", "particles", "T", "dt", "u", "diagonal", "second")


class Options(ex.Config):
    """Pool all finished batches below `root` into one table, `points.csv` or, for the unsigned mixture, `unsigned.csv`."""

    root: Path = Path("runs/kinetic-magnetism")
    output: Path = HERE / "points.csv"
    unsigned: bool = False


def derive(mean, rotated):
    """Quantities of the paper from the pooled means of sign times observable, a mapping of arrays."""
    sign = mean["sign"]
    out = {"doping": mean["density"] / sign - 1, "holes": mean["holes"] / sign, "doublons": mean["doublons"] / sign}
    spin = {}
    for x, y in DISTANCES:
        along, across = (mean[f"{part} {x},{y}"] / sign for part in ("zz", "xy"))
        # The same part as in the correlations next to dopants, whose noise then largely cancels in C3 and C4.
        spin[x, y] = (along + 2 * across) / 3 if rotated else along
        out |= {f"C2 {x},{y}": spin[x, y], f"C2 {x},{y} longitudinal": along, f"C2 {x},{y} transverse": across}
    for charge in CHARGES:
        def bond(place, name):
            return mean[f"{charge} {place} {name}"] / mean[f"{charge} {place}"]

        out[f"{charge} C3 square"] = bond("one", SQUARE) - spin[1, 0]
        out[f"{charge} C3 diamond"] = bond("one", DIAMOND) - spin[1, 1]
        out[f"{charge} across"] = bond("one", ACROSS)
        out[f"{charge} C4 axial"] = bond("axial", OPPOSITE) - spin[1, 0]
        out[f"{charge} C4 diagonal"] = bond("diagonal", BRIDGE) - spin[1, 1]
        out[f"{charge} axial pairs"] = mean[f"{charge} axial"] / sign
        out[f"{charge} diagonal pairs"] = mean[f"{charge} diagonal"] / sign
        for name in ("split", "aligned", "single"):
            out[f"{charge} E {name}"] = (mean[f"{charge} {name}"] / mean[f"{charge} alternating"]
                                         / (mean[f"spin {name}"] / mean["spin alternating"]))
    return out


def leave_one_out(chains, names, rotated):
    """Values of `derive` for all chains and with one chain left out at a time."""
    n, total = len(chains), chains.sum(0)
    return tuple(derive(dict(zip(names, mean)), rotated) for mean in (total / n, ((total - chains) / (n - 1)).T))


def variance(parts):
    """Jackknife variance."""
    return (len(parts) - 1) * np.var(parts)


def jackknife(chains, names, rotated):
    """Values and standard errors of `derive`. Without the rotation average, combine both parts of the spin correlations."""
    values, parts = leave_one_out(chains, names, rotated)
    if not rotated:
        for name in (f"C2 {x},{y}" for x, y in DISTANCES):
            along, across = (f"{name} {part}" for part in ("longitudinal", "transverse"))
            weight = variance(parts[across]) / (variance(parts[along]) + variance(parts[across]))
            for table in (values, parts):
                table[name] = weight * table[along] + (1 - weight) * table[across]
    return values, {k: np.sqrt(variance(v)) for k, v in parts.items()}


def drift(halves, names, rotated):
    """Mean squared difference between the two halves of all chains in units of its variance."""
    (a, a_parts), (b, b_parts) = (leave_one_out(half, names, rotated) for half in halves)
    pairs = [((a[k] - b[k]) ** 2, variance(a_parts[k] - b_parts[k])) for k in a]
    # A conserved particle number has no variance.
    return np.mean([square / spread for square, spread in pairs if spread > 1e-20])


def collect(root, kind=Batch, fields=KEY):
    """Means over both halves of every chain, pooled over the batches of a point."""
    points, names = defaultdict(list), {}
    for run in ex.runs(root):
        if run.complete:
            batch, data = ex.load(run.config_path, kind), run.load_arrays()
            key = tuple(getattr(batch, k) for k in fields)
            points[key].append(np.stack([half.mean(1) for half in np.split(data["signed"], 2, axis=1)]))
            names[key] = list(data["observable"])
    return {key: (np.concatenate(parts, axis=1), names[key]) for key, parts in points.items()}


def main(options: Options):
    rows, fields = [], CURVE if options.unsigned else KEY
    for key, (halves, names) in sorted(collect(options.root, Trajectories if options.unsigned else Batch, fields).items()):
        chains, point = halves.mean(0), dict(zip(fields, key))
        values, errors = jackknife(chains, names, options.unsigned)
        sign = chains[:, 0]
        row = point | {"chains": len(chains), "halves": drift(halves, names, options.unsigned),
                       "sign": sign.mean(), "sign error": sign.std(ddof=1) / np.sqrt(len(sign))}
        for name, value in values.items():
            row |= {name: value, f"{name} error": errors[name]}
        rows.append({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})
    ex.write_rows(options.output, rows)
    print(len(rows), "points in", options.output)


if __name__ == "__main__":
    ex.run_cli(Options, main)
