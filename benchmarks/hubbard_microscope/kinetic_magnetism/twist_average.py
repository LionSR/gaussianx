"""Equal-weight averaging of signed moments over independent boundary twists.

A chain is sampled from the absolute-weight distribution of its own twist.
Normalizing only after pooling different twists replaces the desired equal
physical weights by weights proportional to the mean signs (and chain counts).
Conditioned observables must be formed after averaging physical joint moments.
"""

import numpy as np


def normalize(means):
    """Convert signed moments into physical moments for one twist."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return means / means[..., :1]


def moments_and_replicates(groups):
    """Equal-twist moments and grouped leave-one-chain-out replicates.

    Every group contains independent chain means for one twist. Each jackknife
    replicate deletes one chain from one group, leaving all others unchanged.
    Keep the groups separate: their jackknife variance factors may differ.
    """
    if not groups or any(g.ndim != 2 or len(g) < 2 for g in groups):
        raise ValueError("At least two independent chains per boundary condition are required.")
    physical = [normalize(g.mean(0)) for g in groups]
    full = np.mean(physical, axis=0)
    parts = [(normalize((g.sum(0) - g) / (len(g) - 1)) +
              sum((x for j, x in enumerate(physical) if j != i), np.zeros_like(full))) / len(groups)
             for i, g in enumerate(groups)]
    return full, parts


def variance(parts):
    """Independent-stratum delete-one jackknife variance for a scalar."""
    return sum((len(p) - 1) * np.var(p) for p in parts)


def sign_statistics(groups):
    """Mean sign diagnostics and the weakest per-twist significance."""
    sign = np.array([g[:, 0].mean() for g in groups])
    error = np.array([g[:, 0].std(ddof=1) / np.sqrt(len(g)) for g in groups])
    with np.errstate(divide="ignore", invalid="ignore"):
        significance = np.divide(sign, error, out=np.full_like(sign, -np.inf), where=error > 0)
    significance[(error == 0) & (sign > 0)] = np.inf
    return sign, error, float(significance.min())
