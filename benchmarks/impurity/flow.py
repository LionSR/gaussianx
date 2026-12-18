"""Imaginary-time histories of Eq. (30) against the fixed-point solver of Fig. 8."""

import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro

from gaussianx.gaussian import bosons
from gaussianx.models import impurity as sb

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
GRID = [round(0.05 * i, 2) for i in range(1, 21)]
# (alpha, Delta, horizon, sampling interval) in each study.
STUDIES = {
    # Long histories on the three cuts of Fig. 8(c), at the largest N_perp of
    # Fig. 8(d) and on the steep part of the alpha = 1 edge.
    "points": (
        [(0.5, 0.01), (1.0, 0.01), (0.5, 0.1), (1.0, 0.1), (1.0, 0.2)]
        + [(1.0, 0.25), (1.0, 0.35), (0.75, 0.5), (0.5, 1.0), (1.0, 1.0)],
        8000.0,
        50.0,
    ),
    # Short histories along the cuts of Fig. 8(c) and the edge alpha = 1.
    "cuts": (
        sorted(
            {(a, D) for D in (0.01, 0.1, 1.0) for a in GRID} | {(1.0, D) for D in GRID}
        ),
        1500.0,
        50.0,
    ),
}


def seeds(k, g):
    """Vacuum, and the Delta = 0 displaced oscillators."""
    eye, zero = jnp.eye(2 * k.size), jnp.zeros_like(k)
    return {
        "vacuum": (jnp.zeros(2 * k.size), eye),
        "displaced": (jnp.concatenate((g / k, zero)), eye),
    }


def fixed_point(model):
    """E, m_x, N_perp at the lower-energy root of the stationary iteration."""
    k, g, _ = model
    roots = [sb.stationary(*model, seed).value for seed in (0 * k, g / k)]
    values = [np.asarray(jnp.stack(sb.observables(y, *model)[:3])) for y in roots]
    return min(values, key=lambda v: v[0])


def settled(mask, tau):
    """Earliest sampled tau from which the mask holds to the end."""
    failing = np.flatnonzero(~mask)
    if failing.size == 0:
        return tau[0]
    return tau[failing[-1] + 1] if failing[-1] + 1 < tau.size else np.nan


def history(point, name, modes, step, horizon, sample):
    """One flow: its sampled rows and a summary against the fixed point."""
    alpha, Delta = point
    stride, samples = round(sample / step), round(horizon / sample)
    tau = sample * np.arange(samples + 1)
    model = (*sb.ohmic(modes, alpha), Delta)
    target = fixed_point(model)
    start = time.perf_counter()
    final, rows = sb.relax(seeds(*model[:2])[name], *model, step, samples, stride)
    E, mx, N_perp, rhs, squeezing = np.asarray(rows).T
    seconds = time.perf_counter() - start
    label = {"alpha": alpha, "Delta": Delta, "seed": name}
    columns = {"E": E, "mx": mx, "N_perp": N_perp, "rhs_inf": rhs, "max_SX": squeezing}
    summary = (
        label
        | dict(zip(("E_fixed", "mx_fixed", "N_perp_fixed"), target, strict=True))
        | {
            "E_flow_minus_fixed": E[-1] - target[0],
            "mx_flow_minus_fixed": mx[-1] - target[1],
            "N_perp_flow_minus_fixed": N_perp[-1] - target[2],
            "rhs_inf_final": rhs[-1],
            "tau_rhs_1e-6": settled(rhs < 1e-6, tau),
            "tau_rhs_1e-10": settled(rhs < 1e-10, tau),
            "tau_energy_1e-6": settled(E - target[0] < 1e-6, tau),
            "largest_energy_increase": np.diff(E).max(),
            "purity_defect": float(
                abs(bosons.symplectic_eigenvalues(final[1]) - 1).max()
            ),
            "seconds": seconds,
        }
    )
    return pd.DataFrame(label | {"tau": tau} | columns), summary


def main(
    study: Literal["points", "cuts"],
    /,
    output: Path = HERE,
    modes: int = 200,
    step: float = 0.5,
    jobs: int = 1,
):
    """Write flow_<study>.csv and flow_<study>_summary.csv, rewritten after each run.

    Args:
        study: Long histories at ten points, or short ones along the cuts.
        output: Directory for the two tables.
        modes: Bath size N_b.
        step: RK4 step in imaginary time.
        jobs: Worker processes, one flow each.
    """
    points, horizon, sample = STUDIES[study]
    runs = list(product(points, ("vacuum", "displaced")))
    one = partial(history, modes=modes, step=step, horizon=horizon, sample=sample)
    histories, summary = [], []
    with ProcessPoolExecutor(jobs, get_context("spawn")) as pool:
        for rows, row in pool.map(one, *zip(*runs, strict=True)):
            histories.append(rows)
            summary.append(row)
            for suffix, table in (
                ("", pd.concat(histories)),
                ("_summary", pd.DataFrame(summary)),
            ):
                table.to_csv(
                    output / f"flow_{study}{suffix}.csv",
                    index=False,
                    lineterminator="\n",
                    float_format="%.12g",
                )
            print(row, flush=True)


if __name__ == "__main__":
    tyro.cli(main)
