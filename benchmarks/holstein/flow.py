"""Reproduce the homogeneous stationary points in README.md; output CSV."""

import sys

import jax
import pandas as pd

from gaussianx.models import holstein


def main():
    columns = (
        "shape",
        "omega_b",
        "g",
        "T",
        "dt",
        "seed",
        "steps",
        "residual",
        "energy",
        "entropy",
        "free_energy",
        "pair",
        "doublon",
        "displacement",
    )
    rows = []
    for shape, omega_b, g in [
        ((2,), 1.25, 0.63),
        ((2,), 1.25, 1.25),
        ((4, 4), 2.0, 1.5),
        ((4, 4), 10.0, 4.0),
        ((10, 10), 10.0, 5.0),
        ((50, 50), 10.0, 5.0),
    ]:
        model = holstein.nearest_neighbor(shape, omega_b, g)
        for T in (0.0, 0.5):
            for dt, seed in [(0.02, 0.1), (0.01, -0.4)]:
                point = holstein.relax(model, T, dt=dt, pairing=seed).checked()
                state, steps, residual = point.value, point.steps, point.residual
                data = jax.device_get(holstein.observables(state, model, T))
                rows.append(
                    {
                        "shape": "x".join(map(str, shape)),
                        "omega_b": omega_b,
                        "g": g,
                        "T": T,
                        "dt": dt,
                        "seed": seed,
                        "steps": steps,
                        "residual": residual,
                        **data,
                    }
                )
    pd.DataFrame(rows, columns=columns).to_csv(
        sys.stdout, index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    with jax.enable_x64():
        main()
