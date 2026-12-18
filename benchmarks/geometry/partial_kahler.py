"""Three variational principles that disagree on a four-dimensional partially Kähler manifold."""

import sys

import jax
import msgspec
import numpy as np
import pandas as pd

from gaussianx import driver

import manifold

COORDINATES = ("q_K", "p_K", "q_NK", "p_NK")


def trajectories(p):
    T = manifold.partial_kahler_embedding(p.r)
    H = manifold.Quadratic.of(p.h0)
    start = manifold.CoherentPlane.of(p.start, T)
    n, times = manifold.steps(p)
    z = manifold.exact(H, start, times)
    energy, number = np.einsum("ti,ij,tj->t", z, H.h, z) / 2, (z * z).sum(axis=1) / 2
    found = {"exact": (z @ manifold.readout(T).T, energy, number)}
    for principle in ("lagrangian", "mclachlan", "kahlerized"):
        _, found[principle] = driver.RealTime(H, start, dt=p.dt, principle=principle).trajectory(
            n, lambda s, H, _: (s.zt, H.energy(s), s.particle_number()), stride=p.stride
        )
    table = {"t": times}
    for name, (zt, E, N) in found.items():
        table |= {f"{c}_{name}": np.asarray(zt[:, k]) for k, c in enumerate(COORDINATES)}
        table |= {f"E_{name}": np.asarray(E), f"N_{name}": np.asarray(N)}
    return pd.DataFrame(table)


if __name__ == "__main__":
    params, path = sys.argv[1:]
    with jax.enable_x64():
        table = trajectories(msgspec.json.decode(params, type=manifold.PartialKahler))
    table.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")
