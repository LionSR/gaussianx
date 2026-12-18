"""Interacting SU(2) vacuum energies, arXiv:1805.05190 Table I."""

import sys

import jax
import jax.numpy as jnp
import msgspec
import pandas as pd

from gaussianx.models import lgt
from gaussianx.operator import SU2Gauge1D


class Vacuum(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The `su2_vacuum` section of params.yaml."""

    N: int
    rows: tuple[tuple[float, float, float, float], ...]


def energies(p):
    rows = []
    for m, g, gaussian, mps in p.rows:
        H = SU2Gauge1D(
            p.N, jnp.asarray(1.0), jnp.asarray(m), jnp.asarray(g), kernel="obc", normal_only=True
        )
        found = lgt.solve_su2_ground(H, tol=1e-10, max_steps=600)
        rows.append(
            {
                "N": p.N,
                "m": m,
                "g": g,
                "E_gaussianx": f"{found.energy:.6f}",
                "E_paper_gauss": f"{gaussian:.4f}",
                "diff_vs_paper_gauss": f"{found.energy - gaussian:+.6f}",
                "E_paper_mps": f"{mps:.4f}",
                "Delta_vs_mps_pct": f"{100 * (found.energy - mps) / abs(mps):.3f}",
                "steps": found.steps,
                "residual": f"{found.residual:.2e}",
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    params, path = sys.argv[1:]
    with jax.enable_x64():
        table = energies(msgspec.json.decode(params, type=Vacuum))
    table.to_csv(path, index=False, lineterminator="\n")
