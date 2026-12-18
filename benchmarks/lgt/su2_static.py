"""Ground states of two static SU(2) charges against distance, arXiv:1805.05190 Figs. 4 and 5.

One call follows one column of Fig. 4, a pair (m, g): each distance starts from the
previous one, so the column is the smallest unit of work.
"""

import sys
from typing import Literal

import jax
import jax.numpy as jnp
import msgspec
import numpy as np
import pandas as pd

from gaussianx.models import lgt
from gaussianx.operator import SU2Gauge1D


class Column(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    m: float
    g: float
    string: int
    broken: int


class Static(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The `su2_static` section of params.yaml with one entry of `columns`."""

    N: int
    n1: int
    L_max: int
    column: Column


def hamiltonian(p, L=None, s1=-1.0, s2=-1.0):
    """The vacuum Hamiltonian, or the parity sector (s1, s2) with charges at n1 and n1 + L."""
    charges = {}
    if L is not None:
        n1, n2 = (jnp.asarray(n, dtype=jnp.int32) for n in (p.n1, p.n1 + L))
        charges = dict(n1=n1, n2=n2, s1=jnp.asarray(s1), s2=jnp.asarray(s2))
    m, g = jnp.asarray(p.column.m), jnp.asarray(p.column.g)
    return SU2Gauge1D(p.N, jnp.asarray(1.0), m, g, kernel="obc", normal_only=True, **charges)


def lowest(H, seeds):
    found = (lgt.solve_su2_ground(H, init=s, tol=1e-8, max_steps=600) for s in seeds)
    return min(found, key=lambda r: r.energy)


def column(name, p):
    """Potential at every distance, flux and correlation profiles at two of them."""
    vacuum = lgt.solve_su2_ground(hamiltonian(p), tol=1e-10, max_steps=600)
    labels = {"col": name, "m": p.column.m, "g": p.column.g}
    regimes = {p.column.string: "string", p.column.broken: "broken"}
    potential, flux, correlations = [], [], []
    previous = {}
    for L in range(1, p.L_max + 1):
        n2 = p.n1 + L
        # The sector (+1, -1) competes at even distances, with two more fermions.
        sectors = [(-1.0, -1.0)] + [(1.0, -1.0)] * (L % 2 == 0)
        found = {}
        for s1, s2 in sectors:
            half = s1 < 0
            seeds = [lgt.su2_string_seed(vacuum.state, seed=100 + L)] * half
            seeds += [previous[s1]] if s1 in previous else []
            broken = lgt.su2_broken_string_seed(p.N, p.n1, n2, s1=s1, s2=s2, half_filled=half)
            # Ties go to the earlier seed, in the order the sector was first followed.
            seeds = [*seeds, broken] if half else [broken, *seeds]
            H = hamiltonian(p, L, s1, s2)
            found[s1] = lowest(H, seeds), H
            previous[s1] = found[s1][0].state
        s1 = min(found, key=lambda s: found[s][0].energy)
        ground, H = found[s1]
        V = {s: r.energy - vacuum.energy for s, (r, _) in found.items()}
        potential.append(
            labels
            | {
                "L": L,
                "V_m1m1": f"{V[-1.0]:.6f}",
                "V_p1m1": f"{V[1.0]:.6f}" if 1.0 in V else "",
                "V_gs": f"{V[s1]:.6f}",
                "C2_gs": f"{float(H.static_correlation(ground.state)):.6f}",
                "s1_gs": f"{s1:+.0f}",
                "s2_gs": "-1",
                "residual": f"{ground.residual:.2e}",
            }
        )
        if L in regimes:
            for link, value in enumerate(np.asarray(H.color_flux_sq(ground.state))[: p.N - 1], 1):
                row = {"regime": regimes[L], "L": L, "link": link, "L2_sq": f"{value:.6f}"}
                flux.append(labels | row)
            C = np.asarray(H.static_dynamical_correlation(ground.state, charge=1))
            for site in range(p.N):
                values = {f"C_dyn_{a}": f"{C[k, site]:.8f}" for k, a in enumerate("xyz")}
                correlations.append({"L": L, "regime": regimes[L], "site": site + 1} | values)
    return potential, flux, correlations


if __name__ == "__main__":
    name, params, *paths = sys.argv[1:]
    with jax.enable_x64():
        tables = column(name, msgspec.json.decode(params, type=Static))
    for rows, path in zip(tables, paths, strict=True):
        pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
