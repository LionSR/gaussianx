"""1707.05902 Fig. 12: zero-temperature stationary branches against μ.

Every row is one damped fixed-point solve of the checkerboard chart from a
named seed. A seed is a history, not a label: `order` names what the
solve reached. Energies are per site in units of the hopping.
"""

from concurrent.futures import ProcessPoolExecutor
from copy import replace
from itertools import pairwise, product
from multiprocessing import get_context
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro

from vargaussx import solvers
from vargaussx.models import holstein
from vargaussx.models.holstein import branch
from vargaussx.models.holstein import two_sublattice as two
from vargaussx.observable import coexistence

HERE = Path(__file__).parent
OMEGA, T = 10.0, 0.0
# g: first μ, last μ (the frame of the published panel), the step of the fine
# scan and the spacing of the published samples, which sit at −2g²/ω_b + n·step.
WINDOWS = {
    4.0: (-5.5, -1.0, 0.01, 0.1),
    5.0: (-6.3, -3.7, 0.01, 0.1),
    6.0: (-8.0, -6.5, 0.005, 0.05),
    7.0: (-10.4, -9.2, 0.005, 0.05),
}
# These two seeds stay in a symmetry sector that the equations preserve.
SYMMETRIC = {
    "paired": {"pairing": 1.0},
    "charge": {"pairing": 0.0, "staggered": 1.0},
}
KICK, STEPS = 1e-3, 20000


def centre(g):
    """Particle–hole symmetric chemical potential."""
    return -2 * g**2 / OMEGA


def published(g, step=None):
    """Chemical potentials of the published samples inside the frame.

    Another `step` gives the same construction for a trial spacing.
    """
    lo, hi = WINDOWS[g][:2]
    step = step or WINDOWS[g][3]
    first = np.ceil((lo - centre(g)) / step - 1e-9)
    n = np.arange(first, (hi - centre(g)) / step + 1e-9)
    return np.round(centre(g) + step * n, 6)


def fine(g):
    lo, hi, step, _ = WINDOWS[g]
    return np.round(lo + step * np.arange(round((hi - lo) / step) + 1), 6)


def kicked(state, name):
    """Add the field of the other order to a converged symmetric solution."""
    eye = jnp.eye(2, dtype=state.h.dtype)
    if name == "paired":
        return replace(state, h=state.h - KICK * eye * jnp.array([1, -1]))
    return replace(state, Delta=state.Delta + KICK * eye)


def solve(model, mu, start):
    """Measurements of the stationary point reached from `start`, or the failure.

    Damped updates first. Where they stall, typically at the onset of an
    order, continue with the checked Newton–Krylov search of branch.root.
    """
    try:
        state, steps, _ = two.solve(model, T, mu, start=start, max_steps=STEPS)
        row = {"method": "fixed point", "steps": steps}
    except RuntimeError:
        try:
            x = branch.warm_start(start, model, T, mu, STEPS), mu
            (state, _), found = branch.root(x, model, T, mu, coordinate="mu")
        except RuntimeError as error:
            return None, {"order": "failed", "note": str(error)}
        row = {"method": "root", "steps": found["steps"]}
    row |= branch.measure((state, mu), model, T)
    row["grand_potential"] = coexistence.grand_potential(
        mu, row["filling"], row["free_energy"]
    )
    return state, {"order": branch.order(row)} | row


def point(model, mu, probes):
    """The symmetric seeds at one chemical potential and the lower Ω of the two.

    With `probes`, also start from both orders at once and from each
    symmetric solution after a small field of the other order is added:
    does that order grow under the same updates?
    """
    seeds = SYMMETRIC | ({"both": {"pairing": 1.0, "staggered": 1.0}} if probes else {})
    rows = []
    for name, seed in seeds.items():
        state, row = solve(model, mu, two.initial_state(model, mu, **seed))
        rows.append({"seed": name} | row)
        if probes and state is not None and name in SYMMETRIC:
            rows.append(
                {"seed": f"{name}+kick"} | solve(model, mu, kicked(state, name))[1]
            )
    table = pd.DataFrame(rows).assign(mu=mu)
    # No lowest branch is assigned where a symmetric seed did not converge.
    known = table.loc[table["seed"].isin(SYMMETRIC), "order"].ne("failed").all()
    if known:
        table["lowest"] = (
            table["grand_potential"] - table["grand_potential"].min() < 1e-9
        )
    else:
        table["lowest"] = False
    return table


def pure(model, mu):
    """The paired and the charge solution as (ν, f) points, labels checked."""
    rows = [
        solve(model, mu, two.initial_state(model, mu, **seed))[1]
        for seed in SYMMETRIC.values()
    ]
    if [row["order"] for row in rows] != ["SC", "CDW"]:
        raise RuntimeError(f"Lost a branch at g={model.g} {mu=}: {rows}")
    return rows


def edges(model, table):
    """Equal-Ω points of the superconductor and the insulating checkerboard."""
    by_seed = table.pivot(index="mu", columns="seed")
    both = (by_seed["order"]["paired"] == "SC") & (by_seed["order"]["charge"] == "CDW")
    gap = by_seed["grand_potential"]["paired"] - by_seed["grand_potential"]["charge"]
    found = []
    # `solve` falls back to a checked Newton search and labels the orders by
    # exception: it stays on the host. One callable, so that every crossing
    # of this model reuses the same compilation of the search.
    branches = solvers.host(
        lambda mu: tuple((r["filling"], r["free_energy"]) for r in pure(model, mu)),
        coexistence.PAIR,
    )
    for (a, da), (b, db) in pairwise(gap[both].items()):
        if da * db < 0:
            line = coexistence.crossing(branches, (a, b), xtol=1e-12)
            sc, cdw = pure(model, line.mu)
            found.append(
                {
                    "mu_edge": line.mu,
                    "filling_SC": sc["filling"],
                    "Delta_SC": sc["Delta_0"],
                    "gap_SC": sc["gap"],
                    "rho_s_CDW": cdw["rho_s"],
                    "gap_CDW": cdw["gap"],
                    "grand_potential": line.grand_potential,
                }
            )
    return pd.DataFrame(found)


def panel(size, g, control):
    """Scan one coupling on a size × size lattice.

    The size control visits only the published samples up to the symmetric
    point, with the two symmetric seeds.
    """
    jax.config.update("jax_enable_x64", True)
    model = holstein.nearest_neighbor((size, size), OMEGA, g)
    grid = published(g)[published(g) <= centre(g)] if control else fine(g)
    table = pd.concat(point(model, float(mu), not control) for mu in grid)
    return tuple(
        pd.concat({(size, g): t}, names=["L", "g"]).reset_index(["L", "g"])
        for t in (table, edges(model, table))
    )


def main(sizes: tuple[int, ...] = (), jobs: int = 1):
    """Scan μ for the four couplings of Fig. 12.

    Args:
        sizes: Even lattice lengths for the size control, written to
            sizes.csv and size_edges.csv, in place of the 10 × 10 scan in
            scan.csv and edges.csv.
        jobs: Worker processes, one per size and coupling.
    """
    names = ("sizes.csv", "size_edges.csv") if sizes else ("scan.csv", "edges.csv")
    tasks = product(sizes or (10,), WINDOWS, (bool(sizes),))
    with ProcessPoolExecutor(jobs, get_context("spawn")) as pool:
        results = list(pool.map(panel, *zip(*tasks, strict=True)))
    for name, tables in zip(names, zip(*results, strict=True), strict=True):
        pd.concat(tables).to_csv(HERE / name, index=False, lineterminator="\n")


if __name__ == "__main__":
    tyro.cli(main)
