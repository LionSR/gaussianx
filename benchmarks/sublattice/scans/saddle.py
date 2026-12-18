"""The stationary state with both orders at each edge of the checkerboard window.

At an equal-Ω point of edges.csv, a Newton–Krylov search from a mixture of
the superconducting and the checkerboard generators finds a third root. Its
excess grand potential is the barrier between the two within this chart.
"""

from pathlib import Path

import jax
import pandas as pd

from benchmarks.sublattice.scans.scan import OMEGA, SYMMETRIC, T
from gaussianx.models import holstein
from gaussianx.models.holstein import branch
from gaussianx.models.holstein import two_sublattice as two
from gaussianx.observable import coexistence

HERE = Path(__file__).parent
# Share of the checkerboard generators in the starting guess.
WEIGHT = 0.7


def saddle(edge):
    size = int(edge["L"])
    model = holstein.nearest_neighbor((size, size), OMEGA, edge["g"])
    mu = edge["mu_edge"]
    paired, charge = (
        two.solve(model, T, mu, **seed).checked().value for seed in SYMMETRIC.values()
    )
    guess = jax.tree.map(lambda a, b: (1 - WEIGHT) * a + WEIGHT * b, paired, charge)
    _, row = branch.root((guess, mu), model, T, mu, coordinate="mu", max_steps=80)
    if branch.order(row) != "mixed":
        raise RuntimeError(f"Search returned a pure state at g={model.g}: {row}")
    omega = coexistence.grand_potential(mu, row["filling"], row["free_energy"])
    return {
        "L": size,
        "g": edge["g"],
        "mu_edge": mu,
        "excess": omega - edge["grand_potential"],
        **{k: row[k] for k in ("filling", *branch.ORDERS, "gap", "residual")},
    }


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    edges = pd.read_csv(HERE / "edges.csv")
    lower = edges.loc[edges.groupby("g")["mu_edge"].idxmin()]
    table = pd.DataFrame([saddle(edge) for _, edge in lower.iterrows()])
    table.to_csv(HERE / "saddles.csv", index=False, lineterminator="\n")
    print(table.to_string(index=False))
