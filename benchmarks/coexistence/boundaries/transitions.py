"""Fig. 1(a) red line: where the uniform ν = 0.60 root loses or gains an order."""

from itertools import pairwise
from pathlib import Path

import jax
import jax.numpy as jnp
import pandas as pd
import tyro

from benchmarks.coexistence.boundaries.criteria import NU, checkerboard, write
from gaussianx import solvers
from gaussianx.experiment import Config, records, sweep
from gaussianx.models import holstein
from gaussianx.models.holstein import branch
from gaussianx.models.holstein import two_sublattice as two

HERE = Path(__file__).parent
T_START, DT, T_MAX = 0.05, 0.01, 2.0
COLUMNS = "g size T_pairing T_soft_lower T_soft_upper K_start max_residual".split()


class Heating(Config):
    """One coupling on a size × size lattice."""

    g: float
    size: int = 50


# The published red vertices lie on this grid, with two extra near 4.
GRID = [Heating(g=g) for g in [*(round(3 + 0.1 * i, 1) for i in range(31)), 4.32, 4.34]]


def heat(point, _run):
    """Follow the uniform superconductor at fixed g from T = 0.05 upward.

    Return the pairing temperature from a quadratic extrapolation of
    Delta_0² through the last three paired grid points, and the zeros of
    the inverse staggered response ∂b/∂r below and above its negative range.
    """
    g = point.g
    model = holstein.nearest_neighbor((point.size, point.size), 10.0, g)
    mu = -2 * g**2 / model.omega_b + 0.2
    seed = two.initial_state(model, mu, pairing=1.0)
    # Damped updates first: a root search from the bare seed fails at large g.
    seed = branch.warm_start(seed, model, T_START, mu)
    x, row = branch.root((seed, mu), model, T_START, NU, uniform=True)
    if branch.order(row) != "SC":
        raise RuntimeError(f"No uniform superconductor at {g=}: {row}")
    nodes = [(T_START, x, row, checkerboard(x, row, model, T_START))]
    # Continue until the root is normal and stiff on three successive points.
    while (
        not all(branch.order(r) == "normal" and k > 0 for _, _, r, k in nodes[-3:])
        or len(nodes) < 3
    ):
        T = round(nodes[-1][0] + DT, 10)
        if T > T_MAX:
            raise RuntimeError(f"Still ordered or soft at {g=} {T=}")
        T0, x, _, _ = nodes[-1]
        x, _, row = branch.follow(x, model, T0, NU, (g, T), uniform=True)
        nodes.append((T, x, row, checkerboard(x, row, model, T)))

    paired = [(T, r["Delta_0"] ** 2) for T, _, r, _ in nodes if branch.order(r) == "SC"]
    (a, b, c), last = jnp.polyfit(*jnp.array(paired[-3:]).T, 2), paired[-1][0]
    pairing = (-b - jnp.sqrt(b * b - 4 * a * c)) / (2 * a)
    if not last < pairing <= last + DT + 1e-3:
        raise RuntimeError(f"Extrapolated T={pairing} outside the cell above {last}")

    def soft(lower, upper):
        T0, x, _, _ = lower

        def stiffness(T):
            y, _, row = branch.follow(x, model, T0, NU, (g, T), uniform=True)
            return checkerboard(y, row, model, T)

        # The continuation halves its step on a failed search: it stays on the host.
        return solvers.zero(solvers.host(stiffness), T0, upper[0], xtol=1e-9)[0]

    zeros = {
        ("T_soft_lower" if lower[3] > 0 else "T_soft_upper"): soft(lower, upper)
        for lower, upper in pairwise(nodes)
        if lower[3] * upper[3] < 0
    }
    return {
        "T_pairing": float(pairing),
        "T_soft_lower": None,
        "T_soft_upper": None,
        "K_start": nodes[0][3],
        "max_residual": max(r["residual"] for _, _, r, _ in nodes),
    } | zeros


@jax.enable_x64()
def main(shard: tuple[int, int] | None = None, root: Path = HERE / "runs"):
    """Heat the uniform root at each coupling, each stored once under `root`.

    Args:
        shard: Index and count, to heat only that share of the couplings, as
            one task of a job array does. The table is written without it.
        root: Directory of the stored points.
    """
    runs = sweep(GRID, heat, shard=shard, root=root)
    if shard is None:
        write(HERE / "transitions.csv", pd.DataFrame(records(runs)).sort_values("g")[COLUMNS])


if __name__ == "__main__":
    tyro.cli(main)
