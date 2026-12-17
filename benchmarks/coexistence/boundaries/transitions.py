"""Fig. 1(a) red line: where the uniform ν = 0.60 root loses or gains an order."""

from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path

import jax.numpy as jnp
import tyro

from benchmarks.coexistence.boundaries.criteria import NU, checkerboard, write, x64
from vargaussx import solvers
from vargaussx.models import holstein
from vargaussx.models.holstein import branch
from vargaussx.models.holstein import two_sublattice as two

HERE = Path(__file__).parent
T_START, DT, T_MAX = 0.05, 0.01, 2.0


def heat(size, g):
    """Follow the uniform superconductor at fixed g from T = 0.05 upward.

    Return the pairing temperature from a quadratic extrapolation of
    Delta_0² through the last three paired grid points, and the zeros of
    the inverse staggered response ∂b/∂r below and above its negative range.
    """
    model = holstein.nearest_neighbor((size, size), 10.0, g)
    mu = -2 * g**2 / model.omega_b + 0.2
    seed = two.initial_state(model, mu, pairing=1.0)
    # Damped updates first: a root search from the bare seed fails at large g.
    seed = branch.warm_start(seed, model, T_START, mu)
    x, row = branch.root((seed, mu), model, T_START, NU)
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
        x, _, row = branch.follow(nodes[-1][1], model, nodes[-1][0], NU, (g, T))
        nodes.append((T, x, row, checkerboard(x, row, model, T)))

    paired = [(T, r["Delta_0"] ** 2) for T, _, r, _ in nodes if branch.order(r) == "SC"]
    (a, b, c), last = jnp.polyfit(*jnp.array(paired[-3:]).T, 2), paired[-1][0]
    pairing = (-b - jnp.sqrt(b * b - 4 * a * c)) / (2 * a)
    if not last < pairing <= last + DT + 1e-3:
        raise RuntimeError(f"Extrapolated T={pairing} outside the cell above {last}")

    def soft(lower, upper):
        T0, x, _, _ = lower

        def stiffness(T):
            y, _, row = branch.follow(x, model, T0, NU, (g, T))
            return checkerboard(y, row, model, T)

        # The continuation halves its step on a failed search: it stays on the host.
        return solvers.zero(solvers.host(stiffness), T0, upper[0], xtol=1e-9)[0]

    zeros = {
        ("T_soft_lower" if lower[3] > 0 else "T_soft_upper"): soft(lower, upper)
        for lower, upper in pairwise(nodes)
        if lower[3] * upper[3] < 0
    }
    return {
        "g": g,
        "size": size,
        "T_pairing": float(pairing),
        "T_soft_lower": None,
        "T_soft_upper": None,
        "K_start": nodes[0][3],
        "max_residual": max(r["residual"] for _, _, r, _ in nodes),
    } | zeros


def run(size, couplings, jobs):
    with ProcessPoolExecutor(jobs, get_context("spawn"), initializer=x64) as pool:
        return list(pool.map(heat, [size] * len(couplings), couplings))


def main(jobs: int = 1):
    """Heat the uniform root at each coupling.

    Args:
        jobs: Worker processes.
    """
    x64()
    # The published red vertices lie on this grid, with two extra near 4.
    grid = [round(3 + 0.1 * i, 1) for i in range(31)] + [4.32, 4.34]
    write(HERE / "transitions.csv", run(50, sorted(grid), jobs))


if __name__ == "__main__":
    tyro.cli(main)
