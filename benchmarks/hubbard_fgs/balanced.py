r"""Independent Gaussian calculations of Figs. 1–5 of arXiv:2308.06700v1.

Fix the mean particle number by solving the scalar number and gap equations.
At this potential evolve the imaginary-time equation from a different
paired state. Check the density and stationarity before comparing the
energy and double occupancy. At zero interaction the kinetic spectrum
alone suffices. All energies in the convergence table are extensive.
"""

from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, run_cli, sweep, write_rows
from gaussianx.lattice import dispersion_cubic
from gaussianx.models import hubbard_equilibrium as eq


OUT = Path(__file__).parent
CHAINS = (20, 40, 60)
SQUARES = (4, 6, 8, 10)
GRID = np.arange(-12.0, 1.0)
TWO = np.linspace(-10, 0, 41)
ZOOM = {1: np.linspace(-10, -9.95, 11), 2: np.linspace(-10, -9.90, 11)}
DENSITIES = np.arange(1, 9) / 20


class Series(Config):
    shape: tuple[int, ...]
    rho: float
    couplings: tuple[float, ...]
    steps: int = 1500000
    tol: float = 1e-11
    dt: float = 0.025


class Options(Config):
    root: Path = Path("runs/hubbard_balanced")
    pilot: bool = False
    verify: bool = False
    shard: tuple[int, int] | None = None


def grid():
    for dim, sizes in enumerate((CHAINS, SQUARES), 1):
        for L in sizes:
            shape = (L,) * dim
            both = np.unique(np.r_[TWO, ZOOM[dim]])
            yield Series(shape, 1 / L**dim, tuple(map(float, both)))
            for rho in (0.25, 0.5):
                yield Series(shape, rho, tuple(map(float, GRID)))
    for rho in DENSITIES:
        if rho != 0.25:
            yield Series((10, 10), float(rho), tuple(map(float, GRID[:-2])))


@jax.jit
def relax(eps, rho, us, steps, dt, tol):
    def one(u):
        ref, mu = eq.fixed_filling(eps, u, rho)

        def run():
            sol = eq.uniform_descent(
                eps, u, mu, 0.2 - 0.25 * u, dt=dt, tol=tol, max_steps=steps
            )
            theta = sol.value
            y = eq.momentum_observables(
                eps, u, (1 - jnp.cos(theta)) / 2, jnp.sin(theta) / 2
            )
            return y, sol.residual, sol.steps, sol.converged

        y, residual, k, ok = jax.lax.cond(
            u < 0,
            run,
            lambda: (ref, jnp.zeros_like(u), jnp.asarray(0), jnp.array(True)),
        )
        return dict(
            mu=mu,
            steps=k,
            converged=ok,
            residual=residual,
            **ref._asdict(),
            **{"flow_" + key: v for key, v in y._asdict().items()},
        )

    return jax.lax.map(one, us)


def compute(c: Series, run: Run):
    eps = dispersion_cubic(c.shape, double_bonds=False).reshape(c.shape)
    start = perf_counter()
    a = jax.device_get(
        relax(eps, c.rho, jnp.asarray(c.couplings), c.steps, c.dt, c.tol)
    )
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ArithmeticError(f"Nonfinite result at {c}")
    stats = dict(
        seconds=perf_counter() - start,
        unconverged=int((~a["converged"]).sum()),
        density=float(np.max(abs(a["flow_density"] - c.rho))),
        energy=float(np.max(abs(a["flow_energy"] - a["energy"]))),
        max_steps=int(a["steps"].max()),
    )
    print(run.id, c.shape, c.rho, stats, flush=True)
    return stats, a


def collect(results: list[Run], folder: Path = OUT):
    rows = []
    for run in results:
        c = run.load_config(Series)
        a = run.load_arrays()
        for i, u in enumerate(c.couplings):
            rows.append(
                dict(
                    run=run.id,
                    dim=len(c.shape),
                    L=c.shape[0],
                    rho=c.rho,
                    U=u,
                    evolution=bool(u < 0),
                    dt=c.dt,
                    tol=c.tol,
                    limit=c.steps,
                    **{k: v[i] for k, v in a.items()},
                )
            )
    rows.sort(key=lambda r: (r["dim"], r["L"], r["rho"], r["U"]))
    if len(rows) != sum(len(c.couplings) for c in grid()):
        raise RuntimeError("The fixed-filling sweep is incomplete.")
    write_rows(folder / "2308_06700_balanced.csv", rows, lineterminator="\n")
    return rows


def verify(folder: Path = OUT):
    """Repeat the number and gap equations on the archived grid.

    The stationary solution in the archive and this evaluation use the
    same equations. This is a consistency check. The separate angular
    descent in `relax` and the variational inequalities test the solution
    without calling the same scalar solver.
    """
    import pandas as pd

    def solve(eps, u, rho):
        modes = eq.filling_modes(eps, u, rho)
        values = eq.momentum_observables(eps, u, modes.occupation, modes.pair)
        return dict(
            number_gap_residual=modes.residual,
            mu=-modes.nu - u * rho,
            **values._asdict(),
        )

    solve_many = jax.jit(jax.vmap(solve, in_axes=(None, 0, 0)))
    keys = ["dim", "L", "rho", "U"]
    data = pd.read_csv(
        folder / "2308_06700_balanced.csv", converters={"rho": float, "U": float}
    )
    expected = [
        (len(c.shape), c.shape[0], c.rho, u) for c in grid() for u in c.couplings
    ]
    if sorted(expected) != sorted(data[keys].itertuples(index=False, name=None)):
        raise ValueError("The archived points differ from the prescribed grid.")
    checks = []
    for (dim, L), group in data.groupby(["dim", "L"]):
        shape = (L,) * dim
        eps = dispersion_cubic(shape, double_bonds=False).reshape(shape)
        solution = jax.device_get(
            solve_many(
                eps, jnp.asarray(group.U.to_numpy()), jnp.asarray(group.rho.to_numpy())
            )
        )
        r = group[["run", *keys, "tol"]].copy()
        r["number_gap_residual"] = solution.pop("number_gap_residual")
        r["converged"] = r.number_gap_residual <= r.tol
        for key, values in solution.items():
            r["delta_" + key] = values - group[key].to_numpy()
        # A reversed sign is detectable when the stored potential is nonzero.
        r["opposite_mu_difference"] = -solution["mu"] - group.mu.to_numpy()
        checks.append(r)
    result = pd.concat(checks, ignore_index=True)
    write_rows(folder / "2308_06700_solution_checks.csv", result.to_dict("records"))
    if not result.converged.all():
        raise ArithmeticError("At least one repeated root did not meet its tolerance.")
    deltas = result.filter(regex="^delta_").abs().max()
    if (
        not (deltas < 1.0e-10).all()
        or not (result.opposite_mu_difference.abs() > 1.0e-6).any()
    ):
        raise ArithmeticError(
            "Check the archived solution and the sign of the potential."
        )
    print("Maximum residual", result.number_gap_residual.max())
    print(deltas)


def main(opts: Options):
    if opts.verify:
        with jax.enable_x64():
            return verify()
    cases = list(grid())
    if opts.pilot:
        cases = [
            Series((40,), 0.025, (-10.0, -4.0, -0.5, 0.0)),
            Series((10, 10), 0.25, (-12.0, -4.0, -1.0, 0.0)),
        ]
    with jax.enable_x64():
        results = sweep(cases, compute, root=opts.root, shard=opts.shard)
        if opts.shard is None and not opts.pilot:
            return collect(results)


if __name__ == "__main__":
    run_cli(Options, main)
