"""Time collinear Hartree–Fock calculations from identical initial orbitals.

Run one shard per fresh process on one CPU with the persistent compilation
cache disabled. With ten shards the eight cases occupy distinct shards.
Run --shard i 10 for i from 0 to 9, then omit --shard to write the table
from completed runs. Only new measurements require AutoHF.
"""

from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, records, run_cli, sweep, write_rows
from gaussianx.lattice import rectangular_hopping
from gaussianx.minimizers import minimize
from gaussianx.operator import Hubbard
from gaussianx.vqs import SpinSlater


class Square(Config):
    L: int
    seed: int
    interaction: float = 4.0
    steps: int = 400
    tol: float = 1e-9


class Options(Config):
    """Time one pair of solvers or collect all eight completed comparisons."""

    root: Path = Path("runs/hubbard_hf")
    shard: tuple[int, int] | None = None
    output: Path = Path("hubbard_hf_cpu.csv")


def measure(c: Square, run: Run):
    """Compare two solver calls, then test both results in the same coordinates."""
    import autohf

    shape = (c.L, c.L)
    hopping = np.asarray(rectangular_hopping(shape, pbc=True))
    volume = len(hopping)
    n = volume // 2
    eta = (-1.0) ** np.indices(shape).sum(axis=0).ravel()
    rng = np.random.default_rng(c.seed)
    frames = [
        np.linalg.eigh(hopping + np.diag(s * eta + rng.normal(0, 0.15, volume)))[1][
            :, :n
        ]
        for s in (-1.0, 1.0)
    ]
    H = Hubbard(jnp.asarray(hopping), c.interaction)
    start = SpinSlater(*map(jnp.asarray, frames))
    initial_energy = float(start.expect(H))
    other = autohf.AutoHFHamiltonian(T=(hopping, hopping), U=c.interaction)
    settings = dict(
        verbose=False,
        steps=c.steps,
        opt_method="lbfgs",
        ansatz="SD_ROT",
        seed=c.seed,
        state0_scale=0.0,
        batch_size=1,
        gpu=False,
        nelec=(n, n),
        noncollinear=False,
        output=None,
    )

    def gaussianx():
        result = minimize(H, start, tol=c.tol, max_steps=c.steps).checked()
        jax.block_until_ready(result.objective)
        return result.value, float(result.objective)

    def alternative():
        trial, _ = autohf.solve_hf(
            other,
            settings=settings,
            initial_guess=np.hstack(frames[::-1]),
            jaxoptargs={"tol": c.tol},
        )
        up, down = map(jnp.asarray, trial["orbitals"])
        return SpinSlater(down=down, up=up), float(trial["E"])

    rows = []
    for repeat in range(3):
        solvers = (("gaussianx", gaussianx), ("AutoHF", alternative))
        if (repeat + c.seed - 43) % 2:
            solvers = solvers[::-1]
        for i, (name, solve) in enumerate(solvers):
            begin = perf_counter()
            state, energy = solve()
            elapsed = perf_counter() - begin
            residual = max(
                float(abs(r).max())
                for r in jax.tree.leaves(state.imaginary_time_rhs(H))
            )
            if not np.isfinite(residual) or residual > c.tol:
                raise ArithmeticError(
                    f"{run.id} {name} has a projected derivative of {residual}."
                )
            np.testing.assert_allclose(
                float(state.expect(H)), energy, atol=1e-9, rtol=0.0
            )
            rows.append(
                dict(
                    L=c.L,
                    seed=c.seed,
                    repeat=repeat,
                    order=i,
                    method=name,
                    seconds=elapsed,
                    E_total=energy,
                    max_rhs=residual,
                )
            )
    return dict(initial_energy=initial_energy, rows=rows)


def missing_timing(c: Square, run: Run):
    """Keep the first-call measurements in separate processes."""
    raise FileNotFoundError(f"Missing timing for L={c.L}, seed={c.seed} in {run.path}.")


def main(opts: Options):
    cases = [Square(L=L, seed=seed) for L in (4, 10) for seed in range(43, 47)]
    compute = measure if opts.shard is not None else missing_timing
    with jax.enable_x64():
        finished = sweep(cases, compute, root=opts.root, shard=opts.shard)
    if opts.shard is not None:
        return
    rows = [row for item in records(finished) for row in item["rows"]]
    write_rows(
        opts.output,
        rows,
        columns=[
            "L",
            "seed",
            "repeat",
            "order",
            "method",
            "seconds",
            "E_total",
            "max_rhs",
        ],
        lineterminator="\n",
    )


if __name__ == "__main__":
    run_cli(Options, main)
