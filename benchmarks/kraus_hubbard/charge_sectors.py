r"""Does varying the potential select the populations in Table I of 1305.4577v2?

For each number of occupied geminals, batch the three interactions and
three starting frames together. Every state has equal spin populations.
The energy minimized here omits the chemical potential. Adding a multiple
of N leaves this variational problem unchanged.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import dynamics
from gaussianx.experiment import Config, Run, run_cli, sweep, write_rows
from gaussianx.minimizers import minimize
from gaussianx.models import kraus_hubbard as kh
from gaussianx.models import hubbard_equilibrium as eq
from gaussianx.operator import Hubbard
from gaussianx.vqs import CollinearGeminals

if __package__:
    from . import kraus_data as kd
    from . import reproduce_1305_4577 as paper
else:
    import kraus_data as kd
    import reproduce_1305_4577 as paper


OUT = Path(__file__).resolve().parent
STARTS = (("singlet", 2), ("singlet", 0), ("collinear", 5))


class Population(Config):
    particles: int
    starts: tuple[tuple[str, int], ...] = STARTS
    couplings: tuple[float, ...] = tuple(row[0] for row in paper.TABLE1_REF)
    tol: float = 1e-7
    cap: int = 50000


class Options(Config):
    """Minimize at fixed number and test supporting lines in the energy table."""

    root: Path = Path("runs/hubbard_populations")
    shard: tuple[int, int] | None = None
    pilot: bool = False


def grid():
    return [Population(particles=n) for n in range(48, 101, 2)]


def guesses(c):
    return [
        paper.Fit(U=u, mu=0.0, particles=c.particles, start=start, seed=seed)
        for u in c.couplings
        for start, seed in c.starts
    ]


def occupied(n):
    flags = np.zeros(50, dtype=bool)
    flags[np.rint(np.linspace(0, 49, n // 2)).astype(int)] = True
    return tuple(map(bool, flags))


@jax.jit
def relax(h, couplings, initial, tol, cap):
    def one(case):
        u, trial = case
        H = Hubbard(h, u)
        result = minimize(H, trial, tol=tol, max_steps=cap)
        state = result.value.retract()
        energy = H.energy(state)
        full = state.to_quartet()
        grad = full.riemannian_grad(jax.grad(H.energy)(full))
        residual = dynamics.max_abs(grad)
        return dict(
            energy=energy,
            steps=result.steps,
            converged=result.converged & (residual <= tol),
            solution_residual=result.residual,
            residual=residual,
            check_energy=H.energy(full),
            pairing=1 + jnp.mean(jnp.abs(jnp.sin(2 * state.beta))),
            variance=full.number_variance(),
            N_tot=full.n_particles(),
            orbitals=state.orbitals,
            beta=state.beta,
        )

    return jax.lax.map(one, (couplings, initial))


def compute(c: Population, run: Run):
    start = perf_counter()
    H, _ = kh.kraus_hubbard_hamiltonian(paper.SHAPE, u=0.0, shifted_interaction=False)
    initial = guesses(c)
    flags = occupied(c.particles)
    states = [
        CollinearGeminals.from_quartet(paper._initial(cfg, H), flags) for cfg in initial
    ]
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    us = jnp.asarray([cfg.U for cfg in initial])

    def solve():
        return jax.device_get(relax(H.hopping, us, batch, c.tol, c.cap))

    data = solve()
    elapsed = perf_counter() - start
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ArithmeticError(f"Nonfinite result at {c}")
    np.testing.assert_allclose(data["N_tot"], c.particles, rtol=0, atol=1e-8)
    np.testing.assert_allclose(data["variance"], 0.0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(data["energy"], data["check_energy"], rtol=0, atol=1e-8)
    best = []
    for u in c.couplings:
        indices = np.flatnonzero(np.asarray(us) == u)
        i = int(indices[np.argmin(data["energy"][indices])])
        trial = CollinearGeminals(data["orbitals"][i], data["beta"][i], flags)
        bounds = eq.geminal_energy_bounds(
            np.asarray(H.hopping, dtype=int), str(u), trial
        )
        print(run.id, u, c.particles, i, data["energy"][i], bounds, flush=True)
        best.append(
            dict(
                index=i,
                lower=str(bounds.lower),
                upper=str(bounds.upper),
                defect=str(bounds.defect_upper),
            )
        )
    print(
        "solves",
        elapsed,
        "total",
        perf_counter() - start,
        "steps",
        data["steps"],
        "residual",
        data["residual"],
        flush=True,
    )
    if len(initial) == 1:
        t = perf_counter()
        second = solve()
        print("warm", perf_counter() - t, "energy", second["energy"], flush=True)
        np.testing.assert_allclose(second["energy"], data["energy"], rtol=0, atol=1e-9)
    return dict(converged=int(data["converged"].sum()), best=best), data


def collect(results, folder=OUT):
    rows = []
    selected = {}
    for run in results:
        c = run.load_config(Population)
        a = run.load_arrays()
        proof = {item["index"]: item for item in run.metrics["best"]}
        for i, trial in enumerate(guesses(c)):
            b = proof.get(i, {})
            row = dict(
                run=run.id,
                index=i,
                U=trial.U,
                N=trial.particles,
                start=trial.start,
                seed=trial.seed,
                tol=c.tol,
                limit=c.cap,
                **{k: v[i] for k, v in a.items() if v.ndim == 1},
                selected=bool(b),
                lower=b.get("lower", ""),
                upper=b.get("upper", ""),
                defect=b.get("defect", ""),
            )
            rows.append(row)
            if b:
                angles = np.zeros(50)
                angles[np.asarray(occupied(c.particles))] = a["beta"][i]
                selected[(trial.U, trial.particles)] = (a["orbitals"][i], angles)
    write_rows(folder / "1305_4577_populations.csv", rows)
    for u, *_ in paper.TABLE1_REF:
        states = {k: v for k, v in selected.items() if k[0] == u}
        kd.population_states(folder / f"1305_4577_populations_U{u:g}.nc", states)


def main(opts: Options):
    configs = grid()
    if opts.pilot:
        configs = [Population(particles=80, starts=(STARTS[0],), couplings=(5.0,))]
    with jax.enable_x64():
        results = sweep(configs, compute, root=opts.root, shard=opts.shard)
        if opts.shard is None and not opts.pilot:
            collect(results)


if __name__ == "__main__":
    run_cli(Options, main)
