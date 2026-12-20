r"""Fixed-number determinant bounds for Table I of arXiv:1305.4577v2.

Regenerate spin-balanced trial determinants using the starts used to
compare Fig. 15 of 1005.5284v2. Reproject the final spin blocks onto their
prescribed ranks before evaluating an interval bound. The numerical
minimizer only proposes orbitals. The trial need not be stationary.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, records, run_cli, sweep, write_rows
from gaussianx.models import kraus_hubbard as kh
from gaussianx.models import hubbard_equilibrium as eq
from gaussianx.vqs import CollinearGeminals
from gaussianx.minimizers import minimize, projector_problem

if __package__:
    from . import kraus_data as kd
    from . import trap_scan, order_scan
    from .charge_sectors import occupied
else:
    import kraus_data as kd
    import trap_scan, order_scan
    from charge_sectors import occupied


OUT = Path(__file__).resolve().parent


class Determinant(Config):
    u: float
    n: int
    seed: int = 0
    tol: float = 1e-7
    cap: int = 4000
    wall: bool = False


class Reflected(Determinant, kw_only=True):
    source_mu: float
    scale: float = 1.05


class Options(Config):
    """Enclose the energies of determinant trials at selected particle numbers."""

    root: Path = Path("runs/hubbard_determinants")
    shard: tuple[int, int] | None = None
    pilot: bool = False


def grid():
    return [
        Determinant(u=float(u), n=n, seed=seed, cap=10000 if seed else 4000, wall=wall)
        for u, n, seed, wall in (
            (3, 72, 0, False),
            (3, 74, 1, False),
            (3, 76, 1, False),
            (5, 78, 0, False),
            (5, 80, 0, False),
            (5, 82, 0, False),
            (5, 100, 0, False),
            (6, 80, 0, True),
            (6, 96, 2, False),
            (6, 98, 3, False),
            (6, 100, 1, False),
        )
    ] + [Reflected(u=5.0, n=78, seed=2, tol=1e-8, cap=60000, source_mu=-4.0)]


def _reflected(H, c):
    data = trap_scan._evolve_frames(
        H,
        jnp.asarray([c.source_mu]),
        jax.random.PRNGKey(c.seed)[None],
        c.tol,
        c.cap,
        c.scale,
        keep_density=True,
    )
    number = 200 - c.n
    np.testing.assert_allclose(data["N_tot"], number, rtol=0, atol=1.0e-7)
    np.testing.assert_allclose(data["number_variance"], 0.0, rtol=0, atol=1.0e-7)
    C = data["density_matrix"][0, 0]
    rho = jnp.stack([C[:100, :100], C[100:, 100:]])
    # The particle-hole transform on both spins maps the density to I-D C^T D.
    signs = (-1.0) ** np.indices(trap_scan.SHAPE).sum(axis=0).ravel()
    transformed = jnp.eye(100) - signs[:, None] * rho.mT * signs[None, :]
    energy = data["energy"][0] - c.source_mu * number + c.u * (100 - number)
    return dict(
        blocks=transformed[None],
        energy=energy,
        **{k: data[k][0] for k in ("steps", "converged", "residual")},
    )


def _wall(base, c):
    index = order_scan.patterns().index((1, 1, 0.0))
    k = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(c.seed), c.n), index)
    x = order_scan.initial(
        base, c.n, jnp.asarray(order_scan.patterns()[index]), k, 0.001
    )
    problem = projector_problem(base.collinear_energy)
    sol = minimize(problem, x, tol=c.tol, max_steps=c.cap)
    return dict(
        blocks=sol.value[None],
        energy=jnp.asarray([sol.objective]),
        steps=jnp.asarray([sol.steps]),
        converged=jnp.asarray([sol.converged]),
        residual=jnp.asarray([sol.residual]),
    )


@jax.jit
def project(blocks, indices):
    _, columns = jnp.linalg.eigh(blocks)
    return columns[..., ::-1][..., indices]


def compute(c: Determinant, run: Run):
    start = perf_counter()
    H, _ = kh.kraus_hubbard_hamiltonian(
        trap_scan.SHAPE, u=c.u, shifted_interaction=False
    )
    if isinstance(c, Reflected):
        result = _reflected(H, c)
        names = ["reflected_frame"]
    elif c.wall:
        result = _wall(H, c)
        names = ["wall_1_1_0"]
    else:
        balanced = c.seed > 0
        sols = trap_scan._rank_solutions(
            H,
            jnp.array([c.n]),
            jax.random.PRNGKey(c.seed),
            c.tol,
            c.cap,
            balanced_only=balanced,
            keep_density=True,
        )
        rho = sols["density_matrix"][0]
        result = {k: sols[k][0] for k in ("energy", "steps", "residual", "converged")}
        result["blocks"] = jnp.stack([rho[:, :100, :100], rho[:, 100:, 100:]], axis=1)
        names = (
            ["collinear", "no_bias"]
            if balanced
            else ["collinear", "mixed", "staggered"]
        )
    flags = occupied(c.n)
    active = np.zeros(100, bool)
    active[::2] = flags
    # In the product basis the first orbital of each occupied pair is full.
    indices = np.argsort(np.argsort(~active, kind="stable"), kind="stable")
    frames = project(result.pop("blocks").real, jnp.asarray(indices))
    orbitals = np.asarray(frames)
    energies = jax.vmap(
        lambda frame: H.energy(CollinearGeminals(frame, jnp.zeros(c.n // 2), flags))
    )(frames)
    i = int(jnp.argmin(energies))
    state = CollinearGeminals(orbitals[i], np.zeros(c.n // 2), flags)
    b = eq.geminal_energy_bounds(np.asarray(H.hopping, dtype=int), str(c.u), state)
    if not (np.isfinite(orbitals).all() and np.isfinite(energies).all()):
        raise ArithmeticError(f"Nonfinite trial at {c}")
    print(
        c,
        run.id,
        names[i],
        b,
        energies,
        result["energy"],
        result["residual"],
        perf_counter() - start,
        flush=True,
    )
    return dict(
        start=names[i],
        lower=str(b.lower),
        upper=str(b.upper),
        defect=str(b.defect_upper),
        energy=float(energies[i]),
        steps=int(result["steps"][i]),
        converged=bool(result["converged"][i]),
        residual=float(result["residual"][i]),
    ), dict(orbitals=orbitals[i], projected_energy=energies, **result)


def collect(results, folder=OUT):
    summary = records(results)
    states = {}
    rows = []
    for run, row in zip(results, summary, strict=True):
        a = run.load_arrays()
        row.setdefault("source_mu", "")
        row.setdefault("scale", "")
        states[row["u"], row["n"], run.id] = a.pop("orbitals"), np.zeros(50)
        names = (
            ["wall_1_1_0"]
            if row["wall"]
            else (
                ["collinear", "no_bias"]
                if row["seed"]
                else ["collinear", "mixed", "staggered"]
            )
        )
        if row["source_mu"] != "":
            names = ["reflected_frame"]
        for i, name in enumerate(names):
            rows.append(
                dict(
                    run=run.id,
                    u=row["u"],
                    n=row["n"],
                    seed=row["seed"],
                    start=name,
                    limit=row["cap"],
                    tol=row["tol"],
                    **{k: v[i] for k, v in a.items()},
                )
            )
    write_rows(folder / "1305_4577_determinant_trials.csv", rows)
    write_rows(folder / "1305_4577_determinant_bounds.csv", summary)
    kd.population_states(folder / "1305_4577_determinants.nc", states)


def main(opts: Options):
    configs = grid()
    if opts.pilot:
        configs = [c for c in configs if c.u == 5 and c.n == 82]
    with jax.enable_x64():
        results = sweep(configs, compute, root=opts.root, shard=opts.shard)
        if opts.shard is None and not opts.pilot:
            collect(results)


if __name__ == "__main__":
    run_cli(Options, main)
