r"""Collinear spin and charge textures on a doped square lattice.

Compare the grand potentials of competing particle numbers at the
published couplings in arXiv:1005.5284v2. The modulation and a weak
generic perturbation enter only the initial state. The subsequent
descent is unrestricted within the two separate spin sectors.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, run_cli, sweep
from gaussianx.minimizers import minimize, projector_problem
from gaussianx.models import kraus_hubbard as kh
from gaussianx.vqs import FermionGaussian

SHAPE = (10, 10)


class Shell(Config):
    u: float
    trap: float
    first: int
    count: int = 5
    seed: int = 0
    steps: int = 4000
    tol: float = 1e-7


class Options(Config):
    root: Path = Path("runs/hubbard_order")
    pilot: bool = False
    shard: tuple[int, int] | None = None


def grid():
    return [
        Shell(u=6.0, trap=0.0, first=n, seed=seed)
        for n in (62, 72, 82, 92)
        for seed in range(2)
    ]


def patterns():
    """Axial and diagonal antiphase walls, centred on sites or between sites."""
    return [
        (a, b, offset)
        for a, b in ((1, 0), (1, 1), (2, 0), (2, 2), (2, 1), (3, 0))
        for offset in (0.0, 0.5)
    ]


def initial(base, n, pattern, key, width):
    a, b, offset = pattern
    x, y = jnp.indices(SHAPE).reshape(2, -1)
    angle = 2 * jnp.pi / 10 * (a * (x - offset) + b * y)
    envelope = jnp.sin(angle)
    staggered = 1 - 2 * ((x + y) % 2)
    magnetic = 0.4 * base.U * staggered * jnp.tanh(3 * envelope)
    charge = (1 - 2 * n / 100) * base.U * (1 - abs(envelope))
    common = base.hopping + jnp.diag(charge)
    signs = jnp.asarray([1, -1])

    def sea(s, k):
        noise = jax.random.normal(k, (100, 100), dtype=common.dtype)
        h = (
            common
            + s * jnp.diag(magnetic)
            + width * (noise + noise.T) / jnp.sqrt(200.0)
        )
        return FermionGaussian.fermi_sea(h, n // 2).density_matrix

    return jax.vmap(sea)(signs, jax.random.split(key))


@partial(jax.jit, static_argnames=("dense",))
def solve(base, ranks, trials, seed, width, tol, steps, *, dense=False):
    key = jax.random.PRNGKey(seed)
    problem = projector_problem(base.collinear_energy)

    def sector(n):
        def descend(index):
            k = jax.random.fold_in(jax.random.fold_in(key, n), index)
            x = initial(base, n, trials[index], k, width)
            if dense:
                state = FermionGaussian.from_density(jax.scipy.linalg.block_diag(*x))
                sol = minimize(base, state, normal_only=True, tol=tol, max_steps=steps)
                C = sol.value.density_matrix
                p = jnp.stack([C[:100, :100], C[100:, 100:]])
            else:
                sol = minimize(problem, x, tol=tol, max_steps=steps)
                p = sol.value
            rho = jnp.diagonal(p, axis1=-2, axis2=-1).real
            total = rho.sum(axis=0)
            return dict(
                energy=sol.objective,
                residual=sol.residual,
                converged=sol.converged,
                steps=sol.steps,
                N_tot=total.sum(),
                imbalance=rho[1].sum() - rho[0].sum(),
                n_center=total[44],
                center_mean=total.reshape(SHAPE)[4:6, 4:6].mean(),
                defect=jnp.max(abs(p @ p - p)),
                density=rho,
            )

        return jax.lax.map(descend, jnp.arange(len(trials)))

    return jax.lax.map(sector, ranks)


def compute(c: Shell, run: Run):
    base, _ = kh.kraus_hubbard_hamiltonian(
        SHAPE, u=c.u, V_trap=c.trap, pbc=c.trap == 0.0, shifted_interaction=False
    )
    ranks = c.first + 2 * jnp.arange(c.count)
    start = perf_counter()
    a = jax.device_get(
        solve(
            base,
            ranks,
            jnp.asarray(patterns()),
            c.seed,
            0.001 if c.seed == 0 else 0.45,
            c.tol,
            c.steps,
        )
    )
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ArithmeticError(c)
    np.testing.assert_allclose(a["N_tot"] - np.asarray(ranks)[:, None], 0, atol=1e-7)
    np.testing.assert_allclose(a["imbalance"], 0, atol=1e-7)
    np.testing.assert_allclose(a["defect"], 0, atol=1e-9)
    seconds = perf_counter() - start
    count = int(a["converged"].sum())
    print(
        run.id,
        c,
        f"{count}/{a['energy'].size} converged in {seconds:.2f} s",
        np.round(a["energy"].min(axis=1), 8),
        flush=True,
    )
    return dict(converged=count, seconds=seconds), a


def main(opts: Options):
    cases = grid()
    if opts.pilot:
        cases = [Shell(u=6.0, trap=0.0, first=86, count=1)]
    with jax.enable_x64():
        return sweep(cases, compute, root=opts.root, shard=opts.shard)


if __name__ == "__main__":
    run_cli(Options, main)
