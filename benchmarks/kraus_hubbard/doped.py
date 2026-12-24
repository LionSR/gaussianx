r"""Random initial states for the doped repulsive lattice of Fig. 12.

The horizontal coordinate is the coefficient of $+N$ in Eq. (27).
Reversing the sign gives the increasing-density convention. Keep both
a general real Gaussian initial state and one constrained by
$N_\uparrow-N_\downarrow=0$. Both can change their total particle number.
"""

from copy import replace
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.driver import relax_real_fermions
from gaussianx.experiment import Config, Run, run_cli, sweep, write_rows
from gaussianx.gaussian import fermions
from gaussianx.geometry.tangent import qr_orthonormalize
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian

if __package__:
    from . import kraus_data as kd
else:
    import kraus_data as kd


SHAPE = (10, 10)
OUT = Path(__file__).parent


class Trial(Config):
    mu: float
    seed: int
    dt: float = 0.075
    steps: int = 60000
    tol: float = 1e-8
    u: float = 6.0
    trap: float = 0.0


class FixedSpin(Trial):
    """Preserve zero imbalance after each imaginary-time step."""


class Displaced(FixedSpin):
    """Add a staggered component before orthonormalizing the particle–hole orbitals."""

    weight: float = 1.0


class Options(Config):
    root: Path = Path("runs/hubbard_doped")
    pilot: bool = False
    fixed: bool = False
    displaced: bool = False
    shard: tuple[int, int] | None = None


def grid():
    return (
        [
            Trial(0.5 * j, seed)
            for j in range(-4, 5)
            for seed in range(24 if abs(j) >= 3 else 3)
        ]
        + [
            FixedSpin(0.5 * j, seed)
            for j in range(-4, 5)
            for seed in range(24 if abs(j) >= 3 else 3)
        ]
        + [
            Displaced(0.5 * j, seed, weight=weight)
            for j in (-4, -3, 3, 4)
            for seed in range(12)
            for weight in (0.125, 0.25, 0.375, 0.5, 1.0, 2.0)
        ]
    )


def extensions(root, *, allow_missing=False):
    """Repeat each unresolved flow, using the same random field and time step."""
    for c in grid():
        run = Run.of(c, root=root)
        if not run.complete:
            if allow_missing:
                continue
            raise FileNotFoundError(run.path)
        if run.metrics["converged"] < len(names(c)):
            yield replace(c, steps=240000)


def names(c):
    if isinstance(c, Displaced):
        return (f"staggered_{c.weight:g}",)
    return ("fixed",) if isinstance(c, FixedSpin) else ("general", "equal_initial")


def random_state(key):
    """Ground state of a random real quadratic Hamiltonian with pairing."""
    a, b = (jax.random.normal(k, (200, 200)) for k in jax.random.split(key))
    H = fermions.nambu_hamiltonian((a + a.T) / 2, (b - b.T) / 2)
    return FermionGaussian.ground_state_bdg(H)


@partial(jax.jit, static_argnames="fixed")
def relax(H, seed, dt, tol, steps, fixed, weight):
    key = jax.random.PRNGKey(seed)
    general = random_state(key)
    # A rank V projector in (c_down,c_up^dagger) is an eigenstate
    # of the imbalance with eigenvalue zero.
    noise = jax.random.normal(key, (200, 100), dtype=jnp.float64)
    # For the Neel determinant every other site has a down particle
    # and an up hole. Each noise column has expected squared norm 200.
    even = jnp.nonzero(jnp.indices(SHAPE).sum(axis=0).ravel() % 2 == 0, size=50)[0]
    index = jnp.concatenate([even, even + 100])
    order = jnp.eye(200)[:, index]
    x = qr_orthonormalize(noise + weight * jnp.sqrt(200.0) * order)
    equal = FermionGaussian.from_spin_block(x @ x.T)

    def one(start):
        r = relax_real_fermions(
            start, H, dt=dt, tol=tol, max_steps=steps, conserve_imbalance=fixed
        )
        n = jnp.diag(r.value.density_matrix)
        signs = jnp.repeat(jnp.array([-1.0, 1.0]), 100)
        _, spin = fermions.spin_moments(r.value.Gamma_f)
        density = n[:100] + n[100:]
        return dict(
            energy=r.objective,
            residual=r.residual,
            steps=r.steps,
            converged=r.converged,
            N_tot=n.sum(),
            n_center=density[44],
            center_mean=density.reshape(SHAPE)[4:6, 4:6].mean(),
            number_variance=r.value.number_variance(),
            imbalance=signs @ n,
            spin_variance=r.value.number_variance(signs),
            min_imbalance2=jnp.linalg.eigvalsh(spin)[0],
            orthogonality=r.aux["orthogonality"],
            start_particles=jnp.trace(start.density_matrix),
            density=density,
        )

    if fixed:
        return jax.tree.map(lambda x: x[None], one(equal))
    return jax.lax.map(
        one, jax.tree.map(lambda a, b: jnp.stack([a, b]), general, equal)
    )


def compute(c: Trial, run: Run):
    start = perf_counter()
    # The interaction u (n_up - 1/2) (n_down - 1/2) without its constant 25 u.
    H = Hubbard.square(SHAPE, U=c.u).with_potential(c.mu - c.u / 2)
    a = jax.device_get(
        relax(
            H,
            c.seed,
            c.dt,
            c.tol,
            c.steps,
            isinstance(c, FixedSpin),
            getattr(c, "weight", 0.0),
        )
    )
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ArithmeticError(f"Nonfinite result at {c}")
    seconds = perf_counter() - start
    print(
        run.id,
        c.mu,
        c.seed,
        "seconds",
        round(seconds, 2),
        "steps",
        a["steps"],
        "residual",
        a["residual"],
        "N",
        a["N_tot"],
        "E",
        a["energy"] + 150,
        "variance",
        a["spin_variance"],
        flush=True,
    )
    return dict(seconds=seconds, converged=int(a["converged"].sum())), a


def collect(results: list[Run], folder: Path = OUT):
    rows = []
    densities = {}
    for run in results:
        typ = {cls.__name__: cls for cls in (FixedSpin, Trial, Displaced)}
        c = run.load_config(typ[run.path.name.split("-")[0]])
        a = run.load_arrays()
        densities[run.path.name] = a.pop("density")
        for i, name in enumerate(names(c)):
            rows.append(
                dict(
                    run=run.path.name,
                    mu=c.mu,
                    mu_unshifted=c.mu - 3,
                    start=name,
                    seed=c.seed,
                    dt=c.dt,
                    tol=c.tol,
                    limit=c.steps,
                    E_shifted=a["energy"][i] + 150,
                    **{k: v[i] for k, v in a.items()},
                )
            )
    write_rows(folder / "1005_5284_fig12_flow.csv", rows, lineterminator="\n")
    kd.doped(folder / "data_1005/doped.nc", densities, rows)
    return rows


def main(opts: Options):
    cases = grid()
    if opts.fixed:
        cases = [c for c in cases if isinstance(c, FixedSpin)]
    if opts.displaced:
        cases = [c for c in cases if isinstance(c, Displaced)]
    if opts.pilot:
        cases = [
            (Displaced if opts.displaced else FixedSpin if opts.fixed else Trial)(
                2.0, 0, steps=40
            )
        ]
    with jax.enable_x64():
        results = sweep(cases, compute, root=opts.root, shard=opts.shard)
        if not (opts.pilot or opts.fixed or opts.displaced):
            results += sweep(
                extensions(opts.root, allow_missing=opts.shard is not None),
                compute,
                root=opts.root,
                shard=opts.shard,
            )
            if opts.shard is None:
                return collect(results)


if __name__ == "__main__":
    run_cli(Options, main)
