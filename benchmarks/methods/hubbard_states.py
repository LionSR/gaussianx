r"""Compare Gaussian Hubbard energies with and without a dense covariance.

The first test asks for twelve balanced energies, densities, double
occupancies and pair correlations. The second follows the same determinant
for exactly 30 fourth-order steps in two coordinate systems. Each timing
includes the return of the observables or covariance on the host. A
separate first call precedes the timed repetitions.
"""

from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.driver import relax_stationary
from gaussianx.experiment import Config, Run, records, run_cli, sweep, write_rows
from gaussianx.geometry.tangent import qr_orthonormalize
from gaussianx.lattice import dispersion_cubic, rectangular_hopping
from gaussianx.models import hubbard_equilibrium as eq
from gaussianx.models import hubbard_fgs as hf
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian


class Measurement(Config):
    shape: tuple[int, ...]
    n: int
    evolution: bool
    repeats: int = 5


class Options(Config):
    root: Path = Path("runs/hubbard_states")


def clock(f, repeats):
    elapsed = []
    for _ in range(repeats + 1):
        start = perf_counter()
        values = jax.device_get(f())
        elapsed.append(perf_counter() - start)
    return values, elapsed[0], median(elapsed[1:])


def equilibrium(c):
    rho = c.n / int(np.prod(c.shape))
    u = jnp.arange(-12.0, 0.0)
    eps = dispersion_cubic(c.shape, double_bonds=False).reshape(c.shape)

    def full():
        def solve(g):
            sol = hf.solve_balanced_hubbard_fgs(c.shape, rho, g)
            if not sol.converged:
                raise ArithmeticError("The balanced state failed to converge.")
            o = sol.observables
            return [o.energy_total, o.rho_up, o.double_occupancy, o.pairing_correlation]

        # Baseline cost of twelve calls to the existing host API.
        return np.asarray([solve(g) for g in range(-12, 0)])

    @jax.jit
    def compact(g):
        o, _ = eq.fixed_filling(eps, g, rho)
        return jnp.stack((o.energy, o.density, o.double_occupancy, o.pair_correlation))

    # Hold the representation fixed to separate the effect of batching
    # from that of constructing the full site covariance.
    def serial():
        return np.array([jax.device_get(compact(float(g))) for g in range(-12, 0)])

    batch = jax.jit(jax.vmap(compact))
    a, t0, t1 = clock(full, c.repeats)
    s, t4, t5 = clock(serial, c.repeats)
    b, t2, t3 = clock(lambda: batch(u), c.repeats)
    np.testing.assert_allclose(a, s, atol=1e-11, rtol=0)
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)
    return dict(
        full_first=t0,
        full=t1,
        reduced_first=t2,
        reduced=t3,
        serial_reduced_first=t4,
        serial_reduced=t5,
        batching_difference=float(np.max(abs(s - b))),
        energy_difference=float(np.max(abs(a[:, 0] - b[:, 0]))),
        observable_difference=float(np.max(abs(a[:, 1:] - b[:, 1:]))),
    )


def trajectory(c):
    h = rectangular_hopping(c.shape, pbc=True)
    H = Hubbard(h, 6.0)
    key = jax.random.fold_in(jax.random.PRNGKey(1 + 433 * c.n), 1)
    x = qr_orthonormalize(
        jax.random.normal(key, (2 * h.shape[0], 2 * c.n), dtype=h.dtype)
    )
    y = FermionGaussian.from_density(x @ x.T)

    @jax.jit
    def full(state):
        s, k, r = relax_stationary(
            FermionGaussian.imaginary_time_rhs, state, H, 0.001, 1e-14, 30
        )
        return s.Gamma_f, H.energy(s), k, r

    @jax.jit
    def compact(frame):
        sol = hf.relax_hubbard_determinant(H, frame, dt=0.001, tol=1e-14, max_steps=30)
        return sol.value.Gamma_f, sol.objective, sol.steps, sol.residual

    a, t0, t1 = clock(lambda: full(y), c.repeats)
    b, t2, t3 = clock(lambda: compact(x), c.repeats)
    if a[2] != 30 or b[2] != 30:
        raise ArithmeticError("The timing requires the same number of steps.")
    np.testing.assert_allclose(a[0], b[0], atol=1e-11, rtol=0)
    np.testing.assert_allclose(a[1], b[1], atol=1e-10, rtol=0)
    return dict(
        full_first=t0,
        full=t1,
        reduced_first=t2,
        reduced=t3,
        steps=int(b[2]),
        full_residual=float(a[3]),
        reduced_residual=float(b[3]),
        energy_difference=float(abs(a[1] - b[1])),
        covariance_difference=float(np.max(abs(a[0] - b[0]))),
    )


def compute(c: Measurement, run: Run):
    result = trajectory(c) if c.evolution else equilibrium(c)
    print(c, result, flush=True)
    return result


def main(opts: Options):
    grid = [
        Measurement((10, 10), 25, False),
        Measurement((40,), 5, True),
        Measurement((10, 10), 25, True),
    ]
    with jax.enable_x64():
        rows = records(sweep(grid, compute, root=opts.root))
    write_rows(
        Path(__file__).with_suffix(".csv"),
        rows,
        columns=list(dict.fromkeys(k for row in rows for k in row)),
        lineterminator="\n",
    )


if __name__ == "__main__":
    run_cli(Options, main)
