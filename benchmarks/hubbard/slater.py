"""Fixed-number collinear Hartree–Fock baselines at the Table S4 parameters."""

import argparse
import csv
import sys

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from flowngs import driver, operator, vqs


def start(model, shape, seed):
    """Seed staggered moments with weak disorder; fields are absent from H."""
    Lx, Ly = shape
    x, y = jnp.indices(shape)
    parity = 1.0 - 2 * ((x + y) % 2)
    rng = np.random.default_rng(seed)
    fields = 3.0 * parity + 0.12 * jnp.asarray(rng.normal(size=shape))
    n = 7 * Lx * Ly // 16

    def occupied(sign):
        return jnp.linalg.eigh(model.hopping + jnp.diag(sign * fields.ravel()))[1][
            :, :n
        ]

    return vqs.SpinSlater(occupied(1), occupied(-1))


def check(model, state, shape, t_prime):
    """Check periodic signs and counts without relying on the Hamiltonian factory."""
    Lx, Ly = shape
    energies = []
    densities = []
    for X in jax.device_get((state.down, state.up)):
        assert X.shape == (Lx * Ly, 7 * Lx * Ly // 16)
        assert_allclose(X.conj().T @ X, np.eye(X.shape[1]), atol=2e-12, rtol=0.0)
        x = X.reshape(Lx, Ly, -1)
        neighbors = np.roll(x, 1, axis=0) + np.roll(x, 1, axis=1)
        for dy in (-1, 1):
            neighbors += t_prime * np.roll(x, (1, dy), axis=(0, 1))
        energies.append(-2 * np.vdot(x, neighbors).real)
        densities.append((abs(x) ** 2).sum(axis=-1))
    E = sum(energies) + model.U * np.sum(densities[0] * densities[1])
    assert_allclose(state.expect(model), E, rtol=1.0e-12)
    return float(E)


def evolve(model, state, steps):
    """Use exactly the same trajectory for table rows and optional frozen probes."""
    return driver.ImaginaryTime(model, state, dt=0.08).run(steps)


def run(shape, t_prime, seed, steps):
    """Run unprojected fixed-budget imaginary time; report the actual residual."""
    Lx, Ly = shape
    N = Lx * Ly
    H = operator.Hubbard.square(shape, U=8.0, t_prime=t_prime)
    initial = start(H, shape, seed)
    E0 = check(H, initial, shape, t_prime)
    y = evolve(H, initial, steps)
    E = check(H, y, shape, t_prime)
    assert E < E0
    speed = jax.tree.leaves(y.imaginary_time_rhs(H))
    return {
        "Lx": Lx,
        "Ly": Ly,
        "t_prime": t_prime,
        "seed": seed,
        "steps": steps,
        "N_down": y.down.shape[1],
        "N_up": y.up.shape[1],
        "initial_energy_per_site": E0 / N,
        "energy_per_site": E / N,
        "variance_per_site": float(H.slater_variance(y)) / N,
        "velocity_norm_per_sqrt_site": float(
            jnp.sqrt(sum(jnp.vdot(v, v).real for v in speed) / N)
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--large", action="store_true", help="Also run 16×16 at both t′ values"
    )
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    writer = None
    with jax.enable_x64():
        cases = [(4, 0.0)]
        if args.large:
            cases.extend([(16, 0.0), (16, -0.2)])
        for Ly, tp in cases:
            for seed in args.seeds:
                row = run((16, Ly), tp, seed, args.steps)
                if writer is None:
                    writer = csv.DictWriter(
                        sys.stdout, fieldnames=row, lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()
