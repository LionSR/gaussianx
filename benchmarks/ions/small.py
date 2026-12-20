"""Short open chains: limits, truncated exact diagonalization and pairing."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro

from gaussianx import fock
from gaussianx.models import ions
from gaussianx.operator import OperatorSum, SpinHamiltonian, product_word

from . import solve
from .ground import SEEDS, orbitals

HERE = Path(__file__).parent


def spin_sector(hopping, N_e):
    """Σ t_ij σ⁺_i σ⁻_j with N_e spins up, and the occupations of its basis states."""
    N = len(hopping)
    space = fock.SpinFock(N, N_e)
    occupation = 1.0 - np.stack(np.unravel_index(space.states, (2,) * N), axis=1)
    # The ordered pairs of σ⁺σ⁻ give (σˣσˣ + σʸσʸ)/4 each.
    J = -0.5 * jnp.einsum("ij,ab->ijab", hopping, jnp.diag(jnp.array([1.0, 1.0, 0.0])))
    H = SpinHamiltonian(J, jnp.zeros((N, 3)))
    return fock.to_dense(H, space).real, jnp.asarray(occupation)


def exact_energy(H, N_e, levels):
    """Upper bound on the lowest energy with `levels` states per normal mode.

    The oscillators are displaced by 4 F̄ K⁻¹ ν, the exact mean for a uniform
    density, so that the cutoff has to hold only the density fluctuations.
    The uniform mode then couples to N − N_e = 0 and stays in its vacuum; the
    other N − 1 modes are kept in their own number bases.
    """
    N = H.K.shape[-1]
    omega, M, _ = ions.modes(H.K)
    T, occupation = spin_sector(H.hopping, N_e)
    d = 4 * H.F_bar * jnp.linalg.solve(H.K, jnp.full(N, N_e / N))
    constant = d @ H.K @ d / 4 - 2 * H.F_bar * occupation @ d + omega.sum() / 2
    force = -2 * H.F_bar * (occupation - N_e / N) @ M / jnp.sqrt(omega)
    assert abs(force[:, 0]).max() < 1e-10

    mode = fock.BosonFock(1, levels)
    b, bd, x, _ = mode.single_mode_ops(dtype=float)
    spins = fock.SpinFock(1, local_dim=len(T), sector="cluster")
    space = fock.ProductSpace((spins,) + (mode,) * (N - 1))

    def word(spin, k=None, boson=None):
        factors = [spin] + [None] * (N - 1)
        if k is not None:
            factors[k] = boson
        return product_word(tuple(factors), sector=space.sector)

    terms = [word(T + jnp.diag(constant))]
    for k in range(1, N):
        terms += [word(None, k, omega[k] * bd @ b), word(jnp.diag(force[:, k]), k, x)]
    energy, _ = fock.ground_state(fock.compile_operator(OperatorSum(tuple(terms)), space))
    return float(energy)


def lowest(H, N_e, seeds=SEEDS, fractions=(1.0, 0.5, 0.0)):
    """All stationary points reached from the named Slater seeds, lowest first."""
    rng = np.random.default_rng(0)
    found = [
        solve.solve(
            H,
            {
                "orbitals": jnp.asarray(orbitals(H, N_e, seed, rng)),
                "lam": solve.polaron(H, fraction),
                "root": solve.vacuum_root(H),
            },
        )
        for seed in seeds
        for fraction in fractions
    ]
    return sorted(found, key=lambda s: s.energy)


def limits(N=6, N_e=3, xi=0.0, F_z=1.3):
    """Uncoupled and atomic limits, where the exact energy needs no oscillator basis."""
    rows = []
    for electrons in (1, N_e):
        H = solve.model(N, xi, 0.0)
        T, _ = spin_sector(H.hopping, electrons)
        ground = lowest(H, electrons)[0]
        zero_point = float(solve.observables(H, ground.state)["zero_point"])
        rows.append(
            (
                "uncoupled",
                electrons,
                zero_point + float(jnp.linalg.eigvalsh(T)[0]),
                ground.energy,
            )
        )
    H = solve.model(N, xi, F_z, hopping=0.0)
    _, occupation = spin_sector(H.hopping, N_e)
    bound = float(
        jnp.einsum("ci,ij,cj->c", occupation, jnp.linalg.inv(H.K), occupation).max()
    )
    rows.append(
        ("atomic", N_e, zero_point - 4 * F_z**2 * bound, lowest(H, N_e)[0].energy)
    )
    frame = pd.DataFrame(rows, columns=["limit", "N_e", "exact", "variational"])
    return frame.assign(N=N, xi=xi, excess=frame["variational"] - frame["exact"])


def exact_comparison(points):
    """Lowest Slater state against two oscillator cutoffs per point."""
    rows = []
    for N, N_e, xi, F_z, cutoffs in points:
        H = solve.model(N, xi, F_z)
        found = lowest(H, N_e)
        energies = np.array([s.energy for s in found])
        exact = [exact_energy(H, N_e, levels) for levels in cutoffs]
        rows.append(
            {
                "N": N,
                "N_e": N_e,
                "xi": xi,
                "F_z": F_z,
                "levels": cutoffs[-1],
                "exact": exact[-1],
                "truncation": exact[0] - exact[-1],
                "coarser_levels": cutoffs[0],
                "variational": energies[0],
                "excess": energies[0] - exact[-1],
                "highest_start": energies[-1],
                "distinct_minima": len(np.unique(energies.round(6))),
                "gradient": found[0].gradient,
                "velocity": found[0].velocity,
            }
        )
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def pairing(points):
    """Does a paired reference at the same mean number lower the energy?

    The paired search starts from the lowest Slater state rotated by a random
    Majorana generator; see solve.constrained. The last column is the part
    of the gain that the uniform mode gives to any spread of the particle
    number, −4 F̄² Var(N)/(N ω_z²), which a state of definite number lacks.
    """
    rows = []
    rng = np.random.default_rng(1)
    for N, N_e, xi, F_z in points:
        H = solve.model(N, xi, F_z)
        slater = lowest(H, N_e)[0]
        generator = jnp.asarray(0.2 * rng.normal(size=(2 * N, 2 * N)))
        reference, chart = solve.recenter(slater, generator)
        paired, _, excess = solve.constrained(H, chart, reference, float(N_e))
        seen = solve.observables(H, paired.state)
        variance = solve.number_variance(paired.state)
        rows.append(
            {
                "N": N,
                "N_e": N_e,
                "xi": xi,
                "F_z": F_z,
                "slater": slater.energy,
                "paired": paired.energy,
                "gain": slater.energy - paired.energy,
                "number_excess": excess,
                "number_variance": variance,
                "uniform_mode_gain": 4 * F_z**2 * variance / N,
                "largest_anomalous": float(abs(seen["anomalous"]).max()),
                "gradient": paired.gradient,
            }
        )
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


@jax.enable_x64()
def main():
    """Write limits.csv, exact.csv and pairing.csv next to this file."""
    couplings = (0.4, 0.8, 1.2, 1.6)
    points = [(4, 2, xi, F, (16, 24)) for xi in (-2.0, 0.0, 2.0) for F in couplings]
    points += [(6, N_e, xi, 0.8, (10, 14)) for xi in (-2.0, 0.0, 2.0) for N_e in (2, 3)]
    tables = {
        "limits": limits(),
        "exact": exact_comparison(points),
        "pairing": pairing(
            [(8, 4, 2.0, 1.0), (8, 4, 2.0, 1.6), (8, 2, 2.1, 1.6), (8, 4, -2.0, 1.0)]
        ),
    }
    for name, frame in tables.items():
        frame.to_csv(HERE / f"{name}.csv", index=False, lineterminator="\n")
        print(frame.to_string(index=False))


if __name__ == "__main__":
    tyro.cli(main)
