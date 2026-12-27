"""Short chains: the energy of the Slater states against exact diagonalization."""

from collections.abc import Sequence

from compute_2108_figures import lowest
import jax.numpy as jnp
import pandas as pd
import solve

from gaussianx import fock
from gaussianx.experiment import Config, Run
from gaussianx.gaussian import bosons
from gaussianx.operator import OperatorSum, SpinHamiltonian, product_word


def spin_sector(hopping, N_e):
    """Σ t_ij σ⁺_i σ⁻_j with N_e spins up, and the occupations of its basis states."""
    N = len(hopping)
    space = fock.SpinFock(N, N_e)
    occupation = 1.0 - space.digits
    # The ordered pairs of σ⁺σ⁻ give (σˣσˣ + σʸσʸ)/4 each.
    J = -0.5 * jnp.einsum("ij,ab->ijab", hopping, jnp.diag(jnp.array([1.0, 1.0, 0.0])))
    H = SpinHamiltonian(J, jnp.zeros((N, 3)))
    return fock.to_dense(H, space).real, jnp.asarray(occupation)


class Exact(Config):
    """Upper bound on the lowest energy with `levels` states of every normal mode except the uniform one.

    The oscillators are displaced by their exact mean for a uniform density, so that the cutoff has to hold only
    the fluctuations of the density. The uniform mode then couples to N − N_e = 0 and stays in its vacuum.
    """

    N: int
    N_e: int
    xi: float
    F_z: float
    levels: int

    def compute(self, run: Run) -> tuple[dict, dict]:
        H = solve.model(self.N, self.xi, self.F_z)
        omega, S_x, _ = bosons.harmonic_modes(H.K_x, H.K_p)
        T, occupation = spin_sector(H.hopping, self.N_e)
        excess = occupation - self.N_e / self.N
        mean = -2 * jnp.linalg.solve(H.K_x, H.B_x @ jnp.full(self.N, self.N_e / self.N))
        constant = mean @ H.K_x @ mean / 4 + occupation @ H.B_x.T @ mean + omega.sum() / 2
        force = excess @ H.B_x.T @ S_x

        mode = fock.BosonFock(1, self.levels)
        b, bd, x, _ = mode.single_mode_ops(dtype=float)
        spins = fock.SpinFock(1, local_dim=len(T), sector="cluster")
        space = fock.ProductSpace((spins,) + (mode,) * (self.N - 1))

        def word(spin, k=None, boson=None):
            factors = [spin] + [None] * (self.N - 1)
            if k is not None:
                factors[k] = boson
            return product_word(tuple(factors), sector=space.sector)

        terms = [word(T + jnp.diag(constant))]
        for k in range(1, self.N):
            terms += [word(None, k, omega[k] * bd @ b), word(jnp.diag(force[:, k]), k, x)]
        energy, _ = fock.ground_state(fock.compile_operator(OperatorSum(tuple(terms)), space))
        return {"energy": float(energy)}, {}


def exact_comparison(points: Sequence[tuple[Sequence[Run], Sequence[Run]]]) -> pd.DataFrame:
    """Lowest Slater energy of every point against the exact energy with the larger of two cutoffs."""
    rows = []
    for slater, exact in points:
        row, _ = lowest(slater)
        coarse, fine = (run.metrics["energy"] for run in exact)
        energy = 2 * row["N"] * row["energy_per_2N"]
        rows.append(
            {
                **{key: row[key] for key in ("N", "N_e", "xi", "F_z")},
                "levels": exact[1].config.levels,
                "exact": fine,
                "truncation": coarse - fine,
                "slater": energy,
                "excess": energy - fine,
                "residual": row["residual"],
                "converged": row["converged"],
            }
        )
    return pd.DataFrame(rows)
