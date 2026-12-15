"""Variational minimization of the dressed Gaussian energy of the ion chain."""

from copy import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize

from flowngs.dynamics import max_abs
from flowngs.gaussian import fermions
from flowngs.models import ions

# Calibration of the published panels; see README.md.
HOPPING, COEFFICIENT = 2.0, 1.0


def model(N, xi, F_z, *, hopping=HOPPING, coefficient=COEFFICIENT, B=0.0):
    """ω_z = 1, 2m = 1, β = 10^ξ and hopping/r³ on every directed pair."""
    K = ions.stiffness(N, 10.0**xi, coefficient=coefficient)
    return ions.SpinHolstein(K, hopping * ions.dipolar(N), F_z, B)


def vacuum_root(H):
    """Symmetric square root of the uncoupled Γ_pp = M Ω Mᵀ."""
    omega, M, _ = ions.modes(H.K)
    return (M * jnp.sqrt(jnp.sqrt(omega))) @ M.T


def polaron(H, fraction=1.0):
    """λ that removes this fraction of the linear coupling: G = (fraction − 1) 2F̄."""
    return -2 * fraction * H.F_bar * jnp.linalg.inv(H.K)


class Solution(NamedTuple):
    state: object
    chart: dict
    energy: float
    gradient: float  # largest component in the chart
    velocity: float  # largest projected imaginary-time velocity
    iterations: int
    converged: bool


def covariance(chart, reference=None):
    """Slater orbitals, or a Majorana rotation of a reference covariance."""
    if "orbitals" in chart:
        return ions.slater(chart["orbitals"])
    return ions.rotated(reference, chart["generator"])


def state_of(H, chart, reference=None):
    return ions.trial_state(
        H, covariance(chart, reference), chart["lam"], chart["root"]
    )


def _objective(flat, template, H, reference, target, penalty):
    """E + B⟨N⟩ plus a quadratic penalty on the mean number of a paired state.

    The chart is passed as a template of the same structure so that repeated
    solves share one compilation.
    """
    state = state_of(H, ravel_pytree(template)[1](flat), reference)
    number = fermions.density_correlations(state.reference.fermions.Gamma_f)[0].sum()
    return H.energy(state) + penalty * (number - target) ** 2 / 2


_value_and_grad = jax.jit(jax.value_and_grad(_objective))


@jax.jit
def _velocity(H, state):
    return max_abs(state.imaginary_time_rhs(H))


def velocity(H, state):
    """Largest projected imaginary-time velocity, S20–S23.

    A Slater reference fixes the total number, which removes one column of
    λ. The λ equation divides by the density covariance and is undefined
    (reported as nan or inf) where that is singular, as in a Fock state.
    """
    N = H.K.shape[-1]
    fixed = bool(jnp.allclose(state.reference.fermions.Gamma_f[:N, N:], 0))
    gate = replace(state.transformation, fixed_number=fixed)
    return float(_velocity(H, replace(state, transformation=gate)))


def solve(
    H, chart, reference=None, *, target=0.0, penalty=0.0, gtol=1e-8, maxiter=20000
) -> Solution:
    """L-BFGS in an unconstrained chart; the result is a stationary point only.

    With penalty > 0 the objective is E + B⟨N⟩ + penalty (⟨N⟩ − target)²/2
    and `energy` is that value; see `constrained`.
    """
    flat, unravel = ravel_pytree(chart)

    def objective(y):
        value, grad = _value_and_grad(
            jnp.asarray(y), chart, H, reference, target, penalty
        )
        return float(value), np.asarray(grad)

    result = minimize(
        objective,
        np.asarray(flat),
        jac=True,
        method="L-BFGS-B",
        options={
            "gtol": gtol,
            "ftol": 0.0,
            "maxiter": maxiter,
            "maxfun": 2 * maxiter,
            "maxcor": 30,
        },
    )
    found = unravel(jnp.asarray(result.x))
    state = state_of(H, found, reference)
    return Solution(
        state,
        found,
        float(result.fun),
        float(abs(result.jac).max()),
        velocity(H, state),
        int(result.nit),
        bool(result.success),
    )


def number(state):
    return float(
        fermions.density_correlations(state.reference.fermions.Gamma_f)[0].sum()
    )


def number_variance(state):
    return float(
        fermions.density_correlations(state.reference.fermions.Gamma_f)[1].sum()
    )


def constrained(H, chart, reference, target, *, rounds=8, tol=1e-6, **options):
    """Paired minimum at fixed mean number by the augmented Lagrangian method.

    The phonons attract: −4 F̄² nᵀK⁻¹n makes the energy concave in the particle
    number with curvature down to −8 F̄²/ω_z², so a chemical potential alone
    does not hold the filling. Each round minimizes
    E + B⟨N⟩ + penalty (⟨N⟩ − target)²/2 with penalty = 8 F̄² + 8, which
    exceeds that curvature, and then moves B by penalty (⟨N⟩ − target).
    Returns the solution, with `energy` replaced by the bare E at B = 0, and
    the final B and number mismatch.
    """
    B, penalty = float(H.B), 8 * float(H.F_bar) ** 2 + 8
    for _ in range(rounds):
        solution = solve(
            H._replace(B=B), chart, reference, target=target, penalty=penalty, **options
        )
        excess = number(solution.state) - target
        if abs(excess) < tol:
            break
        B += penalty * excess
        chart = solution.chart
    bare = float(H._replace(B=0.0).energy(solution.state))
    return solution._replace(energy=bare), B, excess


def recenter(solution, generator):
    """Reference covariance and paired chart: a Slater solution rotated by `generator`."""
    chart = {
        "generator": generator,
        "lam": solution.chart["lam"],
        "root": solution.chart["root"],
    }
    return solution.state.reference.fermions.Gamma_f, chart


def observables(H, state):
    """Density, textures, correlators and phonon numbers of one state."""
    N = H.K.shape[-1]
    b, Gamma_f = state.reference.bosons, state.reference.fermions.Gamma_f
    lam = state.transformation.lam
    omega, M, _ = ions.modes(H.K)
    x, cdw, Pi = ions.textures(Gamma_f, lam, b.Delta_R[:N])
    coherent, fluctuation = ions.phonons(
        omega, M, Gamma_f, lam, b.Delta_R[:N], b.Gamma_b
    )
    q = jnp.linspace(0, 2 * jnp.pi, 2 * N + 1)
    return {
        "density": fermions.density_correlations(Gamma_f)[0],
        "displacement": x,
        "cdw": cdw,
        "Pi": Pi,
        "n_coherent": coherent,
        "n_fluctuation": fluctuation,
        "q": q,
        "structure": ions.structure_factor(Gamma_f, q),
        "pairs": ions.pair_correlations(Gamma_f, lam, b.Gamma_b),
        "anomalous": ions.pair_order(Gamma_f, lam, b.Gamma_b),
        "zero_point": omega.sum() / 2,
    }
