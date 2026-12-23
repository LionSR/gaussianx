"""Variational minimization of the dressed Gaussian energy of the ion chain."""

from copy import replace
from operator import itemgetter
from typing import NamedTuple

import jax
import jax.numpy as jnp

from gaussianx import minimizers
from gaussianx.dynamics import max_abs
from gaussianx.gaussian import fermions
from gaussianx.models import ions

# Calibration of the published panels; see README.md.
HOPPING, COEFFICIENT = 2.0, 1.0


def model(N, xi, F_z, *, hopping=HOPPING, coefficient=COEFFICIENT, B=0.0):
    """ω_z = 1, 2m = 1, β = 10^ξ and hopping/r³ on every directed pair."""
    K = ions.stiffness(N, 10.0**xi, coefficient=coefficient)
    return ions.SpinHolstein(K, hopping * ions.dipolar(N), F_z, B)


def vacuum_root(H):
    """Symmetric square root of the uncoupled Γ_pp = M Ω Mᵀ."""
    omega, M, _ = ions.modes(H.K)
    return (M * jnp.sqrt(omega)) @ M.T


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


def number(state):
    """Mean particle number; no host conversion, so usable in compiled code."""
    return fermions.density_correlations(state.reference.fermions.Gamma_f)[0].sum()


def _objective(chart, H, reference, target, penalty):
    """E + B⟨N⟩ plus a quadratic penalty on the mean number of a paired state."""
    state = state_of(H, chart, reference)
    return H.energy(state) + penalty * (number(state) - target) ** 2 / 2


def minimum(
    H, chart, reference, target, penalty, gtol, maxiter
) -> minimizers.SolveResult:
    """Pure L-BFGS minimum of `_objective`; 30 curvature pairs."""
    return minimizers.lbfgs(
        _objective,
        chart,
        H,
        reference,
        target,
        penalty,
        gtol=gtol,
        max_steps=maxiter,
        memory=30,
    )


_minimum = jax.jit(minimum)
_minima = jax.jit(jax.vmap(minimum, in_axes=(None, 0, None, None, None, None, None)))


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


def _solution(H, found, reference) -> Solution:
    state = state_of(H, found.value, reference)
    return Solution(
        state,
        found.value,
        float(found.objective),
        float(found.residual),
        velocity(H, state),
        int(found.steps),
        bool(found.converged),
    )


def solve(
    H, chart, reference=None, *, target=0.0, penalty=0.0, gtol=1e-8, maxiter=20000
) -> Solution:
    """Compiled L-BFGS in an unconstrained chart; the result is a stationary point only.

    With penalty > 0 the objective is E + B⟨N⟩ + penalty (⟨N⟩ − target)²/2
    and `energy` is that value; see `constrained`. `converged` means that the
    largest gradient component is at most gtol.
    """
    found = _minimum(H, chart, reference, target, penalty, gtol, maxiter)
    return _solution(H, found, reference)


def solve_checkpointed(run, H, chart, *, gtol=1e-8, maxiter=20000, chunk=500, each=None) -> tuple[Solution, bool]:
    """`solve` for a Slater chart in pieces of `chunk` steps, checkpointed in the experiment `run`.

    The L-BFGS state, curvature pairs included, is saved after every piece
    (`Run.checkpointed`), so a stopped process continues the same iteration.
    `each(result)` is called after every piece, for a trace. Returns the
    solution and whether the last line search found no step.
    """
    args = (H, None, 0.0, 0.0)

    def piece(x0, total):
        return minimizers.lbfgs(_objective, x0, *args, gtol=gtol, max_steps=total, memory=30, keep_state=True)

    def advance(found):
        found = piece(found.aux["state"], min(maxiter, int(found.steps) + chunk))
        if each is not None:
            each(found)
        return found

    found = run.checkpointed(
        piece(chart, 0), advance, lambda r: r.converged | ~r.aux["state"].active | (r.steps >= maxiter)
    )
    return _solution(H, found, None), not bool(found.aux["state"].active)


def solve_batch(H, charts, *, gtol=1e-8, maxiter=20000) -> list[Solution]:
    """Slater starts of one shape as a single vmapped loop, for an accelerator.

    The batch iterates until its slowest start stops. On a CPU that is slower
    than `solve` on each start in turn; see README.md.
    """
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *charts)
    found = _minima(H, stacked, None, 0.0, 0.0, gtol, maxiter)
    return [
        _solution(H, jax.tree.map(itemgetter(i), found), None)
        for i in range(len(charts))
    ]


def number_variance(state):
    return float(
        fermions.density_correlations(state.reference.fermions.Gamma_f)[1].sum()
    )


@jax.jit
def _constrained(
    H, chart, reference, target, penalty, rounds, tol, gtol, maxiter
) -> tuple[jax.Array, minimizers.SolveResult, jax.Array]:
    def running(carry):
        done, _, _, excess = carry
        return (done < rounds) & ~(abs(excess) < tol)

    def multiplier_round(carry):
        done, B, found, _ = carry
        found = minimum(
            H._replace(B=B), found.value, reference, target, penalty, gtol, maxiter
        )
        found = replace(found, aux=None)  # the structure of `start`
        excess = number(state_of(H, found.value, reference)) - target
        B = jnp.where(abs(excess) < tol, B, B + penalty * excess)
        return done + 1, B, found, excess

    start = minimizers.SolveResult(chart, jnp.inf, 0, False, jnp.inf)
    return jax.lax.while_loop(running, multiplier_round, (0, H.B, start, jnp.inf))[1:]


def constrained(
    H, chart, reference, target, *, rounds=8, tol=1e-6, gtol=1e-8, maxiter=20000
):
    """Paired minimum at fixed mean number by the augmented Lagrangian method.

    The phonons attract: −4 F̄² nᵀK⁻¹n makes the energy concave in the particle
    number with curvature down to −8 F̄²/ω_z², so a chemical potential alone
    does not hold the filling. Each round minimizes
    E + B⟨N⟩ + penalty (⟨N⟩ − target)²/2 with penalty = 8 F̄² + 8, which
    exceeds that curvature, and then moves B by penalty (⟨N⟩ − target). The
    rounds are one compiled loop. Returns the solution of the last round,
    with `energy` replaced by the bare E at B = 0, and the final B and number
    mismatch. It counts as converged only if the mismatch is below `tol` too.
    """
    B, found, excess = _constrained(
        H, chart, reference, target, 8 * H.F_bar**2 + 8, rounds, tol, gtol, maxiter
    )
    solution = _solution(H, found, reference)
    bare = float(H._replace(B=0.0).energy(solution.state))
    converged = solution.converged and abs(float(excess)) < tol
    return solution._replace(energy=bare, converged=converged), float(B), float(excess)


def recenter(solution, generator):
    """Reference covariance and paired chart: a Slater solution rotated by `generator`."""
    chart = {
        "generator": generator,
        "lam": solution.chart["lam"],
        "root": solution.chart["root"],
    }
    return solution.state.reference.fermions.Gamma_f, chart


@jax.jit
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
        "anomalous": ions.pair_order(Gamma_f, lam, b.Gamma_b, fixed_number=True),
        "zero_point": omega.sum() / 2,
    }
