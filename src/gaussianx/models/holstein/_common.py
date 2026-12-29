"""Matrix functions, preconditioner and damped iteration that the charts of the Holstein model share."""

from copy import replace
from functools import partial

import jax
import jax.numpy as jnp

from ... import solvers
from ...gaussian import bosons
from ...geometry.tangent import symmetric_function


def _symmetric(A):
    return (A + A.mT) / 2


def _beta(T):
    """Inverse temperature, and 1 at T = 0, where the functions below do not depend on it."""
    return 1 / jnp.where(T == 0, 1.0, T)


def _occupation(e, beta, T):
    """Centered Fermi function tanh(βe/2) of a BdG level, a sign at T = 0."""
    return jnp.where(T == 0, jnp.sign(e), jnp.tanh(beta * e / 2))


def _modes(k, omega, beta, T):
    """Mode scales √(k/ω), thermal variances and βΩ from the eigenvalues of K_p."""
    scale = jnp.sqrt(k / omega)
    D_b = beta * omega * scale
    return scale, jnp.where(T == 0, 1.0, bosons.thermal_variance(D_b)), D_b


def _variances(k, beta, omega, T):
    """Position and momentum variances of a mode, as functions of K_p."""
    scale, nu, _ = _modes(k, omega, beta, T)
    return nu * scale, nu / scale


def _displacement_step(gradient, metric, omega, floor=0.0):
    """Minus half the gradient of λ times the inverse of a density metric, on the support of the metric.

    With the metric ωD + L this is an iteration step (at frozen hopping and P≈I) that leaves
    number-null components unchanged; stationarity must be checked against
    the unprojected gradient. Works on dense real or batched Bloch blocks.
    `floor` (in units of ω) is the smallest eigenvalue to divide by.
    """
    inverse = symmetric_function(_supported_inverse, metric, omega, floor)[1]
    return -gradient @ inverse


def _supported_inverse(d, omega, floor):
    support = d > jnp.finfo(d.dtype).eps ** 0.75 * omega
    return 0.5 / jnp.where(support, jnp.maximum(d, floor * omega), jnp.inf)


def _check(T, mixing, max_steps, *tolerances):
    # T may be traced, e.g. when a transition temperature is searched for.
    if not (isinstance(T, jax.core.Tracer) or 0 <= T < jnp.inf):
        raise ValueError("Require finite T ≥ 0.")
    if not (0 < mixing <= 1 and max_steps >= 0):
        raise ValueError("Require mixing in (0, 1] and max_steps ≥ 0.")
    if not all(0 < tol < jnp.inf for tol in tolerances):
        raise ValueError("Require finite, positive tolerances.")


def _iterate(correction, start, model, T, mu, *, mixing, tol, max_steps) -> solvers.SolveResult:
    """Iterate `correction(state, model, T, mu) -> (step, residual, gap)` from `start`.

    By default `tol` is 1e-10 in float64 and 1e-5 in float32. A state at T = 0
    is accepted only if its fermion gap, returned in `aux`, exceeds `tol`.
    The model, T and the sources may be traced.
    """
    if tol is None:
        tol = 1e-10 if model.hopping.dtype == jnp.float64 else 1e-5
    _check(T, mixing, max_steps, tol)
    return _run(correction, start, model, T, mu, mixing=mixing, tol=tol, max_steps=max_steps)


@partial(jax.jit, static_argnums=0)
def _run(correction, start, model, T, mu, *, mixing, tol, max_steps):
    found = solvers.damped_iteration(
        correction, start, model, T, mu, mixing=mixing, tol=tol, max_steps=max_steps
    )
    gap = found.aux
    return replace(
        found, converged=found.converged & ((T > 0) | (gap > tol)), aux={"gap": gap}
    )
