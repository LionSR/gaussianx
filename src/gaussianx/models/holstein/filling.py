r"""Finite-temperature stationarity at fixed mean density per spin, $0 < \nu < 1$.

Fixed-point solver for the stationary equations of one-site homogeneous real singlet states.
"""

import jax
import jax.numpy as jnp
from jax import Array

from ... import dynamics, solvers
from ..._compat import replace
from . import _iteration
from . import uniform as h
from ._displacement import _stationary_displacement


def _chemical_potential(Delta, xi, T, filling):
    r"""Monotone frozen-field number equation: $\overline{z} = 1 - 2\nu$."""

    def residual(mu):
        # Only z is needed here. A normal zero mode has z = 0.
        d = xi - mu
        E = jnp.hypot(d, Delta)
        z = d * jnp.tanh(E / (2 * T)) / jnp.where(E == 0, 1.0, E)
        return (1 - jnp.mean(z)) / 2 - filling

    # For d = ξ − μ > 0, the occupation is bounded by
    # exp(−d/T) + Δ²/(4d²); likewise for holes at −d. At this distance
    # both tails are ≤ a/2 + a/4 < a, even in a paired state.
    a = jnp.minimum(filling, 1 - filling)
    width = T * jnp.log(2 / a) + jnp.max(jnp.abs(Delta)) / jnp.sqrt(a)
    lo, hi = jnp.min(xi) - width, jnp.max(xi) + width

    # Stop on the number itself or when no distinct midpoint remains.
    # Near a partially filled shell even one ulp of μ can matter.
    lo, hi, ok = solvers.expand_bracket(residual, lo, hi, max_expansions=16)
    mu, _, _ = solvers.bracketed(residual, lo, hi, xtol=0.0)
    return jnp.where(ok, mu, jnp.nan)


def _correction(state, model, T, filling):
    _, r, _, _, _, P = h.reference(state)
    _, omega_b, g = model
    lam = state.lam
    # h._energy contains the half-filled constant −N g²/ω. Its omitted
    # density derivative is a uniform Hartree shift, restored in μ below.
    (_, (D, bond)), (grad_r, grad_p, _) = h._fields(r, P, lam, model)
    Delta, xi = -grad_r
    mu_eff = _chemical_potential(Delta, xi, T, filling)
    q = jnp.stack([Delta, xi - mu_eff]) / (2 * T)
    Omega_p = 4 * grad_p
    squeeze = jnp.log(Omega_p / omega_b) / 2
    D_b = jnp.sqrt(omega_b * Omega_p) / T
    # K_q = ∂E_kin/∂(P_q λ_q²); evaluating it directly also works at λ_q=0.
    K = jnp.sum(bond) - jnp.fft.fftn(bond).real
    target = _stationary_displacement(model, D, P, K)
    diff = jax.tree.map(jnp.subtract, h.State(q, squeeze, target, D_b), state)
    # Test the current (possibly mixed) state, not the frozen-field target.
    achieved = (1 - jnp.mean(r[1])) / 2
    mu = mu_eff - 4 * g**2 * achieved / omega_b
    return diff, dynamics.max_abs(diff), (mu, achieved)


def solve(
    model: h.Model,
    T: float,
    filling: float,
    *,
    pairing: float = 0.5,
    mixing: float = 0.6,
    tol: float = 1e-8,
    filling_atol: float = 1e-8,
    max_steps: int = 10_000,
) -> solvers.SolveResult:
    r"""Solve the fixed-filling stationary equations by damped fixed-point iteration.

    The result's `value` is `(state, mu)`, where `mu` is the physical chemical
    potential conjugate to the total site density $n = 2\nu$, and `residual` is
    the maximum undamped fixed-point residual. Convergence requires
    `residual <= tol` and an absolute per-spin filling error within
    `filling_atol` (use `x64` for the default tolerances). At low $T$,
    floating-point spacing in $\mu$ may straddle the target filling too
    coarsely to meet either tolerance.

    A strictly normal seed remains normal; supply a symmetry-breaking `pairing`
    seed to probe paired branches.
    """
    if not T > 0:
        raise ValueError("Require T > 0.")
    found = _iteration.solve_at_filling(
        _correction,
        h.initial_state(model, T, pairing),
        model,
        T,
        filling,
        mixing=mixing,
        tol=tol,
        filling_atol=filling_atol,
        max_steps=max_steps,
    )
    return replace(found, value=(found.value, found.aux["mu"]))


@jax.jit
def observables(state: h.State, model: h.Model, T: float) -> dict[str, Array]:
    """Per-site physical observables, shifted $f_s$, and uniform gap diagnostics."""
    data = h.observables(state, model, T)
    _, r, _, _, _, _ = h.reference(state)
    n = 1 - jnp.mean(r[1])
    omega_b, g = model.omega_b, model.g
    V_nn = 2 * jnp.mean((omega_b * state.lam - 2 * g) * state.lam)
    data["filling"] = n / 2
    data["f_s"] = data["free_energy"] + 2 * g**2 * n / omega_b
    data["Delta_dressed"] = V_nn * data["pair"]
    data["Delta_0"] = -V_nn * jnp.mean(r[0]) / 2
    return data
