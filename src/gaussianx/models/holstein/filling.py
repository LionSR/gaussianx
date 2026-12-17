r"""Finite-temperature stationarity at fixed mean density per spin, $0 < \nu < 1$.

Fixed-point solver for the stationary equations of one-site homogeneous real singlet states.
"""

import math
import operator

import jax
import jax.numpy as jnp
from jax import Array

from ... import dynamics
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

    def unresolved(bracket):
        lo, hi, left, right = bracket
        mid = lo / 2 + hi / 2
        return (left < 0) & (right > 0) & (lo < mid) & (mid < hi)

    def bisect(bracket):
        lo, hi, left, right = bracket
        mid = lo / 2 + hi / 2
        value = residual(mid)
        return jax.lax.cond(
            value < 0, lambda: (mid, hi, value, right), lambda: (lo, mid, left, value)
        )

    # Stop on the number itself or when no distinct midpoint remains.
    # Near a partially filled shell even one ulp of μ can matter.
    lo, hi, left, right = jax.lax.while_loop(
        unresolved, bisect, (lo, hi, residual(lo), residual(hi))
    )
    mu = jnp.where(-left <= right, lo, hi)
    return jnp.where((left <= 0) & (right >= 0), mu, jnp.nan)


def _correction(state, model, T, filling):
    _, r, _, _, _, P = h._reference(state)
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


@jax.jit
def _solve(state, model, T, filling, mixing, tol, filling_atol, max_steps):
    def update(y):
        diff, raw, (mu, achieved) = _correction(y, model, T, filling)
        error = jnp.maximum(raw / tol, jnp.abs(achieved - filling) / filling_atol)
        # A zero step cannot improve the filling. Stop iterating, but still
        # require both physical checks below, including for the initial state.
        return diff, jnp.where(raw == 0, 0.0, error), (raw, mu, achieved)

    return dynamics.fixed_point(update, state, mixing, 1.0, max_steps)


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
) -> tuple[h.State, Array, int, float]:
    r"""Solve the fixed-filling stationary equations by damped fixed-point iteration.

    Returns `(state, mu, steps, residual)`, where `mu` is the physical chemical
    potential conjugate to the total site density $n = 2\nu$ and `residual` is
    the maximum undamped fixed-point residual. Convergence requires
    `residual <= tol` and an absolute per-spin filling error within
    `filling_atol` (use `x64` for the default tolerances). At low $T$,
    floating-point spacing in $\mu$ may straddle the target filling too
    coarsely; failure to meet either tolerance raises `RuntimeError`.

    A strictly normal seed remains normal; supply a symmetry-breaking `pairing`
    seed to probe paired branches.
    """
    if not (0 < filling < 1 and 0 < T < math.inf and 0 < mixing <= 1):
        raise ValueError("Require 0 < filling < 1, finite T > 0 and 0 < mixing ≤ 1.")
    if not (0 < tol < math.inf and 0 < filling_atol < math.inf):
        raise ValueError("Require finite, positive tol and filling_atol.")
    max_steps = operator.index(max_steps)
    if max_steps < 0 or not math.isfinite(pairing):
        raise ValueError("Require nonnegative max_steps and finite pairing.")
    state = h.initial_state(model, T, pairing)
    state, steps, _, (residual, mu, achieved) = _solve(
        state, model, T, filling, mixing, tol, filling_atol, max_steps
    )
    steps, residual, physical_mu, achieved = jax.device_get(
        (steps, residual, mu, achieved)
    )
    error = abs(float(achieved) - filling)
    if not (
        float(residual) <= tol and math.isfinite(physical_mu) and error <= filling_atol
    ):
        raise RuntimeError(
            f"Unresolved after {steps} steps: residual={residual:.3g} (tol={tol:g}), "
            f"μ={physical_mu:.17g}, filling={achieved:.17g}, "
            f"number error={error:.3g} (filling_atol={filling_atol:g})."
        )
    return state, mu, int(steps), float(residual)


@jax.jit
def observables(state: h.State, model: h.Model, T: float) -> dict[str, Array]:
    """Per-site physical observables, shifted $f_s$, and uniform gap diagnostics."""
    data = h.observables(state, model, T)
    _, r, _, _, _, _ = h._reference(state)
    n = 1 - jnp.mean(r[1])
    omega_b, g = model.omega_b, model.g
    V_nn = 2 * jnp.mean((omega_b * state.lam - 2 * g) * state.lam)
    data["filling"] = n / 2
    data["f_s"] = data["free_energy"] + 2 * g**2 * n / omega_b
    data["Delta_dressed"] = V_nn * data["pair"]
    data["Delta_0"] = -V_nn * jnp.mean(r[0]) / 2
    return data
