"""Checkerboard Holstein stationary points at physical μ (1912.11907, ansatz ii).

Real, inversion-even, spin-balanced singlet only; no complex phases or currents.
Periodic even axes. Keep all separations, two independent onsite densities and
pair fields, and a generally nonsymmetric λ. See sublattice for dense equations.
Cost O(N log N) per step, O(N) storage. Use x64 to compare grand potentials.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from . import bosons, dynamics, fermions
from ._state import VariationalState
from .holstein import Model
from .transformations import lang_firsov


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class State(VariationalState):
    """Bloch generators in energy units; λ has phonon rows and electron columns.

    Shape (L0//2, L1, ..., 2, 2), trailing indices A (even), B (odd).
    The Bloch phases include the basis sites. h, Delta and K_p are symmetric.
    """

    h: Array
    Delta: Array
    K_p: Array
    lam: Array


class _Reference(NamedTuple):
    rho: Array  # real-space A,B rows
    F: Array
    P: Array  # momentum blocks
    xp: Array  # normal-mode X + P
    entropy: Array
    gap: Array


def _fft(a):
    # a[r,α,β] = A_ij for i∈α, j∈β, r=i-j; zero on incompatible r.
    return jnp.fft.fftn(a, axes=tuple(range(a.ndim - 2))).real[: a.shape[0] // 2]


def _ifft(a):
    # Restore A(k+Q) = σ_z A(k) σ_z with Q=(π,...,π).
    axes = tuple(range(a.ndim - 2))
    shifts = tuple(n // 2 for n in a.shape[1:-2])
    other = jnp.roll(a, shifts, axis=axes[1:]) if shifts else a
    full = jnp.concatenate((a, other * jnp.array([[1, -1], [-1, 1]])))
    return jnp.fft.ifftn(full, axes=axes).real


def _local(a):
    return jnp.diag(a.reshape(-1, 2, 2)[0])


def _symmetric(a):
    return (a + a.mT) / 2


def initial_state(model: Model, mu: float, *, pairing=0.1, staggered=0.0) -> State:
    """Seed onsite pairing (scalar or A,B) and a potential (−b,+b), not sources."""
    t, omega, g = model
    if any(n % 2 for n in t.shape) or any(
        jnp.iscomplexobj(x) for x in (t, omega, g, mu, pairing, staggered)
    ):
        raise ValueError("Require even axes and real singlet fields.")
    shape = (t.shape[0] // 2, *t.shape[1:], 2, 2)
    I = jnp.broadcast_to(jnp.eye(2, dtype=t.dtype), shape)
    eps = jnp.fft.fftn(t).real[: shape[0]]
    h = eps[..., None, None] * (1 - I) - I * (
        mu + 2 * g**2 / omega + staggered * jnp.array([1, -1])
    )
    return State(h, I * jnp.asarray(pairing), omega * I, g / omega * I)


def _reference(state, omega, T):
    h, d = state.h, state.Delta
    H = jnp.block([[h, d], [d, -h]])
    e, U = jnp.linalg.eigh(H)
    beta = 1 / jnp.where(T == 0, 1.0, T)
    r = jnp.where(T == 0, jnp.sign(e), jnp.tanh(beta * e / 2))
    z, x = jnp.split((U[..., :2, :] * r[..., None, :]) @ U.mT, 2, axis=-1)
    rho = _ifft((jnp.eye(2, dtype=h.dtype) - _symmetric(z)) / 2)
    F = _ifft(-_symmetric(x) / 2)
    k, O = jnp.linalg.eigh(state.K_p)
    scale = jnp.sqrt(k / omega)
    D_b = beta * omega * scale
    nu = jnp.where(T == 0, 1.0, bosons.thermal_variance(D_b))
    P = (O * (nu / scale)[..., None, :]) @ O.mT
    S = 2 * jnp.mean(fermions.mode_entropy(beta * e)) + jnp.mean(
        bosons.mode_entropy(D_b)
    )
    return _Reference(
        rho,
        F,
        P,
        nu * (scale + 1 / scale),
        jnp.where(T == 0, 0.0, S),
        jnp.min(jnp.abs(e)),
    )


def _contractions(ref, lam, model):
    t, omega, g = model
    I = jnp.eye(2, dtype=t.dtype)
    G, V = lang_firsov(omega * I, g * I, lam)
    kernel = _ifft(lam.mT @ ref.P @ lam)
    a = _local(kernel)
    dressed = t[..., None, None] * jnp.exp(kernel - (a[:, None] + a) / 2)
    # Model hopping is only between opposite sublattices.
    dressed *= 1 - I
    n = 2 * _local(ref.rho)
    D = 2 * (ref.F**2 - ref.rho**2)
    D = D.at[(0,) * t.ndim].add(jnp.diag(n))
    return G, _ifft(V), dressed, a, n, D


def observables(state: State, model: Model, T: float, mu: float) -> dict[str, Array]:
    """Per-site E (no zero point or −μN), S, f, Ω and A,B probes as in sublattice."""
    _, omega, g = model
    ref = _reference(state, omega, T)
    G, V, u, a, n, D = _contractions(ref, state.lam, model)
    S = ref.entropy
    # A sum over both real-space rows needs division by two for a site average.
    E = (
        jnp.sum(u * ref.rho)
        + jnp.sum(V * D) / 4
        - g**2 / omega * jnp.mean(n**2)
        + omega / 4 * jnp.mean(ref.xp - 2)
    )
    Delta = _local(V) * _local(ref.F)
    return {
        "energy": E,
        "entropy": S,
        "free_energy": E - T * S,
        "grand_potential": E - T * S - mu * n.mean(),
        "filling": n.mean() / 2,
        "density": n / 2,
        "rho_s": (n[0] - n[1]) / 4,
        "Delta_0": Delta.mean(),
        "Delta_pi": (Delta[0] - Delta[1]) / 2,
        "pair": jnp.exp(-2 * a) * _local(ref.F),
        "doublon": jnp.mean((n / 2) ** 2 + _local(ref.F) ** 2),
        "Delta_x": -2 * (G.reshape(-1, 2, 2)[0] @ n) / omega,
        "displacement": -2 * g * n / omega,
    }


def correction(
    state: State, model: Model, T: float, mu: float
) -> tuple[State, Array, Array]:
    """Undamped step, max raw Bloch field/λ-gradient residual and fermion gap."""
    step, residual, gap, _ = _update(state, model, T, mu)
    return step, residual, gap


def constrained_correction(
    state: State, model: Model, T: float, mu: float, target: float, *, coordinate: str
) -> tuple[State, Array]:
    """Return the preconditioned field step and scalar constraint for continuation.

    Solve simultaneously for the state and chemical potential μ. The static
    coordinate is 'filling' (per spin) or 'rho_s' (signed staggered density).
    Scale the scalar mismatch by 2√N relative to the O(N) field entries.
    Recheck raw stationarity with correction after the root search. Reuses
    the two local occupations from the same Bloch eigensolve as the step.
    """
    step, _, _, n = _update(state, model, T, mu)
    if coordinate == "filling":
        value = n.mean() / 2
    elif coordinate == "rho_s":
        value = (n[0] - n[1]) / 4
    else:
        raise ValueError("coordinate must be 'filling' or 'rho_s'")
    return step, 2 * model.hopping.size**0.5 * (target - value)


def _update(state, model, T, mu):
    _, omega, g = model
    ref = _reference(state, omega, T)
    G, V, u, _, n, D_real = _contractions(ref, state.lam, model)
    D = _fft(D_real)
    h = _fft(u - V * ref.rho) + jnp.diag(_local(V) / 2 - 2 * g**2 / omega * n - mu)
    Delta = _fft(V * ref.F)
    W = -2 * u * ref.rho
    L = jnp.diag(W.reshape(-1, 2, 2).sum(axis=(0, 2))) - _fft(W)
    lam = state.lam
    # ∂E/∂P = K_p/4, counting both directions of every bond.
    K_p = omega * jnp.eye(2, dtype=u.dtype) + 4 * lam @ L @ lam.mT
    grad = 2 * (ref.P @ lam @ L - G @ D)
    dh = _symmetric(h) - state.h
    dd = _symmetric(Delta) - state.Delta
    dk = _symmetric(K_p) - state.K_p
    residual = dynamics.max_abs((dh, dd, dk, grad))
    # Freeze P≈I only in the preconditioner; do not invert number-null modes.
    d, U = jnp.linalg.eigh(omega * D + L)
    support = d > jnp.finfo(d.dtype).eps ** 0.75 * omega
    inv = 0.5 / jnp.where(support, d, jnp.inf)
    step = -((grad @ U) * inv[..., None, :]) @ U.mT
    return State(dh, dd, dk, step), residual, ref.gap, n


@jax.jit
def _iterate(state, model, T, mu, mixing, tol, max_steps):
    return dynamics.fixed_point(correction, state, mixing, tol, max_steps, model, T, mu)


def solve(
    model: Model,
    T: float,
    mu: float,
    *,
    pairing=0.1,
    staggered=0.0,
    start: State | None = None,
    mixing: float = 0.6,
    tol: float | None = None,
    max_steps: int = 2000,
) -> tuple[State, int, float]:
    """Damped fixed point, not minimization. Return state, updates, raw residual.

    Use a zero pairing seed for the charge branch, zero staggered seed for
    homogeneous SC, or continue a Bloch state. A mixed saddle may require a
    root search on correction followed by solve(start=..., max_steps=0).
    """
    if tol is None:
        tol = 1e-10 if model.hopping.dtype == jnp.float64 else 1e-5
    if not (T >= 0 and 0 < mixing <= 1 and tol > 0 and max_steps >= 0):
        raise ValueError("Require T ≥ 0, mixing in (0,1], tol > 0 and max_steps ≥ 0.")
    if start is None:
        start = initial_state(model, mu, pairing=pairing, staggered=staggered)
    elif any(jnp.iscomplexobj(x) for x in jax.tree.leaves(start)):
        raise ValueError("Require real singlet fields.")
    state, steps, residual, gap = _iterate(start, model, T, mu, mixing, tol, max_steps)
    steps, residual, gap = jax.device_get((steps, residual, gap))
    if not residual <= tol:
        raise RuntimeError(
            f"Fixed point failed after {steps} steps: residual={residual:.3g}"
        )
    if T == 0 and gap <= tol:
        raise RuntimeError("Unresolved pure zero mode; seed a gapped branch.")
    return state, int(steps), float(residual)
