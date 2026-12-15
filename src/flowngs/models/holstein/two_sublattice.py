"""Checkerboard Holstein stationary points at physical μ (1912.11907, ansatz ii).

Real, inversion-even, spin-balanced singlet only; no complex phases or currents.
Periodic even axes. Keep all separations, two independent onsite densities and
pair fields, and a generally nonsymmetric λ. See sublattice for dense equations.
Cost O(N log N) per step, O(N) storage. Use x64 to compare grand potentials.
"""

from copy import replace
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ... import dynamics
from ..._state import VariationalState
from ...gaussian import bosons, fermions
from ...transformations import lang_firsov
from ._displacement import _displacement_step
from .model import Model, _check_mu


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


def initial_state(
    model: Model, mu: float | Array, *, pairing=0.1, staggered=0.0
) -> State:
    """Seed onsite pairing (scalar or A,B) and a potential (−b,+b), not sources."""
    _check_mu(mu, 2)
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


def _bdg(state):
    h, d = state.h, state.Delta
    return jnp.block([[h, d], [d, -h]])


def _densities(rows):
    z, x = jnp.split(rows, 2, axis=-1)
    rho = _ifft((jnp.eye(2, dtype=z.dtype) - _symmetric(z)) / 2)
    return rho, _ifft(-_symmetric(x) / 2)


def _fermion(e, beta):
    return jnp.tanh(beta * e / 2)


def _phonon(k, beta, omega):
    scale = jnp.sqrt(k / omega)
    return bosons.thermal_variance(beta * omega * scale) / scale


def _modes(K_p, omega, T):
    k, O = jnp.linalg.eigh(K_p)
    scale = jnp.sqrt(k / omega)
    D_b = 1 / jnp.where(T == 0, 1.0, T) * omega * scale
    return O, scale, jnp.where(T == 0, 1.0, bosons.thermal_variance(D_b)), D_b


def _spectral(O, values):
    return (O * values[..., None, :]) @ O.mT


def _reference(state, omega, T):
    e, U = jnp.linalg.eigh(_bdg(state))
    beta = 1 / jnp.where(T == 0, 1.0, T)
    r = jnp.where(T == 0, jnp.sign(e), _fermion(e, beta))
    rho, F = _densities((U[..., :2, :] * r[..., None, :]) @ U.mT)
    O, scale, nu, D_b = _modes(state.K_p, omega, T)
    S = 2 * jnp.mean(fermions.mode_entropy(beta * e)) + jnp.mean(
        bosons.mode_entropy(D_b)
    )
    return _Reference(
        rho,
        F,
        _spectral(O, nu / scale),
        nu * (scale + 1 / scale),
        jnp.where(T == 0, 0.0, S),
        jnp.min(jnp.abs(e)),
    )


def phonon_variances(state: State, model: Model, T: float) -> tuple[Array, Array]:
    """Bloch blocks of the reference phonon variances X = Γ_xx and P = Γ_pp.

    These belong to the Gaussian factor before the polaron transformation,
    with vacuum value one and vanishing position–momentum block. Unfold
    either with zone.
    """
    O, scale, nu, _ = _modes(state.K_p, model.omega_b, T)
    return _spectral(O, nu * scale), _spectral(O, nu / scale)


def zone(blocks: Array) -> tuple[Array, Array]:
    """Unfold A,B Bloch blocks into A(k,k) and A(k,k+Q) on the full zone.

    For a real-space matrix A_ij with the two-site translation symmetry,
    A(k,k') = Σ_ij exp(−ik·i) A_ij exp(ik'·j)/N vanishes unless k' = k or
    k + Q, Q = (π,...,π). Both parts are returned in FFT order with the
    lattice shape, e.g. zone(state.Delta)[0] is the pair field Δ_k and
    zone(state.h)[1] the staggered potential. The second part vanishes for
    every k exactly when A is invariant under one-site translations.
    """
    one = jnp.ones(2, dtype=blocks.dtype)
    sign = jnp.array([1, -1], dtype=blocks.dtype)
    shifts = tuple(n // 2 for n in blocks.shape[1:-2])
    axes = tuple(range(1, blocks.ndim - 2))

    def unfold(left, right):
        # A(k+Q) = σ_z A(k) σ_z supplies the other half of the zone.
        first, other = (
            jnp.einsum("a,...ab,b->...", s * left, blocks, s * right) / 2
            for s in (one, sign)
        )
        return jnp.concatenate((first, jnp.roll(other, shifts, axes)))

    return unfold(one, one), unfold(one, sign)


def _contractions(rho, F, P, lam, model):
    t, omega, g = model
    I = jnp.eye(2, dtype=t.dtype)
    G, V = lang_firsov(omega * I, g * I, lam)
    kernel = _ifft(lam.mT @ P @ lam)
    a = _local(kernel)
    dressed = t[..., None, None] * jnp.exp(kernel - (a[:, None] + a) / 2)
    # Model hopping is only between opposite sublattices.
    dressed *= 1 - I
    n = 2 * _local(rho)
    D = 2 * (F**2 - rho**2)
    D = D.at[(0,) * t.ndim].add(jnp.diag(n))
    return G, _ifft(V), dressed, a, n, D


def observables(
    state: State, model: Model, T: float, mu: float | Array
) -> dict[str, Array]:
    """Per-site E (no zero point or sources), S, f, Ω and A,B probes.

    Give a scalar μ or two local chemical potentials (μ+b, μ−b). The
    latter couples a physical staggered field −b to the A−B density:
    Ω = f − 2μ filling − 2b rho_s. The initial staggered seed is not b.
    """
    _check_mu(mu, 2)
    _, omega, g = model
    ref = _reference(state, omega, T)
    G, V, u, a, n, D = _contractions(ref.rho, ref.F, ref.P, state.lam, model)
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
        "grand_potential": E - T * S - jnp.mean(mu * n),
        "filling": n.mean() / 2,
        "density": n / 2,
        "rho_s": (n[0] - n[1]) / 4,
        "Delta_0": Delta.mean(),
        "Delta_pi": (Delta[0] - Delta[1]) / 2,
        "gap": Delta,
        "pair": jnp.exp(-2 * a) * _local(ref.F),
        "doublon": jnp.mean((n / 2) ** 2 + _local(ref.F) ** 2),
        "Delta_x": -2 * (G.reshape(-1, 2, 2)[0] @ n) / omega,
        "displacement": -2 * g * n / omega,
    }


def correction(
    state: State, model: Model, T: float, mu: float | Array
) -> tuple[State, Array, Array]:
    """Undamped step, max raw Bloch field/λ-gradient residual and fermion gap."""
    step, residual, gap, _ = _update(state, model, T, mu)
    return step, residual, gap


def constrained_correction(
    state: State,
    model: Model,
    T: float,
    mu: float | Array,
    target: float | Array,
    *,
    coordinate: str,
) -> tuple[State, Array]:
    """Return the preconditioned field step and scalar constraint for continuation.

    Solve simultaneously for the state and chemical potential μ. The static
    coordinate is 'filling' (per spin) or 'rho_s' (signed staggered density).
    For 'density', use length-two μ and targets (ν_A, ν_B) per spin.
    This fixes both the mean filling and the signed order.
    Scale the scalar mismatch by 2√N relative to the O(N) field entries.
    Recheck raw stationarity with correction after the root search. Reuses
    the two local occupations from the same Bloch eigensolve as the step.
    """
    step, _, _, n = _update(state, model, T, mu)
    return step, _constraint(n, model, target, coordinate, mu)


def fixed_fields(state, model, T, mu):
    """Preconditioned field step only, for a root search at fixed μ."""
    return correction(state, model, T, mu)[0]


def at_filling(x, model, T, nu):
    """Joint root in (state, μ) at fixed filling ν per spin."""
    state, mu = x
    return constrained_correction(state, model, T, mu, nu, coordinate="filling")


def at_charge_order(x, model, T, rho_s):
    """Joint root in (state, μ) at fixed signed staggered density."""
    state, mu = x
    return constrained_correction(state, model, T, mu, rho_s, coordinate="rho_s")


def at_density(x, model, T, density):
    """Joint root in (state, (μ_A, μ_B)) at two per-spin densities."""
    state, mu = x
    return constrained_correction(state, model, T, mu, density, coordinate="density")


def support(state: State, model: Model, T: float, mu: float | Array):
    """Minimum eigenvalues of ωD + L and K_p for implicit response checks."""
    ref = _reference(state, model.omega_b, T)
    _, A, _ = _fields(state, model, mu, ref.rho, ref.F, ref.P)
    return jnp.linalg.eigvalsh(A).min(), jnp.linalg.eigvalsh(state.K_p).min()


def _constraint(n, model, target, coordinate, mu):
    if coordinate == "filling":
        value = n.mean() / 2
    elif coordinate == "rho_s":
        value = (n[0] - n[1]) / 4
    elif coordinate == "density":
        if jnp.shape(mu) != (2,) or jnp.shape(target) != (2,):
            raise ValueError("Density constraints require two sources and two targets.")
        value = n / 2
    else:
        raise ValueError("coordinate must be 'filling', 'rho_s' or 'density'")
    return 2 * model.hopping.size**0.5 * (target - value)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _thermal(f, A, *params):
    """Scalar thermal function of a real symmetric block, first order only."""
    e, U = jnp.linalg.eigh(A)
    return (U * f(e, *params)[..., None, :]) @ U.mT


@_thermal.defjvp
def _thermal_jvp(f, primals, tangents):
    A, *params = primals
    dA, *dparams = tangents
    e, U = jnp.linalg.eigh(A)
    y, dy = jax.jvp(lambda *p: f(e, *p), tuple(params), tuple(dparams))
    # Fréchet derivative in the eigenbasis. The midpoint limit has O(gap²)
    # error; switch where subtractive cancellation costs as much accuracy.
    a, b = e[..., :, None], e[..., None, :]
    scale = jnp.maximum(jnp.abs(a), jnp.abs(b))
    near = jnp.abs(a - b) <= jnp.finfo(e.dtype).eps ** (1 / 3) * scale
    mid = (a + b) / 2
    _, limit = jax.jvp(lambda x: f(x, *params), (mid,), (jnp.ones_like(mid),))
    quotient = (y[..., :, None] - y[..., None, :]) / jnp.where(near, 1, a - b)
    dY = jnp.where(near, limit, quotient) * (U.mT @ _symmetric(dA) @ U)
    return (U * y[..., None, :]) @ U.mT, (U @ dY + U * dy[..., None, :]) @ U.mT


def constrained_residual(
    state: State,
    model: Model,
    T: float,
    mu: float | Array,
    target: float | Array,
    *,
    coordinate: str,
) -> tuple[State, Array]:
    """Differentiable physical equations for positive-T branch response.

    Like constrained_correction, but use −∂E/∂λ in units of ω, not the
    support preconditioner. Assumes K_p > 0, full support of ωD + L and
    an isolated regular constrained root. No derivative through a support
    change, root search, gap diagnostic or branch selection is implied.
    T ≤ 0 returns nonfinite residuals; use correction for primal solves.
    """
    omega = model.omega_b
    beta = 1 / jnp.where(T > 0, T, jnp.nan)
    X = _thermal(_fermion, _bdg(state), beta)
    P = _thermal(_phonon, state.K_p, beta, omega)
    rho, F = _densities(X[..., :2, :])
    raw, _, n = _fields(state, model, mu, rho, F, P)
    fields = replace(raw, lam=-raw.lam / omega)
    return fields, _constraint(n, model, target, coordinate, mu)


def density_stiffness(
    state: State, model: Model, T: float, mu: Array, density: Array, **options
):
    """Return ∂(μ,b)/∂(ν,r), two relative linear residuals and success flags.

    Pass the two-element local sources (μ+b,μ−b) and per-spin densities
    (ν+r,ν−r) at a verified stationary point. The returned matrix is half
    the Hessian of the constrained free energy per site. It is not explicitly
    symmetrized. Check both flags, the response domain in constrained_residual
    and the reciprocity of the off-diagonal entries before physical use.

    Scale the two local sources by √N: their onsite potential appears on
    every momentum block, whereas a single field coordinate appears on one.
    No perturbation of the physical equations or rank truncation is involved.
    Options go to response.implicit_jvp. Keep restart static under JIT.
    """
    from ...observable.response import implicit_jvp

    scale = model.hopping.size**0.5
    directions = jnp.array([[1.0, 1.0], [1.0, -1.0]], dtype=state.h.dtype)

    def equations(x, target):
        y, u = x
        return constrained_residual(
            y, model, T, u / scale, target, coordinate="density"
        )

    def tangent(direction):
        (_, du), error, ok = implicit_jvp(
            equations, (state, scale * mu), density, direction, **options
        )
        return (directions @ du) / (2 * scale), error, ok

    columns, errors, success = jax.lax.map(tangent, directions)
    return columns.T, errors, success


def _fields(state, model, mu, rho, F, P):
    _check_mu(mu, 2)
    _, omega, g = model
    G, V, u, _, n, D_real = _contractions(rho, F, P, state.lam, model)
    D = _fft(D_real)
    h = _fft(u - V * rho) + jnp.diag(_local(V) / 2 - 2 * g**2 / omega * n - mu)
    Delta = _fft(V * F)
    W = -2 * u * rho
    L = jnp.diag(W.reshape(-1, 2, 2).sum(axis=(0, 2))) - _fft(W)
    lam = state.lam
    # ∂E/∂P = K_p/4, counting both directions of every bond.
    K_p = omega * jnp.eye(2, dtype=u.dtype) + 4 * lam @ L @ lam.mT
    grad = 2 * (P @ lam @ L - G @ D)
    dh = _symmetric(h) - state.h
    dd = _symmetric(Delta) - state.Delta
    dk = _symmetric(K_p) - state.K_p
    return State(dh, dd, dk, grad), omega * D + L, n


def _update(state, model, T, mu):
    _, omega, _ = model
    ref = _reference(state, omega, T)
    raw, A, n = _fields(state, model, mu, ref.rho, ref.F, ref.P)
    residual = dynamics.max_abs(raw)
    step = _displacement_step(raw.lam, A, omega)
    return replace(raw, lam=step), residual, ref.gap, n


@jax.jit
def _iterate(state, model, T, mu, mixing, tol, max_steps):
    return dynamics.fixed_point(correction, state, mixing, tol, max_steps, model, T, mu)


def solve(
    model: Model,
    T: float,
    mu: float | Array,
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
