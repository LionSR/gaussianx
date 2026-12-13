"""Small real-space Holstein fixed points at given μ, with no spatial projection.

Real spin-balanced singlet, Einstein phonons and momentum-generated polaron.
See 1707.05902 Sec. V and 1912.11907 SM35–47. All site axes are flattened
in C order. Fields have energy units. Use x64 for competing branches.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from . import bosons, fermions
from .holstein import Model
from .transformations import lang_firsov


class State(NamedTuple):
    """Reduced BdG and phonon generators, and λ (phonon row, site column).

    In (c↑, c↓†) order the BdG matrix is [[h, Δ], [Δ, −hᵀ]]. The
    harmonic blocks are ω_b I and K_p. Only λ need not be symmetric.
    """

    h: Array
    Delta: Array
    K_p: Array
    lam: Array


class Reference(NamedTuple):
    """ρ_ij=⟨c†_iσ c_jσ⟩, F_ij=⟨c_j↓ c_i↑⟩, Γ_b blocks and total S."""

    rho: Array
    F: Array
    X: Array
    P: Array
    entropy: Array
    min_abs_energy: Array


def _lattice(hopping):
    coords = jnp.indices(hopping.shape).reshape(hopping.ndim, -1)
    t = hopping[tuple(coords[:, :, None] - coords[:, None, :])]
    return t, 1 - 2 * (coords.sum(axis=0) % 2)


def initial_state(model: Model, mu: float, *, pairing=0.1, staggered=0.0) -> State:
    """Seed onsite Δ and a staggered potential −(−1)^i staggered, not sources."""
    hopping, omega_b, g = model
    t, parity = _lattice(hopping)
    I = jnp.eye(t.shape[0], dtype=t.dtype)
    h = t - jnp.diag(mu + 2 * g**2 / omega_b + staggered * parity)
    Delta = I * jnp.broadcast_to(pairing, (t.shape[0],))
    return State(h, Delta, omega_b * I, g / omega_b * I)


def _symmetric(a):
    return (a + a.T) / 2


def reference(state: State, model: Model, T: float) -> Reference:
    """Gibbs covariance, or positive-energy projector at T=0 (requires a gap)."""
    h, Delta, K_p, _ = state
    e, U = jnp.linalg.eigh(jnp.block([[h, Delta], [Delta, -h.T]]))
    k, O = jnp.linalg.eigh(K_p)
    scale = jnp.sqrt(k / model.omega_b)
    beta = 1 / jnp.where(T == 0, 1.0, T)
    D_b = beta * model.omega_b * scale
    nu = jnp.where(T == 0, 1.0, bosons.thermal_variance(D_b))
    X = (O * (nu * scale)) @ O.T
    P = (O * (nu / scale)) @ O.T
    # Center the sigmoid; only upper rows of ⟨(c↑, c↓†)(c↑, c↓†)†⟩ needed.
    r = jnp.where(T == 0, jnp.sign(e), jnp.tanh(beta * e / 2))
    z, x = jnp.split((U[: h.shape[0]] * r) @ U.T, 2, axis=1)
    rho = (jnp.eye(h.shape[0]) - _symmetric(z)) / 2
    F = -_symmetric(x) / 2
    S = fermions.mode_entropy(beta * e).sum() + bosons.mode_entropy(D_b).sum()
    return Reference(rho, F, X, P, jnp.where(T == 0, 0.0, S), jnp.min(jnp.abs(e)))


def nambu_covariance(ref: Reference) -> Array:
    """Full spinful Γ_f in blocked (down, up, down†, up†) order."""
    rho, F = ref.rho, ref.F
    zero = jnp.zeros_like(rho)
    holes = jnp.eye(rho.shape[0]) - rho
    return jnp.block(
        [
            [holes, zero, zero, F],
            [zero, holes, -F, zero],
            [zero, -F, rho, zero],
            [F, zero, zero, rho],
        ]
    )


def _contractions(ref, lam, model):
    hopping, omega_b, g = model
    t, _ = _lattice(hopping)
    I = jnp.eye(t.shape[0], dtype=t.dtype)
    G, V = lang_firsov(omega_b * I, g * I, lam)
    kernel = lam.T @ ref.P @ lam
    a = jnp.diag(kernel)
    dressed = t * jnp.exp(kernel - (a[:, None] + a) / 2)
    n = 2 * jnp.diag(ref.rho)
    D = jnp.diag(n) + 2 * (ref.F**2 - ref.rho**2)
    return G, V, dressed, a, n, D


def observables(state: State, model: Model, T: float, mu: float) -> dict[str, Array]:
    """Per-site thermodynamics, per-spin filling, and local order (flattened).

    E excludes vacuum energy and −μN_e. Delta_0, Delta_pi Fourier analyze
    onsite V_ii F_ii (Fig. 3), not the physically dressed pair expectation.
    """
    hopping, omega_b, g = model
    ref = reference(state, model, T)
    G, V, dressed, a, n, D = _contractions(ref, state.lam, model)
    _, parity = _lattice(hopping)
    E = (
        2 * jnp.sum(dressed * ref.rho)
        + jnp.sum(V * D) / 2
        - g**2 / omega_b * (n @ n)
        + omega_b / 4 * (jnp.trace(ref.X + ref.P) - 2 * n.size)
    ) / n.size
    S = ref.entropy / n.size
    Delta = jnp.diag(V) * jnp.diag(ref.F)
    return {
        "energy": E,
        "entropy": S,
        "free_energy": E - T * S,
        "grand_potential": E - T * S - mu * n.mean(),
        "filling": n.mean() / 2,
        "density": n / 2,
        "rho_s": jnp.mean(parity * n) / 2,
        "Delta_0": Delta.mean(),
        "Delta_pi": jnp.mean(parity * Delta),
        "pair": jnp.exp(-2 * a) * jnp.diag(ref.F),
        "doublon": jnp.mean(jnp.diag(D) + n**2 - n) / 2,
        "Delta_x": -2 * (G @ n) / omega_b,
        "displacement": -2 * g * n / omega_b,
    }


def _fields(ref, lam, model, mu):
    """Derivatives of total E−μN_e w.r.t. ρ, F, P and λ; also preconditioner."""
    omega_b, g = model.omega_b, model.g
    G, V, dressed, _, n, D = _contractions(ref, lam, model)
    h = dressed - V * ref.rho + jnp.diag(jnp.diag(V) / 2 - 2 * g**2 / omega_b * n - mu)
    Delta = V * ref.F
    weights = -2 * dressed * ref.rho
    L = jnp.diag(weights.sum(axis=1)) - weights
    K_p = omega_b * jnp.eye(n.size) + 4 * lam @ L @ lam.T
    grad_lam = 2 * (ref.P @ lam @ L - G @ D)
    return State(
        _symmetric(h), _symmetric(Delta), _symmetric(K_p), grad_lam
    ), omega_b * D + L


def correction(
    state: State, model: Model, T: float, mu: float
) -> tuple[State, Array, Array]:
    """Undamped update, raw max residual and smallest absolute fermion energy.

    Use the first output for mixing or a root search. Check the second
    independently: the λ preconditioner can discard unsupported directions.
    """
    ref = reference(state, model, T)
    fields, metric = _fields(ref, state.lam, model, mu)
    # Precondition λ at frozen dressed hopping and P≈I. Keep number-null
    # directions unchanged; always test the *unpreconditioned* gradient.
    d, U = jnp.linalg.eigh(metric)
    support = d > jnp.finfo(d.dtype).eps ** 0.75 * model.omega_b
    inv = 0.5 / jnp.where(support, d, jnp.inf)
    diff = jax.tree.map(jnp.subtract, fields, state)._replace(lam=fields.lam)
    residual = jnp.max(jnp.stack([jnp.max(jnp.abs(a)) for a in diff]))
    step = diff._replace(lam=-((fields.lam @ U) * inv) @ U.T)
    return step, residual, ref.min_abs_energy


@jax.jit
def _iterate(state, model, T, mu, mixing, tol, max_steps):
    def running(carry):
        _, i, _, residual, _ = carry
        return (i < max_steps) & (residual > tol)

    def advance(carry):
        state, i, step, _, _ = carry
        state = jax.tree.map(lambda a, b: a + mixing * b, state, step)
        return state, i + 1, *correction(state, model, T, mu)

    return jax.lax.while_loop(
        running, advance, (state, 0, *correction(state, model, T, mu))
    )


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
    """Damped fixed point, not imaginary time or guaranteed minimization.

    Supply scalar or per-site seeds, or a full generator for continuation.
    Return state, updates and maximum field/λ-gradient residual.
    """
    if tol is None:
        tol = 1e-10 if model.hopping.dtype == jnp.float64 else 1e-5
    if not (T >= 0 and 0 < mixing <= 1 and tol > 0):
        raise ValueError("Require T ≥ 0, mixing in (0,1] and tol > 0.")
    if start is None:
        start = initial_state(model, mu, pairing=pairing, staggered=staggered)
    state, steps, _, residual, gap = _iterate(
        start, model, T, mu, mixing, tol, max_steps
    )
    if not float(residual) <= tol:
        raise RuntimeError(
            f"Fixed point failed after {steps} steps: residual={float(residual):.3g}"
        )
    if T == 0 and float(gap) <= tol:
        raise RuntimeError("Unresolved pure zero mode; seed a gapped branch.")
    return state, int(steps), float(residual)
