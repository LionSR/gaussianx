r"""Real-space Holstein stationary equations at given $\mu$ without spatial symmetry reduction.

Solves for real spin-balanced singlet states with Einstein phonons and a
momentum-generated Lang–Firsov polaron transformation (see `1707.05902`
Sec. V and `1912.11907` SM35–47). All site axes are flattened in C order,
fields are in energy units, and `x64` is recommended when comparing
competing branches.
"""

from ..._compat import replace
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ... import dynamics
from ..._state import VariationalState
from ...gaussian import bosons, fermions
from ...transformations import lang_firsov
from ._blocks import _function, _modes, _occupation, _symmetric, _variances
from ._displacement import _displacement_step
from .model import Model, _check_mu


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class State(VariationalState):
    r"""Reduced BdG and phonon generators, and $\lambda$ (phonon row, site column).

    In $(c_\uparrow, c_\downarrow^\dagger)$ order, the BdG matrix is
    $\begin{pmatrix} h & \Delta \\ \Delta & -h^{\mathsf{T}} \end{pmatrix}$.
    The harmonic blocks are $\omega_b I$ and $K_p$. The matrices `h`, `Delta`,
    and `K_p` are symmetric, whereas $\lambda$ is general.
    """

    h: Array
    Delta: Array
    K_p: Array
    lam: Array


class Reference(NamedTuple):
    r"""$\rho_{ij} = \langle c_{i\sigma}^\dagger c_{j\sigma}\rangle$, $F_{ij} = \langle c_{j\downarrow} c_{i\uparrow}\rangle$, $\Gamma_b$ blocks, and total entropy $S$."""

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


def initial_state(
    model: Model, mu: float | Array, *, pairing=0.1, staggered=0.0
) -> State:
    r"""Build an initial trial state seeded with onsite pairing $\Delta$ and staggered potential $-(-1)^i \text{staggered}$.

    These parameters initialize the trial generator without adding external
    source fields to the Hamiltonian. Both seeds may be scalars or flattened
    per-site arrays (for example, to seed domain configurations).
    """
    _check_mu(mu, model.hopping.size)
    hopping, omega_b, g = model
    t, parity = _lattice(hopping)
    I = jnp.eye(t.shape[0], dtype=t.dtype)
    h = t - jnp.diag(mu + 2 * g**2 / omega_b + staggered * parity)
    Delta = I * jnp.broadcast_to(pairing, (t.shape[0],))
    return State(h, Delta, omega_b * I, g / omega_b * I)


def reference(state: State, model: Model, T: float) -> Reference:
    """Gibbs covariance, or positive-energy projector at $T = 0$ (requires a gap)."""
    h, Delta, K_p = state.h, state.Delta, state.K_p
    beta = 1 / jnp.where(T == 0, 1.0, T)
    bdg = jnp.block([[h, Delta], [Delta, -h.T]])
    e, occupation = _function(_occupation, bdg, beta, T)
    k, (X, P) = _function(_variances, K_p, beta, model.omega_b, T)
    D_b = _modes(k, model.omega_b, beta, T)[2]
    # Only the upper rows of ⟨(c↑, c↓†)(c↑, c↓†)†⟩ are needed.
    z, x = jnp.split(occupation[: h.shape[0]], 2, axis=1)
    rho = (jnp.eye(h.shape[0]) - _symmetric(z)) / 2
    F = -_symmetric(x) / 2
    S = fermions.mode_entropy(beta * e).sum() + bosons.mode_entropy(D_b).sum()
    return Reference(rho, F, X, P, jnp.where(T == 0, 0.0, S), jnp.min(jnp.abs(e)))


def nambu_covariance(ref: Reference) -> Array:
    r"""Full spinful $\Gamma_f$ in blocked $(\downarrow, \uparrow, \downarrow^\dagger, \uparrow^\dagger)$ order."""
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


def _energy(ref, lam, model):
    r"""Total energy $E$ of the covariances and $\lambda$, without vacuum energy or sources."""
    _, omega_b, g = model
    _, V, dressed, _, n, D = _contractions(ref, lam, model)
    return (
        2 * jnp.sum(dressed * ref.rho)
        + jnp.sum(V * D) / 2
        - g**2 / omega_b * (n @ n)
        + omega_b / 4 * (jnp.trace(ref.X + ref.P) - 2 * n.size)
    )


def observables(
    state: State, model: Model, T: float, mu: float | Array
) -> dict[str, Array]:
    r"""Per-site thermodynamics, per-spin filling, and local order (flattened).

    $\mu$ may be scalar or a flattened local field. $E$ excludes vacuum energy
    and $-\sum_i \mu_i n_i$; $\Omega$ includes the latter. `Delta_0`, `Delta_pi`
    Fourier-analyze the onsite gap $V_{ii} F_{ii}$ (Fig. 3). `anomalous` is $F_{ii}$
    of the Gaussian factor and `pair` the physical $\langle c_{i\downarrow} c_{i\uparrow}\rangle$
    with the polaron factor.
    """
    _check_mu(mu, model.hopping.size)
    hopping, omega_b, g = model
    ref = reference(state, model, T)
    G, V, _, a, n, D = _contractions(ref, state.lam, model)
    _, parity = _lattice(hopping)
    E = _energy(ref, state.lam, model) / n.size
    S = ref.entropy / n.size
    Delta = jnp.diag(V) * jnp.diag(ref.F)
    return {
        "energy": E,
        "entropy": S,
        "free_energy": E - T * S,
        "grand_potential": E - T * S - jnp.mean(mu * n),
        "filling": n.mean() / 2,
        "density": n / 2,
        "rho_s": jnp.mean(parity * n) / 2,
        "Delta_0": Delta.mean(),
        "Delta_pi": jnp.mean(parity * Delta),
        "Delta_site": Delta,
        "anomalous": jnp.diag(ref.F),
        "pair": jnp.exp(-2 * a) * jnp.diag(ref.F),
        "doublon": jnp.mean(jnp.diag(D) + n**2 - n) / 2,
        "Delta_x": -2 * (G @ n) / omega_b,
        "displacement": -2 * g * n / omega_b,
    }


def _fields(ref, lam, model, mu):
    r"""Derivatives of $E - \mu N_e$ ($\tfrac{1}{2}\partial_\rho$, $\tfrac{1}{2}\partial_F$, $4\partial_P$, $\partial_\lambda$) and the $\lambda$ preconditioner metric."""
    _check_mu(mu, model.hopping.size)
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


def _update(state, model, T, mu):
    """Undamped step, raw max residual, smallest $|E|$ and mean filling per spin."""
    ref = reference(state, model, T)
    fields, metric = _fields(ref, state.lam, model, mu)
    diff = State(
        fields.h - state.h,
        fields.Delta - state.Delta,
        fields.K_p - state.K_p,
        fields.lam,
    )
    step = replace(diff, lam=_displacement_step(fields.lam, metric, model.omega_b))
    return step, dynamics.max_abs(diff), ref.min_abs_energy, jnp.diag(ref.rho).mean()


def correction(
    state: State, model: Model, T: float, mu: float | Array
) -> tuple[State, Array, Array]:
    r"""Undamped update, raw max residual, and smallest absolute fermion energy.

    Use the first output for mixing or a root search. Check the second
    independently: the $\lambda$ preconditioner can discard unsupported directions.
    """
    return _update(state, model, T, mu)[:3]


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
    r"""Solve the stationary equations by damped fixed-point iteration.

    Compare free energies across branches to select the global minimum. Supply
    scalar or per-site seeds, or a full `start` state for continuation. Returns
    `(state, steps, residual)` where `residual` is the maximum field and
    $\lambda$-gradient residual.
    """
    if tol is None:
        tol = 1e-10 if model.hopping.dtype == jnp.float64 else 1e-5
    if not (T >= 0 and 0 < mixing <= 1 and tol > 0):
        raise ValueError("Require T ≥ 0, mixing in (0,1] and tol > 0.")
    if start is None:
        start = initial_state(model, mu, pairing=pairing, staggered=staggered)
    state, steps, residual, gap = _iterate(start, model, T, mu, mixing, tol, max_steps)
    steps, residual, gap = jax.device_get((steps, residual, gap))
    if not residual <= tol:
        raise RuntimeError(
            f"Fixed point failed after {steps} steps: residual={residual:.3g}"
        )
    if T == 0 and gap <= tol:
        raise RuntimeError("Unresolved pure zero mode; seed a gapped branch.")
    return state, int(steps), float(residual)


@jax.jit
def _iterate_at_filling(x, model, T, filling, mixing, gain, tol, filling_atol, steps):
    def update(x):
        state, mu = x
        step, raw, _, achieved = _update(state, model, T, mu)
        miss = filling - achieved
        error = jnp.maximum(raw / tol, jnp.abs(miss) / filling_atol)
        return (step, gain / mixing * miss), error, (raw, achieved)

    return dynamics.fixed_point(update, x, mixing, 1.0, steps)


def solve_at_filling(
    model: Model,
    T: float,
    filling: float,
    start: State,
    mu: float,
    *,
    mixing: float = 0.5,
    gain: float = 0.5,
    tol: float = 1e-10,
    filling_atol: float = 1e-11,
    max_steps: int = 20000,
) -> tuple[State, float, int, float]:
    r"""Solve the stationary equations at a prescribed mean filling per spin by damped fixed-point iteration.

    Each iteration also shifts the uniform chemical potential by `gain` times the
    filling error, allowing domain configurations to settle where a fixed-$\mu$
    iteration would convert the entire lattice to one phase. The chemical
    potential $\mu$ remains spatially uniform with no local source applied, and
    `start` and `mu` serve as initial guesses. Returns `(state, mu, steps, residual)`
    using the raw residual of `correction` at the converged $\mu$.

    Convergence requires `residual <= tol` and a filling error within
    `filling_atol`. Compare free energies across different initial seeds to
    select the lowest-free-energy branch.
    """
    if not (T >= 0 and 0 < mixing <= 1 and gain > 0 and 0 < filling < 1):
        raise ValueError("Require T ≥ 0, mixing in (0,1], gain > 0, 0 < filling < 1.")
    (state, mu), steps, _, (residual, achieved) = _iterate_at_filling(
        (start, jnp.asarray(mu, start.h.dtype)),
        model,
        T,
        filling,
        mixing,
        gain,
        tol,
        filling_atol,
        max_steps,
    )
    steps, residual, achieved, mu = (
        v.item() for v in jax.device_get((steps, residual, achieved, mu))
    )
    if not (residual <= tol and abs(achieved - filling) <= filling_atol):
        raise RuntimeError(
            f"No fixed point after {steps} steps: residual={residual:.3g}, "
            f"filling={achieved:.17g}, μ={mu:.17g}"
        )
    return state, mu, steps, residual
