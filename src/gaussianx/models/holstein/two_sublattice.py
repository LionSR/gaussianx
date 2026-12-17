r"""Checkerboard Holstein stationary points at physical $\mu$ (`1912.11907`, ansatz ii).

Solves for real, inversion-even, spin-balanced singlet states on periodic
lattices with even axis lengths, retaining all site separations, two
independent onsite densities and pair fields, and a general (possibly
nonsymmetric) $\lambda$. See `sublattice` for the dense real-space
equations. Each step costs $O(N \log N)$ time and $O(N)$ memory; use `x64`
when comparing grand potentials.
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
    r"""Bloch generators in energy units; $\lambda$ has phonon rows and electron columns.

    Shape `(L0 // 2, L1, ..., 2, 2)`, trailing indices $A$ (even), $B$ (odd).
    The Bloch phases include the basis sites. `h`, `Delta`, and `K_p` are symmetric.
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


def initial_state(
    model: Model, mu: float | Array, *, pairing=0.1, staggered=0.0
) -> State:
    r"""Build an initial trial state seeded with onsite pairing (scalar or $(A, B)$) and staggered potential $(-b, +b)$ without adding external source fields."""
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


def _beta(T):
    return 1 / jnp.where(T == 0, 1.0, T)


def _reference(state, omega, T):
    # Matrix functions, not eigenvectors, enter the equations: their
    # derivatives exist at degenerate levels and at T = 0 across a gap.
    beta = _beta(T)
    e, occupation = _function(_occupation, _bdg(state), beta, T)
    rho, F = _densities(occupation[..., :2, :])
    k, (_, P) = _function(_variances, state.K_p, beta, omega, T)
    scale, nu, D_b = _modes(k, omega, beta, T)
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


def phonon_variances(state: State, model: Model, T: float) -> tuple[Array, Array]:
    r"""Bloch blocks of the reference phonon variances $X = \Gamma_{xx}$ and $P = \Gamma_{pp}$.

    These belong to the Gaussian factor before the polaron transformation,
    with vacuum value one and vanishing position–momentum block. Unfold
    either with `zone`.
    """
    return _function(_variances, state.K_p, _beta(T), model.omega_b, T)[1]


def zone(blocks: Array) -> tuple[Array, Array]:
    r"""Unfold $(A, B)$ Bloch blocks into $A(\mathbf{k}, \mathbf{k})$ and $A(\mathbf{k}, \mathbf{k} + \mathbf{Q})$ on the full zone.

    For a real-space matrix $A_{ij}$ with two-site translation symmetry,
    $A(\mathbf{k}, \mathbf{k}') = N^{-1} \sum_{ij} e^{-i\mathbf{k}\cdot\mathbf{r}_i} A_{ij} e^{i\mathbf{k}'\cdot\mathbf{r}_j}$
    vanishes unless $\mathbf{k}' = \mathbf{k}$ or $\mathbf{k} + \mathbf{Q}$, with $\mathbf{Q} = (\pi, \dots, \pi)$.
    Both parts are returned in FFT order with the lattice shape, e.g.
    `zone(state.Delta)[0]` is the pair field $\Delta_{\mathbf{k}}$ and
    `zone(state.h)[1]` the staggered potential. The second part vanishes for
    every $\mathbf{k}$ exactly when $A$ is invariant under one-site translations.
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
    r"""Per-site energy $E$ (excluding zero-point and source terms), entropy $S$, free energy $f$, grand potential $\Omega$, and $(A, B)$ order probes.

    Accepts a scalar $\mu$ or two sublattice chemical potentials
    $(\mu + b, \mu - b)$. The sublattice form couples a physical staggered field
    $-b$ to the $A - B$ density so that $\Omega = f - 2\mu\nu - 2b\rho_s$
    (distinct from the `staggered` trial-state seed passed to `initial_state`).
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
        "Delta_site": Delta,
        "anomalous": _local(ref.F),
        "pair": jnp.exp(-2 * a) * _local(ref.F),
        "doublon": jnp.mean((n / 2) ** 2 + _local(ref.F) ** 2),
        "Delta_x": -2 * (G.reshape(-1, 2, 2)[0] @ n) / omega,
        "displacement": -2 * g * n / omega,
    }


def correction(
    state: State, model: Model, T: float, mu: float | Array
) -> tuple[State, Array, Array]:
    r"""Undamped step, max raw Bloch field / $\lambda$-gradient residual, and fermion gap."""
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
    r"""Return the preconditioned field step and scalar constraint for branch continuation.

    Jointly constrains the state and chemical potential $\mu$. The static
    `coordinate` may be `'filling'` (per spin), `'rho_s'` (signed staggered
    density), or `'density'` (requiring a length-two $\mu$ and per-spin targets
    $(\nu_A, \nu_B)$, which fixes both mean filling and signed charge order).
    The scalar mismatch is scaled by $2\sqrt{N}$ relative to the $O(N)$ field
    entries and reuses the local occupations from the same Bloch eigensolve.
    Verify raw stationarity with `correction` after the root search.
    """
    step, _, _, n = _update(state, model, T, mu)
    return step, _constraint(n, model, target, coordinate, mu)


def fixed_fields(state, model, T, mu):
    r"""Preconditioned field step only, for a root search at fixed $\mu$."""
    return correction(state, model, T, mu)[0]


def at_filling(x, model, T, nu):
    r"""Joint root in `(state, mu)` at fixed filling $\nu$ per spin."""
    state, mu = x
    return constrained_correction(state, model, T, mu, nu, coordinate="filling")


def at_charge_order(x, model, T, rho_s):
    r"""Joint root in `(state, mu)` at fixed signed staggered density $\rho_s$."""
    state, mu = x
    return constrained_correction(state, model, T, mu, rho_s, coordinate="rho_s")


def at_density(x, model, T, density):
    r"""Joint root in `(state, (mu_A, mu_B))` at two per-spin densities $(\nu_A, \nu_B)$."""
    state, mu = x
    return constrained_correction(state, model, T, mu, density, coordinate="density")


def support(state: State, model: Model, T: float, mu: float | Array):
    r"""Minimum eigenvalues of $\omega_b D + L$ and $K_p$ for implicit response checks."""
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


def constrained_residual(
    state: State,
    model: Model,
    T: float,
    mu: float | Array,
    target: float | Array,
    *,
    coordinate: str,
) -> tuple[State, Array]:
    r"""Differentiable physical stationary equations for positive-$T$ branch response.

    Evaluates the same constrained equations as `constrained_correction`, using
    the unpreconditioned gradient $-\partial E / \partial \lambda$ in units of
    $\omega_b$ in place of the support preconditioner. Assumes $K_p > 0$, full
    support of $\omega_b D + L$, and an isolated regular constrained root;
    derivatives apply locally along that branch without differentiating through
    support changes, root finding, gap diagnostics, or branch selection. Returns
    nonfinite residuals for $T \le 0$ (use `correction` for primal solves).
    """
    omega = model.omega_b
    beta = 1 / jnp.where(T > 0, T, jnp.nan)
    X = _function(_fermion, _bdg(state), beta)[1]
    P = _function(_phonon, state.K_p, beta, omega)[1]
    rho, F = _densities(X[..., :2, :])
    raw, _, n = _fields(state, model, mu, rho, F, P)
    fields = replace(raw, lam=-raw.lam / omega)
    return fields, _constraint(n, model, target, coordinate, mu)


def density_stiffness(
    state: State, model: Model, T: float, mu: Array, density: Array, **options
):
    r"""Return $\partial(\mu, b)/\partial(\nu, r)$, two relative linear residuals, and success flags.

    Accepts the two-element local sources $(\mu + b, \mu - b)$ and per-spin
    densities $(\nu + r, \nu - r)$ at a verified stationary point. The returned
    $2 \times 2$ matrix equals half the Hessian of the constrained free energy
    per site without explicit symmetrization; check both convergence flags, the
    validity assumptions of `constrained_residual`, and off-diagonal reciprocity
    before physical interpretation.

    Internally scales the two local sources by $\sqrt{N}$ to balance their
    appearance across all momentum blocks against single-block field coordinates,
    without perturbing the physical equations or truncating rank. Additional
    keyword options are forwarded to `response.implicit_jvp` (keep `restart`
    static under JIT).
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
    """Solve the stationary equations by damped fixed-point iteration.

    Compare free energies across branches to select the global minimum. Returns
    `(state, steps, residual)`. Use `pairing=0` for the charge branch,
    `staggered=0` for homogeneous SC, or supply `start` to continue an existing
    Bloch state. Reaching a mixed saddle point may require a root search on
    `correction` followed by `solve(start=..., max_steps=0)`.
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
