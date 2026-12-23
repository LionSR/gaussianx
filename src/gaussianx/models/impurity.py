r"""Even-parity Ohmic spin–boson model (`1707.05902v1`, Sec. IV).

Represents a single pure bosonic reference $(\Delta_R, \Gamma_b)$ in blocked
$(x, p)$ order (use `jax.vmap` for batches). Assumes $\Delta \ge 0$; energies
exclude the free oscillator vacuum energy.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import gammainc

from copy import replace

from .. import dynamics, solvers
from ..gaussian import bosons
from ..operator.coupled import (
    spin_boson_energy_terms as _energy_terms,
    spin_boson_fields as fields,
)

State = tuple[Array, Array]


def ohmic(N_b: int, alpha: float, omega_c: float = 1.0) -> tuple[Array, Array]:
    """Positive $k$ and $g$ of Sec. IV E, including the sharp upper endpoint."""
    dk = omega_c / N_b
    k = dk * jnp.arange(1, N_b + 1)
    return k, jnp.sqrt(2 * alpha * dk * k)


def kondo(N_b: int, J_perp: float, J_parallel: float, omega_c: float = 1.0):
    r"""Sharp-cutoff $(k, g, \Delta)$ and $U_1^\dagger |-, \mathrm{FS}\rangle$ in the parity frame.

    Eqs. (80)–(84), (113), (117). Keep the sign of $1 - J_\parallel / (4\pi)$.
    """
    k, g0 = ohmic(N_b, 1.0, omega_c)
    lc = -jnp.log1p(-jnp.exp(-jnp.sum(k[0] / k))) / k[0]
    x = g0 / k
    initial = (jnp.concatenate((x, jnp.zeros_like(x))), jnp.eye(2 * N_b))
    return (
        k,
        (1 - J_parallel / (4 * jnp.pi)) * g0,
        J_perp / (2 * jnp.pi * lc),
    ), initial


def spin_density(Delta_R: Array, k: Array, radius: Array) -> Array:
    r"""Conditional Kondo $\rho_{\mathrm{spin}}^+ = -\rho_{\mathrm{spin}}^-$, Eq. (117), $\lambda = \sigma \Delta_R / 2$."""
    x, p = jnp.split(Delta_R, 2)
    scale = jnp.sqrt(k / (2 * k[0]))
    phase = radius[..., None] * k
    return (
        -k[0]
        / jnp.pi
        * (jnp.cos(phase) @ (1 - scale * x) + jnp.sin(phase) @ (scale * p))
    )


def observables(state: State, k: Array, g: Array, Delta: float):
    r"""Return $E$, $m_x = -\langle\sigma_x\rangle$, $N_\perp$, and $S_X$ (Eqs. 99, 114–115, Fig. 9).

    Here $S_X = (\Gamma_b)_{xx} - 1$ is the single-branch squeezing variance
    centered within one parity branch (excluding the inter-branch displacement
    contribution). Uses $\Gamma_b^{-1} = -\sigma \Gamma_b \sigma$ for pure
    states and $s = 4y$.
    """
    d, Gamma_b = state
    E, mx, s = _energy_terms(d, Gamma_b, k, g, Delta)
    N_perp = Delta**2 / 4 * gammainc(3.0, s)
    return E, mx, N_perp, Gamma_b.diagonal()[: k.size] - 1


def imaginary_time_rhs(state: State, k: Array, g: Array, Delta: float) -> State:
    """Dense Eq. (30) with Eq. (100) fields."""
    _, Gamma_b = state
    h_Delta, h_b = fields(state, k, g, Delta)
    return -Gamma_b @ h_Delta, bosons.imaginary_time_rhs(Gamma_b, h_b)


@jax.jit
def stationary(
    k: Array, g: Array, Delta: float, seed: Array, *, tol=1e-12, max_steps=3000
) -> solvers.SolveResult:
    r"""Solve time-reversal-invariant fixed points of Eqs. (30) and (100).

    Pass `seed = 0 * k` or `g / k` for the initial $x$ displacement; `ground_state` compares both.
    The `SolveResult` has the state as `value`. Here $X = \Gamma_{xx}$ and $\Gamma_{pp} = X^{-1}$, satisfying
    $X k X = k + D \mathbf{x}\mathbf{x}^{\mathsf{T}}$ with $D = \Delta m_x$ at
    stationarity. Each iteration evaluates $X^{-1}\mathbf{x}$ by integrating the
    rank-one resolvent of
    $k^2 + D(\sqrt{k}\mathbf{x})(\sqrt{k}\mathbf{x})^{\mathsf{T}}$ on a
    log-frequency quadrature grid, and the full covariance is reconstructed
    afterward by one eigensolve.
    """
    # (2/π) ∫₀^∞ k_i/(k_i²+t²) dt = 1; t in units of k_max.
    t = k[-1] * jnp.exp(jnp.arange(-40.0, 34.0, 0.25))
    kernel = k[:, None] / (k[:, None] ** 2 + t**2)
    weights = (0.5 / jnp.pi) * t

    def correction(state):
        x, D = state
        r = kernel @ (weights / (1 + D * (x**2 @ kernel)))
        new_x = g / (k + D * r)
        new_D = Delta * jnp.exp(-0.5 * (new_x**2 @ r))
        dx, dD = new_x - x, new_D - D
        error = jnp.maximum(jnp.max(jnp.abs(dx)), jnp.abs(dD) / k[-1])
        return (dx, dD), error, None

    found = solvers.damped_iteration(
        correction,
        (seed, Delta * jnp.exp(-0.5 * (seed @ seed))),
        mixing=1.0,
        tol=tol,
        max_steps=max_steps,
    )
    x, D = found.value
    u = jnp.sqrt(k) * x
    eig, V = jnp.linalg.eigh(jnp.diag(k**2) + D * jnp.outer(u, u))
    scale = jnp.sqrt(jnp.sqrt(eig)[None, :] / k[:, None])
    A, B = V * scale, V / scale
    zero = jnp.zeros_like(A)
    Gamma_b = jnp.block([[A @ A.T, zero], [zero, B @ B.T]])
    return replace(found, value=(jnp.concatenate((x, jnp.zeros_like(x))), Gamma_b))


@jax.jit
def ground_state(k: Array, g: Array, Delta: float, *, tol=1e-12, max_steps=3000) -> solvers.SolveResult:
    r"""Return the fixed point of lower energy among those that `stationary` reaches from two seeds.

    The seeds are the vacuum and the displaced oscillators $x = g / k$, the ground states at
    $g = 0$ and at $\Delta = 0$. At strong coupling they can lead to different fixed points.
    `objective` is the energy. The result counts as converged only if both solves converged,
    since the other one could have the lower energy.
    """

    def branch(seed):
        found = stationary(k, g, Delta, seed, tol=tol, max_steps=max_steps)
        return replace(found, objective=observables(found.value, k, g, Delta)[0])

    branches = jax.lax.map(branch, jnp.stack((0 * k, g / k)))
    best = jnp.argmin(branches.objective)
    return replace(jax.tree.map(lambda leaf: leaf[best], branches), converged=branches.converged.all())


def _tunnel(state, Delta, dt):
    # Exact parity subflow. M=Γ+ddᵀ and s=dᵀΓ⁻¹d are constant,
    # d' = D M σ d and (M σ)² d = −(1+s)d.
    d, Gamma_b = state
    u = bosons.apply_sigma(d, axis=-1)
    v = Gamma_b @ u
    s = u @ v
    freq = jnp.sqrt(1 + s)
    angle = dt * Delta * jnp.exp(-s / 2) * freq
    new = jnp.cos(angle) * d + (jnp.sin(angle) / freq) * v
    return new, Gamma_b + (jnp.outer(d, d) - jnp.outer(new, new))


def rotating_step(
    state: State, k: Array, g: Array, Delta: float, t: float, dt: float
) -> State:
    r"""Fourth-order symmetric splitting of Eqs. (31), (100) in $O(N_b^2)$.

    Input and output are in the rotating frame $R_{\mathrm{rot}}(t) = \exp(-\sigma \varepsilon t) R(t)$.
    Free evolution in this frame translates $\Delta_R$, while the parity term is
    rotation invariant. Composes three symmetric second-order steps.
    """

    def shift(time):
        return jnp.concatenate((g / k * jnp.cos(time * k), g / k * jnp.sin(time * k)))

    a, b, _ = dynamics.yoshida4_weights(dt)
    state = _tunnel(state, Delta, a / 2)
    center = shift(t)
    for time, h in ((t + a, (a + b) / 2), (t + a + b, (a + b) / 2), (t + dt, a / 2)):
        new = shift(time)
        state = _tunnel((state[0] + (new - center), state[1]), Delta, h)
        center = new
    return state


def lab_mean(d: Array, k: Array, t: float) -> Array:
    r"""Return $\Delta_R$ in the lab frame from the rotating mean at time $t$."""
    x, p = jnp.split(d, 2)
    c, s = jnp.cos(t * k), jnp.sin(t * k)
    return jnp.concatenate((c * x + s * p, c * p - s * x))


def lab_energy(state: State, k: Array, g: Array, Delta: float, t: float):
    r"""Return $E$, $m_x$, $N_\perp$ of a rotating-frame state at time $t$.

    The oscillator and parity terms are invariant under the free rotation;
    only the linear force sees the lab-frame mean.
    """
    E, mx, N_perp, _ = observables(state, k, jnp.zeros_like(g), Delta)
    return E - g @ lab_mean(state[0], k, t)[: k.size] / 2, mx, N_perp


@partial(jax.jit, static_argnames=("samples", "stride"))
def quench(
    initial: State,
    k: Array,
    g: Array,
    Delta: float,
    dt: float,
    samples: int,
    stride: int,
    radius: Array,
):
    r"""Real-time evolution sampled at $t = 0,\, \mathrm{stride}\cdot \mathrm{d}t,\, \dots,\, \mathrm{samples}\cdot\mathrm{stride}\cdot \mathrm{d}t$.

    Return `(final rotating-frame state, observables, density)`, where `observables`
    has shape `(samples + 1, 3)` with rows $(E, m_x, N_\perp)$ and `density` has shape
    `(samples + 1, radius.size)` for the conditional spin density $\rho_{\mathrm{spin}}^+$.
    The density is meaningful for Kondo couplings only.
    """

    def step(carry, t):
        return rotating_step(carry[0], k, g, Delta, t, dt), t + dt

    def observe(carry):
        state, t = carry
        d = lab_mean(state[0], k, t)
        return jnp.stack(lab_energy(state, k, g, Delta, t)), spin_density(d, k, radius)

    starts = dt * jnp.arange(samples * stride).reshape(samples, stride)
    start = (initial, jnp.zeros((), starts.dtype))
    (final, _), series = dynamics.record_steps(step, start, starts, observe)
    return final, *series


@partial(jax.jit, static_argnames=("samples", "stride"))
def relax(
    initial: State,
    k: Array,
    g: Array,
    Delta: float,
    dt: float,
    samples: int,
    stride: int,
):
    r"""Imaginary-time history of Eqs. (30), (100) by fixed-step RK4.

    Return `(final_state, history)`, where `history` has shape `(samples + 1, 5)` with
    rows $(E, m_x, N_\perp, \max|\text{rhs}|, \max S_X)$ at $\tau = 0,\, \mathrm{stride}\cdot\mathrm{d}t,\, \dots$.
    The linearized rates reach $2\max(k)$, so keep $\mathrm{d}t \max(k)$ below about $0.6$.
    """

    def observe(state):
        E, mx, N_perp, squeezing = observables(state, k, g, Delta)
        rhs = dynamics.max_abs(imaginary_time_rhs(state, k, g, Delta))
        return jnp.stack([E, mx, N_perp, rhs, squeezing.max()])

    def step(state, _):
        return dynamics.rk4_step(imaginary_time_rhs, state, dt, k, g, Delta)

    return dynamics.record_steps(step, initial, dynamics.strided(samples * stride, stride)[0], observe)
