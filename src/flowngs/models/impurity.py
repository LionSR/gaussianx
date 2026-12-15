"""Even-parity Ohmic spin–boson model (1707.05902v1, Sec. IV).

Single pure reference (Delta_R, Gamma_b) in blocked (x,p) order. Use vmap
for batches. Delta >= 0; energies exclude the free oscillator vacuum.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import gammainc

from .. import dynamics
from ..gaussian import bosons

State = tuple[Array, Array]


def ohmic(N_b: int, alpha: float, omega_c: float = 1.0) -> tuple[Array, Array]:
    """Positive k and g of IV E, including the sharp upper endpoint."""
    dk = omega_c / N_b
    k = dk * jnp.arange(1, N_b + 1)
    return k, jnp.sqrt(2 * alpha * dk * k)


def kondo(N_b: int, J_perp: float, J_parallel: float, omega_c: float = 1.0):
    """Sharp-cutoff (k,g,Delta) and U₁† |−,FS⟩ in the parity frame.

    Eqs. (80)–(84), (113), (117). Keep the sign of 1−J_parallel/(4π).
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
    """Conditional Kondo ρ_spin⁺ = −ρ_spin⁻, Eq. (117), λ = σ Delta_R/2."""
    x, p = jnp.split(Delta_R, 2)
    scale = jnp.sqrt(k / (2 * k[0]))
    phase = radius[..., None] * k
    return (
        -k[0]
        / jnp.pi
        * (jnp.cos(phase) @ (1 - scale * x) + jnp.sin(phase) @ (scale * p))
    )


def _sigma(v):
    x, p = jnp.split(v, 2)
    return jnp.concatenate((p, -x))


def _free(k, g):
    return jnp.tile(k, 2), jnp.concatenate((g, jnp.zeros_like(g)))


def _energy_terms(d, Gamma_b, k, g, Delta):
    w, force = _free(k, g)
    if Gamma_b is None:
        s, occupation = d @ d, d**2
    else:
        u = _sigma(d)
        s, occupation = u @ Gamma_b @ u, d**2 + Gamma_b.diagonal() - 1
    mx = jnp.exp(-s / 2)
    E = w @ occupation / 4 - (force @ d + Delta * mx) / 2
    return E, mx, s


def observables(state: State, k: Array, g: Array, Delta: float):
    """Return E, m_x = −⟨σ_x⟩, N_perp, S_X (Eqs. 99, 114–115, Fig. 9).

    S_X is centered in one branch, not the variance of the two branches
    combined. Use Γ⁻¹ = −σΓσ for pure states and s = 4y.
    """
    d, Gamma_b = state
    E, mx, s = _energy_terms(d, Gamma_b, k, g, Delta)
    N_perp = Delta**2 / 4 * gammainc(3.0, s)
    return E, mx, N_perp, Gamma_b.diagonal()[: k.size] - 1


def fields(state: State, k: Array, g: Array, Delta: float) -> tuple[Array, Array]:
    """h_Delta and h_b from the inverse-covariance extension of Eq. (99)."""
    d, Gamma_b = state
    w, force = _free(k, g)
    v = jnp.linalg.solve(Gamma_b, d)
    D = Delta * jnp.exp(-(d @ v) / 2)
    return w * d - force + D * v, jnp.diag(w) - D * jnp.outer(v, v)


def imaginary_time_rhs(state: State, k: Array, g: Array, Delta: float) -> State:
    """Dense Eq. (30) with Eq. (100) fields."""
    _, Gamma_b = state
    h_Delta, h_b = fields(state, k, g, Delta)
    return -Gamma_b @ h_Delta, bosons.imaginary_time_rhs(Gamma_b, h_b)


def stationary(
    k: Array, g: Array, Delta: float, seed: Array, *, tol=1e-12, maxiter=3000
):
    """Solve time-reversal invariant fixed points of Eqs. (30), (100).

    Pass seed = 0*k or g/k for the x displacement. Return (state, steps);
    check convergence and compare branch energies in the caller. X = Γ_xx,
    Γ_pp = X⁻¹. At stationarity X k X = k + D x xᵀ with D = Delta m_x.
    During iteration only X⁻¹ x is needed. Integrate the rank-one resolvent
    of k² + D (√k x)(√k x)ᵀ on a log-frequency mesh (see benchmark).
    Reconstruct the full covariance independently with one eigensolve.
    """
    # (2/π) ∫₀^∞ k_i/(k_i²+t²) dt = 1; t in units of k_max.
    t = k[-1] * jnp.exp(jnp.arange(-40.0, 34.0, 0.25))
    kernel = k[:, None] / (k[:, None] ** 2 + t**2)
    weights = (0.5 / jnp.pi) * t

    def update(carry):
        x, D, _, steps = carry
        r = kernel @ (weights / (1 + D * (x**2 @ kernel)))
        new_x = g / (k + D * r)
        new_D = Delta * jnp.exp(-0.5 * (new_x**2 @ r))
        error = jnp.maximum(jnp.max(jnp.abs(new_x - x)), jnp.abs(new_D - D) / k[-1])
        return new_x, new_D, error, steps + 1

    x, D, _, steps = jax.lax.while_loop(
        lambda c: (c[2] > tol) & (c[3] < maxiter),
        update,
        (seed, Delta * jnp.exp(-0.5 * (seed @ seed)), jnp.inf, 0),
    )
    u = jnp.sqrt(k) * x
    eig, V = jnp.linalg.eigh(jnp.diag(k**2) + D * jnp.outer(u, u))
    scale = jnp.sqrt(jnp.sqrt(eig)[None, :] / k[:, None])
    A, B = V * scale, V / scale
    zero = jnp.zeros_like(A)
    Gamma_b = jnp.block([[A @ A.T, zero], [zero, B @ B.T]])
    return (jnp.concatenate((x, jnp.zeros_like(x))), Gamma_b), steps


def _tunnel(state, Delta, dt):
    # Exact parity subflow. M=Γ+ddᵀ and s=dᵀΓ⁻¹d are constant,
    # d' = D M σ d and (M σ)² d = −(1+s)d.
    d, Gamma_b = state
    u = _sigma(d)
    v = Gamma_b @ u
    s = u @ v
    freq = jnp.sqrt(1 + s)
    angle = dt * Delta * jnp.exp(-s / 2) * freq
    new = jnp.cos(angle) * d + (jnp.sin(angle) / freq) * v
    return new, Gamma_b + (jnp.outer(d, d) - jnp.outer(new, new))


def rotating_step(
    state: State, k: Array, g: Array, Delta: float, t: float, dt: float
) -> State:
    """Fourth-order symmetric splitting of Eqs. (31), (100), O(N_b²).

    Input and output in the rotating frame R_rot(t) = exp(−σ ε t) R(t).
    Free evolution in this frame just translates d; the parity term is
    rotation invariant. Compose three symmetric second-order steps.
    """

    def shift(time):
        return jnp.concatenate((g / k * jnp.cos(time * k), g / k * jnp.sin(time * k)))

    a = dt / (2 - 2 ** (1 / 3))
    b = dt - 2 * a
    state = _tunnel(state, Delta, a / 2)
    center = shift(t)
    for time, h in ((t + a, (a + b) / 2), (t + a + b, (a + b) / 2), (t + dt, a / 2)):
        new = shift(time)
        state = _tunnel((state[0] + (new - center), state[1]), Delta, h)
        center = new
    return state


def lab_mean(d: Array, k: Array, t: float) -> Array:
    """Return Delta_R in the lab frame from the rotating mean at t."""
    x, p = jnp.split(d, 2)
    c, s = jnp.cos(t * k), jnp.sin(t * k)
    return jnp.concatenate((c * x + s * p, c * p - s * x))


def lab_energy(state: State, k: Array, g: Array, Delta: float, t: float):
    """Return E, m_x, N_perp of a rotating-frame state at time t.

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
    """Real-time evolution sampled at t = 0, stride·dt, …, samples·stride·dt.

    Return (final rotating-frame state, (samples+1, 3) rows of E, m_x and
    N_perp, (samples+1, radius.size) conditional density ρ_spin⁺). The
    density is meaningful for Kondo couplings only.
    """

    def sample(state, t):
        d = lab_mean(state[0], k, t)
        return jnp.stack(lab_energy(state, k, g, Delta, t)), spin_density(d, k, radius)

    def advance(state, i):
        t = i * stride * dt
        state = jax.lax.fori_loop(
            0,
            stride,
            lambda j, y: rotating_step(y, k, g, Delta, t + j * dt, dt),
            state,
        )
        return state, sample(state, t + stride * dt)

    final, history = jax.lax.scan(advance, initial, jnp.arange(samples))
    series = jax.tree.map(
        lambda first, rest: jnp.concatenate((first[None], rest)),
        sample(initial, 0.0),
        history,
    )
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
    """Imaginary-time history of Eqs. (30), (100) by fixed-step RK4.

    Return (final state, (samples+1, 5) rows of E, m_x, N_perp, the largest
    absolute entry of the flow field and the largest S_X) at τ = 0,
    stride·dt, …. The linearized rates reach 2 max(k), so keep dt max(k)
    below about 0.6.
    """

    def sample(state):
        E, mx, N_perp, squeezing = observables(state, k, g, Delta)
        rhs = dynamics.max_abs(imaginary_time_rhs(state, k, g, Delta))
        return jnp.stack([E, mx, N_perp, rhs, squeezing.max()])

    def advance(state, _):
        state = jax.lax.fori_loop(
            0,
            stride,
            lambda _, y: dynamics.rk4_step(imaginary_time_rhs, y, dt, k, g, Delta),
            state,
        )
        return state, sample(state)

    final, history = jax.lax.scan(advance, initial, None, length=samples)
    return final, jnp.concatenate((sample(initial)[None], history))
