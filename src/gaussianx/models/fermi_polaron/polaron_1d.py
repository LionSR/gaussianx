"""1D Lee–Low–Pines Fermi polaron: McGuire Bethe ansatz, correlations, and the momentum of zero velocity."""

from copy import replace
from dataclasses import dataclass
from functools import partial
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ... import solvers
from ...gaussian import fermion_overlap
from ...results import SolveResult
from ...vqs.gaussian_sum import SlaterKet
from ._common import abs2, ground_state
from ._contact import ContactPolaron


# ---------------------------------------------------------------------------
# Exact solutions of the thermodynamic limit
# ---------------------------------------------------------------------------


def plasmon_1d_dispersion(Q_over_kF: Array | np.ndarray) -> np.ndarray:
    """Free 1D Fermi-sea plasmon dispersion $E_p(Q)/E_F = 2(Q/k_F) - (Q/k_F)^2$, periodic in $2 k_F$."""
    q = np.mod(np.asarray(Q_over_kF, dtype=np.float64), 2.0)
    return 2.0 * q - q**2


def _phase_integrals(lam: Array, c: Array) -> tuple[Array, Array]:
    r"""$\frac{1}{\pi} \int \theta\,\mathrm{d}k$ and $\frac{2}{\pi} \int k\,\theta\,\mathrm{d}k$ over $|k| < 1$ for $\cot\theta = (\lambda - k)/c$, $0 < \theta < \pi$."""
    # Gauss–Legendre quadrature is exact unless the singularity at λ + ic is close to the interval.
    k, weights = np.polynomial.legendre.leggauss(16)
    theta = jnp.arctan2(c, lam - k)
    far = (weights @ theta / jnp.pi, 2.0 * (weights * k) @ theta / jnp.pi)

    def primitives(u):
        r"""Integrals of $\arctan u$ and $u \arctan u$."""
        return u * jnp.arctan(u) - 0.5 * jnp.log1p(u * u), 0.5 * ((u * u + 1.0) * jnp.arctan(u) - u)

    (f_hi, g_hi), (f_lo, g_lo) = primitives((1.0 - lam) / c), primitives((-1.0 - lam) / c)
    f, g = (c / jnp.pi) * (f_hi - f_lo), (c / jnp.pi) * (g_hi - g_lo)
    near = (1.0 + f, 2.0 * (lam * f + c * g))
    return jax.tree.map(partial(jnp.where, jnp.hypot(lam, c) > 2.0), far, near)


def _mcguire_energy(lam: Array, c: Array, s: Array) -> Array:
    r"""Energy relative to the Fermi sea in units of $E_F$ at the rapidity $\lambda$, for the sign $s$ of $\gamma$."""
    return s * (1.0 - _phase_integrals(lam, c)[1]) + (1.0 - s) * (lam**2 - c**2)


@jax.jit
def _mcguire_dispersion(q: Array, c: Array, s: Array) -> Array:
    """Energy relative to the Fermi sea at the momenta `q` in $[0, 1]$."""

    def excess_momentum(lam, q):
        return (1.0 - s) * lam + s * (1.0 - _phase_integrals(lam, c)[0]) - q

    def energy(q):
        lo, hi, _ = solvers.expand_bracket(excess_momentum, -1.0, 1.0, q, direction="right")
        return _mcguire_energy(solvers.bracketed(excess_momentum, lo, hi, q, xtol=1e-13)[0], c, s)

    # With repulsion the rapidity is infinite at q = 1, where the energy is exactly one.
    edge = (s > 0) & (q > 1.0 - 1e-12)
    return jnp.where(edge, 1.0, jax.vmap(energy)(jnp.where(edge, 0.5, q)))


def mcguire_1d_ground_energy(gamma: float) -> float:
    r"""Exact McGuire (1965, 1966) 1D ground-state energy $(E_{\mathrm{GS}}(0) - E_{\mathrm{FS}})/E_F$ at $M = m$.

    Uses $\gamma = \pi m g / k_F$ (so $c/k_F = m g / (2 k_F) = \gamma / (2\pi)$).
    """
    if abs(gamma) < 1e-14:
        return 0.0
    with jax.enable_x64():
        return float(_mcguire_energy(0.0, abs(gamma) / (2.0 * math.pi), math.copysign(1.0, gamma)))


def mcguire_1d_dispersion(Q_over_kF: Array | np.ndarray, gamma: float) -> np.ndarray:
    r"""Exact McGuire (1965, 1966) 1D magnon dispersion $E_m(Q)/E_F$ at $M = m$.

    Returns $(E_{\mathrm{GS}}(Q) - E_{\mathrm{GS}}(0)) / E_F$ in the thermodynamic limit $N \to \infty$
    for repulsive ($\gamma > 0$) and attractive ($\gamma < 0$) contact interactions with
    $\gamma = \pi m g / k_F$.
    """
    q = np.mod(np.abs(np.asarray(Q_over_kF, dtype=np.float64)), 2.0)
    q = np.minimum(q, 2.0 - q)  # 2 k_F periodic and symmetric about k_F
    if abs(gamma) < 1e-14:
        energy = q**2
    else:
        with jax.enable_x64():
            curve = _mcguire_dispersion(
                jnp.atleast_1d(q), abs(gamma) / (2.0 * math.pi), math.copysign(1.0, gamma)
            )
        energy = np.asarray(curve).reshape(q.shape) - mcguire_1d_ground_energy(gamma)
    return float(energy) if q.ndim == 0 else energy


# ---------------------------------------------------------------------------
# Finite ring
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermiPolaron1D(ContactPolaron):
    r"""1D Lee–Low–Pines Fermi polaron on a ring (`arXiv:2008.02416`, Eq. 1), a `ContactPolaron` with $D = 1$."""

    @classmethod
    def ring(
        cls,
        N: int,
        gamma: float,
        *,
        M: float = 1.0,
        m: float = 1.0,
        k_F: float = math.pi / 2.0,
        lam_mult: float = 5.0,
        Q: float = 0.0,
    ) -> "FermiPolaron1D":
        r"""Construct a ring of length $L = \pi N / k_F$ with the momenta $k_n = 2\pi n / L$, $|k_n| \le$ `lam_mult` $k_F$.

        The dimensionless coupling is $\gamma = \pi m g / k_F$ (`arXiv:2008.02416`, Sec. II).
        Pass `M = math.inf` for a static impurity.
        """
        L = float(math.pi * N / k_F)
        n_max = math.floor(lam_mult * k_F * L / (2.0 * math.pi) + 1e-12)
        return cls(
            k=jnp.asarray((2.0 * math.pi / L) * np.arange(-n_max, n_max + 1.0)[None, :]),
            K=jnp.asarray([float(Q)]),
            L=L,
            k_F=float(k_F),
            m=float(m),
            inv_M=float(1.0 / M),
            g=float(gamma * k_F / (math.pi * m)),
            N=int(N),
        )

    @property
    def Q(self) -> Array:
        """Total momentum."""
        return self.K[0]

    def with_Q(self, Q: float | Array) -> "FermiPolaron1D":
        """Return a copy at the total momentum $Q$."""
        return replace(self, K=jnp.full(1, Q, dtype=self.k.dtype))


def find_zero_velocity_momentum(
    H: FermiPolaron1D,
    state: SlaterKet,
    *,
    lo_over_kF: float = 0.98,
    hi_over_kF: float = 1.12,
    q_tol: float = 1e-3,
    tol: float = 1e-9,
    max_steps: int = 1200,
) -> tuple[float, SolveResult]:
    r"""Momentum $Q^*$ at which the impurity of a finite ring is at rest, $\langle P_f \rangle = Q^*$, and its ground state.

    Bisects on the sign of $\langle P_f \rangle - Q$ between the two bounds until they are closer than
    `q_tol` $k_F$, and ends next to one of the bounds if the impurity is not at rest between them. The
    first solve starts from `state` and every other one from the solution before it. Raises
    `NotConverged` if a solve does not converge.
    """

    def solve(Q, state):
        return ground_state(H.with_Q(Q), state, tol=tol, max_steps=max_steps).checked()

    lo, hi = lo_over_kF * H.k_F, hi_over_kF * H.k_F
    while hi - lo > q_tol * H.k_F:
        middle = 0.5 * (lo + hi)
        state = solve(middle, state).value
        if H.momentum(state)[0] < middle:
            lo = middle
        else:
            hi = middle
    Q = 0.5 * (lo + hi)
    return Q, solve(Q, state)


@jax.jit
def pair_correlator_1d(H: FermiPolaron1D, state: SlaterKet, x: Array) -> Array:
    r"""Density of the fermions at distance `x` from the impurity over the mean density, $G_2(x) = (L/N) \langle c_x^\dagger c_x \rangle$."""
    orbitals = jnp.exp(1j * x[:, None] * H.k[0]) @ state.orbitals
    return jnp.sum(abs2(orbitals), axis=1) / H.N


@jax.jit
def _momentum_characteristic(H: FermiPolaron1D, state: SlaterKet, x: Array) -> Array:
    r"""$\langle e^{i P_f x} \rangle$ at the positions `x`."""
    X = state.orbitals

    def at(x):
        return fermion_overlap.slater_overlap(X, jnp.exp(1j * H.k[0] * x)[:, None] * X)

    return jax.lax.map(at, x, batch_size=32)


def momentum_distribution_1d(H: FermiPolaron1D, state: SlaterKet) -> tuple[np.ndarray, np.ndarray]:
    r"""Momentum distribution $n_k(Q)$ of the impurity in the laboratory frame (`arXiv:2008.02416`, Eq. A2).

    The Fourier transform of $\langle e^{i P_f x} \rangle = \det(X^\dagger e^{i k x} X)$ over the ring is exact on
    the momenta $Q + 2\pi n / L$. Returns these momenta, in ascending order, and the distribution.
    """
    L, points = float(H.L), max(256, 2 * H.n_modes)
    x = jnp.asarray(np.linspace(0.0, L, points, endpoint=False))
    weights = np.fft.ifft(np.asarray(_momentum_characteristic(H, state, x))).real
    n = np.fft.fftfreq(points, d=1.0 / points)
    return float(H.Q) + (2.0 * math.pi / L) * np.fft.fftshift(n), np.fft.fftshift(weights)
