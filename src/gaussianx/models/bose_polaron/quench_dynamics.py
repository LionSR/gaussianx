r"""Interaction quenches and radio-frequency spectra of a Bose polaron near a Feshbach resonance.

Implements the Bogoliubov impurity model, the time-dependent coherent state, the
saddle-point polaron branches, the bound states of Bogoliubov excitations and the
single-excitation expansion of Shchadilova, Schmidt, Grusdt & Demler, *Phys. Rev. Lett.*
**117**, 113002 (2016), `arXiv:1604.06469`. Equation numbers follow `arXiv:1604.06469v1`.
For an ideal condensate, `tmatrix_spectra` gives the non-self-consistent T-matrix spectrum and its
first self-consistent iteration (Rath & Schmidt, `arXiv:1308.3457`) on the same quadrature.

At total momentum $\mathbf{P} = 0$ the coherent amplitudes stay spherically symmetric.
With $\beta_k = (q_k + i p_k)/\sqrt{2}$ on a radial quadrature, Eq. (5) becomes the
linear system

$$
\dot{q} = H_p p, \qquad \dot{p} = -H_q q - f, \qquad
\dot{\phi} = g_\Lambda n_0 + \tfrac{1}{2} f^{\mathsf{T}} q,
$$

with $H_q = \mathrm{diag}(\Omega) + g_\Lambda \tilde{W}\tilde{W}^{\mathsf{T}}$,
$H_p = \mathrm{diag}(\Omega) + g_\Lambda \tilde{W}^{-1}\tilde{W}^{-\mathsf{T}}$ and
$f = \sqrt{2 n_0}\, g_\Lambda \tilde{W}$, where the tilde absorbs the square root of the
quadrature weight. `coherent_quench` advances it with one matrix exponential, so the
trajectory is exact for any step.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ... import dynamics, fock, solvers
from ...geometry import expm
from ...quadrature import QuadratureGrid


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class BosePolaronQuenchModel:
    r"""Radial discretization of the Bogoliubov impurity Hamiltonian, Eq. (1).

    Units are $\hbar = 1$ with lengths in $n_0^{-1/3}$ and masses in $m_B$ by default.
    The mode sums and the Lippmann–Schwinger sum of Eq. (2) use the same quadrature on
    $[0, \Lambda]$, so the bare coupling is regularized consistently.
    """

    k: Array
    phase_weights: Array
    W: Array
    Omega: Array
    m_b: float
    m_i: float
    n0: float

    @classmethod
    def build(
        cls,
        *,
        a_bb: float = 0.05,
        cutoff: float = 20.0,
        m_b: float = 1.0,
        m_i: float = 1.0,
        n0: float = 1.0,
        n_k: int = 160,
    ) -> BosePolaronQuenchModel:
        r"""Use a composite Gauss–Legendre grid on $[0, \Lambda]$, refined below the healing momentum."""
        edges = (0.0, min(0.5, 0.05 * cutoff), min(2.5, 0.2 * cutoff), min(7.0, 0.45 * cutoff), cutoff)
        counts = (max(16, n_k // 5), max(24, n_k // 4), max(24, n_k // 4))
        grid = QuadratureGrid.composite_gauss_legendre(edges, (*counts, max(24, n_k - sum(counts))))
        k = jnp.asarray(grid.nodes, dtype=jnp.result_type(float))
        eps = k**2 / (2.0 * m_b)
        omega = jnp.sqrt(eps * (eps + 8.0 * math.pi * a_bb * n0 / m_b))
        return cls(
            k=k,
            phase_weights=k**2 * jnp.asarray(grid.weights, dtype=k.dtype) / (2.0 * math.pi**2),
            W=jnp.sqrt(eps / omega) if a_bb > 0.0 else jnp.ones_like(k),
            Omega=omega + k**2 / (2.0 * m_i),
            m_b=float(m_b),
            m_i=float(m_i),
            n0=float(n0),
        )

    @property
    def mu_red(self) -> float:
        r"""Reduced mass $\mu_{\mathrm{red}} = m_I m_B / (m_I + m_B)$."""
        return self.m_i * self.m_b / (self.m_i + self.m_b)

    @property
    def vertices(self) -> tuple[Array, Array]:
        r"""Vertices $\tilde{W}$ and $\tilde{W}^{-1}$, weighted by the square root of the quadrature weight."""
        root = jnp.sqrt(self.phase_weights)
        return root * self.W, root / self.W

    @property
    def _uv(self) -> Array:
        return 2.0 * self.mu_red / self.k**2

    def g_bare(self, inv_a_ib: Array | float) -> Array:
        r"""Bare coupling $g_\Lambda$ from the Lippmann–Schwinger relation, Eq. (2)."""
        return 1.0 / (self.mu_red / (2.0 * math.pi) * jnp.asarray(inv_a_ib) - jnp.sum(self.phase_weights * self._uv))

    def a0_inv(self) -> Array:
        r"""Resonance shift $a_0^{-1}$ caused by the condensate, defined below Eq. (4)."""
        return 2.0 * math.pi / self.mu_red * jnp.sum(self.phase_weights * (self._uv - self.W**2 / self.Omega))

    def polaron_energy(self, inv_a_ib: Array | float) -> Array:
        r"""Saddle-point polaron energy $E_{\mathrm{pol}}$ at $\mathbf{P} = 0$, Eq. (4)."""
        return 2.0 * math.pi / self.mu_red * self.n0 / (jnp.asarray(inv_a_ib) - self.a0_inv())

    @jax.jit
    def _bound_root(self, inv_a_ib: Array | float, vertex: Array, Omega: Array) -> Array:
        """Negative root of the regularized pole condition, or NaN when no state lies below threshold."""
        lhs = self.mu_red / (2.0 * math.pi) * jnp.asarray(inv_a_ib, dtype=self.k.dtype)

        def secular(energy):
            return lhs - jnp.sum(self.phase_weights * (vertex / (energy - Omega) + self._uv))

        return solvers.bracketed(secular, -1.0e6, -1.0e-9)[0]

    def bound_state_energy(self, inv_a_ib: Array | float) -> Array:
        r"""Energy $\omega - E_{\mathrm{pol}} < 0$ of one Bogoliubov excitation bound to the polaron, Eq. (7).

        Returns NaN where the equation has no root below the continuum.
        """
        return self._bound_root(inv_a_ib, 0.5 * (self.W**2 + self.W**-2), self.Omega)

    def dimer_energy(self, inv_a_ib: Array | float) -> Array:
        r"""Two-body bound-state energy at the finite cutoff, the zero-density limit of Eq. (7).

        In the continuum it solves $a_{IB}^{-1} = \frac{2}{\pi}\kappa\arctan(\Lambda/\kappa)$ with
        $E = -\kappa^2/2\mu_{\mathrm{red}}$ and tends to $-1/2\mu_{\mathrm{red}}a_{IB}^2$ as
        $\Lambda \to \infty$.
        """
        return self._bound_root(inv_a_ib, 1.0, self.k**2 / (2.0 * self.mu_red))

    def hamiltonian_blocks(self, inv_a_ib: Array | float) -> tuple[Array, Array, Array, Array]:
        r"""Return $(H_q, H_p, f, g_\Lambda)$ of the linear equations of motion, Eq. (5)."""
        g = self.g_bare(inv_a_ib)
        w, u = self.vertices
        diag = jnp.diag(self.Omega)
        return diag + g * jnp.outer(w, w), diag + g * jnp.outer(u, u), jnp.sqrt(2.0 * self.n0) * g * w, g


class QuenchTrajectory(NamedTuple):
    r"""Overlap $S(t) = \langle\Psi(0)\vert\Psi(t)\rangle$ and phonon number after a quench from the vacuum."""

    times: Array
    overlap: Array
    phonon_number: Array
    energy_drift: Array


@partial(jax.jit, static_argnames="n_steps")
def _coherent_path(propagator, H_q, H_p, f, n_steps):
    """Phase, phonon number and energy deviation after each power of `propagator`, from the vacuum."""
    n = f.shape[0]

    def observe(z):
        q, p = z[:n], z[n : 2 * n]
        energy = 0.5 * q @ H_q @ q + 0.5 * p @ H_p @ p + f @ q
        return z[2 * n], 0.5 * (q @ q + p @ p), jnp.abs(energy)

    z0 = jnp.zeros((2 * n + 2,), dtype=f.dtype).at[-1].set(1.0)
    return dynamics.record_path(lambda z, _: propagator @ z, z0, None, observe, length=n_steps)[1]


def coherent_quench(
    model: BosePolaronQuenchModel,
    inv_a_ib: Array | float,
    *,
    t_max: float = 5.0,
    n_steps: int = 2000,
) -> QuenchTrajectory:
    r"""Evolve the coherent state of Eq. (3) under Eq. (5) from the phonon vacuum.

    The extended vector $z = (q, p, \phi, 1)$ obeys $\dot z = A z$ with a constant matrix,
    so every step applies $e^{A\,\Delta t}$. `n_steps` sets the sampling of $S(t)$ only.
    `energy_drift` is the largest deviation of the variational energy from $g_\Lambda n_0$.
    """
    H_q, H_p, f, g = model.hamiltonian_blocks(inv_a_ib)
    n = f.shape[0]
    zero = jnp.zeros((n, n), dtype=f.dtype)
    column = jnp.zeros((n, 1), dtype=f.dtype)
    generator = jnp.block(
        [
            [zero, H_p, column, column],
            [-H_q, zero, column, -f[:, None]],
            [0.5 * f[None, :], column.T, jnp.zeros((1, 1), f.dtype), jnp.reshape(g * model.n0, (1, 1))],
            [jnp.zeros((1, 2 * n + 2), f.dtype)],
        ]
    )
    propagator = expm(generator * (t_max / n_steps))
    phase, number, drift = _coherent_path(propagator, H_q, H_p, f, n_steps)
    return QuenchTrajectory(
        times=jnp.linspace(0.0, t_max, n_steps + 1, dtype=f.dtype),
        overlap=jnp.exp(-1j * phase - 0.5 * number),
        phonon_number=number,
        energy_drift=jnp.max(drift),
    )


def chevy_hamiltonian(model: BosePolaronQuenchModel, inv_a_ib: Array | float) -> Array:
    r"""Hamiltonian of Eq. (1) in the vacuum and one-phonon states of Eq. (8)."""
    g = model.g_bare(inv_a_ib)
    w, u = model.vertices
    one = jnp.diag(model.Omega) + 0.5 * g * (jnp.outer(w, w) + jnp.outer(u, u))
    coupling = g * jnp.sqrt(model.n0) * w
    return g * model.n0 * jnp.eye(w.shape[0] + 1, dtype=w.dtype) + jnp.block(
        [[jnp.zeros((1, 1), w.dtype), coupling[None, :]], [coupling[:, None], one]]
    )


def chevy_levels(model: BosePolaronQuenchModel, inv_a_ib: Array | float) -> tuple[Array, Array]:
    r"""Eigenvalues $E_\nu$ of `chevy_hamiltonian` and their weights $\vert\langle 0\vert\nu\rangle\vert^2$.

    The overlap is $S(t) = \sum_\nu \vert\langle 0\vert\nu\rangle\vert^2 e^{-iE_\nu t}$ and the spectrum is
    $A(\omega) = \sum_\nu \vert\langle 0\vert\nu\rangle\vert^2\,\delta(\omega - E_\nu)$.
    """
    H = chevy_hamiltonian(model, inv_a_ib)
    return fock.spectral_weights(H, jnp.zeros_like(H[0]).at[0].set(1.0))


def chevy_quench(model: BosePolaronQuenchModel, inv_a_ib: Array | float, times: Array) -> QuenchTrajectory:
    r"""Single-excitation dynamics of Eq. (8), with $N_{\mathrm{ph}} = 1 - \vert S(t)\vert^2$."""
    energies, weights = chevy_levels(model, inv_a_ib)
    t = jnp.asarray(times, dtype=energies.dtype)
    overlap = jnp.exp(-1j * jnp.outer(t, energies)) @ weights
    return QuenchTrajectory(
        times=t,
        overlap=overlap,
        phonon_number=1.0 - overlap.real**2 - overlap.imag**2,
        energy_drift=jnp.zeros((), dtype=energies.dtype),
    )


def _shell_mean_inverse(a: Array, b: Array) -> Array:
    r"""Angular mean $\frac{1}{2}\int_{-1}^{1}\mathrm{d}c\,(a + bc)^{-1}$ for $\mathrm{Im}\,a \ge 0$ and real $b \ge 0$."""
    safe = jnp.where(b > 0.0, b, 1.0)
    return jnp.where(b > 0.0, jnp.log1p(2.0 * safe / (a - safe)) / (2.0 * safe), 1.0 / a)


def pair_propagator(model: BosePolaronQuenchModel, z: Array | complex, p: Array | float = 0.0) -> Array:
    r"""Regularized pair propagator of a free boson and the bare impurity at total momentum $p$.

    $$
    \Pi_\Lambda(z, p) = \int_{k < \Lambda} \frac{\mathrm{d}^3k}{(2\pi)^3}
    \left[\frac{1}{z - \frac{k^2}{2m_B} - \frac{(\mathbf{p} - \mathbf{k})^2}{2m_I}} + \frac{2\mu_{\mathrm{red}}}{k^2}\right],
    $$

    for $\mathrm{Im}\,z > 0$ or real $z$ below the two-body threshold. The cutoff acts on the boson momentum as in
    Eq. (1), the angle is integrated exactly and the radius on the model's quadrature. `z` broadcasts against `p`.
    """
    z, p = jnp.asarray(z)[..., None], jnp.asarray(p)[..., None]
    a = z - model.k**2 / (2.0 * model.m_b) - (p**2 + model.k**2) / (2.0 * model.m_i)
    return jnp.sum(model.phase_weights * (_shell_mean_inverse(a, p * model.k / model.m_i) + model._uv), axis=-1)


def tmatrix_spectra(
    model: BosePolaronQuenchModel,
    inv_a_ib: Array,
    omega: Array,
    *,
    eta: float,
    self_consistent: bool = False,
    batch_size: int | None = None,
) -> Array:
    r"""Absorption spectra $A(\omega) = -\mathrm{Im}\,G(\omega + i\eta)/\pi$ of an impurity at rest in an ideal condensate.

    The self-energy is $n_0 T(z)$ with $T(z) = [\mu_{\mathrm{red}} a_{IB}^{-1}/2\pi - L(z)]^{-1}$ (Rath & Schmidt,
    *Phys. Rev. A* **88**, 053632 (2013), `arXiv:1308.3457`). With `self_consistent=False`, $L = \Pi_\Lambda(z, 0)$
    (`pair_propagator`) is the non-self-consistent T-matrix, whose resolvent equals the single-excitation expansion
    of Eq. (8) on the same quadrature. With `True`, the impurity in the pair is dressed once by that T-matrix,

    $$
    L(z) = \int_{k < \Lambda} \frac{\mathrm{d}^3k}{(2\pi)^3}\left[G_1\!\left(z - \tfrac{k^2}{2m_B}, k\right)
    + \frac{2\mu_{\mathrm{red}}}{k^2}\right], \qquad
    G_1(w, k) = \left[w - \tfrac{k^2}{2m_I} - n_0 T_{\mathrm{NSC}}(w, k)\right]^{-1},
    $$

    the first iteration of the self-consistent T-matrix, which Rath & Schmidt (Sec. IV) use for spectra at real
    frequency. A free boson carries no occupation, so the frequency convolution reduces to the shift of $G_1$.
    Every function is analytic for $\mathrm{Im}\,z > 0$, so evaluating at $\omega + i\eta$ convolves the spectrum
    with a Lorentzian of half width $\eta$, as damping $S(t)$ by $e^{-\eta t}$ does. Returns shape
    `(len(inv_a_ib), len(omega))`.
    """
    if not bool(jnp.all(model.W == 1.0)):
        raise ValueError("T-matrix spectra assume an ideal condensate; build the model with a_bb = 0")
    return _tmatrix_spectra(model, jnp.asarray(inv_a_ib), jnp.asarray(omega) + 1j * eta, self_consistent, batch_size)


@partial(jax.jit, static_argnames=("self_consistent", "batch_size"))
def _tmatrix_spectra(model, inv_a_ib, z, self_consistent, batch_size):
    """`tmatrix_spectra` at the complex frequencies `z`."""
    scale = model.mu_red / (2.0 * math.pi)
    if self_consistent:
        boson = model.k**2 / (2.0 * model.m_b)
        free = z[:, None] - boson - model.k**2 / (2.0 * model.m_i)
        inner = jax.lax.map(lambda x: pair_propagator(model, x - boson, model.k), z, batch_size=batch_size)

        def loop(inv_a):
            dressed = 1.0 / (free - model.n0 / (scale * inv_a - inner))
            return jnp.sum(model.phase_weights * (dressed + model._uv), axis=-1)
    else:
        bare = pair_propagator(model, z)

        def loop(inv_a):
            return bare

    def spectrum(inv_a):
        return -jnp.imag(1.0 / (z - model.n0 / (scale * inv_a - loop(inv_a)))) / math.pi

    return jax.lax.map(spectrum, inv_a_ib, batch_size=batch_size)


__all__ = [
    "BosePolaronQuenchModel",
    "QuenchTrajectory",
    "chevy_hamiltonian",
    "chevy_levels",
    "chevy_quench",
    "coherent_quench",
    "pair_propagator",
    "tmatrix_spectra",
]
