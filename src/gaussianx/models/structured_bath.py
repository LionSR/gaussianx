r"""Quantum emitters coupled to one- and two-dimensional structured baths.

The models of A. González-Tudela and J. I. Cirac:

1. *Quantum Emitters in Two-dimensional Structured Reservoirs in the
   Non-Perturbative Regime*, Phys. Rev. Lett. **119**, 143602 (2017)
   ([arXiv:1705.06673](https://arxiv.org/abs/1705.06673)).
2. *Markovian and Non-Markovian Dynamics of Quantum Emitters coupled to
   Two-dimensional Structured Reservoirs*, Phys. Rev. A **96**, 043811 (2017)
   ([arXiv:1705.06677](https://arxiv.org/abs/1705.06677)).

In the frame rotating at the bath frequency $\omega_a$, with $\hbar = 1$,

$$
H = \Delta \sum_{j=1}^{N_e} \sigma_{ee}^j
  - J \sum_{\langle \mathbf{n}, \mathbf{m}\rangle}
    \bigl(a_{\mathbf{m}}^\dagger a_{\mathbf{n}} + \mathrm{h.c.}\bigr)
  + g \sum_{j=1}^{N_e} \bigl(a_{\mathbf{n}_j}\sigma_{eg}^j + \mathrm{h.c.}\bigr).
$$

The bath band is $\omega(k) = -2J\cos k$ on the chain and $\omega(\mathbf{k}) = -2J(\cos k_x + \cos k_y)$ on the
square lattice, with a logarithmic Van Hove singularity at the band centre.

- `ChainBath` and `SquareBath` describe the infinite baths for `gaussianx.observable.resolvent`, which gives the
  bound states, unstable poles, branch cuts and exact decay of one emitter or of a symmetric or antisymmetric pair.
- The subradiant states at the Van Hove singularity, of two emitters on a diagonal and of four on a tilted square,
  have their own pole equations and closed forms.
- `evolve_emitters` propagates one excitation of any number of emitters on a finite periodic lattice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import math
from typing import ClassVar

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .. import dynamics, lattice, quadrature, solvers
from ..observable import resolvent


# ---------------------------------------------------------------------------
# Infinite baths seen by one emitter or by a pair
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ChainBath:
    r"""The infinite chain as a bath of `gaussianx.observable.resolvent`.

    The level is one emitter, or with `parity` $\pm1$ the state $(|eg\rangle \pm |ge\rangle)/\sqrt2$ of two emitters
    `separation` sites apart. Their Green's functions are $G_0$ and $G_0 \pm G_r$ with

    $$
    G_r(z) = \frac{y(z)^{|r|}}{s(z)}, \qquad s = \sqrt{z^2 - 4J^2}, \qquad y = \frac{s - z}{2J} .
    $$

    `resolvent.decompose` finds all poles up to the separation three.
    """

    bands: ClassVar[tuple[int, ...]] = (1,)

    J: Array | float = 1.0
    separation: Array | int = 0
    parity: Array | int | None = None

    @property
    def edges(self) -> Array:
        return 2 * self.J * jnp.array([-1.0, 1.0])

    def green(self, z: Array, interval: int) -> Array:
        root = resolvent.branch_root(z, self.edges, interval)
        if self.parity is None:
            return 1 / root
        return (1 + self.parity * lattice.chain_decay_ratio(z, root, self.J) ** jnp.abs(self.separation)) / root


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SquareBath:
    r"""The infinite square lattice as a bath of `gaussianx.observable.resolvent`.

    The level is one emitter, or with `parity` $\pm1$ the state $(|eg\rangle \pm |ge\rangle)/\sqrt2$ of two emitters, on
    neighbouring sites or, with `diagonal=n`, at the separation $(n, n)$. Their Green's functions are $G_{00}$ and
    $G_{00} \pm G_{\mathbf{r}}$. In terms of the elliptic parameter $m = (4J/z)^2$ (`1705.06677v3`, Eqs. 32 and 43–46)

    $$
    G_{00} = \frac{2 K(m)}{\pi z}, \qquad
    G_{10} = \frac{1 - z G_{00}}{4J}, \qquad
    G_{11} = \frac{2}{\pi z}\Bigl[\Bigl(\frac{2}{m} - 1\Bigr) K(m) - \frac{2}{m} E(m)\Bigr],
    $$

    $$
    (2k + 1)\, G_{k+1,k+1} = 4k \Bigl(\frac{2}{m} - 1\Bigr) G_{kk} - (2k - 1)\, G_{k-1,k-1} .
    $$

    The branch points are the band edges $\pm4J$ and the Van Hove singularity at the band centre. `resolvent.decompose`
    finds all poles for neighbours and up to the separation $(1, 1)$.
    """

    bands: ClassVar[tuple[int, ...]] = (1, 2)

    J: Array | float = 1.0
    diagonal: Array | int | None = None
    parity: Array | int | None = None

    @property
    def edges(self) -> Array:
        return 4 * self.J * jnp.array([-1.0, 0.0, 1.0])

    def green(self, z: Array, interval: int) -> Array:
        w = z / (4 * self.J)
        complement = (1 - w) * (1 + w)
        if interval in self.bands:
            # The integrals at the inverse parameter 1/m = w^2, continued through the lower or the upper half-band.
            side = 1 if interval == 2 else -1
            K, E = quadrature.complete_elliptic_ke(w * w, one_minus_m=complement)
            K1, E1 = quadrature.complete_elliptic_ke(complement, b0=side * w)
            onsite = (side * K - 1j * K1) / (2 * jnp.pi * self.J)
            first = (side * (K - 2 * E) + 1j * (K1 - 2 * E1)) / (2 * jnp.pi * self.J)
        else:
            K, E = quadrature.complete_elliptic_ke(w**-2, one_minus_m=-complement / w**2)
            onsite = 2 * K / (jnp.pi * z)
            first = 2 * ((2 * w**2 - 1) * K - 2 * w**2 * E) / (jnp.pi * z)
        if self.parity is None:
            return onsite
        if self.diagonal is None:
            return onsite + self.parity * (1 - z * onsite) / (4 * self.J)
        n = jnp.abs(self.diagonal)
        return onsite + self.parity * _along_diagonal(n, w, onsite, first, interval in self.bands)


@partial(jax.jit, static_argnames="in_band")
def _along_diagonal(n, w, onsite, first, in_band):
    """$G_{nn}$ of the square lattice at $z = 4Jw$ from $G_{00}$ and $G_{11}$."""
    alpha = 2 * w * w - 1

    def upward(k, pair):
        previous, current = pair
        return current, (4 * k * alpha * current - (2 * k - 1) * previous) / (2 * k + 1)

    up = jax.lax.fori_loop(1, n + 1, upward, (onsite, first))[0]
    if in_band:
        return up
    # Outside the band G_nn decays with n and the upward recursion amplifies rounding errors by `decay**(-2 * n)`.
    # The ratios G_kk / G_{k-1,k-1}, found downward from their limit at large k, are accurate there.
    decay = (w - jnp.sqrt(w - 1) * jnp.sqrt(w + 1)) ** 2

    def downward(i, state):
        k = 4 * n - i
        ratio, value = state
        ratio = (2 * k - 1) / (4 * k * alpha - (2 * k + 1) * ratio)
        return ratio, jnp.where(k <= n, value * ratio, value)

    down = jax.lax.fori_loop(0, 4 * n, downward, (decay, onsite))[1]
    return jnp.where(jnp.abs(decay) ** (2 * n) < 1e-4, down, up)


# ---------------------------------------------------------------------------
# Subradiant states at the Van Hove singularity
# ---------------------------------------------------------------------------


def subradiant_rate_2d_asymptotic(n: Array | int, g: Array | float, J: Array | float = 1.0) -> Array:
    r"""Decay rate $\Gamma_{\mathrm{sb}} \approx \frac{g^2}{\pi J}(\gamma + \ln 8n)$ of two distant emitters.

    They are in the subradiant state at the separation $(2n, 2n)$ and $\Delta = 0$ (`1705.06677v3`, Eq. 49).
    """
    return g**2 / (jnp.pi * J) * (np.euler_gamma + jnp.log(8.0 * n))


@jax.jit
def subradiant_pole_2d_diagonal(n: Array | int, g: Array | float, J: Array | float = 1.0) -> tuple[Array, Array]:
    r"""Decay rate and residue of the subradiant state of two emitters at the separation $(n, n)$ and $\Delta = 0$.

    The pole $z = -i y_0$ is imaginary and solves (`1705.06677v3`, Eq. 48)

    $$
    y_0 = \frac{2 g^2}{\pi}\int_0^{\pi/2} dq\,
    \frac{1 - (-1)^n \cos(2 n q)}{\sqrt{y_0^2 + 16 J^2 \cos^2 q}},
    \qquad \Gamma_{\mathrm{sb}} = 2 y_0 .
    $$

    The nodes resolve separations up to $n = 400$ and couplings down to $g = 10^{-5} J$.
    """
    half_pi = 0.5 * math.pi
    breakpoints = np.concatenate([
        np.linspace(0.0, half_pi - 0.05, 65), half_pi - np.array([0.01, 0.002, 4e-4, 8e-5, 1e-5, 0.0])
    ])
    grid = quadrature.QuadratureGrid.composite_gauss_legendre(breakpoints, 48)
    sign = 1 - 2 * (jnp.asarray(n) % 2)
    weights = 2 * g**2 / jnp.pi * grid.weights * (1 - sign * jnp.cos(2 * n * grid.nodes))
    band = 16 * J**2 * jnp.cos(grid.nodes) ** 2

    def mismatch(log_y):
        y = jnp.exp(log_y)
        return y - jnp.sum(weights / jnp.sqrt(y * y + band))

    y = jnp.exp(solvers.bracketed(mismatch, -35.0, 5.0, xtol=1e-13)[0])
    return 2 * y, 1 / (1 + y * jnp.sum(weights / (y * y + band) ** 1.5))


def four_emitter_subradiant_self_energy_2d(
    z: Array | complex, g: Array | float, J: Array | float = 1.0, *, n: int
) -> Array:
    r"""Self-energy of the perfectly subradiant state $|\Phi_{4,-}\rangle$ of four emitters (`1705.06677v3`, Eq. 58).

    The emitters sit on the corners $(\pm2n, 0)$, $(0, \pm2n)$ with alternating signs, which gives

    $$
    \Sigma_{4,-}(z)
    = \frac{4 g^2}{\pi^2}\iint_{[0, \pi]^2} dq_x\,dq_y\,
      \frac{\sin^2(2 n q_x)\,\sin^2(2 n q_y)}{z + 4J\cos q_x \cos q_y} .
    $$

    The integral over $q_y$ is $\frac{\pi}{2 s}(1 - y^{4n})$ with the root $s$ and the ratio $y$ of a chain of hopping
    $2J\cos q_x$. The other one uses Gauss–Legendre quadrature. A real $z$ stands for $z + i0^+$, and a bath loss
    $\kappa$ enters as $z + i\kappa/2$.
    """
    z = jnp.asarray(z)[..., None] + 0j
    grid = quadrature.QuadratureGrid.gauss_legendre(64 + 20 * n)
    # The root vanishes at 4J cos(q_x) = |z|. The substitution q_x = edge + (end - edge) u^2 removes the singularity.
    edge = jnp.arccos(jnp.minimum(jnp.abs(z.real) / (4 * J), 1.0))
    total = 0.0
    for end in (0.0, 0.5 * math.pi):
        q = edge + (end - edge) * grid.nodes**2
        hopping = 2 * J * jnp.cos(q)
        root = lattice.chain_branch_sqrt(z, hopping)
        ratio = lattice.chain_decay_ratio(z, root, hopping)
        # The root rounds to zero only where the weight 2u is negligible.
        inner = jnp.where(root == 0, 0, (1 - ratio ** (4 * n)) / jnp.where(root == 0, 1, root))
        integral = (jnp.sin(2 * n * q) ** 2 * inner) @ (2 * grid.nodes * grid.weights)
        total = total + jnp.abs(end - edge)[..., 0] * integral
    return 4 * g**2 / jnp.pi * total


def four_emitter_subradiant_steady_amplitude(n: Array | int, g: Array | float, J: Array | float = 1.0) -> Array:
    r"""Late-time amplitude $C_{4,-}(\infty) = (1 + g^2 n^2/J^2)^{-1}$ (`1705.06673v3` Eq. 6, `1705.06677v3` Eq. 62)."""
    return 1 / (1 + (jnp.asarray(g) * n / J) ** 2)


def evolve_four_emitter_subradiant_exact(
    n: int, g: Array | float, t_grid: Array, *, J: Array | float = 1.0, kappa: Array | float = 0.0
) -> Array:
    r"""Amplitude $C_{4,-}(t)$ of the subradiant state of four emitters on the infinite lattice with bath loss $\kappa$.

    With $G_4(z) = [z - \Sigma_{4,-}(z + i\kappa/2)]^{-1}$, whose imaginary part is even in the energy
    (`1705.06677v3`, Figs. 13 and 15),

    $$
    C_{4,-}(t) = R_4\,e^{-\Gamma t/2} - \frac{2}{\pi}\int_0^\infty dE\,\cos(Et)\,
    \mathrm{Im}\Bigl[G_4(E + i0^+) - \frac{R_4}{E + i\Gamma/2}\Bigr],
    \qquad \Gamma = \kappa\,(1 - R_4),
    $$

    where $R_4$ is the amplitude of Eq. (62) that never decays without loss, and $\Gamma$ its decay rate to first
    order in $\kappa$. The equation holds for every $\Gamma$, and this choice leaves a smooth integrand. It is
    interpolated linearly between its nodes. In double precision the error is largest at $t = 0$ and grows with $n$
    and $\kappa$: it is $2\times10^{-5}$ for $n = 8$, $g = 0.05J$, $\kappa = 0$, and $2\times10^{-3}$ for $n = 1$,
    $g = J$, $\kappa = 10J$. States outside of the band, which need $g > 2J$, are not included.
    """
    r4 = four_emitter_subradiant_steady_amplitude(n, g, J)
    rate = kappa * (1 - r4)
    graded = np.geomspace(1e-7, 0.05, 400)  # towards the singularities in the middle and at the edge of the band
    band = [graded, np.linspace(0.05, 3.95, 2000), 4 - graded]
    energies = J * jnp.asarray(np.unique(np.concatenate([*band, 4 + graded, np.geomspace(4.05, 400, 400)])))
    sigma = four_emitter_subradiant_self_energy_2d(energies + 0.5j * kappa, g, J, n=n)
    spectrum = -2 / jnp.pi * jnp.imag(1 / (energies - sigma) - r4 / (energies + 0.5j * rate))
    t = jnp.asarray(t_grid)
    # The first node stands for zero energy, where the spectrum without loss is singular but integrable.
    return r4 * jnp.exp(-0.5 * rate * t) + quadrature.filon_cosine(energies.at[0].set(0.0), spectrum, t) + 0j


# ---------------------------------------------------------------------------
# Real-time evolution on finite lattices
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class EmitterTrajectory:
    r"""One excitation shared by emitters and a periodic lattice, after every step of `evolve_emitters`.

    Attributes
    ----------
    shape : tuple of int
        Number of sites along every axis of the lattice (static).
    positions : Array
        Sites of the emitters, shape `(N_e, len(shape))`.
    dt, J, bath_loss : Array
        Time step, hopping and loss rate of the bath.
    amplitudes : Array
        Amplitudes $C_j$ of the excited emitters at the times $0, dt, 2\,dt, \dots$, shape `(n_steps + 1, N_e)`.
    emitted : Array
        What every step adds to the bath on the site of each emitter, shape `(n_steps, N_e)`.
    """

    shape: tuple[int, ...] = field(metadata={"static": True})
    positions: Array
    dt: Array
    J: Array
    bath_loss: Array
    amplitudes: Array
    emitted: Array

    @property
    def times(self) -> Array:
        r"""The times $0, dt, 2\,dt, \dots$ of the amplitudes."""
        return self.dt * jnp.arange(len(self.amplitudes))

    def bath(self, step: int) -> Array:
        r"""Amplitudes $\psi_{\mathbf{n}}$ of all lattice sites after `step` steps, in an array of the given `shape`.

        A negative `step` counts from the end, as for `amplitudes[step]`.
        """
        return _bath(self, range(len(self.amplitudes))[step])


@jax.jit
def _bath(run, step):
    """The light emitted in the middle of every earlier step has propagated freely since then."""
    ages = step - 0.5 - jnp.arange(len(run.emitted))
    weights = jnp.where(ages[:, None] > 0, run.emitted, 0.0)
    waves = _ring_propagators(run.shape, run.dt * jnp.maximum(ages, 0.0), run.J, run.bath_loss)
    distances = [(jnp.arange(L) - run.positions[:, axis, None]) % L for axis, L in enumerate(run.shape)]
    axes = "xyz"[: len(run.shape)]
    terms = ",".join(f"lj{axis}" for axis in axes)
    return jnp.einsum(f"lj,{terms}->{axes}", weights, *(wave[:, r] for wave, r in zip(waves, distances, strict=True)))


@partial(jax.jit, static_argnames="shape")
def _ring_propagators(shape, t, J, loss):
    r"""$\frac1L \sum_k e^{ikr + 2iJt\cos k}$ for every axis, of shape `(len(t), L)`; the first includes the loss."""
    bands = [lattice.dispersion_cubic((L,), double_bonds=L > 1, dtype=float) for L in shape]
    waves = [jnp.fft.ifft(jnp.exp(-1j * J * t[:, None] * band), axis=1) for band in bands]
    return [jnp.exp(-0.5 * loss * t)[:, None] * waves[0], *waves[1:]]


@jax.jit
def _evolve_emitters(kernel, amplitudes, coupling, detuning, dt):
    """Amplitudes and emissions of all steps. `kernel[i, l, j]` leads from emitter `j` to `i` in `l + 1` steps."""
    n_steps = kernel.shape[1]
    half = jnp.exp(-0.5j * dt * detuning)
    cos, sin = jnp.cos(coupling * dt), jnp.sin(coupling * dt)

    def step(state, _):
        C, recent = state  # recent[l] was emitted l + 1 steps ago
        site = jnp.einsum("ilj,lj->i", kernel, recent)
        C = half * C
        emitted = (cos - 1) * site - 1j * sin * C
        C = half * (cos * C - 1j * sin * site)
        return C, jnp.concatenate([emitted[None], recent])[:n_steps]

    start = amplitudes.astype(kernel.dtype), jnp.zeros((n_steps, len(amplitudes)), kernel.dtype)
    (_, recent), amplitudes = dynamics.record_steps(step, start, dynamics.strided(n_steps)[0], lambda state: state[0])
    return amplitudes, recent[::-1]


def evolve_emitters(
    shape: tuple[int, ...],
    positions: Array,
    amplitudes: Array,
    coupling: Array | float,
    *,
    dt: Array | float,
    n_steps: int,
    detuning: Array | float = 0.0,
    J: Array | float = 1.0,
    bath_loss: Array | float = 0.0,
) -> EmitterTrajectory:
    r"""Evolution of one excitation, initially in the emitters, on a periodic chain, square or cubic lattice.

    Every step of the second-order splitting (`1705.06677v3`, Eq. 4) applies half a step of the bath and of the
    detunings, the exact rotation by the angle $\theta_j = g_j\,dt$ between each emitter and its site, and the other
    half step. The rotation adds $e_j = (\cos\theta_j - 1)\,\phi_j - i\sin\theta_j\,C_j$ to the bath amplitude
    $\phi_j$ of the site, which is what all earlier steps have sent there,

    $$
    \phi_i^{(m)} = \sum_{l < m}\sum_j U_{\mathbf{n}_i - \mathbf{n}_j}\bigl((m - l)\,dt\bigr)\, e_j^{(l)}, \qquad
    U_{\mathbf{r}}(t) = e^{-\kappa t/2} \prod_\alpha \frac{1}{L_\alpha} \sum_k e^{i k r_\alpha + 2 i J t \cos k} .
    $$

    So the other sites need not be followed: the cost $O(n_\mathrm{steps}^2 N_e^2)$ hardly depends on the lattice.

    Parameters
    ----------
    shape : tuple of int
        Number of sites along every axis. An axis with two sites has two bonds between them, one with one site none.
    positions : Array
        Integer sites of the emitters, shape `(N_e, len(shape))`, all different.
    amplitudes : Array
        Initial amplitudes $C_j(0)$, shape `(N_e,)`.
    coupling, detuning : Array or float
        $g_j$ and $\Delta_j$, equal for all emitters or of shape `(N_e,)`. A loss rate $\gamma$ of an emitter is the
        detuning $-i\gamma/2$.
    dt : float
        Time step.
    n_steps : int
        Number of steps.
    J, bath_loss : float
        Hopping and loss rate $\kappa$ of the bath.
    """
    shape = tuple(shape)
    positions = np.reshape(positions, (-1, len(shape))) % np.array(shape)
    if len(np.unique(positions, axis=0)) < len(positions):
        raise ValueError("Two emitters sit on the same site.")
    amplitudes, dt, J, bath_loss = map(jnp.asarray, (amplitudes, dt, J, bath_loss))
    if amplitudes.shape != (len(positions),):
        raise ValueError(f"Expected one amplitude for each of the {len(positions)} emitters.")
    # The compiled loop gets only the propagators between the emitters, so the same program serves every lattice.
    waves = _ring_propagators(shape, dt * jnp.arange(1, n_steps + 1), J, bath_loss)
    distances = (positions[:, None] - positions) % np.array(shape)
    kernel = math.prod(wave[:, distances[..., axis]] for axis, wave in enumerate(waves))
    evolved = _evolve_emitters(jnp.moveaxis(kernel, 0, 1), amplitudes, coupling, detuning, dt)
    return EmitterTrajectory(shape, jnp.asarray(positions), dt, J, bath_loss, *evolved)


__all__ = [
    "ChainBath",
    "EmitterTrajectory",
    "SquareBath",
    "evolve_emitters",
    "evolve_four_emitter_subradiant_exact",
    "four_emitter_subradiant_self_energy_2d",
    "four_emitter_subradiant_steady_amplitude",
    "subradiant_pole_2d_diagonal",
    "subradiant_rate_2d_asymptotic",
]
