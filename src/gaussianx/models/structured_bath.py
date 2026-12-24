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
- `evolve_emitters_1d_lattice`, `evolve_emitters_2d_lattice` and `evolve_emitter_batch_2d` propagate one excitation
  on a finite periodic lattice with FFTs.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import replace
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
      \frac{\sin^2(2 n q_x)\,\sin^2(2 n q_y)}{z + 4J\cos q_x \cos q_y},
    \qquad \mathrm{Im}\,z > 0 .
    $$

    The integral over $q_y$ is $\frac{\pi}{2 s}(1 - y^{4n})$ with the root $s$ and the ratio $y$ of a chain of hopping
    $2J\cos q_x$. The other one uses Gauss–Legendre quadrature. A bath loss $\kappa$ enters as $z + i\kappa/2$.
    """
    half_pi = 0.5 * math.pi
    breakpoints = np.array([0.0, 0.4, 0.8, 1.2, half_pi - 0.1, half_pi - 0.02, half_pi - 3e-3, half_pi - 3e-4, half_pi])
    grid = quadrature.QuadratureGrid.composite_gauss_legendre(breakpoints, 32)
    z = jnp.asarray(z)[..., None] + 0j
    hopping = 2 * J * jnp.cos(grid.nodes)
    root = lattice.chain_branch_sqrt(z, hopping)
    ratio = lattice.chain_decay_ratio(z, root, hopping)
    integrand = jnp.sin(2 * n * grid.nodes) ** 2 * (1 - ratio ** (4 * n)) / root
    return 4 * g**2 / jnp.pi * jnp.sum(integrand * grid.weights, axis=-1)


def four_emitter_subradiant_steady_amplitude(n: Array | int, g: Array | float, J: Array | float = 1.0) -> Array:
    r"""Late-time amplitude $C_{4,-}(\infty) = (1 + g^2 n^2/J^2)^{-1}$ (`1705.06673v3` Eq. 6, `1705.06677v3` Eq. 62)."""
    return 1 / (1 + (jnp.asarray(g) * n / J) ** 2)


def evolve_four_emitter_subradiant_exact(
    n: int, g: float, t_grid: Array, *, J: float = 1.0, kappa: float = 0.0
) -> Array:
    r"""Exact amplitude $C_{4,-}(t)$ of the subradiant state of four emitters, with a bath loss $\kappa$.

    With $G_4(z) = 1/(z - \Sigma_{4,-}(z + i\kappa/2))$ analytic in the upper half plane and
    $\mathrm{Im}\,G_4$ even in $E$ (`1705.06677`, Figs. 13 and 15),

    $$
    C_{4,-}(t) = R_4\,\delta_{\kappa,0} - \frac{2}{\pi}\int_0^\infty dE\,
    \mathrm{Im}\,G_4(E + i0^+)\cos(Et),
    $$

    evaluated with `gaussianx.quadrature.filon_cosine`, so there are no finite-size
    reflections and no aliasing at long times. The residue $R_4$ of Eq. (62) enters
    analytically for $\kappa = 0$; $C_{4,-}(0) = 1$ holds to about $10^{-6}$ for $gn \ll J$
    and $10^{-4}$ at $gn = 0.4J$.
    """
    r4 = four_emitter_subradiant_steady_amplitude(n, g, J)
    # To first order in kappa the pole sits at -i*width with residue R_4. Its Lorentzian
    # is subtracted from the spectral function and added back as R_4 exp(-width t), which
    # is exact for any choice of width and leaves a remainder that the grid resolves.
    width = 0.5 * kappa * (1.0 - r4)
    # The energy nodes are static quadrature data and are laid out on the host.
    if kappa == 0.0:
        edges = np.geomspace(1e-5, 0.05, 80)
        nodes = J * np.concatenate([edges, np.linspace(0.05, 3.95, 700), 4.0 - edges])
        offset = 1e-12j * J
    else:
        step = min(0.125 * kappa, 2e-3 * J)
        nodes = np.concatenate([
            [0.0],
            np.geomspace(1e-3 * float(width), 4.0 * J, 4000),
            np.arange(step, 4.2 * J, step),
            np.geomspace(4.2 * J, 400.0 * J, 400),
        ])
        offset = 0.5j * kappa
    energies = jnp.asarray(np.unique(nodes))
    sigma = four_emitter_subradiant_self_energy_2d(energies + offset, g, J, n=n)
    lorentzian = r4 / (energies + 1j * width + (offset if kappa == 0.0 else 0.0))
    rho = -(2.0 / jnp.pi) * jnp.imag(1.0 / (energies - sigma) - lorentzian)
    t = jnp.asarray(t_grid)
    return r4 * jnp.exp(-width * t) + quadrature.filon_cosine(energies, rho, t) + 0j


# ---------------------------------------------------------------------------
# Real-time evolution on finite lattices
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class EmitterConfig:
    r"""Configuration of $N_e$ two-level quantum emitters coupled locally to a bath.

    Parameters
    ----------
    positions : tuple[tuple[int, ...], ...]
        Discrete lattice coordinates $\mathbf{n}_j$ of each emitter (static).
    detunings : Array
        Emitter detunings $\Delta_j = \omega_{e,j} - \omega_a$ of shape `(N_e,)`.
    couplings : Array
        Local emitter–bath couplings $g_j$ of shape `(N_e,)`.
    initial_amplitudes : Array
        Initial single-excitation emitter amplitudes $C_j(0)$ of shape `(N_e,)`.
    bath_loss : Array
        Homogeneous bath mode loss rate $\kappa \ge 0$ (non-Hermitian $-i\kappa/2$).
    emitter_loss : Array
        Homogeneous emitter Markovian loss rate $\Gamma^* \ge 0$ (non-Hermitian $-i\Gamma^*/2$).
    """

    positions: tuple[tuple[int, ...], ...] = field(metadata={"static": True})
    detunings: Array
    couplings: Array
    initial_amplitudes: Array
    bath_loss: Array = field(default_factory=lambda: jnp.asarray(0.0))
    emitter_loss: Array = field(default_factory=lambda: jnp.asarray(0.0))

    @property
    def n_emitters(self) -> int:
        return len(self.positions)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class EmitterDynamicsResult:
    r"""Real-time single-excitation dynamics of emitters and bath field.

    Attributes
    ----------
    t_grid : Array
        Sampled time points of shape `(n_times,)`.
    emitter_amplitudes : Array
        Complex emitter probability amplitudes $C_j(t)$ of shape `(n_times, N_e)`.
    emitter_populations : Array
        Total excited emitter probabilities $|C_j(t)|^2$ of shape `(n_times, N_e)`.
    collective_amplitude : Array
        Projection $\sum_j C_j^*(0)\, C_j(t)$ onto the initial emitter state, shape `(n_times,)`.
    collective_population : Array
        Survival probability $|\langle \Phi_0 | \Psi(t) \rangle|^2$, shape `(n_times,)`.
    final_bath_real : Array
        Final real-space bath field $C_{\mathbf{n}}(t_{\mathrm{final}})$.
    final_bath_k : Array
        Final momentum-space bath field $C_{\mathbf{k}}(t_{\mathrm{final}})$ (FFT order).
    norm_history : Array
        Total state norm squared $\sum_j |C_j(t)|^2 + \sum_{\mathbf{n}} |C_{\mathbf{n}}(t)|^2$
        at each time step, shape `(n_times,)`.
    """

    t_grid: Array
    emitter_amplitudes: Array
    emitter_populations: Array
    collective_amplitude: Array
    collective_population: Array
    final_bath_real: Array
    final_bath_k: Array
    norm_history: Array


def _square_band(Lx: int, Ly: int, J: Array | float) -> Array:
    """The band of an `Lx` by `Ly` periodic lattice in FFT order."""
    return J * lattice.dispersion_cubic((Lx, Ly)).reshape(Lx, Ly)


def _substeps(t: np.ndarray, dt: float) -> tuple[int, Array]:
    """Steps per output interval, equal for all intervals, and their sizes, so that no step exceeds `dt`."""
    _, counts = dynamics.substeps(t, dt)
    n_sub = max(1, int(counts.max(initial=1)))
    return n_sub, jnp.asarray(np.diff(t) / n_sub)


@partial(jax.jit, static_argnames=("n_sub", "record_bath"))
def _strang_trajectory(
    band: Array,
    sites: tuple[Array, Array],
    detunings: Array,
    couplings: Array,
    c0: Array,
    hs: Array,
    *,
    n_sub: int,
    record_bath: bool = False,
) -> tuple[Array, tuple[Array, Array, Array | None]]:
    r"""Strang split-step trajectory of emitters on a periodic lattice (`1705.06677v3` Eq. 4).

    Each output interval takes `n_sub` steps of size `hs[i]`: half a step of the bath and
    emitter phases, the exact $2\times 2$ rotation between each emitter and its site, and
    the second half step. Returns the final bath in momentum space (unnormalized FFT) and,
    at every output time, the emitter amplitudes, the norm and, with `record_bath`, the
    bath in real space. An emitter with zero coupling and amplitude is inert, which pads a
    batch to a common emitter number.
    """

    def advance(state, h):
        half_bath = jnp.exp(-0.5j * band * h)
        half_emitters = jnp.exp(-0.5j * detunings * h)
        c_rot = jnp.cos(couplings * h)
        s_rot = -1j * jnp.sin(couplings * h)

        def step(_, state):
            c_e, psi_k = state
            c_e = half_emitters * c_e
            psi_r = jnp.fft.ifft2(half_bath * psi_k)
            local = psi_r[sites]
            psi_r = psi_r.at[sites].add(s_rot * c_e + (c_rot - 1) * local)
            c_e = half_emitters * (c_rot * c_e + s_rot * local)
            return c_e, half_bath * jnp.fft.fft2(psi_r)

        return jax.lax.fori_loop(0, n_sub, step, state)

    def observe(state):
        c_e, psi_k = state
        norm = jnp.sum(jnp.abs(c_e) ** 2) + jnp.sum(jnp.abs(psi_k) ** 2) / band.size
        return c_e, norm, jnp.fft.ifft2(psi_k) if record_bath else None

    psi_k0 = jnp.zeros(band.shape, dtype=c0.dtype)
    (_, psi_k), samples = dynamics.record_path(advance, (c0, psi_k0), hs, observe)
    return psi_k, samples


def evolve_emitter_batch_2d(
    positions: Array,
    couplings: Array,
    initial_amplitudes: Array,
    L: int,
    t_grid: Array,
    *,
    detunings: Array | None = None,
    J: float | Array = 1.0,
    dt: float = 0.2,
    batch_size: int | None = None,
) -> Array:
    r"""Collective amplitudes $\langle\Phi_0|\Phi(t)\rangle$ for a batch of emitter configurations.

    The configurations share one $L \times L$ periodic lattice and one time grid and
    run through `jax.lax.map`, `batch_size` at a time, on whichever device holds the
    arrays. Pad a configuration with fewer emitters by zero couplings and amplitudes at
    unused, distinct sites.

    Parameters
    ----------
    positions : Array
        Integer sites of shape `(B, N_e, 2)`, distinct within a configuration.
    couplings, initial_amplitudes : Array
        Shape `(B, N_e)`.
    t_grid : Array
        Increasing sample times starting at zero.
    detunings : Array, optional
        Shape `(B, N_e)`. Defaults to the band center.

    Returns
    -------
    Array
        Complex amplitudes of shape `(B, len(t_grid))`.
    """
    n_sub, hs = _substeps(np.asarray(t_grid, dtype=np.float64), dt)
    band = _square_band(L, L, J)
    couplings = jnp.asarray(couplings)
    detunings = jnp.zeros(couplings.shape) if detunings is None else jnp.asarray(detunings)

    def one(args):
        sites, delta, g, c0 = args
        _, (amplitudes, _, _) = _strang_trajectory(band, (sites[:, 0], sites[:, 1]), delta, g, c0, hs, n_sub=n_sub)
        return amplitudes @ c0.conj()

    batch = (jnp.asarray(positions) % L, detunings, couplings, jnp.asarray(initial_amplitudes) + 0j)
    return jax.lax.map(one, batch, batch_size=batch_size)


def _evolve_emitters(
    emitters: EmitterConfig, band: Array, t_grid: Array, dt: float, *, record_bath: bool = False
) -> tuple[EmitterDynamicsResult, Array | None]:
    """Evolve on the lattice of the `(Lx, Ly)` dispersion `band`."""
    t = np.asarray(t_grid, dtype=np.float64)
    n_sub, hs = _substeps(t, dt)
    if abs(t[0]) > 1e-14:
        raise ValueError(f"t_grid must start at t=0, got t_grid[0]={t[0]}.")
    sites = [(int(x) % band.shape[0], int(y) % band.shape[1]) for x, y in emitters.positions]
    if len(set(sites)) != len(sites):
        raise ValueError("The split-step evolution requires distinct emitter sites.")
    c0 = jnp.asarray(emitters.initial_amplitudes) + 0j
    psi_k, (amplitudes, norm, bath) = _strang_trajectory(
        band - 0.5j * emitters.bath_loss,
        tuple(jnp.asarray(sites).T),
        emitters.detunings - 0.5j * emitters.emitter_loss,
        jnp.asarray(emitters.couplings),
        c0,
        hs,
        n_sub=n_sub,
        record_bath=record_bath,
    )
    collective = amplitudes @ c0.conj()
    result = EmitterDynamicsResult(
        t_grid=jnp.asarray(t),
        emitter_amplitudes=amplitudes,
        emitter_populations=jnp.abs(amplitudes) ** 2,
        collective_amplitude=collective,
        collective_population=jnp.abs(collective) ** 2,
        final_bath_real=jnp.fft.ifft2(psi_k),
        # Orthonormal C_k = (1/sqrt(N)) sum_n e^{-i k.n} C_n from the unnormalized FFT.
        final_bath_k=psi_k / math.sqrt(band.size),
        norm_history=norm,
    )
    return result, bath


def evolve_emitters_2d_lattice(
    emitters: EmitterConfig, Lx: int, Ly: int, t_grid: Array, *, J: float | Array = 1.0, dt: float = 0.2
) -> EmitterDynamicsResult:
    r"""Evolution of one excitation on an $L_x \times L_y$ periodic square lattice.

    The second-order Strang splitting (`1705.06677v3` Sec. III A, Eq. 4) combines the exact diagonal evolution in
    $\mathbf{k}$ space with exact $2\times 2$ rotations between each emitter and its site. A step costs
    $O(L_x L_y \log(L_x L_y))$, and without losses it preserves the norm.

    Parameters
    ----------
    emitters : EmitterConfig
        Emitter positions (distinct sites), detunings, couplings, initial amplitudes, and optional losses.
    Lx, Ly : int
        Lattice dimensions.
    t_grid : Array
        Increasing sample times starting at zero.
    J : float or Array, optional
        Nearest-neighbor bath hopping amplitude.
    dt : float, optional
        Largest time step.
    """
    return _evolve_emitters(emitters, _square_band(Lx, Ly, J), t_grid, dt)[0]


def evolve_emitters_1d_lattice(
    emitters: EmitterConfig,
    L: int,
    t_grid: Array,
    *,
    J: float | Array = 1.0,
    dt: float = 0.05,
    record_bath: bool = False,
) -> tuple[EmitterDynamicsResult, Array | None]:
    r"""Evolution of one excitation on a periodic chain of `L` sites (`1705.06677v3` Sec. IV).

    With `record_bath=True` the second result is the bath amplitude at all times, of shape
    `(n_times, L)` (used for `1705.06677` Fig. 5b), otherwise `None`.
    """
    # The chain is a lattice with one transverse site, whose constant energy -2J the dispersion leaves out.
    band = J * lattice.dispersion_cubic((L,))[:, None]
    chain = replace(emitters, positions=tuple((p[0], 0) for p in emitters.positions))
    res, bath = _evolve_emitters(chain, band, t_grid, dt, record_bath=record_bath)
    res = replace(res, final_bath_real=res.final_bath_real[:, 0], final_bath_k=res.final_bath_k[:, 0])
    return res, None if bath is None else bath[..., 0]


def directional_emission_plaquette(
    Delta: float | Array,
    g: float | Array,
    *,
    J: float | Array = 1.0,
    n: int = 3,
    phases: Sequence[complex] = (1.0, -1.0, 1.0, -1.0),
    L: int = 256,
    t_grid: Array,
    kappa: float | Array = 0.0,
    dt: float = 0.2,
) -> EmitterDynamicsResult:
    r"""Evolution of four emitters at $(2n, 0), (0, 2n), (2n, 4n), (4n, 2n)$.

    It is shown in Fig. 3 of `1705.06673` and Fig. 13 of `1705.06677`. The center of the plaquette is shifted to
    $(L/2, L/2)$ on an $L \times L$ periodic lattice.
    `phases=(1, -1, 1, -1)` prepares the perfectly subradiant bound state in the continuum
    $|\Phi_{4,-}\rangle$ that traps photons inside the diamond; `phases=(1, 1, 1, 1)`
    prepares the superradiant state $|\Phi_{4,+}\rangle$ radiating into eight quasi-1D
    diagonal beams.
    """
    c = L // 2
    amplitudes = jnp.asarray(phases, dtype=complex)
    emitters = EmitterConfig(
        positions=tuple((c + dx, c + dy) for dx, dy in ((0, -2 * n), (-2 * n, 0), (0, 2 * n), (2 * n, 0))),
        detunings=jnp.full(4, Delta),
        couplings=jnp.full(4, g),
        initial_amplitudes=amplitudes / jnp.linalg.norm(amplitudes),
        bath_loss=jnp.asarray(kappa),
    )
    return evolve_emitters_2d_lattice(emitters, L, L, t_grid, J=J, dt=dt)


def diagonal_emission_fraction(
    bath_field: Array,
    center: tuple[int, int] | None = None,
    *,
    half_angle_deg: float = 15.0,
    exclude_radius: float = 3.0,
) -> Array:
    r"""Fraction of emitted bath photon weight $|\psi_{\mathbf{n}}|^2$ within $\pm\theta$ of the $\pm\hat{x}\pm\hat{y}$ diagonals."""
    field = jnp.asarray(bath_field)
    Lx, Ly = field.shape
    cx, cy = (Lx // 2, Ly // 2) if center is None else center
    # Signed periodic displacements in [-L/2, L/2)
    dx = ((jnp.arange(Lx) - cx + Lx // 2) % Lx) - Lx // 2
    dy = ((jnp.arange(Ly) - cy + Ly // 2) % Ly) - Ly // 2
    DX, DY = jnp.meshgrid(dx, dy, indexing="ij")
    r2 = DX * DX + DY * DY
    outside = r2 >= exclude_radius * exclude_radius
    # Angle from nearest diagonal (45, 135, -135, -45 deg): |abs(DX) - abs(DY)| / (abs(DX) + abs(DY)) = tan(|phi - pi/4|)
    adx, ady = jnp.abs(DX).astype(jnp.float64), jnp.abs(DY).astype(jnp.float64)
    tan_dev = jnp.abs(adx - ady) / jnp.maximum(adx + ady, 1e-12)
    in_cone = outside & (tan_dev <= math.tan(math.radians(half_angle_deg)))
    prob = jnp.abs(field) ** 2
    tot = jnp.sum(jnp.where(outside, prob, 0.0))
    return jnp.sum(jnp.where(in_cone, prob, 0.0)) / jnp.maximum(tot, 1e-30)


__all__ = [
    "ChainBath",
    "EmitterConfig",
    "EmitterDynamicsResult",
    "SquareBath",
    "diagonal_emission_fraction",
    "directional_emission_plaquette",
    "evolve_emitter_batch_2d",
    "evolve_emitters_1d_lattice",
    "evolve_emitters_2d_lattice",
    "evolve_four_emitter_subradiant_exact",
    "four_emitter_subradiant_self_energy_2d",
    "four_emitter_subradiant_steady_amplitude",
    "subradiant_pole_2d_diagonal",
    "subradiant_rate_2d_asymptotic",
]
