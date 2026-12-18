r"""Quantum emitters coupled to 1D and 2D structured bosonic reservoirs.

Implements the non-perturbative single-excitation resolvent, bound-state,
Riemann-sheet pole, and real-time finite-lattice evolution framework of
A. González-Tudela and J. I. Cirac:

1. *Quantum Emitters in Two-dimensional Structured Reservoirs in the
   Non-Perturbative Regime*, Phys. Rev. Lett. **119**, 143602 (2017)
   ([arXiv:1705.06673](https://arxiv.org/abs/1705.06673)).
2. *Markovian and Non-Markovian Dynamics of Quantum Emitters coupled to
   Two-dimensional Structured Reservoirs*, Phys. Rev. A **96**, 043811 (2017)
   ([arXiv:1705.06677](https://arxiv.org/abs/1705.06677)).

Physical Hamiltonian in the frame rotating at the bath mode frequency $\omega_a$
($\hbar = 1$):

$$
H = \Delta \sum_{j=1}^{N_e} \sigma_{ee}^j
  - J \sum_{\langle \mathbf{n}, \mathbf{m}\rangle}
    \bigl(a_{\mathbf{m}}^\dagger a_{\mathbf{n}} + \mathrm{h.c.}\bigr)
  + g \sum_{j=1}^{N_e} \bigl(a_{\mathbf{n}_j}\sigma_{eg}^j + \mathrm{h.c.}\bigr),
$$

with tight-binding band dispersion $\omega(\mathbf{k}) = -2J(\cos k_x + \cos k_y)$
on the 2D square lattice ($\omega(\mathbf{k}) \in [-4J, 4J]$, logarithmic Van Hove
singularity at the band center $\Delta = 0$) and $\omega(k) = -2J\cos k$ on the
1D chain ($\omega(k) \in [-2J, 2J]$).

Architecture & Layer-4 reuse:

- Uses `gaussianx.lattice` for periodic 1D/2D tight-binding dispersion grids,
  `gaussianx.quadrature.QuadratureGrid` for Gauss–Legendre branch-cut and
  continuum integrals, `gaussianx.solvers` (`bisect`, `newton`, `expand_bracket`)
  for exact bound-state, unstable-pole, and Lambert-$W$ equations,
  `gaussianx.dynamics` (`rk4_step`, `gl4_step`) and
  `gaussianx.geometry.krylov` (`krylov_expm_multiply`) for Schrödinger
  propagation alongside exact $O(L_x L_y \log(L_x L_y))$ 2D-FFT spectral
  split-step evolution, and `gaussianx.fock` (`ProductSpace`, `SpinFock`,
  `BosonFock`) for exact many-body cross-checks on small lattices.
- Pure-JAX complex complete elliptic integrals $K(m)$ and $E(m)$ via the
  arithmetic–geometric mean (AGM) enable `jax.jit`, `jax.vmap`, and smooth
  Riemann-sheet analytic continuation without external SciPy dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial
import math
from typing import Sequence

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .. import dynamics, fock, lattice, quadrature, solvers
from ..geometry import krylov


EULER_GAMMA = 0.57721566490153286060651209008240243104215933593992


# ---------------------------------------------------------------------------
# Pure-JAX PyTree containers
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class StructuredBath2D:
    r"""2D periodic square-lattice bosonic reservoir descriptor.

    Parameters
    ----------
    Lx, Ly : int
        Lattice dimensions along $x$ and $y$ (static).
    J : float or Array
        Nearest-neighbor bosonic hopping amplitude $J > 0$.
    bc : str, optional
        Boundary condition tag (`"periodic"`, static).
    """

    Lx: int = field(metadata={"static": True})
    Ly: int = field(metadata={"static": True})
    J: Array = field(default_factory=lambda: jnp.asarray(1.0))
    bc: str = field(default="periodic", metadata={"static": True})

    def __post_init__(self):
        if self.Lx < 1 or self.Ly < 1:
            raise ValueError(f"Require Lx, Ly >= 1, got ({self.Lx}, {self.Ly}).")
        if self.bc != "periodic":
            raise ValueError(f"Unsupported boundary condition {self.bc!r}; expected 'periodic'.")

    @property
    def n_sites(self) -> int:
        return int(self.Lx * self.Ly)

    def k_grid(self) -> tuple[Array, Array]:
        r"""Return FFT-ordered momentum arrays `(kx, ky)` of shapes `(Lx,)` and `(Ly,)`."""
        kx = jnp.fft.fftfreq(self.Lx) * (2.0 * jnp.pi)
        ky = jnp.fft.fftfreq(self.Ly) * (2.0 * jnp.pi)
        return kx, ky

    def dispersion(self) -> Array:
        r"""Return 2D tight-binding dispersion $\omega(\mathbf{k}) = -2J(\cos k_x + \cos k_y)$ in FFT order."""
        unit_disp = lattice.dispersion_cubic((self.Lx, self.Ly), mu=0.0, J=1.0).reshape(
            self.Lx, self.Ly
        )
        return self.J * unit_disp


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
class BoundStateResult:
    r"""Exact atom–photon bound state outside the bath continuum.

    Attributes
    ----------
    energy : Array
        Bound-state energy $E_{\mathrm{BS}}$ solving $E = \Delta + \Sigma(E)$.
    gap : Array
        Distance $|E_{\mathrm{BS}}| - E_{\mathrm{edge}} > 0$ outside the band edge.
    residue : Array
        Resolvent pole residue $Z_{\mathrm{BS}} = (1 - \partial_E \Sigma(E_{\mathrm{BS}}))^{-1} \in [0, 1]$.
    exists : Array
        Boolean scalar indicating whether a discrete bound state exists outside the band.
    bath_profile : Array or None
        Real-space photon wavefunction $\psi_{\mathbf{n}}$ normalized so
        $Z_{\mathrm{BS}} + \sum_{\mathbf{n}} |\psi_{\mathbf{n}}|^2 = 1$ when `L` is supplied.
    """

    energy: Array
    gap: Array
    residue: Array
    exists: Array
    bath_profile: Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ContourDecomposition:
    r"""Exact $t = 0$ Bromwich-contour decomposition of a single- or two-emitter resolvent.

    Stores the lower/upper bound-state poles (`lbs`, `ubs`), second/third Riemann-sheet
    unstable poles (`up_ii`, `up_iii`), and lower/middle/upper branch-cut integrals
    (`bc_lower`, `bc_middle`, `bc_upper`, `bc_total`). For 1D reservoirs, `up_iii` and
    `bc_middle` vanish identically.
    """

    lbs_energy: Array
    lbs_residue: Array
    lbs_exists: Array
    ubs_energy: Array
    ubs_residue: Array
    ubs_exists: Array
    up_ii_pole: Array
    up_ii_residue: Array
    up_ii_valid: Array
    up_iii_pole: Array
    up_iii_residue: Array
    up_iii_valid: Array
    bc_lower: Array
    bc_middle: Array
    bc_upper: Array
    bc_total: Array

    @property
    def sum_rule_total(self) -> Array:
        r"""Sum of all pole residues and branch-cut contributions (equals $1$ identically at $t = 0$)."""
        return (
            self.lbs_residue
            + self.ubs_residue
            + self.up_ii_residue
            + self.up_iii_residue
            + self.bc_total
        )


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


# ---------------------------------------------------------------------------
# Pure-JAX complex complete elliptic integrals via AGM
# ---------------------------------------------------------------------------


def complete_elliptic_ke(
    m: Array | complex | float,
    *,
    b0: Array | complex | float | None = None,
    one_minus_m: Array | complex | float | None = None,
    n_iter: int = 20,
) -> tuple[Array, Array]:
    r"""Pure-JAX complete elliptic integrals $K(m)$ and $E(m)$ via the AGM.

    Evaluates

    $$
    K(m) = \int_0^{\pi/2} \frac{d\phi}{\sqrt{1 - m\sin^2\phi}},
    \qquad
    E(m) = \int_0^{\pi/2} \sqrt{1 - m\sin^2\phi}\,d\phi
    $$

    for real or complex parameter $m \in \mathbb{C} \setminus [1, \infty)$ using
    the arithmetic–geometric mean iteration $a_{k+1} = \frac{1}{2}(a_k + b_k)$,
    $b_{k+1} = \sqrt{a_k}\sqrt{b_k}$, initialized with $a_0 = 1$ and
    $b_0 = \sqrt{1 - m}$ ($\mathrm{Re}\,b_0 \ge 0$). Passing `one_minus_m` avoids
    catastrophic cancellation as $m \to 1$; passing `b0` selects a smooth analytic
    branch across negative real $1 - m$.
    """
    m_c = jnp.asarray(m, dtype=jnp.complex128)
    a0 = jnp.ones_like(m_c)
    if b0 is not None:
        b_init = jnp.broadcast_to(jnp.asarray(b0, dtype=jnp.complex128), m_c.shape)
    elif one_minus_m is not None:
        om_c = jnp.broadcast_to(jnp.asarray(one_minus_m, dtype=jnp.complex128), m_c.shape)
        b_init = jnp.sqrt(om_c)
    else:
        b_init = jnp.sqrt(1.0 - m_c)

    c2_sum0 = 0.5 * m_c

    def body(i, carry):
        a_c, b_c, s_c = carry
        a_n = 0.5 * (a_c + b_c)
        b_n = jnp.sqrt(a_c) * jnp.sqrt(b_c)
        c_n = 0.5 * (a_c - b_c)
        s_n = s_c + jnp.ldexp(jnp.ones((), dtype=jnp.float64), i) * (c_n * c_n)
        return (a_n, b_n, s_n)

    a_fin, _, s_fin = jax.lax.fori_loop(0, n_iter, body, (a0, b_init, c2_sum0))
    K = (0.5 * jnp.pi) / a_fin
    E = K * (1.0 - s_fin)
    return K, E


def _ke_sheet_2d(z: Array, J: Array, sheet: int) -> tuple[Array, Array]:
    r"""Evaluate $(K^{(s)}(m), E^{(s)}(m))$ on Riemann sheet $s \in \{1, 2, 3\}$ for $m = (4J/z)^2$.

    Uses $b_0 = \mp 4J/z$ for $K(1 - m)$ and $E(1 - m)$ on sheets II and III so that
    analytic continuation stays smooth right up to the negative imaginary axis
    $\mathrm{Re}(z) = 0^\mp, \mathrm{Im}(z) < 0$ (Eq. 34 and Sec. V B of `1705.06677v3`).
    """
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    J_c = jnp.asarray(J, dtype=jnp.complex128)
    u = (4.0 * J_c) / z_c
    m = u * u
    om = 1.0 - m
    K_m, E_m = complete_elliptic_ke(m, one_minus_m=om)
    if sheet == 1:
        return K_m, E_m
    if sheet not in (2, 3):
        raise ValueError(f"sheet must be 1, 2, or 3; got {sheet}.")
    b0 = -u if sheet == 2 else u
    K_1m, E_1m = complete_elliptic_ke(om, b0=b0)
    sgn = 1.0 if sheet == 2 else -1.0
    K_s = K_m + (sgn * 2.0j) * K_1m
    E_s = E_m + (sgn * 2.0j) * (K_1m - E_1m)
    return K_s, E_s


def lambert_w0(x: Array | float) -> Array:
    r"""Principal real branch $W_0(x)$ of the Lambert $W$ function for $x \ge 0$ via `solvers.bisect`.

    Solves $w e^w = x$ in pure JAX (`jit`/`vmap`/`grad` compatible).
    """
    x_arr = jnp.asarray(x, dtype=jnp.float64)

    def _solve_one(xv):
        def f(w, x_arg):
            return w * jnp.exp(w) - x_arg

        hi = jnp.maximum(jnp.log1p(jnp.maximum(xv, 0.0)) + 1.0, 1.0)
        w_sol, _, _ = solvers.bisect(f, 0.0, hi, xv, xtol=1e-14)
        return jnp.where(xv <= 0.0, 0.0, w_sol)

    if x_arr.ndim == 0:
        return _solve_one(x_arr)
    flat = x_arr.ravel()
    return jax.vmap(_solve_one)(flat).reshape(x_arr.shape)


# ---------------------------------------------------------------------------
# Dispersions, group velocities, and densities of states
# ---------------------------------------------------------------------------


def bath_dispersion_1d(k: Array | float, J: float | Array = 1.0) -> Array:
    r"""1D tight-binding dispersion $\omega(k) = -2J\cos k \in [-2J, 2J]$."""
    return -2.0 * jnp.asarray(J) * jnp.cos(jnp.asarray(k))


def bath_dos_1d(E: Array | float, J: float | Array = 1.0) -> Array:
    r"""1D thermodynamic-limit density of states $D_{1\mathrm{D}}(E) = \frac{\Theta(2J - |E|)}{\pi\sqrt{4J^2 - E^2}}$."""
    E_a = jnp.asarray(E, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    inside = jnp.abs(E_a) < 2.0 * J_a
    safe = jnp.where(inside, 4.0 * J_a * J_a - E_a * E_a, 1.0)
    return jnp.where(inside, 1.0 / (jnp.pi * jnp.sqrt(safe)), 0.0)


def bath_dispersion_2d(
    kx: Array | float, ky: Array | float, J: float | Array = 1.0
) -> Array:
    r"""2D square-lattice dispersion $\omega(\mathbf{k}) = -2J(\cos k_x + \cos k_y) \in [-4J, 4J]$."""
    return -2.0 * jnp.asarray(J) * (jnp.cos(jnp.asarray(kx)) + jnp.cos(jnp.asarray(ky)))


def bath_group_velocity_2d(
    kx: Array | float, ky: Array | float, J: float | Array = 1.0
) -> tuple[Array, Array]:
    r"""2D group velocity $\mathbf{v}_g(\mathbf{k}) = \nabla_{\mathbf{k}}\omega(\mathbf{k}) = 2J(\sin k_x, \sin k_y)$."""
    J_a = jnp.asarray(J)
    return 2.0 * J_a * jnp.sin(jnp.asarray(kx)), 2.0 * J_a * jnp.sin(jnp.asarray(ky))


def bath_dos_2d(E: Array | float, J: float | Array = 1.0) -> Array:
    r"""Exact 2D square-lattice density of states $D_{2\mathrm{D}}(E)$ in the thermodynamic limit.

    For $|E| < 4J$ ($E \neq 0$):

    $$
    D_{2\mathrm{D}}(E) = \frac{1}{2\pi^2 J}\,K\!\left(1 - \left(\frac{E}{4J}\right)^2\right),
    $$

    with constant band-edge value $D_{2\mathrm{D}}(\pm 4J^\mp) = \frac{1}{4\pi J}$ and
    logarithmic Van Hove divergence $D_{2\mathrm{D}}(E) \sim \frac{1}{2\pi^2 J}\ln\frac{16J}{|E|}$
    at the band center $E = 0$.
    """
    E_a = jnp.asarray(E, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    inside = (jnp.abs(E_a) < 4.0 * J_a) & (jnp.abs(E_a) > 0.0)
    x = jnp.where(inside, (E_a / (4.0 * J_a)) ** 2, 0.5)
    K_om, _ = complete_elliptic_ke(1.0 - x, one_minus_m=x)
    val = jnp.real(K_om) / (2.0 * jnp.pi * jnp.pi * J_a)
    return jnp.where(inside, val, jnp.where(jnp.abs(E_a) == 0.0, jnp.inf, 0.0))


# ---------------------------------------------------------------------------
# Exact 1D and 2D self-energies on Riemann sheets I, II, III
# ---------------------------------------------------------------------------


def bath_self_energy_1d(
    z: Array | complex | float,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    r: int = 0,
    sheet: int = 1,
) -> Array:
    r"""Exact 1D chain self-energy $\Sigma_{12,1\mathrm{D}}^{(s)}(z; r)$ on Riemann sheet $s \in \{1, 2\}$.

    Evaluates

    $$
    \Sigma_{12,1\mathrm{D}}(z; r)
    = \frac{g^2}{2\pi}\int_{-\pi}^{\pi} dk\,\frac{e^{ikr}}{z + 2J\cos k}
    = \frac{g^2}{s(z)}\left(\frac{-z + s(z)}{2J}\right)^{|r|},
    $$

    where $s(z) = \pm \sqrt{z - 2J}\sqrt{z + 2J}$ ($+$ on sheet I with cut on $[-2J, 2J]$,
    $-$ on sheet II analytically continued from the upper half-plane across $(-2J, 2J)$).
    """
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    g2 = jnp.asarray(g, dtype=jnp.complex128) ** 2
    J_c = jnp.asarray(J, dtype=jnp.complex128)
    s = jnp.sqrt(z_c - 2.0 * J_c) * jnp.sqrt(z_c + 2.0 * J_c)
    if sheet == 2:
        s = -s
    elif sheet != 1:
        raise ValueError(f"1D sheet must be 1 or 2; got {sheet}.")
    y_in = (-z_c + s) / (2.0 * J_c)
    n_abs = abs(int(r))
    if n_abs == 0:
        return g2 / s
    return (g2 / s) * (y_in**n_abs)


def bath_dself_energy_1d(
    z: Array | complex | float,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    r: int = 0,
    sheet: int = 1,
) -> Array:
    r"""Exact complex derivative $\partial_z \Sigma_{12,1\mathrm{D}}^{(s)}(z; r)$."""
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    g2 = jnp.asarray(g, dtype=jnp.complex128) ** 2
    J_c = jnp.asarray(J, dtype=jnp.complex128)
    s = jnp.sqrt(z_c - 2.0 * J_c) * jnp.sqrt(z_c + 2.0 * J_c)
    if sheet == 2:
        s = -s
    elif sheet != 1:
        raise ValueError(f"1D sheet must be 1 or 2; got {sheet}.")
    y_in = (-z_c + s) / (2.0 * J_c)
    n_abs = abs(int(r))
    # ds/dz = z / s; dy_in/dz = (-1 + z/s)/(2J) = (z - s)/(2Js) = -y_in / s
    # d/dz [g^2 / s * y_in^n] = g^2 * y_in^n * (-z/s^3 - n/s^2)
    base = g2 * (-z_c / (s**3) - n_abs / (s**2))
    if n_abs == 0:
        return base
    return base * (y_in**n_abs)


def two_emitter_self_energy_1d(
    z: Array | complex | float,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    r: int = 1,
    parity: int = 1,
    sheet: int = 1,
) -> Array:
    r"""1D collective symmetric (`parity=+1`) or antisymmetric (`parity=-1`) self-energy $\Sigma_\pm = \Sigma_e \pm \Sigma_{12}$."""
    sgn = 1.0 if parity >= 0 else -1.0
    return bath_self_energy_1d(z, g, J, r=0, sheet=sheet) + sgn * bath_self_energy_1d(
        z, g, J, r=r, sheet=sheet
    )


def bath_self_energy_2d(
    z: Array | complex | float,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    r: tuple[int, int] = (0, 0),
    sheet: int = 1,
    n_quad: int = 64,
) -> Array:
    r"""Exact 2D square-lattice self-energy $\Sigma_{12}^{(s)}(z; \mathbf{r})$ on sheet $s \in \{1, 2, 3\}$.

    Evaluates

    $$
    \Sigma_{12}(z; \mathbf{r})
    = \frac{g^2}{(2\pi)^2} \iint_{[-\pi, \pi]^2} d^2\mathbf{k}\,
      \frac{e^{i\mathbf{k}\cdot\mathbf{r}}}{z + 2J(\cos k_x + \cos k_y)}.
    $$

    Closed-form complete elliptic integral expressions (Eqs. 32, 34 and 43–46 of
    `1705.06677v3`) are used on all three Riemann sheets for:

    - $\mathbf{r} = (0, 0)$: $\Sigma_e(z) = \frac{2g^2}{\pi z} K^{(s)}(m)$, $m = (4J/z)^2$.
    - $|\mathbf{r}|_1 = 1$ (nearest neighbor $(1, 0)$ and $C_4$ equivalents):
      $\Sigma_{12}(z; (1, 0)) = \frac{1}{4J}(g^2 - z\Sigma_e(z))$.
    - Diagonal $|r_x| = |r_y| = n \ge 1$: exact Morita–Horiguchi three-term
      recursion starting from $n = 0$ and $n = 1$:
      $\Sigma_{12}(z; (1, 1)) = \frac{2g^2}{\pi z}\big[(\frac{2}{m} - 1)K^{(s)}(m) - \frac{2}{m}E^{(s)}(m)\big]$.

    For general off-diagonal $\mathbf{r}$ on sheet I, evaluates the exact 1D
    reduced Gauss–Legendre integral over the rotated Brillouin zone.
    """
    rx, ry = abs(int(r[0])), abs(int(r[1]))
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    g2 = jnp.asarray(g, dtype=jnp.complex128) ** 2
    J_c = jnp.asarray(J, dtype=jnp.complex128)
    u = (4.0 * J_c) / z_c
    m = u * u

    if rx == 0 and ry == 0:
        K_s, _ = _ke_sheet_2d(z_c, J_c, sheet)
        return (2.0 * g2 / (jnp.pi * z_c)) * K_s

    if (rx == 1 and ry == 0) or (rx == 0 and ry == 1):
        K_s, _ = _ke_sheet_2d(z_c, J_c, sheet)
        se = (2.0 * g2 / (jnp.pi * z_c)) * K_s
        return (g2 - z_c * se) / (4.0 * J_c)

    if rx == ry:
        n = rx
        K_s, E_s = _ke_sheet_2d(z_c, J_c, sheet)
        pref = (2.0 * g2) / (jnp.pi * z_c)
        s0 = pref * K_s
        alpha = 2.0 / m - 1.0
        s1 = pref * (alpha * K_s - (2.0 / m) * E_s)
        if n == 1:
            return s1
        prev2, prev1 = s0, s1
        for k in range(1, n):
            nxt = (
                (4.0 * k / (2.0 * k + 1.0)) * alpha * prev1
                - ((2.0 * k - 1.0) / (2.0 * k + 1.0)) * prev2
            )
            prev2, prev1 = prev1, nxt
        return prev1

    if sheet != 1:
        raise NotImplementedError(
            f"Sheet {sheet} analytic continuation is implemented for (0,0), (1,0)/(0,1), and diagonal (n,n); got r={r}."
        )
    # General sheet-I r=(rx, ry): integrate ky analytically via exact 1D resolvent
    # and use composite Gauss-Legendre in kx to resolve any near-real branch points.
    n_panels = 8
    bps = np.linspace(0.0, math.pi, n_panels + 1)
    gl = quadrature.QuadratureGrid.composite_gauss_legendre(bps, max(16, n_quad // 2))
    kx = jnp.asarray(gl.nodes, dtype=jnp.float64)
    wx = jnp.asarray(gl.weights, dtype=jnp.float64)
    z_eff = z_c[..., None] + 2.0 * J_c * jnp.cos(kx)
    s_y = jnp.sqrt(z_eff - 2.0 * J_c) * jnp.sqrt(z_eff + 2.0 * J_c)
    y_in = (-z_eff + s_y) / (2.0 * J_c)
    inner = (g2 / s_y) * (y_in**ry)
    return jnp.sum(inner * jnp.cos(kx * rx) * wx, axis=-1) / jnp.pi


def bath_self_energy_2d_retarded(
    E: Array | float,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    r: tuple[int, int] = (0, 0),
) -> Array:
    r"""Exact retarded 2D self-energy $\Sigma_{12}(E + i0^+; \mathbf{r})$ on the real axis.

    Avoids any finite $\epsilon$ broadening by evaluating the exact real-argument
    elliptic-integral limit inside $|E| < 4J$ and outside $|E| > 4J$.
    """
    E_a = jnp.asarray(E, dtype=jnp.float64)
    g2 = jnp.asarray(g, dtype=jnp.float64) ** 2
    J_a = jnp.asarray(J, dtype=jnp.float64)
    rx, ry = abs(int(r[0])), abs(int(r[1]))

    inside = jnp.abs(E_a) < 4.0 * J_a
    # Inside band: x = (E / (4J))^2 in (0, 1)
    x_in = jnp.where(inside, jnp.clip((E_a / (4.0 * J_a)) ** 2, 1e-30, 1.0 - 1e-15), 0.5)
    K_x, E_x = complete_elliptic_ke(x_in, one_minus_m=1.0 - x_in)
    K_omx, E_omx = complete_elliptic_ke(1.0 - x_in, one_minus_m=x_in)
    sgn_E = jnp.where(E_a >= 0.0, 1.0, -1.0)
    # Sigma_e(E + i0^+) = (g^2 / (2 pi J)) [sgn(E) K(x) - i K(1 - x)]
    se_in = (g2 / (2.0 * jnp.pi * J_a)) * (sgn_E * jnp.real(K_x) - 1.0j * jnp.real(K_omx))

    # Outside band: m = (4J / E)^2 in (0, 1)
    E_out = jnp.where(inside, 5.0 * J_a, E_a)
    m_out = (4.0 * J_a / E_out) ** 2
    om_out = jnp.clip(1.0 - m_out, 1e-30, 1.0)
    K_out, E_out_ell = complete_elliptic_ke(m_out, one_minus_m=om_out)
    se_out = ((2.0 * g2) / (jnp.pi * E_out)) * jnp.real(K_out) + 0.0j

    se = jnp.where(inside, se_in, se_out)
    if rx == 0 and ry == 0:
        return se

    if (rx == 1 and ry == 0) or (rx == 0 and ry == 1):
        return (g2 - E_a * se) / (4.0 * J_a)

    if rx == 1 and ry == 1:
        # Exact E(1/x -/+ i0^+) = (1/sqrt(x)) [E(x) - (1-x)K(x) +/- i (E(1-x) - x K(1-x))]
        # Inside band: (2/m - 1) K(m) - (2/m) E(m) with m = 1/x, E = sgn_E * 4J sqrt(x):
        # 2g^2/(pi E) * [(2x - 1) sqrt(x)(K_x - i sgn_E K_omx) - 2 sqrt(x) (E_x - (1-x)K_x + i sgn_E (E_omx - x K_omx))]
        # = (g^2 / (2 pi J)) * [sgn_E * (K_x - 2 E_x) + i * (K_omx - 2 E_omx)]!
        s11_in = (g2 / (2.0 * jnp.pi * J_a)) * (
            sgn_E * (jnp.real(K_x) - 2.0 * jnp.real(E_x))
            + 1.0j * (jnp.real(K_omx) - 2.0 * jnp.real(E_omx))
        )
        s11_out = ((2.0 * g2) / (jnp.pi * E_out)) * (
            (2.0 / m_out - 1.0) * jnp.real(K_out) - (2.0 / m_out) * jnp.real(E_out_ell)
        ) + 0.0j
        return jnp.where(inside, s11_in, s11_out)

    # Fallback via small positive imaginary part
    return bath_self_energy_2d(E_a + 1e-12j, g, J, r=r, sheet=1)


def bath_dself_energy_2d(
    z: Array | complex | float,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    r: tuple[int, int] = (0, 0),
    sheet: int = 1,
) -> Array:
    r"""Complex derivative $\partial_z \Sigma_{12}^{(s)}(z; \mathbf{r})$ on Riemann sheet $s \in \{1, 2, 3\}$.

    Uses the exact closed-form identity
    $\partial_z \Sigma_e^{(s)}(z) = -\frac{2 g^2}{\pi z^2} \frac{E^{(s)}(m)}{1 - m}$
    for $\mathbf{r} = (0, 0)$ and holomorphic complex-step / central differentiation
    for $\mathbf{r} \neq (0, 0)$.
    """
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    g2 = jnp.asarray(g, dtype=jnp.complex128) ** 2
    J_c = jnp.asarray(J, dtype=jnp.complex128)
    rx, ry = abs(int(r[0])), abs(int(r[1]))

    if rx == 0 and ry == 0:
        m = (4.0 * J_c / z_c) ** 2
        _, E_s = _ke_sheet_2d(z_c, J_c, sheet)
        return -(2.0 * g2 / (jnp.pi * z_c * z_c)) * E_s / (1.0 - m)

    if (rx == 1 and ry == 0) or (rx == 0 and ry == 1):
        se = bath_self_energy_2d(z_c, g, J, r=(0, 0), sheet=sheet)
        dse = bath_dself_energy_2d(z_c, g, J, r=(0, 0), sheet=sheet)
        return -(se + z_c * dse) / (4.0 * J_c)

    # Holomorphic derivative along the imaginary/real direction scaled to |z|
    # Use a step along the imaginary axis when Re(z) is close to a vertical cut so we never cross Re(z)=0!
    h = jnp.maximum(jnp.abs(z_c) * 1e-6, 1e-11) * 1.0j
    fp = bath_self_energy_2d(z_c + h, g, J, r=r, sheet=sheet)
    fm = bath_self_energy_2d(z_c - h, g, J, r=r, sheet=sheet)
    return (fp - fm) / (2.0 * h)


def two_emitter_self_energy_2d(
    z: Array | complex | float,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    r: tuple[int, int] = (1, 1),
    parity: int = 1,
    sheet: int = 1,
) -> Array:
    r"""2D two-emitter symmetric (`parity=+1`) or antisymmetric (`parity=-1`) self-energy $\Sigma_\pm = \Sigma_e \pm \Sigma_{12}$."""
    sgn = 1.0 if parity >= 0 else -1.0
    return bath_self_energy_2d(z, g, J, r=(0, 0), sheet=sheet) + sgn * bath_self_energy_2d(
        z, g, J, r=r, sheet=sheet
    )


def four_emitter_subradiant_self_energy_2d(
    z: Array | complex | float,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    n: int = 1,
    n_quad: int = 128,
) -> Array:
    r"""Exact thermodynamic-limit 4-emitter perfect-subradiant self-energy $\Sigma_{4,-}(z)$ (unnumbered in `1705.06673v3`, Eq. 58 of `1705.06677v3`).

    Evaluates

    $$
    \Sigma_{4,-}(z)
    = \frac{4 g^2}{\pi^2}\iint_{[0, \pi]^2} dq_x\,dq_y\,
      \frac{\sin^2(2 n q_x)\,\sin^2(2 n q_y)}{z + 4J\cos q_x \cos q_y}
    $$

    for $\mathrm{Im}(z) > 0$ (including shifted $z \to z + i\kappa/2$ for homogeneous
    bath loss $\kappa > 0$) by performing the $q_y$ integral analytically via the
    exact 1D resolvent and integrating $q_x \in [0, \pi/2]$ with Gauss–Legendre
    quadrature.
    """
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    g2 = jnp.asarray(g, dtype=jnp.complex128) ** 2
    J_c = jnp.asarray(J, dtype=jnp.complex128)
    n_int = int(n)
    half_pi = 0.5 * math.pi
    bps = np.array(
        [0.0, 0.4, 0.8, 1.2, half_pi - 0.1, half_pi - 0.02, half_pi - 3e-3, half_pi - 3e-4, half_pi]
    )
    n_per = max(16, int(n_quad) // 4)
    gl = quadrature.QuadratureGrid.composite_gauss_legendre(bps, n_per)
    qx = jnp.asarray(gl.nodes, dtype=jnp.float64)
    wx = jnp.asarray(gl.weights, dtype=jnp.float64)

    # Integral over [0, pi]^2 = 2 * int_0^{pi/2} dqx sin^2(2 n qx) * int_0^pi dqy sin^2(2 n qy) / (z + a cos qy)
    # where a = 4 J cos(qx) > 0.
    # For any a > 0, (1/pi) int_0^pi sin^2(2 n qy) / (z + a cos qy) dqy
    #   = (1 / (2 s)) * (1 - y_in^{4n}),  with s = sqrt(z - a) sqrt(z + a), y_in = (-z + s) / a.
    # Since sin^2(2 n qx) is symmetric around pi/2 and the qy-integral depends only on a^2:
    # Sigma_{4,-}(z) = (4 g^2 / pi) * 2 * int_0^{pi/2} dqx sin^2(2 n qx) * (1 - y_in^{4n}) / (2 s)
    #                = (4 g^2 / pi) * int_0^{pi/2} dqx sin^2(2 n qx) * (1 - y_in^{4n}) / s.
    a = 4.0 * J_c * jnp.cos(qx)
    z_b = z_c[..., None]
    s = jnp.sqrt(z_b - a) * jnp.sqrt(z_b + a)
    y_in = (-z_b + s) / a
    # The qy integral is int_0^pi sin^2(2 n qy) / (z + a cos qy) dqy = (pi / 2) (1 - y_in^{4n}) / s.
    integrand = (jnp.sin(2.0 * n_int * qx) ** 2) * (1.0 - y_in ** (4 * n_int)) / s
    return (4.0 * g2 / jnp.pi) * jnp.sum(integrand * wx, axis=-1)


def four_emitter_subradiant_steady_amplitude(
    n: int | Array, g: float | Array, J: float | Array = 1.0
) -> Array:
    r"""Exact asymptotic amplitude $C_{4,-}(\infty) = \bigl(1 + \frac{g^2 n^2}{J^2}\bigr)^{-1}$ (`1705.06673v3` Eq. 6, `1705.06677v3` Eq. 62)."""
    n_a = jnp.asarray(n, dtype=jnp.float64)
    g_a = jnp.asarray(g, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    return 1.0 / (1.0 + (g_a * n_a / J_a) ** 2)


# ---------------------------------------------------------------------------
# Non-Markovian Van Hove rate and 2-emitter diagonal subradiant pole
# ---------------------------------------------------------------------------


def non_markovian_rate_2d(
    g: float | Array, J: float | Array = 1.0, *, use_lambert_w: bool = True
) -> Array:
    r"""Analytical non-Markovian decay rate $\bar{\Gamma}_e$ at the 2D Van Hove singularity $\Delta = 0$.

    Uses Eq. (39) of `1705.06677v3`:

    $$
    \bar{\Gamma}_e \approx \frac{g^2}{\pi J}\,W_0\!\left(\frac{32\pi J^2}{g^2}\right)
    \approx \frac{g^2}{\pi J}\ln\!\left(\frac{32\pi J^2}{g^2}\right).
    $$
    """
    g_a = jnp.asarray(g, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    arg = (32.0 * jnp.pi * J_a * J_a) / (g_a * g_a)
    factor = lambert_w0(arg) if use_lambert_w else jnp.log(arg)
    return (g_a * g_a / (jnp.pi * J_a)) * factor


def subradiant_rate_2d_asymptotic(
    n: int | Array, g: float | Array, J: float | Array = 1.0
) -> Array:
    r"""Asymptotic 2-emitter diagonal subradiant decay rate $\Gamma_{\mathrm{sb}} \approx \frac{g^2}{\pi J}(\gamma + \ln(8n))$ (`1705.06677v3` Eq. 49) for $\mathbf{n}_{12} = (2n, 2n)$."""
    n_a = jnp.asarray(n, dtype=jnp.float64)
    g_a = jnp.asarray(g, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    return (g_a * g_a / (jnp.pi * J_a)) * (EULER_GAMMA + jnp.log(8.0 * n_a))


@lru_cache(maxsize=8)
def _cached_subradiant_diag_solver(n_quad_panel: int):
    half_pi = 0.5 * math.pi
    coarse = np.linspace(0.0, half_pi - 0.05, 65)
    fine_tail = half_pi - np.array([0.05, 0.01, 0.002, 4e-4, 8e-5, 1e-5, 0.0])
    bps = np.concatenate([coarse[:-1], fine_tail])
    gl = quadrature.QuadratureGrid.composite_gauss_legendre(bps, n_quad_panel)
    q = jnp.asarray(gl.nodes, dtype=jnp.float64)
    w = jnp.asarray(gl.weights, dtype=jnp.float64)
    cos_q_sq = jnp.cos(q) ** 2

    def _residual(log_y, g2_arg, num_arg, c2_arg):
        y = jnp.exp(log_y)
        rhs = (2.0 * g2_arg / jnp.pi) * jnp.sum(w * num_arg / jnp.sqrt(y * y + c2_arg))
        return y - rhs

    @jax.jit
    def _solve(n_f, sgn_f, g_a, J_a):
        num = 1.0 - sgn_f * jnp.cos(2.0 * n_f * q)
        c2 = 16.0 * (J_a * J_a) * cos_q_sq
        g2 = g_a * g_a
        log_y0, _, _ = solvers.bisect(_residual, -35.0, 5.0, g2, num, c2, xtol=1e-13)
        y0 = jnp.exp(log_y0)
        d_rhs_dy = -(2.0 * g2 / jnp.pi) * y0 * jnp.sum(w * num / ((y0 * y0 + c2) ** 1.5))
        R_sb = 1.0 / (1.0 - d_rhs_dy)
        return 2.0 * y0, R_sb

    return _solve


def subradiant_pole_2d_diagonal(
    n_diag: int,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    n_quad_panel: int = 48,
) -> tuple[Array, Array]:
    r"""Solve the exact purely imaginary subradiant pole equation for $\mathbf{n}_{12} = (n_{\mathrm{diag}}, n_{\mathrm{diag}})$ at $\Delta = 0$ (`1705.06677v3` Eq. 48).

    Returns `(Gamma_sb, residue_sb)` where $\Gamma_{\mathrm{sb}} = 2 y_0$ solves

    $$
    y_0 = \frac{2 g^2}{\pi}\int_0^{\pi/2} dq_x\,
    \frac{1 - (-1)^{n_{\mathrm{diag}}}\cos(2 n_{\mathrm{diag}} q_x)}{\sqrt{y_0^2 + 16 J^2 \cos^2 q_x}},
    $$

    using `gaussianx.quadrature.QuadratureGrid.composite_gauss_legendre` and
    `gaussianx.solvers.bisect` in $\log y_0$. Works accurately for arbitrarily
    large separations ($n_{\mathrm{diag}} \le 400$) and weak couplings
    ($g/J \ge 10^{-5}$).
    """
    n_int = int(n_diag)
    sgn = -1.0 if (n_int % 2 == 1) else 1.0
    return _cached_subradiant_diag_solver(int(n_quad_panel))(
        jnp.asarray(float(n_int), dtype=jnp.float64),
        jnp.asarray(sgn, dtype=jnp.float64),
        jnp.asarray(g, dtype=jnp.float64),
        jnp.asarray(J, dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# Bound-state solvers (1D & 2D, single & two-emitter)
# ---------------------------------------------------------------------------


def _sigma_2d_outside_gap(
    delta: Array,
    sign: float,
    g: Array,
    J: Array,
    *,
    r: tuple[int, int] | None = None,
    parity: int | None = None,
) -> Array:
    r"""Cancellation-free real 2D self-energy at $E = \mathrm{sign}\cdot(4J + \delta)$, $\delta > 0$."""
    E_abs = 4.0 * J + delta
    E = sign * E_abs
    m = (4.0 * J / E_abs) ** 2
    om = delta * (8.0 * J + delta) / (E_abs * E_abs)
    K_m, E_m = complete_elliptic_ke(m.astype(jnp.complex128), one_minus_m=om.astype(jnp.complex128))
    K_r, E_r = jnp.real(K_m), jnp.real(E_m)
    pref = (2.0 * g * g) / (jnp.pi * E)
    se = pref * K_r
    if r is None or r == (0, 0) or parity is None:
        return se
    rx, ry = abs(int(r[0])), abs(int(r[1]))
    sgn_p = 1.0 if parity >= 0 else -1.0
    if (rx == 1 and ry == 0) or (rx == 0 and ry == 1):
        s12 = (g * g - E * se) / (4.0 * J)
        return se + sgn_p * s12
    if rx == ry:
        alpha = 2.0 / m - 1.0
        s1 = pref * (alpha * K_r - (2.0 / m) * E_r)
        if rx == 1:
            return se + sgn_p * s1
        prev2, prev1 = se, s1
        for k in range(1, rx):
            nxt = (
                (4.0 * k / (2.0 * k + 1.0)) * alpha * prev1
                - ((2.0 * k - 1.0) / (2.0 * k + 1.0)) * prev2
            )
            prev2, prev1 = prev1, nxt
        return se + sgn_p * prev1
    raise NotImplementedError(f"Outside-gap bound-state solver supports r=(0,0), (1,0)/(0,1), (n,n); got {r}.")


def _dsigma_2d_outside_gap(
    delta: Array,
    sign: float,
    g: Array,
    J: Array,
    *,
    r: tuple[int, int] | None = None,
    parity: int | None = None,
) -> Array:
    r"""Cancellation-free real derivative $\partial_E \Sigma(E)$ at $E = \mathrm{sign}\cdot(4J + \delta)$."""
    if r is None or r == (0, 0) or parity is None:
        E_abs = 4.0 * J + delta
        m = (4.0 * J / E_abs) ** 2
        om = delta * (8.0 * J + delta) / (E_abs * E_abs)
        _, E_m = complete_elliptic_ke(m.astype(jnp.complex128), one_minus_m=om.astype(jnp.complex128))
        return -(2.0 * g * g / (jnp.pi * E_abs * E_abs)) * jnp.real(E_m) / om
    # Exact autodiff w.r.t. delta (since dE/ddelta = sign)
    return sign * jax.grad(
        lambda d: _sigma_2d_outside_gap(d, sign, g, J, r=r, parity=parity)
    )(delta)


@lru_cache(maxsize=64)
def _cached_bs_2d_solver(sign: float, r_key: tuple[int, int] | None, parity: int | None):
    """Compiled scalar bound-state solver in log-gap coordinate u = ln(|E| - 4J)."""
    u_lo = -680.0 if (r_key is None or r_key == (0, 0) or parity is None) else -28.0
    u_hi = 20.0

    def F_u(u, D_arg, g_arg, J_arg):
        delta = jnp.exp(u)
        sig = _sigma_2d_outside_gap(delta, sign, g_arg, J_arg, r=r_key, parity=parity)
        return sign * (sign * (4.0 * J_arg + delta) - D_arg - sig)

    @jax.jit
    def _solve(Delta_a, g_a, J_a):
        f_lo = F_u(jnp.asarray(u_lo, dtype=jnp.float64), Delta_a, g_a, J_a)
        exists = f_lo < 0.0
        u_sol, _, _ = solvers.bisect(F_u, u_lo, u_hi, Delta_a, g_a, J_a, xtol=1e-13)
        delta = jnp.where(exists, jnp.exp(u_sol), 0.0)
        energy = jnp.where(exists, sign * (4.0 * J_a + delta), jnp.nan)
        # Note: for delta < 1e-150, dSigma/dE ~ -1/delta -> -inf so residue -> 0 cleanly
        safe_delta = jnp.where(exists & (delta > 1e-150), delta, 1.0)
        dSig = jnp.where(
            exists & (delta > 1e-150),
            _dsigma_2d_outside_gap(safe_delta, sign, g_a, J_a, r=r_key, parity=parity),
            -jnp.inf,
        )
        residue = jnp.where(exists & jnp.isfinite(dSig), 1.0 / (1.0 - dSig), 0.0)
        return energy, delta, residue, exists

    return _solve


def find_bound_states_2d(
    Delta: float | Array,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    L: int | None = None,
    r: tuple[int, int] | None = None,
    parity: int | None = None,
) -> tuple[BoundStateResult, BoundStateResult]:
    r"""Find exact lower (`LBS`, $E < -4J$) and upper (`UBS`, $E > +4J$) 2D atom–photon bound states.

    Solves $E_{\mathrm{BS}} = \Delta + \Sigma(E_{\mathrm{BS}})$ in log-gap
    coordinates $u = \ln(|E_{\mathrm{BS}}| - 4J)$ using `gaussianx.solvers.bisect`,
    eliminating cancellation near the band edges $\pm 4J$ even for exponentially
    weakly bound states. When `L` is given (and `r is None`), computes the exact
    real-space photon wavefunction

    $$
    \psi_{\mathbf{n}} = \frac{g\sqrt{Z_{\mathrm{BS}}}}{L^2}\sum_{\mathbf{k}}
    \frac{e^{i\mathbf{k}\cdot\mathbf{n}}}{E_{\mathrm{BS}} - \omega(\mathbf{k})}
    $$

    via 2D IFFT so that $Z_{\mathrm{BS}} + \sum_{\mathbf{n}}|\psi_{\mathbf{n}}|^2 = 1$
    (up to finite-$L$ tail truncation).
    """
    Delta_a = jnp.asarray(Delta, dtype=jnp.float64)
    g_a = jnp.asarray(g, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    r_key = None if (r is None or r == (0, 0) or parity is None) else (abs(int(r[0])), abs(int(r[1])))
    p_key = None if r_key is None else (1 if parity >= 0 else -1)

    def _solve_side(sign: float) -> BoundStateResult:
        energy, delta, residue, exists = _cached_bs_2d_solver(sign, r_key, p_key)(
            Delta_a, g_a, J_a
        )
        bath_profile = None
        if L is not None and r_key is None:
            L_int = int(L)
            wk = J_a * lattice.dispersion_cubic((L_int, L_int), mu=0.0, J=1.0).reshape(
                L_int, L_int
            )
            has_weight = exists & (delta > 1e-15)
            d_safe = jnp.where(has_weight, delta, 1.0)
            denom = sign * d_safe + (sign * 4.0 * J_a - wk)
            psi_k = jnp.where(
                has_weight,
                (g_a * jnp.sqrt(jnp.maximum(residue, 0.0))) / denom,
                0.0,
            )
            bath_profile = jnp.fft.ifft2(psi_k)
        return BoundStateResult(
            energy=energy,
            gap=delta,
            residue=residue,
            exists=exists,
            bath_profile=bath_profile,
        )

    return _solve_side(-1.0), _solve_side(+1.0)


@lru_cache(maxsize=64)
def _cached_bs_1d_solver(sign: float, r_abs: int, parity: int | None):
    """Compiled 1D bound-state solver in log-gap coordinate u = ln(|E| - 2J)."""
    u_lo, u_hi = -34.0, 20.0

    def _sig_1d_gap(delta, g_a, J_a):
        E_abs = 2.0 * J_a + delta
        E = sign * E_abs
        s = sign * jnp.sqrt(delta * (4.0 * J_a + delta))
        se = (g_a * g_a) / s
        if r_abs == 0 or parity is None:
            return se
        y_in = (-E + s) / (2.0 * J_a)
        return se * (1.0 + float(parity) * (y_in**r_abs))

    def F_u(u, D_arg, g_arg, J_arg):
        delta = jnp.exp(u)
        return sign * (sign * (2.0 * J_arg + delta) - D_arg - _sig_1d_gap(delta, g_arg, J_arg))

    @jax.jit
    def _solve(Delta_a, g_a, J_a):
        f_lo = F_u(jnp.asarray(u_lo, dtype=jnp.float64), Delta_a, g_a, J_a)
        exists = f_lo < 0.0
        u_sol, _, _ = solvers.bisect(F_u, u_lo, u_hi, Delta_a, g_a, J_a, xtol=1e-13)
        delta = jnp.where(exists, jnp.exp(u_sol), 0.0)
        energy = jnp.where(exists, sign * (2.0 * J_a + delta), jnp.nan)
        dSig = jnp.where(
            exists,
            sign * jax.grad(lambda d: _sig_1d_gap(d, g_a, J_a))(jnp.where(exists, delta, 1.0)),
            0.0,
        )
        residue = jnp.where(exists & jnp.isfinite(dSig), 1.0 / (1.0 - dSig), 0.0)
        return energy, delta, residue, exists

    return _solve


def find_bound_states_1d(
    Delta: float | Array,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    r: int = 0,
    parity: int | None = None,
) -> tuple[BoundStateResult, BoundStateResult]:
    r"""Find exact lower (`LBS`, $E < -2J$) and upper (`UBS`, $E > +2J$) 1D bound states via `solvers.bisect`."""
    Delta_a = jnp.asarray(Delta, dtype=jnp.float64)
    g_a = jnp.asarray(g, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    r_abs = abs(int(r))
    p_key = None if (r_abs == 0 or parity is None) else (1 if parity >= 0 else -1)

    def _solve_side(sign: float) -> BoundStateResult:
        energy, delta, residue, exists = _cached_bs_1d_solver(sign, r_abs, p_key)(
            Delta_a, g_a, J_a
        )
        return BoundStateResult(
            energy=energy,
            gap=delta,
            residue=residue,
            exists=exists,
            bath_profile=None,
        )

    return _solve_side(-1.0), _solve_side(+1.0)


# ---------------------------------------------------------------------------
# Unstable-pole solvers (Riemann sheets II & III)
# ---------------------------------------------------------------------------


def _nearest_root(xys: Array, residuals: Array) -> Array:
    """Converged Newton root with the smallest residual, without the strip filter (NaN if none)."""
    ok = (residuals < 1e-10) & jnp.all(jnp.isfinite(xys), axis=-1)
    xy = xys[jnp.argmin(jnp.where(ok, residuals, jnp.inf))]
    return jnp.where(jnp.any(ok), xy[0] + 1.0j * xy[1], jnp.nan + 0.0j)


_CUT_PANELS = np.array([-100.0, -30.0, -10.0, -3.0, -1.0, 0.0, 1.0, 3.0, 10.0, 30.0, 100.0])


def _cut_rule(n_quad: int, J: Array, *singularities: tuple[Array | float, Array]) -> tuple[Array, Array]:
    r"""Nodes and weights for $\int_0^\infty dy$ along the vertical cuts $z = \mathrm{edge} - iy$.

    Eight uniform Gauss–Legendre panels in $s$ with $y = J\,(s/(1-s))^2$ resolve the
    branch point at $y = 0$ and the algebraic tail. A pole or bound state $z_p$ of either resolvent
    branch at distance $w = |\mathrm{Re}\,z_p - \mathrm{edge}|$ leaves a Lorentzian of
    width $w$ at $y_p = -\mathrm{Im}\,z_p$ in the integrand; panels at
    $y_p + w\,\{0, \pm 1, \pm 3, \dots, \pm 100\}$ resolve it. `singularities` lists
    `(edge, z_p)` pairs; non-finite $z_p$ are ignored. All cuts of one resolvent share
    the rule, because for two emitters only the sum over cuts converges at large $y$.
    """
    u, w_gl = np.polynomial.legendre.leggauss(n_quad)
    breaks = [jnp.linspace(0.0, 1.0, 9)]
    for edge, z_p in singularities:
        width = jnp.abs(jnp.real(z_p) - edge)
        y_brk = jnp.maximum(-jnp.imag(z_p) + width * _CUT_PANELS, 0.0)
        root = jnp.sqrt(y_brk / J)
        breaks.append(jnp.where(jnp.isfinite(root), root / (1.0 + root), 0.0))
    s_brk = jnp.sort(jnp.concatenate(breaks))
    half = 0.5 * jnp.diff(s_brk)[:, None]
    s = (s_brk[:-1, None] + half * (1.0 + u)).ravel()
    y = J * (s / (1.0 - s)) ** 2
    return y, (half * w_gl).ravel() * 2.0 * J * s / (1.0 - s) ** 3


@lru_cache(maxsize=32)
def _cached_up_1d_solver(r_abs: int):
    """Compiled multi-start 1D sheet-II unstable-pole solver via `solvers.newton` (dynamic parity_coeff in {-1, 0, +1})."""

    def _sig_and_dsig(z_c, g_a, J_a, parity_coeff):
        s = bath_self_energy_1d(z_c, g_a, J_a, r=0, sheet=2)
        ds = bath_dself_energy_1d(z_c, g_a, J_a, r=0, sheet=2)
        if r_abs > 0:
            s = s + parity_coeff * bath_self_energy_1d(z_c, g_a, J_a, r=r_abs, sheet=2)
            ds = ds + parity_coeff * bath_dself_energy_1d(z_c, g_a, J_a, r=r_abs, sheet=2)
        return s, ds

    def _F(xy, D_arg, g_arg, J_arg, p_arg):
        z_c = xy[0] + 1.0j * xy[1]
        s, _ = _sig_and_dsig(z_c, g_arg, J_arg, p_arg)
        val = z_c - D_arg - s
        return jnp.array([jnp.real(val), jnp.imag(val)])

    @jax.jit
    def _solve(Delta_a, g_a, J_a, parity_coeff):
        gamma_est = jnp.maximum(0.5 * g_a * g_a / J_a, 1e-4 * J_a)
        x_clip = jnp.clip(Delta_a, -1.85 * J_a, 1.85 * J_a)
        seeds = jnp.stack(
            [
                jnp.array([x_clip, -gamma_est]),
                jnp.array([x_clip, -0.25 * gamma_est]),
                jnp.array([x_clip, -2.5 * gamma_est]),
            ]
        )

        def _solve_seed(xy0):
            xy, _, res = solvers.newton(
                _F, xy0, Delta_a, g_a, J_a, parity_coeff, atol=1e-13, max_steps=60
            )
            in_strip = (xy[0] > -2.0 * J_a) & (xy[0] < 2.0 * J_a) & (xy[1] <= 1e-11)
            ok = (res < 1e-10) & in_strip & jnp.isfinite(xy[0]) & jnp.isfinite(xy[1])
            score = jnp.where(ok, res, jnp.inf)
            return xy, ok, score, res

        xys, oks, scores, res_all = jax.vmap(_solve_seed)(seeds)
        best = jnp.argmin(scores)
        xy_best = xys[best]
        valid = oks[best]
        z_sol = xy_best[0] + 1.0j * jnp.minimum(xy_best[1], 0.0)
        _, ds = _sig_and_dsig(z_sol, g_a, J_a, parity_coeff)
        residue = jnp.where(valid, 1.0 / (1.0 - ds), 0.0 + 0.0j)
        return jnp.where(valid, z_sol, jnp.nan + 0.0j), residue, valid, _nearest_root(xys, res_all)

    return _solve


def find_unstable_pole_1d(
    Delta: float | Array,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    r: int = 0,
    parity: int | None = None,
) -> tuple[Array, Array, Array]:
    r"""Find the complex unstable pole $z_{\mathrm{UP}}$ on the 2nd Riemann sheet of a 1D chain via `solvers.newton`.

    Returns `(z_pole, residue, valid)` where `valid` is `True` iff the pole lies inside
    the physical strip $\mathrm{Re}(z) \in (-2J, 2J), \mathrm{Im}(z) < 0$.
    """
    Delta_a = jnp.asarray(Delta, dtype=jnp.float64)
    g_a = jnp.asarray(g, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    r_abs = abs(int(r))
    p_coeff = jnp.asarray(
        0.0 if (r_abs == 0 or parity is None) else (1.0 if parity >= 0 else -1.0),
        dtype=jnp.float64,
    )
    return _cached_up_1d_solver(r_abs)(Delta_a, g_a, J_a, p_coeff)[:3]


@lru_cache(maxsize=8)
def _cached_up_2d_solver(r_mode: str):
    """Compiled multi-start 2D sheet-II/III unstable-pole solver via `solvers.newton`.

    Uses dynamic `sheet_sgn` (+1 for sheet II, -1 for sheet III), `parity_coeff`
    (-1, 0, +1), and `n_diag` (for `r_mode == 'diag'`) so at most 3 XLA compilations
    serve single-emitter, nearest-neighbor `(1, 0)`, and arbitrary diagonal `(n, n)`!
    """

    def _ke_dyn(z_c, J_c, sheet_sgn):
        u = (4.0 * J_c) / z_c
        m = u * u
        om = 1.0 - m
        K_m, E_m = complete_elliptic_ke(m, one_minus_m=om)
        b0 = -sheet_sgn * u
        K_1m, E_1m = complete_elliptic_ke(om, b0=b0)
        K_s = K_m + (sheet_sgn * 2.0j) * K_1m
        E_s = E_m + (sheet_sgn * 2.0j) * (K_1m - E_1m)
        return K_s, E_s

    def _sig_dyn(z_c, g_a, J_a, parity_coeff, sheet_sgn, n_diag):
        g2 = g_a * g_a
        K_s, E_s = _ke_dyn(z_c, J_a, sheet_sgn)
        pref = (2.0 * g2) / (jnp.pi * z_c)
        se = pref * K_s
        if r_mode == "single":
            return se
        if r_mode == "nn":
            s12 = (g2 - z_c * se) / (4.0 * J_a)
            return se + parity_coeff * s12
        # Diagonal (n_diag, n_diag) via dynamic lax.fori_loop Morita-Horiguchi recursion
        m = (4.0 * J_a / z_c) ** 2
        alpha = 2.0 / m - 1.0
        s1 = pref * (alpha * K_s - (2.0 / m) * E_s)

        def _rec_body(k, carry):
            p2, p1 = carry
            kf = k.astype(jnp.float64)
            nxt = (
                (4.0 * kf / (2.0 * kf + 1.0)) * alpha * p1
                - ((2.0 * kf - 1.0) / (2.0 * kf + 1.0)) * p2
            )
            return (p1, nxt)

        _, sn = jax.lax.fori_loop(1, n_diag, _rec_body, (se, s1))
        return se + parity_coeff * sn

    def _dsig_dyn(z_c, g_a, J_a, parity_coeff, sheet_sgn, n_diag):
        if r_mode == "single":
            m = (4.0 * J_a / z_c) ** 2
            _, E_s = _ke_dyn(z_c, J_a, sheet_sgn)
            return -(2.0 * g_a * g_a / (jnp.pi * z_c * z_c)) * E_s / (1.0 - m)
        h = jnp.maximum(jnp.abs(z_c) * 1e-6, 1e-11) * 1.0j
        return (
            _sig_dyn(z_c + h, g_a, J_a, parity_coeff, sheet_sgn, n_diag)
            - _sig_dyn(z_c - h, g_a, J_a, parity_coeff, sheet_sgn, n_diag)
        ) / (2.0 * h)

    def _F(xy, D_arg, g_arg, J_arg, p_arg, sh_arg, n_arg):
        z_c = xy[0] + 1.0j * xy[1]
        val = z_c - D_arg - _sig_dyn(z_c, g_arg, J_arg, p_arg, sh_arg, n_arg)
        return jnp.array([jnp.real(val), jnp.imag(val)])

    @jax.jit
    def _solve(Delta_a, g_a, J_a, parity_coeff, sheet_sgn, n_diag, seeds):
        x_lo = jnp.where(sheet_sgn > 0.0, -4.0 * J_a, 0.0)
        x_hi = jnp.where(sheet_sgn > 0.0, 0.0, 4.0 * J_a)

        def _solve_seed(xy0):
            xy, _, res = solvers.newton(
                _F, xy0, Delta_a, g_a, J_a, parity_coeff, sheet_sgn, n_diag, atol=1e-13, max_steps=60
            )
            in_strip = (xy[0] > x_lo) & (xy[0] < x_hi) & (xy[1] < -1e-14)
            ok = (res < 1e-10) & in_strip & jnp.isfinite(xy[0]) & jnp.isfinite(xy[1])
            score = jnp.where(ok, res, jnp.inf)
            return xy, ok, score, res

        xys, oks, scores, res_all = jax.vmap(_solve_seed)(seeds)
        best = jnp.argmin(scores)
        xy_best = xys[best]
        valid = oks[best]
        z_sol = xy_best[0] + 1.0j * xy_best[1]
        ds = _dsig_dyn(z_sol, g_a, J_a, parity_coeff, sheet_sgn, n_diag)
        residue = jnp.where(valid, 1.0 / (1.0 - ds), 0.0 + 0.0j)
        return jnp.where(valid, z_sol, jnp.nan + 0.0j), residue, valid, _nearest_root(xys, res_all)

    return _solve


def find_unstable_pole_2d(
    Delta: float | Array,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    sheet: int = 2,
    r: tuple[int, int] | None = None,
    parity: int | None = None,
    z0: complex | Array | None = None,
) -> tuple[Array, Array, Array]:
    r"""Find the complex unstable pole on Riemann sheet II or III of the 2D bath.

    Returns `(z_pole, residue, valid)`; see `_unstable_pole_2d`, which also returns
    the unfiltered root used to refine branch-cut quadratures.
    """
    return _unstable_pole_2d(Delta, g, J, sheet=sheet, r=r, parity=parity, z0=z0)[:3]


def _unstable_pole_2d(
    Delta: float | Array,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    sheet: int = 2,
    r: tuple[int, int] | None = None,
    parity: int | None = None,
    z0: complex | Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    r"""Find the complex unstable pole $z_{\mathrm{UP}}$ on Riemann sheet II or III of the 2D bath via `solvers.newton`.

    Returns `(z_pole, residue, valid, z_raw)` where `valid` checks that the pole lies inside
    the physical strip: $\mathrm{Re}(z) \in (-4J, 0)$ for `sheet=2` or
    $\mathrm{Re}(z) \in (0, 4J)$ for `sheet=3`, with $\mathrm{Im}(z) < 0$. `z_raw` is the
    converged root of smallest residual without the strip filter (NaN if none).
    """
    if sheet not in (2, 3):
        raise ValueError(f"Unstable poles live on sheet 2 or 3; got sheet={sheet}.")
    Delta_a = jnp.asarray(Delta, dtype=jnp.float64)
    g_a = jnp.asarray(g, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    if r is None or r == (0, 0) or parity is None:
        r_mode = "single"
        n_diag = jnp.asarray(1, dtype=jnp.int32)
        p_coeff = jnp.asarray(0.0, dtype=jnp.float64)
    else:
        rx, ry = abs(int(r[0])), abs(int(r[1]))
        p_coeff = jnp.asarray(1.0 if parity >= 0 else -1.0, dtype=jnp.float64)
        if (rx == 1 and ry == 0) or (rx == 0 and ry == 1):
            r_mode = "nn"
            n_diag = jnp.asarray(1, dtype=jnp.int32)
        elif rx == ry and rx >= 1:
            r_mode = "diag"
            n_diag = jnp.asarray(rx, dtype=jnp.int32)
        else:
            raise NotImplementedError(
                f"find_unstable_pole_2d supports (0,0), (1,0)/(0,1), and diagonal (n,n); got r={r}."
            )
    sheet_sgn = jnp.asarray(1.0 if sheet == 2 else -1.0, dtype=jnp.float64)

    gamma_est = jnp.maximum(0.5 * non_markovian_rate_2d(g_a, J_a), 1e-12 * J_a)
    shift_est = 0.25 * g_a * g_a / J_a
    if sheet == 2:
        x_near = jnp.clip(Delta_a - shift_est, -3.7 * J_a, -jnp.maximum(0.15 * shift_est, 1e-9 * J_a))
        x_mid = -jnp.maximum(shift_est, 1e-7 * J_a)
        x_edge = -3.2 * J_a
        x_very_edge = -3.85 * J_a
    else:
        x_near = jnp.clip(Delta_a + shift_est, jnp.maximum(0.15 * shift_est, 1e-9 * J_a), 3.7 * J_a)
        x_mid = jnp.maximum(shift_est, 1e-7 * J_a)
        x_edge = 3.2 * J_a
        x_very_edge = 3.85 * J_a

    if z0 is not None:
        z0_c = jnp.asarray(z0, dtype=jnp.complex128)
        seeds = jnp.stack(
            [
                jnp.array([jnp.real(z0_c), jnp.imag(z0_c)]),
                jnp.array([x_near, -gamma_est]),
                jnp.array([x_mid, -0.5 * gamma_est]),
                jnp.array([x_edge, -0.4 * g_a * g_a / J_a]),
                jnp.array([x_very_edge, -0.35 * g_a * g_a / J_a]),
            ]
        )
    else:
        seeds = jnp.stack(
            [
                jnp.array([x_near, -gamma_est]),
                jnp.array([x_near, -0.35 * gamma_est]),
                jnp.array([x_mid, -gamma_est]),
                jnp.array([x_edge, -0.4 * g_a * g_a / J_a]),
                jnp.array([x_very_edge, -0.35 * g_a * g_a / J_a]),
            ]
        )
    return _cached_up_2d_solver(r_mode)(Delta_a, g_a, J_a, p_coeff, sheet_sgn, n_diag, seeds)


# ---------------------------------------------------------------------------
# Exact Bromwich-contour decompositions and thermodynamic-limit dynamics
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _cached_bc_1d(r_abs: int, n_quad: int):
    @jax.jit
    def _eval(Delta_a, g_a, J_a, parity_coeff, z_up, e_lbs, e_ubs):
        lo, hi = -2.0 * J_a, 2.0 * J_a
        y, w = _cut_rule(n_quad, J_a, (lo, z_up), (lo, e_lbs), (hi, z_up), (hi, e_ubs))

        def _sig(z_c, sheet: int):
            se = bath_self_energy_1d(z_c, g_a, J_a, r=0, sheet=sheet)
            if r_abs == 0:
                return se
            return se + parity_coeff * bath_self_energy_1d(z_c, g_a, J_a, r=r_abs, sheet=sheet)

        eps = 1e-13 * J_a
        zl_1 = (-2.0 * J_a - eps) - 1.0j * y
        zl_2 = (-2.0 * J_a + eps) - 1.0j * y
        zu_2 = (2.0 * J_a - eps) - 1.0j * y
        zu_1 = (2.0 * J_a + eps) - 1.0j * y

        gl_diff = 1.0 / (zl_2 - Delta_a - _sig(zl_2, 2)) - 1.0 / (zl_1 - Delta_a - _sig(zl_1, 1))
        gu_diff = 1.0 / (zu_1 - Delta_a - _sig(zu_1, 1)) - 1.0 / (zu_2 - Delta_a - _sig(zu_2, 2))
        bc_l = jnp.sum(w * gl_diff) / (2.0 * jnp.pi)
        bc_u = jnp.sum(w * gu_diff) / (2.0 * jnp.pi)
        return bc_l, bc_u, bc_l + bc_u

    return _eval


def decompose_resolvent_1d(
    Delta: float | Array,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    r: int = 0,
    parity: int | None = None,
    n_quad: int = 16,
) -> ContourDecomposition:
    r"""Exact $t = 0$ Bromwich-contour decomposition of a 1D single- or two-emitter resolvent (`1705.06677` Figs. 3–4).

    `n_quad` is the number of Gauss–Legendre nodes per panel of `_cut_rule`.

    For two emitters at $|r| \ge 2$ the coupling $\Sigma_{12}$ grows linearly with $z$ on
    the second sheet, so each cut integrand falls only as $1/y$ and `bc_lower`,
    `bc_upper` diverge logarithmically with the upper limit at $t = 0$. Their sum
    `bc_total` converges and enters the sum rule.
    """
    Delta_a = jnp.asarray(Delta, dtype=jnp.float64)
    g_a = jnp.asarray(g, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    r_abs = abs(int(r))
    p_coeff = jnp.asarray(
        0.0 if (r_abs == 0 or parity is None) else (1.0 if parity >= 0 else -1.0),
        dtype=jnp.float64,
    )

    lbs, ubs = find_bound_states_1d(Delta_a, g_a, J_a, r=r_abs, parity=parity)
    z_up, r_up, v_up, z_raw = _cached_up_1d_solver(r_abs)(Delta_a, g_a, J_a, p_coeff)
    bc_l, bc_u, bc_tot = _cached_bc_1d(r_abs, int(n_quad))(
        Delta_a, g_a, J_a, p_coeff, z_raw, lbs.energy, ubs.energy
    )

    zero_c = jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128)
    return ContourDecomposition(
        lbs_energy=lbs.energy,
        lbs_residue=lbs.residue.astype(jnp.complex128),
        lbs_exists=lbs.exists,
        ubs_energy=ubs.energy,
        ubs_residue=ubs.residue.astype(jnp.complex128),
        ubs_exists=ubs.exists,
        up_ii_pole=z_up,
        up_ii_residue=r_up,
        up_ii_valid=v_up,
        up_iii_pole=jnp.asarray(jnp.nan + 0.0j, dtype=jnp.complex128),
        up_iii_residue=zero_c,
        up_iii_valid=jnp.asarray(False),
        bc_lower=bc_l,
        bc_middle=zero_c,
        bc_upper=bc_u,
        bc_total=bc_tot,
    )


@lru_cache(maxsize=32)
def _cached_bc_2d(r_key: tuple[int, int] | None, n_quad: int):
    @jax.jit
    def _eval(Delta_a, g_a, J_a, parity_coeff, z_ii, z_iii, e_lbs, e_ubs):
        lo, hi = -4.0 * J_a, 4.0 * J_a
        y, w = _cut_rule(
            n_quad, J_a, (lo, z_ii), (lo, e_lbs), (0.0, z_ii), (0.0, z_iii), (hi, z_iii), (hi, e_ubs)
        )

        def _sig(z_c, sheet: int):
            se = bath_self_energy_2d(z_c, g_a, J_a, r=(0, 0), sheet=sheet)
            if r_key is None:
                return se
            return se + parity_coeff * bath_self_energy_2d(z_c, g_a, J_a, r=r_key, sheet=sheet)

        eps = 1e-13 * J_a
        zl_1 = (-4.0 * J_a - eps) - 1.0j * y
        zl_2 = (-4.0 * J_a + eps) - 1.0j * y
        zm_2 = (-eps) - 1.0j * y
        zm_3 = (+eps) - 1.0j * y
        zu_3 = (4.0 * J_a - eps) - 1.0j * y
        zu_1 = (4.0 * J_a + eps) - 1.0j * y

        dl = 1.0 / (zl_2 - Delta_a - _sig(zl_2, 2)) - 1.0 / (zl_1 - Delta_a - _sig(zl_1, 1))
        dm = 1.0 / (zm_3 - Delta_a - _sig(zm_3, 3)) - 1.0 / (zm_2 - Delta_a - _sig(zm_2, 2))
        du = 1.0 / (zu_1 - Delta_a - _sig(zu_1, 1)) - 1.0 / (zu_3 - Delta_a - _sig(zu_3, 3))

        bc_l = jnp.sum(w * dl) / (2.0 * jnp.pi)
        bc_m = jnp.sum(w * dm) / (2.0 * jnp.pi)
        bc_u = jnp.sum(w * du) / (2.0 * jnp.pi)
        return bc_l, bc_m, bc_u, bc_l + bc_m + bc_u

    return _eval


def decompose_resolvent_2d(
    Delta: float | Array,
    g: float | Array,
    J: float | Array = 1.0,
    *,
    r: tuple[int, int] | None = None,
    parity: int | None = None,
    n_quad: int = 16,
) -> ContourDecomposition:
    r"""Exact $t = 0$ three-sheet Bromwich-contour decomposition of a 2D single- or two-emitter resolvent (`1705.06677` Figs. 7, 9).

    Evaluates the three vertical branch-cut integrals (`LBC` at $-4J - iy$, `MBC` at
    $-iy$, and `UBC` at $+4J - iy$) with `n_quad` Gauss–Legendre nodes per panel of
    `_cut_rule`, refined around the unstable poles and bound states. At the detuning
    where a pole crosses a cut (for one emitter $\Delta = \pm g^2/2J$) the split
    between pole and cut is undefined and the sum rule is not met.

    For two emitters at $(1, 1)$ the separate cut integrals diverge logarithmically
    at $t = 0$, as in `decompose_resolvent_1d`. Only `bc_total` is defined there.
    """
    Delta_a = jnp.asarray(Delta, dtype=jnp.float64)
    g_a = jnp.asarray(g, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    r_key = None if (r is None or r == (0, 0) or parity is None) else (abs(int(r[0])), abs(int(r[1])))
    p_coeff = jnp.asarray(
        0.0 if r_key is None else (1.0 if parity >= 0 else -1.0),
        dtype=jnp.float64,
    )

    lbs, ubs = find_bound_states_2d(Delta_a, g_a, J_a, r=r_key, parity=parity)
    z2, r2, v2, z2_raw = _unstable_pole_2d(Delta_a, g_a, J_a, sheet=2, r=r_key, parity=parity)
    z3, r3, v3, z3_raw = _unstable_pole_2d(Delta_a, g_a, J_a, sheet=3, r=r_key, parity=parity)
    bc_l, bc_m, bc_u, bc_tot = _cached_bc_2d(r_key, int(n_quad))(
        Delta_a, g_a, J_a, p_coeff, z2_raw, z3_raw, lbs.energy, ubs.energy
    )

    return ContourDecomposition(
        lbs_energy=lbs.energy,
        lbs_residue=lbs.residue.astype(jnp.complex128),
        lbs_exists=lbs.exists,
        ubs_energy=ubs.energy,
        ubs_residue=ubs.residue.astype(jnp.complex128),
        ubs_exists=ubs.exists,
        up_ii_pole=z2,
        up_ii_residue=r2,
        up_ii_valid=v2,
        up_iii_pole=z3,
        up_iii_residue=r3,
        up_iii_valid=v3,
        bc_lower=bc_l,
        bc_middle=bc_m,
        bc_upper=bc_u,
        bc_total=bc_tot,
    )


def evolve_single_emitter_2d_exact(
    Delta: float | Array,
    g: float | Array,
    t_grid: Array,
    *,
    J: float | Array = 1.0,
    n_quad: int = 160,
) -> Array:
    r"""Exact thermodynamic-limit amplitude $C_e(t)$ for a single 2D emitter via Bromwich contour integration.

    Evaluates

    $$
    C_e(t) = \sum_{\beta \in \{\mathrm{LBS, UBS, UPII, UPIII}\}} R_\beta e^{-i z_\beta t}
           + C_{\mathrm{LBC}}(t) + C_{\mathrm{MBC}}(t) + C_{\mathrm{UBC}}(t)
    $$

    using exponentially graded Gauss–Legendre quadrature along each vertical branch cut,
    capturing both short-time exponential decay, overdamped two-pole oscillations, and
    ultra-long-time $O\!\big([t\ln^2(16Jt)]^{-2}\big)$ Van Hove tails up to $tJ = 10^4+$
    with zero finite-size reflections.
    """
    Delta_a = jnp.asarray(Delta, dtype=jnp.float64)
    g_a = jnp.asarray(g, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    t_arr = jnp.asarray(t_grid, dtype=jnp.float64)

    lbs, ubs = find_bound_states_2d(Delta_a, g_a, J_a)
    z2, r2, v2 = find_unstable_pole_2d(Delta_a, g_a, J_a, sheet=2)
    z3, r3, v3 = find_unstable_pole_2d(Delta_a, g_a, J_a, sheet=3)

    # Exponentially graded quadrature spanning y in [1e-13, 1e6] for simultaneous
    # machine-precision accuracy at t = 0 and ultra-long-time tails at t = 1e4+.
    log_bps = np.array([-14.0, -9.5, -6.0, -3.0, -1.0, 1.0, 3.5, 7.0, 13.0])
    n_per = max(20, n_quad // (len(log_bps) - 1))
    gl = quadrature.QuadratureGrid.composite_gauss_legendre(log_bps, n_per)
    u = jnp.asarray(gl.nodes, dtype=jnp.float64)
    wu = jnp.asarray(gl.weights, dtype=jnp.float64)
    y = J_a * jnp.exp(u)
    dy = y * wu

    eps = 1e-13 * J_a
    zl_1 = (-4.0 * J_a - eps) - 1.0j * y
    zl_2 = (-4.0 * J_a + eps) - 1.0j * y
    zm_2 = (-eps) - 1.0j * y
    zm_3 = (+eps) - 1.0j * y
    zu_3 = (4.0 * J_a - eps) - 1.0j * y
    zu_1 = (4.0 * J_a + eps) - 1.0j * y

    dl = 1.0 / (zl_2 - Delta_a - bath_self_energy_2d(zl_2, g_a, J_a, sheet=2)) - 1.0 / (
        zl_1 - Delta_a - bath_self_energy_2d(zl_1, g_a, J_a, sheet=1)
    )
    dm = 1.0 / (zm_3 - Delta_a - bath_self_energy_2d(zm_3, g_a, J_a, sheet=3)) - 1.0 / (
        zm_2 - Delta_a - bath_self_energy_2d(zm_2, g_a, J_a, sheet=2)
    )
    du = 1.0 / (zu_1 - Delta_a - bath_self_energy_2d(zu_1, g_a, J_a, sheet=1)) - 1.0 / (
        zu_3 - Delta_a - bath_self_energy_2d(zu_3, g_a, J_a, sheet=3)
    )

    # Decay factors exp(-y * t): shape (n_t, n_y)
    exp_yt = jnp.exp(-t_arr[:, None] * y[None, :])
    c_lbc = (jnp.exp(4.0j * J_a * t_arr) / (2.0 * jnp.pi)) * (exp_yt @ (dl * dy))
    c_mbc = (1.0 / (2.0 * jnp.pi)) * (exp_yt @ (dm * dy))
    c_ubc = (jnp.exp(-4.0j * J_a * t_arr) / (2.0 * jnp.pi)) * (exp_yt @ (du * dy))

    e_lbs = jnp.where(lbs.exists, lbs.energy, 0.0)
    e_ubs = jnp.where(ubs.exists, ubs.energy, 0.0)
    z2_s = jnp.where(v2, z2, 0.0 + 0.0j)
    z3_s = jnp.where(v3, z3, 0.0 + 0.0j)

    c_poles = (
        jnp.where(lbs.exists, lbs.residue, 0.0) * jnp.exp(-1.0j * e_lbs * t_arr)
        + jnp.where(ubs.exists, ubs.residue, 0.0) * jnp.exp(-1.0j * e_ubs * t_arr)
        + r2 * jnp.exp(-1.0j * z2_s * t_arr)
        + r3 * jnp.exp(-1.0j * z3_s * t_arr)
    )
    return c_poles + c_lbc + c_mbc + c_ubc


def evolve_four_emitter_subradiant_exact(
    n: int,
    g: float | Array,
    t_grid: Array,
    *,
    J: float | Array = 1.0,
    kappa: float | Array = 0.0,
    n_k: int = 128,
) -> Array:
    r"""Exact dynamics $C_{4,-}(t)$ of the 4-emitter square subradiant state $|\Phi_{4,-}\rangle$ with optional bath loss $\kappa$ (`1705.06677` Figs. 13, 15).

    Uses the orthogonal-mode reduction of `1705.06677v3` Eq. (58) in rotated
    momentum space $\mathbf{q} \in [0, \pi]^2$:

    $$
    \omega(\mathbf{q}) = -4J\cos q_x \cos q_y - i\frac{\kappa}{2},
    \qquad
    g_{\mathbf{q}} = \frac{2 g}{N_q} \sin(2 n q_x)\sin(2 n q_y),
    $$

    With $G_4(z) = 1/(z - \Sigma_4(z + i\kappa/2))$ analytic in the upper half plane and
    $\mathrm{Im}\,G_4$ even in $E$,

    $$
    C_{4,-}(t) = R_4\,\delta_{\kappa,0} - \frac{2}{\pi}\int_0^\infty dE\,
    \mathrm{Im}\,G_4(E + i0^+)\cos(Et),
    $$

    evaluated with `gaussianx.quadrature.filon_cosine`, so there are no finite-size
    reflections and no aliasing at long times. The residue $R_4$ of Eq. (62) enters
    analytically for $\kappa = 0$; $C_{4,-}(0) = 1$ holds to about $10^{-6}$ for $gn \ll J$
    and $10^{-4}$ at $gn = 0.4J$.
    """
    n_int, g_a, J_a, kappa_a = int(n), float(g), float(J), float(kappa)
    r4 = four_emitter_subradiant_steady_amplitude(n_int, g_a, J_a)
    # To first order in kappa the pole sits at -i*width with residue R_4. Its Lorentzian
    # is subtracted from the spectral function and added back as R_4 exp(-width t), which
    # is exact for any choice of width and leaves a remainder that the grid resolves.
    width = 0.5 * kappa_a * (1.0 - r4)
    # The energy nodes are static quadrature data and are laid out on the host.
    edges = np.geomspace(1e-5, 0.05, 80)
    if kappa_a == 0.0:
        nodes = J_a * np.concatenate([edges, np.linspace(0.05, 3.95, 700), 4.0 - edges])
        offset = 1e-12j * J_a
    else:
        step = min(0.125 * kappa_a, 2e-3 * J_a)
        nodes = np.concatenate(
            [
                [0.0],
                np.geomspace(1e-3 * float(width), 4.0 * J_a, 4000),
                np.arange(step, 4.2 * J_a, step),
                np.geomspace(4.2 * J_a, 400.0 * J_a, 400),
            ]
        )
        offset = 0.5j * kappa_a
    e_grid = jnp.asarray(np.unique(nodes), dtype=jnp.float64)
    sigma = four_emitter_subradiant_self_energy_2d(e_grid + offset, g_a, J_a, n=n_int, n_quad=n_k)
    lorentzian = r4 / (e_grid + 1.0j * width + (offset if kappa_a == 0.0 else 0.0))
    rho = -(2.0 / jnp.pi) * jnp.imag(1.0 / (e_grid - sigma) - lorentzian)
    t_arr = jnp.asarray(t_grid, dtype=jnp.float64)
    amplitude = r4 * jnp.exp(-width * t_arr) + quadrature.filon_cosine(e_grid, rho, t_arr)
    return amplitude.astype(jnp.complex128)


# ---------------------------------------------------------------------------
# Fast finite-lattice real-time evolution (1D and 2D)
# ---------------------------------------------------------------------------


def _normalize_positions_2d(
    positions: Sequence[tuple[int, int]], Lx: int, Ly: int
) -> tuple[Array, Array]:
    xs = jnp.asarray([int(p[0]) % Lx for p in positions], dtype=jnp.int32)
    ys = jnp.asarray([int(p[1]) % Ly for p in positions], dtype=jnp.int32)
    return xs, ys


def _build_single_exc_matvec_2d(
    wk: Array,
    pos_x: Array,
    pos_y: Array,
    detunings: Array,
    couplings: Array,
    bath_loss: Array,
    emitter_loss: Array,
):
    r"""Matrix-free action $H_{\mathrm{eff}} |\Psi\rangle$ on `(c_e, psi_r)` in $O(L_x L_y \log(L_x L_y))$."""
    wk_eff = wk - 0.5j * bath_loss
    det_eff = detunings - 0.5j * emitter_loss
    n_e = detunings.shape[0]
    Lx, Ly = wk.shape

    def apply_H(state):
        c_e, psi_r = state
        # Bath hopping in k-space
        psi_k = jnp.fft.fft2(psi_r)
        h_psi_r = jnp.fft.ifft2(wk_eff * psi_k)
        # Local emitter-bath coupling (supports distinct sites; scatter_add handles coincident sites too)
        h_c_e = det_eff * c_e + couplings * psi_r[pos_x, pos_y]
        h_psi_r = h_psi_r.at[pos_x, pos_y].add(couplings * c_e)
        return (h_c_e, h_psi_r)

    def apply_H_flat(v: Array) -> Array:
        c_e = v[:n_e]
        psi_r = v[n_e:].reshape(Lx, Ly)
        hc, hp = apply_H((c_e, psi_r))
        return jnp.concatenate([hc, hp.ravel()])

    return apply_H, apply_H_flat


def _substeps(t_np: np.ndarray, dt: float) -> tuple[int, Array]:
    """Steps per output interval and their sizes, so that no step exceeds `dt`."""
    dts_out = np.diff(t_np)
    n_sub = max(1, int(math.ceil(float(dts_out.max()) / dt)))
    return n_sub, jnp.asarray(dts_out / n_sub, dtype=jnp.float64)


@partial(jax.jit, static_argnames=("n_sub",))
def _strang_trajectory_2d(
    wk_eff: Array,
    pos_x: Array,
    pos_y: Array,
    det_eff: Array,
    coup: Array,
    c0: Array,
    hs: Array,
    *,
    n_sub: int,
) -> tuple[Array, Array, Array]:
    r"""Strang split-step trajectory of emitters on a periodic lattice (`1705.06677v3` Eq. 4).

    Each output interval takes `n_sub` steps of size `hs[i]`: half a step of the bath and
    emitter phases, the exact $2\times 2$ rotation between each emitter and its site, and
    the second half step. Returns the final bath in momentum space (unnormalized FFT),
    the emitter amplitudes after every interval and the norm. An emitter with zero
    coupling and amplitude is inert, which pads a batch to a common emitter number.
    """
    n_sites = wk_eff.size

    def outer(carry, h):
        phase_b_half = jnp.exp(-0.5j * wk_eff * h)
        phase_e_half = jnp.exp(-0.5j * det_eff * h)
        c_rot = jnp.cos(coup * h)
        s_rot = -1.0j * jnp.sin(coup * h)

        def step(state, _):
            c_e, psi_k = state
            c_e = phase_e_half * c_e
            psi_r = jnp.fft.ifft2(phase_b_half * psi_k)
            a_loc = psi_r[pos_x, pos_y]
            psi_r = psi_r.at[pos_x, pos_y].set(s_rot * c_e + c_rot * a_loc)
            c_e = phase_e_half * (c_rot * c_e + s_rot * a_loc)
            return (c_e, phase_b_half * jnp.fft.fft2(psi_r)), None

        (c_e, psi_k), _ = jax.lax.scan(step, carry, None, length=n_sub)
        norm = jnp.sum(jnp.abs(c_e) ** 2) + jnp.sum(jnp.abs(psi_k) ** 2) / n_sites
        return (c_e, psi_k), (c_e, norm)

    psi_k0 = jnp.zeros(wk_eff.shape, dtype=jnp.complex128)
    (_, psi_k), (c_hist, norm_hist) = jax.lax.scan(outer, (c0, psi_k0), hs)
    return psi_k, c_hist, norm_hist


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
        Shape `(B, N_e)`. Defaults to the band centre.

    Returns
    -------
    Array
        Complex amplitudes of shape `(B, len(t_grid))`.
    """
    t_np = np.asarray(t_grid, dtype=np.float64)
    n_sub, hs = _substeps(t_np, dt)
    L_int = int(L)
    wk = StructuredBath2D(Lx=L_int, Ly=L_int, J=jnp.asarray(J, dtype=jnp.float64)).dispersion().astype(jnp.complex128)
    pos = jnp.asarray(positions, dtype=jnp.int32) % L_int
    coup = jnp.asarray(couplings, dtype=jnp.float64)
    c0 = jnp.asarray(initial_amplitudes, dtype=jnp.complex128)
    det = jnp.zeros(coup.shape, jnp.complex128) if detunings is None else jnp.asarray(detunings, jnp.complex128)

    def one(args):
        pos_b, det_b, coup_b, c0_b = args
        _, c_hist, _ = _strang_trajectory_2d(wk, pos_b[:, 0], pos_b[:, 1], det_b, coup_b, c0_b, hs, n_sub=n_sub)
        return jnp.concatenate([c0_b[None], c_hist]) @ c0_b.conj()

    return jax.lax.map(one, (pos, det, coup, c0), batch_size=batch_size)


def evolve_emitters_2d_lattice(
    emitters: EmitterConfig,
    Lx: int,
    Ly: int,
    t_grid: Array,
    *,
    J: float | Array = 1.0,
    method: str = "split_step",
    dt: float = 0.2,
    krylov_dim: int = 20,
) -> EmitterDynamicsResult:
    r"""Real-time single-excitation Schrödinger evolution on an $L_x \times L_y$ periodic 2D bath.

    Supports four propagators with zero hand-rolled ODE steppers:

    - `"split_step"` (default): 2nd-order Strang 2D-FFT spectral split-step
      (`1705.06677v3` Sec. III A, Eq. 4) combining exact diagonal evolution in $\mathbf{k}$-space
      with exact local $2\times 2$ emitter–site rotations in real space
      ($O(L_x L_y \log(L_x L_y))$ per step, exact norm preservation for $\kappa = \Gamma^* = 0$).
      Requires distinct emitter sites.
    - `"rk4"`: delegates directly to `gaussianx.dynamics.rk4_step`.
    - `"gl4"`: delegates directly to symplectic `gaussianx.dynamics.gl4_step`.
    - `"krylov"`: delegates directly to `gaussianx.geometry.krylov.krylov_expm_multiply`
      (Hermitian case $\kappa = \Gamma^* = 0$).

    Parameters
    ----------
    emitters : EmitterConfig
        Emitter positions, detunings, couplings, initial amplitudes, and optional losses.
    Lx, Ly : int
        2D periodic lattice dimensions.
    t_grid : Array
        Monotonic array of sample times starting at $t_0 = 0$.
    J : float or Array, optional
        Nearest-neighbor bath hopping amplitude (default `1.0`).
    method : {'split_step', 'rk4', 'gl4', 'krylov'}, optional
        Time-evolution propagator (default `'split_step'`).
    dt : float, optional
        Maximum internal time step size (default `0.2`).
    krylov_dim : int, optional
        Krylov subspace dimension when `method='krylov'` (default `20`).
    """
    t_np = np.asarray(t_grid, dtype=np.float64)
    if t_np.ndim != 1 or t_np.size < 1:
        raise ValueError("t_grid must be a 1D non-empty array.")
    if abs(t_np[0]) > 1e-14:
        raise ValueError(f"t_grid must start at t=0, got t_grid[0]={t_np[0]}.")
    if np.any(np.diff(t_np) < -1e-14):
        raise ValueError("t_grid must be non-decreasing.")

    bath = StructuredBath2D(Lx=int(Lx), Ly=int(Ly), J=jnp.asarray(J, dtype=jnp.float64))
    wk = bath.dispersion().astype(jnp.float64)
    pos_x, pos_y = _normalize_positions_2d(emitters.positions, bath.Lx, bath.Ly)
    det = jnp.asarray(emitters.detunings, dtype=jnp.float64)
    coup = jnp.asarray(emitters.couplings, dtype=jnp.float64)
    c0 = jnp.asarray(emitters.initial_amplitudes, dtype=jnp.complex128)
    kappa = jnp.asarray(emitters.bath_loss, dtype=jnp.float64)
    gamma_star = jnp.asarray(emitters.emitter_loss, dtype=jnp.float64)

    n_e = emitters.n_emitters
    if method == "split_step":
        # Verify distinct emitter positions for exact local 2x2 rotations
        pos_set = {(int(p[0]) % bath.Lx, int(p[1]) % bath.Ly) for p in emitters.positions}
        if len(pos_set) != n_e:
            raise ValueError("method='split_step' requires distinct emitter lattice sites.")

    # Compute uniform sub-step count per output interval for compiled lax.scan
    dts_out = np.diff(t_np)
    if dts_out.size == 0:
        psi_r0 = jnp.zeros((bath.Lx, bath.Ly), dtype=jnp.complex128)
        c_amps = c0[None, :]
        pops = jnp.abs(c_amps) ** 2
        coll = jnp.sum(c0.conj() * c0)[None]
        return EmitterDynamicsResult(
            t_grid=jnp.asarray(t_np),
            emitter_amplitudes=c_amps,
            emitter_populations=pops,
            collective_amplitude=coll,
            collective_population=jnp.abs(coll) ** 2,
            final_bath_real=psi_r0,
            final_bath_k=psi_r0,
            norm_history=jnp.sum(pops, axis=-1),
        )

    if method == "split_step":
        n_sub, hs = _substeps(t_np, dt)
        psi_k_fin, c_hist, nrm_hist = _strang_trajectory_2d(
            wk - 0.5j * kappa, pos_x, pos_y, det - 0.5j * gamma_star, coup, c0, hs, n_sub=n_sub
        )
        psi_r_fin = jnp.fft.ifft2(psi_k_fin)
        # Convert FFT-unnormalized psi_k to orthonormal C_k = (1/N) sum_n e^{-i k.n} C_n = fft2(C_n) / N
        psi_k_norm = psi_k_fin / math.sqrt(bath.Lx * bath.Ly)

    elif method in ("rk4", "gl4", "krylov"):
        apply_H, apply_H_flat = _build_single_exc_matvec_2d(
            wk, pos_x, pos_y, det, coup, kappa, gamma_star
        )
        psi_r0 = jnp.zeros((bath.Lx, bath.Ly), dtype=jnp.complex128)
        max_dt = float(np.max(dts_out))
        n_sub = max(1, int(math.ceil(max_dt / dt)))
        hs = jnp.asarray(dts_out / n_sub, dtype=jnp.float64)

        if method in ("rk4", "gl4"):
            stepper = dynamics.rk4_step if method == "rk4" else dynamics.gl4_step

            def _rhs(state):
                hc, hp = apply_H(state)
                return (-1.0j * hc, -1.0j * hp)

            @jax.jit
            def _run_ode(c_init, pr_init, h_arr):
                def outer(carry, h_step):
                    def inner(st, _):
                        return stepper(_rhs, st, h_step), None

                    st_n, _ = jax.lax.scan(inner, carry, None, length=n_sub)
                    c_cur, pr_cur = st_n
                    nrm = jnp.sum(jnp.abs(c_cur) ** 2) + jnp.sum(jnp.abs(pr_cur) ** 2)
                    return st_n, (c_cur, nrm)

                (c_fin, pr_fin), (c_hist, nrm_hist) = jax.lax.scan(
                    outer, (c_init, pr_init), h_arr
                )
                return c_fin, pr_fin, c_hist, nrm_hist

            _, psi_r_fin, c_hist, nrm_hist = _run_ode(c0, psi_r0, hs)
        else:
            v0 = jnp.concatenate([c0, psi_r0.ravel()])

            @jax.jit
            def _run_krylov(v_init, h_arr):
                def outer(v_cur, h_step):
                    def inner(v_s, _):
                        return (
                            krylov.krylov_expm_multiply(
                                apply_H_flat, v_s, h_step, m=krylov_dim, imag=True
                            ),
                            None,
                        )

                    v_n, _ = jax.lax.scan(inner, v_cur, None, length=n_sub)
                    c_cur = v_n[:n_e]
                    nrm = jnp.sum(jnp.abs(v_n) ** 2)
                    return v_n, (c_cur, nrm)

                v_fin, (c_hist, nrm_hist) = jax.lax.scan(outer, v_init, h_arr)
                return v_fin, c_hist, nrm_hist

            v_fin, c_hist, nrm_hist = _run_krylov(v0, hs)
            psi_r_fin = v_fin[n_e:].reshape(bath.Lx, bath.Ly)

        psi_k_norm = jnp.fft.fft2(psi_r_fin) / math.sqrt(bath.Lx * bath.Ly)
    else:
        raise ValueError(
            f"Unknown method {method!r}; expected 'split_step', 'rk4', 'gl4', or 'krylov'."
        )

    c_all = jnp.concatenate([c0[None, :], c_hist], axis=0)
    nrm0 = jnp.sum(jnp.abs(c0) ** 2)[None]
    nrm_all = jnp.concatenate([nrm0, nrm_hist], axis=0)
    pops = jnp.abs(c_all) ** 2
    coll_amp = c_all @ c0.conj()
    return EmitterDynamicsResult(
        t_grid=jnp.asarray(t_np, dtype=jnp.float64),
        emitter_amplitudes=c_all,
        emitter_populations=pops,
        collective_amplitude=coll_amp,
        collective_population=jnp.abs(coll_amp) ** 2,
        final_bath_real=psi_r_fin,
        final_bath_k=psi_k_norm,
        norm_history=nrm_all,
    )


def evolve_emitters_1d_lattice(
    emitters: EmitterConfig,
    L: int,
    t_grid: Array,
    *,
    J: float | Array = 1.0,
    dt: float = 0.05,
    record_bath: bool = False,
) -> tuple[EmitterDynamicsResult, Array | None]:
    r"""Real-time 1D-FFT Strang split-step evolution on a periodic $L$-site chain (`1705.06677v3` Sec. IV).

    When `record_bath=True`, also returns the full space-time bath amplitude
    trajectory `bath_history` of shape `(n_times, L)` (used for `1705.06677` Fig. 5b).
    """
    t_np = np.asarray(t_grid, dtype=np.float64)
    L_int = int(L)
    k = jnp.fft.fftfreq(L_int) * (2.0 * jnp.pi)
    wk = bath_dispersion_1d(k, J=J)
    pos = jnp.asarray([int(p[0]) % L_int for p in emitters.positions], dtype=jnp.int32)
    det = jnp.asarray(emitters.detunings, dtype=jnp.float64)
    coup = jnp.asarray(emitters.couplings, dtype=jnp.float64)
    c0 = jnp.asarray(emitters.initial_amplitudes, dtype=jnp.complex128)
    kappa = jnp.asarray(emitters.bath_loss, dtype=jnp.float64)
    gamma_star = jnp.asarray(emitters.emitter_loss, dtype=jnp.float64)

    dts_out = np.diff(t_np)
    max_dt = float(np.max(dts_out)) if dts_out.size > 0 else dt
    n_sub = max(1, int(math.ceil(max_dt / dt)))
    hs = jnp.asarray(dts_out / n_sub, dtype=jnp.float64)

    wk_eff = wk - 0.5j * kappa
    det_eff = det - 0.5j * gamma_star
    psi_k0 = jnp.zeros((L_int,), dtype=jnp.complex128)

    @jax.jit
    def _run(c_init, pk_init, h_arr):
        def outer(carry, h_step):
            phase_b_half = jnp.exp(-0.5j * wk_eff * h_step)
            phase_e_half = jnp.exp(-0.5j * det_eff * h_step)
            c_rot = jnp.cos(coup * h_step)
            s_rot = -1.0j * jnp.sin(coup * h_step)

            def inner(st, _):
                c_e, pk = st
                c_e = phase_e_half * c_e
                pk = phase_b_half * pk
                pr = jnp.fft.ifft(pk)
                a_loc = pr[pos]
                c_new = c_rot * c_e + s_rot * a_loc
                a_new = s_rot * c_e + c_rot * a_loc
                pr = pr.at[pos].set(a_new)
                pk = phase_b_half * jnp.fft.fft(pr)
                c_new = phase_e_half * c_new
                return (c_new, pk), None

            carry_n, _ = jax.lax.scan(inner, carry, None, length=n_sub)
            c_cur, pk_cur = carry_n
            nrm = jnp.sum(jnp.abs(c_cur) ** 2) + jnp.sum(jnp.abs(pk_cur) ** 2) / L_int
            pr_rec = jnp.fft.ifft(pk_cur) if record_bath else jnp.zeros((0,), dtype=jnp.complex128)
            return carry_n, (c_cur, nrm, pr_rec)

        (c_fin, pk_fin), (c_hist, nrm_hist, pr_hist) = jax.lax.scan(
            outer, (c_init, pk_init), h_arr
        )
        return c_fin, pk_fin, c_hist, nrm_hist, pr_hist

    _, psi_k_fin, c_hist, nrm_hist, pr_hist = _run(c0, psi_k0, hs)
    psi_r_fin = jnp.fft.ifft(psi_k_fin)
    psi_k_norm = psi_k_fin / math.sqrt(L_int)

    c_all = jnp.concatenate([c0[None, :], c_hist], axis=0)
    nrm_all = jnp.concatenate([jnp.sum(jnp.abs(c0) ** 2)[None], nrm_hist], axis=0)
    pops = jnp.abs(c_all) ** 2
    coll_amp = c_all @ c0.conj()
    res = EmitterDynamicsResult(
        t_grid=jnp.asarray(t_np, dtype=jnp.float64),
        emitter_amplitudes=c_all,
        emitter_populations=pops,
        collective_amplitude=coll_amp,
        collective_population=jnp.abs(coll_amp) ** 2,
        final_bath_real=psi_r_fin,
        final_bath_k=psi_k_norm,
        norm_history=nrm_all,
    )
    if record_bath:
        bath_all = jnp.concatenate(
            [jnp.zeros((1, L_int), dtype=jnp.complex128), pr_hist], axis=0
        )
        return res, bath_all
    return res, None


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
    method: str = "split_step",
) -> EmitterDynamicsResult:
    r"""Simulate the 4-emitter square plaquette at $(2n, 0), (0, 2n), (2n, 4n), (4n, 2n)$ (`1705.06673` Fig. 3, `1705.06677` Fig. 13).

    Shifts the plaquette center to $(L/2, L/2)$ on an $L \times L$ periodic lattice.
    Choosing `phases=(1, -1, 1, -1)` prepares the perfect subradiant bound-in-continuum
    state $|\Phi_{4,-}\rangle$ that traps photons inside the diamond; `phases=(1, 1, 1, 1)`
    prepares the superradiant state $|\Phi_{4,+}\rangle$ radiating into eight quasi-1D
    diagonal beams.
    """
    n_int = int(n)
    c = int(L) // 2
    offsets = ((0, -2 * n_int), (-2 * n_int, 0), (0, 2 * n_int), (2 * n_int, 0))
    # Matches (2n, 0), (0, 2n), (2n, 4n), (4n, 2n) shifted by (c - 2n, c - 2n) ->
    # (c, c - 2n), (c - 2n, c), (c, c + 2n), (c + 2n, c)
    positions = tuple((c + dx, c + dy) for dx, dy in offsets)
    amp = jnp.asarray(phases, dtype=jnp.complex128)
    amp = amp / jnp.linalg.norm(amp)
    cfg = EmitterConfig(
        positions=positions,
        detunings=jnp.full((4,), float(Delta), dtype=jnp.float64),
        couplings=jnp.full((4,), float(g), dtype=jnp.float64),
        initial_amplitudes=amp,
        bath_loss=jnp.asarray(kappa, dtype=jnp.float64),
    )
    return evolve_emitters_2d_lattice(cfg, L, L, t_grid, J=J, method=method, dt=dt)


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


# ---------------------------------------------------------------------------
# Exact many-body Fock-space cross-check (`gaussianx.fock`)
# ---------------------------------------------------------------------------


def exact_fock_emitter_bath_check(
    Lx: int,
    Ly: int,
    emitter_positions: Sequence[tuple[int, int]],
    Delta: float,
    g: float,
    initial_emitter_amplitudes: Sequence[complex],
    t_grid: Array,
    *,
    J: float = 1.0,
    boson_cutoff: int = 2,
) -> tuple[Array, Array]:
    r"""Exact full many-body spin–boson evolution via `gaussianx.fock.ProductSpace`.

    Constructs the exact many-body Hamiltonian
    $H = \Delta\sum_j \sigma_{ee}^j - J\sum_{\langle \mathbf{n},\mathbf{m}\rangle}
    (a_{\mathbf{m}}^\dagger a_{\mathbf{n}} + \mathrm{h.c.}) + g\sum_j (a_{\mathbf{n}_j}\sigma_{eg}^j + \mathrm{h.c.})$
    on `ProductSpace((SpinFock(N_e), BosonFock(Lx*Ly, cutoff=boson_cutoff, total_cutoff=True)))`
    and evolves via `gaussianx.fock.eigh` / `expm_herm`.

    Returns `(emitter_populations, final_bath_occupations)` of shapes `(n_times, N_e)`
    and `(Lx, Ly)` for direct machine-precision verification against
    `evolve_emitters_2d_lattice`.
    """
    n_e = len(emitter_positions)
    n_b = int(Lx) * int(Ly)
    spin_sp = fock.SpinFock(n_e, spin=0.5)
    boson_sp = fock.BosonFock(n_b, cutoff=int(boson_cutoff), total_cutoff=True)
    prod = fock.ProductSpace((spin_sp, boson_sp))
    dim_s, dim_b = spin_sp.dim, boson_sp.dim

    # Spin operators: in SpinFock, |0> = |+1/2> = |e>, |1> = |-1/2> = |g>.
    # sigma_ee = (I + sigma_z) / 2, sigma_eg = |e><g| = S_+ = (Sx + i Sy), sigma_ge = S_-.
    sx_l, sy_l, sz_l = spin_sp.spin_ops(pauli=False, dtype=jnp.complex128)
    eye_s = jnp.eye(dim_s, dtype=jnp.complex128)
    eye_b = jnp.eye(dim_b, dtype=jnp.complex128)

    sig_ee = [0.5 * eye_s + sz_l[j] for j in range(n_e)]
    sig_eg = [sx_l[j] + 1.0j * sy_l[j] for j in range(n_e)]
    sig_ge = [sx_l[j] - 1.0j * sy_l[j] for j in range(n_e)]

    b_l, bd_l = boson_sp.boson_ops(dtype=jnp.complex128)

    # Build periodic 2D hopping matrix matching dispersion -2J(cos kx + cos ky)
    # Note: for L=2, periodic neighbor +1 and -1 are the SAME site, so the exact
    # Fourier-mode Hamiltonian sum_k (-2J(cos kx + cos ky)) a_k^dag a_k has
    # H_{mn} = -J * sum_{dir in (+x,-x,+y,-y)} delta_{m, n + dir} (2 bonds for L=2!).
    H_bath_b = jnp.zeros((dim_b, dim_b), dtype=jnp.complex128)
    for x in range(int(Lx)):
        for y in range(int(Ly)):
            src = x * int(Ly) + y
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                dst = ((x + dx) % int(Lx)) * int(Ly) + ((y + dy) % int(Ly))
                H_bath_b = H_bath_b - float(J) * (bd_l[dst] @ b_l[src])

    H_s = jnp.zeros((dim_s, dim_s), dtype=jnp.complex128)
    for j in range(n_e):
        H_s = H_s + float(Delta) * sig_ee[j]

    H_full = jnp.kron(H_s, eye_b) + jnp.kron(eye_s, H_bath_b)
    for j, (px, py) in enumerate(emitter_positions):
        site_idx = (int(px) % int(Lx)) * int(Ly) + (int(py) % int(Ly))
        H_full = H_full + float(g) * (
            jnp.kron(sig_eg[j], b_l[site_idx]) + jnp.kron(sig_ge[j], bd_l[site_idx])
        )

    # Initial state: sum_j c_j |e_j, g_{-j}> x |vac_B>
    # Ground state |g...g> is the last computational basis vector (index dim_s - 1).
    g_all = jnp.zeros((dim_s,), dtype=jnp.complex128).at[dim_s - 1].set(1.0)
    amps = jnp.asarray(initial_emitter_amplitudes, dtype=jnp.complex128)
    amps = amps / jnp.linalg.norm(amps)
    psi_s0 = sum(amps[j] * (sig_eg[j] @ g_all) for j in range(n_e))
    psi_b0 = boson_sp.vacuum(dtype=jnp.complex128)
    psi0 = jnp.kron(psi_s0, psi_b0)
    assert psi0.shape == (prod.dim,)

    evals, evecs = fock.eigh(H_full)
    coeffs0 = evecs.conj().T @ psi0
    t_arr = jnp.asarray(t_grid, dtype=jnp.float64)
    # psi(t) = evecs @ (exp(-i evals t) * coeffs0)
    phases = jnp.exp(-1.0j * t_arr[:, None] * evals[None, :]) * coeffs0[None, :]
    psis = phases @ evecs.T  # (n_t, dim)

    # Emitter excited populations <sigma_ee^j>
    n_ops_s = jnp.stack([jnp.diag(jnp.real(op)) for op in sig_ee], axis=0)  # (N_e, dim_s)
    psis_sb = psis.reshape(t_arr.shape[0], dim_s, dim_b)
    prob_s = jnp.sum(jnp.abs(psis_sb) ** 2, axis=-1)  # (n_t, dim_s)
    em_pops = prob_s @ n_ops_s.T  # (n_t, N_e)

    # Final bath site occupations <a_m^dag a_m>
    prob_b_fin = jnp.sum(jnp.abs(psis_sb[-1]) ** 2, axis=0)  # (dim_b,)
    occ_b = boson_sp.occupations  # (dim_b, n_b)
    bath_occ_fin = (prob_b_fin @ occ_b).reshape(int(Lx), int(Ly))
    return em_pops, bath_occ_fin


__all__ = [
    "BoundStateResult",
    "ContourDecomposition",
    "EULER_GAMMA",
    "EmitterConfig",
    "EmitterDynamicsResult",
    "StructuredBath2D",
    "bath_dispersion_1d",
    "bath_dispersion_2d",
    "bath_dos_1d",
    "bath_dos_2d",
    "bath_dself_energy_1d",
    "bath_dself_energy_2d",
    "bath_group_velocity_2d",
    "bath_self_energy_1d",
    "bath_self_energy_2d",
    "bath_self_energy_2d_retarded",
    "complete_elliptic_ke",
    "decompose_resolvent_1d",
    "decompose_resolvent_2d",
    "diagonal_emission_fraction",
    "directional_emission_plaquette",
    "evolve_emitters_1d_lattice",
    "evolve_emitter_batch_2d",
    "evolve_emitters_2d_lattice",
    "evolve_four_emitter_subradiant_exact",
    "evolve_single_emitter_2d_exact",
    "exact_fock_emitter_bath_check",
    "find_bound_states_1d",
    "find_bound_states_2d",
    "find_unstable_pole_1d",
    "find_unstable_pole_2d",
    "four_emitter_subradiant_self_energy_2d",
    "four_emitter_subradiant_steady_amplitude",
    "lambert_w0",
    "non_markovian_rate_2d",
    "subradiant_pole_2d_diagonal",
    "subradiant_rate_2d_asymptotic",
    "two_emitter_self_energy_1d",
    "two_emitter_self_energy_2d",
]
