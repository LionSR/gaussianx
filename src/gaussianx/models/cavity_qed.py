r"""One charge coupled to one cavity mode at any strength.

In the Coulomb gauge a charge with momentum $\hat{p}$ in the potential $V$ and a mode of frequency $\omega_c$ have the
Hamiltonian

$$
\hat{H}_{\mathrm{C}} = \frac{\hat{p}^2}{2m} + V(\hat{x}) - g x_\Omega \hat{p} (\hat{b} + \hat{b}^\dagger)
+ \Omega \hat{b}^\dagger \hat{b} .
$$

Ashida, İmamoğlu and Demler (`arXiv:2010.03583`) remove the coupling to the momentum with
$\hat{U} = \exp(-i \xi_g \hat{p} \hat{\pi})$, where $\hat{\pi} = i (\hat{b}^\dagger - \hat{b})$. This gives the
asymptotically decoupled (AD) frame

$$
\hat{H}_U = \frac{\hat{p}^2}{2 m_{\mathrm{eff}}} + V(\hat{x} + \xi_g \hat{\pi}) + \Omega \hat{b}^\dagger \hat{b} .
$$

The length $\xi_g$ vanishes for $g \to 0$ and for $g \to \infty$, so a few photons suffice at every coupling $g$.
`transformations.ad_frame_params` gives $\Omega$, $x_\Omega$, $\xi_g$ and $m_{\mathrm{eff}}$.

The functions below give the energies of an electron in a cosine lattice, those of the tight-binding models of its
lowest band, and those of a dipole in a double well. They can be mapped over $g$ and compiled. Units are $\hbar = 1$.
"""

from __future__ import annotations

import math
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array

from .. import fock, geometry, quadrature
from ..operator.terms import OperatorSum, product_word
from ..transformations import ad_frame_params


def _annihilation(n_c: int) -> Array:
    r"""Operator $\hat{b}$ on the states with up to $n_c$ photons."""
    return fock.BosonFock(1, n_c + 1).single_mode_ops(dtype=float)[0]


def _displacement(length: Array | float, n_c: int) -> Array:
    r"""Matrix $R = \exp[\alpha (\hat{b}^\dagger - \hat{b})]$, whose even part is $\cos \alpha\hat{\pi}$.

    The odd part is $-i \sin \alpha\hat{\pi}$.
    """
    b = _annihilation(n_c)
    return geometry.expm(length * (b.T - b))


def _plane_waves(k: Array | float, d: float, m_cut: int) -> Array:
    """Momenta of the plane waves with crystal momentum `k`."""
    return k + 2.0 * math.pi / d * jnp.arange(-m_cut, m_cut + 1)


def _lattice(p: Array, v: Array | float, mass: Array | float) -> Array:
    r"""Matrix of $\hat{p}^2/2m + v[1 + \cos(2\pi x/d)]$ in the plane waves with the momenta `p`."""
    hop = jnp.eye(p.size, k=1)
    return jnp.diag(p * p / (2.0 * mass) + v) + 0.5 * v * (hop + hop.T)


def periodic_bloch_bands(
    k: Array | float, *, v: Array | float, d: float, mass: Array | float = 1.0, m_cut: int = 64
) -> tuple[Array, Array]:
    r"""Energies and states of $\hat{p}^2/2m + v[1 + \cos(2\pi x/d)]$ at the crystal momentum $k$.

    The columns of the second array are the states in the plane waves with momentum $k + 2\pi m/d$, $|m| \le$ `m_cut`.
    """
    return jnp.linalg.eigh(_lattice(_plane_waves(k, d, m_cut), v, mass))


def periodic_cavity_spectrum(
    k: Array | float,
    g: Array | float,
    *,
    v: Array | float,
    d: float,
    omega_c: float = 1.0,
    mass: float = 1.0,
    frame: Literal["ad", "coulomb"] = "ad",
    n_states: int | None = None,
    n_bands: int = 32,
    n_c: int = 12,
    m_cut: int = 64,
) -> Array:
    r"""Lowest energies of an electron in the lattice $V(x) = v[1 + \cos(2\pi x/d)]$ at the crystal momentum $k$.

    The basis has the lowest `n_bands` bands of the lattice, for the mass $m_{\mathrm{eff}}$ in the AD frame (Eq. S12)
    and for the bare mass in the Coulomb gauge (Eq. S21), and up to `n_c` photons. Phases are chosen such that the
    matrices are real.

    Both frames have the same spectrum, but the Coulomb gauge needs many more bands and photons at strong coupling. For
    $v = 5/16$, $d = 4$ and $g = 10$, its five lowest levels are too high by up to $3 \cdot 10^{-3}$ with the default
    cutoffs. In the AD frame the electron becomes heavy, so deep wells at strong coupling need a larger `m_cut`.
    """
    params = ad_frame_params(g, omega_c=omega_c, mass=mass)
    p = _plane_waves(k, d, m_cut)
    H = _lattice(p, v, params.m_eff if frame == "ad" else mass)
    # Differentiate in a fixed basis, since the derivatives of single bands are not finite at k = 0 and pi/d, where high
    # bands are degenerate. This differs from the derivative of the truncated energies by the error of the basis.
    states = jax.lax.stop_gradient(jnp.linalg.eigh(H)[1][:, :n_bands])
    if frame == "ad":
        hop = states[:-1].T @ states[1:]
        shift = _displacement(2.0 * math.pi / d * params.xi_g, n_c)
        even, odd = shift + shift.T - 2.0 * jnp.eye(n_c + 1), shift - shift.T
        coupling = 0.25 * v * (jnp.kron(hop + hop.T, even) + jnp.kron(hop - hop.T, odd))
    elif frame == "coulomb":
        b = _annihilation(n_c)
        coupling = -g * params.x_scale * jnp.kron(states.T * p @ states, b + b.T)
    else:
        raise ValueError(f"Unknown frame {frame!r}; expected 'ad' or 'coulomb'.")
    photons = params.omega_dressed * jnp.diag(jnp.arange(n_c + 1.0))
    uncoupled = jnp.kron(states.T @ H @ states, jnp.eye(n_c + 1)) + jnp.kron(jnp.eye(states.shape[1]), photons)
    return jnp.linalg.eigvalsh(uncoupled + coupling)[:n_states]


def periodic_tight_binding_band(
    k: Array,
    g: Array | float,
    *,
    v: Array | float,
    d: float,
    omega_c: float = 1.0,
    mass: float = 1.0,
    frame: Literal["ad", "coulomb"] = "ad",
    n_c: int = 12,
    n_k: int = 64,
    m_cut: int = 64,
) -> Array:
    r"""Lowest energy of the tight-binding model of one frame at the crystal momenta `k`.

    The model has the Wannier states of the lowest band and keeps the matrix elements within a site and between
    neighbors, which are averages over `n_k` crystal momenta. In the AD frame it is Eq. (9),

    $$
    \epsilon_k + v_k [\cos(2\pi\xi_g\hat{\pi}/d) - 1] + \Omega \hat{b}^\dagger \hat{b} ,
    $$

    with the energy $\epsilon_k$ of the band and the mean value $v_k$ of $v\cos(2\pi x/d)$. In the Coulomb gauge the
    mean momentum $p_k$ displaces the photons, and the energy is $\epsilon_k - (g x_\Omega p_k)^2/\Omega$. This is
    Eq. (S27) with $|\tilde{\lambda}_g|^2$ in place of the printed $\tilde{\lambda}_g^2$. The latter is negative,
    because the matrix element $\tilde{\lambda}_g$ of $g x_\Omega \hat{p}$ between neighbors is imaginary.
    """
    params = ad_frame_params(g, omega_c=omega_c, mass=mass)
    zone = jnp.linspace(-math.pi / d, math.pi / d, n_k, endpoint=False)

    def lowest(q: Array) -> tuple[Array, Array, Array]:
        """Energy, potential and momentum of the lowest band."""
        p = _plane_waves(q, d, m_cut)
        H = _lattice(p, v, params.m_eff if frame == "ad" else mass)
        state = geometry.lowest_projector(H, 1)
        return jnp.sum(state * H), v * jnp.trace(state, offset=1), p @ jnp.diagonal(state)

    def neighbors(values: Array) -> Array:
        return jnp.mean(values) + 2.0 * jnp.mean(values * jnp.cos(zone * d)) * jnp.cos(k * d)

    energy, potential, momentum = jax.vmap(lowest)(zone)
    band = neighbors(energy)
    if frame == "coulomb":
        momentum = 2.0 * jnp.mean(momentum * jnp.sin(zone * d)) * jnp.sin(k * d)
        return band - (g * params.x_scale * momentum) ** 2 / params.omega_dressed
    if frame != "ad":
        raise ValueError(f"Unknown frame {frame!r}; expected 'ad' or 'coulomb'.")
    shift = _displacement(2.0 * math.pi / d * params.xi_g, n_c)
    fluctuation = 0.5 * (shift + shift.T) - jnp.eye(n_c + 1)
    photons = params.omega_dressed * jnp.diag(jnp.arange(n_c + 1.0))
    return band + jnp.linalg.eigvalsh(neighbors(potential)[..., None, None] * fluctuation + photons)[..., 0]


def double_well_cavity_spectrum(
    g: Array | float,
    *,
    lam: float,
    mu: float,
    omega_c: float = 1.0,
    mass: float = 1.0,
    frame: Literal["ad", "pzw"] = "ad",
    n_states: int = 8,
    n_matter: int = 48,
    n_c: int = 24,
    n_grid: int = 480,
    x_max: float = 4.0,
) -> Array:
    r"""Lowest energies of a dipole in the double well $V(x) = -\lambda x^2/2 + \mu x^4/4$.

    `frame="ad"` expands $V(\hat{x} + \xi_g\hat{\pi})$ in powers of $\hat{\pi}$ on the states with up to `n_c` photons
    (Eq. S30), and `frame="pzw"` is the Power–Zienau–Woolley frame (Eq. S31)

    $$
    \frac{\hat{p}^2}{2m} + V(\hat{x}) + m g^2 \hat{x}^2 + i g \sqrt{m\omega_c}\, \hat{x} (\hat{a}^\dagger - \hat{a})
    + \omega_c \hat{a}^\dagger \hat{a} .
    $$

    The matter basis has the lowest `n_matter` states of the part without photon operators, from a sine grid on
    $|x| <$ `x_max`. In the AD frame the coordinate is displaced by $\xi_g\hat{\pi}$, so narrow wells need many of them
    near $g = \omega_c$. All energies in the PZW frame are higher by $(\Omega - \omega_c)/2$, because the other frames
    leave out the zero-point energy of the photon.
    """
    params = ad_frame_params(g, omega_c=omega_c, mass=mass)
    b = _annihilation(n_c)
    q, one = b + b.T, jnp.eye(n_matter)
    x, minus_d2, _ = quadrature.sine_dvr(n_grid, x_max)
    if frame == "ad":
        matter_mass, stiffness, photon = params.m_eff, 0.0, params.omega_dressed
    elif frame == "pzw":
        matter_mass, stiffness, photon = mass, 2.0 * mass * jnp.square(g), omega_c
    else:
        raise ValueError(f"Unknown frame {frame!r}; expected 'ad' or 'pzw'.")
    well = 0.5 * (stiffness - lam) * x**2 + 0.25 * mu * x**4
    energies, states = quadrature.parity_eigh(minus_d2 / (2.0 * matter_mass) + jnp.diag(well), n_matter)
    x1, x2, x3 = (states.T * x**power @ states for power in (1, 2, 3))
    if frame == "ad":
        y = params.xi_g * q
        y2 = y @ y
        coupling = [(mu * x3 - lam * x1, y), (1.5 * mu * x2 - 0.5 * lam * one, y2), (mu * x1, y2 @ y)]
        coupling.append((0.25 * mu * one, y2 @ y2))
    else:
        coupling = [(g * math.sqrt(mass * omega_c) * x1, q)]

    # Reflection of x and of the photon field splits the matrix into two blocks.
    space = fock.ProductSpace((fock.SpinFock(1, local_dim=n_matter, sector="cluster"), fock.BosonFock(1, n_c + 1)))
    terms = [(jnp.diag(energies), jnp.eye(n_c + 1)), (one, photon * (b.T @ b)), *coupling]
    H = OperatorSum(tuple(product_word(term, sector=space.sector) for term in terms))
    blocks = [fock.to_dense(H, fock.SymmetrySector.matter_boson_parity(space, parity)) for parity in (0, 1)]
    return jnp.sort(jnp.concatenate([jnp.linalg.eigvalsh(block) for block in blocks]))[:n_states]


__all__ = [
    "double_well_cavity_spectrum",
    "periodic_bloch_bands",
    "periodic_cavity_spectrum",
    "periodic_tight_binding_band",
]
