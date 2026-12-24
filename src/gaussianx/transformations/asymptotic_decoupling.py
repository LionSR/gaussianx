r"""Asymptotically decoupled (AD) frame of a charge coupled to photon modes, and vacuum-dressed potentials.

Ashida, İmamoğlu and Demler (`arXiv:2010.03583`) absorb the $\hat{A}^2$ term of the minimal coupling
$(\hat{p} - q\hat{A})^2/2m$ into dressed photons of frequency $\Omega$ and remove the coupling to the momentum with
$\hat{U} = \exp(-i\hat{p}\hat{\Xi})$. This leaves a larger mass $m_{\mathrm{eff}}$ and the displaced potential
$V(\hat{x} + \hat{\Xi})$, where $\hat{\Xi} = i\sum_n \xi_n(\hat{b}_n^\dagger - \hat{b}_n)$. `arXiv:2105.08833` extends
the frame to a waveguide with many modes. Units are $\hbar = 1$.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, NamedTuple

import jax.numpy as jnp
from jax import Array

from .. import quadrature


class ADFrameParams(NamedTuple):
    r"""AD frame of a charge coupled to one cavity mode.

    Attributes
    ----------
    omega_dressed : Array
        Dressed photon frequency $\Omega$.
    x_scale : Array
        Oscillator length, $x_\Omega$ for linear and $x_{\omega_c}$ for circular polarization.
    xi_g : Array
        Displacement length $\xi_g$ of the frame transformation.
    m_eff : Array
        Effective mass $m_{\mathrm{eff}}$.
    """

    omega_dressed: Array
    x_scale: Array
    xi_g: Array
    m_eff: Array


def ad_frame_params(
    g: Array | float,
    *,
    omega_c: float | Array = 1.0,
    mass: float | Array = 1.0,
    polarization: Literal["linear", "circular"] = "linear",
) -> ADFrameParams:
    r"""Frame parameters $(\Omega, x_{\mathrm{scale}}, \xi_g, m_{\mathrm{eff}})$ of one cavity mode.

    For `polarization="linear"` (Eqs. 2, 3 and S11 of `arXiv:2010.03583`):

    $$
    \Omega = \sqrt{\omega_c^2 + 2 g^2}, \qquad
    x_\Omega = \frac{1}{\sqrt{m\Omega}}, \qquad
    \xi_g = \frac{g x_\Omega}{\Omega}, \qquad
    m_{\mathrm{eff}} = m\left(1 + \frac{2 g^2}{\omega_c^2}\right).
    $$

    For `polarization="circular"` (Eqs. S3, S5 and S29):

    $$
    \Omega = \omega_c\left(1 + \frac{g^2}{\omega_c^2}\right), \qquad
    x_{\omega_c} = \frac{1}{\sqrt{m\omega_c}}, \qquad
    \xi_g = \frac{g x_{\omega_c}}{\Omega}, \qquad
    m_{\mathrm{eff}} = m\left(1 + \frac{g^2}{\omega_c^2}\right).
    $$
    """
    g = jnp.asarray(g)
    ratio = (g / omega_c) ** 2
    if polarization == "linear":
        omega = omega_c * jnp.sqrt(1.0 + 2.0 * ratio)
        m_eff = mass * (1.0 + 2.0 * ratio)
        x_scale = 1.0 / jnp.sqrt(mass * omega)
    elif polarization == "circular":
        omega = omega_c * (1.0 + ratio)
        m_eff = mass * (1.0 + ratio)
        x_scale = jnp.broadcast_to(1.0 / jnp.sqrt(mass * omega_c), omega.shape)
    else:
        raise ValueError(f"Unknown polarization {polarization!r}; expected 'linear' or 'circular'.")
    return ADFrameParams(omega, x_scale, g * x_scale / omega, m_eff)


class MultimodeADParams(NamedTuple):
    r"""AD frame of a charge that moves along one direction and couples to $M$ modes.

    Attributes
    ----------
    omega_dressed : Array
        Dressed frequencies $\Omega_n$ in descending order, of shape `(M,)`.
    orth : Array
        Orthogonal matrix $O_{kn}$ of the dressed modes, of shape `(M, M)`.
    zeta : Array
        Couplings $\zeta_n = \sum_k O_{kn} g_k / \sqrt{m\Omega_n} \ge 0$ of the dressed modes to the momentum.
    xi : Array
        Displacement lengths $\xi_n = \zeta_n / \Omega_n$ of the frame transformation.
    m_eff : Array
        Effective mass $m_{\mathrm{eff}}$.
    """

    omega_dressed: Array
    orth: Array
    zeta: Array
    xi: Array
    m_eff: Array


def multimode_ad_params(omega: Array, g: Array, *, mass: float | Array = 1.0) -> MultimodeADParams:
    r"""Frame parameters of modes with frequencies `omega` and couplings `g` (Eqs. 4–16 of `arXiv:2105.08833`).

    The dressed modes diagonalize the $\hat{A}^2$ term,

    $$
    \omega_k^2 \delta_{kk'} + 2 g_k g_{k'} = \sum_n O_{kn} \Omega_n^2 O_{k'n}, \qquad
    m_{\mathrm{eff}} = m \Bigl(1 + 2 \sum_k \frac{g_k^2}{\omega_k^2}\Bigr).
    $$

    Mode 0 has the highest frequency. For a band of modes it lies above the band and is bound to the charge.
    """
    evals, orth = jnp.linalg.eigh(jnp.diag(omega**2) + 2.0 * jnp.outer(g, g))
    omega_dressed, orth = jnp.sqrt(evals[::-1]), orth[:, ::-1]
    projection = orth.T @ g
    sign = jnp.where(projection < 0.0, -1.0, 1.0)
    zeta = sign * projection / jnp.sqrt(mass * omega_dressed)
    m_eff = mass * (1.0 + 2.0 * jnp.sum((g / omega) ** 2))
    return MultimodeADParams(omega_dressed, orth * sign, zeta, zeta / omega_dressed, m_eff)


def gaussian_convolved_potential(
    V_fn: Callable[[Array], Array], x: Array, sigma_sq: float | Array, *, n_quad: int = 16
) -> Array:
    r"""Potential $V_{\mathrm{eff}}(x) = \langle V(x + \hat{\Xi}) \rangle$ for vacuum noise of variance $\sigma^2$.

    $$
    V_{\mathrm{eff}}(x) = \int \frac{\mathrm{d}z}{\sqrt{2\pi}}\, e^{-z^2 / 2}\, V(x + \sigma z)
    $$

    is evaluated with `n_quad` Gauss–Hermite nodes, exact for polynomials up to the degree $2 n_{\mathrm{quad}} - 1$.
    """
    grid = quadrature.QuadratureGrid.gauss_hermite(n_quad, normalized=True)
    positive = jnp.asarray(sigma_sq) > 0.0  # keeps the derivative at zero variance finite
    scale = jnp.where(positive, jnp.sqrt(2.0 * jnp.where(positive, sigma_sq, 1.0)), 0.0)
    return V_fn(jnp.asarray(x)[..., None] + scale[..., None] * grid.nodes) @ grid.weights


__all__ = [
    "ADFrameParams",
    "MultimodeADParams",
    "ad_frame_params",
    "gaussian_convolved_potential",
    "multimode_ad_params",
]
