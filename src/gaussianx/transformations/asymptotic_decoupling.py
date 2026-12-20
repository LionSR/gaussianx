r"""Asymptotically decoupled (AD) light–matter frame parameters and vacuum-dressed potentials.

Layer-1 transformation utilities shared across cavity QED (`arXiv:2010.03583`),
multimode waveguide QED (`arXiv:2105.08833`), and cavity Kondo (`arXiv:2404.14148`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, NamedTuple

import jax.numpy as jnp
from jax import Array

from .. import quadrature


class ADFrameParams(NamedTuple):
    r"""Single-mode asymptotically decoupled (AD) frame parameters.

    Attributes
    ----------
    omega_dressed : Array
        Dressed photon frequency $\Omega$.
    x_scale : Array
        Oscillator length ($x_\Omega$ for linear, $x_{\omega_c}$ for circular polarization).
    xi_g : Array
        Asymptotically decoupling displacement length $\xi_g$.
    m_eff : Array
        Diamagnetically renormalized effective mass $m_{\mathrm{eff}}$.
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
    hbar: float | Array = 1.0,
    n_particles: int | float | Array = 1,
    polarization: Literal["linear", "circular"] = "linear",
) -> ADFrameParams:
    r"""Frame parameters $(\Omega, x_{\mathrm{scale}}, \xi_g, m_{\mathrm{eff}})$ of one cavity mode.

    For `polarization="linear"` (Eqs. 2, 3, and S11 of `arXiv:2010.03583`):

    $$
    \Omega = \sqrt{\omega_c^2 + 2 N g^2}, \qquad
    x_\Omega = \sqrt{\frac{\hbar}{m\Omega}}, \qquad
    \xi_g = \frac{g x_\Omega}{\Omega}, \qquad
    m_{\mathrm{eff}} = m\left(1 + \frac{2 N g^2}{\omega_c^2}\right).
    $$

    For `polarization="circular"` (Eqs. S3, S5, and S29):

    $$
    \Omega = \omega_c\left(1 + \frac{N g^2}{\omega_c^2}\right), \qquad
    x_{\omega_c} = \sqrt{\frac{\hbar}{m\omega_c}}, \qquad
    \xi_g = \frac{g x_{\omega_c}}{\Omega}, \qquad
    m_{\mathrm{eff}} = m\left(1 + \frac{N g^2}{\omega_c^2}\right).
    $$
    """
    dtype = jnp.result_type(g, omega_c, mass, hbar, n_particles, 0.0)
    g_a = jnp.asarray(g, dtype=dtype)
    wc = jnp.asarray(omega_c, dtype=dtype)
    m = jnp.asarray(mass, dtype=dtype)
    hb = jnp.asarray(hbar, dtype=dtype)
    n_p = jnp.asarray(n_particles, dtype=dtype)

    ratio = n_p * (g_a / wc) ** 2
    if polarization == "linear":
        omega = wc * jnp.sqrt(1.0 + 2.0 * ratio)
        m_eff = m * (1.0 + 2.0 * ratio)
        x_scale = jnp.sqrt(hb / (m * omega))
    elif polarization == "circular":
        omega = wc * (1.0 + ratio)
        m_eff = m * (1.0 + ratio)
        x_scale = jnp.broadcast_to(jnp.sqrt(hb / (m * wc)), omega.shape)
    else:
        raise ValueError(
            f"Unknown polarization {polarization!r}; expected 'linear' or 'circular'."
        )
    return ADFrameParams(omega, x_scale, g_a * x_scale / omega, m_eff)


class MultimodeADParams(NamedTuple):
    r"""Normal modes and inverse mass tensor of the multimode AD frame (`2010.03583` Eqs. S36–S42, `2105.08833` App. A)."""

    omega_dressed: Array
    orth: Array
    zeta: Array
    xi: Array
    inv_mass_tensor: Array


def multimode_ad_params(
    omega: Array,
    g: Array,
    polarizations: Array | None = None,
    *,
    mass: float | Array = 1.0,
    hbar: float | Array = 1.0,
    descending: bool = False,
    fix_sign: bool = False,
) -> MultimodeADParams:
    r"""Diagonalize the multimode diamagnetic quadratic form $K = \mathrm{diag}(\omega^2) + 2 G G^{\mathsf{T}}$.

    The effective kinetic term is $\frac{1}{2} \mathbf{p}^{\mathsf{T}} M^{-1} \mathbf{p}$ with
    $M^{-1} = \mathbf{I} / m - \frac{2}{\hbar} \sum_\alpha \boldsymbol{\zeta}_\alpha
    \boldsymbol{\zeta}_\alpha^{\mathsf{T}} / \Omega_\alpha$ and
    $\boldsymbol{\xi}_\alpha = \boldsymbol{\zeta}_\alpha / \Omega_\alpha$.

    Parameters
    ----------
    omega : Array
        Bare mode frequencies $\omega_\mu$ of shape `(M,)`.
    g : Array
        Mode couplings $g_\mu$ of shape `(M,)`.
    polarizations : Array or None, optional
        Unit polarization vectors $\boldsymbol{\epsilon}_\mu$ of shape `(M, D)`.
        Defaults to 1D scalar polarization `ones((M, 1))`.
    mass : float or Array, optional
        Bare particle mass $m$.
    hbar : float or Array, optional
        Reduced Planck constant $\hbar$.
    descending : bool, optional
        Sort normal modes in descending frequency order (default `False`, ascending).
    fix_sign : bool, optional
        Fix column signs of `orth` so the first projection component $(O^{\mathsf{T}} G)_{\alpha, 0} \ge 0$.
    """
    dtype = jnp.result_type(
        omega, g, mass, hbar, 0.0 if polarizations is None else polarizations, 0.0
    )
    w = jnp.asarray(omega, dtype=dtype)
    g_a = jnp.asarray(g, dtype=dtype)
    m = jnp.asarray(mass, dtype=dtype)
    hb = jnp.asarray(hbar, dtype=dtype)
    if polarizations is None:
        pol = jnp.ones((w.shape[0], 1), dtype=dtype)
    else:
        pol = jnp.asarray(polarizations, dtype=dtype)
        if pol.ndim == 1:
            pol = pol[:, None]

    weighted = g_a[:, None] * pol
    K = jnp.diag(w * w) + 2.0 * (weighted @ weighted.T)
    evals, orth = jnp.linalg.eigh(0.5 * (K + K.T))
    if descending:
        evals = evals[::-1]
        orth = orth[:, ::-1]
    if fix_sign:
        proj0 = orth.T @ weighted[:, 0]
        signs = jnp.where(proj0 < 0.0, -1.0, 1.0)
        orth = orth * signs[None, :]

    omega_d = jnp.sqrt(jnp.maximum(evals, jnp.asarray(1e-30, dtype=dtype)))
    zeta = jnp.sqrt(hb / (m * omega_d))[:, None] * (orth.T @ weighted)
    inv_mass = jnp.eye(weighted.shape[-1], dtype=dtype) / m - (2.0 / hb) * jnp.einsum(
        "ai,aj,a->ij", zeta, zeta, 1.0 / omega_d
    )
    return MultimodeADParams(omega_d, orth, zeta, zeta / omega_d[:, None], inv_mass)


def gaussian_convolved_potential(
    V_fn: Callable[[Array], Array],
    x: Array,
    sigma_sq: float | Array,
    *,
    n_quad: int = 16,
) -> Array:
    r"""Vacuum-dressed effective potential $V_{\mathrm{eff}}(x) = \langle 0 | V(x + \hat{\Xi}) | 0 \rangle$ via Gauss–Hermite quadrature.

    Evaluates

    $$
    V_{\mathrm{eff}}(x)
      = \int_{-\infty}^{\infty} \frac{\mathrm{d}z}{\sqrt{2\pi}}\, e^{-z^2 / 2}\, V(x + \sigma z)
      = \sum_{j=1}^{n_{\mathrm{quad}}} w_j^{\mathrm{GH}}\, V\!\left(x + \sqrt{2 \sigma^2}\, u_j^{\mathrm{GH}}\right),
    $$

    using `gaussianx.quadrature.QuadratureGrid.gauss_hermite(n_quad, normalized=True)`.
    Exact to machine precision for all polynomials of degree $\le 2 n_{\mathrm{quad}} - 1$.
    """
    gh = quadrature.QuadratureGrid.gauss_hermite(int(n_quad), normalized=True)
    x_arr = jnp.asarray(x)
    dtype = jnp.result_type(x_arr, sigma_sq, 0.0)
    x_arr = x_arr.astype(dtype)
    var = jnp.asarray(sigma_sq, dtype=dtype)
    nodes = jnp.asarray(gh.nodes, dtype=dtype)
    weights = jnp.asarray(gh.weights, dtype=dtype)

    pos = var > 0.0
    safe_var = jnp.where(pos, var, jnp.ones_like(var))
    scale = jnp.where(pos, jnp.sqrt(2.0 * safe_var), jnp.zeros_like(var))
    shifted = x_arr[..., None] + scale[..., None] * nodes
    return jnp.sum(V_fn(shifted) * weights, axis=-1)


__all__ = [
    "ADFrameParams",
    "MultimodeADParams",
    "ad_frame_params",
    "gaussian_convolved_potential",
    "multimode_ad_params",
]
