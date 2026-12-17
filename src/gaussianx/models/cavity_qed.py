r"""Asymptotically decoupled (AD) cavity QED at arbitrary light--matter coupling.

Implements the nonperturbative asymptotically decoupled (AD) unitary frame
of Ashida, Imamoglu & Demler (PRL 126, 153603 (2021), `arXiv:2010.03583`):

$$
\hat{U} = \exp\!\left(-i \xi_g \frac{\hat{p}}{\hbar} \hat{\pi}\right),
\qquad \hat{\pi} = i(\hat{b}^\dagger - \hat{b}),
\qquad \hat{H}_U = \frac{\hat{p}^2}{2 m_{\mathrm{eff}}}
+ V(x + \xi_g \hat{\pi}) + \hbar\Omega \hat{b}^\dagger \hat{b},
$$

where the Bogoliubov-dressed photon frequency $\Omega$, effective length scale
$\xi_g$, and enhanced mass $m_{\mathrm{eff}}$ asymptotically decouple light and
matter in both the weak-coupling ($g \to 0$) and extremely strong coupling
(ESC, $g \to \infty$) limits.

Provides:
- Single-mode (linear & circular polarization) and multimode AD transformation
  parameters (`ad_frame_params`, `multimode_ad_params`).
- Exact 1D periodic-potential electron-polariton Bloch spectra in both AD and
  Coulomb frames, plus AD-frame and Coulomb-gauge lowest-band Wannier
  tight-binding models (`periodic_cavity_spectrum`, `periodic_ad_tight_binding`,
  `periodic_coulomb_tight_binding`).
- Exact 1D double-well dipole spectra in all three unitarily equivalent frames
  — AD, Power--Zienau--Woolley (PZW), and Coulomb — using a parity-resolved
  exact matter eigenbasis (`double_well_cavity_spectrum`).
- Factorized `BosonGaussian` squeezed-photon variational solver in the AD frame
  (`ad_gaussian_photon_periodic`, `ad_gaussian_photon_double_well`).
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..vqs.gaussian import BosonGaussian


# ---------------------------------------------------------------------------
# Asymptotically decoupled (AD) frame parameters
# ---------------------------------------------------------------------------


class ADFrameParams(NamedTuple):
    r"""Single-mode asymptotically decoupled (AD) frame parameters.

    Attributes:
        omega_dressed: Dressed photon frequency $\Omega$.
        x_scale: Characteristic oscillator length ($x_\Omega$ for linear,
            $x_{\omega_c}$ for circular polarization).
        xi_g: Effective light--matter displacement length $\xi_g$.
        m_eff: Renormalized effective mass $m_{\mathrm{eff}}$.
    """

    omega_dressed: Array
    x_scale: Array
    xi_g: Array
    m_eff: Array


def ad_frame_params(
    g: Array | float,
    *,
    omega_c: float = 1.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    n_particles: int = 1,
    polarization: Literal["linear", "circular"] = "linear",
) -> ADFrameParams:
    r"""Compute single-mode AD-frame parameters $(\Omega, x_{\mathrm{scale}}, \xi_g, m_{\mathrm{eff}})$.

    For `polarization="linear"` (Eqs. 2--5, S12 of `arXiv:2010.03583`):

    $$
    \Omega = \sqrt{\omega_c^2 + 2 N g^2}, \qquad
    x_\Omega = \sqrt{\frac{\hbar}{m\Omega}}, \qquad
    \xi_g = \frac{g x_\Omega}{\Omega}, \qquad
    m_{\mathrm{eff}} = m\left(1 + \frac{2 N g^2}{\omega_c^2}\right).
    $$

    For `polarization="circular"` (Eqs. S2--S7):

    $$
    \Omega = \omega_c\left(1 + \frac{N g^2}{\omega_c^2}\right), \qquad
    x_{\omega_c} = \sqrt{\frac{\hbar}{m\omega_c}}, \qquad
    \xi_g = \frac{g x_{\omega_c}}{\Omega}, \qquad
    m_{\mathrm{eff}} = m\left(1 + \frac{N g^2}{\omega_c^2}\right).
    $$
    """
    g_arr = jnp.asarray(g, dtype=jnp.result_type(jnp.asarray(g), jnp.float64 if jax.config.jax_enable_x64 else jnp.float32))
    wc = jnp.asarray(omega_c, dtype=g_arr.dtype)
    m = jnp.asarray(mass, dtype=g_arr.dtype)
    hb = jnp.asarray(hbar, dtype=g_arr.dtype)
    N = jnp.asarray(n_particles, dtype=g_arr.dtype)

    if polarization == "linear":
        omega_d = jnp.sqrt(wc * wc + 2.0 * N * g_arr * g_arr)
        x_scale = jnp.sqrt(hb / (m * omega_d))
        xi_g = g_arr * x_scale / omega_d
        m_eff = m * (1.0 + 2.0 * N * (g_arr / wc) ** 2)
        return ADFrameParams(omega_dressed=omega_d, x_scale=x_scale, xi_g=xi_g, m_eff=m_eff)
    if polarization == "circular":
        omega_d = wc * (1.0 + N * (g_arr / wc) ** 2)
        x_scale = jnp.sqrt(hb / (m * wc))
        xi_g = g_arr * x_scale / omega_d
        m_eff = m * (1.0 + N * (g_arr / wc) ** 2)
        return ADFrameParams(omega_dressed=omega_d, x_scale=x_scale, xi_g=xi_g, m_eff=m_eff)
    raise ValueError(f"Unknown polarization {polarization!r}; expected 'linear' or 'circular'.")


class MultimodeADParams(NamedTuple):
    r"""Multimode AD-frame normal modes and renormalized inverse-mass tensor (Eqs. S18--S24)."""

    omega_dressed: Array
    orth: Array
    zeta: Array
    xi: Array
    inv_mass_tensor: Array


def multimode_ad_params(
    omega: Array,
    g: Array,
    polarizations: Array,
    *,
    mass: float = 1.0,
    hbar: float = 1.0,
) -> MultimodeADParams:
    r"""Diagonalize the multimode diamagnetic matrix and build $\boldsymbol{\zeta}_\alpha, \boldsymbol{\xi}_\alpha, m_{\mathrm{eff}}^{-1}$.

    Args:
        omega: Bare mode frequencies $\omega_\mu$ of shape `(M,)`.
        g: Mode light--matter couplings $g_\mu$ of shape `(M,)`.
        polarizations: Unit polarization vectors $\boldsymbol{\epsilon}_\mu$ of shape `(M, D)`.
        mass: Bare particle mass $m$.
        hbar: Reduced Planck constant $\hbar$.
    """
    w = jnp.asarray(omega)
    gv = jnp.asarray(g, dtype=w.dtype)
    eps = jnp.asarray(polarizations, dtype=w.dtype)
    dim = eps.shape[-1]

    gram = eps @ eps.T
    M_mat = jnp.diag(w * w) + 2.0 * jnp.outer(gv, gv) * gram
    evals, orth = jnp.linalg.eigh(M_mat)
    omega_d = jnp.sqrt(jnp.maximum(evals, 0.0))
    x_omega = jnp.sqrt(hbar / (mass * omega_d))
    # zeta[alpha, a] = x_{Omega_alpha} * sum_mu eps[mu, a] * g[mu] * orth[mu, alpha]
    zeta = x_omega[:, None] * (orth.T @ (gv[:, None] * eps))
    xi = zeta / omega_d[:, None]
    # Effective kinetic term: p^2/(2m) - sum_alpha (p . zeta_alpha)^2 / (hbar Omega_alpha)
    # = (1/2) p^T inv_mass_tensor p
    inv_m = (1.0 / mass) * jnp.eye(dim, dtype=w.dtype) - (2.0 / hbar) * jnp.einsum(
        "ai,aj,a->ij", zeta, zeta, 1.0 / omega_d
    )
    return MultimodeADParams(
        omega_dressed=omega_d,
        orth=orth,
        zeta=zeta,
        xi=xi,
        inv_mass_tensor=inv_m,
    )


# ---------------------------------------------------------------------------
# Photon Fock quadrature operators
# ---------------------------------------------------------------------------


def photon_operators(n_c: int, *, dtype=None) -> tuple[Array, Array, Array, Array]:
    r"""Return `(b, n_op, x_b, pi_op)` in the truncated Fock basis $|0\rangle, \dots, |n_c\rangle$.

    Uses $\hat{x}_b = \hat{b} + \hat{b}^\dagger$ and $\hat{\pi} = i(\hat{b}^\dagger - \hat{b})$
    (Hermitian, $[\hat{x}_b, \hat{\pi}] = 2i$ in the untruncated limit).
    """
    dim = n_c + 1
    rdtype = jnp.float64 if (dtype is None and jax.config.jax_enable_x64) else (dtype or jnp.float32)
    cdtype = jnp.result_type(rdtype, jnp.complex64)
    if n_c == 0:
        z = jnp.zeros((1, 1), dtype=rdtype)
        zc = jnp.zeros((1, 1), dtype=cdtype)
        return z, z, z, zc
    sq = jnp.sqrt(jnp.arange(1, dim, dtype=rdtype))
    b = jnp.diag(sq, k=1)
    n_op = jnp.diag(jnp.arange(dim, dtype=rdtype))
    x_b = b + b.T
    pi_op = 1j * (b.T - b).astype(cdtype)
    return b, n_op, x_b, pi_op


def photon_pi_trig(alpha: Array | float, n_c: int, *, pad: int = 0) -> tuple[Array, Array]:
    r"""Return exact Hermitian matrices $(\cos(\alpha \hat{\pi}),\, \sin(\alpha \hat{\pi}))$ of shape `(n_c+1, n_c+1)`.

    Uses the real-symmetric diagonalization of $\hat{x}_b = S^\dagger \hat{\pi} S$
    with $S = \mathrm{diag}(i^n)$ to avoid complex eigendecomposition.
    """
    _, _, x_b, _ = photon_operators(n_c + pad)
    evals, evecs = jnp.linalg.eigh(x_b)
    a = jnp.asarray(alpha, dtype=evals.dtype)
    cos_x = (evecs * jnp.cos(a * evals)[None, :]) @ evecs.T
    sin_x = (evecs * jnp.sin(a * evals)[None, :]) @ evecs.T
    dim = n_c + 1
    cos_x = cos_x[:dim, :dim]
    sin_x = sin_x[:dim, :dim]
    # Transform back via S M S^dag where S_n = i^n:
    # cos_x only connects even (m-n) -> i^(m-n) = (-1)^((m-n)/2) (pure real)
    # sin_x only connects odd (m-n) -> i^(m-n) = i * (-1)^((m-n-1)/2) (pure imag)
    idx = jnp.arange(dim, dtype=jnp.int32)
    diff = idx[:, None] - idx[None, :]
    even_sign = jnp.where(((diff // 2) & 1) == 0, 1.0, -1.0).astype(evals.dtype)
    odd_sign = jnp.where((((diff - 1) // 2) & 1) == 0, 1.0, -1.0).astype(evals.dtype)
    cos_m = jnp.where((diff & 1) == 0, even_sign * cos_x, 0.0)
    sin_m = 1j * jnp.where((diff & 1) == 1, odd_sign * sin_x, 0.0)
    return cos_m, sin_m


def _photon_x_powers(
    n_c: int, *, mode: Literal["truncated", "projected"] = "truncated", dtype=None
) -> tuple[Array, Array, Array, Array]:
    """Real-symmetric powers `(x_b, x_b^2, x_b^3, x_b^4)` unitarily equal to `S^dag pi^k S`."""
    pad = 4 if mode == "projected" else 0
    _, _, x_full, _ = photon_operators(n_c + pad, dtype=dtype)
    x2 = x_full @ x_full
    x3 = x2 @ x_full
    x4 = x2 @ x2
    dim = n_c + 1
    return x_full[:dim, :dim], x2[:dim, :dim], x3[:dim, :dim], x4[:dim, :dim]


def photon_pi_powers(
    n_c: int, *, mode: Literal["truncated", "projected"] = "truncated"
) -> tuple[Array, Array, Array, Array]:
    r"""Return $(\hat{\pi}, \hat{\pi}^2, \hat{\pi}^3, \hat{\pi}^4)$ in the $(n_c + 1)$-level Fock basis.

    - `mode="truncated"`: powers of the truncated matrix $\hat{\pi}_{n_c}$.
    - `mode="projected"`: exact Fock projections $P_{n_c} \hat{\pi}^k P_{n_c}$
      obtained by evaluating in $(n_c + 5)$-level space before slicing.
    """
    pad = 4 if mode == "projected" else 0
    _, _, _, pi_full = photon_operators(n_c + pad)
    pi2_full = pi_full @ pi_full
    pi3_full = pi2_full @ pi_full
    pi4_full = pi2_full @ pi2_full
    dim = n_c + 1
    return (
        pi_full[:dim, :dim],
        pi2_full[:dim, :dim],
        pi3_full[:dim, :dim],
        pi4_full[:dim, :dim],
    )


# ---------------------------------------------------------------------------
# 1D Periodic potential electron-polariton model (Figs. 1 & 2)
# ---------------------------------------------------------------------------


def periodic_bloch_bands(
    k: Array | float,
    *,
    v: float = 5.0,
    d: float = 4.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    m_cut: int = 15,
) -> tuple[Array, Array]:
    r"""Solve the 1D Mathieu Bloch Hamiltonian $\hat{p}^2/(2m) + v[1 + \cos(2\pi x/d)]$ at crystal momentum $k$.

    Returns `(evals, evecs)` in the plane-wave basis $|k + m K\rangle$ with
    $m \in \{-m_{\mathrm{cut}}, \dots, m_{\mathrm{cut}}\}$ and $K = 2\pi / d$.
    """
    rdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    K = 2.0 * math.pi / d
    m_idx = jnp.arange(-m_cut, m_cut + 1, dtype=rdtype)
    p_diag = hbar * (jnp.asarray(k, dtype=rdtype) + m_idx * K)
    kin = (p_diag * p_diag) / (2.0 * mass) + v
    n_pw = 2 * m_cut + 1
    off = 0.5 * v * jnp.ones((n_pw - 1,), dtype=rdtype)
    H = jnp.diag(kin) + jnp.diag(off, k=1) + jnp.diag(off, k=-1)
    return jnp.linalg.eigh(H)


def periodic_cavity_spectrum(
    k: Array | float,
    g: Array | float,
    *,
    v: float = 5.0,
    d: float = 4.0,
    omega_c: float = 1.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    m_cut: int = 15,
    n_c: int = 15,
    frame: Literal["ad", "coulomb"] = "ad",
    n_states: int | None = None,
) -> Array:
    r"""Exact electron-polariton eigenvalues at Bloch momentum $k$ and coupling $g$ for $V(x)=v[1+\cos(2\pi x/d)]$.

    Supports both `frame="ad"` (Eq. 5 / Eq. S9) and `frame="coulomb"` (Eq. 2)
    so exact unitary spectral equivalence can be verified directly.
    """
    rdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    params = ad_frame_params(g, omega_c=omega_c, mass=mass, hbar=hbar, polarization="linear")
    K = 2.0 * math.pi / d
    m_idx = jnp.arange(-m_cut, m_cut + 1, dtype=rdtype)
    n_pw = 2 * m_cut + 1
    n_p = n_c + 1
    p_diag = hbar * (jnp.asarray(k, dtype=rdtype) + m_idx * K)

    _, n_op, x_b, _ = photon_operators(n_c, dtype=rdtype)
    eye_m = jnp.eye(n_pw, dtype=rdtype)
    eye_p = jnp.eye(n_p, dtype=rdtype)
    ones_off = jnp.ones((n_pw - 1,), dtype=rdtype)
    cos_m = 0.5 * (jnp.diag(ones_off, k=1) + jnp.diag(ones_off, k=-1))

    if frame == "ad":
        # Both sin(Kx) = i * sin_m_im and sin(alpha * pi) = i * sin_p_im are purely imaginary Hermitian,
        # so -v * sin(Kx) (x) sin(alpha * pi) = +v * sin_m_im (x) sin_p_im is purely REAL symmetric!
        sin_m_im = -0.5 * (jnp.diag(ones_off, k=1) - jnp.diag(ones_off, k=-1))
        kin_diag = (p_diag * p_diag) / (2.0 * params.m_eff) + v
        cos_p, sin_p = photon_pi_trig(K * params.xi_g, n_c)
        H = (
            jnp.kron(jnp.diag(kin_diag), eye_p)
            + v * jnp.kron(cos_m, cos_p.real)
            + v * jnp.kron(sin_m_im, sin_p.imag)
            + hbar * params.omega_dressed * jnp.kron(eye_m, n_op)
        )
    elif frame == "coulomb":
        kin_diag = (p_diag * p_diag) / (2.0 * mass) + v
        g_arr = jnp.asarray(g, dtype=rdtype)
        H = (
            jnp.kron(jnp.diag(kin_diag) + v * cos_m, eye_p)
            - g_arr * params.x_scale * jnp.kron(jnp.diag(p_diag), x_b)
            + hbar * params.omega_dressed * jnp.kron(eye_m, n_op)
        )
    else:
        raise ValueError(f"Unknown frame {frame!r}; expected 'ad' or 'coulomb'.")

    evals = jnp.linalg.eigvalsh(H)
    if n_states is not None:
        return evals[:n_states]
    return evals


class ADTightBindingParams(NamedTuple):
    r"""Renormalized lowest-band Wannier tight-binding parameters in the AD frame (Eqs. 9, S12--S14)."""

    t_g: Array
    mu_g: Array
    t_prime_g: Array
    mu_prime_g: Array
    ad: ADFrameParams


def periodic_ad_tight_binding_params(
    g: Array | float,
    *,
    v: float = 5.0,
    d: float = 4.0,
    omega_c: float = 1.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    m_cut: int = 20,
    n_k: int = 64,
) -> ADTightBindingParams:
    r"""Compute exact Wannier tight-binding parameters $(t_g, \mu_g, t'_g, \mu'_g)$ in the AD frame.

    Uses the exact Bloch identity $v\langle w_j | \cos(Kx) | w_0 \rangle =
    \frac{1}{N_k}\sum_k e^{ikjd} v\langle \psi_k | \cos(Kx) | \psi_k \rangle$.
    """
    rdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    ad = ad_frame_params(g, omega_c=omega_c, mass=mass, hbar=hbar, polarization="linear")
    K = 2.0 * math.pi / d
    k_grid = jnp.linspace(-0.5 * K, 0.5 * K, n_k, endpoint=False, dtype=rdtype)
    n_pw = 2 * m_cut + 1
    ones_off = jnp.ones((n_pw - 1,), dtype=rdtype)
    cos_m = 0.5 * (jnp.diag(ones_off, k=1) + jnp.diag(ones_off, k=-1))

    def _at_k(k_val):
        evals, evecs = periodic_bloch_bands(k_val, v=v, d=d, mass=ad.m_eff, hbar=hbar, m_cut=m_cut)
        psi0 = evecs[:, 0]
        c_k = v * jnp.dot(psi0, cos_m @ psi0)
        return evals[0], c_k

    eps_k, c_k = jax.vmap(_at_k)(k_grid)
    cos_kd = jnp.cos(k_grid * d)
    mu_g = jnp.mean(eps_k)
    t_g = jnp.mean(eps_k * cos_kd)
    mu_prime_g = jnp.mean(c_k)
    t_prime_g = jnp.mean(c_k * cos_kd)
    return ADTightBindingParams(
        t_g=t_g, mu_g=mu_g, t_prime_g=t_prime_g, mu_prime_g=mu_prime_g, ad=ad
    )


def periodic_ad_tight_binding_spectrum(
    k_grid: Array,
    g: Array | float,
    *,
    v: float = 5.0,
    d: float = 4.0,
    omega_c: float = 1.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    m_cut: int = 20,
    n_c: int = 20,
    n_k: int = 64,
) -> Array:
    r"""Lowest polariton band dispersion of the AD-frame tight-binding model $\hat{H}_U^{\mathrm{TB}}$ (Eq. 9)."""
    tb = periodic_ad_tight_binding_params(
        g, v=v, d=d, omega_c=omega_c, mass=mass, hbar=hbar, m_cut=m_cut, n_k=n_k
    )
    K = 2.0 * math.pi / d
    _, n_op, _, _ = photon_operators(n_c)
    cos_p, _ = photon_pi_trig(K * tb.ad.xi_g, n_c)
    eye_p = jnp.eye(n_c + 1, dtype=cos_p.dtype)
    delta_g = cos_p - eye_p
    h_phot = hbar * tb.ad.omega_dressed * n_op.astype(cos_p.dtype)

    def _one_k(k_val):
        ck = jnp.cos(k_val * d)
        H_k = (tb.mu_g + 2.0 * tb.t_g * ck) * eye_p + (tb.mu_prime_g + 2.0 * tb.t_prime_g * ck) * delta_g + h_phot
        return jnp.linalg.eigvalsh(H_k)[0]

    return jax.vmap(_one_k)(jnp.asarray(k_grid))


def periodic_coulomb_tight_binding_spectrum(
    k_grid: Array,
    g: Array | float,
    *,
    v: float = 5.0,
    d: float = 4.0,
    omega_c: float = 1.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    m_cut: int = 20,
    n_k: int = 64,
) -> Array:
    r"""Lowest-band dispersion of the Coulomb-gauge tight-binding model $\hat{H}_{\mathrm{C}}^{\mathrm{TB}}$ (Eq. S18).

    Evaluates $\tilde{\epsilon}_{k,0,\mathrm{C}}^{\mathrm{TB}} = 2\tilde{t}\cos(kd)
    + \tilde{\mu} - \frac{4|\tilde{\lambda}_g|^2}{\Omega}\sin^2(kd)$ using exact
    bare-mass Wannier matrix elements.
    """
    rdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    ad = ad_frame_params(g, omega_c=omega_c, mass=mass, hbar=hbar, polarization="linear")
    K = 2.0 * math.pi / d
    k_bz = jnp.linspace(-0.5 * K, 0.5 * K, n_k, endpoint=False, dtype=rdtype)
    m_idx = jnp.arange(-m_cut, m_cut + 1, dtype=rdtype)

    def _bare_at_k(k_val):
        evals, evecs = periodic_bloch_bands(k_val, v=v, d=d, mass=mass, hbar=hbar, m_cut=m_cut)
        psi0 = evecs[:, 0]
        p_diag = hbar * (k_val + m_idx * K)
        p_exp = jnp.sum((psi0 * psi0) * p_diag)
        return evals[0], p_exp

    eps_k, p_k = jax.vmap(_bare_at_k)(k_bz)
    mu_tilde = jnp.mean(eps_k)
    t_tilde = jnp.mean(eps_k * jnp.cos(k_bz * d))
    # w_{i-1}^* (-i d/dx) w_i = (1/N_k) sum_k e^{-ikd} <psi_k | p | psi_k> = -i * mean(sin(kd) p_k)
    # Note: the Wannier hopping matrix element uses the gauge where w_0 is centered at the potential minimum x=d/2.
    # Because <psi_k | p | psi_k> is gauge-invariant, |lambda_g| = hbar * g * x_Omega * |mean(sin(kd) * p_k)|.
    g_arr = jnp.asarray(g, dtype=rdtype)
    abs_lam = g_arr * ad.x_scale * jnp.abs(jnp.mean(jnp.sin(k_bz * d) * p_k))

    ks = jnp.asarray(k_grid, dtype=rdtype)
    return 2.0 * t_tilde * jnp.cos(ks * d) + mu_tilde - (4.0 * abs_lam * abs_lam / ad.omega_dressed) * (
        jnp.sin(ks * d) ** 2
    )


# ---------------------------------------------------------------------------
# 1D Double-well atomic dipole cavity model (Figs. 3 & S2)
# ---------------------------------------------------------------------------


def _dvr_1d_basis(x_max: float, n_grid: int):
    r"""Colbert--Miller sine-DVR grid on $(-x_{\max}, x_{\max})$ with exact parity symmetry.

    Even `n_grid` gives a symmetric grid $x_{N-1-j} = -x_j$ with exact kinetic
    energy matrix and diagonal position operator $V(x_j)$.
    """
    rdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    L = 2.0 * x_max
    idx = jnp.arange(1, n_grid + 1, dtype=rdtype)
    dx = L / (n_grid + 1)
    x = -x_max + idx * dx
    # Exact sine-DVR second-derivative matrix (-d^2/dx^2) on (0, L):
    # T_ij = (pi/L)^2 * [ (2*(N+1)^2 + 1)/3 - 1/sin^2(pi*i/(N+1)) ] / 2   (i == j)
    #      = (pi/L)^2 * (-1)^(i-j) * [ 1/sin^2(pi*(i-j)/(2*(N+1))) - 1/sin^2(pi*(i+j)/(2*(N+1))) ] / 2
    N1 = float(n_grid + 1)
    scale = (math.pi / L) ** 2 * 0.5
    diff = idx[:, None] - idx[None, :]
    summ = idx[:, None] + idx[None, :]
    safe_diff = jnp.where(diff == 0.0, 1.0, diff)
    s_diff = jnp.sin(math.pi * safe_diff / (2.0 * N1))
    s_sum = jnp.sin(math.pi * summ / (2.0 * N1))
    parity_sign = jnp.where((jnp.round(diff).astype(jnp.int32) & 1) == 0, 1.0, -1.0)
    off = scale * parity_sign * (1.0 / (s_diff * s_diff) - 1.0 / (s_sum * s_sum))
    diag = scale * ((2.0 * N1 * N1 + 1.0) / 3.0 - 1.0 / (jnp.sin(math.pi * idx / N1) ** 2))
    minus_d2 = jnp.where(diff == 0.0, diag, off)

    # First-derivative matrix (-i d/dx) in sine basis:
    # <phi_a | d/dx | phi_b> = (2/L) * (2 a b / (a^2 - b^2)) when a+b odd, else 0;
    # transform to DVR via orthogonal sine transform S_{j, a} = sqrt(2/(N+1)) sin(pi j a / (N+1)).
    a_idx = jnp.arange(1, n_grid + 1, dtype=rdtype)
    S = math.sqrt(2.0 / N1) * jnp.sin(math.pi * jnp.outer(idx, a_idx) / N1)
    ab_sum = a_idx[:, None] + a_idx[None, :]
    odd = (jnp.round(ab_sum).astype(jnp.int32) & 1) == 1
    denom = jnp.where(odd, a_idx[:, None] ** 2 - a_idx[None, :] ** 2, 1.0)
    d1_sine = jnp.where(odd, (4.0 / L) * (a_idx[:, None] * a_idx[None, :]) / denom, 0.0)
    # Note: int_0^L sin(a pi y/L) d/dy sin(b pi y/L) dy = (2/L) * (-2ab/(a^2-b^2)) * (L/2) = -2ab/(a^2-b^2) * 2/L?
    # Let's check: d/dy sin(b pi y/L) = (b pi/L) cos(b pi y/L).
    # (2/L) int_0^L sin(a pi y/L) (b pi/L) cos(b pi y/L) dy
    # = (2b/L) * [ 2a / (a^2 - b^2) ] when a+b odd = (4ab / (L*(a^2-b^2))).
    # Check sign for a=1, b=2: sin(pi y/L) * 2pi/L cos(2pi y/L). Near y=0 positive, near y=L/2 negative, integral is NEGATIVE!
    # Indeed 4*1*2 / (1 - 4) = -8/3 < 0! Exact!
    d1_dvr = S @ d1_sine @ S.T
    p_op = -1j * d1_dvr
    return x, minus_d2, p_op


def double_well_matter_eigenbasis(
    *,
    lam: float,
    mu: float,
    mass: float = 1.0,
    hbar: float = 1.0,
    quad_shift: float = 0.0,
    n_m: int = 24,
    n_grid: int = 240,
    x_max: float | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    r"""Solve the 1D double-well matter Hamiltonian on a parity-exact sine-DVR grid.

    Solves $h_m = \frac{\hat{p}^2}{2 m} + (-\frac{\lambda}{2} + \text{quad\_shift}) x^2
    + \frac{\mu}{4} x^4$ and returns `(evals, parities, X1, X2, X3, X4, P1)` in the
    lowest `n_m` exact matter eigenstates (with exact $\pm 1$ parity labels).
    """
    if x_max is None:
        x0 = math.sqrt(max(lam, 1.0) / max(mu, 1e-6))
        # Tight enough for deep wells (e.g. lam=50, mu=95, x0=0.725 -> x_max=2.4)
        # while wide enough for shallow wells (lam=3, mu=3.85, x0=0.883 -> x_max=4.2).
        x_max = max(2.8 * x0, 2.2) if lam >= 20.0 else max(3.5 * x0, 4.2)
    x, minus_d2, p_dvr = _dvr_1d_basis(x_max, n_grid)
    V = (-0.5 * lam + quad_shift) * (x * x) + 0.25 * mu * (x**4)
    H_m = (hbar * hbar / (2.0 * mass)) * minus_d2 + jnp.diag(V)

    # Split H_m into exact even/odd parity blocks via symmetric reflection R: x_j -> -x_j
    half = n_grid // 2
    # Construct orthonormal even/odd basis on the left half j=0..half-1 and mirrored right half
    H_ll = H_m[:half, :half]
    H_lr = H_m[:half, ::-1][:, :half]
    H_even = H_ll + H_lr
    H_odd = H_ll - H_lr
    ev_e, vec_e = jnp.linalg.eigh(H_even)
    ev_o, vec_o = jnp.linalg.eigh(H_odd)

    inv_rt2 = 1.0 / math.sqrt(2.0)
    full_e = inv_rt2 * jnp.concatenate([vec_e, vec_e[::-1, :]], axis=0)
    full_o = inv_rt2 * jnp.concatenate([vec_o, -vec_o[::-1, :]], axis=0)

    all_ev = jnp.concatenate([ev_e, ev_o])
    all_vec = jnp.concatenate([full_e, full_o], axis=1)
    all_par = jnp.concatenate(
        [jnp.zeros((half,), dtype=jnp.int32), jnp.ones((half,), dtype=jnp.int32)]
    )
    order = jnp.argsort(all_ev)[:n_m]
    evals = all_ev[order]
    U = all_vec[:, order]
    parities = all_par[order]

    X1 = U.T @ (x[:, None] * U)
    X2 = U.T @ ((x * x)[:, None] * U)
    X3 = U.T @ ((x**3)[:, None] * U)
    X4 = U.T @ ((x**4)[:, None] * U)
    P1 = hbar * (U.T.astype(p_dvr.dtype) @ (p_dvr @ U.astype(p_dvr.dtype)))
    return evals, parities, X1, X2, X3, X4, P1


def double_well_cavity_spectrum(
    g: Array | float,
    *,
    lam: float,
    mu: float,
    omega_c: float = 1.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    n_m: int = 24,
    n_c: int = 100,
    frame: Literal["ad", "pzw", "coulomb"] = "ad",
    n_states: int = 8,
    n_grid: int = 240,
    x_max: float | None = None,
    photon_power: Literal["truncated", "projected"] = "truncated",
) -> Array:
    r"""Low-energy spectrum of a double-well dipole $V(x) = -\frac{\lambda}{2} x^2 + \frac{\mu}{4} x^4$ coupled to a cavity.

    Exploits exact $\mathbb{Z}_2$ light--matter parity $(x, p, \hat{b}) \to (-x, -p, -\hat{b})$
    to block-diagonalize the Hilbert space into even and odd parity sectors.
    Supports `frame="ad"` (Eq. 5 / S19), `frame="pzw"` (Eq. S20), and
    `frame="coulomb"` (Eq. 2).
    """
    rdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    g_val = float(g)
    ad = ad_frame_params(g_val, omega_c=omega_c, mass=mass, hbar=hbar, polarization="linear")

    # Apply diagonal photon gauge rotation S = diag(i^n) which commutes with n_op and parity:
    # S^dag pi S = x_b (real symmetric) and S^dag x_b S = -i(b^dag - b), rendering all three
    # frames (AD, PZW, Coulomb) 100% real symmetric float64 matrices!
    if frame == "ad":
        ev_m, par_m, X1, X2, X3, _, _ = double_well_matter_eigenbasis(
            lam=lam,
            mu=mu,
            mass=float(ad.m_eff),
            hbar=hbar,
            quad_shift=0.0,
            n_m=n_m,
            n_grid=n_grid,
            x_max=x_max,
        )
        _, n_op, _, _ = photon_operators(n_c, dtype=rdtype)
        xb1, xb2, xb3, xb4 = _photon_x_powers(n_c, mode=photon_power, dtype=rdtype)
        xi = float(ad.xi_g)
        omega_ph = float(ad.omega_dressed)
        m_terms = [
            jnp.diag(ev_m),
            jnp.eye(n_m, dtype=rdtype),
            (-lam * xi) * X1 + (mu * xi) * X3,
            jnp.eye(n_m, dtype=rdtype),
            (1.5 * mu * xi * xi) * X2,
            (mu * (xi**3)) * X1,
            jnp.eye(n_m, dtype=rdtype),
        ]
        p_terms = [
            jnp.eye(n_c + 1, dtype=rdtype),
            (hbar * omega_ph) * n_op,
            xb1,
            (-0.5 * lam * xi * xi) * xb2,
            xb2,
            xb3,
            (0.25 * mu * (xi**4)) * xb4,
        ]
    elif frame == "pzw":
        ev_m, par_m, X1, _, _, _, _ = double_well_matter_eigenbasis(
            lam=lam,
            mu=mu,
            mass=mass,
            hbar=hbar,
            quad_shift=mass * g_val * g_val,
            n_m=n_m,
            n_grid=n_grid,
            x_max=x_max,
        )
        _, n_op, x_b, _ = photon_operators(n_c, dtype=rdtype)
        coup = g_val * math.sqrt(mass * hbar * omega_c)
        m_terms = [
            jnp.diag(ev_m),
            jnp.eye(n_m, dtype=rdtype),
            coup * X1,
        ]
        p_terms = [
            jnp.eye(n_c + 1, dtype=rdtype),
            (hbar * omega_c) * n_op,
            x_b,
        ]
    elif frame == "coulomb":
        ev_m, par_m, _, _, _, _, P1 = double_well_matter_eigenbasis(
            lam=lam,
            mu=mu,
            mass=mass,
            hbar=hbar,
            quad_shift=0.0,
            n_m=n_m,
            n_grid=n_grid,
            x_max=x_max,
        )
        b_op, n_op, _, _ = photon_operators(n_c, dtype=rdtype)
        # P1 = -i * d1_mat (purely imaginary Hermitian), S^dag x_b S = -i * (b^dag - b)
        # => -g x_scale * P1 (x) (S^dag x_b S) = +g x_scale * (-P1.imag) (x) (b^dag - b) (pure real!)
        m_terms = [
            jnp.diag(ev_m),
            jnp.eye(n_m, dtype=rdtype),
            (-g_val * float(ad.x_scale)) * P1.imag,
        ]
        p_terms = [
            jnp.eye(n_c + 1, dtype=rdtype),
            (hbar * float(ad.omega_dressed)) * n_op,
            b_op.T - b_op,
        ]
    else:
        raise ValueError(f"Unknown frame {frame!r}; expected 'ad', 'pzw', or 'coulomb'.")

    # Parity-resolved block diagonalization: total parity = (par_m + n_photon) % 2
    p_par = jnp.arange(n_c + 1, dtype=jnp.int32) & 1
    m_even = jnp.where(par_m == 0)[0]
    m_odd = jnp.where(par_m == 1)[0]
    p_even = jnp.where(p_par == 0)[0]
    p_odd = jnp.where(p_par == 1)[0]

    def _assemble_sector(m_a, p_a, m_b, p_b):
        na = int(m_a.shape[0] * p_a.shape[0])
        nb = int(m_b.shape[0] * p_b.shape[0])
        H_aa = jnp.zeros((na, na), dtype=rdtype)
        H_ab = jnp.zeros((na, nb), dtype=rdtype)
        H_bb = jnp.zeros((nb, nb), dtype=rdtype)
        for M, P in zip(m_terms, p_terms, strict=True):
            if na > 0:
                H_aa = H_aa + jnp.kron(M[jnp.ix_(m_a, m_a)], P[jnp.ix_(p_a, p_a)])
            if nb > 0:
                H_bb = H_bb + jnp.kron(M[jnp.ix_(m_b, m_b)], P[jnp.ix_(p_b, p_b)])
            if na > 0 and nb > 0:
                H_ab = H_ab + jnp.kron(M[jnp.ix_(m_a, m_b)], P[jnp.ix_(p_a, p_b)])
        if na == 0:
            return H_bb
        if nb == 0:
            return H_aa
        return jnp.block([[H_aa, H_ab], [H_ab.T, H_bb]])

    H_sec_even = _assemble_sector(m_even, p_even, m_odd, p_odd)
    H_sec_odd = _assemble_sector(m_even, p_odd, m_odd, p_even)

    ev_even = jnp.linalg.eigvalsh(H_sec_even) if H_sec_even.shape[0] > 0 else jnp.empty((0,), dtype=rdtype)
    ev_odd = jnp.linalg.eigvalsh(H_sec_odd) if H_sec_odd.shape[0] > 0 else jnp.empty((0,), dtype=rdtype)
    evals = jnp.sort(jnp.concatenate([ev_even, ev_odd]))
    return evals[:n_states]


# ---------------------------------------------------------------------------
# Factorized BosonGaussian variational solver in the AD frame
# ---------------------------------------------------------------------------


class ADGaussianResult(NamedTuple):
    r"""Result of optimizing the factorized AD-frame ansatz $|\psi_U\rangle \otimes |\Psi_b(0, \Gamma_b)\rangle$."""

    energy: Array
    photon_state: BosonGaussian
    squeezing_r: Array
    mean_photon_number: Array
    ad: ADFrameParams


def ad_gaussian_photon_periodic(
    g: Array | float,
    *,
    k: float = 0.0,
    v: float = 5.0,
    d: float = 4.0,
    omega_c: float = 1.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    m_cut: int = 20,
    n_iters: int = 30,
) -> ADGaussianResult:
    r"""Self-consistent Gaussian-photon variational ground state in the AD frame for $V(x)=v[1+\cos(Kx)]$.

    Optimizes $|\Psi_U\rangle = |\psi_{k, U}\rangle \otimes |\Psi_b(0, \Gamma_b(r))\rangle$
    where $|\Psi_b\rangle$ is a `gaussianx.vqs.BosonGaussian` squeezed vacuum
    with $\Gamma_b = \mathrm{diag}(e^{2r}, e^{-2r})$ so $\langle \hat{\pi}^2 \rangle = e^{-2r}$,
    $\langle \cos(K\xi_g \hat{\pi}) \rangle = \exp(-\tfrac{1}{2} K^2 \xi_g^2 e^{-2r})$,
    and $\langle \hat{b}^\dagger \hat{b} \rangle = \sinh^2 r$.
    """
    rdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    ad = ad_frame_params(g, omega_c=omega_c, mass=mass, hbar=hbar, polarization="linear")
    K = 2.0 * math.pi / d
    alpha2 = (K * float(ad.xi_g)) ** 2
    n_pw = 2 * m_cut + 1
    ones_off = jnp.ones((n_pw - 1,), dtype=rdtype)
    cos_m = 0.5 * (jnp.diag(ones_off, k=1) + jnp.diag(ones_off, k=-1))
    m_idx = jnp.arange(-m_cut, m_cut + 1, dtype=rdtype)
    p_diag = hbar * (k + m_idx * K)
    kin = (p_diag * p_diag) / (2.0 * float(ad.m_eff)) + v

    # Self-consistent minimization over squeezing variance s = exp(-2r) = <pi^2> > 0
    s_var = 1.0
    for _ in range(n_iters):
        dw_factor = math.exp(-0.5 * alpha2 * s_var)
        H_m = jnp.diag(kin) + (v * dw_factor) * cos_m
        _, evecs = jnp.linalg.eigh(H_m)
        psi0 = evecs[:, 0]
        c_exp = float(v * jnp.dot(psi0, cos_m @ psi0))  # negative near potential minimum
        # Minimize E(s) = (hbar*Omega/4)*(s + 1/s - 2) + c_exp * exp(-0.5 * alpha2 * s)
        # Stationarity: (hbar*Omega/4)*(1 - 1/s^2) - 0.5 * alpha2 * c_exp * exp(-0.5*alpha2*s) = 0
        # => 1/s^2 = 1 - (2 * alpha2 * c_exp / (hbar * Omega)) * exp(-0.5 * alpha2 * s)
        # Note c_exp < 0, so RHS > 1 and s < 1 (pi-quadrature squeezed to reduce potential broadening!).
        rhs = 1.0 - (2.0 * alpha2 * c_exp / (hbar * float(ad.omega_dressed))) * math.exp(
            -0.5 * alpha2 * s_var
        )
        s_var = 1.0 / math.sqrt(max(rhs, 1e-12))

    dw_factor = math.exp(-0.5 * alpha2 * s_var)
    H_m = jnp.diag(kin) + (v * dw_factor) * cos_m
    e_m = float(jnp.linalg.eigvalsh(H_m)[0])
    r = -0.5 * math.log(s_var)
    n_ph = math.sinh(r) ** 2
    # BosonGaussian convention: Gamma_b = diag(Var(X), Var(P)) with X = (b+b^dag)/sqrt(2), P = i(b^dag-b)/sqrt(2)
    # so Var(X) = 1/s_var = exp(2r), Var(P) = s_var = exp(-2r), det(Gamma_b) = 1.
    photon_state = BosonGaussian(
        Delta_R=jnp.zeros((2,), dtype=rdtype),
        Gamma_b=jnp.diag(jnp.asarray([1.0 / s_var, s_var], dtype=rdtype)),
    )
    e_tot = e_m + hbar * float(ad.omega_dressed) * n_ph
    return ADGaussianResult(
        energy=jnp.asarray(e_tot, dtype=rdtype),
        photon_state=photon_state,
        squeezing_r=jnp.asarray(r, dtype=rdtype),
        mean_photon_number=jnp.asarray(n_ph, dtype=rdtype),
        ad=ad,
    )


__all__ = [
    "ADFrameParams",
    "ADGaussianResult",
    "ADTightBindingParams",
    "MultimodeADParams",
    "ad_frame_params",
    "ad_gaussian_photon_periodic",
    "double_well_cavity_spectrum",
    "double_well_matter_eigenbasis",
    "multimode_ad_params",
    "periodic_ad_tight_binding_params",
    "periodic_ad_tight_binding_spectrum",
    "periodic_bloch_bands",
    "periodic_cavity_spectrum",
    "periodic_coulomb_tight_binding_spectrum",
    "photon_operators",
    "photon_pi_powers",
    "photon_pi_trig",
]
