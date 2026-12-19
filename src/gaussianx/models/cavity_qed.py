r"""Asymptotically decoupled (AD) cavity QED at arbitrary light--matter coupling.

Ashida, Imamoglu & Demler (PRL 126, 153603 (2021), `arXiv:2010.03583`) remove the
minimal coupling of a charge to one cavity mode with the unitary transformation

$$
\hat{U} = \exp\!\left(-i \xi_g \frac{\hat{p}}{\hbar} \hat{\pi}\right),
\qquad \hat{\pi} = i(\hat{b}^\dagger - \hat{b}),
\qquad \hat{H}_U = \frac{\hat{p}^2}{2 m_{\mathrm{eff}}}
+ V(x + \xi_g \hat{\pi}) + \hbar\Omega \hat{b}^\dagger \hat{b}.
$$

The dressed photon frequency $\Omega$, the length $\xi_g$ and the mass
$m_{\mathrm{eff}}$ depend on the coupling $g$. Light and matter decouple for
$g \to 0$ and for $g \to \infty$.

The module provides

- the single-mode and multimode frame parameters (`ad_frame_params`,
  `multimode_ad_params`),
- the spectrum of one electron in a cosine lattice in the AD frame and in the
  Coulomb gauge, with the lowest-band tight-binding models of both frames
  (`periodic_cavity_spectrum`, `periodic_ad_tight_binding_spectrum`,
  `periodic_coulomb_tight_binding_spectrum`),
- the spectrum of a double-well dipole in the AD, Power--Zienau--Woolley (PZW)
  and Coulomb frames (`double_well_cavity_spectrum`),
- a product ansatz of a Bloch state and a squeezed photon vacuum in the AD frame
  (`ad_gaussian_photon_periodic`).

All spectra are traceable in the coupling `g`, so a sweep compiles once under
`jax.jit(jax.vmap(...))`. Cutoffs are static arguments.
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import fock
from ..operator.terms import OperatorSum, product_word
from ..vqs.gaussian import BosonGaussian


class ADFrameParams(NamedTuple):
    r"""Single-mode AD-frame parameters.

    Attributes:
        omega_dressed: Dressed photon frequency $\Omega$.
        x_scale: Oscillator length ($x_\Omega$ for linear, $x_{\omega_c}$ for
            circular polarization).
        xi_g: Displacement length $\xi_g$.
        m_eff: Effective mass $m_{\mathrm{eff}}$.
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
    r"""Frame parameters $(\Omega, x_{\mathrm{scale}}, \xi_g, m_{\mathrm{eff}})$ of one cavity mode.

    For `polarization="linear"` (Eqs. 2, 3 and S11 of `arXiv:2010.03583`)

    $$
    \Omega = \sqrt{\omega_c^2 + 2 N g^2}, \qquad
    x_\Omega = \sqrt{\frac{\hbar}{m\Omega}}, \qquad
    \xi_g = \frac{g x_\Omega}{\Omega}, \qquad
    m_{\mathrm{eff}} = m\left(1 + \frac{2 N g^2}{\omega_c^2}\right).
    $$

    For `polarization="circular"` (Eqs. S3, S5 and S29)

    $$
    \Omega = \omega_c\left(1 + \frac{N g^2}{\omega_c^2}\right), \qquad
    x_{\omega_c} = \sqrt{\frac{\hbar}{m\omega_c}}, \qquad
    \xi_g = \frac{g x_{\omega_c}}{\Omega}, \qquad
    m_{\mathrm{eff}} = m\left(1 + \frac{N g^2}{\omega_c^2}\right).
    $$
    """
    g = jnp.asarray(g, dtype=float)
    ratio = n_particles * (g / omega_c) ** 2
    if polarization == "linear":
        omega = omega_c * jnp.sqrt(1.0 + 2.0 * ratio)
        m_eff = mass * (1.0 + 2.0 * ratio)
        x_scale = jnp.sqrt(hbar / (mass * omega))
    elif polarization == "circular":
        omega = omega_c * (1.0 + ratio)
        m_eff = mass * (1.0 + ratio)
        x_scale = jnp.full_like(g, math.sqrt(hbar / (mass * omega_c)))
    else:
        raise ValueError(f"Unknown polarization {polarization!r}; expected 'linear' or 'circular'.")
    return ADFrameParams(omega, x_scale, g * x_scale / omega, m_eff)


class MultimodeADParams(NamedTuple):
    r"""Normal modes and inverse mass tensor of the multimode AD frame (Eqs. S36--S42)."""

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
    r"""Diagonalize the photon quadratic form of Eq. (S36) and build $\boldsymbol{\zeta}_\alpha$ and $\boldsymbol{\xi}_\alpha$.

    The kinetic term of Eq. (S42) is
    $\tfrac{1}{2}\mathbf{p}^{T} M^{-1} \mathbf{p}$ with
    $M^{-1} = \mathbb{1}/m - 2\sum_\alpha \boldsymbol{\zeta}_\alpha
    \boldsymbol{\zeta}_\alpha^{T}/(\hbar\Omega_\alpha)$.

    Args:
        omega: Bare mode frequencies $\omega_\mu$ of shape `(M,)`.
        g: Mode couplings $g_\mu$ of shape `(M,)`.
        polarizations: Unit polarization vectors $\boldsymbol{\epsilon}_\mu$ of shape `(M, D)`.
        mass: Bare particle mass $m$.
        hbar: Reduced Planck constant $\hbar$.
    """
    w = jnp.asarray(omega, dtype=float)
    weighted = jnp.asarray(g, dtype=float)[:, None] * jnp.asarray(polarizations, dtype=float)
    evals, orth = jnp.linalg.eigh(jnp.diag(w * w) + 2.0 * weighted @ weighted.T)
    omega_d = jnp.sqrt(evals)
    zeta = jnp.sqrt(hbar / (mass * omega_d))[:, None] * (orth.T @ weighted)
    inv_mass = jnp.eye(weighted.shape[-1]) / mass - (2.0 / hbar) * jnp.einsum(
        "ai,aj,a->ij", zeta, zeta, 1.0 / omega_d
    )
    return MultimodeADParams(omega_d, orth, zeta, zeta / omega_d[:, None], inv_mass)


def _ladder(n_c: int) -> Array:
    r"""Real annihilation operator $\hat{b}$ on the Fock states $|0\rangle, \dots, |n_c\rangle$."""
    return fock.BosonFock(1, n_c + 1).single_mode_ops(dtype=float)[0]


def photon_displacement(alpha: Array | float, n_c: int) -> Array:
    r"""Real orthogonal matrix $R = \exp[\alpha(\hat{b}^\dagger - \hat{b})]$ of the truncated ladder operator.

    With $\hat{\pi} = i(\hat{b}^\dagger - \hat{b})$ it gives
    $\cos(\alpha\hat{\pi}) = (R + R^{T})/2$ and
    $\sin(\alpha\hat{\pi}) = i(R - R^{T})/2$.
    """
    p = fock.BosonFock(1, n_c + 1).single_mode_ops()[3]
    return fock.expm_herm(p, -1j * alpha).real


# ---------------------------------------------------------------------------
# Electron in a cosine lattice (Figs. 1 and 2)
# ---------------------------------------------------------------------------


def _plane_waves(k: Array | float, d: float, m_cut: int, hbar: float) -> tuple[Array, Array, Array]:
    r"""Momenta $\hbar(k + mK)$ and the matrices of $\cos Kx$ and $-i\sin Kx$ for $|m| \le m_{\mathrm{cut}}$."""
    p = hbar * (k + (2.0 * math.pi / d) * jnp.arange(-m_cut, m_cut + 1))
    up, down = jnp.eye(p.size, k=1), jnp.eye(p.size, k=-1)
    return p, 0.5 * (up + down), 0.5 * (up - down)


def periodic_bloch_bands(
    k: Array | float,
    *,
    v: float = 5.0,
    d: float = 4.0,
    mass: Array | float = 1.0,
    hbar: float = 1.0,
    m_cut: int = 15,
) -> tuple[Array, Array]:
    r"""Bloch bands of $\hat{p}^2/(2m) + v[1 + \cos(2\pi x/d)]$ at crystal momentum $k$.

    Returns `(evals, evecs)` in the plane waves $|k + mK\rangle$ with
    $|m| \le m_{\mathrm{cut}}$ and $K = 2\pi/d$.
    """
    p, cos_x, _ = _plane_waves(k, d, m_cut, hbar)
    return jnp.linalg.eigh(jnp.diag(p * p / (2.0 * mass) + v) + v * cos_x)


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
    r"""Electron--polariton energies at Bloch momentum $k$ for $V(x) = v[1 + \cos(2\pi x/d)]$.

    `frame="ad"` diagonalizes Eq. (S12) and `frame="coulomb"` Eq. (S21). The two
    are unitarily equivalent, so their converged spectra agree. Both matrices are
    real symmetric: $-v\sin(Kx)\sin(K\xi_g\hat{\pi})$ is a product of two
    imaginary antisymmetric matrices.
    """
    ad = ad_frame_params(g, omega_c=omega_c, mass=mass, hbar=hbar)
    p, cos_x, sin_x = _plane_waves(k, d, m_cut, hbar)
    b = _ladder(n_c)
    eye_p = jnp.eye(n_c + 1)
    photons = jnp.kron(jnp.eye(p.size), hbar * ad.omega_dressed * (b.T @ b))
    if frame == "ad":
        shift = photon_displacement(2.0 * math.pi / d * ad.xi_g, n_c)
        H = (
            jnp.kron(jnp.diag(p * p / (2.0 * ad.m_eff) + v), eye_p)
            + v * jnp.kron(cos_x, 0.5 * (shift + shift.T))
            + v * jnp.kron(sin_x, 0.5 * (shift - shift.T))
            + photons
        )
    elif frame == "coulomb":
        H = (
            jnp.kron(jnp.diag(p * p / (2.0 * mass) + v) + v * cos_x, eye_p)
            - jnp.asarray(g) * ad.x_scale * jnp.kron(jnp.diag(p), b + b.T)
            + photons
        )
    else:
        raise ValueError(f"Unknown frame {frame!r}; expected 'ad' or 'coulomb'.")
    return jnp.linalg.eigvalsh(H)[:n_states]


class ADTightBindingParams(NamedTuple):
    r"""Lowest-band parameters of the AD-frame tight-binding model (Eqs. S17 and S18)."""

    t_g: Array
    mu_g: Array
    t_prime_g: Array
    mu_prime_g: Array
    ad: ADFrameParams


def _brillouin_zone(d: float, n_k: int) -> Array:
    return jnp.linspace(-math.pi / d, math.pi / d, n_k, endpoint=False)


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
    r"""Tight-binding parameters $(t_g, \mu_g, t'_g, \mu'_g)$ of Eqs. (S17) and (S18).

    The lattice-periodic $\cos Kx$ is diagonal in $k$, so
    $v\langle w_j | \cos Kx | w_0 \rangle = \frac{1}{N_k}\sum_k e^{ikjd}\,
    v\langle \psi_k | \cos Kx | \psi_k \rangle$ for the Bloch states $\psi_k$ of
    $\hat{p}^2/2m_{\mathrm{eff}} + V$.
    """
    ad = ad_frame_params(g, omega_c=omega_c, mass=mass, hbar=hbar)
    k_bz = _brillouin_zone(d, n_k)
    _, cos_x, _ = _plane_waves(0.0, d, m_cut, hbar)

    def at_k(k):
        evals, evecs = periodic_bloch_bands(k, v=v, d=d, mass=ad.m_eff, hbar=hbar, m_cut=m_cut)
        return evals[0], v * evecs[:, 0] @ cos_x @ evecs[:, 0]

    eps, c = jax.vmap(at_k)(k_bz)
    cos_kd = jnp.cos(k_bz * d)
    return ADTightBindingParams(
        t_g=jnp.mean(eps * cos_kd),
        mu_g=jnp.mean(eps),
        t_prime_g=jnp.mean(c * cos_kd),
        mu_prime_g=jnp.mean(c),
        ad=ad,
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
    r"""Lowest band of the AD-frame tight-binding model, Eq. (9).

    For each $k$ the photon matrix $(\mu_g + 2t_g\cos kd) + (\mu'_g + 2t'_g\cos kd)\,
    \hat{\delta}_g + \hbar\Omega\hat{b}^\dagger\hat{b}$ with
    $\hat{\delta}_g = \cos(K\xi_g\hat{\pi}) - 1$ is diagonalized.
    """
    tb = periodic_ad_tight_binding_params(
        g, v=v, d=d, omega_c=omega_c, mass=mass, hbar=hbar, m_cut=m_cut, n_k=n_k
    )
    b = _ladder(n_c)
    shift = photon_displacement(2.0 * math.pi / d * tb.ad.xi_g, n_c)
    eye_p = jnp.eye(n_c + 1)
    delta = 0.5 * (shift + shift.T) - eye_p
    photons = hbar * tb.ad.omega_dressed * (b.T @ b)

    def lowest(k):
        cos_kd = jnp.cos(k * d)
        H = (
            (tb.mu_g + 2.0 * tb.t_g * cos_kd) * eye_p
            + (tb.mu_prime_g + 2.0 * tb.t_prime_g * cos_kd) * delta
            + photons
        )
        return jnp.linalg.eigvalsh(H)[0]

    return jax.vmap(lowest)(jnp.asarray(k_grid))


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
    r"""Zero-photon band of the Coulomb-gauge tight-binding model, Eq. (S27).

    $$
    \tilde{\epsilon}^{\mathrm{TB}}_{k,0,\mathrm{C}} = 2\tilde{t}\cos(kd) + \tilde{\mu}
    - \frac{4|\tilde{\lambda}_g|^2}{\hbar\Omega}\sin^2(kd).
    $$

    Eq. (S25) defines an imaginary $\tilde{\lambda}_g$, so the displaced-oscillator
    shift of Eq. (S26) is $-4|\tilde{\lambda}_g|^2/\hbar\Omega$. The momentum is
    diagonal in $k$, which gives
    $|\tilde{\lambda}_g| = g x_\Omega\,|\frac{1}{N_k}\sum_k \sin(kd)\,
    \langle\tilde{\psi}_k|\hat{p}|\tilde{\psi}_k\rangle|$ for the bare-mass Bloch
    states.
    """
    ad = ad_frame_params(g, omega_c=omega_c, mass=mass, hbar=hbar)
    k_bz = _brillouin_zone(d, n_k)

    def at_k(k):
        evals, evecs = periodic_bloch_bands(k, v=v, d=d, mass=mass, hbar=hbar, m_cut=m_cut)
        p, _, _ = _plane_waves(k, d, m_cut, hbar)
        return evals[0], jnp.sum(evecs[:, 0] ** 2 * p)

    eps, p_k = jax.vmap(at_k)(k_bz)
    lam = jnp.asarray(g) * ad.x_scale * jnp.mean(jnp.sin(k_bz * d) * p_k)
    kd = jnp.asarray(k_grid) * d
    return (
        2.0 * jnp.mean(eps * jnp.cos(k_bz * d)) * jnp.cos(kd)
        + jnp.mean(eps)
        - 4.0 * lam * lam / (hbar * ad.omega_dressed) * jnp.sin(kd) ** 2
    )


# ---------------------------------------------------------------------------
# Double-well dipole (Figs. 3 and S2)
# ---------------------------------------------------------------------------


def _sine_dvr(x_max: float, n_grid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Grid, $-d^2/dx^2$ and $d/dx$ of the sine DVR on $(-x_{\max}, x_{\max})$.

    The particle-in-a-box functions $\phi_a(y) = \sqrt{2/L}\sin(a\pi y/L)$ have
    $\langle\phi_a|\phi_b'\rangle = 4ab/[L(a^2 - b^2)]$ for odd $a + b$ and zero
    otherwise. The symmetric orthogonal sine transform maps them to grid points.
    """
    a = np.arange(1, n_grid + 1)
    length = 2.0 * x_max
    x = -x_max + a * length / (n_grid + 1)
    S = math.sqrt(2.0 / (n_grid + 1)) * np.sin(np.pi * np.outer(a, a) / (n_grid + 1))
    odd = (a[:, None] + a[None, :]) % 2 == 1
    gap = np.where(odd, a[:, None] ** 2 - a[None, :] ** 2, 1)
    d1 = np.where(odd, 4.0 * np.outer(a, a) / (length * gap), 0.0)
    return x, (S * (np.pi * a / length) ** 2) @ S, S @ d1 @ S


class MatterBasis(NamedTuple):
    r"""Lowest eigenstates of a symmetric double well, alternating even and odd.

    Attributes:
        energies: Eigenvalues, ascending, of shape `(n_m,)`.
        x_powers: Matrices of $x, x^2, x^3, x^4$, of shape `(4, n_m, n_m)`.
        ddx: Real antisymmetric matrix of $d/dx$, so that $\hat{p} = -i\hbar\,$`ddx`.
    """

    energies: Array
    x_powers: Array
    ddx: Array


def double_well_matter_eigenbasis(
    *,
    lam: float,
    mu: float,
    mass: Array | float = 1.0,
    hbar: float = 1.0,
    quad_shift: Array | float = 0.0,
    n_m: int = 24,
    n_grid: int = 240,
    x_max: float = 4.0,
) -> MatterBasis:
    r"""Lowest `n_m` eigenstates of $\hat{p}^2/2m + (\text{quad\_shift} - \lambda/2)x^2 + \mu x^4/4$.

    The even and odd blocks of the reflection-symmetric sine-DVR grid are solved
    separately. Bound states of a symmetric one-dimensional well alternate in
    parity, so state $i$ has parity $(-1)^i$. `n_m` and `n_grid` must be even.
    The box $|x| < x_{\max}$ must contain the states with a wide margin: in the
    AD frame the coordinate is displaced by $\xi_g\hat{\pi}$.
    """
    if n_m % 2 or n_grid % 2 or n_m > n_grid:
        raise ValueError("n_m and n_grid must be even with n_m <= n_grid")
    x, minus_d2, d1 = _sine_dvr(x_max, n_grid)
    H = (hbar * hbar / (2.0 * mass)) * minus_d2 + jnp.diag((quad_shift - 0.5 * lam) * x**2 + 0.25 * mu * x**4)
    half = n_grid // 2
    left, mirror = H[:half, :half], H[:half, :half - 1 : -1]
    states = []
    energies = []
    for sign in (1.0, -1.0):
        evals, evecs = jnp.linalg.eigh(left + sign * mirror)
        evecs = evecs[:, : n_m // 2]
        states.append(jnp.concatenate([evecs, sign * evecs[::-1]]) / math.sqrt(2.0))
        energies.append(evals[: n_m // 2])
    U = jnp.stack(states, axis=-1).reshape(n_grid, n_m)
    x_powers = jnp.einsum("ja,kj,jb->kab", U, x ** np.arange(1, 5)[:, None], U)
    return MatterBasis(jnp.stack(energies, axis=-1).ravel(), x_powers, U.T @ d1 @ U)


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
    x_max: float = 4.0,
) -> Array:
    r"""Lowest energies of a dipole in $V(x) = -\lambda x^2/2 + \mu x^4/4$ coupled to one cavity mode.

    `frame="ad"` uses Eq. (S30) with the quartic expansion of
    $V(x + \xi_g\hat{\pi})$ in powers of the truncated $\hat{\pi}$,
    `frame="pzw"` Eq. (S31) and `frame="coulomb"` Eq. (S21). Each matter factor is
    represented in the lowest `n_m` eigenstates of the matter part of its frame
    and each photon factor in the Fock states up to `n_c`.

    The photon phase rotation $\hat{b} \to i\hat{b}$ makes all three matrices real.
    The parity $(x, p, \hat{b}) \to (-x, -p, -\hat{b})$ splits them into two blocks.
    Converged excitation energies agree between the frames. Absolute energies in
    the PZW frame lie $\hbar(\Omega - \omega_c)/2$ above the other two, which
    drop the zero-point energy after the Bogoliubov transformation.
    """
    g = jnp.asarray(g, dtype=float)
    ad = ad_frame_params(g, omega_c=omega_c, mass=mass, hbar=hbar)
    b = _ladder(n_c)
    number, q = b.T @ b, b + b.T
    eye_m, eye_p = jnp.eye(n_m), jnp.eye(n_c + 1)

    def matter(**kwargs):
        return double_well_matter_eigenbasis(
            lam=lam, mu=mu, hbar=hbar, n_m=n_m, n_grid=n_grid, x_max=x_max, **kwargs
        )

    if frame == "ad":
        energies, (x1, x2, x3, _), _ = matter(mass=ad.m_eff)
        xi, q2 = ad.xi_g, q @ q
        photon_energy = hbar * ad.omega_dressed
        coupling = [
            (xi * (mu * x3 - lam * x1), q),
            (xi**2 * (1.5 * mu * x2 - 0.5 * lam * eye_m), q2),
            (mu * xi**3 * x1, q2 @ q),
            (0.25 * mu * xi**4 * eye_m, q2 @ q2),
        ]
    elif frame == "pzw":
        energies, (x1, *_), _ = matter(mass=mass, quad_shift=mass * g * g)
        photon_energy = hbar * omega_c
        coupling = [(g * math.sqrt(mass * hbar * omega_c) * x1, q)]
    elif frame == "coulomb":
        energies, _, ddx = matter(mass=mass)
        photon_energy = hbar * ad.omega_dressed
        coupling = [(g * ad.x_scale * hbar * ddx, b.T - b)]
    else:
        raise ValueError(f"Unknown frame {frame!r}; expected 'ad', 'pzw', or 'coulomb'.")
    terms = [(jnp.diag(energies), eye_p), (eye_m, photon_energy * number), *coupling]

    space = fock.ProductSpace((fock.SpinFock(1, local_dim=n_m, sector="cluster"), fock.BosonFock(1, n_c + 1)))
    H = OperatorSum(tuple(product_word(term, sector=space.sector) for term in terms))
    parity = np.add.outer(np.arange(n_m), np.arange(n_c + 1)).ravel() % 2
    blocks = [fock.to_dense(H, fock.SymmetrySector.from_diagonal(space, parity, value)) for value in (0, 1)]
    evals = [jnp.linalg.eigvalsh(block) for block in blocks]
    return jnp.sort(jnp.concatenate(evals))[:n_states]


# ---------------------------------------------------------------------------
# Product ansatz with a squeezed photon vacuum in the AD frame
# ---------------------------------------------------------------------------


class ADGaussianResult(NamedTuple):
    r"""Optimum of the AD-frame product ansatz $|\psi_k\rangle \otimes |\Gamma_b\rangle$."""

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
    r"""Variational energy of a Bloch state times a squeezed photon vacuum in the AD frame.

    The photon state is a `gaussianx.vqs.BosonGaussian` with zero displacement and
    $\Gamma_b = \mathrm{diag}(1/s, s)$ in the quadratures
    $(\hat{b} + \hat{b}^\dagger, \hat{\pi})$, so $s = \langle\hat{\pi}^2\rangle = e^{-2r}$. Then
    $\langle\cos(K\xi_g\hat{\pi})\rangle = e^{-K^2\xi_g^2 s/2}$,
    $\langle\sin(K\xi_g\hat{\pi})\rangle = 0$ and
    $\langle\hat{b}^\dagger\hat{b}\rangle = (s + 1/s - 2)/4$. The energy

    $$
    E(s) = \min_\psi \langle\psi|\frac{\hat{p}^2}{2m_{\mathrm{eff}}} + v
    + v e^{-K^2\xi_g^2 s/2}\cos Kx|\psi\rangle
    + \frac{\hbar\Omega}{4}\left(s + \frac{1}{s} - 2\right)
    $$

    is an upper bound on the exact energy at this $k$ for every $s$. The
    stationarity condition $1/s^2 = 1 - 2K^2\xi_g^2\, c\, e^{-K^2\xi_g^2 s/2}/\hbar\Omega$
    with $c = v\langle\psi|\cos Kx|\psi\rangle \le 0$ is iterated `n_iters` times
    from the vacuum $s = 1$.
    """
    ad = ad_frame_params(g, omega_c=omega_c, mass=mass, hbar=hbar)
    p, cos_x, _ = _plane_waves(k, d, m_cut, hbar)
    kinetic = jnp.diag(p * p / (2.0 * ad.m_eff) + v)
    alpha2 = (2.0 * math.pi / d * ad.xi_g) ** 2
    photon_energy = hbar * ad.omega_dressed

    def matter(s):
        evals, evecs = jnp.linalg.eigh(kinetic + v * jnp.exp(-0.5 * alpha2 * s) * cos_x)
        return evals[0], evecs[:, 0]

    def update(_, s):
        _, psi = matter(s)
        c = v * psi @ cos_x @ psi
        return (1.0 - 2.0 * alpha2 * c * jnp.exp(-0.5 * alpha2 * s) / photon_energy) ** -0.5

    s = jax.lax.fori_loop(0, n_iters, update, jnp.ones_like(alpha2))
    n_ph = 0.25 * (s + 1.0 / s - 2.0)
    return ADGaussianResult(
        energy=matter(s)[0] + photon_energy * n_ph,
        photon_state=BosonGaussian(Delta_R=jnp.zeros(2), Gamma_b=jnp.diag(jnp.stack([1.0 / s, s]))),
        squeezing_r=-0.5 * jnp.log(s),
        mean_photon_number=n_ph,
        ad=ad,
    )


__all__ = [
    "ADFrameParams",
    "ADGaussianResult",
    "ADTightBindingParams",
    "MatterBasis",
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
    "photon_displacement",
]
