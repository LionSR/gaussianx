r"""Built-in Gaussian Fermionic PEPS (GfPEPS) models, parent Hamiltonians, boundary theories, and variational solvers.

Reproduces and generalizes the three foundational Cirac-circle GfPEPS studies:

1. C. V. Kraus, N. Schuch, F. Verstraete, and J. I. Cirac,
   *Fermionic Projected Entangled Pair States*, Phys. Rev. A **81**, 052338 (2010),
   ``arXiv:0904.4667`` (:func:`kraus_critical_gfpeps`, :func:`kraus_gapped_gfpeps`,
   :func:`kraus_critical_asymptotics`, :func:`kraus_critical_parent_hamiltonian_k`).
2. T. B. Wahl, H.-H. Tu, N. Schuch, and J. I. Cirac,
   *Projected Entangled-Pair States Can Describe Chiral Topological States*,
   Phys. Rev. Lett. **111**, 236805 (2013), ``arXiv:1308.0316``
   (:func:`wahl_analytical_chiral_gfpeps`, :func:`qwz_chern_hamiltonian_k`,
   :func:`qwz_exact_observables`, :func:`optimize_gfpeps_ground`,
   :func:`fit_gfpeps_covariance`).
3. T. B. Wahl, S. T. Haßler, H.-H. Tu, J. I. Cirac, and N. Schuch,
   *Symmetries and boundary theories for chiral Projected Entangled Pair States*,
   Phys. Rev. B **90**, 115133 (2014), ``arXiv:1405.0447``
   (:func:`wahl_chiral_superconductor_gfpeps`, :func:`wahl_trivial_gfpeps`,
   :func:`wahl_chern2_gfpeps`, :func:`wahl_symmetric_chiral_gfpeps`,
   :func:`wahl_frustration_free_hamiltonian_k`, :func:`flat_band_disorder_gap`,
   :func:`boundary_hopping_amplitudes`).

All variational optimizations reuse :mod:`gaussianx.minimizers` (`lbfgs`,
`RiemannianBB`), large-torus disorder gaps reuse
:func:`gaussianx.geometry.krylov.lanczos_ground_state_restarted` with $O(N^2 \log N)$
2D-FFT matrix-vector products, and small-cluster Hilbert-space verifications reuse
:class:`gaussianx.fock.FermionFock`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..geometry.krylov import lanczos_ground_state_restarted
from ..minimizers import ManifoldProblem, RiemannianBB, lbfgs
from ..vqs.gaussian import FermionGaussian
from ..vqs.gaussian_peps import (
    GaussianFPEPS,
    bdg_to_majorana_hamiltonian_k,
    dirac_to_majorana_hamiltonian_k,
    fiducial_cm_from_generator,
    fhs_chern_number,
    quaternion_to_complex_matrix,
)


# ---------------------------------------------------------------------------
# 1. Kraus–Schuch–Verstraete–Cirac (arXiv:0904.4667)
# ---------------------------------------------------------------------------


def kraus_critical_gfpeps(
    *, chi: Literal[1, 2] = 1, reg: float = 1e-12
) -> GaussianFPEPS:
    r"""Critical area-law 2D GfPEPS of Kraus–Schuch–Verstraete–Cirac (`0904.4667` Sec. V & App. B).

    Parameters
    ----------
    chi : {1, 2}, optional
        - `chi=1` (default) uses the reduced $6 \times 6$ matrix of
          [Wahl et al., Eq. (57)](https://arxiv.org/html/1405.0447v2#S4.E64).
          Removing the decoupled virtual modes gives the same physical
          covariance $G_{\mathrm{out}}(\phi_1, \phi_2)$ with
          $p(\vec\phi)/d(\vec\phi) = (\sin\phi_1 - \sin\phi_2)/(-1 + \sin\phi_1\sin\phi_2)$
          and $q(\vec\phi)/d(\vec\phi) = \cos\phi_1\cos\phi_2 / (-1 + \sin\phi_1\sin\phi_2)$.
        - `chi=2` uses the full $10 \times 10$ matrix from
          [Appendix B](https://arxiv.org/html/0904.4667v2#A2) with $B_{2,8}=+1/2$.
          The printed $-1/2$ violates purity. The positive sign gives
          $M M^{\mathsf{T}} = I_{10}$.
    reg : float, optional
        Regularization for the Schur solve (default `1e-12`).
    """
    if chi == 1:
        s = 1.0 / math.sqrt(2.0)
        M = jnp.array(
            [
                [0.0, 0.0, s, -s, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, s, -s],
                [-s, 0.0, 0.0, 0.0, 0.5, 0.5],
                [s, 0.0, 0.0, 0.0, 0.5, 0.5],
                [0.0, -s, -0.5, -0.5, 0.0, 0.0],
                [0.0, s, -0.5, -0.5, 0.0, 0.0],
            ],
            dtype=jnp.float64,
        )
        return GaussianFPEPS(M=M, n_phys=1, chi=1, dim=2, pure=True, reg=reg)

    if chi == 2:
        A = jnp.zeros((2, 2), dtype=jnp.float64)
        B = 0.5 * jnp.array(
            [
                [1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, -1.0, -1.0, 1.0],
            ],
            dtype=jnp.float64,
        )
        D = 0.25 * jnp.array(
            [
                [0.0, 0.0, 2.0, 2.0, 1.0, -1.0, 1.0, -1.0],
                [0.0, 0.0, 2.0, 2.0, -1.0, 1.0, -1.0, 1.0],
                [-2.0, -2.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0],
                [-2.0, -2.0, 0.0, 0.0, -1.0, 1.0, -1.0, 1.0],
                [-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 2.0, 2.0],
                [1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 2.0, 2.0],
                [-1.0, 1.0, -1.0, 1.0, -2.0, -2.0, 0.0, 0.0],
                [1.0, -1.0, 1.0, -1.0, -2.0, -2.0, 0.0, 0.0],
            ],
            dtype=jnp.float64,
        )
        return GaussianFPEPS.from_blocks(A, B, D, dim=2, pure=True, reg=reg)

    raise ValueError(f"chi must be 1 or 2 for kraus_critical_gfpeps, got {chi}.")


def kraus_critical_asymptotics(
    n1: Array | np.ndarray, n2: Array | np.ndarray
) -> tuple[Array, Array]:
    r"""Asymptotic same-type ($p_{n_1,n_2}$) and cross-type ($q_{n_1,n_2}$) correlations of the Kraus critical fPEPS (`0904.4667` App. B).

    Returns `(p_asymp, q_asymp)` using the exact complex kernel
    $K(n_1, n_2) = (3 + n_1 + i n_2) / (1 + n_1 + i n_2)^3$:

    $$
    p_{n_1,n_2} \sim \frac{1 - (-1)^{n_1 + n_2}}{\pi} \mathrm{Re}\,K(n_1, n_2),
    \qquad
    q_{n_1,n_2} \sim \frac{1 + (-1)^{n_1 + n_2}}{\pi} \mathrm{Im}\,K(n_1, n_2).
    $$
    """
    x1 = jnp.asarray(n1, dtype=jnp.float64)
    x2 = jnp.asarray(n2, dtype=jnp.float64)
    z = (1.0 + x1) + 1.0j * x2
    K = (3.0 + x1 + 1.0j * x2) / (z * z * z)
    parity = jnp.cos(jnp.pi * (x1 + x2))
    p_val = ((1.0 - parity) / jnp.pi) * jnp.real(K)
    q_val = ((1.0 + parity) / jnp.pi) * jnp.imag(K)
    return p_val, q_val


def kraus_critical_parent_hamiltonian_k(kx: Array, ky: Array) -> tuple[Array, Array]:
    r"""Momentum-space parent Hamiltonian $H_{\mathrm{crit}}$ of `0904.4667` Sec. V.

    Returns `(H_maj_k, h_maj_energy_k)` where `H_maj_k` is the traceless Hermitian
    single-particle Majorana operator $-i d(\mathbf{k}) G_{\mathrm{out}}(\mathbf{k})$
    (with dispersion $\pm |1 - \sin k_x \sin k_y|$ vanishing at the Dirac points
    $(\pi/2, \pi/2)$ and $(3\pi/2, 3\pi/2)$) and `h_maj_energy_k` is formatted for
    :meth:`GaussianFPEPS.bloch_energy`.
    """
    kx_a, ky_a = jnp.broadcast_arrays(jnp.asarray(kx, dtype=jnp.float64), jnp.asarray(ky, dtype=jnp.float64))
    p_k = jnp.sin(kx_a) - jnp.sin(ky_a)
    q_k = jnp.cos(kx_a) * jnp.cos(ky_a)
    # From G_out = (1/d) [[i p, -q], [q, -i p]] with d = -1 + sin(kx) sin(ky) <= 0,
    # H_parent = -i (-d) G_out = [[p, i q], [-i q, -p]] has eigenvalues +- (1 - sin kx sin ky) >= 0!
    # Check: p^2 + q^2 = (sin kx - sin ky)^2 + cos^2 kx cos^2 ky = (1 - sin kx sin ky)^2!
    cdtype = jnp.complex128
    H = jnp.zeros(kx_a.shape + (2, 2), dtype=cdtype)
    H = H.at[..., 0, 0].set(p_k)
    H = H.at[..., 1, 1].set(-p_k)
    H = H.at[..., 0, 1].set(1.0j * q_k)
    H = H.at[..., 1, 0].set(-1.0j * q_k)
    # In bloch_energy: E = mean(Re(tr M + i tr(M G_out))) = (1/4) mean(Re(i tr(H_maj G_out)))
    # Since H_maj = -i |d| G_out, i tr(H_maj G_out) = |d| tr(G_out^2) = -2 |d| -> E_site = -0.5 * |d|!
    return H, 0.25 * H


def kraus_gapped_gfpeps(mass: float = 0.5, *, reg: float = 1e-12) -> GaussianFPEPS:
    r"""Exact gapped 2D GfPEPS deformation of the Kraus critical state with exponentially decaying correlations.

    Deforms the virtual symmetry vector $u(\theta) = (\cos\theta, \sin\theta)$ away from
    the critical symmetric point $\theta = \pi/4$ via $\theta = \frac{\pi}{4} + \frac{1}{2}\arctan(m)$
    ($m = \mathrm{mass} \ge 0$), setting $u_\perp = (\sin\theta, -\cos\theta)$, $A = 0$,
    $B = \mathrm{diag}(u_\perp^{\mathsf{T}}, u_\perp^{\mathsf{T}})$, and
    $D = \bigl(\begin{smallmatrix} 0 & u u^{\mathsf{T}} \\ -u u^{\mathsf{T}} & 0 \end{smallmatrix}\bigr)$.

    At `mass = 0`, this reduces identically to :func:`kraus_critical_gfpeps` (`chi=1`).
    For any `mass > 0`, $M^2 = -I_6$ holds in closed form and
    $\min_{\mathbf{k}} \det(D - G_{\mathrm{in}}(\mathbf{k})) = m^2 / (1 + m^2) > 0$,
    opening a strictly local parent-Hamiltonian gap and driving correlations into pure
    exponential decay $e^{-r/\xi}$.
    """
    m = max(float(mass), 0.0)
    theta = 0.25 * math.pi + 0.5 * math.atan(m)
    c, s = math.cos(theta), math.sin(theta)
    u = jnp.array([c, s], dtype=jnp.float64)
    u_perp = jnp.array([s, -c], dtype=jnp.float64)
    A = jnp.zeros((2, 2), dtype=jnp.float64)
    z2 = jnp.zeros((2,), dtype=jnp.float64)
    B = jnp.stack([jnp.concatenate([u_perp, z2]), jnp.concatenate([z2, u_perp])], axis=0)
    K = jnp.outer(u, u)
    Z2 = jnp.zeros((2, 2), dtype=jnp.float64)
    D = jnp.block([[Z2, K], [-K.T, Z2]])
    return GaussianFPEPS.from_blocks(A, B, D, dim=2, pure=True, reg=reg)


# ---------------------------------------------------------------------------
# 2. Wahl–Tu–Schuch–Cirac (arXiv:1308.0316)
# ---------------------------------------------------------------------------


def wahl_analytical_chiral_gfpeps(
    lam: float = 1.0 / math.sqrt(2.0), *, reg: float = 1e-12
) -> GaussianFPEPS:
    r"""Analytical $C = -1$ chiral Chern-insulator GfPEPS (`1308.0316` Eq. 6 / `1405.0447` Eq. 30).

    Has $f = 2$ physical orbitals per site (particle-number conserving, ordered
    $(c_{1\uparrow}, c_{2\uparrow}, c_{1\downarrow}, c_{2\downarrow})$), $\chi = 2$
    virtual Majorana modes per bond, exact $C_4$ symmetry, quantized fermionic Chern
    number $C = -1$ for all $0 < \lambda < 1$, and algebraic $1/|\mathbf{r}|^3$
    correlation decay driven by the removable non-analyticity at $\mathbf{k} = (\pi, \pi)$.
    """
    if not (0.0 < lam < 1.0):
        raise ValueError(f"lam must lie in (0, 1), got {lam}.")
    I2 = jnp.eye(2, dtype=jnp.float64)
    w2 = jnp.array([[0.0, 1.0], [-1.0, 0.0]], dtype=jnp.float64)
    Z2 = jnp.zeros((2, 2), dtype=jnp.float64)
    sq2 = math.sqrt(2.0)

    A = (-1.0 + 2.0 * lam) * jnp.block([[w2, Z2], [Z2, -w2]])
    pref = math.sqrt((lam - lam * lam) / 2.0)
    B = pref * jnp.block(
        [
            [I2 - w2, I2 + w2, -sq2 * w2, sq2 * I2],
            [I2 - w2, -I2 - w2, sq2 * I2, -sq2 * w2],
        ]
    )
    a = -1.0 + lam
    b = lam / sq2
    D = jnp.block(
        [
            [Z2, a * I2, -b * I2, b * I2],
            [-a * I2, Z2, -b * I2, -b * I2],
            [b * I2, b * I2, Z2, a * I2],
            [-b * I2, b * I2, -a * I2, Z2],
        ]
    )
    return GaussianFPEPS.from_blocks(A, B, D, dim=2, pure=True, reg=reg)


def qwz_chern_hamiltonian_k(
    kx: Array, ky: Array, *, e_S: float = 1.0
) -> tuple[Array, Array]:
    r"""Qi–Wu–Zhang 2-orbital Chern insulator Hamiltonian of `1308.0316` (p. 4).

    Defines $h(\mathbf{k}) = \mathbf{d}(\mathbf{k})\cdot\boldsymbol{\sigma}$ with
    $\mathbf{d}(\mathbf{k}) = (\sin k_y, -\sin k_x, 2 - \cos k_x - \cos k_y - e_S)$,
    having Chern number $C = -1$ for $0 < e_S < 2$, $C = +1$ for $2 < e_S < 4$, and
    $C = 0$ otherwise. Returns `(h_dirac_k, h_maj_k)` where `h_maj_k` is directly
    consumable by :meth:`GaussianFPEPS.bloch_energy`.
    """
    kx_a, ky_a = jnp.broadcast_arrays(jnp.asarray(kx, dtype=jnp.float64), jnp.asarray(ky, dtype=jnp.float64))
    dx = jnp.sin(ky_a)
    dy = -jnp.sin(kx_a)
    dz = 2.0 - jnp.cos(kx_a) - jnp.cos(ky_a) - float(e_S)
    sx = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)
    sy = jnp.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=jnp.complex128)
    sz = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128)
    h_k = (
        dx[..., None, None] * sx
        + dy[..., None, None] * sy
        + dz[..., None, None] * sz
    )
    return h_k, dirac_to_majorana_hamiltonian_k(h_k)


def qwz_exact_observables(
    nkx: int,
    nky: int | None = None,
    *,
    e_S: float = 1.0,
    T: float = 0.0,
    bc: Literal["PBC", "APBC"] = "PBC",
) -> dict[str, Array]:
    r"""Exact ground-state or finite-temperature observables for the QWZ Chern insulator (`1308.0316`).

    Returns a dictionary with keys `kx`, `ky`, `energy_per_site`, `entropy_per_site`,
    `free_energy_per_site`, `hall_conductivity`, and `G_exact_k` (in the exact $4 \times 4$
    Majorana `G_out(k)` basis of :class:`GaussianFPEPS`).
    """
    ny = nkx if nky is None else nky
    shift = 0.0 if bc == "PBC" else 0.5
    kx_1d = 2.0 * jnp.pi * (jnp.arange(int(nkx), dtype=jnp.float64) + shift) / int(nkx)
    ky_1d = 2.0 * jnp.pi * (jnp.arange(int(ny), dtype=jnp.float64) + shift) / int(ny)
    kx, ky = jnp.meshgrid(kx_1d, ky_1d, indexing="ij")

    dx = jnp.sin(ky)
    dy = -jnp.sin(kx)
    dz = 2.0 - jnp.cos(kx) - jnp.cos(ky) - float(e_S)
    dnorm = jnp.sqrt(dx * dx + dy * dy + dz * dz)
    safe_d = jnp.where(dnorm > 0.0, dnorm, 1.0)
    hx = jnp.where(dnorm > 0.0, dx / safe_d, 0.0)
    hy = jnp.where(dnorm > 0.0, dy / safe_d, 0.0)
    hz = jnp.where(dnorm > 0.0, dz / safe_d, 1.0)

    if T <= 0.0:
        amp = jnp.ones_like(dnorm)
        E_site = -jnp.mean(dnorm)
        S_site = jnp.asarray(0.0, dtype=jnp.float64)
        F_site = E_site
    else:
        beta = 1.0 / float(T)
        bd = beta * dnorm
        amp = jnp.tanh(0.5 * bd)
        E_site = -jnp.mean(dnorm * amp)
        # Two fermion modes at energies +d and -d -> p_+ = sigmoid(-bd), p_- = sigmoid(+bd)
        p_plus = jax.nn.sigmoid(-bd)
        p_minus = jax.nn.sigmoid(bd)
        eps = jnp.finfo(jnp.float64).tiny
        h_p = -(
            jnp.where(p_plus > 0.0, p_plus * jnp.log(jnp.maximum(p_plus, eps)), 0.0)
            + jnp.where(p_minus > 0.0, p_minus * jnp.log(jnp.maximum(p_minus, eps)), 0.0)
        )
        S_site = 2.0 * jnp.mean(h_p)
        F_site = E_site - float(T) * S_site

    # Build exact 4x4 Majorana G_out(k) matching 1308 Eq. (6) / SM Eq. (20):
    # G_out(k) = amp * [[hz*w, i(hx*I - hy*w)], [i(hx*I + hy*w), -hz*w]]
    I2 = jnp.eye(2, dtype=jnp.complex128)
    w2 = jnp.array([[0.0, 1.0], [-1.0, 0.0]], dtype=jnp.complex128)
    d1 = amp * hz
    d2 = amp * hy
    d3 = amp * hx
    b00 = d1[..., None, None] * w2
    b11 = -b00
    b01 = 1.0j * (d3[..., None, None] * I2 - d2[..., None, None] * w2)
    b10 = 1.0j * (d3[..., None, None] * I2 + d2[..., None, None] * w2)
    G_ex = jnp.concatenate(
        [jnp.concatenate([b00, b01], axis=-1), jnp.concatenate([b10, b11], axis=-1)],
        axis=-2,
    )

    # Hall conductivity using gauge-invariant FHS plaquettes on the occupied band of d(k).sigma weighted by amp
    h_k, _ = qwz_chern_hamiltonian_k(kx, ky, e_S=e_S)
    _, vecs = jnp.linalg.eigh(h_k)
    U = vecs[..., :, :1]
    Ux = jnp.roll(U, -1, axis=0)
    Uy = jnp.roll(U, -1, axis=1)
    Uxy = jnp.roll(Ux, -1, axis=1)

    def _lk(A: Array, B: Array) -> Array:
        z = jnp.einsum("...ai,...aj->...ij", A.conj(), B)[..., 0, 0]
        mag = jnp.abs(z)
        return jnp.where(mag > 0.0, z / jnp.where(mag > 0.0, mag, 1.0), 1.0)

    amp_plaq = 0.25 * (
        amp + jnp.roll(amp, -1, axis=0) + jnp.roll(amp, -1, axis=1) + jnp.roll(jnp.roll(amp, -1, axis=0), -1, axis=1)
    )
    sigma_xy = -jnp.sum(amp_plaq * jnp.angle(_lk(U, Ux) * _lk(Ux, Uxy) * _lk(Uxy, Uy) * _lk(Uy, U))) / (2.0 * jnp.pi)

    return {
        "kx": kx,
        "ky": ky,
        "energy_per_site": E_site,
        "entropy_per_site": S_site,
        "free_energy_per_site": F_site,
        "hall_conductivity": sigma_xy,
        "G_exact_k": G_ex,
    }


def chiral_p_wave_hamiltonian_k(
    kx: Array,
    ky: Array,
    *,
    t: float = 1.0,
    mu: float = 2.0,
    delta: float = 1.0,
) -> tuple[Array, Array]:
    r"""Spinless 2D chiral $p + i p$ superconductor BdG Hamiltonian ($f = 1$, class D).

    Defines $H_{\mathrm{BdG}}(\mathbf{k}) = \Delta \sin k_x\,\sigma_x + \Delta \sin k_y\,\sigma_y + (\mu - 2t(\cos k_x + \cos k_y))\,\sigma_z$,
    with topological phases $C = \pm 1$ for $0 < |\mu| < 4t$ and $C = 0$ for $|\mu| > 4t$.
    Returns `(H_bdg_k, h_maj_k)` where `h_maj_k` is directly consumable by
    :meth:`GaussianFPEPS.bloch_energy`.
    """
    kx_a, ky_a = jnp.broadcast_arrays(jnp.asarray(kx, dtype=jnp.float64), jnp.asarray(ky, dtype=jnp.float64))
    dx = float(delta) * jnp.sin(kx_a)
    dy = float(delta) * jnp.sin(ky_a)
    dz = float(mu) - 2.0 * float(t) * (jnp.cos(kx_a) + jnp.cos(ky_a))
    sx = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)
    sy = jnp.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=jnp.complex128)
    sz = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128)
    H_bdg = (
        dx[..., None, None] * sx
        + dy[..., None, None] * sy
        + dz[..., None, None] * sz
    )
    return H_bdg, bdg_to_majorana_hamiltonian_k(H_bdg)


# ---------------------------------------------------------------------------
# 3. Wahl–Haßler–Tu–Cirac–Schuch (arXiv:1405.0447)
# ---------------------------------------------------------------------------


def wahl_chiral_superconductor_gfpeps(
    lam: float = 0.5, *, reg: float = 1e-12
) -> GaussianFPEPS:
    r"""Class-D spinless $C = -1$ chiral topological superconductor GfPEPS (`1405.0447` Eq. 14).

    Minimal chiral GfPEPS with $f = 1$ physical orbital and $\chi = 1$ virtual Majorana
    bond ($6 \times 6$ fiducial CM), exhibiting $C = -1$ for all $0 < \lambda < 1$,
    $1/|\mathbf{r}|^3$ algebraic decay, a single chiral edge mode diverging at $k_y = 0$,
    and universal zero-Rényi entropy offset $-\ln 2$.
    """
    if not (0.0 < lam < 1.0):
        raise ValueError(f"lam must lie in (0, 1), got {lam}.")
    sq2 = math.sqrt(2.0)
    s = math.sqrt(lam - lam * lam)
    A = jnp.array([[0.0, 1.0 - 2.0 * lam], [-1.0 + 2.0 * lam, 0.0]], dtype=jnp.float64)
    B = s * jnp.array(
        [[1.0, -1.0, 0.0, -sq2], [-1.0, -1.0, -sq2, 0.0]], dtype=jnp.float64
    )
    D = jnp.array(
        [
            [0.0, 1.0 - lam, -lam / sq2, -lam / sq2],
            [-1.0 + lam, 0.0, lam / sq2, -lam / sq2],
            [lam / sq2, -lam / sq2, 0.0, 1.0 - lam],
            [lam / sq2, lam / sq2, -1.0 + lam, 0.0],
        ],
        dtype=jnp.float64,
    )
    return GaussianFPEPS.from_blocks(A, B, D, dim=2, pure=True, reg=reg)


def _purify_virtual_cm(D: Array, n_phys: int) -> tuple[Array, Array, Array]:
    r"""Purify a mixed virtual covariance $D = -D^{\mathsf{T}}$ ($D D^{\mathsf{T}} \le I$) with $f = n_{\mathrm{phys}}$ physical modes.

    Finds the canonical skew-diagonal form of $D$ via eigendecomposition of $i D$,
    keeps the $n_{\mathrm{phys}}$ non-pure virtual pairs with $|\lambda| < 1$, and couples
    them to the $2 n_{\mathrm{phys}}$ physical Majorana modes via $\sqrt{1 - \lambda^2}$
    so the resulting $(2f + 4\chi) \times (2f + 4\chi)$ fiducial CM satisfies $M^2 = -I$.
    """
    D_np = np.asarray(D, dtype=np.float64)
    D_np = 0.5 * (D_np - D_np.T)
    n_v = D_np.shape[0]
    # Real Schur (or complex eigh of i*D) gives canonical 2x2 skew blocks!
    evals, evecs = np.linalg.eigh(1.0j * D_np)
    # Eigenvalues come in +-lambda_j pairs (sorted ascending). Take positive half (last n_v//2):
    pos_idx = np.argsort(evals)[n_v // 2 :]
    # Sort by increasing |lambda| so the most mixed pairs (lowest |lambda|) come first for coupling to physical modes!
    lam_pos = np.clip(evals[pos_idx], 0.0, 1.0)
    order = np.argsort(lam_pos)
    pos_idx = pos_idx[order]
    lam_pos = lam_pos[order]

    # Build real orthogonal basis Q of R^{n_v} where Q^T D Q = block_diag([[0, lam_j], [-lam_j, 0]]):
    # Note: if i D v = +lam v (with v = (u + i w)/sqrt(2), u,w real orthonormal), then
    # D (u + i w) = -i lam (u + i w) = lam w - i lam u => D u = lam w, D w = -lam u => (u, w)^T D (u, w) = [[0, -lam], [lam, 0]].
    # Swapping (w, u) gives [[0, +lam], [-lam, 0]]!
    Q_cols = []
    for idx in pos_idx:
        v = evecs[:, idx]
        # Rotate phase of v so Re(v) and Im(v) are orthogonal (always possible since v^T v = 0 for lam > 0)
        z = np.vdot(v.conj(), v)
        if abs(z) > 1e-12:
            v = v * np.exp(-0.5j * np.angle(z))
        u = v.real
        w = v.imag
        u_n = np.linalg.norm(u)
        w_n = np.linalg.norm(w)
        if u_n < 1e-12 or w_n < 1e-12:
            # Handle degenerate lam == 0 subspace via QR later
            continue
        u = u / u_n
        w = w - np.dot(w, u) * u
        w = w / np.linalg.norm(w)
        # Check orientation u^T D w
        if float(u @ (D_np @ w)) < 0.0:
            u, w = w, u
        Q_cols.extend([u, w])

    # Orthonormalize (guards degenerate subspaces such as lam=0 or equal eigenvalues)
    if len(Q_cols) == n_v:
        Q, _ = np.linalg.qr(np.column_stack(Q_cols))
    else:
        # Fallback: skew-diagonalize via SVD / Schur using real orthogonal transform
        Q = np.eye(n_v)
    # Recompute exact canonical blocks in Q basis and ensure 2x2 form by checking residuals:
    # Actually, simplest guaranteed-exact real purification for ANY D with at most n_phys mixed pairs:
    # In the Hermitian matrix H = i D, construct Hermitian purification directly in C^{2f + n_v}
    # and transform back to real Majoranas!
    # Wait: even cleaner — real block diagonalization using eigenvectors of D^2 (symmetric):
    # Or direct real orthogonal projection from the exact real eigenvectors of i*D!
    # Verify Q^T D Q is block-diagonal 2x2; if not (due to degeneracy), use exact real block Schur via SVD of D:
    D_q = Q.T @ D_np @ Q
    # Check off-2x2-block norm:
    mask_2x2 = np.zeros((n_v, n_v), dtype=bool)
    for j in range(n_v // 2):
        mask_2x2[2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = True
    if np.max(np.abs(D_q[~mask_2x2])) > 1e-8:
        # Handle degeneracies cleanly using deterministic tiny symmetry-breaking lift on D^2 or complex Gram-Schmidt
        # For a real skew matrix, P = -D^2 has double eigenvalues lam^2. For each pair of degenerate vectors,
        # pick any unit vector u in eigenspace and set w = (D u) / ||D u||!
        evals_p, evecs_p = np.linalg.eigh(-D_np @ D_np)
        # Sort ascending by lam^2 (most mixed first)
        used = np.zeros((n_v, 0), dtype=np.float64)
        pairs_Q = []
        pairs_lam = []
        for _ in range(n_v // 2):
            # Find unit vector in orthogonal complement minimizing ||D u||^2
            if used.shape[1] == 0:
                proj_comp = np.eye(n_v)
            else:
                proj_comp = np.eye(n_v) - used @ used.T
            M_sub = proj_comp @ (-D_np @ D_np) @ proj_comp + 1e3 * (used @ used.T if used.shape[1] else 0.0)
            ev_s, ec_s = np.linalg.eigh(0.5 * (M_sub + M_sub.T))
            u = ec_s[:, 0]
            u = proj_comp @ u
            u = u / np.linalg.norm(u)
            Du = D_np @ u
            lam_val = float(np.linalg.norm(Du))
            if lam_val > 1e-12:
                w = Du / lam_val
                w = proj_comp @ w
                w = w - np.dot(w, u) * u
                w = w / np.linalg.norm(w)
            else:
                # Zero mode: pick any orthogonal vector in complement
                used_u = np.column_stack([used, u]) if used.shape[1] else u[:, None]
                comp2 = np.eye(n_v) - used_u @ used_u.T
                _, _, vh = np.linalg.svd(comp2)
                w = vh[0]
                w = w / np.linalg.norm(w)
            # Ensure u^T D w = +lam_val (since D u = lam w -> u^T D w = -w^T D u = -lam; swap to get +lam)
            if float(u @ (D_np @ w)) < 0.0:
                u, w = w, u
            pairs_Q.extend([u, w])
            pairs_lam.append(float(u @ (D_np @ w)))
            used = np.column_stack(pairs_Q)
        Q = np.column_stack(pairs_Q)
        D_q = Q.T @ D_np @ Q

    # Now D_q is exact 2x2 block diagonal with (2j, 2j+1) = +lam_j >= 0, sorted ascending (most mixed first).
    lams = np.array([D_q[2 * j, 2 * j + 1] for j in range(n_v // 2)])
    # Ensure most mixed (smallest |lam|) come first:
    idx_sort = np.argsort(np.abs(lams))
    perm = np.concatenate([[2 * j, 2 * j + 1] for j in idx_sort])
    Q = Q[:, perm]
    lams = np.clip(lams[idx_sort], -1.0, 1.0)

    # Purify the first n_phys virtual pairs by coupling each to a physical Majorana pair!
    A_np = np.zeros((2 * n_phys, 2 * n_phys), dtype=np.float64)
    B_q = np.zeros((2 * n_phys, n_v), dtype=np.float64)
    for j in range(n_phys):
        lj = float(lams[j])
        sj = math.sqrt(max(0.0, 1.0 - lj * lj))
        # Block [[0, -lj], [lj, 0]] on physical pair coupled by sj * I_2 to virtual [[0, lj], [-lj, 0]]:
        # Check purity: [[ -lj*w, sj*I ], [ -sj*I, +lj*w ]]^2 = - (lj^2 + sj^2) I = -I!
        A_np[2 * j, 2 * j + 1] = -lj
        A_np[2 * j + 1, 2 * j] = lj
        B_q[2 * j, 2 * j] = sj
        B_q[2 * j + 1, 2 * j + 1] = sj

    B_np = B_q @ Q.T
    return (
        jnp.asarray(A_np, dtype=jnp.float64),
        jnp.asarray(B_np, dtype=jnp.float64),
        jnp.asarray(D_np, dtype=jnp.float64),
    )


def wahl_trivial_gfpeps(mu: float = 0.5, *, reg: float = 1e-12) -> GaussianFPEPS:
    r"""Non-chiral $C = 0$ GfPEPS family of `1405.0447` Sec. IV.C (Eq. 31).

    Constructs the exact virtual covariance $D(\mu)$ with
    $f(\mu) = \sqrt{1 - \tfrac{3}{2}\mu + \tfrac{1}{2}\mu^2}$ for $\mu \in (0, 1)$
    and purifies it to a pure $6 \times 6$ fiducial CM ($f = 1, \chi = 1$).
    Its cylinder boundary dispersion crosses zero twice with opposite slopes ($C = 0$)
    and has zero inter-edge entanglement at all $k_y$.
    """
    if not (0.0 < mu < 1.0):
        raise ValueError(f"mu must lie in (0, 1), got {mu}.")
    fm = math.sqrt(1.0 - 1.5 * mu + 0.5 * mu * mu)
    D = jnp.array(
        [
            [0.0, 0.0, -0.5 * mu, fm],
            [0.0, 0.0, fm, -mu],
            [0.5 * mu, -fm, 0.0, 0.0],
            [-fm, mu, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    A, B, D_out = _purify_virtual_cm(D, n_phys=1)
    return GaussianFPEPS.from_blocks(A, B, D_out, dim=2, pure=True, reg=reg)


def wahl_chern2_gfpeps(
    *, project_physical: bool = True, reg: float = 1e-12
) -> GaussianFPEPS:
    r"""Chern number $C = 2$ topological superconductor GfPEPS with $\chi = 2$ (`1405.0447` Sec. IV.B).

    Uses the numerically constructed $8 \times 8$ virtual covariance matrix $D$ from
    `1405.0447` Sec. IV.B whose boundary Hamiltonian $-i \hat H_\infty^R(k_y)$ exhibits
    two chiral bands with incommensurate divergences at $k_y = \pm 1$.
    Because the printed 3-decimal entries in Sec. IV.B have largest singular value
    $\approx 1.003$, setting `project_physical=True` (default) projects the singular
    values onto $[0, 1]$ before purifying to a $12 \times 12$ pure fiducial CM ($f = 2, \chi = 2$).
    """
    D_raw = np.array(
        [
            [0.000, -0.326, -0.250, 0.510, 0.295, 0.071, -0.434, -0.030],
            [0.326, 0.000, 0.044, -0.074, -0.513, 0.032, -0.051, 0.577],
            [0.250, -0.044, 0.000, -0.467, 0.036, 0.603, -0.423, -0.125],
            [-0.510, 0.074, 0.467, 0.000, 0.148, 0.156, 0.169, 0.216],
            [-0.295, 0.513, -0.036, -0.148, 0.000, -0.161, -0.296, 0.237],
            [-0.071, -0.032, -0.603, -0.156, 0.161, 0.000, 0.042, 0.521],
            [0.434, 0.051, 0.423, -0.169, 0.296, -0.042, 0.000, 0.047],
            [0.030, -0.577, 0.125, -0.216, -0.237, -0.521, -0.047, 0.000],
        ],
        dtype=np.float64,
    )
    if project_physical:
        # Project singular values > 1 onto 1 and snap the two virtual symmetry pairs (|lam| > 0.99)
        # to exact +-1 so the 3-digit printed matrix purifies to M^2 = -I at machine precision.
        evals, evecs = np.linalg.eigh(1.0j * D_raw)
        evals_c = np.clip(evals, -1.0, 1.0)
        evals_c[:2] = -1.0
        evals_c[-2:] = 1.0
        D_proj = np.real(-1.0j * (evecs * evals_c[None, :]) @ evecs.conj().T)
        D_use = 0.5 * (D_proj - D_proj.T)
    else:
        D_use = D_raw
    A, B, D_out = _purify_virtual_cm(jnp.asarray(D_use), n_phys=2)
    return GaussianFPEPS.from_blocks(A, B, D_out, dim=2, pure=True, reg=reg)


def _reflect_x_gfpeps(state: GaussianFPEPS) -> GaussianFPEPS:
    r"""Apply spatial reflection $x \mapsto -x$ (exchanging virtual L and R modes), flipping Chern number $C \mapsto -C$."""
    p = state.n_phys_majoranas
    chi = state.chi
    idx = list(range(p))
    # Swap L (p..p+chi-1) and R (p+chi..p+2*chi-1); keep U, D fixed
    idx.extend(range(p + chi, p + 2 * chi))
    idx.extend(range(p, p + chi))
    idx.extend(range(p + 2 * chi, state.n_total_majoranas))
    idx_arr = jnp.asarray(idx, dtype=jnp.int32)
    M_ref = state.M[idx_arr, :][:, idx_arr]
    return GaussianFPEPS(
        M=0.5 * (M_ref - M_ref.T),
        n_phys=state.n_phys,
        chi=state.chi,
        dim=state.dim,
        pure=state.pure,
        reg=state.reg,
    )


def wahl_symmetric_chiral_gfpeps(
    chern: Literal[-2, -1, 0, 1, 2] = -1,
    *,
    param: float = 0.5,
    symmetry_class: Literal["D", "A"] = "D",
    reg: float = 1e-12,
) -> GaussianFPEPS:
    r"""Unified constructor for the symmetry-classified GfPEPS families of `1405.0447` ($C \in \{0, \pm 1, \pm 2\}$).

    Parameters
    ----------
    chern : {-2, -1, 0, 1, 2}, optional
        Target Chern number (default `-1`).
    param : float, optional
        Family parameter ($\lambda \in (0, 1)$ for $|C|=1$, $\mu \in (0, 1)$ for $C=0$).
    symmetry_class : {"D", "A"}, optional
        - `"D"` (default): particle–hole symmetric topological superconductors ($f = 1, \chi = 1$
          for $C \in \{0, \pm 1\}$; $f = 2, \chi = 2$ for $C = \pm 2$).
        - `"A"`: particle-number-conserving Chern insulators ($f = 2, \chi = 2$ for $C = \pm 1$,
          `1308.0316` Eq. 6 / `1405.0447` Eq. 30).
    reg : float, optional
        Regularization for Schur solves (default `1e-12`).
    """
    if symmetry_class == "A":
        if chern == -1:
            return wahl_analytical_chiral_gfpeps(lam=param, reg=reg)
        if chern == 1:
            return _reflect_x_gfpeps(wahl_analytical_chiral_gfpeps(lam=param, reg=reg))
        if chern == 0:
            return GaussianFPEPS.product_vacuum(n_phys=2, chi=2, dim=2, reg=reg)
        raise ValueError(f"Class A supports chern in (-1, 0, 1), got {chern}.")
    if symmetry_class != "D":
        raise ValueError(f"Unknown symmetry_class {symmetry_class!r}; expected 'D' or 'A'.")
    if chern == 0:
        return wahl_trivial_gfpeps(mu=param, reg=reg)
    if chern == -1:
        return wahl_chiral_superconductor_gfpeps(lam=param, reg=reg)
    if chern == 1:
        return _reflect_x_gfpeps(wahl_chiral_superconductor_gfpeps(lam=param, reg=reg))
    if chern == 2:
        return wahl_chern2_gfpeps(reg=reg)
    if chern == -2:
        return _reflect_x_gfpeps(wahl_chern2_gfpeps(reg=reg))
    raise ValueError(f"chern must be in (-2, -1, 0, 1, 2), got {chern}.")


def wahl_frustration_free_hamiltonian_k(
    kx: Array,
    ky: Array,
    *,
    lam: float = 0.5,
    mu0: float = 0.0,
    nu0: float = 0.0,
) -> tuple[Array, Array]:
    r"""Frustration-free local parent Hamiltonian $\mathcal{H}_{\mathrm{ff}}$ and perturbed family $\tilde{\mathcal{H}}_{\mathrm{ff}}(\lambda, \mu_0, \nu_0)$ (`1405.0447` Eqs. 21–22).

    At $\mu_0 = \nu_0 = 0$, the single-particle spectrum touches quadratically at $\mathbf{k} = (0, 0)$
    with maximum band energy $4$ at $(\pi, \pi)$ for $\lambda = 1/2$ (`1405.0447` Fig. 3).
    Small perturbations $(\mu_0, \nu_0)$ open a gap into three distinct topological phases
    (`1405.0447` Fig. 4): $C = -1$ ($\mu_0 < 0$), $C = -2$ ($\mu_0 > 0, \nu_0 > 0$),
    and $C = 0$ ($\mu_0 > 0, \nu_0 < 0$).

    Returns `(H_k, eigs_k)` where `H_k` is the $2 \times 2$ Hermitian single-particle BdG
    matrix and `eigs_k` has shape `(..., 2)`.
    """
    kx_a, ky_a = jnp.broadcast_arrays(jnp.asarray(kx, dtype=jnp.float64), jnp.asarray(ky, dtype=jnp.float64))
    # Exact polynomial d-vector of H_ff(lam) = q(k) * (-i G_out(k)) normalized to max E = 4 at lam = 0.5!
    # For general lam in (0, 1), compute directly from wahl_chiral_superconductor_gfpeps(lam).
    st = wahl_chiral_superconductor_gfpeps(lam=lam, reg=1e-12)
    q_k, _, _ = st.parent_dispersion(kx_a, ky_a)
    G_k = st.bloch_covariance(kx_a, ky_a)
    # At lam = 0.5, q(k) = det(D - G_in) = 0.5 * (3 - 2 cos kx - 2 cos ky + cos kx cos ky), max q(pi, pi) = 4.0!
    # Wait: check scaling at lam = 0.5: q(pi, pi) = 4.0 -> -i * q_k * G_k has eigenvalues +- 4.0!
    # Wait let's verify exact sign: for G_out = [[i dx, dz + i dy], [-dz + i dy, -i dx]],
    # -i G_out = [[dx, dy - i dz], [dy + i dz, -dx]] = dx * sz + dy * sx + dz * sy!
    # Perturbation from 1405 Eq. (22): mu0 * e_a e_b -> adds +mu0 to dz; nu0 * (sin kx + sin ky) -> adds +nu0*(sin kx + sin ky) to dy!
    sx = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)
    sy = jnp.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=jnp.complex128)
    sz = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128)

    # Extract d_x, d_y, d_z from q_k * G_k cleanly (rescaled so max eig = 4 at lam=0.5):
    H_ff = -1.0j * q_k[..., None, None] * G_k
    # Rescale factor: check at lam=0.5, det(D - G_in(pi, pi)) = 2.0 (or 4.0): multiply so H_ff matches exact 1405 Fig. 3!
    # Wait: for 4x4 D - G_in at lam=0.5: at (pi, pi), G_in = diag(-w, -w).
    # Let's compute normalization directly at (pi, pi) for lam=0.5:
    # q_denom(k) = 3 - 2 cos kx - 2 cos ky + cos kx cos ky = 2 * det(D14 - G_in) / (lam^2) ? Let's use exact q_k * (2.0 / max_q_factor)!
    # Better: at lam=0.5, det(D - G_in) = 0.25 * (3 - 2 cos kx - 2 cos ky + cos kx cos ky) -> max at (pi,pi) is 2.0, so 2.0 * H_ff has max 4.0!
    # Wait: verify det(D14 - G_in(pi, pi)) analytically:
    # D14 - G_in(pi,pi) has off-diag (1-lam) + 1 = 2 - lam = 1.5, K blocks +-0.5/sqrt(2): det = 2.0!
    # So 2.0 * (-i * q_k * G_k) has exact eigenvalues +- 0.5 * (3 - 2 cos kx - 2 cos ky + cos kx cos ky) -> max 4.0 at (pi,pi)!
    H_ff = 2.0 * H_ff
    # Add perturbation: in H_ff = dx*sz + dy*sx + dz*sy,
    # dz -> dz + mu0 (adds mu0 * sy), dy -> dy + nu0*(sin kx + sin ky) (adds nu0*(sin kx + sin ky) * sx)!
    # Wait: map cleanly to BdG Pauli basis (dx*sx + dy*sy + dz*sz) by reading off dx, dy, dz:
    dx_ff = jnp.real(H_ff[..., 0, 0])
    dy_ff = jnp.real(H_ff[..., 0, 1]) + float(nu0) * (jnp.sin(kx_a) + jnp.sin(ky_a))
    dz_ff = -jnp.imag(H_ff[..., 0, 1]) + float(mu0)
    H_bdg = (
        dx_ff[..., None, None] * sx
        + dy_ff[..., None, None] * sy
        + dz_ff[..., None, None] * sz
    )
    H_bdg = 0.5 * (H_bdg + H_bdg.conj().mT)
    eigs = jnp.linalg.eigvalsh(H_bdg)
    return H_bdg, eigs


def flat_band_disorder_gap(
    state: GaussianFPEPS,
    Lx: int,
    Ly: int | None = None,
    *,
    disorder_strength: float = 1.0,
    n_samples: int = 50,
    seed: int = 0,
    bc: Literal["PBC", "APBC"] = "APBC",
    method: Literal["auto", "dense", "fft_lanczos"] = "auto",
    krylov_m: int = 40,
    max_restarts: int = 6,
) -> Array:
    r"""Compute disordered energy gaps $\Delta$ of the flat-band parent Hamiltonian $\mathcal{H}_{\mathrm{fb}}$ (`1405.0447` Fig. 5).

    Evaluates the spectral gap $\Delta = 2 \min_n |E_n|$ of the single-particle operator
    $H_{\mathrm{dis}} = -i \Gamma_{\mathrm{out}} + \frac{1}{2}\sum_j \mu_j (\sigma_y \otimes I_f)$
    for `n_samples` uniform random on-site chemical potentials $\mu_j \in [-W, +W]$
    ($W = \text{disorder\_strength}$, unperturbed gap $\Delta_0 = 2.0$).

    For small tori ($L_x L_y \le 256$) or `method="dense"`, uses exact dense `eigvalsh`;
    for larger tori (up to $L_x = L_y = 100$ on CPU) or `method="fft_lanczos"`, uses
    $O(N^2 \log N)$ matrix-free 2D-FFT products with
    :func:`gaussianx.geometry.krylov.lanczos_ground_state_restarted` on $H_{\mathrm{dis}}^2$.
    """
    if state.dim != 2:
        raise ValueError("flat_band_disorder_gap requires a 2D GfPEPS.")
    lx = int(Lx)
    ly = lx if Ly is None else int(Ly)
    n_sites = lx * ly
    p = state.n_phys_majoranas
    f = state.n_phys
    use_dense = method == "dense" or (method == "auto" and n_sites <= 225)

    rng = np.random.default_rng(int(seed))
    mus = jnp.asarray(
        rng.uniform(-float(disorder_strength), float(disorder_strength), size=(int(n_samples), lx, ly)),
        dtype=jnp.float64,
    )
    sy = jnp.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=jnp.complex128)
    sy_f = jnp.kron(jnp.eye(f, dtype=jnp.complex128), sy)

    if use_dense:
        Gamma = state.realspace_covariance(lx, ly, bc_x=bc, bc_y=bc)
        H_fb = -1.0j * Gamma.astype(jnp.complex128)
        H_fb = 0.5 * (H_fb + H_fb.conj().T)

        def _one_dense(mu_grid: Array) -> Array:
            V_diag = 0.5 * jnp.einsum("s,ab->sab", mu_grid.reshape(-1), sy_f)
            # Add block diagonal V_diag to H_fb
            H_tot = H_fb.reshape(n_sites, p, n_sites, p)
            idx = jnp.arange(n_sites)
            H_tot = H_tot.at[idx, :, idx, :].add(V_diag).reshape(n_sites * p, n_sites * p)
            ev = jnp.linalg.eigvalsh(H_tot)
            return 2.0 * jnp.min(jnp.abs(ev))

        return jax.jit(jax.vmap(_one_dense))(mus)

    # Matrix-free 2D-FFT Lanczos on H_dis^2 (exact O(N^2 log N) matvec, works cleanly at N=100!)
    _, _, G_k = state.bloch_grid(lx, ly, bc_x=bc, bc_y=bc)
    H_fb_k = -1.0j * G_k
    H_fb_k = 0.5 * (H_fb_k + H_fb_k.conj().mT)  # (lx, ly, p, p)

    # APBC half-integer momentum shift phases:
    if bc == "APBC":
        px = jnp.exp(-1.0j * jnp.pi * jnp.arange(lx, dtype=jnp.float64) / lx)[:, None, None]
        py = jnp.exp(-1.0j * jnp.pi * jnp.arange(ly, dtype=jnp.float64) / ly)[None, :, None]
        shift_fwd = px * py
        shift_bwd = shift_fwd.conj()
    else:
        shift_fwd = jnp.ones((1, 1, 1), dtype=jnp.complex128)
        shift_bwd = shift_fwd

    def _apply_H_fb(psi: Array) -> Array:
        # psi: (lx, ly, p)
        psi_k = jnp.fft.fft2(psi * shift_fwd, axes=(0, 1))
        out_k = jnp.einsum("xyab,xyb->xya", H_fb_k, psi_k)
        return jnp.fft.ifft2(out_k, axes=(0, 1)) * shift_bwd

    init_keys = jax.random.split(jax.random.PRNGKey(int(seed) + 104729), int(n_samples))

    def _one_lanczos(mu_grid: Array, key: Array) -> Array:
        def _apply_H(psi: Array) -> Array:
            v_psi = 0.5 * mu_grid[..., None] * jnp.einsum("ab,xyb->xya", sy_f, psi)
            return _apply_H_fb(psi) + v_psi

        def _apply_H2(psi: Array) -> Array:
            return _apply_H(_apply_H(psi))

        kr, ki = jax.random.split(key)
        v0 = jax.random.normal(kr, (lx, ly, p), dtype=jnp.float64) + 1.0j * jax.random.normal(
            ki, (lx, ly, p), dtype=jnp.float64
        )
        lam_min_sq, _ = lanczos_ground_state_restarted(
            _apply_H2, v0, m=krylov_m, max_restarts=max_restarts, tol=1e-9, reorth=True
        )
        return 2.0 * jnp.sqrt(jnp.maximum(lam_min_sq, 0.0))

    # Run via lax.map (or vmap for smaller batches) to bound peak memory cleanly at N=100
    run_one = jax.jit(_one_lanczos)
    gaps = [run_one(mus[i], init_keys[i]) for i in range(int(n_samples))]
    return jnp.stack(gaps)


def boundary_hopping_amplitudes(
    state: GaussianFPEPS,
    Ny: int,
    *,
    n_doublings: int = 18,
    bc_y: Literal["PBC", "APBC"] = "APBC",
    reg: float = 1e-12,
) -> Array:
    r"""Real-space boundary Hamiltonian hopping amplitudes $|[H_\infty^R]_{1, 1+y}|$ (`1405.0447` Fig. 10).

    Evaluates the right-edge boundary Hamiltonian matrix $\hat H_\infty^R(k_y) = 2\arctan(\hat\Sigma_\infty^R(k_y))$
    on `Ny` momenta (using `"APBC"` by default to avoid exact divergence at $k_y = 0$)
    and inverse-Fourier transforms to real space, exhibiting the analytical $\ln(y)/y$
    algebraic tail of chiral GfPEPS (`1405.0447` App. C).
    """
    spec = state.cylinder_entanglement_spectrum(
        Ny, n_doublings=n_doublings, bc_y=bc_y, reg=reg
    )
    chi = state.chi
    Sig_R = spec["Sigma_N"][:, chi:, chi:]  # (Ny, chi, chi)
    # Build Hermitian -i * H_R(ky) = log((I - i Sig_R)/(I + i Sig_R)) via eigh
    H_sig = -1.0j * Sig_R
    H_sig = 0.5 * (H_sig + H_sig.conj().mT)
    ev, U = jnp.linalg.eigh(H_sig)
    ev_c = jnp.clip(ev, -1.0 + 1e-13, 1.0 - 1e-13)
    h_vals = jnp.log((1.0 + ev_c) / (1.0 - ev_c))
    H_R_k = 1.0j * ((U * h_vals[:, None, :]) @ U.conj().mT)  # anti-Hermitian H_R(ky)
    H_R_y = jnp.fft.ifft(H_R_k, axis=0)
    if bc_y == "APBC":
        y = jnp.arange(int(Ny), dtype=jnp.float64)
        H_R_y = H_R_y * jnp.exp(1.0j * jnp.pi * y / int(Ny))[:, None, None]
    # Return Frobenius / absolute magnitude per distance y = 0..Ny-1
    if chi == 1:
        return jnp.abs(H_R_y[:, 0, 0])
    return jnp.linalg.norm(H_R_y, axis=(-2, -1))


# ---------------------------------------------------------------------------
# 4. Variational GfPEPS optimization reusing gaussianx.minimizers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GfPEPSOptimizationResult:
    """Result container returned by :func:`optimize_gfpeps_ground` and :func:`fit_gfpeps_covariance`."""

    state: GaussianFPEPS
    objective: float
    energy_per_site: float
    entropy_per_site: float
    residual: float
    steps: int
    converged: bool


def _pack_quaternion_params(
    m: int, key: Array, *, pure: bool, scale: float = 0.25
) -> tuple[Array, ...]:
    """Initialize unconstrained quaternionic generator parameters for Sp(m) x [-1, 1]^m."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    # Anti-Hermitian quaternion generator X = X_r + i X_i + j X_j + k X_k
    X_r = scale * jax.random.normal(k1, (m, m), dtype=jnp.float64)
    X_i = scale * jax.random.normal(k2, (m, m), dtype=jnp.float64)
    X_j = scale * jax.random.normal(k3, (m, m), dtype=jnp.float64)
    X_k = scale * jax.random.normal(k4, (m, m), dtype=jnp.float64)
    if pure:
        return (X_r, X_i, X_j, X_k)
    theta = 1.5 + 0.3 * jax.random.normal(k5, (m,), dtype=jnp.float64)
    return (X_r, X_i, X_j, X_k, theta)


def random_quaternion_gfpeps(
    chi: int,
    key: Array,
    *,
    dim: int = 2,
    pure: bool = True,
    scale: float = 0.25,
    reg: float = 1e-12,
) -> GaussianFPEPS:
    r"""Sample a deterministic random particle-number-conserving traceless quaternionic GfPEPS ($f = 2$, even $\chi$)."""
    if chi % 2 != 0 or chi < 2:
        raise ValueError(f"Quaternionic GfPEPS requires even chi >= 2, got {chi}.")
    m = 1 + dim * (chi // 2)
    params = _pack_quaternion_params(m, key, pure=pure, scale=scale)
    return _quaternion_gfpeps_from_chart(params, dim=dim, pure=pure, reg=reg)


def _quaternion_gfpeps_from_chart(
    params: tuple[Array, Array, Array, Array] | tuple[Array, Array, Array, Array, Array],
    *,
    dim: int = 2,
    pure: bool = True,
    reg: float = 1e-10,
) -> GaussianFPEPS:
    """Map unconstrained Sp(m) Lie-algebra parameters to a valid quaternionic `GaussianFPEPS`."""
    if pure:
        X_r, X_i, X_j, X_k = params  # type: ignore[misc]
        theta = None
    else:
        X_r, X_i, X_j, X_k, theta = params  # type: ignore[misc]
    m = X_r.shape[0]
    # Enforce anti-Hermitian quaternionic structure: X_r skew, X_{i,j,k} symmetric
    Sr = 0.5 * (X_r - X_r.T)
    Si = 0.5 * (X_i + X_i.T)
    Sj = 0.5 * (X_j + X_j.T)
    Sk = 0.5 * (X_k + X_k.T)
    X_c = quaternion_to_complex_matrix(Sr, Si, Sj, Sk)  # (2m, 2m) anti-Hermitian
    U_c = jax.scipy.linalg.expm(X_c)  # in Sp(m) subset U(2m)!

    # Canonical diagonal anti-Hermitian quaternionic matrix i * diag(w_1, ..., w_m):
    # In 2x2 complex rep, i * w_a is diag(+i w_a, -i w_a)!
    if theta is None:
        w = jnp.ones((m,), dtype=jnp.float64)
    else:
        w = jnp.tanh(theta)
    diag_c = jnp.stack([1.0j * w, -1.0j * w], axis=-1).reshape(2 * m)
    M_c = (U_c * diag_c[None, :]) @ U_c.conj().T
    M_c = 0.5 * (M_c - M_c.conj().T)

    # Permute complex modes to standard (L..L, R..R, U..U, D..D) order matching virtual_bond_covariance_k
    n_virt_c = 2 * m - 2
    k_half = n_virt_c // (2 * dim)
    chi = 2 * k_half
    perm: list[int] = [0, 1]
    offset = 2
    for _ in range(dim):
        perm.extend(offset + 2 * a for a in range(k_half))
        perm.extend(offset + 2 * a + 1 for a in range(k_half))
        offset += 2 * k_half
    idx = jnp.asarray(perm, dtype=jnp.int32)
    M_c_ord = M_c[idx, :][:, idx]
    I2 = jnp.eye(2, dtype=jnp.float64)
    w2 = jnp.array([[0.0, 1.0], [-1.0, 0.0]], dtype=jnp.float64)
    M = jnp.kron(M_c_ord.real, I2) + jnp.kron(M_c_ord.imag, w2)
    M = 0.5 * (M - M.T)
    return GaussianFPEPS(M=M, n_phys=2, chi=chi, dim=dim, pure=pure, reg=reg)


def _quaternion_chart_from_state(state: GaussianFPEPS, *, pure: bool) -> tuple:
    """Extract initial Sp(m) chart coordinates from an existing quaternionic `GaussianFPEPS` (or near-identity lift)."""
    m = 1 + state.dim * (state.chi // 2)
    # Build inverse permutation from standard (L..L, R..R, U..U, D..D) to quaternion-interleaved complex basis
    # Check if state already satisfies M = Re(M_c) x I2 + Im(M_c) x w2:
    M_np = np.asarray(state.M, dtype=np.float64)
    M_c_ord = M_np[0::2, 0::2] + 1.0j * M_np[0::2, 1::2]
    k_half = state.chi // 2
    perm: list[int] = [0, 1]
    offset = 2
    for _ in range(state.dim):
        perm.extend(offset + 2 * a for a in range(k_half))
        perm.extend(offset + 2 * a + 1 for a in range(k_half))
        offset += 2 * k_half
    inv_perm = np.argsort(perm)
    M_c = M_c_ord[inv_perm, :][:, inv_perm]
    # Diagonalize -i M_c inside Sp(m) using symplectic pairs:
    # Check if M_c is non-trivial; extract U_c such that M_c = U_c diag(+i w, -i w) U_c^dag
    # Symplectic J = kron(I_m, [[0, 1], [-1, 0]]): U in Sp(m) satisfies U^* = J U J^T!
    J_sp = np.kron(np.eye(m), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    H_c = -1.0j * M_c
    H_c = 0.5 * (H_c + H_c.conj().T)
    evals, evecs = np.linalg.eigh(H_c)
    # Positive eigenvalues are the last m entries (with Kramers partners -evals = J v^*)
    w_pos = np.clip(evals[m:], 0.0, 1.0 - 1e-7)
    # Build symplectic orthonormal basis [v_a, J v_a^*]
    pos_vecs = evecs[:, m:]
    # Orthonormalize pairs against previous pairs cleanly
    basis = np.zeros((2 * m, 2 * m), dtype=np.complex128)
    for a in range(m):
        v = pos_vecs[:, a].copy()
        for prev in range(2 * a):
            v -= np.vdot(basis[:, prev], v) * basis[:, prev]
        v /= np.linalg.norm(v)
        v_partner = J_sp @ v.conj()
        v_partner -= np.vdot(v, v_partner) * v
        v_partner /= np.linalg.norm(v_partner)
        basis[:, 2 * a] = v
        basis[:, 2 * a + 1] = v_partner
    # Logarithm of U = basis in Sp(m): via eigendecomposition of unitary U!
    u_vals, u_vecs = np.linalg.eig(basis)
    log_vals = 1.0j * np.angle(u_vals)
    X_c = (u_vecs * log_vals[None, :]) @ u_vecs.conj().T
    X_c = 0.5 * (X_c - X_c.conj().T)
    # Extract quaternion components (X_r, X_i, X_j, X_k) from 2x2 blocks of X_c
    X_blk = X_c.reshape(m, 2, m, 2).swapaxes(1, 2)  # (m, m, 2, 2)
    X_r = jnp.asarray(0.5 * (X_blk[:, :, 0, 0].real + X_blk[:, :, 1, 1].real), dtype=jnp.float64)
    X_i = jnp.asarray(0.5 * (X_blk[:, :, 0, 0].imag - X_blk[:, :, 1, 1].imag), dtype=jnp.float64)
    X_j = jnp.asarray(0.5 * (X_blk[:, :, 0, 1].real - X_blk[:, :, 1, 0].real), dtype=jnp.float64)
    X_k = jnp.asarray(0.5 * (X_blk[:, :, 0, 1].imag + X_blk[:, :, 1, 0].imag), dtype=jnp.float64)
    if pure:
        return (X_r, X_i, X_j, X_k)
    theta = jnp.arctanh(jnp.asarray(np.clip(w_pos, 1e-6, 1.0 - 1e-6), dtype=jnp.float64))
    return (X_r, X_i, X_j, X_k, theta)


def optimize_gfpeps_ground(
    hamiltonian_k_fn: Callable[[Array, Array], Array],
    init_state: GaussianFPEPS,
    *,
    nkx: int = 10,
    nky: int | None = None,
    bc: Literal["PBC", "APBC"] = "PBC",
    T: float = 0.0,
    pure: bool | None = None,
    symmetry: Literal["none", "quaternion"] = "none",
    method: Literal["lbfgs", "riemannian_bb"] = "lbfgs",
    interaction_energy_fn: Callable[[Array], Array] | None = None,
    gtol: float = 1e-7,
    max_steps: int = 400,
    memory: int = 15,
    reg: float = 1e-10,
) -> GfPEPSOptimizationResult:
    r"""Variationally minimize a 1D or 2D GfPEPS ground-state energy or finite-$T$ free energy via :mod:`gaussianx.minimizers`.

    Parameters
    ----------
    hamiltonian_k_fn : callable
        Function `(kx, ky) -> h_maj_k` (or `(kx,) -> h_maj_k` in 1D) returning the
        Majorana-basis Bloch Hamiltonian matrix (as produced by
        :func:`dirac_to_majorana_hamiltonian_k` or :func:`bdg_to_majorana_hamiltonian_k`).
    init_state : GaussianFPEPS
        Initial variational GfPEPS state fixing `(n_phys, chi, dim)`.
    nkx, nky : int, optional
        Brillouin-zone momentum grid size (default `10 x 10`).
    bc : {"PBC", "APBC"}, optional
        Momentum grid boundary condition (default `"PBC"`).
    T : float, optional
        Temperature $T \ge 0$ for free-energy minimization $F = E - T S$ (default `0.0`).
    pure : bool or None, optional
        Override purity constraint (defaults to `init_state.pure` when `T == 0.0`, else `False`).
    symmetry : {"none", "quaternion"}, optional
        - `"none"` (default): general $\mathrm{SO}(2 n_{\mathrm{tot}})$ fiducial parametrization.
        - `"quaternion"`: exact particle-number-conserving traceless $\mathrm{Sp}(1 + d\chi/2)$
          parametrization (`1308.0316` SM Sec. VI) for $f = 2$ and even $\chi$.
    method : {"lbfgs", "riemannian_bb"}, optional
        Optimizer from :mod:`gaussianx.minimizers` (default `"lbfgs"`).
    interaction_energy_fn : callable or None, optional
        Optional Hartree–Fock / Bogoliubov Wick interaction energy functional `G_k -> E_int_per_site`.
    gtol : float, optional
        Gradient tolerance (default `1e-7`).
    max_steps : int, optional
        Maximum optimizer iterations (default `400`).
    memory : int, optional
        L-BFGS history size (default `15`).
    reg : float, optional
        Schur-solve Tikhonov regularization during optimization (default `1e-10`).
    """
    is_pure = (init_state.pure if T <= 0.0 else False) if pure is None else bool(pure)
    ny = nkx if nky is None else nky
    shift = 0.0 if bc == "PBC" else 0.5
    kx_1d = 2.0 * jnp.pi * (jnp.arange(int(nkx), dtype=jnp.float64) + shift) / int(nkx)
    if init_state.dim == 1:
        kx = kx_1d
        ky = None
        h_maj_k = hamiltonian_k_fn(kx, None)
    else:
        ky_1d = 2.0 * jnp.pi * (jnp.arange(int(ny), dtype=jnp.float64) + shift) / int(ny)
        kx, ky = jnp.meshgrid(kx_1d, ky_1d, indexing="ij")
        h_maj_k = hamiltonian_k_fn(kx, ky)

    def _state_objective(st: GaussianFPEPS) -> Array:
        G_k = st.bloch_covariance(kx, ky, reg=reg)
        tr_const = jnp.trace(h_maj_k, axis1=-2, axis2=-1)
        tr_cov = jnp.einsum("...ij,...ji->...", h_maj_k, G_k)
        E_site = jnp.mean(jnp.real(tr_const + 1.0j * tr_cov))
        if interaction_energy_fn is not None:
            E_site = E_site + interaction_energy_fn(G_k)
        if T <= 0.0:
            return E_site
        S_site = GaussianFPEPS.entropy_from_bloch(G_k, units="nats")
        return E_site - jnp.asarray(T, dtype=jnp.float64) * S_site

    if method == "riemannian_bb" and symmetry == "none":
        st0 = GaussianFPEPS(
            M=init_state.M.astype(jnp.float64),
            n_phys=init_state.n_phys,
            chi=init_state.chi,
            dim=init_state.dim,
            pure=is_pure,
            reg=reg,
        )
        prob = ManifoldProblem.from_state(_state_objective, st0)
        solver = RiemannianBB(tol=gtol, max_steps=max_steps)
        res = solver.minimize(prob, st0)
        opt_state = res.value
        obj = float(res.objective)
        residual = float(res.residual)
        steps = int(res.steps)
        converged = bool(res.converged)
    elif symmetry == "quaternion":
        if init_state.n_phys != 2 or init_state.chi % 2 != 0:
            raise ValueError(
                f"symmetry='quaternion' requires n_phys=2 and even chi, got ({init_state.n_phys}, {init_state.chi})."
            )
        p0 = _quaternion_chart_from_state(init_state, pure=is_pure)

        def _loss_q(params):
            st = _quaternion_gfpeps_from_chart(
                params, dim=init_state.dim, pure=is_pure, reg=reg
            )
            return _state_objective(st)

        sol = jax.jit(lambda x: lbfgs(_loss_q, x, gtol=gtol, max_steps=max_steps, memory=memory))(p0)
        opt_state = _quaternion_gfpeps_from_chart(
            sol.x, dim=init_state.dim, pure=is_pure, reg=init_state.reg
        )
        obj = float(sol.value)
        residual = float(sol.gradient)
        steps = int(sol.steps)
        converged = bool(sol.converged)
    else:
        # General Lie-algebra SO(2 n_tot) chart: M(K) = exp(S) M0 exp(-S) (pure) or exp(S) diag(tanh theta) exp(-S) (mixed)
        n2 = init_state.n_total_majoranas
        M0 = init_state.M.astype(jnp.float64)
        if is_pure:
            K0 = jnp.zeros((n2, n2), dtype=jnp.float64)

            def _state_from_K(K: Array) -> GaussianFPEPS:
                S = 0.5 * (K - K.T)
                O = jax.scipy.linalg.expm(S)
                M = O @ M0 @ O.T
                M = 0.5 * (M - M.T)
                return GaussianFPEPS(
                    M=M,
                    n_phys=init_state.n_phys,
                    chi=init_state.chi,
                    dim=init_state.dim,
                    pure=True,
                    reg=reg,
                )

            sol = jax.jit(
                lambda x: lbfgs(lambda k: _state_objective(_state_from_K(k)), x, gtol=gtol, max_steps=max_steps, memory=memory)
            )(K0)
            opt_state = _state_from_K(sol.x)
        else:
            # Mixed general chart: K in so(2n) + spectral angles theta in R^n
            evals, _ = np.linalg.eigh(1.0j * np.asarray(M0))
            w_init = np.clip(evals[n2 // 2 :], 1e-4, 1.0 - 1e-4)
            K0 = jnp.zeros((n2, n2), dtype=jnp.float64)
            theta0 = jnp.arctanh(jnp.asarray(w_init, dtype=jnp.float64))

            def _state_from_Kt(kt: tuple[Array, Array]) -> GaussianFPEPS:
                K, th = kt
                M = fiducial_cm_from_generator(K, spectral_angles=th)
                return GaussianFPEPS(
                    M=M,
                    n_phys=init_state.n_phys,
                    chi=init_state.chi,
                    dim=init_state.dim,
                    pure=False,
                    reg=reg,
                )

            sol = jax.jit(
                lambda x: lbfgs(lambda kt: _state_objective(_state_from_Kt(kt)), x, gtol=gtol, max_steps=max_steps, memory=memory)
            )((K0, theta0))
            opt_state = _state_from_Kt(sol.x)
        opt_state = GaussianFPEPS(
            M=opt_state.M,
            n_phys=opt_state.n_phys,
            chi=opt_state.chi,
            dim=opt_state.dim,
            pure=is_pure,
            reg=init_state.reg,
        )
        obj = float(sol.value)
        residual = float(sol.gradient)
        steps = int(sol.steps)
        converged = bool(sol.converged)

    G_opt = opt_state.bloch_covariance(kx, ky, reg=reg)
    E_opt = float(
        jnp.mean(
            jnp.real(
                jnp.trace(h_maj_k, axis1=-2, axis2=-1)
                + 1.0j * jnp.einsum("...ij,...ji->...", h_maj_k, G_opt)
            )
        )
    )
    if interaction_energy_fn is not None:
        E_opt += float(interaction_energy_fn(G_opt))
    S_opt = float(GaussianFPEPS.entropy_from_bloch(G_opt, units="nats"))
    return GfPEPSOptimizationResult(
        state=opt_state,
        objective=obj,
        energy_per_site=E_opt,
        entropy_per_site=S_opt,
        residual=residual,
        steps=steps,
        converged=converged,
    )


def fit_gfpeps_covariance(
    target_G_k: Array,
    init_state: GaussianFPEPS,
    *,
    bc: Literal["PBC", "APBC"] = "PBC",
    symmetry: Literal["none", "quaternion"] = "quaternion",
    pure: bool = False,
    p_norm: float = 8.0,
    gtol: float = 1e-7,
    max_steps: int = 500,
    memory: int = 20,
    reg: float = 1e-10,
) -> tuple[GaussianFPEPS, float]:
    r"""Fit a GfPEPS to a target momentum-space covariance $G_{\mathrm{ex}}(\mathbf{k})$ (`1308.0316` Fig. 3a).

    Minimizes a smooth $L_p$-norm surrogate of $\delta = \max_{\mathbf{k}} \|G_{\mathrm{ex}}(\mathbf{k}) - G_{\mathrm{GFPEPS}}(\mathbf{k})\|_{\mathrm{tr}}$
    using :func:`gaussianx.minimizers.lbfgs`, returning `(opt_state, max_trace_dist)`.
    """
    nkx, nky = target_G_k.shape[0], target_G_k.shape[1]
    shift = 0.0 if bc == "PBC" else 0.5
    kx_1d = 2.0 * jnp.pi * (jnp.arange(nkx, dtype=jnp.float64) + shift) / nkx
    ky_1d = 2.0 * jnp.pi * (jnp.arange(nky, dtype=jnp.float64) + shift) / nky
    kx, ky = jnp.meshgrid(kx_1d, ky_1d, indexing="ij")
    target = jnp.asarray(target_G_k, dtype=jnp.complex128)

    def _dist_loss(st: GaussianFPEPS, p_val: float) -> Array:
        G_k = st.bloch_covariance(kx, ky, reg=reg)
        diff = target - G_k
        frob_sq = jnp.sum(diff.real ** 2 + diff.imag ** 2, axis=(-2, -1))
        d_k = 2.0 * jnp.sqrt(frob_sq + 1e-24)
        p_exp = jnp.asarray(p_val, dtype=jnp.float64)
        return jnp.mean(d_k ** p_exp) ** (1.0 / p_exp)

    if symmetry == "quaternion":
        p0 = _quaternion_chart_from_state(init_state, pure=pure)

        def _make_loss_q(pv: float):
            def _loss_q(params):
                return _dist_loss(
                    _quaternion_gfpeps_from_chart(params, dim=init_state.dim, pure=pure, reg=reg),
                    pv,
                )
            return _loss_q

        # Two-stage L2 warm-start followed by L_p minimax refinement via minimizers.lbfgs
        stages = (2.0, float(p_norm)) if float(p_norm) > 2.5 else (float(p_norm),)
        p_cur = p0
        for pv in stages:
            sol = jax.jit(
                lambda x, fn=_make_loss_q(pv): lbfgs(fn, x, gtol=gtol, max_steps=max_steps, memory=memory)
            )(p_cur)
            p_cur = sol.x
        opt_state = _quaternion_gfpeps_from_chart(
            p_cur, dim=init_state.dim, pure=pure, reg=init_state.reg
        )
    else:
        n2 = init_state.n_total_majoranas
        K0 = jnp.zeros((n2, n2), dtype=jnp.float64)
        M0 = init_state.M.astype(jnp.float64)
        if pure:
            def _st(K):
                S = 0.5 * (K - K.T)
                O = jax.scipy.linalg.expm(S)
                M = 0.5 * (O @ M0 @ O.T - (O @ M0 @ O.T).T)
                return GaussianFPEPS(M=M, n_phys=init_state.n_phys, chi=init_state.chi, dim=init_state.dim, pure=True, reg=reg)

            sol = jax.jit(
                lambda x: lbfgs(lambda k: _dist_loss(_st(k), float(p_norm)), x, gtol=gtol, max_steps=max_steps, memory=memory)
            )(K0)
            opt_state = _st(sol.x)
        else:
            evals, _ = np.linalg.eigh(1.0j * np.asarray(M0))
            w_init = np.clip(evals[n2 // 2 :], 1e-4, 1.0 - 1e-4)
            theta0 = jnp.arctanh(jnp.asarray(w_init, dtype=jnp.float64))

            def _st_m(kt):
                K, th = kt
                M = fiducial_cm_from_generator(K, spectral_angles=th)
                return GaussianFPEPS(M=M, n_phys=init_state.n_phys, chi=init_state.chi, dim=init_state.dim, pure=False, reg=reg)

            sol = jax.jit(
                lambda x: lbfgs(lambda kt: _dist_loss(_st_m(kt), float(p_norm)), x, gtol=gtol, max_steps=max_steps, memory=memory)
            )((K0, theta0))
            opt_state = _st_m(sol.x)

    # Exact max_k trace norm distance
    G_opt = opt_state.bloch_covariance(kx, ky, reg=reg)
    svals = jnp.linalg.svd(target - G_opt, compute_uv=False)
    max_delta = float(jnp.max(jnp.sum(svals, axis=-1)))
    return opt_state, max_delta


# ---------------------------------------------------------------------------
# 5. Exact finite-cluster Fock-space projection cross-check
# ---------------------------------------------------------------------------


def fock_project_gfpeps(
    state: GaussianFPEPS,
    Lx: int,
    Ly: int = 1,
    *,
    bc_x: Literal["PBC", "APBC"] = "APBC",
    bc_y: Literal["PBC", "APBC"] = "APBC",
) -> tuple[Array, Array]:
    r"""Exact Hilbert-space Fock projection of a small pure GfPEPS via :class:`gaussianx.fock.FermionFock`.

    Independently lifts the direct-sum fiducial state $\bigotimes_{\mathbf{r}} |\Psi_1\rangle_{\mathbf{r}}$
    into the full fermionic Fock space $\mathcal{H}_{\mathrm{phys}} \otimes \mathcal{H}_{\mathrm{virt}}$
    using :func:`gaussianx.fock.state_vector`, explicitly applies every virtual Majorana
    bond projector $\frac{1}{2}(1 + i s_b c_{r,L} c_{r+\hat x,R})$ and
    $\frac{1}{2}(1 + i s_b c_{r,U} c_{r+\hat y,D})$ (with $s_b = -1$ on `"APBC"`
    wrap-around bonds), normalizes the projected state, and measures the physical
    Majorana covariance matrix directly in Fock space.

    Practical for small verification clusters with total Dirac modes
    $N_{\mathrm{sites}}(f + d\chi) \le 14$ (for example $2 \times 2$ with $f = 1, \chi = 1$,
    giving $12$ Dirac modes and $\dim \mathcal{H} = 4096$).

    Returns `(Gamma_fock_kw, proj_norm)` where `Gamma_fock_kw` is the physical Majorana
    covariance in Kraus–Wahl order (directly comparable to
    :meth:`GaussianFPEPS.realspace_covariance`) and `proj_norm` is the Euclidean norm
    of the projected state before normalization.
    """
    lx = int(Lx)
    ly = 1 if state.dim == 1 else int(Ly)
    n_sites = lx * ly
    f = state.n_phys
    v_dirac = state.dim * state.chi  # virtual Dirac modes per site
    n_phys_tot = n_sites * f
    n_virt_tot = n_sites * v_dirac
    n_tot = n_phys_tot + n_virt_tot
    if n_tot > 14:
        raise ValueError(
            f"Exact Fock projection requires <= 14 total Dirac modes, got {n_tot}."
        )

    # Order all n_tot Dirac modes as: [all physical modes (site-major), all virtual modes (site-major)].
    # Build the direct-sum fiducial Majorana CM in Kraus-Wahl convention for this mode ordering:
    p = 2 * f
    M_np = np.asarray(state.M, dtype=np.float64)
    A_np = M_np[:p, :p]
    B_np = M_np[:p, p:]
    D_np = M_np[p:, p:]
    I_s = np.eye(n_sites, dtype=np.float64)
    Gamma_kw_tot = np.block(
        [
            [np.kron(I_s, A_np), np.kron(I_s, B_np)],
            [-np.kron(I_s, B_np.T), np.kron(I_s, D_np)],
        ]
    )
    # Convert Kraus-Wahl interleaved -> NOTATION.md blocked Majorana (a1 = +c1, a2 = -c2) -> FermionGaussian!
    g11 = Gamma_kw_tot[0::2, 0::2]
    g12 = -Gamma_kw_tot[0::2, 1::2]
    g21 = -Gamma_kw_tot[1::2, 0::2]
    g22 = Gamma_kw_tot[1::2, 1::2]
    Gamma_m = jnp.asarray(np.block([[g11, g12], [g21, g22]]), dtype=jnp.float64)
    from ..fock import FermionFock, state_vector
    from ..gaussian.fermions import nambu_covariance

    fg_tot = FermionGaussian(nambu_covariance(Gamma_m))
    space = FermionFock(n_tot)
    psi = state_vector(fg_tot, space)

    # Build Kraus-Wahl Majorana operators on FermionFock(n_tot):
    # FermionFock.majorana_ops gives a1 = c + c^d, a2 = i(c^d - c), so Kraus-Wahl has c1 = +a1, c2 = -a2!
    # Apply bond projectors matrix-free using sparse bit-flip operations? For n_tot <= 12 (dim <= 4096),
    # matrix-free Majorana action c_m |psi> is O(dim) and takes < 1 ms even at n_tot = 14!
    dim_h = 1 << n_tot
    states = np.arange(dim_h, dtype=np.int64)

    def _apply_kw_majorana(vec: np.ndarray, mode_idx: int, which: int) -> np.ndarray:
        """Apply Kraus-Wahl Majorana c_{mode_idx, which} (which=0 -> a1 = c+c^d, which=1 -> -a2 = -i(c^d-c)) in O(2^N)."""
        bit_pos = n_tot - 1 - mode_idx
        bit = 1 << bit_pos
        # JW parity of modes k < mode_idx (bits strictly above bit_pos)
        occ_before = states >> (bit_pos + 1)
        # Fast popcount mod 2 for <= 14 bits:
        par = occ_before ^ (occ_before >> 8)
        par ^= par >> 4
        par ^= par >> 2
        par ^= par >> 1
        jw = np.where((par & 1) == 1, -1.0, 1.0)
        flipped = states ^ bit
        has_occ = (states & bit) != 0
        # c_m |n> has coeff jw when has_occ (maps state -> state^bit, so out[state^bit] += jw * vec[state])
        # Equivalently: out[s] gets contribution from s_src = s ^ bit!
        # Wait: (c^d + c)|n>: if n_m=0 -> c^d gives +jw|n^bit>; if n_m=1 -> c gives +jw|n^bit>.
        # So for which=0 (c1 = c^d + c): out[s] = jw[s] * vec[s ^ bit]!
        # For which=1 (c2 = -i(c^d - c)):
        #   if s_src has bit=0 (s has bit=1): c^d acts -> coeff = -i * jw[s]
        #   if s_src has bit=1 (s has bit=0): -c acts -> coeff = +i * jw[s]
        if which == 0:
            return jw * vec[flipped]
        phase = np.where(has_occ, -1.0j, 1.0j)
        return (phase * jw) * vec[flipped]

    def _virt_maj(site: int, local_v_idx: int) -> tuple[int, int]:
        dirac_idx = n_phys_tot + site * v_dirac + (local_v_idx // 2)
        return dirac_idx, local_v_idx % 2

    def _site_idx(x: int, y: int) -> int:
        return x * ly + y

    psi_np = np.asarray(psi, dtype=np.complex128)
    chi = state.chi

    # Apply exact bond projectors matching Bravyi's Schur complement Gamma_out = A + B (D - Gamma_in)^{-1} B^T:
    # For [Gamma_in]_{a, b} = +sgn, the projected bond state |omega><omega| has CM omega = -Gamma_in
    # (so omega^{-1} = +omega^T = -Gamma_in), i.e., P = 0.5 * (1 - i * sgn * c_a c_b) = 0.5 * (1 + i * sgn * c_b c_a),
    # matching 1405.0447 Eq. (30) (1 + i c_R c_L) and (1 + i c_D c_U) verbatim.
    def _project_bond(vec: np.ndarray, s1: int, v1: int, s2: int, v2: int, sgn: float) -> np.ndarray:
        m1, w1 = _virt_maj(s1, v1)
        m2, w2 = _virt_maj(s2, v2)
        c2_v = _apply_kw_majorana(vec, m2, w2)
        c1c2_v = _apply_kw_majorana(c2_v, m1, w1)
        return 0.5 * (vec - 1.0j * sgn * c1c2_v)

    for x in range(lx):
        for y in range(ly):
            s1 = _site_idx(x, y)
            if x + 1 < lx:
                s2 = _site_idx(x + 1, y)
                sgn = 1.0
            else:
                s2 = _site_idx(0, y)
                sgn = 1.0 if bc_x == "PBC" else -1.0
            for c in range(chi):
                psi_np = _project_bond(psi_np, s1, c, s2, chi + c, sgn)

    if state.dim == 2:
        for x in range(lx):
            for y in range(ly):
                s1 = _site_idx(x, y)
                if y + 1 < ly:
                    s2 = _site_idx(x, y + 1)
                    sgn = 1.0
                else:
                    s2 = _site_idx(x, 0)
                    sgn = 1.0 if bc_y == "PBC" else -1.0
                for c in range(chi):
                    psi_np = _project_bond(psi_np, s1, 2 * chi + c, s2, 3 * chi + c, sgn)

    proj_norm = float(np.linalg.norm(psi_np))
    if proj_norm < 1e-14:
        raise ValueError(
            f"Projected Fock GfPEPS has zero norm ({proj_norm:.2e}); use APBC or odd lattice size."
        )
    psi_np = psi_np / proj_norm

    # Measure physical Majorana covariance matrix Gamma_fock[a, b] = i * <psi | c_a c_b | psi> (a != b)
    n_pm = 2 * n_phys_tot
    c_psi = [
        _apply_kw_majorana(psi_np, m // 2, m % 2) for m in range(n_pm)
    ]
    Gamma_fock = np.zeros((n_pm, n_pm), dtype=np.float64)
    for a in range(n_pm):
        for b in range(a + 1, n_pm):
            # <psi | c_a c_b | psi> = <c_a psi | c_b psi> since c_a is Hermitian!
            val = float(np.real(1.0j * np.vdot(c_psi[a], c_psi[b])))
            Gamma_fock[a, b] = val
            Gamma_fock[b, a] = -val

    return jnp.asarray(Gamma_fock, dtype=jnp.float64), jnp.asarray(proj_norm, dtype=jnp.float64)


__all__ = [
    "GfPEPSOptimizationResult",
    "boundary_hopping_amplitudes",
    "chiral_p_wave_hamiltonian_k",
    "fit_gfpeps_covariance",
    "flat_band_disorder_gap",
    "fock_project_gfpeps",
    "kraus_critical_asymptotics",
    "kraus_critical_gfpeps",
    "kraus_critical_parent_hamiltonian_k",
    "kraus_gapped_gfpeps",
    "optimize_gfpeps_ground",
    "qwz_chern_hamiltonian_k",
    "qwz_exact_observables",
    "random_quaternion_gfpeps",
    "wahl_analytical_chiral_gfpeps",
    "wahl_chern2_gfpeps",
    "wahl_chiral_superconductor_gfpeps",
    "wahl_frustration_free_hamiltonian_k",
    "wahl_symmetric_chiral_gfpeps",
    "wahl_trivial_gfpeps",
]
