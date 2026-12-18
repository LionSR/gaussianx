r"""Cylindrically symmetric Gaussian-state theory (GST) for dipolar Bose–Einstein condensates (`2002.11298`).

Implements the continuum dipolar BEC model with contact, long-range magnetic
dipole–dipole, and conservative three-body interactions in cylindrical
symmetry $(\rho, \varphi, z)$ for:

- Y. Wang, L. Guo, S. Yi, and T. Shi, *Theory for self-bound states of dipolar
  Bose–Einstein condensates*, *Phys. Rev. Research* **2**, 043074 (2020),
  [`arXiv:2002.11298`](https://arxiv.org/abs/2002.11298).

Key mathematical structure:

- **Zero-aliasing cylindrical dipolar kernel:** Combines an order-$0$ radial
  quasi-discrete Hankel transform (QDHT) DVR on $[0, R_{\max}]$ and $z$-parity-folded
  axial Fourier grid on $[-Z_{\max}, Z_{\max}]$ with exact continuum $(k_\rho, k_z)$
  composite Gauss–Legendre quadrature (`gaussianx.quadrature.QuadratureGrid`) for
  the anisotropic dipolar interaction $U_{m,\mathrm{dd}}(\rho, z; \rho', z')$,
  eliminating radial and axial image-dipole aliasing ($< 10^{-9}$ error on compact boxes).
- **Sphere-$S$ pure bosonic Gaussian chart:** Any time-reversal-invariant pure
  multimode bosonic Gaussian state $(\phi, G_m, F_m)$ is parameterized by real
  $\phi$ and unconstrained symmetric matrices $S_{m,e}, S_{m,o}$ via
  $$G_m = S_m^2, \qquad F_m = S_m \sqrt{I + S_m^2},$$
  evaluated with degeneracy-safe Daleckii–Krein `symmetric_function`. This enforces
  exact symplectic purity $(2G_m + I)^2 - (2F_m)^2 = I$ and maps the fixed-atom-number
  constraint $N = \|\phi\|^2 + \sum_m g_m \mathrm{tr}(G_m)$ onto a Euclidean sphere
  $\|\phi\|^2 + \sum_m g_m \|S_m\|_F^2 = N$.
- **Exact FFT particle-number distribution (PND):** Computes $P(n) = |\langle n | \Psi_{\mathrm{GS}}\rangle|^2$
  via exact Gaussian characteristic functions $\chi(\theta) = \langle e^{i\theta \hat{N}} \rangle$
  for both the exact Eq. (6) state and the opposite-sign Gerry–Knight Eq. (7) convention.
- **Baselines:** Includes the single-mode squeezed-coherent effective GPE (SM3) and
  the extended Gross–Pitaevskii equation (eGPE) with exact dipolar Lee–Huang–Yang
  quantum fluctuations $\mathcal{Q}_5(\varepsilon_{\mathrm{dd}})$.

Use `with jax.enable_x64():` for continuum cylindrical calculations and optimizations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import minimizers
from ..geometry.tangent import symmetric_function
from ..quadrature import QuadratureGrid


# ---------------------------------------------------------------------------
# SI physical constants and dysprosium species presets
# ---------------------------------------------------------------------------

HBAR_SI = 1.054571817e-34
ATOMIC_MASS_UNIT_SI = 1.66053906660e-27
BOHR_MAGNETON_SI = 9.2740100783e-24
MU0_SI = 4.0 * math.pi * 1e-7
BOHR_RADIUS_SI = 5.29177210903e-11
KB_SI = 1.380649e-23
DEFAULT_G3_SI = 6.73e-40 * HBAR_SI  # J * m^6 = 6.73e-40 * hbar m^6/s (Wang et al. 2020)


@dataclass(frozen=True, slots=True)
class DipolarSpecies:
    r"""Physical parameters for a magnetic dipolar Bose gas in natural length unit $L_0$.

    All internal grid calculations use dimensionless units with length unit
    $L_0$ (default $1\,\mu\mathrm{m}$) and energy unit $E_0 = \hbar^2 / (M L_0^2)$,
    so $\hbar^2 / (2M) = 1/2$ and densities are in $L_0^{-3}$.
    """

    name: str
    mass_kg: float
    a_dd_m: float
    g3_si: float = DEFAULT_G3_SI
    length_unit_m: float = 1e-6

    @property
    def a_dd_aB(self) -> float:
        r"""Dipolar length $a_{\mathrm{dd}}$ in Bohr radii $a_B$."""
        return self.a_dd_m / BOHR_RADIUS_SI

    @property
    def energy_unit_J(self) -> float:
        r"""Natural energy unit $E_0 = \hbar^2 / (M L_0^2)$ in Joules."""
        return (HBAR_SI ** 2) / (self.mass_kg * (self.length_unit_m ** 2))

    @property
    def energy_unit_K(self) -> float:
        r"""Natural energy unit $E_0 / k_B$ in Kelvin."""
        return self.energy_unit_J / KB_SI

    @property
    def density_unit_m3(self) -> float:
        r"""Natural density unit $L_0^{-3}$ in $\mathrm{m}^{-3}$."""
        return 1.0 / (self.length_unit_m ** 3)

    @property
    def c_dd(self) -> float:
        r"""Dimensionless dipolar coupling $c_{\mathrm{dd}} = 12\pi a_{\mathrm{dd}} / L_0$."""
        return 12.0 * math.pi * (self.a_dd_m / self.length_unit_m)

    @property
    def g3(self) -> float:
        r"""Dimensionless three-body coupling $g_3 / (E_0 L_0^6)$."""
        return self.g3_si / (self.energy_unit_J * (self.length_unit_m ** 6))

    def g0_from_eps_dd(self, eps_dd: float) -> float:
        r"""Dimensionless contact coupling $g_0 = c_{\mathrm{dd}} / (3 \varepsilon_{\mathrm{dd}})$."""
        return self.c_dd / (3.0 * float(eps_dd))

    def g0_from_as_aB(self, a_s_aB: float) -> float:
        r"""Dimensionless contact coupling $g_0 = 4\pi a_s / L_0$ from $a_s$ in Bohr radii."""
        return 4.0 * math.pi * (float(a_s_aB) * BOHR_RADIUS_SI / self.length_unit_m)

    def eps_dd_from_as_aB(self, a_s_aB: float) -> float:
        r"""Relative dipolar strength $\varepsilon_{\mathrm{dd}} = a_{\mathrm{dd}} / a_s$."""
        return self.a_dd_aB / float(a_s_aB)

    @classmethod
    def dy164(
        cls,
        *,
        mu_bohr: float = 9.93,
        a_dd_aB: float | None = None,
        g3_si: float = DEFAULT_G3_SI,
        length_unit_m: float = 1e-6,
    ) -> "DipolarSpecies":
        r"""Preset for $^{164}\mathrm{Dy}$ ($\mu = 9.93\,\mu_B$, $a_{\mathrm{dd}} \approx 130.76\,a_B$)."""
        mass = 163.9291748 * ATOMIC_MASS_UNIT_SI
        if a_dd_aB is None:
            mu = float(mu_bohr) * BOHR_MAGNETON_SI
            a_dd_m = MU0_SI * (mu ** 2) * mass / (12.0 * math.pi * (HBAR_SI ** 2))
        else:
            a_dd_m = float(a_dd_aB) * BOHR_RADIUS_SI
        return cls(
            name="164Dy",
            mass_kg=mass,
            a_dd_m=a_dd_m,
            g3_si=float(g3_si),
            length_unit_m=float(length_unit_m),
        )

    @classmethod
    def dy162(
        cls,
        *,
        a_dd_aB: float = 129.0,
        g3_si: float = DEFAULT_G3_SI,
        length_unit_m: float = 1e-6,
    ) -> "DipolarSpecies":
        r"""Preset for $^{162}\mathrm{Dy}$ (default $a_{\mathrm{dd}} = 129\,a_B$ as in Fig. 4 of `2002.11298`)."""
        mass = 161.9267984 * ATOMIC_MASS_UNIT_SI
        return cls(
            name="162Dy",
            mass_kg=mass,
            a_dd_m=float(a_dd_aB) * BOHR_RADIUS_SI,
            g3_si=float(g3_si),
            length_unit_m=float(length_unit_m),
        )


# ---------------------------------------------------------------------------
# Pure-NumPy machine-precision Bessel J_m(x) and zeros (zero SciPy dependency)
# ---------------------------------------------------------------------------


def bessel_jn_array(m: int, x: np.ndarray | float) -> np.ndarray:
    r"""Evaluate integer-order Bessel function $J_m(x)$ to machine precision without SciPy.

    Uses the periodic trapezoidal rule on Hansen's integral representation

    $$
    J_m(x) = \frac{1}{2\pi} \int_0^{2\pi} \cos(x\sin\theta - m\theta)\,d\theta,
    $$

    which converges exponentially to $\sim 10^{-15}$ once the number of angular
    samples satisfies $M \ge 2.2 \max|x| + 48$.
    """
    m_int = int(m)
    if m_int < 0:
        sign = -1.0 if (m_int % 2 == 1) else 1.0
        return sign * bessel_jn_array(-m_int, x)
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.size == 0:
        return np.empty_like(x_arr)
    xmax = float(np.max(np.abs(x_arr)))
    n_ang = max(64, int(math.ceil(2.2 * xmax + 2.0 * m_int)) + 48)
    if n_ang % 2 == 1:
        n_ang += 1
    theta = (2.0 * math.pi / n_ang) * np.arange(n_ang, dtype=np.float64)
    sin_t = np.sin(theta)
    flat = x_arr.ravel()
    out = np.empty_like(flat)
    chunk = 512
    for start in range(0, flat.size, chunk):
        xc = flat[start : start + chunk, None]
        out[start : start + chunk] = np.mean(
            np.cos(xc * sin_t[None, :] - m_int * theta[None, :]), axis=1
        )
    return out.reshape(x_arr.shape)


def bessel_jn_zeros(m: int, n: int) -> np.ndarray:
    r"""First $n$ positive zeros $\alpha_{m,1} < \dots < \alpha_{m,n}$ of $J_m(x)$ to $\sim 10^{-14}$.

    Initializes from McMahon's asymptotic expansion and refines with 7 Newton steps
    using $J_m'(x) = \frac{m}{x} J_m(x) - J_{m+1}(x)$.
    """
    m_int = int(m)
    n_int = int(n)
    if m_int < 0 or n_int < 1:
        raise ValueError(f"Require m >= 0 and n >= 1, got m={m}, n={n}.")
    k = np.arange(1, n_int + 1, dtype=np.float64)
    beta = (k + 0.5 * m_int - 0.25) * math.pi
    mu = 4.0 * m_int * m_int
    x = (
        beta
        - (mu - 1.0) / (8.0 * beta)
        - 4.0 * (mu - 1.0) * (7.0 * mu - 31.0) / (3.0 * ((8.0 * beta) ** 3))
    )
    for _ in range(7):
        jm = bessel_jn_array(m_int, x)
        jmp1 = bessel_jn_array(m_int + 1, x)
        djm = (m_int / x) * jm - jmp1
        x = x - jm / djm
    return x


# ---------------------------------------------------------------------------
# Cylindrical QDHT + z-parity DVR grid with exact continuum-k dipolar kernel
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class CylindricalDipolarGrid:
    r"""Cylindrical QDHT $\times$ $z$-parity DVR discretization with exact dipolar kernel.

    Represents axisymmetric fields $\phi_0(\rho, z)$ (even in $z$) and azimuthal
    correlation blocks $(G_m, F_m)$ for $m = 0, \dots, m_{\max}$ split into even and
    odd $z$-parity sectors on the positive half-axis $z > 0$. Each parity block has
    spatial dimension $D = N_\rho N_{z,\mathrm{half}}$.
    """

    rho: Array  # (Nr,) radial QDHT nodes in (0, R_max)
    z_pos: Array  # (Nz_half,) positive axial midpoint nodes in (0, Z_max)
    w_r: Array  # (Nr,) radial quadrature weights for \int_0^R rho d rho
    W: Array  # (D,) 2D half-axis weights 2 * w_r * dz (so sum |\tilde{phi}|^2 = N_c)
    K_e: Array  # (m_max + 1, D, D) even-z kinetic matrices
    K_o: Array  # (m_max + 1, D, D) odd-z kinetic matrices
    U_dd_e: Array  # (2*m_max + 1, D, D) even-z dipolar kernels (unit c_dd)
    U_dd_o: Array  # (2*m_max + 1, D, D) odd-z dipolar kernels (unit c_dd)
    U_c: Array  # (D, D) contact interaction matrix (unit g_0)
    c3_base: Array  # (D,) three-body weight factor 1 / ((2 pi)^2 W^2)
    T0: Array  # (Nr, Nr) orthogonal m=0 Hankel matrix
    alpha0: Array  # (Nr,) first Nr zeros of J_0
    J1_alpha0: Array  # (Nr,) J_1(alpha0)
    eval_r0: Array  # (Nr,) spectral evaluator mapping radial DVR to f(rho=0)
    eval_z0_e: Array  # (Nz_half,) spectral evaluator mapping even-z DVR to f(z=0)
    Nr: int = field(metadata={"static": True})
    Nz_half: int = field(metadata={"static": True})
    m_max: int = field(metadata={"static": True})
    R_max: float = field(metadata={"static": True})
    Z_max: float = field(metadata={"static": True})
    dz: float = field(metadata={"static": True})

    @property
    def D(self) -> int:
        r"""Spatial dimension $D = N_\rho N_{z,\mathrm{half}}$ of one parity block."""
        return self.Nr * self.Nz_half

    @classmethod
    def create(
        cls,
        Nr: int = 14,
        Nz_half: int = 18,
        R_max: float = 0.65,
        Z_max: float = 3.6,
        *,
        m_max: int = 0,
    ) -> "CylindricalDipolarGrid":
        r"""Construct a cylindrical QDHT $\times$ $z$-parity grid with zero-aliasing dipolar kernels.

        Parameters
        ----------
        Nr : int, optional
            Number of radial QDHT nodes on $(0, R_{\max})$.
        Nz_half : int, optional
            Number of positive-axis axial nodes on $(0, Z_{\max})$ (total axial
            grid points $N_z = 2 N_{z,\mathrm{half}}$ on $[-Z_{\max}, Z_{\max}]$).
        R_max, Z_max : float, optional
            Radial and axial domain extents in length units $L_0$ (default $\mu\mathrm{m}$).
        m_max : int, optional
            Maximum azimuthal angular-momentum channel $|m| \le m_{\max}$ (default `0`).
        """
        nr = int(Nr)
        nzh = int(Nz_half)
        mm = int(m_max)
        rmax = float(R_max)
        zmax = float(Z_max)
        if nr < 4 or nzh < 4 or mm < 0 or rmax <= 0.0 or zmax <= 0.0:
            raise ValueError("Invalid cylindrical grid dimensions or extents.")

        zeros0 = bessel_jn_zeros(0, nr + 1)
        alpha0, S0 = zeros0[:nr], float(zeros0[nr])
        rho = rmax * alpha0 / S0
        J1_0 = bessel_jn_array(1, alpha0)
        w_r = 2.0 * (rmax ** 2) / ((S0 ** 2) * (J1_0 ** 2))

        T0_raw = (
            2.0
            * bessel_jn_array(0, np.outer(alpha0, alpha0) / S0)
            / (S0 * np.outer(np.abs(J1_0), np.abs(J1_0)))
        )
        u_s, _, vt_s = np.linalg.svd(0.5 * (T0_raw + T0_raw.T))
        T0 = u_s @ vt_s
        eval_r0 = (math.sqrt(2.0) / (rmax * np.abs(J1_0))) @ T0.T

        K_rho_list = []
        for m in range(mm + 1):
            if m == 0:
                kr_m = alpha0 / rmax
                B_orth = T0
            else:
                zeros_m = bessel_jn_zeros(m, nr)
                kr_m = zeros_m / rmax
                Jm1 = bessel_jn_array(m + 1, zeros_m)
                phi_mat = (math.sqrt(2.0) / (rmax * np.abs(Jm1)))[None, :] * bessel_jn_array(
                    m, np.outer(rho, kr_m)
                )
                B = np.sqrt(w_r)[:, None] * phi_mat
                um, _, vtm = np.linalg.svd(B)
                B_orth = um @ vtm
            Km = B_orth @ np.diag(0.5 * (kr_m ** 2)) @ B_orth.T
            K_rho_list.append(0.5 * (Km + Km.T))

        nz = 2 * nzh
        dz = 2.0 * zmax / nz
        z_full = (np.arange(nz, dtype=np.float64) - nzh + 0.5) * dz
        z_pos = z_full[nzh:]
        kz_d = 2.0 * math.pi * np.fft.fftfreq(nz, d=dz)
        Fz = np.exp(-1j * np.outer(kz_d, z_full)) / math.sqrt(nz)
        K_z_full = (Fz.conj().T @ np.diag(0.5 * (kz_d ** 2)) @ Fz).real
        K_z_full = 0.5 * (K_z_full + K_z_full.T)

        P_even = np.zeros((nz, nzh), dtype=np.float64)
        P_odd = np.zeros((nz, nzh), dtype=np.float64)
        inv_rt2 = 1.0 / math.sqrt(2.0)
        for l_idx in range(nzh):
            P_even[nzh + l_idx, l_idx] = inv_rt2
            P_even[nzh - 1 - l_idx, l_idx] = inv_rt2
            P_odd[nzh + l_idx, l_idx] = inv_rt2
            P_odd[nzh - 1 - l_idx, l_idx] = -inv_rt2

        eval_z0_e = (np.sum(Fz, axis=0).real / math.sqrt(nz * dz)) @ P_even
        K_z_e = 0.5 * (P_even.T @ K_z_full @ P_even + (P_even.T @ K_z_full @ P_even).T)
        K_z_o = 0.5 * (P_odd.T @ K_z_full @ P_odd + (P_odd.T @ K_z_full @ P_odd).T)

        # Zero-aliasing infinite-volume dipolar kernels via composite Gauss-Legendre in (k_r, k_z)
        K_r_max = float(alpha0[-1] / rmax)
        K_z_max = math.pi / dz
        kr_bps = [0.0, 0.005 * K_r_max, 0.025 * K_r_max, 0.1 * K_r_max, 0.35 * K_r_max, K_r_max]
        kz_bps = [0.0, 0.01 * K_z_max, 0.06 * K_z_max, 0.25 * K_z_max, K_z_max]
        kr_grid = QuadratureGrid.composite_gauss_legendre(kr_bps, [12, 14, 16, 20, 24])
        kz_grid = QuadratureGrid.composite_gauss_legendre(kz_bps, [12, 14, 16, 20])
        kr_q, wkr = kr_grid.nodes, kr_grid.weights
        kz_q, wkz = kz_grid.nodes, kz_grid.weights

        cos_z = np.cos(np.outer(z_pos, kz_q))
        sin_z = np.sin(np.outer(z_pos, kz_q))
        K_dd = (kz_q[None, :] ** 2) / (kr_q[:, None] ** 2 + kz_q[None, :] ** 2) - (1.0 / 3.0)
        Z_e = np.einsum("ab,lb,kb->alk", wkz[None, :] * K_dd, cos_z, cos_z)
        Z_o = np.einsum("ab,lb,kb->alk", wkz[None, :] * K_dd, sin_z, sin_z)
        wr_k = (wkr * kr_q) / (2.0 * (math.pi ** 2))

        D = nr * nzh
        U_dd_e_list = []
        U_dd_o_list = []
        for l_ang in range(2 * mm + 1):
            Jl = bessel_jn_array(l_ang, np.outer(rho, kr_q))
            Ue = np.einsum("a,ia,ja,alk->iljk", wr_k, Jl, Jl, Z_e).reshape(D, D)
            Uo = np.einsum("a,ia,ja,alk->iljk", wr_k, Jl, Jl, Z_o).reshape(D, D)
            U_dd_e_list.append(0.5 * (Ue + Ue.T))
            U_dd_o_list.append(0.5 * (Uo + Uo.T))

        W = np.outer(w_r, np.full(nzh, 2.0 * dz, dtype=np.float64)).reshape(D)
        U_c = (1.0 / (2.0 * math.pi)) * np.diag(1.0 / W)
        c3_base = 1.0 / (((2.0 * math.pi) ** 2) * (W ** 2))

        eye_z = np.eye(nzh, dtype=np.float64)
        eye_r = np.eye(nr, dtype=np.float64)
        K_e = np.stack([np.kron(Km, eye_z) + np.kron(eye_r, K_z_e) for Km in K_rho_list], axis=0)
        K_o = np.stack([np.kron(Km, eye_z) + np.kron(eye_r, K_z_o) for Km in K_rho_list], axis=0)

        return cls(
            rho=jnp.asarray(rho, dtype=jnp.float64),
            z_pos=jnp.asarray(z_pos, dtype=jnp.float64),
            w_r=jnp.asarray(w_r, dtype=jnp.float64),
            W=jnp.asarray(W, dtype=jnp.float64),
            K_e=jnp.asarray(K_e, dtype=jnp.float64),
            K_o=jnp.asarray(K_o, dtype=jnp.float64),
            U_dd_e=jnp.asarray(np.stack(U_dd_e_list, axis=0), dtype=jnp.float64),
            U_dd_o=jnp.asarray(np.stack(U_dd_o_list, axis=0), dtype=jnp.float64),
            U_c=jnp.asarray(U_c, dtype=jnp.float64),
            c3_base=jnp.asarray(c3_base, dtype=jnp.float64),
            T0=jnp.asarray(T0, dtype=jnp.float64),
            alpha0=jnp.asarray(alpha0, dtype=jnp.float64),
            J1_alpha0=jnp.asarray(J1_0, dtype=jnp.float64),
            eval_r0=jnp.asarray(eval_r0, dtype=jnp.float64),
            eval_z0_e=jnp.asarray(eval_z0_e, dtype=jnp.float64),
            Nr=nr,
            Nz_half=nzh,
            m_max=mm,
            R_max=rmax,
            Z_max=zmax,
            dz=dz,
        )

    def radial_eval_matrix(self, r_eval: np.ndarray) -> np.ndarray:
        r"""Spectral Bessel evaluation matrix mapping $m=0$ radial DVR vector `(Nr,)` to $f(r)$."""
        r_arr = np.asarray(r_eval, dtype=np.float64)
        alpha0 = np.asarray(self.alpha0, dtype=np.float64)
        J1 = np.asarray(self.J1_alpha0, dtype=np.float64)
        T0 = np.asarray(self.T0, dtype=np.float64)
        kr = alpha0 / self.R_max
        phi_modes = (math.sqrt(2.0) / (self.R_max * np.abs(J1)))[None, :] * bessel_jn_array(
            0, np.outer(r_arr, kr)
        )
        return phi_modes @ T0.T

    def axial_eval_matrices(self, z_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r"""Spectral Fourier evaluation matrices `(E_even, E_odd)` mapping parity DVR `(Nz_half,)` to $f(z)$."""
        z_arr = np.asarray(z_eval, dtype=np.float64)
        nz = 2 * self.Nz_half
        z_full = (np.arange(nz, dtype=np.float64) - self.Nz_half + 0.5) * self.dz
        kz = 2.0 * math.pi * np.fft.fftfreq(nz, d=self.dz)
        Fz = np.exp(-1j * np.outer(kz, z_full)) / math.sqrt(nz)
        # Continuous reconstruction: f(z) = (1 / sqrt(nz * dz)) sum_k exp(i kz z) (Fz @ f_dvr)[k]
        rec = (np.exp(1j * np.outer(z_arr, kz)) @ Fz).real / math.sqrt(nz * self.dz)
        P_even = np.zeros((nz, self.Nz_half), dtype=np.float64)
        P_odd = np.zeros((nz, self.Nz_half), dtype=np.float64)
        inv_rt2 = 1.0 / math.sqrt(2.0)
        for l_idx in range(self.Nz_half):
            P_even[self.Nz_half + l_idx, l_idx] = inv_rt2
            P_even[self.Nz_half - 1 - l_idx, l_idx] = inv_rt2
            P_odd[self.Nz_half + l_idx, l_idx] = inv_rt2
            P_odd[self.Nz_half - 1 - l_idx, l_idx] = -inv_rt2
        return rec @ P_even, rec @ P_odd


# ---------------------------------------------------------------------------
# Pure bosonic Gaussian state on the Sphere-S chart and GST energy/EOM
# ---------------------------------------------------------------------------


def _gf_from_s_eig(s: Array) -> tuple[Array, Array]:
    r"""Map signed squeezing singular values $s_j = \sinh\xi_j$ to $(n_{s,j}, f_{s,j})$."""
    return s * s, s * jnp.sqrt(1.0 + s * s)


def gf_from_S(S: Array) -> tuple[Array, Array]:
    r"""Compute exact pure bosonic correlations $(G, F) = (S^2, S\sqrt{I + S^2})$ from symmetric $S$.

    Uses Daleckii–Krein `symmetric_function` so derivatives stay finite and exact at
    degenerate eigenvalues (including vacuum $S = 0$).
    """
    _, (G, F) = symmetric_function(_gf_from_s_eig, S)
    return G, F


def boson_covariance_block(S: Array) -> Array:
    r"""Construct the exact $2D \times 2D$ blocked quadrature covariance $\Gamma_b = \mathrm{diag}(X, X^{-1})$ from $S$.

    Satisfies $\Gamma_b \sigma \Gamma_b = \sigma$ identically, verifiable with
    `gaussianx.gaussian.bosons.purity_defect`.
    """
    G, F = gf_from_S(S)
    eye = jnp.eye(S.shape[-1], dtype=S.dtype)
    X = eye + 2.0 * G + 2.0 * F
    P = eye + 2.0 * G - 2.0 * F
    Z = jnp.zeros_like(X)
    return jnp.block([[X, Z], [Z, P]])


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class DipolarGSTState:
    r"""Cylindrically symmetric pure multimode bosonic Gaussian state in Sphere-$S$ coordinates.

    Attributes
    ----------
    phi : Array
        Coherent condensate field in even-$z$, $m=0$ DVR coordinates, shape `(D,)`.
    S_e : Array
        Even-$z$ symmetric squeezing matrices $S_{m,e}$, shape `(m_max + 1, D, D)`.
    S_o : Array
        Odd-$z$ symmetric squeezing matrices $S_{m,o}$, shape `(m_max + 1, D, D)`.
    """

    phi: Array  # (D,)
    S_e: Array  # (m_max + 1, D, D)
    S_o: Array  # (m_max + 1, D, D)

    @property
    def m_max(self) -> int:
        return int(self.S_e.shape[0]) - 1

    def total_number(self) -> Array:
        r"""Total atom number $N = \|\phi\|^2 + \sum_m g_m (\|S_{m,e}\|_F^2 + \|S_{m,o}\|_F^2)$."""
        m_max = self.m_max
        mult = jnp.asarray([1.0] + [2.0] * m_max, dtype=self.phi.dtype)
        ns = jnp.sum(mult * (jnp.sum(self.S_e ** 2, axis=(-2, -1)) + jnp.sum(self.S_o ** 2, axis=(-2, -1))))
        return jnp.dot(self.phi, self.phi) + ns

    def coherent_number(self) -> Array:
        r"""Coherent condensate atom number $N_c = \|\phi\|^2$."""
        return jnp.dot(self.phi, self.phi)

    def squeezed_number(self) -> Array:
        r"""Total squeezed-component atom number $N_s = N - N_c$."""
        return self.total_number() - self.coherent_number()

    def coherent_fraction(self) -> Array:
        r"""Coherent fraction $f_c = N_c / N$."""
        return self.coherent_number() / jnp.maximum(self.total_number(), 1e-30)

    def correlations(self) -> tuple[Array, Array, Array, Array]:
        r"""Return `(G_e, F_e, G_o, F_o)` each of shape `(m_max + 1, D, D)`."""
        G_e, F_e = jax.vmap(gf_from_S)(self.S_e)
        G_o, F_o = jax.vmap(gf_from_S)(self.S_o)
        return G_e, F_e, G_o, F_o


def gst_energy_components(
    grid: CylindricalDipolarGrid,
    state: DipolarGSTState,
    g0: Array | float,
    c_dd: Array | float,
    g3: Array | float,
) -> tuple[Array, Array, Array, Array]:
    r"""Evaluate exact GST energy $(E_{\mathrm{tot}}, E_{\mathrm{kin}}, E_{2B}, E_{3B})$ from SM1/SM2.

    Matches Eqs. (SM6)–(SM8) of Wang, Guo, Yi & Shi (`2002.11298`) identically in
    dimensionless $(L_0, E_0)$ units.
    """
    G_e, F_e, G_o, F_o = state.correlations()
    m_max = grid.m_max
    mult = jnp.asarray([1.0] + [2.0] * m_max, dtype=state.phi.dtype)

    E_kin = jnp.einsum("i,ij,j->", state.phi, grid.K_e[0], state.phi)
    E_kin = E_kin + jnp.sum(
        mult * (jnp.sum(grid.K_e * G_e, axis=(-2, -1)) + jnp.sum(grid.K_o * G_o, axis=(-2, -1)))
    )

    U_e = g0 * grid.U_c[None, :, :] + c_dd * grid.U_dd_e
    U_o = g0 * grid.U_c[None, :, :] + c_dd * grid.U_dd_o

    phi2 = state.phi ** 2
    g_diag = jnp.einsum("m,mi->i", mult, jnp.diagonal(G_e, axis1=-2, axis2=-1) + jnp.diagonal(G_o, axis1=-2, axis2=-1))
    f_diag = jnp.einsum("m,mi->i", mult, jnp.diagonal(F_e, axis1=-2, axis2=-1) + jnp.diagonal(F_o, axis1=-2, axis2=-1))
    tot_diag = phi2 + g_diag

    # Hartree + coherent-fluctuation Fock/pairing
    E_2B = 0.5 * jnp.dot(tot_diag, U_e[0] @ tot_diag)
    phi_outer = jnp.outer(state.phi, state.phi)
    for m in range(m_max + 1):
        gm = 1.0 if m == 0 else 2.0
        E_2B = E_2B + gm * (
            jnp.sum(U_e[m] * ((G_e[m] + F_e[m]) * phi_outer))
            + jnp.sum(U_o[m] * ((G_o[m] + F_o[m]) * phi_outer))
        )

    # Fluctuation-fluctuation Fock/pairing across azimuthal channels
    for m1 in range(-m_max, m_max + 1):
        am1 = abs(m1)
        for m2 in range(-m_max, m_max + 1):
            am2 = abs(m2)
            dm = abs(m1 - m2)
            E_2B = E_2B + 0.5 * (
                jnp.sum(
                    U_e[dm]
                    * (
                        G_e[am1] * G_e[am2]
                        + G_o[am1] * G_o[am2]
                        + F_e[am1] * F_e[am2]
                        + F_o[am1] * F_o[am2]
                    )
                )
                + jnp.sum(
                    U_o[dm]
                    * (
                        G_e[am1] * G_o[am2]
                        + G_o[am1] * G_e[am2]
                        + F_e[am1] * F_o[am2]
                        + F_o[am1] * F_e[am2]
                    )
                )
            )

    # Local three-body Wick expectation value Eq. (SM8)
    c3 = g3 * grid.c3_base
    e3_loc = (
        (1.0 / 6.0) * (phi2 ** 3)
        + 1.5 * (phi2 ** 2) * g_diag
        + (phi2 ** 2) * f_diag
        + 3.0 * phi2 * f_diag * g_diag
        + 3.0 * phi2 * (g_diag ** 2)
        + 1.5 * (f_diag ** 2) * phi2
        + (g_diag ** 3)
        + 1.5 * (f_diag ** 2) * g_diag
    )
    E_3B = jnp.sum(c3 * e3_loc)
    return E_kin + E_2B + E_3B, E_kin, E_2B, E_3B


def gst_mean_field(
    grid: CylindricalDipolarGrid,
    state: DipolarGSTState,
    g0: Array | float,
    c_dd: Array | float,
    g3: Array | float,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Analytic mean-field linear driver $\eta$ and quadratic blocks $(\mathcal{E}_e, \Delta_e, \mathcal{E}_o, \Delta_o)$ of SM2.

    Matches Eqs. (SM12)–(SM20) of `2002.11298` and agrees with `jax.grad` of
    `gst_energy_components` with respect to $(\phi, G_m, F_m)$ to machine precision.
    """
    G_e, F_e, G_o, F_o = state.correlations()
    m_max = grid.m_max
    mult = jnp.asarray([1.0] + [2.0] * m_max, dtype=state.phi.dtype)
    U_e = g0 * grid.U_c[None, :, :] + c_dd * grid.U_dd_e
    U_o = g0 * grid.U_c[None, :, :] + c_dd * grid.U_dd_o

    phi = state.phi
    phi2 = phi ** 2
    g_diag = jnp.einsum("m,mi->i", mult, jnp.diagonal(G_e, axis1=-2, axis2=-1) + jnp.diagonal(G_o, axis1=-2, axis2=-1))
    f_diag = jnp.einsum("m,mi->i", mult, jnp.diagonal(F_e, axis1=-2, axis2=-1) + jnp.diagonal(F_o, axis1=-2, axis2=-1))
    tot_diag = phi2 + g_diag
    U_tot = U_e[0] @ tot_diag
    c3 = g3 * grid.c3_base
    phi_outer = jnp.outer(phi, phi)

    eta_3 = (
        c3
        * (
            0.5 * (phi2 ** 2)
            + 3.0 * phi2 * g_diag
            + 2.0 * phi2 * f_diag
            + 3.0 * f_diag * g_diag
            + 3.0 * (g_diag ** 2)
            + 1.5 * (f_diag ** 2)
        )
        * phi
    )
    eta = grid.K_e[0] @ phi + U_tot * phi + eta_3
    for m in range(m_max + 1):
        gm = 1.0 if m == 0 else 2.0
        eta = eta + gm * ((U_e[m] * (G_e[m] + F_e[m]) + U_o[m] * (G_o[m] + F_o[m])) @ phi)

    E3_diag = 1.5 * c3 * (
        (phi2 ** 2) + 4.0 * phi2 * g_diag + 2.0 * phi2 * f_diag + 2.0 * (g_diag ** 2) + (f_diag ** 2)
    )
    D3_diag = c3 * (
        (phi2 ** 2) + 3.0 * phi2 * g_diag + 3.0 * phi2 * f_diag + 3.0 * g_diag * f_diag
    )
    diag_E = jnp.diag(U_tot + E3_diag)
    diag_D = jnp.diag(D3_diag)

    E_e_list, D_e_list, E_o_list, D_o_list = [], [], [], []
    for m in range(m_max + 1):
        Ee = grid.K_e[m] + diag_E + U_e[m] * phi_outer
        Eo = grid.K_o[m] + diag_E + U_o[m] * phi_outer
        De = diag_D + U_e[m] * phi_outer
        Do = diag_D + U_o[m] * phi_outer
        for m2 in range(-m_max, m_max + 1):
            am2 = abs(m2)
            dm = abs(m - m2)
            Ee = Ee + U_e[dm] * G_e[am2] + U_o[dm] * G_o[am2]
            Eo = Eo + U_o[dm] * G_e[am2] + U_e[dm] * G_o[am2]
            De = De + U_e[dm] * F_e[am2] + U_o[dm] * F_o[am2]
            Do = Do + U_o[dm] * F_e[am2] + U_e[dm] * F_o[am2]
        E_e_list.append(Ee)
        D_e_list.append(De)
        E_o_list.append(Eo)
        D_o_list.append(Do)

    return (
        eta,
        jnp.stack(E_e_list, axis=0),
        jnp.stack(D_e_list, axis=0),
        jnp.stack(E_o_list, axis=0),
        jnp.stack(D_o_list, axis=0),
    )


def gst_imaginary_time_rhs(
    grid: CylindricalDipolarGrid,
    state: DipolarGSTState,
    g0: Array | float,
    c_dd: Array | float,
    g3: Array | float,
    mu: Array | float | None = None,
) -> tuple[Array, Array, Array, Array]:
    r"""Evaluate exact imaginary-time GST EOM $(\partial_\tau\phi, \partial_\tau X_e, \partial_\tau X_o, \mu)$ of Eq. (5).

    In real quadrature coordinates $X_m = I + 2G_m + 2F_m$, $H_{x,m} = \mathcal{E}_m + \Delta_m$,
    and $H_{p,m} = \mathcal{E}_m - \Delta_m$, Eqs. (5a)–(5b) take the exact closed form

    $$
    \partial_\tau \phi = -X_{0,e}(\eta - \mu\phi), \qquad
    \partial_\tau X_m = (H_{p,m} - \mu I) - X_m (H_{x,m} - \mu I) X_m.
    $$

    When `mu=None`, computes the exact instantaneous chemical potential $\mu$ enforcing
    $\partial_\tau N = 0$ via the exact Wick number-variance denominator.
    """
    eta, E_e, D_e, E_o, D_o = gst_mean_field(grid, state, g0, c_dd, g3)
    G_e, F_e, G_o, F_o = state.correlations()
    D = grid.D
    eye = jnp.eye(D, dtype=state.phi.dtype)
    X_e = eye[None, :, :] + 2.0 * G_e + 2.0 * F_e
    X_o = eye[None, :, :] + 2.0 * G_o + 2.0 * F_o
    P_e = eye[None, :, :] + 2.0 * G_e - 2.0 * F_e
    P_o = eye[None, :, :] + 2.0 * G_o - 2.0 * F_o
    Hx_e, Hp_e = E_e + D_e, E_e - D_e
    Hx_o, Hp_o = E_o + D_o, E_o - D_o

    if mu is None:
        m_max = grid.m_max
        mult = jnp.asarray([1.0] + [2.0] * m_max, dtype=state.phi.dtype)
        dN0_phi = -2.0 * jnp.dot(state.phi, X_e[0] @ eta)
        # tr((I - P^2)(Hp - X Hx X)) = tr(Hp) - tr(P^2 Hp) - tr(X^2 Hx) + tr(Hx)
        Xe2 = jnp.matmul(X_e, X_e)
        Pe2 = jnp.matmul(P_e, P_e)
        Xo2 = jnp.matmul(X_o, X_o)
        Po2 = jnp.matmul(P_o, P_o)
        dN0_e = 0.25 * (
            jnp.trace(Hp_e, axis1=-2, axis2=-1)
            - jnp.sum(Pe2 * Hp_e, axis=(-2, -1))
            - jnp.sum(Xe2 * Hx_e, axis=(-2, -1))
            + jnp.trace(Hx_e, axis1=-2, axis2=-1)
        )
        dN0_o = 0.25 * (
            jnp.trace(Hp_o, axis1=-2, axis2=-1)
            - jnp.sum(Po2 * Hp_o, axis=(-2, -1))
            - jnp.sum(Xo2 * Hx_o, axis=(-2, -1))
            + jnp.trace(Hx_o, axis1=-2, axis2=-1)
        )
        dN0 = dN0_phi + jnp.sum(mult * (dN0_e + dN0_o))
        C_N = 2.0 * jnp.dot(state.phi, X_e[0] @ state.phi) + 4.0 * jnp.sum(
            mult * (jnp.sum(F_e ** 2, axis=(-2, -1)) + jnp.sum(F_o ** 2, axis=(-2, -1)))
        )
        mu_val = -dN0 / jnp.maximum(C_N, 1e-30)
    else:
        mu_val = jnp.asarray(mu, dtype=state.phi.dtype)

    dphi = -(X_e[0] @ (eta - mu_val * state.phi))
    dXe = (Hp_e - mu_val * eye[None, :, :]) - jnp.matmul(jnp.matmul(X_e, Hx_e - mu_val * eye[None, :, :]), X_e)
    dXo = (Hp_o - mu_val * eye[None, :, :]) - jnp.matmul(jnp.matmul(X_o, Hx_o - mu_val * eye[None, :, :]), X_o)
    return dphi, dXe, dXo, mu_val


# ---------------------------------------------------------------------------
# Compiled Sphere-S L-BFGS ground-state solver
# ---------------------------------------------------------------------------


def _pack_unpack_meta(D: int, m_max: int):
    triu_i, triu_j = np.triu_indices(D)
    n_sym = int(triu_i.size)
    pack_scale = jnp.asarray(np.where(triu_i == triu_j, 1.0, math.sqrt(2.0)), dtype=jnp.float64)
    mult_sqrt = [1.0] + [math.sqrt(2.0)] * m_max
    return triu_i, triu_j, n_sym, pack_scale, mult_sqrt


def pack_gst_state(state: DipolarGSTState) -> Array:
    r"""Pack a `DipolarGSTState` into a Euclidean vector $x$ with $\|x\|_2^2 = N$."""
    D = int(state.phi.shape[0])
    m_max = state.m_max
    triu_i, triu_j, _, pack_scale, mult_sqrt = _pack_unpack_meta(D, m_max)
    parts = [state.phi]
    for m in range(m_max + 1):
        sg = mult_sqrt[m]
        parts.append((state.S_e[m][triu_i, triu_j] * pack_scale) * sg)
        parts.append((state.S_o[m][triu_i, triu_j] * pack_scale) * sg)
    return jnp.concatenate(parts)


def unpack_gst_state(x: Array, D: int, m_max: int, N_target: Array | float) -> DipolarGSTState:
    r"""Project unconstrained vector $x$ onto $\|x\|_2^2 = N_{\mathrm{target}}$ and unpack to `DipolarGSTState`."""
    triu_i, triu_j, n_sym, pack_scale, mult_sqrt = _pack_unpack_meta(D, m_max)
    norm = jnp.linalg.norm(x)
    xs = x * (jnp.sqrt(jnp.asarray(N_target, dtype=x.dtype)) / jnp.maximum(norm, 1e-30))
    phi = xs[:D]

    def _unpack_one(v: Array) -> Array:
        M = jnp.zeros((D, D), dtype=v.dtype).at[triu_i, triu_j].set(v)
        return M + M.T - jnp.diag(jnp.diag(M))

    S_e_list, S_o_list = [], []
    off = D
    for m in range(m_max + 1):
        inv_sg = 1.0 / mult_sqrt[m]
        S_e_list.append(_unpack_one(xs[off : off + n_sym] / pack_scale) * inv_sg)
        off += n_sym
        S_o_list.append(_unpack_one(xs[off : off + n_sym] / pack_scale) * inv_sg)
        off += n_sym
    return DipolarGSTState(phi=phi, S_e=jnp.stack(S_e_list, axis=0), S_o=jnp.stack(S_o_list, axis=0))


def initial_gst_state(
    grid: CylindricalDipolarGrid,
    N_atoms: float,
    *,
    fc_init: float = 0.7,
    sigma_r: float = 0.09,
    sigma_z: float = 0.85,
) -> DipolarGSTState:
    r"""Build a smooth axisymmetric Gaussian initial state on `grid` with coherent fraction `fc_init`."""
    rho = np.asarray(grid.rho, dtype=np.float64)
    z_pos = np.asarray(grid.z_pos, dtype=np.float64)
    W = np.asarray(grid.W, dtype=np.float64)
    D = grid.D
    R2 = np.broadcast_to(rho[:, None] ** 2, (grid.Nr, grid.Nz_half)).reshape(D)
    Z2 = np.broadcast_to(z_pos[None, :] ** 2, (grid.Nr, grid.Nz_half)).reshape(D)
    psi = np.exp(-R2 / (2.0 * (sigma_r ** 2)) - Z2 / (2.0 * (sigma_z ** 2))) * np.sqrt(W)
    psi = psi / np.linalg.norm(psi)
    fc = float(np.clip(fc_init, 0.0, 1.0))
    phi0 = math.sqrt(fc * float(N_atoms)) * psi
    S_e = np.zeros((grid.m_max + 1, D, D), dtype=np.float64)
    S_o = np.zeros((grid.m_max + 1, D, D), dtype=np.float64)
    S_e[0] = math.sqrt((1.0 - fc) * float(N_atoms)) * np.outer(psi, psi)
    return DipolarGSTState(
        phi=jnp.asarray(phi0, dtype=jnp.float64),
        S_e=jnp.asarray(S_e, dtype=jnp.float64),
        S_o=jnp.asarray(S_o, dtype=jnp.float64),
    )


def make_dipolar_gst_solver(
    grid: CylindricalDipolarGrid,
    *,
    gtol: float = 1e-4,
    max_steps: int = 300,
    memory: int = 15,
):
    r"""Compile a reusable `jax.jit` Sphere-$S$ L-BFGS ground-state solver bound to `grid`.

    Returns a compiled callable `solve(x0, N_target, g0, c_dd, g3) -> (Minimum, DipolarGSTState)`
    that can be invoked across parameter sweeps without recompilation.
    """
    D = grid.D
    m_max = grid.m_max

    def _loss(x: Array, N_target: Array, g0: Array, c_dd: Array, g3: Array) -> Array:
        st = unpack_gst_state(x, D, m_max, N_target)
        Etot, _, _, _ = gst_energy_components(grid, st, g0, c_dd, g3)
        return Etot

    @jax.jit
    def _solve(x0: Array, N_target: Array, g0: Array, c_dd: Array, g3: Array):
        sol = minimizers.lbfgs(
            _loss,
            x0,
            N_target,
            g0,
            c_dd,
            g3,
            gtol=gtol,
            max_steps=max_steps,
            memory=memory,
        )
        st = unpack_gst_state(sol.x, D, m_max, N_target)
        return sol, st

    return _solve


def solve_dipolar_gst(
    grid: CylindricalDipolarGrid,
    N_atoms: float,
    g0: float,
    c_dd: float,
    g3: float,
    *,
    init: DipolarGSTState | None = None,
    fc_init: float = 0.7,
    sigma_r: float = 0.09,
    sigma_z: float = 0.85,
    gtol: float = 1e-4,
    max_steps: int = 300,
    memory: int = 15,
    compiled_solver=None,
):
    r"""Minimize the full multimode dipolar GST energy at fixed atom number $N$.

    Returns `(sol, state)` where `sol` is a `gaussianx.minimizers.Minimum` and
    `state` is the converged `DipolarGSTState`.
    """
    if init is None:
        init = initial_gst_state(grid, N_atoms, fc_init=fc_init, sigma_r=sigma_r, sigma_z=sigma_z)
    x0 = pack_gst_state(init)
    solver = compiled_solver if compiled_solver is not None else make_dipolar_gst_solver(
        grid, gtol=gtol, max_steps=max_steps, memory=memory
    )
    return solver(
        x0,
        jnp.asarray(float(N_atoms), dtype=jnp.float64),
        jnp.asarray(float(g0), dtype=jnp.float64),
        jnp.asarray(float(c_dd), dtype=jnp.float64),
        jnp.asarray(float(g3), dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# Observables: profiles, peak density, 1/e^2 widths, NPSMs, and exact FFT PND
# ---------------------------------------------------------------------------


def dipolar_observables(
    grid: CylindricalDipolarGrid,
    state: DipolarGSTState,
    species: DipolarSpecies,
    eps_dd: float,
    *,
    npsm_threshold: float = 0.005,
    r_profile: np.ndarray | None = None,
    z_profile: np.ndarray | None = None,
) -> dict[str, object]:
    r"""Compute physical observables of a dipolar GST ground state in SI and natural units.

    Returns a dictionary with keys:

    - `N`, `N_c`, `N_s`, `f_c`: atom numbers and coherent fraction.
    - `E_tot`, `E_kin`, `E_2B`, `E_3B`: dimensionless energies in $E_0$.
    - `E_kin_per_N_K`, `E_2B_per_N_K`, `E_3B_per_N_K`, `E_tot_per_N_K`: energies per atom in Kelvin.
    - `n_peak_m3`, `log10_n_peak`, `n_c0_m3`, `n_s0_m3`: peak and center densities in $\mathrm{m}^{-3}$.
    - `sigma_rho_um`, `sigma_z_um`: $1/e^2$ radial and axial widths of the total density in $\mu\mathrm{m}$.
    - `npsm_count`, `squeezed_occupations`, `squeezed_signed_s`: squeezed-mode spectrum.
    - `var_N_wick`, `sigma_N_wick`: exact Wick particle-number variance and standard deviation.
    - `nc_r`, `ns_r`, `nc_z`, `ns_z` (when `r_profile` / `z_profile` are provided).
    """
    g0 = species.g0_from_eps_dd(eps_dd)
    Etot, Ekin, E2B, E3B = gst_energy_components(grid, state, g0, species.c_dd, species.g3)
    G_e, F_e, G_o, F_o = state.correlations()

    phi_np = np.asarray(state.phi, dtype=np.float64)
    Ge_np = np.asarray(G_e, dtype=np.float64)
    Fe_np = np.asarray(F_e, dtype=np.float64)
    Go_np = np.asarray(G_o, dtype=np.float64)
    Fo_np = np.asarray(F_o, dtype=np.float64)

    N_c = float(np.dot(phi_np, phi_np))
    s_list = []
    for m in range(grid.m_max + 1):
        se = np.linalg.eigvalsh(np.asarray(state.S_e[m], dtype=np.float64))
        so = np.linalg.eigvalsh(np.asarray(state.S_o[m], dtype=np.float64))
        reps = 1 if m == 0 else 2
        for _ in range(reps):
            s_list.append(se)
            s_list.append(so)
    s_all = np.concatenate(s_list)
    order = np.argsort(np.abs(s_all))[::-1]
    s_sorted = s_all[order]
    ns_sorted = s_sorted ** 2
    N_s = float(np.sum(ns_sorted))
    N_tot = N_c + N_s
    f_c = N_c / max(N_tot, 1e-30)
    npsm = int(np.sum(ns_sorted >= npsm_threshold * N_s)) if N_s > 1e-9 else 0

    # Exact Wick particle-number variance: Var(N) = phi^T X_0e phi + 2 sum_m g_m (||F_me||_F^2 + ||F_mo||_F^2)
    Xe0 = np.eye(grid.D) + 2.0 * Ge_np[0] + 2.0 * Fe_np[0]
    mult = np.array([1.0] + [2.0] * grid.m_max, dtype=np.float64)
    var_N = float(
        phi_np @ Xe0 @ phi_np
        + 2.0 * np.sum(mult * (np.sum(Fe_np ** 2, axis=(-2, -1)) + np.sum(Fo_np ** 2, axis=(-2, -1))))
    )

    # Spectral density evaluation along rho (at z=0) and along z (at rho=0)
    r_dense = np.linspace(0.0, grid.R_max, 200) if r_profile is None else np.asarray(r_profile, dtype=np.float64)
    z_dense = np.linspace(0.0, grid.Z_max, 240) if z_profile is None else np.asarray(z_profile, dtype=np.float64)

    Er = grid.radial_eval_matrix(r_dense)  # (Nr_eval, Nr)
    Ez_e, Ez_o = grid.axial_eval_matrices(z_dense)  # (Nz_eval, Nz_half)
    eval_r0 = np.asarray(grid.eval_r0, dtype=np.float64)  # (Nr,)
    eval_z0_e = np.asarray(grid.eval_z0_e, dtype=np.float64)  # (Nz_half,)

    phi_2d = phi_np.reshape(grid.Nr, grid.Nz_half)
    # Coherent profiles (only m=0, even z):
    phi_r_z0 = Er @ (phi_2d @ eval_z0_e)  # phi_0(r, 0)
    phi_r0_z = Ez_e @ (eval_r0 @ phi_2d)  # phi_0(0, z)
    d_scale = species.density_unit_m3 / (2.0 * math.pi)
    nc_r = (phi_r_z0 ** 2) * d_scale
    nc_z = (phi_r0_z ** 2) * d_scale

    # Squeezed profiles (at z=0 odd modes vanish; at rho=0 m>0 modes vanish)
    # At z=0: evaluate M_r0_e = Er (x) eval_z0_e^T on Ge[0] (and for m>0, radial Bessel basis at r_dense)
    # Wait: for m=0: A_r(a, (i,l)) = Er[a, i] * eval_z0_e[l]
    # Efficiently: contract Ge[0] reshaped to (Nr, Nz_h, Nr, Nz_h) with eval_z0_e on both z axes first!
    Ge0_4d = Ge_np[0].reshape(grid.Nr, grid.Nz_half, grid.Nr, grid.Nz_half)
    Go0_4d = Go_np[0].reshape(grid.Nr, grid.Nz_half, grid.Nr, grid.Nz_half)
    Ge0_z0 = np.einsum("l,iljk,k->ij", eval_z0_e, Ge0_4d, eval_z0_e)  # (Nr, Nr)
    ns_r0_m0 = np.einsum("ai,ij,aj->a", Er, Ge0_z0, Er) * d_scale

    # Add m >= 1 radial contributions at z=0 if m_max > 0
    ns_r = ns_r0_m0.copy()
    if grid.m_max > 0:
        w_r_np = np.asarray(grid.w_r, dtype=np.float64)
        rho_np = np.asarray(grid.rho, dtype=np.float64)
        for m in range(1, grid.m_max + 1):
            zeros_m = bessel_jn_zeros(m, grid.Nr)
            kr_m = zeros_m / grid.R_max
            Jm1 = bessel_jn_array(m + 1, zeros_m)
            phi_grid = (math.sqrt(2.0) / (grid.R_max * np.abs(Jm1)))[None, :] * bessel_jn_array(
                m, np.outer(rho_np, kr_m)
            )
            um, _, vtm = np.linalg.svd(np.sqrt(w_r_np)[:, None] * phi_grid)
            B_orth = um @ vtm
            phi_eval = (math.sqrt(2.0) / (grid.R_max * np.abs(Jm1)))[None, :] * bessel_jn_array(
                m, np.outer(r_dense, kr_m)
            )
            Erm = phi_eval @ B_orth.T
            Gem_4d = Ge_np[m].reshape(grid.Nr, grid.Nz_half, grid.Nr, grid.Nz_half)
            Gem_z0 = np.einsum("l,iljk,k->ij", eval_z0_e, Gem_4d, eval_z0_e)
            ns_r = ns_r + 2.0 * np.einsum("ai,ij,aj->a", Erm, Gem_z0, Erm) * d_scale

    # Axial squeezed profile at rho=0 (only m=0 contributes; both even and odd z contribute!):
    Ge0_r0 = np.einsum("i,iljk,j->lk", eval_r0, Ge0_4d, eval_r0)  # (Nz_half, Nz_half)
    Go0_r0 = np.einsum("i,iljk,j->lk", eval_r0, Go0_4d, eval_r0)  # (Nz_half, Nz_half)
    ns_z = (
        np.einsum("al,lk,ak->a", Ez_e, Ge0_r0, Ez_e)
        + np.einsum("al,lk,ak->a", Ez_o, Go0_r0, Ez_o)
    ) * d_scale

    n_c0 = float(nc_r[0]) if r_profile is None else float((eval_r0 @ phi_2d @ eval_z0_e) ** 2 * d_scale)
    n_s0 = float(ns_r[0]) if r_profile is None else float(
        (eval_r0 @ Ge0_z0 @ eval_r0) * d_scale
    )
    ntot_r = nc_r + ns_r
    ntot_z = nc_z + ns_z
    n_peak = max(float(np.max(ntot_r)), float(np.max(ntot_z)), n_c0 + n_s0)

    # 1/e^2 radial and axial widths (linear interpolation where total density drops to n_peak / e^2)
    def _width_e2(coords: np.ndarray, prof: np.ndarray) -> float:
        target = float(np.max(prof)) * math.exp(-2.0)
        idx_max = int(np.argmax(prof))
        tail = prof[idx_max:]
        below = np.where(tail <= target)[0]
        if below.size == 0:
            return float(coords[-1])
        k = int(below[0]) + idx_max
        if k == 0:
            return float(coords[0])
        y0, y1 = float(prof[k - 1]), float(prof[k])
        t = (target - y0) / (y1 - y0) if abs(y1 - y0) > 1e-30 else 0.0
        return float(coords[k - 1] + np.clip(t, 0.0, 1.0) * (coords[k] - coords[k - 1]))

    # Compute widths on the dense default grid when custom profiles were passed
    if r_profile is not None:
        r_w = np.linspace(0.0, grid.R_max, 200)
        Er_w = grid.radial_eval_matrix(r_w)
        nt_r_w = ((Er_w @ (phi_2d @ eval_z0_e)) ** 2 + np.einsum("ai,ij,aj->a", Er_w, Ge0_z0, Er_w)) * d_scale
        sig_r = _width_e2(r_w, nt_r_w)
    else:
        sig_r = _width_e2(r_dense, ntot_r)

    if z_profile is not None:
        z_w = np.linspace(0.0, grid.Z_max, 240)
        Eze_w, Ezo_w = grid.axial_eval_matrices(z_w)
        nt_z_w = (
            (Eze_w @ (eval_r0 @ phi_2d)) ** 2
            + np.einsum("al,lk,ak->a", Eze_w, Ge0_r0, Eze_w)
            + np.einsum("al,lk,ak->a", Ezo_w, Go0_r0, Ezo_w)
        ) * d_scale
        sig_z = _width_e2(z_w, nt_z_w)
    else:
        sig_z = _width_e2(z_dense, ntot_z)

    per_N_K = species.energy_unit_K / max(N_tot, 1e-30)
    out: dict[str, object] = {
        "N": N_tot,
        "N_c": N_c,
        "N_s": N_s,
        "f_c": f_c,
        "E_tot": float(Etot),
        "E_kin": float(Ekin),
        "E_2B": float(E2B),
        "E_3B": float(E3B),
        "E_tot_per_N_K": float(Etot) * per_N_K,
        "E_kin_per_N_K": float(Ekin) * per_N_K,
        "E_2B_per_N_K": float(E2B) * per_N_K,
        "E_3B_per_N_K": float(E3B) * per_N_K,
        "n_peak_m3": n_peak,
        "log10_n_peak": math.log10(max(n_peak, 1.0)),
        "n_c0_m3": n_c0,
        "n_s0_m3": n_s0,
        "sigma_rho_um": sig_r * (species.length_unit_m / 1e-6),
        "sigma_z_um": sig_z * (species.length_unit_m / 1e-6),
        "npsm_count": npsm,
        "squeezed_occupations": ns_sorted,
        "squeezed_signed_s": s_sorted,
        "var_N_wick": var_N,
        "sigma_N_wick": math.sqrt(max(var_N, 0.0)),
    }
    if r_profile is not None:
        out["nc_r"] = nc_r
        out["ns_r"] = ns_r
    if z_profile is not None:
        out["nc_z"] = nc_z
        out["ns_z"] = ns_z
    return out


def _single_mode_pnd_char_fn(beta: float, xi: float, theta: np.ndarray) -> np.ndarray:
    r"""Exact characteristic function $\langle e^{i\theta \hat{n}} \rangle$ of $D(\beta)e^{\frac{1}{2}\xi(b^{\dagger 2}-b^2)}|0\rangle$.

    For real $\beta$ and real signed $\xi$ (where $\langle \delta b^2 \rangle = +\sinh\xi\cosh\xi$):

    $$
    \chi(\theta) = \frac{1}{\cosh\xi \sqrt{1 - (\tanh\xi\, e^{i\theta})^2}}
    \exp\!\left[\beta^2 \frac{(1 - \tanh\xi)(e^{i\theta} - 1)}{1 - \tanh\xi\, e^{i\theta}}\right].
    $$
    """
    z = np.exp(1j * theta)
    t = math.tanh(xi)
    pref = 1.0 / (math.cosh(xi) * np.sqrt(1.0 - ((t * z) ** 2)))
    expo = (beta ** 2) * (1.0 - t) * (z - 1.0) / (1.0 - t * z)
    return pref * np.exp(expo)


def particle_number_distribution(
    state: DipolarGSTState,
    *,
    convention: str = "exact",
    n_fft: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute exact total particle-number distribution $P(n)$ via FFT of the characteristic function.

    Parameters
    ----------
    state : DipolarGSTState
        Converged pure multimode Gaussian ground state.
    convention : {"exact", "gerry_knight_eq7", "orthogonal"}, optional
        - `"exact"`: exact PND of Eq. (6) with signed $\xi_j = \mathrm{arcsinh}(s_j)$ and
          displacements $\beta_j = \sqrt{N_c}\,\alpha_j$ (matches exact Wick variance
          $\mathrm{Var}(\hat{N}) = \phi^T X \phi + 2\,\mathrm{tr}(F^2)$ to machine precision).
        - `"gerry_knight_eq7"`: reproduces the published Fig. 1 convention in `2002.11298`,
          where Eq. (7) quotes Gerry & Knight's opposite-sign squeeze operator
          $S_{\mathrm{GK}}(+|\xi_j|) = e^{-\frac{1}{2}|\xi_j|(b^{\dagger 2}-b^2)}$
          (i.e. $\xi_j \to -|\xi_j|$, amplitude-squeezed along $\phi$) with $\beta_j = \sqrt{N_c}\alpha_j$.
        - `"orthogonal"`: independent convolution of $\mathrm{Poisson}(N_c)$ with squeezed vacua
          ($\alpha_j = 0$).
    n_fft : int, optional
        FFT grid size (must exceed the upper support of $P(n)$; default `4096`).

    Returns
    -------
    n : ndarray of int
        Atom numbers `0, 1, ..., n_fft - 1`.
    prob : ndarray of float
        Normalized probabilities $P(n)$ summing to 1.
    """
    if convention not in ("exact", "gerry_knight_eq7", "orthogonal"):
        raise ValueError(f"Unknown PND convention {convention!r}.")
    phi_np = np.asarray(state.phi, dtype=np.float64)
    N_c = float(np.dot(phi_np, phi_np))
    phi_bar = phi_np / math.sqrt(max(N_c, 1e-30))

    theta = (2.0 * math.pi / int(n_fft)) * np.arange(int(n_fft), dtype=np.float64)
    chi = np.ones(int(n_fft), dtype=np.complex128)

    if convention == "orthogonal":
        chi *= np.exp(N_c * (np.exp(1j * theta) - 1.0))

    for m in range(state.m_max + 1):
        se, Ue = np.linalg.eigh(np.asarray(state.S_e[m], dtype=np.float64))
        so = np.linalg.eigvalsh(np.asarray(state.S_o[m], dtype=np.float64))
        reps = 1 if m == 0 else 2
        alphas_e = (Ue.T @ phi_bar) if (m == 0 and convention != "orthogonal") else np.zeros_like(se)

        for s_val, alp in zip(se, alphas_e):
            xi = math.asinh(float(s_val))
            if convention == "gerry_knight_eq7":
                xi = -abs(xi)
            beta = math.sqrt(N_c) * float(alp) if (m == 0 and convention != "orthogonal") else 0.0
            if abs(xi) > 1e-12 or abs(beta) > 1e-12:
                chi *= _single_mode_pnd_char_fn(beta, xi, theta) ** reps

        for s_val in so:
            xi = math.asinh(float(s_val))
            if abs(xi) > 1e-12:
                chi *= _single_mode_pnd_char_fn(0.0, xi, theta) ** reps

    prob = np.fft.fft(chi).real / int(n_fft)
    prob = np.maximum(prob, 0.0)
    prob /= np.sum(prob)
    return np.arange(int(n_fft), dtype=np.int64), prob


# ---------------------------------------------------------------------------
# Single-mode squeezed-coherent effective GPE (SM3) & extended GPE (eGPE)
# ---------------------------------------------------------------------------


def dipolar_lhy_q5(eps_dd: float, *, exact_integral: bool = True) -> float:
    r"""Dipolar Lee–Huang–Yang enhancement factor $\mathcal{Q}_5(\varepsilon_{\mathrm{dd}})$.

    Evaluates $\mathrm{Re}\int_0^1 (1 + \varepsilon_{\mathrm{dd}}(3u^2 - 1))^{5/2}\,du$ via
    128-point Gauss–Legendre quadrature when `exact_integral=True`, or the Lima–Pelster
    polynomial approximation $1 + \frac{3}{2}\varepsilon_{\mathrm{dd}}^2$ otherwise.
    """
    eps = float(eps_dd)
    if not exact_integral:
        return 1.0 + 1.5 * (eps ** 2)
    u_grid = QuadratureGrid.gauss_legendre(128, 0.0, 1.0)
    arg = 1.0 + eps * (3.0 * (u_grid.nodes ** 2) - 1.0)
    return float(np.sum(u_grid.weights * np.where(arg > 0.0, np.maximum(arg, 0.0) ** 2.5, 0.0)))


def egpe_energy_and_mu(
    grid: CylindricalDipolarGrid,
    phi: Array,
    g0: Array | float,
    c_dd: Array | float,
    gamma_qf: Array | float,
) -> tuple[Array, Array]:
    r"""Evaluate cylindrical extended Gross–Pitaevskii energy $E_{\mathrm{eGPE}}$ and chemical potential $\mu$.

    $$
    E_{\mathrm{eGPE}}[\phi] = \int d\mathbf{r}\left[
        \frac{1}{2}|\nabla\phi|^2 + \frac{1}{2}|\phi|^2(U * |\phi|^2) + \frac{2}{5}\gamma_{\mathrm{QF}}|\phi|^5
    \right].
    $$
    """
    phi2 = phi ** 2
    N = jnp.maximum(jnp.sum(phi2), 1e-30)
    E_kin = jnp.einsum("i,ij,j->", phi, grid.K_e[0], phi)
    E_2B = 0.5 * jnp.dot(phi2, (g0 * grid.U_c + c_dd * grid.U_dd_e[0]) @ phi2)
    c_lhy = 1.0 / ((2.0 * jnp.pi * grid.W) ** 1.5)
    E_lhy = 0.4 * gamma_qf * jnp.sum(c_lhy * (phi2 ** 2.5))
    E_tot = E_kin + E_2B + E_lhy
    mu = (E_kin + 2.0 * E_2B + 2.5 * E_lhy) / N
    return E_tot, mu


def solve_dipolar_egpe(
    grid: CylindricalDipolarGrid,
    N_atoms: float,
    g0: float,
    c_dd: float,
    gamma_qf: float,
    *,
    phi_init: Array | None = None,
    sigma_r: float = 0.25,
    sigma_z: float = 2.5,
    gtol: float = 1e-6,
    max_steps: int = 500,
):
    r"""Minimize the cylindrical dipolar extended Gross–Pitaevskii (eGPE) functional at fixed $N$."""
    if phi_init is None:
        init_st = initial_gst_state(grid, N_atoms, fc_init=1.0, sigma_r=sigma_r, sigma_z=sigma_z)
        phi_init = init_st.phi

    N_j = jnp.asarray(float(N_atoms), dtype=jnp.float64)
    g0_j = jnp.asarray(float(g0), dtype=jnp.float64)
    cdd_j = jnp.asarray(float(c_dd), dtype=jnp.float64)
    gqf_j = jnp.asarray(float(gamma_qf), dtype=jnp.float64)

    def _loss(p_raw: Array) -> Array:
        p = p_raw * jnp.sqrt(N_j / jnp.maximum(jnp.dot(p_raw, p_raw), 1e-30))
        E, _ = egpe_energy_and_mu(grid, p, g0_j, cdd_j, gqf_j)
        return E

    sol = jax.jit(lambda p0: minimizers.lbfgs(_loss, p0, gtol=gtol, max_steps=max_steps, memory=15))(
        jnp.asarray(phi_init, dtype=jnp.float64)
    )
    phi = sol.x * jnp.sqrt(N_j / jnp.maximum(jnp.dot(sol.x, sol.x), 1e-30))
    E_tot, mu = egpe_energy_and_mu(grid, phi, g0_j, cdd_j, gqf_j)
    return sol, phi, float(E_tot), float(mu)


def solve_squeezed_coherent_gpe(
    grid: CylindricalDipolarGrid,
    N_atoms: float,
    g0: float,
    c_dd: float,
    g3: float,
    *,
    fc_init: float = 0.5,
    sigma_r: float = 0.10,
    sigma_z: float = 0.90,
    gtol: float = 1e-6,
    max_steps: int = 400,
):
    r"""Minimize the two-wavefunction squeezed-coherent effective GPE energy (Eq. 8 / SM3).

    Restricts the squeezed sector to a single spatial mode $\phi_s(\rho, z)$ alongside
    $\phi_c(\rho, z)$ with exact $N = \|\phi_c\|^2 + \|\phi_s\|^2$.
    """
    D = grid.D
    init_st = initial_gst_state(grid, N_atoms, fc_init=fc_init, sigma_r=sigma_r, sigma_z=sigma_z)
    psi_unit = init_st.phi / jnp.maximum(jnp.linalg.norm(init_st.phi), 1e-30)
    fc = float(np.clip(fc_init, 1e-4, 1.0 - 1e-4))
    y0 = jnp.concatenate([math.sqrt(fc * N_atoms) * psi_unit, math.sqrt((1.0 - fc) * N_atoms) * psi_unit])

    N_j = jnp.asarray(float(N_atoms), dtype=jnp.float64)
    g0_j = jnp.asarray(float(g0), dtype=jnp.float64)
    cdd_j = jnp.asarray(float(c_dd), dtype=jnp.float64)
    g3_j = jnp.asarray(float(g3), dtype=jnp.float64)
    U_e = g0_j * grid.U_c + cdd_j * grid.U_dd_e[0]
    K_e = grid.K_e[0]
    c3 = g3_j * grid.c3_base

    def _unpack(y: Array) -> tuple[Array, Array]:
        ys = y * jnp.sqrt(N_j / jnp.maximum(jnp.dot(y, y), 1e-30))
        return ys[:D], ys[D:]

    def _loss(y: Array) -> Array:
        phi_c, phi_s = _unpack(y)
        nc = phi_c ** 2
        ns = phi_s ** 2
        Ns = jnp.sum(ns)
        # Smooth inverse for Ns -> 0 limit
        inv_Ns = jnp.where(Ns > 1e-10, 1.0 / jnp.maximum(Ns, 1e-10), 0.0)
        rt = jnp.sqrt(1.0 + inv_Ns)
        E_kin = jnp.einsum("i,ij,j->", phi_c, K_e, phi_c) + jnp.einsum("i,ij,j->", phi_s, K_e, phi_s)
        cs = phi_c * phi_s
        E_2B = (
            0.5 * jnp.dot(nc, U_e @ nc)
            + jnp.dot(ns, U_e @ nc)
            + 0.5 * (3.0 + inv_Ns) * jnp.dot(ns, U_e @ ns)
            + (1.0 + rt) * jnp.dot(cs, U_e @ cs)
        )
        E_3B = jnp.sum(
            c3
            * (
                (1.0 / 6.0) * (nc ** 3)
                + (1.5 + rt) * (nc ** 2) * ns
                + (1.5 * (3.0 + inv_Ns) + 3.0 * rt) * nc * (ns ** 2)
                + 0.5 * (5.0 + 3.0 * inv_Ns) * (ns ** 3)
            )
        )
        return E_kin + E_2B + E_3B

    sol = jax.jit(lambda x: minimizers.lbfgs(_loss, x, gtol=gtol, max_steps=max_steps, memory=15))(y0)
    phi_c, phi_s = _unpack(sol.x)
    return sol, phi_c, phi_s


__all__ = [
    "ATOMIC_MASS_UNIT_SI",
    "BOHR_MAGNETON_SI",
    "BOHR_RADIUS_SI",
    "DEFAULT_G3_SI",
    "HBAR_SI",
    "KB_SI",
    "MU0_SI",
    "CylindricalDipolarGrid",
    "DipolarGSTState",
    "DipolarSpecies",
    "bessel_jn_array",
    "bessel_jn_zeros",
    "boson_covariance_block",
    "dipolar_lhy_q5",
    "dipolar_observables",
    "egpe_energy_and_mu",
    "gf_from_S",
    "gst_energy_components",
    "gst_imaginary_time_rhs",
    "gst_mean_field",
    "initial_gst_state",
    "make_dipolar_gst_solver",
    "pack_gst_state",
    "particle_number_distribution",
    "solve_dipolar_egpe",
    "solve_dipolar_gst",
    "solve_squeezed_coherent_gpe",
    "unpack_gst_state",
]
