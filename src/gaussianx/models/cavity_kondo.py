r"""Cavity-enhanced Kondo impurity model after asymptotically decoupling and parity unitaries.

Implements the nonperturbative cavity-Kondo framework of J. Mochida and Y. Ashida,
*Cavity-enhanced Kondo effect*, Phys. Rev. B **110**, 035158 (2024)
([arXiv:2404.14148](https://arxiv.org/abs/2404.14148)).

Two consecutive non-Gaussian unitary transformations eliminate both the cavity photon
mode and the impurity spin:

1. **Bogoliubov + asymptotically decoupling (AD) transformation**
   $\hat{U}_{\mathrm{AD}} = \exp\big(\xi_g \hat{P}_{\mathrm{e}}(\hat{b}^\dagger - \hat{b})\big)$
   eliminates the linear light–matter coupling in the Coulomb gauge and maps the cavity
   vacuum fluctuations into a nonlocal electron–electron attraction $-\frac{g^2}{m\Omega^2}\hat{P}_{\mathrm{e}}^2$
   (plus an optional $O(\xi_g^2)$ momentum-dependent exchange correction
   $J_{kk'} = \big(1 - \frac{1}{2}\xi_g^2(k - k')^2\big) J_0$, Appendix A Eq. (A18)).
2. **Spin-parity decoupling**
   $\hat{U}_{\mathrm{K}} = \exp\big(\frac{i\pi}{4}\hat{\sigma}^y_{\mathrm{imp}}\hat{P}_{\mathrm{bath}}\big)$
   with $\hat{P}_{\mathrm{bath}} = \exp(i\pi\sum_k \hat{n}_{k\uparrow})$ commutes with
   $\hat{P}_{\mathrm{e}}$ and disentangles the impurity spin into fixed sectors
   $\sigma^x_{\mathrm{imp}} \in \{+1, -1\}$, leaving a particle-number-conserving
   fermionic Gaussian variational problem solved via `minimizers.grassmann_rcg` or
   `driver.GroundState`.

Conventions follow `NOTATION.md`: $\hbar = k_{\mathrm{B}} = 1$, spin-down modes
$0, \dots, M - 1$ precede spin-up modes $M, \dots, 2M - 1$ before Nambu doubling, and
entropy is in nats.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import minimizers
from ..gaussian import fermion_twist, fermions
from ..transformations.parity import SpinParityDecoupling
from ..vqs import FermionGaussian
from .kondo_parity import ParityKondoHamiltonian


# ---------------------------------------------------------------------------
# Cavity-QED transformations, observables, and poor person's scaling
# ---------------------------------------------------------------------------


def cavity_renormalized_frequency(
    eta: float | Array, *, omega_c: float | Array = 1.0
) -> Array:
    r"""Diamagnetically renormalized cavity frequency $\Omega = \omega_{\mathrm{c}}\sqrt{1 + 2\eta^2}$.

    Here $\eta = \sqrt{N_{\mathrm{e}}}\, g / \omega_{\mathrm{c}}$ is the collectively
    enhanced dimensionless light–matter coupling (`2404.14148` Eq. 9).
    """
    eta_a = jnp.asarray(eta)
    wc = jnp.asarray(omega_c, dtype=jnp.result_type(eta_a, 0.0))
    return wc * jnp.sqrt(1.0 + 2.0 * eta_a * eta_a)


def cavity_squeezing_parameter(eta: float | Array) -> Array:
    r"""Bogoliubov squeezing parameter $r = \frac{1}{4}\ln(1 + 2\eta^2)$ diagonalizing $\hat{H}_{\mathrm{cav}} + \hat{A}^2$ (`2404.14148` Eqs. 6–8)."""
    eta_a = jnp.asarray(eta)
    return 0.25 * jnp.log(1.0 + 2.0 * eta_a * eta_a)


def ad_length_scale(
    eta: float | Array,
    n_electrons: float | Array,
    *,
    omega_c: float | Array = 1.0,
    mass: float | Array = 1.0,
) -> Array:
    r"""Asymptotically decoupling displacement length $\xi_g = \frac{1}{\sqrt{m\omega_{\mathrm{c}}}}\frac{\eta}{\sqrt{N_{\mathrm{e}}}(1 + 2\eta^2)^{3/4}}$ (`2404.14148` Eq. 11)."""
    eta_a = jnp.asarray(eta)
    dtype = jnp.result_type(eta_a, n_electrons, omega_c, mass, 0.0)
    eta_d = eta_a.astype(dtype)
    ne = jnp.asarray(n_electrons, dtype=dtype)
    wc = jnp.asarray(omega_c, dtype=dtype)
    m = jnp.asarray(mass, dtype=dtype)
    return (1.0 / jnp.sqrt(m * wc * ne)) * eta_d / jnp.power(1.0 + 2.0 * eta_d * eta_d, 0.75)


def cavity_nonlocal_coupling(
    eta: float | Array,
    n_electrons: float | Array,
    *,
    mass: float | Array = 1.0,
) -> Array:
    r"""Coefficient $\gamma_{\mathrm{cav}} = \frac{g^2}{m\Omega^2} = \frac{1}{m N_{\mathrm{e}}}\frac{\eta^2}{1 + 2\eta^2}$ of the nonlocal $-\gamma_{\mathrm{cav}}\hat{P}_{\mathrm{e}}^2$ term (`2404.14148` Eq. 13)."""
    eta_a = jnp.asarray(eta)
    dtype = jnp.result_type(eta_a, n_electrons, mass, 0.0)
    eta_d = eta_a.astype(dtype)
    ne = jnp.asarray(n_electrons, dtype=dtype)
    m = jnp.asarray(mass, dtype=dtype)
    e2 = eta_d * eta_d
    return e2 / (m * ne * (1.0 + 2.0 * e2))


def cavity_squeezed_photons(eta: float | Array) -> Array:
    r"""Background diamagnetic squeezing photon number $N_{\mathrm{ph}}(0, g) = \frac{1}{4}\!\left(\frac{\omega_{\mathrm{c}}}{\Omega} + \frac{\Omega}{\omega_{\mathrm{c}}} - 2\right)$ (`2404.14148` Eq. 23)."""
    eta_a = jnp.asarray(eta)
    dtype = jnp.result_type(eta_a, 0.0)
    ratio = jnp.sqrt(1.0 + 2.0 * eta_a.astype(dtype) ** 2)
    return 0.25 * (ratio + 1.0 / ratio - 2.0)


def kondo_induced_photons(
    P2_expect: float | Array,
    eta: float | Array,
    n_electrons: float | Array,
    *,
    omega_c: float | Array = 1.0,
    mass: float | Array = 1.0,
) -> Array:
    r"""Kondo-induced virtual photon occupation $\delta N_{\mathrm{ph}}(j, g) = \frac{\omega_{\mathrm{c}}}{\Omega}\xi_g^2 \langle \hat{P}_{\mathrm{e}}^2 \rangle_{\mathrm{GS}}$ (`2404.14148` Eq. 24)."""
    P2 = jnp.asarray(P2_expect)
    dtype = jnp.result_type(P2, eta, n_electrons, omega_c, mass, 0.0)
    eta_d = jnp.asarray(eta, dtype=dtype)
    wc = jnp.asarray(omega_c, dtype=dtype)
    Omega = cavity_renormalized_frequency(eta_d, omega_c=wc)
    xi_g = ad_length_scale(eta_d, n_electrons, omega_c=wc, mass=mass)
    return (wc / Omega) * (xi_g * xi_g) * P2.astype(dtype)


def photon_electron_entanglement(
    P2_expect: float | Array,
    eta: float | Array,
    n_electrons: float | Array,
    *,
    omega_c: float | Array = 1.0,
    mass: float | Array = 1.0,
) -> Array:
    r"""Leading $O(\xi_g^2)$ von Neumann entanglement entropy $S_{\mathrm{EE}}$ between cavity photons and electrons (`2404.14148` Eqs. 26–27).

    Evaluates $S_{\mathrm{EE}} = -\sum_{\sigma = \pm}\lambda_\sigma \ln \lambda_\sigma$
    in nats with $\lambda_\pm = \frac{1}{2}\big(1 \pm \sqrt{1 - 4\xi_g^2 \langle \hat{P}_{\mathrm{e}}^2 \rangle_{\mathrm{GS}}}\big)$.
    """
    P2 = jnp.asarray(P2_expect)
    dtype = jnp.result_type(P2, eta, n_electrons, omega_c, mass, 0.0)
    xi_g = ad_length_scale(eta, n_electrons, omega_c=omega_c, mass=mass).astype(dtype)
    x = jnp.clip(xi_g * xi_g * P2.astype(dtype), 0.0, 0.25)
    root = jnp.sqrt(jnp.maximum(0.0, 1.0 - 4.0 * x))
    lam_p = 0.5 * (1.0 + root)
    lam_m = 0.5 * (1.0 - root)
    safe_p = jnp.where(lam_p > 0.0, lam_p, 1.0)
    safe_m = jnp.where(lam_m > 0.0, lam_m, 1.0)
    return -(jnp.where(lam_p > 0.0, lam_p * jnp.log(safe_p), 0.0) + jnp.where(lam_m > 0.0, lam_m * jnp.log(safe_m), 0.0))


def poor_mans_kondo_temperature(
    eta: float | Array,
    j0: float | Array,
    n_electrons: float | Array,
    *,
    T_K0: float | Array = 1.0,
) -> Array:
    r"""Analytical poor person's scaling Kondo temperature $T_{\mathrm{K}}(\eta) = T_{\mathrm{K}0}\exp\!\left(\frac{2}{N_{\mathrm{e}}}\frac{\eta^2}{1 + 2\eta^2}\frac{1}{j_0}\right)$ (`2404.14148` Eq. 29)."""
    eta_a = jnp.asarray(eta)
    dtype = jnp.result_type(eta_a, j0, n_electrons, T_K0, 0.0)
    e2 = eta_a.astype(dtype) ** 2
    ne = jnp.asarray(n_electrons, dtype=dtype)
    j_d = jnp.asarray(j0, dtype=dtype)
    tk0 = jnp.asarray(T_K0, dtype=dtype)
    exponent = (2.0 / ne) * (e2 / (1.0 + 2.0 * e2)) / j_d
    return tk0 * jnp.exp(exponent)


def effective_mass_ratio(
    eta: float | Array,
    n_electrons: float | Array,
) -> Array:
    r"""Polaronic cavity mass enhancement $m_{\mathrm{eff}} / m = \left(1 - \frac{2}{N_{\mathrm{e}}}\frac{\eta^2}{1 + 2\eta^2}\right)^{-1}$ from poor person's scaling (`2404.14148` Appendix C)."""
    eta_a = jnp.asarray(eta)
    dtype = jnp.result_type(eta_a, n_electrons, 0.0)
    e2 = eta_a.astype(dtype) ** 2
    ne = jnp.asarray(n_electrons, dtype=dtype)
    return 1.0 / (1.0 - (2.0 / ne) * (e2 / (1.0 + 2.0 * e2)))


# ---------------------------------------------------------------------------
# Division-free real-symmetric (det, adjugate) with smooth AD through degeneracy
# ---------------------------------------------------------------------------


@jax.custom_jvp
def _sym_det_and_adj(K: Array) -> tuple[Array, Array]:
    r"""Exact real-symmetric $(\det K,\, \mathrm{adj}\, K)$ via `eigh`, smooth through repeated and zero eigenvalues."""
    K_s = 0.5 * (K + K.T)
    lam, V = jnp.linalg.eigh(K_s)
    pref = jnp.concatenate([jnp.ones((1,), dtype=lam.dtype), jnp.cumprod(lam[:-1])])
    suff = jnp.concatenate([jnp.cumprod(lam[1:][::-1])[::-1], jnp.ones((1,), dtype=lam.dtype)])
    mu = pref * suff
    det_K = jnp.prod(lam)
    adj_K = (V * mu[None, :]) @ V.T
    return det_K, 0.5 * (adj_K + adj_K.T)


@_sym_det_and_adj.defjvp
def _sym_det_and_adj_jvp(primals, tangents):
    (K,) = primals
    (dK,) = tangents
    K_s = 0.5 * (K + K.T)
    dK_s = 0.5 * (dK + dK.T)
    lam, V = jnp.linalg.eigh(K_s)
    m = lam.shape[0]
    order = jnp.argsort(jnp.abs(lam))
    s = lam[order]
    U = V[:, order]

    pref = jnp.concatenate([jnp.ones((1,), dtype=s.dtype), jnp.cumprod(s[:-1])])
    suff = jnp.concatenate([jnp.cumprod(s[1:][::-1])[::-1], jnp.ones((1,), dtype=s.dtype)])
    mu = pref * suff
    det_K = jnp.prod(s)
    adj_K = (U * mu[None, :]) @ U.T
    adj_K = 0.5 * (adj_K + adj_K.T)

    # Pairwise exclusion products P_{ij} = prod_{k != i, j} s_k (P_{ii} = 0) with zero division
    # at corank 1, 2, or >= 3, and zero 1/(s_i - s_j) denominator at repeated eigenvalues!
    if m >= 3:
        s_tail = s[2:]
        safe_tail = jnp.where(jnp.abs(s_tail) > 1.0e-300, s_tail, 1.0)
        pt_pref = jnp.concatenate([jnp.ones((1,), dtype=s.dtype), jnp.cumprod(s_tail[:-1])])
        pt_suff = jnp.concatenate([jnp.cumprod(s_tail[1:][::-1])[::-1], jnp.ones((1,), dtype=s.dtype)])
        pt_excl1 = pt_pref * pt_suff
        p_tail = jnp.prod(s_tail)
        has_3_zeros = jnp.abs(s[2]) <= 1.0e-300
        eye_t = jnp.eye(m - 2, dtype=s.dtype)
        P_tt = jnp.where(
            has_3_zeros,
            0.0,
            (s[0] * s[1]) * (pt_excl1[:, None] / safe_tail[None, :]),
        ) * (1.0 - eye_t)
        P_01 = jnp.array([[0.0, p_tail], [p_tail, 0.0]], dtype=s.dtype)
        P_0t = jnp.stack([s[1] * pt_excl1, s[0] * pt_excl1], axis=0)
        P = jnp.block([[P_01, P_0t], [P_0t.T, P_tt]])
    elif m == 2:
        P = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=s.dtype)
    else:
        P = jnp.zeros((1, 1), dtype=s.dtype)

    dK_u = U.T @ dK_s @ U
    ddet = jnp.sum(adj_K * dK_s)
    diag_d = P @ jnp.diagonal(dK_u)
    dadj = U @ (jnp.diag(diag_d) - P * dK_u) @ U.T
    return (det_K, adj_K), (ddet, 0.5 * (dadj + dadj.T))


# ---------------------------------------------------------------------------
# Hamiltonian and observables
# ---------------------------------------------------------------------------


class CavityKondoGroundResult(NamedTuple):
    r"""Result of variational cavity-Kondo ground-state minimization."""

    state: FermionGaussian
    orbitals: Array
    energy: float
    steps: int
    residual: float
    mz: float
    P2_expect: float


class CavityKondoSusceptibility(NamedTuple):
    r"""Impurity linear magnetic susceptibility and extracted Kondo temperature $T_{\mathrm{K}} = 1 / (4\chi_h)$."""

    T_K: float
    chi_h: float
    mz_0: float
    mz_h: float
    hz: float


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class CavityKondoHamiltonian:
    r"""Parity- and cavity-decoupled 1D Kondo Hamiltonian in momentum space (`2404.14148`).

    Represents the effective Hamiltonian after both $\hat{U}_{\mathrm{AD}}$ and
    $\hat{U}_{\mathrm{K}}$ (`SpinParityDecoupling(mode="spin_up")`):

    $$
    \hat{H}_{\mathrm{cK}} = \sum_{k,\sigma} \varepsilon_k \hat{c}^\dagger_{k\sigma}\hat{c}_{k\sigma}
        + \frac{1}{4}\sum_{k,k',\sigma,\sigma'} J_{kk'}\,\hat{\sigma}_{\mathrm{imp}}\cdot
          \big(\hat{c}^\dagger_{k\sigma}\vec{\sigma}^{\sigma\sigma'}\hat{c}_{k'\sigma'}\big)
        - \gamma_{\mathrm{cav}}\,\hat{P}_{\mathrm{e}}^2
        - \frac{h_z}{2}\hat{\sigma}^z_{\mathrm{imp}},
    $$

    with $\hat{P}_{\mathrm{e}} = \sum_{k,\sigma} k\,\hat{c}^\dagger_{k\sigma}\hat{c}_{k\sigma}$,
    $\gamma_{\mathrm{cav}} = \frac{g^2}{m\Omega^2}$, and
    $J_{kk'} = J_{\mathrm{mat}}\big(1 - \frac{1}{2}\xi_g^2(k - k')^2\big)$
    (set `xi_g2 = 0` for the main-text Eq. (13) effective Hamiltonian, or `xi_g2 = xi_g**2`
    for Appendix A Eq. (A18)).

    Compatible with both general `FermionGaussian` drivers (`driver.GroundState`,
    `driver.RealTime`, `kondo_parity.solve_parity_ground`) and the fast $O(M^3)$
    real-Slater Grassmann solver `solve_cavity_kondo_ground`.
    """

    eps_k: Array
    k_vec: Array
    J_mat: Array
    gamma_cav: Array
    xi_g2: Array
    hz: Array
    sigma_x_imp: Array
    L_ring: Array
    sector = "fermion"
    complex_frame = True

    @classmethod
    def from_ring(
        cls,
        n_cutoff: int,
        n_electrons: int | float,
        j: float | Array,
        eta: float | Array = 0.0,
        *,
        L: float | None = None,
        E_F: float | None = None,
        omega_c: float = 1.0,
        mass: float = 1.0,
        hz: float | Array = 0.0,
        sigma_x_imp: float | Array = -1.0,
        include_momentum_exchange: bool = False,
        n_F: float | None = None,
        dtype=jnp.float64,
    ) -> "CavityKondoHamiltonian":
        r"""Build a 1D periodic-ring cavity-Kondo Hamiltonian with $k_n = 2\pi n / L$ ($|n| \le N_\Lambda$).

        Parameters
        ----------
        n_cutoff : int
            Momentum cutoff integer $N_\Lambda$; number of spatial momentum modes is $M = 2 N_\Lambda + 1$.
        n_electrons : int or float
            Collective conduction-electron count $N_{\mathrm{e}}$ entering $\eta = \sqrt{N_{\mathrm{e}}} g / \omega_{\mathrm{c}}$
            and the Fermi wavevector $k_{\mathrm{F}} = 2\pi n_{\mathrm{F}} / L$.
        j : float or Array
            Dimensionless Kondo exchange $j = \rho_{\mathrm{F}} J$ with 1D per-spin Fermi DOS
            $\rho_{\mathrm{F}} = L m / (\pi k_{\mathrm{F}})$.
        eta : float or Array, optional
            Dimensionless collective light–matter coupling $\eta = \sqrt{N_{\mathrm{e}}} g / \omega_{\mathrm{c}}$.
        L : float or None, optional
            Periodic ring circumference $L$. Mutually exclusive with `E_F`. If neither `L` nor `E_F`
            is given, defaults to unit density $L = N_{\mathrm{e}}$ ($k_{\mathrm{F}} = \pi/2$,
            $E_{\mathrm{F}} = \pi^2 / (8 m)$).
        E_F : float or None, optional
            Fermi energy $E_{\mathrm{F}} = k_{\mathrm{F}}^2 / (2m)$ in units of $\omega_{\mathrm{c}} = 1$.
        omega_c : float, optional
            Bare cavity photon frequency $\omega_{\mathrm{c}}$ (default `1.0`).
        mass : float, optional
            Bare electron effective mass $m$ (default `1.0`).
        hz : float or Array, optional
            Impurity Zeeman field $h_z$ in $H_Z = -\frac{1}{2} h_z \sigma^z_{\mathrm{imp}}$.
        sigma_x_imp : float or Array, optional
            Parity sector $\sigma^x_{\mathrm{imp}} \in \{+1, -1\}$ (default `-1.0` for `open_above`
            singlet filling $N_{\mathrm{fill}} = 4 n_{\mathrm{F}}^{\mathrm{int}} + 3$).
        include_momentum_exchange : bool, optional
            If `True`, retains the $O(\xi_g^2)$ momentum-dependent exchange
            $J_{kk'} = \big(1 - \frac{1}{2}\xi_g^2(k - k')^2\big) J_0$ from Appendix A Eq. (A18).
        n_F : float or None, optional
            Continuous Fermi-shell index $n_{\mathrm{F}}$ (defaults to `n_electrons / 4.0`).
        dtype : Any, optional
            Floating-point dtype for Hamiltonian leaves (default `jnp.float64`).
        """
        if L is not None and E_F is not None:
            raise ValueError("Specify at most one of `L` and `E_F`.")
        if n_cutoff < 1:
            raise ValueError(f"n_cutoff must be >= 1, got {n_cutoff}.")
        nf_val = float(n_electrons) / 4.0 if n_F is None else float(n_F)
        if L is not None:
            L_val = float(L)
            dk = 2.0 * math.pi / L_val
        elif E_F is not None:
            k_F = math.sqrt(2.0 * float(mass) * float(E_F))
            dk = k_F / nf_val
            L_val = 2.0 * math.pi / dk
        else:
            L_val = float(n_electrons)
            dk = 2.0 * math.pi / L_val

        n_grid = jnp.arange(-n_cutoff, n_cutoff + 1, dtype=dtype)
        k_vec = dk * n_grid
        eps_k = (0.5 / float(mass)) * (k_vec * k_vec)

        # 1D per-spin Fermi DOS summing both +k_F and -k_F branches: rho_F = 2 m / (dk^2 * n_F) = L m / (pi k_F)
        rho_F = (2.0 * float(mass)) / (dk * dk * nf_val)
        J_mat = jnp.asarray(j, dtype=dtype) / jnp.asarray(rho_F, dtype=dtype)
        gamma_cav = cavity_nonlocal_coupling(eta, n_electrons, mass=mass).astype(dtype)
        xi_g = ad_length_scale(eta, n_electrons, omega_c=omega_c, mass=mass).astype(dtype)
        xi_g2 = (xi_g * xi_g) if include_momentum_exchange else jnp.asarray(0.0, dtype=dtype)

        return cls(
            eps_k=eps_k,
            k_vec=k_vec,
            J_mat=J_mat,
            gamma_cav=gamma_cav,
            xi_g2=xi_g2,
            hz=jnp.asarray(hz, dtype=dtype),
            sigma_x_imp=jnp.asarray(sigma_x_imp, dtype=dtype),
            L_ring=jnp.asarray(L_val, dtype=dtype),
        )

    @property
    def n_momenta(self) -> int:
        """Number of momentum modes per spin $M = 2 N_\\Lambda + 1$."""
        return int(self.eps_k.shape[0])

    @property
    def n_cutoff(self) -> int:
        """Momentum cutoff integer $N_\\Lambda = (M - 1) / 2$."""
        return (self.n_momenta - 1) // 2

    @property
    def unitary(self) -> SpinParityDecoupling:
        """Underlying `SpinParityDecoupling(mode="spin_up")` unitary."""
        return SpinParityDecoupling(sector_sign=self.sigma_x_imp, mode="spin_up")

    def exchange_matrix(self) -> Array:
        r"""Return the $M \times M$ dimensionless exchange weight matrix $W_{kk'} = 1 - \frac{1}{2}\xi_g^2(k - k')^2$."""
        diff = self.k_vec[:, None] - self.k_vec[None, :]
        return 1.0 - 0.5 * self.xi_g2 * (diff * diff)

    def to_parity_kondo(self) -> ParityKondoHamiltonian:
        r"""Convert a zero-cavity ($\gamma_{\mathrm{cav}} = 0$) instance into `ParityKondoHamiltonian`."""
        W = self.exchange_matrix()
        J_full = self.J_mat * W
        return ParityKondoHamiltonian.create(
            jnp.diag(self.eps_k),
            Jx=J_full,
            Jy=J_full,
            Jz=J_full,
            hz=self.hz,
            U_attr=0.0,
            Delta_bcs=0.0,
            sigma_x_imp=self.sigma_x_imp,
            mode="spin_up",
            kondo_sites=None,
        )

    def total_momentum_squared(self, state: FermionGaussian) -> Array:
        r"""Exact Wick expectation $\langle \hat{P}_{\mathrm{e}}^2 \rangle_{\mathrm{GS}}$ for any pure, paired, or thermal `FermionGaussian`."""
        Gf = state.Gamma_f
        n = Gf.shape[-1] // 2
        rho = Gf[n:, n:]
        kappa_dag = Gf[n:, :n]
        p = jnp.concatenate([self.k_vec, self.k_vec])
        n_diag = jnp.diagonal(rho)
        P_mean = jnp.sum(p * n_diag)
        p_outer = p[:, None] * p[None, :]
        return jnp.real(
            P_mean * P_mean
            + jnp.sum((p * p) * n_diag)
            - jnp.sum(p_outer * (rho.real**2 + rho.imag**2))
            + jnp.sum(p_outer * (kappa_dag.real**2 + kappa_dag.imag**2))
        )

    def total_momentum_squared_orbitals(self, U: Array) -> Array:
        r"""Fast $O(M N_{\mathrm{e}}^2)$ expectation $\langle \hat{P}_{\mathrm{e}}^2 \rangle$ for real orthonormal Slater orbitals `U` of shape `(2M, N_e)`."""
        p = jnp.concatenate([self.k_vec, self.k_vec])
        n_diag = jnp.sum(U * U, axis=1)
        P_mean = jnp.sum(p * n_diag)
        M_p = U.T @ (p[:, None] * U)
        return P_mean * P_mean + jnp.sum((p * p) * n_diag) - jnp.sum(M_p * M_p)

    def energy(self, state: FermionGaussian) -> Array:
        r"""Exact variational energy $\langle \hat{U}_{\mathrm{K}}^\dagger \hat{H}_{\mathrm{cK}} \hat{U}_{\mathrm{K}} \rangle_G$ for arbitrary `FermionGaussian` states.

        Exploits the rank-3 factorization $W_{kk'} = 1 - \frac{1}{2}\xi_g^2(k - k')^2$
        so `SpinParityDecoupling.parity_moments_rows` contracts only 6 Majorana linear
        forms regardless of $M$.
        """
        Gf = state.Gamma_f
        n = Gf.shape[-1] // 2
        M = n // 2
        s = self.sigma_x_imp

        rho = Gf[n:, n:]
        rho_dn = rho[:M, :M]
        rho_up = rho[M:, M:]
        rho_ud = rho[M:, :M]
        rho_du = rho[:M, M:]

        E_kin = jnp.sum(self.eps_k * (jnp.diagonal(rho_dn) + jnp.diagonal(rho_up)))
        E_cav = -self.gamma_cav * self.total_momentum_squared(state)

        W = self.exchange_matrix()
        E_Sx = 0.25 * s * self.J_mat * jnp.sum(W * (rho_ud + rho_du))

        cdtype = jnp.result_type(Gf, 1j)
        v0 = jnp.ones((M,), dtype=cdtype)
        v1 = self.k_vec.astype(cdtype)
        v2 = (self.k_vec * self.k_vec).astype(cdtype)
        z = jnp.zeros((M,), dtype=cdtype)
        rows_cdag = jnp.stack(
            [
                jnp.concatenate([0.5 * v0, z, -0.5j * v0, z]),
                jnp.concatenate([0.5 * v1, z, -0.5j * v1, z]),
                jnp.concatenate([0.5 * v2, z, -0.5j * v2, z]),
                jnp.concatenate([z, 0.5 * v0, z, -0.5j * v0]),
                jnp.concatenate([z, 0.5 * v1, z, -0.5j * v1]),
                jnp.concatenate([z, 0.5 * v2, z, -0.5j * v2]),
            ],
            axis=0,
        )
        rows_c = jnp.conj(rows_cdag)
        p_val, G_P = self.unitary.parity_moments_rows(Gf, rows_cdag, rows_c)

        c_xi = self.xi_g2.astype(cdtype)
        C3 = jnp.array(
            [
                [1.0, 0.0, -0.5 * c_xi],
                [0.0, c_xi, 0.0],
                [-0.5 * c_xi, 0.0, 0.0],
            ],
            dtype=cdtype,
        )
        G_dn = G_P[:3, :3]
        G_up = G_P[3:, 3:]
        G_ud = G_P[3:, :3]
        G_du = G_P[:3, 3:]
        E_PSy = 0.25 * self.J_mat * jnp.sum(C3 * (-G_ud + G_du))
        E_PSz = 0.25 * s * self.J_mat * jnp.sum(C3 * (G_up - G_dn))
        E_Phz = -0.5 * s * self.hz * p_val
        return jnp.real(E_kin + E_cav + E_Sx + E_PSy + E_PSz + E_Phz)

    def energy_orbitals(self, U: Array) -> Array:
        r"""Fast pure-real $O(M^3)$ variational energy directly on orthonormal Slater orbitals `U` of shape `(2M, N_e)`.

        Mathematically identical to `energy(FermionGaussian.from_density(U @ U.T))`
        for all real particle-number-conserving Slater determinants, using the
        division-free symmetric adjugate `_sym_det_and_adj` on $K_{\uparrow\uparrow} = 2\rho_{\uparrow\uparrow} - I_M$.
        """
        M = self.n_momenta
        s = self.sigma_x_imp
        sign_M = -1.0 if (M % 2 == 1) else 1.0
        rho = U @ U.T
        rho_dn = rho[:M, :M]
        rho_up = rho[M:, M:]
        rho_ud = rho[M:, :M]

        E_kin = jnp.sum(self.eps_k * (jnp.diagonal(rho_dn) + jnp.diagonal(rho_up)))
        E_cav = -self.gamma_cav * self.total_momentum_squared_orbitals(U)

        V3 = jnp.stack(
            [jnp.ones((M,), dtype=U.dtype), self.k_vec, self.k_vec * self.k_vec], axis=1
        )
        C3 = jnp.array(
            [
                [1.0, 0.0, -0.5 * self.xi_g2],
                [0.0, self.xi_g2, 0.0],
                [-0.5 * self.xi_g2, 0.0, 0.0],
            ],
            dtype=U.dtype,
        )
        S_ud = V3.T @ rho_ud @ V3
        E_Sx = 0.5 * s * self.J_mat * jnp.sum(C3 * S_ud)

        K_uu = 2.0 * rho_up - jnp.eye(M, dtype=U.dtype)
        det_K, adj_K = _sym_det_and_adj(K_uu)
        p_val = sign_M * det_K
        s_adj = sign_M * adj_K

        R_ud = rho_ud @ V3
        R_uu = rho_up @ V3
        R_uc = V3 - R_uu
        A_ud = s_adj @ R_ud
        A_uu = s_adj @ R_uu

        G_dd = p_val * (V3.T @ rho_dn @ V3) - 2.0 * (R_ud.T @ A_ud)
        G_uu = p_val * (V3.T @ rho_up @ V3) + 2.0 * (R_uc.T @ A_uu)
        G_ud = p_val * S_ud + 2.0 * (R_uc.T @ A_ud)
        G_du = p_val * S_ud.T - 2.0 * (R_ud.T @ A_uu)

        E_PSy = 0.25 * self.J_mat * jnp.sum(C3 * (-G_ud + G_du))
        E_PSz = 0.25 * s * self.J_mat * jnp.sum(C3 * (G_uu - G_dd))
        E_Phz = -0.5 * s * self.hz * p_val
        return E_kin + E_cav + E_Sx + E_PSy + E_PSz + E_Phz

    def impurity_mz(self, state: FermionGaussian) -> Array:
        r"""Impurity magnetization $\langle \hat{\sigma}^z_{\mathrm{imp}} \rangle = \sigma^x_{\mathrm{imp}}\langle \hat{P}_{\mathrm{bath}} \rangle_{\mathrm{GS}} \in [-1, 1]$."""
        M = self.n_momenta
        Gm = fermions.majorana_covariance(state.Gamma_f)
        up_idx = jnp.arange(M, 2 * M, dtype=jnp.int32)
        p_val = fermion_twist.fermion_parity_expect(Gm, up_idx, is_majorana=True)
        return jnp.real(self.sigma_x_imp * p_val)

    def impurity_mz_orbitals(self, U: Array) -> Array:
        r"""Fast impurity magnetization $\langle \hat{\sigma}^z_{\mathrm{imp}} \rangle$ from real Slater orbitals `U`."""
        M = self.n_momenta
        sign_M = -1.0 if (M % 2 == 1) else 1.0
        U_up = U[M:, :]
        K_uu = 2.0 * (U_up @ U_up.T) - jnp.eye(M, dtype=U.dtype)
        det_K, _ = _sym_det_and_adj(K_uu)
        return self.sigma_x_imp * sign_M * det_K

    def impurity_sz(self, state: FermionGaussian) -> Array:
        r"""Impurity spin $\langle \hat{S}^z_{\mathrm{imp}} \rangle = \frac{1}{2}\langle \hat{\sigma}^z_{\mathrm{imp}} \rangle \in [-\frac{1}{2}, \frac{1}{2}]$."""
        return 0.5 * self.impurity_mz(state)

    def momentum_spin_correlations(self, state: FermionGaussian) -> Array:
        r"""Exact $M \times M$ momentum-space impurity–electron spin correlation $\chi_{kk'} = \frac{1}{4}\langle \vec{\sigma}_{\mathrm{imp}}\cdot(\hat{c}^\dagger_k\vec{\sigma}\hat{c}_{k'}) \rangle$.

        Satisfies the Kondo singlet sum rule $\mathrm{Tr}(\chi) = \sum_k \chi_{kk} = \langle \vec{S}_{\mathrm{imp}}\cdot\vec{S}_{\mathrm{bath}} \rangle = -\frac{3}{4}$.
        """
        Gf = state.Gamma_f
        n = Gf.shape[-1] // 2
        M = n // 2
        s = self.sigma_x_imp
        rho = Gf[n:, n:]
        chi_x = 0.25 * s * (rho[M:, :M] + rho[:M, M:])
        cdtype = jnp.result_type(Gf, 1j)
        all_idx = jnp.arange(n, dtype=jnp.int32)
        rows_cd = fermion_twist.mode_majorana_rows(n, all_idx, dagger=True, dtype=cdtype)
        rows_c = fermion_twist.mode_majorana_rows(n, all_idx, dagger=False, dtype=cdtype)
        _, rho_P = self.unitary.parity_moments_rows(Gf, rows_cd, rows_c)
        chi_y = 0.25 * (-rho_P[M:, :M] + rho_P[:M, M:])
        chi_z = 0.25 * s * (rho_P[M:, M:] - rho_P[:M, :M])
        return jnp.real(chi_x + chi_y + chi_z)

    def momentum_spin_correlations_orbitals(self, U: Array) -> Array:
        r"""Fast pure-real $M \times M$ momentum-space correlation $\chi_{kk'}$ from real Slater orbitals `U`."""
        M = self.n_momenta
        s = self.sigma_x_imp
        sign_M = -1.0 if (M % 2 == 1) else 1.0
        eye_M = jnp.eye(M, dtype=U.dtype)
        rho = U @ U.T
        rho_dn = rho[:M, :M]
        rho_up = rho[M:, M:]
        rho_ud = rho[M:, :M]
        rho_du = rho[:M, M:]
        det_K, adj_K = _sym_det_and_adj(2.0 * rho_up - eye_M)
        p_val = sign_M * det_K
        s_adj = sign_M * adj_K
        A_ud = s_adj @ rho_ud
        A_uu = s_adj @ rho_up
        R_uc = eye_M - rho_up
        G_dd = p_val * rho_dn - 2.0 * (rho_ud.T @ A_ud)
        G_uu = p_val * rho_up + 2.0 * (R_uc.T @ A_uu)
        G_ud = p_val * rho_ud + 2.0 * (R_uc.T @ A_ud)
        G_du = p_val * rho_du - 2.0 * (rho_ud.T @ A_uu)
        return 0.25 * (s * (rho_ud + rho_du) + (-G_ud + G_du) + s * (G_uu - G_dd))


# ---------------------------------------------------------------------------
# Real-space Kondo screening cloud & length extraction
# ---------------------------------------------------------------------------


def cumulative_kondo_screening(
    chi_kk: Array | np.ndarray,
    r_grid: Array | np.ndarray,
) -> np.ndarray:
    r"""Exact continuous cumulative spin screening integral $I(r) = \int_{-rL}^{+rL} dx\,\langle \vec{S}_{\mathrm{imp}}\cdot\vec{s}(x) \rangle$.

    Evaluates the Fourier integral analytically on the periodic ring $x \in [-L/2, L/2]$
    for fractional radius $r = \xi / L \in [0, \frac{1}{2}]$:

    $$
    I(r) = 2 r S_0 + 4 r \sum_{q = 1}^{M - 1} S_q\,\mathrm{sinc}(2 q r),
    \qquad S_q = \sum_{n' - n = q} \chi_{n, n'},
    $$

    where $\mathrm{sinc}(u) = \sin(\pi u) / (\pi u)$ and $I(\frac{1}{2}) = S_0 = \mathrm{Tr}(\chi) = -\frac{3}{4}$ identically.
    """
    ck = np.asarray(chi_kk, dtype=np.float64)
    M = ck.shape[0]
    r = np.asarray(r_grid, dtype=np.float64)
    S_diag = np.array([np.trace(ck, offset=q) for q in range(M)], dtype=np.float64)
    q_pos = np.arange(1, M, dtype=np.float64)
    return 2.0 * r * S_diag[0] + 4.0 * r * (np.sinc(2.0 * r[:, None] * q_pos[None, :]) @ S_diag[1:])


def extract_kondo_length_ratio(
    chi_kk: Array | np.ndarray,
    *,
    f: float = 0.03,
    n_grid: int = 4001,
    normalize_to_sum: bool = False,
) -> tuple[float, float]:
    r"""Extract dimensionless Kondo screening length $\xi_{\mathrm{K}} / L$ where $I(\xi_{\mathrm{K}} / L) = -\frac{3}{4}(1 - f)$ (`2404.14148` Fig. 2b).

    Returns `(xi_over_L, total_sum)` where `total_sum = Tr(chi_kk)`. By default compares
    directly against the exact singlet sum rule $-\frac{3}{4}(1 - f)$ (default $1 - f = 0.97$).
    """
    ck = np.asarray(chi_kk, dtype=np.float64)
    total_sum = float(np.trace(ck))
    r_grid = np.linspace(0.0, 0.5, n_grid)
    I_r = cumulative_kondo_screening(ck, r_grid)
    denom = total_sum if normalize_to_sum else -0.75
    frac = I_r / denom
    target = 1.0 - f
    hits = np.where(frac >= target)[0]
    if len(hits) == 0:
        return float("nan"), total_sum
    i0 = int(hits[0])
    if i0 == 0:
        return 0.0, total_sum
    t = (target - frac[i0 - 1]) / max(frac[i0] - frac[i0 - 1], 1.0e-15)
    return float(r_grid[i0 - 1] + t * (r_grid[i0] - r_grid[i0 - 1])), total_sum


# ---------------------------------------------------------------------------
# Singlet orbital seeds, compiled Grassmann solver, and susceptibility
# ---------------------------------------------------------------------------


def singlet_orbital_seed(
    n_cutoff: int,
    n_fermi_shell: int,
    *,
    fill_mode: str = "open_above",
    dtype=jnp.float64,
) -> tuple[Array, float]:
    r"""Construct an exact $S_{\mathrm{tot}} = 0$ parity-decoupled real Slater seed `(U0, sigma_x_imp)`.

    In the even/odd standing-wave basis ($\cos(k_n x)$ for $n = 0 \dots N_\Lambda$,
    $\sin(k_n x)$ for $n = 1 \dots N_\Lambda$):

    - `fill_mode="open_above"` (default): fills the closed Fermi sea $|n| \le n_{\mathrm{F}}$
      ($4 n_{\mathrm{F}} + 2$ paired electrons) plus one spin-singlet electron
      $\frac{1}{\sqrt{2}}(|\downarrow\rangle - |\uparrow\rangle)$ in the lowest unfilled
      symmetric mode $\cos(k_{n_{\mathrm{F}} + 1} x)$. Gives $N_{\mathrm{fill}} = 4 n_{\mathrm{F}} + 3$
      (half-filling $M = 2 N_\Lambda + 1$ when $N_\Lambda = 2 n_{\mathrm{F}} + 1$) and
      $\sigma^x_{\mathrm{imp}} = (-1)^{2 n_{\mathrm{F}} + 1} = -1$.
    - `fill_mode="open_below"`: fills $n_{\mathrm{F}}$ $\cos$-pairs and $n_{\mathrm{F}}$ $\sin$-pairs
      ($4 n_{\mathrm{F}}$ paired electrons) plus one spin-singlet electron in $\cos(k_{n_{\mathrm{F}}} x)$.
      Gives $N_{\mathrm{fill}} = 4 n_{\mathrm{F}} + 1$ and $\sigma^x_{\mathrm{imp}} = +1$.
    """
    M = 2 * n_cutoff + 1
    cos_vecs = [np.eye(M)[n_cutoff]]
    sin_vecs = []
    inv_s2 = 1.0 / math.sqrt(2.0)
    for m_i in range(1, n_cutoff + 1):
        vc = np.zeros(M, dtype=np.float64)
        vc[n_cutoff + m_i] = inv_s2
        vc[n_cutoff - m_i] = inv_s2
        vs = np.zeros(M, dtype=np.float64)
        vs[n_cutoff + m_i] = inv_s2
        vs[n_cutoff - m_i] = -inv_s2
        cos_vecs.append(vc)
        sin_vecs.append(vs)

    if fill_mode == "open_above":
        if n_fermi_shell + 1 > n_cutoff:
            raise ValueError("open_above requires n_fermi_shell + 1 <= n_cutoff.")
        n_cos_pairs = n_fermi_shell + 1
        n_sin_pairs = n_fermi_shell
        singlet_idx = n_fermi_shell + 1
    elif fill_mode == "open_below":
        if n_fermi_shell > n_cutoff or n_fermi_shell < 1:
            raise ValueError("open_below requires 1 <= n_fermi_shell <= n_cutoff.")
        n_cos_pairs = n_fermi_shell
        n_sin_pairs = n_fermi_shell
        singlet_idx = n_fermi_shell
    else:
        raise ValueError(f"Unknown fill_mode {fill_mode!r}; expected 'open_above' or 'open_below'.")

    cols: list[np.ndarray] = []
    zeros_M = np.zeros(M, dtype=np.float64)
    for i in range(n_cos_pairs):
        v = cos_vecs[i]
        cols.append(np.concatenate([v, zeros_M]))
        cols.append(np.concatenate([zeros_M, v]))
    for i in range(n_sin_pairs):
        v = sin_vecs[i]
        cols.append(np.concatenate([v, zeros_M]))
        cols.append(np.concatenate([zeros_M, v]))
    v_s = cos_vecs[singlet_idx]
    cols.append(np.concatenate([v_s, -v_s]) * inv_s2)

    n_pairs = n_cos_pairs + n_sin_pairs
    sigma_x = 1.0 if (n_pairs % 2 == 0) else -1.0
    return jnp.asarray(np.column_stack(cols), dtype=dtype), sigma_x


def _solve_orbitals_core(
    H: CavityKondoHamiltonian,
    U0: Array,
    *,
    gtol: float = 1.0e-10,
    max_steps: int = 600,
    alpha0: float = 1.0,
):
    scale = jnp.maximum(jnp.max(jnp.abs(H.eps_k)), jnp.asarray(1.0e-12, dtype=H.eps_k.dtype))
    res = minimizers.grassmann_rcg(
        lambda U, ham, s: ham.energy_orbitals(U) / s,
        U0,
        H,
        scale,
        gtol=gtol,
        max_steps=max_steps,
        alpha0=alpha0,
    )
    return res, scale


_solve_orbitals_jit = jax.jit(
    _solve_orbitals_core, static_argnames=("gtol", "max_steps", "alpha0")
)


def solve_cavity_kondo_ground(
    H: CavityKondoHamiltonian,
    U_init: Array,
    *,
    gtol: float = 1.0e-10,
    max_steps: int = 600,
    alpha0: float = 1.0,
) -> CavityKondoGroundResult:
    r"""Relax real Slater orbitals `U_init` to the cavity-Kondo variational ground state via `minimizers.grassmann_rcg`.

    Works on the particle-number-conserving Grassmann manifold $\mathrm{Gr}(N_{\mathrm{fill}}, 2M)$,
    normalizing the objective by $\max_k |\varepsilon_k|$ so convergence tolerances are
    scale-invariant with respect to ring circumference $L$.
    """
    res, scale = _solve_orbitals_jit(H, U_init, gtol=gtol, max_steps=max_steps, alpha0=alpha0)
    U_opt = res.x
    rho = U_opt @ U_opt.T
    state = FermionGaussian.from_density(rho)
    mz = float(H.impurity_mz_orbitals(U_opt))
    P2 = float(H.total_momentum_squared_orbitals(U_opt))
    return CavityKondoGroundResult(
        state=state,
        orbitals=U_opt,
        energy=float(res.value * scale),
        steps=int(res.steps),
        residual=float(res.gradient * scale),
        mz=mz,
        P2_expect=P2,
    )


def extract_kondo_temperature(
    H: CavityKondoHamiltonian,
    U_gs: Array,
    *,
    hz: float | None = None,
    gtol: float = 1.0e-11,
    max_steps: int = 400,
    alpha0: float = 1.0,
) -> CavityKondoSusceptibility:
    r"""Extract impurity susceptibility $\chi_h = \partial\langle \hat{S}^z_{\mathrm{imp}} \rangle / \partial h|_{h=0}$ and $T_{\mathrm{K}} = 1 / (4\chi_h)$.

    Warm-starts from the zero-field ground-state orbitals `U_gs` at a small Zeeman
    field `hz` (auto-scaled to $10^{-4} \max(\varepsilon_k) / 4$ if omitted) so that
    $h_z / T_{\mathrm{K}} \sim 10^{-4}$ stays strictly in the linear-response regime.

    The finite difference divides the converged magnetization by `hz`, so a
    residual gradient of size `gtol` (in units of $\max_k \varepsilon_k$) leaves a
    relative error of order $\mathrm{gtol}\,\max_k \varepsilon_k / h_z$ in
    $T_{\mathrm{K}}$: about $4 \times 10^{-8}$ at `gtol=1e-12` with the default
    field. Values of $T_{\mathrm{K}}$ obtained from different warm starts agree
    only to this accuracy.
    """
    mz_0 = float(H.impurity_mz_orbitals(U_gs))
    if hz is None:
        e_scale = float(jnp.max(H.eps_k))
        hz_val = max(1.0e-4 * 0.25 * e_scale, 1.0e-10)
    else:
        hz_val = float(hz)
    H_h = copy.replace(H, hz=jnp.asarray(hz_val, dtype=H.hz.dtype))
    res_h, _ = _solve_orbitals_jit(H_h, U_gs, gtol=gtol, max_steps=max_steps, alpha0=alpha0)
    mz_h = float(H_h.impurity_mz_orbitals(res_h.x))
    chi_h = 0.5 * (mz_h - mz_0) / hz_val
    T_K = 1.0 / (4.0 * chi_h) if abs(chi_h) > 1.0e-15 else float("inf")
    return CavityKondoSusceptibility(
        T_K=T_K,
        chi_h=chi_h,
        mz_0=mz_0,
        mz_h=mz_h,
        hz=hz_val,
    )


__all__ = [
    "CavityKondoGroundResult",
    "CavityKondoHamiltonian",
    "CavityKondoSusceptibility",
    "ad_length_scale",
    "cavity_nonlocal_coupling",
    "cavity_renormalized_frequency",
    "cavity_squeezed_photons",
    "cavity_squeezing_parameter",
    "cumulative_kondo_screening",
    "effective_mass_ratio",
    "extract_kondo_length_ratio",
    "extract_kondo_temperature",
    "kondo_induced_photons",
    "photon_electron_entanglement",
    "poor_mans_kondo_temperature",
    "singlet_orbital_seed",
    "solve_cavity_kondo_ground",
]
