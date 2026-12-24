r"""Kondo impurity in a one-dimensional electron gas that couples to a cavity mode.

Model of J. Mochida and Y. Ashida, *Cavity-enhanced Kondo effect*, Phys. Rev. B **110**, 035158 (2024)
([arXiv:2404.14148](https://arxiv.org/abs/2404.14148)). Two unitary transformations remove the
photon and the impurity spin:

1. After a Bogoliubov transformation of the photon, the asymptotically decoupling transformation
   $\hat{U}_{\mathrm{AD}} = \exp\big(\xi_g \hat{P}_{\mathrm{e}}(\hat{b}^\dagger - \hat{b})\big)$ replaces the
   light–matter coupling by the attraction $-\gamma_{\mathrm{cav}} \hat{P}_{\mathrm{e}}^2$, where
   $\hat{P}_{\mathrm{e}}$ is the total momentum of the electrons. In second order of $\xi_g$ it also
   changes the exchange to $J_{kk'} = J \big(1 - \frac{1}{2}\xi_g^2 (k - k')^2\big)$ (Appendix A, Eq. (A18)).
2. `SpinParityDecoupling` with the parity of the spin-up electrons commutes with
   $\hat{P}_{\mathrm{e}}$ and leaves the sign $\sigma^x_{\mathrm{imp}} = \pm 1$ in place of the impurity spin.

What remains is a `ParityKondoHamiltonian` in momentum space with the attraction added. Its
variational states are Gaussian states of the electrons. Conventions follow `NOTATION.md`: the
spin-down modes $0, \dots, M - 1$ precede the spin-up modes, and entropies are in nats.
"""

import copy
from dataclasses import dataclass
from functools import partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import xlog1py, xlogy

from .. import minimizers
from ..gaussian import fermions
from ..observable import spectra
from ..results import SolveResult
from ..vqs import FermionGaussian, SlaterKet
from .kondo_parity import ParityKondoHamiltonian
from .kondo_parity._common import _bath_moments
from .kondo_parity.seeds import _paired_sea_spinor

# ---------------------------------------------------------------------------
# Cavity: transformation, photons and poor person's scaling
# ---------------------------------------------------------------------------


def cavity_renormalized_frequency(eta: float | Array, *, omega_c: float | Array = 1.0) -> Array:
    r"""Cavity frequency $\Omega = \omega_{\mathrm{c}}\sqrt{1 + 2\eta^2}$ with the diamagnetic term (`2404.14148` Eq. 9).

    Here $\eta = \sqrt{N_{\mathrm{e}}}\, g / \omega_{\mathrm{c}}$ is the collective light–matter coupling.
    """
    return omega_c * jnp.sqrt(1.0 + 2.0 * jnp.square(eta))


def ad_length_scale(
    eta: float | Array, n_electrons: float | Array, *, omega_c: float | Array = 1.0, mass: float | Array = 1.0
) -> Array:
    r"""Length $\xi_g = \frac{1}{\sqrt{m\omega_{\mathrm{c}}}}\frac{\eta}{\sqrt{N_{\mathrm{e}}}(1 + 2\eta^2)^{3/4}}$ of the asymptotically decoupling transformation (`2404.14148` Eq. 11)."""
    return eta / (jnp.sqrt(mass * omega_c * n_electrons) * (1.0 + 2.0 * jnp.square(eta)) ** 0.75)


def cavity_nonlocal_coupling(
    eta: float | Array, n_electrons: float | Array, *, mass: float | Array = 1.0
) -> Array:
    r"""Coefficient $\gamma_{\mathrm{cav}} = \frac{g^2}{m\Omega^2} = \frac{1}{m N_{\mathrm{e}}}\frac{\eta^2}{1 + 2\eta^2}$ of the attraction $-\gamma_{\mathrm{cav}}\hat{P}_{\mathrm{e}}^2$ (`2404.14148` Eq. 13)."""
    eta_squared = jnp.square(eta)
    return eta_squared / (mass * n_electrons * (1.0 + 2.0 * eta_squared))


def kondo_induced_photons(
    P2_expect: float | Array,
    eta: float | Array,
    n_electrons: float | Array,
    *,
    omega_c: float | Array = 1.0,
    mass: float | Array = 1.0,
) -> Array:
    r"""Virtual photons $\delta N_{\mathrm{ph}} = \frac{\omega_{\mathrm{c}}}{\Omega}\xi_g^2 \langle \hat{P}_{\mathrm{e}}^2 \rangle$ induced by the Kondo effect (`2404.14148` Eq. 24)."""
    xi_g = ad_length_scale(eta, n_electrons, omega_c=omega_c, mass=mass)
    return omega_c / cavity_renormalized_frequency(eta, omega_c=omega_c) * xi_g**2 * P2_expect


def photon_electron_entanglement(
    P2_expect: float | Array,
    eta: float | Array,
    n_electrons: float | Array,
    *,
    omega_c: float | Array = 1.0,
    mass: float | Array = 1.0,
) -> Array:
    r"""Entanglement entropy between the photons and the electrons in leading order of $\xi_g^2$ (`2404.14148` Eqs. 26–27).

    The reduced state of the photons has the two eigenvalues
    $\lambda_\pm = \frac{1}{2}\big(1 \pm \sqrt{1 - 4\xi_g^2 \langle \hat{P}_{\mathrm{e}}^2 \rangle}\big)$.
    """
    xi_g = ad_length_scale(eta, n_electrons, omega_c=omega_c, mass=mass)
    x = jnp.clip(xi_g**2 * P2_expect, 0.0, 0.25)
    smaller = 2.0 * x / (1.0 + jnp.sqrt(1.0 - 4.0 * x))
    return -(xlogy(smaller, smaller) + xlog1py(1.0 - smaller, -smaller))


def poor_mans_kondo_temperature(
    eta: float | Array, j0: float | Array, n_electrons: float | Array, *, T_K0: float | Array = 1.0
) -> Array:
    r"""Kondo temperature $T_{\mathrm{K}}(\eta) = T_{\mathrm{K}0}\exp\!\left(\frac{2}{N_{\mathrm{e}}}\frac{\eta^2}{1 + 2\eta^2}\frac{1}{j_0}\right)$ of poor person's scaling (`2404.14148` Eq. 29)."""
    return T_K0 * jnp.exp(2.0 * cavity_nonlocal_coupling(eta, n_electrons) / j0)


# ---------------------------------------------------------------------------
# Hamiltonian
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class CavityKondoHamiltonian:
    r"""One-dimensional Kondo model in momentum space with the electron attraction of a cavity mode (`2404.14148`).

    $$
    \hat{H} = \sum_{k\sigma} \varepsilon_k \hat{c}^\dagger_{k\sigma}\hat{c}_{k\sigma}
        + \frac{1}{4}\sum_{kk'\sigma\sigma'} J_{kk'}\,\hat{\sigma}_{\mathrm{imp}}\cdot
          \big(\hat{c}^\dagger_{k\sigma}\vec{\sigma}^{\sigma\sigma'}\hat{c}_{k'\sigma'}\big)
        - \frac{h_z}{2}\hat{\sigma}^z_{\mathrm{imp}}
        - \gamma_{\mathrm{cav}}\hat{P}_{\mathrm{e}}^2,
    \qquad
    \hat{P}_{\mathrm{e}} = \sum_{k\sigma} k\,\hat{c}^\dagger_{k\sigma}\hat{c}_{k\sigma}.
    $$

    The field `kondo` holds all terms but the last one, with momenta in place of sites. Its methods
    give the observables of the impurity and of the electrons.
    """

    kondo: ParityKondoHamiltonian
    k_vec: Array
    gamma_cav: Array
    sector = "fermion"
    complex_frame = True

    @classmethod
    def from_ring(
        cls,
        n_cutoff: int,
        n_electrons: float,
        j: float | Array,
        eta: float | Array = 0.0,
        *,
        L: float,
        omega_c: float = 1.0,
        mass: float = 1.0,
        hz: float | Array = 0.0,
        sigma_x_imp: float | Array = -1.0,
        include_momentum_exchange: bool = False,
    ) -> "CavityKondoHamiltonian":
        r"""Electrons with $\varepsilon_k = k^2 / 2m$ and $k = 2\pi n / L$, $|n| \le N_\Lambda$, on a ring.

        Parameters
        ----------
        n_cutoff : int
            Cutoff $N_\Lambda$. There are $M = 2 N_\Lambda + 1$ momenta.
        n_electrons : float
            Number $N_{\mathrm{e}}$ of electrons in $\eta$ and in the Fermi momentum
            $k_{\mathrm{F}} = \pi N_{\mathrm{e}} / 2L$.
        j : float or Array
            Exchange $j = \rho_{\mathrm{F}} J$ in units of the density of states per spin at the Fermi
            energy, $\rho_{\mathrm{F}} = L m / (\pi k_{\mathrm{F}})$.
        eta : float or Array, optional
            Collective light–matter coupling $\eta = \sqrt{N_{\mathrm{e}}}\, g / \omega_{\mathrm{c}}$.
        L : float
            Circumference of the ring.
        omega_c, mass : float, optional
            Bare cavity frequency and electron mass.
        hz : float or Array, optional
            Zeeman field at the impurity.
        sigma_x_imp : float or Array, optional
            Sector $\sigma^x_{\mathrm{imp}} = \pm 1$, see `singlet_orbital_seed`.
        include_momentum_exchange : bool, optional
            Use $J_{kk'} = J \big(1 - \frac{1}{2}\xi_g^2 (k - k')^2\big)$ (Eq. (A18)) instead of $J_{kk'} = J$ (Eq. (13)).
        """
        if n_cutoff < 1:
            raise ValueError(f"n_cutoff must be >= 1, got {n_cutoff}.")
        k = 2.0 * math.pi / L * jnp.arange(-n_cutoff, n_cutoff + 1, dtype=float)
        k_F = 0.5 * math.pi * n_electrons / L
        # J_kk' couples the orbitals sum_k k^a c_k: with a = 0 alone if it is constant, else with a = 0, 1, 2.
        x = ad_length_scale(eta, n_electrons, omega_c=omega_c, mass=mass) ** 2
        rank = 3 if include_momentum_exchange else 1
        powers = jnp.stack([jnp.ones_like(k), k, k**2])[:rank]
        exchange = jnp.array([[1.0, 0.0, -0.5 * x], [0.0, x, 0.0], [-0.5 * x, 0.0, 0.0]])[:rank, :rank]
        J = j * math.pi * k_F / (mass * L) * exchange
        kondo = ParityKondoHamiltonian.create(
            jnp.diag(0.5 * k**2 / mass), Jx=J, Jy=J, Jz=J, contacts=powers, hz=hz, sigma_x_imp=sigma_x_imp
        )
        # Python and NumPy numbers must give the same array types, else every solve compiles twice.
        gamma_cav = jnp.asarray(cavity_nonlocal_coupling(eta, n_electrons, mass=mass), dtype=k.dtype)
        return cls(kondo, k, gamma_cav)

    def total_momentum_squared(self, state: FermionGaussian | SlaterKet) -> Array:
        r"""$\langle \hat{P}_{\mathrm{e}}^2 \rangle$ from Wick's rule."""
        k = jnp.tile(self.k_vec, 2)
        density, correlations = fermions.density_correlations(_bath_moments(state).Gamma_f)
        return (k @ density) ** 2 + k @ correlations @ k

    def energy(self, state: FermionGaussian | SlaterKet) -> Array:
        r"""Variational energy in the sector $\sigma^x_{\mathrm{imp}}$."""
        bath = _bath_moments(state)
        return self.kondo.energy(bath) - self.gamma_cav * self.total_momentum_squared(bath)

    def momentum_spin_correlations(self, state: FermionGaussian | SlaterKet) -> Array:
        r"""$M \times M$ matrix $\chi_{kk'} = \frac{1}{4}\langle \vec{\sigma}_{\mathrm{imp}}\cdot(\hat{c}^\dagger_k\vec{\sigma}\hat{c}_{k'}) \rangle$.

        Its trace is $\langle \vec{S}_{\mathrm{imp}}\cdot\vec{S}_{\mathrm{bath}} \rangle$, which equals $-\frac{3}{4}$ in a singlet.
        """
        _, chi = self.kondo.exchange_correlations(state, jnp.eye(self.kondo.n_sites, dtype=self.k_vec.dtype))
        return jnp.real(jnp.sum(chi, axis=0))


# ---------------------------------------------------------------------------
# Screening cloud
# ---------------------------------------------------------------------------


def cumulative_kondo_screening(chi_kk: Array | np.ndarray, r_grid: Array | np.ndarray) -> np.ndarray:
    r"""Screening within the distance $\xi$ of the impurity, $I(r) = \int_{-\xi}^{\xi} dx\,\langle \vec{S}_{\mathrm{imp}}\cdot\vec{s}(x) \rangle$ at $r = \xi / L \in [0, \frac{1}{2}]$.

    The integral of the Fourier series is

    $$
    I(r) = 2 r S_0 + 4 r \sum_{q = 1}^{M - 1} S_q\,\mathrm{sinc}(2 q r),
    \qquad S_q = \sum_{n' - n = q} \chi_{n, n'},
    $$

    with $\mathrm{sinc}(u) = \sin(\pi u) / (\pi u)$, and $I(\frac{1}{2}) = S_0 = \mathrm{Tr}(\chi)$.
    """
    chi, r = np.asarray(chi_kk), np.asarray(r_grid)
    q = np.arange(1, len(chi))
    S = np.array([np.trace(chi, offset=offset) for offset in range(len(chi))])
    return 2.0 * r * S[0] + 4.0 * r * (np.sinc(2.0 * np.multiply.outer(r, q)) @ S[1:])


def extract_kondo_length_ratio(
    chi_kk: Array | np.ndarray, *, f: float = 0.03, n_grid: int = 4001
) -> tuple[float, float]:
    r"""Kondo screening length $\xi_{\mathrm{K}} / L$, where $I(\xi_{\mathrm{K}} / L) = -\frac{3}{4}(1 - f)$ (`2404.14148` Fig. 2b), and $\mathrm{Tr}(\chi)$.

    The crossing is interpolated on a grid of `n_grid` distances. It is NaN if the cloud never
    reaches this fraction of a singlet.
    """
    r = np.linspace(0.0, 0.5, n_grid)
    unscreened = 1.0 + cumulative_kondo_screening(chi_kk, r) / 0.75
    return spectra.first_downward_zero(r, unscreened, level=f), float(np.trace(chi_kk))


# ---------------------------------------------------------------------------
# Ground state and Kondo temperature
# ---------------------------------------------------------------------------


def singlet_orbital_seed(n_cutoff: int, n_pairs: int) -> tuple[SlaterKet, float]:
    r"""Slater state in which the impurity forms a singlet with a Fermi sea, and its sector $\sigma^x_{\mathrm{imp}} = (-1)^{n_{\mathrm{pairs}}}$.

    Both spins fill the first `n_pairs` standing waves in the order $1, \sin k_1 x, \cos k_1 x,
    \sin k_2 x, \cos k_2 x, \dots$, and one more electron is in the next even wave, which couples to the
    impurity. The state has $2 n_{\mathrm{pairs}} + 1$ electrons, one per momentum if `n_pairs` equals `n_cutoff`.
    """
    momenta = np.eye(2 * n_cutoff + 1)
    forward, backward = momenta[n_cutoff:], momenta[n_cutoff::-1]
    waves = np.stack([forward - backward, forward + backward], axis=1).reshape(-1, 2 * n_cutoff + 1)[1:]
    waves /= np.linalg.norm(waves, axis=1, keepdims=True)
    sigma_x = (-1.0) ** n_pairs
    return _paired_sea_spinor(waves[:n_pairs].T, waves[n_pairs + n_pairs % 2], sigma_x), sigma_x


@partial(jax.jit, static_argnames="saddle_checks")
def solve_cavity_kondo_ground(
    H: CavityKondoHamiltonian,
    init: SlaterKet,
    *,
    gtol: float = 1.0e-10,
    max_steps: int = 600,
    saddle_checks: int = 2,
) -> SolveResult:
    r"""Slater state of lowest energy with the electron number of `init`, from L-BFGS.

    The descent uses energies in units of $\max_k \varepsilon_k$, so that `gtol` means the same for every
    ring length. It keeps the spin and reflection symmetries of `init` and can stop at a saddle point,
    which is left along a direction of negative curvature at most `saddle_checks` times.

    The result holds the state as `value`, its energy as `objective` and the residual in units of
    energy. `aux` holds the magnetization `"impurity_mz"` and
    $\langle \hat{P}_{\mathrm{e}}^2 \rangle$ as `"momentum_squared"`.
    """
    scale = jnp.max(H.kondo.h_bath)
    result = minimizers.minimize(
        lambda ket: H.energy(ket) / scale, init, tol=gtol, max_steps=max_steps, saddle_checks=saddle_checks
    )
    aux = {
        "impurity_mz": H.kondo.impurity_mz(result.value),
        "momentum_squared": H.total_momentum_squared(result.value),
    }
    return copy.replace(result, residual=result.residual * scale, objective=result.objective * scale, aux=aux)


class CavityKondoSusceptibility(NamedTuple):
    r"""Susceptibility $\chi_h$ of the impurity spin and Kondo temperature $T_{\mathrm{K}} = 1 / (4\chi_h)$."""

    T_K: float
    chi_h: float
    mz_0: float
    mz_h: float
    hz: float
    residual: float  # gradient of the solve at finite field
    converged: bool


def extract_kondo_temperature(
    H: CavityKondoHamiltonian,
    ground: SlaterKet,
    *,
    hz: float | None = None,
    gtol: float = 1.0e-11,
    max_steps: int = 400,
) -> CavityKondoSusceptibility:
    r"""Kondo temperature $T_{\mathrm{K}} = 1 / (4\chi_h)$ from $\chi_h = \partial\langle \hat{S}^z_{\mathrm{imp}} \rangle / \partial h_z$ at zero field.

    The derivative is a finite difference between the zero-field state `ground` and the state that
    a descent from it reaches in the field `hz`, by default $2.5 \times 10^{-5} \max_k \varepsilon_k$.

    A residual gradient `gtol` (in units of $\max_k \varepsilon_k$) leaves a relative error of
    order $\mathrm{gtol}\,\max_k \varepsilon_k / h_z$ in $T_{\mathrm{K}}$: about $4 \times 10^{-8}$ at
    `gtol=1e-12` with the default field. Values from different starts agree only to this accuracy.
    """
    if hz is None:
        hz = 2.5e-5 * float(jnp.max(H.kondo.h_bath))
    in_field = copy.replace(H, kondo=copy.replace(H.kondo, hz=jnp.asarray(hz, dtype=H.kondo.hz.dtype)))
    result = solve_cavity_kondo_ground(in_field, ground, gtol=gtol, max_steps=max_steps, saddle_checks=0)
    mz_0, mz_h = float(H.kondo.impurity_mz(ground)), float(result.aux["impurity_mz"])
    chi_h = 0.5 * (mz_h - mz_0) / hz
    return CavityKondoSusceptibility(
        T_K=0.25 / chi_h if chi_h else math.inf,
        chi_h=chi_h,
        mz_0=mz_0,
        mz_h=mz_h,
        hz=hz,
        residual=float(result.residual),
        converged=bool(result.converged),
    )


__all__ = [
    "CavityKondoHamiltonian",
    "CavityKondoSusceptibility",
    "ad_length_scale",
    "cavity_nonlocal_coupling",
    "cavity_renormalized_frequency",
    "cumulative_kondo_screening",
    "extract_kondo_length_ratio",
    "extract_kondo_temperature",
    "kondo_induced_photons",
    "photon_electron_entanglement",
    "poor_mans_kondo_temperature",
    "singlet_orbital_seed",
    "solve_cavity_kondo_ground",
]
