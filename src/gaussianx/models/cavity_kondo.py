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

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian import fermions
from ..transformations import ad_frame_params
from ..vqs import FermionGaussian, SlaterKet
from .kondo_parity import ParityKondoHamiltonian
from .kondo_parity._common import _bath_moments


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
            Sector $\sigma^x_{\mathrm{imp}} = \pm 1$. `kondo_singlet_seed` with the contact `H.kondo.contacts[0]`
            returns that of the singlet.
        include_momentum_exchange : bool, optional
            Use $J_{kk'} = J \big(1 - \frac{1}{2}\xi_g^2 (k - k')^2\big)$ (Eq. (A18)) instead of $J_{kk'} = J$ (Eq. (13)).
        """
        if n_cutoff < 1:
            raise ValueError(f"n_cutoff must be >= 1, got {n_cutoff}.")
        k = 2.0 * math.pi / L * jnp.arange(-n_cutoff, n_cutoff + 1, dtype=float)
        k_F = 0.5 * math.pi * n_electrons / L
        # J_kk' couples the orbitals sum_k k^a c_k: with a = 0 alone if it is constant, else with a = 0, 1, 2.
        # With the collective coupling sqrt(N_e) g = eta omega_c, xi_g^2 of the frame is N_e times that of Eq. (11).
        frame = ad_frame_params(eta * omega_c, omega_c=omega_c, mass=mass)
        x = frame.xi_g**2 / n_electrons
        rank = 3 if include_momentum_exchange else 1
        powers = jnp.stack([jnp.ones_like(k), k, k**2])[:rank]
        exchange = jnp.array([[1.0, 0.0, -0.5 * x], [0.0, x, 0.0], [-0.5 * x, 0.0, 0.0]])[:rank, :rank]
        J = j * math.pi * k_F / (mass * L) * exchange
        kondo = ParityKondoHamiltonian.create(
            jnp.diag(0.5 * k**2 / mass), Jx=J, Jy=J, Jz=J, contacts=powers, hz=hz, sigma_x_imp=sigma_x_imp
        )
        # Python and NumPy numbers must give the same array types, else every solve compiles twice.
        gamma_cav = (eta * omega_c / frame.omega_dressed) ** 2 / (mass * n_electrons)
        return cls(kondo, k, jnp.asarray(gamma_cav, dtype=k.dtype))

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


def poor_mans_kondo_temperature(
    eta: float | Array, j0: float | Array, n_electrons: float | Array, *, T_K0: float | Array = 1.0
) -> Array:
    r"""Kondo temperature of poor person's scaling (`2404.14148` Eq. 29).

    $$
    T_{\mathrm{K}}(\eta) = T_{\mathrm{K}0}
        \exp\left(\frac{2}{N_{\mathrm{e}}}\frac{\eta^2}{1 + 2\eta^2}\frac{1}{j_0}\right)
    $$
    """
    eta_squared = jnp.square(eta)
    return T_K0 * jnp.exp(2.0 * eta_squared / ((1.0 + 2.0 * eta_squared) * n_electrons * j0))


__all__ = ["CavityKondoHamiltonian", "cumulative_kondo_screening", "poor_mans_kondo_temperature"]
