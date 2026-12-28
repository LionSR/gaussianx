r"""Translation-invariant Bloch bosonic Gaussian state in $\mathcal{O}(N)$ storage (1907.04837)."""

from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian.bosons import mode_entropy_from_nu
from ..lattice import circulant_matrix
from ._base import EnergyState
from .gaussian import BosonGaussian


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BlochBosonGaussian(EnergyState):
    r"""Homogeneous $d$-dimensional bosonic Gaussian state stored in momentum space ($\mathcal{O}(N)$).

    Stores the condensate amplitude `beta0` (with local $\langle b_i \rangle = \beta_0 / \sqrt{N}$,
    condensate density $n_0 = \beta_0^2 / N$, and real-space displacement
    $\Delta_x = 2 \beta_0 / \sqrt{N}$), Bogoliubov coefficients `(u_k, v_k)` obeying
    $u_k^2 - v_k^2 = 1$, quasiparticle energies `E_k`, mean-field parameters `(U_k, V_k)`,
    and thermal symplectic eigenvalues `nu_k` ($\nu_k \ge 1$), all as flattened
    length-$N$ arrays on lattice `shape`.
    """

    beta0: Array  # scalar real condensate amplitude √(N n₀)
    u_k: Array  # (N,)
    v_k: Array  # (N,)
    U_k: Array  # (N,)
    V_k: Array  # (N,)
    E_k: Array  # (N,)
    nu_k: Array  # (N,)
    A: Array  # anomalous sum ∑_k ⟨b_k b_{-k}⟩ = N a
    B: Array  # fluctuation density sum ∑_k ⟨b_k† b_k⟩ = N b
    shape: tuple[int, ...] = field(metadata={"static": True})
    phase: str = field(default="superfluid", metadata={"static": True})
    sector = "bloch_boson"

    @property
    def n_sites(self) -> int:
        return math.prod(self.shape)

    @property
    def gamma_xx(self) -> Array:
        return self.nu_k * ((self.u_k + self.v_k) ** 2)

    @property
    def gamma_pp(self) -> Array:
        return self.nu_k * ((self.u_k - self.v_k) ** 2)

    @property
    def density(self) -> Array:
        return (self.beta0 * self.beta0 + self.B) / self.n_sites

    def is_pure(self):
        return jnp.allclose(self.nu_k, 1.0, atol=1e-10)

    def entropy(self) -> Array:
        """Total bosonic von Neumann entropy in nats."""
        return jnp.sum(mode_entropy_from_nu(self.nu_k))

    def energy_from_dispersion(self, eps_k: Array, U: float | Array) -> Array:
        """Total energy $E$ for homogeneous Bose–Hubbard dispersion `eps_k` and onsite `U`."""
        N = self.n_sites
        b0_sq = self.beta0 * self.beta0
        n_fl_k = 0.25 * (self.gamma_xx + self.gamma_pp - 2.0)
        E_kin = eps_k[0] * b0_sq + jnp.sum(eps_k * n_fl_k)
        E_int = (
            0.5
            * (U / N)
            * (
                b0_sq * b0_sq
                + 4.0 * b0_sq * self.B
                + 2.0 * b0_sq * self.A
                + 2.0 * self.B * self.B
                + self.A * self.A
            )
        )
        return E_kin + E_int

    def free_energy(self, eps_k: Array, U: float | Array, T: float | Array = 0.0) -> Array:
        return self.energy_from_dispersion(eps_k, U) - T * self.entropy()

    def to_real_space(self) -> BosonGaussian:
        """The same state as a `BosonGaussian`. The sites of the lattice are in row-major order."""
        N = self.n_sites
        moments = (self.gamma_xx, self.gamma_pp)
        xx, pp = (circulant_matrix(jnp.fft.ifftn(gamma.reshape(self.shape)).real) for gamma in moments)
        covariance = jax.scipy.linalg.block_diag(xx, pp)
        displacement = jnp.zeros(2 * N, covariance.dtype).at[:N].set(2 * self.beta0 / math.sqrt(N))
        return BosonGaussian(displacement, (covariance + covariance.T) / 2)
