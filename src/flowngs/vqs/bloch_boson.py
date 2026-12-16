"""Translation-invariant Bloch bosonic Gaussian state in O(N) storage (1907.04837)."""

from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
from jax import Array

from .._state import VariationalState
from .gaussian import BosonGaussian


def mode_entropy_from_nu(nu: Array) -> Array:
    """Bosonic von Neumann entropy (nats) per mode from symplectic eigenvalue ν ≥ 1."""
    occ = 0.5 * (nu - 1.0)
    tol = 1e-13
    occ = jnp.where((occ < 0.0) & (occ >= -tol), 0.0, occ)
    safe = jnp.where(occ <= 0.0, 1.0, occ)
    return jnp.where(occ <= 0.0, 0.0, jnp.log1p(occ) + occ * jnp.log1p(1.0 / safe))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BlochBosonGaussian(VariationalState):
    """Homogeneous d-dimensional bosonic Gaussian state stored in momentum space (O(N)).

    Stores intensive condensate amplitude `beta0` (with local ⟨b_i⟩ = β₀ / √N,
    so condensate density is n₀ = β₀² / N and real-space displacement is Δ_x = 2 β₀ / √N),
    Bogoliubov coefficients `(u_k, v_k)` (obeying u_k² − v_k² = 1), quasiparticle
    energies `E_k`, mean-field parameters `(U_k, V_k)`, and thermal symplectic
    eigenvalues `nu_k ≥ 1` (all flattened length-N arrays on lattice `shape`).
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
        """Total energy E for homogeneous Bose–Hubbard dispersion `eps_k` and onsite `U`."""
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

    def to_real_space_1d(self) -> BosonGaussian:
        """Embed a 1D BlochBosonGaussian into real-space `BosonGaussian(Delta_R, Gamma_b)`."""
        if len(self.shape) != 1:
            raise ValueError(f"to_real_space_1d requires 1D shape, got {self.shape}.")
        N = self.shape[0]
        dx = jnp.full((N,), 2.0 * self.beta0 / math.sqrt(N), dtype=self.u_k.dtype)
        dp = jnp.zeros((N,), dtype=self.u_k.dtype)
        Delta_R = jnp.concatenate([dx, dp])

        k = 2.0 * jnp.pi * jnp.arange(N, dtype=self.u_k.dtype) / N
        r = jnp.arange(N, dtype=self.u_k.dtype)
        F = jnp.exp(-1j * jnp.outer(k, r)) / math.sqrt(N)
        Gxx = (F.conj().T @ (self.gamma_xx[:, None] * F)).real
        Gpp = (F.conj().T @ (self.gamma_pp[:, None] * F)).real
        Z = jnp.zeros((N, N), dtype=self.u_k.dtype)
        Gamma_b = jnp.block([[Gxx, Z], [Z, Gpp]])
        Gamma_b = 0.5 * (Gamma_b + Gamma_b.T)
        return BosonGaussian(Delta_R, Gamma_b)
