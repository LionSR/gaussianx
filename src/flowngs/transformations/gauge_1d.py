"""1+1D U(1) and SU(2) lattice gauge theory Gauss-law elimination (1805.05190, 1811.04899)."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from .base import Unitary


def staggered_background_charge(N: int, dtype=jnp.float64) -> Array:
    """Return staggered background charge s_i = (1 - (-1)^{i+1})/2 for 0-based i = 0..N-1.

    Matches 1-based Kogut–Susskind convention: Q_i = n_i - s_i (odd 1-based sites have s=1,
    even 1-based sites have s=0).
    """
    idx = jnp.arange(1, N + 1)
    return (0.5 * (1.0 - ((-1.0) ** idx))).astype(dtype)


def obc_electric_kernel(N: int, dtype=jnp.float64) -> Array:
    """Exact OBC Gauss-law electric kernel K_OBC[i, j] = N - 1 - max(i, j) (PSD on all sectors)."""
    idx = jnp.arange(N, dtype=dtype)
    return (N - 1) - jnp.maximum(idx[:, None], idx[None, :])


def neutral_symmetric_kernel(N: int, dtype=jnp.float64) -> Array:
    """Reflection-symmetric PSD kernel K_sym[i, j] = (N - 1)/2 - |i - j|/2.

    Equivalent to K_OBC ONLY on the exact neutral charge sector ∑_i Q_i = 0 (with E_0 = 0).
    Strictly positive semidefinite across all Fock sectors (unlike bare V_coul = -|i-j|/2).
    """
    idx = jnp.arange(N, dtype=dtype)
    return 0.5 * (N - 1) - 0.5 * jnp.abs(idx[:, None] - idx[None, :])


def bare_coulomb_kernel(N: int, dtype=jnp.float64) -> Array:
    """Indefinite bare 1D Coulomb kernel V_coul[i, j] = -|i - j|/2 (1805.05190 Eq. 240)."""
    idx = jnp.arange(N, dtype=dtype)
    return -0.5 * jnp.abs(idx[:, None] - idx[None, :])


def electric_flux_obc(charges: Array, E0: float | Array = 0.0) -> Array:
    """Exact OBC link electric fluxes E_ℓ = E_0 + ∑_{j ≤ ℓ} Q_j for ℓ = 0..N-2."""
    return jnp.asarray(E0) + jnp.cumsum(charges[:-1], axis=0)


def obc_boundary_flux_terms(N: int, E0: float | Array, g: float | Array, dtype=jnp.float64) -> tuple[Array, Array]:
    """Return (linear_coeffs, constant_shift) from boundary electric flux E_0 in ½ g² ∑_ℓ E_ℓ².

    With E_ℓ = E_0 + ∑_{j ≤ ℓ} Q_j (ℓ = 0..N-2):
      ½ g² ∑_ℓ E_ℓ² = ½ g² Qᵀ K_OBC Q + ∑_j linear_coeffs[j] Q_j + constant_shift
    where linear_coeffs[j] = g² E_0 (N - 1 - j) and constant_shift = ½ g² (N - 1) E_0².
    """
    j = jnp.arange(N, dtype=dtype)
    g2 = jnp.asarray(g, dtype=dtype) ** 2
    E0_v = jnp.asarray(E0, dtype=dtype)
    linear = g2 * E0_v * ((N - 1) - j)
    const = 0.5 * g2 * (N - 1) * (E0_v * E0_v)
    return linear, const


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaussLawElimination1D(Unitary):
    """Exact 1+1D U(1) OBC Gauss-law gauge elimination with boundary flux E_0.

    Maps the gauge-invariant Kogut–Susskind subspace G_j = E_j - E_{j-1} - Q_j = 0
    (with E_{-1} = E_0) onto a pure fermionic problem (`reference_sector = "fermion"`).
    """

    E0: Array = field(default_factory=lambda: jnp.asarray(0.0))
    q_ext: Array | None = None
    kernel_kind: str = field(default="obc", metadata={"static": True})
    reference_sector: str = field(default="fermion", metadata={"static": True})
    complex_frame = False

    def electric_kernel(self, N: int, dtype=jnp.float64) -> Array:
        if self.kernel_kind == "obc":
            return obc_electric_kernel(N, dtype=dtype)
        if self.kernel_kind == "neutral_sym":
            return neutral_symmetric_kernel(N, dtype=dtype)
        if self.kernel_kind == "bare_coulomb":
            return bare_coulomb_kernel(N, dtype=dtype)
        raise ValueError(f"Unknown kernel_kind {self.kernel_kind!r}.")


def su2_static_self_energy(K: Array, g: float | Array, n1: int, n2: int) -> Array:
    """Exact static SU(2) charge self-energy (3 g² / 8) (K[n1, n1] + K[n2, n2]).

    Arises from ½ g² K_{n_α n_α} ∑_{a=1}^3 (q_α^a)² = ½ g² K_{n_α n_α} (3/4) for
    fundamental SU(2) static charges q_α^a = ½ σ_α^a.
    """
    g2 = jnp.asarray(g) ** 2
    return (3.0 / 8.0) * g2 * (K[n1, n1] + K[n2, n2])
