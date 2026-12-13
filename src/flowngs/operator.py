"""Hamiltonians in physical units. No optimizer, initial state or timestep."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from . import fermions, impurity, polaron
from .holstein import Model as Holstein
from .vqs import Coherent, NonGaussian

__all__ = [
    "DensityPhonon",
    "Harmonic",
    "Holstein",
    "Hubbard",
    "InFrame",
    "Polaron",
    "QuadraticFermion",
    "SpinBoson",
]


class Harmonic(NamedTuple):
    """H = Rᵀ h_b R / 4 + linearᵀ R + constant, including zero point by default."""

    h_b: Array
    linear: Array | float = 0.0
    constant: float = 0.0

    sector = "boson"

    def energy(self, state):
        d = state.Delta_R
        trace = (
            jnp.trace(self.h_b)
            if isinstance(state, Coherent)
            else jnp.sum(self.h_b * state.Gamma_b)
        )
        return (d @ self.h_b @ d + trace) / 4 + jnp.sum(self.linear * d) + self.constant


class QuadraticFermion(NamedTuple):
    """H = C† H_f C / 2 + constant; H_f must have BdG particle–hole symmetry."""

    H_f: Array
    constant: float = 0.0

    sector = "fermion"

    def energy(self, state):
        # Γ_f = ⟨C C†⟩, not the one-particle density matrix.
        return (
            jnp.trace(self.H_f) - jnp.vdot(self.H_f, state.Gamma_f)
        ).real / 2 + self.constant


class Hubbard(NamedTuple):
    """Spin-independent one-body matrix (including −μ) and onsite U. Down block first."""

    hopping: Array
    U: Array | float

    sector = "fermion"

    def energy(self, state):
        G = state.Gamma_f
        N = self.hopping.shape[0]
        if G.shape != (4 * N, 4 * N):
            raise ValueError(
                "Hubbard needs two spin orbitals per site, then Nambu doubling."
            )
        rho = G[2 * N :, 2 * N :]
        n, D = fermions.density_correlations(G)
        doublons = n[:N] * n[N:] + jnp.diag(D[:N, N:])
        return jnp.sum(self.hopping * (rho[:N, :N] + rho[N:, N:])).real + jnp.sum(
            self.U * doublons
        )


class SpinBoson(NamedTuple):
    """Ohmic or discrete bath in the even-parity Gaussian frame (1707.05902)."""

    k: Array
    g: Array
    Delta: float

    sector = "boson"
    pure_only = True

    def energy(self, state):
        G = None if isinstance(state, Coherent) else state.Gamma_b
        return impurity._energy_terms(state.Delta_R, G, *self)[0]

    def fields(self, state):
        return impurity.fields((state.Delta_R, state.Gamma_b), *self)


class Polaron(NamedTuple):
    """Single-electron LLP sector. ssh=False gives the Holstein vertex."""

    k: float
    g: float
    ssh: bool = False
    omega: float = 0.5
    t0: float = 1.0

    sector = "boson"
    pure_only = True

    def energy(self, state):
        G = None if isinstance(state, Coherent) else state.Gamma_b
        return polaron.energy(state.Delta_R, G, *self)


class DensityPhonon(NamedTuple):
    """Arbitrary Hermitian hopping, real symmetric springs and density interaction.

    H = c† t c + (xᵀ K_x x + pᵀ K_p p)/4 + xᵀ B_x n + nᵀ V n/2 + constant.
    One column per spin orbital; the zero point is included by default.
    """

    hopping: Array
    K_x: Array
    K_p: Array
    B_x: Array
    V: Array | None = None
    constant: float = 0.0
    sector = "bose_fermi"

    def energy(self, state):
        m = state.density_moments()
        E = jnp.sum(self.hopping * m.rho).real + self.constant
        E += (jnp.sum(self.K_x * m.xx) + jnp.sum(self.K_p * m.pp)) / 4
        E += jnp.sum(self.B_x * m.xn)
        return E if self.V is None else E + jnp.sum(self.V * m.nn) / 2


class InFrame(NamedTuple):
    """U† H U. The transformation belongs to the operator, not the optimizer."""

    hamiltonian: object
    transformation: object
    sector = "bose_fermi"
    complex_frame = True

    def energy(self, state):
        return self.hamiltonian.energy(NonGaussian(state, self.transformation))
