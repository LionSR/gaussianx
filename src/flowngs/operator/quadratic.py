"""Quadratic boson and fermion Hamiltonians."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from ..vqs import Coherent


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
