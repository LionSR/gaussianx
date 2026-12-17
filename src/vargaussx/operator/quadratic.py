"""Quadratic boson and fermion Hamiltonians."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from ..vqs import BosonKet, Coherent


class Harmonic(NamedTuple):
    r"""Quadratic boson Hamiltonian $H = \tfrac{1}{4} R^T h_b R + f^T R + c$, including zero point by default.

    Fields `h_b`, `linear` ($f$), and `constant` ($c$) follow VarGaussX quadrature conventions.
    """

    h_b: Array
    linear: Array | float = 0.0
    constant: float = 0.0

    sector = "boson"

    def energy(self, state):
        if getattr(state, "_uses_transition_contraction", False) or isinstance(
            state, BosonKet
        ):
            from .contraction import evaluate

            return evaluate(self, state)
        d = state.Delta_R
        trace = (
            jnp.trace(self.h_b)
            if isinstance(state, Coherent)
            else jnp.sum(self.h_b * state.Gamma_b)
        )
        return (d @ self.h_b @ d + trace) / 4 + jnp.sum(self.linear * d) + self.constant


class QuadraticFermion(NamedTuple):
    r"""Quadratic fermion Hamiltonian $H = \tfrac{1}{2} C^\dagger H_f C + c$; `H_f` must have BdG particle–hole symmetry."""

    H_f: Array
    constant: float = 0.0

    sector = "fermion"

    def energy(self, state):
        if getattr(state, "_uses_transition_contraction", False):
            from .contraction import evaluate

            return evaluate(self, state)
        # Γ_f = ⟨C C†⟩, not the one-particle density matrix.
        return (
            jnp.trace(self.H_f) - jnp.vdot(self.H_f, state.Gamma_f)
        ).real / 2 + self.constant
