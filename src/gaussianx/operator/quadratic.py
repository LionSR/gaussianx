"""Quadratic boson and fermion Hamiltonians."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..vqs import BosonKet, Coherent
from .terms import (
    OperatorSum,
    boson_linear_word,
    boson_quadratic_word,
    fermion_quadratic_word,
)


class Harmonic(NamedTuple):
    r"""Quadratic boson Hamiltonian $H = \tfrac{1}{4} R^T h_b R + f^T R + c$, including zero point by default.

    Fields `h_b`, `linear` ($f$), and `constant` ($c$) follow gaussianx quadrature conventions.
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

    def to_operator_sum(self) -> OperatorSum:
        r"""Convert this quadratic boson Hamiltonian into a Layer-2 `OperatorSum`."""
        h_b = jnp.asarray(self.h_b)
        terms = [boson_quadratic_word(h_b, kind="boson_quadrature", sector="boson")]
        lin = jnp.asarray(self.linear)
        if lin.ndim == 0:
            if isinstance(lin, jax.core.Tracer) or float(jnp.abs(lin)) != 0.0:
                terms.append(
                    boson_linear_word(
                        jnp.broadcast_to(lin, (h_b.shape[-1],)),
                        kind="boson_quadrature_linear",
                        sector="boson",
                    )
                )
        else:
            terms.append(
                boson_linear_word(lin, kind="boson_quadrature_linear", sector="boson")
            )
        return OperatorSum(tuple(terms), constant=self.constant, sector="boson")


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

    def to_operator_sum(self) -> OperatorSum:
        r"""Convert this quadratic fermion Hamiltonian into a Layer-2 `OperatorSum`."""
        return OperatorSum(
            (fermion_quadratic_word(self.H_f, kind="fermion_nambu", sector="fermion"),),
            constant=self.constant,
            sector="fermion",
        )
