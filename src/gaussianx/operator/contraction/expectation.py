r"""Expectation value of an operator in any state.

`evaluate` uses transition contractions over the branches of a sum, mixture or
symmetry-projected state, and otherwise pulls the operator back through the
transformations of the state to its Gaussian reference.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from ..._words import OperatorSum, OperatorWord, evaluate_pulled
from ...vqs.gaussian import BosonKet
from ...vqs.gaussian_sum import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SymmetryProjectedState,
)
from ...vqs.slater import SpinSlater
from .matrices import hamiltonian_matrix
from .words import overlap_and_matrix_element


def _evaluate_transition_state_raw(operator: Any, state: Any):
    r"""Evaluate raw (possibly complex) expectation on transition-dispatched states, or return `None`."""
    if isinstance(state, GaussianSum):
        S_mat, H_mat = hamiltonian_matrix(operator, state)
        c = state.coeffs
        return jnp.vdot(c, H_mat @ c) / jnp.vdot(c, S_mat @ c)

    if isinstance(state, GaussianMixture):
        s_aa, h_aa = overlap_and_matrix_element(operator, state.branches, state.branches)
        return jnp.sum(state.probabilities * (h_aa / s_aa))

    if isinstance(state, SymmetryProjectedState):
        s_vec, h_vec = overlap_and_matrix_element(operator, state.reference, state.transformed)
        return jnp.sum(state.weights * h_vec) / jnp.sum(state.weights * s_vec)

    if isinstance(state, (SlaterKet, HFBKet, BosonKet)) or (
        isinstance(state, SpinSlater) and isinstance(operator, (OperatorSum, OperatorWord))
    ):
        s_aa, h_aa = overlap_and_matrix_element(operator, state, state)
        return h_aa / s_aa

    return None


def evaluate(operator: Any, state: Any):
    """Evaluate a structured `OperatorSum`, `OperatorWord`, or supported Hamiltonian on any compatible state."""
    trans_val = _evaluate_transition_state_raw(operator, state)
    if trans_val is not None:
        return trans_val if getattr(operator, "complex_frame", False) else jnp.real(trans_val)

    # Direct state-level fast path if the state itself supports this operator.
    if hasattr(state, "contract_operator"):
        return state.contract_operator(operator)

    pulled, total = evaluate_pulled(operator, state)
    return total if pulled.complex_frame else jnp.real(total)
