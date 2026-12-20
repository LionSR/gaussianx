r"""Pullback of operators through unitary transformations and evaluation on a state.

Holds `unwrap_transformations` and `pull_back`, which peel the transformation
layers off a state and conjugate an `OperatorSum` through them, and `evaluate`,
which returns the expectation value of an operator either by transition
contractions over the branches of a sum, mixture or symmetry-projected state,
or by pullback to the Gaussian reference.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ...vqs.gaussian import BosonKet
from ...vqs.gaussian_sum import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SymmetryProjectedState,
)
from ...vqs.slater import SpinSlater
from ..terms import OperatorSum, OperatorWord
from .matrices import hamiltonian_matrix
from .words import _overlap_and_matrix_element


def _flatten_layers(U):
    """Yield transformation layers in outer-to-inner order (matching `ComposedTransformation`)."""
    if hasattr(U, "layers"):
        for layer in U.layers:
            yield from _flatten_layers(layer)
    else:
        yield U


def unwrap_transformations(state):
    r"""Return `(base_reference, chain)` with transformations $(U_1, \dots, U_L)$ ordered inner-to-outer."""
    chain = []
    cur = state
    while hasattr(cur, "reference") and hasattr(cur, "transformation"):
        chain.extend(_flatten_layers(cur.transformation))
        cur = cur.reference
    chain.reverse()
    return cur, tuple(chain)


def pull_back(
    operator: OperatorSum | OperatorWord,
    transformations: tuple,
    *,
    reference: Any = None,
) -> OperatorSum:
    r"""Pull an operator back through $U_L \cdots U_1$, applying $U_L$ first, then $U_{L-1}$, down to $U_1$."""
    if isinstance(operator, OperatorSum):
        cur = operator
    else:
        cur = OperatorSum((operator,), complex_frame=getattr(operator, "complex_frame", False))
    for U in reversed(transformations):
        if not hasattr(U, "pull_terms"):
            raise TypeError(
                f"Transformation {type(U).__name__} does not implement pull_terms "
                "for structured operator pullback."
            )
        cur = U.pull_terms(cur, reference=reference)
    return cur


# ---------------------------------------------------------------------------
# Unified pullback & state evaluation
# ---------------------------------------------------------------------------


def _evaluate_transition_state_raw(operator: Any, state: Any):
    r"""Evaluate raw (possibly complex) expectation on transition-dispatched states, or return `None`."""
    if isinstance(state, GaussianSum):
        S_mat, H_mat = hamiltonian_matrix(operator, state)
        c = state.coeffs
        return jnp.vdot(c, H_mat @ c) / jnp.vdot(c, S_mat @ c)

    if isinstance(state, GaussianMixture):
        p = state.probabilities
        if isinstance(state.branches, (SlaterKet, SpinSlater)):
            s_aa, h_aa = _overlap_and_matrix_element(operator, state.branches, state.branches)
            return jnp.sum(p * (h_aa / s_aa))

        def _diag(b):
            s_aa, h_aa = _overlap_and_matrix_element(operator, b, b)
            return h_aa / s_aa

        return jnp.sum(p * jax.vmap(_diag)(state.branches))

    if isinstance(state, SymmetryProjectedState):
        if isinstance(state.reference, (SlaterKet, SpinSlater)):
            ref_b = jax.tree.map(lambda x: x[None, ...], state.reference)
            s_vec, h_vec = _overlap_and_matrix_element(operator, ref_b, state.transformed)
        else:
            s_vec, h_vec = jax.vmap(
                lambda img: _overlap_and_matrix_element(operator, state.reference, img)
            )(state.transformed)
        return jnp.sum(state.weights * h_vec) / jnp.sum(state.weights * s_vec)

    if isinstance(state, (SlaterKet, HFBKet, BosonKet)) or (
        isinstance(state, SpinSlater) and isinstance(operator, (OperatorSum, OperatorWord))
    ):
        s_aa, h_aa = _overlap_and_matrix_element(operator, state, state)
        return h_aa / s_aa

    return None


def _evaluate_pulled(operator: OperatorSum | OperatorWord, state):
    """Pull back through unitary transformations and sum raw (possibly complex) contractions."""
    ref, chain = unwrap_transformations(state)
    # Handle nonunitary filters (F† A F / F† F) explicitly at the outermost filter.
    if chain and not getattr(chain[-1], "is_unitary", True):
        outer = chain[-1]
        inner_state = state.reference
        if hasattr(outer, "expect_filtered"):
            op_sum = (
                operator
                if isinstance(operator, OperatorSum)
                else OperatorSum((operator,), complex_frame=getattr(operator, "complex_frame", False))
            )
            return op_sum, outer.expect_filtered(operator, inner_state)
        raise TypeError(
            f"Nonunitary filter {type(outer).__name__} must implement expect_filtered."
        )

    pulled = pull_back(operator, chain, reference=ref)
    if not hasattr(ref, "contract_terms"):
        raise TypeError(
            f"Reference {type(ref).__name__} does not implement contract_terms "
            f"for pulled operator kinds {[t.kind for t in pulled.terms]}."
        )
    total = jnp.asarray(pulled.constant)
    for word in pulled.terms:
        total = total + ref.contract_terms(word)
    return pulled, total


def evaluate(operator: Any, state: Any):
    """Evaluate a structured `OperatorSum`, `OperatorWord`, or supported Hamiltonian on any compatible state."""
    trans_val = _evaluate_transition_state_raw(operator, state)
    if trans_val is not None:
        return jnp.real(trans_val) if not getattr(operator, "complex_frame", False) else trans_val

    # Direct state-level fast path if the state itself supports this operator.
    if hasattr(state, "contract_operator"):
        return state.contract_operator(operator)

    pulled, total = _evaluate_pulled(operator, state)
    return jnp.real(total) if not pulled.complex_frame else total
