r"""Expectation value of an operator in any state.

`evaluate` uses transition contractions over the branches of a sum, mixture or
symmetry-projected state, and otherwise pulls the operator back through the
transformations of the state to its Gaussian reference. `projected_expectation`
sums any transition elements over a symmetry-projected `GaussianSum`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
from jax import Array
import jax.numpy as jnp

from ..._words import OperatorSum, OperatorWord, evaluate_pulled
from ...vqs.gaussian import BosonKet
from ...vqs.gaussian_sum import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SymmetryProjectedState,
    SymmetryProjector,
)
from ...vqs.slater import SpinSlater
from .matrices import _projected_rows, hamiltonian_matrix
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
    r"""Evaluate a structured `OperatorSum`, `OperatorWord`, or supported Hamiltonian on any compatible state.

    A `SymmetryProjectedState` $\hat P |\psi\rangle$ gives
    $\langle\psi| \hat O \hat P |\psi\rangle / \langle\psi| \hat P |\psi\rangle$. This is the expectation value of an
    operator that commutes with $\hat P$, such as a symmetric Hamiltonian, but not of the density of one site.
    """
    trans_val = _evaluate_transition_state_raw(operator, state)
    if trans_val is not None:
        return trans_val if getattr(operator, "complex_frame", False) else jnp.real(trans_val)

    # Direct state-level fast path if the state itself supports this operator.
    if hasattr(state, "contract_operator"):
        return state.contract_operator(operator)

    pulled, total = evaluate_pulled(operator, state)
    return total if pulled.complex_frame else jnp.real(total)


def projected_expectation(
    measure: Callable[[Any, Any], tuple[Array, Any]],
    state: GaussianSum,
    symmetry: Array | SymmetryProjector,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
    chunk_size: int | None = None,
) -> Any:
    r"""Expectation values of a family of operators in the projected sum $\hat P \sum_a c_a |a\rangle$.

    `measure(bras, kets)` returns the overlaps $\langle a | b \rangle$ and the unnormalized elements
    $\langle a | \hat O | b \rangle$ of two batches of branches, whose leading axes broadcast. The elements are an
    array, or a PyTree of arrays, with these leading axes. The result has the remaining axes and is

    $$
    \frac{\sum_{ab} c_a^* c_b \sum_q \tilde w_q \langle a | \hat O\, \hat U(g_q) | b \rangle}
         {\sum_{ab} c_a^* c_b \sum_q \tilde w_q \langle a | \hat U(g_q) | b \rangle}.
    $$

    This is the expectation value of every $\hat O$ that commutes with $\hat P$. For a one-dimensional representation,
    average any other operator over the group, for example the correlations of two sites over the site permutations.

    `symmetry`, `weights` and `spin_flip` are the projector as in `projected_hamiltonian_matrix`. `chunk_size` pairs of
    a branch and an image are contracted at once (`None`: all pairs with one ket). Call this inside `jax.jit`, since
    its loops are compiled for each `measure`.
    """

    def column(ket):
        coeff, branch = ket
        rows = _projected_rows(
            measure, state.branches, branch, symmetry, weights=weights, spin_flip=spin_flip, chunk_size=chunk_size
        )
        return jax.tree.map(lambda x: coeff * jnp.tensordot(state.coeffs.conj(), x, axes=1), rows)

    columns = jax.lax.map(column, (state.coeffs, state.branches))
    norm, elements = jax.tree.map(lambda x: x.sum(axis=0), columns)
    return jax.tree.map(lambda x: x / norm, elements)
