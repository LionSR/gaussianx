"""Preparation, pullback composition, partial contraction and evaluation.

Separates algebraic preparation (verifying transformation closure, choosing
direct fast paths vs composed pullbacks and reporting complexity diagnostics)
from compiled numerical execution on JAX arrays.
"""

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from .terms import OperatorSum, OperatorWord


@dataclass(frozen=True, slots=True)
class PreparationDiagnostics:
    """Summary of the prepared contraction plan (no array buffers captured)."""

    algorithm: str
    distinct_twists: int
    max_support: int
    largest_factorization: int
    exact: bool = True
    certified_derivative_order: int = 2


def unwrap_transformations(state):
    """Return `(base_reference, [U_1, ..., U_L])` ordered inner-to-outer."""
    chain = []
    cur = state
    while hasattr(cur, "reference") and hasattr(cur, "transformation"):
        U = cur.transformation
        if hasattr(U, "layers"):
            chain.extend(reversed(U.layers))
        else:
            chain.append(U)
        cur = cur.reference
    chain.reverse()
    return cur, tuple(chain)


def pull_back(operator: OperatorSum | OperatorWord, transformations: tuple) -> OperatorSum:
    """Pull an operator back through `U_L ... U_1`: apply `U_L` first, then `U_{L-1}`, ..."""
    cur = operator if isinstance(operator, OperatorSum) else OperatorSum((operator,))
    for U in reversed(transformations):
        if not hasattr(U, "pull_terms"):
            raise TypeError(
                f"Transformation {type(U).__name__} does not implement pull_terms "
                "for structured operator pullback."
            )
        cur = U.pull_terms(cur)
    return cur


def evaluate(operator: OperatorSum | OperatorWord, state):
    """Evaluate a structured `OperatorSum` or `OperatorWord` on any compatible state."""
    # Direct state-level fast path if the state itself supports this operator.
    if hasattr(state, "contract_operator"):
        return state.contract_operator(operator)

    ref, chain = unwrap_transformations(state)
    # Handle nonunitary filters (F† A F / F† F) explicitly at the outermost filter.
    if chain and not getattr(chain[-1], "is_unitary", True):
        outer = chain[-1]
        inner_state = state.reference
        if hasattr(outer, "expect_filtered"):
            return outer.expect_filtered(operator, inner_state)
        raise TypeError(
            f"Nonunitary filter {type(outer).__name__} must implement expect_filtered."
        )

    pulled = pull_back(operator, chain)
    if not hasattr(ref, "contract_terms"):
        raise TypeError(
            f"Reference {type(ref).__name__} does not implement contract_terms "
            f"for pulled operator kinds {[t.kind for t in pulled.terms]}."
        )
    total = jnp.asarray(pulled.constant)
    for word in pulled.terms:
        total = total + ref.contract_terms(word)
    return total.real if not pulled.complex_frame and not jnp.iscomplexobj(total) else total


def partial_contract(operator: OperatorSum | OperatorWord, state, *, keep_index: int):
    """Partially contract all factors of a product reference except `keep_index`.

    Returns an effective `OperatorSum` acting strictly on the remaining subsystem
    (unifying NGSED, bond matter-representation comparisons, and future MPS).
    """
    ref, chain = unwrap_transformations(state)
    pulled = pull_back(operator, chain)
    if hasattr(ref, "partial_contract_terms"):
        return ref.partial_contract_terms(pulled, keep_index=keep_index)
    raise TypeError(
        f"Reference {type(ref).__name__} does not support partial_contract_terms."
    )


def prepare(operator: Any, state: Any) -> PreparationDiagnostics:
    """Inspect closure and report contraction diagnostics without tracing arrays."""
    ref, chain = unwrap_transformations(state)
    if not isinstance(operator, (OperatorSum, OperatorWord)):
        return PreparationDiagnostics(
            algorithm=f"direct:{type(operator).__name__}@{type(state).__name__}",
            distinct_twists=0,
            max_support=0,
            largest_factorization=0,
            exact=True,
            certified_derivative_order=getattr(state, "certified_derivative_order", 2),
        )
    for U in chain:
        if not hasattr(U, "pull_terms") and getattr(U, "is_unitary", True):
            raise TypeError(
                f"Transformation {type(U).__name__} is not closed under structured pullback."
            )
    pulled = pull_back(operator, chain)
    n_twists = sum(
        int(w.twist.shape[0]) if (w.twist is not None and w.twist.ndim >= 2) else (1 if w.twist is not None else 0)
        for w in pulled.terms
    )
    max_sup = max(
        (int(w.sites.shape[-1]) if w.sites is not None else 0 for w in pulled.terms),
        default=0,
    )
    return PreparationDiagnostics(
        algorithm=f"pullback({len(chain)})->{type(ref).__name__}",
        distinct_twists=n_twists,
        max_support=max_sup,
        largest_factorization=0,
        exact=True,
        certified_derivative_order=getattr(ref, "certified_derivative_order", 2),
    )
