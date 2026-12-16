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
        if getattr(U, "_pull_terms_accepts_reference", False):
            cur = U.pull_terms(cur, reference=reference)
        else:
            cur = U.pull_terms(cur)
    return cur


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


def evaluate_raw(operator: OperatorSum | OperatorWord, state):
    """Evaluate an operator on `state` without taking `.real` (for complex sub-contractions)."""
    if hasattr(state, "_contract_operator_raw"):
        return state._contract_operator_raw(operator)
    _, total = _evaluate_pulled(operator, state)
    return total


def evaluate(operator: OperatorSum | OperatorWord, state):
    """Evaluate a structured `OperatorSum` or `OperatorWord` on any compatible state."""
    # Direct state-level fast path if the state itself supports this operator.
    if hasattr(state, "contract_operator"):
        return state.contract_operator(operator)

    pulled, total = _evaluate_pulled(operator, state)
    return jnp.real(total) if not pulled.complex_frame else total


def partial_contract(operator: OperatorSum | OperatorWord, state, *, keep_index: int):
    """Partially contract all factors of a product reference except `keep_index`.

    Returns an effective `OperatorSum` acting strictly on the remaining subsystem
    (unifying NGSED, bond matter-representation comparisons, and future MPS).
    """
    ref, chain = unwrap_transformations(state)
    pulled = pull_back(operator, chain, reference=ref)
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
    pulled = pull_back(operator, chain, reference=ref)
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
