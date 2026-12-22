"""Structured operator words, their sums, and their pullback through unitary transformations.

An `OperatorSum` keeps lattice edge sums, local-operator batches, momentum
symbols, and coupling matrices as arrays through every pullback, without
expansion into Python-level scalar ASTs. The module belongs to Layer 1, since
transformations rewrite the words and states contract them; `gaussianx.operator`
exports both containers together with their constructors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

_STATIC_AUX_TYPES = (int, bool, str, type(None))


def _evaluate(operator, state):
    """Call `operator.contraction.evaluate`, which imports every state and therefore this module."""
    from .operator.contraction import evaluate

    return evaluate(operator, state)


def _merge_sector(s1: Any, s2: Any) -> Any:
    """Combine sector tags when summing structured operator terms."""
    if s1 is None:
        return s2
    if s2 is None:
        return s1
    if s1 == s2:
        return s1
    if isinstance(s1, tuple) or s1 == "bose_fermi":
        return s1
    if isinstance(s2, tuple) or s2 == "bose_fermi":
        return s2
    return s1


@jax.tree_util.register_pytree_with_keys_class
@dataclass(frozen=True, slots=True, eq=False)
class OperatorWord:
    r"""One structured batch of ordered operator terms $c_\alpha D(g_\alpha) L_{\alpha 1} \cdots L_{\alpha k}$.

    Static metadata selects the algebraic contraction family; dynamic JAX arrays
    carry numerical coefficients, twists, displacements, and local matrices so
    compiled kernels reuse one XLA executable across parameter/disorder scans.
    """

    kind: str = field(metadata={"static": True})
    sector: Any = field(metadata={"static": True})
    coeff: Array
    sites: Array | None = None
    ops: Array | None = None
    twist: Array | None = None
    charge_change: Array | None = None
    aux: Any = None

    def tree_flatten_with_keys(self):
        key = jax.tree_util.GetAttrKey
        base_children = [
            (key("coeff"), self.coeff),
            (key("sites"), self.sites),
            (key("ops"), self.ops),
            (key("twist"), self.twist),
            (key("charge_change"), self.charge_change),
        ]
        if isinstance(self.aux, dict):
            static_items = tuple(
                (k, v) for k, v in self.aux.items() if type(v) in _STATIC_AUX_TYPES
            )
            dyn_keys = tuple(
                k for k, v in self.aux.items() if type(v) not in _STATIC_AUX_TYPES
            )
            dyn_vals = tuple(self.aux[k] for k in dyn_keys)
            children = (*base_children, (key("aux"), dyn_vals))
            aux_data = (self.kind, self.sector, "dict", static_items, dyn_keys)
        elif type(self.aux) in (int, bool, str):
            children = (*base_children, (key("aux"), None))
            aux_data = (self.kind, self.sector, "static", self.aux)
        else:
            children = (*base_children, (key("aux"), self.aux))
            aux_data = (self.kind, self.sector, "dyn", None)
        return children, aux_data

    def tree_flatten(self):
        children_with_keys, aux_data = self.tree_flatten_with_keys()
        return tuple(v for _, v in children_with_keys), aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        coeff, sites, ops, twist, charge_change, aux_child = children
        kind, sector, mode = aux_data[0], aux_data[1], aux_data[2]
        if mode == "dict":
            _, _, _, static_items, dyn_keys = aux_data
            aux = dict(static_items)
            for k, v in zip(dyn_keys, aux_child, strict=True):
                aux[k] = v
        elif mode == "static":
            aux = aux_data[3]
        else:
            aux = aux_child
        return cls(
            kind=kind,
            sector=sector,
            coeff=coeff,
            sites=sites,
            ops=ops,
            twist=twist,
            charge_change=charge_change,
            aux=aux,
        )

    @property
    def complex_frame(self) -> bool:
        return self.twist is not None

    def __add__(self, other: OperatorSum | OperatorWord | float | Array) -> OperatorSum:
        if isinstance(other, OperatorSum):
            return OperatorSum(
                (self, *other.terms),
                other.constant,
                sector=_merge_sector(self.sector, other.sector),
                complex_frame=other.complex_frame,
            )
        if isinstance(other, OperatorWord):
            return OperatorSum(
                (self, other),
                0.0,
                sector=_merge_sector(self.sector, other.sector),
                complex_frame=False,
            )
        const = 0.0 if (isinstance(other, int) and other == 0) else other
        return OperatorSum(
            (self,),
            const,
            sector=self.sector,
            complex_frame=bool(jnp.iscomplexobj(const)),
        )

    def __radd__(self, other) -> OperatorSum:
        return self.__add__(other)

    def __neg__(self) -> OperatorWord:
        return self * (-1.0)

    def __sub__(self, other) -> OperatorSum:
        return self + (-other)

    def __rsub__(self, other) -> OperatorSum:
        return (-self) + other

    def __mul__(self, scalar) -> OperatorWord:
        return OperatorWord(
            kind=self.kind,
            sector=self.sector,
            coeff=self.coeff * scalar,
            sites=self.sites,
            ops=self.ops,
            twist=self.twist,
            charge_change=self.charge_change,
            aux=self.aux,
        )

    def __rmul__(self, scalar) -> OperatorWord:
        return self.__mul__(scalar)

    def __truediv__(self, scalar) -> OperatorWord:
        return self * (1.0 / scalar)

    def energy(self, state):
        return _evaluate(self, state)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class OperatorSum:
    """Finite sum of structured `OperatorWord` batches plus an optional constant."""

    terms: tuple[OperatorWord, ...]
    constant: Array | float = 0.0
    sector: Any = field(default=None, metadata={"static": True})
    complex_frame: bool = field(default=False, metadata={"static": True})

    def __post_init__(self):
        if self.sector is None and self.terms:
            merged = None
            for t in self.terms:
                merged = _merge_sector(merged, t.sector)
            object.__setattr__(self, "sector", merged)

    def __add__(self, other: OperatorSum | OperatorWord | float | Array) -> OperatorSum:
        if isinstance(other, OperatorSum):
            return OperatorSum(
                self.terms + other.terms,
                self.constant + other.constant,
                sector=_merge_sector(self.sector, other.sector),
                complex_frame=self.complex_frame or other.complex_frame,
            )
        if isinstance(other, OperatorWord):
            return OperatorSum(
                (*self.terms, other),
                self.constant,
                sector=_merge_sector(self.sector, other.sector),
                complex_frame=self.complex_frame,
            )
        return OperatorSum(
            self.terms,
            self.constant + other,
            sector=self.sector,
            complex_frame=self.complex_frame or bool(jnp.iscomplexobj(other)),
        )

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self) -> OperatorSum:
        return self * (-1.0)

    def __sub__(self, other) -> OperatorSum:
        return self + (-other)

    def __rsub__(self, other) -> OperatorSum:
        return (-self) + other

    def __mul__(self, scalar) -> OperatorSum:
        scaled = tuple(t * scalar for t in self.terms)
        return OperatorSum(
            scaled,
            self.constant * scalar,
            sector=self.sector,
            complex_frame=self.complex_frame or bool(jnp.iscomplexobj(scalar)),
        )

    def __rmul__(self, scalar) -> OperatorSum:
        return self.__mul__(scalar)

    def __truediv__(self, scalar) -> OperatorSum:
        return self * (1.0 / scalar)

    def energy(self, state):
        return _evaluate(self, state)


def as_operator_sum(operator: OperatorSum | OperatorWord) -> OperatorSum:
    """Return an `OperatorSum` unchanged and wrap a single word in one."""
    if isinstance(operator, OperatorSum):
        return operator
    if isinstance(operator, OperatorWord):
        return OperatorSum((operator,), complex_frame=operator.complex_frame)
    raise TypeError(f"Expected OperatorWord or OperatorSum, got {type(operator).__name__}.")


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
    cur = as_operator_sum(operator)
    for U in reversed(transformations):
        if not hasattr(U, "pull_terms"):
            raise TypeError(
                f"Transformation {type(U).__name__} does not implement pull_terms "
                "for structured operator pullback."
            )
        cur = U.pull_terms(cur, reference=reference)
    return cur


def contract_words(operator: OperatorSum | OperatorWord, state):
    """Sum the raw (possibly complex) contractions `state.contract_terms` of all words and the constant."""
    op = as_operator_sum(operator)
    total = jnp.asarray(op.constant)
    for word in op.terms:
        total = total + state.contract_terms(word)
    return total


def evaluate_pulled(operator: OperatorSum | OperatorWord, state):
    """Pull back through unitary transformations and sum raw (possibly complex) contractions."""
    ref, chain = unwrap_transformations(state)
    # Handle nonunitary filters (F† A F / F† F) explicitly at the outermost filter.
    if chain and not getattr(chain[-1], "is_unitary", True):
        outer = chain[-1]
        inner_state = state.reference
        if hasattr(outer, "expect_filtered"):
            return as_operator_sum(operator), outer.expect_filtered(operator, inner_state)
        raise TypeError(
            f"Nonunitary filter {type(outer).__name__} must implement expect_filtered."
        )

    pulled = pull_back(operator, chain, reference=ref)
    if not hasattr(ref, "contract_terms"):
        raise TypeError(
            f"Reference {type(ref).__name__} does not implement contract_terms "
            f"for pulled operator kinds {[t.kind for t in pulled.terms]}."
        )
    return pulled, contract_words(pulled, ref)
