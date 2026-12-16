"""Structured ordered-operator IR (`Observable` interface).

Preserves lattice edge sums, local-operator batches, momentum symbols and
coupling matrices through transformation pullbacks rather than expanding into
Python-level scalar ASTs.
"""

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class OperatorWord:
    """One structured batch of ordered operator terms c_α D(g_α) L_{α1}…L_{αk}.

    Static metadata selects the algebraic contraction family; dynamic JAX arrays
    carry numerical coefficients, twists, displacements and local matrices so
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
            object.__setattr__(self, "sector", self.terms[0].sector)

    def __add__(self, other: "OperatorSum | OperatorWord | float | Array") -> "OperatorSum":
        if isinstance(other, OperatorSum):
            return OperatorSum(
                self.terms + other.terms,
                self.constant + other.constant,
                sector=self.sector or other.sector,
                complex_frame=self.complex_frame or other.complex_frame,
            )
        if isinstance(other, OperatorWord):
            return OperatorSum(
                (*self.terms, other),
                self.constant,
                sector=self.sector or other.sector,
                complex_frame=self.complex_frame,
            )
        return OperatorSum(
            self.terms,
            self.constant + other,
            sector=self.sector,
            complex_frame=self.complex_frame,
        )

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self) -> "OperatorSum":
        return self * (-1.0)

    def __sub__(self, other) -> "OperatorSum":
        return self + (-other)

    def __mul__(self, scalar) -> "OperatorSum":
        scaled = tuple(
            OperatorWord(
                kind=t.kind,
                sector=t.sector,
                coeff=t.coeff * scalar,
                sites=t.sites,
                ops=t.ops,
                twist=t.twist,
                charge_change=t.charge_change,
                aux=t.aux,
            )
            for t in self.terms
        )
        return OperatorSum(
            scaled,
            self.constant * scalar,
            sector=self.sector,
            complex_frame=self.complex_frame or bool(jnp.iscomplexobj(scalar)),
        )

    def __rmul__(self, scalar) -> "OperatorSum":
        return self.__mul__(scalar)

    def energy(self, state):
        from .contraction import evaluate

        return evaluate(self, state)


def local_spin_word(
    sites: Array,
    ops: Array,
    coeff: Array,
    *,
    sector: str = "spin",
    charge_change: Array | None = None,
    twist: Array | None = None,
) -> OperatorWord:
    """Create a batched ordered product of local spin operators on `sites`.

    sites: int array of shape (B, k)
    ops: complex/real local matrices of shape (B, k, d, d)
    coeff: scalar weights of shape (B,)
    """
    return OperatorWord(
        kind="local_product",
        sector=sector,
        coeff=jnp.asarray(coeff),
        sites=jnp.asarray(sites),
        ops=jnp.asarray(ops),
        twist=None if twist is None else jnp.asarray(twist),
        charge_change=None if charge_change is None else jnp.asarray(charge_change),
    )


def fermion_quadratic_word(
    matrix: Array,
    *,
    kind: str = "fermion_hopping",
    sector: str = "fermion",
    twist: Array | None = None,
) -> OperatorWord:
    """Structured fermion bilinear batch (`fermion_hopping` or `fermion_pairing`)."""
    return OperatorWord(
        kind=kind,
        sector=sector,
        coeff=jnp.asarray(matrix),
        twist=None if twist is None else jnp.asarray(twist),
    )


def boson_quadratic_word(
    matrix: Array,
    *,
    kind: str = "boson_hopping",
    sector: str = "boson",
    twist: Array | None = None,
) -> OperatorWord:
    """Structured boson bilinear batch (`boson_hopping` or `boson_quadrature`)."""
    return OperatorWord(
        kind=kind,
        sector=sector,
        coeff=jnp.asarray(matrix),
        twist=None if twist is None else jnp.asarray(twist),
    )
