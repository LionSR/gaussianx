r"""Compositional non-Gaussian transformations $U = U_1 \circ U_2 \circ \dots \circ U_m$."""

from dataclasses import dataclass

import jax

from .._state import Composite
from .base import Transformation


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ComposedTransformation(Composite, Transformation):
    r"""Ordered composition of transformations, applied right-to-left (innermost last).

    In `TransformedState(reference, ComposedTransformation((U_outer, ..., U_inner)))`,
    the physical state applies $U_{\mathrm{outer}} \circ \dots \circ U_{\mathrm{inner}}$ to `reference`.
    Pulling an operator back reverses the order: first `U_outer`, then down to `U_inner`.
    """

    layers: tuple[Transformation, ...]

    @property
    def is_unitary(self) -> bool:
        return all(layer.is_unitary for layer in self.layers)

    @property
    def complex_frame(self) -> bool:
        return any(layer.complex_frame for layer in self.layers)
