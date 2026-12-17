r"""Compositional non-Gaussian transformations $U = U_1 \circ U_2 \circ \dots \circ U_m$."""

from dataclasses import dataclass

import jax

from .base import Transformation


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ComposedTransformation(Transformation):
    r"""Ordered composition of transformations, applied right-to-left (innermost last).

    In `TransformedState(reference, ComposedTransformation((U_outer, ..., U_inner)))`,
    the physical state applies $U_{\mathrm{outer}} \circ \dots \circ U_{\mathrm{inner}}$ to `reference`.
    Pulling an operator back reverses the order: first `U_outer`, then down to `U_inner`.
    """

    layers: tuple[Transformation, ...]

    @property
    def is_unitary(self) -> bool:
        return all(getattr(layer, "is_unitary", False) for layer in self.layers)

    @property
    def complex_frame(self) -> bool:
        return any(getattr(layer, "complex_frame", False) for layer in self.layers)

    @property
    def needs_retraction(self) -> bool:
        return any(
            getattr(layer, "needs_retraction", hasattr(layer, "retract"))
            for layer in self.layers
        )

    def retract(self):
        return ComposedTransformation(
            tuple(
                layer.retract() if hasattr(layer, "retract") else layer
                for layer in self.layers
            )
        )

    def retract_step(self, tangent, h):
        return ComposedTransformation(
            tuple(
                layer.retract_step(dt, h)
                if hasattr(layer, "retract_step")
                else jax.tree.map(lambda y, dy: y + h * dy, layer, dt)
                for layer, dt in zip(self.layers, tangent.layers, strict=True)
            )
        )
