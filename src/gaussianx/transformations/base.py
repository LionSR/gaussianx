"""Shared unitary-frame contract and horizontal lift of reference tangents."""

from copy import replace
from typing import ClassVar

import jax.numpy as jnp

from .._state import ManifoldPoint


class Transformation(ManifoldPoint):
    """Base contract for frame transformations (unitary or nonunitary filter)."""

    __slots__ = ()
    is_unitary: ClassVar[bool] = True
    complex_frame: ClassVar[bool] = False

    def joint_chart(self, reference, chart):
        """Coordinates around `reference` and `self` together, where `chart` is a chart of the reference alone.

        The result maps a tangent of the reference and one of the transformation to the moved pair. By default the
        two move independently.
        """
        own = self.tangent_chart()
        return lambda v, w: (chart(v), own(w))


class Unitary(Transformation):
    """Explicit promise that the frame preserves the reference spectrum."""

    __slots__ = ()
    is_unitary: ClassVar[bool] = True


class Filter(Transformation):
    r"""Nonunitary operator $F$ (e.g., $U_3$ parity filter); does not preserve entropy."""

    __slots__ = ()
    is_unitary: ClassVar[bool] = False


def _rotate(Gamma_f, phase):
    r"""Infinitesimal commutator $[\Gamma_f, O_f]$ for diagonal orbital phases, without dense products."""
    O = 1j * jnp.concatenate((phase, -phase))
    return Gamma_f * (O[None, :] - O[:, None])


def _shift(state, dR):
    """Add `dR` to the mean of the oscillators of a state or of its tangent."""
    b = state.bosons
    return replace(state, bosons=replace(b, Delta_R=b.Delta_R + dR))


def _lift(tangent, dR, dG):
    """Add the horizontal compensation to the projected reference velocities."""
    f = tangent.fermions
    return replace(_shift(tangent, dR), fermions=replace(f, Gamma_f=f.Gamma_f + dG))
