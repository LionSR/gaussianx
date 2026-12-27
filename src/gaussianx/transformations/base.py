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


def _lift(tangent, dR, dG):
    """Add the horizontal compensation to the projected reference velocities."""
    b, f = tangent.bosons, tangent.fermions
    return replace(
        tangent,
        bosons=replace(b, Delta_R=b.Delta_R + dR),
        fermions=replace(f, Gamma_f=f.Gamma_f + dG),
    )
