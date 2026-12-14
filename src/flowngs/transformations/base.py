"""Shared unitary-frame contract and horizontal lift of reference tangents."""

from copy import replace

import jax.numpy as jnp


class Unitary:
    """Explicit promise that the frame preserves the reference spectrum."""

    __slots__ = ()


def _rotate(Gamma_f, phase):
    """Infinitesimal [Γ_f, O_f] for diagonal orbital phases, without dense products."""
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
