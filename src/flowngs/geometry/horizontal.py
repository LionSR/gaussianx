"""Ehresmann horizontal lifts for composite / transformed variational states.

For a transformed state |Ψ(r, u)⟩ = U(u) |Φ(r)⟩, raw transformation tangents
V_u generally overlap the reference tangent space T_r. Shifting the basis by the
connection matrix C (T_u^hor = T_u + T_r C) orthogonalizes the metric block:

    g'_{ru} = g_{ru} + g_{rr} C = 0  ==>  C = -g_{rr}⁺ g_{ru}

while simultaneously transforming the symplectic form:

    ω'_{ru} = ω_{ru} + ω_{rr} C   (NOTE: nonzero in general unless Kähler!)
    ω'_{uu} = ω_{uu} + Cᵀ ω_{ur} + ω_{ru}ᵀ C + Cᵀ ω_{rr} C.
"""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from .tangent import masked_symmetric_solve


class HorizontalBlocks(NamedTuple):
    """Metric and symplectic blocks in the horizontally lifted (r, u_hor) basis."""

    C: Array
    g_rr: Array
    g_uu_hor: Array
    omega_rr: Array
    omega_ru_hor: Array
    omega_uu_hor: Array


def horizontal_lift(
    g_rr: Array,
    g_ru: Array,
    g_uu: Array,
    omega_rr: Array,
    omega_ru: Array,
    omega_uu: Array,
    *,
    rtol_g: float = 1e-12,
) -> HorizontalBlocks:
    """Compute Ehresmann connection C = -g_{rr}⁺ g_{ru} and lifted (g', ω') blocks.

    By construction g'_{ru} = 0 so g' = block_diag(g_{rr}, g'_{uu}), while
    ω'_{ru} = ω_{ru} + ω_{rr} C is retained exactly (essential for non-Kähler
    and real-time moving-frame flows!).
    """
    C = -masked_symmetric_solve(g_rr, g_ru, rtol_g)
    g_uu_hor = g_uu + g_ru.T @ C
    g_uu_hor = 0.5 * (g_uu_hor + g_uu_hor.T)

    omega_ru_hor = omega_ru + omega_rr @ C
    omega_uu_hor = omega_uu + C.T @ omega_ru - omega_ru.T @ C + C.T @ omega_rr @ C
    omega_uu_hor = 0.5 * (omega_uu_hor - omega_uu_hor.T)
    return HorizontalBlocks(
        C=C,
        g_rr=0.5 * (g_rr + g_rr.T),
        g_uu_hor=g_uu_hor,
        omega_rr=0.5 * (omega_rr - omega_rr.T),
        omega_ru_hor=omega_ru_hor,
        omega_uu_hor=omega_uu_hor,
    )


def pullback_covector(dE_r: Array, dE_u: Array, C: Array) -> tuple[Array, Array]:
    """Map raw covector (dE_r, dE_u) to horizontal basis: dE'_u = dE_u + Cᵀ dE_r."""
    return dE_r, dE_u + C.T @ dE_r


def lift_velocity(v_r_hor: Array, v_u: Array, C: Array) -> tuple[Array, Array]:
    """Recover raw velocities (v_r, v_u) from horizontal (v_r_hor, v_u): v_r = v_r_hor + C v_u."""
    return v_r_hor + C @ v_u, v_u
