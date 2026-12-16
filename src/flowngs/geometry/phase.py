"""Global wavefunction phase and Berry connection evolution (PhasedState)."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array


def berry_phase_rhs(
    A_connection: Array,
    xdot: Array,
    energy: Array,
    *,
    gauge_connection: Array | float = 0.0,
) -> Array:
    """Exact global phase rate φ̇ = −A(x)·ẋ − ⟨−i U† U̇⟩ − E (`2004.01015`).

    With A_μ = Im⟨ψ|∂_μ ψ⟩, under gauge rephasing |ψ(x)⟩ ↦ e^{i χ(x)} |ψ(x)⟩,
    A_μ ↦ A_μ + ∂_μ χ so φ(t) + χ(x(t)) is strictly gauge-invariant!
    """
    return -jnp.sum(A_connection * xdot) - gauge_connection - energy


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class PhasedState[S]:
    """Variational state augmented with a real global phase φ (e^{i φ} |ψ(x)⟩).

    The global phase is evolution data (not a variational parameter) and evolves
    via `berry_phase_rhs` alongside the variational state `state`.
    """

    state: S
    phase: Array

    @property
    def sector(self):
        return self.state.sector

    @property
    def needs_retraction(self) -> bool:
        return bool(
            getattr(self.state, "needs_retraction", hasattr(self.state, "retract"))
        )

    def retract(self) -> "PhasedState[S]":
        s = self.state.retract() if hasattr(self.state, "retract") else self.state
        return PhasedState(s, self.phase)

    def retract_step(self, tangent: "PhasedState[S]", h) -> "PhasedState[S]":
        if hasattr(self.state, "retract_step"):
            s = self.state.retract_step(tangent.state, h)
        else:
            s = jax.tree.map(lambda y, dy: y + h * dy, self.state, tangent.state)
        return PhasedState(s, self.phase + h * tangent.phase)
