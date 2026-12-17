"""Global wavefunction phase and Berry connection evolution (`PhasedState`)."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array


def needs_retraction(state) -> bool:
    """Return whether `state` requires a manifold retraction after each integration step."""
    return bool(getattr(state, "needs_retraction", hasattr(state, "retract")))


def berry_phase_rhs(
    A_connection: Array,
    xdot: Array,
    energy: Array,
    *,
    gauge_connection: Array | float = 0.0,
) -> Array:
    r"""Exact global phase rate $\dot{\phi} = -A(x) \cdot \dot{x} - \langle -i U^{\dagger} \dot{U} \rangle - E$ (`2004.01015`).

    With $A_\mu = \operatorname{Im}\langle \psi | \partial_\mu \psi \rangle$, under gauge
    rephasing $|\psi(x)\rangle \mapsto e^{i \chi(x)} |\psi(x)\rangle$, the connection
    shifts as $A_\mu \mapsto A_\mu + \partial_\mu \chi$, leaving $\phi(t) + \chi(x(t))$
    strictly gauge-invariant.
    """
    return -jnp.sum(A_connection * xdot) - gauge_connection - energy


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class PhasedState[S]:
    r"""Variational state augmented with a real global phase $\phi$, representing $e^{i \phi} |\psi(x)\rangle$.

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
        return needs_retraction(self.state)

    def retract(self) -> "PhasedState[S]":
        s = self.state.retract() if hasattr(self.state, "retract") else self.state
        return PhasedState(s, self.phase)

    def retract_step(self, tangent: "PhasedState[S]", h) -> "PhasedState[S]":
        if hasattr(self.state, "retract_step"):
            s = self.state.retract_step(tangent.state, h)
        else:
            s = jax.tree.map(lambda y, dy: y + h * dy, self.state, tangent.state)
        return PhasedState(s, self.phase + h * tangent.phase)
