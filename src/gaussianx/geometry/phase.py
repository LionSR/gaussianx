"""Global wavefunction phase and Berry connection evolution (`PhasedState`)."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import fermion_overlap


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

    With $A_\mu = \mathrm{Im}\,\langle \psi | \partial_\mu \psi \rangle$, under gauge
    rephasing $|\psi(x)\rangle \mapsto e^{i \chi(x)} |\psi(x)\rangle$, the connection
    shifts as $A_\mu \mapsto A_\mu + \partial_\mu \chi$, leaving $\phi(t) + \chi(x(t))$
    strictly gauge-invariant.
    """
    return -jnp.sum(A_connection * xdot) - gauge_connection - energy


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class PhasedState[S]:
    r"""Variational state augmented with a real global phase $\phi$, representing $e^{i \phi} |\psi(x)\rangle$.

    Tracks the accumulated phase alongside `state` via `berry_phase_rhs` during
    evolution without adding a variational parameter.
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


def plaquette_chern_number(frames: Array, weights: Array | None = None) -> Array:
    r"""Fukui–Hatsugai–Suzuki plaquette sum $-\frac{1}{2\pi}\sum_{\Box} w_{\Box} \arg(L_1 L_2 L_3 L_4)$ on a periodic 2D grid.

    `frames` has shape `(nkx, nky, n, n_occ)` and holds a basis of the occupied
    subspace at each grid point; the links are the unit-modulus determinants of
    the overlaps between neighbouring frames, so the result does not depend on
    the gauge of each frame. With `weights=None` every plaquette has unit weight
    and the sum is the Chern number in the sign convention of `1308.0316` Eq. (13)
    and `1405.0447` Eq. (24). Otherwise `weights` has shape `(nkx, nky)` and
    $w_{\Box}$ is its mean over the four corners of the plaquette.
    """
    U_x = jnp.roll(frames, -1, axis=0)
    U_y = jnp.roll(frames, -1, axis=1)
    U_xy = jnp.roll(U_x, -1, axis=1)

    def link(A: Array, B: Array) -> Array:
        det = fermion_overlap.slater_overlap(A, B)
        mag = jnp.abs(det)
        return jnp.where(mag > 0, det / jnp.where(mag > 0, mag, 1.0), jnp.ones_like(det))

    flux = jnp.angle(link(frames, U_x) * link(U_x, U_xy) * link(U_xy, U_y) * link(U_y, frames))
    if weights is not None:
        w_x = jnp.roll(weights, -1, axis=0)
        flux = 0.25 * (weights + w_x + jnp.roll(weights, -1, axis=1) + jnp.roll(w_x, -1, axis=1)) * flux
    return -jnp.sum(flux) / (2.0 * jnp.pi)
