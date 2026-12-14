"""Fixed-particle-number spin Slater states."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from ._base import _EnergyState


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinSlater(_EnergyState):
    """Two independent occupied frames at fixed (N↓, N↑), without pairing.

    Each real or complex matrix has shape (sites, particles of that spin)
    and orthonormal columns. Physical projectors are X X†. Occupied-space
    rotations do not affect the energy. Dynamics is on rays, not ket phases.
    No 4N × 4N Nambu matrix is stored. Use Gamma_f for a dense cross-check.
    """

    down: Array
    up: Array
    sector = "fermion"

    @property
    def Gamma_f(self):
        """Dense ⟨C C†⟩ in blocked down/up order, only formed on request."""
        D, U = self.down, self.up
        Z = jnp.zeros((D.shape[0], U.shape[0]), dtype=jnp.result_type(D, U))
        P = jnp.block([[D @ D.conj().T, Z], [Z.T, U @ U.conj().T]])
        O = jnp.zeros_like(P)
        return jnp.block([[jnp.eye(P.shape[0], dtype=P.dtype) - P, O], [O, P.T]])

    def entropy(self):
        """A normalized Slater state is pure at every fixed particle count."""
        return jnp.zeros((), self.down.real.dtype)

    def is_mixed_interior(self):
        return False

    def evolution_state(self, H, *, real_time):
        dtype = jnp.result_type(
            self.down, self.up, *jax.tree.leaves(H), 1j if real_time else 1.0
        )
        return jax.tree.map(lambda x: x.astype(dtype, copy=False), self)

    def retract(self):
        """Orthonormalize the occupied frames after a full integration step."""

        def orthogonal(X):
            Q, R = jnp.linalg.qr(X, mode="reduced")
            d = jnp.linalg.diagonal(R)
            return Q * (d / jnp.abs(d))

        return jax.tree.map(orthogonal, self)

    def imaginary_time_rhs(self, H):
        """Negative energy gradient orthogonal to the occupied columns."""
        state = self.evolution_state(H, real_time=False)

        def descend(X, g):
            hX = 0.5 * g.conj()
            return X @ (X.conj().T @ hX) - hX

        return jax.tree.map(descend, state, jax.grad(H.energy)(state))

    def real_time_rhs(self, H):
        """Time-dependent Hartree–Fock in the parallel transport gauge."""
        return jax.tree.map(lambda x: 1j * x, self.imaginary_time_rhs(H))
