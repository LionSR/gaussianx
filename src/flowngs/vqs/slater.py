"""Fixed-particle-number spin Slater states."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import fermions
from ._base import _EnergyState


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinSlater(_EnergyState):
    r"""Two independent occupied frames at fixed $(N_\downarrow, N_\uparrow)$, without pairing.

    Each real or complex matrix has shape `(n_sites, n_spin)` and orthonormal
    columns. Physical projectors are $X X^\dagger$. Occupied-space rotations do
    not affect the energy. Dynamics is on rays, not ket phases. No
    $4N \times 4N$ Nambu matrix is stored; use `Gamma_f` for a dense cross-check.
    """

    down: Array
    up: Array
    sector = "fermion"
    needs_retraction = True

    @property
    def Gamma_f(self):
        r"""Dense $\langle C C^\dagger \rangle$ in blocked down/up order, formed only on request."""
        D, U = self.down, self.up
        Z = jnp.zeros((D.shape[0], U.shape[0]), dtype=jnp.result_type(D, U))
        P = jnp.block([[D @ D.conj().T, Z], [Z.T, U @ U.conj().T]])
        return fermions.normal_covariance(P.T)

    def is_pure(self):
        return True

    def entropy(self):
        """A normalized Slater state is pure at every fixed particle count."""
        return jnp.zeros((), self.down.real.dtype)

    def is_mixed_interior(self):
        return False

    def evolution_state(self, H, *, real_time):
        need_complex = real_time or getattr(H, "complex_frame", False)
        dtype = jnp.result_type(
            self.down, self.up, *jax.tree.leaves(H), 1j if need_complex else 1.0
        )
        return jax.tree.map(lambda x: x.astype(dtype, copy=False), self)

    def retract(self):
        """Orthonormalize the occupied frames after a full integration step."""

        def orthogonal(X):
            Q, R = jnp.linalg.qr(X, mode="reduced")
            d = jnp.linalg.diagonal(R)
            mag = jnp.abs(d)
            phase = jnp.where(mag > 0, d / jnp.where(mag > 0, mag, 1.0), 1.0)
            return Q * phase

        return jax.tree.map(orthogonal, self)

    def _project(self, grad, *, real_time):
        def descend(X, g):
            hX = 0.5 * g.conj()
            v = X @ (X.conj().T @ hX) - hX
            return 1j * v if real_time else v

        return jax.tree.map(descend, self, grad)

    def imaginary_time_rhs(self, H, T=None):
        """Negative energy gradient orthogonal to the occupied columns."""
        if T is not None:
            raise TypeError("SpinSlater is a pure fixed-number manifold (T=None only).")
        state = self.evolution_state(H, real_time=False)
        return state._project(jax.grad(H.energy)(state), real_time=False)

    def real_time_rhs(self, H):
        """Time-dependent Hartree–Fock in the parallel transport gauge."""
        state = self.evolution_state(H, real_time=True)
        return state._project(jax.grad(H.energy)(state), real_time=True)
