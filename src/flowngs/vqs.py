"""JAX variational states. One sector per state; vmap over independent states."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from . import bosons, fermions
from ._state import VariationalState
from .holstein import State as LangFirsov

__all__ = [
    "BosonGaussian",
    "Coherent",
    "FermionGaussian",
    "LangFirsov",
    "VariationalState",
]


class _Gaussian(VariationalState):
    __slots__ = ()

    def expect(self, operator):
        return operator.energy(self)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Coherent(_Gaussian):
    """Displacement-only pure manifold. Same quadratures, no squeezing."""

    sector = "boson"
    Delta_R: Array

    @property
    def Gamma_b(self):
        return jnp.eye(self.Delta_R.size, dtype=self.Delta_R.dtype)

    def is_pure(self):
        return True

    def entropy(self):
        return jnp.zeros((), self.Delta_R.dtype)

    def is_mixed_interior(self):
        return False

    def _field(self, H):
        return 2 * jax.grad(H.energy)(self).Delta_R

    def real_time_rhs(self, H):
        x, p = jnp.split(self._field(H), 2)
        return Coherent(jnp.concatenate((p, -x)))

    def imaginary_time_rhs(self, H, T=None):
        return Coherent(-self._field(H))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosonGaussian(_Gaussian):
    """First moments and the centered covariance, in blocked (x,p) order."""

    sector = "boson"
    Delta_R: Array
    Gamma_b: Array

    @classmethod
    def vacuum(cls, N_b):
        return cls(jnp.zeros(2 * N_b), jnp.eye(2 * N_b))

    @jax.jit
    def is_mixed_interior(self):
        return jnp.all(bosons.symplectic_eigenvalues(self.Gamma_b) > 1)

    @jax.jit
    def is_pure(self):
        G = self.Gamma_b
        sigma = bosons._apply_sigma(jnp.eye(len(G), dtype=G.dtype))
        return jnp.allclose(G @ bosons._apply_sigma(G), sigma, atol=1.0e-6)

    def entropy(self):
        return bosons.entropy(self.Gamma_b)

    def _energy_fields(self, H, T):
        if T is None and hasattr(H, "fields"):
            return H.fields(self)

        def objective(state):
            E = state.expect(H)
            return E if T is None else E - T * state.entropy()

        grad = jax.grad(objective)(self)
        G = grad.Gamma_b
        return 2 * grad.Delta_R, 2 * (G + G.T)

    def real_time_rhs(self, H):
        h_Delta, h_b = self._energy_fields(H, None)
        x, p = jnp.split(h_Delta, 2)
        return BosonGaussian(
            jnp.concatenate((p, -x)), bosons.real_time_rhs(self.Gamma_b, h_b)
        )

    def imaginary_time_rhs(self, H, T=None):
        h_Delta, Omega_MF = self._energy_fields(H, T)
        return BosonGaussian(
            -self.Gamma_b @ h_Delta, bosons.imaginary_time_rhs(self.Gamma_b, Omega_MF)
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermionGaussian(_Gaussian):
    """Nambu covariance Γ_f = ⟨C C†⟩. Independent coordinates obey particle–hole symmetry."""

    sector = "fermion"
    Gamma_f: Array

    def evolution_state(self, H, *, real_time: bool):
        # A real initial covariance stays real for real imaginary-time
        # generators. Real time (or a complex generator) needs complex AD.
        if jnp.iscomplexobj(self.Gamma_f) or (
            not real_time and not any(jnp.iscomplexobj(x) for x in jax.tree.leaves(H))
        ):
            return self
        return FermionGaussian(self.Gamma_f.astype(jnp.result_type(self.Gamma_f, 1j)))

    @jax.jit
    def is_mixed_interior(self):
        p = jnp.linalg.eigvalsh(self.Gamma_f)
        return jnp.all((p > 0) & (p < 1))

    def entropy(self):
        return fermions.entropy(self.Gamma_f)

    def _field(self, H, T):
        def objective(state):
            E = state.expect(H)
            return E if T is None else E - T * state.entropy()

        # JAX's real scalar gradient uses Re(sum(g δΓ)). Project to
        # Hermitian, particle–hole odd fields before applying E30/E31.
        g = jax.grad(objective)(self).Gamma_f.conj()
        g = (g + g.conj().T) / 2
        n = g.shape[0] // 2
        return jnp.roll(g.T, (n, n), axis=(0, 1)) - g

    def real_time_rhs(self, H):
        return FermionGaussian(
            fermions.real_time_rhs(self.Gamma_f, self._field(H, None))
        )

    def imaginary_time_rhs(self, H, T=None):
        return FermionGaussian(
            fermions.imaginary_time_rhs(self.Gamma_f, self._field(H, T))
        )
