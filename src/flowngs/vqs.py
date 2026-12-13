"""JAX variational states. One sector per state; vmap over independent states."""

from copy import replace
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from . import bosons, fermions, overlap
from ._state import VariationalState
from .holstein import State as LangFirsov
from .transformations import Unitary

__all__ = [
    "BosonGaussian",
    "BosonKet",
    "Coherent",
    "FermionGaussian",
    "LangFirsov",
    "NonGaussian",
    "ProductGaussian",
    "SpinSlater",
    "VariationalState",
]


class _EnergyState(VariationalState):
    __slots__ = ()

    def expect(self, operator):
        return operator.energy(self)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Coherent(_EnergyState):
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

    def _energy_and_velocity(self, H):
        value, grad = jax.value_and_grad(H.energy)(self)
        x, p = jnp.split(grad.Delta_R, 2)
        return value, Coherent(2 * jnp.concatenate((p, -x)))

    def real_time_rhs(self, H):
        return self._energy_and_velocity(H)[1]

    def imaginary_time_rhs(self, H, T=None):
        return Coherent(-2 * jax.grad(H.energy)(self).Delta_R)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosonGaussian(_EnergyState):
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

        return _boson_fields(_gradient(self, H, T))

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
class FermionGaussian(_EnergyState):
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
        state = self.evolution_state(H, real_time=False)
        return _fermion_field(_gradient(state, H, T))

    def real_time_rhs(self, H):
        return FermionGaussian(
            fermions.real_time_rhs(self.Gamma_f, self._field(H, None))
        )

    def imaginary_time_rhs(self, H, T=None):
        return FermionGaussian(
            fermions.imaginary_time_rhs(self.Gamma_f, self._field(H, T))
        )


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


def _boson_fields(grad):
    G = grad.Gamma_b
    return 2 * grad.Delta_R, 2 * (G + G.T)


def _fermion_field(grad):
    # JAX uses Re(sum(g δΓ)). Project to Hermitian particle–hole odd fields.
    g = grad.Gamma_f.conj()
    g = (g + g.conj().T) / 2
    n = g.shape[0] // 2
    return jnp.roll(g.T, (n, n), axis=(0, 1)) - g


class DensityMoments(NamedTuple):
    """Physical contractions for density-coupled models; no normal ordering."""

    rho: Array  # <c†_i c_j>
    nn: Array  # <n_i n_j>
    x: Array
    xx: Array
    pp: Array
    xn: Array  # <x_a n_i>


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ProductGaussian(_EnergyState):
    """Independent oscillator and Nambu Gaussian factors, jointly optimized."""

    sector = "bose_fermi"
    bosons: BosonGaussian
    fermions: FermionGaussian

    def density_moments(self) -> DensityMoments:
        G = self.fermions.Gamma_f
        n, D = fermions.density_correlations(G)
        b = self.bosons
        x, p = jnp.split(b.Delta_R, 2)
        return DensityMoments(
            G[n.size :, n.size :],
            D + jnp.outer(n, n),
            x,
            b.Gamma_b[: x.size, : x.size] + jnp.outer(x, x),
            b.Gamma_b[x.size :, x.size :] + jnp.outer(p, p),
            jnp.outer(x, n),
        )

    def entropy(self):
        return self.bosons.entropy() + self.fermions.entropy()

    def is_mixed_interior(self):
        return self.bosons.is_mixed_interior() & self.fermions.is_mixed_interior()

    def evolution_state(self, H, *, real_time):
        if jnp.iscomplexobj(self.fermions.Gamma_f):
            return self
        return replace(
            self,
            fermions=self.fermions.evolution_state(
                H, real_time=real_time or getattr(H, "complex_frame", False)
            ),
        )

    def _project(self, grad, *, real_time):
        d, h_b = _boson_fields(grad.bosons)
        h_f = _fermion_field(grad.fermions)
        b, f = self.bosons, self.fermions
        if real_time:
            d = bosons._apply_sigma(d, axis=0)
            db = bosons.real_time_rhs(b.Gamma_b, h_b)
            df = fermions.real_time_rhs(f.Gamma_f, h_f)
        else:
            d = -b.Gamma_b @ d
            db = bosons.imaginary_time_rhs(b.Gamma_b, h_b)
            df = fermions.imaginary_time_rhs(f.Gamma_f, h_f)
        return ProductGaussian(BosonGaussian(d, db), FermionGaussian(df))

    def real_time_rhs(self, H):
        state = self.evolution_state(H, real_time=True)
        return state._project(jax.grad(H.energy)(state), real_time=True)

    def imaginary_time_rhs(self, H, T=None):
        state = self.evolution_state(H, real_time=False)
        return state._project(_gradient(state, H, T), real_time=False)


def _gradient(state, H, T):
    def objective(y):
        E = y.expect(H)
        return E if T is None else E - T * y.entropy()

    return jax.grad(objective)(state)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class NonGaussian[U: Unitary](_EnergyState):
    """A product reference and a variational unitary, not a nonunitary filter.

    Transformations provide their own contraction and horizontal lift.
    Moving real time requires a gate with its own symplectic projection.
    For dynamics at fixed U use operator.InFrame.
    """

    sector = "bose_fermi"
    reference: ProductGaussian
    transformation: U

    def __post_init__(self):
        if not isinstance(self.transformation, Unitary):
            raise TypeError("This chart requires a unitary transformation.")

    def density_moments(self) -> DensityMoments:
        return self.transformation.density_moments(self.reference)

    def entropy(self):
        return self.reference.entropy()

    def is_mixed_interior(self):
        return self.reference.is_mixed_interior()

    def evolution_state(self, H, *, real_time):
        if jnp.iscomplexobj(self.reference.fermions.Gamma_f):
            return self
        return replace(
            self, reference=self.reference.evolution_state(H, real_time=True)
        )

    @property
    def supports_real_time(self):
        return hasattr(self.transformation, "real_time_tangent")

    def _project(self, H, T, *, real_time):
        state = self.evolution_state(H, real_time=real_time)
        grad = _gradient(state, H, T)
        ref = state.reference
        v = ref._project(grad.reference, real_time=real_time)
        U = state.transformation
        project = U.real_time_tangent if real_time else U.imaginary_time_tangent
        return NonGaussian(*project(ref, v, grad.reference, grad.transformation))

    def imaginary_time_rhs(self, H, T=None):
        """Projected descent of E or E−TS, including U†∂U."""
        return self._project(H, T, real_time=False)

    def real_time_rhs(self, H):
        """Symplectic evolution of both gate and reference; not fixed-frame dynamics."""
        return self._project(H, None, real_time=True)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosonKet:
    """Pure, fixed-frame real-time state with a separate wavefunction phase.

    This is evolution data, not an extra variational parameter. The phase
    gauge and the normalized complex amplitude are defined in overlap.py.
    A coherent trajectory needs only displacement and phase. A general pure
    Gaussian also transports the covariance and the phase of its width.
    """

    state: Coherent | BosonGaussian
    phase: Array | float = 0.0
    sector = "boson"

    def is_pure(self):
        return self.state.is_pure()

    def real_time_rhs(self, H):
        b = self.state
        if isinstance(b, Coherent):
            value, v = b._energy_and_velocity(H)
            q, p = jnp.split(b.Delta_R, 2)
            dq, dp = jnp.split(v.Delta_R, 2)
            rate = (p @ dq - q @ dp) / 4 - value
            return BosonKet(v, rate)
        v = b.real_time_rhs(H)
        rate = overlap.phase_rhs(
            b.Delta_R, b.Gamma_b, v.Delta_R, v.Gamma_b, b.expect(H)
        )
        return BosonKet(v, rate)

    def overlap(self, ket):
        """Normalized complex ⟨self|ket⟩ in the position-wavefunction gauge."""
        a, b = self.state, ket.state
        if isinstance(a, Coherent) and isinstance(b, Coherent):
            return overlap.coherent_amplitude(
                a.Delta_R, b.Delta_R, self.phase, ket.phase
            )
        return overlap.amplitude(
            a.Delta_R, a.Gamma_b, b.Delta_R, b.Gamma_b, self.phase, ket.phase
        )
