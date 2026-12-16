"""Single-sector Gaussian states and pure bosonic kets."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from .._state import VariationalState
from ..gaussian import bosons, fermions, overlap
from ..gaussian.position import PositionKernel
from ._base import _EnergyState, _gradient, boson_fields, fermion_field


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

    def _project(self, grad, *, real_time):
        if real_time:
            x, p = jnp.split(grad.Delta_R, 2)
            return Coherent(2 * jnp.concatenate((p, -x)))
        return Coherent(-2 * grad.Delta_R)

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

    @classmethod
    def coherent(cls, alpha: Array):
        """Pure coherent state |α⟩ with displacement Δ_R = (2 Re α, 2 Im α) and Γ_b = I."""
        a = jnp.atleast_1d(jnp.asarray(alpha))
        Delta_R = jnp.concatenate([2.0 * a.real, 2.0 * a.imag])
        return cls(Delta_R, jnp.eye(2 * a.size, dtype=Delta_R.dtype))

    @classmethod
    def thermal(cls, Omega_b: Array, Delta_R: Array | None = None):
        """Gaussian thermal state with dimensionless generator Rᵀ Ω_b R / 4 (NOTATION.md)."""
        Gamma_b = bosons.thermal_covariance(Omega_b)
        if Delta_R is None:
            Delta_R = jnp.zeros(Gamma_b.shape[-1], dtype=Gamma_b.dtype)
        return cls(Delta_R, Gamma_b)

    @jax.jit
    def is_mixed_interior(self):
        return jnp.all(bosons.symplectic_eigenvalues(self.Gamma_b) > 1)

    @jax.jit
    def is_pure(self):
        G = self.Gamma_b
        sigma = bosons._apply_sigma(jnp.eye(len(G), dtype=G.dtype))
        return jnp.allclose(G @ bosons._apply_sigma(G), sigma, atol=1.0e-6)

    def position_kernel(self) -> PositionKernel:
        """Factor the normalized coordinate kernel for pure or mixed states."""
        return PositionKernel.from_moments(self.Delta_R, self.Gamma_b)

    def entropy(self):
        return bosons.entropy(self.Gamma_b)

    def _energy_fields(self, H, T):
        if T is None and hasattr(H, "fields"):
            return H.fields(self)

        return boson_fields(_gradient(self, H, T))

    def _project(self, grad, *, real_time):
        h_Delta, h_b = boson_fields(grad)
        if real_time:
            x, p = jnp.split(h_Delta, 2)
            return BosonGaussian(
                jnp.concatenate((p, -x)), bosons.real_time_rhs(self.Gamma_b, h_b)
            )
        return BosonGaussian(
            -self.Gamma_b @ h_Delta, bosons.imaginary_time_rhs(self.Gamma_b, h_b)
        )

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

    @classmethod
    def vacuum(cls, N_f: int, *, dtype=jnp.float64):
        """Fermion vacuum |0⟩ with Γ_f = diag(I, 0)."""
        return cls(fermions.normal_covariance(jnp.zeros((N_f, N_f), dtype=dtype)))

    @classmethod
    def from_density(cls, C: Array):
        """Number-conserving Gaussian state from one-body density matrix C_ij = ⟨c_i† c_j⟩."""
        return cls(fermions.normal_covariance(C))

    @classmethod
    def fermi_sea(cls, h1: Array, n_occ: int):
        """Ground Slater state occupying the lowest `n_occ` eigenstates of Hermitian `h1`."""
        _, U = jnp.linalg.eigh(0.5 * (h1 + h1.conj().mT))
        occ = U[:, :n_occ]
        # C_ij = ⟨c_i† c_j⟩ = ∑_{k < n_occ} U_{ik}* U_{jk}
        C = occ.conj() @ occ.T
        if not jnp.iscomplexobj(h1):
            C = C.real
        return cls(fermions.normal_covariance(C))

    @classmethod
    def thermal(cls, Omega_f: Array):
        """Thermal Nambu state Γ_f = (I + exp(−Ω_f))⁻¹ for dimensionless Ω_f (NOTATION.md)."""
        return cls(fermions.thermal_covariance(Omega_f))

    @classmethod
    def ground_state_bdg(cls, h_f: Array):
        """Pure BdG ground state for H = ½ C† h_f C (projector onto positive half of h_f)."""
        n = h_f.shape[-1] // 2
        _, U = jnp.linalg.eigh(0.5 * (h_f + h_f.conj().mT))
        U_pos = U[:, n:]
        return cls(U_pos @ U_pos.conj().mT)

    @property
    def n_modes(self) -> int:
        return int(self.Gamma_f.shape[-1] // 2)

    @property
    def density_matrix(self) -> Array:
        """One-body density matrix C_ij = ⟨c_i† c_j⟩ (lower-right Nambu block)."""
        n = self.n_modes
        return self.Gamma_f[..., n:, n:]

    @property
    def pairing_matrix(self) -> Array:
        """Anomalous pairing matrix F_ij = ⟨c_i c_j⟩ (upper-right Nambu block)."""
        n = self.n_modes
        return self.Gamma_f[..., :n, n:]

    def evolution_state(self, H, *, real_time: bool):
        # A real initial covariance stays real for real imaginary-time
        # generators. Real time (or a complex generator / frame) needs complex AD.
        if jnp.iscomplexobj(self.Gamma_f) or (
            not real_time
            and not getattr(H, "complex_frame", False)
            and not any(jnp.iscomplexobj(x) for x in jax.tree.leaves(H))
        ):
            return self
        return FermionGaussian(self.Gamma_f.astype(jnp.result_type(self.Gamma_f, 1j)))

    @jax.jit
    def is_pure(self):
        G = self.Gamma_f
        return jnp.allclose(G @ G, G, atol=1.0e-6)

    @jax.jit
    def is_mixed_interior(self):
        p = jnp.linalg.eigvalsh(self.Gamma_f)
        return jnp.all((p > 0) & (p < 1))

    def entropy(self):
        return fermions.entropy(self.Gamma_f)

    def _project(self, grad, *, real_time):
        h_f = fermion_field(grad)
        rhs = fermions.real_time_rhs if real_time else fermions.imaginary_time_rhs
        return FermionGaussian(rhs(self.Gamma_f, h_f))

    def _field(self, H, T, *, real_time: bool = False):
        state = self.evolution_state(H, real_time=real_time)
        return fermion_field(_gradient(state, H, T))

    def real_time_rhs(self, H):
        state = self.evolution_state(H, real_time=True)
        return FermionGaussian(
            fermions.real_time_rhs(
                state.Gamma_f, fermion_field(_gradient(state, H, None))
            )
        )

    def imaginary_time_rhs(self, H, T=None):
        state = self.evolution_state(H, real_time=False)
        return FermionGaussian(
            fermions.imaginary_time_rhs(
                state.Gamma_f, fermion_field(_gradient(state, H, T))
            )
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosonKet(VariationalState):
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
