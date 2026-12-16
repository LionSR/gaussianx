"""Compact group coherent variational states: SU(2)^N, Thermal SU(2)^N, SU(d)^N, Clusters."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from ..group import su2, sun
from ._base import _EnergyState, _gradient


def _normalize_quats(q: Array) -> Array:
    nrm = jnp.linalg.norm(q, axis=-1, keepdims=True)
    safe = jnp.where(nrm > 0, nrm, 1.0)
    return q / safe


def _retract_unitary(u: Array) -> Array:
    q, r = jnp.linalg.qr(u)
    d = jnp.diagonal(r, axis1=-2, axis2=-1)
    mag = jnp.abs(d)
    safe = jnp.where(mag > 0, mag, 1.0)
    phase = jnp.where(mag > 0, d / safe, 1.0)
    return q * phase[..., None, :]


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinCoherent(_EnergyState):
    """Pure SU(2)^N spin-S coherent state |ψ⟩ = ⨂_k u(q_k) |S, -S⟩.

    Stored as unit quaternions `q: (N, 4)` with `u(q) = w I + i (x σ_x + y σ_y + z σ_z)`.
    Exact Kähler geometry on (S²)ᴺ has symplectic form ω = -S sin θ dθ ∧ dφ
    and metric g = S (dθ² + sin²θ dφ²), so real-time precession is ∂_t n = (1/S) n × (∂E/∂n)
    and imaginary-time descent is ∂_τ n = -(1/S) (I − n nᵀ) ∂E/∂n!
    """

    q: Array
    spin: float = field(default=0.5, metadata={"static": True})
    sector = "spin"
    needs_retraction = True

    @classmethod
    def aligned(cls, N: int, axis: str = "-z", *, spin: float = 0.5) -> "SpinCoherent":
        """Product spin-S state polarized along ±x, ±y, or ±z."""
        s2 = 1.0 / jnp.sqrt(2.0)
        table = {
            "-z": [1.0, 0.0, 0.0, 0.0],
            "+z": [0.0, 0.0, 1.0, 0.0],
            "+x": [s2, 0.0, -s2, 0.0],
            "-x": [s2, 0.0, s2, 0.0],
            "+y": [s2, s2, 0.0, 0.0],
            "-y": [s2, -s2, 0.0, 0.0],
        }
        if axis not in table:
            raise ValueError(f"Unknown axis {axis!r}; expected one of {tuple(table)}.")
        q0 = jnp.asarray(table[axis], dtype=jnp.float64)
        return cls(jnp.broadcast_to(q0, (N, 4)).copy(), spin=spin)

    @classmethod
    def from_angles(cls, theta: Array, phi: Array, *, spin: float = 0.5) -> "SpinCoherent":
        """Construct from polar angles (θ, φ) where Bloch vector is (sin θ cos φ, sin θ sin φ, cos θ).

        Maps |S, -S⟩ -> Bloch vector n = (sin θ cos φ, sin θ sin φ, cos θ) via
        u = exp(-i φ S_z) exp(-i (π - θ) S_y).
        """
        u = su2.euler_to_su2(jnp.pi - jnp.asarray(theta), jnp.asarray(phi))
        return cls(su2.su2_to_quat(u), spin=spin)

    def su2_matrices(self) -> Array:
        return su2.quat_to_su2(self.q)

    def bloch_vectors(self) -> Array:
        """Unit Bloch vectors n_k = ⟨S_k⟩ / S ∈ S² (shape `(N, 3)`)."""
        R = su2.quat_to_so3(self.q)
        # Since ρ_ref = u |S,-S⟩⟨S,-S| u†, ⟨S_a⟩ = ⟨-S| u† S_a u |-S⟩ = -S R[a, 2].
        return -R[..., :, 2]

    def spin_expectations(self) -> Array:
        """Local spin expectations ⟨S_k⟩ = S n_k (shape `(N, 3)`)."""
        return self.spin * self.bloch_vectors()

    def is_pure(self):
        return jnp.asarray(True)

    def entropy(self):
        return jnp.zeros((), dtype=self.q.dtype)

    def retract(self) -> "SpinCoherent":
        return SpinCoherent(_normalize_quats(self.q), spin=self.spin)

    def retract_step(self, tangent: "SpinCoherent", h) -> "SpinCoherent":
        return SpinCoherent(_normalize_quats(self.q + h * tangent.q), spin=self.spin)

    def _project(self, grad: "SpinCoherent", *, real_time: bool) -> "SpinCoherent":
        """Exact Kähler projection on S² in unit-quaternion coordinates (mobility 1/S).

        Let R_a(q) = ∂/∂ε_a [q · exp(i ε_a σ_a / 2)]|_{0} be the right-invariant
        tangent vectors on SU(2) at q, where a ∈ {x, y} span the physical S²
        tangent space and a = z is the U(1) phase stabilizer of |S, -S⟩.
        With ⟨V_a | V_b⟩ = (S / 2) (δ_ab + i ε_{ab}) (check: S_x |S,-S⟩ = √(S/2) |S,-S+1⟩,
        so ||(-i S_x)|-S⟩||² = S/2 and 2 Im⟨-i S_x | -i S_y⟩ = -2 Im(i S/2) = -S):
          - Real time:  dq/dt = (1/S) (g_y R_x - g_x R_y)  ->  ∂_t n = (1/S) n × (∂E/∂n)
          - Imag time:  dq/dτ = -(1/S) (g_x R_x + g_y R_y) ->  ∂_τ n = -(1/S) (I - n nᵀ) ∂E/∂n
        where g_a = ⟨grad.q, R_a(q)⟩ is the directional derivative along R_a(q)!
        """
        # Right multiplication of quaternion q = (w, x, y, z) by (0, 1, 0, 0)/2 and (0, 0, 1, 0)/2:
        # q · (0, 1, 0, 0) = (-x, w, z, -y)   (since q_1 i = w i - x + y k - z j? Check su2!)
        # Verify directly via u(q) @ (i σ_a / 2) -> su2_to_quat!
        u = su2.quat_to_su2(self.q)
        sx, sy, _ = su2._paulis(u.dtype)
        # Right-invariant generators: d/dε [u exp(-i ε σ_a / 2)] = u (-i σ_a / 2)
        # Check commutator: [-i S_x, -i S_y] = -i S_z.
        # On |-S⟩: (-i S_x)|-S⟩ = -i √(S/2) |-S+1⟩; (-i S_y)|-S⟩ = √(S/2) |-S+1⟩.
        # Inner product ⟨V_x|V_y⟩ = (+i √(S/2))(√(S/2)) = +i S/2!
        # Therefore g = 2 Re⟨V|V⟩ = S I_2, ω = 2 Im⟨V|V⟩ = [[0, S], [-S, 0]].
        # TDVP: ω ẋ = -∂E => [S ẏ, -S ẋ] = [-g_x, -g_y] => ẋ = +g_y / S, ẏ = -g_x / S.
        # ITE:  g ẋ = -∂E => ẋ = -g_x / S, ẏ = -g_y / S.
        # Wait: verify physical precession for H = h S_z (E = h S n_z):
        # At n = (1, 0, 0), ∂E/∂n = (0, 0, h S), so ṅ = (1/S) n × (∂E/∂n) = (0, -h, 0).
        # Let's check with u(q) @ (-i σ_a / 2)!
        Rx = su2.su2_to_quat(u @ (-0.5j * sx))  # (N, 4)
        Ry = su2.su2_to_quat(u @ (-0.5j * sy))  # (N, 4)
        gx = jnp.sum(grad.q * Rx, axis=-1, keepdims=True)
        gy = jnp.sum(grad.q * Ry, axis=-1, keepdims=True)
        inv_S = 1.0 / self.spin
        if real_time:
            dq = inv_S * (-gy * Rx + gx * Ry)
        else:
            dq = -inv_S * (gx * Rx + gy * Ry)
        return SpinCoherent(dq, spin=self.spin)

    def real_time_rhs(self, H) -> "SpinCoherent":
        return self._project(jax.grad(H.energy)(self), real_time=True)

    def imaginary_time_rhs(self, H, T=None) -> "SpinCoherent":
        return self._project(_gradient(self, H, T), real_time=False)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ThermalSpinCoherent(_EnergyState):
    """Cartan–Gibbs thermal SU(2)^N state ρ = ⨂_k u(q_k) [exp(λ_k S_z)/Z_S(λ_k)] u(q_k)†."""

    q: Array
    lam: Array
    spin: float = field(default=0.5, metadata={"static": True})
    sector = "spin"
    needs_retraction = True

    def su2_matrices(self) -> Array:
        return su2.quat_to_su2(self.q)

    def spin_expectations(self) -> Array:
        """Local spin expectations ⟨S_k⟩ = μ_S(λ_k) R_k e_z (shape `(N, 3)`)."""
        _, mu, _ = su2.su2_entropy_and_moments(self.spin, self.lam)
        R = su2.quat_to_so3(self.q)
        return mu[..., None] * R[..., :, 2]

    def entropy(self) -> Array:
        return su2.su2_entropy(self.spin, self.lam)

    def is_pure(self):
        return jnp.asarray(False)

    def is_mixed_interior(self):
        return jnp.all(jnp.isfinite(self.lam))

    def retract(self) -> "ThermalSpinCoherent":
        return ThermalSpinCoherent(_normalize_quats(self.q), self.lam, spin=self.spin)

    def retract_step(self, tangent: "ThermalSpinCoherent", h) -> "ThermalSpinCoherent":
        return ThermalSpinCoherent(
            _normalize_quats(self.q + h * tangent.q),
            self.lam + h * tangent.lam,
            spin=self.spin,
        )

    def _project(self, grad: "ThermalSpinCoherent", *, real_time: bool) -> "ThermalSpinCoherent":
        u = su2.quat_to_su2(self.q)
        sx, sy, _ = su2._paulis(u.dtype)
        Rx = su2.su2_to_quat(u @ (-0.5j * sx))
        Ry = su2.su2_to_quat(u @ (-0.5j * sy))
        gx = jnp.sum(grad.q * Rx, axis=-1, keepdims=True)
        gy = jnp.sum(grad.q * Ry, axis=-1, keepdims=True)
        _, mu, var = su2.su2_entropy_and_moments(self.spin, self.lam)
        if real_time:
            # Isospectral von Neumann precession: λ̇ = 0, ω_{xy} = -μ(λ) (since ⟨S_z⟩ = +μ).
            safe_mu = jnp.where(jnp.abs(mu) > 1e-12, mu, 1.0)[..., None]
            dq = jnp.where(jnp.abs(mu)[..., None] > 1e-12, (-gy * Rx + gx * Ry) / safe_mu, 0.0)
            return ThermalSpinCoherent(dq, jnp.zeros_like(self.lam), spin=self.spin)
        # Purification metric on Cartan–Gibbs: g_{λλ} = var(λ)/2, so dλ/dτ = -2 var⁻¹ ∂F/∂λ.
        # Transverse rotation mobility scales with 1/var (smooth through λ = 0).
        safe_var = jnp.where(var > 1e-14, var, 1.0)
        dlam = -2.0 * grad.lam / safe_var
        dq = -(gx * Rx + gy * Ry) / safe_var[..., None]
        return ThermalSpinCoherent(dq, dlam, spin=self.spin)

    def real_time_rhs(self, H) -> "ThermalSpinCoherent":
        return self._project(jax.grad(H.energy)(self), real_time=True)

    def imaginary_time_rhs(self, H, T=None) -> "ThermalSpinCoherent":
        return self._project(_gradient(self, H, T), real_time=False)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SUnCoherent(_EnergyState):
    """Pure or Cartan–Gibbs thermal SU(d)^N coherent state (2012.12162).

    Pure (`lam is None`): |ψ⟩ = ⨂_k u_k |0⟩ with `u: (N, d, d)` unitary.
    Thermal (`lam` of shape `(N, d)`): ρ = ⨂_k u_k diag(softmax(lam_k)) u_k†.
    """

    u: Array
    lam: Array | None = None
    sector = "sun"
    needs_retraction = True

    def is_pure(self):
        return jnp.asarray(self.lam is None)

    def is_mixed_interior(self):
        return jnp.asarray(self.lam is not None)

    def entropy(self) -> Array:
        if self.lam is None:
            return jnp.zeros((), dtype=self.u.real.dtype)
        return sun.sud_entropy(self.lam)

    def retract(self) -> "SUnCoherent":
        return SUnCoherent(_retract_unitary(self.u), self.lam)

    def retract_step(self, tangent: "SUnCoherent", h) -> "SUnCoherent":
        lam_new = None if self.lam is None else self.lam + h * tangent.lam
        return SUnCoherent(_retract_unitary(self.u + h * tangent.u), lam_new)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ClusterState(_EnergyState):
    """Product of entangled local d_c-dimensional cluster kets (PRD Study B).

    `psi: (N_c, d_c)` complex unit vectors (one per cluster, e.g. d_c = 4 for
    entangled spin pairs), and `charges: (N_c, k_c, d_c)` static/fixed diagonal
    Cartan eigenvalues (e.g. local S_z on each spin inside each pair).
    """

    psi: Array
    charges: Array
    sector = "cluster"
    needs_retraction = True

    def is_pure(self):
        return jnp.asarray(True)

    def entropy(self):
        return jnp.zeros((), dtype=self.psi.real.dtype)

    def retract(self) -> "ClusterState":
        nrm = jnp.linalg.norm(self.psi, axis=-1, keepdims=True)
        safe = jnp.where(nrm > 0, nrm, 1.0)
        return ClusterState(self.psi / safe, self.charges)

    def retract_step(self, tangent: "ClusterState", h) -> "ClusterState":
        updated = ClusterState(self.psi + h * tangent.psi, self.charges)
        return updated.retract()

    def _project(self, grad: "ClusterState", *, real_time: bool) -> "ClusterState":
        """Exact Kähler TDVP / ITE on the product of projective spaces ∏_c ℂP^{d_c - 1}."""
        # For |ψ_c⟩ with ⟨ψ_c|ψ_c⟩ = 1 and E(ψ, ψ*), the Wirtinger gradient is
        # ∂E/∂ψ* = (∂E/∂Re + i ∂E/∂Im)/2 = ½ conj(grad_jax) since JAX returns ∂E/∂Re - i ∂E/∂Im!
        # Wait: check FlowNGS vqs/_base.py convention! JAX grad(f)(z) returns ∂f/∂x - i ∂f/∂y
        # so dE = Re⟨grad.conj(), dψ⟩! Wait: let's verify:
        # If E(z) = z* H z = (x - iy) H (x + iy), then ∂E/∂x = 2 Re(H z), ∂E/∂y = 2 Im(H z).
        # JAX grad(E)(z) returns ∂E/∂x - i ∂E/∂y = 2 (H z)*!
        # Wait: therefore (grad.psi).conj() = 2 H ψ!
        # So H ψ = 0.5 * grad.psi.conj()!
        # Projected Schrödinger eq: i ∂_t ψ = (I - |ψ⟩⟨ψ|) H ψ => ∂_t ψ = -i (I - |ψ⟩⟨ψ|) (0.5 grad*).
        # Projected ITE: ∂_τ ψ = -(I - |ψ⟩⟨ψ|) H ψ = -(I - |ψ⟩⟨ψ|) (0.5 grad*).
        h_psi = 0.5 * grad.psi.conj()
        overlap = jnp.sum(self.psi.conj() * h_psi, axis=-1, keepdims=True)
        proj = h_psi - overlap * self.psi
        dpsi = (-1j * proj) if real_time else (-proj)
        return ClusterState(dpsi, jnp.zeros_like(self.charges))

    def real_time_rhs(self, H) -> "ClusterState":
        return self._project(jax.grad(H.energy)(self), real_time=True)

    def imaginary_time_rhs(self, H, T=None) -> "ClusterState":
        return self._project(_gradient(self, H, T), real_time=False)
