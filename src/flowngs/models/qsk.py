"""Quantum Sherrington–Kirkpatrick (QSK) Chart B variational states (2204.02923).

Provides:
  - `ChartBState(phi, w, M)`: pole-free pure spin-1/2 GCS with O(N³)/O(N²)
    natural gradient (`imaginary_time_rhs`) and metric-weighted projected
    Lagrangian TDVP (`real_time_rhs`), using full automatic `jax.value_and_grad`
    over `_q_products` `custom_vjp`!
  - `ThermalChartBState(u, lam, w, M)`: complete Fixed-Ancilla Thermal Chart B
    with O(N³)/O(N²) 2N×2N Schur free-energy descent and exact Cartan–Gibbs entropy.
  - `mclachlan_force_dense`: transparent O(N⁴) / dense small-N McLachlan force
    builder for validating McLachlan vs projected Lagrangian TDVP.
"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from ..geometry import spin_cartan
from ..group import su2
from ..vqs._base import _EnergyState


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ChartBState(_EnergyState):
    """Pole-free Chart B pure spin-1/2 Cartan state |Ψ⟩ = U(w) V(M) ⨂_n |φ_n⟩.

    Parameters
    ----------
    phi : (N, 2) complex unit spinors |φ_n⟩ = (α_n, β_n)ᵀ.
    w : (N, 2, 2) complex outer SU(2) unitaries.
    M : (N, N) real symmetric zero-diagonal pair phase matrix
        V(M) = exp(-i/4 ∑_{p<q} M_{pq} σ_p^z σ_q^z).
    """

    phi: Array
    w: Array
    M: Array
    eps_v: float = field(default=0.0, metadata={"static": True})
    lam_local: float = field(default=0.0, metadata={"static": True})
    sector = "spin"
    needs_retraction = True

    def is_pure(self):
        return jnp.asarray(True)

    def entropy(self):
        return jnp.zeros((), dtype=self.M.dtype)

    def moments(self) -> tuple[Array, Array]:
        """Return lab-frame 1-body ⟨σ_i^a⟩ (N, 3) and 2-body ⟨σ_i^a σ_j^b⟩ (N, N, 3, 3)."""
        alpha, beta = self.phi[:, 0], self.phi[:, 1]
        c = (alpha.real**2 + alpha.imag**2) - (beta.real**2 + beta.imag**2)
        s_plus = alpha.conj() * beta
        m_vec, C, _, _, _, _, _ = spin_cartan.body_moments(c, s_plus, self.M)
        R = spin_cartan.su2_to_so3(self.w)
        m_lab = jnp.einsum("nab,nb->na", R, m_vec)
        C_lab = jnp.einsum("iac,ijcd,jbd->ijab", R, C, R)
        return m_lab, C_lab

    def _spin_energy(self, H) -> Array:
        m_lab, C_lab = self.moments()
        scale = 1.0 if H.pauli else 0.5
        E1 = -scale * jnp.sum(H.h * m_lab)
        E2 = -0.5 * (scale * scale) * jnp.einsum("ijab,ijab->", H.J, C_lab)
        return (E1 + E2).real

    def energy_and_chart_b_grad(self, H) -> tuple[Array, Array, Array, Array]:
        """Automatic `jax.value_and_grad` in Chart B intrinsic tangent coordinates (du, domega, dM).

        Uses `_q_products` `custom_vjp` so peak storage stays O(N²) even at N = 500!
        """
        N = self.phi.shape[0]
        zero_u = jnp.zeros((N, 2), dtype=self.M.dtype)
        zero_w = jnp.zeros((N, 2), dtype=self.M.dtype)
        zero_M = jnp.zeros_like(self.M)

        def loss(du, domega, dM):
            dz = du[:, 0] + 1j * du[:, 1]
            phi_perp = jnp.stack([-self.phi[:, 1].conj(), self.phi[:, 0].conj()], axis=-1)
            phi_p = self.phi + 0.5 * dz[:, None] * phi_perp
            omega3 = jnp.concatenate([domega, jnp.zeros((N, 1), dtype=domega.dtype)], axis=-1)
            w_p = self.w @ spin_cartan.exp_su2(omega3)
            M_p = self.M + 0.5 * (dM + dM.T)
            return ChartBState(phi_p, w_p, M_p, self.eps_v, self.lam_local)._spin_energy(H)

        E, (g_u, g_omega, g_M_raw) = jax.value_and_grad(loss, argnums=(0, 1, 2))(
            zero_u, zero_w, zero_M
        )
        # Note: in M_p = M + 0.5(dM + dM^T), varying independent pair M_{pq} (p<q) shifts BOTH
        # (p,q) and (q,p) by dM_{pq}, so dE/dM_{pq} = g_M_raw[p,q] + g_M_raw[q,p] = 2 * sym(g_M_raw)!
        g_M = g_M_raw + g_M_raw.T
        g_M = jnp.where(jnp.eye(N, dtype=bool), 0.0, g_M)
        return E, g_u, g_omega, g_M

    def _chart_b_tangent_to_state(self, du: Array, domega: Array, dM: Array) -> "ChartBState":
        """Map intrinsic Chart B velocity (du, domega, dM) to PyTree leaf derivatives."""
        dz = du[:, 0] + 1j * du[:, 1]
        phi_perp = jnp.stack([-self.phi[:, 1].conj(), self.phi[:, 0].conj()], axis=-1)
        dphi = 0.5 * dz[:, None] * phi_perp
        sx, sy, _ = su2._paulis(self.w.dtype)
        gen = -0.5j * (domega[:, 0, None, None] * sx + domega[:, 1, None, None] * sy)
        dw = self.w @ gen
        return ChartBState(dphi, dw, dM, self.eps_v, self.lam_local)

    def imaginary_time_rhs(self, H, T=None) -> "ChartBState":
        _, g_u, g_omega, g_M = self.energy_and_chart_b_grad(H)
        du, domega, dM = spin_cartan.solve_metric_schur(
            self.phi,
            self.M,
            -g_u,
            -g_omega,
            -g_M,
            eps_v=self.eps_v,
            lam_local=self.lam_local,
        )
        return self._chart_b_tangent_to_state(du, domega, dM)

    def real_time_rhs(self, H) -> "ChartBState":
        _, g_u, g_omega, g_M = self.energy_and_chart_b_grad(H)
        du, domega, dM = spin_cartan.solve_presymplectic_cubic(
            self.phi, self.M, g_u, g_omega, g_M
        )
        return self._chart_b_tangent_to_state(du, domega, dM)

    def retract(self) -> "ChartBState":
        phi_r = self.phi / jnp.linalg.norm(self.phi, axis=-1, keepdims=True)
        # QR retract w onto SU(2)
        q, r = jnp.linalg.qr(self.w)
        d = jnp.diagonal(r, axis1=-2, axis2=-1)
        ph = jnp.where(jnp.abs(d) > 0, d / jnp.where(jnp.abs(d) > 0, jnp.abs(d), 1.0), 1.0)
        w_u = q * ph[:, None, :]
        det = w_u[:, 0, 0] * w_u[:, 1, 1] - w_u[:, 0, 1] * w_u[:, 1, 0]
        w_r = w_u / jnp.sqrt(det)[:, None, None]
        M_r = 0.5 * (self.M + self.M.T)
        M_r = jnp.where(jnp.eye(self.phi.shape[0], dtype=bool), 0.0, M_r)
        return ChartBState(phi_r, w_r, M_r, self.eps_v, self.lam_local)

    def retract_step(self, tangent: "ChartBState", h) -> "ChartBState":
        """Exact Lie-group step extraction from PyTree leaf tangent `(dphi, dw, dM)`."""
        # Extract intrinsic (du, domega) from (dphi, dw):
        phi_perp = jnp.stack([-self.phi[:, 1].conj(), self.phi[:, 0].conj()], axis=-1)
        dz = 2.0 * jnp.sum(phi_perp.conj() * tangent.phi, axis=-1)
        du = jnp.stack([dz.real, dz.imag], axis=-1)
        # w† dw = -i/2 (domega_x σ_x + domega_y σ_y)
        gen = jnp.swapaxes(self.w.conj(), -1, -2) @ tangent.w
        sx, sy, _ = su2._paulis(self.w.dtype)
        dox = (1j * jnp.einsum("nij,ji->n", gen, sx)).real
        doy = (1j * jnp.einsum("nij,ji->n", gen, sy)).real
        domega = jnp.stack([dox, doy], axis=-1)
        phi_n, w_n, M_n = spin_cartan.retract_chart_b(
            self.phi, self.w, self.M, du, domega, tangent.M, h
        )
        return ChartBState(phi_n, w_n, M_n, self.eps_v, self.lam_local)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ThermalChartBState(_EnergyState):
    """Complete Fixed-Ancilla Thermal Chart B state ρ = U(w) V(M) U(u) ρ₀(λ) U†."""

    u: Array  # (N, 2, 2) inner SU(2)
    lam: Array  # (N,) real Cartan–Gibbs fields: ρ₀ ∝ exp(λ S_z) = exp(λ σ_z / 2)
    w: Array  # (N, 2, 2) outer SU(2)
    M: Array  # (N, N) real symmetric zero-diagonal pair phases
    eps_v: float = field(default=0.0, metadata={"static": True})
    lam_local: float = field(default=0.0, metadata={"static": True})
    sector = "spin"
    needs_retraction = True

    def is_pure(self):
        return jnp.asarray(False)

    def is_mixed_interior(self):
        return jnp.all(jnp.isfinite(self.lam))

    def entropy(self) -> Array:
        return su2.su2_entropy(0.5, self.lam)

    def moments(self) -> tuple[Array, Array]:
        r_mag = jnp.tanh(0.5 * self.lam)
        R_u = spin_cartan.su2_to_so3(self.u)
        r_vec = r_mag[:, None] * R_u[:, :, 2]
        c = r_vec[:, 2]
        s_plus = 0.5 * (r_vec[:, 0] + 1j * r_vec[:, 1])
        m_vec, C, _, _, _, _, _ = spin_cartan.body_moments(c, s_plus, self.M)
        R_w = spin_cartan.su2_to_so3(self.w)
        m_lab = jnp.einsum("nab,nb->na", R_w, m_vec)
        C_lab = jnp.einsum("iac,ijcd,jbd->ijab", R_w, C, R_w)
        return m_lab, C_lab

    def _spin_energy(self, H) -> Array:
        m_lab, C_lab = self.moments()
        scale = 1.0 if H.pauli else 0.5
        E1 = -scale * jnp.sum(H.h * m_lab)
        E2 = -0.5 * (scale * scale) * jnp.einsum("ijab,ijab->", H.J, C_lab)
        return (E1 + E2).real

    def free_energy_and_grad(self, H, T: float | Array = 0.0):
        """Automatic `jax.value_and_grad` of F = E - T S in Thermal Chart B tangent coords."""
        N = self.lam.shape[0]
        z_lam = jnp.zeros(N, dtype=self.lam.dtype)
        z_Xt = jnp.zeros((N, 2), dtype=self.lam.dtype)
        z_Y = jnp.zeros((N, 2), dtype=self.lam.dtype)
        z_M = jnp.zeros_like(self.M)

        def loss(dlam, dXt, dY, dM):
            u_p = self.u @ spin_cartan.exp_su2(
                jnp.concatenate([dXt, jnp.zeros((N, 1), dtype=dXt.dtype)], axis=-1)
            )
            w_p = self.w @ spin_cartan.exp_su2(
                jnp.concatenate([dY, jnp.zeros((N, 1), dtype=dY.dtype)], axis=-1)
            )
            M_p = self.M + 0.5 * (dM + dM.T)
            st = ThermalChartBState(
                u_p, self.lam + dlam, w_p, M_p, self.eps_v, self.lam_local
            )
            E = st._spin_energy(H)
            return E - T * st.entropy()

        F_val, (g_lam, g_Xt, g_Y, g_M_raw) = jax.value_and_grad(
            loss, argnums=(0, 1, 2, 3)
        )(z_lam, z_Xt, z_Y, z_M)
        g_M = jnp.where(jnp.eye(N, dtype=bool), 0.0, g_M_raw + g_M_raw.T)
        return F_val, g_lam, g_Xt, g_Y, g_M

    def imaginary_time_rhs(self, H, T=None) -> "ThermalChartBState":
        T_val = 0.0 if T is None else T
        _, g_lam, g_Xt, g_Y, g_M = self.free_energy_and_grad(H, T_val)
        dlam, dXt, dXs, dY, dM = spin_cartan.solve_thermal_metric_schur(
            self.u,
            self.lam,
            self.M,
            g_lam,
            g_Xt,
            g_Y,
            g_M,
            eps_v=self.eps_v,
            lam_local=self.lam_local,
        )
        sx, sy, sz = su2._paulis(self.u.dtype)
        gen_u = -0.5j * (
            dXt[:, 0, None, None] * sx
            + dXt[:, 1, None, None] * sy
            + dXs[:, None, None] * sz
        )
        gen_w = -0.5j * (dY[:, 0, None, None] * sx + dY[:, 1, None, None] * sy)
        return ThermalChartBState(
            self.u @ gen_u, dlam, self.w @ gen_w, dM, self.eps_v, self.lam_local
        )

    def retract(self) -> "ThermalChartBState":
        def _su2_qr(m):
            q, r = jnp.linalg.qr(m)
            d = jnp.diagonal(r, axis1=-2, axis2=-1)
            ph = jnp.where(jnp.abs(d) > 0, d / jnp.where(jnp.abs(d) > 0, jnp.abs(d), 1.0), 1.0)
            u_m = q * ph[:, None, :]
            det = u_m[:, 0, 0] * u_m[:, 1, 1] - u_m[:, 0, 1] * u_m[:, 1, 0]
            return u_m / jnp.sqrt(det)[:, None, None]

        M_r = jnp.where(jnp.eye(self.lam.shape[0], dtype=bool), 0.0, 0.5 * (self.M + self.M.T))
        return ThermalChartBState(
            _su2_qr(self.u), self.lam, _su2_qr(self.w), M_r, self.eps_v, self.lam_local
        )
