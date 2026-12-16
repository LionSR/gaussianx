r"""Quantum Sherrington–Kirkpatrick (QSK) Chart B variational states (`2204.02923`).

Provides:

- `ChartBState(phi, w, M)`: pole-free pure spin-$1/2$ generalized coherent state with
  $O(N^3)/O(N^2)$ natural gradient (`imaginary_time_rhs`) and metric-weighted projected
  Lagrangian TDVP (`real_time_rhs`), using full automatic `jax.value_and_grad` over
  `_q_products` `custom_vjp`.
- `ThermalChartBState(u, lam, w, M)`: complete Fixed-Ancilla Thermal Chart B with
  $O(N^3)/O(N^2)$ $2N\times 2N$ Schur free-energy descent and exact Cartan–Gibbs entropy.
- `sample_qsk_couplings`, `spin_glass_susceptibility`, `product_spin_moments`: reusable
  QSK disorder sampling and observable helpers matching `2204.02923`.
- `optimize_product_spin`, `optimize_chart_b`, `optimize_thermal_chart_b`: `jit`/`vmap`-compatible
  Riemannian / Schur natural-gradient ground-state and finite-temperature solvers with
  monotone energy/free-energy step acceptance.
"""

from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..geometry import spin_cartan
from ..group import su2
from ..vqs._base import _EnergyState


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ChartBState(_EnergyState):
    r"""Pole-free Chart B pure spin-$1/2$ Cartan state $|\Psi\rangle = U(w)\, V(M)\, \bigotimes_n |\phi_n\rangle$.

    Parameters
    ----------
    phi : Array
        Shape `(N, 2)` complex unit spinors $|\phi_n\rangle = (\alpha_n, \beta_n)^{\mathsf{T}}$.
    w : Array
        Shape `(N, 2, 2)` complex outer $\mathrm{SU}(2)$ unitaries.
    M : Array
        Shape `(N, N)` real symmetric zero-diagonal pair phase matrix
        $V(M) = \exp\!\big(-\tfrac{i}{4} \sum_{p < q} M_{pq} \sigma_p^z \sigma_q^z\big)$.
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
        r"""Return lab-frame 1-body $\langle\sigma_i^a\rangle$ `(N, 3)` and 2-body $\langle\sigma_i^a \sigma_j^b\rangle$ `(N, N, 3, 3)`."""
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
        r"""Automatic `jax.value_and_grad` in Chart B intrinsic tangent coordinates $(\mathrm{d}u, \mathrm{d}\omega, \mathrm{d}M)$.

        Uses `_q_products` `custom_vjp` so peak storage stays $O(N^2)$ even at $N = 500$.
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
        r"""Map intrinsic Chart B velocity $(\mathrm{d}u, \mathrm{d}\omega, \mathrm{d}M)$ to PyTree leaf derivatives."""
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
    r"""Complete Fixed-Ancilla Thermal Chart B state $\rho = U(w)\, V(M)\, U(u)\, \rho_0(\boldsymbol{\lambda})\, U^\dagger$."""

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
        """Automatic `jax.value_and_grad` of $F = E - T S$ in Thermal Chart B tangent coordinates."""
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

    def retract_step(self, tangent: "ThermalChartBState", h) -> "ThermalChartBState":
        """Exact Lie-group step extraction from PyTree leaf tangent `(du, dlam, dw, dM)`."""
        N = self.lam.shape[0]
        sx, sy, sz = su2._paulis(self.u.dtype)
        gen_u = jnp.swapaxes(self.u.conj(), -1, -2) @ tangent.u
        dXt_x = (1j * jnp.einsum("nij,ji->n", gen_u, sx)).real
        dXt_y = (1j * jnp.einsum("nij,ji->n", gen_u, sy)).real
        dXs = (1j * jnp.einsum("nij,ji->n", gen_u, sz)).real
        omega_u = jnp.stack([dXt_x, dXt_y, dXs], axis=-1)

        gen_w = jnp.swapaxes(self.w.conj(), -1, -2) @ tangent.w
        dY_x = (1j * jnp.einsum("nij,ji->n", gen_w, sx)).real
        dY_y = (1j * jnp.einsum("nij,ji->n", gen_w, sy)).real
        omega_w = jnp.stack([dY_x, dY_y, jnp.zeros(N, dtype=dY_x.dtype)], axis=-1)

        u_new = self.u @ spin_cartan.exp_su2(h * omega_u)
        w_new = self.w @ spin_cartan.exp_su2(h * omega_w)
        lam_new = jnp.clip(self.lam + h * tangent.lam, -30.0, 30.0)
        M_raw = self.M + h * tangent.M
        M_new = jnp.where(jnp.eye(N, dtype=bool), 0.0, 0.5 * (M_raw + M_raw.T))
        return ThermalChartBState(u_new, lam_new, w_new, M_new, self.eps_v, self.lam_local)


class ProductSpinResult(NamedTuple):
    """Result of product coherent-state (CS) optimization on $(S^2)^N$."""

    phi: Array  # (N, 2) complex unit spinors
    energy: Array  # scalar variational energy
    grad_norm: Array  # scalar max Riemannian tangent gradient norm
    steps: Array  # int32 iterations executed
    converged: Array  # bool (grad_norm <= tol)


class ChartBResult(NamedTuple):
    """Result of pure Chart B (GCS) Schur natural-gradient optimization."""

    state: ChartBState
    energy: Array
    grad_norm: Array
    steps: Array
    converged: Array


class ThermalChartBResult(NamedTuple):
    """Result of Fixed-Ancilla Thermal Chart B free-energy optimization."""

    state: ThermalChartBState
    free_energy: Array
    grad_norm: Array
    steps: Array
    converged: Array


def sample_qsk_couplings(
    key: Array,
    N: int,
    *,
    J: float | Array = 1.0,
    h: float | Array = 0.0,
) -> tuple[Array, Array]:
    r"""Sample QSK disorder realization `(J_mat, h_z)` per `2204.02923` Eq. (1).

    Returns symmetric zero-diagonal `J_mat` of shape `(N, N)` with upper-triangular entries
    $J_{nm} \sim \mathcal{N}(0, J^2 / N)$ for $n < m$, and longitudinal fields
    $h_n \sim \mathcal{N}(0, h^2)$ of shape `(N,)`.
    """
    dtype = jnp.result_type(1.0)
    k_j, k_h = jax.random.split(key)
    scale_j = jnp.asarray(J, dtype=dtype) / jnp.sqrt(jnp.asarray(N, dtype=dtype))
    raw = jax.random.normal(k_j, (N, N), dtype=dtype) * scale_j
    triu = jnp.triu(raw, k=1)
    J_mat = triu + triu.T
    h_z = jax.random.normal(k_h, (N,), dtype=dtype) * jnp.asarray(h, dtype=dtype)
    return J_mat, h_z


def spin_glass_susceptibility(C_lab: Array, *, include_diagonal: bool = True) -> Array:
    r"""Spin-glass susceptibility $\chi_{\mathrm{sg}} = \frac{1}{N} \sum_{n,m} \langle\sigma_n^z \sigma_m^z\rangle^2$ (`2204.02923` Eq. 5).

    Accepts either lab-frame 2-body Pauli correlator `C_lab` of shape `(..., N, N, 3, 3)`
    (extracting the $zz$ component `[..., :, :, 2, 2]`) or a $zz$ matrix of shape `(..., N, N)`.
    When `include_diagonal=True` (default), includes $n = m$ where $\langle(\sigma_n^z)^2\rangle = 1$,
    so $\chi_{\mathrm{sg}}(g=0) = N$ and $\chi_{\mathrm{sg}}(g\to\infty) = 1$.
    """
    if C_lab.ndim >= 4 and C_lab.shape[-2:] == (3, 3):
        C_zz = C_lab[..., :, :, 2, 2]
    else:
        C_zz = C_lab
    N = C_zz.shape[-1]
    if not include_diagonal:
        eye = jnp.eye(N, dtype=bool)
        C_zz = jnp.where(eye, 0.0, C_zz)
    return jnp.sum(C_zz * C_zz, axis=(-2, -1)) / N


def spinors_to_bloch(phi: Array) -> Array:
    r"""Convert `(..., N, 2)` unit spinors $(\alpha, \beta)$ to `(..., N, 3)` unit Bloch vectors."""
    alpha, beta = phi[..., 0], phi[..., 1]
    s_plus = alpha.conj() * beta
    mx = 2.0 * s_plus.real
    my = 2.0 * s_plus.imag
    mz = (alpha.real**2 + alpha.imag**2) - (beta.real**2 + beta.imag**2)
    return jnp.stack([mx, my, mz], axis=-1)


def bloch_to_spinors(m: Array) -> Array:
    """Pole-free conversion from `(..., N, 3)` unit Bloch vectors to `(..., N, 2)` spinors."""
    cdtype = jnp.result_type(m, 1j)
    mx, my, mz = m[..., 0], m[..., 1], m[..., 2]
    upper = mz >= 0.0
    # Upper hemisphere (mz >= 0): alpha real >= 1/sqrt(2), beta = (mx + i my) / (2 alpha)
    a_up = jnp.sqrt(jnp.maximum(0.5 * (1.0 + mz), 0.5))
    b_up = (mx + 1j * my) / (2.0 * a_up)
    # Lower hemisphere (mz < 0): beta real >= 1/sqrt(2), alpha = (mx - i my) / (2 beta)
    b_dn = jnp.sqrt(jnp.maximum(0.5 * (1.0 - mz), 0.5))
    a_dn = (mx - 1j * my) / (2.0 * b_dn)
    alpha = jnp.where(upper, a_up.astype(cdtype), a_dn.astype(cdtype))
    beta = jnp.where(upper, b_up.astype(cdtype), b_dn.astype(cdtype))
    phi = jnp.stack([alpha, beta], axis=-1)
    return phi / jnp.linalg.norm(phi, axis=-1, keepdims=True)


def product_spin_moments(phi: Array) -> tuple[Array, Array]:
    """Exact lab-frame 1-body `m_lab` `(N, 3)` and 2-body `C_lab` `(N, N, 3, 3)` for product spinors."""
    m_lab = spinors_to_bloch(phi)
    N = m_lab.shape[0]
    C_lab = jnp.einsum("ia,jb->ijab", m_lab, m_lab)
    eye = jnp.eye(N, dtype=bool)
    eye3 = jnp.eye(3, dtype=m_lab.dtype)
    C_lab = jnp.where(eye[:, :, None, None], eye3[None, None, :, :], C_lab)
    return m_lab, C_lab


def optimize_product_spin(
    H,
    phi0: Array,
    *,
    max_steps: int = 400,
    tol: float = 1e-9,
    lr: float = 0.25,
) -> ProductSpinResult:
    """Fast $O(N^2)$-per-step Riemannian natural-GD solver for product CS states on $(S^2)^N$.

    Uses exact geodesic retraction on the Bloch sphere with adaptive energy-monotone
    step acceptance. Fully compatible with `jax.jit` and `jax.vmap`.
    """
    scale = 1.0 if H.pauli else 0.5
    h_eff = scale * H.h
    J_eff = (scale * scale) * H.J
    rdtype = h_eff.dtype

    m0 = spinors_to_bloch(phi0).astype(rdtype)
    m0 = m0 / jnp.linalg.norm(m0, axis=-1, keepdims=True)

    def field_and_energy(m):
        jm = jnp.einsum("ijab,jb->ia", J_eff, m)
        b = h_eff + jm
        E = -0.5 * jnp.sum((h_eff + b) * m)
        g_tan = b - jnp.sum(b * m, axis=-1, keepdims=True) * m
        gnorm = jnp.max(jnp.linalg.norm(g_tan, axis=-1))
        return E, g_tan, gnorm

    def retract_bloch(m, v):
        theta = jnp.linalg.norm(v, axis=-1, keepdims=True)
        small = theta < 1e-8
        safe_t = jnp.where(small, 1.0, theta)
        sinc = jnp.where(small, 1.0 - theta * theta / 6.0, jnp.sin(safe_t) / safe_t)
        m_new = jnp.cos(theta) * m + sinc * v
        return m_new / jnp.linalg.norm(m_new, axis=-1, keepdims=True)

    E0, g0, gn0 = field_and_energy(m0)

    def cond(carry):
        _, _, _, gn, step_lr, it = carry
        return (it < max_steps) & (gn > tol) & (step_lr > 1e-13)

    def body(carry):
        m, E, g_tan, gn, step_lr, it = carry
        dt_eff = jnp.minimum(step_lr, 1.0 / jnp.maximum(gn, 1e-12))
        m_try = retract_bloch(m, dt_eff * g_tan)
        E_try, g_try, gn_try = field_and_energy(m_try)
        accept = jnp.isfinite(E_try) & (E_try <= E)
        m_next = jnp.where(accept, m_try, m)
        E_next = jnp.where(accept, E_try, E)
        g_next = jnp.where(accept, g_try, g_tan)
        gn_next = jnp.where(accept, gn_try, gn)
        lr_grow = jnp.where(dt_eff >= step_lr - 1e-15, jnp.minimum(step_lr * 1.2, 8.0), step_lr)
        lr_next = jnp.where(accept, lr_grow, step_lr * 0.5)
        return (m_next, E_next, g_next, gn_next, lr_next, it + 1)

    init_carry = (
        m0,
        E0,
        g0,
        gn0,
        jnp.asarray(lr, dtype=rdtype),
        jnp.asarray(0, dtype=jnp.int32),
    )
    m_fin, E_fin, _, gn_fin, _, it_fin = jax.lax.while_loop(cond, body, init_carry)
    return ProductSpinResult(
        phi=bloch_to_spinors(m_fin),
        energy=E_fin,
        grad_norm=gn_fin,
        steps=it_fin,
        converged=gn_fin <= tol,
    )


def optimize_chart_b(
    H,
    state0: ChartBState,
    *,
    max_steps: int = 200,
    tol: float = 1e-7,
    dt: float = 0.25,
    eps_v: float = 1e-4,
    lam_local: float = 1e-4,
    adaptive: bool = True,
) -> ChartBResult:
    """Compiled Schur natural-gradient solver for pure Chart B (GCS) states.

    Uses `spin_cartan.solve_metric_schur` and `ChartBState.retract_step` inside a
    JIT/vmap-compatible loop with backtracking / energy-monotone step acceptance.
    """
    st0 = ChartBState(state0.phi, state0.w, state0.M, eps_v, lam_local)
    rdtype = st0.M.dtype

    def grad_norm_of(gu, gw, gM):
        return jnp.maximum(
            jnp.maximum(jnp.max(jnp.abs(gu)), jnp.max(jnp.abs(gw))),
            jnp.max(jnp.abs(gM)),
        )

    E0, gu0, gw0, gM0 = st0.energy_and_chart_b_grad(H)
    gn0 = grad_norm_of(gu0, gw0, gM0)

    def cond(carry):
        _, _, _, _, _, gn, cur_dt, it, alive = carry
        return alive & (it < max_steps) & (gn > tol) & (cur_dt > 1e-11)

    def body(carry):
        st, E, gu, gw, gM, gn, cur_dt, it, _ = carry
        du, dw, dM = spin_cartan.solve_metric_schur(
            st.phi,
            st.M,
            -gu,
            -gw,
            -gM,
            eps_v=eps_v,
            lam_local=lam_local,
        )
        tangent = st._chart_b_tangent_to_state(du, dw, dM)
        max_dir = jnp.maximum(
            jnp.maximum(jnp.max(jnp.abs(du)), jnp.max(jnp.abs(dw))),
            jnp.max(jnp.abs(dM)),
        )
        dt_cap = jnp.where(max_dir > 1e-12, 1.0 / max_dir, cur_dt)
        dt_start = jnp.minimum(cur_dt, dt_cap)

        slope = jnp.sum(gu * du) + jnp.sum(gw * dw) + 0.5 * jnp.sum(gM * dM)

        def accept_test(E_try, dt_try):
            armijo = jnp.where(
                -dt_try * slope > 1e-12 * (1.0 + jnp.abs(E)),
                E_try <= E + 1e-4 * dt_try * slope,
                E_try <= E,
            )
            return jnp.isfinite(E_try) & armijo

        # First trial
        tr0 = st.retract_step(tangent, dt_start)
        E_tr0 = tr0._spin_energy(H)
        ok0 = accept_test(E_tr0, dt_start)

        # Backtracking loop (runs 0 iterations when first trial succeeds)
        def bt_cond(bt_carry):
            _, _, _, ok, bt_i = bt_carry
            return (~ok) & (bt_i < 6)

        def bt_body(bt_carry):
            _, _, dt_try, _, bt_i = bt_carry
            dt_next = 0.5 * dt_try
            tr = st.retract_step(tangent, dt_next)
            E_tr = tr._spin_energy(H)
            return (tr, E_tr, dt_next, accept_test(E_tr, dt_next), bt_i + 1)

        tr_fin, E_tr_fin, dt_acc, ok_fin, bt_cnt = jax.lax.while_loop(
            bt_cond,
            bt_body,
            (tr0, E_tr0, dt_start, ok0, jnp.asarray(0, dtype=jnp.int32)),
        )

        # Only accept if energy did not increase (strictly monotone!)
        st_cand = jax.tree.map(lambda a, b: jnp.where(ok_fin, a, b), tr_fin, st)
        E_new, gu_new, gw_new, gM_new = st_cand.energy_and_chart_b_grad(H)
        gn_new = grad_norm_of(gu_new, gw_new, gM_new)

        if adaptive:
            # Grow dt gently if accepted on first try without trust-region cap
            uncapped = dt_start >= cur_dt - 1e-15
            dt_grown = jnp.where((bt_cnt == 0) & uncapped, jnp.minimum(cur_dt * 1.25, 2.0), dt_acc)
            next_dt = jnp.where(ok_fin, dt_grown, 0.25 * dt_acc)
        else:
            next_dt = jnp.where(ok_fin, jnp.asarray(dt, dtype=rdtype), 0.5 * dt_acc)

        st_out = jax.tree.map(lambda a, b: jnp.where(ok_fin, a, b), st_cand, st)
        E_out = jnp.where(ok_fin, E_new, E)
        gu_out = jnp.where(ok_fin, gu_new, gu)
        gw_out = jnp.where(ok_fin, gw_new, gw)
        gM_out = jnp.where(ok_fin, gM_new, gM)
        gn_out = jnp.where(ok_fin, gn_new, gn)
        return (st_out, E_out, gu_out, gw_out, gM_out, gn_out, next_dt, it + 1, ok_fin)

    init_carry = (
        st0,
        E0,
        gu0,
        gw0,
        gM0,
        gn0,
        jnp.asarray(dt, dtype=rdtype),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(True),
    )
    st_fin, E_fin, _, _, _, gn_fin, _, it_fin, _ = jax.lax.while_loop(
        cond, body, init_carry
    )
    return ChartBResult(
        state=st_fin,
        energy=E_fin,
        grad_norm=gn_fin,
        steps=it_fin,
        converged=gn_fin <= tol,
    )


def optimize_thermal_chart_b(
    H,
    state0: ThermalChartBState,
    T: float | Array,
    *,
    max_steps: int = 200,
    tol: float = 1e-7,
    dt: float = 0.25,
    eps_v: float = 1e-4,
    lam_local: float = 1e-4,
    adaptive: bool = True,
) -> ThermalChartBResult:
    """Compiled Schur natural-gradient free-energy solver for Fixed-Ancilla Thermal Chart B.

    Minimizes $F(T) = E - T S$ via `spin_cartan.solve_thermal_metric_schur` and
    `ThermalChartBState.retract_step` with backtracking / free-energy-monotone acceptance.
    """
    st0 = ThermalChartBState(state0.u, state0.lam, state0.w, state0.M, eps_v, lam_local)
    rdtype = st0.M.dtype
    T_arr = jnp.asarray(T, dtype=rdtype)

    def grad_norm_of(gl, gx, gy, gM):
        return jnp.maximum(
            jnp.maximum(jnp.max(jnp.abs(gl)), jnp.max(jnp.abs(gx))),
            jnp.maximum(jnp.max(jnp.abs(gy)), jnp.max(jnp.abs(gM))),
        )

    def eval_F(st):
        return st._spin_energy(H) - T_arr * st.entropy()

    F0, gl0, gx0, gy0, gM0 = st0.free_energy_and_grad(H, T_arr)
    gn0 = grad_norm_of(gl0, gx0, gy0, gM0)
    sx, sy, sz = su2._paulis(st0.u.dtype)

    def cond(carry):
        _, _, _, _, _, _, gn, cur_dt, it, alive = carry
        return alive & (it < max_steps) & (gn > tol) & (cur_dt > 1e-11)

    def body(carry):
        st, F, gl, gx, gy, gM, gn, cur_dt, it, _ = carry
        dlam, dXt, dXs, dY, dM = spin_cartan.solve_thermal_metric_schur(
            st.u,
            st.lam,
            st.M,
            gl,
            gx,
            gy,
            gM,
            eps_v=eps_v,
            lam_local=lam_local,
        )
        gen_u = -0.5j * (
            dXt[:, 0, None, None] * sx
            + dXt[:, 1, None, None] * sy
            + dXs[:, None, None] * sz
        )
        gen_w = -0.5j * (dY[:, 0, None, None] * sx + dY[:, 1, None, None] * sy)
        tangent = ThermalChartBState(
            st.u @ gen_u, dlam, st.w @ gen_w, dM, eps_v, lam_local
        )
        max_dir = jnp.maximum(
            jnp.maximum(jnp.max(jnp.abs(dlam)), jnp.max(jnp.abs(dXt))),
            jnp.maximum(
                jnp.maximum(jnp.max(jnp.abs(dXs)), jnp.max(jnp.abs(dY))),
                jnp.max(jnp.abs(dM)),
            ),
        )
        dt_cap = jnp.where(max_dir > 1e-12, 1.0 / max_dir, cur_dt)
        dt_start = jnp.minimum(cur_dt, dt_cap)

        slope = (
            jnp.sum(gl * dlam)
            + jnp.sum(gx * dXt)
            + jnp.sum(gy * dY)
            + 0.5 * jnp.sum(gM * dM)
        )

        def accept_test(F_try, dt_try):
            armijo = jnp.where(
                -dt_try * slope > 1e-12 * (1.0 + jnp.abs(F)),
                F_try <= F + 1e-4 * dt_try * slope,
                F_try <= F,
            )
            return jnp.isfinite(F_try) & armijo

        tr0 = st.retract_step(tangent, dt_start)
        F_tr0 = eval_F(tr0)
        ok0 = accept_test(F_tr0, dt_start)

        def bt_cond(bt_carry):
            _, _, _, ok, bt_i = bt_carry
            return (~ok) & (bt_i < 6)

        def bt_body(bt_carry):
            _, _, dt_try, _, bt_i = bt_carry
            dt_next = 0.5 * dt_try
            tr = st.retract_step(tangent, dt_next)
            F_tr = eval_F(tr)
            return (tr, F_tr, dt_next, accept_test(F_tr, dt_next), bt_i + 1)

        tr_fin, _, dt_acc, ok_fin, bt_cnt = jax.lax.while_loop(
            bt_cond,
            bt_body,
            (tr0, F_tr0, dt_start, ok0, jnp.asarray(0, dtype=jnp.int32)),
        )

        st_cand = jax.tree.map(lambda a, b: jnp.where(ok_fin, a, b), tr_fin, st)
        F_new, gl_new, gx_new, gy_new, gM_new = st_cand.free_energy_and_grad(H, T_arr)
        gn_new = grad_norm_of(gl_new, gx_new, gy_new, gM_new)

        if adaptive:
            uncapped = dt_start >= cur_dt - 1e-15
            dt_grown = jnp.where((bt_cnt == 0) & uncapped, jnp.minimum(cur_dt * 1.25, 2.0), dt_acc)
            next_dt = jnp.where(ok_fin, dt_grown, 0.25 * dt_acc)
        else:
            next_dt = jnp.where(ok_fin, jnp.asarray(dt, dtype=rdtype), 0.5 * dt_acc)

        st_out = jax.tree.map(lambda a, b: jnp.where(ok_fin, a, b), st_cand, st)
        F_out = jnp.where(ok_fin, F_new, F)
        gl_out = jnp.where(ok_fin, gl_new, gl)
        gx_out = jnp.where(ok_fin, gx_new, gx)
        gy_out = jnp.where(ok_fin, gy_new, gy)
        gM_out = jnp.where(ok_fin, gM_new, gM)
        gn_out = jnp.where(ok_fin, gn_new, gn)
        return (st_out, F_out, gl_out, gx_out, gy_out, gM_out, gn_out, next_dt, it + 1, ok_fin)

    init_carry = (
        st0,
        F0,
        gl0,
        gx0,
        gy0,
        gM0,
        gn0,
        jnp.asarray(dt, dtype=rdtype),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(True),
    )
    st_fin, F_fin, _, _, _, _, gn_fin, _, it_fin, _ = jax.lax.while_loop(
        cond, body, init_carry
    )
    return ThermalChartBResult(
        state=st_fin,
        free_energy=F_fin,
        grad_norm=gn_fin,
        steps=it_fin,
        converged=gn_fin <= tol,
    )
