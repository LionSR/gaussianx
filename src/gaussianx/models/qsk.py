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
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .. import dynamics, minimizers
from ..geometry import spin_cartan
from ..geometry.krylov import lanczos_ground_state_restarted
from ..geometry.manifolds import retract_bloch
from ..group import su2
from ..vqs._base import _EnergyState


def _su2_tangent(w: Array, omega: Array) -> Array:
    r"""Map `(N, 2)` or `(N, 3)` Lie-algebra vector $\omega$ to tangent $w (-i/2\,\omega\cdot\sigma)$."""
    paulis = jnp.stack(su2._paulis(w.dtype), axis=0)[: omega.shape[-1]]
    gen = -0.5j * jnp.einsum("na,aij->nij", omega, paulis)
    return w @ gen


def _su2_omega(w: Array, dw: Array, *, components: int = 3) -> Array:
    r"""Extract `(N, components)` Lie-algebra vector $\omega$ from $w^\dagger \mathrm{d}w = -i/2\,\omega\cdot\sigma$."""
    paulis = jnp.stack(su2._paulis(w.dtype), axis=0)[:components]
    gen = jnp.swapaxes(w.conj(), -1, -2) @ dw
    return (1j * jnp.einsum("nij,aji->na", gen, paulis)).real


def _rotate_cartan_moments(c: Array, s_plus: Array, M: Array, w: Array) -> tuple[Array, Array]:
    m_vec, C, _, _, _, _, _ = spin_cartan.body_moments(c, s_plus, M)
    R = spin_cartan.su2_to_so3(w)
    m_lab = jnp.einsum("nab,nb->na", R, m_vec)
    C_lab = jnp.einsum("iac,ijcd,jbd->ijab", R, C, R)
    return m_lab, C_lab


def _spin_energy(state, H) -> Array:
    m_lab, C_lab = state.moments()
    scale = 1.0 if H.pauli else 0.5
    E1 = -scale * jnp.sum(H.h * m_lab)
    E2 = -0.5 * (scale * scale) * jnp.einsum("ijab,ijab->", H.J, C_lab)
    return (E1 + E2).real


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
        return _rotate_cartan_moments(c, s_plus, self.M, self.w)

    def _spin_energy(self, H) -> Array:
        return _spin_energy(self, H)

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
        return ChartBState(dphi, _su2_tangent(self.w, domega), dM, self.eps_v, self.lam_local)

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
        w_r = su2.retract_su2(self.w)
        M_r = 0.5 * (self.M + self.M.T)
        M_r = jnp.where(jnp.eye(self.phi.shape[0], dtype=bool), 0.0, M_r)
        return ChartBState(phi_r, w_r, M_r, self.eps_v, self.lam_local)

    def retract_step(self, tangent: "ChartBState", h) -> "ChartBState":
        """Exact Lie-group step extraction from PyTree leaf tangent `(dphi, dw, dM)`."""
        # Extract intrinsic (du, domega) from (dphi, dw):
        phi_perp = jnp.stack([-self.phi[:, 1].conj(), self.phi[:, 0].conj()], axis=-1)
        dz = 2.0 * jnp.sum(phi_perp.conj() * tangent.phi, axis=-1)
        du = jnp.stack([dz.real, dz.imag], axis=-1)
        domega = _su2_omega(self.w, tangent.w, components=2)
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
        return _rotate_cartan_moments(c, s_plus, self.M, self.w)

    def _spin_energy(self, H) -> Array:
        return _spin_energy(self, H)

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

    def _thermal_tangent_to_state(
        self, dlam: Array, dXt: Array, dXs: Array, dY: Array, dM: Array
    ) -> "ThermalChartBState":
        omega_u = jnp.concatenate([dXt, dXs[:, None]], axis=-1)
        return ThermalChartBState(
            _su2_tangent(self.u, omega_u),
            dlam,
            _su2_tangent(self.w, dY),
            dM,
            self.eps_v,
            self.lam_local,
        )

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
        return self._thermal_tangent_to_state(dlam, dXt, dXs, dY, dM)

    def retract(self) -> "ThermalChartBState":
        M_r = jnp.where(jnp.eye(self.lam.shape[0], dtype=bool), 0.0, 0.5 * (self.M + self.M.T))
        return ThermalChartBState(
            su2.retract_su2(self.u), self.lam, su2.retract_su2(self.w), M_r, self.eps_v, self.lam_local
        )

    def retract_step(self, tangent: "ThermalChartBState", h) -> "ThermalChartBState":
        """Exact Lie-group step extraction from PyTree leaf tangent `(du, dlam, dw, dM)`."""
        N = self.lam.shape[0]
        omega_u = _su2_omega(self.u, tangent.u, components=3)
        dY = _su2_omega(self.w, tangent.w, components=2)
        omega_w = jnp.concatenate([dY, jnp.zeros((N, 1), dtype=dY.dtype)], axis=-1)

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


class TransverseIsingExact(NamedTuple):
    """Matrix-free exact extremes of a transverse-field Ising Hamiltonian (`transverse_ising_exact`)."""

    E_min: Array  # ground-state energy
    E_max: Array  # highest energy
    chi_sg: Array  # spin-glass susceptibility of the ground state (diagonal included)
    M_x: Array  # total transverse magnetization sum_n <sigma_n^x> of the ground state
    psi: Array  # ground state, shape (2,) * N, axis n = spin n with sigma^z = (+1, -1)
    residual: Array  # ||H psi - E_min psi||


def transverse_ising_diagonal(J_mat: Array, h_z: Array) -> Array:
    r"""Diagonal $-\tfrac{1}{2}\sum_{i \ne j} J_{ij} z_i z_j - \sum_i h_i z_i$ as a `(2,) * N` tensor.

    Built spin by spin in $O(N\,2^N)$ without a `(2^N, N)` sign table.
    """
    N = J_mat.shape[0]
    z = jnp.array([1.0, -1.0], dtype=J_mat.dtype)
    diag = jnp.zeros((), dtype=J_mat.dtype)
    for k in range(N):
        # Field on spin k from spins j < k, broadcast over the first k axes.
        bias = h_z[k] + sum(
            (J_mat[k, j] * z).reshape((1,) * j + (2,) + (1,) * (k - 1 - j)) for j in range(k)
        )
        diag = diag[..., None] - z * bias[..., None]
    return diag


def _sum_sigma_x(v: Array) -> Array:
    r"""$\sum_n \sigma_n^x v$ for `v` of shape `(2,) * N`: one axis reversal per spin."""
    return sum(jnp.flip(v, axis=n) for n in range(v.ndim))


@partial(jax.jit, static_argnames=("m", "max_restarts"))
def transverse_ising_exact(
    J_mat: Array,
    h_z: Array,
    g: Array | float,
    *,
    m: int = 64,
    max_restarts: int = 60,
    tol: float = 1e-9,
) -> TransverseIsingExact:
    r"""Exact extremes of $H = -\tfrac{1}{2}\sum_{i \ne j} J_{ij}\sigma_i^z\sigma_j^z - g\sum_i \sigma_i^x - \sum_i h_i\sigma_i^z$.

    Restarted Lanczos (`geometry.krylov.lanczos_ground_state_restarted`) on a matrix-free
    $O(N\,2^N)$ matvec, so $N \approx 24$ fits in memory. For $g > 0$ both extremes are
    Perron–Frobenius states: the ground state starts from the uniform vector and the top
    state from its $\prod_n \sigma_n^z$ image, which keeps $h = 0$ runs inside the
    $\prod_n\sigma_n^x$ sector of each extreme. `tol` bounds the ground-state residual; the
    top state uses `sqrt(tol)` since only its energy enters.
    """
    N = J_mat.shape[0]
    diag = transverse_ising_diagonal(J_mat, h_z)

    def matvec(v):
        return diag * v - g * _sum_sigma_x(v)

    uniform = jnp.ones((2,) * N, dtype=diag.dtype)
    stagger = jnp.ones((), dtype=diag.dtype)
    for _ in range(N):
        stagger = stagger[..., None] * jnp.array([1.0, -1.0], dtype=diag.dtype)
    lanczos = partial(lanczos_ground_state_restarted, m=m, max_restarts=max_restarts)
    E_min, psi = lanczos(matvec, uniform, tol=tol)
    neg_E_max, _ = lanczos(lambda v: -matvec(v), stagger, tol=jnp.sqrt(tol))
    psi = psi / jnp.linalg.norm(psi)
    residual = jnp.linalg.norm(matvec(psi) - E_min * psi)

    p = psi * psi
    axes = tuple(range(N))
    z = jnp.array([1.0, -1.0], dtype=p.dtype)
    # <z_i z_j> from the two-spin marginals of the Born distribution; C is symmetric with unit
    # diagonal, so only the pairs i < j need a pass over p.
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    rows, cols = jnp.array([i for i, _ in pairs]), jnp.array([j for _, j in pairs])
    corr = jnp.stack(
        [jnp.einsum("ab,a,b->", jnp.sum(p, axis=tuple(a for a in axes if a not in pair)), z, z) for pair in pairs]
    )
    C_zz = jnp.eye(N, dtype=p.dtype).at[rows, cols].set(corr).at[cols, rows].set(corr)
    return TransverseIsingExact(
        E_min=E_min,
        E_max=-neg_E_max,
        chi_sg=spin_glass_susceptibility(C_zz),
        M_x=jnp.vdot(psi, _sum_sigma_x(psi)).real,
        psi=psi,
        residual=residual,
    )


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

    Uses exact geodesic retraction on the Bloch sphere via `minimizers.riemannian_armijo`
    with zero extra forward evaluations per step. Fully compatible with `jax.jit` and `jax.vmap`.
    """
    scale = 1.0 if H.pauli else 0.5
    h_eff = scale * H.h
    J_eff = (scale * scale) * H.J
    rdtype = h_eff.dtype
    zero_r = jnp.asarray(0.0, dtype=rdtype)

    m0 = spinors_to_bloch(phi0).astype(rdtype)
    m0 = m0 / jnp.linalg.norm(m0, axis=-1, keepdims=True)

    def obj_and_grad(m):
        jm = jnp.einsum("ijab,jb->ia", J_eff, m)
        b = h_eff + jm
        E = -0.5 * jnp.sum((h_eff + b) * m)
        g_tan = b - jnp.sum(b * m, axis=-1, keepdims=True) * m
        return E, g_tan

    def grad_norm_of(g_tan):
        return jnp.max(jnp.linalg.norm(g_tan, axis=-1))

    def step_dir(_m, g_tan):
        return g_tan, grad_norm_of(g_tan), zero_r

    sol = minimizers.riemannian_armijo(
        obj_and_grad,
        step_dir,
        retract_bloch,
        m0,
        grad_norm_fn=grad_norm_of,
        tol=tol,
        max_steps=max_steps,
        dt=lr,
        dt_max=8.0,
        dt_min=1e-13,
        dt_grow=1.2,
        dt_shrink=0.5,
        c1=0.0,
        max_backtracks=0,
        adaptive=True,
    )
    return ProductSpinResult(
        phi=bloch_to_spinors(sol.x),
        energy=sol.value,
        grad_norm=sol.gradient,
        steps=sol.steps,
        converged=sol.converged,
    )


def _natural_gradient_armijo(
    st0,
    eval_obj_fn,
    obj_and_grad_fn,
    step_dir_fn,
    grad_norm_fn,
    *,
    max_steps: int,
    tol: float,
    dt: float,
    adaptive: bool,
):
    r"""Shared JIT/vmap-compatible natural-gradient Armijo solver delegating to `minimizers.riemannian_armijo`."""
    sol = minimizers.riemannian_armijo(
        obj_and_grad_fn,
        step_dir_fn,
        lambda st, tangent, step: st.retract_step(tangent, step),
        st0,
        eval_obj_fn=eval_obj_fn,
        grad_norm_fn=grad_norm_fn,
        tol=tol,
        max_steps=max_steps,
        dt=dt,
        dt_max=2.0,
        dt_min=1e-11,
        dt_grow=1.25,
        dt_shrink=0.5,
        c1=1e-4,
        max_backtracks=6,
        adaptive=adaptive,
    )
    return sol.x, sol.value, sol.gradient, sol.steps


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

    def obj_and_grad(st):
        E, gu, gw, gM = st.energy_and_chart_b_grad(H)
        return E, (gu, gw, gM)

    def step_dir(st, grads):
        gu, gw, gM = grads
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
        max_dir = dynamics.max_abs((du, dw, dM))
        slope = jnp.sum(gu * du) + jnp.sum(gw * dw) + 0.5 * jnp.sum(gM * dM)
        return tangent, max_dir, slope

    st_fin, E_fin, gn_fin, it_fin = _natural_gradient_armijo(
        st0,
        lambda st: st._spin_energy(H),
        obj_and_grad,
        step_dir,
        dynamics.max_abs,
        max_steps=max_steps,
        tol=tol,
        dt=dt,
        adaptive=adaptive,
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
    T_arr = jnp.asarray(T, dtype=st0.M.dtype)

    def eval_F(st):
        return st._spin_energy(H) - T_arr * st.entropy()

    def obj_and_grad(st):
        F, gl, gx, gy, gM = st.free_energy_and_grad(H, T_arr)
        return F, (gl, gx, gy, gM)

    def step_dir(st, grads):
        gl, gx, gy, gM = grads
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
        tangent = st._thermal_tangent_to_state(dlam, dXt, dXs, dY, dM)
        max_dir = dynamics.max_abs((dlam, dXt, dXs, dY, dM))
        slope = (
            jnp.sum(gl * dlam)
            + jnp.sum(gx * dXt)
            + jnp.sum(gy * dY)
            + 0.5 * jnp.sum(gM * dM)
        )
        return tangent, max_dir, slope

    st_fin, F_fin, gn_fin, it_fin = _natural_gradient_armijo(
        st0,
        eval_F,
        obj_and_grad,
        step_dir,
        dynamics.max_abs,
        max_steps=max_steps,
        tol=tol,
        dt=dt,
        adaptive=adaptive,
    )
    return ThermalChartBResult(
        state=st_fin,
        free_energy=F_fin,
        grad_norm=gn_fin,
        steps=it_fin,
        converged=gn_fin <= tol,
    )
