r"""Generalized coherent states for the quantum Sherrington–Kirkpatrick model (`2204.02923`).

`ChartBState` is a product state of spins dressed by phases on every pair, in a chart without
poles, and `ThermalChartBState` its extension to finite temperature with a fixed ancilla. A
natural-gradient step takes $O(N^3)$ time and $O(N^2)$ memory. The solvers minimize the energy or
the free energy of these states and of plain product states, and work under `jax.jit` and
`jax.vmap`. The other functions draw the random couplings and evaluate the spin-glass
susceptibility.
"""

from copy import replace
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.scipy.special import entr

from .. import dynamics, minimizers, solvers
from ..geometry import spin_cartan
from ..geometry.manifolds import retract_bloch, retract_su2
from ..group import su2
from ..results import SolveResult
from ..vqs import EnergyState, PureState


def _pair_matrix(M: Array) -> Array:
    """Symmetric part of `M` with a zero diagonal."""
    return jnp.where(jnp.eye(M.shape[-1], dtype=bool), 0.0, 0.5 * (M + M.T))


def _rotate_cartan_moments(c: Array, s_plus: Array, M: Array, w: Array) -> tuple[Array, Array]:
    m_vec, C, _, _, _, _, _ = spin_cartan.body_moments(c, s_plus, M)
    R = su2.su2_to_so3(w)
    m_lab = jnp.einsum("nab,nb->na", R, m_vec)
    C_lab = jnp.einsum("iac,ijcd,jbd->ijab", R, C, R)
    return m_lab, C_lab


class _SpinState(EnergyState):
    """Energy of a spin state from its one- and two-body moments."""

    __slots__ = ()
    sector = "spin"
    needs_retraction = True

    def _spin_energy(self, H) -> Array:
        m_lab, C_lab = self.moments()
        scale = 1.0 if H.pauli else 0.5
        E1 = -scale * jnp.sum(H.h * m_lab)
        E2 = -0.5 * (scale * scale) * jnp.einsum("ijab,ijab->", H.J, C_lab)
        return (E1 + E2).real


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ChartBState(_SpinState, PureState):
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

    @classmethod
    def from_product(cls, phi: Array, M: Array) -> "ChartBState":
        r"""Product state of the lab-frame spinors `phi`, dressed by pair phases along $(\hat z - \hat y)/\sqrt 2$.

        For spins in the $xz$ plane the energy of an Ising model in a transverse field is
        stationary at $M = 0$ in phases along $z$, so a minimization that starts there stays on
        product states. The turned axis avoids this saddle. With spins along $x$, $M = J / g$ is
        first-order perturbation theory in the couplings $J$ at the transverse field $g$.
        """
        w = jnp.broadcast_to(spin_cartan.exp_su2(jnp.array([0.25 * jnp.pi, 0.0, 0.0])), (*phi.shape, 2))
        return cls(jnp.einsum("nji,nj->ni", w.conj(), phi), w, M)

    def entropy(self):
        return jnp.zeros((), dtype=self.M.dtype)

    def moments(self) -> tuple[Array, Array]:
        r"""Return lab-frame 1-body $\langle\sigma_i^a\rangle$ `(N, 3)` and 2-body $\langle\sigma_i^a \sigma_j^b\rangle$ `(N, N, 3, 3)`."""
        alpha, beta = self.phi[:, 0], self.phi[:, 1]
        c = (alpha.real**2 + alpha.imag**2) - (beta.real**2 + beta.imag**2)
        s_plus = alpha.conj() * beta
        return _rotate_cartan_moments(c, s_plus, self.M, self.w)

    def energy_and_chart_b_grad(self, H) -> tuple[Array, Array, Array, Array]:
        r"""Automatic `jax.value_and_grad` in Chart B intrinsic tangent coordinates $(\mathrm{d}u, \mathrm{d}\omega, \mathrm{d}M)$.

        Uses `_q_products` `custom_vjp` so peak storage stays $O(N^2)$ even at $N = 500$.
        """
        N = self.phi.shape[0]
        zero_u = jnp.zeros((N, 2), dtype=self.M.dtype)
        zero_w = jnp.zeros((N, 2), dtype=self.M.dtype)
        zero_M = jnp.zeros_like(self.M)

        def loss(du, domega, dM):
            shifted = replace(
                self,
                phi=self.phi + self._spinor_tangent(du),
                w=self.w @ spin_cartan.exp_su2(domega),
                M=self.M + 0.5 * (dM + dM.T),
            )
            return shifted._spin_energy(H)

        E, (g_u, g_omega, g_M_raw) = jax.value_and_grad(loss, argnums=(0, 1, 2))(
            zero_u, zero_w, zero_M
        )
        # Note: in M_p = M + 0.5(dM + dM^T), varying independent pair M_{pq} (p<q) shifts both
        # (p,q) and (q,p) by dM_{pq}, so dE/dM_{pq} = g_M_raw[p,q] + g_M_raw[q,p] = 2 * sym(g_M_raw)
        return E, g_u, g_omega, 2.0 * _pair_matrix(g_M_raw)

    def _spinor_tangent(self, du: Array) -> Array:
        r"""Derivative $\frac{1}{2} (\mathrm{d}u_x + i\, \mathrm{d}u_y) |\phi^\perp\rangle$ of the spinors."""
        dz = du[:, 0] + 1j * du[:, 1]
        return 0.5 * dz[:, None] * spin_cartan.orthogonal_spinors(self.phi)

    def _chart_b_tangent_to_state(self, du: Array, domega: Array, dM: Array) -> "ChartBState":
        r"""Map intrinsic Chart B velocity $(\mathrm{d}u, \mathrm{d}\omega, \mathrm{d}M)$ to PyTree leaf derivatives."""
        return replace(
            self, phi=self._spinor_tangent(du), w=su2.su2_tangent(self.w, domega), M=dM
        )

    def imaginary_time_rhs(self, H, T=None) -> "ChartBState":
        _, g_u, g_omega, g_M = self.energy_and_chart_b_grad(H)
        velocity = spin_cartan.solve_metric_schur(
            self.phi, self.M, -g_u, -g_omega, -g_M, eps_v=self.eps_v, lam_local=self.lam_local
        )
        return self._chart_b_tangent_to_state(*velocity)

    def real_time_rhs(self, H) -> "ChartBState":
        _, g_u, g_omega, g_M = self.energy_and_chart_b_grad(H)
        du, domega, dM = spin_cartan.solve_presymplectic_cubic(
            self.phi, self.M, g_u, g_omega, g_M
        )
        return self._chart_b_tangent_to_state(du, domega, dM)

    def retract(self) -> "ChartBState":
        phi = self.phi / jnp.linalg.norm(self.phi, axis=-1, keepdims=True)
        return replace(self, phi=phi, w=retract_su2(self.w), M=_pair_matrix(self.M))

    def retract_step(self, tangent: "ChartBState", h) -> "ChartBState":
        """Exact Lie-group step extraction from PyTree leaf tangent `(dphi, dw, dM)`."""
        # Extract intrinsic (du, domega) from (dphi, dw):
        phi_perp = spin_cartan.orthogonal_spinors(self.phi)
        dz = 2.0 * jnp.sum(phi_perp.conj() * tangent.phi, axis=-1)
        du = jnp.stack([dz.real, dz.imag], axis=-1)
        domega = su2.su2_omega(self.w, tangent.w, components=2)
        phi, w, M = spin_cartan.retract_chart_b(
            self.phi, self.w, self.M, du, domega, tangent.M, h
        )
        return replace(self, phi=phi, w=w, M=M)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ThermalChartBState(_SpinState):
    r"""Complete Fixed-Ancilla Thermal Chart B state $\rho = U(w)\, V(M)\, U(u)\, \rho_0(\boldsymbol{\lambda})\, U^\dagger$."""

    u: Array  # (N, 2, 2) inner SU(2)
    lam: Array  # (N,) real Cartan–Gibbs fields: ρ₀ ∝ exp(λ S_z) = exp(λ σ_z / 2)
    w: Array  # (N, 2, 2) outer SU(2)
    M: Array  # (N, N) real symmetric zero-diagonal pair phases
    eps_v: float = field(default=0.0, metadata={"static": True})
    lam_local: float = field(default=0.0, metadata={"static": True})

    @classmethod
    def from_product(cls, r: Array, M: Array) -> "ThermalChartBState":
        """Mixed product state of the lab-frame Bloch vectors `r` `(N, 3)`, dressed as in `ChartBState.from_product`."""
        length = jnp.linalg.norm(r, axis=-1, keepdims=True)
        direction = jnp.where(length > 0, r / jnp.where(length > 0, length, 1.0), jnp.array([0.0, 0.0, 1.0]))
        pure = ChartBState.from_product(bloch_to_spinors(direction), M)
        u = jnp.stack([pure.phi, spin_cartan.orthogonal_spinors(pure.phi)], axis=-1)
        lam = 2.0 * jnp.arctanh(jnp.minimum(length[:, 0], 1.0))
        return cls(u, jnp.minimum(lam, 30.0), pure.w, M)

    def is_pure(self):
        return jnp.asarray(False)

    def is_mixed_interior(self):
        return jnp.all(jnp.isfinite(self.lam))

    def entropy(self) -> Array:
        return su2.su2_entropy(0.5, self.lam)

    def moments(self) -> tuple[Array, Array]:
        r_mag = jnp.tanh(0.5 * self.lam)
        R_u = su2.su2_to_so3(self.u)
        r_vec = r_mag[:, None] * R_u[:, :, 2]
        c = r_vec[:, 2]
        s_plus = 0.5 * (r_vec[:, 0] + 1j * r_vec[:, 1])
        return _rotate_cartan_moments(c, s_plus, self.M, self.w)

    def free_energy_and_grad(self, H, T: float | Array = 0.0):
        """Automatic `jax.value_and_grad` of $F = E - T S$ in Thermal Chart B tangent coordinates."""
        N = self.lam.shape[0]
        z_lam = jnp.zeros(N, dtype=self.lam.dtype)
        z_Xt = jnp.zeros((N, 2), dtype=self.lam.dtype)
        z_Y = jnp.zeros((N, 2), dtype=self.lam.dtype)
        z_M = jnp.zeros_like(self.M)

        def loss(dlam, dXt, dY, dM):
            shifted = replace(
                self,
                u=self.u @ spin_cartan.exp_su2(dXt),
                lam=self.lam + dlam,
                w=self.w @ spin_cartan.exp_su2(dY),
                M=self.M + 0.5 * (dM + dM.T),
            )
            return shifted._spin_energy(H) - T * shifted.entropy()

        F_val, (g_lam, g_Xt, g_Y, g_M_raw) = jax.value_and_grad(
            loss, argnums=(0, 1, 2, 3)
        )(z_lam, z_Xt, z_Y, z_M)
        return F_val, g_lam, g_Xt, g_Y, 2.0 * _pair_matrix(g_M_raw)

    def imaginary_time_rhs(self, H, T=None) -> "ThermalChartBState":
        _, *grads = self.free_energy_and_grad(H, 0.0 if T is None else T)
        dlam, dXt, dXs, dY, dM = spin_cartan.solve_thermal_metric_schur(
            self.u, self.lam, self.M, *grads, eps_v=self.eps_v, lam_local=self.lam_local
        )
        return replace(
            self,
            u=su2.su2_tangent(self.u, jnp.concatenate([dXt, dXs[:, None]], axis=-1)),
            lam=dlam,
            w=su2.su2_tangent(self.w, dY),
            M=dM,
        )

    def retract(self) -> "ThermalChartBState":
        return replace(
            self, u=retract_su2(self.u), w=retract_su2(self.w), M=_pair_matrix(self.M)
        )

    def retract_step(self, tangent: "ThermalChartBState", h) -> "ThermalChartBState":
        """Exact Lie-group step extraction from PyTree leaf tangent `(du, dlam, dw, dM)`."""
        omega_u = su2.su2_omega(self.u, tangent.u, components=3)
        omega_w = su2.su2_omega(self.w, tangent.w, components=2)
        return replace(
            self,
            u=self.u @ spin_cartan.exp_su2(h * omega_u),
            lam=jnp.clip(self.lam + h * tangent.lam, -30.0, 30.0),
            w=self.w @ spin_cartan.exp_su2(h * omega_w),
            M=_pair_matrix(self.M + h * tangent.M),
        )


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


def spin_glass_susceptibility(C_lab: Array) -> Array:
    r"""Spin-glass susceptibility $\chi_{\mathrm{sg}} = \frac{1}{N} \sum_{n,m} \langle\sigma_n^z \sigma_m^z\rangle^2$ (`2204.02923` Eq. 5).

    `C_lab` holds the correlations of all Pauli matrices, of shape `(..., N, N, 3, 3)`, or only the
    $zz$ matrix `(..., N, N)`. The terms with $n = m$ equal one, so $\chi_{\mathrm{sg}}$ is $N$
    without a transverse field and tends to 1 in a strong one.
    """
    C_zz = C_lab[..., 2, 2] if C_lab.ndim >= 4 and C_lab.shape[-2:] == (3, 3) else C_lab
    return jnp.sum(C_zz * C_zz, axis=(-2, -1)) / C_zz.shape[-1]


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


@jax.jit
def optimize_product_spin(
    H,
    phi0: Array,
    *,
    max_steps: int = 400,
    tol: float = 1e-9,
    lr: float = 0.25,
) -> SolveResult:
    r"""Minimize the product-state energy on $(S^2)^N$ in $O(N^2)$ work per trial.

    Returns a `SolveResult` whose `value` holds the `(N, 2)` unit spinors, `objective` the
    energy and `residual` the largest Riemannian tangent-gradient norm.

    Uses exact geodesic retraction on the Bloch sphere via `minimizers.riemannian_armijo`
    with zero extra forward evaluations per step. Fully compatible with `jax.jit` and `jax.vmap`.
    """
    scale = 1.0 if H.pauli else 0.5
    h_eff = scale * H.h
    J_eff = (scale * scale) * H.J
    rdtype = h_eff.dtype

    m0 = spinors_to_bloch(phi0).astype(rdtype)
    m0 = m0 / jnp.linalg.norm(m0, axis=-1, keepdims=True)

    def obj_and_grad(m):
        jm = jnp.einsum("ijab,jb->ia", J_eff, m)
        b = h_eff + jm
        E = -0.5 * jnp.sum((h_eff + b) * m)
        return E, jnp.sum(b * m, axis=-1, keepdims=True) * m - b

    def largest(grad):
        return jnp.max(jnp.linalg.norm(grad, axis=-1))

    sol = minimizers.riemannian_armijo(
        obj_and_grad,
        lambda _, grad: (-grad, largest(grad)),
        retract_bloch,
        m0,
        grad_norm_fn=largest,
        tol=tol,
        max_steps=max_steps,
        dt=lr,
        dt_max=8.0,
        dt_min=1e-13,
        dt_grow=1.2,
        dt_shrink=0.5,
        max_backtracks=0,
        adaptive=True,
    )
    return replace(sol, value=bloch_to_spinors(sol.value))


@jax.jit
def optimize_thermal_product_spin(
    H, r0: Array, T: float | Array, *, mixing: float = 0.4, max_steps: int = 20000, tol: float = 1e-10
) -> SolveResult:
    r"""Weiss mean field: a stationary product state $\rho = \bigotimes_i \frac12 (1 + \mathbf{r}_i \cdot \boldsymbol{\sigma}_i)$ at $T > 0$.

    Damped iteration of $\mathbf{r}_i = \tanh(|\mathbf{b}_i| / T)\, \mathbf{b}_i / |\mathbf{b}_i|$ in the local
    field $\mathbf{b}_i = \mathbf{h}_i + \sum_j J_{ij} \mathbf{r}_j$, from the Bloch vectors `r0` of shape
    `(N, 3)`. Returns a `SolveResult` whose `value` holds the Bloch vectors, `objective` the
    free energy $F = E - T S$ and `aux` the entropy $S$.

    A start on a paramagnet stays there even where it is unstable, so compare the free
    energies of several starts.
    """
    scale = 1.0 if H.pauli else 0.5
    h, J = scale * H.h, scale * scale * H.J

    def field(r):
        return h + jnp.einsum("ijab,jb->ia", J, r)

    def polarize(r):
        b = field(r)
        b2 = jnp.sum(b * b, axis=-1, keepdims=True)
        norm = jnp.sqrt(jnp.where(b2 > 0.0, b2, 1.0))
        return jnp.where(b2 > 0.0, jnp.tanh(norm / T) / norm, 1.0 / T) * b

    sol = solvers.fixed_point(polarize, r0, mixing=mixing, tol=tol, max_steps=max_steps)
    r = sol.value
    energy = -0.5 * jnp.sum((h + field(r)) * r)
    length = jnp.minimum(jnp.linalg.norm(r, axis=-1), 1.0)
    entropy = jnp.sum(entr(0.5 * (1.0 + length)) + entr(0.5 * (1.0 - length)))
    return replace(sol, objective=energy - T * entropy, aux=entropy)


@jax.jit(static_argnames=("adaptive", "eps_v", "lam_local"))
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
) -> SolveResult:
    r"""Minimize the energy of a pure Chart B state along its natural gradient.

    `eps_v` and `lam_local` regularize the metric as in `spin_cartan.solve_metric_schur`. The solve
    has converged when no component of the gradient exceeds `tol`. Returns a `SolveResult` with the
    `ChartBState` in `value` and the energy in `objective`.
    """

    def energy_and_grads(state):
        energy, *grads = state.energy_and_chart_b_grad(H)
        return energy, grads

    def direction(state, grads):
        g_u, g_omega, g_M = grads
        velocity = spin_cartan.solve_metric_schur(
            state.phi, state.M, -g_u, -g_omega, -g_M, eps_v=eps_v, lam_local=lam_local
        )
        return velocity, dynamics.max_abs(velocity)

    def slope(velocity, grads):
        u, omega, M = map(jnp.vdot, velocity, grads)
        return u + omega + 0.5 * M  # both triangles of M hold every pair

    def move(state, velocity, t):
        phi, w, M = spin_cartan.retract_chart_b(state.phi, state.w, state.M, *velocity, t)
        return replace(state, phi=phi, w=w, M=M)

    return minimizers.riemannian_armijo(
        energy_and_grads,
        direction,
        move,
        state0,
        slope_fn=slope,
        max_steps=max_steps,
        tol=tol,
        dt=dt,
        adaptive=adaptive,
    )


@jax.jit(static_argnames=("eps_v", "lam_local"))
def optimize_thermal_chart_b(
    H,
    state0: ThermalChartBState,
    T: float | Array,
    *,
    max_steps: int = 2000,
    tol: float = 1e-6,
    eps_v: float = 1e-4,
    lam_local: float = 1e-4,
) -> SolveResult:
    r"""Minimize the free energy $F = E - T S$ of a thermal Chart B state.

    The steps follow `minimizers.metric_bfgs_direction` with the metric of the purified state, which
    `eps_v` and `lam_local` regularize. In this metric a spin without polarization is as hard to turn
    as any other, although the turn does not change its density matrix, so the natural gradient alone
    stalls where a $\lambda_n$ vanishes. The variables of the inner spins are therefore the vectors
    $\lambda_n \hat n$, which are regular there, and a further term of the inverse metric lowers the
    weight of a turn, for a single spin from $1/2$ to $r_n^2 / 2$ with $r_n = \tanh(\lambda_n / 2)$, as
    for density matrices.

    The solve has converged when no derivative with respect to these vectors, the outer rotations and
    the entries of $M$ exceeds `tol`. Returns a `SolveResult` with the `ThermalChartBState` in `value`
    and $F$ in `objective`.
    """
    angles = jnp.zeros((*state0.lam.shape, 2), state0.lam.dtype)
    zero, unravel = ravel_pytree((angles, jnp.zeros_like(state0.lam), angles, jnp.zeros_like(state0.M)))

    def free_energy_and_grad(iterate):
        state = iterate[0]
        F, g_lam, g_Xt, g_Y, g_M = state.free_energy_and_grad(H, T)
        return F, ravel_pytree((g_Xt / state.lam[:, None], g_lam, g_Y, 0.5 * g_M))[0]

    def direction(iterate, grad):
        state, step, last_grad = iterate
        lam = state.lam[:, None]

        def inverse_metric(covector):
            g_turn, g_lam, g_Y, g_M = unravel(covector)
            dlam, dXt, _, dY, dM = spin_cartan.solve_thermal_metric_schur(
                state.u, state.lam, state.M, -g_lam, -lam * g_turn, -g_Y, -2.0 * g_M, eps_v=eps_v, lam_local=lam_local
            )
            turn = lam * dXt + 2.0 * (lam / jnp.sinh(0.5 * lam)) ** 2 * g_turn
            return ravel_pytree((turn, dlam, dY, dM))[0]

        v = minimizers.metric_bfgs_direction(inverse_metric, grad, step, grad - last_grad)
        turn, _, dY, dM = unravel(v)
        # The first trial step is limited by the turns of the Bloch vectors, of length tanh(lam / 2), and by the angles.
        return (v, grad), dynamics.max_abs((jnp.tanh(0.5 * lam) / lam * turn, dY, dM))

    def move(iterate, tangent, t):
        state, (v, grad) = iterate[0], tangent
        turn, dlam, dY, dM = unravel(t * v)
        # The changed vector has the component `along` in the old direction and the length of `turn` across it.
        along, across = state.lam + dlam, jnp.hypot(turn[:, 0], turn[:, 1])
        axis = jnp.where(across[:, None] > 0, turn / jnp.where(across > 0, across, 1.0)[:, None], jnp.array([1.0, 0.0]))
        moved = replace(
            state,
            u=state.u @ spin_cartan.exp_su2(jnp.arctan2(across, along)[:, None] * axis),
            lam=jnp.clip(jnp.hypot(across, along), 1.0e-12, 30.0),
            w=state.w @ spin_cartan.exp_su2(dY),
            M=state.M + dM,
        )
        return moved, t * v, grad

    # A move by zero makes every length positive, also that of a spin without polarization.
    start = move((state0, zero, zero), (zero, zero), 1.0)
    sol = minimizers.riemannian_armijo(
        free_energy_and_grad,
        direction,
        move,
        start,
        slope_fn=lambda tangent, grad: grad @ tangent[0],
        max_steps=max_steps,
        tol=tol,
        dt=1.0,
        adaptive=False,
        max_backtracks=20,
    )
    return replace(sol, value=sol.value[0])
