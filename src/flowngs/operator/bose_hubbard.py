"""O(N) Bose–Hubbard Hamiltonian with analytic Wick fields for pure & thermal Gaussian states."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import bosons


def hopping_to_h0(t_mat: Array) -> Array:
    """Convert Hermitian N × N one-body matrix t_ij to real symmetric 2N × 2N quadrature h₀.

    In FlowNGS conventions (x = b + b†, p = i(b† − b), R = (x, p)):
        ∑_{ij} t_{ij} b_i† b_j = ¼ Rᵀ h₀ R − ½ tr(t)
    with h₀ = [[Re t, −Im t], [Im t, Re t]].
    """
    t_R = jnp.real(t_mat)
    t_I = jnp.imag(t_mat)
    return jnp.block([[t_R, -t_I], [t_I, t_R]])


def local_moments(Delta_R: Array, Gamma_b: Array) -> tuple[Array, Array, Array, Array]:
    """Return onsite Gaussian moments (|α_i|², n_i, Re κ_i, Im κ_i) in O(N).

    Here α_i = ⟨b_i⟩, n_i = ⟨b_i† b_i⟩, κ_i = ⟨b_i b_i⟩, valid for pure and thermal states.
    """
    N = Delta_R.shape[0] // 2
    dx, dp = Delta_R[:N], Delta_R[N:]
    gxx = jnp.diagonal(Gamma_b[:N, :N])
    gpp = jnp.diagonal(Gamma_b[N:, N:])
    gxp = 0.5 * (jnp.diagonal(Gamma_b[:N, N:]) + jnp.diagonal(Gamma_b[N:, :N]))
    alpha2 = 0.25 * (dx * dx + dp * dp)
    n_i = 0.25 * (dx * dx + dp * dp + gxx + gpp - 2.0)
    pr_i = 0.25 * (dx * dx - dp * dp + gxx - gpp)
    pi_i = 0.5 * (dx * dp + gxp)
    return alpha2, n_i, pr_i, pi_i


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BoseHubbard:
    """Bose–Hubbard Hamiltonian H = ∑_{ij} t_{ij} b_i† b_j + ½ ∑_i U_i b_i† b_i† b_i b_i.

    Works seamlessly with real-space `BosonGaussian` (pure or thermal) via O(N)
    quartic Wick contractions and AD-free analytic `fields(state)`!
    """

    t: Array  # (N, N) Hermitian hopping + diagonal (-mu) matrix
    U: Array  # scalar or (N,) onsite interaction
    sector = "boson"

    @classmethod
    def ring_1d(cls, N: int, J: float = 1.0, U: float = 1.0, mu: float = 0.0) -> "BoseHubbard":
        """Periodic 1D ring with ε_k = -2 J cos(2π k / N) - μ."""
        idx = jnp.arange(N)
        t_mat = jnp.zeros((N, N), dtype=jnp.float64)
        t_mat = t_mat.at[idx, idx].set(-mu)
        t_mat = t_mat.at[idx, (idx + 1) % N].add(-J)
        t_mat = t_mat.at[idx, (idx - 1) % N].add(-J)
        return cls(t_mat, jnp.full((N,), U, dtype=jnp.float64))

    def energy(self, state) -> Array:
        """Exact Gaussian expectation E = ⟨H⟩ in O(N²) (quadratic) + O(N) (quartic Wick)."""
        if getattr(state, "sector", None) == "bloch_boson":
            return state.energy(self)
        Delta_R, Gamma_b = state.Delta_R, state.Gamma_b
        h0 = hopping_to_h0(self.t)
        E_quad = 0.25 * (
            Delta_R @ h0 @ Delta_R + jnp.sum(h0 * Gamma_b)
        ) - 0.5 * jnp.trace(self.t).real
        alpha2, n_i, pr_i, pi_i = local_moments(Delta_R, Gamma_b)
        # Wick: ⟨b† b† b b⟩ = 2 n² + |κ|² − 2 |α|⁴
        q_i = 2.0 * n_i * n_i + pr_i * pr_i + pi_i * pi_i - 2.0 * alpha2 * alpha2
        E_int = 0.5 * jnp.sum(self.U * q_i)
        return (E_quad + E_int).real

    def fields(self, state) -> tuple[Array, Array]:
        """Exact AD-free analytic fields (h_Δ, h_b) = (2 ∂E/∂Δ_R, 4 sym ∂E/∂Γ_b)."""
        Delta_R, Gamma_b = state.Delta_R, state.Gamma_b
        N = self.t.shape[0]
        U_arr = jnp.broadcast_to(jnp.asarray(self.U), (N,))
        h0 = hopping_to_h0(self.t)
        dx, dp = Delta_R[:N], Delta_R[N:]
        alpha2, n_i, pr_i, pi_i = local_moments(Delta_R, Gamma_b)

        h_dx_int = U_arr * ((2.0 * n_i + pr_i - 2.0 * alpha2) * dx + pi_i * dp)
        h_dp_int = U_arr * ((2.0 * n_i - pr_i - 2.0 * alpha2) * dp + pi_i * dx)
        h_Delta = h0 @ Delta_R + jnp.concatenate([h_dx_int, h_dp_int])

        idx = jnp.arange(N)
        h_b = h0
        h_b = h_b.at[idx, idx].add(U_arr * (2.0 * n_i + pr_i))
        h_b = h_b.at[N + idx, N + idx].add(U_arr * (2.0 * n_i - pr_i))
        h_b = h_b.at[idx, N + idx].add(U_arr * pi_i)
        h_b = h_b.at[N + idx, idx].add(U_arr * pi_i)
        return h_Delta, h_b


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosePolaronRecoil:
    """Lee–Low–Pines bosonic impurity-frame Hamiltonian with quartic recoil (2108.03175, 2306.09075).

        H = ∑_k ω_k b_k† b_k + ∑_{k,q} V_{kq} b_k† b_q + ½ ∑_{k,q} W_{kq} b_k† b_q† b_q b_k

    Evaluates exact pure/thermal Gaussian expectations via polynomial (NaN-free at vacuum!)
    Wick contractions; works identically on `BosonGaussian` and `Coherent` states.
    """

    omega: Array  # (M,) bare mode energies (including 1-boson recoil k²/(2 m_imp))
    V: Array  # (M, M) Hermitian one-body scattering matrix
    W: Array  # (M, M) symmetric quartic recoil matrix (k · q) / m_imp
    sector = "boson"

    def energy(self, state) -> Array:
        """Exact Gaussian expectation ⟨H⟩ (smooth at vacuum Δ_R = 0, Γ_b = I for AD)."""
        M = self.omega.shape[0]
        Delta_R = state.Delta_R
        Gamma_b = getattr(state, "Gamma_b", jnp.eye(2 * M, dtype=Delta_R.dtype))
        H1 = jnp.diag(self.omega) + self.V
        h1 = hopping_to_h0(H1)
        E1 = 0.25 * (Delta_R @ h1 @ Delta_R + jnp.sum(h1 * Gamma_b)) - 0.5 * jnp.trace(H1).real

        dx, dp = Delta_R[:M], Delta_R[M:]
        alpha = 0.5 * (dx + 1j * dp)
        Gxx, Gpp = Gamma_b[:M, :M], Gamma_b[M:, M:]
        Gxp, Gpx = Gamma_b[:M, M:], Gamma_b[M:, :M]
        rho = 0.25 * (Gxx + Gpp + 1j * (Gxp - Gpx)) - 0.5 * jnp.eye(M, dtype=Gamma_b.dtype) + jnp.outer(jnp.conj(alpha), alpha)
        kap = 0.25 * (Gxx - Gpp + 1j * (Gxp + Gpx)) + jnp.outer(alpha, alpha)
        n_vec = jnp.real(jnp.diagonal(rho))
        a2 = alpha.real**2 + alpha.imag**2
        abs2_rho = rho.real**2 + rho.imag**2
        abs2_kap = kap.real**2 + kap.imag**2
        q_kq = jnp.outer(n_vec, n_vec) + abs2_rho + abs2_kap - 2.0 * jnp.outer(a2, a2)
        E2 = 0.5 * jnp.sum(self.W * q_kq)
        return jnp.real(E1 + E2)
