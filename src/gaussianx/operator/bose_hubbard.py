r"""$\mathcal{O}(N)$ Bose–Hubbard Hamiltonian with analytic Wick fields for pure and thermal Gaussian states."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import bosons
from ..lattice import PeriodicLattice
from ..vqs import BosonKet
from .terms import (
    OperatorSum,
    OperatorWord,
    boson_density_density_word,
    boson_quadratic_word,
)


def hopping_to_h0(t_mat: Array) -> Array:
    r"""Convert Hermitian $N \times N$ one-body matrix $t_{ij}$ to real symmetric $2N \times 2N$ quadrature $h_0$.

    In gaussianx conventions ($x = b + b^\dagger$, $p = i(b^\dagger - b)$, $R = (x, p)^T$),

    $$
    \sum_{ij} t_{ij}\, b_i^\dagger b_j = \tfrac{1}{4} R^T h_0 R - \tfrac{1}{2} \mathrm{tr}(t),
    \qquad
    h_0 = \begin{pmatrix} \mathrm{Re}\, t & -\mathrm{Im}\, t \\ \mathrm{Im}\, t & \mathrm{Re}\, t \end{pmatrix}.
    $$
    """
    t_R = jnp.real(t_mat)
    t_I = jnp.imag(t_mat)
    return jnp.block([[t_R, -t_I], [t_I, t_R]])


def local_moments(Delta_R: Array, Gamma_b: Array) -> tuple[Array, Array, Array, Array]:
    r"""Return onsite Gaussian moments $(|\alpha_i|^2, n_i, \mathrm{Re}\,\kappa_i, \mathrm{Im}\,\kappa_i)$ in $\mathcal{O}(N)$.

    Here $\alpha_i = \langle b_i \rangle$, $n_i = \langle b_i^\dagger b_i \rangle$, and
    $\kappa_i = \langle b_i b_i \rangle$, valid for both pure and thermal states.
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
    r"""Bose–Hubbard Hamiltonian with $\mathcal{O}(N)$ quartic Wick contractions.

    $$
    H = \sum_{ij} t_{ij}\, b_i^\dagger b_j + \tfrac{1}{2} \sum_i U_i\, b_i^\dagger b_i^\dagger b_i b_i.
    $$

    Works with real-space `BosonGaussian` (pure or thermal) via $\mathcal{O}(N)$
    quartic Wick contractions and AD-free analytic `fields(state)`.
    """

    t: Array  # (N, N) Hermitian hopping + diagonal (-mu) matrix
    U: Array  # scalar or (N,) onsite interaction
    sector = "boson"

    @classmethod
    def ring_1d(cls, N: int, J: float = 1.0, U: float = 1.0, mu: float = 0.0) -> "BoseHubbard":
        r"""Periodic 1D ring with dispersion $\varepsilon_k = -2J \cos(2\pi k / N) - \mu$."""
        if N == 1:
            t_mat = jnp.array([[-mu - 2.0 * J]], dtype=jnp.float64)
        else:
            t_mat = (
                PeriodicLattice.hypercube((N,)).hopping_matrix(t=J, dtype=jnp.float64)
                - mu * jnp.eye(N, dtype=jnp.float64)
            )
        return cls(t_mat, jnp.full((N,), U, dtype=jnp.float64))

    def energy(self, state) -> Array:
        r"""Exact Gaussian expectation $E = \langle H \rangle$ in $\mathcal{O}(N^2)$ (quadratic) plus $\mathcal{O}(N)$ (quartic Wick)."""
        if getattr(state, "_uses_transition_contraction", False) or isinstance(
            state, BosonKet
        ):
            from .contraction import evaluate

            return evaluate(self, state)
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
        r"""Exact AD-free analytic fields $(h_\Delta, h_b) = (2\,\partial E/\partial \Delta_R,\, 4\,\mathrm{sym}\,\partial E/\partial \Gamma_b)$."""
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

    def to_operator_sum(self) -> OperatorSum:
        r"""Convert this Bose–Hubbard Hamiltonian into a Layer-2 `OperatorSum`."""
        return OperatorSum(
            (
                boson_quadratic_word(self.t, kind="boson_hopping", sector="boson"),
                OperatorWord(kind="boson_quartic_diag", sector="boson", coeff=jnp.asarray(self.U)),
            ),
            constant=0.0,
            sector="boson",
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosePolaronRecoil:
    r"""Lee–Low–Pines bosonic impurity-frame Hamiltonian with quartic recoil (2108.03175, 2306.09075).

    $$
    H = \sum_k \omega_k\, b_k^\dagger b_k + \sum_{k,q} V_{kq}\, b_k^\dagger b_q
      + \tfrac{1}{2} \sum_{k,q} W_{kq}\, b_k^\dagger b_q^\dagger b_q b_k.
    $$

    Evaluates exact pure or thermal Gaussian expectations via polynomial (NaN-free at vacuum)
    Wick contractions; works identically on `BosonGaussian` and `Coherent` states.
    """

    omega: Array  # (M,) bare mode energies (including 1-boson recoil k²/(2 m_imp))
    V: Array  # (M, M) Hermitian one-body scattering matrix
    W: Array  # (M, M) symmetric quartic recoil matrix (k · q) / m_imp
    sector = "boson"

    def energy(self, state) -> Array:
        r"""Exact Gaussian expectation $\langle H \rangle$ (smooth at vacuum $\Delta_R = 0$, $\Gamma_b = I$ for AD)."""
        if getattr(state, "_uses_transition_contraction", False) or isinstance(
            state, BosonKet
        ):
            from .contraction import evaluate

            return evaluate(self, state)
        M = self.omega.shape[0]
        Delta_R = state.Delta_R
        Gamma_b = getattr(state, "Gamma_b", jnp.eye(2 * M, dtype=Delta_R.dtype))
        H1 = jnp.diag(self.omega) + self.V
        _, rho, _ = bosons.normal_moments(Delta_R, Gamma_b)
        q_kq = bosons.quartic_normal_matrix(Delta_R, Gamma_b)
        E1 = jnp.sum(H1 * rho)
        E2 = 0.5 * jnp.sum(self.W * q_kq)
        return jnp.real(E1 + E2)

    def to_operator_sum(self) -> OperatorSum:
        r"""Convert this bosonic impurity-frame recoil Hamiltonian into a Layer-2 `OperatorSum`."""
        H1 = jnp.diag(jnp.asarray(self.omega)) + jnp.asarray(self.V)
        return OperatorSum(
            (
                boson_quadratic_word(H1, kind="boson_hopping", sector="boson"),
                boson_density_density_word(self.W, normal_ordered=True, sector="boson"),
            ),
            constant=0.0,
            sector="boson",
        )
