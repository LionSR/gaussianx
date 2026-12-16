"""Density-controlled momentum displacements and their projected descent."""

from .._compat import replace
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import fermions
from .base import Unitary, _lift, _rotate


def lang_firsov(K_x: Array, B_x: Array, lam: Array) -> tuple[Array, Array]:
    """Return (G, V) after conjugation by U_S = exp(i pᵀ λ n).

    In U_S† H U_S, x becomes x − 2λ n. For a potential xᵀ K_x x/4 + xᵀ B_x n
    this gives a residual xᵀ G n and an induced nᵀ V n/2. K_x is real symmetric;
    B_x and lam are real, with phonon rows and matter columns. Hopping must
    be dressed separately. Leading batch axes broadcast.
    """
    G = B_x - K_x @ lam
    V = -2 * (lam.mT @ G + B_x.mT @ lam)
    return G, V


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class LangFirsov(Unitary):
    """U = exp(i pᵀ λ n); one real column per fermion orbital, not per site.

    With fixed_number=True the input is a fixed-total-number Slater state.
    Hold the final column fixed to eliminate the uniform density gauge.
    The remaining density metric must have full rank. No spectral shift.
    """

    lam: Array
    fixed_number: bool = field(default=False, metadata={"static": True})
    complex_frame = True

    def density_moments(self, reference):
        """Physical moments; the transformed state need not obey Gaussian Wick."""
        moments = reference.density_moments()
        lam = self.lam
        if jnp.iscomplexobj(lam):
            raise TypeError("Lang–Firsov λ must be real for U to be unitary.")
        x, p = jnp.split(reference.bosons.Delta_R, 2)
        P = reference.bosons.Gamma_b[p.size :, p.size :]
        # w_ij=λ_i−λ_j. Never form a phonon × orbital × orbital array.
        kernel = lam.T @ P @ lam
        phase = p @ lam
        a = -jnp.diag(kernel) / 2 - 1j * phase
        dressing = jnp.exp(kernel + a[:, None] + a.conj()[None, :])
        shift = 2 * lam @ moments.nn
        mean = 2 * lam @ jnp.diag(moments.rho).real
        xx = moments.xx - jnp.outer(mean, x) - jnp.outer(x, mean) + 2 * shift @ lam.T
        return moments._replace(
            rho=dressing * moments.rho, x=x - mean, xx=xx, xn=moments.xn - shift
        )

    def imaginary_time_tangent(self, reference, tangent, grad, covector):
        """Eliminate Gaussian directions before solving for the moving frame.

        The centered cubic tangent is i δpᵀ dλ δn. Horizontal lifting also
        shifts the Gaussian mean and rotates the Nambu covariance (SM43–46).
        """
        b, f = reference.bosons, reference.fermions
        _, p = jnp.split(b.Delta_R, 2)
        P = b.Gamma_b[p.size :, p.size :]
        n, D = fermions.density_correlations(f.Gamma_f)

        def connection(velocity):
            dx = 2 * velocity @ n
            phase = p @ velocity
            return dx, _rotate(f.Gamma_f, phase)

        # Pull the reference covector back along the horizontal lift. This
        # is the ordinary real differential, including JAX's complex convention.
        pull = jax.linear_transpose(connection, self.lam)
        (correction,) = pull((grad.bosons.Delta_R[: p.size], grad.fermions.Gamma_f))
        force = -(covector.lam + correction) / 2
        if self.fixed_number:
            force, D = force[:, :-1], D[:-1, :-1]
        velocity = jnp.linalg.solve(D, jnp.linalg.solve(P, force).T).T
        if self.fixed_number:
            velocity = jnp.pad(velocity, ((0, 0), (0, 1)))
        dx, dG = connection(velocity)
        return _lift(tangent, jnp.concatenate((dx, jnp.zeros_like(dx))), dG), replace(
            self, lam=velocity
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class WeylLangFirsov(Unitary):
    """General Cartesian multi-control Weyl displacement U = exp(i (pᵀ W_x − xᵀ W_p) n).

    Reduces to `LangFirsov(W_x)` when W_p = 0, and captures both position and
    momentum dressing for real-time polaron / NGSED dynamics (1910.01792,
    2101.03495, and moving-phonon closed-orbit bond phases).

    Exact conjugation in FlowNGS [x, p] = 2i convention:
      - U† x U = x − 2 W_x n,   U† p U = p − 2 W_p n
      - U† c_j† c_k U = exp(i (e_j − e_k)ᵀ ω n) exp(-i (pᵀ ΔW_x − xᵀ ΔW_p)) c_j† c_k
        where ω = W_xᵀ W_p − W_pᵀ W_x is the skew symplectic area matrix!
      - Moving gauge connection: -i U† ∂_t U = (pᵀ Ẇ_x − xᵀ Ẇ_p) n + nᵀ (W_xᵀ Ẇ_p − W_pᵀ Ẇ_x) n.
    """

    W_x: Array
    W_p: Array
    complex_frame = True

    def stacked(self) -> Array:
        """Return W = [W_x; W_p] of shape (2 N_b, N_m)."""
        return jnp.concatenate([self.W_x, self.W_p], axis=0)

    def symplectic_area(self) -> Array:
        """Return skew matrix ω = W_xᵀ W_p − W_pᵀ W_x (shape (N_m, N_m))."""
        return self.W_x.T @ self.W_p - self.W_p.T @ self.W_x

    def hopping_dressing(self, Delta_R: Array, Gamma_b: Array) -> Array:
        """Return phonon-averaged hopping dressing ⟨exp(-i (φ_j − φ_k))⟩_b (shape (N_m, N_m)).

        Note: this is the pure phonon Weyl factor; for multi-electron states
        with W_p ≠ 0, multiply by the exact density-dependent Peierls phase
        exp(+i (e_j − e_k)ᵀ ω n) (which for a single electron is exp(+i ω_{jk})!).
        """
        # q_{jk} = (W_{p,j} - W_{p,k}, -(W_{x,j} - W_{x,k}))
        W_q = jnp.concatenate([self.W_p, -self.W_x], axis=0)  # (2 N_b, N_m)
        kernel = W_q.T @ Gamma_b @ W_q
        phase = Delta_R @ W_q
        a = -0.5 * jnp.diag(kernel) + 1j * phase
        # exp(-0.5 (W_j - W_k)^T G (W_j - W_k) + i Delta_R^T (W_j - W_k))
        # = exp(kernel_jk + a_j + conj(a_k))
        return jnp.exp(kernel + a[:, None] + a.conj()[None, :])

    def gauge_connection_energy_shift(self, dW_x: Array, dW_p: Array) -> Array:
        """Return matrix A = W_xᵀ Ẇ_p − W_pᵀ Ẇ_x entering -i U† U̇ = … + nᵀ A n."""
        return self.W_x.T @ dW_p - self.W_p.T @ dW_x

    def partial_contract_boson(
        self,
        Delta_R: Array,
        Gamma_b: Array,
        K_x: Array,
        K_p: Array,
        B_x: Array,
        B_p: Array | None = None,
    ) -> tuple[Array, Array, Array]:
        """Partially contract quadratic boson Hamiltonian over Gaussian (Delta_R, Gamma_b).

        For H_b = ¼ xᵀ K_x x + ¼ pᵀ K_p p + xᵀ B_x n + pᵀ B_p n, returns
        (E_boson_const, h_n_linear, V_nn_quadratic) for the effective matter
        Hamiltonian H_m^eff = E_boson_const + h_nᵀ n + ½ nᵀ V_nn n (exact for
        both `ExactKet` NGSED and Gaussian matter!).
        """
        N_b = self.W_x.shape[0]
        x, p = jnp.split(Delta_R, 2)
        G_xx = Gamma_b[:N_b, :N_b]
        G_pp = Gamma_b[N_b:, N_b:]
        B_p_eff = jnp.zeros_like(B_x) if B_p is None else B_p

        # Constant pure-phonon energy
        E_const = 0.25 * (
            x @ K_x @ x
            + jnp.trace(K_x @ G_xx)
            + p @ K_p @ p
            + jnp.trace(K_p @ G_pp)
        )
        # Shifted x -> x - 2 W_x n, p -> p - 2 W_p n:
        # Linear in n: xᵀ (B_x - K_x W_x) n + pᵀ (B_p - K_p W_p) n
        G_x = B_x - K_x @ self.W_x
        G_p = B_p_eff - K_p @ self.W_p
        h_n = x @ G_x + p @ G_p
        # Quadratic in n: ½ nᵀ V_nn n where
        # (x-2W_x n)ᵀ K_x (x-2W_x n)/4 + (x-2W_x n)ᵀ B_x n gives nᵀ (W_xᵀ K_x W_x - 2 W_xᵀ B_x) n
        # = ½ nᵀ (2 W_xᵀ K_x W_x - 2 W_xᵀ B_x - 2 B_xᵀ W_x) n = ½ nᵀ (-2 W_xᵀ G_x - 2 B_xᵀ W_x) n
        V_x = -2.0 * (self.W_x.T @ G_x + B_x.T @ self.W_x)
        V_p = -2.0 * (self.W_p.T @ G_p + B_p_eff.T @ self.W_p)
        V_nn = 0.5 * ((V_x + V_p) + (V_x + V_p).T)
        return E_const, h_n, V_nn

