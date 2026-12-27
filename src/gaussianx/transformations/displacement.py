"""Density-controlled momentum displacements and their projected descent."""

from copy import replace
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import fermions
from ..geometry.tangent import symmetric_function
from .base import Unitary, _lift, _rotate, _shift


def lang_firsov(K_x: Array, B_x: Array, lam: Array) -> tuple[Array, Array]:
    r"""Return `(G, V)` after conjugation by $U_S = \exp(i p^T \lambda n)$.

    Under $U_S^\dagger H U_S$, the position shifts as $x \mapsto x - 2\lambda n$.
    For a potential $\frac{1}{4} x^T K_x x + x^T B_x n$, this produces a residual
    coupling $x^T G n$ and an induced interaction $\frac{1}{2} n^T V n$.
    `K_x` is real symmetric; `B_x` and `lam` are real, with phonon rows and matter
    columns. Hopping must be dressed separately. Leading batch axes broadcast.
    """
    G = B_x - K_x @ lam
    V = -2 * (lam.mT @ G + B_x.mT @ lam)
    return G, V


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class LangFirsov(Unitary):
    r"""Lang–Firsov unitary $U = \exp(i p^T \lambda n)$, where `lam` has one real column per fermion orbital (including spin).

    When `fixed_number=True`, the reference is a fixed-particle-number Slater
    state and the final column of `lam` is held fixed to remove the uniform
    density gauge freedom; the reduced density metric must have full rank.
    Because $U$ is unitary, the reference spectrum is unchanged.
    """

    lam: Array
    fixed_number: bool = field(default=False, metadata={"static": True})
    complex_frame = True

    def density_moments(self, reference):
        """Return physical expectation values of the transformed state (which is generally non-Gaussian)."""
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

    def joint_chart(self, reference, chart):
        r"""Coordinates $W$ of $\lambda$ with $2\,\delta\lambda = \Gamma_{pp}^{-1/2} W (D + \epsilon)^{-1/2}$.

        Here $D$ is the covariance of the densities. The mean position of the reference moves by
        $2\,\delta\lambda \langle n \rangle$, so that a change of $\lambda$ alone keeps the physical mean. If it is
        small, it moves a pure state without a mean momentum by the distance
        $\mathrm{tr}(\Gamma_{pp}\, \delta\lambda\, D\, \delta\lambda^T)^{1/2} \le \|W\| / 2$. The shift
        $\epsilon = 0.01$ bounds $\delta\lambda$ where the densities hardly fluctuate.
        """
        N_b = self.lam.shape[0]
        n, D = fermions.density_correlations(reference.fermions.Gamma_f)
        _, P_isqrt = symmetric_function(jax.lax.rsqrt, reference.bosons.Gamma_b[N_b:, N_b:])
        _, D_isqrt = symmetric_function(jax.lax.rsqrt, D + 0.01 * jnp.eye(n.size, dtype=D.dtype))

        def point(v, w):
            dlam = P_isqrt @ w.lam @ D_isqrt / 2
            dx = 2 * dlam @ n
            moved = _shift(chart(v), jnp.concatenate((dx, jnp.zeros_like(dx))))
            return moved, replace(self, lam=self.lam + dlam)

        return point

    def imaginary_time_tangent(self, reference, tangent, grad, covector):
        r"""Eliminate Gaussian directions before solving for the moving frame.

        The centered cubic tangent is $i\, \delta p^T (d\lambda)\, \delta n$. Horizontal lifting also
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
    r"""General Cartesian multi-control Weyl displacement $U = \exp\!\left(i (p^T W_x - x^T W_p) n\right)$.

    Reduces to `LangFirsov(W_x)` when $W_p = 0$, and captures both position and
    momentum dressing for real-time polaron / NGSED dynamics (`1910.01792`,
    `2101.03495`, and moving-phonon closed-orbit bond phases).

    Exact conjugation in the gaussianx $[x, p] = 2i$ convention:

    - $U^\dagger x U = x - 2 W_x n$ and $U^\dagger p U = p - 2 W_p n$.
    - $U^\dagger c_j^\dagger c_k U = \exp\!\left(i (e_j - e_k)^T \omega n\right) \exp\!\left(-i (p^T \Delta W_x - x^T \Delta W_p)\right) c_j^\dagger c_k$,
      where $\omega = W_x^T W_p - W_p^T W_x$ is the skew symplectic area matrix.
    - Moving gauge connection: $-i U^\dagger \partial_t U = (p^T \dot{W}_x - x^T \dot{W}_p) n + n^T (W_x^T \dot{W}_p - W_p^T \dot{W}_x) n$.
    """

    W_x: Array
    W_p: Array
    complex_frame = True

    def stacked(self) -> Array:
        r"""Return $W = [W_x;\, W_p]$ of shape `(2*N_b, N_m)`."""
        return jnp.concatenate([self.W_x, self.W_p], axis=0)

    def symplectic_area(self) -> Array:
        r"""Return skew matrix $\omega = W_x^T W_p - W_p^T W_x$ of shape `(N_m, N_m)`."""
        return self.W_x.T @ self.W_p - self.W_p.T @ self.W_x

    def hopping_dressing(self, Delta_R: Array, Gamma_b: Array) -> Array:
        r"""Return phonon-averaged hopping dressing $\langle \exp(-i(\phi_j - \phi_k)) \rangle_b$ of shape `(N_m, N_m)`.

        This is the pure phonon Weyl factor; for multi-electron states with
        $W_p \neq 0$, multiply by the exact density-dependent Peierls phase
        $\exp\!\left(i (e_j - e_k)^T \omega n\right)$ (which reduces to $\exp(i \omega_{jk})$
        for a single electron).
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
        r"""Return matrix $A = W_x^T \dot{W}_p - W_p^T \dot{W}_x$ entering $-i U^\dagger \dot{U} = \dots + n^T A n$."""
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
        r"""Partially contract a quadratic boson Hamiltonian over Gaussian (`Delta_R`, `Gamma_b`).

        For $H_b = \frac{1}{4} x^T K_x x + \frac{1}{4} p^T K_p p + x^T B_x n + p^T B_p n$,
        returns `(E_const, h_n, V_nn)` defining the effective matter Hamiltonian

        $$
        H_m^{\mathrm{eff}} = E_{\mathrm{const}} + h_n^T n + \frac{1}{2} n^T V_{nn} n,
        $$

        which is exact for any state of the matter.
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
        # Shifted x -> x - 2 W_x n, p -> p - 2 W_p n via lang_firsov on each quadrature block.
        G_x, V_x = lang_firsov(K_x, B_x, self.W_x)
        G_p, V_p = lang_firsov(K_p, B_p_eff, self.W_p)
        h_n = x @ G_x + p @ G_p
        V_sum = V_x + V_p
        V_nn = 0.5 * (V_sum + V_sum.T)
        return E_const, h_n, V_nn

