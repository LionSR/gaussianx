"""Shared types and fermion-parity helpers for `gaussianx.models.kondo_parity`."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ...gaussian import fermion_twist


class SpinCorrelations(NamedTuple):
    r"""Site-resolved impurity–bath spin correlations $\chi^\gamma_l = \langle \sigma_{\mathrm{imp}}^\gamma \sigma_l^\gamma \rangle / 4$."""

    chi_x: Array
    chi_y: Array
    chi_z: Array
    chi: Array
    sum_chi: Array

    @classmethod
    def from_components(
        cls, chi_x: Array, chi_y: Array, chi_z: Array, *, weights: float | Array = 1.0
    ) -> "SpinCorrelations":
        """Add the total and its sum over the lattice, where entry $l$ stands for `weights[l]` sites."""
        chi = chi_x + chi_y + chi_z
        return cls(chi_x, chi_y, chi_z, chi, jnp.sum(weights * chi))


def _parity_spin_yz(table: Array, sign: Array) -> tuple[Array, Array]:
    r"""Components $\chi^y_l$ and $\chi^z_l$ from $\langle P c_a^\dagger c_b \rangle$ in $(\downarrow, \uparrow)$ order.

    `sign` is the conserved impurity sign that the decoupling unitary leaves in $\sigma^z_{\mathrm{imp}}$.
    """
    L = table.shape[-1] // 2
    chi_y = 0.25 * jnp.real(jnp.diagonal(table[:L, L:]) - jnp.diagonal(table[L:, :L]))
    chi_z = 0.25 * sign * jnp.real(jnp.diagonal(table[L:, L:]) - jnp.diagonal(table[:L, :L]))
    return chi_y, chi_z


class LeadProfiles(NamedTuple):
    r"""Site-resolved density $n_j$, spin magnetization $s_j^z$, lead occupations $(N_L, N_R)$, and bond currents."""

    n_site: Array
    sz_site: Array
    N_left: Array
    N_right: Array
    bond_current: Array


def _symmetrize_anderson_spin(Gamma_f: Array, gamma: Array) -> Array:
    r"""Matrix-free $O(n^2)$ projection $\frac{1}{2}(\Gamma_f + \tilde{W}\Gamma_f\tilde{W}^{\mathsf{T}})$ onto the spin-singlet submanifold.

    Here $\tilde{W} = \mathrm{diag}((+1, -\gamma S_{\downarrow\leftrightarrow\uparrow}),\; (-1, +\gamma S_{\downarrow\leftrightarrow\uparrow}))$
    in Nambu order $(f, c_\downarrow, c_\uparrow, f^\dagger, c_\downarrow^\dagger, c_\uparrow^\dagger)$ ($n = 1 + 2L$).
    """
    n = Gamma_f.shape[-1] // 2
    L = (n - 1) // 2

    def _apply_rows(X: Array) -> Array:
        return jnp.concatenate(
            [
                X[..., :1, :],
                -gamma * X[..., 1 + L : n, :],
                -gamma * X[..., 1 : 1 + L, :],
                -X[..., n : n + 1, :],
                gamma * X[..., n + 1 + L :, :],
                gamma * X[..., n + 1 : n + 1 + L, :],
            ],
            axis=-2,
        )

    WGWt = _apply_rows(_apply_rows(Gamma_f).mT).mT
    return 0.5 * (Gamma_f + WGWt)


@jax.jit
def _eval_g4_l4_block(M: Array, e_vec: Array, times: Array) -> tuple[Array, Array]:
    r"""Compiled $O(n^3)$ block-off-diagonal determinant evaluator for Anderson spectral term 4."""

    def _one(sign_t: float, t_val: Array) -> Array:
        alpha = sign_t * e_vec * t_val
        exp_ia = jnp.exp(1j * alpha)
        u = 0.5 * (1.0 + exp_ia)
        v = 0.5 * (1.0 - exp_ia)
        K = jnp.diag(u) - v[:, None] * M
        return jnp.linalg.det(K)

    g4_v = jax.vmap(lambda tv: _one(-1.0, tv))(times)
    l4_v = jax.vmap(lambda tv: _one(+1.0, tv))(times)
    return g4_v, l4_v


@jax.jit
def _eval_g4_l4_gen(Gm_r: Array, e_vec: Array, times: Array) -> tuple[Array, Array]:
    """Compiled general root-free Pfaffian evaluator for Anderson spectral term 4."""
    g4_v = jax.vmap(
        lambda tv: fermion_twist.fermion_twisted_expect(Gm_r, -e_vec * tv, is_majorana=True)
    )(times)
    l4_v = jax.vmap(
        lambda tv: fermion_twist.fermion_twisted_expect(Gm_r, +e_vec * tv, is_majorana=True)
    )(times)
    return g4_v, l4_v


def _bath_spin_squared(Gamma_f: Array) -> Array:
    r"""Exact Gaussian Wick expectation $\langle \mathbf{S}_{\mathrm{bath}}^2 \rangle = \frac{1}{4}\sum_{\gamma \in \{x,y,z\}} \langle (\sum_j \sigma_j^\gamma)^2 \rangle$.

    Valid for arbitrary pure or thermal paired `Gamma_f` in gaussianx $(\downarrow, \uparrow)$ ordering.
    """
    n_modes = Gamma_f.shape[-1] // 2
    L = n_modes // 2
    rho = Gamma_f[n_modes:, n_modes:]
    G11 = Gamma_f[:n_modes, :n_modes]
    G12 = Gamma_f[:n_modes, n_modes:]
    G21 = Gamma_f[n_modes:, :n_modes]

    def _op_sq(A: Array) -> Array:
        # Wick expansion of <(c† A c)^2>: disconnected + normal exchange + anomalous pairing.
        m1 = jnp.sum(A * rho)
        # Normal exchange: sum_{a,b,c,d} A_{ab} G11_{bc} A_{cd} rho_{ad} = sum((A @ G11) * (rho @ A^T)).
        t2 = jnp.sum((A @ G11) * (rho @ A.T))
        # Anomalous pairing: -sum_{a,b,c,d} A_{ab} A_{cd} G21_{ac} G12_{bd} = -sum((A^T @ G21) * (G12 @ A^T)).
        t3 = -jnp.sum((A.T @ G21) * (G12 @ A.T))
        return m1 * m1 + t2 + t3

    dtype = jnp.result_type(Gamma_f, 1j)
    eye = jnp.eye(L, dtype=dtype)
    zero = jnp.zeros((L, L), dtype=dtype)
    # In gaussianx (dn, up) ordering:
    #   sigma^x = [[0, I], [I, 0]]
    #   sigma^y = [[0, iI], [-iI, 0]]  (c_dn† (i) c_up + c_up† (-i) c_dn)
    #   sigma^z = [[-I, 0], [0, I]]
    Ax = jnp.block([[zero, eye], [eye, zero]])
    Ay = jnp.block([[zero, 1j * eye], [-1j * eye, zero]])
    Az = jnp.block([[-eye, zero], [zero, eye]])
    return 0.25 * jnp.real(_op_sq(Ax) + _op_sq(Ay) + _op_sq(Az))
