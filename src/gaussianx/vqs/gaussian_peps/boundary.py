r"""Cylinder boundary algebra of a GfPEPS (`1405.0447`).

Holds the boundary covariance of a cylinder of any length, the symmetrized boundary
covariance, and the boundary Hamiltonian.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ...geometry.tangent import safe_svd, symmetric_function
from .bloch import _regularized_schur, virtual_bond_covariance_k


def boundary_column_cm(D: Array, ky: Array | float, *, reg: float = 1e-12) -> Array:
    r"""Single-column virtual boundary covariance $\hat D_1(k_y)$ (`1405.0447` Eq. 37).

    For the virtual block $D = \bigl(\begin{smallmatrix} H & K \\ -K^{\mathsf{T}} & V \end{smallmatrix}\bigr)$
    in $(L, R, U, D)$ ordering with $\chi$ Majorana modes per bond, evaluates
    $\hat D_1(k_y) = H + K (V + \hat\omega(k_y)^{-1})^{-1} K^{\mathsf{T}}$ with
    $\hat\omega(k_y)^{-1} = -\hat\omega(k_y)$.
    """
    n = D.shape[-1] // 2
    return _regularized_schur(D[:n, :n], D[:n, n:], D[n:, n:] - virtual_bond_covariance_k(ky, chi=n // 2), reg)


def concat_boundary_columns(D_a: Array, D_b: Array, *, reg: float = 1e-12) -> Array:
    r"""Concatenate two virtual cylinder blocks $\hat D_a$ and $\hat D_b$ (`1405.0447` Eq. 39)."""
    chi = D_a.shape[-1] // 2
    one = jnp.broadcast_to(jnp.eye(chi, dtype=D_a.dtype), D_a.shape[:-2] + (chi, chi))
    zero = jnp.zeros_like(one)
    outer = jnp.block([[D_a[..., :chi, :chi], zero], [zero, D_b[..., chi:, chi:]]])
    coupling = jnp.block([[-D_a[..., :chi, chi:], zero], [zero, D_b[..., :chi, chi:].conj().mT]])
    middle = jnp.block([[D_a[..., chi:, chi:], one], [-one, D_b[..., :chi, :chi]]])
    return _regularized_schur(outer, coupling, middle, reg)


def cylinder_boundary_cm(D: Array, ky: Array | float, n_cols: int, *, reg: float = 1e-12) -> Array:
    r"""Virtual boundary covariance $\hat D_N(k_y)$ of $N$ = `n_cols` columns in $O(\log N)$ concatenations."""
    if n_cols < 1:
        raise ValueError(f"A cylinder needs at least one column, got {n_cols}.")
    power = boundary_column_cm(D, ky, reg=reg)
    total = None
    while True:
        if n_cols & 1:
            total = power if total is None else concat_boundary_columns(total, power, reg=reg)
        n_cols >>= 1
        if not n_cols:
            return total
        power = concat_boundary_columns(power, power, reg=reg)


def symmetrized_boundary_cm(D_N: Array, *, reg: float = 1e-12) -> Array:
    r"""Symmetrized boundary covariance $\hat\Sigma_N$ of $G = \hat D_N$ (`1405.0447` Eq. 35),

    $$
    \hat\Sigma_N = \sqrt{1 + G^2}\,(G + \bar G^{-1})^{-1} \sqrt{1 + G^2} - G,
    \qquad (G + \bar G^{-1})^{-1} = \bar G\,(G \bar G + 1)^{-1},
    $$

    where $\bar G$ is $G$ with the two edges exchanged. The second form exists for singular $\bar G$, at
    decoupled edges. $G \bar G + 1$ is singular if an edge mode is pure in both. Its singular values $s$ are
    inverted as $s / (s^2 + \mathrm{reg}^2)$, which leaves out a zero and makes such a mode pure in $\hat\Sigma_N$.
    """
    exchanged = jnp.roll(D_N, D_N.shape[-1] // 2, axis=(-2, -1))
    # 1 + G^2 = 1 - (i G)^2 >= 0 on physical covariances. Clamp roundoff below zero.
    root = symmetric_function(lambda e: jnp.sqrt(jnp.maximum(0.0, 1.0 - e * e)), 1.0j * D_N)[1]
    U, s, Vh = safe_svd(D_N @ exchanged + jnp.eye(D_N.shape[-1]))
    inverse = (Vh.conj().mT * (s / (s * s + reg**2))[..., None, :]) @ U.conj().mT
    Sigma = root @ exchanged @ inverse @ root - D_N
    return 0.5 * (Sigma - Sigma.conj().mT)


def boundary_hamiltonian(Sigma_block: Array) -> tuple[Array, Array]:
    r"""Eigenvalues and matrix of the entanglement Hamiltonian of a boundary covariance block (`1405.0447` Eq. A18).

    The matrix $-i \hat H^{\mathrm{b}} = -2i \arctan(\hat\Sigma) = 2\,\mathrm{artanh}(-i \hat\Sigma)$ is Hermitian.
    Eigenvalues of $-i\hat\Sigma$ within $10^{-12}$ of $\pm 1$ are cut off there.
    """
    edge = 1.0 - 1e-12
    bands, H = symmetric_function(lambda e: 2.0 * jnp.arctanh(jnp.clip(e, -edge, edge)), -1.0j * Sigma_block)
    return 2.0 * jnp.arctanh(jnp.clip(bands, -edge, edge)), H
