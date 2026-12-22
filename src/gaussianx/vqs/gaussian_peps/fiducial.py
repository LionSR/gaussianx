r"""Constructors of the on-site fiducial Majorana covariance of a GfPEPS.

Holds the Kraus–Wahl vacuum, the fiducial covariance from an orthogonal matrix
or from a skew generator, and the complex representation of a quaternionic matrix.
"""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array

from ...geometry.manifolds import cayley_unitary


def canonical_majorana_vacuum(n_modes: int, *, dtype=jnp.float64) -> Array:
    r"""Return the Kraus–Wahl vacuum Majorana covariance $\bigoplus_{j=1}^{n} \omega$, $\omega = \bigl(\begin{smallmatrix}0&1\\-1&0\end{smallmatrix}\bigr)$."""
    w = jnp.array([[0.0, 1.0], [-1.0, 0.0]], dtype=dtype)
    return jnp.kron(jnp.eye(int(n_modes), dtype=dtype), w)


def fiducial_cm_from_orthogonal(O: Array, weights: Array | None = None) -> Array:
    r"""Build a real antisymmetric fiducial covariance $M = O\,\Gamma_0(\mathbf{w})\,O^{\mathsf{T}}$.

    Parameters
    ----------
    O : Array
        Orthogonal matrix of shape `(..., 2*n_tot, 2*n_tot)` with $O O^{\mathsf{T}} = I$.
    weights : Array or None, optional
        Optional spectral weights of shape `(..., n_tot)` in $[-1, 1]$ (for mixed states).
        When `None`, uses $w_j = 1$ so $M^2 = -I$ (pure fiducial state).
    """
    n2 = O.shape[-1]
    if n2 % 2 != 0:
        raise ValueError(f"Fiducial dimension must be even, got {n2}.")
    n_modes = n2 // 2
    if weights is None:
        Gamma0 = canonical_majorana_vacuum(n_modes, dtype=O.dtype)
        M = O @ Gamma0 @ O.mT
    else:
        w = jnp.asarray(weights, dtype=O.dtype)
        # Apply block-diagonal 2x2 skew weights directly without dense kron over batch axes.
        O_even = O[..., :, 0::2]
        O_odd = O[..., :, 1::2]
        w_b = w[..., None, :]
        M = (O_even * w_b) @ O_odd.mT - (O_odd * w_b) @ O_even.mT
    return 0.5 * (M - M.mT)


def fiducial_cm_from_generator(
    K: Array,
    weights: Array | None = None,
    *,
    method: Literal["expm", "cayley"] = "expm",
    spectral_angles: Array | None = None,
) -> Array:
    r"""Map an unconstrained real matrix `K` onto a valid antisymmetric fiducial CM $M$.

    Constructs the skew-symmetric generator $S = \frac{1}{2}(K - K^{\mathsf{T}})$,
    maps $O \in \mathrm{SO}(2n_{\mathrm{tot}})$ via $O = e^S$ (`method="expm"`) or
    the Cayley transform $O = (I - \tfrac{1}{2} S)^{-1}(I + \tfrac{1}{2} S)$
    (`method="cayley"`), and returns $M = O\,\Gamma_0(\mathbf{w})\,O^{\mathsf{T}}$.
    When `spectral_angles` $\theta$ is provided, sets $w_j = \tanh(\theta_j) \in (-1, 1)$
    for unconstrained mixed-state optimization.
    """
    S = 0.5 * (K - K.mT)
    if method == "expm":
        O = jax.scipy.linalg.expm(S)
    elif method == "cayley":
        O = cayley_unitary(S, 1.0)
    else:
        raise ValueError(f"Unknown orthogonal map {method!r}; expected 'expm' or 'cayley'.")
    if spectral_angles is not None:
        weights = jnp.tanh(jnp.asarray(spectral_angles, dtype=K.dtype))
    return fiducial_cm_from_orthogonal(O, weights=weights)


def quaternion_to_complex_matrix(
    M_r: Array, M_i: Array, M_j: Array, M_k: Array
) -> Array:
    r"""Map a quaternionic matrix $M^{\mathbb{H}} = M_r + i M_i + j M_j + k M_k \in \mathbb{H}^{m\times m}$ to its $2m \times 2m$ complex representation (`1308.0316` SM Eq. 24).

    Each quaternion entry $q = a + ib + jc + kd$ becomes the $2\times 2$ complex block
    $\bigl(\begin{smallmatrix} a+ib & c+id \\ -c+id & a-ib \end{smallmatrix}\bigr)$.
    """
    dtype = jnp.result_type(M_r, M_i, M_j, M_k)
    cdtype = jnp.promote_types(dtype, jnp.complex64)
    Mr = jnp.asarray(M_r, dtype=dtype)
    Mi = jnp.asarray(M_i, dtype=dtype)
    Mj = jnp.asarray(M_j, dtype=dtype)
    Mk = jnp.asarray(M_k, dtype=dtype)
    b00 = (Mr + 1.0j * Mi).astype(cdtype)
    b01 = (Mj + 1.0j * Mk).astype(cdtype)
    b10 = (-Mj + 1.0j * Mk).astype(cdtype)
    b11 = (Mr - 1.0j * Mi).astype(cdtype)
    m = Mr.shape[-1]
    blocks = jnp.stack(
        [jnp.stack([b00, b01], axis=-1), jnp.stack([b10, b11], axis=-1)],
        axis=-2,
    )
    # blocks has shape (..., m, m, 2, 2) -> transpose to (..., m, 2, m, 2) -> (..., 2m, 2m)
    return jnp.swapaxes(blocks, -3, -2).reshape(Mr.shape[:-2] + (2 * m, 2 * m))
