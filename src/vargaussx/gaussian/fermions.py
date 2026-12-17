r"""Gaussian fermions in blocked order; see `NOTATION.md`.

Doubled matrices have shape `(..., 2*N, 2*N)`. Nambu covariances and fields are
Hermitian. Spectral operations use native JAX derivatives: eigenvector
gradients can be unstable at degeneracies, and entropy has singular slopes
at occupations $0$ and $1$.
"""

import jax.numpy as jnp
from jax import Array, nn
from jax.scipy.special import xlogy


def nambu_covariance(Gamma_m: Array) -> Array:
    r"""Return $\Gamma_f = \langle C C^\dagger \rangle_G$ from $\Gamma_m$, shape `(..., 2*N, 2*N)`, without dense basis products."""
    # W_m has only two nonzero entries in each row. Apply W_m† and W_m
    # by combining blocks, keeping the basis conversion quadratic in N.
    a1, a2 = jnp.split(Gamma_m, 2, axis=-2)
    left = jnp.concatenate((a1 + 1j * a2, a1 - 1j * a2), axis=-2)
    x, y = jnp.split(left, 2, axis=-1)
    rotated = jnp.concatenate((x - 1j * y, x + 1j * y), axis=-1)
    return 0.5 * jnp.eye(Gamma_m.shape[-1], dtype=Gamma_m.dtype) - 0.25j * rotated


def normal_covariance(C: Array) -> Array:
    r"""Return $\Gamma_f$ without anomalous blocks from $C_{ij} = \langle c_i^\dagger c_j \rangle_G$."""
    I = jnp.eye(C.shape[-1], dtype=C.dtype)
    O = jnp.zeros_like(C)
    return jnp.block([[I - C.mT, O], [O, C]])


def majorana_covariance(Gamma_f: Array) -> Array:
    r"""Return real $\Gamma_m = i(W_m \Gamma_f W_m^\dagger - I)$ in $O(N^2)$ (`1707.05902`, Eq. 29)."""
    # W_m Γ_f W_m† = I − i Γ_m, so only its imaginary part is needed.
    c, cd = jnp.split(Gamma_f, 2, axis=-2)
    left = jnp.concatenate((c + cd, 1j * (cd - c)), axis=-2)
    x, y = jnp.split(left, 2, axis=-1)
    return jnp.concatenate((-(x + y).imag, (y - x).real), axis=-1)


def thermal_covariance(Omega_f: Array) -> Array:
    r"""Return $\Gamma_f = (I + e^{-\Omega_f})^{-1}$ for a dimensionless Nambu generator (SM9)."""
    E_f, U = jnp.linalg.eigh(Omega_f)
    return (U * nn.sigmoid(E_f)[..., None, :]) @ U.conj().mT


def bipartite_ground_state(M: Array) -> Array:
    r"""Return $\Gamma_m$ for $H = i a_1^{\mathsf{T}} M a_2$ with real nonsingular square $M$.

    `M` has shape `(..., N, N)`. The polar factor fixes the off-diagonal block;
    at an exact zero mode a ground-state sector must be specified separately.
    """
    u, _, vh = jnp.linalg.svd(M, full_matrices=False)
    cross = -(u @ vh)
    zero = jnp.zeros_like(cross)
    return jnp.block([[zero, cross], [-cross.mT, zero]])


def mode_entropy(E_f: Array) -> Array:
    r"""Entropy in nats per independent mode, for finite dimensionless $\Omega_f$ energies."""
    E_f = jnp.abs(E_f)  # Entropy is even; avoid cancellation for filled modes.
    return nn.softplus(-E_f) + E_f * nn.sigmoid(-E_f)


def entropy(Gamma_f: Array) -> Array:
    r"""Total Gaussian entropy in nats per batch element, $-\operatorname{tr}(\Gamma_f \ln \Gamma_f)$, with $0 \ln 0 = 0$."""
    p = jnp.linalg.eigvalsh(Gamma_f)
    # Only roundoff-scale undershoots at a pure mode count as zero.
    # Larger negative eigenvalues reach the logarithm and expose an invalid state.
    tol = p.shape[-1] * jnp.finfo(p.dtype).eps
    p = jnp.where((p < 0) & (p >= -tol), 0, p)
    return -jnp.sum(xlogy(p, p), axis=-1)


def log_purity(Gamma_f: Array) -> Array:
    r"""Return $\ln\operatorname{tr}(\rho_G^2)$, counting each Nambu pair only once."""
    p = jnp.linalg.eigvalsh(Gamma_f)
    return 0.5 * jnp.sum(jnp.log1p(-2 * p * (1 - p)), axis=-1)


def density_correlations(Gamma_f: Array) -> tuple[Array, Array]:
    r"""Return $\langle n_i \rangle_G$ and $D_{ij} = \langle \delta n_i\,\delta n_j \rangle_G$ for $n_i = c_i^\dagger c_i$.

    Wick products use the same $(i, j)$ in all four blocks. In particular
    $\langle c_i^\dagger c_j^\dagger \rangle = -\langle c_i c_j \rangle^*$, so pairing contributes positively.
    """
    c, cd = jnp.split(Gamma_f, 2, axis=-2)
    c_cd, c_c = jnp.split(c, 2, axis=-1)
    cd_cd, cd_c = jnp.split(cd, 2, axis=-1)
    n = jnp.linalg.diagonal(cd_c).real
    D = (cd_c * c_cd - cd_cd * c_c).real
    return n, D


def imaginary_time_rhs(Gamma_f: Array, F_f: Array) -> Array:
    r"""Fixed-frame $\partial_\tau \Gamma_f = \{\Gamma_f, \mathcal{F}_f\} - 2 \Gamma_f \mathcal{F}_f \Gamma_f$ (`1912.11907`, SM45).

    Pass $\mathcal{F}_f = \mathcal{H}_f - T \Omega_f$ at fixed temperature, or the
    energy field $h_f$ for pure states. No thermal logarithm is needed on a projector.
    """
    complement = jnp.eye(Gamma_f.shape[-1], dtype=Gamma_f.dtype) - Gamma_f
    tangent = Gamma_f @ F_f @ complement
    return tangent + tangent.conj().mT


def real_time_rhs(Gamma_f: Array, h_f: Array) -> Array:
    r"""Fixed-frame $\partial_t \Gamma_f = -i [h_f, \Gamma_f]$ (`1707.05902`, E31)."""
    product = h_f @ Gamma_f
    return -1j * (product - product.conj().mT)
