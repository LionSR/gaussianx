"""Blocked R = (x, p) with [x, p] = 2i and unit vacuum variance.

Matrix inputs are real symmetric with leading batch axes. Covariances,
Ω_b, K_x and K_p must be positive definite; the flow fields need not be.
Differentiating through eigenvectors in harmonic_modes or thermal_covariance
requires separated frequencies, even when the covariance itself is smooth.
"""

import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular


def harmonic_modes(K_x: Array, K_p: Array) -> tuple[Array, Array, Array]:
    """Return (omega, S_x, S_p) for (xᵀ K_x x + pᵀ K_p p)/4.

    Both blocks have shape (..., N, N) with broadcastable batch axes.
    With x = S_x x_normal and p = S_p p_normal, S_x S_pᵀ = I and both
    transformed blocks equal diag(omega) in ascending frequency order.
    """
    # K_p = L Lᵀ. Diagonalize in the N-dimensional mass-normalized basis.
    L = jnp.linalg.cholesky(K_p)
    omega_sq, U = jnp.linalg.eigh(L.mT @ K_x @ L)
    omega = jnp.sqrt(omega_sq)
    scale = jnp.sqrt(omega[..., None, :])
    S_x = (L @ U) / scale
    S_p = solve_triangular(L, U, lower=True, trans="T") * scale
    return omega, S_x, S_p


def thermal_variance(D_b: Array) -> Array:
    """Normal-mode variances coth(D_b/2) for positive Ω_b energies (SM8)."""
    return 1 / jnp.tanh(D_b / 2)


def mode_entropy(D_b: Array) -> Array:
    """Entropy in nats per oscillator, directly from finite positive Ω_b energies."""
    norm = -jnp.expm1(-D_b)
    return D_b * jnp.exp(-D_b) / norm - jnp.log(norm)


def _apply_sigma(matrix: Array, axis: int = -2) -> Array:
    """Apply σ to rows (σ M) or columns (M σᵀ) without a dense product."""
    x, p = jnp.split(matrix, 2, axis=axis)
    return jnp.concatenate((p, -x), axis=axis)


def _symplectic_problem(matrix: Array) -> tuple[Array, Array]:
    """For M = L Lᵀ return σ L and Hermitian i Lᵀ σ L, similar to i σ M."""
    L = jnp.linalg.cholesky(matrix)
    sigma_L = _apply_sigma(L)
    return sigma_L, 1j * (L.mT @ sigma_L)


def thermal_covariance(Omega_b: Array) -> Array:
    """Return Γ_b for the dimensionless generator Rᵀ Ω_b R/4 (SM8).

    Ω_b has shape (..., 2N, 2N) and may couple x and p. For separated
    blocks use harmonic_modes and weight each normal mode by coth(βω/2).
    """
    sigma_L, H = _symplectic_problem(Omega_b)
    energies, vectors = jnp.linalg.eigh(H)
    n = Omega_b.shape[-1] // 2
    D_b = energies[..., n:]
    # For H U = U D_b, σ L U = −i L⁻ᵀ U D_b. This gives the normal-mode
    # factors without inverting L. The negative branch is the conjugate.
    weights = jnp.sqrt(2 * thermal_variance(D_b) / D_b)
    U = vectors[..., :, n:] * weights[..., None, :]
    factor = sigma_L @ jnp.concatenate((U.real, U.imag), axis=-1)
    return factor @ factor.mT


def symplectic_eigenvalues(Gamma_b: Array) -> Array:
    """Return the N positive eigenvalues of i σ Γ_b, in ascending order.

    Physical covariances have ν ≥ 1. Individual ordered eigenvalues need
    not be differentiable at crossings.
    """
    _, H = _symplectic_problem(Gamma_b)
    return jnp.linalg.eigvalsh(H)[..., Gamma_b.shape[-1] // 2 :]


def entropy(Gamma_b: Array) -> Array:
    """Total Gaussian entropy in nats per batch element.

    A pure mode (ν = 1 to eigensolver precision) contributes zero but
    the entropy derivative is singular there.
    """
    occupation = (symplectic_eigenvalues(Gamma_b) - 1) / 2
    tol = Gamma_b.shape[-1] * jnp.finfo(occupation.dtype).eps
    occupation = jnp.where((occupation < 0) & (occupation >= -tol), 0, occupation)
    # Avoid cancellation at large occupation and 0 log 0 in the vacuum.
    safe = jnp.where(occupation == 0, 1, occupation)
    return jnp.sum(jnp.log1p(occupation) + occupation * jnp.log1p(1 / safe), axis=-1)


def purity_defect(Gamma_b: Array) -> Array:
    """Return max |Γ_b σ Γ_b − σ|, zero exactly for a pure state."""
    sigma = _apply_sigma(jnp.eye(Gamma_b.shape[-1], dtype=Gamma_b.dtype))
    return jnp.max(abs(-_apply_sigma(Gamma_b, axis=-1) @ Gamma_b - sigma), (-2, -1))


def log_purity(Gamma_b: Array) -> Array:
    """Return ln tr(ρ_G²) = −½ ln det Γ_b per batch element."""
    L = jnp.linalg.cholesky(Gamma_b)
    return -jnp.sum(jnp.log(jnp.linalg.diagonal(L)), axis=-1)


def imaginary_time_rhs(Gamma_b: Array, Omega_MF: Array) -> Array:
    """Fixed-frame ∂τΓ_b = σᵀ Ω_MF σ − Γ_b Ω_MF Γ_b (1912.11907, SM44).

    Pass Ω_MF = Ω₀ − T Ω_b at fixed temperature, or the energy field h_b
    for pure states. No thermal logarithm is needed on a pure covariance.
    """
    rotated = _apply_sigma(_apply_sigma(Omega_MF), axis=-1)
    return rotated - Gamma_b @ Omega_MF @ Gamma_b


def real_time_rhs(Gamma_b: Array, h_b: Array) -> Array:
    """Fixed-frame ∂tΓ_b = σ h_b Γ_b − Γ_b h_b σ (1707.05902, E29)."""
    term = _apply_sigma(h_b @ Gamma_b)
    return term + term.mT


def momentum_dressing(Gamma_b_p: Array, w: Array) -> Array:
    """⟨exp(−i pᵀw)⟩ for a Gaussian with zero mean momentum (SM36).

    The final axis of w runs over modes. Use column differences of λ for
    hopping and column sums for pairing. Leading batch axes broadcast.
    """
    return jnp.exp(-0.5 * jnp.einsum("...i,...ij,...j->...", w, Gamma_b_p, w))
