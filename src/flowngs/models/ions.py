"""Open spin-Holstein chain, Knörzer et al. (2108.13730v2). Use x64.

Barred site quadratures, [x,p]=2i. C is the real lower normal block of
Gamma_f (not the Nambu operator); no anomalous averages. Leading batch axes
broadcast. Trial states are dressed by exp(i pᵀ lam n), with zero mean p.
"""

import jax.numpy as jnp
from jax import Array

from ..transformations import lang_firsov


def dipolar(N: int) -> Array:
    """Off-diagonal 1/r³. Multiply by +4 J_dd for the directed JW hopping."""
    i = jnp.arange(N)
    r = abs(i[:, None] - i)
    return (r != 0) / jnp.maximum(r, 1).astype(float) ** 3


def stiffness(N: int, beta_trap: Array, omega_z=1.0, *, coefficient=2.0) -> Array:
    """S13 longitudinal by default; coefficient=+1 for printed transverse S4."""
    A = dipolar(N)
    L = jnp.diag(A.sum(-1)) - A
    return jnp.asarray(omega_z)[..., None, None] ** 2 * (
        jnp.eye(N) + coefficient * jnp.asarray(beta_trap)[..., None, None] * L
    )


def modes(K: Array, mass=1.0) -> tuple[Array, Array, Array]:
    """Ascending Ω, orthogonal site-by-mode M and g of S6–7. K positive."""
    squared, M = jnp.linalg.eigh(K)
    omega = jnp.sqrt(squared)
    M = M * jnp.where(M[..., :1, :] < 0, -1, 1)
    return omega, M, M / jnp.sqrt(2 * mass * omega)[..., None, :]


def exchange(K: Array, force=1.0, mass=1.0) -> Array:
    """Signed S8 for transverse K; self terms removed, not normalized."""
    return -(force**2 / mass) * jnp.linalg.inv(K) * (1 - jnp.eye(K.shape[-1]))


def displaced_terms(omega: Array, g: Array, F_z: float):
    """S9–11: shift a=alpha+c, scalar offset and coefficients of sigma_z."""
    c = F_z * g.sum(-2) / omega
    return c, -(omega * c**2).sum(-1), -2 * F_z * (g @ c[..., None])[..., 0]


def string_hopping(C: Array) -> Array:
    """Return ⟨c_i† P_ij c_j⟩ including the density on the diagonal.

    Wick expansion by interior subsets is the bordered determinant with
    rows [i,I], columns [j,I], lower block [-2 C_Ij, 1-2 C_II]. No division
    by parity. Batch all intervals of each length, O(N^5) total work.
    """
    if jnp.iscomplexobj(C):
        raise TypeError("expected a real, number-conserving covariance")
    N = C.shape[-1]
    result = C
    for d in range(2, N):
        i = jnp.arange(N - d)
        j = i + d
        interior = i[:, None] + jnp.arange(1, d)
        rows = jnp.concatenate((i[:, None], interior), -1)
        cols = jnp.concatenate((j[:, None], interior), -1)
        block = C[..., rows[:, :, None], cols[:, None, :]]
        lower = jnp.eye(d)[1:] - 2 * block[..., 1:, :]
        value = jnp.linalg.det(jnp.concatenate((block[..., :1, :], lower), -2))
        result = result.at[..., i, j].set(value).at[..., j, i].set(value)
    return result


def density(C: Array) -> tuple[Array, Array]:
    """Occupation and connected density covariance D."""
    return jnp.linalg.diagonal(C), C * (jnp.eye(C.shape[-1]) - C.mT)


def _dressing(lam: Array, Gamma_p: Array) -> Array:
    gram = lam.mT @ Gamma_p @ lam
    half = jnp.linalg.diagonal(gram) / 2
    return jnp.exp(gram - half[..., :, None] - half[..., None, :])


def energy(K, hopping, F_bar, C, lam, Delta_x, Gamma_b, *, B=0.0):
    """Total S15/S36 energy including vacuum, field B n (no −NB/2).

    Supply signed directed hopping, F_bar=F_z/sqrt(2m) and full blocked
    reference covariance. Subtract sum(Ω)/2 for main Eq. 1 with B=0.
    """
    N = K.shape[-1]
    G, V = lang_firsov(K, -2 * jnp.asarray(F_bar)[..., None, None] * jnp.eye(N), lam)
    n, D = density(C)
    xx, pp = Gamma_b[..., :N, :N], Gamma_b[..., N:, N:]
    kinetic = hopping * _dressing(lam, pp) * string_hopping(C)
    xx = xx + Delta_x[..., :, None] * Delta_x[..., None, :]
    nn = D + n[..., :, None] * n[..., None, :]
    xn = Delta_x[..., :, None] * n[..., None, :]
    return (
        (kinetic + K * xx / 4 + G * xn + V * nn / 2).sum((-2, -1))
        + jnp.linalg.trace(pp) / 4
        + B * n.sum(-1)
    )


def textures(C, lam, Delta_x):
    """S37,38,41: barred displacement, signed CDW, Π[phonon,site]."""
    n, D = density(C)
    stagger = (-1.0) ** (1 + jnp.arange(n.shape[-1]))
    return (
        Delta_x - 2 * (lam @ n[..., None])[..., 0],
        (n * stagger).mean(-1),
        -2 * lam @ D,
    )


def pair_correlations(C, lam, Gamma_b):
    """Main Eq. 6 between disjoint adjacent bonds (also valid at overlap)."""
    pairs = lam[..., 1:] + lam[..., :-1]
    N = C.shape[-1]
    minors = C[..., :-1, :-1] * C[..., 1:, 1:] - C[..., :-1, 1:] * C[..., 1:, :-1]
    return minors * _dressing(pairs, Gamma_b[..., N:, N:])


def structure_factor(C, q):
    """Real part of S44 including disconnected terms; q is a vector."""
    n, D = density(C)
    z = 2 * n - 1
    i = jnp.arange(n.shape[-1])
    kernel = jnp.cos(q[:, None, None] * (i[:, None] - i))
    return (
        jnp.einsum("...ij,qij->...q", 4 * D + z[..., :, None] * z[..., None, :], kernel)
        / i.size
    )


def phonons(omega, M, C, lam, Delta_x, Gamma_b):
    """S42–43 coherent and normal-ordered fluctuation numbers per site."""
    x, _, Pi = textures(C, lam, Delta_x)
    N = x.shape[-1]
    xx = Gamma_b[..., :N, :N] - 2 * Pi @ lam.mT
    pp = Gamma_b[..., N:, N:]
    coherent = omega * (M.mT @ x[..., None])[..., 0] ** 2
    variance = (
        omega * jnp.linalg.diagonal(M.mT @ xx @ M)
        + jnp.linalg.diagonal(M.mT @ pp @ M) / omega
    )
    return coherent.mean(-1) / 4, variance.mean(-1) / 4 - 0.5


def domain_wall(n, positions, center):
    """S46 for occupations n; return the weighted moment, not its square root."""
    return ((positions - center) ** 2 * (1 - abs(2 * n - 1))).sum(-1) / 2
