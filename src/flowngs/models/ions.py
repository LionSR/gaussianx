"""Open spin-Holstein chain, Knörzer et al. (2108.13730v2). Use x64.

Barred site quadratures, [x,p]=2i. Γ_f = ⟨C C†⟩ is the full Nambu covariance
of the Gaussian reference and may be paired, complex or mixed; embed a
number-conserving C_ij = ⟨c_i† c_j⟩ with normal_covariance. Leading batch
axes broadcast. Trial states are dressed by exp(i pᵀ lam n).
"""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import expm

from ..gaussian import fermions, strings
from ..transformations import LangFirsov, lang_firsov
from ..vqs import BosonGaussian, FermionGaussian, NonGaussian, ProductGaussian


def normal_covariance(C: Array) -> Array:
    """Return Γ_f without anomalous blocks from C_ij = ⟨c_i† c_j⟩."""
    I = jnp.eye(C.shape[-1], dtype=C.dtype)
    O = jnp.zeros_like(C)
    return jnp.block([[I - C.mT, O], [O, C]])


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


def _dressing(lam: Array, Gamma_p: Array, Delta_p=None, *, relative=True) -> Array:
    """⟨exp(∓i pᵀ(λ_n ∓ λ_m))⟩: relative for σ⁺_n σ⁻_m, else for σ⁻_n σ⁻_m."""
    gram = lam.mT @ Gamma_p @ lam
    half = jnp.linalg.diagonal(gram) / 2
    sign = -1 if relative else 1
    damping = jnp.exp(-sign * gram - half[..., :, None] - half[..., None, :])
    if Delta_p is None:
        return damping
    phase = (Delta_p[..., None, :] @ lam)[..., 0, :]
    return damping * jnp.exp(1j * (sign * phase[..., :, None] + phase[..., None, :]))


def energy(K, hopping, F_bar, Gamma_f, lam, Delta_R, Gamma_b, *, B=0.0):
    """Total S15/S36 energy including vacuum, field B n (no −NB/2).

    Supply signed directed hopping, F_bar=F_z/sqrt(2m), blocked means
    Delta_R = (Δ_x, Δ_p) and the full blocked reference covariance. The
    anomalous blocks of Γ_f enter the strings and the induced density
    interaction. Subtract sum(Ω)/2 for main Eq. 1 with B=0.
    """
    N = K.shape[-1]
    G, V = lang_firsov(K, -2 * jnp.asarray(F_bar)[..., None, None] * jnp.eye(N), lam)
    n, D = fermions.density_correlations(Gamma_f)
    Delta_x, Delta_p = Delta_R[..., :N], Delta_R[..., N:]
    xx, pp = Gamma_b[..., :N, :N], Gamma_b[..., N:, N:]
    kinetic = hopping * _dressing(lam, pp, Delta_p) * strings.hopping(Gamma_f)
    xx = xx + Delta_x[..., :, None] * Delta_x[..., None, :]
    nn = D + n[..., :, None] * n[..., None, :]
    xn = Delta_x[..., :, None] * n[..., None, :]
    return (
        (kinetic.real + K * xx / 4 + G * xn + V * nn / 2).sum((-2, -1))
        + (jnp.linalg.trace(pp) + (Delta_p**2).sum(-1)) / 4
        + B * n.sum(-1)
    )


class SpinHolstein(NamedTuple):
    """S15 for vqs.NonGaussian states with a transformations.LangFirsov gate.

    hopping is the directed matrix multiplying c_i† P_ij c_j, K the barred
    stiffness and F_bar = F_z/sqrt(2m), all in one energy unit. The zero
    point is included.
    """

    K: Array
    hopping: Array
    F_bar: Array | float
    B: Array | float = 0.0
    sector = "bose_fermi"

    def energy(self, state):
        b = state.reference.bosons
        Gamma_f = state.reference.fermions.Gamma_f
        lam = state.transformation.lam
        return energy(
            self.K,
            self.hopping,
            self.F_bar,
            Gamma_f,
            lam,
            b.Delta_R,
            b.Gamma_b,
            B=self.B,
        )


def slater(orbitals: Array) -> Array:
    """Γ_f of the Slater determinant spanned by the columns of a real (N, N_e) array."""
    Q, _ = jnp.linalg.qr(orbitals)
    return normal_covariance(Q @ Q.mT)


def rotated(Gamma_f: Array, generator: Array) -> Array:
    """Γ_f after the Majorana rotation exp(A − Aᵀ) for a real (2N, 2N) generator A.

    Every pure Gaussian of the same parity, paired or not, is reached from a
    pure reference; the spectrum of a mixed one is preserved.
    """
    O = expm(generator - generator.mT)
    return fermions.nambu_covariance(O @ fermions.majorana_covariance(Gamma_f) @ O.mT)


def trial_state(H: SpinHolstein, Gamma_f: Array, lam: Array, root: Array):
    """Pure state with Γ_pp = root rootᵀ, Γ_xx = Γ_pp⁻¹ and the optimal mean.

    The energy contains Γ_xx only through tr(K Γ_xx) with K > 0, so at fixed
    Γ_pp its minimum over pure covariances has no x–p block. The mean
    Δ_x = 2(2 F̄ K⁻¹ + λ)⟨n⟩ minimizes the quadratic form exactly; it gives
    ⟨x⟩ = 4 F̄ K⁻¹⟨n⟩ for any λ. Unconstrained in Γ_f, lam and root.
    """
    N = lam.shape[-1]
    n, _ = fermions.density_correlations(Gamma_f)
    G, _ = lang_firsov(H.K, -2 * H.F_bar * jnp.eye(N), lam)
    pp = root @ root.T
    O = jnp.zeros_like(pp)
    bosons = BosonGaussian(
        jnp.concatenate((-2 * jnp.linalg.solve(H.K, G @ n), jnp.zeros(N))),
        jnp.block([[jnp.linalg.inv(pp), O], [O, pp]]),
    )
    return NonGaussian(
        ProductGaussian(bosons, FermionGaussian(Gamma_f)), LangFirsov(lam)
    )


def textures(Gamma_f, lam, Delta_x):
    """S37,38,41: barred displacement, signed CDW, Π[phonon,site]."""
    n, D = fermions.density_correlations(Gamma_f)
    stagger = (-1.0) ** (1 + jnp.arange(n.shape[-1]))
    return (
        Delta_x - 2 * (lam @ n[..., None])[..., 0],
        (n * stagger).mean(-1),
        -2 * lam @ D,
    )


def pair_order(Gamma_f, lam, Gamma_b):
    """S39: ⟨σ⁻_m σ⁻_n⟩ with its string and dressing, at zero mean momentum."""
    N = lam.shape[-1]
    dressing = _dressing(lam, Gamma_b[..., N:, N:], relative=False)
    return dressing * strings.pairing(Gamma_f)


def pair_correlations(Gamma_f, lam, Gamma_b):
    """Main Eq. 6, ⟨σ⁺_i σ⁺_{i+1} σ⁻_k σ⁻_{k+1}⟩[i, k], at zero mean momentum.

    Adjacent pairs carry no string: the average is ⟨c_i† c_{i+1}† c_{k+1} c_k⟩
    with its two normal and one anomalous contraction. Overlapping bonds
    are included.
    """
    N = lam.shape[-1]
    C = Gamma_f[..., N:, N:]
    bond = jnp.linalg.diagonal(Gamma_f[..., :N, N:], offset=-1)  # ⟨c_{k+1} c_k⟩
    minors = C[..., :-1, :-1] * C[..., 1:, 1:] - C[..., :-1, 1:] * C[..., 1:, :-1]
    minors = minors + bond.conj()[..., :, None] * bond[..., None, :]
    return minors * _dressing(lam[..., 1:] + lam[..., :-1], Gamma_b[..., N:, N:])


def structure_factor(Gamma_f, q):
    """Real part of S44 including disconnected terms; q is a vector."""
    n, D = fermions.density_correlations(Gamma_f)
    z = 2 * n - 1
    i = jnp.arange(n.shape[-1])
    kernel = jnp.cos(q[:, None, None] * (i[:, None] - i))
    return (
        jnp.einsum("...ij,qij->...q", 4 * D + z[..., :, None] * z[..., None, :], kernel)
        / i.size
    )


def phonons(omega, M, Gamma_f, lam, Delta_x, Gamma_b):
    """S42–43 coherent and normal-ordered fluctuation numbers per site."""
    x, _, Pi = textures(Gamma_f, lam, Delta_x)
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
