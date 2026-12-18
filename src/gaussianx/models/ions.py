r"""Open spin–Holstein chain following Knörzer et al. (`2108.13730v2`).

Uses barred site quadratures with $[x, p] = 2i$ and `x64` precision.
$\Gamma_f = \langle C C^\dagger\rangle$ is the full Nambu covariance of the
Gaussian reference (paired, complex, or mixed); embed a number-conserving
$C_{ij} = \langle c_i^\dagger c_j\rangle$ with `fermions.normal_covariance`.
Leading batch axes broadcast. Trial states are dressed by
$\exp(i \mathbf{p}^{\mathsf{T}} \lambda \mathbf{n})$.
"""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import block_diag, expm, solve_triangular

from ..gaussian import fermions, strings
from ..transformations import LangFirsov, lang_firsov
from ..vqs import BosonGaussian, FermionGaussian, NonGaussian, ProductGaussian


def dipolar(N: int) -> Array:
    r"""Off-diagonal $1/r^3$ interaction matrix (multiply by $+4 J_{\mathrm{dd}}$ for the directed Jordan–Wigner hopping)."""
    i = jnp.arange(N)
    r = abs(i[:, None] - i)
    return (r != 0) / jnp.maximum(r, 1).astype(float) ** 3


def stiffness(N: int, beta_trap: Array, omega_z=1.0, *, coefficient=2.0) -> Array:
    """Ion stiffness matrix: longitudinal S13 by default (`coefficient=2.0`), or transverse S4 with `coefficient=1.0`."""
    A = dipolar(N)
    L = jnp.diag(A.sum(-1)) - A
    return jnp.asarray(omega_z)[..., None, None] ** 2 * (
        jnp.eye(N) + coefficient * jnp.asarray(beta_trap)[..., None, None] * L
    )


def modes(K: Array, mass=1.0) -> tuple[Array, Array, Array]:
    r"""Ascending $\Omega$, orthogonal site-by-mode $M$, and $g$ of S6–7 ($K > 0$)."""
    squared, M = jnp.linalg.eigh(K)
    omega = jnp.sqrt(squared)
    M = M * jnp.where(M[..., :1, :] < 0, -1, 1)
    return omega, M, M / jnp.sqrt(2 * mass * omega)[..., None, :]


def exchange(K: Array, force=1.0, mass=1.0) -> Array:
    """Compute the signed, unnormalized S8 exchange matrix for transverse $K$ with diagonal self-interaction terms removed."""
    return -(force**2 / mass) * jnp.linalg.inv(K) * (1 - jnp.eye(K.shape[-1]))


def displaced_terms(omega: Array, g: Array, F_z: float):
    r"""S9–11: shift $a = \alpha + c$, scalar offset, and coefficients of $\sigma_z$."""
    c = F_z * g.sum(-2) / omega
    return c, -(omega * c**2).sum(-1), -2 * F_z * (g @ c[..., None])[..., 0]


def _dressing(lam: Array, Gamma_p: Array, Delta_p=None, *, relative=True) -> Array:
    r"""$\langle\exp(\mp i \mathbf{p}^{\mathsf{T}}(\boldsymbol{\lambda}_n \mp \boldsymbol{\lambda}_m))\rangle$: relative for $\sigma_n^+ \sigma_m^-$, else for $\sigma_n^- \sigma_m^-$."""
    gram = lam.mT @ Gamma_p @ lam
    half = jnp.linalg.diagonal(gram) / 2
    sign = -1 if relative else 1
    damping = jnp.exp(-sign * gram - half[..., :, None] - half[..., None, :])
    if Delta_p is None:
        return damping
    phase = (Delta_p[..., None, :] @ lam)[..., 0, :]
    return damping * jnp.exp(1j * (sign * phase[..., :, None] + phase[..., None, :]))


def energy(K, hopping, F_bar, Gamma_f, lam, Delta_R, Gamma_b, *, B=0.0):
    r"""Total S15/S36 energy including vacuum, field $B n$ (no $-NB/2$).

    Supply signed directed hopping, $\bar{F} = F_z/\sqrt{2m}$, blocked means
    $\Delta_R = (\Delta_x, \Delta_p)$, and the full blocked reference covariance. The
    anomalous blocks of $\Gamma_f$ enter the strings and the induced density
    interaction. Subtract $\sum \Omega / 2$ for main Eq. (1) with $B = 0$.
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
    r"""S15 for `vqs.NonGaussian` states with a `transformations.LangFirsov` gate.

    `hopping` is the directed matrix multiplying $c_i^\dagger P_{ij} c_j$, $K$ the barred
    stiffness, and $\bar{F} = F_z/\sqrt{2m}$, all in one energy unit. The zero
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
    r"""$\Gamma_f$ of the Slater determinant spanned by the columns of a real $(N, N_e)$ array."""
    Q, _ = jnp.linalg.qr(orbitals)
    return fermions.normal_covariance(Q @ Q.mT)


def rotated(Gamma_f: Array, generator: Array) -> Array:
    r"""$\Gamma_f$ after the Majorana rotation $\exp(A - A^{\mathsf{T}})$ for a real $(2N, 2N)$ generator $A$.

    Every pure Gaussian state of the same parity (paired or number-conserving)
    is reachable from a pure reference; the spectrum of a mixed state is preserved.
    """
    O = expm(generator - generator.mT)
    return fermions.nambu_covariance(O @ fermions.majorana_covariance(Gamma_f) @ O.mT)


def trial_state(H: SpinHolstein, Gamma_f: Array, lam: Array, root: Array):
    r"""Pure state with $\Gamma_{pp} = L L^{\mathsf{T}}$, $\Gamma_{xx} = \Gamma_{pp}^{-1}$ (`root` $= L$), and the optimal mean.

    The energy contains $\Gamma_{xx}$ only through $\mathrm{tr}(K \Gamma_{xx})$ with $K > 0$, so at fixed
    $\Gamma_{pp}$ its minimum over pure covariances has no $x\text{--}p$ block. The mean
    $\Delta_x = 2(2\bar{F} K^{-1} + \lambda)\langle n\rangle$ minimizes the quadratic form exactly; it gives
    $\langle x\rangle = 4\bar{F} K^{-1}\langle n\rangle$ for any $\lambda$. Unconstrained in `Gamma_f`, `lam`, and `root`.
    """
    N = lam.shape[-1]
    n, _ = fermions.density_correlations(Gamma_f)
    G, _ = lang_firsov(H.K, -2 * H.F_bar * jnp.eye(N), lam)
    pp = root @ root.T
    L = jnp.linalg.cholesky(pp)
    inv_L = solve_triangular(L, jnp.eye(N, dtype=pp.dtype), lower=True)
    bosons = BosonGaussian(
        jnp.concatenate((-2 * jnp.linalg.solve(H.K, G @ n), jnp.zeros(N))),
        block_diag(inv_L.T @ inv_L, pp),
    )
    return NonGaussian(
        ProductGaussian(bosons, FermionGaussian(Gamma_f)), LangFirsov(lam)
    )


def textures(Gamma_f, lam, Delta_x):
    r"""S37, S38, S41: barred displacement, signed CDW, $\Pi[\text{phonon}, \text{site}]$."""
    n, D = fermions.density_correlations(Gamma_f)
    stagger = (-1.0) ** (1 + jnp.arange(n.shape[-1]))
    return (
        Delta_x - 2 * (lam @ n[..., None])[..., 0],
        (n * stagger).mean(-1),
        -2 * lam @ D,
    )


def pair_order(Gamma_f, lam, Gamma_b, *, fixed_number: bool = False):
    r"""S39: $\langle\sigma_m^- \sigma_n^-\rangle$ with its string and dressing, at zero mean momentum."""
    N = lam.shape[-1]
    dressing = _dressing(lam, Gamma_b[..., N:, N:], relative=False)
    return dressing * strings.pairing(Gamma_f, fixed_number=fixed_number)


def pair_correlations(Gamma_f, lam, Gamma_b):
    r"""Main Eq. (6), $\langle\sigma_i^+ \sigma_{i+1}^+ \sigma_k^- \sigma_{k+1}^-\rangle_{ik}$, at zero mean momentum.

    Adjacent pairs carry no string: the average is $\langle c_i^\dagger c_{i+1}^\dagger c_{k+1} c_k\rangle$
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
    """Real part of S44 including disconnected terms; $q$ is a vector."""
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


def domain_wall(n, positions, center, *, rms: bool = False):
    r"""Compute the S46 domain-wall width of the occupation profile $n$ around `center`.

    Evaluates the weighted second moment (`2108.13730v2` Eq. S46):

    $$
    W_z = \frac{1}{2} \sum_j (z_j - z_c)^2 \big(1 - |2 n_j - 1|\big).
    $$

    Parameters
    ----------
    n : Array
        Site occupation profile $\langle n_j \rangle$ along the trailing axis.
    positions : Array
        Site coordinates $z_j$ in units of lattice spacing (or physical length).
    center : float or Array
        Domain-wall center coordinate $z_c$.
    rms : bool, optional
        If `False` (default), return literal $W_z$ (units of $\text{length}^2$,
        squared domain-wall width). If `True`, return the root-mean-square width
        $\sqrt{W_z}$ (units of $\text{length}$, matching Fig. S6 plotted units), with a
        zero (not divergent) gradient at a perfectly sharp wall $W_z = 0$.

    Returns
    -------
    Array
        $W_z$ when `rms=False`, or $\sqrt{W_z}$ when `rms=True`.
    """
    wz = ((positions - center) ** 2 * (1 - abs(2 * n - 1))).sum(-1) / 2
    if not rms:
        return wz
    positive = wz > 0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, wz, 1.0)), 0.0)
