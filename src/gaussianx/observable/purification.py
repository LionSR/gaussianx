r"""Gaussian purifications, Entanglement of Purification (EoP), and Complexity of Purification (CoP).

Implements the geometric Lie-group optimization framework of Windt, Jahn, Eisert, and Hackl,
*Local optimization on pure Gaussian state manifolds*, SciPost Phys. **10**, 066 (2021)
(`arXiv:2009.11884`), natively in `gaussianx` blocked quadrature and Majorana conventions
(`NOTATION.md`):

- **Bosons:** blocked $R = (x, p)^{\mathsf{T}}$ with $[R_a, R_b] = 2i\sigma_{ab}$,
  $\sigma = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}$, pure states satisfying
  $\Gamma_b \sigma \Gamma_b = \sigma$, and purifying symplectic group $\mathrm{Sp}(2N_{\mathrm{anc}}, \mathbb{R})$.
- **Fermions:** blocked Majorana $A = (a_1, a_2)^{\mathsf{T}}$ with $\{A_a, A_b\} = 2\delta_{ab}$,
  vacuum $\Gamma_m = -\sigma$, pure states satisfying $\Gamma_m^2 = -I$, and purifying
  orthogonal group $\mathrm{O}(2N_{\mathrm{anc}})$ (both $\det = \pm 1$ connected components).

All spectral objectives (`boson_gaussian_entropy`, `fermion_gaussian_entropy`,
`boson_gaussian_complexity`, `fermion_gaussian_complexity`) carry degeneracy-free analytical
gradients via `@jax.custom_vjp`, and all solvers delegate directly to compiled Layer-3
`gaussianx.minimizers` (`RiemannianCG`, `RiemannianBB`, `RiemannianArmijo`) with exact
Cayley retractions on $\mathrm{Sp}(2m, \mathbb{R})$ and $\mathrm{O}(2m)$.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import expm, solve_triangular
import numpy as np

from ..gaussian import bosons, fermions, metaplectic
from ..geometry.manifolds import polar_retract
from ..minimizers import (
    ManifoldProblem,
    RiemannianArmijo,
    RiemannianBB,
    RiemannianCG,
)


# ---------------------------------------------------------------------------
# Blocked-index embedding helpers
# ---------------------------------------------------------------------------


def _apply_sigma_left(M: Array) -> Array:
    r"""Return $\sigma M$ for blocked $\sigma = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}$."""
    return bosons._apply_sigma(M, axis=-2)


def _apply_sigma_right(M: Array) -> Array:
    r"""Return $M \sigma = -(\sigma M^{\mathsf{T}})^{\mathsf{T}}$ without dense $\sigma$."""
    return -bosons._apply_sigma(M, axis=-1)


def _embed_subsystem_blocked(
    M_anc: Array, n_phys: int, n_anc: int
) -> Array:
    r"""Embed a blocked $(2 N_{\mathrm{anc}}, 2 N_{\mathrm{anc}})$ transformation into blocked $(AB, A'B')$ order.

    Given $M_{\mathrm{anc}} = \begin{pmatrix} A & B \\ C & D \end{pmatrix}$ acting on blocked
    $(x_{A'B'}, p_{A'B'})$ or $(a_{1,A'B'}, a_{2,A'B'})$, builds the full $2(N_{\mathrm{phys}} + N_{\mathrm{anc}})$
    block matrix $I_{AB} \oplus M_{A'B'}$ in global blocked order
    $(x_{AB}, x_{A'B'}, p_{AB}, p_{A'B'})$.
    """
    n_tot = n_phys + n_anc
    dtype = M_anc.dtype
    eye_p = jnp.eye(n_phys, dtype=dtype)
    zero_pa = jnp.zeros((n_phys, n_anc), dtype=dtype)
    zero_ap = jnp.zeros((n_anc, n_phys), dtype=dtype)
    zero_pp = jnp.zeros((n_phys, n_phys), dtype=dtype)

    a = M_anc[:n_anc, :n_anc]
    b = M_anc[:n_anc, n_anc:]
    c = M_anc[n_anc:, :n_anc]
    d = M_anc[n_anc:, n_anc:]

    top_left = jnp.block([[eye_p, zero_pa], [zero_ap, a]])
    top_right = jnp.block([[zero_pp, zero_pa], [zero_ap, b]])
    bot_left = jnp.block([[zero_pp, zero_pa], [zero_ap, c]])
    bot_right = jnp.block([[eye_p, zero_pa], [zero_ap, d]])
    out = jnp.block([[top_left, top_right], [bot_left, bot_right]])
    assert out.shape == (2 * n_tot, 2 * n_tot)
    return out


def transform_ancilla(
    Gamma_pure: Array, M_anc: Array, n_phys: int, n_anc: int
) -> Array:
    r"""Covariance $(I_{AB} \oplus M_{A'B'}) \Gamma_{\mathrm{pure}} (I_{AB} \oplus M_{A'B'})^{\mathsf{T}}$ after a transformation of the ancilla modes.

    With $\Gamma_{\mathrm{pure}}$ from `boson_canonical_purification` or
    `fermion_canonical_purification`, all Gaussian purifications of the same state follow
    from symplectic or orthogonal $M_{A'B'}$, so this is the building block of an objective
    for `trace_purification_descent`. The first `n_phys` modes stay fixed; matrices are in
    blocked order $(x_{AB}, x_{A'B'}, p_{AB}, p_{A'B'})$.
    """
    M_full = _embed_subsystem_blocked(M_anc, n_phys, n_anc)
    return M_full @ Gamma_pure @ M_full.T


def _subblock_aa_indices(n_A: int, n_B: int, n_Ap: int, n_Bp: int) -> Array:
    r"""Blocked indices for subsystem $A \oplus A'$ inside $(A, B, A', B')$."""
    n_phys = n_A + n_B
    n_tot = n_phys + n_Ap + n_Bp
    sites = tuple(range(n_A)) + tuple(range(n_phys, n_phys + n_Ap))
    return bosons._blocked_indices(n_tot, sites)


# ---------------------------------------------------------------------------
# Layer-3 Riemannian Lie-group manifolds: Sp(2m, R) and O(2m)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SymplecticGroupManifold:
    r"""Real symplectic Lie group $\mathrm{Sp}(2m, \mathbb{R})$ in blocked $(x, p)$ order.

    Points are matrices $M \in \mathbb{R}^{2m \times 2m}$ satisfying
    $M \sigma M^{\mathsf{T}} = \sigma$. Tangent vectors at $M$ are represented in ambient
    right-translated form $V = M K$ with $K \in \mathfrak{sp}(2m, \mathbb{R})$
    ($(\sigma K)^{\mathsf{T}} = \sigma K$), equipped with the left-invariant Frobenius
    metric $\langle M K_1, M K_2 \rangle_M = \mathrm{tr}(K_1^{\mathsf{T}} K_2)$.

    Retraction uses the exact symplectic Cayley map (Windt et al. Eq. 153):

    $$
    R_M(\alpha\,M K) = M \left(I - \tfrac{\alpha}{2} K\right)^{-1}\left(I + \tfrac{\alpha}{2} K\right)
    \in \mathrm{Sp}(2m, \mathbb{R}),
    $$

    with optional step-norm clipping (`max_step_norm`) to keep $I - \tfrac{\alpha}{2} K$
    strictly nonsingular and well-conditioned.
    """

    max_step_norm: float = 4.0
    use_expm: bool = False

    @staticmethod
    def project_algebra(A: Array) -> Array:
        r"""Orthogonal projection of $A$ onto $\mathfrak{sp}(2m, \mathbb{R})$: $\frac{1}{2}(A + \sigma A^{\mathsf{T}} \sigma)$."""
        return 0.5 * (A + _apply_sigma_left(_apply_sigma_right(A.mT)))

    @staticmethod
    def _inv(M: Array) -> Array:
        r"""Exact symplectic inverse $M^{-1} = -\sigma M^{\mathsf{T}} \sigma$."""
        return metaplectic._symplectic_inv(M)

    def retract(self, M: Array) -> Array:
        r"""Polar symplectic projection onto $\mathrm{Sp}(2m, \mathbb{R})$."""
        # For M close to Sp(2m), Newton-Schulz symplectic step M <- 0.5*(M + M^{-T})
        # with M^{-T} = -sigma M sigma converges quadratically to M sigma M^T = sigma.
        M_inv_T = -_apply_sigma_left(_apply_sigma_right(M))
        return 0.5 * (M + M_inv_T)

    def riemannian_grad(self, M: Array, euc_grad: Array) -> Array:
        r"""Return Lie-algebra gradient $K \in \mathfrak{sp}(2m, \mathbb{R})$ (tangent stored as left-trivialized $K$)."""
        # We store tangents directly in the left-trivialized Lie algebra K = M^{-1} dM!
        # Directional derivative df(M)[M K] = Tr(euc_grad^T M K) = Tr((M^T euc_grad)^T K).
        A = M.mT @ jnp.real(euc_grad)
        return self.project_algebra(A).astype(M.dtype)

    def inner(self, M: Array, K1: Array, K2: Array) -> Array:
        del M
        return jnp.real(jnp.sum(K1 * K2))

    def transport(self, M: Array, to_M: Array, K: Array) -> Array:
        del M, to_M
        return self.project_algebra(K)

    def retract_step(self, M: Array, K: Array, step: float | Array) -> Array:
        r"""Advance $M \mapsto M\,\mathrm{cayley}(\alpha K)$ (or $M\exp(\alpha K)$) inside $\mathrm{Sp}(2m, \mathbb{R})$."""
        dtype = M.dtype
        K_sp = self.project_algebra(K)
        alpha = jnp.asarray(step, dtype=dtype)
        scaled = alpha * K_sp
        if self.use_expm:
            nrm = jnp.linalg.norm(scaled)
            cap = jnp.asarray(self.max_step_norm, dtype=dtype)
            scaled = jnp.where(nrm > cap, scaled * (cap / jnp.maximum(nrm, 1.0e-30)), scaled)
            return M @ expm(scaled)
        # Keep spectral radius of (scaled / 2) safely below 1 so Cayley is always nonsingular.
        nrm = jnp.linalg.norm(scaled)
        cap = jnp.asarray(min(self.max_step_norm, 1.5), dtype=dtype)
        scaled = jnp.where(nrm > cap, scaled * (cap / jnp.maximum(nrm, 1.0e-30)), scaled)
        eye = jnp.eye(M.shape[-1], dtype=dtype)
        half = 0.5 * scaled
        C = jnp.linalg.solve(eye - half, eye + half)
        return M @ C


@dataclass(frozen=True, slots=True)
class OrthogonalGroupManifold:
    r"""Real orthogonal Lie group $\mathrm{O}(2m)$ in blocked $(a_1, a_2)$ order.

    Points are real orthogonal matrices $M \in \mathrm{O}(2m)$ ($M M^{\mathsf{T}} = I$).
    Left-trivialized tangents $K = M^{\mathsf{T}} \delta M \in \mathfrak{so}(2m)$ are real
    skew-symmetric ($K^{\mathsf{T}} = -K$) with left-invariant metric
    $\langle K_1, K_2 \rangle = \mathrm{tr}(K_1^{\mathsf{T}} K_2)$.

    Retraction uses the exact orthogonal Cayley transform
    $M \mapsto M (I - \tfrac{\alpha}{2} K)^{-1}(I + \tfrac{\alpha}{2} K)$ (which is
    unconditionally nonsingular for every real skew-symmetric $K$ and preserves
    $M M^{\mathsf{T}} = I$ and $\det M = \pm 1$ to machine precision).
    """

    use_expm: bool = False

    @staticmethod
    def project_algebra(A: Array) -> Array:
        r"""Skew-symmetric projection $\frac{1}{2}(A - A^{\mathsf{T}}) \in \mathfrak{so}(2m)$."""
        return 0.5 * (A - A.mT)

    def retract(self, M: Array) -> Array:
        r"""Polar orthogonal projection $M (M^{\mathsf{T}} M)^{-1/2}$."""
        return polar_retract(M)

    def riemannian_grad(self, M: Array, euc_grad: Array) -> Array:
        r"""Return left-trivialized Riemannian gradient $K = \frac{1}{2}(M^{\mathsf{T}} G - G^{\mathsf{T}} M)$."""
        A = M.mT @ jnp.real(euc_grad)
        return self.project_algebra(A).astype(M.dtype)

    def inner(self, M: Array, K1: Array, K2: Array) -> Array:
        del M
        return jnp.real(jnp.sum(K1 * K2))

    def transport(self, M: Array, to_M: Array, K: Array) -> Array:
        del M, to_M
        return self.project_algebra(K)

    def retract_step(self, M: Array, K: Array, step: float | Array) -> Array:
        r"""Advance $M \mapsto M\,\mathrm{cayley}(\alpha K)$ inside the connected component of $\mathrm{O}(2m)$."""
        K_so = self.project_algebra(K)
        alpha = jnp.asarray(step, dtype=M.dtype)
        if self.use_expm:
            return M @ expm(alpha * K_so)
        return M @ fermions.cayley_unitary(K_so, alpha)


# ---------------------------------------------------------------------------
# Canonical minimal / extended Gaussian purifications
# ---------------------------------------------------------------------------


def boson_canonical_purification(
    Gamma_b_AB: Array,
    n_anc: int | None = None,
) -> tuple[Array, Array, Array]:
    r"""Build a pure canonical bosonic Gaussian purification of $\Gamma_{b,AB}$ in blocked $(x, p)$ order.

    Uses the Layer-0 Williamson decomposition $\Gamma_{b,AB} = S \mathrm{diag}(\nu, \nu) S^{\mathsf{T}}$
    (`metaplectic.williamson_decomposition`) with $\nu_i = \cosh(2 r_i) \ge 1$ and correlates
    each mixed mode with an ancillary mode via $\sinh(2 r_i) = \sqrt{\nu_i^2 - 1}$
    (Windt et al., Eq. 105). Any extra ancillary modes ($N_{\mathrm{anc}} > N_{AB}$) are
    initialized in the vacuum ($\Gamma = I$).

    Parameters
    ----------
    Gamma_b_AB : Array
        Symmetric positive-definite blocked covariance matrix of shape `(2*N_AB, 2*N_AB)`.
    n_anc : int or None, optional
        Number of ancillary bosonic modes ($N_{\mathrm{anc}} \ge N_{AB}$). Defaults to $N_{AB}$.

    Returns
    -------
    tuple[Array, Array, Array]
        `(Gamma_b_pure, S_AB, nu)` where `Gamma_b_pure` has shape `(2*(N_AB + n_anc), 2*(N_AB + n_anc))`,
        satisfies $\Gamma_{b,\mathrm{pure}}\sigma\Gamma_{b,\mathrm{pure}} = \sigma$, and restricts
        identically to `Gamma_b_AB` on the first $N_{AB}$ modes.
    """
    G = 0.5 * (Gamma_b_AB + Gamma_b_AB.T)
    n_ab = G.shape[-1] // 2
    n_a = n_ab if n_anc is None else int(n_anc)
    if n_a < n_ab:
        raise ValueError(f"n_anc ({n_a}) must be >= N_AB ({n_ab}) for a general mixed state.")
    S_ab, nu = metaplectic.williamson_decomposition(G)
    nu_c = jnp.maximum(nu, jnp.asarray(1.0, dtype=G.dtype))
    sh = jnp.sqrt(jnp.maximum(nu_c * nu_c - 1.0, jnp.asarray(0.0, dtype=G.dtype)))

    dtype = G.dtype
    n_extra = n_a - n_ab
    # In blocked (x_AB, x_anc, p_AB, p_anc) standard form:
    # X block = [[diag(ch), diag(sh) | 0], [diag(sh)^T, diag(ch) (+) I_extra]]
    # P block = [[diag(ch), -diag(sh) | 0], [-diag(sh)^T, diag(ch) (+) I_extra]]
    # X-P off-diagonal blocks = 0.
    ch_ab = jnp.diag(nu_c)
    sh_mat = jnp.concatenate(
        (jnp.diag(sh), jnp.zeros((n_ab, n_extra), dtype=dtype)), axis=1
    )
    ch_anc = jnp.diag(jnp.concatenate((nu_c, jnp.ones((n_extra,), dtype=dtype))))

    X_std = jnp.block([[ch_ab, sh_mat], [sh_mat.T, ch_anc]])
    P_std = jnp.block([[ch_ab, -sh_mat], [-sh_mat.T, ch_anc]])
    Z_tot = jnp.zeros_like(X_std)
    G_std = jnp.block([[X_std, Z_tot], [Z_tot, P_std]])

    # Apply S_ab (+) I_anc in blocked order!
    S_ab_emb = _embed_phys_blocked(S_ab, n_ab, n_a)
    G_pure = S_ab_emb @ G_std @ S_ab_emb.T
    G_pure = 0.5 * (G_pure + G_pure.T)
    return G_pure, S_ab, nu_c


def _embed_phys_blocked(M_phys: Array, n_phys: int, n_anc: int) -> Array:
    r"""Embed a blocked $(2 N_{\mathrm{phys}}, 2 N_{\mathrm{phys}})$ matrix as $M_{\mathrm{phys}} \oplus I_{\mathrm{anc}}$ in blocked order."""
    dtype = M_phys.dtype
    eye_a = jnp.eye(n_anc, dtype=dtype)
    zero_pa = jnp.zeros((n_phys, n_anc), dtype=dtype)
    zero_ap = jnp.zeros((n_anc, n_phys), dtype=dtype)
    zero_aa = jnp.zeros((n_anc, n_anc), dtype=dtype)

    a = M_phys[:n_phys, :n_phys]
    b = M_phys[:n_phys, n_phys:]
    c = M_phys[n_phys:, :n_phys]
    d = M_phys[n_phys:, n_phys:]

    tl = jnp.block([[a, zero_pa], [zero_ap, eye_a]])
    tr = jnp.block([[b, zero_pa], [zero_ap, zero_aa]])
    bl = jnp.block([[c, zero_pa], [zero_ap, zero_aa]])
    br = jnp.block([[d, zero_pa], [zero_ap, eye_a]])
    return jnp.block([[tl, tr], [bl, br]])


def fermion_canonical_purification(
    Gamma_m_AB: Array,
    n_anc: int | None = None,
) -> tuple[Array, Array, Array]:
    r"""Build a pure canonical fermionic Gaussian purification of $\Gamma_{m,AB}$ in blocked $(a_1, a_2)$ order.

    Uses `metaplectic.majorana_schur_decomposition` to write
    $\Gamma_{m,AB} = O (-\sigma \mathrm{diag}(\lambda, \lambda)) O^{\mathsf{T}}$ with
    $\lambda_i = \cos(2 r_i) \in [0, 1]$, then pairs each physical mode with an ancillary
    mode using $\sin(2 r_i) = \sqrt{1 - \lambda_i^2}$ (Windt et al., Eq. 105). Any extra
    ancillary modes ($N_{\mathrm{anc}} > N_{AB}$) are placed in the vacuum ($\Gamma_m = -\sigma$).

    Parameters
    ----------
    Gamma_m_AB : Array
        Real skew-symmetric blocked Majorana covariance of shape `(2*N_AB, 2*N_AB)` with
        $0 \le -\Gamma_{m,AB}^2 \le I$.
    n_anc : int or None, optional
        Number of ancillary fermionic modes ($N_{\mathrm{anc}} \ge N_{AB}$). Defaults to $N_{AB}$.

    Returns
    -------
    tuple[Array, Array, Array]
        `(Gamma_m_pure, O_AB, lam)` where `Gamma_m_pure` satisfies $\Gamma_{m,\mathrm{pure}}^2 = -I$,
        $\Gamma_{m,\mathrm{pure}}^{\mathsf{T}} = -\Gamma_{m,\mathrm{pure}}$, and restricts identically
        to `Gamma_m_AB` on the first $N_{AB}$ modes.
    """
    G = 0.5 * (Gamma_m_AB - Gamma_m_AB.T)
    n_ab = G.shape[-1] // 2
    n_a = n_ab if n_anc is None else int(n_anc)
    if n_a < n_ab:
        raise ValueError(f"n_anc ({n_a}) must be >= N_AB ({n_ab}) for a general mixed state.")
    O_ab, lam = metaplectic.majorana_schur_decomposition(G)
    lam_c = jnp.clip(lam, jnp.asarray(0.0, dtype=G.dtype), jnp.asarray(1.0, dtype=G.dtype))
    s_vec = jnp.sqrt(jnp.maximum(1.0 - lam_c * lam_c, jnp.asarray(0.0, dtype=G.dtype)))

    dtype = G.dtype
    n_extra = n_a - n_ab
    # In blocked (a1_AB, a1_anc, a2_AB, a2_anc) order:
    # For each pair (phys i, anc i):
    # Gamma_m = [[0, B], [-B^T, 0]] where B = [[ -c_i, -s_i ], [ +s_i, -c_i ]] is orthogonal!
    # Check: B B^T = [[c^2+s^2, 0], [0, s^2+c^2]] = I -> Gamma_m^2 = -I!
    # Top-left physical block has -c_i on (a1, a2), matching -sigma diag(lam, lam) at lam=1!
    c_ab = -jnp.diag(lam_c)
    s_mat = jnp.concatenate(
        (jnp.diag(s_vec), jnp.zeros((n_ab, n_extra), dtype=dtype)), axis=1
    )
    c_anc = -jnp.diag(jnp.concatenate((lam_c, jnp.ones((n_extra,), dtype=dtype))))

    B_std = jnp.block([[c_ab, -s_mat], [s_mat.T, c_anc]])
    Z_tot = jnp.zeros_like(B_std)
    G_std = jnp.block([[Z_tot, B_std], [-B_std.T, Z_tot]])

    O_ab_emb = _embed_phys_blocked(O_ab, n_ab, n_a)
    G_pure = O_ab_emb @ G_std @ O_ab_emb.T
    G_pure = 0.5 * (G_pure - G_pure.T)
    return G_pure, O_ab, lam_c


# ---------------------------------------------------------------------------
# Degeneracy-free smooth spectral objectives (EoP & CoP) with @jax.custom_vjp
# ---------------------------------------------------------------------------


@jax.custom_vjp
def boson_gaussian_entropy(Gamma_b: Array) -> Array:
    r"""Degeneracy-free bosonic Gaussian von Neumann entropy $S(\Gamma_b)$ in nats.

    Evaluates $S = \sum_{k=1}^N \big[\frac{\nu_k + 1}{2}\ln\frac{\nu_k + 1}{2} - \frac{\nu_k - 1}{2}\ln\frac{\nu_k - 1}{2}\big]$
    from the symplectic eigenvalues $\nu_k \ge 1$ of $i\sigma\Gamma_b$, with an analytical
    degeneracy-free reverse-mode gradient (Windt et al., Eq. 171) free of $1/(\nu_i - \nu_j)$
    poles.
    """
    G = 0.5 * (Gamma_b + Gamma_b.mT)
    n = G.shape[-1] // 2
    L = jnp.linalg.cholesky(G)
    H = 1j * (L.mT @ _apply_sigma_left(L))
    nu = jnp.linalg.eigvalsh(H)[..., n:]
    eps = jnp.asarray(1.0e-14 if G.dtype == jnp.float64 else 1.0e-6, dtype=G.dtype)
    occ = jnp.maximum(0.5 * (nu - 1.0), jnp.asarray(0.0, dtype=G.dtype))
    safe_occ = jnp.where(occ > eps, occ, jnp.asarray(1.0, dtype=G.dtype))
    terms = jnp.where(
        occ > eps,
        jnp.log1p(occ) + occ * jnp.log1p(1.0 / safe_occ),
        jnp.asarray(0.0, dtype=G.dtype),
    )
    return jnp.sum(terms, axis=-1)


def _boson_entropy_fwd(Gamma_b: Array):
    G = 0.5 * (Gamma_b + Gamma_b.mT)
    n = G.shape[-1] // 2
    L = jnp.linalg.cholesky(G)
    H = 1j * (L.mT @ _apply_sigma_left(L))
    evals, U = jnp.linalg.eigh(H)
    nu = evals[..., n:]
    eps = jnp.asarray(1.0e-14 if G.dtype == jnp.float64 else 1.0e-6, dtype=G.dtype)
    occ = jnp.maximum(0.5 * (nu - 1.0), jnp.asarray(0.0, dtype=G.dtype))
    safe_occ = jnp.where(occ > eps, occ, jnp.asarray(1.0, dtype=G.dtype))
    val = jnp.sum(
        jnp.where(
            occ > eps,
            jnp.log1p(occ) + occ * jnp.log1p(1.0 / safe_occ),
            jnp.asarray(0.0, dtype=G.dtype),
        ),
        axis=-1,
    )
    return val, (L, nu, U[..., :, n:])


def _boson_entropy_bwd(res, g_out: Array):
    L, nu, U_pos = res
    dtype = L.dtype
    eps = jnp.asarray(1.0e-13 if dtype == jnp.float64 else 1.0e-6, dtype=dtype)
    nu_safe = jnp.maximum(nu, jnp.asarray(1.0, dtype=dtype) + eps)
    # Exact gradient: G_grad = L^{-T} [ (1/2) Re( U_+ diag(nu * ln((nu+1)/(nu-1))) U_+^H ) ] L^{-1}
    w = 0.5 * nu_safe * jnp.log((nu_safe + 1.0) / (nu_safe - 1.0))
    # Suppress diverging slope at numerically pure modes (nu == 1 to machine precision)
    w = jnp.where(nu > 1.0 + 0.5 * eps, w, jnp.asarray(0.0, dtype=dtype))
    M_mid = jnp.real((U_pos * w[..., None, :]) @ U_pos.conj().mT)
    M_mid = 0.5 * (M_mid + M_mid.mT)
    n2 = L.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n2, dtype=dtype), L.shape)
    Linv = solve_triangular(L, eye, lower=True)
    grad_G = Linv.mT @ M_mid @ Linv
    grad_G = 0.5 * (grad_G + grad_G.mT)
    g_scale = g_out[..., None, None] if g_out.ndim > 0 else g_out
    return (g_scale * grad_G,)


boson_gaussian_entropy.defvjp(_boson_entropy_fwd, _boson_entropy_bwd)


@jax.custom_vjp
def fermion_gaussian_entropy(Gamma_m: Array) -> Array:
    r"""Degeneracy-free fermionic Gaussian von Neumann entropy $S(\Gamma_m)$ in nats.

    Evaluates $S = -\mathrm{tr}(D \ln D)$ for $D = \frac{1}{2}(I + i \Gamma_m)$
    (Windt et al., Eq. 170), with exact degeneracy-free reverse-mode gradient
    $dS = -\mathrm{tr}(dD \ln D)$ (Eq. 171).
    """
    G = 0.5 * (Gamma_m - Gamma_m.mT)
    n2 = G.shape[-1]
    D = 0.5 * (jnp.eye(n2, dtype=G.dtype) + 1j * G)
    p = jnp.linalg.eigvalsh(D)
    eps = jnp.asarray(1.0e-15 if G.dtype == jnp.float64 else 1.0e-7, dtype=G.dtype)
    p_c = jnp.clip(p, jnp.asarray(0.0, dtype=G.dtype), jnp.asarray(1.0, dtype=G.dtype))
    safe_p = jnp.where(p_c > eps, p_c, jnp.asarray(1.0, dtype=G.dtype))
    return -jnp.sum(jnp.where(p_c > eps, p_c * jnp.log(safe_p), 0.0), axis=-1)


def _fermion_entropy_fwd(Gamma_m: Array):
    G = 0.5 * (Gamma_m - Gamma_m.mT)
    n2 = G.shape[-1]
    D = 0.5 * (jnp.eye(n2, dtype=G.dtype) + 1j * G)
    p, U = jnp.linalg.eigh(D)
    eps = jnp.asarray(1.0e-15 if G.dtype == jnp.float64 else 1.0e-7, dtype=G.dtype)
    p_c = jnp.clip(p, jnp.asarray(0.0, dtype=G.dtype), jnp.asarray(1.0, dtype=G.dtype))
    safe_p = jnp.where(p_c > eps, p_c, jnp.asarray(1.0, dtype=G.dtype))
    val = -jnp.sum(jnp.where(p_c > eps, p_c * jnp.log(safe_p), 0.0), axis=-1)
    return val, (p_c, U)


def _fermion_entropy_bwd(res, g_out: Array):
    p_c, U = res
    dtype = p_c.dtype
    eps = jnp.asarray(1.0e-14 if dtype == jnp.float64 else 1.0e-6, dtype=dtype)
    p_safe = jnp.clip(p_c, eps, jnp.asarray(1.0, dtype=dtype) - eps)
    # dS = -Tr(dD log D) = -(i/2) Tr(dGamma_m log D) = (1/2) Tr(dGamma_m Im(log D))
    # Since Tr(G_grad^T dGamma_m) = -Tr(G_grad dGamma_m) for skew-symmetric dGamma_m:
    # Let logD = U diag(log p) U^H (Hermitian, so Im(logD) is real skew-symmetric).
    # Then dS = -(i/2) sum_{ab} dG_{ab} (logD)_{ba} = (1/2) sum_{ab} dG_{ab} Im(logD)_{ba}
    #         = -(1/2) sum_{ab} dG_{ab} Im(logD)_{ab} => grad_G = -(1/2) Im(logD)!
    w = jnp.where((p_c > 0.5 * eps) & (p_c < 1.0 - 0.5 * eps), jnp.log(p_safe), 0.0)
    logD = (U * w[..., None, :]) @ U.conj().mT
    grad_G = -0.5 * jnp.imag(logD)
    grad_G = 0.5 * (grad_G - grad_G.mT)
    g_scale = g_out[..., None, None] if g_out.ndim > 0 else g_out
    return (g_scale * grad_G,)


fermion_gaussian_entropy.defvjp(_fermion_entropy_fwd, _fermion_entropy_bwd)


@jax.custom_vjp
def boson_gaussian_complexity_sq(Gamma_b_T: Array, Gamma_b_R: Array) -> Array:
    r"""Squared bosonic Nielsen circuit complexity $\mathcal{C}^2 = \frac{1}{8}\mathrm{tr}\log^2(\Delta)$ (Eq. 180).

    For pure bosonic states with $\Delta = -J_T J_R = \Gamma_{b,T} \Gamma_{b,R}^{-1}$,
    reduces to the real symmetric positive-definite spectrum of
    $M = L_R^{-1} \Gamma_{b,T} L_R^{-\mathsf{T}}$ ($\Gamma_{b,R} = L_R L_R^{\mathsf{T}}$):
    $\mathcal{C}^2 = \frac{1}{8}\sum_k (\ln \lambda_k)^2$.
    """
    G_T = 0.5 * (Gamma_b_T + Gamma_b_T.mT)
    G_R = 0.5 * (Gamma_b_R + Gamma_b_R.mT)
    L_R = jnp.linalg.cholesky(G_R)
    n2 = G_R.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n2, dtype=G_R.dtype), G_R.shape)
    L_inv = solve_triangular(L_R, eye, lower=True)
    M = L_inv @ G_T @ L_inv.mT
    M = 0.5 * (M + M.mT)
    lam = jnp.maximum(jnp.linalg.eigvalsh(M), jnp.asarray(1.0e-30, dtype=G_R.dtype))
    log_lam = jnp.log(lam)
    return jnp.sum(log_lam * log_lam, axis=-1) / 8.0


def _boson_cop_sq_fwd(Gamma_b_T: Array, Gamma_b_R: Array):
    G_T = 0.5 * (Gamma_b_T + Gamma_b_T.mT)
    G_R = 0.5 * (Gamma_b_R + Gamma_b_R.mT)
    L_R = jnp.linalg.cholesky(G_R)
    n2 = G_R.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n2, dtype=G_R.dtype), G_R.shape)
    L_inv = solve_triangular(L_R, eye, lower=True)
    M = L_inv @ G_T @ L_inv.mT
    M = 0.5 * (M + M.mT)
    lam, U = jnp.linalg.eigh(M)
    lam = jnp.maximum(lam, jnp.asarray(1.0e-30, dtype=G_R.dtype))
    log_lam = jnp.log(lam)
    val = jnp.sum(log_lam * log_lam, axis=-1) / 8.0
    return val, (G_T, L_inv, lam, log_lam, U)


def _boson_cop_sq_bwd(res, g_out: Array):
    G_T, L_inv, lam, log_lam, U = res
    # d(C^2) = (1/4) Tr(log(Delta) Delta^{-1} dDelta)
    # With Delta = G_T G_R^{-1}:
    #   d_T(C^2) = (1/4) Tr( L_inv^T (U diag(log(lam)/lam) U^T) L_inv dG_T )
    #   d_R(C^2) = -(1/4) Tr( G_R^{-1} log(Delta) dG_R ) = -(1/4) Tr( L_inv^T (U diag(log(lam)) U^T) L_inv dG_R )
    # Check: Delta = L_R M L_R^{-1}, so G_R^{-1} log(Delta) = L_R^{-T} L_R^{-1} L_R log(M) L_R^{-1} = L_inv^T log(M) L_inv!
    w_T = 0.25 * (log_lam / lam)
    mid_T = (U * w_T[..., None, :]) @ U.mT
    grad_T = L_inv.mT @ mid_T @ L_inv
    grad_T = 0.5 * (grad_T + grad_T.mT)

    w_R = -0.25 * log_lam
    mid_R = (U * w_R[..., None, :]) @ U.mT
    grad_R = L_inv.mT @ mid_R @ L_inv
    grad_R = 0.5 * (grad_R + grad_R.mT)

    g_scale = g_out[..., None, None] if g_out.ndim > 0 else g_out
    return (g_scale * grad_T, g_scale * grad_R)


boson_gaussian_complexity_sq.defvjp(_boson_cop_sq_fwd, _boson_cop_sq_bwd)


def boson_gaussian_complexity(Gamma_b_T: Array, Gamma_b_R: Array) -> Array:
    r"""Bosonic Gaussian circuit complexity $\mathcal{C}(\Gamma_{b,T}, \Gamma_{b,R}) = \sqrt{\frac{1}{8}\mathrm{tr}\log^2(\Gamma_{b,T}\Gamma_{b,R}^{-1})}$ (Eq. 180)."""
    return jnp.sqrt(jnp.maximum(boson_gaussian_complexity_sq(Gamma_b_T, Gamma_b_R), 0.0))


def _so_matrix_log(Delta: Array) -> Array:
    r"""Exact principal real skew-symmetric logarithm $\log(\Delta) \in \mathfrak{so}(2N)$ via Cayley + `eigh`.

    Works identically on CPU, CUDA, and ROCm with zero nonsymmetric complex eigensolvers,
    handling degenerate angles and $\theta \to 0, \pi$ cleanly.
    """
    n = Delta.shape[-1]
    dtype = Delta.dtype
    C = 0.5 * (Delta + Delta.mT)
    evals_c, V_c = jnp.linalg.eigh(C)
    D_v = V_c.mT @ Delta @ V_c
    keep = evals_c >= jnp.asarray(-1.0 + 1.0e-10, dtype=dtype)
    mask2 = keep[..., :, None] & keep[..., None, :]
    eye = jnp.broadcast_to(jnp.eye(n, dtype=dtype), Delta.shape)
    D_reg = jnp.where(mask2, D_v, eye)
    # Cayley transform Y = (D_reg - I)(D_reg + I)^{-1} is real skew-symmetric;
    # i Y is Hermitian with eigenvalues tan(theta_k / 2).
    Y = jnp.linalg.solve((D_reg + eye).mT, (D_reg - eye).mT).mT
    Y = 0.5 * (Y - Y.mT)
    t_vals, U = jnp.linalg.eigh(1j * Y)
    theta_reg = 2.0 * jnp.arctan(t_vals)
    L_reg = jnp.real((-1j * U * theta_reg[..., None, :]) @ U.conj().mT)
    L_reg = 0.5 * (L_reg - L_reg.mT)
    L_full = V_c @ L_reg @ V_c.mT
    return 0.5 * (L_full - L_full.mT)


@jax.custom_vjp
def fermion_gaussian_complexity_sq(Gamma_m_T: Array, Gamma_m_R: Array) -> Array:
    r"""Squared fermionic Nielsen circuit complexity $\mathcal{C}^2 = -\frac{1}{8}\mathrm{tr}\log^2(\Delta)$ (Eq. 180).

    For pure fermionic states ($\Gamma_m^2 = -I$), the relative covariance
    $\Delta = -\Gamma_{m,T}\Gamma_{m,R} = \Gamma_{m,T}\Gamma_{m,R}^{\mathsf{T}} \in \mathrm{SO}(2N)$
    has eigenvalues $e^{\pm i\theta_k}$ with $2\sin(|\theta_k|/2) = \sigma_k(\Delta - I)$.
    Evaluates $\mathcal{C}^2 = \frac{1}{8}\sum_{k=1}^{2N} \theta_k^2$ to full machine precision
    even as $\theta_k \to 0$, with exact analytical reverse-mode gradient
    $d\mathcal{C}^2 = -\frac{1}{4}\mathrm{tr}(\log(\Delta)\,\Delta^{\mathsf{T}}\,d\Delta)$.
    """
    Delta = -(Gamma_m_T @ Gamma_m_R)
    n = Delta.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n, dtype=Delta.dtype), Delta.shape)
    s = jnp.linalg.svd(Delta - eye, compute_uv=False)
    theta = 2.0 * jnp.arcsin(jnp.clip(0.5 * s, 0.0, 1.0))
    return jnp.sum(theta * theta, axis=-1) / 8.0


def _fermion_cop_sq_fwd(Gamma_m_T: Array, Gamma_m_R: Array):
    Delta = -(Gamma_m_T @ Gamma_m_R)
    n = Delta.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n, dtype=Delta.dtype), Delta.shape)
    s = jnp.linalg.svd(Delta - eye, compute_uv=False)
    theta = 2.0 * jnp.arcsin(jnp.clip(0.5 * s, 0.0, 1.0))
    val = jnp.sum(theta * theta, axis=-1) / 8.0
    return val, (Gamma_m_T, Gamma_m_R, Delta)


def _fermion_cop_sq_bwd(res, g_out: Array):
    Gamma_m_T, Gamma_m_R, Delta = res
    L = _so_matrix_log(Delta)
    # d(C^2) = -(1/4) Tr(L Delta^T dDelta) = Tr( (-(1/4) Delta L^T)^T dDelta ) = Tr((+0.25 Delta L)^T dDelta)
    G_Delta = 0.25 * (Delta @ L)
    # Delta = -Gamma_m_T @ Gamma_m_R => dDelta = -dG_T G_R - G_T dG_R
    grad_T = -(G_Delta @ Gamma_m_R.mT)
    grad_T = 0.5 * (grad_T - grad_T.mT)
    grad_R = -(Gamma_m_T.mT @ G_Delta)
    grad_R = 0.5 * (grad_R - grad_R.mT)
    g_scale = g_out[..., None, None] if g_out.ndim > 0 else g_out
    return (g_scale * grad_T, g_scale * grad_R)


fermion_gaussian_complexity_sq.defvjp(_fermion_cop_sq_fwd, _fermion_cop_sq_bwd)


def fermion_gaussian_complexity(Gamma_m_T: Array, Gamma_m_R: Array) -> Array:
    r"""Fermionic Gaussian circuit complexity $\mathcal{C}(\Gamma_{m,T}, \Gamma_{m,R}) = \sqrt{-\frac{1}{8}\mathrm{tr}\log^2(-\Gamma_{m,T}\Gamma_{m,R})}$ (Eq. 180)."""
    return jnp.sqrt(jnp.maximum(fermion_gaussian_complexity_sq(Gamma_m_T, Gamma_m_R), 0.0))


# ---------------------------------------------------------------------------
# Purification result PyTree & random group-element samplers
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class PurificationResult:
    r"""Result of Riemannian optimization on a Gaussian purification manifold.

    Attributes
    ----------
    value : Array
        Best objective value (EoP in nats, or CoP $\mathcal{C}$) across all restarts.
    M_opt : Array
        Optimal ancillary group transformation $M_{A'B'} \in \mathrm{Sp}(2N_{\mathrm{anc}}, \mathbb{R})$
        or $\mathrm{O}(2N_{\mathrm{anc}})$ in blocked order.
    Gamma_pure : Array
        Optimal purified covariance matrix $\Gamma_{b,\mathrm{pure}}$ or $\Gamma_{m,\mathrm{pure}}$
        in global blocked order $(A, B, A', B')$.
    residual : Array
        Final Riemannian gradient norm at `M_opt`.
    steps : Array
        Iteration count of the winning restart.
    converged : Array
        Boolean convergence flag of the winning restart.
    all_values : Array
        Array of final objective values across all restarts (shape `(n_restarts,)`).
    """

    value: Array
    M_opt: Array
    Gamma_pure: Array
    residual: Array
    steps: Array
    converged: Array
    all_values: Array


def _sample_sp_starts(
    key: Array,
    n_anc: int,
    n_restarts: int,
    scale: float,
    dtype,
) -> Array:
    r"""Generate `(n_restarts, 2*n_anc, 2*n_anc)` starting points in $\mathrm{Sp}(2N_{\mathrm{anc}}, \mathbb{R})$ (first = identity)."""
    m2 = 2 * n_anc
    eye = jnp.eye(m2, dtype=dtype)
    if n_restarts <= 1:
        return eye[None, :, :]
    raw = jax.random.normal(key, (n_restarts - 1, m2, m2), dtype=dtype)
    # Project onto sp(2 n_anc) and exponentiate
    K = jax.vmap(SymplecticGroupManifold.project_algebra)(raw)
    norms = jnp.linalg.norm(K, axis=(-2, -1), keepdims=True)
    K = K * (jnp.asarray(scale, dtype=dtype) / jnp.maximum(norms, 1.0e-12))
    Ms = jax.vmap(expm)(K)
    return jnp.concatenate((eye[None, :, :], Ms), axis=0)


def _sample_o_starts(
    key: Array,
    n_anc: int,
    n_restarts: int,
    scale: float,
    dtype,
    *,
    include_reflections: bool = True,
) -> Array:
    r"""Generate `(n_restarts, 2*n_anc, 2*n_anc)` starting points in $\mathrm{O}(2N_{\mathrm{anc}})$ covering both $\det = \pm 1$ components."""
    m2 = 2 * n_anc
    eye = jnp.eye(m2, dtype=dtype)
    refl = eye.at[0, 0].set(jnp.asarray(-1.0, dtype=dtype))
    if n_restarts <= 1:
        return eye[None, :, :]
    raw = jax.random.normal(key, (n_restarts, m2, m2), dtype=dtype)
    K = jax.vmap(OrthogonalGroupManifold.project_algebra)(raw)
    norms = jnp.linalg.norm(K, axis=(-2, -1), keepdims=True)
    K = K * (jnp.asarray(scale, dtype=dtype) / jnp.maximum(norms, 1.0e-12))
    Ms = jax.vmap(expm)(K)
    Ms = Ms.at[0].set(eye)
    if include_reflections and n_restarts >= 2:
        Ms = Ms.at[1].set(refl)
        # Flip determinant on odd-indexed restarts so both O(2m) components are sampled evenly.
        odd_mask = (jnp.arange(n_restarts) % 2) == 1
        Ms_flipped = Ms @ refl
        Ms = jnp.where(odd_mask[:, None, None], Ms_flipped, Ms)
    return Ms


def _build_minimizer(
    method: Literal["rcg", "rbb", "armijo"],
    tol: float,
    max_steps: int,
):
    if method == "rcg":
        return RiemannianCG(gtol=tol, max_steps=max_steps, alpha0=1.0, alpha_max=8.0, restart_every=20)
    if method == "rbb":
        return RiemannianBB(tol=tol, max_steps=max_steps, alpha0=0.5, alpha_max=6.0, history=6)
    if method == "armijo":
        return RiemannianArmijo(tol=tol, max_steps=max_steps, dt=0.5, dt_max=4.0, max_backtracks=12)
    raise ValueError(f"Unknown method {method!r}; expected 'rcg', 'rbb', or 'armijo'.")


def _run_multistart(
    manifold,
    obj_fn,
    M_starts: Array,
    *,
    method: Literal["rcg", "rbb", "armijo"],
    tol: float,
    max_steps: int,
):
    r"""Compile and `vmap` a Layer-3 Riemannian minimizer across `M_starts`."""
    problem = ManifoldProblem.from_manifold(manifold, obj_fn)
    solver = _build_minimizer(method, tol=tol, max_steps=max_steps)

    def _solve_one(M0: Array):
        return solver.minimize(problem, M0)

    return jax.jit(jax.vmap(_solve_one))(M_starts)


# ---------------------------------------------------------------------------
# High-level Gaussian EoP & CoP solvers
# ---------------------------------------------------------------------------


def gaussian_eop_boson(
    Gamma_b_AB: Array,
    n_A: int,
    n_B: int,
    n_Ap: int | None = None,
    n_Bp: int | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 0.6,
    method: Literal["rcg", "rbb", "armijo"] = "rcg",
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
    use_expm: bool = False,
) -> PurificationResult:
    r"""Compute bosonic Gaussian Entanglement of Purification (EoP) on $\mathrm{Sp}(2N_{A'B'}, \mathbb{R})$.

    Minimizes $S(\Gamma_{b,AA'})$ over pure Gaussian purifications
    $\Gamma_{b,\mathrm{pure}}(M) = (I_{AB} \oplus M) \Gamma_{b,0} (I_{AB} \oplus M)^{\mathsf{T}}$
    with $M \in \mathrm{Sp}(2(N_{A'} + N_{B'}), \mathbb{R})$ using compiled multi-start
    Riemannian optimization (`RiemannianCG`, `RiemannianBB`, or `RiemannianArmijo`).

    Parameters
    ----------
    Gamma_b_AB : Array
        Mixed bosonic covariance matrix of subsystem $AB$ in blocked $(x_A, x_B, p_A, p_B)$ order.
    n_A, n_B : int
        Mode counts in physical subsystems $A$ and $B$.
    n_Ap, n_Bp : int or None, optional
        Mode counts in purifying subsystems $A'$ and $B'$. Default to `n_A` and `n_B`
        (minimal purification of Conjecture 2).
    n_restarts : int, default=8
        Number of parallel `vmap` restarts (first restart starts at the canonical purification).
    init_scale : float, default=0.6
        Frobenius scale of random $\mathfrak{sp}(2N_{\mathrm{anc}}, \mathbb{R})$ perturbations.
    method : {'rcg', 'rbb', 'armijo'}, default='rcg'
        Compiled Layer-3 Riemannian solver.
    tol : float, default=1e-10
        Gradient-norm stopping tolerance.
    max_steps : int, default=400
        Maximum iterations per restart.
    seed : int, default=0
        PRNG seed for multi-start perturbations.
    use_expm : bool, default=False
        Use exact `expm` instead of the Cayley retraction (Eq. 153).

    Returns
    -------
    PurificationResult
        Optimal EoP in nats, optimal $M_{A'B'} \in \mathrm{Sp}(2N_{\mathrm{anc}}, \mathbb{R})$,
        purified covariance $\Gamma_{b,\mathrm{pure}}$, and solver diagnostics.
    """
    n_phys = n_A + n_B
    if Gamma_b_AB.shape != (2 * n_phys, 2 * n_phys):
        raise ValueError(
            f"Expected Gamma_b_AB shape ({2 * n_phys}, {2 * n_phys}), got {Gamma_b_AB.shape}."
        )
    n_ap = n_A if n_Ap is None else int(n_Ap)
    n_bp = n_B if n_Bp is None else int(n_Bp)
    n_anc = n_ap + n_bp
    if n_anc < n_phys:
        raise ValueError(f"Total ancillary modes {n_anc} must be >= n_A + n_B = {n_phys}.")

    G_pure0, _, _ = boson_canonical_purification(Gamma_b_AB, n_anc=n_anc)
    idx_aa = _subblock_aa_indices(n_A, n_B, n_ap, n_bp)

    def obj_fn(M_anc: Array) -> Array:
        G_full = transform_ancilla(G_pure0, M_anc, n_phys, n_anc)
        G_aa = G_full[idx_aa, :][:, idx_aa]
        return boson_gaussian_entropy(G_aa)

    manifold = SymplecticGroupManifold(use_expm=use_expm)
    M_starts = _sample_sp_starts(
        jax.random.PRNGKey(seed), n_anc, n_restarts, init_scale, G_pure0.dtype
    )
    res = _run_multistart(manifold, obj_fn, M_starts, method=method, tol=tol, max_steps=max_steps)
    best_i = jnp.argmin(res.objective)
    M_opt = res.value[best_i]
    G_opt = transform_ancilla(G_pure0, M_opt, n_phys, n_anc)
    G_opt = 0.5 * (G_opt + G_opt.T)
    return PurificationResult(
        value=res.objective[best_i],
        M_opt=M_opt,
        Gamma_pure=G_opt,
        residual=res.residual[best_i],
        steps=res.steps[best_i],
        converged=res.converged[best_i],
        all_values=res.objective,
    )


def gaussian_eop_fermion(
    Gamma_m_AB: Array,
    n_A: int,
    n_B: int,
    n_Ap: int | None = None,
    n_Bp: int | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 1.0,
    method: Literal["rcg", "rbb", "armijo"] = "rcg",
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
    include_reflections: bool = True,
    use_expm: bool = False,
) -> PurificationResult:
    r"""Compute fermionic Gaussian Entanglement of Purification (EoP) on $\mathrm{O}(2N_{A'B'})$.

    Minimizes $S(\Gamma_{m,AA'})$ over pure fermionic Gaussian purifications
    $\Gamma_{m,\mathrm{pure}}(M) = (I_{AB} \oplus M) \Gamma_{m,0} (I_{AB} \oplus M)^{\mathsf{T}}$
    with $M \in \mathrm{O}(2(N_{A'} + N_{B'}))$. When `include_reflections=True` (default),
    multi-start seeds span both $\det M = +1$ and $\det M = -1$ connected components of
    $\mathrm{O}(2N_{\mathrm{anc}})$.
    """
    n_phys = n_A + n_B
    if Gamma_m_AB.shape != (2 * n_phys, 2 * n_phys):
        raise ValueError(
            f"Expected Gamma_m_AB shape ({2 * n_phys}, {2 * n_phys}), got {Gamma_m_AB.shape}."
        )
    n_ap = n_A if n_Ap is None else int(n_Ap)
    n_bp = n_B if n_Bp is None else int(n_Bp)
    n_anc = n_ap + n_bp
    if n_anc < n_phys:
        raise ValueError(f"Total ancillary modes {n_anc} must be >= n_A + n_B = {n_phys}.")

    G_pure0, _, _ = fermion_canonical_purification(Gamma_m_AB, n_anc=n_anc)
    idx_aa = _subblock_aa_indices(n_A, n_B, n_ap, n_bp)

    def obj_fn(M_anc: Array) -> Array:
        G_full = transform_ancilla(G_pure0, M_anc, n_phys, n_anc)
        G_aa = G_full[idx_aa, :][:, idx_aa]
        return fermion_gaussian_entropy(G_aa)

    manifold = OrthogonalGroupManifold(use_expm=use_expm)
    M_starts = _sample_o_starts(
        jax.random.PRNGKey(seed),
        n_anc,
        n_restarts,
        init_scale,
        G_pure0.dtype,
        include_reflections=include_reflections,
    )
    res = _run_multistart(manifold, obj_fn, M_starts, method=method, tol=tol, max_steps=max_steps)
    best_i = jnp.argmin(res.objective)
    M_opt = res.value[best_i]
    G_opt = transform_ancilla(G_pure0, M_opt, n_phys, n_anc)
    G_opt = 0.5 * (G_opt - G_opt.T)
    return PurificationResult(
        value=res.objective[best_i],
        M_opt=M_opt,
        Gamma_pure=G_opt,
        residual=res.residual[best_i],
        steps=res.steps[best_i],
        converged=res.converged[best_i],
        all_values=res.objective,
    )


def gaussian_cop_boson(
    Gamma_b_A: Array,
    n_anc: int | None = None,
    Gamma_b_R: Array | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 0.5,
    method: Literal["rcg", "rbb", "armijo"] = "rcg",
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
    use_expm: bool = False,
) -> PurificationResult:
    r"""Compute bosonic Gaussian Complexity of Purification (CoP) Eq. (180) on $\mathrm{Sp}(2N_{\mathrm{anc}}, \mathbb{R})$.

    Minimizes the smooth squared circuit complexity $\mathcal{C}^2(\Gamma_{b,T}(M), \Gamma_{b,R})$
    over all Gaussian purifications of $\Gamma_{b,A}$ with respect to the pure reference state
    $\Gamma_{b,R}$ (defaults to the product vacuum $\Gamma_{b,R} = I_{2(N_A + N_{\mathrm{anc}})}$),
    returning $\mathcal{C} = \sqrt{\mathcal{C}^2}$.
    """
    n_phys = Gamma_b_A.shape[-1] // 2
    n_a = n_phys if n_anc is None else int(n_anc)
    n_tot = n_phys + n_a
    G_pure0, _, _ = boson_canonical_purification(Gamma_b_A, n_anc=n_a)
    G_R = jnp.eye(2 * n_tot, dtype=G_pure0.dtype) if Gamma_b_R is None else Gamma_b_R

    def obj_fn(M_anc: Array) -> Array:
        G_T = transform_ancilla(G_pure0, M_anc, n_phys, n_a)
        return boson_gaussian_complexity_sq(G_T, G_R)

    manifold = SymplecticGroupManifold(use_expm=use_expm)
    M_starts = _sample_sp_starts(
        jax.random.PRNGKey(seed), n_a, n_restarts, init_scale, G_pure0.dtype
    )
    res = _run_multistart(manifold, obj_fn, M_starts, method=method, tol=tol, max_steps=max_steps)
    best_i = jnp.argmin(res.objective)
    M_opt = res.value[best_i]
    G_opt = transform_ancilla(G_pure0, M_opt, n_phys, n_a)
    G_opt = 0.5 * (G_opt + G_opt.T)
    all_c = jnp.sqrt(jnp.maximum(res.objective, 0.0))
    return PurificationResult(
        value=all_c[best_i],
        M_opt=M_opt,
        Gamma_pure=G_opt,
        residual=res.residual[best_i],
        steps=res.steps[best_i],
        converged=res.converged[best_i],
        all_values=all_c,
    )


def gaussian_cop_fermion(
    Gamma_m_A: Array,
    n_anc: int | None = None,
    Gamma_m_R: Array | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 1.0,
    method: Literal["rcg", "rbb", "armijo"] = "rcg",
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
    include_reflections: bool = True,
    use_expm: bool = False,
) -> PurificationResult:
    r"""Compute fermionic Gaussian Complexity of Purification (CoP) Eq. (180) on $\mathrm{O}(2N_{\mathrm{anc}})$.

    Minimizes the smooth squared circuit complexity $\mathcal{C}^2(\Gamma_{m,T}(M), \Gamma_{m,R})$
    with respect to the pure reference state $\Gamma_{m,R}$ (defaults to the product vacuum
    $\Gamma_{m,R} = -\sigma_{2(N_A + N_{\mathrm{anc}})}$), returning exact Eq. (180)
    $\mathcal{C} = \sqrt{-\frac{1}{8}\mathrm{tr}\log^2(-\Gamma_{m,T}\Gamma_{m,R})}$.

    Note that `GaussianOptimization.m` (`GOCoPFerm`) and Table IV of `arXiv:2009.11884`
    contain a factor-of-$1/\sqrt{2}$ typo from writing $\sqrt{\frac{i}{8}\mathrm{tr}\log^2\Delta}$
    instead of $\sqrt{-\frac{1}{8}\mathrm{tr}\log^2\Delta}$; this function implements exact Eq. (180).
    """
    n_phys = Gamma_m_A.shape[-1] // 2
    n_a = n_phys if n_anc is None else int(n_anc)
    n_tot = n_phys + n_a
    G_pure0, _, _ = fermion_canonical_purification(Gamma_m_A, n_anc=n_a)
    G_R = (
        -metaplectic._sigma(n_tot, G_pure0.dtype)
        if Gamma_m_R is None
        else Gamma_m_R
    )

    def obj_fn(M_anc: Array) -> Array:
        G_T = transform_ancilla(G_pure0, M_anc, n_phys, n_a)
        return fermion_gaussian_complexity_sq(G_T, G_R)

    manifold = OrthogonalGroupManifold(use_expm=use_expm)
    M_starts = _sample_o_starts(
        jax.random.PRNGKey(seed),
        n_a,
        n_restarts,
        init_scale,
        G_pure0.dtype,
        include_reflections=include_reflections,
    )
    res = _run_multistart(manifold, obj_fn, M_starts, method=method, tol=tol, max_steps=max_steps)
    best_i = jnp.argmin(res.objective)
    M_opt = res.value[best_i]
    G_opt = transform_ancilla(G_pure0, M_opt, n_phys, n_a)
    G_opt = 0.5 * (G_opt - G_opt.T)
    all_c = jnp.sqrt(jnp.maximum(res.objective, 0.0))
    return PurificationResult(
        value=all_c[best_i],
        M_opt=M_opt,
        Gamma_pure=G_opt,
        residual=res.residual[best_i],
        steps=res.steps[best_i],
        converged=res.converged[best_i],
        all_values=all_c,
    )


# ---------------------------------------------------------------------------
# Analytical lower and upper bounds on EoP (Sec. VI.C of arXiv:2009.11884)
# ---------------------------------------------------------------------------


def eop_analytical_bounds_boson(
    Gamma_b_AB: Array,
    n_A: int,
    n_B: int,
) -> dict[str, Array]:
    r"""Compute analytical lower and upper bounds on bosonic $E_P(\rho_{AB})$ (Sec. VI.C).

    Returns a dictionary with:

    - ``"S_A"``, ``"S_B"``, ``"S_AB"``: subsystem von Neumann entropies in nats.
    - ``"mutual_info_half"``: universal lower bound $\frac{1}{2} I(A:B) = \frac{1}{2}(S_A + S_B - S_{AB}) \le E_P$.
    - ``"hashing_bound"``: hashing lower bound $\max(S_A - S_{AB}, S_B - S_{AB}, 0) \le E_F \le E_P$ (Eq. 190).
    - ``"canonical_upper"``: $S(AA')$ of the unoptimized canonical purification
      ($M_{A'B'} = I$, Eq. 192 starting point).
    - ``"symmetric_upper"``: $S(AA')$ of the symmetric-transform purification
      $T = T_{AB} \oplus T_{AB}$ (Eq. 192 of `arXiv:2009.11884`).
    - ``"min_marginal_upper"``: trivial upper bound $\min(S_A, S_B)$ (obtained by placing
      all purifying modes in $B'$ or $A'$).
    """
    n_phys = n_A + n_B
    idx_A = bosons._blocked_indices(n_phys, tuple(range(n_A)))
    idx_B = bosons._blocked_indices(n_phys, tuple(range(n_A, n_phys)))
    S_AB = boson_gaussian_entropy(Gamma_b_AB)
    S_A = boson_gaussian_entropy(Gamma_b_AB[idx_A, :][:, idx_A])
    S_B = boson_gaussian_entropy(Gamma_b_AB[idx_B, :][:, idx_B])

    G_can, S_ab, _ = boson_canonical_purification(Gamma_b_AB, n_anc=n_phys)
    idx_aa = _subblock_aa_indices(n_A, n_B, n_A, n_B)
    can_upper = boson_gaussian_entropy(G_can[idx_aa, :][:, idx_aa])

    # Eq. (192): T = T_AB (+) T_AB applies the same symplectic mixing S_ab on A'B' as on AB.
    G_sym = transform_ancilla(G_can, S_ab, n_phys, n_phys)
    sym_upper = boson_gaussian_entropy(G_sym[idx_aa, :][:, idx_aa])

    zero = jnp.asarray(0.0, dtype=Gamma_b_AB.dtype)
    return {
        "S_A": S_A,
        "S_B": S_B,
        "S_AB": S_AB,
        "mutual_info_half": 0.5 * (S_A + S_B - S_AB),
        "hashing_bound": jnp.maximum(jnp.maximum(S_A - S_AB, S_B - S_AB), zero),
        "canonical_upper": can_upper,
        "symmetric_upper": sym_upper,
        "min_marginal_upper": jnp.minimum(S_A, S_B),
    }


def eop_analytical_bounds_fermion(
    Gamma_m_AB: Array,
    n_A: int,
    n_B: int,
) -> dict[str, Array]:
    r"""Compute analytical lower and upper bounds on fermionic $E_P(\rho_{AB})$ (Sec. VI.C)."""
    n_phys = n_A + n_B
    idx_A = bosons._blocked_indices(n_phys, tuple(range(n_A)))
    idx_B = bosons._blocked_indices(n_phys, tuple(range(n_A, n_phys)))
    S_AB = fermion_gaussian_entropy(Gamma_m_AB)
    S_A = fermion_gaussian_entropy(Gamma_m_AB[idx_A, :][:, idx_A])
    S_B = fermion_gaussian_entropy(Gamma_m_AB[idx_B, :][:, idx_B])

    G_can, O_ab, _ = fermion_canonical_purification(Gamma_m_AB, n_anc=n_phys)
    idx_aa = _subblock_aa_indices(n_A, n_B, n_A, n_B)
    can_upper = fermion_gaussian_entropy(G_can[idx_aa, :][:, idx_aa])

    G_sym = transform_ancilla(G_can, O_ab, n_phys, n_phys)
    sym_upper = fermion_gaussian_entropy(G_sym[idx_aa, :][:, idx_aa])

    zero = jnp.asarray(0.0, dtype=Gamma_m_AB.dtype)
    return {
        "S_A": S_A,
        "S_B": S_B,
        "S_AB": S_AB,
        "mutual_info_half": 0.5 * (S_A + S_B - S_AB),
        "hashing_bound": jnp.maximum(jnp.maximum(S_A - S_AB, S_B - S_AB), zero),
        "canonical_upper": can_upper,
        "symmetric_upper": sym_upper,
        "min_marginal_upper": jnp.minimum(S_A, S_B),
    }


# ---------------------------------------------------------------------------
# Trace utility comparing Windt et al. Cayley GD vs Riemannian CG / BB
# ---------------------------------------------------------------------------


def trace_purification_descent(
    manifold: SymplecticGroupManifold | OrthogonalGroupManifold,
    obj_fn,
    M0: Array,
    *,
    method: Literal["windt_gd", "rcg"] = "windt_gd",
    max_steps: int = 120,
    tol: float = 1.0e-12,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Record per-iteration `(values, grad_norms)` for convergence diagnostics.

    Compares the Windt et al. (2021) normalized-step Cayley gradient descent (Eq. 159,
    initial step $s = \|\mathrm{grad}\|/2$ with halving backtracking, matching `GOOptimize`)
    against Polak–Ribière+ Riemannian conjugate gradient (`rcg`) from the same starting point `M0`.
    """
    vg = jax.jit(jax.value_and_grad(obj_fn))
    obj_jit = jax.jit(obj_fn)
    M = M0
    val, euc_g = vg(M)
    G = manifold.riemannian_grad(M, euc_g)
    gn = float(jnp.sqrt(jnp.maximum(manifold.inner(M, G, G), 0.0)))
    vals = [float(val)]
    gnorms = [gn]

    if method == "windt_gd":
        for _ in range(max_steps):
            if gn <= tol:
                break
            K_unit = -G / max(gn, 1.0e-30)
            s = min(0.5 * gn, 1.0)
            accepted = False
            for _ in range(30):
                M_try = manifold.retract_step(M, K_unit, s)
                val_try = float(obj_jit(M_try))
                if np.isfinite(val_try) and val_try < vals[-1]:
                    M = M_try
                    accepted = True
                    break
                s *= 0.5
            if not accepted:
                break
            val, euc_g = vg(M)
            G = manifold.riemannian_grad(M, euc_g)
            gn = float(jnp.sqrt(jnp.maximum(manifold.inner(M, G, G), 0.0)))
            vals.append(float(val))
            gnorms.append(gn)
    elif method == "rcg":
        D = -G
        alpha = 1.0
        G_prev = G
        for step in range(max_steps):
            if gn <= tol:
                break
            if step > 0 and (step % 20) != 0:
                num = float(manifold.inner(M, G, G - G_prev))
                den = max(float(manifold.inner(M, G_prev, G_prev)), 1.0e-30)
                beta = max(0.0, num / den)
                D = -G + beta * D
                if float(manifold.inner(M, G, D)) >= 0.0:
                    D = -G
            else:
                D = -G
            g0 = float(manifold.inner(M, G, D))
            a = alpha
            accepted = False
            for _ in range(25):
                M_try = manifold.retract_step(M, D, a)
                val_try = float(obj_jit(M_try))
                if np.isfinite(val_try) and val_try <= vals[-1] + 1.0e-4 * a * g0:
                    M = M_try
                    accepted = True
                    break
                a *= 0.5
            if not accepted:
                break
            G_prev = G
            val, euc_g = vg(M)
            G = manifold.riemannian_grad(M, euc_g)
            gn = float(jnp.sqrt(jnp.maximum(manifold.inner(M, G, G), 0.0)))
            g1 = float(manifold.inner(M, G, D))
            dg = g1 - g0
            if dg > 1.0e-30:
                alpha = float(np.clip(a * (-g0 / dg), 0.25 * a, min(2.0 * a, 8.0)))
            else:
                alpha = min(1.5 * a, 8.0)
            vals.append(float(val))
            gnorms.append(gn)
    else:
        raise ValueError(f"Unknown method {method!r}; expected 'windt_gd' or 'rcg'.")

    return np.asarray(vals, dtype=np.float64), np.asarray(gnorms, dtype=np.float64)


__all__ = [
    "OrthogonalGroupManifold",
    "PurificationResult",
    "SymplecticGroupManifold",
    "boson_canonical_purification",
    "boson_gaussian_complexity",
    "boson_gaussian_complexity_sq",
    "boson_gaussian_entropy",
    "eop_analytical_bounds_boson",
    "eop_analytical_bounds_fermion",
    "fermion_canonical_purification",
    "fermion_gaussian_complexity",
    "fermion_gaussian_complexity_sq",
    "fermion_gaussian_entropy",
    "gaussian_cop_boson",
    "gaussian_cop_fermion",
    "gaussian_eop_boson",
    "gaussian_eop_fermion",
    "trace_purification_descent",
    "transform_ancilla",
]
