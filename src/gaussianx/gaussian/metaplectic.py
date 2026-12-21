r"""Kähler subsystem spectra (`2010.15518`) and $\mathrm{Mp}(2N)/\mathrm{Spin}(2N)$ group lifts (`2409.11628`).

Strictly Layer-0 pure module (stdlib + JAX + sibling `gaussianx.gaussian.*` only).

**Conventions** (matching gaussianx `NOTATION.md`):

- **Bosons:** blocked $\mathbf{R} = (\mathbf{x}, \mathbf{p})^{\mathsf{T}}$,
  $[R_a, R_b] = 2i\,\sigma_{ab}$ with $\sigma = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}$,
  quadratic Hamiltonian $H = \frac{1}{4}\mathbf{R}^{\mathsf{T}} h_{\mathrm{quad}} \mathbf{R} + \mathbf{d}_{\mathrm{lin}}^{\mathsf{T}}\mathbf{R} + c$,
  vacuum $\Gamma_b = I$, and Weyl displacement
  $D(\mathbf{d}) = \exp\!\big(\tfrac{i}{2}\mathbf{R}^{\mathsf{T}}\sigma\mathbf{d}\big)$
  ($D(\mathbf{d})^\dagger \mathbf{R} D(\mathbf{d}) = \mathbf{R} + \mathbf{d}$).
- **Fermions:** blocked Nambu $C = (c, c^\dagger)^{\mathsf{T}}$ and Majorana
  $A = (a_1, a_2)^{\mathsf{T}} = W_m C$ with $\{A_a, A_b\} = 2\delta_{ab}$,
  quadratic BdG Hamiltonian $H = \frac{1}{2} C^\dagger H_{\mathrm{bdg}} C + c$,
  vacuum $\Gamma_f = \mathrm{diag}(I, 0)$, and $\Gamma_m = -\sigma$.
- **Reference complex structure:** $J_0 = \sigma = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}$
  for both bosons and fermions (Guaita, Hackl & Quella, `arXiv:2409.11628` Eq. 24).
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import expm, solve_triangular

from . import _batch, bosons, fermions, overlap, pfaffian

# ---------------------------------------------------------------------------
# Internal helpers (Layer-0 pure)
# ---------------------------------------------------------------------------


def _cd_complex_blocks(M: Array) -> tuple[Array, Array]:
    r"""Complex $N \times N$ representations $(C_M, D_M)$ of $C_M = \tfrac{1}{2}(M - J_0 M J_0)$ and $D_M = \tfrac{1}{2}(M + J_0 M J_0)$.

    For $J_0 = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}$, real $2N \times 2N$ matrices
    commuting with $J_0$ take the form
    $\begin{pmatrix} K_1 & K_2 \\ -K_2 & K_1 \end{pmatrix} \leftrightarrow K_1 + i K_2$
    (`2409.11628`, Eqs. 86–87), while antilinear matrices
    $\begin{pmatrix} D_1 & D_2 \\ D_2 & -D_1 \end{pmatrix}$ map to $D_1 - i D_2$ so that
    $C_M Z_M = D_M \iff C_c Z_c = D_c$ and $(Z_a Z_b)_c = Z_{a,c} Z_{b,c}^*$.
    """
    n = M.shape[-1] // 2
    m11 = M[..., :n, :n]
    m12 = M[..., :n, n:]
    m21 = M[..., n:, :n]
    m22 = M[..., n:, n:]
    C_c = 0.5 * ((m11 + m22) + 1j * (m12 - m21))
    D_c = 0.5 * ((m11 - m22) - 1j * (m12 + m21))
    return C_c, D_c


def _majorana_generator_from_bdg(H_bdg: Array) -> Array:
    r"""Convert Nambu BdG matrix $H_{\mathrm{bdg}}$ in $H = \frac{1}{2} C^\dagger H_{\mathrm{bdg}} C$ to real skew $K = h_m$.

    With $A = W_m C$, $H = \frac{i}{4} A^{\mathsf{T}} h_m A$ where
    $h_m = -\frac{i}{2} W_m H_{\mathrm{bdg}} W_m^\dagger$ is real skew-symmetric and
    generates $U(t)^\dagger A U(t) = \exp(t h_m) A$.
    """
    n = H_bdg.shape[-1] // 2
    h11 = H_bdg[:n, :n]
    h12 = H_bdg[:n, n:]
    h21 = H_bdg[n:, :n]
    h22 = H_bdg[n:, n:]
    # W_m H W_m^dagger where W_m = [[I, I], [-iI, iI]], W_m^dagger = [[I, iI], [I, -iI]]:
    # top-left  = h11 + h12 + h21 + h22
    # top-right = i(h11 - h12 + h21 - h22)
    # bot-left  = -i(h11 + h12 - h21 - h22)
    # bot-right = h11 - h12 - h21 + h22
    # Multiply by -i/2 and take real skew part:
    k11 = (-0.5j * (h11 + h12 + h21 + h22)).real
    k12 = (0.5 * (h11 - h12 + h21 - h22)).real
    k21 = (-0.5 * (h11 + h12 - h21 - h22)).real
    k22 = (-0.5j * (h11 - h12 - h21 + h22)).real
    K = jnp.block([[k11, k12], [k21, k22]])
    return 0.5 * (K - K.T)


# ---------------------------------------------------------------------------
# Part 1: Kähler Subsystem Restriction, Normal Forms & Schmidt Spectra (2010.15518)
# ---------------------------------------------------------------------------


def complement_sites(n_modes: int, sites: tuple[int, ...] | list[int] | Array) -> tuple[int, ...]:
    r"""Return sorted complementary 0-based mode indices in $\{0, \dots, n_{\mathrm{modes}} - 1\}$."""
    chosen = {int(i) for i in sites}
    return tuple(i for i in range(n_modes) if i not in chosen)


def restrict_boson_covariance(
    Delta_R: Array,
    Gamma_b: Array,
    sites: tuple[int, ...] | list[int] | Array,
) -> tuple[Array, Array]:
    r"""Restrict bosonic $(\Delta_R, \Gamma_b)$ in blocked $(x, p)$ order to subsystem `sites`.

    Implements Proposition 13 of Hackl & Bianchi (`arXiv:2010.15518`): the reduced
    Gaussian state $\rho_A = \mathrm{Tr}_B |J, z\rangle\langle J, z|$ has moments
    $(\Delta_A, \Gamma_A)$ given by the $(x_A, p_A)$ subblocks. Leading batch axes are preserved.
    """
    idx2 = bosons.blocked_indices(Gamma_b.shape[-1] // 2, sites)
    return Delta_R[..., idx2], Gamma_b[..., idx2, :][..., :, idx2]


def restrict_fermion_covariance(
    Gamma_f: Array,
    sites: tuple[int, ...] | list[int] | Array,
) -> Array:
    r"""Restrict fermionic Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle_G$ to subsystem `sites`.

    Extracts the blocked $(c_A, c_A^\dagger)$ submatrix of shape `(..., 2*|A|, 2*|A|)`
    (`arXiv:2010.15518`, Propositions 12–13). Leading batch axes are preserved.
    """
    return bosons._slice_blocked_matrix(Gamma_f, sites)


def restrict_majorana_covariance(
    Gamma_m: Array,
    sites: tuple[int, ...] | list[int] | Array,
) -> Array:
    r"""Restrict real skew-symmetric Majorana covariance $\Gamma_m$ to subsystem `sites`."""
    return bosons._slice_blocked_matrix(Gamma_m, sites)


def williamson_decomposition(Gamma_b: Array) -> tuple[Array, Array]:
    r"""Return $(S, \nu)$ with symplectic $S$ and ascending $\nu \ge 1$ satisfying $\Gamma_b = S \mathrm{diag}(\nu, \nu) S^{\mathsf{T}}$.

    Uses Cholesky factorization $\Gamma_b = L L^{\mathsf{T}}$ and Hermitian diagonalization
    of $i L^{\mathsf{T}} \sigma L$ (exact even at degenerate symplectic eigenvalues such as vacuum).
    Satisfies $S \sigma S^{\mathsf{T}} = \sigma$ and $\det S = +1$ (`2010.15518`, Eq. 189).
    """
    G = 0.5 * (Gamma_b + Gamma_b.mT)
    L = jnp.linalg.cholesky(G)
    sigma_L = bosons.apply_sigma(L)
    H = 1j * (L.mT @ sigma_L)
    evals, evecs = jnp.linalg.eigh(H)
    n = G.shape[-1] // 2
    nu = evals[..., n:]
    U = evecs[..., :, n:]
    s2 = jnp.sqrt(jnp.asarray(2.0, dtype=G.dtype))
    # For H u = +nu u with u = (a + i b)/sqrt(2), L^T sigma L [a, -b] = [a, -b] (sigma D_nu).
    O = jnp.concatenate((s2 * U.real, -s2 * U.imag), axis=-1)
    inv_sqrt_nu = jnp.reciprocal(jnp.sqrt(nu))
    scale = jnp.concatenate((inv_sqrt_nu, inv_sqrt_nu), axis=-1)
    S = (L @ O) * scale[..., None, :]
    return S, nu


def majorana_schur_decomposition(
    Gamma_m: Array,
    *,
    special_orthogonal: bool = False,
    zero_tol: float = 1.0e-12,
) -> tuple[Array, Array]:
    r"""Real orthogonal normal form $\Gamma_m = O \big(-\sigma \mathrm{diag}(\lambda, \lambda)\big) O^{\mathsf{T}}$.

    For real skew-symmetric $\Gamma_m$ of shape `(2*N, 2*N)`, returns $(O, \lambda)$ with
    real orthogonal $O$ ($O O^{\mathsf{T}} = I$) and ascending $\lambda$ of shape `(N,)`.
    At $\lambda = 1$, $-\sigma \mathrm{diag}(\lambda, \lambda) = -\sigma$ matches the
    gaussianx vacuum $\Gamma_m$.

    Handles exact zero eigenvalues (maximally mixed fermionic modes) without
    degeneracy loss. If `special_orthogonal=True`, enforces $\det O = +1$
    ($O \in \mathrm{SO}(2N)$) by flipping column `N` and $\lambda_0 \mapsto -\lambda_0$
    when $\det O < 0$.
    """
    G = 0.5 * (Gamma_m - Gamma_m.T)
    n = G.shape[-1] // 2
    evals, evecs = jnp.linalg.eigh(1j * G)
    lam = jnp.maximum(evals[n:], 0.0)
    U = evecs[:, n:]

    s2 = jnp.sqrt(jnp.asarray(2.0, dtype=G.dtype))
    a_raw = s2 * U.real
    b_raw = s2 * U.imag

    # Build orthonormal basis for any zero-eigenvalue subspace orthogonal to nonzero pairs.
    nz_mask = lam > zero_tol
    a_nz = jnp.where(nz_mask[None, :], a_raw, 0.0)
    b_nz = jnp.where(nz_mask[None, :], b_raw, 0.0)
    P_nz = a_nz @ a_nz.T + b_nz @ b_nz.T
    P_nz = 0.5 * (P_nz + P_nz.T)
    _, V_null = jnp.linalg.eigh(P_nz)
    # First 2*n0 columns of V_null span ker(G); pair them into (a_0, b_0).
    a_null = V_null[:, 0 : 2 * n : 2]
    b_null = V_null[:, 1 : 2 * n : 2]

    a = jnp.where(nz_mask[None, :], a_raw, a_null)
    b = jnp.where(nz_mask[None, :], b_raw, b_null)
    O = jnp.concatenate((a, b), axis=-1)

    if special_orthogonal:
        det_O = jnp.linalg.det(O)
        flip = det_O < 0.0
        O = jnp.where(flip, O.at[:, n].set(-O[:, n]), O)
        lam = jnp.where(flip, lam.at[0].set(-lam[0]), lam)

    return O, lam


class BosonSchmidtSpectrum(NamedTuple):
    """Exact single-mode entanglement / Schmidt data for a reduced bosonic Gaussian state (`2010.15518`)."""

    symplectic_eigenvalues: Array  # nu_k >= 1, descending (most entangled first)
    squeezing_parameters: Array  # r_k = arccosh(nu_k) / 2 >= 0, descending
    entanglement_weights: Array  # q_k = (nu_k - 1) / (nu_k + 1) = tanh^2(r_k) in [0, 1)
    occupations: Array  # n_k = (nu_k - 1) / 2 = sinh^2(r_k) >= 0
    von_neumann_entropy: Array  # S_1 in nats
    renyi2_entropy: Array  # S_2 = sum log(nu_k) = -log tr(rho_A^2) in nats


class FermionSchmidtSpectrum(NamedTuple):
    """Exact single-mode entanglement / Schmidt data for a reduced fermionic Gaussian state (`2010.15518`)."""

    nambu_eigenvalues: Array  # all 2 N_A eigenvalues of Gamma_{f,A} in [0, 1], ascending
    mode_entanglement: Array  # p_k = min(lam, 1 - lam) in [0, 1/2], descending
    kahler_eigenvalues: Array  # mu_k = 1 - 2 p_k = cos(2 r_k) in [0, 1], ascending
    entanglement_angles: Array  # r_k = arcsin(sqrt(p_k)) in [0, pi/4], descending
    von_neumann_entropy: Array  # S_1 in nats
    renyi2_entropy: Array  # S_2 = -sum log(p_k^2 + (1-p_k)^2) = -log tr(rho_A^2) in nats


def boson_schmidt_spectrum(Gamma_A: Array) -> BosonSchmidtSpectrum:
    r"""Compute exact bosonic subsystem Schmidt spectrum and entropies (`2010.15518`, Eqs. 226, 231, 235–237).

    For a pure bipartition $A \cup B$, the nontrivial symplectic eigenvalues $\nu_k > 1$
    (equivalently $q_k > 0$, $r_k > 0$) on $A$ and $B$ agree identically, as do
    `von_neumann_entropy` and `renyi2_entropy`.
    """
    nu_asc = bosons.symplectic_eigenvalues(Gamma_A)
    tol = Gamma_A.shape[-1] * jnp.finfo(nu_asc.dtype).eps
    nu_clamped = jnp.where((nu_asc < 1.0) & (nu_asc >= 1.0 - tol), 1.0, nu_asc)
    nu = nu_clamped[..., ::-1]  # descending: entangled modes first, pure nu=1 trailing

    occ = jnp.maximum(0.5 * (nu - 1.0), 0.0)
    q = jnp.maximum((nu - 1.0) / (nu + 1.0), 0.0)
    nu_ge1 = jnp.maximum(nu, 1.0)
    r = 0.5 * jnp.arccosh(nu_ge1)

    s1 = jnp.sum(bosons.mode_entropy_from_nu(nu_ge1, tol=tol), axis=-1)
    s2 = jnp.sum(jnp.log(nu_ge1), axis=-1)
    return BosonSchmidtSpectrum(
        symplectic_eigenvalues=nu,
        squeezing_parameters=r,
        entanglement_weights=q,
        occupations=occ,
        von_neumann_entropy=s1,
        renyi2_entropy=s2,
    )


def fermion_schmidt_spectrum(Gamma_A: Array) -> FermionSchmidtSpectrum:
    r"""Compute exact fermionic subsystem Schmidt spectrum and entropies (`2010.15518`, Eqs. 226, 231, 235–237).

    `Gamma_A` is the Hermitian Nambu covariance $\langle C_A C_A^\dagger \rangle_G$ of shape
    `(..., 2*N_A, 2*N_A)`. For a pure bipartition $A \cup B$, the nontrivial entanglement
    weights $p_k \in (0, \tfrac{1}{2}]$ and entropies $S_1, S_2$ agree identically on $A$ and $B$.
    """
    G_herm = 0.5 * (Gamma_A + Gamma_A.conj().mT)
    evals = jnp.linalg.eigvalsh(G_herm)
    tol = Gamma_A.shape[-1] * jnp.finfo(evals.dtype).eps
    evals = jnp.where((evals < 0.0) & (evals >= -tol), 0.0, evals)
    evals = jnp.where((evals > 1.0) & (evals <= 1.0 + tol), 1.0, evals)

    n = Gamma_A.shape[-1] // 2
    # Lower half lies in [0, 1/2] (ascending); reverse so largest entanglement p_k comes first.
    p = jnp.clip(evals[..., :n][..., ::-1], 0.0, 0.5)
    mu = jnp.clip(1.0 - 2.0 * p, 0.0, 1.0)
    r = jnp.arcsin(jnp.sqrt(p))

    return FermionSchmidtSpectrum(
        nambu_eigenvalues=evals,
        mode_entanglement=p,
        kahler_eigenvalues=mu,
        entanglement_angles=r,
        von_neumann_entropy=fermions.entropy(Gamma_A),
        renyi2_entropy=-fermions.log_purity(Gamma_A),
    )


def many_body_schmidt_probabilities(
    spectrum: BosonSchmidtSpectrum | FermionSchmidtSpectrum,
    *,
    max_states: int = 16,
    tol: float = 1.0e-14,
) -> Array:
    r"""Return the top `max_states` descending eigenvalues of $\rho_A$ (squared Schmidt values).

    Reconstructs the exact product Gaussian spectrum (`2010.15518`, Eq. 231) in
    $O(K \log K)$ ($K =$ `max_states`) via a best-first heap over active modes.
    """
    if isinstance(spectrum, BosonSchmidtSpectrum):
        qs = [float(x) for x in spectrum.entanglement_weights if float(x) > tol]
        if not qs:
            return jnp.array([1.0], dtype=jnp.float64)
        p0 = math.prod(1.0 - q for q in qs)
        ratios = qs  # multiplying by q_k increases mode occupation n_k -> n_k + 1
        fermionic = False
    elif isinstance(spectrum, FermionSchmidtSpectrum):
        ps = [float(x) for x in spectrum.mode_entanglement if float(x) > tol]
        if not ps:
            return jnp.array([1.0], dtype=jnp.float64)
        p0 = math.prod(1.0 - p for p in ps)
        ratios = [p / (1.0 - p) for p in ps]
        fermionic = True
    else:
        raise TypeError("Expected BosonSchmidtSpectrum or FermionSchmidtSpectrum.")

    m = len(ratios)
    init = (0,) * m
    heap: list[tuple[float, tuple[int, ...]]] = [(-p0, init)]
    seen = {init}
    out: list[float] = []
    while heap and len(out) < max_states:
        neg_val, occ = heapq.heappop(heap)
        val = -neg_val
        out.append(val)
        for k in range(m):
            if fermionic and occ[k] >= 1:
                continue
            nxt = occ[:k] + (occ[k] + 1,) + occ[k + 1 :]
            if nxt not in seen:
                seen.add(nxt)
                heapq.heappush(heap, (-(val * ratios[k]), nxt))
    return jnp.asarray(out, dtype=jnp.float64)


# ---------------------------------------------------------------------------
# Part 2: Metaplectic Group Mp(2N) + Weyl Displacements (2409.11628)
# ---------------------------------------------------------------------------


def boson_circle_function(M: Array) -> tuple[Array, Array]:
    r"""Return $(\phi(M), |\det C_M|)$ for $M \in \mathrm{Sp}(2N, \mathbb{R})$ (`2409.11628`, Eq. 92)."""
    C_c, _ = _cd_complex_blocks(M)
    det_C = jnp.linalg.det(C_c)
    abs_det = jnp.abs(det_C)
    return det_C / abs_det, abs_det


def boson_cocycle(M1: Array, M2: Array) -> Array:
    r"""Exact continuous bosonic $\mathrm{Mp}(2N)$ cocycle $\eta(M_1, M_2) \in (-N\pi/2, N\pi/2)$ (`2409.11628`, Eq. 114).

    Uses the exact Siegel Cayley factorization

    $$
    I - Z_1 Z_2^* = (I + Z_1)\,\frac{S_1 + S_2^*}{2}\,(I + Z_2^*), \qquad
    S_k = (I - Z_k)(I + Z_k)^{-1},
    $$

    where all three factors are complex symmetric with strictly positive-definite
    real parts ($\|Z_k\|_2 < 1$), evaluated smoothly without branch cuts or non-Hermitian
    `eigvals` via `overlap.continuous_logdet`.
    """
    n = M1.shape[-1] // 2
    C1, D1 = _cd_complex_blocks(M1)
    Z1 = jnp.linalg.solve(C1, D1)
    Z1 = 0.5 * (Z1 + Z1.T)

    M2_inv = bosons.symplectic_inverse(M2)
    C2i, D2i = _cd_complex_blocks(M2_inv)
    Z2 = jnp.linalg.solve(C2i, D2i)
    Z2 = 0.5 * (Z2 + Z2.T)

    eye = jnp.eye(n, dtype=Z1.dtype)
    IpZ1 = eye + Z1
    IpZ2c = eye + jnp.conj(Z2)
    S1 = jnp.linalg.solve(IpZ1, eye - Z1)
    S1 = 0.5 * (S1 + S1.T)
    S2c = jnp.linalg.solve(IpZ2c, eye - jnp.conj(Z2))
    S2c = 0.5 * (S2c + S2c.T)
    mid = 0.5 * (S1 + S2c)
    mid = 0.5 * (mid + mid.T)

    logdet_A = (
        overlap.continuous_logdet(IpZ1)
        + overlap.continuous_logdet(IpZ2c)
        + overlap.continuous_logdet(mid)
    )
    return jnp.imag(logdet_A)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class MetaplecticElement:
    r"""Faithful lift of a bosonic Gaussian unitary in the Weyl–Metaplectic group $H(2N) \rtimes \mathrm{Mp}(2N)$.

    Represents the exact Hilbert-space unitary

    $$
    U = \gamma\, D(\mathbf{d})\, U_{\mathrm{Mp}}(M, \psi), \qquad U^\dagger \mathbf{R} U = M \mathbf{R} + \mathbf{d},
    $$

    where $M \in \mathrm{Sp}(2N, \mathbb{R})$, $\mathbf{d} = (q, p)^{\mathsf{T}} \in \mathbb{R}^{2N}$
    is the quadrature displacement, and `phase` $= \gamma \psi^* \in U(1)$ tracks both the
    metaplectic double-cover sheet ($\psi^2 = \phi(M)$) and any Weyl/constant $U(1)$ phase.

    When $\mathbf{d} = \mathbf{0}$ and no constant offset is present,
    `phase` $= \langle 0 | U | 0 \rangle / |\langle 0 | U | 0 \rangle|$, so a $2\pi$ rotation
    generated by $n + \frac{1}{2}$ returns $M = I$, $\mathbf{d} = \mathbf{0}$, and `phase` $= -1$.
    """

    M: Array
    d: Array
    phase: Array

    @property
    def n_modes(self) -> int:
        return int(self.M.shape[-1] // 2)

    @property
    def alpha(self) -> Array:
        r"""Complex coherent displacement $\alpha = (q + i p) / 2$ of shape `(N,)`."""
        q, p = jnp.split(self.d, 2, axis=-1)
        return 0.5 * (q + 1j * p)

    @classmethod
    def identity(cls, n_modes: int, *, dtype=jnp.float64) -> "MetaplecticElement":
        cdtype = jnp.result_type(dtype, 1j)
        return cls(
            M=jnp.eye(2 * n_modes, dtype=dtype),
            d=jnp.zeros(2 * n_modes, dtype=dtype),
            phase=jnp.asarray(1.0 + 0.0j, dtype=cdtype),
        )

    @classmethod
    def displacement(
        cls,
        d: Array | None = None,
        *,
        alpha: Array | None = None,
        phase: complex | Array = 1.0 + 0.0j,
    ) -> "MetaplecticElement":
        r"""Construct a pure Weyl displacement $D(\mathbf{d})$ from real $\mathbf{d} = (q, p)^{\mathsf{T}}$ or complex $\alpha = (q + i p)/2$."""
        if (d is None) == (alpha is None):
            raise ValueError("Provide exactly one of `d` or `alpha`.")
        if alpha is not None:
            a = jnp.asarray(alpha)
            d_arr = jnp.concatenate((2.0 * a.real, 2.0 * a.imag), axis=-1)
        else:
            d_arr = jnp.asarray(d)
        n = d_arr.shape[-1] // 2
        cdtype = jnp.result_type(d_arr, 1j)
        ph = jnp.asarray(phase, dtype=cdtype)
        ph = ph / jnp.abs(ph)
        return cls(M=jnp.eye(2 * n, dtype=d_arr.dtype), d=d_arr, phase=ph)

    def ket_moments(self) -> tuple[Array, Array]:
        r"""Return $(\Delta_R, \Gamma_b) = (\mathbf{d}, M M^{\mathsf{T}})$ of the Gaussian state $U |0\rangle$."""
        return self.d, self.M @ self.M.T

    def transform_moments(self, Delta_R: Array, Gamma_b: Array) -> tuple[Array, Array]:
        r"""Map Gaussian moments $(\Delta_R, \Gamma_b)$ under $|\psi'\rangle = U |\psi\rangle$."""
        return self.d + self.M @ Delta_R, self.M @ Gamma_b @ self.M.T


def metaplectic_inverse(g: MetaplecticElement) -> MetaplecticElement:
    r"""Exact group inverse $g^{-1}$ in $H(2N) \rtimes \mathrm{Mp}(2N)$ corresponding to $U^\dagger$."""
    M_inv = bosons.symplectic_inverse(g.M)
    d_inv = -(M_inv @ g.d)
    return MetaplecticElement(M=M_inv, d=d_inv, phase=jnp.conj(g.phase))


def metaplectic_compose(g1: MetaplecticElement, g2: MetaplecticElement) -> MetaplecticElement:
    r"""Exact group multiplication $g_1 g_2$ in $H(2N) \rtimes \mathrm{Mp}(2N)$ (`2409.11628`, Result 2).

    Tracks both the metaplectic double-cover cocycle $\exp\!\big(-\tfrac{i}{2}\eta(M_1, M_2)\big)$
    and the Weyl BCH displacement phase $\exp\!\big(-\tfrac{i}{4}\mathbf{d}_1^{\mathsf{T}} \sigma M_1 \mathbf{d}_2\big)$.
    """
    M12 = g1.M @ g2.M
    M1_d2 = g1.M @ g2.d
    d12 = g1.d + M1_d2
    weyl_angle = -0.25 * jnp.dot(g1.d, bosons.apply_sigma(M1_d2, axis=-1))
    eta = boson_cocycle(g1.M, g2.M)
    phase12 = g1.phase * g2.phase * jnp.exp(1j * (weyl_angle - 0.5 * eta))
    phase12 = phase12 / jnp.abs(phase12)
    return MetaplecticElement(M=M12, d=d12, phase=phase12)


def metaplectic_vacuum_amplitude(g: MetaplecticElement) -> Array:
    r"""Exact complex vacuum matrix element $\langle 0 | U(g) | 0 \rangle$ including double-cover sign/phase."""
    _, abs_det_C = boson_circle_function(g.M)
    amp0 = g.phase / jnp.sqrt(abs_det_C)
    n2 = g.M.shape[-1]
    eye = jnp.eye(n2, dtype=g.M.dtype)
    zero = jnp.zeros(n2, dtype=g.M.dtype)
    Gamma = g.M @ g.M.T
    log_disp = overlap.log_amplitude(-g.d, eye, zero, Gamma) - overlap.log_amplitude(
        zero, eye, zero, Gamma
    )
    return amp0 * jnp.exp(log_disp)


def metaplectic_overlap(g1: MetaplecticElement, g2: MetaplecticElement) -> Array:
    r"""Exact complex transition/interference amplitude $\langle 0 | g_1^\dagger g_2 | 0 \rangle$."""
    return metaplectic_vacuum_amplitude(metaplectic_compose(metaplectic_inverse(g1), g2))


@jax.custom_jvp
def _continuous_logdet_rhp(X: Array) -> Array:
    r"""Continuous $\ln\det(X)$ for complex matrices with strictly positive-definite Hermitian part.

    Writes $X = H + i S$ with $H = \frac{1}{2}(X + X^\dagger) \succ 0$ and Hermitian
    $S = \frac{1}{2i}(X - X^\dagger)$, factors $H = L L^\dagger$, and evaluates
    $\ln\det(X) = 2\sum_k \ln L_{kk} + \sum_k \ln(1 + i \lambda_k(L^{-1} S L^{-\dagger}))$.
    Avoids branch cuts across $\mathrm{Re}(\det X) < 0$ and carries a degeneracy-free JVP.
    """
    H = 0.5 * (X + X.conj().mT)
    S = -0.5j * (X - X.conj().mT)
    L = jnp.linalg.cholesky(H)
    W = solve_triangular(L, S, lower=True)
    C = solve_triangular(L, W.conj().mT, lower=True)
    C = 0.5 * (C + C.conj().mT)
    # Shift by I to avoid GPU all-zero eigvalsh NaN bug (same guard as overlap._continuous_logdet).
    shifted = jnp.linalg.eigvalsh(jnp.eye(C.shape[-1], dtype=C.dtype) + C)
    logdet_H = 2.0 * jnp.sum(
        jnp.log(jnp.real(jnp.diagonal(L, axis1=-2, axis2=-1))), axis=-1
    )
    return logdet_H + jnp.sum(jnp.log(1.0 + 1j * (shifted - 1.0)), axis=-1)


@_continuous_logdet_rhp.defjvp
def _continuous_logdet_rhp_jvp(primals, tangents):
    (X,), (dX,) = primals, tangents
    val = _continuous_logdet_rhp(X)
    return val, jnp.linalg.trace(jnp.linalg.solve(X, dX)).astype(val.dtype)


def _star_basis(M_real: Array, cdtype) -> Array:
    r"""Transform real $2N \times 2N$ blocked matrix $M$ into $T^* M T^{\mathsf{T}}$ with $T = \frac{1}{\sqrt{2}}\begin{pmatrix}I & iI \\ I & -iI\end{pmatrix}$."""
    c_blk, d_blk = _cd_complex_blocks(M_real)
    c_blk = c_blk.astype(cdtype)
    d_blk = d_blk.astype(cdtype)
    return jnp.block([[c_blk, d_blk], [jnp.conj(d_blk), jnp.conj(c_blk)]])


def _metaplectic_thermal_trace_single(
    Delta_R: Array,
    Gamma_b: Array,
    g: MetaplecticElement,
) -> Array:
    r"""Single-instance $2N \times 2N$ Bargmann–Siegel kernel for `metaplectic_thermal_trace`."""
    rdtype = jnp.result_type(Delta_R, Gamma_b, g.M, g.d, 0.0)
    if jnp.issubdtype(rdtype, jnp.complexfloating):
        rdtype = jnp.finfo(rdtype).dtype
    cdtype = jnp.result_type(rdtype, g.phase, 1j)

    delta_r = jnp.asarray(Delta_R, dtype=rdtype)
    gamma_raw = jnp.asarray(Gamma_b, dtype=rdtype)
    gamma_b = 0.5 * (gamma_raw + gamma_raw.T)
    M = jnp.asarray(g.M, dtype=rdtype)
    d = jnp.asarray(g.d, dtype=rdtype)
    phase = jnp.asarray(g.phase, dtype=cdtype)

    n = M.shape[-1] // 2
    if n == 0:
        return phase

    # Shift trace to a centered Gaussian via D(-Delta_R) U(g) D(Delta_R).
    M_delta = M @ delta_r
    d_tilde = d + M_delta - delta_r
    w1 = -0.25 * jnp.dot(d, bosons.apply_sigma(M_delta, axis=-1))
    w2 = 0.25 * jnp.dot(delta_r, bosons.apply_sigma(d + M_delta, axis=-1))
    phase_tilde = phase * jnp.exp(1j * (w1 + w2))

    C_c, D_c = _cd_complex_blocks(M)
    C_c = C_c.astype(cdtype)
    D_c = D_c.astype(cdtype)
    _, log_abs_det_C = jnp.linalg.slogdet(C_c)

    eye_n = jnp.eye(n, dtype=cdtype)
    C_inv = jnp.linalg.solve(C_c, eye_n)
    Z_M = jnp.linalg.solve(C_c, D_c)
    Z_M = 0.5 * (Z_M + Z_M.T)
    W_M = jnp.conj(D_c) @ C_inv
    W_M = 0.5 * (W_M + W_M.T)

    # Unitary Bargmann operator matrix X A_M where A_M = [[W_M, C_M^{-T}], [C_M^{-1}, -Z_M]].
    XA_M = jnp.block([[C_inv, -Z_M], [W_M, C_inv.T]])

    # Cancellation-free whitened determinant matrix Y = I + (L_*^\dagger - L_*^{-1})(I - X A_M) L_*,
    # where L_* L_*^\dagger = (T^* Gamma_b T^T + I) / 2, det(Y) = det((Gamma_b + I)/2) det(I - Q_rho A_M),
    # and Y + Y^\dagger > 0 strictly everywhere.
    eye_2n = jnp.eye(2 * n, dtype=rdtype)
    L_real = jnp.linalg.cholesky(0.5 * (gamma_b + eye_2n))
    inv_L_real = solve_triangular(L_real, eye_2n, lower=True)
    L_star = _star_basis(L_real, cdtype)
    L_star_dag = L_star.conj().T
    L_star_inv = _star_basis(inv_L_real, cdtype)

    eye_2n_c = jnp.eye(2 * n, dtype=cdtype)
    diff_L = L_star_dag - L_star_inv
    Y = eye_2n_c + diff_L @ (eye_2n_c - XA_M) @ L_star
    logdet_Y = _continuous_logdet_rhp(Y)

    # Exact Bargmann displacement quadratic form.
    q_t, p_t = d_tilde[:n], d_tilde[n:]
    alpha = 0.5 * (q_t + 1j * p_t)
    alpha_c = jnp.conj(alpha)
    ell1 = alpha - W_M @ alpha_c
    ell2 = -(C_inv @ alpha_c)
    ell = jnp.concatenate((ell1, ell2), axis=-1)
    X_ell = jnp.concatenate((ell2, ell1), axis=-1)
    disp_quad = (
        -0.5 * jnp.sum(alpha.real**2 + alpha.imag**2)
        + 0.5 * jnp.dot(alpha_c, W_M @ alpha_c)
        + 0.5 * jnp.dot(L_star.T @ ell, jnp.linalg.solve(Y, diff_L @ X_ell))
    )
    return phase_tilde * jnp.exp(-0.5 * log_abs_det_C - 0.5 * logdet_Y + disp_quad)


@jax.jit
def metaplectic_thermal_trace(
    Delta_R: Array,
    Gamma_b: Array,
    g: MetaplecticElement,
) -> Array:
    r"""Exact complex thermal trace $\mathrm{Tr}\!\big[\rho_G(\Delta_R, \Gamma_b)\, U(g)\big]$ for pure or mixed bosonic Gaussians.

    Evaluates the Bargmann–Siegel Gaussian integral directly in $2N \times 2N$ dimension:

    $$
    \mathrm{Tr}\!\big[\rho_G(\Delta_R, \Gamma_b)\, U(g)\big]
    = \tilde{\gamma}\,\psi^*\, |\det C_M|^{-1/2}\, \det(Y)^{-1/2}\, \exp(\Phi_{\mathrm{disp}}),
    $$

    where $U(g)$ is conjugated by $D(\Delta_R)$ to center the state, $L_* L_*^\dagger =
    \frac{1}{2}(T^* \Gamma_b T^{\mathsf{T}} + I)$, and the whitened matrix
    $Y = I + (L_*^\dagger - L_*^{-1})(I - X \mathcal{A}_M) L_*$ satisfies
    $Y + Y^\dagger \succ 0$ strictly for every $\Gamma_b \succ 0$ and every
    $M \in \mathrm{Sp}(2N, \mathbb{R})$ (with $Y = I$ identically at $\Gamma_b = I$ or
    $M = I$).

    Because $Y$ stays strictly inside the right-half-plane cone along the homotopy
    from vacuum ($\Gamma_b = I$) to $\Gamma_b$, the continuous logarithm of $\det(Y)$
    tracks the exact metaplectic double-cover sign and Weyl phase without branch cuts,
    without Williamson decompositions, and remains smooth to all orders across the pure
    boundary ($\nu_k = 1$). Supports arbitrary broadcastable leading batch axes.
    """
    delta_arr = jnp.asarray(Delta_R)
    gamma_arr = jnp.asarray(Gamma_b)
    g_arr = MetaplecticElement(
        M=jnp.asarray(g.M),
        d=jnp.asarray(g.d),
        phase=jnp.asarray(g.phase),
    )
    if (
        delta_arr.ndim < 1
        or gamma_arr.ndim < 2
        or g_arr.M.ndim < 2
        or g_arr.d.ndim < 1
    ):
        raise ValueError(
            "Expected trailing shapes (2*N,) for Delta_R/g.d and (2*N, 2*N) for Gamma_b/g.M."
        )
    n2 = gamma_arr.shape[-1]
    if (
        n2 % 2 != 0
        or gamma_arr.shape[-2] != n2
        or delta_arr.shape[-1] != n2
        or g_arr.M.shape[-2:] != (n2, n2)
        or g_arr.d.shape[-1] != n2
    ):
        raise ValueError(
            f"Incompatible bosonic moment shapes: Delta_R {delta_arr.shape}, "
            f"Gamma_b {gamma_arr.shape}, g.M {g_arr.M.shape}, g.d {g_arr.d.shape}."
        )
    return _batch.run_batched(
        _metaplectic_thermal_trace_single,
        delta_arr,
        gamma_arr,
        g_arr,
        ndims=(1, 2, MetaplecticElement(M=2, d=1, phase=0)),
    )


def metaplectic_from_generator(
    h_quad: Array,
    d_lin: Array | None = None,
    t: float | Array = 1.0,
    *,
    constant: float | Array = 0.0,
    n_steps: int | None = None,
) -> MetaplecticElement:
    r"""Exact $\mathrm{Mp}(2N)$ lift of $U(t) = \exp\!\big(-i t (\tfrac{1}{4}\mathbf{R}^{\mathsf{T}} h_{\mathrm{quad}} \mathbf{R} + \mathbf{d}_{\mathrm{lin}}^{\mathsf{T}}\mathbf{R} + c)\big)$.

    Uses a closed-form $(2N+2) \times (2N+2)$ affine matrix exponential for $(M(t), \mathbf{d}(t), \gamma(t))$
    (exact for all elliptic, hyperbolic, singular, and nilpotent quadratic generators) and
    lifts $M(t) = \exp(t \sigma h_{\mathrm{quad}})$ to $\mathrm{Mp}(2N)$ by exact repeated squaring
    with the continuous Siegel cocycle `boson_cocycle` (zero discretization error).
    """
    h_q = jnp.asarray(h_quad)
    h_q = 0.5 * (h_q + h_q.T)
    rdtype = h_q.dtype
    n2 = h_q.shape[-1]
    d_l = jnp.zeros(n2, dtype=rdtype) if d_lin is None else jnp.asarray(d_lin, dtype=rdtype)
    t_arr = jnp.asarray(t, dtype=rdtype)
    c_arr = jnp.asarray(constant, dtype=rdtype)

    K = bosons.apply_sigma(h_q)  # K = sigma h_quad in sp(2N, R)

    # Exact closed-form (M(t), d(t), theta(t) = int_0^t d_lin^T d(s) ds):
    A_aug = jnp.zeros((n2 + 2, n2 + 2), dtype=rdtype)
    A_aug = A_aug.at[0, 1 : n2 + 1].set(d_l)
    A_aug = A_aug.at[1 : n2 + 1, 1 : n2 + 1].set(K)
    A_aug = A_aug.at[1 : n2 + 1, n2 + 1].set(2.0 * bosons.apply_sigma(d_l, axis=-1))
    # Choose number of squarings k so ||(t / 2^k) K||_F <= 0.25 (strictly on identity sheet
    # and well inside Padé accuracy radius of jax.scipy.linalg.expm).
    if n_steps is not None:
        k = max(1, int(math.ceil(math.log2(max(1, int(n_steps))))))
    elif isinstance(t_arr, jax.core.Tracer) or isinstance(K, jax.core.Tracer):
        k = 10
    else:
        norm_tA = float(jnp.linalg.norm(t_arr * A_aug))
        k = 0 if norm_tA <= 0.25 else int(math.ceil(math.log2(4.0 * norm_tA)))

    dt_sub = t_arr / float(1 << k)
    E_sub = expm(dt_sub * A_aug)
    E_aug = E_sub
    for _ in range(k):
        E_aug = E_aug @ E_aug
    M_full = E_aug[1 : n2 + 1, 1 : n2 + 1]
    d_full = E_aug[1 : n2 + 1, n2 + 1]
    theta_disp = E_aug[0, n2 + 1]
    gamma = jnp.exp(-1j * (c_arr * t_arr + 0.5 * theta_disp))

    M_cur = E_sub[1 : n2 + 1, 1 : n2 + 1]
    phi_sub, _ = boson_circle_function(M_cur)
    # Principal square root with Re > 0 is exact on the identity sheet for ||dt_sub K||_F <= 0.25.
    chi_cur = jnp.sqrt(jnp.conj(phi_sub))
    chi_cur = jnp.where(chi_cur.real < 0.0, -chi_cur, chi_cur)

    for _ in range(k):
        eta = boson_cocycle(M_cur, M_cur)
        chi_cur = (chi_cur * chi_cur) * jnp.exp(-0.5j * eta)
        chi_cur = chi_cur / jnp.abs(chi_cur)
        M_cur = M_cur @ M_cur

    # Project chi_cur onto the exact fiber chi^2 = conj(phi(M_full)) to eliminate roundoff drift.
    phi_full, _ = boson_circle_function(M_full)
    chi_ref = jnp.sqrt(jnp.conj(phi_full))
    chi_exact = jnp.where(jnp.real(jnp.conj(chi_cur) * chi_ref) >= 0.0, chi_ref, -chi_ref)

    phase = gamma * chi_exact
    phase = phase / jnp.abs(phase)
    return MetaplecticElement(M=M_full, d=d_full, phase=phase)


# ---------------------------------------------------------------------------
# Part 3: Spin Group Spin(2N) Lift for Fermions (2409.11628)
# ---------------------------------------------------------------------------


def fermion_circle_function(M: Array) -> tuple[Array, Array]:
    r"""Return $(\phi(M), |\det C_M|)$ for $M \in \mathrm{SO}(2N, \mathbb{R})$ (`2409.11628`, Eq. 92)."""
    C_c, _ = _cd_complex_blocks(M)
    det_C = jnp.linalg.det(C_c)
    abs_det = jnp.abs(det_C)
    safe = jnp.where(abs_det > 0.0, abs_det, 1.0)
    return jnp.where(abs_det > 0.0, det_C / safe, 0.0 + 0.0j), abs_det


@jax.jit
def fermion_cocycle_factor(M1: Array, M2: Array) -> Array:
    r"""Exact continuous fermionic $\mathrm{Spin}(2N)$ cocycle factor $\exp\!\big(+\tfrac{i}{2}\eta(M_1, M_2)\big)$ (`2409.11628`).

    Evaluates the global polynomial square root of $\det(I - Z_{M_1} Z_{M_2^{\mathsf{T}}}^*)$ via
    Robledo's skew-symmetric Pfaffian identity

    $$
    P(X, Y) = (-1)^{N(N+1)/2} \mathrm{Pf}\!\begin{pmatrix} X & -I \\ I & -Y \end{pmatrix},
    \qquad P(X, Y)^2 = \det(I - X Y),
    $$

    using `pfaffian.pf`. Completely free of branch-cut jumps and negative-eigenvalue
    splitting instabilities.
    """
    n = M1.shape[-1] // 2
    C1, D1 = _cd_complex_blocks(M1)
    X = jnp.linalg.solve(C1, D1)
    X = 0.5 * (X - X.T)  # skew-symmetric for fermions (2409.11628, Lemma 3 Eq. 74)

    C2i, D2i = _cd_complex_blocks(M2.T)
    Z2i = jnp.linalg.solve(C2i, D2i)
    Y = 0.5 * (jnp.conj(Z2i) - jnp.conj(Z2i).T)

    eye = jnp.eye(n, dtype=X.dtype)
    B = jnp.block([[X, -eye], [eye, -Y]])
    sign = -1.0 if ((n * (n + 1) // 2) % 2 == 1) else 1.0
    p_val = sign * pfaffian.pf(B)
    p_abs = jnp.abs(p_val)
    safe_abs = jnp.where(p_abs > 0.0, p_abs, 1.0)
    return jnp.where(p_abs > 0.0, p_val / safe_abs, jnp.asarray(1.0 + 0.0j, dtype=p_val.dtype))


def _deterministic_so_stack(n2: int, start: int, stop: int, dtype) -> Array:
    r"""Build a `(stop - start, n2, n2)` batch of deterministic $\mathrm{SO}(2N)$ frame candidates via `vmap`."""
    k = jnp.arange(n2, dtype=dtype)
    idxs = jnp.arange(start, stop, dtype=dtype)

    def _one(idx: Array) -> Array:
        freq = 0.37 * idx + 0.13
        M_raw = jnp.sin(freq * (k[:, None] + 1.0) + 0.71 * (k[None, :] + 1.0) * idx)
        A = 0.35 * (M_raw - M_raw.T) / float(n2)
        return expm(A)

    return jax.vmap(_one)(idxs)


def _min_det_c(matrices: tuple[Array, ...]) -> Array:
    return jnp.min(jnp.stack([fermion_circle_function(mat)[1] for mat in matrices]))


def _choose_common_frame(
    M_list: tuple[Array, ...],
    T_candidates: tuple[Array, ...],
    *,
    tol: float = 1.0e-5,
) -> Array:
    r"""Pick $T \in \mathrm{SO}(2N)$ so all conjugated $T^{\mathsf{T}} M T$ stay well away from quasi-boundary $\mathcal{B}_G$."""
    n2 = M_list[0].shape[-1]
    dtype = M_list[0].dtype
    eye = jnp.eye(n2, dtype=dtype)
    # Try standard vacuum frame first, then existing frames, then deterministic SO(2N) perturbations.
    base = jnp.stack((eye, *T_candidates), axis=0)
    perturbs = _deterministic_so_stack(n2, 1, 12, dtype)
    candidates = jnp.concatenate((base, perturbs), axis=0)

    def _score(T: Array) -> Array:
        return _min_det_c(tuple(T.T @ mat @ T for mat in M_list))

    scores = jax.vmap(_score)(candidates)
    above = scores > tol
    best_idx = jnp.where(jnp.any(above), jnp.argmax(above), jnp.argmax(scores))
    return candidates[best_idx]


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinGroupElement:
    r"""Faithful lift of a fermionic Gaussian unitary in $\mathrm{Spin}(2N)$ (`2409.11628`).

    Represents the exact Hilbert-space unitary $U$ satisfying $U^\dagger A U = M A$
    via the equivalence class $(M, \psi, T_{\mathrm{ref}})$ (`2409.11628`, Propositions 3 and 4):

    - `M`: `(2*N, 2*N)` special orthogonal matrix in $\mathrm{SO}(2N, \mathbb{R})$.
    - `T_ref`: `(2*N, 2*N)` reference frame in $\mathrm{SO}(2N, \mathbb{R})$ defining
      $J_{\mathrm{ref}} = T_{\mathrm{ref}} J_0 T_{\mathrm{ref}}^{\mathsf{T}}$
      (defaults to $I$ whenever $|\det C_M| > 0$; avoids the measure-zero quasi-boundary $\mathcal{B}_G$).
    - `phase`: scalar unit complex $\psi$ in frame $T_{\mathrm{ref}}$
      ($\langle J_{\mathrm{ref}} | U | J_{\mathrm{ref}} \rangle = \psi\, |\det C|^{1/2}$).

    When $T_{\mathrm{ref}} = I$ and $\langle 0 | U | 0 \rangle \neq 0$,
    `phase` $= \langle 0 | U | 0 \rangle / |\langle 0 | U | 0 \rangle|$, so a $2\pi$
    rotation generated by $n - \frac{1}{2}$ returns $M = I$ and `phase` $= -1$.
    """

    M: Array
    phase: Array
    T_ref: Array

    @property
    def n_modes(self) -> int:
        return int(self.M.shape[-1] // 2)

    @classmethod
    def identity(cls, n_modes: int, *, dtype=jnp.float64) -> "SpinGroupElement":
        cdtype = jnp.result_type(dtype, 1j)
        eye = jnp.eye(2 * n_modes, dtype=dtype)
        return cls(M=eye, phase=jnp.asarray(1.0 + 0.0j, dtype=cdtype), T_ref=eye)

    def majorana_covariance(self) -> Array:
        r"""Majorana covariance $\Gamma_m = M (-\sigma) M^{\mathsf{T}}$ of $U |0\rangle$."""
        return self.M @ (-bosons.symplectic_matrix(self.n_modes, dtype=self.M.dtype)) @ self.M.T

    def nambu_covariance(self) -> Array:
        r"""Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$ of $U |0\rangle$."""
        return fermions.nambu_covariance(self.majorana_covariance())


def _transport_spin_phase(
    M_in_T1: Array,
    psi_T1: Array,
    S: Array,
    *,
    tol: float = 1.0e-7,
) -> Array:
    r"""Transport $\psi$ from frame $T_1$ to $T_2 = T_1 S$ via `2409.11628` Proposition 3 (Eq. 118).

    Pure-JAX (`jax.jit` / `jax.vmap` compatible): if the direct transition $S$ or
    $S^{\mathsf{T}} M_{T_1}$ hits the quasi-boundary $\mathcal{B}_G$, routes through
    a well-conditioned intermediate $\mathrm{SO}(2N)$ frame $S_1$ (Proposition 4).
    """
    n2 = M_in_T1.shape[-1]
    dtype = M_in_T1.dtype
    eye = jnp.eye(n2, dtype=dtype)
    is_id = jnp.max(jnp.abs(S - eye)) <= 1.0e-14

    def _do_transport(_):
        M_in_T2 = S.T @ M_in_T1 @ S
        direct_ok = _min_det_c((S.T, M_in_T1, S.T @ M_in_T1, S, M_in_T2)) > tol

        def _direct(_):
            # Guard operands so vmap never solves on a quasi-boundary matrix in the inactive branch.
            S_s = jnp.where(direct_ok, S, eye)
            M_s = jnp.where(direct_ok, M_in_T1, eye)
            c1 = fermion_cocycle_factor(S_s.T, M_s)
            c2 = fermion_cocycle_factor(S_s.T @ M_s, S_s)
            out = psi_T1 * c1 * c2
            return out / jnp.abs(out)

        def _two_hop(_):
            # Two-hop transport T1 -> T1 @ S1 -> T1 @ S (S = S1 @ S2) avoiding B_G.
            S1_all = _deterministic_so_stack(n2, 1, 16, dtype)

            def _hop_score(S1: Array) -> Array:
                S2 = S1.T @ S
                M_mid = S1.T @ M_in_T1 @ S1
                s1 = _min_det_c((S1.T, M_in_T1, S1.T @ M_in_T1, S1, M_mid))
                s2 = _min_det_c((S2.T, M_mid, S2.T @ M_mid, S2, M_in_T2))
                return jnp.minimum(s1, s2)

            scores = jax.vmap(_hop_score)(S1_all)
            above = scores > tol
            idx = jnp.where(jnp.any(above), jnp.argmax(above), jnp.argmax(scores))
            S1 = S1_all[idx]
            S2 = S1.T @ S
            M_mid = S1.T @ M_in_T1 @ S1
            hop_ok = scores[idx] > 0.0
            S1_s = jnp.where(hop_ok, S1, eye)
            S2_s = jnp.where(hop_ok, S2, eye)
            M1_s = jnp.where(hop_ok, M_in_T1, eye)
            Mm_s = jnp.where(hop_ok, M_mid, eye)
            psi_mid = (
                psi_T1
                * fermion_cocycle_factor(S1_s.T, M1_s)
                * fermion_cocycle_factor(S1_s.T @ M1_s, S1_s)
            )
            psi_mid = psi_mid / jnp.abs(psi_mid)
            psi_out = (
                psi_mid
                * fermion_cocycle_factor(S2_s.T, Mm_s)
                * fermion_cocycle_factor(S2_s.T @ Mm_s, S2_s)
            )
            return psi_out / jnp.abs(psi_out)

        return jax.lax.cond(direct_ok, _direct, _two_hop, None)

    return jax.lax.cond(is_id, lambda _: psi_T1, _do_transport, None)


def spin_change_frame(g: SpinGroupElement, T_new: Array) -> SpinGroupElement:
    r"""Re-express $g \in \mathrm{Spin}(2N)$ with respect to a new reference frame $T_{\mathrm{new}} \in \mathrm{SO}(2N)$."""
    M_old = g.T_ref.T @ g.M @ g.T_ref
    S = g.T_ref.T @ T_new
    psi_new = _transport_spin_phase(M_old, g.phase, S)
    return SpinGroupElement(M=g.M, phase=psi_new, T_ref=T_new)


def spin_inverse(g: SpinGroupElement) -> SpinGroupElement:
    r"""Exact group inverse $g^{-1}$ in $\mathrm{Spin}(2N)$ corresponding to $U^\dagger$."""
    return SpinGroupElement(M=g.M.T, phase=jnp.conj(g.phase), T_ref=g.T_ref)


def spin_compose(g1: SpinGroupElement, g2: SpinGroupElement) -> SpinGroupElement:
    r"""Exact group multiplication $g_1 g_2$ in $\mathrm{Spin}(2N)$ (`2409.11628`, Result 2 & Prop. 4)."""
    M12 = g1.M @ g2.M
    T_common = _choose_common_frame((g1.M, g2.M, M12), (g1.T_ref, g2.T_ref))
    g1_c = spin_change_frame(g1, T_common)
    g2_c = spin_change_frame(g2, T_common)

    M1_c = T_common.T @ g1.M @ T_common
    M2_c = T_common.T @ g2.M @ T_common
    cocycle = fermion_cocycle_factor(M1_c, M2_c)
    phase12 = g1_c.phase * g2_c.phase * cocycle
    phase12 = phase12 / jnp.abs(phase12)
    return SpinGroupElement(M=M12, phase=phase12, T_ref=T_common)


@jax.jit
def spin_vacuum_amplitude(g: SpinGroupElement, *, zero_tol: float = 1.0e-12) -> Array:
    r"""Exact complex vacuum matrix element $\langle 0 | U(g) | 0 \rangle$ including double-cover sign/phase."""
    _, abs_det_C = fermion_circle_function(g.M)
    nonzero = abs_det_C > zero_tol
    eye = jnp.eye(g.M.shape[-1], dtype=g.M.dtype)

    def _eval_nonzero(_):
        g_safe = SpinGroupElement(
            M=jnp.where(nonzero, g.M, eye),
            phase=g.phase,
            T_ref=jnp.where(nonzero, g.T_ref, eye),
        )
        g_vac = spin_change_frame(g_safe, eye)
        return g_vac.phase * jnp.sqrt(jnp.where(nonzero, abs_det_C, 1.0))

    return jax.lax.cond(
        nonzero,
        _eval_nonzero,
        lambda _: jnp.asarray(0.0 + 0.0j, dtype=g.phase.dtype),
        None,
    )


@jax.jit
def spin_overlap(g1: SpinGroupElement, g2: SpinGroupElement) -> Array:
    r"""Exact complex fermionic transition/interference amplitude $\langle 0 | g_1^\dagger g_2 | 0 \rangle$."""
    return spin_vacuum_amplitude(spin_compose(spin_inverse(g1), g2))


@jax.jit
def spin_from_generator(
    H_bdg: Array,
    t: float | Array = 1.0,
    *,
    constant: float | Array = 0.0,
    tol: float = 1.0e-6,
) -> SpinGroupElement:
    r"""Exact $\mathrm{Spin}(2N)$ lift of $U(t) = \exp\!\big(-i t (\frac{1}{2} C^\dagger H_{\mathrm{bdg}} C + c)\big)$ (`2409.11628`, Result 3b).

    Block-diagonalizes the real skew Majorana generator $K = -\frac{i}{2} W_m H_{\mathrm{bdg}} W_m^\dagger$
    as $K = O \big(\sigma \mathrm{diag}(\omega)\big) O^{\mathsf{T}}$ with $O \in \mathrm{SO}(2N, \mathbb{R})$.
    In the eigenframe $T_{\mathrm{ref}} = O$, $O^{\mathsf{T}} \exp(t K) O$ commutes with
    $J_0 = \sigma$ for all $t$, so $|\det C| = 1$ globally and
    $\psi_O(t) = \exp\!\big(-i c t + \frac{i}{2} t \sum_k \omega_k\big)$ is exact in closed form.
    Transports to the standard vacuum frame $T_{\mathrm{ref}} = I$ whenever $|\det C_{M(t)}| > \mathrm{tol}$.
    """
    H_arr = jnp.asarray(H_bdg)
    K = _majorana_generator_from_bdg(H_arr)
    t_arr = jnp.asarray(t, dtype=K.dtype)
    c_arr = jnp.asarray(constant, dtype=K.dtype)

    # majorana_schur_decomposition(-K) gives -K = O (-sigma D_omega) O^T => K = O (+sigma D_omega) O^T.
    O, omega = majorana_schur_decomposition(-K, special_orthogonal=True)
    # Exact spectral exponential M(t) = O exp(t sigma D_omega) O^T (avoids Padé norm loss at large t).
    c_w = jnp.cos(t_arr * omega)
    s_w = jnp.sin(t_arr * omega)
    R_diag = jnp.block([[jnp.diag(c_w), jnp.diag(s_w)], [-jnp.diag(s_w), jnp.diag(c_w)]])
    M_full = O @ R_diag @ O.T
    psi_O = jnp.exp(1j * (-c_arr * t_arr + 0.5 * t_arr * jnp.sum(omega)))
    g_O = SpinGroupElement(M=M_full, phase=psi_O, T_ref=O)

    _, abs_det_C = fermion_circle_function(M_full)
    use_vac = abs_det_C > tol
    eye = jnp.eye(K.shape[-1], dtype=K.dtype)

    def _to_vac(_):
        g_safe = SpinGroupElement(
            M=jnp.where(use_vac, g_O.M, eye),
            phase=g_O.phase,
            T_ref=jnp.where(use_vac, g_O.T_ref, eye),
        )
        return spin_change_frame(g_safe, eye)

    return jax.lax.cond(use_vac, _to_vac, lambda _: g_O, None)


__all__ = [
    "BosonSchmidtSpectrum",
    "FermionSchmidtSpectrum",
    "MetaplecticElement",
    "SpinGroupElement",
    "boson_circle_function",
    "boson_cocycle",
    "boson_schmidt_spectrum",
    "complement_sites",
    "fermion_circle_function",
    "fermion_cocycle_factor",
    "fermion_schmidt_spectrum",
    "majorana_schur_decomposition",
    "many_body_schmidt_probabilities",
    "metaplectic_compose",
    "metaplectic_from_generator",
    "metaplectic_inverse",
    "metaplectic_overlap",
    "metaplectic_thermal_trace",
    "metaplectic_vacuum_amplitude",
    "restrict_boson_covariance",
    "restrict_fermion_covariance",
    "restrict_majorana_covariance",
    "spin_change_frame",
    "spin_compose",
    "spin_from_generator",
    "spin_inverse",
    "spin_overlap",
    "spin_vacuum_amplitude",
    "williamson_decomposition",
]
