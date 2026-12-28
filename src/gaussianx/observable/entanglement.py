r"""Subsystem entanglement entropy diagnostics for spin-$1/2$ Cartan states (`2204.02923`), fermionic `GaussianSum` states (`2105.01088`), and bosonic symplectic Gaussian dynamics (`1710.04279`).

Provides:

- Exact $O(4^{|A|}|B|)$ partial-trace evaluation (`renyi2_purity_exact`, `renyi2_entropy`)
  and an unbiased Monte Carlo estimator for larger subsystems (`renyi2_purity_mc`).
- Division-free exact two-copy SWAP Rényi-2 purity and entropy for fermionic
  `GaussianSum` states (`gaussian_sum_renyi2_purity`, `gaussian_sum_renyi2_entropy`).
- Model-agnostic bosonic symplectic Lyapunov diagnostics and overflow-safe
  Gaussian entanglement trajectories (`symplectic_lyapunov_spectrum`,
  `subsystem_lyapunov_rate`, `boson_gaussian_entanglement_trajectory`,
  `boson_mode_renyi_entropy_from_log_nu`), reusing `gaussian.bosons` symplectic
  primitives directly.

Default entropy unit is **nats** (matching `NOTATION.md`), with optional
`units="bits"` for direct comparison against base-2 literature plots.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian import bosons, fermions
from ..gaussian.fermion_overlap import slater_gram
from ..geometry import expm
from ..vqs.gaussian_sum import GaussianSum, SlaterKet
from ..vqs.slater import SpinSlater


def spin_variance(phi: Array) -> Array:
    r"""Pole-safe spin-$z$ variance $v_n = 4 |\alpha_n|^2 |\beta_n|^2 = 1 - c_n^2$ of normalized spinors."""
    p_up = phi[..., 0].real ** 2 + phi[..., 0].imag ** 2
    p_dn = phi[..., 1].real ** 2 + phi[..., 1].imag ** 2
    return 4.0 * p_up * p_dn


@jax.jit
def _purity_sum(phi_A: Array, M_AB: Array, v_B: Array) -> Array:
    r"""The double sum of `renyi2_purity_exact` over the configurations of $A$."""
    n = phi_A.shape[0]
    bits = (jnp.arange(1 << n)[:, None] >> jnp.arange(n - 1, -1, -1)) & 1
    p = phi_A.real**2 + phi_A.imag**2
    probs = jnp.prod(jnp.where(bits == 0, p[:, 0], p[:, 1]), axis=1)
    angles = 0.25 * ((1.0 - 2.0 * bits.astype(M_AB.dtype)) @ M_AB)

    def add(total, term):
        prob, angle = term
        rest = jnp.prod(1.0 - v_B * jnp.sin(angle - angles) ** 2, axis=1)
        return total + prob * jnp.sum(probs * rest), None

    return jax.lax.scan(add, jnp.zeros((), dtype=M_AB.dtype), (probs, angles))[0]


def renyi2_purity_exact(
    phi: Array, M: Array, subsystem_A: Array | tuple[int, ...] | list[int]
) -> Array:
    r"""Exact Rényi-2 purity $q_A = \mathrm{Tr}(\rho_A^2)$ for spin-$1/2$ Cartan state $V(M) \bigotimes_n |\phi_n\rangle$.

    Outer local unitaries $U(w) = \bigotimes_n w_n$ leave subsystem entanglement invariant.
    Expanding $\rho_A$ in the computational basis of $A$ (complement $B$) gives

    $$
    q_A = \sum_{z_A, z'_A \in \{\pm 1\}^{|A|}} \prod_{i \in A} p_i(z_i)\, p_i(z'_i)
          \prod_{j \in B} \left(1 - v_j \sin^2\!\left(\frac{1}{4}\sum_{i \in A} M_{ij} (z_i - z'_i)\right)\right).
    $$

    Exact in $O(4^{|A|} |B|)$ time and $O(2^{|A|} |B|)$ memory (practical for $|A| \le 8$;
    use `renyi2_purity_mc` for larger subsystems).
    """
    n = phi.shape[0]
    A = np.array(_subsystem_modes(subsystem_A, n), dtype=int)
    B = np.setdiff1d(np.arange(n), A)
    if A.size == 0 or B.size == 0:
        return jnp.ones((), dtype=M.dtype)
    return _purity_sum(phi[A], 0.5 * (M + M.T)[A][:, B], spin_variance(phi[B]))


def _entropy_from_purity(purity: Array, units: Literal["nats", "bits"]) -> Array:
    r"""Rényi-2 entropy $-\ln \mathrm{Tr}\rho^2$, or its value in bits."""
    return -fermions.entropy_unit_scale(units) * jnp.log(jnp.maximum(purity, jnp.finfo(purity.dtype).tiny))


def renyi2_entropy(
    phi: Array,
    M: Array,
    subsystem_A: Array | tuple[int, ...] | list[int],
    *,
    units: Literal["nats", "bits"] = "nats",
) -> Array:
    r"""Exact Rényi-2 entanglement entropy $S_2(A) = -\log \mathrm{Tr}(\rho_A^2)$ in nats or bits."""
    return _entropy_from_purity(renyi2_purity_exact(phi, M, subsystem_A), units)


@jax.jit(static_argnames=("n_samples", "batch_size"))
def renyi2_purity_mc(
    key: Array, phi: Array, M: Array, subsystem: Array, *, n_samples: int = 16384, batch_size: int = 4096
) -> tuple[Array, Array]:
    r"""Monte Carlo estimate of the purity of `renyi2_purity_exact`, for subsystems of any size.

    The exact sum over $z_A$ and $z'_A$ is the average

    $$
    q_A = \mathbb{E}\left[\prod_{j \in B} \left(1 - v_j \sin^2\!\left(\frac{1}{2}\sum_{i \in A} m_i M_{ij}\right)\right)\right]
    $$

    over independent $m_i = (z_i - z'_i)/2$, equal to $\pm 1$ with probability $v_i / 4$ each and to
    $0$ otherwise. The samples are drawn on the smaller of $A$ and $B$, which have the same purity.

    Parameters
    ----------
    key : Array
        Random key.
    phi, M : Array
        Spinors `(N, 2)` and pair phases `(N, N)` of the state.
    subsystem : Array
        Boolean array `(N,)` that marks the sites of $A$. One compiled program serves all subsystems.
    n_samples, batch_size : int
        The samples are evaluated in batches; `n_samples` is rounded up to full batches.

    Returns
    -------
    tuple[Array, Array]
        The estimate and its standard error. The estimate is unbiased, but $-\ln q_A$ is too large
        on average by half the square of the relative error of $q_A$.
    """
    v = spin_variance(phi).astype(M.dtype)
    M = 0.5 * (M + M.T)
    sampled = jnp.where(2 * jnp.sum(subsystem) > v.size, ~subsystem, subsystem)
    flip = jnp.where(sampled, 0.25 * v, 0.0)
    rest = jnp.where(sampled, 0.0, v)
    batch = min(batch_size, n_samples)
    batches = -(-n_samples // batch)

    def moments(key):
        u = jax.random.uniform(key, (batch, v.size), dtype=M.dtype)
        m = jnp.where(u < flip, -1.0, jnp.where(u >= 1.0 - flip, 1.0, 0.0))
        q = jnp.prod(1.0 - rest * jnp.sin(0.5 * (m @ M)) ** 2, axis=1)
        return jnp.mean(q), jnp.mean(q * q)

    first, second = jax.tree.map(jnp.mean, jax.lax.map(moments, jax.random.split(key, batches)))
    return first, jnp.sqrt(jnp.maximum(second - first**2, 0.0) / (batches * batch - 1))


# ---------------------------------------------------------------------------
# Exact subsystem Rényi-2 purity & entropy for fermionic GaussianSum states
# ---------------------------------------------------------------------------


def _masked_overlaps(orbitals: Array, mask: Array) -> tuple[Array, Array]:
    r"""$U_\beta^\dagger P U_\alpha$, of shape `(M, M, K, K)`, for the sites that `mask` marks and for the others."""
    return tuple(jnp.einsum("bik,i,ail->bakl", orbitals.conj(), sites, orbitals) for sites in (mask, ~mask))


def _swap_determinants(A: Array, B: Array, alpha: Array, gamma: Array) -> Array:
    r"""$T_{\alpha\beta\gamma\delta}$ of `gaussian_sum_renyi2_purity` for all $(\beta, \delta)$."""
    m, k = A.shape[0], A.shape[-1]
    if k == 0:
        return jnp.ones((m, m), dtype=A.dtype)
    rows = ((B[:, None, alpha], A[:, None, gamma]), (-A[None, :, alpha], B[None, :, gamma]))
    return jnp.linalg.det(jnp.block([[jnp.broadcast_to(x, (m, m, k, k)) for x in row] for row in rows]))


def _slater_branches(state, site_order: Sequence[int] | Array | None = None) -> tuple[Array, tuple[Array, ...]]:
    """Coefficients of a superposition of Slater determinants, and its orbitals `(M, N, K)` for every spin."""
    if isinstance(state, (SlaterKet, SpinSlater)):
        state = GaussianSum.from_branches(jnp.ones(1, dtype=jax.tree.leaves(state)[0].real.dtype), [state])
    branches = state.branches if isinstance(state, GaussianSum) else None
    if isinstance(branches, SlaterKet):
        orbitals = (branches.orbitals,)
    elif isinstance(branches, SpinSlater):
        orbitals = (branches.down, branches.up)
    else:
        kind = type(state if branches is None else branches).__name__
        raise TypeError(f"The state must be a SlaterKet, a SpinSlater or a GaussianSum of these, got {kind}.")
    if site_order is not None:
        orbitals = tuple(orbital[:, jnp.asarray(site_order, dtype=int)] for orbital in orbitals)
    return state.coeffs, orbitals


@jax.jit
def _swap_purities(coeffs: Array, orbitals: tuple[Array, ...], masks: Array) -> Array:
    r"""The purity of `gaussian_sum_renyi2_purity` for the subsystem that every row of `masks` marks."""
    gram = math.prod(slater_gram(orbital) for orbital in orbitals)  # <beta|alpha>
    c = coeffs.astype(jnp.result_type(coeffs, gram))
    norm = jnp.real(jnp.vdot(c, gram @ c))
    bras = jnp.outer(c, c).conj()
    # The terms (alpha, gamma) and (gamma, alpha) are equal.
    alpha, gamma = np.triu_indices(c.size)
    pairs = (jnp.asarray(alpha), jnp.asarray(gamma), jnp.asarray(np.where(alpha == gamma, 1, 2)))

    def purity(mask):
        overlaps = [_masked_overlaps(orbital, mask) for orbital in orbitals]

        def add(total, pair):
            alpha, gamma, weight = pair
            swap = math.prod(_swap_determinants(*overlap, alpha, gamma) for overlap in overlaps)
            return total + weight * jnp.real(c[alpha] * c[gamma] * jnp.sum(bras * swap)), None

        total = jax.lax.scan(add, jnp.zeros_like(norm), pairs)[0]
        trivial = jnp.all(mask) | ~jnp.any(mask)
        return jnp.where(trivial, 1.0, total / jnp.maximum(norm**2, jnp.finfo(norm.dtype).tiny))

    return jax.lax.map(purity, masks)


def _subsystem_modes(indices: Sequence[int] | Array | np.ndarray, n_modes: int) -> tuple[int, ...]:
    """Sorted distinct modes of a subsystem, checked to lie in `range(n_modes)`."""
    modes = tuple(sorted({int(i) for i in np.asarray(indices).ravel()}))
    if any(i < 0 or i >= n_modes for i in modes):
        raise ValueError(f"The modes of a subsystem must lie in [0, {n_modes - 1}], got {modes}.")
    return modes


def gaussian_sum_renyi2_purity(
    state,
    subsystem_sites: Array | Sequence[int],
) -> Array:
    r"""Exact division-free subsystem Rényi-2 purity $\mathrm{Tr}(\rho_A^2)$ for fermionic `GaussianSum`.

    Supports `GaussianSum[SlaterKet]`, `GaussianSum[SpinSlater]`, and single `SlaterKet` /
    `SpinSlater` states without forming a Fock-space basis. Evaluates the exact two-copy
    fermionic SWAP determinant identity (avoiding all $1 / G_{\alpha\beta}$ singularities
    in Boutin & Bauer `2105.01088` Appendix B, so orthogonal branch pairs $S_{\alpha\beta} = 0$
    are exact to machine precision):

    $$
    \mathrm{Tr}(\rho_A^2)
    = \frac{1}{(c^\dagger S c)^2}
      \sum_{\alpha,\beta,\gamma,\delta=1}^{M}
      c_\alpha c_\beta^* c_\gamma c_\delta^* \,
      T_{\alpha\beta\gamma\delta}(A),
    \qquad
    T_{\alpha\beta\gamma\delta}(A)
    = \det\!\begin{pmatrix}
        U_\beta^\dagger P_B U_\alpha & U_\beta^\dagger P_A U_\gamma \\
        -U_\delta^\dagger P_A U_\alpha & U_\delta^\dagger P_B U_\gamma
      \end{pmatrix},
    $$

    factorized across spin sectors as $T^{\mathrm{spin}} = T^\downarrow T^\uparrow$ for
    `SpinSlater`, and accumulated via a memory-bounded `jax.lax.scan` over the
    $M(M+1)/2$ symmetric $(\alpha \le \gamma)$ pairs ($O(M^2 K^2)$ peak memory).
    """
    coeffs, orbitals = _slater_branches(state)
    n_sites = orbitals[0].shape[-2]
    mask = np.isin(np.arange(n_sites), _subsystem_modes(subsystem_sites, n_sites))
    return _swap_purities(coeffs, orbitals, jnp.asarray(mask[None]))[0]


def gaussian_sum_renyi2_entropy(
    state,
    subsystem_sites: Array | Sequence[int],
    *,
    units: Literal["nats", "bits"] = "nats",
) -> Array:
    r"""Exact subsystem Rényi-2 entanglement entropy $S_2(A) = -\ln \mathrm{Tr}(\rho_A^2)$ for fermionic `GaussianSum`.

    Defaults to **nats** (matching `NOTATION.md`), with optional `units="bits"`.
    Supports `GaussianSum[SlaterKet]`, `GaussianSum[SpinSlater]`, and single
    `SlaterKet` / `SpinSlater` states directly in the orbital representation
    (without forming a Fock basis), using a division-free formula that handles
    orthogonal branch pairs ($S_{\alpha\beta} = 0$) exactly.
    """
    return _entropy_from_purity(gaussian_sum_renyi2_purity(state, subsystem_sites), units)


def gaussian_sum_renyi2_profile(
    state,
    cut_sizes: Sequence[int] | Array | None = None,
    *,
    site_order: Sequence[int] | Array | None = None,
    units: Literal["nats", "bits"] = "nats",
    return_purity: bool = False,
) -> Array | tuple[Array, Array]:
    r"""Rényi-2 entropies of the contiguous cuts of a superposition of Slater determinants.

    The cut $\ell$ separates $A_\ell = \{\pi_0, \dots, \pi_{\ell-1}\}$ from the other sites, where $\pi$ is
    `site_order` (default: the order of the sites) and $\ell$ runs over `cut_sizes` (default:
    $1, \dots, N - 1$). The state is one of those of `gaussian_sum_renyi2_purity`. One compiled
    program serves all cuts. With `return_purity=True` the purities $\mathrm{Tr}(\rho_{A_\ell}^2)$
    are returned as well.
    """
    coeffs, orbitals = _slater_branches(state, site_order)
    n_sites = orbitals[0].shape[-2]
    cuts = jnp.arange(1, n_sites) if cut_sizes is None else jnp.asarray(cut_sizes, dtype=int).ravel()
    purities = _swap_purities(coeffs, orbitals, jnp.arange(n_sites) < cuts[:, None])
    entropies = _entropy_from_purity(purities, units)
    return (entropies, purities) if return_purity else entropies


# ---------------------------------------------------------------------------
# Bosonic symplectic Lyapunov spectra and dynamical entanglement (`1710.04279`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class JordanBlock:
    r"""Real Jordan normal form block of a symplectic generator $K \in \mathfrak{sp}(2N, \mathbb{R})$.

    Attributes
    ----------
    eigenvalue : complex
        Cluster eigenvalue $\kappa = \lambda + i\omega$ with $\omega \ge 0$.
    size : int
        Jordan chain length $m_k(\kappa) \ge 1$ (`size == 1` is diagonalizable;
        `size >= 2` is a non-diagonalizable Jordan block).
    is_complex_pair : bool
        ``True`` when $\omega > 0$ represents a conjugate pair $\lambda \pm i\omega$
        whose real block dimension is $2 m_k(\kappa)$; ``False`` for a real eigenvalue
        whose real block dimension is $m_k(\kappa)$.
    """

    eigenvalue: complex
    size: int
    is_complex_pair: bool

    @property
    def real_dim(self) -> int:
        """Real phase-space dimension occupied by this Jordan block."""
        return 2 * self.size if self.is_complex_pair else self.size


@dataclass(frozen=True, slots=True)
class SymplecticLyapunovSpectrum:
    r"""Lyapunov spectrum, Kolmogorov–Sinai rate, and Jordan-block classification of $K = \sigma h_b$.

    Follows Hackl, Bianchi, Modak, and Rigol (`arXiv:1710.04279`, Sec. III and App. A).

    Attributes
    ----------
    eigenvalues : np.ndarray
        Complex eigenvalues $\kappa_i = \lambda_i + i\omega_i$ of $K$, sorted by
        descending real part $\lambda_i$.
    lyapunov_exponents : np.ndarray
        Real parts $\lambda_i = \mathrm{Re}(\kappa_i)$ sorted descending (shape `(2*N,)`).
    positive_exponents : np.ndarray
        Strictly positive Lyapunov exponents $\lambda_i > \mathrm{tol}$.
    ks_rate : float
        Kolmogorov–Sinai entropy rate $h_{\mathrm{KS}} = \sum_{\lambda_i > 0} \lambda_i$.
    classification : Literal["stable", "metastable_jordan", "hyperbolic"]
        Dynamical class of $K$: ``"hyperbolic"`` when $\max_i \lambda_i > \mathrm{tol}$,
        ``"metastable_jordan"`` when $\max_i \lambda_i \le \mathrm{tol}$ and $K$ has at
        least one non-diagonalizable Jordan block (`max_jordan_size >= 2`), and
        ``"stable"`` when all eigenvalues are purely imaginary and diagonalizable.
    jordan_blocks : tuple[JordanBlock, ...]
        Real Jordan block decomposition of $K^{\mathsf{T}}$ summing to dimension $2N$.
    max_jordan_size : int
        Maximum Jordan chain length across all blocks.
    metastable_dim : int
        Total real phase-space dimension of zero-Lyapunov non-diagonalizable blocks
        ($|\lambda| \le \mathrm{tol}$, `size >= 2`).
    symplectic_defect : float
        Algebra defect $\max |K \sigma + \sigma K^{\mathsf{T}}|$.
    """

    eigenvalues: np.ndarray
    lyapunov_exponents: np.ndarray
    positive_exponents: np.ndarray
    ks_rate: float
    classification: Literal["stable", "metastable_jordan", "hyperbolic"]
    jordan_blocks: tuple[JordanBlock, ...]
    max_jordan_size: int
    metastable_dim: int
    symplectic_defect: float


@dataclass(frozen=True, slots=True)
class SubsystemLyapunovRate:
    r"""Exact asymptotic entanglement production coefficients $(\Lambda_A, C_A)$ for subsystem $A$.

    In $S_A(t) = \Lambda_A t + C_A \ln(t) + X_A(t)$ (`arXiv:1710.04279`, Eq. (1) and Theorems 1–3),
    $\Lambda_A$ is the asymptotic linear rate and $C_A \in \mathbb{Z}_{\ge 0}$ is the exact
    logarithmic coefficient (both computed via exact subspace projection onto the generalized
    eigenspaces and Jordan chains of $K^{\mathsf{T}}$).

    Attributes
    ----------
    lambda_A : float
        Exact linear entanglement production rate $\Lambda_A$ for subsystem $A$ (in `units`).
    log_coeff_A : int
        Exact integer logarithmic coefficient $C_A$ in $S_A(t) \sim \Lambda_A t + C_A \ln(t)$
        (nats convention; multiply by $1 / \ln 2$ when comparing base-2 slopes).
    log_rate_A : float
        Logarithmic slope $C_A$ scaled into the requested entropy `units` (`"nats"` or `"bits"`).
    generic_lambda_max : float
        Generic maximal linear rate $\Lambda_{\max}^{2 N_A}$ of Theorem 2–3 (in `units`).
    generic_log_coeff_max : int
        Generic maximal integer logarithmic coefficient $C_{\max}^{2 N_A}$ of Theorem 2–3.
    is_generic : bool
        ``True`` if subsystem $A$ achieves the generic maximal $(\Lambda_{\max}^{2 N_A}, C_{\max}^{2 N_A})$.
    ks_rate : float
        Total Kolmogorov–Sinai rate $h_{\mathrm{KS}}$ (in `units`), satisfying $\Lambda_A \le h_{\mathrm{KS}}$.
    subsystem_indices : tuple[int, ...]
        Sorted physical mode indices belonging to subsystem $A$.
    units : Literal["nats", "bits"]
        Entropy unit convention.
    spectrum : SymplecticLyapunovSpectrum
        Full symplectic Lyapunov spectrum of $K$.
    """

    lambda_A: float
    log_coeff_A: int
    log_rate_A: float
    generic_lambda_max: float
    generic_log_coeff_max: int
    is_generic: bool
    ks_rate: float
    subsystem_indices: tuple[int, ...]
    units: Literal["nats", "bits"]
    spectrum: SymplecticLyapunovSpectrum


@dataclass(frozen=True, slots=True)
class BosonEntanglementTrajectory:
    r"""Time-resolved bosonic Gaussian subsystem entropies and log symplectic eigenvalues.

    Attributes
    ----------
    times : Array
        Time grid of shape `(n_times,)`.
    log_symplectic_eigenvalues : Array
        Ascending log symplectic eigenvalues $\ln \nu_k(t) \ge 0$ of $[\Gamma_b(t)]_A$
        with shape `(n_times, N_A)`.
    von_neumann : Array
        Subsystem von Neumann entropy $S_A(t)$ of shape `(n_times,)` in `units`.
    renyi2 : Array
        Subsystem Rényi-2 entropy $R_A(t) = S_A^{(2)}(t) = \sum_k \ln \nu_k(t)$ of shape
        `(n_times,)` in `units`.
    renyi : dict[float, Array]
        Mapping from each requested order $\alpha \in \text{renyi\_alphas}$ to
        $S_A^{(\alpha)}(t)$ of shape `(n_times,)` in `units`.
    units : Literal["nats", "bits"]
        Entropy unit convention (`"nats"` or `"bits"`).
    """

    times: Array
    log_symplectic_eigenvalues: Array
    von_neumann: Array
    renyi2: Array
    renyi: dict[float, Array]
    units: Literal["nats", "bits"]


def _nullspace_svd(mat: np.ndarray, rtol: float) -> np.ndarray:
    """Return an orthonormal column basis of ``ker(mat)`` via SVD."""
    n = mat.shape[1]
    if mat.shape[0] == 0:
        return np.eye(n, dtype=mat.dtype)
    _, s, Vh = np.linalg.svd(mat, full_matrices=True)
    s_ref = max(float(s[0]) if s.size else 0.0, 1.0)
    rank = int(np.sum(s > rtol * s_ref))
    return Vh[rank:, :].conj().T


def _orth_complement(Q: np.ndarray) -> np.ndarray:
    """Return an orthonormal column basis of ``span(Q)^perp``."""
    n, k = Q.shape
    if k == 0:
        return np.eye(n, dtype=Q.dtype)
    if k >= n:
        return np.zeros((n, 0), dtype=Q.dtype)
    U, _, _ = np.linalg.svd(Q, full_matrices=True)
    return U[:, k:]


def _check_generator(K: Array | np.ndarray) -> np.ndarray:
    K_np = np.asarray(K, dtype=np.float64)
    if K_np.ndim != 2 or K_np.shape[0] != K_np.shape[1] or K_np.shape[0] % 2:
        raise ValueError(
            f"Symplectic generator K must have square even shape (2*N, 2*N), got {K_np.shape}."
        )
    return K_np


def _jordan_chains(shifted: np.ndarray, scale: float, alg_mult: int, rank_tol: float) -> list[list[np.ndarray]]:
    r"""Jordan chains $[v^1, \dots, v^m]$ of the nilpotent part of `shifted` $= K^{\mathsf{T}} - \kappa I$.

    The nested kernels $\ker\,(K^{\mathsf{T}} - \kappa I)^m$ follow from the recurrence
    $E^{(m)} = \{v : (Q_{m-1}^{\perp})^{\dagger} (K^{\mathsf{T}} - \kappa I) v = 0\}$ without
    matrix powers. Each chain satisfies $(K^{\mathsf{T}} - \kappa I) v^l = v^{l-1}$.
    """
    n2 = shifted.shape[0]
    kernels = [np.zeros((n2, 0), dtype=shifted.dtype)]
    while kernels[-1].shape[1] < alg_mult and len(kernels) <= n2:
        complement = _orth_complement(kernels[-1])
        kernel = _nullspace_svd(complement.conj().T @ shifted / scale, rank_tol)
        if kernel.shape[1] <= kernels[-1].shape[1]:
            break
        kernels.append(kernel)

    m_max = len(kernels) - 1
    dims = [q.shape[1] for q in kernels] + [kernels[-1].shape[1]]
    by_level: dict[int, list[np.ndarray]] = {lv: [] for lv in range(1, m_max + 1)}
    chains = []
    for m in range(m_max, 0, -1):
        # Number of chains of length exactly m.
        count = 2 * dims[m] - dims[m - 1] - dims[m + 1]
        if count <= 0:
            continue
        excluded = np.hstack([kernels[m - 1]] + [v[:, None] for v in by_level[m]])
        tops = kernels[m]
        if excluded.shape[1]:
            basis, _ = np.linalg.qr(excluded)
            tops = tops - basis @ (basis.conj().T @ tops)
        tops, _, _ = np.linalg.svd(tops, full_matrices=False)
        for k in range(count):
            chain = [tops[:, k]]
            for _ in range(m - 1):
                chain.append(shifted @ chain[-1])
            chain.reverse()
            for level, vec in enumerate(chain, start=1):
                by_level[level].append(vec)
            chains.append(chain)
    return chains


def _staircase_jordan_decomposition(
    K_mat: np.ndarray,
    *,
    tol: float = 1e-9,
    cluster_tol: float | None = None,
    rank_tol: float = 1e-8,
) -> tuple[
    tuple[JordanBlock, ...],
    list[tuple[float, list[np.ndarray]]],
    np.ndarray,
]:
    r"""Compute the real Jordan normal form of $K^{\mathsf{T}}$ via the SVD staircase algorithm.

    Eigenvalues are clustered and replaced by cluster means, which cancels the
    $O(\epsilon^{1/m})$ splitting of an $m$-fold defective eigenvalue.

    Returns ``(blocks, chains, eigenvalues)``. Each entry of ``chains`` is
    ``(lam, [v^1, ..., v^m])`` with real vectors: a Jordan chain of $K^{\mathsf{T}}$
    for a real eigenvalue $\lambda$, or the real and imaginary parts of a
    complex chain for $\lambda + i\omega$.
    """
    KT = _check_generator(K_mat).T
    n2 = KT.shape[0]
    norm_K = max(float(np.linalg.norm(KT, ord="fro")), 1.0)
    raw_eigs = np.linalg.eigvals(KT)

    c_tol = (
        float(cluster_tol)
        if cluster_tol is not None
        else min(1e-5, max(1e-7, math.sqrt(max(tol, 1e-16)))) * norm_K
    )

    # Single-linkage clustering of eigenvalues to cancel O(eps^{1/m}) Jordan splitting.
    used = np.zeros(n2, dtype=bool)
    raw_clusters: list[tuple[complex, int]] = []
    for i in range(n2):
        if used[i]:
            continue
        cluster = [i]
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j in range(n2):
                if not used[j] and any(abs(raw_eigs[j] - raw_eigs[c]) <= c_tol for c in cluster):
                    cluster.append(j)
                    used[j] = True
                    changed = True
        center = complex(np.mean(raw_eigs[cluster]))
        if abs(center.imag) <= c_tol:
            center = complex(center.real, 0.0)
        raw_clusters.append((center, len(cluster)))

    # Keep distinct real clusters and upper-half-plane representatives of conjugate pairs.
    clusters: list[tuple[complex, int, bool]] = []
    for val, mult in raw_clusters:
        if val.imag < -1e-12:
            continue
        if val.imag == 0.0:
            merged_idx = None
            for idx, (mv, mm, is_c) in enumerate(clusters):
                if (not is_c) and abs(mv - val) <= c_tol:
                    merged_idx = idx
                    clusters[idx] = (
                        (mv * mm + val * mult) / (mm + mult),
                        mm + mult,
                        False,
                    )
                    break
            if merged_idx is None:
                clusters.append((val, mult, False))
        else:
            clusters.append((val, mult, True))

    blocks: list[JordanBlock] = []
    chains: list[tuple[float, list[np.ndarray]]] = []
    clean_eigs: list[complex] = []

    for val, alg_mult, is_c in clusters:
        lam = float(val.real)
        if abs(lam) <= tol * norm_K:
            lam = 0.0
        kappa = complex(lam, val.imag) if is_c else lam
        shifted = KT.astype(np.complex128 if is_c else np.float64) - kappa * np.eye(n2)
        for chain in _jordan_chains(shifted, norm_K, alg_mult, rank_tol):
            blocks.append(JordanBlock(complex(kappa), len(chain), is_c))
            if is_c:
                chains.append((lam, [math.sqrt(2.0) * v.real for v in chain]))
                chains.append((lam, [math.sqrt(2.0) * v.imag for v in chain]))
                clean_eigs.extend([kappa, kappa.conjugate()] * len(chain))
            else:
                chains.append((lam, chain))
                clean_eigs.extend([complex(kappa)] * len(chain))

    # Sort eigenvalues deterministically by descending Re, descending |Im|, descending Im.
    eig_arr = np.asarray(clean_eigs if len(clean_eigs) == n2 else raw_eigs, dtype=np.complex128)
    order = sorted(
        range(eig_arr.size),
        key=lambda i: (
            round(float(eig_arr[i].real), 10),
            round(abs(float(eig_arr[i].imag)), 10),
            float(eig_arr[i].imag),
        ),
        reverse=True,
    )
    eig_sorted = eig_arr[order]

    blocks_sorted = tuple(
        sorted(
            blocks,
            key=lambda b: (
                round(float(b.eigenvalue.real), 10),
                b.size,
                round(float(b.eigenvalue.imag), 10),
            ),
            reverse=True,
        )
    )
    return blocks_sorted, chains, eig_sorted


def _lyapunov_spectrum_and_chains(
    K: Array | np.ndarray, tol: float, cluster_tol: float | None
) -> tuple[SymplecticLyapunovSpectrum, list[tuple[float, list[np.ndarray]]]]:
    K_np = _check_generator(K)
    x_rows, p_rows = np.split(K_np.T, 2)
    sigma_K_T = np.concatenate((p_rows, -x_rows))
    blocks, chains, eig_sorted = _staircase_jordan_decomposition(
        K_np, tol=tol, cluster_tol=cluster_tol
    )
    lyap = np.real(eig_sorted).copy()
    lyap[np.abs(lyap) <= tol] = 0.0
    pos = lyap[lyap > tol]
    max_j = max((b.size for b in blocks), default=1)
    spectrum = SymplecticLyapunovSpectrum(
        eigenvalues=eig_sorted,
        lyapunov_exponents=lyap,
        positive_exponents=pos,
        ks_rate=float(np.sum(pos)),
        classification="hyperbolic" if pos.size else "metastable_jordan" if max_j >= 2 else "stable",
        jordan_blocks=blocks,
        max_jordan_size=max_j,
        metastable_dim=sum(
            b.real_dim for b in blocks if b.size >= 2 and abs(float(b.eigenvalue.real)) <= tol
        ),
        # K sigma + sigma K^T vanishes on the symplectic algebra.
        symplectic_defect=float(np.max(np.abs(sigma_K_T - sigma_K_T.T), initial=0.0)),
    )
    return spectrum, chains


def symplectic_lyapunov_spectrum(
    K: Array | np.ndarray,
    *,
    tol: float = 1e-9,
    cluster_tol: float | None = None,
) -> SymplecticLyapunovSpectrum:
    r"""Compute the exact Lyapunov spectrum, Kolmogorov–Sinai rate, and Jordan classification of $K = \sigma h_b$.

    For a quadratic bosonic Hamiltonian $\hat{H} = \frac{1}{4} R^{\mathsf{T}} h_b R$ in
    blocked $(x, p)$ order (`NOTATION.md`), the symplectic generator $K = \sigma h_b$
    lies in $\mathfrak{sp}(2N, \mathbb{R})$ ($K \sigma + \sigma K^{\mathsf{T}} = 0$).
    Its eigenvalues $\kappa_i = \lambda_i + i\omega_i$ determine the exact dynamical regime
    (`arXiv:1710.04279`, Sec. III.A):

    - ``"hyperbolic"``: $\max_i \lambda_i > \mathrm{tol}$, with Kolmogorov–Sinai rate
      $h_{\mathrm{KS}} = \sum_{\lambda_i > 0} \lambda_i > 0$ (linear entanglement growth).
    - ``"metastable_jordan"``: $\max_i \lambda_i \le \mathrm{tol}$ and $K$ is
      non-diagonalizable (`max_jordan_size >= 2`, logarithmic entanglement growth).
    - ``"stable"``: all eigenvalues are purely imaginary and diagonalizable (bounded
      quasi-periodic entanglement oscillations).

    Parameters
    ----------
    K : Array or np.ndarray
        Real symplectic generator of shape `(2*N, 2*N)` in blocked $(x, p)$ order.
    tol : float, optional
        Threshold separating zero and nonzero Lyapunov exponents.
    cluster_tol : float or None, optional
        Optional eigenvalue clustering tolerance for the SVD staircase Jordan analysis.

    Returns
    -------
    SymplecticLyapunovSpectrum
        Sorted eigenvalues, Lyapunov exponents, $h_{\mathrm{KS}}$, regime classification,
        and real Jordan block structure.
    """
    return _lyapunov_spectrum_and_chains(K, tol, cluster_tol)[0]


def _generic_maximal_growth(
    blocks: tuple[JordanBlock, ...], n_sub_dim: int
) -> tuple[float, int]:
    r"""Evaluate Hackl–Bianchi–Modak–Rigol Theorem 2 $(\Lambda_{\max}^L, C_{\max}^L)$ for $L = 2 N_A$."""
    weights: list[tuple[float, int]] = []
    for blk in blocks:
        lam = float(blk.eigenvalue.real)
        m = blk.size
        mult = 2 if blk.is_complex_pair else 1
        for lv in range(1, m + 1):
            p_val = 2 * lv - 1 - m
            for _ in range(mult):
                weights.append((lam, p_val))
    weights.sort(key=lambda pair: (round(pair[0], 10), pair[1]), reverse=True)
    top = weights[:n_sub_dim]
    return float(sum(w[0] for w in top)), int(sum(w[1] for w in top))


def subsystem_lyapunov_rate(
    K: Array | np.ndarray,
    subsystem_indices: Sequence[int] | Array | np.ndarray,
    *,
    tol: float = 1e-9,
    cluster_tol: float | None = None,
    units: Literal["nats", "bits"] = "nats",
) -> SubsystemLyapunovRate:
    r"""Compute Hackl–Bianchi–Modak–Rigol's exact subsystem entanglement rates $(\Lambda_A, C_A)$.

    Evaluates the exact asymptotic growth

    $$
    S_A(t) = \Lambda_A \, t + C_A \ln(t) + X_A(t)
    $$

    for an arbitrary subsystem $A \subset \{0, \dots, N-1\}$ (both generic and
    non-generic/decoupled subsystems) by projecting the $2 N_A$-dimensional dual
    subspace $A^* = \mathrm{span}\{\hat{q}_i, \hat{p}_i : i \in A\}$ onto the real
    Jordan chains of $K^{\mathsf{T}}$ and performing exact matroid-greedy basis
    selection over $(\mathbb{E}, \Delta \mathbb{P})$ (`arXiv:1710.04279`, Theorems 1–3).

    Parameters
    ----------
    K : Array or np.ndarray
        Real symplectic generator $K = \sigma h_b$ of shape `(2*N, 2*N)` in blocked $(x, p)$ order.
    subsystem_indices : sequence of int or Array
        Physical mode indices $i \in \{0, \dots, N-1\}$ defining subsystem $A$.
    tol : float, optional
        Threshold separating zero and nonzero Lyapunov exponents.
    cluster_tol : float or None, optional
        Optional eigenvalue clustering tolerance for Jordan-block analysis.
    units : Literal["nats", "bits"], optional
        Entropy unit convention (default ``"nats"``).

    Returns
    -------
    SubsystemLyapunovRate
        Exact subsystem linear rate $\Lambda_A$, integer logarithmic coefficient $C_A$,
        generic Theorem 2–3 bounds, genericity flag, and underlying spectrum.
    """
    scale = fermions.entropy_unit_scale(units)
    K_np = _check_generator(K)
    n_modes = K_np.shape[0] // 2
    sub_list = _subsystem_modes(subsystem_indices, n_modes)

    spec, chains = _lyapunov_spectrum_and_chains(K_np, tol, cluster_tol)
    n_A = len(sub_list)
    dim_A = 2 * n_A
    gen_lam, gen_c = _generic_maximal_growth(spec.jordan_blocks, dim_A)

    if n_A == 0 or n_A == n_modes:
        return SubsystemLyapunovRate(
            lambda_A=0.0,
            log_coeff_A=0,
            log_rate_A=0.0,
            generic_lambda_max=scale * gen_lam,
            generic_log_coeff_max=gen_c,
            is_generic=(abs(gen_lam) <= tol and gen_c == 0),
            ks_rate=scale * spec.ks_rate,
            subsystem_indices=sub_list,
            units=units,
            spectrum=spec,
        )

    # One (exponent, level, chain) label per Jordan vector, in column order of W.
    meta = [(lam, lv, cid) for cid, (lam, ch) in enumerate(chains) for lv in range(1, len(ch) + 1)]
    n2 = 2 * n_modes
    if len(meta) != n2:
        raise ValueError(
            f"The Jordan staircase resolved {len(meta)} of {n2} generalized eigenvectors; "
            "adjust tol or cluster_tol."
        )
    W = np.column_stack([vec for _, ch in chains for vec in ch])

    E_A = np.eye(n2)[:, [*sub_list, *(i + n_modes for i in sub_list)]]
    C_mat = np.linalg.solve(W, E_A)
    T_mat = C_mat.T  # (2*n_A, 2*N)
    col_norms = np.linalg.norm(T_mat, axis=0)
    t_scale = max(float(np.max(col_norms)) if col_norms.size else 1.0, 1.0)
    indep_tol = 1e-9

    picked_cols: list[np.ndarray] = []
    s_picked = [0] * len(chains)
    used_vec = [False] * n2
    lam_sum = 0.0
    c_sum = 0

    for _ in range(dim_A):
        cands = [
            (meta[j][0], (meta[j][1] - 1) - s_picked[meta[j][2]], j)
            for j in range(n2)
            if not used_vec[j]
        ]
        cands.sort(key=lambda item: (round(item[0], 9), item[1]), reverse=True)
        for lam_v, dc, j in cands:
            col = T_mat[:, j]
            if col_norms[j] <= indep_tol * t_scale:
                continue
            if picked_cols:
                B = np.column_stack(picked_cols + [col])
                sv = np.linalg.svd(B, compute_uv=False)
                if sv[-1] <= indep_tol * max(float(sv[0]), 1.0):
                    continue
            picked_cols.append(col)
            used_vec[j] = True
            s_picked[meta[j][2]] += 1
            lam_sum += lam_v
            c_sum += dc
            break

    if abs(lam_sum) <= tol * max(1.0, spec.ks_rate):
        lam_sum = 0.0
    is_gen = (abs(lam_sum - gen_lam) <= max(1e-7, 1e-6 * abs(gen_lam))) and (c_sum == gen_c)
    return SubsystemLyapunovRate(
        lambda_A=scale * lam_sum,
        log_coeff_A=int(c_sum),
        log_rate_A=scale * float(c_sum),
        generic_lambda_max=scale * gen_lam,
        generic_log_coeff_max=int(gen_c),
        is_generic=is_gen,
        ks_rate=scale * spec.ks_rate,
        subsystem_indices=sub_list,
        units=units,
        spectrum=spec,
    )


def boson_mode_renyi_entropy_from_log_nu(
    log_nu: Array,
    alpha: float = 1.0,
) -> Array:
    r"""Overflow-safe bosonic mode Rényi-$\alpha$ entropy (nats) from $\ell = \ln \nu \ge 0$.

    Evaluates $S^{(\alpha)}(\nu)$ directly from $\ell = \ln \nu$ so arbitrarily large
    symplectic eigenvalues ($\ell \gg 1$, e.g., $\nu \sim e^{80}$) never overflow:

    - $\alpha = 1$: delegates to `gaussian.bosons.mode_entropy_from_nu` for $\ell \le 20$
      and switches smoothly (to $< 10^{-17}$ discrepancy) to the exact expansion
      $\ell + (1 - \ln 2) - \frac{1}{6} e^{-2\ell} - \frac{1}{20} e^{-4\ell}$ for $\ell > 20$.
    - $\alpha = 2$: exact identity $S^{(2)}(\nu) = \ln \nu = \ell$.
    - $\alpha > 0, \alpha \ne 1$: exact formula
      $\frac{1}{\alpha - 1}\ln\!\left[\left(\frac{\nu + 1}{2}\right)^\alpha - \left(\frac{\nu - 1}{2}\right)^\alpha\right]$
      factored in $\ell$ and $x = e^{-\ell}$, switching at $\ell > 20$ to
      $\ell + \frac{\ln \alpha}{\alpha - 1} - \ln 2$.
    - $\alpha = \infty$: min-entropy $S^{(\infty)}(\nu) = \ln\frac{\nu + 1}{2} = \ell - \ln 2 + \ln(1 + e^{-\ell})$.
    """
    ell = jnp.maximum(jnp.asarray(log_nu), 0.0)
    dtype = ell.dtype
    alpha_f = float(alpha)
    if not (alpha_f > 0.0):
        raise ValueError(f"Rényi order alpha must be strictly positive, got {alpha}.")

    ln2 = jnp.asarray(math.log(2.0), dtype=dtype)
    if math.isinf(alpha_f):
        small_zero = ell <= jnp.asarray(1e-15 if dtype == jnp.float64 else 1e-7, dtype=dtype)
        val = ell - ln2 + jnp.log1p(jnp.exp(-ell))
        return jnp.where(small_zero, jnp.zeros_like(ell), jnp.maximum(val, 0.0))

    if abs(alpha_f - 2.0) <= 1e-12:
        return ell

    if abs(alpha_f - 1.0) <= 1e-12:
        large = ell > jnp.asarray(20.0, dtype=dtype)
        ell_safe_small = jnp.where(large, jnp.zeros_like(ell), ell)
        s_small = bosons.mode_entropy_from_nu(jnp.exp(ell_safe_small))
        e2 = jnp.exp(-2.0 * jnp.where(large, ell, jnp.asarray(20.0, dtype=dtype)))
        s_large = ell + (jnp.asarray(1.0, dtype=dtype) - ln2) - (e2 / 6.0) - (e2 * e2 / 20.0)
        return jnp.where(large, s_large, s_small)

    # General alpha > 0, alpha != 1, 2
    a = jnp.asarray(alpha_f, dtype=dtype)
    zero_tol = jnp.asarray(1e-15 if dtype == jnp.float64 else 1e-7, dtype=dtype)
    is_zero = ell <= zero_tol
    is_mid = (ell > zero_tol) & (ell <= jnp.asarray(1.0, dtype=dtype))
    is_large = ell > jnp.asarray(20.0, dtype=dtype)

    ell_clamped = jnp.clip(ell, zero_tol, jnp.asarray(20.0, dtype=dtype))
    x = jnp.exp(-ell_clamped)
    # Branch 1 (0 < ell <= 1): tanh(ell/2) <= 0.462 -> log1p(-tanh(ell/2)^alpha) has no cancellation.
    t_half = jnp.tanh(0.5 * ell_clamped)
    log_diff_mid = jnp.log1p(-(t_half ** a))
    # Branch 2 (1 < ell <= 20): x = exp(-ell) <= 0.368 -> u = alpha*(log1p(-x) - log1p(x)) < 0.
    u = a * (jnp.log1p(-x) - jnp.log1p(x))
    log_diff_hi = jnp.log(jnp.maximum(-jnp.expm1(u), jnp.finfo(dtype).tiny))
    log_diff = jnp.where(is_mid, log_diff_mid, log_diff_hi)
    s_finite = (a * (ell_clamped - ln2 + jnp.log1p(x)) + log_diff) / (a - 1.0)
    s_large = ell + (jnp.log(a) / (a - 1.0) - ln2)
    return jnp.where(is_zero, jnp.zeros_like(ell), jnp.where(is_large, s_large, s_finite))


def _boson_log_nu_and_singular_vals(F_A: Array) -> tuple[Array, Array]:
    r"""Compute ascending $\ln \nu_k \ge 0$ and singular values $s$ of `F_A` from one thin SVD."""
    F = jnp.asarray(F_A)
    n2 = F.shape[-2]
    if n2 % 2 != 0:
        raise ValueError(f"Expected even row dimension 2*N_A, got shape {F.shape}.")
    nA = n2 // 2
    if nA == 0:
        empty = jnp.zeros(F.shape[:-2] + (0,), dtype=F.dtype)
        return empty, empty

    U, s, _ = jnp.linalg.svd(F, full_matrices=False)
    tiny = jnp.asarray(jnp.finfo(F.dtype).tiny, dtype=F.dtype)
    if nA == 1:
        log_nu = jnp.log(jnp.maximum(s[..., 0], tiny)) + jnp.log(jnp.maximum(s[..., 1], tiny))
        return jnp.maximum(log_nu, 0.0)[..., None], s

    s_max = jnp.maximum(jnp.max(s, axis=-1, keepdims=True), tiny)
    st = s / s_max
    # U^T sigma_A U using bosons.apply_sigma without constructing dense sigma_A.
    A_skew = jnp.swapaxes(U, -1, -2) @ bosons.apply_sigma(U, axis=-2)
    H_t = 1j * (st[..., :, None] * A_skew * st[..., None, :])
    H_t = 0.5 * (H_t + jnp.swapaxes(H_t.conj(), -1, -2))
    nu_t = jnp.linalg.eigvalsh(H_t)[..., nA:]
    log_nu = 2.0 * jnp.log(s_max) + jnp.log(jnp.maximum(nu_t, tiny))
    return jnp.maximum(log_nu, 0.0), s


def boson_gaussian_entanglement_trajectory(
    Gamma0: Array | np.ndarray,
    K: Array | np.ndarray,
    times: Array | Sequence[float] | np.ndarray,
    subsystem_indices: Sequence[int] | Array | np.ndarray,
    *,
    renyi_alphas: Sequence[float] = (1.0, 2.0),
    units: Literal["nats", "bits"] = "nats",
) -> BosonEntanglementTrajectory:
    r"""Exact overflow-safe Gaussian subsystem entanglement trajectory under $\Gamma(t) = e^{t K} \Gamma_0 e^{t K^{\mathsf{T}}}$.

    Evaluates the symplectic propagator $M(t) = \exp(t K)$ vectorized over ``times`` via
    `jax.vmap` and `geometry.expm` (no time-stepping integrator), factors the
    initial covariance $\Gamma_0 = L_0 L_0^{\mathsf{T}}$ (supporting both pure and mixed
    Gaussian initial states such as $\varrho_{|n,n\rangle}$), and extracts
    $\ln \nu_k(t)$ directly from the SVD of $F_A(t) = P_A e^{t K} L_0$ so large-time
    exponential growth ($e^{2 \lambda t} \gg 10^{40}$) remains free of floating-point overflow.

    Parameters
    ----------
    Gamma0 : Array or np.ndarray
        Initial real symmetric positive-definite bosonic covariance matrix of shape
        `(2*N, 2*N)` in blocked $(x, p)$ order (`NOTATION.md`).
    K : Array or np.ndarray
        Real symplectic generator $K = \sigma h_b$ of shape `(2*N, 2*N)`.
    times : Array or sequence of float
        1D array of evaluation times.
    subsystem_indices : sequence of int or Array
        Physical mode indices $i \in \{0, \dots, N-1\}$ defining subsystem $A$.
    renyi_alphas : sequence of float, optional
        Rényi orders $\alpha > 0$ to compute (default ``(1.0, 2.0)``).
    units : Literal["nats", "bits"], optional
        Entropy unit convention (default ``"nats"``).

    Returns
    -------
    BosonEntanglementTrajectory
        Times, log symplectic eigenvalues $\ln \nu_k(t)$, von Neumann entropy $S_A(t)$,
        Rényi-2 entropy $R_A(t)$, and dictionary of requested Rényi-$\alpha$ trajectories.
    """
    scale = fermions.entropy_unit_scale(units)
    G0 = jnp.asarray(Gamma0)
    K_j = jnp.asarray(K, dtype=G0.dtype)
    t_arr = jnp.asarray(times, dtype=G0.dtype)
    if t_arr.ndim != 1:
        raise ValueError(f"times must be 1D, got shape {t_arr.shape}.")
    if G0.ndim != 2 or G0.shape[0] != G0.shape[1] or (G0.shape[0] % 2 != 0):
        raise ValueError(f"Gamma0 must have square even shape (2*N, 2*N), got {G0.shape}.")
    if K_j.shape != G0.shape:
        raise ValueError(f"K shape {K_j.shape} does not match Gamma0 shape {G0.shape}.")

    n_modes = G0.shape[0] // 2
    sub_list = _subsystem_modes(subsystem_indices, n_modes)

    nA = len(sub_list)
    if nA == 0:
        zeros_t = jnp.zeros((t_arr.shape[0],), dtype=G0.dtype)
        zeros_nu = jnp.zeros((t_arr.shape[0], 0), dtype=G0.dtype)
        return BosonEntanglementTrajectory(
            times=t_arr,
            log_symplectic_eigenvalues=zeros_nu,
            von_neumann=zeros_t,
            renyi2=zeros_t,
            renyi={float(a): zeros_t for a in renyi_alphas},
            units=units,
        )

    G0_sym = 0.5 * (G0 + G0.T)
    L0 = jnp.linalg.cholesky(G0_sym)
    idx_A = bosons.blocked_indices(n_modes, sub_list)

    def _one_time(t: Array) -> tuple[Array, Array]:
        M_t = expm(t * K_j)
        F_A = M_t[idx_A, :] @ L0
        log_nu, s = _boson_log_nu_and_singular_vals(F_A)
        # Direct SVD Rényi-2: R_A = sum_j log(s_j) = 0.5 * log det(Gamma_A)
        tiny = jnp.asarray(jnp.finfo(G0.dtype).tiny, dtype=G0.dtype)
        r2 = jnp.maximum(jnp.sum(jnp.log(jnp.maximum(s, tiny))), 0.0)
        return log_nu, r2

    log_nus, r2_nats = jax.vmap(_one_time)(t_arr)
    s1_nats = jnp.sum(boson_mode_renyi_entropy_from_log_nu(log_nus, 1.0), axis=-1)

    renyi_map: dict[float, Array] = {}
    for alpha in renyi_alphas:
        af = float(alpha)
        if abs(af - 1.0) <= 1e-12:
            renyi_map[af] = scale * s1_nats
        elif abs(af - 2.0) <= 1e-12:
            renyi_map[af] = scale * r2_nats
        else:
            sa_nats = jnp.sum(boson_mode_renyi_entropy_from_log_nu(log_nus, af), axis=-1)
            renyi_map[af] = scale * sa_nats

    return BosonEntanglementTrajectory(
        times=t_arr,
        log_symplectic_eigenvalues=log_nus,
        von_neumann=scale * s1_nats,
        renyi2=scale * r2_nats,
        renyi=renyi_map,
        units=units,
    )


__all__ = [
    "BosonEntanglementTrajectory",
    "JordanBlock",
    "SubsystemLyapunovRate",
    "SymplecticLyapunovSpectrum",
    "boson_gaussian_entanglement_trajectory",
    "boson_mode_renyi_entropy_from_log_nu",
    "gaussian_sum_renyi2_entropy",
    "gaussian_sum_renyi2_profile",
    "gaussian_sum_renyi2_purity",
    "renyi2_entropy",
    "renyi2_purity_exact",
    "renyi2_purity_mc",
    "spin_variance",
    "subsystem_lyapunov_rate",
    "symplectic_lyapunov_spectrum",
]
