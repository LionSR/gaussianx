r"""Quadratic and interacting bosonic instability models for dynamical entanglement (`arXiv:1710.04279`).

Implements the model Hamiltonians, Gaussian-part covariances, exact full-Fock
`BosonFock` cross-checks, and $O(T)$ unitary Padé$(p, p)$ tridiagonal pair-sector
propagators for:

> L. Hackl, E. Bianchi, R. Modak, and M. Rigol,
> *Entanglement production in bosonic systems: Linear and logarithmic growth*,
> Phys. Rev. A **97**, 032321 (2018), `arXiv:1710.04279`.

All covariance matrices and quadratic Hamiltonian blocks follow `NOTATION.md`
blocked quadrature order $R = (x, p)^{\mathsf{T}}$ with $[R_a, R_b] = 2i\sigma_{ab}$,
unit vacuum covariance $\Gamma_b = I$, $\hat{H} = \frac{1}{4} R^{\mathsf{T}} h_b R$,
and symplectic generator $K = \sigma h_b \in \mathfrak{sp}(2N, \mathbb{R})$.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..gaussian import bosons
from ..lattice import PeriodicLattice, open_chain_hopping
from ..observable.entanglement import (
    boson_mode_renyi_entropy_from_log_nu,
)
from ..operator.quadratic import Harmonic
from ..operator.terms import (
    OperatorSum,
    boson_density_density_word,
    boson_quadratic_word,
)


# ---------------------------------------------------------------------------
# Quadratic bosonic prototype & lattice Hamiltonians
# ---------------------------------------------------------------------------


def single_mode_prototype(
    kind: Literal["unstable", "stable", "metastable"] = "unstable",
    *,
    omega: float = 1.0,
) -> tuple[Array, Array]:
    r"""Return `(h_b, K)` for the three single-mode quadratic prototypes of `1710.04279` Sec. II.A.

    - ``"unstable"``: inverted harmonic oscillator $\hat{H} = \frac{1}{2}(\hat{p}^2 - \omega^2 \hat{q}^2)$
      with real eigenvalues $\pm \omega$.
    - ``"stable"``: harmonic oscillator $\hat{H} = \frac{1}{2}(\hat{p}^2 + \omega^2 \hat{q}^2)$
      with purely imaginary eigenvalues $\pm i\omega$.
    - ``"metastable"``: free particle $\hat{H} = \frac{1}{2}\hat{p}^2$ with a single $2 \times 2$
      nilpotent Jordan block $K = \begin{pmatrix} 0 & 1 \\ 0 & 0 \end{pmatrix}$ (correcting the
      $h = \mathrm{diag}(1, 0)$ typo in `1710.04279` Sec. II.A item (c)).
    """
    w2 = float(omega) ** 2
    if kind == "unstable":
        h_b = jnp.array([[-w2, 0.0], [0.0, 1.0]], dtype=jnp.float64)
    elif kind == "stable":
        h_b = jnp.array([[w2, 0.0], [0.0, 1.0]], dtype=jnp.float64)
    elif kind == "metastable":
        h_b = jnp.array([[0.0, 0.0], [0.0, 1.0]], dtype=jnp.float64)
    else:
        raise ValueError(
            f"Unknown prototype kind {kind!r}; expected 'unstable', 'stable', or 'metastable'."
        )
    return h_b, bosons._apply_sigma(h_b)


def two_site_bose_hubbard_quadratic(delta: float) -> tuple[Array, Array]:
    r"""Return `(h_b, K)` for the two-site quadratic Bose–Hubbard model $\hat{H}(\Delta, 0)$ (`1710.04279` Sec. IV).

    In creation/annihilation and quadrature bases,

    $$
    \hat{H}(\Delta, 0) = (\hat{n}_1 + \hat{n}_2) + \Delta(\hat{a}_1^\dagger \hat{a}_2^\dagger + \hat{a}_1 \hat{a}_2)
    = \frac{1}{2}(\hat{q}_1^2 + \hat{q}_2^2 + 2\Delta \hat{q}_1 \hat{q}_2)
      + \frac{1}{2}(\hat{p}_1^2 + \hat{p}_2^2 - 2\Delta \hat{p}_1 \hat{p}_2) - 1,
    $$

    giving $h_{qq} = \begin{pmatrix} 1 & \Delta \\ \Delta & 1 \end{pmatrix}$,
    $h_{pp} = \begin{pmatrix} 1 & -\Delta \\ -\Delta & 1 \end{pmatrix}$, and
    $K = \sigma h_b$ (correcting the printed $h$ and $K$ matrix typos in Eq. `(twosite_hamiltonian_qpbasis)`).
    Its symplectic eigenvalues are $\{\pm\sqrt{\Delta^2 - 1}\}$ (each doubly degenerate),
    yielding stable ($|\Delta| < 1$), metastable Jordan ($|\Delta| = 1$), and hyperbolic
    unstable ($|\Delta| > 1$) regimes.
    """
    d = float(delta)
    h_b = jnp.array(
        [
            [1.0, d, 0.0, 0.0],
            [d, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -d],
            [0.0, 0.0, -d, 1.0],
        ],
        dtype=jnp.float64,
    )
    return h_b, bosons._apply_sigma(h_b)


def two_site_bose_hubbard_operator(delta: float, U: float = 0.0) -> OperatorSum:
    r"""Build the exact two-site Bose–Hubbard `OperatorSum` $\hat{H}(\Delta, U)$ (`1710.04279` Eq. `(twosite_hamiltonian)`).

    $$
    \hat{H}(\Delta, U) = (\hat{n}_1 + \hat{n}_2)
      + \Delta(\hat{a}_1^\dagger \hat{a}_2^\dagger + \hat{a}_1 \hat{a}_2)
      + \frac{U}{2}(\hat{n}_1^2 + \hat{n}_2^2),
    $$

    decomposed into normal-ordered `boson_hopping` for $\hat{n}_1 + \hat{n}_2$, purely
    off-diagonal `boson_quadrature` for $\Delta(\hat{a}_1^\dagger \hat{a}_2^\dagger + \hat{a}_1 \hat{a}_2)
    = \frac{\Delta}{2}(x_1 x_2 - p_1 p_2)$ (eliminating truncated-$b_i b_i^\dagger$ boundary
    artifacts at $n_i = \text{cutoff}$), and `boson_density_density` for $\frac{U}{2}(\hat{n}_1^2 + \hat{n}_2^2)$.
    Compilable directly onto `gaussianx.fock.BosonFock(2, cutoff)` via `fock.compile_operator`.
    """
    d = float(delta)
    h_pair = jnp.array(
        [
            [0.0, d, 0.0, 0.0],
            [d, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -d],
            [0.0, 0.0, -d, 0.0],
        ],
        dtype=jnp.float64,
    )
    words = [
        boson_quadratic_word(jnp.eye(2, dtype=jnp.float64), kind="boson_hopping"),
        boson_quadratic_word(h_pair, kind="boson_quadrature"),
    ]
    if float(U) != 0.0:
        words.append(
            boson_density_density_word(
                float(U) * jnp.eye(2, dtype=jnp.float64),
                normal_ordered=False,
            )
        )
    return OperatorSum(terms=tuple(words), constant=0.0)


def coupled_inverted_oscillators(
    n_modes: int,
    *,
    omega_sq: float = -1.0,
    coupling: float = 0.5,
    periodic: bool = True,
) -> tuple[Array, Array]:
    r"""Return `(h_b, K)` for a 1D harmonic / Klein–Gordon lattice with mass-squared $\omega^2$.

    $$
    \hat{H} = \frac{1}{2}\sum_{j=0}^{N-1} \hat{p}_j^2
      + \frac{1}{2}\sum_{j=0}^{N-1} \omega^2 \hat{q}_j^2
      + \frac{c}{2}\sum_{\langle i, j \rangle} (\hat{q}_i - \hat{q}_j)^2,
    $$

    built via Layer-0 `lattice.PeriodicLattice.chain` (periodic) or `lattice.open_chain_hopping`
    (open). Yields:

    - Hyperbolic instability when $\omega^2 < 0$ (all momenta with $\omega^2 + 4 c \sin^2(k/2) < 0$
      contribute real Lyapunov exponents $\lambda_k = \sqrt{|\omega^2 + 4 c \sin^2(k/2)|}$).
    - Metastable Jordan dynamics when $\omega^2 = 0$ (zero mode forms a $2 \times 2$ Jordan block,
      giving $S_A(t) \sim \ln t$).
    - Stable elliptic oscillations when $\omega^2 > 0$.
    """
    n = int(n_modes)
    if n < 1:
        raise ValueError(f"n_modes must be >= 1, got {n_modes}.")
    if periodic:
        lat = PeriodicLattice.chain(n)
        adj = np.asarray(lat.adjacency_matrix(), dtype=np.float64)
    else:
        adj = -np.asarray(open_chain_hopping(n, t=1.0), dtype=np.float64)
    deg = np.sum(adj, axis=1)
    lap = np.diag(deg) - adj
    h_q = float(omega_sq) * np.eye(n, dtype=np.float64) + float(coupling) * lap
    h_p = np.eye(n, dtype=np.float64)
    zeros = np.zeros((n, n), dtype=np.float64)
    h_b = jnp.asarray(np.block([[h_q, zeros], [zeros, h_p]]), dtype=jnp.float64)
    return h_b, bosons._apply_sigma(h_b)


def jordan_metastable_chain(
    n_modes: int,
    *,
    n_jordan: int | None = None,
    omega_stable: float = 1.0,
    mixing_angle: float = 0.37,
) -> tuple[Array, Array]:
    r"""Return `(h_b, K)` with `n_jordan` generic $2 \times 2$ metastable Jordan blocks and `n_modes - n_jordan` stable modes.

    Constructs diagonal normal modes ($n_J$ free-particle modes $\frac{1}{2}\hat{p}_k^2$
    and $N - n_J$ harmonic modes $\frac{1}{2}(\hat{p}_k^2 + \omega^2 \hat{q}_k^2)$) and
    applies a dense symplectic passive beam-splitter rotation $O \oplus O \in \mathrm{Sp}(2N, \mathbb{R}) \cap \mathrm{O}(2N)$
    so every proper subsystem $A$ with $2 N_A \in [n_J, 2N - n_J]$ is generic and attains
    exact logarithmic entanglement growth $S_A(t) \sim n_J \ln(t) = \frac{n_{\mathrm{meta}}}{2}\ln(t)$.
    """
    n = int(n_modes)
    if n < 2:
        raise ValueError(f"n_modes must be >= 2, got {n_modes}.")
    nj = n if n_jordan is None else int(n_jordan)
    if not (1 <= nj <= n):
        raise ValueError(f"n_jordan must lie in [1, {n}], got {nj}.")

    diag_q = np.array(
        [0.0] * nj + [float(omega_stable) ** 2] * (n - nj), dtype=np.float64
    )
    # Deterministic dense orthogonal mixing matrix via Householder/Givens chain.
    O_mat = np.eye(n, dtype=np.float64)
    for k in range(n - 1):
        th = float(mixing_angle) * (1.0 + 0.31 * k)
        c, s = math.cos(th), math.sin(th)
        G = np.eye(n, dtype=np.float64)
        G[k, k], G[k, k + 1] = c, -s
        G[k + 1, k], G[k + 1, k + 1] = s, c
        O_mat = G @ O_mat
    if n >= 3:
        th = float(mixing_angle) * 1.73
        c, s = math.cos(th), math.sin(th)
        G = np.eye(n, dtype=np.float64)
        G[0, 0], G[0, n - 1] = c, -s
        G[n - 1, 0], G[n - 1, n - 1] = s, c
        O_mat = G @ O_mat

    h_q = O_mat @ np.diag(diag_q) @ O_mat.T
    h_p = np.eye(n, dtype=np.float64)
    zeros = np.zeros((n, n), dtype=np.float64)
    h_b = jnp.asarray(np.block([[h_q, zeros], [zeros, h_p]]), dtype=jnp.float64)
    return h_b, bosons._apply_sigma(h_b)


# ---------------------------------------------------------------------------
# Pair-sector initial states and Gaussian-part covariance builders
# ---------------------------------------------------------------------------


def fock_pair_gaussian_covariance(n_fock: int) -> Array:
    r"""Exact covariance matrix $\Gamma_0(\varrho_{|n, n\rangle}) = (2 n + 1) I_4$ (`1710.04279` Sec. IV)."""
    n = int(n_fock)
    if n < 0:
        raise ValueError(f"n_fock must be >= 0, got {n_fock}.")
    return jnp.asarray((2.0 * n + 1.0) * np.eye(4, dtype=np.float64))


def pair_sector_gaussian_covariance(coeffs: Array | np.ndarray) -> Array:
    r"""Exact covariance matrix $\Gamma_0(\varrho_{|\psi\rangle})$ for $|\psi\rangle = \sum_{n=0}^T c_n |n, n\rangle$.

    Computes the exact mean occupation $\bar{n} = \sum_n |c_n|^2 n$ and anomalous
    pair correlation $\mu = \langle \hat{a}_1 \hat{a}_2 \rangle = \sum_{n=0}^{T-1} c_n^* c_{n+1} (n + 1)$
    in blocked quadrature order $(x_1, x_2, p_1, p_2)$ (`NOTATION.md`).
    """
    c = np.asarray(coeffs, dtype=np.complex128).ravel()
    norm2 = float(np.vdot(c, c).real)
    if norm2 <= 0.0:
        raise ValueError("State coefficients must have strictly positive norm.")
    c = c / math.sqrt(norm2)
    n_arr = np.arange(c.size, dtype=np.float64)
    n_bar = float(np.sum((c.real**2 + c.imag**2) * n_arr))
    mu = complex(np.sum(np.conj(c[:-1]) * c[1:] * (n_arr[:-1] + 1.0))) if c.size > 1 else 0.0j
    diag = 2.0 * n_bar + 1.0
    mr = 2.0 * mu.real
    mi = 2.0 * mu.imag
    G0 = np.array(
        [
            [diag, mr, 0.0, mi],
            [mr, diag, mi, 0.0],
            [0.0, mi, diag, -mr],
            [mi, 0.0, -mr, diag],
        ],
        dtype=np.float64,
    )
    return jnp.asarray(G0)


def random_pair_state(
    n_max: int = 100,
    *,
    truncation: int | None = None,
    seed: int = 1710,
) -> np.ndarray:
    r"""Build the normalized random pair-sector state $|\mathrm{ran}\rangle \propto \sum_{n=0}^{n_{\max}} c_n |n, n\rangle$ (`1710.04279` Eq. (627)).

    Coefficients $c_n$ are drawn independently and uniformly on $[0, 1]$ with deterministic
    NumPy `default_rng(seed)`. When ``truncation`` is provided ($T \ge n_{\max}$), returns
    a zero-padded complex128 vector of length $T + 1$.
    """
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.0, 1.0, size=int(n_max) + 1).astype(np.float64)
    c /= float(np.linalg.norm(c))
    if truncation is None:
        return c.astype(np.complex128)
    T = int(truncation)
    if T < int(n_max):
        raise ValueError(f"truncation {T} must be >= n_max {n_max}.")
    psi = np.zeros(T + 1, dtype=np.complex128)
    psi[: int(n_max) + 1] = c
    return psi


def two_site_analytic_entropy(
    delta: float,
    times: Array | Sequence[float] | np.ndarray,
    *,
    n_bar: float = 0.0,
    mu: float = 0.0,
    units: Literal["nats", "bits"] = "nats",
) -> Array:
    r"""Exact closed-form Gaussian entanglement entropy $S_A(t)$ for $\hat{H}(\Delta, 0)$ from $\Gamma_0(\bar{n}, \mu)$.

    Evaluates the exact Heisenberg single-mode symplectic eigenvalue $\nu_1(t) = 2\bar{n}_1(t) + 1$
    in overflow-safe log form across all three regimes ($|\Delta| < 1$ stable, $|\Delta| = 1$
    metastable Jordan, $|\Delta| > 1$ hyperbolic unstable) for real $\mu = \langle \hat{a}_1 \hat{a}_2 \rangle$.
    """
    t = jnp.asarray(times, dtype=jnp.float64)
    d = float(delta)
    nb = float(n_bar)
    m_re = float(mu)
    diag0 = 2.0 * nb + 1.0

    if abs(abs(d) - 1.0) <= 1e-12:
        # Metastable Jordan: nu_1(t) = (2*n_bar + 1)*(1 + 2*t^2) + 4*sgn(delta)*mu*t^2
        sgn = 1.0 if d >= 0.0 else -1.0
        nu = diag0 + 2.0 * (diag0 + 2.0 * sgn * m_re) * (t * t)
        log_nu = jnp.log(jnp.maximum(nu, 1.0))
    elif abs(d) < 1.0:
        w = math.sqrt(1.0 - d * d)
        s2 = jnp.sin(w * t) ** 2
        nu = diag0 + 2.0 * (d * d * diag0 + 2.0 * d * m_re) * (s2 / (w * w))
        log_nu = jnp.log(jnp.maximum(nu, 1.0))
    else:
        lam = math.sqrt(d * d - 1.0)
        lt = lam * jnp.abs(t)
        # Overflow-safe log(nu) for arbitrarily large lam * t:
        # nu = diag0 + 2 * C * sinh(lt)^2, where C = (d^2 * diag0 + 2 * d * m_re) / lam^2.
        coeff = 2.0 * (d * d * diag0 + 2.0 * d * m_re) / (lam * lam)
        # sinh(lt)^2 = 0.25 * exp(2*lt) * (1 - exp(-2*lt))^2
        e_neg = jnp.exp(-2.0 * lt)
        # log(diag0 + 0.25 * coeff * exp(2*lt) * (1 - e_neg)^2)
        # = 2*lt + log(diag0 * e_neg + 0.25 * coeff * (1 - e_neg)^2)
        inner = diag0 * e_neg + 0.25 * coeff * ((1.0 - e_neg) ** 2)
        log_nu = jnp.maximum(2.0 * lt + jnp.log(jnp.maximum(inner, 1e-300)), 0.0)

    s_nats = boson_mode_renyi_entropy_from_log_nu(log_nu, 1.0)
    if units == "nats":
        return s_nats
    if units == "bits":
        return s_nats / math.log(2.0)
    raise ValueError(f"Unknown entropy units {units!r}; expected 'nats' or 'bits'.")


# ---------------------------------------------------------------------------
# Exact O(T) unitary Padé(p, p) tridiagonal pair-sector propagator
# ---------------------------------------------------------------------------


def two_site_pair_sector_tridiagonal(
    delta: float,
    U: float,
    truncation: int,
) -> tuple[Array, Array]:
    r"""Return exact tridiagonal `(diag, offdiag)` of $\hat{H}(\Delta, U)$ on $\mathrm{span}\{|n, n\rangle : 0 \le n \le T\}$.

    In the conserved $\hat{n}_1 - \hat{n}_2 = 0$ sector (`1710.04279` Eq. (584)):

    $$
    H_{n, n} = 2 n + U n^2, \qquad H_{n, n+1} = H_{n+1, n} = \Delta (n + 1).
    $$
    """
    T = int(truncation)
    if T < 1:
        raise ValueError(f"truncation must be >= 1, got {truncation}.")
    n = np.arange(T + 1, dtype=np.float64)
    diag = 2.0 * n + float(U) * (n * n)
    offdiag = float(delta) * (n[:-1] + 1.0)
    return jnp.asarray(diag, dtype=jnp.float64), jnp.asarray(offdiag, dtype=jnp.float64)


def _diagonal_pade_coeffs(order: int) -> tuple[complex, ...]:
    r"""Return pole inverses $c_j$ ($\mathrm{Re}\,c_j > 0$) of the unitary diagonal Padé$(p, p)$ approximant to $e^{-i z}$.

    Satisfies $R_{p,p}(-i z) = \prod_{j=1}^p \frac{1 - i c_j^* z}{1 + i c_j z}$ with
    $|R_{p,p}(-i z)| \equiv 1$ for every real $z$.
    """
    p = int(order)
    if p < 1 or p > 6:
        raise ValueError(f"pade_order must lie in [1, 6], got {order}.")
    # Denominator polynomial Q_p(x) = sum_{k=0}^p [(2p - k)! p! / ((2p)! k! (p - k)!)] x^k
    # np.roots expects highest-degree coefficient first.
    poly = [
        math.factorial(2 * p - k)
        * math.factorial(p)
        / (math.factorial(2 * p) * math.factorial(k) * math.factorial(p - k))
        for k in range(p, -1, -1)
    ]
    roots = np.roots(poly)
    coeffs = [-1.0 / complex(r) for r in roots]
    # Sort deterministically by (imag, real)
    coeffs.sort(key=lambda z: (round(z.imag, 12), round(z.real, 12)))
    return tuple(coeffs)


@dataclass(frozen=True, slots=True)
class PairSectorTrajectory:
    r"""Time evolution of one or more states in the two-site pair sector $\mathrm{span}\{|n, n\rangle\}$.

    Attributes
    ----------
    times : np.ndarray
        Evaluation times of shape `(n_times,)`.
    entropies : np.ndarray
        Subsystem von Neumann entanglement entropy $S_A(t)$ in `units`, shape `(n_times,)`
        for a single initial state or `(n_times, n_states)` for batched initial states.
    renyi2 : np.ndarray
        Subsystem Rényi-2 entropy $R_A(t) = -\ln \sum_n |C_n(t)|^4$ in `units`.
    mean_n : np.ndarray
        Mean per-site boson occupation $\langle \hat{n}_1(t) \rangle$.
    boundary_weight : np.ndarray
        Occupation probability in the highest 5% of truncated Fock states (truncation monitor).
    max_norm_defect : float
        Maximum unitarity defect $\max_t |\|\psi(t)\|_2 - 1|$ over the trajectory.
    """

    times: np.ndarray
    entropies: np.ndarray
    renyi2: np.ndarray
    mean_n: np.ndarray
    boundary_weight: np.ndarray
    max_norm_defect: float


def evolve_pair_sector_trajectory(
    delta: float,
    U: float,
    truncation: int,
    psi0: Array | np.ndarray,
    times: Sequence[float] | Array | np.ndarray,
    *,
    max_dt: float = 0.01,
    pade_order: int = 3,
    center_energy: bool = True,
    units: Literal["nats", "bits"] = "nats",
) -> PairSectorTrajectory:
    r"""Evolve one or more pair-sector states $|\psi_0\rangle = \sum_{n=0}^T c_n |n, n\rangle$ under $\hat{H}(\Delta, U)$.

    Uses an unconditionally unitary $O(T)$-memory, $O(T)$-time diagonal Padé$(p, p)$
    tridiagonal propagator (`jax.lax.linalg.tridiagonal_solve` + `jax.lax.fori_loop`),
    supporting truncations up to $T = 100{,}000$ on CPU with machine-precision norm
    conservation ($< 10^{-14}$) and simultaneous multi-state batching when ``psi0``
    has shape `(T + 1, K)`.

    When ``center_energy=True`` (default), shifts $H \mapsto H - E_0 I$ by the mean
    initial energy $E_0 = \frac{1}{K}\sum_k \langle \psi_{0,k} | H | \psi_{0,k} \rangle$,
    which changes only an unobservable global phase while reducing the effective Padé
    spectral argument $|E - E_0|\,\mathrm{d}t$ for excited Fock and random states.

    Parameters
    ----------
    delta : float
        Two-mode squeezing amplitude $\Delta$.
    U : float
        On-site quartic interaction strength $U \ge 0$.
    truncation : int
        Maximum per-site occupation $T$ (Hilbert dimension $T + 1$).
    psi0 : Array or np.ndarray
        Initial state vector `(T + 1,)` or batched column matrix `(T + 1, K)`.
    times : sequence of float or Array
        Monotonically non-decreasing non-negative evaluation times.
    max_dt : float, optional
        Maximum internal Padé time step (default ``0.01``).
    pade_order : int, optional
        Diagonal Padé$(p, p)$ order $p \in \{1, \dots, 6\}$ (order $2p$ accurate;
        default ``3`` = 6th-order unitary).
    center_energy : bool, optional
        If ``True``, center the tridiagonal diagonal around the initial state's mean
        energy $E_0$ (default ``True``).
    units : Literal["nats", "bits"], optional
        Entropy unit convention (default ``"nats"``).

    Returns
    -------
    PairSectorTrajectory
        Entanglement entropies $S_A(t)$, Rényi-2 entropies, mean occupations,
        boundary truncation weights, and norm defect.
    """
    scale = 1.0 if units == "nats" else (1.0 / math.log(2.0) if units == "bits" else None)
    if scale is None:
        raise ValueError(f"Unknown entropy units {units!r}; expected 'nats' or 'bits'.")
    T = int(truncation)
    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError("times must be a non-empty 1D array.")
    if np.any(t_arr < -1e-15) or np.any(np.diff(t_arr) < -1e-15):
        raise ValueError("times must be non-negative and monotonically non-decreasing.")

    psi_in = np.asarray(psi0, dtype=np.complex128)
    single = psi_in.ndim == 1
    if single:
        psi_mat = psi_in[:, None]
    elif psi_in.ndim == 2:
        psi_mat = psi_in
    else:
        raise ValueError(f"psi0 must be 1D or 2D, got shape {psi_in.shape}.")
    if psi_mat.shape[0] != T + 1:
        raise ValueError(f"psi0 leading dim {psi_mat.shape[0]} != truncation + 1 ({T + 1}).")

    # Normalize each initial column cleanly.
    norms = np.linalg.norm(psi_mat, axis=0, keepdims=True)
    psi_mat = psi_mat / np.where(norms > 0.0, norms, 1.0)
    n_states = psi_mat.shape[1]

    diag_f, off_f = two_site_pair_sector_tridiagonal(delta, U, T)
    if center_energy:
        d_np = np.asarray(diag_f, dtype=np.float64)
        e_np = np.asarray(off_f, dtype=np.float64)
        h_psi = d_np[:, None] * psi_mat
        h_psi[:-1, :] += e_np[:, None] * psi_mat[1:, :]
        h_psi[1:, :] += e_np[:, None] * psi_mat[:-1, :]
        e_mean = float(np.mean(np.sum(np.conj(psi_mat) * h_psi, axis=0).real))
        diag_f = diag_f - e_mean
    d_c = diag_f.astype(jnp.complex128)
    e_c = off_f.astype(jnp.complex128)
    dl_c = jnp.concatenate([jnp.zeros((1,), dtype=jnp.complex128), e_c])
    du_c = jnp.concatenate([e_c, jnp.zeros((1,), dtype=jnp.complex128)])
    coeffs = _diagonal_pade_coeffs(pade_order)
    n_idx = jnp.arange(T + 1, dtype=jnp.float64)
    edge_start = max(1, int(0.95 * (T + 1)))

    @jax.jit
    def _advance(psi: Array, dt_val: Array, n_steps: Array) -> Array:
        def body(_, state: Array) -> Array:
            cur = state
            for c in coeffs:
                a_rhs = jnp.asarray(-1j * c.conjugate(), dtype=jnp.complex128) * dt_val
                a_lhs = jnp.asarray(1j * c, dtype=jnp.complex128) * dt_val
                hpsi = d_c[:, None] * cur
                hpsi = hpsi.at[:-1, :].add(e_c[:, None] * cur[1:, :])
                hpsi = hpsi.at[1:, :].add(e_c[:, None] * cur[:-1, :])
                rhs = cur + a_rhs * hpsi
                cur = jax.lax.linalg.tridiagonal_solve(
                    a_lhs * dl_c,
                    1.0 + a_lhs * d_c,
                    a_lhs * du_c,
                    rhs,
                )
            return cur

        return jax.lax.fori_loop(0, n_steps, body, psi)

    @jax.jit
    def _observables(psi: Array) -> tuple[Array, Array, Array, Array, Array]:
        p = psi.real * psi.real + psi.imag * psi.imag
        nrm = jnp.sqrt(jnp.sum(p, axis=0))
        p_norm = p / jnp.maximum(jnp.sum(p, axis=0, keepdims=True), 1e-300)
        safe = jnp.where(p_norm > 1e-300, p_norm, 1.0)
        s1 = -jnp.sum(jnp.where(p_norm > 1e-300, p_norm * jnp.log(safe), 0.0), axis=0)
        r2 = -jnp.log(jnp.maximum(jnp.sum(p_norm * p_norm, axis=0), 1e-300))
        mean_n = jnp.sum(n_idx[:, None] * p_norm, axis=0)
        edge_w = jnp.sum(p_norm[edge_start:, :], axis=0)
        return s1, r2, mean_n, edge_w, jnp.max(jnp.abs(nrm - 1.0))

    psi_cur = jnp.asarray(psi_mat, dtype=jnp.complex128)
    t_cur = 0.0
    n_t = t_arr.size
    ent_out = np.zeros((n_t, n_states), dtype=np.float64)
    r2_out = np.zeros((n_t, n_states), dtype=np.float64)
    mn_out = np.zeros((n_t, n_states), dtype=np.float64)
    ew_out = np.zeros((n_t, n_states), dtype=np.float64)
    max_def = 0.0

    for idx, t_target in enumerate(t_arr):
        dt_span = float(t_target) - t_cur
        if dt_span > 1e-15:
            n_steps = max(1, int(math.ceil(dt_span / float(max_dt))))
            dt_step = dt_span / float(n_steps)
            psi_cur = _advance(
                psi_cur,
                jnp.asarray(dt_step, dtype=jnp.float64),
                jnp.asarray(n_steps, dtype=jnp.int32),
            )
            t_cur = float(t_target)
        s1, r2, mn, ew, ndef = _observables(psi_cur)
        ent_out[idx] = scale * np.asarray(s1, dtype=np.float64)
        r2_out[idx] = scale * np.asarray(r2, dtype=np.float64)
        mn_out[idx] = np.asarray(mn, dtype=np.float64)
        ew_out[idx] = np.asarray(ew, dtype=np.float64)
        max_def = max(max_def, float(ndef))

    if single:
        return PairSectorTrajectory(
            times=t_arr,
            entropies=ent_out[:, 0],
            renyi2=r2_out[:, 0],
            mean_n=mn_out[:, 0],
            boundary_weight=ew_out[:, 0],
            max_norm_defect=max_def,
        )
    return PairSectorTrajectory(
        times=t_arr,
        entropies=ent_out,
        renyi2=r2_out,
        mean_n=mn_out,
        boundary_weight=ew_out,
        max_norm_defect=max_def,
    )


def two_site_full_fock_quench(
    delta: float,
    U: float,
    cutoff: int,
    times: Sequence[float] | Array | np.ndarray,
    *,
    n_fock: int = 0,
    units: Literal["nats", "bits"] = "nats",
) -> tuple[np.ndarray, np.ndarray]:
    r"""Exact 2-mode full `gaussianx.fock.BosonFock` quench for $\hat{H}(\Delta, U)$ starting from $|n, n\rangle$.

    Compiles :func:`two_site_bose_hubbard_operator` on the full $(n_{\max} + 1)^2$
    two-mode `BosonFock(2, cutoff)` Hilbert space and diagonalizes via `fock.eigh`,
    returning ``(S_vn, S_renyi2)`` for subsystem $A = \{0\}$ via `fock.partial_trace`,
    `fock.vn_entropy`, and `fock.renyi2_entropy`.
    """
    scale = 1.0 if units == "nats" else (1.0 / math.log(2.0) if units == "bits" else None)
    if scale is None:
        raise ValueError(f"Unknown entropy units {units!r}; expected 'nats' or 'bits'.")
    from .. import fock

    d_mode = int(cutoff)
    sp = fock.BosonFock(2, d_mode)
    H_op = fock.compile_operator(two_site_bose_hubbard_operator(delta, U), sp)
    evals, evecs = fock.eigh(H_op)

    # Basis index of |n_fock, n_fock> in BosonFock(2, d_mode) (row-major n0*d_mode + n1).
    n0 = int(n_fock)
    if not (0 <= n0 < d_mode):
        raise ValueError(f"n_fock={n0} must satisfy 0 <= n_fock < cutoff ({d_mode}).")
    idx0 = n0 * d_mode + n0
    c0 = evecs[idx0, :].conj()

    t_arr = np.asarray(times, dtype=np.float64)
    s1_out = np.zeros(t_arr.size, dtype=np.float64)
    s2_out = np.zeros(t_arr.size, dtype=np.float64)
    for k, t_val in enumerate(t_arr):
        psi_t = evecs @ (jnp.exp(-1j * evals * float(t_val)) * c0)
        rho_A = fock.partial_trace(psi_t, sp, keep=(0,))
        s1_out[k] = scale * float(fock.vn_entropy(rho_A))
        s2_out[k] = scale * float(fock.renyi2_entropy(rho_A))
    return s1_out, s2_out


def find_first_entropy_maximum(
    times: np.ndarray, entropies: np.ndarray
) -> tuple[float, float]:
    r"""Return `(t_max, S_max)` at the first local maximum of $S_A(t)$ (`1710.04279` Fig. 5 insets)."""
    t = np.asarray(times, dtype=np.float64)
    s = np.asarray(entropies, dtype=np.float64)
    if s.size < 3:
        idx = int(np.argmax(s))
        return float(t[idx]), float(s[idx])
    for i in range(1, s.size - 1):
        if s[i] >= s[i - 1] and s[i] > s[i + 1] and s[i] > s[0] + 0.2:
            # Quadratic 3-point interpolation for smooth sub-grid peak refinement.
            t0, t1, t2 = t[i - 1], t[i], t[i + 1]
            y0, y1, y2 = s[i - 1], s[i], s[i + 1]
            denom = (t0 - t1) * (t0 - t2) * (t1 - t2)
            if abs(denom) > 1e-30:
                A = (t2 * (y1 - y0) + t1 * (y0 - y2) + t0 * (y2 - y1)) / denom
                B = (t2 * t2 * (y0 - y1) + t1 * t1 * (y2 - y0) + t0 * t0 * (y1 - y2)) / denom
                if A < 0.0:
                    t_star = -B / (2.0 * A)
                    if t0 <= t_star <= t2:
                        C = (
                            t1 * t2 * (t1 - t2) * y0
                            + t2 * t0 * (t2 - t0) * y1
                            + t0 * t1 * (t0 - t1) * y2
                        ) / denom
                        return float(t_star), float(A * t_star * t_star + B * t_star + C)
            return float(t[i]), float(s[i])
    idx = int(np.argmax(s))
    return float(t[idx]), float(s[idx])


__all__ = [
    "Harmonic",
    "PairSectorTrajectory",
    "coupled_inverted_oscillators",
    "evolve_pair_sector_trajectory",
    "find_first_entropy_maximum",
    "fock_pair_gaussian_covariance",
    "jordan_metastable_chain",
    "pair_sector_gaussian_covariance",
    "random_pair_state",
    "single_mode_prototype",
    "two_site_analytic_entropy",
    "two_site_bose_hubbard_operator",
    "two_site_bose_hubbard_quadratic",
    "two_site_full_fock_quench",
    "two_site_pair_sector_tridiagonal",
]
