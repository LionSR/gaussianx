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

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import xlogy
import numpy as np

from .. import dynamics, fock
from ..gaussian import bosons
from ..operator.terms import (
    OperatorSum,
    boson_density_density_word,
    boson_quadratic_word,
)


# ---------------------------------------------------------------------------
# Quadratic bosonic prototype & lattice Hamiltonians
# ---------------------------------------------------------------------------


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
    return h_b, bosons.apply_sigma(h_b)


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


# ---------------------------------------------------------------------------
# Pair-sector initial states and Gaussian-part covariance builders
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Pair-sector propagation on span{|n, n>}
# ---------------------------------------------------------------------------


def two_site_pair_sector_tridiagonal(
    delta: float,
    U: float,
    truncation: int,
) -> tuple[Array, Array]:
    r"""Return the tridiagonal `(diag, offdiag)` of $\hat{H}(\Delta, U)$ on $\mathrm{span}\{|n, n\rangle : 0 \le n \le T\}$.

    In the conserved $\hat{n}_1 - \hat{n}_2 = 0$ sector of `1710.04279` Eq. (79),

    $$
    H_{n, n} = 2 n + U n^2, \qquad H_{n, n+1} = H_{n+1, n} = \Delta (n + 1).
    $$
    """
    T = int(truncation)
    if T < 1:
        raise ValueError(f"truncation must be >= 1, got {truncation}.")
    n = jnp.arange(T + 1, dtype=jnp.float64)
    return 2.0 * n + float(U) * n * n, float(delta) * (n[:-1] + 1.0)


@dataclass(frozen=True, slots=True)
class PairSectorTrajectory:
    r"""Time evolution of one or more states in the two-site pair sector $\mathrm{span}\{|n, n\rangle\}$.

    Arrays have shape `(n_times,)` for a single initial state and
    `(n_times, n_states)` for a batch.

    Attributes
    ----------
    times : Array
        Evaluation times.
    entropies : Array
        Von Neumann entanglement entropy $S_A(t) = -\sum_n p_n \ln p_n$ in nats,
        with Schmidt weights $p_n = |\langle n, n | \psi(t) \rangle|^2$.
    renyi2 : Array
        Rényi-2 entropy $R_A(t) = -\ln \sum_n p_n^2$ in nats.
    mean_n : Array
        Occupation per site $\langle \hat{n}_1(t) \rangle$.
    boundary_weight : Array
        Probability in the highest 5% of the retained Fock states.
    max_norm_defect : float
        Largest $|\|\psi(t)\|_2 - 1|$ over the trajectory.
    """

    times: Array
    entropies: Array
    renyi2: Array
    mean_n: Array
    boundary_weight: Array
    max_norm_defect: float


@jax.jit
def _pair_sector_path(diag, offdiag, psi0, dts, counts, poles):
    """Evolve across the given intervals and record the Schmidt-weight observables after each."""
    n = jnp.arange(diag.shape[0], dtype=diag.dtype)
    edge = max(1, int(0.95 * diag.shape[0]))

    def advance(psi, interval):
        return dynamics.tridiagonal_pade_evolve(diag, offdiag, psi, *interval, poles)

    def observe(psi):
        weight = psi.real**2 + psi.imag**2
        norm2 = jnp.sum(weight, axis=0)
        p = weight / norm2
        return (
            -jnp.sum(xlogy(p, p), axis=0),
            -jnp.log(jnp.sum(p * p, axis=0)),
            n @ p,
            jnp.sum(p[edge:], axis=0),
            jnp.abs(jnp.sqrt(norm2) - 1.0),
        )

    _, samples = dynamics.record_path(advance, psi0, (dts, counts), observe)
    return jax.tree.map(lambda a: a[1:], samples)


def evolve_pair_sector_trajectory(
    delta: float,
    U: float,
    truncation: int,
    psi0: Array | np.ndarray,
    times: Sequence[float] | Array | np.ndarray,
    *,
    max_dt: float = 0.01,
    pade_order: int = 3,
) -> PairSectorTrajectory:
    r"""Evolve pair-sector states $|\psi_0\rangle = \sum_{n=0}^T c_n |n, n\rangle$ under $\hat{H}(\Delta, U)$.

    The norm-conserving propagator `dynamics.tridiagonal_pade_evolve` costs
    $O(T)$ per step and runs in one compiled scan over the output times, so
    calls that share the array shapes reuse the compilation whatever
    $\Delta$, $U$ and the time grid are. The mean initial energy is subtracted
    from the diagonal. This changes only a global phase and keeps the Padé
    argument $|E - E_0|\,\mathrm{d}t$ small for excited states. Check
    convergence in `max_dt` for states with a wide energy distribution.

    Parameters
    ----------
    delta : float
        Two-mode squeezing amplitude $\Delta$.
    U : float
        On-site quartic interaction strength.
    truncation : int
        Maximum per-site occupation $T$ (dimension $T + 1$).
    psi0 : Array or np.ndarray
        Initial amplitudes of shape `(T + 1,)`, or `(T + 1, n_states)` for a batch.
        Each column is normalized.
    times : sequence of float or Array
        Non-negative, non-decreasing evaluation times.
    max_dt : float, optional
        Largest internal time step.
    pade_order : int, optional
        Order $p$ of the diagonal Padé approximant (accurate through $\mathrm{d}t^{2p}$).

    Returns
    -------
    PairSectorTrajectory
        Entropies, occupation, boundary weight and norm defect at `times`.
    """
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or t.size == 0:
        raise ValueError("times must be a non-empty 1D array.")
    (_, dts), counts = dynamics.substeps(np.concatenate(([0.0], t)), max_dt)
    psi = jnp.asarray(psi0, dtype=jnp.complex128)
    if psi.ndim not in (1, 2) or psi.shape[0] != int(truncation) + 1:
        raise ValueError(
            f"psi0 must have shape (truncation + 1,) or (truncation + 1, n_states), got {psi.shape}."
        )
    batch = psi.reshape(psi.shape[0], -1)
    batch = batch / jnp.linalg.norm(batch, axis=0)

    diag, offdiag = two_site_pair_sector_tridiagonal(delta, U, truncation)
    h_psi = diag[:, None] * batch
    h_psi = h_psi.at[:-1].add(offdiag[:, None] * batch[1:])
    h_psi = h_psi.at[1:].add(offdiag[:, None] * batch[:-1])
    diag = diag - jnp.mean(jnp.sum(batch.conj() * h_psi, axis=0).real)

    s1, r2, mean_n, edge, defect = _pair_sector_path(
        diag, offdiag, batch, dts[:, 0], counts, dynamics.pade_poles(pade_order)
    )
    shape = (t.size, *psi.shape[1:])
    return PairSectorTrajectory(
        times=jnp.asarray(t),
        entropies=s1.reshape(shape),
        renyi2=r2.reshape(shape),
        mean_n=mean_n.reshape(shape),
        boundary_weight=edge.reshape(shape),
        max_norm_defect=float(jnp.max(defect)),
    )


def two_site_full_fock_quench(
    delta: float,
    U: float,
    cutoff: int,
    times: Sequence[float] | Array | np.ndarray,
    *,
    n_fock: int = 0,
) -> tuple[Array, Array]:
    r"""Two-mode `fock.BosonFock` quench of $|n, n\rangle$ under $\hat{H}(\Delta, U)$ by full diagonalization.

    Returns the von Neumann and Rényi-2 entropies of site 0 in nats at `times`.
    `cutoff` is the local dimension, so occupations run from 0 to `cutoff - 1`.
    """
    d_mode, n0 = int(cutoff), int(n_fock)
    if not 0 <= n0 < d_mode:
        raise ValueError(f"n_fock={n0} must satisfy 0 <= n_fock < cutoff ({d_mode}).")
    space = fock.BosonFock(2, d_mode)
    H = fock.compile_operator(two_site_bose_hubbard_operator(delta, U), space)
    psi0 = jnp.zeros(space.dim).at[n0 * d_mode + n0].set(1.0)
    kets = fock.evolve(H, psi0, times, dense_threshold=space.dim)

    def entropies(psi):
        rho = fock.partial_trace(psi, space, keep=(0,))
        return fock.vn_entropy(rho), fock.renyi2_entropy(rho)

    return jax.vmap(entropies)(kets)


def find_first_entropy_maximum(
    times: np.ndarray, entropies: np.ndarray, *, min_rise: float = 0.2
) -> tuple[float, float]:
    r"""Return `(t_max, S_max)` at the first local maximum of $S_A(t)$ that exceeds $S_A(t_0)$ by `min_rise`.

    The peak is refined with the parabola through the three surrounding samples.
    Without such a maximum, the largest sample is returned.
    """
    t = np.asarray(times, dtype=np.float64)
    s = np.asarray(entropies, dtype=np.float64)
    mid = s[1:-1]
    peaks = np.flatnonzero((mid >= s[:-2]) & (mid > s[2:]) & (mid > s[0] + min_rise)) + 1
    if peaks.size == 0:
        i = int(np.argmax(s))
        return float(t[i]), float(s[i])
    i = peaks[0]
    a, b, c = np.polyfit(t[i - 1 : i + 2] - t[i], s[i - 1 : i + 2], 2)
    shift = -b / (2.0 * a)
    return float(t[i] + shift), float(c + 0.5 * b * shift)


__all__ = [
    "PairSectorTrajectory",
    "evolve_pair_sector_trajectory",
    "find_first_entropy_maximum",
    "pair_sector_gaussian_covariance",
    "random_pair_state",
    "two_site_bose_hubbard_operator",
    "two_site_bose_hubbard_quadratic",
    "two_site_full_fock_quench",
    "two_site_pair_sector_tridiagonal",
]
