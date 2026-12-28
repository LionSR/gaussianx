r"""Gaussian fermionic PEPS (GfPEPS) of three papers, their parent and boundary Hamiltonians, and their optimization.

1. C. V. Kraus, N. Schuch, F. Verstraete, and J. I. Cirac,
   *Fermionic Projected Entangled Pair States*, Phys. Rev. A **81**, 052338 (2010),
   ``arXiv:0904.4667`` (:func:`kraus_critical_gfpeps`, :func:`kraus_gapped_gfpeps`,
   :func:`kraus_critical_asymptotics`).
2. T. B. Wahl, H.-H. Tu, N. Schuch, and J. I. Cirac,
   *Projected Entangled-Pair States Can Describe Chiral Topological States*,
   Phys. Rev. Lett. **111**, 236805 (2013), ``arXiv:1308.0316``
   (:func:`wahl_analytical_chiral_gfpeps`, :func:`qwz_chern_hamiltonian_k`,
   :func:`qwz_exact_observables`, :func:`traceless_charge_symmetry`,
   :func:`minimize_free_energy`, :func:`fit_covariance`).
3. T. B. Wahl, S. T. Haßler, H.-H. Tu, J. I. Cirac, and N. Schuch,
   *Symmetries and boundary theories for chiral Projected Entangled Pair States*,
   Phys. Rev. B **90**, 115133 (2014), ``arXiv:1405.0447``
   (:func:`wahl_chiral_superconductor_gfpeps`, :func:`wahl_trivial_gfpeps`,
   :func:`wahl_chern2_gfpeps`, :func:`wahl_frustration_free_hamiltonian_k`,
   :func:`flat_band_disorder_gap`, :func:`boundary_hopping_amplitudes`).
"""

from __future__ import annotations

import copy
from functools import partial
import math
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array
from jax.tree_util import Partial
import numpy as np

from ..dynamics import max_abs
from ..fock import FermionFock, state_vector
from ..gaussian import fermions
from ..geometry import eigh
from ..geometry.krylov import eigsh
from ..geometry.phase import plaquette_chern_number
from ..geometry.tangent import symmetric_function
from ..group import su2
from ..minimizers import LBFGS, ManifoldProblem
from ..results import SolveResult
from ..vqs.gaussian import FermionGaussian
from ..vqs.gaussian_peps import (
    GaussianFPEPS,
    bdg_to_majorana_hamiltonian_k,
    bloch_energy,
    bloch_entropy,
    bloch_momenta,
    boundary_hamiltonian,
    boundary_signs,
    dirac_to_majorana_hamiltonian_k,
)


# ---------------------------------------------------------------------------
# 1. Kraus–Schuch–Verstraete–Cirac (arXiv:0904.4667)
# ---------------------------------------------------------------------------


def kraus_critical_gfpeps(*, chi: Literal[1, 2] = 1, reg: float = 1e-12) -> GaussianFPEPS:
    r"""Critical GfPEPS with an area law of Kraus–Schuch–Verstraete–Cirac (`0904.4667` Sec. V and App. B).

    Its covariance is
    $G_{\mathrm{out}} = \bigl(\begin{smallmatrix} i p & -q \\ q & -i p \end{smallmatrix}\bigr) / d$ with
    $p = \sin k_x - \sin k_y$, $q = \cos k_x \cos k_y$ and $d = \sin k_x \sin k_y - 1$.

    Parameters
    ----------
    chi : {1, 2}, optional
        - `chi=1` (default) uses the reduced $6 \times 6$ matrix of
          [Wahl et al., Eq. (57)](https://arxiv.org/html/1405.0447v2#S4.E64), which leaves out the
          decoupled virtual modes. It is :func:`kraus_gapped_gfpeps` at zero mass.
        - `chi=2` uses the full $10 \times 10$ matrix from
          [Appendix B](https://arxiv.org/html/0904.4667v2#A2) with $B_{2,8}=+1/2$.
          The printed $-1/2$ violates purity. The positive sign gives
          $M M^{\mathsf{T}} = I_{10}$.
    reg : float, optional
        Regularization for the Schur solve (default `1e-12`).
    """
    if chi == 1:
        return kraus_gapped_gfpeps(0.0, reg=reg)
    if chi != 2:
        raise ValueError(f"chi must be 1 or 2, got {chi}.")
    B = 0.5 * np.array([[1, -1, -1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, -1, -1, 1]])
    D = 0.25 * np.array(
        [
            [0, 0, 2, 2, 1, -1, 1, -1],
            [0, 0, 2, 2, -1, 1, -1, 1],
            [-2, -2, 0, 0, 1, -1, 1, -1],
            [-2, -2, 0, 0, -1, 1, -1, 1],
            [-1, 1, -1, 1, 0, 0, 2, 2],
            [1, -1, 1, -1, 0, 0, 2, 2],
            [-1, 1, -1, 1, -2, -2, 0, 0],
            [1, -1, 1, -1, -2, -2, 0, 0],
        ]
    )
    return GaussianFPEPS.from_blocks(np.zeros((2, 2)), B, D, reg=reg)


def kraus_gapped_gfpeps(mass: float = 0.5, *, reg: float = 1e-12) -> GaussianFPEPS:
    r"""Gapped deformation of the Kraus critical state, whose correlations decay exponentially.

    With $\theta = \frac{\pi}{4} + \frac{1}{2}\arctan(m)$, $u = (\cos\theta, \sin\theta)$ and
    $u_\perp = (\sin\theta, -\cos\theta)$ the pure fiducial state has $A = 0$,
    $B = \mathrm{diag}(u_\perp^{\mathsf{T}}, u_\perp^{\mathsf{T}})$, and
    $D = \bigl(\begin{smallmatrix} 0 & u u^{\mathsf{T}} \\ -u u^{\mathsf{T}} & 0 \end{smallmatrix}\bigr)$.
    The mass opens the gap $\min_{\mathbf{k}} \det(D - G_{\mathrm{in}}(\mathbf{k})) = m^2 / (1 + m^2)$ of the
    local parent Hamiltonian.
    """
    theta = 0.25 * math.pi + 0.5 * math.atan(mass)
    c, s = math.cos(theta), math.sin(theta)
    B = np.kron(np.eye(2), [s, -c])
    D = np.kron([[0, 1], [-1, 0]], np.outer([c, s], [c, s]))
    return GaussianFPEPS.from_blocks(np.zeros((2, 2)), B, D, reg=reg)


def kraus_critical_asymptotics(n1: Array | np.ndarray, n2: Array | np.ndarray) -> tuple[Array, Array]:
    r"""Asymptotic correlations $(p_{n_1,n_2}, q_{n_1,n_2})$ of the Kraus critical state (`0904.4667` App. B).

    With $K = (3 + n_1 + i n_2) / (1 + n_1 + i n_2)^3$, between equal and different types of Majorana modes,

    $$
    p_{n_1,n_2} \sim \frac{1 - (-1)^{n_1 + n_2}}{\pi} \mathrm{Re}\,K,
    \qquad
    q_{n_1,n_2} \sim \frac{1 + (-1)^{n_1 + n_2}}{\pi} \mathrm{Im}\,K.
    $$
    """
    z = 1.0 + jnp.asarray(n1) + 1.0j * jnp.asarray(n2)
    K = (2.0 + z) / z**3
    parity = jnp.where((jnp.asarray(n1) + jnp.asarray(n2)) % 2 == 0, 1.0, -1.0)
    return (1.0 - parity) / jnp.pi * K.real, (1.0 + parity) / jnp.pi * K.imag


# ---------------------------------------------------------------------------
# 2. Wahl–Tu–Schuch–Cirac (arXiv:1308.0316)
# ---------------------------------------------------------------------------


def wahl_analytical_chiral_gfpeps(lam: float = 1.0 / math.sqrt(2.0), *, reg: float = 1e-12) -> GaussianFPEPS:
    r"""Analytical $C = -1$ Chern-insulator GfPEPS (`1308.0316` Eq. 6 / `1405.0447` Eq. 30).

    Has $f = 2$ physical orbitals per site (particle-number conserving, ordered
    $(c_{1\uparrow}, c_{2\uparrow}, c_{1\downarrow}, c_{2\downarrow})$), $\chi = 2$
    virtual Majorana modes per bond, $C_4$ symmetry, fermionic Chern number $C = -1$ for
    all $0 < \lambda < 1$, and correlations that decay as $1/|\mathbf{r}|^3$ because of a
    removable singularity at $\mathbf{k} = (\pi, \pi)$.
    """
    if not 0.0 < lam < 1.0:
        raise ValueError(f"lam must lie in (0, 1), got {lam}.")
    one, w, zero, r = np.eye(2), np.array([[0, 1], [-1, 0]]), np.zeros((2, 2)), math.sqrt(2.0)
    A = (2.0 * lam - 1.0) * np.block([[w, zero], [zero, -w]])
    B = math.sqrt(0.5 * lam * (1.0 - lam)) * np.block(
        [[one - w, one + w, -r * w, r * one], [one - w, -one - w, r * one, -r * w]]
    )
    a, b = (lam - 1.0) * one, lam / r * one
    D = np.block([[zero, a, -b, b], [-a, zero, -b, -b], [b, b, zero, a], [-b, b, -a, zero]])
    return GaussianFPEPS.from_blocks(A, B, D, reg=reg)


def _pauli_vector(*d: Array) -> Array:
    r"""Two-band Bloch Hamiltonian $\mathbf{d} \cdot \boldsymbol{\sigma}$ of shape `(..., 2, 2)`."""
    return sum(component[..., None, None] * sigma for component, sigma in zip(d, su2.paulis()))


def qwz_chern_hamiltonian_k(kx: Array, ky: Array, *, e_S: float = 1.0) -> tuple[Array, Array]:
    r"""Qi–Wu–Zhang 2-orbital Chern insulator Hamiltonian of `1308.0316` (p. 4).

    Defines $h(\mathbf{k}) = \mathbf{d}(\mathbf{k})\cdot\boldsymbol{\sigma}$ with
    $\mathbf{d}(\mathbf{k}) = (\sin k_y, -\sin k_x, 2 - \cos k_x - \cos k_y - e_S)$,
    having Chern number $C = -1$ for $0 < e_S < 2$, $C = +1$ for $2 < e_S < 4$, and
    $C = 0$ otherwise. Returns $h(\mathbf{k})$ and its Majorana-basis matrix
    (:func:`gaussianx.vqs.dirac_to_majorana_hamiltonian_k`).
    """
    h_k = _pauli_vector(jnp.sin(ky), -jnp.sin(kx), 2.0 - jnp.cos(kx) - jnp.cos(ky) - e_S)
    return h_k, dirac_to_majorana_hamiltonian_k(h_k)


def qwz_exact_observables(kx: Array, ky: Array, *, e_S: float = 1.0, T: float = 0.0) -> dict[str, Array]:
    r"""Exact ground state or thermal state of :func:`qwz_chern_hamiltonian_k` on a grid of momenta (`1308.0316`).

    Returns a dictionary with keys `energy_per_site`, `entropy_per_site`, `free_energy_per_site`,
    `hall_conductivity`, and `G_exact_k`, the $4 \times 4$ Majorana covariance in the basis of
    :meth:`GaussianFPEPS.bloch_covariance` (`1308.0316` Eq. 6, SM Eq. 20). At $T > 0$ the Hall conductivity
    has a grid error that falls as $1 / L^2$, so the infinite lattice needs a finer grid than the other values.
    """

    def polarization(energy):
        """Mean of 1 - 2n of a level."""
        return jnp.tanh(energy / (2.0 * T)) if T > 0 else jnp.where(energy < 0, -1.0, 1.0)

    def flattened(kx, ky):
        h_k, _ = qwz_chern_hamiltonian_k(kx, ky, e_S=e_S)
        return dirac_to_majorana_hamiltonian_k(symmetric_function(polarization, h_k)[1])

    h_k, _ = qwz_chern_hamiltonian_k(kx, ky, e_S=e_S)
    bands, vecs = eigh(h_k)
    nu = polarization(bands)
    energy = -0.5 * jnp.mean(jnp.sum(bands * nu, axis=-1))
    entropy = jnp.mean(jnp.sum(2.0 * jax.scipy.special.entr(0.5 * (1.0 - nu)), axis=-1))
    return {
        "energy_per_site": energy,
        "entropy_per_site": entropy,
        "free_energy_per_site": energy - T * entropy,
        "hall_conductivity": plaquette_chern_number(vecs[..., :1], nu[..., 1]),
        # The covariance is odd under transposition together with k -> -k.
        "G_exact_k": 2.0j * (flattened(kx, ky) - flattened(-kx, -ky).mT),
    }


def chiral_p_wave_hamiltonian_k(
    kx: Array, ky: Array, *, t: float = 1.0, mu: float = 2.0, delta: float = 1.0
) -> tuple[Array, Array]:
    r"""Spinless 2D chiral $p + i p$ superconductor BdG Hamiltonian ($f = 1$, class D).

    Defines $H_{\mathrm{BdG}}(\mathbf{k}) = \Delta \sin k_x\,\sigma_x + \Delta \sin k_y\,\sigma_y
    + (\mu - 2t(\cos k_x + \cos k_y))\,\sigma_z$,
    with topological phases $C = \pm 1$ for $0 < |\mu| < 4t$ and $C = 0$ for $|\mu| > 4t$.
    Returns $H_{\mathrm{BdG}}(\mathbf{k})$ and its Majorana-basis matrix
    (:func:`gaussianx.vqs.bdg_to_majorana_hamiltonian_k`).
    """
    H_bdg = _pauli_vector(delta * jnp.sin(kx), delta * jnp.sin(ky), mu - 2.0 * t * (jnp.cos(kx) + jnp.cos(ky)))
    return H_bdg, bdg_to_majorana_hamiltonian_k(H_bdg)


# ---------------------------------------------------------------------------
# 3. Wahl–Haßler–Tu–Cirac–Schuch (arXiv:1405.0447)
# ---------------------------------------------------------------------------


def wahl_chiral_superconductor_gfpeps(lam: float = 0.5, *, reg: float = 1e-12) -> GaussianFPEPS:
    r"""Spinless $C = -1$ chiral topological superconductor GfPEPS of class D (`1405.0447` Eq. 14).

    The smallest chiral GfPEPS, with $f = 1$ physical orbital and $\chi = 1$ virtual Majorana mode per
    bond. For all $0 < \lambda < 1$ it has $C = -1$, correlations that decay as $1/|\mathbf{r}|^3$,
    a single chiral edge mode whose energy diverges at $k_y = 0$, and the correction $-\ln 2$ to the zero
    Rényi entropy.
    """
    if not 0.0 < lam < 1.0:
        raise ValueError(f"lam must lie in (0, 1), got {lam}.")
    r = math.sqrt(2.0)
    A = (1.0 - 2.0 * lam) * np.array([[0, 1], [-1, 0]])
    B = math.sqrt(lam * (1.0 - lam)) * np.array([[1, -1, 0, -r], [-1, -1, -r, 0]])
    a, b = 1.0 - lam, lam / r
    D = np.array([[0, a, -b, -b], [-a, 0, b, -b], [b, -b, 0, a], [b, b, -a, 0]])
    return GaussianFPEPS.from_blocks(A, B, D, reg=reg)


def _purified(D: np.ndarray, n_phys: int, reg: float) -> GaussianFPEPS:
    r"""Pure GfPEPS with the virtual covariance $D$, of which at most $2 f$ Majorana modes are mixed.

    Purity requires $B^{\mathsf{T}} B = I + D^2$ and $A B = -B D$. With the eigenvalues $w_j > 0$ and eigenvectors
    $V$ of $I + D^2$ the solution is $B = \sqrt{w}\,V^{\mathsf{T}}$ and $A = -V^{\mathsf{T}} D V$.
    """
    w, V = np.linalg.eigh(np.eye(len(D)) + D @ D)
    w, V = np.maximum(w[-2 * n_phys :], 0.0), V[:, -2 * n_phys :]
    return GaussianFPEPS.from_blocks(-V.T @ D @ V, np.sqrt(w)[:, None] * V.T, D, reg=reg)


def wahl_trivial_gfpeps(mu: float = 0.5, *, reg: float = 1e-12) -> GaussianFPEPS:
    r"""Non-chiral $C = 0$ GfPEPS of `1405.0447` Sec. IV.C (Eq. 31) with $f = 1$ and $\chi = 1$, for $0 < \mu < 1$.

    Its boundary dispersion crosses zero twice with opposite slopes, and the two edges of a cylinder are
    not entangled at any $k_y$.
    """
    if not 0.0 < mu < 1.0:
        raise ValueError(f"mu must lie in (0, 1), got {mu}.")
    f = math.sqrt(1.0 - 1.5 * mu + 0.5 * mu**2)
    D = np.array([[0, 0, -0.5 * mu, f], [0, 0, f, -mu], [0.5 * mu, -f, 0, 0], [-f, mu, 0, 0]])
    return _purified(D, 1, reg)


def wahl_chern2_gfpeps(*, reg: float = 1e-12) -> GaussianFPEPS:
    r"""Topological superconductor GfPEPS with Chern number $C = 2$, $f = 2$ and $\chi = 2$ (`1405.0447` Sec. IV.B).

    Uses the virtual covariance matrix printed in the paper, whose boundary Hamiltonian has
    two chiral bands that diverge at the incommensurate momenta $k_y = \pm 1$. The largest singular value of the
    matrix, printed to three decimals, is 1.0004, so the four singular values next to one are set to one.
    """
    D = np.array(
        [
            [0.000, -0.326, -0.250, 0.510, 0.295, 0.071, -0.434, -0.030],
            [0.326, 0.000, 0.044, -0.074, -0.513, 0.032, -0.051, 0.577],
            [0.250, -0.044, 0.000, -0.467, 0.036, 0.603, -0.423, -0.125],
            [-0.510, 0.074, 0.467, 0.000, 0.148, 0.156, 0.169, 0.216],
            [-0.295, 0.513, -0.036, -0.148, 0.000, -0.161, -0.296, 0.237],
            [-0.071, -0.032, -0.603, -0.156, 0.161, 0.000, 0.042, 0.521],
            [0.434, 0.051, 0.423, -0.169, 0.296, -0.042, 0.000, 0.047],
            [0.030, -0.577, 0.125, -0.216, -0.237, -0.521, -0.047, 0.000],
        ]
    )
    values, vectors = np.linalg.eigh(1.0j * D)
    values[[0, 1, -2, -1]] = [-1.0, -1.0, 1.0, 1.0]
    return _purified(((vectors * values) @ vectors.conj().T).imag, 2, reg)


def wahl_frustration_free_hamiltonian_k(
    kx: Array, ky: Array, *, lam: float = 0.5, mu0: float = 0.0, nu0: float = 0.0
) -> tuple[Array, Array]:
    r"""Local parent Hamiltonian $\mathcal{H}_{\mathrm{ff}}$ and its perturbations (`1405.0447` Eqs. 21–24).

    At $\mu_0 = \nu_0 = 0$, the single-particle spectrum touches quadratically at $\mathbf{k} = (0, 0)$
    with maximum band energy $4$ at $(\pi, \pi)$ for $\lambda = 1/2$ (`1405.0447` Fig. 3).
    Small perturbations $(\mu_0, \nu_0)$ open a gap into three distinct topological phases
    (`1405.0447` Fig. 4): $C = -1$ ($\mu_0 < 0$), $C = -2$ ($\mu_0 > 0, \nu_0 > 0$),
    and $C = 0$ ($\mu_0 > 0, \nu_0 < 0$).

    Returns the $2 \times 2$ Hermitian BdG matrices and their eigenvalues of shape `(..., 2)`.
    """
    state = wahl_chiral_superconductor_gfpeps(lam=lam)
    # The unperturbed bands in Fig. 3 are ±q. Only their separation is 2q.
    H_ff = -1j * state.parent_symbol(kx, ky)[..., None, None] * state.bloch_covariance(kx, ky)
    # Cycle the Pauli axes from the Majorana basis into the BdG basis
    # before adding the two perturbations in Eq. (23).
    H_bdg = _pauli_vector(
        H_ff[..., 0, 0].real,
        H_ff[..., 0, 1].real + nu0 * (jnp.sin(kx) + jnp.sin(ky)),
        mu0 - H_ff[..., 0, 1].imag,
    )
    return H_bdg, jnp.linalg.eigvalsh(H_bdg)


@jax.jit
def _disordered_square(H_k: Array, sigma: Array, mu: Array, psi: Array) -> Array:
    r"""Apply the square of $H_{\mathbf{k}} + \frac{1}{2} \mu_j \sigma$ to amplitudes of shape `(Lx, Ly, 2 f)`."""
    for _ in range(2):
        hopping = jnp.einsum("xyab,xyb->xya", H_k, jnp.fft.fft2(psi, axes=(0, 1)))
        psi = jnp.fft.ifft2(hopping, axes=(0, 1)) + 0.5 * mu[..., None] * (psi @ sigma.T)
    return psi


@jax.jit
def _dense_disorder_gaps(H: Array, sigma: Array, mus: Array) -> Array:
    r"""Gaps $2 \min_n |E_n|$ of $H + \frac{1}{2}\sum_j \mu_j \sigma$, one disorder sample after the other."""

    def lowest(mu):
        return jnp.min(jnp.abs(jnp.linalg.eigvalsh(H + jnp.kron(jnp.diag(0.5 * mu.ravel()), sigma))))

    return 2.0 * jax.lax.map(lowest, mus)


def flat_band_disorder_gap(
    state: GaussianFPEPS,
    Lx: int,
    Ly: int | None = None,
    *,
    disorder_strength: float = 1.0,
    n_samples: int = 50,
    seed: int = 0,
    bc: Literal["PBC", "APBC"] = "APBC",
    method: Literal["auto", "dense", "fft_lanczos"] = "auto",
    max_steps: int = 1000,
) -> Array:
    r"""Energy gaps $\Delta$ of the flat-band parent Hamiltonian with disorder (`1405.0447` Fig. 5).

    Evaluates the spectral gap $\Delta = 2 \min_n |E_n|$ of the single-particle operator
    $H_{\mathrm{dis}} = -i \Gamma_{\mathrm{out}} + \frac{1}{2}\sum_j \mu_j (I_f \otimes \sigma_y)$
    for `n_samples` uniform random on-site chemical potentials $\mu_j \in [-W, +W]$
    ($W = \text{disorder\_strength}$, unperturbed gap $\Delta_0 = 2.0$).

    `method="dense"` diagonalizes the matrix, and `method="fft_lanczos"` finds the lowest eigenvalue of
    $H_{\mathrm{dis}}^2$ with :func:`gaussianx.geometry.krylov.eigsh` from products that cost $O(N \log N)$ on
    $N = L_x L_y$ sites. The default uses the dense matrix up to $N = 225$.
    """
    lengths = (Lx, Lx if Ly is None else Ly)
    mus = np.random.default_rng(seed).uniform(-disorder_strength, disorder_strength, size=(n_samples, *lengths))
    sigma = jnp.kron(jnp.eye(state.n_phys), su2.paulis()[1])

    if method == "dense" or (method == "auto" and math.prod(lengths) <= 225):
        return _dense_disorder_gaps(-1j * state.realspace_covariance(*lengths, bc=bc), sigma, jnp.asarray(mus))

    # With antiperiodic momenta this is H_dis after a gauge transformation, which leaves the disorder unchanged.
    H_k = -1j * state.bloch_covariance(*bloch_momenta(*lengths, bc=bc))
    starts = jax.random.normal(jax.random.key(seed), (n_samples, *lengths, 2 * state.n_phys), dtype=H_k.dtype)
    squares = [
        eigsh(Partial(_disordered_square, H_k, sigma, mu), start, tol=1e-9, max_steps=max_steps).checked().value[0]
        for mu, start in zip(jnp.asarray(mus), starts)
    ]
    return 2.0 * jnp.sqrt(jnp.maximum(jnp.stack(squares), 0.0))


def boundary_hopping_amplitudes(
    state: GaussianFPEPS, Ny: int, *, bc: Literal["PBC", "APBC"] = "APBC", n_cols: int = 2**18
) -> Array:
    r"""Hopping amplitudes $\|[\hat H_\infty^R]_{1, 1+y}\|_F$ of the boundary Hamiltonian (`1405.0447` Fig. 10).

    Transforms the right-edge boundary Hamiltonian at `Ny` momenta to the distances $y < N_y$. For a chiral
    GfPEPS the amplitudes have the tail $\ln(y)/y$ (`1405.0447` App. C). With periodic boundaries the inter-edge
    Majorana mode at $k_y = 0$ contributes zero.
    """
    _, Sigma = state.cylinder_boundary(*bloch_momenta(Ny, bc=bc), n_cols=n_cols)
    _, H_k = boundary_hamiltonian(Sigma[:, state.chi :, state.chi :])
    # The shift of antiperiodic momenta changes only the phase of an amplitude.
    return jnp.linalg.norm(jnp.fft.ifft(H_k, axis=0), axis=(-2, -1))


# ---------------------------------------------------------------------------
# 4. Variational GfPEPS
# ---------------------------------------------------------------------------


def traceless_charge_symmetry(chi: int, *, dim: int = 2) -> Array:
    r"""Symmetry group of the states of `1308.0316` SM Sec. VI, with $f = 2$, for :meth:`GaussianFPEPS.symmetrized`.

    Pair the Majorana modes of every leg into $\chi / 2$ complex modes $b$. The charge rotation $Q: b \to i b$ and
    the exchange $S: (a_1, a_2) \to (a_2^\dagger, -a_1^\dagger)$ of the physical modes, which acts in the same way on
    opposite legs, generate the quaternion group. The covariances that commute with $1, Q, S, QS$ are the quaternionic
    ones. Their states conserve the particle number, and the Bloch matrix of their parent Hamiltonian has no trace,
    $h(\mathbf{k}) = \mathbf{d}(\mathbf{k}) \cdot \boldsymbol{\sigma}$.
    """
    if chi % 2:
        raise ValueError(f"The symmetry needs an even chi, got {chi}.")
    w = np.array([[0.0, 1.0], [-1.0, 0.0]])
    legs = np.kron(np.eye(dim), np.kron(w, np.eye(chi // 2)))
    charge = np.kron(np.eye(2 + dim * chi), w)
    modes = np.block([[w, np.zeros((2, dim * chi))], [np.zeros((dim * chi, 2)), legs]])
    exchange = np.kron(modes, np.diag([1.0, -1.0]))
    return jnp.asarray(np.stack([np.eye(len(charge)), charge, exchange, charge @ exchange]))


def _free_energy(h_maj_k: Array, momenta: tuple[Array, ...], T: Array | None, state: GaussianFPEPS) -> Array:
    G_k = state.bloch_covariance(*momenta)
    energy = bloch_energy(h_maj_k, G_k)
    # Without a temperature the entropy, whose derivative is singular on the boundary, is not evaluated.
    return energy if T is None else energy - T * bloch_entropy(G_k)


def _covariance_distance(target_G_k: Array, momenta: tuple[Array, ...], p: float, state: GaussianFPEPS) -> Array:
    difference = target_G_k - state.bloch_covariance(*momenta)
    # The small constant keeps the derivative finite where the two covariances agree.
    square = difference.shape[-1] * jnp.sum(difference.real**2 + difference.imag**2, axis=(-2, -1)) + 1e-24
    # The result does not depend on this scale. Without it, the powers of small distances underflow for a large p.
    scale = jax.lax.stop_gradient(jnp.max(square))
    return jnp.sqrt(scale) * jnp.mean((square / scale) ** (0.5 * p)) ** (1.0 / p)


@partial(jax.jit, static_argnames="memory")
def _minimize(
    objective: Partial, start: GaussianFPEPS, symmetry: Array | None, gtol: float, max_steps: int, memory: int
) -> SolveResult:
    """Minimize `objective(state)` over the pure or mixed states, or over the symmetric ones among them."""

    def project(state):
        return state if symmetry is None else state.symmetrized(symmetry)

    def chart(state):
        move = state.tangent_chart()
        return lambda v: project(move(v))

    def norm(state, grad):
        return max_abs(state.riemannian_grad(project(grad)))

    problem = ManifoldProblem(objective, chart, norm, GaussianFPEPS.interior_start)
    return LBFGS(gtol=gtol, max_steps=max_steps, memory=memory).minimize(problem, project(start).retract())


def minimize_free_energy(
    h_maj_k: Array,
    momenta: tuple[Array, ...],
    start: GaussianFPEPS,
    *,
    T: float = 0.0,
    symmetry: Array | None = None,
    gtol: float = 1e-7,
    max_steps: int = 400,
    memory: int = 15,
) -> SolveResult:
    r"""Minimize the energy or free energy $F = E - TS$ per site of a GfPEPS on a finite lattice.

    The moves of :meth:`GaussianFPEPS.tangent_chart` keep every symmetry of the start that the Hamiltonian shares.
    A symmetric start can therefore end at a saddle point: start from :meth:`GaussianFPEPS.random` and keep the
    lowest of several results (`solvers.lowest`).

    Parameters
    ----------
    h_maj_k : Array
        Majorana-basis Bloch Hamiltonian from :func:`dirac_to_majorana_hamiltonian_k` or
        :func:`bdg_to_majorana_hamiltonian_k` on the grid `momenta`.
    momenta : tuple of Array
        Momenta of the lattice (:func:`gaussianx.vqs.bloch_momenta`).
    start : GaussianFPEPS
        Initial state. A pure one stays pure at $T = 0$.
    T : float, optional
        Temperature. At $T > 0$ the state is mixed, and a minimum with a pure physical mode is not
        certified as converged, because the derivative of $-TS$ diverges there.
    symmetry : Array, optional
        Group of orthogonal matrices that the covariance commutes with (:func:`traceless_charge_symmetry`).
        The start is symmetrized.
    gtol, max_steps, memory : optional
        Gradient tolerance, step budget and history length of :class:`gaussianx.minimizers.LBFGS`.

    Returns
    -------
    SolveResult
        The `GaussianFPEPS` in `value` and the energy or free energy per site in `objective`; `aux` adds
        `"energy_per_site"` and `"entropy_per_site"` to the L-BFGS diagnostics.
    """
    start = copy.replace(start, pure=start.pure and T == 0)
    objective = Partial(_free_energy, h_maj_k, momenta, T if T > 0 else None)
    res = _minimize(objective, start, symmetry, gtol, max_steps, memory)
    G_k = res.value.bloch_covariance(*momenta)
    aux = {"energy_per_site": bloch_energy(h_maj_k, G_k), "entropy_per_site": bloch_entropy(G_k)}
    res = copy.replace(res, aux={**res.aux, **aux})
    if T > 0:
        # Scaling the physical rows and columns of M by sqrt(1-t) sends
        # every G(k) to (1-t)G(k). At a pure physical mode the inward
        # derivative of -TS is -infinity. A rounded slope cannot certify it.
        edge = jnp.max(jnp.abs(jnp.linalg.eigvalsh(1j * G_k)))
        if not float(edge) < 1 - G_k.shape[-1] * jnp.finfo(G_k.real.dtype).eps:
            res = copy.replace(res, residual=math.inf, converged=False)
    return res.to_host()


def fit_covariance(
    target_G_k: Array,
    momenta: tuple[Array, ...],
    start: GaussianFPEPS,
    *,
    symmetry: Array | None = None,
    p: float = 12.0,
    gtol: float = 1e-8,
    max_steps: int = 3000,
    memory: int = 25,
) -> SolveResult:
    r"""Fit a GfPEPS to a Bloch covariance $G_{\mathrm{ex}}(\mathbf{k})$ (`1308.0316` Fig. 3a).

    The paper minimizes $\delta = \max_{\mathbf{k}} \|\Delta(\mathbf{k})\|_{\mathrm{tr}}$ with
    $\Delta = G_{\mathrm{ex}} - G$. This function minimizes the smooth $\bigl(\overline{d^{\,p}}\bigr)^{1/p}$,
    a mean over the momenta of $d = \sqrt{2f}\,\|\Delta\|_F \ge \|\Delta\|_{\mathrm{tr}}$ that approaches the
    maximum of $d$ for large $p$. The other arguments are those of :func:`minimize_free_energy`, and
    `aux["trace_distance"]` of the returned result is $\delta$.
    """
    objective = Partial(_covariance_distance, target_G_k, momenta, p)
    res = _minimize(objective, start, symmetry, gtol, max_steps, memory)
    difference = target_G_k - res.value.bloch_covariance(*momenta)
    distance = jnp.max(jnp.linalg.norm(difference, "nuc", axis=(-2, -1)))
    return copy.replace(res, aux={**res.aux, "trace_distance": distance}).to_host()


# ---------------------------------------------------------------------------
# 5. Exact projection in the Fock space of a small cluster
# ---------------------------------------------------------------------------


def fock_project_gfpeps(state: GaussianFPEPS, *lengths: int, bc="APBC") -> tuple[Array, Array]:
    r"""Project the virtual bonds of a small pure GfPEPS in the full Fock space of its physical and virtual modes.

    Lifts the product of the fiducial states of all sites with :func:`gaussianx.fock.state_vector`, applies the
    projector $\frac{1}{2}(1 + i s\,c_R c_L)$ or $\frac{1}{2}(1 + i s\,c_D c_U)$ of every bond, where $s = -1$ on a
    bond that wraps around an antiperiodic direction, and measures the physical Majorana covariance matrix.
    It uses no Gaussian contraction, so it checks :meth:`GaussianFPEPS.realspace_covariance` independently.

    The $N_{\mathrm{sites}}(f + d\chi)$ Dirac modes are limited to 14; a $2 \times 2$ torus with $f = \chi = 1$ has 12.
    Returns the covariance in the order of :meth:`GaussianFPEPS.realspace_covariance` and the norm of the
    projected state.
    """
    n_sites = math.prod(lengths)
    n_phys = n_sites * state.n_phys
    n_modes = n_phys + n_sites * state.dim * state.chi
    if n_modes > 14:
        raise ValueError(f"The Fock projection needs at most 14 Dirac modes, got {n_modes}.")

    # All physical modes come first, then all virtual ones, both site by site.
    A, B, D = (np.kron(np.eye(n_sites), np.asarray(block)) for block in (state.A, state.B, state.D))
    Gamma_m = fermions.majorana_interleaved_to_blocked(jnp.asarray(np.block([[A, B], [-B.T, D]])))
    space = FermionFock(n_modes)
    psi = state_vector(FermionGaussian(fermions.nambu_covariance(Gamma_m)), space)

    def majorana(vec: Array, m: int) -> Array:
        r"""Apply the Majorana $c_m$: $c + c^\dagger$ of mode `m // 2` for even `m`, $i(c - c^\dagger)$ for odd `m`."""
        lowered, raised = space.apply_c(vec, m // 2), space.apply_cd(vec, m // 2)
        return 1.0j * (lowered - raised) if m % 2 else lowered + raised

    def virtual(site: np.ndarray, leg: int, mode: int) -> int:
        """Majorana index of a virtual mode; the legs L, R, U, D of a site hold `chi` modes each."""
        first = 2 * n_phys + 2 * state.dim * state.chi * int(np.ravel_multi_index(site, lengths))
        return first + leg * state.chi + mode

    # A bond of sign s has the input covariance [Gamma_in]_{ab} = s in Bravyi's Schur complement
    # Gamma_out = A + B (D - Gamma_in)^{-1} B^T. Its projector is (1 - i s c_a c_b) / 2, which is
    # (1 + i c_R c_L) / 2 and (1 + i c_D c_U) / 2 of 1405.0447 Eq. (30).
    for axis, sign in enumerate(boundary_signs(bc, state.dim)):
        for site in np.ndindex(*lengths):
            neighbor = np.array(site)
            neighbor[axis] = (site[axis] + 1) % lengths[axis]
            s = sign if site[axis] + 1 == lengths[axis] else 1
            for mode in range(state.chi):
                a, b = virtual(site, 2 * axis, mode), virtual(neighbor, 2 * axis + 1, mode)
                psi = 0.5 * (psi - 1.0j * s * majorana(majorana(psi, b), a))

    norm = jnp.linalg.norm(psi)
    if norm < 1e-14:
        raise ValueError(f"The projected state has norm {norm:.2e}; use antiperiodic boundaries or an odd length.")

    # Gamma[a, b] = i <c_a c_b> = i <c_a psi | c_b psi> for a != b, because every c_a is Hermitian.
    images = jnp.stack([majorana(psi / norm, m) for m in range(2 * n_phys)])
    return -(images.conj() @ images.T).imag, norm


__all__ = [
    "boundary_hopping_amplitudes",
    "chiral_p_wave_hamiltonian_k",
    "fit_covariance",
    "flat_band_disorder_gap",
    "fock_project_gfpeps",
    "kraus_critical_asymptotics",
    "kraus_critical_gfpeps",
    "kraus_gapped_gfpeps",
    "minimize_free_energy",
    "qwz_chern_hamiltonian_k",
    "qwz_exact_observables",
    "traceless_charge_symmetry",
    "wahl_analytical_chiral_gfpeps",
    "wahl_chern2_gfpeps",
    "wahl_chiral_superconductor_gfpeps",
    "wahl_frustration_free_hamiltonian_k",
    "wahl_trivial_gfpeps",
]
