r"""Lattice models and exact Fock-space non-Gaussian EoP solver for `arXiv:2009.11884`.

Implements the two 1D periodic lattice benchmarks and the exact small-system
non-Gaussian Entanglement of Purification (EoP) solver from Windt, Jahn, Eisert, and
Hackl, *Local optimization on pure Gaussian state manifolds*, SciPost Phys. **10**, 066
(2021) (`arXiv:2009.11884`, Sec. VI):

1. **1D periodic Klein–Gordon scalar field** (`klein_gordon_ring_covariance`,
   `klein_gordon_interval_covariance`): Eq. (183) discretized on an $N$-site ring with
   mass $m$ and lattice spacing $\delta$, in `NOTATION.md` blocked $(x, p)$ order.
2. **1D periodic XY / critical transverse-field Ising ring** (`xy_ring_covariance`,
   `xy_interval_covariance`): Eq. (184) in the exact even-parity Neveu–Schwarz sector
   (`sector="even"`, matching Table VI), exact odd-parity Ramond sector (`sector="odd"`),
   and the `anc/GaussianOptimizationExamples.nb` `XYoddcmRes` state
   (`sector="odd_notebook_erratum"`, which generated published Table V).
3. **Exact non-Gaussian fermionic EoP** (`exact_fermion_nongaussian_eop`): lifts the
   4-mode canonical purification ($N_A = N_B = N_{A'} = N_{B'} = 1$) via
   `gaussianx.fock.state_vector` into `FermionFock(4)` ($\dim = 16$) and optimizes
   $S(\rho_{AA'})$ over physical parity-preserving unitaries
   $U_{A'B'} \in \mathrm{U}(2)_{\mathrm{even}} \oplus \mathrm{U}(2)_{\mathrm{odd}}$
   (which include the non-Gaussian quartic parity interaction $e^{i\phi P_{A'B'}}$) or
   over all $U_{A'B'} \in \mathrm{U}(4)$ using compiled Layer-3 `RiemannianCG`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import expm
import numpy as np

from .. import fock
from ..gaussian import fermions, metaplectic
from ..minimizers import ManifoldProblem, RiemannianCG
from ..observable import purification as pur
from ..vqs import FermionGaussian


# ---------------------------------------------------------------------------
# 1. 1D periodic Klein–Gordon scalar field (Eq. 183)
# ---------------------------------------------------------------------------


def klein_gordon_ring_covariance(
    n_sites: int,
    *,
    mass: float = 0.1,
    spacing: float = 1.0,
    dtype=jnp.float64,
) -> Array:
    r"""Ground-state blocked bosonic covariance $\Gamma_b$ of the 1D periodic Klein–Gordon ring (Eq. 183).

    For the discretized Klein–Gordon Hamiltonian on $N$ periodic sites with lattice spacing
    $\delta$ (`spacing`) and mass $m$ (`mass`),

    $$
    \hat{H} = \frac{\delta}{2}\sum_{i=1}^N \left(
        \hat{\pi}_i^2 + \frac{m^2}{\delta^2}\hat{\varphi}_i^2
        + \frac{1}{\delta^4}(\hat{\varphi}_i - \hat{\varphi}_{i+1})^2
    \right),
    $$

    the normal-mode frequencies are $\omega_k = \sqrt{m^2 + (\tfrac{2}{\delta}\sin\frac{\pi k}{N})^2}$
    ($k = 0, \dots, N-1$). Returns the pure blocked $(x, p)$ covariance matrix of shape
    `(2*n_sites, 2*n_sites)` with $\Gamma_{xx,ij} = \frac{1}{N}\sum_k \omega_k^{-1}\cos\frac{2\pi k(i-j)}{N}$
    and $\Gamma_{pp,ij} = \frac{1}{N}\sum_k \omega_k \cos\frac{2\pi k(i-j)}{N}$, satisfying
    $\Gamma_b \sigma \Gamma_b = \sigma$.
    """
    if n_sites < 2:
        raise ValueError(f"n_sites must be >= 2, got {n_sites}.")
    if mass <= 0.0:
        raise ValueError(f"mass must be strictly positive (zero mode diverges at m=0), got {mass}.")
    k = jnp.arange(n_sites, dtype=dtype)
    omega = jnp.sqrt(
        jnp.asarray(mass, dtype=dtype) ** 2
        + (2.0 / jnp.asarray(spacing, dtype=dtype) * jnp.sin(jnp.pi * k / n_sites)) ** 2
    )
    ft_x = jnp.real(jnp.fft.ifft(1.0 / omega))
    ft_p = jnp.real(jnp.fft.ifft(omega))
    idx = (jnp.arange(n_sites)[:, None] - jnp.arange(n_sites)[None, :]) % n_sites
    G_xx = ft_x[idx]
    G_pp = ft_p[idx]
    Z = jnp.zeros((n_sites, n_sites), dtype=dtype)
    return jnp.block([[G_xx, Z], [Z, G_pp]])


def klein_gordon_interval_covariance(
    n_sites: int,
    n_A: int,
    n_B: int,
    distance: int,
    *,
    mass: float = 0.1,
    spacing: float = 1.0,
    dtype=jnp.float64,
) -> Array:
    r"""Reduced blocked covariance $\Gamma_{b,AB}$ of two disjoint intervals on the Klein–Gordon ring.

    Selects contiguous intervals $A = \{0, \dots, N_A - 1\}$ and
    $B = \{N_A + d, \dots, N_A + d + N_B - 1\}$ separated by $d$ sites (`distance`),
    matching `KGcmRes[{L, l, m}, {dimA, dimB, d}]` in `anc/GaussianOptimizationExamples.nb`.
    """
    if n_A + distance + n_B > n_sites:
        raise ValueError(
            f"Intervals (n_A={n_A}, d={distance}, n_B={n_B}) exceed ring size n_sites={n_sites}."
        )
    Gamma_full = klein_gordon_ring_covariance(
        n_sites, mass=mass, spacing=spacing, dtype=dtype
    )
    sites = tuple(range(n_A)) + tuple(range(n_A + distance, n_A + distance + n_B))
    _, Gamma_ab = metaplectic.restrict_boson_covariance(
        jnp.zeros((2 * n_sites,), dtype=dtype), Gamma_full, sites
    )
    return Gamma_ab


# ---------------------------------------------------------------------------
# 2. 1D periodic XY / critical transverse-field Ising ring (Eq. 184)
# ---------------------------------------------------------------------------


def _xy_bogoliubov_angles(
    n_sites: int,
    J: float,
    h: float,
    gamma: float,
    *,
    antiperiodic: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Compute $(k_m, |v_k|^2 - |u_k|^2, 2\,\mathrm{Im}(v_k u_k))$ for the 1D periodic XY ring."""
    k_idx = np.arange(n_sites, dtype=np.float64)
    k = (2.0 * np.pi * k_idx + (np.pi if antiperiodic else 0.0)) / float(n_sites)
    eps = np.sqrt(
        h**2
        + 2.0 * h * J * np.cos(k)
        + J**2
        + (gamma**2 - 1.0) * (J**2) * (np.sin(k) ** 2)
    )
    a = -J * np.cos(k) - h
    b = gamma * J * np.sin(k)
    u = np.zeros(n_sites, dtype=np.complex128)
    v = np.zeros(n_sites, dtype=np.complex128)
    for idx_i, ki in enumerate(k):
        if (not antiperiodic) and np.isclose(ki, 0.0):
            u[idx_i] = 0.0
            v[idx_i] = 1j
        elif (not antiperiodic) and np.isclose(ki, np.pi):
            u[idx_i] = 1.0
            v[idx_i] = 0.0
        else:
            den = np.sqrt(2.0 * eps[idx_i] * (eps[idx_i] + a[idx_i]))
            u[idx_i] = (eps[idx_i] + a[idx_i]) / den
            v[idx_i] = 1j * b[idx_i] / den
    c_diag = np.abs(v) ** 2 - np.abs(u) ** 2
    s_off = 2.0 * np.imag(v * u)
    return k, c_diag, s_off


def xy_ring_covariance(
    n_sites: int,
    *,
    J: float = 1.0,
    h: float = 1.0,
    gamma: float = 1.0,
    sector: Literal["even", "odd", "odd_notebook_erratum"] = "even",
    dtype=jnp.float64,
) -> Array:
    r"""Ground-state blocked Majorana covariance $\Gamma_m$ of the 1D periodic XY / Ising ring (Eq. 184).

    Constructs the exact Jordan–Wigner Majorana covariance in `NOTATION.md` blocked
    $(a_1, a_2)$ conventions ($\Gamma_m = -\Omega_{\mathrm{Windt}}$, vacuum $\Gamma_m = -\sigma$)
    for the spin-$1/2$ XY ring (transverse-field Ising at $\gamma = 1$, critical at $J = h$):

    $$
    \hat{H} = -\sum_{i=1}^N \left(
        J\big[(1+\gamma)\hat{S}_i^x \hat{S}_{i+1}^x + (1-\gamma)\hat{S}_i^y \hat{S}_{i+1}^y\big]
        + h\,\hat{S}_i^z
    \right).
    $$

    Parameters
    ----------
    n_sites : int
        Number of sites $N$ on the periodic ring.
    J, h, gamma : float, default=1.0
        Exchange coupling, transverse field, and XY anisotropy ($\gamma = 1$ gives the
        transverse-field Ising chain Eq. 184).
    sector : {'even', 'odd', 'odd_notebook_erratum'}, default='even'
        - ``'even'``: exact even-parity (Neveu–Schwarz, anti-periodic $k_m = (2\pi m + \pi)/N$)
          pure ground state ($\Gamma_m^2 = -I$), matching `XYcm` and Table VI.
        - ``'odd'``: exact odd-parity (Ramond, periodic $k_m = 2\pi m/N$) pure state ($\Gamma_m^2 = -I$).
        - ``'odd_notebook_erratum'``: reproduces `XYoddcm` / `XYoddcmRes` in
          `anc/GaussianOptimizationExamples.nb` (where the anti-periodic phase factor
          $e^{i\pi(r+1)/N}$ and `Sign[j - l]` were retained when switching to $k_m = 2\pi m/N$).
          This produces a valid mixed Gaussian covariance ($0 < -\Gamma_m^2 < I$) that
          reproduces published Table V of `arXiv:2009.11884` to all 8 decimal places.
    """
    if n_sites < 2:
        raise ValueError(f"n_sites must be >= 2, got {n_sites}.")
    k_idx = np.arange(n_sites, dtype=np.float64)
    phase = np.exp(1j * 2.0 * np.pi * k_idx / float(n_sites))

    if sector == "even":
        _, c_diag, s_off = _xy_bogoliubov_angles(
            n_sites, J, h, gamma, antiperiodic=True
        )
        cor = np.exp(1j * np.pi * (k_idx + 1.0) / float(n_sites))
        ft = np.real(np.fft.ifft(c_diag * phase) * cor) + np.imag(
            np.fft.ifft(s_off * phase) * cor
        )
        # Anti-periodic Toeplitz block Omega_Windt matching XYcm / XYcmRes
        i_grid, j_grid = np.meshgrid(np.arange(n_sites), np.arange(n_sites), indexing="ij")
        diff = (i_grid - j_grid) % n_sites
        Om_w = np.where(diff == 0, -ft[-1], np.sign(i_grid - j_grid) * ft[(diff - 1) % n_sites])
    elif sector == "odd":
        _, c_diag, s_off = _xy_bogoliubov_angles(
            n_sites, J, h, gamma, antiperiodic=False
        )
        ft = np.real(np.fft.ifft(c_diag * phase)) + np.imag(
            np.fft.ifft(s_off * phase)
        )
        # Periodic Toeplitz block (no anti-periodic sign flip)
        i_grid, j_grid = np.meshgrid(np.arange(n_sites), np.arange(n_sites), indexing="ij")
        diff = (i_grid - j_grid) % n_sites
        Om_w = np.where(diff == 0, ft[-1], ft[(diff - 1) % n_sites])
    elif sector == "odd_notebook_erratum":
        _, c_diag, s_off = _xy_bogoliubov_angles(
            n_sites, J, h, gamma, antiperiodic=False
        )
        cor = np.exp(1j * np.pi * (k_idx + 1.0) / float(n_sites))
        ft = np.real(np.fft.ifft(c_diag * phase) * cor) + np.imag(
            np.fft.ifft(s_off * phase) * cor
        )
        i_grid, j_grid = np.meshgrid(np.arange(n_sites), np.arange(n_sites), indexing="ij")
        diff = (i_grid - j_grid) % n_sites
        Om_w = np.where(diff == 0, -ft[-1], np.sign(i_grid - j_grid) * ft[(diff - 1) % n_sites])
    else:
        raise ValueError(
            f"Unknown sector {sector!r}; expected 'even', 'odd', or 'odd_notebook_erratum'."
        )

    # Convert Windt Omega_Windt -> NOTATION.md Gamma_m = -Omega_Windt!
    Z = np.zeros((n_sites, n_sites), dtype=np.float64)
    Gm_np = -np.block([[Z, Om_w], [-Om_w.T, Z]])
    return jnp.asarray(Gm_np, dtype=dtype)


def xy_interval_covariance(
    n_sites: int,
    n_A: int,
    n_B: int,
    distance: int,
    *,
    J: float = 1.0,
    h: float = 1.0,
    gamma: float = 1.0,
    sector: Literal["even", "odd", "odd_notebook_erratum"] = "even",
    dtype=jnp.float64,
) -> Array:
    r"""Reduced blocked Majorana covariance $\Gamma_{m,AB}$ for two disjoint intervals on the XY/Ising ring."""
    if n_A + distance + n_B > n_sites:
        raise ValueError(
            f"Intervals (n_A={n_A}, d={distance}, n_B={n_B}) exceed ring size n_sites={n_sites}."
        )
    Gamma_full = xy_ring_covariance(
        n_sites, J=J, h=h, gamma=gamma, sector=sector, dtype=dtype
    )
    sites = tuple(range(n_A)) + tuple(range(n_A + distance, n_A + distance + n_B))
    return metaplectic.restrict_majorana_covariance(Gamma_full, sites)


# ---------------------------------------------------------------------------
# 3. Exact Fock-space non-Gaussian fermionic EoP solver (Conjecture 1 / Table V)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _UnitaryGroupManifold:
    r"""Complex unitary Lie group $\mathrm{U}(d)$ (or parity-blocked $\mathrm{U}(2)\oplus\mathrm{U}(2)$) with Cayley retraction."""

    parity_mask: Array | None = None

    def _project_algebra(self, A: Array) -> Array:
        K = 0.5 * (A - A.conj().mT)
        if self.parity_mask is not None:
            K = K * self.parity_mask
        return K

    def retract(self, U: Array) -> Array:
        G = 0.5 * (U.conj().mT @ U + (U.conj().mT @ U).conj().mT)
        w, V = jnp.linalg.eigh(G)
        inv_sqrt = (V * jax.lax.rsqrt(jnp.maximum(w, 1.0e-30))[None, :]) @ V.conj().mT
        return U @ inv_sqrt

    def riemannian_grad(self, U: Array, euc_grad: Array) -> Array:
        # JAX Wirtinger gradient g satisfies df = Re sum(g * dU) = Re Tr(g^T dU) = Re Tr((g^*)^H dU).
        G_euc = euc_grad.conj()
        A = U.conj().mT @ G_euc
        return self._project_algebra(A).astype(U.dtype)

    def inner(self, U: Array, K1: Array, K2: Array) -> Array:
        del U
        return jnp.real(jnp.sum(K1.conj() * K2))

    def transport(self, U: Array, to_U: Array, K: Array) -> Array:
        del U, to_U
        return self._project_algebra(K)

    def retract_step(self, U: Array, K: Array, step: float | Array) -> Array:
        K_u = self._project_algebra(K)
        return U @ fermions.cayley_unitary(K_u, step)


@jax.custom_vjp
def _fock_rho_entropy(rho: Array) -> Array:
    r"""Degeneracy-free von Neumann entropy $-\mathrm{tr}(\rho \ln \rho)$ of a Hermitian density matrix."""
    H = 0.5 * (rho + rho.conj().mT)
    p = jnp.linalg.eigvalsh(H)
    rdtype = p.dtype
    eps = jnp.asarray(1.0e-15 if rdtype == jnp.float64 else 1.0e-7, dtype=rdtype)
    p_c = jnp.clip(p, 0.0, 1.0)
    safe_p = jnp.where(p_c > eps, p_c, 1.0)
    return -jnp.sum(jnp.where(p_c > eps, p_c * jnp.log(safe_p), 0.0), axis=-1)


def _fock_rho_entropy_fwd(rho: Array):
    H = 0.5 * (rho + rho.conj().mT)
    p, U = jnp.linalg.eigh(H)
    rdtype = p.dtype
    eps = jnp.asarray(1.0e-15 if rdtype == jnp.float64 else 1.0e-7, dtype=rdtype)
    p_c = jnp.clip(p, 0.0, 1.0)
    safe_p = jnp.where(p_c > eps, p_c, 1.0)
    val = -jnp.sum(jnp.where(p_c > eps, p_c * jnp.log(safe_p), 0.0), axis=-1)
    return val, (p_c, U)


def _fock_rho_entropy_bwd(res, g_out: Array):
    p_c, U = res
    rdtype = p_c.dtype
    eps = jnp.asarray(1.0e-14 if rdtype == jnp.float64 else 1.0e-6, dtype=rdtype)
    p_safe = jnp.clip(p_c, eps, 1.0)
    # dS = -Tr(d rho (log rho + I)); JAX Wirtinger grad satisfies Re sum(g * d rho) = Re Tr(g^T d rho)
    # => g_wirtinger = (-(log rho + I))^T = (-(log rho + I))^* since log rho + I is Hermitian.
    w = jnp.where(p_c > 0.5 * eps, -(jnp.log(p_safe) + 1.0), 0.0)
    grad_euc = (U * w[..., None, :]) @ U.conj().mT
    grad_euc = 0.5 * (grad_euc + grad_euc.conj().mT)
    g_scale = g_out[..., None, None] if g_out.ndim > 0 else g_out
    return (g_scale * grad_euc.conj(),)


_fock_rho_entropy.defvjp(_fock_rho_entropy_fwd, _fock_rho_entropy_bwd)


def _fermionic_swap_ba_prime(dtype=jnp.complex128) -> Array:
    r"""Build the exact graded fermionic mode-swap matrix $|n_A, n_B, n_{A'}, n_{B'}\rangle \mapsto (-1)^{n_B n_{A'}} |n_A, n_{A'}, n_B, n_{B'}\rangle$."""
    sw = np.zeros((16, 16), dtype=np.complex128)
    for idx in range(16):
        n_a = (idx >> 3) & 1
        n_b = (idx >> 2) & 1
        n_ap = (idx >> 1) & 1
        n_bp = idx & 1
        new_idx = (n_a << 3) | (n_ap << 2) | (n_b << 1) | n_bp
        sw[new_idx, idx] = -1.0 if (n_b and n_ap) else 1.0
    return jnp.asarray(sw, dtype=dtype)


def _qubit_swap_ba_prime(dtype=jnp.complex128) -> Array:
    r"""Build the ungraded tensor-product mode-swap $|n_A, n_B, n_{A'}, n_{B'}\rangle \mapsto |n_A, n_{A'}, n_B, n_{B'}\rangle$."""
    sw = np.zeros((16, 16), dtype=np.complex128)
    for idx in range(16):
        n_a = (idx >> 3) & 1
        n_b = (idx >> 2) & 1
        n_ap = (idx >> 1) & 1
        n_bp = idx & 1
        new_idx = (n_a << 3) | (n_ap << 2) | (n_b << 1) | n_bp
        sw[new_idx, idx] = 1.0
    return jnp.asarray(sw, dtype=dtype)


def exact_fermion_nongaussian_eop(
    Gamma_m_AB: Array,
    *,
    mode: Literal["parity_preserving", "full_u4_pinched", "full_u4_qubit"] = "parity_preserving",
    n_restarts: int = 12,
    init_scale: float = 1.2,
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
) -> pur.PurificationResult:
    r"""Exact Fock-space non-Gaussian EoP for $N_A = N_B = 1$, $N_{A'} = N_{B'} = 1$ (Conjecture 1 / Table V).

    Lifts the minimal canonical 4-mode fermionic Gaussian purification of $\Gamma_{m,AB}$ into
    `gaussianx.fock.FermionFock(4)` ($\dim = 16$) via `fock.state_vector` and minimizes the
    exact von Neumann entropy $S(\rho_{AA'})$ over general non-Gaussian purifying unitaries
    $U_{A'B'}$ using compiled multi-start `RiemannianCG`:

    - ``mode='parity_preserving'`` (default): optimizes over all physical parity-preserving
      fermionic unitaries $U_{A'B'} \in \mathrm{U}(2)_{\mathrm{even}} \oplus \mathrm{U}(2)_{\mathrm{odd}}$
      (8 real parameters, strictly containing the 6-parameter Gaussian $\mathrm{SO}(4)$ group
      plus the non-Gaussian quartic parity generator $e^{i\phi P_{A'B'}}$) using the exact
      graded fermionic mode-swap $(-1)^{n_B n_{A'}}$ (Eq. 185, Banuls–Cirac–Wolf 2007).
    - ``mode='full_u4_pinched'``: optimizes over all $U_{A'B'} \in \mathrm{U}(4)$ (16 real
      parameters) with the graded fermionic swap and physical parity superselection pinching
      of $\rho_{AA'}$ (removing unphysical even–odd coherences).
    - ``mode='full_u4_qubit'``: optimizes over all $U_{A'B'} \in \mathrm{U}(4)$ (16 real
      parameters) under the ungraded Jordan–Wigner qubit tensor-product partial trace.

    Returns
    -------
    PurificationResult
        Optimal non-Gaussian EoP in nats (`value`), optimal $4 \times 4$ purifying unitary
        (`M_opt`), lifted canonical purified covariance (`Gamma_pure`), gradient residual,
        steps, convergence flag, and per-restart objective values.
    """
    if Gamma_m_AB.shape != (4, 4):
        raise ValueError(
            f"exact_fermion_nongaussian_eop requires 2-mode (4, 4) Gamma_m_AB, got {Gamma_m_AB.shape}."
        )
    Gm_pure, _, _ = pur.fermion_canonical_purification(Gamma_m_AB, n_anc=2)
    Gf_pure = fermions.nambu_covariance(Gm_pure)
    space = fock.FermionFock(4)
    psi0 = fock.state_vector(FermionGaussian(Gf_pure), space)
    cdtype = psi0.dtype
    rdtype = jnp.finfo(cdtype).dtype
    psi_mat = psi0.reshape((4, 4))

    # Parity-preserving mask on 2-mode Fock basis (0=|00>, 3=|11> even; 1=|01>, 2=|10> odd)
    par_mask_np = np.zeros((4, 4), dtype=np.float64)
    par_mask_np[np.ix_([0, 3], [0, 3])] = 1.0
    par_mask_np[np.ix_([1, 2], [1, 2])] = 1.0
    par_mask = jnp.asarray(par_mask_np, dtype=rdtype)

    if mode == "parity_preserving":
        sw = _fermionic_swap_ba_prime(cdtype)
        manifold = _UnitaryGroupManifold(parity_mask=par_mask)

        def obj_fn(U: Array) -> Array:
            psi_u = (psi_mat @ U.T).reshape((16,))
            M_re = (sw @ psi_u).reshape((4, 4))
            rho_aa = M_re @ M_re.conj().T
            return _fock_rho_entropy(rho_aa)

    elif mode == "full_u4_pinched":
        sw = _fermionic_swap_ba_prime(cdtype)
        manifold = _UnitaryGroupManifold(parity_mask=None)

        def obj_fn(U: Array) -> Array:
            psi_u = (psi_mat @ U.T).reshape((16,))
            M_re = (sw @ psi_u).reshape((4, 4))
            rho_aa = (M_re @ M_re.conj().T) * par_mask
            return _fock_rho_entropy(rho_aa)

    elif mode == "full_u4_qubit":
        sw = _qubit_swap_ba_prime(cdtype)
        manifold = _UnitaryGroupManifold(parity_mask=None)

        def obj_fn(U: Array) -> Array:
            psi_u = (psi_mat @ U.T).reshape((16,))
            M_re = (sw @ psi_u).reshape((4, 4))
            rho_aa = M_re @ M_re.conj().T
            return _fock_rho_entropy(rho_aa)

    else:
        raise ValueError(
            f"Unknown mode {mode!r}; expected 'parity_preserving', 'full_u4_pinched', or 'full_u4_qubit'."
        )

    # Multi-start seeds on U(4) or U(2) (+) U(2) (first seed = identity)
    key = jax.random.PRNGKey(seed)
    kr, ki = jax.random.split(key)
    eye4 = jnp.eye(4, dtype=cdtype)
    if n_restarts <= 1:
        U_starts = eye4[None, :, :]
    else:
        raw = jax.random.normal(kr, (n_restarts - 1, 4, 4), dtype=rdtype) + 1j * jax.random.normal(
            ki, (n_restarts - 1, 4, 4), dtype=rdtype
        )
        K = jax.vmap(manifold._project_algebra)(raw)
        norms = jnp.linalg.norm(K, axis=(-2, -1), keepdims=True)
        K = K * (jnp.asarray(init_scale, dtype=rdtype) / jnp.maximum(norms, 1.0e-12))
        Us = jax.vmap(expm)(K)
        U_starts = jnp.concatenate((eye4[None, :, :], Us), axis=0)

    problem = ManifoldProblem.from_manifold(manifold, obj_fn)
    solver = RiemannianCG(gtol=tol, max_steps=max_steps, alpha0=1.0, alpha_max=8.0, restart_every=20)
    res = jax.jit(jax.vmap(lambda U0: solver.minimize(problem, U0)))(U_starts)
    best_i = jnp.argmin(res.objective)
    return pur.PurificationResult(
        value=res.objective[best_i],
        M_opt=res.value[best_i],
        Gamma_pure=Gm_pure,
        residual=res.residual[best_i],
        steps=res.steps[best_i],
        converged=res.converged[best_i],
        all_values=res.objective,
    )


__all__ = [
    "exact_fermion_nongaussian_eop",
    "klein_gordon_interval_covariance",
    "klein_gordon_ring_covariance",
    "xy_interval_covariance",
    "xy_ring_covariance",
]
