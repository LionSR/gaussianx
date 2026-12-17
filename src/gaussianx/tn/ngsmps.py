r"""Unified Fermion/Boson Non-Gaussian MPS (`NGSMPS`) solver (`arXiv:2607.08176`).

Implements real-space and translation-invariant (`NGSMPS*`) Non-Gaussian MPS
ground-state solvers for generalized electron–phonon Hamiltonians with arbitrary
nonlocal coupling matrix $g_{lj}$ and dispersive phonon matrix $\omega_{ll'}$:

$$
H = \sum_{i, j, \sigma} t_{ij} c_{i\sigma}^\dagger c_{j\sigma}
  + \sum_i U_i n_{i\downarrow} n_{i\uparrow}
  + \frac{1}{2} \sum_{i, j} V^{\mathrm{bare}}_{ij} n_i n_j
  + \sum_{l, l'} \omega_{ll'} a_l^\dagger a_{l'}
  + \sum_{l, j} g_{lj} x_l n_j,
$$

using gaussianx quadratures $x_l = a_l + a_l^\dagger$, $p_l = i(a_l^\dagger - a_l)$
($[x_l, p_{l'}] = 2i \delta_{ll'}$).

Key components:

- `ElectronPhononSystem` / `GeneralizedHubbardHolstein`: unified problem descriptor
  for 1D chains, 2D ladders, nonlocal couplings $g_{lj}$, and dispersive phonons
  $\omega_{ll'}$, for both spinful and spinless fermions.
- `pullback_effective_hamiltonian` & `effective_V_nn`: exact decomposition
  $V_{nn} = \mathcal{V}^{\mathrm{inst}} + \mathcal{V}^{\mathrm{ret}}$ with
  $\mathcal{V}^{\mathrm{inst}} = -2 g^\top \omega^{-1} g$ and
  $\mathcal{V}^{\mathrm{ret}} = 2 \tilde{g}^\top \omega^{-1} \tilde{g}$
  (`2607.08176` Eq. (10)), where $\tilde{g} = g - \omega W_x$.
- `optimal_squeezing_gamma_pp`: exact pure bosonic squeezing fixed point
  $\Gamma_{pp} = \omega^{1/2}\bigl(\omega^{1/2}(\omega - \kappa)\omega^{1/2}\bigr)^{-1/2}\omega^{1/2}$
  (`2607.08176` Eq. (9)) with exact Hellmann–Feynman displacement
  $\Delta_x^* = -2 \omega^{-1} \tilde{g} \langle n \rangle_e$.
- `solve_ngsmps_ground`: backend-agnostic spinful NGSMPS working with any
  `MatterBackend` (`JaxMPSBackend`, `QuimbMPSBackend`, `ExactMatterBackend`).
- `solve_spinless_holstein_ngsmps`: pure-JAX spinless fermion + Gaussian boson
  NGSMPS using `SpinlessFermionSite` + `build_mpo` + `dmrg2`.
- `dressed_one_rdm` & `dressed_pair_correlations`: exact polaron-dressed physical
  observables (`2607.08176` Eqs. (B13)–(B14)).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..minimizers import lbfgs as _lbfgs
from ..operator.terms import (
    OperatorSum,
    fermion_density_density_word,
    fermion_quadratic_word,
)
from ..transformations.displacement import WeylLangFirsov
from ..vqs.gaussian import BosonGaussian, FermionGaussian
from ..vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterBackend,
    MatterMoments,
    PairCorrelations,
)
from ..vqs.slater import SpinSlater
from .dmrg import JaxMPSBackend, dmrg2
from .gaussian_init import spin_slater_to_mps
from .mpo_builder import build_mpo, mps_to_exact_ket
from .mps import MPS
from .sites import SpinlessFermionSite


# ---------------------------------------------------------------------------
# Generalized Electron–Phonon System Descriptor
# ---------------------------------------------------------------------------


def _normalize_couplings(
    n_sites: int,
    g_eph: float | Array,
    omega: float | Array,
) -> tuple[Array, Array]:
    """Normalize `(g_eph, omega)` into `(g_mat (N_b, N), omega_mat (N_b, N_b))`."""
    g_arr = jnp.asarray(g_eph, dtype=jnp.float64)
    if g_arr.ndim == 0:
        g_mat = g_arr * jnp.eye(n_sites, dtype=jnp.float64)
    elif g_arr.ndim == 1:
        g_mat = jnp.diag(g_arr)
    elif g_arr.ndim == 2:
        if g_arr.shape[1] != n_sites:
            raise ValueError(f"g_eph has {g_arr.shape[1]} site columns, expected {n_sites}.")
        g_mat = g_arr
    else:
        raise ValueError(f"Expected scalar, 1D, or 2D g_eph, got shape {g_arr.shape}.")

    n_b = int(g_mat.shape[0])
    om_arr = jnp.asarray(omega, dtype=jnp.float64)
    if om_arr.ndim == 0:
        om_mat = om_arr * jnp.eye(n_b, dtype=jnp.float64)
    elif om_arr.ndim == 1:
        if om_arr.shape[0] != n_b:
            raise ValueError(f"omega has length {om_arr.shape[0]}, expected {n_b}.")
        om_mat = jnp.diag(om_arr)
    elif om_arr.ndim == 2:
        if om_arr.shape != (n_b, n_b):
            raise ValueError(f"omega has shape {om_arr.shape}, expected ({n_b}, {n_b}).")
        om_mat = 0.5 * (om_arr + om_arr.T)
    else:
        raise ValueError(f"Expected scalar, 1D, or 2D omega, got shape {om_arr.shape}.")
    return g_mat, om_mat


@dataclass(frozen=True)
class ElectronPhononSystem:
    r"""General real-space electron–phonon Hamiltonian with nonlocal $g_{lj}$ and dispersive $\omega_{ll'}$."""

    t_bare: Array
    g_eph: Array
    omega: Array
    U: Array | float = 0.0
    V_bare: Array | None = None
    spinful: bool = True

    def __post_init__(self) -> None:
        t_mat = jnp.asarray(self.t_bare)
        if t_mat.ndim != 2 or t_mat.shape[0] != t_mat.shape[1]:
            raise ValueError(f"t_bare must be square (N, N), got {t_mat.shape}.")
        N = int(t_mat.shape[0])
        g_mat, om_mat = _normalize_couplings(N, self.g_eph, self.omega)
        u_arr = jnp.asarray(self.U, dtype=jnp.float64)
        v_arr = None if self.V_bare is None else 0.5 * (jnp.asarray(self.V_bare, dtype=jnp.float64) + jnp.asarray(self.V_bare, dtype=jnp.float64).T)
        object.__setattr__(self, "t_bare", t_mat)
        object.__setattr__(self, "g_eph", g_mat)
        object.__setattr__(self, "omega", om_mat)
        object.__setattr__(self, "U", u_arr)
        object.__setattr__(self, "V_bare", v_arr)

    @property
    def n_sites(self) -> int:
        return int(self.t_bare.shape[0])

    @property
    def n_bosons(self) -> int:
        return int(self.g_eph.shape[0])

    @classmethod
    def chain_1d(
        cls,
        L: int,
        *,
        t: float = 1.0,
        U: float = 0.0,
        omega: float = 1.0,
        g0: float = 0.0,
        r_g: int = 0,
        periodic: bool = False,
        V_nn_bare: float = 0.0,
        phonon_hop: float = 0.0,
        spinful: bool = True,
    ) -> ElectronPhononSystem:
        r"""Build a 1D generalized Hubbard–Holstein / spinless Holstein chain with nonlocal coupling.

        Coupling matrix:
        $g_{lj} = g_0 / \sqrt{1 + d(l, j)^2}$ for $d(l, j) \le r_g$ (`arXiv:2607.08176` Fig. 1).
        """
        t_np = np.zeros((L, L), dtype=np.float64)
        v_np = np.zeros((L, L), dtype=np.float64)
        om_np = float(omega) * np.eye(L, dtype=np.float64)
        for i in range(L - 1):
            t_np[i, i + 1] = t_np[i + 1, i] = -float(t)
            v_np[i, i + 1] = v_np[i + 1, i] = float(V_nn_bare)
            om_np[i, i + 1] = om_np[i + 1, i] = float(phonon_hop)
        if periodic and L > 2:
            t_np[0, L - 1] = t_np[L - 1, 0] = -float(t)
            v_np[0, L - 1] = v_np[L - 1, 0] = float(V_nn_bare)
            om_np[0, L - 1] = om_np[L - 1, 0] = float(phonon_hop)

        g_np = np.zeros((L, L), dtype=np.float64)
        for l_idx in range(L):
            for j in range(L):
                d = abs(l_idx - j)
                if periodic:
                    d = min(d, L - d)
                if d <= r_g:
                    g_np[l_idx, j] = float(g0) / math.sqrt(1.0 + float(d * d))

        return cls(
            t_bare=jnp.asarray(t_np, dtype=jnp.float64),
            g_eph=jnp.asarray(g_np, dtype=jnp.float64),
            omega=jnp.asarray(om_np, dtype=jnp.float64),
            U=float(U) if spinful else 0.0,
            V_bare=jnp.asarray(v_np, dtype=jnp.float64) if abs(V_nn_bare) > 0.0 else None,
            spinful=spinful,
        )

    @classmethod
    def ladder_2d(
        cls,
        Lx: int,
        Ly: int,
        *,
        t: float = 1.0,
        U: float = 0.0,
        omega: float = 1.0,
        g0: float = 0.0,
        r_g: int = 0,
        pbc_x: bool = False,
        pbc_y: bool = False,
        spinful: bool = True,
    ) -> ElectronPhononSystem:
        r"""Build a row-major $L_x \times L_y$ 2D ladder/cylinder (`site = x * Ly + y`)."""
        N = Lx * Ly
        t_np = np.zeros((N, N), dtype=np.float64)
        coords = [(x, y) for x in range(Lx) for y in range(Ly)]
        for x in range(Lx):
            for y in range(Ly):
                i = x * Ly + y
                if x + 1 < Lx:
                    j = (x + 1) * Ly + y
                    t_np[i, j] = t_np[j, i] = -float(t)
                elif pbc_x and Lx > 2:
                    j = 0 * Ly + y
                    t_np[i, j] = t_np[j, i] = -float(t)
                if y + 1 < Ly:
                    j = x * Ly + (y + 1)
                    t_np[i, j] = t_np[j, i] = -float(t)
                elif pbc_y and Ly > 2:
                    j = x * Ly + 0
                    t_np[i, j] = t_np[j, i] = -float(t)

        g_np = np.zeros((N, N), dtype=np.float64)
        r_g2 = float(r_g * r_g) + 1e-12
        for l_idx, (xl, yl) in enumerate(coords):
            for j, (xj, yj) in enumerate(coords):
                dx = abs(xl - xj)
                dy = abs(yl - yj)
                if pbc_x:
                    dx = min(dx, Lx - dx)
                if pbc_y:
                    dy = min(dy, Ly - dy)
                d2 = float(dx * dx + dy * dy)
                if d2 <= r_g2:
                    g_np[l_idx, j] = float(g0) / math.sqrt(1.0 + d2)

        return cls(
            t_bare=jnp.asarray(t_np, dtype=jnp.float64),
            g_eph=jnp.asarray(g_np, dtype=jnp.float64),
            omega=float(omega) * jnp.eye(N, dtype=jnp.float64),
            U=float(U) if spinful else 0.0,
            spinful=spinful,
        )


GeneralizedHubbardHolstein = ElectronPhononSystem


@dataclass(frozen=True)
class NGSMPSState:
    r"""Variational state and diagnostics returned by `solve_ngsmps_ground` & `solve_spinless_holstein_ngsmps`."""

    matter_state: Any
    weyl: WeylLangFirsov
    bosons: BosonGaussian
    effective_hamiltonian: EffectiveHubbardHamiltonian
    V_inst: Array
    V_ret: Array
    energy: float
    history: tuple[float, ...]
    moments: MatterMoments | None = None
    one_rdm: Array | None = None
    density: Array | None = None
    density_density: Array | None = None
    min_softening_eig: float | None = None

    @property
    def V_total(self) -> Array:
        r"""Total phonon-mediated density–density matrix $\mathcal{V}^{\mathrm{inst}} + \mathcal{V}^{\mathrm{ret}}$."""
        return self.V_inst + self.V_ret

    @property
    def t_renorm_ratio(self) -> float:
        """Average hopping renormalization ratio $|t_{\\mathrm{eff}, ij}| / |t_{\\mathrm{bare}, ij}|$ over nonzero bonds."""
        dress = self.weyl.hopping_dressing(self.bosons.Delta_R, self.bosons.Gamma_b)
        t_m = self.effective_hamiltonian.t_mat
        N = int(t_m.shape[0])
        off = ~jnp.eye(N, dtype=bool)
        mask = off & (jnp.abs(t_m) > 1e-14)
        count = jnp.sum(mask)
        return float(
            jnp.where(count > 0, jnp.sum(jnp.where(mask, jnp.abs(dress), 0.0)) / jnp.maximum(count, 1), 1.0)
        )


# ---------------------------------------------------------------------------
# Exact pullback, Eq. (10) V_inst / V_ret, and Eq. (9) squeezing
# ---------------------------------------------------------------------------


def effective_V_nn(
    system: ElectronPhononSystem,
    weyl: WeylLangFirsov,
) -> tuple[Array, Array, Array]:
    r"""Return `(V_total, V_inst, V_ret)` from `2607.08176` Eq. (10).

    - $\mathcal{V}^{\mathrm{inst}} = -2 g^\top \omega^{-1} g$
    - $\mathcal{V}^{\mathrm{ret}} = +2 \tilde{g}^\top \omega^{-1} \tilde{g}$ with $\tilde{g} = g - \omega W_x$
    - $V_{\mathrm{total}} = \mathcal{V}^{\mathrm{inst}} + \mathcal{V}^{\mathrm{ret}}$
    """
    g = system.g_eph
    om = system.omega
    g_tilde = g - om @ weyl.W_x
    V_inst = -2.0 * (g.T @ jnp.linalg.solve(om, g))
    V_ret = 2.0 * (g_tilde.T @ jnp.linalg.solve(om, g_tilde))
    V_inst = 0.5 * (V_inst + V_inst.T)
    V_ret = 0.5 * (V_ret + V_ret.T)
    return V_inst + V_ret, V_inst, V_ret


def _spd_inv(M: Array, min_eig: float = 1e-12) -> Array:
    """Symmetric positive-definite matrix inverse via eigendecomposition."""
    M_sym = 0.5 * (M + M.T)
    w, Q = jnp.linalg.eigh(M_sym)
    w_safe = jnp.maximum(w, min_eig)
    inv = (Q * (1.0 / w_safe)[None, :]) @ Q.T
    return 0.5 * (inv + inv.T)


def pullback_effective_hamiltonian(
    system: ElectronPhononSystem,
    W_x: Array,
    Gamma_pp: Array,
    density: Array,
    *,
    Gamma_xx: Array | None = None,
    Delta_x: Array | None = None,
) -> tuple[EffectiveHubbardHamiltonian, Array, Array, WeylLangFirsov, BosonGaussian]:
    r"""Pull back `ElectronPhononSystem` through $U_{\mathrm{WLF}}(W_x)$ and contract over Gaussian phonons.

    Uses the exact Hellmann–Feynman displacement
    $\Delta_x^* = -2 \omega^{-1} \tilde{g} \langle n \rangle_e$ ($\tilde{g} = g - \omega W_x$)
    when `Delta_x is None`, and pure covariance
    $\Gamma_b = \operatorname{block\_diag}(\Gamma_{pp}^{-1}, \Gamma_{pp})$,
    separating $\mathcal{V}^{\mathrm{inst}} = -2 g^\top \omega^{-1} g$ and
    $\mathcal{V}^{\mathrm{ret}} = +2 \tilde{g}^\top \omega^{-1} \tilde{g}$ (`2607.08176` Eq. (10)).
    """
    N_b, N = system.n_bosons, system.n_sites
    W_x_arr = jnp.asarray(W_x, dtype=jnp.float64)
    W_p_zero = jnp.zeros((N_b, N), dtype=jnp.float64)
    weyl = WeylLangFirsov(W_x_arr, W_p_zero)

    G_pp = 0.5 * (jnp.asarray(Gamma_pp, dtype=jnp.float64) + jnp.asarray(Gamma_pp, dtype=jnp.float64).T)
    G_xx = _spd_inv(G_pp) if Gamma_xx is None else 0.5 * (Gamma_xx + Gamma_xx.T)
    z_bb = jnp.zeros((N_b, N_b), dtype=jnp.float64)
    Gamma_b = jnp.block([[G_xx, z_bb], [z_bb, G_pp]])

    g = system.g_eph
    om = system.omega
    g_tilde = g - om @ W_x_arr
    n_vec = jnp.asarray(density, dtype=jnp.float64)

    # Exact Hellmann–Feynman displacement unless explicit Delta_x is provided
    Delta_x_arr = (
        -2.0 * jnp.linalg.solve(om, g_tilde @ n_vec)
        if Delta_x is None
        else jnp.asarray(Delta_x, dtype=jnp.float64)
    )
    Delta_R = jnp.concatenate([Delta_x_arr, jnp.zeros((N_b,), dtype=jnp.float64)], axis=0)
    bos = BosonGaussian(Delta_R, Gamma_b)

    # Exact V_inst & V_ret decomposition (Eq. (10))
    V_ph, V_inst, V_ret = effective_V_nn(system, weyl)
    V_nn = V_ph if system.V_bare is None else (V_ph + system.V_bare)
    V_nn = 0.5 * (V_nn + V_nn.T)

    # Linear potential h_n = g_tilde^T Delta_x
    h_n = g_tilde.T @ Delta_x_arr

    # Pure phonon energy (with bare harmonic ZPE 0.5 * tr(omega) subtracted)
    E_const = (
        0.25 * (Delta_x_arr @ om @ Delta_x_arr + jnp.sum(om * G_xx) + jnp.sum(om * G_pp))
        - 0.5 * jnp.trace(om)
    )

    # Hopping renormalization (real in equilibrium when W_p == 0 and Delta_p == 0)
    dress = jnp.real(weyl.hopping_dressing(Delta_R, Gamma_b))
    t_eff = system.t_bare * dress

    H_eff = EffectiveHubbardHamiltonian(
        t_mat=t_eff,
        U=system.U,
        h_n=h_n,
        V_nn=V_nn,
        const_shift=E_const,
        peierls_omega=None,
    )
    return H_eff, V_inst, V_ret, weyl, bos


def optimal_squeezing_gamma_pp(
    omega: Array,
    t_bare: Array,
    one_rdm: Array,
    W_x: Array,
    *,
    Gamma_pp_init: Array | None = None,
    squeezing: str = "full",
    max_fixed_point: int = 12,
    tol: float = 1e-12,
) -> tuple[Array, Array]:
    r"""Solve exact pure bosonic squeezing fixed point (`2607.08176` Eq. (9)):

    $$
    \Gamma_{pp} = \omega^{1/2}\bigl(\omega^{1/2}(\omega - \kappa)\omega^{1/2}\bigr)^{-1/2}\omega^{1/2},
    \qquad
    \Gamma_{xx} = \Gamma_{pp}^{-1},
    $$

    where $\kappa = 2 \sum_{i, j} \operatorname{Re}(t_{\mathrm{eff}, ij} \rho_{ij}) (w_i - w_j)(w_i - w_j)^\top
    = 2 W_x L_A W_x^\top$ with $A_{ij} = 2\operatorname{Re}(t_{\mathrm{eff}, ij} \rho_{ij})$
    and graph Laplacian $L_A = \operatorname{diag}(\sum_j A_{ij}) - A$.
    """
    N_b = int(omega.shape[0])
    eye = jnp.eye(N_b, dtype=jnp.float64)
    if squeezing == "none":
        return eye, eye
    if squeezing not in ("full", "diagonal"):
        raise ValueError(f"Unknown squeezing {squeezing!r}; expected 'full', 'diagonal', or 'none'.")

    om = 0.5 * (jnp.asarray(omega, dtype=jnp.float64) + jnp.asarray(omega, dtype=jnp.float64).T)
    w_om, Q_om = jnp.linalg.eigh(om)
    w_om_pos = jnp.maximum(w_om, 1e-12)
    om_half = (Q_om * jnp.sqrt(w_om_pos)[None, :]) @ Q_om.T
    om_mhalf = (Q_om * (1.0 / jnp.sqrt(w_om_pos))[None, :]) @ Q_om.T
    min_mu = 1e-10 * (jnp.min(w_om_pos) ** 2)

    W_x_arr = jnp.asarray(W_x, dtype=jnp.float64)
    t_arr = jnp.asarray(t_bare)
    rho_arr = jnp.asarray(one_rdm)
    N = int(t_arr.shape[0])
    off_mask = ~jnp.eye(N, dtype=bool)
    # Bare bond kinetic weight B_{ij} = 2 * Re(t_bare_{ij} * rho_{ij}) for i != j
    B_bare = jnp.where(off_mask, 2.0 * jnp.real(t_arr * rho_arr), 0.0)
    B_bare = 0.5 * (B_bare + B_bare.T)

    G_pp = eye if Gamma_pp_init is None else 0.5 * (Gamma_pp_init + Gamma_pp_init.T)
    G_xx = eye

    def _one_fp_step(G_cur: Array) -> tuple[Array, Array]:
        # Franck-Condon exponent: -0.5 * (w_i - w_j)^T G_cur (w_i - w_j)
        K_w = W_x_arr.T @ G_cur @ W_x_arr
        d_w = jnp.diag(K_w)
        fc = jnp.exp(K_w - 0.5 * (d_w[:, None] + d_w[None, :]))
        A = B_bare * fc  # symmetric, zero diagonal
        L_A = jnp.diag(jnp.sum(A, axis=1)) - A
        kappa = W_x_arr @ L_A @ W_x_arr.T
        # Factor check: sum_{i,j} 2 Re(t_eff_ij rho_ij) (w_i-w_j)(w_i-w_j)^T
        # = 2 * W_x (diag(sum_j A_ij) - A) W_x^T, wait: A = 2 Re(t_eff rho) already has the 2!
        # Verify: sum_{i,j} A_{ij} (w_i - w_j)(w_i - w_j)^T
        # = sum_{i,j} A_{ij} (w_i w_i^T + w_j w_j^T - w_i w_j^T - w_j w_i^T) = 2 W_x L_A W_x^T!
        kappa = 2.0 * 0.5 * (kappa + kappa.T)

        if squeezing == "diagonal":
            om_d = jnp.diag(om)
            kap_d = jnp.diag(kappa)
            denom = jnp.maximum(om_d - kap_d, 1e-10 * om_d)
            s = jnp.sqrt(om_d / denom)
            return jnp.diag(s), jnp.diag(1.0 / s)

        M = om_half @ (om - kappa) @ om_half
        M = 0.5 * (M + M.T)
        mu, U = jnp.linalg.eigh(M)
        mu_safe = jnp.maximum(mu, min_mu)
        M_mhalf = (U * (1.0 / jnp.sqrt(mu_safe))[None, :]) @ U.T
        M_half = (U * jnp.sqrt(mu_safe)[None, :]) @ U.T
        G_pp_new = om_half @ M_mhalf @ om_half
        G_xx_new = om_mhalf @ M_half @ om_mhalf
        return 0.5 * (G_pp_new + G_pp_new.T), 0.5 * (G_xx_new + G_xx_new.T)

    # Fixed-point iteration (with light damping fallback only if needed)
    for _ in range(int(max_fixed_point)):
        G_pp_next, G_xx_next = _one_fp_step(G_pp)
        diff = float(jnp.max(jnp.abs(G_pp_next - G_pp)))
        G_pp, G_xx = G_pp_next, G_xx_next
        if diff < tol:
            break
    return G_pp, G_xx


def _make_toeplitz_map(N: int) -> Array:
    """Return integer index matrix `dist[l, j] = |l - j|` for 1D symmetric `NGSMPS*`."""
    idx = np.arange(N, dtype=np.int32)
    return jnp.asarray(np.abs(idx[:, None] - idx[None, :]), dtype=jnp.int32)


def _subtract_far_field_gauge(W_x: Array, system: ElectronPhononSystem) -> Array:
    r"""Remove arbitrary row-constant gauge pedestal from $W_x$ using far-field entries.

    In a fixed total-particle-number sector, shifting $W_{x, lj} \mapsto W_{x, lj} + c_l$
    is absorbed identically by $\Delta_x^*$ leaving the full variational state, energy,
    and all physical observables strictly invariant. Removing the far-field pedestal
    ensures $V_{\mathrm{total}}(|i - j| \gg r_g) \to 0$ on finite chains.
    """
    N_b, N = W_x.shape
    if N < 4 or N_b != N:
        return W_x
    dist = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
    far_thresh = max(N // 2, 2)
    mask = dist >= far_thresh
    # Fallback to max distance per row if threshold has no entries
    row_shifts = np.zeros((N_b,), dtype=np.float64)
    W_np = np.asarray(W_x, dtype=np.float64)
    for l_idx in range(N_b):
        m = mask[l_idx]
        if np.any(m):
            row_shifts[l_idx] = float(np.mean(W_np[l_idx, m]))
        else:
            d_max = int(np.max(dist[l_idx]))
            row_shifts[l_idx] = float(np.mean(W_np[l_idx, dist[l_idx] == d_max]))
    return W_x - jnp.asarray(row_shifts, dtype=jnp.float64)[:, None]


def _loss_W_full(
    W_mat: Array,
    G_pp: Array,
    g: Array,
    om: Array,
    om_inv: Array,
    B_bare: Array,
    cov_n: Array,
) -> Array:
    K_w = W_mat.T @ G_pp @ W_mat
    d_w = jnp.diag(K_w)
    fc = jnp.exp(K_w - 0.5 * (d_w[:, None] + d_w[None, :]))
    e_kin = jnp.sum(B_bare * fc)
    g_tilde = g - om @ W_mat
    e_ret = jnp.sum((om_inv @ g_tilde) * (g_tilde @ cov_n))
    return jnp.real(e_kin + e_ret)


@partial(jax.jit, static_argnums=(7, 8))
def _opt_W_full_jit(
    W0: Array,
    G_pp: Array,
    g: Array,
    om: Array,
    om_inv: Array,
    B_bare: Array,
    cov_n: Array,
    lbfgs_steps: int,
    lbfgs_gtol: float,
) -> Array:
    sol = _lbfgs(
        _loss_W_full, W0, G_pp, g, om, om_inv, B_bare, cov_n,
        gtol=lbfgs_gtol, max_steps=lbfgs_steps,
    )
    return sol.x


def _loss_W_toeplitz(
    w_vec: Array,
    dist_map: Array,
    G_pp: Array,
    g: Array,
    om: Array,
    om_inv: Array,
    B_bare: Array,
    cov_n: Array,
) -> Array:
    return _loss_W_full(w_vec[dist_map], G_pp, g, om, om_inv, B_bare, cov_n)


@partial(jax.jit, static_argnums=(8, 9))
def _opt_W_toeplitz_jit(
    w0: Array,
    dist_map: Array,
    G_pp: Array,
    g: Array,
    om: Array,
    om_inv: Array,
    B_bare: Array,
    cov_n: Array,
    lbfgs_steps: int,
    lbfgs_gtol: float,
) -> Array:
    sol = _lbfgs(
        _loss_W_toeplitz, w0, dist_map, G_pp, g, om, om_inv, B_bare, cov_n,
        gtol=lbfgs_gtol, max_steps=lbfgs_steps,
    )
    return sol.x


def _optimize_polaron_frame(
    system: ElectronPhononSystem,
    one_rdm: Array,
    density: Array,
    density_density: Array,
    W_x_init: Array,
    Gamma_pp_init: Array,
    *,
    squeezing: str = "full",
    translation_invariant: bool = False,
    gauge: str = "zero_mode",
    lbfgs_steps: int = 80,
    lbfgs_gtol: float = 1e-11,
    inner_rounds: int = 5,
) -> tuple[Array, Array, Array]:
    r"""Minimize variational energy over `(W_x, Gamma_pp)` at fixed electronic moments via `lbfgs` + Eq. (9)."""
    N_b, N = system.n_bosons, system.n_sites
    g = system.g_eph
    om = system.omega
    W_lf = jnp.linalg.solve(om, g)
    lf_row_mean = jnp.mean(W_lf, axis=1, keepdims=True)

    n_vec = jnp.asarray(density, dtype=jnp.float64)
    nn_mat = jnp.asarray(density_density, dtype=jnp.float64)
    cov_n = 0.5 * ((nn_mat - jnp.outer(n_vec, n_vec)) + (nn_mat - jnp.outer(n_vec, n_vec)).T)
    rho_arr = jnp.asarray(one_rdm)
    t_arr = jnp.asarray(system.t_bare)
    off_mask = ~jnp.eye(N, dtype=bool)
    B_bare = jnp.where(off_mask, jnp.real(t_arr * rho_arr), 0.0)

    dist_map = _make_toeplitz_map(N) if (translation_invariant and N_b == N) else None
    om_inv = _spd_inv(om)

    W_cur = jnp.asarray(W_x_init, dtype=jnp.float64)
    if dist_map is not None:
        W_np = np.asarray(W_cur, dtype=np.float64)
        p_cur_np = np.zeros((N,), dtype=np.float64)
        for r in range(N):
            vals = np.diagonal(W_np, offset=r)
            p_cur_np[r] = float(np.mean(vals)) if vals.size > 0 else 0.0
        param_cur = jnp.asarray(p_cur_np, dtype=jnp.float64)
        W_cur = param_cur[dist_map]
    else:
        param_cur = W_cur

    G_pp_cur = jnp.asarray(Gamma_pp_init, dtype=jnp.float64)
    G_xx_cur = _spd_inv(G_pp_cur)

    for _ in range(int(inner_rounds)):
        if dist_map is not None:
            param_next = _opt_W_toeplitz_jit(
                param_cur, dist_map, G_pp_cur, g, om, om_inv, B_bare, cov_n,
                int(lbfgs_steps), float(lbfgs_gtol),
            )
            W_next = param_next[dist_map]
        else:
            param_next = _opt_W_full_jit(
                param_cur, G_pp_cur, g, om, om_inv, B_bare, cov_n,
                int(lbfgs_steps), float(lbfgs_gtol),
            )
            W_next = param_next

        if gauge == "zero_mode" and dist_map is None:
            W_next = W_next - jnp.mean(W_next, axis=1, keepdims=True) + lf_row_mean
            param_next = W_next
        elif gauge == "zero_far_field":
            if dist_map is not None:
                param_next = param_next - param_next[-1]
                W_next = param_next[dist_map]
            else:
                W_next = _subtract_far_field_gauge(W_next, system)
                param_next = W_next
        G_pp_next, G_xx_next = optimal_squeezing_gamma_pp(
            om, t_arr, rho_arr, W_next, Gamma_pp_init=G_pp_cur, squeezing=squeezing
        )
        dW = float(jnp.max(jnp.abs(W_next - W_cur)))
        dG = float(jnp.max(jnp.abs(G_pp_next - G_pp_cur)))
        param_cur, W_cur, G_pp_cur, G_xx_cur = param_next, W_next, G_pp_next, G_xx_next
        if dW < max(1e-10, 10.0 * lbfgs_gtol) and dG < max(1e-10, 10.0 * lbfgs_gtol):
            break

    return W_cur, G_pp_cur, G_xx_cur


# ---------------------------------------------------------------------------
# Natural-gradient McLachlan phonon flow (arXiv:2607.08176 App. A.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NaturalGradientPhononResult:
    r"""Result container for `natural_gradient_phonon_step` and `optimize_phonons_natural_gradient`."""

    Delta_x: Array
    Gamma_pp: Array
    Gamma_xx: Array
    W_x: Array
    energy: float
    grad_norm: float
    min_softening_eig: float
    kappa: Array
    dtau_used: float
    n_steps: int
    history: tuple[float, ...]
    converged: bool


def _expand_system_for_cols(
    system: ElectronPhononSystem, n_cols: int
) -> tuple[Array, Array]:
    """Return `(t_mat, g_mat)` matching `n_cols` (`N` spin-summed or `2*N` spin-resolved)."""
    N = system.n_sites
    if n_cols == N:
        return jnp.asarray(system.t_bare), jnp.asarray(system.g_eph, dtype=jnp.float64)
    if n_cols == 2 * N:
        t = jnp.asarray(system.t_bare)
        z = jnp.zeros_like(t)
        t_2 = jnp.block([[t, z], [z, t]])
        g = jnp.asarray(system.g_eph, dtype=jnp.float64)
        g_2 = jnp.concatenate([g, g], axis=1)
        return t_2, g_2
    raise ValueError(f"Expected W_x column count {N} or {2 * N}, got {n_cols}.")


def phonon_softening_matrix(
    t_bare: Array,
    one_rdm: Array,
    W_x: Array,
    Gamma_pp: Array,
) -> Array:
    r"""Compute exact phonon softening matrix (`2607.08176` Eq. (10) / (A16)):

    $$
    \kappa_{ll'}
    = 2 \sum_{i, j, \sigma}
      \Lambda_{l, ij\sigma}\, \Lambda_{l', ij\sigma}\,
      \tilde{t}_{ij\sigma}\, \operatorname{Re}\langle c_{i\sigma}^\dagger c_{j\sigma}\rangle,
    $$

    where $\Lambda_{l, ij\sigma} = \tilde{\lambda}_{li\sigma} - \tilde{\lambda}_{lj\sigma}$
    and $\tilde{t}_{ij\sigma} = t_{ij} \exp(-\frac{1}{2} \Lambda_{ij\sigma}^\top \Gamma_{pp} \Lambda_{ij\sigma})$.
    Accepts either spin-summed `(N, N)` or spin-resolved `(2*N, 2*N)` electronic 1-RDMs.
    """
    W_arr = jnp.asarray(W_x, dtype=jnp.float64)
    G_pp = 0.5 * (jnp.asarray(Gamma_pp, dtype=jnp.float64) + jnp.asarray(Gamma_pp, dtype=jnp.float64).T)
    rho_arr = jnp.asarray(one_rdm)
    t_arr = jnp.asarray(t_bare)
    M = int(W_arr.shape[1])
    if t_arr.shape[0] * 2 == M:
        z = jnp.zeros_like(t_arr)
        t_arr = jnp.block([[t_arr, z], [z, t_arr]])
    if rho_arr.shape != (M, M) or t_arr.shape != (M, M):
        raise ValueError(
            f"Shape mismatch: W_x={W_arr.shape}, t_bare={t_arr.shape}, one_rdm={rho_arr.shape}."
        )

    K_w = W_arr.T @ G_pp @ W_arr
    d_w = jnp.diag(K_w)
    fc = jnp.exp(K_w - 0.5 * (d_w[:, None] + d_w[None, :]))
    off_mask = ~jnp.eye(M, dtype=bool)
    M_eff = jnp.where(off_mask, jnp.real(t_arr * rho_arr) * fc, 0.0)
    M_eff = 0.5 * (M_eff + M_eff.T)
    L_M = jnp.diag(jnp.sum(M_eff, axis=1)) - M_eff
    # sum_{i,j} M_{ij} (w_i - w_j)(w_i - w_j)^T = 2 W L_M W^T => kappa = 4 W L_M W^T
    kappa = 4.0 * (W_arr @ L_M @ W_arr.T)
    return 0.5 * (kappa + kappa.T)


def _phonon_variational_energy_np(
    Delta_x: np.ndarray,
    G_pp: np.ndarray,
    G_xx: np.ndarray,
    W_x: np.ndarray,
    om: np.ndarray,
    g_use: np.ndarray,
    B_bare: np.ndarray,
    n_vec: np.ndarray,
    nn_mat: np.ndarray,
) -> float:
    """Exact phonon-dependent variational energy $E_{\\mathrm{var}}(\\Delta_x, \\Gamma_{pp}, W_x)$ in float64."""
    e_ph = (
        0.25 * (float(Delta_x @ om @ Delta_x) + float(np.sum(om * G_xx)) + float(np.sum(om * G_pp)))
        - 0.5 * float(np.trace(om))
    )
    K_w = W_x.T @ G_pp @ W_x
    d_w = np.diag(K_w)
    fc = np.exp(K_w - 0.5 * (d_w[:, None] + d_w[None, :]))
    e_kin = float(np.sum(B_bare * fc))
    g_tilde = g_use - om @ W_x
    e_lin = float(Delta_x @ (g_tilde @ n_vec))
    V = 2.0 * (W_x.T @ om @ W_x) - 2.0 * (g_use.T @ W_x) - 2.0 * (W_x.T @ g_use)
    e_v = 0.5 * float(np.sum(V * nn_mat))
    return e_ph + e_kin + e_lin + e_v


def _retract_spd_squeezing_np(
    G_pp: np.ndarray,
    G_half: np.ndarray,
    G_mhalf: np.ndarray,
    dG_pp: np.ndarray,
    alpha: float,
    squeezing: str,
) -> tuple[np.ndarray, np.ndarray]:
    """SPD-preserving geodesic retraction of $\\Gamma_{pp}$ along tangent $\\dot{\\Gamma}_{pp}$."""
    N_b = int(G_pp.shape[0])
    if squeezing == "none":
        eye = np.eye(N_b, dtype=np.float64)
        return eye, eye
    if squeezing == "diagonal":
        g_d = np.maximum(np.diag(G_pp), 1e-12)
        dg_d = np.diag(dG_pp)
        step = np.clip(float(alpha) * (dg_d / g_d), -20.0, 20.0)
        gp_new = g_d * np.exp(step)
        return np.diag(gp_new), np.diag(1.0 / gp_new)

    X = G_mhalf @ dG_pp @ G_mhalf
    X = 0.5 * (X + X.T)
    evals, U = np.linalg.eigh(X)
    arg = np.clip(float(alpha) * evals, -20.0, 20.0)
    exp_p = (U * np.exp(arg)[None, :]) @ U.T
    exp_m = (U * np.exp(-arg)[None, :]) @ U.T
    G_pp_new = G_half @ exp_p @ G_half
    G_xx_new = G_mhalf @ exp_m @ G_mhalf
    return 0.5 * (G_pp_new + G_pp_new.T), 0.5 * (G_xx_new + G_xx_new.T)


def _kappa_np(
    B_bare: np.ndarray,
    W_x: np.ndarray,
    G_pp: np.ndarray,
) -> np.ndarray:
    K_w = W_x.T @ G_pp @ W_x
    d_w = np.diag(K_w)
    fc = np.exp(K_w - 0.5 * (d_w[:, None] + d_w[None, :]))
    M_eff = B_bare * fc
    L_M = np.diag(np.sum(M_eff, axis=1)) - M_eff
    kappa = 4.0 * (W_x @ L_M @ W_x.T)
    return 0.5 * (kappa + kappa.T)


def natural_gradient_phonon_step(
    system: ElectronPhononSystem,
    Delta_x: Array,
    Gamma_pp: Array,
    W_x: Array,
    one_rdm: Array,
    density: Array,
    density_density: Array,
    *,
    dtau: float = 0.5,
    reg: float = 1e-8,
    squeezing: str = "full",
    translation_invariant: bool = False,
    line_search: bool = True,
    armijo_c: float = 1e-4,
    max_backtrack: int = 20,
) -> NaturalGradientPhononResult:
    r"""Perform one non-Kähler McLachlan natural-gradient imaginary-time phonon step (`2607.08176` App. A.2).

    Evaluates the exact tangent-space imaginary-time flow Eqs. (A14)–(A16):

    - $\partial_\tau \tilde{\lambda} = (\tilde{\lambda} L_M + \Gamma_{pp}^{-1} \tilde{g} \mathcal{C})(\mathcal{C}_+ + \epsilon I)^{-1}$
      (exact $\mathcal{C}^{-1}$ flow on the active density-fluctuation manifold with zero
      bias in the fixed-particle-number nullspace $\sum_i \delta n_{i\sigma} = 0$),
    - $\partial_\tau \Delta_x = 2 (\partial_\tau \tilde{\lambda}) \langle n \rangle_e - \Gamma_{pp}^{-1} (\omega \Delta_x + 2 \tilde{g} \langle n \rangle_e)$,
    - $\partial_\tau \Gamma_{pp} = \omega - \Gamma_{pp}(\omega - \kappa)\Gamma_{pp}$
      with $\kappa_{ll'} = 2 \sum_{ij\sigma} \Lambda_{l,ij\sigma}\Lambda_{l',ij\sigma} \tilde{t}_{ij\sigma} \operatorname{Re}\langle c_{i\sigma}^\dagger c_{j\sigma}\rangle$,

    and retracts $\Gamma_{pp}$ along the SPD cone with optional Armijo backtracking
    line search guaranteeing strict variational energy decrease at every step.
    """
    if squeezing not in ("full", "diagonal", "none"):
        raise ValueError(f"Unknown squeezing {squeezing!r}; expected 'full', 'diagonal', or 'none'.")

    W_cur = np.asarray(W_x, dtype=np.float64)
    N_b, M = int(W_cur.shape[0]), int(W_cur.shape[1])
    if N_b != system.n_bosons:
        raise ValueError(f"W_x has {N_b} boson rows, expected {system.n_bosons}.")

    om = np.asarray(system.omega, dtype=np.float64)
    om = 0.5 * (om + om.T)
    t_use_j, g_use_j = _expand_system_for_cols(system, M)
    t_use = np.asarray(t_use_j)
    g_use = np.asarray(g_use_j, dtype=np.float64)

    Dx_cur = np.asarray(Delta_x, dtype=np.float64).reshape(N_b)
    G_pp_in = np.asarray(Gamma_pp, dtype=np.float64)
    G_pp_in = 0.5 * (G_pp_in + G_pp_in.T)
    w_g, Q_g = np.linalg.eigh(G_pp_in)
    w_g_pos = np.maximum(w_g, 1e-12)
    G_pp_cur = (Q_g * w_g_pos[None, :]) @ Q_g.T
    G_pp_cur = 0.5 * (G_pp_cur + G_pp_cur.T)
    G_xx_cur = (Q_g * (1.0 / w_g_pos)[None, :]) @ Q_g.T
    G_xx_cur = 0.5 * (G_xx_cur + G_xx_cur.T)
    G_half = (Q_g * np.sqrt(w_g_pos)[None, :]) @ Q_g.T
    G_mhalf = (Q_g * (1.0 / np.sqrt(w_g_pos))[None, :]) @ Q_g.T

    rho_arr = np.asarray(one_rdm)
    n_vec = np.asarray(density, dtype=np.float64).reshape(M)
    nn_mat = np.asarray(density_density, dtype=np.float64)
    nn_mat = 0.5 * (nn_mat + nn_mat.T)
    cov_raw = nn_mat - np.outer(n_vec, n_vec)
    cov_n = 0.5 * (cov_raw + cov_raw.T)

    off_mask = ~np.eye(M, dtype=bool)
    B_bare = np.where(off_mask, np.real(t_use * rho_arr), 0.0)
    B_bare = 0.5 * (B_bare + B_bare.T)

    # Current energy, Franck–Condon factors, and softening matrix kappa
    K_w = W_cur.T @ G_pp_cur @ W_cur
    d_w = np.diag(K_w)
    fc = np.exp(K_w - 0.5 * (d_w[:, None] + d_w[None, :]))
    M_eff = B_bare * fc
    L_M = np.diag(np.sum(M_eff, axis=1)) - M_eff
    kappa = 4.0 * (W_cur @ L_M @ W_cur.T)
    kappa = 0.5 * (kappa + kappa.T)
    om_minus_k = 0.5 * ((om - kappa) + (om - kappa).T)
    min_soft_eig = float(np.linalg.eigvalsh(om_minus_k)[0])

    g_tilde = g_use - om @ W_cur
    e_cur = _phonon_variational_energy_np(
        Dx_cur, G_pp_cur, G_xx_cur, W_cur, om, g_use, B_bare, n_vec, nn_mat
    )

    # Regularized SPD density-covariance metric (C_+ + reg * I)^{-1}
    c_evals, c_evecs = np.linalg.eigh(cov_n)
    c_pos = np.maximum(c_evals, 0.0) + float(reg)
    C_reg_inv = (c_evecs * (1.0 / c_pos)[None, :]) @ c_evecs.T
    C_reg_inv = 0.5 * (C_reg_inv + C_reg_inv.T)

    # Horizontal-lifted gradient F_W = dE/dW + 2 (dE/dDelta_x) <n>^T = -2 G_pp W L_M - 2 g_tilde C
    F_W = -2.0 * (G_pp_cur @ W_cur @ L_M) - 2.0 * (g_tilde @ cov_n)

    if translation_invariant and N_b == M:
        # Exact projected natural gradient on the 1D symmetric Toeplitz subspace W[l,j] = w[|l-j|]
        dist_np = np.abs(np.arange(M)[:, None] - np.arange(M)[None, :])
        C_reg = (c_evecs * c_pos[None, :]) @ c_evecs.T
        T_all = np.stack([(dist_np == r).astype(np.float64) for r in range(M)], axis=0)
        g_toep = np.einsum("rij,ij->r", T_all, F_W)
        GT = np.einsum("ab,rbc->rac", G_pp_cur, T_all)
        TC = np.einsum("sij,jk->sik", T_all, C_reg)
        M_toep = 2.0 * np.einsum("rik,sik->rs", GT, TC)
        M_toep = 0.5 * (M_toep + M_toep.T) + 1e-14 * np.eye(M, dtype=np.float64)
        dw_toep = -np.linalg.solve(M_toep, g_toep)
        dW = dw_toep[dist_np]
    else:
        # Exact Eq. (A16): dW = -0.5 G_pp^{-1} F_W (C_+ + reg I)^{-1}
        #                     = (W L_M + G_pp^{-1} g_tilde C) (C_+ + reg I)^{-1}
        dW = -0.5 * (G_xx_cur @ F_W @ C_reg_inv)

    # Exact Eq. (A14): dDelta_x = 2 dW <n> - G_pp^{-1} (om Delta_x + 2 g_tilde <n>)
    g_Dx = 0.5 * (om @ Dx_cur + 2.0 * (g_tilde @ n_vec))
    dDx_perp = -2.0 * (G_xx_cur @ g_Dx)
    dDx = 2.0 * (dW @ n_vec) + dDx_perp

    # Exact Eq. (A15): dGamma_pp = om - G_pp (om - kappa) G_pp
    dG_raw = om - G_pp_cur @ om_minus_k @ G_pp_cur
    dG_raw = 0.5 * (dG_raw + dG_raw.T)
    if squeezing == "full":
        dG_pp = dG_raw
    elif squeezing == "diagonal":
        dG_pp = np.diag(np.diag(dG_raw))
    else:
        dG_pp = np.zeros_like(G_pp_cur)

    # Exact directional derivative dE/dtau <= 0 at tau = 0
    g_G = 0.25 * (om_minus_k - G_xx_cur @ om @ G_xx_cur)
    slope = float(np.sum(F_W * dW) + np.dot(g_Dx, dDx_perp) + np.sum(g_G * dG_pp))
    nat_grad_norm = math.sqrt(max(0.0, -slope))

    # Trial step with Armijo backtracking guaranteeing strict variational energy descent
    alpha = float(dtau)
    accepted = False
    Dx_new, G_pp_new, G_xx_new, W_new, e_new = Dx_cur, G_pp_cur, G_xx_cur, W_cur, e_cur

    if not line_search:
        G_pp_new, G_xx_new = _retract_spd_squeezing_np(
            G_pp_cur, G_half, G_mhalf, dG_pp, alpha, squeezing
        )
        W_new = W_cur + alpha * dW
        Dx_new = Dx_cur + alpha * dDx
        e_new = _phonon_variational_energy_np(
            Dx_new, G_pp_new, G_xx_new, W_new, om, g_use, B_bare, n_vec, nn_mat
        )
        accepted = True
    elif slope < 0.0:
        for _ in range(int(max_backtrack) + 1):
            G_pp_try, G_xx_try = _retract_spd_squeezing_np(
                G_pp_cur, G_half, G_mhalf, dG_pp, alpha, squeezing
            )
            W_try = W_cur + alpha * dW
            Dx_try = Dx_cur + alpha * dDx
            e_try = _phonon_variational_energy_np(
                Dx_try, G_pp_try, G_xx_try, W_try, om, g_use, B_bare, n_vec, nn_mat
            )
            if (
                math.isfinite(e_try)
                and e_try < e_cur
                and e_try <= e_cur + float(armijo_c) * alpha * slope
            ):
                Dx_new, G_pp_new, G_xx_new, W_new, e_new = (
                    Dx_try,
                    G_pp_try,
                    G_xx_try,
                    W_try,
                    e_try,
                )
                accepted = True
                break
            alpha *= 0.5

    dtau_used = alpha if accepted else 0.0
    if accepted:
        kappa_new = _kappa_np(B_bare, W_new, G_pp_new)
        min_soft_new = float(
            np.linalg.eigvalsh(0.5 * ((om - kappa_new) + (om - kappa_new).T))[0]
        )
    else:
        kappa_new = kappa
        min_soft_new = min_soft_eig

    return NaturalGradientPhononResult(
        Delta_x=jnp.asarray(Dx_new, dtype=jnp.float64),
        Gamma_pp=jnp.asarray(G_pp_new, dtype=jnp.float64),
        Gamma_xx=jnp.asarray(G_xx_new, dtype=jnp.float64),
        W_x=jnp.asarray(W_new, dtype=jnp.float64),
        energy=e_new,
        grad_norm=nat_grad_norm,
        min_softening_eig=min_soft_new,
        kappa=jnp.asarray(kappa_new, dtype=jnp.float64),
        dtau_used=dtau_used,
        n_steps=1,
        history=(e_cur, e_new),
        converged=(nat_grad_norm < 1e-10),
    )


def optimize_phonons_natural_gradient(
    system: ElectronPhononSystem,
    one_rdm: Array,
    density: Array,
    density_density: Array,
    *,
    W_x_init: Array | None = None,
    Gamma_pp_init: Array | None = None,
    Delta_x_init: Array | None = None,
    max_steps: int = 200,
    dtau: float = 0.5,
    max_dtau: float = 4.0,
    tol: float = 1e-10,
    reg: float = 1e-8,
    squeezing: str = "full",
    translation_invariant: bool = False,
    gauge: str = "zero_far_field",
    armijo_c: float = 1e-4,
    max_backtrack: int = 20,
) -> NaturalGradientPhononResult:
    r"""Minimize phonon energy jointly over $(\Delta_x, \Gamma_{pp}, W_x)$ via natural-gradient flow (`2607.08176` App. A.2).

    Runs adaptive Armijo-backtracked steps of `natural_gradient_phonon_step`,
    guaranteeing monotonic variational energy descent at every iteration.
    """
    N_b, N = system.n_bosons, system.n_sites
    om = 0.5 * (system.omega + system.omega.T)
    W_lf = jnp.linalg.solve(om, system.g_eph)
    lf_row_mean = jnp.mean(W_lf, axis=1, keepdims=True)
    eye_b = jnp.eye(N_b, dtype=jnp.float64)

    n_vec = jnp.asarray(density, dtype=jnp.float64)
    M = int(n_vec.shape[0])
    t_use, g_use = _expand_system_for_cols(system, M)

    if W_x_init is None:
        W_cur = 0.25 * jnp.linalg.solve(om, g_use)
    else:
        W_cur = jnp.asarray(W_x_init, dtype=jnp.float64)

    if translation_invariant and N_b == M:
        dist_map = _make_toeplitz_map(M)
        W_np = np.asarray(W_cur, dtype=np.float64)
        p_np = np.array(
            [float(np.mean(np.diagonal(W_np, offset=r))) for r in range(M)],
            dtype=np.float64,
        )
        W_cur = jnp.asarray(p_np, dtype=jnp.float64)[dist_map]

    G_pp_cur = eye_b if Gamma_pp_init is None else jnp.asarray(Gamma_pp_init, dtype=jnp.float64)
    if squeezing == "none":
        G_pp_cur = eye_b
    elif squeezing == "diagonal":
        G_pp_cur = jnp.diag(jnp.maximum(jnp.diag(G_pp_cur), 1e-12))

    if Delta_x_init is None:
        Dx_cur = -2.0 * jnp.linalg.solve(om, (g_use - om @ W_cur) @ n_vec)
    else:
        Dx_cur = jnp.asarray(Delta_x_init, dtype=jnp.float64).reshape(N_b)

    history: list[float] = []
    dtau_cur = float(dtau)
    last_res: NaturalGradientPhononResult | None = None
    converged = False

    for step_idx in range(int(max_steps)):
        res = natural_gradient_phonon_step(
            system,
            Dx_cur,
            G_pp_cur,
            W_cur,
            one_rdm,
            n_vec,
            density_density,
            dtau=dtau_cur,
            reg=reg,
            squeezing=squeezing,
            translation_invariant=translation_invariant,
            line_search=True,
            armijo_c=armijo_c,
            max_backtrack=max_backtrack,
        )
        if step_idx == 0:
            history.append(res.history[0])
        if res.dtau_used == 0.0 or res.energy >= history[-1]:
            # At numerical precision floor where further strict decrease is impossible
            last_res = res if last_res is None else last_res
            converged = res.grad_norm < max(1e-6, 1e3 * float(tol))
            break
        history.append(res.energy)
        Dx_cur, G_pp_cur, W_cur = res.Delta_x, res.Gamma_pp, res.W_x
        last_res = res

        if res.grad_norm < float(tol):
            converged = True
            break

        # Adaptive step-size schedule: grow smoothly when full trial step accepted
        if res.dtau_used >= 0.99 * dtau_cur:
            dtau_cur = min(float(max_dtau), 1.4 * dtau_cur)
        else:
            dtau_cur = max(1e-6, res.dtau_used)

    assert last_res is not None
    G_xx_cur = last_res.Gamma_xx

    # Apply gauge fixing while shifting Delta_x identically so <x> = Delta_x + 2 W_x <n> and E are invariant!
    if M == N:
        W_gauged = W_cur
        if gauge == "zero_mode" and not (translation_invariant and N_b == N):
            W_gauged = W_cur - jnp.mean(W_cur, axis=1, keepdims=True) + lf_row_mean
        elif gauge == "zero_far_field":
            if translation_invariant and N_b == N:
                W_gauged = W_cur - W_cur[0, -1]
            else:
                W_gauged = _subtract_far_field_gauge(W_cur, system)
        dW_gauge = W_gauged - W_cur
        Dx_cur = Dx_cur + 2.0 * (dW_gauge @ n_vec)
        W_cur = W_gauged

    kappa_fin = phonon_softening_matrix(t_use, one_rdm, W_cur, G_pp_cur)
    min_soft_fin = float(
        jnp.linalg.eigvalsh(0.5 * ((om - kappa_fin) + (om - kappa_fin).T))[0]
    )
    return NaturalGradientPhononResult(
        Delta_x=Dx_cur,
        Gamma_pp=G_pp_cur,
        Gamma_xx=G_xx_cur,
        W_x=W_cur,
        energy=last_res.energy,
        grad_norm=last_res.grad_norm,
        min_softening_eig=min_soft_fin,
        kappa=kappa_fin,
        dtau_used=last_res.dtau_used,
        n_steps=len(history) - 1,
        history=tuple(history),
        converged=converged,
    )


# ---------------------------------------------------------------------------
# Dressed physical observables (arXiv:2607.08176 Eqs. (12a)-(12d) & App. A.3)
# ---------------------------------------------------------------------------


def dressed_one_rdm(
    weyl: WeylLangFirsov,
    bosons: BosonGaussian,
    one_rdm_bare: Array,
) -> Array:
    r"""Return polaron-dressed physical 1-RDM $\langle \Psi | c_{i\sigma}^\dagger c_{j\sigma} | \Psi \rangle$ (`2607.08176` Eq. (B13))."""
    return weyl.hopping_dressing(bosons.Delta_R, bosons.Gamma_b) * jnp.asarray(one_rdm_bare)


def dressed_pair_correlations(
    weyl: WeylLangFirsov,
    bosons: BosonGaussian,
    pairs_bare: PairCorrelations,
    *,
    bonds: Sequence[tuple[int, int]] | Array | None = None,
) -> PairCorrelations:
    r"""Return polaron-dressed $s$-wave and singlet-bond pairing correlations (`2607.08176` Eq. (B14))."""
    W_q = jnp.concatenate([weyl.W_p, -weyl.W_x], axis=0)  # (2 N_b, N)
    Gamma_b = bosons.Gamma_b
    Delta_R = bosons.Delta_R

    # 1. Onsite s-wave: pair charge 2 -> q_s = 2 * W_q
    W_s = 2.0 * W_q
    K_s = W_s.T @ Gamma_b @ W_s
    ph_s = Delta_R @ W_s
    a_s = -0.5 * jnp.diag(K_s) + 1j * ph_s
    dress_s = jnp.exp(K_s + a_s[:, None] + a_s.conj()[None, :])
    P_s_dressed = dress_s * jnp.asarray(pairs_bare.P_s_ij)

    # 2. Singlet bond pairing: bond alpha = (i, j) has q_alpha = W_q[:, i] + W_q[:, j]
    if bonds is None or pairs_bare.P_bond.size == 0:
        return PairCorrelations(P_s_ij=P_s_dressed, P_bond=pairs_bare.P_bond)

    bonds_arr = np.asarray(bonds, dtype=np.int32).reshape(-1, 2)
    i_idx = jnp.asarray(bonds_arr[:, 0], dtype=jnp.int32)
    j_idx = jnp.asarray(bonds_arr[:, 1], dtype=jnp.int32)
    W_bond = W_q[:, i_idx] + W_q[:, j_idx]  # (2 N_b, M_bonds)
    K_b = W_bond.T @ Gamma_b @ W_bond
    ph_b = Delta_R @ W_bond
    a_b = -0.5 * jnp.diag(K_b) + 1j * ph_b
    dress_b = jnp.exp(K_b + a_b[:, None] + a_b.conj()[None, :])
    P_bond_dressed = dress_b * jnp.asarray(pairs_bare.P_bond)
    return PairCorrelations(P_s_ij=P_s_dressed, P_bond=P_bond_dressed)


def _canonical_bond(u: int, v: int) -> tuple[int, int]:
    """Canonical undirected bond key (singlet pair $b_{u,v} = b_{v,u}$ is symmetric)."""
    a, b = int(u), int(v)
    return (a, b) if a <= b else (b, a)


def cooper_channel_bonds(
    channel: str,
    *,
    n_sites: int | None = None,
    shape: tuple[int, int] | None = None,
    pbc_x: bool = False,
    pbc_y: bool = True,
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...], Array]:
    r"""Build reference sites, unique singlet bonds, and form-factor matrix for Cooper pairing channels (`2607.08176` Eqs. (11)–(12d)).

    Supported `channel` names:

    - `'s'`: onsite $s$-wave $P_{\mathrm{s}, i} = b_{i, i}$ (Eq. (12a)),
    - `'s*'` (`'s_star'`, `'extended_s'`): 1D $b_{i, i+1}$ (Eq. (11)) or 2D $b_{\mathbf{i}, \mathbf{i}+\hat{y}} + b_{\mathbf{i}, \mathbf{i}+\hat{x}}$ (Eq. (12c)),
    - `'d_x2y2'` (`'d_x2-y2'`): 2D $b_{\mathbf{i}, \mathbf{i}+\hat{y}} - b_{\mathbf{i}, \mathbf{i}+\hat{x}}$ (Eq. (12d)),
    - `'d_plaquette'` (`'d_square'`, `'d_box'`): 2D cylinder $b_{\mathbf{i}, \mathbf{i}+\hat{y}} - b_{\mathbf{i}+\hat{y}, \mathbf{i}+2\hat{y}}$ (Eq. (12b)).

    Returns `(ref_sites, unique_bonds, form_matrix)` where
    $P_{\mathrm{channel}, r} = \sum_a M_{r, a} b_{\mathrm{bond}_a}$.
    """
    ch = channel.lower().strip()
    if shape is not None:
        Lx, Ly = int(shape[0]), int(shape[1])
        N = Lx * Ly
    elif n_sites is not None:
        N = int(n_sites)
        Lx, Ly = N, 1
    else:
        raise ValueError("Provide either `n_sites` or 2D `shape=(Lx, Ly)`.")

    if ch == "s":
        ref_sites = tuple(range(N))
        bonds = tuple((i, i) for i in range(N))
        return ref_sites, bonds, jnp.eye(N, dtype=jnp.float64)

    bond_to_idx: dict[tuple[int, int], int] = {}
    unique_bonds: list[tuple[int, int]] = []
    ref_list: list[int] = []
    rows: list[list[tuple[int, float]]] = []

    def _reg_bond(u: int, v: int) -> int:
        key = _canonical_bond(u, v)
        if key not in bond_to_idx:
            bond_to_idx[key] = len(unique_bonds)
            unique_bonds.append(key)
        return bond_to_idx[key]

    if ch in ("s*", "s_star", "extended_s"):
        if shape is None:
            limit = N if pbc_x and N > 2 else N - 1
            for i in range(limit):
                j = (i + 1) % N
                idx = _reg_bond(i, j)
                ref_list.append(i)
                rows.append([(idx, 1.0)])
        else:
            for x in range(Lx):
                for y in range(Ly):
                    has_x = (x + 1 < Lx) or (pbc_x and Lx > 1)
                    has_y = (y + 1 < Ly) or (pbc_y and Ly > 1)
                    if not (has_x and has_y):
                        continue
                    i = x * Ly + y
                    ix = ((x + 1) % Lx) * Ly + y
                    iy = x * Ly + ((y + 1) % Ly)
                    ref_list.append(i)
                    rows.append([(_reg_bond(i, iy), 1.0), (_reg_bond(i, ix), 1.0)])
    elif ch in ("d_x2y2", "d_x2-y2"):
        if shape is None:
            raise ValueError("channel='d_x2y2' requires 2D `shape=(Lx, Ly)`.")
        for x in range(Lx):
            for y in range(Ly):
                has_x = (x + 1 < Lx) or (pbc_x and Lx > 1)
                has_y = (y + 1 < Ly) or (pbc_y and Ly > 1)
                if not (has_x and has_y):
                    continue
                i = x * Ly + y
                ix = ((x + 1) % Lx) * Ly + y
                iy = x * Ly + ((y + 1) % Ly)
                ref_list.append(i)
                rows.append([(_reg_bond(i, iy), 1.0), (_reg_bond(i, ix), -1.0)])
    elif ch in ("d_plaquette", "d_square", "d_box", "d_rung"):
        if shape is None:
            raise ValueError("channel='d_plaquette' requires 2D `shape=(Lx, Ly)`.")
        if Ly < 3:
            raise ValueError(f"channel='d_plaquette' requires Ly >= 3, got shape={shape}.")
        for x in range(Lx):
            for y in range(Ly):
                if not pbc_y and y + 2 >= Ly:
                    continue
                i0 = x * Ly + y
                i1 = x * Ly + ((y + 1) % Ly)
                i2 = x * Ly + ((y + 2) % Ly)
                ref_list.append(i0)
                rows.append([(_reg_bond(i0, i1), 1.0), (_reg_bond(i1, i2), -1.0)])
    else:
        raise ValueError(
            f"Unknown Cooper channel {channel!r}; expected 's', 's*', 'd_x2y2', or 'd_plaquette'."
        )

    M_np = np.zeros((len(ref_list), len(unique_bonds)), dtype=np.float64)
    for r, entries in enumerate(rows):
        for col, weight in entries:
            M_np[r, col] += weight
    return tuple(ref_list), tuple(unique_bonds), jnp.asarray(M_np, dtype=jnp.float64)


def dressed_cooper_pair_correlations(
    weyl_or_W_x: WeylLangFirsov | Array,
    bosons_or_Gamma_pp: BosonGaussian | Array,
    pairs_bare: PairCorrelations | Array,
    *,
    bonds: Sequence[tuple[int, int]] | Array | None = None,
    channel: str | None = None,
    shape: tuple[int, int] | None = None,
    pbc_x: bool = False,
    pbc_y: bool = True,
    bonds_right: Sequence[tuple[int, int]] | Array | None = None,
) -> Array:
    r"""Compute exact Franck–Condon dressed 4-point Cooper-pair correlators (`2607.08176` Sec. III.B.1 & App. A.3 Eq. (A23)).

    Given bare bond-singlet pair correlations
    $\Phi_{ij}^{\alpha\beta} = \langle \Delta_{i,\alpha}^\dagger \Delta_{j,\beta} \rangle_e$
    and polaron state $(\tilde{\lambda}, \Gamma_{pp})$ (or `(WeylLangFirsov, BosonGaussian)`),
    applies the exact Franck–Condon dressing factor to every bond pair:

    $$
    P_{ij}^{\alpha\beta}
    = \exp\!\Bigl(-\frac{1}{2}\bar{\Lambda}_{ij}^{\alpha\beta,\top}\,
      \Gamma_{pp}\,\bar{\Lambda}_{ij}^{\alpha\beta}
      + i\,\Delta_p^\top \bar{\Lambda}_{ij}^{\alpha\beta}\Bigr)\,
      \Phi_{ij}^{\alpha\beta},
    \qquad
    (\bar{\Lambda}_{ij}^{\alpha\beta})_l
    = \tilde{\lambda}_{l, j+\delta_\beta} + \tilde{\lambda}_{l, j}
      - \tilde{\lambda}_{l, i+\delta_\alpha} - \tilde{\lambda}_{l, i}.
    $$

    Supports onsite $s$-wave (`channel='s'`), raw bond-singlet correlator matrices
    (`channel=None` or `'bond'`), and composite symmetry channels (`channel='s*'`,
    `'d_x2y2'`, `'d_plaquette'`), dressing every constituent bond-pair term before
    applying channel form-factor weights.
    """
    if isinstance(weyl_or_W_x, WeylLangFirsov):
        W_x = jnp.asarray(weyl_or_W_x.W_x, dtype=jnp.float64)
        W_p = jnp.asarray(weyl_or_W_x.W_p, dtype=jnp.float64)
    else:
        W_x = jnp.asarray(weyl_or_W_x, dtype=jnp.float64)
        W_p = jnp.zeros_like(W_x)
    N_b, N = int(W_x.shape[0]), int(W_x.shape[1])

    if isinstance(bosons_or_Gamma_pp, BosonGaussian):
        Gamma_b = jnp.asarray(bosons_or_Gamma_pp.Gamma_b, dtype=jnp.float64)
        Delta_R = jnp.asarray(bosons_or_Gamma_pp.Delta_R, dtype=jnp.float64)
    else:
        G_pp = 0.5 * (
            jnp.asarray(bosons_or_Gamma_pp, dtype=jnp.float64)
            + jnp.asarray(bosons_or_Gamma_pp, dtype=jnp.float64).T
        )
        G_xx = _spd_inv(G_pp)
        z_bb = jnp.zeros((N_b, N_b), dtype=jnp.float64)
        Gamma_b = jnp.block([[G_xx, z_bb], [z_bb, G_pp]])
        Delta_R = jnp.zeros((2 * N_b,), dtype=jnp.float64)

    W_q = jnp.concatenate([W_p, -W_x], axis=0)  # (2 N_b, N)

    def _fc_matrix(b_left: np.ndarray, b_right: np.ndarray) -> Array:
        # Pair charge vector for bond (u, v): q_{(u, v)} = W_q[:, u] + W_q[:, v]
        # Exponent for (a, b): -0.5 (q_a - q_b)^T Gamma_b (q_a - q_b) + i Delta_R^T (q_a - q_b)
        # Note: when W_p == 0, q_a - q_b = (0, w_{j1} + w_{j2} - w_{i1} - w_{i2}) = (0, bar_Lambda).
        Q_L = W_q[:, jnp.asarray(b_left[:, 0], dtype=jnp.int32)] + W_q[
            :, jnp.asarray(b_left[:, 1], dtype=jnp.int32)
        ]
        Q_R = W_q[:, jnp.asarray(b_right[:, 0], dtype=jnp.int32)] + W_q[
            :, jnp.asarray(b_right[:, 1], dtype=jnp.int32)
        ]
        K_LR = Q_L.T @ Gamma_b @ Q_R
        diag_L = jnp.sum(Q_L * (Gamma_b @ Q_L), axis=0)
        diag_R = jnp.sum(Q_R * (Gamma_b @ Q_R), axis=0)
        ph_L = Delta_R @ Q_L
        ph_R = Delta_R @ Q_R
        expo = K_LR - 0.5 * (diag_L[:, None] + diag_R[None, :]) + 1j * (
            ph_L[:, None] - ph_R[None, :]
        )
        has_imag = bool(float(jnp.max(jnp.abs(jnp.imag(expo)))) > 1e-15)
        return jnp.exp(expo) if has_imag else jnp.exp(jnp.real(expo))

    ch = None if channel is None else channel.lower().strip()

    # Onsite s-wave channel (delta = 0)
    if ch == "s" or (ch in (None, "bond") and bonds is None):
        phi = jnp.asarray(
            pairs_bare.P_s_ij if isinstance(pairs_bare, PairCorrelations) else pairs_bare
        )
        onsite = np.column_stack([np.arange(N, dtype=np.int32), np.arange(N, dtype=np.int32)])
        F_mat = _fc_matrix(onsite, onsite)
        return F_mat * phi

    # Raw bond-pair dressing (channel is None or 'bond')
    if ch in (None, "bond"):
        assert bonds is not None
        phi = jnp.asarray(
            pairs_bare.P_bond if isinstance(pairs_bare, PairCorrelations) else pairs_bare
        )
        b_L = np.asarray(bonds, dtype=np.int32).reshape(-1, 2)
        b_R = b_L if bonds_right is None else np.asarray(bonds_right, dtype=np.int32).reshape(-1, 2)
        if phi.shape != (b_L.shape[0], b_R.shape[0]):
            raise ValueError(
                f"Bare pair matrix shape {phi.shape} does not match bond counts ({b_L.shape[0]}, {b_R.shape[0]})."
            )
        return _fc_matrix(b_L, b_R) * phi

    # Composite Cooper symmetry channels: dress EVERY bond pair first, then project with form factors!
    if bonds is None:
        raise ValueError(
            f"channel={channel!r} requires `bonds` matching the rows/cols of bare bond pair correlations."
        )
    phi = jnp.asarray(
        pairs_bare.P_bond if isinstance(pairs_bare, PairCorrelations) else pairs_bare
    )
    b_arr = np.asarray(bonds, dtype=np.int32).reshape(-1, 2)
    if phi.shape != (b_arr.shape[0], b_arr.shape[0]):
        raise ValueError(
            f"Bare bond pair matrix shape {phi.shape} does not match {b_arr.shape[0]} bonds."
        )
    phi_dressed = _fc_matrix(b_arr, b_arr) * phi

    _, req_bonds, form_mat = cooper_channel_bonds(
        ch, n_sites=N, shape=shape, pbc_x=pbc_x, pbc_y=pbc_y
    )
    bond_lookup = {_canonical_bond(u, v): idx for idx, (u, v) in enumerate(b_arr)}
    missing = [b for b in req_bonds if _canonical_bond(b[0], b[1]) not in bond_lookup]
    if missing:
        raise ValueError(
            f"channel={channel!r} requires bonds {missing[:4]} not present in provided `bonds`."
        )
    idx_req = jnp.asarray(
        [bond_lookup[_canonical_bond(u, v)] for u, v in req_bonds], dtype=jnp.int32
    )
    phi_sub = phi_dressed[jnp.ix_(idx_req, idx_req)]
    M_c = form_mat.astype(phi_sub.dtype)
    return M_c @ phi_sub @ M_c.conj().T


# ---------------------------------------------------------------------------
# Spinful Hubbard–Holstein NGSMPS Solver (any MatterBackend)
# ---------------------------------------------------------------------------


def _build_initial_matter_from_slater(
    init_slater: SpinSlater | tuple[Array, Array] | FermionGaussian,
    backend: MatterBackend,
) -> Any:
    """Convert a Gaussian/Slater seed into `backend`'s native matter-state representation."""
    site_order = getattr(backend, "site_order", None)
    cfg = getattr(backend, "config", None)
    max_bond = int(getattr(cfg, "max_bond", 128)) if cfg is not None else 128
    cutoff = float(getattr(cfg, "cutoff", 1e-12)) if cfg is not None else 1e-12
    mps_seed = spin_slater_to_mps(
        init_slater,
        max_bond=max_bond,
        cutoff=min(cutoff, 1e-12),
        tol=1e-12,
        site_order=site_order,
    )
    if isinstance(backend, JaxMPSBackend):
        return mps_seed
    if hasattr(backend, "space"):
        return mps_to_exact_ket(mps_seed, backend.space, site_order=site_order)
    # QuimbMPSBackend or compatible MPS backend
    return mps_seed.to_quimb()


def solve_ngsmps_ground(
    system: ElectronPhononSystem,
    backend: MatterBackend,
    *,
    max_iter: int = 40,
    tol: float = 1e-8,
    squeezing: str = "full",
    translation_invariant: bool = False,
    gauge: str = "zero_far_field",
    phonon_solver: str = "lbfgs",
    lbfgs_steps: int = 80,
    lbfgs_gtol: float = 1e-11,
    ng_steps: int = 120,
    ng_dtau: float = 0.5,
    ng_reg: float = 1e-8,
    ng_tol: float = 1e-10,
    init_W_x: Array | None = None,
    init_matter: Any = None,
    init_slater: SpinSlater | tuple[Array, Array] | FermionGaussian | None = None,
    warmup_ite_steps: int = 0,
    warmup_ite_dtau: float = 0.1,
    multi_start: bool = False,
) -> NGSMPSState:
    r"""Solve equilibrium generalized Hubbard–Holstein NGSMPS ground state on any `MatterBackend`.

    Alternates correlated electronic solves with polaron + squeezing optimization
    (`phonon_solver='lbfgs'` or Jiang & Shi non-Kähler `'natural_gradient'`).
    Supports the two-stage anti-local-minima protocol (`arXiv:2607.08176` Sec. II.B):

    1. Optional Gaussian/Hartree–Fock seed `init_slater` compressed via Fishman–White
       (`spin_slater_to_mps`),
    2. Optional `warmup_ite_steps` outer iterations using imaginary-time 2-site TDVP
       (`tdvp2_step(..., imag_time=True)`) before switching to `dmrg2` (`solve_ground`).
    """
    if not system.spinful:
        raise ValueError(
            "solve_ngsmps_ground requires system.spinful=True; "
            "use solve_spinless_holstein_ngsmps for spinless fermions."
        )
    if system.n_sites != backend.n_sites:
        raise ValueError(f"system has {system.n_sites} sites, backend has {backend.n_sites}.")
    if phonon_solver not in ("lbfgs", "natural_gradient"):
        raise ValueError(
            f"Unknown phonon_solver {phonon_solver!r}; expected 'lbfgs' or 'natural_gradient'."
        )
    if init_matter is not None and init_slater is not None:
        raise ValueError("Pass at most one of `init_matter` and `init_slater`.")
    if int(warmup_ite_steps) < 0:
        raise ValueError(f"warmup_ite_steps must be >= 0, got {warmup_ite_steps}.")

    seed_matter = (
        _build_initial_matter_from_slater(init_slater, backend)
        if init_slater is not None
        else init_matter
    )

    N, N_b = system.n_sites, system.n_bosons
    W_lf = jnp.linalg.solve(system.omega, system.g_eph)
    eye_b = jnp.eye(N_b, dtype=jnp.float64)

    if float(jnp.max(jnp.abs(system.g_eph))) < 1e-15:
        n0 = jnp.zeros((N,), dtype=jnp.float64)
        H0, V_inst0, V_ret0, weyl0, bos0 = pullback_effective_hamiltonian(
            system, jnp.zeros((N_b, N), dtype=jnp.float64), eye_b, n0, Gamma_xx=eye_b
        )
        m_st = seed_matter
        for _ in range(int(warmup_ite_steps)):
            if hasattr(backend, "step_imag_time"):
                m_st, _ = backend.step_imag_time(m_st, H0, float(warmup_ite_dtau))
        m_st, mom = backend.solve_ground(H0, tol=min(tol, 1e-10), init_state=m_st)
        min_soft0 = float(jnp.linalg.eigvalsh(0.5 * (system.omega + system.omega.T))[0])
        return NGSMPSState(
            matter_state=m_st,
            weyl=weyl0,
            bosons=bos0,
            effective_hamiltonian=H0,
            V_inst=V_inst0,
            V_ret=V_ret0,
            energy=float(mom.energy),
            history=(float(mom.energy),),
            moments=mom,
            one_rdm=mom.one_rdm,
            density=mom.density,
            density_density=mom.density_density,
            min_softening_eig=min_soft0,
        )

    def _update_phonons(
        mom: MatterMoments,
        W_cur: Array,
        G_pp_cur: Array,
        Dx_cur: Array | None,
    ) -> tuple[Array, Array, Array, Array | None]:
        if phonon_solver == "lbfgs":
            W_n, G_pp_n, G_xx_n = _optimize_polaron_frame(
                system,
                mom.one_rdm,
                mom.density,
                mom.density_density,
                W_cur,
                G_pp_cur,
                squeezing=squeezing,
                translation_invariant=translation_invariant,
                gauge=gauge,
                lbfgs_steps=lbfgs_steps,
                lbfgs_gtol=lbfgs_gtol,
            )
            return W_n, G_pp_n, G_xx_n, None

        ng_res = optimize_phonons_natural_gradient(
            system,
            mom.one_rdm,
            mom.density,
            mom.density_density,
            W_x_init=W_cur,
            Gamma_pp_init=G_pp_cur,
            Delta_x_init=Dx_cur,
            max_steps=ng_steps,
            dtau=ng_dtau,
            tol=ng_tol,
            reg=ng_reg,
            squeezing=squeezing,
            translation_invariant=translation_invariant,
            gauge=gauge,
        )
        return ng_res.W_x, ng_res.Gamma_pp, ng_res.Gamma_xx, ng_res.Delta_x

    def _run_branch(W_start: Array, m_start: Any) -> NGSMPSState:
        W_x = jnp.asarray(W_start, dtype=jnp.float64)
        G_pp = eye_b
        G_xx = eye_b
        Dx: Array | None = None
        n_est = jnp.full((N,), (backend.n_dn + backend.n_up) / float(N), dtype=jnp.float64)
        m_st = m_start
        history: list[float] = []
        prev_e = float("inf")
        param_tol = max(1e-7, 10.0 * tol)
        mom: MatterMoments | None = None
        n_warm = int(warmup_ite_steps)
        total_iters = max(int(max_iter), n_warm + 1)

        for it in range(total_iters):
            H_eff, _, _, _, _ = pullback_effective_hamiltonian(
                system, W_x, G_pp, n_est, Gamma_xx=G_xx, Delta_x=Dx
            )
            if it < n_warm and hasattr(backend, "step_imag_time"):
                m_st, mom = backend.step_imag_time(m_st, H_eff, float(warmup_ite_dtau))
            else:
                m_st, mom = backend.solve_ground(H_eff, tol=tol, init_state=m_st)
            e_val = float(mom.energy)
            history.append(e_val)
            n_est = mom.density

            W_new, G_pp_new, G_xx_new, Dx_new = _update_phonons(mom, W_x, G_pp, Dx)
            dW = float(jnp.max(jnp.abs(W_new - W_x)))
            dG = float(jnp.max(jnp.abs(G_pp_new - G_pp)))
            dE = abs(e_val - prev_e)
            W_x, G_pp, G_xx, Dx, prev_e = W_new, G_pp_new, G_xx_new, Dx_new, e_val

            if it >= max(1, n_warm + 1) and dE < tol and dW < param_tol and dG < param_tol:
                H_f, _, _, _, _ = pullback_effective_hamiltonian(
                    system, W_x, G_pp, n_est, Gamma_xx=G_xx, Delta_x=Dx
                )
                m_st, mom = backend.solve_ground(H_f, tol=tol, init_state=m_st)
                W_x, G_pp, G_xx, Dx = _update_phonons(mom, W_x, G_pp, Dx)
                break

        assert mom is not None
        H_fin, V_inst, V_ret, weyl_fin, bos_fin = pullback_effective_hamiltonian(
            system, W_x, G_pp, mom.density, Gamma_xx=G_xx, Delta_x=Dx
        )
        e_fin = float(H_fin.expect_from_moments(mom))
        history[-1] = e_fin
        kappa_fin = phonon_softening_matrix(system.t_bare, mom.one_rdm, W_x, G_pp)
        om_sym = 0.5 * (system.omega + system.omega.T)
        min_soft_fin = float(
            jnp.linalg.eigvalsh(0.5 * ((om_sym - kappa_fin) + (om_sym - kappa_fin).T))[0]
        )
        return NGSMPSState(
            matter_state=m_st,
            weyl=weyl_fin,
            bosons=bos_fin,
            effective_hamiltonian=H_fin,
            V_inst=V_inst,
            V_ret=V_ret,
            energy=e_fin,
            history=tuple(history),
            moments=mom._replace(energy=jnp.asarray(e_fin, dtype=jnp.float64)),
            one_rdm=mom.one_rdm,
            density=mom.density,
            density_density=mom.density_density,
            min_softening_eig=min_soft_fin,
        )

    if init_W_x is not None:
        return _run_branch(init_W_x, seed_matter)
    if not multi_start:
        return _run_branch(0.25 * W_lf, seed_matter)

    best: NGSMPSState | None = None
    for frac in (0.05, 0.85):
        cand = _run_branch(frac * W_lf, seed_matter)
        if best is None or cand.energy < best.energy:
            best = cand
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# Spinless Fermion + Gaussian Boson NGSMPS Solver (100% pure JAX)
# ---------------------------------------------------------------------------


def solve_spinless_holstein_ngsmps(
    system: ElectronPhononSystem,
    n_particles: int,
    *,
    max_bond: int = 64,
    cutoff: float = 1e-12,
    mpo_cutoff: float = 1e-12,
    penalty: float = 20.0,
    max_sweeps: int = 12,
    dmrg_tol: float = 1e-10,
    max_iter: int = 35,
    tol: float = 1e-8,
    squeezing: str = "full",
    translation_invariant: bool = False,
    gauge: str = "zero_far_field",
    lbfgs_steps: int = 80,
    lbfgs_gtol: float = 1e-11,
    init_W_x: Array | None = None,
    init_mps: MPS | None = None,
    seed: int = 42,
) -> NGSMPSState:
    r"""Pure-JAX Non-Gaussian MPS ground-state solver for spinless fermion + boson Holstein models.

    Uses `SpinlessFermionSite`, `build_mpo`, `dmrg2`, `MPS.expect_two_site`, and
    the exact same `WeylLangFirsov` + `BosonGaussian` polaron optimizer as
    spinful Hubbard–Holstein NGSMPS.
    """
    N, N_b = system.n_sites, system.n_bosons
    if not (0 <= n_particles <= N):
        raise ValueError(f"Invalid n_particles={n_particles} for n_sites={N}.")

    sites = tuple(SpinlessFermionSite() for _ in range(N))
    sf = sites[0]
    c_dag_F = sf.op("c_dag_F")
    c_op = sf.op("c")
    F_diag = jnp.diag(sf.op("F"))
    n_diag = jnp.diag(sf.op("n"))

    W_lf = jnp.linalg.solve(system.omega, system.g_eph)
    eye_b = jnp.eye(N_b, dtype=jnp.float64)

    W_x = (
        jnp.asarray(init_W_x, dtype=jnp.float64)
        if init_W_x is not None
        else (0.3 * W_lf if float(jnp.max(jnp.abs(system.g_eph))) > 1e-15 else jnp.zeros((N_b, N), dtype=jnp.float64))
    )
    G_pp = eye_b
    G_xx = eye_b
    n_est = jnp.full((N,), float(n_particles) / float(N), dtype=jnp.float64)
    is_cplx = bool(jnp.iscomplexobj(system.t_bare) and float(jnp.max(jnp.abs(jnp.imag(system.t_bare)))) > 1e-15)
    mps_cur = (
        init_mps
        if init_mps is not None
        else MPS.random_sector_spinless(N, n_particles, is_complex=is_cplx, seed=seed)
    )

    def _build_spinless_eff_mpo(H_eff: EffectiveHubbardHamiltonian, pen: float):
        op_sum = OperatorSum(
            (
                fermion_quadratic_word(H_eff.t_mat + jnp.diag(H_eff.h_n)),
                fermion_density_density_word(H_eff.V_nn),
            ),
            constant=H_eff.const_shift,
            sector="fermion",
        )
        pen_terms = [("n", float(n_particles), float(pen))] if pen > 0.0 else None
        return build_mpo(op_sum, sites, cutoff=mpo_cutoff, penalty_terms=pen_terms)

    def _measure_spinless(mps: MPS, H_eff: EffectiveHubbardHamiltonian):
        one_rdm = mps.expect_two_site(
            c_dag_F, c_op, string_op=F_diag, diag_op=n_diag, hermitian=True
        )
        nn_mat = jnp.real(mps.expect_two_site(n_diag, n_diag, diag_op=n_diag, hermitian=True))
        dens = jnp.real(jnp.diag(one_rdm))
        V_sym = 0.5 * (H_eff.V_nn + H_eff.V_nn.T)
        energy = float(
            jnp.real(
                H_eff.const_shift
                + jnp.sum(H_eff.t_mat * one_rdm)
                + jnp.sum(H_eff.h_n * dens)
                + 0.5 * jnp.sum(V_sym * nn_mat)
            )
        )
        return energy, one_rdm, dens, nn_mat

    history: list[float] = []
    prev_e = float("inf")
    param_tol = max(1e-7, 10.0 * tol)
    one_rdm = jnp.zeros((N, N), dtype=jnp.float64)
    dens = n_est
    nn_mat = jnp.outer(n_est, n_est)

    for it in range(int(max_iter)):
        H_eff, _, _, _, _ = pullback_effective_hamiltonian(
            system, W_x, G_pp, n_est, Gamma_xx=G_xx
        )
        H_mpo = _build_spinless_eff_mpo(H_eff, penalty)
        res = dmrg2(
            H_mpo,
            mps_cur,
            max_bond=max_bond,
            cutoff=cutoff,
            max_sweeps=max_sweeps,
            tol=dmrg_tol,
        )
        mps_cur = res.mps
        e_val, one_rdm, dens, nn_mat = _measure_spinless(mps_cur, H_eff)
        history.append(e_val)
        n_est = dens

        if float(jnp.max(jnp.abs(system.g_eph))) < 1e-15:
            break

        W_new, G_pp_new, G_xx_new = _optimize_polaron_frame(
            system,
            one_rdm,
            dens,
            nn_mat,
            W_x,
            G_pp,
            squeezing=squeezing,
            translation_invariant=translation_invariant,
            gauge=gauge,
            lbfgs_steps=lbfgs_steps,
            lbfgs_gtol=lbfgs_gtol,
        )
        dW = float(jnp.max(jnp.abs(W_new - W_x)))
        dG = float(jnp.max(jnp.abs(G_pp_new - G_pp)))
        dE = abs(e_val - prev_e)
        W_x, G_pp, G_xx, prev_e = W_new, G_pp_new, G_xx_new, e_val

        if it >= 1 and dE < tol and dW < param_tol and dG < param_tol:
            H_f, _, _, _, _ = pullback_effective_hamiltonian(
                system, W_x, G_pp, n_est, Gamma_xx=G_xx
            )
            mps_cur = dmrg2(
                _build_spinless_eff_mpo(H_f, penalty),
                mps_cur,
                max_bond=max_bond,
                cutoff=cutoff,
                max_sweeps=max_sweeps,
                tol=dmrg_tol,
            ).mps
            e_val, one_rdm, dens, nn_mat = _measure_spinless(mps_cur, H_f)
            W_x, G_pp, G_xx = _optimize_polaron_frame(
                system,
                one_rdm,
                dens,
                nn_mat,
                W_x,
                G_pp,
                squeezing=squeezing,
                translation_invariant=translation_invariant,
                gauge=gauge,
                lbfgs_steps=lbfgs_steps,
                lbfgs_gtol=lbfgs_gtol,
            )
            break

    H_fin, V_inst, V_ret, weyl_fin, bos_fin = pullback_effective_hamiltonian(
        system, W_x, G_pp, dens, Gamma_xx=G_xx
    )
    e_fin, one_rdm, dens, nn_mat = _measure_spinless(mps_cur, H_fin)
    history[-1] = e_fin
    return NGSMPSState(
        matter_state=mps_cur,
        weyl=weyl_fin,
        bosons=bos_fin,
        effective_hamiltonian=H_fin,
        V_inst=V_inst,
        V_ret=V_ret,
        energy=e_fin,
        history=tuple(history),
        moments=None,
        one_rdm=one_rdm,
        density=dens,
        density_density=nn_mat,
    )


__all__ = [
    "ElectronPhononSystem",
    "GeneralizedHubbardHolstein",
    "NGSMPSState",
    "NaturalGradientPhononResult",
    "cooper_channel_bonds",
    "dressed_cooper_pair_correlations",
    "dressed_one_rdm",
    "dressed_pair_correlations",
    "effective_V_nn",
    "natural_gradient_phonon_step",
    "optimal_squeezing_gamma_pp",
    "optimize_phonons_natural_gradient",
    "phonon_softening_matrix",
    "pullback_effective_hamiltonian",
    "solve_ngsmps_ground",
    "solve_spinless_holstein_ngsmps",
]
