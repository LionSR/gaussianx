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
from ..vqs.gaussian import BosonGaussian
from ..vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterBackend,
    MatterMoments,
    PairCorrelations,
)
from .dmrg import dmrg2
from .mpo_builder import build_mpo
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
) -> tuple[EffectiveHubbardHamiltonian, Array, Array, WeylLangFirsov, BosonGaussian]:
    r"""Pull back `ElectronPhononSystem` through $U_{\mathrm{WLF}}(W_x)$ and contract over Gaussian phonons.

    Uses the exact Hellmann–Feynman displacement
    $\Delta_x^* = -2 \omega^{-1} \tilde{g} \langle n \rangle_e$ ($\tilde{g} = g - \omega W_x$)
    and pure covariance $\Gamma_b = \operatorname{block\_diag}(\Gamma_{pp}^{-1}, \Gamma_{pp})$,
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

    # Exact Hellmann–Feynman displacement: Delta_x* = -2 omega^{-1} g_tilde <n>
    Delta_x = -2.0 * jnp.linalg.solve(om, g_tilde @ n_vec)
    Delta_R = jnp.concatenate([Delta_x, jnp.zeros((N_b,), dtype=jnp.float64)], axis=0)
    bos = BosonGaussian(Delta_R, Gamma_b)

    # Exact V_inst & V_ret decomposition (Eq. (10))
    V_ph, V_inst, V_ret = effective_V_nn(system, weyl)
    V_nn = V_ph if system.V_bare is None else (V_ph + system.V_bare)
    V_nn = 0.5 * (V_nn + V_nn.T)

    # Linear potential h_n = g_tilde^T Delta_x* = -V_ret @ <n>
    h_n = g_tilde.T @ Delta_x

    # Pure phonon energy (with bare harmonic ZPE 0.5 * tr(omega) subtracted)
    E_const = (
        0.25 * (Delta_x @ om @ Delta_x + jnp.sum(om * G_xx) + jnp.sum(om * G_pp))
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
# Dressed physical observables (arXiv:2607.08176 Eqs. (B13)-(B14))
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


# ---------------------------------------------------------------------------
# Spinful Hubbard–Holstein NGSMPS Solver (any MatterBackend)
# ---------------------------------------------------------------------------


def solve_ngsmps_ground(
    system: ElectronPhononSystem,
    backend: MatterBackend,
    *,
    max_iter: int = 40,
    tol: float = 1e-8,
    squeezing: str = "full",
    translation_invariant: bool = False,
    gauge: str = "zero_far_field",
    lbfgs_steps: int = 80,
    lbfgs_gtol: float = 1e-11,
    init_W_x: Array | None = None,
    init_matter: Any = None,
    multi_start: bool = False,
) -> NGSMPSState:
    r"""Solve equilibrium generalized Hubbard–Holstein NGSMPS ground state on any `MatterBackend`.

    Alternates correlated electronic ground-state solves (`backend.solve_ground`)
    with compiled L-BFGS polaron optimization + exact Eq. (9) pure bosonic
    squeezing and exact Hellmann–Feynman displacement.
    """
    if not system.spinful:
        raise ValueError("solve_ngsmps_ground requires system.spinful=True; use solve_spinless_holstein_ngsmps for spinless fermions.")
    if system.n_sites != backend.n_sites:
        raise ValueError(f"system has {system.n_sites} sites, backend has {backend.n_sites}.")

    N, N_b = system.n_sites, system.n_bosons
    W_lf = jnp.linalg.solve(system.omega, system.g_eph)
    eye_b = jnp.eye(N_b, dtype=jnp.float64)

    if float(jnp.max(jnp.abs(system.g_eph))) < 1e-15:
        n0 = jnp.zeros((N,), dtype=jnp.float64)
        H0, V_inst0, V_ret0, weyl0, bos0 = pullback_effective_hamiltonian(
            system, jnp.zeros((N_b, N), dtype=jnp.float64), eye_b, n0, Gamma_xx=eye_b
        )
        m_st, mom = backend.solve_ground(H0, tol=min(tol, 1e-10), init_state=init_matter)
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
        )

    def _run_branch(W_start: Array, m_start: Any) -> NGSMPSState:
        W_x = jnp.asarray(W_start, dtype=jnp.float64)
        G_pp = eye_b
        G_xx = eye_b
        n_est = jnp.full((N,), (backend.n_dn + backend.n_up) / float(N), dtype=jnp.float64)
        m_st = m_start
        history: list[float] = []
        prev_e = float("inf")
        param_tol = max(1e-7, 10.0 * tol)
        mom: MatterMoments | None = None

        for it in range(int(max_iter)):
            H_eff, _, _, _, _ = pullback_effective_hamiltonian(
                system, W_x, G_pp, n_est, Gamma_xx=G_xx
            )
            m_st, mom = backend.solve_ground(H_eff, tol=tol, init_state=m_st)
            e_val = float(mom.energy)
            history.append(e_val)
            n_est = mom.density

            W_new, G_pp_new, G_xx_new = _optimize_polaron_frame(
                system,
                mom.one_rdm,
                mom.density,
                mom.density_density,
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
                m_st, mom = backend.solve_ground(H_f, tol=tol, init_state=m_st)
                W_x, G_pp, G_xx = _optimize_polaron_frame(
                    system,
                    mom.one_rdm,
                    mom.density,
                    mom.density_density,
                    W_x,
                    G_pp,
                    squeezing=squeezing,
                    translation_invariant=translation_invariant,
                    gauge=gauge,
                    lbfgs_steps=lbfgs_steps,
                    lbfgs_gtol=lbfgs_gtol,
                )
                break

        assert mom is not None
        H_fin, V_inst, V_ret, weyl_fin, bos_fin = pullback_effective_hamiltonian(
            system, W_x, G_pp, mom.density, Gamma_xx=G_xx
        )
        e_fin = float(H_fin.expect_from_moments(mom))
        history[-1] = e_fin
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
        )

    if init_W_x is not None:
        return _run_branch(init_W_x, init_matter)
    if not multi_start:
        return _run_branch(0.25 * W_lf, init_matter)

    best: NGSMPSState | None = None
    for frac in (0.05, 0.85):
        cand = _run_branch(frac * W_lf, init_matter)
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
    "dressed_one_rdm",
    "dressed_pair_correlations",
    "effective_V_nn",
    "optimal_squeezing_gamma_pp",
    "pullback_effective_hamiltonian",
    "solve_ngsmps_ground",
    "solve_spinless_holstein_ngsmps",
]
