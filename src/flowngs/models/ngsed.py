r"""Hubbard–Holstein Non-Gaussian Exact Diagonalization (NGSED) and Kählerized TD-NGSED.

Implements reusable equilibrium NGSED ([`arXiv:1910.01792`](https://arxiv.org/abs/1910.01792))
and real-time Kählerized time-dependent NGSED ([`arXiv:2101.03495`](https://arxiv.org/abs/2101.03495))
built directly on FlowNGS's spin-factorized `ExactKet` / `SpinSectorSpace`,
`WeylLangFirsov`, and two-pass $O(D)$-memory `geometry.krylov` Lanczos / Krylov
exponential routines.

**Hamiltonian** (FlowNGS quadrature convention $x = a + a^\dagger$, $p = i(a^\dagger - a)$, $[x, p] = 2i$):

$$
H_{\mathrm{HH}}(t) = -t \sum_{\langle i,j\rangle,\sigma} \big(e^{i A_{ij}(t)} c^\dagger_{i\sigma} c_{j\sigma} + \mathrm{h.c.}\big)
+ U \sum_i n_{i\uparrow} n_{i\downarrow} + g \sum_i x_i n_i + \omega_0 \sum_i a_i^\dagger a_i,
$$

where $a_i^\dagger a_i = \frac{1}{4}(x_i^2 + p_i^2 - 2)$, $u = U/t$, and $\lambda = g^2/(t\omega_0)$.
In the anti-adiabatic limit $\omega_0 \to \infty$ at fixed $\lambda$,
$U_{\mathrm{eff}} = U - 2g^2/\omega_0 = t(u - 2\lambda)$.

**Variational ansatz** (translation-invariant momentum-space polaron + Gaussian phonons):

$$
|\Psi(t)\rangle = U_{\mathrm{NGS}}(t)\,\big(|\psi_e(t)\rangle \otimes |\psi_{\mathrm{ph}}(\Delta_{R,0}(t), \Gamma(t))\rangle\big),
\qquad
U_{\mathrm{NGS}}(t) = \exp\!\left(\frac{i}{\sqrt{N}} \sum_{\mathbf{q}} \big[u_{\mathbf{q}}(t) p_{-\mathbf{q}} - v_{\mathbf{q}}(t) x_{-\mathbf{q}}\big] \rho_{\mathbf{q}}\right),
$$

with pole-free Cartesian polaron parameters $u_{\mathbf{q}} = \lambda_{\mathbf{q}} \cos\varphi_{\mathbf{q}}$,
$v_{\mathbf{q}} = \lambda_{\mathbf{q}} \sin\varphi_{\mathbf{q}}$ ($u_{-\mathbf{q}} = u_{\mathbf{q}}$,
$v_{-\mathbf{q}} = v_{\mathbf{q}}$), pure $2\times 2$ real symmetric phonon covariances
$\Gamma_{\mathbf{q}}$ ($\det\Gamma_{\mathbf{q}} = 1$), and uniform $\mathbf{q} = 0$
displacement $\Delta_{R,0} = (x_0, p_0)$. Integrating in Cartesian $(u_{\mathbf{q}}, v_{\mathbf{q}})$
eliminates the $1/\lambda_{\mathbf{q}}$ coordinate singularity at $\lambda_{\mathbf{q}} = 0$
while preserving exact symplectic/Kähler TDVP energy conservation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..geometry.krylov import krylov_expm_multiply, lanczos_ground_state
from ..lattice import PeriodicLattice
from ..minimizers import lbfgs as _lbfgs
from ..transformations.displacement import WeylLangFirsov
from ..vqs.exact_sector import ExactKet, SpinSectorSpace, _spin_sector_basis, ngsed_effective_matvec
from ..vqs.gaussian import BosonGaussian
from ..vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    ExactMatterBackend,
    MatterBackend,
    MatterMoments,
)


def gaussian_peierls_pulse(
    A0: float,
    Omega: float,
    sigma: float,
    *,
    t0: float = 0.0,
    pol: tuple[float, ...] = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)),
) -> Callable[[Array | float], Array]:
    """Return a JIT-friendly Gaussian-enveloped Peierls vector potential $A(t)$."""
    pol_arr = jnp.asarray(pol, dtype=jnp.float64)
    nrm = jnp.linalg.norm(pol_arr)
    pol_unit = pol_arr / jnp.where(nrm > 0, nrm, 1.0)

    def A_fn(t: Array | float) -> Array:
        dt = jnp.asarray(t, dtype=jnp.float64) - t0
        env = A0 * jnp.exp(-0.5 * (dt / sigma) ** 2) * jnp.cos(Omega * dt)
        return env * pol_unit

    return A_fn


# ---------------------------------------------------------------------------
# Cached sparse nearest-neighbor hopping & pair-annihilation tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _SectorOps:
    """Cached exact sparse nearest-neighbor hopping and annihilation operators for a sector."""

    space: SpinSectorSpace
    # Directed-bond hopping tables: one tuple (src, dst, sgn) per directed bond d
    dir_hop_dn: tuple[tuple[Array, Array, Array], ...]
    dir_hop_up: tuple[tuple[Array, Array, Array], ...]
    # Flat nearest-neighbor hopping tables with direction index for fast matvec
    nn_dn: tuple[Array, Array, Array, Array]  # src, dst, sgn, dir_idx (or conjugate flag for dimer)
    nn_up: tuple[Array, Array, Array, Array]
    # Exact annihilation gather tables to (n_dn - 1, n_up - 1) sector for s/d-wave pairing
    has_pairs: bool
    gather_idx_dn: Array  # (N, D_dn_m1)
    gather_sgn_dn: Array  # (N, D_dn_m1)
    gather_idx_up: Array  # (N, D_up_m1)
    gather_sgn_up: Array  # (N, D_up_m1)


def _single_spin_bond_hops(
    n_sites: int,
    masks: np.ndarray,
    idx_map: dict[int, int],
    edges: list[tuple[int, int]],
) -> tuple[Array, Array, Array]:
    r"""Precompute exact Jordan–Wigner transitions for $\sum_{(i, j)} c_j^\dagger c_i$."""
    src_l, dst_l, sgn_l = [], [], []
    for s_idx, m in enumerate(masks):
        m_int = int(m)
        for j, i in edges:
            if not (m_int & (1 << j)) or (m_int & (1 << i)):
                continue
            lo, hi = (i, j) if i < j else (j, i)
            between = m_int & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1))
            sgn = -1.0 if (bin(between).count("1") % 2) else 1.0
            m_new = (m_int ^ (1 << j)) | (1 << i)
            src_l.append(s_idx)
            dst_l.append(idx_map[m_new])
            sgn_l.append(sgn)
    if not src_l:
        z_i = jnp.zeros((0,), dtype=jnp.int32)
        return z_i, z_i, jnp.zeros((0,), dtype=jnp.float64)
    return (
        jnp.asarray(src_l, dtype=jnp.int32),
        jnp.asarray(dst_l, dtype=jnp.int32),
        jnp.asarray(sgn_l, dtype=jnp.float64),
    )


def _annihilation_gather_table(
    n_sites: int,
    masks_n: np.ndarray,
    n_elec: int,
) -> tuple[Array, Array]:
    r"""Build pure-gather tables of shape $(N, D_{n-1})$ representing $c_j |\psi_n\rangle$ in the $(n - 1)$ sector."""
    if n_elec <= 0:
        z_i = jnp.zeros((n_sites, 0), dtype=jnp.int32)
        z_f = jnp.zeros((n_sites, 0), dtype=jnp.float64)
        return z_i, z_f
    masks_m1, _, map_m1 = _spin_sector_basis(n_sites, n_elec - 1)
    D_m1 = masks_m1.shape[0]
    g_idx = np.zeros((n_sites, D_m1), dtype=np.int32)
    g_sgn = np.zeros((n_sites, D_m1), dtype=np.float64)
    for s_idx, m in enumerate(masks_n):
        m_int = int(m)
        for j in range(n_sites):
            if not (m_int & (1 << j)):
                continue
            below = m_int & ((1 << j) - 1)
            sgn = -1.0 if (bin(below).count("1") % 2) else 1.0
            d_idx = map_m1[m_int ^ (1 << j)]
            g_idx[j, d_idx] = s_idx
            g_sgn[j, d_idx] = sgn
    return jnp.asarray(g_idx, dtype=jnp.int32), jnp.asarray(g_sgn, dtype=jnp.float64)


@lru_cache(maxsize=32)
def _get_sector_ops(lattice: PeriodicLattice, n_dn: int, n_up: int) -> _SectorOps:
    N = lattice.n_sites
    space = SpinSectorSpace.create(N, n_dn, n_up)
    masks_dn, _, map_dn = _spin_sector_basis(N, n_dn)
    masks_up, _, map_up = _spin_sector_basis(N, n_up)

    dir_hop_dn = []
    dir_hop_up = []
    nn_src_dn, nn_dst_dn, nn_sgn_dn, nn_dir_dn = [], [], [], []
    nn_src_up, nn_dst_up, nn_sgn_up, nn_dir_up = [], [], [], []

    if lattice.is_dimer:
        # Single bond: dir 0 is 0 -> 1 (amp = -t_0 e^{+i A}), and its conjugate 1 -> 0 (dir 1 slot)
        edge_sets = [[(0, 1)], [(1, 0)]]
        # For K_d on dimer, dir 0 represents both 0->1 and 1->0 via 2 Re(e^{i A} <c_1† c_0>)
        s_dn, d_dn, g_dn = _single_spin_bond_hops(N, masks_dn, map_dn, [(0, 1)])
        s_up, d_up, g_up = _single_spin_bond_hops(N, masks_up, map_up, [(0, 1)])
        dir_hop_dn.append((s_dn, d_dn, g_dn))
        dir_hop_up.append((s_up, d_up, g_up))
        for dir_slot, edges in enumerate(edge_sets):
            sd, dd, gd = _single_spin_bond_hops(N, masks_dn, map_dn, edges)
            su, du, gu = _single_spin_bond_hops(N, masks_up, map_up, edges)
            nn_src_dn.append(sd)
            nn_dst_dn.append(dd)
            nn_sgn_dn.append(gd)
            nn_dir_dn.append(jnp.full(sd.shape, dir_slot, dtype=jnp.int32))
            nn_src_up.append(su)
            nn_dst_up.append(du)
            nn_sgn_up.append(gu)
            nn_dir_up.append(jnp.full(su.shape, dir_slot, dtype=jnp.int32))
    else:
        for d_idx in range(lattice.bond_dirs.shape[0]):
            edges = [(j, int(lattice.neighbors[j, d_idx])) for j in range(N)]
            sd, dd, gd = _single_spin_bond_hops(N, masks_dn, map_dn, edges)
            su, du, gu = _single_spin_bond_hops(N, masks_up, map_up, edges)
            dir_hop_dn.append((sd, dd, gd))
            dir_hop_up.append((su, du, gu))
            nn_src_dn.append(sd)
            nn_dst_dn.append(dd)
            nn_sgn_dn.append(gd)
            nn_dir_dn.append(jnp.full(sd.shape, d_idx, dtype=jnp.int32))
            nn_src_up.append(su)
            nn_dst_up.append(du)
            nn_sgn_up.append(gu)
            nn_dir_up.append(jnp.full(su.shape, d_idx, dtype=jnp.int32))

    def _cat(arrs, dtype):
        return jnp.concatenate(arrs, axis=0) if arrs else jnp.zeros((0,), dtype=dtype)

    has_pairs = (n_dn >= 1) and (n_up >= 1)
    if has_pairs:
        g_idx_dn, g_sgn_dn = _annihilation_gather_table(N, masks_dn, n_dn)
        g_idx_up, g_sgn_up = _annihilation_gather_table(N, masks_up, n_up)
    else:
        g_idx_dn = jnp.zeros((N, 0), dtype=jnp.int32)
        g_sgn_dn = jnp.zeros((N, 0), dtype=jnp.float64)
        g_idx_up = jnp.zeros((N, 0), dtype=jnp.int32)
        g_sgn_up = jnp.zeros((N, 0), dtype=jnp.float64)

    return _SectorOps(
        space=space,
        dir_hop_dn=tuple(dir_hop_dn),
        dir_hop_up=tuple(dir_hop_up),
        nn_dn=(
            _cat(nn_src_dn, jnp.int32),
            _cat(nn_dst_dn, jnp.int32),
            _cat(nn_sgn_dn, jnp.float64),
            _cat(nn_dir_dn, jnp.int32),
        ),
        nn_up=(
            _cat(nn_src_up, jnp.int32),
            _cat(nn_dst_up, jnp.int32),
            _cat(nn_sgn_up, jnp.float64),
            _cat(nn_dir_up, jnp.int32),
        ),
        has_pairs=has_pairs,
        gather_idx_dn=g_idx_dn,
        gather_sgn_dn=g_sgn_dn,
        gather_idx_up=g_idx_up,
        gather_sgn_up=g_sgn_up,
    )


# ---------------------------------------------------------------------------
# Variational state PyTree and effective Hamiltonian construction
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class HubbardHolsteinNGSED:
    r"""Momentum-space NGSED variational state (`1910.01792` & `2101.03495`).

    Fields:

    - `psi_e`: `ExactKet` spin-factorized electronic wavefunction `(D_dn, D_up)`
    - `lam_q`: `(N,)` polaron displacement amplitudes $\lambda_{\mathbf{q}}$ ($\lambda_{-\mathbf{q}} = \lambda_{\mathbf{q}}$)
    - `phi_q`: `(N,)` polaron rotating-frame phases $\varphi_{\mathbf{q}}$ ($\varphi_{-\mathbf{q}} = \varphi_{\mathbf{q}}$; $0$ in equilibrium)
    - `Gamma_q`: `(N, 2, 2)` pure real symmetric phonon covariances ($\det \Gamma_{\mathbf{q}} = 1$, $\Gamma_{-\mathbf{q}} = \Gamma_{\mathbf{q}}$)
    - `Delta_R0`: `(2,)` uniform $\mathbf{q} = 0$ phonon displacement $(x_0, p_0)$
    """

    psi_e: ExactKet
    lam_q: Array  # (N,) real
    phi_q: Array  # (N,) real
    Gamma_q: Array  # (N, 2, 2) real symmetric, det = 1
    Delta_R0: Array  # (2,) real (x_0, p_0)

    @property
    def u_q(self) -> Array:
        r"""Cartesian position-shift coupling $u_{\mathbf{q}} = \lambda_{\mathbf{q}} \cos \varphi_{\mathbf{q}}$."""
        return self.lam_q * jnp.cos(self.phi_q)

    @property
    def v_q(self) -> Array:
        r"""Cartesian momentum-shift coupling $v_{\mathbf{q}} = \lambda_{\mathbf{q}} \sin \varphi_{\mathbf{q}}$."""
        return self.lam_q * jnp.sin(self.phi_q)

    @classmethod
    def from_cartesian(
        cls,
        psi_e: ExactKet,
        u_q: Array,
        v_q: Array,
        Gamma_q: Array,
        Delta_R0: Array | None = None,
    ) -> "HubbardHolsteinNGSED":
        r"""Construct state from pole-free Cartesian polaron parameters $(u_{\mathbf{q}}, v_{\mathbf{q}})$."""
        u_arr = jnp.asarray(u_q, dtype=jnp.float64)
        v_arr = jnp.asarray(v_q, dtype=jnp.float64)
        # Smooth, NaN-free conversion even at u_q = v_q = 0 under jax.jvp/jax.grad
        r2 = u_arr * u_arr + v_arr * v_arr
        nz = r2 > 0.0
        safe_r2 = jnp.where(nz, r2, 1.0)
        safe_u = jnp.where(nz, u_arr, 1.0)
        safe_v = jnp.where(nz, v_arr, 0.0)
        is_eq = jnp.all(v_arr == 0.0)
        lam_q = jnp.where(is_eq, u_arr, jnp.where(nz, jnp.sqrt(safe_r2), 0.0))
        phi_q = jnp.where(is_eq, jnp.zeros_like(u_arr), jnp.where(nz, jnp.arctan2(safe_v, safe_u), 0.0))
        dr0 = jnp.zeros((2,), dtype=jnp.float64) if Delta_R0 is None else jnp.asarray(Delta_R0, dtype=jnp.float64)
        return cls(
            psi_e=psi_e,
            lam_q=lam_q,
            phi_q=phi_q,
            Gamma_q=jnp.asarray(Gamma_q, dtype=jnp.float64),
            Delta_R0=dr0,
        )

    def to_real_space_weyl_and_boson(
        self, lattice: PeriodicLattice
    ) -> tuple[WeylLangFirsov, Array, Array]:
        """Convert momentum-space parameters into real-space `(WeylLangFirsov, Delta_R, Gamma_b)`."""
        N = lattice.n_sites
        W_x = lattice.momentum_to_real_matrix(self.u_q)
        W_p = lattice.momentum_to_real_matrix(self.v_q)
        G_xx = lattice.momentum_to_real_matrix(self.Gamma_q[:, 0, 0])
        G_xp = lattice.momentum_to_real_matrix(self.Gamma_q[:, 0, 1])
        G_pp = lattice.momentum_to_real_matrix(self.Gamma_q[:, 1, 1])
        Gamma_b = jnp.block([[G_xx, G_xp], [G_xp.T, G_pp]])
        Delta_R = jnp.concatenate(
            [jnp.full((N,), self.Delta_R0[0]), jnp.full((N,), self.Delta_R0[1])]
        )
        return WeylLangFirsov(W_x, W_p), Delta_R, Gamma_b


@dataclass(frozen=True, slots=True, eq=False)
class HubbardHolsteinNGSState:
    r"""Backend-agnostic momentum-space Hubbard–Holstein non-Gaussian state.

    Sibling container to the pure-JAX PyTree `HubbardHolsteinNGSED` that holds an
    arbitrary `MatterBackend` state (such as `ExactKet` or a `quimb` MPS) together
    with the momentum-space polaron and Gaussian phonon parameters
    $(u_{\mathbf{q}}, v_{\mathbf{q}}, \Gamma_{\mathbf{q}}, \Delta_{R,0})$.
    """

    matter_state: Any
    u_q: Array  # (N,) real
    v_q: Array  # (N,) real
    Gamma_q: Array  # (N, 2, 2) real symmetric, det = 1
    Delta_R0: Array  # (2,) real (x_0, p_0)
    lattice: PeriodicLattice
    n_dn: int
    n_up: int

    @property
    def lam_q(self) -> Array:
        r"""Polaron displacement amplitude $\lambda_{\mathbf{q}}$ ($u_{\mathbf{q}}$ when $v_{\mathbf{q}} = 0$)."""
        r2 = self.u_q * self.u_q + self.v_q * self.v_q
        nz = r2 > 0.0
        safe_r2 = jnp.where(nz, r2, 1.0)
        is_eq = jnp.all(self.v_q == 0.0)
        return jnp.where(is_eq, self.u_q, jnp.where(nz, jnp.sqrt(safe_r2), 0.0))

    @property
    def phi_q(self) -> Array:
        r"""Polaron rotating-frame phase $\varphi_{\mathbf{q}} = \operatorname{atan2}(v_{\mathbf{q}}, u_{\mathbf{q}})$."""
        r2 = self.u_q * self.u_q + self.v_q * self.v_q
        nz = r2 > 0.0
        safe_u = jnp.where(nz, self.u_q, 1.0)
        safe_v = jnp.where(nz, self.v_q, 0.0)
        is_eq = jnp.all(self.v_q == 0.0)
        return jnp.where(
            is_eq,
            jnp.zeros_like(self.u_q),
            jnp.where(nz, jnp.arctan2(safe_v, safe_u), 0.0),
        )

    def to_real_space_weyl_and_boson(self) -> tuple[WeylLangFirsov, Array, Array]:
        """Convert momentum-space parameters into real-space `(WeylLangFirsov, Delta_R, Gamma_b)`."""
        N = self.lattice.n_sites
        W_x = self.lattice.momentum_to_real_matrix(self.u_q)
        W_p = self.lattice.momentum_to_real_matrix(self.v_q)
        G_xx = self.lattice.momentum_to_real_matrix(self.Gamma_q[:, 0, 0])
        G_xp = self.lattice.momentum_to_real_matrix(self.Gamma_q[:, 0, 1])
        G_pp = self.lattice.momentum_to_real_matrix(self.Gamma_q[:, 1, 1])
        Gamma_b = jnp.block([[G_xx, G_xp], [G_xp.T, G_pp]])
        Delta_R = jnp.concatenate(
            [jnp.full((N,), self.Delta_R0[0]), jnp.full((N,), self.Delta_R0[1])]
        )
        return WeylLangFirsov(W_x, W_p), Delta_R, Gamma_b

    def to_ngsed(self) -> HubbardHolsteinNGSED:
        """Convert to a pure-JAX `HubbardHolsteinNGSED` when `matter_state` is an `ExactKet`."""
        if not isinstance(self.matter_state, ExactKet):
            raise TypeError(
                f"to_ngsed requires matter_state to be ExactKet, got {type(self.matter_state).__name__}."
            )
        return HubbardHolsteinNGSED.from_cartesian(
            self.matter_state, self.u_q, self.v_q, self.Gamma_q, self.Delta_R0
        )


@dataclass(frozen=True, slots=True, eq=False)
class RealSpaceNGSState:
    r"""General real-space non-Gaussian state (`WeylLangFirsov` + `BosonGaussian` + matter state).

    Targets inhomogeneous open-boundary 1D chains and 2D cylinders (`arXiv:2607.08176`)
    where polaron dressing $W_x$ and phonon squeezing $\Gamma_b$ vary across sites.
    """

    matter_state: Any
    weyl: WeylLangFirsov
    bosons: BosonGaussian
    moments: MatterMoments
    energy: float
    history: tuple[float, ...]


def _retract_gamma_q(lattice: PeriodicLattice, Gamma_q: Array) -> Array:
    r"""Project each $2\times 2$ phonon covariance onto real symmetric, inversion-even, $\det \Gamma_{\mathbf{q}} = 1$."""
    G = 0.5 * (Gamma_q + jnp.swapaxes(Gamma_q, -1, -2))
    G = lattice.symmetrize_q(G)
    det = jnp.maximum(G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] ** 2, 1e-14)
    return G / jnp.sqrt(det)[:, None, None]


def _w_gamma_w(u_q: Array, v_q: Array, Gamma_q: Array) -> Array:
    r"""Compute $\mathbf{w}_{\mathbf{q}}^{\mathsf{T}} \Gamma_{\mathbf{q}} \mathbf{w}_{\mathbf{q}}$ for $\mathbf{w}_{\mathbf{q}} = (v_{\mathbf{q}}, -u_{\mathbf{q}})^{\mathsf{T}}$, shape `(N,)`."""
    return (
        Gamma_q[:, 0, 0] * v_q**2
        - 2.0 * Gamma_q[:, 0, 1] * u_q * v_q
        + Gamma_q[:, 1, 1] * u_q**2
    )


def effective_hamiltonian_params(
    lattice: PeriodicLattice,
    u_q: Array,
    v_q: Array,
    Gamma_q: Array,
    Delta_R0: Array,
    *,
    U: float | Array,
    omega: float | Array,
    g: float | Array,
    t: float | Array = 1.0,
    du_q: Array | None = None,
    dv_q: Array | None = None,
) -> dict[str, Array]:
    r"""Compute exact phonon-contracted effective electronic Hamiltonian parameters.

    Returns a dictionary containing:

    - `t_dirs`: `(n_dirs,)` renormalized directional hoppings $t_{\mathbf{d}}$
    - `V_q`: `(N,)` phonon-mediated density attraction $V_{\mathbf{q}} = 4 g u_{\mathbf{q}} - 2 \omega_0 (u_{\mathbf{q}}^2 + v_{\mathbf{q}}^2)$
    - `U_eff_q`: `(N,)` effective momentum-space interaction $U - V_{\mathbf{q}}$
    - `V_nn`: `(N, N)` symmetric density–density matrix for $\tfrac{1}{2} \mathbf{n}^{\mathsf{T}} V_{nn} \mathbf{n}$
      (including moving-frame gauge connection $+2 (u_{\mathbf{q}} \dot{v}_{\mathbf{q}} - v_{\mathbf{q}} \dot{u}_{\mathbf{q}})$ when `du_q, dv_q` are given)
    - `h_n`: `(N,)` uniform linear density shift from $\Delta_{R,0}$
    - `E_const`: scalar pure-phonon energy (zero-point subtracted: $\tfrac{1}{2} N \omega_0$ removed)
    """
    N = lattice.n_sites
    wgw = _w_gamma_w(u_q, v_q, Gamma_q)  # (N,)
    # t_d = t exp(-(1/N) ∑_q (1 - cos(q·d)) w_q^T Γ_q w_q)
    exponents = (lattice.one_minus_cos_qd @ wgw) / N  # (n_dirs,)
    t_dirs = jnp.asarray(t, dtype=jnp.float64) * jnp.exp(-exponents)

    V_q = 4.0 * g * u_q - 2.0 * omega * (u_q**2 + v_q**2)
    U_eff_q = U - V_q

    if du_q is not None and dv_q is not None:
        # Moving-frame gauge connection adds +∑_q (u_q v̇_q - v_q u̇_q) ρ_{-q} ρ_q / N
        # which corresponds to V_nn_q += 2 (u_q v̇_q - v_q u̇_q).
        # Note q = 0 is gauge-fixed (du_0 = dv_0 = 0), so this automatically excludes q = 0.
        conn_q = 2.0 * (u_q * dv_q - v_q * du_q)
        V_nn_q = -V_q + conn_q
    else:
        V_nn_q = -V_q

    V_nn = lattice.momentum_to_real_matrix(V_nn_q)
    V_nn = 0.5 * (V_nn + V_nn.T)

    q0 = lattice.q_idx_zero
    x0, p0 = Delta_R0[0], Delta_R0[1]
    h_uniform = x0 * (g - omega * u_q[q0]) - omega * p0 * v_q[q0]
    h_n = jnp.full((N,), h_uniform, dtype=jnp.float64)

    tr_G = Gamma_q[:, 0, 0] + Gamma_q[:, 1, 1]
    E_const = 0.25 * omega * N * (x0**2 + p0**2) + 0.25 * omega * jnp.sum(tr_G - 2.0)

    return {
        "t_dirs": t_dirs,
        "V_q": V_q,
        "U_eff_q": U_eff_q,
        "V_nn": V_nn,
        "h_n": h_n,
        "E_const": E_const,
    }


def _build_fast_matvec(
    lattice: PeriodicLattice,
    ops: _SectorOps,
    t_dirs: Array,
    V_nn: Array,
    h_n: Array,
    const_shift: Array,
    U: float | Array,
    A_vec: Array | None = None,
):
    """Build exact matrix-free `(D_dn, D_up)` matvec using sparse nearest-neighbor hops."""
    space = ops.space
    N = lattice.n_sites
    od, ou = space.occ_dn, space.occ_up

    V_sym = 0.5 * (V_nn + V_nn.T)
    e_dn = od @ h_n + 0.5 * jnp.sum((od @ V_sym) * od, axis=1)
    e_up = ou @ h_n + 0.5 * jnp.sum((ou @ V_sym) * ou, axis=1)
    cross = V_sym + U * jnp.eye(N, dtype=V_sym.dtype)
    diag = e_dn[:, None] + e_up[None, :] + (od @ cross @ ou.T) + const_shift

    pf = lattice.peierls_factors(A_vec)
    if lattice.is_dimer:
        dir_amps = jnp.array([-t_dirs[0] * pf[0], -t_dirs[0] * jnp.conj(pf[0])], dtype=jnp.complex128)
    else:
        dir_amps = (-t_dirs * pf).astype(jnp.complex128)

    src_dn, dst_dn, sgn_dn, didx_dn = ops.nn_dn
    src_up, dst_up, sgn_up, didx_up = ops.nn_up
    amp_dn = sgn_dn * dir_amps[didx_dn]
    amp_up = sgn_up * dir_amps[didx_up]

    def hopping_only(psi: Array) -> Array:
        out = jnp.zeros_like(psi, dtype=jnp.complex128)
        if src_dn.shape[0] > 0:
            out = out.at[dst_dn, :].add(psi[src_dn, :] * amp_dn[:, None])
        if src_up.shape[0] > 0:
            out = out.at[:, dst_up].add(psi[:, src_up] * amp_up[None, :])
        return out

    def matvec(psi: Array) -> Array:
        out = diag * psi
        if src_dn.shape[0] > 0:
            out = out.at[dst_dn, :].add(psi[src_dn, :] * amp_dn[:, None])
        if src_up.shape[0] > 0:
            out = out.at[:, dst_up].add(psi[:, src_up] * amp_up[None, :])
        return out

    return matvec, hopping_only


def build_weyl_effective_matvec(
    lattice: PeriodicLattice,
    state: HubbardHolsteinNGSED,
    *,
    U: float | Array,
    omega: float | Array,
    g: float | Array,
    t: float | Array = 1.0,
    A_vec: Array | None = None,
    dW_x: Array | None = None,
    dW_p: Array | None = None,
):
    r"""Build exact effective matvec via `WeylLangFirsov` + `vqs.exact_sector.ngsed_effective_matvec`.

    Subtracts the phonon zero-point energy $\tfrac{1}{2} N \omega_0$ so the energy matches $\omega_0 \sum_i a_i^\dagger a_i$.
    """
    N = lattice.n_sites
    weyl, Delta_R, Gamma_b = state.to_real_space_weyl_and_boson(lattice)
    t_bare = lattice.hopping_matrix(jnp.full((lattice.bond_dirs.shape[0],), t), A_vec=A_vec)
    K = omega * jnp.eye(N, dtype=jnp.float64)
    B_x = g * jnp.eye(N, dtype=jnp.float64)
    raw_mv = ngsed_effective_matvec(
        state.psi_e.space,
        Delta_R,
        Gamma_b,
        weyl,
        t_bare,
        K,
        K,
        B_x,
        U=U,
        dW_x=dW_x,
        dW_p=dW_p,
    )
    zpe = 0.5 * N * omega
    return lambda psi: raw_mv(psi) - zpe * psi


def _directed_bond_kinetic_from_rdm(
    lattice: PeriodicLattice,
    one_rdm: Array,
    A_vec: Array | None = None,
) -> Array:
    r"""Return real directed bond kinetic energies $K_{\mathbf{d}}$ from spin-summed 1-RDM $\rho_{ij} = \sum_\sigma \langle c_{i\sigma}^\dagger c_{j\sigma} \rangle$."""
    pf = lattice.peierls_factors(A_vec)
    if lattice.is_dimer:
        return jnp.array([2.0 * jnp.real(pf[0] * one_rdm[1, 0])], dtype=jnp.float64)
    N = lattice.n_sites
    src = jnp.arange(N, dtype=jnp.int32)
    vals = []
    for d_idx in range(lattice.bond_dirs.shape[0]):
        dst = jnp.asarray(lattice.neighbors[:, d_idx], dtype=jnp.int32)
        vals.append(jnp.real(pf[d_idx] * jnp.sum(one_rdm[dst, src])))
    return jnp.stack(vals)


def _directed_bond_kinetic(
    lattice: PeriodicLattice,
    ops: _SectorOps,
    psi: Array,
    A_vec: Array | None = None,
) -> Array:
    r"""Return real parts of $K_{\mathbf{d}} = \sum_{j,\sigma} e^{i \mathbf{A}\cdot\mathbf{d}} \langle c_{j+\mathbf{d},\sigma}^\dagger c_{j,\sigma}\rangle$ for each directed bond $\mathbf{d}$."""
    pf = lattice.peierls_factors(A_vec)
    vals = []
    for d_idx in range(len(ops.dir_hop_dn)):
        sd, dd, gd = ops.dir_hop_dn[d_idx]
        su, du, gu = ops.dir_hop_up[d_idx]
        v_dn = jnp.sum(jnp.conj(psi[dd, :]) * psi[sd, :] * gd[:, None]) if sd.shape[0] > 0 else 0.0
        v_up = jnp.sum(jnp.conj(psi[:, du]) * psi[:, su] * gu[None, :]) if su.shape[0] > 0 else 0.0
        k_val = jnp.real(pf[d_idx] * (v_dn + v_up))
        if lattice.is_dimer:
            # Single undirected bond has both 0->1 and 1->0 terms: 2 Re(e^{i A} <c_1† c_0>)
            k_val = 2.0 * k_val
        vals.append(k_val)
    return jnp.stack(vals)


def _density_and_spin_corrs(
    space: SpinSectorSpace, psi: Array
) -> tuple[Array, Array, Array, Array]:
    r"""Return `(nn_ij, ss_ij, n_d, m_z2)` in $O(D_\downarrow D_\uparrow)$ with zero `(D_dn, D_up, N)` allocations."""
    p = psi.real**2 + psi.imag**2
    p = p / jnp.sum(p)
    p_dn = jnp.sum(p, axis=1)
    p_up = jnp.sum(p, axis=0)
    od, ou = space.occ_dn, space.occ_up
    nn_dd = (od * p_dn[:, None]).T @ od
    nn_uu = (ou * p_up[:, None]).T @ ou
    nn_du = od.T @ p @ ou
    nn_ij = nn_dd + nn_uu + nn_du + nn_du.T
    ss_ij = nn_dd + nn_uu - nn_du - nn_du.T
    n_d = jnp.mean(jnp.diag(nn_du))
    n_bar = (space.n_dn + space.n_up) / space.n_sites
    m_z2 = n_bar - 2.0 * n_d
    return nn_ij, ss_ij, n_d, m_z2


def _dN_q_dt(lattice: PeriodicLattice, ops: _SectorOps, psi: Array, T_psi: Array) -> Array:
    r"""Exact time derivative $\mathrm{d}N(\mathbf{q})/\mathrm{d}t = 2\operatorname{Im}\langle\psi | N^{-1}\rho_{-\mathbf{q}} \rho_{\mathbf{q}} | T_{\mathrm{eff}} \psi\rangle$."""
    W = 2.0 * jnp.imag(jnp.conj(psi) * T_psi)  # real (D_dn, D_up)
    w_dn = jnp.sum(W, axis=1)
    w_up = jnp.sum(W, axis=0)
    od, ou = ops.space.occ_dn, ops.space.occ_up
    dC_dd = (od * w_dn[:, None]).T @ od
    dC_uu = (ou * w_up[:, None]).T @ ou
    dC_du = od.T @ W @ ou
    dC_ij = dC_dd + dC_uu + dC_du + dC_du.T
    return lattice.symmetrize_q(lattice.real_to_momentum_corr(dC_ij))


# ---------------------------------------------------------------------------
# Exact equilibrium phonon optimization & alternating Lanczos NGSED solver
# ---------------------------------------------------------------------------


def _optimize_phonons_equilibrium(
    lattice: PeriodicLattice,
    K_dirs: Array,
    N_q: Array,
    lam_init: Array,
    s_init: Array,
    *,
    omega: float,
    g: float,
    t: float = 1.0,
    max_inner: int = 80,
    tol: float = 1e-13,
) -> tuple[Array, Array, Array]:
    r"""Minimize variational phonon energy $E(\lambda_{\mathbf{q}}, s_{\mathbf{q}})$ at fixed electronic state `(K_dirs, N_q)`.

    Here $\Gamma_{\mathbf{q}} = \operatorname{diag}(s_{\mathbf{q}}^{-1}, s_{\mathbf{q}})$ with
    $s_{\mathbf{q}} = (\Gamma_{\mathbf{q}})_{11} > 0$ and $v_{\mathbf{q}} = 0$.
    Uses exact self-consistent fixed-point updates (`1910.01792` Eqs. 18–22) safeguarded
    with monotone energy backtracking so $E_{\mathrm{ph}}$ never increases.
    """
    N = lattice.n_sites
    q0 = lattice.q_idx_zero
    omc = lattice.one_minus_cos_qd  # (n_dirs, N)
    N_q_safe = jnp.maximum(N_q, 1e-12)
    lam_0 = g / omega

    def phonon_energy(lam: Array, s: Array) -> Array:
        exponents = (omc @ (lam**2 * s)) / N
        t_dirs = t * jnp.exp(-exponents)
        E_kin = -jnp.sum(t_dirs * K_dirs)
        V_q = 4.0 * g * lam - 2.0 * omega * lam**2
        E_int = -0.5 * jnp.sum(V_q * N_q)
        E_ph = 0.25 * omega * jnp.sum(s + 1.0 / s - 2.0)
        return E_kin + E_int + E_ph

    def fixed_point_target(lam: Array, s: Array) -> tuple[Array, Array]:
        exponents = (omc @ (lam**2 * s)) / N
        t_dirs = t * jnp.exp(-exponents)
        # α_q = (4/N) ∑_d t_d K_d (1 - cos(q·d))
        alpha_q = (4.0 / N) * ((t_dirs * K_dirs) @ omc)
        alpha_q = jnp.maximum(alpha_q, 0.0)
        lam_new = g / (omega + (alpha_q * s) / (4.0 * N_q_safe))
        lam_new = lam_new.at[q0].set(lam_0)
        lam_new = lattice.symmetrize_q(lam_new)
        s_new = 1.0 / jnp.sqrt(1.0 + (alpha_q * lam_new**2) / omega)
        s_new = s_new.at[q0].set(1.0)
        s_new = lattice.symmetrize_q(s_new)
        return lam_new, s_new

    lam = lattice.symmetrize_q(lam_init.at[q0].set(lam_0))
    s = lattice.symmetrize_q(jnp.clip(s_init, 1e-4, 1.0).at[q0].set(1.0))
    e_curr = phonon_energy(lam, s)

    def body(carry, _):
        lam_c, s_c, e_c, done = carry
        lam_fp, s_fp = fixed_point_target(lam_c, s_c)

        # Try full step, then damped steps 0.5, 0.25, 0.1 to guarantee strict monotonicity
        def try_mix(mix):
            l_try = (1.0 - mix) * lam_c + mix * lam_fp
            s_try = jnp.exp((1.0 - mix) * jnp.log(s_c) + mix * jnp.log(s_fp))
            return l_try, s_try, phonon_energy(l_try, s_try)

        l1, s1, e1 = try_mix(1.0)
        l2, s2, e2 = try_mix(0.5)
        l3, s3, e3 = try_mix(0.2)
        l4, s4, e4 = try_mix(0.05)

        es = jnp.array([e_c, e1, e2, e3, e4])
        ls = jnp.stack([lam_c, l1, l2, l3, l4])
        ss = jnp.stack([s_c, s1, s2, s3, s4])
        best = jnp.argmin(es)
        lam_n = jnp.where(done, lam_c, ls[best])
        s_n = jnp.where(done, s_c, ss[best])
        e_n = jnp.where(done, e_c, es[best])
        diff = jnp.maximum(jnp.max(jnp.abs(lam_n - lam_c)), jnp.max(jnp.abs(s_n - s_c)))
        now_done = done | ((diff < tol) & (jnp.abs(e_n - e_c) < tol))
        return (lam_n, s_n, e_n, now_done), None

    (lam_f, s_f, _, _), _ = jax.lax.scan(
        body, (lam, s, e_curr, jnp.asarray(False)), None, length=max_inner
    )

    Gamma_q = jnp.zeros((N, 2, 2), dtype=jnp.float64)
    Gamma_q = Gamma_q.at[:, 0, 0].set(1.0 / s_f).at[:, 1, 1].set(s_f)
    return lam_f, s_f, Gamma_q


def _lanczos_solve_restarted(
    matvec,
    psi_init: Array,
    *,
    m: int = 35,
    max_restarts: int = 3,
    tol: float = 1e-10,
) -> tuple[Array, Array]:
    """Two-pass $O(D)$-memory restarted Hermitian Lanczos ground state."""
    shape = psi_init.shape
    dim = psi_init.size
    m_eff = min(m, dim)

    def mv_flat(v: Array) -> Array:
        return matvec(v.reshape(shape)).ravel()

    v = psi_init.ravel()
    v = v / jnp.linalg.norm(v)
    e0 = jnp.asarray(0.0, dtype=jnp.float64)
    for _ in range(max_restarts):
        e0, v = lanczos_ground_state(mv_flat, v, m=m_eff)
        hv = mv_flat(v)
        e_ray = jnp.real(jnp.vdot(v, hv))
        res = jnp.linalg.norm(hv - e_ray * v)
        e0 = e_ray
        if float(res) < tol:
            break
    return e0, v.reshape(shape)


@lru_cache(maxsize=32)
def _get_equilibrium_kernels(lattice: PeriodicLattice, n_dn: int, n_up: int, lanczos_m: int):
    """Compile and cache JIT equilibrium Lanczos + phonon relaxation kernels per sector."""
    ops = _get_sector_ops(lattice, n_dn, n_up)
    space = ops.space
    shape = space.shape
    m_eff = min(lanczos_m, space.dim)
    N = lattice.n_sites

    @jax.jit
    def lanczos_pass(
        lam_q: Array,
        s_q: Array,
        U: Array,
        omega: Array,
        g: Array,
        t: Array,
        A_vec: Array,
        psi_in: Array,
    ) -> tuple[Array, Array, Array, Array, Array]:
        Gamma_q = jnp.zeros((N, 2, 2), dtype=jnp.float64)
        Gamma_q = Gamma_q.at[:, 0, 0].set(1.0 / s_q).at[:, 1, 1].set(s_q)
        v_q = jnp.zeros((N,), dtype=jnp.float64)
        Delta_R0 = jnp.zeros((2,), dtype=jnp.float64)
        params = effective_hamiltonian_params(
            lattice, lam_q, v_q, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t=t
        )
        mv, _ = _build_fast_matvec(
            lattice,
            ops,
            params["t_dirs"],
            params["V_nn"],
            params["h_n"],
            params["E_const"],
            U=U,
            A_vec=A_vec,
        )

        def mv_flat(v: Array) -> Array:
            return mv(v.reshape(shape)).ravel()

        v0 = psi_in.ravel()
        v0 = v0 / jnp.linalg.norm(v0)
        _, v_out = lanczos_ground_state(mv_flat, v0, m=m_eff)
        hv = mv_flat(v_out)
        e_ray = jnp.real(jnp.vdot(v_out, hv))
        res = jnp.linalg.norm(hv - e_ray * v_out)
        psi_out = v_out.reshape(shape)
        K_dirs = _directed_bond_kinetic(lattice, ops, psi_out, A_vec=A_vec)
        nn_ij, _, _, _ = _density_and_spin_corrs(space, psi_out)
        N_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(nn_ij))
        return e_ray, psi_out, res, K_dirs, N_q

    @jax.jit
    def phonon_opt(
        K_dirs: Array,
        N_q: Array,
        lam_q: Array,
        s_q: Array,
        omega: Array,
        g: Array,
        t: Array,
    ) -> tuple[Array, Array, Array]:
        return _optimize_phonons_equilibrium(
            lattice, K_dirs, N_q, lam_q, s_q, omega=omega, g=g, t=t, max_inner=100, tol=1e-14
        )

    @jax.jit
    def deflated_lanczos_pass(
        lam_q: Array,
        s_q: Array,
        U: Array,
        omega: Array,
        g: Array,
        t: Array,
        A_vec: Array,
        psi0: Array,
        shift: Array,
        v_in: Array,
    ) -> tuple[Array, Array, Array]:
        Gamma_q = jnp.zeros((N, 2, 2), dtype=jnp.float64)
        Gamma_q = Gamma_q.at[:, 0, 0].set(1.0 / s_q).at[:, 1, 1].set(s_q)
        v_q = jnp.zeros((N,), dtype=jnp.float64)
        Delta_R0 = jnp.zeros((2,), dtype=jnp.float64)
        params = effective_hamiltonian_params(
            lattice, lam_q, v_q, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t=t
        )
        mv, _ = _build_fast_matvec(
            lattice,
            ops,
            params["t_dirs"],
            params["V_nn"],
            params["h_n"],
            params["E_const"],
            U=U,
            A_vec=A_vec,
        )

        def mv_deflated_flat(v_f: Array) -> Array:
            v_m = v_f.reshape(shape)
            return (mv(v_m) + shift * jnp.vdot(psi0, v_m) * psi0).ravel()

        v_orth = v_in - jnp.vdot(psi0, v_in) * psi0
        v_orth = v_orth / jnp.linalg.norm(v_orth)
        _, v_out = lanczos_ground_state(mv_deflated_flat, v_orth.ravel(), m=m_eff)
        v_out_m = v_out.reshape(shape)
        v_out_m = v_out_m - jnp.vdot(psi0, v_out_m) * psi0
        v_out_m = v_out_m / jnp.linalg.norm(v_out_m)
        hv = mv(v_out_m)
        e1 = jnp.real(jnp.vdot(v_out_m, hv))
        res = jnp.linalg.norm(hv - e1 * v_out_m - jnp.vdot(psi0, hv) * psi0)
        return e1, v_out_m, res

    return lanczos_pass, phonon_opt, deflated_lanczos_pass


def _solve_ngsed_single_branch(
    lattice: PeriodicLattice,
    ops: _SectorOps,
    *,
    U: float,
    omega: float,
    g: float,
    t: float,
    A_vec: Array | None,
    lam_init: Array,
    s_init: Array,
    psi_init: Array,
    max_iter: int,
    tol: float,
    lanczos_m: int,
) -> tuple[HubbardHolsteinNGSED, list[float]]:
    N = lattice.n_sites
    q0 = lattice.q_idx_zero
    lam_lf = g / omega if omega > 0 else 0.0
    lam_q = lattice.symmetrize_q(lam_init.at[q0].set(lam_lf))
    s_q = lattice.symmetrize_q(s_init.at[q0].set(1.0))
    Gamma_q = jnp.zeros((N, 2, 2), dtype=jnp.float64)
    Gamma_q = Gamma_q.at[:, 0, 0].set(1.0 / s_q).at[:, 1, 1].set(s_q)
    Delta_R0 = jnp.zeros((2,), dtype=jnp.float64)

    lanczos_pass, phonon_opt, _ = _get_equilibrium_kernels(
        lattice, ops.space.n_dn, ops.space.n_up, lanczos_m
    )
    U_j = jnp.asarray(U, dtype=jnp.float64)
    om_j = jnp.asarray(omega, dtype=jnp.float64)
    g_j = jnp.asarray(g, dtype=jnp.float64)
    t_j = jnp.asarray(t, dtype=jnp.float64)
    A_j = jnp.zeros((lattice.dim,), dtype=jnp.float64) if A_vec is None else jnp.asarray(A_vec, dtype=jnp.float64)

    psi = psi_init / jnp.linalg.norm(psi_init)
    history: list[float] = []
    prev_e = float("inf")

    for it in range(max_iter):
        restarts = 3 if it == 0 else 2
        e0 = jnp.asarray(0.0, dtype=jnp.float64)
        K_dirs = jnp.zeros((lattice.bond_dirs.shape[0],), dtype=jnp.float64)
        N_q = jnp.zeros((N,), dtype=jnp.float64)
        for _ in range(restarts):
            e0, psi, res, K_dirs, N_q = lanczos_pass(lam_q, s_q, U_j, om_j, g_j, t_j, A_j, psi)
            if float(res) < 1e-12:
                break
        e_val = float(e0)
        history.append(e_val)

        if abs(g) < 1e-15:
            break

        lam_new, s_new, Gamma_new = phonon_opt(K_dirs, N_q, lam_q, s_q, om_j, g_j, t_j)

        d_lam = float(jnp.max(jnp.abs(lam_new - lam_q)))
        d_s = float(jnp.max(jnp.abs(s_new - s_q)))
        d_e = abs(e_val - prev_e)

        lam_q, s_q, Gamma_q = lam_new, s_new, Gamma_new
        prev_e = e_val

        if it >= 1 and d_e < tol and d_lam < 1e-10 and d_s < 1e-10:
            for _ in range(2):
                e_final, psi, res, K_f, N_f = lanczos_pass(lam_q, s_q, U_j, om_j, g_j, t_j, A_j, psi)
                if float(res) < 1e-12:
                    break
            lam_q, s_q, Gamma_q = phonon_opt(K_f, N_f, lam_q, s_q, om_j, g_j, t_j)
            history[-1] = float(e_final)
            break

    state = HubbardHolsteinNGSED(
        psi_e=ExactKet(psi, ops.space).retract(),
        lam_q=lam_q,
        phi_q=jnp.zeros((N,), dtype=jnp.float64),
        Gamma_q=Gamma_q,
        Delta_R0=Delta_R0,
    )
    return state, history


def _solve_ngsed_backend_single_branch(
    lattice: PeriodicLattice,
    backend: MatterBackend,
    *,
    n_dn: int,
    n_up: int,
    U: float,
    omega: float,
    g: float,
    t: float,
    A_vec: Array | None,
    lam_init: Array,
    s_init: Array,
    matter_init: Any,
    max_iter: int,
    tol: float,
) -> tuple[HubbardHolsteinNGSState, list[float]]:
    r"""Alternating `MatterBackend.solve_ground` $\leftrightarrow$ exact equilibrium phonon solver."""
    N = lattice.n_sites
    q0 = lattice.q_idx_zero
    lam_lf = g / omega if omega > 0 else 0.0
    lam_q = lattice.symmetrize_q(lam_init.at[q0].set(lam_lf))
    s_q = lattice.symmetrize_q(s_init.at[q0].set(1.0))
    Gamma_q = jnp.zeros((N, 2, 2), dtype=jnp.float64)
    Gamma_q = Gamma_q.at[:, 0, 0].set(1.0 / s_q).at[:, 1, 1].set(s_q)
    Delta_R0 = jnp.zeros((2,), dtype=jnp.float64)
    v_zero = jnp.zeros((N,), dtype=jnp.float64)

    matter_state = matter_init
    history: list[float] = []
    prev_e = float("inf")
    matter_tol = min(tol, 1e-10)

    for it in range(max_iter):
        params = effective_hamiltonian_params(
            lattice, lam_q, v_zero, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t=t
        )
        H_eff = EffectiveHubbardHamiltonian.from_ngsed_params(
            lattice, params, U=U, A_vec=A_vec
        )
        matter_state, mom = backend.solve_ground(
            H_eff, tol=matter_tol, init_state=matter_state
        )
        e_val = float(mom.energy)
        history.append(e_val)

        if abs(g) < 1e-15:
            break

        K_dirs = _directed_bond_kinetic_from_rdm(lattice, mom.one_rdm, A_vec=A_vec)
        N_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(mom.density_density))
        lam_new, s_new, Gamma_new = _optimize_phonons_equilibrium(
            lattice, K_dirs, N_q, lam_q, s_q, omega=omega, g=g, t=t, max_inner=100, tol=1e-14
        )

        d_lam = float(jnp.max(jnp.abs(lam_new - lam_q)))
        d_s = float(jnp.max(jnp.abs(s_new - s_q)))
        d_e = abs(e_val - prev_e)

        lam_q, s_q, Gamma_q = lam_new, s_new, Gamma_new
        prev_e = e_val

        if it >= 1 and d_e < tol and d_lam < 1e-9 and d_s < 1e-9:
            params_f = effective_hamiltonian_params(
                lattice, lam_q, v_zero, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t=t
            )
            H_eff_f = EffectiveHubbardHamiltonian.from_ngsed_params(
                lattice, params_f, U=U, A_vec=A_vec
            )
            matter_state, mom_f = backend.solve_ground(
                H_eff_f, tol=matter_tol, init_state=matter_state
            )
            K_f = _directed_bond_kinetic_from_rdm(lattice, mom_f.one_rdm, A_vec=A_vec)
            N_f = lattice.symmetrize_q(lattice.real_to_momentum_corr(mom_f.density_density))
            lam_q, s_q, Gamma_q = _optimize_phonons_equilibrium(
                lattice, K_f, N_f, lam_q, s_q, omega=omega, g=g, t=t, max_inner=100, tol=1e-14
            )
            history[-1] = float(mom_f.energy)
            break

    state = HubbardHolsteinNGSState(
        matter_state=matter_state,
        u_q=lam_q,
        v_q=v_zero,
        Gamma_q=Gamma_q,
        Delta_R0=Delta_R0,
        lattice=lattice,
        n_dn=n_dn,
        n_up=n_up,
    )
    return state, history


def solve_ngsed_ground(
    lattice: PeriodicLattice,
    n_up: int,
    n_dn: int,
    U: float,
    omega: float,
    g: float,
    *,
    t: float = 1.0,
    A_vec: Array | None = None,
    max_iter: int = 120,
    tol: float = 1e-11,
    lanczos_m: int = 38,
    init_state: HubbardHolsteinNGSED | HubbardHolsteinNGSState | None = None,
    init_lam_frac: float | None = None,
    multi_start: bool = True,
    seed: int = 42,
    return_history: bool = False,
    backend: MatterBackend | None = None,
):
    r"""Solve equilibrium Hubbard–Holstein NGSED / NGSMPS ground state (`1910.01792` Eqs. 11–22).

    When `backend is None` (default), runs the pure-JAX JIT two-pass Lanczos
    path and returns `HubbardHolsteinNGSED`. When a `MatterBackend` is provided
    (e.g. `ExactMatterBackend` or `flowngs.tn.QuimbMPSBackend`), alternates
    `backend.solve_ground(H_eff)` with FlowNGS's monotone phonon optimizer and
    returns `HubbardHolsteinNGSState`.
    """
    if backend is not None:
        N = lattice.n_sites
        lam_lf = g / omega if omega > 0 else 0.0
        if abs(g) < 1e-15:
            lam_q = jnp.zeros((N,), dtype=jnp.float64)
            s_q = jnp.ones((N,), dtype=jnp.float64)
            m_init = None
            if isinstance(init_state, HubbardHolsteinNGSState):
                m_init = init_state.matter_state
            elif isinstance(init_state, HubbardHolsteinNGSED):
                m_init = init_state.psi_e
            st, hist = _solve_ngsed_backend_single_branch(
                lattice,
                backend,
                n_dn=n_dn,
                n_up=n_up,
                U=U,
                omega=omega,
                g=0.0,
                t=t,
                A_vec=A_vec,
                lam_init=lam_q,
                s_init=s_q,
                matter_init=m_init,
                max_iter=2,
                tol=tol,
            )
            return (st, hist) if return_history else st

        if init_state is not None:
            s0 = jnp.clip(init_state.Gamma_q[:, 1, 1], 1e-4, 1.0)
            m_init = (
                init_state.matter_state
                if isinstance(init_state, HubbardHolsteinNGSState)
                else init_state.psi_e
            )
            st, hist = _solve_ngsed_backend_single_branch(
                lattice,
                backend,
                n_dn=n_dn,
                n_up=n_up,
                U=U,
                omega=omega,
                g=g,
                t=t,
                A_vec=A_vec,
                lam_init=init_state.u_q,
                s_init=s0,
                matter_init=m_init,
                max_iter=max_iter,
                tol=tol,
            )
            return (st, hist) if return_history else st

        if init_lam_frac is not None or not multi_start:
            frac = 0.5 if init_lam_frac is None else float(init_lam_frac)
            lam0 = jnp.full((N,), frac * lam_lf, dtype=jnp.float64)
            s0 = jnp.ones((N,), dtype=jnp.float64)
            st, hist = _solve_ngsed_backend_single_branch(
                lattice,
                backend,
                n_dn=n_dn,
                n_up=n_up,
                U=U,
                omega=omega,
                g=g,
                t=t,
                A_vec=A_vec,
                lam_init=lam0,
                s_init=s0,
                matter_init=None,
                max_iter=max_iter,
                tol=tol,
            )
            return (st, hist) if return_history else st

        best_st: HubbardHolsteinNGSState | None = None
        best_hist: list[float] = []
        best_e = float("inf")
        for frac in (0.05, 0.95):
            lam0 = jnp.full((N,), frac * lam_lf, dtype=jnp.float64)
            s0 = jnp.ones((N,), dtype=jnp.float64)
            st_b, hist_b = _solve_ngsed_backend_single_branch(
                lattice,
                backend,
                n_dn=n_dn,
                n_up=n_up,
                U=U,
                omega=omega,
                g=g,
                t=t,
                A_vec=A_vec,
                lam_init=lam0,
                s_init=s0,
                matter_init=None,
                max_iter=max_iter,
                tol=tol,
            )
            if hist_b[-1] < best_e:
                best_e = hist_b[-1]
                best_st = st_b
                best_hist = hist_b
        assert best_st is not None
        return (best_st, best_hist) if return_history else best_st

    ops = _get_sector_ops(lattice, n_dn, n_up)
    N = lattice.n_sites
    rng = np.random.default_rng(seed)
    psi_rand = jnp.asarray(
        rng.normal(size=ops.space.shape), dtype=jnp.complex128
    )
    psi_rand = psi_rand / jnp.linalg.norm(psi_rand)

    lam_lf = g / omega if omega > 0 else 0.0

    # Pure Hubbard limit (g == 0): single Lanczos solve, trivial vacuum phonons
    if abs(g) < 1e-15:
        lam_q = jnp.zeros((N,), dtype=jnp.float64)
        s_q = jnp.ones((N,), dtype=jnp.float64)
        st, hist = _solve_ngsed_single_branch(
            lattice,
            ops,
            U=U,
            omega=omega,
            g=0.0,
            t=t,
            A_vec=A_vec,
            lam_init=lam_q,
            s_init=s_q,
            psi_init=psi_rand if init_state is None else init_state.psi_e.psi,
            max_iter=2,
            tol=tol,
            lanczos_m=lanczos_m,
        )
        return (st, hist) if return_history else st

    if init_state is not None:
        s0 = jnp.clip(init_state.Gamma_q[:, 1, 1], 1e-4, 1.0)
        # Add tiny deterministic perturbation so Lanczos cannot stay stuck in a wrong symmetry sector
        psi0 = init_state.psi_e.psi + 1e-3 * psi_rand
        psi0 = psi0 / jnp.linalg.norm(psi0)
        st, hist = _solve_ngsed_single_branch(
            lattice,
            ops,
            U=U,
            omega=omega,
            g=g,
            t=t,
            A_vec=A_vec,
            lam_init=init_state.u_q,
            s_init=s0,
            psi_init=psi0,
            max_iter=max_iter,
            tol=tol,
            lanczos_m=lanczos_m,
        )
        return (st, hist) if return_history else st

    if init_lam_frac is not None or not multi_start:
        frac = 0.5 if init_lam_frac is None else float(init_lam_frac)
        lam0 = jnp.full((N,), frac * lam_lf, dtype=jnp.float64)
        s0 = jnp.ones((N,), dtype=jnp.float64)
        st, hist = _solve_ngsed_single_branch(
            lattice,
            ops,
            U=U,
            omega=omega,
            g=g,
            t=t,
            A_vec=A_vec,
            lam_init=lam0,
            s_init=s0,
            psi_init=psi_rand,
            max_iter=max_iter,
            tol=tol,
            lanczos_m=lanczos_m,
        )
        return (st, hist) if return_history else st

    # Multi-start over weak-polaron (AFM/metal) and strong-polaron (CDW/LF) basins
    best_st = None
    best_hist: list[float] = []
    best_e = float("inf")
    for frac in (0.05, 0.95):
        lam0 = jnp.full((N,), frac * lam_lf, dtype=jnp.float64)
        s0 = jnp.ones((N,), dtype=jnp.float64)
        st_b, hist_b = _solve_ngsed_single_branch(
            lattice,
            ops,
            U=U,
            omega=omega,
            g=g,
            t=t,
            A_vec=A_vec,
            lam_init=lam0,
            s_init=s0,
            psi_init=psi_rand,
            max_iter=max_iter,
            tol=tol,
            lanczos_m=lanczos_m,
        )
        e_b = hist_b[-1]
        if e_b < best_e:
            best_e = e_b
            best_st = st_b
            best_hist = hist_b

    assert best_st is not None
    return (best_st, best_hist) if return_history else best_st


def ngsed_excitation_gap(
    lattice: PeriodicLattice,
    state: HubbardHolsteinNGSED,
    *,
    U: float,
    omega: float,
    g: float,
    t: float = 1.0,
    A_vec: Array | None = None,
    lanczos_m: int = 40,
    seed: int = 123,
) -> float:
    r"""Compute exact first electronic excitation gap $\Delta E = E_1 - E_0$ of $H_{\mathrm{eff}}$ via deflated Lanczos."""
    space = state.psi_e.space
    _, _, deflated_pass = _get_equilibrium_kernels(lattice, space.n_dn, space.n_up, lanczos_m)
    s_q = jnp.clip(state.Gamma_q[:, 1, 1], 1e-4, 1.0)
    obs = ngsed_observables(lattice, state, U=U, omega=omega, g=g, t=t, A_vec=A_vec)
    e0 = float(obs["E"])
    shift = jnp.asarray(200.0 + 10.0 * abs(e0) + 10.0 * abs(U) + 10.0 * lattice.n_sites, dtype=jnp.float64)
    rng = np.random.default_rng(seed)
    v = jnp.asarray(rng.normal(size=space.shape), dtype=jnp.complex128)
    U_j = jnp.asarray(U, dtype=jnp.float64)
    om_j = jnp.asarray(omega, dtype=jnp.float64)
    g_j = jnp.asarray(g, dtype=jnp.float64)
    t_j = jnp.asarray(t, dtype=jnp.float64)
    A_j = jnp.zeros((lattice.dim,), dtype=jnp.float64) if A_vec is None else jnp.asarray(A_vec, dtype=jnp.float64)
    e1 = jnp.asarray(e0, dtype=jnp.float64)
    for _ in range(3):
        e1, v, res = deflated_pass(state.u_q, s_q, U_j, om_j, g_j, t_j, A_j, state.psi_e.psi, shift, v)
        if float(res) < 1e-9:
            break
    return max(0.0, float(e1) - e0)


# ---------------------------------------------------------------------------
# Kählerized real-time TD-NGSED propagator (2101.03495 Eqs. A1–A25)
# ---------------------------------------------------------------------------


def _td_ngsed_rhs_with_hpsi(
    lattice: PeriodicLattice,
    ops: _SectorOps,
    psi: Array,
    u_q: Array,
    v_q: Array,
    Gamma_q: Array,
    Delta_R0: Array,
    *,
    U: float,
    omega: float,
    g: float,
    t_hop: float,
    A_vec: Array | None,
):
    r"""Single-matvec evaluation of $(H_{\mathrm{rot}} |\psi\rangle,\, \dot{u}_{\mathbf{q}},\, \dot{v}_{\mathbf{q}},\, \dot{\Gamma}_{\mathbf{q}},\, \dot{\Delta}_{R,0},\, \text{params}_{\mathrm{rot}})$."""
    N = lattice.n_sites
    q0 = lattice.q_idx_zero
    omc = lattice.one_minus_cos_qd
    n_bar = (ops.space.n_dn + ops.space.n_up) / N
    space = ops.space

    # Effective hopping t_dirs (depends only on u_q, v_q, Gamma_q)
    wgw = _w_gamma_w(u_q, v_q, Gamma_q)
    t_dirs = jnp.asarray(t_hop, dtype=jnp.float64) * jnp.exp(-(omc @ wgw) / N)

    # Single nearest-neighbor hopping matvec T_eff |ψ⟩
    pf = lattice.peierls_factors(A_vec)
    if lattice.is_dimer:
        dir_amps = jnp.array([-t_dirs[0] * pf[0], -t_dirs[0] * jnp.conj(pf[0])], dtype=jnp.complex128)
    else:
        dir_amps = (-t_dirs * pf).astype(jnp.complex128)
    src_dn, dst_dn, sgn_dn, didx_dn = ops.nn_dn
    src_up, dst_up, sgn_up, didx_up = ops.nn_up
    amp_dn = sgn_dn * dir_amps[didx_dn]
    amp_up = sgn_up * dir_amps[didx_up]

    T_psi = jnp.zeros_like(psi, dtype=jnp.complex128)
    if src_dn.shape[0] > 0:
        T_psi = T_psi.at[dst_dn, :].add(psi[src_dn, :] * amp_dn[:, None])
    if src_up.shape[0] > 0:
        T_psi = T_psi.at[:, dst_up].add(psi[:, src_up] * amp_up[None, :])

    dN_q = _dN_q_dt(lattice, ops, psi, T_psi)
    K_dirs = _directed_bond_kinetic(lattice, ops, psi, A_vec=A_vec)
    nn_ij, _, _, _ = _density_and_spin_corrs(space, psi)
    N_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(nn_ij))
    N_q_safe = jnp.maximum(N_q, 1e-12)

    alpha_q = lattice.symmetrize_q((4.0 / N) * ((t_dirs * K_dirs) @ omc))

    # Phonon covariance EOM: Γ̇_q = Σ h_q Γ_q - Γ_q h_q Σ
    w0, w1 = v_q, -u_q
    h00 = omega + alpha_q * w0 * w0
    h01 = alpha_q * w0 * w1
    h11 = omega + alpha_q * w1 * w1
    G00, G01, G11 = Gamma_q[:, 0, 0], Gamma_q[:, 0, 1], Gamma_q[:, 1, 1]
    M00 = h01 * G00 + h11 * G01
    M01 = h01 * G01 + h11 * G11
    M10 = -h00 * G00 - h01 * G01
    M11 = -h00 * G01 - h01 * G11
    dGamma_q = jnp.zeros_like(Gamma_q)
    dGamma_q = (
        dGamma_q.at[:, 0, 0]
        .set(2.0 * M00)
        .at[:, 0, 1]
        .set(M01 + M10)
        .at[:, 1, 0]
        .set(M01 + M10)
        .at[:, 1, 1]
        .set(2.0 * M11)
    )
    dGamma_q = lattice.symmetrize_q(dGamma_q)

    # Cartesian polaron EOMs for q != 0
    du_q = (
        omega * v_q
        + (alpha_q / (4.0 * N_q_safe)) * (G00 * v_q - G01 * u_q)
        - (dN_q / (2.0 * N_q_safe)) * u_q
    )
    dv_q = (
        g
        - omega * u_q
        - (alpha_q / (4.0 * N_q_safe)) * (G11 * u_q - G01 * v_q)
        - (dN_q / (2.0 * N_q_safe)) * v_q
    )
    active = (jnp.arange(N) != q0) & (N_q > 1e-12)
    du_q = lattice.symmetrize_q(jnp.where(active, du_q, 0.0))
    dv_q = lattice.symmetrize_q(jnp.where(active, dv_q, 0.0))

    # Uniform q = 0 displacement EOM
    x0, p0 = Delta_R0[0], Delta_R0[1]
    dx0 = omega * (p0 - 2.0 * n_bar * v_q[q0])
    dp0 = -omega * (x0 - 2.0 * n_bar * u_q[q0]) - 2.0 * g * n_bar
    dDelta_R0 = jnp.array([dx0, dp0], dtype=jnp.float64)

    # Single V_nn evaluation including gauge connection +2(u_q dv_q - v_q du_q)
    V_q = 4.0 * g * u_q - 2.0 * omega * (u_q**2 + v_q**2)
    V_nn = lattice.momentum_to_real_matrix(-V_q + 2.0 * (u_q * dv_q - v_q * du_q))
    V_sym = 0.5 * (V_nn + V_nn.T)
    h_uniform = x0 * (g - omega * u_q[q0]) - omega * p0 * v_q[q0]
    h_n = jnp.full((N,), h_uniform, dtype=jnp.float64)
    E_const = 0.25 * omega * N * (x0**2 + p0**2) + 0.25 * omega * jnp.sum(G00 + G11 - 2.0)

    # Apply diagonal part of H_rot and combine with already-computed T_psi!
    od, ou = space.occ_dn, space.occ_up
    e_dn = od @ h_n + 0.5 * jnp.sum((od @ V_sym) * od, axis=1)
    e_up = ou @ h_n + 0.5 * jnp.sum((ou @ V_sym) * ou, axis=1)
    cross = V_sym + U * jnp.eye(N, dtype=V_sym.dtype)
    diag = e_dn[:, None] + e_up[None, :] + (od @ cross @ ou.T) + E_const
    hpsi_rot = diag * psi + T_psi

    params_rot = {
        "t_dirs": t_dirs,
        "V_nn": V_sym,
        "h_n": h_n,
        "E_const": E_const,
    }
    return hpsi_rot, du_q, dv_q, dGamma_q, dDelta_R0, params_rot


def _td_ngsed_rhs(
    lattice: PeriodicLattice,
    ops: _SectorOps,
    psi: Array,
    u_q: Array,
    v_q: Array,
    Gamma_q: Array,
    Delta_R0: Array,
    *,
    U: float,
    omega: float,
    g: float,
    t_hop: float,
    A_vec: Array | None,
):
    r"""Evaluate exact Kählerized TD-NGSED derivatives $(\dot{u}_{\mathbf{q}},\, \dot{v}_{\mathbf{q}},\, \dot{\Gamma}_{\mathbf{q}},\, \dot{\Delta}_{R,0})$ and $H_{\mathrm{rot}}$ parameters."""
    _, du_q, dv_q, dGamma_q, dDelta_R0, params_rot = _td_ngsed_rhs_with_hpsi(
        lattice, ops, psi, u_q, v_q, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t_hop=t_hop, A_vec=A_vec
    )
    return du_q, dv_q, dGamma_q, dDelta_R0, params_rot


@lru_cache(maxsize=32)
def _get_boson_wlf_rhs_kernel(lattice: PeriodicLattice, n_dn: int, n_up: int):
    """Compile and cache pure-JAX Kählerized TD-NGSED boson/WLF RHS from `MatterMoments`."""
    N = lattice.n_sites
    q0 = lattice.q_idx_zero
    omc = lattice.one_minus_cos_qd
    n_bar = (n_dn + n_up) / N
    q_idx = jnp.arange(N)

    @jax.jit
    def kernel(one_rdm, density_density, dC_ij, u_q, v_q, Gamma_q, Delta_R0, U, omega, g, t_hop, A_vec):
        wgw = _w_gamma_w(u_q, v_q, Gamma_q)
        t_dirs = t_hop * jnp.exp(-(omc @ wgw) / N)

        K_dirs = _directed_bond_kinetic_from_rdm(lattice, one_rdm, A_vec=A_vec)
        N_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(density_density))
        N_q_safe = jnp.maximum(N_q, 1e-12)
        dN_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(dC_ij))

        alpha_q = lattice.symmetrize_q((4.0 / N) * ((t_dirs * K_dirs) @ omc))

        w0, w1 = v_q, -u_q
        h00 = omega + alpha_q * w0 * w0
        h01 = alpha_q * w0 * w1
        h11 = omega + alpha_q * w1 * w1
        G00, G01, G11 = Gamma_q[:, 0, 0], Gamma_q[:, 0, 1], Gamma_q[:, 1, 1]
        M00 = h01 * G00 + h11 * G01
        M01 = h01 * G01 + h11 * G11
        M10 = -h00 * G00 - h01 * G01
        M11 = -h00 * G01 - h01 * G11
        dGamma_q = jnp.zeros_like(Gamma_q)
        dGamma_q = (
            dGamma_q.at[:, 0, 0]
            .set(2.0 * M00)
            .at[:, 0, 1]
            .set(M01 + M10)
            .at[:, 1, 0]
            .set(M01 + M10)
            .at[:, 1, 1]
            .set(2.0 * M11)
        )
        dGamma_q = lattice.symmetrize_q(dGamma_q)

        du_q = (
            omega * v_q
            + (alpha_q / (4.0 * N_q_safe)) * (G00 * v_q - G01 * u_q)
            - (dN_q / (2.0 * N_q_safe)) * u_q
        )
        dv_q = (
            g
            - omega * u_q
            - (alpha_q / (4.0 * N_q_safe)) * (G11 * u_q - G01 * v_q)
            - (dN_q / (2.0 * N_q_safe)) * v_q
        )
        active = (q_idx != q0) & (N_q > 1e-12)
        du_q = lattice.symmetrize_q(jnp.where(active, du_q, 0.0))
        dv_q = lattice.symmetrize_q(jnp.where(active, dv_q, 0.0))

        x0, p0 = Delta_R0[0], Delta_R0[1]
        dx0 = omega * (p0 - 2.0 * n_bar * v_q[q0])
        dp0 = -omega * (x0 - 2.0 * n_bar * u_q[q0]) - 2.0 * g * n_bar
        dDelta_R0 = jnp.array([dx0, dp0], dtype=jnp.float64)

        params_rot = effective_hamiltonian_params(
            lattice, u_q, v_q, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t=t_hop, du_q=du_q, dv_q=dv_q
        )
        h_conn_shift = p0 * du_q[q0] - x0 * dv_q[q0]
        t_mat = lattice.hopping_matrix(params_rot["t_dirs"], A_vec=A_vec)
        V_nn = 0.5 * (params_rot["V_nn"] + params_rot["V_nn"].T)
        h_n = params_rot["h_n"] + h_conn_shift
        E_const = params_rot["E_const"]
        return du_q, dv_q, dGamma_q, dDelta_R0, t_mat, h_n, V_nn, E_const

    return kernel


def _boson_wlf_rhs_from_moments(
    lattice: PeriodicLattice,
    n_dn: int,
    n_up: int,
    mom: MatterMoments,
    dC_ij: Array,
    u_q: Array,
    v_q: Array,
    Gamma_q: Array,
    Delta_R0: Array,
    *,
    U: float,
    omega: float,
    g: float,
    t_hop: float,
    A_vec: Array | None,
) -> tuple[Array, Array, Array, Array, EffectiveHubbardHamiltonian]:
    r"""Evaluate exact Kählerized TD-NGSED boson/WLF derivatives and rotating-frame `EffectiveHubbardHamiltonian` from `MatterMoments`."""
    kernel = _get_boson_wlf_rhs_kernel(lattice, n_dn, n_up)
    A_j = (
        jnp.zeros((lattice.dim,), dtype=jnp.float64)
        if A_vec is None
        else jnp.asarray(A_vec, dtype=jnp.float64)
    )
    U_j = jnp.asarray(U, dtype=jnp.float64)
    du_q, dv_q, dGamma_q, dDelta_R0, t_mat, h_n, V_nn, E_const = kernel(
        jnp.asarray(mom.one_rdm, dtype=jnp.complex128),
        jnp.asarray(mom.density_density, dtype=jnp.float64),
        jnp.asarray(dC_ij, dtype=jnp.float64),
        u_q,
        v_q,
        Gamma_q,
        Delta_R0,
        U_j,
        jnp.asarray(omega, dtype=jnp.float64),
        jnp.asarray(g, dtype=jnp.float64),
        jnp.asarray(t_hop, dtype=jnp.float64),
        A_j,
    )
    H_rot = EffectiveHubbardHamiltonian(
        t_mat=t_mat,
        U=U_j,
        h_n=h_n,
        V_nn=V_nn,
        const_shift=E_const,
        peierls_omega=None,
    )
    return du_q, dv_q, dGamma_q, dDelta_R0, H_rot


def _combine_effective_hamiltonians(
    w1: float,
    H1: EffectiveHubbardHamiltonian,
    w2: float,
    H2: EffectiveHubbardHamiltonian,
) -> EffectiveHubbardHamiltonian:
    """Form linear combination `w1 * H1 + w2 * H2` for CF4 Magnus stages."""
    return EffectiveHubbardHamiltonian(
        t_mat=w1 * H1.t_mat + w2 * H2.t_mat,
        U=w1 * H1.U + w2 * H2.U,
        h_n=w1 * H1.h_n + w2 * H2.h_n,
        V_nn=w1 * H1.V_nn + w2 * H2.V_nn,
        const_shift=w1 * H1.const_shift + w2 * H2.const_shift,
        peierls_omega=None,
    )


def _evolve_td_ngsed_backend(
    lattice: PeriodicLattice,
    state0: HubbardHolsteinNGSState | HubbardHolsteinNGSED,
    backend: MatterBackend,
    *,
    U: float,
    omega: float,
    g: float,
    A_fn: Callable[[Array | float], Array] | None,
    t: float,
    t0: float,
    dt: float,
    n_steps: int,
    observe: Callable[[Array, HubbardHolsteinNGSState], object] | None,
    stride: int,
    integrator: str,
    gl4_iters: int,
):
    r"""Backend-agnostic real-time TD-NGSED / TD-NGSMPS propagator (`strang` or `krylov` CF4-GL4)."""
    N = lattice.n_sites
    if isinstance(state0, HubbardHolsteinNGSState):
        m_cur = state0.matter_state
        n_dn, n_up = state0.n_dn, state0.n_up
    else:
        m_cur = state0.psi_e
        n_dn, n_up = state0.psi_e.space.n_dn, state0.psi_e.space.n_up

    u_cur = jnp.asarray(state0.u_q, dtype=jnp.float64)
    v_cur = jnp.asarray(state0.v_q, dtype=jnp.float64)
    G_cur = jnp.asarray(state0.Gamma_q, dtype=jnp.float64)
    R_cur = jnp.asarray(state0.Delta_R0, dtype=jnp.float64)

    if A_fn is None:
        def A_eval(_t):
            return jnp.zeros((lattice.dim,), dtype=jnp.float64)
    else:
        A_eval = A_fn

    def _pack(m_st, u_q, v_q, Gamma_q, Delta_R0) -> HubbardHolsteinNGSState:
        return HubbardHolsteinNGSState(
            matter_state=m_st,
            u_q=u_q,
            v_q=v_q,
            Gamma_q=Gamma_q,
            Delta_R0=Delta_R0,
            lattice=lattice,
            n_dn=n_dn,
            n_up=n_up,
        )

    def _hop_ham(u_q, v_q, Gamma_q, A_vec) -> EffectiveHubbardHamiltonian:
        wgw = _w_gamma_w(u_q, v_q, Gamma_q)
        t_dirs = jnp.asarray(t, dtype=jnp.float64) * jnp.exp(
            -(lattice.one_minus_cos_qd @ wgw) / N
        )
        t_mat = lattice.hopping_matrix(t_dirs, A_vec=A_vec)
        return EffectiveHubbardHamiltonian(
            t_mat=t_mat,
            U=jnp.asarray(0.0, dtype=jnp.float64),
            h_n=jnp.zeros((N,), dtype=jnp.float64),
            V_nn=jnp.zeros((N, N), dtype=jnp.float64),
            const_shift=jnp.asarray(0.0, dtype=jnp.float64),
            peierls_omega=None,
        )

    def _eval_rhs(m_st, mom, u_q, v_q, Gamma_q, Delta_R0, A_vec):
        dC_ij = backend.density_density_time_derivative(
            m_st, _hop_ham(u_q, v_q, Gamma_q, A_vec)
        )
        return _boson_wlf_rhs_from_moments(
            lattice,
            n_dn,
            n_up,
            mom,
            dC_ij,
            u_q,
            v_q,
            Gamma_q,
            Delta_R0,
            U=U,
            omega=omega,
            g=g,
            t_hop=t,
            A_vec=A_vec,
        )

    s3_6 = math.sqrt(3.0) / 6.0
    c1 = 0.5 - s3_6
    c2 = 0.5 + s3_6
    a11 = 0.25
    a12 = 0.25 - s3_6
    a21 = 0.25 + s3_6
    a22 = 0.25

    def _boson_gl4_half_step(m_st, mom, u_in, v_in, G_in, R_in, t_start, h_dt):
        """Symplectic 2-stage GL4 update of `(u_q, v_q, Gamma_q, Delta_R0)` at fixed matter state."""
        t1 = t_start + c1 * h_dt
        t2 = t_start + c2 * h_dt
        A0, A1, A2 = A_eval(t_start), A_eval(t1), A_eval(t2)

        # Compute dC_ij at t1 and t2 via hopping reference (exact for frozen m_st!)
        # Note: for isotropic lattices dC_ij scales linearly with t_dirs; evaluating
        # directly at the stage parameters keeps it exact for anisotropic/driven lattices too.
        du0, dv0, dG0, dR0, _ = _eval_rhs(m_st, mom, u_in, v_in, G_in, R_in, A0)
        u1 = u_in + c1 * h_dt * du0
        v1 = v_in + c1 * h_dt * dv0
        G1 = G_in + c1 * h_dt * dG0
        R1 = R_in + c1 * h_dt * dR0
        u2 = u_in + c2 * h_dt * du0
        v2 = v_in + c2 * h_dt * dv0
        G2 = G_in + c2 * h_dt * dG0
        R2 = R_in + c2 * h_dt * dR0

        # Evaluate dC_ij once per stage using midpoint hopping (rescaled only by t_dirs)
        dC1_ref = backend.density_density_time_derivative(
            m_st, _hop_ham(u1, v1, G1, A1)
        )
        dC2_ref = backend.density_density_time_derivative(
            m_st, _hop_ham(u2, v2, G2, A2)
        )
        t_ref1 = jnp.asarray(t, dtype=jnp.float64) * jnp.exp(
            -(lattice.one_minus_cos_qd @ _w_gamma_w(u1, v1, G1)) / N
        )
        t_ref2 = jnp.asarray(t, dtype=jnp.float64) * jnp.exp(
            -(lattice.one_minus_cos_qd @ _w_gamma_w(u2, v2, G2)) / N
        )

        def stage_rhs(u_s, v_s, G_s, R_s, A_s, dC_ref, t_ref):
            t_s = jnp.asarray(t, dtype=jnp.float64) * jnp.exp(
                -(lattice.one_minus_cos_qd @ _w_gamma_w(u_s, v_s, G_s)) / N
            )
            scale = jnp.mean(t_s / jnp.where(jnp.abs(t_ref) > 1e-15, t_ref, 1.0))
            return _boson_wlf_rhs_from_moments(
                lattice,
                n_dn,
                n_up,
                mom,
                scale * dC_ref,
                u_s,
                v_s,
                G_s,
                R_s,
                U=U,
                omega=omega,
                g=g,
                t_hop=t,
                A_vec=A_s,
            )

        n_inner = max(gl4_iters, 4)
        for _ in range(n_inner):
            du1, dv1, dG1, dR1, _ = stage_rhs(u1, v1, G1, R1, A1, dC1_ref, t_ref1)
            du2, dv2, dG2, dR2, _ = stage_rhs(u2, v2, G2, R2, A2, dC2_ref, t_ref2)
            u1 = u_in + h_dt * (a11 * du1 + a12 * du2)
            v1 = v_in + h_dt * (a11 * dv1 + a12 * dv2)
            G1 = G_in + h_dt * (a11 * dG1 + a12 * dG2)
            R1 = R_in + h_dt * (a11 * dR1 + a12 * dR2)
            u2 = u_in + h_dt * (a21 * du1 + a22 * du2)
            v2 = v_in + h_dt * (a21 * dv1 + a22 * dv2)
            G2 = G_in + h_dt * (a21 * dG1 + a22 * dG2)
            R2 = R_in + h_dt * (a21 * dR1 + a22 * dR2)

        du1, dv1, dG1, dR1, _ = stage_rhs(u1, v1, G1, R1, A1, dC1_ref, t_ref1)
        du2, dv2, dG2, dR2, _ = stage_rhs(u2, v2, G2, R2, A2, dC2_ref, t_ref2)
        u_out = lattice.symmetrize_q(u_in + 0.5 * h_dt * (du1 + du2))
        v_out = lattice.symmetrize_q(v_in + 0.5 * h_dt * (dv1 + dv2))
        G_out = _retract_gamma_q(lattice, G_in + 0.5 * h_dt * (dG1 + dG2))
        R_out = R_in + 0.5 * h_dt * (dR1 + dR2)
        return u_out, v_out, G_out, R_out

    st_init = _pack(m_cur, u_cur, v_cur, G_cur, R_cur)
    times_list = [float(t0)]
    obs_list = (
        [observe(jnp.asarray(t0, dtype=jnp.float64), st_init)]
        if observe is not None
        else []
    )
    mom_cur = backend.moments(m_cur)

    for step_idx in range(n_steps):
        t_n = t0 + step_idx * dt
        if integrator == "strang":
            # Symmetric Strang splitting: B(dt/2) -> M(dt) -> B(dt/2)
            t_mid = t_n + 0.5 * dt
            A_mid = A_eval(t_mid)

            # 1. Boson/WLF half-step dt/2 at fixed m_n
            u_mid, v_mid, G_mid, R_mid = _boson_gl4_half_step(
                m_cur, mom_cur, u_cur, v_cur, G_cur, R_cur, t_n, 0.5 * dt
            )

            # 2. Midpoint-corrected matter step dt via backend.step_real_time
            _, _, _, _, H_rot_pred = _eval_rhs(
                m_cur, mom_cur, u_mid, v_mid, G_mid, R_mid, A_mid
            )
            m_half, mom_half = backend.step_real_time(m_cur, H_rot_pred, 0.5 * dt)
            _, _, _, _, H_rot_mid = _eval_rhs(
                m_half, mom_half, u_mid, v_mid, G_mid, R_mid, A_mid
            )
            m_cur, mom_cur = backend.step_real_time(m_cur, H_rot_mid, dt)

            # 3. Boson/WLF half-step dt/2 at updated m_{n+1}
            u_cur, v_cur, G_cur, R_cur = _boson_gl4_half_step(
                m_cur, mom_cur, u_mid, v_mid, G_mid, R_mid, t_mid, 0.5 * dt
            )
        else:
            # 2-stage 4th-order CF4-GL4 through MatterBackend.step_real_time
            t1 = t_n + c1 * dt
            t2 = t_n + c2 * dt
            A0, A1, A2 = A_eval(t_n), A_eval(t1), A_eval(t2)

            du0, dv0, dG0, dR0, H0 = _eval_rhs(
                m_cur, mom_cur, u_cur, v_cur, G_cur, R_cur, A0
            )
            u1 = u_cur + c1 * dt * du0
            v1 = v_cur + c1 * dt * dv0
            G1 = G_cur + c1 * dt * dG0
            R1 = R_cur + c1 * dt * dR0
            u2 = u_cur + c2 * dt * du0
            v2 = v_cur + c2 * dt * dv0
            G2 = G_cur + c2 * dt * dG0
            R2 = R_cur + c2 * dt * dR0
            m1, mom1 = backend.step_real_time(m_cur, H0, c1 * dt)
            m2, mom2 = backend.step_real_time(m_cur, H0, c2 * dt)

            for _ in range(2):
                du1, dv1, dG1, dR1, H1 = _eval_rhs(m1, mom1, u1, v1, G1, R1, A1)
                du2, dv2, dG2, dR2, H2 = _eval_rhs(m2, mom2, u2, v2, G2, R2, A2)
                u1 = u_cur + dt * (a11 * du1 + a12 * du2)
                v1 = v_cur + dt * (a11 * dv1 + a12 * dv2)
                G1 = G_cur + dt * (a11 * dG1 + a12 * dG2)
                R1 = R_cur + dt * (a11 * dR1 + a12 * dR2)
                u2 = u_cur + dt * (a21 * du1 + a22 * du2)
                v2 = v_cur + dt * (a21 * dv1 + a22 * dv2)
                G2 = G_cur + dt * (a21 * dG1 + a22 * dG2)
                R2 = R_cur + dt * (a21 * dR1 + a22 * dR2)
                m1, mom1 = backend.step_real_time(
                    m_cur, _combine_effective_hamiltonians(a11, H1, a12, H2), dt
                )
                m2, mom2 = backend.step_real_time(
                    m_cur, _combine_effective_hamiltonians(a21, H1, a22, H2), dt
                )

            du1, dv1, dG1, dR1, H1 = _eval_rhs(m1, mom1, u1, v1, G1, R1, A1)
            du2, dv2, dG2, dR2, H2 = _eval_rhs(m2, mom2, u2, v2, G2, R2, A2)
            u_cur = lattice.symmetrize_q(u_cur + 0.5 * dt * (du1 + du2))
            v_cur = lattice.symmetrize_q(v_cur + 0.5 * dt * (dv1 + dv2))
            G_cur = _retract_gamma_q(lattice, G_cur + 0.5 * dt * (dG1 + dG2))
            R_cur = R_cur + 0.5 * dt * (dR1 + dR2)
            m_half, _ = backend.step_real_time(
                m_cur, _combine_effective_hamiltonians(a21, H1, a12, H2), dt
            )
            m_cur, mom_cur = backend.step_real_time(
                m_half, _combine_effective_hamiltonians(a12, H1, a21, H2), dt
            )

        if (step_idx + 1) % stride == 0:
            t_now = t0 + (step_idx + 1) * dt
            times_list.append(float(t_now))
            if observe is not None:
                obs_list.append(
                    observe(
                        jnp.asarray(t_now, dtype=jnp.float64),
                        _pack(m_cur, u_cur, v_cur, G_cur, R_cur),
                    )
                )

    final_state = _pack(m_cur, u_cur, v_cur, G_cur, R_cur)
    times = jnp.asarray(times_list, dtype=jnp.float64)
    if observe is not None:
        obs_traj = jax.tree_util.tree_map(
            lambda *xs: jnp.stack([jnp.asarray(x) for x in xs], axis=0),
            *obs_list,
        )
    else:
        obs_traj = None
    return final_state, times, obs_traj


def evolve_td_ngsed(
    lattice: PeriodicLattice,
    state0: HubbardHolsteinNGSED | HubbardHolsteinNGSState,
    *,
    U: float,
    omega: float,
    g: float,
    A_fn: Callable[[Array | float], Array] | None = None,
    t: float = 1.0,
    t0: float = 0.0,
    dt: float = 0.02,
    n_steps: int = 200,
    observe: Callable[[Array, Any], object] | None = None,
    stride: int = 1,
    krylov_m: int = 14,
    integrator: str = "gl4",
    gl4_iters: int = 6,
    backend: MatterBackend | None = None,
):
    r"""Propagate Hubbard–Holstein NGSED / TD-NGSMPS state in real time (`2101.03495`).

    When `backend is None` (default), runs the pure-JAX JIT Kählerized TD-NGSED
    propagator (`integrator="gl4"` or `"krylov"`). When a `MatterBackend` is
    provided, propagates via Strang-split symplectic boson/WLF updates
    (`integrator="strang"` or default `"gl4"`) or 4th-order CF4-GL4
    (`integrator="krylov"`) coupled to `backend.step_real_time`.

    Returns `(final_state, times, obs_traj)` when `observe` is provided, or
    `(final_state, times, None)` when `observe is None`.
    """
    if stride < 1:
        raise ValueError("stride must be >= 1.")

    if backend is not None:
        if integrator not in ("gl4", "krylov", "strang"):
            raise ValueError(
                f"Unknown integrator {integrator!r}; expected 'strang', 'krylov', or 'gl4'."
            )
        backend_int = "strang" if integrator == "strang" else "krylov"
        return _evolve_td_ngsed_backend(
            lattice,
            state0,
            backend,
            U=U,
            omega=omega,
            g=g,
            A_fn=A_fn,
            t=t,
            t0=t0,
            dt=dt,
            n_steps=n_steps,
            observe=observe,
            stride=stride,
            integrator=backend_int,
            gl4_iters=gl4_iters,
        )

    if integrator not in ("gl4", "krylov"):
        raise ValueError(f"Unknown integrator {integrator!r}; expected 'gl4' or 'krylov'.")
    if not isinstance(state0, HubbardHolsteinNGSED):
        raise TypeError(
            "evolve_td_ngsed with backend=None requires a HubbardHolsteinNGSED state; "
            "pass backend=<MatterBackend> for HubbardHolsteinNGSState."
        )

    space = state0.psi_e.space
    ops = _get_sector_ops(lattice, space.n_dn, space.n_up)
    dim = space.dim
    m_eff = min(krylov_m, dim)
    shape = space.shape

    if A_fn is None:
        def A_eval(_t):
            return jnp.zeros((lattice.dim,), dtype=jnp.float64)
    else:
        A_eval = A_fn

    s3_6 = math.sqrt(3.0) / 6.0
    c1 = 0.5 - s3_6
    c2 = 0.5 + s3_6
    a11 = 0.25
    a12 = 0.25 - s3_6
    a21 = 0.25 + s3_6
    a22 = 0.25

    if integrator == "gl4":
        def full_rhs(carry, t_val):
            psi, u_q, v_q, Gamma_q, Delta_R0 = carry
            A_vec = A_eval(t_val)
            hpsi, du, dv, dG, dR, _ = _td_ngsed_rhs_with_hpsi(
                lattice, ops, psi, u_q, v_q, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t_hop=t, A_vec=A_vec
            )
            nrm2 = jnp.real(jnp.vdot(psi, psi))
            e_bar = jnp.real(jnp.vdot(psi, hpsi)) / jnp.where(nrm2 > 0, nrm2, 1.0)
            dpsi = -1j * (hpsi - e_bar * psi)
            return (dpsi, du, dv, dG, dR)

        def single_step(carry, step_idx):
            t_n = t0 + step_idx * dt
            t1 = t_n + c1 * dt
            t2 = t_n + c2 * dt
            k0 = full_rhs(carry, t_n)
            y1 = tuple(a + c1 * dt * b for a, b in zip(carry, k0))
            y2 = tuple(a + c2 * dt * b for a, b in zip(carry, k0))
            k1 = full_rhs(y1, t1)
            k2 = full_rhs(y2, t2)
            for _ in range(gl4_iters - 1):
                y1 = tuple(a + dt * (a11 * b1 + a12 * b2) for a, b1, b2 in zip(carry, k1, k2))
                y2 = tuple(a + dt * (a21 * b1 + a22 * b2) for a, b1, b2 in zip(carry, k1, k2))
                k1 = full_rhs(y1, t1)
                k2 = full_rhs(y2, t2)
            psi_n, u_n, v_n, G_n, R_n = tuple(
                a + 0.5 * dt * (b1 + b2) for a, b1, b2 in zip(carry, k1, k2)
            )
            psi_n = psi_n / jnp.linalg.norm(psi_n)
            u_n = lattice.symmetrize_q(u_n)
            v_n = lattice.symmetrize_q(v_n)
            G_n = _retract_gamma_q(lattice, G_n)
            return (psi_n, u_n, v_n, G_n, R_n), None
    else:
        def _apply_expm(psi_in, t_dirs, V_nn, h_n, E_const, A_vec, step_dt):
            mv, _ = _build_fast_matvec(
                lattice, ops, t_dirs, V_nn, h_n, E_const, U=U, A_vec=A_vec
            )

            def mv_flat(v: Array) -> Array:
                return mv(v.reshape(shape)).ravel()

            v_out = krylov_expm_multiply(mv_flat, psi_in.ravel(), step_dt, m=m_eff, imag=True)
            nrm = jnp.linalg.norm(v_out)
            return (v_out / jnp.where(nrm > 0, nrm, 1.0)).reshape(shape)

        def _apply_pair_expm(psi_in, w1, p1, A1, w2, p2, A2, step_dt):
            V_nn = w1 * p1["V_nn"] + w2 * p2["V_nn"]
            h_n = w1 * p1["h_n"] + w2 * p2["h_n"]
            E_const = w1 * p1["E_const"] + w2 * p2["E_const"]
            U_eff = (w1 + w2) * U
            pf1 = lattice.peierls_factors(A1)
            pf2 = lattice.peierls_factors(A2)
            od, ou = space.occ_dn, space.occ_up
            V_sym = 0.5 * (V_nn + V_nn.T)
            e_dn = od @ h_n + 0.5 * jnp.sum((od @ V_sym) * od, axis=1)
            e_up = ou @ h_n + 0.5 * jnp.sum((ou @ V_sym) * ou, axis=1)
            cross = V_sym + U_eff * jnp.eye(lattice.n_sites, dtype=V_sym.dtype)
            diag = e_dn[:, None] + e_up[None, :] + (od @ cross @ ou.T) + E_const
            if lattice.is_dimer:
                c0 = -(w1 * p1["t_dirs"][0] * pf1[0] + w2 * p2["t_dirs"][0] * pf2[0])
                dir_amps = jnp.array([c0, jnp.conj(c0)], dtype=jnp.complex128)
            else:
                dir_amps = -(w1 * p1["t_dirs"] * pf1 + w2 * p2["t_dirs"] * pf2).astype(jnp.complex128)
            src_dn, dst_dn, sgn_dn, didx_dn = ops.nn_dn
            src_up, dst_up, sgn_up, didx_up = ops.nn_up
            amp_dn = sgn_dn * dir_amps[didx_dn]
            amp_up = sgn_up * dir_amps[didx_up]

            def mv_flat(v_flat: Array) -> Array:
                psi_m = v_flat.reshape(shape)
                out = diag * psi_m
                if src_dn.shape[0] > 0:
                    out = out.at[dst_dn, :].add(psi_m[src_dn, :] * amp_dn[:, None])
                if src_up.shape[0] > 0:
                    out = out.at[:, dst_up].add(psi_m[:, src_up] * amp_up[None, :])
                return out.ravel()

            v_out = krylov_expm_multiply(mv_flat, psi_in.ravel(), step_dt, m=m_eff, imag=True)
            nrm = jnp.linalg.norm(v_out)
            return (v_out / jnp.where(nrm > 0, nrm, 1.0)).reshape(shape)

        def single_step(carry, step_idx):
            psi, u_q, v_q, Gamma_q, Delta_R0 = carry
            t_n = t0 + step_idx * dt
            t1 = t_n + c1 * dt
            t2 = t_n + c2 * dt
            A0, A1, A2 = A_eval(t_n), A_eval(t1), A_eval(t2)

            du0, dv0, dG0, dR0, p0 = _td_ngsed_rhs(
                lattice, ops, psi, u_q, v_q, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t_hop=t, A_vec=A0
            )
            u1, v1, G1, R1 = u_q + c1 * dt * du0, v_q + c1 * dt * dv0, Gamma_q + c1 * dt * dG0, Delta_R0 + c1 * dt * dR0
            u2, v2, G2, R2 = u_q + c2 * dt * du0, v_q + c2 * dt * dv0, Gamma_q + c2 * dt * dG0, Delta_R0 + c2 * dt * dR0
            psi1 = _apply_expm(psi, p0["t_dirs"], p0["V_nn"], p0["h_n"], p0["E_const"], A0, c1 * dt)
            psi2 = _apply_expm(psi, p0["t_dirs"], p0["V_nn"], p0["h_n"], p0["E_const"], A0, c2 * dt)

            for _ in range(2):
                du1, dv1, dG1, dR1, p1 = _td_ngsed_rhs(
                    lattice, ops, psi1, u1, v1, G1, R1, U=U, omega=omega, g=g, t_hop=t, A_vec=A1
                )
                du2, dv2, dG2, dR2, p2 = _td_ngsed_rhs(
                    lattice, ops, psi2, u2, v2, G2, R2, U=U, omega=omega, g=g, t_hop=t, A_vec=A2
                )
                u1, v1, G1, R1 = (
                    u_q + dt * (a11 * du1 + a12 * du2),
                    v_q + dt * (a11 * dv1 + a12 * dv2),
                    Gamma_q + dt * (a11 * dG1 + a12 * dG2),
                    Delta_R0 + dt * (a11 * dR1 + a12 * dR2),
                )
                u2, v2, G2, R2 = (
                    u_q + dt * (a21 * du1 + a22 * du2),
                    v_q + dt * (a21 * dv1 + a22 * dv2),
                    Gamma_q + dt * (a21 * dG1 + a22 * dG2),
                    Delta_R0 + dt * (a21 * dR1 + a22 * dR2),
                )
                psi1 = _apply_pair_expm(psi, a11, p1, A1, a12, p2, A2, dt)
                psi2 = _apply_pair_expm(psi, a21, p1, A1, a22, p2, A2, dt)

            du1, dv1, dG1, dR1, p1 = _td_ngsed_rhs(
                lattice, ops, psi1, u1, v1, G1, R1, U=U, omega=omega, g=g, t_hop=t, A_vec=A1
            )
            du2, dv2, dG2, dR2, p2 = _td_ngsed_rhs(
                lattice, ops, psi2, u2, v2, G2, R2, U=U, omega=omega, g=g, t_hop=t, A_vec=A2
            )
            u_next = lattice.symmetrize_q(u_q + 0.5 * dt * (du1 + du2))
            v_next = lattice.symmetrize_q(v_q + 0.5 * dt * (dv1 + dv2))
            G_next = _retract_gamma_q(lattice, Gamma_q + 0.5 * dt * (dG1 + dG2))
            R_next = Delta_R0 + 0.5 * dt * (dR1 + dR2)
            psi_half = _apply_pair_expm(psi, a21, p1, A1, a12, p2, A2, dt)
            psi_next = _apply_pair_expm(psi_half, a12, p1, A1, a21, p2, A2, dt)
            return (psi_next, u_next, v_next, G_next, R_next), None

    n_blocks = n_steps // stride
    rem = n_steps % stride

    init_carry = (
        state0.psi_e.psi.astype(jnp.complex128),
        state0.u_q,
        state0.v_q,
        state0.Gamma_q,
        state0.Delta_R0,
    )

    def pack_state(carry) -> HubbardHolsteinNGSED:
        psi_c, u_c, v_c, G_c, R_c = carry
        return HubbardHolsteinNGSED.from_cartesian(
            ExactKet(psi_c, space), u_c, v_c, G_c, R_c
        )

    @jax.jit
    def run_blocks(carry0):
        def block_body(carry, blk_idx):
            step_indices = blk_idx * stride + jnp.arange(stride, dtype=jnp.int64)
            carry_end, _ = jax.lax.scan(single_step, carry, step_indices)
            t_end = t0 + (blk_idx + 1) * stride * dt
            if observe is not None:
                obs_val = observe(t_end, pack_state(carry_end))
            else:
                obs_val = None
            return carry_end, obs_val

        carry_mid, obs_blocks = jax.lax.scan(
            block_body, carry0, jnp.arange(n_blocks, dtype=jnp.int64)
        )
        if rem > 0:
            rem_indices = n_blocks * stride + jnp.arange(rem, dtype=jnp.int64)
            carry_final, _ = jax.lax.scan(single_step, carry_mid, rem_indices)
        else:
            carry_final = carry_mid
        return carry_final, obs_blocks

    carry_final, obs_blocks = run_blocks(init_carry)
    final_state = pack_state(carry_final)

    times = t0 + dt * stride * jnp.arange(n_blocks + 1, dtype=jnp.float64)
    if observe is not None:
        obs0 = observe(jnp.asarray(t0, dtype=jnp.float64), state0)
        obs_traj = jax.tree_util.tree_map(
            lambda a, b: jnp.concatenate([jnp.expand_dims(a, axis=0), b], axis=0),
            obs0,
            obs_blocks,
        )
    else:
        obs_traj = None
    return final_state, times, obs_traj


# ---------------------------------------------------------------------------
# Phonon-dressed observables (1910.01792 Eqs. 24–26 & 2101.03495 Eqs. A26–A28)
# ---------------------------------------------------------------------------


def _pair_correlation_matrices(
    lattice: PeriodicLattice,
    ops: _SectorOps,
    psi: Array,
) -> tuple[Array, Array]:
    r"""Compute bare electronic pair correlation matrices for $s$-wave and undirected-bond $d$-wave.

    Returns:

    - `P_s_ij`: `(N, N)` matrix $\langle c_{i\uparrow}^\dagger c_{i\downarrow}^\dagger c_{j\downarrow} c_{j\uparrow}\rangle$
    - `P_bond`: `(2 * N, 2 * N)` matrix $\langle b_{i,\alpha}^\dagger b_{j,\beta}\rangle$ for singlet bonds
      $b_{i,\alpha} = (c_{i\downarrow} c_{i+\alpha,\uparrow} - c_{i\uparrow} c_{i+\alpha,\downarrow}) / \sqrt{2}$
      ($\alpha \in \{+x, +y\}$ for 2D, $\{+x\}$ for 1D).
    """
    N = lattice.n_sites
    n_pos = lattice.pos_bond_dirs.shape[0]
    if not ops.has_pairs:
        return (
            jnp.zeros((N, N), dtype=jnp.complex128),
            jnp.zeros((n_pos * N, n_pos * N), dtype=jnp.complex128),
        )

    idx_dn = ops.gather_idx_dn  # (N, D_dn_m1)
    sgn_dn = ops.gather_sgn_dn  # (N, D_dn_m1)
    idx_up = ops.gather_idx_up  # (N, D_up_m1)
    sgn_up = ops.gather_sgn_up  # (N, D_up_m1)

    def pair_vec(d_site: Array, u_site: Array) -> Array:
        # |v_{u, d}⟩ = c_{d↓} c_{u↑} |ψ_e⟩ (up to common global sign (-1)^{n_dn})
        row_idx = idx_dn[d_site]  # (D_dn_m1,)
        col_idx = idx_up[u_site]  # (D_up_m1,)
        sub = psi[row_idx[:, None], col_idx[None, :]]
        return (sub * (sgn_dn[d_site][:, None] * sgn_up[u_site][None, :])).ravel()

    sites = jnp.arange(N, dtype=jnp.int32)
    # s-wave: (N, D_m1)
    V_s = jax.vmap(pair_vec)(sites, sites)
    P_s_ij = V_s.conj() @ V_s.T

    # Singlet bond states b_{i, α} = (|v_{i+α, i}⟩ + |v_{i, i+α}⟩) / √2
    bond_vecs = []
    for alpha in range(n_pos):
        nb = jnp.asarray(lattice.pos_neighbors[:, alpha], dtype=jnp.int32)
        v1 = jax.vmap(pair_vec)(sites, nb)  # c_{i↓} c_{i+α,↑} |ψ⟩
        v2 = jax.vmap(pair_vec)(nb, sites)  # c_{i+α,↓} c_{i↑} |ψ⟩ = -c_{i↑} c_{i+α,↓} |ψ⟩
        bond_vecs.append((v1 + v2) / math.sqrt(2.0))
    V_b = jnp.concatenate(bond_vecs, axis=0)  # (n_pos * N, D_m1)
    P_bond = V_b.conj() @ V_b.T
    return P_s_ij, P_bond


def _s_wave_phonon_dressing(lattice: PeriodicLattice, u_q: Array, v_q: Array, Gamma_q: Array) -> Array:
    r"""Exact phonon dressing $\zeta^{(s)}_{ij} = \langle\exp(-2i(\Phi_i - \Phi_j))\rangle_b$ of shape `(N, N)`."""
    wgw = _w_gamma_w(u_q, v_q, Gamma_q)  # (N,)
    # (1/N) ∑_q cos(q·(r_i - r_j)) wgw_q = Re(F† diag(wgw) F)_{ij}
    c_ij = lattice.momentum_to_real_matrix(wgw)
    c_0 = jnp.mean(wgw)  # = (1/N) ∑_q wgw_q = c_ii
    # ζ^{(s)}_{ij} = exp(-4 (c_0 - c_ij))
    return jnp.exp(-4.0 * jnp.maximum(c_0 - c_ij, 0.0))


def _bond_phonon_dressing(lattice: PeriodicLattice, u_q: Array, v_q: Array, Gamma_q: Array) -> Array:
    r"""Exact phonon dressing $\zeta^{(d)}_{(i,\alpha),(j,\beta)} = \langle\exp(-i(\Phi_i + \Phi_{i+\alpha} - \Phi_j - \Phi_{j+\beta}))\rangle_b$.

    Directly implements the exact 4-point form factor (corrected `2101.03495` Eqs. 387–388):

    $$
    \zeta^{(d)}_{(i,\alpha),(j,\beta)} = \exp\!\left(-\frac{1}{2N} \sum_{\mathbf{q}} \big|e^{-i\mathbf{q}\cdot\mathbf{r}_i}(1 + e^{-i\mathbf{q}\cdot\boldsymbol{\alpha}}) - e^{-i\mathbf{q}\cdot\mathbf{r}_j}(1 + e^{-i\mathbf{q}\cdot\boldsymbol{\beta}})\big|^2\, \mathbf{w}_{\mathbf{q}}^{\mathsf{T}} \Gamma_{\mathbf{q}} \mathbf{w}_{\mathbf{q}}\right).
    $$
    """
    n_pos = lattice.pos_bond_dirs.shape[0]
    wgw = _w_gamma_w(u_q, v_q, Gamma_q)  # (N,)
    F = jnp.asarray(lattice.F_qr, dtype=jnp.complex128)  # (N_q, N_sites), F[q, i] = e^{-i q·r_i}/√N

    # For each undirected bond b = (i, α), build g_b(q) = F[q, i] + F[q, i+α]  (shape (n_pos * N, N_q))
    g_list = []
    for alpha in range(n_pos):
        nb = jnp.asarray(lattice.pos_neighbors[:, alpha], dtype=jnp.int32)
        g_alpha = (F + F[:, nb]).T  # (N, N_q)
        g_list.append(g_alpha)
    G_mat = jnp.concatenate(g_list, axis=0)  # (M_bonds, N_q)

    # Note |g_a(q) - g_b(q)|^2 / N is ALREADY normalized by 1/N because F contains 1/√N!
    # Check: ∑_q |g_a(q) - g_b(q)|^2 wgw_q = (1/N) ∑_q |e^{-iq·r_i}(1+e^{-iq·α}) - e^{-iq·r_j}(1+e^{-iq·β})|^2 wgw_q.
    G_wgw = G_mat * wgw[None, :]
    norm2 = jnp.real(jnp.sum(G_wgw * jnp.conj(G_mat), axis=1))  # (M_bonds,)
    cross = jnp.real(G_wgw @ G_mat.conj().T)  # (M_bonds, M_bonds)
    exponent = 0.5 * jnp.maximum(norm2[:, None] + norm2[None, :] - 2.0 * cross, 0.0)
    return jnp.exp(-exponent)


def ngsed_observables(
    lattice: PeriodicLattice,
    state: HubbardHolsteinNGSED | HubbardHolsteinNGSState,
    *,
    U: float = 0.0,
    omega: float = 1.0,
    g: float = 0.0,
    t: float = 1.0,
    A_vec: Array | None = None,
    backend: MatterBackend | None = None,
) -> dict[str, Array]:
    r"""Compute exact physical NGSED / NGSMPS observables (`1910.01792` Eqs. 24–26 & `2101.03495` Eqs. A26–A28).

    Returns a dictionary of JAX arrays:

    - `E`, `E_per_site`, `E_kin`, `E_U`, `E_int_ph`, `E_ph`
    - `N_q`: `(N,)` charge structure factor $N^{-1}\langle\rho_{-\mathbf{q}} \rho_{\mathbf{q}}\rangle$
    - `N_pi`: scalar $N(\pi, \pi)$ ($0$ if $(\pi, \pi)$ is not in the BZ)
    - `S_q`: `(N,)` spin structure factor $N^{-1}\langle\rho_{-\mathbf{q}}^s \rho_{\mathbf{q}}^s\rangle$
    - `S_pi`: scalar $S(\pi, \pi)$
    - `n_d`: double occupancy $N^{-1}\sum_i \langle n_{i\uparrow} n_{i\downarrow}\rangle$
    - `m_z2`: local moment $N^{-1}\sum_i \langle (n_{i\uparrow} - n_{i\downarrow})^2\rangle$
    - `n_ph`: physical phonon number per site $N^{-1}\sum_i \langle a_i^\dagger a_i\rangle$
    - `P_s_q`, `P_s`, `P_s_bare`: dressed & bare $s$-wave pairing structure factor and $\mathbf{q} = 0$ value
    - `P_d_k`, `P_d`, `P_d_bare`: dressed & bare $d_{x^2 - y^2}$ pairing structure factor and $\mathbf{k} = 0$ value
    - `xi_d`: Ornstein–Zernike $d$-wave pairing correlation length
    - `t_dirs`, `U_eff_q`, `lam_q`, `phi_q`
    """
    N = lattice.n_sites
    u_q, v_q, Gamma_q, Delta_R0 = state.u_q, state.v_q, state.Gamma_q, state.Delta_R0

    params = effective_hamiltonian_params(
        lattice, u_q, v_q, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t=t
    )
    t_dirs = params["t_dirs"]

    use_backend = backend is not None or isinstance(state, HubbardHolsteinNGSState)
    if use_backend:
        if isinstance(state, HubbardHolsteinNGSState):
            m_state = state.matter_state
            n_dn, n_up = state.n_dn, state.n_up
        else:
            m_state = state.psi_e
            n_dn, n_up = state.psi_e.space.n_dn, state.psi_e.space.n_up
        if backend is None:
            if isinstance(m_state, ExactKet):
                backend = ExactMatterBackend(m_state.space)
            else:
                raise ValueError(
                    "ngsed_observables requires `backend` for non-ExactKet HubbardHolsteinNGSState."
                )
        mom = backend.moments(m_state)
        K_dirs = _directed_bond_kinetic_from_rdm(lattice, mom.one_rdm, A_vec=A_vec)
        nn_ij = mom.density_density
        ss_ij = mom.spin_spin
        n_d = mom.double_occ
        N_e = float(n_dn + n_up)
        m_z2 = (N_e / N) - 2.0 * n_d
        n_pos = lattice.pos_bond_dirs.shape[0]
        bonds = [
            (i, int(lattice.pos_neighbors[i, alpha]))
            for alpha in range(n_pos)
            for i in range(N)
        ]
        pairs = backend.pair_correlations(m_state, bonds=bonds)
        P_s_ij_bare, P_bond_bare = pairs.P_s_ij, pairs.P_bond
    else:
        space = state.psi_e.space
        ops = _get_sector_ops(lattice, space.n_dn, space.n_up)
        psi = state.psi_e.psi
        K_dirs = _directed_bond_kinetic(lattice, ops, psi, A_vec=A_vec)
        nn_ij, ss_ij, n_d, m_z2 = _density_and_spin_corrs(space, psi)
        N_e = float(space.n_dn + space.n_up)
        P_s_ij_bare, P_bond_bare = _pair_correlation_matrices(lattice, ops, psi)

    N_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(nn_ij))
    S_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(ss_ij))

    # Exact energy decomposition
    q0 = lattice.q_idx_zero
    x0, p0 = Delta_R0[0], Delta_R0[1]
    E_kin = -jnp.sum(t_dirs * K_dirs)
    E_U = U * N * n_d
    E_int_ph = -0.5 * jnp.sum(params["V_q"] * N_q)
    E_lin = N_e * (x0 * (g - omega * u_q[q0]) - omega * p0 * v_q[q0])
    E_ph = params["E_const"]
    E_tot = E_kin + E_U + E_int_ph + E_lin + E_ph

    # Physical phonon number per site: (1/N) ∑_i ⟨U_S† a_i† a_i U_S⟩
    tr_G = Gamma_q[:, 0, 0] + Gamma_q[:, 1, 1]
    n_ph = (
        0.25 * jnp.sum(tr_G - 2.0)
        + 0.25 * N * (x0**2 + p0**2)
        - N_e * (x0 * u_q[q0] + p0 * v_q[q0])
        + jnp.sum((u_q**2 + v_q**2) * N_q)
    ) / N

    # Phonon-dressed s-wave and d-wave pairing
    zeta_s = _s_wave_phonon_dressing(lattice, u_q, v_q, Gamma_q)
    P_s_ij_dressed = zeta_s * P_s_ij_bare
    P_s_q = lattice.real_to_momentum_corr(P_s_ij_dressed)
    P_s_q_bare = lattice.real_to_momentum_corr(P_s_ij_bare)
    P_s = P_s_q[q0]
    P_s_bare = P_s_q_bare[q0]

    if lattice.dim == 2:
        zeta_d = _bond_phonon_dressing(lattice, u_q, v_q, Gamma_q)
        P_bond_dressed = zeta_d * P_bond_bare

        # Site-centered d-wave operator Δ_i^{(d)} = ½ (b_{i,+x} + b_{i-x,+x} - b_{i,+y} - b_{i-y,+y})
        # Map (2N) undirected bonds -> (N) site-centered Δ_i^{(d)} via exact (N, 2N) incidence matrix W_d
        W_d = jnp.zeros((N, 2 * N), dtype=jnp.float64)
        idx = jnp.arange(N, dtype=jnp.int32)
        neg_x = jnp.asarray(lattice.neg_neighbors[:, 0], dtype=jnp.int32)
        neg_y = jnp.asarray(lattice.neg_neighbors[:, 1], dtype=jnp.int32)
        W_d = W_d.at[idx, idx].add(0.5)
        W_d = W_d.at[idx, neg_x].add(0.5)
        W_d = W_d.at[idx, N + idx].add(-0.5)
        W_d = W_d.at[idx, N + neg_y].add(-0.5)

        P_d_ij_dressed = W_d @ P_bond_dressed @ W_d.T
        P_d_ij_bare = W_d @ P_bond_bare @ W_d.T
        P_d_k = lattice.real_to_momentum_corr(P_d_ij_dressed)
        P_d_k_bare = lattice.real_to_momentum_corr(P_d_ij_bare)
        P_d = P_d_k[q0]
        P_d_bare = P_d_k_bare[q0]

        # Ornstein–Zernike correlation length ξ_d from smallest nonzero |k| shell
        sq_idx = jnp.asarray(lattice.smallest_q_indices, dtype=jnp.int32)
        dq_norm = float(np.linalg.norm(lattice.q_grid[lattice.smallest_q_indices[0]]))
        P_d_dq = jnp.mean(P_d_k[sq_idx])
        ratio = P_d / jnp.maximum(P_d_dq, 1e-14)
        xi_d = jnp.sqrt(jnp.maximum(ratio - 1.0, 0.0)) / dq_norm
    else:
        P_d_k = jnp.zeros((N,), dtype=jnp.float64)
        P_d = jnp.asarray(0.0, dtype=jnp.float64)
        P_d_bare = jnp.asarray(0.0, dtype=jnp.float64)
        xi_d = jnp.asarray(0.0, dtype=jnp.float64)

    N_pi = N_q[lattice.q_idx_pi] if lattice.q_idx_pi is not None else jnp.asarray(0.0)
    S_pi = S_q[lattice.q_idx_pi] if lattice.q_idx_pi is not None else jnp.asarray(0.0)

    return {
        "E": E_tot,
        "E_per_site": E_tot / N,
        "E_kin": E_kin,
        "E_U": E_U,
        "E_int_ph": E_int_ph,
        "E_ph": E_ph,
        "N_q": N_q,
        "N_pi": N_pi,
        "S_q": S_q,
        "S_pi": S_pi,
        "n_d": n_d,
        "m_z2": m_z2,
        "n_ph": n_ph,
        "P_s_q": P_s_q,
        "P_s": P_s,
        "P_s_bare": P_s_bare,
        "P_d_k": P_d_k,
        "P_d": P_d,
        "P_d_bare": P_d_bare,
        "xi_d": xi_d,
        "t_dirs": t_dirs,
        "U_eff_q": params["U_eff_q"],
        "lam_q": state.lam_q,
        "phi_q": state.phi_q,
    }


# ---------------------------------------------------------------------------
# Exact coupled electron–phonon Fock-space ED for small clusters (N <= 4)
# ---------------------------------------------------------------------------


def _build_boson_total_cutoff_basis(n_modes: int, n_ph_max: int) -> tuple[np.ndarray, dict[tuple[int, ...], int]]:
    r"""Enumerate all Fock states $(n_0, \dots, n_{M-1})$ with $\sum_k n_k \le n_{\mathrm{ph},\max}$."""
    states: list[tuple[int, ...]] = []

    def rec(mode: int, rem: int, cur: list[int]):
        if mode == n_modes:
            states.append(tuple(cur))
            return
        for k in range(rem + 1):
            cur.append(k)
            rec(mode + 1, rem - k, cur)
            cur.pop()

    rec(0, n_ph_max, [])
    arr = np.asarray(states, dtype=np.int64)
    idx_map = {tuple(int(x) for x in row): i for i, row in enumerate(arr)}
    return arr, idx_map


def exact_hubbard_holstein_ed(
    lattice: PeriodicLattice,
    n_up: int,
    n_dn: int,
    *,
    U: float,
    omega: float,
    g: float,
    t: float = 1.0,
    n_ph_max: int = 8,
    lanczos_m: int = 60,
    A_fn: Callable[[float], Array] | None = None,
    dt: float = 0.02,
    n_steps: int = 0,
    stride: int = 1,
    seed: int = 7,
) -> dict[str, object]:
    r"""Exact coupled electron–phonon Fock-space ED on small clusters (dimer $N = 2$ or $2\times 2$ $N = 4$).

    Exploits the exact decoupling of the uniform $\mathbf{q} = 0$ phonon mode (which couples only
    to conserved total particle number $N_e$, contributing exact ground energy $-g^2 N_e^2 / (N \omega_0)$
    and staying stationary under Peierls fields) and truncates the remaining $(N - 1)$
    real momentum-space phonon modes at total phonon number $\sum_{\mathbf{q} \neq 0} n_{\mathbf{q}} \le n_{\mathrm{ph},\max}$.

    Works on lattices where every $\mathbf{q} \neq 0$ satisfies $\mathbf{q} = -\mathbf{q}$ (e.g. dimer $N = 2$,
    square $2\times 2$ $N = 4$) so the momentum-space phonon modes
    $x_{\mathbf{q}} = N^{-1/2} \sum_j \cos(\mathbf{q}\cdot\mathbf{r}_j) x_j$ are strictly real.
    """
    N = lattice.n_sites
    q0 = lattice.q_idx_zero
    nz_modes = [q for q in range(N) if q != q0]
    for q in nz_modes:
        if lattice.q_neg_idx[q] != q:
            raise ValueError(
                "exact_hubbard_holstein_ed requires real self-conjugate q ≠ 0 modes (e.g. dimer or 2×2)."
            )

    ops = _get_sector_ops(lattice, n_dn, n_up)
    space = ops.space
    D_dn, D_up = space.shape
    D_e = D_dn * D_up
    N_e = n_dn + n_up
    E_q0 = -(g * g) * (N_e * N_e) / (N * omega)

    # Real orthogonal mode matrix M[m, j] = cos(q_m · r_j) / sqrt(N) for m in nz_modes
    M_np = np.real(np.asarray(lattice.F_qr))[nz_modes, :]  # (M_modes, N)
    M_modes = len(nz_modes)

    # Electronic eigenvalues of O_m = ∑_j M[m, j] n_j on every (a, b) configuration
    od_np = np.asarray(space.occ_dn, dtype=np.float64)  # (D_dn, N)
    ou_np = np.asarray(space.occ_up, dtype=np.float64)  # (D_up, N)
    # O_mat[m, a, b] = (od @ M[m])_a + (ou @ M[m])_b
    O_mat = np.zeros((M_modes, D_dn, D_up), dtype=np.float64)
    for m in range(M_modes):
        O_mat[m] = (od_np @ M_np[m])[:, None] + (ou_np @ M_np[m])[None, :]
    O_flat = jnp.asarray(O_mat.reshape(M_modes, D_e), dtype=jnp.float64)  # (M_modes, D_e)

    # Diagonal Hubbard energy on electronic configurations
    U_diag = jnp.asarray((U * (od_np @ ou_np.T)).ravel(), dtype=jnp.float64)  # (D_e,)

    # Boson basis for M_modes modes with total boson cutoff n_ph_max
    b_states, b_map = _build_boson_total_cutoff_basis(M_modes, n_ph_max)
    D_b = b_states.shape[0]
    b_energy = jnp.asarray(omega * np.sum(b_states, axis=1), dtype=jnp.float64)  # (D_b,)

    # Sparse x_m = a_m + a_m† transitions on boson basis (for each mode m)
    b_src_list, b_dst_list, b_val_list = [], [], []
    for m in range(M_modes):
        s_l, d_l, v_l = [], [], []
        for idx_b, occ in enumerate(b_states):
            n_m = int(occ[m])
            # a_m† (n_m -> n_m + 1)
            if int(np.sum(occ)) < n_ph_max:
                occ_up = list(occ)
                occ_up[m] = n_m + 1
                j_up = b_map[tuple(occ_up)]
                s_l.append(idx_b)
                d_l.append(j_up)
                v_l.append(math.sqrt(n_m + 1.0))
            # a_m (n_m -> n_m - 1)
            if n_m > 0:
                occ_dn = list(occ)
                occ_dn[m] = n_m - 1
                j_dn = b_map[tuple(occ_dn)]
                s_l.append(idx_b)
                d_l.append(j_dn)
                v_l.append(math.sqrt(float(n_m)))
        b_src_list.append(jnp.asarray(s_l, dtype=jnp.int32))
        b_dst_list.append(jnp.asarray(d_l, dtype=jnp.int32))
        b_val_list.append(jnp.asarray(v_l, dtype=jnp.float64))

    # Build sparse electronic hopping matvec acting along axis 0 of state shape (D_dn, D_up, D_b)
    src_dn, dst_dn, sgn_dn, didx_dn = ops.nn_dn
    src_up, dst_up, sgn_up, didx_up = ops.nn_up
    t_dirs_bare = jnp.full((lattice.bond_dirs.shape[0],), t, dtype=jnp.float64)

    def make_ed_matvec(A_vec: Array | None = None):
        pf = lattice.peierls_factors(A_vec)
        if lattice.is_dimer:
            dir_amps = jnp.array([-t * pf[0], -t * jnp.conj(pf[0])], dtype=jnp.complex128)
        else:
            dir_amps = (-t_dirs_bare * pf).astype(jnp.complex128)
        amp_dn = sgn_dn * dir_amps[didx_dn]
        amp_up = sgn_up * dir_amps[didx_up]
        diag_full = U_diag[:, None] + b_energy[None, :] + E_q0  # (D_e, D_b)

        def mv_flat(v_flat: Array) -> Array:
            psi_eb = v_flat.reshape(D_e, D_b)
            # Diagonal + phonon energy
            out_eb = diag_full * psi_eb
            # Electron-phonon coupling g ∑_m O_m ⊗ (a_m + a_m†)
            for m in range(M_modes):
                if b_src_list[m].shape[0] > 0:
                    term = (g * O_flat[m])[:, None] * psi_eb[:, b_src_list[m]] * b_val_list[m][None, :]
                    out_eb = out_eb.at[:, b_dst_list[m]].add(term)
            # Electronic hopping acting on (D_dn, D_up, D_b)
            psi_3 = psi_eb.reshape(D_dn, D_up, D_b)
            out_3 = out_eb.reshape(D_dn, D_up, D_b)
            if src_dn.shape[0] > 0:
                out_3 = out_3.at[dst_dn, :, :].add(psi_3[src_dn, :, :] * amp_dn[:, None, None])
            if src_up.shape[0] > 0:
                out_3 = out_3.at[:, dst_up, :].add(psi_3[:, src_up, :] * amp_up[None, :, None])
            return out_3.reshape(-1)

        return mv_flat

    # Ground state via restarted two-pass Lanczos
    rng = np.random.default_rng(seed)
    v0 = jnp.asarray(rng.normal(size=(D_e * D_b,)), dtype=jnp.complex128)
    v0 = v0 / jnp.linalg.norm(v0)
    mv0 = jax.jit(make_ed_matvec(None))
    e0, v_gs = _lanczos_solve_restarted(mv0, v0, m=min(lanczos_m, D_e * D_b), max_restarts=4, tol=1e-11)

    def measure_ed(v_flat: Array) -> dict[str, float]:
        # Reduced electronic density matrix ρ_e = Tr_ph |Ψ⟩⟨Ψ| is NOT even needed — just sum over b!
        psi_3 = v_flat.reshape(D_dn, D_up, D_b)
        p_ab = jnp.sum(psi_3.real**2 + psi_3.imag**2, axis=2)  # (D_dn, D_up)
        p_dn = jnp.sum(p_ab, axis=1)
        p_up = jnp.sum(p_ab, axis=0)
        od, ou = space.occ_dn, space.occ_up
        nn_dd = (od * p_dn[:, None]).T @ od
        nn_uu = (ou * p_up[:, None]).T @ ou
        nn_du = od.T @ p_ab @ ou
        nn_ij = nn_dd + nn_uu + nn_du + nn_du.T
        ss_ij = nn_dd + nn_uu - nn_du - nn_du.T
        N_q = lattice.real_to_momentum_corr(nn_ij)
        S_q = lattice.real_to_momentum_corr(ss_ij)
        n_d = float(jnp.mean(jnp.diag(nn_du)))
        n_bar = N_e / N
        m_z2 = n_bar - 2.0 * n_d

        # Exact physical s-wave & d-wave pairing (summed over phonon Fock index b!)
        idx_dn = ops.gather_idx_dn
        sgn_dn_g = ops.gather_sgn_dn
        idx_up = ops.gather_idx_up
        sgn_up_g = ops.gather_sgn_up

        def pair_vec_eb(d_site: Array, u_site: Array) -> Array:
            sub = psi_3[idx_dn[d_site][:, None], idx_up[u_site][None, :], :]
            return (sub * (sgn_dn_g[d_site][:, None, None] * sgn_up_g[u_site][None, :, None])).reshape(-1)

        sites = jnp.arange(N, dtype=jnp.int32)
        V_s = jax.vmap(pair_vec_eb)(sites, sites)
        P_s_ij = V_s.conj() @ V_s.T
        P_s_q = lattice.real_to_momentum_corr(P_s_ij)
        P_s = float(P_s_q[q0])

        P_d = 0.0
        if lattice.dim == 2:
            n_pos = lattice.pos_bond_dirs.shape[0]
            b_vecs = []
            for alpha in range(n_pos):
                nb = jnp.asarray(lattice.pos_neighbors[:, alpha], dtype=jnp.int32)
                v1 = jax.vmap(pair_vec_eb)(sites, nb)
                v2 = jax.vmap(pair_vec_eb)(nb, sites)
                b_vecs.append((v1 + v2) / math.sqrt(2.0))
            V_b = jnp.concatenate(b_vecs, axis=0)
            P_bond = V_b.conj() @ V_b.T
            W_d = jnp.zeros((N, 2 * N), dtype=jnp.float64)
            idx_a = jnp.arange(N, dtype=jnp.int32)
            nx = jnp.asarray(lattice.neg_neighbors[:, 0], dtype=jnp.int32)
            ny = jnp.asarray(lattice.neg_neighbors[:, 1], dtype=jnp.int32)
            W_d = W_d.at[idx_a, idx_a].add(0.5).at[idx_a, nx].add(0.5)
            W_d = W_d.at[idx_a, N + idx_a].add(-0.5).at[idx_a, N + ny].add(-0.5)
            P_d_ij = W_d @ P_bond @ W_d.T
            P_d = float(lattice.real_to_momentum_corr(P_d_ij)[q0])

        n_ph_nz = float(jnp.sum(jnp.sum(psi_3.real**2 + psi_3.imag**2, axis=(0, 1)) * (b_energy / omega)))
        n_ph = (n_ph_nz + (g / omega) ** 2 * (N_e**2 / N)) / N
        return {
            "N_pi": float(N_q[lattice.q_idx_pi]) if lattice.q_idx_pi is not None else 0.0,
            "S_pi": float(S_q[lattice.q_idx_pi]) if lattice.q_idx_pi is not None else 0.0,
            "n_d": n_d,
            "m_z2": m_z2,
            "P_s": P_s,
            "P_d": P_d,
            "n_ph": n_ph,
        }

    gs_obs = measure_ed(v_gs)
    result: dict[str, object] = {
        "E": float(e0),
        "E_per_site": float(e0) / N,
        "psi_gs": v_gs,
        "dim": D_e * D_b,
        **gs_obs,
    }

    if n_steps > 0:
        # 4th-order 2-exponential CF4-Krylov propagation of exact coupled electron-phonon Fock state
        v_cur = v_gs
        m_rt = min(18, D_e * D_b)
        times_l = [0.0]
        traj_l = [gs_obs]
        s3_6 = math.sqrt(3.0) / 6.0
        c1, c2 = 0.5 - s3_6, 0.5 + s3_6
        a21, a12 = 0.25 + s3_6, 0.25 - s3_6

        @jax.jit
        def step_ed(v_in, A1, A2):
            mv1 = make_ed_matvec(A1)
            mv2 = make_ed_matvec(A2)
            v_h = krylov_expm_multiply(lambda x: a21 * mv1(x) + a12 * mv2(x), v_in, dt, m=m_rt, imag=True)
            v_next = krylov_expm_multiply(lambda x: a12 * mv1(x) + a21 * mv2(x), v_h, dt, m=m_rt, imag=True)
            return v_next / jnp.linalg.norm(v_next)

        zero_A = jnp.zeros((lattice.dim,), dtype=jnp.float64)
        for step_i in range(n_steps):
            t_n = step_i * dt
            A1 = zero_A if A_fn is None else A_fn(t_n + c1 * dt)
            A2 = zero_A if A_fn is None else A_fn(t_n + c2 * dt)
            v_cur = step_ed(v_cur, A1, A2)
            if (step_i + 1) % stride == 0:
                times_l.append((step_i + 1) * dt)
                traj_l.append(measure_ed(v_cur))
        result["times"] = np.asarray(times_l, dtype=np.float64)
        result["traj"] = traj_l

    return result


# ---------------------------------------------------------------------------
# General real-space NGSMPS ground-state solver (open chains & 2D cylinders)
# ---------------------------------------------------------------------------


def _normalize_realspace_couplings(
    n_sites: int,
    g_eph: float | Array,
    omega_0: float | Array,
) -> tuple[Array, Array, Array]:
    """Normalize `(g_eph, omega_0)` into `(B_x, K_x, K_p)` of shapes `(N_b, N)` and `(N_b, N_b)`."""
    g_arr = jnp.asarray(g_eph, dtype=jnp.float64)
    if g_arr.ndim == 0:
        B_x = g_arr * jnp.eye(n_sites, dtype=jnp.float64)
    elif g_arr.ndim == 1:
        B_x = jnp.diag(g_arr)
    elif g_arr.ndim == 2:
        B_x = g_arr
    else:
        raise ValueError(f"Expected g_eph scalar, 1D, or 2D array, got shape {g_arr.shape}.")

    n_bosons = int(B_x.shape[0])
    om_arr = jnp.asarray(omega_0, dtype=jnp.float64)
    if om_arr.ndim == 0:
        K = om_arr * jnp.eye(n_bosons, dtype=jnp.float64)
    elif om_arr.ndim == 1:
        K = jnp.diag(om_arr)
    elif om_arr.ndim == 2:
        K = 0.5 * (om_arr + om_arr.T)
    else:
        raise ValueError(f"Expected omega_0 scalar, 1D, or 2D array, got shape {om_arr.shape}.")
    return B_x, K, K


def solve_ngsmps_realspace_ground(
    t_bare: Array,
    U: float | Array,
    g_eph: float | Array,
    omega_0: float | Array,
    backend: MatterBackend,
    *,
    max_iter: int = 40,
    tol: float = 1e-9,
    lbfgs_steps: int = 80,
    lbfgs_gtol: float = 1e-11,
    squeezing: str = "diagonal",
    init_W_x: Array | None = None,
    init_matter: Any = None,
    multi_start: bool = True,
) -> RealSpaceNGSState:
    r"""Solve inhomogeneous real-space NGSMPS ground state (`arXiv:2607.08176`) on open chains or 2D cylinders.

    Minimizes the variational energy of
    $|\Psi\rangle = U_{\mathrm{WLF}}(W_x, 0)\,(|\psi_{\mathrm{matter}}\rangle \otimes |\psi_{\mathrm{GS}}(\Delta_R, \Gamma_b)\rangle)$
    for the general inhomogeneous Hubbard–Holstein Hamiltonian

    $$
    H = \sum_{i,j,\sigma} t_{\mathrm{bare},ij} c_{i\sigma}^\dagger c_{j\sigma}
      + \sum_i U_i n_{i\downarrow} n_{i\uparrow}
      + \frac{1}{4}\bigl(x^{\mathsf{T}} K_x x + p^{\mathsf{T}} K_p p - \operatorname{tr} K_x - \operatorname{tr} K_p\bigr)
      + x^{\mathsf{T}} B_x n
    $$

    by alternating `backend.solve_ground(H_eff)` with compiled `minimizers.lbfgs`
    updates of the real-space polaron matrix $W_x \in \mathbb{R}^{N_b \times N}$
    and pure squeezed covariance $\Gamma_b = \operatorname{block\_diag}(G_{pp}^{-1}, G_{pp})$,
    using the exact analytical stationary shift $x_0^*(W_x) = 2(W_x \langle n\rangle - K_x^{-1} B_x \langle n\rangle)$.

    Parameters
    ----------
    t_bare : Array
        Hermitian `(N, N)` bare hopping matrix (arbitrary geometry / boundary conditions).
    U : float or Array
        Onsite Hubbard interaction (scalar or `(N,)`).
    g_eph : float or Array
        Electron–phonon coupling: scalar $g$, site vector `(N,)`, or matrix $B_x$ `(N_b, N)`.
    omega_0 : float or Array
        Phonon frequency: scalar $\omega_0$, mode vector `(N_b,)`, or matrix $K$ `(N_b, N_b)`.
    backend : MatterBackend
        Correlated matter solver (`ExactMatterBackend` or `flowngs.tn.QuimbMPSBackend`).
    squeezing : {"diagonal", "full", "none"}, optional
        Phonon squeezing parameterization (`"diagonal"` for site-local squeezing,
        `"full"` for general nonlocal symmetric $\Gamma_b$, `"none"` for coherent phonons).
    """
    if squeezing not in ("diagonal", "full", "none"):
        raise ValueError(
            f"Unknown squeezing {squeezing!r}; expected 'diagonal', 'full', or 'none'."
        )

    t_mat = jnp.asarray(t_bare)
    N = int(t_mat.shape[0])
    if N != backend.n_sites:
        raise ValueError(f"t_bare has {N} sites, but backend has {backend.n_sites}.")

    U_arr = jnp.asarray(U, dtype=jnp.float64)
    B_x, K_x, K_p = _normalize_realspace_couplings(N, g_eph, omega_0)
    N_b = int(B_x.shape[0])
    K_x_inv = jnp.linalg.inv(K_x)
    W_lf = K_x_inv @ B_x  # exact full Lang–Firsov matrix
    W_p_zero = jnp.zeros((N_b, N), dtype=jnp.float64)
    p_zero = jnp.zeros((N_b,), dtype=jnp.float64)
    lf_row_mean = jnp.mean(W_lf, axis=1, keepdims=True)
    z_zeros_bb = jnp.zeros((N_b, N_b), dtype=jnp.float64)

    def _unpack_gamma(sq_param: Array) -> tuple[Array, Array]:
        if squeezing == "none":
            eye = jnp.eye(N_b, dtype=jnp.float64)
            return eye, eye
        if squeezing == "diagonal":
            eta = jnp.clip(sq_param, -6.0, 6.0)
            s = jnp.exp(eta)
            return jnp.diag(1.0 / s), jnp.diag(s)
        S = 0.5 * (sq_param + sq_param.T)
        evals, evecs = jnp.linalg.eigh(S)
        evals = jnp.clip(evals, -6.0, 6.0)
        G_pp = (evecs * jnp.exp(evals)[None, :]) @ evecs.T
        G_xx = (evecs * jnp.exp(-evals)[None, :]) @ evecs.T
        return 0.5 * (G_xx + G_xx.T), 0.5 * (G_pp + G_pp.T)

    def _build_frame(W_x: Array, sq_param: Array, n_vec: Array):
        G_xx, G_pp = _unpack_gamma(sq_param)
        x0 = 2.0 * (W_x @ n_vec - W_lf @ n_vec)
        Delta_R = jnp.concatenate([x0, p_zero], axis=0)
        Gamma_b = jnp.block([[G_xx, z_zeros_bb], [z_zeros_bb, G_pp]])
        weyl = WeylLangFirsov(W_x, W_p_zero)
        H_eff = EffectiveHubbardHamiltonian.from_weyl(
            weyl, Delta_R, Gamma_b, t_mat, K_x, K_p, B_x, U=U_arr, subtract_zpe=True
        )
        # W_p == 0 so symplectic area peierls_omega is identically zero
        H_eff = EffectiveHubbardHamiltonian(
            t_mat=H_eff.t_mat,
            U=H_eff.U,
            h_n=H_eff.h_n,
            V_nn=H_eff.V_nn,
            const_shift=H_eff.const_shift,
            peierls_omega=None,
        )
        return weyl, BosonGaussian(Delta_R, Gamma_b), H_eff

    @jax.jit
    def _opt_phonons(W_init, sq_init, one_rdm, density, nn_du, density_density):
        def loss(params):
            W_x, sq = params
            _, _, H_eff = _build_frame(W_x, sq, density)
            e_kin = jnp.real(jnp.sum(H_eff.t_mat * one_rdm))
            e_u = jnp.sum(H_eff.U_vec * jnp.diag(nn_du))
            e_h = jnp.sum(H_eff.h_n * density)
            e_v = 0.5 * jnp.sum(H_eff.V_nn * density_density)
            return jnp.real(H_eff.const_shift + e_kin + e_u + e_h + e_v)

        sol = _lbfgs(loss, (W_init, sq_init), gtol=lbfgs_gtol, max_steps=lbfgs_steps)
        W_opt, sq_opt = sol.x
        # Pin flat uniform row-mean gauge (invariant on fixed-N_e sectors)
        W_opt = W_opt - jnp.mean(W_opt, axis=1, keepdims=True) + lf_row_mean
        return W_opt, sq_opt, sol.value

    def _init_sq() -> Array:
        if squeezing == "none":
            return jnp.zeros((1,), dtype=jnp.float64)
        if squeezing == "diagonal":
            return jnp.zeros((N_b,), dtype=jnp.float64)
        return jnp.zeros((N_b, N_b), dtype=jnp.float64)

    # Pure Hubbard limit (g == 0)
    if float(jnp.max(jnp.abs(B_x))) < 1e-15:
        W0 = jnp.zeros((N_b, N), dtype=jnp.float64)
        sq0 = _init_sq()
        weyl0, bos0, H0 = _build_frame(W0, sq0, jnp.zeros((N,), dtype=jnp.float64))
        m_st, mom = backend.solve_ground(H0, tol=min(tol, 1e-10), init_state=init_matter)
        return RealSpaceNGSState(
            matter_state=m_st,
            weyl=weyl0,
            bosons=bos0,
            moments=mom,
            energy=float(mom.energy),
            history=(float(mom.energy),),
        )

    def _run_branch(W_start: Array, m_start: Any) -> RealSpaceNGSState:
        W_x = jnp.asarray(W_start, dtype=jnp.float64)
        sq = _init_sq()
        m_st = m_start
        n_est = jnp.full((N,), (backend.n_dn + backend.n_up) / N, dtype=jnp.float64)
        history: list[float] = []
        prev_e = float("inf")
        matter_tol = tol
        param_tol = max(1e-7, 10.0 * tol)
        mom: MatterMoments | None = None
        weyl_cur = WeylLangFirsov(W_x, W_p_zero)
        bos_cur = BosonGaussian.vacuum(N_b)

        for it in range(max_iter):
            weyl_cur, bos_cur, H_eff = _build_frame(W_x, sq, n_est)
            m_st, mom = backend.solve_ground(H_eff, tol=matter_tol, init_state=m_st)
            e_val = float(mom.energy)
            history.append(e_val)
            n_est = mom.density

            W_new, sq_new, _ = _opt_phonons(
                W_x, sq, mom.one_rdm, mom.density, mom.nn_du, mom.density_density
            )
            d_w = float(jnp.max(jnp.abs(W_new - W_x)))
            d_sq = float(jnp.max(jnp.abs(sq_new - sq)))
            d_e = abs(e_val - prev_e)
            W_x, sq = W_new, sq_new
            prev_e = e_val

            if it >= 1 and d_e < tol and d_w < param_tol and d_sq < param_tol:
                weyl_cur, bos_cur, H_f = _build_frame(W_x, sq, n_est)
                m_st, mom = backend.solve_ground(H_f, tol=matter_tol, init_state=m_st)
                W_x, sq, _ = _opt_phonons(
                    W_x, sq, mom.one_rdm, mom.density, mom.nn_du, mom.density_density
                )
                weyl_cur, bos_cur, H_f = _build_frame(W_x, sq, mom.density)
                e_fin = float(H_f.expect_from_moments(mom))
                history[-1] = e_fin
                return RealSpaceNGSState(
                    matter_state=m_st,
                    weyl=weyl_cur,
                    bosons=bos_cur,
                    moments=mom,
                    energy=e_fin,
                    history=tuple(history),
                )

        assert mom is not None
        weyl_cur, bos_cur, H_f = _build_frame(W_x, sq, mom.density)
        e_fin = float(H_f.expect_from_moments(mom))
        history[-1] = e_fin
        return RealSpaceNGSState(
            matter_state=m_st,
            weyl=weyl_cur,
            bosons=bos_cur,
            moments=mom,
            energy=e_fin,
            history=tuple(history),
        )

    if init_W_x is not None:
        return _run_branch(init_W_x, init_matter)
    if not multi_start:
        return _run_branch(0.5 * W_lf, init_matter)

    best: RealSpaceNGSState | None = None
    for frac in (0.05, 0.95):
        cand = _run_branch(frac * W_lf, init_matter)
        if best is None or cand.energy < best.energy:
            best = cand
    assert best is not None
    return best


__all__ = [
    "HubbardHolsteinNGSED",
    "HubbardHolsteinNGSState",
    "PeriodicLattice",
    "RealSpaceNGSState",
    "build_weyl_effective_matvec",
    "effective_hamiltonian_params",
    "evolve_td_ngsed",
    "exact_hubbard_holstein_ed",
    "gaussian_peierls_pulse",
    "ngsed_excitation_gap",
    "ngsed_observables",
    "solve_ngsed_ground",
    "solve_ngsmps_realspace_ground",
]
