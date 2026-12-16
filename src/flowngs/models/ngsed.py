"""Hubbard–Holstein Non-Gaussian Exact Diagonalization (NGSED) and Kählerized TD-NGSED.

Implements reusable equilibrium NGSED (arXiv:1910.01792) and real-time Kählerized
time-dependent NGSED (arXiv:2101.03495) built directly on FlowNGS's spin-factorized
`ExactKet` / `SpinSectorSpace`, `WeylLangFirsov`, and two-pass O(D)-memory
`geometry.krylov` Lanczos / Krylov exponential routines.

Hamiltonian convention (FlowNGS quadrature convention x = a + a†, p = i(a† - a), [x, p] = 2i):
    H_HH(t) = -t ∑_{⟨i,j⟩,σ} (exp(i A_{ij}(t)) c_{iσ}† c_{jσ} + h.c.)
              + U ∑_i n_{i↑} n_{i↓} + g ∑_i x_i n_i + ω_0 ∑_i a_i† a_i
where a_i† a_i = ¼(x_i² + p_i² - 2), dimensionless u = U / t, and λ = g² / (t ω_0).
In the anti-adiabatic limit ω_0 -> ∞ at fixed λ, U_eff = U - 2 g² / ω_0 = t (u - 2 λ).

Variational ansatz (translation-invariant momentum-space polaron + Gaussian phonons):
    |Ψ(t)⟩ = U_NGS(t) ( |ψ_e(t)⟩ ⊗ |ψ_ph(Δ_R0(t), Γ(t))⟩ ),
    U_NGS(t) = exp( i/√N ∑_q [u_q(t) p_{-q} - v_q(t) x_{-q}] ρ_q ),
with Cartesian polaron parameters u_q = λ_q cos φ_q, v_q = λ_q sin φ_q (u_{-q} = u_q,
v_{-q} = v_q), pure 2×2 real symmetric phonon covariances Γ_q (det Γ_q = 1, Γ_{-q} = Γ_q),
and uniform q = 0 displacement Δ_R0 = (x_0, p_0). Integrating in Cartesian (u_q, v_q)
eliminates the 1/λ_q coordinate singularity at λ_q = 0 while preserving the exact
symplectic / Kähler TDVP structure and exact energy conservation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..geometry.krylov import krylov_expm_multiply, lanczos_ground_state
from ..transformations.displacement import WeylLangFirsov
from ..vqs.exact_sector import ExactKet, SpinSectorSpace, _spin_sector_basis, ngsed_effective_matvec


# ---------------------------------------------------------------------------
# Periodic lattice / Betts tilted supercell geometry
# ---------------------------------------------------------------------------


def _wrap_angle_pi(q: np.ndarray) -> np.ndarray:
    """Wrap momentum components into (-π, π]."""
    out = (q + np.pi) % (2.0 * np.pi) - np.pi
    out = np.where(np.isclose(out, -np.pi, atol=1e-12), np.pi, out)
    out = np.where(np.isclose(out, 0.0, atol=1e-12), 0.0, out)
    return out


@dataclass(frozen=True, eq=False)
class PeriodicLattice:
    """Periodic 1D or 2D (rectangular or Betts-tilted) Bravais lattice with exact BZ grid."""

    name: str
    n_sites: int
    dim: int
    coords: np.ndarray  # (N, dim) integer coordinates
    q_grid: np.ndarray  # (N, dim) BZ momenta in (-π, π]^dim
    q_idx_zero: int
    q_idx_pi: int | None
    q_neg_idx: np.ndarray  # (N,) mapping q -> -q
    smallest_q_indices: tuple[int, ...]
    bond_dirs: np.ndarray  # (n_dirs, dim) directed nearest-neighbor vectors
    pos_bond_dirs: np.ndarray  # (n_pos, dim) positive bond vectors (e.g. +x, +y)
    neighbors: np.ndarray  # (N, n_dirs) destination site for each directed bond
    pos_neighbors: np.ndarray  # (N, n_pos) neighbor for +x (, +y)
    neg_neighbors: np.ndarray  # (N, n_pos) neighbor for -x (, -y)
    F_qr: Array  # (N, N) unitary DFT matrix F[q, j] = exp(-i q · r_j) / sqrt(N)
    one_minus_cos_qd: Array  # (n_dirs, N) real 1 - cos(q · d)
    is_dimer: bool = False  # True for single-bond 2-site dimer (1 undirected bond)

    @classmethod
    def dimer(cls) -> "PeriodicLattice":
        """2-site 1D single-bond dimer (1 undirected bond, q ∈ {0, π})."""
        coords = np.array([[0], [1]], dtype=np.int64)
        q_grid = np.array([[0.0], [np.pi]], dtype=np.float64)
        pos_bond_dirs = np.array([[1]], dtype=np.int64)
        # Single undirected bond: directed hop +1 acts 0 -> 1, directed hop -1 acts 1 -> 0
        # Wait: to stay uniform with translation-invariant periodic hops, note that on a 2-site
        # PBC ring each site has neighbor (j+1)%2; if we set a single undirected bond,
        # each of the 2 sites has 1 neighbor (total 2 directed edges: 0->1 with d=+1, 1->0 with d=-1).
        # Using periodic 1-dir bond d=+1 (wrapping 0->1 and 1->0) gives the EXACT same single bond
        # H_kin = -t (c_1† c_0 + c_0† c_1) with 1 - cos(q·1)!
        neighbors = np.array([[1], [0]], dtype=np.int64)
        pos_neighbors = np.array([[1], [0]], dtype=np.int64)
        neg_neighbors = np.array([[1], [0]], dtype=np.int64)
        bond_dirs_1 = np.array([[1]], dtype=np.int64)
        return cls._finalize(
            name="dimer_2",
            coords=coords,
            q_grid=q_grid,
            bond_dirs=bond_dirs_1,
            pos_bond_dirs=pos_bond_dirs,
            neighbors=neighbors,
            pos_neighbors=pos_neighbors,
            neg_neighbors=neg_neighbors,
            is_dimer=True,
        )

    @classmethod
    def chain(cls, n_sites: int) -> "PeriodicLattice":
        """1D periodic chain of `n_sites` sites (n_sites >= 2; n_sites=2 is a 1-bond dimer)."""
        if n_sites == 2:
            return cls.dimer()
        if n_sites < 2:
            raise ValueError("Require n_sites >= 2.")
        coords = np.arange(n_sites, dtype=np.int64)[:, None]
        q_vals = _wrap_angle_pi(2.0 * np.pi * np.arange(n_sites, dtype=np.float64) / n_sites)
        q_grid = q_vals[:, None]
        bond_dirs = np.array([[1], [-1]], dtype=np.int64)
        pos_bond_dirs = np.array([[1]], dtype=np.int64)
        idx = np.arange(n_sites, dtype=np.int64)
        p_nb = ((idx + 1) % n_sites)[:, None]
        n_nb = ((idx - 1) % n_sites)[:, None]
        neighbors = np.concatenate([p_nb, n_nb], axis=1)
        return cls._finalize(
            name=f"chain_{n_sites}",
            coords=coords,
            q_grid=q_grid,
            bond_dirs=bond_dirs,
            pos_bond_dirs=pos_bond_dirs,
            neighbors=neighbors,
            pos_neighbors=p_nb,
            neg_neighbors=n_nb,
        )

    @classmethod
    def from_supercell(
        cls,
        T1: tuple[int, int],
        T2: tuple[int, int],
        *,
        name: str | None = None,
    ) -> "PeriodicLattice":
        """Construct an arbitrary 2D periodic Bravais cluster from integer supercell vectors."""
        T = np.array([[T1[0], T2[0]], [T1[1], T2[1]]], dtype=np.int64)
        det = int(T[0, 0] * T[1, 1] - T[0, 1] * T[1, 0])
        N = abs(det)
        if N < 2:
            raise ValueError(f"Supercell determinant must satisfy |det| >= 2, got {det}.")
        sign_det = 1 if det > 0 else -1
        # Exact integer adjugate: adj(T) @ T = det * I -> (sign_det * adj(T)) @ T = N * I
        adj = sign_det * np.array([[T[1, 1], -T[0, 1]], [-T[1, 0], T[0, 0]]], dtype=np.int64)

        def canonical_key(rx: int, ry: int) -> tuple[int, int]:
            u0 = int((adj[0, 0] * rx + adj[0, 1] * ry) % N)
            u1 = int((adj[1, 0] * rx + adj[1, 1] * ry) % N)
            return (u0, u1)

        # Enumerate all N distinct sites in a compact integer box around origin
        bound = max(abs(T1[0]) + abs(T2[0]), abs(T1[1]) + abs(T2[1])) + 1
        key_to_site: dict[tuple[int, int], int] = {}
        coords_list: list[tuple[int, int]] = []
        # Sort candidate points by distance from origin so coordinates are clean & canonical
        candidates = [
            (rx, ry)
            for rx in range(-bound, bound + 1)
            for ry in range(-bound, bound + 1)
        ]
        candidates.sort(key=lambda p: (p[0] * p[0] + p[1] * p[1], p[0] < 0, p[1] < 0, p[0], p[1]))
        for rx, ry in candidates:
            k = canonical_key(rx, ry)
            if k not in key_to_site:
                key_to_site[k] = len(coords_list)
                coords_list.append((rx, ry))
                if len(coords_list) == N:
                    break
        if len(coords_list) != N:
            raise RuntimeError(f"Failed to enumerate {N} sites for supercell {T1}, {T2}.")
        coords = np.asarray(coords_list, dtype=np.int64)

        # Build directed nearest-neighbor table for (+x, -x, +y, -y)
        bond_dirs = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int64)
        pos_bond_dirs = np.array([[1, 0], [0, 1]], dtype=np.int64)
        neighbors = np.zeros((N, 4), dtype=np.int64)
        for i in range(N):
            rx, ry = int(coords[i, 0]), int(coords[i, 1])
            for d_idx, (dx, dy) in enumerate(bond_dirs):
                neighbors[i, d_idx] = key_to_site[canonical_key(rx + int(dx), ry + int(dy))]
        pos_neighbors = neighbors[:, [0, 2]]
        neg_neighbors = neighbors[:, [1, 3]]

        # Exact reciprocal momenta q = 2π (T^{-1})^T m = (2π / N) (sign_det * adj(T)^T) m
        # Unique momenta correspond to integer m modulo T^T (i.e. B_int @ m mod N).
        B_int = adj.T  # columns of T^{-T} * N
        q_keys: set[tuple[int, int]] = set()
        q_list: list[np.ndarray] = []
        m_bound = N + 1
        m_cands = [(m0, m1) for m0 in range(-m_bound, m_bound + 1) for m1 in range(-m_bound, m_bound + 1)]
        m_cands.sort(key=lambda p: (p[0] * p[0] + p[1] * p[1], p[0], p[1]))
        for m0, m1 in m_cands:
            num0 = int((B_int[0, 0] * m0 + B_int[0, 1] * m1) % N)
            num1 = int((B_int[1, 0] * m0 + B_int[1, 1] * m1) % N)
            if (num0, num1) not in q_keys:
                q_keys.add((num0, num1))
                q_vec = _wrap_angle_pi(2.0 * np.pi * np.array([num0, num1], dtype=np.float64) / N)
                q_list.append(q_vec)
                if len(q_list) == N:
                    break
        if len(q_list) != N:
            raise RuntimeError(f"Failed to enumerate {N} reciprocal momenta.")
        q_grid = np.asarray(q_list, dtype=np.float64)
        # Canonical ordering: (0,0) first, then by |q|^2, then lexicographically
        order = sorted(
            range(N),
            key=lambda idx: (
                round(float(np.dot(q_grid[idx], q_grid[idx])), 10),
                round(float(q_grid[idx, 0]), 10),
                round(float(q_grid[idx, 1]), 10),
            ),
        )
        q_grid = q_grid[order]
        label = name or f"tilted_{N}_{T1[0]}_{T1[1]}_{T2[0]}_{T2[1]}"
        return cls._finalize(
            name=label,
            coords=coords,
            q_grid=q_grid,
            bond_dirs=bond_dirs,
            pos_bond_dirs=pos_bond_dirs,
            neighbors=neighbors,
            pos_neighbors=pos_neighbors,
            neg_neighbors=neg_neighbors,
        )

    @classmethod
    def square(cls, lx: int, ly: int) -> "PeriodicLattice":
        """2D rectangular periodic lattice L_x × L_y."""
        return cls.from_supercell((lx, 0), (0, ly), name=f"square_{lx}x{ly}")

    @classmethod
    def tilted_8(cls) -> "PeriodicLattice":
        """8-site tilted 2√2 × 2√2 Betts square cluster (T1=(2,2), T2=(2,-2); 2101.03495 Fig. 5)."""
        return cls.from_supercell((2, 2), (2, -2), name="tilted_8")

    @classmethod
    def tilted_10(cls) -> "PeriodicLattice":
        """10-site tilted √10 × √10 Betts square cluster (T1=(3,1), T2=(-1,3); closed shell at half filling)."""
        return cls.from_supercell((3, 1), (-1, 3), name="tilted_10")

    @classmethod
    def _finalize(
        cls,
        *,
        name: str,
        coords: np.ndarray,
        q_grid: np.ndarray,
        bond_dirs: np.ndarray,
        pos_bond_dirs: np.ndarray,
        neighbors: np.ndarray,
        pos_neighbors: np.ndarray,
        neg_neighbors: np.ndarray,
        is_dimer: bool = False,
    ) -> "PeriodicLattice":
        N, dim = coords.shape
        # Locate q = 0 and q = (π, ..., π)
        norms = np.linalg.norm(q_grid, axis=1)
        q_idx_zero = int(np.argmin(norms))
        if norms[q_idx_zero] > 1e-10:
            raise RuntimeError("Reciprocal grid missing q = 0.")

        pi_vec = np.full(dim, np.pi, dtype=np.float64)
        pi_dists = np.linalg.norm(_wrap_angle_pi(q_grid - pi_vec[None, :]), axis=1)
        q_idx_pi = int(np.argmin(pi_dists)) if float(np.min(pi_dists)) < 1e-10 else None

        # Exact q -> -q permutation
        q_neg_idx = np.zeros(N, dtype=np.int64)
        for i in range(N):
            neg_q = _wrap_angle_pi(-q_grid[i])
            dists = np.linalg.norm(_wrap_angle_pi(q_grid - neg_q[None, :]), axis=1)
            j = int(np.argmin(dists))
            if dists[j] > 1e-10:
                raise RuntimeError(f"Reciprocal grid not inversion symmetric for q={q_grid[i]}.")
            q_neg_idx[i] = j

        # Smallest nonzero |q| shell (for Ornstein-Zernike correlation length)
        nonzero = [i for i in range(N) if i != q_idx_zero]
        min_norm = min(float(norms[i]) for i in nonzero)
        smallest_q = tuple(i for i in nonzero if abs(float(norms[i]) - min_norm) < 1e-8)

        # Unitary DFT matrix F[q, j] = exp(-i q · r_j) / sqrt(N)
        phases = q_grid @ coords.T  # (N, N)
        F_np = np.exp(-1j * phases) / math.sqrt(N)
        # Verify exact unitarity
        if float(np.max(np.abs(F_np @ F_np.conj().T - np.eye(N)))) > 1e-11:
            raise RuntimeError(f"Fourier matrix is not unitary for lattice {name}.")

        # 1 - cos(q · d) for every directed bond vector d
        qd = bond_dirs.astype(np.float64) @ q_grid.T  # (n_dirs, N)
        one_minus_cos = 1.0 - np.cos(qd)

        return cls(
            name=name,
            n_sites=N,
            dim=dim,
            coords=coords,
            q_grid=q_grid,
            q_idx_zero=q_idx_zero,
            q_idx_pi=q_idx_pi,
            q_neg_idx=q_neg_idx,
            smallest_q_indices=smallest_q,
            bond_dirs=bond_dirs,
            pos_bond_dirs=pos_bond_dirs,
            neighbors=neighbors,
            pos_neighbors=pos_neighbors,
            neg_neighbors=neg_neighbors,
            F_qr=jnp.asarray(F_np, dtype=jnp.complex128),
            one_minus_cos_qd=jnp.asarray(one_minus_cos, dtype=jnp.float64),
            is_dimer=is_dimer,
        )

    def peierls_factors(self, A_vec: Array | None = None) -> Array:
        """Return exp(i A · d) for each directed bond d of shape `(n_dirs,)`."""
        n_dirs = self.bond_dirs.shape[0]
        if A_vec is None:
            return jnp.ones((n_dirs,), dtype=jnp.complex128)
        A_arr = jnp.asarray(A_vec, dtype=jnp.float64)
        if A_arr.ndim == 0:
            A_arr = jnp.full((self.dim,), A_arr)
        dots = jnp.asarray(self.bond_dirs, dtype=jnp.float64) @ A_arr
        return jnp.exp(1j * dots)

    def hopping_matrix(self, t_dirs: Array, A_vec: Array | None = None) -> Array:
        """Build complex Hermitian `(N, N)` hopping matrix t_{dst, src} = -∑_d t_d e^{i A·d}."""
        N = self.n_sites
        pf = self.peierls_factors(A_vec)
        amps = -jnp.asarray(t_dirs) * pf  # (n_dirs,)
        t_mat = jnp.zeros((N, N), dtype=jnp.complex128)
        if self.is_dimer:
            # Single undirected bond 0 <-> 1 with Peierls phase e^{+i A} on 1<-0 and e^{-i A} on 0<-1
            amp = amps[0]
            t_mat = t_mat.at[1, 0].set(amp).at[0, 1].set(jnp.conj(amp))
            return t_mat
        src = jnp.arange(N, dtype=jnp.int32)
        for d_idx in range(self.bond_dirs.shape[0]):
            dst = jnp.asarray(self.neighbors[:, d_idx], dtype=jnp.int32)
            t_mat = t_mat.at[dst, src].add(amps[d_idx])
        return t_mat

    def momentum_to_real_matrix(self, v_q: Array) -> Array:
        """Convert inversion-even momentum spectrum v_q to real symmetric `(N, N)` matrix."""
        F = jnp.asarray(self.F_qr, dtype=jnp.complex128)
        return jnp.real(jnp.einsum("qi,q,qj->ij", F.conj(), v_q, F))

    def real_to_momentum_corr(self, C_ij: Array) -> Array:
        """Return structure factor (1/N) ∑_{i,j} exp(i q·(r_i - r_j)) C_{ij} of shape `(N,)`."""
        F = jnp.asarray(self.F_qr, dtype=jnp.complex128)
        return jnp.real(jnp.einsum("qi,ij,qj->q", F.conj(), C_ij, F))

    def symmetrize_q(self, arr_q: Array) -> Array:
        """Enforce exact inversion symmetry f_q = f_{-q} along axis 0."""
        idx = jnp.asarray(self.q_neg_idx, dtype=jnp.int32)
        return 0.5 * (arr_q + arr_q[idx])


def gaussian_peierls_pulse(
    A0: float,
    Omega: float,
    sigma: float,
    *,
    t0: float = 0.0,
    pol: tuple[float, ...] = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)),
) -> Callable[[Array | float], Array]:
    """Return a JIT-friendly Gaussian-enveloped Peierls vector potential A(t)."""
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
    """Precompute exact Jordan–Wigner transitions for ∑_{(src_site, dst_site)} c_{dst}† c_{src}."""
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
    """Build pure-gather tables (N, D_{n-1}) representing c_j |ψ_n⟩ in the (n-1) sector."""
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
    """Momentum-space NGSED variational state (1910.01792 & 2101.03495).

    Fields:
      - `psi_e`: `ExactKet` spin-factorized electronic wavefunction `(D_dn, D_up)`
      - `lam_q`: `(N,)` polaron displacement amplitudes λ_q (λ_{-q} = λ_q)
      - `phi_q`: `(N,)` polaron rotating-frame phases φ_q (φ_{-q} = φ_q; 0 in equilibrium)
      - `Gamma_q`: `(N, 2, 2)` pure real symmetric phonon covariances (det Γ_q = 1, Γ_{-q} = Γ_q)
      - `Delta_R0`: `(2,)` uniform q = 0 phonon displacement (x_0, p_0)
    """

    psi_e: ExactKet
    lam_q: Array  # (N,) real
    phi_q: Array  # (N,) real
    Gamma_q: Array  # (N, 2, 2) real symmetric, det = 1
    Delta_R0: Array  # (2,) real (x_0, p_0)

    @property
    def u_q(self) -> Array:
        """Cartesian position-shift coupling u_q = λ_q cos φ_q."""
        return self.lam_q * jnp.cos(self.phi_q)

    @property
    def v_q(self) -> Array:
        """Cartesian momentum-shift coupling v_q = λ_q sin φ_q."""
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
        """Construct state from pole-free Cartesian polaron parameters (u_q, v_q)."""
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


def _retract_gamma_q(lattice: PeriodicLattice, Gamma_q: Array) -> Array:
    """Project each 2×2 phonon covariance onto real symmetric, inversion-even, det = 1."""
    G = 0.5 * (Gamma_q + jnp.swapaxes(Gamma_q, -1, -2))
    G = lattice.symmetrize_q(G)
    det = jnp.maximum(G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] ** 2, 1e-14)
    return G / jnp.sqrt(det)[:, None, None]


def _w_gamma_w(u_q: Array, v_q: Array, Gamma_q: Array) -> Array:
    """Compute w_q^T Γ_q w_q for w_q = (v_q, -u_q)^T, shape `(N,)`."""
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
    """Compute exact phonon-contracted effective electronic Hamiltonian parameters.

    Returns a dictionary containing:
      - `t_dirs`: `(n_dirs,)` renormalized directional hoppings t_d
      - `V_q`: `(N,)` phonon-mediated density attraction V_q = 4 g u_q - 2 ω (u_q² + v_q²)
      - `U_eff_q`: `(N,)` effective momentum-space interaction U - V_q
      - `V_nn`: `(N, N)` symmetric density-density matrix for `½ nᵀ V_nn n`
        (including moving-frame gauge connection +2 (u_q v̇_q - v_q u̇_q) when `du_q, dv_q` given)
      - `h_n`: `(N,)` uniform linear density shift from Δ_R0
      - `E_const`: scalar pure-phonon energy (zero-point subtracted: ½ N ω_0 removed!)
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
    """Build exact effective matvec via `WeylLangFirsov` + `vqs.exact_sector.ngsed_effective_matvec`.

    Subtracts the phonon zero-point energy ½ N ω so the energy matches ω ∑ a_i† a_i.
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


def _directed_bond_kinetic(
    lattice: PeriodicLattice,
    ops: _SectorOps,
    psi: Array,
    A_vec: Array | None = None,
) -> Array:
    """Return real parts of K_d = ∑_{j,σ} exp(i A·d) ⟨c_{j+d,σ}† c_{j,σ}⟩ for each directed bond d."""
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
    """Return (nn_ij, ss_ij, n_d, m_z2) in O(D_dn D_up) with zero (D_dn, D_up, N) allocations."""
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
    """Exact time derivative dN(q)/dt = 2 Im ⟨ψ | (1/N) ρ_{-q} ρ_q | T_eff ψ⟩."""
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
    """Minimize variational phonon energy E(λ_q, s_q) at fixed electronic state (K_dirs, N_q).

    Here Γ_q = diag(s_q^{-1}, s_q) with s_q = (Γ_q)_{11} > 0 and v_q = 0.
    Uses exact self-consistent fixed-point updates (1910.01792 Eqs. 18–22) safeguarded
    with monotone energy backtracking so E_ph never increases.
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
    """Two-pass O(D)-memory restarted Hermitian Lanczos ground state."""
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
    init_state: HubbardHolsteinNGSED | None = None,
    init_lam_frac: float | None = None,
    multi_start: bool = True,
    seed: int = 42,
    return_history: bool = False,
):
    """Solve equilibrium Hubbard–Holstein NGSED ground state (1910.01792 Eqs. 11–22).

    Uses alternating two-pass Lanczos electronic minimization and exact monotone
    momentum-space phonon relaxation. Optional `A_vec` applies a static Peierls
    boundary twist (e.g. closed-shell anti-periodic boundary conditions).
    When `multi_start=True` (default) and no explicit `init_state` / `init_lam_frac`
    is supplied, checks both weak-polaron (AFM/metallic) and full-Lang–Firsov
    (CDW/bipolaron) basins and returns the strictly lower-energy variational ground state.
    """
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
    """Compute exact first electronic excitation gap ΔE = E_1 - E_0 of H_eff via deflated Lanczos."""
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
    """Single-matvec evaluation of (H_rot |ψ⟩, du_q, dv_q, dGamma_q, dDelta_R0, params_rot)."""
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
    """Evaluate exact Kählerized TD-NGSED derivatives (du_q, dv_q, dGamma_q, dDelta_R0) and H_rot params."""
    _, du_q, dv_q, dGamma_q, dDelta_R0, params_rot = _td_ngsed_rhs_with_hpsi(
        lattice, ops, psi, u_q, v_q, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t_hop=t_hop, A_vec=A_vec
    )
    return du_q, dv_q, dGamma_q, dDelta_R0, params_rot


def evolve_td_ngsed(
    lattice: PeriodicLattice,
    state0: HubbardHolsteinNGSED,
    *,
    U: float,
    omega: float,
    g: float,
    A_fn: Callable[[Array | float], Array] | None = None,
    t: float = 1.0,
    t0: float = 0.0,
    dt: float = 0.02,
    n_steps: int = 200,
    observe: Callable[[Array, HubbardHolsteinNGSED], object] | None = None,
    stride: int = 1,
    krylov_m: int = 14,
    integrator: str = "gl4",
    gl4_iters: int = 6,
):
    """Propagate Hubbard–Holstein NGSED state in real time via Kählerized TD-NGSED (2101.03495).

    Supports two pole-free Cartesian (u_q, v_q) integrators:
      - `integrator="gl4"` (default): 2-stage 4th-order symplectic Gauss–Legendre integrator
        on phase-shifted H_rot - ⟨H_rot⟩ I. Preserves all quadratic invariants (‖ψ_e‖ = 1 and
        det Γ_q = 1) to machine precision with zero secular energy drift and exact O(dt⁴)
        energy conservation (< 10⁻⁹ at dt ≤ 0.01).
      - `integrator="krylov"`: unconditionally unitary coupled Krylov exponential (CF4) for
        |ψ_e⟩ via `geometry.krylov.krylov_expm_multiply` with GL4 phonon updates (for very
        large bandwidth / stiff U regimes).

    Returns `(final_state, times, obs_traj)` when `observe` is provided, or
    `(final_state, times, None)` when `observe is None`.
    """
    if integrator not in ("gl4", "krylov"):
        raise ValueError(f"Unknown integrator {integrator!r}; expected 'gl4' or 'krylov'.")
    if stride < 1:
        raise ValueError("stride must be >= 1.")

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
    """Compute bare electronic pair correlation matrices for s-wave and undirected-bond d-wave.

    Returns:
      - `P_s_ij`: `(N, N)` matrix ⟨c_{i↑}† c_{i↓}† c_{j↓} c_{j↑}⟩
      - `P_bond`: `(2 N, 2 N)` matrix ⟨b_{i,α}† b_{j,β}⟩ for singlet bonds
        b_{i,α} = (c_{i↓} c_{i+α,↑} - c_{i↑} c_{i+α,↓}) / √2  (α ∈ {+x, +y} for 2D, {+x} for 1D).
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
    """Exact phonon dressing ζ^{(s)}_{ij} = ⟨exp(-2 i (Φ_i - Φ_j))⟩_b of shape `(N, N)`."""
    wgw = _w_gamma_w(u_q, v_q, Gamma_q)  # (N,)
    # (1/N) ∑_q cos(q·(r_i - r_j)) wgw_q = Re(F† diag(wgw) F)_{ij}
    c_ij = lattice.momentum_to_real_matrix(wgw)
    c_0 = jnp.mean(wgw)  # = (1/N) ∑_q wgw_q = c_ii
    # ζ^{(s)}_{ij} = exp(-4 (c_0 - c_ij))
    return jnp.exp(-4.0 * jnp.maximum(c_0 - c_ij, 0.0))


def _bond_phonon_dressing(lattice: PeriodicLattice, u_q: Array, v_q: Array, Gamma_q: Array) -> Array:
    """Exact phonon dressing ζ^{(d)}_{(i,α),(j,β)} = ⟨exp(-i(Φ_i + Φ_{i+α} - Φ_j - Φ_{j+β}))⟩_b.

    Directly implements the exact 4-point form factor (corrected 2101.03495 Eqs. (387)–(388)):
      ζ = exp(-(1/(2N)) ∑_q |e^{-i q·r_i}(1 + e^{-i q·α}) - e^{-i q·r_j}(1 + e^{-i q·β})|^2 w_q^T Γ_q w_q).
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
    state: HubbardHolsteinNGSED,
    *,
    U: float = 0.0,
    omega: float = 1.0,
    g: float = 0.0,
    t: float = 1.0,
    A_vec: Array | None = None,
) -> dict[str, Array]:
    """Compute exact physical NGSED observables (1910.01792 Eqs. 24–26 & 2101.03495 Eqs. A26–A28).

    Returns a dictionary of JAX arrays:
      - `E`, `E_per_site`, `E_kin`, `E_U`, `E_int_ph`, `E_ph`
      - `N_q`: `(N,)` charge structure factor (1/N) ⟨ρ_{-q} ρ_q⟩
      - `N_pi`: scalar N(π, π) (0 if (π,π) not in BZ)
      - `S_q`: `(N,)` spin structure factor (1/N) ⟨ρ^s_{-q} ρ^s_q⟩
      - `S_pi`: scalar S(π, π)
      - `n_d`: double occupancy (1/N) ∑_i ⟨n_{i↑} n_{i↓}⟩
      - `m_z2`: local moment (1/N) ∑_i ⟨(n_{i↑} - n_{i↓})²⟩
      - `n_ph`: physical phonon number per site (1/N) ∑_i ⟨a_i† a_i⟩
      - `P_s_q`, `P_s`, `P_s_bare`: dressed & bare s-wave pairing structure factor and q=0 value
      - `P_d_k`, `P_d`, `P_d_bare`: dressed & bare d_{x²-y²} pairing structure factor and k=0 value
      - `xi_d`: Ornstein–Zernike d-wave pairing correlation length
      - `t_dirs`, `U_eff_q`, `lam_q`, `phi_q`
    """
    N = lattice.n_sites
    space = state.psi_e.space
    ops = _get_sector_ops(lattice, space.n_dn, space.n_up)
    psi = state.psi_e.psi
    u_q, v_q, Gamma_q, Delta_R0 = state.u_q, state.v_q, state.Gamma_q, state.Delta_R0

    params = effective_hamiltonian_params(
        lattice, u_q, v_q, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t=t
    )
    t_dirs = params["t_dirs"]
    K_dirs = _directed_bond_kinetic(lattice, ops, psi, A_vec=A_vec)
    nn_ij, ss_ij, n_d, m_z2 = _density_and_spin_corrs(space, psi)
    N_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(nn_ij))
    S_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(ss_ij))

    # Exact energy decomposition
    q0 = lattice.q_idx_zero
    N_e = float(space.n_dn + space.n_up)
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
    P_s_ij_bare, P_bond_bare = _pair_correlation_matrices(lattice, ops, psi)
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
    """Enumerate all Fock states (n_0, ..., n_{M-1}) with ∑ n_k <= n_ph_max."""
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
    """Exact coupled electron–phonon Fock-space ED on small clusters (dimer N=2 or 2×2 N=4).

    Exploits the exact decoupling of the uniform q = 0 phonon mode (which couples only
    to conserved total particle number N_e, contributing exact ground energy -g² N_e² / (N ω)
    and staying stationary under Peierls fields) and truncates the remaining (N - 1)
    real momentum-space phonon modes at total phonon number ∑_{q≠0} n_q <= n_ph_max.

    Works on lattices where every q ≠ 0 satisfies q = -q (e.g. dimer N=2, square 2×2 N=4)
    so the momentum-space phonon modes x_q = (1/√N) ∑_j cos(q·r_j) x_j are strictly real!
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


__all__ = [
    "HubbardHolsteinNGSED",
    "PeriodicLattice",
    "build_weyl_effective_matvec",
    "effective_hamiltonian_params",
    "evolve_td_ngsed",
    "exact_hubbard_holstein_ed",
    "gaussian_peierls_pulse",
    "ngsed_excitation_gap",
    "ngsed_observables",
    "solve_ngsed_ground",
]
