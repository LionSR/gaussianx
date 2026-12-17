r"""Spin-factorized exact matter sector (`ExactKet`) for NGSED and truncated 0/1/2-boson sector.

Implements:

- `ExactKet`: spin-factorized `(D_dn, D_up)` exact fermionic sector with matrix-free
  Hubbard–Holstein Hamiltonian action (including Cartesian `WeylLangFirsov` density-dependent
  Peierls phases), two-pass $\mathcal{O}(D)$-memory Lanczos ground states and Krylov `expm`
  real-time steps via `geometry.krylov`, and exact moving-frame gauge-connection dynamics
  (1910.01792, 2101.03495, and the moving-phonon closed-orbit bond phase).
- `truncated_boson_012_hamiltonian`: exact 0/1/2-excitation bosonic subspace
  $\mathcal{H}_0 \oplus \mathcal{H}_1 \oplus \mathcal{H}_2$ sharing a finite continuum
  mode basis with `BosonGaussian` (for 2306.09075 few-body vs. Gaussian TDVP vacuum
  agreement $T_0 \mathcal{M}_{\mathrm{Gaussian}} = \mathcal{H}_1 \oplus \mathcal{H}_2$).
"""

from dataclasses import dataclass, field
from itertools import combinations
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._state import VariationalState
from ..geometry.krylov import krylov_expm_multiply, lanczos_ground_state
from ..transformations.displacement import WeylLangFirsov


def _spin_sector_basis(n_sites: int, n_elec: int) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Return bitmask array `(D,)`, occupation matrix `(D, N)`, and bitmask-to-index map."""
    masks = []
    occs = []
    for comb in combinations(range(n_sites), n_elec):
        m = 0
        row = np.zeros(n_sites, dtype=np.float64)
        for site in comb:
            m |= 1 << site
            row[site] = 1.0
        masks.append(m)
        occs.append(row)
    masks_arr = np.asarray(masks, dtype=np.int64)
    occs_arr = np.asarray(occs, dtype=np.float64) if occs else np.zeros((0, n_sites), dtype=np.float64)
    return masks_arr, occs_arr, {int(m): idx for idx, m in enumerate(masks_arr)}


def _hop_table(n_sites: int, masks: np.ndarray, idx_map: dict[int, int]):
    r"""Precompute exact Jordan–Wigner single-spin hopping transitions ($i \ne j$): $c_i^\dagger c_j |\mathrm{src}\rangle = \mathrm{sgn}\,|\mathrm{dst}\rangle$."""
    src_list, dst_list, sgn_list, i_list, j_list = [], [], [], [], []
    for s_idx, m in enumerate(masks):
        m_int = int(m)
        for j in range(n_sites):
            if not (m_int & (1 << j)):
                continue
            for i in range(n_sites):
                if i == j or (m_int & (1 << i)):
                    continue
                lo, hi = (i, j) if i < j else (j, i)
                between = m_int & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1))
                sgn = -1.0 if (bin(between).count("1") % 2) else 1.0
                m_new = (m_int ^ (1 << j)) | (1 << i)
                src_list.append(s_idx)
                dst_list.append(idx_map[m_new])
                sgn_list.append(sgn)
                i_list.append(i)
                j_list.append(j)
    if not src_list:
        empty_i = jnp.zeros((0,), dtype=jnp.int32)
        return empty_i, empty_i, jnp.zeros((0,), dtype=jnp.float64), empty_i, empty_i
    return (
        jnp.asarray(src_list, dtype=jnp.int32),
        jnp.asarray(dst_list, dtype=jnp.int32),
        jnp.asarray(sgn_list, dtype=jnp.float64),
        jnp.asarray(i_list, dtype=jnp.int32),
        jnp.asarray(j_list, dtype=jnp.int32),
    )


@dataclass(frozen=True, eq=False)
class SpinSectorSpace:
    """Static metadata and sparse transition tables for a fixed `(n_sites, n_dn, n_up)` sector."""

    n_sites: int
    n_dn: int
    n_up: int
    occ_dn: Array  # (D_dn, N)
    occ_up: Array  # (D_up, N)
    hop_dn: tuple[Array, Array, Array, Array, Array]
    hop_up: tuple[Array, Array, Array, Array, Array]

    @classmethod
    def create(cls, n_sites: int, n_dn: int, n_up: int) -> "SpinSectorSpace":
        masks_dn, occ_dn, map_dn = _spin_sector_basis(n_sites, n_dn)
        masks_up, occ_up, map_up = _spin_sector_basis(n_sites, n_up)
        return cls(
            n_sites=n_sites,
            n_dn=n_dn,
            n_up=n_up,
            occ_dn=jnp.asarray(occ_dn),
            occ_up=jnp.asarray(occ_up),
            hop_dn=_hop_table(n_sites, masks_dn, map_dn),
            hop_up=_hop_table(n_sites, masks_up, map_up),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.occ_dn.shape[0]), int(self.occ_up.shape[0]))

    @property
    def dim(self) -> int:
        return self.shape[0] * self.shape[1]

    def hubbard_holstein_matvec(
        self,
        t_mat: Array,
        *,
        U: float | Array = 0.0,
        h_n: Array | None = None,
        V_nn: Array | None = None,
        peierls_omega: Array | None = None,
        const_shift: float | Array = 0.0,
    ):
        r"""Return matrix-free Hamiltonian action `H(psi)` on shape `(D_dn, D_up)`.

        Applies

        $$
        H = E_0
          + \sum_{i,j,\sigma} t_{ij} \exp\!\bigl(i (e_i - e_j)^T \omega n\bigr) c_{i\sigma}^\dagger c_{j\sigma}
          + U \sum_i n_{i\downarrow} n_{i\uparrow}
          + \sum_i h_{n,i} n_i
          + \frac{1}{2} \sum_{i,j} V_{nn,ij} n_i n_j,
        $$

        where $E_0$ is `const_shift`, $n_i = n_{i\downarrow} + n_{i\uparrow}$, and the
        diagonal of `t_mat` enters the onsite chemical potential.
        """
        N = self.n_sites
        D_dn, D_up = self.shape
        t_diag = jnp.real(jnp.diagonal(t_mat))
        h_eff = t_diag if h_n is None else (t_diag + h_n)

        # Diagonal energy (D_dn, D_up) with ZERO (D_dn, D_up, N) allocations!
        u_arr = jnp.asarray(U, dtype=h_eff.dtype)
        if u_arr.ndim == 0:
            u_vec = jnp.full((N,), u_arr, dtype=h_eff.dtype)
        else:
            u_vec = jnp.broadcast_to(u_arr, (N,))
        if V_nn is None:
            e_dn = self.occ_dn @ h_eff
            e_up = self.occ_up @ h_eff
            diag = e_dn[:, None] + e_up[None, :] + (self.occ_dn * u_vec[None, :]) @ self.occ_up.T
        else:
            V_sym = 0.5 * (V_nn + V_nn.T)
            e_dn = self.occ_dn @ h_eff + 0.5 * jnp.sum((self.occ_dn @ V_sym) * self.occ_dn, axis=1)
            e_up = self.occ_up @ h_eff + 0.5 * jnp.sum((self.occ_up @ V_sym) * self.occ_up, axis=1)
            cross_mat = V_sym + jnp.diag(u_vec.astype(V_sym.dtype))
            diag = e_dn[:, None] + e_up[None, :] + (self.occ_dn @ cross_mat @ self.occ_up.T)
        diag = diag + const_shift

        src_dn, dst_dn, sgn_dn, i_dn, j_dn = self.hop_dn
        src_up, dst_up, sgn_up, i_up, j_up = self.hop_up

        # Precompute static hopping amplitudes (and optional density-dependent Peierls phases!)
        amp_dn = sgn_dn * t_mat[i_dn, j_dn]  # (nnz_dn,)
        amp_up = sgn_up * t_mat[i_up, j_up]  # (nnz_up,)

        if peierls_omega is not None:
            # U† c_i† c_j U = exp(+i (e_i - e_j)^T ω n) c_i† c_j where n acts on ket |src>!
            # Note: (e_i - e_j)^T ω n = (ω[i, :] - ω[j, :]) · (occ_dn[src_dn] + occ_up[b])!
            d_om_dn = peierls_omega[i_dn] - peierls_omega[j_dn]  # (nnz_dn, N)
            ph_dn_own = jnp.sum(d_om_dn * self.occ_dn[src_dn], axis=1)  # (nnz_dn,)
            amp_dn_own = amp_dn * jnp.exp(1j * ph_dn_own)
            ph_dn_up = d_om_dn @ self.occ_up.T  # (nnz_dn, D_up)
            phase_dn_full = jnp.exp(1j * ph_dn_up)  # (nnz_dn, D_up)

            d_om_up = peierls_omega[i_up] - peierls_omega[j_up]  # (nnz_up, N)
            ph_up_own = jnp.sum(d_om_up * self.occ_up[src_up], axis=1)  # (nnz_up,)
            amp_up_own = amp_up * jnp.exp(1j * ph_up_own)
            ph_up_dn = self.occ_dn @ d_om_up.T  # (D_dn, nnz_up)
            phase_up_full = jnp.exp(1j * ph_up_dn)  # (D_dn, nnz_up)
        else:
            amp_dn_own = amp_dn
            amp_up_own = amp_up
            phase_dn_full = None
            phase_up_full = None

        def matvec(psi: Array) -> Array:
            out = diag * psi
            if src_dn.shape[0] > 0:
                contrib_dn = psi[src_dn, :] * amp_dn_own[:, None]
                if phase_dn_full is not None:
                    contrib_dn = contrib_dn * phase_dn_full
                out = out.at[dst_dn, :].add(contrib_dn)
            if src_up.shape[0] > 0:
                contrib_up = psi[:, src_up] * amp_up_own[None, :]
                if phase_up_full is not None:
                    contrib_up = contrib_up * phase_up_full
                out = out.at[:, dst_up].add(contrib_up)
            return out

        return matvec


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ExactKet(VariationalState):
    """Exact spin-factorized electronic wavefunction `(D_dn, D_up)` for NGSED (1910.01792, 2101.03495)."""

    psi: Array  # (D_dn, D_up) complex normalized amplitude matrix
    space: SpinSectorSpace = field(metadata={"static": True})
    sector = "exact_fermion"
    needs_retraction = True

    def is_pure(self):
        return jnp.asarray(True)

    def retract(self) -> "ExactKet":
        nrm = jnp.linalg.norm(self.psi)
        return ExactKet(self.psi / jnp.where(nrm > 0, nrm, 1.0), self.space)

    def probabilities(self) -> Array:
        r"""Normalized sector configuration probabilities $|\psi_{a,b}|^2$ of shape `(D_dn, D_up)`."""
        p = self.psi.real**2 + self.psi.imag**2
        return p / jnp.sum(p)

    def site_densities(self) -> tuple[Array, Array]:
        r"""Return $(\langle n_\downarrow \rangle, \langle n_\uparrow \rangle)$, each of shape `(n_sites,)`."""
        p = self.probabilities()
        p_dn = jnp.sum(p, axis=1)
        p_up = jnp.sum(p, axis=0)
        return p_dn @ self.space.occ_dn, p_up @ self.space.occ_up

    def density_correlations(self) -> tuple[Array, Array]:
        r"""Return exact $(\langle n_i \rangle, \langle n_i n_j \rangle)$ for spin-summed site densities $n_i = n_{i\downarrow} + n_{i\uparrow}$."""
        p = self.probabilities()
        p_dn = jnp.sum(p, axis=1)
        p_up = jnp.sum(p, axis=0)
        od, ou = self.space.occ_dn, self.space.occ_up
        n_dn = p_dn @ od
        n_up = p_up @ ou
        n_tot = n_dn + n_up
        nn_dd = (od * p_dn[:, None]).T @ od
        nn_uu = (ou * p_up[:, None]).T @ ou
        nn_du = od.T @ p @ ou
        return n_tot, nn_dd + nn_uu + nn_du + nn_du.T

    def one_spin_rdm(self) -> Array:
        r"""For 1-down 1-up sectors of shape `(n_sites, n_sites)`, return the down-spin RDM $C C^\dagger$."""
        psi_n = self.psi / jnp.linalg.norm(self.psi)
        return psi_n @ psi_n.conj().T

    def ground_state(self, matvec, *, m: int = 30) -> tuple[Array, "ExactKet"]:
        r"""Two-pass $\mathcal{O}(D)$-memory Lanczos ground state using `geometry.krylov.lanczos_ground_state`."""
        shape = self.psi.shape

        def mv_flat(v: Array) -> Array:
            return matvec(v.reshape(shape)).ravel()

        e0, v0 = lanczos_ground_state(mv_flat, self.psi.ravel(), m=m)
        return e0, ExactKet(v0.reshape(shape), self.space)

    def krylov_step(self, matvec, dt: float | Array, *, m: int = 20) -> "ExactKet":
        r"""Two-pass $\mathcal{O}(D)$-memory Krylov time step $\exp(-i\, dt\, H)|\psi\rangle$ via `geometry.krylov`."""
        shape = self.psi.shape

        def mv_flat(v: Array) -> Array:
            return matvec(v.reshape(shape)).ravel()

        v_next = krylov_expm_multiply(mv_flat, self.psi.ravel(), dt, m=m)
        return ExactKet(v_next.reshape(shape), self.space).retract()


def ngsed_effective_matvec(
    space: SpinSectorSpace,
    Delta_R: Array,
    Gamma_b: Array,
    weyl: WeylLangFirsov,
    t_bare: Array,
    K_x: Array,
    K_p: Array,
    B_x: Array,
    *,
    U: float | Array = 0.0,
    B_p: Array | None = None,
    dW_x: Array | None = None,
    dW_p: Array | None = None,
):
    r"""Build exact phonon-contracted NGSED matter Hamiltonian matvec (including moving connection).

    For the Hamiltonian

    $$
    H = \sum_{i,j,\sigma} t_{ij} c_{i\sigma}^\dagger c_{j\sigma}
      + U \sum_i n_{i\downarrow} n_{i\uparrow}
      + \frac{1}{4}\bigl(x^T K_x x + p^T K_p p\bigr)
      + x^T B_x n + p^T B_p n
    $$

    in the moving frame $U(t) = \exp\!\bigl(i (p^T W_x - x^T W_p) n\bigr)$:

    - Hopping acquires phonon Weyl dressing `weyl.hopping_dressing(Delta_R, Gamma_b)`
      and exact density-dependent Peierls phase `weyl.symplectic_area()`.
    - Phonon diagonal terms partially contract via `weyl.partial_contract_boson(...)`
      into `(E_const, h_n, V_nn)`.
    - Moving-frame gauge connection adds
      $-i U^\dagger \dot{U} = (p^T \dot{W}_x - x^T \dot{W}_p) n + n^T (W_x^T \dot{W}_p - W_p^T \dot{W}_x) n$,
      shifting `h_n` by $p^T \dot{W}_x - x^T \dot{W}_p$ and `V_nn` by
      $2\operatorname{sym}(W_x^T \dot{W}_p - W_p^T \dot{W}_x)$.
    """
    E_const, h_n, V_nn = weyl.partial_contract_boson(Delta_R, Gamma_b, K_x, K_p, B_x, B_p=B_p)
    if dW_x is not None and dW_p is not None:
        x, p = jnp.split(Delta_R, 2)
        h_n = h_n + p @ dW_x - x @ dW_p
        A_conn = weyl.gauge_connection_energy_shift(dW_x, dW_p)
        V_nn = V_nn + (A_conn + A_conn.T)

    dress = weyl.hopping_dressing(Delta_R, Gamma_b)
    t_eff = t_bare * dress
    omega = weyl.symplectic_area()
    return space.hubbard_holstein_matvec(
        t_eff,
        U=U,
        h_n=h_n,
        V_nn=V_nn,
        peierls_omega=omega,
        const_shift=E_const,
    )


def truncated_boson_012_hamiltonian(
    omega_k: Array,
    V_1body: Array,
    W_recoil: Array | None = None,
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    r"""Build exact few-body 0/1/2-excitation Hamiltonian $H$ on $\mathcal{H}_0 \oplus \mathcal{H}_1 \oplus \mathcal{H}_2$ (2306.09075).

    The normal-ordered Hamiltonian is

    $$
    H = \sum_k \omega_k b_k^\dagger b_k
      + \sum_{k,q} V_{kq} b_k^\dagger b_q
      + \frac{1}{2} \sum_{k,q} W_{kq} b_k^\dagger b_q^\dagger b_q b_k,
    $$

    where `W_recoil[k, q]` is the symmetric quartic Lee–Low–Pines recoil coupling
    $(k \cdot q) / m_{\mathrm{imp}}$ (normal-ordered so the one-boson recoil
    $k^2 / (2 m_{\mathrm{imp}})$ is already absorbed into `omega_k`).

    At zero condensate density, the tangent space of `BosonGaussian` at vacuum is
    exact: $T_0 \mathcal{M}_{\mathrm{Gaussian}} = \mathcal{H}_1 \oplus \mathcal{H}_2$,
    so linearized Gaussian TDVP frequencies and spectral weights match the exact
    1- and 2-excitation blocks of this Hamiltonian.
    """
    omega_np = np.asarray(omega_k, dtype=np.float64)
    V_np = np.asarray(V_1body, dtype=np.complex128)
    M = omega_np.size
    W_np = np.zeros((M, M), dtype=np.float64) if W_recoil is None else np.asarray(W_recoil, dtype=np.float64)
    H1 = np.diag(omega_np).astype(np.complex128) + V_np

    # Basis ordering: [(), (0,), ..., (M-1,), (0,0), (0,1), ..., (M-1, M-1)]
    basis: list[tuple[int, ...]] = [()]
    basis.extend((k,) for k in range(M))
    pairs = [(p, q) for p in range(M) for q in range(p, M)]
    basis.extend(pairs)
    dim = len(basis)
    H_mat = np.zeros((dim, dim), dtype=np.complex128)

    # 1-excitation block (indices 1 .. M): H1
    H_mat[1 : 1 + M, 1 : 1 + M] = H1

    # 2-excitation block (indices 1+M .. dim):
    # Normalized state |p, q> = (1 / sqrt(1 + delta_{pq})) b_p† b_q† |0>
    off = 1 + M
    for a, (p, q) in enumerate(pairs):
        na = math.sqrt(2.0) if p == q else 1.0
        for b, (r, s) in enumerate(pairs):
            nb = math.sqrt(2.0) if r == s else 1.0
            # <0| b_p b_q (sum H1_{ij} b_i† b_j) b_r† b_s† |0>
            # = H1[p,r] d_{qs} + H1[p,s] d_{qr} + H1[q,r] d_{ps} + H1[q,s] d_{pr}
            val = 0.0 + 0.0j
            if q == s:
                val += H1[p, r]
            if q == r:
                val += H1[p, s]
            if p == s:
                val += H1[q, r]
            if p == r:
                val += H1[q, s]
            if (p, q) == (r, s):
                # ½ ∑_{ij} W_{ij} b_i† b_j† b_j b_i |p, q> = W_{pq} |p, q> (times na*nb for unnormalized!)
                val += W_np[p, q] * (na * nb)
            H_mat[off + a, off + b] = val / (na * nb)

    H_mat = 0.5 * (H_mat + H_mat.conj().T)
    return H_mat, basis
