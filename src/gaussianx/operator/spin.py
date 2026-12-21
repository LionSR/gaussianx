"""Spin Hamiltonians (local TFIM, disordered QSK, Heisenberg/XXZ) across product, Cartan, and cluster states."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..group import su2
from ..lattice import Coupling, Lattice, PeriodicLattice, coupling_matrix, site_values
from ..transformations import CartanPhase
from ..vqs import ClusterState, SpinCoherent, ThermalSpinCoherent, TransformedState


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinHamiltonian:
    r"""General 1-body and 2-body spin Hamiltonian in Cartesian spin components.

    $$
    H = -\tfrac{1}{2} \sum_{i \ne j,\, a, b} J_{ij}^{ab}\, O_i^a O_j^b - \sum_{i, a} h_i^a\, O_i^a.
    $$

    When `pauli=True` (default, matching 2204.02923 QSK), $O_i^a = \sigma_i^a = 2 S_i^a$.
    When `pauli=False` (spin-$S$ convention), $O_i^a = S_i^a$.

    Evaluates directly on:

    - `SpinCoherent` and `ThermalSpinCoherent` (product spins)
    - `TransformedState(SpinCoherent | ThermalSpinCoherent, CartanPhase)` (Cartan spins)
    - `ClusterState` and `TransformedState(ClusterState, CartanPhase)` (pair-product clusters)
    - `ChartBState` and `ThermalChartBState` (`models/qsk.py`)
    """

    J: Array  # (N, N, 3, 3) symmetric in (i,a)<->(j,b), zero on i==j
    h: Array  # (N, 3)
    pauli: bool = field(default=True, metadata={"static": True})
    sector = "spin"

    @classmethod
    def from_lattice(
        cls,
        lattice: Lattice | PeriodicLattice,
        *,
        J_zz: Coupling | None = None,
        J_xy: Coupling | None = None,
        exchange: Array | None = None,
        h: Array | None = None,
        pauli: bool = True,
    ) -> "SpinHamiltonian":
        r"""Spin exchange with a uniform or site-dependent field.

        A pair contributes $-J_{xy}(X_iX_j+Y_iY_j)-J_{zz}Z_iZ_j$.
        The default is Ising exchange with $J_{zz}=1$. Set `J_xy=J_zz`
        for Heisenberg exchange.

        For anisotropic exchange, set `exchange` to a real $3\times3$ matrix
        $J$ or an array of matrices by shell, bond or (cell, bond). A path
        $i\to j$ of weight $w$ contributes $-w\mathbf O_i^T J \mathbf O_j$.
        The reverse block is $J^T$. Paths back to the same site are omitted.

        The components of $\mathbf O$ are Pauli matrices by default and spin
        operators $S^a$ for `pauli=False`. The field `h` has shape `(3,)`,
        `(n_basis, 3)` or `(n_sites, 3)` in Cartesian order.
        """
        if h is not None:
            h = jnp.asarray(h)
            if h.ndim not in (1, 2) or h.shape[-1] != 3:
                raise ValueError("Supply the three Cartesian components of the field.")
            h = jnp.stack(
                [site_values(lattice, component) for component in h.T], axis=1
            )
        if exchange is None:
            zz = coupling_matrix(lattice, 1.0 if J_zz is None else J_zz)
            xy = jnp.zeros_like(zz) if J_xy is None else coupling_matrix(lattice, J_xy)
            return cls.xxz_exchange(xy, zz, h=h, pauli=pauli)

        if J_xy is not None or J_zz is not None:
            raise ValueError("Supply either exchange or the XXZ couplings.")
        if not isinstance(lattice, Lattice):
            raise ValueError("Matrix exchange requires a Lattice with oriented bonds.")
        J = jnp.asarray(exchange)
        if J.shape[-2:] != (3, 3) or jnp.iscomplexobj(J):
            raise ValueError("Exchange requires real matrices of shape (..., 3, 3).")
        # Expand all nine Cartesian components in the same path order.
        components = J.reshape(*J.shape[:-2], 9)
        paths = jax.vmap(lattice.edge_values, in_axes=-1, out_axes=-1)(components)
        n = lattice.n_sites
        tensor = jnp.zeros((n, n, 3, 3), dtype=paths.dtype)
        tensor = tensor.at[lattice.sources, lattice.targets].add(
            paths.reshape(-1, 3, 3)
        )
        tensor = tensor.at[jnp.diag_indices(n)].set(0)
        if h is None:
            h = jnp.zeros((n, 3), dtype=tensor.dtype)
        return cls(tensor + tensor.transpose(1, 0, 3, 2), h, pauli=pauli)

    @classmethod
    def transverse_ising(
        cls,
        J_zz: Array,
        g: Array | float,
        h_z: Array | float = 0.0,
        *,
        pauli: bool = True,
    ) -> "SpinHamiltonian":
        r"""Transverse-field Ising Hamiltonian $H = -\tfrac{1}{2}\sum_{i \ne j} J_{ij} \sigma_i^z \sigma_j^z - \sum_i g_i \sigma_i^x - \sum_i h_i \sigma_i^z$."""
        J_zz = jnp.asarray(J_zz, dtype=float)
        N = J_zz.shape[0]
        J_zz = 0.5 * (J_zz + J_zz.T)
        J_zz = jnp.where(jnp.eye(N, dtype=bool), 0.0, J_zz)
        J_full = jnp.zeros((N, N, 3, 3), dtype=J_zz.dtype).at[:, :, 2, 2].set(J_zz)
        h_full = jnp.zeros((N, 3), dtype=J_zz.dtype)
        h_full = h_full.at[:, 0].set(jnp.broadcast_to(jnp.asarray(g), (N,)))
        h_full = h_full.at[:, 2].set(jnp.broadcast_to(jnp.asarray(h_z), (N,)))
        return cls(J_full, h_full, pauli=pauli)

    @classmethod
    def tfim_chain(
        cls,
        N: int,
        J: float = 1.0,
        g: float = 1.0,
        h_z: float = 0.0,
        *,
        periodic: bool = True,
        pauli: bool = True,
    ) -> "SpinHamiltonian":
        r"""Transverse-field Ising chain with one bond per pair of neighboring sites."""
        chain = Lattice.rectangular((N,), pbc=periodic)
        return cls.transverse_ising(coupling_matrix(chain, J), g, h_z, pauli=pauli)

    @classmethod
    def xxz_exchange(
        cls,
        J_xy: Array,
        J_zz: Array,
        h: Array | None = None,
        *,
        pauli: bool = True,
    ) -> "SpinHamiltonian":
        r"""Spin Hamiltonian with both transverse exchange $J_{xy}$ ($XX + YY$) and Ising coupling $J_{zz}$."""
        J_xy = jnp.asarray(J_xy, dtype=float)
        J_zz = jnp.asarray(J_zz, dtype=float)
        N = J_zz.shape[0]
        eye = jnp.eye(N, dtype=bool)
        J_xy = jnp.where(eye, 0.0, 0.5 * (J_xy + J_xy.T))
        J_zz = jnp.where(eye, 0.0, 0.5 * (J_zz + J_zz.T))
        J_full = jnp.zeros((N, N, 3, 3), dtype=J_zz.dtype)
        J_full = J_full.at[:, :, 0, 0].set(J_xy)
        J_full = J_full.at[:, :, 1, 1].set(J_xy)
        J_full = J_full.at[:, :, 2, 2].set(J_zz)
        h_full = jnp.zeros((N, 3), dtype=J_zz.dtype) if h is None else jnp.asarray(h)
        return cls(J_full, h_full, pauli=pauli)

    def __add__(self, other: "SpinHamiltonian") -> "SpinHamiltonian":
        if not isinstance(other, SpinHamiltonian):
            return NotImplemented
        if self.pauli != other.pauli:
            raise ValueError("Cannot add SpinHamiltonians with different pauli conventions.")
        return SpinHamiltonian(self.J + other.J, self.h + other.h, pauli=self.pauli)

    def __sub__(self, other: "SpinHamiltonian") -> "SpinHamiltonian":
        if not isinstance(other, SpinHamiltonian):
            return NotImplemented
        if self.pauli != other.pauli:
            raise ValueError("Cannot subtract SpinHamiltonians with different pauli conventions.")
        return SpinHamiltonian(self.J - other.J, self.h - other.h, pauli=self.pauli)

    def __neg__(self) -> "SpinHamiltonian":
        return SpinHamiltonian(-self.J, -self.h, pauli=self.pauli)

    def __mul__(self, scalar: float | Array) -> "SpinHamiltonian":
        return SpinHamiltonian(scalar * self.J, scalar * self.h, pauli=self.pauli)

    def __rmul__(self, scalar: float | Array) -> "SpinHamiltonian":
        return self.__mul__(scalar)

    def energy(self, state) -> Array:
        scale = 2.0 if self.pauli else 1.0
        # 1. Product SpinCoherent or ThermalSpinCoherent:
        if isinstance(state, (SpinCoherent, ThermalSpinCoherent)):
            m = scale * state.spin_expectations()  # (N, 3)
            E1 = -jnp.sum(self.h * m)
            E2 = -0.5 * jnp.einsum("ijab,ia,jb->", self.J, m, m)
            return E1 + E2

        # 2. TransformedState with CartanPhase on SpinCoherent / ThermalSpinCoherent:
        if isinstance(state, TransformedState) and isinstance(state.transformation, CartanPhase):
            ref = state.reference
            tr = state.transformation
            if isinstance(ref, (SpinCoherent, ThermalSpinCoherent)):
                if ref.spin == 0.5 and self.pauli:
                    # Fast O(N³) spin-1/2 Cartan contraction via geometry.spin_cartan!
                    from ..geometry import spin_cartan

                    u2 = ref.su2_matrices()
                    if isinstance(ref, SpinCoherent):
                        n_in = ref.bloch_vectors()
                        c = n_in[:, 2]
                        s_plus = 0.5 * (n_in[:, 0] + 1j * n_in[:, 1])
                    else:
                        r_in = 2.0 * ref.spin_expectations()
                        c = r_in[:, 2]
                        s_plus = 0.5 * (r_in[:, 0] + 1j * r_in[:, 1])
                    # NOTE convention: CartanPhase uses V(M) = exp(-i/2 sum M_{ij} Sz_i Sz_j)
                    # = exp(-i/8 sum M_{ij} sz_i sz_j) = exp(-i/4 sum_{i<j} M_{ij} sz_i sz_j),
                    # which matches spin_cartan.body_moments's M EXACTLY!
                    m_vec, C, _, _, _, _, _ = spin_cartan.body_moments(c, s_plus, tr.sym_M())
                    if tr.outer is not None:
                        R = tr.outer.so3_matrices()  # (N, 3, 3): u† σ_a u = ∑_b R[a, b] σ_b
                        m_lab = jnp.einsum("nab,nb->na", R, m_vec)
                        C_lab = jnp.einsum("iac,ijcd,jbd->ijab", R, C, R)
                    else:
                        m_lab, C_lab = m_vec, C
                    E1 = -jnp.sum(self.h * m_lab)
                    E2 = -0.5 * jnp.einsum("ijab,ijab->", self.J, C_lab)
                    return (E1 + E2).real

                # General arbitrary-spin-S CartanPhase via exact SU(2) Chebyshev/polynomial contractions:
                u2 = ref.su2_matrices()
                lam = ref.lam if isinstance(ref, ThermalSpinCoherent) else None
                N = self.h.shape[0]
                rows, cols = np.triu_indices(N, k=1)
                m = jax.vmap(lambda i: tr.su2_moments(u2, (i,), S=ref.spin, lam=lam))(
                    jnp.arange(N)
                )  # (N, 3)
                C = jax.vmap(lambda i, j: tr.su2_moments(u2, (i, j), S=ref.spin, lam=lam))(
                    rows, cols
                )  # (N(N-1)/2, 3, 3)
                E1 = -scale * jnp.sum(self.h * m.real)
                E2 = -(scale * scale) * jnp.sum(self.J[rows, cols] * C.real)
                return E1 + E2

            if isinstance(ref, ClusterState):
                return self._energy_cluster(ref, tr)

        # 3. Direct ClusterState (no Cartan entangler):
        if isinstance(state, ClusterState):
            return self._energy_cluster(state, None)

        # 4. Dedicated QSK ChartBState / ThermalChartBState delegate to their own energy:
        if hasattr(state, "_spin_energy"):
            return state._spin_energy(self)

        raise TypeError(f"SpinHamiltonian does not support state of type {type(state).__name__}.")

    def _energy_cluster(self, ref: ClusterState, tr: CartanPhase | None) -> Array:
        r"""Exact energy on partitioned 2-spin pair clusters ($d_c = 4$, PRD Study B)."""
        N_c, _, d_c = ref.charges.shape
        if d_c != 4:
            raise ValueError(f"SpinHamiltonian cluster evaluation expects pair clusters d_c=4, got {d_c}.")
        scale = 1.0 if self.pauli else 0.5
        sx, sy, sz = su2.paulis(jnp.complex128)
        I2 = jnp.eye(2, dtype=jnp.complex128)
        paulis = (scale * sx, scale * sy, scale * sz)
        # Local 4x4 operators for spin slot s ∈ {0, 1} inside a pair cluster:
        local_ops = [
            [jnp.kron(P, I2) for P in paulis],
            [jnp.kron(I2, P) for P in paulis],
        ]

        def eval_1(c_idx, O):
            if tr is None:
                psi_c = ref.psi[c_idx]
                return jnp.vdot(psi_c, O @ psi_c).real
            return tr.expect_cluster(ref.psi, ref.charges, (c_idx,), (O,)).real

        # Accumulate exact 1-body + intra-cluster 2-body + cross-cluster 2-body:
        total = jnp.zeros((), dtype=jnp.float64)
        for c_idx in range(N_c):
            H_loc = jnp.zeros((4, 4), dtype=jnp.complex128)
            for slot in range(2):
                i = 2 * c_idx + slot
                for a in range(3):
                    H_loc = H_loc - self.h[i, a] * local_ops[slot][a]
            i0, i1 = 2 * c_idx, 2 * c_idx + 1
            for a in range(3):
                for b in range(3):
                    H_loc = H_loc - self.J[i0, i1, a, b] * (local_ops[0][a] @ local_ops[1][b])
            total = total + eval_1(c_idx, H_loc)

        from ..group import sun

        for c1 in range(N_c):
            for c2 in range(c1 + 1, N_c):
                H12 = jnp.zeros((4, 4, 4, 4), dtype=jnp.complex128)
                for s1 in range(2):
                    i = 2 * c1 + s1
                    for s2 in range(2):
                        j = 2 * c2 + s2
                        for a in range(3):
                            for b in range(3):
                                coeff = self.J[i, j, a, b]
                                H12 = H12 - coeff * jnp.einsum(
                                    "mn,pq->mpnq", local_ops[s1][a], local_ops[s2][b]
                                )
                if tr is None:
                    total = total + jnp.einsum(
                        "m,p,mpnq,n,q->",
                        ref.psi[c1].conj(),
                        ref.psi[c2].conj(),
                        H12,
                        ref.psi[c1],
                        ref.psi[c2],
                    ).real
                else:
                    u_out = None if tr.outer is None else tr.outer.params
                    total = total + sun.cluster_cartan_expect_pair_tensor(
                        ref.psi, ref.charges, tr.sym_M(), c1, c2, H12, outer=u_out
                    ).real
        return total
