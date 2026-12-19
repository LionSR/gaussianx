r"""Native $D_4$ 5-irrep block reduction for the 2D square-lattice SC-Kondo model (`2501.05562`).

Decomposes an odd $L \times L$ square lattice (OBC or PBC) with a central Kondo impurity at
$(\lfloor L/2 \rfloor, \lfloor L/2 \rfloor)$ into the orthogonal $D_4$ irreducible blocks
$(A_1, A_2, B_1, B_2, E_x)$ (with $E_y$ identical to $E_x$ by $C_4$ symmetry, multiplicity $2$).

Because the impurity sits solely on orbit $0$ (index $0$ of $A_1$) and the global SC parity
operator factorizes across orthogonal irreps,

$$
\exp\!\left(\pm i \frac{\pi}{2}(N_\uparrow - N_\downarrow)\right)
= \prod_{k \in \{A_1, A_2, B_1, B_2, E_x, E_y\}}
  \exp\!\left(\pm i \frac{\pi}{2}(N_{k,\uparrow} - N_{k,\downarrow})\right),
$$

both equilibrium ground states and $D_4$-symmetric real-time quenches are **algebraically exact**
(matching full unreduced `sc_kondo_square_2d` to machine precision $< 10^{-12}$) while cutting
the cubic Pfaffian/eigenvalue dimension from $N = L^2$ to $m_{A_1} \approx N / 8$
(up to $\sim 500\times$ asymptotic FLOP reduction).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import functools

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ... import driver, lattice, minimizers, solvers
from ..._compat import replace
from ...gaussian import fermion_twist, fermions
from ...observable.mean_field import bdg_gap_step
from ...vqs import FermionGaussian
from ...vqs._base import _EnergyState, fermion_field
from ._common import SpinCorrelations
from .seeds import _bcs_even_and_singlet_states


# ---------------------------------------------------------------------------
# D4 Square-Lattice Geometry & Basis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class D4SquareGeometry:
    r"""Exact $D_4$ point-group orbit and 5-irrep basis decomposition of an odd $L \times L$ square lattice."""

    L: int
    periodic: bool
    t_h: float
    orbits: tuple[tuple[int, int, tuple[tuple[int, int], ...]], ...]
    n_orb: int
    w_orb: Array
    r2_orb: Array
    grid_oid: np.ndarray
    diag_oids: np.ndarray
    irrep_names: tuple[str, ...]
    multiplicities: tuple[float, ...]
    block_sizes: tuple[int, ...]
    h_blocks: tuple[Array, ...]
    oid_blocks: tuple[Array, ...]
    basis_blocks: tuple[np.ndarray, ...]
    basis_Ey: np.ndarray | None

    def orbit_to_grid(self, orb_values: Array) -> Array:
        """Map an `(n_orb,)` per-orbit array to the full `(L, L)` 2D lattice."""
        return jnp.asarray(orb_values)[jnp.asarray(self.grid_oid, dtype=jnp.int32)]

    def expand_state(self, state: D4BlockFermionState) -> FermionGaussian:
        r"""Reconstruct the exact full $4 L^2 \times 4 L^2$ Nambu covariance `FermionGaussian`."""
        N = self.L * self.L
        dtype = state.blocks[0].dtype
        G_blocks_out = [[jnp.zeros((N, N), dtype=dtype) for _ in range(4)] for _ in range(4)]

        pairs: list[tuple[np.ndarray, Array]] = list(
            zip(self.basis_blocks, state.blocks, strict=True)
        )
        if self.basis_Ey is not None:
            ex_idx = self.irrep_names.index("Ex")
            pairs.append((self.basis_Ey, state.blocks[ex_idx]))

        for Q_np, Gk in pairs:
            mk = Q_np.shape[1]
            Q = jnp.asarray(Q_np, dtype=dtype)
            for a in range(4):
                sa = slice(a * mk, (a + 1) * mk)
                for b in range(4):
                    sb = slice(b * mk, (b + 1) * mk)
                    G_blocks_out[a][b] = G_blocks_out[a][b] + Q @ Gk[sa, sb] @ Q.T

        rows = [jnp.concatenate(G_blocks_out[a], axis=1) for a in range(4)]
        G_full = jnp.concatenate(rows, axis=0)
        return FermionGaussian(0.5 * (G_full + G_full.conj().T))

    def project_state(self, state: FermionGaussian) -> D4BlockFermionState:
        r"""Project a $D_4$-symmetric full-lattice `FermionGaussian` onto the reduced $D_4$ irrep blocks."""
        Gf = state.Gamma_f
        N = self.L * self.L
        dtype = Gf.dtype
        blocks: list[Array] = []
        for Q_np in self.basis_blocks:
            Q = jnp.asarray(Q_np, dtype=dtype)
            rows = []
            for a in range(4):
                sa = slice(a * N, (a + 1) * N)
                cols = []
                for b in range(4):
                    sb = slice(b * N, (b + 1) * N)
                    cols.append(Q.T @ Gf[sa, sb] @ Q)
                rows.append(jnp.concatenate(cols, axis=1))
            Gk = jnp.concatenate(rows, axis=0)
            blocks.append(0.5 * (Gk + Gk.conj().T))
        return D4BlockFermionState(
            blocks=tuple(blocks),
            irrep_names=self.irrep_names,
            multiplicities=self.multiplicities,
        )


@functools.lru_cache(maxsize=32)
def build_d4_square_geometry(
    L: int,
    *,
    t_h: float = 1.0,
    periodic: bool = False,
) -> D4SquareGeometry:
    r"""Construct the exact $D_4$ orbit and 5-irrep (`A1, A2, B1, B2, Ex`) decomposition for an odd $L \times L$ square lattice."""
    if L < 1 or L % 2 == 0:
        raise ValueError(f"D4 square reduction requires odd L >= 1, got L={L}.")
    c = L // 2
    N = L * L
    orbits_raw: list[tuple[int, int, tuple[tuple[int, int], ...]]] = []
    grid_oid = np.zeros((L, L), dtype=np.int32)
    diag_oids = np.zeros(c + 1, dtype=np.int32)
    for dx in range(c + 1):
        for dy in range(dx + 1):
            pts = tuple(
                sorted(
                    {
                        (c + sx * a, c + sy * b)
                        for (a, b) in [(dx, dy), (dy, dx)]
                        for sx in (-1, 1)
                        for sy in (-1, 1)
                    }
                )
            )
            oid = len(orbits_raw)
            orbits_raw.append((dx, dy, pts))
            for ix, iy in pts:
                grid_oid[ix, iy] = oid
            if dx == dy:
                diag_oids[dx] = oid

    w_orb = np.array([len(o[2]) for o in orbits_raw], dtype=np.float64)
    r2_orb = np.array([float(o[0] ** 2 + o[1] ** 2) for o in orbits_raw], dtype=np.float64)

    if periodic:
        if N == 1:
            H_full = np.zeros((1, 1), dtype=np.float64)
        else:
            H_full = np.asarray(
                lattice.PeriodicLattice.hypercube((L, L)).hopping_matrix(t=t_h, dtype=jnp.float64)
            )
    else:
        hx = np.asarray(lattice.open_chain_hopping(L, t=t_h, dtype=jnp.float64))
        H_full = np.kron(hx, np.eye(L, dtype=np.float64)) + np.kron(
            np.eye(L, dtype=np.float64), hx
        )

    all_keys = ("A1", "A2", "B1", "B2", "Ex")
    irrep_cols: dict[str, list[np.ndarray]] = {k: [] for k in all_keys}
    irrep_oid: dict[str, list[int]] = {k: [] for k in all_keys}
    ey_cols: list[np.ndarray] = []

    def _vec(pts, fn) -> np.ndarray:
        v = np.zeros(N, dtype=np.float64)
        for ix, iy in pts:
            v[ix * L + iy] = fn(ix - c, iy - c)
        return v / np.linalg.norm(v)

    for oid, (dx, dy, pts) in enumerate(orbits_raw):
        irrep_cols["A1"].append(_vec(pts, lambda x, y: 1.0))
        irrep_oid["A1"].append(oid)
        if dx > dy:
            irrep_cols["B1"].append(_vec(pts, lambda x, y, d=dx: 1.0 if abs(x) == d else -1.0))
            irrep_oid["B1"].append(oid)
        if dy > 0:
            irrep_cols["B2"].append(_vec(pts, lambda x, y: float(np.sign(x * y))))
            irrep_oid["B2"].append(oid)
        if dx > dy > 0:
            irrep_cols["A2"].append(
                _vec(pts, lambda x, y, d=dx: float(np.sign(x * y)) * (1.0 if abs(x) == d else -1.0))
            )
            irrep_oid["A2"].append(oid)
        if dx > 0:
            if dy == 0:
                irrep_cols["Ex"].append(
                    _vec(pts, lambda x, y: float(np.sign(x)) if y == 0 else 0.0)
                )
                ey_cols.append(_vec(pts, lambda x, y: float(np.sign(y)) if x == 0 else 0.0))
                irrep_oid["Ex"].append(oid)
            elif dx == dy:
                irrep_cols["Ex"].append(_vec(pts, lambda x, y: float(np.sign(x))))
                ey_cols.append(_vec(pts, lambda x, y: float(np.sign(y))))
                irrep_oid["Ex"].append(oid)
            else:
                irrep_cols["Ex"].extend(
                    [
                        _vec(pts, lambda x, y, d=dx: float(np.sign(x)) if abs(x) == d else 0.0),
                        _vec(pts, lambda x, y, d=dy: float(np.sign(x)) if abs(x) == d else 0.0),
                    ]
                )
                ey_cols.extend(
                    [
                        _vec(pts, lambda x, y, d=dx: float(np.sign(y)) if abs(y) == d else 0.0),
                        _vec(pts, lambda x, y, d=dy: float(np.sign(y)) if abs(y) == d else 0.0),
                    ]
                )
                irrep_oid["Ex"].extend([oid, oid])

    names: list[str] = []
    mults: list[float] = []
    sizes: list[int] = []
    h_blks: list[Array] = []
    oid_blks: list[Array] = []
    q_blks: list[np.ndarray] = []
    for k in all_keys:
        if not irrep_cols[k]:
            continue
        Q = np.column_stack(irrep_cols[k])
        names.append(k)
        mults.append(2.0 if k == "Ex" else 1.0)
        sizes.append(int(Q.shape[1]))
        h_k = Q.T @ H_full @ Q
        h_blks.append(jnp.asarray(0.5 * (h_k + h_k.T), dtype=jnp.float64))
        oid_blks.append(jnp.asarray(irrep_oid[k], dtype=jnp.int32))
        q_blks.append(Q)

    q_ey = np.column_stack(ey_cols) if ey_cols else None
    return D4SquareGeometry(
        L=L,
        periodic=periodic,
        t_h=float(t_h),
        orbits=tuple(orbits_raw),
        n_orb=len(orbits_raw),
        w_orb=jnp.asarray(w_orb, dtype=jnp.float64),
        r2_orb=jnp.asarray(r2_orb, dtype=jnp.float64),
        grid_oid=grid_oid,
        diag_oids=diag_oids,
        irrep_names=tuple(names),
        multiplicities=tuple(mults),
        block_sizes=tuple(sizes),
        h_blocks=tuple(h_blks),
        oid_blocks=tuple(oid_blks),
        basis_blocks=tuple(q_blks),
        basis_Ey=q_ey,
    )


# ---------------------------------------------------------------------------
# D4 Block Variational State PyTree
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class D4BlockFermionState(_EnergyState):
    r"""$D_4$ block-diagonal pure fermionic Gaussian state across active irreps `(A1, A2, B1, B2, Ex)`.

    Each block `blocks[k]` is a $4 m_k \times 4 m_k$ Nambu covariance matrix
    $\Gamma_{f, k} = \langle C_k C_k^\dagger \rangle$ in gaussianx $(\downarrow, \uparrow)$
    ordering, carrying multiplicity `multiplicities[k]` (`2.0` for `Ex`, `1.0` otherwise).
    Implements the full `VariationalState` manifold protocol for `minimizers.riemannian_bb`
    and `driver.RealTime`.
    """

    blocks: tuple[Array, ...]
    irrep_names: tuple[str, ...] = field(metadata={"static": True})
    multiplicities: tuple[float, ...] = field(metadata={"static": True})
    sector = "d4_fermion"

    def is_pure(self) -> Array:
        r"""Check purity $\Gamma_{f,k}^2 = \Gamma_{f,k}$ on every irrep block."""
        defects = jnp.stack(
            [jnp.max(jnp.abs(G @ G - G)) for G in self.blocks]
        )
        return jnp.max(defects) < 1e-6

    def retract(self) -> D4BlockFermionState:
        """Project every irrep block back onto the pure fermionic Gaussian manifold."""
        return D4BlockFermionState(
            blocks=tuple(fermions.project_pure(G) for G in self.blocks),
            irrep_names=self.irrep_names,
            multiplicities=self.multiplicities,
        )

    def retract_step(
        self, tangent: D4BlockFermionState, step: float | Array
    ) -> D4BlockFermionState:
        """Exact particle–hole-preserving Cayley retraction step on every irrep block."""
        return D4BlockFermionState(
            blocks=tuple(
                fermions.paired_cayley_retract(G, dG, step).astype(G.dtype)
                for G, dG in zip(self.blocks, tangent.blocks, strict=True)
            ),
            irrep_names=self.irrep_names,
            multiplicities=self.multiplicities,
        )

    def tangent_inner(
        self, u: D4BlockFermionState, v: D4BlockFermionState
    ) -> Array:
        r"""Multiplicity-weighted Frobenius inner product $\sum_k \mathrm{mult}_k\,\mathrm{Re}\,\mathrm{Tr}(u_k^\dagger v_k)$."""
        return sum(
            m * jnp.real(jnp.sum(a.conj() * b))
            for m, a, b in zip(self.multiplicities, u.blocks, v.blocks, strict=True)
        )

    def evolution_state(
        self, H: object, *, real_time: bool
    ) -> D4BlockFermionState:
        """Promote blocks to complex dtype when real-time or complex Hamiltonian requires it."""
        need_complex = real_time or bool(getattr(H, "complex_frame", True))
        if not need_complex or all(jnp.iscomplexobj(G) for G in self.blocks):
            return self
        return D4BlockFermionState(
            blocks=tuple(G.astype(jnp.result_type(G, 1j)) for G in self.blocks),
            irrep_names=self.irrep_names,
            multiplicities=self.multiplicities,
        )

    def _mean_fields(self, H: object) -> tuple[Array, ...]:
        grads = jax.grad(H.energy)(self).blocks
        return tuple(
            fermion_field(FermionGaussian(g / mult))
            for g, mult in zip(grads, self.multiplicities, strict=True)
        )

    def real_time_rhs(self, H: object) -> D4BlockFermionState:
        r"""Exact real-time TDVP velocity $\dot{\Gamma}_k = -i [h_{f,k}, \Gamma_k]$."""
        state = self.evolution_state(H, real_time=True)
        h_fields = state._mean_fields(H)
        return D4BlockFermionState(
            blocks=tuple(
                fermions.real_time_rhs(G, hf)
                for G, hf in zip(state.blocks, h_fields, strict=True)
            ),
            irrep_names=state.irrep_names,
            multiplicities=state.multiplicities,
        )

    def imaginary_time_rhs(self, H: object, T=None) -> D4BlockFermionState:
        r"""Exact imaginary-time TDVP descent velocity on every $D_4$ irrep block."""
        if T is not None:
            raise NotImplementedError(
                "D4BlockFermionState currently supports T=0 pure-state imaginary-time TDVP."
            )
        state = self.evolution_state(H, real_time=False)
        h_fields = state._mean_fields(H)
        is_real = not any(jnp.iscomplexobj(G) for G in state.blocks)
        new_blocks = []
        for G, hf in zip(state.blocks, h_fields, strict=True):
            dG = fermions.imaginary_time_rhs(G, hf)
            new_blocks.append(jnp.real(dG) if is_real else dG)
        return D4BlockFermionState(
            blocks=tuple(new_blocks),
            irrep_names=state.irrep_names,
            multiplicities=state.multiplicities,
        )


# ---------------------------------------------------------------------------
# D4 Block-Reduced 2D SC-Kondo Hamiltonian
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class D4SCKondoHamiltonian:
    r"""Exact $D_4$ 5-irrep block-reduced 2D square-lattice SC-Kondo Hamiltonian (`2501.05562`).

    Evaluates the exact same variational energy, gradients, real-time TDVP dynamics, and
    observables as `sc_kondo_square_2d` restricted to the $D_4$-invariant manifold, using
    only the reduced irrep blocks `(A1, A2, B1, B2, Ex)`.
    """

    h_blocks: tuple[Array, ...]
    w_orb: Array
    oid_blocks: tuple[Array, ...]
    U_attr: Array
    J: Array
    hz: Array
    sigma_x_imp: Array
    L: int = field(metadata={"static": True})
    n_orb: int = field(metadata={"static": True})
    irrep_names: tuple[str, ...] = field(metadata={"static": True})
    multiplicities: tuple[float, ...] = field(metadata={"static": True})
    t_h: float = field(default=1.0, metadata={"static": True})
    fixed_parity: int | None = field(default=None, metadata={"static": True})
    bcs_only: bool = field(default=False, metadata={"static": True})
    periodic: bool = field(default=False, metadata={"static": True})
    sector = "d4_fermion"
    complex_frame = True

    def __post_init__(self):
        if self.fixed_parity not in (None, 1, -1):
            raise ValueError(
                f"fixed_parity must be None, +1, or -1, got {self.fixed_parity!r}."
            )

    @property
    def geometry(self) -> D4SquareGeometry:
        """Cached `D4SquareGeometry` for basis expansion, projection, and 2D grid mapping."""
        return build_d4_square_geometry(self.L, t_h=self.t_h, periodic=self.periodic)

    def _theta_for_block(self, mk: int, rdtype) -> Array:
        return jnp.concatenate(
            [jnp.full(mk, -0.5 * jnp.pi, dtype=rdtype), jnp.full(mk, 0.5 * jnp.pi, dtype=rdtype)]
        )

    def _non_a1_parity_plus(self, blocks: tuple[Array, ...]) -> Array:
        cdtype = jnp.result_type(blocks[0], 1j)
        rdtype = blocks[0].real.dtype
        p_other = jnp.asarray(1.0 + 0.0j, dtype=cdtype)
        for k_i in range(1, len(blocks)):
            Gk = blocks[k_i]
            mk = Gk.shape[-1] // 4
            Gm_k = fermions.majorana_covariance(Gk)
            th_k = self._theta_for_block(mk, rdtype)
            pk = fermion_twist.fermion_twisted_expect(Gm_k, th_k, is_majorana=True)
            p_other = p_other * (pk * pk if self.multiplicities[k_i] == 2.0 else pk)
        return p_other

    def energy(self, state: D4BlockFermionState) -> Array:
        r"""Exact $D_4$-reduced variational energy matching `sc_kondo_square_2d.energy` to machine precision."""
        Gs = state.blocks
        dtype = Gs[0].dtype
        cdtype = jnp.result_type(dtype, 1j)
        rdtype = Gs[0].real.dtype
        s = self.sigma_x_imp

        E_kin = jnp.zeros((), dtype=dtype)
        n_dn_orb = jnp.zeros(self.n_orb, dtype=dtype)
        n_up_orb = jnp.zeros(self.n_orb, dtype=dtype)
        cross_orb = jnp.zeros(self.n_orb, dtype=dtype)
        pair_orb = jnp.zeros(self.n_orb, dtype=dtype)

        for hk, oid_k, mult_k, Gk in zip(
            self.h_blocks, self.oid_blocks, self.multiplicities, Gs, strict=True
        ):
            mk = hk.shape[0]
            nmk = 2 * mk
            rho = Gk[nmk:, nmk:]
            E_kin = E_kin + mult_k * jnp.sum(hk * (rho[:mk, :mk] + rho[mk:, mk:]))
            pair_orb = pair_orb.at[oid_k].add(mult_k * jnp.diagonal(Gk[nmk + mk :, :mk]))
            if not self.bcs_only:
                n_dn_orb = n_dn_orb.at[oid_k].add(mult_k * jnp.diagonal(rho[:mk, :mk]))
                n_up_orb = n_up_orb.at[oid_k].add(mult_k * jnp.diagonal(rho[mk:, mk:]))
                cross_orb = cross_orb.at[oid_k].add(mult_k * jnp.diagonal(rho[mk:, :mk]))

        pr = pair_orb / self.w_orb
        pr_sq = pr.real * pr.real + pr.imag * pr.imag if jnp.iscomplexobj(pr) else pr * pr
        if self.bcs_only:
            E_hubb = -self.U_attr * jnp.sum(self.w_orb * pr_sq)
        else:
            n_dn = n_dn_orb / self.w_orb
            n_up = n_up_orb / self.w_orb
            cr = cross_orb / self.w_orb
            cr_sq = cr.real * cr.real + cr.imag * cr.imag if jnp.iscomplexobj(cr) else cr * cr
            E_hubb = -self.U_attr * jnp.sum(self.w_orb * (n_up * n_dn - cr_sq + pr_sq))

        # Impurity sits at orbit 0 = index 0 of A1 block:
        Gf1 = Gs[0]
        m1 = self.h_blocks[0].shape[0]
        nm1 = 2 * m1
        rho1 = Gf1[nm1:, nm1:]
        E_Sx = 0.25 * s * self.J * (rho1[m1, 0] + rho1[0, m1])

        Gm1 = fermions.majorana_covariance(Gf1)
        th1 = self._theta_for_block(m1, rdtype)
        idx0 = jnp.array([0, m1], dtype=jnp.int32)
        rows_cd = fermion_twist.mode_majorana_rows(nm1, idx0, dagger=True, dtype=cdtype)
        rows_c = fermion_twist.mode_majorana_rows(nm1, idx0, dagger=False, dtype=cdtype)
        p_other_p = self._non_a1_parity_plus(Gs)

        if self.fixed_parity is not None:
            p1_p, G1_p = fermion_twist.fermion_twisted_2pt(
                Gm1, th1, rows_cd, rows_c, is_majorana=True, return_expect=True
            )
            phase = jnp.asarray(1.0 + 0.0j if self.fixed_parity > 0 else 1.0j, dtype=cdtype)
            p_tot = phase * p_other_p * p1_p
            rho_P0 = phase * p_other_p * G1_p
        else:
            p1_p, G1_p, p1_m, G1_m = fermion_twist.fermion_twisted_2pt_pair(
                Gm1, th1, rows_cd, rows_c, is_majorana=True
            )
            p_other_m = jnp.conj(p_other_p)
            c_p = 0.5 * (1.0 + 1j)
            c_m = 0.5 * (1.0 - 1j)
            p_tot = c_p * p_other_p * p1_p + c_m * p_other_m * p1_m
            rho_P0 = c_p * p_other_p * G1_p + c_m * p_other_m * G1_m

        E_PSy = 0.25 * self.J * (-rho_P0[1, 0] + rho_P0[0, 1])
        E_PSz = 0.25 * s * self.J * (rho_P0[1, 1] - rho_P0[0, 0])
        E_Phz = -0.5 * s * self.hz * p_tot
        return jnp.real(E_kin + E_hubb + E_Sx + E_PSy + E_PSz + E_Phz)

    def impurity_mz(self, state: D4BlockFermionState) -> Array:
        r"""Exact impurity magnetization $\langle \sigma^z_{\mathrm{imp}} \rangle = \sigma^x_{\mathrm{imp}} \langle P_{\mathrm{bath}} \rangle$."""
        Gs = state.blocks
        cdtype = jnp.result_type(Gs[0], 1j)
        rdtype = Gs[0].real.dtype
        p_all_p = jnp.asarray(1.0 + 0.0j, dtype=cdtype)
        for mult_k, Gk in zip(self.multiplicities, Gs, strict=True):
            mk = Gk.shape[-1] // 4
            Gm_k = fermions.majorana_covariance(Gk)
            pk = fermion_twist.fermion_twisted_expect(
                Gm_k, self._theta_for_block(mk, rdtype), is_majorana=True
            )
            p_all_p = p_all_p * (pk * pk if mult_k == 2.0 else pk)
        if self.fixed_parity is not None:
            phase = jnp.asarray(1.0 + 0.0j if self.fixed_parity > 0 else 1.0j, dtype=cdtype)
            p_tot = phase * p_all_p
        else:
            p_tot = 0.5 * (1.0 + 1j) * p_all_p + 0.5 * (1.0 - 1j) * jnp.conj(p_all_p)
        return jnp.real(self.sigma_x_imp * p_tot)

    def impurity_sz(self, state: D4BlockFermionState) -> Array:
        r"""Impurity spin $\langle s^z_{\mathrm{imp}} \rangle = \langle \sigma^z_{\mathrm{imp}} \rangle / 2$."""
        return 0.5 * self.impurity_mz(state)

    def local_densities(self, state: D4BlockFermionState) -> tuple[Array, Array]:
        r"""Return per-orbit site densities $(\langle n_{o,\downarrow} \rangle, \langle n_{o,\uparrow} \rangle)$ of shape `(n_orb,)`."""
        rdtype = state.blocks[0].real.dtype
        n_dn_orb = jnp.zeros(self.n_orb, dtype=rdtype)
        n_up_orb = jnp.zeros(self.n_orb, dtype=rdtype)
        for oid_k, mult_k, Gk in zip(
            self.oid_blocks, self.multiplicities, state.blocks, strict=True
        ):
            mk = Gk.shape[-1] // 4
            nmk = 2 * mk
            rho = Gk[nmk:, nmk:]
            n_dn_orb = n_dn_orb.at[oid_k].add(mult_k * jnp.real(jnp.diagonal(rho[:mk, :mk])))
            n_up_orb = n_up_orb.at[oid_k].add(mult_k * jnp.real(jnp.diagonal(rho[mk:, mk:])))
        return n_dn_orb / self.w_orb, n_up_orb / self.w_orb

    def bath_number(self, state: D4BlockFermionState) -> Array:
        r"""Exact total bath electron number $\langle N \rangle = \sum_o w_o (\langle n_{o,\downarrow} \rangle + \langle n_{o,\uparrow} \rangle)$."""
        n_dn, n_up = self.local_densities(state)
        return jnp.sum(self.w_orb * (n_dn + n_up))

    def bath_parity(self, state: D4BlockFermionState) -> Array:
        r"""Exact total bath fermion parity $\langle (-1)^N \rangle = \prod_k \langle (-1)^{N_k} \rangle^{\mathrm{mult}_k}$."""
        rdtype = state.blocks[0].real.dtype
        par = jnp.asarray(1.0, dtype=rdtype)
        for mult_k, Gk in zip(self.multiplicities, state.blocks, strict=True):
            Gm_k = fermions.majorana_covariance(Gk)
            pk = jnp.real(fermion_twist.fermion_parity_expect(Gm_k, is_majorana=True))
            par = par * (pk * pk if mult_k == 2.0 else pk)
        return par

    def pair_amplitudes(self, state: D4BlockFermionState) -> Array:
        r"""Per-orbit local pairing amplitude $\langle c_{o,\downarrow} c_{o,\uparrow} \rangle$ of shape `(n_orb,)`."""
        dtype = state.blocks[0].dtype
        pair_orb = jnp.zeros(self.n_orb, dtype=dtype)
        for oid_k, mult_k, Gk in zip(
            self.oid_blocks, self.multiplicities, state.blocks, strict=True
        ):
            mk = Gk.shape[-1] // 4
            nmk = 2 * mk
            pair_orb = pair_orb.at[oid_k].add(mult_k * jnp.diagonal(Gk[:mk, nmk + mk :]))
        return pair_orb / self.w_orb

    def pairing_profile(self, state: D4BlockFermionState) -> Array:
        r"""Per-orbit self-consistent local SC order parameter $\Delta_o = U_{\mathrm{attr}} \langle c_{o,\downarrow} c_{o,\uparrow} \rangle$."""
        return self.U_attr * self.pair_amplitudes(state)

    def spin_correlations(self, state: D4BlockFermionState) -> SpinCorrelations:
        r"""Exact per-orbit site spin correlations $\chi^\gamma_o = \langle \sigma^\gamma_{\mathrm{imp}} \sigma^\gamma_{l \in o} \rangle / 4$.

        Returns `SpinCorrelations` where `chi_x, chi_y, chi_z, chi` have shape `(n_orb,)`
        (per-site value on each $D_4$ orbit, liftable to `(L, L)` via `H.geometry.orbit_to_grid`)
        and `sum_chi = sum(w_orb * chi)` is the exact full-lattice sum $\sum_{l=1}^{L^2} \chi_l$.
        """
        Gs = state.blocks
        cdtype = jnp.result_type(Gs[0], 1j)
        rdtype = Gs[0].real.dtype
        s = self.sigma_x_imp

        # Evaluate per-block twisted expectations & 2-point diagonals across ALL irreps
        p_plus_list: list[Array] = []
        rP_plus_list: list[Array] = []
        rP_minus_list: list[Array] = []
        cx_orb = jnp.zeros(self.n_orb, dtype=rdtype)

        for oid_k, mult_k, Gk in zip(self.oid_blocks, self.multiplicities, Gs, strict=True):
            mk = Gk.shape[-1] // 4
            nmk = 2 * mk
            rho = Gk[nmk:, nmk:]
            cx_k = 0.25 * s * jnp.real(jnp.diagonal(rho[mk:, :mk]) + jnp.diagonal(rho[:mk, mk:]))
            cx_orb = cx_orb.at[oid_k].add(mult_k * cx_k)

            Gm_k = fermions.majorana_covariance(Gk)
            th_k = self._theta_for_block(mk, rdtype)
            all_idx = jnp.arange(nmk, dtype=jnp.int32)
            rows_cd = fermion_twist.mode_majorana_rows(nmk, all_idx, dagger=True, dtype=cdtype)
            rows_c = fermion_twist.mode_majorana_rows(nmk, all_idx, dagger=False, dtype=cdtype)
            if self.fixed_parity is not None:
                pk_p, rP_p = fermion_twist.fermion_twisted_2pt(
                    Gm_k, th_k, rows_cd, rows_c, is_majorana=True, return_expect=True
                )
                p_plus_list.append(pk_p)
                rP_plus_list.append(rP_p)
            else:
                pk_p, rP_p, _, rP_m = fermion_twist.fermion_twisted_2pt_pair(
                    Gm_k, th_k, rows_cd, rows_c, is_majorana=True
                )
                p_plus_list.append(pk_p)
                rP_plus_list.append(rP_p)
                rP_minus_list.append(rP_m)

        cy_orb = jnp.zeros(self.n_orb, dtype=rdtype)
        cz_orb = jnp.zeros(self.n_orb, dtype=rdtype)
        n_blks = len(Gs)

        for k_i in range(n_blks):
            mk = Gs[k_i].shape[-1] // 4
            oid_k = self.oid_blocks[k_i]
            mult_k = self.multiplicities[k_i]
            # Product of parity factors over all OTHER irrep copies (including Ey when k_i == Ex!)
            p_rest_p = jnp.asarray(1.0 + 0.0j, dtype=cdtype)
            for k_j in range(n_blks):
                if k_j == k_i:
                    if mult_k == 2.0:
                        p_rest_p = p_rest_p * p_plus_list[k_j]
                else:
                    pj = p_plus_list[k_j]
                    p_rest_p = p_rest_p * (pj * pj if self.multiplicities[k_j] == 2.0 else pj)

            if self.fixed_parity is not None:
                phase = jnp.asarray(1.0 + 0.0j if self.fixed_parity > 0 else 1.0j, dtype=cdtype)
                rP_k = phase * p_rest_p * rP_plus_list[k_i]
            else:
                p_rest_m = jnp.conj(p_rest_p)
                rP_k = (
                    0.5 * (1.0 + 1j) * p_rest_p * rP_plus_list[k_i]
                    + 0.5 * (1.0 - 1j) * p_rest_m * rP_minus_list[k_i]
                )

            cy_k = 0.25 * jnp.real(-jnp.diagonal(rP_k[mk:, :mk]) + jnp.diagonal(rP_k[:mk, mk:]))
            cz_k = 0.25 * s * jnp.real(jnp.diagonal(rP_k[mk:, mk:]) - jnp.diagonal(rP_k[:mk, :mk]))
            cy_orb = cy_orb.at[oid_k].add(mult_k * cy_k)
            cz_orb = cz_orb.at[oid_k].add(mult_k * cz_k)

        chi_x = cx_orb / self.w_orb
        chi_y = cy_orb / self.w_orb
        chi_z = cz_orb / self.w_orb
        chi = chi_x + chi_y + chi_z
        return SpinCorrelations(
            chi_x=chi_x,
            chi_y=chi_y,
            chi_z=chi_z,
            chi=chi,
            sum_chi=jnp.sum(self.w_orb * chi),
        )


# ---------------------------------------------------------------------------
# Builders, Self-Consistent D4 BCS Seeds, and Ground-State Solver
# ---------------------------------------------------------------------------


def sc_kondo_square_2d_d4(
    L: int,
    U: float,
    J: float,
    *,
    t_h: float = 1.0,
    mu: float | None = None,
    hz: float = 0.0,
    sigma_x_imp: float = 1.0,
    fixed_parity: int | None = None,
    bcs_only: bool = False,
    periodic: bool = False,
) -> D4SCKondoHamiltonian:
    r"""Build a native $D_4$ 5-irrep block-reduced 2D $L \times L$ SC-Kondo Hamiltonian (`2501.05562`).

    Requires odd $L \ge 1$ so the Kondo impurity sits at the $D_4$-invariant lattice center
    $(\lfloor L/2 \rfloor, \lfloor L/2 \rfloor)$. At half-filling, particle–hole symmetry
    fixes $\mu = -U / 2$ (or $\mu = 0$ when `bcs_only=True`).
    """
    geom = build_d4_square_geometry(L, t_h=t_h, periodic=periodic)
    mu_val = (0.0 if bcs_only else -0.5 * U) if mu is None else mu
    h_blocks = tuple(
        hb - mu_val * jnp.eye(hb.shape[0], dtype=jnp.float64) for hb in geom.h_blocks
    )
    return D4SCKondoHamiltonian(
        h_blocks=h_blocks,
        w_orb=geom.w_orb,
        oid_blocks=geom.oid_blocks,
        U_attr=jnp.asarray(U, dtype=jnp.float64),
        J=jnp.asarray(J, dtype=jnp.float64),
        hz=jnp.asarray(hz, dtype=jnp.float64),
        sigma_x_imp=jnp.asarray(sigma_x_imp, dtype=jnp.float64),
        L=L,
        n_orb=geom.n_orb,
        irrep_names=geom.irrep_names,
        multiplicities=geom.multiplicities,
        t_h=float(t_h),
        fixed_parity=fixed_parity,
        bcs_only=bcs_only,
        periodic=periodic,
    )


@jax.jit
def _d4_bulk_gap_loop(h_blocks, oid_blocks, multiplicities, w_orb, U, d0, n_iter):
    def step(d_orb):
        d_new = jnp.zeros_like(d_orb)
        for hk, oid_k, mult_k in zip(h_blocks, oid_blocks, multiplicities, strict=True):
            if hk.shape[0]:
                d_new = d_new.at[oid_k].add(mult_k * bdg_gap_step(hk, d_orb[oid_k], U))
        return jnp.maximum(d_new / w_orb, 1e-5)

    tol = 1e-10
    sol = solvers.fixed_point(step, d0, mixing=0.5, tol=tol, max_steps=n_iter)
    return replace(
        sol, value=jnp.where((sol.residual < tol) & (sol.steps < n_iter), step(sol.value), sol.value)
    )


def d4_sc_bulk_gap(
    geom: D4SquareGeometry, U: float, *, n_iter: int = 200, raise_on_unconverged: bool = False
) -> np.ndarray:
    r"""Fast self-consistent bulk SC gap profile per $D_4$ orbit.

    The gap iteration stops at `n_iter` steps or a change below $10^{-10}$. Seeds accept an
    unconverged profile; pass `raise_on_unconverged=True` where the gap itself is the result.
    """
    d0 = jnp.full((geom.n_orb,), max(0.25 * float(U), 0.05), dtype=jnp.float64)
    sol = _d4_bulk_gap_loop(
        geom.h_blocks, geom.oid_blocks, geom.multiplicities, geom.w_orb, float(U), d0, n_iter
    )
    return np.array((sol.checked() if raise_on_unconverged else sol).value)


def d4_bcs_parity_seeds(
    H: D4SCKondoHamiltonian,
    *,
    local_flip_odd: bool = True,
    d_orb: np.ndarray | None = None,
) -> tuple[D4BlockFermionState, D4BlockFermionState]:
    r"""Build exact spin-symmetric even (doublet) and odd (singlet) $D_4$ BCS seeds.

    Returns `(doublet_seed, singlet_seed)` with exact total bath parities $(+1, -1)$
    and exact half-filling.
    """
    geom = H.geometry
    U_val = float(H.U_attr)
    if d_orb is None:
        d_orb = d4_sc_bulk_gap(geom, U_val)
    d_odd = d_orb.copy()
    if local_flip_odd:
        d_odd[0] = -0.3 * d_orb[0]

    # Effective half-filled hopping h_eff = h_bare (since h_blocks = h_bare - mu I with -mu = +U/2)
    G_A1_even, _ = _bcs_even_and_singlet_states(geom.h_blocks[0], d_orb)
    _, G_A1_odd = _bcs_even_and_singlet_states(geom.h_blocks[0], d_odd)
    G_others = tuple(
        _bcs_even_and_singlet_states(
            geom.h_blocks[k_i], d_orb[np.asarray(geom.oid_blocks[k_i])]
        )[0]
        for k_i in range(1, len(geom.h_blocks))
    )
    return (
        D4BlockFermionState(
            blocks=(G_A1_even, *G_others),
            irrep_names=geom.irrep_names,
            multiplicities=geom.multiplicities,
        ),
        D4BlockFermionState(
            blocks=(G_A1_odd, *G_others),
            irrep_names=geom.irrep_names,
            multiplicities=geom.multiplicities,
        ),
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class _D4RealProxy:
    """Internal real-frame proxy preserving `float64` blocks during imaginary-time BB."""

    inner: D4SCKondoHamiltonian
    sector = "d4_fermion"
    complex_frame = False

    def energy(self, state: D4BlockFermionState) -> Array:
        return self.inner.energy(state)


@jax.jit
def _run_d4_riemannian_bb(
    H_run: D4SCKondoHamiltonian | _D4RealProxy,
    state0: D4BlockFermionState,
    tol: float,
    max_steps: int,
    alpha0: float,
) -> minimizers.Minimum:
    def _tangent_and_slope(st: D4BlockFermionState) -> tuple[D4BlockFermionState, Array]:
        v = st.imaginary_time_rhs(H_run)
        return v, -st.tangent_inner(v, v)

    sol = minimizers.riemannian_bb(
        H_run.energy,
        _tangent_and_slope,
        D4BlockFermionState.retract_step,
        state0,
        tol=tol,
        max_steps=max_steps,
        alpha0=alpha0,
        alpha_min=1.0e-3,
        alpha_max=15.0,
        history=8,
    )
    return sol._replace(x=sol.x.retract())


def solve_d4_ground(
    H: D4SCKondoHamiltonian,
    init: D4BlockFermionState,
    *,
    dt: float = 0.05,
    tol: float = 1e-8,
    max_steps: int = 600,
    raise_on_unconverged: bool = False,
) -> driver.StationaryPoint[D4BlockFermionState]:
    r"""Relax a `D4BlockFermionState` to a variational ground state of `H` via compiled Riemannian Cayley-BB."""
    is_real = not any(jnp.iscomplexobj(G) for G in init.blocks) and not any(
        jnp.iscomplexobj(x) for x in jax.tree.leaves(H)
    )
    H_run = _D4RealProxy(H) if is_real else H
    state0 = init if is_real else init.evolution_state(H, real_time=False)
    sol = _run_d4_riemannian_bb(H_run, state0, tol, max_steps, max(dt, 0.25))
    steps_i, res_val = jax.device_get((sol.steps, sol.gradient))
    sp = driver.StationaryPoint(sol.x, int(steps_i), float(res_val))
    if raise_on_unconverged and sp.residual > tol:
        raise RuntimeError(
            f"solve_d4_ground did not reach tol={tol:.3g} in {sp.steps} steps "
            f"(residual={sp.residual:.3g})."
        )
    return sp


__all__ = [
    "D4BlockFermionState",
    "D4SCKondoHamiltonian",
    "D4SquareGeometry",
    "build_d4_square_geometry",
    "d4_bcs_parity_seeds",
    "d4_sc_bulk_gap",
    "sc_kondo_square_2d_d4",
    "solve_d4_ground",
]
