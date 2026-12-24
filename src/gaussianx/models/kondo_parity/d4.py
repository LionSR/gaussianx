r"""Native $D_4$ 5-irrep block reduction for the 2D square-lattice SC-Kondo model (`2501.05562`).

Decomposes an odd $L \times L$ square lattice (OBC or PBC) with a central Kondo impurity at
$(\lfloor L/2 \rfloor, \lfloor L/2 \rfloor)$ into the orthogonal $D_4$ irreducible blocks
$(A_1, A_2, B_1, B_2, E_x)$ (with $E_y$ identical to $E_x$ by $C_4$ symmetry, multiplicity $2$).

Because the impurity sits solely on orbit $0$ (index $0$ of $A_1$) and the global SC parity
operator factorizes across orthogonal irreps,

$$
\exp(\pm i \pi S^z) = \prod_{k \in \{A_1, A_2, B_1, B_2, E_x, E_y\}} \exp(\pm i \pi S^z_k),
\qquad S^z_k = \tfrac{1}{2}(N_{k,\uparrow} - N_{k,\downarrow}),
$$

both equilibrium ground states and $D_4$-symmetric real-time quenches are **algebraically exact**
(matching full unreduced `sc_kondo_square_2d` to machine precision $< 10^{-12}$) while cutting
the cubic Pfaffian/eigenvalue dimension from $N = L^2$ to $m_{A_1} \approx N / 8$
(up to $\sim 500\times$ asymptotic FLOP reduction).
"""

from __future__ import annotations

from copy import replace
from dataclasses import dataclass, field
import functools
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ... import lattice, minimizers, solvers
from ...gaussian import fermion_twist, fermions
from ...observable.mean_field import bdg_gap_step
from ...results import SolveResult
from ...transformations.parity import SpinParityDecoupling
from ...vqs import FermionGaussian
from ...vqs._base import EnergyState, fermion_field
from ._common import SpinCorrelations, _parity_spin_yz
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
        pairs = list(zip(self.basis_blocks, state.blocks, strict=True))
        if self.basis_Ey is not None:
            pairs.append((self.basis_Ey, state.blocks[self.irrep_names.index("Ex")]))

        G = jnp.zeros((4, N, 4, N), dtype=dtype)
        for basis, block in pairs:
            m = basis.shape[1]
            Q = jnp.asarray(basis, dtype=dtype)
            G = G + jnp.einsum("ik,akbl,jl->aibj", Q, block.reshape(4, m, 4, m), Q)
        G = G.reshape(4 * N, 4 * N)
        return FermionGaussian(0.5 * (G + G.conj().T))

    def project_state(self, state: FermionGaussian) -> D4BlockFermionState:
        r"""Project a $D_4$-symmetric full-lattice `FermionGaussian` onto the reduced $D_4$ irrep blocks."""
        N = self.L * self.L
        G = state.Gamma_f.reshape(4, N, 4, N)
        blocks = []
        for basis in self.basis_blocks:
            m = basis.shape[1]
            Q = jnp.asarray(basis, dtype=G.dtype)
            block = jnp.einsum("ik,aibj,jl->akbl", Q, G, Q).reshape(4 * m, 4 * m)
            blocks.append(0.5 * (block + block.conj().T))
        return D4BlockFermionState(tuple(blocks), self.irrep_names, self.multiplicities)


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

    H_full = np.asarray(
        lattice.rectangular_hopping((L, L), t=t_h, pbc=periodic, dtype=jnp.float64)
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
class D4BlockFermionState(EnergyState):
    r"""$D_4$ block-diagonal pure fermionic Gaussian state across active irreps `(A1, A2, B1, B2, Ex)`.

    Each block `blocks[k]` is a $4 m_k \times 4 m_k$ Nambu covariance matrix
    $\Gamma_{f, k} = \langle C_k C_k^\dagger \rangle$ in gaussianx $(\downarrow, \uparrow)$
    ordering, carrying multiplicity `multiplicities[k]` (`2.0` for `Ex`, `1.0` otherwise).
    Implements the full `VariationalState` manifold protocol for `minimizers.LBFGS`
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
        return replace(self, blocks=tuple(fermions.project_pure(G) for G in self.blocks))

    def retract_step(
        self, tangent: D4BlockFermionState, step: float | Array
    ) -> D4BlockFermionState:
        """Exact particle–hole-preserving Cayley retraction step on every irrep block."""
        blocks = tuple(
            fermions.paired_cayley_retract(G, dG, step).astype(G.dtype)
            for G, dG in zip(self.blocks, tangent.blocks, strict=True)
        )
        return replace(self, blocks=blocks)

    def tangent_chart(self):
        r"""Scale the generator of each irrep by the inverse square root of its multiplicity."""
        def point(v):
            def rotate(G, k, mult):
                return fermions.apply_paired_cayley_generator(G, k, mult**-0.5, polish=False)

            blocks = jax.tree.map(rotate, self.blocks, v.blocks, self.multiplicities)
            return replace(self, blocks=blocks)

        return point

    def riemannian_grad(self, grad: D4BlockFermionState) -> D4BlockFermionState:
        r"""Projected energy gradient for the multiplicity-weighted block metric."""
        def project(G, g, mult):
            field = fermion_field(FermionGaussian(g / mult))
            return -fermions.imaginary_time_rhs(G, field).astype(G.dtype)

        blocks = jax.tree.map(project, self.blocks, grad.blocks, self.multiplicities)
        return replace(self, blocks=blocks)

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
        return replace(self, blocks=tuple(G.astype(jnp.result_type(G, 1j)) for G in self.blocks))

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
        blocks = tuple(
            fermions.real_time_rhs(G, hf) for G, hf in zip(state.blocks, h_fields, strict=True)
        )
        return replace(state, blocks=blocks)

    def imaginary_time_rhs(self, H: object, T=None) -> D4BlockFermionState:
        r"""Exact imaginary-time TDVP descent velocity on every $D_4$ irrep block."""
        if T is not None:
            raise NotImplementedError(
                "D4BlockFermionState currently supports T=0 pure-state imaginary-time TDVP."
            )
        state = self.evolution_state(H, real_time=False)
        grad = state.riemannian_grad(jax.grad(H.energy)(state))
        return jax.tree.map(jnp.negative, grad)


# ---------------------------------------------------------------------------
# D4 Block-Reduced 2D SC-Kondo Hamiltonian
# ---------------------------------------------------------------------------


def _site_moments(G: Array) -> tuple[Array, Array, Array, Array]:
    r"""Diagonals of $\langle n_\downarrow \rangle$, $\langle n_\uparrow \rangle$, $\langle c_\uparrow^\dagger c_\downarrow \rangle$, and $\langle c_\uparrow^\dagger c_\downarrow^\dagger \rangle$ of a block."""
    m = G.shape[-1] // 4
    rho = G[2 * m :, 2 * m :]
    blocks = (rho[:m, :m], rho[m:, m:], rho[m:, :m], G[3 * m :, :m])
    return tuple(jnp.diagonal(x) for x in blocks)


def _twist_product(blocks: tuple[Array, ...], multiplicities: tuple[float, ...]) -> Array:
    r"""$\langle e^{i\pi S^z} \rangle$ of the given irrep blocks with all their copies."""
    product = 1.0
    for G, mult in zip(blocks, multiplicities, strict=True):
        Gamma_m = fermions.majorana_covariance(G)
        angles = fermion_twist.spin_pi_rotation(G.shape[-1] // 4, Gamma_m.dtype)
        product = product * fermion_twist.fermion_twisted_expect(Gamma_m, angles) ** int(mult)
    return product


def _twisted_tables(G: Array, modes: Array | slice = slice(None)) -> tuple[Array, ...]:
    r"""$\langle e^{\pm i\pi S^z} \rangle$, each followed by $\langle e^{\pm i\pi S^z} c_a^\dagger c_b \rangle$, of one irrep block."""
    Gamma_m = fermions.majorana_covariance(G)
    m = G.shape[-1] // 4
    rows_c, rows_cd = fermion_twist.nambu_majorana_rows(2 * m, jnp.result_type(G, 1j))
    return fermion_twist.fermion_twisted_2pt_pair(
        Gamma_m, fermion_twist.spin_pi_rotation(m, Gamma_m.dtype), rows_cd[modes], rows_c[modes]
    )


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

    @property
    def unitary(self) -> SpinParityDecoupling:
        return SpinParityDecoupling(
            sector_sign=self.sigma_x_imp, mode="global_sc", fixed_parity=self.fixed_parity
        )

    def _orbit_average(self, diagonals) -> Array:
        """Average over the sites of every orbit of one diagonal per irrep block."""
        total = jnp.zeros(self.n_orb, dtype=diagonals[0].dtype)
        for oid, mult, diagonal in zip(
            self.oid_blocks, self.multiplicities, diagonals, strict=True
        ):
            total = total.at[oid].add(mult * diagonal)
        return total / self.w_orb

    def energy(self, state: D4BlockFermionState) -> Array:
        r"""Exact $D_4$-reduced variational energy matching `sc_kondo_square_2d.energy` to machine precision."""
        blocks, s = state.blocks, self.sigma_x_imp
        E_kin = 0.0
        for h, mult, G in zip(self.h_blocks, self.multiplicities, blocks, strict=True):
            m = h.shape[0]
            E_kin = E_kin + mult * jnp.sum(
                h * (G[2 * m : 3 * m, 2 * m : 3 * m] + G[3 * m :, 3 * m :])
            )

        n_dn, n_up, exchange, pair = map(self._orbit_average, zip(*map(_site_moments, blocks)))
        double = jnp.real(jnp.conj(pair) * pair)
        if not self.bcs_only:
            double = double + n_up * n_dn - jnp.real(jnp.conj(exchange) * exchange)
        E_hubb = -self.U_attr * jnp.sum(self.w_orb * double)

        # The impurity sits at orbit 0, the first basis vector of the A1 block.
        m1 = self.h_blocks[0].shape[0]
        rho1 = blocks[0][2 * m1 :, 2 * m1 :]
        E_Sx = 0.25 * s * self.J * (rho1[m1, 0] + rho1[0, m1])

        others = _twist_product(blocks[1:], self.multiplicities[1:])
        p_plus, plus, p_minus, minus = _twisted_tables(blocks[0], jnp.array([0, m1]))
        parity, table = (
            self.unitary.global_parity(others * a, jnp.conj(others) * b)
            for a, b in ((p_plus, p_minus), (plus, minus))
        )
        E_PSy = 0.25 * self.J * (-table[1, 0] + table[0, 1])
        E_PSz = 0.25 * s * self.J * (table[1, 1] - table[0, 0])
        E_Phz = -0.5 * s * self.hz * parity
        return jnp.real(E_kin + E_hubb + E_Sx + E_PSy + E_PSz + E_Phz)

    def impurity_mz(self, state: D4BlockFermionState) -> Array:
        r"""Exact impurity magnetization $\langle \sigma^z_{\mathrm{imp}} \rangle = \sigma^x_{\mathrm{imp}} \langle P_{\mathrm{bath}} \rangle$."""
        twist = _twist_product(state.blocks, self.multiplicities)
        return jnp.real(self.sigma_x_imp * self.unitary.global_parity(twist, jnp.conj(twist)))

    def impurity_sz(self, state: D4BlockFermionState) -> Array:
        r"""Impurity spin $\langle s^z_{\mathrm{imp}} \rangle = \langle \sigma^z_{\mathrm{imp}} \rangle / 2$."""
        return 0.5 * self.impurity_mz(state)

    def local_densities(self, state: D4BlockFermionState) -> tuple[Array, Array]:
        r"""Return per-orbit site densities $(\langle n_{o,\downarrow} \rangle, \langle n_{o,\uparrow} \rangle)$ of shape `(n_orb,)`."""
        n_dn, n_up, _, _ = zip(*map(_site_moments, state.blocks))
        return jnp.real(self._orbit_average(n_dn)), jnp.real(self._orbit_average(n_up))

    def bath_number(self, state: D4BlockFermionState) -> Array:
        r"""Exact total bath electron number $\langle N \rangle = \sum_o w_o (\langle n_{o,\downarrow} \rangle + \langle n_{o,\uparrow} \rangle)$."""
        n_dn, n_up = self.local_densities(state)
        return jnp.sum(self.w_orb * (n_dn + n_up))

    def bath_parity(self, state: D4BlockFermionState) -> Array:
        r"""Exact total bath fermion parity $\langle (-1)^N \rangle = \prod_k \langle (-1)^{N_k} \rangle^{\mathrm{mult}_k}$."""
        return math.prod(
            fermion_twist.fermion_parity_expect(fermions.majorana_covariance(G)) ** int(mult)
            for G, mult in zip(state.blocks, self.multiplicities, strict=True)
        )

    def pair_amplitudes(self, state: D4BlockFermionState) -> Array:
        r"""Per-orbit local pairing amplitude $\langle c_{o,\downarrow} c_{o,\uparrow} \rangle$ of shape `(n_orb,)`."""
        _, _, _, pair = zip(*map(_site_moments, state.blocks))
        return jnp.conj(self._orbit_average(pair))

    def pairing_profile(self, state: D4BlockFermionState) -> Array:
        r"""Per-orbit self-consistent local SC order parameter $\Delta_o = U_{\mathrm{attr}} \langle c_{o,\downarrow} c_{o,\uparrow} \rangle$."""
        return self.U_attr * self.pair_amplitudes(state)

    def spin_correlations(self, state: D4BlockFermionState) -> SpinCorrelations:
        r"""Exact per-orbit site spin correlations $\chi^\gamma_o = \langle \sigma^\gamma_{\mathrm{imp}} \sigma^\gamma_{l \in o} \rangle / 4$.

        Returns `SpinCorrelations` where `chi_x, chi_y, chi_z, chi` have shape `(n_orb,)`
        (per-site value on each $D_4$ orbit, liftable to `(L, L)` via `H.geometry.orbit_to_grid`)
        and `sum_chi = sum(w_orb * chi)` is the exact full-lattice sum $\sum_{l=1}^{L^2} \chi_l$.
        """
        s, multiplicities = self.sigma_x_imp, self.multiplicities
        _, _, exchange, _ = zip(*map(_site_moments, state.blocks))
        chi_x = 0.5 * s * jnp.real(self._orbit_average(exchange))

        twists = [_twisted_tables(G) for G in state.blocks]
        components = []
        for k, (_, plus, _, minus) in enumerate(twists):
            # Twist of all other irrep copies, among them the second copy of `Ex` for `Ex` itself.
            others = math.prod(
                p ** (int(mult) - (j == k))
                for j, (mult, (p, *_)) in enumerate(zip(multiplicities, twists, strict=True))
            )
            table = self.unitary.global_parity(others * plus, jnp.conj(others) * minus)
            components.append(_parity_spin_yz(table, s))
        chi_y, chi_z = map(self._orbit_average, zip(*components))
        return SpinCorrelations.from_components(chi_x, chi_y, chi_z, weights=self.w_orb)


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
    geom: D4SquareGeometry, U: float, *, n_iter: int = 200
) -> SolveResult:
    r"""Fast self-consistent bulk SC gap profile per $D_4$ orbit.

    The gap iteration stops at `n_iter` steps or a change below $10^{-10}$. Returns an
    unchecked `SolveResult` whose `value` is the profile as a NumPy array. Seeds accept an
    unconverged profile; call `checked()` where the gap itself is the result.
    """
    d0 = jnp.full((geom.n_orb,), max(0.25 * float(U), 0.05), dtype=jnp.float64)
    sol = _d4_bulk_gap_loop(
        geom.h_blocks, geom.oid_blocks, geom.multiplicities, geom.w_orb, float(U), d0, n_iter
    )
    return replace(sol, value=np.array(sol.value))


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
        d_orb = d4_sc_bulk_gap(geom, U_val).value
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
    doublet = D4BlockFermionState(
        (G_A1_even, *G_others), geom.irrep_names, geom.multiplicities
    )
    return doublet, replace(doublet, blocks=(G_A1_odd, *G_others))


def solve_d4_ground(
    H: D4SCKondoHamiltonian,
    init: D4BlockFermionState,
    *,
    tol: float = 1e-8,
    max_steps: int = 600,
) -> SolveResult:
    r"""Relax a `D4BlockFermionState` to a variational ground state of `H` by L-BFGS in block Cayley coordinates.

    Returns an unchecked `SolveResult` with the relaxed state as `value` and the energy as
    `objective`. Call `checked()` to raise unless it converged.
    """
    is_real = not any(jnp.iscomplexobj(G) for G in init.blocks) and not any(
        jnp.iscomplexobj(x) for x in jax.tree.leaves(H)
    )
    state0 = init if is_real else init.evolution_state(H, real_time=False)
    return minimizers.minimize(H, state0, tol=tol, max_steps=max_steps).to_host()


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
