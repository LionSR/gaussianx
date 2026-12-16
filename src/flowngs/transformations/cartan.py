"""Unified Cartan-entangling unitaries (U1, U2, U5, GCS, QSK) and parity filter U3.

Every quadratic Cartan unitary in the non-Gaussian canon has the same structure:

    U = U_outer · exp(-i/2 Qᵀ M Q - i ℓᵀ Q)

where Q = (Q_1, …, Q_K) are mutually commuting Cartan charges (spin S_z, SU(d)
projectors |p⟩⟨p|, cluster diagonal charges, fermion numbers n_j, boson numbers
n_j, or any direct sum across product sectors).

Pulling back an eigenoperator E_η with [Q, E_η] = η E_η yields the single exact
semidirect Weyl identity:

    V(M, ℓ)† E_η V(M, ℓ) = exp(-i/2 ηᵀ M η - i ℓᵀ η) · exp(i (M η)ᵀ Q) E_η.
"""

from dataclasses import dataclass, field
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import boson_twist, fermion_twist, fermions
from ..group import su2, sun
from .base import Filter, Unitary


def _qr_unitary(u: Array) -> Array:
    """QR retraction onto U(d) with positive diagonal R (AD-safe double-where)."""
    q, r = jnp.linalg.qr(u)
    d = jnp.diagonal(r, axis1=-2, axis2=-1)
    mag = jnp.abs(d)
    safe = jnp.where(mag > 0, mag, 1.0)
    phase = jnp.where(mag > 0, d / safe, 1.0)
    return q * phase[..., None, :]


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class LocalRotation(Unitary):
    """Product of site/cluster local group unitaries U_outer = ⨂_k u_k.

    - `group="su2"`: `params` has shape `(N, 4)` (unit quaternions) or `(N, 2, 2)`.
    - `group="sun"` / `"cluster"`: `params` has shape `(N, d, d)` unitary matrices.
    - `group="so2n"`: `params` has shape `(2N, 2N)` real orthogonal Majorana matrix.
    - `group="sp2n"`: `params` has shape `(2N, 2N)` real symplectic quadrature matrix.
    """

    params: Array
    group: Literal["su2", "sun", "cluster", "so2n", "sp2n"] = field(
        default="su2", metadata={"static": True}
    )
    complex_frame = True
    needs_retraction = True

    def su2_matrices(self) -> Array:
        if self.group != "su2":
            raise TypeError(f"Expected group='su2', got {self.group!r}.")
        if self.params.ndim == 2 and self.params.shape[-1] == 4:
            return su2.quat_to_su2(self.params)
        return self.params

    def so3_matrices(self) -> Array:
        return su2.su2_to_so3(self.su2_matrices())

    def retract(self):
        if self.group == "su2" and self.params.ndim == 2 and self.params.shape[-1] == 4:
            nrm = jnp.linalg.norm(self.params, axis=-1, keepdims=True)
            safe = jnp.where(nrm > 0, nrm, 1.0)
            return LocalRotation(self.params / safe, group=self.group)
        if self.group in ("sun", "cluster", "su2", "so2n"):
            return LocalRotation(_qr_unitary(self.params), group=self.group)
        return self

    def retract_step(self, tangent, h):
        updated = LocalRotation(self.params + h * tangent.params, group=self.group)
        return updated.retract()


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class NumberTwist(Unitary):
    """Linear Cartan phase gate exp(i αᵀ Q) with real angles α."""

    alpha: Array
    complex_frame = True


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ParityFilter(Filter):
    """Non-unitary parity filter U_3 = cosh(α) + sinh(α) P (or projector (1 ± P)/2).

    `is_unitary = False` enforces the Filter contract (blocks entropy transfer
    and requires explicit normalization ⟨U₃† O U₃⟩ / ⟨U₃† U₃⟩).
    """

    weight: Array  # scalar or per-sector mixing weight; parity sign = ±1
    sign: int = field(default=1, metadata={"static": True})
    complex_frame = False

    def expectation(self, eval_id, eval_parity):
        """Normalized expectation ⟨U₃† O U₃⟩ / ⟨U₃† U₃⟩ given ⟨O⟩ and ⟨P O⟩.

        For projector P_± = (1 ± P)/2 (weight = 1), requires ⟨O⟩ and ⟨P O⟩ where
        O commutes with P, giving (⟨O⟩ ± ⟨P O⟩) / (1 ± ⟨P⟩).
        For hyperbolic filter exp(α P) = cosh(α) + sinh(α) P, use `tanh(2α)`!
        """
        return (eval_id + self.sign * self.weight * eval_parity)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class CartanPhase(Unitary):
    """Unified quadratic Cartan entangler U = U_outer · exp(-i/2 Qᵀ M Q - i ℓᵀ Q).

    Works identically across SU(2)^N (`SpinCoherent`/`ThermalSpinCoherent`),
    SU(d)^N (`SUnCoherent`), `ClusterState`, `FermionGaussian` (U₁),
    `BosonGaussian` (U₂), and `ProductState`/`ProductGaussian` (U₅ & cross-sector).
    """

    M: Array
    ell: Array | None = None
    outer: LocalRotation | None = None
    complex_frame = True

    @property
    def needs_retraction(self) -> bool:
        return self.outer is not None and self.outer.needs_retraction

    def sym_M(self) -> Array:
        return 0.5 * (self.M + self.M.T)

    def retract(self):
        M_s = self.sym_M()
        outer_r = None if self.outer is None else self.outer.retract()
        return CartanPhase(M_s, self.ell, outer_r)

    def retract_step(self, tangent, h):
        M_new = self.M + h * tangent.M
        ell_new = None if self.ell is None else self.ell + h * tangent.ell
        outer_new = (
            None
            if self.outer is None
            else self.outer.retract_step(tangent.outer, h)
        )
        return CartanPhase(0.5 * (M_new + M_new.T), ell_new, outer_new)

    def twist_and_phase(self, eta: Array) -> tuple[Array, Array]:
        """Return (theta = M η, phase = exp(-i/2 ηᵀ M η - i ℓᵀ η)) for charge change η."""
        M = self.sym_M()
        theta = M @ eta
        arg = -0.5 * (eta @ theta)
        if self.ell is not None:
            arg = arg - (self.ell @ eta)
        return theta, jnp.exp(1j * arg)

    def expect_fermion(
        self,
        Gamma: Array,
        sites: tuple[int, ...],
        daggers: tuple[bool, ...],
        *,
        is_majorana: bool = False,
        active: Array | tuple[int, ...] | list[int] | None = None,
    ) -> Array:
        """Exact U₁ expectation ⟨c_{s₁}^{†?}⋯c_{s_k}^{†?}⟩ on U_outer V(M,ℓ) ρ_G U†.

        Supports optional outer SO(2N) Majorana rotation in `self.outer` (`group='so2n'`).
        """
        Gamma_m = Gamma if is_majorana else fermions.majorana_covariance(Gamma)
        N = Gamma_m.shape[-1] // 2
        cdtype = jnp.result_type(Gamma_m, self.M, 1j)

        if self.outer is None:
            eta = jnp.zeros(N, dtype=self.M.dtype)
            rows = []
            for s, dag in zip(sites, daggers, strict=True):
                eta = eta.at[s].add(1.0 if dag else -1.0)
                rows.append(fermion_twist.majorana_row_c(N, s, dagger=dag, dtype=cdtype))
            theta, phase = self.twist_and_phase(eta)
            return phase * fermion_twist.fermion_twisted_expect(
                Gamma_m, theta, jnp.stack(rows, axis=0), is_majorana=True, active=active
            )

        # Outer SO(2N) rotation on Majoranas: U_G1† A U_G1 = O1 A -> Nambu C = (c, c†).
        O1 = jnp.asarray(self.outer.params, dtype=cdtype)
        I_N = jnp.eye(N, dtype=cdtype)
        W_m = jnp.block([[I_N, I_N], [-1j * I_N, 1j * I_N]])
        U_nambu = 0.5 * (W_m.conj().T @ O1 @ W_m)
        # Basis rows and charge changes for C_a, a in 0..2N-1:
        # a < N => c_a (eta = -e_a); a >= N => c_{a-N}† (eta = +e_{a-N}).
        nambu_rows = jnp.stack(
            [fermion_twist.majorana_row_c(N, j, dagger=False, dtype=cdtype) for j in range(N)]
            + [fermion_twist.majorana_row_c(N, j, dagger=True, dtype=cdtype) for j in range(N)],
            axis=0,
        )
        nambu_etas = jnp.concatenate(
            [-jnp.eye(N, dtype=self.M.dtype), jnp.eye(N, dtype=self.M.dtype)], axis=0
        )
        if len(sites) != 2:
            raise ValueError("Outer SO(2N) rotation currently implemented for 2-body fermion products.")
        idx0 = sites[0] + (N if daggers[0] else 0)
        idx1 = sites[1] + (N if daggers[1] else 0)
        u_l = U_nambu[idx0]
        u_r = U_nambu[idx1]

        def eval_ab(a, b):
            eta = nambu_etas[a] + nambu_etas[b]
            theta, phase = self.twist_and_phase(eta)
            val = fermion_twist.fermion_twisted_expect(
                Gamma_m,
                theta,
                jnp.stack([nambu_rows[a], nambu_rows[b]], axis=0),
                is_majorana=True,
            )
            return u_l[a] * u_r[b] * phase * val

        grid = jnp.arange(2 * N)
        ag, bg = jnp.meshgrid(grid, grid, indexing="ij")
        return jnp.sum(jax.vmap(eval_ab)(ag.ravel(), bg.ravel()))

    def expect_boson(
        self,
        Delta_R: Array,
        Gamma_b: Array,
        sites: tuple[int, ...],
        daggers: tuple[bool, ...],
        *,
        active: Array | tuple[int, ...] | list[int] | None = None,
        metaplectic_zpe: bool = False,
    ) -> Array:
        """Exact U₂ expectation ⟨b_{s₁}^{†?}⋯b_{s_k}^{†?}⟩ on V(M,ℓ) ρ_G V†."""
        N = Gamma_b.shape[-1] // 2
        eta = jnp.zeros(N, dtype=self.M.dtype)
        rows = []
        for s, dag in zip(sites, daggers, strict=True):
            eta = eta.at[s].add(1.0 if dag else -1.0)
            rows.append(boson_twist.boson_row_b(N, s, dagger=dag))
        theta, phase = self.twist_and_phase(eta)
        return phase * boson_twist.boson_twisted_expect(
            Delta_R,
            Gamma_b,
            theta,
            jnp.stack(rows, axis=0),
            active=active,
            metaplectic_zpe=metaplectic_zpe,
        )

    def expect_su2(
        self,
        u2: Array,
        site_ops: tuple[tuple[int, str], ...],
        *,
        S: float = 0.5,
        lam: Array | None = None,
    ) -> Array:
        """Exact SU(2)^N GCS expectation ⟨S_{a₁}^{(k₁)}⋯S_{a_r}^{(k_r)}⟩ (r = 1 or 2)."""
        N = self.M.shape[0]
        cdtype = jnp.result_type(u2, self.M, 1j)
        root_names = ("z", "+", "-")
        eta_vals = (0.0, 1.0, -1.0)
        # Cartesian (x,y,z) -> root (z, +, -) conversion matrix C[cart, root]:
        # Sx = 0.5(S+ + S-), Sy = -0.5i(S+ - S-), Sz = Sz
        cart_to_root = jnp.array(
            [
                [0.0, 0.5, 0.5],
                [0.0, -0.5j, 0.5j],
                [1.0, 0.0, 0.0],
            ],
            dtype=cdtype,
        )
        cart_idx = {"x": 0, "y": 1, "z": 2}
        R_outer = None if self.outer is None else self.outer.so3_matrices()

        def root_weights(site, op_name):
            a = cart_idx[op_name]
            if R_outer is None:
                return cart_to_root[a]
            return R_outer[site, a] @ cart_to_root

        if len(site_ops) == 1:
            k1, op1 = site_ops[0]
            w1 = root_weights(k1, op1)
            total = jnp.zeros((), dtype=cdtype)
            for idx1, (r1, e1) in enumerate(zip(root_names, eta_vals)):
                eta = jnp.zeros(N, dtype=self.M.dtype).at[k1].add(e1)
                theta, phase = self.twist_and_phase(eta)
                site_vals = su2.su2_single_site_twisted(u2, theta, S=S, lam=lam, ops=())
                lam_k1 = None if lam is None else lam[k1]
                v1 = su2.su2_single_site_twisted(u2[k1], theta[k1], S=S, lam=lam_k1, ops=(r1,))
                site_vals = site_vals.at[k1].set(v1)
                total = total + w1[idx1] * phase * jnp.prod(site_vals)
            return total

        if len(site_ops) == 2:
            (k1, op1), (k2, op2) = site_ops
            w1 = root_weights(k1, op1)
            w2 = root_weights(k2, op2)
            total = jnp.zeros((), dtype=cdtype)
            for idx1, (r1, e1) in enumerate(zip(root_names, eta_vals)):
                for idx2, (r2, e2) in enumerate(zip(root_names, eta_vals)):
                    eta = jnp.zeros(N, dtype=self.M.dtype).at[k1].add(e1).at[k2].add(e2)
                    theta, phase = self.twist_and_phase(eta)
                    site_vals = su2.su2_single_site_twisted(u2, theta, S=S, lam=lam, ops=())
                    if k1 == k2:
                        lam_k = None if lam is None else lam[k1]
                        v = su2.su2_single_site_twisted(
                            u2[k1], theta[k1], S=S, lam=lam_k, ops=(r1, r2)
                        )
                        site_vals = site_vals.at[k1].set(v)
                    else:
                        lam_1 = None if lam is None else lam[k1]
                        lam_2 = None if lam is None else lam[k2]
                        v1 = su2.su2_single_site_twisted(
                            u2[k1], theta[k1], S=S, lam=lam_1, ops=(r1,)
                        )
                        v2 = su2.su2_single_site_twisted(
                            u2[k2], theta[k2], S=S, lam=lam_2, ops=(r2,)
                        )
                        site_vals = site_vals.at[k1].set(v1).at[k2].set(v2)
                    total = total + w1[idx1] * w2[idx2] * phase * jnp.prod(site_vals)
            return total

        raise ValueError("expect_su2 supports 1-body and 2-body spin products.")

    def expect_sun(
        self,
        u2: Array,
        sites: tuple[int, ...],
        ops: tuple[Array, ...],
        *,
        lam: Array | None = None,
    ) -> Array:
        """Exact SU(d)^N Cartan expectation (pure or thermal)."""
        u1 = None if self.outer is None else self.outer.params
        return sun.sud_cartan_expect(self.sym_M(), u2, sites, ops, u1=u1, lam=lam)

    def expect_cluster(
        self,
        psi: Array,
        charges: Array,
        clusters: tuple[int, ...],
        ops: tuple[Array, ...],
    ) -> Array:
        """Exact partitioned-cluster Cartan expectation (PRD Study B)."""
        u1 = None if self.outer is None else self.outer.params
        return sun.cluster_cartan_expect(psi, charges, self.sym_M(), clusters, ops, outer=u1)

    def expect_product(
        self,
        eta: Array,
        sector_sizes: tuple[int, ...],
        sector_evaluators: tuple,
    ) -> Array:
        """Cross-sector Cartan expectation for U₅, spin–fermion, spin–boson, etc.

        Given total charge change `eta` partitioned according to `sector_sizes`,
        splits `theta = M @ eta` across sectors and multiplies `phase * ∏_s eval_s(theta_s)`.
        """
        theta, phase = self.twist_and_phase(eta)
        out = phase
        offset = 0
        for size, evaluator in zip(sector_sizes, sector_evaluators, strict=True):
            theta_s = theta[offset : offset + size]
            out = out * evaluator(theta_s)
            offset += size
        return out
