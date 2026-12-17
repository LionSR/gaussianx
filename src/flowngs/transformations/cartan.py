r"""Unified Cartan-entangling unitaries ($U_1, U_2, U_5$, GCS, QSK) and parity filter $U_3$.

Every quadratic Cartan unitary in the non-Gaussian canon has the same structure:

$$
U = U_{\mathrm{outer}} \exp\!\left(-\frac{i}{2} Q^{\mathsf{T}} M Q - i \boldsymbol{\ell}^{\mathsf{T}} Q\right),
$$

where $Q = (Q_1, \dots, Q_K)$ are mutually commuting Cartan charges (spin $S_z$,
$\mathrm{SU}(d)$ projectors $|p\rangle\langle p|$, cluster diagonal charges,
fermion numbers $n_j$, boson numbers $n_j$, or any direct sum across product sectors).

Pulling back an eigenoperator $E_{\boldsymbol{\eta}}$ satisfying $[Q, E_{\boldsymbol{\eta}}] = \boldsymbol{\eta} E_{\boldsymbol{\eta}}$
yields the single exact semidirect Weyl identity:

$$
V(M, \boldsymbol{\ell})^\dagger E_{\boldsymbol{\eta}} V(M, \boldsymbol{\ell})
= \exp\!\left(-\frac{i}{2}\boldsymbol{\eta}^{\mathsf{T}} M \boldsymbol{\eta} + i\boldsymbol{\ell}^{\mathsf{T}}\boldsymbol{\eta}\right)
\exp\!\big(i (M\boldsymbol{\eta})^{\mathsf{T}} Q\big)\, E_{\boldsymbol{\eta}}.
$$
"""

import itertools
import math
from dataclasses import dataclass, field
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import boson_twist, fermion_twist, fermions
from ..group import su2, sun
from .base import Filter, Unitary


def _pow_int(x: Array, n: int) -> Array:
    """AD-smooth integer power using pure multiplication."""
    if n == 0:
        return jnp.ones_like(x)
    out = x
    for _ in range(n - 1):
        out = out * x
    return out


def _su2_wigner_matrix(u2: Array, S: float) -> Array:
    r"""$C^\infty$ polynomial Wigner $D$-matrix lifting $2 \times 2$ $\mathrm{SU}(2)$ to the $(2S+1) \times (2S+1)$ representation."""
    n2s = int(round(2 * S))
    if n2s == 1:
        return u2
    u00, u01, u10, u11 = u2[..., 0, 0], u2[..., 0, 1], u2[..., 1, 0], u2[..., 1, 1]
    rows = []
    for p in range(n2s + 1):
        row = []
        for q in range(n2s + 1):
            pref = math.sqrt(
                math.factorial(n2s - p)
                * math.factorial(p)
                * math.factorial(n2s - q)
                * math.factorial(q)
            )
            val = jnp.zeros_like(u00)
            for j in range(max(0, q - p), min(n2s - p, q) + 1):
                denom = (
                    math.factorial(n2s - p - j)
                    * math.factorial(j)
                    * math.factorial(p - q + j)
                    * math.factorial(q - j)
                )
                val = val + (pref / denom) * (
                    _pow_int(u00, n2s - p - j)
                    * _pow_int(u01, j)
                    * _pow_int(u10, p - q + j)
                    * _pow_int(u11, q - j)
                )
            row.append(val)
        rows.append(jnp.stack(row, axis=-1))
    return jnp.stack(rows, axis=-2)


def _as_operator_sum(operator):
    from ..operator.terms import OperatorSum

    if isinstance(operator, OperatorSum):
        return operator
    return OperatorSum((operator,), complex_frame=getattr(operator, "complex_frame", False))


def _qr_unitary(u: Array) -> Array:
    r"""QR retraction onto $\mathrm{U}(d)$ with positive diagonal $R$ (AD-safe double-where)."""
    q, r = jnp.linalg.qr(u)
    d = jnp.diagonal(r, axis1=-2, axis2=-1)
    mag = jnp.abs(d)
    safe = jnp.where(mag > 0, mag, 1.0)
    phase = jnp.where(mag > 0, d / safe, 1.0)
    return q * phase[..., None, :]


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class LocalRotation(Unitary):
    r"""Product of site/cluster local group unitaries $U_{\mathrm{outer}} = \bigotimes_k u_k$.

    - `group="su2"`: `params` has shape `(N, 4)` (unit quaternions) or `(N, 2, 2)`.
    - `group="sun"` / `"cluster"`: `params` has shape `(N, d, d)` unitary matrices.
    - `group="so2n"`: `params` has shape `(2N, 2N)` real orthogonal $\mathrm{SO}(2N)$ Majorana matrix.
    - `group="sp2n"`: `params` has shape `(2N, 2N)` real symplectic $\mathrm{Sp}(2N)$ quadrature matrix.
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

    _pull_terms_accepts_reference = True

    def pull_terms(self, operator, *, reference=None):
        r"""Pull a structured `OperatorSum` back through $U_{\mathrm{outer}} = \bigotimes_k u_k$: $O \mapsto U_{\mathrm{outer}}^\dagger O U_{\mathrm{outer}}$."""
        from ..operator.terms import OperatorSum, OperatorWord

        op = _as_operator_sum(operator)
        pulled_terms: list[OperatorWord] = []
        constant = jnp.asarray(op.constant)

        for word in op.terms:
            if word.twist is not None:
                raise NotImplementedError(
                    "Cannot pull a Cartan-twisted OperatorWord through a non-commuting "
                    "LocalRotation; place LocalRotation outer to CartanPhase."
                )

            if word.kind == "local_product" and self.group in ("su2", "sun", "cluster"):
                d = word.ops.shape[-1]
                if self.group == "su2":
                    U_loc = _su2_wigner_matrix(self.su2_matrices(), 0.5 * (d - 1))
                else:
                    U_loc = self.params
                cdtype = jnp.result_type(U_loc, word.ops, 1j)
                U_sel = jnp.asarray(U_loc, dtype=cdtype)[word.sites]
                ops_pulled = jnp.einsum(
                    "...ji,...jk,...kl->...il",
                    U_sel.conj(),
                    jnp.asarray(word.ops, dtype=cdtype),
                    U_sel,
                )
                pulled_terms.append(
                    OperatorWord(
                        kind=word.kind,
                        sector=word.sector,
                        coeff=word.coeff,
                        sites=word.sites,
                        ops=ops_pulled,
                        twist=None,
                        charge_change=word.charge_change,
                        aux=word.aux,
                    )
                )
                continue

            if self.group == "so2n" and word.kind in (
                "fermion_hopping",
                "fermion_pairing",
                "fermion_nambu",
            ):
                cdtype = jnp.result_type(self.params, word.coeff, 1j)
                N = self.params.shape[-1] // 2
                O1 = jnp.asarray(self.params, dtype=cdtype)
                I_N = jnp.eye(N, dtype=cdtype)
                W_m = jnp.block([[I_N, I_N], [-1j * I_N, 1j * I_N]])
                U_nambu = 0.5 * (W_m.conj().T @ O1 @ W_m)
                if word.kind == "fermion_hopping":
                    M = jnp.asarray(word.coeff, dtype=cdtype)
                    Z = jnp.zeros_like(M)
                    h_f = jnp.block([[M, Z], [Z, -M.T]])
                    constant = constant + 0.5 * jnp.trace(M)
                elif word.kind == "fermion_pairing":
                    D = jnp.asarray(word.coeff, dtype=cdtype)
                    Z = jnp.zeros_like(D)
                    h_f = jnp.block([[Z, D], [D.conj().T, Z]])
                else:
                    h_f = jnp.asarray(word.coeff, dtype=cdtype)
                h_pulled = U_nambu.conj().T @ h_f @ U_nambu
                pulled_terms.append(
                    OperatorWord(
                        kind="fermion_nambu",
                        sector=word.sector,
                        coeff=h_pulled,
                    )
                )
                continue

            if self.group == "sp2n" and word.kind == "boson_quadrature":
                S = self.params
                pulled_terms.append(
                    OperatorWord(
                        kind="boson_quadrature",
                        sector=word.sector,
                        coeff=S.T @ word.coeff @ S,
                    )
                )
                continue

            if self.group == "sp2n" and word.kind == "boson_quadrature_linear":
                S = self.params
                pulled_terms.append(
                    OperatorWord(
                        kind="boson_quadrature_linear",
                        sector=word.sector,
                        coeff=S.T @ word.coeff,
                    )
                )
                continue

            raise TypeError(
                f"LocalRotation(group={self.group!r}) does not support pull_terms "
                f"for OperatorWord kind={word.kind!r}."
            )

        return OperatorSum(
            tuple(pulled_terms),
            constant=constant,
            sector=op.sector,
            complex_frame=op.complex_frame,
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class NumberTwist(Unitary):
    r"""Linear Cartan phase gate $\exp(i \boldsymbol{\alpha}^{\mathsf{T}} Q)$ with real angles $\boldsymbol{\alpha}$."""

    alpha: Array
    complex_frame = True
    _pull_terms_accepts_reference = True

    def pull_terms(self, operator, *, reference=None):
        r"""Pull back through $U = \exp(i \boldsymbol{\alpha}^{\mathsf{T}} Q) = V(M = 0, \boldsymbol{\ell} = -\boldsymbol{\alpha})$."""
        K = self.alpha.shape[-1]
        zero_M = jnp.zeros((K, K), dtype=self.alpha.dtype)
        return CartanPhase(zero_M, ell=-self.alpha).pull_terms(
            operator, reference=reference
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ParityFilter(Filter):
    r"""Non-unitary parity filter $U_3 = \cosh(\alpha) + \sinh(\alpha) P$ (or projector $(1 \pm P)/2$).

    `is_unitary = False` enforces the `Filter` contract (blocks entropy transfer
    and requires explicit normalization $\langle U_3^\dagger O U_3 \rangle / \langle U_3^\dagger U_3 \rangle$).
    """

    weight: Array  # scalar or per-sector mixing weight; parity sign = ±1
    sign: int = field(default=1, metadata={"static": True})
    complex_frame = False

    def expectation(self, eval_id, eval_parity):
        r"""Normalized expectation $\langle U_3^\dagger O U_3 \rangle / \langle U_3^\dagger U_3 \rangle$ given $\langle O \rangle$ and $\langle P O \rangle$.

        For projector $P_{\pm} = (1 \pm P)/2$ (`weight = 1`), requires $\langle O \rangle$ and $\langle P O \rangle$ where
        $O$ commutes with $P$, giving $(\langle O \rangle \pm \langle P O \rangle) / (1 \pm \langle P \rangle)$.
        For the hyperbolic filter $\exp(\alpha P) = \cosh(\alpha) + \sinh(\alpha) P$, set `weight` to $\tanh(2\alpha)$.
        """
        return (eval_id + self.sign * self.weight * eval_parity)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class CartanPhase(Unitary):
    r"""Unified quadratic Cartan entangler $U = U_{\mathrm{outer}} \exp\!\left(-\frac{i}{2} Q^{\mathsf{T}} M Q - i \boldsymbol{\ell}^{\mathsf{T}} Q\right)$.

    Works identically across $\mathrm{SU}(2)^N$ (`SpinCoherent`/`ThermalSpinCoherent`),
    $\mathrm{SU}(d)^N$ (`SUnCoherent`), `ClusterState`, `FermionGaussian` ($U_1$),
    `BosonGaussian` ($U_2$), and `ProductState`/`ProductGaussian` ($U_5$ and cross-sector).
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
        r"""Return $(\boldsymbol{\theta}, \phi)$ with $\boldsymbol{\theta} = M\boldsymbol{\eta}$ and $\phi = \exp\!\left(-\frac{i}{2}\boldsymbol{\eta}^{\mathsf{T}} M \boldsymbol{\eta} + i \boldsymbol{\ell}^{\mathsf{T}} \boldsymbol{\eta}\right)$ for charge change $\boldsymbol{\eta}$."""
        M = self.sym_M()
        theta = M @ eta
        arg = -0.5 * (eta @ theta)
        if self.ell is not None:
            arg = arg + (self.ell @ eta)
        return theta, jnp.exp(1j * arg)

    def _twist_and_phase_batched(self, etas: Array) -> tuple[Array, Array]:
        r"""Batched $(\boldsymbol{\theta}, \phi)$ for charge changes `etas` of shape `(..., K)`."""
        M = self.sym_M()
        theta = etas @ M.T
        arg = -0.5 * jnp.sum(etas * theta, axis=-1)
        if self.ell is not None:
            arg = arg + jnp.sum(etas * self.ell, axis=-1)
        return theta, jnp.exp(1j * arg)

    _pull_terms_accepts_reference = True

    def _pull_local_spin(self, word):
        from ..operator.terms import OperatorWord

        sites = word.sites[None, :] if word.sites.ndim == 1 else word.sites
        ops = word.ops[None, ...] if word.sites.ndim == 1 else word.ops
        coeff = jnp.atleast_1d(word.coeff)
        B, k = sites.shape
        d = ops.shape[-1]
        if B == 0 or k == 0:
            return word

        N = self.M.shape[0]
        idx = jnp.arange(d)
        deltas = jnp.arange(-(d - 1), d, dtype=self.M.dtype)  # R = 2d - 1
        R = 2 * d - 1
        # In basis |S,+S⟩...|S,-S⟩, |p⟩⟨q| changes S_z by (S - p) - (S - q) = q - p.
        masks = (idx[None, None, :] - idx[None, :, None]) == jnp.arange(-(d - 1), d)[:, None, None]

        combos = jnp.array(list(itertools.product(range(R), repeat=k)), dtype=jnp.int32)
        C = combos.shape[0]
        delta_ck = deltas[combos]  # (C, k)
        masks_ck = masks[combos]  # (C, k, d, d)

        ops_exp = ops[:, None, :, :, :] * masks_ck[None, :, :, :, :]  # (B, C, k, d, d)
        etas = jnp.zeros((B, C, N), dtype=self.M.dtype)
        for r in range(k):
            one_hot_r = jax.nn.one_hot(sites[:, r], N, dtype=self.M.dtype)  # (B, N)
            etas = etas + delta_ck[None, :, r, None] * one_hot_r[:, None, :]

        theta, phase = self._twist_and_phase_batched(etas)  # (B, C, N), (B, C)
        if word.twist is not None:
            tw_old = word.twist
            if tw_old.ndim == 1:
                tw_old = tw_old[None, None, :]
            else:
                tw_old = tw_old[:, None, :]
            theta = tw_old + theta

        coeff_new = (coeff[:, None] * phase).reshape(B * C)
        sites_new = jnp.broadcast_to(sites[:, None, :], (B, C, k)).reshape(B * C, k)
        ops_new = ops_exp.reshape(B * C, k, d, d)
        twist_new = theta.reshape(B * C, N)
        return OperatorWord(
            kind="local_product",
            sector=word.sector,
            coeff=coeff_new,
            sites=sites_new,
            ops=ops_new,
            twist=twist_new,
            charge_change=etas.reshape(B * C, N),
            aux=word.aux,
        )

    def _pull_local_sun(self, word):
        from ..operator.terms import OperatorWord

        sites = word.sites[None, :] if word.sites.ndim == 1 else word.sites
        ops = word.ops[None, ...] if word.sites.ndim == 1 else word.ops
        coeff = jnp.atleast_1d(word.coeff)
        B, k = sites.shape
        d = ops.shape[-1]
        if B == 0 or k == 0:
            return word

        N = self.M.shape[0] // d
        # Component 0: full diagonal (η = 0); components 1..d(d-1): off-diagonal |p⟩⟨q| (η = e_p - e_q).
        mask_list = [jnp.eye(d, dtype=bool)]
        eta_list = [jnp.zeros(d, dtype=self.M.dtype)]
        for p in range(d):
            for q in range(d):
                if p != q:
                    mask_list.append(jnp.zeros((d, d), dtype=bool).at[p, q].set(True))
                    eta_list.append(
                        jnp.zeros(d, dtype=self.M.dtype).at[p].set(1.0).at[q].set(-1.0)
                    )
        masks = jnp.stack(mask_list, axis=0)  # (R, d, d)
        local_etas = jnp.stack(eta_list, axis=0)  # (R, d)
        R = masks.shape[0]

        combos = jnp.array(list(itertools.product(range(R), repeat=k)), dtype=jnp.int32)
        C = combos.shape[0]
        masks_ck = masks[combos]  # (C, k, d, d)
        ops_exp = ops[:, None, :, :, :] * masks_ck[None, :, :, :, :]

        etas = jnp.zeros((B, C, N, d), dtype=self.M.dtype)
        for r in range(k):
            one_hot_r = jax.nn.one_hot(sites[:, r], N, dtype=self.M.dtype)  # (B, N)
            e_r = local_etas[combos[:, r]]  # (C, d)
            etas = etas + one_hot_r[:, None, :, None] * e_r[None, :, None, :]

        etas_flat = etas.reshape(B, C, N * d)
        theta, phase = self._twist_and_phase_batched(etas_flat)
        if word.twist is not None:
            tw_old = word.twist
            if tw_old.ndim == 1:
                tw_old = tw_old[None, None, :]
            elif tw_old.ndim == 2 and tw_old.shape == (N, d):
                tw_old = tw_old.reshape(1, 1, N * d)
            elif tw_old.ndim == 2:
                tw_old = tw_old[:, None, :]
            else:
                tw_old = tw_old.reshape(B, 1, N * d)
            theta = tw_old + theta

        return OperatorWord(
            kind="local_product",
            sector=word.sector,
            coeff=(coeff[:, None] * phase).reshape(B * C),
            sites=jnp.broadcast_to(sites[:, None, :], (B, C, k)).reshape(B * C, k),
            ops=ops_exp.reshape(B * C, k, d, d),
            twist=theta.reshape(B * C, N * d),
            charge_change=etas_flat.reshape(B * C, N * d),
            aux=word.aux,
        )

    def _pull_local_cluster(self, word, reference):
        from ..operator.terms import OperatorWord

        if reference is None or not hasattr(reference, "charges"):
            raise ValueError(
                "CartanPhase.pull_terms for sector='cluster' requires reference=ClusterState(...)."
            )
        charges = jnp.asarray(reference.charges, dtype=self.M.dtype)  # (N_c, k_c, d_c)
        N_c, k_c, d_c = charges.shape
        sites = word.sites[None, :] if word.sites.ndim == 1 else word.sites
        ops = word.ops[None, ...] if word.sites.ndim == 1 else word.ops
        coeff = jnp.atleast_1d(word.coeff)
        B, k = sites.shape
        if B == 0 or k == 0:
            return word

        mask_list = [jnp.eye(d_c, dtype=bool)]
        pairs = [(0, 0)]
        for m in range(d_c):
            for n in range(d_c):
                if m != n:
                    mask_list.append(jnp.zeros((d_c, d_c), dtype=bool).at[m, n].set(True))
                    pairs.append((m, n))
        masks = jnp.stack(mask_list, axis=0)  # (R, d_c, d_c)
        m_idx = jnp.array([p[0] for p in pairs], dtype=jnp.int32)
        n_idx = jnp.array([p[1] for p in pairs], dtype=jnp.int32)
        R = masks.shape[0]

        combos = jnp.array(list(itertools.product(range(R), repeat=k)), dtype=jnp.int32)
        C = combos.shape[0]
        masks_ck = masks[combos]  # (C, k, d_c, d_c)
        ops_exp = ops[:, None, :, :, :] * masks_ck[None, :, :, :, :]

        etas = jnp.zeros((B, C, N_c, k_c), dtype=self.M.dtype)
        for r in range(k):
            q_site = charges[sites[:, r]]  # (B, k_c, d_c)
            mr = m_idx[combos[:, r]]  # (C,)
            nr = n_idx[combos[:, r]]  # (C,)
            # q_diff[b, c, a] = charges[sites[b, r], a, mr[c]] - charges[sites[b, r], a, nr[c]]
            q_diff = jnp.swapaxes(q_site[:, :, mr] - q_site[:, :, nr], 1, 2)  # (B, C, k_c)
            one_hot_r = jax.nn.one_hot(sites[:, r], N_c, dtype=self.M.dtype)  # (B, N_c)
            etas = etas + one_hot_r[:, None, :, None] * q_diff[:, :, None, :]

        etas_flat = etas.reshape(B, C, N_c * k_c)
        theta, phase = self._twist_and_phase_batched(etas_flat)
        if word.twist is not None:
            tw_old = word.twist
            if tw_old.ndim == 1:
                tw_old = tw_old[None, None, :]
            elif tw_old.ndim == 2 and tw_old.shape == (N_c, k_c):
                tw_old = tw_old.reshape(1, 1, N_c * k_c)
            elif tw_old.ndim == 2:
                tw_old = tw_old[:, None, :]
            else:
                tw_old = tw_old.reshape(B, 1, N_c * k_c)
            theta = tw_old + theta

        return OperatorWord(
            kind="local_product",
            sector=word.sector,
            coeff=(coeff[:, None] * phase).reshape(B * C),
            sites=jnp.broadcast_to(sites[:, None, :], (B, C, k)).reshape(B * C, k),
            ops=ops_exp.reshape(B * C, k, d_c, d_c),
            twist=theta.reshape(B * C, N_c * k_c),
            charge_change=etas_flat.reshape(B * C, N_c * k_c),
            aux=word.aux,
        )

    def _pull_hopping_matrix(self, word, base_kind: str):
        from ..operator.terms import OperatorWord

        M_s = self.sym_M()
        diag_M = jnp.diagonal(M_s)
        theta_mat = M_s[:, None, :] - M_s[None, :, :]  # (N, N, N)
        arg = -0.5 * (diag_M[:, None] + diag_M[None, :] - 2.0 * M_s)
        if self.ell is not None:
            arg = arg + (self.ell[:, None] - self.ell[None, :])
        phase_mat = jnp.exp(1j * arg)
        if word.twist is not None:
            if word.twist.ndim == 1:
                theta_mat = theta_mat + word.twist[None, None, :]
            else:
                theta_mat = theta_mat + word.twist
        return OperatorWord(
            kind=f"{base_kind}_twisted_matrix",
            sector=word.sector,
            coeff=word.coeff * phase_mat,
            twist=theta_mat,
        )

    def pull_terms(self, operator, *, reference=None):
        r"""Pull a structured `OperatorSum` back through $U = U_{\mathrm{outer}} \exp\!\left(-\frac{i}{2} Q^{\mathsf{T}} M Q - i \boldsymbol{\ell}^{\mathsf{T}} Q\right)$."""
        from ..operator.terms import OperatorSum

        op = _as_operator_sum(operator)
        if self.outer is not None:
            op = self.outer.pull_terms(op, reference=reference)

        pulled_terms = []
        for word in op.terms:
            kind = word.kind
            if kind == "local_product":
                if word.sector == "spin":
                    pulled_terms.append(self._pull_local_spin(word))
                elif word.sector == "sun":
                    pulled_terms.append(self._pull_local_sun(word))
                elif word.sector == "cluster":
                    pulled_terms.append(self._pull_local_cluster(word, reference))
                else:
                    raise TypeError(
                        f"CartanPhase.pull_terms does not support local_product sector {word.sector!r}."
                    )
            elif kind in (
                "fermion_density_density",
                "boson_quartic_normal",
                "boson_density_density",
            ):
                # Diagonal Cartan operators commute identically with V(M, ℓ).
                pulled_terms.append(word)
            elif kind in ("fermion_hopping", "fermion_hopping_twisted_matrix"):
                pulled_terms.append(self._pull_hopping_matrix(word, "fermion_hopping"))
            elif kind in ("boson_hopping", "boson_hopping_twisted_matrix"):
                pulled_terms.append(self._pull_hopping_matrix(word, "boson_hopping"))
            else:
                raise TypeError(
                    f"CartanPhase.pull_terms does not support OperatorWord kind={kind!r}."
                )

        return OperatorSum(
            tuple(pulled_terms),
            constant=op.constant,
            sector=op.sector,
            complex_frame=op.complex_frame,
        )

    def expect_fermion(
        self,
        Gamma: Array,
        sites: tuple[int, ...],
        daggers: tuple[bool, ...],
        *,
        is_majorana: bool = False,
        active: Array | tuple[int, ...] | list[int] | None = None,
    ) -> Array:
        r"""Exact $U_1$ expectation $\langle c_{s_1}^{(\dagger)} \cdots c_{s_k}^{(\dagger)} \rangle$ on $U_{\mathrm{outer}} V(M, \boldsymbol{\ell}) \rho_G U^\dagger$.

        Supports optional outer $\mathrm{SO}(2N)$ Majorana rotation in `self.outer` (`group="so2n"`).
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
        r"""Exact $U_2$ expectation $\langle b_{s_1}^{(\dagger)} \cdots b_{s_k}^{(\dagger)} \rangle$ on $V(M, \boldsymbol{\ell}) \rho_G V(M, \boldsymbol{\ell})^\dagger$."""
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
        r"""Exact $\mathrm{SU}(2)^N$ GCS expectation $\langle S_{a_1}^{(k_1)} \cdots S_{a_r}^{(k_r)} \rangle$ ($r = 1$ or $2$)."""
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
        r"""Exact $\mathrm{SU}(d)^N$ Cartan expectation (pure or thermal)."""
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
        r"""Cross-sector Cartan expectation for $U_5$, spin–fermion, spin–boson, etc.

        Given total charge change `eta` partitioned according to `sector_sizes`,
        splits $\boldsymbol{\theta} = M \boldsymbol{\eta}$ across sectors and multiplies
        $\phi \prod_s \mathrm{eval}_s(\boldsymbol{\theta}_s)$.
        """
        theta, phase = self.twist_and_phase(eta)
        out = phase
        offset = 0
        for size, evaluator in zip(sector_sizes, sector_evaluators, strict=True):
            theta_s = theta[offset : offset + size]
            out = out * evaluator(theta_s)
            offset += size
        return out
