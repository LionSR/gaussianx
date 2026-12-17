r"""Compact-group coherent variational states: $\mathrm{SU}(2)^N$, thermal $\mathrm{SU}(2)^N$, $\mathrm{SU}(d)^N$, and cluster states."""

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from ..geometry.tangent import qr_orthonormalize as _retract_unitary
from ..group import su2, sun
from ._base import _EnergyState, _gradient


def _su2_coherent_ket(u2: Array, S: float) -> Array:
    r"""Polynomial spin-$S$ lowest-weight coherent ket $U_S(u_2)|S, -S\rangle$ with shape $(\dots, 2S + 1)$."""
    n2s = int(round(2 * S))
    if n2s == 1:
        return u2[..., :, 1]
    u01, u11 = u2[..., 0, 1], u2[..., 1, 1]
    comps = [
        math.sqrt(math.comb(n2s, p)) * su2._pow_int(u01, n2s - p) * su2._pow_int(u11, p)
        for p in range(n2s + 1)
    ]
    return jnp.stack(comps, axis=-1)


def _fold_same_site_ops(sites_b: Array, ops_b: Array) -> tuple[Array, Array]:
    """Fold same-site factors left-to-right into their first occurrence; return `(eff_ops, is_first)`."""
    k = sites_b.shape[0]
    d = ops_b.shape[-1]
    I_d = jnp.eye(d, dtype=ops_b.dtype)
    eff = [ops_b[r] for r in range(k)]
    is_first = [jnp.asarray(True)]
    for r in range(1, k):
        first_r = jnp.asarray(True)
        for q in range(r):
            same = sites_b[r] == sites_b[q]
            eff[q] = jnp.where(same, eff[q] @ eff[r], eff[q])
            eff[r] = jnp.where(same, I_d, eff[r])
            first_r = first_r & (~same)
        is_first.append(first_r)
    return jnp.stack(eff, axis=0), jnp.stack(is_first, axis=0)


def _prepare_local_word(word):
    """Normalize batched `local_product` arrays to shapes `(B, k)`, `(B, k, d, d)`, and `(B,)`."""
    if word.kind != "local_product":
        raise ValueError(f"Expected OperatorWord kind='local_product', got {word.kind!r}.")
    sites = word.sites
    ops = word.ops
    coeff = word.coeff
    if sites.ndim == 1:
        sites = sites[None, :]
        ops = ops[None, ...]
        coeff = jnp.atleast_1d(coeff)
    return sites, ops, coeff


def _contract_local_product_pure(
    psi: Array,
    word,
    theta_diag: Array | None,
) -> Array:
    """Contract a batched `local_product` word on product pure local kets `psi: (N, d)`."""
    sites, ops, coeff = _prepare_local_word(word)
    B, k = sites.shape
    cdtype = jnp.result_type(psi, ops, coeff, 1j if theta_diag is not None else psi)
    if B == 0:
        return jnp.zeros((), dtype=cdtype)

    psi_c = jnp.asarray(psi, dtype=cdtype)
    ops_c = jnp.asarray(ops, dtype=cdtype)
    coeff_c = jnp.asarray(coeff, dtype=cdtype)

    if theta_diag is None:
        if k == 0:
            return jnp.sum(coeff_c)
        if k == 1:
            p0 = psi_c[sites[:, 0]]
            vals = jnp.einsum("bi,bij,bj->b", p0.conj(), ops_c[:, 0], p0)
            return jnp.sum(coeff_c * vals)

        def eval_untwisted(sites_b, ops_b):
            eff_ops, is_first = _fold_same_site_ops(sites_b, ops_b)
            p_sel = psi_c[sites_b]
            factors = jnp.einsum("ri,rij,rj->r", p_sel.conj(), eff_ops, p_sel)
            return jnp.prod(jnp.where(is_first, factors, 1.0))

        return jnp.sum(coeff_c * jax.vmap(eval_untwisted)(sites, ops_c))

    # Twisted case: theta_diag has shape (N, d) or (B, N, d).
    th = jnp.asarray(theta_diag, dtype=cdtype)
    if th.ndim == 2:
        th = jnp.broadcast_to(th[None, :, :], (B, *th.shape))
    exp_th = jnp.exp(1j * th)  # (B, N, d)
    probs = psi_c.conj() * psi_c  # (N, d)

    def eval_twisted(sites_b, ops_b, exp_b):
        site_vals = jnp.sum(probs * exp_b, axis=-1)  # (N,)
        if k > 0:
            eff_ops, is_first = _fold_same_site_ops(sites_b, ops_b)
            for r in range(k):
                s = sites_b[r]
                bra = psi_c[s].conj() * exp_b[s]
                v_r = jnp.sum(bra * (eff_ops[r] @ psi_c[s]))
                site_vals = site_vals.at[s].set(jnp.where(is_first[r], v_r, site_vals[s]))
        return jnp.prod(site_vals)

    return jnp.sum(coeff_c * jax.vmap(eval_twisted)(sites, ops_c, exp_th))


def _contract_local_product_mixed(
    u: Array,
    weights: Array,
    word,
    theta_diag: Array | None,
) -> Array:
    r"""Contract a batched `local_product` word on product mixed states $\rho_i = u_i \operatorname{diag}(w_i) u_i^\dagger$."""
    sites, ops, coeff = _prepare_local_word(word)
    B, k = sites.shape
    cdtype = jnp.result_type(u, weights, ops, coeff, 1j)
    if B == 0:
        return jnp.zeros((), dtype=cdtype)

    u_c = jnp.asarray(u, dtype=cdtype)
    uh_c = jnp.swapaxes(u_c.conj(), -1, -2)  # (N, p, i)
    w_c = jnp.asarray(weights, dtype=cdtype)  # (N, d)
    ops_c = jnp.asarray(ops, dtype=cdtype)
    coeff_c = jnp.asarray(coeff, dtype=cdtype)

    if theta_diag is None:
        if k == 0:
            return jnp.sum(coeff_c)
        if k == 1:
            s0 = sites[:, 0]
            diag_g = jnp.einsum("bpi,bij,bjp->bp", uh_c[s0], ops_c[:, 0], u_c[s0])
            vals = jnp.sum(w_c[s0] * diag_g, axis=-1)
            return jnp.sum(coeff_c * vals)

        def eval_untwisted(sites_b, ops_b):
            eff_ops, is_first = _fold_same_site_ops(sites_b, ops_b)
            diag_g = jnp.einsum("rpi,rij,rjp->rp", uh_c[sites_b], eff_ops, u_c[sites_b])
            factors = jnp.sum(w_c[sites_b] * diag_g, axis=-1)
            return jnp.prod(jnp.where(is_first, factors, 1.0))

        return jnp.sum(coeff_c * jax.vmap(eval_untwisted)(sites, ops_c))

    th = jnp.asarray(theta_diag, dtype=cdtype)
    if th.ndim == 2:
        th = jnp.broadcast_to(th[None, :, :], (B, *th.shape))
    exp_th = jnp.exp(1j * th)  # (B, N, d)

    def eval_twisted(sites_b, ops_b, exp_b):
        diag_spec = jnp.einsum("npi,ni,nip->np", uh_c, exp_b, u_c)
        site_vals = jnp.sum(w_c * diag_spec, axis=-1)  # (N,)
        if k > 0:
            eff_ops, is_first = _fold_same_site_ops(sites_b, ops_b)
            for r in range(k):
                s = sites_b[r]
                diag_r = jnp.einsum("pi,i,ij,jp->p", uh_c[s], exp_b[s], eff_ops[r], u_c[s])
                v_r = jnp.sum(w_c[s] * diag_r)
                site_vals = site_vals.at[s].set(jnp.where(is_first[r], v_r, site_vals[s]))
        return jnp.prod(site_vals)

    return jnp.sum(coeff_c * jax.vmap(eval_twisted)(sites, ops_c, exp_th))


def _normalize_quats(q: Array) -> Array:
    nrm = jnp.linalg.norm(q, axis=-1, keepdims=True)
    safe = jnp.where(nrm > 0, nrm, 1.0)
    return q / safe


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinCoherent(_EnergyState):
    r"""Pure $\mathrm{SU}(2)^N$ spin-$S$ coherent state $|\psi\rangle = \bigotimes_k U_S(u(q_k))|S, -S\rangle$.

    Stored as unit quaternions `q` of shape `(N, 4)` with
    $u(q) = w I + i(x \sigma_x + y \sigma_y + z \sigma_z)$.
    Exact Kähler geometry on $(S^2)^N$ has symplectic form
    $\omega = -S \sin\theta\, d\theta \wedge d\phi$ and metric
    $g = S(d\theta^2 + \sin^2\theta\, d\phi^2)$, giving real-time precession
    $\partial_t \mathbf{n} = \frac{1}{S} (\partial E / \partial \mathbf{n}) \times \mathbf{n}$
    and imaginary-time descent
    $\partial_\tau \mathbf{n} = -\frac{1}{S} (I - \mathbf{n}\mathbf{n}^T)\,\partial E / \partial \mathbf{n}$.
    """

    q: Array
    spin: float = field(default=0.5, metadata={"static": True})
    sector = "spin"
    needs_retraction = True

    @classmethod
    def aligned(cls, N: int, axis: str = "-z", *, spin: float = 0.5) -> "SpinCoherent":
        r"""Product spin-$S$ state polarized along $\pm x$, $\pm y$, or $\pm z$."""
        s2 = 1.0 / jnp.sqrt(2.0)
        table = {
            "-z": [1.0, 0.0, 0.0, 0.0],
            "+z": [0.0, 0.0, 1.0, 0.0],
            "+x": [s2, 0.0, s2, 0.0],
            "-x": [s2, 0.0, -s2, 0.0],
            "+y": [s2, -s2, 0.0, 0.0],
            "-y": [s2, s2, 0.0, 0.0],
        }
        if axis not in table:
            raise ValueError(f"Unknown axis {axis!r}; expected one of {tuple(table)}.")
        q0 = jnp.asarray(table[axis], dtype=jnp.float64)
        return cls(jnp.broadcast_to(q0, (N, 4)).copy(), spin=spin)

    @classmethod
    def from_angles(cls, theta: Array, phi: Array, *, spin: float = 0.5) -> "SpinCoherent":
        r"""Construct from polar angles $(\theta, \phi)$ with Bloch vector $(\sin\theta \cos\phi, \sin\theta \sin\phi, \cos\theta)$.

        Maps $|S, -S\rangle$ to Bloch vector $\mathbf{n} = (\sin\theta \cos\phi, \sin\theta \sin\phi, \cos\theta)$
        via $u = \exp(-i \phi S_z) \exp(-i (\pi - \theta) S_y)$.
        """
        u = su2.euler_to_su2(jnp.pi - jnp.asarray(theta), jnp.asarray(phi))
        return cls(su2.su2_to_quat(u), spin=spin)

    def su2_matrices(self) -> Array:
        return su2.quat_to_su2(self.q)

    def bloch_vectors(self) -> Array:
        r"""Unit Bloch vectors $\mathbf{n}_k = \langle \mathbf{S}_k \rangle / S \in S^2$ of shape `(N, 3)`."""
        R = su2.quat_to_so3(self.q)
        # Since ρ_ref = u |S,-S⟩⟨S,-S| u†, ⟨S_a⟩ = ⟨-S| u† S_a u |-S⟩ = -S R[a, 2].
        return -R[..., :, 2]

    def spin_expectations(self) -> Array:
        r"""Local spin expectations $\langle \mathbf{S}_k \rangle = S \mathbf{n}_k$ of shape `(N, 3)`."""
        return self.spin * self.bloch_vectors()

    def is_pure(self):
        return jnp.asarray(True)

    def entropy(self):
        return jnp.zeros((), dtype=self.q.dtype)

    def retract(self) -> "SpinCoherent":
        return SpinCoherent(_normalize_quats(self.q), spin=self.spin)

    def retract_step(self, tangent: "SpinCoherent", h) -> "SpinCoherent":
        return SpinCoherent(_normalize_quats(self.q + h * tangent.q), spin=self.spin)

    def _project(self, grad: "SpinCoherent", *, real_time: bool) -> "SpinCoherent":
        r"""Exact Kähler projection on $S^2$ in unit-quaternion coordinates (mobility $1/S$).

        Let $R_a(q) = \left.\partial_{\varepsilon_a} [u(q)\exp(-i\varepsilon_a \sigma_a / 2)]\right|_{\varepsilon=0}$
        (in quaternion coordinates) be the right-invariant tangent vectors on $\mathrm{SU}(2)$
        at $q$, where $a \in \{x, y\}$ span the physical $S^2$ tangent space and $a = z$
        is the $\mathrm{U}(1)$ phase stabilizer of $|S, -S\rangle$. With
        $|V_a\rangle = -i S_a |S, -S\rangle$ satisfying
        $\langle V_a | V_b \rangle = \tfrac{S}{2}(\delta_{ab} - i \varepsilon_{ab})$,
        the Kähler metric is $g_{ab} = S \delta_{ab}$ and the symplectic form is
        $\omega_{ab} = -S \varepsilon_{ab}$. Writing $g_a = \langle \partial E / \partial q, R_a(q) \rangle$
        for the directional derivative of `grad.q` along $R_a(q)$:

        - **Real time:** $\frac{dq}{dt} = \frac{1}{S}(-g_y R_x + g_x R_y)$, equivalent to
          $\partial_t \mathbf{n} = \frac{1}{S} (\partial E / \partial \mathbf{n}) \times \mathbf{n}$.
        - **Imaginary time:** $\frac{dq}{d\tau} = -\frac{1}{S}(g_x R_x + g_y R_y)$, equivalent to
          $\partial_\tau \mathbf{n} = -\frac{1}{S}(I - \mathbf{n}\mathbf{n}^T)\,\partial E / \partial \mathbf{n}$.
        """
        # Right-invariant SU(2) tangent generators R_a = d/d_eps [u(q) exp(-i eps sigma_a / 2)].
        u = su2.quat_to_su2(self.q)
        sx, sy, _ = su2._paulis(u.dtype)
        Rx = su2.su2_to_quat(u @ (-0.5j * sx))  # (N, 4)
        Ry = su2.su2_to_quat(u @ (-0.5j * sy))  # (N, 4)
        gx = jnp.sum(grad.q * Rx, axis=-1, keepdims=True)
        gy = jnp.sum(grad.q * Ry, axis=-1, keepdims=True)
        inv_S = 1.0 / self.spin
        if real_time:
            dq = inv_S * (-gy * Rx + gx * Ry)
        else:
            dq = -inv_S * (gx * Rx + gy * Ry)
        return SpinCoherent(dq, spin=self.spin)

    def project_tangent(self, euc_grad: "SpinCoherent", *, real_time: bool = False) -> "SpinCoherent":
        return self._project(euc_grad, real_time=real_time)

    def riemannian_grad(self, euc_grad: "SpinCoherent") -> "SpinCoherent":
        desc = self._project(euc_grad, real_time=False)
        return SpinCoherent(-desc.q, spin=self.spin)

    def transport(self, tangent: "SpinCoherent", to_state: "SpinCoherent") -> "SpinCoherent":
        u = su2.quat_to_su2(to_state.q)
        sx, sy, _ = su2._paulis(u.dtype)
        Rx = su2.su2_to_quat(u @ (-0.5j * sx))
        Ry = su2.su2_to_quat(u @ (-0.5j * sy))
        tx = 4.0 * jnp.sum(tangent.q * Rx, axis=-1, keepdims=True)
        ty = 4.0 * jnp.sum(tangent.q * Ry, axis=-1, keepdims=True)
        return SpinCoherent((tx * Rx + ty * Ry).astype(to_state.q.dtype), spin=to_state.spin)

    def perturb(self, key, scale: float = 0.25) -> "SpinCoherent":
        noise = jax.random.normal(key, self.q.shape, dtype=self.q.dtype) * scale
        return SpinCoherent(_normalize_quats(self.q + noise), spin=self.spin)

    def real_time_rhs(self, H) -> "SpinCoherent":
        return self._project(jax.grad(H.energy)(self), real_time=True)

    def imaginary_time_rhs(self, H, T=None) -> "SpinCoherent":
        return self._project(_gradient(self, H, T), real_time=False)

    def contract_terms(self, word):
        d = int(round(2 * self.spin + 1))
        ms = jnp.array([self.spin - m for m in range(d)], dtype=self.q.dtype)
        psi = _su2_coherent_ket(self.su2_matrices(), self.spin)
        theta_diag = None if word.twist is None else word.twist[..., None] * ms
        return _contract_local_product_pure(psi, word, theta_diag)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ThermalSpinCoherent(_EnergyState):
    r"""Cartan–Gibbs thermal $\mathrm{SU}(2)^N$ state $\rho = \bigotimes_k U_S(u(q_k)) \bigl[\exp(\lambda_k S_z) / Z_S(\lambda_k)\bigr] U_S(u(q_k))^\dagger$."""

    q: Array
    lam: Array
    spin: float = field(default=0.5, metadata={"static": True})
    sector = "spin"
    needs_retraction = True

    def su2_matrices(self) -> Array:
        return su2.quat_to_su2(self.q)

    def spin_expectations(self) -> Array:
        r"""Local spin expectations $\langle \mathbf{S}_k \rangle = \mu_S(\lambda_k) R_k \mathbf{e}_z$ of shape `(N, 3)`."""
        _, mu, _ = su2.su2_entropy_and_moments(self.spin, self.lam)
        R = su2.quat_to_so3(self.q)
        return mu[..., None] * R[..., :, 2]

    def entropy(self) -> Array:
        return su2.su2_entropy(self.spin, self.lam)

    def is_pure(self):
        return jnp.asarray(False)

    def is_mixed_interior(self):
        return jnp.all(jnp.isfinite(self.lam))

    def retract(self) -> "ThermalSpinCoherent":
        return ThermalSpinCoherent(_normalize_quats(self.q), self.lam, spin=self.spin)

    def retract_step(self, tangent: "ThermalSpinCoherent", h) -> "ThermalSpinCoherent":
        return ThermalSpinCoherent(
            _normalize_quats(self.q + h * tangent.q),
            self.lam + h * tangent.lam,
            spin=self.spin,
        )

    def _project(self, grad: "ThermalSpinCoherent", *, real_time: bool) -> "ThermalSpinCoherent":
        u = su2.quat_to_su2(self.q)
        sx, sy, _ = su2._paulis(u.dtype)
        Rx = su2.su2_to_quat(u @ (-0.5j * sx))
        Ry = su2.su2_to_quat(u @ (-0.5j * sy))
        gx = jnp.sum(grad.q * Rx, axis=-1, keepdims=True)
        gy = jnp.sum(grad.q * Ry, axis=-1, keepdims=True)
        _, mu, var = su2.su2_entropy_and_moments(self.spin, self.lam)
        if real_time:
            # Isospectral von Neumann precession: λ̇ = 0, ω_{xy} = -μ(λ) (since ⟨S_z⟩ = +μ).
            safe_mu = jnp.where(jnp.abs(mu) > 1e-12, mu, 1.0)[..., None]
            dq = jnp.where(jnp.abs(mu)[..., None] > 1e-12, (-gy * Rx + gx * Ry) / safe_mu, 0.0)
            return ThermalSpinCoherent(dq, jnp.zeros_like(self.lam), spin=self.spin)
        # Purification metric on Cartan–Gibbs: g_{λλ} = var(λ)/2, so dλ/dτ = -2 var⁻¹ ∂F/∂λ.
        # Transverse rotation mobility scales with 1/var (smooth through λ = 0).
        safe_var = jnp.where(var > 1e-14, var, 1.0)
        dlam = -2.0 * grad.lam / safe_var
        dq = -(gx * Rx + gy * Ry) / safe_var[..., None]
        return ThermalSpinCoherent(dq, dlam, spin=self.spin)

    def project_tangent(
        self, euc_grad: "ThermalSpinCoherent", *, real_time: bool = False
    ) -> "ThermalSpinCoherent":
        return self._project(euc_grad, real_time=real_time)

    def riemannian_grad(self, euc_grad: "ThermalSpinCoherent") -> "ThermalSpinCoherent":
        desc = self._project(euc_grad, real_time=False)
        return ThermalSpinCoherent(-desc.q, -desc.lam, spin=self.spin)

    def transport(
        self, tangent: "ThermalSpinCoherent", to_state: "ThermalSpinCoherent"
    ) -> "ThermalSpinCoherent":
        u = su2.quat_to_su2(to_state.q)
        sx, sy, _ = su2._paulis(u.dtype)
        Rx = su2.su2_to_quat(u @ (-0.5j * sx))
        Ry = su2.su2_to_quat(u @ (-0.5j * sy))
        tx = 4.0 * jnp.sum(tangent.q * Rx, axis=-1, keepdims=True)
        ty = 4.0 * jnp.sum(tangent.q * Ry, axis=-1, keepdims=True)
        return ThermalSpinCoherent(
            (tx * Rx + ty * Ry).astype(to_state.q.dtype),
            jnp.real(tangent.lam).astype(to_state.lam.dtype),
            spin=to_state.spin,
        )

    def perturb(self, key, scale: float = 0.25) -> "ThermalSpinCoherent":
        kq, kl = jax.random.split(key)
        dq = jax.random.normal(kq, self.q.shape, dtype=self.q.dtype) * scale
        dlam = jax.random.normal(kl, self.lam.shape, dtype=self.lam.dtype) * scale
        return ThermalSpinCoherent(
            _normalize_quats(self.q + dq), self.lam + dlam, spin=self.spin
        )

    def real_time_rhs(self, H) -> "ThermalSpinCoherent":
        return self._project(jax.grad(H.energy)(self), real_time=True)

    def imaginary_time_rhs(self, H, T=None) -> "ThermalSpinCoherent":
        return self._project(_gradient(self, H, T), real_time=False)

    def contract_terms(self, word):
        d = int(round(2 * self.spin + 1))
        ms = jnp.array([self.spin - m for m in range(d)], dtype=self.q.dtype)
        u = su2.su2_to_spin_S(self.su2_matrices(), self.spin)
        weights = jax.nn.softmax(self.lam[:, None] * ms[None, :], axis=-1)
        theta_diag = None if word.twist is None else word.twist[..., None] * ms
        return _contract_local_product_mixed(u, weights, word, theta_diag)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SUnCoherent(_EnergyState):
    r"""Pure or Cartan–Gibbs thermal $\mathrm{SU}(d)^N$ coherent state (2012.12162).

    - **Pure** (`lam is None`): $|\psi\rangle = \bigotimes_k u_k |0\rangle$ with unitary
      `u` of shape `(N, d, d)`.
    - **Thermal** (`lam` of shape `(N, d)`):
      $\rho = \bigotimes_k u_k \operatorname{diag}(\operatorname{softmax}(\lambda_k)) u_k^\dagger$.
    """

    u: Array
    lam: Array | None = None
    sector = "sun"
    needs_retraction = True

    def is_pure(self):
        return jnp.asarray(self.lam is None)

    def is_mixed_interior(self):
        return jnp.asarray(self.lam is not None)

    def entropy(self) -> Array:
        if self.lam is None:
            return jnp.zeros((), dtype=self.u.real.dtype)
        return sun.sud_entropy(self.lam)

    def retract(self) -> "SUnCoherent":
        return SUnCoherent(_retract_unitary(self.u), self.lam)

    def retract_step(self, tangent: "SUnCoherent", h) -> "SUnCoherent":
        lam_new = None if self.lam is None else (self.lam + h * tangent.lam).astype(self.lam.dtype)
        return SUnCoherent(_retract_unitary(self.u + h * tangent.u).astype(self.u.dtype), lam_new)

    def riemannian_grad(self, euc_grad: "SUnCoherent") -> "SUnCoherent":
        g_u = (
            euc_grad.u.conj() if jnp.iscomplexobj(self.u) else jnp.real(euc_grad.u)
        ).astype(self.u.dtype)
        g_u_tan = 0.5 * (g_u - self.u @ g_u.conj().mT @ self.u)
        if self.lam is None:
            g_lam = None
        else:
            g_l = jnp.real(euc_grad.lam).astype(self.lam.dtype)
            g_lam = g_l - jnp.mean(g_l, axis=-1, keepdims=True)
        return SUnCoherent(g_u_tan.astype(self.u.dtype), g_lam)

    def transport(self, tangent: "SUnCoherent", to_state: "SUnCoherent") -> "SUnCoherent":
        t_u = tangent.u.astype(to_state.u.dtype)
        t_u_proj = 0.5 * (t_u - to_state.u @ t_u.conj().mT @ to_state.u)
        if to_state.lam is None:
            t_lam = None
        else:
            t_l = jnp.real(tangent.lam).astype(to_state.lam.dtype)
            t_lam = t_l - jnp.mean(t_l, axis=-1, keepdims=True)
        return SUnCoherent(t_u_proj.astype(to_state.u.dtype), t_lam)

    def perturb(self, key, scale: float = 0.25) -> "SUnCoherent":
        ku, kl = jax.random.split(key)
        if jnp.iscomplexobj(self.u):
            kr, ki = jax.random.split(ku)
            rdtype = self.u.real.dtype
            du = (
                jax.random.normal(kr, self.u.shape, dtype=rdtype)
                + 1j * jax.random.normal(ki, self.u.shape, dtype=rdtype)
            ) * (scale / jnp.sqrt(2.0))
        else:
            du = jax.random.normal(ku, self.u.shape, dtype=self.u.dtype) * scale
        lam_new = (
            None
            if self.lam is None
            else self.lam + jax.random.normal(kl, self.lam.shape, dtype=self.lam.dtype) * scale
        )
        return SUnCoherent(_retract_unitary((self.u + du).astype(self.u.dtype)), lam_new)

    def contract_terms(self, word):
        N, d, _ = self.u.shape
        if word.twist is None:
            theta_diag = None
        else:
            tw = word.twist
            if tw.ndim == 1 and tw.shape[0] == N * d:
                theta_diag = tw.reshape(N, d)
            elif tw.ndim == 2 and tw.shape == (N, d):
                theta_diag = tw
            elif tw.ndim == 2 and tw.shape[-1] == N * d:
                theta_diag = tw.reshape(tw.shape[0], N, d)
            elif tw.ndim == 3 and tw.shape[-2:] == (N, d):
                theta_diag = tw
            else:
                raise ValueError(
                    f"Incompatible twist shape {tw.shape} for SUnCoherent with N={N}, d={d}."
                )
        if self.lam is None:
            return _contract_local_product_pure(self.u[:, :, 0], word, theta_diag)
        weights = jax.nn.softmax(self.lam, axis=-1)
        return _contract_local_product_mixed(self.u, weights, word, theta_diag)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ClusterState(_EnergyState):
    """Product of entangled local $d_c$-dimensional cluster kets (PRD Study B).

    Stores complex unit vectors `psi` of shape `(N_c, d_c)` (one per cluster,
    e.g., $d_c = 4$ for entangled spin pairs) and fixed diagonal Cartan
    eigenvalues `charges` of shape `(N_c, k_c, d_c)` (e.g., local $S_z$ on each
    spin inside each pair).
    """

    psi: Array
    charges: Array
    sector = "cluster"
    needs_retraction = True

    def is_pure(self):
        return jnp.asarray(True)

    def entropy(self):
        return jnp.zeros((), dtype=self.psi.real.dtype)

    def retract(self) -> "ClusterState":
        nrm = jnp.linalg.norm(self.psi, axis=-1, keepdims=True)
        safe = jnp.where(nrm > 0, nrm, 1.0)
        return ClusterState(self.psi / safe, self.charges)

    def retract_step(self, tangent: "ClusterState", h) -> "ClusterState":
        updated = ClusterState(self.psi + h * tangent.psi, self.charges)
        return updated.retract()

    def _project(self, grad: "ClusterState", *, real_time: bool) -> "ClusterState":
        r"""Exact Kähler TDVP / ITE on the product of projective spaces $\prod_c \mathbb{C}P^{d_c - 1}$."""
        # JAX grad(E)(psi) returns dE/dRe - i dE/dIm = 2 (H psi)*, so H psi = 0.5 * grad.psi.conj().
        # Project onto the tangent space orthogonal to |psi_c> for CP^{d_c - 1} TDVP / ITE.
        h_psi = 0.5 * grad.psi.conj()
        overlap = jnp.sum(self.psi.conj() * h_psi, axis=-1, keepdims=True)
        proj = h_psi - overlap * self.psi
        dpsi = (-1j * proj) if real_time else (-proj)
        return ClusterState(dpsi, jnp.zeros_like(self.charges))

    def project_tangent(self, euc_grad: "ClusterState", *, real_time: bool = False) -> "ClusterState":
        return self._project(euc_grad, real_time=real_time)

    def riemannian_grad(self, euc_grad: "ClusterState") -> "ClusterState":
        desc = self._project(euc_grad, real_time=False)
        return ClusterState(-desc.psi, jnp.zeros_like(self.charges))

    def transport(self, tangent: "ClusterState", to_state: "ClusterState") -> "ClusterState":
        ov = jnp.sum(to_state.psi.conj() * tangent.psi, axis=-1, keepdims=True)
        return ClusterState(
            (tangent.psi - ov * to_state.psi).astype(to_state.psi.dtype),
            jnp.zeros_like(to_state.charges),
        )

    def perturb(self, key, scale: float = 0.25) -> "ClusterState":
        if jnp.iscomplexobj(self.psi):
            kr, ki = jax.random.split(key)
            rdtype = self.psi.real.dtype
            dpsi = (
                jax.random.normal(kr, self.psi.shape, dtype=rdtype)
                + 1j * jax.random.normal(ki, self.psi.shape, dtype=rdtype)
            ) * (scale / jnp.sqrt(2.0))
        else:
            dpsi = jax.random.normal(key, self.psi.shape, dtype=self.psi.dtype) * scale
        return ClusterState((self.psi + dpsi).astype(self.psi.dtype), self.charges).retract()

    def real_time_rhs(self, H) -> "ClusterState":
        return self._project(jax.grad(H.energy)(self), real_time=True)

    def imaginary_time_rhs(self, H, T=None) -> "ClusterState":
        return self._project(_gradient(self, H, T), real_time=False)

    def contract_terms(self, word):
        N_c, k_c, d_c = self.charges.shape
        if word.twist is None:
            theta_diag = None
        else:
            tw = word.twist
            if tw.ndim == 1 and tw.shape[0] == N_c * k_c:
                theta_diag = jnp.einsum("ca,cam->cm", tw.reshape(N_c, k_c), self.charges)
            elif tw.ndim == 2 and tw.shape == (N_c, k_c):
                theta_diag = jnp.einsum("ca,cam->cm", tw, self.charges)
            elif tw.ndim == 2 and tw.shape[-1] == N_c * k_c:
                theta_diag = jnp.einsum(
                    "bca,cam->bcm", tw.reshape(tw.shape[0], N_c, k_c), self.charges
                )
            elif tw.ndim == 3 and tw.shape[-2:] == (N_c, k_c):
                theta_diag = jnp.einsum("bca,cam->bcm", tw, self.charges)
            elif tw.ndim == 2 and tw.shape == (N_c, d_c):
                theta_diag = tw
            elif tw.ndim == 3 and tw.shape[-2:] == (N_c, d_c):
                theta_diag = tw
            else:
                raise ValueError(
                    f"Incompatible twist shape {tw.shape} for ClusterState "
                    f"with N_c={N_c}, k_c={k_c}, d_c={d_c}."
                )
        return _contract_local_product_pure(self.psi, word, theta_diag)
