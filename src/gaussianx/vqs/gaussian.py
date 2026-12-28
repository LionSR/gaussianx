"""Single-sector Gaussian states and pure bosonic kets."""

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from .._state import VariationalState, needs_complex
from ..gaussian import boson_twist, bosons, fermion_twist, fermions, metaplectic, overlap
from ..gaussian.position import PositionKernel
from ..geometry import TangentGeometry
from ..geometry.tangent import lowest_projector, symmetric_function
from ._base import ProjectedFlow, PureState, boson_fields, fermion_field


def _interior_margin(G):
    """Allow for roundoff in the eigenvalues near a pure mode."""
    return 4 * G.shape[-1] * jnp.finfo(G.real.dtype).eps


def _require_pure(state):
    return eqx.error_if(
        state,
        ~state.is_pure(),
        "A Gaussian energy minimum requires a pure start. "
        "For a mixed state supply T > 0 to minimize the free energy.",
    )


def _contract_boson_word(Delta_R: Array, Gamma_b: Array | None, word) -> Array:
    """Contract a structured bosonic `OperatorWord` on a coherent or Gaussian state."""
    kind = word.kind
    N = Delta_R.shape[-1] // 2
    is_coherent = Gamma_b is None

    if kind == "boson_quadrature_linear":
        f = word.coeff
        if word.twist is None:
            return jnp.sum(f * Delta_R)
        Gb = jnp.eye(2 * N, dtype=Delta_R.dtype) if is_coherent else Gamma_b
        return boson_twist.boson_twisted_expect(Delta_R, Gb, word.twist, f[None, :])

    if kind == "boson_creation":
        g = word.coeff
        if word.twist is None:
            dx, dp = jnp.split(Delta_R, 2)
            return jnp.sum(jnp.real(g) * dx + jnp.imag(g) * dp)
        Gb = jnp.eye(2 * N, dtype=Delta_R.dtype) if is_coherent else Gamma_b
        row = jnp.concatenate([jnp.real(g), jnp.imag(g)])[None, :]
        return boson_twist.boson_twisted_expect(Delta_R, Gb, word.twist, row)

    if kind == "boson_quadrature":
        h = word.coeff
        if word.twist is None:
            tr = jnp.trace(h) if is_coherent else jnp.sum(h * Gamma_b)
            return 0.25 * (Delta_R @ h @ Delta_R + tr)
        Gb = jnp.eye(2 * N, dtype=Delta_R.dtype) if is_coherent else Gamma_b
        dtype = jnp.result_type(h, Delta_R)
        I2 = jnp.eye(2 * N, dtype=dtype)
        rows = jnp.stack([I2, jnp.asarray(h, dtype=dtype)], axis=1)
        return 0.25 * jnp.sum(boson_twist.boson_twisted_expect(Delta_R, Gb, word.twist, rows))

    if kind == "boson_hopping":
        H = word.coeff
        if word.twist is None:
            if is_coherent:
                dx, dp = jnp.split(Delta_R, 2)
                alpha = 0.5 * (dx + 1j * dp)
                return jnp.vdot(alpha, H @ alpha)
            _, rho, _ = bosons.normal_moments(Delta_R, Gamma_b)
            return jnp.sum(H * rho)
        Gb = jnp.eye(2 * N, dtype=Delta_R.dtype) if is_coherent else Gamma_b
        cdtype = jnp.result_type(H, Delta_R, word.twist, 1j)
        rows_b, rows_bd = fermion_twist.nambu_majorana_rows(N, dtype=cdtype)
        rows_Hb = jnp.asarray(H, dtype=cdtype) @ rows_b
        rows = jnp.stack([rows_bd, rows_Hb], axis=1)
        return jnp.sum(boson_twist.boson_twisted_expect(Delta_R, Gb, word.twist, rows))

    if kind == "boson_hopping_twisted_matrix":
        Gb = jnp.eye(2 * N, dtype=Delta_R.dtype) if is_coherent else Gamma_b
        cdtype = jnp.result_type(word.coeff, Delta_R, word.twist, 1j)
        rows_b, rows_bd = fermion_twist.nambu_majorana_rows(N, dtype=cdtype)
        idx = jnp.arange(N)
        ig, jg = jnp.meshgrid(idx, idx, indexing="ij")

        def eval_ij(i, j):
            r = jnp.stack([rows_bd[i], rows_b[j]], axis=0)
            return word.coeff[i, j] * boson_twist.boson_twisted_expect(
                Delta_R, Gb, word.twist[i, j], r
            )

        return jnp.sum(jax.vmap(eval_ij)(ig.ravel(), jg.ravel()))

    if kind in ("boson_quartic_normal", "boson_density_density"):
        W = word.coeff
        dx, dp = jnp.split(Delta_R, 2)
        if is_coherent:
            a2 = 0.25 * (dx * dx + dp * dp)
            val = 0.5 * jnp.sum(W * jnp.outer(a2, a2))
            if kind == "boson_density_density":
                val = val + 0.5 * jnp.sum(jnp.diagonal(W) * a2)
            return val
        q_ij = bosons.quartic_normal_matrix(Delta_R, Gamma_b)
        val = 0.5 * jnp.sum(W * q_ij)
        if kind == "boson_density_density":
            n_vec = 0.25 * (
                jnp.diagonal(Gamma_b[:N, :N])
                + jnp.diagonal(Gamma_b[N:, N:])
                - 2.0
                + dx * dx
                + dp * dp
            )
            val = val + 0.5 * jnp.sum(jnp.diagonal(W) * n_vec)
        return val

    raise ValueError(f"Unsupported bosonic OperatorWord kind {kind!r}.")


def _contract_fermion_word(Gamma_f: Array, word) -> Array:
    """Contract a structured fermionic `OperatorWord` on a pure or thermal `FermionGaussian`."""
    kind = word.kind
    N = Gamma_f.shape[-1] // 2

    if kind == "fermion_hopping":
        M = word.coeff
        if word.twist is None:
            return jnp.sum(M * Gamma_f[N:, N:])
        cdtype = jnp.result_type(Gamma_f, M, word.twist, 1j)
        rows_c, rows_cd = fermion_twist.nambu_majorana_rows(N, dtype=cdtype)
        T = fermion_twist.fermion_twisted_2pt(
            Gamma_f, word.twist, rows_cd, rows_c, is_majorana=False
        )
        return jnp.sum(M * T)

    if kind == "fermion_hopping_twisted_matrix":
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        cdtype = jnp.result_type(Gamma_m, word.coeff, word.twist, 1j)
        rows_c, rows_cd = fermion_twist.nambu_majorana_rows(N, dtype=cdtype)
        idx = jnp.arange(N)
        ig, jg = jnp.meshgrid(idx, idx, indexing="ij")

        def eval_ij(i, j):
            r = jnp.stack([rows_cd[i], rows_c[j]], axis=0)
            return word.coeff[i, j] * fermion_twist.fermion_twisted_expect(
                Gamma_m, word.twist[i, j], r, is_majorana=True
            )

        return jnp.sum(jax.vmap(eval_ij)(ig.ravel(), jg.ravel()))

    if kind == "fermion_pairing":
        Delta = word.coeff
        if word.twist is None:
            return 0.5 * (
                jnp.sum(Delta * Gamma_f[N:, :N])
                + jnp.sum(jnp.conj(Delta) * Gamma_f[:N, N:].T)
            )
        cdtype = jnp.result_type(Gamma_f, Delta, word.twist, 1j)
        rows_all, _ = fermion_twist.nambu_majorana_rows(N, dtype=cdtype, doubled=True)
        T_all = fermion_twist.fermion_twisted_2pt(
            Gamma_f, word.twist, rows_all, rows_all, is_majorana=False
        )
        return 0.5 * (
            jnp.sum(Delta * T_all[N:, N:])
            + jnp.sum(jnp.conj(Delta) * T_all[:N, :N].T)
        )

    if kind == "fermion_nambu":
        h_f = word.coeff
        if word.twist is None:
            return 0.5 * (jnp.trace(h_f) - jnp.sum(h_f * Gamma_f.T))
        cdtype = jnp.result_type(Gamma_f, h_f, word.twist, 1j)
        rows_right, rows_left = fermion_twist.nambu_majorana_rows(
            N, dtype=cdtype, doubled=True
        )
        T = fermion_twist.fermion_twisted_2pt(
            Gamma_f, word.twist, rows_left, rows_right, is_majorana=False
        )
        return 0.5 * jnp.sum(h_f * T)

    if kind == "fermion_density_density":
        V = word.coeff
        offset = word.aux
        c_cd = Gamma_f[:N, :N]
        c_c = Gamma_f[:N, N:]
        cd_cd = Gamma_f[N:, :N]
        cd_c = Gamma_f[N:, N:]
        n_vec = jnp.diagonal(cd_c)
        q = n_vec if offset is None else (n_vec + offset)
        QQ = jnp.outer(q, q) + cd_c * c_cd - cd_cd * c_c
        return 0.5 * jnp.sum(V * QQ)

    if kind == "fermion_spin_exchange":
        J = jnp.asarray(word.coeff)
        support = None
        if word.sites is not None:
            support = jnp.asarray(word.sites, dtype=jnp.int32)
        elif not isinstance(word.coeff, jax.core.Tracer):
            J_np = jax.device_get(word.coeff)
            nz = (J_np != 0).any(axis=1) | (J_np != 0).any(axis=0)
            if not bool(nz.all()):
                support = jnp.asarray(nz.nonzero()[0], dtype=jnp.int32)
        return fermions.spin_exchange_wick(Gamma_f, J, active_sites=support)

    raise ValueError(f"Unsupported fermionic OperatorWord kind {kind!r}.")


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Coherent(PureState, ProjectedFlow):
    """Pure displacement-only bosonic Gaussian state with fixed identity covariance (no squeezing)."""

    sector = "boson"
    Delta_R: Array

    @property
    def Gamma_b(self):
        return jnp.eye(self.Delta_R.size, dtype=self.Delta_R.dtype)

    def entropy(self):
        return jnp.zeros((), self.Delta_R.dtype)

    def _project(self, grad, *, real_time):
        if real_time:
            x, p = jnp.split(grad.Delta_R, 2, axis=-1)
            return Coherent(2 * jnp.concatenate((p, -x), axis=-1))
        return Coherent(-2 * grad.Delta_R)

    def perturb(self, key, scale: float = 0.25):
        noise = jax.random.normal(key, self.Delta_R.shape, dtype=self.Delta_R.dtype) * scale
        return Coherent(self.Delta_R + noise)

    def contract_terms(self, word):
        return _contract_boson_word(self.Delta_R, None, word)

    def tangent_geometry(self) -> TangentGeometry:
        r"""Exact Kähler metric $g = I / 2$ and symplectic form $\omega = \sigma / 2$ in $(x, p)$ coordinates."""
        m = self.Delta_R.size
        dtype = self.Delta_R.dtype
        sigma = bosons.symplectic_matrix(m // 2, dtype=dtype)
        return TangentGeometry(g=0.5 * jnp.eye(m, dtype=dtype), omega=0.5 * sigma)

    def berry_connection(self) -> Array:
        r"""Berry connection $A_\mu = \mathrm{Im}\,\langle\psi|\partial_\mu\psi\rangle = (-p, x) / 4$.

        The phase is that of $D(\alpha)|0\rangle$ with $\alpha = (x + ip) / 2$, whose overlap with the vacuum is
        positive.
        """
        x, p = jnp.split(self.Delta_R, 2)
        return 0.25 * jnp.concatenate((-p, x))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosonGaussian(ProjectedFlow):
    r"""First moments $\Delta_R$ and centered covariance $\Gamma_b$ in blocked $(x, p)$ order."""

    sector = "boson"
    Delta_R: Array
    Gamma_b: Array

    @classmethod
    def vacuum(cls, N_b):
        return cls(jnp.zeros(2 * N_b), jnp.eye(2 * N_b))

    @classmethod
    def coherent(cls, alpha: Array):
        r"""Pure coherent state $|\alpha\rangle$ with displacement $\Delta_R = (2\mathrm{Re}\,\alpha, 2\mathrm{Im}\,\alpha)$ and $\Gamma_b = I$."""
        a = jnp.atleast_1d(jnp.asarray(alpha))
        Delta_R = jnp.concatenate([2.0 * a.real, 2.0 * a.imag])
        return cls(Delta_R, jnp.eye(2 * a.size, dtype=Delta_R.dtype))

    @classmethod
    def thermal(cls, Omega_b: Array, Delta_R: Array | None = None):
        r"""Gaussian thermal state with dimensionless generator $\tilde{R}^T \Omega_b \tilde{R} / 4$ (`NOTATION.md`)."""
        Gamma_b = bosons.thermal_covariance(Omega_b)
        if Delta_R is None:
            Delta_R = jnp.zeros(Gamma_b.shape[-1], dtype=Gamma_b.dtype)
        return cls(Delta_R, Gamma_b)

    @jax.jit
    def is_mixed_interior(self):
        return jnp.all(bosons.symplectic_eigenvalues(self.Gamma_b) > 1)

    @jax.jit
    def is_pure(self):
        G = self.Gamma_b
        sigma = bosons.symplectic_matrix(len(G) // 2, dtype=G.dtype)
        # Strong squeezing amplifies the roundoff of the product.
        roundoff = len(G) * jnp.finfo(G.dtype).eps * jnp.max(jnp.abs(G)) ** 2
        return jnp.allclose(G @ bosons.apply_sigma(G), sigma, atol=jnp.maximum(1.0e-6, roundoff))

    def position_kernel(self) -> PositionKernel:
        """Factor the normalized coordinate kernel for pure or mixed states."""
        return PositionKernel.from_moments(self.Delta_R, self.Gamma_b)

    def entropy(self):
        return bosons.entropy(self.Gamma_b)

    def _flow(self, H, T, *, real_time):
        if T is None and hasattr(H, "fields"):
            return self._velocity(*H.fields(self), real_time=real_time)
        return ProjectedFlow._flow(self, H, T, real_time=real_time)

    def _energy_and_velocity(self, H):
        if hasattr(H, "fields"):
            return self.expect(H), self.real_time_rhs(H)
        return ProjectedFlow._energy_and_velocity(self, H)

    def _project(self, grad, *, real_time):
        return self._velocity(*boson_fields(grad), real_time=real_time)

    def _velocity(self, h_Delta, h_b, *, real_time):
        if real_time:
            x, p = jnp.split(h_Delta, 2, axis=-1)
            return BosonGaussian(
                jnp.concatenate((p, -x), axis=-1), bosons.real_time_rhs(self.Gamma_b, h_b)
            )
        return BosonGaussian(
            -jnp.einsum("...ij,...j->...i", self.Gamma_b, h_Delta),
            bosons.imaginary_time_rhs(self.Gamma_b, h_b),
        )

    def retract(self):
        """Pure-only symplectic polar retraction (preserves thermal states unchanged)."""
        is_pure = jnp.all(bosons.purity_defect(self.Gamma_b) < 1.0e-3)
        G_new = jax.lax.cond(
            is_pure,
            bosons.retract_pure_covariance,
            lambda G: 0.5 * (G + G.mT),
            self.Gamma_b,
        )
        return BosonGaussian(self.Delta_R, G_new.astype(self.Gamma_b.dtype))

    def tangent_chart(self):
        r"""Pure Gaussian geodesics in the frame $S=\Gamma_b^{1/2}$.

        For symmetric $K$ with $K\sigma + \sigma K = 0$, the covariance
        $S \exp(K) S$ is positive and symplectic. Using $\exp(K)-I$ gives
        the original covariance exactly at the origin. The factor $\sqrt 2$
        equalizes the displacement and squeezing curvatures of an isotropic
        oscillator at the vacuum.
        """
        # Correct accumulated symplectic roundoff once per change of origin.
        base = bosons.retract_pure_siegel(self.Gamma_b)
        _, root = symmetric_function(jnp.sqrt, base)

        def point(v):
            A = 0.5 * (v.Gamma_b + v.Gamma_b.mT)
            K = (A - bosons.apply_sigma(bosons.apply_sigma(A), axis=-1)) / jnp.sqrt(2.0)
            _, change = symmetric_function(jnp.expm1, K)
            G = base + root @ change @ root
            dR = jnp.einsum("...ij,...j->...i", root, v.Delta_R)
            return BosonGaussian(self.Delta_R + dR, 0.5 * (G + G.mT))

        return point

    def energy_start(self):
        """Require a pure state, since `tangent_chart` keeps the symplectic spectrum."""
        return _require_pure(self)

    def interior_start(self):
        r"""Increase the variance by five percent if any mode is on the purity boundary."""
        G = self.Gamma_b
        boundary = jnp.min(bosons.symplectic_eigenvalues(G)) <= 1 + _interior_margin(G)
        return BosonGaussian(self.Delta_R, jnp.where(boundary, 1.05 * G, G))

    def thermal_residual(self, grad, T):
        r"""Test the displacement equation and the Gibbs covariance of the current energy field."""
        h, H = boson_fields(grad)
        # The field of E is that of E - TS plus T times that of S.
        _, H_entropy = boson_fields(jax.grad(BosonGaussian.entropy)(self))
        target = bosons.thermal_covariance(H / T + H_entropy)
        # An indefinite instantaneous field admits no Gibbs state. Keep descending.
        error = jnp.where(jnp.isfinite(target), self.Gamma_b - target, jnp.finfo(H.dtype).max)
        return BosonGaussian(h, error)

    def thermal_chart(self):
        r"""Logarithmic coordinates on the interior of the uncertainty cone.

        For $A>0$, set $\Gamma=(A+\sigma A^{-1}\sigma^T)/2$. The uncertainty
        inequality follows by factoring $\Gamma+i\sigma$ as a Gram matrix.
        In a Williamson frame $S$, the choice $A=S\exp(D)S^T$ gives variances
        $\cosh(D)$. Vary $A$ by a symmetric matrix exponential in its own
        frame. A roundoff margin keeps the entropy finite at very low $T$.
        """
        G = self.Gamma_b
        S, nu = metaplectic.williamson_decomposition(G)
        d = jnp.tile(nu, 2)
        scale = 1 + _interior_margin(G)
        w = jnp.exp(0.5 * jnp.arccosh(jnp.maximum(1.0, d / scale)))
        plus = S * w
        minus = bosons.apply_sigma(S / w, axis=-1)

        def point(v):
            K = (v.Gamma_b + v.Gamma_b.mT) / jnp.sqrt(2.0)
            _, (P, Q) = symmetric_function(lambda t: (jnp.expm1(t), jnp.expm1(-t)), K)
            cov = G + (0.5 * scale) * (plus @ P @ plus.mT + minus @ Q @ minus.mT)
            dR = S @ (jnp.sqrt(d) * v.Delta_R)
            return BosonGaussian(self.Delta_R + dR, 0.5 * (cov + cov.mT))

        return point

    def retract_step(self, tangent, step):
        """Pure-only symplectic geodesic step + linear displacement (preserves thermal states)."""
        dR_new = (self.Delta_R + step * tangent.Delta_R).astype(self.Delta_R.dtype)
        is_pure = jnp.all(bosons.purity_defect(self.Gamma_b) < 1.0e-5)

        def _pure_step(args):
            G, dG, h = args
            return bosons.symplectic_geodesic_retract(G, dG, h).astype(G.dtype)

        def _mixed_step(args):
            G, dG, h = args
            Gn = G + h * dG
            return (0.5 * (Gn + Gn.mT)).astype(G.dtype)

        G_new = jax.lax.cond(
            is_pure,
            _pure_step,
            _mixed_step,
            (self.Gamma_b, tangent.Gamma_b, jnp.asarray(step, dtype=self.Gamma_b.dtype)),
        )
        return BosonGaussian(dR_new, G_new)

    def riemannian_grad(self, euc_grad):
        """Natural-gradient Riemannian gradient on pure or thermal bosonic Gaussian covariances."""
        h_Delta, h_b = boson_fields(euc_grad)
        g_Delta = jnp.einsum("...ij,...j->...i", self.Gamma_b, h_Delta)
        g_Gamma = -bosons.imaginary_time_rhs(self.Gamma_b, h_b)
        return BosonGaussian(
            jnp.real(g_Delta).astype(self.Delta_R.dtype),
            jnp.real(g_Gamma).astype(self.Gamma_b.dtype),
        )

    @jax.jit
    def perturb(self, key, scale: float = 0.25):
        kr, kg = jax.random.split(key)
        dR = jax.random.normal(kr, self.Delta_R.shape, dtype=self.Delta_R.dtype) * scale
        raw_G = jax.random.normal(kg, self.Gamma_b.shape, dtype=self.Gamma_b.dtype) * scale
        dG = 0.5 * (raw_G + raw_G.mT)
        return self.retract_step(BosonGaussian(dR, dG), jnp.asarray(1.0, dtype=self.Gamma_b.dtype))

    def contract_terms(self, word):
        return _contract_boson_word(self.Delta_R, self.Gamma_b, word)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermionGaussian(ProjectedFlow):
    r"""Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$. Independent coordinates obey particle–hole symmetry."""

    sector = "fermion"
    Gamma_f: Array

    @classmethod
    def vacuum(cls, N_f: int, *, dtype=jnp.float64):
        r"""Fermion vacuum $|0\rangle$ with $\Gamma_f = \mathrm{diag}(I, 0)$."""
        return cls(fermions.normal_covariance(jnp.zeros((N_f, N_f), dtype=dtype)))

    @classmethod
    def from_density(cls, C: Array):
        r"""Number-conserving Gaussian state from one-body density matrix $C_{ij} = \langle c_i^\dagger c_j \rangle$."""
        return cls(fermions.normal_covariance(C))

    @property
    def real_majorana_block(self) -> Array:
        r"""Upper right Majorana block of a state with real Nambu covariance.

        For $\Gamma_f$ real, $\Gamma_m$ has off-diagonal blocks $R,-R^T$
        and vanishing diagonal blocks. Purity is equivalent to orthogonality
        of $R$. This representation includes spin mixing and pairing.
        """
        if jnp.iscomplexobj(self.Gamma_f):
            raise ValueError("This representation requires a real Nambu covariance.")
        n = self.Gamma_f.shape[-1] // 2
        return fermions.majorana_covariance(self.Gamma_f)[..., :n, n:]

    @classmethod
    def from_real_majorana_block(cls, block: Array):
        r"""Reconstruct the real Nambu covariance from $R=(\Gamma_m)_{12}$."""
        if block.ndim < 2 or block.shape[-1] != block.shape[-2] or jnp.iscomplexobj(block):
            raise ValueError("Expected a square real Majorana block.")
        eye = jnp.eye(block.shape[-1], dtype=block.dtype)
        C = eye/2 + (block + block.mT)/4
        F = (block - block.mT)/4
        return cls(jnp.block([[eye-C,F],[-F,C]]))

    @property
    def spin_block(self) -> Array:
        r"""Return the covariance in the $(c_\downarrow,c_\uparrow^\dagger)$ block.

        For states invariant under spin rotations about the $z$ axis, this
        determines the other block by particle–hole symmetry. For a state
        with transverse spin components the omitted blocks carry information.
        """
        G = self.Gamma_f
        if G.shape[-1] % 4:
            raise ValueError("Expected a spinful Nambu covariance.")
        V = G.shape[-1] // 4
        indices = jnp.concatenate([jnp.arange(V), 3 * V + jnp.arange(V)])
        return G[...,indices[:, None],indices]

    @classmethod
    def from_spin_block(cls, block: Array):
        r"""Complete a covariance commuting with the spin imbalance.

        The input is the covariance of $(c_\downarrow,c_\uparrow^\dagger)$
        with shape $(2V,2V)$. The orthogonal spin block is determined by
        the canonical anticommutation relations. Opposite-spin pairing and
        unequal populations are both allowed.
        """
        if block.ndim < 2 or block.shape[-2] != block.shape[-1] or block.shape[-1] % 2:
            raise ValueError("Expected an even-dimensional square spin block.")
        V = block.shape[-1] // 2
        a, b = block[..., :V,:V], block[..., :V,V:]
        c, d = block[..., V:,:V], block[..., V:,V:]
        eye = jnp.eye(V,dtype=block.dtype)
        z = jnp.zeros_like(a)
        return cls(jnp.block([
            [a,z,z,b],
            [z,eye-d.mT,-b.mT,z],
            [z,-c.mT,eye-a.mT,z],
            [c,z,z,d],
        ]))

    @classmethod
    def fermi_sea(cls, h1: Array, n_occ: int | Array):
        r"""Fill the lowest `n_occ` levels of a Hermitian one-body Hamiltonian.

        A scalar array permits different particle numbers in one compiled
        calculation. The covariance has the same shape for every rank.
        A gap at the cut suffices for differentiability, even if the
        occupied levels are degenerate. Splitting a degenerate eigenspace
        at the cut makes the occupied space nonunique.
        """
        # C_ij = ⟨c_i† c_j⟩ is the transpose of the occupied projector.
        return cls(fermions.normal_covariance(lowest_projector(h1, n_occ).mT))

    @classmethod
    def thermal(cls, Omega_f: Array):
        r"""Thermal Nambu state $\Gamma_f = (I + e^{-\Omega_f})^{-1}$ for dimensionless $\Omega_f$ (`NOTATION.md`)."""
        return cls(fermions.thermal_covariance(Omega_f))

    @classmethod
    def ground_state_bdg(cls, h_f: Array):
        r"""Pure BdG ground state for $H = \tfrac{1}{2} C^\dagger h_f C$ (projector onto the positive half of $h_f$)."""
        n = h_f.shape[-1] // 2
        _, U = jnp.linalg.eigh(0.5 * (h_f + h_f.conj().mT))
        U_pos = U[:, n:]
        return cls(U_pos @ U_pos.conj().mT)

    @property
    def n_modes(self) -> int:
        return int(self.Gamma_f.shape[-1] // 2)

    @property
    def density_matrix(self) -> Array:
        r"""One-body density matrix $C_{ij} = \langle c_i^\dagger c_j \rangle$ (lower-right Nambu block)."""
        n = self.n_modes
        return self.Gamma_f[..., n:, n:]

    @property
    def pairing_matrix(self) -> Array:
        r"""Anomalous pairing matrix $F_{ij} = \langle c_i c_j \rangle$ (upper-right Nambu block)."""
        n = self.n_modes
        return self.Gamma_f[..., :n, n:]

    def thouless_matrix(self) -> Array:
        r"""Return the skew matrix $Z$ of a pure state with nonzero vacuum overlap.

        In the chart $|Z\rangle\propto\exp(c^\dagger Z c^{\dagger T}/2)|0\rangle$,
        the upper blocks obey $\Gamma_{12}=-\Gamma_{11}Z$. The chart is
        singular when any natural orbital is fully occupied. Check the
        spectrum of $\Gamma_{11}$ before solving near that boundary.
        A covariance determines this ratio of amplitudes up to no further
        convention and contains no overall ket phase.
        """
        n = self.n_modes
        return -jnp.linalg.solve(self.Gamma_f[..., :n, :n], self.pairing_matrix)

    def rotate(self, U: Array):
        r"""Return the state in which $c_i$ has the correlations of $\sum_j U_{ij} c_j$ in this one.

        The unitary $U$ of the modes gives $\Gamma_f \mapsto (U \oplus U^*)\,\Gamma_f\,(U \oplus U^*)^\dagger$.
        A common rotation $u$ of the spins on $V$ sites is `jnp.kron(u, jnp.eye(V))`.
        """
        W = jax.scipy.linalg.block_diag(U, U.conj())
        return FermionGaussian(W @ self.Gamma_f @ W.conj().T)

    def number_variance(self, weights: Array | None = None) -> Array:
        r"""Return the variance of $\sum_i w_i n_i$. The default weights count all particles."""
        _, D = fermions.density_correlations(self.Gamma_f)
        w = jnp.ones(self.n_modes, D.dtype) if weights is None else jnp.asarray(weights, D.dtype)
        return w @ D @ w

    def evolution_state(self, H, *, real_time: bool):
        """Make the covariance complex if a real one cannot follow the evolution under `H`."""
        if not needs_complex(H, real_time=real_time):
            return self
        return FermionGaussian(self.Gamma_f.astype(jnp.result_type(self.Gamma_f, 1j), copy=False))

    @jax.jit
    def is_pure(self):
        G = self.Gamma_f
        return jnp.allclose(G @ G, G, atol=1.0e-6)

    @jax.jit
    def is_mixed_interior(self):
        p = jnp.linalg.eigvalsh(self.Gamma_f)
        return jnp.all((p > 0) & (p < 1))

    def entropy(self):
        return fermions.entropy(self.Gamma_f)

    def _project(self, grad, *, real_time):
        h_f = fermion_field(grad)
        rhs = fermions.real_time_rhs if real_time else fermions.imaginary_time_rhs
        return FermionGaussian(rhs(self.Gamma_f, h_f))

    def retract(self):
        """Pure-only spectral projector retraction (preserves thermal states unchanged)."""
        G = self.Gamma_f
        is_pure = jnp.max(jnp.abs(G @ G - G)) < 1.0e-3
        G_new = jax.lax.cond(
            is_pure,
            fermions.project_pure,
            fermions.symmetrize_nambu_covariance,
            G,
        )
        return FermionGaussian(G_new.astype(G.dtype))

    def tangent_chart(self):
        r"""Rotate the Nambu projector by a particle–hole even Bogoliubov generator.

        Conjugation preserves the spectrum, so the line search needs no
        purification of its trial points.
        """
        def point(v):
            G = fermions.apply_paired_cayley_generator(self.Gamma_f, v.Gamma_f, 1.0, polish=False)
            return FermionGaussian(G)

        return point

    def energy_start(self):
        """Require a pure state, since `tangent_chart` keeps the occupations."""
        return _require_pure(self)

    def interior_start(self):
        r"""Mix a state on the boundary with five percent of the infinite-temperature state."""
        G = self.Gamma_f
        boundary = jnp.min(jnp.linalg.eigvalsh(G)) <= _interior_margin(G)
        mixed = 0.95 * G + 0.025 * jnp.eye(G.shape[-1], dtype=G.dtype)
        return FermionGaussian(jnp.where(boundary, mixed, G))

    def thermal_residual(self, grad, T):
        r"""Test the self-consistent Gibbs equation even at near-zero occupation."""
        h_entropy = fermion_field(jax.grad(FermionGaussian.entropy)(self))
        return FermionGaussian(self.Gamma_f - fermions.thermal_covariance(fermion_field(grad) / T + h_entropy))

    def thermal_chart(self):
        r"""Use a particle–hole odd Hermitian angle with $p=(1+\sin\theta)/2$.

        In one mode $dp^2/[p(1-p)]=d\theta^2$. The angle thus resolves
        nearly empty and nearly full modes without the vanishing mobility
        of log-odds coordinates. Reserve a roundoff margin at both ends.
        """
        G = self.Gamma_f
        n = self.n_modes
        scale = 1 - 2 * _interior_margin(G)
        _, theta = symmetric_function(
            lambda p: jnp.arcsin(jnp.clip((2 * p - 1) / scale, -1, 1)), G
        )

        def point(v):
            d = v.Gamma_f
            K = 0.5 * (d - jnp.roll(d.conj(), (n, n), axis=(-2, -1)))
            _, cov = symmetric_function(lambda t: 0.5 * (1 + scale * jnp.sin(t)), theta + K)
            return FermionGaussian(fermions.symmetrize_nambu_covariance(cov))

        return point

    def retract_step(self, tangent, step):
        """Connected SO(2N) Cayley retraction for pure states; linear PH-symmetric step for thermal."""
        G = self.Gamma_f
        is_pure = jnp.max(jnp.abs(G @ G - G)) < 1.0e-5

        def _pure_step(args):
            G0, dG, h = args
            return fermions.paired_cayley_retract(G0, dG, h).astype(G0.dtype)

        def _mixed_step(args):
            G0, dG, h = args
            return fermions.symmetrize_nambu_covariance((G0 + h * dG).astype(G0.dtype))

        G_new = jax.lax.cond(
            is_pure,
            _pure_step,
            _mixed_step,
            (G, tangent.Gamma_f, jnp.asarray(step, dtype=G.real.dtype)),
        )
        return FermionGaussian(G_new)

    def riemannian_grad(self, euc_grad):
        """Riemannian gradient on the pure or thermal Nambu covariance manifold."""
        h_f = fermion_field(euc_grad)
        v_desc = fermions.imaginary_time_rhs(self.Gamma_f, h_f)
        return FermionGaussian((-v_desc).astype(self.Gamma_f.dtype))

    def perturb(self, key, scale: float = 0.25):
        """Apply a random particle–hole even Bogoliubov Cayley rotation preserving purity/spectrum."""
        G = self.Gamma_f
        U = fermions.small_unitary_rotation(
            G.shape[-1], key, G.dtype, scale, batch_shape=G.shape[:-2], particle_hole=True
        )
        G_rot = fermions.symmetrize_nambu_covariance((U @ G @ U.conj().mT).astype(G.dtype))
        # One McWeeny step removes the rounding errors of a pure state.
        square = G_rot @ G_rot
        polished = fermions.symmetrize_nambu_covariance(3.0 * square - 2.0 * (square @ G_rot))
        is_pure = jnp.max(jnp.abs(G @ G - G)) < 1.0e-5
        return FermionGaussian(jnp.where(is_pure, polished, G_rot).astype(G.dtype))

    def contract_terms(self, word):
        return _contract_fermion_word(self.Gamma_f, word)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosonKet(VariationalState):
    """Pure, fixed-frame real-time bosonic state paired with a global wavefunction phase.

    Tracks the accumulated phase during evolution without adding a variational
    parameter; the phase gauge and normalized complex amplitude are defined in
    `overlap.py`. Coherent trajectories evolve only the displacement and phase,
    whereas squeezed Gaussian trajectories also transport the covariance and
    the phase of its width.
    """

    state: Coherent | BosonGaussian
    phase: Array | float = 0.0
    sector = "boson"

    def is_pure(self):
        return self.state.is_pure()

    def retract(self):
        rdtype = self.state.Delta_R.dtype
        phase = jnp.broadcast_to(
            jnp.asarray(self.phase, dtype=rdtype), self.state.Delta_R.shape[:-1]
        )
        return BosonKet(self.state.retract(), phase)

    def retract_step(self, tangent, step):
        rdtype = self.state.Delta_R.dtype
        phase_cur = jnp.asarray(self.phase, dtype=rdtype)
        phase_new = (phase_cur + step * jnp.asarray(tangent.phase, dtype=rdtype)).astype(rdtype)
        return BosonKet(self.state.retract_step(tangent.state, step), phase_new)

    def riemannian_grad(self, euc_grad):
        rdtype = self.state.Delta_R.dtype
        return BosonKet(
            self.state.riemannian_grad(euc_grad.state),
            jnp.real(jnp.asarray(euc_grad.phase)).astype(rdtype),
        )

    def tangent_inner(self, u, v) -> Array:
        return self.state.tangent_inner(u.state, v.state) + jnp.real(
            jnp.sum(jnp.asarray(u.phase).conj() * jnp.asarray(v.phase))
        )

    def perturb(self, key, scale: float = 0.25, *, unitary: bool = False):
        if unitary:
            leaves, treedef = jax.tree.flatten(self)
            keys = jax.random.split(key, len(leaves))
            raw = [
                jax.random.normal(k, leaf.shape, dtype=leaf.dtype)
                for leaf, k in zip(leaves, keys, strict=True)
            ]
            tot_norm = jnp.sqrt(sum(jnp.sum(r * r) for r in raw))
            safe_norm = jnp.where(tot_norm > 0, tot_norm, jnp.ones_like(tot_norm))
            deltas = [r * (scale / safe_norm) for r in raw]
            tang = jax.tree.unflatten(treedef, deltas)
            if isinstance(self.state, BosonGaussian):
                dG = 0.5 * (tang.state.Gamma_b + tang.state.Gamma_b.mT)
                tang = BosonKet(BosonGaussian(tang.state.Delta_R, dG), tang.phase)
            return self.retract_step(tang, jnp.asarray(1.0, dtype=self.state.Delta_R.dtype))
        ks, kp = jax.random.split(key)
        rdtype = self.state.Delta_R.dtype
        phase_arr = jnp.asarray(self.phase, dtype=rdtype)
        dphase = jax.random.normal(kp, phase_arr.shape, dtype=rdtype) * scale
        return BosonKet(self.state.perturb(ks, scale=scale), phase_arr + dphase)

    def real_time_rhs(self, H):
        b = self.state
        energy, v = b._energy_and_velocity(H)
        if isinstance(b, Coherent):
            q, p = jnp.split(b.Delta_R, 2)
            dq, dp = jnp.split(v.Delta_R, 2)
            rate = (p @ dq - q @ dp) / 4 - energy
        else:
            rate = overlap.phase_rhs(b.Delta_R, b.Gamma_b, v.Delta_R, v.Gamma_b, energy)
        return BosonKet(v, rate)

    def overlap(self, ket):
        r"""Normalized complex overlap $\langle\mathrm{self}|\mathrm{ket}\rangle$ in the position-wavefunction gauge."""
        a, b = self.state, ket.state
        if isinstance(a, Coherent) and isinstance(b, Coherent):
            return overlap.coherent_amplitude(
                a.Delta_R, b.Delta_R, self.phase, ket.phase
            )
        return overlap.amplitude(
            a.Delta_R, a.Gamma_b, b.Delta_R, b.Gamma_b, self.phase, ket.phase
        )
