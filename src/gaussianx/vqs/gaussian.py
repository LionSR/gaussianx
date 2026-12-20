"""Single-sector Gaussian states and pure bosonic kets."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from .._state import VariationalState
from ..gaussian import boson_twist, bosons, fermion_twist, fermions, metaplectic, overlap
from ..gaussian.position import PositionKernel
from ..geometry import TangentGeometry
from ..geometry.tangent import symmetric_function
from ._base import _EnergyState, _gradient, boson_fields, fermion_field


def _interior_margin(G):
    """Allow for roundoff in the eigenvalues near a pure mode."""
    return 4 * G.shape[-1] * jnp.finfo(G.real.dtype).eps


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
            dx, dp = jnp.split(Delta_R, 2)
            alpha = 0.5 * (dx + 1j * dp)
            if is_coherent:
                return jnp.vdot(alpha, H @ alpha)
            Gxx, Gpp = Gamma_b[:N, :N], Gamma_b[N:, N:]
            Gxp, Gpx = Gamma_b[:N, N:], Gamma_b[N:, :N]
            rho = (
                0.25 * (Gxx + Gpp + 1j * (Gxp - Gpx))
                - 0.5 * jnp.eye(N, dtype=Gamma_b.dtype)
                + jnp.outer(jnp.conj(alpha), alpha)
            )
            return jnp.sum(H * rho)
        Gb = jnp.eye(2 * N, dtype=Delta_R.dtype) if is_coherent else Gamma_b
        cdtype = jnp.result_type(H, Delta_R, word.twist, 1j)
        I_N = jnp.eye(N, dtype=cdtype)
        rows_bd = jnp.concatenate([0.5 * I_N, -0.5j * I_N], axis=-1)
        rows_b = jnp.concatenate([0.5 * I_N, 0.5j * I_N], axis=-1)
        rows_Hb = jnp.asarray(H, dtype=cdtype) @ rows_b
        rows = jnp.stack([rows_bd, rows_Hb], axis=1)
        return jnp.sum(boson_twist.boson_twisted_expect(Delta_R, Gb, word.twist, rows))

    if kind == "boson_hopping_twisted_matrix":
        Gb = jnp.eye(2 * N, dtype=Delta_R.dtype) if is_coherent else Gamma_b
        cdtype = jnp.result_type(word.coeff, Delta_R, word.twist, 1j)
        I_N = jnp.eye(N, dtype=cdtype)
        rows_bd = jnp.concatenate([0.5 * I_N, -0.5j * I_N], axis=-1)
        rows_b = jnp.concatenate([0.5 * I_N, 0.5j * I_N], axis=-1)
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
        alpha = 0.5 * (dx + 1j * dp)
        Gxx, Gpp = Gamma_b[:N, :N], Gamma_b[N:, N:]
        Gxp, Gpx = Gamma_b[:N, N:], Gamma_b[N:, :N]
        rho = (
            0.25 * (Gxx + Gpp + 1j * (Gxp - Gpx))
            - 0.5 * jnp.eye(N, dtype=Gamma_b.dtype)
            + jnp.outer(jnp.conj(alpha), alpha)
        )
        kap = 0.25 * (Gxx - Gpp + 1j * (Gxp + Gpx)) + jnp.outer(alpha, alpha)
        n_vec = jnp.real(jnp.diagonal(rho))
        a2 = alpha.real**2 + alpha.imag**2
        abs2_rho = rho.real**2 + rho.imag**2
        abs2_kap = kap.real**2 + kap.imag**2
        q_ij = jnp.outer(n_vec, n_vec) + abs2_rho + abs2_kap - 2.0 * jnp.outer(a2, a2)
        val = 0.5 * jnp.sum(W * q_ij)
        if kind == "boson_density_density":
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
        I_N = jnp.eye(N, dtype=cdtype)
        rows_cd = jnp.concatenate([0.5 * I_N, -0.5j * I_N], axis=-1)
        rows_c = jnp.concatenate([0.5 * I_N, 0.5j * I_N], axis=-1)
        T = fermion_twist.fermion_twisted_2pt(
            Gamma_f, word.twist, rows_cd, rows_c, is_majorana=False
        )
        return jnp.sum(M * T)

    if kind == "fermion_hopping_twisted_matrix":
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        cdtype = jnp.result_type(Gamma_m, word.coeff, word.twist, 1j)
        I_N = jnp.eye(N, dtype=cdtype)
        rows_cd = jnp.concatenate([0.5 * I_N, -0.5j * I_N], axis=-1)
        rows_c = jnp.concatenate([0.5 * I_N, 0.5j * I_N], axis=-1)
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
        I_N = jnp.eye(N, dtype=cdtype)
        rows_c = jnp.concatenate([0.5 * I_N, 0.5j * I_N], axis=-1)
        rows_cd = jnp.concatenate([0.5 * I_N, -0.5j * I_N], axis=-1)
        rows_all = jnp.concatenate([rows_c, rows_cd], axis=0)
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
        I_N = jnp.eye(N, dtype=cdtype)
        rows_c = jnp.concatenate([0.5 * I_N, 0.5j * I_N], axis=-1)
        rows_cd = jnp.concatenate([0.5 * I_N, -0.5j * I_N], axis=-1)
        rows_left = jnp.concatenate([rows_cd, rows_c], axis=0)
        rows_right = jnp.concatenate([rows_c, rows_cd], axis=0)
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
        n_sites = J.shape[-1]
        if N != 2 * n_sites:
            raise ValueError(
                f"fermion_spin_exchange expects 2*N={2 * n_sites} spin-orbitals, got {N}."
            )
        J_sym = 0.5 * (J + J.T)
        support = None
        if word.sites is not None:
            support = jnp.asarray(word.sites, dtype=jnp.int32)
        elif not isinstance(word.coeff, jax.core.Tracer):
            J_np = jax.device_get(word.coeff)
            nz = (J_np != 0).any(axis=1) | (J_np != 0).any(axis=0)
            if not bool(nz.all()):
                support = jnp.asarray(nz.nonzero()[0], dtype=jnp.int32)
        if support is not None:
            m = support.shape[0]
            if m == 0:
                return jnp.zeros((), dtype=jnp.result_type(Gamma_f, J_sym))
            idx2 = jnp.concatenate([support, support + n_sites])
            J_eff = J_sym[support][:, support]
            c_cd = Gamma_f[:N, :N][idx2][:, idx2]
            c_c = Gamma_f[:N, N:][idx2][:, idx2]
            cd_cd = Gamma_f[N:, :N][idx2][:, idx2]
            cd_c = Gamma_f[N:, N:][idx2][:, idx2]
        else:
            m = n_sites
            J_eff = J_sym
            c_cd = Gamma_f[:N, :N]
            c_c = Gamma_f[:N, N:]
            cd_cd = Gamma_f[N:, :N]
            cd_c = Gamma_f[N:, N:]
        n_vec = jnp.diagonal(cd_c)
        V_zz = 0.25 * jnp.block([[J_eff, -J_eff], [-J_eff, J_eff]])
        QQ = jnp.outer(n_vec, n_vec) + cd_c * c_cd - cd_cd * c_c
        val_zz = 0.5 * jnp.sum(V_zz * QQ)
        val_diag = 0.25 * jnp.sum(
            jnp.diagonal(J_eff) * (n_vec[:m] + n_vec[m:])
        )
        ff_pair = cd_cd[m:, :m] * c_c[:m, m:]
        ff_spin = -jnp.outer(
            jnp.diagonal(cd_c[m:, :m]),
            jnp.diagonal(cd_c[:m, m:]),
        )
        ff_exch = cd_c[m:, m:] * cd_c[:m, :m].T
        val_ff = -0.5 * jnp.sum(J_eff * (ff_pair + ff_spin + ff_exch))
        return val_zz + val_diag + val_ff

    raise ValueError(f"Unsupported fermionic OperatorWord kind {kind!r}.")


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Coherent(_EnergyState):
    """Pure displacement-only bosonic Gaussian state with fixed identity covariance (no squeezing)."""

    sector = "boson"
    Delta_R: Array

    @property
    def Gamma_b(self):
        return jnp.eye(self.Delta_R.size, dtype=self.Delta_R.dtype)

    def is_pure(self):
        return True

    def entropy(self):
        return jnp.zeros((), self.Delta_R.dtype)

    def is_mixed_interior(self):
        return False

    def _energy_and_velocity(self, H):
        value, grad = jax.value_and_grad(H.energy)(self)
        x, p = jnp.split(grad.Delta_R, 2)
        return value, Coherent(2 * jnp.concatenate((p, -x)))

    def _project(self, grad, *, real_time):
        if real_time:
            x, p = jnp.split(grad.Delta_R, 2, axis=-1)
            return Coherent(2 * jnp.concatenate((p, -x), axis=-1))
        return Coherent(-2 * grad.Delta_R)

    def project_tangent(self, euc_grad, *, real_time: bool = False):
        return self._project(euc_grad, real_time=real_time)

    def perturb(self, key, scale: float = 0.25):
        noise = jax.random.normal(key, self.Delta_R.shape, dtype=self.Delta_R.dtype) * scale
        return Coherent(self.Delta_R + noise)

    def real_time_rhs(self, H):
        return self._energy_and_velocity(H)[1]

    def imaginary_time_rhs(self, H, T=None):
        return Coherent(-2 * jax.grad(H.energy)(self).Delta_R)

    def contract_terms(self, word):
        return _contract_boson_word(self.Delta_R, None, word)

    def tangent_geometry(self) -> TangentGeometry:
        r"""Exact Kähler metric $g = I / 2$ and symplectic form $\omega = \sigma / 2$ in $(x, p)$ coordinates."""
        m = self.Delta_R.size
        n = m // 2
        dtype = self.Delta_R.dtype
        eye_n = jnp.eye(n, dtype=dtype)
        z = jnp.zeros((n, n), dtype=dtype)
        sigma = jnp.block([[z, eye_n], [-eye_n, z]])
        return TangentGeometry(g=0.5 * jnp.eye(m, dtype=dtype), omega=0.5 * sigma)

    def berry_connection(self) -> Array:
        r"""Symmetric-gauge Berry connection $A_\mu = i\langle\psi|\partial_\mu\psi\rangle = (p, -x) / 4$."""
        x, p = jnp.split(self.Delta_R, 2)
        return 0.25 * jnp.concatenate((p, -x))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosonGaussian(_EnergyState):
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
        sigma = bosons._apply_sigma(jnp.eye(len(G), dtype=G.dtype))
        # Strong squeezing amplifies the roundoff of the product.
        roundoff = len(G) * jnp.finfo(G.dtype).eps * jnp.max(jnp.abs(G)) ** 2
        return jnp.allclose(G @ bosons._apply_sigma(G), sigma, atol=jnp.maximum(1.0e-6, roundoff))

    def position_kernel(self) -> PositionKernel:
        """Factor the normalized coordinate kernel for pure or mixed states."""
        return PositionKernel.from_moments(self.Delta_R, self.Gamma_b)

    def entropy(self):
        return bosons.entropy(self.Gamma_b)

    def _energy_fields(self, H, T):
        if T is None and hasattr(H, "fields"):
            return H.fields(self)

        return boson_fields(_gradient(self, H, T))

    def _project(self, grad, *, real_time):
        h_Delta, h_b = boson_fields(grad)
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
            K = (A - bosons._apply_sigma(bosons._apply_sigma(A), axis=-1)) / jnp.sqrt(2.0)
            _, change = symmetric_function(jnp.expm1, K)
            G = base + root @ change @ root
            dR = jnp.einsum("...ij,...j->...i", root, v.Delta_R)
            return BosonGaussian(self.Delta_R + dR, 0.5 * (G + G.mT))

        return point

    def interior_start(self):
        r"""Increase the variance by five percent if any mode is on the purity boundary."""
        G = self.Gamma_b
        boundary = jnp.min(bosons.symplectic_eigenvalues(G)) <= 1 + _interior_margin(G)
        return BosonGaussian(self.Delta_R, jnp.where(boundary, 1.05 * G, G))

    def thermal_residual(self, dE, T):
        r"""Test the displacement equation and the Gibbs covariance of the current energy field."""
        h, H = boson_fields(dE)
        target = bosons.thermal_covariance(H / T)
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
        minus = bosons._apply_sigma(S / w, axis=-1)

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

    def project_tangent(self, euc_grad, *, real_time: bool = False):
        return self._project(euc_grad, real_time=real_time)

    def perturb(self, key, scale: float = 0.25):
        kr, kg = jax.random.split(key)
        dR = jax.random.normal(kr, self.Delta_R.shape, dtype=self.Delta_R.dtype) * scale
        raw_G = jax.random.normal(kg, self.Gamma_b.shape, dtype=self.Gamma_b.dtype) * scale
        dG = 0.5 * (raw_G + raw_G.mT)
        return self.retract_step(BosonGaussian(dR, dG), jnp.asarray(1.0, dtype=self.Gamma_b.dtype))

    def real_time_rhs(self, H):
        h_Delta, h_b = self._energy_fields(H, None)
        x, p = jnp.split(h_Delta, 2)
        return BosonGaussian(
            jnp.concatenate((p, -x)), bosons.real_time_rhs(self.Gamma_b, h_b)
        )

    def imaginary_time_rhs(self, H, T=None):
        h_Delta, Omega_MF = self._energy_fields(H, T)
        return BosonGaussian(
            -self.Gamma_b @ h_Delta, bosons.imaginary_time_rhs(self.Gamma_b, Omega_MF)
        )

    def contract_terms(self, word):
        return _contract_boson_word(self.Delta_R, self.Gamma_b, word)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermionGaussian(_EnergyState):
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
        A degeneracy at the Fermi level makes the occupied space nonunique.
        """
        _, U = jnp.linalg.eigh(0.5 * (h1 + h1.conj().mT))
        # C_ij = ⟨c_i† c_j⟩ = ∑_{k < n_occ} U_{ik}* U_{jk}
        if isinstance(n_occ, int):
            occ = U[:, :n_occ]
            C = occ.conj() @ occ.T
        else:
            occupied = jnp.arange(h1.shape[-1]) < n_occ
            C = (U.conj() * occupied) @ U.T
        if not jnp.iscomplexobj(h1):
            C = C.real
        return cls(fermions.normal_covariance(C))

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

    def evolution_state(self, H, *, real_time: bool):
        # A real initial covariance stays real for real imaginary-time
        # generators. Real time (or a complex generator / frame) needs complex AD.
        if jnp.iscomplexobj(self.Gamma_f) or (
            not real_time
            and not getattr(H, "complex_frame", False)
            and not any(jnp.iscomplexobj(x) for x in jax.tree.leaves(H))
        ):
            return self
        return FermionGaussian(self.Gamma_f.astype(jnp.result_type(self.Gamma_f, 1j)))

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

    @staticmethod
    def _sym_ph(G: Array) -> Array:
        n = G.shape[-1] // 2
        eye = jnp.eye(2 * n, dtype=G.dtype)
        Gs = 0.5 * (G + G.conj().mT)
        Gs = 0.5 * (Gs + (eye - jnp.roll(Gs.conj(), (n, n), axis=(-2, -1))))
        return Gs.real if not jnp.iscomplexobj(G) else Gs

    def retract(self):
        """Pure-only spectral projector retraction (preserves thermal states unchanged)."""
        G = self.Gamma_f
        is_pure = jnp.max(jnp.abs(G @ G - G)) < 1.0e-3
        G_new = jax.lax.cond(
            is_pure,
            fermions.project_pure,
            self._sym_ph,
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

    def interior_start(self):
        r"""Mix a state on the boundary with five percent of the infinite-temperature state."""
        G = self.Gamma_f
        boundary = jnp.min(jnp.linalg.eigvalsh(G)) <= _interior_margin(G)
        mixed = 0.95 * G + 0.025 * jnp.eye(G.shape[-1], dtype=G.dtype)
        return FermionGaussian(jnp.where(boundary, mixed, G))

    def thermal_residual(self, dE, T):
        r"""Test the self-consistent Gibbs equation even at near-zero occupation."""
        return self.Gamma_f - fermions.thermal_covariance(fermion_field(dE) / T)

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
            return FermionGaussian(self._sym_ph(cov))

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
            return self._sym_ph((G0 + h * dG).astype(G0.dtype))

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

    def project_tangent(self, euc_grad, *, real_time: bool = False):
        return self._project(euc_grad, real_time=real_time)

    def perturb(self, key, scale: float = 0.25):
        """Apply a random particle–hole even Bogoliubov Cayley rotation preserving purity/spectrum."""
        G = self.Gamma_f
        n2 = G.shape[-1]
        n = n2 // 2
        rdtype = G.real.dtype
        if jnp.iscomplexobj(G):
            kr, ki = jax.random.split(key)
            raw = (
                jax.random.normal(kr, G.shape, dtype=rdtype)
                + 1j * jax.random.normal(ki, G.shape, dtype=rdtype)
            ).astype(G.dtype)
        else:
            raw = jax.random.normal(key, G.shape, dtype=rdtype)
        Om = 0.5 * (raw - raw.conj().mT)
        Om = 0.5 * (Om + jnp.roll(Om.conj(), (n, n), axis=(-2, -1)))
        norm_o = jnp.linalg.norm(Om, axis=(-2, -1), keepdims=True)
        safe = jnp.where(norm_o > 0, norm_o, jnp.ones_like(norm_o))
        Om = jnp.where(norm_o > 0, (jnp.asarray(scale, dtype=rdtype) / safe) * Om, Om)
        U = fermions.cayley_unitary(Om, jnp.asarray(1.0, dtype=rdtype))
        G_rot = self._sym_ph((U @ G @ U.conj().mT).astype(G.dtype))
        is_pure = jnp.max(jnp.abs(G @ G - G)) < 1.0e-5
        G_out = jax.lax.cond(
            is_pure,
            lambda x: fermions.apply_paired_cayley_generator(G, Om, jnp.asarray(1.0, dtype=rdtype)),
            lambda x: x,
            G_rot,
        )
        return FermionGaussian(G_out.astype(G.dtype))

    def real_time_rhs(self, H):
        state = self.evolution_state(H, real_time=True)
        return FermionGaussian(
            fermions.real_time_rhs(
                state.Gamma_f, fermion_field(_gradient(state, H, None))
            )
        )

    def imaginary_time_rhs(self, H, T=None):
        state = self.evolution_state(H, real_time=False)
        return FermionGaussian(
            fermions.imaginary_time_rhs(
                state.Gamma_f, fermion_field(_gradient(state, H, T))
            )
        )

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
        if isinstance(b, Coherent):
            value, v = b._energy_and_velocity(H)
            q, p = jnp.split(b.Delta_R, 2)
            dq, dp = jnp.split(v.Delta_R, 2)
            rate = (p @ dq - q @ dp) / 4 - value
            return BosonKet(v, rate)
        v = b.real_time_rhs(H)
        rate = overlap.phase_rhs(
            b.Delta_R, b.Gamma_b, v.Delta_R, v.Gamma_b, b.expect(H)
        )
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
