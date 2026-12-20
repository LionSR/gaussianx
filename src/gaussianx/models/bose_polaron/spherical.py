r"""Spherical-wave Lee–Low–Pines Bose polaron, Efimov trimers, and vacuum clusters (`2108.03175`).

Implements continuum radial momentum quadrature grids (`SphericalMomentumGrid`), the
spherical-wave Bogoliubov + quartic LLP recoil Hamiltonian (`SphericalBosePolaron`),
exact three-body Efimov trimer thresholds and binding energies, fixed-$\langle N \rangle$
vacuum Efimov cluster solvers, and hybrid Faddeev–Sylvester / Red–Black Bogoliubov
finite-density Bose polaron solvers for:

- Christianen, Cirac & Schmidt, *From Efimov physics to the Bose polaron using Gaussian states*,
  *Phys. Rev. A* **105**, 053302 (2022), [`arXiv:2108.03175`](https://arxiv.org/abs/2108.03175).

Use `with jax.enable_x64():` for continuum radial quadratures and high-precision thresholds.
"""

from dataclasses import dataclass, field
from functools import lru_cache
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import cho_solve, lu_factor, lu_solve

from ... import minimizers, solvers
from ..._compat import replace
from ...quadrature import QuadratureGrid


# ---------------------------------------------------------------------------
# Radial momentum quadrature grids on [0, Lambda]
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class SphericalMomentumGrid:
    r"""Radial momentum quadrature $(k_i, w_i)$ on $[0, \Lambda]$ with discrete modes $b_{i,\ell m} = \sqrt{w_i}\, b_{k_i,\ell m}$."""

    k: Array  # (Nk,) radial momenta in (0, cutoff)
    w: Array  # (Nk,) positive quadrature weights summing to `cutoff`
    cutoff: float = field(metadata={"static": True})

    @property
    def size(self) -> int:
        return int(self.k.shape[0])

    @classmethod
    def _from_quadrature(cls, grid: QuadratureGrid, cutoff: float) -> "SphericalMomentumGrid":
        return cls(
            k=jnp.asarray(grid.nodes, dtype=jnp.float64),
            w=jnp.asarray(grid.weights, dtype=jnp.float64),
            cutoff=float(cutoff),
        )

    @classmethod
    def gauss_legendre(cls, n_k: int, cutoff: float = 1.0) -> "SphericalMomentumGrid":
        r"""Single-panel Gauss–Legendre quadrature on $[0, \Lambda]$ (`cutoff`)."""
        return cls._from_quadrature(QuadratureGrid.gauss_legendre(int(n_k), 0.0, float(cutoff)), cutoff)

    @classmethod
    def piecewise_gauss_legendre(
        cls,
        cutoff: float = 1.0,
        breakpoints: tuple[float, ...] | list[float] | None = None,
        n_per_segment: int = 6,
    ) -> "SphericalMomentumGrid":
        r"""Composite Gauss–Legendre grid on logarithmically graded segments of $[0, \Lambda]$."""
        if breakpoints is None:
            breakpoints = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0)
        scaled_bp = [float(frac) * float(cutoff) for frac in breakpoints]
        counts = [int(n_per_segment)] * (len(scaled_bp) - 1)
        return cls._from_quadrature(QuadratureGrid.composite_gauss_legendre(scaled_bp, counts), cutoff)

    @classmethod
    def log_mapped(cls, n_k: int, cutoff: float = 1.0, k_min: float = 1e-4) -> "SphericalMomentumGrid":
        r"""Smooth exponential-mapped Gauss–Legendre grid $k(t) = \Lambda (e^{\alpha t} - 1) / (e^\alpha - 1)$."""
        return cls._from_quadrature(
            QuadratureGrid.log_gauss_legendre(int(n_k), 0.0, float(cutoff), shift=-float(k_min)), cutoff
        )


def _recoil_coeffs(l_max: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Return `(mult, ls, c_up, c_dn)` angular-momentum weights for $\ell = 0, \dots, \ell_{\max}$."""
    mult = 2.0 * np.arange(l_max + 1, dtype=np.float64) + 1.0
    ls = np.arange(1, l_max + 1, dtype=np.float64)
    return mult, ls, ls / (2.0 * ls - 1.0), ls / (2.0 * ls + 1.0)


# ---------------------------------------------------------------------------
# Model A: Spherical-wave Bogoliubov LLP Bose Polaron (2108.03175)
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class SphericalBosePolaron:
    r"""Spherical-wave Bogoliubov + quartic Lee–Low–Pines Bose polaron Hamiltonian (`2108.03175`).

    Operates on spherically symmetric real Gaussian states `(phi, G, F)` with
    `phi` of shape `(Nk,)` and symmetric `(G, F)` of shape `(l_max + 1, Nk, Nk)`.
    All expectations and analytic fields are implemented in JAX and match `jax.grad`.
    """

    grid: SphericalMomentumGrid
    M: Array
    m: Array
    a: Array
    n0: Array
    a_B: Array
    l_max: int = field(metadata={"static": True})

    @classmethod
    def create(
        cls,
        M_over_m: float,
        a: float,
        n0: float = 0.0,
        a_B: float = 0.0,
        grid: SphericalMomentumGrid | None = None,
        *,
        l_max: int = 6,
        m: float = 1.0,
    ) -> "SphericalBosePolaron":
        if grid is None:
            grid = SphericalMomentumGrid.piecewise_gauss_legendre()
        return cls(
            grid=grid,
            M=jnp.asarray(float(M_over_m) * float(m), dtype=jnp.float64),
            m=jnp.asarray(float(m), dtype=jnp.float64),
            a=jnp.asarray(float(a), dtype=jnp.float64),
            n0=jnp.asarray(float(n0), dtype=jnp.float64),
            a_B=jnp.asarray(float(a_B), dtype=jnp.float64),
            l_max=int(l_max),
        )

    def with_params(
        self,
        *,
        M_over_m: float | Array | None = None,
        a: float | Array | None = None,
        n0: float | Array | None = None,
        a_B: float | Array | None = None,
        m: float | Array | None = None,
    ) -> "SphericalBosePolaron":
        r"""Return a new `SphericalBosePolaron` reusing the precomputed radial momentum grid."""
        m_val = self.m if m is None else jnp.asarray(m, dtype=jnp.float64)
        if M_over_m is not None:
            M_val = jnp.asarray(M_over_m, dtype=jnp.float64) * m_val
        elif m is not None:
            M_val = (self.M / self.m) * m_val
        else:
            M_val = self.M
        return replace(
            self,
            M=M_val,
            m=m_val,
            a=self.a if a is None else jnp.asarray(a, dtype=jnp.float64),
            n0=self.n0 if n0 is None else jnp.asarray(n0, dtype=jnp.float64),
            a_B=self.a_B if a_B is None else jnp.asarray(a_B, dtype=jnp.float64),
        )

    @property
    def mu_r(self) -> Array:
        return (self.m * self.M) / (self.m + self.M)

    @property
    def g_B(self) -> Array:
        return 4.0 * jnp.pi * self.a_B / self.m

    @property
    def g(self) -> Array:
        """Lippmann–Schwinger renormalized bare contact coupling (2108.03175 Eq. (3))."""
        return 1.0 / (self.mu_r / (2.0 * jnp.pi * self.a) - self.mu_r * self.grid.cutoff / (jnp.pi**2))

    @property
    def omega_k(self) -> Array:
        r"""Bogoliubov dispersion $\omega_k = \sqrt{k^4/(4 m^2) + g_B n_0 k^2 / m}$."""
        k = self.grid.k
        return jnp.sqrt(k**4 / (4.0 * self.m**2) + self.g_B * self.n0 * k**2 / self.m)

    @property
    def W_k(self) -> Array:
        r"""Bogoliubov coherence factor $W_k = k / \sqrt{2 m \omega_k}$ (IR-guarded at $n_0 = 0$)."""
        two_m_om = jnp.maximum(2.0 * self.m * self.omega_k, 1e-300)
        return self.grid.k / jnp.sqrt(two_m_om)

    @property
    def eps_1b(self) -> Array:
        r"""Normal-ordered single-quasiparticle energy $\omega_k + k^2 / (2 M)$."""
        return self.omega_k + self.grid.k**2 / (2.0 * self.M)

    def _uv_vectors(self) -> tuple[Array, Array]:
        r"""Return $u_i = \sqrt{w_i}\, k_i W_{k_i}$ and $v_i = \sqrt{w_i}\, k_i / W_{k_i}$ without $0/0$."""
        k, sw = self.grid.k, jnp.sqrt(self.grid.w)
        two_m_om = jnp.maximum(2.0 * self.m * self.omega_k, 1e-300)
        return sw * (k * k / jnp.sqrt(two_m_om)), sw * jnp.sqrt(two_m_om)

    @property
    def f_vec(self) -> Array:
        r"""Linear Fröhlich coupling vector in $\ell = 0$: $\sum_i f_i (b_i^\dagger + b_i)$."""
        u, _ = self._uv_vectors()
        return (self.g * jnp.sqrt(self.n0) / (jnp.pi * jnp.sqrt(2.0))) * u

    @property
    def V1(self) -> Array:
        r"""Normal $\ell = 0$ quadratic interaction matrix $V^{(1)}_{ij}$."""
        u, v = self._uv_vectors()
        return (0.5 * self.g / (2.0 * jnp.pi**2)) * (jnp.outer(u, u) + jnp.outer(v, v))

    @property
    def V2(self) -> Array:
        r"""Anomalous $\ell = 0$ quadratic interaction matrix $V^{(2)}_{ij}$."""
        u, v = self._uv_vectors()
        return (0.5 * self.g / (2.0 * jnp.pi**2)) * (jnp.outer(u, u) - jnp.outer(v, v))

    def fundamental_lower_bound(self) -> Array:
        r"""Fundamental variational-independent cluster bound $a_{c,\mathrm{lim}} = -\pi M / (2 m \Lambda)$ (`2108.03175` Eq. 24)."""
        return -(jnp.pi * self.M) / (2.0 * self.m * self.grid.cutoff)

    def energy_components(self, phi: Array, G: Array, F: Array) -> dict[str, Array]:
        r"""Decompose exact Gaussian expectation $\langle H \rangle$ into physical energy terms."""
        k = self.grid.k
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        V1, V2, om = self.V1, self.V2, self.omega_k
        phi2, diag_G = phi * phi, jnp.diagonal(G, axis1=1, axis2=2)
        E_0 = self.g * self.n0
        E_lin = 2.0 * jnp.dot(self.f_vec, phi)
        E_kin_bos = jnp.sum(om * phi2) + jnp.sum(mult[:, None] * om[None, :] * diag_G)
        k2_2M = k * k / (2.0 * self.M)
        E_imp_1b = jnp.sum(k2_2M * phi2) + jnp.sum(mult[:, None] * k2_2M[None, :] * diag_G)

        po = jnp.outer(phi, phi)
        E_int = jnp.sum(V1 * (po + G[0])) + jnp.sum(V2 * (po + F[0]))
        G_tilde, F_tilde = G.at[0].add(po), F.at[0].add(po)
        ls = jnp.arange(self.l_max, dtype=jnp.float64) + 1.0
        E_qllp = (1.0 / self.M) * jnp.sum(
            ls[:, None, None] * jnp.outer(k, k)[None, :, :] * (G_tilde[:-1] * G[1:] - F_tilde[:-1] * F[1:])
        )
        E_kin_imp = E_imp_1b + E_qllp
        return {
            "E_total": E_0 + E_lin + E_kin_bos + E_kin_imp + E_int,
            "E_0": E_0,
            "E_lin": E_lin,
            "E_kin_bos": E_kin_bos,
            "E_kin_imp": E_kin_imp,
            "E_qllp": E_qllp,
            "E_int": E_int,
        }

    def energy(self, phi: Array, G: Array, F: Array) -> Array:
        r"""Exact spherical-wave Bogoliubov + LLP recoil Gaussian energy $\langle \mathrm{GS} | H | \mathrm{GS} \rangle$."""
        return self.energy_components(phi, G, F)["E_total"]

    def fields(self, phi: Array, G: Array, F: Array) -> tuple[Array, Array, Array]:
        r"""Exact analytic fields `(eta, E_mat, D_mat)` matching `jax.grad(energy)` (`2108.03175` App. C)."""
        k, Nk = self.grid.k, self.grid.size
        kk_M = jnp.outer(k, k) / self.M
        eps_1b, V1, V2 = self.eps_1b, self.V1, self.V2

        eta = self.f_vec + eps_1b * phi + (V1 + V2) @ phi
        if self.l_max >= 1:
            eta = eta + (1.0 / self.M) * k * ((G[1] - F[1]) @ (k * phi))

        po = jnp.outer(phi, phi)
        G_tilde, F_tilde = G.at[0].add(po), F.at[0].add(po)
        E_mat = jnp.broadcast_to(jnp.diag(eps_1b), (self.l_max + 1, Nk, Nk)).at[0].add(V1)
        D_mat = jnp.zeros((self.l_max + 1, Nk, Nk), dtype=jnp.float64).at[0].add(V2)

        if self.l_max >= 1:
            ls = jnp.arange(1, self.l_max + 1, dtype=jnp.float64)
            c_up = (ls / (2.0 * ls - 1.0))[:, None, None] * kk_M[None, :, :]
            c_dn = (ls / (2.0 * ls + 1.0))[:, None, None] * kk_M[None, :, :]
            E_mat = E_mat.at[:-1].add(c_up * G[1:]).at[1:].add(c_dn * G_tilde[:-1])
            D_mat = D_mat.at[:-1].add(-c_up * F[1:]).at[1:].add(-c_dn * F_tilde[:-1])

        return eta, E_mat, D_mat

    def mean_field_benchmark(self) -> dict[str, Array]:
        """Exact coherent-state mean-field polaron benchmark (2108.03175 Eq. (27) & App. A)."""
        u, _ = self._uv_vectors()
        eps_1b, g_val = self.eps_1b, self.g
        I0 = jnp.sum((u * u) / eps_1b)
        denom = 1.0 + (g_val / (2.0 * jnp.pi**2)) * I0
        phi_MF = -(g_val * jnp.sqrt(self.n0) / (jnp.pi * jnp.sqrt(2.0)) / denom) * (u / eps_1b)
        N_MF = jnp.sum(phi_MF * phi_MF)
        return {
            "E_MF": g_val * self.n0 / denom,
            "a0_inv": (2.0 * self.grid.cutoff) / jnp.pi - I0 / (jnp.pi * self.mu_r),
            "phi_MF": phi_MF,
            "N_MF": N_MF,
            "Z_MF": jnp.exp(-N_MF),
        }

    def mean_field_energy(self) -> Array:
        r"""Coherent-state mean-field energy $E_{\mathrm{MF}} = 2\pi n_0 / \big(\mu_r (a^{-1} - a_0^{-1})\big)$."""
        return self.mean_field_benchmark()["E_MF"]

    def excitation_number(self, phi: Array, G: Array) -> Array:
        r"""Total number of Bogoliubov excitations $\langle N_{\mathrm{ex}}\rangle = \|\phi\|^2 + \sum_\ell (2\ell + 1)\mathrm{Tr}[G^{(\ell)}]$."""
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        return jnp.sum(phi * phi) + jnp.sum(mult * jnp.trace(G, axis1=1, axis2=2))

    def cluster_radius(self, phi: Array, G: Array) -> Array:
        r"""Spatial extent $R = \sqrt{\langle N \rangle / \langle \int \mathrm{d}k\, k^2 b^\dagger b \rangle}$ (`2108.03175` Eq. 25)."""
        k2 = self.grid.k**2
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        k2_avg = jnp.sum(k2 * phi * phi) + jnp.sum(
            mult[:, None] * k2[None, :] * jnp.diagonal(G, axis1=1, axis2=2)
        )
        return jnp.sqrt(self.excitation_number(phi, G) / jnp.maximum(k2_avg, 1e-300))

    def quasiparticle_residue(self, phi: Array, G: Array, F: Array) -> Array:
        r"""Exact Gaussian-state quasiparticle residue $Z = |\langle \mathrm{BEC} | \mathrm{GS} \rangle|^2$ (`2108.03175` Eq. 26)."""
        eye = jnp.eye(phi.shape[0], dtype=jnp.float64)
        Gxx, Gpp = self.GF_to_quadrature(G, F)
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        _, ld_x = jnp.linalg.slogdet(0.5 * (Gxx + eye[None, :, :]))
        _, ld_p = jnp.linalg.slogdet(0.5 * (Gpp + eye[None, :, :]))
        logZ = -2.0 * jnp.dot(phi, jnp.linalg.solve(Gxx[0] + eye, phi)) - 0.5 * jnp.sum(mult * (ld_x + ld_p))
        return jnp.exp(logZ)

    @staticmethod
    def residue_from_xi(phi: Array, xi: Array) -> Array:
        r"""Condition-number-free residue $Z = \exp\!\big(-\phi^{\mathsf{T}}(I - \xi_0)\phi\big) \prod_\ell \det(I - \xi_\ell^2)^{(2\ell + 1)/2}$."""
        eye = jnp.eye(phi.shape[0], dtype=jnp.float64)
        mult = 2.0 * jnp.arange(xi.shape[0], dtype=jnp.float64) + 1.0
        _, ld = jnp.linalg.slogdet(eye[None, :, :] - jnp.matmul(xi, xi))
        return jnp.exp(jnp.maximum(-jnp.dot(phi, (eye - xi[0]) @ phi) + 0.5 * jnp.sum(mult * ld), -700.0))

    def quasiparticle_residue_from_xi(self, phi: Array, xi: Array) -> Array:
        r"""Condition-number-free residue $Z = \exp\!\big(-\phi^{\mathsf{T}}(I - \xi_0)\phi\big) \prod_\ell \det(I - \xi_\ell^2)^{(2\ell + 1)/2}$."""
        return self.residue_from_xi(phi, xi)

    @staticmethod
    def xi_to_GFX(xi: Array) -> tuple[Array, Array, Array, Array]:
        r"""Convert pure real squeezing tensor $\xi$ ($\|\xi\|_2 < 1$) to `(G, F, X, ok)` via batched Cholesky."""
        eye = jnp.eye(xi.shape[-1], dtype=jnp.float64)
        M = eye[None, :, :] - jnp.matmul(xi, xi)
        M = 0.5 * (M + jnp.swapaxes(M, -1, -2))
        L = jnp.linalg.cholesky(M)
        ok = jnp.all(jnp.isfinite(L))
        X = cho_solve((jnp.where(ok, L, eye[None, :, :]), True), jnp.broadcast_to(eye, M.shape))
        X = jnp.where(ok, 0.5 * (X + jnp.swapaxes(X, -1, -2)), jnp.nan)
        F = jnp.matmul(X, xi)
        return X - eye[None, :, :], 0.5 * (F + jnp.swapaxes(F, -1, -2)), X, ok

    @staticmethod
    def xi_to_GF(xi: Array) -> tuple[Array, Array]:
        r"""Convert pure real squeezing matrix $\xi$ ($\|\xi\|_2 < 1$) to exact $(G, F)$ without purity drift."""
        G, F, _, _ = SphericalBosePolaron.xi_to_GFX(xi)
        return G, F

    @staticmethod
    def GF_to_quadrature(G: Array, F: Array) -> tuple[Array, Array]:
        r"""Convert $(G^{(\ell)}, F^{(\ell)})$ to gaussianx real quadrature covariance blocks $(\Gamma_{xx}^{(\ell)}, \Gamma_{pp}^{(\ell)})$."""
        eye = jnp.eye(G.shape[-1], dtype=jnp.float64)[None, :, :]
        return eye + 2.0 * G + 2.0 * F, eye + 2.0 * G - 2.0 * F


# ---------------------------------------------------------------------------
# Exact 3-body Efimov trimer threshold & spectrum (2108.03175 Eq. (11), Table I)
# ---------------------------------------------------------------------------


def _faddeev_G00(
    k: Array | np.ndarray,
    mu_r: float | Array,
    M: float | Array,
    E: float | Array = 0.0,
    l_max: int | None = None,
) -> Array:
    r"""Return `(0, 0)` block of the 2-boson $L = 0$ free + LLP recoil Green's function $(T_{ij} - E)^{-1}$."""
    k_j = jnp.asarray(k, dtype=jnp.float64)
    d = (k_j[:, None] ** 2 + k_j[None, :] ** 2) / (2.0 * mu_r) - E
    b = (k_j[:, None] * k_j[None, :]) / M
    if l_max is None:
        return (1.0 / (2.0 * b)) * jnp.log((d + b) / (d - b))
    denom = d
    for l in range(int(l_max) - 1, -1, -1):
        c_l = (l + 1.0) / math.sqrt((2 * l + 1.0) * (2 * l + 3.0))
        denom = d - (b * c_l) ** 2 / denom
    return 1.0 / denom


def _stm_kernel(k: Array, w: Array, mu_r: Array, M: Array, E: float | Array = 0.0, l_max: int | None = None) -> Array:
    r"""Build symmetric $L = 0$ STM/Faddeev kernel matrix at energy `E`."""
    u = jnp.sqrt(w) * k
    G00 = _faddeev_G00(k, mu_r, M, E=E, l_max=l_max)
    K = (
        jnp.diag(jnp.sum((u[None, :] ** 2) * G00, axis=1) / (2.0 * jnp.pi**2))
        + (jnp.outer(u, u) * G00) / (2.0 * jnp.pi**2)
    )
    return 0.5 * (K + K.T)


@lru_cache(maxsize=16)
def _efimov_kernels(l_max: int | None):
    def _lam_max(E_val, k, w, mu_r, M):
        return jnp.linalg.eigvalsh(_stm_kernel(k, w, mu_r, M, E=E_val, l_max=l_max))[-1]

    @jax.jit
    def threshold(k, w, mu_r, M):
        evals, evecs = jnp.linalg.eigh(_stm_kernel(k, w, mu_r, M, E=0.0, l_max=l_max))
        return evals[-1], evecs[:, -1]

    def _res(e, k_, w_, mu_r_, M_, tgt_):
        return _lam_max(e, k_, w_, mu_r_, M_) - tgt_

    @jax.jit
    def binding_energy(k, w, mu_r, M, target):
        zero = jnp.asarray(0.0, dtype=jnp.float64)

        def _solve():
            E_lo, E_hi, _ = solvers.expand_bracket(
                _res, -1e-4 / M, zero, k, w, mu_r, M, target, max_expansions=20, direction="left"
            )
            return solvers.bracketed(_res, E_lo, E_hi, k, w, mu_r, M, target, xtol=1e-12, max_steps=100)[0]

        return jax.lax.cond(_lam_max(zero, k, w, mu_r, M) <= target, lambda: zero, _solve)

    return threshold, binding_energy


def efimov_trimer_threshold(
    M_over_m: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int | None = None,
    m: float = 1.0,
) -> dict[str, float | np.ndarray]:
    r"""Compute exact 3-body Efimov scattering length $a_-$ via the $L = 0$ STM/Faddeev eigenvalue equation (`2108.03175` Table I)."""
    if grid is None:
        grid = SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0, breakpoints=(0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=12
        )
    Lambda, M = float(grid.cutoff), float(M_over_m) * float(m)
    mu_r = (float(m) * M) / (float(m) + M)
    lam_max_j, vec_j = _efimov_kernels(None if l_max is None else int(l_max))[0](
        grid.k, grid.w, jnp.asarray(mu_r, dtype=jnp.float64), jnp.asarray(M, dtype=jnp.float64)
    )
    lam_max = float(lam_max_j)
    a_minus = float(mu_r / (2.0 * np.pi * (mu_r * Lambda / (np.pi**2) - lam_max)))
    return {
        "a_minus": a_minus,
        "a_minus_Lambda": a_minus * Lambda,
        "g_inv_minus": -lam_max,
        "a_c_lim": -(math.pi * M) / (2.0 * float(m) * Lambda),
        "eigenvector": np.asarray(vec_j, dtype=np.float64),
    }


def efimov_trimer_energy(
    M_over_m: float,
    a: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int | None = None,
    m: float = 1.0,
) -> float:
    r"""Compute exact 3-body Efimov trimer binding energy $E_{3b} \le 0$ (`0.0` if unbound)."""
    if grid is None:
        grid = SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0, breakpoints=(0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=10
        )
    Lambda, M = float(grid.cutoff), float(M_over_m) * float(m)
    mu_r = (float(m) * M) / (float(m) + M)
    target = mu_r * Lambda / (np.pi**2) - mu_r / (2.0 * np.pi * float(a))
    return float(
        _efimov_kernels(None if l_max is None else int(l_max))[1](
            grid.k,
            grid.w,
            jnp.asarray(mu_r, dtype=jnp.float64),
            jnp.asarray(M, dtype=jnp.float64),
            jnp.asarray(target, dtype=jnp.float64),
        )
    )


# ---------------------------------------------------------------------------
# Vacuum fixed-<N> Efimov cluster solver (2108.03175 Sec. III.B, Figs. 2–4)
# ---------------------------------------------------------------------------


def _n_residual_log(t: Array, r: Array, mult: Array, target_N: Array) -> Array:
    """Cancellation-free residual for $u = 1 - e^{-t}$: $\\sum_\\ell (2\\ell+1)\\sum_i \\frac{u r}{1 - r + r e^{-t}} - N$."""
    return jnp.sum(mult[:, None] * ((-jnp.expm1(-t)) * r / ((1.0 - r) + r * jnp.exp(-t)))) - target_N


def _rescale_xi_to_N_jax(xi: Array, target_N: Array, mult: Array) -> Array:
    r"""Scale $\xi \to c\xi$ ($c > 0$, $\|c\xi\|_2 < 1$) in JAX so $\langle N \rangle = N_{\mathrm{target}}$ via `solvers.bracketed`."""
    lam2 = jnp.linalg.eigvalsh(xi) ** 2
    max_lam2 = jnp.max(lam2)

    def _solve():
        t_sol, _, _ = solvers.bracketed(
            _n_residual_log,
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(32.0, dtype=jnp.float64),
            lam2 / max_lam2,
            mult,
            target_N,
            xtol=1e-13,
            max_steps=100,
        )
        return jnp.sqrt(jnp.maximum(-jnp.expm1(-t_sol), 0.0) / max_lam2) * xi

    return jax.lax.cond(max_lam2 > 1e-30, _solve, lambda: xi)


def _rescale_xi_to_N(
    xi_arr: np.ndarray | Array, target_N: float, mult: np.ndarray | Array
) -> np.ndarray | Array:
    r"""Scale $\xi \to c\xi$ ($c > 0$, $\|c\xi\|_2 < 1$) so $\langle N \rangle = N_{\mathrm{target}}$ to machine precision."""
    out = _rescale_xi_to_N_jax(
        jnp.asarray(xi_arr, dtype=jnp.float64),
        jnp.asarray(float(target_N), dtype=jnp.float64),
        jnp.asarray(mult, dtype=jnp.float64),
    )
    return np.asarray(out, dtype=np.float64) if isinstance(xi_arr, np.ndarray) else out


@jax.jit
def _solve_vacuum_cluster_jit(
    model: SphericalBosePolaron, xi_init: Array, target_N: Array, tol: Array, max_iter: Array
) -> dict[str, Array]:
    """Compiled fixed-<N> vacuum cluster minimizer delegating to `minimizers.riemannian_armijo`."""
    phi0 = jnp.zeros((model.grid.size,), dtype=jnp.float64)
    mult = 2.0 * jnp.arange(model.l_max + 1, dtype=jnp.float64) + 1.0
    eps = model.eps_1b
    eps_sum = eps[:, None] + eps[None, :]
    shift_floor = 1e-3 * (model.grid.cutoff**2 / model.mu_r)
    xi0 = _rescale_xi_to_N_jax(0.5 * (xi_init + jnp.swapaxes(xi_init, -1, -2)), target_N, mult)

    def obj_and_grad(xi: Array) -> tuple[Array, tuple[Array, Array]]:
        G, F, X, ok = SphericalBosePolaron.xi_to_GFX(xi)
        E = jnp.where(ok, model.energy(phi0, G, F), jnp.nan)
        _, E_mat, D_mat = model.fields(phi0, G, F)
        R = D_mat + jnp.matmul(E_mat, xi) + jnp.matmul(xi, E_mat) + jnp.matmul(jnp.matmul(xi, D_mat), xi)
        R = 0.5 * (R + jnp.swapaxes(R, -1, -2))
        XF = jnp.matmul(X, F)
        mu_N = jnp.sum(mult[:, None, None] * XF * R) / jnp.maximum(2.0 * jnp.sum(mult[:, None, None] * XF * xi), 1e-30)
        return E, (R - 2.0 * mu_N * xi, mu_N)

    def step_dir(_xi: Array, grads: tuple[Array, Array]):
        grad_xi, mu_N = grads
        return (grad_xi, jnp.maximum(eps_sum - 2.0 * mu_N, shift_floor)), jnp.asarray(0.0), jnp.asarray(0.0)

    def retract(xi: Array, tangent: tuple[Array, Array], dt_step: Array) -> Array:
        grad_xi, shift = tangent
        xi_c = xi - (dt_step * grad_xi) / (1.0 + dt_step * shift[None, :, :])
        return _rescale_xi_to_N_jax(0.5 * (xi_c + jnp.swapaxes(xi_c, -1, -2)), target_N, mult)

    sol = minimizers.riemannian_armijo(
        obj_and_grad,
        step_dir,
        retract,
        xi0,
        grad_norm_fn=lambda g: jnp.max(jnp.abs(g[0])),
        tol=tol,
        max_steps=max_iter,
        dt=2.0,
        dt_max=250.0,
        dt_min=1e-12,
        dt_grow=1.4,
        dt_shrink=0.4,
        c1=0.0,
        max_backtracks=25,
        adaptive=True,
    )
    xi_fin = sol.value
    G, F, _, _ = SphericalBosePolaron.xi_to_GFX(xi_fin)
    comps = model.energy_components(phi0, G, F)
    return {
        "E": comps["E_total"],
        "E_kin_bos": comps["E_kin_bos"],
        "E_kin_imp": comps["E_kin_imp"],
        "E_int": comps["E_int"],
        "R": model.cluster_radius(phi0, G),
        "mu_N": obj_and_grad(xi_fin)[1][1],
        "N": model.excitation_number(phi0, G),
        "gnorm": sol.residual,
        "iters": sol.steps,
        "converged": sol.converged,
        "xi": xi_fin,
        "G": G,
        "F": F,
    }


def solve_vacuum_cluster(
    M_over_m: float,
    a: float,
    target_N: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int = 6,
    m: float = 1.0,
    max_iter: int = 2000,
    tol: float = 1e-8,
    init_xi: np.ndarray | None = None,
) -> dict[str, float | bool | int | np.ndarray]:
    r"""Solve the $n_0 = 0, a_B = 0$ fixed-$\langle N \rangle$ many-body Efimov cluster problem (`2108.03175` Figs. 2–4).

    Raises `RuntimeError` when the largest gradient component is still above $10^{-5}$ after `max_iter` steps.
    """
    if grid is None:
        grid = SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0, breakpoints=(0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=5
        )
    model = SphericalBosePolaron.create(M_over_m, a, n0=0.0, a_B=0.0, grid=grid, l_max=l_max, m=m)
    Lambda, M = float(grid.cutoff), float(M_over_m) * float(m)

    if init_xi is None:
        k = model.grid.k
        prof = 1.0 / (k * k + 0.15 * Lambda * Lambda)
        prof = prof / jnp.linalg.norm(prof)
        xi0 = (0.65 ** jnp.arange(l_max + 1, dtype=jnp.float64))[:, None, None] * jnp.outer(prof, prof)[None]
    else:
        xi0 = jnp.asarray(init_xi, dtype=jnp.float64)

    raw = _solve_vacuum_cluster_jit(
        model,
        xi0,
        jnp.asarray(float(target_N), dtype=jnp.float64),
        jnp.asarray(float(tol), dtype=jnp.float64),
        jnp.asarray(int(max_iter), dtype=jnp.int32),
    )
    E_f, N_f, gn_f = float(raw["E"]), float(raw["N"]), float(raw["gnorm"])
    # Rounding of the energy can stop the descent before `tol`; the energy error is quadratic in the gradient.
    solvers.SolveResult(None, raw["gnorm"], raw["iters"], raw["converged"] | (raw["gnorm"] < 1e-5)).checked()
    return {
        "E": E_f,
        "E_per_N": E_f / N_f,
        "E_per_N_in_invM": (E_f / N_f) * M / (Lambda * Lambda),
        "E_kin_bos": float(raw["E_kin_bos"]),
        "E_kin_imp": float(raw["E_kin_imp"]),
        "E_int": float(raw["E_int"]),
        "R": float(raw["R"]),
        "mu_N": float(raw["mu_N"]),
        "N": N_f,
        "bound": bool(E_f < -1e-9 * (Lambda * Lambda / M) * target_N),
        "iters": int(raw["iters"]),
        "gnorm": gn_f,
        "xi": np.asarray(raw["xi"], dtype=np.float64),
        "G": np.asarray(raw["G"], dtype=np.float64),
        "F": np.asarray(raw["F"], dtype=np.float64),
    }


def vacuum_cluster_critical_a(
    M_over_m: float,
    target_N: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int = 6,
    m: float = 1.0,
    a_lo: float = -7.0,
    tol: float = 1e-6,
    init_xi: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None]:
    r"""Critical scattering length $a_c(\langle N \rangle)$ where the lowest energy $E(\langle N \rangle)$ reaches zero.

    The energy of a fixed state is $E = E_\mathrm{kin} + g\,B$, linear in the bare coupling $g$, so
    a cluster bound at $g$ has zero energy at $g' = -E_\mathrm{kin} / B$ and binds there after
    reoptimization. Repeating this from a cluster bound at `a_lo` is Newton's method on the concave
    $E(g)$. Each solve starts at zero energy, below every dispersed state, and therefore stays on the
    cluster. Returns `(a_c, xi)` once $a$ moves by at most `tol`, and `(nan, None)` if the cluster is
    not bound at `a_lo`.
    """
    a_c, xi = float(a_lo), init_xi
    cutoff = 1.0 if grid is None else float(grid.cutoff)
    for _ in range(50):
        res = solve_vacuum_cluster(
            M_over_m, a_c, target_N, grid, l_max=l_max, m=m, tol=1e-6, init_xi=xi
        )
        if not res["E"] < 0.0:
            return (float("nan"), None) if xi is init_xi else (a_c, xi)
        xi = res["xi"]
        ratio = abs(res["E_int"]) / (res["E_kin_bos"] + res["E_kin_imp"])
        # 1/g is proportional to 1/a - 2 cutoff / pi.
        a_next = 1.0 / (ratio * (1.0 / a_c - 2.0 * cutoff / math.pi) + 2.0 * cutoff / math.pi)
        if abs(a_next - a_c) <= tol:
            return a_next, xi
        a_c = a_next
    raise RuntimeError(f"Critical scattering length moved by more than {tol} after 50 solves, at {a_c}")


# ---------------------------------------------------------------------------
# Finite-n0 Bose Polaron solver (2108.03175 Sec. IV, Figs. 6–9)
# ---------------------------------------------------------------------------


def _batched_harmonic_xi_svd_jax(E_batch: Array, D_batch: Array) -> tuple[Array, Array]:
    r"""Condition-number-safe batched symplectic SVD returning `(xi, ok)` ($\|\xi\|_2 < 1$).

    Used in place of `gaussian.bosons.harmonic_modes` because continuum radial grids span
    $\omega_{\max}/\omega_{\min} \sim 10^{11}$: forming $L_p^{\mathsf{T}} K_x L_p$ squares
    the condition number to $10^{22} > 1/\varepsilon_{\mathrm{mach}}$ and produces NaNs,
    whereas $\mathrm{SVD}(L_x^{\mathsf{T}} L_p)$ preserves singular values $\omega_k$ unsquared.
    """
    eye = jnp.eye(E_batch.shape[-1], dtype=jnp.float64)[None, :, :]
    Kx = 0.5 * ((E_batch + D_batch) + jnp.swapaxes(E_batch + D_batch, -1, -2))
    Kp = 0.5 * ((E_batch - D_batch) + jnp.swapaxes(E_batch - D_batch, -1, -2))
    diag_x, diag_p = jnp.diagonal(Kx, axis1=-2, axis2=-1), jnp.diagonal(Kp, axis1=-2, axis2=-1)
    pos = jnp.all(diag_x > 0.0) & jnp.all(diag_p > 0.0)
    dx, dp = jnp.sqrt(jnp.where(diag_x > 0.0, diag_x, 1.0)), jnp.sqrt(jnp.where(diag_p > 0.0, diag_p, 1.0))
    Lx = dx[..., :, None] * jnp.linalg.cholesky(jnp.where(pos, Kx / (dx[..., :, None] * dx[..., None, :]), eye))
    Lp = dp[..., :, None] * jnp.linalg.cholesky(jnp.where(pos, Kp / (dp[..., :, None] * dp[..., None, :]), eye))
    chol_ok = pos & jnp.all(jnp.isfinite(Lx)) & jnp.all(jnp.isfinite(Lp))
    _, om, Vt = jnp.linalg.svd(jnp.where(chol_ok, jnp.matmul(jnp.swapaxes(Lx, -1, -2), Lp), eye), full_matrices=False)
    ok = chol_ok & jnp.all(om > 0.0) & jnp.all(jnp.isfinite(om))
    Sx = jnp.matmul(jnp.where(ok, Lp, eye), jnp.swapaxes(Vt, -1, -2)) / jnp.sqrt(jnp.where(om > 0.0, om, 1.0))[..., None, :]
    Gxx = jnp.matmul(Sx, jnp.swapaxes(Sx, -1, -2))
    xi = jnp.linalg.solve(Gxx + eye, Gxx - eye)
    xi = 0.5 * (xi + jnp.swapaxes(xi, -1, -2))
    ok = ok & jnp.all(jnp.isfinite(xi))
    return jnp.where(ok, xi, 0.0), ok


def _batched_harmonic_xi_svd(
    E_batch: np.ndarray | Array, D_batch: np.ndarray | Array
) -> np.ndarray | None:
    r"""Condition-number-safe batched symplectic diagonalizer returning pure $\xi$ ($\|\xi\|_2 < 1$)."""
    xi, ok = _batched_harmonic_xi_svd_jax(
        jnp.asarray(E_batch, dtype=jnp.float64), jnp.asarray(D_batch, dtype=jnp.float64)
    )
    return np.asarray(xi, dtype=np.float64) if bool(ok) else None


@jax.jit
def _solve_bose_polaron_jit(
    model: SphericalBosePolaron, phi_in: Array, xi_in: Array, use_init: Array, tol: Array, max_iter: Array
) -> dict[str, Array]:
    """Compiled hybrid Faddeev–Sylvester / Red–Black Bogoliubov polaron solver."""
    Nk, l_max = model.grid.size, model.l_max
    eye = jnp.eye(Nk, dtype=jnp.float64)
    sqrt_mult = jnp.sqrt(2.0 * jnp.arange(l_max + 1, dtype=jnp.float64) + 1.0)
    u_k, v_k = model._uv_vectors()
    eps_1b, f_vec, V1, V2 = model.eps_1b, model.f_vec, model.V1, model.V2
    diag_eps = jnp.diag(eps_1b)
    c_g = 0.5 * model.g / (2.0 * jnp.pi**2)
    kk_M = jnp.outer(model.grid.k, model.grid.k) / model.M
    V_phi_mat = diag_eps + V1 + V2
    V1_0 = jnp.zeros((l_max + 1, Nk, Nk), dtype=jnp.float64).at[0].set(V1)
    mf = model.mean_field_benchmark()

    # All-l Faddeev-Sylvester linear operator via lax.scan
    d = eps_1b[:, None] + eps_1b[None, :]
    ls_arr = jnp.arange(l_max, dtype=jnp.float64)
    c_l = (ls_arr + 1.0) / jnp.sqrt((2.0 * ls_arr + 1.0) * (2.0 * ls_arr + 3.0))
    c_next = jnp.concatenate([c_l[1:], jnp.zeros((1,), dtype=jnp.float64)]) if l_max >= 1 else jnp.zeros((0,))
    if l_max >= 1:
        _, (alpha_sub, gamma_sub) = jax.lax.scan(
            lambda a_n, xs: (
                (a_l := (kk_M * xs[0]) / (gam := d - kk_M * xs[1] * a_n)),
                (a_l, gam),
            ),
            jnp.zeros((Nk, Nk), dtype=jnp.float64),
            (c_l, c_next),
            reverse=True,
        )
        G00 = 1.0 / (d - kk_M * c_l[0] * alpha_sub[0])
    else:
        alpha_sub = gamma_sub = jnp.zeros((0, Nk, Nk), dtype=jnp.float64)
        G00 = 1.0 / d

    A11 = jnp.diag(1.0 + c_g * (G00 @ (u_k * u_k))) + c_g * (u_k[:, None] * G00 * u_k[None, :])
    A12 = jnp.diag(c_g * (G00 @ (u_k * v_k))) + c_g * (v_k[:, None] * G00 * u_k[None, :])
    A22 = jnp.diag(1.0 + c_g * (G00 @ (v_k * v_k))) + c_g * (v_k[:, None] * G00 * v_k[None, :])
    M_sys = jnp.block([[A11, A12], [A12.T, A22]])
    bare_stable = jnp.linalg.eigvalsh(0.5 * (M_sys + M_sys.T))[0] > 0.0
    M_lu = lu_factor(jnp.where(bare_stable, M_sys, jnp.eye(2 * Nk, dtype=jnp.float64)))

    def solve_all_l(R_tilde: Array) -> Array:
        if l_max >= 1:
            _, beta_sub = jax.lax.scan(
                lambda b_n, xs: ((b_l := (xs[0] + kk_M * xs[2] * b_n) / xs[1]), b_l),
                jnp.zeros((Nk, Nk), dtype=jnp.float64),
                (R_tilde[1:], gamma_sub, c_next),
                reverse=True,
            )
            rhs0 = R_tilde[0] + kk_M * c_l[0] * beta_sub[0]
        else:
            beta_sub, rhs0 = jnp.zeros((0, Nk, Nk), dtype=jnp.float64), R_tilde[0]
        R_scaled = rhs0 * G00
        pq = lu_solve(M_lu, jnp.concatenate([R_scaled @ u_k, R_scaled @ v_k]))
        p, q = pq[:Nk], pq[Nk:]
        x0 = R_scaled - c_g * (jnp.outer(u_k, p) + jnp.outer(p, u_k) + jnp.outer(v_k, q) + jnp.outer(q, v_k)) * G00
        x0 = 0.5 * (x0 + x0.T)
        if l_max == 0:
            return x0[None, :, :]
        _, x_sub = jax.lax.scan(
            lambda xp, xs: ((xl := 0.5 * (xs[0] * xp + xs[1] + (xs[0] * xp + xs[1]).T)), xl),
            x0,
            (alpha_sub, beta_sub),
        )
        return jnp.concatenate([x0[None, :, :], x_sub], axis=0)

    def solve_phi(G_arr: Array, F_arr: Array) -> tuple[Array, Array]:
        A_phi = V_phi_mat + (kk_M * (G_arr[1] - F_arr[1]) if l_max >= 1 else 0.0)
        A_phi = 0.5 * (A_phi + A_phi.T)
        diag_a = jnp.diag(A_phi)
        pos_d = jnp.all(diag_a > 0.0)
        d_a = jnp.sqrt(jnp.where(diag_a > 0.0, diag_a, 1.0))
        L_phi = jnp.linalg.cholesky(jnp.where(pos_d, A_phi / jnp.outer(d_a, d_a), eye))
        ok = pos_d & jnp.all(jnp.isfinite(L_phi))
        return jnp.where(ok, cho_solve((jnp.where(ok, L_phi, eye), True), -f_vec / d_a) / d_a, 0.0), ok

    phi0 = jnp.where(use_init, phi_in, mf["phi_MF"])
    xi0 = jnp.where(use_init, xi_in, jnp.zeros((l_max + 1, Nk, Nk), dtype=jnp.float64))
    G0, F0, _, ok0 = SphericalBosePolaron.xi_to_GFX(xi0)
    init_ok = bare_stable & ok0
    N_init = jnp.where(init_ok, model.excitation_number(phi0, G0), jnp.inf)

    # Phase 1: Faddeev-Sylvester fixed-point iteration
    def p1_body(carry):
        phi, xi, G, F, it, _, _ = carry
        phi_n, ok_p = solve_phi(G, F)
        _, E_full, D_full = model.fields(phi_n, G, F)
        dE_q = E_full - diag_eps[None] - V1_0
        rhs_F = -model.fields(phi_n, G, F - xi)[2]
        R = rhs_F - (jnp.matmul(dE_q, xi) + jnp.matmul(xi, dE_q) + jnp.matmul(jnp.matmul(xi, D_full), xi))
        R = 0.5 * (R + jnp.swapaxes(R, -1, -2))
        xi_n = solve_all_l(sqrt_mult[:, None, None] * R) / sqrt_mult[:, None, None]
        G_n, F_n, _, ok_gf = SphericalBosePolaron.xi_to_GFX(xi_n)
        ok_s = ok_p & ok_gf
        N_n = jnp.where(ok_s, model.excitation_number(phi_n, G_n), jnp.inf)
        small_N = jnp.isfinite(N_n) & (N_n <= 3.5)
        err = jnp.maximum(jnp.max(jnp.abs(phi_n - phi)), jnp.max(jnp.abs(xi_n - xi)))
        conv = ok_s & small_N & (err < tol)
        return (
            jnp.where(ok_s, phi_n, phi),
            jnp.where(ok_s, xi_n, xi),
            jnp.where(ok_s, G_n, G),
            jnp.where(ok_s, F_n, F),
            it + 1,
            ok_s & small_N & (~conv),
            conv,
        )

    phi1, xi1, G1, F1, it1, _, conv1 = jax.lax.while_loop(
        lambda c: c[5] & (c[4] < 100),
        p1_body,
        (phi0, xi0, G0, F0, jnp.asarray(0, dtype=jnp.int32), init_ok & (N_init < 2.5), jnp.asarray(False)),
    )

    # Phase 2: Red-Black Iterated Bogoliubov fallback
    def _update_channels(phi_v, xi_a, G_a, F_a, sl):
        _, E_m, D_m = model.fields(phi_v, G_a, F_a)
        xi_sub, ok_s = _batched_harmonic_xi_svd_jax(E_m[sl], D_m[sl])
        G_sub, F_sub, _, ok_g = SphericalBosePolaron.xi_to_GFX(xi_sub)
        return xi_a.at[sl].set(xi_sub), G_a.at[sl].set(G_sub), F_a.at[sl].set(F_sub), ok_s & ok_g

    p2_tol_phi, p2_tol_N = jnp.maximum(1e-6, tol), jnp.maximum(1e-7, tol)

    def p2_body(carry):
        phi, xi, G, F, it, _, _ = carry
        phi_n, ok_p = solve_phi(G, F)
        xi_n, G_n, F_n, ok_e = _update_channels(phi_n, xi, G, F, slice(0, None, 2))
        ok_s = ok_p & ok_e
        if l_max >= 1:
            xi_n, G_n, F_n, ok_o = _update_channels(phi_n, xi_n, G_n, F_n, slice(1, None, 2))
            ok_s = ok_s & ok_o
        N_old = model.excitation_number(phi, G)
        N_n = jnp.where(ok_s, model.excitation_number(phi_n, G_n), jnp.inf)
        ok_N = ok_s & jnp.isfinite(N_n) & (N_n <= 1e3)
        conv = ok_N & (jnp.max(jnp.abs(phi_n - phi)) < p2_tol_phi) & (jnp.abs(N_n - N_old) / jnp.maximum(1.0, N_n) < p2_tol_N)
        return (
            jnp.where(ok_N, phi_n, phi),
            jnp.where(ok_N, xi_n, xi),
            jnp.where(ok_N, G_n, G),
            jnp.where(ok_N, F_n, F),
            it + 1,
            ok_N & (~conv),
            conv,
        )

    use_orig = use_init & (N_init >= 2.5)
    phi2, xi2, G2, F2, it2, _, conv2 = jax.lax.while_loop(
        lambda c: c[5] & (c[4] < max_iter),
        p2_body,
        (
            jnp.where(use_orig, phi0, phi1),
            jnp.where(use_orig, xi0, xi1),
            jnp.where(use_orig, G0, G1),
            jnp.where(use_orig, F0, F1),
            jnp.asarray(0, dtype=jnp.int32),
            init_ok & (~conv1),
            jnp.asarray(False),
        ),
    )

    converged = init_ok & (conv1 | conv2)
    phi_f, xi_f = jnp.where(conv1, phi1, phi2), jnp.where(conv1, xi1, xi2)
    G_f, F_f = jnp.where(conv1, G1, G2), jnp.where(conv1, F1, F2)
    return {
        "converged": converged,
        "used_faddeev": conv1,
        "iters": it1 + it2,
        "E_p": jnp.where(converged, model.energy(phi_f, G_f, F_f), jnp.nan),
        "N_ex": jnp.where(converged, model.excitation_number(phi_f, G_f), jnp.nan),
        "Z": jnp.where(converged, model.quasiparticle_residue_from_xi(phi_f, xi_f), 0.0),
        "phi": phi_f,
        "xi": xi_f,
        "G": G_f,
        "F": F_f,
        **{k: mf[k] for k in ("E_MF", "Z_MF", "N_MF", "a0_inv")},
    }


def solve_bose_polaron(
    M_over_m: float,
    a: float,
    n0: float,
    a_B: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int = 8,
    m: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-8,
    init: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, float | bool | int | str | tuple[np.ndarray, np.ndarray] | np.ndarray]:
    r"""Solve the metastable spherical-wave Bogoliubov + LLP Bose polaron (`2108.03175` Figs. 6–9)."""
    if grid is None:
        grid = SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0, breakpoints=(0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=5
        )
    model = SphericalBosePolaron.create(M_over_m, a, n0=n0, a_B=a_B, grid=grid, l_max=l_max, m=m)
    Nk = grid.size
    phi_in = jnp.zeros((Nk,), dtype=jnp.float64) if init is None else jnp.asarray(init[0], dtype=jnp.float64)
    xi_in = jnp.zeros((l_max + 1, Nk, Nk), dtype=jnp.float64) if init is None else jnp.asarray(init[1], dtype=jnp.float64)
    raw = _solve_bose_polaron_jit(
        model,
        phi_in,
        xi_in,
        jnp.asarray(init is not None),
        jnp.asarray(float(tol), dtype=jnp.float64),
        jnp.asarray(int(max_iter), dtype=jnp.int32),
    )
    converged = bool(raw["converged"])
    E_MF = float(raw["E_MF"])
    out: dict[str, float | bool | int | str | tuple[np.ndarray, np.ndarray] | np.ndarray] = {
        "stable": converged,
        "converged": converged,
        "mode": ("faddeev" if bool(raw["used_faddeev"]) else "bogoliubov") if converged else "unstable",
        "iters": int(raw["iters"]),
        "E_p": float(raw["E_p"]) if converged else float("nan"),
        "E_MF": E_MF,
        "rel_dE": ((float(raw["E_p"]) - E_MF) / E_MF if E_MF != 0.0 else 0.0) if converged else float("nan"),
        "Z": float(raw["Z"]) if converged else 0.0,
        "Z_MF": float(raw["Z_MF"]),
        "N_ex": float(raw["N_ex"]) if converged else float("nan"),
        "N_MF": float(raw["N_MF"]),
        "a0_inv": float(raw["a0_inv"]),
        "state": (np.asarray(raw["phi"], dtype=np.float64), np.asarray(raw["xi"], dtype=np.float64)) if converged else None,
    }
    if converged:
        out["G"] = np.asarray(raw["G"], dtype=np.float64)
        out["F"] = np.asarray(raw["F"], dtype=np.float64)
    return out


def find_polaron_instability_a(
    M_over_m: float,
    n0: float,
    a_B: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int = 8,
    m: float = 1.0,
    a_start: float = -0.1,
    a_min: float = -20.0,
    coarse_step: float = 0.2,
    refine_steps: int = 6,
) -> dict[str, float | dict]:
    r"""Locate the polaronic instability $a^*(n_0)$ by warm-started continuation + `solvers.bracketed` refinement."""
    a_cur, prev_state, last_ok, last_a = float(a_start), None, None, float(a_start)
    while a_cur >= a_min:
        res = solve_bose_polaron(M_over_m, a_cur, n0, a_B, grid, l_max=l_max, m=m, init=prev_state)
        if not res["stable"]:
            break
        prev_state, last_ok, last_a = res["state"], res, a_cur
        a_cur -= coarse_step
    if last_ok is None:
        return {"a_star": float("nan"), "last_stable": None}

    hi, lo = last_a, float(max(a_min, last_a - coarse_step))
    if refine_steps <= 0 or hi <= lo:
        return {"a_star": hi, "last_stable": last_ok}

    best_a = hi

    def _stable_sign(a_val: float) -> float:
        nonlocal best_a, prev_state, last_ok
        res = solve_bose_polaron(M_over_m, a_val, n0, a_B, grid, l_max=l_max, m=m, init=prev_state)
        if res["stable"]:
            prev_state = res["state"]
            if a_val < best_a:
                best_a, last_ok = a_val, res
            return 1.0
        return -1.0

    solvers.bracketed(
        solvers.host(_stable_sign),
        lo,
        hi,
        xtol=max(1e-12, (hi - lo) * (0.5**refine_steps)),
        max_steps=refine_steps + 8,
        f_lower=-1.0,
        f_upper=1.0,
    )
    return {"a_star": best_a, "last_stable": last_ok}


__all__ = [
    "SphericalBosePolaron",
    "SphericalMomentumGrid",
    "efimov_trimer_energy",
    "efimov_trimer_threshold",
    "find_polaron_instability_a",
    "solve_bose_polaron",
    "solve_vacuum_cluster",
    "vacuum_cluster_critical_a",
]
