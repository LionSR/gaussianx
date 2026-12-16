"""Continuum Lee–Low–Pines Bose polaron, Efimov clusters, and beyond-Bogoliubov Landau phase diagrams.

Implements reusable spherical-wave Gaussian-state solvers and analytical models for:
  - Christianen, Cirac & Schmidt, *From Efimov physics to the Bose polaron using Gaussian states*,
    Phys. Rev. A 105, 053302 (2022), arXiv:2108.03175.
  - Christianen, Cirac & Schmidt, *Phase diagram for strong-coupling Bose polarons*,
    SciPost Phys. 16, 067 (2024), arXiv:2306.09075.

All `src/` primitives use pure JAX + NumPy (no SciPy/external solver dependencies).
Use `jax.enable_x64()` for continuum radial quadratures and high-precision thresholds.
"""

from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


# ---------------------------------------------------------------------------
# Radial momentum quadrature grids on [0, Lambda]
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class SphericalMomentumGrid:
    """Radial momentum quadrature `(k_i, w_i)` on `[0, cutoff]` with discrete modes `b_{i,lm} = sqrt(w_i) b_{k_i,lm}`."""

    k: Array  # (Nk,) radial momenta in (0, cutoff)
    w: Array  # (Nk,) positive quadrature weights summing to `cutoff`
    cutoff: float = field(metadata={"static": True})

    @property
    def size(self) -> int:
        return int(self.k.shape[0])

    @classmethod
    def gauss_legendre(cls, n_k: int, cutoff: float = 1.0) -> "SphericalMomentumGrid":
        """Single-panel Gauss–Legendre quadrature on `[0, cutoff]`."""
        nodes, weights = np.polynomial.legendre.leggauss(int(n_k))
        k = 0.5 * cutoff * (nodes + 1.0)
        w = 0.5 * cutoff * weights
        return cls(k=jnp.asarray(k, dtype=jnp.float64), w=jnp.asarray(w, dtype=jnp.float64), cutoff=float(cutoff))

    @classmethod
    def piecewise_gauss_legendre(
        cls,
        cutoff: float = 1.0,
        breakpoints: tuple[float, ...] | list[float] | None = None,
        n_per_segment: int = 6,
    ) -> "SphericalMomentumGrid":
        """Composite Gauss–Legendre grid on logarithmically graded segments of `[0, cutoff]`.

        Satisfies `sum(w) == cutoff` to machine precision while simultaneously resolving
        infrared healing-length scales (`k ~ 1e-5 * cutoff`) and UV cutoff physics (`k ~ cutoff`).
        """
        if breakpoints is None:
            breakpoints = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0)
        nodes, weights = np.polynomial.legendre.leggauss(int(n_per_segment))
        ks, ws = [], []
        for a_frac, b_frac in zip(breakpoints[:-1], breakpoints[1:]):
            lo = float(a_frac) * float(cutoff)
            hi = float(b_frac) * float(cutoff)
            ks.append(0.5 * (hi - lo) * nodes + 0.5 * (hi + lo))
            ws.append(0.5 * (hi - lo) * weights)
        return cls(
            k=jnp.asarray(np.concatenate(ks), dtype=jnp.float64),
            w=jnp.asarray(np.concatenate(ws), dtype=jnp.float64),
            cutoff=float(cutoff),
        )

    @classmethod
    def log_mapped(
        cls,
        n_k: int,
        cutoff: float = 1.0,
        k_min: float = 1e-4,
    ) -> "SphericalMomentumGrid":
        """Smooth exponential-mapped Gauss–Legendre grid `k(t) = cutoff * (exp(alpha * t) - 1) / (exp(alpha) - 1)`."""
        alpha = math.log(1.0 + float(cutoff) / float(k_min))
        nodes, weights = np.polynomial.legendre.leggauss(int(n_k))
        t = 0.5 * (nodes + 1.0)
        wt = 0.5 * weights
        denom = math.expm1(alpha)
        k = float(cutoff) * np.expm1(alpha * t) / denom
        dk_dt = float(cutoff) * alpha * np.exp(alpha * t) / denom
        w = wt * dk_dt
        return cls(k=jnp.asarray(k, dtype=jnp.float64), w=jnp.asarray(w, dtype=jnp.float64), cutoff=float(cutoff))


# ---------------------------------------------------------------------------
# Model A: Spherical-wave Bogoliubov LLP Bose Polaron (2108.03175)
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class SphericalBosePolaron:
    """Spherical-wave Bogoliubov + quartic Lee–Low–Pines Bose polaron Hamiltonian (2108.03175).

    Operates on spherically symmetric real Gaussian states parameterized by:
      - `phi`: shape `(Nk,)` coherent displacement in `l = 0, m = 0`,
      - `G`: shape `(l_max + 1, Nk, Nk)` real symmetric normal correlations `G^{(l)}_{ij} = <db^dag db>`,
      - `F`: shape `(l_max + 1, Nk, Nk)` real symmetric anomalous correlations `F^{(l)}_{ij} = (-1)^m <db db>`.

    All expectations and analytic fields are pure JAX and verified against `jax.grad`.
    """

    grid: SphericalMomentumGrid
    M: Array  # impurity mass
    m: Array  # boson mass
    a: Array  # boson-impurity s-wave scattering length
    n0: Array  # BEC density (0 for vacuum Efimov clusters)
    a_B: Array  # boson-boson s-wave scattering length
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

    @property
    def mu_r(self) -> Array:
        return (self.m * self.M) / (self.m + self.M)

    @property
    def g_B(self) -> Array:
        return 4.0 * jnp.pi * self.a_B / self.m

    @property
    def g(self) -> Array:
        """Lippmann–Schwinger renormalized bare contact coupling (2108.03175 Eq. (3))."""
        g_inv = self.mu_r / (2.0 * jnp.pi * self.a) - self.mu_r * self.grid.cutoff / (jnp.pi**2)
        return 1.0 / g_inv

    @property
    def omega_k(self) -> Array:
        """Bogoliubov dispersion `sqrt(k^4/(4m^2) + g_B n_0 k^2 / m)`."""
        k = self.grid.k
        return jnp.sqrt(k**4 / (4.0 * self.m**2) + self.g_B * self.n0 * k**2 / self.m)

    @property
    def W_k(self) -> Array:
        """Bogoliubov coherence factor `W_k = k / sqrt(2 m omega_k)`."""
        return self.grid.k / jnp.sqrt(2.0 * self.m * self.omega_k)

    @property
    def eps_1b(self) -> Array:
        """Normal-ordered single-quasiparticle energy `omega_k + k^2/(2M)`."""
        return self.omega_k + self.grid.k**2 / (2.0 * self.M)

    def _uv_vectors(self) -> tuple[Array, Array]:
        """Return `u_i = sqrt(w_i) k_i W_{k_i}` and `v_i = sqrt(w_i) k_i / W_{k_i}` without 0/0."""
        k, w = self.grid.k, self.grid.w
        om = self.omega_k
        sw = jnp.sqrt(w)
        two_m_om = 2.0 * self.m * om
        u = sw * (k * k / jnp.sqrt(two_m_om))
        v = sw * jnp.sqrt(two_m_om)
        return u, v

    @property
    def f_vec(self) -> Array:
        """Linear Fröhlich coupling vector in `l = 0`: `sum_i f_i (b^dag_i + b_i)`."""
        u, _ = self._uv_vectors()
        return (self.g * jnp.sqrt(self.n0) / (jnp.pi * jnp.sqrt(2.0))) * u

    @property
    def V1(self) -> Array:
        """Normal `l = 0` quadratic interaction matrix `V^{(1)}_{ij}`."""
        u, v = self._uv_vectors()
        return (0.5 * self.g / (2.0 * jnp.pi**2)) * (jnp.outer(u, u) + jnp.outer(v, v))

    @property
    def V2(self) -> Array:
        """Anomalous `l = 0` quadratic interaction matrix `V^{(2)}_{ij}`."""
        u, v = self._uv_vectors()
        return (0.5 * self.g / (2.0 * jnp.pi**2)) * (jnp.outer(u, u) - jnp.outer(v, v))

    def fundamental_lower_bound(self) -> Array:
        """Fundamental variational-independent cluster bound `a_{c,lim} = -pi M / (2 m Lambda)` (2108.03175 Eq. (24))."""
        return -(jnp.pi * self.M) / (2.0 * self.m * self.grid.cutoff)

    def energy_components(self, phi: Array, G: Array, F: Array) -> dict[str, Array]:
        """Decompose exact Gaussian expectation `<H>` into physical energy terms."""
        k = self.grid.k
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        g_val = self.g
        f_vec = self.f_vec
        V1, V2 = self.V1, self.V2
        om = self.omega_k
        phi2 = phi * phi
        diag_G = jnp.diagonal(G, axis1=1, axis2=2)

        E_0 = g_val * self.n0
        E_lin = 2.0 * jnp.dot(f_vec, phi)
        E_kin_bos = jnp.sum(om * phi2) + jnp.sum(mult[:, None] * om[None, :] * diag_G)
        k2_2M = k * k / (2.0 * self.M)
        E_imp_1b = jnp.sum(k2_2M * phi2) + jnp.sum(mult[:, None] * k2_2M[None, :] * diag_G)

        phi_outer = jnp.outer(phi, phi)
        E_int = jnp.sum(V1 * (phi_outer + G[0])) + jnp.sum(V2 * (phi_outer + F[0]))

        kk = jnp.outer(k, k)
        G_tilde = G.at[0].add(phi_outer)
        F_tilde = F.at[0].add(phi_outer)
        ls = jnp.arange(self.l_max, dtype=jnp.float64) + 1.0
        E_qllp = (1.0 / self.M) * jnp.sum(
            ls[:, None, None] * kk[None, :, :] * (G_tilde[:-1] * G[1:] - F_tilde[:-1] * F[1:])
        )
        E_kin_imp = E_imp_1b + E_qllp
        E_total = E_0 + E_lin + E_kin_bos + E_kin_imp + E_int
        return {
            "E_total": E_total,
            "E_0": E_0,
            "E_lin": E_lin,
            "E_kin_bos": E_kin_bos,
            "E_kin_imp": E_kin_imp,
            "E_qllp": E_qllp,
            "E_int": E_int,
        }

    def energy(self, phi: Array, G: Array, F: Array) -> Array:
        """Exact spherical-wave Bogoliubov + LLP recoil Gaussian energy `<GS|H|GS>`."""
        return self.energy_components(phi, G, F)["E_total"]

    def fields(self, phi: Array, G: Array, F: Array) -> tuple[Array, Array, Array]:
        """Exact analytic fields `(eta, E_mat, D_mat)` matching `jax.grad(energy)` (2108.03175 App. C).

        Specifically for real symmetric `(G, F)` and real `phi`:
          - `eta = 0.5 * dE/dphi`
          - `E_mat[l] = (dE/dG[l]) / (2l + 1)`
          - `D_mat[l] = (dE/dF[l]) / (2l + 1)`
        """
        k = self.grid.k
        Nk = k.shape[0]
        kk_M = jnp.outer(k, k) / self.M
        eps_1b = self.eps_1b
        f_vec = self.f_vec
        V1, V2 = self.V1, self.V2

        eta = f_vec + eps_1b * phi + (V1 + V2) @ phi
        if self.l_max >= 1:
            eta = eta + (1.0 / self.M) * k * ((G[1] - F[1]) @ (k * phi))

        phi_outer = jnp.outer(phi, phi)
        G_tilde = G.at[0].add(phi_outer)
        F_tilde = F.at[0].add(phi_outer)

        E_mat = jnp.broadcast_to(jnp.diag(eps_1b), (self.l_max + 1, Nk, Nk)).copy()
        E_mat = E_mat.at[0].add(V1)
        D_mat = jnp.zeros((self.l_max + 1, Nk, Nk), dtype=jnp.float64)
        D_mat = D_mat.at[0].add(V2)

        if self.l_max >= 1:
            l_up = jnp.arange(self.l_max, dtype=jnp.float64)
            c_up = (l_up + 1.0) / (2.0 * l_up + 1.0)
            E_mat = E_mat.at[:-1].add(c_up[:, None, None] * kk_M[None, :, :] * G[1:])
            D_mat = D_mat.at[:-1].add(-c_up[:, None, None] * kk_M[None, :, :] * F[1:])

            l_dn = jnp.arange(1, self.l_max + 1, dtype=jnp.float64)
            c_dn = l_dn / (2.0 * l_dn + 1.0)
            E_mat = E_mat.at[1:].add(c_dn[:, None, None] * kk_M[None, :, :] * G_tilde[:-1])
            D_mat = D_mat.at[1:].add(-c_dn[:, None, None] * kk_M[None, :, :] * F_tilde[:-1])

        return eta, E_mat, D_mat

    def mean_field_benchmark(self) -> dict[str, Array]:
        """Exact coherent-state mean-field polaron benchmark (2108.03175 Eq. (27) & App. A)."""
        u, _ = self._uv_vectors()
        eps_1b = self.eps_1b
        g_val = self.g
        I0 = jnp.sum((u * u) / eps_1b)
        a0_inv = (2.0 * self.grid.cutoff) / jnp.pi - I0 / (jnp.pi * self.mu_r)
        denom = 1.0 + (g_val / (2.0 * jnp.pi**2)) * I0
        E_MF = g_val * self.n0 / denom
        pref = -(g_val * jnp.sqrt(self.n0) / (jnp.pi * jnp.sqrt(2.0))) / denom
        phi_MF = pref * (u / eps_1b)
        N_MF = jnp.sum(phi_MF * phi_MF)
        Z_MF = jnp.exp(-N_MF)
        return {
            "E_MF": E_MF,
            "a0_inv": a0_inv,
            "phi_MF": phi_MF,
            "N_MF": N_MF,
            "Z_MF": Z_MF,
        }

    def mean_field_energy(self) -> Array:
        """Coherent-state mean-field energy `E_MF = 2 pi n_0 / (mu_r (a^{-1} - a_0^{-1}))`."""
        return self.mean_field_benchmark()["E_MF"]

    def excitation_number(self, phi: Array, G: Array) -> Array:
        """Total number of Bogoliubov excitations `<N_ex> = |phi|^2 + sum_l (2l+1) Tr[G^{(l)}]`."""
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        return jnp.sum(phi * phi) + jnp.sum(mult * jnp.trace(G, axis1=1, axis2=2))

    def cluster_radius(self, phi: Array, G: Array) -> Array:
        """Spatial extent `R = sqrt(<N> / <int dk k^2 b^dag b>)` (2108.03175 Eq. (25))."""
        k2 = self.grid.k**2
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        N_tot = self.excitation_number(phi, G)
        k2_avg = jnp.sum(k2 * phi * phi) + jnp.sum(mult[:, None] * k2[None, :] * jnp.diagonal(G, axis1=1, axis2=2))
        return jnp.sqrt(N_tot / k2_avg)

    def quasiparticle_residue(self, phi: Array, G: Array, F: Array) -> Array:
        """Exact Gaussian-state quasiparticle residue `Z = |<BEC|GS>|^2` (2108.03175 Eq. (26))."""
        Nk = phi.shape[0]
        eye = jnp.eye(Nk, dtype=jnp.float64)
        Gxx0 = eye + 2.0 * G[0] + 2.0 * F[0]
        logZ = -2.0 * jnp.dot(phi, jnp.linalg.solve(Gxx0 + eye, phi))
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        Gxx = eye[None, :, :] + 2.0 * G + 2.0 * F
        Gpp = eye[None, :, :] + 2.0 * G - 2.0 * F
        _, ld_x = jnp.linalg.slogdet(0.5 * (Gxx + eye[None, :, :]))
        _, ld_p = jnp.linalg.slogdet(0.5 * (Gpp + eye[None, :, :]))
        logZ = logZ - 0.5 * jnp.sum(mult * (ld_x + ld_p))
        return jnp.exp(logZ)

    def quasiparticle_residue_from_xi(self, phi: Array, xi: Array) -> Array:
        """Condition-number-free residue `Z = exp(-phi^T (I - xi_0) phi) * prod_l det(I - xi_l^2)^{(2l+1)/2}`."""
        Nk = phi.shape[0]
        eye = jnp.eye(Nk, dtype=jnp.float64)
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        logZ = -jnp.dot(phi, (eye - xi[0]) @ phi)
        _, ld = jnp.linalg.slogdet(eye[None, :, :] - jnp.matmul(xi, xi))
        logZ = logZ + 0.5 * jnp.sum(mult * ld)
        return jnp.exp(logZ)

    @staticmethod
    def xi_to_GF(xi: Array) -> tuple[Array, Array]:
        """Convert pure real squeezing matrix `xi` (`||xi||_2 < 1`) to exact `(G, F)` with zero purity drift."""
        Nk = xi.shape[-1]
        eye = jnp.eye(Nk, dtype=jnp.float64)
        M = eye[None, :, :] - jnp.matmul(xi, xi)
        M = 0.5 * (M + jnp.swapaxes(M, -1, -2))
        X = jnp.linalg.solve(M, jnp.broadcast_to(eye, M.shape))
        X = 0.5 * (X + jnp.swapaxes(X, -1, -2))
        G = X - eye[None, :, :]
        F = jnp.matmul(X, xi)
        F = 0.5 * (F + jnp.swapaxes(F, -1, -2))
        return G, F

    @staticmethod
    def GF_to_quadrature(G: Array, F: Array) -> tuple[Array, Array]:
        """Convert `(G^{(l)}, F^{(l)})` to FlowNGS real quadrature covariance blocks `(Gamma_xx^{(l)}, Gamma_pp^{(l)})`."""
        Nk = G.shape[-1]
        eye = jnp.eye(Nk, dtype=jnp.float64)
        Gxx = eye[None, :, :] + 2.0 * G + 2.0 * F
        Gpp = eye[None, :, :] + 2.0 * G - 2.0 * F
        return Gxx, Gpp


# ---------------------------------------------------------------------------
# Exact 3-body Efimov trimer threshold & spectrum (2108.03175 Eq. (11), Table I)
# ---------------------------------------------------------------------------


def _faddeev_G00(
    k: np.ndarray,
    mu_r: float,
    M: float,
    E: float = 0.0,
    l_max: int | None = None,
) -> np.ndarray:
    """Return `(0, 0)` block of the 2-boson `L = 0` free + LLP recoil Green's function `(T_{ij} - E)^{-1}`."""
    d = (k[:, None] ** 2 + k[None, :] ** 2) / (2.0 * mu_r) - E
    b = (k[:, None] * k[None, :]) / M
    if l_max is None:
        return (1.0 / (2.0 * b)) * np.log((d + b) / (d - b))
    denom = d.copy()
    for l in range(int(l_max) - 1, -1, -1):
        c_l = (l + 1.0) / math.sqrt((2 * l + 1.0) * (2 * l + 3.0))
        denom = d - (b * c_l) ** 2 / denom
    return 1.0 / denom


def efimov_trimer_threshold(
    M_over_m: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int | None = None,
    m: float = 1.0,
) -> dict[str, float | np.ndarray]:
    """Compute exact 3-body Efimov scattering length `a_-` via the `L = 0` STM/Faddeev eigenvalue equation.

    Equivalent to linearizing the `n_0 = 0` vacuum Gaussian EOM around `phi = 0, G = 0, F = 0`
    (2108.03175 Sec. III.A & III.B.1, Table I). Uses exact analytic `l_max -> inf` Green's function
    when `l_max is None`, or exact `(l_max + 1)`-channel continued fraction for finite `l_max`.
    """
    if grid is None:
        grid = SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0,
            breakpoints=(0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0),
            n_per_segment=12,
        )
    k = np.asarray(grid.k, dtype=np.float64)
    w = np.asarray(grid.w, dtype=np.float64)
    Lambda = float(grid.cutoff)
    M = float(M_over_m) * float(m)
    mu_r = (float(m) * M) / (float(m) + M)
    u = np.sqrt(w) * k

    G00 = _faddeev_G00(k, mu_r, M, E=0.0, l_max=l_max)
    K = (
        np.diag(np.sum((u[None, :] ** 2) * G00, axis=1) / (2.0 * np.pi**2))
        + (np.outer(u, u) * G00) / (2.0 * np.pi**2)
    )
    K = 0.5 * (K + K.T)
    evals, evecs = np.linalg.eigh(K)
    lam_max = float(evals[-1])
    g_inv_minus = -lam_max
    a_minus = float(mu_r / (2.0 * np.pi * (mu_r * Lambda / (np.pi**2) - lam_max)))
    a_c_lim = -(math.pi * M) / (2.0 * float(m) * Lambda)
    return {
        "a_minus": a_minus,
        "a_minus_Lambda": a_minus * Lambda,
        "g_inv_minus": g_inv_minus,
        "a_c_lim": a_c_lim,
        "eigenvector": evecs[:, -1],
    }


def efimov_trimer_energy(
    M_over_m: float,
    a: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int | None = None,
    m: float = 1.0,
) -> float:
    """Compute exact 3-body Efimov trimer binding energy `E_3b <= 0` (`0.0` if unbound)."""
    if grid is None:
        grid = SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0,
            breakpoints=(0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0),
            n_per_segment=10,
        )
    k = np.asarray(grid.k, dtype=np.float64)
    w = np.asarray(grid.w, dtype=np.float64)
    Lambda = float(grid.cutoff)
    M = float(M_over_m) * float(m)
    mu_r = (float(m) * M) / (float(m) + M)
    u = np.sqrt(w) * k
    target = mu_r * Lambda / (np.pi**2) - mu_r / (2.0 * np.pi * float(a))

    def lam_max_at(E_val: float) -> float:
        G00 = _faddeev_G00(k, mu_r, M, E=E_val, l_max=l_max)
        K = (
            np.diag(np.sum((u[None, :] ** 2) * G00, axis=1) / (2.0 * np.pi**2))
            + (np.outer(u, u) * G00) / (2.0 * np.pi**2)
        )
        return float(np.linalg.eigvalsh(0.5 * (K + K.T))[-1])

    if lam_max_at(0.0) <= target:
        return 0.0

    E_hi = 0.0
    E_lo = -1e-4 / M
    while lam_max_at(E_lo) > target:
        E_lo *= 2.0
        if E_lo < -1e6 / M:
            break
    for _ in range(70):
        E_mid = 0.5 * (E_lo + E_hi)
        if lam_max_at(E_mid) > target:
            E_hi = E_mid
        else:
            E_lo = E_mid
        if abs(E_hi - E_lo) <= 1e-12 * (1.0 + abs(E_lo)):
            break
    return 0.5 * (E_lo + E_hi)


# ---------------------------------------------------------------------------
# Vacuum fixed-<N> Efimov cluster solver (2108.03175 Sec. III.B, Figs. 2–4)
# ---------------------------------------------------------------------------


def _rescale_xi_to_N(xi_arr: np.ndarray, target_N: float, mult: np.ndarray) -> np.ndarray:
    """Scale `xi -> c * xi` (`c > 0`, `||c xi||_2 < 1`) so `<N> = target_N` to machine precision."""
    lam2 = [np.linalg.eigvalsh(xi_arr[l]) ** 2 for l in range(xi_arr.shape[0])]
    max_lam2 = max(float(np.max(ev2)) for ev2 in lam2)
    if max_lam2 <= 1e-30:
        return xi_arr
    s_hi = (1.0 - 1e-13) / max_lam2
    lin_sum = sum(float(mult[l]) * float(np.sum(lam2[l])) for l in range(xi_arr.shape[0]))
    s = min(target_N / max(lin_sum, 1e-30), 0.5 * s_hi)
    lo, hi = 0.0, s_hi
    for _ in range(64):
        f_val = -target_N
        df_val = 0.0
        for l in range(xi_arr.shape[0]):
            denom = 1.0 - s * lam2[l]
            f_val += float(mult[l]) * float(np.sum(s * lam2[l] / denom))
            df_val += float(mult[l]) * float(np.sum(lam2[l] / (denom * denom)))
        if abs(f_val) <= 1e-13 * max(1.0, target_N):
            break
        if f_val < 0.0:
            lo = s
        else:
            hi = s
        s_new = s - f_val / max(df_val, 1e-30)
        s = s_new if (lo < s_new < hi) else 0.5 * (lo + hi)
    return math.sqrt(max(s, 0.0)) * xi_arr


def solve_vacuum_cluster(
    M_over_m: float,
    a: float,
    target_N: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int = 6,
    m: float = 1.0,
    max_iter: int = 350,
    tol: float = 1e-8,
    init_xi: np.ndarray | None = None,
) -> dict[str, float | bool | int | np.ndarray]:
    """Solve the `n_0 = 0, a_B = 0` fixed-`<N>` many-body Efimov cluster problem (2108.03175 Figs. 2–4).

    Uses projected semi-implicit imaginary-time evolution in the pure squeezing matrix `xi^{(l)}`
    with dynamically adjusted chemical potential `mu_N` and exact fixed-`<N>` manifold retraction.
    """
    if grid is None:
        grid = SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0,
            breakpoints=(0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0),
            n_per_segment=5,
        )
    k = np.asarray(grid.k, dtype=np.float64)
    w = np.asarray(grid.w, dtype=np.float64)
    Lambda = float(grid.cutoff)
    M = float(M_over_m) * float(m)
    mu_r = (float(m) * M) / (float(m) + M)
    g = 1.0 / (mu_r / (2.0 * np.pi * float(a)) - mu_r * Lambda / (np.pi**2))
    eps = k * k / (2.0 * mu_r)
    u = np.sqrt(w) * k
    V1 = (g / (2.0 * np.pi**2)) * np.outer(u, u)
    kk_M = np.outer(k, k) / M
    Nk = k.size
    eye = np.eye(Nk, dtype=np.float64)
    mult = 2.0 * np.arange(l_max + 1, dtype=np.float64) + 1.0
    c_up = (np.arange(l_max, dtype=np.float64) + 1.0) / (2.0 * np.arange(l_max, dtype=np.float64) + 1.0)
    c_dn = np.arange(1, l_max + 1, dtype=np.float64) / (2.0 * np.arange(1, l_max + 1, dtype=np.float64) + 1.0)
    diag_eps = np.diag(eps)
    k2_2m = k * k / (2.0 * float(m))
    k2_2M = k * k / (2.0 * M)
    ls_arr = np.arange(l_max, dtype=np.float64) + 1.0

    def xi_to_GFX(xi_arr: np.ndarray):
        M_mat = eye[None, :, :] - np.matmul(xi_arr, xi_arr)
        M_mat = 0.5 * (M_mat + np.swapaxes(M_mat, -1, -2))
        L = np.linalg.cholesky(M_mat)
        Linv = np.linalg.solve(L, np.broadcast_to(eye, M_mat.shape))
        X = np.matmul(np.swapaxes(Linv, -1, -2), Linv)
        X = 0.5 * (X + np.swapaxes(X, -1, -2))
        G = X - eye[None, :, :]
        F = np.matmul(X, xi_arr)
        F = 0.5 * (F + np.swapaxes(F, -1, -2))
        return G, F, X

    def eval_ef(G: np.ndarray, F: np.ndarray):
        diag_G = np.diagonal(G, axis1=1, axis2=2)
        E_bos = float(np.sum(mult[:, None] * k2_2m[None, :] * diag_G))
        E_imp_1b = float(np.sum(mult[:, None] * k2_2M[None, :] * diag_G))
        E_qllp = float(np.sum(ls_arr[:, None, None] * kk_M[None, :, :] * (G[:-1] * G[1:] - F[:-1] * F[1:])))
        E_int = float(np.sum(V1 * G[0]))
        E_tot = E_bos + E_imp_1b + E_qllp + E_int

        E_mat = np.broadcast_to(diag_eps, (l_max + 1, Nk, Nk)).copy()
        E_mat[0] += V1
        D_mat = np.zeros((l_max + 1, Nk, Nk), dtype=np.float64)
        E_mat[:-1] += c_up[:, None, None] * kk_M[None, :, :] * G[1:]
        D_mat[:-1] -= c_up[:, None, None] * kk_M[None, :, :] * F[1:]
        E_mat[1:] += c_dn[:, None, None] * kk_M[None, :, :] * G[:-1]
        D_mat[1:] -= c_dn[:, None, None] * kk_M[None, :, :] * F[:-1]
        return E_tot, E_bos, E_imp_1b + E_qllp, E_int, E_mat, D_mat

    if init_xi is None:
        prof = 1.0 / (k * k + 0.15 * Lambda * Lambda)
        prof /= np.linalg.norm(prof)
        xi = np.zeros((l_max + 1, Nk, Nk), dtype=np.float64)
        for l in range(l_max + 1):
            xi[l] = (0.65**l) * np.outer(prof, prof)
        xi = _rescale_xi_to_N(xi, float(target_N), mult)
    else:
        xi = _rescale_xi_to_N(np.asarray(init_xi, dtype=np.float64).copy(), float(target_N), mult)

    G, F, X = xi_to_GFX(xi)
    E_cur, E_bos, E_imp, E_int, E_mat, D_mat = eval_ef(G, F)
    dt = 2.0
    mu_N = 0.0
    gnorm = float("inf")
    eps_sum = eps[:, None] + eps[None, :]
    converged = False

    for it in range(max_iter):
        E_prev = E_cur
        R = D_mat + np.matmul(E_mat, xi) + np.matmul(xi, E_mat) + np.matmul(np.matmul(xi, D_mat), xi)
        R = 0.5 * (R + np.swapaxes(R, -1, -2))
        XF = np.matmul(X, F)
        num = float(np.sum(mult[:, None, None] * XF * R))
        den = float(np.sum(mult[:, None, None] * XF * xi))
        mu_N = num / max(2.0 * den, 1e-30)
        grad_xi = R - 2.0 * mu_N * xi
        gnorm = float(np.max(np.abs(grad_xi)))
        if gnorm < tol:
            converged = True
            break

        shift = np.maximum(eps_sum - 2.0 * mu_N, 1e-3 * (Lambda * Lambda / mu_r))
        accepted = False
        for _ in range(25):
            step = (dt * grad_xi) / (1.0 + dt * shift[None, :, :])
            xi_c = xi - step
            xi_c = 0.5 * (xi_c + np.swapaxes(xi_c, -1, -2))
            xi_c = _rescale_xi_to_N(xi_c, float(target_N), mult)
            G_c, F_c, X_c = xi_to_GFX(xi_c)
            E_c, E_bos_c, E_imp_c, E_int_c, E_mat_c, D_mat_c = eval_ef(G_c, F_c)
            if E_c <= E_cur + 1e-14:
                xi, G, F, X = xi_c, G_c, F_c, X_c
                E_cur, E_bos, E_imp, E_int, E_mat, D_mat = E_c, E_bos_c, E_imp_c, E_int_c, E_mat_c, D_mat_c
                dt = min(dt * 1.4, 250.0)
                accepted = True
                break
            dt *= 0.4
        if not accepted:
            break
        if it > 10 and abs(E_c - E_prev) < 1e-11 * max(1.0, abs(E_cur)) and gnorm < 1e-5:
            converged = True
            break

    N_actual = float(np.sum(mult * np.trace(G, axis1=1, axis2=2)))
    k2_avg = float(np.sum(mult[:, None] * (k * k)[None, :] * np.diagonal(G, axis1=1, axis2=2)))
    R_cl = float(math.sqrt(N_actual / max(k2_avg, 1e-300)))
    bound = bool(E_cur < -1e-9 * (Lambda * Lambda / M) * target_N)
    return {
        "E": E_cur,
        "E_per_N": E_cur / N_actual,
        "E_per_N_in_invM": (E_cur / N_actual) * M / (Lambda * Lambda),
        "E_kin_bos": E_bos,
        "E_kin_imp": E_imp,
        "E_int": E_int,
        "R": R_cl,
        "mu_N": mu_N,
        "N": N_actual,
        "bound": bound,
        "converged": converged or (gnorm < 1e-5),
        "iters": it + 1,
        "gnorm": gnorm,
        "xi": xi,
        "G": G,
        "F": F,
    }


def vacuum_cluster_critical_a(
    M_over_m: float,
    target_N: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int = 6,
    m: float = 1.0,
    a_lo: float = -7.0,
    a_hi: float = -0.1,
    tol: float = 1e-3,
    init_xi: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None]:
    """Find critical scattering length `a_c(<N>)` where `E(<N>)` crosses zero via safeguarded bisection."""
    res_lo = solve_vacuum_cluster(M_over_m, a_lo, target_N, grid, l_max=l_max, m=m, init_xi=init_xi)
    if not res_lo["bound"]:
        return float("nan"), None
    seed_xi = res_lo["xi"]
    lo, hi = float(a_lo), float(a_hi)
    # First check upper bound
    res_hi = solve_vacuum_cluster(M_over_m, hi, target_N, grid, l_max=l_max, m=m, init_xi=seed_xi)
    if res_hi["bound"]:
        return hi, res_hi["xi"]
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        res = solve_vacuum_cluster(M_over_m, mid, target_N, grid, l_max=l_max, m=m, max_iter=250, init_xi=seed_xi)
        if res["bound"]:
            lo = mid
            seed_xi = res["xi"]
        else:
            hi = mid
        if abs(hi - lo) <= tol:
            break
    return 0.5 * (lo + hi), seed_xi


# ---------------------------------------------------------------------------
# Finite-n0 Bose Polaron solver (2108.03175 Sec. IV, Figs. 6–9)
# ---------------------------------------------------------------------------


def _batched_harmonic_xi_svd(E_batch: np.ndarray, D_batch: np.ndarray) -> np.ndarray | None:
    """Condition-number-safe batched symplectic diagonalizer returning pure `xi` (`||xi||_2 < 1`)."""
    Kx = 0.5 * ((E_batch + D_batch) + np.swapaxes(E_batch + D_batch, -1, -2))
    Kp = 0.5 * ((E_batch - D_batch) + np.swapaxes(E_batch - D_batch, -1, -2))
    diag_x = np.diagonal(Kx, axis1=-2, axis2=-1)
    diag_p = np.diagonal(Kp, axis1=-2, axis2=-1)
    if np.any(diag_x <= 0.0) or np.any(diag_p <= 0.0):
        return None
    dx = np.sqrt(diag_x)
    dp = np.sqrt(diag_p)
    try:
        Lx = dx[..., :, None] * np.linalg.cholesky(Kx / (dx[..., :, None] * dx[..., None, :]))
        Lp = dp[..., :, None] * np.linalg.cholesky(Kp / (dp[..., :, None] * dp[..., None, :]))
    except np.linalg.LinAlgError:
        return None
    U, om, Vt = np.linalg.svd(np.matmul(np.swapaxes(Lx, -1, -2), Lp), full_matrices=False)
    if np.any(om <= 0.0):
        return None
    inv_sqrt_om = 1.0 / np.sqrt(om)
    Sx = np.matmul(Lp, np.swapaxes(Vt, -1, -2)) * inv_sqrt_om[..., None, :]
    Gxx = np.matmul(Sx, np.swapaxes(Sx, -1, -2))
    eye = np.eye(Gxx.shape[-1], dtype=np.float64)
    xi_batch = np.linalg.solve(Gxx + eye[None, :, :], Gxx - eye[None, :, :])
    return 0.5 * (xi_batch + np.swapaxes(xi_batch, -1, -2))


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
    """Solve the metastable spherical-wave Bogoliubov + LLP Bose polaron (2108.03175 Figs. 6–9).

    Combines:
      1. Exact all-`l` Faddeev–Sylvester linear inversion (converges in 5–30 steps across weak/moderate
         coupling and all the way to the low-density 3-body Efimov threshold `a_-` with zero condition-number loss),
      2. Batched Red–Black Gauss–Seidel iterated Bogoliubov fallback (condition-number-safe SVD symplectic
         diagonalization) for strongly correlated clouds (`<N_ex> ~ 5..200`) right up to the breakdown `a*`.
    """
    if grid is None:
        grid = SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0,
            breakpoints=(0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0),
            n_per_segment=5,
        )
    k = np.asarray(grid.k, dtype=np.float64)
    w = np.asarray(grid.w, dtype=np.float64)
    Lambda = float(grid.cutoff)
    M = float(M_over_m) * float(m)
    mu_r = (float(m) * M) / (float(m) + M)
    g_B = 4.0 * np.pi * float(a_B) / float(m)
    g = 1.0 / (mu_r / (2.0 * np.pi * float(a)) - mu_r * Lambda / (np.pi**2))
    omega_k = np.sqrt(k**4 / (4.0 * float(m) ** 2) + g_B * float(n0) * k**2 / float(m))
    two_m_om = 2.0 * float(m) * omega_k
    u_k = np.sqrt(w) * (k * k / np.sqrt(two_m_om))
    v_k = np.sqrt(w) * np.sqrt(two_m_om)
    f_vec = (g * math.sqrt(float(n0)) / (np.pi * math.sqrt(2.0))) * u_k
    c_g = 0.5 * g / (2.0 * np.pi**2)
    V1 = c_g * (np.outer(u_k, u_k) + np.outer(v_k, v_k))
    V2 = c_g * (np.outer(u_k, u_k) - np.outer(v_k, v_k))
    eps_1b = omega_k + k * k / (2.0 * M)
    kk_M = np.outer(k, k) / M
    Nk = k.size
    mult = 2.0 * np.arange(l_max + 1, dtype=np.float64) + 1.0
    sqrt_mult = np.sqrt(mult)
    diag_eps = np.diag(eps_1b)
    V_phi_mat = diag_eps + (V1 + V2)
    eye = np.eye(Nk, dtype=np.float64)

    # Exact coherent-state mean-field benchmark:
    I0 = float(np.sum((u_k * u_k) / eps_1b))
    denom_mf = 1.0 + (g / (2.0 * np.pi**2)) * I0
    E_MF = float(g * float(n0) / denom_mf)
    phi_mf = -(g * math.sqrt(float(n0)) / (np.pi * math.sqrt(2.0)) / denom_mf) * (u_k / eps_1b)
    N_MF = float(np.sum(phi_mf * phi_mf))
    Z_MF = float(math.exp(-N_MF))
    a0_inv = float((2.0 * Lambda) / np.pi - I0 / (np.pi * mu_r))

    def unstable_result(iters_done: int = 0) -> dict:
        return {
            "stable": False,
            "converged": False,
            "mode": "unstable",
            "iters": iters_done,
            "E_p": float("nan"),
            "E_MF": E_MF,
            "rel_dE": float("nan"),
            "Z": 0.0,
            "Z_MF": Z_MF,
            "N_ex": float("nan"),
            "N_MF": N_MF,
            "a0_inv": a0_inv,
            "state": None,
        }

    # Exact all-l Faddeev-Sylvester linear operator (also checks bare 3-body Efimov stability):
    d = eps_1b[:, None] + eps_1b[None, :]
    c_l = np.array([(l + 1.0) / math.sqrt((2 * l + 1.0) * (2 * l + 3.0)) for l in range(l_max)], dtype=np.float64)
    alpha = np.zeros((l_max + 1, Nk, Nk), dtype=np.float64)
    gamma = np.zeros((l_max + 1, Nk, Nk), dtype=np.float64)
    for l in range(l_max, 0, -1):
        gam = d if l == l_max else (d - kk_M * c_l[l] * alpha[l + 1])
        gamma[l] = gam
        alpha[l] = (kk_M * c_l[l - 1]) / gam
    G00 = 1.0 / (d - kk_M * c_l[0] * alpha[1]) if l_max >= 1 else (1.0 / d)

    w_uu = G00 @ (u_k * u_k)
    w_uv = G00 @ (u_k * v_k)
    w_vv = G00 @ (v_k * v_k)
    A11 = np.diag(1.0 + c_g * w_uu) + c_g * (u_k[:, None] * G00 * u_k[None, :])
    A12 = np.diag(c_g * w_uv) + c_g * (v_k[:, None] * G00 * u_k[None, :])
    A21 = np.diag(c_g * w_uv) + c_g * (u_k[:, None] * G00 * v_k[None, :])
    A22 = np.diag(1.0 + c_g * w_vv) + c_g * (v_k[:, None] * G00 * v_k[None, :])
    M_sys = np.block([[A11, A12], [A21, A22]])
    if np.min(np.linalg.eigvals(M_sys).real) <= 0.0:
        return unstable_result(0)
    M_inv = np.linalg.inv(M_sys)

    def solve_all_l(R_tilde: np.ndarray) -> np.ndarray:
        beta = np.zeros((l_max + 1, Nk, Nk), dtype=np.float64)
        for l in range(l_max, 0, -1):
            num = R_tilde[l] if l == l_max else (R_tilde[l] + kk_M * c_l[l] * beta[l + 1])
            beta[l] = num / gamma[l]
        rhs0 = R_tilde[0] + (kk_M * c_l[0] * beta[1] if l_max >= 1 else 0.0)
        R_scaled = rhs0 * G00
        pq = M_inv @ np.concatenate([R_scaled @ u_k, R_scaled @ v_k])
        p, q = pq[:Nk], pq[Nk:]
        x0 = R_scaled - c_g * (np.outer(u_k, p) + np.outer(p, u_k) + np.outer(v_k, q) + np.outer(q, v_k)) * G00
        x0 = 0.5 * (x0 + x0.T)
        out = np.empty_like(R_tilde)
        out[0] = x0
        for l in range(1, l_max + 1):
            xl = alpha[l] * out[l - 1] + beta[l]
            out[l] = 0.5 * (xl + xl.T)
        return out

    def xi_to_GF(xi_arr: np.ndarray):
        M_mat = eye[None, :, :] - np.matmul(xi_arr, xi_arr)
        M_mat = 0.5 * (M_mat + np.swapaxes(M_mat, -1, -2))
        try:
            L = np.linalg.cholesky(M_mat)
        except np.linalg.LinAlgError:
            return None
        Linv = np.linalg.solve(L, np.broadcast_to(eye, M_mat.shape))
        X = np.matmul(np.swapaxes(Linv, -1, -2), Linv)
        X = 0.5 * (X + np.swapaxes(X, -1, -2))
        G_arr = X - eye[None, :, :]
        F_arr = np.matmul(X, xi_arr)
        F_arr = 0.5 * (F_arr + np.swapaxes(F_arr, -1, -2))
        return G_arr, F_arr

    def solve_phi(G_arr: np.ndarray, F_arr: np.ndarray) -> np.ndarray | None:
        A_phi = V_phi_mat + (kk_M * (G_arr[1] - F_arr[1]) if l_max >= 1 else 0.0)
        A_phi = 0.5 * (A_phi + A_phi.T)
        diag_a = np.diag(A_phi)
        if np.any(diag_a <= 0.0):
            return None
        d_a = np.sqrt(diag_a)
        try:
            L_phi = np.linalg.cholesky(A_phi / np.outer(d_a, d_a))
        except np.linalg.LinAlgError:
            return None
        return np.linalg.solve(L_phi.T, np.linalg.solve(L_phi, -f_vec / d_a)) / d_a

    c_up = (np.arange(l_max, dtype=np.float64) + 1.0) / (2.0 * np.arange(l_max, dtype=np.float64) + 1.0)
    c_dn = np.arange(1, l_max + 1, dtype=np.float64) / (2.0 * np.arange(1, l_max + 1, dtype=np.float64) + 1.0)

    def eval_fields(phi_vec: np.ndarray, G_arr: np.ndarray, F_arr: np.ndarray):
        po = np.outer(phi_vec, phi_vec)
        G_tilde = G_arr.copy()
        G_tilde[0] += po
        F_tilde = F_arr.copy()
        F_tilde[0] += po
        E_mat = np.broadcast_to(diag_eps, (l_max + 1, Nk, Nk)).copy()
        E_mat[0] += V1
        D_mat = np.zeros((l_max + 1, Nk, Nk), dtype=np.float64)
        D_mat[0] += V2
        if l_max >= 1:
            E_mat[:-1] += c_up[:, None, None] * kk_M[None, :, :] * G_arr[1:]
            D_mat[:-1] -= c_up[:, None, None] * kk_M[None, :, :] * F_arr[1:]
            E_mat[1:] += c_dn[:, None, None] * kk_M[None, :, :] * G_tilde[:-1]
            D_mat[1:] -= c_dn[:, None, None] * kk_M[None, :, :] * F_tilde[:-1]
        return E_mat, D_mat

    if init is None:
        phi = phi_mf.copy()
        xi = np.zeros((l_max + 1, Nk, Nk), dtype=np.float64)
    else:
        phi = np.asarray(init[0], dtype=np.float64).copy()
        xi = np.asarray(init[1], dtype=np.float64).copy()

    gf = xi_to_GF(xi)
    if gf is None:
        return unstable_result(0)

    N_init = float(np.sum(phi * phi) + np.sum(mult * np.trace(gf[0], axis1=1, axis2=2)))
    converged = False
    mode = "faddeev"
    iters_total = 0

    # Phase 1: Fast all-l Faddeev–Sylvester fixed-point iteration for moderate clouds
    if N_init < 2.5:
        for it in range(100):
            iters_total += 1
            G, F = gf
            phi_new = solve_phi(G, F)
            if phi_new is None:
                break
            po = np.outer(phi_new, phi_new)
            G_tilde = G.copy()
            G_tilde[0] += po
            dF = F - xi
            dF_tilde = dF.copy()
            dF_tilde[0] += po
            F_tilde = F.copy()
            F_tilde[0] += po

            dE_q = np.zeros((l_max + 1, Nk, Nk), dtype=np.float64)
            D_full = np.zeros((l_max + 1, Nk, Nk), dtype=np.float64)
            rhs_F = np.zeros((l_max + 1, Nk, Nk), dtype=np.float64)
            D_full[0] += V2
            rhs_F[0] -= V2
            if l_max >= 1:
                dE_q[:-1] += c_up[:, None, None] * kk_M[None, :, :] * G[1:]
                D_full[:-1] -= c_up[:, None, None] * kk_M[None, :, :] * F[1:]
                rhs_F[:-1] += c_up[:, None, None] * kk_M[None, :, :] * dF[1:]
                dE_q[1:] += c_dn[:, None, None] * kk_M[None, :, :] * G_tilde[:-1]
                D_full[1:] -= c_dn[:, None, None] * kk_M[None, :, :] * F_tilde[:-1]
                rhs_F[1:] += c_dn[:, None, None] * kk_M[None, :, :] * dF_tilde[:-1]

            R = rhs_F - (np.matmul(dE_q, xi) + np.matmul(xi, dE_q) + np.matmul(np.matmul(xi, D_full), xi))
            R = 0.5 * (R + np.swapaxes(R, -1, -2))
            xi_new = solve_all_l(sqrt_mult[:, None, None] * R) / sqrt_mult[:, None, None]

            err = max(float(np.max(np.abs(phi_new - phi))), float(np.max(np.abs(xi_new - xi))))
            gf_new = xi_to_GF(xi_new)
            if gf_new is None:
                break
            N_new = float(np.sum(phi_new * phi_new) + np.sum(mult * np.trace(gf_new[0], axis1=1, axis2=2)))
            if not np.isfinite(N_new) or N_new > 3.5:
                phi, xi, gf = phi_new, xi_new, gf_new
                break
            phi, xi, gf = phi_new, xi_new, gf_new
            if err < tol:
                converged = True
                break

    # Phase 2: Batched Red–Black Iterated Bogoliubov for strongly correlated clouds near a*
    if not converged:
        mode = "bogoliubov"
        if init is not None and N_init >= 2.5:
            phi = np.asarray(init[0], dtype=np.float64).copy()
            xi = np.asarray(init[1], dtype=np.float64).copy()
            gf = xi_to_GF(xi)
            if gf is None:
                return unstable_result(iters_total)
        G, F = gf
        even_idx = np.arange(0, l_max + 1, 2)
        odd_idx = np.arange(1, l_max + 1, 2)
        for it in range(max_iter):
            iters_total += 1
            phi_new = solve_phi(G, F)
            if phi_new is None:
                return unstable_result(iters_total)
            G_new = G.copy()
            F_new = F.copy()
            xi_new = xi.copy()
            for idx_set in (even_idx, odd_idx):
                if idx_set.size == 0:
                    continue
                E_mat, D_mat = eval_fields(phi_new, G_new, F_new)
                xi_sub = _batched_harmonic_xi_svd(E_mat[idx_set], D_mat[idx_set])
                if xi_sub is None:
                    return unstable_result(iters_total)
                M_sub = eye[None, :, :] - np.matmul(xi_sub, xi_sub)
                M_sub = 0.5 * (M_sub + np.swapaxes(M_sub, -1, -2))
                try:
                    L_sub = np.linalg.cholesky(M_sub)
                except np.linalg.LinAlgError:
                    return unstable_result(iters_total)
                Linv_sub = np.linalg.solve(L_sub, np.broadcast_to(eye, M_sub.shape))
                X_sub = np.matmul(np.swapaxes(Linv_sub, -1, -2), Linv_sub)
                X_sub = 0.5 * (X_sub + np.swapaxes(X_sub, -1, -2))
                xi_new[idx_set] = xi_sub
                G_new[idx_set] = X_sub - eye[None, :, :]
                F_sub = np.matmul(X_sub, xi_sub)
                F_new[idx_set] = 0.5 * (F_sub + np.swapaxes(F_sub, -1, -2))

            N_old = float(np.sum(phi * phi) + np.sum(mult * np.trace(G, axis1=1, axis2=2)))
            N_new = float(np.sum(phi_new * phi_new) + np.sum(mult * np.trace(G_new, axis1=1, axis2=2)))
            if not np.isfinite(N_new) or N_new > 1e3:
                return unstable_result(iters_total)
            dphi = float(np.max(np.abs(phi_new - phi)))
            dN = abs(N_new - N_old) / max(1.0, N_new)
            phi, xi, G, F = phi_new, xi_new, G_new, F_new
            if dphi < max(1e-6, tol) and dN < max(1e-7, tol):
                converged = True
                break
        gf = (G, F)

    if not converged:
        return unstable_result(iters_total)

    G, F = gf
    phi_outer = np.outer(phi, phi)
    G_tilde = G.copy()
    G_tilde[0] += phi_outer
    F_tilde = F.copy()
    F_tilde[0] += phi_outer
    ls_arr = np.arange(l_max, dtype=np.float64) + 1.0
    E_p = float(
        g * float(n0)
        + 2.0 * np.dot(f_vec, phi)
        + np.sum(eps_1b * phi * phi)
        + np.sum(mult[:, None] * eps_1b[None, :] * np.diagonal(G, axis1=1, axis2=2))
        + np.sum(V1 * (phi_outer + G[0]))
        + np.sum(V2 * (phi_outer + F[0]))
        + (
            np.sum(ls_arr[:, None, None] * kk_M[None, :, :] * (G_tilde[:-1] * G[1:] - F_tilde[:-1] * F[1:]))
            if l_max >= 1
            else 0.0
        )
    )
    N_ex = float(np.sum(phi * phi) + np.sum(mult * np.trace(G, axis1=1, axis2=2)))
    logZ = -float(phi @ ((eye - xi[0]) @ phi))
    _, ld = np.linalg.slogdet(eye[None, :, :] - np.matmul(xi, xi))
    logZ += 0.5 * float(np.sum(mult * ld))
    Z = float(math.exp(max(logZ, -700.0)))
    return {
        "stable": True,
        "converged": True,
        "mode": mode,
        "iters": iters_total,
        "E_p": E_p,
        "E_MF": E_MF,
        "rel_dE": (E_p - E_MF) / E_MF if E_MF != 0.0 else 0.0,
        "Z": Z,
        "Z_MF": Z_MF,
        "N_ex": N_ex,
        "N_MF": N_MF,
        "a0_inv": a0_inv,
        "state": (phi, xi),
        "G": G,
        "F": F,
    }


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
    """Locate the polaronic instability `a*(n_0)` by warm-started continuation + bisection."""
    a_cur = float(a_start)
    prev_state = None
    last_ok = None
    last_a = a_start
    while a_cur >= a_min:
        res = solve_bose_polaron(M_over_m, a_cur, n0, a_B, grid, l_max=l_max, m=m, init=prev_state)
        if res["stable"]:
            prev_state = res["state"]
            last_ok = res
            last_a = a_cur
            a_cur -= coarse_step
        else:
            break
    if last_ok is None:
        return {"a_star": float("nan"), "last_stable": None}

    hi = last_a
    lo = max(a_min, last_a - coarse_step)
    for _ in range(refine_steps):
        mid = 0.5 * (lo + hi)
        res = solve_bose_polaron(M_over_m, mid, n0, a_B, grid, l_max=l_max, m=m, init=prev_state)
        if res["stable"]:
            hi = mid
            prev_state = res["state"]
            last_ok = res
        else:
            lo = mid
    return {"a_star": hi, "last_stable": last_ok}


# ---------------------------------------------------------------------------
# Model B: Beyond-Bogoliubov Analytical Landau Model (2306.09075 Sec. 6)
# ---------------------------------------------------------------------------


_GAUSSIAN_REPULSION_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _aB_over_LU_numerov(mU_arr: np.ndarray, xmax: float = 6.5, nsteps: int = 400) -> np.ndarray:
    """Solve `u''(x) = (mU / 2) exp(-x^2) u(x)` via vectorized 4th-order Numerov to extract `a_B / L_U`."""
    alpha = 0.5 * np.asarray(mU_arr, dtype=np.float64)
    h = xmax / nsteps
    xs = np.linspace(0.0, xmax, nsteps + 1)
    f = alpha[:, None] * np.exp(-xs[None, :] ** 2)
    u = np.zeros_like(f)
    u[:, 1] = h + alpha * (h**3) / 6.0 + alpha * (alpha - 2.0) * (h**5) / 120.0
    h2_12 = h * h / 12.0
    for i in range(1, nsteps):
        u[:, i + 1] = (
            (2.0 + 10.0 * h2_12 * f[:, i]) * u[:, i] - (1.0 - h2_12 * f[:, i - 1]) * u[:, i - 1]
        ) / (1.0 - h2_12 * f[:, i + 1])
    up = (u[:, -1] - u[:, -2]) / h
    xmid = xmax - 0.5 * h
    umid = 0.5 * (u[:, -1] + u[:, -2])
    return xmid - umid / up


def gaussian_repulsion_mU(aB_over_LU: float | np.ndarray) -> float | np.ndarray:
    """Exact bare coupling `m * U` reproducing s-wave scattering length `a_B` for `V_BB(r) = (U/(2 L_U^2)) exp(-r^2/L_U^2)`."""
    global _GAUSSIAN_REPULSION_CACHE
    if _GAUSSIAN_REPULSION_CACHE is None:
        mU_grid = np.concatenate([[0.0], np.geomspace(1e-5, 2500.0, 2500)])
        ratio_grid = _aB_over_LU_numerov(mU_grid)
        _GAUSSIAN_REPULSION_CACHE = (ratio_grid, mU_grid)
    ratio_grid, mU_grid = _GAUSSIAN_REPULSION_CACHE
    val = np.interp(aB_over_LU, ratio_grid, mU_grid)
    if np.ndim(aB_over_LU) == 0:
        return float(val)
    return val


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class LandauBosePolaron:
    """Beyond-Bogoliubov analytical Landau model for strong-coupling Bose polarons (2306.09075 Sec. 6).

    Uses the single-Gaussian-per-angular-momentum (`l = 0, 1`) Ansatz with optimized exponents
    `sigma_0 = sigma_phi = 5 sigma_g`, `sigma_1 = (15/2) sigma_g`, and the dimensionally verified
    coefficients from Eqs. (10)–(29) & Appendix C (correcting the three print typos in the arXiv TeX:
    `T_L^2 -> T_L` in `Y_L` and `B_1`, `sigma_0^2` in the numerator of `U_{10}`, and the `S_0` factor
    in Eq. (29); also including both `G_1` contractions `U'_{10} + U_{10}` in `B_1`).
    """

    M: Array
    m: Array
    sigma_g: Array
    L_U: Array
    U: Array  # bare repulsive coupling strength in V_BB(r) = U / (2 L_U^2) exp(-r^2 / L_U^2)

    @classmethod
    def create(
        cls,
        M_over_m: float,
        aB_over_LU: float = 0.0,
        *,
        L_U: float = 2.0,
        sigma_g: float = 1.0,
        m: float = 1.0,
        U: float | None = None,
    ) -> "LandauBosePolaron":
        m_val = float(m)
        if U is None:
            U_val = float(gaussian_repulsion_mU(float(aB_over_LU))) / m_val if aB_over_LU > 0.0 else 0.0
        else:
            U_val = float(U)
        return cls(
            M=jnp.asarray(float(M_over_m) * m_val, dtype=jnp.float64),
            m=jnp.asarray(m_val, dtype=jnp.float64),
            sigma_g=jnp.asarray(float(sigma_g), dtype=jnp.float64),
            L_U=jnp.asarray(float(L_U), dtype=jnp.float64),
            U=jnp.asarray(U_val, dtype=jnp.float64),
        )

    def _constants(self) -> dict[str, Array]:
        mu_r = (self.m * self.M) / (self.m + self.M)
        sg = self.sigma_g
        s0 = 5.0 * sg
        s1 = 7.5 * sg
        LU = self.L_U
        U = self.U

        S0 = jnp.sqrt(jnp.pi) / (4.0 * (2.0 * s0) ** 1.5)
        S1 = 3.0 * jnp.sqrt(jnp.pi) / (8.0 * (2.0 * s1) ** 2.5)
        T0 = 3.0 * jnp.sqrt(jnp.pi) / (16.0 * mu_r * (2.0 * s0) ** 2.5)
        T1 = 15.0 * jnp.sqrt(jnp.pi) / (32.0 * mu_r * (2.0 * s1) ** 3.5)
        V0 = 1.0 / (4.0 * jnp.sqrt(2.0 * jnp.pi * (sg + s0) ** 3))
        TL = 3.0 * jnp.pi / (64.0 * self.M * (s0 + s1) ** 5)

        U00 = (U * jnp.pi * LU / (256.0 * s0**3)) * (LU * LU + 4.0 * s0) ** (-1.5)
        U10 = (3.0 * U * jnp.pi * LU * s0 * s0 / 16.0) * (
            LU * LU * (s0 + s1) ** 2 + 8.0 * s0 * s1 * s1 + 8.0 * s1 * s0 * s0
        ) ** (-2.5)
        U10p = (
            (3.0 * U * jnp.pi * LU / (1024.0 * (s0**1.5) * (s1**2.5)))
            * (LU * LU + 2.0 * s0)
            * (LU * LU + 2.0 * s0 + 2.0 * s1) ** (-2.5)
        )
        U11 = (
            (3.0 * U * jnp.pi * LU / (256.0 * s1**5))
            * (LU * LU + 4.0 * s1) ** (-3.5)
            * (s1 * s1 + (LU * LU + 2.0 * s1) ** 2 / 16.0)
        )
        return {
            "mu_r": mu_r,
            "s0": s0,
            "s1": s1,
            "S0": S0,
            "S1": S1,
            "T0": T0,
            "T1": T1,
            "V0": V0,
            "TL": TL,
            "U00": U00,
            "U10": U10,
            "U10p": U10p,
            "U11": U11,
        }

    @property
    def mu_r(self) -> Array:
        return (self.m * self.M) / (self.m + self.M)

    @property
    def S0(self) -> Array:
        return self._constants()["S0"]

    @property
    def a_eff_minus_zero_U(self) -> Array:
        """Zero-repulsion analytical Efimov threshold `a_{eff,-}` (2306.09075 Eq. (19))."""
        c = self._constants()
        return (c["T0"] * c["mu_r"] / (2.0 * jnp.pi * c["V0"] ** 2)) * (
            1.0 - 4.0 * c["S1"] * c["T1"] * c["S0"] * c["T0"] / (3.0 * c["TL"] ** 2)
        )

    @property
    def a_eff_minus(self) -> Array:
        """Repulsion-shifted Efimov breakdown threshold `a_{eff,-}(U)` (2306.09075 Eq. (28))."""
        c = self._constants()
        Y1 = 2.0 * c["S1"] * c["T1"] + 3.0 * c["U11"]
        YL = c["TL"] - c["U10"]
        denom = 3.0 * YL * YL - Y1 * c["U00"]
        val = (c["T0"] * c["mu_r"] / (2.0 * jnp.pi * c["V0"] ** 2)) * (
            1.0 - 2.0 * c["S0"] * c["T0"] * Y1 / denom
        )
        return jnp.where(denom > 0.0, val, jnp.inf)

    def coupling_g(self, a_eff: float | Array) -> Array:
        """Effective separable coupling `g(a_eff)` from Eq. (16)."""
        c = self._constants()
        return 1.0 / (c["mu_r"] / (2.0 * jnp.pi * a_eff) - c["V0"] ** 2 / c["T0"])

    def energy_coherent(self, phi_norm: Array, a_eff: float | Array, n0: float | Array) -> Array:
        """Coherent-state quadratic energy functional `E_coh(phi_norm)` (2306.09075 Fig. 9 dashed)."""
        c = self._constants()
        phi = jnp.asarray(phi_norm, dtype=jnp.float64) / jnp.sqrt(c["S0"])
        g = self.coupling_g(a_eff)
        return g * n0 + 2.0 * g * c["V0"] * jnp.sqrt(n0) * phi + (c["T0"] + g * c["V0"] ** 2) * phi * phi

    def energy_zero_repulsion(self, phi_norm: Array, a_eff: float | Array, n0: float | Array) -> Array:
        """Quartic Landau energy functional for `U = 0` (2306.09075 Eq. (20), Fig. 9 solid)."""
        c = self._constants()
        phi = jnp.asarray(phi_norm, dtype=jnp.float64) / jnp.sqrt(c["S0"])
        g = self.coupling_g(a_eff)
        a_m = self.a_eff_minus_zero_U
        quad = g * n0 + 2.0 * g * c["V0"] * jnp.sqrt(n0) * phi + (c["T0"] + g * c["V0"] ** 2) * phi * phi
        quart = -(c["mu_r"] * c["S0"] * c["T0"] ** 2 * phi**4) / (2.0 * jnp.pi * c["V0"] ** 2 * (a_eff - a_m))
        return quad + quart

    def critical_density_zero_repulsion(self, a_eff: float | Array) -> Array:
        """Exact `U = 0` critical density `n_{0,c}(a_eff)` (2306.09075 Eq. (21))."""
        c = self._constants()
        a_m = self.a_eff_minus_zero_U
        return (
            c["T0"]
            * c["mu_r"]
            * (a_eff - a_m)
            / (27.0 * jnp.pi * c["S0"] * a_eff * a_eff * (1.0 - 2.0 * jnp.pi * c["V0"] ** 2 * a_eff / (c["mu_r"] * c["T0"])))
        )

    def energy(self, phi_norm: Array, a_eff: float | Array, n0: float | Array) -> Array:
        """Repulsion-stabilized Landau energy functional `E(phi_norm)` (2306.09075 Eqs. (23)–(29), Figs. 10–12).

        Here `phi_norm = phi * sqrt(S_0)` is the dimensionless normalized order parameter.
        """
        c = self._constants()
        phi = jnp.asarray(phi_norm, dtype=jnp.float64) / jnp.sqrt(c["S0"])
        phi2 = phi * phi
        g = self.coupling_g(a_eff)
        Y0 = 2.0 * c["S0"] * (c["T0"] + g * c["V0"] ** 2) + c["U00"]
        Y1 = 2.0 * c["S1"] * c["T1"] + 3.0 * c["U11"]
        YL = c["TL"] - c["U10"]
        B1 = Y1 + 2.0 * c["S1"] * (c["U10p"] + c["U10"] + c["TL"]) * phi2
        A0 = Y0 + 4.0 * c["S0"] * c["U00"] * phi2
        xi0 = (3.0 * YL * YL - B1 * c["U00"]) * phi2 / (A0 * B1 - 3.0 * YL * YL)
        return (
            g * n0
            + 2.0 * g * c["V0"] * jnp.sqrt(n0) * phi
            + (c["T0"] + g * c["V0"] ** 2) * phi2
            - c["S0"] * (c["T0"] + g * c["V0"] ** 2 + 2.0 * c["U00"] * phi2) * xi0 * phi2
        )

    def _constants_float(self) -> dict[str, float]:
        """Pure-Python float constants for fast CPU landscape & phase-boundary sweeps (zero JAX dispatch overhead)."""
        m = float(self.m)
        M = float(self.M)
        mu_r = (m * M) / (m + M)
        sg = float(self.sigma_g)
        s0 = 5.0 * sg
        s1 = 7.5 * sg
        LU = float(self.L_U)
        U = float(self.U)
        sqrt_pi = math.sqrt(math.pi)
        S0 = sqrt_pi / (4.0 * (2.0 * s0) ** 1.5)
        S1 = 3.0 * sqrt_pi / (8.0 * (2.0 * s1) ** 2.5)
        T0 = 3.0 * sqrt_pi / (16.0 * mu_r * (2.0 * s0) ** 2.5)
        T1 = 15.0 * sqrt_pi / (32.0 * mu_r * (2.0 * s1) ** 3.5)
        V0 = 1.0 / (4.0 * math.sqrt(2.0 * math.pi * (sg + s0) ** 3))
        TL = 3.0 * math.pi / (64.0 * M * (s0 + s1) ** 5)
        U00 = (U * math.pi * LU / (256.0 * s0**3)) * (LU * LU + 4.0 * s0) ** (-1.5)
        U10 = (3.0 * U * math.pi * LU * s0 * s0 / 16.0) * (
            LU * LU * (s0 + s1) ** 2 + 8.0 * s0 * s1 * s1 + 8.0 * s1 * s0 * s0
        ) ** (-2.5)
        U10p = (
            (3.0 * U * math.pi * LU / (1024.0 * (s0**1.5) * (s1**2.5)))
            * (LU * LU + 2.0 * s0)
            * (LU * LU + 2.0 * s0 + 2.0 * s1) ** (-2.5)
        )
        U11 = (
            (3.0 * U * math.pi * LU / (256.0 * s1**5))
            * (LU * LU + 4.0 * s1) ** (-3.5)
            * (s1 * s1 + (LU * LU + 2.0 * s1) ** 2 / 16.0)
        )
        Y1 = 2.0 * S1 * T1 + 3.0 * U11
        YL = TL - U10
        denom_am = 3.0 * YL * YL - Y1 * U00
        a_m = (T0 * mu_r / (2.0 * math.pi * V0 * V0)) * (1.0 - 2.0 * S0 * T0 * Y1 / denom_am) if denom_am > 0.0 else float("inf")
        return {
            "mu_r": mu_r,
            "S0": S0,
            "S1": S1,
            "T0": T0,
            "T1": T1,
            "V0": V0,
            "TL": TL,
            "U00": U00,
            "U10": U10,
            "U10p": U10p,
            "U11": U11,
            "Y1": Y1,
            "YL": YL,
            "a_m": a_m,
        }

    def analyze_landscape(
        self,
        a_eff: float,
        n0: float,
        *,
        phi_norm_max: float = 8.0,
        n_grid: int = 1600,
        _c: dict[str, float] | None = None,
    ) -> dict[str, float | bool | str]:
        """Classify stationary minima of `E(phi_norm)` at `(a_eff, n0)` into polaron / double-well / cluster."""
        c = self._constants_float() if _c is None else _c
        a_m = c["a_m"]
        if math.isfinite(a_m) and a_m < 0.0 and float(a_eff) <= a_m:
            return {
                "valid": False,
                "is_double_well": False,
                "ground_phase": "invalid",
                "phi_polaron": float("nan"),
                "E_polaron": float("nan"),
                "phi_cluster": float("nan"),
                "E_cluster": float("nan"),
                "E_ground": float("nan"),
            }
        g = 1.0 / (c["mu_r"] / (2.0 * math.pi * float(a_eff)) - c["V0"] * c["V0"] / c["T0"])
        Y0 = 2.0 * c["S0"] * (c["T0"] + g * c["V0"] * c["V0"]) + c["U00"]
        Y1 = c["Y1"]
        YL = c["YL"]

        xs_fine = np.linspace(0.0, min(4.0, float(phi_norm_max)), int(0.65 * n_grid) + 1)
        if float(phi_norm_max) > 4.0:
            xs_tail = np.geomspace(4.0, max(25.0, float(phi_norm_max)), int(0.35 * n_grid) + 1)[1:]
            xs = np.concatenate([xs_fine, xs_tail])
        else:
            xs = xs_fine
        phi = xs / math.sqrt(c["S0"])
        phi2 = phi * phi
        B1 = Y1 + 2.0 * c["S1"] * (c["U10p"] + c["U10"] + c["TL"]) * phi2
        A0 = Y0 + 4.0 * c["S0"] * c["U00"] * phi2
        denom = A0 * B1 - 3.0 * YL * YL
        if np.any(denom <= 0.0):
            return {
                "valid": False,
                "is_double_well": False,
                "ground_phase": "invalid",
                "phi_polaron": float("nan"),
                "E_polaron": float("nan"),
                "phi_cluster": float("nan"),
                "E_cluster": float("nan"),
                "E_ground": float("nan"),
            }
        xi0 = (3.0 * YL * YL - B1 * c["U00"]) * phi2 / denom
        E = (
            g * float(n0)
            + 2.0 * g * c["V0"] * math.sqrt(float(n0)) * phi
            + (c["T0"] + g * c["V0"] * c["V0"]) * phi2
            - c["S0"] * (c["T0"] + g * c["V0"] * c["V0"] + 2.0 * c["U00"] * phi2) * xi0 * phi2
        )
        dE = np.diff(E)
        mins = np.where((dE[:-1] < 0.0) & (dE[1:] > 0.0))[0] + 1
        if mins.size == 0:
            return {
                "valid": True,
                "is_double_well": False,
                "ground_phase": "unstable",
                "phi_polaron": float("nan"),
                "E_polaron": float("nan"),
                "phi_cluster": float("nan"),
                "E_cluster": float("nan"),
                "E_ground": float(E[-1]),
            }

        def refine_min(idx: int) -> tuple[float, float]:
            x0, x1 = xs[idx - 1], xs[idx]
            y0, y1, y2 = E[idx - 1], E[idx], E[idx + 1]
            denom_p = y0 - 2.0 * y1 + y2
            dx = x1 - x0
            x_star = x1 + 0.5 * dx * (y0 - y2) / denom_p if abs(denom_p) > 1e-30 else x1
            y_star = y1 - 0.125 * (y0 - y2) ** 2 / denom_p if abs(denom_p) > 1e-30 else y1
            return float(x_star), float(y_star)

        if mins.size >= 2:
            xp, Ep = refine_min(int(mins[0]))
            xc, Ec = refine_min(int(mins[-1]))
            phase = "polaron" if Ep <= Ec else "cluster"
            return {
                "valid": True,
                "is_double_well": True,
                "ground_phase": phase,
                "phi_polaron": xp,
                "E_polaron": Ep,
                "phi_cluster": xc,
                "E_cluster": Ec,
                "E_ground": min(Ep, Ec),
            }

        x0, E0 = refine_min(int(mins[0]))
        return {
            "valid": True,
            "is_double_well": False,
            "ground_phase": "polaron" if x0 < 0.5 else "cluster",
            "phi_polaron": x0,
            "E_polaron": E0,
            "phi_cluster": x0,
            "E_cluster": E0,
            "E_ground": E0,
        }

    def phase_boundaries(
        self,
        n0: float,
        *,
        inv_a_min: float = -0.25,
        inv_a_max: float = -0.02,
        n_scan: int = 120,
        phi_norm_max: float = 8.0,
    ) -> dict[str, float | bool]:
        """Locate the first-order transition and polaronic instability `1 / a_eff` at fixed `(U, n0)`."""
        c = self._constants_float()
        a_m = c["a_m"]
        inv_a_m = (1.0 / a_m) if (math.isfinite(a_m) and a_m < 0.0) else float("nan")
        hi_lim = min(inv_a_max, inv_a_m - 1e-4) if math.isfinite(inv_a_m) else inv_a_max
        if hi_lim <= inv_a_min:
            return {
                "has_first_order": False,
                "inv_a_first_order": float("nan"),
                "inv_a_instability": float("nan"),
                "inv_a_minus": inv_a_m,
            }

        # Vectorized 2D scan over (inv_a, phi_norm) with dense core [0, 4] + geometric tail [4, 30] for small U!
        grid_inva = np.linspace(inv_a_min, hi_lim, int(n_scan))
        xs = np.concatenate([np.linspace(0.0, 4.0, 481), np.geomspace(4.0, max(30.0, float(phi_norm_max)), 241)[1:]])
        phi = xs / math.sqrt(c["S0"])
        phi2 = phi * phi
        B1 = c["Y1"] + 2.0 * c["S1"] * (c["U10p"] + c["U10"] + c["TL"]) * phi2  # (Nx,)
        g_vec = 1.0 / (c["mu_r"] * grid_inva / (2.0 * math.pi) - c["V0"] * c["V0"] / c["T0"])  # (Na,)
        Y0_vec = 2.0 * c["S0"] * (c["T0"] + g_vec * c["V0"] * c["V0"]) + c["U00"]  # (Na,)
        A0 = Y0_vec[:, None] + 4.0 * c["S0"] * c["U00"] * phi2[None, :]  # (Na, Nx)
        YL2_3 = 3.0 * c["YL"] * c["YL"]
        denom = A0 * B1[None, :] - YL2_3
        valid_row = np.all(denom > 0.0, axis=1)
        safe_denom = np.where(valid_row[:, None], denom, 1.0)
        xi0 = (YL2_3 - B1[None, :] * c["U00"]) * phi2[None, :] / safe_denom
        T_gV2 = c["T0"] + g_vec * c["V0"] * c["V0"]
        E_2d = (
            g_vec[:, None] * float(n0)
            + 2.0 * g_vec[:, None] * c["V0"] * math.sqrt(float(n0)) * phi[None, :]
            + T_gV2[:, None] * phi2[None, :]
            - c["S0"] * (T_gV2[:, None] + 2.0 * c["U00"] * phi2[None, :]) * xi0 * phi2[None, :]
        )
        dE = np.diff(E_2d, axis=1)
        is_min = (dE[:, :-1] < 0.0) & (dE[:, 1:] > 0.0)  # (Na, Nx-2)
        n_mins = np.sum(is_min, axis=1)
        dw_idx = np.where(valid_row & (n_mins >= 2))[0]

        if dw_idx.size == 0:
            return {
                "has_first_order": False,
                "inv_a_first_order": float("nan"),
                "inv_a_instability": float("nan"),
                "inv_a_minus": inv_a_m,
            }

        # Instability = last double-well inv_a, refined by bisection
        last_i = int(dw_idx[-1])
        inva_inst_lo = float(grid_inva[last_i])
        step = float(grid_inva[1] - grid_inva[0])
        inva_inst_hi = min(hi_lim, inva_inst_lo + step)
        for _ in range(14):
            mid = 0.5 * (inva_inst_lo + inva_inst_hi)
            info = self.analyze_landscape(1.0 / mid, n0, phi_norm_max=phi_norm_max, n_grid=1200, _c=c)
            if info["valid"] and info["is_double_well"]:
                inva_inst_lo = mid
            else:
                inva_inst_hi = mid
        inv_a_instab = 0.5 * (inva_inst_lo + inva_inst_hi)

        # First-order transition = where E_cluster - E_polaron crosses 0 inside dw_idx
        diffs = []
        for idx_row in dw_idx:
            m_pos = np.where(is_min[idx_row])[0] + 1
            diffs.append(float(E_2d[idx_row, m_pos[-1]] - E_2d[idx_row, m_pos[0]]))
        inv_a_1st = float("nan")
        for k_i in range(len(dw_idx) - 1):
            if diffs[k_i] >= 0.0 and diffs[k_i + 1] <= 0.0:
                lo_1 = float(grid_inva[dw_idx[k_i]])
                hi_1 = float(grid_inva[dw_idx[k_i + 1]])
                for _ in range(14):
                    mid = 0.5 * (lo_1 + hi_1)
                    info = self.analyze_landscape(1.0 / mid, n0, phi_norm_max=phi_norm_max, n_grid=1200, _c=c)
                    if info["valid"] and info["is_double_well"] and (info["E_cluster"] - info["E_polaron"]) > 0.0:
                        lo_1 = mid
                    else:
                        hi_1 = mid
                inv_a_1st = 0.5 * (lo_1 + hi_1)
                break
        if math.isnan(inv_a_1st) and diffs[0] <= 0.0:
            inv_a_1st = float(grid_inva[dw_idx[0]])

        return {
            "has_first_order": True,
            "inv_a_first_order": inv_a_1st,
            "inv_a_instability": inv_a_instab,
            "inv_a_minus": inv_a_m,
        }

    @classmethod
    def critical_point(
        cls,
        M_over_m: float,
        n0: float,
        *,
        L_U: float = 2.0,
        sigma_g: float = 1.0,
        m: float = 1.0,
        aB_lo: float = 0.01,
        aB_hi: float = 1.5,
        tol: float = 2e-3,
    ) -> dict[str, float]:
        """Locate the second-order critical endpoint `(a_B / L_U, sqrt(sigma_g) / a_eff)` (2306.09075 Figs. 11–12)."""
        lo, hi = float(aB_lo), float(aB_hi)
        model_lo = cls.create(M_over_m, lo, L_U=L_U, sigma_g=sigma_g, m=m)
        b_lo = model_lo.phase_boundaries(n0)
        if not b_lo["has_first_order"]:
            return {"aB_over_LU_crit": 0.0, "inv_a_crit": float("nan")}

        last_inva = float(b_lo["inv_a_instability"])
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            mod = cls.create(M_over_m, mid, L_U=L_U, sigma_g=sigma_g, m=m)
            b = mod.phase_boundaries(n0, n_scan=100)
            if b["has_first_order"]:
                lo = mid
                last_inva = float(b["inv_a_instability"])
            else:
                hi = mid
            if hi - lo <= tol:
                break
        return {
            "aB_over_LU_crit": 0.5 * (lo + hi),
            "inv_a_crit": last_inva * math.sqrt(float(sigma_g)),
        }


__all__ = [
    "LandauBosePolaron",
    "SphericalBosePolaron",
    "SphericalMomentumGrid",
    "efimov_trimer_energy",
    "efimov_trimer_threshold",
    "find_polaron_instability_a",
    "gaussian_repulsion_mU",
    "solve_bose_polaron",
    "solve_vacuum_cluster",
    "vacuum_cluster_critical_a",
]
