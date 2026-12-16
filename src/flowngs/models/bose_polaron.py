r"""Continuum Lee–Low–Pines Bose polaron, Efimov clusters, and beyond-Bogoliubov phase diagrams.

Implements reusable spherical-wave Gaussian-state solvers, finite-range beyond-Bogoliubov
models (`CS` / `GS` / `0–1–2 DE`), zero-density tangent-space verification
($T_0\mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$), and analytical
Landau models for:

- Christianen, Cirac & Schmidt, *From Efimov physics to the Bose polaron using Gaussian states*,
  *Phys. Rev. A* **105**, 053302 (2022), [`arXiv:2108.03175`](https://arxiv.org/abs/2108.03175).
- Christianen, Cirac & Schmidt, *Phase diagram for strong-coupling Bose polarons*,
  *SciPost Phys.* **16**, 067 (2024), [`arXiv:2306.09075`](https://arxiv.org/abs/2306.09075).

All `src/` primitives use pure JAX + NumPy (zero SciPy/external solver dependencies).
Use `with jax.enable_x64():` for continuum radial quadratures and high-precision thresholds.
"""

from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..quadrature import QuadratureGrid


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
    def gauss_legendre(cls, n_k: int, cutoff: float = 1.0) -> "SphericalMomentumGrid":
        r"""Single-panel Gauss–Legendre quadrature on $[0, \Lambda]$ (`cutoff`)."""
        grid = QuadratureGrid.gauss_legendre(int(n_k), 0.0, float(cutoff))
        return cls(
            k=jnp.asarray(grid.nodes, dtype=jnp.float64),
            w=jnp.asarray(grid.weights, dtype=jnp.float64),
            cutoff=float(cutoff),
        )

    @classmethod
    def piecewise_gauss_legendre(
        cls,
        cutoff: float = 1.0,
        breakpoints: tuple[float, ...] | list[float] | None = None,
        n_per_segment: int = 6,
    ) -> "SphericalMomentumGrid":
        r"""Composite Gauss–Legendre grid on logarithmically graded segments of $[0, \Lambda]$.

        Satisfies $\sum_i w_i = \Lambda$ (`cutoff`) to machine precision while simultaneously resolving
        infrared healing-length scales ($k \sim 10^{-5}\Lambda$) and UV cutoff physics ($k \sim \Lambda$).
        """
        if breakpoints is None:
            breakpoints = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0)
        scaled_bp = [float(frac) * float(cutoff) for frac in breakpoints]
        counts = [int(n_per_segment)] * (len(scaled_bp) - 1)
        grid = QuadratureGrid.composite_gauss_legendre(scaled_bp, counts)
        return cls(
            k=jnp.asarray(grid.nodes, dtype=jnp.float64),
            w=jnp.asarray(grid.weights, dtype=jnp.float64),
            cutoff=float(cutoff),
        )

    @classmethod
    def log_mapped(
        cls,
        n_k: int,
        cutoff: float = 1.0,
        k_min: float = 1e-4,
    ) -> "SphericalMomentumGrid":
        r"""Smooth exponential-mapped Gauss–Legendre grid $k(t) = \Lambda (e^{\alpha t} - 1) / (e^\alpha - 1)$."""
        grid = QuadratureGrid.log_gauss_legendre(
            int(n_k), 0.0, float(cutoff), shift=-float(k_min)
        )
        return cls(
            k=jnp.asarray(grid.nodes, dtype=jnp.float64),
            w=jnp.asarray(grid.weights, dtype=jnp.float64),
            cutoff=float(cutoff),
        )


# ---------------------------------------------------------------------------
# Model A: Spherical-wave Bogoliubov LLP Bose Polaron (2108.03175)
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class SphericalBosePolaron:
    r"""Spherical-wave Bogoliubov + quartic Lee–Low–Pines Bose polaron Hamiltonian (`2108.03175`).

    Operates on spherically symmetric real Gaussian states parameterized by:

    - `phi`: shape `(Nk,)` coherent displacement in $\ell = 0, m = 0$,
    - `G`: shape `(l_max + 1, Nk, Nk)` real symmetric normal correlations $G^{(\ell)}_{ij} = \langle \delta b^\dagger \delta b\rangle$,
    - `F`: shape `(l_max + 1, Nk, Nk)` real symmetric anomalous correlations $F^{(\ell)}_{ij} = (-1)^m \langle \delta b\, \delta b\rangle$.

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
        r"""Bogoliubov dispersion $\omega_k = \sqrt{k^4/(4 m^2) + g_B n_0 k^2 / m}$."""
        k = self.grid.k
        return jnp.sqrt(k**4 / (4.0 * self.m**2) + self.g_B * self.n0 * k**2 / self.m)

    @property
    def W_k(self) -> Array:
        r"""Bogoliubov coherence factor $W_k = k / \sqrt{2 m \omega_k}$."""
        return self.grid.k / jnp.sqrt(2.0 * self.m * self.omega_k)

    @property
    def eps_1b(self) -> Array:
        r"""Normal-ordered single-quasiparticle energy $\omega_k + k^2 / (2 M)$."""
        return self.omega_k + self.grid.k**2 / (2.0 * self.M)

    def _uv_vectors(self) -> tuple[Array, Array]:
        r"""Return $u_i = \sqrt{w_i}\, k_i W_{k_i}$ and $v_i = \sqrt{w_i}\, k_i / W_{k_i}$ without $0/0$."""
        k, w = self.grid.k, self.grid.w
        om = self.omega_k
        sw = jnp.sqrt(w)
        two_m_om = 2.0 * self.m * om
        u = sw * (k * k / jnp.sqrt(two_m_om))
        v = sw * jnp.sqrt(two_m_om)
        return u, v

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
        r"""Exact spherical-wave Bogoliubov + LLP recoil Gaussian energy $\langle \mathrm{GS} | H | \mathrm{GS} \rangle$."""
        return self.energy_components(phi, G, F)["E_total"]

    def fields(self, phi: Array, G: Array, F: Array) -> tuple[Array, Array, Array]:
        r"""Exact analytic fields `(eta, E_mat, D_mat)` matching `jax.grad(energy)` (`2108.03175` App. C).

        Specifically for real symmetric `(G, F)` and real `phi`:

        - $\eta = \tfrac{1}{2}\,\partial E/\partial\phi$
        - $E^{(\ell)} = (\partial E / \partial G^{(\ell)}) / (2\ell + 1)$
        - $D^{(\ell)} = (\partial E / \partial F^{(\ell)}) / (2\ell + 1)$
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
        r"""Coherent-state mean-field energy $E_{\mathrm{MF}} = 2\pi n_0 / \big(\mu_r (a^{-1} - a_0^{-1})\big)$."""
        return self.mean_field_benchmark()["E_MF"]

    def excitation_number(self, phi: Array, G: Array) -> Array:
        r"""Total number of Bogoliubov excitations $\langle N_{\mathrm{ex}}\rangle = \|\phi\|^2 + \sum_\ell (2\ell + 1)\operatorname{Tr}[G^{(\ell)}]$."""
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        return jnp.sum(phi * phi) + jnp.sum(mult * jnp.trace(G, axis1=1, axis2=2))

    def cluster_radius(self, phi: Array, G: Array) -> Array:
        r"""Spatial extent $R = \sqrt{\langle N \rangle / \langle \int \mathrm{d}k\, k^2 b^\dagger b \rangle}$ (`2108.03175` Eq. 25)."""
        k2 = self.grid.k**2
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        N_tot = self.excitation_number(phi, G)
        k2_avg = jnp.sum(k2 * phi * phi) + jnp.sum(mult[:, None] * k2[None, :] * jnp.diagonal(G, axis1=1, axis2=2))
        return jnp.sqrt(N_tot / k2_avg)

    def quasiparticle_residue(self, phi: Array, G: Array, F: Array) -> Array:
        r"""Exact Gaussian-state quasiparticle residue $Z = |\langle \mathrm{BEC} | \mathrm{GS} \rangle|^2$ (`2108.03175` Eq. 26)."""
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
        r"""Condition-number-free residue $Z = \exp\!\big(-\phi^{\mathsf{T}}(I - \xi_0)\phi\big) \prod_\ell \det(I - \xi_\ell^2)^{(2\ell + 1)/2}$."""
        Nk = phi.shape[0]
        eye = jnp.eye(Nk, dtype=jnp.float64)
        mult = 2.0 * jnp.arange(self.l_max + 1, dtype=jnp.float64) + 1.0
        logZ = -jnp.dot(phi, (eye - xi[0]) @ phi)
        _, ld = jnp.linalg.slogdet(eye[None, :, :] - jnp.matmul(xi, xi))
        logZ = logZ + 0.5 * jnp.sum(mult * ld)
        return jnp.exp(logZ)

    @staticmethod
    def xi_to_GF(xi: Array) -> tuple[Array, Array]:
        r"""Convert pure real squeezing matrix $\xi$ ($\|\xi\|_2 < 1$) to exact $(G, F)$ with zero purity drift."""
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
        r"""Convert $(G^{(\ell)}, F^{(\ell)})$ to FlowNGS real quadrature covariance blocks $(\Gamma_{xx}^{(\ell)}, \Gamma_{pp}^{(\ell)})$."""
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
    """Return `(0, 0)` block of the 2-boson $L = 0$ free + LLP recoil Green's function $(T_{ij} - E)^{-1}$."""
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
    r"""Compute exact 3-body Efimov scattering length $a_-$ via the $L = 0$ STM/Faddeev eigenvalue equation.

    Equivalent to linearizing the $n_0 = 0$ vacuum Gaussian EOM around $\phi = 0, G = 0, F = 0$
    (`2108.03175` Sec. III.A & III.B.1, Table I). Uses exact analytic $\ell_{\max} \to \infty$ Green's function
    when `l_max is None`, or exact $(\ell_{\max} + 1)$-channel continued fraction for finite `l_max`.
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
    r"""Compute exact 3-body Efimov trimer binding energy $E_{3b} \le 0$ (`0.0` if unbound)."""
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
    r"""Scale $\xi \to c\xi$ ($c > 0$, $\|c\xi\|_2 < 1$) so $\langle N \rangle = N_{\mathrm{target}}$ to machine precision."""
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
    r"""Solve the $n_0 = 0, a_B = 0$ fixed-$\langle N \rangle$ many-body Efimov cluster problem (`2108.03175` Figs. 2–4).

    Uses projected semi-implicit imaginary-time evolution in the pure squeezing matrix $\xi^{(\ell)}$
    with dynamically adjusted chemical potential $\mu_N$ and exact fixed-$\langle N \rangle$ manifold retraction.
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
    r"""Find critical scattering length $a_c(\langle N \rangle)$ where $E(\langle N \rangle)$ crosses zero via safeguarded bisection."""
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
    r"""Condition-number-safe batched symplectic diagonalizer returning pure $\xi$ ($\|\xi\|_2 < 1$)."""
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
    r"""Solve the metastable spherical-wave Bogoliubov + LLP Bose polaron (`2108.03175` Figs. 6–9).

    Combines:

    1. Exact all-$\ell$ Faddeev–Sylvester linear inversion (converges in 5–30 steps across weak/moderate
       coupling and all the way to the low-density 3-body Efimov threshold $a_-$ with zero condition-number loss),
    2. Batched Red–Black Gauss–Seidel iterated Bogoliubov fallback (condition-number-safe SVD symplectic
       diagonalization) for strongly correlated clouds ($\langle N_{\mathrm{ex}}\rangle \sim 5\text{--}200$) right up to the breakdown $a^*$.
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
    """Locate the polaronic instability $a^*(n_0)$ by warm-started continuation + bisection."""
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
    r"""Solve $u''(x) = \tfrac{1}{2}(m U) e^{-x^2} u(x)$ via vectorized 4th-order Numerov to extract $a_B / L_U$."""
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
    r"""Exact bare coupling $m U$ reproducing $s$-wave scattering length $a_B$ for $V_{BB}(r) = \frac{U}{2 L_U^2} e^{-r^2 / L_U^2}$."""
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
    r"""Beyond-Bogoliubov analytical Landau model for strong-coupling Bose polarons (`2306.09075` Sec. 6).

    Uses the single-Gaussian-per-angular-momentum ($\ell = 0, 1$) Ansatz with optimized exponents
    $\sigma_0 = \sigma_\phi = 5\sigma_g$, $\sigma_1 = \tfrac{15}{2}\sigma_g$, and the dimensionally verified
    coefficients from Eqs. (10)–(29) & Appendix C (correcting the three print typos in the arXiv TeX:
    $T_L^2 \to T_L$ in $Y_L$ and $B_1$, $\sigma_0^2$ in the numerator of $U_{10}$, and the $S_0$ factor
    in Eq. (29); also including both $G_1$ contractions $U'_{10} + U_{10}$ in $B_1$).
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
        r"""Zero-repulsion analytical Efimov threshold $a_{\mathrm{eff},-}$ (`2306.09075` Eq. 19)."""
        c = self._constants()
        return (c["T0"] * c["mu_r"] / (2.0 * jnp.pi * c["V0"] ** 2)) * (
            1.0 - 4.0 * c["S1"] * c["T1"] * c["S0"] * c["T0"] / (3.0 * c["TL"] ** 2)
        )

    @property
    def a_eff_minus(self) -> Array:
        r"""Repulsion-shifted Efimov breakdown threshold $a_{\mathrm{eff},-}(U)$ (`2306.09075` Eq. 28)."""
        c = self._constants()
        Y1 = 2.0 * c["S1"] * c["T1"] + 3.0 * c["U11"]
        YL = c["TL"] - c["U10"]
        denom = 3.0 * YL * YL - Y1 * c["U00"]
        val = (c["T0"] * c["mu_r"] / (2.0 * jnp.pi * c["V0"] ** 2)) * (
            1.0 - 2.0 * c["S0"] * c["T0"] * Y1 / denom
        )
        return jnp.where(denom > 0.0, val, jnp.inf)

    def coupling_g(self, a_eff: float | Array) -> Array:
        r"""Effective separable coupling $g(a_{\mathrm{eff}})$ from Eq. (16)."""
        c = self._constants()
        return 1.0 / (c["mu_r"] / (2.0 * jnp.pi * a_eff) - c["V0"] ** 2 / c["T0"])

    def energy_coherent(self, phi_norm: Array, a_eff: float | Array, n0: float | Array) -> Array:
        r"""Coherent-state quadratic energy functional $E_{\mathrm{coh}}(\tilde{\phi})$ (`2306.09075` Fig. 9 dashed)."""
        c = self._constants()
        phi = jnp.asarray(phi_norm, dtype=jnp.float64) / jnp.sqrt(c["S0"])
        g = self.coupling_g(a_eff)
        return g * n0 + 2.0 * g * c["V0"] * jnp.sqrt(n0) * phi + (c["T0"] + g * c["V0"] ** 2) * phi * phi

    def energy_zero_repulsion(self, phi_norm: Array, a_eff: float | Array, n0: float | Array) -> Array:
        """Quartic Landau energy functional for $U = 0$ (`2306.09075` Eq. 20, Fig. 9 solid)."""
        c = self._constants()
        phi = jnp.asarray(phi_norm, dtype=jnp.float64) / jnp.sqrt(c["S0"])
        g = self.coupling_g(a_eff)
        a_m = self.a_eff_minus_zero_U
        quad = g * n0 + 2.0 * g * c["V0"] * jnp.sqrt(n0) * phi + (c["T0"] + g * c["V0"] ** 2) * phi * phi
        quart = -(c["mu_r"] * c["S0"] * c["T0"] ** 2 * phi**4) / (2.0 * jnp.pi * c["V0"] ** 2 * (a_eff - a_m))
        return quad + quart

    def critical_density_zero_repulsion(self, a_eff: float | Array) -> Array:
        r"""Exact $U = 0$ critical density $n_{0,c}(a_{\mathrm{eff}})$ (`2306.09075` Eq. 21)."""
        c = self._constants()
        a_m = self.a_eff_minus_zero_U
        return (
            c["T0"]
            * c["mu_r"]
            * (a_eff - a_m)
            / (27.0 * jnp.pi * c["S0"] * a_eff * a_eff * (1.0 - 2.0 * jnp.pi * c["V0"] ** 2 * a_eff / (c["mu_r"] * c["T0"])))
        )

    def energy(self, phi_norm: Array, a_eff: float | Array, n0: float | Array) -> Array:
        r"""Repulsion-stabilized Landau energy functional $E(\tilde{\phi})$ (`2306.09075` Eqs. 23–29, Figs. 10–12).

        Here $\tilde{\phi} = \phi \sqrt{S_0}$ (`phi_norm`) is the dimensionless normalized order parameter.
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
        r"""Classify stationary minima of $E(\tilde{\phi})$ at $(a_{\mathrm{eff}}, n_0)$ into polaron / double-well / cluster."""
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
        r"""Locate the first-order transition and polaronic instability $1 / a_{\mathrm{eff}}$ at fixed $(U, n_0)$."""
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
        r"""Locate the second-order critical endpoint $(a_B / L_U,\, \sqrt{\sigma_g} / a_{\mathrm{eff}})$ (`2306.09075` Figs. 11–12)."""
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


# ---------------------------------------------------------------------------
# Model C: Beyond-Bogoliubov Continuum Solvers (CS / GS / DE) with V_BB
#          (Christianen, Cirac & Schmidt, arXiv:2306.09075 Secs. 2, 4, 5 & App. C)
# ---------------------------------------------------------------------------


_GAUSSIAN_ATTRACTION_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _inv_a_over_Lg_numerov(mug_arr: np.ndarray, xmax: float = 7.0, nsteps: int = 500) -> np.ndarray:
    r"""Solve $u''(x) = (\mu_r g) e^{-x^2} u(x)$ via 4th-order Numerov to extract $L_g / a_{IB}$."""
    alpha = np.asarray(mug_arr, dtype=np.float64)
    h = xmax / nsteps
    xs = np.linspace(0.0, xmax, nsteps + 1)
    f = alpha[:, None] * np.exp(-xs[None, :] ** 2)
    u = np.zeros_like(f)
    u[:, 1] = h + alpha * (h**3) / 6.0 + alpha * (alpha - 2.0) * (h**5) / 120.0
    h2_12 = h * h / 12.0
    for i in range(1, nsteps):
        u[:, i + 1] = (
            (2.0 + 10.0 * h2_12 * f[:, i]) * u[:, i]
            - (1.0 - h2_12 * f[:, i - 1]) * u[:, i - 1]
        ) / (1.0 - h2_12 * f[:, i + 1])
    up = (u[:, -1] - u[:, -2]) / h
    xmid = xmax - 0.5 * h
    umid = 0.5 * (u[:, -1] + u[:, -2])
    return up / (xmid * up - umid)


def gaussian_attraction_mug(inv_a_over_Lg: float | np.ndarray) -> float | np.ndarray:
    r"""Exact bare coupling $\mu_r g < 0$ reproducing $L_g / a_{IB}$ for $V_{IB}(r) = \frac{g}{2 L_g^2} e^{-r^2 / L_g^2}$.

    Covers the universal single-bound-state broad-resonance branch $\mu_r g \in [-13.8, -10^{-7}]$
    (unitarity $L_g / a_{IB} = 0$ lies at $\mu_r g = -2.684005\dots$ with $r_{\mathrm{eff}} \approx 1.435\, L_g$,
    matching `2306.09075` Sec. 2.3).
    """
    global _GAUSSIAN_ATTRACTION_CACHE
    if _GAUSSIAN_ATTRACTION_CACHE is None:
        mug_grid = np.concatenate(
            [-np.linspace(13.8, 0.01, 2400), -np.geomspace(1e-2, 1e-7, 500)[1:]]
        )
        inva_grid = _inv_a_over_Lg_numerov(mug_grid)
        _GAUSSIAN_ATTRACTION_CACHE = (inva_grid[::-1], mug_grid[::-1])
    inva_asc, mug_asc = _GAUSSIAN_ATTRACTION_CACHE
    val = np.interp(inv_a_over_Lg, inva_asc, mug_asc)
    if np.ndim(inv_a_over_Lg) == 0:
        return float(val)
    return val


def _scaled_mod_sph_bessel(l_max: int, z: np.ndarray) -> np.ndarray:
    r"""Compute overflow-free $e^{-z} i_\ell(z)$ for $\ell = 0, \dots, \ell_{\max}$ and $z \ge 0$ in pure NumPy."""
    z_arr = np.asarray(z, dtype=np.float64)
    shape = z_arr.shape
    zf = z_arr.ravel()
    out = np.zeros((l_max + 1, zf.size), dtype=np.float64)

    small = zf < 1e-3
    if np.any(small):
        zs = zf[small]
        ez = np.exp(-zs)
        for l_idx in range(l_max + 1):
            dfac = 1.0
            for odd in range(1, 2 * l_idx + 2, 2):
                dfac *= odd
            t1 = zs * zs / (2.0 * (2 * l_idx + 3))
            t2 = t1 * zs * zs / (4.0 * (2 * l_idx + 5))
            out[l_idx, small] = ez * (zs**l_idx / dfac) * (1.0 + t1 + t2)

    big = ~small
    if np.any(big):
        zb = zf[big]
        idx_big = np.where(big)[0]
        huge = zb > max(60.0, 8.0 * l_max)
        mod = ~huge
        if np.any(mod):
            zm = zb[mod]
            l_start = l_max + 45 + int(2.0 * math.sqrt(float(np.max(zm))))
            ip1 = np.zeros_like(zm)
            ic = np.full_like(zm, 1e-200)
            buf = np.zeros((l_max + 1, zm.size), dtype=np.float64)
            for l_idx in range(l_start, 0, -1):
                im1 = ip1 + ((2 * l_idx + 1) / zm) * ic
                if np.max(np.abs(im1)) > 1e100:
                    sc = np.where(np.abs(im1) > 1e50, np.abs(im1), 1.0)
                    im1 /= sc
                    ic /= sc
                    buf /= sc[None, :]
                if l_idx - 1 <= l_max:
                    buf[l_idx - 1] = im1
                ip1, ic = ic, im1
            if l_max == 0:
                buf[0] = ic
            ratio = (-np.expm1(-2.0 * zm) / (2.0 * zm)) / buf[0]
            buf *= ratio[None, :]
            out[:, idx_big[mod]] = buf
        if np.any(huge):
            zh = zb[huge]
            e2z = np.exp(-2.0 * zh)
            i0 = (1.0 - e2z) / (2.0 * zh)
            out[0, idx_big[huge]] = i0
            if l_max >= 1:
                i1 = ((zh - 1.0) + (zh + 1.0) * e2z) / (2.0 * zh * zh)
                out[1, idx_big[huge]] = i1
                im1, ic = i0, i1
                for l_idx in range(1, l_max):
                    ip1 = im1 - ((2 * l_idx + 1) / zh) * ic
                    out[l_idx + 1, idx_big[huge]] = ip1
                    im1, ic = ic, ip1
    return out.reshape((l_max + 1,) + shape)


def _sph_bessel_j(l_max: int, x: np.ndarray) -> np.ndarray:
    r"""Compute spherical Bessel $j_\ell(x)$ for $\ell = 0, \dots, \ell_{\max}$ and $x \ge 0$ in pure NumPy."""
    x_arr = np.asarray(x, dtype=np.float64)
    shape = x_arr.shape
    xf = x_arr.ravel()
    out = np.zeros((l_max + 1, xf.size), dtype=np.float64)

    small = xf < max(2.0, 1.5 * l_max)
    if np.any(small):
        xs = xf[small]
        zero = xs < 1e-12
        nz = ~zero
        idx_s = np.where(small)[0]
        out[0, idx_s[zero]] = 1.0
        if np.any(nz):
            xnz = xs[nz]
            l_start = l_max + 30
            jp1 = np.zeros_like(xnz)
            jc = np.full_like(xnz, 1e-200)
            buf = np.zeros((l_max + 1, xnz.size), dtype=np.float64)
            for l_idx in range(l_start, 0, -1):
                jm1 = ((2 * l_idx + 1) / xnz) * jc - jp1
                if np.max(np.abs(jm1)) > 1e100:
                    sc = np.where(np.abs(jm1) > 1e50, np.abs(jm1), 1.0)
                    jm1 /= sc
                    jc /= sc
                    buf /= sc[None, :]
                if l_idx - 1 <= l_max:
                    buf[l_idx - 1] = jm1
                jp1, jc = jc, jm1
            j0_ex = np.sin(xnz) / xnz
            buf *= (j0_ex / buf[0])[None, :]
            out[:, idx_s[nz]] = buf

    big = ~small
    if np.any(big):
        xb = xf[big]
        j0 = np.sin(xb) / xb
        out[0, big] = j0
        if l_max >= 1:
            j1 = (np.sin(xb) / xb - np.cos(xb)) / xb
            out[1, big] = j1
            jm1, jc = j0, j1
            for l_idx in range(1, l_max):
                jp1 = ((2 * l_idx + 1) / xb) * jc - jm1
                out[l_idx + 1, big] = jp1
                jm1, jc = jc, jp1
    return out.reshape((l_max + 1,) + shape)


def _wigner3j_000_sq(l1: int, l2: int, L: int) -> float:
    r"""Exact squared Wigner $3j$ symbol $\begin{pmatrix}\ell_1 & \ell_2 & L \\ 0 & 0 & 0\end{pmatrix}^2$ using `math.lgamma`."""
    s = l1 + l2 + L
    if (s % 2) != 0 or L < abs(l1 - l2) or L > l1 + l2:
        return 0.0
    g = s // 2
    num = math.lgamma(s - 2 * l1 + 1) + math.lgamma(s - 2 * l2 + 1) + math.lgamma(s - 2 * L + 1)
    den = math.lgamma(s + 2)
    fac = (
        math.lgamma(g + 1)
        - math.lgamma(g - l1 + 1)
        - math.lgamma(g - l2 + 1)
        - math.lgamma(g - L + 1)
    )
    return math.exp(num - den + 2.0 * fac)


class BeyondBogoliubovBosePolaron:
    r"""Continuum spherical-wave beyond-Bogoliubov LLP Bose polaron with finite-range $V_{IB}$ & $V_{BB}$ (`2306.09075`).

    Provides unified side-by-side solvers on the exact same continuum spherical-wave momentum
    quadrature basis (`SphericalMomentumGrid` / `QuadratureGrid`) and finite-range Gaussian
    potentials $V_{IB}(r) = \frac{g}{2 L_g^2} e^{-r^2 / L_g^2}$ and
    $V_{BB}(r) = \frac{U}{2 L_U^2} e^{-r^2 / L_U^2}$:

    1. `solve_coherent`: Coherent-state (mean-field Gross–Pitaevskii) ansatz (`CS1`, `CS2`, `CS3`).
    2. `solve_gaussian`: Correlated displaced + squeezed Gaussian state (`BosonGaussian`, polaron & cluster branches).
    3. `solve_double_excitation`: 0/1/2-excitation correlated superposition
       ($\beta_0 |0\rangle + \sum_{\mathbf{k}} \beta_{\mathbf{k}} b_{\mathbf{k}}^\dagger |0\rangle + \sum_{\mathbf{k},\mathbf{q}} \alpha_{\mathbf{k}\mathbf{q}} b_{\mathbf{k}}^\dagger b_{\mathbf{q}}^\dagger |0\rangle$)
       in the coherent-shifted Lee–Low–Pines frame with exact quartic $V_{BB}$ and LLP recoil matrix elements.
    """

    def __init__(
        self,
        M_over_m: float,
        inv_a_IB: float,
        n0: float,
        a_B: float,
        *,
        L_g: float = 1.0,
        L_U: float = 2.3,
        n_grid: int = 24,
        l_max: int = 3,
        m: float = 1.0,
        cutoff: float | None = None,
        grid: SphericalMomentumGrid | None = None,
        r_grid: QuadratureGrid | None = None,
        hybrid_born: bool = True,
    ) -> None:
        self.m = float(m)
        self.M_over_m = float(M_over_m)
        self.M = float(M_over_m) * self.m if math.isfinite(M_over_m) else float("inf")
        self.mu_r = self.m if not math.isfinite(self.M) else (self.m * self.M) / (self.m + self.M)
        self.inv_M = 0.0 if not math.isfinite(self.M) else 1.0 / self.M
        self.inv_a_IB = float(inv_a_IB)
        self.n0 = float(n0)
        self.a_B = float(a_B)
        self.L_g = float(L_g)
        self.L_U = float(L_U)
        self.l_max = int(l_max)
        self.hybrid_born = bool(hybrid_born)

        # Bare Gaussian couplings calibrated via 4th-order two-body Numerov:
        self.g = float(gaussian_attraction_mug(self.inv_a_IB * self.L_g)) / self.mu_r
        self.U = (
            float(gaussian_repulsion_mU(self.a_B / self.L_U)) / self.m
            if self.a_B > 0.0
            else 0.0
        )
        self.U_B = (
            (8.0 * self.a_B) / (self.m * math.sqrt(math.pi) * self.L_U)
            if self.a_B > 0.0
            else 0.0
        )

        # Continuum momentum quadrature grid (resolving both IR healing length and UV range 1/L_g):
        k_xi = math.sqrt(8.0 * math.pi * max(self.a_B, 1e-3) * max(self.n0, 1e-8))
        if grid is None:
            k_min = min(0.05 * k_xi, 5e-3 / self.L_g)
            lam = (9.0 / self.L_g) if cutoff is None else float(cutoff)
            grid = SphericalMomentumGrid.log_mapped(int(n_grid), cutoff=lam, k_min=k_min)
        self.grid = grid
        self.k = np.asarray(grid.k, dtype=np.float64)
        self.w = np.asarray(grid.w, dtype=np.float64)
        self.Nk = int(self.k.size)
        self.mult = 2.0 * np.arange(self.l_max + 1, dtype=np.float64) + 1.0

        # Exact momentum-space spherical-wave matrix elements of V_IB(r) = (g/(2 L_g^2)) exp(-r^2/L_g^2):
        self.E0 = 0.5 * (math.pi**1.5) * self.g * self.L_g * self.n0
        self.f_vec = (
            (self.g * math.sqrt(math.pi) * self.L_g / (2.0 * math.sqrt(2.0)))
            * math.sqrt(self.n0)
            * np.sqrt(self.w)
            * self.k
            * np.exp(-0.25 * (self.k * self.L_g) ** 2)
        )
        z_g = 0.5 * np.outer(self.k, self.k) * (self.L_g**2)
        ei_g = _scaled_mod_sph_bessel(self.l_max, z_g)
        swk = np.sqrt(self.w) * self.k
        diff2_g = 0.25 * ((self.k[:, None] - self.k[None, :]) ** 2) * (self.L_g**2)
        self.V_IB = (
            (self.g * self.L_g / (4.0 * math.sqrt(math.pi)))
            * (np.outer(swk, swk) * np.exp(-diff2_g))[None, :, :]
            * ei_g
        )
        self.V_IB = 0.5 * (self.V_IB + np.swapaxes(self.V_IB, -1, -2))
        self.h1 = (
            np.broadcast_to(np.diag(self.k**2 / (2.0 * self.mu_r)), (self.l_max + 1, self.Nk, self.Nk)).copy()
            + self.V_IB
        )

        # Exact Fourier transform V_BB(k) for momentum-diagonal quadratic repulsion:
        self.V_BB_k_UB = 0.5 * (math.pi**1.5) * self.U_B * self.L_U * np.exp(-0.25 * (self.k * self.L_U) ** 2)
        self.V_BB_k_U = 0.5 * (math.pi**1.5) * self.U * self.L_U * np.exp(-0.25 * (self.k * self.L_U) ** 2)
        self.kk_M = np.outer(self.k, self.k) * self.inv_M

        # Composite radial quadrature grid (dense finite-range core [0, 10 L_U] + graded healing tail):
        xi_heal = 1.0 / max(k_xi, 1e-3)
        r_core = 10.0 * self.L_U
        if r_grid is None:
            r_max = max(2.0 * r_core, min(5.0 * xi_heal, 300.0 * self.L_g))
            bps = [0.0, 1.5 * self.L_U, 4.0 * self.L_U, 7.0 * self.L_U, r_core]
            cur = r_core
            while cur * 2.5 < r_max:
                cur *= 2.5
                bps.append(cur)
            bps.append(r_max)
            n_per = max(7, min(12, self.Nk // 3))
            r_grid = QuadratureGrid.composite_gauss_legendre(bps, n_per)
        self.r_grid = r_grid
        self.r = np.asarray(r_grid.nodes, dtype=np.float64)
        self.wr = np.asarray(r_grid.weights, dtype=np.float64)
        self.rw = self.wr * (self.r**2)
        self.Nr = int(self.r.size)

        # Alias-free bin-averaged spherical Bessel transform T[l, alpha, i]:
        kr = np.outer(self.r, self.k)
        sinc_env = np.sinc(np.outer(self.r, self.w) / (2.0 * math.pi))
        jl = _sph_bessel_j(self.l_max, kr)
        self.T = jl * (np.sqrt(2.0 * self.w / math.pi) * self.k)[None, None, :] * sinc_env[None, :, :]
        self.T_phi = self.T[0] / math.sqrt(4.0 * math.pi)

        # Positive-definite finite-range + exact contact-tail radial repulsion kernel K_unit[L, a, b]:
        inner = self.r <= r_core
        L_max_v = 2 * self.l_max
        z_u = 2.0 * np.outer(self.r, self.r) / (self.L_U**2)
        ei_u = _scaled_mod_sph_bessel(L_max_v, z_u)
        diff2_u = ((self.r[:, None] - self.r[None, :]) ** 2) / (self.L_U**2)
        v_unit = (1.0 / (self.L_U**2)) * np.exp(-diff2_u)[None, :, :] * ei_u
        mask_in = inner[:, None] & inner[None, :]
        v_in = np.where(mask_in[None, :, :], v_unit, 0.0)
        K_unit = v_in * self.rw[None, :, None] * self.rw[None, None, :]
        target_sum = 0.25 * math.sqrt(math.pi) * self.L_U
        row0 = v_in[0] @ self.rw
        rem = np.where(inner, np.maximum(0.0, target_sum - row0), target_sum)
        idx_r = np.arange(self.Nr)
        for L_idx in range(L_max_v + 1):
            K_unit[L_idx, idx_r, idx_r] += rem * self.rw
        self.K_unit = K_unit

        # Precomputed angular multipole coupling kernels for GS (W_pair_unit) and DE (W_DE_unit):
        self.W_pair_unit = np.zeros((self.l_max + 1, self.l_max + 1, self.Nr, self.Nr), dtype=np.float64)
        self.W_DE_unit = np.zeros((self.l_max + 1, self.l_max + 1, self.Nr, self.Nr), dtype=np.float64)
        for l1 in range(self.l_max + 1):
            for l2 in range(self.l_max + 1):
                acc = np.zeros((self.Nr, self.Nr), dtype=np.float64)
                for L_idx in range(abs(l1 - l2), l1 + l2 + 1):
                    c_ang = (2 * L_idx + 1) * _wigner3j_000_sq(l1, l2, L_idx)
                    if c_ang != 0.0:
                        acc += c_ang * self.K_unit[L_idx]
                self.W_pair_unit[l1, l2] = 0.25 * (2 * l1 + 1) * (2 * l2 + 1) * acc
                self.W_DE_unit[l1, l2] = 0.5 * math.sqrt((2 * l1 + 1) * (2 * l2 + 1)) * acc

    @classmethod
    def create(
        cls,
        M_over_m: float,
        inv_a_IB: float,
        n0: float,
        a_B: float,
        *,
        L_g: float = 1.0,
        L_U: float = 2.3,
        n_grid: int = 24,
        l_max: int = 3,
        m: float = 1.0,
        cutoff: float | None = None,
        grid: SphericalMomentumGrid | None = None,
        r_grid: QuadratureGrid | None = None,
        hybrid_born: bool = True,
    ) -> "BeyondBogoliubovBosePolaron":
        return cls(
            M_over_m=M_over_m,
            inv_a_IB=inv_a_IB,
            n0=n0,
            a_B=a_B,
            L_g=L_g,
            L_U=L_U,
            n_grid=n_grid,
            l_max=l_max,
            m=m,
            cutoff=cutoff,
            grid=grid,
            r_grid=r_grid,
            hybrid_born=hybrid_born,
        )

    @property
    def k_n(self) -> float:
        r"""BEC Fermi-like density wavenumber $k_n = (6\pi^2 n_0)^{1/3}$."""
        return float((6.0 * (math.pi**2) * self.n0) ** (1.0 / 3.0)) if self.n0 > 0.0 else 0.0

    @property
    def E_n(self) -> float:
        """Characteristic BEC energy scale $E_n = k_n^2 / (2 m)$ (`2306.09075` Fig. 2)."""
        kn = self.k_n
        return float(kn * kn / (2.0 * self.m)) if kn > 0.0 else 0.0

    # --- Pure-JAX differentiable GS energy (AD cross-check) ---

    def gs_energy_jax(self, phi: Array, G: Array, F: Array) -> Array:
        r"""Exact beyond-Bogoliubov Gaussian energy $\langle \mathrm{GS} | H | \mathrm{GS} \rangle$ in pure JAX (`2306.09075` Eq. 88)."""
        U3 = self.U_B if self.hybrid_born else self.U
        U4 = self.U
        Vk2 = jnp.asarray(self.V_BB_k_UB if self.hybrid_born else self.V_BB_k_U)
        h1 = jnp.asarray(self.h1)
        f_vec = jnp.asarray(self.f_vec)
        mult = jnp.asarray(self.mult)
        T = jnp.asarray(self.T)
        T_phi = jnp.asarray(self.T_phi)
        K_unit = jnp.asarray(self.K_unit)
        W_pair = jnp.asarray(self.W_pair_unit)
        kk_M = jnp.asarray(self.kk_M)

        diag_G = jnp.diagonal(G, axis1=1, axis2=2)
        E_1b = phi @ (h1[0] @ phi) + jnp.sum(mult[:, None, None] * h1 * G)
        E_U2 = 2.0 * self.n0 * jnp.sum(Vk2 * phi * phi) + self.n0 * jnp.sum(
            mult[:, None] * Vk2[None, :] * diag_G
        )
        if not self.hybrid_born:
            diag_F = jnp.diagonal(F, axis1=1, axis2=2)
            E_U2 = E_U2 + self.n0 * jnp.sum(mult[:, None] * Vk2[None, :] * diag_F)

        po = jnp.outer(phi, phi)
        G_tilde = G.at[0].add(po)
        F_tilde = F.at[0].add(po)
        if self.l_max >= 1:
            ls = jnp.arange(self.l_max, dtype=jnp.float64) + 1.0
            E_llp = jnp.sum(
                ls[:, None, None]
                * kk_M[None, :, :]
                * (G_tilde[:-1] * G[1:] - F_tilde[:-1] * F[1:])
            )
        else:
            E_llp = jnp.asarray(0.0, dtype=jnp.float64)

        phi_r = T_phi @ phi
        G_r = jnp.einsum("lai,lij,lbj->lab", T, G, T)
        F_r = jnp.einsum("lai,lij,lbj->lab", T, F, T)
        g_diag = jnp.diagonal(G_r, axis1=1, axis2=2)
        n_ex = phi_r * phi_r + jnp.sum((mult[:, None] / (4.0 * jnp.pi)) * g_diag, axis=0)

        K0 = K_unit[0]
        Kl = K_unit[: self.l_max + 1]
        sn0 = math.sqrt(self.n0)
        phi_sum = 0.5 * (phi_r[None, :, None] + phi_r[None, None, :])
        E_U3 = (
            16.0 * (jnp.pi**2) * sn0 * U3 * (n_ex @ (K0 @ phi_r))
            + 4.0 * jnp.pi * sn0 * U3 * jnp.sum(mult[:, None, None] * Kl * G_r * phi_sum)
        )
        if not self.hybrid_born:
            E_U3 = E_U3 + 4.0 * jnp.pi * sn0 * U3 * jnp.sum(
                mult[:, None, None] * Kl * F_r * phi_sum
            )

        phi_r_out = jnp.outer(phi_r, phi_r)
        E_U4 = (
            4.0 * (jnp.pi**2) * U4 * (n_ex @ (K0 @ n_ex))
            + 2.0 * jnp.pi * U4 * jnp.sum(mult[:, None, None] * Kl * (G_r + F_r) * phi_r_out[None, :, :])
            + U4 * jnp.einsum("lmab,lab,mab->", W_pair, G_r, G_r)
            + U4 * jnp.einsum("lmab,lab,mab->", W_pair, F_r, F_r)
        )
        return self.E0 + 2.0 * jnp.dot(f_vec, phi) + E_1b + E_llp + E_U2 + E_U3 + E_U4

    # --- Fast NumPy GS energy + exact analytic fields (AD-verified to < 1e-13) ---

    def gs_energy_and_fields(
        self, phi: np.ndarray, G: np.ndarray, F: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        r"""Return `(E_tot, eta, E_mat, D_mat)` matching $\big(E,\, \tfrac{1}{2}\partial E/\partial\phi,\, (\partial E/\partial G^{(\ell)})/(2\ell+1),\, (\partial E/\partial F^{(\ell)})/(2\ell+1)\big)$."""
        U3 = self.U_B if self.hybrid_born else self.U
        U4 = self.U
        Vk2 = self.V_BB_k_UB if self.hybrid_born else self.V_BB_k_U
        diag_G = np.diagonal(G, axis1=1, axis2=2)
        E_1b = float(phi @ (self.h1[0] @ phi) + np.sum(self.mult[:, None, None] * self.h1 * G))
        E_U2 = float(
            2.0 * self.n0 * np.sum(Vk2 * phi * phi)
            + self.n0 * np.sum(self.mult[:, None] * Vk2[None, :] * diag_G)
        )
        if not self.hybrid_born:
            diag_F = np.diagonal(F, axis1=1, axis2=2)
            E_U2 += float(self.n0 * np.sum(self.mult[:, None] * Vk2[None, :] * diag_F))

        po = np.outer(phi, phi)
        G_tilde = G.copy()
        G_tilde[0] += po
        F_tilde = F.copy()
        F_tilde[0] += po
        if self.l_max >= 1:
            ls = np.arange(self.l_max, dtype=np.float64) + 1.0
            E_llp = float(
                np.sum(
                    ls[:, None, None]
                    * self.kk_M[None, :, :]
                    * (G_tilde[:-1] * G[1:] - F_tilde[:-1] * F[1:])
                )
            )
        else:
            E_llp = 0.0

        phi_r = self.T_phi @ phi
        Tt = np.swapaxes(self.T, -1, -2)
        G_r = np.matmul(np.matmul(self.T, G), Tt)
        F_r = np.matmul(np.matmul(self.T, F), Tt)
        g_diag = np.diagonal(G_r, axis1=1, axis2=2)
        n_ex = phi_r * phi_r + np.sum((self.mult[:, None] / (4.0 * math.pi)) * g_diag, axis=0)

        K0 = self.K_unit[0]
        K0_phi = K0 @ phi_r
        K0_nex = K0 @ n_ex
        Kl = self.K_unit[: self.l_max + 1]
        sn0 = math.sqrt(self.n0)

        E_U3 = (
            16.0 * (math.pi**2) * sn0 * U3 * float(np.dot(n_ex, K0_phi))
            + 4.0 * math.pi * sn0 * U3 * float(np.sum(self.mult[:, None, None] * Kl * G_r * phi_r[None, :, None]))
        )
        if not self.hybrid_born:
            E_U3 += 4.0 * math.pi * sn0 * U3 * float(
                np.sum(self.mult[:, None, None] * Kl * F_r * phi_r[None, :, None])
            )

        phi_r_out = np.outer(phi_r, phi_r)
        WG = np.einsum("lmab,mab->lab", self.W_pair_unit, G_r)
        WF = np.einsum("lmab,mab->lab", self.W_pair_unit, F_r)
        E_U4 = (
            4.0 * (math.pi**2) * U4 * float(np.dot(n_ex, K0_nex))
            + 2.0 * math.pi * U4 * float(np.sum(self.mult[:, None, None] * Kl * (G_r + F_r) * phi_r_out[None, :, :]))
            + U4 * float(np.sum(WG * G_r + WF * F_r))
        )
        E_tot = self.E0 + 2.0 * float(np.dot(self.f_vec, phi)) + E_1b + E_llp + E_U2 + E_U3 + E_U4

        v_H = 16.0 * (math.pi**2) * sn0 * U3 * K0_phi + 8.0 * (math.pi**2) * U4 * K0_nex
        GF_u3 = G_r if self.hybrid_born else (G_r + F_r)
        dE_dphir = (
            2.0 * phi_r * v_H
            + 16.0 * (math.pi**2) * sn0 * U3 * K0_nex
            + 4.0 * math.pi * sn0 * U3 * np.sum(self.mult[:, None, None] * Kl * GF_u3, axis=(0, 2))
            + 4.0 * math.pi * U4 * np.sum(self.mult[:, None, None] * Kl * (G_r + F_r) * phi_r[None, None, :], axis=(0, 2))
        )
        eta = self.f_vec + self.h1[0] @ phi + 2.0 * self.n0 * Vk2 * phi + 0.5 * (self.T_phi.T @ dE_dphir)
        if self.l_max >= 1:
            eta = eta + (self.kk_M * (G[1] - F[1])) @ phi

        phi_sum = phi_r[None, :, None] + phi_r[None, None, :]
        E_r = (
            2.0 * math.pi * sn0 * U3 * Kl * phi_sum
            + 2.0 * math.pi * U4 * Kl * phi_r_out[None, :, :]
            + (2.0 * U4 / self.mult[:, None, None]) * WG
        )
        idx_r = np.arange(self.Nr)
        E_r[:, idx_r, idx_r] += v_H[None, :] / (4.0 * math.pi)
        D_r = (
            2.0 * math.pi * U4 * Kl * phi_r_out[None, :, :]
            + (2.0 * U4 / self.mult[:, None, None]) * WF
        )
        if not self.hybrid_born:
            D_r = D_r + 2.0 * math.pi * sn0 * U3 * Kl * phi_sum

        diag_n0Vk = np.broadcast_to(np.diag(self.n0 * Vk2), (self.l_max + 1, self.Nk, self.Nk))
        E_mat = self.h1 + diag_n0Vk + np.matmul(np.matmul(Tt, E_r), self.T)
        D_mat = np.matmul(np.matmul(Tt, D_r), self.T)
        if not self.hybrid_born:
            D_mat = D_mat + diag_n0Vk
        if self.l_max >= 1:
            c_up = (np.arange(self.l_max, dtype=np.float64) + 1.0) / (
                2.0 * np.arange(self.l_max, dtype=np.float64) + 1.0
            )
            c_dn = np.arange(1, self.l_max + 1, dtype=np.float64) / (
                2.0 * np.arange(1, self.l_max + 1, dtype=np.float64) + 1.0
            )
            E_mat[:-1] += c_up[:, None, None] * self.kk_M[None, :, :] * G[1:]
            D_mat[:-1] -= c_up[:, None, None] * self.kk_M[None, :, :] * F[1:]
            E_mat[1:] += c_dn[:, None, None] * self.kk_M[None, :, :] * G_tilde[:-1]
            D_mat[1:] -= c_dn[:, None, None] * self.kk_M[None, :, :] * F_tilde[:-1]
        E_mat = 0.5 * (E_mat + np.swapaxes(E_mat, -1, -2))
        D_mat = 0.5 * (D_mat + np.swapaxes(D_mat, -1, -2))
        return E_tot, eta, E_mat, D_mat

    # --- Real-space radial bath density profiles rho(r) & dN/dR (2306.09075 Eq. (13)) ---

    def radial_density_coherent(self, phi: np.ndarray) -> dict[str, np.ndarray | float]:
        r"""Compute radial bath density $\rho(r)$, $\rho(r)/n_0$, $\mathrm{d}N/\mathrm{d}R$, and excess boson number $\Delta N$ for CS."""
        phi_r = self.T_phi @ np.asarray(phi, dtype=np.float64)
        rho_r = (math.sqrt(self.n0) + phi_r) ** 2
        dN_dR = 4.0 * math.pi * (self.r**2) * (rho_r - self.n0)
        Delta_N = float(np.dot(self.wr, dN_dR))
        N_ex = float(np.sum(np.asarray(phi, dtype=np.float64) ** 2))
        return {
            "r": self.r,
            "rho_r": rho_r,
            "rho_over_n0": rho_r / self.n0 if self.n0 > 0.0 else rho_r,
            "dN_dR": dN_dR,
            "Delta_N": Delta_N,
            "N_ex": N_ex,
        }

    def radial_density_gaussian(self, phi: np.ndarray, G: np.ndarray) -> dict[str, np.ndarray | float]:
        r"""Compute radial bath density $\rho(r)$, $\rho(r)/n_0$, $\mathrm{d}N/\mathrm{d}R$, and excess boson number $\Delta N$ for GS."""
        phi_v = np.asarray(phi, dtype=np.float64)
        G_a = np.asarray(G, dtype=np.float64)
        phi_r = self.T_phi @ phi_v
        G_r = np.matmul(np.matmul(self.T, G_a), np.swapaxes(self.T, -1, -2))
        g_diag = np.diagonal(G_r, axis1=1, axis2=2)
        fluct_r = np.sum((self.mult[:, None] / (4.0 * math.pi)) * g_diag, axis=0)
        rho_r = (math.sqrt(self.n0) + phi_r) ** 2 + fluct_r
        dN_dR = 4.0 * math.pi * (self.r**2) * (rho_r - self.n0)
        Delta_N = float(np.dot(self.wr, dN_dR))
        N_ex = float(np.sum(phi_v * phi_v) + np.sum(self.mult * np.trace(G_a, axis1=1, axis2=2)))
        return {
            "r": self.r,
            "rho_r": rho_r,
            "rho_over_n0": rho_r / self.n0 if self.n0 > 0.0 else rho_r,
            "dN_dR": dN_dR,
            "Delta_N": Delta_N,
            "N_ex": N_ex,
        }

    def radial_density_de(
        self, b0: float, b1: np.ndarray, a2: np.ndarray
    ) -> dict[str, np.ndarray | float]:
        r"""Compute exact radial bath density $\rho(r)$, $\rho(r)/n_0$, $\mathrm{d}N/\mathrm{d}R$, and $\Delta N$ for 0/1/2-excitation DE."""
        b1_v = np.asarray(b1, dtype=np.float64)
        a2_a = np.asarray(a2, dtype=np.float64)
        # <DE| b_r |DE> = (1/sqrt(4pi)) sum_i T[0, r, i] * (b0 * b1_i + sqrt(2) * (a2[0] @ b1)_i)
        mean_k = float(b0) * b1_v + math.sqrt(2.0) * (a2_a[0] @ b1_v)
        mean_r = self.T_phi @ mean_k
        # <DE| b_r^dag b_r |DE> = |beta(r)|^2 + (1 / (2 pi)) sum_l [T[l] (a2[l]^2) T[l]^T]_{rr}
        beta_r = self.T_phi @ b1_v
        a2_sq = np.matmul(a2_a, a2_a)
        # Diagonal of T @ a2_sq @ T^T efficiently in O(L * Nr * Nk^2):
        Ta2 = np.matmul(self.T, a2_sq)  # (L+1, Nr, Nk)
        diag_2b = np.sum(Ta2 * self.T, axis=(0, 2)) / (2.0 * math.pi)
        n_ex_r = beta_r * beta_r + diag_2b
        rho_r = self.n0 + 2.0 * math.sqrt(self.n0) * mean_r + n_ex_r
        dN_dR = 4.0 * math.pi * (self.r**2) * (rho_r - self.n0)
        Delta_N = float(np.dot(self.wr, dN_dR))
        N_ex = float(np.sum(b1_v * b1_v) + 2.0 * np.sum(a2_a * a2_a))
        return {
            "r": self.r,
            "rho_r": rho_r,
            "rho_over_n0": rho_r / self.n0 if self.n0 > 0.0 else rho_r,
            "dN_dR": dN_dR,
            "Delta_N": Delta_N,
            "N_ex": N_ex,
        }

    # --- Solver 1: Coherent-state / Gross–Pitaevskii (CS1 / CS2 / CS3) ---

    def solve_coherent(
        self,
        *,
        mode: str = "CS1",
        init_phi: np.ndarray | None = None,
        max_iter: int = 80,
        tol: float = 1e-11,
    ) -> dict[str, float | bool | int | np.ndarray]:
        r"""Solve the coherent-state (mean-field GPE) problem via safeguarded damped Newton (`2306.09075` Table 1).

        Modes:

        - `'CS1'` (default): full Born approximation ($U_2 = U_3 = U_4 = U_B$), equivalent to GPE.
        - `'CS2'`: hybrid Born ($U_2 = U_3 = U_B,\, U_4 = U$), exact $\xi = 0$ subclass of hybrid GS ($E_{\mathrm{GS}} \le E_{\mathrm{CS2}}$).
        - `'CS3'`: unrenormalized bare repulsion ($U_2 = U_3 = U_4 = U$).
        """
        if mode not in ("CS1", "CS2", "CS3"):
            raise ValueError(f"mode must be 'CS1', 'CS2', or 'CS3', got {mode!r}.")
        U2 = self.U_B if mode in ("CS1", "CS2") else self.U
        U3 = U2
        U4 = self.U_B if mode == "CS1" else self.U
        Vk2 = self.V_BB_k_UB if mode in ("CS1", "CS2") else self.V_BB_k_U
        A0 = self.h1[0] + np.diag(2.0 * self.n0 * Vk2)
        K0 = self.K_unit[0]
        T = self.T_phi
        sn0 = math.sqrt(self.n0)

        def eval_eg(phi_v: np.ndarray):
            pr = T @ phi_v
            pr2 = pr * pr
            K_pr = K0 @ pr
            K_pr2 = K0 @ pr2
            E_val = (
                self.E0
                + 2.0 * float(np.dot(self.f_vec, phi_v))
                + float(phi_v @ (A0 @ phi_v))
                + 16.0 * (math.pi**2) * sn0 * U3 * float(np.dot(pr2, K_pr))
                + 4.0 * (math.pi**2) * U4 * float(np.dot(pr2, K_pr2))
            )
            g_r = 16.0 * (math.pi**2) * (sn0 * U3 * (2.0 * pr * K_pr + K_pr2) + U4 * (pr * K_pr2))
            grad = 2.0 * (self.f_vec + A0 @ phi_v) + T.T @ g_r
            return E_val, grad, pr, K_pr, K_pr2

        if init_phi is not None:
            phi = np.asarray(init_phi, dtype=np.float64).copy()
        else:
            evA = np.linalg.eigvalsh(A0)
            if evA[0] > 1e-6:
                phi = np.linalg.solve(A0, -self.f_vec)
                nrm_p = float(np.linalg.norm(phi))
                if nrm_p > 20.0:
                    phi *= 2.0 / nrm_p
            else:
                phi = np.zeros(self.Nk, dtype=np.float64)

        E_cur, grad, pr, K_pr, K_pr2 = eval_eg(phi)
        gnorm = float(np.linalg.norm(grad))
        converged = False
        iters = 0
        for it in range(max_iter):
            iters = it + 1
            gnorm = float(np.linalg.norm(grad))
            if gnorm < tol * max(1.0, abs(E_cur)):
                converged = True
                break
            H_r = 16.0 * (math.pi**2) * (
                sn0 * U3 * (2.0 * np.diag(K_pr) + 2.0 * (pr[:, None] * K0 + K0 * pr[None, :]))
                + U4 * (np.diag(K_pr2) + 2.0 * (pr[:, None] * K0 * pr[None, :]))
            )
            H = 2.0 * A0 + T.T @ H_r @ T
            H = 0.5 * (H + H.T)
            ev, V = np.linalg.eigh(H)
            ev_pos = np.maximum(ev, 1e-6 * max(1.0, float(np.max(ev))))
            step = -V @ ((V.T @ grad) / ev_pos)
            alpha = 1.0
            accepted = False
            for _ in range(25):
                phi_c = phi + alpha * step
                E_c, grad_c, pr_c, K_pr_c, K_pr2_c = eval_eg(phi_c)
                if E_c <= E_cur + 1e-13 * max(1.0, abs(E_cur)):
                    phi, E_cur, grad, pr, K_pr, K_pr2 = phi_c, E_c, grad_c, pr_c, K_pr_c, K_pr2_c
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

        dens = self.radial_density_coherent(phi)
        N_ex = float(dens["N_ex"])
        return {
            "E": E_cur,
            "Z": math.exp(-min(N_ex, 700.0)),
            "N_ex": N_ex,
            "Delta_N": float(dens["Delta_N"]),
            "phi": phi,
            "rho_r": dens["rho_r"],
            "dN_dR": dens["dN_dR"],
            "converged": converged or (gnorm < 1e-8 * max(1.0, abs(E_cur))),
            "iters": iters,
            "gnorm": gnorm,
            "mode": mode,
        }

    # --- Solver 2: Correlated Gaussian State (displaced + squeezed, polaron & cluster branches) ---

    def solve_gaussian(
        self,
        *,
        init: tuple[np.ndarray, np.ndarray] | None = None,
        branch: str = "polaron",
        max_iter: int = 500,
        tol: float = 1e-7,
    ) -> dict[str, float | bool | int | str | np.ndarray | tuple[np.ndarray, np.ndarray]]:
        r"""Solve the correlated Gaussian-state ansatz via DIIS-accelerated Riemannian imaginary-time evolution.

        Preserves exact symplectic purity $(I + 2G)^2 - 4F^2 = I$ via $X = (I - \xi^2)^{-1}$ and
        supports both `branch='polaron'` (weak-coupling/CS initialization) and `branch='cluster'`
        (localized cluster initialization for resolving the metastable first-order coexistence window).
        """
        eye = np.eye(self.Nk, dtype=np.float64)
        L1 = self.l_max + 1
        Nk = self.Nk
        mult = self.mult

        if init is not None:
            phi = np.asarray(init[0], dtype=np.float64).copy()
            xi = np.asarray(init[1], dtype=np.float64).copy()
            xi = 0.5 * (xi + np.swapaxes(xi, -1, -2))
        elif branch == "cluster":
            prof = np.exp(-0.5 * (self.k * self.L_g) ** 2)
            prof /= max(float(np.linalg.norm(prof)), 1e-30)
            phi = 2.5 * prof
            xi = np.zeros((L1, Nk, Nk), dtype=np.float64)
            for l_idx in range(L1):
                xi[l_idx] = (0.55 ** (l_idx + 1)) * np.outer(prof, prof)
        else:
            cs = self.solve_coherent(mode="CS1")
            phi = cs["phi"].copy()
            xi = np.zeros((L1, Nk, Nk), dtype=np.float64)

        def xi_to_GF(xi_arr: np.ndarray):
            M_mat = eye[None, :, :] - np.matmul(xi_arr, xi_arr)
            M_mat = 0.5 * (M_mat + np.swapaxes(M_mat, -1, -2))
            try:
                L_chol = np.linalg.cholesky(M_mat)
            except np.linalg.LinAlgError:
                return None
            Linv = np.linalg.solve(L_chol, np.broadcast_to(eye, M_mat.shape))
            X = np.matmul(np.swapaxes(Linv, -1, -2), Linv)
            X = 0.5 * (X + np.swapaxes(X, -1, -2))
            G_a = X - eye[None, :, :]
            F_a = np.matmul(X, xi_arr)
            F_a = 0.5 * (F_a + np.swapaxes(F_a, -1, -2))
            return G_a, F_a

        def pack(p_v: np.ndarray, x_a: np.ndarray) -> np.ndarray:
            return np.concatenate([p_v, x_a.ravel()])

        def unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            p_v = z[:Nk]
            x_a = z[Nk:].reshape((L1, Nk, Nk))
            x_a = 0.5 * (x_a + np.swapaxes(x_a, -1, -2))
            return p_v, x_a

        gf = xi_to_GF(xi)
        if gf is None:
            raise ValueError("Initial squeezing matrix `xi` violates `||xi||_2 < 1`.")
        G, F = gf
        E_cur, eta, E_mat, D_mat = self.gs_energy_and_fields(phi, G, F)
        R = D_mat + np.matmul(E_mat, xi) + np.matmul(xi, E_mat) + np.matmul(np.matmul(xi, D_mat), xi)
        R = 0.5 * (R + np.swapaxes(R, -1, -2))

        m_diis = 8
        X_hist: list[np.ndarray] = []
        F_hist: list[np.ndarray] = []
        dt = 1.5
        gnorm = float("inf")
        converged = False
        iters = 0

        for it in range(max_iter):
            iters = it + 1
            gnorm = max(float(np.max(np.abs(eta))), float(np.max(np.abs(R))))
            scale_E = max(1.0, abs(E_cur))
            if gnorm < tol * scale_E:
                converged = True
                break

            d_phi = np.maximum(np.diag(E_mat[0]), 1e-4)
            d_E = np.diagonal(E_mat, axis1=1, axis2=2)
            d_xi = np.maximum(d_E[:, :, None] + d_E[:, None, :], 1e-4)
            step_phi = -(dt * eta) / (1.0 + dt * d_phi)
            step_xi = -(dt * R) / (1.0 + dt * d_xi)

            x_cur = pack(phi, xi)
            f_cur = pack(step_phi, step_xi)

            accepted = False
            phi_c, xi_c, gf_c = phi, xi, (G, F)
            E_c, eta_c, Em_c, Dm_c = E_cur, eta, E_mat, D_mat

            if len(X_hist) >= 2:
                F_all = F_hist + [f_cur]
                X_all = X_hist + [x_cur]
                k_d = len(F_all)
                F_mat = np.column_stack(F_all)
                B = np.empty((k_d + 1, k_d + 1), dtype=np.float64)
                B[:k_d, :k_d] = F_mat.T @ F_mat
                diag_b = float(np.max(np.diag(B[:k_d, :k_d])))
                B[:k_d, :k_d] += (1e-12 * max(diag_b, 1e-30)) * np.eye(k_d)
                B[:k_d, k_d] = 1.0
                B[k_d, :k_d] = 1.0
                B[k_d, k_d] = 0.0
                rhs = np.zeros(k_d + 1, dtype=np.float64)
                rhs[k_d] = 1.0
                try:
                    coeffs = np.linalg.solve(B, rhs)[:k_d]
                    if np.all(np.isfinite(coeffs)) and float(np.max(np.abs(coeffs))) < 25.0:
                        X_mat = np.column_stack(X_all)
                        x_diis = X_mat @ coeffs + 0.85 * (F_mat @ coeffs)
                        phi_try, xi_try = unpack(x_diis)
                        gf_try = xi_to_GF(xi_try)
                        if gf_try is not None:
                            E_try, eta_try, Em_try, Dm_try = self.gs_energy_and_fields(
                                phi_try, gf_try[0], gf_try[1]
                            )
                            if E_try <= E_cur + 1e-12 * scale_E:
                                phi_c, xi_c, gf_c = phi_try, xi_try, gf_try
                                E_c, eta_c, Em_c, Dm_c = E_try, eta_try, Em_try, Dm_try
                                accepted = True
                except np.linalg.LinAlgError:
                    pass

            if not accepted:
                for _ in range(22):
                    phi_try = phi - (dt * eta) / (1.0 + dt * d_phi)
                    xi_try = xi - (dt * R) / (1.0 + dt * d_xi)
                    xi_try = 0.5 * (xi_try + np.swapaxes(xi_try, -1, -2))
                    gf_try = xi_to_GF(xi_try)
                    if gf_try is not None:
                        E_try, eta_try, Em_try, Dm_try = self.gs_energy_and_fields(
                            phi_try, gf_try[0], gf_try[1]
                        )
                        if E_try <= E_cur + 1e-13 * scale_E:
                            phi_c, xi_c, gf_c = phi_try, xi_try, gf_try
                            E_c, eta_c, Em_c, Dm_c = E_try, eta_try, Em_try, Dm_try
                            dt = min(dt * 1.25, 40.0)
                            accepted = True
                            break
                    dt *= 0.45
                    X_hist.clear()
                    F_hist.clear()
                if not accepted:
                    break

            if len(X_hist) >= m_diis:
                X_hist.pop(0)
                F_hist.pop(0)
            X_hist.append(x_cur)
            F_hist.append(f_cur)

            dE = abs(E_cur - E_c)
            phi, xi, G, F = phi_c, xi_c, gf_c[0], gf_c[1]
            E_cur, eta, E_mat, D_mat = E_c, eta_c, Em_c, Dm_c
            R = D_mat + np.matmul(E_mat, xi) + np.matmul(xi, E_mat) + np.matmul(np.matmul(xi, D_mat), xi)
            R = 0.5 * (R + np.swapaxes(R, -1, -2))
            if it > 15 and dE < 1e-12 * scale_E and gnorm < 1e-5 * scale_E:
                converged = True
                break

        dens = self.radial_density_gaussian(phi, G)
        logZ = -float(phi @ ((eye - xi[0]) @ phi))
        _, ld = np.linalg.slogdet(eye[None, :, :] - np.matmul(xi, xi))
        logZ += 0.5 * float(np.sum(mult * ld))
        Z = math.exp(max(logZ, -700.0))
        return {
            "E": E_cur,
            "Z": Z,
            "N_ex": float(dens["N_ex"]),
            "Delta_N": float(dens["Delta_N"]),
            "phi": phi,
            "xi": xi,
            "G": G,
            "F": F,
            "state": (phi, xi),
            "rho_r": dens["rho_r"],
            "dN_dR": dens["dN_dR"],
            "converged": converged or (gnorm < 1e-4 * max(1.0, abs(E_cur))),
            "iters": iters,
            "gnorm": gnorm,
            "branch": branch,
        }

    # --- Solver 3: Exact 0/1/2-excitation correlated superposition (DE / Chevy-2) ---

    def de_matvec(
        self, b0: float, b1: np.ndarray, a2: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        r"""Exact symmetric matrix-free Hamiltonian action $H |\mathrm{DE}\rangle$ on $(\beta_0, \beta_k, \alpha^{(\ell)}_{kq})$ (`2306.09075` Eqs. 89–91)."""
        Vk2 = self.V_BB_k_UB if self.hybrid_born else self.V_BB_k_U
        q_fac = 2.0 if self.hybrid_born else 1.0
        eps_u = q_fac * self.n0 * Vk2

        # 0-boson sector:
        out0 = self.E0 * float(b0) + float(np.dot(self.f_vec, b1))
        if not self.hybrid_born:
            # Raw Eq. (90) includes anomalous pair creation n0 / sqrt(2) * sum_l sqrt(2l+1) sum_i Vk2[i] a2[l, i, i]
            sqrt_m = np.sqrt(self.mult)
            out0 += (self.n0 / math.sqrt(2.0)) * float(
                np.sum(sqrt_m[:, None] * Vk2[None, :] * np.diagonal(a2, axis1=1, axis2=2))
            )

        # 1-boson sector:
        out1 = (
            self.E0 * b1
            + self.f_vec * float(b0)
            + (self.h1[0] @ b1)
            + eps_u * b1
            + math.sqrt(2.0) * (a2[0] @ self.f_vec)
        )

        # 2-boson sector: kinetic + V_IB + quadratic V_BB + linear V_IB + LLP recoil:
        h_eff = self.h1 + np.broadcast_to(np.diag(eps_u), (self.l_max + 1, self.Nk, self.Nk))
        ha = np.matmul(h_eff, a2)
        out2 = self.E0 * a2 + ha + np.swapaxes(ha, -1, -2)
        out2[0] += (math.sqrt(2.0) * 0.5) * (np.outer(self.f_vec, b1) + np.outer(b1, self.f_vec))
        if not self.hybrid_born:
            sqrt_m = np.sqrt(self.mult)
            idx_k = np.arange(self.Nk)
            out2[:, idx_k, idx_k] += (self.n0 / math.sqrt(2.0)) * float(b0) * sqrt_m[:, None] * Vk2[None, :]
        if self.l_max >= 1:
            c_l = np.array(
                [(l_idx + 1.0) / math.sqrt((2 * l_idx + 1.0) * (2 * l_idx + 3.0)) for l_idx in range(self.l_max)],
                dtype=np.float64,
            )
            out2[:-1] -= c_l[:, None, None] * self.kk_M[None, :, :] * a2[1:]
            out2[1:] -= c_l[:, None, None] * self.kk_M[None, :, :] * a2[:-1]

        # Real-space finite-range V_BB cubic (U3) & exact quartic (U):
        U3 = self.U_B if self.hybrid_born else self.U
        Tt = np.swapaxes(self.T, -1, -2)
        b1_r = self.T_phi @ b1
        a2_r = np.matmul(np.matmul(self.T, a2), Tt)
        Kl = self.K_unit[: self.l_max + 1]
        sqrt_m = np.sqrt(self.mult)

        pref3 = 2.0 * math.pi * math.sqrt(2.0 * self.n0) * U3
        if pref3 != 0.0:
            g_b1r = pref3 * np.sum(sqrt_m[:, None, None] * Kl * a2_r, axis=(0, 2))
            out1 = out1 + self.T_phi.T @ g_b1r
            g_a2r = 0.5 * pref3 * sqrt_m[:, None, None] * Kl * (b1_r[None, :, None] + b1_r[None, None, :])
        else:
            g_a2r = np.zeros_like(a2_r)

        if self.U != 0.0:
            g_a2r = g_a2r + self.U * np.einsum("lmab,mab->lab", self.W_DE_unit, a2_r)
        out2 = out2 + np.matmul(np.matmul(Tt, g_a2r), self.T)
        out2 = 0.5 * (out2 + np.swapaxes(out2, -1, -2))
        return out0, out1, out2

    def solve_double_excitation(
        self,
        *,
        init_vec: np.ndarray | None = None,
        sector: str = "full",
        max_iter: int = 120,
        tol: float = 1e-9,
    ) -> dict[str, float | bool | int | np.ndarray]:
        r"""Solve the 0/1/2-excitation correlated superposition via diagonally preconditioned Davidson.

        Parameters
        ----------
        sector : str
            Subspace to solve:

            - `'full'`: solves $\mathcal{H}_0 \oplus \mathcal{H}_1 \oplus \mathcal{H}_2$ (at $n_0 = 0$, checks $\mathcal{H}_1$ and $\mathcal{H}_2$ bound states too);
            - `'pair'`: restricts strictly to $\mathcal{H}_2$ (exact 3-body impurity + 2-boson trimer with $V_{BB}$);
            - `'single'`: restricts strictly to $\mathcal{H}_1$ (exact 2-body impurity + 1-boson dimer).
        """
        Nk, L1 = self.Nk, self.l_max + 1
        q_fac = 2.0 if self.hybrid_born else 1.0
        Vk2 = self.V_BB_k_UB if self.hybrid_born else self.V_BB_k_U
        eps_k = self.k**2 / (2.0 * self.mu_r) + q_fac * self.n0 * Vk2
        diag_h = np.diagonal(self.h1, axis1=1, axis2=2) + q_fac * self.n0 * Vk2[None, :]

        if sector == "single":
            H1_mat = self.E0 * np.eye(Nk) + self.h1[0] + np.diag(q_fac * self.n0 * Vk2)
            evals, evecs = np.linalg.eigh(0.5 * (H1_mat + H1_mat.T))
            b1 = evecs[:, 0]
            a2 = np.zeros((L1, Nk, Nk), dtype=np.float64)
            dens = self.radial_density_de(0.0, b1, a2)
            return {
                "E": float(evals[0]),
                "Z": 0.0,
                "N_ex": 1.0,
                "Delta_N": float(dens["Delta_N"]),
                "b0": 0.0,
                "b1": b1,
                "a2": a2,
                "rho_r": dens["rho_r"],
                "dN_dR": dens["dN_dR"],
                "converged": True,
                "iters": 1,
                "rnorm": 0.0,
            }

        d0 = np.array([self.E0], dtype=np.float64)
        d1 = self.E0 + diag_h[0]
        d2 = self.E0 + diag_h[:, :, None] + diag_h[:, None, :]
        D_flat = np.concatenate([d0, d1, d2.ravel()])

        def pack(b0: float, b1: np.ndarray, a2: np.ndarray) -> np.ndarray:
            return np.concatenate([np.array([b0], dtype=np.float64), b1, a2.ravel()])

        def unpack(v: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            b0 = float(v[0])
            b1 = v[1 : 1 + Nk]
            a2 = v[1 + Nk :].reshape((L1, Nk, Nk))
            a2 = 0.5 * (a2 + np.swapaxes(a2, -1, -2))
            return b0, b1, a2

        def mv_full(v: np.ndarray) -> np.ndarray:
            b0, b1, a2 = unpack(v)
            if sector == "pair":
                _, _, o2 = self.de_matvec(0.0, np.zeros(Nk, dtype=np.float64), a2)
                return pack(0.0, np.zeros(Nk, dtype=np.float64), o2)
            return pack(*self.de_matvec(b0, b1, a2))

        def run_davidson(seeds: list[np.ndarray], pair_only: bool = False):
            V: list[np.ndarray] = []
            for u in seeds:
                u_w = u.copy()
                if pair_only:
                    u_w[: 1 + Nk] = 0.0
                for q in V:
                    u_w = u_w - float(np.dot(q, u_w)) * q
                nrm = float(np.linalg.norm(u_w))
                if nrm > 1e-12:
                    V.append(u_w / nrm)
            HV = [mv_full(q) for q in V]
            m_max = 30
            k_keep = 4
            E_cur = 0.0
            psi = V[0]
            rnorm = float("inf")
            converged = False
            iters = 0
            for it in range(max_iter):
                iters = it + 1
                V_mat = np.column_stack(V)
                HV_mat = np.column_stack(HV)
                H_sub = V_mat.T @ HV_mat
                H_sub = 0.5 * (H_sub + H_sub.T)
                evals, evecs = np.linalg.eigh(H_sub)
                E_cur = float(evals[0])
                c0 = evecs[:, 0]
                psi = V_mat @ c0
                Hpsi = HV_mat @ c0
                res = Hpsi - E_cur * psi
                rnorm = float(np.linalg.norm(res))
                if rnorm < tol * max(1.0, abs(E_cur)):
                    converged = True
                    break
                denom = D_flat - E_cur
                scale = max(1e-5, 1e-3 * abs(E_cur))
                denom = np.where(np.abs(denom) < scale, np.where(denom >= 0.0, scale, -scale), denom)
                t = res / denom
                if pair_only:
                    t[: 1 + Nk] = 0.0
                b0_t, b1_t, a2_t = unpack(t)
                t = pack(b0_t, b1_t, a2_t)
                if len(V) >= m_max:
                    n_k = min(k_keep, len(V))
                    V = [V_mat @ evecs[:, j] for j in range(n_k)]
                    HV = [HV_mat @ evecs[:, j] for j in range(n_k)]
                for _ in range(2):
                    for q in V:
                        t = t - float(np.dot(q, t)) * q
                nt = float(np.linalg.norm(t))
                if nt < 1e-14:
                    converged = True
                    break
                t /= nt
                V.append(t)
                HV.append(mv_full(t))
            return E_cur, psi, converged, iters, rnorm

        # Build physically motivated seeds:
        p2 = np.exp(-0.5 * (self.k * self.L_g) ** 2)
        a2_s = np.zeros((L1, Nk, Nk), dtype=np.float64)
        a2_s[0] = np.outer(p2, p2)
        if L1 > 1:
            a2_s[1] = 0.35 * np.outer(self.k * p2, self.k * p2)
        v2 = np.zeros_like(D_flat)
        v2[1 + Nk :] = a2_s.ravel() / max(float(np.linalg.norm(a2_s)), 1e-30)

        if sector == "pair":
            seeds = [v2] if init_vec is None else [init_vec, v2]
            E_cur, psi, converged, iters, rnorm = run_davidson(seeds, pair_only=True)
        elif self.n0 == 0.0:
            # At n0 = 0, H_0, H_1, and H_2 decouple: compare exact vacuum (0), dimer (H_1), and trimer (H_2)!
            res_1 = self.solve_double_excitation(sector="single")
            res_2 = self.solve_double_excitation(sector="pair", max_iter=max_iter, tol=tol)
            if res_2["E"] <= min(0.0, res_1["E"]):
                return res_2
            if res_1["E"] <= 0.0:
                return res_1
            b1_z = np.zeros(Nk, dtype=np.float64)
            a2_z = np.zeros((L1, Nk, Nk), dtype=np.float64)
            dens = self.radial_density_de(1.0, b1_z, a2_z)
            return {
                "E": 0.0,
                "Z": 1.0,
                "N_ex": 0.0,
                "Delta_N": 0.0,
                "b0": 1.0,
                "b1": b1_z,
                "a2": a2_z,
                "rho_r": dens["rho_r"],
                "dN_dR": dens["dN_dR"],
                "converged": True,
                "iters": 1,
                "rnorm": 0.0,
            }
        else:
            v0 = np.zeros_like(D_flat)
            v0[0] = 1.0
            v1 = np.zeros_like(D_flat)
            b1_s = -self.f_vec / np.maximum(eps_k, 1e-4)
            n1 = float(np.linalg.norm(b1_s))
            v1[1 : 1 + Nk] = (b1_s / n1) if n1 > 1e-14 else (p2 / float(np.linalg.norm(p2)))
            seeds = [v0, v1, v2] if init_vec is None else [init_vec, v0, v1, v2]
            E_cur, psi, converged, iters, rnorm = run_davidson(seeds, pair_only=False)

        b0, b1, a2 = unpack(psi)
        if b0 < 0.0:
            b0, b1, a2 = -b0, -b1, -a2
        dens = self.radial_density_de(b0, b1, a2)
        return {
            "E": E_cur,
            "Z": float(b0 * b0),
            "N_ex": float(dens["N_ex"]),
            "Delta_N": float(dens["Delta_N"]),
            "b0": b0,
            "b1": b1,
            "a2": a2,
            "vec": pack(b0, b1, a2),
            "rho_r": dens["rho_r"],
            "dN_dR": dens["dN_dR"],
            "converged": converged,
            "iters": iters,
            "rnorm": rnorm,
        }

    def solve_all_ansatze(
        self,
        *,
        cs_mode: str = "CS1",
        gs_init: tuple[np.ndarray, np.ndarray] | None = None,
        gs_cluster_init: tuple[np.ndarray, np.ndarray] | None = None,
        include_cluster_branch: bool = False,
        de_init: np.ndarray | None = None,
        gs_max_iter: int = 500,
        de_max_iter: int = 120,
    ) -> dict[str, dict]:
        """Solve Coherent, Correlated Gaussian, and 0/1/2-excitation DE side-by-side on the same basis & Hamiltonian."""
        out = {
            "CS": self.solve_coherent(mode=cs_mode),
            "GS": self.solve_gaussian(init=gs_init, branch="polaron", max_iter=gs_max_iter),
            "DE": self.solve_double_excitation(init_vec=de_init, max_iter=de_max_iter),
        }
        if include_cluster_branch:
            out["GS_cluster"] = self.solve_gaussian(
                init=gs_cluster_init, branch="cluster", max_iter=gs_max_iter
            )
        return out


def solve_beyond_bogoliubov_coherent(
    M_over_m: float,
    inv_a_IB: float,
    n0: float,
    a_B: float,
    *,
    L_g: float = 1.0,
    L_U: float = 2.3,
    n_grid: int = 24,
    l_max: int = 3,
    mode: str = "CS1",
    m: float = 1.0,
) -> dict[str, float | bool | int | np.ndarray]:
    """Convenience wrapper for continuum coherent-state (GPE) solver with $V_{BB}$ (`2306.09075`)."""
    model = BeyondBogoliubovBosePolaron.create(
        M_over_m, inv_a_IB, n0, a_B, L_g=L_g, L_U=L_U, n_grid=n_grid, l_max=l_max, m=m
    )
    return model.solve_coherent(mode=mode)


def solve_beyond_bogoliubov_gaussian(
    M_over_m: float,
    inv_a_IB: float,
    n0: float,
    a_B: float,
    *,
    L_g: float = 1.0,
    L_U: float = 2.3,
    n_grid: int = 24,
    l_max: int = 3,
    branch: str = "polaron",
    init: tuple[np.ndarray, np.ndarray] | None = None,
    m: float = 1.0,
) -> dict[str, float | bool | int | str | np.ndarray | tuple[np.ndarray, np.ndarray]]:
    """Convenience wrapper for continuum beyond-Bogoliubov Gaussian-state solver with $V_{BB}$ (`2306.09075`)."""
    model = BeyondBogoliubovBosePolaron.create(
        M_over_m, inv_a_IB, n0, a_B, L_g=L_g, L_U=L_U, n_grid=n_grid, l_max=l_max, m=m
    )
    return model.solve_gaussian(init=init, branch=branch)


def solve_beyond_bogoliubov_de(
    M_over_m: float,
    inv_a_IB: float,
    n0: float,
    a_B: float,
    *,
    L_g: float = 1.0,
    L_U: float = 2.3,
    n_grid: int = 24,
    l_max: int = 3,
    sector: str = "full",
    m: float = 1.0,
) -> dict[str, float | bool | int | np.ndarray]:
    """Convenience wrapper for continuum 0/1/2-excitation correlated superposition solver with $V_{BB}$ (`2306.09075`)."""
    model = BeyondBogoliubovBosePolaron.create(
        M_over_m, inv_a_IB, n0, a_B, L_g=L_g, L_U=L_U, n_grid=n_grid, l_max=l_max, m=m
    )
    return model.solve_double_excitation(sector=sector)


# ---------------------------------------------------------------------------
# Zero-density exact H_1 (+) H_2 tangent equivalence theorem (paper_coverage.md §5)
# ---------------------------------------------------------------------------


def _cluster_spectral_weights(
    evals: np.ndarray, weights: np.ndarray, *, rtol: float = 1e-9
) -> tuple[np.ndarray, np.ndarray]:
    """Group degenerate eigenvalues within `rtol` and sum their basis-invariant weights."""
    order = np.argsort(evals)
    ev = evals[order]
    wt = weights[order]
    scale = max(float(np.max(np.abs(ev))), 1.0)
    c_ev: list[float] = []
    c_wt: list[float] = []
    i = 0
    n = ev.size
    while i < n:
        j = i + 1
        while j < n and abs(ev[j] - ev[i]) <= rtol * scale:
            j += 1
        c_ev.append(float(np.mean(ev[i:j])))
        c_wt.append(float(np.sum(wt[i:j])))
        i = j
    return np.asarray(c_ev, dtype=np.float64), np.asarray(c_wt, dtype=np.float64)


def verify_zero_density_tangent_equivalence(
    H_vac,
    times: np.ndarray | None = None,
    *,
    s1: np.ndarray | None = None,
    s2: np.ndarray | None = None,
) -> dict[str, float | int | np.ndarray]:
    r"""Verify the zero-density $T_0 \mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$ tangent equivalence theorem (`paper_coverage.md §5`).

    At zero condensate density ($n_0 = 0$) in a common finite orthonormal basis with quartic LLP
    recoil (`H_vac: BosePolaronRecoil`), the linearized projective tangent evolution of the full
    displaced + squeezed `BosonGaussian` family at the vacuum is strictly equivalent to exact
    Schrödinger evolution generated by $H - E_0$ on $\mathcal{H}_1 \oplus \mathcal{H}_2$ for both
    one-boson ($|s_1\rangle$) and two-boson pair ($|s_2\rangle$) variations (exact signed
    eigenfrequencies, basis-invariant spectral weights $\|\Pi_\lambda s\|^2$, and complex survival
    amplitudes $\langle s | e^{-i t (H - E_0)} | s \rangle$ to machine precision $< 10^{-11}$,
    including negative bound-state eigenvalues). In contrast, displacement-only `Coherent` has
    $T_0 \mathcal{M}_{\mathrm{Coh}} = \mathcal{H}_1$ and misses 100% of the pair sector.
    """
    from ..observable import tangent as obs_tangent
    from ..vqs import BosonGaussian, Coherent
    from ..vqs.exact_sector import truncated_boson_012_hamiltonian

    M = int(H_vac.omega.shape[0])
    n_pairs = M * (M + 1) // 2
    if times is None:
        times_arr = np.linspace(0.0, 8.0, 81, dtype=np.float64)
    else:
        times_arr = np.asarray(times, dtype=np.float64)

    # 1. Independent exact diagonalization of (H - E_0) in H_1 (+) H_2:
    H_012, _ = truncated_boson_012_hamiltonian(H_vac.omega, H_vac.V, H_vac.W)
    E_0 = float(np.real(H_012[0, 0]))
    H_12 = H_012[1:, 1:] - E_0 * np.eye(M + n_pairs, dtype=np.complex128)
    evals_12, evecs_12 = np.linalg.eigh(0.5 * (H_12 + H_12.conj().T))

    # Unit initial variations in H_1, H_2, and equal 1+2 superposition:
    if s1 is None:
        rng1 = np.random.default_rng(202405)
        s1_vec = rng1.normal(size=M) + 1j * rng1.normal(size=M)
    else:
        s1_vec = np.asarray(s1, dtype=np.complex128)
    s1_vec = s1_vec / np.linalg.norm(s1_vec)

    if s2 is None:
        rng2 = np.random.default_rng(202406)
        s2_vec = rng2.normal(size=n_pairs) + 1j * rng2.normal(size=n_pairs)
    else:
        s2_vec = np.asarray(s2, dtype=np.complex128)
    s2_vec = s2_vec / np.linalg.norm(s2_vec)

    psi_s1 = np.zeros(M + n_pairs, dtype=np.complex128)
    psi_s1[:M] = s1_vec
    psi_s2 = np.zeros(M + n_pairs, dtype=np.complex128)
    psi_s2[M:] = s2_vec
    psi_mix = (psi_s1 + psi_s2) / math.sqrt(2.0)

    w_ed_1 = np.abs(evecs_12.conj().T @ psi_s1) ** 2
    w_ed_2 = np.abs(evecs_12.conj().T @ psi_s2) ** 2
    w_ed_mix = np.abs(evecs_12.conj().T @ psi_mix) ** 2
    phase_ed = np.exp(-1j * np.outer(times_arr, evals_12))
    surv_ed_1 = phase_ed @ w_ed_1
    surv_ed_2 = phase_ed @ w_ed_2
    surv_ed_mix = phase_ed @ w_ed_mix

    # 2. Construct exact vacuum tangent perturbations (dDelta_R, dGamma_b) for |s1> + |s2>:
    def variation_gaussian(c1: np.ndarray, d2: np.ndarray) -> BosonGaussian:
        dDelta = np.concatenate([2.0 * c1.real, 2.0 * c1.imag])
        xi = np.zeros((M, M), dtype=np.complex128)
        idx = 0
        for p in range(M):
            for q in range(p, M):
                if p == q:
                    xi[p, p] = math.sqrt(2.0) * d2[idx]
                else:
                    xi[p, q] = d2[idx]
                    xi[q, p] = d2[idx]
                idx += 1
        dGxx = 2.0 * xi.real
        dGpp = -2.0 * xi.real
        dGxp = 2.0 * xi.imag
        dGamma = np.block([[dGxx, dGxp], [dGxp, dGpp]])
        return BosonGaussian(
            jnp.asarray(dDelta, dtype=jnp.float64),
            jnp.asarray(dGamma, dtype=jnp.float64),
        )

    def kahler_linearized_evolution(lin, u_tan: np.ndarray):
        r"""Exact signed spectrum, weights, and survival amplitude $\langle s | e^{t K} | s \rangle$ on Kähler tangent space."""
        g_mat = np.asarray(lin.metric, dtype=np.float64)
        w_mat = np.asarray(lin.symplectic_form, dtype=np.float64)
        K_mat = np.asarray(lin.generator, dtype=np.float64)
        g_mat = 0.5 * (g_mat + g_mat.T)
        w_mat = 0.5 * (w_mat - w_mat.T)

        eg, Ug = np.linalg.eigh(g_mat)
        g_sqrt = (Ug * np.sqrt(eg)[None, :]) @ Ug.T
        g_isqrt = (Ug * (1.0 / np.sqrt(eg))[None, :]) @ Ug.T

        # Whitened skew-symmetric generator K_tilde = g^{1/2} K g^{-1/2} & complex structure J_tilde:
        K_tilde = g_sqrt @ K_mat @ g_isqrt
        J_tilde = -(g_isqrt @ w_mat @ g_isqrt)
        evals_J, evecs_J = np.linalg.eigh(-1j * J_tilde)
        U_holo = evecs_J[:, evals_J > 0.0]
        H_holo = U_holo.conj().T @ (1j * K_tilde) @ U_holo
        H_holo = 0.5 * (H_holo + H_holo.conj().T)
        freqs_signed, V_holo = np.linalg.eigh(H_holo)

        z_u = U_holo.conj().T @ (g_sqrt @ u_tan)
        weights = np.abs(V_holo.conj().T @ z_u) ** 2

        # Direct real-space linearized flow u(t) = exp(t K) u_tan, A(t) = 0.5 u^T (g + i w) u(t):
        iK_herm = 0.5 * (1j * K_tilde + (1j * K_tilde).conj().T)
        evals_K, evecs_K = np.linalg.eigh(iK_herm)
        u_w = g_sqrt @ u_tan
        coeff_K = evecs_K.conj().T @ u_w
        u_w_t = (np.exp(-1j * np.outer(times_arr, evals_K)) * coeff_K[None, :]) @ evecs_K.T
        bra_w = 0.5 * (u_w @ (np.eye(g_mat.shape[0]) + 1j * (g_isqrt @ w_mat @ g_isqrt)))
        surv_direct = u_w_t @ bra_w
        return freqs_signed, weights, surv_direct

    # 3. Full displaced + squeezed BosonGaussian at vacuum:
    vac_g = BosonGaussian.vacuum(M)
    lin_g = obs_tangent.linearize(H_vac, vac_g)
    u_g1 = np.asarray(
        lin_g.basis.T @ obs_tangent.real_chart(variation_gaussian(s1_vec, np.zeros(n_pairs)))[0]
    )
    u_g2 = np.asarray(
        lin_g.basis.T @ obs_tangent.real_chart(variation_gaussian(np.zeros(M), s2_vec))[0]
    )
    u_gmix = (u_g1 + u_g2) / math.sqrt(2.0)

    freqs_g, w_g1, surv_g1 = kahler_linearized_evolution(lin_g, u_g1)
    _, w_g2, surv_g2 = kahler_linearized_evolution(lin_g, u_g2)
    _, w_gmix, surv_gmix = kahler_linearized_evolution(lin_g, u_gmix)

    # 4. Displacement-only Coherent at vacuum:
    vac_c = Coherent(jnp.zeros(2 * M, dtype=jnp.float64))
    lin_c = obs_tangent.linearize(H_vac, vac_c)
    dDelta_1 = jnp.asarray(np.concatenate([2.0 * s1_vec.real, 2.0 * s1_vec.imag]), dtype=jnp.float64)
    u_c1 = np.asarray(lin_c.basis.T @ obs_tangent.real_chart(Coherent(dDelta_1))[0])
    u_c2 = np.zeros_like(u_c1)
    u_cmix = u_c1 / math.sqrt(2.0)

    freqs_c, w_c1, surv_c1 = kahler_linearized_evolution(lin_c, u_c1)
    _, w_c2, surv_c2 = kahler_linearized_evolution(lin_c, u_c2)
    _, w_cmix, surv_cmix = kahler_linearized_evolution(lin_c, u_cmix)

    # Basis-invariant cluster-summed weight comparison (handles degenerate spectra cleanly!):
    _, cw_ed_1 = _cluster_spectral_weights(evals_12, w_ed_1)
    _, cw_g_1 = _cluster_spectral_weights(freqs_g, w_g1)
    _, cw_ed_2 = _cluster_spectral_weights(evals_12, w_ed_2)
    _, cw_g_2 = _cluster_spectral_weights(freqs_g, w_g2)

    freq_err_g = float(np.max(np.abs(freqs_g - evals_12)))
    weight_err_g1 = float(np.max(np.abs(cw_g_1 - cw_ed_1))) if cw_g_1.shape == cw_ed_1.shape else float("inf")
    weight_err_g2 = float(np.max(np.abs(cw_g_2 - cw_ed_2))) if cw_g_2.shape == cw_ed_2.shape else float("inf")
    surv_err_g1 = float(np.max(np.abs(surv_g1 - surv_ed_1)))
    surv_err_g2 = float(np.max(np.abs(surv_g2 - surv_ed_2)))
    surv_err_gmix = float(np.max(np.abs(surv_gmix - surv_ed_mix)))
    surv_err_c1 = float(np.max(np.abs(surv_c1 - surv_ed_1)))
    surv_err_c2 = float(np.max(np.abs(surv_c2 - surv_ed_2)))
    surv_err_cmix = float(np.max(np.abs(surv_cmix - surv_ed_mix)))

    return {
        "dim_H1": M,
        "dim_H2": n_pairs,
        "dim_tan_gaussian": int(lin_g.basis.shape[1]),
        "dim_tan_coherent": int(lin_c.basis.shape[1]),
        "kahler_defect_gaussian": float(lin_g.kahler_defect),
        "stationarity_gaussian": float(lin_g.stationarity),
        "freq_err_gaussian": freq_err_g,
        "weight_err_g1": weight_err_g1,
        "weight_err_g2": weight_err_g2,
        "surv_err_g1": surv_err_g1,
        "surv_err_g2": surv_err_g2,
        "surv_err_gmix": surv_err_gmix,
        "surv_err_c1": surv_err_c1,
        "surv_err_c2": surv_err_c2,
        "surv_err_cmix": surv_err_cmix,
        "max_gaussian_err": max(
            freq_err_g, weight_err_g1, weight_err_g2, surv_err_g1, surv_err_g2, surv_err_gmix
        ),
        "pair_weight_captured_gaussian": float(np.sum(w_g2)),
        "pair_weight_captured_coherent": float(np.sum(w_c2)),
        "evals_ed": evals_12,
        "freqs_gaussian": freqs_g,
        "freqs_coherent": freqs_c,
        "weights_ed_1": w_ed_1,
        "weights_ed_2": w_ed_2,
        "weights_ed_mix": w_ed_mix,
        "weights_g1": w_g1,
        "weights_g2": w_g2,
        "weights_gmix": w_gmix,
        "weights_c1": w_c1,
        "weights_c2": w_c2,
        "weights_cmix": w_cmix,
        "times": times_arr,
        "surv_ed_1": surv_ed_1,
        "surv_ed_2": surv_ed_2,
        "surv_ed_mix": surv_ed_mix,
        "surv_g1": surv_g1,
        "surv_g2": surv_g2,
        "surv_gmix": surv_gmix,
        "surv_c1": surv_c1,
        "surv_c2": surv_c2,
        "surv_cmix": surv_cmix,
    }


__all__ = [
    "BeyondBogoliubovBosePolaron",
    "LandauBosePolaron",
    "SphericalBosePolaron",
    "SphericalMomentumGrid",
    "efimov_trimer_energy",
    "efimov_trimer_threshold",
    "find_polaron_instability_a",
    "gaussian_attraction_mug",
    "gaussian_repulsion_mU",
    "solve_beyond_bogoliubov_coherent",
    "solve_beyond_bogoliubov_de",
    "solve_beyond_bogoliubov_gaussian",
    "solve_bose_polaron",
    "solve_vacuum_cluster",
    "vacuum_cluster_critical_a",
    "verify_zero_density_tangent_equivalence",
]
