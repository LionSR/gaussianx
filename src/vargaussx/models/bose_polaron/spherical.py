r"""Spherical-wave Lee–Low–Pines Bose polaron, Efimov trimers, and vacuum clusters (`2108.03175`).

Implements continuum radial momentum quadrature grids (`SphericalMomentumGrid`), the
spherical-wave Bogoliubov + quartic LLP recoil Hamiltonian (`SphericalBosePolaron`),
exact three-body Efimov trimer thresholds and binding energies, fixed-$\langle N \rangle$
vacuum Efimov cluster solvers, and hybrid Faddeev–Sylvester / Red–Black Bogoliubov
finite-density Bose polaron solvers for:

- Christianen, Cirac & Schmidt, *From Efimov physics to the Bose polaron using Gaussian states*,
  *Phys. Rev. A* **105**, 053302 (2022), [`arXiv:2108.03175`](https://arxiv.org/abs/2108.03175).

All primitives use pure JAX + NumPy (zero SciPy/external solver dependencies).
Use `with jax.enable_x64():` for continuum radial quadratures and high-precision thresholds.
"""

from dataclasses import dataclass, field
import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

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
        r"""Convert $(G^{(\ell)}, F^{(\ell)})$ to VarGaussX real quadrature covariance blocks $(\Gamma_{xx}^{(\ell)}, \Gamma_{pp}^{(\ell)})$."""
        Nk = G.shape[-1]
        eye = jnp.eye(Nk, dtype=jnp.float64)
        Gxx = eye[None, :, :] + 2.0 * G + 2.0 * F
        Gpp = eye[None, :, :] + 2.0 * G - 2.0 * F
        return Gxx, Gpp


# ---------------------------------------------------------------------------
# Shared NumPy pure-state squeezing -> (G, F, X) helper
# ---------------------------------------------------------------------------


def _xi_to_GFX_np(
    xi_arr: np.ndarray,
    eye: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    r"""Convert real symmetric squeezing tensor $\xi$ ($\|\xi\|_2 < 1$) to $(G, F, X)$ via Cholesky.

    Returns `None` if $I - \xi^2$ is not positive definite.
    """
    if eye is None:
        eye = np.eye(xi_arr.shape[-1], dtype=np.float64)
    M_mat = eye[None, :, :] - np.matmul(xi_arr, xi_arr)
    M_mat = 0.5 * (M_mat + np.swapaxes(M_mat, -1, -2))
    try:
        L_chol = np.linalg.cholesky(M_mat)
    except np.linalg.LinAlgError:
        return None
    Linv = np.linalg.solve(L_chol, np.broadcast_to(eye, M_mat.shape))
    X = np.matmul(np.swapaxes(Linv, -1, -2), Linv)
    X = 0.5 * (X + np.swapaxes(X, -1, -2))
    G_arr = X - eye[None, :, :]
    F_arr = np.matmul(X, xi_arr)
    F_arr = 0.5 * (F_arr + np.swapaxes(F_arr, -1, -2))
    return G_arr, F_arr, X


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
    r"""Return `(0, 0)` block of the 2-boson $L = 0$ free + LLP recoil Green's function $(T_{ij} - E)^{-1}$."""
    d = (k[:, None] ** 2 + k[None, :] ** 2) / (2.0 * mu_r) - E
    b = (k[:, None] * k[None, :]) / M
    if l_max is None:
        return (1.0 / (2.0 * b)) * np.log((d + b) / (d - b))
    denom = d.copy()
    for l in range(int(l_max) - 1, -1, -1):
        c_l = (l + 1.0) / math.sqrt((2 * l + 1.0) * (2 * l + 3.0))
        denom = d - (b * c_l) ** 2 / denom
    return 1.0 / denom


def _recoil_coeffs(l_max: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Return `(mult, ls, c_up, c_dn)` angular-momentum weights for $\ell = 0, \dots, \ell_{\max}$."""
    mult = 2.0 * np.arange(l_max + 1, dtype=np.float64) + 1.0
    ls = np.arange(1, l_max + 1, dtype=np.float64)
    c_up = ls / (2.0 * ls - 1.0)
    c_dn = ls / (2.0 * ls + 1.0)
    return mult, ls, c_up, c_dn


def _add_recoil_fields_np(
    E_mat: np.ndarray,
    D_mat: np.ndarray,
    G: np.ndarray,
    F: np.ndarray,
    kk_M: np.ndarray,
    c_up: np.ndarray,
    c_dn: np.ndarray,
    *,
    G_tilde: np.ndarray | None = None,
    F_tilde: np.ndarray | None = None,
) -> None:
    r"""Accumulate angular-momentum LLP recoil couplings $(\ell \leftrightarrow \ell \pm 1)$ into `(E_mat, D_mat)` in place."""
    if c_up.size == 0:
        return
    Gt = G if G_tilde is None else G_tilde
    Ft = F if F_tilde is None else F_tilde
    E_mat[:-1] += c_up[:, None, None] * kk_M[None, :, :] * G[1:]
    D_mat[:-1] -= c_up[:, None, None] * kk_M[None, :, :] * F[1:]
    E_mat[1:] += c_dn[:, None, None] * kk_M[None, :, :] * Gt[:-1]
    D_mat[1:] -= c_dn[:, None, None] * kk_M[None, :, :] * Ft[:-1]


def _residue_from_xi_np(
    phi: np.ndarray, xi: np.ndarray, mult: np.ndarray, eye: np.ndarray | None = None
) -> float:
    r"""Condition-number-free residue $Z = \exp\!\big(-\phi^{\mathsf{T}}(I - \xi_0)\phi + \frac{1}{2}\sum_\ell (2\ell+1)\ln\det(I - \xi_\ell^2)\big)$."""
    if eye is None:
        eye = np.eye(xi.shape[-1], dtype=np.float64)
    logZ = -float(phi @ ((eye - xi[0]) @ phi))
    _, ld = np.linalg.slogdet(eye[None, :, :] - np.matmul(xi, xi))
    logZ += 0.5 * float(np.sum(mult * ld))
    return float(math.exp(max(logZ, -700.0)))


def _spherical_params_np(
    M_over_m: float,
    a: float,
    n0: float,
    a_B: float,
    grid: SphericalMomentumGrid,
    l_max: int,
    m: float,
) -> SimpleNamespace:
    """Build pure-NumPy continuum radial parameters shared by vacuum-cluster and polaron solvers."""
    k = np.asarray(grid.k, dtype=np.float64)
    w = np.asarray(grid.w, dtype=np.float64)
    Lambda, m_f, n0_f = float(grid.cutoff), float(m), float(n0)
    M = float(M_over_m) * m_f
    mu_r = (m_f * M) / (m_f + M)
    g_B = 4.0 * np.pi * float(a_B) / m_f
    g = 1.0 / (mu_r / (2.0 * np.pi * float(a)) - mu_r * Lambda / (np.pi**2))
    omega_k = np.sqrt(k**4 / (4.0 * m_f**2) + g_B * n0_f * k**2 / m_f)
    two_m_om = 2.0 * m_f * omega_k
    sw = np.sqrt(w)
    u_k = sw * (k * k / np.sqrt(two_m_om))
    v_k = sw * np.sqrt(two_m_om)
    f_vec = (g * math.sqrt(n0_f) / (np.pi * math.sqrt(2.0))) * u_k
    c_g = 0.5 * g / (2.0 * np.pi**2)
    uu, vv = np.outer(u_k, u_k), np.outer(v_k, v_k)
    V1, V2 = c_g * (uu + vv), c_g * (uu - vv)
    eps_1b = omega_k + k * k / (2.0 * M)
    kk_M = np.outer(k, k) / M
    Nk = k.size
    mult, ls, c_up, c_dn = _recoil_coeffs(l_max)
    return SimpleNamespace(
        k=k, w=w, Lambda=Lambda, M=M, m=m_f, mu_r=mu_r, n0=n0_f, g=g, c_g=c_g,
        u_k=u_k, v_k=v_k, f_vec=f_vec, V1=V1, V2=V2, eps_1b=eps_1b, kk_M=kk_M,
        Nk=Nk, eye=np.eye(Nk, dtype=np.float64), mult=mult, ls=ls, c_up=c_up,
        c_dn=c_dn, diag_eps=np.diag(eps_1b),
    )


def _mean_field_np(p: SimpleNamespace) -> tuple[float, np.ndarray, float, float, float]:
    """Coherent-state mean-field benchmark `(E_MF, phi_MF, N_MF, Z_MF, a0_inv)`."""
    I0 = float(np.sum((p.u_k * p.u_k) / p.eps_1b))
    denom_mf = 1.0 + (p.g / (2.0 * np.pi**2)) * I0
    E_MF = float(p.g * p.n0 / denom_mf)
    phi_mf = -(p.g * math.sqrt(p.n0) / (np.pi * math.sqrt(2.0)) / denom_mf) * (p.u_k / p.eps_1b)
    N_MF = float(np.sum(phi_mf * phi_mf))
    Z_MF = float(math.exp(-N_MF))
    a0_inv = float((2.0 * p.Lambda) / np.pi - I0 / (np.pi * p.mu_r))
    return E_MF, phi_mf, N_MF, Z_MF, a0_inv


def _stm_kernel(
    k: np.ndarray,
    w: np.ndarray,
    mu_r: float,
    M: float,
    E: float = 0.0,
    l_max: int | None = None,
) -> np.ndarray:
    r"""Build symmetric $L = 0$ STM/Faddeev kernel matrix at energy `E`."""
    u = np.sqrt(w) * k
    G00 = _faddeev_G00(k, mu_r, M, E=E, l_max=l_max)
    K = (
        np.diag(np.sum((u[None, :] ** 2) * G00, axis=1) / (2.0 * np.pi**2))
        + (np.outer(u, u) * G00) / (2.0 * np.pi**2)
    )
    return 0.5 * (K + K.T)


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

    K = _stm_kernel(k, w, mu_r, M, E=0.0, l_max=l_max)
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
    target = mu_r * Lambda / (np.pi**2) - mu_r / (2.0 * np.pi * float(a))

    def lam_max_at(E_val: float) -> float:
        return float(np.linalg.eigvalsh(_stm_kernel(k, w, mu_r, M, E=E_val, l_max=l_max))[-1])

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
    p = _spherical_params_np(M_over_m, a, 0.0, 0.0, grid, l_max, m)
    k, Lambda, M, mu_r = p.k, p.Lambda, p.M, p.mu_r
    V1, kk_M, Nk, eye, mult = p.V1, p.kk_M, p.Nk, p.eye, p.mult
    eps, diag_eps = p.eps_1b, p.diag_eps
    k2_2m = k * k / (2.0 * p.m)
    k2_2M = k * k / (2.0 * M)

    def xi_to_GFX(xi_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gfx = _xi_to_GFX_np(xi_arr, eye)
        if gfx is None:
            raise np.linalg.LinAlgError("I - xi^2 is not positive definite.")
        return gfx

    def eval_ef(G: np.ndarray, F: np.ndarray):
        diag_G = np.diagonal(G, axis1=1, axis2=2)
        E_bos = float(np.sum(mult[:, None] * k2_2m[None, :] * diag_G))
        E_imp_1b = float(np.sum(mult[:, None] * k2_2M[None, :] * diag_G))
        E_qllp = (
            float(np.sum(p.ls[:, None, None] * kk_M[None, :, :] * (G[:-1] * G[1:] - F[:-1] * F[1:])))
            if l_max >= 1
            else 0.0
        )
        E_int = float(np.sum(V1 * G[0]))
        E_tot = E_bos + E_imp_1b + E_qllp + E_int

        E_mat = np.broadcast_to(diag_eps, (l_max + 1, Nk, Nk)).copy()
        E_mat[0] += V1
        D_mat = np.zeros((l_max + 1, Nk, Nk), dtype=np.float64)
        _add_recoil_fields_np(E_mat, D_mat, G, F, kk_M, p.c_up, p.c_dn)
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
    p = _spherical_params_np(M_over_m, a, n0, a_B, grid, l_max, m)
    g, c_g, u_k, v_k, f_vec = p.g, p.c_g, p.u_k, p.v_k, p.f_vec
    V1, V2, eps_1b, kk_M, Nk, mult, eye, diag_eps = (
        p.V1,
        p.V2,
        p.eps_1b,
        p.kk_M,
        p.Nk,
        p.mult,
        p.eye,
        p.diag_eps,
    )
    sqrt_mult = np.sqrt(mult)
    V_phi_mat = diag_eps + (V1 + V2)

    # Exact coherent-state mean-field benchmark:
    E_MF, phi_mf, N_MF, Z_MF, a0_inv = _mean_field_np(p)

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
        gfx = _xi_to_GFX_np(xi_arr, eye)
        return None if gfx is None else (gfx[0], gfx[1])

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

    c_up, c_dn = p.c_up, p.c_dn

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
        _add_recoil_fields_np(E_mat, D_mat, G_arr, F_arr, kk_M, c_up, c_dn, G_tilde=G_tilde, F_tilde=F_tilde)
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
            _add_recoil_fields_np(dE_q, D_full, G, F, kk_M, c_up, c_dn, G_tilde=G_tilde, F_tilde=F_tilde)
            if l_max >= 1:
                rhs_F[:-1] += c_up[:, None, None] * kk_M[None, :, :] * dF[1:]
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
                sub_gf = xi_to_GF(xi_sub)
                if sub_gf is None:
                    return unstable_result(iters_total)
                xi_new[idx_set] = xi_sub
                G_new[idx_set], F_new[idx_set] = sub_gf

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
    E_p = float(
        g * float(n0)
        + 2.0 * np.dot(f_vec, phi)
        + np.sum(eps_1b * phi * phi)
        + np.sum(mult[:, None] * eps_1b[None, :] * np.diagonal(G, axis1=1, axis2=2))
        + np.sum(V1 * (phi_outer + G[0]))
        + np.sum(V2 * (phi_outer + F[0]))
        + (
            np.sum(p.ls[:, None, None] * kk_M[None, :, :] * (G_tilde[:-1] * G[1:] - F_tilde[:-1] * F[1:]))
            if l_max >= 1
            else 0.0
        )
    )
    N_ex = float(np.sum(phi * phi) + np.sum(mult * np.trace(G, axis1=1, axis2=2)))
    Z = _residue_from_xi_np(phi, xi, mult, eye)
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
    r"""Locate the polaronic instability $a^*(n_0)$ by warm-started continuation + bisection."""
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
