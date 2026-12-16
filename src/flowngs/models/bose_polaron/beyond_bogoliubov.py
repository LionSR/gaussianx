r"""Continuum beyond-Bogoliubov Bose polaron solvers (`CS` / `GS` / `DE`) and tangent equivalence (`2306.09075`).

Implements the full finite-range boson–impurity ($V_{IB}$) and boson–boson ($V_{BB}$)
Lee–Low–Pines Bose polaron on a common spherical-wave continuum momentum basis
(`BeyondBogoliubovBosePolaron`), side-by-side variational solvers for coherent states
(`CS1` / `CS2` / `CS3`), correlated Gaussian states (`GS`), and 0/1/2-excitation correlated
superpositions (`DE`), two-body Gaussian attraction calibration (`gaussian_attraction_mug`),
pure-NumPy spherical Bessel kernels, and exact verification of the zero-density tangent-space
equivalence $T_0 \mathcal{M}_{\mathrm{GS}} = \mathcal{H}_1 \oplus \mathcal{H}_2$ for:

- Christianen, Cirac & Schmidt, *Phase diagram for strong-coupling Bose polarons*,
  *SciPost Phys.* **16**, 067 (2024), [`arXiv:2306.09075`](https://arxiv.org/abs/2306.09075).

All primitives use pure JAX + NumPy (zero SciPy/external solver dependencies).
Use `with jax.enable_x64():` for continuum radial quadratures and tangent-space checks.
"""

import math

import jax.numpy as jnp
import numpy as np
from jax import Array

from ...quadrature import QuadratureGrid
from .landau import _gaussian_numerov_boundary, gaussian_repulsion_mU
from .spherical import SphericalMomentumGrid, _xi_to_GFX_np


# ---------------------------------------------------------------------------
# Model C: Beyond-Bogoliubov Continuum Solvers (CS / GS / DE) with V_BB
#          (Christianen, Cirac & Schmidt, arXiv:2306.09075 Secs. 2, 4, 5 & App. C)
# ---------------------------------------------------------------------------


_GAUSSIAN_ATTRACTION_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _inv_a_over_Lg_numerov(mug_arr: np.ndarray, xmax: float = 7.0, nsteps: int = 500) -> np.ndarray:
    r"""Solve $u''(x) = (\mu_r g) e^{-x^2} u(x)$ via 4th-order Numerov to extract $L_g / a_{IB}$."""
    xmid, umid, up = _gaussian_numerov_boundary(mug_arr, xmax, nsteps)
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
        r"""Characteristic BEC energy scale $E_n = k_n^2 / (2 m)$ (`2306.09075` Fig. 2)."""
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
            gfx = _xi_to_GFX_np(xi_arr, eye)
            return None if gfx is None else (gfx[0], gfx[1])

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
    r"""Convenience wrapper for continuum coherent-state (GPE) solver with $V_{BB}$ (`2306.09075`)."""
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
    r"""Convenience wrapper for continuum beyond-Bogoliubov Gaussian-state solver with $V_{BB}$ (`2306.09075`)."""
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
    r"""Convenience wrapper for continuum 0/1/2-excitation correlated superposition solver with $V_{BB}$ (`2306.09075`)."""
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
    from ...observable import tangent as obs_tangent
    from ...vqs import BosonGaussian, Coherent
    from ...vqs.exact_sector import truncated_boson_012_hamiltonian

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
    "gaussian_attraction_mug",
    "solve_beyond_bogoliubov_coherent",
    "solve_beyond_bogoliubov_de",
    "solve_beyond_bogoliubov_gaussian",
    "verify_zero_density_tangent_equivalence",
]
