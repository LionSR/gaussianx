r"""Beyond-Bogoliubov analytical Landau model for strong-coupling Bose polarons (`2306.09075` Sec. 6).

Implements the exact two-body Numerov calibration for the finite-range Gaussian boson–boson
repulsion $V_{BB}(r) = \frac{U}{2 L_U^2} e^{-r^2 / L_U^2}$ (`gaussian_repulsion_mU`) and the
single-Gaussian-per-partial-wave ($\ell = 0, 1$) analytical Landau free-energy functional
(`LandauBosePolaron`) for mapping the first-order polaron–cluster transition, polaronic
instability, and second-order critical endpoint of:

- Christianen, Cirac & Schmidt, *Phase diagram for strong-coupling Bose polarons*,
  *SciPost Phys.* **16**, 067 (2024), [`arXiv:2306.09075`](https://arxiv.org/abs/2306.09075).

All primitives use pure JAX + NumPy (zero SciPy/external solver dependencies).
Use `with jax.enable_x64():` for high-precision critical-point bisections.
"""

from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


# ---------------------------------------------------------------------------
# Model B: Beyond-Bogoliubov Analytical Landau Model (2306.09075 Sec. 6)
# ---------------------------------------------------------------------------


_GAUSSIAN_REPULSION_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _gaussian_numerov_boundary(
    alpha: np.ndarray, xmax: float, nsteps: int
) -> tuple[float, np.ndarray, np.ndarray]:
    r"""Integrate $u''(x) = \alpha e^{-x^2} u(x)$ on $[0, x_{\max}]$ via vectorized 4th-order Numerov.

    Returns `(xmid, umid, up)` evaluated at the final midpoint $x_{\max} - h / 2$.
    """
    alpha_arr = np.asarray(alpha, dtype=np.float64)
    h = xmax / nsteps
    xs = np.linspace(0.0, xmax, nsteps + 1)
    f = alpha_arr[:, None] * np.exp(-xs[None, :] ** 2)
    u = np.zeros_like(f)
    u[:, 1] = h + alpha_arr * (h**3) / 6.0 + alpha_arr * (alpha_arr - 2.0) * (h**5) / 120.0
    h2_12 = h * h / 12.0
    for i in range(1, nsteps):
        u[:, i + 1] = (
            (2.0 + 10.0 * h2_12 * f[:, i]) * u[:, i]
            - (1.0 - h2_12 * f[:, i - 1]) * u[:, i - 1]
        ) / (1.0 - h2_12 * f[:, i + 1])
    up = (u[:, -1] - u[:, -2]) / h
    xmid = xmax - 0.5 * h
    umid = 0.5 * (u[:, -1] + u[:, -2])
    return xmid, umid, up


def _aB_over_LU_numerov(mU_arr: np.ndarray, xmax: float = 6.5, nsteps: int = 400) -> np.ndarray:
    r"""Solve $u''(x) = \tfrac{1}{2}(m U) e^{-x^2} u(x)$ via vectorized 4th-order Numerov to extract $a_B / L_U$."""
    xmid, umid, up = _gaussian_numerov_boundary(0.5 * np.asarray(mU_arr, dtype=np.float64), xmax, nsteps)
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
        r"""Quartic Landau energy functional for $U = 0$ (`2306.09075` Eq. 20, Fig. 9 solid)."""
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


__all__ = [
    "LandauBosePolaron",
    "gaussian_repulsion_mU",
]
