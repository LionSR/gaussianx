r"""Beyond-Bogoliubov analytical Landau model for strong-coupling Bose polarons (`2306.09075` Sec. 6).

Implements the exact two-body Numerov calibration for the finite-range Gaussian boson–boson
repulsion $V_{BB}(r) = \frac{U}{2 L_U^2} e^{-r^2 / L_U^2}$ (`gaussian_repulsion_mU`) and the
single-Gaussian-per-partial-wave ($\ell = 0, 1$) analytical Landau free-energy functional
(`LandauBosePolaron`) for mapping the first-order polaron–cluster transition, polaronic
instability, and second-order critical endpoint of:

- Christianen, Cirac & Schmidt, *Phase diagram for strong-coupling Bose polarons*,
  *SciPost Phys.* **16**, 067 (2024), [`arXiv:2306.09075`](https://arxiv.org/abs/2306.09075).

Use `with jax.enable_x64():` for high-precision critical-point bisections.
"""

from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ... import solvers
from ..._compat import replace
from ._numerov import gaussian_scattering_length


# ---------------------------------------------------------------------------
# Model B: Beyond-Bogoliubov Analytical Landau Model (2306.09075 Sec. 6)
# ---------------------------------------------------------------------------


_GAUSSIAN_REPULSION_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _aB_over_LU_numerov(mU_arr: np.ndarray, xmax: float = 6.5, nsteps: int = 400) -> np.ndarray:
    r"""Solve $u''(x) = \tfrac{1}{2}(m U) e^{-x^2} u(x)$ via vectorized 4th-order Numerov to extract $a_B / L_U$."""
    return gaussian_scattering_length(0.5 * np.asarray(mU_arr, dtype=np.float64), xmax=xmax, nsteps=nsteps)


def gaussian_repulsion_mU(aB_over_LU: float | np.ndarray) -> float | np.ndarray:
    r"""Exact bare coupling $m U$ reproducing $s$-wave scattering length $a_B$ for $V_{BB}(r) = \frac{U}{2 L_U^2} e^{-r^2 / L_U^2}$."""
    global _GAUSSIAN_REPULSION_CACHE
    if _GAUSSIAN_REPULSION_CACHE is None:
        mU_grid = np.concatenate([[0.0], np.geomspace(1e-5, 2500.0, 2500)])
        _GAUSSIAN_REPULSION_CACHE = (_aB_over_LU_numerov(mU_grid), mU_grid)
    ratio_grid, mU_grid = _GAUSSIAN_REPULSION_CACHE
    val = np.interp(aB_over_LU, ratio_grid, mU_grid)
    return float(val) if np.ndim(aB_over_LU) == 0 else val


def _landau_constants(m: Array, M: Array, sg: Array, LU: Array, U: Array) -> dict[str, Array]:
    """Evaluate Landau Gaussian-ansatz integrals (`2306.09075` App. C) in JAX."""
    mu_r = (m * M) / (m + M)
    s0, s1 = 5.0 * sg, 7.5 * sg
    sqrt_pi = jnp.sqrt(jnp.pi)
    S0 = sqrt_pi / (4.0 * (2.0 * s0) ** 1.5)
    S1 = 3.0 * sqrt_pi / (8.0 * (2.0 * s1) ** 2.5)
    T0 = 3.0 * sqrt_pi / (16.0 * mu_r * (2.0 * s0) ** 2.5)
    T1 = 15.0 * sqrt_pi / (32.0 * mu_r * (2.0 * s1) ** 3.5)
    V0 = 1.0 / (4.0 * jnp.sqrt(2.0 * jnp.pi * (sg + s0) ** 3))
    TL = 3.0 * jnp.pi / (64.0 * M * (s0 + s1) ** 5)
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
    Y1, YL = 2.0 * S1 * T1 + 3.0 * U11, TL - U10
    denom_am = 3.0 * YL * YL - Y1 * U00
    a_m = jnp.where(
        denom_am > 0.0,
        (T0 * mu_r / (2.0 * jnp.pi * V0 * V0)) * (1.0 - 2.0 * S0 * T0 * Y1 / jnp.where(denom_am > 0.0, denom_am, 1.0)),
        jnp.inf,
    )
    return {
        "mu_r": mu_r, "s0": s0, "s1": s1, "S0": S0, "S1": S1,
        "T0": T0, "T1": T1, "V0": V0, "TL": TL,
        "U00": U00, "U10": U10, "U10p": U10p, "U11": U11,
        "Y1": Y1, "YL": YL, "a_m": a_m,
    }


def _landau_energy_and_denom(
    c: dict[str, Array], phi_norm: Array, inv_a: Array, n0: Array, *, safe: bool = False
) -> tuple[Array, Array]:
    r"""Repulsion-stabilized Landau energy `(E, denom)` in JAX, supporting arbitrary broadcast shapes."""
    phi = jnp.asarray(phi_norm, dtype=jnp.float64) / jnp.sqrt(c["S0"])
    phi2 = phi * phi
    B1 = c["Y1"] + 2.0 * c["S1"] * (c["U10p"] + c["U10"] + c["TL"]) * phi2
    g = 1.0 / (c["mu_r"] * inv_a / (2.0 * jnp.pi) - c["V0"] * c["V0"] / c["T0"])
    T_gV2 = c["T0"] + g * c["V0"] * c["V0"]
    A0 = 2.0 * c["S0"] * T_gV2 + c["U00"] + 4.0 * c["S0"] * c["U00"] * phi2
    YL2_3 = 3.0 * c["YL"] * c["YL"]
    denom = A0 * B1 - YL2_3
    xi0 = (YL2_3 - B1 * c["U00"]) * phi2 / (jnp.where(denom > 0.0, denom, 1.0) if safe else denom)
    E = (
        g * n0
        + 2.0 * g * c["V0"] * jnp.sqrt(n0) * phi
        + T_gV2 * phi2
        - c["S0"] * (T_gV2 + 2.0 * c["U00"] * phi2) * xi0 * phi2
    )
    return E, denom


def _refine_min_bracket(c: dict[str, Array], lo: Array, hi: Array, inv_a: Array, n0: Array) -> tuple[Array, Array]:
    r"""Refine a bracketed local minimum of $E(\tilde{\phi})$ on any grid via `solvers.bracketed` on $\mathrm{d}E/\mathrm{d}\tilde{\phi}$."""

    def e_fn(phi):
        return _landau_energy_and_denom(c, phi, inv_a, n0, safe=True)[0]

    x_root = solvers.bracketed(jax.grad(e_fn), lo, hi, xtol=1e-12, max_steps=64)[0]

    def _fallback():
        x_m = solvers.minimum(e_fn, lo, hi, xtol=1e-12, max_steps=64)[0]
        return jnp.where(jnp.isfinite(x_m), x_m, 0.5 * (lo + hi))

    x_star = jax.lax.cond(jnp.isfinite(x_root), lambda: x_root, _fallback)
    return x_star, e_fn(x_star)


@jax.jit
def _analyze_landscape_jax(c: dict[str, Array], xs: Array, inv_a: Array, n0: Array):
    a_m = c["a_m"]
    a_m_bad = jnp.isfinite(a_m) & (a_m < 0.0) & (1.0 / inv_a <= a_m)
    E, denom = _landau_energy_and_denom(c, xs, inv_a, n0, safe=True)
    valid = (~a_m_bad) & jnp.all(denom > 0.0)
    dE = jnp.diff(E)
    is_min = (dE[:-1] < 0.0) & (dE[1:] > 0.0)
    n_mins = jnp.sum(is_min)
    idx_first = jnp.argmax(is_min) + 1
    idx_last = (is_min.shape[0] - 1 - jnp.argmax(is_min[::-1])) + 1

    def _refine_pair():
        xp, Ep = _refine_min_bracket(c, xs[idx_first - 1], xs[idx_first + 1], inv_a, n0)
        xc, Ec = jax.lax.cond(
            n_mins >= 2,
            lambda: _refine_min_bracket(c, xs[idx_last - 1], xs[idx_last + 1], inv_a, n0),
            lambda: (xp, Ep),
        )
        return xp, Ep, xc, Ec

    nan = jnp.asarray(jnp.nan)
    xp, Ep, xc, Ec = jax.lax.cond(valid & (n_mins >= 1), _refine_pair, lambda: (nan, nan, nan, nan))
    return valid, n_mins, xp, Ep, xc, Ec, E[-1]


@jax.jit
def _analyze_landscape_vmap_inva(c: dict[str, Array], xs: Array, inv_a_flat: Array, n0_flat: Array):
    """Vectorized landscape analysis across batched `(inv_a, n0)` at fixed Landau constants `c`."""
    return jax.vmap(_analyze_landscape_jax, in_axes=(None, None, 0, 0))(c, xs, inv_a_flat, n0_flat)


@jax.jit
def _analyze_landscape_vmap_all(c_batched: dict[str, Array], xs: Array, inv_a_flat: Array, n0_flat: Array):
    """Vectorized landscape analysis across batched `(c, inv_a, n0)` (e.g. 2D `(a_B/L_U, 1/a_eff)` maps)."""
    return jax.vmap(_analyze_landscape_jax, in_axes=(0, None, 0, 0))(c_batched, xs, inv_a_flat, n0_flat)


def _pack_landscape_grid_result(
    valid_a: Array,
    n_mins_a: Array,
    xp_a: Array,
    Ep_a: Array,
    xc_a: Array,
    Ec_a: Array,
    E_end_a: Array,
    shape: tuple[int, ...],
) -> dict[str, np.ndarray]:
    """Decode batched `_analyze_landscape_jax` outputs into arrays matching `analyze_landscape` pointwise."""
    valid = np.asarray(valid_a, dtype=bool).reshape(shape)
    n_mins = np.asarray(n_mins_a, dtype=np.int64).reshape(shape)
    xp = np.asarray(xp_a, dtype=np.float64).reshape(shape)
    Ep = np.asarray(Ep_a, dtype=np.float64).reshape(shape)
    xc = np.asarray(xc_a, dtype=np.float64).reshape(shape)
    Ec = np.asarray(Ec_a, dtype=np.float64).reshape(shape)
    E_end = np.asarray(E_end_a, dtype=np.float64).reshape(shape)

    is_dw = valid & (n_mins >= 2)
    is_single = valid & (n_mins == 1)
    is_unstab = valid & (n_mins == 0)

    phi_pol = np.where(valid & (n_mins >= 1), xp, np.nan)
    E_pol = np.where(valid & (n_mins >= 1), Ep, np.nan)
    phi_clu = np.where(is_dw, xc, np.where(is_single, xp, np.nan))
    E_clu = np.where(is_dw, Ec, np.where(is_single, Ep, np.nan))
    E_ground = np.where(
        is_dw,
        np.minimum(Ep, Ec),
        np.where(is_single, Ep, np.where(is_unstab, E_end, np.nan)),
    )

    # Phase labels matching analyze_landscape: "invalid", "unstable", "polaron", "cluster"
    phase = np.full(shape, "invalid", dtype=object)
    phase[is_unstab] = "unstable"
    phase[is_dw] = np.where(Ep[is_dw] <= Ec[is_dw], "polaron", "cluster")
    phase[is_single] = np.where(xp[is_single] < 0.5, "polaron", "cluster")

    return {
        "valid": valid,
        "is_double_well": is_dw,
        "ground_phase": phase,
        "phi_polaron": phi_pol,
        "E_polaron": E_pol,
        "phi_cluster": phi_clu,
        "E_cluster": E_clu,
        "E_ground": E_ground,
    }


@jax.jit
def _scan_2d_landscape(c: dict[str, Array], xs: Array, grid_inva: Array, n0: Array):
    E_2d, denom = _landau_energy_and_denom(c, xs[None, :], grid_inva[:, None], n0, safe=True)
    dE = jnp.diff(E_2d, axis=1)
    is_min = (dE[:, :-1] < 0.0) & (dE[:, 1:] > 0.0)
    return E_2d, jnp.all(denom > 0.0, axis=1), is_min, jnp.sum(is_min, axis=1)


def _instability_indicator(inv_a: Array, c: dict[str, Array], xs: Array, n0: Array) -> Array:
    valid, n_mins, *_ = _analyze_landscape_jax(c, xs, inv_a, n0)
    return jnp.where(valid & (n_mins >= 2), 1.0, -1.0)


def _first_order_residual(inv_a: Array, c: dict[str, Array], xs: Array, n0: Array) -> Array:
    valid, n_mins, _, Ep, _, Ec, _ = _analyze_landscape_jax(c, xs, inv_a, n0)
    return jnp.where(valid & (n_mins >= 2), Ec - Ep, -1.0)


@jax.jit
def _refine_instability_jax(c: dict[str, Array], xs: Array, lo: Array, hi: Array, n0: Array, xtol: Array) -> Array:
    root = solvers.bracketed(_instability_indicator, lo, hi, c, xs, n0, xtol=xtol, max_steps=64)[0]
    return jnp.where((hi <= lo) | (_instability_indicator(hi, c, xs, n0) > 0.0), hi, root)


@jax.jit
def _refine_first_order_jax(c: dict[str, Array], xs: Array, lo: Array, hi: Array, n0: Array, xtol: Array) -> Array:
    return solvers.bracketed(_first_order_residual, lo, hi, c, xs, n0, xtol=xtol, max_steps=64)[0]


def _phi_grid(phi_norm_max: float, n_grid: int) -> Array:
    phi_max = float(phi_norm_max)
    xs_fine = jnp.linspace(0.0, min(4.0, phi_max), int(0.65 * n_grid) + 1)
    if phi_max > 4.0:
        xs_tail = jnp.geomspace(4.0, max(25.0, phi_max), int(0.35 * n_grid) + 1)[1:]
        return jnp.concatenate([xs_fine, xs_tail])
    return xs_fine


def _landscape_dict(
    valid: bool,
    is_double_well: bool,
    phase: str,
    xp: float = float("nan"),
    Ep: float = float("nan"),
    xc: float = float("nan"),
    Ec: float = float("nan"),
    Eg: float = float("nan"),
) -> dict[str, float | bool | str]:
    return {
        "valid": valid,
        "is_double_well": is_double_well,
        "ground_phase": phase,
        "phi_polaron": xp,
        "E_polaron": Ep,
        "phi_cluster": xc,
        "E_cluster": Ec,
        "E_ground": Eg,
    }


def _no_first_order(inv_a_m: float) -> dict[str, float | bool]:
    return {
        "has_first_order": False,
        "inv_a_first_order": float("nan"),
        "inv_a_instability": float("nan"),
        "inv_a_minus": inv_a_m,
    }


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

    def with_params(
        self,
        *,
        M_over_m: float | Array | None = None,
        aB_over_LU: float | None = None,
        L_U: float | Array | None = None,
        sigma_g: float | Array | None = None,
        m: float | Array | None = None,
        U: float | Array | None = None,
    ) -> "LandauBosePolaron":
        r"""Return a new `LandauBosePolaron` updating only the specified parameters."""
        m_val = self.m if m is None else jnp.asarray(m, dtype=jnp.float64)
        if M_over_m is not None:
            M_val = jnp.asarray(M_over_m, dtype=jnp.float64) * m_val
        elif m is not None:
            M_val = (self.M / self.m) * m_val
        else:
            M_val = self.M
        if U is not None:
            U_val = jnp.asarray(U, dtype=jnp.float64)
        elif aB_over_LU is not None:
            m_f = float(m_val)
            U_val = jnp.asarray(
                float(gaussian_repulsion_mU(float(aB_over_LU))) / m_f if aB_over_LU > 0.0 else 0.0,
                dtype=jnp.float64,
            )
        else:
            U_val = self.U
        return replace(
            self,
            M=M_val,
            m=m_val,
            sigma_g=self.sigma_g if sigma_g is None else jnp.asarray(sigma_g, dtype=jnp.float64),
            L_U=self.L_U if L_U is None else jnp.asarray(L_U, dtype=jnp.float64),
            U=U_val,
        )

    def _constants(self) -> dict[str, Array]:
        return _landau_constants(self.m, self.M, self.sigma_g, self.L_U, self.U)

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
        return self._constants()["a_m"]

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
        return _landau_energy_and_denom(self._constants(), phi_norm, 1.0 / jnp.asarray(a_eff, dtype=jnp.float64), n0)[0]

    def analyze_landscape(
        self, a_eff: float, n0: float, *, phi_norm_max: float = 8.0, n_grid: int = 1600
    ) -> dict[str, float | bool | str]:
        r"""Classify stationary minima of $E(\tilde{\phi})$ at $(a_{\mathrm{eff}}, n_0)$ into polaron / double-well / cluster."""
        with jax.enable_x64():
            valid, n_mins, xp, Ep, xc, Ec, E_end = _analyze_landscape_jax(
                self._constants(), _phi_grid(phi_norm_max, n_grid), jnp.asarray(1.0 / float(a_eff)), jnp.asarray(float(n0))
            )
            if not bool(valid):
                return _landscape_dict(False, False, "invalid")
            n_m = int(n_mins)
            if n_m == 0:
                return _landscape_dict(True, False, "unstable", Eg=float(E_end))
            xp_f, Ep_f, xc_f, Ec_f = float(xp), float(Ep), float(xc), float(Ec)
            if n_m >= 2:
                return _landscape_dict(True, True, "polaron" if Ep_f <= Ec_f else "cluster", xp_f, Ep_f, xc_f, Ec_f, min(Ep_f, Ec_f))
            return _landscape_dict(True, False, "polaron" if xp_f < 0.5 else "cluster", xp_f, Ep_f, xp_f, Ep_f, Ep_f)

    def analyze_landscape_grid(
        self,
        a_eff_grid: Array | np.ndarray | None = None,
        n0: float | Array | np.ndarray = 1e-5,
        *,
        inv_a_grid: Array | np.ndarray | None = None,
        phi_norm_max: float = 8.0,
        n_grid: int = 1600,
    ) -> dict[str, np.ndarray]:
        r"""Vectorized `jax.vmap` classification of $E(\tilde{\phi})$ across arbitrary `(a_eff, n0)` grids.

        Matches calling `analyze_landscape` pointwise while running in a single compiled
        `jax.vmap` kernel (~10–45x faster across 1D/2D parameter sweeps). Supply either
        `a_eff_grid` or `inv_a_grid` (reciprocal $1 / a_{\mathrm{eff}}$); `n0` may be scalar
        or broadcast-compatible with the scattering-length grid.
        """
        if (a_eff_grid is None) == (inv_a_grid is None):
            raise ValueError("Specify exactly one of `a_eff_grid` or `inv_a_grid`.")
        with jax.enable_x64():
            if inv_a_grid is not None:
                inva_arr = jnp.asarray(inv_a_grid, dtype=jnp.float64)
            else:
                inva_arr = 1.0 / jnp.asarray(a_eff_grid, dtype=jnp.float64)
            n0_arr = jnp.asarray(n0, dtype=jnp.float64)
            inva_b, n0_b = jnp.broadcast_arrays(inva_arr, n0_arr)
            shape = inva_b.shape
            xs = _phi_grid(phi_norm_max, n_grid)
            res = _analyze_landscape_vmap_inva(self._constants(), xs, inva_b.reshape((-1,)), n0_b.reshape((-1,)))
            return _pack_landscape_grid_result(*res, shape)

    @classmethod
    def analyze_landscape_sweep(
        cls,
        M_over_m: float,
        aB_over_LU_grid: Array | np.ndarray,
        inv_a_grid: Array | np.ndarray,
        n0: float | Array | np.ndarray,
        *,
        L_U: float = 2.0,
        sigma_g: float = 1.0,
        m: float = 1.0,
        phi_norm_max: float = 8.0,
        n_grid: int = 1600,
    ) -> dict[str, np.ndarray]:
        r"""Fully vectorized `jax.vmap` sweep over broadcastable `(a_B / L_U, 1 / a_eff, n_0)` grids.

        Evaluates the entire 2D `(inv_a, a_B / L_U)` phase map (e.g., `2306.09075` Fig. 11)
        in a single compiled `jax.vmap` dispatch with zero Python loops.
        """
        with jax.enable_x64():
            ab_np = np.asarray(aB_over_LU_grid, dtype=np.float64)
            inva_np = np.asarray(inv_a_grid, dtype=np.float64)
            n0_np = np.asarray(n0, dtype=np.float64)
            ab_b, inva_b, n0_b = np.broadcast_arrays(ab_np, inva_np, n0_np)
            shape = ab_b.shape
            ab_flat = ab_b.ravel()
            m_f = float(m)
            U_flat = np.where(ab_flat > 0.0, np.asarray(gaussian_repulsion_mU(np.maximum(ab_flat, 0.0))) / m_f, 0.0)
            n_pts = ab_flat.size
            c_batched = jax.vmap(_landau_constants)(
                jnp.full((n_pts,), m_f, dtype=jnp.float64),
                jnp.full((n_pts,), float(M_over_m) * m_f, dtype=jnp.float64),
                jnp.full((n_pts,), float(sigma_g), dtype=jnp.float64),
                jnp.full((n_pts,), float(L_U), dtype=jnp.float64),
                jnp.asarray(U_flat, dtype=jnp.float64),
            )
            xs = _phi_grid(phi_norm_max, n_grid)
            res = _analyze_landscape_vmap_all(
                c_batched,
                xs,
                jnp.asarray(inva_b.ravel(), dtype=jnp.float64),
                jnp.asarray(n0_b.ravel(), dtype=jnp.float64),
            )
            return _pack_landscape_grid_result(*res, shape)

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
        with jax.enable_x64():
            c = self._constants()
            a_m = float(c["a_m"])
            inv_a_m = (1.0 / a_m) if (math.isfinite(a_m) and a_m < 0.0) else float("nan")
            hi_lim = min(inv_a_max, inv_a_m - 1e-4) if math.isfinite(inv_a_m) else inv_a_max
            if hi_lim <= inv_a_min:
                return _no_first_order(inv_a_m)

            # Vectorized 2D scan over (inv_a, phi_norm) with dense core [0, 4] + geometric tail [4, 30] for small U!
            grid_inva = jnp.linspace(inv_a_min, hi_lim, int(n_scan))
            xs_scan = jnp.concatenate([jnp.linspace(0.0, 4.0, 481), jnp.geomspace(4.0, max(30.0, float(phi_norm_max)), 241)[1:]])
            n0_j = jnp.asarray(float(n0))
            E_2d_j, valid_row_j, is_min_j, n_mins_j = _scan_2d_landscape(c, xs_scan, grid_inva, n0_j)
            dw_idx = np.where(np.asarray(valid_row_j) & (np.asarray(n_mins_j) >= 2))[0]
            if dw_idx.size == 0:
                return _no_first_order(inv_a_m)

            xs_ref = _phi_grid(phi_norm_max, 1200)
            grid_inva_np = np.asarray(grid_inva)
            inva_inst_lo = float(grid_inva_np[int(dw_idx[-1])])
            step = float(grid_inva_np[1] - grid_inva_np[0])
            inv_a_instab = float(
                _refine_instability_jax(
                    c, xs_ref, jnp.asarray(inva_inst_lo), jnp.asarray(min(hi_lim, inva_inst_lo + step)), n0_j, jnp.asarray(step * 2.0**-14)
                )
            )

            # First-order transition = where E_cluster - E_polaron crosses 0 inside dw_idx
            E_2d, is_min = np.asarray(E_2d_j), np.asarray(is_min_j)
            diffs = [float(E_2d[i, m[-1]] - E_2d[i, m[0]]) for i in dw_idx for m in [np.where(is_min[i])[0] + 1]]
            inv_a_1st = float("nan")
            for k_i in range(len(dw_idx) - 1):
                if diffs[k_i] >= 0.0 and diffs[k_i + 1] <= 0.0:
                    inv_a_1st = float(
                        _refine_first_order_jax(
                            c,
                            xs_ref,
                            jnp.asarray(float(grid_inva_np[dw_idx[k_i]])),
                            jnp.asarray(float(grid_inva_np[dw_idx[k_i + 1]])),
                            n0_j,
                            jnp.asarray(1e-10),
                        )
                    )
                    break
            if math.isnan(inv_a_1st) and diffs[0] <= 0.0:
                inv_a_1st = float(grid_inva_np[dw_idx[0]])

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
        if not cls.create(M_over_m, lo, L_U=L_U, sigma_g=sigma_g, m=m).phase_boundaries(n0)["has_first_order"]:
            return {"aB_over_LU_crit": 0.0, "inv_a_crit": float("nan")}
        b_hi = cls.create(M_over_m, hi, L_U=L_U, sigma_g=sigma_g, m=m).phase_boundaries(n0, n_scan=100)
        if b_hi["has_first_order"]:
            return {"aB_over_LU_crit": hi, "inv_a_crit": float(b_hi["inv_a_instability"]) * math.sqrt(float(sigma_g))}

        def _crit_indicator(aB_val: float) -> tuple[float, float]:
            b = cls.create(M_over_m, aB_val, L_U=L_U, sigma_g=sigma_g, m=m).phase_boundaries(n0, n_scan=100)
            # +1 vs -2 ensures `solvers.zero` always selects the `has_first_order` endpoint.
            return (1.0, float(b["inv_a_instability"])) if b["has_first_order"] else (-2.0, float("nan"))

        with jax.enable_x64():
            aB_crit, _, _, last_inva = solvers.zero(
                solvers.host(_crit_indicator, like=(0.0, 0.0)), lo, hi, xtol=tol, max_steps=30, has_aux=True
            )
        return {"aB_over_LU_crit": float(aB_crit), "inv_a_crit": float(last_inva) * math.sqrt(float(sigma_g))}


__all__ = [
    "LandauBosePolaron",
    "gaussian_repulsion_mU",
]
