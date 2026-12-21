r"""Finite-temperature Bosonic Functional Determinant Approach (Bosonic FDA).

Implements the exact bosonic Levitov–Klich determinant reduction and three-factor
condensate–thermal decomposition (Drescher, Salmhofer & Enss, *Phys. Rev. A* **110**,
063303 (2024), `arXiv:2403.13582v2`, Eq. (3)) for number-conserving quadratic bosonic
Hamiltonians $\hat{H}_i = \sum_{ab} (h_i)_{ab} \hat{b}_a^\dagger \hat{b}_b$ and
$\hat{H}_f = \sum_{ab} (h_f)_{ab} \hat{b}_a^\dagger \hat{b}_b$.

For a product initial state $\hat{\rho}_i = \hat{\rho}_0 \otimes \hat{\rho}_{\mathrm{th}}$
with condensate orbital $|\phi_0\rangle$ of occupation $N_0$ and thermal excited modes
with Bose–Einstein occupations $n_{\mathrm{t}}$, partition the single-particle evolution
kernel $K(t) = e^{i h_i t} e^{-i h_f t}$ into condensate ($0$) and thermal ($\mathrm{t}$)
blocks and define

$$
M(t) = \mathrm{diag}(1 + n_{\mathrm{t}}) - \mathrm{diag}(n_{\mathrm{t}})\, K_{\mathrm{tt}}(t),
\qquad
\Delta K_{00}(t) = K_{0\mathrm{t}}(t)\, M(t)^{-1} \big(n_{\mathrm{t}}\, K_{\mathrm{t}0}(t)\big),
\qquad
\widetilde{K}_{00}(t) = K_{00}(t) + \Delta K_{00}(t).
$$

The exact Ramsey overlap $S(t) = \mathrm{Tr}[\hat{\rho}_i\, e^{i\hat{H}_i t} e^{-i\hat{H}_f t}]$
factorizes into condensate ($S_0$), thermal ($S_t$), and condensate–thermal correlation
($S_c$) contributions:

- **Canonical Fock condensate** ($\hat{\rho}_0 = |N_0\rangle\langle N_0|$, exact for every integer $N_0 \ge 0$):
  $$S(t) = \det(M(t))^{-1}\, \widetilde{K}_{00}(t)^{N_0} = \underbrace{K_{00}(t)^{N_0}}_{S_0(t)} \cdot \underbrace{\det(M(t))^{-1}}_{S_t(t)} \cdot \underbrace{\left(1 + \frac{\Delta K_{00}(t)}{K_{00}(t)}\right)^{N_0}}_{S_c(t)}.$$

- **Coherent-state condensate** ($\hat{\rho}_0 = |\alpha_0\rangle\langle\alpha_0|$ with $|\alpha_0|^2 = N_0$, exact Gaussian trace and thermodynamic-limit exponential form of `arXiv:2403.13582v2` Eq. (3)):
  $$S(t) = \det(M(t))^{-1}\, \exp\!\big[N_0 (\widetilde{K}_{00}(t) - 1)\big] = \underbrace{\exp\!\big[N_0 (K_{00}(t) - 1)\big]}_{S_0(t)} \cdot \underbrace{\det(M(t))^{-1}}_{S_t(t)} \cdot \underbrace{\exp\!\big[N_0\, \Delta K_{00}(t)\big]}_{S_c(t)}.$$

Also provides exact ideal 3D Bose-gas chemical potential $\mu(T)$, grand-canonical
equilibrium free-energy shifts $\Delta\Omega$, RF absorption spectra, and the
injection–ejection detailed-balance relation (Liu, Shi, Levinsen & Parish, *Phys. Rev. Lett.*
**125**, 065301 (2020), `arXiv:2002.01224`):

$$
A_{\mathrm{ej}}(\omega) = e^{\beta(\Delta F + \omega)} A_{\mathrm{inj}}(-\omega),
\qquad
e^{-\beta \Delta F} = \int_{-\infty}^{\infty} \frac{\mathrm{d}\omega}{2\pi}\, e^{-\beta\omega}\, A_{\mathrm{inj}}(\omega).
$$
"""

from __future__ import annotations

from functools import cache, partial
import math
from typing import Literal, NamedTuple

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from . import fermion_fda


class BosonFDAFactors(NamedTuple):
    r"""Three-factor decomposition of the Bosonic FDA Ramsey overlap $S(t) = S_0(t)\,S_t(t)\,S_c(t)$."""

    total: Array
    condensate: Array
    thermal: Array
    correlation: Array


@cache
def _robinson_data() -> tuple[float, tuple[float, ...]]:
    r"""Cached $(\zeta(3/2), \{c_k\}_{k=0}^{34})$ for Robinson's $\mathrm{Li}_{3/2}(e^{-\alpha})$ expansion."""
    from scipy.special import zeta

    def zeta_half_integer(s: float) -> float:
        if s > 1.0:
            return float(zeta(s))
        return (
            (2.0**s)
            * (math.pi ** (s - 1.0))
            * math.sin(0.5 * math.pi * s)
            * math.gamma(1.0 - s)
            * float(zeta(1.0 - s))
        )

    zeta_3_2 = float(zeta(1.5))
    coeffs = tuple(
        zeta_half_integer(1.5 - k) * ((-1.0) ** k) / math.factorial(k) for k in range(35)
    )
    return zeta_3_2, coeffs


def _polylog_3_2_exp_neg(alpha: float) -> float:
    r"""Evaluate $\mathrm{Li}_{3/2}(e^{-\alpha})$ for $\alpha \ge 0$ to full float64 precision.

    Uses Robinson's Mellin–Barnes expansion around $\alpha = 0$ for $0 < \alpha < \frac{1}{2}$
    (capturing the $-2\sqrt{\pi\alpha}$ Bose–Einstein cusp analytically) and the direct
    power series $\sum_{k \ge 1} e^{-k\alpha} k^{-3/2}$ for $\alpha \ge \frac{1}{2}$.
    """
    zeta_3_2, coeffs = _robinson_data()
    if alpha <= 0.0:
        return zeta_3_2
    if alpha < 0.5:
        poly = 0.0
        for c in reversed(coeffs):
            poly = poly * alpha + c
        return poly - 2.0 * math.sqrt(math.pi * alpha)
    z = math.exp(-alpha)
    if z == 0.0:
        return 0.0
    total = 0.0
    zk = z
    for k in range(1, 200):
        term = zk / (k * math.sqrt(k))
        total += term
        if term <= 1e-17 * total:
            break
        zk *= z
    return total


def bose_einstein(
    energies: Array,
    mu: float | Array,
    temperature: float | Array,
) -> Array:
    r"""Numerically stable Bose–Einstein occupation $n_B(E; \mu, T) = (e^{(E - \mu)/T} - 1)^{-1}$.

    Returns $0$ for $T \le 0$ and $E \ge \mu$, $+\infty$ for $T > 0$ at $E = \mu$
    (the macroscopic condensate divergence), and `NaN` for unphysical $E < \mu$.
    Overflow-safe in both `float32` and `float64`.
    """
    rdtype = jnp.result_type(energies, mu, temperature, 0.0)
    if jnp.issubdtype(rdtype, jnp.complexfloating):
        rdtype = jnp.finfo(rdtype).dtype
    e = jnp.asarray(energies, dtype=rdtype)
    mu_arr = jnp.asarray(mu, dtype=rdtype)
    temp = jnp.asarray(temperature, dtype=rdtype)

    diff = e - mu_arr
    safe_t = jnp.where(temp > 0.0, temp, jnp.asarray(1.0, dtype=rdtype))
    z = diff / safe_t
    z_max = float(np.log(np.finfo(np.dtype(rdtype)).max)) - 2.0
    z_asym = 0.7 * z_max

    pos = diff > 0.0
    z_safe = jnp.where(pos, jnp.minimum(z, z_max), jnp.asarray(1.0, dtype=rdtype))
    exp_neg = jnp.where(z > z_max, jnp.asarray(0.0, dtype=rdtype), jnp.exp(-z_safe))
    finite_pos = jnp.where(z > z_asym, exp_neg, jnp.reciprocal(jnp.expm1(z_safe)))

    finite_t = jnp.where(
        pos,
        finite_pos,
        jnp.where(diff == 0.0, jnp.asarray(jnp.inf, dtype=rdtype), jnp.asarray(jnp.nan, dtype=rdtype)),
    )
    zero_t = jnp.where(
        diff >= 0.0, jnp.asarray(0.0, dtype=rdtype), jnp.asarray(jnp.nan, dtype=rdtype)
    )
    return jnp.where(temp > 0.0, finite_t, zero_t)


def condensate_fraction_free_bose(
    temperature: float | Array,
    *,
    tc: float = 1.0,
) -> Array:
    r"""Ideal 3D Bose-gas condensate fraction $n_0(T)/n = \max(0, 1 - (T/T_c)^{3/2})$."""
    if not isinstance(tc, jax.core.Tracer) and float(tc) <= 0.0:
        raise ValueError("Critical temperature tc must be positive.")
    rdtype = jnp.result_type(temperature, tc, 0.0)
    t = jnp.asarray(temperature, dtype=rdtype)
    tc_arr = jnp.asarray(tc, dtype=rdtype)
    return jnp.where(t <= 0.0, jnp.asarray(1.0, dtype=rdtype), jnp.maximum(0.0, 1.0 - (t / tc_arr) ** 1.5))


def chemical_potential_free_bose(
    temperature: float,
    *,
    tc: float = 1.0,
) -> float:
    r"""Exact chemical potential $\mu(T) \le 0$ of a 3D ideal Bose gas in units of $T_c$.

    Returns $0$ for $T \le T_c$ (condensed phase) and solves
    $\mathrm{Li}_{3/2}(e^{\mu/T}) = \zeta(3/2)(T_c/T)^{3/2}$ in the cusp-free variable
    $s = \sqrt{-\mu/T} \ge 0$ to full float64 precision for all $T > T_c$, including
    arbitrarily close to $T_c^+$.
    """
    tc_f = float(tc)
    temp_f = float(temperature)
    if not math.isfinite(tc_f) or tc_f <= 0.0:
        raise ValueError("Critical temperature tc must be finite and positive.")
    if temp_f <= tc_f:
        return 0.0

    zeta_3_2, _ = _robinson_data()
    target = zeta_3_2 * (tc_f / temp_f) ** 1.5
    if target >= zeta_3_2:
        return 0.0

    # Analytic upper bracket: for z in (0, 1], Li_{3/2}(z) <= z * zeta(3/2),
    # so at z = (tc / T)^{3/2} = exp(-s_hi^2) we have Li_{3/2}(z) <= target.
    from scipy.optimize import brentq

    s_hi = math.sqrt(1.5 * math.log(temp_f / tc_f))
    s_root = float(
        brentq(lambda s: _polylog_3_2_exp_neg(s * s) - target, 0.0, s_hi, xtol=1e-15, rtol=1e-15)
    )
    return float(-temp_f * s_root * s_root)


def _safe_complex_pow(z: Array, power: Array) -> Array:
    r"""Compute $z^p$ without `NaN` at $z = 0$ for nonnegative real exponent $p$."""
    abs_z = jnp.abs(z)
    nz = abs_z > 0.0
    safe_z = jnp.where(nz, z, jnp.asarray(1.0 + 0.0j, dtype=z.dtype))
    val = jnp.exp(power * jnp.log(safe_z))
    return jnp.where(nz | (power == 0.0), val, jnp.zeros_like(z))


def _lu_inv_det_and_solve(
    mat: Array,
    rhs: Array | None,
) -> tuple[Array, Array, Array | None]:
    r"""Compute `(det_phase_inv, log_abs_det, mat^{-1} rhs)` from a single LU factorization."""
    m = mat.shape[0]
    lu, piv = jax.scipy.linalg.lu_factor(mat)
    diag_u = jnp.diagonal(lu)
    abs_u = jnp.abs(diag_u)
    safe_abs = jnp.where(abs_u > 0.0, abs_u, jnp.ones_like(abs_u))
    phase_u = jnp.where(abs_u > 0.0, diag_u / safe_abs, jnp.ones_like(diag_u))
    swaps = jnp.sum(piv != jnp.arange(m))
    p_sign = jnp.where(swaps % 2 == 0, 1.0, -1.0)
    det_phase_inv = p_sign * jnp.prod(jnp.conj(phase_u))
    log_abs_det = jnp.sum(jnp.log(abs_u))
    sol = None if rhs is None else jax.scipy.linalg.lu_solve((lu, piv), rhs)
    return det_phase_inv, log_abs_det, sol


@partial(
    jax.jit,
    static_argnames=("batch_size", "use_condensate", "ensemble", "return_factors"),
)
def _boson_determinants(
    times: Array,
    occ: Array,
    e_act: Array,
    u_act: Array,
    e_f: Array,
    e0: Array,
    u0: Array,
    n_cond: Array,
    *,
    batch_size: int,
    use_condensate: bool,
    ensemble: Literal["fock", "coherent"],
    return_factors: bool,
) -> Array | BosonFDAFactors:
    r"""Evaluate exact three-factor Bosonic FDA $S(t) = S_0(t)\,S_t(t)\,S_c(t)$ at each time."""
    cdtype = u_act.dtype
    rdtype = e_f.dtype
    one_c = jnp.asarray(1.0 + 0.0j, dtype=cdtype)
    zero_r = jnp.asarray(0.0, dtype=rdtype)

    def one(t: Array):
        phase_f = jnp.exp(-1j * e_f * t)
        has_thermal = occ.shape[0] > 0

        if use_condensate:
            phase_0 = jnp.exp(1j * e0 * t)
            u0_p = u0 * phase_f
            k00 = phase_0 * jnp.vdot(u0, u0_p)
        else:
            phase_0 = one_c
            u0_p = u0
            k00 = one_c

        if has_thermal:
            phase_act = jnp.exp(1j * e_act * t)
            u_act_p = u_act * phase_f[None, :]
            K_tt = phase_act[:, None] * (u_act_p @ u_act.conj().T)
            eye_act = jnp.eye(occ.shape[0], dtype=cdtype)
            mat = eye_act + occ[:, None] * (eye_act - K_tt)
            if use_condensate:
                k0t = phase_0 * (u_act.conj() @ u0_p)
                kt0 = phase_act * (u_act_p @ jnp.conj(u0))
                det_phase_inv, log_abs_det, sol = _lu_inv_det_and_solve(mat, occ * kt0)
                dk00 = jnp.dot(k0t, sol)
            else:
                det_phase_inv, log_abs_det, _ = _lu_inv_det_and_solve(mat, None)
                dk00 = jnp.asarray(0.0 + 0.0j, dtype=cdtype)
            log_mag_t = -log_abs_det
        else:
            det_phase_inv = one_c
            log_mag_t = zero_r
            dk00 = jnp.asarray(0.0 + 0.0j, dtype=cdtype)

        if not use_condensate:
            s_tot = det_phase_inv * jnp.exp(log_mag_t)
            if return_factors:
                return BosonFDAFactors(
                    total=s_tot,
                    condensate=one_c,
                    thermal=s_tot,
                    correlation=one_c,
                )
            return s_tot

        k00_tilde = k00 + dk00
        if ensemble == "coherent":
            # Combine real log magnitudes before exp to prevent overflow/underflow
            # when |S_c(t)| > 1 compensates |S_t(t)| < 1 at large N_0.
            s_tot = det_phase_inv * jnp.exp(log_mag_t + n_cond * (k00_tilde - 1.0))
            if return_factors:
                return BosonFDAFactors(
                    total=s_tot,
                    condensate=jnp.exp(n_cond * (k00 - 1.0)),
                    thermal=det_phase_inv * jnp.exp(log_mag_t),
                    correlation=jnp.exp(n_cond * dk00),
                )
            return s_tot

        # Canonical Fock ensemble: S(t) = S_t(t) * (K_00(t) + Delta K_00(t))^{N_0},
        # evaluated directly without dividing by K_00(t).
        abs_tilde = jnp.abs(k00_tilde)
        nz_tilde = abs_tilde > 0.0
        safe_tilde = jnp.where(nz_tilde, k00_tilde, one_c)
        s_tot_nz = det_phase_inv * jnp.exp(log_mag_t + n_cond * jnp.log(safe_tilde))
        s_tot = jnp.where(nz_tilde | (n_cond == 0.0), s_tot_nz, jnp.zeros_like(s_tot_nz))
        if not return_factors:
            return s_tot

        s_0 = _safe_complex_pow(k00, n_cond)
        s_t = det_phase_inv * jnp.exp(log_mag_t)
        abs_k00 = jnp.abs(k00)
        nz_k00 = abs_k00 > 0.0
        safe_k00 = jnp.where(nz_k00, k00, one_c)
        ratio = k00_tilde / safe_k00
        s_c_nz = _safe_complex_pow(ratio, n_cond)
        s_c_zero = jnp.where(
            jnp.abs(dk00) == 0.0,
            one_c,
            jnp.asarray(jnp.inf + 0.0j, dtype=cdtype),
        )
        s_c = jnp.where(nz_k00, s_c_nz, s_c_zero)
        return BosonFDAFactors(total=s_tot, condensate=s_0, thermal=s_t, correlation=s_c)

    return jax.lax.map(one, times, batch_size=batch_size)


def boson_fda_ramsey_overlap(
    e_init: Array,
    e_final: Array,
    overlap_u: Array,
    occ_init: Array,
    times: Array,
    *,
    condensate_index: int | None = None,
    n_condensate: float = 0.0,
    condensate_ensemble: Literal["fock", "coherent"] = "fock",
    return_factors: bool = False,
    active_tol: float = 1e-15,
    chunk_size: int = 64,
) -> Array | BosonFDAFactors:
    r"""Exact finite-temperature Bosonic FDA Ramsey overlap $S(t) = \mathrm{Tr}[\hat{\rho}_i e^{i \hat{H}_i t} e^{-i \hat{H}_f t}]$.

    Computes the exact three-factor decomposition $S(t) = S_0(t)\,S_t(t)\,S_c(t)$
    (Drescher, Salmhofer & Enss, `arXiv:2403.13582v2`, Eq. (3)) from a single LU
    factorization of $M(t) = \mathrm{diag}(1 + n_{\mathrm{t}}) - \mathrm{diag}(n_{\mathrm{t}}) K_{\mathrm{tt}}(t)$
    per time step, including the condensate–thermal correlation shift
    $\Delta K_{00}(t) = K_{0\mathrm{t}}(t)\, M(t)^{-1} (n_{\mathrm{t}} K_{\mathrm{t}0}(t))$.

    Parameters
    ----------
    e_init : Array
        Single-particle eigenvalues of $\hat{H}_i$ (shape `(M_i,)`).
    e_final : Array
        Single-particle eigenvalues of $\hat{H}_f$ (shape `(M_f,)`).
    overlap_u : Array
        Single-particle overlap matrix `overlap_u[m, n]` $= \langle \phi^{(i)}_m | \phi^{(f)}_n \rangle$
        of shape `(M_i, M_f)`. May be complex and rectangular.
    occ_init : Array
        Grand-canonical Bose–Einstein occupations $n_B(E_m; \mu, T)$ of the thermal
        modes (shape `(M_i,)`). Ignored at `condensate_index` when provided.
    times : Array
        Real evolution times $t$ (scalar or arbitrary shape; output preserves shape).
    condensate_index : int or None, optional
        Mode index treated as the macroscopically occupied condensate orbital
        $|\phi_0\rangle$ with occupation `n_condensate`. That mode is excluded from
        the grand-canonical thermal determinant and coupled to thermal modes via
        $\Delta K_{00}(t)$.
    n_condensate : float, optional
        Condensate occupation $N_0 \ge 0$ of `condensate_index`. Must be an integer
        when `condensate_ensemble="fock"`.
    condensate_ensemble : {'fock', 'coherent'}, optional
        Condensate state $\hat{\rho}_0$:

        - `'fock'` (default): canonical Fock state $|N_0\rangle\langle N_0|$, exact for
          every integer $N_0 \ge 0$, giving $S_t(t)\,\widetilde{K}_{00}(t)^{N_0}$.
        - `'coherent'`: coherent state $|\alpha_0\rangle\langle\alpha_0|$ with
          $|\alpha_0|^2 = N_0$, exact Gaussian trace for any real $N_0 \ge 0$ and the
          thermodynamic-limit exponential form of `arXiv:2403.13582v2` Eq. (3), giving
          $S_t(t)\,\exp[N_0 (\widetilde{K}_{00}(t) - 1)]$.
    return_factors : bool, optional
        If `True`, return a `BosonFDAFactors(total, condensate, thermal, correlation)`
        named tuple instead of only `total`.
    active_tol : float, optional
        When `occ_init` is concrete (outside `jax.jit`), prune thermal modes with
        $n_m \le \mathrm{active\_tol}$ (exact because inactive rows decouple identically
        from both $\det M$ and $\Delta K_{00}$).
    chunk_size : int, optional
        Batch size for `jax.lax.map` over flattened `times`.

    Returns
    -------
    Array or BosonFDAFactors
        Complex Ramsey overlap $S(t)$ (or the four-field `BosonFDAFactors` tuple when
        `return_factors=True`) with the same shape as `times`.
    """
    if condensate_ensemble not in ("fock", "coherent"):
        raise ValueError(
            f"Unknown condensate_ensemble {condensate_ensemble!r}; expected 'fock' or 'coherent'."
        )
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1.")

    rdtype = jnp.result_type(e_init, e_final, occ_init, times, n_condensate, 0.0)
    if jnp.issubdtype(rdtype, jnp.complexfloating):
        rdtype = jnp.finfo(rdtype).dtype
    cdtype = jnp.result_type(rdtype, overlap_u, 1j)

    e_i = jnp.asarray(e_init, dtype=rdtype)
    e_f = jnp.asarray(e_final, dtype=rdtype)
    u = jnp.asarray(overlap_u, dtype=cdtype)
    occ_arr = jnp.asarray(occ_init, dtype=rdtype)
    t_arr = jnp.asarray(times, dtype=rdtype)

    if e_i.ndim != 1 or e_f.ndim != 1 or u.ndim != 2 or occ_arr.ndim != 1:
        raise ValueError(
            "Expected 1D e_init, e_final, occ_init and 2D overlap_u of shape (M_i, M_f)."
        )
    m_i, m_f = e_i.shape[0], e_f.shape[0]
    if u.shape != (m_i, m_f) or occ_arr.shape != (m_i,):
        raise ValueError(
            f"Shape mismatch: e_init {e_i.shape}, e_final {e_f.shape}, "
            f"overlap_u {u.shape}, occ_init {occ_arr.shape}."
        )

    n_cond_is_tracer = isinstance(n_condensate, jax.core.Tracer)
    if not n_cond_is_tracer:
        n_cond_f = float(n_condensate)
        if not math.isfinite(n_cond_f) or n_cond_f < 0.0:
            raise ValueError("n_condensate must be finite and nonnegative.")
        if n_cond_f > 0.0 and condensate_index is None:
            raise ValueError("condensate_index must be specified when n_condensate > 0.")
        if condensate_ensemble == "fock" and not n_cond_f.is_integer():
            raise ValueError(
                "n_condensate must be an integer for condensate_ensemble='fock'; "
                "use condensate_ensemble='coherent' for continuous N_0."
            )
        use_cond = condensate_index is not None and n_cond_f > 0.0
    else:
        if condensate_index is None:
            raise ValueError("condensate_index must be specified for a traced n_condensate.")
        use_cond = True

    if condensate_index is not None:
        idx0 = range(m_i)[int(condensate_index)]
        e0 = e_i[idx0]
        u0 = u[idx0]
    else:
        idx0 = None
        e0 = jnp.asarray(0.0, dtype=rdtype)
        u0 = jnp.zeros((m_f,), dtype=cdtype)

    if isinstance(occ_arr, jax.core.Tracer):
        # Traced path (inside jax.jit / jax.vmap): keep all non-condensate modes without host sync.
        if idx0 is not None:
            occ_act = jnp.concatenate((occ_arr[:idx0], occ_arr[idx0 + 1 :]), axis=0)
            e_act = jnp.concatenate((e_i[:idx0], e_i[idx0 + 1 :]), axis=0)
            u_act = jnp.concatenate((u[:idx0], u[idx0 + 1 :]), axis=0)
        else:
            occ_act, e_act, u_act = occ_arr, e_i, u
    else:
        occ_np = np.asarray(occ_arr, dtype=np.float64).copy()
        if idx0 is not None:
            occ_np[idx0] = 0.0
        if not np.all(np.isfinite(occ_np)) or np.any(occ_np < 0.0):
            raise ValueError(
                "All thermal (non-condensate) occupations must be finite and nonnegative; "
                "pass condensate_index for any mode at E == mu."
            )
        act = np.flatnonzero(occ_np > active_tol)
        occ_act = jnp.asarray(occ_np[act], dtype=rdtype)
        e_act = e_i[act]
        u_act = u[act]

    n_cond = jnp.asarray(n_condensate, dtype=rdtype)
    orig_shape = t_arr.shape
    t_flat = t_arr.reshape((-1,))
    out = _boson_determinants(
        t_flat,
        occ_act,
        e_act,
        u_act,
        e_f,
        e0,
        u0,
        n_cond,
        batch_size=chunk_size,
        use_condensate=use_cond,
        ensemble=condensate_ensemble,
        return_factors=return_factors,
    )
    return jax.tree.map(lambda x: x.reshape(orig_shape), out)


def _log1mexp(x: np.ndarray) -> np.ndarray:
    r"""Machine-precision $\ln(1 - e^{-x})$ for $x > 0$ (Mächler 2012)."""
    return np.where(x < math.log(2.0), np.log(-np.expm1(-x)), np.log1p(-np.exp(-x)))


def boson_fda_free_energy_shift(
    e_init: Array,
    e_final: Array,
    mu: float,
    temperature: float,
) -> float:
    r"""Exact grand-canonical equilibrium free-energy shift $\Delta \Omega = \Omega_f - \Omega_i$.

    Evaluates

    $$
    \Delta\Omega = T \sum_n \ln\!\left(1 - e^{-\beta(E^{(f)}_n - \mu)}\right)
                 - T \sum_m \ln\!\left(1 - e^{-\beta(E^{(i)}_m - \mu)}\right)
    $$

    for a stable number-conserving quadratic bosonic quench ($E^{(i)}_m > \mu$ and
    $E^{(f)}_n > \mu$ when $T > 0$; returns $0$ at $T \le 0$). In this grand-canonical
    equilibrium regime, $\Delta\Omega$ satisfies the exact Wick-rotation and
    detailed-balance identity

    $$
    e^{-\beta\Delta\Omega} = S(-i\beta) = \int_{-\infty}^{\infty}\frac{\mathrm{d}\omega}{2\pi}\, e^{-\beta\omega}\, A_{\mathrm{inj}}(\omega).
    $$

    Condensed modes with $E \le \mu$ or deep bound states with $E^{(f)} \le \mu$ make
    the grand-canonical bosonic partition function diverge and require canonical or
    thermodynamic-limit treatment.
    """
    e_i = np.asarray(e_init, dtype=np.float64)
    e_f = np.asarray(e_final, dtype=np.float64)
    temp_f = float(temperature)
    mu_f = float(mu)
    if temp_f <= 0.0:
        return 0.0
    beta = 1.0 / temp_f
    if np.any(e_i <= mu_f):
        raise ValueError("Initial grand-canonical modes must satisfy all e_init > mu.")
    if np.any(e_f <= mu_f):
        raise ValueError("Grand-canonical final free energy diverges unless all e_final > mu.")
    omega_i = float(temp_f * np.sum(_log1mexp(beta * (e_i - mu_f))))
    omega_f = float(temp_f * np.sum(_log1mexp(beta * (e_f - mu_f))))
    return omega_f - omega_i


def boson_fda_rf_spectrum(
    times: Array,
    overlap: Array,
    omega: Array,
    *,
    eta: float = 0.0,
    gaussian_sigma: float = 0.0,
) -> Array:
    r"""RF absorption spectrum $A(\omega) = 2\,\mathrm{Re}\int_0^{t_{\max}} \mathrm{d}t\,e^{(i\omega - \eta)t - \frac{1}{2}\sigma^2 t^2} S(t)$."""
    return fermion_fda.fda_rf_spectrum(
        times, overlap, omega, eta=eta, gaussian_sigma=gaussian_sigma
    )


def ejection_from_injection_detailed_balance(
    omega: Array,
    injection_spectrum: Array,
    free_energy_shift: float | Array,
    temperature: float | Array,
) -> Array:
    r"""Map injection spectrum $A_{\mathrm{inj}}(\omega)$ to ejection spectrum $A_{\mathrm{ej}}(\omega)$ via exact detailed balance.

    Evaluates $A_{\mathrm{ej}}(\omega) = e^{\beta(\Delta F + \omega)} A_{\mathrm{inj}}(-\omega)$
    (`arXiv:2002.01224`) on a symmetric frequency grid satisfying `omega == -omega[::-1]`.
    """
    rdtype = jnp.result_type(omega, injection_spectrum, free_energy_shift, temperature, 0.0)
    if jnp.issubdtype(rdtype, jnp.complexfloating):
        rdtype = jnp.finfo(rdtype).dtype
    om = jnp.asarray(omega, dtype=rdtype)
    a_inj = jnp.asarray(injection_spectrum, dtype=rdtype)
    temp = jnp.asarray(temperature, dtype=rdtype)
    df = jnp.asarray(free_energy_shift, dtype=rdtype)

    if om.ndim != 1 or a_inj.shape[-1:] != om.shape:
        raise ValueError(
            f"Expected 1D omega and injection_spectrum ending in {om.shape}, got {a_inj.shape}."
        )
    if not isinstance(temp, jax.core.Tracer) and float(temp) <= 0.0:
        raise ValueError("temperature must be positive for detailed balance.")
    if not isinstance(om, jax.core.Tracer):
        om_np = np.asarray(om, dtype=np.float64)
        scale = max(float(np.max(np.abs(om_np))), 1.0) if om_np.size else 1.0
        if not np.allclose(om_np, -om_np[::-1], rtol=1e-9, atol=1e-12 * scale):
            raise ValueError(
                "ejection_from_injection_detailed_balance requires a symmetric frequency grid "
                "satisfying omega == -omega[::-1]."
            )

    a_rev = a_inj[..., ::-1]
    abs_a = jnp.abs(a_rev)
    nz = abs_a > 0.0
    safe_abs = jnp.where(nz, abs_a, jnp.asarray(1.0, dtype=rdtype))
    # Combine the Boltzmann exponent with log(|A_inj(-omega)|) before exp() so large
    # opposing exponents cancel cleanly without premature clipping or 0 * inf NaNs.
    log_prod = (df + om) / temp + jnp.log(safe_abs)
    safe_log_prod = jnp.where(nz, log_prod, jnp.asarray(-jnp.inf, dtype=rdtype))
    return jnp.where(
        nz,
        jnp.sign(a_rev) * jnp.exp(safe_log_prod),
        jnp.asarray(0.0, dtype=rdtype),
    )


def detailed_balance_free_energy(
    omega: Array,
    injection_spectrum: Array,
    temperature: float | Array,
) -> Array:
    r"""Extract equilibrium free-energy shift $\Delta F = -T \ln \int \frac{\mathrm{d}\omega}{2\pi} e^{-\beta\omega} A_{\mathrm{inj}}(\omega)$."""
    rdtype = jnp.result_type(omega, injection_spectrum, temperature, 0.0)
    if jnp.issubdtype(rdtype, jnp.complexfloating):
        rdtype = jnp.finfo(rdtype).dtype
    om = jnp.asarray(omega, dtype=rdtype)
    a_inj = jnp.asarray(injection_spectrum, dtype=rdtype)
    temp = jnp.asarray(temperature, dtype=rdtype)

    if om.ndim != 1 or a_inj.shape[-1:] != om.shape:
        raise ValueError(
            f"Expected 1D omega and injection_spectrum ending in {om.shape}, got {a_inj.shape}."
        )
    if not isinstance(temp, jax.core.Tracer) and float(temp) <= 0.0:
        raise ValueError("temperature must be positive for detailed balance.")

    beta = jnp.reciprocal(temp)
    abs_a = jnp.abs(a_inj)
    nz = abs_a > 0.0
    safe_abs = jnp.where(nz, abs_a, jnp.asarray(1.0, dtype=rdtype))
    # Shift by the peak of log(|A_inj(omega)|) - beta * omega over the nonzero support
    # so the integrand is O(1) at its peak with neither overflow nor underflow at any T.
    log_mag = jnp.where(nz, -beta * om + jnp.log(safe_abs), -jnp.inf)
    shift = jnp.max(log_mag, axis=-1, keepdims=True)
    safe_shift = jax.lax.stop_gradient(
        jnp.where(jnp.isfinite(shift), shift, jnp.asarray(0.0, dtype=rdtype))
    )
    scaled = jnp.where(
        nz,
        jnp.sign(a_inj) * jnp.exp(jnp.where(nz, log_mag - safe_shift, -jnp.inf)),
        jnp.asarray(0.0, dtype=rdtype),
    )
    integral = jnp.trapezoid(scaled / (2.0 * jnp.pi), om, axis=-1)
    tiny = jnp.asarray(np.finfo(np.dtype(rdtype)).tiny, dtype=rdtype)
    return -temp * (safe_shift[..., 0] + jnp.log(jnp.maximum(integral, tiny)))


__all__ = [
    "BosonFDAFactors",
    "bose_einstein",
    "boson_fda_free_energy_shift",
    "boson_fda_ramsey_overlap",
    "boson_fda_rf_spectrum",
    "chemical_potential_free_bose",
    "condensate_fraction_free_bose",
    "detailed_balance_free_energy",
    "ejection_from_injection_detailed_balance",
]
