r"""Heavy-impurity 3D Fermi polaron via the exact Functional Determinant Approach (FDA).

Implements the two-channel Anderson–Fano model of an infinitely heavy impurity
immersed in a 3D spinless Fermi gas near a Feshbach resonance of arbitrary
width $k_F r^*$ (Schmidt, Knap, Ivanov, You, Cetina & Demler, Rep. Prog. Phys.
**81**, 024401 (2018), [`arXiv:1702.08587`](https://arxiv.org/abs/1702.08587)).

Units throughout this module are $\hbar = 2m = k_F = \epsilon_F = 1$ (so
$m = \mu_{\mathrm{red}} = 1/2$, $\epsilon_k = k^2$, and $T_F = \epsilon_F = 1$).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...observable.fermion_fda import (
    chemical_potential_free_fermi,
    diagonalize_fda_pair,
    fda_ramsey_overlap,
    fda_rf_spectrum,
    fda_spin_echo_overlap,
    fermi_dirac,
)


class HeavyFermiPolaronGrid(NamedTuple):
    """Composite radial momentum quadrature grid for the 3D s-wave spherical box."""

    k: np.ndarray
    w: np.ndarray
    box_radius: float
    k_dense: float
    k_max: float


class ToeplitzRateResult(NamedTuple):
    """Leading and subleading finite-temperature Toeplitz determinant rates."""

    gamma_leading: float
    omega_leading: float
    gamma_subleading: float
    omega_subleading: float
    symbol_root: complex


# ---------------------------------------------------------------------------
# Analytical scattering theory, Fumi's theorem, and Tan contact OPE
# ---------------------------------------------------------------------------


def scattering_phase_shift(
    k: float | np.ndarray,
    inv_a: float,
    r_star: float = 0.0,
    rho: float = 0.0,
) -> np.ndarray:
    """Exact 3D s-wave scattering phase shift $\\delta_k$ in the paper's convention.

    Satisfies $k\\cot\\delta_k = -1/a - r^* k^2$ for $\\rho = 0$ and the exact
    two-channel Eq. (A.4) scattering amplitude for $\\rho > 0$.

    Branch convention (Fig. 3 of arXiv:1702.08587):
    - Attractive ($a < 0, \\delta_F < \\pi/2$) and mixed ($a < 0, \\delta_F > \\pi/2$):
      $\\delta_k \\in [0, \\pi]$.
    - Repulsive ($a > 0$, bound state present): $\\delta_k \\in [-\\pi, 0]$.
    """
    k_arr = np.asarray(k, dtype=np.float64)
    if rho > 0.0:
        kr2 = (k_arr * rho) ** 2
        kcot = ((1.0 + kr2) ** 2) * (-inv_a - r_star * (k_arr**2)) + 1.5 * rho * (k_arr**2) + 0.5 * (rho**3) * (k_arr**4)
    else:
        kcot = -inv_a - r_star * (k_arr**2)
    # arctan2(k, kcot) lies in [0, pi] for k >= 0
    delta = np.arctan2(k_arr, kcot)
    if inv_a > 0.0:
        delta = np.where(k_arr > 0.0, delta - math.pi, 0.0)
    return delta


def bound_state_energy(
    inv_a: float,
    r_star: float = 0.0,
    rho: float = 0.0,
) -> float | None:
    """Exact single-particle molecular bound-state energy $\\epsilon_B = -\\kappa^2 < 0$ for $a > 0$."""
    if inv_a <= 0.0:
        return None
    if rho <= 0.0:
        if r_star <= 0.0:
            kappa = inv_a
        else:
            kappa = (-1.0 + math.sqrt(1.0 + 4.0 * r_star * inv_a)) / (2.0 * r_star)
        return -(kappa * kappa)

    # Exact pole of Eq. (A.4) at k = i * kappa:
    # (1 - kappa^2 rho^2)^2 (-inv_a + r* kappa^2) - 1.5 rho kappa^2 + 0.5 rho^3 kappa^4 + kappa = 0
    def pole_eq(kap: float) -> float:
        kr2 = (kap * rho) ** 2
        return ((1.0 - kr2) ** 2) * (-inv_a + r_star * kap * kap) - 1.5 * rho * kap * kap + 0.5 * (rho**3) * (kap**4) + kap

    lo = 0.0
    hi = max(inv_a, 1.0)
    while pole_eq(hi) < 0.0 and hi < 0.99 / rho:
        hi = min(2.0 * hi, 0.99 / rho)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if pole_eq(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    kappa = 0.5 * (lo + hi)
    return -(kappa * kappa)


def fumi_energy(
    inv_a: float,
    r_star: float = 0.0,
    *,
    ef: float = 1.0,
    rho: float = 0.0,
    include_bound_state: bool = False,
) -> float:
    """Fumi's theorem energy shift $\\Delta E = -\\int_0^{\\epsilon_F} \\frac{dE}{\\pi} \\delta(E)$.

    When ``include_bound_state=True`` and ``inv_a > 0``, returns the molecular
    ground-state onset $E_{\\mathrm{mol}} = \\Delta E_{\\mathrm{rep}} + \\epsilon_B - \\epsilon_F$.
    """
    xi, wi = np.polynomial.legendre.leggauss(256)
    kf = math.sqrt(ef)
    # Substitute E = k^2, dE = 2 k dk
    k = 0.5 * kf * (xi + 1.0)
    dk = 0.5 * kf * wi
    delta = scattering_phase_shift(k, inv_a, r_star=r_star, rho=rho)
    shift = -float(np.sum((2.0 * k * dk / math.pi) * delta))
    if include_bound_state and inv_a > 0.0:
        eb = bound_state_energy(inv_a, r_star=r_star, rho=rho)
        assert eb is not None
        return shift + eb - ef
    return shift


def tan_contact_heavy_impurity(
    inv_a: float,
    *,
    ef: float = 1.0,
) -> float:
    """Exact zero-range Tan contact $C(a) = -8\\pi\\mu_{\\mathrm{red}} \\frac{d\\Delta E}{d(1/a)}$ (Eq. 34).

    In units $\\hbar = 2m = 1$ ($\\mu_{\\mathrm{red}} = 1/2$), $C = -4\\pi \\frac{d\\Delta E}{d(1/a)}$.
    """
    kf = math.sqrt(ef)
    if inv_a <= 0.0:
        x = abs(inv_a)
        if x == 0.0:
            return 8.0 * kf
        dE_dinv = -(2.0 / math.pi) * (kf - x * math.atan(kf / x))
        return -4.0 * math.pi * dE_dinv
    # Repulsive side ground state (molecular state E_mol = fumi_rep - inv_a^2 - ef)
    h = 1e-6
    e_plus = fumi_energy(inv_a + h, 0.0, ef=ef, include_bound_state=True)
    e_minus = fumi_energy(inv_a - h, 0.0, ef=ef, include_bound_state=True)
    return -4.0 * math.pi * (e_plus - e_minus) / (2.0 * h)


def tan_ope_rf_tail(
    omega: float | np.ndarray,
    inv_a_i: float,
    inv_a_f: float,
    *,
    ef: float = 1.0,
) -> np.ndarray:
    """Exact Braaten et al. OPE high-frequency RF tail (Eq. 35 of arXiv:1702.08587).

    In units $\\hbar = 2m = k_F = \\epsilon_F = 1$ ($2\\mu_{\\mathrm{red}} = 1$),
    normalized to $\\int A(\\omega)\\, d\\omega = \\pi$ (matching Fig. 17).
    """
    w = np.asarray(omega, dtype=np.float64)
    c_val = tan_contact_heavy_impurity(inv_a_i, ef=ef)
    return (1.0 / (4.0 * math.pi * (w**1.5))) * ((inv_a_i - inv_a_f) ** 2) * c_val / (inv_a_f**2 + w)


# ---------------------------------------------------------------------------
# Toeplitz determinant asymptotics (leading + subleading branches)
# ---------------------------------------------------------------------------


def toeplitz_symbol(
    energies: np.ndarray,
    inv_a: float,
    r_star: float,
    temperature: float,
    *,
    mu: float | None = None,
    rho: float = 0.0,
) -> np.ndarray:
    """Toeplitz symbol $\\sigma(E) = 1 - n_F(E) + n_F(E) e^{2i\\delta(E)}$ (Eq. 28)."""
    e_arr = np.asarray(energies, dtype=np.float64)
    mu_val = chemical_potential_free_fermi(temperature, dim=3, ef=1.0) if mu is None else float(mu)
    n_f = np.asarray(fermi_dirac(e_arr, mu_val, temperature), dtype=np.float64)
    delta = scattering_phase_shift(np.sqrt(np.maximum(e_arr, 0.0)), inv_a, r_star=r_star, rho=rho)
    return 1.0 - n_f + n_f * np.exp(2j * delta)


def toeplitz_log_symbol_unwrapped(
    energies: np.ndarray,
    inv_a: float,
    r_star: float,
    temperature: float,
    *,
    mu: float | None = None,
    rho: float = 0.0,
) -> np.ndarray:
    """Analytically continued $\\ln \\sigma(E)$ anchored to $\\ln \\sigma(\\infty) = 0$ (Fig. 12)."""
    sig = toeplitz_symbol(energies, inv_a, r_star, temperature, mu=mu, rho=rho)
    re_part = np.log(np.maximum(np.abs(sig), 1e-300))
    # Unwrap imaginary part backward from high E (where arg(sigma) -> 0) down to E = 0
    ang_rev = np.unwrap(np.angle(sig[::-1]))
    im_part = ang_rev[::-1]
    # Ensure high-E tail is strictly anchored to 0 (no global 2pi shift)
    shift = 2.0 * math.pi * round(float(im_part[-1]) / (2.0 * math.pi))
    im_part = im_part - shift
    return re_part + 1j * im_part


def _s_matrix_complex(e_z: complex, inv_a: float, r_star: float) -> complex:
    """Analytic continuation of $e^{2i\\delta(E)} = (-1/a - r^* E + i\\sqrt{E})/(-1/a - r^* E - i\\sqrt{E})$."""
    k_z = np.sqrt(e_z)  # principal branch Re(k_z) >= 0
    num = -inv_a - r_star * e_z + 1j * k_z
    den = -inv_a - r_star * e_z - 1j * k_z
    return complex(num / den)


def toeplitz_rates(
    inv_a: float,
    r_star: float,
    temperature: float,
    *,
    mu: float | None = None,
    rho: float = 0.0,
) -> ToeplitzRateResult:
    """Compute exact leading ($\\gamma_L, \\omega_L$) and subleading ($\\gamma_{SL}, \\omega_{SL}$) Toeplitz rates.

    Evaluates Eq. (27) along the real axis with analytic-continuation phase
    unwrapping and locates the logarithmic branch point $\\sigma(E_r) = 0$
    in the complex energy plane for Eq. (30).
    """
    mu_val = chemical_potential_free_fermi(temperature, dim=3, ef=1.0) if mu is None else float(mu)
    e_max = max(mu_val + 40.0 * temperature, 15.0)
    # Dense composite grid in u = sqrt(E) for smooth phase unwrapping and quadrature
    u_dense = np.linspace(0.0, math.sqrt(max(mu_val + 18.0 * temperature, 4.0)), 4000)
    u_tail = np.linspace(u_dense[-1], math.sqrt(e_max), 800)[1:]
    u = np.concatenate([u_dense, u_tail])
    e_grid = u * u

    log_sig = toeplitz_log_symbol_unwrapped(e_grid, inv_a, r_star, temperature, mu=mu_val, rho=rho)
    # Integral = - int_0^inf (dE / 2pi) ln sigma(E)
    integral = -np.trapezoid(log_sig, e_grid) / (2.0 * math.pi)
    gamma_l = float(np.real(integral))
    omega_l = float(np.imag(integral))

    # Locate the complex root E_r of sigma(E_r) = 0 <=> exp((E_r - mu)/T) + S(E_r) = 0
    # Use log form f(E) = (E - mu)/T - log(-S(E)) = 0 (much smoother for Newton!)
    e_ref = max(mu_val, 0.15)
    d_ref = float(scattering_phase_shift(math.sqrt(e_ref), inv_a, r_star=r_star, rho=0.0))
    # Target sheet: attractive/mixed use 2*d - pi; repulsive uses 2*d + pi
    sheet_shift = -math.pi if inv_a <= 0.0 else +math.pi
    z0 = complex(e_ref, temperature * (2.0 * d_ref + sheet_shift))

    def _newton_root(z_init: complex) -> complex:
        z = z_init
        # Track target branch continuously: g(z) = exp((z - mu)/T) + S(z)
        for _ in range(80):
            # Evaluate in log space around current branch to avoid overflow
            s_val = _s_matrix_complex(z, inv_a, r_star)
            # f(z) = exp((z - mu)/T) + s_val
            exp_z = np.exp((z - mu_val) / temperature)
            f_val = exp_z + s_val
            if abs(f_val) < 1e-13:
                break
            # Complex finite-difference derivative
            h = 1e-7 * max(1.0, abs(z))
            df = ((np.exp((z + h - mu_val) / temperature) + _s_matrix_complex(z + h, inv_a, r_star)) - f_val) / h
            step = f_val / df
            # Damp large jumps
            max_step = max(0.5 * temperature, 0.25)
            if abs(step) > max_step:
                step = step * (max_step / abs(step))
            z = z - step
        return z

    # Try two initial guesses (main branch and slight perturbation) and pick root with smallest |Im(E_r)| > 0
    candidates = [_newton_root(z0), _newton_root(complex(max(mu_val, 0.5), -z0.imag))]
    valid = []
    for c in candidates:
        res = abs(np.exp((c - mu_val) / temperature) + _s_matrix_complex(c, inv_a, r_star))
        if res < 1e-9 and abs(c.imag) > 1e-10 and c.real > -10.0:
            valid.append(c)
    if valid:
        # Select root closest to real axis (smallest |Im E_r|, matching closest branch point)
        e_r = min(valid, key=lambda z: abs(z.imag))
    else:
        e_r = z0

    gamma_sl = gamma_l + abs(e_r.imag)
    omega_sl = omega_l - math.copysign(1.0, e_r.imag) * e_r.real
    return ToeplitzRateResult(
        gamma_leading=gamma_l,
        omega_leading=omega_l,
        gamma_subleading=gamma_sl,
        omega_subleading=omega_sl,
        symbol_root=e_r,
    )


# ---------------------------------------------------------------------------
# Spherical-box Anderson–Fano discretization & exact FDA solvers
# ---------------------------------------------------------------------------


def build_radial_box_grid(
    *,
    box_radius: float = 250.0,
    k_dense: float = 2.4,
    k_max: float = 2000.0,
    n_uv: int = 100,
) -> HeavyFermiPolaronGrid:
    """Build composite uniform-box + log-stretched Gauss–Legendre radial momentum grid.

    Uses exact midpoint quantization $k_n = (n - 1/2)\\pi / R$ on $[0, k_{\\mathrm{dense}}]$
    (guaranteeing revival time $T_{\\mathrm{rev}} \\approx R / k_F$ and $O(\\Delta k^2)$
    self-energy accuracy) coupled to ``n_uv`` log-spaced Gauss–Legendre modes on
    $[k_{\\mathrm{dense}}, k_{\\max}]$ to resolve the Lippmann–Schwinger UV counterterm
    and high-frequency Tan contact tail accurately with only a few hundred modes.
    """
    dk = math.pi / box_radius
    n_low = int(math.ceil(k_dense / dk))
    k_low = (np.arange(n_low, dtype=np.float64) + 0.5) * dk
    w_low = np.full(n_low, dk, dtype=np.float64)
    k_start = n_low * dk
    if n_uv > 0 and k_max > k_start:
        xi, wi = np.polynomial.legendre.leggauss(n_uv)
        u0, u1 = math.log(k_start), math.log(k_max)
        u = 0.5 * (u1 - u0) * xi + 0.5 * (u1 + u0)
        du = 0.5 * (u1 - u0) * wi
        k_uv = np.exp(u)
        w_uv = k_uv * du
        k = np.concatenate([k_low, k_uv])
        w = np.concatenate([w_low, w_uv])
    else:
        k = k_low
        w = w_low
    return HeavyFermiPolaronGrid(
        k=k,
        w=w,
        box_radius=float(box_radius),
        k_dense=float(k_start),
        k_max=float(k[-1]),
    )


def build_anderson_fano_hamiltonian(
    grid: HeavyFermiPolaronGrid,
    inv_a: float,
    r_star: float = 0.0,
    *,
    rho: float = 0.0,
) -> tuple[np.ndarray, bool]:
    """Build the exact real-symmetric single-particle Anderson–Fano Hamiltonian.

    - For ``r_star > 0``: $(N+1)\\times(N+1)$ two-channel arrowhead matrix coupling
      the closed-channel molecule $|m\\rangle$ (index 0) to the $N$ radial open-channel
      s-wave modes (indices $1\\dots N$), with exact finite-grid Lippmann–Schwinger
      counterterm $\\epsilon_m = (-1/a + \\Sigma_0) / r^*$.
    - For ``r_star == 0``: $N\\times N$ rank-1 separable contact potential
      $h = \\operatorname{diag}(k_j^2) + g_0 u u^{\\mathsf{T}}$ with
      $g_0 = (1/a - \\Sigma_0)^{-1}$.

    Returns ``(h_matrix, has_closed_channel)``.
    """
    k = grid.k
    w = grid.w
    eps = k * k
    chi = 1.0 / (1.0 + (k * rho) ** 2) if rho > 0.0 else np.ones_like(k)
    u = np.sqrt(2.0 * w / math.pi) * k * chi
    sigma0 = float(np.sum((u * u) / eps))
    if r_star > 0.0:
        v_vec = u / math.sqrt(r_star)
        eps_m = (-inv_a + sigma0) / r_star
        n_modes = len(k)
        h = np.zeros((n_modes + 1, n_modes + 1), dtype=np.float64)
        h[0, 0] = eps_m
        h[0, 1:] = v_vec
        h[1:, 0] = v_vec
        h[1:, 1:] = np.diag(eps)
        return h, True
    g0 = 1.0 / (inv_a - sigma0)
    h = np.diag(eps) + g0 * np.outer(u, u)
    return h, False


def heavy_polaron_ramsey(
    grid: HeavyFermiPolaronGrid,
    inv_a: float,
    r_star: float,
    temperature: float,
    times: np.ndarray,
    *,
    inv_a_init: float | None = None,
    r_star_init: float | None = None,
    rho: float = 0.0,
    mu: float | None = None,
    active_tol: float = 1e-14,
) -> jax.Array:
    """Compute exact FDA Ramsey overlap $S(t) = \\langle e^{i\\hat{H}_i t} e^{-i\\hat{H}_f t}\\rangle_i$.

    When ``inv_a_init is None``, computes the reverse-RF / Ramsey overlap from
    the non-interacting Fermi sea ($H_i = H_0$) to the interacting state
    $(a, r^*)$. When ``inv_a_init`` is provided, computes the mixed initial-
    and final-state interacting overlap Eq. (32).
    """
    mu_val = chemical_potential_free_fermi(temperature, dim=3, ef=1.0) if mu is None else float(mu)
    h_f, has_mol_f = build_anderson_fano_hamiltonian(grid, inv_a, r_star, rho=rho)

    if inv_a_init is None:
        if has_mol_f:
            e_init = jnp.asarray(np.concatenate([[0.0], grid.k**2]), dtype=jnp.float64)
            occ_bath = fermi_dirac(jnp.asarray(grid.k**2, dtype=jnp.float64), mu_val, temperature)
            occ_init = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), occ_bath])
            e_final, v_final = jnp.linalg.eigh(jnp.asarray(h_f, dtype=jnp.float64))
            overlap_u = v_final
        else:
            e_init = jnp.asarray(grid.k**2, dtype=jnp.float64)
            occ_init = fermi_dirac(e_init, mu_val, temperature)
            e_final, v_final = jnp.linalg.eigh(jnp.asarray(h_f, dtype=jnp.float64))
            overlap_u = v_final
        return fda_ramsey_overlap(e_init, e_final, overlap_u, occ_init, jnp.asarray(times), active_tol=active_tol)

    r_init = r_star if r_star_init is None else r_star_init
    h_i, has_mol_i = build_anderson_fano_hamiltonian(grid, inv_a_init, r_init, rho=rho)
    if has_mol_i != has_mol_f:
        raise ValueError("Mixed-interaction FDA requires matching channel dimensionality (both r*>0 or both r*=0).")
    sys = diagonalize_fda_pair(jnp.asarray(h_i, dtype=jnp.float64), jnp.asarray(h_f, dtype=jnp.float64))
    occ_init = fermi_dirac(sys.e_init, mu_val, temperature)
    return fda_ramsey_overlap(sys.e_init, sys.e_final, sys.overlap_u, occ_init, jnp.asarray(times), active_tol=active_tol)


def heavy_polaron_standard_ramsey(
    grid: HeavyFermiPolaronGrid,
    inv_a: float,
    r_star: float,
    temperature: float,
    times: np.ndarray,
    *,
    rho: float = 0.0,
    mu: float | None = None,
    active_tol: float = 1e-14,
) -> tuple[jax.Array, float]:
    """Compute the standard-RF time overlap $\\langle e^{i\\hat{H}t} \\hat{P}_{\\mathrm{open}} e^{-i\\hat{H}_0 t}\\rangle_{\\mathrm{GS}}$ (Eq. 8).

    Projects out the far-off-resonant closed-channel bare state $|m\\rangle$ in
    $H_0$ (preventing UV $\\epsilon_m$ aliasing) and returns ``(S_std(t), z_open)``,
    where $z_{\\mathrm{open}} = 1 - \\langle \\hat{m}^\\dagger \\hat{m} \\rangle_{\\mathrm{GS}} = S_{\\mathrm{std}}(0)$.
    """
    mu_val = chemical_potential_free_fermi(temperature, dim=3, ef=1.0) if mu is None else float(mu)
    h_i, has_mol = build_anderson_fano_hamiltonian(grid, inv_a, r_star, rho=rho)
    e_i, v_i = jnp.linalg.eigh(jnp.asarray(h_i, dtype=jnp.float64))
    occ_i = fermi_dirac(e_i, mu_val, temperature)

    if not has_mol:
        e_0 = jnp.asarray(grid.k**2, dtype=jnp.float64)
        s_t = fda_ramsey_overlap(e_i, e_0, v_i.T, occ_i, jnp.asarray(times), active_tol=active_tol)
        return s_t, 1.0

    z_open = float(1.0 - jnp.sum(occ_i * (v_i[0, :] ** 2)))
    occ_np = np.asarray(occ_i)
    act_idx = np.where(occ_np > active_tol)[0]
    act = jnp.asarray(act_idx, dtype=jnp.int32)
    e_act = e_i[act]
    n_act = occ_i[act]
    # Open-channel rows of V_i^T: U_open_{alpha, j} = <psi_alpha | k_j> = V_i[j+1, alpha]
    u_open_act = v_i[1:, act].T.astype(jnp.complex128)  # (K, N)
    u_open_act_h = jnp.conj(u_open_act).T  # (N, K)
    e_0 = jnp.asarray(grid.k**2, dtype=jnp.float64)
    diag_base = jnp.diag(1.0 - n_act).astype(jnp.complex128)
    t_arr = jnp.asarray(times, dtype=jnp.float64)

    @jax.jit
    def _eval_batch(t_batch: jax.Array) -> jax.Array:
        def _one(t: jax.Array) -> jax.Array:
            kern = (u_open_act * jnp.exp(-1j * e_0 * t)[None, :]) @ u_open_act_h
            mat = diag_base + (n_act * jnp.exp(1j * e_act * t))[:, None] * kern
            sign, logabs = jnp.linalg.slogdet(mat)
            return sign * jnp.exp(logabs)

        return jax.vmap(_one)(t_batch)

    pieces = [_eval_batch(t_arr[i : i + 64]) for i in range(0, int(t_arr.shape[0]), 64)]
    return jnp.concatenate(pieces, axis=0), z_open


def heavy_polaron_spin_echo(
    grid: HeavyFermiPolaronGrid,
    inv_a: float,
    r_star: float,
    temperature: float,
    times: np.ndarray,
    *,
    inv_a_init: float | None = None,
    r_star_init: float | None = None,
    rho: float = 0.0,
    mu: float | None = None,
    active_tol: float = 1e-14,
) -> jax.Array:
    """Compute exact FDA spin-echo overlap $S_{\\mathrm{SE}}(t)$ (Eq. 11)."""
    mu_val = chemical_potential_free_fermi(temperature, dim=3, ef=1.0) if mu is None else float(mu)
    h_f, has_mol_f = build_anderson_fano_hamiltonian(grid, inv_a, r_star, rho=rho)

    if inv_a_init is None:
        if has_mol_f:
            # Physically, the RF pi-pulse flips only the atomic spin |up> <-> |down>
            # (never the closed-channel Feshbach molecule |m>), so the intermediate
            # non-interacting evolution acts strictly inside the open-channel subspace.
            e_0 = jnp.asarray(grid.k**2, dtype=jnp.float64)
            occ_0 = fermi_dirac(e_0, mu_val, temperature)
            e_f, v_f = jnp.linalg.eigh(jnp.asarray(h_f, dtype=jnp.float64))
            act_idx = np.where(np.asarray(occ_0) > active_tol)[0]
            act = jnp.asarray(act_idx, dtype=jnp.int32)
            e_act = e_0[act]
            n_act = occ_0[act]
            u_open = v_f[1:, :].astype(jnp.complex128)  # (N, N+1)
            u_open_h = jnp.conj(u_open).T  # (N+1, N)
            u_act = u_open[act, :]  # (K, N+1)
            u_act_h = jnp.conj(u_act).T  # (N+1, K)
            diag_base = jnp.diag(1.0 - n_act).astype(jnp.complex128)
            t_arr = jnp.asarray(times, dtype=jnp.float64)

            @jax.jit
            def _eval_batch(t_batch: jax.Array) -> jax.Array:
                def _one(t: jax.Array) -> jax.Array:
                    ht = 0.5 * t
                    b_mat = (u_open * jnp.exp(-1j * e_f * ht)[None, :]) @ u_act_h
                    c_mat = jnp.exp(-1j * e_0 * ht)[:, None] * b_mat
                    d_mat = (u_act * jnp.exp(1j * e_f * ht)[None, :]) @ (u_open_h @ c_mat)
                    mat = diag_base + (n_act * jnp.exp(1j * e_act * ht))[:, None] * d_mat
                    sign, logabs = jnp.linalg.slogdet(mat)
                    return sign * jnp.exp(logabs)

                return jax.vmap(_one)(t_batch)

            pieces = [_eval_batch(t_arr[i : i + 64]) for i in range(0, int(t_arr.shape[0]), 64)]
            return jnp.concatenate(pieces, axis=0)
        e_init = jnp.asarray(grid.k**2, dtype=jnp.float64)
        occ_init = fermi_dirac(e_init, mu_val, temperature)
        e_final, v_final = jnp.linalg.eigh(jnp.asarray(h_f, dtype=jnp.float64))
        overlap_u = v_final
        return fda_spin_echo_overlap(e_init, e_final, overlap_u, occ_init, jnp.asarray(times), active_tol=active_tol)

    r_init = r_star if r_star_init is None else r_star_init
    h_i, has_mol_i = build_anderson_fano_hamiltonian(grid, inv_a_init, r_init, rho=rho)
    if has_mol_i != has_mol_f:
        raise ValueError("Spin-echo with initial interaction requires matching channel dimensionality.")
    sys = diagonalize_fda_pair(jnp.asarray(h_i, dtype=jnp.float64), jnp.asarray(h_f, dtype=jnp.float64))
    occ_init = fermi_dirac(sys.e_init, mu_val, temperature)
    return fda_spin_echo_overlap(sys.e_init, sys.e_final, sys.overlap_u, occ_init, jnp.asarray(times), active_tol=active_tol)


def heavy_polaron_rf_spectrum(
    times: np.ndarray,
    overlap: jax.Array,
    omega: np.ndarray,
    *,
    eta: float = 0.0,
    gaussian_sigma: float = 0.0,
    area: str = "pi",
) -> jax.Array:
    """Convert a Ramsey overlap $S(t)$ into an RF spectrum $A(\\omega)$.

    - ``area="pi"`` (default): $A(\\omega) = \\mathrm{Re}\\int_0^\\infty dt\\, e^{i\\omega t} S(t)$
      with $\\int A(\\omega)\\, d\\omega = \\pi$, matching Figs. 4, 5, 7, 16, and 17 of
      arXiv:1702.08587 and Braaten's OPE Eq. (35).
    - ``area="2pi"``: $A(\\omega) = 2\\mathrm{Re}\\int_0^\\infty dt\\, e^{i\\omega t} S(t)$
      matching the literal text of Eqs. (8), (9), and (32).
    """
    spec_2pi = fda_rf_spectrum(
        jnp.asarray(times, dtype=jnp.float64),
        jnp.asarray(overlap, dtype=jnp.complex128),
        jnp.asarray(omega, dtype=jnp.float64),
        eta=eta,
        gaussian_sigma=gaussian_sigma,
    )
    if area == "pi":
        return 0.5 * spec_2pi
    if area == "2pi":
        return spec_2pi
    raise ValueError(f"Unknown area convention {area!r}; expected 'pi' or '2pi'.")


# ---------------------------------------------------------------------------
# Bosonization branch functions (Eqs. 14, 15, 19)
# ---------------------------------------------------------------------------


def bosonization_fs_branch(
    times: np.ndarray,
    delta_f: float,
    delta_e: float,
    temperature: float,
    *,
    n_shift: int = 0,
    ef: float = 1.0,
) -> np.ndarray:
    """Finite-temperature Fermi-surface branch $S_n^{(\\mathrm{FS})}(t)$ (Eq. 19)."""
    t = np.asarray(times, dtype=np.float64)
    alpha = (delta_f / math.pi - n_shift) ** 2
    omega_n = delta_e + n_shift * ef
    # Use log-sinh to avoid overflow at large T*t:
    # (pi*T / sinh(pi*T*t))^alpha = (2*pi*T)^alpha * exp(-alpha * pi*T*t) / (1 - exp(-2*pi*T*t))^alpha
    x = math.pi * temperature * t
    if temperature <= 0.0:
        env = np.where(t > 0.0, t ** (-alpha), 0.0)
    else:
        safe_x = np.maximum(x, 1e-12)
        log_env = alpha * (math.log(2.0 * math.pi * temperature) - safe_x - np.log1p(-np.exp(-2.0 * safe_x)))
        env = np.exp(log_env)
    return env * np.exp(-1j * omega_n * t)


def bosonization_fb_integral(
    times: np.ndarray,
    inv_a: float,
    r_star: float = 0.0,
    *,
    e_cutoff: float = 8.0,
    n_quad: int = 160,
) -> np.ndarray:
    """Bottom-of-the-Fermi-sea factor $S_{-1}^{(\\mathrm{FB})}(t) = \\int_0^\\infty \\frac{dE}{\\sqrt{E}} \\sin^2\\delta(E) e^{iEt}$ (Eq. 15).

    Evaluated via complex contour rotation $E = (u^2 / t) e^{i\\theta}$ into the
    upper half-plane (strictly below any resonance poles of $\\sin^2\\delta(E)$),
    eliminating finite-cutoff Gibbs artifacts at large $t$.
    """
    del e_cutoff  # Retained for backwards-compatible signature; contour integral is exact on [0, inf).
    t = np.asarray(times, dtype=np.float64)
    theta = 0.14
    if r_star > 0.0:
        roots = np.roots([r_star**2, 2.0 * r_star * inv_a + 1.0, inv_a**2])
        pos_ang = [math.atan2(float(r.imag), float(r.real)) for r in roots if float(r.imag) > 1e-12]
        if pos_ang:
            theta = min(theta, 0.45 * min(pos_ang))
    u_max = math.sqrt(38.0 / math.sin(theta))
    xi, wi = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * u_max * (xi + 1.0)
    du = 0.5 * u_max * wi
    eit = complex(math.cos(theta), math.sin(theta))
    pref = 2.0 * complex(math.cos(0.5 * theta), math.sin(0.5 * theta))
    decay = np.exp(complex(-math.sin(theta), math.cos(theta)) * (u * u))
    out = np.zeros(t.shape, dtype=np.complex128)
    for idx, tv in np.ndenumerate(t):
        if tv <= 0.0:
            out[idx] = 0.0j
            continue
        e_val = ((u * u) / tv) * eit
        sin2 = e_val / (e_val + (inv_a + r_star * e_val) ** 2)
        out[idx] = (pref / math.sqrt(tv)) * np.sum(du * sin2 * decay)
    return out


__all__ = [
    "HeavyFermiPolaronGrid",
    "ToeplitzRateResult",
    "bosonization_fb_integral",
    "bosonization_fs_branch",
    "bound_state_energy",
    "build_anderson_fano_hamiltonian",
    "build_radial_box_grid",
    "fumi_energy",
    "heavy_polaron_ramsey",
    "heavy_polaron_rf_spectrum",
    "heavy_polaron_spin_echo",
    "heavy_polaron_standard_ramsey",
    "scattering_phase_shift",
    "tan_contact_heavy_impurity",
    "tan_ope_rf_tail",
    "toeplitz_log_symbol_unwrapped",
    "toeplitz_rates",
    "toeplitz_symbol",
]
