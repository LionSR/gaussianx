r"""Spatially extended Bosonic Kondo & Quantum Rydberg Central Spin Model.

Implements the parity-decoupled bosonic Gaussian TDVP formalism of
Ashida, Shi, Schmidt, Sadeghpour, Cirac & Demler:

- [`arXiv:1905.08523`](https://arxiv.org/abs/1905.08523) (*Phys. Rev. Lett.* **123**, 183001, 2019): Quantum Rydberg Central Spin Model
- [`arXiv:1905.09615`](https://arxiv.org/abs/1905.09615) (*Phys. Rev. A* **100**, 043618, 2019): Efficient variational approach to dynamics of a spatially extended bosonic Kondo model

**Mode ordering convention** (matching `1905.09615` Eq. 19 and `BosonParityDecoupling`):
The $2 N_b$ bosonic modes are ordered spin-up first, then spin-down:

$$
\mathbf{b} = (b_{1\uparrow}, \dots, b_{N_b\uparrow},\, b_{1\downarrow}, \dots, b_{N_b\downarrow})^{\mathsf{T}},
$$

with gaussianx blocked quadratures $\mathbf{R} = (\mathbf{x}, \mathbf{p})^{\mathsf{T}}$ of length $4 N_b$,
$[x_j, p_k] = 2i\delta_{jk}$, and environmental parity $P_{\mathrm{env}} = \exp(i\pi N_\uparrow)$
acting on the first $N_b$ modes.

Under $U = (1 + i \sigma_e^y P_{\mathrm{env}})/\sqrt{2}$ in fixed parity sector $\sigma_e^x = s \in \{+1, -1\}$:

$$
\tilde{H} = \mathbf{b}^\dagger \tilde{h}_0 \mathbf{b}
+ \frac{1}{4} P_{\mathrm{env}}\, \mathbf{b}^\dagger \Sigma_g \mathbf{b}
+ \frac{h_z}{2}\, s P_{\mathrm{env}}
+ \lambda\, (s P_{\mathrm{env}} + 2 N_\uparrow - 1)^2,
$$

with $\tilde{h}_0 = \mathrm{diag}(\boldsymbol{\varepsilon}) + \frac{s}{4}(\sigma^x \otimes g^x)$
and $\Sigma_g = s (\sigma^z \otimes g^z) - i (\sigma^y \otimes g^y)$.
The transverse term in [Eq. (6)](https://arxiv.org/html/1905.09615v5#S2.E6) has
$\frac{1}{4}\sigma_e^x S_{\mathrm{env}}^x$. We use $\frac{1}{2}\sigma_e^x S_{\mathrm{env}}^x$,
which gives the matrix in [Eq. (25)](https://arxiv.org/html/1905.09615v5#S2.E25)
and agrees with exact Fock diagonalization.

Use `with jax.enable_x64():` for dynamics.
"""

from dataclasses import dataclass, field
from functools import partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import eigh_tridiagonal, solve_triangular

from .. import fock, minimizers, solvers
from ..driver import RealTime
from ..observable import spectra
from ..operator.terms import (
    OperatorSum,
    boson_density_density_word,
    boson_linear_word,
    boson_quadratic_word,
    local_spin_word,
    product_word,
)
from ..quadrature import pchip_interpolate
from ..results import SolveResult
from ..transformations.parity import BosonParityDecoupling
from ..vqs import BosonGaussian, BosonKet, Coherent

# Physical constants in atomic units (hbar = m_e = e = 4 pi eps_0 = 1)
EH_OVER_HBAR_KHZ = 4.1341373335182e13  # Hartree / hbar in rad/ms (= 10^3 rad/s)
EH_OVER_H_KHZ = EH_OVER_HBAR_KHZ / (2.0 * np.pi)  # Hartree / h in linear kHz (cycles/ms)
A0_CM = 5.29177210903e-9  # Bohr radius in cm
M_RB87_AU = 86.909180531 / 5.48579909065e-4  # 87Rb atomic mass in m_e (~158425.74)
RB87_QUANTUM_DEFECT_S = 3.1311804  # 87Rb ns quantum defect
RB87_POLARIZABILITY_AU = 319.2  # 87Rb ground-state dipole polarizability alpha in a0^3


class RydbergBath(NamedTuple):
    """Single-particle radial mode basis for a Rydberg impurity immersed in a 3D BEC."""

    eps: Array  # (N_b,) single-particle eigenvalues of h_0 = -nabla^2/(2m) + V_0(r)
    g_mn: Array  # (N_b, N_b) real symmetric Kondo exchange matrix <u_m|g(r)|u_n>
    c_n: Array  # (N_b,) initial BEC box ground-state overlaps <u_n|u_ini>
    r_grid: Array  # (N_g,) stretched radial mesh on (r0, R) in a0
    V_T: Array  # (N_g,) triplet pseudopotential V_T(r) in `units`
    V_S: Array  # (N_g,) singlet pseudopotential V_S(r) in `units`
    V_0: Array  # (N_g,) spin-independent potential (3 V_T + V_S)/4 in `units`
    V_mean: Array  # (N_g,) mean-field potential (V_T + V_S)/2 in `units`
    g_r: Array  # (N_g,) radial exchange potential V_T(r) - V_S(r) in `units`
    bound_energies_mean: Array  # negative eigenvalues of V_mean (after dropping inner cutoff states)
    bound_wavefunctions_mean: Array  # (N_g, n_bound) radial u_nu(r) of V_mean (normalized in r)
    all_bound_energies_mean: Array  # all negative eigenvalues of V_mean including dropped inner states
    r0: float
    R: float
    units: str


class BosonicKondoTrajectory(NamedTuple):
    """Real-time evolution observables returned by `evolve_bosonic_kondo`."""

    t: Array  # (n_samples,) times
    mz: Array  # (n_samples,) central spin magnetization <sigma_e^z(t)>
    S: Array  # (n_samples,) complex Ramsey return amplitude <Psi_0|Psi(t)>
    E: Array  # (n_samples,) variational energy <H_tilde(t)>
    S_tot_z: Array  # (n_samples,) conserved spin <sigma_e^z + 2 N_up> (ideally 1)
    N_up: Array  # (n_samples,) excited bath spin-up boson number <N_up(t)>
    final_ket: BosonKet


class StaticCentralSpinResult(NamedTuple):
    r"""Exact $m \to \infty$ random central-spin Monte Carlo ensemble result."""

    omega: Array  # (n_omega,) frequency grid
    A_omega: Array  # (n_omega,) ensemble-averaged absorption spectrum A_{m->inf}(omega)
    t: Array  # (n_t,) time grid
    mz_mean: Array  # (n_t,) ensemble-averaged magnetization m_z^{m->inf}(t)
    mz_samples: Array  # (n_trace, n_t) representative single-realization trajectories
    mean_omega: Array  # scalar ensemble-averaged spectral first moment <omega>


def rydberg_s_wavefunction(
    r_grid: np.ndarray | Array,
    n_star: float = 87.0 - RB87_QUANTUM_DEFECT_S,
    *,
    r_max: float = 22000.0,
    dr: float = 1.0,
    r_core: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute the exact radial $s$-wave ($\ell = 0$) Rydberg electron wavefunction via inward Numerov.

    Integrates $P''(r) = -2 (E_{n^*} + 1/r) P(r)$ with $E_{n^*} = -1 / (2 {n^*}^2)$ inward from
    the classically forbidden tail `r_max` to `r_core`, normalizes $\int |P(r)|^2\,\mathrm{d}r = 1$,
    and interpolates onto `r_grid` (zero for $r > r_{\max}$).

    Returns `(P_r, psi_sq)` where $|\Psi_{ns}(r)|^2 = P(r)^2 / (4\pi r^2)$ in atomic units ($a_0^{-3}$).
    """
    r_query = np.asarray(r_grid, dtype=np.float64)
    r_top = max(float(r_max), float(2.0 * n_star * n_star + 20.0 * n_star))
    n_pts = int(np.ceil(r_top / dr))
    r_fine = np.arange(1, n_pts + 1, dtype=np.float64) * dr
    E_ryd = -0.5 / (n_star * n_star)
    f = -2.0 * (E_ryd + 1.0 / r_fine)

    P = np.zeros(n_pts, dtype=np.float64)
    P[-1] = 1e-100
    P[-2] = P[-1] * ((r_fine[-2] / r_fine[-1]) ** n_star) * np.exp(-(r_fine[-2] - r_fine[-1]) / n_star)
    h2_12 = (dr * dr) / 12.0
    c_mid = 2.0 + 10.0 * h2_12 * f
    c_side = 1.0 - h2_12 * f

    for i in range(n_pts - 2, 0, -1):
        val = (c_mid[i] * P[i] - c_side[i + 1] * P[i + 1]) / c_side[i - 1]
        P[i - 1] = val
        if abs(val) > 1e100:
            P *= 1e-100

    mask = r_fine >= r_core
    norm = np.sqrt(np.trapezoid(P[mask] ** 2, r_fine[mask]))
    P /= norm
    psi_sq_fine = (P * P) / (4.0 * np.pi * r_fine * r_fine)

    P_out = np.interp(r_query, r_fine, P, left=0.0, right=0.0)
    psi_sq_out = np.interp(r_query, r_fine, psi_sq_fine, left=0.0, right=0.0)
    return P_out, psi_sq_out


def boson_number(rho_cm3: float, R: float = 1.0e5) -> float:
    r"""Total bosons $N$ in the spherical box of radius $R$ ($a_0$) matching density `rho_cm3` ($\mathrm{cm}^{-3}$).

    From `1905.09615` App. B: $u_{\mathrm{ini}}(r) = \sqrt{2/R}\sin(\pi r / R)$ gives
    $|\psi_{\mathrm{ini}}(0)|^2 = \pi / (2 R^3)$, hence $N = (2/\pi)\,\rho R^3$.
    """
    rho_au = float(rho_cm3) * (A0_CM**3)
    return (2.0 / np.pi) * rho_au * (float(R) ** 3)


def interpolate_rydberg_potential(
    r_query: np.ndarray | Array,
    r_tab: np.ndarray | Array,
    V_T_tab: np.ndarray | Array,
    V_S_tab: np.ndarray | Array | None = None,
    *,
    method: str = "pchip",
    fill_value: float = 0.0,
) -> dict[str, Array]:
    r"""Interpolate tabulated radial Rydberg triplet/singlet potentials $(V_T(r), V_S(r))$ onto `r_query`.

    Computes the derived spin-independent potential $V_0 = \tfrac{1}{4}(3 V_T + V_S)$,
    mean-field potential $V_{\mathrm{mean}} = \tfrac{1}{2}(V_T + V_S)$, and Kondo exchange
    coupling $g(r) = V_T(r) - V_S(r)$ outside the tabulated domain clamped to `fill_value`.

    Parameters
    ----------
    r_query : Array or ndarray
        Radial points where the potentials are evaluated.
    r_tab : Array or ndarray
        1D tabulated radial coordinates (sorted automatically; entries must be distinct).
    V_T_tab : Array or ndarray
        Tabulated triplet potential $V_T(r)$ matching `r_tab`.
    V_S_tab : Array or ndarray or None, optional
        Tabulated singlet potential $V_S(r)$. When `None`, defaults to `V_T_tab` (zero exchange $g(r) = 0$).
    method : str, optional
        `"pchip"` (default, shape-preserving monotone cubic Hermite `quadrature.pchip_interpolate`)
        or `"linear"` (`jnp.interp`). Both are compatible with `jax.jit` and `jax.vmap`.
    fill_value : float, optional
        Constant value returned outside `[min(r_tab), max(r_tab)]` (default `0.0`).

    Returns
    -------
    dict[str, Array]
        Dictionary with keys ``V_T``, ``V_S``, ``V_0``, ``V_mean``, and ``g_r``.
    """
    if method not in ("pchip", "linear"):
        raise ValueError(f"Unknown interpolation method {method!r}; expected 'pchip' or 'linear'.")
    interp = pchip_interpolate if method == "pchip" else jnp.interp
    rq = jnp.asarray(r_query, dtype=jnp.float64)
    rt = jnp.asarray(r_tab, dtype=jnp.float64)
    vt = jnp.asarray(V_T_tab, dtype=jnp.float64)
    vs = vt if V_S_tab is None else jnp.asarray(V_S_tab, dtype=jnp.float64)
    if rt.ndim != 1 or rt.shape[0] < 2 or vt.shape != rt.shape or vs.shape != rt.shape:
        raise ValueError("r_tab, V_T_tab, and V_S_tab must be 1D arrays of one common length >= 2.")
    order = jnp.argsort(rt)
    rt = rt[order]
    inside = (rq >= rt[0]) & (rq <= rt[-1])
    V_T, V_S = (jnp.where(inside, interp(rq, rt, v[order]), fill_value) for v in (vt, vs))

    return {
        "V_T": V_T,
        "V_S": V_S,
        "V_0": 0.25 * (3.0 * V_T + V_S),
        "V_mean": 0.5 * (V_T + V_S),
        "g_r": V_T - V_S,
    }


def build_rydberg_bath(
    n_modes: int = 48,
    *,
    n_star: float = 87.0 - RB87_QUANTUM_DEFECT_S,
    a_T: float = -14.8,
    a_S: float = 0.627,
    energy_dependent: bool = True,
    alpha_pol: float = RB87_POLARIZABILITY_AU,
    mass_au: float = M_RB87_AU,
    r0: float = 2200.0,
    R: float = 1.0e5,
    n_grid: int = 900,
    drop_inner: int = 2,
    units: str = "kHz",
    tabulated_potential: tuple[np.ndarray | Array, np.ndarray | Array, np.ndarray | Array | None] | None = None,
    interp_method: str = "pchip",
) -> RydbergBath:
    r"""Construct the $\ell = 0$ radial single-particle basis for ${}^{87}\mathrm{Rb}(87s)$ in a spherical BEC box.

    Solves $\big[-\frac{1}{2m}\frac{\mathrm{d}^2}{\mathrm{d}r^2} + V(r)\big] u_n(r) = \varepsilon_n u_n(r)$
    with $u_n(r_0) = u_n(R) = 0$ on a smooth cubically stretched mesh using a variational
    tridiagonal discretization.

    Parameters
    ----------
    n_modes : int
        Number of retained single-particle modes (after dropping `drop_inner` inner-cutoff states).
    a_T, a_S : float
        Zero-energy triplet and singlet $e$-atom $s$-wave scattering lengths in $a_0$.
        With `energy_dependent=True` (O'Malley effective-range expansion
        $a(k) = a(0) - \frac{\pi}{3}\alpha k + \frac{4}{3} a(0)\alpha k^2 \ln k$), default
        $(a_T = -14.8,\, a_S = 0.627,\, \alpha = 319.2)$ yields $V_{\mathrm{mean}}$ outermost depth $-61.2\,\mathrm{kHz}$
        and bound states $(-21.41, -13.70, -3.76)\,\mathrm{kHz}$ matching `1905.09615` App. Fig. 1
        $(-21.5, -13.1, -3.8)\,\mathrm{kHz}$.
    units : str
        `"kHz"` for linear $E/h$ ($\mathrm{kHz}$, matching `1905.08523` / `1905.09615` plotted frequency
        and $\mathrm{ms}$ time axes under $e^{-i H t}$) or `"rad_ms"` for angular $E/\hbar$ ($\mathrm{rad}/\mathrm{ms}$).
    tabulated_potential : tuple or None, optional
        Optional `(r_tab, V_T_tab, V_S_tab)` tabulated radial potentials (with `r_tab` in $a_0$
        and `V_T_tab`, `V_S_tab` in `units`; `V_S_tab` may be `None`). When provided, bypasses
        the Fermi pseudopotential formula and interpolates via `interpolate_rydberg_potential`.
    interp_method : str, optional
        Interpolation method (`"pchip"` or `"linear"`) used when `tabulated_potential` is given.
    """
    if units == "kHz":
        e_scale = EH_OVER_H_KHZ
    elif units == "rad_ms":
        e_scale = EH_OVER_HBAR_KHZ
    else:
        raise ValueError(f"Unknown units {units!r}; expected 'kHz' or 'rad_ms'.")

    # Smooth cubic coordinate stretching s in (0, 1) -> r in (r0, R), dense in [r0, 20000 a0]
    ds = 1.0 / (n_grid + 1)
    s = np.arange(1, n_grid + 1, dtype=np.float64) * ds
    s_mid = (np.arange(0, n_grid + 1, dtype=np.float64) + 0.5) * ds
    c_map = 0.16
    p_map = 3.0
    span = float(R - r0)
    rg = r0 + span * (c_map * s + (1.0 - c_map) * (s**p_map))
    Jg = span * (c_map + (1.0 - c_map) * p_map * (s ** (p_map - 1.0)))
    J_mid = span * (c_map + (1.0 - c_map) * p_map * (s_mid ** (p_map - 1.0)))

    # Symmetric positive-definite variational tridiagonal kinetic operator in w(s) = sqrt(J(s)) u(r(s))
    inv_Jmid = 1.0 / J_mid
    inv_sqrt_J = 1.0 / np.sqrt(Jg)
    fac = 1.0 / (2.0 * mass_au * ds * ds)
    diag_T = fac * (inv_Jmid[:-1] + inv_Jmid[1:]) * (inv_sqrt_J * inv_sqrt_J)
    off_T = -fac * inv_Jmid[1:-1] * inv_sqrt_J[:-1] * inv_sqrt_J[1:]

    if tabulated_potential is not None:
        r_tab, vt_tab, vs_tab = tabulated_potential
        pots = interpolate_rydberg_potential(rg, r_tab, vt_tab, vs_tab, method=interp_method)
        V_T_au = np.asarray(pots["V_T"], dtype=np.float64) / e_scale
        V_S_au = np.asarray(pots["V_S"], dtype=np.float64) / e_scale
    else:
        _, psi_sq = rydberg_s_wavefunction(rg, n_star=n_star)
        E_ryd = -0.5 / (n_star * n_star)
        if energy_dependent:
            k_g = np.sqrt(np.maximum(2.0 * (1.0 / rg + E_ryd), 0.0))
            ln_k = np.log(np.maximum(k_g, 1e-12))
            aT_r = a_T - (np.pi / 3.0) * alpha_pol * k_g + (4.0 / 3.0) * a_T * alpha_pol * (k_g**2) * ln_k
            aS_r = a_S - (np.pi / 3.0) * alpha_pol * k_g + (4.0 / 3.0) * a_S * alpha_pol * (k_g**2) * ln_k
        else:
            aT_r = np.full_like(rg, float(a_T))
            aS_r = np.full_like(rg, float(a_S))

        V_T_au = 2.0 * np.pi * aT_r * psi_sq
        V_S_au = 2.0 * np.pi * aS_r * psi_sq
    V_0_au = 0.25 * (3.0 * V_T_au + V_S_au)
    V_mean_au = 0.5 * (V_T_au + V_S_au)
    g_r_au = V_T_au - V_S_au

    # Diagonalize tridiagonal h_0 (basis Hamiltonian) and h_mean (bound-state diagnostics)
    with jax.enable_x64():
        off_j = jnp.asarray(off_T, dtype=jnp.float64)
        ev_0_j, W_0_j = eigh_tridiagonal(
            jnp.asarray(diag_T + V_0_au, dtype=jnp.float64), off_j, eigvals_only=False
        )
        ev_m_j, W_m_j = eigh_tridiagonal(
            jnp.asarray(diag_T + V_mean_au, dtype=jnp.float64), off_j, eigvals_only=False
        )
    ev_0, W_0 = np.asarray(ev_0_j, dtype=np.float64), np.asarray(W_0_j, dtype=np.float64)
    ev_m, W_m = np.asarray(ev_m_j, dtype=np.float64), np.asarray(W_m_j, dtype=np.float64)

    # Identify and drop `drop_inner` cutoff-dependent inner-localized bound states (r_peak < 8000 a0)
    def _select_indices(evals, W_vecs, n_keep):
        n_bound = int(np.sum(evals < 0.0))
        inner_candidates = []
        for idx in range(min(n_bound, drop_inner + 4)):
            u_r = W_vecs[:, idx] / np.sqrt(Jg * ds)
            r_pk = float(rg[np.argmax(np.abs(u_r))])
            if r_pk < 8000.0:
                inner_candidates.append(idx)
        dropped = set(inner_candidates[:drop_inner])
        kept = [i for i in range(len(evals)) if i not in dropped][:n_keep]
        return kept, dropped

    kept_0, _ = _select_indices(ev_0, W_0, n_modes)
    W_sel = W_0[:, kept_0]  # orthonormal discrete columns: W^T W = I

    # Initial lowest-energy box state u_ini(r) = sqrt(2/R) sin(pi r / R) in w-representation
    w_ini = np.sqrt(2.0 / R) * np.sin(np.pi * rg / R) * np.sqrt(Jg * ds)
    c_n = W_sel.T @ w_ini  # exact overlap int u_n(r) u_ini(r) dr

    # Exchange matrix g_mn = int u_m(r) g(r) u_n(r) dr = sum_j W_{jm} g(r_j) W_{jn}
    g_mn_au = (W_sel.T * g_r_au[None, :]) @ W_sel
    g_mn_au = 0.5 * (g_mn_au + g_mn_au.T)

    # Bound states of V_mean (matching App. Fig. 1)
    n_bound_m = int(np.sum(ev_m < 0.0))
    kept_m_all, dropped_m = _select_indices(ev_m, W_m, n_bound_m)
    kept_m = [i for i in range(n_bound_m) if i not in dropped_m]
    u_bound_m = W_m[:, kept_m] / np.sqrt(Jg[:, None] * ds)
    # Orient signs so outermost peak (or first lobe) matches App. Fig. 1 convention (positive near r0)
    for k in range(u_bound_m.shape[1]):
        if u_bound_m[min(10, n_grid - 1), k] < 0.0:
            u_bound_m[:, k] *= -1.0

    return RydbergBath(
        eps=jnp.asarray(ev_0[kept_0] * e_scale),
        g_mn=jnp.asarray(g_mn_au * e_scale),
        c_n=jnp.asarray(c_n),
        r_grid=jnp.asarray(rg),
        V_T=jnp.asarray(V_T_au * e_scale),
        V_S=jnp.asarray(V_S_au * e_scale),
        V_0=jnp.asarray(V_0_au * e_scale),
        V_mean=jnp.asarray(V_mean_au * e_scale),
        g_r=jnp.asarray(g_r_au * e_scale),
        bound_energies_mean=jnp.asarray(ev_m[kept_m] * e_scale),
        bound_wavefunctions_mean=jnp.asarray(u_bound_m),
        all_bound_energies_mean=jnp.asarray(ev_m[:n_bound_m] * e_scale),
        r0=float(r0),
        R=float(R),
        units=units,
    )


def initial_state(bath: RydbergBath, rho_cm3: float, *, ket: bool = True) -> BosonKet | BosonGaussian:
    r"""Build the initial BEC state $|\Psi_0\rangle = |\uparrow\rangle_e |\mathrm{BEC}_\downarrow\rangle$ in the parity-decoupled frame."""
    N_bos = boson_number(rho_cm3, bath.R)
    nb = bath.c_n.shape[0]
    alpha = jnp.concatenate([jnp.zeros(nb, dtype=bath.c_n.dtype), jnp.sqrt(N_bos) * bath.c_n])
    st = BosonGaussian.coherent(alpha)
    if ket:
        return BosonKet(st, jnp.zeros((), dtype=st.Delta_R.dtype))
    return st


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosonicKondoHamiltonian:
    r"""Parity-decoupled Bosonic Kondo / Rydberg Central Spin Hamiltonian (`1905.09615`).

    Works directly with `BosonGaussian`, `Coherent`, `BosonKet`, `driver.RealTime`,
    `driver.ImaginaryTime`, and `minimizers.minimize`.

    Attributes
    ----------
    eps : Array
        Shape `(2 * N_b,)` real mode energies (up modes $0 \dots N_b-1$, then down modes $N_b \dots 2N_b-1$).
    gx, gy, gz : Array
        Shape `(N_b, N_b)` real symmetric (or Hermitian) Kondo exchange coupling matrices.
    hz : Array
        Scalar Zeeman field acting on the central spin ($+h_z S_e^z$).
    lam : Array
        Scalar App. C spin-conservation penalty strength for $\lambda (s P_{\mathrm{env}} + 2 N_\uparrow - 1)^2$.
    sector_sign : float
        Static parity eigenvalue $\sigma_e^x \in \{+1, -1\}$.
    use_analytic_fields : bool
        If `True` (default), `fields(state)` uses the fast block-$2N_b$ closed-form
        expressions of `1905.09615` Eqs. (20)–(21) & App. C (verified to $< 10^{-13}$ against `jax.grad`).
    """

    eps: Array
    gx: Array
    gy: Array
    gz: Array
    hz: Array = field(default_factory=lambda: jnp.asarray(0.0))
    lam: Array = field(default_factory=lambda: jnp.asarray(0.0))
    sector_sign: float = field(default=1.0, metadata={"static": True})
    use_analytic_fields: bool = field(default=True, metadata={"static": True})
    sector = "boson"

    @property
    def n_modes(self) -> int:
        return int(self.gz.shape[-1])

    @property
    def parity(self) -> BosonParityDecoupling:
        return BosonParityDecoupling(
            subset=tuple(range(self.n_modes)),
            sector_sign=self.sector_sign,
        )

    @classmethod
    def from_bath(
        cls,
        bath: RydbergBath,
        *,
        anisotropy: float = 1.0,
        hz: float | Array = 0.0,
        lam: float | Array = 0.0,
        sector_sign: float = 1.0,
        use_analytic_fields: bool = True,
    ) -> "BosonicKondoHamiltonian":
        r"""Build an isotropic (`anisotropy=1.0`) or XXZ (`anisotropy` $= \sqrt{2}$) Rydberg Hamiltonian."""
        eps2 = jnp.concatenate([bath.eps, bath.eps])
        gz = bath.g_mn
        g_perp = jnp.asarray(anisotropy, dtype=gz.dtype) * gz
        return cls(
            eps=eps2,
            gx=g_perp,
            gy=g_perp,
            gz=gz,
            hz=jnp.asarray(hz, dtype=gz.dtype),
            lam=jnp.asarray(lam, dtype=gz.dtype),
            sector_sign=float(sector_sign),
            use_analytic_fields=use_analytic_fields,
        )

    @classmethod
    def mean_field(
        cls,
        bath: RydbergBath,
        *,
        hz: float | Array = 0.0,
        sector_sign: float = 1.0,
    ) -> "BosonicKondoHamiltonian":
        r"""Longitudinal-only quadratic Hamiltonian $H_\parallel$ (`gx = gy = 0`, `gz = g_mn`)."""
        return cls.from_bath(bath, anisotropy=0.0, hz=hz, lam=0.0, sector_sign=sector_sign)

    def _matrices(self, dtype):
        r"""Return real symmetric $H_0$ `(4 * N_b, 4 * N_b)` and complex $\Sigma_g$ `(2 * N_b, 2 * N_b)`."""
        nb = self.n_modes
        rdtype = jnp.finfo(jnp.result_type(dtype, 0.0)).dtype if jnp.iscomplexobj(jnp.empty((), dtype)) else dtype
        cdtype = jnp.result_type(rdtype, 1j)
        eps = self.eps if self.eps.shape[0] == 2 * nb else jnp.concatenate([self.eps, self.eps])
        eps = jnp.asarray(eps, dtype=cdtype)
        gx = jnp.asarray(self.gx, dtype=cdtype)
        gy = jnp.asarray(self.gy, dtype=cdtype)
        gz = jnp.asarray(self.gz, dtype=cdtype)
        s = self.sector_sign

        z_blk = jnp.zeros((nb, nb), dtype=cdtype)
        # h0_tilde = diag(eps) + (s / 4) (sigma^x kron gx)
        h0_tilde = jnp.diag(eps) + 0.25 * s * jnp.block([[z_blk, gx], [gx, z_blk]])
        # Real-symmetric quadrature matrix H0_mat = [[Re h0, -Im h0], [Im h0, Re h0]]
        h0_re = jnp.real(h0_tilde).astype(rdtype)
        h0_im = jnp.imag(h0_tilde).astype(rdtype)
        H0_mat = jnp.block([[h0_re, -h0_im], [h0_im, h0_re]])
        H0_mat = 0.5 * (H0_mat + H0_mat.T)

        # Sigma_g = s (sigma^z kron gz) - i (sigma^y kron gy) = [[s gz, -gy], [gy, -s gz]]
        Sigma_g = jnp.block([[s * gz, -gy], [gy, -s * gz]])
        return H0_mat, Sigma_g

    def energy(self, state: BosonGaussian | Coherent) -> Array:
        r"""Exact Gaussian expectation $\langle\tilde{H}\rangle$ using `BosonParityDecoupling.parity_moments`."""
        d = state.Delta_R
        G = state.Gamma_b
        G = 0.5 * (G + G.T)
        nb = self.n_modes
        H0_mat, Sigma_g = self._matrices(d.dtype)

        E0 = 0.25 * jnp.sum(H0_mat * G) + 0.25 * (d @ (H0_mat @ d)) - 0.25 * jnp.trace(H0_mat)
        p_val, Omega = self.parity.parity_moments(d, G)
        E1 = 0.25 * jnp.real(jnp.sum(Sigma_g * Omega)) + 0.5 * self.hz * self.sector_sign * p_val

        # Optional Appendix C spin-conservation penalty: lam * <(s P_env + 2 N_up - 1)^2>
        idx_S = jnp.concatenate([jnp.arange(nb), jnp.arange(2 * nb, 3 * nb)])
        d_S = d[idx_S]
        G_SS = G[idx_S][:, idx_S]
        M = 2 * nb
        tr_up = jnp.trace(G_SS) - M + jnp.sum(d_S * d_S)
        cal_P = 2.0 * jnp.real(jnp.trace(Omega[:nb, :nb])) - p_val
        V_pen = (
            2.0
            - tr_up
            + 0.25 * (tr_up * tr_up)
            + (d_S @ (G_SS @ d_S))
            + 0.5 * (jnp.sum(G_SS * G_SS) - M)
            + 2.0 * self.sector_sign * cal_P
        )
        return jnp.real(E0 + E1 + self.lam * V_pen)

    def _analytic_energy_and_fields(self, state: BosonGaussian) -> tuple[Array, Array, Array]:
        r"""Block-$2N_b$ closed-form $(E, h_\Delta, h_b)$ matching `1905.09615` Eqs. (20)–(21) & App. C."""
        d = state.Delta_R
        G = 0.5 * (state.Gamma_b + state.Gamma_b.T)
        nb = self.n_modes
        M = 2 * nb
        s = self.sector_sign
        H0_mat, Sigma_g = self._matrices(d.dtype)

        # Permute indices into S = up (x_up, p_up) and C = down (x_dn, p_dn), each of size M = 2*nb
        idx_S = jnp.concatenate([jnp.arange(nb), jnp.arange(2 * nb, 3 * nb)])
        idx_C = jnp.concatenate([jnp.arange(nb, 2 * nb), jnp.arange(3 * nb, 4 * nb)])

        # Quadratic H0 contribution
        H0_d = H0_mat @ d
        E0 = 0.25 * jnp.sum(H0_mat * G) + 0.25 * (d @ H0_d) - 0.25 * jnp.trace(H0_mat)

        # Single 2N_b x 2N_b real SPD Cholesky of G_SS (same Cholesky kernel as boson_twist!)
        G_SS = 0.5 * (G[idx_S][:, idx_S] + G[idx_S][:, idx_S].T)
        G_SC = G[idx_S][:, idx_C]
        G_CC = G[idx_C][:, idx_C]
        d_S = d[idx_S]
        d_C = d[idx_C]

        L = jnp.linalg.cholesky(G_SS)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(L)))
        y_D = solve_triangular(L, d_S, lower=True)
        p_val = jnp.exp(-0.5 * logdet - 0.5 * jnp.sum(y_D * y_D))

        inv_L = solve_triangular(L, jnp.eye(M, dtype=G.dtype), lower=True)
        K = inv_L.T @ inv_L  # G_SS^{-1} (M, M) symmetric
        v_S = K @ d_S  # (M,)
        X = -(K @ G_SC)  # (M, M): GB_inv = 0.5 * [[K, X], [0, I]]

        # Re(calG) blocks in (S, C) ordering from A = Sigma_z @ Sigma_g = [[s gz, -gy], [-gy, s gz]]
        # For real (gx, gy, gz), A is real; keep general real-part block formula for Hermitian g:
        A_uu = Sigma_g[:nb, :nb]
        A_ud = Sigma_g[:nb, nb:]
        A_du = -Sigma_g[nb:, :nb]
        A_dd = -Sigma_g[nb:, nb:]

        def _re_quad(blk):
            return jnp.block([[blk.real, -blk.imag], [blk.imag, blk.real]]).astype(G.dtype)

        Gcal_SS = _re_quad(A_uu)
        Gcal_SC = _re_quad(A_ud)
        Gcal_CS = _re_quad(A_du)
        Gcal_CC = _re_quad(A_dd)

        # Block products: W = GB_inv @ calG_re (in S, C blocks):
        # W_SS = 0.5 * (K @ Gcal_SS + X @ Gcal_CS)
        # W_SC = 0.5 * (K @ Gcal_SC + X @ Gcal_CC)
        # W_CS = 0.5 * Gcal_CS,   W_CC = 0.5 * Gcal_CC
        W_SS = 0.5 * (K @ Gcal_SS + X @ Gcal_CS)
        W_SC = 0.5 * (K @ Gcal_SC + X @ Gcal_CC)
        W_CS = 0.5 * Gcal_CS
        W_CC = 0.5 * Gcal_CC

        # B = GB_inv @ calG_re @ GB_inv^T = W @ GB_inv^T (in S, C blocks):
        # GB_inv^T = 0.5 * [[K, 0], [X^T, I]]
        B_SS = 0.5 * (W_SS @ K + W_SC @ X.T)
        B_SC = 0.5 * W_SC
        B_CS = 0.5 * (W_CS @ K + W_CC @ X.T)
        B_CC = 0.5 * W_CC

        # Exact cyclic trace identity:
        # Tr[calG^T M] = 0.5 * Tr[W^T (G - I)] + d^T B d
        I_M = jnp.eye(M, dtype=G.dtype)
        tr_W_GmI = (
            jnp.sum(W_SS * (G_SS - I_M))
            + jnp.sum(W_SC * G_SC)
            + jnp.sum(W_CS * G_SC.T)
            + jnp.sum(W_CC * (G_CC - I_M))
        )
        B_d_S = B_SS @ d_S + B_SC @ d_C
        B_d_C = B_CS @ d_S + B_CC @ d_C
        BT_d_S = B_SS.T @ d_S + B_CS.T @ d_C
        BT_d_C = B_SC.T @ d_S + B_CC.T @ d_C
        d_B_d = d_S @ B_d_S + d_C @ B_d_C

        E1 = -0.25 * p_val * (0.5 * tr_W_GmI + d_B_d) + 0.5 * self.hz * s * p_val

        # Assemble H_phi (Eq. 20) in (S, C) blocks:
        # H_phi_S = H0_d_S - 2 E1 v_S - 0.5 p_val (B_d_S + BT_d_S)
        # H_phi_C = H0_d_C - 0.5 p_val (B_d_C + BT_d_C)
        H_phi_S = H0_d[idx_S] - 2.0 * E1 * v_S - 0.5 * p_val * (B_d_S + BT_d_S)
        H_phi_C = H0_d[idx_C] - 0.5 * p_val * (B_d_C + BT_d_C)

        # Assemble H_Gamma (Eq. 21) in (S, C) blocks:
        # term_1 = outer(u_vec, u_vec) - K_lam  (supported ONLY on SS!)
        # B @ (2 Phi - I): Phi has S-col = outer(d, v_S) and C-col = 0!
        # So (B @ Phi)_SS = outer(B_d_S, v_S), (B @ Phi)_CS = outer(B_d_C, v_S), C-cols = 0!
        vv = jnp.outer(v_S, v_S)
        B2P_SS = 2.0 * jnp.outer(B_d_S, v_S) - B_SS
        B2P_SC = -B_SC
        B2P_CS = 2.0 * jnp.outer(B_d_C, v_S) - B_CS
        B2P_CC = -B_CC

        H_G_SS = H0_mat[idx_S][:, idx_S] + 2.0 * E1 * (vv - K) + 0.5 * p_val * (B2P_SS + B2P_SS.T)
        H_G_SC = H0_mat[idx_S][:, idx_C] + 0.5 * p_val * (B2P_SC + B2P_CS.T)
        H_G_CC = H0_mat[idx_C][:, idx_C] + 0.5 * p_val * (B2P_CC + B2P_CC.T)

        # App. C penalty V_pen and fields (supported purely on S block!)
        # Tr[M_SS] = 0.25 * (M - Tr[K] + ||v_S||^2)
        tr_Om_up = -0.25 * p_val * (M - jnp.trace(K) + jnp.sum(v_S * v_S))
        cal_P = 2.0 * tr_Om_up - p_val
        tr_up = jnp.trace(G_SS) - M + jnp.sum(d_S * d_S)
        G_SS_dS = G_SS @ d_S
        V_pen = (
            2.0
            - tr_up
            + 0.25 * (tr_up * tr_up)
            + (d_S @ G_SS_dS)
            + 0.5 * (jnp.sum(G_SS * G_SS) - M)
            + 2.0 * s * cal_P
        )

        K_sq = K @ K
        w_S = K @ v_S
        dP_dphi_S = -cal_P * v_S - p_val * w_S
        H_phi_V_S = 2.0 * (tr_up - 2.0) * d_S + 4.0 * G_SS_dS + 4.0 * s * dP_dphi_S

        dP_dG_SS = 0.5 * cal_P * (vv - K) + p_val * (
            0.5 * (jnp.outer(w_S, v_S) + jnp.outer(v_S, w_S)) - 0.5 * K_sq
        )
        H_G_V_SS = (
            2.0 * (tr_up - 2.0) * I_M
            + 4.0 * (G_SS + jnp.outer(d_S, d_S))
            + 8.0 * s * dP_dG_SS
        )

        H_phi_S = H_phi_S + self.lam * H_phi_V_S
        H_G_SS = H_G_SS + self.lam * H_G_V_SS

        # Scatter (S, C) blocks back to gaussianx blocked (x_up, x_dn, p_up, p_dn) order
        H_phi = jnp.zeros_like(d).at[idx_S].set(H_phi_S).at[idx_C].set(H_phi_C)
        H_Gam = (
            jnp.zeros_like(G)
            .at[jnp.ix_(idx_S, idx_S)]
            .set(H_G_SS)
            .at[jnp.ix_(idx_S, idx_C)]
            .set(H_G_SC)
            .at[jnp.ix_(idx_C, idx_S)]
            .set(H_G_SC.T)
            .at[jnp.ix_(idx_C, idx_C)]
            .set(H_G_CC)
        )
        H_Gam = 0.5 * (H_Gam + H_Gam.T)
        E_tot = jnp.real(E0 + E1 + self.lam * V_pen)
        return E_tot, H_phi, H_Gam

    def fields(self, state: BosonGaussian) -> tuple[Array, Array]:
        r"""Return $(h_\Delta, h_b) = \big(2\,\partial E/\partial\Delta_R,\, 4\,\mathrm{sym}(\partial E/\partial\Gamma_b)\big)$ for TDVP / ITE."""
        if self.use_analytic_fields:
            _, h_d, h_b = self._analytic_energy_and_fields(state)
            return h_d, h_b
        g = jax.grad(self.energy)(state)
        return 2.0 * g.Delta_R, 2.0 * (g.Gamma_b + g.Gamma_b.T)

    def magnetization(self, state: BosonGaussian | Coherent) -> Array:
        r"""Exact central-spin magnetization $m_z = \langle\sigma_e^z\rangle = \sigma_e^x \langle P_{\mathrm{env}}\rangle_G$."""
        p_val, _ = self.parity.parity_moments(state.Delta_R, state.Gamma_b)
        return self.sector_sign * jnp.real(p_val)

    def spin_occupations(self, state: BosonGaussian | Coherent) -> tuple[Array, Array]:
        r"""Return $(\langle N_\uparrow\rangle, \langle N_\downarrow\rangle)$ total environmental boson numbers per spin."""
        nb = self.n_modes
        d, G = state.Delta_R, state.Gamma_b
        diag_G = jnp.diagonal(G)
        idx_S = jnp.concatenate([jnp.arange(nb), jnp.arange(2 * nb, 3 * nb)])
        idx_C = jnp.concatenate([jnp.arange(nb, 2 * nb), jnp.arange(3 * nb, 4 * nb)])
        N_up = 0.25 * jnp.sum(d[idx_S] ** 2 + diag_G[idx_S] - 1.0)
        N_dn = 0.25 * jnp.sum(d[idx_C] ** 2 + diag_G[idx_C] - 1.0)
        return N_up, N_dn


def _observe_ket(ket: BosonKet, ham: BosonicKondoHamiltonian, init_ket: BosonKet):
    st = ket.state
    mz = ham.magnetization(st)
    S_val = init_ket.overlap(ket)
    E_val = ham.energy(st)
    N_up, _ = ham.spin_occupations(st)
    S_tot_z = mz + 2.0 * N_up
    return mz, S_val, E_val, S_tot_z, N_up


def _observe_gaussian(st: BosonGaussian, ham: BosonicKondoHamiltonian, init_st: BosonGaussian):
    mz = ham.magnetization(st)
    E_val = ham.energy(st)
    N_up, _ = ham.spin_occupations(st)
    S_tot_z = mz + 2.0 * N_up
    return mz, E_val, S_tot_z, N_up


def _as_ket(state: BosonKet | BosonGaussian) -> BosonKet:
    return state if isinstance(state, BosonKet) else BosonKet(state, jnp.zeros((), dtype=state.Delta_R.dtype))


def evolve_bosonic_kondo(
    H: BosonicKondoHamiltonian,
    state0: BosonKet | BosonGaussian,
    dt: float,
    n_steps: int,
    *,
    stride: int = 1,
    track_overlap: bool = True,
    ref_ket: BosonKet | BosonGaussian | None = None,
) -> BosonicKondoTrajectory:
    r"""Real-time TDVP evolution via `BosonKet` (or `BosonGaussian`) + `driver.RealTime.trajectory`.

    Uses module-level static observer callbacks so repeated calls with the same `(n_modes,
    n_steps, stride)` reuse a single compiled XLA kernel without recompilation.
    To continue a trajectory in chunks, pass the previous `final_ket` as `state0` and the
    original initial ket as `ref_ket`, so that the Ramsey amplitude
    $S(t) = \langle\Psi_{\mathrm{ref}}|\Psi(t)\rangle$ stays continuous across chunks
    (by default the reference is `state0`).
    Returns `BosonicKondoTrajectory(t, mz, S, E, S_tot_z, N_up, final_ket)`.
    """
    if track_overlap:
        ref = None if ref_ket is None else _as_ket(ref_ket)
        final_ket, obs = RealTime(H, _as_ket(state0), dt=dt).trajectory(
            n_steps, _observe_ket, stride=stride, reference=ref
        )
        mz_t, S_t, E_t, S_tot_z_t, N_up_t = obs
    else:
        st0 = state0.state if isinstance(state0, BosonKet) else state0
        drv = RealTime(H, st0, dt=dt)
        final_st, (mz_t, E_t, S_tot_z_t, N_up_t) = drv.trajectory(
            n_steps, _observe_gaussian, stride=stride
        )
        S_t = jnp.ones_like(mz_t, dtype=jnp.result_type(mz_t, 1j))
        final_ket = BosonKet(final_st, jnp.zeros((), dtype=final_st.Delta_R.dtype))

    t_grid = jnp.arange(mz_t.shape[0], dtype=mz_t.dtype) * (stride * dt)
    return BosonicKondoTrajectory(
        t=t_grid,
        mz=mz_t,
        S=S_t,
        E=E_t,
        S_tot_z=S_tot_z_t,
        N_up=N_up_t,
        final_ket=final_ket,
    )


def solve_ground_state(
    H: BosonicKondoHamiltonian,
    state0: BosonGaussian,
    *,
    dt: float = 0.01,
    tol: float = 1e-7,
    ftol: float | None = None,
    max_steps: int = 5000,
) -> SolveResult:
    r"""Imaginary-time ground-state solver (`1905.09615` App. A) via `minimizers.ImaginaryTimeFlow`.

    The result is unchecked: call `.checked()` or read `.converged`. Pass a converged `.value`
    as `state0` to warm-start a parameter continuation. With `ftol`, relaxation also stops once
    $|E_{k+1} - E_k| \le \mathrm{ftol} \cdot \max(1, |E_{k+1}|)$ between consecutive RK4 steps,
    before the residual reaches `tol`.
    """
    flow = minimizers.ImaginaryTimeFlow(dt, tol, max_steps, ftol=ftol)
    return minimizers.minimize(H, state0, flow).to_host()


def mean_field_ramsey(
    bath: RydbergBath,
    rho_cm3: float,
    t_grid: Array,
    *,
    hz: float = 0.0,
) -> tuple[Array, Array]:
    r"""Exact quadratic $H_\parallel$ Ramsey return amplitude $S_{\mathrm{MF}}(t)$ and mean-field shift $\Delta_{\mathrm{MF}}$.

    For $S_e^z = +1/2$ and $|\mathrm{BEC}_\downarrow\rangle$, $H_\parallel$ reduces to free bosons
    in $h_{\mathrm{MF}} = \mathrm{diag}(\boldsymbol{\varepsilon}) - g / 4$ plus scalar $+h_z / 2$,
    yielding the exact coherent-state overlap:

    $$
    S_{\mathrm{MF}}(t) = e^{-i h_z t / 2} \exp\!\big(N (\mathbf{c}^{\mathsf{T}} e^{-i h_{\mathrm{MF}} t} \mathbf{c} - \|\mathbf{c}\|^2)\big).
    $$
    """
    N_bos = boson_number(rho_cm3, bath.R)
    h_mf = jnp.diag(bath.eps) - 0.25 * bath.g_mn
    h_mf = 0.5 * (h_mf + h_mf.T)
    w, V = jnp.linalg.eigh(h_mf)
    ov = (V.T @ bath.c_n) ** 2
    t_arr = jnp.asarray(t_grid)
    phase_sum = jnp.sum(ov[:, None] * jnp.exp(-1j * w[:, None] * t_arr[None, :]), axis=0)
    S_mf = jnp.exp(-0.5j * hz * t_arr + N_bos * (phase_sum - jnp.sum(ov)))
    Delta_mf = N_bos * (bath.c_n @ (h_mf @ bath.c_n)) + 0.5 * hz
    return S_mf, Delta_mf


def absorption_spectrum(
    t: Array,
    S_t: Array,
    omega_grid: Array,
    *,
    gamma: float = 0.0,
) -> Array:
    r"""Compute absorption spectrum $A(\omega) = \mathrm{Re}\,\int_0^T \mathrm{d}t\, e^{(i\omega - \gamma) t} S(t)$."""
    _, A = spectra.absorption(S_t, t, eta=gamma, omega_grid=omega_grid, pi_norm=False)
    return A


def magnetization_spectrum(
    t: Array,
    mz_t: Array,
    omega_grid: Array,
    *,
    gamma: float = 0.0,
    subtract_mean: bool = False,
    hann: bool = True,
) -> Array:
    r"""Normalized Fourier spectrum $|\tilde{m}_z(\omega)|$ of central-spin dynamics $m_z(t)$."""
    t_arr = jnp.asarray(t)
    mz_arr = jnp.asarray(mz_t)
    sig = mz_arr - jnp.mean(mz_arr) if subtract_mean else mz_arr
    win = jnp.hanning(t_arr.shape[0]).astype(t_arr.dtype) if hann else jnp.ones_like(t_arr)
    # Normalized by the transform of 1 at omega = 0, so the factor exp(-gamma t_0) cancels.
    norm = spectra.transform(jnp.ones_like(t_arr), t_arr, jnp.zeros(1), eta=gamma, window=win).real[0]
    amplitude = jnp.abs(spectra.transform(sig, t_arr, omega_grid, eta=gamma, window=win))
    return amplitude / jnp.maximum(norm, 1e-15 * jnp.exp(-gamma * t_arr[0]))


def spectral_autocorrelation(
    omega: Array,
    A_omega: Array,
    *,
    fit_gaussian: bool = True,
) -> tuple[Array, Array, Array]:
    r"""Compute normalized spectral autocorrelation $C(\nu) / C(0)$ (`1905.08523` Fig. 3).

    Subtracts a moment-matched (and least-squares refined) Gaussian envelope $G(\omega)$
    from $A(\omega)$ so $\delta A(\omega) = A(\omega) - G(\omega)$ isolates the molecular peaks,
    then evaluates $C(\nu) = \int \mathrm{d}\omega\, \delta A(\omega)\, \delta A(\omega + \nu)$ for $\nu \ge 0$.
    Returns `(nu_grid, C_norm, A_gauss)`.
    """
    om = np.asarray(omega, dtype=np.float64)
    A = np.asarray(A_omega, dtype=np.float64)
    d_om = float(om[1] - om[0])

    if fit_gaussian:
        A_pos = np.maximum(A, 0.0)
        area = float(np.trapezoid(A_pos, om))
        if area > 0.0:
            mu = float(np.trapezoid(om * A_pos, om) / area)
            var = float(np.trapezoid(((om - mu) ** 2) * A_pos, om) / area)
            sig = max(np.sqrt(max(var, d_om * d_om)), d_om)
            amp = area / (np.sqrt(2.0 * np.pi) * sig)
            # Refine Gaussian envelope (amp > 0, mu, sig > d_om) via solvers.least_squares
            with jax.enable_x64():
                om_j = jnp.asarray(om, dtype=jnp.float64)
                A_j = jnp.asarray(A, dtype=jnp.float64)
                p0 = jnp.array([math.log(max(amp, 1e-15)), mu, math.log(max(sig - d_om, 1e-12))], dtype=jnp.float64)

                def _gauss_res(params, om_v, A_v):
                    a_p = jnp.exp(params[0])
                    m_p = params[1]
                    s_p = d_om + jnp.exp(params[2])
                    z = (om_v - m_p) / s_p
                    return a_p * jnp.exp(-0.5 * z * z) - A_v

                p_fit_j, _, _ = solvers.least_squares(
                    _gauss_res, p0, om_j, A_j, rtol=1e-8, atol=1e-8, max_steps=64
                )
                p_fit = np.asarray(p_fit_j, dtype=np.float64)
                a_f, m_f, s_f = math.exp(float(p_fit[0])), float(p_fit[1]), d_om + math.exp(float(p_fit[2]))
            A_gauss = a_f * np.exp(-0.5 * ((om - m_f) / s_f) ** 2)
        else:
            A_gauss = np.zeros_like(A)
    else:
        A_gauss = np.zeros_like(A)

    dA = A - A_gauss
    n = len(om)
    # Exact linear autocorrelation via zero-padded FFT
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(dA, n=n_fft)
    C_full = np.fft.irfft(F * np.conj(F), n=n_fft)[:n] * d_om
    C_norm = C_full / max(float(C_full[0]), 1e-15)
    nu = np.arange(n, dtype=np.float64) * d_om
    return jnp.asarray(nu), jnp.asarray(C_norm), jnp.asarray(A_gauss)


@partial(jax.jit, static_argnames=("batch_size", "n_traces"))
def _static_central_spin_map(
    r_vecs: Array,
    n_actives: Array,
    r_arr: Array,
    V0_arr: Array,
    gpar_arr: Array,
    gperp_arr: Array,
    t_arr: Array,
    om_arr: Array,
    hz: Array,
    gamma: Array,
    *,
    batch_size: int,
    n_traces: int,
) -> tuple[Array, Array, Array, Array]:
    r"""Compiled batched arrowhead diagonalizer for $m \to \infty$ static central-spin MC."""
    max_atoms = r_vecs.shape[-1]
    atom_idx = jnp.arange(max_atoms)

    def _single_realization(sample: tuple[Array, Array]) -> tuple[Array, Array, Array]:
        r_vec, n_active = sample
        mask = (atom_idx < n_active).astype(jnp.float64)
        v0 = jnp.interp(r_vec, r_arr, V0_arr, left=0.0, right=0.0) * mask
        gp = jnp.interp(r_vec, r_arr, gpar_arr, left=0.0, right=0.0) * mask
        gperp = jnp.interp(r_vec, r_arr, gperp_arr, left=0.0, right=0.0) * mask

        V_tot = jnp.sum(v0)
        G_tot = jnp.sum(gp)
        # Exact (max_atoms + 1) x (max_atoms + 1) arrowhead matrix (1905.09615 Eqs. 33-34):
        # Inactive slots have g_perp = 0 so they decouple identically with zero weight |V[0, l]|^2 = 0!
        diag = jnp.concatenate(
            [
                jnp.array([V_tot - 0.25 * G_tot + 0.5 * hz]),
                V_tot + 0.25 * (G_tot - 2.0 * gp) - 0.5 * hz,
            ]
        )
        H = jnp.diag(diag)
        H = H.at[0, 1:].set(0.5 * gperp).at[1:, 0].set(0.5 * gperp)
        evals, weights = fock.spectral_weights(H, jnp.zeros_like(diag).at[0].set(1.0))

        # Exact xi_0(t) = sum_l w_l exp(-i E_l t) and m_z(t) = 2 |xi_0(t)|^2 - 1
        phases = jnp.exp(-1j * jnp.outer(evals, t_arr))
        xi0 = weights @ phases
        mz = 2.0 * (xi0.real**2 + xi0.imag**2) - 1.0

        # Lorentzian-broadened spectrum (exact causal Re int_0^inf dt e^{(i om - gamma)t} xi0(t))
        diff = om_arr[:, None] - evals[None, :]
        A_om = (gamma / (diff * diff + gamma * gamma)) @ weights
        mean_e = jnp.sum(weights * evals)
        return A_om, mz, mean_e

    A_all, mz_all, me_all = jax.lax.map(
        _single_realization, (r_vecs, n_actives), batch_size=batch_size
    )
    return (
        jnp.mean(A_all, axis=0),
        jnp.mean(mz_all, axis=0),
        mz_all[:n_traces],
        jnp.mean(me_all),
    )


def static_central_spin_mc(
    key: Array,
    r_grid: Array,
    V0_r: Array,
    g_par_r: Array,
    g_perp_r: Array,
    rho_cm3: float,
    *,
    r_min: float = 2200.0,
    r_max: float = 18000.0,
    n_samples: int = 2000,
    t_grid: Array | None = None,
    omega_grid: Array | None = None,
    gamma: float = 6.0,
    hz: float = 0.0,
    max_atoms: int | None = None,
    n_traces: int = 3,
    batch_size: int = 256,
) -> StaticCentralSpinResult:
    r"""Vectorized JAX exact $m \to \infty$ static central-spin Monte Carlo (`1905.09615` Sec. III.B).

    Samples $N_i \sim \mathrm{Poisson}\!\big(\rho \mathrm{Vol}(r_{\min}, r_{\max})\big)$
    uniform 3D atomic positions inside the Rydberg shell $[r_{\min}, r_{\max}]$, builds the exact
    $(N_{\max} + 1) \times (N_{\max} + 1)$ single-spin-flip arrowhead Hamiltonian in the conserved
    $S_{\mathrm{tot}}^z = \tfrac{1}{2} - \tfrac{N}{2}$ sector, and computes exact eigenvalues/weights
    (equivalent to the Bethe-root solution `1905.09615` Eqs. 38–43) via `jax.jit(jax.vmap(...))`.
    """
    r_arr = jnp.asarray(r_grid, dtype=jnp.float64)
    V0_arr = jnp.asarray(V0_r, dtype=jnp.float64)
    gpar_arr = jnp.asarray(g_par_r, dtype=jnp.float64)
    gperp_arr = jnp.asarray(g_perp_r, dtype=jnp.float64)

    if t_grid is None:
        t_arr = jnp.linspace(0.0, 0.35, 351, dtype=jnp.float64)
    else:
        t_arr = jnp.asarray(t_grid, dtype=jnp.float64)
    if omega_grid is None:
        om_arr = jnp.linspace(-600.0, 50.0, 651, dtype=jnp.float64)
    else:
        om_arr = jnp.asarray(omega_grid, dtype=jnp.float64)

    rho_au = float(rho_cm3) * (A0_CM**3)
    vol = (4.0 * np.pi / 3.0) * (float(r_max) ** 3 - float(r_min) ** 3)
    lam_pois = rho_au * vol
    if max_atoms is None:
        max_atoms = int(max(12, np.ceil(lam_pois + 6.0 * np.sqrt(max(lam_pois, 1.0)) + 6)))

    k_n, k_r = jax.random.split(key)
    counts = jax.random.poisson(k_n, lam_pois, shape=(n_samples,))
    counts = jnp.minimum(counts, max_atoms)
    u_rand = jax.random.uniform(k_r, shape=(n_samples, max_atoms), dtype=jnp.float64)
    radii = (float(r_min) ** 3 + u_rand * (float(r_max) ** 3 - float(r_min) ** 3)) ** (1.0 / 3.0)

    hz_arr = jnp.asarray(hz, dtype=jnp.float64)
    gamma_arr = jnp.asarray(gamma, dtype=jnp.float64)
    A_omega, mz_mean, mz_samples, mean_omega = _static_central_spin_map(
        radii,
        counts,
        r_arr,
        V0_arr,
        gpar_arr,
        gperp_arr,
        t_arr,
        om_arr,
        hz_arr,
        gamma_arr,
        batch_size=int(batch_size),
        n_traces=max(0, int(n_traces)),
    )

    return StaticCentralSpinResult(
        omega=om_arr,
        A_omega=A_omega,
        t=t_arr,
        mz_mean=mz_mean,
        mz_samples=mz_samples,
        mean_omega=mean_omega,
    )


# ---------------------------------------------------------------------------
# Exact total-number Fock ED reference solvers (built on gaussianx.fock)
# ---------------------------------------------------------------------------


def _fock_central_spin_mz(psi: Array) -> Array:
    r"""Central-spin expectation $\langle\sigma_e^z\rangle$ on `SpinFock(1) x BosonFock`."""
    psi_2d = psi.reshape(2, -1)
    p_up = jnp.sum(psi_2d[0].real ** 2 + psi_2d[0].imag ** 2)
    p_dn = jnp.sum(psi_2d[1].real ** 2 + psi_2d[1].imag ** 2)
    return p_up - p_dn


def exact_bosonic_kondo_fock_operator(
    H: BosonicKondoHamiltonian,
    *,
    n_max: int,
) -> tuple[fock.ProductSpace, fock.FockOperator]:
    r"""Build the exact total-number Fock Hamiltonian for `BosonicKondoHamiltonian`.

    Constructs the lab-frame spin–boson Hamiltonian on
    `ProductSpace((SpinFock(1), BosonFock(2 * n_bath, n_max, total_cutoff=True)))`:

    $$
    H_{\mathrm{BK}}
    = \sum_{k=0}^{2 N_b - 1} \varepsilon_k b_k^\dagger b_k
      + \frac{1}{2}\big(\sigma_e^x S_{\mathrm{env}}^x + \sigma_e^y S_{\mathrm{env}}^y + \sigma_e^z S_{\mathrm{env}}^z\big)
      + \frac{h_z}{2}\sigma_e^z
      + \lambda\,(\sigma_e^z + 2 N_\uparrow - 1)^2,
    $$

    where $S_{\mathrm{env}}^\alpha$ uses `H.gx`, `H.gy`, `H.gz` in the spin-up-first
    ordering $(b_{0\uparrow}, \dots, b_{N_b - 1,\uparrow}, b_{0\downarrow}, \dots, b_{N_b - 1,\downarrow})$.
    """
    nb = H.n_modes
    n_modes = 2 * nb
    spin_space = fock.SpinFock(1)
    boson_space = fock.BosonFock(n_modes, int(n_max), total_cutoff=True)
    space = fock.ProductSpace((spin_space, boson_space))

    eps_arr = jnp.asarray(H.eps, dtype=jnp.float64)
    if eps_arr.shape == (nb,):
        eps_full = jnp.concatenate([eps_arr, eps_arr])
    elif eps_arr.shape == (n_modes,):
        eps_full = eps_arr
    else:
        raise ValueError(f"Expected H.eps of length {nb} or {n_modes}, got shape {eps_arr.shape}.")

    gx = jnp.asarray(H.gx, dtype=jnp.complex128)
    gy = jnp.asarray(H.gy, dtype=jnp.complex128)
    gz = jnp.asarray(H.gz, dtype=jnp.complex128)
    hz = jnp.asarray(H.hz, dtype=jnp.float64)
    lam = jnp.asarray(H.lam, dtype=jnp.float64)
    has_lam = isinstance(lam, jax.core.Tracer) or bool(float(lam) != 0.0)

    sx, sy, sz = spin_space.local_spin_ops(pauli=False, dtype=jnp.complex128)  # S^a = sigma^a / 2
    site0 = np.zeros((1, 1), dtype=np.int32)

    def _spin_word(op: Array, coeff: Array | float = 1.0):
        return local_spin_word(site0, op[None, None, :, :], jnp.asarray([coeff], dtype=jnp.complex128))

    z_blk = jnp.zeros((nb, nb), dtype=jnp.complex128)
    # Bosonic spin operators S_env^x, S_env^y, S_env^z (each multiplied by S_e^alpha = sigma_e^alpha / 2).
    M_x = 0.5 * jnp.block([[z_blk, gx], [gx.conj().T, z_blk]])
    M_y = 0.5 * jnp.block([[z_blk, -1j * gy], [1j * gy.conj().T, z_blk]])
    M_z = 0.5 * jnp.block([[gz, z_blk], [z_blk, -gz]])

    # Penalty expansion: lam (sigma_e^z + 2 N_up - 1)^2
    # = 2 lam - 2 lam sigma_e^z - 4 lam N_up + 4 lam N_up^2 + 4 lam sigma_e^z N_up
    # Note 4 lam sigma_e^z N_up = 8 lam S_e^z N_up, folded into M_z, and -2 lam sigma_e^z = -4 lam S_e^z.
    bath_diag = eps_full
    zeeman_coeff = hz  # multiplies S_e^z = sigma_e^z / 2
    const_shift: Array | float = 0.0
    if has_lam:
        eye_nb = jnp.eye(nb, dtype=jnp.complex128)
        M_z = M_z.at[:nb, :nb].add(8.0 * lam * eye_nb)
        bath_diag = bath_diag.at[:nb].add(-4.0 * lam)
        zeeman_coeff = zeeman_coeff - 4.0 * lam
        const_shift = 2.0 * lam

    terms = [
        product_word((None, boson_quadratic_word(jnp.diag(bath_diag))), sector=space.sector),
        product_word((_spin_word(sz, zeeman_coeff), None), sector=space.sector),
        product_word((_spin_word(sx), boson_quadratic_word(M_x)), sector=space.sector),
        product_word((_spin_word(sy), boson_quadratic_word(M_y)), sector=space.sector),
        product_word((_spin_word(sz), boson_quadratic_word(M_z)), sector=space.sector),
    ]
    if has_lam:
        # boson_density_density_word(W, normal_ordered=False) = 0.5 * sum_{ij} W_{ij} n_i n_j
        W_pen = jnp.zeros((n_modes, n_modes), dtype=jnp.float64).at[:nb, :nb].set(8.0 * lam)
        terms.append(
            product_word(
                (None, boson_density_density_word(W_pen, normal_ordered=False)),
                sector=space.sector,
            )
        )

    H_op = fock.compile_operator(
        OperatorSum(tuple(terms), constant=const_shift, sector=space.sector),
        space,
        mode="matvec",
    )
    return space, H_op


def exact_bosonic_kondo_fock_ground(
    H: BosonicKondoHamiltonian,
    *,
    n_max: int,
) -> tuple[float, float, Array]:
    r"""Solve exact total-number Fock ground state of `BosonicKondoHamiltonian`.

    Returns `(E0, mz0, psi0)` where `E0` is the ground-state energy,
    `mz0` is $\langle\psi_0|\sigma_e^z|\psi_0\rangle$, and `psi0` is the
    normalized ground-state ket in `SpinFock(1) x BosonFock(2 * n_bath, n_max, total_cutoff=True)`.
    """
    _, H_op = exact_bosonic_kondo_fock_operator(H, n_max=n_max)
    e0, psi0 = fock.ground_state(H_op)
    mz0 = float(_fock_central_spin_mz(psi0))
    return float(jnp.real(e0)), mz0, psi0


def exact_bosonic_kondo_fock_evolve(
    H: BosonicKondoHamiltonian,
    alpha_up: Array,
    alpha_dn: Array,
    times: Array,
    *,
    n_max: int,
    spin_up: bool = True,
) -> tuple[Array, Array]:
    r"""Exact total-number Fock real-time coherent quench for `BosonicKondoHamiltonian`.

    Prepares the displaced product state
    $|\psi_0\rangle = |\uparrow/\downarrow\rangle_e \otimes D(\boldsymbol{\alpha}_\uparrow, \boldsymbol{\alpha}_\downarrow)|0\rangle$
    truncated to $\sum_k n_k \le n_{\max}$ and evolves under `H` via `gaussianx.fock.evolve`.
    Returns `(mz_t, S_t)` with $m_z(t) = \langle\psi(t)|\sigma_e^z|\psi(t)\rangle$ and
    $S(t) = \langle\psi_0|\psi(t)\rangle$.
    """
    space, H_op = exact_bosonic_kondo_fock_operator(H, n_max=n_max)
    boson_space = space.factors[1]
    assert isinstance(boson_space, fock.BosonFock)

    a_up = jnp.asarray(alpha_up, dtype=jnp.complex128).reshape(-1)
    a_dn = jnp.asarray(alpha_dn, dtype=jnp.complex128).reshape(-1)
    alpha = jnp.concatenate([a_up, a_dn])
    if alpha.shape != (boson_space.n_modes,):
        raise ValueError(
            f"Expected alpha_up and alpha_dn of length {H.n_modes} each, got {a_up.shape} and {a_dn.shape}."
        )

    vac_b = boson_space.vacuum(dtype=jnp.complex128)
    # D(alpha) = exp(sum_k (alpha_k b_k^dag - alpha_k^* b_k)) = exp(-i G_disp)
    # with Hermitian G_disp = sum_k ((i alpha_k) b_k^dag + (-i alpha_k^*) b_k).
    G_disp = fock.compile_operator(
        boson_linear_word(1j * alpha, kind="boson_creation"),
        boson_space,
        mode="matvec",
    )
    psi_b0 = fock.expm_step(G_disp, vac_b, 1.0, imag=True)
    psi_b0 = psi_b0 / jnp.linalg.norm(psi_b0)

    spin_vec = jnp.array([1.0, 0.0] if spin_up else [0.0, 1.0], dtype=jnp.complex128)
    psi0 = jnp.kron(spin_vec, psi_b0)

    def _observe(psi: Array) -> tuple[Array, Array]:
        return _fock_central_spin_mz(psi), jnp.vdot(psi0, psi)

    mz_t, S_t = fock.evolve(H_op, psi0, jnp.asarray(times, dtype=jnp.float64), _observe)
    return mz_t, S_t
