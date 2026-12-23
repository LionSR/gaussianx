"""Exact Bethe-ansatz, Yosida, Kondo-cloud, and Josephson harmonic benchmarks."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import gammaln

from ... import quadrature


# Analytical references & transport / screening diagnostics
# ---------------------------------------------------------------------------


def _lgamma_real(z: np.ndarray) -> np.ndarray:
    r"""Real $\ln \Gamma(z)$ for $z > 0$ via `jax.scipy.special.gammaln` in float64."""
    with jax.enable_x64():
        return np.asarray(gammaln(jnp.asarray(z, dtype=jnp.float64)), dtype=np.float64)


def _euler_sum_alternating(terms: np.ndarray) -> np.ndarray:
    """Euler acceleration for a strictly alternating series along axis=-1 (15-digit accuracy)."""
    # terms shape: (..., M)
    # Forward differences on the tail: sum_{k=0}^{M-1} a_k = sum_{j=0}^{M-1} 2^{-(j+1)} Delta^j a_0
    cur = terms.copy()
    acc = np.zeros(terms.shape[:-1], dtype=np.float64)
    weight = 0.5
    for _ in range(terms.shape[-1]):
        acc = acc + weight * cur[..., 0]
        cur = cur[..., :-1] + cur[..., 1:]
        weight *= 0.5
    return acc


def bethe_ansatz_magnetization(h_over_tk: float | np.ndarray | Array) -> np.ndarray:
    r"""Exact zero-temperature Kondo magnetization $m_{\mathrm{BA}}(h_z / T_K) \in [0, \tfrac{1}{2}]$.

    Implements Andrei & Lowenstein (1981) / `1802.03861` Eq. (48) (with the exact
    exponent $t$ on $\big[\frac{8}{\pi e}(T_K / h_z)^2\big]^t$ in the large-field integral branch).
    Uses Euler acceleration on the alternating tails for 14-digit continuity across
    $x_c = \sqrt{8 / (\pi e)}$ and satisfies $m_{\mathrm{BA}}(x) = x / 4 + O(x^3)$ as $x \to 0$.
    """
    x_arr = np.atleast_1d(np.asarray(h_over_tk, dtype=np.float64))
    x_c = math.sqrt(8.0 / (math.pi * math.e))
    out = np.zeros_like(x_arr)

    # Small-field convergent alternating series: x <= x_c
    low = (x_arr > 0.0) & (x_arr <= x_c)
    if np.any(low):
        xl = x_arr[low]
        n_direct, n_euler = 12, 48
        k_all = np.arange(n_direct + n_euler, dtype=np.float64)
        # Use lgamma to avoid factorial overflow:
        # log |term_k| = -lgamma(k+1) + (2k+1) log(pi/2) + (k-0.5) log((k+0.5)/(2pi)) + (2k+1) log(x)
        log_pref = (
            -_lgamma_real(k_all + 1.0)
            + (2.0 * k_all + 1.0) * math.log(0.5 * math.pi)
            + (k_all - 0.5) * np.log((k_all + 0.5) / (2.0 * math.pi))
        )
        signs = np.where((np.arange(n_direct + n_euler) % 2) == 0, 1.0, -1.0)
        terms = signs[None, :] * np.exp(
            log_pref[None, :] + np.outer(np.log(xl), 2.0 * k_all + 1.0)
        )
        total = np.sum(terms[:, :n_direct], axis=1) + _euler_sum_alternating(terms[:, n_direct:])
        out[low] = total / (4.0 * (math.pi**1.5))

    # Large-field integral representation: x > x_c
    # Panel 0 [0, 1] uses t = u^4 (dt = 4 u^3 du) to completely smooth the t*ln(t)
    # endpoint singularity at t = 0; remaining unit panels [n, n+1] alternate in sign
    # (-1)^n and are Euler-accelerated to 14-digit accuracy even right at x = x_c
    high = x_arr > x_c
    if np.any(high):
        xh = x_arr[high]
        log_fac = np.log((8.0 / (math.pi * math.e)) / (xh * xh))  # (n_high,)

        # Panel 0 on [0, 1] via t = u^4, u in [0, 1]:
        g0 = quadrature.QuadratureGrid.gauss_legendre(48, 0.0, 1.0)
        u0 = g0.nodes
        t0 = u0**4
        w0 = g0.weights * (4.0 * u0**3)
        base0 = (
            np.sinc(t0)
            * math.pi
            * np.exp(-t0 * (np.log(t0) - 1.0) + _lgamma_real(t0 + 0.5))
            * w0
        )
        p0_val = np.exp(np.outer(log_fac, t0)) @ base0

        # Panels 1 .. n_panels:
        n_direct, n_euler = 8, 44
        n_panels = n_direct + n_euler
        gp = quadrature.QuadratureGrid.gauss_legendre(24, 0.0, 1.0)
        panels = np.arange(1, 1 + n_panels, dtype=np.float64)[:, None]
        t_pts = panels + gp.nodes[None, :]  # (n_panels, 24)
        w_pts = gp.weights[None, :]
        base = (
            np.sinc(t_pts)
            * math.pi
            * np.exp(-t_pts * (np.log(t_pts) - 1.0) + _lgamma_real(t_pts + 0.5))
            * w_pts
        )
        panel_vals = np.einsum(
            "ipq,pq->ip", np.exp(log_fac[:, None, None] * t_pts[None, :, :]), base
        )
        integrand = (
            p0_val
            + np.sum(panel_vals[:, :n_direct], axis=1)
            + _euler_sum_alternating(panel_vals[:, n_direct:])
        )
        out[high] = 0.5 * (1.0 - integrand / (math.pi**1.5))

    return out[0] if np.ndim(h_over_tk) == 0 else out


def yosida_anisotropic_energy_and_m(
    h_bath: Array | np.ndarray, J_perp: float, J_par: float
) -> tuple[float, float]:
    r"""Exact Yosida single-particle variational ansatz (`1802.03861` Eqs. 43–45).

    Diagonalizes the effective single-particle Hamiltonian
    $H_Y = \mathrm{diag}(\varepsilon_{n \ge n_F}) - \frac{1}{4} J_{\mathrm{eff}}\, \psi_0 \psi_0^{\mathsf{T}}$
    above and at the Fermi level, with $J_{\mathrm{eff}} = 2 J_\perp + J_\parallel$ ($m = 0$)
    for $-J_\parallel \le J_\perp$ and $J_{\mathrm{eff}} = -J_\parallel$ ($m = \tfrac{1}{2}$)
    in the ferromagnetic regime.

    Returns
    -------
    tuple[float, float]
        `(E_yosida, m_yosida)` where `E_yosida` is the relative binding energy
        $E_{\mathrm{Yosida}} - E_f$ and `m_yosida` $\in \{0, \tfrac{1}{2}\}$.
    """
    h_np = np.asarray(h_bath, dtype=np.float64)
    evals, evecs = np.linalg.eigh(0.5 * (h_np + h_np.T))
    N_s = h_np.shape[0]
    n_F = N_s // 2  # zero-energy Fermi level mode index (even L => odd N_s)
    eps_pos = evals[n_F:]
    psi0 = evecs[0, n_F:]
    if -J_par <= J_perp:
        J_eff = 2.0 * J_perp + J_par
        m_y = 0.0
    else:
        J_eff = -J_par
        m_y = 0.5
    H_y = np.diag(eps_pos) - 0.25 * J_eff * np.outer(psi0, psi0)
    e_min = float(np.linalg.eigvalsh(H_y)[0])
    return e_min, m_y


def yosida_spin_correlation_z(
    h_bath: Array | np.ndarray, J_perp: float, J_par: float
) -> tuple[np.ndarray, float]:
    r"""Exact folded-basis $\chi^z_l = \langle \sigma^z_{\mathrm{imp}} \sigma^z_l \rangle / 4$ for the anisotropic Yosida ansatz (`1802.03861` Eqs. 42–45).

    Diagonalizes the effective single-particle Hamiltonian above and at the Fermi level
    and returns `(chi_z, E_yosida)`, where `chi_z` has shape `(N_s,)` with negative sign
    in the singlet regime ($-J_\parallel \le J_\perp$) and positive sign in the
    ferromagnetic regime ($-J_\parallel > J_\perp$).
    """
    h_np = np.asarray(h_bath, dtype=np.float64)
    evals, evecs = np.linalg.eigh(0.5 * (h_np + h_np.T))
    N_s = h_np.shape[0]
    n_F = N_s // 2
    eps_pos = evals[n_F:]
    psi_pos = evecs[:, n_F:]  # (N_s, n_pos)
    psi0 = psi_pos[0, :]
    if -J_par <= J_perp:
        J_eff = 2.0 * J_perp + J_par
        sign = -1.0  # singlet: <sigma^z_imp sigma^z_l> = -|phi_l|^2
    else:
        J_eff = -J_par
        sign = +1.0  # triplet FM: <sigma^z_imp sigma^z_l> = +|phi_l|^2
    H_y = np.diag(eps_pos) - 0.25 * J_eff * np.outer(psi0, psi0)
    w, v = np.linalg.eigh(0.5 * (H_y + H_y.T))
    d_vec = v[:, 0]
    phi_l = psi_pos @ d_vec
    chi_z = 0.25 * sign * (phi_l**2)
    return chi_z, float(w[0])


def extract_kondo_length(chi_folded: Array | np.ndarray, f: float = 0.05) -> float:
    r"""Extract Kondo screening length $\xi_K(f)$ from integrated even-site AF correlations (`1801.05825` Fig. 2).

    Evaluates the cumulative even-site antiferromagnetic sum

    $$
    \Sigma_{\mathrm{AF}}(l) = \sum_{|m| = 0, 2, 4, \dots \le l} \chi_m
    = \chi_{\mathrm{folded}}[0] + \sum_{m = 2, 4, \dots \le l} \chi_{\mathrm{folded}}[m]
    $$

    (using $\chi_{\mathrm{unfolded}}[+m] + \chi_{\mathrm{unfolded}}[-m] = \chi_{\mathrm{folded}}[m]$)
    and solves $1 - \Sigma_{\mathrm{AF}}(\xi_K) / \Sigma_{\mathrm{AF}}(L) = f$ by linear
    interpolation on even lattice sites.
    """
    chi = np.asarray(chi_folded, dtype=np.float64)
    even_sites = np.arange(0, len(chi), 2, dtype=np.float64)
    cum = np.cumsum(chi[0::2])
    frac_rem = 1.0 - cum / cum[-1]
    return float(np.interp(-f, -frac_rem, even_sites))


def kondo_cloud_radius(
    chi: Array | np.ndarray, r_squared: np.ndarray, weights: float | np.ndarray = 1.0
) -> float:
    r"""Radius $\xi = \big(\sum_j |\chi_j|\, r_j^2 / \sum_j |\chi_j|\big)^{1/2}$ of the Kondo cloud (`2501.05562` Eq. 17).

    `r_squared` holds the squared distances to the impurity. `weights` counts the sites that each
    entry stands for, such as `D4SquareGeometry.w_orb`. Without correlations the radius is NaN.
    """
    w = weights * np.abs(np.asarray(chi))
    total = np.sum(w)
    return math.sqrt(np.sum(w * r_squared) / total) if total > 1e-14 else math.nan


def harmonic_dc_ac(
    t: Array | np.ndarray, curr: Array | np.ndarray, V: float
) -> tuple[float, float]:
    r"""Decompose a steady-state current trace into DC and AC Josephson harmonics.

    Fits $I(t) \approx I_{\mathrm{dc}} + a \cos(2 V t) + b \sin(2 V t)$ by ordinary
    least squares over the supplied time window, returning $(I_{\mathrm{dc}}, I_{\mathrm{ac}})$
    with $I_{\mathrm{ac}} = \sqrt{a^2 + b^2}$.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    curr_arr = np.asarray(curr, dtype=np.float64)
    if len(t_arr) < 4 or V <= 1e-12:
        return float(np.mean(curr_arr)), float(np.std(curr_arr))
    omega = 2.0 * V
    X = np.column_stack([np.ones_like(t_arr), np.cos(omega * t_arr), np.sin(omega * t_arr)])
    coef, *_ = np.linalg.lstsq(X, curr_arr, rcond=None)
    return float(coef[0]), float(math.hypot(float(coef[1]), float(coef[2])))


def differential_conductance(
    V_arr: Array | np.ndarray, I_arr: Array | np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Compute chord and differential conductance from a steady-state $I(V)$ sweep in units of $e^2 / h$.

    Returns `(G_chord, G_diff_node, mid_pairs)` where:

    - `G_chord` $= 2\pi I / V$ is the chord conductance at each bias node.
    - `G_diff_node` $= 2\pi\, dI / dV$ is the nodal differential conductance anchored at $I(0) = 0$.
    - `mid_pairs` has shape `(len(V_arr) - 1, 2)` storing $(V_{\mathrm{mid}},\, 2\pi\,\Delta I / \Delta V)$.
    """
    V_np = np.asarray(V_arr, dtype=np.float64)
    I_np = np.asarray(I_arr, dtype=np.float64)
    two_pi = 2.0 * math.pi
    G_chord = two_pi * I_np / V_np
    V_ext = np.concatenate([[0.0], V_np])
    I_ext = np.concatenate([[0.0], I_np])
    G_diff_node = two_pi * np.gradient(I_ext, V_ext)[1:]
    V_mid = 0.5 * (V_np[:-1] + V_np[1:])
    G_diff_mid = two_pi * np.diff(I_np) / np.diff(V_np)
    return G_chord, G_diff_node, np.column_stack([V_mid, G_diff_mid])

