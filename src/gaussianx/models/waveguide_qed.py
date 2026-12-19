r"""Nonperturbative multimode waveguide QED in the asymptotically decoupled frame.

Implements the asymptotically decoupled (AD) non-Gaussian polaron formulation of
minimal-coupling multimode waveguide quantum electrodynamics from Y. Ashida,
T. Yokota, A. İmamoğlu, and E. Demler, *Nonperturbative Waveguide Quantum
Electrodynamics*, Phys. Rev. Research **4**, 023194 (2022) (`arXiv:2105.08833`):

- Exact Bogoliubov + AD unitary decoupling $\hat{U} = \exp(-i \hat{P}\hat{\Xi})$
  for arbitrary multimode photonic baths: even-parity folded 1D coupled-cavity
  arrays (Sec. IV & App. B), discretized 1D photonic continua
  (`gaussianx.quadrature.QuadratureGrid.gauss_legendre`), and gapless
  circuit-QED transmission lines (Sec. VI.B).
- Exact Gauss–Hermite vacuum-dressed effective potentials $V_{\mathrm{eff}}(Q)$
  (`waveguide_effective_potential`, `double_well_effective_barrier`, Eqs. 23 and 52).
- Real-symmetric polynomial-scaling few-photon AD exact diagonalization on
  `gaussianx.fock.BosonFock(M, N_c, total_cutoff=True)` with exact $\mathbb{Z}_2$
  parity splitting and optional variational polaron optimization via
  `gaussianx.minimizers.lbfgs`.
- Effective two-level AD-frame Jaynes–Cummings (RWA, Eqs. 53–56) and multimode
  Quantum Rabi (Eq. 60) models vs. naive Coulomb-gauge RWA (Eqs. 57–59).
- Single-photon waveguide scattering of the AD-frame two-level rotating-wave model ($t(\omega)$,
  $r(\omega)$, $T(\omega) + R(\omega) = 1$, diamagnetic phase shift, Lamb shift,
  and quasi-BIC linewidth turnover $\Gamma_{\mathrm{AD}} \propto g^{-3/2}$).
- Real-time quench dynamics $d_i \to d_f$ via `gaussianx.dynamics.gl4_step` /
  `rk4_step` (Sec. IV.D, Fig. 6), transforming back to Coulomb-gauge real-space
  photon occupations $n_x(t) = \langle \hat{a}_x^\dagger \hat{a}_x \rangle_{\mathrm{C}}$.
- Multi-emitter waveguide-mediated couplings $\mu_{ij}$, position-dependent
  effective mass $m_{\mathrm{eff},j}$, and effective transverse-field Ising
  couplings $J_{ij}$ (Sec. V, Eqs. 64–76).
- Gapless circuit-QED continuum Dyson–SCHA variational Gaussian reentrant
  localization–delocalization phase boundary (Sec. VI, Eqs. 95–100).

Units follow `NOTATION.md` ($\hbar = 1$), with default cavity/emitter scales
$\omega_c = m = 1$. All parameter and state containers are immutable JAX
PyTrees compatible with `jax.jit`, `jax.vmap`, and automatic differentiation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .. import dynamics, fock, minimizers, quadrature, solvers
from ..geometry.krylov import krylov_expm_multiply, lanczos_ground_state_restarted


# ---------------------------------------------------------------------------
# Pure-JAX PyTree containers
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class WaveguideQEDParams:
    r"""Parameters for a quantum emitter coupled to a multimode 1D photonic waveguide.

    Covers coupled-cavity arrays (`2105.08833` Sec. IV & App. B), discretized 1D
    photonic continua via `gaussianx.quadrature`, and single-mode reference checks.

    Attributes
    ----------
    omega_k : Array
        Bare photonic mode frequencies $\omega_k$ of shape `(M,)`.
    g_k : Array
        Bare light–matter mode couplings $g_k = q f_k \sqrt{\omega_k / (m \hbar)}$ of shape `(M,)`.
    g : Array
        Characteristic coupling strength $g = \sqrt{\sum_k g_k^2}$.
    omega_c : Array
        Characteristic resonator frequency $\omega_c > 0$.
    mass : Array
        Bare emitter mass $m > 0$.
    v : Array
        Double-well potential barrier $v$ in $V(Q) = v (1 - Q^2 / d^2)^2$
        (or harmonic frequency $\omega_0$ when `potential_kind == "harmonic"`).
    d : Array
        Double-well minimum position $d$ (unused when `potential_kind == "harmonic"`).
    mode_weights : Array
        Real-space mode amplitude $M_{0p}$ at the emitter position $x = 0$, shape `(M,)`.
    mode_transform : Array
        Orthogonal real-space-to-eigenmode matrix $M_{xp}$ of shape `(M, M)`.
    bandwidth : Array
        Cavity-array hopping $J$ (or UV cutoff $\Omega_{\mathrm{UV}}$ for `"continuum"`).
    bath_kind : str
        Bath discretization kind: `"cavity_array"` or `"continuum"`.
    potential_kind : str
        Emitter potential kind: `"double_well"` ($v (1 - Q^2 / d^2)^2$) or
        `"harmonic"` ($\frac{1}{2} m v^2 Q^2$).
    """

    omega_k: Array
    g_k: Array
    g: Array
    omega_c: Array
    mass: Array
    v: Array
    d: Array
    mode_weights: Array
    mode_transform: Array
    bandwidth: Array
    bath_kind: str = field(default="cavity_array", metadata={"static": True})
    potential_kind: str = field(default="double_well", metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class WaveguideQEDState:
    r"""Asymptotically decoupled ground and low-lying spectral state of waveguide QED."""

    params: WaveguideQEDParams
    omega_dressed: Array
    orthogonal_O: Array
    zeta_n: Array
    xi_n: Array
    xi_sq: Array
    m_eff: Array
    v_eff: Array
    d_eff: Array
    matter_energies: Array
    matter_states: Array
    matter_parities: Array
    x_grid: Array
    delta_g: Array
    g_tilde_n: Array
    g_tilde_n_bare_dv: Array
    ed_energies: Array
    ed_eigenvectors: Array
    ground_state: Array
    photon_number_ad: Array
    photon_number_coulomb: Array
    mode_occupations_ad: Array
    mode_occupations_coulomb: Array
    zero_point_shift: Array
    n_photon_cutoff: int = field(default=2, metadata={"static": True})
    alpha_cutoff: int = field(default=10, metadata={"static": True})
    parity_sector: str | None = field(default=None, metadata={"static": True})


# ---------------------------------------------------------------------------
# Coordinate grids, effective potentials, and 1D parity-adapted matter solver
# ---------------------------------------------------------------------------


def sinc_dvr_grid(n_grid: int, x_max: float | Array) -> tuple[Array, Array, Array]:
    r"""Colbert–Miller sinc-DVR 1D coordinate grid, momentum $\hat{P}$, and $\hat{P}^2$.

    Uses an equally spaced grid on $[-x_{\max}, x_{\max}]$ with spacing $\Delta x$.
    Matrix elements in the sinc-DVR basis are exact:

    $$
    (\hat{P}^2)_{ij} = \begin{cases}
      \frac{\pi^2}{3 \Delta x^2}, & i = j, \\
      \frac{2 (-1)^{i - j}}{\Delta x^2 (i - j)^2}, & i \neq j,
    \end{cases}
    \qquad
    (\hat{P})_{ij} = \begin{cases}
      0, & i = j, \\
      \frac{-i (-1)^{i - j}}{\Delta x (i - j)}, & i \neq j.
    \end{cases}
    $$
    """
    n_int = int(n_grid)
    if n_int < 3:
        raise ValueError(f"sinc_dvr_grid requires n_grid >= 3, got {n_grid}.")
    xm = jnp.asarray(x_max)
    xs = jnp.linspace(-xm, xm, n_int)
    dx = xs[1] - xs[0]
    idx = jnp.arange(n_int)
    diff = idx[:, None] - idx[None, :]
    sgn = jnp.where((diff % 2) == 0, 1.0, -1.0)
    d_safe = jnp.where(diff == 0, 1.0, diff.astype(xs.dtype))
    p2_op = jnp.where(
        diff == 0,
        (jnp.pi**2) / (3.0 * dx**2),
        2.0 * sgn / (dx**2 * d_safe**2),
    )
    p_op = jnp.where(
        diff == 0,
        0.0j,
        -1j * sgn / (dx * d_safe),
    )
    return xs, p_op, p2_op


def _parity_projectors(n_grid: int) -> tuple[Array, Array]:
    r"""Orthonormal even and odd reflection-parity subspaces on a symmetric grid."""
    if n_grid % 2 == 1:
        c = (n_grid - 1) // 2
        p_even = np.zeros((n_grid, c + 1), dtype=np.float64)
        p_even[c, 0] = 1.0
        p_odd = np.zeros((n_grid, c), dtype=np.float64)
        inv_s2 = 1.0 / math.sqrt(2.0)
        for j in range(1, c + 1):
            p_even[c + j, j] = inv_s2
            p_even[c - j, j] = inv_s2
            p_odd[c + j, j - 1] = inv_s2
            p_odd[c - j, j - 1] = -inv_s2
    else:
        c = n_grid // 2
        p_even = np.zeros((n_grid, c), dtype=np.float64)
        p_odd = np.zeros((n_grid, c), dtype=np.float64)
        inv_s2 = 1.0 / math.sqrt(2.0)
        for j in range(c):
            p_even[c + j, j] = inv_s2
            p_even[c - 1 - j, j] = inv_s2
            p_odd[c + j, j] = inv_s2
            p_odd[c - 1 - j, j] = -inv_s2
    return jnp.asarray(p_even), jnp.asarray(p_odd)


def _solve_symmetric_matter_1d(
    p2_op: Array,
    V_diag: Array,
    m_eff: Array,
    n_states: int,
) -> tuple[Array, Array, Array]:
    r"""Diagonalize $\hat{P}^2 / (2 m_{\mathrm{eff}}) + V(Q)$ preserving exact $\mathbb{Z}_2$ parity.

    By the 1D Sturm–Liouville oscillation theorem for symmetric confining
    potentials, even and odd eigenvalues strictly interleave
    ($E_0^+ < E_0^- < E_1^+ < E_1^- < \dots$). Explicit interleaving keeps
    parity indices strictly deterministic even in the ESC limit where
    tunneling splittings fall below `float64` machine precision.
    """
    n_grid = int(V_diag.shape[0])
    H_full = 0.5 * p2_op / m_eff + jnp.diag(V_diag)
    p_even, p_odd = _parity_projectors(n_grid)
    H_e = p_even.T @ H_full @ p_even
    H_o = p_odd.T @ H_full @ p_odd
    ev_e, U_e = jnp.linalg.eigh(0.5 * (H_e + H_e.T))
    ev_o, U_o = jnp.linalg.eigh(0.5 * (H_o + H_o.T))
    states_e = p_even @ U_e
    states_o = p_odd @ U_o

    k = min(int(n_states), int(ev_e.shape[0] + ev_o.shape[0]))
    n_e = min((k + 1) // 2, int(ev_e.shape[0]))
    n_o = min(k - n_e, int(ev_o.shape[0]))

    ev_out = jnp.zeros((n_e + n_o,), dtype=ev_e.dtype)
    ev_out = ev_out.at[0 : 2 * n_e : 2].set(ev_e[:n_e])
    ev_out = ev_out.at[1 : 2 * n_o : 2].set(ev_o[:n_o])

    st_out = jnp.zeros((n_grid, n_e + n_o), dtype=states_e.dtype)
    st_out = st_out.at[:, 0 : 2 * n_e : 2].set(states_e[:, :n_e])
    st_out = st_out.at[:, 1 : 2 * n_o : 2].set(states_o[:, :n_o])

    par_out = jnp.zeros((n_e + n_o,), dtype=jnp.int32)
    par_out = par_out.at[0 : 2 * n_e : 2].set(1)
    par_out = par_out.at[1 : 2 * n_o : 2].set(-1)
    return ev_out, st_out, par_out


def waveguide_effective_potential(
    V_fn: Callable[[Array], Array],
    x: Array,
    sigma_sq: float | Array,
    *,
    n_quad: int = 16,
) -> Array:
    r"""Exact vacuum-dressed effective potential $V_{\mathrm{eff}}(Q)$ via Gauss–Hermite quadrature (`2105.08833` Eq. 23).

    Evaluates the Gaussian convolution with zero-point electromagnetic
    fluctuations of variance $\sigma^2 = \xi^2 = \sum_n \xi_n^2$:

    $$
    V_{\mathrm{eff}}(Q) = \langle 0 | V(Q + \hat{\Xi}) | 0 \rangle
      = \int_{-\infty}^{\infty} \frac{dz}{\sqrt{2\pi}} e^{-z^2 / 2}
        V(Q + \sigma z)
      = \sum_{j=1}^{n_{\mathrm{quad}}} w_j^{\mathrm{GH}} V\!\left(Q + \sqrt{2 \sigma^2}\, u_j^{\mathrm{GH}}\right),
    $$

    reusing `gaussianx.quadrature.QuadratureGrid.gauss_hermite(n_quad, normalized=True)`.
    Exact to machine precision for all polynomials of degree $\le 2 n_{\mathrm{quad}} - 1$.
    """
    gh = quadrature.QuadratureGrid.gauss_hermite(int(n_quad), normalized=True)
    x_arr = jnp.asarray(x)
    var = jnp.asarray(sigma_sq, dtype=x_arr.dtype)
    nodes = jnp.asarray(gh.nodes, dtype=x_arr.dtype)
    weights = jnp.asarray(gh.weights, dtype=x_arr.dtype)

    pos = var > 0.0
    safe_var = jnp.where(pos, var, jnp.ones_like(var))
    scale = jnp.where(pos, jnp.sqrt(2.0 * safe_var), jnp.zeros_like(var))
    shifted = x_arr[..., None] + scale * nodes
    return jnp.sum(V_fn(shifted) * weights, axis=-1)


def double_well_effective_barrier(
    v: float | Array,
    d: float | Array,
    xi_sq: float | Array,
) -> tuple[Array, Array]:
    r"""Vacuum-renormalized double-well barrier $v_{\mathrm{eff}}$ and minimum $d_{\mathrm{eff}}$ (`2105.08833` Eq. 52).

    For $V(Q) = v (1 - Q^2 / d^2)^2$ dressed by vacuum fluctuations of variance
    $\xi^2 = \sum_n \xi_n^2$:

    $$
    v_{\mathrm{eff}} = \begin{cases}
      v \left(1 - \frac{3 \xi^2}{d^2}\right)^2, & \xi \le d / \sqrt{3}, \\
      0, & \xi > d / \sqrt{3},
    \end{cases}
    \qquad
    d_{\mathrm{eff}} = d \left(\frac{v_{\mathrm{eff}}}{v}\right)^{1/4}.
    $$
    """
    v_a = jnp.asarray(v)
    d_a = jnp.asarray(d)
    xi2 = jnp.asarray(xi_sq)
    factor = jnp.maximum(1.0 - 3.0 * xi2 / (d_a * d_a), 0.0)
    v_eff = v_a * factor * factor
    d_eff = d_a * jnp.sqrt(factor)
    return v_eff, d_eff


def _potential_coeffs(params: WaveguideQEDParams) -> tuple[Array, Array, Array]:
    r"""Return `(c0, c2, c4)` for $V(Q) = c_0 + c_2 Q^2 + c_4 Q^4$."""
    if params.potential_kind == "double_well":
        v, d = params.v, params.d
        return v, -2.0 * v / (d * d), v / (d**4)
    if params.potential_kind == "harmonic":
        w0 = params.v
        return jnp.zeros_like(w0), 0.5 * params.mass * w0 * w0, jnp.zeros_like(w0)
    raise ValueError(
        f"Unknown potential_kind {params.potential_kind!r}; expected 'double_well' or 'harmonic'."
    )


def _quartic_veff_derivatives(
    x: Array,
    c0: Array,
    c2: Array,
    c4: Array,
    xi_sq: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Exact derivatives $V_{\mathrm{eff}}^{(l)}(Q)$ ($l = 0, \dots, 4$) for $V(Q) = c_0 + c_2 Q^2 + c_4 Q^4$."""
    c0_eff = c0 + c2 * xi_sq + 3.0 * c4 * xi_sq * xi_sq
    c2_eff = c2 + 6.0 * c4 * xi_sq
    x2 = x * x
    v0 = c0_eff + c2_eff * x2 + c4 * x2 * x2
    v1 = 2.0 * c2_eff * x + 4.0 * c4 * x2 * x
    v2 = 2.0 * c2_eff + 12.0 * c4 * x2
    v3 = 24.0 * c4 * x
    v4 = jnp.full_like(x, 24.0 * c4)
    return v0, v1, v2, v3, v4


# ---------------------------------------------------------------------------
# Waveguide bath builders & exact Bogoliubov-AD diagonalization
# ---------------------------------------------------------------------------


def waveguide_qed_bath(
    n_modes: int,
    *,
    g: float | Array = 1.0,
    omega_c: float | Array = 1.0,
    bandwidth: float | Array = 0.1,
    mass: float | Array = 1.0,
    v: float | Array = 0.5,
    d: float | Array = 0.87,
    bath_kind: str = "cavity_array",
    potential_kind: str = "double_well",
    alpha: float | Array | None = None,
    omega_uv: float | Array | None = None,
    s_ohmic: float = 1.0,
    omega_min: float = 0.0,
) -> WaveguideQEDParams:
    r"""Construct a multimode 1D photonic waveguide bath (`2105.08833` Sec. IV & App. B).

    Supports:

    - `bath_kind="cavity_array"`: Even-parity folded 1D coupled-cavity array of
      $L = 2 M - 1$ cavities (`n_modes` $= M = (L + 1) / 2$), nearest-neighbor
      hopping $J =$ `bandwidth`, bare dispersion $\omega_k = \omega_c - J \cos k$,
      and local emitter coupling $g_p = g \sqrt{\omega_p / \omega_c}\, M_{0p}$
      (Eqs. 41–45, App. B).
    - `bath_kind="continuum"`: Discretized 1D photonic continuum of `n_modes`
      modes on $[\omega_{\min}, \Omega_{\mathrm{UV}}]$ built with
      `gaussianx.quadrature.QuadratureGrid.gauss_legendre`.

    Parameters
    ----------
    n_modes : int
        Number of coupled bath modes $M$ (for `"cavity_array"`, even modes
        $M_e = (L + 1) / 2$).
    g : float or Array, optional
        Characteristic light–matter coupling strength $g = \sqrt{\sum_k g_k^2}$.
    omega_c : float or Array, optional
        Resonator center frequency $\omega_c$ (default `1.0`).
    bandwidth : float or Array, optional
        Cavity-array hopping $J$ (or UV cutoff for `"continuum"` if `omega_uv=None`).
    mass : float or Array, optional
        Bare emitter mass $m$ (default `1.0`).
    v, d : float or Array, optional
        Double-well parameters $V(Q) = v (1 - Q^2 / d^2)^2$ (or `v` $=\omega_0$
        when `potential_kind="harmonic"`).
    bath_kind : {"cavity_array", "continuum"}, optional
        Bath model (default `"cavity_array"`).
    potential_kind : {"double_well", "harmonic"}, optional
        Emitter potential kind (default `"double_well"`).
    alpha : float, Array, or None, optional
        Dimensionless fine-structure / Ohmic coupling strength $\alpha$ for
        `bath_kind="continuum"` (overrides `g` when provided).
    omega_uv : float, Array, or None, optional
        UV cutoff $\Omega_{\mathrm{UV}}$ for `bath_kind="continuum"`.
    s_ohmic : float, optional
        Spectral exponent $s$ for `bath_kind="continuum"` (default `1.0`).
    omega_min : float, optional
        IR frequency cutoff for `bath_kind="continuum"` (default `0.0`).
    """
    M = int(n_modes)
    if M < 1:
        raise ValueError(f"n_modes must be >= 1, got {n_modes}.")
    g_a = jnp.asarray(g)
    wc = jnp.asarray(omega_c, dtype=g_a.dtype)
    J = jnp.asarray(bandwidth, dtype=g_a.dtype)
    m = jnp.asarray(mass, dtype=g_a.dtype)
    v_a = jnp.asarray(v, dtype=g_a.dtype)
    d_a = jnp.asarray(d, dtype=g_a.dtype)

    if bath_kind == "cavity_array":
        if M == 1:
            omega_k = jnp.array([wc])
            M_mat = jnp.ones((1, 1), dtype=g_a.dtype)
            w0 = jnp.ones((1,), dtype=g_a.dtype)
        else:
            h = jnp.diag(jnp.full((M,), wc))
            h = h.at[0, 1].set(-J / math.sqrt(2.0)).at[1, 0].set(-J / math.sqrt(2.0))
            if M > 2:
                idx = jnp.arange(1, M - 1)
                h = h.at[idx, idx + 1].set(-0.5 * J).at[idx + 1, idx].set(-0.5 * J)
            omega_k, M_mat = jnp.linalg.eigh(h)
            w0 = M_mat[0, :]
        g_k = g_a * jnp.sqrt(omega_k / wc) * w0
        return WaveguideQEDParams(
            omega_k=omega_k,
            g_k=g_k,
            g=g_a,
            omega_c=wc,
            mass=m,
            v=v_a,
            d=d_a,
            mode_weights=w0,
            mode_transform=M_mat,
            bandwidth=J,
            bath_kind="cavity_array",
            potential_kind=str(potential_kind),
        )

    if bath_kind == "continuum":
        uv = float(omega_uv) if omega_uv is not None else float(J)
        lo = float(omega_min)
        grid = quadrature.QuadratureGrid.gauss_legendre(M, lo, uv)
        omega_k = jnp.asarray(grid.nodes, dtype=g_a.dtype)
        weights = jnp.asarray(grid.weights, dtype=g_a.dtype)
        if alpha is not None:
            alpha_a = jnp.asarray(alpha, dtype=g_a.dtype)
            g_k_sq = (
                alpha_a
                * (omega_k ** float(s_ohmic))
                * (uv ** (1.0 - float(s_ohmic)))
                * weights
                * wc
            )
            g_k = jnp.sqrt(jnp.maximum(g_k_sq, 0.0))
            g_eff = jnp.sqrt(jnp.sum(g_k * g_k))
        else:
            w_norm = (omega_k ** float(s_ohmic)) * weights
            w_norm = w_norm / jnp.sum(w_norm)
            g_k = g_a * jnp.sqrt(w_norm)
            g_eff = g_a
        w0 = g_k / jnp.where(g_eff > 0.0, g_eff, 1.0)
        M_mat = jnp.eye(M, dtype=g_a.dtype)
        return WaveguideQEDParams(
            omega_k=omega_k,
            g_k=g_k,
            g=g_eff,
            omega_c=wc,
            mass=m,
            v=v_a,
            d=d_a,
            mode_weights=w0,
            mode_transform=M_mat,
            bandwidth=jnp.asarray(uv, dtype=g_a.dtype),
            bath_kind="continuum",
            potential_kind=str(potential_kind),
        )

    raise ValueError(
        f"Unknown bath_kind {bath_kind!r}; expected 'cavity_array' or 'continuum'."
    )


def waveguide_ad_diagonalize(params: WaveguideQEDParams) -> dict[str, Array]:
    r"""Exact multimode Bogoliubov + AD transformation (`2105.08833` Eqs. 4–16, App. A).

    Diagonalizes the diamagnetic quadratic photon matrix

    $$
    K_{kk'} = \delta_{kk'} \omega_k^2 + 2 g_k g_{k'}
      = \sum_n O_{kn} \Omega_n^2 O_{k'n},
    $$

    sorted so that $n = 0$ is the highest-frequency localized dominant mode
    $\Omega_0 \simeq \sqrt{\omega_c^2 + 2 g^2}$. Returns $\Omega_n$, $O_{kn}$,
    $\zeta_n$, $\xi_n = \zeta_n / \Omega_n$, $\Theta = \sum_k (g_k / \omega_k)^2$,
    $m_{\mathrm{eff}} = m (1 + 2 \Theta)$, and $\delta E_{\mathrm{ZP}} = \frac{1}{2}\sum_n (\Omega_n - \omega_n)$.
    """
    wk = params.omega_k
    gk = params.g_k
    m = params.mass
    K_mat = jnp.diag(wk * wk) + 2.0 * jnp.outer(gk, gk)
    Om2, O_raw = jnp.linalg.eigh(0.5 * (K_mat + K_mat.T))
    order = jnp.argsort(Om2)[::-1]
    Om = jnp.sqrt(jnp.maximum(Om2[order], 1e-30))
    O_mat = O_raw[:, order]
    c_n = O_mat.T @ gk
    signs = jnp.where(c_n < 0.0, -1.0, 1.0)
    O_mat = O_mat * signs[None, :]
    c_n = c_n * signs

    zeta_n = c_n / jnp.sqrt(m * Om)
    xi_n = zeta_n / Om
    Theta = jnp.sum((gk / wk) ** 2)
    m_eff = m * (1.0 + 2.0 * Theta)
    zp_shift = 0.5 * jnp.sum(Om - wk)
    return {
        "omega_dressed": Om,
        "orthogonal_O": O_mat,
        "c_n": c_n,
        "zeta_n": zeta_n,
        "xi_n": xi_n,
        "xi_sq": jnp.sum(xi_n * xi_n),
        "Theta": Theta,
        "m_eff": m_eff,
        "zero_point_shift": zp_shift,
    }


# ---------------------------------------------------------------------------
# Few-photon AD Hamiltonian & exact Coulomb-gauge photon observables
# ---------------------------------------------------------------------------


def _lowering_tables(bf: fock.BosonFock) -> tuple[Array, Array]:
    r"""Dense `(M, n_low)` tables of $\hat{b}_m$ on a graded total-cutoff space.

    States with fewer than `cutoff` photons are the first `n_low` basis states,
    and $(\hat{b}_m \psi)_j = \mathrm{val}_{mj}\, \psi_{\mathrm{dst}_{mj}}$ for $j < n_{\mathrm{low}}$.
    Gathers through these tables replace the sparse matrices of each mode.
    """
    tables = bf.raise_tables
    return (
        jnp.stack([dst for _, dst, _ in tables]),
        jnp.stack([val for _, _, val in tables]),
    )


def _few_photon_ad_matvec(
    e_m: Array,
    U_m: Array,
    xs: Array,
    params: WaveguideQEDParams,
    Om: Array,
    xi_n: Array,
    bf: fock.BosonFock,
) -> Callable[[Array], Array]:
    r"""Matrix-free even-parity action of the few-photon AD Hamiltonian on `(alpha, n_ph)` states.

    Applies the operator of `_build_few_photon_ad_hamiltonian(..., parity_sector="even")`
    without forming it. With $B = -\sum_n \xi_n \tilde{b}_n$,

    $$
    \sum_{l=1}^{4} \frac{V^{(l)}}{l!} :\!\hat{\Xi}^l\!:
      = \sum_{k=0}^{4} (B^\dagger)^k \sum_{j} \frac{V^{(k+j)}}{k!\, j!} B^j ,
    $$

    which costs four collective lowerings and four raisings per application. Each
    lowering shrinks the support to states with one photon fewer, so only the first
    lowering and the last raising touch arrays of the size of the full state.
    """
    dst, val = _lowering_tables(bf)
    coef = -xi_n[:, None] * val
    c0, c2, c4 = _potential_coeffs(params)
    derivs = _quartic_veff_derivatives(xs, c0, c2, c4, jnp.sum(xi_n * xi_n))[1:]
    V = [U_m.T @ (v[:, None] * U_m) for v in derivs]
    h_ph = bf.occupations @ Om
    n_tot = np.array([len(t) for t in bf.basis_tuples])
    even = jnp.asarray((np.arange(e_m.shape[0])[:, None] + n_tot[None, :]) % 2 == 0)

    # widths[j]: number of basis states with at most N_c - j photons. A state lowered j times,
    # or one that will still be raised j times, lives on the first widths[j] states.
    widths = [int((n_tot <= n_tot.max() - j).sum()) for j in range(5)]

    # One gather or scatter over all modes at once: a scan over modes launches
    # one small kernel per mode and is slower on both CPU and GPU.
    def lower(psi: Array, width: int) -> Array:
        return jnp.einsum("mj,amj->aj", coef[:, :width], psi[:, dst[:, :width]])

    def raise_(psi: Array, width: int) -> Array:
        w_in = psi.shape[1]
        updates = coef[None, :, :w_in] * psi[:, None, :]
        return (
            jnp.zeros((psi.shape[0], width), psi.dtype)
            .at[:, dst[:, :w_in].reshape(-1)]
            .add(updates.reshape(psi.shape[0], -1))
        )

    def matvec(psi: Array) -> Array:
        lowered = [psi]
        for j in range(1, 5):
            lowered.append(lower(lowered[-1], widths[j]))
        acc = None
        for k in range(4, -1, -1):
            w = widths[k]
            term = jnp.zeros((psi.shape[0], w), psi.dtype)
            for j in range(5 - k):
                if k + j == 0:
                    continue
                part = (V[k + j - 1] @ lowered[j][:, :w]) / (math.factorial(k) * math.factorial(j))
                term = term.at[:, : part.shape[1]].add(part)
            acc = term if acc is None else term + raise_(acc, w)
        out = e_m[:, None] * psi + psi * h_ph[None, :] + acc
        return jnp.where(even, out, 0.0)

    return matvec


def _build_few_photon_ad_hamiltonian(
    e_m: Array,
    U_m: Array,
    xs: Array,
    params: WaveguideQEDParams,
    Om: Array,
    xi_n: Array,
    n_photon_cutoff: int,
    parity_sector: str | None = None,
) -> tuple[Array, fock.BosonFock, Array]:
    r"""Build real-symmetric Wick normal-ordered few-photon AD Hamiltonian on $\mathcal{H}_{N_c}$.

    Uses the canonical phase rotation $\hat{b}_n = -i \tilde{b}_n$ (leaving
    $\hat{b}_n^\dagger \hat{b}_n$ invariant) so $B = -\sum_n \xi_n \tilde{b}_n$
    and all Wick normal-ordered powers $:\!\hat{\Xi}^l\!:$ are real symmetric.
    Static Sturm–Liouville matter parities (`0, 2, ...` even; `1, 3, ...` odd)
    and static `BosonFock.basis_tuples` parities make this fully `jit`-pure.
    """
    M_e = int(Om.shape[0])
    ac = int(e_m.shape[0])
    bf = fock.BosonFock(M_e, int(n_photon_cutoff), total_cutoff=True)
    n_ph = bf.dim
    occ = bf.occupations

    Bd = jnp.zeros((n_ph, n_ph), dtype=jnp.float64)
    for n_idx, (src, dst, val) in enumerate(bf.raise_tables):
        if src.size > 0:
            Bd = Bd.at[dst, src].add((-xi_n[n_idx]) * val)
    B = Bd.T

    B2 = B @ B
    Bd2 = Bd @ Bd
    B3 = B2 @ B
    Bd3 = Bd2 @ Bd
    B4 = B3 @ B
    Bd4 = Bd3 @ Bd
    W1 = Bd + B
    W2 = Bd2 + 2.0 * (Bd @ B) + B2
    W3 = Bd3 + 3.0 * (Bd2 @ B) + 3.0 * (Bd @ B2) + B3
    W4 = Bd4 + 4.0 * (Bd3 @ B) + 6.0 * (Bd2 @ B2) + 4.0 * (Bd @ B3) + B4

    c0, c2, c4 = _potential_coeffs(params)
    xi_sq = jnp.sum(xi_n * xi_n)
    _, v1, v2, v3, v4 = _quartic_veff_derivatives(xs, c0, c2, c4, xi_sq)
    V1 = U_m.T @ (v1[:, None] * U_m)
    V2 = U_m.T @ (v2[:, None] * U_m)
    V3 = U_m.T @ (v3[:, None] * U_m)
    V4 = U_m.T @ (v4[:, None] * U_m)

    H_ph_diag = occ @ Om

    if parity_sector is None:
        I_m = jnp.eye(ac, dtype=jnp.float64)
        I_p = jnp.eye(n_ph, dtype=jnp.float64)
        H = (
            jnp.kron(jnp.diag(e_m), I_p)
            + jnp.kron(I_m, jnp.diag(H_ph_diag))
            + jnp.kron(V1, W1)
            + 0.5 * jnp.kron(V2, W2)
            + (1.0 / 6.0) * jnp.kron(V3, W3)
            + (1.0 / 24.0) * jnp.kron(V4, W4)
        )
        sel_idx = jnp.arange(ac * n_ph, dtype=jnp.int32)
        return 0.5 * (H + H.T), bf, sel_idx

    if parity_sector not in ("even", "odd"):
        raise ValueError(
            f"parity_sector must be None, 'even', or 'odd'; got {parity_sector!r}."
        )
    target = 1 if parity_sector == "even" else -1
    ph_tot_np = np.array([len(t) for t in bf.basis_tuples], dtype=np.int32)
    m_idx_even = np.arange(0, ac, 2, dtype=np.int32)
    m_idx_odd = np.arange(1, ac, 2, dtype=np.int32)
    p_idx_even = np.where((ph_tot_np % 2) == 0)[0]
    p_idx_odd = np.where((ph_tot_np % 2) == 1)[0]

    if target == 1:
        mA, pA = m_idx_even, p_idx_even
        mB, pB = m_idx_odd, p_idx_odd
    else:
        mA, pA = m_idx_even, p_idx_odd
        mB, pB = m_idx_odd, p_idx_even

    def _sub(mat: Array, r_idx: np.ndarray, c_idx: np.ndarray) -> Array:
        return mat[jnp.asarray(r_idx)[:, None], jnp.asarray(c_idx)[None, :]]

    def _diag_block(m_i: np.ndarray, p_i: np.ndarray) -> Array:
        nm_b, np_b = len(m_i), len(p_i)
        if nm_b == 0 or np_b == 0:
            return jnp.zeros((nm_b * np_b, nm_b * np_b), dtype=jnp.float64)
        I_mb = jnp.eye(nm_b, dtype=jnp.float64)
        I_pb = jnp.eye(np_b, dtype=jnp.float64)
        return (
            jnp.kron(jnp.diag(e_m[jnp.asarray(m_i)]), I_pb)
            + jnp.kron(I_mb, jnp.diag(H_ph_diag[jnp.asarray(p_i)]))
            + 0.5 * jnp.kron(_sub(V2, m_i, m_i), _sub(W2, p_i, p_i))
            + (1.0 / 24.0) * jnp.kron(_sub(V4, m_i, m_i), _sub(W4, p_i, p_i))
        )

    def _off_block(m1: np.ndarray, p1: np.ndarray, m2: np.ndarray, p2: np.ndarray) -> Array:
        if len(m1) == 0 or len(p1) == 0 or len(m2) == 0 or len(p2) == 0:
            return jnp.zeros((len(m1) * len(p1), len(m2) * len(p2)), dtype=jnp.float64)
        return (
            jnp.kron(_sub(V1, m1, m2), _sub(W1, p1, p2))
            + (1.0 / 6.0) * jnp.kron(_sub(V3, m1, m2), _sub(W3, p1, p2))
        )

    H_AA = _diag_block(mA, pA)
    H_BB = _diag_block(mB, pB)
    H_AB = _off_block(mA, pA, mB, pB)
    H_sub = jnp.block([[H_AA, H_AB], [H_AB.T, H_BB]])

    idx_A = (mA[:, None] * n_ph + pA[None, :]).reshape(-1)
    idx_B = (mB[:, None] * n_ph + pB[None, :]).reshape(-1)
    sel_idx = jnp.asarray(np.concatenate([idx_A, idx_B]), dtype=jnp.int32)
    return 0.5 * (H_sub + H_sub.T), bf, sel_idx


def _coulomb_photon_observables_from_ad(
    psi_full_mat: Array,
    params: WaveguideQEDParams,
    Om: Array,
    O_mat: Array,
    xi_n: Array,
    U_m: Array,
    p_op: Array,
    p2_op: Array,
    bf: fock.BosonFock | None,
) -> tuple[Array, Array, Array, Array]:
    r"""Compute exact AD and Coulomb-gauge mode-resolved & total photon numbers from $|\Psi_U\rangle$."""
    wk = params.omega_k
    M_e = int(wk.shape[0])
    ratio = jnp.sqrt(Om[None, :] / wk[:, None])
    ch = 0.5 * (ratio + 1.0 / ratio)
    sh = 0.5 * (ratio - 1.0 / ratio)
    C_pn = O_mat * ch
    S_pn = O_mat * sh
    d_p = (C_pn - S_pn) @ xi_n

    p_im_m = U_m.T @ (jnp.imag(p_op) @ U_m)
    p2_m = U_m.T @ (p2_op @ U_m)

    if bf is None or psi_full_mat.shape[1] == 1:
        psi0_m = psi_full_mat[:, 0]
        p2_exp = jnp.real(jnp.vdot(psi0_m, p2_m @ psi0_m))
        occ_ad = jnp.zeros((M_e,), dtype=Om.dtype)
        occ_coul = jnp.sum(S_pn * S_pn, axis=1) + (d_p * d_p) * p2_exp
        return jnp.asarray(0.0, dtype=Om.dtype), jnp.sum(occ_coul), occ_ad, occ_coul

    ac, n_ph = psi_full_mat.shape
    raise_tables = bf.raise_tables
    b_psi_list = []
    bd_psi_list = []
    for src, dst, val in raise_tables:
        b_out = jnp.zeros((ac, n_ph), dtype=psi_full_mat.dtype)
        bd_out = jnp.zeros((ac, n_ph), dtype=psi_full_mat.dtype)
        if src.size > 0:
            b_out = b_out.at[:, src].add(psi_full_mat[:, dst] * val[None, :])
            bd_out = bd_out.at[:, dst].add(psi_full_mat[:, src] * val[None, :])
        b_psi_list.append(b_out)
        bd_psi_list.append(bd_out)
    b_psi = jnp.stack(b_psi_list, axis=0)
    bd_psi = jnp.stack(bd_psi_list, axis=0)

    G_nm = jnp.einsum("nai,mai->nm", b_psi.conj(), b_psi)
    occ_ad = jnp.real(jnp.diag(G_nm))
    n_ad = jnp.sum(occ_ad)

    # Under b_n = -i b_tilde_n: <b_m b_n> = -<b_tilde_m b_tilde_n> = -F_tilde_nm
    F_tilde_nm = jnp.einsum("mai,nai->nm", bd_psi.conj(), b_psi)
    Pb_n = jnp.einsum("ai,ab,nbi->n", psi_full_mat.conj(), p_im_m, b_psi)
    p2_exp = jnp.real(jnp.einsum("ai,ab,bi->", psi_full_mat.conj(), p2_m, psi_full_mat))

    term_vac = jnp.sum(S_pn * S_pn, axis=1)
    term_G = jnp.real(
        jnp.einsum("pn,nm,pm->p", C_pn, G_nm, C_pn)
        + jnp.einsum("pn,nm,pm->p", S_pn, G_nm.T, S_pn)
    )
    term_F = 2.0 * jnp.real(jnp.einsum("pn,pm,nm->p", C_pn, S_pn, F_tilde_nm))
    term_Pb = 2.0 * d_p * jnp.real((C_pn - S_pn) @ Pb_n)
    term_P2 = (d_p * d_p) * p2_exp
    occ_coul = term_vac + term_G + term_F + term_Pb + term_P2
    return n_ad, jnp.sum(occ_coul), occ_ad, occ_coul


def solve_waveguide_qed_ground(
    params: WaveguideQEDParams,
    *,
    n_photon_cutoff: int = 2,
    alpha_cutoff: int = 10,
    n_grid: int = 121,
    x_max: float = 3.5,
    n_eig: int = 10,
    parity_sector: str | None = None,
    optimize_polaron: bool = False,
    use_veff_derivative: bool = True,
    include_zp_shift: bool = False,
) -> WaveguideQEDState:
    r"""Solve multimode waveguide QED ground and low-lying states in the AD frame (`2105.08833`).

    Performs the exact diamagnetic Bogoliubov and AD transformation
    (`waveguide_ad_diagonalize`), solves the vacuum-dressed matter Hamiltonian
    $\hat{H}_{\mathrm{matter}} = \hat{P}^2 / (2 m_{\mathrm{eff}}) + V_{\mathrm{eff}}(\hat{Q})$,
    and when `n_photon_cutoff >= 1` diagonalizes the exact Wick normal-ordered
    few-photon AD Hamiltonian on `BosonFock(M, n_photon_cutoff, total_cutoff=True)`.

    When `n_photon_cutoff == 0` and `optimize_polaron=True`, variationally
    optimizes the multimode polaron dressing vector $\xi_n$ via
    `gaussianx.minimizers.lbfgs`.
    """
    ad = waveguide_ad_diagonalize(params)
    Om = ad["omega_dressed"]
    O_mat = ad["orthogonal_O"]
    zeta_n = ad["zeta_n"]
    xi_n = ad["xi_n"]
    m_eff = ad["m_eff"]
    zp = ad["zero_point_shift"] if include_zp_shift else jnp.zeros_like(m_eff)

    xs, p_op, p2_op = sinc_dvr_grid(int(n_grid), float(x_max))
    c0, c2, c4 = _potential_coeffs(params)

    if optimize_polaron and int(n_photon_cutoff) == 0:
        def _polaron_energy(xi_vec: Array) -> Array:
            inv_2m = (
                0.5 / params.mass
                - 2.0 * jnp.sum(zeta_n * xi_vec)
                + jnp.sum(Om * xi_vec * xi_vec)
            )
            m_var = 0.5 / jnp.maximum(inv_2m, 1e-12)
            v0_x, _, _, _, _ = _quartic_veff_derivatives(
                xs, c0, c2, c4, jnp.sum(xi_vec * xi_vec)
            )
            ev_x, _, _ = _solve_symmetric_matter_1d(p2_op, v0_x, m_var, 1)
            return ev_x[0] + zp

        sol = minimizers.lbfgs(_polaron_energy, xi_n, gtol=1e-11, max_steps=100)
        xi_n = sol.x
        inv_2m_opt = (
            0.5 / params.mass
            - 2.0 * jnp.sum(zeta_n * xi_n)
            + jnp.sum(Om * xi_n * xi_n)
        )
        m_eff = 0.5 / inv_2m_opt

    xi_sq = jnp.sum(xi_n * xi_n)
    if params.potential_kind == "double_well":
        v_eff, d_eff = double_well_effective_barrier(params.v, params.d, xi_sq)
    else:
        v_eff = jnp.zeros_like(xi_sq)
        d_eff = jnp.zeros_like(xi_sq)
    v0, v1_eff, _, _, _ = _quartic_veff_derivatives(xs, c0, c2, c4, xi_sq)
    v1_bare = 2.0 * c2 * xs + 4.0 * c4 * (xs**3)

    e_m, U_m, par_m = _solve_symmetric_matter_1d(p2_op, v0, m_eff, int(alpha_cutoff))
    ac = int(e_m.shape[0])
    delta_g = e_m[1] - e_m[0] if ac >= 2 else jnp.zeros_like(e_m[0])

    if ac >= 2:
        d_veff_12 = jnp.abs(jnp.dot(U_m[:, 0], v1_eff * U_m[:, 1]))
        d_vbare_12 = jnp.abs(jnp.dot(U_m[:, 0], v1_bare * U_m[:, 1]))
    else:
        d_veff_12 = jnp.zeros_like(delta_g)
        d_vbare_12 = jnp.zeros_like(delta_g)

    g_tilde_veff = xi_n * d_veff_12
    g_tilde_bare = xi_n * d_vbare_12
    g_tilde_primary = g_tilde_veff if use_veff_derivative else g_tilde_bare

    if int(n_photon_cutoff) == 0:
        if parity_sector == "odd":
            sel_m = jnp.arange(1, ac, 2, dtype=jnp.int32)
            state_idx = 1 if ac >= 2 else 0
        elif parity_sector == "even":
            sel_m = jnp.arange(0, ac, 2, dtype=jnp.int32)
            state_idx = 0
        else:
            sel_m = jnp.arange(ac, dtype=jnp.int32)
            state_idx = 0
        k = min(int(n_eig), int(sel_m.shape[0]))
        psi0_mat = jnp.zeros((ac, 1), dtype=jnp.float64).at[state_idx, 0].set(1.0)
        n_ad, n_coul, occ_ad, occ_coul = _coulomb_photon_observables_from_ad(
            psi0_mat, params, Om, O_mat, xi_n, U_m, p_op, p2_op, None
        )
        return WaveguideQEDState(
            params=params,
            omega_dressed=Om,
            orthogonal_O=O_mat,
            zeta_n=zeta_n,
            xi_n=xi_n,
            xi_sq=xi_sq,
            m_eff=m_eff,
            v_eff=v_eff,
            d_eff=d_eff,
            matter_energies=e_m,
            matter_states=U_m,
            matter_parities=par_m,
            x_grid=xs,
            delta_g=delta_g,
            g_tilde_n=g_tilde_primary,
            g_tilde_n_bare_dv=g_tilde_bare,
            ed_energies=e_m[sel_m[:k]] + zp,
            ed_eigenvectors=jnp.eye(ac, dtype=jnp.float64)[:, sel_m[:k]],
            ground_state=psi0_mat[:, 0],
            photon_number_ad=n_ad,
            photon_number_coulomb=n_coul,
            mode_occupations_ad=occ_ad,
            mode_occupations_coulomb=occ_coul,
            zero_point_shift=zp,
            n_photon_cutoff=0,
            alpha_cutoff=ac,
            parity_sector=parity_sector,
        )

    H_ed, bf, sel_idx = _build_few_photon_ad_hamiltonian(
        e_m, U_m, xs, params, Om, xi_n, int(n_photon_cutoff), parity_sector=parity_sector
    )
    evals_all, evecs_all = fock.eigh(H_ed)
    k = min(int(n_eig), int(evals_all.shape[0]))
    gs_sub = evecs_all[:, 0]

    n_ph = bf.dim
    if parity_sector is None:
        psi0_full_mat = gs_sub.reshape(ac, n_ph)
    else:
        psi0_full = jnp.zeros((ac * n_ph,), dtype=gs_sub.dtype).at[sel_idx].set(gs_sub)
        psi0_full_mat = psi0_full.reshape(ac, n_ph)

    n_ad, n_coul, occ_ad, occ_coul = _coulomb_photon_observables_from_ad(
        psi0_full_mat, params, Om, O_mat, xi_n, U_m, p_op, p2_op, bf
    )

    return WaveguideQEDState(
        params=params,
        omega_dressed=Om,
        orthogonal_O=O_mat,
        zeta_n=zeta_n,
        xi_n=xi_n,
        xi_sq=xi_sq,
        m_eff=m_eff,
        v_eff=v_eff,
        d_eff=d_eff,
        matter_energies=e_m,
        matter_states=U_m,
        matter_parities=par_m,
        x_grid=xs,
        delta_g=delta_g,
        g_tilde_n=g_tilde_primary,
        g_tilde_n_bare_dv=g_tilde_bare,
        ed_energies=evals_all[:k] + zp,
        ed_eigenvectors=evecs_all[:, :k],
        ground_state=gs_sub,
        photon_number_ad=n_ad,
        photon_number_coulomb=n_coul,
        mode_occupations_ad=occ_ad,
        mode_occupations_coulomb=occ_coul,
        zero_point_shift=zp,
        n_photon_cutoff=int(n_photon_cutoff),
        alpha_cutoff=ac,
        parity_sector=parity_sector,
    )


def solve_waveguide_coulomb_reference(
    params: WaveguideQEDParams,
    *,
    n_photon_cutoff: int = 12,
    alpha_cutoff: int = 24,
    n_grid: int = 101,
    x_max: float = 4.0,
    n_eig: int = 4,
    frame: str = "coulomb",
) -> dict[str, Array]:
    r"""Small-mode exact Coulomb-gauge or PZW (dipole-gauge) reference solver for gauge-invariance checks.

    Solves the exact minimal-coupling Coulomb Hamiltonian (Eq. 1) or PZW dipole
    Hamiltonian (Eq. 40) on `BosonFock(M, n_photon_cutoff, total_cutoff=True)`
    for small mode counts ($M = 1, 2$), enabling machine-precision verification
    of $E_{\mathrm{Coulomb}} = E_{\mathrm{PZW}} = E_{\mathrm{AD}}$ and exact
    Coulomb-gauge photon counts.
    """
    frame_key = frame.lower()
    if frame_key == "pzw":
        frame_key = "dipole"
    if frame_key not in ("coulomb", "dipole"):
        raise ValueError(f"Unknown frame {frame!r}; expected 'coulomb', 'dipole', or 'pzw'.")

    xs, p_op, p2_op = sinc_dvr_grid(int(n_grid), float(x_max))
    c0, c2, c4 = _potential_coeffs(params)
    v_bare = c0 + c2 * (xs * xs) + c4 * (xs**4)
    g_tot_sq = jnp.sum(params.g_k * params.g_k)
    v_ref = v_bare + (params.mass * g_tot_sq * xs * xs if frame_key == "dipole" else 0.0)
    e_m, U_m, _ = _solve_symmetric_matter_1d(p2_op, v_ref, params.mass, int(alpha_cutoff))
    ac = int(e_m.shape[0])

    M = int(params.omega_k.shape[0])
    bf = fock.BosonFock(M, int(n_photon_cutoff), total_cutoff=True)
    n_ph = bf.dim
    occ = bf.occupations
    H_ph_diag = occ @ params.omega_k
    I_m = jnp.eye(ac, dtype=jnp.float64)
    I_p = jnp.eye(n_ph, dtype=jnp.float64)

    # Collective operators under canonical phase rotation a_k = -i a_tilde_k (real symmetric!)
    A_d = jnp.zeros((n_ph, n_ph), dtype=jnp.float64)
    E_d = jnp.zeros((n_ph, n_ph), dtype=jnp.float64)
    for k_idx, (src, dst, val) in enumerate(bf.raise_tables):
        if src.size > 0:
            coeff_a = params.g_k[k_idx] / jnp.sqrt(params.mass * params.omega_k[k_idx])
            coeff_e = params.g_k[k_idx] * jnp.sqrt(params.mass * params.omega_k[k_idx])
            A_d = A_d.at[dst, src].add(coeff_a * val)
            E_d = E_d.at[dst, src].add(coeff_e * val)
    A_a = A_d.T
    E_a = E_d.T

    if frame_key == "coulomb":
        # -q/m P A -> P_im (A_d - A_a) (real symmetric!)
        # q^2/(2m) A^2 = (m/2) (-(A_d - A_a)^2) -> normal-ordered: m/2 (-A_d^2 + 2 A_d A_a - A_a^2 + sum coeff_a^2)
        p_im_m = U_m.T @ (jnp.imag(p_op) @ U_m)
        sum_c2 = jnp.sum((params.g_k**2) / (params.mass * params.omega_k))
        A2_op = 0.5 * params.mass * (
            -(A_d @ A_d) + 2.0 * (A_d @ A_a) - (A_a @ A_a) + sum_c2 * I_p
        )
        H = (
            jnp.kron(jnp.diag(e_m), I_p)
            + jnp.kron(I_m, jnp.diag(H_ph_diag) + A2_op)
            + jnp.kron(p_im_m, A_d - A_a)
        )
    else:
        # PZW Eq. (40): H_PZW = P^2/(2m) + V(Q) + m g^2 Q^2 + Q E + sum w_k a_k^dag a_k
        # Under a_k = -i a_tilde_k: i(a_k^dag - a_k) = -(a_tilde_k^dag + a_tilde_k)
        x_m = U_m.T @ (xs[:, None] * U_m)
        H = (
            jnp.kron(jnp.diag(e_m), I_p)
            + jnp.kron(I_m, jnp.diag(H_ph_diag))
            - jnp.kron(x_m, E_d + E_a)
        )

    evals, evecs = fock.eigh(0.5 * (H + H.T))
    k = min(int(n_eig), int(evals.shape[0]))
    psi0_mat = evecs[:, 0].reshape(ac, n_ph)
    n_tot_ph = jnp.sum(occ, axis=-1)
    n_bare = jnp.sum((psi0_mat * psi0_mat) * n_tot_ph[None, :])
    return {
        "energies": evals[:k],
        "photon_number": n_bare,
    }


# ---------------------------------------------------------------------------
# Two-level effective models (Sec. IV.C, Fig. 5 / fig_rwa_rev.pdf)
# ---------------------------------------------------------------------------


def solve_waveguide_two_level_models(
    state: WaveguideQEDState,
    *,
    n_rabi_photons: int = 2,
    use_veff_derivative: bool = True,
) -> dict[str, Array]:
    r"""Effective two-level waveguide models in the AD and Coulomb frames (`2105.08833` Sec. IV.C, Fig. 5).

    Computes the lowest excitation energy $E_{\mathrm{ex}}$ for:

    1. **AD-frame Jaynes–Cummings (RWA)** (`Eqs. 53–56`): single-excitation
       eigenvalue of $\hat{H}_U^{\mathrm{JC}}$ satisfying
       $E_{\mathrm{ex}} - \Delta_g = \sum_n \tilde{g}_n^2 / (E_{\mathrm{ex}} - \Omega_n)$.
    2. **AD-frame multimode Quantum Rabi** (`Eq. 60`): exact diagonalization of
       $\hat{H}_U^{\mathrm{Rabi}} = \frac{\Delta_g}{2}\sigma^z
       + \sigma^x \sum_n \tilde{g}_n (\hat{b}_n^\dagger + \hat{b}_n)
       + \sum_n \Omega_n \hat{b}_n^\dagger \hat{b}_n$ on
       `BosonFock(M, n_rabi_photons, total_cutoff=True)`.
    3. **Coulomb-gauge Jaynes–Cummings (RWA)** (`Eqs. 57–59`): naive bare-emitter
       two-level projection using unrenormalized $\Delta_{g=0}$ and
       $\tilde{g}_k^{\mathrm{C}} = g x_{\omega_c} M_{0k} \langle \psi_1^0 | \partial_Q | \psi_2^0 \rangle$.
    """
    params = state.params
    Om = state.omega_dressed
    Delta_g = state.delta_g
    gn = state.g_tilde_n if use_veff_derivative else state.g_tilde_n_bare_dv
    M = int(Om.shape[0])

    # 1. AD-frame Jaynes-Cummings (Eq. 56)
    H_jc_ad = jnp.zeros((M + 1, M + 1), dtype=Om.dtype)
    H_jc_ad = H_jc_ad.at[0, 0].set(Delta_g)
    H_jc_ad = H_jc_ad.at[1:, 1:].set(jnp.diag(Om))
    H_jc_ad = H_jc_ad.at[0, 1:].set(gn).at[1:, 0].set(gn)
    E_jc_ad = jnp.linalg.eigvalsh(H_jc_ad)[0]

    # 2. AD-frame multimode Quantum Rabi (Eq. 60)
    bf = fock.BosonFock(M, int(n_rabi_photons), total_cutoff=True)
    n_ph = bf.dim
    occ = bf.occupations
    X_coll = jnp.zeros((n_ph, n_ph), dtype=Om.dtype)
    for n_idx, (src, dst, val) in enumerate(bf.raise_tables):
        if src.size > 0:
            X_coll = X_coll.at[dst, src].add(gn[n_idx] * val)
            X_coll = X_coll.at[src, dst].add(gn[n_idx] * val)
    H_ph_d = occ @ Om
    I_p = jnp.eye(n_ph, dtype=Om.dtype)
    H_rabi = jnp.block(
        [
            [-0.5 * Delta_g * I_p + jnp.diag(H_ph_d), X_coll],
            [X_coll, 0.5 * Delta_g * I_p + jnp.diag(H_ph_d)],
        ]
    )
    ev_rabi = jnp.linalg.eigvalsh(0.5 * (H_rabi + H_rabi.T))
    E_rabi_ad = ev_rabi[1] - ev_rabi[0]

    # 3. Bare Coulomb-gauge Jaynes-Cummings (Eqs. 57–59)
    xs = state.x_grid
    _, p_op, p2_op = sinc_dvr_grid(int(xs.shape[0]), jnp.max(jnp.abs(xs)))
    c0, c2, c4 = _potential_coeffs(params)
    v_bare = c0 + c2 * (xs * xs) + c4 * (xs**4)
    e_b, U_b, _ = _solve_symmetric_matter_1d(p2_op, v_bare, params.mass, 2)
    Delta_0 = e_b[1] - e_b[0]
    dq_12 = jnp.abs(jnp.vdot(U_b[:, 0], (1j * p_op) @ U_b[:, 1]))
    x_wc = 1.0 / jnp.sqrt(params.mass * params.omega_c)
    g_coul_k = params.g * x_wc * params.mode_weights * dq_12
    H_jc_c = jnp.zeros((M + 1, M + 1), dtype=Om.dtype)
    H_jc_c = H_jc_c.at[0, 0].set(Delta_0)
    H_jc_c = H_jc_c.at[1:, 1:].set(jnp.diag(params.omega_k))
    H_jc_c = H_jc_c.at[0, 1:].set(g_coul_k).at[1:, 0].set(g_coul_k)
    E_jc_coul = jnp.linalg.eigvalsh(H_jc_c)[0]

    return {
        "E_jc_ad": E_jc_ad,
        "E_rabi_ad": E_rabi_ad,
        "E_jc_coulomb": E_jc_coul,
        "Delta_g": Delta_g,
        "Delta_bare": Delta_0,
    }


# ---------------------------------------------------------------------------
# Nonperturbative single-photon scattering in the AD frame
# ---------------------------------------------------------------------------


def waveguide_single_photon_scattering(
    state: WaveguideQEDState,
    freqs: Array,
    *,
    include_diamagnetic_bg: bool = True,
    n_quad_pv: int = 128,
) -> dict[str, Array]:
    r"""Single-photon scattering off the AD-frame two-level rotating-wave model.

    This is an extension beyond `2105.08833`, which shows no scattering result.
    The emitter is truncated to its two lowest AD-frame levels and coupled to
    the dressed band in the rotating-wave approximation, so the result is not
    an exact solution of the full Hamiltonian.

    Computes the single-photon transmission $t(\omega)$, reflection $r(\omega)$,
    $T(\omega) = |t(\omega)|^2$, $R(\omega) = |r(\omega)|^2$, phase shift
    $\phi(\omega) = \arg t(\omega)$, effective nonperturbative decay rate
    $\Gamma_{\mathrm{AD}}(\omega)$, Lamb shift $\Delta_{\mathrm{LS}}(\omega)$,
    diamagnetic background phase $\delta_{\mathrm{dia}}(\omega)$, and bare
    Coulomb-gauge RWA / Wigner–Weisskopf comparison for an emitter locally
    coupled to a 1D coupled-cavity waveguide ($\omega_k = \omega_c - J \cos k$).

    The even-channel $S$-matrix has unit modulus by construction, so
    $T(\omega) + R(\omega) = 1$ holds identically and is not an independent
    check. The expression reduces to Wigner–Weisskopf as $g \to 0$ and gives a
    red-shifted resonance whose width falls as $g^{-3/2}$ at large $g$.
    """
    params = state.params
    w = jnp.asarray(freqs)
    wc = params.omega_c
    J = params.bandwidth
    g = params.g
    m = params.mass

    vg = jnp.sqrt(jnp.maximum(J * J - (w - wc) ** 2, 1e-30))
    rho0 = 1.0 / (jnp.pi * vg)
    re_counter = 1.0 / jnp.sqrt(jnp.maximum((w + wc) ** 2 - J * J, 1e-30))
    D_plus = (0.5 * g * g / wc) * (-re_counter - 1j / vg)
    denom = 1.0 - 2.0 * D_plus
    denom_abs2 = jnp.real(denom * jnp.conj(denom))

    S_dia = jnp.conj(denom) / denom if include_diamagnetic_bg else jnp.ones_like(denom)
    delta_dia = 0.5 * jnp.angle(S_dia)

    xs = state.x_grid
    c0, c2, c4 = _potential_coeffs(params)
    _, v1_eff, _, _, _ = _quartic_veff_derivatives(xs, c0, c2, c4, state.xi_sq)
    d12_ad = jnp.abs(jnp.dot(state.matter_states[:, 0], v1_eff * state.matter_states[:, 1]))

    Gamma_ad = (2.0 * jnp.pi * (d12_ad**2) * (g**2) * rho0) / (
        m * wc * (w**2) * denom_abs2
    )

    g0_ad = state.xi_n[0] * d12_ad
    Om0 = state.omega_dressed[0]
    ls_bound = (g0_ad * g0_ad) / (w - Om0)

    gl = quadrature.QuadratureGrid.gauss_legendre(int(n_quad_pv), 0.0, math.pi)
    th = jnp.asarray(gl.nodes, dtype=w.dtype)
    w_th = jnp.asarray(gl.weights, dtype=w.dtype)
    wp = wc - J * jnp.cos(th)
    vg_p = J * jnp.sin(th)
    re_c_p = 1.0 / jnp.sqrt(jnp.maximum((wp + wc) ** 2 - J * J, 1e-30))
    D_p = (0.5 * g * g / wc) * (-re_c_p - 1j / vg_p)
    den_p2 = jnp.real((1.0 - 2.0 * D_p) * jnp.conj(1.0 - 2.0 * D_p))
    f_p = ((d12_ad**2) * (g**2)) / (m * wc * (wp**2) * den_p2)
    f_w = ((d12_ad**2) * (g**2)) / (m * wc * (w**2) * denom_abs2)
    diff_w = w[:, None] - wp[None, :]
    safe_dw = jnp.where(jnp.abs(diff_w) > 1e-12, diff_w, 1.0)
    integrand = jnp.where(
        jnp.abs(diff_w) > 1e-12, (f_p[None, :] - f_w[:, None]) / safe_dw, 0.0
    )
    ls_cont = jnp.sum(integrand * (w_th[None, :] / jnp.pi), axis=-1)
    Delta_ls = ls_bound + ls_cont

    Delta_g = state.delta_g
    num = (w - Delta_g - Delta_ls) - 0.5j * Gamma_ad
    den = (w - Delta_g - Delta_ls) + 0.5j * Gamma_ad
    S_e = S_dia * (num / den)
    t_ad = 0.5 * (1.0 + S_e)
    r_ad = 0.5 * (S_e - 1.0)
    T_ad = jnp.real(t_ad * jnp.conj(t_ad))
    R_ad = jnp.real(r_ad * jnp.conj(r_ad))
    phase_ad = jnp.angle(t_ad)

    # Bare Coulomb-gauge RWA / Wigner-Weisskopf comparison
    _, p_op, p2_op = sinc_dvr_grid(int(xs.shape[0]), jnp.max(jnp.abs(xs)))
    v_bare = c0 + c2 * (xs * xs) + c4 * (xs**4)
    e_b, U_b, _ = _solve_symmetric_matter_1d(p2_op, v_bare, m, 2)
    Delta_0 = e_b[1] - e_b[0]
    dq_12 = jnp.abs(jnp.vdot(U_b[:, 0], (1j * p_op) @ U_b[:, 1]))
    Gamma_ww = (2.0 * jnp.pi * (g**2) * (dq_12**2) * rho0) / (m * wc)
    S_rwa = ((w - Delta_0) - 0.5j * Gamma_ww) / ((w - Delta_0) + 0.5j * Gamma_ww)
    t_rwa = 0.5 * (1.0 + S_rwa)
    r_rwa = 0.5 * (S_rwa - 1.0)
    T_rwa = jnp.real(t_rwa * jnp.conj(t_rwa))
    R_rwa = jnp.real(r_rwa * jnp.conj(r_rwa))

    res_ad = Delta_g + jnp.interp(Delta_g, w, Delta_ls)
    return {
        "freqs": w,
        "t": t_ad,
        "r": r_ad,
        "T": T_ad,
        "R": R_ad,
        "phase": phase_ad,
        "Gamma_ad": Gamma_ad,
        "Delta_ls": Delta_ls,
        "delta_dia": delta_dia,
        "T_rwa": T_rwa,
        "R_rwa": R_rwa,
        "Gamma_ww": Gamma_ww,
        "resonance_ad": res_ad,
        "resonance_rwa": Delta_0,
    }


# ---------------------------------------------------------------------------
# Real-time quench dynamics (Sec. IV.D, Fig. 6 / fig_quench.pdf)
# ---------------------------------------------------------------------------


def evolve_waveguide_quench(
    params_initial: WaveguideQEDParams,
    params_final: WaveguideQEDParams,
    times: Array,
    *,
    n_photon_cutoff: int = 2,
    alpha_cutoff: int = 10,
    n_grid: int = 121,
    x_max: float = 4.5,
    integrator: str = "gl4",
    substeps: int = 4,
    krylov_dim: int = 16,
) -> dict[str, Array]:
    r"""Real-time waveguide QED quench dynamics $d_i \to d_f$ (`2105.08833` Sec. IV.D, Fig. 6).

    Prepares the exact AD-frame ground state $|\Psi(0)\rangle_U$ of
    `params_initial` in the $\mathbb{Z}_2$-even parity sector, rotates the
    emitter basis onto `params_final`, propagates $|\Psi(t)\rangle_U$ via
    `gaussianx.dynamics.gl4_step` (or `"rk4"` / `"exact"`), and transforms back
    to the Coulomb gauge to compute real-space photon occupancy
    $n_x(t) = \langle \hat{a}_x^\dagger \hat{a}_x \rangle_{\mathrm{C}}$ across
    all $L = 2 M_e - 1$ cavities and post-quench eigenstate weights $|c_i|$
    (Eqs. 61–63). `initial_norm` is the norm of the initial state after projection
    onto the retained final emitter levels; a value below one signals that
    `alpha_cutoff` is too small.

    `integrator="krylov"` never forms the Hamiltonian. It finds the initial state
    with restarted Lanczos and advances it with `krylov_dim` Lanczos vectors per
    substep, so the memory is a few state vectors and larger photon cutoffs
    fit. It returns `ground_residual` in place of the post-quench spectrum.
    """
    if integrator not in ("gl4", "rk4", "exact", "krylov"):
        raise ValueError(
            f"Unknown integrator {integrator!r}; expected 'gl4', 'rk4', 'exact', or 'krylov'."
        )

    t_arr = jnp.asarray(times, dtype=jnp.float64)
    ad = waveguide_ad_diagonalize(params_final)
    Om = ad["omega_dressed"]
    O_mat = ad["orthogonal_O"]
    xi_n = ad["xi_n"]
    xi_sq = ad["xi_sq"]
    m_eff = ad["m_eff"]
    M_e = int(Om.shape[0])

    xs, p_op, p2_op = sinc_dvr_grid(int(n_grid), float(x_max))

    def _matter_basis(par: WaveguideQEDParams):
        c0, c2, c4 = _potential_coeffs(par)
        v0, _, _, _, _ = _quartic_veff_derivatives(xs, c0, c2, c4, xi_sq)
        return _solve_symmetric_matter_1d(p2_op, v0, m_eff, int(alpha_cutoff))

    e_i, U_i, _ = _matter_basis(params_initial)
    e_f, U_f, _ = _matter_basis(params_final)
    ac = int(e_f.shape[0])
    overlap_m = U_f.T @ U_i
    bf = fock.BosonFock(M_e, int(n_photon_cutoff), total_cutoff=True)
    n_ph = bf.dim

    wk = params_final.omega_k
    M_mat = params_final.mode_transform
    ratio = jnp.sqrt(Om[None, :] / wk[:, None])
    ch = 0.5 * (ratio + 1.0 / ratio)
    sh = 0.5 * (ratio - 1.0 / ratio)
    C_xn = M_mat @ (O_mat * ch)
    S_xn = M_mat @ (O_mat * sh)
    d_x = (C_xn - S_xn) @ xi_n
    vac_x = jnp.sum(S_xn * S_xn, axis=1)

    p_im_m = U_f.T @ (jnp.imag(p_op) @ U_f)
    p2_m = U_f.T @ (p2_op @ U_f)
    dst, val = _lowering_tables(bf)
    n_low = int(dst.shape[1])
    # b_m maps the n_low2 states with at most N_c - 2 photons back into the first n_low.
    n_low2 = (
        fock.BosonFock(M_e, int(n_photon_cutoff) - 2, total_cutoff=True).dim
        if int(n_photon_cutoff) >= 2
        else 0
    )

    def _real_space_occ(psi_mat: Array) -> Array:
        p_psi = p_im_m.T @ psi_mat[:, :n_low]

        b_psi = val[None] * psi_mat[:, dst]  # (alpha, M, n_low): b_m psi
        # conj(b_m^dagger psi) on the first n_low states. val is real, so conjugating psi first
        # avoids a second (alpha, M, n_low) temporary.
        psi_conj = psi_mat[:, :n_low2].conj()
        bd_psi_conj = jax.vmap(
            lambda d, v: jnp.zeros((ac, n_low), psi_mat.dtype).at[:, d].set(v * psi_conj),
            out_axes=1,
        )(dst[:, :n_low2], val[:, :n_low2])
        G_nm = jnp.einsum("ani,ami->nm", b_psi.conj(), b_psi)
        F_tilde_nm = jnp.einsum("ani,ami->nm", b_psi, bd_psi_conj)
        Pb_n = jnp.einsum("ani,ai->n", b_psi, p_psi.conj())
        p2_exp = jnp.real(jnp.vdot(psi_mat, p2_m @ psi_mat))

        occ_even = (
            vac_x
            + jnp.real(
                jnp.einsum("xn,nm,xm->x", C_xn, G_nm, C_xn)
                + jnp.einsum("xn,nm,xm->x", S_xn, G_nm.T, S_xn)
            )
            + 2.0 * jnp.real(jnp.einsum("xn,xm,nm->x", C_xn, S_xn, F_tilde_nm))
            + 2.0 * d_x * jnp.real((C_xn - S_xn) @ Pb_n)
            + (d_x * d_x) * p2_exp
        )
        if M_e == 1:
            return occ_even
        wing = 0.5 * occ_even[1:]
        return jnp.concatenate([wing[::-1], occ_even[0:1], wing], axis=0)

    x_sites = jnp.arange(-(M_e - 1), M_e, dtype=jnp.int32)

    if integrator == "krylov":
        mv_i = _few_photon_ad_matvec(e_i, U_i, xs, params_initial, Om, xi_n, bf)
        mv_f = _few_photon_ad_matvec(e_f, U_f, xs, params_final, Om, xi_n, bf)
        seed = jnp.zeros((ac, n_ph), dtype=jnp.float64).at[0, 0].set(1.0)
        _, psi_i = lanczos_ground_state_restarted(mv_i, seed, m=80, max_restarts=60, tol=1e-10)
        h_psi = mv_i(psi_i)
        ground_residual = jnp.linalg.norm(h_psi - jnp.vdot(psi_i, h_psi) * psi_i)
        psi0 = overlap_m @ psi_i
        initial_norm = jnp.linalg.norm(psi0)
        psi0 = (psi0 / initial_norm).astype(jnp.complex128)
        shape = psi0.shape
        mv_flat = lambda v: mv_f(v.reshape(shape)).ravel()
        n_sub = max(int(substeps), 1)

        def _observe(psi):
            return (
                _real_space_occ(psi),
                jnp.real(jnp.vdot(psi, mv_f(psi))),
                jnp.real(jnp.vdot(psi, psi)),
            )

        def _advance(psi, dt_step):
            h = dt_step / n_sub
            psi_next = jax.lax.fori_loop(
                0,
                n_sub,
                lambda _, y: krylov_expm_multiply(
                    mv_flat, y.ravel(), h, m=int(krylov_dim)
                ).reshape(shape),
                psi,
            )
            return psi_next, _observe(psi_next)

        first = _observe(psi0)
        E0 = first[1]
        _, rest = jax.lax.scan(_advance, psi0, jnp.diff(t_arr))
        n_x_t, energies_t, norms_t = (
            jnp.concatenate([a[None], b], axis=0) for a, b in zip(first, rest)
        )
        return {
            "times": t_arr,
            "x_sites": x_sites,
            "n_x_t": n_x_t,
            "n_origin_t": n_x_t[:, M_e - 1],
            "initial_norm": initial_norm,
            "ground_residual": ground_residual,
            "energy_drift": jnp.max(jnp.abs(energies_t - E0)),
            "norm_drift": jnp.max(jnp.abs(norms_t - 1.0)),
        }

    H_i, _, sel_i = _build_few_photon_ad_hamiltonian(
        e_i, U_i, xs, params_initial, Om, xi_n, int(n_photon_cutoff), parity_sector="even"
    )
    H_f, _, sel_f = _build_few_photon_ad_hamiltonian(
        e_f, U_f, xs, params_final, Om, xi_n, int(n_photon_cutoff), parity_sector="even"
    )

    _, evecs_i = fock.eigh(H_i)
    psi0_i_sub = evecs_i[:, 0]
    psi0_i_full = jnp.zeros((ac * n_ph,), dtype=jnp.float64).at[sel_i].set(psi0_i_sub).reshape(ac, n_ph)

    psi0_f_full = overlap_m @ psi0_i_full
    psi0_f_sub = psi0_f_full.reshape(-1)[sel_f]
    initial_norm = jnp.linalg.norm(psi0_f_sub)
    psi0_f_sub = (psi0_f_sub / initial_norm).astype(jnp.complex128)

    evals_f, evecs_f = fock.eigh(H_f)
    c_i = evecs_f.conj().T @ psi0_f_sub
    weights = jnp.abs(c_i)

    def _occ_of_sub(psi_sub: Array) -> Array:
        full = jnp.zeros((ac * n_ph,), dtype=jnp.complex128).at[sel_f].set(psi_sub)
        return _real_space_occ(full.reshape(ac, n_ph))

    E0 = jnp.real(jnp.vdot(psi0_f_sub, H_f @ psi0_f_sub))

    if integrator == "exact":
        def _state_at_t(t_val: Array) -> Array:
            return evecs_f @ (jnp.exp(-1j * evals_f * t_val) * c_i)

        psi_traj = jax.vmap(_state_at_t)(t_arr)
    else:
        H_shifted = (H_f - E0 * jnp.eye(H_f.shape[0], dtype=jnp.float64)).astype(jnp.complex128)
        rhs = lambda y: -1j * (H_shifted @ y)
        n_sub = max(int(substeps), 1)
        dts = jnp.diff(t_arr)

        if integrator == "gl4":
            def _advance(psi, dt_step):
                h = dt_step / n_sub
                psi_next = jax.lax.fori_loop(
                    0,
                    n_sub,
                    lambda _, y: dynamics.gl4_step(rhs, y, h, tol=1e-12, max_iter=10),
                    psi,
                )
                return psi_next, psi_next
        else:
            def _advance(psi, dt_step):
                h = dt_step / n_sub
                psi_next = jax.lax.fori_loop(
                    0, n_sub, lambda _, y: dynamics.rk4_step(rhs, y, h), psi
                )
                return psi_next, psi_next

        _, psi_rest = jax.lax.scan(_advance, psi0_f_sub, dts)
        psi_traj = jnp.concatenate([psi0_f_sub[None, :], psi_rest], axis=0)

    n_x_t = jax.lax.map(_occ_of_sub, psi_traj, batch_size=64)
    energies_t = jax.vmap(lambda y: jnp.real(jnp.vdot(y, H_f @ y)))(psi_traj)
    norms_t = jax.vmap(lambda y: jnp.real(jnp.vdot(y, y)))(psi_traj)

    return {
        "times": t_arr,
        "x_sites": x_sites,
        "n_x_t": n_x_t,
        "n_origin_t": n_x_t[:, M_e - 1],
        "post_energies": evals_f - evals_f[0],
        "weights": weights,
        "initial_norm": initial_norm,
        "energy_drift": jnp.max(jnp.abs(energies_t - E0)),
        "norm_drift": jnp.max(jnp.abs(norms_t - 1.0)),
    }


# ---------------------------------------------------------------------------
# Multi-emitter waveguide couplings (Sec. V, Fig. 7 / fig_G12.pdf)
# ---------------------------------------------------------------------------


def two_emitter_waveguide_parameters(
    separations: Array,
    *,
    g: float | Array = 1.0,
    J: float | Array = 0.2,
    omega_c: float | Array = 1.0,
    mass: float | Array = 1.0,
    n_quad: int = 512,
) -> dict[str, Array]:
    r"""Two-emitter waveguide-mediated interaction $\mu_{21}$ and effective mass $m_{\mathrm{eff}}$ (`2105.08833` Eqs. 69–70, Fig. 7).

    Evaluates $G_{ij} = \frac{g^2}{\omega_c} \int_{-\pi}^{\pi} \frac{dk}{2\pi}
    \frac{\cos(k |x_i - x_j|)}{\omega_c - J \cos k}$ via Gauss–Legendre
    quadrature and returns $m_{\mathrm{eff}}(r) = m / [(1 + 2 G)^{-1}]_{11}$
    and $\mu_{21}(r) = [(1 + 2 G)^{-1}]_{21} / m$.
    """
    rs = jnp.asarray(separations)
    g_a = jnp.asarray(g, dtype=rs.dtype)
    J_a = jnp.asarray(J, dtype=rs.dtype)
    wc = jnp.asarray(omega_c, dtype=rs.dtype)
    m = jnp.asarray(mass, dtype=rs.dtype)

    gl = quadrature.QuadratureGrid.gauss_legendre(int(n_quad), 0.0, math.pi)
    ks = jnp.asarray(gl.nodes, dtype=rs.dtype)
    wk_w = jnp.asarray(gl.weights, dtype=rs.dtype) / jnp.pi
    inv_wk = 1.0 / (wc - J_a * jnp.cos(ks))
    G0 = (g_a * g_a / wc) * jnp.sum(wk_w * inv_wk)
    Gr = (g_a * g_a / wc) * jnp.sum(
        jnp.cos(rs[:, None] * ks[None, :]) * (wk_w * inv_wk)[None, :], axis=-1
    )

    diag_val = 1.0 + 2.0 * G0
    det = diag_val * diag_val - 4.0 * Gr * Gr
    m_eff = m * det / diag_val
    mu_21 = (-2.0 * Gr / det) / m
    return {
        "separations": rs,
        "mu_21": mu_21,
        "m_eff": m_eff,
        "G0": G0,
        "Gr": Gr,
    }


def multi_emitter_waveguide_parameters(
    positions: Array,
    *,
    g: float | Array = 1.0,
    J: float | Array = 0.2,
    omega_c: float | Array = 1.0,
    mass: float | Array = 1.0,
    n_quad: int = 512,
) -> dict[str, Array]:
    r"""General $N$-emitter waveguide matrix $G_{ij}$, effective masses $m_{\mathrm{eff}, j}$, and mediated couplings $\mu_{ij}$ (`2105.08833` Eqs. 69–70)."""
    xs = jnp.asarray(positions, dtype=jnp.float64)
    g_a = jnp.asarray(g, dtype=jnp.float64)
    J_a = jnp.asarray(J, dtype=jnp.float64)
    wc = jnp.asarray(omega_c, dtype=jnp.float64)
    m = jnp.asarray(mass, dtype=jnp.float64)

    gl = quadrature.QuadratureGrid.gauss_legendre(int(n_quad), 0.0, math.pi)
    ks = jnp.asarray(gl.nodes, dtype=jnp.float64)
    wk_w = jnp.asarray(gl.weights, dtype=jnp.float64) / jnp.pi
    inv_wk = 1.0 / (wc - J_a * jnp.cos(ks))

    diff = xs[:, None] - xs[None, :]
    G_mat = (g_a * g_a / wc) * jnp.einsum(
        "ijk,k->ij", jnp.cos(diff[:, :, None] * ks[None, None, :]), wk_w * inv_wk
    )
    N = int(xs.shape[0])
    inv_mat = jnp.linalg.inv(jnp.eye(N, dtype=jnp.float64) + 2.0 * G_mat)
    m_eff_vec = m / jnp.diag(inv_mat)
    mu_mat = inv_mat / m
    return {
        "G": G_mat,
        "m_eff": m_eff_vec,
        "mu": mu_mat,
    }


# ---------------------------------------------------------------------------
# Gapless circuit-QED reentrant localization–delocalization boundary (Sec. VI.B)
# ---------------------------------------------------------------------------


def circuit_qed_reentrant_phase(
    etas: Array,
    *,
    e_c: float | Array = 1.0,
    W: float | Array = 30.0,
    phi0: float | Array = 1.0,
    n_modes: int = 200,
    n_freq_quad: int = 128,
) -> dict[str, Array]:
    r"""Gapless circuit-QED AD-frame effective charging energy and a Gaussian variational localization boundary (`2105.08833` Sec. VI, Eqs. 95–100, Fig. 9).

    The published Fig. 9 boundary is a functional renormalization group result.
    The boundary returned here is a self-consistent harmonic approximation and
    agrees with it only in the position of the cusp at $\eta = 1$.

    For the resistively shunted Josephson junction coupled to an Ohmic
    transmission-line continuum with cutoff $W$, charging energy $E_C$, and
    dimensionless coupling $\eta = \alpha E_C / (\pi W)$, evaluates:

    - the exact thermodynamic-limit ($M \to \infty$) and finite-$M$ effective
      charging energy $E_C^{\mathrm{eff}}(\eta)$ (Eq. 99), vanishing for
      $\eta \le 1$ (infinite effective mass) and reopening as
      $E_C (\eta - 1) / (\eta - 1/2)$ for $\eta > 1$,
    - the exact continuum Matsubara bare propagator of the AD composite field
      $\Phi = \varphi + \hat{\Xi}$,

      $$
      G_0(i\omega) = \frac{2 E_C^{\mathrm{eff}}(\eta)}{\omega^2}
        + \frac{2\pi W / \alpha}{\omega \bigl(|1/\eta - 1|\,\omega + \sqrt{\omega^2 + W^2}\bigr)},
      $$

    - and the self-consistent variational Gaussian (SCHA) localization boundary
      $1 / v_c(\eta) = \max_{k > 0} [\varphi_0^2 - 3 \sigma^2(k)] / k$ for
      $V(\varphi) = \frac{v}{8}(\varphi^2 - \varphi_0^2)^2$ (Eq. 96), using
      `gaussianx.quadrature.QuadratureGrid.log_gauss_legendre` and
      `gaussianx.solvers.bracketed`.
    """
    eta_arr = jnp.asarray(etas, dtype=jnp.float64)
    ec = jnp.asarray(e_c, dtype=jnp.float64)
    W_a = jnp.asarray(W, dtype=jnp.float64)
    p0 = jnp.asarray(phi0, dtype=jnp.float64)
    M = int(n_modes)

    m_idx = jnp.arange(1, M, dtype=jnp.float64)
    ang = (m_idx * jnp.pi) / (2.0 * M)
    Om_m = W_a * jnp.sin(ang)
    tan_m = jnp.tan(ang)

    fgrid = quadrature.QuadratureGrid.log_gauss_legendre(
        int(n_freq_quad), 0.0, 1e4, shift=-1e-9
    )
    ws = jnp.asarray(fgrid.nodes, dtype=jnp.float64)
    wts = jnp.asarray(fgrid.weights, dtype=jnp.float64) / jnp.pi

    ec_eff_inf = jnp.where(eta_arr <= 1.0, 0.0, ec * (eta_arr - 1.0) / (eta_arr - 0.5))

    def _eval_one(eta_val: Array):
        alpha_val = jnp.maximum(eta_val * jnp.pi * W_a / ec, 1e-12)
        c_eta = jnp.abs((1.0 / jnp.maximum(eta_val, 1e-12)) - 1.0)
        denom = 1.0 + (c_eta * tan_m) ** 2
        zeta_sq = (jnp.pi * W_a * Om_m) / (M * alpha_val * denom)
        ec_eff_M = jnp.maximum(ec - jnp.sum(zeta_sq / Om_m), 0.0)
        xi_sq_M = jnp.sum(zeta_sq / (Om_m * Om_m))

        ec_eff_th = jnp.where(
            eta_val <= 1.0, 0.0, ec * (eta_val - 1.0) / (eta_val - 0.5)
        )
        G_xi = (2.0 * jnp.pi * W_a / alpha_val) / (
            ws * (c_eta * ws + jnp.sqrt(ws * ws + W_a * W_a))
        )
        G0 = (2.0 * ec_eff_th) / (ws * ws) + G_xi

        def _stat_residual(log_k: Array) -> Array:
            k = jnp.exp(log_k)
            inv_den = 1.0 / (1.0 + k * G0)
            sig2 = jnp.sum(wts * (G0 * inv_den))
            neg_dsig2_dk = jnp.sum(wts * (G0 * G0 * inv_den * inv_den))
            return p0 * p0 - 3.0 * sig2 - 3.0 * k * neg_dsig2_dk

        lk_opt, _, _ = solvers.bracketed(
            _stat_residual,
            jnp.asarray(-30.0, dtype=jnp.float64),
            jnp.asarray(16.0, dtype=jnp.float64),
            xtol=1e-11,
            max_steps=100,
        )
        k_opt = jnp.exp(lk_opt)
        sig2_opt = jnp.sum(wts * (G0 / (1.0 + k_opt * G0)))
        inv_vc = jnp.maximum((p0 * p0 - 3.0 * sig2_opt) / k_opt, 0.0)
        v_c = 1.0 / jnp.maximum(inv_vc, 1e-30)
        return ec_eff_M, xi_sq_M, v_c, inv_vc

    ec_eff_M, xi_sq_M, v_c, inv_vc = jax.vmap(_eval_one)(eta_arr)
    return {
        "etas": eta_arr,
        "ec_eff_exact": ec_eff_inf,
        "ec_eff_finite_M": ec_eff_M,
        "xi_sq": xi_sq_M,
        "v_c": v_c,
        "inv_v_c": inv_vc,
    }


__all__ = [
    "WaveguideQEDParams",
    "WaveguideQEDState",
    "circuit_qed_reentrant_phase",
    "double_well_effective_barrier",
    "evolve_waveguide_quench",
    "multi_emitter_waveguide_parameters",
    "sinc_dvr_grid",
    "solve_waveguide_coulomb_reference",
    "solve_waveguide_qed_ground",
    "solve_waveguide_two_level_models",
    "two_emitter_waveguide_parameters",
    "waveguide_ad_diagonalize",
    "waveguide_effective_potential",
    "waveguide_qed_bath",
    "waveguide_single_photon_scattering",
]
